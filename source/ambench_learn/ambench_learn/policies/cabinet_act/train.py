# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Train on complete successful demonstrations; hold out separate reset seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .policy import CHUNK, CabinetACT


def ingest(paths):
    rows = {k: [] for k in ("state", "context", "action", "sec", "mask")}
    for p in paths:
        with np.load(p) as e:
            act = torch.from_numpy(e["action"])
            n = len(act)
            idx = torch.arange(n)[:, None] + torch.arange(CHUNK)[None, :]
            rows["action"].append(act[idx.clamp(max=n - 1)])
            rows["mask"].append(idx >= n)
            rows["state"].append(torch.from_numpy(e["state"]))
            rows["context"].append(torch.from_numpy(e["context"]).expand(n, -1))
            rows["sec"].append(torch.arange(n) / 30)
    return {k: torch.cat(v).cuda() for k, v in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/act/cabinet-from-scratch"))
    parser.add_argument("--collection-seed", type=int, default=3100)
    args = parser.parse_args()
    torch.manual_seed(7301)
    torch.set_float32_matmul_precision("high")
    ledger = args.run_dir / "demonstrations" / f"collect-{args.collection_seed}.json"
    records = json.loads(ledger.read_text())
    files = [args.run_dir / "demonstrations" / f"seed-{r['seed']}-env-{r['env']}.npz" for r in records if r["success"]]
    assert files and all(p.is_file() for p in files), "Missing demonstrations listed as successful"
    files.sort()
    seeds = sorted({int(p.name.split("-")[1]) for p in files})
    assert len(seeds) >= 2, "Need successful episodes from independent resets"
    holdout = seeds[-1]
    tr_files = [p for p in files if not p.name.startswith(f"seed-{holdout}-")]
    va_files = [p for p in files if p not in tr_files]
    train = ingest(tr_files)
    val = ingest(va_files)
    stats = {"max_time": float(train["sec"].max())}
    for k, floor in (("state", 0.03), ("context", 0.03), ("action", 0.01)):
        x = train[k] if k != "action" else train[k][:, 0]
        stats[k + "_mean"] = x.mean(0)
        stats[k + "_scale"] = x.std(0).clamp_min(floor)
    model = CabinetACT(stats)
    opt = torch.optim.AdamW(model.net.parameters(), lr=5e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=3e-5)
    best = float("inf")
    out = args.run_dir / "training"
    out.mkdir(exist_ok=True)
    manifest = {
        "train": [p.name for p in tr_files],
        "validation": [p.name for p in va_files],
        "seed": 7301,
        "steps": args.steps,
        "initialization": "random",
        "source": "local successful scripted rollouts",
        "train_frames": len(train["sec"]),
        "validation_frames": len(val["sec"]),
    }
    (out / "split.json").write_text(json.dumps(manifest, indent=2))
    print(
        {k: v for k, v in manifest.items() if k not in ("train", "validation")},
        len(tr_files),
        len(va_files),
        flush=True,
    )
    for step in range(1, args.steps + 1):
        model.net.train()
        i = torch.randint(len(train["sec"]), (args.batch_size,), device="cuda")
        state = train["state"][i]
        state = state + torch.randn_like(state) * state.new_tensor([0.006, 0.006, 0.006, 0.001, 0.003, 0.003, 0.003])
        inputs = model.inputs(state, train["context"][i], train["sec"][i])
        inputs["action"] = (train["action"][i] - stats["action_mean"]) / stats["action_scale"]
        inputs["action_is_pad"] = train["mask"][i]
        loss, _ = model.net(inputs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == 1:
            with torch.no_grad():
                preds = []
                for j in range(0, len(val["sec"]), 256):
                    sl = slice(j, j + 256)
                    preds.append(model.chunks(val["state"][sl], val["context"][sl], val["sec"][sl])[:, 0])
                pred = torch.cat(preds)
                diff = pred - val["action"][:, 0]
                xyz95 = diff[:, :3].norm(dim=-1).quantile(0.95).item()
                grip = diff[:, 7].abs().mean().item()
                score = xyz95 + 0.05 * grip
                metrics = {
                    "step": step,
                    "train_loss": loss.item(),
                    "validation_xyz_p95_m": xyz95,
                    "validation_gripper_mae": grip,
                }
                print(json.dumps(metrics), flush=True)
                if score < best:
                    best = score
                    tmp = out / "best.tmp"
                    torch.save({"weights": model.net.state_dict(), "stats": stats, "metrics": metrics}, tmp)
                    tmp.replace(out / "best.pt")
    best_metrics = torch.load(out / "best.pt", map_location="cpu", weights_only=True)["metrics"]
    (out / "selected.json").write_text(json.dumps(best_metrics, indent=2))


if __name__ == "__main__":
    main()
