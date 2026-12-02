# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Collect cabinet demonstrations or evaluate a learned state-based ACT policy."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=("collect", "eval"), required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--num-envs", type=int, default=8)
parser.add_argument("--batches", type=int, default=1)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--video", action="store_true")
parser.add_argument("--run-dir", type=Path, default=Path("outputs/act/cabinet-from-scratch"))
parser.add_argument("--kit-args", default="", help="Extra Kit startup arguments")
args = parser.parse_args()
from isaaclab.app import AppLauncher

app = AppLauncher(
    {"visualizer": [], "enable_cameras": args.video, "headless": True, "kit_args": args.kit_args, "device": "cuda:0"}
).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import ambench.tasks  # noqa: F401  (register Gym tasks)
from ambench.policies.scripted.cabinet_pick_place import CabinetPickPlacePolicy
from ambench.utils.camera_utils import get_camera_rgb
from ambench.utils.launcher import run_and_close
from ambench_learn.eval.common import make_scene_camera_cfg

TASK = "CabinetPickPlace-Am-FAHexa-Abs-PID-Direct-v0"


def observe(rows):
    return torch.stack([torch.cat((r["ee_pos"], r["gripper_width"], r["can_pos"])) for r in rows])


def expert_sequence(env, obs):
    plans = []
    for i in range(env.num_envs):
        teacher = CabinetPickPlacePolicy(env=env)
        teacher.generate_trajectory(obs, i)
        plans.append(teacher.waypoints)
    times = torch.tensor([wp.t for wp in plans[0]], device=env.device)
    assert all([wp.t for wp in plan] == times.tolist() for plan in plans)
    xyz = torch.stack([torch.stack([wp.xyz for wp in plan]) for plan in plans])
    quat = torch.stack([torch.stack([wp.quat for wp in plan]) for plan in plans])
    assert torch.all(quat == quat[:, 0:1, :])
    grip = xyz.new_tensor([[wp.gripper for wp in plan] for plan in plans])
    steps = torch.arange(env.max_episode_length, device=env.device).clamp(max=times[-1])
    right = torch.searchsorted(times, steps).clamp(min=1)
    left = right - 1
    u = (steps - times[left]) / (times[right] - times[left])
    smooth = u**3 * (u * (6 * u - 15) + 10)
    pos = xyz[:, left] + (xyz[:, right] - xyz[:, left]) * smooth[None, :, None]
    g = grip[:, left] + (grip[:, right] - grip[:, left]) * u
    actions = torch.cat((pos, quat[:, 0:1, :].expand(-1, len(steps), -1), g[..., None]), dim=-1)
    # Check against the repository teacher at transitions and between waypoints.
    for i in (0, env.num_envs - 1):
        teacher = CabinetPickPlacePolicy(env=env)
        for t in (0, 247, 500, 973, 1900, 2687, 3004):
            teacher.step_count = t
            torch.testing.assert_close(actions[i, t], teacher.advance(obs, i)[0], atol=2e-6, rtol=1e-5)
    return actions


def main():
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.robot_profile.ee_camera = None
    cfg.robot_profile.base_camera = None
    cfg.scene_camera_cfg = make_scene_camera_cfg() if args.video else None
    env = gym.make(TASK, cfg=cfg).unwrapped
    assert abs(env.dt - 1 / 120) < 1e-7 and cfg.episode_length_s == 60
    assert (args.checkpoint is not None) == (args.mode == "eval")
    if args.mode == "eval":
        from .policy import CabinetACT

        policy = CabinetACT.load(args.checkpoint)
    out = args.run_dir / ("demonstrations" if args.mode == "collect" else "evaluation")
    out.mkdir(exist_ok=True, parents=True)
    all_results = []
    for batch_id in range(args.batches):
        seed = args.seed + batch_id
        obs, _ = env.reset(seed=seed)
        context = torch.stack([torch.cat((r["ee_pos"], r["can_pos"], r["pulling_door_pos"])) for r in obs["policy"]])
        n = env.num_envs
        done = torch.zeros(n, dtype=torch.bool, device=env.device)
        criteria = {}
        states = []
        actions = []
        video_writer = None
        if args.video:
            import imageio.v2 as imageio

            video_writer = imageio.get_writer(out / f"scene-seed-{seed}.mp4", fps=30, codec="libx264", quality=7)
        if args.mode == "collect":
            expert = expert_sequence(env, obs)
        for t in range(env.max_episode_length):
            state = observe(obs["policy"])
            if args.mode == "collect":
                action = expert[:, t]
                if t % 4 == 0:
                    states.append(state)
                    actions.append(action)
            else:
                if t % 4 == 0:
                    chunk = policy.predict(state, context, t, env.dt)
                action = chunk[:, t % 4].contiguous()
            if video_writer is not None and t % 4 == 0:
                frame = get_camera_rgb(env, "scene_camera", [0])[0].cpu().numpy()
                video_writer.append_data(frame[..., :3])
            obs, _, term, trunc, info = env.step(action)
            for name, value in info["success_criteria"].items():
                if name not in criteria:
                    criteria[name] = torch.zeros_like(done)
                criteria[name] |= value & ~done
            ended = (term | trunc) & ~done
            for idx in ended.nonzero(as_tuple=True)[0].tolist():
                result = {
                    "seed": seed,
                    "env": idx,
                    "steps": t + 1,
                    "success": bool(term[idx]),
                    "criteria": {k: bool(v[idx]) for k, v in criteria.items()},
                    "initial_can": context[idx, 3:6].tolist(),
                }
                if args.mode == "eval":
                    result["can_position_one_step_before_end"] = state[idx, 4:7].tolist()
                    result["gripper_width_one_step_before_end_m"] = float(state[idx, 3])
                all_results.append(result)
                print("END", json.dumps(result), flush=True)
                if args.mode == "collect" and result["success"]:
                    np.savez_compressed(
                        out / f"seed-{seed}-env-{idx}.npz",
                        state=torch.stack(states)[:, idx].cpu().numpy(),
                        action=torch.stack(actions)[:, idx].cpu().numpy(),
                        context=context[idx].cpu().numpy(),
                        steps=t + 1,
                    )
            done |= ended
            if done.all():
                break
            if t % 1200 == 0:
                print("STEP", seed, t, "criteria", {k: int(v.sum()) for k, v in criteria.items()}, flush=True)
            if args.mode == "collect" and t >= 3250:
                print("Teacher finished moving. Unsuccessful trajectories discarded:", int((~done).sum()), flush=True)
                break
        if video_writer:
            video_writer.close()
        (out / f"{args.mode}-{args.seed}.json").write_text(json.dumps(all_results, indent=2))
    env.close()


with torch.inference_mode():
    run_and_close(main, app)
