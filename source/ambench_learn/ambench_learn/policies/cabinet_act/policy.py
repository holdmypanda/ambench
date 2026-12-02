# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""State-conditioned ACT for a single cabinet task, with a 30 Hz replanning clock."""

import math
from pathlib import Path

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

CHUNK = 12
FREQUENCIES = (1, 2, 4, 8, 16, 32)


class CabinetACT:
    def __init__(self, stats):
        self.stats = stats
        self.net = ACTPolicy(
            ACTConfig(
                input_features={
                    "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
                    "observation.environment_state": PolicyFeature(FeatureType.ENV, (10 + 2 * len(FREQUENCIES),)),
                },
                output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))},
                chunk_size=CHUNK,
                n_action_steps=CHUNK,
                dim_model=96,
                dim_feedforward=384,
                n_heads=4,
                n_encoder_layers=2,
                n_decoder_layers=2,
                use_vae=False,
                dropout=0.0,
                pretrained_backbone_weights=None,
                device="cuda",
            )
        ).cuda()
        self.freq = torch.tensor(FREQUENCIES, device="cuda")

    def inputs(self, state, context, seconds):
        phase = seconds.clamp(0, self.stats["max_time"]) / 30
        angles = phase.unsqueeze(-1) * self.freq * (2 * math.pi)
        return {
            "observation.state": (state - self.stats["state_mean"]) / self.stats["state_scale"],
            "observation.environment_state": torch.cat(
                (
                    (context - self.stats["context_mean"]) / self.stats["context_scale"],
                    phase.unsqueeze(-1),
                    angles.sin(),
                    angles.cos(),
                ),
                dim=-1,
            ),
        }

    def chunks(self, state, context, sec):
        pred = self.net.predict_action_chunk(self.inputs(state, context, sec))
        return pred * self.stats["action_scale"] + self.stats["action_mean"]

    def predict(self, state, context, step, dt):
        pred = self.chunks(state, context, state.new_full((len(state),), step * dt))
        w = torch.arange(4, device=state.device).view(1, 4, 1) / 4
        action = torch.lerp(pred[:, 0:1], pred[:, 1:2], w)
        action[..., 3:7] = torch.nn.functional.normalize(action[..., 3:7], dim=-1)
        action[..., 7].clamp_(-1, 1)
        return action

    @classmethod
    def load(cls, path):
        saved = torch.load(Path(path), map_location="cuda", weights_only=True)
        model = cls(saved["stats"])
        model.net.load_state_dict(saved["weights"])
        model.net.eval()
        return model
