# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

import math

import torch

from ambench.utils import policy_rotation


def test_lab_body_state_preserves_policy_quaternion_order():
    position = torch.tensor([[1.0, 2.0, 3.0]])
    velocity = torch.arange(6.0).view(1, 6)
    half = math.sqrt(0.5)
    native = torch.tensor([[0.0, 0.0, half, half]])
    expected = torch.tensor([[half, 0.0, 0.0, half]])

    state = policy_rotation.policy_body_state(torch.cat([position, native, velocity], dim=-1))
    torch.testing.assert_close(state, torch.cat([position, expected, velocity], dim=-1))
    torch.testing.assert_close(policy_rotation.to_xyzw(state[:, 3:7]), native)
    rotated = policy_rotation.quat_apply(state[:, 3:7], torch.tensor([[1.0, 0.0, 0.0]]))
    torch.testing.assert_close(rotated, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6, rtol=0)
