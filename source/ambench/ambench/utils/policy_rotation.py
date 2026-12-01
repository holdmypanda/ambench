# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Scalar-first rotation operations for AM-Bench actions, datasets and controllers.

Isaac Lab 3 uses XYZW. Keep scalar-first policy tensors compatible with released
models and demonstrations, including the quaternion in a 13D body state.
"""

import isaaclab.utils.math as math
import torch


def to_xyzw(q: torch.Tensor) -> torch.Tensor:
    return q.roll(-1, dims=-1)


def to_wxyz(q: torch.Tensor) -> torch.Tensor:
    return q.roll(1, dims=-1)


def policy_body_state(sim_state: torch.Tensor) -> torch.Tensor:
    return torch.cat((sim_state[..., :3], to_wxyz(sim_state[..., 3:7]), sim_state[..., 7:]), dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return math.quat_apply(to_xyzw(q), v)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return math.quat_apply_inverse(to_xyzw(q), v)


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    return math.matrix_from_quat(to_xyzw(q))


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    return to_wxyz(math.quat_mul(to_xyzw(q1), to_xyzw(q2)))


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return to_wxyz(math.quat_conjugate(to_xyzw(q)))


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    return to_wxyz(math.quat_from_euler_xyz(roll, pitch, yaw))


def euler_xyz_from_quat(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return math.euler_xyz_from_quat(to_xyzw(q))


def quat_from_matrix(matrix: torch.Tensor) -> torch.Tensor:
    return to_wxyz(math.quat_from_matrix(matrix))


def quat_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    return to_wxyz(math.quat_from_angle_axis(angle, axis))


def quat_unique(q: torch.Tensor) -> torch.Tensor:
    return to_wxyz(math.quat_unique(to_xyzw(q)))


def quat_error_magnitude(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    return math.quat_error_magnitude(to_xyzw(q1), to_xyzw(q2))


def quat_slerp(q1: torch.Tensor, q2: torch.Tensor, tau: float) -> torch.Tensor:
    return to_wxyz(math.quat_slerp(to_xyzw(q1), to_xyzw(q2), tau))


def apply_delta_pose(
    source_pos: torch.Tensor, source_rot: torch.Tensor, delta_pose: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    pos, quat = math.apply_delta_pose(source_pos, to_xyzw(source_rot), delta_pose)
    return pos, to_wxyz(quat)
