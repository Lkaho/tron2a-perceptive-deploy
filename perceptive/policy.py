# SPDX-License-Identifier: Apache-2.0
"""The policy's observation and action: 1025 numbers in, ten joint targets out, at 50 Hz.

    0:3       base velocity (0; the network estimates it from the history)
    3:60      19 frames of the base's angular velocity x 0.25
    60:117    19 frames of the gravity direction in the base
    117:269   19 frames of the 8 leg joints' offsets from the stance
    269:459   19 frames of the 10 joints' speeds x 0.05
    459:649   19 frames of the last executed targets (legs: offset from the stance, rad; wheels: rad/s)
    649:652   command: vx, vy, yaw rate
    652       symmetry sign, -1 or +1
    653:839   the wheel patch, clipped to +-0.5 m, x 5
    839:1025  the map's uncertainty there, 0 at (5 mm)^2 to 1 at 1 m^2 on a log scale

Every block's frames run oldest to newest.  Joints are in the SDK's order: each leg's pitch, roll, yaw, knee, wheel, left
leg first.
"""
from __future__ import annotations

import math

import numpy as np

from .elevation_map import inference_session

OBS_DIM = 1025
HISTORY = 19
LEGS = np.array([0, 1, 2, 3, 5, 6, 7, 8])
WHEELS = np.array([4, 9])
ANG_VEL_SCALE, JOINT_VEL_SCALE = 0.25, 0.05
PATCH_CLIP, PATCH_SCALE = 0.5, 5.0
VARIANCE_LOW, VARIANCE_HIGH = 2.5e-5, 1.0
ACTION_LIMIT = 25.0
LEG_SCALE, WHEEL_SCALE, WHEEL_LIMIT = 0.25, 1.0, 20.0
# The range each leg joint's target is held to, LEGS' order, rad.
LEG_BOUNDS = np.array([(-1.5, 2.2634), (-0.184, 0.35), (-3.0, 1.0), (-2.4240, 0.0678),
                       (-1.5, 2.2634), (-0.35, 0.184), (-1.0, 3.0), (-2.4240, 0.0678)])


def uncertainty(variance: np.ndarray) -> np.ndarray:
    """The map's variance on the policy's 0..1 log scale."""
    span = math.log(VARIANCE_HIGH) - math.log(VARIANCE_LOW)
    with np.errstate(divide="ignore"):
        return np.clip((np.log(variance) - math.log(VARIANCE_LOW)) / span, 0.0, 1.0)


class TerrainPolicy:
    """The network with the state it needs between steps: the 19-frame history and the last executed targets."""

    def __init__(self, path: str, stance: np.ndarray, symmetry_sign: float = 1.0):
        """``stance``: the ten joints' default angles (the wheels' are not used)."""
        if symmetry_sign not in (-1.0, 1.0):
            raise ValueError(f"the symmetry sign is -1 or +1, not {symmetry_sign!r}")
        self.session = inference_session(path)
        self.stance = np.asarray(stance, dtype=float)
        self.sign = float(symmetry_sign)
        self.reset()

    def reset(self) -> None:
        self.frames = None
        self.executed = np.zeros(10)

    def observe(self, *, ang_vel, gravity, q, dq, command, patch, variance) -> np.ndarray:
        """(1025,) the observation; call once a control step, it advances the history.

        Args:
            ang_vel, gravity: (3,) the base's angular velocity (rad/s) and the gravity direction, base frame.
            q, dq: (10,) the joints' angles and speeds.
            command: (3,) vx, vy (m/s), yaw rate (rad/s).
            patch, variance: (186,) WheelMaps.patch's.
        """
        frame = (np.asarray(ang_vel) * ANG_VEL_SCALE, np.asarray(gravity), (np.asarray(q) - self.stance)[LEGS],
                 np.asarray(dq) * JOINT_VEL_SCALE, np.clip(self.executed, -ACTION_LIMIT, ACTION_LIMIT))
        if self.frames is None:
            self.frames = [np.repeat(block[None], HISTORY, 0) for block in frame]
        else:
            self.frames = [np.concatenate((old[1:], block[None])) for old, block in zip(self.frames, frame)]
        obs = np.concatenate((np.zeros(3), *(block.ravel() for block in self.frames), np.asarray(command), [self.sign],
                              np.clip(patch, -PATCH_CLIP, PATCH_CLIP) * PATCH_SCALE, uncertainty(variance)))
        return obs.astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        """(10,) joint targets: the legs' angles (rad) and, at the wheels, speeds (rad/s)."""
        raw = self.session.run(None, {"obs": obs[None]})[0][0].astype(float)
        if not np.isfinite(raw).all():
            raise FloatingPointError("the policy returned a non-finite action")
        raw = np.clip(raw, -ACTION_LIMIT, ACTION_LIMIT)
        target = np.zeros(10)
        target[LEGS] = np.clip(self.stance[LEGS] + LEG_SCALE * raw[LEGS], LEG_BOUNDS[:, 0], LEG_BOUNDS[:, 1])
        target[WHEELS] = np.clip(WHEEL_SCALE * raw[WHEELS], -WHEEL_LIMIT, WHEEL_LIMIT)
        self.executed = target.copy()
        self.executed[LEGS] -= self.stance[LEGS]
        return target
