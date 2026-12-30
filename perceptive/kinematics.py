# SPDX-License-Identifier: Apache-2.0
"""WF_TRON2A's legs in the base frame: where the knees and wheels are, and how fast each wheel's rim moves.

Joint origins and axes are tron2-robot-description v1.3.0's (tron2a/WF_TRON2A/urdf/robot.urdf); the right leg mirrors
the left.  Joint order in a leg: pitch, roll, yaw, knee, wheel.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .rotations import cross

WHEEL_RADIUS = 0.1
_ORIGINS = np.array([[-0.00044, 0.09178, 0.05474], [-0.032, 0.0758, -0.00663], [0.032, 0.0, -0.1374],
                     [0.004, 0.032, -0.2126], [-0.004, 0.013, -0.35]])
_AXES = np.array([[0.0, 0.9961947, -0.0871554], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
_MIRROR = np.array([1.0, -1.0, 1.0])


@dataclasses.dataclass
class LegPose:
    """One leg in the base frame: points (3,) m, the axle's direction, and the joints' axes (5, 3) and places (5, 3)."""

    hip: np.ndarray
    knee: np.ndarray
    wheel: np.ndarray
    axle: np.ndarray
    axes: np.ndarray
    places: np.ndarray

    def wheel_jacobian(self) -> np.ndarray:
        """(3, 4) the wheel centre's velocity in the base frame per leg joint rate."""
        return cross(self.axes[:4].T, (self.wheel - self.places[:4]).T)


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def leg_pose(q, left: bool) -> LegPose:
    """A leg from its joint angles (its first four are used)."""
    rotation, place = np.eye(3), np.zeros(3)
    axes, places = np.zeros((5, 3)), np.zeros((5, 3))
    for j in range(5):
        origin = _ORIGINS[j] if left else _ORIGINS[j] * _MIRROR
        # A mirrored rotation axis keeps its y and turns its x and z about; the URDF gives the right leg's roll and yaw
        # the left's axes, so only the tilted pitch axis differs.
        axis = _AXES[j] if left else _AXES[j] * np.array([1.0, 1.0, -1.0 if j == 0 else 1.0])
        place = place + rotation @ origin
        axes[j], places[j] = rotation @ axis, place
        if j < 4:
            rotation = rotation @ _axis_rotation(axis, float(q[j]))
    return LegPose(hip=places[1], knee=places[3], wheel=places[4], axle=axes[4], axes=axes, places=places)


def legs_from_joints(q) -> tuple[LegPose, LegPose]:
    """Both legs from the robot's ten joint angles, left first."""
    return leg_pose(q[0:5], True), leg_pose(q[5:10], False)
