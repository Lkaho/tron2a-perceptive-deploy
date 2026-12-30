# SPDX-License-Identifier: Apache-2.0
"""Quaternions (w, x, y, z) and the few frames the policy uses: world (z up), base, and the base's yaw frame."""
from __future__ import annotations

import math

import numpy as np


def quat_to_matrix(quat) -> np.ndarray:
    """(3, 3) the rotation of a (w, x, y, z) quaternion, body to world."""
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(quat) -> float:
    w, x, y, z = (float(v) for v in quat)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def gravity_in_base(quat) -> np.ndarray:
    """(3,) the unit gravity direction in the base frame."""
    return -quat_to_matrix(quat)[2]


def level_rotation(gravity) -> np.ndarray:
    """(3, 3) base frame to yaw frame (the base turned level about its heading), from gravity in the base frame."""
    g = np.asarray(gravity, dtype=float)
    g = g / max(np.linalg.norm(g), 1.0e-6)
    sp = g[0]
    cp = math.sqrt(max(1.0 - sp * sp, 1.0e-6))
    sr, cr = -g[1] / cp, -g[2] / cp
    return np.array([[cp, sp * sr, sp * cr], [0.0, cr, -sr], [-sp, cp * sr, cp * cr]])


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def cross(a, b) -> np.ndarray:
    """The cross product of two (3,) vectors or, column by column, (3, n) arrays; np.cross takes six times as long."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
