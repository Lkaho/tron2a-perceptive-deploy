# SPDX-License-Identifier: Apache-2.0
"""The depth image the elevation network reads: 64 x 36 pixels of z-depth, the waist camera's.

The policy trained on a ray-cast pinhole camera of 89.51 x 58.29 deg that saw the ground alone and read 2.5 m where
nothing was hit within 2.5 m.  A real frame is brought to that image in three steps:

* ``resample``: each of the 64 x 36 pixels takes the median valid depth of the sensor's pixels around its ray;
* ``SelfFilter``: pixels that lie on the robot's own legs are dropped;
* ``normalize``: the training's 3 x 3 Gaussian and its division by 2.5 m.

A pixel without a return is NaN until ``normalize``, which leaves it out of its neighbours' blur and returns 1.0 for it,
the value the network's rasterization skips.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .rotations import quat_to_matrix

WIDTH, HEIGHT = 64, 36
HORIZONTAL_FOV_DEG, VERTICAL_FOV_DEG = 89.51, 58.29
MAX_DEPTH = 2.5
BLUR_SIGMA = 1.0
FX = WIDTH / (2.0 * math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0))
FY = HEIGHT / (2.0 * math.tan(math.radians(VERTICAL_FOV_DEG) / 2.0))


@dataclasses.dataclass(frozen=True)
class CameraMount:
    """The camera on the base: its position (m) and the rotation of its (x along the axis, y left, z up) frame."""

    position: tuple[float, float, float] = (0.0968, 0.01759, -0.00409)
    quaternion_wxyz: tuple[float, float, float, float] = (0.8660254, 0.0, 0.5, 0.0)

    @property
    def rotation(self) -> np.ndarray:
        return quat_to_matrix(self.quaternion_wxyz)

    @property
    def pitch_down_deg(self) -> float:
        """How far below the horizontal the optical axis points with the base level."""
        return math.degrees(math.asin(-self.rotation[2, 0]))

    def moved(self, pitch_deg: float, up: float) -> CameraMount:
        """This mount pitched further down by ``pitch_deg`` and raised by ``up`` m."""
        half = math.radians(pitch_deg) / 2.0
        a, c = math.cos(half), math.sin(half)
        w, x, y, z = self.quaternion_wxyz
        return CameraMount((self.position[0], self.position[1], self.position[2] + up),
                           (a * w - c * y, a * x + c * z, a * y + c * w, a * z - c * x))

    def rays(self) -> np.ndarray:
        """(36, 64, 3) each pixel's ray in the base frame, scaled to a unit depth along the axis."""
        u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        camera = np.stack((np.ones_like(u), -(u - WIDTH / 2.0) / FX, -(v - HEIGHT / 2.0) / FY), -1)
        return camera @ self.rotation.T


def clip_range(depth: np.ndarray) -> np.ndarray:
    """(36, 64) a z-depth image as the training camera reports it: a ray that hits nothing within MAX_DEPTH of the
    camera, measured along the ray, reads MAX_DEPTH.  NaN (no measurement) stays NaN."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    length = np.sqrt(1.0 + ((u - WIDTH / 2.0) / FX) ** 2 + ((v - HEIGHT / 2.0) / FY) ** 2)
    depth = np.asarray(depth, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        far = (depth * length > MAX_DEPTH) | np.isposinf(depth)
        bad = ~np.isfinite(depth) | (depth <= 0.0)
    return np.where(far, np.float32(MAX_DEPTH), np.where(bad, np.float32(np.nan), depth))


def _blur_kernel() -> np.ndarray:
    line = np.exp(-(np.arange(3) - 1.0) ** 2 / (2.0 * BLUR_SIGMA ** 2))
    line /= line.sum()
    return np.outer(line, line)


_KERNEL = _blur_kernel()


def _filter(image: np.ndarray) -> np.ndarray:
    """The 3 x 3 Gaussian with reflected borders."""
    p = np.pad(image, 1, mode="reflect")
    rows, cols = image.shape
    out = np.zeros_like(image)
    for i in range(3):
        for j in range(3):
            out += _KERNEL[i, j] * p[i:i + rows, j:j + cols]
    return out


def normalize(depth: np.ndarray) -> np.ndarray:
    """(36, 64) the network's input in [0, 1] from a z-depth image in metres, NaN where there is no return."""
    depth = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(depth)
    if valid.all():
        out = _filter(depth)
    else:
        weight = _filter(valid.astype(np.float64))
        total = _filter(np.where(valid, depth, 0.0))
        out = np.where(valid, total / np.maximum(weight, 1.0e-9), MAX_DEPTH)
    return (np.clip(out, 0.0, MAX_DEPTH) / MAX_DEPTH).astype(np.float32)


class Resampler:
    """A sensor's rectified depth image to the trained 64 x 36 one.

    Args:
        fx, fy, cx, cy: The sensor's intrinsics, pixels.
        width, height: Its image.
        upside_down: The sensor is mounted rolled by 180 deg about its axis.
        window: Sensor pixels to each side of a ray that its depth is the median of.
        min_valid: The share of them that must have a return.
    """

    def __init__(self, fx: float, fy: float, cx: float, cy: float, width: int, height: int,
                 upside_down: bool = False, window: int = 2, min_valid: float = 0.3):
        turn = -1.0 if upside_down else 1.0
        u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        # Pixel i's centre is i + 0.5 in the training image; librealsense puts it at i.
        x = np.rint(cx + turn * fx * (u - WIDTH / 2.0) / FX).astype(int)
        y = np.rint(cy + turn * fy * (v - HEIGHT / 2.0) / FY).astype(int)
        step = np.arange(-window, window + 1)
        x = x[..., None, None] + step[None, None, None, :]
        y = y[..., None, None] + step[None, None, :, None]
        x, y = np.broadcast_arrays(x, y)
        self.shape = (int(height), int(width))
        self.inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        self.flat = np.clip(y, 0, height - 1) * width + np.clip(x, 0, width - 1)
        self.need = min_valid * (2 * window + 1) ** 2

    def __call__(self, depth_m: np.ndarray) -> np.ndarray:
        """(36, 64) z-depth in metres, NaN where the sensor has too few returns (its 0 is no return)."""
        if depth_m.shape != self.shape:
            raise ValueError(f"the depth image is {depth_m.shape}, the intrinsics are for {self.shape}")
        block = depth_m.ravel()[self.flat].astype(np.float32)
        valid = self.inside & np.isfinite(block) & (block > 0.0)
        count = valid.sum((-1, -2))
        # The median of the valid ones: sorted with the rest at the end.
        block = np.sort(np.where(valid, block, np.inf).reshape(HEIGHT, WIDTH, -1), -1)
        middle = np.take_along_axis(block, (np.maximum(count, 1) - 1)[..., None] // 2, -1)[..., 0]
        return np.where(count >= self.need, middle, np.float32(np.nan))


class SelfFilter:
    """Drops the pixels on the robot's own legs: points within a link's capsule, or in a wheel's disc.

    The radii cover the meshes of tron2-robot-description's WF_TRON2A with about 2 cm to spare (tests check them
    against a render).
    """

    THIGH_RADIUS, SHANK_RADIUS = 0.105, 0.085
    WHEEL_RADIUS, WHEEL_HALF_WIDTH = 0.115, 0.05

    def __init__(self, mount: CameraMount):
        self.position = np.asarray(mount.position, dtype=float)
        self.rays = mount.rays()

    def mask(self, depth: np.ndarray, legs) -> np.ndarray:
        """(36, 64) bool, True where the pixel is on a leg.  ``legs``: kinematics.LegPose of each leg."""
        points = self.position + depth[..., None] * self.rays
        hit = np.zeros(depth.shape, bool)
        with np.errstate(invalid="ignore"):
            for leg in legs:
                hit |= _segment_distance(points, leg.hip, leg.knee) < self.THIGH_RADIUS
                hit |= _segment_distance(points, leg.knee, leg.wheel) < self.SHANK_RADIUS
                rel = points - leg.wheel
                along = rel @ leg.axle
                radial = np.sqrt(np.maximum((rel * rel).sum(-1) - along * along, 0.0))
                # The disc's lower edge touches the ground: keep the ground, drop the tyre.
                hit |= (np.abs(along) < self.WHEEL_HALF_WIDTH) & (radial < self.WHEEL_RADIUS)
        return hit

    def __call__(self, depth: np.ndarray, legs) -> np.ndarray:
        return np.where(self.mask(depth, legs), np.float32(np.nan), depth)


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    t = np.clip((points - a) @ d / (d @ d), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[..., None] * d), axis=-1)
