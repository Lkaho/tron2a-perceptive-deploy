# SPDX-License-Identifier: Apache-2.0
"""The height map the robot builds as it walks, and the wheel patch the policy reads from it.

Every fifth control step one depth frame goes through ``FrameElevation``: its points, turned level about gravity, are
binned on a 41 x 37 grid of 2.5 cm cells ahead of the base, and a small U-Net returns each cell's height over the base
and its variance.  ``WheelMaps`` keeps two world-anchored grids, one around each wheel's track, and folds those
estimates in at the pose the frame was taken from, by AME-2's probabilistic winner-take-all (arXiv 2601.08485, V-C): a
map cell takes the new estimate with the probability its precision has of the two.  The policy reads, at 93 points
around each wheel, the wheel's height over the mapped ground and how uncertain the map is there.

Because the map stays put in the odometry's world and is read back in it, only the drift between seeing the ground and
stepping on it matters, not the drift since start.
"""
from __future__ import annotations

import numpy as np

from .camera import MAX_DEPTH, CameraMount
from .rotations import level_rotation

FAR = 0.99  # a normalized depth from here on is no return
PATCH_X = np.arange(-0.15, 0.60 + 1.0e-9, 0.025)
PATCH_Y = (0.0, 0.06, -0.06)
PATCH_OFFSETS = np.array([(x, y) for y in PATCH_Y for x in PATCH_X], dtype=np.float32)  # (93, 2)
PATCH_MAX_DISTANCE = 0.6
WHEEL_RADIUS = 0.1


def inference_session(path: str):
    """An ONNX Runtime session on one CPU thread, as the other controllers run theirs."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


class FrameElevation:
    """One normalized depth frame to the grid's heights over the base and their variances."""

    def __init__(self, path: str, mount: CameraMount):
        self.session = inference_session(path)
        meta = self.session.get_modelmeta().custom_metadata_map
        x0, y0, cell, nx, ny = meta["grid"].split(",")
        self.x0, self.y0, self.cell, self.nx, self.ny = float(x0), float(y0), float(cell), int(nx), int(ny)
        self.low, self.high = (float(v) for v in meta["height_range"].split(","))
        self.position = np.asarray(mount.position, dtype=np.float32)
        self.rays = mount.rays().astype(np.float32)

    @property
    def grid(self) -> tuple[float, float, float, int, int]:
        return self.x0, self.y0, self.cell, self.nx, self.ny

    def points(self, frame: np.ndarray, gravity) -> np.ndarray:
        """(36, 64, 3) the frame's points in the yaw frame from the base."""
        base = self.position + (frame * np.float32(MAX_DEPTH))[..., None] * self.rays
        return base @ level_rotation(gravity).astype(np.float32).T

    def channels(self, frame: np.ndarray, gravity) -> np.ndarray:
        """(1, 4, nx, ny) per cell: the highest and the lowest point (0 where none), log(1 + count), any or none."""
        points = self.points(frame, gravity)[frame < FAR]
        ix = np.rint((points[:, 0] - np.float32(self.x0)) / np.float32(self.cell)).astype(int)
        iy = np.rint((points[:, 1] - np.float32(self.y0)) / np.float32(self.cell)).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        flat, z = ix[ok] * self.ny + iy[ok], np.clip(points[ok, 2], self.low, self.high)
        cells = self.nx * self.ny
        high, low = np.full(cells, -np.inf, np.float32), np.full(cells, np.inf, np.float32)
        np.maximum.at(high, flat, z)
        np.minimum.at(low, flat, z)
        count = np.bincount(flat, minlength=cells).astype(np.float32)
        seen = count > 0
        out = np.stack((np.where(seen, high, 0.0), np.where(seen, low, 0.0), np.log1p(count), seen))
        return out.astype(np.float32).reshape(1, 4, self.nx, self.ny)

    def __call__(self, frame: np.ndarray, gravity) -> tuple[np.ndarray, np.ndarray]:
        """(nx, ny) heights over the base along gravity, m, and (nx, ny) their variances, m^2."""
        elevation, log_variance = self.session.run(None, {"channels": self.channels(frame, gravity)})
        return elevation[0], np.exp(log_variance[0])


# The maps' arithmetic is the training's, in its order and in float32: a cell's centre can lie on the border of two of the
# frame's cells (it does for a robot facing along the grid), and then the last bit decides which one it takes.
def _pose(position, yaw: float) -> tuple[np.ndarray, np.float32, np.float32]:
    yaw = np.float32(yaw)
    return np.asarray(position, dtype=np.float32), np.cos(yaw), np.sin(yaw)


def _world(root: np.ndarray, c: np.float32, s: np.float32, ahead: np.ndarray, left: np.ndarray) -> np.ndarray:
    """(n, 2) the world points ``ahead`` and to the ``left`` of the base."""
    return np.stack((root[0] + c * ahead - s * left, root[1] + s * ahead + c * left), -1)


class WheelMaps:
    """A 1.7 m square of 2.5 cm cells around each wheel's track, fixed in the odometry's world.

    A grid moves by whole cells, its content with it, once the point 0.3 m ahead of the base on its wheel's track
    strays more than ``SLACK`` cells from its middle.  A cell never seen is NaN.
    """

    CELL, SIZE, TRACK, AHEAD, SLACK = 0.025, 68, 0.2, 0.3, 4
    PRIOR_VARIANCE = 1.0

    def __init__(self, rng=None):
        """``rng``: a numpy Generator for the winner-take-all's draws."""
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.side = np.array([self.TRACK, -self.TRACK], np.float32)
        self.reset()

    def reset(self) -> None:
        self.height = np.full((2, self.SIZE, self.SIZE), np.nan, np.float32)
        self.variance = np.full_like(self.height, np.nan)
        self.origin = np.zeros((2, 2), int)  # the world cell of each grid's [0, 0]
        self.placed = False

    def recentre(self, position, yaw: float) -> None:
        """Keep the grids around the wheels' tracks at the base's pose now: call it every control step."""
        root, c, s = _pose(position, yaw)
        centre = _world(root, c, s, np.full(2, self.AHEAD, np.float32), self.side)
        for k in range(2):
            wanted = np.floor(centre[k] / self.CELL).astype(int) - self.SIZE // 2
            shift = wanted - self.origin[k]
            if self.placed and np.abs(shift).max() <= self.SLACK:
                continue
            for grid in (self.height, self.variance):
                moved = np.full((self.SIZE, self.SIZE), np.nan, np.float32)
                if self.placed:
                    (a0, a1, b0, b1), (c0, c1, d0, d1) = (self._overlap(shift[0]) + self._overlap(shift[1]),
                                                          self._overlap(-shift[0]) + self._overlap(-shift[1]))
                    moved[c0:c1, d0:d1] = grid[k, a0:a1, b0:b1]
                grid[k] = moved
            self.origin[k] = wanted
        self.placed = True

    def _overlap(self, shift: int) -> tuple[int, int]:
        """The rows of the old grid that stay when it moves by ``shift``."""
        low = min(max(int(shift), 0), self.SIZE)
        return low, max(min(self.SIZE + int(shift), self.SIZE), low)

    def fuse(self, position, yaw: float, grid: tuple, elevation: np.ndarray, variance: np.ndarray) -> None:
        """Fold one frame's estimates in, at the base's ``position`` and ``yaw`` when the frame was taken."""
        x0, y0, cell, nx, ny = grid
        root, c, s = _pose(position, yaw)
        centres = np.arange(self.SIZE, dtype=np.float32) + 0.5
        draws = self.rng.random((2, self.SIZE, self.SIZE), dtype=np.float32)
        for k in range(2):
            origin = self.origin[k].astype(np.float32)
            dx = ((origin[0] + centres) * self.CELL - root[0])[:, None]
            dy = ((origin[1] + centres) * self.CELL - root[1])[None, :]
            i = np.rint((c * dx + s * dy - x0) / cell).astype(int)
            j = np.rint((c * dy - s * dx - y0) / cell).astype(int)
            inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            i, j = np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)
            z, v = elevation[i, j] + root[2], variance[i, j]
            prior = self.variance[k]
            known = np.isfinite(prior)
            old = np.where(known, prior, np.float32(1.0))
            measured = np.where(known, np.maximum(v, 0.5 * old), v)
            valid = inside & np.isfinite(z) & np.isfinite(v)
            valid &= ~known | (measured < 1.5 * old) | (measured < 0.04)
            take = np.where(known, old / (old + measured), np.float32(1.0))
            win = valid & (draws[k] < take)
            self.height[k] = np.where(win, z, self.height[k])
            self.variance[k] = np.where(win, measured, self.variance[k])

    def sample(self, k: int, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Wheel ``k``'s heights and variances at world points (n, 2); NaN where unseen or outside."""
        cell = np.floor(xy / self.CELL).astype(int) - self.origin[k]
        inside = ((cell >= 0) & (cell < self.SIZE)).all(-1) & self.placed
        cell = np.clip(cell, 0, self.SIZE - 1)
        nan = np.float32(np.nan)
        return (np.where(inside, self.height[k, cell[:, 0], cell[:, 1]], nan),
                np.where(inside, self.variance[k, cell[:, 0], cell[:, 1]], nan))

    def patch(self, position, yaw: float, wheels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the policy reads around the wheels at the pose they are given in.

        Args:
            position, yaw: The base's now.
            wheels: (2, 3) the wheels' centres in the odometry's world, left first.

        Returns:
            (186,) each wheel's height over the ground at its points less its radius, at most PATCH_MAX_DISTANCE - 0.1:
            0 on level ground, negative before a step up, positive over a gap.  Unseen ground reads as the lower
            wheel's floor.  (186,) the variances, 1 m^2 unseen.  (186,) bool, seen.
        """
        root, c, s = _pose(position, yaw)
        rel = np.asarray(wheels, dtype=np.float32) - root
        ahead, left = c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]
        height = root[2] + rel[:, 2]
        floor = height.min() - np.float32(WHEEL_RADIUS)
        reading, variance, seen = [], [], []
        for k in range(2):
            points = _world(root, c, s, ahead[k] + PATCH_OFFSETS[:, 0], left[k] + PATCH_OFFSETS[:, 1])
            ground, var = self.sample(k, points)
            known = np.isfinite(ground)
            ground = np.where(known, ground, floor)
            reading.append(np.minimum(height[k] - ground, PATCH_MAX_DISTANCE) - WHEEL_RADIUS)
            variance.append(np.where(known & np.isfinite(var), var, self.PRIOR_VARIANCE))
            seen.append(known)
        return np.concatenate(reading), np.concatenate(variance), np.concatenate(seen)
