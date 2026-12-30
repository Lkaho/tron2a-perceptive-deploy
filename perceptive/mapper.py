# SPDX-License-Identifier: Apache-2.0
"""Depth frames into the wheel maps, beside the control loop or inside it."""
from __future__ import annotations

import queue
import threading

import numpy as np

from .camera import CameraMount, SelfFilter, clip_range, normalize
from .elevation_map import FrameElevation, WheelMaps
from .kinematics import legs_from_joints
from .rotations import gravity_in_base, yaw_of


class Mapper:
    """Turns each depth frame into heights and folds them into ``maps`` at the pose the frame was taken from.

    The elevation network takes a few milliseconds, more than a 500 Hz tick, so on the robot a worker thread runs it and
    ``collect`` folds the result in one or two control steps later.  Not threaded, ``submit`` does it all, as the
    training did.  The maps are only ever touched by the caller's thread.
    """

    def __init__(self, elevation_path: str, mount: CameraMount, *, self_filter: bool = True, threaded: bool = True,
                 seed: int = 0):
        self.elevation = FrameElevation(elevation_path, mount)
        self.maps = WheelMaps(np.random.default_rng(seed))
        self.filter = SelfFilter(mount) if self_filter else None
        self.generation = 0
        self.fused = 0
        self._done: queue.Queue = queue.Queue()
        self._todo: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        if threaded:
            self._todo = queue.Queue(maxsize=1)
            self._thread = threading.Thread(target=self._work, name="elevation", daemon=True)
            self._thread.start()

    def reset(self) -> None:
        self.generation += 1
        self.maps.reset()
        self.fused = 0

    def frame(self, depth: np.ndarray, q) -> np.ndarray:
        """(36, 64) the network's input from z-depth in metres (NaN: no return) and the joint angles at that time."""
        depth = clip_range(depth)
        if self.filter is not None:
            depth = self.filter(depth, legs_from_joints(q))
        return normalize(depth)

    def _process(self, job: tuple) -> tuple:
        generation, depth, position, quat, q = job
        heights, variances = self.elevation(self.frame(depth, q), gravity_in_base(quat))
        return generation, position, yaw_of(quat), heights, variances

    def _work(self) -> None:
        while (job := self._todo.get()) is not None:
            self._done.put(self._process(job))

    def close(self) -> None:
        """End the worker: a thread still inside ONNX Runtime aborts the interpreter on its way out."""
        if self._thread is not None:
            self._todo.put(None)
            self._thread.join(timeout=2.0)
            self._thread = None

    def submit(self, depth: np.ndarray, position, quat, q, wait: bool = False) -> bool:
        """Hand a frame over with the base's position and orientation and the joint angles when it was taken.
        False when the worker is still busy with the last one: the frame is dropped."""
        job = (self.generation, np.asarray(depth), np.array(position, float), np.array(quat, float), np.array(q, float))
        if self._todo is None or wait:
            self._done.put(self._process(job))
            return True
        try:
            self._todo.put_nowait(job)
        except queue.Full:
            return False
        return True

    def collect(self, position, quat) -> int:
        """Keep the maps around the base's pose now and fold in every frame that is ready; how many."""
        self.maps.recentre(position, yaw_of(quat))
        count = 0
        while True:
            try:
                generation, position, yaw, heights, variances = self._done.get_nowait()
            except queue.Empty:
                return count
            if generation != self.generation:  # from before a reset
                continue
            self.maps.fuse(position, yaw, self.elevation.grid, heights, variances)
            self.fused += 1
            count += 1
