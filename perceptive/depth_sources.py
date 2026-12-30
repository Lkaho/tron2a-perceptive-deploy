# SPDX-License-Identifier: Apache-2.0
"""Where depth frames come from.

A source has ``latest() -> (stamp, depth) | None``: the newest frame, its time on the controller's clock (seconds) and
its (36, 64) z-depth in metres on the trained image, NaN where there is no return; and ``close()``.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import yaml

from .camera import Resampler


class RealSenseDepth:
    """An Intel RealSense D435 through pyrealsense2, resampled to the trained image on its own thread."""

    def __init__(self, stream=(640, 360, 30), serial: str = "", upside_down: bool = False, clock=time.monotonic):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("the depth camera needs pyrealsense2 (pip install pyrealsense2)") from exc
        width, height, rate = (int(v) for v in stream)
        self.clock = clock
        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(str(serial))
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, rate)
        profile = self.pipeline.start(config)
        sensor = profile.get_device().first_depth_sensor()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1)
        if sensor.supports(rs.option.global_time_enabled):
            sensor.set_option(rs.option.global_time_enabled, 1)
        self.scale = float(sensor.get_depth_scale())
        k = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.resample = Resampler(k.fx, k.fy, k.ppx, k.ppy, k.width, k.height, upside_down)
        self._host_time = (rs.timestamp_domain.system_time, rs.timestamp_domain.global_time)
        self._latest = None
        self._stop = False
        self._thread = threading.Thread(target=self._read, name="depth", daemon=True)
        self._thread.start()

    @classmethod
    def from_params(cls, path: str) -> RealSenseDepth:
        """The camera a params.yaml's ``perceptive: camera:`` describes."""
        with open(path) as f:
            camera = yaml.safe_load(f)["perceptive"]["camera"]
        return cls(camera["stream"], camera["serial"], camera["upside_down"])

    def _read(self) -> None:
        while not self._stop:
            try:
                frame = self.pipeline.wait_for_frames(1000).get_depth_frame()
            except RuntimeError:  # no frame within a second: latest() goes stale and the controller sees it
                continue
            if not frame:
                continue
            age = 0.0
            if frame.get_frame_timestamp_domain() in self._host_time:
                age = min(max(time.time() - frame.get_timestamp() * 1.0e-3, 0.0), 0.2)
            stamp = self.clock() - age
            depth = np.asanyarray(frame.get_data()).astype(np.float32) * self.scale
            self._latest = (stamp, self.resample(depth))

    def latest(self):
        return self._latest

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
        self.pipeline.stop()
