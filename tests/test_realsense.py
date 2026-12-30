# SPDX-License-Identifier: Apache-2.0
"""RealSenseDepth against a stand-in for pyrealsense2: scale, stamps, resampling, and a camera that stops.

The driver has not been run on a real D435 by these tests.
"""
import sys
import time
import types
import unittest
from unittest import mock

import numpy as np

from perceptive.camera import FX, HEIGHT, WIDTH, CameraMount, Resampler, clip_range, normalize
from perceptive.depth_sources import RealSenseDepth


def fake_realsense(depth_mm, age=0.03, frames=10 ** 9):
    """pyrealsense2 as RealSenseDepth uses it, streaming one image ``frames`` times."""
    rs = types.ModuleType("pyrealsense2")
    left = [frames]

    class Frame:
        def get_frame_timestamp_domain(self):
            return "system"

        def get_timestamp(self):
            return (time.time() - age) * 1.0e3

        def get_data(self):
            return depth_mm

    class Pipeline:
        def start(self, config):
            height, width = depth_mm.shape
            sensor = types.SimpleNamespace(supports=lambda o: True, set_option=lambda o, v: None,
                                           get_depth_scale=lambda: 0.001)
            k = types.SimpleNamespace(fx=320.0, fy=320.0, ppx=width / 2 - 0.5, ppy=height / 2 - 0.5, width=width,
                                      height=height)
            stream = types.SimpleNamespace(as_video_stream_profile=lambda: types.SimpleNamespace(get_intrinsics=lambda: k))
            return types.SimpleNamespace(get_device=lambda: types.SimpleNamespace(first_depth_sensor=lambda: sensor),
                                         get_stream=lambda s: stream)

        def wait_for_frames(self, timeout):
            time.sleep(0.01)
            if left[0] <= 0:
                raise RuntimeError("Frame didn't arrive")
            left[0] -= 1
            return types.SimpleNamespace(get_depth_frame=Frame)

        def stop(self):
            left[0] = 0

    rs.pipeline, rs.config = Pipeline, lambda: types.SimpleNamespace(enable_device=lambda s: None,
                                                                     enable_stream=lambda *a: None)
    rs.stream = types.SimpleNamespace(depth="depth")
    rs.format = types.SimpleNamespace(z16="z16")
    rs.option = types.SimpleNamespace(emitter_enabled=0, global_time_enabled=1)
    rs.timestamp_domain = types.SimpleNamespace(system_time="system", global_time="global")
    return rs


class RealSenseTest(unittest.TestCase):
    def open(self, *args, **kwargs):
        with mock.patch.dict(sys.modules, {"pyrealsense2": fake_realsense(*args, **kwargs)}):
            source = RealSenseDepth()
        self.addCleanup(source.close)
        time.sleep(0.15)
        return source

    def test_depth_and_age(self):
        image = np.full((360, 640), 1500, np.uint16)
        image[:, :320] = 0
        stamp, depth = self.open(image).latest()
        self.assertEqual(depth.shape, (HEIGHT, WIDTH))
        np.testing.assert_allclose(depth[:, 34:], 1.5, atol=1.0e-6)
        self.assertTrue(np.isnan(depth[:, :31]).all())
        self.assertAlmostEqual(time.monotonic() - stamp, 0.03, delta=0.03)

    def test_a_stopped_camera_goes_stale(self):
        source = self.open(np.full((360, 640), 900, np.uint16), frames=3)
        stamp = source.latest()[0]
        time.sleep(0.2)
        self.assertEqual(source.latest()[0], stamp)
        self.assertGreater(time.monotonic() - stamp, 0.2)


class CameraTest(unittest.TestCase):
    def test_resampler_follows_the_rays(self):
        """A tilted plane seen by a wider sensor lands on the trained pixels' own depths, also with it upside down."""
        width, height, f = 848, 480, 425.0
        def plane(x, y):  # depth of the plane z = 1 + 0.3 x + 0.5 y at the ray (x, y, 1), image axes
            return 1.0 / (1.0 - 0.3 * x - 0.5 * y)
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        x, y = (u - 423.5) / f, (v - 239.5) / f
        tu, tv = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        expected = plane((tu - WIDTH / 2) / FX, (tv - HEIGHT / 2) / FX)
        for flipped, image in ((False, plane(x, y)), (True, plane(-x, -y))):
            out = Resampler(f, f, 423.5, 239.5, width, height, upside_down=flipped)(image)
            self.assertLess(np.nanmax(np.abs(out - expected)), 0.01)
            self.assertLess(np.isnan(out).mean(), 0.05)

    def test_holes_do_not_bleed(self):
        depth = np.full((HEIGHT, WIDTH), 1.0, np.float32)
        depth[10:13, 20:23] = np.nan
        out = normalize(clip_range(depth))
        self.assertTrue((out[10:13, 20:23] == 1.0).all())
        solid = np.ones_like(out, bool)
        solid[10:13, 20:23] = False
        solid &= clip_range(np.ones_like(depth)) < 2.0
        np.testing.assert_allclose(out[solid], 0.4, atol=1.0e-6)

    def test_mount(self):
        mount = CameraMount()
        self.assertAlmostEqual(mount.pitch_down_deg, 60.0, places=3)
        self.assertAlmostEqual(mount.moved(6.0, 0.01).pitch_down_deg, 66.0, places=3)
        self.assertAlmostEqual(mount.moved(6.0, 0.01).position[2], mount.position[2] + 0.01)


if __name__ == "__main__":
    unittest.main()
