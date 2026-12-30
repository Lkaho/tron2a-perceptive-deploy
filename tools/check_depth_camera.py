#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the depth camera's mount in params.yaml against level ground, before the terrain policy walks on it.

The map is only as good as the camera's pose on the base: one degree of pitch puts ground 0.6 m ahead 1 cm off.  Put the
robot on level, matt ground with both wheels touching (on the hoist is fine) and nothing but ground ahead for 1.5 m,
then

    python3 tools/check_depth_camera.py <robot-ip>

It reads the robot's state and the camera and sends no command.  It fits the ground in the depth image, compares it with
the IMU's vertical and the wheels' lowest point, and prints the mount that would make them agree.  A camera turned or
shifted sideways does not show on level ground: check that on a box edge.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from perceptive.camera import MAX_DEPTH, CameraMount, SelfFilter, clip_range  # noqa: E402
from perceptive.elevation_map import WHEEL_RADIUS  # noqa: E402
from perceptive.kinematics import legs_from_joints  # noqa: E402
from perceptive.rotations import cross, gravity_in_base  # noqa: E402

PARAMS = os.path.join(ROOT, "controllers", "model", "WF_TRON2A_PERCEPTIVE", "params.yaml")
PITCH_OK, ROLL_OK, HEIGHT_OK = 1.0, 1.0, 0.015  # deg, deg, m


@dataclasses.dataclass
class Result:
    pitch: float  # deg the camera really looks further down than the mount says
    roll: float  # deg it is really rolled to the right further than the mount says
    height: float  # m it really sits higher than the mount says
    flatness: float  # m, the median distance of the points from the fitted ground
    points: int
    mount: CameraMount  # the mount that agrees with the ground

    @property
    def good(self) -> bool:
        return abs(self.pitch) < PITCH_OK and abs(self.roll) < ROLL_OK and abs(self.height) < HEIGHT_OK


def check_mount(depth: np.ndarray, mount: CameraMount, quat, q) -> Result:
    """Compare ``mount`` with a (36, 64) z-depth image of level ground (m, NaN no return), the base's orientation and
    the ten joint angles, both wheels on the ground."""
    legs = legs_from_joints(q)
    depth = SelfFilter(mount)(clip_range(depth), legs)
    use = np.isfinite(depth) & (depth < 0.95 * MAX_DEPTH)
    if use.sum() < 200:
        raise ValueError(f"only {use.sum()} usable depth pixels: is the ground ahead in view?")
    points = depth[use][:, None] * mount.rays()[use]  # from the camera, base axes
    keep = np.ones(len(points), bool)
    for _ in range(8):  # least squares, then again without what lies off the plane
        middle = points[keep].mean(0)
        normal = np.linalg.svd(points[keep] - middle, full_matrices=False)[2][2]
        off = np.abs((points - middle) @ normal)
        keep = off < max(3.0 * np.median(off), 0.004)
    up = -gravity_in_base(quat)
    normal = normal * np.sign(normal @ up)
    above = float(-middle @ normal)  # the camera over the ground
    # The smallest turn that stands the ground's normal upright; its yaw cannot be seen.
    axis, cosine = cross(normal, up), float(normal @ up)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    fix = np.eye(3) + k + k @ k / (1.0 + cosine)
    floor = min(up @ leg.wheel for leg in legs) - WHEEL_RADIUS
    raise_by = floor + above - up @ np.asarray(mount.position)
    turned = fix @ mount.rotation
    w = math.sqrt(max(1.0 + np.trace(turned), 1.0e-9)) / 2.0
    quaternion = (w, *(float(v) / (4.0 * w) for v in (turned[2, 1] - turned[1, 2], turned[0, 2] - turned[2, 0],
                                                     turned[1, 0] - turned[0, 1])))
    fixed = CameraMount(tuple(float(v) for v in np.asarray(mount.position) + raise_by * up), quaternion)
    return Result(pitch=math.degrees(math.asin(axis[1])), roll=math.degrees(math.asin(axis[0])), height=float(raise_by),
                  flatness=float(np.median(off)), points=int(keep.sum()), mount=fixed)


def main() -> int:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("robot_ip", nargs="?", default="127.0.0.1")
    parser.add_argument("--params", default=PARAMS)
    parser.add_argument("--frames", type=int, default=30, help="depth frames to take the median of")
    args = parser.parse_args()

    from limxsdk.robot import Robot, RobotType

    from perceptive.depth_sources import RealSenseDepth

    with open(args.params) as f:
        camera = yaml.safe_load(f)["perceptive"]["camera"]
    mount = CameraMount(tuple(camera["position"]), tuple(camera["quaternion_wxyz"]))
    robot = Robot(RobotType.Tron2)
    if not robot.init(args.robot_ip):
        print("could not reach the robot")
        return 1
    seen: dict = {}
    robot.subscribeRobotState(lambda message: seen.__setitem__("q", np.array(message.q, float)))
    robot.subscribeImuData(lambda message: seen.__setitem__("quat", np.array(message.quat, float)))
    source = RealSenseDepth.from_params(args.params)
    try:
        frames, last, until = [], None, time.monotonic() + 15.0
        while len(frames) < args.frames and time.monotonic() < until:
            frame = source.latest()
            if frame is not None and frame[0] != last:
                last = frame[0]
                frames.append(frame[1])
            time.sleep(0.005)
    finally:
        source.close()
    if len(frames) < args.frames or len(seen) < 2:
        print(f"after 15 s: {len(frames)} depth frames, robot state {'q' in seen}, IMU {'quat' in seen}")
        return 1
    stack = np.stack(frames)
    often = np.isfinite(stack).mean(0) > 0.5
    depth = np.where(often, np.nanmedian(np.where(often, stack, 0.0), 0), np.nan)
    r = check_mount(depth, mount, seen["quat"], seen["q"])
    print(f"{r.points} ground pixels, {1000 * r.flatness:.0f} mm off a plane (median)")
    print(f"the camera against params.yaml: pitch {r.pitch:+.1f} deg (+ looks further down), roll {r.roll:+.1f} deg, "
          f"height {100 * r.height:+.1f} cm")
    if r.good:
        print("GOOD: within 1 deg and 1.5 cm")
        return 0
    print("NOT GOOD. If the ground is level and both wheels touch it, the mount that fits is\n"
          f"    position: [{', '.join(f'{v:.4f}' for v in r.mount.position)}]\n"
          f"    quaternion_wxyz: [{', '.join(f'{v:.5f}' for v in r.mount.quaternion_wxyz)}]")
    if abs(r.pitch) > 20.0 or abs(r.roll) > 20.0:
        print("That is far off: is the sensor upside down (camera: upside_down), or facing the other way?")
    return 2


if __name__ == "__main__":
    sys.exit(main())
