# SPDX-License-Identifier: Apache-2.0
"""A MuJoCo WF_TRON2A behind the LimX SDK's Robot interface, with its depth camera.

The controller subscribes to state, IMU and gamepad and publishes motor commands exactly as on the robot; ``tick``
delivers one 500 Hz round of messages and then runs the physics under the command it got back.  The motors' PD runs every
physics step (1 kHz), as it runs in the motors.

The robot is tron2-robot-description's own model (Apache-2.0, not part of this repository), with the rotor inertias the
policy trained with and the joints' friction off.
"""
from __future__ import annotations

import dataclasses
import math
import os

import mujoco
import numpy as np
from limxsdk import datatypes

from perceptive import camera as cam
from perceptive.rotations import yaw_of

from .terrain import DEPTH_GROUP, WHEEL_RADIUS, Terrain

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JOINTS = tuple(f"{name}_{side}_Joint" for side in "LR"
               for name in ("proximal_pitch", "proximal_roll", "proximal_yaw", "knee", "wheel"))
ARMATURE = {"proximal_yaw": 0.0169834, "wheel": 0.0110718}
LEG_ARMATURE = 0.0685894
PHYSICS_DT = 0.001
ROBOT_GROUP = 1


def find_model(path: str | None = None) -> str:
    """robot.xml: ``path``, or $TRON2_DESCRIPTION's, or a tron2_mujoco_sim checkout's beside this repository."""
    tail = os.path.join("tron2a", "WF_TRON2A", "xml", "robot.xml")
    tries = [path] if path else []
    if os.environ.get("TRON2_DESCRIPTION"):
        tries.append(os.path.join(os.environ["TRON2_DESCRIPTION"], tail))
    tries += [os.path.join(os.path.dirname(ROOT), *folder, tail)
              for folder in (("tron2_mujoco_sim", "robot-description"), ("tron2-robot-description",))]
    for candidate in tries:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError("no robot.xml: clone https://github.com/limxdynamics/tron2-robot-description and set "
                            "TRON2_DESCRIPTION to it (looked at " + ", ".join(tries) + ")")


@dataclasses.dataclass
class DepthCamera:
    """What the simulated camera does to a frame.

    ``ideal`` is the training's camera: the trained image, the ground alone, no delay.  ``d435`` is a real one's chain:
    a 640 x 360 image that sees the robot's legs, 30 frames a second, each handed over ``delay`` late, millimetre steps,
    stereo noise growing with the square of the distance, holes at edges and at random, through the same resampling and
    self filter as on the robot.
    """

    kind: str = "ideal"
    delay: float = 0.05  # s from exposure to use, d435 only
    rate: float = 30.0
    noise: float = 0.004  # m at 1 m, 1 sigma
    holes: float = 0.05
    fov: tuple[float, float] = (87.0, 58.0)
    size: tuple[int, int] = (640, 360)


class SimRobot:
    def __init__(self, terrain: Terrain, model_path: str | None = None, camera: DepthCamera | None = None,
                 mount: cam.CameraMount | None = None, seed: int = 0):
        self.terrain, self.camera = terrain, camera or DepthCamera()
        self.rng = np.random.default_rng(seed)
        self.mount = mount or cam.CameraMount()
        self.model = self._model(find_model(model_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        joints = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        if min(joints) < 0:
            raise ValueError(f"the model lacks some of {JOINTS}")
        self.qpos, self.qvel = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        motor = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.motors = np.array([motor[j] for j in joints])
        self.limits = m.actuator_ctrlrange[self.motors, 1].copy()
        free = int(np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
        self.base = int(m.jnt_bodyid[free])
        self.base_q, self.base_v = int(m.jnt_qposadr[free]), int(m.jnt_dofadr[free])
        self.wheels = [int(m.jnt_bodyid[joints[4]]), int(m.jnt_bodyid[joints[9]])]
        self.accel = m.sensor("sim_accel").adr[0]
        self.callbacks: dict[str, object] = {}
        self.command = None
        self.torque = np.zeros(10)
        self.pinned: tuple[np.ndarray, np.ndarray] | None = None
        self.time = 0.0
        self.renderer = None
        self.frames: list[tuple[float, np.ndarray]] = []
        self.next_frame = 0.0
        self.contacts: set[int] = set()

    # -------------------------------------------------------------------- model
    def _model(self, path: str) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(path)
        spec.option.timestep = PHYSICS_DT
        for geom in list(spec.worldbody.geoms):  # the model's own floor
            spec.delete(geom)
        for joint in spec.joints:
            if joint.name not in JOINTS:
                continue
            part = joint.name.rsplit("_", 2)[0]
            joint.armature = ARMATURE.get(part, LEG_ARMATURE)
            joint.damping, joint.frictionloss = 0.0 * np.asarray(joint.damping), 0.0
        for geom in spec.geoms:
            # The robot touches the ground, not itself; a wheel by its cylinder, not by its mesh's hull.
            wheel_mesh = geom.parent.name.startswith("wheel") and geom.type == mujoco.mjtGeom.mjGEOM_MESH
            solid = not wheel_mesh and bool(geom.contype or geom.conaffinity)
            geom.contype, geom.conaffinity, geom.group = int(solid), 0, ROBOT_GROUP
        base = next(j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE).parent
        site = base.add_site()
        site.name = "sim_imu"
        sensor = spec.add_sensor()
        sensor.name, sensor.type = "sim_accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER
        sensor.objtype, sensor.objname = mujoco.mjtObj.mjOBJ_SITE, "sim_imu"
        # MuJoCo's camera looks along its -z with y up: x is the mount's -y, y its z.
        turn = self.mount.rotation
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.stack((-turn[:, 1], turn[:, 2], -turn[:, 0]), 1).ravel())
        eye = base.add_camera()
        eye.name, eye.pos, eye.quat = "sim_depth", list(self.mount.position), list(quat)
        eye.fovy = cam.VERTICAL_FOV_DEG if self.camera.kind == "ideal" else self.camera.fov[1]
        spec.visual.quality.offsamples = 0
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        self.terrain.build(spec)
        model = spec.compile()
        extent = float(model.stat.extent)
        model.vis.map.znear, model.vis.map.zfar = 0.03 / extent, 50.0 / extent
        return model

    # -------------------------------------------------------------------- the SDK's side
    def subscribeRobotState(self, callback):
        self.callbacks["state"] = callback

    def subscribeImuData(self, callback):
        self.callbacks["imu"] = callback

    def subscribeSensorJoy(self, callback):
        self.callbacks["joy"] = callback

    def subscribeDiagnosticValue(self, callback):
        self.callbacks["diagnostic"] = callback

    def publishRobotCmd(self, cmd):
        self.command = tuple(np.array(v, float) for v in (cmd.q, cmd.dq, cmd.tau, cmd.Kp, cmd.Kd))
        return True

    def clock(self) -> float:
        return self.time

    def send_state(self) -> None:
        d = self.data
        stamp = int(self.time * 1.0e9)
        state, imu = datatypes.RobotState(), datatypes.ImuData()
        state.stamp = imu.stamp = stamp
        state.q, state.dq = d.qpos[self.qpos].tolist(), d.qvel[self.qvel].tolist()
        state.tau, state.motor_names = self.torque.tolist(), list(JOINTS)
        imu.quat = d.qpos[self.base_q + 3:self.base_q + 7].tolist()
        imu.gyro = d.qvel[self.base_v + 3:self.base_v + 6].tolist()
        imu.acc = d.sensordata[self.accel:self.accel + 3].tolist()
        self.callbacks["state"](state)
        self.callbacks["imu"](imu)

    def send_joystick(self, axes=(0.0,) * 4, buttons=(0,) * 6) -> None:
        joy = datatypes.SensorJoy()
        joy.stamp, joy.axes, joy.buttons = int(self.time * 1.0e9), list(axes), list(buttons)
        self.callbacks["joy"](joy)

    # -------------------------------------------------------------------- physics
    def step(self, seconds: float = 0.002) -> None:
        """Run the physics under the last command; ``contacts`` collects the bodies that touched the ground."""
        d = self.data
        self.contacts = set()
        for _ in range(int(round(seconds / PHYSICS_DT))):
            if self.command is not None:
                q, dq, tau, kp, kd = self.command
                torque = kp * (q - d.qpos[self.qpos]) + kd * (dq - d.qvel[self.qvel]) + tau
                self.torque = np.clip(torque, -self.limits, self.limits)
                d.ctrl[self.motors] = self.torque
            mujoco.mj_step(self.model, d)
            if self.pinned is not None:
                self._hold()
            for k in range(d.ncon):
                a, b = (int(self.model.geom_bodyid[g]) for g in (d.contact[k].geom1, d.contact[k].geom2))
                if 0 in (a, b):
                    self.contacts.add(max(a, b))
        self.time += seconds

    def _hold(self) -> None:
        self.data.qpos[self.base_q:self.base_q + 3], self.data.qpos[self.base_q + 3:self.base_q + 7] = self.pinned
        self.data.qvel[self.base_v:self.base_v + 6] = 0.0

    def hang(self, position, yaw: float, q=None) -> None:
        """Hold the base still at a pose, as the hoist does, from now until ``release``."""
        self.pinned = (np.asarray(position, float), np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))
        if q is not None:
            self.data.qpos[self.qpos] = q
            self.data.qvel[:] = 0.0
        self._hold()
        mujoco.mj_forward(self.model, self.data)

    def release(self) -> None:
        self.pinned = None

    # -------------------------------------------------------------------- truth
    def position(self) -> np.ndarray:
        return self.data.qpos[self.base_q:self.base_q + 3].copy()

    def quat(self) -> np.ndarray:
        return self.data.qpos[self.base_q + 3:self.base_q + 7].copy()

    def yaw(self) -> float:
        return yaw_of(self.quat())

    def tilt(self) -> float:
        return math.degrees(math.acos(min(max(self.data.xmat[self.base].reshape(3, 3)[2, 2], -1.0), 1.0)))

    def wheel_centres(self) -> np.ndarray:
        return np.array([self.data.xpos[i] for i in self.wheels])

    def ground_clearance(self) -> float:
        """The lower wheel's height over the ground, m."""
        w = self.wheel_centres()
        return float((w[:, 2] - WHEEL_RADIUS - self.terrain.at(w[:, :2])).min())

    # -------------------------------------------------------------------- depth: perceptive.depth_sources' interface
    def latest(self):
        if self.camera.kind == "ideal":
            return self.time, self._render(cam.WIDTH, cam.HEIGHT, robot=False)
        ready = [f for f in self.frames if f[0] <= self.time - self.camera.delay + 1.0e-9]
        return ready[-1] if ready else None

    def expose(self) -> None:
        """The d435's shutter: call every tick."""
        if self.camera.kind == "ideal" or self.time + 1.0e-9 < self.next_frame:
            return
        self.next_frame = self.time + 1.0 / self.camera.rate
        c = self.camera
        width, height = c.size
        depth = self._render(width, height, robot=True)
        rows, cols = np.gradient(depth)
        edge = np.hypot(rows, cols) > 0.05 * depth
        depth = depth + self.rng.normal(0.0, 1.0, depth.shape) * c.noise * depth ** 2
        depth = np.where((depth > 6.0) | edge | (self.rng.random(depth.shape) < c.holes), 0.0, np.round(depth, 3))
        # The render's pixels are square: its focal length follows the vertical field, and the sides past the sensor's
        # own horizontal field have no return.
        f = height / (2.0 * math.tan(math.radians(c.fov[1]) / 2.0))
        reach = f * math.tan(math.radians(c.fov[0]) / 2.0)
        depth[:, np.abs(np.arange(width) + 0.5 - width / 2.0) > reach] = 0.0
        if not hasattr(self, "resample"):
            self.resample = cam.Resampler(f, f, width / 2.0 - 0.5, height / 2.0 - 0.5, width, height)
        self.frames = [*self.frames[-4:], (self.time, self.resample(depth))]

    def _render(self, width: int, height: int, robot: bool) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
            self.renderer.enable_depth_rendering()
            self.view = mujoco.MjvOption()
            self.view.geomgroup[:] = 0
            self.view.geomgroup[DEPTH_GROUP] = 1
            self.view.geomgroup[ROBOT_GROUP] = int(robot)
        self.renderer.update_scene(self.data, camera="sim_depth", scene_option=self.view)
        return self.renderer.render().copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
