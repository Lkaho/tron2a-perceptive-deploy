# SPDX-License-Identifier: Apache-2.0
"""WF_TRON2A on the terrain policy: stairs, gaps and bars, on a height map built from the waist depth camera.

It keeps WheelfootController's modes, gamepad and SDK plumbing and replaces what happens in WALK:

    500 Hz  odometry from the IMU and the legs; joint targets held inside the torque limits
     50 Hz  wheel patch off the map, observation, policy
     10 Hz  one depth frame through the elevation network and into the map

The left stick is speed.  The right stick turns the heading the robot holds: the policy trained on a yaw rate that comes
from a heading error, so letting go of the stick means "keep facing this way".
"""
import os
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from perceptive.camera import CameraMount
from perceptive.elevation_map import WHEEL_RADIUS
from perceptive.kinematics import legs_from_joints
from perceptive.mapper import Mapper
from perceptive.odometry import KinematicOdometry, PoseHistory
from perceptive.policy import TerrainPolicy
from perceptive.rotations import gravity_in_base, quat_to_matrix, wrap, yaw_of

from .WheelfootController import WheelfootController


class PerceptiveWheelfootController(WheelfootController):
    def __init__(self, model_dir, robot, robot_type, start_controller=False, use_pygame_joystick=False,
                 depth_source=None, clock=time.monotonic, seed=0):
        """``depth_source``: perceptive.depth_sources' interface.  ``clock``: seconds, the depth stamps' clock too."""
        self.clock = clock
        self.depth_source = depth_source
        self.seed = seed
        self.state_time = self.imu_time = None
        super().__init__(model_dir, robot, robot_type, start_controller, use_pygame_joystick)

    # ------------------------------------------------------------------ setup
    def load_config(self, config_file):
        super().load_config(config_file)
        self.cfg = self.read_perceptive(config_file)
        mount = self.cfg["camera"]
        self.mount = CameraMount(tuple(mount["position"]), tuple(mount["quaternion_wxyz"]))
        c = self.control_cfg
        self.kp = np.array([c["leg_joint_stiffness"]] * 2 + [c["light_joint_stiffness"], c["leg_joint_stiffness"], 0.0])
        self.kd = np.array([c["leg_joint_damping"]] * 2 + [c["light_joint_damping"], c["leg_joint_damping"],
                                                          c["wheel_joint_damping"]])
        self.torque_limit = np.array([c["leg_joint_torque_limit"]] * 2 + [
            c["light_joint_torque_limit"], c["leg_joint_torque_limit"], c["wheel_joint_torque_limit"]])
        self.kp, self.kd, self.torque_limit = (np.tile(v, 2) for v in (self.kp, self.kd, self.torque_limit))
        # The IMU's vectors into the base's, as WheelfootController applies the same offsets.
        self.imu_to_base = Rotation.from_euler("zyx", self.imu_orientation_offset)
        self.odometry = KinematicOdometry(self.cfg["odometry"]["contact_force"])
        self.poses = PoseHistory()
        self.targets = np.zeros(10)
        self.command = np.zeros(3)
        self.heading_target = 0.0
        self.step = None  # control steps since WALK began
        self.next_step = 0.0
        self.last_frame = None
        self.last_update = None
        self.relock_heading = False
        self.warned = set()

    def read_perceptive(self, config_file):
        """params.yaml's ``perceptive`` section."""
        with open(config_file) as f:
            return yaml.safe_load(f)["perceptive"]

    def initialize_onnx_models(self):
        folder = os.path.dirname(self.config_file)
        self.policy = TerrainPolicy(self.model_policy, self.init_joint_angles, self.cfg["symmetry_sign"])
        self.mapper = Mapper(os.path.join(folder, "elevation.onnx"), self.mount,
                             self_filter=self.cfg["camera"]["self_filter"],
                             threaded=self.cfg["mapping"]["worker_thread"], seed=self.seed)

    # ------------------------------------------------------------------ inputs
    def robot_state_callback(self, robot_state):
        super().robot_state_callback(robot_state)
        self.state_time = self.clock()

    def imu_data_callback(self, imu_data):
        super().imu_data_callback(imu_data)
        self.imu_time = self.clock()

    def read_state(self):
        """The newest state in the base frame: quaternion (w, x, y, z), gyro, accelerometer, q, dq, tau."""
        x, y, z, w = self.imu_data.quat
        base = (Rotation.from_quat([x, y, z, w]) * self.imu_to_base.inv()).as_quat()
        turn = self.imu_to_base.as_matrix()
        state = self.robot_state
        return {"quat": np.array([base[3], base[0], base[1], base[2]]), "gyro": turn @ np.asarray(self.imu_data.gyro),
                "accel": turn @ np.asarray(self.imu_data.acc), "q": np.asarray(state.q, float),
                "dq": np.asarray(state.dq, float), "tau": np.asarray(state.tau, float)}

    def stale(self, now):
        """Which input has stopped arriving, or None."""
        limit = self.cfg["safety"]["max_state_age"]
        for name, stamp in (("RobotState", self.state_time), ("IMU", self.imu_time)):
            if stamp is None or now - stamp > limit:
                return name
        return None

    # ------------------------------------------------------------------ modes
    def why_not_start(self):
        """What still keeps "start" from being safe, or None."""
        now, safety = self.clock(), self.cfg["safety"]
        late = self.stale(now)
        if late:
            return f"{late} 没有更新"
        if self.mode != "STAND" or self.stand_percent < 1:
            return "先按 L1 + ○ 并等待进零位完成"
        state = self.read_state()
        legs = [i for i in range(10) if (i + 1) % 5 != 0]
        off = np.abs(state["q"] - self.init_joint_angles)[legs].max()
        if off > safety["stand_tolerance"]:
            return f"腿离站姿还差 {off:.2f} rad"
        frame = self.depth_source.latest() if self.depth_source is not None else None
        if frame is None or now - frame[0] > safety["max_depth_age"]:
            return "没有新的深度图"
        return None

    def _process_joystick(self, buttons, axes, r1_state_attr):
        buttons = list(buttons)
        pressed = [i < len(buttons) and buttons[i] for i in (self.JOY_BTNS["L1"], self.JOY_BTNS["TRIANGLE"])]
        if all(pressed) and self.mode != "WALK":
            reason = self.why_not_start()
            if reason:
                self.warn("start", f"L1 + △: 不能启动：{reason}")
                buttons[self.JOY_BTNS["TRIANGLE"]] = 0
        else:
            self.warned.discard("start")
        super()._process_joystick(buttons, axes, r1_state_attr)

    def _clear_history(self):
        """R1 while walking: hold the heading the robot has now.  The policy's own history is cleared when WALK begins
        (begin_walk); emptying it under a walking robot would only blind its velocity estimate."""
        self.relock_heading = True

    def warn(self, key, text):
        """Print once until ``key`` is discarded from ``warned``."""
        if key not in self.warned:
            self.warned.add(key)
            print(f"\033[33m{text}\033[0m")

    def stop(self, reason):
        print(f"\033[31m停止控制，转入阻尼：{reason}\033[0m")
        self.start_controller = False
        self.mode = "IDLE"
        self._clear_commands()

    def close(self):
        self.mapper.close()

    def update(self):
        now = self.clock()
        if self.mode == "WALK" and self.last_update is not None and now - self.last_update > 5.0 / self.loop_frequency:
            self.warn("rate", f"控制循环跟不上：两次更新相隔 {1000.0 * (now - self.last_update):.0f} ms")
        self.last_update = now
        if self.robot_state_received and self.imu_time is not None:
            state = self.read_state()
            self.odometry.update(now, state["quat"], state["gyro"], state["accel"], state["q"], state["dq"], state["tau"])
            self.poses.push(now, self.odometry.position, state["quat"], state["q"])
        if self.mode == "WALK":
            late = self.stale(now)
            tilt = np.degrees(np.arccos(np.clip(-gravity_in_base(state["quat"])[2], -1.0, 1.0))) if not late else 0.0
            if late:
                self.stop(f"{late} 超过 {self.cfg['safety']['max_state_age']} s 没有更新")
            elif tilt > self.cfg["safety"]["max_tilt_deg"]:
                self.stop(f"机身倾斜 {tilt:.0f}°")
        if self.mode != "WALK":
            self.step = None
        super().update()

    # ------------------------------------------------------------------ WALK
    def begin_walk(self, yaw):
        # Hanging, no wheel is loaded and the odometry runs on the accelerometer alone: start it over from here.
        self.odometry.reset()
        self.poses.clear()
        self.policy.reset()
        self.mapper.reset()
        self.command[:] = 0.0
        self.heading_target = yaw
        self.relock_heading = False
        self.last_frame = None
        self.step, self.next_step = 0, self.clock()

    def handle_walk_mode(self):
        state = self.read_state()
        if self.step is None:
            self.begin_walk(yaw_of(state["quat"]))
        # By the clock, not by counting ticks: the SDK's Rate does not make up for a late one, and a tick that runs the
        # networks can be late, which would slow the policy with it.
        now, period = self.clock(), self.decimation / self.loop_frequency
        if now > self.next_step - 0.5 / self.loop_frequency:
            self.next_step = max(self.next_step + period, now)
            try:
                self.control_step(state, self.step)
            except FloatingPointError as exc:
                self.stop(str(exc))
                self.handle_idle_mode()
                return
            self.step += 1
        self.send_targets(state["q"], state["dq"])

    def control_step(self, state, step):
        """One 50 Hz step: the map, the observation and the policy, into ``targets``."""
        if step % self.cfg["mapping"]["fuse_every"] == 0:
            self.take_frame(state, first=step == 0)
        position, yaw = self.odometry.position, yaw_of(state["quat"])
        self.mapper.collect(position, state["quat"])
        rotation = quat_to_matrix(state["quat"])
        wheels = [position + rotation @ leg.wheel for leg in legs_from_joints(state["q"])]
        patch, variance, self.patch_seen = self.mapper.maps.patch(position, yaw, wheels)
        self.steer(yaw, self.decimation / self.loop_frequency)
        self.observation = self.policy.observe(ang_vel=state["gyro"], gravity=gravity_in_base(state["quat"]),
                                               q=state["q"], dq=state["dq"], command=self.command, patch=patch,
                                               variance=variance)
        self.targets = self.policy.act(self.observation)

    def take_frame(self, state, first=False):
        """Send the newest depth frame to the mapper with the pose it was taken from."""
        frame = self.depth_source.latest()
        if frame is None or (self.last_frame is not None and frame[0] <= self.last_frame):
            return
        # The first frame was taken while the robot hung still, before the odometry started over.
        pose = (self.odometry.position, state["quat"], state["q"]) if first else self.poses.at(frame[0])
        if pose is not None and self.mapper.submit(frame[1], *pose, wait=first):
            self.last_frame = frame[0]

    def steer(self, yaw, dt):
        """The gamepad's sticks to the command the policy trained on."""
        cfg = self.cfg["command"]
        speed = float(np.clip(self.commands[0], -cfg["backward_max"], cfg["forward_max"]))
        blind = self.last_frame is None or self.clock() - self.last_frame > self.cfg["safety"]["max_depth_age"]
        if blind:
            self.warn("depth", "深度图中断：速度指令归零")
            speed = 0.0
        else:
            self.warned.discard("depth")
        change = cfg["speed_slew"] * dt
        self.command[0] += float(np.clip(speed - self.command[0], -change, change))
        if self.relock_heading:
            self.heading_target, self.relock_heading = yaw, False
        turn = self.commands[2] / self.user_cmd_cfg["ang_vel_yaw"]
        if turn:
            # Do not let the held heading run away from a robot that cannot follow.
            lead = wrap(self.heading_target + turn * cfg["heading_stick_rate"] * dt - yaw)
            self.heading_target = yaw + float(np.clip(lead, -0.5, 0.5))
        error = wrap(self.heading_target - yaw)
        self.command[2] = float(np.clip(cfg["heading_stiffness"] * error, -cfg["yaw_rate_max"], cfg["yaw_rate_max"]))

    def send_targets(self, q, dq):
        """The targets as motor commands, pulled in to where the motor's PD stays inside the torque limits."""
        for i in range(10):
            limit, kp, kd = self.torque_limit[i], self.kp[i], self.kd[i]
            if (i + 1) % 5 == 0:
                speed = float(np.clip(self.targets[i], dq[i] - limit / kd, dq[i] + limit / kd))
                self.set_joint_command(i, 0.0, speed, 0.0, 0.0, kd)
            else:
                angle = float(np.clip(self.targets[i], q[i] + (kd * dq[i] - limit) / kp, q[i] + (kd * dq[i] + limit) / kp))
                self.set_joint_command(i, angle, 0.0, 0.0, kp, kd)

    def wheel_floor(self):
        """The lower wheel's lowest point over the base, m: where level ground should be mapped (camera check)."""
        state = self.read_state()
        rotation = quat_to_matrix(state["quat"])
        return min((rotation @ leg.wheel)[2] for leg in legs_from_joints(state["q"])) - WHEEL_RADIUS
