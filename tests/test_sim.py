# SPDX-License-Identifier: Apache-2.0
"""The controller on the MuJoCo robot: what must hold before it is let near the real one.

Needs mujoco, limxsdk and tron2-robot-description (sim2sim.sim_robot.find_model); skipped without them.
"""
import os
import unittest

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
try:
    from sim2sim.run import CIRCLE, L1, TICK, TRIANGLE, Session
    from sim2sim.sim_robot import find_model
    from sim2sim.terrain import Terrain
    find_model()
    MISSING = None
except (ImportError, FileNotFoundError) as exc:
    MISSING = str(exc)


@unittest.skipIf(MISSING, MISSING)
class SimTest(unittest.TestCase):
    def session(self, terrain="flat", **options):
        session = Session(Terrain.load(terrain), **options)
        self.addCleanup(session.close)
        return session

    def walk(self, session, seconds, speed, line=False):
        for _ in range(round(seconds / (TICK * session.controller.decimation))):
            session.drive(speed, line)
            session.hold(TICK * session.controller.decimation)

    def test_refuses_to_start_unready(self):
        session = self.session()
        robot, controller = session.robot, session.controller
        robot.hang((0.0, 0.0, 0.9), 0.0, 0.5 * controller.init_joint_angles)
        session.hold(0.1)
        session.press(L1, TRIANGLE)
        self.assertNotEqual(controller.mode, "WALK", "started before the stance")
        session.press(L1, CIRCLE)
        session.hold(0.3)
        session.press(L1, TRIANGLE)
        self.assertNotEqual(controller.mode, "WALK", "started half way to the stance")
        session.hold(3.5)
        controller.depth_source, source = None, controller.depth_source
        session.press(L1, TRIANGLE)
        self.assertNotEqual(controller.mode, "WALK", "started without a depth camera")
        controller.depth_source = source
        session.press(L1, TRIANGLE)
        self.assertEqual(controller.mode, "WALK")

    def test_damps_when_the_state_stops(self):
        session = self.session()
        session.start()
        self.walk(session, 1.0, 0.3)
        robot, controller = session.robot, session.controller
        with session.output():
            for _ in range(60):  # 0.12 s without a message
                controller.update()
                robot.step(TICK)
        self.assertEqual(controller.mode, "IDLE")
        self.assertEqual(np.abs(robot.command[3]).max(), 0.0, "still holds a stiffness")

    def test_damps_when_it_tips(self):
        session = self.session()
        session.start()
        self.walk(session, 0.5, 0.0)
        robot = session.robot
        robot.data.qvel[robot.base_v + 4] = 9.0
        session.hold(1.0)
        self.assertEqual(session.controller.mode, "IDLE")

    def test_policy_keeps_its_rate_when_the_loop_does_not(self):
        session = self.session()
        session.start()
        self.walk(session, 0.5, 0.3)
        robot, controller = session.robot, session.controller
        steps, rng = controller.step, np.random.default_rng(0)
        begun = robot.time
        while robot.time - begun < 2.0:  # ticks of 2-6 ms
            robot.send_state()
            robot.expose()
            with session.output():
                controller.update()
            robot.step(TICK * rng.integers(1, 4))
        self.assertAlmostEqual((controller.step - steps) / (robot.time - begun), 50.0, delta=1.5)
        self.assertEqual(controller.mode, "WALK")

    def test_stops_without_depth(self):
        session = self.session()
        session.start()
        self.walk(session, 2.0, 0.6)
        self.assertGreater(session.controller.command[0], 0.55)
        session.robot.latest = lambda: None
        self.walk(session, 1.5, 0.6)
        self.assertEqual(session.controller.command[0], 0.0)
        self.assertEqual(session.controller.mode, "WALK")
        before = session.robot.position()
        self.walk(session, 1.0, 0.6)
        self.assertLess(np.linalg.norm(session.robot.position() - before), 0.12)  # it creeps, see below

    def test_stands_backs_up_and_turns(self):
        session = self.session()
        session.start()
        robot = session.robot
        self.walk(session, 2.0, 0.0)
        before = robot.position()
        self.walk(session, 2.0, 0.0)
        # The policy creeps backwards at about 5 cm/s with no speed asked for, with perfect sensors too.
        self.assertLess(np.linalg.norm(robot.position() - before) / 2.0, 0.08, "does not stand")
        self.walk(session, 3.0, -0.3)
        self.assertLess(robot.position()[0], before[0] - 0.4, "does not back up")
        session.controller.heading_target = 0.5
        self.walk(session, 3.0, 0.0)
        self.assertAlmostEqual(robot.yaw(), 0.5, delta=0.08)

    def test_commands_stay_inside_the_torque_limits(self):
        session = self.session("single_step/5/0.5")
        session.start()
        robot, controller = session.robot, session.controller
        over = 0.0
        publish = robot.publishRobotCmd

        def checked(cmd):
            nonlocal over
            q, dq = np.array(controller.robot_state.q), np.array(controller.robot_state.dq)
            torque = np.array(cmd.Kp) * (cmd.q - q) + np.array(cmd.Kd) * (cmd.dq - dq) + cmd.tau
            if controller.mode == "WALK":
                over = max(over, float((np.abs(torque) - controller.torque_limit).max()))
            return publish(cmd)

        robot.publishRobotCmd = checked
        self.walk(session, 4.0, 0.7)
        self.assertEqual(controller.mode, "WALK")
        self.assertLess(over, 0.01)

    def test_self_filter_covers_the_legs(self):
        """Every pixel the robot's own legs show up in is dropped, and little of the ground with them.  Walking, the wheels
        only touch the image's lower corners, so the legs are swung through the view here."""
        from perceptive.camera import HEIGHT, WIDTH, SelfFilter, clip_range
        from perceptive.kinematics import legs_from_joints

        session = self.session(camera="ideal")
        robot, keep, rng = session.robot, SelfFilter(session.mount), np.random.default_rng(0)
        stance = session.controller.init_joint_angles
        reach = np.tile([0.9, 0.15, 0.4, 0.7, 0.0], 2)
        shown = missed = ground = lost = 0
        for _ in range(80):
            robot.hang((0.0, 0.0, 0.66), 0.0, stance + rng.uniform(-1.0, 1.0, 10) * reach)
            bare = clip_range(robot._render(WIDTH, HEIGHT, robot=False))
            robot.view.geomgroup[1] = 1
            robot.renderer.update_scene(robot.data, camera="sim_depth", scene_option=robot.view)
            full = clip_range(robot.renderer.render().copy())
            robot.view.geomgroup[1] = 0
            legs = np.abs(full - bare) > 0.02
            dropped = keep.mask(full, legs_from_joints(robot.data.qpos[robot.qpos]))
            shown, missed = shown + legs.sum(), missed + (legs & ~dropped).sum()
            ground, lost = ground + (~legs).sum(), lost + (~legs & dropped).sum()
        self.assertGreater(shown, 5000, "the legs hardly came into view")
        self.assertLess(missed / shown, 0.01)
        self.assertLess(lost / ground, 0.03)

    def test_camera_check_finds_the_error(self):
        from tools.check_depth_camera import check_mount

        for error in ((0.0, 0.0), (3.0, 0.02), (-2.0, -0.015)):
            session = self.session(mount_error=error)
            session.start()
            session.hold(1.5)
            robot = session.robot
            r = check_mount(robot.latest()[1], session.mount, robot.quat(), robot.data.qpos[robot.qpos])
            self.assertAlmostEqual(r.pitch, error[0], delta=0.4)
            self.assertAlmostEqual(r.roll, 0.0, delta=0.4)
            self.assertAlmostEqual(r.height, error[1], delta=0.006)
            again = check_mount(robot.latest()[1], r.mount, robot.quat(), robot.data.qpos[robot.qpos])
            self.assertTrue(again.good, again)


if __name__ == "__main__":
    unittest.main()
