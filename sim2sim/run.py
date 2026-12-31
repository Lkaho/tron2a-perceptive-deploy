# SPDX-License-Identifier: Apache-2.0
"""Run the terrain policy's controller against the MuJoCo robot.

Everything between the sensors and the motor commands is the code that runs on the robot: the run starts hanging, takes
the stance on L1+circle, is put down, starts on L1+triangle and is driven by the gamepad's sticks.

    MUJOCO_GL=egl python -m sim2sim.run table                            # every obstacle, rows 0-9
    MUJOCO_GL=egl python -m sim2sim.run table --kinds course             # seven obstacles in one run
    MUJOCO_GL=egl python -m sim2sim.run table --odometry true --camera ideal   # the training's perfect sensors
    MUJOCO_GL=egl python -m sim2sim.run video course/6/0.5 out.mp4
    python -m sim2sim.run view single_step/5/0.5                         # a window, driven by your gamepad

By default the robot has what the real one has: position from its legs and IMU (``--odometry legs``) and a D435's image,
late, noisy and with its own legs in it (``--camera d435``).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ROBOT_TYPE = "WF_TRON2A_PERCEPTIVE"
MODEL_DIR = os.path.join(ROOT, "controllers", "model")
TICK = 0.002
CROSS, CIRCLE, TRIANGLE, L1 = 0, 1, 3, 4
STEER_GAIN, STEER_LIMIT = 0.5, np.radians(10.0)  # the operator's: rad a metre off the line, at most


class TrueOdometry:
    """The simulator's own position, in KinematicOdometry's place."""

    def __init__(self, robot):
        self.robot = robot

    def reset(self):
        pass

    def update(self, *_args):
        pass

    @property
    def position(self):
        return self.robot.position()


def buttons(*pressed) -> list[int]:
    return [int(i in pressed) for i in range(6)]


class Session:
    """One robot, its controller and an operator."""

    def __init__(self, terrain, *, odometry="legs", camera="d435", robot_xml=None, seed=0, overrides=None,
                 mount_error=None, pygame=False, quiet=True):
        """``overrides``: {"section.key": value} over params.yaml's ``perceptive``.  ``mount_error``: (pitch deg, height m)
        of the simulated camera off the one the controller is told."""
        from controllers.PerceptiveWheelfootController import PerceptiveWheelfootController
        from perceptive.camera import CameraMount
        from sim2sim.sim_robot import DepthCamera, SimRobot

        self.terrain, self.quiet = terrain, quiet
        simulated = {"mapping.worker_thread": False, **(overrides or {})}

        class Controller(PerceptiveWheelfootController):
            def read_perceptive(self, config_file):
                cfg = super().read_perceptive(config_file)
                for key, value in simulated.items():
                    section, _, name = key.partition(".")
                    if name:
                        cfg[section][name] = value
                    else:
                        cfg[section] = value
                return cfg

        told = Controller.read_perceptive(object.__new__(Controller), os.path.join(MODEL_DIR, ROBOT_TYPE, "params.yaml"))
        self.mount = CameraMount(tuple(told["camera"]["position"]), tuple(told["camera"]["quaternion_wxyz"]))
        actual = self.mount.moved(*mount_error) if mount_error else self.mount
        self.robot = SimRobot(terrain, robot_xml, DepthCamera(camera), actual, seed)

        with self.output():
            self.controller = Controller(MODEL_DIR, self.robot, ROBOT_TYPE, False, pygame, depth_source=self.robot,
                                         clock=self.robot.clock, seed=seed)
        if odometry == "true":
            self.controller.odometry = TrueOdometry(self.robot)

    def output(self):
        return contextlib.redirect_stdout(io.StringIO()) if self.quiet else contextlib.nullcontext()

    def tick(self) -> None:
        """2 ms: the messages, one pass of the controller's loop, the physics."""
        self.robot.send_state()
        self.robot.expose()
        with self.output():
            self.controller.update()
        self.robot.step(TICK)

    def hold(self, seconds: float) -> None:
        for _ in range(round(seconds / TICK)):
            self.tick()

    def press(self, *pressed) -> None:
        with self.output():
            self.robot.send_joystick(buttons=buttons(*pressed))
        self.tick()
        with self.output():
            self.robot.send_joystick()

    def start(self, yaw: float = 0.0, offset: float = 0.0) -> None:
        """From hanging with loose legs to walking on the ground at the terrain's start."""
        robot, controller = self.robot, self.controller
        x, y = self.terrain.start[0], self.terrain.start[1] + offset
        ground = float(self.terrain.at([[x, y]])[0])
        stance = controller.init_joint_angles
        robot.hang((x, y, ground + 0.85), yaw, 0.7 * stance)
        controller.default_joint_angles = np.array(robot.data.qpos[robot.qpos])
        self.hold(0.02)
        self.press(L1, CIRCLE)
        self.hold(1.3)
        # Lower it until the wheels are just off the ground.
        height = robot.position()[2] - robot.ground_clearance() + 0.002
        for z in np.linspace(robot.position()[2], height, 200):
            robot.hang((x, y, z), yaw)
            self.tick()
        self.press(L1, TRIANGLE)
        if controller.mode != "WALK":
            raise RuntimeError(f"the controller would not start: {controller.why_not_start()}")
        robot.release()

    def drive(self, speed: float, line: bool) -> None:
        """The operator's sticks for one control step: forward at ``speed``; with ``line``, back to the course's middle."""
        controller = self.controller
        turn = 0.0
        if line and controller.step is not None:
            wanted = float(np.clip(-STEER_GAIN * self.robot.position()[1], -STEER_LIMIT, STEER_LIMIT))
            rate = controller.cfg["command"]["heading_stick_rate"] * controller.decimation * TICK
            turn = float(np.clip((wanted - controller.heading_target) / rate, -1.0, 1.0))
            turn = 0.0 if abs(turn) < 0.05 else turn
        axes = [0.0] * 4
        axes[controller.JOY_AXES["left_vertical"]] = speed / controller.user_cmd_cfg["lin_vel_x"]
        axes[controller.JOY_AXES["right_horizon"]] = turn
        with self.output():
            self.robot.send_joystick(axes)

    def close(self) -> None:
        self.controller.close()
        self.robot.close()


class Recorder:
    """An mp4 of the run from a camera that follows the robot (needs ffmpeg)."""

    def __init__(self, session: Session, path: str, size=(960, 540), rate=25):
        import subprocess

        import mujoco
        self.robot, self.every = session.robot, round(1.0 / rate / TICK)
        self.renderer = mujoco.Renderer(self.robot.model, height=size[1], width=size[0])
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 2.8, -18.0, 125.0
        self.count = 0
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(rate), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path],
            stdin=subprocess.PIPE)

    def tick(self) -> None:
        if self.count % self.every == 0:
            self.camera.lookat[:] = self.robot.position() - np.array([0.0, 0.0, 0.2])
            self.renderer.update_scene(self.robot.data, camera=self.camera)
            self.pipe.stdin.write(self.renderer.render().tobytes())
        self.count += 1

    def close(self) -> None:
        self.pipe.stdin.close()
        self.pipe.wait()
        self.renderer.close()


def cross(job: dict) -> dict:
    """One terrain from start to finish: a worker's job."""
    from sim2sim.terrain import Terrain

    begun = time.time()
    terrain = Terrain.load(job["terrain"])
    session = Session(terrain, odometry=job["odometry"], camera=job["camera"], robot_xml=job.get("robot_xml"),
                      seed=job.get("seed", 0), overrides=job.get("overrides"), mount_error=job.get("mount_error"),
                      quiet=not job.get("loud"))
    robot, controller = session.robot, session.controller
    yaw = np.radians(job.get("yaw", 0.0))
    session.start(yaw, job.get("offset", 0.0))
    recorder = job.get("recorder", Recorder)(session, job["video"]) if job.get("video") else None
    wheels_ok = {0, *robot.wheels}
    log = {k: [] for k in ("base", "wheels", "knees", "tilt", "odometry", "time")}
    origin = None
    fell = False
    limit = (terrain.finish - terrain.start[0]) / 0.25
    walked = 0.0
    while walked < limit:
        session.drive(job["vx"], job["steer"] == "line")
        touched = set()
        for _ in range(controller.decimation):
            session.tick()
            touched |= robot.contacts
            if recorder:
                recorder.tick()
        walked += controller.decimation * TICK
        position, odometry = robot.position(), np.array(controller.odometry.position)
        if origin is None:
            origin = position - odometry
        log["base"].append(position)
        log["wheels"].append(robot.wheel_centres())
        log["knees"].append(bool(touched - wheels_ok - {robot.base}))
        log["tilt"].append(robot.tilt())
        log["odometry"].append(odometry + origin)
        height = position[2] - float(terrain.at(position[None, :2])[0])
        fell = robot.base in touched or log["tilt"][-1] > 60.0 or height < 0.25 or controller.mode != "WALK"
        if fell or position[0] >= terrain.finish or abs(position[1]) > 3.5:
            break
    if recorder:
        recorder.close()
    session.close()
    log = {k: np.array(v) for k, v in log.items() if k != "time"}
    verdict = terrain.judge(log["base"], log["wheels"], log["knees"], fell)
    moved = np.linalg.norm(np.diff(log["base"][:, :2], axis=0), axis=1).sum()
    drift = log["odometry"] - log["base"]
    # What the map feels: how much the odometry's error changes over the metre between seeing ground and reaching it.
    back = 75  # control steps, about 0.8 m
    local = drift[back:] - drift[:-back] if len(drift) > back else drift[-1:]
    return {**job, **verdict, "title": terrain.title, "kind": terrain.kind, "seconds": walked,
            "speed": float((log["base"][-1, 0] - log["base"][0, 0]) / walked), "tilt_max": float(log["tilt"].max()),
            "end": log["base"][-1].tolist(), "travel": float(moved), "drift_end": drift[-1].tolist(),
            "drift_metre_xy": float(np.linalg.norm(local[:, :2], axis=1).max()),
            "drift_metre_z": float(np.abs(local[:, 2]).max()), "fused": controller.mapper.fused,
            "wall": time.time() - begun}


def describe(r: dict) -> str:
    end = "PASSED" if r["passed"] else "NOT PASSED " + "; ".join(f"{k}: {why}" for k, why in r["failed"])
    return (f"{r['terrain']:28s} {end}; {r['seconds']:.1f} s, {r['speed']:.3f} m/s, tilt {r['tilt_max']:.0f} deg, "
            f"odometry over ~1 m: xy {100 * r['drift_metre_xy']:.1f} cm z {100 * r['drift_metre_z']:.1f} cm [{r['wall']:.0f} s]")


def summarize(results: list[dict]) -> None:
    for kind in dict.fromkeys(r["kind"] for r in results):
        some = [r for r in results if r["kind"] == kind]
        xy, z = ([100.0 * r[key] for r in some] for key in ("drift_metre_xy", "drift_metre_z"))
        print(f"{kind:19s} passed {sum(r['passed'] for r in some)}/{len(some)}, fell {sum(r['fell'] for r in some)}, "
              f"{np.mean([r['speed'] for r in some]):.3f} m/s, tilt at most {max(r['tilt_max'] for r in some):.0f} deg, "
              f"odometry over ~1 m: xy p50 {np.median(xy):.1f} max {max(xy):.1f} cm, z max {max(z):.1f} cm")
    print(f"{'all':19s} passed {sum(r['passed'] for r in results)}/{len(results)}")


def table(args) -> None:
    from sim2sim.terrain import names

    jobs = [{"terrain": name, "vx": args.vx, "odometry": args.odometry, "camera": args.camera, "seed": seed,
             "steer": args.steer or ("line" if name.startswith("course") else "hold"), "robot_xml": args.robot_xml,
             "overrides": {k: json.loads(v) for k, v in (pair.split("=", 1) for pair in args.set)},
             "mount_error": args.mount_error}
            for name in names(args.kinds, args.rows, args.cells) for seed in range(args.seeds)]
    jobs.sort(key=lambda j: not j["terrain"].startswith("course"))  # the long ones first
    begun, results = time.time(), []
    with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(cross, jobs):
            print(describe(r), flush=True)
            results.append(r)
    results.sort(key=lambda r: [j["terrain"] for j in jobs].index(r["terrain"]))
    summarize(results)
    print(f"{time.time() - begun:.0f} s")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


def view(args) -> None:
    """A window in real time.  With a gamepad: L1+circle, L1+triangle and the sticks; without, it walks forward."""
    import mujoco.viewer

    from sim2sim.terrain import Terrain

    session = Session(Terrain.load(args.terrain), odometry=args.odometry, camera=args.camera, robot_xml=args.robot_xml,
                      pygame=True, quiet=False)
    robot, controller = session.robot, session.controller
    gamepad = controller._pygame_enabled
    controller._pygame_enabled = False  # the start is pressed here; the sticks are yours after it
    session.start()
    controller._pygame_enabled = gamepad
    with mujoco.viewer.launch_passive(robot.model, robot.data) as window:
        window.cam.type, window.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, robot.base
        window.cam.distance, window.cam.elevation, window.cam.azimuth = 3.0, -18.0, 125.0
        while window.is_running():
            begun = time.time()
            if not gamepad:
                session.drive(args.vx, True)
            for _ in range(controller.decimation):
                session.tick()
            window.sync()
            time.sleep(max(controller.decimation * TICK - (time.time() - begun), 0.0))


def main() -> None:
    from sim2sim.terrain import KINDS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--vx", type=float, default=0.7, help="the operator's speed, m/s")
    shared.add_argument("--odometry", choices=("legs", "true"), default="legs")
    shared.add_argument("--camera", choices=("d435", "ideal"), default="d435")
    shared.add_argument("--robot-xml", default=None, help="the MJCF; default: tron2-robot-description's (find_model)")
    modes = parser.add_subparsers(dest="mode", required=True)
    t = modes.add_parser("table", parents=[shared], help="many terrains, no window")
    t.add_argument("--kinds", nargs="*", choices=KINDS, default=[k for k in KINDS if k != "course"])
    t.add_argument("--rows", nargs="*", type=int, default=list(range(10)))
    t.add_argument("--cells", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    t.add_argument("--seeds", type=int, default=1, help="runs a terrain: the sensors' noise and the map's draws")
    t.add_argument("--steer", choices=("hold", "line"), default=None,
                   help="hold the start's heading, or steer back to the middle line (default: line on courses)")
    t.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE", help="over params.yaml's perceptive")
    t.add_argument("--mount-error", nargs=2, type=float, default=None, metavar=("PITCH_DEG", "HEIGHT_M"),
                   help="how far the simulated camera is off the configured mount")
    t.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    t.add_argument("--out", default=None, help="write the results as JSON")
    v = modes.add_parser("video", parents=[shared], help="one terrain to an mp4")
    v.add_argument("terrain")
    v.add_argument("path")
    w = modes.add_parser("view", parents=[shared], help="one terrain in a window")
    w.add_argument("terrain", nargs="?", default="flat")
    args = parser.parse_args()
    if args.mode == "table":
        os.environ.setdefault("MUJOCO_GL", "egl")
        table(args)
    elif args.mode == "video":
        os.environ.setdefault("MUJOCO_GL", "egl")
        print(describe(cross({"terrain": args.terrain, "vx": args.vx, "odometry": args.odometry, "camera": args.camera,
                              "robot_xml": args.robot_xml, "steer": "line", "video": args.path})))
    else:
        view(args)


if __name__ == "__main__":
    main()
