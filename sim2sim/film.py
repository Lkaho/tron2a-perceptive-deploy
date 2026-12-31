# SPDX-License-Identifier: Apache-2.0
"""The README's pictures: a run from the side, with what the robot's camera and height map saw (needs ffmpeg).

    MUJOCO_GL=egl python -m sim2sim.film doc          # course/9/0.5 to doc/terrain_*.{mp4,gif}, about 1.5 minutes

``Film`` notes the robot's state while run.py's ``cross`` runs and judges it; ``develop`` draws it afterwards in a model
of its own, so nothing about the picture can reach the run.  In that model the course is cut to a strip, which shows
steps and gaps in profile; the robot walked on the full 8 m wide one.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import subprocess
import tempfile

import mujoco
import numpy as np

from .sim_robot import DepthCamera, SimRobot
from .terrain import Terrain

FPS = 25  # shots a second of the run
STRIP = 0.62  # m to each side of the middle that is drawn
DEEP = 4.0  # m the strip's cut face goes down
WHOLE, CLIP = (1280, 600), (640, 440)
TITLES = {"flat": "Flat ground", "smooth_rough": "Rough ground", "single_step": "Stairs up",
          "single_step_down": "Stairs down", "line_hurdle_random": "Bars", "gap_blocks": "Gaps",
          "mixed_blocks": "Gaps and bars", "line_hurdle_side": "One-sided bars"}
SKY, SLATE, ROUGH, BAR = (0.93, 0.95, 0.97), (0.45, 0.52, 0.62), (0.52, 0.58, 0.52), (0.95, 0.52, 0.16)
BODY, WHEEL = (0.90, 0.91, 0.93), (0.16, 0.17, 0.20)
INK = "0x1d2633"
FONTS = ("/usr/share/fonts/opentype/inter/Inter-Bold.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def bars(terrain: Terrain) -> list[tuple[int, float]]:
    """(box, the ground's height beside it) of every bar."""
    spans = [span for s in terrain.sections for span in s["obstacles"]
             if s["kind"] in ("line_hurdle_random", "mixed_blocks", "line_hurdle_side")]
    out = []
    for k, (x0, x1, y0, y1, top) in enumerate(terrain.boxes):
        ground = float(terrain.at([[x0 - 0.05, np.clip(0.0, y0 + 0.01, y1 - 0.01)]])[0])
        if any(abs(x0 - p) < 0.02 and abs(x1 - q) < 0.02 for p, q in spans) and top > ground + 0.02:
            out.append((k, ground))
    return out


def caption(terrain: Terrain, section: dict) -> str:
    """The section's name and size: 'Stairs up, 8 x 19 cm'."""
    kind, title = section["kind"], TITLES[section["kind"]]
    spans = np.array(section["obstacles"], float).reshape(-1, 2)
    if not len(spans) or kind == "mixed_blocks":
        return title
    if kind == "gap_blocks":
        return f"{title}, {len(spans)} x {100 * np.diff(spans).mean():.0f} cm wide"
    middle, before = spans.mean(1) + 1.0e-3, spans[:, 0] - 0.05
    tops = np.max([terrain.at(np.stack((middle, np.full(len(spans), y)), 1)) for y in (-0.6, 0.6)], axis=0)
    rise = np.abs(tops - terrain.at(np.stack((before, np.zeros(len(spans))), 1))).mean()
    return f"{title}, {len(spans)} x {100 * rise:.0f} cm" + (" high" if "bars" in title.lower() else "")


class Film:
    """What was where, FPS times a second: a recorder for run.py's ``cross``."""

    def __init__(self, session):
        self.session, self.shots, self.count, self.every = session, [], 0, round(1.0 / FPS / 0.002)

    def tick(self) -> None:
        if self.count % self.every == 0:
            robot, controller = self.session.robot, self.session.controller
            maps, latest = controller.mapper.maps, robot.latest()
            self.shots.append({"qpos": robot.data.qpos.copy(), "base": robot.position(),
                               "depth": None if latest is None else latest[1].copy(), "height": maps.height.copy(),
                               "origin": maps.origin.copy(),
                               "drift": robot.position() - np.array(controller.odometry.position)})
        self.count += 1

    def close(self) -> None:
        self.session = None


class Stage:
    """The model the film is drawn in."""

    def __init__(self, terrain: Terrain, robot_xml, size: tuple[int, int], distance: float):
        over = bars(terrain)
        boxes = terrain.boxes.copy()
        # A bar's box reaches down to the course's bottom: put the ground's colour under it.
        under = boxes[[k for k, _ in over]]
        under[:, 4] = [ground for _, ground in over]
        boxes = np.concatenate((boxes, under))
        boxes[:, 2], boxes[:, 3] = np.maximum(boxes[:, 2], -STRIP), np.minimum(boxes[:, 3], STRIP)
        fields = []
        for z, x0, y0, step in terrain.fields:
            a, b = math.ceil((-STRIP - y0) / step), math.floor((STRIP - y0) / step)
            fields.append((z[a:b + 1], x0, y0 + a * step, step))
        self.robot = SimRobot(dataclasses.replace(terrain, boxes=boxes, fields=fields), robot_xml, DepthCamera("ideal"))
        m = self.model = self.robot.model
        for k in range(len(boxes)):
            self.box(k, boxes[k, 4], boxes[k, 4] - DEEP, SLATE)
        for k, ground in over:
            self.box(k, boxes[k, 4], ground, BAR)
        m.hfield_size[:, 3] = DEEP
        for g in range(m.ngeom):
            name, body = m.geom(g).name, m.body(m.geom_bodyid[g]).name
            if name.startswith("rough"):
                m.geom_matid[g], m.geom_rgba[g] = -1, (*ROUGH, 1.0)
                m.geom_rbound[g] = 20.0
            elif not name.startswith("ground"):
                m.geom_rgba[g, :3] = WHEEL if body.startswith("wheel") else BODY
        sky = m.tex("sky")
        texels = int(sky.height[0] * sky.width[0])
        m.tex_data[sky.adr[0]:sky.adr[0] + 3 * texels] = np.tile(np.array(SKY) * 255, texels).astype(np.uint8)
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.36, 0.16, 0.0
        m.light_diffuse[:], m.light_specular[:], m.light_castshadow[:] = 0.0, 0.0, 0
        m.light_diffuse[-1], m.light_dir[-1], m.light_castshadow[-1] = 0.72, (-0.22, 0.40, -0.89), 1
        m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.global_.fovy = *size, 22.0
        m.vis.quality.offsamples, m.vis.quality.shadowsize = 8, 8192
        self.renderer = mujoco.Renderer(m, height=size[1], width=size[0], max_geom=8000)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 90.0, -8.0, distance

    def box(self, k: int, top: float, bottom: float, colour) -> None:
        m, g = self.model, self.model.geom(f"ground_{k}").id
        m.geom_size[g, 2], m.geom_pos[g, 2] = (top - bottom) / 2, (top + bottom) / 2
        m.geom_rbound[g] = np.linalg.norm(m.geom_size[g])
        m.geom_matid[g], m.geom_rgba[g] = -1, (*colour, 1.0)

    def draw(self, shot: dict, look) -> np.ndarray:
        self.robot.data.qpos[:] = shot["qpos"]
        mujoco.mj_forward(self.model, self.robot.data)
        self.camera.lookat[:] = look
        self.renderer.update_scene(self.robot.data, camera=self.camera)
        self.cells(shot)
        return self.renderer.render().copy()

    def cells(self, shot: dict) -> None:
        """The robot's height map: a dot on its cells within the strip, yellow high and cyan low."""
        scene = self.renderer.scene
        for k in range(2):
            i, j = np.nonzero(np.isfinite(shot["height"][k]))
            some = ((i + shot["origin"][k][0]) % 2 == 0) & ((j + shot["origin"][k][1]) % 3 == 0)
            i, j = i[some], j[some]
            dots = np.stack(((shot["origin"][k][0] + i + 0.5) * 0.025, (shot["origin"][k][1] + j + 0.5) * 0.025,
                             shot["height"][k][i, j]), 1) + shot["drift"]
            for p in dots[np.abs(dots[:, 1]) < STRIP][:scene.maxgeom - scene.ngeom]:
                high = float(np.clip((p[2] - shot["base"][2] + 1.0) / 0.8, 0.0, 1.0))
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.009, 0, 0]), p + (0, 0, 0.008),
                                    np.eye(3).ravel(), np.array([high, 0.9 - 0.1 * high, 0.85 - 0.75 * high, 1], np.float32))
                geom.emission = 0.6
                scene.ngeom += 1


def depth_picture(depth: np.ndarray, scale: int) -> np.ndarray:
    """The frame the elevation network gets, near bright and far dark, no return black."""
    stops = np.array([[255, 244, 170], [252, 160, 80], [215, 70, 100], [125, 50, 145], [50, 55, 140]], float)
    d = np.clip(np.nan_to_num(depth, nan=1.0), 0.0, 1.0)
    at = np.clip((d - 0.15) / 0.65, 0.0, 1.0) * (len(stops) - 1)
    out = np.stack([np.interp(at, np.arange(len(stops)), stops[:, c]) for c in range(3)], -1)
    out[d >= 0.99] = 0.0
    return np.kron(out.astype(np.uint8), np.ones((scale, scale, 1), np.uint8))


class Overlay:
    """The depth frame top left; along the bottom the whole course in profile, and how far the robot is."""

    BAND, EDGE, PANEL = 92, 24, 338

    def __init__(self, terrain: Terrain, size: tuple[int, int]):
        width, height = size
        self.x0, self.x1, self.size = terrain.start[0] - 0.8, terrain.finish + 0.6, size
        x = np.linspace(self.x0, self.x1, width - 2 * self.EDGE)
        z = np.max([terrain.at(np.stack((x, np.full(len(x), y)), 1)) for y in (-0.3, 0.3)], axis=0)
        top = 12 + (self.BAND - 34) * (1.0 - (z - z.min()) / (z.max() - z.min() + 1.0e-6))
        self.solid = np.arange(self.BAND - 10)[:, None] >= top[None]

    def __call__(self, picture: np.ndarray, shot: dict) -> np.ndarray:
        height, width = picture.shape[:2]
        band = picture[height - self.BAND:]
        band[:] = (0.15 * band + 0.85 * 255).astype(np.uint8)
        done = int((shot["base"][0] - self.x0) / (self.x1 - self.x0) * self.solid.shape[1])
        inner = band[:self.solid.shape[0], self.EDGE:width - self.EDGE]
        inner[self.solid] = (196, 204, 215)
        inner[:, :done][self.solid[:, :done]] = (60, 120, 190)
        inner[:, max(done - 1, 0):done + 2] = (240, 125, 30)
        if shot["depth"] is not None:
            depth = depth_picture(shot["depth"], 4)
            h, w = depth.shape[:2]
            panel = picture[self.EDGE - 10:self.EDGE + h + 54, self.EDGE - 10:self.EDGE + self.PANEL]
            panel[:] = (0.15 * panel + 0.85 * 255).astype(np.uint8)  # under the frame and the two lines of text
            picture[self.EDGE:self.EDGE + h, self.EDGE:self.EDGE + w] = depth
        return picture


def smooth(values: np.ndarray, seconds: float) -> np.ndarray:
    n = round(3 * seconds * FPS)
    kernel = np.exp(-0.5 * (np.arange(-n, n + 1) / (seconds * FPS)) ** 2)
    return np.convolve(np.pad(values, n, mode="edge"), kernel / kernel.sum(), mode="valid")


def text(words: str, x: str, y: str, size: int, colour: str = INK, between: tuple[float, float] | None = None) -> str:
    font = next((f"fontfile={f}" for f in FONTS if os.path.isfile(f)), "font=Sans")
    when = f":enable='between(t,{between[0]:.3f},{between[1]:.3f})'" if between else ""
    return f"drawtext={font}:text='{words}':x={x}:y={y}:fontsize={size}:fontcolor={colour}{when}"


def develop(film: Film, terrain: Terrain, path: str, *, robot_xml=None, span=None, whole=True) -> None:
    """Draw the shots with the base between ``span``'s x to a lossless film at the run's own speed; ``whole``: with the
    overlay and the captions."""
    size = WHOLE if whole else CLIP
    x, z = (smooth(np.array([s["base"][k] for s in film.shots]), t) for k, t in ((0, 0.2), (2, 0.5)))
    chosen = [k for k in range(len(film.shots)) if span is None or span[0] <= film.shots[k]["base"][0] <= span[1]]
    stage, overlay = Stage(terrain, robot_xml, size, 7.4 if whole else 5.6), Overlay(terrain, size)
    words = []
    if whole:
        words.append(text("What the depth camera sees", "24", "176", 15))
        words.append(text("Dots on the ground\\: the height map it builds", "24", "198", 15))
        for section, after in zip(terrain.sections, [*terrain.sections[1:], None]):
            until = after["x0"] - 0.7 if after else math.inf
            seen = [n / FPS for n, k in enumerate(chosen) if section["x0"] - 0.7 <= x[k] < until]
            if seen:
                words.append(text(caption(terrain, section), "w-tw-28", "28", 34, between=(seen[0], seen[-1] + 0.5 / FPS)))
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r",
         str(FPS), "-i", "-", *(["-vf", ",".join(words)] if words else []), "-c:v", "libx264rgb", "-qp", "0", "-preset",
         "ultrafast", path], stdin=subprocess.PIPE)
    for k in chosen:
        picture = stage.draw(film.shots[k], (x[k] + 0.3, 0.0, z[k] - (0.42 if whole else 0.3)))
        pipe.stdin.write((overlay(picture, film.shots[k]) if whole else picture).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")
    stage.renderer.close()


def mp4(raw: str, path: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                    "-preset", "slow", "-movflags", "+faststart", "-map_metadata", "-1", path], check=True)


def gif(raw: str, path: str, *, speed: float, rate: float, width: int, colours: int = 96) -> None:
    label = text(f"{speed:g}x speed", "w-tw-w*0.022", "h*0.135", max(12, width // 50)) if speed != 1 else "null"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-filter_complex",
                    f"setpts=PTS/{speed},fps={rate},scale={width}:-2:flags=lanczos,{label},split[a][b];"
                    f"[a]palettegen=max_colors={colours}:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                    path], check=True)


def main() -> None:
    from .run import cross
    from .run import describe as verdict

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="where the films go")
    parser.add_argument("--terrain", default="course/9/0.5")
    parser.add_argument("--robot-xml", default=None)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    films = []

    def recorder(session, _path):
        films.append(Film(session))
        return films[0]

    result = cross({"terrain": args.terrain, "vx": 0.7, "odometry": "legs", "camera": "d435", "robot_xml": args.robot_xml,
                    "steer": "line", "video": args.folder, "recorder": recorder})
    print(verdict(result))
    if not result["passed"]:
        raise SystemExit("the run failed: nothing drawn")
    print("\n".join(produce(films[0], Terrain.load(args.terrain), args.folder, args.robot_xml)))


def produce(film: Film, terrain: Terrain, folder: str, robot_xml=None) -> list[str]:
    """The whole run, and a clip of each kind of obstacle a README row shows."""
    out = [os.path.join(folder, "terrain_course.mp4"), os.path.join(folder, "terrain_course.gif")]
    with tempfile.TemporaryDirectory() as scratch:
        raw = os.path.join(scratch, "whole.mkv")
        develop(film, terrain, raw, robot_xml=robot_xml)
        mp4(raw, out[0])
        gif(raw, out[1], speed=3, rate=12.5, width=960)
        for kind, name in (("single_step", "stairs_up"), ("line_hurdle_random", "bars"), ("gap_blocks", "gaps"),
                           ("single_step_down", "stairs_down")):
            section = next((s for s in terrain.sections if s["kind"] == kind), None)
            if section is None:
                continue
            raw = os.path.join(scratch, f"{name}.mkv")
            develop(film, terrain, raw, robot_xml=robot_xml, span=(section["x0"] - 0.8, section["x1"] + 0.6), whole=False)
            out.append(os.path.join(folder, f"terrain_{name}.gif"))
            gif(raw, out[-1], speed=1, rate=12.5, width=400, colours=64)
    return out


if __name__ == "__main__":
    main()
