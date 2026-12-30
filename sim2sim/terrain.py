# SPDX-License-Identifier: Apache-2.0
"""The training's obstacle course as boxes, and whether a run crossed it.

``courses/course.json`` holds 240 terrains, named ``kind/row/u``: each obstacle kind at difficulty rows 0-9 (three cells
a row, the difficulty (row + u) / 10), and ``course/row/u``, seven obstacles one after another.  Every one is crossed
along +x; ``flat`` is made here.  The numbers were written out of the training's own terrain generator.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import os

import mujoco
import numpy as np

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "courses")
KINDS = ("flat", "smooth_rough", "single_step", "single_step_down", "line_hurdle_random", "gap_blocks", "mixed_blocks",
         "line_hurdle_side", "course")
DEPTH_GROUP = 2  # the terrain's geom group: what an ideal depth camera draws, and windows and videos show by default
FRICTION = 1.0
WHEEL_RADIUS = 0.1
SINK = 0.03  # m under a gap's lower rim: the wheel has dropped in
AIR_REACH = 0.0725  # m a wheel in the air may pass outside a half-width bar's inner end and still cross it


@functools.lru_cache(maxsize=1)
def _index() -> dict[str, dict]:
    with open(os.path.join(FOLDER, "course.json")) as f:
        return {entry["name"]: entry for entry in json.load(f)["terrains"]}


def names(kinds=KINDS, rows=range(10), us=(0.25, 0.5, 0.75)) -> list[str]:
    out = ["flat"] if "flat" in kinds else []
    return out + [n for n, e in _index().items() if e["kind"] in kinds and e["row"] in rows and e["u"] in us]


@dataclasses.dataclass
class Terrain:
    name: str
    kind: str
    title: str
    start: tuple[float, float]
    finish: float
    boxes: np.ndarray  # (n, 5) x0, x1, y0, y1, top
    fields: list[tuple[np.ndarray, float, float, float]]  # heights (ny, nx), x0, y0, step
    sections: list[dict]

    @classmethod
    def load(cls, name: str) -> Terrain:
        if name == "flat":
            return cls("flat", "flat", "flat ground", (0.0, 0.0), 8.0, np.array([[-30.0, 60.0, -30.0, 30.0, 0.0]]), [], [])
        entry = _index()[name]
        fields = []
        if entry["fields"]:
            with np.load(os.path.join(FOLDER, "rough.npz")) as rough:
                fields = [(rough[f["heights"]] * 1.0e-4 + f["lift"], f["x0"], f["y0"], f["step"]) for f in entry["fields"]]
        return cls(name, entry["kind"], entry["title"], tuple(entry["start"]), entry["finish"], np.array(entry["boxes"]),
                   fields, entry["sections"])

    def at(self, xy) -> np.ndarray:
        """The ground's height at world points (n, 2)."""
        p, b = np.asarray(xy, float).reshape(-1, 2), self.boxes
        inside = ((p[:, None, 0] >= b[None, :, 0]) & (p[:, None, 0] <= b[None, :, 1])
                  & (p[:, None, 1] >= b[None, :, 2]) & (p[:, None, 1] <= b[None, :, 3]))
        height = np.where(inside, b[None, :, 4], b[:, 4].min() - 1.0).max(1)
        for z, x0, y0, step in self.fields:
            fx, fy = (p[:, 0] - x0) / step, (p[:, 1] - y0) / step
            on = (fx > 0) & (fx < z.shape[1] - 1) & (fy > 0) & (fy < z.shape[0] - 1)
            i, j = fx[on].astype(int), fy[on].astype(int)
            tx, ty = fx[on] - i, fy[on] - j
            height[on] = ((1 - tx) * (1 - ty) * z[j, i] + tx * (1 - ty) * z[j, i + 1] + (1 - tx) * ty * z[j + 1, i]
                          + tx * ty * z[j + 1, i + 1])
        return height

    def build(self, spec: mujoco.MjSpec) -> None:
        """Add the ground to a model: hard, friction 1 whatever the wheel's, no torsional or rolling friction."""
        def ground(geom):
            geom.group, geom.priority, geom.condim = DEPTH_GROUP, 1, 3
            geom.contype, geom.conaffinity = 0, 1
            geom.friction = [FRICTION, 0.0, 0.0]

        low, high = self.boxes[:, 4].min(), self.boxes[:, 4].max()
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[0.85] * 3, rgb2=[0.68] * 3, markrgb=[0.95] * 3, width=256,
                         height=256)
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.55, 0.70, 0.86], rgb2=[0.92, 0.94, 0.97], width=128, height=768)
        material = spec.add_material(name="grid", texrepeat=[1.0, 1.0], texuniform=True)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        for k, (x0, x1, y0, y1, top) in enumerate(self.boxes):
            geom = spec.worldbody.add_geom()
            geom.name, geom.type, geom.material = f"ground_{k}", mujoco.mjtGeom.mjGEOM_BOX, "grid"
            bottom = low - 1.0
            geom.size = [(x1 - x0) / 2, (y1 - y0) / 2, (top - bottom) / 2]
            geom.pos = [(x0 + x1) / 2, (y0 + y1) / 2, (top + bottom) / 2]
            shade = 0.55 + 0.45 * (top - low) / max(high - low, 1.0e-3)
            geom.rgba = [shade, shade, min(1.0, shade + 0.06), 1.0]
            ground(geom)
        for k, (z, x0, y0, step) in enumerate(self.fields):
            floor, span = z.min(), max(z.max() - z.min(), 1.0e-3)
            ny, nx = z.shape
            half = [(nx - 1) * step / 2, (ny - 1) * step / 2]
            field = spec.add_hfield(name=f"rough_{k}", nrow=ny, ncol=nx, size=[*half, span, 0.5])
            field.userdata = ((z - floor) / span).ravel().tolist()
            geom = spec.worldbody.add_geom()
            geom.name, geom.type, geom.hfieldname = f"rough_{k}", mujoco.mjtGeom.mjGEOM_HFIELD, f"rough_{k}"
            geom.pos, geom.material = [x0 + half[0], y0 + half[1], floor], "grid"
            ground(geom)

    # ---------------------------------------------------------------- judging
    def judge(self, base: np.ndarray, wheels: np.ndarray, knees: np.ndarray, fell: bool) -> dict:
        """Whether the run crossed everything.

        Args:
            base: (t, 3) the base at every control step.
            wheels: (t, 2, 3) the wheels' centres, left first.
            knees: (t,) bool, a shank or thigh on the ground.
            fell: Whether the run ended in a fall.
        """
        failed = []
        for section in self.sections:
            here = (base[:, 0] > section["x0"] - 1.0) & (base[:, 0] <= section["x1"] + 0.3)
            if not (wheels[-1, :, 0] > section["x1"]).all():
                failed.append((section["kind"], "fell" if fell else "not past"))
            elif self._sunk(section, wheels):
                failed.append((section["kind"], "a wheel dropped into a gap"))
            elif self._gone_round(section, wheels):
                failed.append((section["kind"], "went round a side bar"))
            elif knees[here].any():
                failed.append((section["kind"], "a leg touched the ground"))
        finished = not fell and base[-1, 0] >= self.finish
        if fell and not failed:
            failed.append(("end", "fell"))
        return {"passed": finished and not failed, "finished": bool(finished), "fell": bool(fell), "failed": failed}

    @staticmethod
    def _sunk(section: dict, wheels: np.ndarray) -> bool:
        for x0, x1, rim in section["gaps"]:
            over = (wheels[..., 0] > x0) & (wheels[..., 0] < x1)
            if (over & (wheels[..., 2] - WHEEL_RADIUS < rim - SINK)).any():
                return True
        return False

    def _gone_round(self, section: dict, wheels: np.ndarray) -> bool:
        """A half-width bar counts only for a wheel that went over it."""
        for (x0, x1), side, end in zip(section["obstacles"], section["sides"], section["inner_ends"]):
            if not side:
                continue
            path = wheels[:, 0 if side > 0 else 1]
            middle = (x0 + x1) / 2
            top = float(self.at([[middle, side * (end + 0.5)]])[0])
            points = [path[(path[:, 0] >= x0) & (path[:, 0] <= x1)]]
            for i in np.flatnonzero((path[:-1, 0] < middle) & (path[1:, 0] >= middle)):
                t = (middle - path[i, 0]) / (path[i + 1, 0] - path[i, 0])
                points.append((path[i] + t * (path[i + 1] - path[i]))[None])
            p = np.concatenate(points)
            past = end - side * p[:, 1]
            if ((past > AIR_REACH) | ((past > 0) & (p[:, 2] - WHEEL_RADIUS < top))).any():
                return True
        return False
