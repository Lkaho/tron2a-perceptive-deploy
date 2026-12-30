# SPDX-License-Identifier: Apache-2.0
"""Export the terrain policy and its elevation network from their PyTorch checkpoints to ONNX.

Needs torch and onnx, and a checkout of the training repository (its actor and its elevation network are imported from
there, and none of its code is kept here).  The robot and the simulation need neither: they run the two ONNX files.

    CUDA_VISIBLE_DEVICES= python tools/export_perceptive_onnx.py \
        --training-package <training checkout>/tron2_supermimic/tron2_supermimic \
        --policy model_20000.pt --elevation elevation_net_flush_deep_noisefix.pt

``policy.onnx``     obs (1, 1025) -> action (1, 10), the raw action; perceptive/policy.py lays the observation out.
``elevation.onnx``  channels (1, 4, 41, 37) -> elevation, log_variance (1, 41, 37); perceptive/elevation_map.py makes
                    the channels from a depth frame.  Its grid and height range go into the file's metadata.

Each file is run against its PyTorch module on random inputs before it is kept.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "controllers", "model", "WF_TRON2A_PERCEPTIVE")
TERMS = ("base_lin_vel", "base_ang_vel", "proj_gravity", "joint_pos", "joint_vel", "last_action",
         "velocity_commands", "symmetry_sign", "wheel_patch", "wheel_patch_var")
HISTORY, VELOCITY_FRAMES = 19, 10
OPSET = 17


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_actor(checkpoint: str):
    """The equivariant actor, loaded strict, its mirrors in the checkpoint compared with the training code's."""
    import torch

    models = importlib.import_module("supermimic.models")
    layout = importlib.import_module("supermimic.tasks.tron2a.observations")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["layout"] != {"history": HISTORY, "velocity_frames": VELOCITY_FRAMES}:
        raise ValueError(f"the checkpoint's layout is {saved['layout']}")
    settings = saved["supermimic"]
    for key, value in (("scan_encoder", "dual_wheel"), ("velocity_estimator", True), ("action_limit", 25.0),
                       ("equivariant_actor", True)):
        if settings.get(key) != value:
            raise ValueError(f"the checkpoint's {key} is {settings.get(key)!r}, not {value!r}")
    columns = layout.obs_slices(HISTORY, TERMS)
    frames = [columns[name] for name in layout.FRAME_SLICES]
    actor = models.SuperMimicActor(
        obs_dim=layout.obs_dim(HISTORY, TERMS), scan_dim=layout.scan_dim(TERMS), action_dim=10,
        hidden=(512, 256, 128), scan_hidden=(128, 64), scan_latent=16,
        velocity_columns=(columns["base_lin_vel"].start, columns["base_lin_vel"].stop),
        estimator_columns=(frames[0].start, frames[-1].stop), estimator_hidden=(256, 128),
        velocity_frames=VELOCITY_FRAMES, frame_widths=tuple(c.stop - c.start for c in layout.FRAME_SLICES.values()),
        scan_encoder="dual_wheel", scan_lines=layout.PATCH_LINES, scan_points=layout.PATCH_POINTS, scan_layers=2,
        equivariant=True, obs_mirror=layout.mirror_columns(HISTORY, TERMS), action_mirror=layout.ACTION_MIRROR)
    state = saved["model_state_dict"]
    for name in ("_obs_mirror_src", "_obs_mirror_sign", "_act_mirror_src", "_act_mirror_sign"):
        if not torch.equal(getattr(actor, name), state[name]):
            raise ValueError(f"the checkpoint's {name} is not the training code's")
    actor.load_state_dict(state, strict=True)
    return actor.eval()


def load_elevation(checkpoint: str):
    """The U-Net with its grid (x0, y0, cell, nx, ny) and the range it clips heights to."""
    import torch

    module = importlib.import_module("modules.elevation_net")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = module.ElevationNet(saved["width"]).eval()
    net.load_state_dict(saved["model"])
    return net, tuple(saved["grid"]), tuple(saved["height_range"])


def export(module, example, path: str, inputs: list[str], outputs: list[str], metadata: dict[str, str]) -> None:
    import onnx
    import torch

    torch.onnx.export(module, (example,), path, input_names=inputs, output_names=outputs, opset_version=OPSET,
                      do_constant_folding=True, dynamo=False)
    model = onnx.load(path)
    onnx.checker.check_model(model)
    for node in model.graph.node:  # the exporter records the training machine's source paths here
        node.doc_string = ""
    model.metadata_props.clear()
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, path)


def compare(module, path: str, inputs: list[np.ndarray]) -> float:
    """The largest difference between the ONNX file's outputs and the module's over the inputs."""
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    for x in inputs:
        with torch.no_grad():
            expected = module(torch.from_numpy(x))
        expected = expected if isinstance(expected, tuple) else (expected,)
        for got, want in zip(session.run(None, {session.get_inputs()[0].name: x}), expected):
            worst = max(worst, float(np.abs(got - want.numpy()).max()))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-package", required=True, help="the directory holding supermimic/ and modules/")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--elevation", required=True)
    parser.add_argument("--commit", default="", help="the training commit, for the metadata")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    package = os.path.abspath(args.training_package)
    sys.path.insert(0, package)
    # modules/__init__.py pulls in the whole training stack; the elevation network needs only its own neighbours.
    stub = type(sys)("modules")
    stub.__path__ = [os.path.join(package, "modules")]
    sys.modules["modules"] = stub
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)

    actor = load_actor(args.policy)
    path = os.path.join(args.out, "policy.onnx")
    export(actor, torch.zeros(1, actor.obs_dim), path, ["obs"], ["action"],
           {"checkpoint": os.path.basename(args.policy), "checkpoint_sha256": sha256(args.policy),
            "training_commit": args.commit})
    worst = compare(actor, path, [rng.normal(0.0, 1.0, (1, actor.obs_dim)).astype(np.float32) for _ in range(200)])
    print(f"{path}: {os.path.getsize(path)} bytes, sha256 {sha256(path)}, largest difference {worst:.2e}")
    if worst > 2e-3:
        raise SystemExit("the exported policy does not match the checkpoint")

    net, grid, height_range = load_elevation(args.elevation)
    path = os.path.join(args.out, "elevation.onnx")
    nx, ny = int(grid[3]), int(grid[4])
    export(net, torch.zeros(1, 4, nx, ny), path, ["channels"], ["elevation", "log_variance"],
           {"checkpoint": os.path.basename(args.elevation), "checkpoint_sha256": sha256(args.elevation),
            "grid": ",".join(repr(float(v)) if i < 3 else str(int(v)) for i, v in enumerate(grid)),
            "height_range": ",".join(repr(float(v)) for v in height_range)})
    frames = []
    for _ in range(200):
        x = np.zeros((1, 4, nx, ny), np.float32)
        x[0, 3] = rng.random((nx, ny)) < 0.7
        x[0, 0] = (rng.uniform(-1.0, 0.0, (nx, ny))) * x[0, 3]
        x[0, 1] = x[0, 0] - rng.uniform(0.0, 0.1, (nx, ny)) * x[0, 3]
        x[0, 2] = np.log1p(rng.integers(1, 6, (nx, ny))) * x[0, 3]
        frames.append(x)
    worst = compare(net, path, frames)
    print(f"{path}: {os.path.getsize(path)} bytes, sha256 {sha256(path)}, largest difference {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("the exported elevation network does not match the checkpoint")


if __name__ == "__main__":
    main()
