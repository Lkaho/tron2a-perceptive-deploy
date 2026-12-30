# SPDX-License-Identifier: Apache-2.0
"""The numpy and ONNX port against the training code it replaces, on 10 s of recorded walking.

``data/reference.npz`` holds every input and output of the PyTorch reference (the training's own actor, elevation
network and maps) over a staircase and a row of gaps in MuJoCo, true pose and ideal camera.
"""
import os
import unittest

import numpy as np

from perceptive.camera import CameraMount
from perceptive.kinematics import legs_from_joints
from perceptive.mapper import Mapper
from perceptive.policy import LEGS, WHEELS, TerrainPolicy
from perceptive.rotations import gravity_in_base, quat_to_matrix, yaw_of

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(os.path.dirname(HERE), "controllers", "model", "WF_TRON2A_PERCEPTIVE")
STANCE = np.array([0.6281, -0.0191, 0.0494, -1.0406, 0.0, 0.6281, 0.0191, -0.0494, -1.0406, 0.0])


class TrainedMount(CameraMount):
    """The mount as the training computed it: 60 degrees from a quaternion rounded to (0.866, 0, 0.5, 0) and never
    normalized, 5e-5 off a rotation.  That moves a few points a frame over a cell's border, so the comparison needs it."""

    @property
    def rotation(self):
        return np.array([[0.5, 0.0, 0.866], [0.0, 1.0, 0.0], [-0.866, 0.0, 0.5]])


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(os.path.join(HERE, "data", "reference.npz")) as f:
            cls.ref = {k: f[k] for k in f.files}

    def replay(self):
        """Every step's (observation, targets, seen) from the port, fed the recorded inputs and, as the last action, the
        reference's own: with the robot's motion fixed, a difference in it grows tenfold every ten steps."""
        ref, out = self.ref, []
        frames = dict(zip(ref["depth_step"].tolist(), ref["depth"]))
        for run in np.unique(ref["run"]):
            mapper = Mapper(os.path.join(MODEL, "elevation.onnx"), TrainedMount(), self_filter=False, threaded=False)
            mapper.maps.rng = np.random.default_rng(int(ref["seed"]) + int(run))
            policy = TerrainPolicy(os.path.join(MODEL, "policy.onnx"), STANCE)
            for t in np.flatnonzero(ref["run"] == run):
                quat = ref["quat"][t]
                if t in frames:
                    mapper.submit(frames[t], ref["position"][t], quat, ref["q"][t])
                mapper.collect(ref["position"][t], quat)
                patch, variance, seen = mapper.maps.patch(ref["position"][t], yaw_of(quat),
                                                          ref["wheels"][t])
                obs = policy.observe(ang_vel=ref["ang_vel"][t], gravity=gravity_in_base(quat), q=ref["q"][t],
                                     dq=ref["dq"][t], command=ref["command"][t], patch=patch, variance=variance)
                out.append((obs, policy.act(obs), seen))
                policy.executed = ref["target"][t].astype(float)
                policy.executed[LEGS] -= STANCE[LEGS]
        return [np.stack(v) for v in zip(*out)]

    def test_same_outputs(self):
        obs, target, seen = self.replay()
        ref = self.ref
        difference = np.abs(obs[:, ref["obs_columns"]] - ref["obs"])
        self.assertLess(difference.max(), 5.0e-4)
        np.testing.assert_array_equal(seen, ref["seen"])
        self.assertLess(np.abs(target - ref["target"])[:, LEGS].max(), 1.0e-4)
        self.assertLess(np.abs(target - ref["target"])[:, WHEELS].max(), 1.0e-3)

    def test_wheel_positions(self):
        """The legs' forward kinematics against the simulator's wheel centres."""
        ref = self.ref
        for t in range(0, len(ref["run"]), 7):
            rotation = quat_to_matrix(ref["quat"][t])
            for leg, wheel in zip(legs_from_joints(ref["q"][t]), ref["wheels"][t]):
                np.testing.assert_allclose(ref["position"][t] + rotation @ leg.wheel, wheel, atol=4.0e-3)


if __name__ == "__main__":
    unittest.main()
