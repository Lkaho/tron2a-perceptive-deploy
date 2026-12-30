# SPDX-License-Identifier: Apache-2.0
"""The leg odometry on 8 s of recorded sensors: down a staircase and into low bars, where it is hardest.

``data/odometry.npz``: 500 Hz messages from the MuJoCo robot under the policy, with the true base position.
"""
import os
import unittest

import numpy as np

from perceptive.odometry import KinematicOdometry, PoseHistory

HERE = os.path.dirname(os.path.abspath(__file__))


def errors(log, bias=0.0, upset=None):
    """(t, 3) the odometry's position error; ``bias`` on the accelerometer, m/s^2; ``upset``: a velocity error put in
    after 2 s."""
    odometry, out = KinematicOdometry(), []
    for k in range(len(log["time"])):
        if upset is not None and k == 1000:
            odometry.velocity = odometry.velocity + upset
        odometry.update(log["time"][k], log["quat"][k], log["gyro"][k], log["accel"][k] + bias, log["q"][k],
                        log["dq"][k], log["tau"][k])
        out.append(odometry.position - log["position"][k])
    return np.array(out)


class OdometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = {}
        with np.load(os.path.join(HERE, "data", "odometry.npz")) as f:
            for key in f.files:
                run, _, name = key.partition(".")
                cls.logs.setdefault(run, {})[name] = f[key].astype(float)

    def within(self, error, seconds, xy, z):
        """No stretch of ``seconds`` changes the error by more than ``xy`` and ``z`` m."""
        n = round(500 * seconds)
        change = error[n:] - error[:-n]
        self.assertLess(np.linalg.norm(change[:, :2], axis=1).max(), xy)
        self.assertLess(np.abs(change[:, 2]).max(), z)

    def test_drift_over_the_metre_the_map_is_used(self):
        for name, log in self.logs.items():
            with self.subTest(name):
                self.within(errors(log), 1.5, 0.05, 0.07)
                self.within(errors(log, bias=np.array([0.1, -0.1, 0.1])), 1.5, 0.05, 0.09)

    def test_recovers_from_a_wrong_velocity(self):
        log = self.logs["stairs_down"]
        error = errors(log, upset=np.array([1.0, -0.5, 0.7]))
        self.within(error[1500:], 1.0, 0.05, 0.07)


class PoseHistoryTest(unittest.TestCase):
    def test_nearest(self):
        history = PoseHistory()
        self.assertIsNone(history.at(0.0))
        for k in range(1000):
            history.push(0.002 * k, (k, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), np.zeros(10))
        self.assertEqual(history.at(1.9012)[0][0], 951)
        self.assertEqual(history.at(9.0)[0][0], 999)
        self.assertIsNone(history.at(0.5))


if __name__ == "__main__":
    unittest.main()
