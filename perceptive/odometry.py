# SPDX-License-Identifier: Apache-2.0
"""Where the base is, from the IMU and the legs alone: enough to keep the map straight over the metre that matters.

The SDK reports no base position.  A wheel on the ground rolls: the rim's touching point stands still, so the base moves by
minus what the leg and the wheel's spin say that point does.  ``KinematicOdometry`` predicts the base's velocity with the
accelerometer and corrects it with each wheel's rolling, trusted by the load on that wheel as the joint torques show it.

Two things keep the correction honest on stairs.  On an edge the wheel touches well away from its lowest point, for a
tenth of a second at a time, so where it touches is taken as uncertain and the climb rests on the accelerometer then.
And a swinging leg's own inertia looks like a load of up to 300 N, so a wheel must also agree with the prediction: one
off by more than the prediction's own doubt is in the air, or slipping, and is left out.  Orientation is the IMU's own.

The map cancels whatever drift was there when the ground was seen (elevation_map), so the errors to watch are the
distance scale and the climb over the last metre.
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .kinematics import WHEEL_RADIUS, legs_from_joints
from .rotations import cross, quat_to_matrix

GRAVITY = 9.81


class KinematicOdometry:
    """Call ``update`` with every state (500 Hz); read ``position`` and ``velocity``, world frame, from start."""

    ACCEL_NOISE = 0.1  # m/s per sqrt(s): how fast the predicted velocity goes stale
    ROLL_NOISE = 0.1  # m/s: a fully loaded wheel's rolling
    ANGLE_NOISE = 0.8  # rad: where around its rim the wheel touches
    GATE = 2.0  # standard deviations a wheel may disagree with the prediction by
    LOST = 0.3  # s without one wheel that agrees, after which the prediction is what is wrong
    LEG_WEIGHT = 54.0  # N of a leg's own weight the joints carry and the force from their torques misses

    def __init__(self, contact_force=(80.0, 120.0)):
        self.force_low, self.force_high = (float(v) for v in contact_force)
        self.reset()

    def reset(self) -> None:
        self.position = np.zeros(3)
        self.velocity = np.zeros(3)
        self.spread = np.eye(3)  # the velocity's covariance, (m/s)^2
        self.load = np.zeros(2)  # N on each wheel, left first
        self.stamp = None
        self.unconfirmed = 0.0  # s since a wheel last agreed

    def update(self, stamp: float, quat, gyro, accel, q, dq, tau) -> None:
        """One state: seconds, base orientation (w, x, y, z), IMU gyro (rad/s) and accelerometer (m/s^2, +g at rest),
        and the ten joints' angles, speeds and measured torques."""
        dt = 0.0 if self.stamp is None else min(max(float(stamp) - self.stamp, 0.0), 0.05)
        self.stamp = float(stamp)
        rotation = quat_to_matrix(quat)
        gyro, dq, tau = np.asarray(gyro, float), np.asarray(dq, float), np.asarray(tau, float)
        previous = self.velocity.copy()
        accel = rotation @ np.asarray(accel, float) - np.array([0.0, 0.0, GRAVITY])
        self.velocity = self.velocity + accel * dt
        self.spread = self.spread + self.ACCEL_NOISE ** 2 * dt * np.eye(3)
        self.unconfirmed += dt
        if self.unconfirmed > self.LOST:
            self.spread, self.unconfirmed = np.eye(3), 0.0
        for k, leg in enumerate(legs_from_joints(q)):
            joints = slice(5 * k, 5 * k + 4)
            jacobian = leg.wheel_jacobian()
            # The ground's push on the wheel balances the leg's joint torques: tau = -J^T f.
            force = np.linalg.solve(jacobian @ jacobian.T + 1.0e-9 * np.eye(3), jacobian @ -tau[joints])
            force = force + self.LEG_WEIGHT * rotation[2]
            self.load[k] = np.linalg.norm(force) if rotation[2] @ force > 0.0 else 0.0
            trust = min(max((self.load[k] - self.force_low) / (self.force_high - self.force_low), 0.0), 1.0)
            if trust <= 0.0:
                continue
            # The wheel's angular velocity in the base frame, and its lowest point: down, square to the axle.
            spin = gyro + leg.axes[:4].T @ dq[joints] + leg.axle * dq[5 * k + 4]
            down = (rotation[2] @ leg.axle) * leg.axle - rotation[2]
            contact = WHEEL_RADIUS * down / max(np.linalg.norm(down), 1.0e-6)
            rim = cross(spin, contact)
            measured = -rotation @ (cross(gyro, leg.wheel) + jacobian @ dq[joints] + rim)
            # A touching point further round the rim turns the rim's velocity about the axle by as much.
            turned = self.ANGLE_NOISE * (rotation @ cross(leg.axle, rim))
            noise = (self.ROLL_NOISE / trust) ** 2 * np.eye(3) + np.outer(turned, turned)
            doubt = np.linalg.inv(self.spread + noise)
            off = measured - self.velocity
            if off @ doubt @ off > self.GATE ** 2:
                continue
            gain = self.spread @ doubt
            self.velocity = self.velocity + gain @ off
            self.spread = self.spread - gain @ self.spread
            self.unconfirmed = 0.0
        self.position = self.position + 0.5 * (previous + self.velocity) * dt


class PoseHistory:
    """The last poses by time, so that a depth frame is placed where the base was when it was taken."""

    def __init__(self, seconds: float = 1.0, rate: float = 500.0):
        self.items = collections.deque(maxlen=int(math.ceil(seconds * rate)))

    def clear(self) -> None:
        self.items.clear()

    def push(self, stamp: float, position, quat, q) -> None:
        self.items.append((float(stamp), np.array(position, float), np.array(quat, float), np.array(q, float)))

    def at(self, stamp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The recorded (position, quaternion, joint angles) nearest to ``stamp``; None when it is older than all."""
        if not self.items or stamp < self.items[0][0] - 0.01:
            return None
        best = self.items[-1]
        for item in reversed(self.items):
            if abs(item[0] - stamp) > abs(best[0] - stamp):
                break
            best = item
        return best[1:]
