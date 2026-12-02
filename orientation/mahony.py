"""Mahony filter (Mahony, Hamel, Pflimlin 2008: nonlinear complementary filter
on SO(3)), 6 axes and 9 axes, in ENU.

The error between a measured and an estimated direction (gravity 'up' and,
with 9 axes, the magnetic field) is their cross product: a rotation axis whose
length is about the angle between them. It corrects the gyroscope through a
PI controller:

    ω' = ω − b̂ + kp·e,      b̂ ← b̂ − ki·e·dt

Without the integral part (ki = 0) this is a complementary filter with a time
constant 1 / kp. The integral part b̂ is an online estimate of the gyroscope
bias left after calibration (it shifts by up to 0.05 °/s, SENSOR.md). With 6
axes only the bias about horizontal axes can be seen; the bias about the
vertical needs the magnetometer.

As in Madgwick, the last magnetometer value is used until a new one arrives,
values older than MAG_MAX_AGE_S are not used.

Variants (off by default, the original is the paper's algorithm):
- heading_only=1: only the part of the magnetic error about the vertical is
  used, so the field turns the heading but not roll / pitch;
- freeze=1: the bias estimate is not updated while the sensor accelerates or
  turns fast (in walking the original learnt a wrong bias, T9);
- adaptive=1: the accelerometer error is multiplied by accel_weight.
"""

import numpy as np

from common.quaternion import from_rotation_vector, multiply, normalize, to_matrix
from common.sample import Sample
from orientation.corrections import accel_weight, is_calm
from orientation.initial import initial_orientation

MAG_MAX_AGE_S = 0.5


class Mahony:
    def __init__(self, axes: int = 6, kp: float = 1.0, ki: float = 0.02,
                 heading_only: float = 0, freeze: float = 0, adaptive: float = 0) -> None:
        if axes not in (6, 9):
            raise ValueError("axes must be 6 or 9")
        self.axes = axes
        self.kp = kp  # 1/s: corrects the orientation with a time constant 1 / kp
        self.ki = ki  # 1/s²: the bias estimate settles in about kp / ki seconds
        self.heading_only = bool(heading_only)
        self.freeze = bool(freeze)
        self.adaptive = bool(adaptive)
        self.q: np.ndarray | None = None
        self.bias = np.zeros(3)  # rad/s, estimated gyroscope bias left after calibration
        self.mag: np.ndarray | None = None
        self.mag_t = -np.inf
        self.yaw_from_mag = False

    def __call__(self, s: Sample) -> Sample:
        if s.mag is not None:
            self.mag, self.mag_t = s.mag, s.t
        # After a reconnect the bias estimate is kept: reconnecting does not change the bias.
        if self.q is None or s.restart:
            self.q = initial_orientation(s.acc, s.mag if self.axes == 9 else None)
            self.yaw_from_mag = s.mag is not None
        elif self.axes == 9 and s.mag is not None and not self.yaw_from_mag:
            self.q = initial_orientation(s.acc, s.mag)
            self.yaw_from_mag = True
        else:
            self._step(s)
        s.q = self.q
        return s

    def _step(self, s: Sample) -> None:
        r = to_matrix(self.q)  # sensor -> N; its rows are the N axes in sensor axes
        error = np.zeros(3)
        acc = np.linalg.norm(s.acc)
        if acc > 0:
            weight = accel_weight(s) if self.adaptive else 1.0
            error += weight * np.cross(s.acc / acc, r[2])  # measured 'up' × estimated 'up'
        if self.axes == 9 and self.mag is not None and s.t - self.mag_t <= MAG_MAX_AGE_S:
            m = self.mag / np.linalg.norm(self.mag)
            h = r @ m                                                # the measured field in N
            reference = np.array([0.0, np.hypot(h[0], h[1]), h[2]])  # horizontal part to north (+Y)
            magnetic = np.cross(m, r.T @ reference)                  # measured field × estimated field
            if self.heading_only:
                magnetic = (magnetic @ r[2]) * r[2]                  # only the rotation about the vertical
            error += magnetic
        if not (self.freeze and not is_calm(s)):
            self.bias -= self.ki * error * s.dt
        omega = s.gyro - self.bias + self.kp * error
        self.q = normalize(multiply(self.q, from_rotation_vector(omega * s.dt)))
