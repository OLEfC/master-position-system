"""Complementary filter: the gyroscope, slowly pulled towards the accelerometer
(roll, pitch) and, with 9 axes, towards the magnetometer (yaw).

Every step:
1. integrate the gyroscope, as in orientation/gyro.py;
2. turn the measured 'up' (accelerometer) into N with the current orientation
   and rotate the orientation a fraction dt / tau_acc of the way to the true
   'up' (0, 0, 1). The rotation axis is horizontal, so the yaw does not change.
   Skipped while |acc| differs from g: then the sensor is accelerating and the
   accelerometer does not show only gravity;
3. (9 axes) turn the horizontal magnetic field to north (+Y in ENU) by a
   fraction dt / tau_mag, rotating about the vertical, so roll and pitch do not
   change.

tau is the time constant: errors decay as exp(-t / tau). A small tau trusts
the accelerometer / magnetometer more (fast, but noisier); a large one trusts
the gyroscope more.

adaptive=1: instead of skipping the tilt correction at |acc| != g, its gain is
multiplied by accel_weight (orientation/corrections.py): x4 at rest, smaller
while accelerating.
"""

import numpy as np

from common.gravity import LOCAL_GRAVITY
from common.quaternion import from_rotation_vector, multiply, normalize, rotate
from common.sample import Sample
from orientation.corrections import accel_weight
from orientation.initial import heading_error, initial_orientation, turn_about_vertical

UP = np.array([0.0, 0.0, 1.0])


class Complementary:
    def __init__(self, axes: int = 6, tau_acc: float = 1.0, tau_mag: float = 5.0, acc_gate: float = 0.1,
                 adaptive: float = 0) -> None:
        if axes not in (6, 9):
            raise ValueError("axes must be 6 or 9")
        self.axes = axes
        self.tau_acc = tau_acc
        self.tau_mag = tau_mag
        self.acc_gate = acc_gate * LOCAL_GRAVITY  # m/s², allowed difference of |acc| from g
        self.adaptive = bool(adaptive)
        self.q: np.ndarray | None = None
        self.last_gyro: np.ndarray | None = None
        self.last_mag_t: float | None = None
        self.yaw_from_mag = False  # 9 axes: the yaw is set from the first magnetometer value

    def __call__(self, s: Sample) -> Sample:
        if self.q is None or s.restart:
            self.q = initial_orientation(s.acc, s.mag if self.axes == 9 else None)
            self.yaw_from_mag = s.mag is not None
            self.last_mag_t = s.t if s.mag is not None else None
        else:
            omega = (self.last_gyro + s.gyro) / 2
            self.q = normalize(multiply(self.q, from_rotation_vector(omega * s.dt)))
            self._correct_tilt(s)
            if self.axes == 9 and s.mag is not None:
                if self.yaw_from_mag:
                    self._correct_yaw(s)
                else:
                    self.q = initial_orientation(s.acc, s.mag)
                    self.yaw_from_mag = True
                self.last_mag_t = s.t
        self.last_gyro = s.gyro
        s.q = self.q
        return s

    def _correct_tilt(self, s: Sample) -> None:
        norm = np.linalg.norm(s.acc)
        weight = accel_weight(s) if self.adaptive else float(abs(norm - LOCAL_GRAVITY) <= self.acc_gate)
        if weight == 0:
            return
        up = rotate(self.q, s.acc / norm)          # measured 'up' in N
        axis = np.cross(up, UP)                    # horizontal
        angle = np.arctan2(np.linalg.norm(axis), up @ UP)
        if angle < 1e-9:
            return
        step = angle * min(1.0, weight * s.dt / self.tau_acc)
        self.q = normalize(multiply(from_rotation_vector(axis / np.linalg.norm(axis) * step), self.q))

    def _correct_yaw(self, s: Sample) -> None:
        dt = s.t - self.last_mag_t if self.last_mag_t is not None else 0.1
        self.q = turn_about_vertical(self.q, heading_error(self.q, s.mag) * min(1.0, dt / self.tau_mag))
