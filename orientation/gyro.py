"""Orientation from the gyroscope only: the baseline without any correction.

q ← q ⊗ exp(ω·dt / 2), with ω the mean of the previous and the current sample.
Roll and pitch start from the accelerometer, yaw = 0. After a restart the
orientation starts again: what happened during the gap is unknown.
"""

import numpy as np

from common.quaternion import from_rotation_vector, multiply, normalize
from common.sample import Sample
from orientation.initial import initial_orientation


class GyroIntegration:
    def __init__(self) -> None:
        self.q: np.ndarray | None = None
        self.last_gyro: np.ndarray | None = None

    def __call__(self, s: Sample) -> Sample:
        if self.q is None or s.restart:
            self.q = initial_orientation(s.acc)
        else:
            omega = (self.last_gyro + s.gyro) / 2
            self.q = normalize(multiply(self.q, from_rotation_vector(omega * s.dt)))
        self.last_gyro = s.gyro
        s.q = self.q
        return s
