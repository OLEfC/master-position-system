"""Madgwick filter (S. Madgwick, 2010): 6 axes (IMU) and 9 axes (MARG), in ENU.

Each step integrates the gyroscope and moves the orientation down the gradient
of an error function: how far the reference directions in N — gravity 'up'
and, with 9 axes, the Earth's magnetic field — turned into the sensor axes are
from the measured directions. The step is a fixed rate `beta` along the
normalized gradient:

    q̇ = ½ q ⊗ (0, ω) − beta · ∇f / |∇f|

Our q (sensor -> N) is the same quaternion as in Madgwick's code, so the error
functions and Jacobians are those of the paper (eq. 19–20). In ENU the field
reference is b = (0, b_north, b_up) instead of (b_north, 0, b_down).

The magnetometer comes 10 times a second, so the last value is used until a
new one arrives (as in the original, which expects a value every step);
values older than MAG_MAX_AGE_S are not used.

Variants (off by default, the original is the paper's algorithm):
- heading_only=1: the magnetometer only turns the heading (about the vertical,
  at the same rate beta), the gradient uses the accelerometer only; in the
  original the field also pulls roll / pitch (T9: 2-3.5 deg);
- adaptive=1: beta is multiplied by accel_weight (x4 at rest, smaller while
  accelerating).
"""

import numpy as np

from common.quaternion import multiply, normalize, to_matrix
from common.sample import Sample
from orientation.corrections import accel_weight
from orientation.initial import heading_error, initial_orientation, turn_about_vertical

UP = np.array([0.0, 0.0, 1.0])
MAG_MAX_AGE_S = 0.5


def objective(q: np.ndarray, d: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """f = R(q)ᵀ d − s and its Jacobian over q: the reference direction d (in N)
    turned into the sensor axes, minus the measured direction s."""
    w, x, y, z = q
    dx, dy, dz = d
    f = np.array([
        2 * dx * (0.5 - y * y - z * z) + 2 * dy * (w * z + x * y) + 2 * dz * (x * z - w * y) - s[0],
        2 * dx * (x * y - w * z) + 2 * dy * (0.5 - x * x - z * z) + 2 * dz * (w * x + y * z) - s[1],
        2 * dx * (w * y + x * z) + 2 * dy * (y * z - w * x) + 2 * dz * (0.5 - x * x - y * y) - s[2],
    ])
    j = np.array([
        [2 * dy * z - 2 * dz * y, 2 * dy * y + 2 * dz * z, -4 * dx * y + 2 * dy * x - 2 * dz * w, -4 * dx * z + 2 * dy * w + 2 * dz * x],
        [-2 * dx * z + 2 * dz * x, 2 * dx * y - 4 * dy * x + 2 * dz * w, 2 * dx * x + 2 * dz * z, -2 * dx * w - 4 * dy * z + 2 * dz * y],
        [2 * dx * y - 2 * dy * x, 2 * dx * z - 2 * dy * w - 4 * dz * x, 2 * dx * w + 2 * dy * z - 4 * dz * y, 2 * dx * x + 2 * dy * y],
    ])
    return f, j


class Madgwick:
    def __init__(self, axes: int = 6, beta: float | None = None, heading_only: float = 0, adaptive: float = 0) -> None:
        if axes not in (6, 9):
            raise ValueError("axes must be 6 or 9")
        self.axes = axes
        # The values from Madgwick's paper: 0.033 (IMU) and 0.041 (MARG) rad/s.
        self.beta = beta if beta is not None else (0.041 if axes == 9 else 0.033)
        self.heading_only = bool(heading_only)
        self.adaptive = bool(adaptive)
        self.q: np.ndarray | None = None
        self.mag: np.ndarray | None = None
        self.mag_t = -np.inf
        self.yaw_from_mag = False

    def __call__(self, s: Sample) -> Sample:
        if s.mag is not None:
            self.mag, self.mag_t = s.mag, s.t
        if self.q is None or s.restart:
            self.q = initial_orientation(s.acc, s.mag if self.axes == 9 else None)
            self.yaw_from_mag = s.mag is not None
        elif self.axes == 9 and s.mag is not None and not self.yaw_from_mag:
            self.q = initial_orientation(s.acc, s.mag)
            self.yaw_from_mag = True
        else:
            self.q = self._step(s)
        s.q = self.q
        return s

    def _step(self, s: Sample) -> np.ndarray:
        q = self.q
        gradient = np.zeros(4)
        acc = np.linalg.norm(s.acc)
        if acc > 0:
            f, j = objective(q, UP, s.acc / acc)
            gradient += j.T @ f
        if self.axes == 9 and not self.heading_only and self.mag is not None and s.t - self.mag_t <= MAG_MAX_AGE_S:
            m = self.mag / np.linalg.norm(self.mag)
            h = to_matrix(q) @ m                                  # the measured field in N
            reference = np.array([0.0, np.hypot(h[0], h[1]), h[2]])  # horizontal part to north (+Y)
            f, j = objective(q, reference, m)
            gradient += j.T @ f
        beta = self.beta * (accel_weight(s) if self.adaptive else 1.0)
        q_dot = 0.5 * multiply(q, np.concatenate([[0.0], s.gyro]))
        size = np.linalg.norm(gradient)
        if size > 0:
            q_dot = q_dot - beta * gradient / size
        q = normalize(q + q_dot * s.dt)
        if self.axes == 9 and self.heading_only and s.mag is not None:
            # the same fixed rate as the gradient step, over the 0.1 s since the previous value
            limit = self.beta * 0.1
            q = turn_about_vertical(q, float(np.clip(heading_error(q, s.mag), -limit, limit)))
        return q
