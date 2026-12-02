"""Corrections that work with any orientation algorithm.

RestBias and MagGate are pipeline steps before the algorithm (Sample -> Sample);
accel_weight and is_calm are used inside the algorithms.

- RestBias (ZARU, zero angular rate update): while the sensor is still, the
  gyroscope shows only its bias, so the bias is estimated about all three axes
  — also about the vertical, which the accelerometer cannot see — and
  subtracted. It removes the heading drift of the 6-axis algorithms.
- MagGate: the magnetometer value is dropped (s.mag = None) when the field
  strength or its inclination differs from the reference, or when the heading
  it gives differs from the current estimate by more than max_innovation_deg:
  then something magnetic is near and the field does not point to the north.
  A magnet near the sensor can turn the field almost horizontally without
  changing its strength (a laptop at 10 cm: 17° of heading at -5 % of
  strength), so the heading check is needed too. After resync_s seconds of
  only heading-check rejections the values are accepted again (the estimate
  itself may be wrong).
- accel_weight: how much to trust the accelerometer now — more at rest, less
  while accelerating (it then shows not only gravity), not at all at > 10 % from g.
"""

from collections import deque

import numpy as np

from common.gravity import LOCAL_GRAVITY
from common.sample import Sample
from orientation.initial import heading_error


def is_calm(s: Sample, acc_tol: float = 0.02, max_rate_dps: float = 50.0) -> bool:
    """No strong acceleration or fast rotation: |acc| near g, slow turning."""
    return (abs(np.linalg.norm(s.acc) - LOCAL_GRAVITY) < acc_tol * LOCAL_GRAVITY
            and np.degrees(np.linalg.norm(s.gyro)) < max_rate_dps)


def accel_weight(s: Sample) -> float:
    """Multiplier of the accelerometer correction gain."""
    deviation = abs(np.linalg.norm(s.acc) - LOCAL_GRAVITY) / LOCAL_GRAVITY
    rate = np.degrees(np.linalg.norm(s.gyro))
    if deviation < 0.01 and rate < 2.0:
        return 4.0  # at rest the accelerometer shows gravity only: level out quickly
    if deviation > 0.1:
        return 0.0
    return (1.0 - deviation / 0.1) * max(0.0, 1.0 - rate / 500.0)


class RestBias:
    def __init__(self, tau: float = 5.0, window_s: float = 0.3, max_rate_dps: float = 1.0, acc_tol: float = 0.02) -> None:
        self.tau = tau                        # s, time constant of the bias estimate
        self.window_s = window_s              # s, how long the sensor must be still
        self.max_rate = np.radians(max_rate_dps)
        self.acc_tol = acc_tol * LOCAL_GRAVITY
        self.bias = np.zeros(3)               # rad/s
        self.window: deque[tuple[float, np.ndarray, bool]] = deque()
        self.gyro_sum = np.zeros(3)           # running sums over the window
        self.moving = 0

    def __call__(self, s: Sample) -> Sample:
        still = (np.linalg.norm(s.gyro - self.bias) < self.max_rate
                 and abs(np.linalg.norm(s.acc) - LOCAL_GRAVITY) < self.acc_tol)
        self.window.append((s.t, s.gyro, still))
        self.gyro_sum = self.gyro_sum + s.gyro
        self.moving += not still
        while self.window[-1][0] - self.window[0][0] > self.window_s:
            _, gyro, flag = self.window.popleft()
            self.gyro_sum = self.gyro_sum - gyro
            self.moving -= not flag
        if s.dt > 0 and self.moving == 0 and self.window[-1][0] - self.window[0][0] >= 0.9 * self.window_s:
            mean = self.gyro_sum / len(self.window)
            self.bias += (mean - self.bias) * min(1.0, s.dt / self.tau)
        s.gyro = s.gyro - self.bias
        return s


class MagGate:
    def __init__(self, field_ut: float | None = None, dip_deg: float | None = None,
                 field_tol: float = 0.07, dip_tol_deg: float = 3.0, max_innovation_deg: float = 10.0,
                 resync_s: float = 20.0, learn_s: float = 5.0) -> None:
        """Reference from the calibration (field, dip); without it the reference is
        learnt from the first `learn_s` seconds of readings. The tolerances are
        ~3 times the spread of clean readings (SENSOR.md)."""
        self.field = field_ut
        self.dip = dip_deg
        self.field_tol = field_tol
        self.dip_tol = dip_tol_deg
        self.max_innovation = np.radians(max_innovation_deg)
        self.resync_s = resync_s
        self.learn_s = learn_s
        self.ahrs = None             # set by the pipeline: its current orientation is the heading to check against
        self.rejected_since: float | None = None
        self.learning: list[tuple[float, float]] = []
        self.start_t: float | None = None
        self.passed = 0
        self.dropped = 0

    def __call__(self, s: Sample) -> Sample:
        if s.mag is None:
            return s
        field = np.linalg.norm(s.mag)
        acc = np.linalg.norm(s.acc)
        calm = abs(acc - LOCAL_GRAVITY) < 0.05 * LOCAL_GRAVITY
        dip = np.degrees(np.arcsin(np.clip(-(s.mag @ s.acc) / field / acc, -1, 1))) if calm else None
        if self.field is None:
            self._learn(s.t, field, dip)
        if self.field is not None and (abs(field - self.field) > self.field_tol * self.field
                                       or (dip is not None and self.dip is not None and abs(dip - self.dip) > self.dip_tol)):
            s.mag = None
        elif self._heading_differs(s):
            s.mag = None
        if s.mag is None:
            self.dropped += 1
        else:
            self.passed += 1
        return s

    def _heading_differs(self, s: Sample) -> bool:
        q = getattr(self.ahrs, "q", None)
        if q is None or not getattr(self.ahrs, "yaw_from_mag", False):
            return False  # the algorithm has not taken its heading from the magnetometer yet
        if abs(heading_error(q, s.mag)) <= self.max_innovation:
            self.rejected_since = None
            return False
        if self.rejected_since is None:
            self.rejected_since = s.t
        if s.t - self.rejected_since > self.resync_s:
            self.rejected_since = None
            return False  # too long: the estimate itself has drifted, follow the magnetometer again
        return True

    def _learn(self, t: float, field: float, dip: float | None) -> None:
        if self.start_t is None:
            self.start_t = t
        if dip is not None:
            self.learning.append((field, dip))
        if t - self.start_t >= self.learn_s and len(self.learning) >= 10:
            self.field, self.dip = np.median(self.learning, axis=0)
