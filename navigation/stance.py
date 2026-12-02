"""Stance detectors: is the foot on the ground now. Both are callables Sample -> bool.

StanceDetector (threshold): the foot is on the ground when for at least `min_s`
seconds it turns slower than `gyro_dps` and |acc| differs from g by less than
`acc_tol`. In the swing the foot turns at hundreds of °/s; in normal walking
it stands still for 0.1-0.3 s of every step.

The short stances it sometimes gives (5-45 ms, 6-12 per 97 steps) are not in
the swing: they come right after the heel strike, the foot is already on the
ground and then rocks once more above 40 °/s before it settles. The velocity
there is 0.05-0.09 m/s, so ZUPT is right to zero it (2026-11-21, ITERATION_2 T4).

ShoeDetector (SHOE, Skog et al. 2010, "Zero-velocity detection — an algorithm
evaluation"): over the last `window_s` seconds

    T = mean of  |acc − g·â|² / acc_sigma²  +  |ω|² / gyro_sigma²,   â = mean direction of acc,

and the foot is on the ground when T < gamma. The accelerometer and the
gyroscope are weighed together, and the window averages out short spikes. The
sigmas are the threshold detector's limits, so gamma = 1 means "on average
inside them". gamma = 2 and a 50 ms window were the best on five recordings
(2026-11-21): the height grows 0.7 cm per step on average instead of 1.2;
gamma 4 or a 100 ms window make the stances so long that the steps shorten.
"""

from collections import deque

import numpy as np

from common.gravity import LOCAL_GRAVITY
from common.sample import Sample


class StanceDetector:
    def __init__(self, gyro_dps: float = 40.0, acc_tol: float = 1.0, min_s: float = 0.04) -> None:
        self.max_rate = np.radians(gyro_dps)  # rad/s
        self.acc_tol = acc_tol                # m/s²
        self.min_s = min_s                    # s
        self.still_since: float | None = None

    def __call__(self, s: Sample) -> bool:
        still = (np.linalg.norm(s.gyro) < self.max_rate
                 and abs(np.linalg.norm(s.acc) - LOCAL_GRAVITY) < self.acc_tol)
        if not still:
            self.still_since = None
            return False
        if self.still_since is None:
            self.still_since = s.t
        return s.t - self.still_since >= self.min_s


class ShoeDetector:
    def __init__(self, gamma: float = 2.0, window_s: float = 0.05, acc_sigma: float = 1.0, gyro_dps: float = 40.0) -> None:
        self.gamma = gamma
        self.window_s = window_s                  # s
        self.acc_sigma = acc_sigma                # m/s²
        self.gyro_sigma = np.radians(gyro_dps)    # rad/s
        self.window: deque[tuple[float, np.ndarray, np.ndarray]] = deque()

    def __call__(self, s: Sample) -> bool:
        if s.restart:
            self.window.clear()
        self.window.append((s.t, s.acc, s.gyro))
        while s.t - self.window[0][0] > self.window_s:
            self.window.popleft()
        if len(self.window) < 2:
            return False
        acc = np.array([a for _, a, _ in self.window])
        gyro = np.array([w for _, _, w in self.window])
        direction = acc.mean(axis=0)
        direction /= np.linalg.norm(direction)
        acc_term = np.sum((acc - LOCAL_GRAVITY * direction) ** 2, axis=1) / self.acc_sigma ** 2
        gyro_term = np.sum(gyro ** 2, axis=1) / self.gyro_sigma ** 2
        return float(np.mean(acc_term + gyro_term)) < self.gamma
