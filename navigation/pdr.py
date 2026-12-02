"""Step-and-heading navigation (PDR) from the sensor on the torso (iteration 3).

The torso never stands still while walking, so ZUPT is not possible there;
instead every step moves the person by one step length along the heading:

- step: a peak of the vertical acceleration (smoothed over smooth_s), above
  threshold and at least min_step_s after the previous one — about the heel
  strike (2026-11-11: 183 of 194 steps of the feet, 136 ms before the foot
  stance is seen);
- length (Weinberg 2002): K·(max − min)^¼ of the vertical acceleration since
  the previous step; K depends on the person and is learnt from the feet
  (navigation/fusion.py) or given;
- heading: of the torso AHRS with the magnetometer (TORSO_AHRS), the sensor
  axis that is most horizontal at the start; a constant offset between it and
  the walking direction does not matter: the path is turned to fit anyway.

The steps are kept (time, Weinberg term, heading), so the path can be
computed with any K: path(k).
"""

from collections import deque

import numpy as np

from common.gravity import LOCAL_GRAVITY
from common.quaternion import rotate, to_matrix


class TorsoPDR:
    def __init__(self, smooth_s: float = 0.15, threshold: float = 0.8, min_step_s: float = 0.3) -> None:
        self.smooth_s = smooth_s        # s, moving average of the vertical acceleration
        self.threshold = threshold      # m/s², a step peak is higher
        self.min_step_s = min_step_s    # s, steps closer than this are one step
        self.window: deque[tuple[float, float]] = deque()
        self.axis: int | None = None
        self.peak: tuple[float, float, float] | None = None  # (t, value, heading) of the peak being climbed
        self.low = np.inf               # lowest smoothed value since the previous step
        self.high = -np.inf
        self.last_step_t = -np.inf
        self.steps: list[tuple[float, float, float]] = []    # (t, (max - min)^¼, heading)

    def __call__(self, s) -> bool:
        """One torso sample with s.q from the torso AHRS; True when a step is counted."""
        if self.axis is None:
            self.axis = int(np.argmin(np.abs(to_matrix(s.q)[2, :])))
        vertical = rotate(s.q, s.acc)[2] - LOCAL_GRAVITY
        self.window.append((s.t, vertical))
        while s.t - self.window[0][0] > self.smooth_s:
            self.window.popleft()
        value = float(np.mean([v for _, v in self.window]))
        self.low, self.high = min(self.low, value), max(self.high, value)
        if value > self.threshold:
            if self.peak is None or value > self.peak[1]:
                direction = to_matrix(s.q)[:, self.axis]
                self.peak = (s.t, value, float(np.arctan2(direction[1], direction[0])))
            return False
        if self.peak is None:
            return False
        t, _, heading = self.peak
        self.peak = None
        if t - self.last_step_t < self.min_step_s:
            return False
        self.steps.append((t, (self.high - self.low) ** 0.25, heading))
        self.last_step_t = t
        self.low, self.high = value, value
        return True

    def path(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        """(times of the steps, positions after every step (N+1, 2), the start first)."""
        if not self.steps:
            return np.zeros(0), np.zeros((1, 2))
        t, term, heading = (np.array(column) for column in zip(*self.steps))
        moves = k * term[:, None] * np.column_stack([np.cos(heading), np.sin(heading)])
        return t, np.vstack([np.zeros(2), np.cumsum(moves, axis=0)])
