"""Relation between the sensor clock and the PC clock.

For every BLE packet we know the sensor time of its last frame and the PC time
when it arrived:

    PC time = offset + k * sensor time + delivery delay

The delivery delay is never negative, so the smallest (PC - sensor) values in
short windows lie on a straight line. Its slope is k - 1 (the WT9011DCL clock
runs ~0.7 % slow), and how far a packet lies above the line is its extra
delivery delay. Only differences between packets can be measured this way, not
the absolute delay.
"""

from collections import deque

import numpy as np


class SensorClock:
    def __init__(self, k: float = 1.0, window_s: float = 2.0, history_s: float = 60.0) -> None:
        self.k = k
        self.window_s = window_s
        self.history_s = history_s
        self.delays_ms: deque[float] = deque(maxlen=500)
        self.reset()

    def reset(self) -> None:
        """Start again after a reconnect: the offset changes, the rate k is kept."""
        self.minima: deque[tuple[float, float]] = deque()   # (sensor s, PC - sensor) per window
        self.window: tuple[int, float, float] | None = None  # (index, sensor s, PC - sensor)
        self.line: tuple[float, float] | None = None         # (slope, intercept)

    def add(self, sensor_s: float, pc_s: float) -> None:
        """Add the last frame of one BLE packet."""
        diff = pc_s - sensor_s
        index = int(sensor_s // self.window_s)
        if self.window is None or index != self.window[0]:
            if self.window is not None:
                self.minima.append(self.window[1:])
                while self.minima[-1][0] - self.minima[0][0] > self.history_s:
                    self.minima.popleft()
                self._fit()
            self.window = (index, sensor_s, diff)
        elif diff < self.window[2]:
            self.window = (index, sensor_s, diff)

        if self.line is not None:
            slope, intercept = self.line
            self.delays_ms.append((diff - intercept - slope * sensor_s) * 1000)

    def _fit(self) -> None:
        if len(self.minima) < 5:
            return
        sensor_s, diff = np.array(self.minima).T
        slope, intercept = np.polyfit(sensor_s, diff, 1)
        self.line = (slope, intercept)
        self.k = 1 + slope
