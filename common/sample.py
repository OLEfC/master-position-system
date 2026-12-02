"""Sample: one IMU measurement passed between the blocks of the pipeline."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Sample:
    sensor_id: str
    t: float                        # s, real time since the start of the session
    dt: float                       # s, real time since the previous sample; 0 when restart
    restart: bool                   # first sample after connecting or after a long gap
    acc: np.ndarray                 # m/s², sensor axes
    gyro: np.ndarray                # rad/s, sensor axes
    mag: np.ndarray | None = None   # µT, sensor axes; only when a new value arrived
    q: np.ndarray | None = None     # (w, x, y, z), sensor -> navigation frame; set by orientation
    stance: bool | None = None      # the foot is on the ground; set by navigation
    v: np.ndarray | None = None     # m/s, navigation frame; set by navigation
    p: np.ndarray | None = None     # m, navigation frame, from the start; set by navigation
