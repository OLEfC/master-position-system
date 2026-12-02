"""Calibration of the sensor.

Calibrator applies a profile to every Sample in the pipeline; the procedures
that create the profile are run with `python -m calibration`.
"""

import numpy as np

from common.sample import Sample

FIELDS = {"accel": "acc", "gyro": "gyro", "mag": "mag"}  # profile section -> Sample field


class Calibrator:
    """corrected = matrix @ (raw - bias) for the chosen quantities."""

    def __init__(self, profile: dict, use=("accel", "gyro", "mag")) -> None:
        self.parts = [
            (FIELDS[name], np.array(profile[name]["bias"]), np.array(profile[name]["matrix"]))
            for name in use
        ]

    def __call__(self, s: Sample) -> Sample:
        for field, bias, matrix in self.parts:
            value = getattr(s, field)
            if value is not None:
                setattr(s, field, matrix @ (value - bias))
        return s
