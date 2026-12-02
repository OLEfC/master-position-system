"""Orientation from the accelerometer (roll, pitch) and the magnetometer (yaw).

At rest the accelerometer measures the reaction to gravity, which points up.
The magnetic field points to magnetic north (and down); its horizontal part
gives the yaw. Without the magnetometer yaw = 0.
"""

import numpy as np

from common.quaternion import from_euler, from_rotation_vector, multiply, normalize, rotate

UP = np.array([0.0, 0.0, 1.0])


def tilt(acc: np.ndarray) -> tuple[float, float]:
    """(roll, pitch) in radians. 'up' in the sensor frame is
    (-sin pitch, sin roll · cos pitch, cos roll · cos pitch)."""
    up = acc / np.linalg.norm(acc)
    roll = np.arctan2(up[1], up[2])
    pitch = np.arctan2(-up[0], np.hypot(up[1], up[2]))
    return float(roll), float(pitch)


def magnetic_yaw(mag: np.ndarray, roll: float, pitch: float) -> float:
    """Yaw in ENU (counterclockwise from east) from a tilt-compensated field."""
    level = from_euler(roll, pitch, 0.0)  # sensor -> level frame, turned only by yaw from N
    m = rotate(level, mag)
    # After turning by yaw the horizontal field must point north (+Y in ENU).
    return float(np.pi / 2 - np.arctan2(m[1], m[0]))


def initial_orientation(acc: np.ndarray, mag: np.ndarray | None = None) -> np.ndarray:
    roll, pitch = tilt(acc)
    yaw = 0.0 if mag is None else magnetic_yaw(mag, roll, pitch)
    return from_euler(roll, pitch, yaw)


def heading_error(q: np.ndarray, mag: np.ndarray) -> float:
    """How far (rad, counterclockwise) the orientation must turn about the vertical
    for the horizontal magnetic field to point north (+Y in ENU)."""
    field = rotate(q, mag)
    return float(np.arctan2(field[0], field[1]))


def turn_about_vertical(q: np.ndarray, angle: float) -> np.ndarray:
    """Change only the heading: roll and pitch stay the same."""
    return normalize(multiply(from_rotation_vector(UP * angle), q))
