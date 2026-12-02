"""Quaternions (w, x, y, z), Hamilton convention.

q_ns turns a vector from the sensor frame S into the navigation frame N (ENU):
    v_n = q ⊗ v_s ⊗ q*
Euler angles (only for display) follow the sensor protocol: ZYX,
R = Rz(yaw) · Ry(pitch) · Rx(roll).
"""

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def from_rotation_vector(v: np.ndarray) -> np.ndarray:
    """Rotation by the angle |v| (rad) about the axis v / |v|."""
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.array([1.0, *(v / 2)])
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * v / angle)])


def from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    qx = np.array([np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0])
    qy = np.array([np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0])
    qz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    return multiply(qz, multiply(qy, qx))


def to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix R with v_n = R @ v_s."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """v_n = q ⊗ v ⊗ q*."""
    return to_matrix(q) @ v


def to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """(roll, pitch, yaw) in radians."""
    r = to_matrix(q)
    roll = np.arctan2(r[2, 1], r[2, 2])
    pitch = -np.arcsin(np.clip(r[2, 0], -1.0, 1.0))
    yaw = np.arctan2(r[1, 0], r[0, 0])
    return float(roll), float(pitch), float(yaw)


def heading_deg(q: np.ndarray) -> float:
    """Compass heading of the sensor's +Y axis (the end opposite the charging
    port): clockwise from magnetic north, 0…360°."""
    y_axis = to_matrix(q)[:, 1]
    return float(np.degrees(np.arctan2(y_axis[0], y_axis[1])) % 360)
