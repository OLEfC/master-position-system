"""Least-squares ellipsoid fit for the accelerometer and the magnetometer.

Readings of a constant vector (gravity, the Earth's field) taken in many
orientations lie on an ellipsoid  (p - b)ᵀ W (p - b) = 1.  The fit returns the
bias b and the symmetric matrix M = radius · W^½, so that |M (p - b)| = radius:
the ellipsoid becomes a sphere of the known radius.
"""

import numpy as np


def fit_ellipsoid(points, radius: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, dtype=float)
    x, y, z = p.T
    # a x² + b y² + c z² + 2d xy + 2e xz + 2f yz + 2g x + 2h y + 2i z = 1
    design = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z])
    c, *_ = np.linalg.lstsq(design, np.ones(len(p)), rcond=None)
    a = np.array([[c[0], c[3], c[4]], [c[3], c[1], c[5]], [c[4], c[5], c[2]]])
    bias = -np.linalg.solve(a, c[6:9])
    w = a / (1 + bias @ a @ bias)
    values, vectors = np.linalg.eigh(w)
    if np.any(values <= 0):
        raise ValueError("the points do not define an ellipsoid: add more varied orientations")
    matrix = radius * vectors @ np.diag(np.sqrt(values)) @ vectors.T
    return bias, matrix
