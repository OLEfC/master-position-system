"""Local gravity: what an accelerometer at rest should read."""

import math


def local_gravity(latitude_deg: float, height_m: float) -> float:
    """International gravity formula (1980) with the free-air correction, m/s²."""
    phi = math.radians(latitude_deg)
    g0 = 9.780327 * (1 + 0.0053024 * math.sin(phi) ** 2 - 0.0000058 * math.sin(2 * phi) ** 2)
    return g0 - 3.086e-6 * height_m


# Lviv: 49.84° N, ~290 m above sea level -> 9.8097 m/s².
LOCAL_GRAVITY = local_gravity(49.84, 290)
