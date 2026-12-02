"""Position of a foot-mounted sensor: inertial navigation with ZUPT.

The acceleration is turned from the sensor axes into N by the orientation
s.q, gravity is subtracted, and it is integrated into velocity and position.
With zupt the velocity is set to 0 while the foot is on the ground: the foot
stands still then, so all the velocity is error, and it no longer grows into
the position. How the sensor sits on the shoe does not matter: the sensor
point stands still together with the foot.

With level the tilt of the orientation is pulled to the accelerometer while
the foot is on the ground (it shows only gravity then); the heading is not
changed. The AHRS hardly does it in walking: it trusts the accelerometer only
below 2 °/s, and a standing foot still turns at tens of °/s. Every degree of
tilt error leaves 0.17 m/s² of gravity in the horizontal acceleration.

Level works only while the foot turns slower than level_dps (10 °/s), a
stricter limit than the stance detector's 40 °/s: at the end of the stance
the heel is already rising and the foot accelerates forward, so the
accelerometer shows gravity plus that acceleration. Levelled to it, the
tilt was ~2° off in every swing, and every step went 2-3 cm up (2026-11-11,
ITERATION_2 T5).

With zaru the gyro bias of the AHRS (its RestBias step, `gyro+zaru`) is
updated in every stance, while the foot turns slower than zaru_dps: what the
gyroscope still shows then is taken as bias, with the time constant zaru_tau
(counted only over those moments). Without it the bias is estimated only when
the foot stands still for 0.3 s or longer. It does not help (2026-11-21, five
recordings): at 10 °/s it spoils the heading (−631° instead of −720°), since a
standing foot still turns and that turning is taken as bias; at 3 °/s it
hardly changes anything.

With dedrift the velocity left when the foot lands — all of it error, ZUPT is
about to zero it — is taken to have grown evenly over the swing, so the
position it added, v·T/2 for a swing of T seconds, is taken back. Only the
horizontal part by default (dedrift_z=0): the vertical velocity at landing
comes mostly from the heel strike, not from the whole swing, and taking it
back made the height worse by ~1 cm per step.
"""

import numpy as np

from common.gravity import LOCAL_GRAVITY
from common.quaternion import from_rotation_vector, multiply, normalize, rotate
from common.sample import Sample
from navigation.stance import ShoeDetector, StanceDetector

GRAVITY_N = np.array([0.0, 0.0, LOCAL_GRAVITY])
UP = np.array([0.0, 0.0, 1.0])


class FootNavigator:
    def __init__(self, zupt: float = 1, level: float = 0, zaru: float = 0, dedrift: float = 0, shoe: float = 0,
                 level_tau: float = 0.1, level_dps: float = 10.0, zaru_tau: float = 30.0, zaru_dps: float = 3.0,
                 dedrift_z: float = 0,
                 min_swing_s: float = 0.2, min_step_m: float = 0.15, orientation=None, rest_bias=None,
                 **detector_params) -> None:
        self.zupt = bool(zupt)
        self.level = bool(level)
        self.zaru = bool(zaru)
        self.dedrift = bool(dedrift)
        self.dedrift_z = bool(dedrift_z)  # also the height; 0 — only the horizontal
        self.level_tau = level_tau      # s, time constant of the tilt correction in stance
        self.level_rate = np.radians(level_dps)  # rad/s, level only while the foot turns slower
        self.zaru_tau = zaru_tau        # s of stance below zaru_dps, time constant of the bias update
        self.zaru_rate = np.radians(zaru_dps)
        self.min_swing_s = min_swing_s  # s, a shorter swing is not counted as a step
        self.min_step_m = min_step_m    # m, nor a shorter move: shifting the foot or turning on the spot
        self.orientation = orientation  # the AHRS algorithm whose q level corrects
        self.rest_bias = rest_bias      # the AHRS RestBias step whose bias zaru updates
        if self.level and orientation is None:
            raise ValueError("level needs the orientation algorithm")
        if self.zaru and rest_bias is None:
            raise ValueError("zaru needs the orientation with +zaru (e.g. gyro+zaru)")
        if self.dedrift and not self.zupt:
            raise ValueError("dedrift needs zupt")
        self.stance = (ShoeDetector if shoe else StanceDetector)(**detector_params)
        self.reset()

    def reset(self) -> None:
        """Position back to zero (standing on the start mark)."""
        self.v = np.zeros(3)
        self.p = np.zeros(3)
        self.on_ground = True
        self.swing_start: float | None = None
        self.steps = [np.zeros(3)]  # where the foot was put down, from the start
        self.distance = 0.0         # m, horizontal, step by step

    def __call__(self, s: Sample) -> Sample:
        stance = self.stance(s)
        if s.dt > 0 and not s.restart:
            a = rotate(s.q, s.acc) - GRAVITY_N
            v = self.v + a * s.dt
            self.p = self.p + (self.v + v) / 2 * s.dt
            self.v = v
        else:
            self.v = np.zeros(3)  # nothing is known about the gap
        landing = stance and not self.on_ground
        if landing and self.dedrift and self.swing_start is not None:
            drift = self.v * (s.t - self.swing_start) / 2
            if not self.dedrift_z:
                drift[2] = 0.0
            self.p = self.p - drift
        if stance and self.zupt:
            self.v = np.zeros(3)
        rate = np.linalg.norm(s.gyro)
        if stance and self.level and rate < self.level_rate:
            s.q = self._level(s)
        if stance and self.zaru and rate < self.zaru_rate and s.dt > 0:
            self.rest_bias.bias = self.rest_bias.bias + s.gyro * min(1.0, s.dt / self.zaru_tau)
        if not stance and self.on_ground:
            self.swing_start = s.t
        step = float(np.linalg.norm((self.p - self.steps[-1])[:2]))
        if (landing and self.swing_start is not None and s.t - self.swing_start >= self.min_swing_s
                and step >= self.min_step_m):
            self.distance += step
            self.steps.append(self.p.copy())
        self.on_ground = stance
        s.stance, s.v, s.p = stance, self.v.copy(), self.p.copy()
        return s

    def _level(self, s: Sample) -> np.ndarray:
        """Turn the orientation about a horizontal axis toward the measured 'up'."""
        up = rotate(s.q, s.acc / np.linalg.norm(s.acc))
        axis = np.cross(up, UP)
        angle = np.arctan2(np.linalg.norm(axis), up @ UP)
        if angle < 1e-9:
            return s.q
        step = angle * min(1.0, s.dt / self.level_tau)
        self.orientation.q = normalize(multiply(from_rotation_vector(axis / np.linalg.norm(axis) * step), s.q))
        return self.orientation.q
