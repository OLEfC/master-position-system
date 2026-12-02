"""Position of a foot-mounted sensor with a Kalman filter (iteration 3).

    nav = make_navigator("ekf+zaru")
    s = nav(correct(s))          # no AHRS before it: the filter keeps its own orientation

The same integration as in navigation/ins.py — orientation from the gyroscope,
acceleration turned into N minus gravity, velocity, position — but the filter
also keeps how uncertain it is: the covariance P of 15 errors

    position (3), velocity (3), orientation (3, about the N axes),
    gyro bias (3), accelerometer bias (3),

and how they are linked: a tilt error in the swing makes a velocity error,
and that a position error. It is an error-state ("indirect") Kalman filter, as
in foot navigation since Foxlin 2005 (OpenShoe, Nilsson et al. 2012).

While the foot stands (the stance detector of navigation/stance.py), the
filter is told "the velocity is 0" (ZUPT) at every sample. The velocity it has
then is error; through P it corrects not only the velocity but also the
position, the tilt and the biases — what zupt, dedrift, level and zaru do as
separate rules in navigation/ins.py, here with weights from the noise model.
With zaru it is also told "the angular rate is 0" while the foot turns slower
than zaru_dps, which makes the gyro bias about the vertical observable (ZUPT
alone does not see the heading).

With floor, once the foot has stood floor_min_s, the filter is also told "the
foot is at the height of the floor" in every sample of the stance. The floor
is the height of the stances so far; a landing floor_m higher or lower (a
stair is ~17 cm) starts a new one. Without it the height creeps up ~2 cm a
step (2026-11-28: +3…+4 m in 200 m): at landing the velocity of the heel
impact is taken for an error and spread over the whole swing. A ramp is not a
floor: it is followed only in jumps of floor_m.

The heading stays unobservable: P grows for it, and so it can be corrected
from outside — by the other foot or the torso (navigation/fusion.py), with
`update`. How fast it grows decides how much those corrections can do: with
the sensor noise alone the filter kept its heading "known to 0.2°" for an hour
outdoors while it drifted 4-6°/min, and a torso heading of ±5° moved it by
0.2 % per step. heading_walk_dps adds the drift of walking itself (the swing
only): a random walk of the heading, °/√s.

Noise parameters are per sample (as in OpenShoe), much larger than the
sensor's own noise (0.03 °/s, 0.5 mg): in walking the errors come from
impacts, vibration and the model, not from the sensor noise.
"""

import numpy as np

from common.gravity import LOCAL_GRAVITY
from common.quaternion import from_rotation_vector, multiply, normalize, to_matrix
from common.sample import Sample
from navigation.stance import ShoeDetector, StanceDetector
from orientation.initial import initial_orientation

GRAVITY_N = np.array([0.0, 0.0, LOCAL_GRAVITY])
POS, VEL, ATT, BG, BA = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15)
N = 15


def skew(v: np.ndarray) -> np.ndarray:
    """skew(v) @ x = v × x."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class FootEKF:
    def __init__(self, zaru: float = 0, shoe: float = 0, floor: float = 0, acc_sigma: float = 0.5,
                 gyro_sigma_dps: float = 0.5, zupt_sigma: float = 0.01, zaru_sigma_dps: float = 0.1,
                 zaru_dps: float = 1.0, floor_m: float = 0.1, floor_sigma: float = 0.02, floor_min_s: float = 0.1,
                 gyro_bias_walk_dps: float = 0.0001, acc_bias_walk: float = 0.001, heading_walk_dps: float = 0.0,
                 min_swing_s: float = 0.2, min_step_m: float = 0.15, **detector_params) -> None:
        self.zaru = bool(zaru)
        self.floor = bool(floor)
        self.floor_m = floor_m                                  # m, a larger rise is a stair
        self.floor_var = floor_sigma ** 2                       # m²: floor, carpet, how the shoe stands
        self.floor_min_s = floor_min_s                          # s, shorter stances (flicker at landing) do not count
        self.acc_sigma = acc_sigma                              # m/s² per sample
        self.gyro_sigma = np.radians(gyro_sigma_dps)            # rad/s per sample
        self.zupt_var = zupt_sigma ** 2                         # (m/s)²
        self.zaru_var = np.radians(zaru_sigma_dps) ** 2         # (rad/s)²
        self.zaru_rate = np.radians(zaru_dps)
        self.gyro_bias_walk = np.radians(gyro_bias_walk_dps)    # rad/s per √s
        self.acc_bias_walk = acc_bias_walk                      # m/s² per √s
        self.heading_walk = np.radians(heading_walk_dps)        # rad per √s, only while the foot swings
        self.min_swing_s = min_swing_s
        self.min_step_m = min_step_m
        self.stance = (ShoeDetector if shoe else StanceDetector)(**detector_params)
        self.q: np.ndarray | None = None
        self.bg = np.zeros(3)   # rad/s
        self.ba = np.zeros(3)   # m/s²
        self.last_gyro = np.zeros(3)
        self.p = np.zeros(3)
        self.reset()

    def reset(self) -> None:
        """Position back to zero (standing on the start mark)."""
        self.v = np.zeros(3)
        self.p = np.zeros(3)
        self.on_ground = True
        self.swing_start: float | None = None
        self.stance_start: float | None = None
        self.floor_z = 0.0      # m, the height of the last stance
        self.steps = [np.zeros(3)]
        self.distance = 0.0

    def _start(self, s: Sample) -> None:
        """Orientation from the accelerometer, heading 0; the position stays."""
        self.q = initial_orientation(s.acc - self.ba)
        self.v = np.zeros(3)
        self.P = np.diag(np.concatenate([
            np.full(3, 1e-8),                          # position: the start defines it
            np.full(3, 0.01 ** 2),                     # velocity
            [np.radians(1.0) ** 2] * 2 + [1e-8],       # tilt; heading 0 defines the frame
            np.full(3, np.radians(0.1) ** 2),          # gyro bias left after calibration
            np.full(3, 0.02 ** 2),                     # accelerometer bias
        ]))

    def _predict(self, s: Sample) -> None:
        dt = s.dt
        omega = (self.last_gyro + s.gyro) / 2 - self.bg
        self.q = normalize(multiply(self.q, from_rotation_vector(omega * dt)))
        rotation = to_matrix(self.q)
        force = rotation @ (s.acc - self.ba)  # specific force in N
        v = self.v + (force - GRAVITY_N) * dt
        self.p = self.p + (self.v + v) / 2 * dt
        self.v = v

        f = np.eye(N)
        f[POS, VEL] = np.eye(3) * dt
        f[VEL, ATT] = -skew(force) * dt
        f[VEL, BA] = -rotation * dt
        f[ATT, BG] = -rotation * dt
        q = np.zeros(N)
        q[VEL] = (self.acc_sigma * dt) ** 2
        q[ATT] = (self.gyro_sigma * dt) ** 2
        q[BG] = self.gyro_bias_walk ** 2 * dt
        q[BA] = self.acc_bias_walk ** 2 * dt
        if not self.on_ground:  # the heading error grows in the swing, not at rest (2026-11-29 outdoors)
            q[ATT.start + 2] += self.heading_walk ** 2 * dt
        self.P = f @ self.P @ f.T + np.diag(q)

    def update(self, h: np.ndarray, innovation: np.ndarray, r: np.ndarray) -> None:
        """Kalman update with the measurement  innovation = h @ error + noise(r)."""
        ph = self.P @ h.T
        gain = ph @ np.linalg.inv(h @ ph + r)
        self.correct(gain @ innovation)
        a = np.eye(N) - gain @ h
        self.P = a @ self.P @ a.T + gain @ r @ gain.T  # Joseph form: stays symmetric and positive

    def correct(self, dx: np.ndarray) -> None:
        """Put the estimated errors into the state."""
        self.p = self.p + dx[POS]
        self.v = self.v + dx[VEL]
        self.q = normalize(multiply(from_rotation_vector(dx[ATT]), self.q))
        self.bg = self.bg + dx[BG]
        self.ba = self.ba + dx[BA]

    def heading_axis(self) -> int:
        """The sensor axis that is most horizontal: its direction is the heading of the foot."""
        return int(np.argmin(np.abs(to_matrix(self.q)[2, :])))

    def __call__(self, s: Sample) -> Sample:
        if self.q is None or s.restart:
            self._start(s)
        elif s.dt > 0:
            self._predict(s)
        self.last_gyro = s.gyro
        stance = self.stance(s)
        landing = stance and not self.on_ground
        if landing or self.stance_start is None:
            self.stance_start = s.t
            if abs(self.p[2] - self.floor_z) >= self.floor_m:
                self.floor_z = self.p[2]  # landed a stair higher or lower: a new level
        if stance:
            h = np.zeros((3, N))
            h[:, VEL] = np.eye(3)
            self.update(h, -self.v, np.eye(3) * self.zupt_var)
            if self.zaru and np.linalg.norm(s.gyro - self.bg) < self.zaru_rate:
                h = np.zeros((3, N))
                h[:, BG] = np.eye(3)
                self.update(h, s.gyro - self.bg, np.eye(3) * self.zaru_var)
            if (self.floor and s.t - self.stance_start >= self.floor_min_s
                    and abs(self.p[2] - self.floor_z) < self.floor_m):
                h = np.zeros((1, N))
                h[0, POS.start + 2] = 1.0
                self.update(h, np.array([self.floor_z - self.p[2]]), np.array([[self.floor_var]]))

        if not stance and self.on_ground:
            self.swing_start = s.t
        step = float(np.linalg.norm((self.p - self.steps[-1])[:2]))
        if (landing and self.swing_start is not None and s.t - self.swing_start >= self.min_swing_s
                and step >= self.min_step_m):
            self.distance += step
            self.steps.append(self.p.copy())
        self.on_ground = stance
        s.q, s.stance, s.v, s.p = self.q, stance, self.v.copy(), self.p.copy()
        return s
