"""Position of a foot-mounted sensor: a callable that sets s.stance, s.v, s.p.

    nav = make_navigator("ins+zupt:gyro_dps=40")
    s = nav(ahrs(correct(s)))
    nav = make_navigator("ekf+zaru")      # iteration 3, navigation/ekf.py
    s = nav(correct(s))                   # keeps its own orientation: no AHRS before it

A spec is  ins[+zupt][+level][+zaru][+dedrift][+shoe][:param=value,...]
        or ekf[+zaru][+shoe][+floor][:param=value,...]
- ins: acceleration turned into N, minus g, integrated twice — no corrections;
- zupt: the velocity is set to 0 while the foot is on the ground;
- level: the tilt of the orientation is pulled to the accelerometer while the
  foot is on the ground (changes the AHRS state, so it needs the AHRS);
- zaru: the gyro bias of the AHRS is updated in every stance (needs the AHRS
  with +zaru, e.g. gyro+zaru);
- dedrift: the velocity left at landing is taken back from the swing;
- shoe: the SHOE stance detector instead of the threshold one;
- params (navigation/ins.py, navigation/stance.py): gyro_dps, acc_tol, min_s
  (threshold detector) or gamma, window_s, acc_sigma, gyro_dps (SHOE);
  min_swing_s and min_step_m (a shorter swing or move is not a step);
  level_tau, level_dps; zaru_tau, zaru_dps;
- ekf: Kalman filter with ZUPT in every stance; zaru — also "the angular rate
  is 0" in stance; floor — "the floor is flat": every stance as high as the
  previous one, unless it is a stair; params in navigation/ekf.py.

The heading of a 6-axis orientation starts at 0 along the sensor X axis, not
along the foot, so for display the trajectory is turned by `align`: the first
steps point up.
"""

import numpy as np

from navigation.ekf import FootEKF
from navigation.ins import FootNavigator
from orientation import parse_params
from orientation.corrections import RestBias

# Gyro only + ZARU at the start: the tilt is levelled in every stance by +level,
# and the AHRS accelerometer corrections in the swing only spoil it (walk1_back:
# end error 0.17 m with gyro, 0.87 m with madgwick6 — one recording so far).
DEFAULT_AHRS = "gyro+zaru"
STEPS = {"ins": ("zupt", "level", "zaru", "dedrift", "shoe"), "ekf": ("zaru", "shoe", "floor")}


def uses_ahrs(spec: str) -> bool:
    """ins works on the orientation of an AHRS; ekf keeps its own."""
    return spec.partition(":")[0].split("+")[0] == "ins"


def make_navigator(spec: str, ahrs=None) -> FootNavigator | FootEKF:
    """ahrs: the orientation pipeline the samples go through (needed for level)."""
    head, _, spec_params = spec.partition(":")
    name, *steps = head.split("+")
    if name not in STEPS:
        raise ValueError(f"unknown navigation {name!r}, available: {', '.join(STEPS)}")
    unknown = [step for step in steps if step not in STEPS[name]]
    if unknown:
        raise ValueError(f"unknown step {unknown[0]!r}, available for {name}: {', '.join(STEPS[name])}")
    params = parse_params(spec_params.split(",") if spec_params else [])
    flags = {step: step in steps for step in STEPS[name]}
    if name == "ekf":
        return FootEKF(**{**flags, **params})  # a param overrides a step: ekf+zaru+floor:floor=0
    rest_bias = next((step for step in getattr(ahrs, "steps", []) if isinstance(step, RestBias)), None)
    return FootNavigator(**flags, orientation=getattr(ahrs, "ahrs", ahrs), rest_bias=rest_bias, **params)


ALIGN_STEPS = 3  # the direction of the first steps: one step can go 15-20° aside


def align(points: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Horizontal positions (N, 2) turned so that the first steps (foot placements,
    steps[0] is the start) point along +Y (up)."""
    forward = steps[min(ALIGN_STEPS, len(steps) - 1)] - steps[0]
    if np.linalg.norm(forward[:2]) < 0.1:
        return points[:, :2]
    angle = np.pi / 2 - np.arctan2(forward[1], forward[0])
    c, s = np.cos(angle), np.sin(angle)
    return points[:, :2] @ np.array([[c, s], [-s, c]])
