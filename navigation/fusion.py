#!/usr/bin/env python3
"""Both feet and the torso together: one position of the person (iteration 3).

    python -m navigation.fusion recordings/multi/20261110_230447
    python -m navigation.fusion recordings/t3/<session> --variants ekf ekf+range ekf+range+straight+parallel
    python -m navigation.fusion recordings/t3          # all sessions with route.json: a Markdown table
    python -m navigation.fusion <session> --drift 0.2 [--same]   # test with an artificial gyro drift

A session of `sensor.multi` has a file per sensor; the profile (and so the
role: right_foot, left_foot, torso) is found by the address in the file name.
The samples of all three are put on one time line by the computer clock
(host_ns) and fed in that order.

A variant is  foot[+range][+straight][+parallel][+torso][:param=value,...]
- foot: how each foot is navigated — ekf (navigation/ekf.py, ekf+zaru+floor) or ins
  (the best rules of iteration 2, ins+zupt+level+shoe+dedrift);
- range: the feet cannot be farther apart than max_m (0.8 m, horizontally).
  Checked when either foot lands; if they are, with ekf both filters get the
  measurement "the distance is max_m" — the more uncertain foot moves more;
  with ins both positions are pulled together by half the excess each. It
  sees only errors that differ between the feet, and it corrects positions
  rather than headings;
- straight (ekf): the torso tells when the person walks straight — over the
  last stride of a foot the torso (its gyroscope) turned less than turn_deg.
  Then the heading of the foot must have changed by as much as the torso
  turned (≈ 0): any other change is the drift of the foot gyroscope. The
  landing foot gets that heading, with the accuracy hold_deg. It holds the
  heading of each foot on straight stretches — also when both feet drift the
  same way, which range cannot see;
- parallel (ekf): walking straight, both feet point the same way: the
  difference of their headings (offset learnt on the first straight steps)
  must stay; a measurement to both filters, accuracy parallel_deg. It corrects
  the headings when the feet drift apart, not only the positions;
- torso (ekf): while the person walks straight (the torso turned less than
  straight_deg in the last second), a landing foot gets the heading of the
  torso (AHRS with the magnetometer, TORSO_AHRS) plus the offset between that
  foot and the torso (the circular median over the first torso_learn straight
  landings), accuracy heading_deg — only while the torso records (FRESH_S).
  An absolute heading: helps only where the field is clean;
- mag (ekf): the compass of each foot itself — when a step has settled (the
  foot flat), the heading from its magnetometer (tilt from its accelerometer),
  plus the offset to the filter learnt on the first mag_learn steps, accuracy
  mag_deg; skipped where the field differs from the one there (field_tol,
  inclination_deg). Needs the magnetometer of the feet (calibrated). The left
  foot is then also turned into the frame of the right one by the compasses:
  first by the first steps, as without mag; once both compasses have learnt
  (~30 steps), by the difference of their offsets, and only then are the feet
  fused (range, ...). mag_align=0 — by the steps only, learning after them.

With a torso recording, step-and-heading navigation from the torso alone is
computed too (navigation/pdr.py): steps from its accelerometer, heading from
its magnetometer, the step length factor K learnt from the feet on the first
pdr_learn steps after they are aligned — a separate method to compare.

Each foot starts in its own frame: the heading of a 6-axis orientation starts
at 0 along a sensor axis, and the sensors sit differently. The frame of the
right foot is the common one; the left foot is turned so that its first
ALIGN_STEPS steps go the same way, and put apart_m to the left of the right
foot at the start. Before that the feet are not fused.

The position of the person is the middle between the feet.

--drift DPS is a test of the fusion, not a correction: an artificial gyro bias
about the vertical is added to the feet, growing from 0 at the first motion to
DPS at the end — the right foot +, the left − (the feet turn away from each
other), or with --same both + (the whole path turns). The start ZARU cannot
remove it.
"""

import argparse
import copy
import csv
import sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calibration import Calibrator
from common.profile import profile_for_recording
from common.quaternion import to_matrix
from navigation import ALIGN_STEPS, DEFAULT_AHRS, make_navigator, uses_ahrs
from navigation.ekf import ATT, N, POS
from navigation.errors import fit_rotation, load_route, route_errors, total_turn, turn
from navigation.pdr import TorsoPDR
from navigation.table import mean_max, scenario
from orientation import make_pipeline, parse_params
from orientation.initial import initial_orientation
from sensor.source import read_recording

# +floor: the height stays on the floor (2026-11-28: without it +3…+4 m in 200 m; in plan the same)
FOOT_SPECS = {"ekf": "ekf+zaru+floor", "ins": "ins+zupt+level+shoe+dedrift"}
TORSO_AHRS = "madgwick9+zaru:adaptive=1"  # torso heading with the magnetometer: -2° in 2.5 min (ITERATION_2, T1)
TORSO_GYRO = "gyro+zaru"                  # torso turning over a stride: the gyroscope alone, no magnetic disturbances
VARIANTS = ["ins", "ins+range", "ekf", "ekf+range", "ekf+range+straight", "ekf+range+parallel",
            "ekf+range+straight+parallel", "ekf+range+torso"]
ROLES = ("right_foot", "left_foot", "torso")
HEADING = ATT.start + 2  # the error state of a turn about the vertical
SETTLE_S = 0.1           # s: the heading of a step is taken when the foot has stood this long (flat, not rocking)
FRESH_S = 0.5            # s: the heading of the torso is used only if it is this recent
MAG_WAIT_STEPS = 60      # +mag: the fusion of the feet waits this many steps for both compasses (turned by the steps then)
# magnetic north is this many degrees east of true north: Lviv (49.84° N, 24.03° E), 2026-11-29, IGRF-14 (BGS web
# service; thesis 2.5). It grows ~5.5′ a year: the 6.6° used before 2026-11-30 was the value of ~2020.
DECLINATION_DEG = 7.2


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def circular_median(angles: np.ndarray) -> float:
    """The angle around which the others lie half on each side: the median of the deviations
    from the circular mean, added back (rad)."""
    mean = float(np.angle(np.mean(np.exp(1j * angles))))
    return wrap(mean + float(np.median([wrap(a - mean) for a in angles])))


def turn2(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def axis_heading(q: np.ndarray, axis: int) -> float:
    direction = to_matrix(q)[:, axis]
    return float(np.arctan2(direction[1], direction[0]))


def add_drift(samples: list, rate_dps: float) -> None:
    """Artificial gyro bias about the vertical, from 0 at the first motion to rate_dps at the end."""
    up = np.mean([s.acc for s in samples[:100]], axis=0)
    up /= np.linalg.norm(up)
    moving = next(s.t for s in samples if np.linalg.norm(s.gyro) > 1.0)
    end = samples[-1].t
    for s in samples:
        s.gyro = s.gyro + up * np.radians(rate_dps) * np.clip((s.t - moving) / (end - moving), 0.0, 1.0)


def load_session(folder: Path, drift_dps: float = 0.0, same: bool = False) -> dict:
    """role -> (path, profile, samples with t on the computer clock)."""
    session = {}
    for path in sorted(folder.glob("*.csv")):
        if path.stem.endswith(("_mag", "_temp", "_battery")):
            continue
        try:
            profile = profile_for_recording(path)
        except SystemExit:
            continue
        if profile["name"] not in ROLES:
            continue
        correct = Calibrator(profile, use=("accel", "gyro", "mag"))
        samples = [correct(s) for s in read_recording(path, profile["name"], profile["clock"]["k"])]
        with open(path) as file:
            start = int(next(csv.DictReader(file))["host_ns"]) / 1e9
        t0 = samples[0].t
        for s in samples:
            s.t = s.t - t0 + start
        if drift_dps and profile["name"] != "torso":
            add_drift(samples, drift_dps if profile["name"] == "right_foot" or same else -drift_dps)
        session[profile["name"]] = (path, profile, samples)
    missing = [role for role in ROLES[:2] if role not in session]
    if missing:
        raise ValueError(f"{folder}: немає записів {', '.join(missing)}")  # not SystemExit: it would hang a Pool
    return session


class Foot:
    def __init__(self, spec: str, profile: dict, keep: bool = True) -> None:
        """keep: remember every sample (for the summary of a recording); live — only the last."""
        self.ahrs = make_pipeline(DEFAULT_AHRS, profile) if uses_ahrs(spec) else None
        self.nav = make_navigator(spec, self.ahrs)
        self.ekf = not uses_ahrs(spec)
        self.angle = 0.0            # own frame -> common: turn by angle, then add offset
        self.offset = np.zeros(2)
        self.axis: int | None = None
        self.heading_offset: float | None = None   # foot - torso (torso step)
        self.offsets: list[float] = []
        self.mark: tuple[float, float] | None = None     # (t, heading) of the last step, the foot settled
        self.stance_since: float | None = None
        self.step_pending = False
        self.settled = False                             # this sample: a step has just settled
        self.keep = keep
        self.last_q: np.ndarray | None = None
        self.last_t = 0.0
        self.t, self.p, self.q, self.stance = [], [], [], []
        self.field: tuple[float, np.ndarray, np.ndarray] | None = None  # (t, mag µT, acc) of the last field sample
        self.mag_learning: list[tuple[float, float, float]] = []      # (heading offset, |B|, inclination)
        self.mag_offset: float | None = None                          # heading of the filter - magnetic heading
        self.mag_reference: tuple[float, float] | None = None         # |B| µT, inclination rad at the start

    def __call__(self, s) -> bool:
        """One sample; True when the foot has just landed."""
        if getattr(s, "mag", None) is not None:
            self.field = (s.t, np.asarray(s.mag, float).copy(), np.asarray(s.acc, float).copy())
        was_on_ground = self.nav.on_ground
        steps = len(self.nav.steps)
        s = self.nav(self.ahrs(s) if self.ahrs else s)
        if self.axis is None:
            self.axis = int(np.argmin(np.abs(to_matrix(s.q)[2, :])))
        self.last_q, self.last_t = s.q, s.t
        # A step settles when the foot has stood SETTLE_S after a counted step (not after the short
        # stances right after the heel strike, when the foot still rocks).
        if len(self.nav.steps) > steps:
            self.step_pending = True
        if s.stance and self.stance_since is None:
            self.stance_since = s.t
        elif not s.stance:
            self.stance_since = None
        self.settled = bool(self.step_pending and s.stance and s.t - self.stance_since >= SETTLE_S)
        if self.settled:
            self.step_pending = False
        if self.keep:
            self.t.append(s.t)
            self.p.append(s.p)
            self.q.append(s.q)
            self.stance.append(s.stance)
        return bool(s.stance and not was_on_ground)

    def common(self, p: np.ndarray) -> np.ndarray:
        return turn2(self.angle) @ p[:2] + self.offset

    def heading(self) -> float:
        """Heading of the foot in the common frame (rad)."""
        return axis_heading(self.last_q, self.axis) + self.angle


class Fusion:
    def __init__(self, variant: str, profiles: dict, keep: bool = True) -> None:
        head, _, spec_params = variant.partition(":")
        foot, *steps = head.split("+")
        if foot not in FOOT_SPECS:
            raise ValueError(f"unknown foot navigation {foot!r}, available: {', '.join(FOOT_SPECS)}")
        unknown = [step for step in steps if step not in ("range", "straight", "parallel", "torso", "mag")]
        if unknown:
            raise ValueError(f"unknown fusion step {unknown[0]!r}: range, straight, parallel, torso, mag")
        params = parse_params(spec_params.split(",") if spec_params else [])
        self.range = "range" in steps
        self.hold = "straight" in steps
        self.parallel = "parallel" in steps
        self.torso = "torso" in steps
        self.foot_compass = "mag" in steps
        if self.foot_compass and foot != "ekf":
            raise ValueError("mag needs ekf")
        self.mag_var = np.radians(params.pop("mag_deg", 7.0)) ** 2
        self.mag_learn = int(params.pop("mag_learn", 30))
        self.field_tol = params.pop("field_tol", 0.1)                 # |B| may differ by this share of the start
        self.inclination_tol = np.radians(params.pop("inclination_deg", 6.0))
        self.mag_align = bool(params.pop("mag_align", 1))             # mag: the left foot turned by the compasses
        needs_torso = [step for step in ("straight", "parallel", "torso") if step in steps]
        if needs_torso and foot != "ekf":
            raise ValueError(f"{needs_torso[0]} needs ekf")
        if needs_torso and "torso" not in profiles:
            raise ValueError(f"{needs_torso[0]} needs the torso sensor")
        self.max_m = params.pop("max_m", 0.8)
        self.apart_m = params.pop("apart_m", 0.2)
        self.range_var = params.pop("range_sigma", 0.05) ** 2
        self.heading_var = np.radians(params.pop("heading_deg", 5.0)) ** 2
        self.straight = np.radians(params.pop("straight_deg", 10.0))
        self.hold_var = np.radians(params.pop("hold_deg", 2.0)) ** 2
        self.parallel_var = np.radians(params.pop("parallel_deg", 3.0)) ** 2
        self.turn_limit = np.radians(params.pop("turn_deg", 4.0))
        self.gate = params.pop("gate", 3.0)  # innovations larger than gate·sigma are dropped (pivot steps)
        self.learn = int(params.pop("learn", 6))
        # foot - torso offset: from this many straight landings of the foot (~1 min), not from the first
        # few (2026-11-29: 6 landings at the start gave an offset 30-40° off for the next 20 min)
        self.torso_learn = int(params.pop("torso_learn", 60))
        self.pdr_learn = int(params.pop("pdr_learn", 20))
        # the other params go to the navigation of the feet, e.g. gyro_bias_walk_dps for ekf
        foot_spec = FOOT_SPECS[foot] + (":" + ",".join(f"{k}={v}" for k, v in params.items()) if params else "")
        self.feet = {role: Foot(foot_spec, profiles[role], keep) for role in ROLES[:2]}

        has_torso = "torso" in profiles
        self.compass = make_pipeline(TORSO_AHRS, profiles["torso"]) if has_torso else None
        self.gyro = make_pipeline(TORSO_GYRO, profiles["torso"]) if has_torso else None
        self.pdr = TorsoPDR() if has_torso else None
        self.compass_axis: int | None = None
        self.gyro_axis: int | None = None
        self.torso_yaw: deque[tuple[float, float]] = deque()   # compass heading over the last second
        self.torso_turn: deque[tuple[float, float]] = deque()  # gyro heading over the last 4 s
        self.pdr_from: tuple[int, float] | None = None         # (steps of the torso, distance of the feet) when aligned
        self.pdr_k: float | None = None

        self.aligned = False
        self.forward: np.ndarray | None = None  # direction of the first steps of the right foot (for display)
        self.step_angle: float | None = None    # the turn of the left foot by the first steps (rad), for the report
        self.parallel_offsets: list[float] = []
        self.parallel_offset: float | None = None
        self.range_updates = self.heading_updates = self.hold_updates = self.parallel_updates = 0
        self.mag_updates = self.mag_disturbed = 0
        self.rejected = 0

    def __call__(self, role: str, s) -> bool:
        """One sample of any sensor; True when a foot has just landed."""
        if role == "torso":
            if self.compass is not None:
                self._torso(s)
            return False
        foot = self.feet[role]
        landed = foot(s)
        if landed:
            if not self.aligned:
                self._align()
            else:
                if self.range:
                    self._range()
                if self.torso:
                    self._heading(foot)
        if foot.settled:
            if self.aligned and self.hold:
                self._hold(foot)
            if self.aligned and self.parallel:
                self._parallel(foot)
            if self.foot_compass and (self.aligned or self.mag_align):  # mag_align: learning before the feet are aligned
                self._compass(foot)
            foot.mark = (foot.last_t, foot.heading())
        return landed

    def middle(self) -> np.ndarray | None:
        """Position of the person now: the middle between the feet (None before the feet are aligned)."""
        if not self.aligned:
            return None
        right, left = self.feet["right_foot"], self.feet["left_foot"]
        return (right.common(right.nav.p) + left.common(left.nav.p)) / 2

    def _align(self) -> None:
        right, left = self.feet["right_foot"], self.feet["left_foot"]
        steps = min(len(right.nav.steps), len(left.nav.steps))
        if steps <= ALIGN_STEPS:
            return
        if self.forward is None:  # by the first steps: the path of the person exists from here on
            forward_r = right.nav.steps[ALIGN_STEPS][:2] - right.nav.steps[0][:2]
            forward_l = left.nav.steps[ALIGN_STEPS][:2] - left.nav.steps[0][:2]
            self.step_angle = np.arctan2(forward_r[1], forward_r[0]) - np.arctan2(forward_l[1], forward_l[0])
            self._turn_left(self.step_angle, forward_r / np.linalg.norm(forward_r))
        if self.foot_compass and self.mag_align:
            if right.mag_offset is None or left.mag_offset is None:
                if steps <= MAG_WAIT_STEPS:
                    return  # the compasses are still learning (~30 steps): no fusion of the feet yet
            else:
                # Both compasses see the same north, so their offsets differ by what the first steps
                # turned the left foot wrong — they can go 15-20° aside (2026-11-29: offsets 18° apart,
                # the compasses held the feet turned so for 82 min). A field disturbed the same way at
                # both feet does not change the difference.
                self._turn_left(left.angle + wrap(right.mag_offset - left.mag_offset), self.forward)
        self.aligned = True
        if self.pdr is not None:
            self.pdr_from = (len(self.pdr.steps), self._feet_distance())

    def north(self, declination_deg: float = DECLINATION_DEG) -> float | None:
        """The turn (rad, counterclockwise) of the common frame that makes x east and y true north, or None
        before the compasses of the feet have learnt (+mag, ~30 steps). The frame is the right foot's: its
        heading is the magnetic one (ENU) plus its compass offset. 2026-11-29: 0.1° from the turn that fits
        the whole GPS track best."""
        offset = self.feet["right_foot"].mag_offset
        return None if offset is None else -(offset + np.radians(declination_deg))

    def _turn_left(self, angle: float, forward: np.ndarray) -> None:
        """Put the left foot into the frame of the right one: turned by angle, its first step apart_m to
        the left of the first step of the right foot (forward: the direction they went)."""
        left = self.feet["left_foot"]
        change = angle - left.angle
        left.angle = angle
        left.offset = self.apart_m * np.array([-forward[1], forward[0]]) - turn2(angle) @ left.nav.steps[0][:2]
        # what the left compass has learnt is in the frame it had: now in the new one
        if left.mag_offset is not None:
            left.mag_offset = wrap(left.mag_offset + change)
        left.mag_learning = [(wrap(o + change), b, i) for o, b, i in left.mag_learning]
        self.forward = forward

    def _feet_distance(self) -> float:
        return float(np.mean([foot.nav.distance for foot in self.feet.values()]))

    def _joint_update(self, h: dict, innovation: float, var: float) -> None:
        """One scalar measurement of both feet: innovation = Σ h[foot] @ error[foot] + noise(var).
        The filters stay separate: the correlation the update creates between them is dropped."""
        s = sum((h[f] @ f.nav.P @ h[f].T).item() for f in h) + var
        for foot, row in h.items():
            gain = foot.nav.P @ row.T / s
            foot.nav.correct(gain[:, 0] * innovation)
            foot.nav.P = foot.nav.P - gain @ row @ foot.nav.P
            foot.nav.P = (foot.nav.P + foot.nav.P.T) / 2

    def _range(self) -> None:
        right, left = self.feet["right_foot"], self.feet["left_foot"]
        diff = left.common(left.nav.p) - right.common(right.nav.p)
        distance = float(np.linalg.norm(diff))
        if distance <= self.max_m:
            return
        self.range_updates += 1
        u = diff / distance
        if not left.ekf:  # without the covariance: each foot takes half of the excess
            excess = distance - self.max_m
            for foot, sign in ((left, -1), (right, 1)):
                shift = turn2(-foot.angle) @ (sign * u * excess / 2)
                foot.nav.p = foot.nav.p + np.array([*shift, 0.0])
            return
        h = {}
        for foot, sign in ((left, 1), (right, -1)):
            h[foot] = np.zeros((1, N))
            h[foot][0, POS.start:POS.start + 2] = sign * u @ turn2(foot.angle)
        self._joint_update(h, self.max_m - distance, self.range_var)

    def _torso(self, s) -> None:
        compass = self.compass(copy.copy(s))
        gyro = self.gyro(copy.copy(s))
        if self.compass_axis is None:
            self.compass_axis = int(np.argmin(np.abs(to_matrix(compass.q)[2, :])))
            self.gyro_axis = int(np.argmin(np.abs(to_matrix(gyro.q)[2, :])))
        for history, q, axis, keep_s in ((self.torso_yaw, compass.q, self.compass_axis, 1.0),
                                         (self.torso_turn, gyro.q, self.gyro_axis, 4.0)):
            yaw = axis_heading(q, axis)
            if history:
                yaw = history[-1][1] + wrap(yaw - history[-1][1])
            history.append((s.t, yaw))
            while s.t - history[0][0] > keep_s:
                history.popleft()
        if self.pdr(compass) and self.pdr_from is not None and self.pdr_k is None:
            first, distance = self.pdr_from
            terms = [term for _, term, _ in self.pdr.steps[first:]]
            if len(terms) >= self.pdr_learn:
                self.pdr_k = (self._feet_distance() - distance) / sum(terms)

    def _straight(self, t0: float, t1: float) -> tuple[bool, float]:
        """Did the torso (its gyroscope) turn less than turn_limit between t0 and t1; and by how much.
        Over a whole stride (two landings of one foot) the swing of the pelvis (±4-5° in walking)
        cancels, so the net turn counts; the range only excludes turning there and back."""
        if not self.torso_turn or self.torso_turn[0][0] > t0 + 0.05:
            return False, 0.0
        yaws = np.array([yaw for t, yaw in self.torso_turn if t0 <= t <= t1])
        if len(yaws) < 10:
            return False, 0.0
        net = float(yaws[-1] - yaws[0])
        return bool(abs(net) < self.turn_limit and yaws.max() - yaws.min() < 3 * self.turn_limit), net

    def _heading_row(self, sign: float = 1.0) -> np.ndarray:
        h = np.zeros((1, N))
        h[0, HEADING] = sign  # a turn about the vertical changes the heading by the same angle
        return h

    def _hold(self, foot: Foot) -> None:
        if foot.mark is None:
            return
        t0, heading0 = foot.mark
        straight, turned = self._straight(t0, foot.last_t)
        if not straight:
            return
        innovation = wrap(heading0 + turned - foot.heading())
        if abs(innovation) > self.gate * np.sqrt(self.hold_var + foot.nav.P[HEADING, HEADING]):
            self.rejected += 1
            return
        foot.nav.update(self._heading_row(), np.array([innovation]), np.array([[self.hold_var]]))
        self.hold_updates += 1

    def _parallel(self, foot: Foot) -> None:
        right, left = self.feet["right_foot"], self.feet["left_foot"]
        other = left if foot is right else right
        if foot.mark is None or other.mark is None or other.mark[0] < foot.mark[0]:
            return  # the other foot must have stepped within this stride
        if not self._straight(foot.mark[0], foot.last_t)[0]:
            return
        headings = {foot: foot.heading(), other: other.mark[1]}
        difference = wrap(headings[right] - headings[left])
        if self.parallel_offset is None:
            self.parallel_offsets.append(difference)
            if len(self.parallel_offsets) >= self.learn:
                self.parallel_offset = float(np.angle(np.mean(np.exp(1j * np.array(self.parallel_offsets)))))
            return
        innovation = wrap(self.parallel_offset - difference)
        spread = self.parallel_var + right.nav.P[HEADING, HEADING] + left.nav.P[HEADING, HEADING]
        if abs(innovation) > self.gate * np.sqrt(spread):
            self.rejected += 1
            return
        h = {right: self._heading_row(1.0), left: self._heading_row(-1.0)}
        self._joint_update(h, innovation, self.parallel_var)
        self.parallel_updates += 1

    def _compass(self, foot: Foot) -> None:
        """The magnetometer of the foot itself, the foot flat on the ground: its heading from the
        field (tilt from the accelerometer). The offset to the heading of the filter is learnt on the
        first mag_learn steps (a circular median), with the field there as the reference; a field
        that differs from it (|B| by field_tol, the inclination by inclination_deg) is disturbed
        (a car, a manhole, steel indoors) and not used. 2026-11-29 outdoors: the field at the feet
        ~49-50 µT, -66°, the heading within 3-6° (median) of the GPS course."""
        if foot.field is None or foot.stance_since is None or foot.field[0] < foot.stance_since:
            return  # no field sample from this stance
        _, b, a = foot.field
        heading = axis_heading(initial_orientation(a, b), foot.axis)
        strength = float(np.linalg.norm(b))
        inclination = float(np.arcsin(np.dot(b, a) / (strength * np.linalg.norm(a))))
        if foot.mag_offset is None:
            foot.mag_learning.append((wrap(foot.heading() - heading), strength, inclination))
            if len(foot.mag_learning) >= self.mag_learn:
                offsets, strengths, inclinations = (np.array(column) for column in zip(*foot.mag_learning))
                foot.mag_offset = circular_median(offsets)
                foot.mag_reference = (float(np.median(strengths)), float(np.median(inclinations)))
            return
        reference, reference_inclination = foot.mag_reference
        if (abs(strength - reference) > self.field_tol * reference
                or abs(inclination - reference_inclination) > self.inclination_tol):
            self.mag_disturbed += 1
            return
        innovation = wrap(heading + foot.mag_offset - foot.heading())
        foot.nav.update(self._heading_row(), np.array([innovation]), np.array([[self.mag_var]]))
        self.mag_updates += 1

    def _heading(self, foot: Foot) -> None:
        if len(self.torso_yaw) < 20 or foot.last_t - self.torso_yaw[-1][0] > FRESH_S:
            return  # no torso now (2026-11-29: 12 min without it, the last second of yaws was used ~470 times)
        yaws = np.array([y for _, y in self.torso_yaw])
        if yaws.max() - yaws.min() > self.straight:
            return  # turning: the torso and the feet do not face the same way now
        torso = float(yaws.mean())
        if foot.heading_offset is None:
            foot.offsets.append(wrap(foot.heading() - torso))
            if len(foot.offsets) >= self.torso_learn:  # a circular median: a few odd steps do not move it
                foot.heading_offset = circular_median(np.array(foot.offsets))
            return
        innovation = np.array([wrap(torso + foot.heading_offset - foot.heading())])
        foot.nav.update(self._heading_row(), innovation, np.array([[self.heading_var]]))
        self.heading_updates += 1


def run(job: tuple) -> dict:
    folder, variant, drift_dps, same = job
    session = load_session(folder, drift_dps, same)
    profiles = {role: profile for role, (_, profile, _) in session.items()}
    fusion = Fusion(variant, profiles)
    events = sorted(((s.t, k, role, s) for role, (_, _, samples) in session.items()
                     for k, s in enumerate(samples)), key=lambda e: (e[0], e[1]))
    for _, _, role, s in events:
        fusion(role, copy.copy(s))
    return summarize(folder, variant, fusion)


def summarize(folder: Path, variant: str, fusion: Fusion) -> dict:
    feet = {}
    for role, foot in fusion.feet.items():
        p = np.array([foot.common(p) for p in foot.p])
        feet[role] = {"t": np.array(foot.t), "p": p, "stance": np.array(foot.stance),
                      "end": float(np.linalg.norm(p[-1] - p[0])), "distance": foot.nav.distance,
                      "steps": len(foot.nav.steps) - 1, "turn": total_turn(np.array(foot.q), np.array(foot.stance))}
    right, left = feet["right_foot"], feet["left_foot"]
    t = right["t"]
    left_p = np.stack([np.interp(t, left["t"], left["p"][:, i]) for i in range(2)], axis=1)
    left_stance = np.interp(t, left["t"], left["stance"].astype(float)) > 0.5
    middle = (right["p"] + left_p) / 2
    both = right["stance"] & left_stance
    apart = np.linalg.norm(left_p - right["p"], axis=1)
    result = {"folder": folder, "variant": variant, "feet": feet, "t": t, "middle": middle, "both": both,
              "north": fusion.north(),
              "middle_end": float(np.linalg.norm(middle[-1] - middle[0])),
              "apart_mean": float(apart[both].mean()) if both.any() else np.nan,
              "apart_max": float(apart.max()), "apart_end": float(apart[-1]),
              "updates": {"відстань": fusion.range_updates, "пряма": fusion.hold_updates,
                          "паралельно": fusion.parallel_updates, "пояс": fusion.heading_updates,
                          "компас стоп": fusion.mag_updates, "поле збурене": fusion.mag_disturbed,
                          "відкинуто": fusion.rejected}}
    route = load_route(right_path(folder))
    if route is not None:
        found = route_errors(route, t - t[0], both, np.column_stack([middle, np.zeros(len(t))]))
        result["marks"] = found["errors"][1:]
    if fusion.pdr is not None and fusion.pdr_k is not None:
        result["pdr"] = summarize_pdr(fusion, t, middle, both, route)
    return result


def summarize_pdr(fusion: Fusion, t: np.ndarray, middle: np.ndarray, both: np.ndarray, route: dict | None) -> dict:
    """The torso path turned about the start to fit the middle of the feet, and how far it is from it."""
    times, path = fusion.pdr.path(fusion.pdr_k)
    estimated = path[1:] - path[0]
    reference = np.stack([np.interp(times, t, middle[:, i]) for i in range(2)], axis=1) - middle[0]
    angle = fit_rotation(estimated, reference)
    fitted = np.vstack([np.zeros(2), turn(estimated, angle)]) + middle[0]
    apart = np.linalg.norm(fitted[1:] - (reference + middle[0]), axis=1)
    result = {"k": fusion.pdr_k, "steps": len(times), "distance": float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))),
              "end": float(np.linalg.norm(path[-1] - path[0])), "path": fitted, "t": times,
              "from_feet_mean": float(apart.mean()), "from_feet_max": float(apart.max())}
    if route is not None:
        at = fitted[np.searchsorted(times, t, side="right")]  # the position after the last step so far
        found = route_errors(route, t - t[0], both, np.column_stack([at, np.zeros(len(t))]))
        result["marks"] = found["errors"][1:]
    return result


def right_path(folder: Path) -> Path:
    return next(p for p in folder.glob("right_foot_*.csv"))


def updates_text(r: dict) -> str:
    return ", ".join(f"{name} {count}" for name, count in r["updates"].items() if count) or "—"


def table(results: list[dict], variants: list[str]) -> None:
    """Markdown tables over many sessions with route.json: means per scenario."""
    for name in sorted({scenario(right_path(r["folder"])) for r in results}):
        rows = [r for r in results if scenario(right_path(r["folder"])) == name]
        print(f"\n### {name} ({len({r['folder'] for r in rows})} сеансів)\n")
        print("| Варіант | Мітки (середина між стопами, курс за першою прямою): середня / найбільша, м "
              "| Кінець: середина / права / ліва, м | Між стопами в опорі, м |")
        print("|---|---|---|---|")
        for variant in variants:
            rs = [r for r in rows if r["variant"] == variant]
            if not rs:
                continue
            marks = np.concatenate([r.get("marks", np.zeros(0)) for r in rs])
            ends = [np.mean([r["middle_end"] for r in rs])] + \
                   [np.mean([r["feet"][role]["end"] for r in rs]) for role in ROLES[:2]]
            print(f"| `{variant}` | {mean_max(marks)} | {' / '.join(f'{e:.2f}' for e in ends)} "
                  f"| {np.nanmean([r['apart_mean'] for r in rs]):.2f} |")
        pdr = [r["pdr"] for r in rows if r["variant"] == variants[0] and "pdr" in r]
        if pdr:
            marks = np.concatenate([p.get("marks", np.zeros(0)) for p in pdr])
            print(f"| пояс сам (PDR) | {mean_max(marks)} "
                  f"| {np.mean([p['end'] for p in pdr]):.2f} / — / — | — |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Both feet and the torso together")
    parser.add_argument("folder", type=Path,
                        help="a session folder of sensor.multi, or a folder of sessions with route.json (a table)")
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--drift", type=float, default=0.0,
                        help="test: artificial gyro drift of the feet, °/s at the end (right +, left −)")
    parser.add_argument("--same", action="store_true", help="with --drift: both feet drift the same way (+)")
    args = parser.parse_args()

    def needs_torso(variant: str) -> bool:
        return any(step in variant.partition(":")[0].split("+") for step in ("straight", "parallel", "torso"))

    if not any(args.folder.glob("right_foot_*.csv")):
        sessions = sorted({path.parent for path in args.folder.rglob("route.json")
                           if any(path.parent.glob("right_foot_*.csv"))})
        if not sessions:
            raise SystemExit(f"{args.folder}: немає ні записів сеансу, ні сеансів із route.json")
        jobs = [(session, variant, args.drift, args.same) for session in sessions for variant in args.variants
                if not needs_torso(variant) or any(session.glob("torso_*.csv"))]
        skipped = len(sessions) * len(args.variants) - len(jobs)
        if skipped:
            print(f"Пропущено {skipped} пар «сеанс × варіант із поясом»: у сеансі немає запису пояса.")
        with Pool() as pool:
            results = pool.map(run, jobs)
        table(results, args.variants)
        return

    with Pool(min(len(args.variants), 6)) as pool:
        results = pool.map(run, [(args.folder, variant, args.drift, args.same) for variant in args.variants])

    width = max(len(v) for v in args.variants) + 2
    if args.drift:
        kind = "обидві стопи +" if args.same else "права +, ліва −"
        print(f"Тест: штучний дрейф гіроскопа стоп до {args.drift} °/с ({kind})")
    print(f"{args.folder}: кінець від старту, м (у дужках — пройдено, м), поворот стопи, °; "
          "відстань між стопами, м")
    print(f"{'варіант':{width}s} {'права':>22s} {'ліва':>22s} {'середина':>9s} "
          f"{'між стопами: середня / найбільша / в кінці':>44s}  поправки")
    for r in results:
        cells = [f"{f['end']:5.2f} ({f['distance']:5.1f}) {f['turn']:+5.0f}°" for f in (r["feet"]["right_foot"], r["feet"]["left_foot"])]
        apart = f"{r['apart_mean']:.2f} / {r['apart_max']:.2f} / {r['apart_end']:.2f}"
        print(f"{r['variant']:{width}s} {cells[0]:>22s} {cells[1]:>22s} {r['middle_end']:9.2f} {apart:>44s}  {updates_text(r)}")
        if "marks" in r and len(r["marks"]):
            print(f"{'':{width}s} мітки (середина між стопами, курс за першою прямою): середня {r['marks'].mean():.2f} м, найбільша {r['marks'].max():.2f} м")
        if r["north"] is not None:
            print(f"{'':{width}s} північ — компас стоп: рамку повернуто на {np.degrees(r['north']):+.1f}° "
                  f"(схилення {DECLINATION_DEG:+.1f}°), на графіку північ угорі")
    pdr = next((r["pdr"] for r in results if "pdr" in r), None)
    if pdr is not None:
        print(f"\nПояс сам (PDR, K = {pdr['k']:.3f} з перших кроків стоп): {pdr['steps']} кроків, пройдено "
              f"{pdr['distance']:.1f} м, кінець від старту {pdr['end']:.2f} м; від середини стоп у середньому "
              f"{pdr['from_feet_mean']:.2f} м, найбільше {pdr['from_feet_max']:.2f} м")
        if "marks" in pdr and len(pdr["marks"]):
            print(f"  мітки: середня {pdr['marks'].mean():.2f} м, найбільша {pdr['marks'].max():.2f} м")

    columns = min(3, len(results))
    rows = int(np.ceil(len(results) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 6 * rows), squeeze=False)
    for ax, r in zip(axes.flat, results):
        north = r["north"]  # with the compass of the feet: north up; otherwise the axis of the right sensor at the start

        def shown(p: np.ndarray) -> np.ndarray:
            return turn(p, north) if north is not None else p[:, :2]

        for role, color in (("right_foot", "tab:orange"), ("left_foot", "tab:blue")):
            p = shown(r["feet"][role]["p"])
            ax.plot(p[:, 0], p[:, 1], color=color, linewidth=0.8, label=role)
        middle = shown(r["middle"])
        ax.plot(middle[:, 0], middle[:, 1], color="k", linewidth=0.8, alpha=0.6, label="середина")
        if "pdr" in r:
            pdr_path = shown(r["pdr"]["path"])
            ax.plot(pdr_path[:, 0], pdr_path[:, 1], "--", color="tab:green", linewidth=0.8, label="пояс сам (PDR)")
        ax.plot(0, 0, "k*", markersize=10)
        ax.set_title(f"{r['variant']}: середина {r['middle_end']:.2f} м від старту", fontsize=10)
        if north is not None:
            ax.set_xlabel("схід, м")
            ax.set_ylabel("північ, м (компас стоп)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(results):]:
        ax.axis("off")
    fig.tight_layout()
    suffix = f"_drift{args.drift:g}{'same' if args.same else ''}" if args.drift else ""
    out = args.folder / f"fusion{suffix}.png"
    fig.savefig(out, dpi=100)
    print(f"Графік: {out}")


if __name__ == "__main__":
    main()
