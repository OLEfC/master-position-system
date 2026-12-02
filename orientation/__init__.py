"""Orientation (AHRS) algorithms with one interface: a callable that sets s.q.

    ahrs = make_pipeline("mahony9+zaru+gate:heading_only=1,freeze=1", profile)
    s = ahrs(s)

A spec is  algorithm[+step...][:param=value,...]
- algorithm: a name from ALGORITHMS;
- steps before it (orientation/corrections.py): zaru — gyro bias at rest;
  gate — drop disturbed magnetometer values (reference from the profile);
  gatelearn — the same, reference learnt in the first seconds;
  sync — delay the gyroscope by the measured delay of the accelerometer
  (calibration/sync.py, from the profile);
- params go to the algorithm, e.g. heading_only=1, freeze=1, adaptive=1, ki=0.05.
"""

from functools import partial

from calibration.sync import sync_for
from orientation.complementary import Complementary
from orientation.corrections import MagGate, RestBias
from orientation.gyro import GyroIntegration
from orientation.madgwick import Madgwick
from orientation.mahony import Mahony

ALGORITHMS = {
    "gyro": GyroIntegration,
    "complementary6": partial(Complementary, axes=6),
    "complementary9": partial(Complementary, axes=9),
    "madgwick6": partial(Madgwick, axes=6),
    "madgwick9": partial(Madgwick, axes=9),
    "mahony6": partial(Mahony, axes=6),
    "mahony9": partial(Mahony, axes=9),
}
STEPS = {
    "zaru": lambda profile: RestBias(),
    "gate": lambda profile: MagGate(profile["mag"].get("field_ut"), profile["mag"].get("inclination_deg")),
    "gatelearn": lambda profile: MagGate(),
    "sync": sync_for,
}


def parse_params(items: list[str]) -> dict[str, float]:
    """["tau_mag=10", "ki=0.05"] -> {"tau_mag": 10.0, "ki": 0.05}"""
    params = {}
    for item in items:
        key, _, value = item.partition("=")
        params[key.strip()] = float(value)
    return params


def make_ahrs(name: str, **params):
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name!r}, available: {', '.join(ALGORITHMS)}")
    return ALGORITHMS[name](**params)


class Pipeline:
    """Steps before the algorithm, then the algorithm."""

    def __init__(self, steps: list, ahrs) -> None:
        self.steps = steps
        self.ahrs = ahrs
        for step in steps:
            if isinstance(step, MagGate):
                step.ahrs = ahrs  # the gate compares the magnetic heading with the current estimate

    def __call__(self, s):
        for step in self.steps:
            s = step(s)
        return self.ahrs(s)

    @property
    def bias(self):
        """Gyro bias estimated on the fly: by RestBias, or else by the algorithm (Mahony)."""
        for step in self.steps:
            if isinstance(step, RestBias):
                return step.bias + getattr(self.ahrs, "bias", 0)
        return getattr(self.ahrs, "bias", None)


def make_pipeline(spec: str, profile: dict, params: dict | None = None) -> Pipeline:
    head, _, spec_params = spec.partition(":")
    name, *steps = head.split("+")
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise ValueError(f"unknown step {unknown[0]!r}, available: {', '.join(STEPS)}")
    all_params = parse_params(spec_params.split(",") if spec_params else []) | (params or {})
    return Pipeline([STEPS[step](profile) for step in steps], make_ahrs(name, **all_params))
