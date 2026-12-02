#!/usr/bin/env python3
"""Run orientation algorithms on one recording and compare them.

    python -m orientation.replay recordings/t9/turns.csv --profile torso   # made before 2026-11-09
    python -m orientation.replay rec.csv --ahrs gyro mahony9 mahony9+zaru+gate:heading_only=1 --gyro-from-start

The recording is made with `python -m sensor.read <address> --csv <file>` (the
magnetometer goes to <file>_mag.csv). Every algorithm gets the same samples, so
they are compared on exactly the same motion. An algorithm with correction
steps and parameters is written as name+step:param=value,param=value
(see orientation/__init__.py).

The still periods (the sensor does not move for >= 2 s) are the reference: at
rest the accelerometer shows the true 'up', so the tilt error of an algorithm
is the angle between its 'up' and the measured one. Its yaw in every still
period is printed relative to the first one (4 turns of 90°: 90, 180, 270, 360).
"""

import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calibration import Calibrator
from common.gravity import LOCAL_GRAVITY
from common.profile import profile_for_recording
from common.quaternion import to_euler, to_matrix
from orientation import make_pipeline
from sensor.source import read_recording

STILL_DPS = 3.0     # slower than this the sensor is still
STILL_MIN_S = 2.0   # shorter still periods are not used
SETTLE_S = 0.5      # 'right after motion' = the first 0.5 s of a still period
GYRO_FROM_START_S = 10.0  # --gyro-from-start: the bias from the first 10 s of rest
DEFAULT_AHRS = ["gyro", "complementary6", "complementary9", "madgwick6", "madgwick9", "mahony6", "mahony9"]


def still_periods(samples) -> list[tuple[int, int]]:
    """Index ranges [start, end) where the sensor does not move for at least STILL_MIN_S."""
    still = [
        np.degrees(np.linalg.norm(s.gyro)) < STILL_DPS and abs(np.linalg.norm(s.acc) - LOCAL_GRAVITY) < 0.05 * LOCAL_GRAVITY
        for s in samples
    ]
    periods, start = [], None
    for i, flag in enumerate(still + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if samples[i - 1].t - samples[start].t >= STILL_MIN_S:
                periods.append((start, i))
            start = None
    return periods


def run(spec: str, samples, profile: dict):
    """The pipeline (steps + algorithm) and its orientation for every sample."""
    ahrs = make_pipeline(spec, profile)
    return ahrs, np.array([ahrs(copy.copy(s)).q for s in samples])


def _reference_yaw(yaw: np.ndarray, t: np.ndarray, periods) -> float:
    """Mean yaw of the first still period, without its first second: a 9-axis
    algorithm starts with yaw 0 and takes the magnetic heading only with the
    first magnetometer value."""
    if not periods:
        return 0.0
    a, b = periods[0]
    late = t[a:b] > t[a] + 1.0
    return float(yaw[a:b][late].mean() if late.any() else yaw[a:b].mean())


def evaluate(q: np.ndarray, samples, periods) -> dict:
    up_estimated = np.array([to_matrix(x)[2] for x in q])  # 'up' in the sensor axes
    acc = np.array([s.acc for s in samples])
    up_measured = acc / np.linalg.norm(acc, axis=1, keepdims=True)
    tilt = np.degrees(np.arccos(np.clip(np.sum(up_estimated * up_measured, axis=1), -1, 1)))
    yaw = np.degrees(np.unwrap([to_euler(x)[2] for x in q]))
    t = np.array([s.t for s in samples])
    settle = [(a, a + max(1, np.searchsorted(t[a:b], t[a] + SETTLE_S))) for a, b in periods]
    result = {
        "tilt": tilt,
        "yaw": yaw - _reference_yaw(yaw, t, periods),
        "tilt_after_motion": [tilt[a:e].mean() for a, e in settle],
        "tilt_at_rest": [tilt[a:b].mean() for a, b in periods],
        "yaw_at_rest": [],
        "yaw_drift": None,
    }
    if periods:
        result["yaw_at_rest"] = [result["yaw"][a:b].mean() for a, b in periods]
        a, b = max(periods, key=lambda p: t[p[1] - 1] - t[p[0]])
        if t[b - 1] - t[a] >= 20:
            result["yaw_drift"] = np.polyfit(t[a:b], yaw[a:b], 1)[0] * 60
    return result


def report(csv: Path, specs=DEFAULT_AHRS, profile_name: str | None = None, use=("accel", "gyro", "mag"),
           gyro_from_start: bool = False, show: bool = False) -> dict:
    """Run the algorithms on the recording, print the comparison, save the plot.
    Without profile_name the profile is found by the sensor address in the file name."""
    profile = profile_for_recording(csv, profile_name)
    samples = read_recording(csv, profile["name"], profile["clock"]["k"])
    use = [u for u in use if not (gyro_from_start and u == "gyro")]
    correct = Calibrator(profile, use=use)
    for s in samples:
        correct(s)
    periods = still_periods(samples)
    if gyro_from_start:
        if not periods:
            raise SystemExit("no still period for the gyro bias")
        a, b = periods[0]
        while b - 1 > a and samples[b - 1].t - samples[a].t > GYRO_FROM_START_S:
            b -= 1  # only the first 10 s, as in the calibration app
        bias = np.mean([s.gyro for s in samples[a:b]], axis=0)
        for s in samples:
            s.gyro = s.gyro - bias
        periods = still_periods(samples)
        print(f"Зміщення гіроскопа з першого спокою ({samples[b - 1].t - samples[a].t:.0f} с): "
              f"{np.round(np.degrees(bias), 4)} °/с")

    t = np.array([s.t for s in samples])
    print(f"{csv.name}: {len(samples)} вимірювань, {t[-1] - t[0]:.0f} с, відрізків спокою: {len(periods)}")
    for k, (a, b) in enumerate(periods, 1):
        print(f"  спокій {k}: {t[a] - t[0]:6.1f} … {t[b - 1] - t[0]:6.1f} с")

    results = {}
    for spec in specs:
        ahrs, q = run(spec, samples, profile)
        results[spec] = evaluate(q, samples, periods)
        results[spec]["bias"] = getattr(ahrs, "bias", None)

    print(f"\n{'алгоритм':24s} {'нахил після руху, °':>20s} {'нахил у спокої, °':>18s} {'дрейф yaw, °/хв':>16s}   оцінене зміщення, °/с")
    for spec, r in results.items():
        after = max(r["tilt_after_motion"][1:], default=float("nan"))
        rest = np.mean(r["tilt_at_rest"]) if periods else float("nan")
        drift = f"{r['yaw_drift']:+16.3f}" if r["yaw_drift"] is not None else f"{'—':>16s}"
        bias = np.round(np.degrees(r["bias"]), 4) if r["bias"] is not None else ""
        print(f"{spec:24s} {after:20.2f} {rest:18.3f} {drift}   {bias}")
    print("  (нахил після руху — найбільший за перші 0,5 с спокою; дрейф — на найдовшому спокої ≥ 20 с)")

    if len(periods) > 1:
        print("\nyaw у кожному спокої відносно першого, °:")
        print("спокій " + "".join(f"{spec[:14]:>15s}" for spec in results))
        for k in range(len(periods)):
            print(f"{k + 1:6d} " + "".join(f"{r['yaw_at_rest'][k]:+15.1f}" for r in results.values()))

    fig, (ax_motion, ax_tilt, ax_yaw) = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
    ax_motion.plot(t - t[0], [np.degrees(np.linalg.norm(s.gyro)) for s in samples], color="0.4", linewidth=0.7)
    ax_motion.set_ylabel("|ω|, °/с")
    ax_motion.set_title(csv.name)
    for spec, r in results.items():
        ax_tilt.plot(t - t[0], r["tilt"], label=spec, linewidth=0.9)
        ax_yaw.plot(t - t[0], r["yaw"], label=spec, linewidth=0.9)
    ax_tilt.set_ylabel("похибка нахилу, °\n(вірна лише у спокої)")
    ax_tilt.set_yscale("symlog", linthresh=0.1)
    ax_yaw.set_ylabel("yaw відносно 1-го спокою, °")
    ax_yaw.set_xlabel("час, с")
    for ax in (ax_motion, ax_tilt, ax_yaw):
        for a, b in periods:
            ax.axvspan(t[a] - t[0], t[b - 1] - t[0], color="tab:green", alpha=0.08)
        ax.grid(True, alpha=0.3)
    ax_yaw.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    out = csv.with_name(csv.stem + "_replay.png")
    fig.savefig(out, dpi=100)
    print(f"\nГрафік: {out}")
    if show:
        plt.show()
    plt.close(fig)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare orientation algorithms on a sensor.read --csv recording")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--ahrs", nargs="+", default=DEFAULT_AHRS,
                        help="algorithm specs, e.g. mahony9 mahony9+zaru+gate:heading_only=1,freeze=1")
    parser.add_argument("--profile", default=None,
                        help="profile name (default: by the sensor address in the file name; "
                             "recordings before 2026-11-09 have none — the old sensor, now torso)")
    parser.add_argument("--use", nargs="*", default=["accel", "gyro", "mag"], choices=["accel", "gyro", "mag"])
    parser.add_argument("--gyro-from-start", action="store_true",
                        help="take the gyro bias from the first still period instead of the profile")
    parser.add_argument("--show", action="store_true", help="show the plot, not only save it")
    args = parser.parse_args()
    report(args.csv, args.ahrs, args.profile, args.use, args.gyro_from_start, args.show)


if __name__ == "__main__":
    main()
