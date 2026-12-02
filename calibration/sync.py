#!/usr/bin/env python3
"""Delay of the accelerometer relative to the gyroscope.

    python -m calibration.sync recordings/sync/<session>/*.csv          # measure
    python -m calibration.sync recordings/sync/<session>/*.csv --save   # and write it to the profiles

The sensor sends the accelerometer and the gyroscope in one frame, but their
internal filters may delay them differently. While the foot turns at 500 °/s,
1 ms is 0.5° of orientation the acceleration is turned with — the same way on
every step, so the height drifts (ITERATION_2, T5: estimated 1-4 ms from the
height, 2-3 cm per step for every 5 ms).

Recording (`sensor.multi`, all sensors at once): the sensors taped on a book;
one edge of the book stays on the table, the other is rocked up and down
(±30-40°, 1-2 times a second) for ~20 s; then the book is turned by 90° on the
table, after a pause of 2-3 s, and rocked for another ~20 s. A sensor tied to a
shoe is rocked with the shoe: the heel stays on the table, the toe goes up and
down; then the shoe lies on its side and rocks about the edge of the sole
(docs/SESSION_T3.md). The motion is a rotation about a fixed edge, so the
gyroscope alone tells what the accelerometer must show:

    acc(t) = R(t)ᵀ·g₀ + α(t)×r + ω(t)×(ω(t)×r) + b

— gravity in the sensor axes plus the tangential and centripetal acceleration
of a point r away from the edge (R from the gyroscope, α = dω/dt). g₀, r and b
are found by least squares; the delay is the shift of the gyroscope that
leaves the smallest residual. Every rocking (between pauses of ≥ 1 s) is
measured alone — r changes when the book is turned — and they must agree; on
made-up data with a 2.5 ms delay it finds 2.50 ms.

Sync is the correction, a pipeline step before the AHRS (`gyro+sync+zaru`): it
delays the gyroscope by acc_delay_ms from the profile (linearly between two
samples), so that both describe the same moment; a negative delay delays the
accelerometer instead.
"""

import argparse
import glob
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from calibration import Calibrator
from common.profile import profile_for_recording, save_profile
from common.quaternion import IDENTITY, from_rotation_vector, multiply, normalize, to_matrix
from common.sample import Sample
from sensor.source import read_recording

DELAYS_MS = np.arange(-10.0, 10.01, 0.25)  # the shifts tried
EDGE = 20  # samples dropped at both ends: smoothing and shifting need neighbours


class Sync:
    def __init__(self, acc_delay_ms: float) -> None:
        self.delay = acc_delay_ms / 1000  # s
        self.last: tuple[np.ndarray, np.ndarray] | None = None  # gyro, acc of the previous sample, as measured

    def __call__(self, s: Sample) -> Sample:
        last, self.last = self.last, (s.gyro, s.acc)
        if last is None or s.restart or s.dt <= 0 or self.delay == 0:
            return s
        weight = min(1.0, abs(self.delay) / s.dt)
        if self.delay > 0:
            s.gyro = s.gyro + (last[0] - s.gyro) * weight
        else:
            s.acc = s.acc + (last[1] - s.acc) * weight
        return s


def sync_for(profile: dict) -> Sync:
    if "sync" not in profile:
        raise ValueError(f"profile {profile['name']} has no sync: python -m calibration.sync")
    return Sync(profile["sync"]["acc_delay_ms"])


def smooth(x: np.ndarray, n: int = 9) -> np.ndarray:
    """Zero-phase low-pass (symmetric window): does not shift anything in time."""
    window = np.hanning(n + 2)[1:-1]
    window /= window.sum()
    return np.stack([np.convolve(column, window, mode="same") for column in x.T], axis=1)


def skew(v: np.ndarray) -> np.ndarray:
    """(N, 3) -> (N, 3, 3): skew(v) @ x = v × x."""
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2] = -v[:, 2], v[:, 1]
    out[:, 1, 0], out[:, 1, 2] = v[:, 2], -v[:, 0]
    out[:, 2, 0], out[:, 2, 1] = -v[:, 1], v[:, 0]
    return out


def fit(t: np.ndarray, acc: np.ndarray, gyro: np.ndarray, rotation: np.ndarray, delay_s: float) -> tuple:
    """Least squares with the gyroscope shifted by delay_s: (rms residual, g₀, r, b)."""
    tt = t[EDGE:-EDGE] - delay_s
    rot = np.stack([np.interp(tt, t, rotation[:, i, j]) for i in range(3) for j in range(3)], axis=1).reshape(-1, 3, 3)
    omega = np.stack([np.interp(tt, t, gyro[:, i]) for i in range(3)], axis=1)
    alpha = np.stack([np.interp(tt, t, column) for column in np.gradient(gyro, t, axis=0).T], axis=1)
    w = skew(omega)
    a = np.concatenate([rot.transpose(0, 2, 1), skew(alpha) + w @ w, np.broadcast_to(np.eye(3), rot.shape)], axis=2)
    a = a.reshape(-1, 9)
    b = acc[EDGE:-EDGE].reshape(-1)
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    residual = float(np.sqrt(np.mean((a @ x - b) ** 2)))
    return residual, x[:3], x[3:6], x[6:]


def measure(t: np.ndarray, acc: np.ndarray, gyro: np.ndarray) -> dict:
    """The delay of acc relative to gyro (ms, > 0: acc is late) and how well it fits."""
    acc, gyro = smooth(acc), smooth(gyro)
    rotation = np.empty((len(t), 3, 3))
    q = IDENTITY
    for k in range(len(t)):
        if k:
            q = normalize(multiply(q, from_rotation_vector((gyro[k - 1] + gyro[k]) / 2 * (t[k] - t[k - 1]))))
        rotation[k] = to_matrix(q)
    residuals = np.array([fit(t, acc, gyro, rotation, d / 1000)[0] for d in DELAYS_MS])
    i = int(np.clip(np.argmin(residuals), 1, len(DELAYS_MS) - 2))
    left, mid, right = residuals[i - 1:i + 2]
    step = DELAYS_MS[1] - DELAYS_MS[0]
    curvature = left - 2 * mid + right
    best = DELAYS_MS[i] + (0.5 * step * (left - right) / curvature if curvature > 0 else 0.0)
    residual, g0, r, _ = fit(t, acc, gyro, rotation, best / 1000)
    return {"delay_ms": float(best), "residual": residual, "residual_at_0": float(fit(t, acc, gyro, rotation, 0)[0]),
            "gravity": float(np.linalg.norm(g0)), "lever_m": float(np.linalg.norm(r)),
            "turned_deg": float(np.degrees(np.max(np.linalg.norm(gyro, axis=1)))),
            "at_edge": bool(np.argmin(residuals) in (0, len(DELAYS_MS) - 1))}


def rockings(t: np.ndarray, gyro: np.ndarray, min_dps: float = 20.0, pause_s: float = 1.0, min_s: float = 7.0) -> list[slice]:
    """Parts of the recording with motion, split by pauses of at least pause_s."""
    moving = np.flatnonzero(np.linalg.norm(gyro, axis=1) > np.radians(min_dps))
    if not len(moving):
        return []
    breaks = np.flatnonzero(np.diff(t[moving]) > pause_s)
    starts = np.concatenate([[moving[0]], moving[breaks + 1]])
    ends = np.concatenate([moving[breaks], [moving[-1]]])
    return [slice(max(0, a - 50), b + 50) for a, b in zip(starts, ends) if t[b] - t[a] >= min_s]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Delay of the accelerometer relative to the gyroscope")
    parser.add_argument("csv", nargs="+", help="recordings (sensor.multi); * patterns are expanded")
    parser.add_argument("--profile", default=None, help="profile name (default: by the address in the file name)")
    parser.add_argument("--save", action="store_true", help="write the delay into the profile")
    args = parser.parse_args()

    paths = [Path(p) for pattern in args.csv for p in (sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern])]
    paths = [p for p in paths if p.stem.count("_") >= 1 and not p.stem.endswith(("_mag", "_temp", "_battery"))]
    for path in paths:
        profile = profile_for_recording(path, args.profile)
        samples = [Calibrator(profile, use=("accel", "gyro"))(s)
                   for s in read_recording(path, profile["name"], profile["clock"]["k"])]
        t = np.array([s.t for s in samples])
        acc = np.array([s.acc for s in samples])
        gyro = np.array([s.gyro for s in samples])
        dt_ms = 1000 * np.median(np.diff(t))
        parts = rockings(t, gyro)
        print(f"\n{path.name} ({profile['name']}): {len(parts)} хитань")
        results = []
        for part in parts:
            result = measure(t[part], acc[part], gyro[part])
            results.append(result)
            print(f"  {t[part][0] - t[0]:5.0f}–{t[part][-1] - t[0]:3.0f} с: затримка {result['delay_ms']:+.2f} мс "
                  f"({result['delay_ms'] / dt_ms:+.2f} вимірювання), залишок {result['residual']:.3f} м/с² "
                  f"(без зсуву {result['residual_at_0']:.3f}), плече {100 * result['lever_m']:.1f} см, "
                  f"найшвидше {result['turned_deg']:.0f} °/с" + ("  — мінімум на краю, ненадійно" if result["at_edge"] else ""))
        good = [r["delay_ms"] for r in results if not r["at_edge"]]
        if not good:
            print("  Немає придатних хитань (потрібно ≥ 7 с руху між паузами).")
            continue
        delay = float(np.median(good))
        spread = max(good) - min(good)
        print(f"  Затримка акселерометра: {delay:+.2f} мс ({delay / dt_ms:+.2f} вимірювання), розкид {spread:.2f} мс")
        if args.save:
            if len(good) < 2 or spread > 1.0:
                print("  Не записано: потрібно ≥ 2 хитання, що розходяться не більше ніж на 1 мс.")
                continue
            profile["sync"] = {"acc_delay_ms": round(delay, 2), "rockings_ms": [round(d, 2) for d in good],
                               "date": datetime.now().isoformat(timespec="seconds"), "recording": path.name}
            print(f"  Записано в {save_profile(profile)}")


if __name__ == "__main__":
    main()
