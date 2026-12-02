#!/usr/bin/env python3
"""Errors on pieces of an outdoor walk, each piece from a known point (2026-11-29).

    python -m navigation.segments recordings/outdoor/20261129_154007_track \
        --route 0 23.2 51.4 62.3 79.1 --windows 5 10 20

One trajectory for 80 minutes shows how the error piles up over the whole walk;
a user would rather know how far the system goes wrong from a place it knows. So
every piece starts from the GPS position at its beginning (as from a known point)
and its heading is fitted on its first ALIGN_M metres only; then the trajectory
goes on alone. Pieces:
- --route: minutes from the start of the session where the route pieces begin and
  end (the stops between them: around the pond, to the park, in it, home);
- --windows: pieces of these many minutes, one every --step minutes.

The session is one of navigation.track (sensors cut at the start, gps.csv as the
reference). The trajectories of every variant (navigation.fusion) are kept in
<session>/segments.npz, so other pieces cost seconds, not a new run.

With the compass of the feet (+mag) the whole walk is also shown without the GPS
but the start: north from the compasses (Fusion.north), nothing fitted.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from navigation.errors import fit_rotation, turn
from navigation.fusion import run
from navigation.track import local
from sensor.gps import read_track

ALIGN_M = 100.0   # m of the piece (by the GPS) used to fit its heading
VARIANTS = ["ekf", "ekf+range", "ekf+range+straight+parallel:gate=10", "ekf+range+torso"]


def trajectories(folder: Path, variants: list[str], processes: int) -> tuple[dict, dict]:
    """label -> (t, positions (N, 2)), and label -> the turn to true north from the compass of the feet
    (navigation.fusion: Fusion.north, +mag only); read from segments.npz or computed and saved there."""
    cache = folder / "segments.npz"
    stored = dict(np.load(cache, allow_pickle=True)) if cache.exists() else {}
    missing = [v for v in variants if f"{v}|t" not in stored]
    if missing:
        with Pool(min(processes, len(missing))) as pool:
            results = pool.map(run, [(folder, v, 0.0, False) for v in missing])
        for r in results:
            stored[f"{r['variant']}|t"], stored[f"{r['variant']}|p"] = r["t"], r["middle"]
            if r["north"] is not None:
                stored[f"{r['variant']}|north"] = np.array(r["north"])
            if "+" not in r["variant"].partition(":")[0]:
                for role in ("right_foot", "left_foot"):
                    stored[f"{r['variant']} {role}|t"] = r["feet"][role]["t"]
                    stored[f"{r['variant']} {role}|p"] = r["feet"][role]["p"]
        np.savez_compressed(cache, **stored)
    labels = [key[:-2] for key in stored if key.endswith("|t")]
    wanted = [label for label in labels if label.split(" ")[0] in variants]
    norths = {label: float(stored[f"{label}|north"]) for label in wanted if f"{label}|north" in stored}
    return {label: (stored[f"{label}|t"], stored[f"{label}|p"]) for label in wanted}, norths


def piece(t: np.ndarray, p: np.ndarray, gps_t: np.ndarray, gps: np.ndarray, a: float, b: float,
          north: float | None = None) -> dict | None:
    """Errors of the trajectory on [a, b] (s), started at the GPS position at a, heading from the first ALIGN_M
    — or, with north, turned by it (the compass of the feet: no GPS but the start)."""
    inside = (gps_t >= a) & (gps_t <= b)
    if inside.sum() < 10:
        return None
    times = gps_t[inside]
    ref = gps[inside] - np.array([np.interp(a, gps_t, gps[:, k]) for k in range(2)])
    est = np.column_stack([np.interp(times, t, p[:, k]) for k in range(2)]) \
        - np.array([np.interp(a, t, p[:, k]) for k in range(2)])
    walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))])
    fit = walked <= ALIGN_M
    if fit.sum() < 3:
        fit[:3] = True
    angle = north if north is not None else fit_rotation(est[fit], ref[fit])
    errors = np.linalg.norm(turn(est, angle) - ref, axis=1)
    return {"end": float(errors[-1]), "max": float(errors.max()), "mean": float(errors.mean()), "walked": float(walked[-1])}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Errors on pieces of an outdoor walk")
    parser.add_argument("folder", type=Path, help="a session of navigation.track (with gps.csv)")
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--route", nargs="+", type=float, default=[], help="minutes: the borders of the route pieces")
    parser.add_argument("--windows", nargs="+", type=float, default=[5, 10, 20], help="piece lengths, minutes")
    parser.add_argument("--step", type=float, default=5.0, help="minutes between the starts of two windows")
    parser.add_argument("--processes", type=int, default=2, help="fusion runs at once (memory: ~3 GB each)")
    args = parser.parse_args()

    track = read_track(args.folder / "gps.csv")
    gps_t, gps = track["t"], local(track)
    start = gps_t[0]
    tracks, norths = trajectories(args.folder, args.variants, args.processes)
    names = sorted(tracks, key=lambda label: (args.variants.index(label.split(" ")[0]), label))

    end = gps_t[-1]
    print(f"### Уся прогулянка від старту: середня / найбільша / у кінці, м\n")
    print(f"Курс — за першими {ALIGN_M:.0f} м GPS; без GPS — північ із компаса стоп (лише з `+mag`), "
          "від GPS тоді тільки точка старту.\n")
    print("| Варіант | Середня, м | Найбільша, м | У кінці, м (% пройденого) | Без GPS: середня / найбільша / у кінці, м |")
    print("|---|---|---|---|---|")
    for name in names:
        r = piece(*tracks[name], gps_t, gps, start, end)
        alone = piece(*tracks[name], gps_t, gps, start, end, norths[name]) if name in norths else None
        cell = "—" if alone is None else \
            f"{alone['mean']:.0f} / {alone['max']:.0f} / {alone['end']:.0f} ({100 * alone['end'] / alone['walked']:.0f} %)"
        print(f"| `{name}` | {r['mean']:.0f} | {r['max']:.0f} | {r['end']:.0f} ({100 * r['end'] / r['walked']:.0f} %) | {cell} |")
    print()

    if len(args.route) >= 2:
        print("### Ділянки маршруту (від відомої точки, курс за першими "
              f"{ALIGN_M:.0f} м): у кінці, м (% пройденого) / найбільша, м\n")
        borders = list(zip(args.route, args.route[1:]))
        print("| Варіант | " + " | ".join(f"{a:.0f}–{b:.0f} хв" for a, b in borders) + " |")
        print("|---|" + "---|" * len(borders))
        lengths = []
        for name in names:
            cells = []
            for a, b in borders:
                r = piece(*tracks[name], gps_t, gps, start + a * 60, start + b * 60)
                cells.append("—" if r is None else f"{r['end']:.0f} ({100 * r['end'] / max(r['walked'], 1):.0f} %) / {r['max']:.0f}")
                if name == names[0] and r is not None:
                    lengths.append(r["walked"])
            print(f"| `{name}` | " + " | ".join(cells) + " |")
        print("\nПройдено за GPS: " + ", ".join(f"{w:.0f} м" for w in lengths) + "\n")

    print(f"### Вікна (кожні {args.step:.0f} хв): похибка в кінці вікна, медіана / найбільша, м\n")
    total = (gps_t[-1] - start) / 60
    print("| Варіант | " + " | ".join(f"{w:.0f} хв" for w in args.windows) + " |")
    print("|---|" + "---|" * len(args.windows))
    summary = {}
    for name in names:
        cells = []
        for w in args.windows:
            ends = [r["end"] for a in np.arange(0, total - w + 1e-9, args.step)
                    if (r := piece(*tracks[name], gps_t, gps, start + a * 60, start + (a + w) * 60))]
            summary[(name, w)] = np.array(ends)
            cells.append(f"{np.median(ends):.0f} / {np.max(ends):.0f} ({len(ends)})" if ends else "—")
        print(f"| `{name}` | " + " | ".join(cells) + " |")

    fig, ax = plt.subplots(figsize=(9, 5))
    for k, name in enumerate(names):
        med = [np.median(summary[(name, w)]) for w in args.windows]
        low = [np.min(summary[(name, w)]) for w in args.windows]
        high = [np.max(summary[(name, w)]) for w in args.windows]
        x = np.array(args.windows) + (k - len(names) / 2) * 0.25
        ax.errorbar(x, med, yerr=[np.subtract(med, low), np.subtract(high, med)], fmt="o-", capsize=3, label=name)
    ax.set_xlabel("тривалість ділянки від відомої точки, хв")
    ax.set_ylabel("похибка в кінці ділянки, м (медіана, мін–макс)")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.folder / "segments.png", dpi=110)
    print(f"\nГрафік: {args.folder / 'segments.png'}")


if __name__ == "__main__":
    main()
