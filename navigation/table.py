#!/usr/bin/env python3
"""Table "variant × scenario" on the reference routes (ITERATION_2, T8).

    python -m navigation.table recordings/t3
    python -m navigation.table recordings/t3 --nav ins+zupt+level ins+zupt+level+shoe --ahrs gyro+zaru

Every session folder under the given one that has route.json (see
navigation/errors.py) is a scenario recording; every *foot* CSV in it is
replayed with every variant. Recordings with the same stops (and laps) are one
scenario; the table gives the mean over its recordings and both feet:

- marks: mean / largest error at the stops after the start, m (turned by the first leg only:
  the heading drift stays in; navigation/errors.py);
- scale: the trajectory is this times the reference (fitted on the stops; 1.02 — 2 % too long);
- end: distance of the end from the start, m and % of the walked distance;
- distance: walked / reference;
- height: end height per step, cm (the floor is flat: should be 0);
- turn: total turn, ° (the same facing at the start and the end: a multiple of 360).

After the tables: the check of the reference — for the best variant, the mean miss
at every mark over all its visits. The same miss at a mark in all recordings and
both feet is more likely the tape than the algorithm. Every scenario with stops
on the way also gets a plot of the error at the stops against the reference distance
walked to the stop: <folder>/growth_<first session>.png.

A variant is a navigation spec, optionally with its AHRS after '@':
ins+zupt+level@gyro+sync+zaru.
"""

import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calibration import Calibrator
from common.profile import profile_for_recording
from navigation import DEFAULT_AHRS
from navigation.errors import load_route, route_errors, total_turn
from navigation.replay import run
from sensor.source import read_recording

VARIANTS = [
    "ins+zupt",
    "ins+zupt+level",
    "ins+zupt+level+shoe",
    "ins+zupt+level+shoe+dedrift",
    "ins+zupt+level+shoe+dedrift+zaru",
]


def replay(job: tuple) -> dict:
    path, variant = job
    nav_spec, _, ahrs_spec = variant.partition("@")
    profile = profile_for_recording(path)
    correct = Calibrator(profile, use=("accel", "gyro", "mag"))
    samples = [correct(s) for s in read_recording(path, profile["name"], profile["clock"]["k"])]
    t = np.array([s.t for s in samples])
    nav, stance, _, p, q = run(nav_spec, samples, ahrs_spec or DEFAULT_AHRS, profile)
    route = load_route(path)
    found = route_errors(route, t, stance, p)
    end = float(np.linalg.norm(p[-1, :2]))
    steps = max(len(nav.steps) - 1, 1)
    # the reference distance to every compared stop: the same for all variants (ins "walks" kilometres)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route["points"], axis=0), axis=1))])
    return {"path": path, "variant": variant, "marks": found["errors"][1:],
            "scale": found["scale"], "misses": found["misses"][1:], "mark_numbers": found["marks"][1:],
            # laps without stops: only the start and the end are compared, pauses on the way do not matter
            "walked": along[[r for _, r in found["pairs"]]][1:], "stops_ok": found["found"] == found["expected"] or "laps" in route,
            "compared": f"{found['found']} знайдено, {found['compared']} з {found['expected']} зіставлено",
            "end": end, "end_pct": 100 * end / max(nav.distance, 1e-9), "ratio": nav.distance / route["distance"],
            "height": 100 * p[-1, 2] / steps, "turn": total_turn(q, stance)}


def mean_max(errors: np.ndarray) -> str:
    return f"{errors.mean():.2f} / {errors.max():.2f}" if len(errors) else "—"


def reference_check(results: list[dict]) -> None:
    """The mean miss at every mark of the best variant over all its visits (see the module doc)."""
    with_marks = [r for r in results if len(r["marks"])]
    best = min({r["variant"] for r in with_marks},
               key=lambda v: np.mean(np.concatenate([r["marks"] for r in with_marks if r["variant"] == v])))
    by_mark = defaultdict(list)
    for r in with_marks:
        if r["variant"] == best:
            for mark, miss in zip(r["mark_numbers"], r["misses"]):
                by_mark[mark].append(miss)
    print(f"\n### Перевірка еталона (`{best}`, усі відвідини міток)\n")
    print("| Мітка | Відвідин | Середній зсув (x, y), м | Його довжина, м | Розкид навколо нього, м |")
    print("|---|---|---|---|---|")
    for mark in sorted(by_mark):
        misses = np.array(by_mark[mark])
        mean = misses.mean(axis=0)
        print(f"| {mark} | {len(misses)} | ({mean[0]:+.2f}, {mean[1]:+.2f}) | {np.linalg.norm(mean):.2f} "
              f"| {np.linalg.norm(misses - mean, axis=1).mean():.2f} |")


def growth_plot(folder: Path, name: str, rows: list[dict], variants: list[str]) -> None:
    """Error at every stop (first leg) against the walked distance, all recordings and both feet."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for variant in variants:
        rs = [r for r in rows if r["variant"] == variant]
        line = None
        for r in rs:
            line, = ax.plot(r["walked"], r["marks"], "o", markersize=3, alpha=0.6,
                            color=line.get_color() if line else None, label=None if line else variant)
    ax.set_xlabel("пройдено за еталоном, м")
    ax.set_ylabel("похибка в мітці (курс за першою прямою), м")
    ax.set_yscale("log")
    ax.set_title(name if len(name) < 60 else name[:57] + "…")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = folder / f"growth_{min(r['path'].parent.name for r in rows)}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\nГрафік росту похибки: {out}")


def scenario(path: Path) -> str:
    route = load_route(path)
    name = "-".join(map(str, route["stops"]))
    return f"{name} ×{route['laps']} кола" if "laps" in route else name


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Variant × scenario table on the reference routes")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--nav", nargs="+", default=VARIANTS, help="variants, nav[@ahrs]")
    parser.add_argument("--ahrs", default=None, help=f"AHRS for variants without '@' (default: {DEFAULT_AHRS})")
    args = parser.parse_args()

    variants = [v if "@" in v or not args.ahrs else f"{v}@{args.ahrs}" for v in args.nav]
    paths = sorted(p for p in args.folder.rglob("*foot*.csv")
                   if (p.parent / "route.json").exists() and not p.stem.endswith(("_mag", "_temp", "_battery")))
    if not paths:
        raise SystemExit(f"{args.folder}: немає записів стоп із route.json поруч")
    with Pool() as pool:
        results = pool.map(replay, [(path, variant) for path in paths for variant in variants])

    for name in sorted({scenario(path) for path in paths}):
        rows = [r for r in results if scenario(r["path"]) == name]
        count = len({r["path"] for r in rows})
        print(f"\n### {name} ({count} записів стоп)\n")
        print("| Варіант | Мітки (курс за першою прямою): середня / найбільша, м | Масштаб | Кінець, м (%) "
              "| Відстань / еталон | Висота, см/крок | Поворот, ° |")
        print("|---|---|---|---|---|---|---|")
        for variant in variants:
            rs = [r for r in rows if r["variant"] == variant]
            marks = np.concatenate([r["marks"] for r in rs])
            scales = [r["scale"] for r in rs if not np.isnan(r["scale"])]
            scale_text = f"{np.mean(scales):.3f}" if scales else "—"
            turns = ", ".join(f"{r['turn']:+.0f}" for r in rs)
            print(f"| `{variant}` | {mean_max(marks)} | {scale_text} "
                  f"| {np.mean([r['end'] for r in rs]):.2f} ({np.mean([r['end_pct'] for r in rs]):.1f} %) "
                  f"| {np.mean([r['ratio'] for r in rs]):.3f} | {np.mean([r['height'] for r in rs]):+.1f} | {turns} |")
        bad = sorted({f"{r['path'].parent.name}/{r['path'].name} `{r['variant']}` ({r['compared']})"
                      for r in rows if not r["stops_ok"]})
        if bad:
            print("\nКількість зупинок не збіглася з route.json (зайві й пропущені не в похибках):\n")
            print("\n".join(f"- {line}" for line in bad))
        if any(len(r["walked"]) > 1 for r in rows):
            growth_plot(args.folder, name, rows, variants)
    reference_check(results)


if __name__ == "__main__":
    main()
