#!/usr/bin/env python3
"""Foot trajectory from a recording, several navigation variants at once.

    python -m navigation.replay recordings/walk/rec.csv
    python -m navigation.replay rec.csv --nav ins ins+zupt ins+zupt+level:level_tau=0.2 --ahrs mahony6+zaru
    python -m navigation.replay recordings/walk/walk1_back.csv --profile torso

The recording is made with `sensor.multi`, `python -m navigation` or
`sensor.read --csv`. The profile is found by the sensor address in the file
name; older recordings have none and need --profile. Stand still
on the start mark for ~10 s, walk, come back to the mark and stand still again:
the distance of the end point from the start is the error. All variants get
the same samples and each its own copy of the same AHRS (+level changes the
AHRS state). Prints the steps, the
walked distance, the end error and the total turn of the foot, saves the plot
next to the file (<name>_nav.png): top view, height, |ω| with the stance phases.

With route.json in the folder of the recording (a T3 scenario, see
navigation/errors.py) it also prints the errors at the marks, and the top
view is drawn in the room, with the marks.
"""

import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calibration import Calibrator
from common.profile import profile_for_recording
from navigation import DEFAULT_AHRS, align, make_navigator, uses_ahrs
from navigation.errors import STOP_S, load_route, route_errors, total_turn, turn
from orientation import make_pipeline
from sensor.source import read_recording

DEFAULT_NAV = ["ins", "ins+zupt", "ins+zupt+level", "ins+zupt+level+shoe+dedrift"]


def run(spec: str, samples, ahrs_spec: str, profile: dict) -> tuple:
    """The navigator and its stance, velocity, position and orientation for every sample
    (ekf keeps its own orientation: the AHRS is not used)."""
    if not uses_ahrs(spec):
        nav = make_navigator(spec)
        out = [nav(copy.copy(s)) for s in samples]
        return (nav, np.array([s.stance for s in out]), np.array([s.v for s in out]), np.array([s.p for s in out]),
                np.array([s.q for s in out]))
    ahrs = make_pipeline(ahrs_spec, profile)
    nav = make_navigator(spec, ahrs)
    out = [nav(ahrs(copy.copy(s))) for s in samples]
    return (nav, np.array([s.stance for s in out]), np.array([s.v for s in out]), np.array([s.p for s in out]),
            np.array([s.q for s in out]))


def stop_table(csv_path: Path, route: dict, t: np.ndarray, results: dict) -> None:
    """Error at every stop with its time and walked distance; with 3 or more stops
    also the plot error ~ walked distance (<name>_marks.png): how the error grows."""
    if not results:
        return
    found = {spec: route_errors(route, t, stance, p) for spec, (nav, stance, v, p, q) in results.items()}
    first = next(iter(found.values()))
    width = max(len(spec) for spec in found) + 2
    # every variant by the route stop: a variant may have left out an extra or a missed stop
    by_stop = {spec: {r: k for k, (_, r) in enumerate(f["pairs"])} for spec, f in found.items()}
    print(f"\nПохибка в кожній зупинці, м (час і пройдене — за {next(iter(found))}):")
    print(f"{'мітка':>6s} {'час, с':>8s} {'пройдено, м':>12s} " + " ".join(f"{spec:>{width}s}" for spec in found))
    for r, mark in enumerate(route["stops"]):
        k = by_stop[next(iter(found))].get(r)
        when = f"{first['progress'][k, 0]:8.0f} {first['progress'][k, 1]:12.1f}" if k is not None else f"{'—':>8s} {'—':>12s}"
        cells = " ".join(f"{f['errors'][by_stop[spec][r]]:>{width}.2f}" if r in by_stop[spec] else f"{'—':>{width}s}"
                         for spec, f in found.items())
        print(f"{mark:>6} {when} {cells}")
    if len(first["errors"]) < 3:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for spec, f in found.items():
        ax.plot(f["progress"][:, 1], f["errors"], "o-", label=spec)
    ax.set_xlabel("пройдено, м")
    ax.set_ylabel("похибка в мітці, м")
    ax.set_title(f"{csv_path.name}: похибка в зупинках")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = csv_path.with_name(csv_path.stem + "_marks.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Графік похибки в зупинках: {out}")


def stance_periods(stance: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], stance.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Foot trajectory from a recording")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--nav", nargs="+", default=DEFAULT_NAV, help=f"navigation variants (default: {' '.join(DEFAULT_NAV)})")
    parser.add_argument("--ahrs", default=DEFAULT_AHRS, help=f"orientation (default: {DEFAULT_AHRS})")
    parser.add_argument("--profile", default=None,
                        help="profile name (default: by the sensor address in the file name)")
    parser.add_argument("--show", action="store_true", help="also open the plot window")
    args = parser.parse_args()

    profile = profile_for_recording(args.csv, args.profile)
    samples = read_recording(args.csv, profile["name"], profile["clock"]["k"])
    correct = Calibrator(profile, use=("accel", "gyro", "mag"))
    samples = [correct(s) for s in samples]
    t = np.array([s.t for s in samples])
    t -= t[0]
    print(f"{args.csv.name}: профіль {profile['name']}, {len(samples)} вимірювань, {t[-1]:.0f} с, "
          f"орієнтація {args.ahrs}")

    results = {spec: run(spec, samples, args.ahrs, profile) for spec in args.nav}
    width = max(28, *(len(spec) for spec in results))
    print(f"\n{'варіант':{width}s} {'кроків':>6s} {'відстань, м':>12s} {'кінець від старту, м':>21s} {'% відстані':>11s} "
          f"{'висота кінця, м':>16s} {'поворот, °':>11s}")
    for spec, (nav, stance, v, p, q) in results.items():
        end = float(np.linalg.norm(p[-1, :2]))
        share = f"{100 * end / nav.distance:11.1f}" if nav.distance > 0.5 else f"{'—':>11s}"
        print(f"{spec:{width}s} {len(nav.steps) - 1:6d} {nav.distance:12.2f} {end:21.2f} {share} {p[-1, 2]:+16.2f} "
              f"{total_turn(q, stance):+11.0f}")

    route = load_route(args.csv)
    if route is not None:
        print(f"\nМітки ({' → '.join(map(str, route['stops']))}"
              f"{', кіл: ' + str(route['laps']) if 'laps' in route else ''}), еталонна відстань {route['distance']:.2f} м:")
        print(f"{'варіант':{width}s} {'зупинок':>8s} {'похибка в мітках, м: середня':>29s} {'найбільша':>10s} "
              f"{'відстань / еталон':>18s}")
        for spec, (nav, stance, v, p, q) in results.items():
            found = route_errors(route, t, stance, p)
            errors = found["errors"][1:]  # the start is 0 by definition
            stops = f"{found['found']}/{found['expected']}"
            mean = f"{errors.mean():29.2f}" if len(errors) else f"{'—':>29s}"
            worst = f"{errors.max():10.2f}" if len(errors) else f"{'—':>10s}"
            print(f"{spec:{width}s} {stops:>8s} {mean} {worst} {nav.distance / route['distance']:18.3f}")
            if found["found"] != found["expected"]:
                print(f"  Увага: знайдено {found['found']} зупинок (опора ≥ {STOP_S} с), а в route.json — "
                      f"{found['expected']}; зіставлено за положенням {found['compared']}.")
        stop_table(args.csv, route, t, {spec: r for spec, r in results.items() if "zupt" in spec or not uses_ahrs(spec)})

    nav, stance, _, _, _ = results[args.nav[-1]]
    periods = stance_periods(stance)
    durations = [t[b - 1] - t[a] for a, b in periods]
    if durations:
        print(f"\nОпори ({args.nav[-1]}): {len(periods)}, тривалість медіана {1000 * np.median(durations):.0f} мс, "
              f"найкоротша {1000 * min(durations):.0f} мс")

    fig = plt.figure(figsize=(14, 9))
    ax_top = fig.add_subplot(1, 2, 1)
    ax_height = fig.add_subplot(3, 2, 2)
    ax_speed = fig.add_subplot(3, 2, 4, sharex=ax_height)
    ax_gyro = fig.add_subplot(3, 2, 6, sharex=ax_height)
    corrected = [spec for spec in results if "zupt" in spec] or list(results)
    limits = []
    for spec, (nav, stance, v, p, q) in results.items():
        steps = np.array(nav.steps)
        if route is not None:  # into the room: from the start mark, turned by the first leg
            found = route_errors(route, t, stance, p)
            xy = turn(p[:, :2] - found["offset"], found["angle"]) + route["start"]
            steps = turn(steps[:, :2] - found["offset"], found["angle"]) + route["start"]
        else:
            xy, steps = align(p, steps), align(steps, steps)
        line, = ax_top.plot(xy[:, 0], xy[:, 1], linewidth=1, label=spec)
        ax_top.plot(steps[:, 0], steps[:, 1], "o", markersize=3, color=line.get_color())
        ax_height.plot(t, p[:, 2], linewidth=0.8, label=spec)
        ax_speed.plot(t, np.linalg.norm(v[:, :2], axis=1), linewidth=0.8, label=spec)
        if spec in corrected:
            limits.append(xy)
    limits = np.concatenate(limits)
    margin = 0.5
    ax_top.set_xlim(limits[:, 0].min() - margin, limits[:, 0].max() + margin)
    ax_top.set_ylim(limits[:, 1].min() - margin, limits[:, 1].max() + margin)
    if route is not None:
        for number, mark in route["marks"].items():
            ax_top.plot(*mark, "ks", markersize=8, fillstyle="none")
            ax_top.annotate(str(number), mark, textcoords="offset points", xytext=(6, 6))
        ax_top.plot(*route["start"], "k*", markersize=12, label="старт")
        ax_top.set_title(f"{args.csv.name}: вид зверху, мітки кімнати")
    else:
        ax_top.plot(0, 0, "k*", markersize=12, label="старт")
        ax_top.set_title(f"{args.csv.name}: вид зверху (перші кроки — угору)")
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_xlabel("м")
    ax_top.set_ylabel("м")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(fontsize=8)

    ax_height.set_ylabel("висота, м")
    ax_speed.set_ylabel("швидкість, м/с")
    corrected_p = results[corrected[0]][3]
    ax_height.set_ylim(corrected_p[:, 2].min() - 0.2, corrected_p[:, 2].max() + 0.2)
    ax_speed.set_ylim(0, 3)
    _, stance, _, _, _ = results[args.nav[-1]]
    ax_gyro.plot(t, np.degrees([np.linalg.norm(s.gyro) for s in samples]), color="0.3", linewidth=0.6)
    for a, b in stance_periods(stance):
        ax_gyro.axvspan(t[a], t[b - 1], color="tab:green", alpha=0.3, linewidth=0)
    ax_gyro.set_ylabel("|ω|, °/с (зелене — опора)")
    ax_gyro.set_xlabel("час, с")
    for ax in (ax_height, ax_speed, ax_gyro):
        ax.grid(True, alpha=0.3)
    ax_height.legend(fontsize=8)
    fig.tight_layout()
    out = args.csv.with_name(args.csv.stem + "_nav.png")
    fig.savefig(out, dpi=110)
    print(f"Графік: {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
