#!/usr/bin/env python3
"""The walked path of recordings: top view with numbered steps.

    python -m navigation.path recordings/multi/<date_time>/*foot*.csv --together
    python -m navigation.path recordings/walk/walk2_circle.csv --profile torso
    python -m navigation.path recordings/walk/*.csv --profile torso --nav ins+zupt --ahrs complementary6+zaru:adaptive=1

One panel per recording, or with --together all on one panel, each in its
own colour (both feet of one sensor.multi session); every path is turned so
that its first steps point up. The profile is found by the sensor address in
the file name; older recordings have none and need --profile. Saves
<name>_path.png (one recording) or path.png next to the first one and opens
it. draw_path is the same drawing the live window uses.
"""

import argparse
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calibration import Calibrator
from calibration.plots import open_file
from common.profile import profile_for_recording
from navigation import DEFAULT_AHRS, align
from navigation.replay import run
from sensor.source import read_recording

DEFAULT_NAV = "ins+zupt+level"


def recording_files(patterns: list[str]) -> list[Path]:
    """Recordings named on the command line, without the _mag/_temp/_battery
    files. Patterns like *foot*.csv are expanded here: PowerShell does not."""
    paths = []
    for pattern in patterns:
        paths += [Path(p) for p in (sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern])]
    paths = [p for p in paths if not p.stem.endswith(("_mag", "_temp", "_battery"))]
    if not paths:
        raise SystemExit(f"Не знайдено записів: {' '.join(patterns)}")
    return paths


def draw_path(ax, positions: np.ndarray, steps: np.ndarray, distance: float, title: str = "",
              end_label: str = "кінець", name: str = "") -> np.ndarray:
    """Path (N, 3) and the foot placements (steps[0] is the start), turned so that
    the first steps point up. Returns the drawn path (N, 2).

    Without name: blue path, counters in the corner. With name several paths
    share one panel (both feet): each its own colour, counters in the legend."""
    xy, feet = align(positions, steps), align(steps, steps)
    end = xy[-1]
    error = float(np.linalg.norm(end))
    counters = f"кроків: {len(steps) - 1}, пройдено: {distance:.1f} м, від старту: {error:.2f} м"
    line, = ax.plot(xy[:, 0], xy[:, 1], color=None if name else "tab:blue", linewidth=1,
                    label=f"{name} — {counters}" if name else None)
    color = line.get_color()
    ax.plot(feet[1:, 0], feet[1:, 1], "o", color=color, markersize=5)
    for k, (x, y) in enumerate(feet[1:], 1):
        ax.annotate(str(k), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8, color="0.3")
    end_color = color if name else "tab:red"
    ax.plot(*end, "x", color=end_color, markersize=10, markeredgewidth=2, label=None if name else end_label)
    ax.plot([0, end[0]], [0, end[1]], "--", color=end_color, linewidth=1)
    if "старт" not in ax.get_legend_handles_labels()[1]:
        ax.plot(0, 0, "k*", markersize=14, label="старт")
    if not name:
        ax.text(0.02, 0.98, counters.replace(", ", "\n"), transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7"))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("м")
    ax.set_ylabel("м")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    if title:
        ax.set_title(title)
    return xy


def main() -> None:
    parser = argparse.ArgumentParser(description="Walked path of recordings: top view with numbered steps")
    parser.add_argument("csv", nargs="+", help="recordings; patterns like *foot*.csv are allowed")
    parser.add_argument("--nav", default=DEFAULT_NAV, help=f"navigation variant (default: {DEFAULT_NAV})")
    parser.add_argument("--ahrs", default=DEFAULT_AHRS, help=f"orientation (default: {DEFAULT_AHRS})")
    parser.add_argument("--profile", default=None,
                        help="profile name (default: by the sensor address in the file name)")
    parser.add_argument("--together", action="store_true", help="all recordings on one panel (both feet)")
    args = parser.parse_args()

    paths = recording_files(args.csv)
    together = args.together and len(paths) > 1
    panels = 1 if together else len(paths)
    fig, axes = plt.subplots(1, panels, figsize=(9 if together else 7 * panels, 9 if together else 7), squeeze=False)
    for k, path in enumerate(paths):
        ax = axes[0][0 if together else k]
        profile = profile_for_recording(path, args.profile)
        correct = Calibrator(profile, use=("accel", "gyro", "mag"))
        samples = [correct(s) for s in read_recording(path, profile["name"], profile["clock"]["k"])]
        nav, _, _, p, _ = run(args.nav, samples, args.ahrs, profile)
        if together:
            draw_path(ax, p, np.array(nav.steps), nav.distance, path.parent.name, name=profile["name"])
        else:
            draw_path(ax, p, np.array(nav.steps), nav.distance, f"{path.stem} ({profile['name']})")
        print(f"{path.name} ({profile['name']}): кроків {len(nav.steps) - 1}, пройдено {nav.distance:.1f} м, "
              f"від старту {np.linalg.norm(p[-1, :2]):.2f} м")
    fig.suptitle(f"{args.nav}, орієнтація {args.ahrs}; перші кроки — угору")
    fig.tight_layout()
    out = paths[0].with_name(paths[0].stem + "_path.png" if len(paths) == 1 else "path.png")
    fig.savefig(out, dpi=110)
    print(f"Малюнок: {out}")
    open_file(out)


if __name__ == "__main__":
    main()
