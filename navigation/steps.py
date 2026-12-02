#!/usr/bin/env python3
"""Walk through a recording step by step: both feet on one top view.

    python -m navigation.steps recordings/multi/<date_time>/*foot*.csv
    python -m navigation.steps recordings/walk/walk2_circle.csv --profile torso

←/→ — previous / next step of either foot, Home / End — start / end,
space — play / pause; the slider moves to any moment. The whole path is faint,
the walked part bright, the big dot is where the foot is now and its number is
the count of its steps. The feet are put on one time line by the computer
clock of the recording (host_ns), so they move together. Every path is turned
so that its first steps point up, as in navigation.path.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from calibration import Calibrator
from common.profile import profile_for_recording
from navigation import DEFAULT_AHRS, align, make_navigator, uses_ahrs
from navigation.path import recording_files
from orientation import make_pipeline
from sensor.source import read_recording

DEFAULT_NAV = "ins+zupt+level"
PLAY_MS = 300  # between steps when playing


def walk(path: Path, nav_spec: str, ahrs_spec: str, profile_name: str | None = None) -> dict:
    """One foot: time on the computer clock (s), top-view path, steps and when they were made."""
    profile = profile_for_recording(path, profile_name)
    correct = Calibrator(profile, use=("accel", "gyro", "mag"))
    ahrs = make_pipeline(ahrs_spec, profile) if uses_ahrs(nav_spec) else None  # ekf keeps its own orientation
    nav = make_navigator(nav_spec, ahrs)
    t, p, step_at = [], [], [0]  # step_at: sample index of every placement, the start included
    for k, s in enumerate(read_recording(path, profile["name"], profile["clock"]["k"])):
        before = len(nav.steps)
        s = correct(s)
        s = nav(ahrs(s) if ahrs else s)
        t.append(s.t)
        p.append(s.p)
        if len(nav.steps) > before:
            step_at.append(k)
    with open(path) as file:
        start = int(next(csv.DictReader(file))["host_ns"]) / 1e9
    steps = np.array(nav.steps)
    feet = align(steps, steps)
    return {
        "name": profile["name"],
        "t": np.array(t) - t[0] + start,
        "xy": align(np.array(p), steps),
        "feet": feet,
        "step_at": np.array(step_at),
        "walked": np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(feet, axis=0), axis=1))]),
    }


def viewer(feet: list[dict], title: str = ""):
    """The window; returns (figure, slider) — keep the slider, or it stops working."""
    t0 = min(f["t"][0] for f in feet)
    for f in feet:
        f["t"] = f["t"] - t0
    end = max(f["t"][-1] for f in feet)
    events = np.unique(np.concatenate([f["t"][f["step_at"]] for f in feet] + [[0.0, end]]))

    for name, key in (("keymap.back", "left"), ("keymap.forward", "right"), ("keymap.home", "home")):
        if key in plt.rcParams[name]:
            plt.rcParams[name].remove(key)
    fig, ax = plt.subplots(figsize=(9, 9.5))
    fig.subplots_adjust(bottom=0.12, top=0.93)
    fig.suptitle(f"{title}\n←/→ — крок, пробіл — відтворення, Home / End — початок / кінець", fontsize=10)
    for f in feet:
        faint, = ax.plot(*f["xy"].T, linewidth=1, alpha=0.15)
        color = faint.get_color()
        f["line"], = ax.plot([], [], color=color, linewidth=1.3, label=f["name"])
        f["dots"], = ax.plot([], [], "o", color=color, markersize=4, alpha=0.6)
        f["now"], = ax.plot([], [], "o", color=color, markersize=11, markeredgecolor="black")
        f["number"] = ax.annotate("", (0, 0), textcoords="offset points", xytext=(9, 7), fontsize=11,
                                  fontweight="bold", color=color)
    ax.plot(0, 0, "k*", markersize=14, label="старт")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("м")
    ax.set_ylabel("м")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=10,
                   bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7"))
    slider = Slider(fig.add_axes([0.12, 0.04, 0.76, 0.03]), "час, с", 0.0, end, valinit=0.0)

    def show(now: float) -> None:
        lines = [f"{now:6.1f} с"]
        for f in feet:
            i = max(int(np.searchsorted(f["t"], now, side="right")) - 1, 0)
            n = max(int(np.searchsorted(f["t"][f["step_at"]], now, side="right")) - 1, 0)
            f["line"].set_data(*f["xy"][: i + 1].T)
            f["dots"].set_data(*f["feet"][1 : n + 1].T)
            f["now"].set_data([f["xy"][i, 0]], [f["xy"][i, 1]])
            f["number"].xy = tuple(f["xy"][i])
            f["number"].set_text(str(n))
            lines.append(f"{f['name']:11s} крок {n:3d} з {len(f['feet']) - 1}, пройдено {f['walked'][n]:5.1f} м")
        info.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    def next_step() -> bool:
        k = int(np.searchsorted(events, slider.val + 1e-6))
        if k >= len(events):
            return False
        slider.set_val(events[k])
        return True

    def previous_step() -> None:
        slider.set_val(events[max(int(np.searchsorted(events, slider.val - 1e-6)) - 1, 0)])

    timer = fig.canvas.new_timer(interval=PLAY_MS)
    playing = [False]

    def tick() -> None:
        if not next_step():
            timer.stop()
            playing[0] = False

    timer.add_callback(tick)

    def on_key(event) -> None:
        if event.key == "right":
            next_step()
        elif event.key == "left":
            previous_step()
        elif event.key == "home":
            slider.set_val(0.0)
        elif event.key == "end":
            slider.set_val(end)
        elif event.key == " ":
            playing[0] = not playing[0]
            if playing[0]:
                timer.start()
            else:
                timer.stop()

    slider.on_changed(show)
    fig.canvas.mpl_connect("key_press_event", on_key)
    show(0.0)
    return fig, slider


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk through a recording step by step")
    parser.add_argument("csv", nargs="+", help="recordings; patterns like *foot*.csv are allowed")
    parser.add_argument("--nav", default=DEFAULT_NAV, help=f"navigation variant (default: {DEFAULT_NAV})")
    parser.add_argument("--ahrs", default=DEFAULT_AHRS, help=f"orientation (default: {DEFAULT_AHRS})")
    parser.add_argument("--profile", default=None,
                        help="profile name (default: by the sensor address in the file name)")
    args = parser.parse_args()

    paths = recording_files(args.csv)
    print("Рахую траєкторії...")
    feet = [walk(path, args.nav, args.ahrs, args.profile) for path in paths]
    for f in feet:
        print(f"  {f['name']}: кроків {len(f['feet']) - 1}, пройдено {f['walked'][-1]:.1f} м")
    fig, slider = viewer(feet, f"{paths[0].parent.name}: {args.nav}, орієнтація {args.ahrs}")
    plt.show()


if __name__ == "__main__":
    main()
