#!/usr/bin/env python3
"""pps-lite pipeline: profile -> sensor -> calibration -> orientation -> navigation.

It prints the orientation once a second, and with --nav also the foot
position and steps. To see them in a window use the check apps:
    python -m orientation
    python -m navigation

Run from pc/:
    python main.py
    python main.py --profile right_foot --ahrs mahony9 --param ki=0.05
    python main.py --nav ins+zupt+level       # orientation then defaults to gyro+zaru
"""

import argparse
import asyncio
import sys

import numpy as np

from calibration import Calibrator
from common.profile import check_profile, load_profile
from common.quaternion import heading_deg, to_euler
from navigation import DEFAULT_AHRS as NAV_AHRS
from navigation import make_navigator, uses_ahrs
from orientation import make_pipeline, parse_params
from sensor.source import BANDWIDTH_HZ, RATE_HZ, WT9011Source

SHOWN_EVENTS = {"connected", "not_found", "disconnected", "error"}


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in SHOWN_EVENTS:
        print(f"[{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


def angles_line(s) -> str:
    roll, pitch, yaw = np.degrees(to_euler(s.q))
    return f"t={s.t:8.1f} с  roll {roll:+7.2f}°  pitch {pitch:+7.2f}°  yaw {yaw:+7.2f}°  курс осі Y {heading_deg(s.q):5.1f}°"


async def run(args: argparse.Namespace) -> None:
    profile = load_profile(args.profile)
    check_profile(profile, args.use, RATE_HZ, BANDWIDTH_HZ)
    correct = Calibrator(profile, use=args.use)
    ahrs = make_pipeline(args.ahrs, profile, parse_params(args.param))
    nav = make_navigator(args.nav, ahrs) if args.nav else None

    print(f"Підключаюсь до {profile['name']} ({profile['address']}), до хвилини...")
    async with WT9011Source(profile["name"], profile["address"], clock_k=profile["clock"]["k"],
                            on_event=print_event) as source:
        loop = asyncio.get_running_loop()
        last_angles = last_stats = loop.time()
        async for s in source:
            s = correct(s)
            if nav and not uses_ahrs(args.nav):
                s = nav(s)  # ekf keeps its own orientation
            else:
                s = ahrs(s)
                if nav:
                    s = nav(s)
            now = loop.time()
            if now - last_angles >= 1:
                print(angles_line(s), flush=True)
                if nav:
                    print(f"           кроків {len(nav.steps) - 1}, пройдено {nav.distance:.1f} м, "
                          f"від старту {np.linalg.norm(s.p[:2]):.2f} м, висота {s.p[2]:+.2f} м", flush=True)
                last_angles = now
            if now - last_stats >= 10:
                print(source.stats_line(now - last_stats), flush=True)
                last_stats = now


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="pps-lite pipeline for one sensor")
    parser.add_argument("--profile", default="right_foot", help="profile name in profiles/ (default: right_foot)")
    parser.add_argument("--ahrs", default=None,
                        help="algorithm spec, e.g. mahony9+zaru+gate:heading_only=1 (orientation/__init__.py; "
                             f"default: complementary9, with --nav {NAV_AHRS})")
    parser.add_argument("--use", nargs="*", default=["accel", "gyro", "mag"], choices=["accel", "gyro", "mag"],
                        help="calibration corrections to apply (default: all)")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="algorithm parameter, e.g. --param tau_mag=10 --param ki=0.05")
    parser.add_argument("--nav", default=None,
                        help="navigation spec, e.g. ins+zupt+level (navigation/__init__.py; default: off)")
    args = parser.parse_args()
    if args.ahrs is None:
        args.ahrs = NAV_AHRS if args.nav else "complementary9"
    return args


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nЗупинено.")


if __name__ == "__main__":
    main()
