#!/usr/bin/env python3
"""Live foot trajectory: top view of the path, steps and counters.

Run from pc/:
    python -m navigation
    python -m navigation --nav ins+zupt --ahrs complementary6+zaru:adaptive=1
    python -m navigation --nav ekf+zaru        # Kalman filter: no AHRS, --ahrs is not used

Stand still on the start mark for 10 s, then walk; back on the mark the
distance from the start is the error. R (К) in the window sets the position
back to zero. The raw data of the session are saved to
recordings/walk/live_<date_time>_<profile>_<address>.csv, so the session can be replayed with
`python -m navigation.replay` or drawn with `python -m navigation.path`.
Closing the window stops the app.
"""

import argparse
import asyncio
import datetime
import multiprocessing
import queue
import sys
from pathlib import Path

import numpy as np

from calibration import Calibrator
from common.profile import check_profile, load_profile
from navigation import DEFAULT_AHRS, make_navigator, uses_ahrs
from navigation.view import run_view
from orientation import make_pipeline
from sensor.read import CsvWriter, keep_awake
from sensor.source import BANDWIDTH_HZ, RATE_HZ, WT9011Source

DEFAULT_NAV = "ins+zupt+level"
RECORDINGS = Path(__file__).resolve().parent.parent / "recordings" / "walk"
SHOWN_EVENTS = {"connected", "not_found", "disconnected", "error"}
USE = ("accel", "gyro", "mag")


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in SHOWN_EVENTS:
        print(f"[{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


async def run(args: argparse.Namespace) -> None:
    profile = load_profile(args.profile)
    check_profile(profile, USE, RATE_HZ, BANDWIDTH_HZ)
    correct = Calibrator(profile, use=USE)
    ahrs = make_pipeline(args.ahrs, profile) if uses_ahrs(args.nav) else None  # ekf keeps its own orientation
    nav = make_navigator(args.nav, ahrs)
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    address = profile["address"].replace(":", "")
    path = RECORDINGS / f"live_{datetime.datetime.now():%Y%m%d_%H%M%S}_{profile['name']}_{address}.csv"
    writer = CsvWriter(path)

    context = multiprocessing.get_context("spawn")
    updates = context.Queue(maxsize=2000)
    viewer = context.Process(target=run_view, args=(updates, f"{profile['name']} — {args.nav}" + (f", {args.ahrs}" if ahrs else "")),
                             daemon=True)
    viewer.start()

    print(f"Підключаюсь до {profile['name']} ({profile['address']}), до хвилини...")
    try:
        async with WT9011Source(profile["name"], profile["address"], clock_k=profile["clock"]["k"],
                                on_event=print_event) as source:
            driver = source.driver
            on_sample, on_auxiliary = driver.on_sample, driver.on_auxiliary
            driver.on_sample = lambda s: (writer.add_sample(s), on_sample(s))
            driver.on_auxiliary = lambda s: (writer.add_auxiliary(s), on_auxiliary(s))

            async def process() -> None:
                async for s in source:
                    s = correct(s)
                    s = nav(ahrs(s) if ahrs else s)
                    try:
                        updates.put_nowait((s.t, s.p, len(nav.steps) - 1, nav.distance, nav.steps[-1]))
                    except queue.Full:
                        pass  # the window is behind: it skips a sample, the processing goes on

            task = asyncio.create_task(process())
            loop = asyncio.get_running_loop()
            last_stats = loop.time()
            try:
                while not task.done() and viewer.is_alive():
                    await asyncio.sleep(0.5)
                    now = loop.time()
                    if source.last is not None and now - last_stats >= 10:
                        print(source.stats_line(now - last_stats), flush=True)
                        last_stats = now
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if viewer.is_alive():
                    updates.put(None)
                    viewer.join(timeout=2)
                # Items nobody will read are still buffered in the queue; without
                # this the program would wait for them forever when it exits.
                updates.cancel_join_thread()
    finally:
        writer.close()
    print(f"Кроків {len(nav.steps) - 1}, пройдено {nav.distance:.1f} м, від старту {np.linalg.norm(nav.p[:2]):.2f} м")
    print(f"Запис: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live foot trajectory of one sensor")
    parser.add_argument("--profile", default="right_foot", help="profile name in profiles/ (default: right_foot)")
    parser.add_argument("--nav", default=DEFAULT_NAV, help=f"navigation spec (navigation/__init__.py; default: {DEFAULT_NAV})")
    parser.add_argument("--ahrs", default=DEFAULT_AHRS, help=f"orientation spec (default: {DEFAULT_AHRS})")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    keep_awake()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nЗупинено.")


if __name__ == "__main__":
    main()
