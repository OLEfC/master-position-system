#!/usr/bin/env python3
"""Orientation check app: live 3D model of the sensor and roll / pitch / yaw.

Run from pc/:
    python -m orientation
    python -m orientation --ahrs mahony9 --param ki=0.05
    python -m orientation --profile left_foot --ahrs gyro --use accel gyro

The processing runs here; the window is a separate process that gets every
sample through a queue, so drawing never delays the sensor data. Closing the
window stops the app.
"""

import argparse
import asyncio
import multiprocessing
import queue
import sys

from calibration import Calibrator
from common.profile import check_profile, load_profile
from orientation import make_pipeline, parse_params
from orientation.view import run_view
from sensor.source import BANDWIDTH_HZ, RATE_HZ, WT9011Source

SHOWN_EVENTS = {"connected", "not_found", "disconnected", "error"}


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in SHOWN_EVENTS:
        print(f"[{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


async def run(args: argparse.Namespace) -> None:
    profile = load_profile(args.profile)
    check_profile(profile, args.use, RATE_HZ, BANDWIDTH_HZ)
    correct = Calibrator(profile, use=args.use)
    ahrs = make_pipeline(args.ahrs, profile, parse_params(args.param))

    context = multiprocessing.get_context("spawn")
    samples = context.Queue(maxsize=2000)
    title = f"{profile['name']} — {args.ahrs} {' '.join(args.param)}".strip()
    viewer = context.Process(target=run_view, args=(samples, title, args.window), daemon=True)
    viewer.start()

    print(f"Підключаюсь до {profile['name']} ({profile['address']}), до хвилини...")
    async with WT9011Source(profile["name"], profile["address"], clock_k=profile["clock"]["k"],
                            on_event=print_event) as source:

        async def process() -> None:
            async for s in source:
                try:
                    samples.put_nowait(ahrs(correct(s)))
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
                samples.put(None)
                viewer.join(timeout=2)
            # Samples nobody will read are still buffered in the queue; without
            # this the program would wait for them forever when it exits.
            samples.cancel_join_thread()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live orientation check of one sensor")
    parser.add_argument("--profile", default="right_foot", help="profile name in profiles/ (default: right_foot)")
    parser.add_argument("--ahrs", default="complementary9",
                        help="algorithm spec, e.g. mahony9+zaru+gate:heading_only=1 (orientation/__init__.py; default: complementary9)")
    parser.add_argument("--use", nargs="*", default=["accel", "gyro", "mag"], choices=["accel", "gyro", "mag"],
                        help="calibration corrections to apply (default: all)")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="algorithm parameter, e.g. --param tau_mag=10 --param ki=0.05")
    parser.add_argument("--window", type=float, default=30.0, help="seconds shown on the angle plot (default: 30)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nЗупинено.")


if __name__ == "__main__":
    main()
