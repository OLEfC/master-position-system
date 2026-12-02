#!/usr/bin/env python3
"""Live position of the person from both feet and the torso (iteration 3).

Run from pc/:
    python -m navigation.live                          # ekf+range+torso: three sensors
    python -m navigation.live --variant ekf+range      # only the feet: two sensors
    python -m navigation.live --replay recordings/multi/20261110_230447 --speed 4   # a recording, as if live

The sensors of the profiles right_foot, left_foot (and torso) are connected
one after another (Windows connects BLE devices one at a time); when all are
connected, every sample goes, as it arrives, to the same Fusion that
`python -m navigation.fusion` uses on recordings (navigation/fusion.py).

Start: stand still on the mark ~10 s after "Усі підключені", then walk the
first steps straight: the left foot is put into the frame of the right one by
the first 3 steps, only then the feet are fused and the middle is drawn.

The window (a separate process, as in python -m navigation) shows both feet,
the middle between them (the position of the person) and the counters;
R (К) sets the start to the current middle. The raw data go to
recordings/multi/<date_time>/<profile>_<address>.csv, as from sensor.multi, so
the session can be replayed with `python -m navigation.fusion <folder>`.

--replay plays a recorded session in the same window — to check the window
without the sensors, or to show it when Bluetooth fails.
"""

import argparse
import asyncio
import contextlib
import copy
import datetime
import multiprocessing
import queue
import sys
import time
from pathlib import Path
from queue import Empty

import matplotlib.pyplot as plt
import numpy as np

from calibration import Calibrator
from common.profile import check_profile, load_profile
from navigation.fusion import ROLES, Fusion, load_session, turn2
from sensor.read import CsvWriter, keep_awake
from sensor.source import BANDWIDTH_HZ, RATE_HZ, WT9011Source

DEFAULT_VARIANT = "ekf+range+torso"
RECORDINGS = Path(__file__).resolve().parent.parent / "recordings" / "multi"
USE = ("accel", "gyro", "mag")
SEND_EVERY = 4        # every 4th sample of a foot goes to the window (50 Hz) — and every landing
START_STILL_S = 10
MIN_HALF_SPAN_M = 2
RESET_KEYS = ("r", "к", "R", "К")
COLORS = {"right_foot": "tab:orange", "left_foot": "tab:blue"}


class Feeder:
    """Gives every sample to the fusion and tells the window what changed."""

    def __init__(self, fusion: Fusion, updates) -> None:
        self.fusion = fusion
        self.updates = updates
        self.count = {role: 0 for role in ROLES[:2]}
        self.aligned_sent = False

    def __call__(self, role: str, s) -> None:
        landed = self.fusion(role, s)
        if role == "torso":
            return
        self.count[role] += 1
        if self.fusion.aligned and not self.aligned_sent:
            left = self.fusion.feet["left_foot"]
            self.put(("align", left.angle, left.offset.copy(), self.fusion.forward.copy(), self.fusion.north()), wait=True)
            self.aligned_sent = True
        if landed or self.count[role] % SEND_EVERY == 0:
            foot = self.fusion.feet[role]
            # the window turns what it got before "align" itself: until then each foot in its own frame
            # (+mag turns the left foot first by the steps, then by the compasses)
            xy = foot.common(foot.nav.p) if self.aligned_sent else foot.nav.p[:2].copy()
            self.put(("pos", role, s.t, xy, landed, self.fusion.middle(), self.counters()))

    def counters(self) -> dict:
        feet = self.fusion.feet
        return {"steps": {role: len(foot.nav.steps) - 1 for role, foot in feet.items()},
                "distance": {role: foot.nav.distance for role, foot in feet.items()},
                "range": self.fusion.range_updates, "heading": self.fusion.heading_updates,
                "straight": self.fusion.hold_updates, "parallel": self.fusion.parallel_updates}

    def put(self, item: tuple, wait: bool = False) -> None:
        if self.updates is None:
            return
        try:
            self.updates.put(item, timeout=1) if wait else self.updates.put_nowait(item)
        except queue.Full:
            pass  # the window is behind: it skips a position, the fusion goes on


class FusionView:
    """Both feet, the middle and the counters; runs in its own process."""

    def __init__(self, title: str) -> None:
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 8.5), num=title)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.text = self.fig.suptitle("Підключення...", fontsize=10)
        self.paths = {role: [] for role in ROLES[:2]}
        self.steps = {role: [] for role in ROLES[:2]}
        self.middle: list[np.ndarray] = []
        self.display = 0.0              # turn so that north (or the first steps) points up
        self.north_up = False
        self.origin: np.ndarray | None = None
        self.t0: float | None = None
        self.t = 0.0
        self.counters: dict | None = None
        self.aligned = False
        plt.show(block=False)

    def is_open(self) -> bool:
        return plt.fignum_exists(self.fig.number)

    def add(self, item: tuple) -> None:
        if item[0] == "align":
            _, angle, offset, forward, north = item
            turn = turn2(angle)
            self.paths["left_foot"] = [turn @ p + offset for p in self.paths["left_foot"]]
            self.steps["left_foot"] = [turn @ p + offset for p in self.steps["left_foot"]]
            # north up with the compass of the feet (+mag), else the first steps up
            self.north_up = north is not None
            self.display = north if self.north_up else np.pi / 2 - np.arctan2(forward[1], forward[0])
            self.aligned = True
            return
        _, role, t, xy, landed, middle, counters = item
        if self.t0 is None:
            self.t0 = t
        self.t = t
        self.paths[role].append(xy)
        if landed:
            self.steps[role].append(xy)
        if middle is not None:
            self.middle.append(middle)
            if self.origin is None:
                self.origin = (self.paths["right_foot"][0] + self.paths["left_foot"][0]) / 2
        self.counters = counters

    def on_key(self, event) -> None:
        if event.key in RESET_KEYS and self.middle:
            self.origin = self.middle[-1].copy()
            for role in ROLES[:2]:
                self.paths[role] = self.paths[role][-1:]
                self.steps[role] = []
            self.middle = self.middle[-1:]

    def draw(self) -> None:
        if self.counters is None:
            return
        turn = turn2(self.display)
        origin = self.origin if self.origin is not None else np.zeros(2)
        shown = []
        self.ax.cla()
        for role in ROLES[:2]:
            if not self.paths[role]:
                continue
            xy = (np.array(self.paths[role]) - origin) @ turn.T
            shown.append(xy)
            self.ax.plot(xy[:, 0], xy[:, 1], color=COLORS[role], linewidth=1, label=role)
            self.ax.plot(*xy[-1], "o", color=COLORS[role], markersize=8)
            if self.steps[role]:
                feet = (np.array(self.steps[role]) - origin) @ turn.T
                self.ax.plot(feet[:, 0], feet[:, 1], ".", color=COLORS[role], markersize=6)
        if self.middle:
            xy = (np.array(self.middle) - origin) @ turn.T
            shown.append(xy)
            self.ax.plot(xy[:, 0], xy[:, 1], color="k", linewidth=1.5, label="людина (середина)")
            self.ax.plot(*xy[-1], "kX", markersize=10)
        self.ax.plot(0, 0, "k*", markersize=14, label="старт")
        xy = np.concatenate(shown + [np.zeros((1, 2))])
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
        half = max(MIN_HALF_SPAN_M, *(xy.max(axis=0) - xy.min(axis=0)) / 2 + 0.5)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlim(center[0] - half, center[0] + half)
        self.ax.set_ylim(center[1] - half, center[1] + half)
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc="lower right", fontsize=8)
        self.ax.set_xlabel("схід, м" if self.north_up else "м")
        self.ax.set_ylabel("північ, м (компас стоп)" if self.north_up else "м (угору — перші кроки)")
        self.text.set_text(self.status())
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def status(self) -> str:
        c = self.counters
        feet = "   ".join(f"{role}: {c['steps'][role]} кроків, {c['distance'][role]:.1f} м" for role in ROLES[:2])
        wait = START_STILL_S - (self.t - self.t0)
        if wait > 0:
            first = f"Стійте на мітці нерухомо ще {wait:.0f} с"
        elif not self.aligned:
            first = ("Ідіть: перші кроки — прямо (за ними стопи зводяться в одну систему; "
                     "з компасом стоп — ~30 кроків, потім північ угорі)")
        else:
            away = float(np.linalg.norm(self.middle[-1] - self.origin)) if self.middle else 0.0
            first = (f"Людина від старту: {away:.2f} м   поправок: відстань {c['range']}, пряма {c['straight']}, "
                     f"паралельно {c['parallel']}, пояс {c['heading']}   R (К) — старт тут")
        return f"{first}\n{feet}"


def run_view(updates, title: str) -> None:
    """Process entry point: show the items from `updates` until the window is closed or None arrives."""
    view = FusionView(title)
    try:
        while view.is_open():
            while True:
                try:
                    item = updates.get_nowait()
                except Empty:
                    break
                if item is None:
                    return
                view.add(item)
            view.draw()
            plt.pause(0.1)
    except KeyboardInterrupt:
        pass


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in ("connected", "not_found", "disconnected", "error"):
        print(f"[{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


def summary_line(feeder: Feeder) -> str:
    c = feeder.counters()
    middle = feeder.fusion.middle()
    start = None
    if middle is not None:
        right, left = feeder.fusion.feet["right_foot"], feeder.fusion.feet["left_foot"]
        start = (right.common(right.nav.steps[0]) + left.common(left.nav.steps[0])) / 2
    away = f"{np.linalg.norm(middle - start):.2f} м" if middle is not None else "—"
    return (" | ".join(f"{role}: {c['steps'][role]} кроків, {c['distance'][role]:.1f} м" for role in ROLES[:2])
            + f" | людина від старту {away} | поправок: відстань {c['range']}, пряма {c['straight']}, "
              f"паралельно {c['parallel']}, пояс {c['heading']}")


async def live(args: argparse.Namespace, updates, viewer) -> None:
    roles = list(ROLES[:2]) + (["torso"] if "torso" in args.variant else [])
    profiles = {role: load_profile(role) for role in roles}
    for profile in profiles.values():
        check_profile(profile, USE, RATE_HZ, BANDWIDTH_HZ)
    correct = {role: Calibrator(profiles[role], use=USE) for role in roles}
    feeder = Feeder(Fusion(args.variant, profiles, keep=False), updates)
    folder = RECORDINGS / f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    lock = asyncio.Lock()
    sources = {role: WT9011Source(role, profiles[role]["address"], clock_k=profiles[role]["clock"]["k"],
                                  on_event=print_event, connect_lock=lock) for role in roles}
    writers = {role: CsvWriter(folder / f"{role}_{profiles[role]['address'].replace(':', '')}.csv") for role in roles}
    print(f"Підключаю {', '.join(roles)} по черзі — до кількох хвилин...", flush=True)
    try:
        async with contextlib.AsyncExitStack() as stack:
            for role, source in sources.items():
                driver, writer = source.driver, writers[role]
                on_sample, on_auxiliary = driver.on_sample, driver.on_auxiliary
                driver.on_sample = lambda s, w=writer, f=on_sample: (w.add_sample(s), f(s))
                driver.on_auxiliary = lambda s, w=writer, f=on_auxiliary: (w.add_auxiliary(s), f(s))
                await stack.enter_async_context(source)
            await asyncio.wait_for(asyncio.gather(*(s.driver.first_recording.wait() for s in sources.values())),
                                   timeout=120 * len(sources))
            for source in sources.values():
                source.clear()  # all start together, from now
            print("Усі підключені. Стійте на мітці 10 с, потім ідіть — перші кроки прямо.", flush=True)

            async def consume(role: str, source: WT9011Source) -> None:
                async for s in source:
                    s.t += source.pc_start  # every sensor counts from its own first sample: put them on one clock
                    if s.restart and feeder.count.get(role, 1):
                        print(f"Увага: {role} перепідключився — його орієнтація почалася заново.", flush=True)
                    feeder(role, correct[role](s))

            tasks = [asyncio.create_task(consume(role, source)) for role, source in sources.items()]
            loop = asyncio.get_running_loop()
            last_stats = last_line = loop.time()
            try:
                while all(not task.done() for task in tasks) and (viewer is None or viewer.is_alive()):
                    await asyncio.sleep(0.5)
                    now = loop.time()
                    if viewer is None and now - last_line >= 1:
                        print(summary_line(feeder), flush=True)
                        last_line = now
                    if now - last_stats >= 10:
                        for source in sources.values():
                            print(source.stats_line(now - last_stats), flush=True)
                        last_stats = now
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.TimeoutError:
        missing = [role for role, s in sources.items() if not s.driver.first_recording.is_set()]
        print(f"Не підключились: {', '.join(missing)}")
    finally:
        for writer in writers.values():
            writer.close()
    print(summary_line(feeder))
    print(f"Запис: {folder}")


async def replay(args: argparse.Namespace, updates, viewer) -> None:
    session = load_session(args.replay)
    profiles = {role: profile for role, (_, profile, _) in session.items()}
    feeder = Feeder(Fusion(args.variant, profiles, keep=False), updates)
    events = sorted(((s.t, k, role, s) for role, (_, _, samples) in session.items()
                     for k, s in enumerate(samples)), key=lambda e: (e[0], e[1]))
    t0, wall0, last_line = events[0][0], time.monotonic(), 0.0
    for t, _, role, s in events:
        ahead = (t - t0) / args.speed - (time.monotonic() - wall0)
        if ahead > 0.02:
            await asyncio.sleep(ahead)
            if viewer is not None and not viewer.is_alive():
                break
        feeder(role, copy.copy(s))
        if viewer is None and t - last_line >= 10:
            print(f"{t - t0:6.0f} с  {summary_line(feeder)}", flush=True)
            last_line = t
    print(summary_line(feeder))


def main() -> None:
    parser = argparse.ArgumentParser(description="Live position of the person from both feet and the torso")
    parser.add_argument("--variant", default=DEFAULT_VARIANT,
                        help=f"fusion variant (navigation/fusion.py; default: {DEFAULT_VARIANT})")
    parser.add_argument("--replay", type=Path, default=None, help="play a recorded session folder instead of the sensors")
    parser.add_argument("--speed", type=float, default=1.0, help="with --replay: times faster than real time")
    parser.add_argument("--no-window", action="store_true", help="only print the counters once a second")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    updates = viewer = None
    if not args.no_window:
        context = multiprocessing.get_context("spawn")
        updates = context.Queue(maxsize=2000)
        title = f"{'запис ' + args.replay.name if args.replay else 'наживо'} — {args.variant}"
        viewer = context.Process(target=run_view, args=(updates, title), daemon=True)
        viewer.start()
    try:
        if args.replay:
            asyncio.run(replay(args, updates, viewer))
        else:
            keep_awake()
            asyncio.run(live(args, updates, viewer))
    except KeyboardInterrupt:
        print("\nЗупинено.")
    finally:
        if viewer is not None:
            if args.replay and viewer.is_alive():
                print("Запис закінчився; закрийте вікно, щоб вийти.")
                viewer.join()  # the window stays until it is closed
            if viewer.is_alive():
                updates.put(None)
                viewer.join(timeout=2)
            updates.cancel_join_thread()


if __name__ == "__main__":
    main()
