#!/usr/bin/env python3
"""Guided recordings for comparing orientation algorithms (T9).

    python -m orientation.scenarios           # list of scenarios
    python -m orientation.scenarios turns     # record one
    python -m orientation.scenarios carry --rate 100 --bandwidth 20   # other settings

The console tells what to do and counts the seconds; every new step beeps.
Each scenario starts with 10 s at rest: the gyro bias is taken from it. The raw
data go to recordings/t9/<scenario>_<rate>hz_bw<bandwidth>_<date_time>_<address>.csv, and at the end all
algorithms are compared on it (orientation.replay).
"""

import argparse
import asyncio
import datetime
import sys
from pathlib import Path

from common.profile import load_profile
from orientation.replay import report
from sensor.read import CsvWriter, keep_awake
from sensor.wt9011dcl import BANDWIDTH_CODES, RATE_CODES, WT9011DCLSensor

RECORDINGS = Path(__file__).resolve().parent.parent / "recordings" / "t9"
STILL = "Не чіпайте давач"

SCENARIOS = {
    "turns": (
        "4 повороти по 90° на столі",
        "Покладіть давач логотипом угору, торцем впритул до краю аркуша чи книги:\n"
        "так ви зможете повертати його рівно на 90° і повернути точно на старт.",
        [(10, STILL)]
        + [step for k in range(1, 5) for step in ((4, f"Поверніть на 90° проти годинникової стрілки ({k}/4)"), (6, STILL))]
        + [(4, STILL + " — кінець запису")],
    ),
    "tilts": (
        "нахили на 90° навколо X і Y",
        "Покладіть давач логотипом угору біля книги чи коробки, на яку його можна спирати.",
        [
            (10, STILL),
            (4, "Покладіть на правий бік (права грань угору)"), (6, STILL),
            (4, "Покладіть рівно, логотипом угору"), (6, STILL),
            (4, "Поставте на торець роз'ємом угору"), (6, STILL),
            (4, "Покладіть рівно, логотипом угору"), (10, STILL + " — кінець запису"),
        ],
    ),
    "metal": (
        "метал поруч",
        "Покладіть давач логотипом угору; ноутбук або великий металевий предмет — за 50 см.",
        [
            (10, STILL),
            (5, "Піднесіть метал на ~10 см до давача (давач не рухайте)"), (10, "Тримайте метал поруч"),
            (5, "Приберіть метал"), (15, STILL + " — кінець запису"),
        ],
    ),
    "carry": (
        "ходьба з давачем у руці",
        "Покладіть давач логотипом угору і позначте його положення: обведіть олівцем\n"
        "або прикладіть торцем до краю аркуша — наприкінці треба покласти його так само.",
        [
            (10, STILL),
            (30, "Візьміть давач і ходіть кімнатою"),
            (5, "Покладіть давач точно на позначене місце, так само повернутим"),
            (15, STILL + " — кінець запису"),
        ],
    ),
    "rest": (
        "5 хв спокою",
        "Покладіть давач логотипом угору туди, де його ніхто не зачепить.",
        [(330, STILL + " (5,5 хв)")],
    ),
}
SHOWN_EVENTS = {"connected", "not_found", "disconnected", "error"}


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in SHOWN_EVENTS:
        print(f"  [{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


async def guide(sensor: WT9011DCLSensor, steps: list[tuple[float, str]], stop: asyncio.Event) -> None:
    await sensor.first_recording.wait()
    loop = asyncio.get_running_loop()
    print("\nЗапис почався.")
    for k, (seconds, text) in enumerate(steps, 1):
        print(f"\a\n[{k}/{len(steps)}] {text}")
        end = loop.time() + seconds
        while (left := end - loop.time()) > 0:
            print(f"\r    залишилось {left:5.1f} с ", end="", flush=True)
            await asyncio.sleep(0.2)
    print("\n\aЗапис завершено.\n")
    stop.set()


async def record(name: str, profile: dict, rate_hz: int, bandwidth_hz: int) -> Path:
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    address = profile["address"].replace(":", "")
    path = RECORDINGS / f"{name}_{rate_hz}hz_bw{bandwidth_hz}_{datetime.datetime.now():%Y%m%d_%H%M}_{address}.csv"
    writer = CsvWriter(path)
    sensor = WT9011DCLSensor(
        name=profile["name"],
        address=profile["address"],
        rate_hz=rate_hz,
        bandwidth_hz=bandwidth_hz,
        magnetic_rate_hz=10.0,
        temperature_rate_hz=0.1,
        on_sample=writer.add_sample,
        on_auxiliary=writer.add_auxiliary,
        on_event=print_event,
    )
    stop = asyncio.Event()
    task = asyncio.create_task(guide(sensor, SCENARIOS[name][2], stop))
    try:
        await sensor.run(stop, asyncio.Lock())
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        writer.close()
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Guided recordings for comparing orientation algorithms")
    parser.add_argument("name", nargs="?", choices=sorted(SCENARIOS))
    parser.add_argument("--profile", default="right_foot")
    parser.add_argument("--rate", type=int, default=200, choices=sorted(RATE_CODES))
    parser.add_argument("--bandwidth", type=int, default=98, choices=sorted(BANDWIDTH_CODES))
    args = parser.parse_args()
    if args.name is None:
        print("Сценарії: python -m orientation.scenarios <назва> [--rate 100 --bandwidth 20]\n")
        for name, (title, _, steps) in SCENARIOS.items():
            print(f"  {name:6s} — {title}, {sum(seconds for seconds, _ in steps):.0f} с")
        return
    name = args.name
    profile = load_profile(args.profile)
    title, preparation, steps = SCENARIOS[name]
    print(f"Сценарій «{title}», {sum(seconds for seconds, _ in steps):.0f} с, {args.rate} Гц, "
          f"смуга {args.bandwidth} Гц.\n{preparation}")
    print(f"\nПідключаюсь до {profile['name']} (до хвилини); кроки почнуться після підключення...")
    keep_awake()
    try:
        path = asyncio.run(record(name, profile, args.rate, args.bandwidth))
    except KeyboardInterrupt:
        print("\nПерервано.")
        return
    print(f"Запис: {path}\n")
    report(path, profile_name=profile["name"], gyro_from_start=True)


if __name__ == "__main__":
    main()
