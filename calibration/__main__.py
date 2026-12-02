"""Sensor calibration app: python -m calibration (run from pc/).

Choose or create a profile, connect once, run calibration procedures and save
the results to profiles/<name>.json.
"""

import asyncio
import datetime
import re
import sys

from calibration.accel import calibrate_accel
from calibration.collect import ask
from calibration.gyro import calibrate_gyro
from calibration.mag import calibrate_mag
from calibration.plots import calibration_figure, open_file, save
from common.profile import PROFILE_DIR, list_profiles, load_profile, new_profile, save_profile
from sensor.scan import find_devices
from sensor.source import BANDWIDTH_HZ, MAG_RATE_HZ, RATE_HZ, WT9011Source

SHOWN_EVENTS = {"connected", "not_found", "disconnected", "error"}


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in SHOWN_EVENTS:
        print(f"  [{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


async def create_profile() -> dict | None:
    print("Шукаю давачі WT (15 с)...")
    devices = await find_devices(15, "WT")
    if not devices:
        print("Не знайдено. Давач рекламує себе лише раз на 2 с — спробуйте ще раз.")
        return None
    for i, (rssi, name, address) in enumerate(devices, 1):
        print(f"  {i} — {name}  {address}  {rssi} dBm")
    answer = await ask("Номер давача: ")
    if not answer or not answer.isdigit() or not 1 <= int(answer) <= len(devices):
        return None
    address = devices[int(answer) - 1][2]
    while True:
        name = await ask("Назва профілю — місце давача (right_foot, left_foot, torso): ")
        if name is None:
            return None
        if not re.fullmatch(r"[a-z0-9_]+", name):
            print("  лише малі латинські літери, цифри і _")
        elif name in list_profiles():
            print("  такий профіль уже є")
        else:
            break
    profile = new_profile(name, address)
    print(f"Створено {save_profile(profile)}")
    return profile


async def choose_profile() -> dict | None:
    while True:
        names = list_profiles()
        print(f"\nПрофілі ({PROFILE_DIR}):")
        for i, name in enumerate(names, 1):
            print(f"  {i} — {name}")
        print("  n — новий профіль, 0 — вихід")
        answer = await ask("Ваш вибір: ")
        if answer in (None, "0"):
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return load_profile(names[int(answer) - 1])
        if answer.lower() == "n":
            profile = await create_profile()
            if profile is not None:
                return profile


async def temperature_c(source: WT9011Source) -> float | None:
    reading = await source.driver.read_temperature()
    return None if reading is None else round(reading.celsius, 2)


async def conditions(source: WT9011Source) -> dict:
    """Under which conditions a calibration was made."""
    return {
        "date": now(),
        "rate_hz": RATE_HZ,
        "bandwidth_hz": BANDWIDTH_HZ,
        "temperature_c": await temperature_c(source),
    }


async def save_clock(profile: dict, source: WT9011Source) -> None:
    if source.clock.line is None:
        return  # connected too briefly to measure the clock
    profile["clock"] = {"k": round(source.clock.k, 6), "date": now(), "temperature_c": await temperature_c(source)}
    save_profile(profile)
    print(f"Хід годинника давача: відстає на {(source.clock.k - 1) * 1e6:.0f} ppm — записано в профіль.")


async def main() -> None:
    profile = await choose_profile()
    if profile is None:
        return
    print(f"\nПідключаюсь до {profile['name']} ({profile['address']}).")
    print("Давач рекламує себе лише раз на 2 с, тому це може зайняти до хвилини...")
    async with WT9011Source(
        profile["name"],
        profile["address"],
        rate_hz=RATE_HZ,
        bandwidth_hz=BANDWIDTH_HZ,
        mag_rate_hz=MAG_RATE_HZ,
        clock_k=profile["clock"]["k"],
        on_event=print_event,
    ) as source:
        await source.driver.first_recording.wait()
        print("Підключено.")
        while True:
            choice = await ask("\n1 — акселерометр, 2 — гіроскоп, 3 — магнітометр, 0 — вихід: ")
            if choice in (None, "0"):
                break
            if choice == "1":
                name, section = "accel", await calibrate_accel(source, profile["accel"])
            elif choice == "2":
                name, section = "gyro", await calibrate_gyro(source, profile["gyro"])
            elif choice == "3":
                name, section = "mag", await calibrate_mag(source, profile)
            else:
                continue
            if section is None:
                continue
            if name in ("accel", "mag"):
                path = save(calibration_figure({name: section}), f"{name}_{profile['name']}")
                print(f"Графік до / після: {path}")
                open_file(path)
            answer = await ask(f"Зберегти розділ {name} у профіль? (y/n): ")
            if answer and answer.lower() in ("y", "yes"):
                section.update(await conditions(source))
                profile[name] = section
                print(f"Збережено в {save_profile(profile)}")
        await save_clock(profile, source)


if __name__ == "__main__":
    # UTF-8 also when input or output is redirected (in the console it already is).
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32":
        # Bleak (WinRT) must work in the same thread as the matplotlib window.
        from bleak.backends.winrt.util import allow_sta

        allow_sta()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nПерервано.")
