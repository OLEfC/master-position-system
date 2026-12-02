#!/usr/bin/env python3
"""Quick health check of WT9011DCL-BT50 sensors: is it working, and how well.

    python -m sensor.check                      # every WT sensor that is found
    python -m sensor.check DE:80:D5:F9:4F:2C    # one sensor
    python -m sensor.check --duration 60

The sensor must lie still. For each sensor: firmware, battery, temperature,
its own offsets (must be 0), real rate and lost frames, clock rate, packet
delay, |acc| and gyro bias / noise without calibration, magnetic field.
The raw data are saved to recordings/check/ for later comparison.
"""

import argparse
import asyncio
import datetime
import sys
from pathlib import Path

import numpy as np

from common.profile import list_profiles, load_profile
from sensor.read import CsvWriter, keep_awake
from sensor.scan import find_devices
from sensor.source import BANDWIDTH_HZ, MAG_RATE_HZ, RATE_HZ, WT9011Source
from sensor.wt9011dcl import BatterySample, FirmwareVersion, TemperatureSample, signed_int16

RECORDINGS = Path(__file__).resolve().parent.parent / "recordings" / "check"
G = 9.80665


def profile_name(address: str) -> str | None:
    for name in list_profiles():
        if load_profile(name)["address"].upper() == address.upper():
            return name
    return None


async def register(source: WT9011Source, reg: int) -> tuple[int, ...] | None:
    return await source.driver.read_register(reg)


async def check(address: str, name: str, duration: float) -> dict | None:
    print(f"\n=== {name} {address}: підключаюсь (до хвилини)...", flush=True)
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    writer = CsvWriter(RECORDINGS / f"{address.replace(':', '')}_{datetime.datetime.now():%Y%m%d_%H%M}.csv")
    samples = []
    async with WT9011Source(name, address, rate_hz=RATE_HZ, bandwidth_hz=BANDWIDTH_HZ, mag_rate_hz=MAG_RATE_HZ) as source:
        driver = source.driver
        on_sample, on_auxiliary = driver.on_sample, driver.on_auxiliary
        driver.on_sample = lambda s: (writer.add_sample(s), on_sample(s))
        driver.on_auxiliary = lambda s: (writer.add_auxiliary(s), on_auxiliary(s))
        try:
            await asyncio.wait_for(driver.first_recording.wait(), timeout=120)
        except asyncio.TimeoutError:
            print("  не вдалося підключитись за 2 хв — давач вимкнений або далеко")
            writer.close()
            return None
        print(f"  підключено, збираю {duration:.0f} с — давач не чіпайте...", flush=True)
        async for s in source:
            samples.append(s)
            if s.t - samples[0].t >= duration:
                break
        # Read the registers after the data: soon after power-on the battery
        # register can be wrong (it gave 0 or ~3.1-3.2 V instead of 3.97 V).
        version = await register(source, 0x2E)
        battery = await register(source, 0x64)
        temperature = await register(source, 0x40)
        offsets = await register(source, 0x05)
        offsets_mag = await register(source, 0x0B)
        lost, restarts, k = source.lost, source.restarts, source.clock.k
        sensor_clock_s = (driver.last_timestamp_ms or 0) / 1000  # connected time since power-on
        delays = sorted(source.clock.delays_ms)
    writer.close()

    acc = np.array([s.acc for s in samples])
    gyro = np.degrees(np.array([s.gyro for s in samples]))
    mag = np.array([s.mag for s in samples if s.mag is not None])
    span = samples[-1].t - samples[0].t
    result = {
        "name": name,
        "address": address,
        "firmware": "?" if version is None else str(FirmwareVersion.from_registers(version[0], version[1])),
        "battery_v": None if battery is None else battery[0] / 100,
        "sensor_clock_s": sensor_clock_s,
        "temperature_c": None if temperature is None else signed_int16(temperature[0]) / 100,
        "own_offsets_zero": None if offsets is None or offsets_mag is None else not any(offsets[:6]) and not any(offsets_mag[:3]),
        "rate_hz": (len(samples) - 1) / span,
        "lost": lost,
        "restarts": restarts,
        "clock_ppm": (k - 1) * 1e6,
        "delay_ms": None if not delays else (delays[len(delays) // 2], delays[int(0.9 * (len(delays) - 1))]),
        "acc_g": float(np.linalg.norm(acc.mean(axis=0)) / G),
        "acc_noise_mg": acc.std(axis=0) / G * 1000,
        "gyro_bias_dps": gyro.mean(axis=0),
        "gyro_noise_dps": gyro.std(axis=0),
        "mag_ut": float(np.linalg.norm(mag.mean(axis=0))) if len(mag) else None,
        "mag_rate_hz": len(mag) / span,
        "moved": bool(np.abs(gyro - gyro.mean(axis=0)).max() > 5),
    }
    report(result)
    return result


def report(r: dict) -> None:
    ok = lambda flag: "так" if flag else "НІ"
    battery = "?" if r["battery_v"] is None else f"{r['battery_v']:.2f} В"
    print(f"  прошивка {r['firmware']}, батарея {battery}, температура {r['temperature_c']} °C, "
          f"власні зміщення нульові: {ok(r['own_offsets_zero'])}")
    if r["battery_v"] is not None and r["sensor_clock_s"] < 90:
        print("  Давач, схоже, щойно ввімкнений: прошивка 279 згладжує заряд, перші ~70 с він занижений.")
    print(f"  частота {r['rate_hz']:.1f} Гц, втрачено {r['lost']}, перепідключень {r['restarts'] - 1}, "
          f"магнітометр {r['mag_rate_hz']:.1f} Гц, годинник відстає на {r['clock_ppm']:.0f} ppm")
    if r["delay_ms"]:
        print(f"  затримка пакетів: медіана {r['delay_ms'][0]:.0f} мс, 90 % — до {r['delay_ms'][1]:.0f} мс")
    print(f"  |acc| = {r['acc_g']:.4f} g, шум {np.round(r['acc_noise_mg'], 2)} mg (без калібрування)")
    print(f"  гіроскоп: зміщення {np.round(r['gyro_bias_dps'], 3)} °/с, шум {np.round(r['gyro_noise_dps'], 3)} °/с")
    mag = "немає даних" if r["mag_ut"] is None else f"{r['mag_ut']:.1f} мкТл (без калібрування)"
    print(f"  магнітне поле: {mag}")
    if r["moved"]:
        print("  Увага: давач рухали під час перевірки — зміщення і шум неточні.")


async def main(args: argparse.Namespace) -> None:
    if args.address:
        sensors = [(args.address, profile_name(args.address) or args.address)]
    else:
        print("Шукаю давачі WT (20 с)...")
        sensors = [(address, profile_name(address) or f"{name} (без профілю)") for _, name, address in await find_devices(20, "WT")]
        if not sensors:
            print("Не знайдено. Давач рекламує себе раз на 2 с — увімкніть (утримати кнопку ~1 с) і спробуйте ще.")
            return
        print("Знайдено: " + ", ".join(f"{name} ({address})" for address, name in sensors))
    results = [await check(address, name, args.duration) for address, name in sensors]
    results = [r for r in results if r]
    if len(results) > 1:
        print("\n=== Порівняння")
        print(f"{'давач':20s} {'батарея':>8s} {'Гц':>6s} {'втрати':>7s} {'годинник':>9s} {'|acc|, g':>9s} "
              f"{'зміщення гіроскопа, °/с':>26s} {'|B|, мкТл':>10s}")
        for r in results:
            print(f"{r['name'][:20]:20s} {r['battery_v'] or 0:8.2f} {r['rate_hz']:6.1f} {r['lost']:7d} {r['clock_ppm']:9.0f} "
                  f"{r['acc_g']:9.4f} {str(np.round(r['gyro_bias_dps'], 3)):>26s} {r['mag_ut'] or 0:10.1f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Quick health check of WT9011DCL-BT50 sensors")
    parser.add_argument("address", nargs="?", help="Bluetooth address; without it every WT sensor found is checked")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds of data per sensor (default: 30)")
    keep_awake()
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        print("\nПерервано.")
