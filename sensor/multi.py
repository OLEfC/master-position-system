#!/usr/bin/env python3
"""Record several WT9011DCL-BT50 sensors at the same time.

    python -m sensor.multi                          # every WT sensor that is found
    python -m sensor.multi ADDR1 ADDR2 --duration 120 --rate 100 --bandwidth 20
    python -m sensor.multi --duration 36000 --temp-rate 0.1 --battery-rate 0.1   # night, for sensor.allan
    python -m sensor.multi --gps /dev/ttyACM0 --duration 900   # outdoors: + GPS track (sensor.gps)

All sensors are connected one after another (Windows BLE connects one at a
time), then stream together. Raw data of each sensor go to
recordings/multi/<date_time>/<address>.csv (+ _mag, _temp, _battery.csv), statistics are printed
every 10 s and a summary at the end: can the PC take all sensors at once?
With --status the state (connected, frames, losses, battery, GPS fix) is
written to a JSON file every second: the page of sensor.web reads it.
"""

import argparse
import asyncio
import datetime
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

from sensor.check import profile_name
from sensor.read import CsvWriter, keep_awake
from sensor.scan import find_devices
from sensor.source import BANDWIDTH_HZ, MAG_RATE_HZ, RATE_HZ
from sensor.wt9011dcl import BANDWIDTH_CODES, RATE_CODES, BatterySample, WT9011DCLSensor

RECORDINGS = Path(__file__).resolve().parent.parent / "recordings" / "multi"


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if event in ("connected", "not_found", "disconnected", "error"):
        print(f"  [{sensor}] {event}" + (f": {detail}" if detail else ""), flush=True)


def save_status(path: Path, data: dict) -> None:
    """The state of the recording for sensor.web, written whole (the page never reads half a file)."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def summary(path: Path, rate_hz: int) -> str:
    """Rate, lost frames and the longest gap from a recorded CSV."""
    import csv
    rows = [(int(r["host_ns"]), int(r["ts_ms"])) for r in csv.DictReader(open(path))]
    if len(rows) < 2:
        return "немає даних"
    ts = np.array([r[1] for r in rows])
    host = np.array([r[0] for r in rows]) / 1e9
    steps = np.diff(ts)
    period = 1000 / rate_hz
    lost = int(sum(max(0, round(x / period) - 1) for x in steps if x > 1.5 * period))
    span = host[-1] - host[0]
    return (f"{len(rows)} кадрів за {span:.0f} с ({len(rows) / span:.1f} Гц), втрачено {lost} "
            f"({100 * lost / (len(rows) + lost):.2f} %), найдовший розрив {steps.max():.0f} мс")


async def main(args: argparse.Namespace) -> None:
    if args.addresses:
        addresses = args.addresses
    else:
        print("Шукаю давачі WT (20 с)...")
        addresses = [address for _, _, address in await find_devices(20, "WT")]
    if not addresses:
        print("Давачів не знайдено.")
        return
    folder = RECORDINGS / f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    stop, lock = asyncio.Event(), asyncio.Lock()
    battery, events = {}, {}   # for the status: the last voltage and the events of every sensor

    def on_auxiliary(sample, writer: CsvWriter) -> None:
        writer.add_auxiliary(sample)
        if isinstance(sample, BatterySample):
            battery[sample.sensor] = sample.voltage_v

    def on_event(sensor: str, event: str, detail: str, echo: bool) -> None:
        print_event(sensor, event, detail, echo)
        if event in ("connected", "not_found", "disconnected", "error"):
            events.setdefault(sensor, []).append(event + (f": {detail}" if detail else ""))

    sensors, writers, paths = [], [], []
    for address in addresses:
        name = profile_name(address) or address
        prefix = f"{profile_name(address)}_" if profile_name(address) else ""
        path = folder / f"{prefix}{address.replace(':', '')}.csv"
        writer = CsvWriter(path)
        sensors.append(WT9011DCLSensor(name=name, address=address, rate_hz=args.rate, bandwidth_hz=args.bandwidth,
                                       magnetic_rate_hz=args.mag_rate, temperature_rate_hz=args.temp_rate,
                                       battery_rate_hz=args.battery_rate, on_sample=writer.add_sample,
                                       on_auxiliary=lambda s, w=writer: on_auxiliary(s, w), on_event=on_event))
        writers.append(writer)
        paths.append(path)
    print(f"Давачів: {len(sensors)}, {args.rate} Гц / смуга {args.bandwidth} Гц, магнітометр {args.mag_rate:g} Гц. "
          f"Підключаю по черзі...")
    gps_stop, gps_thread, gps_latest = threading.Event(), None, {}
    if args.gps:
        from sensor import gps  # needs pyserial, only with --gps
        port = gps.open_port(args.gps)
        print(f"GPS: {args.gps} → gps.csv; налаштування: {gps.configure(port)}", flush=True)
        gps_thread = threading.Thread(target=gps.record, args=(port, folder / "gps.csv", gps_stop, gps_latest),
                                      daemon=True)
        gps_thread.start()
    state = {"state": "connecting", "connected_at": None, "message": ""}

    def current_status() -> dict:
        now = time.perf_counter_ns()  # the clock of the sensor frames
        return {"folder": str(folder), **state, "duration_s": args.duration, "updated": time.time(),
                "sensors": [{"name": s.name, "address": s.address, "recording": s.recording, "frames": s.total,
                             "lost": s.lost + s.lost_disconnected,
                             "disconnects": sum(e.startswith("disconnected") for e in events.get(s.name, [])),
                             "last_frame_s": None if s.last_host_ns is None else (now - s.last_host_ns) / 1e9,
                             "battery_v": battery.get(s.name), "last_event": (events.get(s.name) or [""])[-1]}
                            for s in sensors],
                "gps": gps.status(gps_latest) if gps_thread else None}

    async def keep_status() -> None:
        while True:
            save_status(args.status, current_status())
            await asyncio.sleep(1)

    status_task = asyncio.create_task(keep_status()) if args.status else None
    tasks = [asyncio.create_task(sensor.run(stop, lock)) for sensor in sensors]

    async def all_connected():
        await asyncio.gather(*(sensor.first_recording.wait() for sensor in sensors))

    try:
        await asyncio.wait_for(all_connected(), timeout=120 * len(sensors))
        print(f"Усі підключені. Запис {args.duration:.0f} с...", flush=True)
        state.update(state="recording", connected_at=time.time())
        loop = asyncio.get_running_loop()
        start = last = loop.time()
        for sensor in sensors:
            sensor.reset_interval()
        while loop.time() - start < args.duration:
            await asyncio.sleep(1)
            if loop.time() - last >= 10:
                elapsed = loop.time() - last
                for sensor in sensors:
                    print(sensor.stats_line(elapsed), flush=True)
                    sensor.reset_interval()
                if gps_thread:
                    print(f"[     GPS] {gps.status_text(gps_latest)}", flush=True)
                last = loop.time()
    except asyncio.TimeoutError:
        missing = [sensor.name for sensor in sensors if not sensor.first_recording.is_set()]
        state["message"] = f"Не підключились: {', '.join(missing)}"
        print(state["message"])
    finally:
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for writer in writers:
            writer.close()
        gps_stop.set()
        if gps_thread:
            gps_thread.join(timeout=3)
        if status_task:
            status_task.cancel()
            state["state"] = "done"
            save_status(args.status, current_status())
        # here too when stopped with Ctrl+C (or "Зупинити" in sensor.web)
        print(f"\nПідсумок ({folder}):")
        for sensor, path in zip(sensors, paths):
            print(f"  {sensor.name}: {summary(path, args.rate)}")
        if gps_thread:
            print(f"  GPS: {gps.summary(folder / 'gps.csv')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Record several WT9011DCL-BT50 sensors at the same time")
    parser.add_argument("addresses", nargs="*", help="Bluetooth addresses; without them every WT sensor found")
    parser.add_argument("--duration", type=float, default=60.0, help="seconds after all are connected (default: 60)")
    parser.add_argument("--rate", type=int, default=RATE_HZ, choices=sorted(RATE_CODES))
    parser.add_argument("--bandwidth", type=int, default=BANDWIDTH_HZ, choices=sorted(BANDWIDTH_CODES))
    parser.add_argument("--mag-rate", type=float, default=MAG_RATE_HZ)
    parser.add_argument("--temp-rate", type=float, default=0.0, help="temperature polling rate in Hz, 0 = off")
    parser.add_argument("--battery-rate", type=float, default=0.0, help="battery voltage polling rate in Hz, 0 = off")
    parser.add_argument("--gps", help="GPS port (/dev/ttyACM0, COM3): NMEA to gps.csv on the same clock")
    parser.add_argument("--status", type=Path, help="write the state of the recording (JSON) here every second "
                                                    "(sensor.web shows it)")
    keep_awake()
    warnings.filterwarnings("ignore", message="Using default MTU")  # bleak on Linux, every connection
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        print("\nПерервано.")
