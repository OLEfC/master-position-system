#!/usr/bin/env python3
"""Read one WT9011DCL-BT50 sensor and print or save its data.

Without --csv the data go through sensor.source: every Sample is printed in SI
units and source statistics (clock rate, packet delay) once per second.

With --csv raw sensor values are saved without conversion: IMU frames to the
file, the magnetic field to <name>_mag.csv, the temperature (--temp-rate) to
<name>_temp.csv, the battery register (--battery-rate) to <name>_battery.csv, and driver statistics are printed once per second. Windows
does not go to sleep while a CSV recording runs. This mode is for sensor
experiments.

The sensor settings are not saved to flash.
"""

import argparse
import asyncio
import csv
import ctypes
import sys
from pathlib import Path

from common.sample import Sample
from sensor.source import WT9011Source
from sensor.wt9011dcl import (
    BANDWIDTH_CODES,
    RATE_CODES,
    BatterySample,
    MagneticFieldSample,
    SensorSample,
    TemperatureSample,
    WT9011DCLSensor,
)


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    """Print connection and configuration messages from the driver."""
    if not echo:
        return
    suffix = f": {detail}" if detail else ""
    print(f"[{sensor}] {event}{suffix}", flush=True)


def print_sample(s: Sample) -> None:
    mag = "" if s.mag is None else " | mag=({:+7.2f}, {:+7.2f}, {:+7.2f}) uT".format(*s.mag)
    print(
        f"t={s.t:9.3f} s dt={s.dt * 1000:6.2f} ms{' RESTART' if s.restart else ''} | "
        "acc=({:+7.3f}, {:+7.3f}, {:+7.3f}) m/s2 | ".format(*s.acc)
        + "gyro=({:+7.3f}, {:+7.3f}, {:+7.3f}) rad/s".format(*s.gyro)
        + mag,
        flush=True,
    )


class CsvWriter:
    """Save raw sensor values without conversion."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.imu_file = open(path, "w", newline="")
        self.mag_file = open(path.with_name(path.stem + "_mag.csv"), "w", newline="")
        self.temp_file = open(path.with_name(path.stem + "_temp.csv"), "w", newline="")
        self.battery_file = open(path.with_name(path.stem + "_battery.csv"), "w", newline="")
        self.imu = csv.writer(self.imu_file)
        self.mag = csv.writer(self.mag_file)
        self.temp = csv.writer(self.temp_file)
        self.battery = csv.writer(self.battery_file)
        self.imu.writerow(["host_ns", "notification", "ts_ms", "ax", "ay", "az", "gx", "gy", "gz"])
        self.mag.writerow(["host_ns", "hx", "hy", "hz"])
        self.temp.writerow(["host_ns", "raw"])
        self.battery.writerow(["host_ns", "raw"])  # raw / 100 = volts

    def add_sample(self, sample: SensorSample) -> None:
        f = sample.frame
        self.imu.writerow(
            [sample.host_ns, sample.notification_id, f.timestamp_ms, f.ax, f.ay, f.az, f.gx, f.gy, f.gz]
        )

    def add_auxiliary(self, sample) -> None:
        if isinstance(sample, MagneticFieldSample):
            self.mag.writerow([sample.host_ns, sample.hx, sample.hy, sample.hz])
        elif isinstance(sample, TemperatureSample):
            self.temp.writerow([sample.host_ns, sample.raw])
        elif isinstance(sample, BatterySample):
            self.battery.writerow([sample.host_ns, sample.raw])

    def close(self) -> None:
        self.imu_file.close()
        self.mag_file.close()
        self.temp_file.close()
        self.battery_file.close()


async def print_stats(sensor: WT9011DCLSensor, stats_line, stop: asyncio.Event) -> None:
    await sensor.first_recording.wait()
    loop = asyncio.get_running_loop()
    last = loop.time()
    while not stop.is_set():
        await asyncio.sleep(1)
        now = loop.time()
        print(stats_line(now - last), flush=True)
        last = now


async def print_registers(sensor: WT9011DCLSensor, registers: list[int]) -> None:
    """Print eight registers starting from each requested one."""
    await sensor.first_recording.wait()
    for register in registers:
        values = await sensor.read_register(register)
        text = "timeout" if values is None else " ".join(f"{value:04X}" for value in values)
        print(f"register 0x{register:02X}: {text}", flush=True)


async def stop_after(sensor: WT9011DCLSensor, stop: asyncio.Event, seconds: float) -> None:
    await sensor.first_recording.wait()
    await asyncio.sleep(seconds)
    stop.set()


def start_helpers(sensor: WT9011DCLSensor, stats_line, stop: asyncio.Event, args) -> list[asyncio.Task]:
    helpers = [print_stats(sensor, stats_line, stop)]
    if args.registers:
        helpers.append(print_registers(sensor, args.registers))
    if args.duration:
        helpers.append(stop_after(sensor, stop, args.duration))
    return [asyncio.create_task(helper) for helper in helpers]


async def stop_helpers(tasks: list[asyncio.Task]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def print_samples(args: argparse.Namespace) -> None:
    async with WT9011Source(
        "sensor",
        args.address,
        rate_hz=args.rate,
        bandwidth_hz=args.bandwidth,
        mag_rate_hz=args.mag_rate,
        on_event=print_event,
    ) as source:
        tasks = start_helpers(source.driver, source.stats_line, source.stop, args)
        try:
            async for sample in source:
                print_sample(sample)
        finally:
            await stop_helpers(tasks)


def driver_stats(sensor: WT9011DCLSensor):
    def stats_line(elapsed_s: float) -> str:
        line = sensor.stats_line(elapsed_s)
        sensor.reset_interval()
        return line
    return stats_line


async def save_csv(args: argparse.Namespace) -> None:
    writer = CsvWriter(args.csv)
    sensor = WT9011DCLSensor(
        name="sensor",
        address=args.address,
        rate_hz=args.rate,
        bandwidth_hz=args.bandwidth,
        magnetic_rate_hz=args.mag_rate,
        temperature_rate_hz=args.temp_rate,
        battery_rate_hz=args.battery_rate,
        on_sample=writer.add_sample,
        on_auxiliary=writer.add_auxiliary,
        on_event=print_event,
    )
    stop = asyncio.Event()
    tasks = start_helpers(sensor, driver_stats(sensor), stop, args)
    try:
        await sensor.run(stop, asyncio.Lock())
    finally:
        await stop_helpers(tasks)
        writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read one WT9011DCL-BT50 and print samples in SI units or save raw data"
    )
    parser.add_argument("address", help="Bluetooth address shown by python -m sensor.scan")
    parser.add_argument(
        "--rate",
        type=int,
        choices=sorted(RATE_CODES),
        default=200,
        help="output rate in Hz (default: 200)",
    )
    parser.add_argument(
        "--bandwidth",
        type=int,
        choices=sorted(BANDWIDTH_CODES),
        default=98,
        help="filter bandwidth in Hz (default: 98)",
    )
    parser.add_argument(
        "--mag-rate",
        type=float,
        default=10.0,
        help="magnetic field polling rate in Hz, 0 = off (default: 10)",
    )
    parser.add_argument(
        "--temp-rate",
        type=float,
        default=0.0,
        help="temperature polling rate in Hz with --csv, 0 = off (default: 0)",
    )
    parser.add_argument(
        "--battery-rate",
        type=float,
        default=0.0,
        help="battery voltage polling rate in Hz with --csv, 0 = off (default: 0)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="stop after this many seconds of recording",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="save raw samples to this file instead of printing them",
    )
    parser.add_argument(
        "--registers",
        type=lambda text: int(text, 0),
        nargs="+",
        default=[],
        metavar="REG",
        help="read eight registers from each REG after start, e.g. 0x64 0x05",
    )
    return parser.parse_args()


def keep_awake() -> None:
    """Keep Windows from sleeping while this process records (nothing changes after it ends)."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    args = parse_args()
    if args.csv:
        keep_awake()
    print(f"Sensor: {args.address}")
    print(f"Rate: {args.rate} Hz, bandwidth: {args.bandwidth} Hz, magnetometer: {args.mag_rate:g} Hz")
    print("Press Ctrl+C to stop.\n", flush=True)
    try:
        asyncio.run(save_csv(args) if args.csv else print_samples(args))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
