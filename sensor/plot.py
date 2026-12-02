#!/usr/bin/env python3
"""Show live WT9011DCL-BT50 acceleration and gyroscope graphs."""

import argparse
import asyncio
import math
import sys
from collections import deque

import matplotlib.pyplot as plt

from sensor.wt9011dcl import (
    RATE_CODES,
    BatterySample,
    MagneticFieldSample,
    SensorSample,
    TemperatureSample,
    WT9011DCLSensor,
)


class PlotData:
    """A short rolling window of measurements for the graph."""

    def __init__(self, point_count: int):
        self.time_s = deque(maxlen=point_count)
        self.ax = deque(maxlen=point_count)
        self.ay = deque(maxlen=point_count)
        self.az = deque(maxlen=point_count)
        self.gx = deque(maxlen=point_count)
        self.gy = deque(maxlen=point_count)
        self.gz = deque(maxlen=point_count)
        self.magnetic_time_s = deque(maxlen=point_count)
        self.mx = deque(maxlen=point_count)
        self.my = deque(maxlen=point_count)
        self.mz = deque(maxlen=point_count)
        self.start_ns = None
        self.previous_timestamp_ms = None
        self.timestamp_step_ms = None
        self.acceleration_norm = None
        self.angular_velocity_norm = None
        self.temperature_c = None
        self.battery_v = None
        self.battery_percent = None

    def seconds(self, host_ns: int) -> float:
        if self.start_ns is None:
            self.start_ns = host_ns
        return (host_ns - self.start_ns) / 1_000_000_000

    def add(self, sample: SensorSample) -> None:
        frame = sample.frame
        acceleration = frame.acceleration_g
        angular_velocity = frame.angular_velocity_dps

        self.time_s.append(self.seconds(sample.host_ns))
        self.ax.append(acceleration[0])
        self.ay.append(acceleration[1])
        self.az.append(acceleration[2])
        self.gx.append(angular_velocity[0])
        self.gy.append(angular_velocity[1])
        self.gz.append(angular_velocity[2])
        self.acceleration_norm = math.sqrt(sum(value * value for value in acceleration))
        self.angular_velocity_norm = math.sqrt(sum(value * value for value in angular_velocity))

        if self.previous_timestamp_ms is not None:
            self.timestamp_step_ms = frame.timestamp_ms - self.previous_timestamp_ms
        self.previous_timestamp_ms = frame.timestamp_ms

    def add_auxiliary(
        self, sample: MagneticFieldSample | TemperatureSample | BatterySample
    ) -> None:
        if isinstance(sample, MagneticFieldSample):
            mx, my, mz = sample.microtesla
            self.magnetic_time_s.append(self.seconds(sample.host_ns))
            self.mx.append(mx)
            self.my.append(my)
            self.mz.append(mz)
        elif isinstance(sample, TemperatureSample):
            self.temperature_c = sample.celsius
        elif isinstance(sample, BatterySample):
            self.battery_v = sample.voltage_v
            self.battery_percent = sample.percentage

    @property
    def actual_rate_hz(self) -> float | None:
        if len(self.time_s) < 2:
            return None
        elapsed = self.time_s[-1] - self.time_s[0]
        return (len(self.time_s) - 1) / elapsed if elapsed > 0 else None


def print_event(sensor: str, event: str, detail: str, echo: bool) -> None:
    if echo:
        suffix = f": {detail}" if detail else ""
        print(f"[{sensor}] {event}{suffix}")


async def update_graph(
    data: PlotData,
    sensor: WT9011DCLSensor,
    stop: asyncio.Event,
    window_s: float,
) -> None:
    plt.ion()
    figure, (acc_plot, gyro_plot, magnetic_plot) = plt.subplots(
        3, 1, sharex=True, figsize=(11, 8)
    )
    figure.canvas.manager.set_window_title("WT9011DCL-BT50 live data")
    status_text = figure.suptitle("Connecting...")

    acc_lines = [
        acc_plot.plot([], [], label="X")[0],
        acc_plot.plot([], [], label="Y")[0],
        acc_plot.plot([], [], label="Z")[0],
    ]
    gyro_lines = [
        gyro_plot.plot([], [], label="X")[0],
        gyro_plot.plot([], [], label="Y")[0],
        gyro_plot.plot([], [], label="Z")[0],
    ]
    magnetic_lines = [
        magnetic_plot.plot([], [], label="X")[0],
        magnetic_plot.plot([], [], label="Y")[0],
        magnetic_plot.plot([], [], label="Z")[0],
    ]

    acc_plot.set_title("Acceleration")
    acc_plot.set_ylabel("g")
    acc_plot.grid(True)
    acc_plot.legend(loc="upper right")

    gyro_plot.set_title("Angular velocity")
    gyro_plot.set_ylabel("deg/s")
    gyro_plot.grid(True)
    gyro_plot.legend(loc="upper right")

    magnetic_plot.set_title("Magnetic field")
    magnetic_plot.set_xlabel("Time, s")
    magnetic_plot.set_ylabel("uT")
    magnetic_plot.grid(True)
    magnetic_plot.legend(loc="upper right")

    figure.tight_layout(rect=(0, 0, 1, 0.95))
    plt.show(block=False)

    while plt.fignum_exists(figure.number) and not stop.is_set():
        connection = "recording" if sensor.recording else "connecting"
        rate = "-" if data.actual_rate_hz is None else f"{data.actual_rate_hz:.1f} Hz"
        step = "-" if data.timestamp_step_ms is None else f"{data.timestamp_step_ms} ms"
        acc_norm = "-" if data.acceleration_norm is None else f"{data.acceleration_norm:.3f} g"
        gyro_norm = (
            "-" if data.angular_velocity_norm is None else f"{data.angular_velocity_norm:.2f} deg/s"
        )
        temperature = "-" if data.temperature_c is None else f"{data.temperature_c:.2f} C"
        battery = (
            "-"
            if data.battery_v is None
            else f"{data.battery_v:.2f} V / {data.battery_percent}%"
        )
        status_text.set_text(
            f"{connection} | {rate} | dt={step} | lost={sensor.lost} | "
            f"|a|={acc_norm} | |w|={gyro_norm} | T={temperature} | battery={battery}"
        )

        if data.time_s:
            time_s = list(data.time_s)
            acceleration = [list(data.ax), list(data.ay), list(data.az)]
            angular_velocity = [list(data.gx), list(data.gy), list(data.gz)]

            for line, values in zip(acc_lines, acceleration):
                line.set_data(time_s, values)
            for line, values in zip(gyro_lines, angular_velocity):
                line.set_data(time_s, values)

            right = time_s[-1]
            left = max(0.0, right - window_s)
            acc_plot.set_xlim(left, max(window_s, right))
            acc_plot.relim()
            acc_plot.autoscale_view(scalex=False, scaley=True)
            gyro_plot.relim()
            gyro_plot.autoscale_view(scalex=False, scaley=True)

        if data.magnetic_time_s:
            magnetic_time_s = list(data.magnetic_time_s)
            magnetic_field = [list(data.mx), list(data.my), list(data.mz)]
            for line, values in zip(magnetic_lines, magnetic_field):
                line.set_data(magnetic_time_s, values)
            magnetic_plot.relim()
            magnetic_plot.autoscale_view(scalex=False, scaley=True)

        if data.time_s or data.magnetic_time_s:
            figure.canvas.draw_idle()

        # Process Windows GUI messages even before the first sensor sample.
        # Bleak WinRT callbacks need this message loop when Matplotlib uses Tk.
        figure.canvas.flush_events()

        await asyncio.sleep(0.05)

    stop.set()


async def run(address: str, rate_hz: int, window_s: float) -> None:
    point_count = max(100, int(rate_hz * window_s))
    data = PlotData(point_count)
    stop = asyncio.Event()

    sensor = WT9011DCLSensor(
        name="sensor",
        address=address,
        rate_hz=rate_hz,
        bandwidth_hz=None,
        magnetic_rate_hz=10.0,
        temperature_rate_hz=1.0,
        battery_rate_hz=0.2,
        on_sample=data.add,
        on_auxiliary=data.add_auxiliary,
        on_event=print_event,
    )

    sensor_task = asyncio.create_task(sensor.run(stop, asyncio.Lock()))
    try:
        await update_graph(data, sensor, stop, window_s)
    finally:
        stop.set()
        try:
            await asyncio.wait_for(sensor_task, timeout=3)
        except asyncio.TimeoutError:
            sensor_task.cancel()
            await asyncio.gather(sensor_task, return_exceptions=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot live WT9011DCL-BT50 IMU data")
    parser.add_argument("address", help="Bluetooth address shown by python -m sensor.scan")
    parser.add_argument(
        "--rate",
        type=int,
        choices=sorted(RATE_CODES),
        default=50,
        help="sensor output rate in Hz (default: 50)",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=10.0,
        help="visible time interval in seconds (default: 10)",
    )
    args = parser.parse_args()
    if args.window <= 0:
        parser.error("--window must be greater than zero")
    return args


def main() -> None:
    args = parse_args()
    if sys.platform == "win32":
        from bleak.backends.winrt.util import allow_sta

        allow_sta()
    try:
        asyncio.run(run(args.address, args.rate, args.window))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
