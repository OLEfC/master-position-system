"""WT9011DCL-BT50 as a stream of Sample objects in SI units.

    async with WT9011Source("right_foot", address) as source:
        still = await source.collect(seconds=3)
        async for s in source:
            ...

Time comes from the sensor clock, corrected for its rate (see sensor/clock.py).
dt is a whole number of sample periods, so the +-1 ms jitter of the sensor
timestamps disappears while lost frames are still counted.
"""

import asyncio
import csv
from pathlib import Path
from typing import Callable

import numpy as np

from common.sample import Sample
from sensor.clock import SensorClock
from sensor.wt9011dcl import RATE_CODES, DataFrame, MagneticFieldSample, SensorSample, WT9011DCLSensor

RATE_HZ = 200       # standard settings (SENSOR.md, 'Частота і смуга при русі')
BANDWIDTH_HZ = 98
MAG_RATE_HZ = 10.0
STANDARD_GRAVITY = 9.80665  # m/s² per g
MAX_GAP_S = 0.5             # after a longer gap the algorithms start again (restart=True)


class WT9011Source:
    def __init__(
        self,
        sensor_id: str,
        address: str,
        *,
        rate_hz: int = RATE_HZ,
        bandwidth_hz: int = BANDWIDTH_HZ,
        mag_rate_hz: float = MAG_RATE_HZ,
        clock_k: float = 1.0,
        on_event: Callable[[str, str, str, bool], None] | None = None,
        connect_lock: asyncio.Lock | None = None,
    ) -> None:
        self.sensor_id = sensor_id
        self.connect_lock = connect_lock  # shared by several sources: Windows connects BLE one at a time
        self.period_ms = 1000 / rate_hz
        self.on_event = on_event
        self.driver = WT9011DCLSensor(
            name=sensor_id,
            address=address,
            rate_hz=rate_hz,
            bandwidth_hz=bandwidth_hz,
            magnetic_rate_hz=mag_rate_hz,
            on_sample=self._on_frame,
            on_auxiliary=self._on_auxiliary,
            on_event=self._on_driver_event,
        )
        self.clock = SensorClock(k=clock_k)
        self.queue: asyncio.Queue[Sample | None] = asyncio.Queue()
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None

        self.t = 0.0
        self.pc_start: float | None = None
        self.connected_t = 0.0  # t of the first sample of the current connection
        self.last_ts_ms: int | None = None
        self.new_connection = True
        self.mag: np.ndarray | None = None
        self.packet: tuple[int, float, float] | None = None  # (notification id, PC s, sensor s)
        self.last: Sample | None = None  # the newest sample, e.g. for live views

        self.lost = 0
        self.restarts = 0
        self.interval_samples = 0
        self.interval_mag = 0

    async def __aenter__(self) -> "WT9011Source":
        self.task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc_info) -> None:
        self.stop.set()
        try:
            await asyncio.wait_for(self.task, timeout=5)
        except asyncio.TimeoutError:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def __aiter__(self) -> "WT9011Source":
        return self

    async def __anext__(self) -> Sample:
        sample = await self.queue.get()
        if sample is None:
            raise StopAsyncIteration
        return sample

    def clear(self) -> None:
        """Drop samples that were not read yet, e.g. while waiting for the user."""
        while not self.queue.empty():
            if self.queue.get_nowait() is None:  # the source has stopped: keep the end mark
                self.queue.put_nowait(None)
                break

    async def collect(self, seconds: float) -> list[Sample]:
        """Return the next `seconds` of samples."""
        samples = []
        async for sample in self:
            samples.append(sample)
            if sample.t - samples[0].t >= seconds:
                break
        return samples

    async def _run(self) -> None:
        try:
            await self.driver.run(self.stop, self.connect_lock or asyncio.Lock())
        finally:
            self.queue.put_nowait(None)

    def _on_driver_event(self, sensor: str, event: str, detail: str, echo: bool) -> None:
        if event == "recording":
            self.new_connection = True
            self.clock.reset()
            self.packet = None
        if self.on_event is not None:
            self.on_event(sensor, event, detail, echo)

    def _on_auxiliary(self, sample) -> None:
        if isinstance(sample, MagneticFieldSample):
            self.mag = np.array(sample.microtesla)
            self.interval_mag += 1

    def _on_frame(self, sample: SensorSample) -> None:
        frame = sample.frame
        pc_s = sample.host_ns / 1e9

        # The clock is fitted on the last (newest) frame of every packet.
        if self.packet is not None and self.packet[0] != sample.notification_id:
            self.clock.add(self.packet[2], self.packet[1])
        self.packet = (sample.notification_id, pc_s, frame.timestamp_ms / 1000)

        restart = self.new_connection
        dt = 0.0
        if not restart:
            step_ms = frame.timestamp_ms - self.last_ts_ms
            if step_ms == 0:
                return  # duplicate frame
            periods = max(1, round(step_ms / self.period_ms))
            if step_ms < 0 or periods * self.period_ms > MAX_GAP_S * 1000:
                restart = True
            else:
                self.lost += periods - 1
                dt = periods * self.period_ms / 1000 * self.clock.k

        if restart:
            # The sensor clock stops while disconnected, so after a restart
            # the time is taken from the PC clock.
            if self.pc_start is None:
                self.pc_start = pc_s
            self.t = pc_s - self.pc_start
            if self.new_connection:
                self.connected_t = self.t
            self.restarts += 1
        else:
            self.t += dt
        self.new_connection = False
        self.last_ts_ms = frame.timestamp_ms

        self.last = Sample(
            sensor_id=self.sensor_id,
            t=self.t,
            dt=dt,
            restart=restart,
            acc=np.array(frame.acceleration_g) * STANDARD_GRAVITY,
            gyro=np.radians(frame.angular_velocity_dps),
            mag=self.mag,
        )
        self.queue.put_nowait(self.last)
        self.mag = None
        self.interval_samples += 1

    def stats_line(self, elapsed_s: float) -> str:
        """Statistics since the previous call."""
        delays = sorted(self.clock.delays_ms)
        if delays:
            last = len(delays) - 1
            delay = f"{delays[last // 2]:.0f} / {delays[int(0.9 * last)]:.0f} / {delays[-1]:.0f} ms"
        else:
            delay = "- (needs ~10 s)"
        line = (
            f"[{self.sensor_id}] {self.interval_samples / elapsed_s:6.1f} samples/s, "
            f"mag {self.interval_mag / elapsed_s:4.1f} Hz | lost {self.lost}, restarts {self.restarts} | "
            f"sensor clock {(self.clock.k - 1) * 1e6:.0f} ppm slow | "
            f"packet delay median / p90 / max {delay}"
        )
        self.interval_samples = 0
        self.interval_mag = 0
        return line


def read_recording(path: str | Path, sensor_id: str = "recording", clock_k: float = 1.0) -> list[Sample]:
    """Samples from a `sensor.read --csv` recording, exactly as the live source
    would give them (the magnetometer from <name>_mag.csv when it exists)."""
    path = Path(path)
    events = [(int(r["host_ns"]), 0, r) for r in csv.DictReader(open(path))]
    mag_path = path.with_name(path.stem + "_mag.csv")
    if mag_path.exists():
        events += [(int(r["host_ns"]), 1, r) for r in csv.DictReader(open(mag_path))]
    events.sort(key=lambda event: (event[0], event[1]))

    steps = np.diff([int(r["ts_ms"]) for _, kind, r in events if kind == 0][:200])
    rate_hz = min(RATE_CODES, key=lambda rate: abs(1000 / rate - np.median(steps)))
    source = WT9011Source(sensor_id, "", rate_hz=rate_hz, clock_k=clock_k)
    source._on_driver_event(sensor_id, "recording", "", False)
    samples = []
    for host_ns, kind, r in events:
        if kind == 1:
            source._on_auxiliary(MagneticFieldSample(sensor_id, host_ns, int(r["hx"]), int(r["hy"]), int(r["hz"])))
            continue
        frame = DataFrame(*(int(r[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz", "ts_ms")), 0)
        source._on_frame(SensorSample(sensor_id, host_ns, int(r["notification"]), 0, frame))
        while not source.queue.empty():
            samples.append(source.queue.get_nowait())
    return samples
