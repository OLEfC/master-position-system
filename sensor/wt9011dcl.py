#!/usr/bin/env python3
"""Reusable BLE driver for WT9011DCL-BT50 sensors.

The timestamp streaming mode is documented in WT9011DCL-BT50
Communication Protocol v25-04-06:

    FF AA 96 02 00 -> acceleration + angular velocity + timestamp

The document describes 18 meaningful bytes. Tested devices deliver a
20-byte frame, so the final two bytes are retained as ``extra`` but are not
interpreted.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, TypeAlias

try:
    from bleak import BleakClient, BleakScanner
except ImportError:  # Allows parser-only use and unit tests without BLE.
    BleakClient = None
    BleakScanner = None


NOTIFY_UUID = "0000ffe4-0000-1000-8000-00805f9a34fb"
WRITE_UUID = "0000ffe9-0000-1000-8000-00805f9a34fb"

RATE_CODES = {10: 0x06, 20: 0x07, 50: 0x08, 100: 0x09, 200: 0x0B}
BANDWIDTH_CODES = {256: 0x00, 188: 0x01, 98: 0x02, 42: 0x03, 20: 0x04, 10: 0x05, 5: 0x06}

REG_RATE = 0x03
REG_BANDWIDTH = 0x1F
REG_VERSION = 0x2E
REG_MAGNETIC_FIELD = 0x3A
REG_TEMPERATURE = 0x40
REG_POWER = 0x64
REG_OUTPUT = 0x96

OUTPUT_ACC_GYRO_TIMESTAMP = 2
FRAME_LEN = 20
FLAG_DATA = 0x61
FLAG_REGISTER = 0x71
UNLOCK = bytes.fromhex("FF AA 69 88 B5")

ACCEL_G_PER_LSB = 16 / 32768
GYRO_DPS_PER_LSB = 2000 / 32768
MAGNETIC_UT_PER_LSB = 1 / 150
TEMPERATURE_C_PER_LSB = 1 / 100


def signed_int16(value: int) -> int:
    """Interpret an unsigned register value as a signed 16-bit integer."""
    return value - 0x10000 if value & 0x8000 else value


def battery_percentage(register_value: int) -> int:
    """Map register 0x64 to the percentage table in protocol v25-04-06.

    The documented ranges share their boundary values.  Descending lower
    bounds give the boundary to the higher battery band, except 3.96 V which
    is explicitly part of the 90% band (100% is documented as > 3.96 V).
    """
    for lower_bound, percentage in (
        (397, 100),
        (393, 90),
        (387, 75),
        (382, 60),
        (379, 50),
        (377, 40),
        (373, 30),
        (370, 20),
        (368, 15),
        (350, 10),
        (340, 5),
    ):
        if register_value >= lower_bound:
            return percentage
    return 0


def write_command(register: int, value: int) -> bytes:
    """Build an FF AA register-write command."""
    if not 0 <= register <= 0xFF:
        raise ValueError("register must fit in one byte")
    if not 0 <= value <= 0xFFFF:
        raise ValueError("value must fit in two bytes")
    return bytes([0xFF, 0xAA, register, value & 0xFF, value >> 8])


def read_command(register: int) -> bytes:
    """Build an FF AA 27 register-read command."""
    if not 0 <= register <= 0xFF:
        raise ValueError("register must fit in one byte")
    return bytes([0xFF, 0xAA, 0x27, register, 0x00])


def automatic_bandwidth(rate_hz: int) -> int:
    """Select the widest documented bandwidth below Nyquist."""
    if rate_hz not in RATE_CODES:
        raise ValueError(f"unsupported rate: {rate_hz}")
    candidates = [bandwidth for bandwidth in BANDWIDTH_CODES if bandwidth < rate_hz / 2]
    return max(candidates) if candidates else min(BANDWIDTH_CODES)


@dataclass(frozen=True, slots=True)
class DataFrame:
    ax: int
    ay: int
    az: int
    gx: int
    gy: int
    gz: int
    timestamp_ms: int
    extra: int

    @classmethod
    def from_bytes(cls, frame: bytes) -> "DataFrame":
        if len(frame) != FRAME_LEN or frame[:2] != bytes((0x55, FLAG_DATA)):
            raise ValueError("not a WT9011DCL timestamp data frame")
        return cls(*struct.unpack_from("<6hIH", frame, 2))

    @property
    def acceleration_g(self) -> tuple[float, float, float]:
        return tuple(v * ACCEL_G_PER_LSB for v in (self.ax, self.ay, self.az))

    @property
    def angular_velocity_dps(self) -> tuple[float, float, float]:
        return tuple(v * GYRO_DPS_PER_LSB for v in (self.gx, self.gy, self.gz))


@dataclass(frozen=True, slots=True)
class RegisterFrame:
    start_register: int
    values: tuple[int, ...]

    @classmethod
    def from_bytes(cls, frame: bytes) -> "RegisterFrame":
        if len(frame) != FRAME_LEN or frame[:2] != bytes((0x55, FLAG_REGISTER)):
            raise ValueError("not a WT9011DCL register frame")
        register = frame[2] | (frame[3] << 8)
        return cls(register, struct.unpack_from("<8H", frame, 4))


@dataclass(frozen=True, slots=True)
class RegisterReading:
    """A register reply and its host receive timestamp."""

    host_ns: int
    frame: RegisterFrame

    @property
    def values(self) -> tuple[int, ...]:
        return self.frame.values


@dataclass(frozen=True, slots=True)
class MagneticFieldSample:
    sensor: str
    host_ns: int
    hx: int
    hy: int
    hz: int

    @property
    def microtesla(self) -> tuple[float, float, float]:
        return tuple(value * MAGNETIC_UT_PER_LSB for value in (self.hx, self.hy, self.hz))


@dataclass(frozen=True, slots=True)
class TemperatureSample:
    sensor: str
    host_ns: int
    raw: int

    @property
    def celsius(self) -> float:
        return self.raw * TEMPERATURE_C_PER_LSB


@dataclass(frozen=True, slots=True)
class BatterySample:
    sensor: str
    host_ns: int
    raw: int

    @property
    def voltage_v(self) -> float:
        return self.raw / 100

    @property
    def percentage(self) -> int:
        return battery_percentage(self.raw)


@dataclass(frozen=True, slots=True)
class FirmwareVersion:
    """Version1.Version2H.Version2L as specified by the old protocol."""

    version1: int
    version2_high: int
    version2_low: int

    @classmethod
    def from_registers(cls, version1: int, version2: int) -> "FirmwareVersion":
        return cls(version1, version2 >> 8, version2 & 0xFF)

    def __str__(self) -> str:
        return f"{self.version1}.{self.version2_high}.{self.version2_low}"


ParsedFrame: TypeAlias = DataFrame | RegisterFrame


class FrameParser:
    """Incremental parser for fragmented or concatenated BLE notifications."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.skipped_bytes = 0

    def clear_buffer(self) -> None:
        self.buffer.clear()

    def feed(self, data: bytes | bytearray) -> list[ParsedFrame]:
        self.buffer.extend(data)
        frames: list[ParsedFrame] = []
        while len(self.buffer) >= 2:
            if self.buffer[0] != 0x55 or self.buffer[1] not in (FLAG_DATA, FLAG_REGISTER):
                del self.buffer[0]
                self.skipped_bytes += 1
                continue
            if len(self.buffer) < FRAME_LEN:
                break
            raw = bytes(self.buffer[:FRAME_LEN])
            del self.buffer[:FRAME_LEN]
            if raw[1] == FLAG_DATA:
                frames.append(DataFrame.from_bytes(raw))
            else:
                frames.append(RegisterFrame.from_bytes(raw))
        return frames


@dataclass(frozen=True, slots=True)
class SensorSample:
    sensor: str
    host_ns: int
    notification_id: int
    index_in_notification: int
    frame: DataFrame


SampleCallback: TypeAlias = Callable[[SensorSample], None]
EventCallback: TypeAlias = Callable[[str, str, str, bool], None]
AuxiliarySample: TypeAlias = MagneticFieldSample | TemperatureSample | BatterySample
AuxiliaryCallback: TypeAlias = Callable[[AuxiliarySample], None]


class WT9011DCLSensor:
    """One physical WT9011DCL-BT50 device.

    Create one instance per BLE address. Multiple instances may run in the
    same asyncio loop; a shared ``connect_lock`` serializes Windows BLE
    discovery/connection while streaming remains concurrent.
    """

    def __init__(
        self,
        name: str,
        address: str,
        *,
        rate_hz: int = 100,
        bandwidth_hz: int | None = None,
        magnetic_rate_hz: float = 0.0,
        temperature_rate_hz: float = 0.0,
        battery_rate_hz: float = 0.0,
        on_sample: SampleCallback | None = None,
        on_auxiliary: AuxiliaryCallback | None = None,
        on_event: EventCallback | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if rate_hz not in RATE_CODES:
            raise ValueError(f"rate_hz must be one of {sorted(RATE_CODES)}")
        if bandwidth_hz is not None and bandwidth_hz not in BANDWIDTH_CODES:
            raise ValueError(f"bandwidth_hz must be one of {sorted(BANDWIDTH_CODES)} or None")
        for label, value in (
            ("magnetic_rate_hz", magnetic_rate_hz),
            ("temperature_rate_hz", temperature_rate_hz),
            ("battery_rate_hz", battery_rate_hz),
        ):
            if value < 0:
                raise ValueError(f"{label} cannot be negative")

        self.name = name
        self.address = address
        self.rate_hz = rate_hz
        self.bandwidth_hz = bandwidth_hz
        self.magnetic_rate_hz = magnetic_rate_hz
        self.temperature_rate_hz = temperature_rate_hz
        self.battery_rate_hz = battery_rate_hz
        self.on_sample = on_sample
        self.on_auxiliary = on_auxiliary
        self.on_event = on_event
        self.clock_ns = clock_ns
        self.period_ms = 1000 / rate_hz

        self.client = None
        self.parser = FrameParser()
        self.notification_id = 0
        self.pending_registers: dict[int, asyncio.Future] = {}
        self.register_lock = asyncio.Lock()
        self.ready = False
        self.recording = False
        self.check_continuity = False
        self.first_recording = asyncio.Event()
        self.readback: dict[str, str] = {}
        self.firmware_version: FirmwareVersion | None = None

        self.total = 0
        self.lost = 0
        self.lost_disconnected = 0
        self.resets = 0
        self.duplicates = 0
        self.last_timestamp_ms: int | None = None
        self.last_host_ns: int | None = None
        self.reset_interval()

    @property
    def skipped_bytes(self) -> int:
        return self.parser.skipped_bytes

    def _event(self, event: str, detail: str = "", echo: bool = True) -> None:
        if self.on_event is not None:
            self.on_event(self.name, event, detail, echo)

    def _notification(self, _characteristic, data: bytearray) -> None:
        host_ns = self.clock_ns()
        self.notification_id += 1
        self.interval_notifications += 1
        data_index = 0
        for frame in self.parser.feed(data):
            if isinstance(frame, RegisterFrame):
                self._handle_register(host_ns, frame)
                continue
            self._handle_data(host_ns, data_index, frame)
            data_index += 1

    def _handle_data(self, host_ns: int, index: int, frame: DataFrame) -> None:
        if not self.recording:
            return

        sample = SensorSample(self.name, host_ns, self.notification_id, index, frame)
        if self.on_sample is not None:
            self.on_sample(sample)
        self.total += 1
        self.interval_frames += 1

        timestamp = frame.timestamp_ms
        if timestamp == 0:
            return

        across_reconnect = self.check_continuity
        if self.check_continuity:
            self.check_continuity = False
            if self.last_timestamp_ms is not None and self.last_host_ns is not None:
                host_gap_ms = (host_ns - self.last_host_ns) / 1e6
                self._event(
                    "ts_after_connect",
                    f"previous ts={self.last_timestamp_ms}, new ts={timestamp}, "
                    f"timestamp difference={timestamp - self.last_timestamp_ms} ms, "
                    f"host pause={host_gap_ms:.0f} ms",
                )

        if self.last_timestamp_ms is not None:
            step = timestamp - self.last_timestamp_ms
            if step < 0:
                self.resets += 1
            elif step == 0:
                self.duplicates += 1
            elif across_reconnect:
                self.lost_disconnected += max(0, round(step / self.period_ms) - 1)
            else:
                self.interval_steps[step] += 1
                if step > 1.5 * self.period_ms:
                    self.lost += max(0, round(step / self.period_ms) - 1)

        if self.interval_first_timestamp is None:
            self.interval_first_timestamp = timestamp
        self.interval_last_timestamp = timestamp
        self.last_timestamp_ms = timestamp
        self.last_host_ns = host_ns

    def _handle_register(self, host_ns: int, frame: RegisterFrame) -> None:
        self._event(
            "reg",
            f"0x{frame.start_register:02X}: " + " ".join(f"{value:04X}" for value in frame.values),
            False,
        )
        future = self.pending_registers.pop(frame.start_register, None)
        if future is not None and not future.done():
            future.set_result(RegisterReading(host_ns, frame))

    async def _write(self, data: bytes, pause: float = 0.1) -> None:
        if self.client is None:
            raise RuntimeError("sensor is not connected")
        await self.client.write_gatt_char(WRITE_UUID, data, response=True)
        await asyncio.sleep(pause)

    async def read_register_timed(
        self, register: int, tries: int = 3, timeout: float = 1.0
    ) -> RegisterReading | None:
        if self.client is None:
            raise RuntimeError("sensor is not connected")
        async with self.register_lock:
            loop = asyncio.get_running_loop()
            for _ in range(tries):
                future = loop.create_future()
                self.pending_registers[register] = future
                try:
                    await self.client.write_gatt_char(WRITE_UUID, read_command(register), response=True)
                    return await asyncio.wait_for(future, timeout)
                except asyncio.TimeoutError:
                    pass
                finally:
                    if self.pending_registers.get(register) is future:
                        self.pending_registers.pop(register, None)
        return None

    async def read_register(self, register: int, tries: int = 3, timeout: float = 1.0):
        """Read eight consecutive registers, preserving the original tuple API."""
        reading = await self.read_register_timed(register, tries=tries, timeout=timeout)
        return None if reading is None else reading.values

    async def read_magnetic_field(
        self, *, tries: int = 3, timeout: float = 1.0
    ) -> MagneticFieldSample | None:
        reading = await self.read_register_timed(REG_MAGNETIC_FIELD, tries=tries, timeout=timeout)
        if reading is None:
            return None
        hx, hy, hz = (signed_int16(value) for value in reading.values[:3])
        return MagneticFieldSample(self.name, reading.host_ns, hx, hy, hz)

    async def read_temperature(
        self, *, tries: int = 3, timeout: float = 1.0
    ) -> TemperatureSample | None:
        reading = await self.read_register_timed(REG_TEMPERATURE, tries=tries, timeout=timeout)
        if reading is None:
            return None
        return TemperatureSample(self.name, reading.host_ns, signed_int16(reading.values[0]))

    async def read_battery(self, *, tries: int = 3, timeout: float = 1.0) -> BatterySample | None:
        reading = await self.read_register_timed(REG_POWER, tries=tries, timeout=timeout)
        if reading is None:
            return None
        return BatterySample(self.name, reading.host_ns, reading.values[0])

    async def read_firmware_version(self) -> FirmwareVersion | None:
        reading = await self.read_register_timed(REG_VERSION)
        if reading is None:
            return None
        self.firmware_version = FirmwareVersion.from_registers(reading.values[0], reading.values[1])
        return self.firmware_version

    def _emit_auxiliary(self, sample: AuxiliarySample | None, kind: str) -> None:
        if sample is None:
            self._event("warning", f"{kind} register read timed out")
        elif self.on_auxiliary is not None:
            self.on_auxiliary(sample)

    async def _auxiliary_loop(self, stop: asyncio.Event, disconnected: asyncio.Event) -> None:
        rates = {
            "magnetic": self.magnetic_rate_hz,
            "temperature": self.temperature_rate_hz,
            "battery": self.battery_rate_hz,
        }
        periods = {kind: 1 / rate for kind, rate in rates.items() if rate > 0}
        if not periods:
            return

        readers = {
            "magnetic": self.read_magnetic_field,
            "temperature": self.read_temperature,
            "battery": self.read_battery,
        }
        loop = asyncio.get_running_loop()
        deadlines = {kind: loop.time() for kind in periods}
        while not stop.is_set() and not disconnected.is_set():
            now = loop.time()
            due = [kind for kind, deadline in deadlines.items() if deadline <= now]
            if not due:
                delay = max(0.0, min(deadlines.values()) - now)
                waiters = [asyncio.create_task(stop.wait()), asyncio.create_task(disconnected.wait())]
                try:
                    await asyncio.wait(waiters, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for waiter in waiters:
                        waiter.cancel()
                    await asyncio.gather(*waiters, return_exceptions=True)
                continue

            for kind in due:
                if stop.is_set() or disconnected.is_set():
                    return
                try:
                    self._emit_auxiliary(await readers[kind](tries=1, timeout=0.5), kind)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._event("warning", f"{kind} read failed: {type(exc).__name__}: {exc}")
                # Count the period from the previous deadline, not from the end of
                # the read: a reply takes 50-70 ms, which would otherwise lower the rate.
                deadlines[kind] = max(deadlines[kind] + periods[kind], loop.time())

    async def configure_timestamp_stream(self) -> None:
        steps = [
            (REG_OUTPUT, OUTPUT_ACC_GYRO_TIMESTAMP, "0x96=2"),
            (REG_RATE, RATE_CODES[self.rate_hz], f"rate={self.rate_hz}Hz"),
        ]
        if self.bandwidth_hz is not None:
            steps.append(
                (REG_BANDWIDTH, BANDWIDTH_CODES[self.bandwidth_hz], f"bandwidth={self.bandwidth_hz}Hz")
            )

        # Settings are not saved to flash: they last until the sensor is switched off.
        await self._write(UNLOCK)
        for register, value, _description in steps:
            await self._write(write_command(register, value))
        self._event("configured", ", ".join(step[2] for step in steps))

        output = await self.read_register(REG_OUTPUT)
        rate = await self.read_register(REG_RATE)
        bandwidth = await self.read_register(REG_BANDWIDTH)
        version = await self.read_firmware_version()
        self.readback = {
            "output_0x96": "?" if output is None else str(output[0]),
            "rate_0x03": "?" if rate is None else f"0x{rate[0]:02X}",
            "bandwidth_0x1F": "?" if bandwidth is None else f"0x{bandwidth[0]:04X}",
            "firmware_version": "?" if version is None else str(version),
        }
        self._event("readback", json.dumps(self.readback, ensure_ascii=False))

        if output is None:
            raise RuntimeError("register 0x96 could not be read; timestamp mode is not confirmed")
        if output[0] != OUTPUT_ACC_GYRO_TIMESTAMP:
            raise RuntimeError(f"0x96={output[0]}, expected 2; timestamp mode is unavailable")
        if rate is not None and rate[0] != RATE_CODES[self.rate_hz]:
            self._event("warning", f"RATE=0x{rate[0]:02X}, expected 0x{RATE_CODES[self.rate_hz]:02X}")
        if (
            bandwidth is not None
            and self.bandwidth_hz is not None
            and (bandwidth[0] & 0x0F) != BANDWIDTH_CODES[self.bandwidth_hz]
        ):
            self._event("warning", f"BANDWIDTH=0x{bandwidth[0]:04X}, expected code 0x{BANDWIDTH_CODES[self.bandwidth_hz]:02X}")

        await asyncio.sleep(0.3)
        self.ready = True
        self._event("ready", "timestamp mode confirmed")

    def start_recording(self) -> None:
        self.reset_interval()
        self.check_continuity = True
        self.recording = True
        self.first_recording.set()
        self._event("recording")

    async def run(self, stop: asyncio.Event, connect_lock: asyncio.Lock) -> None:
        if BleakClient is None or BleakScanner is None:
            raise RuntimeError("bleak is required: python -m pip install bleak")

        while not stop.is_set():
            disconnected = asyncio.Event()
            auxiliary_task: asyncio.Task | None = None
            try:
                loop = asyncio.get_running_loop()

                def on_disconnect(_client) -> None:
                    loop.call_soon_threadsafe(disconnected.set)

                async with connect_lock:
                    self._event("connecting", self.address)
                    device = await BleakScanner.find_device_by_address(self.address, timeout=30)
                    if device is None:
                        # The sensor advertises only every 2 s and Windows misses many
                        # of these packets, so one unsuccessful search is normal.
                        self._event("not_found", "not seen in 30 s (off, out of range or missed), searching again")
                        continue
                    self.client = BleakClient(device, disconnected_callback=on_disconnect, timeout=20)
                    await self.client.connect()

                try:
                    mtu = self.client.mtu_size
                except Exception:
                    mtu = "?"
                self._event("connected", f"MTU {mtu}")
                self.parser.clear_buffer()
                await self.client.start_notify(NOTIFY_UUID, self._notification)
                await self.configure_timestamp_stream()

                if stop.is_set() or disconnected.is_set():
                    if disconnected.is_set() and not stop.is_set():
                        self._event("disconnected", "before recording started")
                else:
                    self.start_recording()
                    auxiliary_task = asyncio.create_task(self._auxiliary_loop(stop, disconnected))
                    waiters = [asyncio.create_task(stop.wait()), asyncio.create_task(disconnected.wait())]
                    await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                    for waiter in waiters:
                        waiter.cancel()
                    await asyncio.gather(*waiters, return_exceptions=True)
                    if disconnected.is_set() and not stop.is_set():
                        self._event("disconnected")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._event("error", f"{type(exc).__name__}: {exc}")
            finally:
                self.ready = False
                self.recording = False
                if auxiliary_task is not None:
                    # Let a register read in progress finish: cancelling a WinRT GATT
                    # write mid-flight makes bleak log InvalidStateError later.
                    try:
                        await asyncio.wait_for(asyncio.shield(auxiliary_task), 1.0)
                    except asyncio.TimeoutError:
                        auxiliary_task.cancel()
                    await asyncio.gather(auxiliary_task, return_exceptions=True)
                for future in self.pending_registers.values():
                    if not future.done():
                        future.cancel()
                self.pending_registers.clear()
                if self.client is not None and self.client.is_connected:
                    try:
                        await self.client.disconnect()
                    except Exception:
                        pass

            if not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), 2.0)
                except asyncio.TimeoutError:
                    pass

    def reset_interval(self) -> None:
        self.interval_frames = 0
        self.interval_notifications = 0
        self.interval_first_timestamp = None
        self.interval_last_timestamp = None
        self.interval_steps: Counter[int] = Counter()

    def stats_line(self, elapsed_s: float) -> str:
        if not self.recording:
            return f"[{self.name:>8}] not recording (connecting or configuring)"
        frames_per_second = self.interval_frames / elapsed_s if elapsed_s > 0 else 0.0
        frames_per_notification = (
            self.interval_frames / self.interval_notifications if self.interval_notifications else 0.0
        )
        step_count = sum(self.interval_steps.values())
        if (
            step_count
            and self.interval_first_timestamp is not None
            and self.interval_last_timestamp is not None
            and self.interval_last_timestamp > self.interval_first_timestamp
        ):
            timestamp_rate = step_count / ((self.interval_last_timestamp - self.interval_first_timestamp) / 1000)
            timestamp_rate_text = f"{timestamp_rate:6.1f}"
        else:
            timestamp_rate_text = "     -"
        steps = ", ".join(f"{step}x{count}" for step, count in self.interval_steps.most_common(3)) or "-"
        lost_percent = 100 * self.lost / (self.total + self.lost) if self.total else 0.0
        return (
            f"[{self.name:>8}] {frames_per_second:6.1f} frames/s, timestamp {timestamp_rate_text} Hz | "
            f"{frames_per_notification:.1f} frames/notification | timestamp steps (ms): {steps} | "
            f"lost {self.lost} ({lost_percent:.2f}%) | resets {self.resets}"
            + (f" | lost while disconnected {self.lost_disconnected}" if self.lost_disconnected else "")
        )
