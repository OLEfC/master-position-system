"""Helpers for calibration procedures: console questions and still periods."""

import asyncio
import threading

import numpy as np

from common.sample import Sample
from sensor.source import WT9011Source

STILL_ACC_STD = 0.05           # m/s², largest per-axis spread in a 0.5 s window
STILL_GYRO = np.radians(1.0)   # rad/s, mean |angular velocity| in a 0.5 s window
MOVED_GYRO = np.radians(10.0)  # rad/s, the sensor is clearly being moved


async def ask(prompt: str) -> str | None:
    """input() that keeps BLE running; None when the input is closed.

    It runs in a daemon thread, so a pending question does not block Ctrl+C.
    """
    loop = asyncio.get_running_loop()
    answer = loop.create_future()

    def read() -> None:
        try:
            text = input(prompt).strip()
        except EOFError:
            text = None
        try:
            loop.call_soon_threadsafe(answer.set_result, text)
        except RuntimeError:
            pass  # the program is already stopping

    threading.Thread(target=read, daemon=True).start()
    return await answer


def is_still(window: list[Sample]) -> bool:
    acc = np.array([s.acc for s in window])
    gyro = np.array([s.gyro for s in window])
    return acc.std(axis=0).max() < STILL_ACC_STD and np.linalg.norm(gyro, axis=1).mean() < STILL_GYRO


def tail(samples: list[Sample], seconds: float) -> list[Sample]:
    """The last `seconds` of samples."""
    i = len(samples)
    while i > 0 and samples[-1].t - samples[i - 1].t < seconds:
        i -= 1
    return samples[i:]


async def collect_still(source: WT9011Source, seconds: float, settle_s: float = 1.0) -> list[Sample] | None:
    """Wait until the sensor has been still for `settle_s`, then return
    `seconds` of still samples. If it moves, start again.
    Returns None if the sensor stops."""
    source.clear()
    samples: list[Sample] = []
    start: int | None = None  # index where the still samples begin
    first_t: float | None = None
    hinted = False
    async for s in source:
        if first_t is None:
            first_t = s.t
        if s.restart:
            samples, start = [], None
        samples.append(s)
        if samples[-1].t - samples[0].t < 0.5:
            continue
        if not is_still(tail(samples, 0.5)):
            if not hinted and s.t - first_t > 10:
                print("  чекаю, поки давач буде нерухомим (покладіть або сперіть його, не тримайте в руці)...")
                hinted = True
            samples, start = [], None
            continue
        if start is None and samples[-1].t - samples[0].t >= settle_s:
            start = len(samples) - 1  # the still samples begin with this one
        if start is not None and samples[-1].t - samples[start].t >= seconds:
            return samples[start:]
    return None


async def wait_moved(source: WT9011Source) -> bool:
    """Wait until the sensor is clearly moved. False if the sensor stops."""
    source.clear()
    async for s in source:
        if np.linalg.norm(s.gyro) > MOVED_GYRO:
            return True
    return False
