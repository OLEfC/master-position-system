#!/usr/bin/env python3
"""Сканування Bluetooth Low Energy (BLE) пристроїв поблизу."""

from __future__ import annotations

import argparse
import asyncio
import sys

try:
    from bleak import BleakScanner
except ImportError:
    print(
        "Не знайдено бібліотеку 'bleak'. Встановіть її командою:\n"
        "  python -m pip install bleak",
        file=sys.stderr,
    )
    raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сканує Bluetooth Low Energy пристрої поблизу."
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=10.0,
        help="тривалість сканування в секундах (типово: 10)",
    )
    parser.add_argument(
        "-n",
        "--name",
        default="",
        help="показувати лише пристрої, назва яких містить цей текст",
    )
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("таймаут має бути більшим за нуль")

    return args


async def find_devices(timeout: float, name_filter: str = "") -> list[tuple[int, str, str]]:
    """(RSSI, name, address) of nearby BLE devices, strongest signal first."""
    discovered = await BleakScanner.discover(timeout=timeout, return_adv=True)
    devices = []
    name_filter = name_filter.casefold()
    for device, advertisement in discovered.values():
        name = advertisement.local_name or device.name or "Невідомий пристрій"
        if name_filter and name_filter not in name.casefold():
            continue
        devices.append((advertisement.rssi, name, device.address))
    devices.sort(key=lambda item: item[0], reverse=True)
    return devices


async def scan(timeout: float, name_filter: str) -> int:
    print(f"Сканування BLE-пристроїв протягом {timeout:g} с...")

    try:
        devices = await find_devices(timeout, name_filter)
    except Exception as exc:
        print(f"Помилка сканування: {exc}", file=sys.stderr)
        print(
            "Переконайтеся, що Bluetooth увімкнено, а програма має дозвіл "
            "на доступ до нього.",
            file=sys.stderr,
        )
        return 1

    if not devices:
        suffix = " за заданим фільтром" if name_filter else ""
        print(f"Пристроїв{suffix} не знайдено.")
        return 0

    print(f"\nЗнайдено пристроїв: {len(devices)}\n")
    print(f"{'Назва':<35} {'Адреса':<38} {'RSSI':>6}")
    print("-" * 83)
    for rssi, name, address in devices:
        print(f"{name[:35]:<35} {address:<38} {rssi:>4} dBm")

    return 0


def main() -> int:
    args = parse_args()
    try:
        return asyncio.run(scan(args.timeout, args.name))
    except KeyboardInterrupt:
        print("\nСканування перервано.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
