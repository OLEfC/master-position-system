"""Sensor profiles: one JSON file per sensor in pc/profiles/.

A profile is a plain dict with the same structure as the file
(see docs/ARCHITECTURE.md, section 6).
"""

import json
import re
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent.parent / "profiles"


def _uncalibrated() -> dict:
    return {
        "bias": [0.0, 0.0, 0.0],
        "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "date": None,
    }


def new_profile(name: str, address: str) -> dict:
    """A profile without calibration: zero bias, identity matrix."""
    return {
        "name": name,
        "address": address,
        "clock": {"k": 1.0, "date": None},
        "accel": _uncalibrated(),
        "gyro": _uncalibrated(),
        "mag": _uncalibrated(),
    }


def list_profiles() -> list[str]:
    return sorted(path.stem for path in PROFILE_DIR.glob("*.json"))


def load_profile(name: str) -> dict:
    with open(PROFILE_DIR / f"{name}.json", encoding="utf-8") as file:
        return json.load(file)


def profile_for_recording(path: Path, name: str | None = None) -> dict:
    """The profile of the sensor that made a recording.

    Recordings carry the sensor address in the file name (sensor.multi,
    sensor.check, python -m navigation): the address stays with the sensor,
    a profile name changes when sensors are moved (2026-11-09). A given name
    wins, with a warning if the file was made by another sensor.
    """
    stem = path.stem.upper()
    by_address = None
    for other in list_profiles():
        profile = load_profile(other)
        if profile["address"].replace(":", "").upper() in stem:
            by_address = profile
    if name is None:
        if by_address is None:
            raise SystemExit(f"{path.name}: у назві файлу немає адреси давача — вкажіть --profile "
                             "(записи до 2026-11-09 зробив старий давач, тепер це torso)")
        return by_address
    profile = load_profile(name)
    if by_address is not None and by_address["address"] != profile["address"]:
        print(f"Увага: {path.name} записав давач {by_address['name']} ({by_address['address']}), "
              f"а вибрано профіль {name} ({profile['address']}).")
    return profile


def check_profile(profile: dict, use, rate_hz: int, bandwidth_hz: int) -> None:
    """Warn about corrections that are not calibrated or were calibrated with other settings."""
    for name in use:
        section = profile[name]
        if not section.get("date"):
            print(f"Увага: {name} не калібрований — корекція не змінює дані.")
        # The magnetometer is polled separately: its calibration does not depend on the IMU rate.
        elif name != "mag" and (section.get("rate_hz"), section.get("bandwidth_hz")) != (rate_hz, bandwidth_hz):
            print(f"Увага: {name} калібрували на {section.get('rate_hz')} Гц / смуга {section.get('bandwidth_hz')} Гц, "
                  f"а зараз {rate_hz} Гц / {bandwidth_hz} Гц.")


def save_profile(profile: dict) -> Path:
    PROFILE_DIR.mkdir(exist_ok=True)
    path = PROFILE_DIR / f"{profile['name']}.json"
    text = json.dumps(profile, indent=2, ensure_ascii=False)
    # Keep lists of numbers on one line, so matrices stay readable.
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
    path.write_text(text + "\n", encoding="utf-8")
    return path
