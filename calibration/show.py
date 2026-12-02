#!/usr/bin/env python3
"""Show the saved calibration of a profile without the sensor.

    python -m calibration.show right_foot
    python -m calibration.show right_foot --no-open    # only save the picture

The profile keeps the raw points of the accelerometer and magnetometer
calibrations, so the before / after spheres can be drawn at any time.
"""

import argparse
import sys

from calibration.plots import calibration_figure, open_file, save
from common.profile import list_profiles, load_profile


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Before / after spheres of a saved calibration")
    parser.add_argument("profile", nargs="?", default="right_foot", choices=list_profiles())
    parser.add_argument("--no-open", action="store_true", help="only save the picture")
    args = parser.parse_args()

    profile = load_profile(args.profile)
    sections = {name: profile[name] for name in ("accel", "mag") if profile[name].get("points")}
    if not sections:
        print(f"У профілі {args.profile} немає збережених точок калібрування.")
        return
    dates = ", ".join(f"{name} {section['date'][:10]}" for name, section in sections.items() if section.get("date"))
    path = save(calibration_figure(sections, f"Профіль {args.profile}: {dates}"), f"calibration_{args.profile}")
    print(f"Графік: {path}")
    if not args.no_open:
        open_file(path)


if __name__ == "__main__":
    main()
