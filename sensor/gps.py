#!/usr/bin/env python3
"""GPS receiver (u-blox NEO, NMEA over USB or UART): the reference track outdoors.

    python -m sensor.gps /dev/ttyACM0                          # fix, satellites, accuracy once a second
    python -m sensor.multi --gps /dev/ttyACM0 --duration 900   # sensors + GPS in one session

Every NMEA line is saved to gps.csv in the session folder with host_ns from
the same clock as the sensor frames (time.perf_counter_ns), so the track and
the sensors are on one time scale. A line arrives 0.1-0.3 s after the
moment it describes: at walking speed that is < 0.5 m, far below the GPS
error of 2-5 m. On Windows the port is COM3 and so on.

On every start the receiver is set (until it is switched off, not saved):
- GST on: the receiver's own estimate of its error (σ of latitude and
  longitude, m) — how good the reference is at every second;
- dynamic model "pedestrian": the receiver's filter expects walking.
Opening the port does not restart the receiver (2026-11-27: its uptime goes
on), so a fix is kept between recordings.
"""

from __future__ import annotations

import argparse
import csv
import math
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

FIX = {"0": "немає", "1": "GPS", "2": "DGPS", "4": "RTK", "5": "RTK float", "6": "оцінка"}
GST_ON = (0x06, 0x01, bytes([0xF0, 0x07, 0, 1, 0, 1, 0, 0]))   # CFG-MSG: NMEA GST on UART1 and USB
PEDESTRIAN = (0x06, 0x24, struct.pack("<HB", 0x0001, 3) + bytes(33))  # CFG-NAV5: only dynModel = 3


def ubx(cls: int, msg_id: int, payload: bytes) -> bytes:
    body = bytes([cls, msg_id]) + struct.pack("<H", len(payload)) + payload
    a = b = 0
    for byte in body:
        a = (a + byte) & 0xFF
        b = (b + a) & 0xFF
    return b"\xb5\x62" + body + bytes([a, b])


def open_port(port: str) -> serial.Serial:
    """9600 baud is the NEO default on a UART; over USB the rate does not matter."""
    import serial  # pyserial: only to record, not to read gps.csv (navigation.track)
    return serial.Serial(port, 9600, timeout=1)


def configure(gps: serial.Serial) -> str:
    """GST on and the pedestrian model; what the receiver acknowledged."""
    for cls, msg_id, payload in (GST_ON, PEDESTRIAN):
        gps.write(ubx(cls, msg_id, payload))
    data, end = b"", time.time() + 1.5
    while time.time() < end:
        data += gps.read(4096)
    acked = [name for name, (cls, msg_id, _) in (("GST", GST_ON), ("пішохід", PEDESTRIAN))
             if b"\xb5\x62\x05\x01\x02\x00" + bytes([cls, msg_id]) in data]
    return ", ".join(acked) if acked else "приймач не підтвердив налаштувань"


def split(line: str) -> tuple[str, list[str]]:
    """('GGA', fields) for '$GNGGA,...*cs'."""
    fields = line.split("*")[0].split(",")
    return fields[0][3:], fields


def degrees(value: str, side: str) -> float:
    """NMEA ddmm.mmmm (or dddmm.mmmm) and N/S/E/W -> degrees."""
    whole = int(float(value) / 100)
    result = whole + (float(value) - 100 * whole) / 60
    return -result if side in ("S", "W") else result


def note(latest: dict, line: str) -> None:
    """Keep the last GGA and GST in latest (for the status of a recording)."""
    kind, fields = split(line)
    if kind == "GGA" and len(fields) > 9:
        latest["GGA"] = fields
        if fields[6] not in ("", "0"):
            latest.setdefault("fix_since", time.time())
        else:
            latest.pop("fix_since", None)
    elif kind == "GST" and len(fields) > 7:
        latest["GST"] = fields
    latest["at"] = time.time()


def status(latest: dict) -> dict:
    gga, gst = latest.get("GGA"), latest.get("GST")
    fix = bool(gga and gga[6] not in ("", "0"))
    sigma = None
    if fix and gst and gst[6] and gst[7]:  # without a fix GST says thousands of km
        sigma = math.hypot(float(gst[6]), float(gst[7]))
    return {"fix": fix,
            "fix_text": FIX.get(gga[6], gga[6]) if gga else "немає даних",
            "satellites": int(gga[7]) if gga and gga[7] else 0,
            "hdop": float(gga[8]) if gga and gga[8] else None,
            "sigma_m": sigma, "fix_since": latest.get("fix_since"),
            "age_s": time.time() - latest["at"] if "at" in latest else None}


def status_text(latest: dict) -> str:
    s = status(latest)
    sigma = f", σ {s['sigma_m']:.1f} м" if s["sigma_m"] is not None else ""
    hdop = f", HDOP {s['hdop']:.1f}" if s["hdop"] is not None else ""
    return f"фікс: {s['fix_text']}, супутників {s['satellites']}{hdop}{sigma}"


def record(gps: serial.Serial, path: Path, stop: threading.Event, latest: dict) -> None:
    """Write every NMEA line with host_ns to path until stop is set."""
    with open(path, "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["host_ns", "nmea"])
        while not stop.is_set():
            raw = gps.readline()
            if raw:
                host_ns = time.perf_counter_ns()
                line = raw.decode("ascii", "replace").strip()
                out.writerow([host_ns, line])
                note(latest, line)
    gps.close()


def read_track(path: Path) -> dict:
    """The positions of gps.csv: t (s, the sensor clock), lat, lon (°), sigma (m, from GST or
    2.5·HDOP), hdop, satellites — every GGA with a fix."""
    rows, gst = [], {}
    for row in csv.DictReader(open(path)):
        kind, fields = split(row["nmea"])
        if kind == "GST" and len(fields) > 7 and fields[6] and fields[7]:
            gst[fields[1]] = math.hypot(float(fields[6]), float(fields[7]))
        elif kind == "GGA" and len(fields) > 9 and fields[6] not in ("", "0") and fields[2] and fields[4]:
            rows.append((int(row["host_ns"]) / 1e9, fields))
    track = {"t": [], "lat": [], "lon": [], "sigma": [], "hdop": [], "satellites": []}
    for t, f in rows:
        hdop = float(f[8]) if f[8] else np.nan
        track["t"].append(t)
        track["lat"].append(degrees(f[2], f[3]))
        track["lon"].append(degrees(f[4], f[5]))
        track["sigma"].append(gst.get(f[1], 2.5 * hdop))
        track["hdop"].append(hdop)
        track["satellites"].append(int(f[7]) if f[7] else 0)
    return {k: np.array(v) for k, v in track.items()}


def summary(path: Path) -> str:
    rows = [split(row["nmea"]) for row in csv.DictReader(open(path))]
    gga = [f for kind, f in rows if kind == "GGA" and len(f) > 9]
    fixed = [f for f in gga if f[6] not in ("", "0")]
    if not fixed:
        return f"{len(gga)} положень, жодного з фіксом"
    track = read_track(path)
    return (f"{len(gga)} положень, з фіксом {len(fixed)}, супутників у середньому "
            f"{np.mean(track['satellites']):.0f}, HDOP {np.nanmean(track['hdop']):.1f}, "
            f"σ {np.nanmedian(track['sigma']):.1f} м (медіана)")


def show(port: str) -> None:
    latest = {}
    with open_port(port) as gps:
        print(f"Налаштування: {configure(gps)}", flush=True)
        while True:
            line = gps.readline().decode("ascii", "replace").strip()
            note(latest, line)
            if split(line)[0] == "GGA":
                utc = latest["GGA"][1][:6] or "------"
                print(f"{utc} UTC  {status_text(latest)}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Show the GPS fix once a second")
    parser.add_argument("port", help="/dev/ttyACM0 (USB), /dev/serial0 (GPIO UART) or COM3 on Windows")
    try:
        show(parser.parse_args().port)
    except KeyboardInterrupt:
        pass
