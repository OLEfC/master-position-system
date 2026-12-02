#!/usr/bin/env python3
"""Watch a recording of sensor.web from another computer (the laptop at home; the Pi outdoors, over Tailscale).

    python -m sensor.watch                              # the Pi at 100.99.224.17, every 10 s
    python -m sensor.watch --pi 192.168.1.140 --summary 300 --power

Reads the state the page serves (status.json of sensor.multi) and prints a line only when something
that matters changes, so every line is an event:

  ALERT  a sensor has not written for STALE_S s or lost its connection, a battery below BATTERY_LOW_V,
         the GPS without a fix for FIX_LOST_S s, sensor.multi stopped updating its state, the Pi does
         not answer for NO_ANSWER_S s; with --power: the Pi hotter than HOT_C or its 5 V below LOW_5V;
  STATE  a new recording, all sensors connected, the first GPS fix, a sensor writes again, done;
  INFO   every --summary s while recording: time, losses, GPS.

Only reads: nothing on the Pi is changed. --power reads the end of ~/pps-lite/recordings/power.log
over SSH once a minute (written by ~/power.sh in the tmux session "power").
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request

STALE_S = 3.0          # s without a frame: the sensor does not write
FIX_LOST_S = 30.0      # s without a GPS fix after it had one
BATTERY_LOW_V = 3.6
NO_ANSWER_S = 60.0     # s without an answer from the page
STATUS_OLD_S = 10.0    # s: sensor.multi writes its state every second
HOT_C = 75.0           # °C: the Pi 5 starts to slow down at 80-85
LOW_5V = 4.8           # V: the Pi 5 wants 5.1


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


class Watch:
    """Turns the successive states of a recording into event lines."""

    def __init__(self) -> None:
        self.folder = None
        self.reset()

    def reset(self) -> None:
        """A new recording: forget the old one."""
        self.state = None
        self.sensors: dict[str, dict] = {}
        self.fix = False          # the GPS has had a fix in this recording
        self.fix_lost_at = None   # when it lost it
        self.fix_alerted = False
        self.old_alerted = False

    def update(self, status: dict, now: float) -> list[tuple[str, str]]:
        if not status:
            return []
        lines = []
        if status["folder"] != self.folder:
            self.reset()
            self.folder = status["folder"]
            lines.append(("STATE", f"запис {self.folder.replace(chr(92), '/').rsplit('/', 1)[-1]}"))
        if status["state"] != self.state:
            self.state = status["state"]
            self.sensors = {}  # while connecting nothing writes yet: that is no "writes again"
            text = {"connecting": "давачі підключаються", "recording": "усі підключені, запис іде",
                    "done": f"запис закінчено {status.get('message', '')}".strip()}
            lines.append(("STATE", text.get(self.state, self.state)))
        running = self.state in ("connecting", "recording")
        age = now - status["updated"]
        if running and age > STATUS_OLD_S and not self.old_alerted:
            lines.append(("ALERT", f"sensor.multi не оновлює стан {age:.0f} с — зупинився?"))
            self.old_alerted = True
        elif age <= STATUS_OLD_S:
            self.old_alerted = False

        for s in status["sensors"]:
            name = s["name"]
            writing = s["recording"] and s["last_frame_s"] is not None and s["last_frame_s"] < STALE_S
            was = self.sensors.get(name)
            if self.state == "recording" and was is not None:
                if was["writing"] and not writing:
                    gap = f"{s['last_frame_s']:.0f} с" if s["last_frame_s"] is not None else "—"
                    lines.append(("ALERT", f"{name}: не пише {gap} ({s['last_event'] or 'немає даних'})"))
                elif writing and not was["writing"]:
                    lines.append(("STATE", f"{name}: знову пише"))
                if s["disconnects"] > was["disconnects"]:
                    lines.append(("ALERT", f"{name}: розрив зв'язку №{s['disconnects']}"))
            low = s["battery_v"] is not None and s["battery_v"] < BATTERY_LOW_V
            if low and not (was and was["low"]):
                lines.append(("ALERT", f"{name}: батарея {s['battery_v']:.2f} В"))
            self.sensors[name] = {"writing": writing, "disconnects": s["disconnects"], "low": low}

        gps = status.get("gps")
        if gps is not None and running:
            if gps["fix"]:
                sigma = f", σ {gps['sigma_m']:.1f} м" if gps["sigma_m"] is not None else ""
                if not self.fix:
                    lines.append(("STATE", f"GPS: фікс, супутників {gps['satellites']}{sigma}"))
                elif self.fix_alerted:
                    lines.append(("STATE", f"GPS: фікс знову, супутників {gps['satellites']}{sigma}"))
                self.fix, self.fix_lost_at, self.fix_alerted = True, None, False
            elif self.fix:
                if self.fix_lost_at is None:
                    self.fix_lost_at = now
                elif now - self.fix_lost_at > FIX_LOST_S and not self.fix_alerted:
                    lines.append(("ALERT", f"GPS без фіксу {now - self.fix_lost_at:.0f} с"))
                    self.fix_alerted = True
        return lines

    def summary(self, status: dict) -> str:
        parts = []
        if status.get("connected_at"):
            parts.append(clock(status["updated"] - status["connected_at"]))
        for s in status["sensors"]:
            lost = 100 * s["lost"] / (s["frames"] + s["lost"]) if s["frames"] else 0.0
            volts = f" {s['battery_v']:.2f} В" if s["battery_v"] is not None else ""
            parts.append(f"{s['name']} {lost:.1f} %{volts}")
        gps = status.get("gps")
        if gps is not None:
            sigma = f" σ {gps['sigma_m']:.1f} м" if gps["sigma_m"] is not None else ""
            parts.append(f"GPS {'фікс' if gps['fix'] else 'без фіксу'} {gps['satellites']} суп.{sigma}")
        return ", ".join(parts)


def power(host: str) -> tuple[float, float, float] | None:
    """(W, 5 V input, °C) from the end of power.log, or None."""
    try:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                              "tail -2 pps-lite/recordings/power.log"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    board = re.search(r"([\d.]+) W, in ([\d.]+) V", out)
    temp = re.search(r"temp=([\d.]+)", out)
    if not board or not temp:
        return None
    return float(board.group(1)), float(board.group(2)), float(temp.group(1))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Watch a recording of sensor.web from another computer")
    parser.add_argument("--pi", default="100.99.224.17", help="address of the Pi (default: its Tailscale address)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--every", type=float, default=10.0, help="s between two looks")
    parser.add_argument("--summary", type=float, default=300.0, help="s between two INFO lines while recording")
    parser.add_argument("--power", action="store_true", help="also the temperature and 5 V of the Pi (SSH)")
    args = parser.parse_args()
    url = f"http://{args.pi}:{args.port}/status.json"

    def say(kind: str, text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {kind} {text}", flush=True)

    watch = Watch()
    answered, silent, next_summary, next_power, hot = time.time(), False, 0.0, 0.0, False
    say("STATE", f"дивлюся {url}")
    while True:
        now = time.time()
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                status = json.loads(response.read().decode("utf-8"))
            answered = now
            if silent:
                say("STATE", "Pi знову відповідає")
                silent = False
        except (OSError, ValueError) as error:
            if not silent and now - answered > NO_ANSWER_S:
                say("ALERT", f"Pi не відповідає {now - answered:.0f} с ({error})")
                silent = True
            time.sleep(args.every)
            continue
        for kind, text in watch.update(status, now):
            say(kind, text)
        if watch.state == "recording" and now >= next_summary:
            say("INFO", watch.summary(status))
            next_summary = now + args.summary
        if args.power and now >= next_power:
            reading = power(f"pushko@{args.pi}")
            if reading is not None:
                watts, volts, temp = reading
                bad = temp > HOT_C or volts < LOW_5V
                if bad and not hot:
                    say("ALERT", f"Pi: {temp:.0f} °C, 5 В = {volts:.2f} В, {watts:.1f} Вт")
                hot = bad
            next_power = now + 60
        time.sleep(args.every)


if __name__ == "__main__":
    main()
