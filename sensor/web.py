#!/usr/bin/env python3
"""A small web page to start, watch and stop a recording from a phone (Raspberry Pi outdoors).

    python -m sensor.web                         # http://<address of the Pi>:8765
    python -m sensor.web --port 8765 --gps /dev/ttyACM0

"Почати запис" starts sensor.multi with the sensors of the three profiles
(right_foot, left_foot, torso), the GPS (unless "з GPS" is unticked — indoors
there is no fix) and the battery voltage. Every 2 s the
page shows what sensor.multi writes to recordings/status.json: is each sensor
streaming, frames, losses, reconnections, battery, the GPS fix and accuracy —
and in big letters whether to stand still or to walk. "Зупинити" ends the
recording as Ctrl+C does (the files are closed properly). The output of
sensor.multi goes to recordings/web.log; its end is on the page.

No password: anyone in the same network (home Wi-Fi, the phone hotspot,
Tailscale) can open the page. Linux only: "Зупинити" sends SIGINT.
"""

import argparse
import html
import json
import os
import signal
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from common.profile import load_profile
from sensor.wt9011dcl import battery_percentage  # the table of the sensor protocol

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "recordings"
STATUS = RECORDINGS / "status.json"
LOG = RECORDINGS / "web.log"
ROLES = ("right_foot", "left_foot", "torso")
NAMES = {"right_foot": "права", "left_foot": "ліва", "torso": "пояс"}  # short: the table fits a phone
STAND_S = 60          # s to stand still at the start once the sensors and the GPS are ready
BATTERY_LOW_V = 3.6   # V, a sensor battery below this is shown in red

process: subprocess.Popen | None = None
gps_port = "/dev/ttyACM0"
notice = ""           # why the last start did not happen, or what is missing
went = False          # this recording has already said "walk" (later losing the GPS fix is no reason to stand)

PAGE = """<!doctype html>
<html lang="uk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>pps-lite</title>
<style>
body { font-family: sans-serif; margin: 12px; font-size: 18px; }
.hint { font-size: 28px; font-weight: bold; padding: 12px; border-radius: 8px; margin: 8px 0; }
.wait { background: #fde68a; } .go { background: #bbf7d0; } .bad { background: #fecaca; } .idle { background: #e5e7eb; }
table { border-collapse: collapse; width: 100%; font-size: 15px; }
td, th { border-bottom: 1px solid #ddd; padding: 4px; text-align: left; }
.ok { color: #15803d; } .no { color: #b91c1c; font-weight: bold; }
button { font-size: 20px; padding: 10px 18px; margin: 6px 0; }
.stop { background: #fecaca; }
pre { font-size: 12px; background: #f3f4f6; padding: 8px; overflow-x: auto; white-space: pre-wrap; }
</style></head><body>
<div id="s">…</div>
<form method="post" action="/start">Тривалість, хв: <input name="minutes" value="15" size="3" inputmode="numeric">
<label><input type="checkbox" name="gps" value="1" checked> з GPS</label>
<button>Почати запис</button></form>
<form method="post" action="/stop" onsubmit="return confirm('Зупинити запис?')"><button class="stop">Зупинити</button></form>
<div id="log"></div>
<script>
async function update() {
  try {
    document.getElementById("s").innerHTML = await (await fetch("/state")).text();
    document.getElementById("log").innerHTML = await (await fetch("/log")).text();
  } catch (e) { document.getElementById("s").innerHTML = '<p class="hint bad">Немає зв’язку з Raspberry</p>'; }
}
update(); setInterval(update, 2000);
</script></body></html>
"""


def running() -> bool:
    return process is not None and process.poll() is None


def start(minutes: float, use_gps: bool) -> None:
    global process, notice, went
    if running():
        return
    went = False
    command = [sys.executable, "-u", "-m", "sensor.multi", *(load_profile(role)["address"] for role in ROLES),
               "--duration", f"{minutes * 60:.0f}", "--battery-rate", "0.05", "--temp-rate", "0.1", "--status", str(STATUS)]
    notice = ""
    if not use_gps:
        pass  # indoors (T3): no fix there, the page would wait for it forever
    elif not Path(gps_port).exists():
        notice = f"GPS не знайдено ({gps_port}) — запис без GPS"
    elif not os.access(gps_port, os.R_OK | os.W_OK):
        notice = f"Немає доступу до {gps_port}: додайте користувача в групу dialout. Запис не почато."
        return
    else:
        command += ["--gps", gps_port]
    RECORDINGS.mkdir(exist_ok=True)
    STATUS.unlink(missing_ok=True)
    with open(LOG, "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def stop() -> None:
    if running():
        process.send_signal(signal.SIGINT)


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def hint(status: dict | None) -> tuple[str, str]:
    """(text, class) of the big line: what to do now."""
    global went
    if status is None:
        return ("Підключаю давачі…", "wait") if running() else ("Запис не йде", "idle")
    if status["state"] == "done":
        return f"Запис закінчено {status['message']}".strip(), "idle"
    if not running():
        return "sensor.multi зупинився — дивіться журнал нижче", "bad"
    if status["state"] == "connecting":
        return "Стійте на старті: давачі підключаються", "wait"
    gps = status["gps"]
    if went:
        return ("Можна йти", "go") if gps is None or gps["fix"] else ("Ідіть далі; GPS загубив фікс", "bad")
    if gps is not None and not gps["fix"]:
        return "Стійте на старті: чекаємо фікс GPS", "wait"
    left = STAND_S - (time.time() - max(status["connected_at"], gps["fix_since"] if gps else 0))
    if left > 0:
        return f"Стійте нерухомо ще {left:.0f} с", "wait"
    went = True
    return "Можна йти", "go"


def fragment() -> str:
    try:
        status = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else None
    except (OSError, json.JSONDecodeError):
        status = None
    text, kind = hint(status)
    parts = [f'<p class="hint {kind}">{html.escape(text)}</p>']
    if notice:
        parts.append(f'<p class="no">{html.escape(notice)}</p>')
    if status:
        if status["state"] == "recording" and status["connected_at"]:
            elapsed = time.time() - status["connected_at"]
            parts.append(f"<p>Запис {clock(elapsed)} з {clock(status['duration_s'])}</p>")
        parts.append("<table><tr><th>Давач</th><th>Стан</th><th>Втрати</th><th>Розриви</th>"
                     "<th>Батарея</th></tr>")
        for s in status["sensors"]:
            streaming = s["recording"] and s["last_frame_s"] is not None and s["last_frame_s"] < 1.0
            if status["state"] == "done":
                state = f"{s['frames']} кадрів"
            elif streaming:
                state = '<span class="ok">● пише</span>'
            else:
                state = f'<span class="no">✗ {html.escape(s["last_event"] or "немає даних")}</span>'
            lost = 100 * s["lost"] / (s["frames"] + s["lost"]) if s["frames"] else 0.0
            volts = s["battery_v"]
            battery = "—" if volts is None else \
                f'<span class="{"no" if volts < BATTERY_LOW_V else "ok"}">{battery_percentage(round(volts * 100))} % ' \
                f'({volts:.2f} В)</span>'
            parts.append(f"<tr><td>{html.escape(NAMES.get(s['name'], s['name']))}</td><td>{state}</td><td>{lost:.1f} %</td>"
                         f"<td>{s['disconnects']}</td><td>{battery}</td></tr>")
        parts.append("</table>")
        gps = status["gps"]
        if gps is not None:
            sigma = f", σ {gps['sigma_m']:.1f} м" if gps["sigma_m"] is not None else ""
            hdop = f", HDOP {gps['hdop']:.1f}" if gps["hdop"] is not None else ""
            fix = "ok" if gps["fix"] else "no"
            parts.append(f'<p>GPS: <span class="{fix}">{html.escape(gps["fix_text"])}</span>, '
                         f"супутників {gps['satellites']}{hdop}{sigma}</p>")
        parts.append(f"<p>Папка: {html.escape(Path(status['folder']).name)}</p>")
    return "\n".join(parts)


def log_tail() -> str:
    if not LOG.exists():
        return ""
    tail = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
    return f"<pre>{html.escape(chr(10).join(tail))}</pre>"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/state":
            self.reply(fragment())
        elif self.path == "/log":
            self.reply(log_tail())
        elif self.path == "/status.json":
            self.reply(STATUS.read_text(encoding="utf-8") if STATUS.exists() else "{}", "application/json")
        else:
            self.reply(PAGE)

    def do_POST(self) -> None:
        form = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if self.path == "/start":
            try:
                minutes = min(max(float(form.get("minutes", ["15"])[0]), 1.0), 120.0)
            except ValueError:
                minutes = 15.0
            start(minutes, "gps" in form)
        elif self.path == "/stop":
            stop()
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def reply(self, text: str, kind: str = "text/html; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass  # the page asks every 2 s: no log line for each


def main() -> None:
    global gps_port
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Web page to run and watch a recording")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--gps", default=gps_port, help="GPS port (default: /dev/ttyACM0)")
    args = parser.parse_args()
    gps_port = args.gps
    # Started in the background (… &), a process ignores SIGINT and so would sensor.multi: "Зупинити"
    # would do nothing. With a handler here the recording gets the default again.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    server = ThreadingHTTPServer(("", args.port), Handler)
    print(f"Сторінка: http://{socket.gethostname()}:{args.port} (або IP-адреса Raspberry)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop()


if __name__ == "__main__":
    main()
