#!/usr/bin/env python3
"""Follow an outdoor recording while it is being made: copy what the Pi has written so far
and compare it with the GPS.

    python -m navigation.follow                     # copy the newest session of the Pi, say how long it is
    python -m navigation.follow --from-s 905        # the experiment starts 905 s into the record:
                                                    # every 10 min copy, cut, navigation.track --variants ekf
    python -m navigation.follow --from-s 905 --once

The record is made by sensor.web on the Pi (outdoors: the phone hotspot and Tailscale). Nothing
on the Pi is changed: only the new bytes of every file are read (tail -c over ssh -C), so a check
costs little mobile traffic. The copy goes to recordings/outdoor/<session>/. The part after
--from-s (seconds from the first frame of the right foot; the record may start at home and that
part is never compared or shown) goes to recordings/outdoor/<session>/live/, without a last line
that is still being written. navigation.track then gives the middle of the feet and each foot
against the GPS; its plot is live/track.png.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "pps-lite/recordings/multi"   # from the home of the user on the Pi


def ssh(host: str, command: str) -> bytes:
    result = subprocess.run(["ssh", "-C", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, command],
                            capture_output=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"ssh: код {result.returncode}")
    return result.stdout


def sync(host: str, session: str, local: Path) -> None:
    """Append to the local copy what every file of the session has gained."""
    local.mkdir(parents=True, exist_ok=True)
    for line in ssh(host, f"cd {REMOTE}/{session} && stat -c '%s %n' *.csv").decode().splitlines():
        size, name = line.split(" ", 1)
        path = local / name
        have = path.stat().st_size if path.exists() else 0
        if int(size) > have:
            data = ssh(host, f"tail -c +{have + 1} '{REMOTE}/{session}/{name}'")
            with open(path, "ab") as file:
                file.write(data)


def rows(path: Path) -> tuple[bytes, list[bytes]]:
    """Header and the complete rows (the last line may be still being written)."""
    lines = path.read_bytes().split(b"\n")
    return lines[0], lines[1:-1]


def host_ns(row: bytes) -> int:
    return int(row.split(b",", 1)[0])


def cut(local: Path, live: Path, start_ns: int) -> None:
    """Every file of the session from start_ns on."""
    live.mkdir(exist_ok=True)
    for path in local.glob("*.csv"):
        header, data = rows(path)
        keep = [row for row in data if row.strip() and host_ns(row) >= start_ns]
        (live / path.name).write_bytes(b"\n".join([header, *keep]) + b"\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Follow an outdoor recording while it is being made")
    parser.add_argument("--pi", default="pushko@100.99.224.17", help="user@address of the Pi (Tailscale)")
    parser.add_argument("--session", help="folder of the record on the Pi (default: the newest)")
    parser.add_argument("--from-s", type=float, help="the experiment starts this many s after the first frame")
    parser.add_argument("--every", type=float, default=10.0, help="min between two checks")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    session = args.session or ssh(args.pi, f"ls -t {REMOTE} | head -1").decode().strip()
    local = ROOT / "recordings" / "outdoor" / session
    while True:
        stamp = time.strftime("%H:%M:%S")
        try:
            sync(args.pi, session, local)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"{stamp} не вдалося скопіювати: {error}", flush=True)
        else:
            right = next(local.glob("right_foot_*[0-9A-F].csv"), None)
            if right is None:
                print(f"{stamp} {session}: ще немає даних правої стопи", flush=True)
            else:
                _, data = rows(right)
                first, last = host_ns(data[0]), host_ns(data[-1])
                print(f"{stamp} {session}: запис {(last - first) / 1e9 / 60:.1f} хв", flush=True)
                if args.from_s is not None and (last - first) / 1e9 > args.from_s + 60:
                    live = local / "live"
                    cut(local, live, first + int(args.from_s * 1e9))
                    result = subprocess.run([sys.executable, "-m", "navigation.track", str(live.relative_to(ROOT)),
                                             "--variants", "ekf"],
                                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
                    lines = [line for line in result.stdout.splitlines()
                             if line.startswith(("| `", "recordings", "GPS сам"))]
                    if result.returncode != 0:
                        lines.append((result.stderr.strip().splitlines() or ["navigation.track: помилка"])[-1])
                    print("\n".join(f"{stamp}   {line}" for line in lines), flush=True)
        if args.once:
            break
        time.sleep(args.every * 60)


if __name__ == "__main__":
    main()
