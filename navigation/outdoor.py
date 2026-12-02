#!/usr/bin/env python3
"""An outdoor recording on a map without GPS (2026-11-29: the GPS had no fix).

    python -m navigation.outdoor recordings/outdoor/20261129_154007 --start-ns 2514914240155 \
        --start-clock 16:21:30 --lat 49.800792 --lon 24.015297 [--gps recordings/outdoor/20261129_154007/phone.gpx]

The feet (navigation.fusion, variant ekf+mag: the middle between them and each foot)
give the shape of the walk; a 6-axis heading starts at 0, so north comes from the
compass of the feet (Fusion.north: the compass offset of the right foot and the magnetic
declination, +7.2° in Lviv in 2026, IGRF-14) — the system alone, no GPS. Without +mag, or with
--torso-north (as before 2026-11-30), from the torso: its step-and-heading path
(navigation/pdr.py) has the heading of its magnetometer (TORSO_AHRS), so the middle of
the feet is turned onto it over the first --fit-min minutes after the start, then by the
declination. The position comes from the start point read on the map (--lat, --lon):
the middle of the feet at --start-ns (the Pi clock, time.perf_counter_ns; --start-clock
is the wall time of that moment, for the times of the stops).

Writes into the session folder:
- outdoor.png — the walk on OpenStreetMap tiles (cached in recordings/outdoor/tiles);
- outdoor.html — the same in a browser (Leaflet), the stops with their times;
- stops.csv — every stop after the start: number, wall time, minutes from the start,
  duration, lat, lon — to find the checkpoints on the map by the times of the photos;
- walk.gpx — the middle between the feet after the start, a point a second with its UTC
  time (--start-clock is taken in this computer's time zone, --date from the folder name):
  the format of a phone track, to open both in one map app. With --gps (a phone track)
  both are cut to the time they share — walk.gpx and <name>_cut.gpx — and the distance
  between them at the points of the phone is printed: only a check, nothing is fitted.
These files show where the walk began (the home): local only, not for the thesis.
"""

import argparse
import copy
import csv
import io
import json
import math
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np

from navigation.errors import fit_rotation, place, stops, turn
from navigation.fusion import DECLINATION_DEG, Fusion, load_session, summarize

EARTH_M = 6371000.0
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "pps-lite-research-plot/0.1"   # the OSM tile policy wants a real client name
GPX_NS = {"g": "http://www.topografix.com/GPX/1/1"}


def run(folder: Path, variant: str):
    """The fusion with its object kept (navigation.fusion.run keeps only the summary)."""
    session = load_session(folder)
    profiles = {role: profile for role, (_, profile, _) in session.items()}
    fusion = Fusion(variant, profiles)
    events = sorted(((s.t, k, role, s) for role, (_, _, samples) in session.items()
                     for k, s in enumerate(samples)), key=lambda e: (e[0], e[1]))
    for _, _, role, s in events:
        fusion(role, copy.copy(s))
    return fusion, summarize(folder, variant, fusion)


def to_latlon(xy: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """East, north (m) from (lat0, lon0) -> (lat, lon); a flat Earth is enough for a few km."""
    lat = lat0 + np.degrees(xy[:, 1] / EARTH_M)
    lon = lon0 + np.degrees(xy[:, 0] / (EARTH_M * math.cos(math.radians(lat0))))
    return np.column_stack([lat, lon])


def to_local(latlon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """(lat, lon) -> east, north (m) from (lat0, lon0): the inverse of to_latlon."""
    return np.column_stack([np.radians(latlon[:, 1] - lon0) * EARTH_M * math.cos(math.radians(lat0)),
                            np.radians(latlon[:, 0] - lat0) * EARTH_M])


def read_gpx(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Times (s since the epoch) and (lat, lon) of the points of a GPX track (a phone, a GPS logger)."""
    points = ET.parse(path).getroot().findall(".//g:trkpt", GPX_NS)
    times = np.array([datetime.fromisoformat(p.find("g:time", GPX_NS).text.strip().replace("Z", "+00:00")).timestamp()
                      for p in points])
    return times, np.array([[float(p.get("lat")), float(p.get("lon"))] for p in points])


def write_gpx(path: Path, name: str, times: np.ndarray, latlon: np.ndarray) -> None:
    """A GPX 1.1 track as a phone writes one: a point (lat, lon, UTC time) per time (s since the epoch)."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<gpx version="1.1" creator="pps-lite navigation.outdoor" xmlns="http://www.topografix.com/GPX/1/1">',
             f"<trk><name>{escape(name)}</name><trkseg>"]
    for time, (lat, lon) in zip(times, latlon):
        stamp = datetime.fromtimestamp(float(time), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        lines.append(f'<trkpt lat="{lat:.7f}" lon="{lon:.7f}"><time>{stamp}</time></trkpt>')
    lines += ["</trkseg></trk>", "</gpx>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tile_xy(lat: np.ndarray, lon: np.ndarray, z: int) -> tuple[np.ndarray, np.ndarray]:
    """Web Mercator: (lat, lon) -> global tile coordinates at zoom z (fractional)."""
    n = 2 ** z
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    lat_r = np.radians(lat)
    y = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def tiles(lat: np.ndarray, lon: np.ndarray, cache: Path, max_tiles: int = 30) -> tuple:
    """The stitched OSM image around the points and its zoom and first tile."""
    for z in range(17, 10, -1):
        x, y = tile_xy(lat, lon, z)
        x0, x1, y0, y1 = int(x.min()) , int(x.max()), int(y.min()), int(y.max())
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= max_tiles:
            break
    cache.mkdir(parents=True, exist_ok=True)
    image = np.ones(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            path = cache / f"{z}_{tx}_{ty}.png"
            if not path.exists():
                request = urllib.request.Request(TILE_URL.format(z=z, x=tx, y=ty), headers={"User-Agent": USER_AGENT})
                path.write_bytes(urllib.request.urlopen(request, timeout=20).read())
            tile = plt.imread(io.BytesIO(path.read_bytes()), format="png")[:, :, :3]
            image[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = tile
    return image, z, x0, y0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="An outdoor recording on a map without GPS")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start-ns", type=int, required=True, help="the start, Pi clock (perf_counter_ns)")
    parser.add_argument("--start-clock", default="16:21:30", help="wall time of --start-ns, HH:MM:SS")
    parser.add_argument("--lat", type=float, required=True, help="the start point, °")
    parser.add_argument("--lon", type=float, required=True, help="the start point, °")
    parser.add_argument("--variant", default="ekf+mag")
    parser.add_argument("--torso-north", action="store_true", help="north from the torso, not from the compass of the feet")
    parser.add_argument("--fit-min", type=float, default=20.0, help="minutes after the start to turn the feet onto the torso")
    parser.add_argument("--declination", type=float, default=DECLINATION_DEG, help="magnetic declination, ° east")
    parser.add_argument("--date", help="the day of --start-clock, YYYY-MM-DD (default: from the folder name)")
    parser.add_argument("--gps", type=Path, help="a GPX track to compare with (a phone): only a check, nothing fitted")
    args = parser.parse_args()

    fusion, result = run(args.folder, args.variant)
    t, middle, both = result["t"], result["middle"], result["both"]
    start = args.start_ns / 1e9
    # the start point: where the middle of the feet was at --start-ns (2026-11-29 the walk began at once)
    origin = np.array([np.interp(start, t, middle[:, k]) for k in range(2)])
    magnetic = math.radians(-args.declination)       # magnetic -> true north (counter-clockwise turn)

    torso = None                                     # the torso path (magnetic north) after the start
    if fusion.pdr is not None and fusion.pdr_k is not None:
        step_t, path = fusion.pdr.path(fusion.pdr_k)
        at = path[1:]                                # the position after every step
        pdr_origin = path[np.searchsorted(step_t, start, side="right")]  # where the torso path was at the start
        torso = to_latlon(turn(at[step_t >= start] - pdr_origin, magnetic), args.lat, args.lon)
    north = fusion.north(args.declination)
    if north is not None and not args.torso_north:
        note = f"Північ — компас стоп: рамку повернуто на {math.degrees(north):+.1f}° (схилення {args.declination:+.1f}°)"
        source = "компас стоп"
    else:  # the middle of the feet turned onto the torso path after the start
        if torso is None:
            raise SystemExit("ні компаса стоп (+mag), ні шляху пояса (PDR): нема звідки взяти північ")
        fit = (step_t >= start) & (step_t <= start + args.fit_min * 60)
        estimated = np.column_stack([np.interp(step_t[fit], t, middle[:, k]) for k in range(2)]) - origin
        reference = at[fit] - pdr_origin
        angle = fit_rotation(estimated, reference)
        apart = np.linalg.norm(turn(estimated, angle) - reference, axis=1)
        north = angle + magnetic
        note = (f"Північ — за поясом: поворот {math.degrees(angle):+.1f}°, схилення {args.declination:+.1f}°; "
                f"середина від шляху пояса за перші {args.fit_min:.0f} хв: середня {apart.mean():.1f} м, "
                f"найбільша {apart.max():.1f} м")
        source = "магнітометр пояса"

    def geo(xy: np.ndarray) -> np.ndarray:
        return to_latlon(turn(xy - origin, north), args.lat, args.lon)

    walk = t >= start
    tracks = {"середина між стопами": geo(middle)}
    for role, name in (("right_foot", "права стопа"), ("left_foot", "ліва стопа")):
        foot = result["feet"][role]
        tracks[name] = geo(np.column_stack([np.interp(t, foot["t"], foot["p"][:, k]) for k in range(2)]))

    # stops after the start, with wall times
    clock0 = datetime.strptime(args.start_clock, "%H:%M:%S")
    p3 = np.column_stack([middle, np.zeros(len(t))])
    found = [(a, b) for a, b in stops(t, both, p3) if t[b - 1] >= start]
    rows = []
    for number, (a, b) in enumerate(found, 1):
        lat, lon = geo(place(both, p3, a, b)[None])[0]
        wall = (clock0 + timedelta(seconds=float(t[a] - start))).strftime("%H:%M:%S")
        rows.append({"номер": number, "час": wall, "хв від старту": round(float(t[a] - start) / 60, 1),
                     "стояв, с": round(float(t[b - 1] - t[a]), 1), "широта": round(float(lat), 6),
                     "довгота": round(float(lon), 6)})
    with open(args.folder / "stops.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["номер"])
        writer.writeheader()
        writer.writerows(rows)

    feet = result["feet"]
    distance = {role: float(np.sum(np.linalg.norm(np.diff(feet[role]["p"][feet[role]["t"] >= start], axis=0), axis=1)))
                for role in feet}
    minutes = (t[-1] - start) / 60
    print(f"{args.folder.name}: від старту {minutes:.0f} хв; пройдено (рух стопи після старту): "
          + ", ".join(f"{role} {d:.0f} м" for role, d in distance.items()))
    print(note)
    print(f"Зупинок після старту: {len(rows)} → {args.folder / 'stops.csv'}")

    # the walk as a GPX track (a point a second, UTC), like the one of a phone; with --gps both cut to the
    # time they share and compared at the points of the phone
    day = datetime.strptime(args.date, "%Y-%m-%d") if args.date else datetime.strptime(args.folder.name[:8], "%Y%m%d")
    wall0 = datetime.combine(day.date(), clock0.time()).astimezone()  # --start-clock: this computer's time zone
    epoch0 = wall0.timestamp() - start                                # Pi clock (s) -> s since the epoch
    a, b = start, t[-1]
    if args.gps:
        gps_times, gps_latlon = read_gpx(args.gps)
        a, b = max(a, gps_times[0] - epoch0), min(b, gps_times[-1] - epoch0)
        if a >= b:
            raise SystemExit(f"{args.gps}: трек не перетинається з записом у часі")
    grid = np.arange(a, b, 1.0)
    walk_latlon = geo(np.column_stack([np.interp(grid, t, middle[:, k]) for k in range(2)]))
    write_gpx(args.folder / "walk.gpx", f"{args.folder.name}: середина між стопами, північ — {source}",
              grid + epoch0, walk_latlon)
    span = " – ".join((wall0 + timedelta(seconds=float(x - start))).strftime("%H:%M:%S") for x in (a, b))
    print(f"Трек: {args.folder / 'walk.gpx'} ({span}, точка на секунду)")
    if args.gps:
        inside = (gps_times - epoch0 >= a) & (gps_times - epoch0 <= b)
        cut = args.folder / f"{args.gps.stem}_cut.gpx"
        write_gpx(cut, f"{args.gps.stem}: {span}", gps_times[inside], gps_latlon[inside])
        at = gps_times[inside] - epoch0
        ours = geo(np.column_stack([np.interp(at, t, middle[:, k]) for k in range(2)]))
        theirs = to_local(gps_latlon[inside], args.lat, args.lon)
        errors = np.linalg.norm(to_local(ours, args.lat, args.lon) - theirs, axis=1)
        walked = float(np.sum(np.linalg.norm(np.diff(theirs[::5], axis=0), axis=1)))
        print(f"Порівняння з {args.gps.name} у тих самих межах ({cut.name}), лише перевірка — нічого не підігнано: "
              f"середня {errors.mean():.0f} м, найбільша {errors.max():.0f} м, у кінці {errors[-1]:.0f} м "
              f"({100 * errors[-1] / max(walked, 1):.1f} % з {walked:.0f} м); на старті {errors[0]:.0f} м")

    # the map: OSM tiles + the tracks (before the start — grey)
    everything = np.vstack([track for track in tracks.values()] + ([torso] if torso is not None else []))
    image, z, x0, y0 = tiles(everything[:, 0], everything[:, 1], args.folder.parent / "tiles")
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(image, extent=(0, image.shape[1], image.shape[0], 0))
    colors = {"середина між стопами": "tab:blue", "права стопа": "tab:red", "ліва стопа": "tab:green"}
    for name, track in tracks.items():
        x, y = tile_xy(track[:, 0], track[:, 1], z)
        x, y = (x - x0) * 256, (y - y0) * 256
        width = 2.0 if name.startswith("середина") else 0.8
        ax.plot(x[~walk], y[~walk], color="0.5", linewidth=0.8, linestyle="--")
        ax.plot(x[walk], y[walk], color=colors[name], linewidth=width, label=name)
    if torso is not None:
        x, y = tile_xy(torso[:, 0], torso[:, 1], z)
        ax.plot((x - x0) * 256, (y - y0) * 256, color="tab:purple", linewidth=0.8, linestyle=":",
                label="пояс сам (PDR, курс з магнітометра)")
    for row in rows:
        sx, sy = tile_xy(np.array([row["широта"]]), np.array([row["довгота"]]), z)
        ax.plot((sx - x0) * 256, (sy - y0) * 256, "o", color="black", markersize=4)
        ax.annotate(str(row["номер"]), ((sx[0] - x0) * 256, (sy[0] - y0) * 256), fontsize=7,
                    textcoords="offset points", xytext=(3, 3))
    sx, sy = tile_xy(np.array([args.lat]), np.array([args.lon]), z)
    ax.plot((sx - x0) * 256, (sy - y0) * 256, "k*", markersize=14, label="старт (з карти)")
    ax.set_axis_off()
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"{args.folder.name}: без GPS; північ — {source}; сіре — до старту")
    fig.tight_layout()
    fig.savefig(args.folder / "outdoor.png", dpi=110)
    plt.close(fig)

    # the same in a browser
    lines = {name: track[walk][::50].round(6).tolist() for name, track in tracks.items()}
    lines["до старту"] = tracks["середина між стопами"][~walk][::50].round(6).tolist()
    page = HTML.replace("__LINES__", json.dumps(lines, ensure_ascii=False)) \
               .replace("__STOPS__", json.dumps(rows, ensure_ascii=False)) \
               .replace("__START__", json.dumps([args.lat, args.lon]))
    (args.folder / "outdoor.html").write_text(page, encoding="utf-8")
    print(f"Карта: {args.folder / 'outdoor.png'}, {args.folder / 'outdoor.html'}")


HTML = """<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>Прогулянка без GPS</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html, body, #map { height: 100%; margin: 0; }</style></head><body><div id="map"></div><script>
const lines = __LINES__, stops = __STOPS__, start = __START__;
const map = L.map("map");
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            {maxZoom: 19, attribution: "© OpenStreetMap"}).addTo(map);
const colors = {"середина між стопами": "blue", "права стопа": "red", "ліва стопа": "green", "до старту": "gray"};
const layers = {};
for (const [name, points] of Object.entries(lines)) {
  layers[name] = L.polyline(points, {color: colors[name], weight: name.startsWith("середина") ? 4 : 2,
                                     dashArray: name === "до старту" ? "6 6" : null}).addTo(map);
}
for (const s of stops) {
  L.circleMarker([s["широта"], s["довгота"]], {radius: 5, color: "black"}).addTo(map)
   .bindPopup(`№${s["номер"]}: ${s["час"]} (${s["хв від старту"]} хв від старту), стояв ${s["стояв, с"]} с`);
}
L.marker(start).addTo(map).bindPopup("старт (з карти)");
L.control.layers(null, layers).addTo(map);
map.fitBounds(layers["середина між стопами"].getBounds());
</script></body></html>
"""


if __name__ == "__main__":
    main()
