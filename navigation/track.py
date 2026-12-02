#!/usr/bin/env python3
"""Trajectories against the GPS track outdoors (iteration 3, E4).

    python -m navigation.track recordings/multi/<session>
    python -m navigation.track <session> --variants ekf ekf+range+torso ekf+mag

A session of `sensor.multi --gps`: the files of the three sensors and gps.csv,
all on one clock (host_ns). The GPS (u-blox M8, 2-5 m) is only the
reference: the navigation does not use it. Compared:

- every variant of navigation.fusion — the middle between the feet;
  variants without fusion steps (ins, ekf) also each foot alone;
- the torso alone (PDR), if it was recorded.

How:
- start: the GPS positions while standing at the start (before the first
  step), averaged; every trajectory starts there;
- the heading: with the compass of the feet (+mag) the trajectory knows north
  itself (Fusion.north) and is compared as it is, nothing turned; otherwise
  the heading of a 6-axis orientation is not tied to the north, so it is
  turned about the start by the first --align-m (100) m of walking only — as
  a user would know where they set off: the later errors show the whole
  heading drift (a 2-3 m GPS error over 100 m is already a 1-2° wrong start
  heading). Until 2026-11-30 the default was the turn fitted on the whole
  track: a look at the answer that hid the drift — removed;
- errors at every GPS second: mean, RMS, max;
- at the stops (both feet stand at least STOP_S): the GPS averaged over the
  stop, so its noise averages out; the last stop is "at the end";
- heading drift: on straight pieces of SEGMENT_M the direction of the
  trajectory against the direction of the GPS; the slope of that difference
  over time (°/min) does not depend on how the trajectory was turned;
- the GPS alone: how far from the start its last stop is (on a closed route —
  how good the reference itself is) and its σ (GST).

Plots: <session>/track.png — top view, the error over time, the heading
difference over time.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from navigation.errors import fit_rotation, turn
from navigation.fusion import run, updates_text
from sensor.gps import read_track

VARIANTS = ["ins", "ekf", "ekf+range", "ekf+range+straight+parallel", "ekf+range+torso"]
EARTH_M = 6371000.0
STOP_S = 3.0          # s: both feet stand this long — a stop on the route
SEGMENT_M = 30.0      # m: length of a straight piece for the heading
STRAIGHT = 1.05       # a piece is straight when its path is at most this much longer than its chord
MOVE_M = 1.0          # m: the walk starts when the person is this far from the start
GPS_STEP_S = 5.0      # s: the GPS distance is summed over positions this far apart (its noise would add length)


def local(track: dict) -> np.ndarray:
    """East, north (m) from the first position: a flat Earth is enough for a few km."""
    lat0, lon0 = np.radians(track["lat"][0]), np.radians(track["lon"][0])
    east = (np.radians(track["lon"]) - lon0) * np.cos(lat0) * EARTH_M
    north = (np.radians(track["lat"]) - lat0) * EARTH_M
    return np.column_stack([east, north])


def stops(t: np.ndarray, both: np.ndarray, after: float) -> list[tuple[float, float]]:
    """(start, end) of every time both feet stood at least STOP_S, after the walk started."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], both.astype(int), [0]])))
    return [(t[a], t[b - 1]) for a, b in zip(edges[::2], edges[1::2])
            if t[b - 1] - t[a] >= STOP_S and t[b - 1] > after]


def gps_distance(t: np.ndarray, xy: np.ndarray) -> float:
    keep = [0]
    for k in range(1, len(t)):
        if t[k] - t[keep[-1]] >= GPS_STEP_S:
            keep.append(k)
    return float(np.sum(np.linalg.norm(np.diff(xy[keep], axis=0), axis=1)))


def heading_pieces(t: np.ndarray, estimated: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(time, difference °) for straight pieces of SEGMENT_M: direction of the trajectory minus
    direction of the GPS."""
    pieces, i = [], 0
    while i < len(t) - 1:
        far = np.flatnonzero(np.linalg.norm(reference[i + 1:] - reference[i], axis=1) >= SEGMENT_M)
        if not len(far):
            break
        j = i + 1 + far[0]
        chord = estimated[j] - estimated[i]
        length = np.sum(np.linalg.norm(np.diff(estimated[i:j + 1], axis=0), axis=1))
        if np.linalg.norm(chord) > 0 and length <= STRAIGHT * np.linalg.norm(chord):
            g = reference[j] - reference[i]
            angle = np.arctan2(chord[0] * g[1] - chord[1] * g[0], chord @ g)
            pieces.append(((t[i] + t[j]) / 2, -np.degrees(angle)))
        i = j
    return np.array(pieces).reshape(-1, 2)


class Reference:
    """The GPS track in metres from the start, and the start itself."""

    def __init__(self, folder: Path, walk_start: float) -> None:
        track = read_track(folder / "gps.csv")
        if len(track["t"]) < 10:
            raise SystemExit(f"{folder / 'gps.csv'}: майже немає положень з фіксом ({len(track['t'])})")
        xy = local(track)
        standing = track["t"] <= walk_start
        if standing.sum() >= 3:
            self.start_t = float(np.median(track["t"][standing]))
            origin = np.median(xy[standing], axis=0)
        else:  # no fix while standing at the start: the first position after it
            self.start_t = float(track["t"][0])
            origin = xy[0]
        self.t, self.xy, self.sigma = track["t"], xy - origin, track["sigma"]
        self.standing = int(standing.sum())

    def mean(self, a: float, b: float) -> np.ndarray | None:
        inside = (self.t >= a) & (self.t <= b)
        return self.xy[inside].mean(axis=0) if inside.sum() >= 2 else None


def evaluate(label: str, at, distance: float, ref: Reference, walk_start: float, route_stops: list,
             walked_at, align_m: float, north: float | None = None) -> dict:
    """at(times) -> positions (N, 2) of a trajectory; walked_at(times) -> walked distance, m; north: its
    turn to true north (the compass of the feet), else turned by the first align_m of walking."""
    times = ref.t
    estimated = at(times) - at(np.array([ref.start_t]))[0]
    if north is not None:
        angle = north
    else:
        fit = (times > walk_start) & (walked_at(times) <= align_m)
        angle = fit_rotation(estimated[fit], ref.xy[fit])
    fitted = turn(estimated, angle)
    walking = times > walk_start
    errors = np.linalg.norm(fitted - ref.xy, axis=1)[walking]
    at_stops = []
    for a, b in route_stops:
        gps, inside = ref.mean(a, b), (times >= a) & (times <= b)
        if gps is not None:
            at_stops.append(float(np.linalg.norm(fitted[inside].mean(axis=0) - gps)))
    pieces = heading_pieces(times[walking], fitted[walking], ref.xy[walking])
    # unwrapped: a foot drifting 4-6 °/min turns past ±180° in an hour (2026-11-29: -332° and +454°)
    slope = (np.polyfit(pieces[:, 0] / 60, np.degrees(np.unwrap(np.radians(pieces[:, 1]))), 1)[0]
             if len(pieces) >= 3 else np.nan)
    end = at_stops[-1] if at_stops else float(errors[-1])
    return {"label": label, "t": times[walking], "errors": errors, "fitted": fitted, "angle": np.degrees(angle),
            "heading": "компас стоп" if north is not None else f"перші {align_m:.0f} м",
            "distance": distance, "mean": float(errors.mean()), "rms": float(np.sqrt(np.mean(errors ** 2))),
            "max": float(errors.max()), "stops": np.array(at_stops), "end": end, "pieces": pieces, "slope": slope}


def interpolator(t: np.ndarray, p: np.ndarray):
    return lambda times: np.column_stack([np.interp(times, t, p[:, k]) for k in range(2)])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Trajectories against the GPS track")
    parser.add_argument("folder", type=Path, help="a session of sensor.multi --gps")
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--align-m", type=float, default=100.0,
                        help="without the compass of the feet: the start heading from the first M m of walking")
    args = parser.parse_args()
    if args.align_m <= 0:
        raise SystemExit("--align-m має бути > 0: курс за всім треком — це підгонка під відповідь")
    if not (args.folder / "gps.csv").exists():
        raise SystemExit(f"{args.folder}: немає gps.csv (запис sensor.multi --gps)")

    with Pool(min(len(args.variants), 6)) as pool:
        results = pool.map(run, [(args.folder, variant, 0.0, False) for variant in args.variants])

    first = results[0]
    moved = np.flatnonzero(np.linalg.norm(first["middle"] - first["middle"][0], axis=1) > MOVE_M)
    walk_start = float(first["t"][moved[0]]) if len(moved) else float(first["t"][0])
    ref = Reference(args.folder, walk_start)
    route_stops = stops(first["t"], first["both"], walk_start)
    walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(first["middle"], axis=0), axis=1))])

    def walked_at(times: np.ndarray) -> np.ndarray:
        return np.interp(times, first["t"], walked) - np.interp(walk_start, first["t"], walked)

    rows = []
    for r in results:
        feet = r["feet"]
        distance = float(np.mean([feet[role]["distance"] for role in feet]))
        rows.append(evaluate(f"{r['variant']}: середина", interpolator(r["t"], r["middle"]), distance, ref,
                             walk_start, route_stops, walked_at, args.align_m, r["north"]))
        if "+" not in r["variant"].partition(":")[0]:
            for role, name in (("right_foot", "права"), ("left_foot", "ліва")):
                rows.append(evaluate(f"{r['variant']}: {name} стопа", interpolator(feet[role]["t"], feet[role]["p"]),
                                     feet[role]["distance"], ref, walk_start, route_stops, walked_at, args.align_m,
                                     r["north"]))
    pdr = next((r["pdr"] for r in results if "pdr" in r), None)
    if pdr is not None:
        def pdr_at(times: np.ndarray) -> np.ndarray:
            return pdr["path"][np.searchsorted(pdr["t"], times, side="right")]
        rows.append(evaluate("пояс сам (PDR)", pdr_at, pdr["distance"], ref, walk_start, route_stops,
                             walked_at, args.align_m))

    walking = ref.t > walk_start
    gps_stops = [ref.mean(a, b) for a, b in route_stops]
    gps_stops = [g for g in gps_stops if g is not None]
    gps_walked = gps_distance(ref.t[walking], ref.xy[walking])
    minutes = (ref.t[-1] - walk_start) / 60
    print(f"{args.folder}: ходьба {minutes:.1f} хв, GPS {len(ref.t)} положень з фіксом "
          f"({ref.standing} на старті), σ медіана {np.nanmedian(ref.sigma):.1f} м, "
          f"пройдено за GPS ≈ {gps_walked:.0f} м; зупинок {len(route_stops)}")
    if gps_stops:
        print(f"GPS сам: остання зупинка за {np.linalg.norm(gps_stops[-1]):.1f} м від старту "
              "(на замкненому маршруті — похибка самого еталона)")
    print(f"Старт — GPS на старті. Курс: з компасом стоп (`+mag`) — його північ, нічого не підганяється; "
          f"без нього — за першими {args.align_m:.0f} м ходьби.\n")
    print("| Варіант | Курс | Пройдено, м | Щосекунди: середня / СКВ / найбільша, м | У зупинках: середня / найбільша, м "
          "| У кінці, м (% пройденого) | Дрейф курсу, °/хв |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        stops_text = f"{row['stops'].mean():.1f} / {row['stops'].max():.1f}" if len(row["stops"]) else "—"
        slope = "—" if np.isnan(row["slope"]) else f"{row['slope']:+.2f}"
        print(f"| `{row['label']}` | {row['heading']} | {row['distance']:.0f} | {row['mean']:.1f} / {row['rms']:.1f} / {row['max']:.1f} "
              f"| {stops_text} | {row['end']:.1f} ({100 * row['end'] / row['distance']:.1f} %) | {slope} |")
    print("\nПоправки злиття: " + "; ".join(f"`{r['variant']}`: {updates_text(r)}" for r in results))

    fig = plt.figure(figsize=(16, 8))
    top = fig.add_subplot(1, 2, 1)
    top.plot(ref.xy[:, 0], ref.xy[:, 1], ".", color="0.6", markersize=3, label="GPS")
    for g in gps_stops:
        top.plot(*g, "s", color="0.3", markersize=5)
    for row in rows:
        if "стопа" not in row["label"]:
            style = "--" if "PDR" in row["label"] else "-"
            top.plot(row["fitted"][:, 0], row["fitted"][:, 1], style, linewidth=0.9, label=row["label"])
    top.plot(0, 0, "k*", markersize=12)
    top.set_xlabel("схід, м")
    top.set_ylabel("північ, м")
    top.set_aspect("equal", adjustable="datalim")
    top.grid(True, alpha=0.3)
    top.legend(fontsize=8)
    error_ax = fig.add_subplot(2, 2, 2)
    heading_ax = fig.add_subplot(2, 2, 4, sharex=error_ax)
    for row in rows:
        if "стопа" in row["label"]:
            continue
        error_ax.plot((row["t"] - walk_start) / 60, row["errors"], linewidth=0.8, label=row["label"])
        if len(row["pieces"]):
            heading_ax.plot((row["pieces"][:, 0] - walk_start) / 60, row["pieces"][:, 1], ".-", linewidth=0.6,
                            markersize=3, label=row["label"])
    error_ax.set_ylabel("відстань до GPS, м")
    error_ax.grid(True, alpha=0.3)
    error_ax.legend(fontsize=7)
    heading_ax.set_xlabel("час від початку ходьби, хв")
    heading_ax.set_ylabel(f"курс − курс GPS на {SEGMENT_M:.0f} м, °")
    heading_ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = args.folder / "track.png"
    fig.savefig(out, dpi=100)
    print(f"\nГрафік: {out}")


if __name__ == "__main__":
    main()
