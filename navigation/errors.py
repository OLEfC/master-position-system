"""Errors of a foot trajectory against the reference (ITERATION_2, T3).

The reference is marks on the floor measured with a tape. Two small JSON files:

    recordings/t3/marks.json          the marks, m:   {"marks": {"1": [0, 0], "2": [5.2, 0], ...}}
    recordings/t3/<session>/route.json  the marks stood on, in order:
                                        {"stops": [1, 2, 3, 4, 1]}
                                        {"stops": [1, 1], "laps": 4}   (laps of 1-2-3-4-1 without stops)
                                        {"stops": [1, 1], "laps": 3, "lap": [1, 2, 3, 2, 1]}   (any lap)

At every stop you stand with the toes on the mark's line facing the same way
as at the start, so a foot sensor is at the same place relative to the mark
every time. A stop is found by itself: a stance of at least STOP_S seconds.
Found stops are paired with the route by position (match): an extra or a
missed stop is left out, not shifting the later ones.

The heading of a 6-axis orientation is not tied to the room, so the trajectory
is turned about the start by the first leg only — as a user would: "the
corridor goes there" (the first stop at least 1 m from the start) — and then
compared with the marks as it is: the heading drift stays in the errors.
(Until 2026-11-30 the errors were also given with the turn fitted on all stops:
that is a look at the answer and hid part of the drift — removed.) Which found
stop is which mark is still found with the best turn (match): that only names
the stops, the errors do not use it; so does the scale (the trajectory is this
times the reference: the end of a there-and-back route does not see a wrong
step length, it cancels).
"""

import json
from pathlib import Path

import numpy as np

from common.quaternion import to_matrix

STOP_S = 1.5   # s, a stance at least this long is a stop on a mark
MERGE_M = 0.15  # m, stances closer than this are one (as min_step_m: a shorter move is not a step)
SAME_STOP_M = 0.5  # m, stops with less walked between them are one stop on the same mark


def load_route(csv_path: Path) -> dict | None:
    """The route of the session the recording belongs to, or None."""
    route_path = csv_path.parent / "route.json"
    marks_path = csv_path.parent.parent / "marks.json"
    if not route_path.exists():
        return None
    if not marks_path.exists():
        raise SystemExit(f"{route_path}: немає {marks_path}")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    marks = {int(k): np.array(v, float) for k, v in json.loads(marks_path.read_text(encoding="utf-8"))["marks"].items()}
    stops = route["stops"]
    route["points"] = np.array([marks[k] - marks[stops[0]] for k in stops])  # from the start mark
    route["start"] = marks[stops[0]]
    route["marks"] = marks
    if "laps" in route:
        # one lap: the marks of "lap" in order; without it — around all marks and back to the first
        loop = [marks[k] for k in route.get("lap", sorted(marks) + [min(marks)])]
        route["distance"] = route["laps"] * sum(np.linalg.norm(b - a) for a, b in zip(loop, loop[1:]))
    else:
        route["distance"] = sum(np.linalg.norm(b - a) for a, b in zip(route["points"], route["points"][1:]))
    return route


def stances(stance: np.ndarray, p: np.ndarray) -> list[tuple[int, int]]:
    """(first, last + 1) sample of every stance. Stances with less than MERGE_M of horizontal
    move between them are one: shifting the weight or turning on the spot breaks a long stand
    into pieces (2026-11-28: the start stood as five stances), a step moves the foot farther."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], stance.astype(int), [0]])))
    joined: list[tuple[int, int]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        if joined and np.linalg.norm(p[a, :2] - p[joined[-1][1] - 1, :2]) < MERGE_M:
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    return joined


def stops(t: np.ndarray, stance: np.ndarray, p: np.ndarray) -> list[tuple[int, int]]:
    """(first, last + 1) sample of every stop: a stance of at least STOP_S seconds. Two stops
    with less than SAME_STOP_M walked between them are one: the feet were put right on the
    mark again (2026-11-28, mark 5). Stops on different marks are metres apart."""
    result: list[tuple[int, int]] = []
    walked, previous = np.inf, None
    for a, b in stances(stance, p):
        if previous is not None:
            walked += np.linalg.norm(p[a, :2] - p[previous - 1, :2])
        previous = b
        if t[b - 1] - t[a] < STOP_S:
            continue
        if result and walked < SAME_STOP_M:
            result[-1] = (result[-1][0], b)
        else:
            result.append((a, b))
        walked = 0.0
    return result


def place(stance: np.ndarray, p: np.ndarray, a: int, b: int) -> np.ndarray:
    """Horizontal position of a stance or a stop (a, b): the median over its standing samples.
    Not the middle sample: joined pieces may have a gap of walking between them
    (2026-11-28: the middle of the feet went 1.5 m away and back between two stances at the end)."""
    standing = p[a:b, :2][stance[a:b]]
    return np.median(standing, axis=0) if len(standing) else p[(a + b) // 2, :2]


def stop_positions(t: np.ndarray, stance: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Horizontal position of every stop."""
    return np.array([place(stance, p, a, b) for a, b in stops(t, stance, p)]).reshape(-1, 2)


def stop_progress(t: np.ndarray, stance: np.ndarray, p: np.ndarray) -> np.ndarray:
    """For every stop (as in stop_positions): (time from the start, s; walked distance, m).
    The walked distance adds up the moves between consecutive stances."""
    periods = stances(stance, p)
    places = np.array([place(stance, p, a, b) for a, b in periods]).reshape(-1, 2)
    walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))])
    starts = [a for a, _ in periods]
    return np.array([(t[(a + b) // 2] - t[0], walked[np.searchsorted(starts, (a + b) // 2, side="right") - 1])
                     for a, b in stops(t, stance, p)]).reshape(-1, 2)


def fit_rotation(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Angle (rad) to turn the estimated points about the origin onto the reference best."""
    cross = np.sum(estimated[:, 0] * reference[:, 1] - estimated[:, 1] * reference[:, 0])
    dot = np.sum(estimated * reference)
    return float(np.arctan2(cross, dot)) if abs(cross) + abs(dot) > 1e-9 else 0.0


def turn(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return points[:, :2] @ np.array([[c, s], [-s, c]])


def subsequence(cost: np.ndarray) -> tuple[float, list[int]]:
    """cost[i, j]: rows — the shorter list, columns — the longer. Every row gets its own column,
    the columns grow with the rows (the order is kept); the least total cost and the column of
    every row."""
    n, m = cost.shape
    total = cost[0].copy()
    back = np.zeros((n, m), int)
    for i in range(1, n):
        best = np.minimum.accumulate(total)                                   # best[j] = min(total[:j + 1])
        where = np.maximum.accumulate(np.where(total == best, np.arange(m), 0))  # ... and its column
        total = cost[i] + np.concatenate([[np.inf], best[:-1]])               # only an earlier column before
        back[i] = np.concatenate([[0], where[:-1]])
    columns = [int(np.argmin(total))]
    for i in range(n - 1, 0, -1):
        columns.append(int(back[i, columns[-1]]))
    return float(total.min()), columns[::-1]


def match(estimated: np.ndarray, reference: np.ndarray, angle: float) -> tuple[float, list[tuple[int, int]]]:
    """(sum of distances, pairs (found stop, route stop)) with the trajectory turned by angle.
    The start and the end are always paired. Between them the shorter list is matched whole,
    in order, to the stops of the longer one that fit best: one extra stop (2026-11-28: a short
    stand in front of mark 4, then a step onto it) or a missed one does not shift all later ones."""
    if len(estimated) < 2 or len(reference) < 2:
        return 0.0, [(0, 0)]
    inner = np.linalg.norm(turn(estimated[1:-1], angle)[:, None, :] - reference[None, 1:-1, :], axis=2)
    total, pairs = 0.0, []
    if inner.size and inner.shape[0] <= inner.shape[1]:
        total, columns = subsequence(inner)
        pairs = [(i + 1, j + 1) for i, j in enumerate(columns)]
    elif inner.size:
        total, rows = subsequence(inner.T)
        pairs = [(i + 1, j + 1) for j, i in enumerate(rows)]
    total += float(np.linalg.norm(turn(estimated[-1:], angle) - reference[-1:]))
    return total, [(0, 0)] + pairs + [(len(estimated) - 1, len(reference) - 1)]


def route_errors(route: dict, t: np.ndarray, stance: np.ndarray, p: np.ndarray) -> dict:
    """Errors at the stops, one per pair (found stop, route stop); the first pair is the start.

    'angle' turns the trajectory (from the start) into the room: by the first stop at least 1 m
    from the start only (as a user would: "the corridor goes there"), so the heading drift stays in
    the errors; 'scale' — the trajectory is this times the reference (on a there-and-back route a
    wrong step length is not seen in the end error); 'misses' — vectors to the marks (turned −
    reference), 'marks' — the mark of every pair, 'progress' — time and walked distance at every pair."""
    found = stop_positions(t, stance, p)
    estimated = found - found[0]
    reference = route["points"]
    # which stop is which mark: the heading is unknown at first, so try every 5°, then turn by the matched
    # stops and match again — only to name the stops, the errors below do not use this turn
    best = min(np.radians(np.arange(0, 360, 5)), key=lambda a: match(estimated, reference, a)[0])
    for _ in range(2):
        pairs = match(estimated, reference, best)[1]
        f, r = (list(x) for x in zip(*pairs))
        best = fit_rotation(estimated[f], reference[r])
    far = [k for k in range(len(r)) if np.linalg.norm(reference[r[k]]) >= 1.0]
    angle = fit_rotation(estimated[f[far[0]]][None], reference[r[far[0]]][None]) if far else best
    misses = turn(estimated[f], angle) - reference[r]
    length = np.sum(reference[r] ** 2)
    scale = float(np.sum(turn(estimated[f], best) * reference[r]) / length) if length > 1.0 else np.nan
    return {"found": len(found), "expected": len(reference), "compared": len(pairs), "angle": angle,
            "errors": np.linalg.norm(misses, axis=1), "misses": misses,
            "scale": scale, "marks": [route["stops"][k] for k in r], "pairs": pairs,
            "offset": found[0], "progress": stop_progress(t, stance, p)[f]}


def total_turn(q: np.ndarray, stance: np.ndarray) -> float:
    """Degrees the foot turned from start to end, counted only while it stands:
    the heading of the sensor axis that is most horizontal at the start."""
    axis = int(np.argmin(np.abs(to_matrix(q[0])[2, :])))
    headings = []
    for quaternion in q[stance]:
        direction = to_matrix(quaternion)[:, axis]
        headings.append(np.arctan2(direction[1], direction[0]))
    if len(headings) < 2:
        return 0.0
    headings = np.unwrap(headings)
    return float(np.degrees(headings[-1] - headings[0]))
