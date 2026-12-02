"""Accelerometer calibration from many still positions.

At rest the accelerometer measures only gravity, so readings taken in many
orientations lie on an ellipsoid. The ellipsoid fit turns it into a sphere of
radius g and gives the bias and a symmetric matrix: scale and
non-orthogonality of the axes (Skog & Händel 2006; Tedaldi et al. 2014).
The classic 6-position method is computed on the same data for comparison.
"""

import asyncio
import datetime

import numpy as np

from calibration.collect import ask, collect_still, wait_moved
from calibration.ellipsoid import fit_ellipsoid
from calibration.view import show_positions
from common.gravity import LOCAL_GRAVITY
from sensor.source import WT9011Source

TILTED_PER_PLANE = 2  # tilted positions in the XY, XZ and YZ planes give the cross-axis terms
FACE_ANGLE_DEG = 30   # a face position: one axis is within this angle from vertical
COLLECT_S = 3.0
MG = 1000 / 9.80665  # m/s² -> mg

FACES = {  # (axis, sign) pointing up -> how to place the sensor
    (2, +1): "+Z  логотипом і кнопкою вгору",
    (2, -1): "-Z  логотипом донизу",
    (1, -1): "-Y  на торці, роз'ємом зарядки вгору",
    (1, +1): "+Y  на торці, роз'ємом зарядки донизу",
    (0, +1): "+X  на боці, правою гранню вгору",
    (0, -1): "-X  на боці, лівою гранню вгору",
}

INSTRUCTIONS = """
Калібрування акселерометра: 6 граней і по 2 похилих положення в кожній площині.

  6 граней (права / ліва грань — якщо дивитися на логотип, роз'ємом до себе):
""" + "\n".join(f"    {text}" for text in FACES.values()) + """
  Похилі — жодна вісь не ближче ніж ~30° до вертикалі, найкраще під ~45°
  (сперіть давач на книгу). Вони визначають неортогональність осей:
    XZ  нахил між логотипом (або низом) і боком
    YZ  нахил між логотипом (або низом) і торцем
    XY  на ребрі: нахил між боком і торцем, логотип дивиться вбік

Порядок довільний: застосунок сам визначає положення. Вікно зі сферою показує,
яка сторона давача зараз угорі (червона точка), і цілі: зібрані — зелені,
незібрані — сірі. Кладіть давач на стіл або спирайте на книгу, не тримайте в
руці. У кожному положенні він має лежати нерухомо ~4 с. Ctrl+C — перервати.
"""


def face_of(up: np.ndarray) -> tuple[int, int] | None:
    axis = int(np.argmax(np.abs(up)))
    if abs(up[axis]) < np.cos(np.radians(FACE_ANGLE_DEG)):
        return None
    return axis, int(np.sign(up[axis]))


def kind_of(point: np.ndarray) -> str:
    """'+Z' etc. for a face position, 'XY' / 'XZ' / 'YZ' for a tilted one."""
    up = point / np.linalg.norm(point)
    face = face_of(up)
    if face:
        return FACES[face].split()[0]
    horizontal = int(np.argmin(np.abs(up)))  # the tilted position lies in the plane of the other two axes
    return "".join(name for axis, name in enumerate("XYZ") if axis != horizontal)


def status(means: list[np.ndarray]) -> tuple[str, bool]:
    """Progress line and whether there are enough positions."""
    kinds = [kind_of(m) for m in means]
    missing = [text.split()[0] for text in FACES.values() if text.split()[0] not in kinds]
    planes = {plane: kinds.count(plane) for plane in ("XY", "XZ", "YZ")}
    line = (f"граней {6 - len(missing)}/6, похилих "
            + ", ".join(f"{plane} {count}/{TILTED_PER_PLANE}" for plane, count in planes.items())
            + (f"; ще потрібні грані: {', '.join(missing)}" if missing else ""))
    return line, not missing and min(planes.values()) >= TILTED_PER_PLANE


async def collect_positions(source: WT9011Source, means: list[np.ndarray]) -> bool:
    """Append the mean acceleration of every still position to `means`.
    False if the procedure was interrupted."""
    print(INSTRUCTIONS)
    if means:
        print(f"Уже є положень: {len(means)}; {status(means)[0]}")
    while True:
        print(f"Положення {len(means) + 1}: покладіть давач і не чіпайте...")
        samples = await collect_still(source, COLLECT_S)
        if samples is None:
            return False
        mean = np.mean([s.acc for s in samples], axis=0)
        means.append(mean)
        print(f"  записано: {kind_of(mean)}, |acc| = {np.linalg.norm(mean):.4f} м/с²")
        line, enough = status(means)
        print(f"  {line}")
        if enough:
            answer = await ask("Положень достатньо. Enter — розрахувати, + — додати ще: ")
            if answer is None:
                return False
            if answer != "+":
                return True
        print("  Змініть положення.")
        if not await wait_moved(source):
            return False


def six_position(points: np.ndarray, g: float) -> tuple[np.ndarray, np.ndarray, list[int]] | None:
    """Classic 6-position method: for each axis, the face positions with this
    axis up and down give bias = (up + down) / 2 and scale = 2g / (up - down)."""
    used, bias, scale = [], np.zeros(3), np.ones(3)
    for axis in range(3):
        best = {}
        for i, p in enumerate(points):
            face = face_of(p / np.linalg.norm(p))
            if face and face[0] == axis:
                if face not in best or abs(p[axis]) > abs(points[best[face]][axis]):
                    best[face] = i
        if (axis, 1) not in best or (axis, -1) not in best:
            return None
        up, down = points[best[(axis, 1)], axis], points[best[(axis, -1)], axis]
        bias[axis] = (up + down) / 2
        scale[axis] = 2 * g / (up - down)
        used += [best[(axis, 1)], best[(axis, -1)]]
    return bias, np.diag(scale), used


def error_mg(points: np.ndarray, bias: np.ndarray, matrix: np.ndarray, g: float) -> np.ndarray:
    return (np.linalg.norm((points - bias) @ matrix.T, axis=1) - g) * MG


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def calculate(means: list[np.ndarray], g: float = LOCAL_GRAVITY) -> dict:
    """Fit, check and print the report. Returns the profile section."""
    points = np.array(means)
    bias, matrix = fit_ellipsoid(points, g)
    before = (np.linalg.norm(points, axis=1) - g) * MG
    after = error_mg(points, bias, matrix, g)
    # Leave one out: predict every position from a fit without it.
    held_out = np.array([
        error_mg(points[k:k + 1], *fit_ellipsoid(np.delete(points, k, axis=0), g), g)[0]
        for k in range(len(points))
    ])

    print(f"\nПоложень: {len(points)}, g = {g:.4f} м/с²")
    print("Зміщення, mg:          " + "  ".join(f"{v * MG:+8.2f}" for v in bias))
    print("Масштаб осей, %:       " + "  ".join(f"{(matrix[i, i] - 1) * 100:+8.3f}" for i in range(3)))
    print("Перехресні XY XZ YZ, %: " + "  ".join(f"{matrix[i, j] * 100:+8.3f}" for i, j in ((0, 1), (0, 2), (1, 2))))
    print("\n  №   вгору      до, mg   після, mg   без нього, mg")
    for k, p in enumerate(points):
        print(f"  {k + 1:2d}  {kind_of(p):8s} {before[k]:+9.2f}  {after[k]:+9.2f}  {held_out[k]:+11.2f}")
    print(f"  RMS          {rms(before):9.2f}  {rms(after):9.2f}  {rms(held_out):11.2f}")

    section = {
        "bias": bias.tolist(),
        "matrix": matrix.tolist(),
        "method": "ellipsoid",
        "gravity": g,
        "error_mg": {
            "before_rms": round(rms(before), 3),
            "after_rms": round(rms(after), 3),
            "leave_one_out_rms": round(rms(held_out), 3),
            "leave_one_out_max": round(float(np.abs(held_out).max()), 3),
        },
        "points": np.round(points, 6).tolist(),
    }

    six = six_position(points, g)
    if six is not None:
        six_bias, six_matrix, used = six
        others = [k for k in range(len(points)) if k not in used]
        if others:
            six_error = error_mg(points[others], six_bias, six_matrix, g)
            # The classic method assumes each face lies with its axis exactly vertical.
            tilt = max(np.degrees(np.arccos(np.abs(points[k]).max() / np.linalg.norm(points[k]))) for k in used)
            print(f"\nПорівняння на {len(others)} положеннях, що не є гранями 6-позиційного методу:")
            print(f"  6 положень: RMS {rms(six_error):.2f} mg, max {np.abs(six_error).max():.2f} mg "
                  f"(грані нахилені до {tilt:.1f}° від вертикалі)")
            print(f"  еліпсоїд («залиш одне»): RMS {rms(held_out[others]):.2f} mg, "
                  f"max {np.abs(held_out[others]).max():.2f} mg")
            if tilt > 3:
                print("  Класичний метод вимагає, щоб вісь стояла вертикально; на нахилених гранях він"
                      "\n  помиляється, еліпсоїду нахил не заважає.")
            section["six_position_check_mg"] = {
                "six_position_rms": round(rms(six_error), 3),
                "ellipsoid_leave_one_out_rms": round(rms(held_out[others]), 3),
                "face_tilt_max_deg": round(float(tilt), 1),
            }
    return section


async def calibrate_accel(source: WT9011Source, previous: dict) -> dict | None:
    """`previous` is the current accel section of the profile: a calibration
    made today can be continued with more positions."""
    means: list[np.ndarray] = []
    today = datetime.date.today().isoformat()
    if previous.get("points") and (previous.get("date") or "").startswith(today):
        answer = await ask(f"Продовжити калібрування від {previous['date'][11:16]} "
                           f"(положень: {len(previous['points'])})? (y/n): ")
        if answer is None:
            return None
        if answer.lower() in ("y", "yes"):
            means = [np.array(point) for point in previous["points"]]
    stop_view = asyncio.Event()
    view = asyncio.create_task(show_positions(source, means, stop_view))
    try:
        complete = await collect_positions(source, means)
    finally:
        stop_view.set()
        await view
    if not complete:
        return None
    try:
        return calculate(means)
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"Не вдалося розрахувати: {exc}")
        return None
