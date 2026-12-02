"""Magnetometer calibration: hard-iron (bias) and soft-iron (matrix).

Turned in all directions, the magnetometer measures one constant vector, the
Earth's field, so its readings lie on an ellipsoid. The same fit as for the
accelerometer turns it into a sphere. The true field strength is not known,
so the matrix keeps the sensor's own mean scale (determinant 1) and the values
stay in µT.
"""

import asyncio

import numpy as np

from calibration.ellipsoid import fit_ellipsoid
from calibration.view import TARGETS, reached, show_positions
from sensor.source import WT9011Source

MIN_POINTS = 300   # 30 s at 10 Hz
MAX_S = 180        # stop collecting after 3 min even if some directions are missing
MIN_TURN_DEG = 3   # take a reading only after the sensor has turned this much: no piles while still
MAX_RATE_DPS = 200 # the sensor averages the field inside, so fast turns give a too short vector

INSTRUCTIONS = f"""
Калібрування магнітометра: повільно обертайте давач у руці в усіх напрямках,
поки всі {len(TARGETS)} цілей у вікні не стануть зеленими (вікно показує, яка сторона
давача зараз угорі). У кожному положенні повертайте давач і навколо вертикалі.

  - Щонайменше 50 см від ноутбука, телефона і металевих предметів; без
    годинника й металу в руці.
  - Калібруйте там, де давач працюватиме. Якщо він буде на взутті — уже
    закріпленим на ньому.
  - Повільно: один оберт за 3–5 с.

Збір завершиться сам, коли всі напрямки будуть зібрані (щонайменше 30 с).
Ctrl+C — перервати.
"""


async def collect(source: WT9011Source, mags: list[np.ndarray], ups: list[np.ndarray]) -> bool:
    """Magnetometer readings and the accelerometer at the same moments.
    False if the sensor stopped."""
    source.clear()
    start = last_print = None
    turned = np.inf  # degrees since the last taken reading
    async for s in source:
        rate = np.degrees(np.linalg.norm(s.gyro))
        turned += rate * s.dt
        if s.mag is None or rate > MAX_RATE_DPS or turned < MIN_TURN_DEG:
            continue
        turned = 0.0
        mags.append(s.mag)
        ups.append(s.acc)
        if start is None:
            start = last_print = s.t
        done = int(reached(ups).sum())
        if done == len(TARGETS) and len(mags) >= MIN_POINTS:
            print(f"  зібрано {len(mags)} точок, усі напрямки — можна покласти давач")
            return True
        if s.t - start > MAX_S:
            print(f"  минуло {MAX_S // 60} хв: зібрано напрямків {done}/{len(TARGETS)} — рахую з тим, що є")
            return True
        if s.t - last_print >= 5:
            print(f"  точок {len(mags)}, напрямків {done}/{len(TARGETS)}")
            last_print = s.t
    return False


def calculate(mags: list[np.ndarray], ups: list[np.ndarray], profile: dict) -> dict:
    """Fit, check and print the report. Returns the profile section."""
    points = np.array(mags)
    bias, unit_matrix = fit_ellipsoid(points, 1.0)
    radius = float(np.linalg.det(unit_matrix) ** (-1 / 3))  # sensor's mean scale of the field
    matrix = unit_matrix * radius
    corrected = (points - bias) @ matrix.T
    before = np.linalg.norm(points, axis=1)
    after = np.linalg.norm(corrected, axis=1)

    # Inclination: angle between the field and the horizontal, with gravity
    # from the calibrated accelerometer; only where the hand hardly accelerates.
    accel = profile["accel"]
    acc = (np.array(ups) - accel["bias"]) @ np.array(accel["matrix"]).T
    calm = np.abs(np.linalg.norm(acc, axis=1) - accel.get("gravity", 9.81)) < 0.3
    up = acc / np.linalg.norm(acc, axis=1, keepdims=True)
    field = corrected / after[:, None]
    inclination = np.degrees(np.arccos(np.clip(np.sum(up * field, axis=1), -1, 1))) - 90
    axes = np.linalg.eigvalsh(matrix)

    print(f"\nТочок: {len(points)}, напрямків {int(reached(ups).sum())}/{len(TARGETS)}")
    print(f"{'':30s}{'X':>9s}{'Y':>9s}{'Z':>9s}")
    print(f"{'Зміщення (hard-iron), мкТл':30s}" + "".join(f"{v:+9.2f}" for v in bias))
    for i, row in enumerate(matrix):
        label = "Матриця (soft-iron)" if i == 0 else ""
        print(f"{label:30s}" + "".join(f"{v:+9.4f}" for v in row))
    print(f"Осі еліпсоїда: найдовша / найкоротша = {axes.max() / axes.min():.3f}")
    print(f"\n|поле| до калібрування:    {before.mean():6.2f} ± {before.std():5.2f} мкТл "
          f"(від {before.min():.1f} до {before.max():.1f})")
    print(f"|поле| після калібрування: {after.mean():6.2f} ± {after.std():5.2f} мкТл "
          f"({100 * after.std() / after.mean():.1f} %)")
    print(f"Поле Землі: {radius:.1f} мкТл (для Львова очікується ~50; у приміщенні може відрізнятися)")
    if calm.sum() >= 30:
        print(f"Нахил поля: {inclination[calm].mean():.1f} ± {inclination[calm].std():.1f}° "
              f"за {calm.sum()} точками без прискорення (для Львова очікується ~66°)")

    previous = profile["mag"]
    if previous.get("date"):
        change = bias - np.array(previous["bias"])
        print(f"Зміна зміщення від {previous['date'][:16].replace('T', ' ')}, мкТл: "
              + " ".join(f"{v:+.2f}" for v in change))

    return {
        "bias": bias.tolist(),
        "matrix": matrix.tolist(),
        "method": "ellipsoid",
        "field_ut": round(radius, 3),
        "inclination_deg": round(float(inclination[calm].mean()), 2) if calm.any() else None,
        "inclination_std_deg": round(float(inclination[calm].std()), 2) if calm.any() else None,
        "magnitude_std_ut": {"before": round(float(before.std()), 3), "after": round(float(after.std()), 3)},
        "points": np.round(points, 3).tolist(),
    }


async def calibrate_mag(source: WT9011Source, profile: dict) -> dict | None:
    print(INSTRUCTIONS)
    mags: list[np.ndarray] = []
    ups: list[np.ndarray] = []
    stop_view = asyncio.Event()
    view = asyncio.create_task(show_positions(source, ups, stop_view, "Калібрування магнітометра"))
    try:
        complete = await collect(source, mags, ups)
    finally:
        stop_view.set()
        await view
    if not complete or len(mags) < 50:
        print("Замало точок.")
        return None
    try:
        return calculate(mags, ups, profile)
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"Не вдалося розрахувати: {exc}")
        return None
