"""Gyroscope bias and noise from a still period.

The bias changes after every power-on, so this is done before each session.
The scale/misalignment matrix is kept as it is in the profile.
"""

import numpy as np

from calibration.collect import ask, collect_still
from sensor.source import WT9011Source

COLLECT_S = 10.0
WARM_UP_S = 3 * 60  # the bias settles in 2-3 min after power-on (SENSOR.md, experiment H)
DPS = np.degrees(1.0)  # rad/s -> °/s


async def calibrate_gyro(source: WT9011Source, previous: dict) -> dict | None:
    streaming_s = source.last.t - source.connected_t if source.last is not None else 0.0
    if streaming_s < WARM_UP_S:
        print(f"\nДавач передає дані лише {streaming_s / 60:.0f} хв. Якщо перед цим він був вимкнений або спав,"
              f"\nзміщення гіроскопа ще встановлюється (~{WARM_UP_S // 60} хв). Також не калібруйте одразу після того,"
              f"\nяк тримали давач у руці: дайте йому кілька хвилин полежати.")
        answer = await ask("Калібрувати все одно? (y/n): ")
        if answer is None or answer.lower() not in ("y", "yes"):
            return None
    print(f"\nКалібрування гіроскопа: покладіть давач і не чіпайте ~{COLLECT_S + 1:.0f} с...")
    samples = await collect_still(source, COLLECT_S)
    if samples is None:
        return None
    gyro = np.array([s.gyro for s in samples])
    bias = gyro.mean(axis=0)
    noise = gyro.std(axis=0)

    print(f"\nВимірювань: {len(samples)} за {samples[-1].t - samples[0].t:.1f} с")
    print(f"{'':26s}{'X':>10s}{'Y':>10s}{'Z':>10s}")
    print(f"{'Зміщення, °/с':26s}" + "".join(f"{v * DPS:+10.4f}" for v in bias))
    print(f"{'Дрейф без поправки, °/хв':26s}" + "".join(f"{v * DPS * 60:+10.2f}" for v in bias))
    print(f"{'Шум (std), °/с':26s}" + "".join(f"{v * DPS:10.4f}" for v in noise))
    if previous.get("date"):
        change = (bias - np.array(previous["bias"])) * DPS
        label = "Зміна від " + previous["date"][:16].replace("T", " ")  # °/с, as the bias
        print(f"{label:26s}" + "".join(f"{v:+10.4f}" for v in change))

    return {"bias": bias.tolist(), "matrix": previous["matrix"], "noise_std": noise.tolist()}
