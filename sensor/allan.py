#!/usr/bin/env python3
"""Allan deviation of a still recording made with `sensor.read --csv` or `sensor.multi`.

    python -m sensor.allan recordings/allan/allan_1h.csv
    python -m sensor.allan recordings/multi/20261026_203800/*.csv --skip 10

Prints the noise parameters of the gyroscope and the accelerometer and saves
the plot next to the file (<name>_allan.png). With several files (several
sensors) also saves allan_compare.png next to the first one. --skip drops the
first minutes (warm-up, putting the sensor down). Reading the curve (IEEE Std 952):

    slope -1    quantization noise (short τ)
    slope -1/2  white noise: value at τ = 1 s  -> angle / velocity random walk
    slope  0    bias instability: minimum / 0.664
    slope +1/2  rate random walk: value at τ = 3 s of that line
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GYRO_DPS_PER_LSB = 2000 / 32768
ACCEL_MG_PER_LSB = 16 / 32768 * 1000
MIN_WHITE_TAU_S = 0.1  # below this the 20 Hz filter correlates neighbouring samples
MAX_WHITE_TAU_S = 10.0  # the -1/2 line is read near τ = 1 s; at long τ a bump can have the same slope


def read_rows(path: Path, columns: tuple[str, ...]) -> np.ndarray:
    with open(path) as f:
        header = f.readline().strip().split(",")
    with open(path, "rb") as f:
        lines = sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 24), b""))
    # Only lines that end with a newline: the last one can be unfinished while
    # the file is still being written.
    return np.loadtxt(path, delimiter=",", skiprows=1, max_rows=lines - 1, dtype=np.int64, ndmin=2,
                      usecols=[header.index(c) for c in columns])


def allan_deviation(y: np.ndarray, tau0: float, points: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a uniformly sampled rate signal."""
    theta = np.concatenate([[0.0], np.cumsum(y)]) * tau0
    n = len(y)
    ms = np.unique(np.logspace(0, np.log10(n // 10), points).astype(int))
    adev = [np.sqrt(np.mean((theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]) ** 2) / 2) / (m * tau0) for m in ms]
    return ms * tau0, np.array(adev)


def stuck_percent(raw: np.ndarray) -> float:
    """Share of samples equal to the most common value. Near 100 % the noise is
    smaller than one LSB, so the Allan deviation of this axis is underestimated."""
    return 100 * np.unique(raw, return_counts=True)[1].max() / len(raw)


def noise_parameters(tau: np.ndarray, adev: np.ndarray) -> dict:
    slope = np.gradient(np.log(adev), np.log(tau))
    i_min = int(np.argmin(adev))
    white = [i for i in range(i_min + 1) if MIN_WHITE_TAU_S <= tau[i] <= MAX_WHITE_TAU_S]
    i_white = min(white, key=lambda i: abs(slope[i] + 0.5)) if white else 0
    result = {
        "white": adev[i_white] * np.sqrt(tau[i_white]),  # σ(1 s) of the -1/2 line
        "white_slope": slope[i_white],
        "instability": adev[i_min] / 0.664,
        "instability_tau": tau[i_min],
        "short_slope": slope[0],
    }
    walk = [i for i in range(i_min, len(tau)) if slope[i] > 0.3]
    if walk:
        i = min(walk, key=lambda i: abs(slope[i] - 0.5))
        result["walk"] = adev[i] * np.sqrt(3 / tau[i])
    return result


def read_auxiliary(path: Path, suffix: str, start_ns: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Time in minutes from start_ns and raw / 100 of <name>_temp.csv or <name>_battery.csv."""
    aux_path = path.with_name(path.stem + suffix)
    if not aux_path.exists():
        return None
    rows = read_rows(aux_path, ("host_ns", "raw"))
    rows = rows[(rows[:, 0] >= start_ns) & (rows[:, 1] > 0)]  # the battery register is 0 right after power-on
    if len(rows) < 10:
        return None
    return (rows[:, 0] - start_ns) / 60e9, rows[:, 1] / 100


def minute_means(t_s: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    minutes = np.arange(0, t_s[-1] - 60, 60.0)
    edges = np.searchsorted(t_s, np.append(minutes, minutes[-1] + 60))
    return minutes / 60, np.array([values[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])


def drift_report(minutes: np.ndarray, means: np.ndarray, aux: tuple | None, name: str, unit: str) -> None:
    """How the one-minute gyro bias follows the temperature or the battery voltage."""
    if aux is None:
        return
    aux_min, aux_value = aux
    at = np.interp(minutes + 0.5, aux_min, aux_value)
    print(f"\n{name}: {aux_value.min():.2f} … {aux_value.max():.2f} {unit}")
    if aux_value.max() - aux_value.min() < (0.5 if unit == "°C" else 0.05):
        print("  змінилась замало — залежність зміщення не оцінити")
        return
    for axis, axis_name in enumerate("XYZ"):
        k, _ = np.polyfit(at, means[:, axis], 1)
        r = np.corrcoef(at, means[:, axis])[0, 1]
        print(f"  зміщення гіроскопа {axis_name}: {k:+.4f} °/с на 1 {unit}, кореляція {r:+.2f}")


def analyze(path: Path, skip_min: float) -> dict:
    raw = read_rows(path, ("host_ns", "ts_ms", "ax", "ay", "az", "gx", "gy", "gz"))
    raw = raw[raw[:, 0] >= raw[0, 0] + skip_min * 60e9]
    host_s = (raw[:, 0] - raw[0, 0]) / 1e9
    tau0 = host_s[-1] / (len(raw) - 1)  # real sample period (the sensor clock is ~0.7 % slow)
    steps = np.diff(raw[:, 1])
    lost = int(np.sum(np.maximum(np.round(steps / np.median(steps)) - 1, 0)))
    gyro = raw[:, 5:8] * GYRO_DPS_PER_LSB
    accel = raw[:, 2:5] * ACCEL_MG_PER_LSB
    print(f"\n=== {path.name}: {len(raw)} вимірювань, {host_s[-1] / 3600:.2f} год "
          f"(перші {skip_min:g} хв відкинуто), період {tau0 * 1000:.3f} мс, втрачено {lost}")

    fig, axes = plt.subplots(4, 1, figsize=(9, 14))
    ax_g, ax_a, ax_t, ax_b = axes
    curves = {}
    print("\nГіроскоп      білий шум (ARW)   нестабільність зміщення   блукання швидкості   нахил на 10 мс   в одному значенні")
    for axis, name in enumerate("XYZ"):
        tau, adev = allan_deviation(gyro[:, axis], tau0)
        p = noise_parameters(tau, adev)
        walk = f"{p['walk'] * 3600 * 60:8.2f} °/год/√год" if "walk" in p else "      — (не видно)"
        print(f"  {name}   {p['white'] * 60:8.3f} °/√год   {p['instability'] * 3600:8.2f} °/год при τ = {p['instability_tau']:5.0f} с"
              f"   {walk}   {p['short_slope']:+.2f}   {stuck_percent(raw[:, 5 + axis]):5.0f} %")
        ax_g.loglog(tau, adev * 3600, label=name)
        curves["gyro " + name] = (tau, adev * 3600)
    print("\nАкселерометр  білий шум (VRW)        нестабільність зміщення         в одному значенні")
    for axis, name in enumerate("XYZ"):
        tau, adev = allan_deviation(accel[:, axis], tau0)
        p = noise_parameters(tau, adev)
        vrw = p["white"] * 9.80665e-3 * 60  # mg·√s -> m/s/√год
        print(f"  {name}   {vrw:8.4f} м/с/√год   {p['instability'] * 1000:8.1f} мкg при τ = {p['instability_tau']:5.0f} с"
              f"   {stuck_percent(raw[:, 2 + axis]):5.0f} %")
        ax_a.loglog(tau, adev * 1000, label=name)
        curves["accel " + name] = (tau, adev * 1000)

    for ax, title, unit in ((ax_g, "Гіроскоп", "°/год"), (ax_a, "Акселерометр", "мкg")):
        ax.set_title(f"{title}: девіація Аллана")
        ax.set_xlabel("τ, с")
        ax.set_ylabel(unit)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    # one-minute means of the gyro: how the bias wanders, and with what
    minutes, means = minute_means(host_s, gyro)
    spread = means.max(axis=0) - means.min(axis=0)
    print(f"\nЗміщення гіроскопа (середні за хвилину) гуляло в межах X {spread[0]:.4f}, Y {spread[1]:.4f}, "
          f"Z {spread[2]:.4f} °/с")
    temperature = read_auxiliary(path, "_temp.csv", raw[0, 0])
    battery = read_auxiliary(path, "_battery.csv", raw[0, 0])
    drift_report(minutes, means, temperature, "Температура", "°C")
    drift_report(minutes, means, battery, "Напруга батареї", "В")

    for axis, name in enumerate("XYZ"):
        ax_t.plot(minutes / 60, (means[:, axis] - means[0, axis]) * 3600, label=f"зміщення {name}, °/год")
    ax_t.set_xlabel("час, год")
    ax_t.set_ylabel("зміна зміщення гіроскопа, °/год (середні за хвилину)")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(loc="upper left")
    if temperature:
        ax_temp = ax_t.twinx()
        ax_temp.plot(temperature[0] / 60, temperature[1], "k--", label="температура")
        ax_temp.set_ylabel("°C")
        ax_temp.legend(loc="upper right")
    if battery:
        ax_b.plot(battery[0] / 60, battery[1], "k")
        ax_b.set_xlabel("час, год")
        ax_b.set_ylabel("напруга батареї, В")
        ax_b.grid(True, alpha=0.3)
    else:
        ax_b.set_visible(False)

    fig.tight_layout()
    out = path.with_name(path.stem + "_allan.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Графік: {out}")
    return curves


def compare(curves: dict, out: Path) -> None:
    """Allan curves of several sensors, one panel per axis."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, (kind, unit) in enumerate((("gyro", "°/год"), ("accel", "мкg"))):
        for col, axis in enumerate("XYZ"):
            ax = axes[row, col]
            for name, sensor_curves in curves.items():
                ax.loglog(*sensor_curves[f"{kind} {axis}"], label=name)
            ax.set_title(f"{'Гіроскоп' if kind == 'gyro' else 'Акселерометр'} {axis}")
            ax.set_xlabel("τ, с")
            ax.set_ylabel(unit)
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"\nПорівняння: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Allan deviation of still sensor.read / sensor.multi recordings")
    parser.add_argument("csv", type=Path, nargs="+", help="IMU csv files (the _mag/_temp/_battery ones are skipped)")
    parser.add_argument("--skip", type=float, default=0.0, help="minutes to drop at the start (default: 0)")
    args = parser.parse_args()

    paths = [p for p in args.csv if not p.stem.endswith(("_mag", "_temp", "_battery"))]
    curves = {path.stem.rsplit("_", 1)[0]: analyze(path, args.skip) for path in paths}  # left_foot_DD27CDDC117A -> left_foot
    print("\n«В одному значенні» близько 100 % — шум осі менший за одну поділку, її оцінки занижені.")
    if len(paths) > 1:
        compare(curves, paths[0].with_name("allan_compare.png"))


if __name__ == "__main__":
    main()
