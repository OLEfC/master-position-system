"""Before / after spheres of the accelerometer and magnetometer calibrations.

Before: the raw points and the fitted ellipsoid. After: the corrected points
and the sphere they should lie on. The colour of a point is its error: how
much its length differs from the sphere radius.
"""

import datetime
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

PLOT_DIR = Path(__file__).resolve().parent.parent / "recordings" / "calibration"
G = 9.80665
KINDS = {  # section -> title, axis unit and its scale, error unit and its scale
    "accel": ("Акселерометр", "g", 1 / G, "mg", 1000 / G),
    "mag": ("Магнітометр", "мкТл", 1.0, "мкТл", 1.0),
}


def radius_of(name: str, section: dict) -> float:
    return section["gravity"] if name == "accel" else section["field_ut"]


def _unit_sphere() -> np.ndarray:
    u, v = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]
    return np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])


def _draw(fig: Figure, row: int, rows: int, name: str, section: dict) -> None:
    title, unit, scale, error_unit, error_scale = KINDS[name]
    points = np.array(section["points"])
    bias, matrix = np.array(section["bias"]), np.array(section["matrix"])
    radius = radius_of(name, section)
    corrected = (points - bias) @ matrix.T
    sphere = _unit_sphere() * radius
    ellipsoid = (bias[:, None] + np.linalg.inv(matrix) @ sphere.reshape(3, -1)).reshape(sphere.shape)

    panels = (
        (points, ellipsoid, "до калібрування"),
        (corrected, sphere, "після калібрування"),
    )
    for col, (data, surface, label) in enumerate(panels):
        errors = (np.linalg.norm(data, axis=1) - radius) * error_scale
        limit = max(np.abs(errors).max(), 1e-9)
        ax = fig.add_subplot(rows, 2, 2 * row + col + 1, projection="3d")
        ax.plot_wireframe(*(surface * scale), color="0.85", linewidth=0.5)
        dots = ax.scatter(*(data * scale).T, c=errors, cmap="coolwarm", vmin=-limit, vmax=limit,
                          s=25 if name == "accel" else 5, depthshade=False)
        ax.scatter(0, 0, 0, s=20, color="black")
        fig.colorbar(dots, ax=ax, shrink=0.6, pad=0.1, label=f"похибка модуля, {error_unit}")
        rms = np.sqrt(np.mean(errors ** 2))
        ax.set_title(f"{title} {label}\nRMS {rms:.2f} {error_unit}, точок {len(data)}", fontsize=10)
        extent = np.abs(np.concatenate([data, surface.reshape(3, -1).T])).max() * scale * 1.05
        for set_limit in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            set_limit(-extent, extent)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel(f"X, {unit}")
        ax.set_ylabel(f"Y, {unit}")
        ax.set_zlabel(f"Z, {unit}")


def calibration_figure(sections: dict[str, dict], title: str = "") -> Figure:
    """One row per section ("accel", "mag") that has saved points."""
    rows = [(name, section) for name, section in sections.items() if name in KINDS and section.get("points")]
    fig = Figure(figsize=(12, 5.5 * max(len(rows), 1)))
    for row, (name, section) in enumerate(rows):
        _draw(fig, row, len(rows), name, section)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def save(fig: Figure, name: str) -> Path:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.png"
    fig.savefig(path, dpi=100)
    return path


def open_file(path: Path) -> None:
    """Show the picture in the default viewer without stopping the program."""
    if sys.platform == "win32":
        os.startfile(path)
