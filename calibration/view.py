"""Live 3D view for the calibration procedures.

The sphere shows where gravity points in the sensor axes, i.e. which side of
the sensor is up: the current position (red), the collected positions and the
targets — 6 faces and 12 tilted positions at 45° between two neighbouring faces.
"""

import asyncio
import itertools

import matplotlib.pyplot as plt
import numpy as np

from sensor.source import WT9011Source

SIDES = {  # (axis, sign) pointing up -> side of the case that is up
    (2, +1): "логотип",
    (2, -1): "низ",
    (1, -1): "роз'єм",
    (1, +1): "торець без роз'єму",
    (0, +1): "правий бік",
    (0, -1): "лівий бік",
}
REACHED_DEG = 20  # a target counts as collected when a position is this close


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


FACE_TARGETS = [
    (np.eye(3)[axis] * sign, f"{'+' if sign > 0 else '-'}{'XYZ'[axis]} {name}")
    for (axis, sign), name in SIDES.items()
]
TILTED_TARGETS = [
    (unit(a * np.eye(3)[i] + b * np.eye(3)[j]), f"між «{SIDES[(i, a)]}» і «{SIDES[(j, b)]}»")
    for i, j in itertools.combinations(range(3), 2)
    for a in (1, -1)
    for b in (1, -1)
]


TARGETS = FACE_TARGETS + TILTED_TARGETS


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def reached(collected: list[np.ndarray]) -> np.ndarray:
    """For every target in TARGETS: is a collected position within REACHED_DEG?"""
    if not collected:
        return np.zeros(len(TARGETS), bool)
    points = np.array(collected)
    points = points / np.linalg.norm(points, axis=1, keepdims=True)
    directions = np.array([direction for direction, _ in TARGETS])
    return (points @ directions.T > np.cos(np.radians(REACHED_DEG))).any(axis=0)


class PositionView:
    def __init__(self, title: str) -> None:
        plt.ion()
        self.fig = plt.figure(title, figsize=(8, 8))
        self.ax = self.fig.add_subplot(projection="3d")
        u, v = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]
        self.sphere = (np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v))
        plt.show(block=False)

    def is_open(self) -> bool:
        return plt.fignum_exists(self.fig.number)

    def draw(self, current: np.ndarray | None, collected: list[np.ndarray]) -> None:
        ax = self.ax
        elev, azim = ax.elev, ax.azim  # keep the view angle set with the mouse
        ax.cla()
        ax.view_init(elev, azim)
        ax.plot_wireframe(*self.sphere, color="0.85", linewidth=0.5)
        for axis, name in enumerate("XYZ"):
            end = np.eye(3)[axis] * 1.3
            ax.plot(*zip(-end, end), color="0.6", linewidth=0.8)
            ax.text(*end, name, color="0.3")

        empty = []
        for (direction, label), done in zip(TARGETS, reached(collected)):
            is_face = any(direction is face for face, _ in FACE_TARGETS)
            ax.scatter(*direction, s=160 if is_face else 90, facecolors="tab:green" if done else "none",
                       edgecolors="tab:green" if done else "0.4", linewidths=1.5)
            if is_face:
                ax.text(*(direction * 1.15), label, fontsize=8, color="0.2")
            if not done:
                empty.append((direction, label))

        if collected:
            ax.scatter(*np.array([unit(p) for p in collected]).T, s=25, color="tab:blue")
        title = f"Зібрано {len(collected)}"
        if current is not None:
            up = unit(current)
            ax.plot(*zip(np.zeros(3), up), color="tab:red", linewidth=2)
            ax.scatter(*up, s=120, color="tab:red")
            if empty:
                direction, label = min(empty, key=lambda target: angle_deg(target[0], up))
                title += f"\nнайближча незібрана ціль: {label} (за {angle_deg(direction, up):.0f}°)"
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_zlim(-1.2, 1.2)
        ax.set_box_aspect((1, 1, 1), zoom=1.5)
        ax.set_axis_off()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self) -> None:
        plt.close(self.fig)


async def show_positions(source: WT9011Source, collected: list[np.ndarray], stop: asyncio.Event,
                         title: str = "Калібрування акселерометра") -> None:
    """Redraw the view about 5 times a second until `stop` is set or the window is closed."""
    view = PositionView(title)
    try:
        while not stop.is_set() and view.is_open():
            view.draw(None if source.last is None else source.last.acc, collected)
            await asyncio.sleep(0.2)
    finally:
        view.close()
