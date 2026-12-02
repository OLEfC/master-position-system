"""Live orientation view: a 3D model of the sensor and roll / pitch / yaw in time.

The box is the WT9011DCL case (51 × 36 × 15 mm) drawn in ENU: the logo side
is blue, the charging-port end is orange.

The view runs in its own process (run_view) and gets the samples through a
queue, so drawing never delays the sensor data.
"""

from collections import deque
from queue import Empty

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common.quaternion import heading_deg, to_euler, to_matrix
from common.sample import Sample

HALF = np.array([0.36, 0.51, 0.15])  # half sizes along the sensor X, Y, Z (case 36 × 51 × 15 mm, scaled)
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * HALF
FACES = [  # corner indices and colour
    ([1, 3, 7, 5], "tab:blue"),     # +Z, logo
    ([0, 2, 6, 4], "0.6"),          # -Z
    ([0, 1, 5, 4], "tab:orange"),   # -Y, charging port
    ([2, 3, 7, 6], "0.8"),          # +Y
    ([4, 5, 7, 6], "0.8"),          # +X
    ([0, 1, 3, 2], "0.8"),          # -X
]
MOTION_DPS = 3       # faster than this the sensor is being moved
MIN_STILL_S = 20     # show the yaw drift after this long at rest
MAX_KEEP_S = 600     # the drift is fitted over at most the last 10 min


class OrientationView:
    def __init__(self, title: str, window_s: float = 30.0) -> None:
        self.window_s = window_s
        self.t: deque[float] = deque()
        self.angles: deque[tuple[float, float, float]] = deque()
        self.q: np.ndarray | None = None
        self.last_motion = -np.inf  # time when the sensor was last moved

        plt.ion()
        self.fig = plt.figure(title, figsize=(13, 6))
        self.ax3d = self.fig.add_subplot(1, 2, 1, projection="3d")
        self.ax = self.fig.add_subplot(1, 2, 2)
        self.lines = [self.ax.plot([], [], label=name)[0] for name in ("roll (X)", "pitch (Y)", "yaw (Z)")]
        self.ax.set_xlabel("час, с")
        self.ax.set_ylabel("кут, °")
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc="upper left")
        self.box = None
        self.arrows = []
        self._setup_3d()
        self.text = self.fig.suptitle("Підключення...", fontsize=11)
        self.fig.tight_layout(rect=(0, 0, 1, 0.9))
        plt.show(block=False)

    def _setup_3d(self) -> None:
        ax = self.ax3d
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("E, схід")
        ax.set_ylabel("N, північ")
        ax.set_zlabel("U, вгору")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

    def is_open(self) -> bool:
        return plt.fignum_exists(self.fig.number)

    def add(self, s: Sample) -> None:
        if s.q is None:
            return
        self.q = s.q
        if s.restart or np.degrees(np.linalg.norm(s.gyro)) > MOTION_DPS:
            self.last_motion = s.t
        self.t.append(s.t)
        self.angles.append(tuple(np.degrees(to_euler(s.q))))
        keep = max(self.window_s, min(s.t - self.last_motion, MAX_KEEP_S))  # the plot and the rest period
        while self.t[-1] - self.t[0] > keep:
            self.t.popleft()
            self.angles.popleft()

    def _draw_box(self) -> None:
        r = to_matrix(self.q)
        corners = CORNERS @ r.T
        faces = [corners[idx] for idx, _ in FACES]
        if self.box is None:
            self.box = Poly3DCollection(faces, facecolors=[c for _, c in FACES],
                                        edgecolors="0.2", linewidths=0.5, alpha=0.9)
            self.ax3d.add_collection3d(self.box)
            self.arrows = [self.ax3d.plot([], [], [], color=color, linewidth=2)[0]
                           for color in ("tab:red", "tab:green", "tab:blue")]  # sensor X, Y, Z
        self.box.set_verts(faces)
        for axis, line in enumerate(self.arrows):
            end = r[:, axis] * 0.9
            line.set_data_3d([0, end[0]], [0, end[1]], [0, end[2]])

    def draw(self) -> None:
        if self.q is not None:
            self._draw_box()
            t = np.array(self.t)
            angles = np.array(self.angles)
            yaw = np.degrees(np.unwrap(np.radians(angles[:, 2])))
            shown = t >= t[-1] - self.window_s
            for line, values in zip(self.lines, (angles[:, 0], angles[:, 1], yaw)):
                line.set_data(t[shown] - t[-1], values[shown])
            self.ax.set_xlim(-self.window_s, 0)
            self.ax.relim()
            self.ax.autoscale_view(scalex=False)
            roll, pitch, current_yaw = angles[-1]
            still = t > self.last_motion + 1
            if t[-1] - self.last_motion >= MIN_STILL_S and still.sum() > 10:
                rate = np.polyfit(t[still], yaw[still], 1)[0] * 60
                drift = f"дрейф yaw у спокої {rate:+.2f} °/хв (за {t[still][-1] - t[still][0]:.0f} с)"
            else:
                drift = f"дрейф yaw — покладіть давач на {MIN_STILL_S} с"
            self.text.set_text(f"roll {roll:+7.2f}°   pitch {pitch:+7.2f}°   yaw {current_yaw:+7.2f}°   "
                               f"курс осі Y {heading_deg(self.q):5.1f}°\n{drift}")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def run_view(queue, title: str, window_s: float) -> None:
    """Process entry point: show the samples from `queue` until the window is
    closed or None arrives."""
    view = OrientationView(title, window_s)
    try:
        while view.is_open():
            while True:
                try:
                    s = queue.get_nowait()
                except Empty:
                    break
                if s is None:
                    return
                view.add(s)
            view.draw()
            plt.pause(0.05)
    except KeyboardInterrupt:
        pass  # Ctrl+C in the console reaches this process too
