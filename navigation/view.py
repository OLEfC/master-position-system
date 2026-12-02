"""Live trajectory view: top view of the foot path with the steps and counters.

The view runs in its own process (run_view) and gets one tuple per sample
through a queue, like orientation/view.py, so drawing never delays the sensor
data. R (К on the Ukrainian layout) sets the position back to zero: stand on
the start mark and press it. The reset is only in the view; the navigation
goes on.
"""

from queue import Empty

import matplotlib.pyplot as plt
import numpy as np

from navigation.path import draw_path

START_STILL_S = 10   # stand on the mark this long first: the gyro bias (ZARU) and the tilt
KEEP_EVERY = 4       # the path keeps every 4th position (50 Hz): enough to draw, light to redraw
MIN_HALF_SPAN_M = 2  # the view shows at least ±2 m, so it does not zoom into the first step
RESET_KEYS = ("r", "к", "R", "К")


class PathView:
    def __init__(self, title: str) -> None:
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 8), num=title)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.text = self.fig.suptitle("Підключення...", fontsize=11)
        self.t0: float | None = None
        self.last: tuple | None = None   # (t, p, steps, distance) of the newest sample
        self.count = 0
        self.steps_seen = 0
        self.origin = np.zeros(3)
        self.distance0 = 0.0
        self.path = [np.zeros(3)]
        self.feet = [np.zeros(3)]
        plt.show(block=False)

    def is_open(self) -> bool:
        return plt.fignum_exists(self.fig.number)

    def add(self, item: tuple) -> None:
        t, p, steps, distance, foot = item
        if self.t0 is None:
            self.t0 = t
        if steps > self.steps_seen:
            self.feet.append(foot)
            self.steps_seen = steps
        self.count += 1
        if self.count % KEEP_EVERY == 0:
            self.path.append(p)
        self.last = (t, p, steps, distance)

    def on_key(self, event) -> None:
        if event.key in RESET_KEYS and self.last is not None:
            _, p, _, distance = self.last
            self.origin = p.copy()
            self.distance0 = distance
            self.path = [p]
            self.feet = [p]

    def draw(self) -> None:
        if self.last is None:
            return
        t, p, _, distance = self.last
        self.ax.cla()
        positions = np.array(self.path + [p]) - self.origin
        xy = draw_path(self.ax, positions, np.array(self.feet) - self.origin, distance - self.distance0, end_label="зараз")
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
        half = max(MIN_HALF_SPAN_M, *(xy.max(axis=0) - xy.min(axis=0)) / 2 + 0.5)
        self.ax.set_aspect("equal", adjustable="box")  # square limits below; "datalim" would ignore them
        self.ax.set_xlim(center[0] - half, center[0] + half)
        self.ax.set_ylim(center[1] - half, center[1] + half)
        wait = START_STILL_S - (t - self.t0)
        if wait > 0:
            self.text.set_text(f"Стійте на мітці нерухомо ще {wait:.0f} с")
        else:
            self.text.set_text("Можна йти.  R (К) — скинути в нуль, стоячи на мітці")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def run_view(queue, title: str) -> None:
    """Process entry point: show the samples from `queue` until the window is
    closed or None arrives."""
    view = PathView(title)
    try:
        while view.is_open():
            while True:
                try:
                    item = queue.get_nowait()
                except Empty:
                    break
                if item is None:
                    return
                view.add(item)
            view.draw()
            plt.pause(0.1)
    except KeyboardInterrupt:
        pass  # Ctrl+C in the console reaches this process too
