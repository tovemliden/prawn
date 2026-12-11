"""Line chart with axes, ticks, grid, tick labels, a legend and a title.

Uses ``Font.measure`` to size the y-axis margin from the widest tick label.
Run with ``uv run python examples/line_chart.py``; writes
examples/out/line_chart.png and examples/out/line_chart.svg.
"""

import math
from pathlib import Path

import prawn as pw

OUT = Path(__file__).with_name("out")
W, H = 720, 420
FONT = pw.Font.default()
LABEL_SIZE = 12


def series(k: int) -> list[tuple[float, float]]:
    return [(t / 10, math.sin(t / 10 + k) * math.exp(-t / 300) * (3 - k)) for t in range(0, 501)]


def main() -> None:
    data = {"damped sine": series(0), "phase +1": series(1), "phase +2": series(2)}
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    x_min, x_max, y_min, y_max = 0.0, 50.0, -3.0, 3.0
    y_ticks = [y_min + i for i in range(7)]
    x_ticks = [x_min + 10 * i for i in range(6)]

    # Margins: the left one fits the widest y tick label.
    widest = max(FONT.measure(f"{v:g}", LABEL_SIZE).width for v in y_ticks)
    left, right, top, bottom = 20 + widest, 20, 50, 45
    pw_, ph = W - left - right, H - top - bottom

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * pw_

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * ph

    c = pw.Canvas(W, H, background="white")
    # Grid and axes: two line batches.
    c.lines(
        x1=[sx(x) for x in x_ticks] + [left] * len(y_ticks),
        y1=[top] * len(x_ticks) + [sy(y) for y in y_ticks],
        x2=[sx(x) for x in x_ticks] + [left + pw_] * len(y_ticks),
        y2=[top + ph] * len(x_ticks) + [sy(y) for y in y_ticks],
        stroke="#e4e4e4",
        stroke_width=1,
    )
    c.rect(left, top, pw_, ph, fill=None, stroke="#444", stroke_width=1)
    # Tick labels: one text batch per axis.
    c.texts(
        x=[sx(x) for x in x_ticks],
        y=top + ph + 8,
        texts=[f"{x:g}" for x in x_ticks],
        size=LABEL_SIZE,
        anchor="middle",
        baseline="hanging",
        fill="#444",
    )
    c.texts(
        x=left - 8,
        y=[sy(y) for y in y_ticks],
        texts=[f"{y:g}" for y in y_ticks],
        size=LABEL_SIZE,
        anchor="end",
        baseline="central",
        fill="#444",
    )
    # The series: one polyline each, in a group that turns off fill for all of them.
    with c.group(fill=None):
        for pts, color in zip(data.values(), colors, strict=True):
            c.polyline([(sx(x), sy(y)) for x, y in pts], stroke=pw.Stroke(color, 2, join="round"))
    # Legend, on a translucent white box.
    c.rect(
        left + pw_ - 160, top + 6, 150, 60, rx=4, fill=pw.Color(255, 255, 255, 220), stroke="#ccc"
    )
    for i, (name, color) in enumerate(zip(data, colors, strict=True)):
        y = top + 18 + 18 * i
        c.line(left + pw_ - 150, y, left + pw_ - 125, y, stroke=pw.Stroke(color, width=3))
        c.text(left + pw_ - 118, y, name, size=12, baseline="central", fill="#222")
    c.text(W / 2, 30, "Damped oscillations", size=18, anchor="middle", fill="#111")
    c.text(left + pw_ / 2, H - 8, "time (s)", size=12, anchor="middle", fill="#444")

    OUT.mkdir(exist_ok=True)
    c.render().save_png(OUT / "line_chart.png")
    (OUT / "line_chart.svg").write_text(c.to_svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
