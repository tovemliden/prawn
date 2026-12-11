"""Scatter plot of 100,000 points: one batch call, per-point colors.

Run with ``uv run python examples/scatter.py``; writes examples/out/scatter.png
and examples/out/scatter.svg.
"""

import array
import random
import time
from pathlib import Path

import prawn as pw

OUT = Path(__file__).with_name("out")
N = 100_000
W, H = 800, 600
PALETTE = [pw.Color.parse(c) for c in ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")]


def main() -> None:
    rng = random.Random(42)  # noqa: S311 - example data
    centers = [(250, 220, 70), (520, 330, 90), (330, 420, 50), (600, 170, 40)]
    xs = array.array("d")
    ys = array.array("d")
    colors = bytearray()
    while len(xs) < N:
        k = rng.randrange(len(centers))
        cx, cy, spread = centers[k]
        x, y = rng.gauss(cx, spread), rng.gauss(cy, spread * 0.7)
        if not (45 <= x <= W - 25 and 25 <= y <= H - 45):
            continue  # keep the points inside the frame
        xs.append(x)
        ys.append(y)
        c = PALETTE[k]
        colors += bytes((c.r, c.g, c.b, 90))  # straight-alpha RGBA8 per point

    c = pw.Canvas(W, H, background="white")
    c.rect(40, 20, W - 60, H - 60, fill=None, stroke="#888")
    # One batch: columns stay array.array buffers, no Python object per point.
    c.circles(cx=xs, cy=ys, r=1.3, fill=bytes(colors))
    c.text(W / 2, H - 12, f"{N:,} points", font="sans-serif", size=14, anchor="middle", fill="#333")

    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    image = c.render()
    print(f"rendered {N:,} points in {time.perf_counter() - t0:.1f} s")
    image.save_png(OUT / "scatter.png")
    (OUT / "scatter.svg").write_text(c.to_svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
