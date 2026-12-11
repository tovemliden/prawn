"""Geometric pattern built from nested group transforms.

A rosette of rotated, scaled petals is repeated on a grid, each copy in a
group with its own translate/rotate transform and opacity. Run with
``uv run python examples/pattern.py``; writes examples/out/pattern.png and
examples/out/pattern.svg.
"""

from pathlib import Path

import prawn as pw

OUT = Path(__file__).with_name("out")
W = H = 600


def petal() -> pw.Path:
    """One petal, pointing up from the origin, as two cubic Béziers."""
    return (
        pw.Path()
        .move_to(0, 0)
        .cubic_to(18, -20, 12, -55, 0, -70)
        .cubic_to(-12, -55, -18, -20, 0, 0)
        .close()
    )


def rosette(c: pw.Canvas, petals: int, hue: int) -> None:
    shape = petal()
    for i in range(petals):
        color = pw.Color.from_floats(*_hsv((hue + 10 * i) % 360, 0.65, 0.9), 0.55)
        with c.group(transform=pw.Affine.rotate(360 * i / petals)):
            c.path(shape, fill=color, stroke=pw.Stroke("#2b2b2b", width=0.6))
    c.circle(0, 0, 6, fill="#fff8e7", stroke=pw.Stroke("#2b2b2b", width=0.8))


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    i = int(h // 60) % 6
    f = h / 60 - int(h // 60)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def main() -> None:
    c = pw.Canvas(W, H, background="#14213d")
    # A faint square lattice: grid lines rotated 45 degrees in one group.
    with c.group(transform=pw.Affine.rotate(45, center=(W / 2, H / 2)), opacity=0.25):
        coords = [float(v) for v in range(-300, 901, 40)]
        c.lines(x1=coords, y1=-300, x2=coords, y2=900, stroke="#8ecae6", stroke_width=1)
        c.lines(x1=-300, y1=coords, x2=900, y2=coords, stroke="#8ecae6", stroke_width=1)
    for row in range(3):
        for col in range(3):
            k = row * 3 + col
            tf = (
                pw.Affine.translate(100 + 200 * col, 100 + 200 * row)
                @ pw.Affine.rotate(15 * k)
                @ pw.Affine.scale(0.8 + 0.05 * k)
            )
            with c.group(transform=tf, opacity=0.95):
                rosette(c, petals=6 + k, hue=40 * k)

    OUT.mkdir(exist_ok=True)
    c.render().save_png(OUT / "pattern.png")
    (OUT / "pattern.svg").write_text(c.to_svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
