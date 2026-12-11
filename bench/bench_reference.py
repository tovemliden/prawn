"""Benchmark: the pure Python reference rasterizer (milestone M4).

Renders fixed scenes on a 512 x 512 canvas through ``prawn.render`` (so
lowering is included; it is small next to rasterization) and reports the
best of a few runs. Stdlib only. Run with:

    uv run python bench/bench_reference.py [--threads N] [--quick]
"""

import argparse
import math
import random
import sys
import time
from collections.abc import Callable

import prawn as pw
from prawn.backends import ReferenceBackend

SIZE = 512


def circles(n: int, r_lo: float = 1.0, r_hi: float = 6.0, *, stroke: bool = False) -> pw.Document:
    rng = random.Random(1234)  # noqa: S311 - benchmark data, not crypto
    c = pw.Canvas(SIZE, SIZE, background="white")
    c.circles(
        cx=[rng.uniform(0, SIZE) for _ in range(n)],
        cy=[rng.uniform(0, SIZE) for _ in range(n)],
        r=[rng.uniform(r_lo, r_hi) for _ in range(n)],
        fill=pw.Color(70, 130, 180, 200),
        stroke=pw.Stroke("black", width=0.75) if stroke else None,
    )
    return c.document


def rects(n: int) -> pw.Document:
    rng = random.Random(99)  # noqa: S311
    c = pw.Canvas(SIZE, SIZE, background="white")
    c.rects(
        x=[rng.uniform(0, SIZE) for _ in range(n)],
        y=[rng.uniform(0, SIZE) for _ in range(n)],
        w=[rng.uniform(1, 20) for _ in range(n)],
        h=[rng.uniform(1, 20) for _ in range(n)],
        fill=pw.Color(200, 80, 40, 180),
    )
    return c.document


def lines(n: int) -> pw.Document:
    rng = random.Random(7)  # noqa: S311
    c = pw.Canvas(SIZE, SIZE, background="white")
    c.lines(
        x1=[rng.uniform(0, SIZE) for _ in range(n)],
        y1=[rng.uniform(0, SIZE) for _ in range(n)],
        x2=[rng.uniform(0, SIZE) for _ in range(n)],
        y2=[rng.uniform(0, SIZE) for _ in range(n)],
        stroke=pw.Stroke(pw.Color(0, 0, 0, 160), width=1.0),
    )
    return c.document


def big_paths() -> pw.Document:
    """A few large filled paths: a star polygon, a disc as a Bézier path, a big stroked spiral."""
    c = pw.Canvas(SIZE, SIZE, background="white")
    pts = []
    for k in range(25):
        a = 2 * math.pi * k * 12 / 25
        pts.append((256 + 250 * math.cos(a), 256 + 250 * math.sin(a)))
    c.polygon(pts, fill=pw.Color(255, 200, 0, 200), fill_rule="evenodd")
    c.ellipse(256, 256, 200, 120, fill=pw.Color(0, 120, 255, 128))
    spiral = [
        (256 + 3 * t * math.cos(t / 6), 256 + 3 * t * math.sin(t / 6)) for t in range(0, 480, 2)
    ]
    c.polyline(spiral, stroke=pw.Stroke("crimson", width=6, join="round", cap="round"))
    return c.document


def best_of(repeat: int, fn: Callable[[], object]) -> float:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="smaller scenes, one run each")
    args = parser.parse_args()
    backend = ReferenceBackend(threads=args.threads)
    build_kind = "GIL" if sys._is_gil_enabled() else "free-threaded"
    print(f"Python {sys.version.split()[0]} ({build_kind}), threads={args.threads}")
    print(f"{'scene':<40} {'best (ms)':>10} {'us/item':>9}")
    scale = 10 if args.quick else 1
    scenes: list[tuple[str, pw.Document, int]] = [
        ("background only", pw.Canvas(SIZE, SIZE, background="white").document, 1),
        (f"{1000 // scale} circles r 1..6", circles(1000 // scale), 1000 // scale),
        (f"{10000 // scale} circles r 1..6", circles(10000 // scale), 10000 // scale),
        (f"{1000 // scale} circles + stroke", circles(1000 // scale, stroke=True), 1000 // scale),
        (f"{100 // scale} circles r 20..60", circles(100 // scale, 20, 60), 100 // scale),
        (f"{10000 // scale} rects", rects(10000 // scale), 10000 // scale),
        (f"{1000 // scale} lines (polygon fallback)", lines(1000 // scale), 1000 // scale),
        ("big paths (star, ellipse, spiral)", big_paths(), 3),
    ]
    repeat = 1 if args.quick else 3
    for name, doc, n in scenes:
        t = best_of(repeat, lambda doc=doc: pw.render(doc, backend=backend))
        print(f"{name:<40} {t * 1e3:>10.1f} {t * 1e6 / n:>9.1f}")


if __name__ == "__main__":
    main()
