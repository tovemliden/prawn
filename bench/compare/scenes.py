"""Benchmark scenes for bench/compare: deterministic, stdlib only.

A scene is a canvas size and a list of drawing operations, each a dict
with an ``"op"`` key and columnar data (``array.array`` columns, uint8 RGBA
``bytes`` per item), so every library draws exactly the same primitives:

- ``circles``:   ``cx``, ``cy``, ``r``, ``rgba`` (filled discs)
- ``rects``:     ``x``, ``y``, ``w``, ``h``, ``rgba`` (filled rectangles)
- ``lines``:     ``x1``, ``y1``, ``x2``, ``y2``, ``rgba``, ``width`` (butt caps)
- ``polylines``: ``x``, ``y``, ``counts``, ``rgba`` (one per polyline),
  ``width`` (stroked, open; a closed outline repeats its first vertex)
- ``polygons``:  ``x``, ``y``, ``counts``, ``rgba`` (filled, nonzero)
- ``texts``:     ``x``, ``y``, ``strings``, ``size``, ``rgba`` (one color,
  4-tuple; alphabetic baseline, start anchor)

Kinds: the four primitive scenes of ``bench/run.py`` (``circles``,
``circles_alpha``, ``rects``, ``lines``, ``texts``) and three real-world
ones: ``scatter`` (a scatter plot with grid, axes, ticks and labels),
``linechart`` (four long polylines with axes and labels; ``n`` is points
per series) and ``map`` (filled irregular polygons with outlines, like a
choropleth). Primitive sizes are in pixels, so a bigger canvas spreads the
same shapes over more area (the image fill grows, the drawing does not).
"""

import math
import random
from array import array
from typing import Any

type Op = dict[str, Any]
type Scene = dict[str, Any]

SEED = 20261219

DEFAULT_SIZES: dict[str, tuple[int, ...]] = {
    "circles": (100, 1_000, 10_000, 100_000),
    "circles_alpha": (1_000, 100_000),
    "rects": (100, 10_000, 100_000),
    "lines": (100, 1_000, 10_000, 100_000),
    "texts": (100, 1_000, 10_000),
    "scatter": (1_000, 100_000),
    "linechart": (1_000, 3_000, 10_000),
    "map": (100, 1_000),
}
KINDS = tuple(DEFAULT_SIZES)


def _cols(rng: random.Random, n: int, *ranges: tuple[float, float]) -> list[array]:
    return [array("d", (rng.uniform(lo, hi) for _ in range(n))) for lo, hi in ranges]


def _colors(rng: random.Random, n: int, alpha: int) -> bytes:
    out = bytearray()
    for _ in range(n):
        out += bytes((rng.randrange(256), rng.randrange(256), rng.randrange(256), alpha))
    return bytes(out)


def _solid(n: int, rgba: tuple[int, int, int, int]) -> bytes:
    return bytes(rgba) * n


def circles(rng: random.Random, n: int, size: int, alpha: int = 255) -> list[Op]:
    cx, cy, r = _cols(rng, n, (0, size), (0, size), (1, 6))
    return [{"op": "circles", "cx": cx, "cy": cy, "r": r, "rgba": _colors(rng, n, alpha)}]


def rects(rng: random.Random, n: int, size: int) -> list[Op]:
    x, y, w, h = _cols(rng, n, (0, size), (0, size), (1, 20), (1, 20))
    return [{"op": "rects", "x": x, "y": y, "w": w, "h": h, "rgba": _colors(rng, n, 255)}]


def lines(rng: random.Random, n: int, size: int) -> list[Op]:
    x1, y1, ang, ln = _cols(rng, n, (0, size), (0, size), (0, 2 * math.pi), (5, 40))
    x2 = array("d", (x + d * math.cos(a) for x, a, d in zip(x1, ang, ln, strict=True)))
    y2 = array("d", (y + d * math.sin(a) for y, a, d in zip(y1, ang, ln, strict=True)))
    return [
        {
            "op": "lines",
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "rgba": _colors(rng, n, 255),
            "width": 1.0,
        }
    ]


def texts(rng: random.Random, n: int, size: int) -> list[Op]:
    x, y = _cols(rng, n, (0, max(size - 60, 1)), (12, size))
    return [
        {
            "op": "texts",
            "x": x,
            "y": y,
            "strings": [f"label {i}" for i in range(n)],
            "size": 11.0,
            "rgba": (0, 0, 0, 255),
        }
    ]


def _axes(size: int, x_ticks: int = 10, y_ticks: int = 10) -> tuple[list[Op], tuple]:
    """Grid, axes, ticks and labels of a plot; returns the ops and the plot box."""
    left, top = 0.1 * size, 0.08 * size
    right, bottom = 0.96 * size, 0.9 * size
    grid_x1, grid_y1, grid_x2, grid_y2 = array("d"), array("d"), array("d"), array("d")
    tick_x1, tick_y1, tick_x2, tick_y2 = array("d"), array("d"), array("d"), array("d")
    lx, ly, labels = array("d"), array("d"), []
    for i in range(x_ticks + 1):
        x = left + (right - left) * i / x_ticks
        grid_x1.append(x), grid_y1.append(top), grid_x2.append(x), grid_y2.append(bottom)
        tick_x1.append(x), tick_y1.append(bottom), tick_x2.append(x), tick_y2.append(bottom + 6)
        lx.append(x - 8), ly.append(bottom + 20), labels.append(f"{i * 10}")
    for i in range(y_ticks + 1):
        y = bottom - (bottom - top) * i / y_ticks
        grid_x1.append(left), grid_y1.append(y), grid_x2.append(right), grid_y2.append(y)
        tick_x1.append(left - 6), tick_y1.append(y), tick_x2.append(left), tick_y2.append(y)
        lx.append(left - 34), ly.append(y + 4), labels.append(f"{i / 10:.1f}")
    ng, nt = len(grid_x1), len(tick_x1)
    ops: list[Op] = [
        {
            "op": "lines",
            "x1": grid_x1,
            "y1": grid_y1,
            "x2": grid_x2,
            "y2": grid_y2,
            "rgba": _solid(ng, (0, 0, 0, 40)),
            "width": 1.0,
        },
        {
            "op": "polylines",
            "x": array("d", (left, left, right)),
            "y": array("d", (top, bottom, bottom)),
            "counts": array("i", (3,)),
            "rgba": _solid(1, (0, 0, 0, 255)),
            "width": 1.5,
        },
        {
            "op": "lines",
            "x1": tick_x1,
            "y1": tick_y1,
            "x2": tick_x2,
            "y2": tick_y2,
            "rgba": _solid(nt, (0, 0, 0, 255)),
            "width": 1.0,
        },
        {"op": "texts", "x": lx, "y": ly, "strings": labels, "size": 11.0, "rgba": (0, 0, 0, 255)},
        {
            "op": "texts",
            "x": array("d", (left,)),
            "y": array("d", (top - 12,)),
            "strings": ["Benchmark plot title"],
            "size": 16.0,
            "rgba": (0, 0, 0, 255),
        },
    ]
    return ops, (left, top, right, bottom)


def scatter(rng: random.Random, n: int, size: int) -> list[Op]:
    ops, (left, top, right, bottom) = _axes(size)
    cx = array("d", (min(max(rng.gauss(0.5, 0.18), 0), 1) for _ in range(n)))
    cy = array("d", (min(max(rng.gauss(0.5, 0.18), 0), 1) for _ in range(n)))
    for i in range(n):
        cx[i] = left + (right - left) * cx[i]
        cy[i] = bottom - (bottom - top) * cy[i]
    r = array("d", [2.5]) * n
    points = {"op": "circles", "cx": cx, "cy": cy, "r": r, "rgba": _solid(n, (31, 119, 180, 160))}
    return [*ops[:1], points, *ops[1:]]


def linechart(rng: random.Random, n: int, size: int) -> list[Op]:
    ops, (left, top, right, bottom) = _axes(size)
    xs, ys = array("d"), array("d")
    series = 4
    for s in range(series):
        v = 0.5
        for i in range(n):
            v = min(max(v + rng.gauss(0, 0.02), 0.02), 0.98)
            xs.append(left + (right - left) * i / max(n - 1, 1))
            ys.append(bottom - (bottom - top) * (0.15 * s + 0.4 * v + 0.05))
    palette = ((31, 119, 180, 255), (255, 127, 14, 255), (44, 160, 44, 255), (214, 39, 40, 255))
    curves = {
        "op": "polylines",
        "x": xs,
        "y": ys,
        "counts": array("i", [n]) * series,
        "rgba": b"".join(bytes(c) for c in palette),
        "width": 1.5,
    }
    return [*ops[:1], curves, *ops[1:]]


def map_scene(rng: random.Random, n: int, size: int) -> list[Op]:
    """``n`` irregular polygons on a jittered grid, filled and outlined."""
    k = max(1, math.isqrt(n))
    cell = size / k
    xs, ys, counts = array("d"), array("d"), array("i")
    ox, oy, ocounts = array("d"), array("d"), array("i")
    for i in range(n):
        gx, gy = i % k, (i // k) % k
        cx = (gx + 0.5 + rng.uniform(-0.15, 0.15)) * cell
        cy = (gy + 0.5 + rng.uniform(-0.15, 0.15)) * cell
        m = rng.randrange(8, 41)
        start = len(xs)
        for j in range(m):
            a = 2 * math.pi * j / m
            rad = cell * rng.uniform(0.35, 0.62)
            xs.append(cx + rad * math.cos(a))
            ys.append(cy + rad * math.sin(a))
        counts.append(m)
        ox.extend(xs[start:]), oy.extend(ys[start:])
        ox.append(xs[start]), oy.append(ys[start])
        ocounts.append(m + 1)
    return [
        {"op": "polygons", "x": xs, "y": ys, "counts": counts, "rgba": _colors(rng, n, 200)},
        {
            "op": "polylines",
            "x": ox,
            "y": oy,
            "counts": ocounts,
            "rgba": _solid(n, (40, 40, 40, 255)),
            "width": 0.75,
        },
    ]


BUILDERS = {
    "circles": circles,
    "circles_alpha": lambda rng, n, size: circles(rng, n, size, alpha=128),
    "rects": rects,
    "lines": lines,
    "texts": texts,
    "scatter": scatter,
    "linechart": linechart,
    "map": map_scene,
}


def make(kind: str, n: int, size: int = 1024) -> Scene:
    """The scene ``kind`` with ``n`` items on a ``size`` x ``size`` canvas.

    The same arguments always give the same scene (a fixed seed).
    """
    if kind not in BUILDERS:
        raise ValueError(f"unknown scene kind {kind!r}; one of {', '.join(KINDS)}")
    rng = random.Random(f"{SEED}/{kind}/{n}/{size}")  # noqa: S311 - test data, not security
    return {"kind": kind, "n": n, "size": size, "ops": BUILDERS[kind](rng, n, size)}


def ops_used(scene: Scene) -> set[str]:
    return {op["op"] for op in scene["ops"]}
