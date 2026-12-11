"""Internal: glyph outlines as segment tuples, and their exact bounding boxes.

An outline is a tuple of segments ``(command, *coords)`` with commands
``M L Q C Z`` in font units, y up, exactly as ``prawn.Path`` accepts them.
"""

import math

type Seg = tuple[str, *tuple[float, ...]]
type Outline = tuple[Seg, ...]
type Point = tuple[float, float, bool]  # x, y, on-curve


def quadratic_contours(contours: list[list[Point]]) -> Outline:
    """TrueType contours (with implied on-curve midpoints) as M/L/Q/Z segments."""
    out: list[Seg] = []
    for pts in contours:
        n = len(pts)
        if n < 2:
            continue  # a lone point draws nothing
        first = next((k for k in range(n) if pts[k][2]), -1)
        if first == -1:  # all off-curve: start at the midpoint of the last and first
            (x0, y0, _), (x1, y1, _) = pts[-1], pts[0]
            start = ((x0 + x1) / 2, (y0 + y1) / 2)
            order = pts
        else:
            start = (pts[first][0], pts[first][1])
            order = pts[first + 1 :] + pts[:first]
        out.append(("M", *start))
        pending: tuple[float, float] | None = None
        for x, y, on in order:
            if on:
                if pending is None:
                    out.append(("L", x, y))
                else:
                    out.append(("Q", pending[0], pending[1], x, y))
                    pending = None
            else:
                if pending is not None:
                    mx, my = (pending[0] + x) / 2, (pending[1] + y) / 2
                    out.append(("Q", pending[0], pending[1], mx, my))
                pending = (x, y)
        if pending is not None:
            out.append(("Q", pending[0], pending[1], start[0], start[1]))
        out.append(("Z",))
    return tuple(out)


def _quad_extrema(p0: float, p1: float, p2: float) -> list[float]:
    d = p0 - 2 * p1 + p2
    if d == 0:
        return []
    t = (p0 - p1) / d
    if 0 < t < 1:
        return [(1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2]
    return []


def _cubic_extrema(p0: float, p1: float, p2: float, p3: float) -> list[float]:
    # Roots of the derivative: a t^2 + b t + c = 0.
    a = -p0 + 3 * p1 - 3 * p2 + p3
    b = 2 * (p0 - 2 * p1 + p2)
    c = p1 - p0
    roots: list[float] = []
    if abs(a) < 1e-12:
        if b != 0:
            roots.append(-c / b)
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            r = math.sqrt(disc)
            roots += [(-b + r) / (2 * a), (-b - r) / (2 * a)]
    out = []
    for t in roots:
        if 0 < t < 1:
            s = 1 - t
            out.append(s**3 * p0 + 3 * s * s * t * p1 + 3 * s * t * t * p2 + t**3 * p3)
    return out


def bounds(outline: Outline) -> tuple[float, float, float, float] | None:
    """The exact (tight) bounding box ``(x0, y0, x1, y1)``, or None if empty."""
    xs: list[float] = []
    ys: list[float] = []
    cx = cy = 0.0
    for seg in outline:
        cmd = seg[0]
        if cmd == "Z":
            continue
        if cmd == "Q":
            _, x1, y1, x, y = seg
            xs += _quad_extrema(cx, x1, x)
            ys += _quad_extrema(cy, y1, y)
        elif cmd == "C":
            _, x1, y1, x2, y2, x, y = seg
            xs += _cubic_extrema(cx, x1, x2, x)
            ys += _cubic_extrema(cy, y1, y2, y)
        else:
            _, x, y = seg
        xs.append(x)
        ys.append(y)
        cx, cy = x, y
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)
