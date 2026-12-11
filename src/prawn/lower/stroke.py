"""Stroke expansion: strokes become polygons filled with nonzero (DESIGN.md 5, step 3).

Strokes are expanded in *user space* (after flattening) and the resulting
contours are transformed to device space afterwards, so the stroke width is
correct under non-uniform scales and skews.

The outline is a union of simple pieces, each a convex polygon with
positive orientation (positive shoelace area in the coordinates given):

* one quadrilateral per segment (the segment offset by half the width to
  both sides);
* one join piece per interior vertex (and per vertex of a closed subpath):
  a miter quadrilateral, a bevel triangle or a round wedge;
* caps at the ends of open subpaths: nothing for butt, a rectangle for
  square, a half disc for round.

All pieces have the same orientation, so filling them together with the
nonzero rule gives exactly their union, without seams or double coverage
(the winding number is at least 1 wherever any piece covers). Backends must
therefore implement true nonzero filling of overlapping contours, as the
raster contract requires anyway.

Zero-length subpaths (and zero-length dashes) are drawn as a dot for round
caps (a disc) and square caps (a square aligned with the path direction, or
with the user-space x axis when there is no direction, as in SVG 2); butt
caps draw nothing there.
"""

import math
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from prawn.lower.budget import charge
from prawn.lower.flatten import Subpath, arc_segments
from prawn.lower.resolve import StrokeGeometry
from prawn.model.style import LineCap, LineJoin

__all__ = ["MAX_DASHES", "Dash", "dash_subpath", "stroke_subpaths"]

MAX_DASHES = 1_000_000
"""Per stroke (all subpaths of one element together). A dash pattern that
would produce more dashes is ignored: the stroke is drawn solid."""


class Dash(NamedTuple):
    """One piece of a dashed subpath, with the path direction at its start.

    The direction matters only for zero-length dashes with square caps.
    ``smooth`` flags vertices as in ``Subpath``.
    """

    xy: list[float]
    closed: bool
    dx: float
    dy: float
    smooth: bytearray | None = None


def _push(xy: list[float], sm: bytearray, x: float, y: float, flag: int) -> None:
    """Append a vertex; a repeated vertex is a corner if either copy is one."""
    if xy and xy[-2] == x and xy[-1] == y:
        sm[-1] &= flag
    else:
        xy.append(x)
        xy.append(y)
        sm.append(flag)


class _Pattern(NamedTuple):
    """A dash pattern made even, with the dash state at the start of every subpath."""

    pattern: list[float]
    total: float
    idx: int
    remain: float


def _pattern(dash: Sequence[float], offset: float) -> _Pattern | None:
    """Prepare ``dash`` once per stroke: O(len(dash)), so not repeated per subpath."""
    pattern = list(dash) if len(dash) % 2 == 0 else list(dash) * 2
    total = sum(pattern)
    if not (total > 0.0 and math.isfinite(total)):
        return None
    k = len(pattern)
    o = offset % total
    idx = 0
    while o > 0.0 and pattern[idx] <= o:
        o -= pattern[idx]
        idx = (idx + 1) % k
    return _Pattern(pattern, total, idx, pattern[idx] - o)


def dash_subpath(sub: Subpath, dash: Sequence[float], offset: float) -> list[Dash]:
    """Split a subpath into dashes (SVG ``stroke-dasharray`` and ``stroke-dashoffset``).

    An odd-length pattern is repeated once to make it even. For a closed
    subpath, a dash that runs over the start point is joined into one piece.
    """
    return _dash(sub, _pattern(dash, offset))


def _dash(sub: Subpath, pat: _Pattern | None) -> list[Dash]:
    xy = sub.xy
    nv = len(xy) // 2
    flags = sub.smooth if sub.smooth is not None else bytearray(nv)
    pts = [*xy, xy[0], xy[1]] if sub.closed else list(xy)
    # (ax, ay, bx, by, length, smooth flag of the end vertex)
    segs: list[tuple[float, float, float, float, float, int]] = []
    length = 0.0
    for i in range(0, len(pts) - 2, 2):
        ax, ay, bx, by = pts[i], pts[i + 1], pts[i + 2], pts[i + 3]
        s = math.hypot(bx - ax, by - ay)
        if s > 0.0:
            segs.append((ax, ay, bx, by, s, flags[(i // 2 + 1) % nv]))
            length += s
    solid = [Dash(list(xy), sub.closed, 1.0, 0.0, sub.smooth)]
    if pat is None or not math.isfinite(length):
        return solid
    pattern, total = pat.pattern, pat.total
    k = len(pattern)
    if length / total * (k / 2) > MAX_DASHES:
        return solid
    idx, remain = pat.idx, pat.remain
    on = idx % 2 == 0

    if not segs:  # zero-length subpath
        return [Dash([xy[0], xy[1]], False, 1.0, 0.0)] if on else []

    out: list[Dash] = []
    started_at_start = on
    toggled = False
    cur: list[float] = []
    cur_sm = bytearray()
    if on:
        _push(cur, cur_sm, segs[0][0], segs[0][1], 0)
    ax0, ay0, bx0, by0, s0, _ = segs[0]
    cur_dir = ((bx0 - ax0) / s0, (by0 - ay0) / s0)
    guard = 4 * MAX_DASHES + 4 * k + len(segs)
    for ax, ay, bx, by, s, bflag in segs:
        dx, dy = (bx - ax) / s, (by - ay) / s
        pos = 0.0
        while remain <= s - pos:
            guard -= 1
            if guard < 0:  # pragma: no cover - float pathologies only
                return solid
            pos += remain
            px, py = (bx, by) if pos >= s else (ax + dx * pos, ay + dy * pos)
            if on:
                _push(cur, cur_sm, px, py, 0)
                out.append(Dash(cur, False, *cur_dir, cur_sm))
                cur, cur_sm = [], bytearray()
            else:
                _push(cur, cur_sm, px, py, 0)
                cur_dir = (dx, dy)
            toggled = True
            idx = (idx + 1) % k
            remain = pattern[idx]
            on = not on
        remain -= s - pos
        if on:
            if not cur:
                _push(cur, cur_sm, ax + dx * pos, ay + dy * pos, 0)
                cur_dir = (dx, dy)
            _push(cur, cur_sm, bx, by, bflag)
    if not toggled:
        return solid if on else []
    if on and cur:
        if sub.closed and started_at_start and out:
            first = out[0]
            fsm = first.smooth if first.smooth is not None else bytearray(len(first.xy) // 2)
            for i in range(1, len(first.xy) // 2):
                _push(cur, cur_sm, first.xy[2 * i], first.xy[2 * i + 1], fsm[i])
            out[0] = Dash(cur, False, *cur_dir, cur_sm)
        elif len(cur) >= 4:  # a dash that would start exactly at the end is not drawn
            out.append(Dash(cur, False, *cur_dir, cur_sm))
    return out


def _dash_estimate(subpaths: Sequence[Subpath], pat: _Pattern) -> float:
    """About how many dashes the pattern makes over all the subpaths together.

    The cap applies to the whole stroke, not per subpath, so that a path
    with many subpaths cannot multiply it.
    """
    length = 0.0
    for sub in subpaths:
        xy = sub.xy
        n = len(xy)
        for i in range(0, n - 2, 2):
            length += math.hypot(xy[i + 2] - xy[i], xy[i + 3] - xy[i + 1])
        if sub.closed and n >= 4:
            length += math.hypot(xy[0] - xy[n - 2], xy[1] - xy[n - 1])
    count = length / pat.total * (len(pat.pattern) / 2)
    return count if math.isfinite(count) else math.inf


# --- stroking ---


def _emit(out: list[list[float]], piece: list[float]) -> None:
    """Add a piece with positive orientation; drop pieces with zero area.

    A piece whose area is NaN (coordinates so large that the shoelace sum
    overflows) is kept as is: it is far outside float32 range, and the
    display list builder must see it to reject the geometry, rather than the
    stroke silently vanishing.
    """
    n = len(piece) // 2
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += piece[2 * i] * piece[2 * j + 1] - piece[2 * j] * piece[2 * i + 1]
    if s > 0.0:
        out.append(piece)
    elif s < 0.0:
        rev: list[float] = []
        for i in range(n - 1, -1, -1):
            rev.append(piece[2 * i])
            rev.append(piece[2 * i + 1])
        out.append(rev)
    elif s != s:  # NaN
        out.append(piece)


def _arc(
    piece: list[float], cx: float, cy: float, r: float, a0: float, sweep: float, tol: float
) -> None:
    """Append arc points from angle a0 through a0 + sweep (both ends included)."""
    n = arc_segments(r, sweep, tol)
    for k in range(n + 1):
        a = a0 + sweep * k / n
        piece.append(cx + r * math.cos(a))
        piece.append(cy + r * math.sin(a))


def _dot(
    out: list[list[float]],
    x: float,
    y: float,
    dx: float,
    dy: float,
    hw: float,
    cap: LineCap,
    tol: float,
) -> None:
    if cap is LineCap.ROUND:
        piece: list[float] = []
        _arc(piece, x, y, hw, 0.0, 2.0 * math.pi, tol)
        del piece[-2:]
        _emit(out, piece)
    elif cap is LineCap.SQUARE:
        ux, uy = dx * hw, dy * hw
        nx, ny = -uy, ux
        _emit(
            out,
            [
                x - ux - nx,
                y - uy - ny,
                x + ux - nx,
                y + uy - ny,
                x + ux + nx,
                y + uy + ny,
                x - ux + nx,
                y - uy + ny,
            ],
        )


def _cap(
    out: list[list[float]],
    x: float,
    y: float,
    dx: float,
    dy: float,
    hw: float,
    cap: LineCap,
    tol: float,
) -> None:
    """A cap at (x, y) facing outwards along the unit direction (dx, dy)."""
    nx, ny = -dy * hw, dx * hw
    if cap is LineCap.SQUARE:
        ex, ey = dx * hw, dy * hw
        _emit(
            out,
            [x + nx, y + ny, x + nx + ex, y + ny + ey, x - nx + ex, y - ny + ey, x - nx, y - ny],
        )
    elif cap is LineCap.ROUND:
        piece: list[float] = []
        _arc(piece, x, y, hw, math.atan2(ny, nx), -math.pi, tol)
        _emit(out, piece)


def _join(
    out: list[list[float]],
    x: float,
    y: float,
    d0x: float,
    d0y: float,
    d1x: float,
    d1y: float,
    hw: float,
    g: StrokeGeometry,
    tol: float,
    smooth: int = 0,
) -> None:
    cross = d0x * d1y - d0y * d1x
    dot = d0x * d1x + d0y * d1y
    if cross == 0.0 and dot > 0.0:
        return  # straight on
    s = -hw if cross > 0.0 else hw  # offset to the outer side, along the left normal
    n0x, n0y = -d0y * s, d0x * s
    n1x, n1y = -d1y * s, d1x * s
    join = LineJoin.ROUND if smooth else g.join
    if join is LineJoin.ROUND:
        phi = math.atan2(abs(cross), dot)  # turning angle in [0, pi]
        sweep = phi if cross > 0.0 else -phi
        piece = [x, y]
        _arc(piece, x, y, hw, math.atan2(n0y, n0x), sweep, tol)
        _emit(out, piece)
        return
    if join is LineJoin.MITER and 1.0 + dot > 0.0:
        # miter ratio = 1 / cos(phi / 2) = sqrt(2 / (1 + cos(phi)))
        ratio = math.sqrt(2.0 / (1.0 + dot))
        if ratio <= g.miter_limit:
            k = 1.0 / (1.0 + dot)
            tx, ty = x + (n0x + n1x) * k, y + (n0y + n1y) * k
            _emit(out, [x, y, x + n0x, y + n0y, tx, ty, x + n1x, y + n1y])
            return
    _emit(out, [x, y, x + n0x, y + n0y, x + n1x, y + n1y])


def _stroke_one(
    out: list[list[float]],
    xy: Sequence[float],
    closed: bool,
    smooth: bytearray | None,
    ddx: float,
    ddy: float,
    g: StrokeGeometry,
    tol: float,
) -> None:
    hw = g.width / 2.0
    xs: list[float] = []
    ys: list[float] = []
    sm = bytearray()
    for i in range(0, len(xy), 2):
        x, y = xy[i], xy[i + 1]
        flag = smooth[i // 2] if smooth is not None else 0
        if not xs or x != xs[-1] or y != ys[-1]:
            xs.append(x)
            ys.append(y)
            sm.append(flag)
        else:
            sm[-1] &= flag
    if closed and len(xs) > 1 and xs[0] == xs[-1] and ys[0] == ys[-1]:
        xs.pop()
        ys.pop()
        sm[0] &= sm.pop()
    n = len(xs)
    if n == 0:
        return
    if n == 1:
        _dot(out, xs[0], ys[0], ddx, ddy, hw, g.cap, tol)
        return
    m = n if closed else n - 1
    ux: list[float] = []
    uy: list[float] = []
    for i in range(m):
        j = (i + 1) % n
        x0, y0, x1, y1 = xs[i], ys[i], xs[j], ys[j]
        length = math.hypot(x1 - x0, y1 - y0)
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        ux.append(dx)
        uy.append(dy)
        nx, ny = -dy * hw, dx * hw
        _emit(out, [x0 + nx, y0 + ny, x1 + nx, y1 + ny, x1 - nx, y1 - ny, x0 - nx, y0 - ny])
    joints = range(n) if closed else range(1, n - 1)
    for i in joints:
        _join(out, xs[i], ys[i], ux[i - 1], uy[i - 1], ux[i], uy[i], hw, g, tol, sm[i])
    if not closed:
        _cap(out, xs[0], ys[0], -ux[0], -uy[0], hw, g.cap, tol)
        _cap(out, xs[-1], ys[-1], ux[-1], uy[-1], hw, g.cap, tol)


def stroke_subpaths(
    subpaths: Iterable[Subpath], g: StrokeGeometry, tol: float
) -> list[list[float]]:
    """Expand the stroke of flattened subpaths into contours (user space, fill nonzero)."""
    out: list[list[float]] = []
    if not g.width > 0.0:
        return out
    subpaths = list(subpaths)
    pat = _pattern(g.dash, g.dash_offset) if g.dash else None
    if pat is not None:
        estimate = _dash_estimate(subpaths, pat)
        if estimate > MAX_DASHES:
            pat = None
        else:  # each dash is a piece of at least two vertices plus its caps
            charge(2 * math.ceil(estimate))
    for sub in subpaths:
        if pat is not None:
            for d in _dash(sub, pat):
                _stroke_one(out, d.xy, d.closed, d.smooth, d.dx, d.dy, g, tol)
        else:
            _stroke_one(out, sub.xy, sub.closed, sub.smooth, 1.0, 0.0, g, tol)
    return out
