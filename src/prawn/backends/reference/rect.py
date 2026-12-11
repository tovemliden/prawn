"""Axis-aligned rectangles and rectangular frames with exact coverage (DESIGN.md 6).

The coverage of pixel (i, j) by [x0, x1] x [y0, y1] is the product of the
overlaps |[i, i+1] ∩ [x0, x1]| * |[j, j+1] ∩ [y0, y1]|: exact area. A frame
(a mitered rectangle stroke) is the outer rectangle minus the inner one,
pixel by pixel, so it is exact too. Each row is emitted as at most a few
spans (partial edge columns, then one run), whatever the rectangle's size.

antialias=False: a pixel is in [x0, x1) x [y0, y1) when its center is
(half-open, like polygon filling).
"""

import math
from itertools import pairwise

from prawn.backends.reference.composite import COVERAGE_EPS, snap
from prawn.backends.reference.scanline import SpanSink

__all__ = ["fill_frame", "fill_rect"]

type Box = tuple[float, float, float, float]
"""(x0, y0, x1, y1)."""


def _overlap(i: int, lo: float, hi: float) -> float:
    return max(0.0, min(i + 1.0, hi) - max(float(i), lo))


def _clip(v: int, width: int) -> int:
    return 0 if v < 0 else (width if v > width else v)


def fill_rect(
    sink: SpanSink, x0: float, y0: float, x1: float, y1: float, *, antialias: bool = True
) -> None:
    """Fill [x0, x1] x [y0, y1]."""
    fill_frame(sink, (x0, y0, x1, y1), None, antialias=antialias)


def fill_frame(sink: SpanSink, outer: Box, inner: Box | None, *, antialias: bool = True) -> None:
    """Fill ``outer`` minus ``inner`` (no hole if ``inner`` is None or empty)."""
    ox0, oy0, ox1, oy1 = outer
    if ox1 <= ox0 or oy1 <= oy0:
        return
    if inner is not None and (inner[2] <= inner[0] or inner[3] <= inner[1]):
        inner = None
    if not antialias:
        _frame_sampled(sink, outer, inner)
        return
    width = sink.width
    cuts = {
        _clip(v, width) for v in (math.floor(ox0), math.ceil(ox0), math.floor(ox1), math.ceil(ox1))
    }
    if inner is not None:
        ix0, iy0, ix1, iy1 = inner
        cuts |= {
            _clip(v, width)
            for v in (math.floor(ix0), math.ceil(ix0), math.floor(ix1), math.ceil(ix1))
        }
    else:
        ix0 = iy0 = ix1 = iy1 = 0.0
    runs = list(pairwise(sorted(cuts)))
    j0 = max(sink.y_lo, math.floor(oy0))
    j1 = min(sink.y_hi, math.ceil(oy1))
    for j in range(j0, j1):
        cy_out = _overlap(j, oy0, oy1)
        cy_in = _overlap(j, iy0, iy1) if inner is not None else 0.0
        for p, q in runs:
            # Coverage is constant on each run: every partial column is a run of its own.
            cov = _overlap(p, ox0, ox1) * cy_out
            if cy_in:
                cov -= _overlap(p, ix0, ix1) * cy_in
            if cov > COVERAGE_EPS:
                sink.span(j, p, q, snap(cov))


def _frame_sampled(sink: SpanSink, outer: Box, inner: Box | None) -> None:
    width = sink.width
    ox0, oy0, ox1, oy1 = outer
    a = _clip(math.ceil(ox0 - 0.5), width)
    b = _clip(math.ceil(ox1 - 0.5), width)
    if b <= a:
        return
    j0 = max(sink.y_lo, math.ceil(oy0 - 0.5))
    j1 = min(sink.y_hi, math.ceil(oy1 - 0.5))
    hole = None
    if inner is not None:
        h0 = _clip(math.ceil(inner[0] - 0.5), width)
        h1 = _clip(math.ceil(inner[2] - 0.5), width)
        r0 = math.ceil(inner[1] - 0.5)
        r1 = math.ceil(inner[3] - 0.5)
        if h1 > h0 and r1 > r0:
            hole = (h0, h1, r0, r1)
    for j in range(j0, j1):
        if hole is not None and hole[2] <= j < hole[3]:
            if min(b, hole[0]) > a:
                sink.span(j, a, min(b, hole[0]), 1.0)
            if b > max(a, hole[1]):
                sink.span(j, max(a, hole[1]), b, 1.0)
        else:
            sink.span(j, a, b, 1.0)
