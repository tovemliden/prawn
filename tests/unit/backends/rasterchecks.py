"""Helpers for rasterizer tests: a coverage-recording span sink and scene builders."""

import math
from collections.abc import Sequence

import prawn as pw


class CoverageGrid:
    """A span sink that records float coverage per pixel and checks the sink contract.

    Rasterizers must clip spans to [0, width) x [y_lo, y_hi), never emit an
    empty span or a coverage outside (0, 1], and (for one shape) never cover
    a pixel twice.
    """

    def __init__(self, width: int, height: int, y_lo: int = 0, y_hi: int | None = None) -> None:
        self.width = width
        self.height = height
        self.y_lo = y_lo
        self.y_hi = height if y_hi is None else y_hi
        self.cov = [0.0] * (width * height)
        self.spans = 0
        self.touched: set[int] = set()

    def span(self, y: int, x0: int, x1: int, cov: float) -> None:
        assert self.y_lo <= y < self.y_hi, (y, self.y_lo, self.y_hi)
        assert 0 <= x0 < x1 <= self.width, (x0, x1, self.width)
        assert 0.0 < cov <= 1.0, cov
        self.spans += 1
        row = y * self.width
        for x in range(x0, x1):
            assert row + x not in self.touched, f"pixel ({x}, {y}) painted twice"
            self.touched.add(row + x)
            self.cov[row + x] += cov

    def total(self) -> float:
        return math.fsum(self.cov)

    def at(self, x: int, y: int) -> float:
        return self.cov[y * self.width + x]

    def grid(self, digits: int = 6) -> list[list[float]]:
        w = self.width
        return [
            [round(c, digits) for c in self.cov[y * w : (y + 1) * w]] for y in range(self.height)
        ]


def shoelace(xy: Sequence[float]) -> float:
    n = len(xy) // 2
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += xy[2 * i] * xy[2 * j + 1] - xy[2 * j] * xy[2 * i + 1]
    return s / 2


def alpha_sum(img: pw.Image) -> float:
    return sum(img.data[3::4]) / 255


def max_channel_diff(a: pw.Image, b: pw.Image) -> int:
    assert (a.width, a.height) == (b.width, b.height)
    return max((abs(x - y) for x, y in zip(a.data, b.data, strict=True)), default=0)
