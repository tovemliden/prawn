"""Compositing for the reference backend: surfaces, span painting, layers (DESIGN.md 6).

All blending is Porter-Duff *source-over* on premultiplied sRGB RGBA8, in
sRGB space. The rounding rule (this is *the* definition other backends
match within tolerance):

    alpha = (A / 255) * coverage           A: the paint's straight alpha
    out   = floor(S * alpha + D * (1 - alpha) + 0.5)

for each channel, where ``S`` is the paint's straight color channel (255
for the alpha channel) and ``D`` the destination byte; everything is
float64, evaluated in exactly that order. ``coverage`` is in (0, 1];
values within 1e-9 of 1 count as 1 and values at or below 1e-9 paint
nothing. Full coverage of an opaque paint therefore stores the paint
exactly, and zero alpha leaves the destination untouched.

A layer (``LayerBegin`` / ``LayerEnd``) is a transparent surface of the
same size; at its end it is composited onto the surface below with

    alpha = (L_a / 255) * opacity
    out   = floor(L * opacity + D * (1 - alpha) + 0.5)

for each channel ``L`` of the (premultiplied) layer pixel.

Rasterizers talk to a ``Painter``: a span sink bound to one surface and
one paint, with ``width``, ``y_lo``, ``y_hi`` and ``span(y, x0, x1,
coverage)``. They clip spans to ``[0, width) x [y_lo, y_hi)`` themselves.
"""

__all__ = ["COVERAGE_EPS", "Painter", "Surface", "snap"]

COVERAGE_EPS = 1e-9
"""Coverage at or below this paints nothing; within this of 1 it counts as 1."""

_TABLE_MIN_SPAN = 24  # spans at least this long blend through byte translation tables
_MAX_TABLES = 64  # translation tables cached per painter
_MAX_PAINTERS = 256  # painters cached per surface


def snap(coverage: float) -> float:
    """Clamp a computed coverage to (0, 1]: 1 when within COVERAGE_EPS of it."""
    return 1.0 if coverage >= 1.0 - COVERAGE_EPS else coverage


class Surface:
    """Rows ``[y_lo, y_hi)`` of a premultiplied RGBA8 buffer ``width`` pixels wide.

    ``buf`` holds the rows from ``base`` on: pixel (x, y) starts at byte
    ``4 * ((y - base) * width + x)``. The surface records the bounding box
    of what was painted on it, so a layer composites only that.
    """

    __slots__ = (
        "_painters",
        "base",
        "buf",
        "width",
        "x_max",
        "x_min",
        "y_hi",
        "y_lo",
        "y_max",
        "y_min",
    )

    def __init__(self, buf: bytearray, width: int, base: int, y_lo: int, y_hi: int) -> None:
        self.buf = buf
        self.width = width
        self.base = base
        self.y_lo = y_lo
        self.y_hi = y_hi
        self.x_min = width
        self.x_max = 0
        self.y_min = y_hi
        self.y_max = y_lo
        self._painters: dict[bytes, Painter] = {}

    def mark(self, y: int, x0: int, x1: int) -> None:
        """Record that pixels [x0, x1) of row y were painted."""
        if x0 < self.x_min:
            self.x_min = x0
        if x1 > self.x_max:
            self.x_max = x1
        if y < self.y_min:
            self.y_min = y
        if y >= self.y_max:
            self.y_max = y + 1

    def painter(self, rgba: bytes) -> Painter:
        """A span sink that paints straight-alpha RGBA8 ``rgba`` onto this surface."""
        p = self._painters.get(rgba)
        if p is None:
            if len(self._painters) >= _MAX_PAINTERS:
                self._painters.clear()
            p = self._painters[rgba] = Painter(self, rgba)
        return p

    def new_layer(self) -> Surface:
        """A transparent surface covering the same rows."""
        return Surface(bytearray(len(self.buf)), self.width, self.base, self.y_lo, self.y_hi)

    def composite(self, layer: Surface, opacity: float) -> None:
        """Composite ``layer`` onto this surface with source-over at ``opacity``."""
        if layer.x_min >= layer.x_max or opacity <= 0.0:
            return
        src = layer.buf
        dst = self.buf
        width, base = self.width, self.base
        for y in range(layer.y_min, layer.y_max):
            row = 4 * (y - base) * width
            for i in range(row + 4 * layer.x_min, row + 4 * layer.x_max, 4):
                sa = src[i + 3]
                if sa == 0:
                    continue
                k = 1.0 - sa / 255 * opacity
                dst[i] = int(src[i] * opacity + dst[i] * k + 0.5)
                dst[i + 1] = int(src[i + 1] * opacity + dst[i + 1] * k + 0.5)
                dst[i + 2] = int(src[i + 2] * opacity + dst[i + 2] * k + 0.5)
                dst[i + 3] = int(sa * opacity + dst[i + 3] * k + 0.5)
        self.mark(layer.y_min, layer.x_min, layer.x_max)
        self.mark(layer.y_max - 1, layer.x_min, layer.x_max)


class Painter:
    """Paints spans of one straight-alpha RGBA8 color onto a surface."""

    __slots__ = (
        "_tables",
        "a",
        "b",
        "g",
        "r",
        "solid",
        "surface",
        "unit_alpha",
        "width",
        "y_hi",
        "y_lo",
    )

    def __init__(self, surface: Surface, rgba: bytes) -> None:
        self.surface = surface
        self.width = surface.width
        self.y_lo = surface.y_lo
        self.y_hi = surface.y_hi
        self.r, self.g, self.b, self.a = rgba[0], rgba[1], rgba[2], rgba[3]
        self.unit_alpha = self.a / 255
        self.solid = bytes(rgba) if self.a == 255 else b""
        self._tables: dict[float, tuple[bytes, bytes, bytes, bytes]] = {}

    def _table(self, alpha: float) -> tuple[bytes, bytes, bytes, bytes]:
        """Per-channel byte maps D -> floor(S * alpha + D * (1 - alpha) + 0.5)."""
        t = self._tables.get(alpha)
        if t is None:
            k = 1.0 - alpha

            def table(ca: float) -> bytes:
                return bytes(int(ca + d * k + 0.5) for d in range(256))

            t = (
                table(self.r * alpha),
                table(self.g * alpha),
                table(self.b * alpha),
                table(255 * alpha),
            )
            if len(self._tables) >= _MAX_TABLES:
                self._tables.clear()
            self._tables[alpha] = t
        return t

    def span(self, y: int, x0: int, x1: int, coverage: float) -> None:
        """Blend pixels [x0, x1) of row y with ``coverage`` (already clipped, in (0, 1])."""
        if coverage <= COVERAGE_EPS or self.a == 0:
            return
        if coverage >= 1.0 - COVERAGE_EPS:
            coverage = 1.0
        s = self.surface
        # s.mark(y, x0, x1), inlined: this is the innermost call of every kernel
        if x0 < s.x_min:
            s.x_min = x0
        if x1 > s.x_max:
            s.x_max = x1
        if y < s.y_min:
            s.y_min = y
        if y >= s.y_max:
            s.y_max = y + 1
        buf = s.buf
        o = 4 * ((y - s.base) * s.width + x0)
        n = x1 - x0
        e = o + 4 * n
        if coverage == 1.0 and self.solid:
            buf[o:e] = self.solid * n
            return
        alpha = self.unit_alpha * coverage
        if n >= _TABLE_MIN_SPAN or alpha in self._tables:
            tr, tg, tb, ta = self._table(alpha)
            buf[o:e:4] = buf[o:e:4].translate(tr)
            buf[o + 1 : e : 4] = buf[o + 1 : e : 4].translate(tg)
            buf[o + 2 : e : 4] = buf[o + 2 : e : 4].translate(tb)
            buf[o + 3 : e : 4] = buf[o + 3 : e : 4].translate(ta)
            return
        k = 1.0 - alpha
        cr, cg, cb, ca = self.r * alpha, self.g * alpha, self.b * alpha, 255 * alpha
        for i in range(o, e, 4):
            buf[i] = int(cr + buf[i] * k + 0.5)
            buf[i + 1] = int(cg + buf[i + 1] * k + 0.5)
            buf[i + 2] = int(cb + buf[i + 2] * k + 0.5)
            buf[i + 3] = int(ca + buf[i + 3] * k + 0.5)
