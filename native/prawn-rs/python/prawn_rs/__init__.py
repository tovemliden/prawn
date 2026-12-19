"""prawn-rs: Rust rasterizer backends for prawn (DESIGN.md 7.2).

Installing this distribution registers the ``rust``, ``rust-avx512``,
``rust-avx2``, ``rust-neon`` and ``rust-amx`` backends through the
``prawn.backends`` entry-point group, so ``prawn.render(doc)`` picks the
best available one automatically (``backend="auto"``; ``rust-amx`` is
experimental and opt-in by name only) and ``prawn.backends.available()``
lists them. They
render exactly what the reference backend renders (the same coverage and
rounding, so mostly the same bytes), in parallel, with the GIL released.
``rust-avx512`` gives the same bytes as ``rust`` with AVX-512 kernels; it
is available only on CPUs with AVX-512 F, BW, VL and DQ (and not when the
``PRAWN_RS_DISABLE`` environment variable lists ``avx512`` when ``prawn_rs``
is imported; it is read only then). ``rust-avx2`` is the same with AVX2
kernels, for x86-64 CPUs without AVX-512 (``PRAWN_RS_DISABLE`` name
``avx2``).
is imported; it is read only then). ``rust-neon`` is the same with NEON
kernels, on aarch64 (Apple Silicon, ARM servers; ``PRAWN_RS_DISABLE=neon``
turns it off).
"""

from prawn.errors import ValidationError
from prawn.lower import DisplayList
from prawn.raster.image import Image, check_image_size
from prawn_rs import _native

__all__ = [
    "RustAmxBackend",
    "RustAvx2Backend",
    "RustAvx512Backend",
    "RustBackend",
    "RustNeonBackend",
]

_NATIVE_OPS = frozenset({"FillPolygons", "Circles", "Rects", "Lines", "Polylines", "Glyphs"})
_FALLBACK_OPS = frozenset({"FillPolygons"})


def _check_threads(threads: object) -> int:
    if threads is None:
        return 0
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"RustBackend.threads: expected None or an int >= 1, got {threads!r}")
    return threads


class RustBackend:
    """The ``rust`` backend: a scalar, multithreaded port of the reference.

    ``threads=None`` (the default) uses one thread per core; ``threads=1``
    renders on the calling thread only. ``native_ops=False`` renders
    everything through ``FillPolygons`` (for testing the fallback). The
    display list is copied and validated in Rust on every call, so a
    malformed one raises ``prawn.lower.DisplayListError`` (never a crash),
    and rendering runs with the GIL released.
    """

    name = "rust"
    _kernel = "scalar"

    __slots__ = ("_native_ops", "_threads")

    def __init__(self, *, threads: int | None = None, native_ops: bool = True) -> None:
        self._threads = _check_threads(threads)
        if not isinstance(native_ops, bool):
            raise ValueError(f"RustBackend.native_ops: expected a bool, got {native_ops!r}")
        self._native_ops = native_ops

    @property
    def threads(self) -> int:
        """Worker threads a render uses."""
        return self._threads or _native.default_threads()

    @property
    def supported_ops(self) -> frozenset[str]:
        """Every op (only ``FillPolygons`` if not ``native_ops``)."""
        return _NATIVE_OPS if self._native_ops else _FALLBACK_OPS

    def available(self) -> bool:
        """True when this CPU can run the backend's kernels."""
        return _native.supported(self._kernel)

    def unavailable_reason(self) -> str | None:
        """Why ``available()`` is False (None when it is True)."""
        return _native.unavailable_reason(self._kernel)

    def __repr__(self) -> str:
        threads = self._threads or None
        return f"{type(self).__name__}(threads={threads}, native_ops={self._native_ops})"

    def render(self, display_list: DisplayList, target: Image, *, antialias: bool = True) -> None:
        """Composite ``display_list`` onto ``target`` (validated in Rust first)."""
        if not isinstance(display_list, DisplayList):
            raise TypeError(f"expected a DisplayList, got {type(display_list).__name__}")
        if not isinstance(target, Image):
            raise TypeError(f"expected an Image, got {type(target).__name__}")
        if not isinstance(antialias, bool):
            raise TypeError(f"antialias: expected a bool, got {type(antialias).__name__}")
        bg = display_list.background
        _native.render(
            self._kernel,
            display_list.width,
            display_list.height,
            None if bg is None else (bg.r, bg.g, bg.b, bg.a),
            display_list.n_ops,
            display_list.ops,
            display_list.f32,
            display_list.u32,
            display_list.u8,
            target.data,
            target.width,
            target.height,
            antialias,
            self._threads,
        )

    def render_image(
        self, display_list: DisplayList, width: int, height: int, *, antialias: bool = True
    ) -> Image:
        """Render ``display_list`` into a new ``width`` x ``height`` Image.

        The same pixels as ``render`` onto a new image, but faster: Rust
        makes the image and writes each pixel once, band by band, with no
        zeroed image to allocate and nothing copied (``prawn.render`` uses
        this; DESIGN.md 7.1).
        """
        if not isinstance(display_list, DisplayList):
            raise TypeError(f"expected a DisplayList, got {type(display_list).__name__}")
        if not isinstance(antialias, bool):
            raise TypeError(f"antialias: expected a bool, got {type(antialias).__name__}")
        for name, value in (("width", width), ("height", height)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValidationError(f"expected an int >= 1, got {value!r}", f"Image.{name}")
        check_image_size(width, height)
        bg = display_list.background
        data = _native.render_new(
            self._kernel,
            display_list.width,
            display_list.height,
            None if bg is None else (bg.r, bg.g, bg.b, bg.a),
            display_list.n_ops,
            display_list.ops,
            display_list.f32,
            display_list.u32,
            display_list.u8,
            width,
            height,
            antialias,
            self._threads,
        )
        return Image._adopt(width, height, data)


class RustAvx512Backend(RustBackend):
    """The ``rust-avx512`` backend: ``rust`` with AVX-512 kernels.

    The same rasterizers and the same bytes as ``RustBackend`` (every
    vector kernel computes the scalar kernel's float64 operations in the
    same order), with the pixel loops vectorized: blending and layer
    compositing, polygon row accumulation and edge coverage, and circle
    coverage. ``available()`` is False on CPUs without AVX-512 F, BW, VL
    and DQ, and when ``PRAWN_RS_DISABLE`` lists ``avx512``.
    """

    name = "rust-avx512"
    _kernel = "avx512"

    __slots__ = ()


class RustAvx2Backend(RustBackend):
    """The ``rust-avx2`` backend: ``rust`` with AVX2 kernels.

    ``RustAvx512Backend``'s kernels on 4 float64 lanes instead of 8, for
    x86-64 CPUs without AVX-512; the same bytes as ``RustBackend`` (no
    fused multiply-adds: every lane performs the scalar kernel's float64
    operations in the same order). ``backend="auto"`` prefers
    ``rust-avx512`` where both are available. ``available()`` is False on
    CPUs without AVX2, and when ``PRAWN_RS_DISABLE`` lists ``avx2``.
    """

    name = "rust-avx2"
    _kernel = "avx2"


class RustNeonBackend(RustBackend):
    """The ``rust-neon`` backend: ``rust`` with NEON kernels (aarch64).

    The same rasterizers and the same bytes as ``RustBackend``, with the
    pixel loops of ``rust-avx512`` on 128-bit NEON vectors (two float64
    lanes, each computing the scalar kernel's operations in the same
    order). ``available()`` is True on aarch64 (NEON is part of the
    architecture), False elsewhere and when ``PRAWN_RS_DISABLE`` lists
    ``neon``.
    """

    name = "rust-neon"
    _kernel = "neon"

    __slots__ = ()


class RustAmxBackend(RustBackend):
    """The ``rust-amx`` backend: experimental, opt-in by name only.

    ``rust-avx512`` with the polygon row accumulation done on Intel AMX
    tiles (the prefix sum as a multiply by a triangular ones matrix, on
    64-bit fixed-point deltas split into INT8 limbs: exact integer
    arithmetic). It is slower than ``rust-avx512`` (DESIGN.md 7.2), so
    ``backend="auto"`` never picks it; use ``backend="rust-amx"``. Its
    output can differ from ``rust`` by 1/255 where a blend lands on a
    rounding tie (exact fixed-point sums instead of sequential float
    ones). ``available()`` is False without AMX-TILE/AMX-INT8, without
    the AVX-512 kernels, off x86-64 Linux, when the kernel refuses the
    tile-data permission (asked on the first ``available()``), or when
    ``PRAWN_RS_DISABLE`` lists ``amx``; ``unavailable_reason()`` says why.
    """

    name = "rust-amx"
    _kernel = "amx"

    __slots__ = ()
