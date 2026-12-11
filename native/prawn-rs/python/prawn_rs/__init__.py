"""prawn-rs: Rust rasterizer backends for prawn (DESIGN.md 7.2).

Installing this distribution registers the ``rust`` backend through the
``prawn.backends`` entry-point group, so ``prawn.render(doc)`` picks it up
automatically (``backend="auto"``) and ``prawn.backends.available()`` lists
it. It renders exactly what the reference backend renders (the same
coverage and rounding, so mostly the same bytes), in parallel, with the GIL
released.
"""

from prawn.lower import DisplayList
from prawn.raster.image import Image
from prawn_rs import _native

__all__ = ["RustBackend"]

_NATIVE_OPS = frozenset({"FillPolygons", "Circles", "Rects", "Lines", "Polylines"})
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
        return self._kernel in _native.kernels()

    def __repr__(self) -> str:
        threads = self._threads or None
        return f"RustBackend(threads={threads}, native_ops={self._native_ops})"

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
