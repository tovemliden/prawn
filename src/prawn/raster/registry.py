"""Backend registry (DESIGN.md 7.1).

The ``reference`` backend is built in. Other backends register through the
``prawn.backends`` entry-point group: the entry point's name is the
backend's name, and it loads either a backend object or a callable (such
as a class) that returns one when called with no arguments. Plugins are
loaded once, on first use, and a plugin that fails to load, or does not
look like a backend, counts as unavailable rather than breaking prawn. A
plugin cannot replace ``reference``.

``get("auto")`` returns the first available backend in the auto order,
unless the ``PRAWN_BACKEND`` environment variable names one. The auto order
is ``PRIORITY``, except that a backend which has a ``hardware_accelerated()``
method and reports False there (``gl`` on a software rasterizer such as
llvmpipe) is tried only after the other backends and just before
``reference`` (DESIGN.md 7.1).
"""

import os
import threading
from importlib.metadata import EntryPoint, entry_points

from prawn._validate import describe
from prawn.errors import BackendUnavailableError, ValidationError
from prawn.raster.backend import Backend

__all__ = ["ENTRY_POINT_GROUP", "ENV_VAR", "PRIORITY", "available", "clear_cache", "get"]

ENTRY_POINT_GROUP = "prawn.backends"
ENV_VAR = "PRAWN_BACKEND"
PRIORITY: tuple[str, ...] = ("gl", "rust-avx512", "rust-avx2", "rust-neon", "rust", "reference")
"""The order in which ``backend="auto"`` tries backends, fastest first (measured).

A backend that reports ``hardware_accelerated() == False`` moves to just
before ``reference``. Backends not listed (``rust-amx``, experimental and
slower than ``rust-avx512``, and third-party ones) are used only by name."""

_lock = threading.Lock()
_plugins: dict[str, Backend | None] | None = None  # guarded by _lock; None = not loaded yet


def _builtin() -> Backend:
    from prawn.backends.reference import ReferenceBackend

    return ReferenceBackend()


def _load(ep: EntryPoint) -> Backend | None:
    name = ep.name
    try:
        obj = ep.load()
        if isinstance(obj, type) or (not isinstance(obj, Backend) and callable(obj)):
            obj = obj()
    except Exception:  # a broken plugin is unavailable, not fatal
        return None
    if not isinstance(obj, Backend) or obj.name != name:
        return None
    return obj


def _registry() -> dict[str, Backend | None]:
    global _plugins  # a lock-guarded, load-once cache
    with _lock:
        if _plugins is None:
            found: dict[str, Backend | None] = {"reference": _builtin()}
            for ep in entry_points(group=ENTRY_POINT_GROUP):
                if ep.name not in found:
                    found[ep.name] = _load(ep)
            _plugins = found
        return _plugins


def clear_cache() -> None:
    """Forget the loaded plugins, so the next lookup scans the entry points again."""
    global _plugins
    with _lock:
        _plugins = None


def _usable(backend: Backend | None) -> bool:
    if backend is None:
        return False
    try:
        return bool(backend.available())
    except Exception:  # a failing probe means unavailable
        return False


def _on_hardware(backend: Backend | None) -> bool:
    """False if the backend says it runs on a software fallback (or its probe fails)."""
    probe = getattr(backend, "hardware_accelerated", None)
    if probe is None:
        return True
    try:
        return bool(probe())
    except Exception:  # a failing probe: assume the slow path
        return False


def _auto_order() -> list[str]:
    """The usable backends in the order ``backend="auto"`` tries them."""
    reg = _registry()
    usable = [n for n in PRIORITY if n != "reference" and n in reg and _usable(reg[n])]
    fast = [n for n in usable if _on_hardware(reg[n])]
    return [*fast, *(n for n in usable if n not in fast), "reference"]


def available() -> list[str]:
    """Names of the backends that can run here: ``PRIORITY`` order first, then the rest sorted."""
    reg = _registry()
    names = [n for n in PRIORITY if n in reg] + sorted(n for n in reg if n not in PRIORITY)
    return [n for n in names if _usable(reg[n])]


def _named(name: str, origin: str = "") -> Backend:
    reg = _registry()
    backend = reg.get(name)
    if backend is None or not _usable(backend):
        known = ", ".join(available())
        what = "unknown" if name not in reg else "not available here"
        raise BackendUnavailableError(f"backend {name!r}{origin} is {what} (available: {known})")
    return backend


def get(backend: str | Backend = "auto") -> Backend:
    """The backend for a name, ``"auto"``, or a backend object (returned as is).

    Raises ``BackendUnavailableError`` for an unknown or unavailable backend.
    """
    if isinstance(backend, str):
        if backend != "auto":
            return _named(backend)
        override = os.environ.get(ENV_VAR, "").strip()
        if override:
            return _named(override, f" (from {ENV_VAR})")
        return _named(_auto_order()[0])
    if isinstance(backend, Backend):
        if not _usable(backend):
            raise BackendUnavailableError(f"backend {backend.name!r} is not available here")
        return backend
    raise ValidationError(
        f"expected a backend name or a Backend, got {describe(backend)}", "backend"
    )
