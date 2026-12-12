"""Resource limits that guard against hostile or runaway input (DESIGN.md 4.4).

The limits in effect are taken from a context variable, so they are per
thread and per asyncio task. There are three ways to set them:

* ``Canvas(..., limits=Limits(max_batch_length=10**8))`` for one canvas;
* ``with Limits(max_depth=16).use(): ...`` for everything built inside the
  block (model constructors, the SVG, font and PNG readers, lowering,
  images and rendering);
* otherwise the defaults of ``Limits()`` apply.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields

from prawn._validate import describe
from prawn.errors import ValidationError

__all__ = ["Limits"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """Upper bounds enforced when model objects are built or input is parsed.

    All values are positive ints.
    """

    max_depth: int = 256
    """Maximum nesting depth of groups."""
    max_path_segments: int = 10_000_000
    """Maximum number of segments in one Path."""
    max_batch_length: int = 100_000_000
    """Maximum number of items in one batch node."""
    max_document_nodes: int = 10_000_000
    """Maximum number of nodes in a document (a batch counts as one node)."""
    max_text_length: int = 1_000_000
    """Maximum number of characters in one text string."""
    max_svg_bytes: int = 256 * 1024 * 1024
    """Maximum size of SVG input, in bytes."""
    max_font_bytes: int = 64 * 1024 * 1024
    """Maximum size of a font file, in bytes."""
    max_lowered_vertices: int = 100_000_000
    """Maximum number of vertices one lowering call may make from curves, arcs,
    round joins and caps, and dashes (the parts that multiply the input)."""
    max_image_pixels: int = 100_000_000
    """Maximum number of pixels (width * height) of an Image: one made by
    ``Image(...)`` or ``render()``, or decoded from a PNG file."""

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValidationError(
                    f"expected a positive int, got {describe(value)}", f"Limits.{f.name}"
                )
            if value <= 0:
                raise ValidationError(f"must be > 0, got {value}", f"Limits.{f.name}")

    @staticmethod
    def current() -> Limits:
        """The limits in effect in this context."""
        return _CURRENT.get()

    @contextmanager
    def use(self) -> Generator[Limits]:
        """Make these limits current for the duration of a ``with`` block."""
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)


_CURRENT: ContextVar[Limits] = ContextVar("prawn_limits", default=Limits())  # noqa: B039 - frozen


class using:  # used like a function: ``with using(limits):``
    """``limits.use()`` for internal hot paths (internal).

    The same effect as the public ``Limits.use()``, as a slotted class: a
    ``@contextmanager`` generator costs several times as much, and the
    Canvas enters one per drawing call.
    """

    __slots__ = ("limits", "token")

    def __init__(self, limits: Limits) -> None:
        self.limits = limits

    def __enter__(self) -> Limits:
        self.token = _CURRENT.set(self.limits)
        return self.limits

    def __exit__(self, *exc: object) -> None:
        _CURRENT.reset(self.token)
