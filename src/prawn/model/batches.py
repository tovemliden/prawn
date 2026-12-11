"""Batch nodes: many primitives of one kind, stored as columns (DESIGN.md 3, 4.1).

Each numeric attribute is a read-only float64 ``memoryview`` of length N
over a private ``array.array('d')``. Inputs may be scalars (broadcast to N),
sequences, or buffer-protocol objects (``array.array``, ``memoryview``,
NumPy arrays) of float or int format; they are copied once.

Style is shared by all items (``style``). Paint colors may instead be given
per item as ``fill_colors`` / ``stroke_colors``: ``bytes`` of length 4*N,
RGBA8 with straight alpha. When ``fill_colors`` is set, ``style.fill`` must be
``INHERIT``. When ``stroke_colors`` is set, ``style.stroke`` must be
``INHERIT`` or a ``Stroke`` whose paint is ``INHERIT`` (it carries width,
caps and so on).

Batch nodes compare by value but are not hashable.
"""

import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from prawn._validate import describe, instance, member, validating
from prawn.errors import ValidationError
from prawn.limits import Limits
from prawn.model.columns import broadcast, to_colors, to_column, to_counts
from prawn.model.style import INHERIT, Stroke, Style, TextAnchor, TextBaseline
from prawn.model.text import check_font_family, check_text

__all__ = ["CircleBatch", "LineBatch", "PolylineBatch", "RectBatch", "TextBatch"]

type ColumnInput = float | Sequence[float] | Any
"""A scalar, a sequence of numbers, or a buffer-protocol object."""

type ColorsInput = bytes | Sequence[object] | Any | None
"""None, a uint8 buffer of 4*N bytes, or N Colors / color strings."""


def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


def _style_and_colors(
    obj: object, n: int, style: object, fill_colors: object, stroke_colors: object
) -> None:
    st = instance(Style, style, "style")
    fc = to_colors(fill_colors, n, "fill_colors")
    sc = to_colors(stroke_colors, n, "stroke_colors")
    if fc is not None and st.fill is not INHERIT:
        raise ValidationError(
            f"must be INHERIT when fill_colors is given, got {st.fill!r}", "style.fill"
        )
    if sc is not None:
        if st.stroke is not INHERIT and not isinstance(st.stroke, Stroke):
            raise ValidationError(
                "must be a Stroke (with paint INHERIT) or INHERIT when stroke_colors is given,"
                f" got {st.stroke!r}",
                "style.stroke",
            )
        if isinstance(st.stroke, Stroke) and st.stroke.paint is not INHERIT:
            raise ValidationError(
                f"must be INHERIT when stroke_colors is given, got {st.stroke.paint!r}",
                "style.stroke.paint",
            )
    _set(obj, "style", st)
    _set(obj, "fill_colors", fc)
    _set(obj, "stroke_colors", sc)


def _rebuild(cls: type, kwargs: dict[str, Any]) -> Any:
    return cls(**kwargs)


def _reduce(self: Any) -> tuple[Any, tuple[type, dict[str, Any]]]:
    """Pickle support: memoryviews do not pickle, so columns travel as arrays.

    Unpickling calls the constructor, so the result is validated again.
    """
    kwargs: dict[str, Any] = {}
    for name in self.__dataclass_fields__:
        value = getattr(self, name)
        if isinstance(value, memoryview):
            value = array.array("q", value) if value.format == "q" else array.array("d", value)
        kwargs[name] = value
    return (_rebuild, (type(self), kwargs))


def _same(self: Any, memo: object = None) -> Any:
    """Batches are immutable, so copies (shallow or deep) are the object itself."""
    return self


def _repr(obj: Any, n: int) -> str:
    parts = [f"n={n}", f"style={obj.style!r}"]
    for name in ("fill_colors", "stroke_colors"):
        value = getattr(obj, name)
        if value is not None:
            parts.append(f"{name}=<{len(value)} bytes>")
    return f"{type(obj).__name__}({', '.join(parts)})"


@dataclass(frozen=True, slots=True, init=False, repr=False)
class CircleBatch:
    """N circles: columns ``cx``, ``cy``, ``r`` (r >= 0)."""

    cx: memoryview
    cy: memoryview
    r: memoryview
    style: Style
    fill_colors: bytes | None
    stroke_colors: bytes | None

    __hash__ = None
    __reduce__ = _reduce
    __copy__ = _same
    __deepcopy__ = _same

    def __init__(
        self,
        *,
        cx: ColumnInput,
        cy: ColumnInput,
        r: ColumnInput,
        style: Style = Style(),  # noqa: B008 - Style is immutable
        fill_colors: ColorsInput = None,
        stroke_colors: ColorsInput = None,
    ) -> None:
        with validating("CircleBatch"):
            n, cols = broadcast(
                {
                    "cx": to_column(cx, "cx"),
                    "cy": to_column(cy, "cy"),
                    "r": to_column(r, "r", non_negative=True),
                }
            )
            for name, col in cols.items():
                _set(self, name, col)
            _style_and_colors(self, n, style, fill_colors, stroke_colors)

    def __len__(self) -> int:
        return len(self.cx)

    def __repr__(self) -> str:
        return _repr(self, len(self))


@dataclass(frozen=True, slots=True, init=False, repr=False)
class LineBatch:
    """N line segments: columns ``x1``, ``y1``, ``x2``, ``y2``."""

    x1: memoryview
    y1: memoryview
    x2: memoryview
    y2: memoryview
    style: Style
    fill_colors: bytes | None
    stroke_colors: bytes | None

    __hash__ = None
    __reduce__ = _reduce
    __copy__ = _same
    __deepcopy__ = _same

    def __init__(
        self,
        *,
        x1: ColumnInput,
        y1: ColumnInput,
        x2: ColumnInput,
        y2: ColumnInput,
        style: Style = Style(),  # noqa: B008
        fill_colors: ColorsInput = None,
        stroke_colors: ColorsInput = None,
    ) -> None:
        with validating("LineBatch"):
            n, cols = broadcast(
                {k: to_column(v, k) for k, v in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2))}
            )
            for name, col in cols.items():
                _set(self, name, col)
            _style_and_colors(self, n, style, fill_colors, stroke_colors)

    def __len__(self) -> int:
        return len(self.x1)

    def __repr__(self) -> str:
        return _repr(self, len(self))


@dataclass(frozen=True, slots=True, init=False, repr=False)
class RectBatch:
    """N axis-aligned rectangles: columns ``x``, ``y``, ``w``, ``h`` (w, h >= 0)."""

    x: memoryview
    y: memoryview
    w: memoryview
    h: memoryview
    style: Style
    fill_colors: bytes | None
    stroke_colors: bytes | None

    __hash__ = None
    __reduce__ = _reduce
    __copy__ = _same
    __deepcopy__ = _same

    def __init__(
        self,
        *,
        x: ColumnInput,
        y: ColumnInput,
        w: ColumnInput,
        h: ColumnInput,
        style: Style = Style(),  # noqa: B008
        fill_colors: ColorsInput = None,
        stroke_colors: ColorsInput = None,
    ) -> None:
        with validating("RectBatch"):
            n, cols = broadcast(
                {
                    "x": to_column(x, "x"),
                    "y": to_column(y, "y"),
                    "w": to_column(w, "w", non_negative=True),
                    "h": to_column(h, "h", non_negative=True),
                }
            )
            for name, col in cols.items():
                _set(self, name, col)
            _style_and_colors(self, n, style, fill_colors, stroke_colors)

    def __len__(self) -> int:
        return len(self.x)

    def __repr__(self) -> str:
        return _repr(self, len(self))


@dataclass(frozen=True, slots=True, init=False, repr=False)
class PolylineBatch:
    """N polylines with all vertices concatenated.

    ``x`` and ``y`` hold the M vertices of all polylines in order; ``counts``
    (int64, length N, each >= 0) says how many vertices each polyline has,
    and ``sum(counts) == M``. Per-item colors are per polyline.
    """

    x: memoryview
    y: memoryview
    counts: memoryview
    style: Style
    fill_colors: bytes | None
    stroke_colors: bytes | None

    __hash__ = None
    __reduce__ = _reduce
    __copy__ = _same
    __deepcopy__ = _same

    def __init__(
        self,
        *,
        x: ColumnInput,
        y: ColumnInput,
        counts: Sequence[int] | Any,
        style: Style = Style(),  # noqa: B008
        fill_colors: ColorsInput = None,
        stroke_colors: ColorsInput = None,
    ) -> None:
        with validating("PolylineBatch"):
            m, cols = broadcast({"x": to_column(x, "x"), "y": to_column(y, "y")})
            cts = to_counts(counts, "counts")
            total = sum(cts)
            if total != m:
                raise ValidationError(
                    f"counts sum to {total}, but there are {m} vertices", "counts"
                )
            limit = Limits.current().max_batch_length
            if len(cts) > limit:
                raise ValidationError(
                    f"batch has {len(cts)} items, more than max_batch_length={limit}"
                )
            _set(self, "x", cols["x"])
            _set(self, "y", cols["y"])
            _set(self, "counts", cts)
            _style_and_colors(self, len(cts), style, fill_colors, stroke_colors)

    def __len__(self) -> int:
        return len(self.counts)

    def __repr__(self) -> str:
        return _repr(self, len(self))


@dataclass(frozen=True, slots=True, init=False, repr=False)
class TextBatch:
    """N text labels: columns ``x``, ``y``, ``size`` (>= 0) and a tuple of strings.

    Font family, anchor and baseline are shared by all labels.
    """

    x: memoryview
    y: memoryview
    texts: tuple[str, ...]
    font_family: str
    size: memoryview
    anchor: TextAnchor
    baseline: TextBaseline
    style: Style
    fill_colors: bytes | None
    stroke_colors: bytes | None

    __hash__ = None
    __reduce__ = _reduce
    __copy__ = _same
    __deepcopy__ = _same

    def __init__(
        self,
        *,
        x: ColumnInput,
        y: ColumnInput,
        texts: Sequence[str],
        font_family: str = "sans-serif",
        size: ColumnInput = 16.0,
        anchor: TextAnchor | str = TextAnchor.START,
        baseline: TextBaseline | str = TextBaseline.ALPHABETIC,
        style: Style = Style(),  # noqa: B008
        fill_colors: ColorsInput = None,
        stroke_colors: ColorsInput = None,
    ) -> None:
        with validating("TextBatch"):
            if isinstance(texts, str) or not isinstance(texts, Sequence):
                raise ValidationError(
                    f"expected a sequence of strings, got {describe(texts)}", "texts"
                )
            labels = tuple(texts)
            for i, t in enumerate(labels):
                check_text(t, f"texts[{i}]")
            n, cols = broadcast(
                {
                    "x": to_column(x, "x"),
                    "y": to_column(y, "y"),
                    "size": to_column(size, "size", non_negative=True),
                },
                default_n=len(labels),
            )
            if len(labels) != n:
                raise ValidationError(f"has {len(labels)} strings, expected {n}", "texts")
            for name, col in cols.items():
                _set(self, name, col)
            _set(self, "texts", labels)
            _set(self, "font_family", check_font_family(font_family, "font_family"))
            _set(self, "anchor", member(TextAnchor, anchor, "anchor"))
            _set(self, "baseline", member(TextBaseline, baseline, "baseline"))
            _style_and_colors(self, n, style, fill_colors, stroke_colors)

    def __len__(self) -> int:
        return len(self.x)

    def __repr__(self) -> str:
        return _repr(self, len(self))
