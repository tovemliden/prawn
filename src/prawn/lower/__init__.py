"""Lowering: model -> display list (DESIGN.md 5). Internal, not public API.

``lower(document, supported_ops=..., tolerance=0.1)`` resolves style and
transforms, flattens curves, expands strokes and emits a ``DisplayList``
(format: docs/DISPLAYLIST.md) for a backend. Batch ops a backend does not
support fall back to ``FillPolygons``.

Submodules: ``resolve`` (inherited style, opacity, transforms), ``flatten``
(Béziers and arcs), ``stroke`` (joins, caps, dashes), ``displaylist`` (the
binary format, builder and validator), ``lowering`` (the pass), ``text``
(text as glyph outlines through ``prawn.font``) and ``budget`` (the vertex
budget of one call, ``Limits.max_lowered_vertices``).
"""

from prawn.lower.displaylist import DisplayList, DisplayListError
from prawn.lower.lowering import ALL_OPS, lower

__all__ = ["ALL_OPS", "DisplayList", "DisplayListError", "lower"]
