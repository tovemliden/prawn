"""Text lowering (DESIGN.md 4.6, pipeline step 3).

Text never reaches a backend as text. For each label the font is resolved
from ``font_family`` through the ``prawn.font`` registry (an unknown family
raises ``prawn.font.FontError``), the string is shaped, placed by its
``anchor`` and ``baseline`` and turned into one ``prawn.Path`` of glyph
outlines in the node's user space (``Font.text_path``). That path is then
painted exactly as a ``<path>`` with the node's style would be
(``Lowerer.paint_path``): fill, stroke, opacity folding and layers follow
the same rules, and the result is ``FillPolygons``.

A ``TextBatch`` behaves like a group of such paths: its opacity applies to
the batch as a whole (a layer when more than one label draws something; all labels go
into one ``FillPolygons`` op),
and per-item ``fill_colors`` / ``stroke_colors`` replace the fill and
stroke paint of each label, with the stroke geometry resolved from the
batch's style. A later specialized ``Glyphs`` op would be added here, with
these paths as its fallback (DESIGN.md 5.1).
"""

from dataclasses import replace
from typing import TYPE_CHECKING

from prawn.color import Color
from prawn.font import get as get_font
from prawn.geometry import Affine
from prawn.lower.resolve import Resolved, resolve
from prawn.model.batches import TextBatch
from prawn.model.nodes import Text
from prawn.model.path import Path
from prawn.model.style import Style

if TYPE_CHECKING:
    from prawn.lower.lowering import Lowerer

__all__ = ["lower_text"]

_PLAIN = Style()  # every property inherited, opacity 1


def lower_text(
    lowerer: Lowerer, node: Text | TextBatch, ctm: Affine, parent: Resolved, alpha: float
) -> None:
    """Lower a ``Text`` or ``TextBatch`` node as filled and stroked glyph outlines."""
    if isinstance(node, Text):
        if alpha * node.style.opacity <= 0.0 or not node.content or node.size == 0.0:
            return
        if not _visible(resolve(parent, node.style), None, None):
            return  # nothing to paint: do not even resolve the font
        font = get_font(node.font_family)
        path = font.text_path(
            node.content, node.size, node.x, node.y, anchor=node.anchor, baseline=node.baseline
        )
        if path.segments:
            lowerer.paint_path(path, ctm, parent, node.style, alpha)
        return
    _lower_batch(lowerer, node, ctm, parent, alpha)


def _lower_batch(
    lowerer: Lowerer, node: TextBatch, ctm: Affine, parent: Resolved, alpha: float
) -> None:
    a = alpha * node.style.opacity
    if a <= 0.0 or not node.texts:
        return
    res = resolve(parent, node.style)
    fills, strokes = node.fill_colors, node.stroke_colors
    if not _visible(res, fills, strokes):
        return
    font = get_font(node.font_family)
    xs, ys, sizes = node.x.tolist(), node.y.tolist(), node.size.tolist()
    paths: list[tuple[int, Path]] = []
    for i, content in enumerate(node.texts):
        if not content or sizes[i] == 0.0:
            continue
        path = font.text_path(
            content, sizes[i], xs[i], ys[i], anchor=node.anchor, baseline=node.baseline
        )
        if path.segments:
            paths.append((i, path))
    if not paths:
        return

    def label(i: int) -> Resolved:
        r = res
        if fills is not None:
            r = replace(r, fill=Color(*fills[4 * i : 4 * i + 4]))
        if strokes is not None:
            r = replace(r, stroke_paint=Color(*strokes[4 * i : 4 * i + 4]))
        return r

    if len(paths) == 1:  # like a single-child group: fold the opacity (or layer fill + stroke)
        i, path = paths[0]
        lowerer.paint_path(path, ctm, label(i), _PLAIN, a)
        return
    if a < 1.0:
        lowerer.builder.layer_begin(a)
    lowerer.paint_paths(((path, label(i)) for i, path in paths), ctm)
    if a < 1.0:
        lowerer.builder.layer_end()


def _visible(res: Resolved, fills: bytes | None, strokes: bytes | None) -> bool:
    """False if neither the fill nor the stroke can paint anything."""
    fill = (fills is not None or (res.fill is not None and res.fill.a > 0)) and (
        res.fill_opacity > 0.0
    )
    paint = res.stroke_paint
    stroke = (
        res.stroke.width > 0.0
        and res.stroke_opacity > 0.0
        and (strokes is not None or (paint is not None and paint.a > 0))
    )
    return fill or stroke
