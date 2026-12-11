"""Fonts: parsing, shaping, measuring and glyph outlines (DESIGN.md 4.6).

Pure Python and untrusted-input safe. ``Font.default()`` is the bundled
Noto Sans (SIL Open Font License 1.1, see ``data/OFL.txt``);
``Font.load(path_or_bytes)`` reads a ``.ttf`` or ``.otf`` file::

    font = Font.default()
    m = font.measure("Δt = 3.2 ms", 14)  # width, ascent, descent, bbox
    glyphs = font.shape("office")  # glyph ids and positions (ligatures, kerning)
    path = font.text_path("Δt", 14, x=10, y=20)  # outlines as a prawn.Path

Text nodes name their font by family (``Text.font_family``); ``get``
resolves such a name and ``register`` adds fonts. Shaping covers Western
scripts left to right: character to glyph mapping, standard ligatures
(GSUB ``liga``) and pair kerning (GPOS ``kern``, or the ``kern`` table).
Characters without a glyph become ``.notdef`` and raise a
``MissingGlyphWarning``. Malformed fonts raise ``FontError``.
"""

from prawn.font._binary import FontError
from prawn.font._font import Font, MissingGlyphWarning, ShapedGlyph, TextMetrics
from prawn.font._registry import get, register

__all__ = [
    "Font",
    "FontError",
    "MissingGlyphWarning",
    "ShapedGlyph",
    "TextMetrics",
    "get",
    "register",
]
