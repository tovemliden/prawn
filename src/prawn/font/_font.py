"""Internal: the ``Font`` class, shaping and measurement (DESIGN.md 4.6)."""

import os
import threading
import warnings
from dataclasses import dataclass
from importlib.resources import files
from typing import NamedTuple, Never, Self

from prawn._validate import describe, member, number, validating
from prawn.errors import ValidationError
from prawn.font import _sfnt
from prawn.font._binary import Buf, FontError
from prawn.font._cff import Cff
from prawn.font._glyf import Glyf
from prawn.font._layout import Layout, shaping_work
from prawn.font._outline import Outline, bounds, quadratic_contours
from prawn.geometry import BBox
from prawn.limits import Limits
from prawn.model.path import Path
from prawn.model.style import TextAnchor, TextBaseline
from prawn.model.text import check_text

__all__ = ["Font", "MissingGlyphWarning", "ShapedGlyph", "TextMetrics"]

_DEFAULT_FILE = "NotoSans-Regular.ttf"
_CACHE_LIMIT = 65536  # entries per per-font cache (code points, bounding boxes)
# Outlines and paths are cached per font up to this many segments in total,
# so a hostile font whose glyphs each expand to 2^18 points cannot pin
# gigabytes; glyphs beyond the budget are rebuilt on every use.
_CACHE_SEGMENTS = 1 << 22
# Shaped strings (``Font._run``) are cached per font up to this many glyphs in
# total, for strings of at most _RUN_TEXT_LIMIT characters.
_CACHE_RUN_GLYPHS = 1 << 20
_RUN_TEXT_LIMIT = 256


class MissingGlyphWarning(UserWarning):
    """Text used characters the font has no glyph for; they are drawn as ``.notdef``."""


class ShapedGlyph(NamedTuple):
    """One positioned glyph from :meth:`Font.shape`.

    ``cluster`` is the index in the text of the first character this glyph
    represents (a ligature covers several). The glyph's origin is the pen
    position plus ``(x_offset, y_offset)``; the pen then moves right by
    ``x_advance``. Offsets follow the font's convention: y points up. Values
    are in font units, or in user units when ``shape`` is given a size.
    """

    glyph_id: int
    cluster: int
    x_advance: float
    x_offset: float
    y_offset: float


@dataclass(frozen=True, slots=True)
class TextMetrics:
    """The result of :meth:`Font.measure`, in user units.

    ``width`` is the advance width of the shaped text (kerning and ligatures
    included). ``ascent`` and ``descent`` are the font's line metrics, both
    positive: the distances above and below the baseline. ``bbox`` is the
    exact ink box of the glyph outlines, in SVG's y-down user space with the
    text origin (start of the baseline) at ``(0, 0)``, or ``None`` when no
    glyph draws anything (empty or blank text).
    """

    width: float
    ascent: float
    descent: float
    bbox: BBox | None


def _check_size(size: object) -> float:
    with validating("size"):
        value = number(size, "")
    if value < 0:
        raise ValidationError(f"must be >= 0, got {value!r}", "size")
    return value


class Run(NamedTuple):
    """Internal: a shaped string, cached per font (``Font._run``).

    Per glyph: the id, the pen position plus x offset and the y offset, in
    font units, exactly as ``text_path`` places it; ``advance`` is the sum
    of the advances (``sum`` of the shaped advances, the same value
    ``text_path`` uses for the anchor). ``missing`` lists the characters
    the font has no glyph for, warned about on every use.
    """

    glyphs: tuple[int, ...]
    offsets: tuple[float, ...]
    rises: tuple[float, ...]
    advance: float
    missing: tuple[str, ...]


class Font:
    """A parsed, validated TrueType (``glyf``) or OpenType (``CFF``) font.

    Build one with :meth:`Font.default` (the bundled Noto Sans) or
    :meth:`Font.load`. A font is immutable and safe to share between
    threads; parsed glyph outlines are cached internally.
    """

    __slots__ = (
        "_advances",
        "_bbox_cache",
        "_cached_segments",
        "_cff",
        "_cmap",
        "_cmap_cache",
        "_data",
        "_family",
        "_glyf",
        "_head",
        "_hhea",
        "_layout",
        "_layout_tables",
        "_lock",
        "_num_glyphs",
        "_os2",
        "_outline_cache",
        "_path_cache",
        "_run_cache",
        "_run_glyphs",
        "_units_per_em",
    )

    _advances: tuple[int, ...]
    _bbox_cache: dict[int, tuple[float, float, float, float] | None]
    _cached_segments: int
    _cff: Cff | None
    _cmap: _sfnt.Cmap
    _cmap_cache: dict[int, int]
    _data: bytes
    _family: str
    _glyf: Glyf | None
    _head: _sfnt.Head
    _hhea: _sfnt.Hhea
    _layout: Layout | None
    _layout_tables: tuple[Buf | None, Buf | None, Buf | None, Buf | None]
    _lock: threading.Lock
    _num_glyphs: int
    _os2: _sfnt.Os2 | None
    _outline_cache: dict[int, Outline]
    _path_cache: dict[int, Path]
    _run_cache: dict[tuple[str, bool, bool], Run]
    _run_glyphs: int
    _units_per_em: int

    def __new__(cls, *args: object, **kwargs: object) -> Never:
        # Internal construction goes through ``_parse`` (``object.__new__``);
        # there is deliberately no public constructor.
        raise TypeError("use Font.default() or Font.load(...) to get a Font")

    # --- construction ---

    @classmethod
    def default(cls) -> Font:
        """The bundled font (Noto Sans Regular, SIL Open Font License 1.1)."""
        font = _DEFAULT.get("font")
        if font is None:
            with _DEFAULT_LOCK:
                font = _DEFAULT.get("font")
                if font is None:
                    data = files("prawn.font").joinpath("data", _DEFAULT_FILE).read_bytes()
                    font = cls._parse(data)
                    _DEFAULT["font"] = font
        return font

    @classmethod
    def load(
        cls,
        source: str | os.PathLike[str] | bytes | bytearray | memoryview,
        *,
        limits: Limits | None = None,
    ) -> Font:
        """Parse a ``.ttf`` / ``.otf`` file, given as a path or as bytes.

        The font is untrusted input: everything is bounds-checked and
        ``Limits.max_font_bytes`` applies (``limits``, or the current
        limits). Malformed or unsupported fonts raise ``FontError``.
        """
        if limits is not None and not isinstance(limits, Limits):
            raise ValidationError(
                f"expected prawn.Limits or None, got {describe(limits)}", "Font.load.limits"
            )
        limit = (limits if limits is not None else Limits.current()).max_font_bytes
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
            if len(data) > limit:
                raise FontError(f"font is {len(data)} bytes, more than max_font_bytes={limit}")
        elif isinstance(source, (str, os.PathLike)):
            with open(source, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if size > limit:
                    raise FontError(f"font file is {size} bytes, more than max_font_bytes={limit}")
                data = f.read(limit + 1)
            if len(data) > limit:
                raise FontError(f"font file is more than max_font_bytes={limit} bytes")
        else:
            raise ValidationError(
                f"expected a path or bytes, got {describe(source)}", "Font.load.source"
            )
        return cls._parse(data)

    @classmethod
    def _parse(cls, data: bytes) -> Self:
        self = object.__new__(cls)
        self._data = data
        buf = Buf(data, "font")
        version, tables = _sfnt.read_directory(buf)
        head = _sfnt.parse_head(_sfnt.require(tables, "head"))
        hhea = _sfnt.parse_hhea(_sfnt.require(tables, "hhea"))
        num_glyphs = _sfnt.parse_maxp(_sfnt.require(tables, "maxp"))
        advances = _sfnt.parse_hmtx(_sfnt.require(tables, "hmtx"), num_glyphs, hhea.num_hmetrics)
        cmap = _sfnt.parse_cmap(_sfnt.require(tables, "cmap"), num_glyphs)
        self._family = _sfnt.parse_family(tables.get("name"))
        self._os2 = _sfnt.parse_os2(tables.get("OS/2"))
        self._glyf = None
        self._cff = None
        if "CFF " in tables and (version == _sfnt.OTTO or "glyf" not in tables):
            self._cff = Cff(tables["CFF "], num_glyphs)
        elif "glyf" in tables or "loca" in tables:
            self._glyf = Glyf(
                _sfnt.require(tables, "glyf"),
                _sfnt.require(tables, "loca"),
                head.long_loca,
                num_glyphs,
            )
        elif "CFF2" in tables:
            raise FontError("CFF2 (variable OpenType) outlines are not supported")
        else:
            raise FontError("missing required table 'glyf' (TrueType) or 'CFF ' (OpenType)")
        self._units_per_em = head.units_per_em
        self._num_glyphs = num_glyphs
        self._head = head
        self._hhea = hhea
        self._advances = advances
        self._cmap = cmap
        self._layout_tables = (
            tables.get("GPOS"),
            tables.get("GSUB"),
            tables.get("kern"),
            tables.get("GDEF"),
        )
        self._layout = None
        self._lock = threading.Lock()
        self._cmap_cache = {}
        self._outline_cache = {}
        self._path_cache = {}
        self._bbox_cache = {}
        self._cached_segments = 0
        self._run_cache = {}
        self._run_glyphs = 0
        return self

    def __repr__(self) -> str:
        return f"<Font {self.family!r}, {self.num_glyphs} glyphs, {self.outline_format}>"

    def __reduce__(self) -> tuple[object, ...]:
        raise TypeError("Font objects cannot be pickled; load the font again in the worker")

    # --- metrics ---

    @property
    def family(self) -> str:
        """The family name from the ``name`` table (typographic family if present)."""
        return self._family

    @property
    def units_per_em(self) -> int:
        """Font units per em: glyph coordinates are scaled by ``size / units_per_em``."""
        return self._units_per_em

    @property
    def num_glyphs(self) -> int:
        """Number of glyphs, including ``.notdef`` (glyph 0)."""
        return self._num_glyphs

    @property
    def outline_format(self) -> str:
        """``"truetype"`` (quadratic ``glyf`` outlines) or ``"cff"`` (cubic)."""
        return "cff" if self._cff is not None else "truetype"

    @property
    def ascender(self) -> int:
        """Distance from the baseline to the top of the line, in font units (> 0)."""
        os2 = self._os2
        return (
            os2.typo_ascender if os2 is not None and os2.use_typo_metrics else self._hhea.ascender
        )

    @property
    def descender(self) -> int:
        """Distance from the baseline to the bottom of the line, font units (< 0)."""
        os2 = self._os2
        return (
            os2.typo_descender if os2 is not None and os2.use_typo_metrics else self._hhea.descender
        )

    @property
    def line_gap(self) -> int:
        """Recommended extra space between lines, in font units."""
        os2 = self._os2
        return (
            os2.typo_line_gap if os2 is not None and os2.use_typo_metrics else self._hhea.line_gap
        )

    @property
    def x_height(self) -> int | None:
        """Height of lowercase x from ``OS/2`` (version 2+), in font units."""
        return self._os2.x_height if self._os2 is not None else None

    @property
    def cap_height(self) -> int | None:
        """Height of capital letters from ``OS/2`` (version 2+), in font units."""
        return self._os2.cap_height if self._os2 is not None else None

    def _baseline_shift(self, baseline: TextBaseline) -> float:
        """How far below ``y`` the alphabetic baseline is when ``baseline`` is at ``y``.

        In font units; the SVG/CSS baselines are taken from the font's line
        metrics (``middle`` falls back to x-height = em / 2 without OS/2).
        """
        match baseline:
            case TextBaseline.ALPHABETIC:
                return 0.0
            case TextBaseline.TEXT_TOP:
                return float(self.ascender)
            case TextBaseline.TEXT_BOTTOM:
                return float(self.descender)
            case TextBaseline.CENTRAL:
                return (self.ascender + self.descender) / 2.0
            case TextBaseline.MIDDLE:
                xh = self.x_height
                return (xh if xh else self.units_per_em / 2.0) / 2.0
            case TextBaseline.HANGING:
                return 0.8 * self.ascender

    def _check_gid(self, glyph_id: object) -> int:
        if isinstance(glyph_id, bool) or not isinstance(glyph_id, int):
            raise ValidationError(f"expected int, got {describe(glyph_id)}", "glyph_id")
        if not 0 <= glyph_id < self.num_glyphs:
            raise ValidationError(
                f"must be in 0..{self.num_glyphs - 1}, got {glyph_id}", "glyph_id"
            )
        return glyph_id

    def glyph_id(self, char: str) -> int:
        """The glyph for one character, or 0 (``.notdef``) if the font has none."""
        if not isinstance(char, str) or len(char) != 1:
            raise ValidationError(f"expected a single character, got {describe(char)}", "char")
        return self._lookup(ord(char))

    def _lookup(self, cp: int) -> int:
        cache = self._cmap_cache
        gid = cache.get(cp)
        if gid is None:
            gid = self._cmap.lookup(cp)
            if len(cache) < _CACHE_LIMIT:
                cache[cp] = gid  # dict writes are atomic; racing writers agree
        return gid

    def advance(self, glyph_id: int) -> int:
        """The glyph's advance width in font units (from ``hmtx``)."""
        return self._advances[self._check_gid(glyph_id)]

    # --- outlines ---

    def _cache_put[T](self, cache: dict[int, T], gid: int, value: T, size: int) -> T:
        """Store ``value`` (``size`` segments) unless the segment budget is spent.

        Returns the cached value, so racing threads all end up with one object.
        """
        with self._lock:
            existing = cache.get(gid)
            if existing is not None:
                return existing
            if self._cached_segments + size + 1 <= _CACHE_SEGMENTS:
                self._cached_segments += size + 1
                cache[gid] = value
        return value

    def _outline(self, gid: int) -> Outline:
        outline = self._outline_cache.get(gid)
        if outline is None:
            if self._cff is not None:
                built = self._cff.outline(gid)
            elif self._glyf is not None:
                built = quadratic_contours(self._glyf.contours(gid))
            else:  # pragma: no cover - _parse always sets one of them
                raise FontError("font has no outlines")
            outline = self._cache_put(self._outline_cache, gid, built, len(built))
        return outline

    def glyph_outline(self, glyph_id: int) -> Path:
        """The glyph's outline as a ``prawn.Path`` in font units, y up.

        TrueType glyphs use ``M L Q Z`` segments, CFF glyphs ``M L C Z``.
        A glyph that draws nothing (such as the space) is an empty path.
        """
        gid = self._check_gid(glyph_id)
        path = self._path_cache.get(gid)
        if path is None:
            outline = self._outline(gid)
            path = self._cache_put(self._path_cache, gid, Path(outline), len(outline))
        return path

    def _bounds(self, gid: int) -> tuple[float, float, float, float] | None:
        if gid in self._bbox_cache:
            return self._bbox_cache[gid]
        b = bounds(self._outline(gid))
        if len(self._bbox_cache) < _CACHE_LIMIT:
            self._bbox_cache[gid] = b
        return b

    def glyph_bbox(self, glyph_id: int) -> BBox | None:
        """The exact bounding box of the glyph's outline (font units, y up), or None."""
        b = self._bounds(self._check_gid(glyph_id))
        return None if b is None else BBox(*b)

    # --- shaping ---

    def _get_layout(self) -> Layout:
        layout = self._layout
        if layout is None:
            with self._lock:
                layout = self._layout
                if layout is None:
                    layout = Layout(self.num_glyphs, *self._layout_tables)
                    self._layout = layout
        return layout

    def _shape_core(
        self, text: object, kerning: bool, ligatures: bool
    ) -> tuple[list[int], list[int], list[float], list[float], list[float], tuple[str, ...]]:
        """Shape without warning; also returns the characters that have no glyph."""
        text = check_text(text, "text")
        glyphs: list[int] = []
        missing: dict[str, None] = {}
        for ch in text:
            gid = self._lookup(ord(ch))
            if gid == 0:
                missing[ch] = None
            glyphs.append(gid)
        clusters = list(range(len(glyphs)))
        layout = self._get_layout() if glyphs and (kerning or ligatures) else None
        work = shaping_work(len(glyphs), "layout")
        if layout is not None and ligatures:
            layout.ligate(glyphs, clusters, work)
        advances = self._advances
        x_adv: list[float] = [advances[g] for g in glyphs]
        x_off: list[float] = [0.0] * len(glyphs)
        y_off: list[float] = [0.0] * len(glyphs)
        if layout is not None and kerning:
            layout.kern(glyphs, x_adv, x_off, y_off, work)
        return glyphs, clusters, x_adv, x_off, y_off, tuple(missing)

    def _warn_missing(self, missing: tuple[str, ...], stacklevel: int) -> None:
        chars = ", ".join(f"{c!r} (U+{ord(c):04X})" for c in missing[:20])
        more = f" and {len(missing) - 20} more" if len(missing) > 20 else ""
        warnings.warn(
            f"font {self.family!r} has no glyph for {chars}{more}; drawn as .notdef",
            MissingGlyphWarning,
            stacklevel=stacklevel + 1,
        )

    def _shape(
        self, text: object, kerning: bool, ligatures: bool
    ) -> tuple[list[int], list[int], list[float], list[float], list[float]]:
        glyphs, clusters, x_adv, x_off, y_off, missing = self._shape_core(text, kerning, ligatures)
        if missing:
            self._warn_missing(missing, 3)  # the caller of shape() / measure()
        return glyphs, clusters, x_adv, x_off, y_off

    def _run(self, text: object, kerning: bool, ligatures: bool, stacklevel: int = 2) -> Run:
        """``text`` shaped and placed along the baseline, from the per-font cache.

        Warns about missing glyphs on every call (``stacklevel`` counts from
        the caller of ``_run``). The cache is a dict read without a lock
        (single atomic reads); entries are added under the font's lock while
        the glyph budget lasts, and are immutable, so racing threads at worst
        shape the same string twice and agree on the result.
        """
        key = (text, kerning, ligatures) if type(text) is str else None
        run = self._run_cache.get(key) if key is not None else None
        if run is None:
            glyphs, _, x_adv, x_off, y_off, missing = self._shape_core(text, kerning, ligatures)
            offsets: list[float] = []
            pen = 0.0
            for a, dx in zip(x_adv, x_off, strict=True):
                offsets.append(pen + dx)
                pen += a
            run = Run(tuple(glyphs), tuple(offsets), tuple(y_off), sum(x_adv), missing)
            if key is not None and len(key[0]) <= _RUN_TEXT_LIMIT:
                with self._lock:
                    if self._run_glyphs + len(glyphs) + 1 <= _CACHE_RUN_GLYPHS:
                        self._run_glyphs += len(glyphs) + 1
                        run = self._run_cache.setdefault(key, run)
        if run.missing:
            self._warn_missing(run.missing, stacklevel + 1)
        return run

    def _origin(
        self, run: Run, size: float, x: float, y: float, anchor: TextAnchor, baseline: TextBaseline
    ) -> tuple[float, float, float]:
        """The scale ``size / units_per_em`` and the pen origin of ``run`` placed at (x, y)."""
        s = size / self.units_per_em
        if anchor is not TextAnchor.START:
            x -= run.advance * s * (0.5 if anchor is TextAnchor.MIDDLE else 1.0)
        y += self._baseline_shift(baseline) * s
        return s, x, y

    def shape(
        self, text: str, size: float | None = None, *, kerning: bool = True, ligatures: bool = True
    ) -> tuple[ShapedGlyph, ...]:
        """Map text to positioned glyphs: cmap, standard ligatures, kerning.

        Values are in font units, or scaled to user units by
        ``size / units_per_em`` when ``size`` is given. Characters the font
        has no glyph for become glyph 0 (``.notdef``) and are reported in
        one ``MissingGlyphWarning``.
        """
        s = 1.0 if size is None else _check_size(size) / self.units_per_em
        glyphs, clusters, x_adv, x_off, y_off = self._shape(text, kerning, ligatures)
        return tuple(
            ShapedGlyph(g, c, a * s, dx * s, dy * s)
            for g, c, a, dx, dy in zip(glyphs, clusters, x_adv, x_off, y_off, strict=True)
        )

    def measure(
        self, text: str, size: float, *, kerning: bool = True, ligatures: bool = True
    ) -> TextMetrics:
        """Width, ascent, descent and ink bbox of ``text`` at ``size`` (user units)."""
        s = _check_size(size) / self.units_per_em
        glyphs, _clusters, x_adv, x_off, y_off = self._shape(text, kerning, ligatures)
        pen = 0.0
        box: list[float] | None = None
        for g, a, dx, dy in zip(glyphs, x_adv, x_off, y_off, strict=True):
            b = self._bounds(g)
            if b is not None:
                x0, y0 = pen + dx + b[0], dy + b[1]
                x1, y1 = pen + dx + b[2], dy + b[3]
                if box is None:
                    box = [x0, y0, x1, y1]
                else:
                    box = [min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)]
            pen += a
        bbox = None
        if box is not None:  # font y-up -> SVG y-down
            bbox = BBox(box[0] * s, -box[3] * s, box[2] * s, -box[1] * s)
        return TextMetrics(pen * s, self.ascender * s, -self.descender * s, bbox)

    def text_path(
        self,
        text: str,
        size: float,
        x: float = 0.0,
        y: float = 0.0,
        *,
        anchor: TextAnchor | str = TextAnchor.START,
        baseline: TextBaseline | str = TextBaseline.ALPHABETIC,
        kerning: bool = True,
        ligatures: bool = True,
    ) -> Path:
        """The outlines of ``text`` as one ``prawn.Path`` in SVG user space.

        y points down, as in SVG, and ``size`` is the font size in user
        units. ``(x, y)`` is placed as SVG's ``text-anchor`` and
        ``dominant-baseline`` place it: with the defaults the text starts at
        ``(x, y)`` on its alphabetic baseline and runs to the right;
        ``anchor="middle"`` / ``"end"`` put the middle / end of the advance
        width at ``x``, and ``baseline`` puts that line of the font at ``y``
        (``text-top`` / ``text-bottom``: the ascender / descender line;
        ``central``: halfway between them; ``middle``: half the x-height
        above the baseline; ``hanging``: 0.8 of the ascender).
        """
        size = _check_size(size)
        with validating("text_path"):
            x0 = number(x, "x")
            y0 = number(y, "y")
            how = member(TextAnchor, anchor, "anchor")
            line = member(TextBaseline, baseline, "baseline")
        run = self._run(text, kerning, ligatures)
        s, x0, y0 = self._origin(run, size, x0, y0, how, line)
        return self._place(run, s, x0, y0)

    def _place(self, run: Run, s: float, x0: float, y0: float) -> Path:
        """The outlines of ``run`` scaled by ``s`` with its pen origin at (x0, y0), as a Path."""
        # Check the size before building anything: a long text in a font
        # with heavy glyphs would otherwise allocate far past the limit.
        limit = Limits.current().max_path_segments
        outlines: list[Outline] = []
        total = 0
        for g in run.glyphs:
            outline = self._outline(g)
            total += len(outline)
            if total > limit:
                raise ValidationError(
                    f"text outlines have more than max_path_segments={limit} segments", "text"
                )
            outlines.append(outline)
        segments: list[tuple[str, *tuple[float, ...]]] = []
        for outline, pdx, dy in zip(outlines, run.offsets, run.rises, strict=True):
            ox = x0 + pdx * s
            oy = y0 - dy * s
            for seg in outline:
                cmd = seg[0]
                coords = seg[1:]
                mapped = [ox + v * s if k % 2 == 0 else oy - v * s for k, v in enumerate(coords)]
                segments.append((cmd, *mapped))
        return Path(segments)


_DEFAULT: dict[str, Font] = {}
_DEFAULT_LOCK = threading.Lock()
