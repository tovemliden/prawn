"""Internal: the sfnt container and the basic tables (DESIGN.md 4.6).

Parses the table directory and ``head``, ``hhea``, ``maxp``, ``hmtx``,
``OS/2``, ``name`` and ``cmap`` (formats 4 and 12). Everything is
validated here, at load time, so later lookups cannot fail.
"""

import bisect
import re
from dataclasses import dataclass

from prawn.font._binary import Buf, FontError

TRUETYPE = 0x00010000
APPLE_TRUE = 0x74727565  # 'true'
OTTO = 0x4F54544F  # 'OTTO'
_NAMED_CONTAINERS = {0x74746366: "font collections (.ttc)", 0x774F4646: "WOFF", 0x774F4632: "WOFF2"}


def read_directory(font: Buf) -> tuple[int, dict[str, Buf]]:
    """The sfnt version and a window per table."""
    if len(font) < 12:
        raise FontError(f"font data is too short ({len(font)} bytes) to be a font")
    version = font.u32(0)
    if version in _NAMED_CONTAINERS:
        raise FontError(f"{_NAMED_CONTAINERS[version]} are not supported; pass a .ttf or .otf")
    if version not in (TRUETYPE, APPLE_TRUE, OTTO):
        raise FontError(f"not a TrueType or OpenType font (sfnt version 0x{version:08x})")
    num = font.u16(4)
    if 12 + 16 * num > len(font):
        raise FontError(f"table directory with {num} tables is longer than the font data")
    tables: dict[str, Buf] = {}
    for i in range(num):
        rec = 12 + 16 * i
        tag = font.tag(rec)
        offset = font.u32(rec + 8)
        length = font.u32(rec + 12)
        if offset + length > len(font):
            raise FontError(
                f"table {tag!r} (offset {offset}, length {length}) extends past the end "
                f"of the font data ({len(font)} bytes)"
            )
        tables.setdefault(tag, font.sub(offset, length, tag))
    return version, tables


def require(tables: dict[str, Buf], tag: str) -> Buf:
    t = tables.get(tag)
    if t is None:
        raise FontError(f"missing required table {tag!r}")
    return t


@dataclass(frozen=True, slots=True)
class Head:
    units_per_em: int
    long_loca: bool
    bbox: tuple[int, int, int, int]


def parse_head(t: Buf) -> Head:
    if len(t) < 54:
        raise t.fail(f"table is too short ({len(t)} bytes, need 54)")
    if t.u32(12) != 0x5F0F3CF5:
        raise t.fail("bad magic number")
    upem = t.u16(18)
    if not 16 <= upem <= 16384:
        raise t.fail(f"unitsPerEm must be in 16..16384, got {upem}")
    loca_format = t.i16(50)
    if loca_format not in (0, 1):
        raise t.fail(f"indexToLocFormat must be 0 or 1, got {loca_format}")
    return Head(upem, loca_format == 1, (t.i16(36), t.i16(38), t.i16(40), t.i16(42)))


@dataclass(frozen=True, slots=True)
class Hhea:
    ascender: int
    descender: int
    line_gap: int
    num_hmetrics: int


def parse_hhea(t: Buf) -> Hhea:
    if len(t) < 36:
        raise t.fail(f"table is too short ({len(t)} bytes, need 36)")
    return Hhea(t.i16(4), t.i16(6), t.i16(8), t.u16(34))


def parse_maxp(t: Buf) -> int:
    """The glyph count (numGlyphs). At most 65535 by the format."""
    if len(t) < 6:
        raise t.fail(f"table is too short ({len(t)} bytes, need 6)")
    n = t.u16(4)
    if n == 0:
        raise t.fail("numGlyphs is 0; a font needs at least the .notdef glyph")
    return n


def parse_hmtx(t: Buf, num_glyphs: int, num_hmetrics: int) -> tuple[int, ...]:
    """Advance widths for every glyph."""
    if not 1 <= num_hmetrics <= num_glyphs:
        raise FontError(f"hhea: numberOfHMetrics must be in 1..{num_glyphs}, got {num_hmetrics}")
    need = 4 * num_hmetrics + 2 * (num_glyphs - num_hmetrics)
    if len(t) < need:
        raise t.fail(f"table is too short for {num_glyphs} glyphs ({len(t)} bytes, need {need})")
    advances = t.u16s(0, 2 * num_hmetrics)[0::2]
    return advances + (advances[-1],) * (num_glyphs - num_hmetrics)


@dataclass(frozen=True, slots=True)
class Os2:
    typo_ascender: int
    typo_descender: int
    typo_line_gap: int
    use_typo_metrics: bool
    x_height: int | None
    cap_height: int | None


def parse_os2(t: Buf | None) -> Os2 | None:
    if t is None or len(t) < 78:
        return None
    version = t.u16(0)
    xh = ch = None
    if version >= 2 and len(t) >= 96:
        xh, ch = t.i16(86), t.i16(88)
    return Os2(t.i16(68), t.i16(70), t.i16(72), bool(t.u16(62) & 0x80), xh, ch)


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f￾￿\ud800-\udfff]")


def _decode_name(platform: int, encoding: int, raw: bytes) -> str | None:
    if (platform == 3 and encoding in (0, 1, 10)) or platform == 0:
        return raw.decode("utf-16-be", errors="replace")
    if platform == 1 and encoding == 0:
        return raw.decode("mac_roman", errors="replace")
    return None


def parse_family(t: Buf | None) -> str:
    """The family name: typographic family (16) if present, else family (1)."""
    if t is None:
        return "Untitled"
    if len(t) < 6:
        raise t.fail(f"table is too short ({len(t)} bytes)")
    count = t.u16(2)
    storage = t.u16(4)
    t.need(6, 12 * count)
    best: tuple[tuple[int, int], str] | None = None
    for i in range(count):
        platform, encoding, language, name_id, length, offset = t.u16s(6 + 12 * i, 6)
        if name_id not in (1, 16):
            continue
        text = _decode_name(platform, encoding, t.raw(storage + offset, length))
        if text is None:
            continue
        text = _CONTROL.sub("", text).strip()[:256].strip()
        if not text:
            continue
        rank_platform = (
            0
            if platform == 3 and language == 0x409
            else 1
            if platform == 3
            else 2
            if platform == 0
            else 3
        )
        rank = (0 if name_id == 16 else 1, rank_platform)
        if best is None or rank < best[0]:
            best = (rank, text)
    return best[1] if best is not None else "Untitled"


# --- cmap ----------------------------------------------------------------------

# Preferred subtables, best first: (platform, encoding, format).
_CMAP_PREFERENCE = [
    (3, 10, 12),
    (0, 6, 12),
    (0, 4, 12),
    (3, 1, 4),
    (0, 3, 4),
    (0, 2, 4),
    (0, 1, 4),
    (0, 0, 4),
    (3, 0, 4),
]


class Cmap:
    """Unicode code point -> glyph id, by binary search over validated ranges."""

    __slots__ = ("_deltas", "_ends", "_format12", "_glyph_index", "_num_glyphs", "_starts")

    def __init__(
        self,
        starts: tuple[int, ...],
        ends: tuple[int, ...],
        deltas: tuple[int, ...],
        glyph_index: tuple[tuple[int, ...] | None, ...] | None,
        num_glyphs: int,
    ) -> None:
        self._starts = starts
        self._ends = ends
        self._deltas = deltas  # format 12: start glyph id; format 4: idDelta
        self._format12 = glyph_index is None
        self._glyph_index = glyph_index or ()  # format 4: glyphIdArray slices
        self._num_glyphs = num_glyphs

    def lookup(self, cp: int) -> int:
        i = bisect.bisect_left(self._ends, cp)
        if i == len(self._ends) or cp < self._starts[i]:
            return 0
        if self._format12:
            gid = self._deltas[i] + cp - self._starts[i]
        elif (table := self._glyph_index[i]) is None:
            gid = (cp + self._deltas[i]) & 0xFFFF
        else:
            gid = table[cp - self._starts[i]]
            if gid:
                gid = (gid + self._deltas[i]) & 0xFFFF
        return gid if gid < self._num_glyphs else 0


def parse_cmap(t: Buf, num_glyphs: int) -> Cmap:
    if len(t) < 4:
        raise t.fail("table is too short")
    n = t.u16(2)
    t.need(4, 8 * n)
    found: dict[tuple[int, int, int], int] = {}
    for i in range(n):
        platform, encoding = t.u16(4 + 8 * i), t.u16(6 + 8 * i)
        offset = t.u32(8 + 8 * i)
        fmt = t.u16(offset)
        found.setdefault((platform, encoding, fmt), offset)
    for key in _CMAP_PREFERENCE:
        if key in found:
            sub = t.sub(found[key])
            return (
                _parse_format12(sub, num_glyphs)
                if key[2] == 12
                else _parse_format4(sub, num_glyphs)
            )
    raise t.fail("no supported Unicode subtable (formats 4 and 12 are supported)")


def _parse_format12(t: Buf, num_glyphs: int) -> Cmap:
    if len(t) < 16:
        raise t.fail("format 12 subtable is too short")
    count = t.u32(12)
    if count > (len(t) - 16) // 12:
        raise t.fail(f"format 12 subtable claims {count} groups, more than fit in the table")
    flat = t.u32s(16, 3 * count)
    starts, ends, first = flat[0::3], flat[1::3], flat[2::3]
    prev_end = -1
    for s, e in zip(starts, ends, strict=True):
        if s > e or s <= prev_end or e > 0x10FFFF:
            raise t.fail("format 12 groups must be sorted, non-overlapping Unicode ranges")
        prev_end = e
    return Cmap(starts, ends, first, None, num_glyphs)


def _parse_format4(t: Buf, num_glyphs: int) -> Cmap:
    if len(t) < 14:
        raise t.fail("format 4 subtable is too short")
    seg_x2 = t.u16(6)
    if seg_x2 % 2:
        raise t.fail("format 4 segCountX2 is odd")
    segs = seg_x2 // 2
    ends = t.u16s(14, segs)
    starts = t.u16s(16 + seg_x2, segs)
    deltas = t.u16s(16 + 2 * seg_x2, segs)
    range_pos = 16 + 3 * seg_x2
    range_offsets = t.u16s(range_pos, segs)
    tables: list[tuple[int, ...] | None] = []
    prev_end = -1
    for i in range(segs):
        s, e, ro = starts[i], ends[i], range_offsets[i]
        if s > e or s <= prev_end:
            raise t.fail("format 4 segments must be sorted, non-overlapping ranges")
        prev_end = e
        if ro == 0:
            tables.append(None)
        else:
            # The glyph index for c is at &idRangeOffset[i] + ro + 2 * (c - start).
            pos = range_pos + 2 * i + ro
            if pos + 2 * (e - s + 1) > len(t):
                if e == 0xFFFF and s == 0xFFFF:  # common: terminator with a bogus offset
                    tables.append((0,))
                    continue
                raise t.fail(f"format 4 segment {i} points outside the subtable")
            tables.append(t.u16s(pos, e - s + 1))
    return Cmap(starts, ends, deltas, tuple(tables), num_glyphs)
