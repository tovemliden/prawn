"""Test helpers that take sfnt fonts apart and put them back together.

They are written independently of ``prawn.font`` (plain ``struct``), so the
tests do not trust the code under test to build their inputs. Used to make
hostile fonts by mutating the bundled font, and small synthetic tables
(GPOS, GSUB, kern, CFF) whose exact contents the tests control.
"""

import struct
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

BUNDLED: bytes = files("prawn.font").joinpath("data/NotoSans-Regular.ttf").read_bytes()
OTF: bytes = (Path(__file__).parent / "data" / "NotoSans-Regular.otf").read_bytes()

# Glyph ids and values in the bundled Noto Sans, cross-checked with fontTools.
GID = {"A": 36, "V": 57, "a": 68, "f": 73, "i": 76, "Δ": 353, "Ω": 373, "ж": 462, "Я": 455}
GID |= {"é": 171, " ": 3, "o": 82, "B": 37, "T": 55}
FI_LIGATURE = 1654
FFI_LIGATURE = 1656
AACUTE = 131
NUM_GLYPHS = 3884


# --- sfnt container ---------------------------------------------------------


def read_tables(data: bytes) -> tuple[int, dict[str, bytes]]:
    """The sfnt version and the tables of a font, in directory order."""
    version, num = struct.unpack_from(">IH", data, 0)
    tables: dict[str, bytes] = {}
    for i in range(num):
        tag, _checksum, off, length = struct.unpack_from(">4sIII", data, 12 + 16 * i)
        tables[tag.decode("latin-1")] = data[off : off + length]
    return version, tables


def table_range(data: bytes, tag: str) -> tuple[int, int]:
    """Offset and length of one table, from the directory."""
    _version, num = struct.unpack_from(">IH", data, 0)
    for i in range(num):
        t, _c, off, length = struct.unpack_from(">4sIII", data, 12 + 16 * i)
        if t.decode("latin-1") == tag:
            return off, length
    raise KeyError(tag)


def directory_entry(data: bytes, tag: str) -> int:
    """Byte offset of a table's 16-byte directory record."""
    _version, num = struct.unpack_from(">IH", data, 0)
    for i in range(num):
        if data[12 + 16 * i : 16 + 16 * i].decode("latin-1") == tag:
            return 12 + 16 * i
    raise KeyError(tag)


def build_font(version: int, tables: dict[str, bytes]) -> bytes:
    num = len(tables)
    header = struct.pack(">IHHHH", version, num, 0, 0, 0)
    offset = 12 + 16 * num
    directory = b""
    body = b""
    for tag, blob in sorted(tables.items()):
        directory += struct.pack(">4sIII", tag.encode("latin-1"), 0, offset + len(body), len(blob))
        body += blob + b"\0" * (-len(blob) % 4)
    return header + directory + body


def replace_tables(data: bytes, **changes: bytes | None) -> bytes:
    """Rebuild ``data`` with tables replaced, added, or (``None``) removed.

    Tags with a trailing space or slash are spelled with an underscore:
    ``OS_2`` is ``OS/2`` and ``CFF_`` is ``CFF ``.
    """
    version, tables = read_tables(data)
    for key, blob in changes.items():
        tag = {"OS_2": "OS/2", "CFF_": "CFF "}.get(key, key)
        if blob is None:
            tables.pop(tag, None)
        else:
            tables[tag] = blob
    return build_font(version, tables)


def patch(data: bytes, offset: int, new: bytes) -> bytes:
    return data[:offset] + new + data[offset + len(new) :]


def patch_table(data: bytes, tag: str, offset: int, new: bytes) -> bytes:
    """Overwrite bytes inside a table (offset relative to the table start)."""
    start, length = table_range(data, tag)
    assert offset + len(new) <= length
    return patch(data, start + offset, new)


# --- glyf / loca --------------------------------------------------------------


def glyphs_of(data: bytes) -> list[bytes]:
    """The glyph records of a TrueType font, by glyph id."""
    _v, tables = read_tables(data)
    n = struct.unpack_from(">H", tables["maxp"], 4)[0]
    long_loca = struct.unpack_from(">h", tables["head"], 50)[0] == 1
    loca = tables["loca"]
    if long_loca:
        offs = struct.unpack_from(f">{n + 1}I", loca, 0)
    else:
        offs = tuple(2 * v for v in struct.unpack_from(f">{n + 1}H", loca, 0))
    glyf = tables["glyf"]
    return [glyf[offs[i] : offs[i + 1]] for i in range(n)]


def with_glyphs(data: bytes, overrides: dict[int, bytes]) -> bytes:
    """Rebuild glyf/loca (long format) with some glyph records replaced."""
    glyphs = glyphs_of(data)
    for gid, blob in overrides.items():
        glyphs[gid] = blob
    glyf = b""
    offs = []
    for g in glyphs:
        offs.append(len(glyf))
        glyf += g + b"\0" * (-len(g) % 4)
    offs.append(len(glyf))
    loca = struct.pack(f">{len(offs)}I", *offs)
    _v, tables = read_tables(data)
    head = patch(tables["head"], 50, struct.pack(">h", 1))
    return replace_tables(data, glyf=glyf, loca=loca, head=head)


def simple_glyph(contours: list[list[tuple[int, int, bool]]]) -> bytes:
    """A simple glyph record with 16-bit coordinates and no instructions."""
    pts = [p for c in contours for p in c]
    xs = [p[0] for p in pts] or [0]
    ys = [p[1] for p in pts] or [0]
    out = struct.pack(">hhhhh", len(contours), min(xs), min(ys), max(xs), max(ys))
    end = -1
    for c in contours:
        end += len(c)
        out += struct.pack(">H", end)
    out += struct.pack(">H", 0)  # no instructions
    out += bytes(1 if on else 0 for _x, _y, on in pts)
    x = y = 0
    for px, _py, _on in pts:
        out += struct.pack(">h", px - x)
        x = px
    for _px, py, _on in pts:
        out += struct.pack(">h", py - y)
        y = py
    return out


ARG_WORDS = 0x0001
ARGS_XY = 0x0002
HAVE_SCALE = 0x0008
MORE = 0x0020
HAVE_XY_SCALE = 0x0040
HAVE_2X2 = 0x0080


def composite_glyph(
    components: list[tuple[int, int, int, bytes]], *, xy: bool | list[bool] = True
) -> bytes:
    """A composite glyph: ``(glyph_id, arg1, arg2, transform_bytes_with_flags)``.

    The transform part is ``b""`` (none) or produced by :func:`scale`,
    :func:`xy_scale` or :func:`two_by_two`, which prefix their flag word.
    """
    out = struct.pack(">hhhhh", -1, 0, 0, 0, 0)
    xys = xy if isinstance(xy, list) else [xy] * len(components)
    for i, (gid, a1, a2, transform) in enumerate(components):
        flags = ARG_WORDS | (ARGS_XY if xys[i] else 0)
        extra = b""
        if transform:
            tflags = struct.unpack_from(">H", transform, 0)[0]
            flags |= tflags
            extra = transform[2:]
        if i < len(components) - 1:
            flags |= MORE
        fmt = ">hh" if xys[i] else ">HH"
        out += struct.pack(">HH", flags, gid) + struct.pack(fmt, a1, a2) + extra
    return out


def f2dot14(v: float) -> bytes:
    return struct.pack(">h", round(v * 16384))


def scale(s: float) -> bytes:
    return struct.pack(">H", HAVE_SCALE) + f2dot14(s)


def xy_scale(sx: float, sy: float) -> bytes:
    return struct.pack(">H", HAVE_XY_SCALE) + f2dot14(sx) + f2dot14(sy)


def two_by_two(a: float, b: float, c: float, d: float) -> bytes:
    return struct.pack(">H", HAVE_2X2) + f2dot14(a) + f2dot14(b) + f2dot14(c) + f2dot14(d)


# --- OpenType layout (GPOS / GSUB) ---------------------------------------------


def coverage(glyphs: list[int]) -> bytes:
    glyphs = sorted(glyphs)
    return struct.pack(f">HH{len(glyphs)}H", 1, len(glyphs), *glyphs)


def coverage_ranges(ranges: list[tuple[int, int]]) -> bytes:
    out = struct.pack(">HH", 2, len(ranges))
    index = 0
    for start, end in ranges:
        out += struct.pack(">HHH", start, end, index)
        index += end - start + 1
    return out


def classdef_ranges(ranges: list[tuple[int, int, int]]) -> bytes:
    """ClassDef format 2: ``(start, end, class)``."""
    out = struct.pack(">HH", 2, len(ranges))
    for r in sorted(ranges):
        out += struct.pack(">HHH", *r)
    return out


def classdef_array(start: int, classes: list[int]) -> bytes:
    return struct.pack(f">HHH{len(classes)}H", 1, start, len(classes), *classes)


def value_record(fmt: int, values: dict[str, int]) -> bytes:
    out = b""
    for bit, name in ((1, "x_place"), (2, "y_place"), (4, "x_adv"), (8, "y_adv")):
        if fmt & bit:
            out += struct.pack(">h", values.get(name, 0))
    for bit in (0x10, 0x20, 0x40, 0x80):  # device tables: null offsets
        if fmt & bit:
            out += b"\0\0"
    return out


def pair_pos_1(
    pairs: dict[int, list[tuple[int, dict[str, int], dict[str, int]]]], vf1: int, vf2: int
) -> bytes:
    """PairPos format 1: ``{first: [(second, value1, value2), ...]}``."""
    firsts = sorted(pairs)
    head = 10 + 2 * len(firsts)
    sets = b""
    set_offsets = []
    for g in firsts:
        set_offsets.append(head + len(sets))
        records = sorted(pairs[g], key=lambda r: r[0])
        sets += struct.pack(">H", len(records))
        for second, v1, v2 in records:
            sets += struct.pack(">H", second) + value_record(vf1, v1) + value_record(vf2, v2)
    cov_off = head + len(sets)
    out = struct.pack(">HHHHH", 1, cov_off, vf1, vf2, len(firsts))
    out += struct.pack(f">{len(firsts)}H", *set_offsets)
    return out + sets + coverage(firsts)


def pair_pos_2(
    firsts: list[int],
    class1: bytes,
    class2: bytes,
    matrix: list[list[tuple[dict[str, int], dict[str, int]]]],
    vf1: int,
    vf2: int,
) -> bytes:
    """PairPos format 2 with a full class1 x class2 matrix of value pairs."""
    n1 = len(matrix)
    n2 = len(matrix[0])
    records = b""
    for row in matrix:
        for v1, v2 in row:
            records += value_record(vf1, v1) + value_record(vf2, v2)
    head = 16
    cov_off = head + len(records)
    cov = coverage(firsts)
    c1_off = cov_off + len(cov)
    c2_off = c1_off + len(class1)
    out = struct.pack(">HHHHHHHH", 2, cov_off, vf1, vf2, c1_off, c2_off, n1, n2)
    return out + records + cov + class1 + class2


def ligature_subst(ligatures: dict[int, list[tuple[int, list[int]]]]) -> bytes:
    """LigatureSubst format 1: ``{first: [(ligature_glyph, [rest...]), ...]}``."""
    firsts = sorted(ligatures)
    head = 6 + 2 * len(firsts)
    sets = b""
    set_offsets = []
    for g in firsts:
        set_offsets.append(head + len(sets))
        ligs = ligatures[g]
        lig_head = 2 + 2 * len(ligs)
        body = b""
        offs = []
        for lig, rest in ligs:
            offs.append(lig_head + len(body))
            body += struct.pack(f">HH{len(rest)}H", lig, len(rest) + 1, *rest)
        sets += struct.pack(f">H{len(ligs)}H", len(ligs), *offs) + body
    cov_off = head + len(sets)
    out = struct.pack(f">HHH{len(firsts)}H", 1, cov_off, len(firsts), *set_offsets)
    return out + sets + coverage(firsts)


def extension(lookup_type: int, subtable: bytes) -> bytes:
    """An extension subtable (GSUB type 7 / GPOS type 9) wrapping ``subtable``."""
    return struct.pack(">HHI", 1, lookup_type, 8) + subtable


def layout_table(
    feature: str,
    lookups: list[tuple[int, int, list[bytes]]],
    *,
    scripts: tuple[str, ...] = ("DFLT", "latn"),
    feature_lookups: list[int] | None = None,
    extra_features: tuple[tuple[str, list[int]], ...] = (),
) -> bytes:
    """A GPOS/GSUB table: every script's default LangSys enables every feature.

    ``lookups`` are ``(lookup_type, lookup_flag, [subtable, ...])``. The
    feature ``feature`` uses ``feature_lookups`` (default: all lookups).
    """
    features = [
        (feature, list(range(len(lookups))) if feature_lookups is None else feature_lookups)
    ]
    features += list(extra_features)
    nf = len(features)
    # ScriptList
    script_table = struct.pack(">HH", 4, 0) + struct.pack(f">HHH{nf}H", 0, 0xFFFF, nf, *range(nf))
    script_list = struct.pack(">H", len(scripts))
    base = 2 + 6 * len(scripts)
    for i, tag in enumerate(scripts):
        script_list += struct.pack(">4sH", tag.encode(), base + i * len(script_table))
    script_list += script_table * len(scripts)
    # FeatureList
    feature_list = struct.pack(">H", nf)
    body = b""
    for tag, idx in features:
        feature_list += struct.pack(">4sH", tag.encode(), 2 + 6 * nf + len(body))
        body += struct.pack(f">HH{len(idx)}H", 0, len(idx), *idx)
    feature_list += body
    # LookupList
    lookup_list = struct.pack(">H", len(lookups))
    body = b""
    lbase = 2 + 2 * len(lookups)
    for ltype, flag, subtables in lookups:
        lookup_list += struct.pack(">H", lbase + len(body))
        head = 6 + 2 * len(subtables)
        offs = []
        sub_body = b""
        for st in subtables:
            offs.append(head + len(sub_body))
            sub_body += st
        body += struct.pack(f">HHH{len(offs)}H", ltype, flag, len(offs), *offs) + sub_body
    lookup_list += body
    sl = 10
    fl = sl + len(script_list)
    ll = fl + len(feature_list)
    return struct.pack(">IHHH", 0x00010000, sl, fl, ll) + script_list + feature_list + lookup_list


def kern_table(pairs: dict[tuple[int, int], int], coverage_word: int = 0x0001) -> bytes:
    """A Microsoft 'kern' table, version 0, with one format 0 subtable."""
    items = sorted(pairs.items())
    body = struct.pack(">HHHH", len(items), 0, 0, 0)
    for (left, right), value in items:
        body += struct.pack(">HHh", left, right, value)
    sub = struct.pack(">HHH", 0, 6 + len(body), coverage_word) + body
    return struct.pack(">HH", 0, 1) + sub


# --- CFF -----------------------------------------------------------------------

OPS = {
    "hstem": 1,
    "vstem": 3,
    "vmoveto": 4,
    "rlineto": 5,
    "hlineto": 6,
    "vlineto": 7,
    "rrcurveto": 8,
    "callsubr": 10,
    "return": 11,
    "endchar": 14,
    "hstemhm": 18,
    "hintmask": 19,
    "cntrmask": 20,
    "rmoveto": 21,
    "hmoveto": 22,
    "vstemhm": 23,
    "rcurveline": 24,
    "rlinecurve": 25,
    "vvcurveto": 26,
    "hhcurveto": 27,
    "callgsubr": 29,
    "vhcurveto": 30,
    "hvcurveto": 31,
}
ESC_OPS = {"hflex": 34, "flex": 35, "hflex1": 36, "flex1": 37}


def cs(*items: int | str | bytes) -> bytes:
    """Encode a Type 2 charstring from numbers, operator names and raw bytes."""
    out = b""
    for item in items:
        if isinstance(item, bytes):
            out += item
        elif isinstance(item, str):
            out += bytes([12, ESC_OPS[item]]) if item in ESC_OPS else bytes([OPS[item]])
        elif -107 <= item <= 107:
            out += bytes([item + 139])
        else:
            out += b"\x1c" + struct.pack(">h", item)
    return out


def subr_bias(count: int) -> int:
    return 107 if count < 1240 else 1131 if count < 33900 else 32768


def cff_index(items: list[bytes]) -> bytes:
    if not items:
        return b"\0\0"
    offs = [1]
    for it in items:
        offs.append(offs[-1] + len(it))
    return struct.pack(f">HB{len(offs)}I", len(items), 4, *offs) + b"".join(items)


def _dict_int(v: int) -> bytes:
    return b"\x1d" + struct.pack(">i", v)


def build_cff(
    charstrings: list[bytes], gsubrs: Sequence[bytes] = (), lsubrs: Sequence[bytes] = ()
) -> bytes:
    """A minimal non-CID CFF table (all DICT offsets use 5-byte ints)."""
    header = bytes([1, 0, 4, 4])
    name_index = cff_index([b"Test"])
    top_len = 5 + 1 + 5 + 5 + 1
    top_index_len = 2 + 1 + 8 + top_len
    string_index = cff_index([])
    gsubr_index = cff_index(list(gsubrs))
    cs_off = len(header) + len(name_index) + top_index_len + len(string_index) + len(gsubr_index)
    cs_index = cff_index(charstrings)
    priv_off = cs_off + len(cs_index)
    private = (_dict_int(6) + bytes([19])) if lsubrs else b""
    top = (
        _dict_int(cs_off)
        + bytes([17])
        + _dict_int(len(private))
        + _dict_int(priv_off)
        + bytes([18])
    )
    assert len(top) == top_len
    top_index = cff_index([top])
    out = header + name_index + top_index + string_index + gsubr_index + cs_index + private
    if lsubrs:
        out += cff_index(list(lsubrs))
    return out


def as_otf(
    charstrings: dict[int, bytes], gsubrs: Sequence[bytes] = (), lsubrs: Sequence[bytes] = ()
) -> bytes:
    """The bundled font turned into an OpenType/CFF font with these charstrings.

    Glyphs not listed get an empty charstring (``endchar``).
    """
    css = [charstrings.get(i, cs("endchar")) for i in range(NUM_GLYPHS)]
    _version, tables = read_tables(BUNDLED)
    tables.pop("glyf")
    tables.pop("loca")
    tables["CFF "] = build_cff(css, gsubrs, lsubrs)
    maxp = struct.pack(">IH", 0x00005000, NUM_GLYPHS)
    tables["maxp"] = maxp
    return build_font(0x4F54544F, tables)


def build_cid_cff(
    charstrings: list[bytes],
    *,
    num_fds: int,
    lsubrs: Sequence[bytes] = (),
    private: bytes | None = None,
) -> bytes:
    """A minimal CID-keyed CFF table.

    Every Font DICT in the FDArray points at the same Private DICT (with
    ``lsubrs`` as its local subroutines, or the raw ``private`` bytes), and
    FDSelect (format 3, one range) maps every glyph to Font DICT 0.
    """
    header = bytes([1, 0, 4, 4])
    name_index = cff_index([b"Test"])
    string_index = cff_index([b"Adobe", b"Identity"])
    gsubr_index = cff_index([])
    # Top DICT: ROS, CharStrings, FDArray, FDSelect (all 5-byte operands).
    top_len = (5 * 3 + 2) + (5 + 1) + (5 + 2) + (5 + 2)
    top_index_len = 2 + 1 + 8 + top_len
    cs_off = len(header) + len(name_index) + top_index_len + len(string_index) + len(gsubr_index)
    cs_index = cff_index(charstrings)
    fdselect_off = cs_off + len(cs_index)
    fdselect = struct.pack(">BHHBH", 3, 1, 0, 0, len(charstrings))
    fdarray_off = fdselect_off + len(fdselect)
    fd_len = 5 + 5 + 1
    fdarray_len = 2 + 1 + 4 * (num_fds + 1) + fd_len * num_fds
    priv_off = fdarray_off + fdarray_len
    if private is None:
        private = (_dict_int(6) + bytes([19])) if lsubrs else b""
    fd = _dict_int(len(private)) + _dict_int(priv_off) + bytes([18])
    fdarray = cff_index([fd] * num_fds)
    assert len(fdarray) == fdarray_len
    top = (
        _dict_int(391)
        + _dict_int(392)
        + _dict_int(0)
        + bytes([12, 30])
        + _dict_int(cs_off)
        + bytes([17])
        + _dict_int(fdarray_off)
        + bytes([12, 36])
        + _dict_int(fdselect_off)
        + bytes([12, 37])
    )
    assert len(top) == top_len
    out = header + name_index + cff_index([top]) + string_index + gsubr_index + cs_index
    out += fdselect + fdarray + private
    if lsubrs:
        out += cff_index(list(lsubrs))
    return out


def otf_with_cff(cff: bytes) -> bytes:
    """The bundled font turned into an OpenType/CFF font with this CFF table."""
    _version, tables = read_tables(BUNDLED)
    tables.pop("glyf")
    tables.pop("loca")
    tables["CFF "] = cff
    tables["maxp"] = struct.pack(">IH", 0x00005000, NUM_GLYPHS)
    return build_font(0x4F54544F, tables)
