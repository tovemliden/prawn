import array
import re
import struct

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.lower.displaylist import (
    HEADER,
    MAGIC,
    MAX_LAYER_DEPTH,
    Builder,
    Circles,
    DisplayList,
    DisplayListError,
    FillBatch,
    FillPolygons,
    Glyphs,
    LayerBegin,
    LayerEnd,
    Lines,
    PaintColumn,
    Polylines,
    Rects,
)

RED = bytes((255, 0, 0, 255))
HALF_BLUE = bytes((0, 0, 255, 128))


def f(*v: float) -> array.array:
    return array.array("f", v)


def sample() -> DisplayList:
    b = Builder(320.0, 200.5, pw.Color(1, 2, 3, 4))
    b.layer_begin(0.5)
    fb = FillBatch()
    fb.add(RED, 0, [[0, 0, 10, 0, 10, 10], [1, 1, 2, 1]])  # the 2-vertex contour is dropped
    fb.add(HALF_BLUE, 1, [[0, 0, 5, 0, 5, 5, 0, 5], [1, 1, 2, 1, 2, 2]])
    fb.add(RED, 0, [])  # dropped: no contours
    b.fill_polygons(fb)
    b.layer_end()
    b.circles(
        f(1, 2),
        f(3, 4),
        f(5, 6),
        PaintColumn.shared(RED),
        PaintColumn.per_item(RED + HALF_BLUE),
        1.5,
    )
    b.lines(f(0), f(0), f(10), f(10), PaintColumn.shared(RED), 2.0, "round", 1.0, 0.0)
    b.rects(
        f(1, 2), f(1, 2), f(3, 4), f(5, 6), PaintColumn.none(), PaintColumn.shared(RED), 1.0, 2.0
    )
    b.polylines(
        array.array("I", [2, 3]),
        f(0, 0, 1, 1, 5, 5, 6, 5, 7, 7),
        PaintColumn.shared(HALF_BLUE),
        3.0,
        "square",
        "bevel",
        4.0,
        0.0,
        1.0,
    )
    return b.finish()


def test_decode_sample() -> None:
    dl = sample()
    ops = dl.decode()
    assert [op.name for op in ops] == [
        "LayerBegin",
        "FillPolygons",
        "LayerEnd",
        "Circles",
        "Lines",
        "Rects",
        "Polylines",
    ]
    lb, fp, le, ci, li, re, pl = ops
    assert isinstance(lb, LayerBegin)
    assert lb.opacity == 0.5
    assert isinstance(le, LayerEnd)
    assert isinstance(fp, FillPolygons)
    items = list(fp.items())
    assert len(items) == 2
    assert items[0][0] == RED
    assert items[0][1] == "nonzero"
    assert [list(c) for c in items[0][2]] == [[0, 0, 10, 0, 10, 10]]
    assert items[1][1] == "evenodd"
    assert [len(c) // 2 for c in items[1][2]] == [4, 3]
    assert isinstance(ci, Circles)
    assert list(ci.r) == [5, 6]
    assert ci.fill.color(1) == RED
    assert ci.stroke.color(1) == HALF_BLUE
    assert ci.stroke_width == 1.5
    assert isinstance(li, Lines)
    assert (li.cap, li.width, li.ux, li.uy) == ("round", 2.0, 1.0, 0.0)
    assert isinstance(re, Rects)
    assert re.fill.color(0) is None
    assert (re.stroke_wx, re.stroke_wy) == (1.0, 2.0)
    assert isinstance(pl, Polylines)
    assert list(pl.counts) == [2, 3]
    assert (pl.cap, pl.join, pl.miter_limit) == ("square", "bevel", 4.0)
    assert len(pl.xy) == 10


def test_round_trip() -> None:
    dl = sample()
    data = dl.to_bytes()
    assert data[:8] == MAGIC
    back = DisplayList.from_bytes(data)
    assert back == dl
    assert back.to_bytes() == data
    assert (back.width, back.height) == (320.0, 200.5)
    assert back.background == pw.Color(1, 2, 3, 4)
    assert [op.name for op in back] == [op.name for op in dl]
    empty = Builder(1.0, 1.0, None).finish()
    assert DisplayList.from_bytes(empty.to_bytes()) == empty
    assert DisplayList.from_bytes(memoryview(empty.to_bytes())).background is None


def test_header_layout() -> None:
    data = sample().to_bytes()
    fields = HEADER.unpack_from(data)
    _magic, version, flags, size, w, h, bg, n_ops, ops_words, nf, nu, nb = fields
    assert (version, flags, size, w, h, bg, n_ops) == (
        1,
        1,
        64,
        320.0,
        200.5,
        b"\x01\x02\x03\x04",
        7,
    )
    assert len(data) == 64 + 4 * (ops_words + nf + nu) + nb


def _patch(data: bytes, offset: int, fmt: str, value: object) -> bytes:
    b = bytearray(data)
    struct.pack_into(fmt, b, offset, value)
    return bytes(b)


def _ops_offset(dl: DisplayList, index: int) -> int:
    """Byte offset of op ``index`` in the serialized form."""
    pos = 0
    for _ in range(index):
        pos += dl.ops[pos + 1]
    return 64 + 4 * pos


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d[:63],
        lambda d: d[:-1],
        lambda d: d + b"\0",
        lambda d: b"XRAWNDL\0" + d[8:],
        lambda d: _patch(d, 8, "<H", 2),  # version
        lambda d: _patch(d, 10, "<H", 3),  # unknown flag
        lambda d: _patch(d, 12, "<I", 60),  # header size
        lambda d: _patch(d, 16, "<d", -1.0),  # width
        lambda d: _patch(d, 24, "<d", float("nan")),  # height
        lambda d: _patch(d, 36, "<I", 6),  # op count
        lambda d: _patch(d, 40, "<I", 1),  # ops words: section sizes no longer add up
        lambda d: _patch(d, 56, "<B", 1),  # reserved
    ],
    ids=[f"case{i}" for i in range(12)],
)
def test_header_validation(mutate) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(DisplayListError):
        DisplayList.from_bytes(mutate(sample().to_bytes()))


def test_background_bytes_must_be_zero_without_flag() -> None:
    data = Builder(1.0, 1.0, None).finish().to_bytes()
    with pytest.raises(DisplayListError, match="background"):
        DisplayList.from_bytes(_patch(data, 32, "<B", 7))


def _op_word(index: int, word: int, value: int) -> DisplayListError:
    dl = sample()
    data = _patch(dl.to_bytes(), _ops_offset(dl, index) + 4 * word, "<I", value)
    with pytest.raises(DisplayListError) as info:
        DisplayList.from_bytes(data)
    return info.value


def test_op_record_validation() -> None:
    assert "unknown opcode" in str(_op_word(0, 0, 99))
    assert "needs 3 words" in str(_op_word(0, 1, 4))
    assert "opacity" in str(_op_word(0, 2, struct.unpack("<I", struct.pack("<f", 2.0))[0]))
    # FillPolygons: n_items, colors, rules, item_contours, n_contours, counts, n_vertices, xy
    assert "exceeds the pool" in str(_op_word(1, 2, 1000))
    assert "exceeds the pool" in str(_op_word(1, 3, 2**32 - 1))
    assert "fill rule" in str(_rule(5))
    assert "do not sum" in str(_op_word(1, 6, 4))
    assert "do not sum" in str(_op_word(1, 8, 99))
    assert "exceeds the pool" in str(_op_word(1, 9, 2**32 - 2))
    # Circles: n, cx, cy, r, fill mode, fill off, stroke mode, stroke off, width
    assert "exceeds the pool" in str(_op_word(3, 2, 10**6))
    assert "paint mode" in str(_op_word(3, 6, 3))
    assert "exceeds the pool" in str(_op_word(3, 9, 2**31))
    neg = struct.unpack("<I", struct.pack("<f", -1.0))[0]
    assert "stroke width" in str(_op_word(3, 10, neg))
    inf = struct.unpack("<I", struct.pack("<f", float("inf")))[0]
    assert "stroke width" in str(_op_word(3, 10, inf))
    # Rects with no fill paint must have a zero offset
    assert "offset must be 0" in str(_op_word(5, 8, 4))
    # Lines cap, Polylines join and miter limit
    assert "bad cap" in str(_op_word(4, 10, 3))
    assert "bad join" in str(_op_word(6, 10, 3))
    assert "miter limit" in str(_op_word(6, 11, struct.unpack("<I", struct.pack("<f", 0.5))[0]))
    assert "polyline counts" in str(_op_word(6, 4, 4))


def _rule(value: int) -> DisplayListError:
    dl = sample()
    rules_off = dl.ops[3 + 4]  # op 1 starts at word 3: [code, nwords, n_items, colors, rules, ...]
    data = bytearray(dl.to_bytes())
    u8_start = len(data) - len(dl.u8)
    data[u8_start + rules_off] = value
    with pytest.raises(DisplayListError) as info:
        DisplayList.from_bytes(bytes(data))
    return info.value


def test_unbalanced_layers() -> None:
    b = Builder(1.0, 1.0, None)
    b.layer_begin(1.0)
    with pytest.raises(DisplayListError, match="unclosed"):
        b.finish()
    with pytest.raises(DisplayListError):
        Builder(1.0, 1.0, None).layer_end()
    # hand-made streams
    for words, message in (
        ([2, 2], "LayerEnd without"),
        ([1, 2, 0], "needs 3 words"),
        ([1, 3, 0], "unclosed"),
        ([1, 3], "truncated op record"),
        ([1], "truncated op header"),
    ):
        dl = DisplayList(
            1.0, 1.0, None, 1, array.array("I", words), f(), array.array("I"), bytearray()
        )
        with pytest.raises(DisplayListError, match=message):
            dl.validate()
    deep = array.array("I", [1, 3, 0] * (MAX_LAYER_DEPTH + 1) + [2, 2] * (MAX_LAYER_DEPTH + 1))
    dl = DisplayList(
        1.0, 1.0, None, 2 * (MAX_LAYER_DEPTH + 1), deep, f(), array.array("I"), bytearray()
    )
    with pytest.raises(DisplayListError, match="deeper"):
        dl.validate()


def test_non_finite_geometry_is_rejected() -> None:
    b = Builder(10.0, 10.0, None)
    b.circles(f(1e39), f(0), f(1), PaintColumn.shared(RED), PaintColumn.none(), 0.0)
    with pytest.raises(DisplayListError, match="float32"):
        b.finish()
    with pytest.raises(DisplayListError, match="float32 range"):
        Builder(10.0, 10.0, None).layer_begin(1e40)
    dl = sample()
    dl.f32[0] = float("nan")
    with pytest.raises(DisplayListError, match="non-finite"):
        dl.validate()


def test_negative_sizes_are_rejected() -> None:
    for build in (
        lambda b: b.circles(f(1), f(1), f(-1), PaintColumn.shared(RED), PaintColumn.none(), 0.0),
        lambda b: b.rects(
            f(1), f(1), f(-1), f(1), PaintColumn.shared(RED), PaintColumn.none(), 0.0, 0.0
        ),
        lambda b: b.rects(
            f(1), f(1), f(1), f(-1), PaintColumn.shared(RED), PaintColumn.none(), 0.0, 0.0
        ),
    ):
        b = Builder(1.0, 1.0, None)
        build(b)
        with pytest.raises(DisplayListError, match="negative"):
            b.finish().validate()


def test_paint_column_sizes_are_checked() -> None:
    with pytest.raises(DisplayListError, match="paint column"):
        Builder(1.0, 1.0, None).circles(
            f(1, 2), f(1, 2), f(1, 2), PaintColumn.per_item(RED), PaintColumn.none(), 0
        )


@settings(deadline=None, max_examples=300)
@given(st.data())
def test_mutated_bytes_never_crash(data: st.DataObject) -> None:
    """Any corruption is either still a valid display list or a DisplayListError."""
    raw = bytearray(sample().to_bytes())
    for _ in range(data.draw(st.integers(1, 4))):
        i = data.draw(st.integers(0, len(raw) - 1))
        raw[i] = data.draw(st.integers(0, 255))
    if data.draw(st.booleans()):
        raw = raw[: data.draw(st.integers(0, len(raw)))]
    try:
        dl = DisplayList.from_bytes(bytes(raw))
    except DisplayListError:
        return
    for op in dl.decode():  # everything a backend would touch is in range
        if isinstance(op, FillPolygons):
            for _rgba, _rule, contours in op.items():
                for c in contours:
                    assert len(c) % 2 == 0


@settings(max_examples=200)
@given(
    contours=st.lists(
        st.lists(
            st.floats(allow_nan=False, allow_infinity=False, width=64), min_size=6, max_size=40
        ).map(lambda v: v[: len(v) // 2 * 2]),
        max_size=5,
    ),
    rule=st.sampled_from([0, 1]),
)
def test_fill_batch_add_flat_is_add(contours: list[list[float]], rule: int) -> None:
    """``add_flat`` (vertex counts and one flat xy) stores what ``add`` stores,
    float32 rounding and overflow to infinity included."""
    a, b = FillBatch(), FillBatch()
    a.add(b"\1\2\3\4", rule, contours)
    flat = [v for c in contours for v in c]
    b.add_flat(b"\1\2\3\4", rule, [len(c) // 2 for c in contours], flat)
    for name in ("colors", "rules", "item_contours", "contour_counts"):
        assert getattr(a, name) == getattr(b, name)
    assert a.xy.tobytes() == b.xy.tobytes()


# --- Glyphs (DISPLAYLIST.md 3, 4 and 5) ---

SQUARE = [0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0]  # a 2 x 2 square in a 3 x 3 mask


def i32(*v: int) -> array.array:
    return array.array("i", v)


def glyph_sample(colors: PaintColumn | None = None) -> DisplayList:
    """Two outlines (a square and a triangle in two contours), three labels."""
    b = Builder(32.0, 24.0, None)
    b.circles(f(1), f(1), f(1), PaintColumn.shared(RED), PaintColumn.none(), 0.0)
    table = b.glyph_table(
        array.array("I", [3, 5]),
        array.array("I", [3, 4]),
        array.array("I", [1, 2]),
        array.array("I", [4, 3, 3]),
        f(*SQUARE, 0, 0, 4, 0, 2, 3, 1, 1, 2, 1, 1.5, 2),
    )
    b.glyphs(
        table,
        colors or PaintColumn.per_item(RED + HALF_BLUE + RED),
        1,
        array.array("I", [2, 0, 1]),
        array.array("I", [0, 1, 1]),
        i32(16 * 3 + 5, 16 * 9, -40),
        i32(16 * 2, 16 * 4 + 15, 2**31 - 1),
    )
    return b.finish()


def test_glyphs_decode() -> None:
    dl = glyph_sample()
    _circles, op = dl.decode()
    assert isinstance(op, Glyphs)
    assert op.name == "Glyphs"
    assert len(op) == 3
    assert op.rule == "evenodd"
    assert op.colors.color(1) == HALF_BLUE
    assert list(op.label_glyphs) == [2, 0, 1]
    assert list(op.outline) == [0, 1, 1]
    assert list(op.x16) == [16 * 3 + 5, 16 * 9, -40]
    assert list(op.y16) == [16 * 2, 16 * 4 + 15, 2**31 - 1]
    assert (list(op.widths), list(op.heights), list(op.contours)) == ([3, 5], [3, 4], [1, 2])
    assert list(op.contour_counts) == [4, 3, 3]
    assert len(op.xy) == 20
    assert op.outline_starts() == [(0, 0), (1, 4)]
    assert op.table == (dl.ops[11 + 10], 2, dl.ops[11 + 12], 3, dl.ops[11 + 14], 10)


def test_glyphs_round_trip_and_shared_tables() -> None:
    b = Builder(8.0, 8.0, None)
    table = b.glyph_table(
        array.array("I", [3]), array.array("I", [3]), array.array("I", [1]),
        array.array("I", [4]), f(*SQUARE),
    )  # fmt: skip
    for _ in range(2):  # two ops share one outline table
        b.glyphs(
            table, PaintColumn.shared(RED), 0, array.array("I", [1]),
            array.array("I", [0]), i32(0), i32(0),
        )  # fmt: skip
    dl = b.finish()
    back = DisplayList.from_bytes(dl.to_bytes())
    assert back == dl
    first, second = back.decode()
    assert isinstance(first, Glyphs)
    assert isinstance(second, Glyphs)
    assert first.table == second.table


def test_glyph_builder_checks_columns() -> None:
    b = Builder(8.0, 8.0, None)
    table = b.glyph_table(
        array.array("I", [3]), array.array("I", [3]), array.array("I", [1]),
        array.array("I", [4]), f(*SQUARE),
    )  # fmt: skip
    with pytest.raises(DisplayListError, match="columns"):
        b.glyphs(
            table, PaintColumn.shared(RED), 0, array.array("I", [1]),
            array.array("I", [0]), i32(0, 1), i32(0),
        )  # fmt: skip
    with pytest.raises(DisplayListError, match="paint"):
        b.glyphs(
            table, PaintColumn.none(), 0, array.array("I", [1]),
            array.array("I", [0]), i32(0), i32(0),
        )  # fmt: skip
    with pytest.raises(DisplayListError, match="columns"):
        Builder(8.0, 8.0, None).glyph_table(
            array.array("I", [3]), array.array("I", []), array.array("I", [1]),
            array.array("I", [4]), f(*SQUARE),
        )  # fmt: skip


def _glyph_word(word: int, value: int) -> str:
    """Patch field ``word`` (0 = opcode) of the Glyphs op of ``glyph_sample``."""
    dl = glyph_sample()
    data = _patch(dl.to_bytes(), _ops_offset(dl, 1) + 4 * word, "<I", value)
    with pytest.raises(DisplayListError) as info:
        DisplayList.from_bytes(data)
    return str(info.value)


# Glyphs words: 0 opcode, 1 nwords, 2 n_labels, 3 color_mode, 4 colors, 5 rule,
# 6 label_glyphs, 7 n_glyphs, 8 glyphs, 9 n_outlines, 10 outlines,
# 11 n_contours, 12 contour_counts, 13 n_vertices, 14 xy
@pytest.mark.parametrize(
    ("word", "value", "message"),
    [
        (1, 14, "needs 15 words"),
        (2, 4, "exceeds the pool|do not sum"),
        (2, 2**32 - 1, "exceeds the pool"),
        (3, 0, "paint mode"),
        (3, 3, "paint mode"),
        (4, 2**32 - 1, "exceeds the pool"),
        (5, 2, "fill rule"),
        (5, 2**32 - 1, "fill rule"),
        (6, 2**32 - 1, "exceeds the pool"),
        (7, 4, "label glyph counts do not sum"),
        (7, 2**31, "label glyph counts do not sum"),
        (8, 2**32 - 3, "exceeds the pool"),
        (9, 1, "outline index"),
        (9, 0, "outline index"),
        (9, 2**31, "exceeds the pool"),
        (10, 2**32 - 1, "exceeds the pool"),
        (11, 4, "outline contour counts do not sum"),
        (12, 2**32 - 2, "exceeds the pool"),
        (13, 11, "contour vertex counts do not sum"),
        (14, 2**32 - 4, "exceeds the pool"),
    ],
)
def test_glyph_op_validation(word: int, value: int, message: str) -> None:
    assert re.search(message, _glyph_word(word, value))


def _glyph_pool(pool: str, index: int, value: float) -> str:
    """Set element ``index`` of the Glyphs op's ``pool`` range ("glyphs", "outlines", "xy")."""
    dl = glyph_sample()
    pos = 11  # the Glyphs op follows the 11-word Circles op
    field = {"glyphs": 8, "outlines": 10, "counts": 12, "xy": 14}[pool]
    off = dl.ops[pos + field]
    if pool == "xy":
        dl.f32[off + index] = value
    else:
        dl.u32[off + index] = int(value)
    with pytest.raises(DisplayListError) as info:
        dl.validate()
    return str(info.value)


def test_glyph_pool_values_are_validated() -> None:
    # glyph columns: outline [0, 1, 1], x16, y16 (any int32)
    assert "outline index" in _glyph_pool("glyphs", 2, 2)
    # outline columns: widths [3, 5], heights [3, 4], contours [1, 2]
    assert "mask size" in _glyph_pool("outlines", 0, 0)
    assert "mask size" in _glyph_pool("outlines", 1, 257)
    assert "mask size" in _glyph_pool("outlines", 2, 0)
    assert "mask size" in _glyph_pool("outlines", 3, 2**32 - 1)
    assert "do not sum" in _glyph_pool("outlines", 4, 2)
    assert "do not sum" in _glyph_pool("counts", 0, 5)
    # vertices: the square in a 3 x 3 mask may reach 3 - 15/16 = 2.0625
    assert "outside its mask" in _glyph_pool("xy", 0, -1e-30)
    assert "outside its mask" in _glyph_pool("xy", 2, 2.0625 + 2**-20)
    assert "outside its mask" in _glyph_pool("xy", 5, 2.07)
    assert "outside its mask" in _glyph_pool("xy", 8, 4.0625 + 2**-20)  # the triangle: w = 5
    assert "outside its mask" in _glyph_pool("xy", 19, 3.07)  # its second contour: h = 4


def test_glyph_vertices_on_the_mask_bounds_are_valid() -> None:
    dl = glyph_sample()
    off = dl.ops[11 + 14]
    dl.f32[off + 2] = 2.0625
    dl.f32[off + 1] = -0.0
    dl.f32[off + 8] = 4.0625
    dl.f32[off + 19] = 3.0625
    dl.validate()


def test_glyph_ops_with_nothing_in_them_are_valid() -> None:
    b = Builder(8.0, 8.0, None)
    empty = array.array("I")
    table = b.glyph_table(empty, empty, empty, empty, f())
    b.glyphs(table, PaintColumn.per_item(b""), 0, empty, empty, i32(), i32())
    b.glyphs(table, PaintColumn.shared(RED), 1, array.array("I", [0, 0]), empty, i32(), i32())
    (a, c) = b.finish().decode()
    assert isinstance(a, Glyphs)
    assert len(a) == 0
    assert isinstance(c, Glyphs)
    assert len(c) == 2


@settings(deadline=None, max_examples=300)
@given(st.data())
def test_mutated_glyph_lists_never_crash(data: st.DataObject) -> None:
    raw = bytearray(glyph_sample().to_bytes())
    for _ in range(data.draw(st.integers(1, 4))):
        i = data.draw(st.integers(0, len(raw) - 1))
        raw[i] = data.draw(st.integers(0, 255))
    try:
        dl = DisplayList.from_bytes(bytes(raw))
    except DisplayListError:
        return
    for op in dl.decode():
        if isinstance(op, Glyphs):
            starts = op.outline_starts()
            for k in op.outline:
                assert 0 <= k < len(starts)
