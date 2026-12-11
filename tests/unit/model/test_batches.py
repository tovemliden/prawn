import array
import math
import struct

import pytest
from hypothesis import given, settings

import strategies as ps
from prawn import (
    INHERIT,
    CircleBatch,
    Color,
    Limits,
    LineBatch,
    PolylineBatch,
    RectBatch,
    Stroke,
    Style,
    TextBatch,
    ValidationError,
)


def as_list(col: memoryview) -> list[float]:
    return [float(v) for v in col.tolist()]


def test_circle_batch_from_lists_and_scalars() -> None:
    b = CircleBatch(cx=[1, 2, 3], cy=[4.0, 5.0, 6.0], r=2)
    assert len(b) == 3
    assert as_list(b.cx) == [1.0, 2.0, 3.0]
    assert as_list(b.r) == [2.0, 2.0, 2.0]
    assert b.cx.format == "d"
    assert b.cx.readonly
    assert b.fill_colors is None
    assert b.style == Style()


def test_columns_are_copied_and_readonly() -> None:
    xs = array.array("d", [1, 2])
    b = CircleBatch(cx=xs, cy=0, r=1)
    xs[0] = 99
    assert b.cx[0] == 1.0
    with pytest.raises(TypeError):
        b.cx[0] = 5


@pytest.mark.parametrize(
    "column",
    [
        array.array("d", [1, 2, 3]),
        array.array("f", [1, 2, 3]),
        array.array("i", [1, 2, 3]),
        array.array("B", [1, 2, 3]),
        array.array("q", [1, 2, 3]),
        memoryview(array.array("d", [1, 2, 3])),
        memoryview(array.array("f", [1, 2, 3])),
        memoryview(array.array("h", [1, 2, 3])),
        memoryview(struct.pack("<3d", 1, 2, 3)).cast("d"),
        [1, 2, 3],
        (1.0, 2.0, 3.0),
        range(1, 4),
    ],
)
def test_accepted_column_types(column: object) -> None:
    b = CircleBatch(cx=column, cy=column, r=column)
    assert as_list(b.cx) == [1.0, 2.0, 3.0]


def test_column_shaped_2d_buffer_is_accepted() -> None:
    # (N, 1) and (1, N), as from numpy reshape, are columns.
    data = array.array("d", [1, 2, 3, 4])
    for shape in ((4, 1), (1, 4)):
        mv = memoryview(data).cast("B").cast("d", shape)
        assert as_list(CircleBatch(cx=mv, cy=0, r=1).cx) == [1, 2, 3, 4]


def test_matrix_buffer_is_rejected_not_flattened() -> None:
    # An (N, 2) array passed as one column is almost certainly a mistake.
    mv = memoryview(array.array("d", [1, 2, 3, 4])).cast("B").cast("d", (2, 2))
    with pytest.raises(ValidationError, match=r"1-D") as info:
        CircleBatch(cx=mv, cy=0, r=1)
    assert info.value.path == "CircleBatch.cx"


def test_all_scalars_broadcast_to_one() -> None:
    assert len(CircleBatch(cx=1, cy=2, r=3)) == 1


def test_empty_batch() -> None:
    b = CircleBatch(cx=[], cy=[], r=1)
    assert len(b) == 0


@pytest.mark.parametrize(
    ("kwargs", "path", "message"),
    [
        ({"cx": [1, 2], "cy": [1, 2, 3]}, "CircleBatch.cy", "length 3"),
        ({"cx": [1, math.nan]}, "CircleBatch.cx[1]", "finite"),
        ({"cx": array.array("d", [0, 0, math.inf])}, "CircleBatch.cx[2]", "finite"),
        ({"cx": array.array("f", [0, -math.inf])}, "CircleBatch.cx[1]", "finite"),
        ({"cx": math.nan}, "CircleBatch.cx", "finite"),
        ({"cx": True}, "CircleBatch.cx", "bool"),
        ({"cx": [1, True]}, "CircleBatch.cx", "bool"),
        ({"cx": ["a"]}, "CircleBatch.cx", "number"),
        ({"cx": "123"}, "CircleBatch.cx", "str"),
        ({"cx": memoryview(b"\x01\x00").cast("?")}, "CircleBatch.cx", "format"),
        ({"cx": object()}, "CircleBatch.cx", "sequence"),
        ({"r": [1, -1]}, "CircleBatch.r[1]", ">= 0"),
        ({"r": -2}, "CircleBatch.r", ">= 0"),
        ({"style": "red"}, "CircleBatch.style", "Style"),
    ],
)
def test_circle_batch_rejects(kwargs: dict[str, object], path: str, message: str) -> None:
    args: dict[str, object] = {"cx": [0, 0], "cy": [0, 0], "r": 1, **kwargs}
    with pytest.raises(ValidationError) as info:
        CircleBatch(**args)  # type: ignore
    assert info.value.path == path
    assert message in info.value.message


def test_length_mismatch_is_value_error() -> None:
    with pytest.raises(ValueError, match="length"):
        LineBatch(x1=[1, 2], y1=[1], x2=0, y2=0)


def test_per_item_colors() -> None:
    colors = bytes([255, 0, 0, 255, 0, 255, 0, 128])
    b = CircleBatch(cx=[0, 1], cy=0, r=1, fill_colors=colors)
    assert b.fill_colors == colors
    assert isinstance(b.fill_colors, bytes)
    b2 = CircleBatch(cx=[0, 1], cy=0, r=1, fill_colors=[Color(255, 0, 0), "#00ff0080"])
    assert b2.fill_colors == colors
    b3 = CircleBatch(
        cx=[0, 1], cy=0, r=1, fill_colors=memoryview(bytearray(colors)).cast("B", (2, 4))
    )
    assert b3.fill_colors == colors
    b4 = CircleBatch(cx=[0, 1], cy=0, r=1, fill_colors=array.array("B", colors))
    assert b4 == b


@pytest.mark.parametrize(
    ("kwargs", "path", "message"),
    [
        ({"fill_colors": bytes(7)}, "CircleBatch.fill_colors", "8 bytes"),
        ({"fill_colors": ["red"]}, "CircleBatch.fill_colors", "2 colors"),
        ({"fill_colors": ["red", "nope"]}, "CircleBatch.fill_colors[1]", "color"),
        ({"fill_colors": array.array("d", [0] * 8)}, "CircleBatch.fill_colors", "uint8"),
        (
            {"fill_colors": bytes(8), "style": Style(fill="red")},
            "CircleBatch.style.fill",
            "INHERIT",
        ),
        (
            {"stroke_colors": bytes(8), "style": Style(stroke=None)},
            "CircleBatch.style.stroke",
            "Stroke",
        ),
        (
            {"stroke_colors": bytes(8), "style": Style(stroke="red")},
            "CircleBatch.style.stroke.paint",
            "INHERIT",
        ),
    ],
)
def test_color_column_rejects(kwargs: dict[str, object], path: str, message: str) -> None:
    with pytest.raises(ValidationError) as info:
        CircleBatch(cx=[0, 1], cy=0, r=1, **kwargs)  # type: ignore
    assert info.value.path == path
    assert message in info.value.message


def test_stroke_colors_with_inherited_paint() -> None:
    b = LineBatch(
        x1=[0, 1],
        y1=0,
        x2=1,
        y2=1,
        style=Style(stroke=Stroke(INHERIT, width=0.5)),
        stroke_colors=bytes(8),
    )
    assert b.stroke_colors == bytes(8)


def test_rect_batch() -> None:
    b = RectBatch(x=[0, 1], y=0, w=2, h=[3, 4])
    assert as_list(b.h) == [3, 4]
    with pytest.raises(ValidationError) as info:
        RectBatch(x=[0, 1], y=0, w=[1, -1], h=1)
    assert info.value.path == "RectBatch.w[1]"


def test_polyline_batch() -> None:
    b = PolylineBatch(x=[0, 1, 2, 0, 5], y=[0, 1, 0, 0, 5], counts=[3, 2])
    assert len(b) == 2
    assert b.counts.tolist() == [3, 2]
    with pytest.raises(ValidationError) as info:
        PolylineBatch(x=[0, 1], y=[0, 1], counts=[3])
    assert info.value.path == "PolylineBatch.counts"
    with pytest.raises(ValidationError) as info:
        PolylineBatch(x=[0, 1], y=[0, 1], counts=[3, -1])
    assert info.value.path == "PolylineBatch.counts[1]"
    with pytest.raises(ValidationError) as info:
        PolylineBatch(x=[0, 1], y=[0, 1], counts=[1.5, 0.5])
    assert info.value.path == "PolylineBatch.counts"
    with pytest.raises(ValidationError) as info:
        PolylineBatch(x=[0, 1], y=[0], counts=[2])
    assert info.value.path == "PolylineBatch.y"


def test_text_batch() -> None:
    b = TextBatch(x=[0, 1], y=0, texts=["a", "b"], size=10)
    assert b.texts == ("a", "b")
    assert as_list(b.size) == [10, 10]
    assert b.font_family == "sans-serif"
    with pytest.raises(ValidationError) as info:
        TextBatch(x=[0, 1], y=0, texts=["a", 5])  # type: ignore
    assert info.value.path == "TextBatch.texts[1]"
    with pytest.raises(ValidationError) as info:
        TextBatch(x=[0, 1], y=0, texts=["a"])
    assert info.value.path == "TextBatch.texts"
    with pytest.raises(ValidationError) as info:
        TextBatch(x=[0, 1], y=0, texts="ab")
    assert info.value.path == "TextBatch.texts"
    with pytest.raises(ValidationError) as info:
        TextBatch(x=0, y=0, texts=["a"], size=[-1])
    assert info.value.path == "TextBatch.size[0]"


def test_batch_length_limit() -> None:
    with Limits(max_batch_length=2).use():
        CircleBatch(cx=[0, 1], cy=0, r=1)
        with pytest.raises(ValidationError, match="max_batch_length"):
            CircleBatch(cx=[0, 1, 2], cy=0, r=1)


def test_batches_equal_but_unhashable() -> None:
    a = CircleBatch(cx=[0, -0.0], cy=0, r=1)
    assert a == CircleBatch(cx=[0, 0], cy=0, r=1)
    assert a != CircleBatch(cx=[0, 1], cy=0, r=1)
    with pytest.raises(TypeError):
        hash(a)


def test_repr_is_short() -> None:
    b = CircleBatch(cx=range(10_000), cy=0, r=1)
    assert len(repr(b)) < 200
    assert "10000" in repr(b)


@settings(max_examples=50)
@given(ps.batches())
def test_generated_batches_are_consistent(b: object) -> None:
    n = len(b)  # type: ignore
    for name in ("cx", "cy", "r", "x1", "y1", "x2", "y2", "x", "y", "w", "h", "size"):
        col = getattr(b, name, None)
        if col is not None and not isinstance(b, PolylineBatch):
            assert len(col) == n
    for name in ("fill_colors", "stroke_colors"):
        colors = getattr(b, name)
        assert colors is None or len(colors) == 4 * n


def test_huge_finite_values_are_not_mistaken_for_overflow() -> None:
    # The vectorized check sums the column; an overflowing sum must not be an error.
    b = CircleBatch(cx=[1e308, 1e308, -1e308], cy=0, r=1)
    assert b.cx.tolist() == [1e308, 1e308, -1e308]


# --- review hardening ---


def _all_batches() -> list[object]:
    return [
        CircleBatch(cx=[1, 2], cy=0, r=1, fill_colors=bytes(range(8))),
        LineBatch(x1=[1, 2], y1=0, x2=1, y2=[3, 4]),
        RectBatch(x=[1], y=2, w=3, h=4),
        PolylineBatch(x=[1, 2, 3], y=[4, 5, 6], counts=[1, 2]),
        TextBatch(x=[1, 2], y=0, texts=["a", "b"], size=[1, 2]),
    ]


@pytest.mark.parametrize("b", _all_batches(), ids=lambda b: type(b).__name__)
def test_columns_do_not_expose_a_mutable_buffer(b: object) -> None:
    # memoryview.obj must not hand out the private, mutable backing store.
    for name in ("cx", "cy", "r", "x1", "y1", "x2", "y2", "x", "y", "w", "h", "size", "counts"):
        col = getattr(b, name, None)
        if col is None:
            continue
        assert isinstance(col.obj, bytes), name
        with pytest.raises(TypeError):
            memoryview(col.obj)[0] = 0


@pytest.mark.parametrize("b", _all_batches(), ids=lambda b: type(b).__name__)
def test_batches_pickle_and_deepcopy(b: object) -> None:
    import copy
    import pickle

    assert pickle.loads(pickle.dumps(b)) == b  # noqa: S301 - our own data
    assert copy.deepcopy(b) == b
    assert copy.copy(b) == b


def test_strided_buffer_with_explicit_byte_order() -> None:
    # NumPy reports formats such as '<d'; a column slice a[:, 0] is strided.
    import ctypes

    data = (ctypes.c_double * 6)(0, 1, 2, 3, 4, 5)
    mv = memoryview(data)
    assert mv.format == "<d"
    b = CircleBatch(cx=mv[::2], cy=mv[::-2], r=1)
    assert as_list(b.cx) == [0, 2, 4]
    assert as_list(b.cy) == [5, 3, 1]


def test_strided_int_buffer_with_explicit_byte_order() -> None:
    import ctypes

    data = (ctypes.c_int32 * 4)(1, 9, 2, 9)
    b = PolylineBatch(x=[0, 0, 0], y=[0, 0, 0], counts=memoryview(data)[::2])
    assert list(b.counts) == [1, 2]
    b2 = CircleBatch(cx=memoryview(data)[::2], cy=0, r=1)
    assert as_list(b2.cx) == [1, 2]


def test_half_float_buffer() -> None:
    mv = memoryview(struct.pack("=2e", 1.5, -2.0)).cast("B").cast("e")  # type: ignore
    assert as_list(CircleBatch(cx=mv, cy=0, r=1).cx) == [1.5, -2.0]


def test_counts_overflow_is_validation_error() -> None:
    big = memoryview(array.array("Q", [2**64 - 1]))
    with pytest.raises(ValidationError) as info:
        PolylineBatch(x=[], y=[], counts=big)
    assert info.value.path == "PolylineBatch.counts"


def test_strided_color_buffer() -> None:
    raw = bytes(range(16))
    mv = memoryview(raw)[::2]  # non-contiguous
    b = CircleBatch(cx=[0, 1], cy=0, r=1, fill_colors=mv)
    assert b.fill_colors == bytes([0, 2, 4, 6, 8, 10, 12, 14])


def test_empty_two_dimensional_buffers() -> None:
    import ctypes

    assert len(CircleBatch(cx=((ctypes.c_double * 1) * 0)(), cy=0, r=1)) == 0
    assert len(PolylineBatch(x=[], y=[], counts=((ctypes.c_int64 * 1) * 0)())) == 0
