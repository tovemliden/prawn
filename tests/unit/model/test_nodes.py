import copy
import dataclasses
import math
from typing import Any

import pytest
from hypothesis import given, settings

import strategies as ps
from prawn import (
    Affine,
    BBox,
    Circle,
    Color,
    Document,
    Ellipse,
    Group,
    Limits,
    Line,
    Path,
    PathShape,
    Point,
    Polygon,
    Polyline,
    Rect,
    Style,
    Text,
    TextAnchor,
    TextBaseline,
    ValidationError,
)

# --- accept tables ---


def test_rect() -> None:
    r = Rect(1, 2, 3, 4)
    assert (r.x, r.y, r.w, r.h, r.rx, r.ry) == (1.0, 2.0, 3.0, 4.0, 0.0, 0.0)
    assert r.style == Style()
    assert all(isinstance(v, float) for v in (r.x, r.y, r.w, r.h))
    assert Rect(0, 0, 0, 0, rx=1, ry=2, style=Style(fill="red")).style.fill == Color(255, 0, 0)


def test_rect_radius_defaults_to_the_other_radius() -> None:
    # As in SVG (and Canvas.rect): one radius given means a circular corner.
    assert (Rect(0, 0, 10, 10, rx=3).rx, Rect(0, 0, 10, 10, rx=3).ry) == (3.0, 3.0)
    assert (Rect(0, 0, 10, 10, ry=2).rx, Rect(0, 0, 10, 10, ry=2).ry) == (2.0, 2.0)
    assert (Rect(0, 0, 10, 10, rx=3, ry=0).rx, Rect(0, 0, 10, 10, rx=3, ry=0).ry) == (3.0, 0.0)


def test_shapes() -> None:
    assert Circle(1, 2, 3).r == 3.0
    assert Ellipse(1, 2, 3, 4).ry == 4.0
    assert Line(1, 2, 3, 4).x2 == 3.0
    assert Polyline([(0, 0), Point(1, 1)]).points == (Point(0, 0), Point(1, 1))
    assert Polygon([]).points == ()
    p = Path().move_to(0, 0).line_to(1, 1)
    assert PathShape(p).path is p


def test_text() -> None:
    t = Text(10, 20, "Δt = 3.2 ms")
    assert t.content == "Δt = 3.2 ms"
    assert t.font_family == "sans-serif"
    assert t.size == 16.0
    assert t.anchor is TextAnchor.START
    assert t.baseline is TextBaseline.ALPHABETIC
    t2 = Text(0, 0, "x", font_family="Noto Sans", size=14, anchor="middle", baseline="hanging")
    assert t2.anchor is TextAnchor.MIDDLE
    assert t2.baseline is TextBaseline.HANGING
    assert Text(0, 0, "").content == ""
    assert Text(0, 0, "a\tb\nc").content == "a\tb\nc"


def test_group_and_document() -> None:
    g = Group([Circle(0, 0, 1)], transform=Affine.translate(1, 2), style=Style(opacity=0.5))
    assert g.children == (Circle(0, 0, 1),)
    assert g.opacity == 0.5
    assert Group().transform == Affine.identity()
    d = Document(100, 50, children=[g], background="white")
    assert d.background == Color(255, 255, 255)
    assert d.children == (g,)
    assert d.view_box is None
    assert Document(1, 1, view_box=BBox(0, 0, 10, 10)).view_box == BBox(0, 0, 10, 10)
    assert Document(1, 1).background is None


def test_nodes_are_frozen_and_hashable() -> None:
    nodes: list[Any] = [
        Rect(0, 0, 1, 1),
        Circle(0, 0, 1),
        Ellipse(0, 0, 1, 1),
        Line(0, 0, 1, 1),
        Polyline([(0, 0)]),
        Polygon([(0, 0)]),
        PathShape(Path().move_to(0, 0)),
        Text(0, 0, "x"),
        Group([Circle(0, 0, 1)]),
        Document(1, 1, children=[Circle(0, 0, 1)]),
    ]
    for n in nodes:
        with pytest.raises(dataclasses.FrozenInstanceError):
            n.style = Style()
        assert hash(n) == hash(copy.replace(n))
        assert n == copy.replace(n)


def test_copy_replace_revalidates() -> None:
    with pytest.raises(ValidationError):
        copy.replace(Circle(0, 0, 1), r=-1)


# --- reject tables ---

BAD_NUMBERS = [math.nan, math.inf, -math.inf, True, "1", None]


@pytest.mark.parametrize("bad", BAD_NUMBERS)
@pytest.mark.parametrize(
    ("make", "path"),
    [
        (lambda v: Rect(v, 0, 1, 1), "Rect.x"),
        (lambda v: Rect(0, v, 1, 1), "Rect.y"),
        (lambda v: Rect(0, 0, v, 1), "Rect.w"),
        (lambda v: Rect(0, 0, 1, v), "Rect.h"),
        (lambda v: Rect(0, 0, 1, 1, rx=v if v is not None else -1), "Rect.rx"),  # None: auto
        (lambda v: Circle(v, 0, 1), "Circle.cx"),
        (lambda v: Circle(0, 0, v), "Circle.r"),
        (lambda v: Ellipse(0, 0, 1, v), "Ellipse.ry"),
        (lambda v: Line(0, 0, 0, v), "Line.y2"),
        (lambda v: Text(v, 0, "x"), "Text.x"),
        (lambda v: Text(0, 0, "x", size=v), "Text.size"),
        (lambda v: Document(v, 1), "Document.width"),
    ],
)
def test_rejects_bad_numbers(make, path: str, bad: object) -> None:
    with pytest.raises(ValidationError) as info:
        make(bad)
    assert info.value.path == path


@pytest.mark.parametrize(
    ("make", "path", "message"),
    [
        (lambda: Rect(0, 0, -1, 1), "Rect.w", "must be >= 0, got -1.0"),
        (lambda: Rect(0, 0, 1, -0.5), "Rect.h", "must be >= 0, got -0.5"),
        (lambda: Rect(0, 0, 1, 1, ry=-1), "Rect.ry", "must be >= 0"),
        (lambda: Circle(0, 0, -1), "Circle.r", "must be >= 0"),
        (lambda: Ellipse(0, 0, -1, 1), "Ellipse.rx", "must be >= 0"),
        (lambda: Polyline([(0, 0), (1, math.nan)]), "Polyline.points[1].y", "finite"),
        (lambda: Polyline([(0, 0), (1, 2, 3)]), "Polyline.points[1]", "pair"),
        (lambda: Polygon([5]), "Polygon.points[0]", "pair"),  # type: ignore
        (lambda: Polygon("abc"), "Polygon.points", "sequence"),  # type: ignore
        (lambda: PathShape("M 0 0"), "PathShape.path", "Path"),  # type: ignore
        (lambda: Circle(0, 0, 1, style="red"), "Circle.style", "Style"),  # type: ignore
        (lambda: Text(0, 0, 5), "Text.content", "str"),  # type: ignore
        (lambda: Text(0, 0, "a\x00b"), "Text.content", "control"),
        (lambda: Text(0, 0, "\ud800"), "Text.content", "surrogate"),
        (lambda: Text(0, 0, "x", font_family=""), "Text.font_family", "empty"),
        (lambda: Text(0, 0, "x", font_family="a\nb"), "Text.font_family", "control"),
        (lambda: Text(0, 0, "x", size=-1), "Text.size", "must be >= 0"),
        (lambda: Text(0, 0, "x", anchor="left"), "Text.anchor", "one of"),
        (lambda: Text(0, 0, "x", baseline="low"), "Text.baseline", "one of"),
        (lambda: Group([Circle(0, 0, 1), "x"]), "Group.children[1]", "node"),  # type: ignore
        (lambda: Group([Document(1, 1)]), "Group.children[0]", "node"),  # type: ignore
        (lambda: Group(transform="rotate(3)"), "Group.transform", "Affine"),  # type: ignore
        (lambda: Group(Circle(0, 0, 1)), "Group.children", "sequence"),  # type: ignore
        (lambda: Document(0, 1), "Document.width", "> 0"),
        (lambda: Document(1, -1), "Document.height", "> 0"),
        (lambda: Document(1, 1, background="nah"), "Document.background", "color"),
        (lambda: Document(1, 1, view_box=(0, 0, 1, 1)), "Document.view_box", "BBox"),  # type: ignore
        (lambda: Document(1, 1, view_box=BBox(0, 0, 0, 1)), "Document.view_box", "> 0"),
        (lambda: Document(1, 1, children=[1]), "Document.children[0]", "node"),  # type: ignore
    ],
)
def test_rejects(make, path: str, message: str) -> None:
    with pytest.raises(ValidationError) as info:
        make()
    assert info.value.path == path
    assert message in info.value.message


def test_text_length_limit() -> None:
    with Limits(max_text_length=3).use():
        Text(0, 0, "abc")
        with pytest.raises(ValidationError, match="max_text_length") as info:
            Text(0, 0, "abcd")
    assert info.value.path == "Text.content"


def test_depth_limit() -> None:
    with Limits(max_depth=3).use():
        g = Group([Group([Group([Circle(0, 0, 1)])])])
        with pytest.raises(ValidationError, match="max_depth"):
            Group([g])
        Document(1, 1, children=[g])


def test_deep_nesting_is_not_recursive() -> None:
    g = Group()
    with Limits(max_depth=5000).use():
        for _ in range(4000):
            g = Group([g])
        Document(1, 1, children=[g])


def test_node_limit() -> None:
    with Limits(max_document_nodes=10).use():
        Document(1, 1, children=[Circle(0, 0, 1)] * 9)  # 9 shapes + the document
        with pytest.raises(ValidationError, match="max_document_nodes"):
            Document(1, 1, children=[Group([Circle(0, 0, 1)] * 9)])


@settings(max_examples=50)
@given(ps.documents())
def test_generated_documents_rebuild_equal(d: Document) -> None:
    again = copy.replace(d, children=list(d.children))  # type: ignore
    assert again == d


# --- review hardening ---


@pytest.mark.parametrize("bad", ["a￾", "￿", "x﷐"[:1] + "￾"])
def test_text_rejects_xml_noncharacters(bad: str) -> None:
    with pytest.raises(ValidationError) as info:
        Text(0, 0, bad)
    assert info.value.path == "Text.content"
    with pytest.raises(ValidationError) as info:
        Text(0, 0, "ok", font_family="Sans" + bad)
    assert info.value.path == "Text.font_family"


def test_points_from_two_column_buffer() -> None:
    import array

    data = array.array("d", [0, 0, 10, 0, 5, 8])
    mv = memoryview(data).cast("B").cast("d", (3, 2))
    poly = Polygon(mv)
    assert poly.points == (Point(0, 0), Point(10, 0), Point(5, 8))
    assert Polyline(mv).points == poly.points


@pytest.mark.parametrize("shape", [(2, 3), (6,), (1, 2, 3)])
def test_points_buffer_with_wrong_shape(shape: tuple[int, ...]) -> None:
    import array

    mv = memoryview(array.array("d", range(6))).cast("B").cast("d", shape)
    with pytest.raises(ValidationError) as info:
        Polygon(mv)
    assert info.value.path == "Polygon.points"


def test_points_buffer_rejects_non_finite() -> None:
    import array

    mv = memoryview(array.array("d", [0, 0, 1, math.inf])).cast("B").cast("d", (2, 2))
    with pytest.raises(ValidationError) as info:
        Polygon(mv)
    assert info.value.path.startswith("Polygon.points")


@given(ps.documents())
@settings(max_examples=30)
def test_documents_pickle_and_deepcopy(d: Document) -> None:
    import pickle

    assert pickle.loads(pickle.dumps(d)) == d  # noqa: S301 - our own data
    assert copy.deepcopy(d) == d


def test_points_from_non_sequence_buffer_exporters() -> None:
    import ctypes

    pts = ((ctypes.c_double * 2) * 2)((1, 2), (3, 4))
    assert Polygon(pts).points == (Point(1, 2), Point(3, 4))
    assert Polygon(((ctypes.c_double * 2) * 0)()).points == ()
