import math

import pytest
from hypothesis import given

import strategies as ps
from prawn import (
    INHERIT,
    Color,
    FillRule,
    LineCap,
    LineJoin,
    Stroke,
    Style,
    TextAnchor,
    TextBaseline,
    ValidationError,
)


def test_enums_are_str_enums() -> None:
    assert FillRule("evenodd") is FillRule.EVENODD
    assert LineCap.ROUND == "round"
    assert {j.value for j in LineJoin} == {"miter", "round", "bevel"}
    assert {c.value for c in LineCap} == {"butt", "round", "square"}
    assert {r.value for r in FillRule} == {"nonzero", "evenodd"}
    assert TextAnchor.MIDDLE == "middle"
    assert TextBaseline.ALPHABETIC == "alphabetic"


# --- Stroke ---


def test_stroke_defaults() -> None:
    s = Stroke("black")
    assert s.paint == Color(0, 0, 0)
    assert s.width == 1.0
    assert s.cap is LineCap.BUTT
    assert s.join is LineJoin.MITER
    assert s.miter_limit == 4.0
    assert s.dash == ()
    assert s.dash_offset == 0.0


def test_stroke_coerces() -> None:
    s = Stroke("#f00", width=2, cap="round", join="bevel", dash=[1, 2], dash_offset=-1)
    assert s == Stroke(
        Color(255, 0, 0),
        width=2.0,
        cap=LineCap.ROUND,
        join=LineJoin.BEVEL,
        dash=(1.0, 2.0),
        dash_offset=-1.0,
    )
    assert isinstance(s.width, float)
    assert all(isinstance(d, float) for d in s.dash)
    assert hash(s) == hash(
        Stroke("red", width=2, cap="round", join="bevel", dash=(1, 2), dash_offset=-1)
    )


def test_stroke_paint_may_inherit() -> None:
    assert Stroke(INHERIT, width=3).paint is INHERIT


@pytest.mark.parametrize(
    ("kwargs", "path"),
    [
        ({"paint": "nope"}, "Stroke.paint"),
        ({"paint": None}, "Stroke.paint"),
        ({"paint": 3}, "Stroke.paint"),
        ({"width": -1}, "Stroke.width"),
        ({"width": math.nan}, "Stroke.width"),
        ({"width": True}, "Stroke.width"),
        ({"cap": "flat"}, "Stroke.cap"),
        ({"join": "pointy"}, "Stroke.join"),
        ({"miter_limit": 0.5}, "Stroke.miter_limit"),
        ({"dash": [1, -1]}, "Stroke.dash[1]"),
        ({"dash": [0, 0]}, "Stroke.dash"),
        ({"dash": [1, math.inf]}, "Stroke.dash[1]"),
        ({"dash": "1 2"}, "Stroke.dash"),
        ({"dash_offset": math.nan}, "Stroke.dash_offset"),
    ],
)
def test_stroke_rejects(kwargs: dict[str, object], path: str) -> None:
    kwargs = {"paint": "black", **kwargs}
    with pytest.raises(ValidationError) as info:
        Stroke(**kwargs)  # type: ignore
    assert info.value.path == path


def test_stroke_error_message() -> None:
    with pytest.raises(ValidationError) as info:
        Stroke("black", width=-1)
    assert str(info.value) == "Stroke.width: must be >= 0, got -1.0"


# --- Style ---


def test_style_defaults_inherit() -> None:
    s = Style()
    assert s.fill is INHERIT
    assert s.stroke is INHERIT
    assert s.fill_rule is INHERIT
    assert s.fill_opacity is INHERIT
    assert s.stroke_opacity is INHERIT
    assert s.opacity == 1.0


def test_style_coerces() -> None:
    s = Style(fill="red", stroke="blue", fill_rule="evenodd", opacity=1, fill_opacity=0)
    assert s.fill == Color(255, 0, 0)
    assert s.stroke == Stroke(Color(0, 0, 255))
    assert s.fill_rule is FillRule.EVENODD
    assert s.opacity == 1.0
    assert isinstance(s.opacity, float)
    assert s.fill_opacity == 0.0


def test_none_means_no_paint() -> None:
    assert Style(fill="none", stroke="none") == Style(fill=None, stroke=None)
    assert Style(fill=None).fill is None
    assert Style(fill=Color(1, 2, 3)).fill == Color(1, 2, 3)
    assert Style(stroke=Color(1, 2, 3)).stroke == Stroke(Color(1, 2, 3))


@pytest.mark.parametrize(
    ("kwargs", "path"),
    [
        ({"fill": "bogus"}, "Style.fill"),
        ({"fill": 1}, "Style.fill"),
        ({"stroke": "bogus"}, "Style.stroke"),
        ({"stroke": 2.0}, "Style.stroke"),
        ({"fill_rule": "odd"}, "Style.fill_rule"),
        ({"opacity": 1.5}, "Style.opacity"),
        ({"opacity": -0.1}, "Style.opacity"),
        ({"opacity": math.nan}, "Style.opacity"),
        ({"opacity": INHERIT}, "Style.opacity"),
        ({"fill_opacity": 2}, "Style.fill_opacity"),
        ({"stroke_opacity": False}, "Style.stroke_opacity"),
    ],
)
def test_style_rejects(kwargs: dict[str, object], path: str) -> None:
    with pytest.raises(ValidationError) as info:
        Style(**kwargs)  # type: ignore
    assert info.value.path == path


def test_style_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        Style("red")  # type: ignore


@given(ps.styles())
def test_generated_styles_rebuild_equal(s: Style) -> None:
    again = Style(
        fill=s.fill,
        stroke=s.stroke,
        fill_rule=s.fill_rule,
        opacity=s.opacity,
        fill_opacity=s.fill_opacity,
        stroke_opacity=s.stroke_opacity,
    )
    assert again == s
    assert hash(again) == hash(s)


@given(ps.strokes())
def test_generated_strokes_valid(s: Stroke) -> None:
    assert s.width >= 0
    assert s.miter_limit >= 1
