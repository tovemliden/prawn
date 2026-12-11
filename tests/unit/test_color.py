import dataclasses
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

import strategies as ps
from prawn import Color, ValidationError
from prawn.color import NAMED_COLORS


def test_int_construction() -> None:
    c = Color(10, 20, 30)
    assert (c.r, c.g, c.b, c.a) == (10, 20, 30, 255)
    assert Color(1, 2, 3, 4).a == 4


@pytest.mark.parametrize(
    ("args", "where"),
    [
        ((256, 0, 0), "Color.r"),
        ((-1, 0, 0), "Color.r"),
        ((0, 300, 0), "Color.g"),
        ((0, 0, 0, 256), "Color.a"),
        ((1.0, 0, 0), "Color.r"),  # floats are ambiguous: use Color.from_floats
        ((True, 0, 0), "Color.r"),
        (("1", 0, 0), "Color.r"),
    ],
)
def test_int_construction_rejects(args: tuple[object, ...], where: str) -> None:
    with pytest.raises(ValidationError) as info:
        Color(*args)  # type: ignore
    assert info.value.path == where


def test_float_hint_in_message() -> None:
    with pytest.raises(ValidationError, match="from_floats"):
        Color(1.0, 0.2, 0.2)  # type: ignore


def test_immutable() -> None:
    c = Color(1, 2, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.r = 5  # type: ignore
    assert hash(c) == hash(Color(1, 2, 3))


def test_from_floats() -> None:
    assert Color.from_floats(1.0, 0.0, 0.5) == Color(255, 0, 128)
    assert Color.from_floats(1.0, 0.2, 0.2, 0.8) == Color(255, 51, 51, 204)
    assert Color.from_floats(0, 1, 0) == Color(0, 255, 0)


@pytest.mark.parametrize(
    ("args", "where"),
    [
        ((1.5, 0, 0), "Color.r"),
        ((0, -0.1, 0), "Color.g"),
        ((0, 0, math.nan), "Color.b"),
        ((0, 0, 0, math.inf), "Color.a"),
        ((0, 0, False), "Color.b"),
    ],
)
def test_from_floats_rejects(args: tuple[float, ...], where: str) -> None:
    with pytest.raises(ValidationError) as info:
        Color.from_floats(*args)
    assert info.value.path == where


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#fff", Color(255, 255, 255)),
        ("#3a7", Color(0x33, 0xAA, 0x77)),
        ("#3a7c", Color(0x33, 0xAA, 0x77, 0xCC)),
        ("#12AbEf", Color(0x12, 0xAB, 0xEF)),
        ("#12abef80", Color(0x12, 0xAB, 0xEF, 0x80)),
        ("  #000  ", Color(0, 0, 0)),
        ("red", Color(255, 0, 0)),
        ("RED", Color(255, 0, 0)),
        ("steelblue", Color(70, 130, 180)),
        ("rebeccapurple", Color(102, 51, 153)),
        ("grey", Color(128, 128, 128)),
        ("lightgoldenrodyellow", Color(250, 250, 210)),
        ("transparent", Color(0, 0, 0, 0)),
        ("rgb(1, 2, 3)", Color(1, 2, 3)),
        ("rgb(1,2,3)", Color(1, 2, 3)),
        ("RGB( 1 , 2 , 3 )", Color(1, 2, 3)),
        ("rgb(100%, 0%, 50%)", Color(255, 0, 128)),
        ("rgba(1, 2, 3, 0.5)", Color(1, 2, 3, 128)),
        ("rgba(1, 2, 3, 50%)", Color(1, 2, 3, 128)),
        ("rgb(1, 2, 3, 0)", Color(1, 2, 3, 0)),
        ("rgba(1, 2, 3)", Color(1, 2, 3)),
        ("rgb(1 2 3)", Color(1, 2, 3)),
        ("rgb(1 2 3 / 0.25)", Color(1, 2, 3, 64)),
        ("rgb(127.5, 0, 0)", Color(128, 0, 0)),
    ],
)
def test_parse_accepts(text: str, expected: Color) -> None:
    assert Color.parse(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "#",
        "#ff",
        "#fffff",
        "#ggg",
        "#1234567",
        "notacolor",
        "none",
        "rgb()",
        "rgb(1, 2)",
        "rgb(1, 2, 3, 4, 5)",
        "rgb(256, 0, 0)",
        "rgb(-1, 0, 0)",
        "rgb(101%, 0%, 0%)",
        "rgba(1, 2, 3, 1.5)",
        "rgb(1, 2, 3",
        "rgb(nan, 0, 0)",
        "rgb(inf, 0, 0)",
        "rgb(1,, 2, 3)",
        "rgb(1, 2 3)",
        "hsl(0, 0%, 0%)",
        "currentColor",
    ],
)
def test_parse_rejects(text: str) -> None:
    with pytest.raises(ValidationError):
        Color.parse(text)


def test_parse_rejects_non_str() -> None:
    with pytest.raises(ValidationError):
        Color.parse(123)  # type: ignore


def test_none_message_points_to_none_paint() -> None:
    with pytest.raises(ValidationError, match="None"):
        Color.parse("none")


def test_named_color_table_is_complete() -> None:
    # CSS Color Module Level 4 lists 148 named colors (incl. both grey spellings).
    assert len(NAMED_COLORS) == 148
    assert NAMED_COLORS["aliceblue"] == Color(240, 248, 255)
    assert NAMED_COLORS["yellowgreen"] == Color(154, 205, 50)
    for name in NAMED_COLORS:
        assert name == name.lower()


@pytest.mark.parametrize(
    ("color", "text"),
    [
        (Color(255, 0, 0), "#ff0000"),
        (Color(1, 2, 3, 4), "#01020304"),
        (Color(0, 0, 0, 255), "#000000"),
    ],
)
def test_to_hex(color: Color, text: str) -> None:
    assert color.to_hex() == text
    assert str(color) == text


def test_to_floats() -> None:
    assert Color(255, 0, 51, 255).to_floats() == (1.0, 0.0, 0.2, 1.0)


@given(ps.colors())
def test_hex_round_trip(c: Color) -> None:
    assert Color.parse(c.to_hex()) == c


@given(ps.colors())
def test_float_round_trip(c: Color) -> None:
    assert Color.from_floats(*c.to_floats()) == c


@given(st.sampled_from(sorted(NAMED_COLORS)))
def test_named_colors_parse(name: str) -> None:
    assert Color.parse(name) == NAMED_COLORS[name]
    assert Color.parse(name.upper()) == NAMED_COLORS[name]


def test_int_subclasses_are_normalized() -> None:
    import enum

    class Level(enum.IntEnum):
        FULL = 255

    c = Color(Level.FULL, 0, 0)
    assert type(c.r) is int
    assert c == Color(255, 0, 0)


# --- review hardening: CSS syntax is ASCII-only ---


@pytest.mark.parametrize(
    "text",
    [
        "blac" + chr(0x212A),  # KELVIN SIGN lowercases to 'k'
        "rgb(" + chr(0x0661) + ", 2, 3)",  # ARABIC-INDIC DIGIT ONE
        "rgb(1, 2, " + chr(0xFF13) + ")",  # FULLWIDTH DIGIT THREE
        chr(0xA0) + "red",  # NO-BREAK SPACE is not CSS whitespace
        "rgb(1," + chr(0x2003) + "2,3)",  # EM SPACE
        "rgb (1, 2, 3)",  # no space allowed before '('
        "#ff" + chr(0x130) + "f",  # dotted capital I
    ],
)
def test_parse_rejects_non_ascii_lookalikes(text: str) -> None:
    with pytest.raises(ValidationError):
        Color.parse(text)


@given(ps.colors())
def test_parse_round_trips_generated_css_strings(c: Color) -> None:
    for text in ps.css_strings(c):
        assert Color.parse(text) == c, text


@given(ps.color_strings())
def test_generated_color_strings_parse(text: str) -> None:
    assert isinstance(Color.parse(text), Color)
