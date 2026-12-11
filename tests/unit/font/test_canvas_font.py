"""Canvas.text / Canvas.texts with ``font=`` a family name or a ``prawn.Font``.

A Font passed directly is drawn under its family name. The canvas registers
it under that name when the name is free (or already maps to the same font
data); it never replaces a different registered font, so passing a Font
cannot change how other documents render.
"""

import struct
import threading
import uuid

import pytest
from fontbuild import BUNDLED, OTF, replace_tables

import prawn as pw
from prawn import Canvas, Text, TextBatch, ValidationError
from prawn import font as pf
from prawn.font import Font


def name_table(family: str) -> bytes:
    """A format-0 ``name`` table with family (1) and typographic family (16)."""
    text = family.encode("utf-16-be")
    records = [(3, 1, 0x409, name_id, len(text), 0) for name_id in (1, 16)]
    header = struct.pack(">HHH", 0, len(records), 6 + 12 * len(records))
    return header + b"".join(struct.pack(">6H", *r) for r in records) + text


def font_named(family: str) -> Font:
    return Font.load(replace_tables(BUNDLED, name=name_table(family)))


def fresh_family() -> str:
    return f"Prawn Canvas Test {uuid.uuid4().hex[:12]}"


def test_font_family_string() -> None:
    c = Canvas(10, 10)
    assert c.text(1, 2, "hi", font="serif") == Text(1, 2, "hi", font_family="serif")
    b = c.texts([1], [2], ["a"], font="serif")
    assert b == TextBatch(x=[1], y=[2], texts=["a"], font_family="serif")


def test_default_font_is_sans_serif() -> None:
    c = Canvas(10, 10)
    assert c.text(1, 2, "hi").font_family == "sans-serif"
    assert c.texts([1], [2], ["a"]).font_family == "sans-serif"


def test_bundled_font_object() -> None:
    c = Canvas(10, 10)
    t = c.text(1, 2, "hi", font=Font.default())
    assert t.font_family == "Noto Sans"
    assert pf.get("Noto Sans") is Font.default()


def test_font_object_registers_free_family() -> None:
    family = fresh_family()
    f = font_named(family)
    assert f.family == family
    with pytest.raises(pw.font.FontError):
        pf.get(family)
    c = Canvas(40, 20, background="white")
    t = c.text(2, 15, "Hi", font=f, size=12, fill="black")
    assert t.font_family == family
    assert pf.get(family) is f
    b = c.texts([2], [15], ["x"], font=f)
    assert b.font_family == family
    # It renders through the registry like any family name.
    img = c.render()
    assert any(img.pixel(x, y)[0] < 128 for x in range(40) for y in range(20))


def test_font_object_same_data_is_accepted() -> None:
    family = fresh_family()
    data = replace_tables(BUNDLED, name=name_table(family))
    first, second = Font.load(data), Font.load(data)
    c = Canvas(10, 10)
    c.text(0, 0, "a", font=first)
    # A second load of the same file is the same font: no error, no replacement.
    assert c.text(0, 0, "b", font=second).font_family == family
    assert pf.get(family) is first
    # The bundled font loaded again from its bytes is the bundled font.
    assert c.text(0, 0, "c", font=Font.load(BUNDLED)).font_family == "Noto Sans"
    assert pf.get("Noto Sans") is Font.default()


def test_font_object_never_replaces_a_different_font() -> None:
    other = Font.load(OTF)  # also "Noto Sans", but CFF outlines
    assert other.family == "Noto Sans"
    c = Canvas(10, 10)
    c.circle(0, 0, 1)
    with pytest.raises(ValidationError, match="register") as info:
        c.text(0, 0, "a", font=other)
    assert info.value.path == "Document.children[1].font"
    with pytest.raises(ValidationError) as info:
        c.texts([0], [0], ["a"], font=other)
    assert info.value.path == "Document.children[1].font"
    assert pf.get("Noto Sans") is Font.default()
    assert len(c.document.children) == 1
    # Registered explicitly under its own name, it is used by that name.
    name = fresh_family()
    pf.register(other, name)
    assert c.text(0, 0, "a", font=name).font_family == name


def test_font_argument_type() -> None:
    c = Canvas(10, 10)
    with pytest.raises(ValidationError) as info:
        c.text(0, 0, "a", font=3)  # type: ignore
    assert info.value.path == "Document.children[0].font"
    with pytest.raises(ValidationError) as info:
        c.texts([0], [0], ["a"], font=None)  # type: ignore
    assert info.value.path == "Document.children[0].font"
    with pytest.raises(ValidationError) as info:
        c.text(0, 0, "a", font="")
    assert info.value.path == "Document.children[0].font_family"


def test_font_object_with_unusable_family() -> None:
    f = font_named("Comma, Inc")
    c = Canvas(10, 10)
    with pytest.raises(ValidationError, match="register") as info:
        c.text(0, 0, "a", font=f)
    assert info.value.path == "Document.children[0].font"


def test_font_object_registration_is_atomic() -> None:
    family = fresh_family()
    data = [replace_tables(BUNDLED, name=name_table(family)) + bytes(i) for i in range(8)]
    fonts = [Font.load(d) for d in data]  # same family, different data
    results: list[object] = [None] * len(fonts)
    barrier = threading.Barrier(len(fonts))

    def draw(i: int) -> None:
        barrier.wait()
        try:
            results[i] = Canvas(10, 10).text(0, 0, "a", font=fonts[i])
        except ValidationError as err:
            results[i] = err

    threads = [threading.Thread(target=draw, args=(i,)) for i in range(len(fonts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    winners = [i for i, r in enumerate(results) if isinstance(r, Text)]
    assert len(winners) == 1
    assert pf.get(family) is fonts[winners[0]]


def test_font_constructor_is_internal() -> None:
    with pytest.raises(TypeError, match=r"Font\.load"):
        Font()
    assert "__init__" not in vars(Font)


def test_font_error_is_exported() -> None:
    assert pw.FontError is pf.FontError
    assert issubclass(pw.FontError, pw.PrawnError)
    assert "FontError" in pw.__all__
