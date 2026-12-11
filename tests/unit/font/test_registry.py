"""The font registry that resolves Text.font_family strings."""

import threading

import pytest
from fontbuild import OTF

import prawn as pw
from prawn import font as pf
from prawn.font import Font, FontError


def test_default_registered_under_family() -> None:
    assert pf.get("Noto Sans") is Font.default()


def test_generic_sans_serif_is_default() -> None:
    # Text nodes default to font_family="sans-serif".
    assert pf.get("sans-serif") is Font.default()
    assert pf.get(pw.Text(0, 0, "x").font_family) is Font.default()


def test_lookup_is_case_insensitive() -> None:
    assert pf.get("noto sans") is Font.default()
    assert pf.get("  NOTO SANS ") is Font.default()


def test_css_family_list() -> None:
    assert pf.get("'Unknown Font', \"Noto Sans\"") is Font.default()
    assert pf.get("Nope, sans-serif") is Font.default()


def test_unknown_family() -> None:
    with pytest.raises(FontError, match="Comic"):
        pf.get("Comic Sans MS")


def test_register_by_family_and_name() -> None:
    f = Font.load(OTF)
    pf.register(f, "Test Registry OTF")
    assert pf.get("test registry otf") is f
    # Registering under its own family name replaces the bundled entry only
    # for that name; restore it afterwards.
    try:
        pf.register(f)
        assert pf.get("Noto Sans") is f
    finally:
        pf.register(Font.default())
    assert pf.get("Noto Sans") is Font.default()


def test_register_validates() -> None:
    with pytest.raises(pw.ValidationError):
        pf.register("not a font")  # type: ignore
    with pytest.raises(pw.ValidationError):
        pf.register(Font.default(), "")
    with pytest.raises(pw.ValidationError):
        pf.register(Font.default(), "a,b")
    with pytest.raises(pw.ValidationError):
        pf.get(3)  # type: ignore


def test_registry_threads() -> None:
    f = Font.load(OTF)
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            for j in range(50):
                pf.register(f, f"thread font {i} {j}")
                assert pf.get(f"thread font {i} {j}") is f
                assert pf.get("sans-serif") is Font.default()
        except BaseException as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
