"""Hostile SVG input: the reader must fail safely, quickly and explicitly (DESIGN.md 4.5, 9.1)."""

import contextlib
import time
from pathlib import Path as FsPath

import pytest

from prawn import Limits, PrawnError, SvgParseError
from prawn.svg import parse, parse_with_warnings

CORPUS = FsPath(__file__).parents[2] / "corpus_svg"
NS = 'xmlns="http://www.w3.org/2000/svg"'

BILLION_LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE lolz [
 <!ENTITY lol "lol">
 <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
 <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
 <!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">
 <!ENTITY lol9 "&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;">
]>
<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><text>&lol9;</text></svg>
"""

XXE_FILE = """<?xml version="1.0"?>
<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><text>&xxe;</text></svg>
"""

XXE_PARAMETER = """<?xml version="1.0"?>
<!DOCTYPE svg [<!ENTITY % remote SYSTEM "http://127.0.0.1:1/evil.dtd"> %remote;]>
<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>
"""

EXTERNAL_DTD = """<?xml version="1.0"?>
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN"
  "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>
"""


@pytest.mark.parametrize(
    "text",
    [
        BILLION_LAUGHS,
        XXE_FILE,
        XXE_PARAMETER,
        EXTERNAL_DTD,
        "<!doctype svg><svg width='1' height='1'/>",
        "<svg width='1' height='1'><!ENTITY x 'y'></svg>",
    ],
)
@pytest.mark.parametrize("strict", [True, False])
def test_doctype_and_entities_are_rejected_before_parsing(text: str, strict: bool) -> None:
    with pytest.raises(SvgParseError, match=r"DOCTYPE|ENTITY"):
        parse(text, strict=strict)
    with pytest.raises(SvgParseError, match=r"DOCTYPE|ENTITY"):
        parse(text.encode("utf-8"), strict=strict)


def test_doctype_hidden_in_utf16_is_rejected() -> None:
    with pytest.raises(SvgParseError, match="DOCTYPE"):
        parse(
            BILLION_LAUGHS.replace('version="1.0"', 'version="1.0" encoding="UTF-16"').encode(
                "utf-16"
            )
        )


def test_undefined_entity_is_rejected() -> None:
    with pytest.raises(SvgParseError):
        parse(f"<svg {NS} width='1' height='1'><text>&foo;</text></svg>")


def test_external_references_are_never_fetched() -> None:
    # href is not supported at all: strict rejects it, lenient drops it. Nothing is fetched.
    inner = (
        '<image xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="http://127.0.0.1:1/x.png"/>'
        '<use href="file:///etc/passwd#x"/>'
        '<circle r="1" fill="url(http://127.0.0.1:1/x.svg#g)"/>'
        '<?xml-stylesheet href="http://127.0.0.1:1/style.css"?>'
    )
    text = f"<svg {NS} width='1' height='1'>{inner}</svg>"
    with pytest.raises(PrawnError):
        parse(text)
    doc, warnings = parse_with_warnings(text)
    assert len(warnings) == 3
    assert len(doc.children) == 1


def test_deep_nesting_is_rejected_without_recursion() -> None:
    depth = 100_000
    text = f"<svg {NS} width='1' height='1'>" + "<g>" * depth + "</g>" * depth + "</svg>"
    start = time.perf_counter()
    with pytest.raises(SvgParseError, match="max_depth"):
        parse(text)
    with pytest.raises(SvgParseError, match="max_depth"):
        parse(text, strict=False)
    assert time.perf_counter() - start < 5


def test_deep_nesting_inside_unsupported_elements_is_limited_too() -> None:
    depth = 10_000
    text = f"<svg {NS} width='1' height='1'>" + "<defs>" * depth + "</defs>" * depth + "</svg>"
    with pytest.raises(SvgParseError, match="max_depth"):
        parse(text, strict=False)


def test_deep_nesting_within_limits_parses_without_recursion_error() -> None:
    depth = 3000
    text = f"<svg {NS} width='1' height='1'>" + "<g>" * depth + "</g>" * depth + "</svg>"
    doc = parse(text, limits=Limits(max_depth=depth + 10))
    assert len(doc.children) == 1


def test_node_count_limit() -> None:
    text = f"<svg {NS} width='1' height='1'>" + "<circle/>" * 100 + "</svg>"
    with pytest.raises(SvgParseError, match="max_document_nodes"):
        parse(text, limits=Limits(max_document_nodes=50))
    with pytest.raises(SvgParseError, match="max_document_nodes"):
        parse(text, strict=False, limits=Limits(max_document_nodes=50))


def test_node_count_limit_counts_unsupported_elements() -> None:
    text = f"<svg {NS} width='1' height='1'>" + "<desc/>" * 100 + "</svg>"
    with pytest.raises(SvgParseError, match="max_document_nodes"):
        parse_with_warnings(text, limits=Limits(max_document_nodes=50))


def test_batch_length_limit() -> None:
    items = "<circle/>" * 100
    text = f"<svg {NS} width='1' height='1'><g data-prawn-batch='circle'>{items}</g></svg>"
    with pytest.raises(SvgParseError, match="max_batch_length"):
        parse(text, limits=Limits(max_batch_length=50))


def test_byte_limit() -> None:
    text = f"<svg {NS} width='1' height='1'>" + " " * 1000 + "</svg>"
    with pytest.raises(SvgParseError, match="max_svg_bytes"):
        parse(text, limits=Limits(max_svg_bytes=500))
    with pytest.raises(SvgParseError, match="max_svg_bytes"):
        parse(text.encode(), limits=Limits(max_svg_bytes=500))
    # Characters outside ASCII count by their UTF-8 size.
    with pytest.raises(SvgParseError, match="max_svg_bytes"):
        parse(
            f"<svg {NS} width='1' height='1'><text>{'Δ' * 300}</text></svg>",
            limits=Limits(max_svg_bytes=500),
        )


def test_huge_file_is_rejected_by_size_before_parsing() -> None:
    blob = bytes(Limits().max_svg_bytes + 1)
    start = time.perf_counter()
    with pytest.raises(SvgParseError, match="max_svg_bytes"):
        parse(blob)
    assert time.perf_counter() - start < 2


def test_text_length_limit() -> None:
    text = f"<svg {NS} width='1' height='1'><text>{'a' * 100}</text></svg>"
    with pytest.raises(SvgParseError, match="max_text_length"):
        parse(text, limits=Limits(max_text_length=10))


@pytest.mark.parametrize(
    "inner",
    [
        '<circle r="1e400"/>',
        '<circle r="NaN"/>',
        '<circle r="nan"/>',
        '<circle r="inf"/>',
        '<circle r="-Infinity"/>',
        '<circle r="1_000"/>',
        '<circle r="\uff10"/>',
        '<circle r="0x10"/>',
        '<polygon points="1e999,0"/>',
        '<g transform="scale(1e308) scale(1e308)"/>',
        '<rect width="1e308" height="1e308" rx="1e999"/>',
        '<svg width="1e999"/>',
    ],
)
def test_huge_numbers_and_nan_are_rejected(inner: str) -> None:
    with pytest.raises(PrawnError):
        parse(f"<svg {NS} width='1' height='1'>{inner}</svg>")


def test_long_number_strings_are_fast() -> None:
    digits = "1" * 200_000
    start = time.perf_counter()
    with pytest.raises(PrawnError):
        parse(f"<svg {NS} width='1' height='1'><circle r='{digits}'/></svg>")
    path = "M0 0" + " L1" * 100_000
    with pytest.raises(SvgParseError):
        parse(f"<svg {NS} width='1' height='1'><path d='{path}'/></svg>")
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not xml",
        "<svg",
        f"<svg {NS} width='1' height='1'>",
        f"<svg {NS} width='1' height='1'></g>",
        f"<svg {NS} width='1' height='1' width='2'/>",
        f"<svg {NS} width='1' height='1'><x:y/></svg>",
        f"<svg {NS} width='1' height='1'/><svg/>",
        "\udc80<svg/>",
        b"\xff\xfe\x00",
        b"<svg width='1' height='1'>\xff</svg>",
        b'<?xml version="1.0" encoding="EBCDIC-XYZ"?><svg/>',
        f"<svg {NS} width='1' height='1'><text>\x01</text></svg>",
    ],
)
@pytest.mark.parametrize("strict", [True, False])
def test_malformed_xml(text: str | bytes, strict: bool) -> None:
    with pytest.raises(SvgParseError):
        parse(text, strict=strict)


@pytest.mark.parametrize("value", [None, 42, ["<svg/>"]])
def test_wrong_input_type(value: object) -> None:
    with pytest.raises(TypeError):
        parse(value)  # type: ignore


def test_bytes_like_input_is_accepted() -> None:
    data = b"<svg width='1' height='2'/>"
    assert parse(bytearray(data)) == parse(memoryview(data)) == parse(data)


def test_corpus_files_are_all_rejected_or_parsed_safely() -> None:
    files = sorted(CORPUS.glob("*.svg"))
    assert files, "hostile corpus is missing"
    for f in files:
        data = f.read_bytes()
        with contextlib.suppress(PrawnError):
            parse(data)
        with contextlib.suppress(PrawnError):
            parse_with_warnings(data)
