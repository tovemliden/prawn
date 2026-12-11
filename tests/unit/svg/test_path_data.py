"""SVG path data grammar (SVG 2, section 9.3.9) as read by prawn.svg."""

import pytest
from hypothesis import given

import strategies as ps
from prawn import Limits, Path, PathShape, SvgParseError
from prawn.svg import parse, parse_with_warnings, to_svg


def d(data: str) -> Path:
    doc = parse(f'<svg width="1" height="1"><path d="{data}"/></svg>')
    node = doc.children[0]
    assert isinstance(node, PathShape)
    return node.path


def segs(data: str) -> list[tuple[object, ...]]:
    return [(s.command, *s.args) for s in d(data)]


def test_absolute_commands() -> None:
    assert segs("M1 2 L3 4 H5 V6 C1 2 3 4 5 6 S1 2 3 4 Q1 2 3 4 T5 6 A1 2 3 0 1 4 5 Z") == [
        ("M", 1, 2),
        ("L", 3, 4),
        ("H", 5),
        ("V", 6),
        ("C", 1, 2, 3, 4, 5, 6),
        ("S", 1, 2, 3, 4),
        ("Q", 1, 2, 3, 4),
        ("T", 5, 6),
        ("A", 1, 2, 3, 0, 1, 4, 5),
        ("Z",),
    ]


def test_relative_commands_become_absolute() -> None:
    assert segs("m1 2 l3 4 h5 v6 c1 1 2 2 3 3 s1 1 2 2 q1 1 2 2 t1 1 a1 1 0 0 0 1 1 z l1 1") == [
        ("M", 1, 2),
        ("L", 4, 6),
        ("H", 9),
        ("V", 12),
        ("C", 10, 13, 11, 14, 12, 15),
        ("S", 13, 16, 14, 17),
        ("Q", 15, 18, 16, 19),
        ("T", 17, 20),
        ("A", 1, 1, 0, 0, 0, 18, 21),
        ("Z",),
        ("L", 2, 3),  # after z the current point is the subpath start
    ]


def test_implicit_repeated_commands() -> None:
    assert segs("M0 0 1 1 2 2") == [("M", 0, 0), ("L", 1, 1), ("L", 2, 2)]
    assert segs("m1 1 1 1") == [("M", 1, 1), ("L", 2, 2)]
    assert segs("M0 0L1 1,2 2") == [("M", 0, 0), ("L", 1, 1), ("L", 2, 2)]
    assert segs("M0 0h1 2") == [("M", 0, 0), ("H", 1), ("H", 3)]


def test_compact_number_syntax() -> None:
    assert segs("M-1-2L.5.5 1e2-1E-1") == [("M", -1, -2), ("L", 0.5, 0.5), ("L", 100, -0.1)]
    assert segs("M+1,+2") == [("M", 1, 2)]
    assert segs("  M 1 , 2  ") == [("M", 1, 2)]
    assert segs("M1.2.3") == [("M", 1.2, 0.3)]


def test_arc_flags_without_separators() -> None:
    assert segs("M0 0a1 1 0 00 1 1") == [("M", 0, 0), ("A", 1, 1, 0, 0, 0, 1, 1)]
    assert segs("M0 0a1 1 0 0,1 1 1") == [("M", 0, 0), ("A", 1, 1, 0, 0, 1, 1, 1)]
    assert segs("M0 0A1 1 0 111 0") == [("M", 0, 0), ("A", 1, 1, 0, 1, 1, 1, 0)]


def test_negative_arc_radii_use_absolute_values() -> None:
    assert segs("M0 0A-1 -2 0 0 0 1 1") == [("M", 0, 0), ("A", 1, 2, 0, 0, 0, 1, 1)]


def test_empty_and_whitespace_path_data() -> None:
    assert d("") == Path()
    assert d(" \t\n ") == Path()


@pytest.mark.parametrize(
    "data",
    [
        "L1 1",  # must start with a move
        "1 2",
        "M1",
        "M1 2 L",
        "M1 2 Z 3",
        "M1 2,",
        "M1 2 L1 2,",
        "M,1 2",
        "M1 2 X3 4",
        "M1 2 A1 1 0 2 0 1 1",  # flag must be 0 or 1
        "M1 2 A1 1 0 0 0 1",
        "M1e 2",
        "M1 2 L nan 3",
        "M1 2 L inf 3",
        "M1e999 0",
        "M1e308 0 l1e308 0",  # relative coordinates overflow
        "M\uff11 2",  # non-ASCII digits
        "M1 2 L1_0 3",
    ],
)
def test_malformed_path_data_is_rejected(data: str) -> None:
    with pytest.raises(SvgParseError, match="path data"):
        d(data)


def test_lenient_keeps_the_valid_prefix() -> None:
    doc, warnings = parse_with_warnings(
        '<svg width="1" height="1"><path d="M0 0 L1 1 L2 X"/><path d="L1 1"/></svg>'
    )
    assert doc.children == (PathShape(Path().move_to(0, 0).line_to(1, 1)), PathShape(Path()))
    assert len(warnings) == 2


def test_segment_limit() -> None:
    data = "M0 0" + " L1 1" * 10
    with pytest.raises(SvgParseError, match="max_path_segments"):
        parse(
            f'<svg width="1" height="1"><path d="{data}"/></svg>',
            limits=Limits(max_path_segments=5),
        )


@given(ps.paths())
def test_written_path_data_round_trips(path: Path) -> None:
    from prawn import Document

    doc = Document(1, 1, children=[PathShape(path)])
    assert parse(to_svg(doc)) == doc
