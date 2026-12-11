"""Round-trip property: parse(to_svg(doc)) == doc for every valid doc (DESIGN.md 4.5)."""

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
import strategies as ps
from prawn.svg import parse, parse_with_warnings, to_svg


@settings(max_examples=300, suppress_health_check=[HealthCheck.too_slow])
@given(ps.svg_documents())
def test_round_trip(doc: pw.Document) -> None:
    text = to_svg(doc)
    assert parse(text) == doc
    lenient, warnings = parse_with_warnings(text)
    assert lenient == doc
    assert warnings == []


@given(ps.svg_documents())
def test_writer_is_deterministic_and_idempotent(doc: pw.Document) -> None:
    text = to_svg(doc)
    assert to_svg(parse(text)) == text
    assert parse(text.encode("utf-8")) == doc


@given(ps.bboxes(positive=True), st.floats(1e-3, 1e5), st.floats(1e-3, 1e5))
def test_view_box_round_trips_exactly(vb: pw.BBox, w: float, h: float) -> None:
    doc = pw.Document(w, h, view_box=vb, background="red")
    assert parse(to_svg(doc)) == doc


@given(ps.nodes())
def test_every_node_round_trips_alone(node: pw.Node) -> None:
    doc = pw.Document(1, 1, children=[node])
    assert parse(to_svg(doc)) == doc


@settings(max_examples=300)
@given(ps.extreme_svg_documents())
def test_extreme_values_and_font_names_round_trip(doc: pw.Document) -> None:
    assert parse(to_svg(doc)) == doc
