"""The vertex budget of one lower() call: Limits.max_lowered_vertices (DISPLAYLIST.md 6).

Curves, arcs, round joins and caps, and dashes multiply the input: one
curve can become 65536 segments. The budget bounds what one call may
generate, so hostile documents cannot exhaust memory or time.
"""

import threading

import pytest

import prawn as pw
from prawn.lower import ALL_OPS, DisplayListError, lower
from prawn.lower.displaylist import FillPolygons

ONLY_FILL = frozenset({"FillPolygons"})


def doc(*children: pw.Node) -> pw.Document:
    return pw.Document(100, 100, children=children)


def test_limits_field() -> None:
    assert pw.Limits().max_lowered_vertices == 100_000_000
    with pytest.raises(pw.ValidationError, match="max_lowered_vertices"):
        pw.Limits(max_lowered_vertices=0)


def test_one_huge_curve_exceeds_a_small_budget() -> None:
    d = doc(pw.Circle(0, 0, 1e9))  # hits the 65536-segment cap
    lower(d)
    with (
        pw.Limits(max_lowered_vertices=10_000).use(),
        pytest.raises(DisplayListError, match="max_lowered_vertices=10000"),
    ):
        lower(d)


def test_the_budget_is_shared_by_all_elements_of_one_call() -> None:
    d = doc(*[pw.Circle(50, 50, 40) for _ in range(50)])
    n = 0
    for op in lower(d).decode():
        assert isinstance(op, FillPolygons)
        n += sum(len(c) // 2 for _, _, cs in op.items() for c in cs)
    with pw.Limits(max_lowered_vertices=n).use():
        lower(d)  # exactly enough
    with pw.Limits(max_lowered_vertices=n // 2).use():
        with pytest.raises(DisplayListError, match="max_lowered_vertices"):
            lower(d)
        lower(doc(pw.Circle(50, 50, 40)))  # a new call starts with a full budget


def test_dashes_count() -> None:
    line = pw.Line(0, 0, 1e5, 0, style=pw.Style(stroke=pw.Stroke("red", 1, dash=(1, 1))))
    with pw.Limits(max_lowered_vertices=50_000).use():
        with pytest.raises(DisplayListError, match="max_lowered_vertices"):
            lower(doc(line))
        lower(doc(pw.Line(0, 0, 1e5, 0, style=pw.Style(stroke="red"))))  # solid is cheap


def test_round_joins_count() -> None:
    style = pw.Style(fill=None, stroke=pw.Stroke("red", 1e8, join="round"))
    zigzag = pw.Polyline([(0, 0), (1, 1), (2, 0), (3, 1), (4, 0)], style=style)
    with (
        pw.Limits(max_lowered_vertices=10_000).use(),
        pytest.raises(DisplayListError, match="max_lowered_vertices"),
    ):
        lower(doc(zigzag))


def test_batch_ops_do_not_flatten_and_use_no_budget() -> None:
    b = pw.CircleBatch(cx=[1.0] * 1000, cy=1, r=1, style=pw.Style(fill="red"))
    with pw.Limits(max_lowered_vertices=100).use():
        lower(doc(b), supported_ops=ALL_OPS)
        with pytest.raises(DisplayListError, match="max_lowered_vertices"):
            lower(doc(b), supported_ops=ONLY_FILL)  # the fallback flattens


def test_budgets_are_per_thread() -> None:
    errors: list[BaseException] = []

    def work(limit: int, expect_error: bool) -> None:
        try:
            with pw.Limits(max_lowered_vertices=limit).use():
                for _ in range(20):
                    try:
                        lower(doc(pw.Circle(50, 50, 40)))
                        assert not expect_error
                    except DisplayListError:
                        assert expect_error
        except BaseException as e:  # reported below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(10**6, False)) for _ in range(4)]
    threads += [threading.Thread(target=work, args=(5, True)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
