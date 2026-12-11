import math
import threading
import time

import pytest
from hypothesis import given

import strategies as ps
from prawn import Limits, Path, Segment, ValidationError


def test_empty_path() -> None:
    p = Path()
    assert len(p) == 0
    assert list(p) == []
    assert p.segments == ()
    assert p == Path([])


def test_builder() -> None:
    p = (
        Path()
        .move_to(0, 0)
        .line_to(1, 2)
        .hline_to(5)
        .vline_to(6)
        .cubic_to(1, 2, 3, 4, 5, 6)
        .smooth_cubic_to(3, 4, 5, 6)
        .quad_to(1, 2, 3, 4)
        .smooth_quad_to(7, 8)
        .arc_to(10, 5, 30, True, False, 20, 20)
        .close()
    )
    assert [s.command for s in p] == ["M", "L", "H", "V", "C", "S", "Q", "T", "A", "Z"]
    assert p.segments[0] == Segment("M", (0.0, 0.0))
    assert p.segments[8] == Segment("A", (10.0, 5.0, 30.0, 1.0, 0.0, 20.0, 20.0))
    assert p.segments[9] == Segment("Z", ())
    assert all(isinstance(v, float) for s in p for v in s.args)
    assert len(p) == 10


def test_from_segments_equals_builder() -> None:
    built = Path().move_to(0, 0).line_to(1, 1).close()
    assert Path([("M", 0, 0), ("L", 1, 1), ("Z",)]) == built
    assert Path([Segment("M", (0, 0)), Segment("L", (1, 1)), Segment("Z", ())]) == built
    assert hash(Path(built.segments)) == hash(built)


def test_value_semantics_and_branching() -> None:
    base = Path().move_to(0, 0)
    a = base.line_to(1, 1)
    b = base.line_to(2, 2)  # branching off a shared prefix must not corrupt `a`
    c = a.line_to(3, 3)
    assert len(base) == 1
    assert a.segments[-1].args == (1.0, 1.0)
    assert b.segments[-1].args == (2.0, 2.0)
    assert len(c) == 3
    assert a != b
    assert a.line_to(3, 3) == c


def test_negative_zero_equal() -> None:
    assert Path().move_to(-0.0, 0) == Path().move_to(0.0, 0)
    assert hash(Path().move_to(-0.0, 0)) == hash(Path().move_to(0.0, 0))


REJECTS = [
    (lambda: Path().line_to(1, 1), "Path.segments[0]"),
    (lambda: Path().close(), "Path.segments[0]"),
    (lambda: Path().move_to(math.nan, 0), "Path.segments[0].args[0]"),
    (lambda: Path().move_to(0, 0).line_to(0, math.inf), "Path.segments[1].args[1]"),
    (lambda: Path().move_to(0, 0).line_to(True, 1), "Path.segments[1].args[0]"),
    (lambda: Path().move_to(0, 0).arc_to(-1, 1, 0, 0, 0, 1, 1), "Path.segments[1].args[0]"),
    (lambda: Path().move_to(0, 0).arc_to(1, 1, 0, 2, 0, 1, 1), "Path.segments[1].args[3]"),
    (lambda: Path().move_to(0, 0).arc_to(1, 1, 0, 0, 0.5, 1, 1), "Path.segments[1].args[4]"),
    (lambda: Path([("M", 0)]), "Path.segments[0]"),
    (lambda: Path([("X", 0, 0)]), "Path.segments[0].command"),
    (lambda: Path([("m", 0, 0)]), "Path.segments[0].command"),
    (lambda: Path([("M", 0, 0), ("Z", 1)]), "Path.segments[1]"),
    (lambda: Path([("M", 0, 0), 5]), "Path.segments[1]"),  # type: ignore
    (lambda: Path("M 0 0"), "Path.segments"),  # type: ignore
]


@pytest.mark.parametrize(("build", "path"), REJECTS, ids=[f"case{i}" for i in range(len(REJECTS))])
def test_rejects(build, path: str) -> None:
    with pytest.raises(ValidationError) as info:
        build()
    assert info.value.path == path


def test_segment_limit() -> None:
    with Limits(max_path_segments=3).use():
        p = Path().move_to(0, 0).line_to(1, 1).line_to(2, 2)
        with pytest.raises(ValidationError, match="max_path_segments"):
            p.line_to(3, 3)
        with pytest.raises(ValidationError, match="max_path_segments"):
            Path([("M", 0, 0)] * 4)


def test_builder_is_linear_time() -> None:
    def build(n: int) -> float:
        t0 = time.perf_counter()
        p = Path().move_to(0, 0)
        for i in range(n):
            p = p.line_to(i, i)
        assert len(p) == n + 1
        return time.perf_counter() - t0

    build(1000)  # warm up
    small = min(build(5_000) for _ in range(3))
    large = min(build(50_000) for _ in range(3))
    # Quadratic behavior would make this ~100x; linear is ~10x.
    assert large < small * 30


def test_concurrent_extension_of_shared_prefix() -> None:
    base = Path().move_to(0, 0)
    results: list[Path] = [base] * 8

    def work(k: int) -> None:
        p = base
        for i in range(500):
            p = p.line_to(k, i)
        results[k] = p

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for k, p in enumerate(results):
        assert len(p) == 501
        assert all(s.args[0] == k for s in p.segments[1:])
        assert [s.args[1] for s in p.segments[1:]] == [float(i) for i in range(500)]


@given(ps.paths())
def test_rebuild_from_segments(p: Path) -> None:
    again = Path(p.segments)
    assert again == p
    assert hash(again) == hash(p)
    assert len(again) == len(p.segments)


@given(ps.paths())
def test_generated_paths_start_with_move(p: Path) -> None:
    if len(p):
        assert p.segments[0].command == "M"


BUILDERS = {
    "M": Path.move_to,
    "L": Path.line_to,
    "H": Path.hline_to,
    "V": Path.vline_to,
    "C": Path.cubic_to,
    "S": Path.smooth_cubic_to,
    "Q": Path.quad_to,
    "T": Path.smooth_quad_to,
    "A": Path.arc_to,
    "Z": Path.close,
}


@given(ps.paths())
def test_builder_matches_constructor(p: Path) -> None:
    built = Path()
    for seg in p:
        built = BUILDERS[seg.command](built, *seg.args)
    assert built == p
    assert built.commands == "".join(s.command for s in p)
    assert built.coords.tolist() == [v for s in p for v in s.args]


# --- review hardening ---


@given(ps.paths())
def test_paths_pickle(p: Path) -> None:
    import copy
    import pickle

    q = pickle.loads(pickle.dumps(p))  # noqa: S301 - our own data
    assert q == p
    assert hash(q) == hash(p)
    if len(p):
        assert q.line_to(1, 2) == p.line_to(1, 2)
    assert copy.deepcopy(p) is p


def test_coords_view_does_not_expose_the_shared_buffer() -> None:
    p = Path().move_to(0, 0).line_to(1, 1)
    obj = p.coords.obj
    assert isinstance(obj, bytes)


def test_arc_to_flags_accept_bools_and_numbers() -> None:
    # True/False, 0/1 and 0.0/1.0 all mean the same flags.
    p = Path().move_to(0, 0).arc_to(5, 5, 0, 1, 0, 10, 0).arc_to(5, 5, 0, True, False, 20, 0)
    p = p.arc_to(5, 5, 0, 1.0, 0.0, 30, 0)
    assert p.segments[1].args[3:5] == p.segments[2].args[3:5] == p.segments[3].args[3:5]
    assert p.segments[1].args[3:5] == (1.0, 0.0)
