import dataclasses
import threading

import pytest
from hypothesis import given

import strategies as ps
from prawn import Limits, ValidationError


def test_defaults_are_sane() -> None:
    lim = Limits()
    assert lim.max_depth >= 32
    assert lim.max_path_segments >= 100_000
    assert lim.max_batch_length >= 10_000_000
    assert lim.max_document_nodes >= 100_000
    assert lim.max_text_length >= 10_000
    assert lim.max_svg_bytes >= 1 << 20
    assert lim.max_font_bytes >= 1 << 20


def test_frozen_and_keyword_only() -> None:
    lim = Limits(max_depth=3)
    assert lim.max_depth == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        lim.max_depth = 4  # type: ignore
    with pytest.raises(TypeError):
        Limits(3)  # type: ignore


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3", None])
def test_rejects_bad_values(bad: object) -> None:
    with pytest.raises(ValidationError) as info:
        Limits(max_depth=bad)  # type: ignore
    assert info.value.path == "Limits.max_depth"


def test_current_and_use() -> None:
    assert Limits.current() == Limits()
    custom = Limits(max_depth=5)
    with custom.use():
        assert Limits.current() is custom
        with Limits(max_depth=6).use():
            assert Limits.current().max_depth == 6
        assert Limits.current() is custom
    assert Limits.current() == Limits()


def test_use_in_a_thread_does_not_leak() -> None:
    seen: list[int] = []

    def work() -> None:
        with Limits(max_depth=7).use():
            seen.append(Limits.current().max_depth)

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert seen == [7]
    assert Limits.current() == Limits()


@given(ps.limits())
def test_generated_limits_are_valid_and_usable(lim: Limits) -> None:
    with lim.use():
        assert Limits.current() is lim
    assert Limits(**{f: getattr(lim, f) for f in lim.__dataclass_fields__}) == lim
