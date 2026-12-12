"""prawn's own atan2 (``prawn.backends.reference.atan2``).

Circle coverage needs atan2, and every backend must compute it with the same
float operations so that their coverage is identical bit for bit, on every
platform. The C library's atan2 differs between platforms (and cannot be
evaluated in SIMD lanes or shaders), so prawn defines its own: fdlibm's
algorithm, using only +, -, *, / and comparisons (all correctly rounded in
IEEE 754, so exactly reproducible). These tests pin it down.
"""

import math
import struct

import pytest
from hypothesis import given
from hypothesis import strategies as st

from prawn.backends.reference.atan2 import atan2


def ulps(a: float, b: float) -> int:
    """Distance in units in the last place between two finite floats of one sign."""
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    return abs(ia - ib)


finite = st.floats(allow_nan=False, allow_infinity=False)


@given(finite, finite)
def test_close_to_libm(y: float, x: float) -> None:
    got = atan2(y, x)
    if x == 0.0:
        # Zeros are unsigned here (libm's atan2(0, -0) is pi): see test_zeros.
        assert got == (math.pi / 2 if y > 0 else -math.pi / 2 if y < 0 else 0.0)
        return
    want = math.atan2(abs(y) if y == 0.0 else y, x)  # +-0 for y gives +-0 or +-pi
    if want == 0.0:
        assert got == 0.0
    else:
        assert math.copysign(1.0, got) == math.copysign(1.0, want)
        assert ulps(got, want) <= 2, (y, x, got, want)


def test_zeros_are_unsigned() -> None:
    # The sign of a zero argument is ignored (as in prawn-gl's port, where it
    # came from); circle coverage never depends on it.
    assert atan2(0.0, -0.0) == atan2(-0.0, -0.0) == 0.0
    assert atan2(-0.0, -1.0) == atan2(0.0, -1.0) == math.pi
    assert atan2(-0.0, 1.0) == 0.0


@given(st.floats(-1e6, 1e6), st.floats(0.0, 1e6))
def test_close_to_libm_in_the_circle_domain(y: float, x: float) -> None:
    # Circle coverage calls atan2 with x >= 0 (sa * sb + a * b, a and b of one sign).
    got, want = atan2(y, x), math.atan2(y, x)
    assert abs(got - want) <= 2 * math.ulp(want) or got == want


@pytest.mark.parametrize(
    ("y", "x", "want"),
    [
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, math.pi / 2),
        (-1.0, 0.0, -math.pi / 2),
        (1.0, 1.0, math.pi / 4),
        (-1.0, 1.0, -math.pi / 4),
        (1.0, -1.0, 3 * math.pi / 4),
        (0.0, -1.0, math.pi),
        (1e300, 1e-300, math.pi / 2),
        (1e-300, 1e300, 0.0),
    ],
)
def test_special_values(y: float, x: float, want: float) -> None:
    assert atan2(y, x) == pytest.approx(want, rel=1e-15, abs=1e-300)


def test_tiny_ratios_return_the_ratio() -> None:
    # Below 2^-28, atan(q) rounds to q.
    q = 2.0**-30
    assert atan2(q, 1.0) == q


def test_huge_ratios_return_half_pi() -> None:
    assert atan2(2.0**70, 1.0) == 1.57079632679489655800e00 + 6.12323399573676603587e-17


def test_nan_propagates() -> None:
    assert math.isnan(atan2(math.nan, 1.0))
    assert math.isnan(atan2(1.0, math.nan))


# Golden bit patterns. The Rust and GL ports are checked against these same
# values (prawn-rs: tests in src/atan2.rs), so a change here is a change to
# every backend's circles.
GOLDEN = [
    (0.3, 0.7, "3fd9e9bf3d20dc71"),
    (1.0, 1.0, "3fe921fb54442d18"),
    (2.5, 0.25, "3ff789bd2c160054"),
    (-0.6, 0.9, "bfe2d0ead6066395"),
    (1e-12, 3.0, "3d5774ccac3d3817"),
    (123.456, 0.001, "3ff921f2d5ecda27"),
    (0.5, 0.5000000001, "3fe921fb54366ea8"),
    (7.0, 3.0, "3ff2a78b84fbf5fc"),
    (1.2, 1.0, "3fec08aae496efa6"),
    (0.42, 1.0, "3fd972bcace3f311"),
    (-3.0, -4.0, "c003fc176b7a8560"),
    (5e-324, 1.0, "0000000000000001"),
]


@pytest.mark.parametrize(("y", "x", "want"), GOLDEN)
def test_golden_values_are_stable(y: float, x: float, want: str) -> None:
    assert struct.pack(">d", atan2(y, x)).hex() == want
