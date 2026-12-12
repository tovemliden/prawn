"""prawn's atan2: part of the raster contract (DESIGN.md 6).

Circle coverage is an exact area with an arctangent in it (``circle``).
Every backend must compute that arctangent with the same float operations,
in the same order, for their pixels to agree bit for bit. The C library's
``atan2`` cannot be that definition: it differs between C libraries (and
between versions of one), and SIMD lanes and shaders cannot call it. So
prawn defines its own, here, and the native backends port it operation for
operation (``prawn-rs``: ``src/atan2.rs`` and the AVX-512 kernels;
``prawn-gl``: ``datan2`` in its shaders).

The algorithm is fdlibm's (``s_atan.c``), as ported to double-precision
GLSL by ``prawn-gl``: reduce ``|y| / |x|`` to a small interval around one of
four breakpoints, evaluate an odd polynomial, add the breakpoint's
arctangent in two parts (high + low), then place the result in its
quadrant. It uses only ``+``, ``-``, ``*``, ``/`` and comparisons, which
IEEE 754 rounds correctly, so its result is the same on every platform, in
every language, provided no ``a * b + c`` is fused into one rounding (Python
never fuses; the ports must not either). It is within 2 units in the last
place of the correctly rounded arctangent. Unlike C's ``atan2`` it ignores
the sign of a zero (``atan2(0, -0)`` is 0, ``atan2(-0, -1)`` is pi): circle
coverage never depends on it.
"""

__all__ = ["atan2"]

# atan(0.5), atan(1), atan(1.5), atan(inf), each split into a high and a
# low part (fdlibm's atanhi / atanlo).
_ATANHI = (
    4.63647609000806093515e-01,
    7.85398163397448278999e-01,
    9.82793723247329054082e-01,
    1.57079632679489655800e00,
)
_ATANLO = (
    2.26987774529616870924e-17,
    3.06161699786838301793e-17,
    1.39033110312309984516e-17,
    6.12323399573676603587e-17,
)
_AT = (
    3.33333333333329318027e-01,
    -1.99999999998764832476e-01,
    1.42857142725034663711e-01,
    -1.11111104054623557880e-01,
    9.09088713343650656196e-02,
    -7.69187620504482999495e-02,
    6.66107313738753120669e-02,
    -5.83357013379057348645e-02,
    4.97687799461593236017e-02,
    -3.65315727442169155270e-02,
    1.62858201153657823623e-02,
)
_PI = 3.1415926535897931160e00
_PI_LO = 1.2246467991473531772e-16
_HUGE = 73786976294838206464.0  # 2^66: atan is pi/2 to double precision
_TINY = 3.7252902984619140625e-09  # 2^-28: atan(x) rounds to x


def _atan_pos(x: float) -> float:
    """atan(x) for x >= 0 (or NaN)."""
    if x >= _HUGE:
        return _ATANHI[3] + _ATANLO[3]
    if x < 0.4375:
        if x < _TINY:
            return x
        i = -1
    elif x < 1.1875:
        if x < 0.6875:
            i = 0
            x = (2.0 * x - 1.0) / (2.0 + x)
        else:
            i = 1
            x = (x - 1.0) / (x + 1.0)
    elif x < 2.4375:
        i = 2
        x = (x - 1.5) / (1.0 + 1.5 * x)
    else:  # also NaN
        i = 3
        x = -1.0 / x
    at = _AT
    z = x * x
    w = z * z
    s1 = z * (at[0] + w * (at[2] + w * (at[4] + w * (at[6] + w * (at[8] + w * at[10])))))
    s2 = w * (at[1] + w * (at[3] + w * (at[5] + w * (at[7] + w * at[9]))))
    if i < 0:
        return x - x * (s1 + s2)
    return _ATANHI[i] - ((x * (s1 + s2) - _ATANLO[i]) - x)


def atan2(y: float, x: float) -> float:
    """The angle of ``(x, y)``, in [-pi, pi] (prawn's definition; see the module)."""
    if x == 0.0:
        if y > 0.0:
            return _ATANHI[3] + _ATANLO[3]
        if y < 0.0:
            return -(_ATANHI[3] + _ATANLO[3])
        return 0.0
    z = _atan_pos(abs(y) / abs(x))
    if x > 0.0:
        return -z if y < 0.0 else z
    t = _PI - (z - _PI_LO)
    return -t if y < 0.0 else t
