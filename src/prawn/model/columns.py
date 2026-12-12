"""Internal: columnar input conversion and vectorized validation for batches.

A column is stored as a read-only float64 ``memoryview`` over a private
``bytes`` object, so the model stays immutable even through
``memoryview.obj``. Inputs may be scalars (broadcast), sequences of numbers
or any buffer-protocol object (array.array, memoryview, NumPy arrays) with a
float or integer format, in any memory layout (strided, reversed, or with an
explicit native byte order such as NumPy's ``'<d'``). Validation runs over
whole columns at C speed; no per-item Python objects are kept.
"""

import array
import math
import numbers
import struct
import sys
from collections.abc import Sequence

from prawn._validate import describe, number
from prawn.color import Color
from prawn.errors import ValidationError
from prawn.limits import Limits
from prawn.model.style import to_color

_FLOAT_CODES = frozenset("efd")
_INT_CODES = frozenset("bBhHiIlLqQnN")
_NATIVE_PREFIXES = frozenset({"@", "="} | ({"<"} if sys.byteorder == "little" else {">", "!"}))

type RawColumn = float | memoryview


def _native_code(mv: memoryview, path: str) -> str:
    fmt = mv.format
    if len(fmt) == 2 and fmt[0] in _NATIVE_PREFIXES:
        code = fmt[1]
        if code not in _FLOAT_CODES | _INT_CODES or struct.calcsize(code) != mv.itemsize:
            raise ValidationError(f"unsupported buffer format {fmt!r}", path)
        return code
    if fmt not in _FLOAT_CODES | _INT_CODES:
        raise ValidationError(
            f"unsupported buffer format {fmt!r} (need a float or int format)", path
        )
    return fmt


def _flat(mv: memoryview, code: str) -> memoryview:
    """A 1-D, C-contiguous view of ``mv`` with the plain format ``code`` (copies if strided)."""
    if mv.ndim == 1 and mv.format == code and mv.c_contiguous:
        return mv
    if mv.nbytes == 0:  # memoryview cannot cast views with a zero in the shape
        return memoryview(b"").cast(code)  # type: ignore
    if mv.c_contiguous:
        return mv.cast("B").cast(code)  # type: ignore
    return memoryview(mv.tobytes()).cast(code)  # type: ignore


def _check_column_shape(mv: memoryview, path: str) -> None:
    if mv.ndim > 1 and sum(1 for d in mv.shape or () if d != 1) > 1:
        raise ValidationError(
            f"expected a 1-D column, got a buffer of shape {tuple(mv.shape or ())}", path
        )


def _float64_bytes(mv: memoryview, path: str) -> bytes:
    """Convert any numeric buffer to packed native float64 bytes (one copy for float64)."""
    code = _native_code(mv, path)
    flat = _flat(mv, code)
    if code == "d":
        return flat.tobytes()
    return array.array("d", flat).tobytes()


def _float64_view(data: bytes) -> memoryview:
    return memoryview(data).cast("d")


def first_bad(values: Sequence[float], ok: object) -> int:
    """Index of the first value for which ``ok(value)`` is false (slow path, errors only)."""
    for i, v in enumerate(values):
        if not ok(v):  # type: ignore
            return i
    return -1


def check_finite(arr: Sequence[float], path: str) -> None:
    """Vectorized: NaN and inf propagate through a sum, so a finite sum means all finite.

    A non-finite sum can also come from overflow of finite values; only then
    is the column scanned item by item.
    """
    if math.isfinite(sum(arr)):
        return
    i = first_bad(arr, math.isfinite)
    if i >= 0:
        raise ValidationError(f"must be finite, got {arr[i]!r}", f"{path}[{i}]")


def check_non_negative(arr: Sequence[float], path: str) -> None:
    if arr and min(arr) < 0:
        i = first_bad(arr, lambda v: v >= 0)
        raise ValidationError(f"must be >= 0, got {arr[i]!r}", f"{path}[{i}]")


def _reject_bools(seq: Sequence[object], path: str) -> None:
    if bool in set(map(type, seq)):
        raise ValidationError("contains a bool; expected numbers", path)


def to_column(value: object, path: str, *, non_negative: bool = False) -> RawColumn:
    """A scalar (validated float) or a validated float64 view over fresh private bytes."""
    if isinstance(value, bool):
        raise ValidationError(f"expected a number or a column, got bool {value!r}", path)
    if type(value) is float or type(value) is int or isinstance(value, numbers.Real):
        f = number(value, path)
        if non_negative and f < 0:
            raise ValidationError(f"must be >= 0, got {f!r}", path)
        return f
    if isinstance(value, str):
        raise ValidationError(f"expected a number or a column, got str {value!r}", path)
    try:
        mv = memoryview(value)  # type: ignore
    except TypeError:
        mv = None
    if mv is not None:
        if mv.ndim == 0:
            scalar = struct.unpack(_native_code(mv, path), mv.tobytes())[0]
            return to_column(scalar, path, non_negative=non_negative)
        _check_column_shape(mv, path)
        arr = _float64_view(_float64_bytes(mv, path))
    elif isinstance(value, Sequence):
        _reject_bools(value, path)
        try:
            arr = _float64_view(array.array("d", value).tobytes())
        except (TypeError, OverflowError) as err:
            raise ValidationError(f"expected numbers: {err}", path) from None
    else:
        raise ValidationError(
            f"expected a number, a sequence of numbers or a buffer, got {describe(value)}", path
        )
    check_finite(arr, path)
    if non_negative:
        check_non_negative(arr, path)
    return arr


def broadcast(
    columns: dict[str, RawColumn], default_n: int = 1
) -> tuple[int, dict[str, memoryview]]:
    """Check that all columns agree in length, expand scalars, return read-only views.

    N is the length of the non-scalar columns, or ``default_n`` if all are scalars.
    """
    n: int | None = None
    source = ""
    for name, col in columns.items():
        if not isinstance(col, memoryview):
            continue
        if n is None:
            n, source = len(col), name
        elif len(col) != n:
            raise ValidationError(
                f"has length {len(col)}, expected {n} (the length of {source})", name
            )
    if n is None:
        n = default_n
    limit = Limits.current().max_batch_length
    if n > limit:
        raise ValidationError(f"batch has {n} items, more than max_batch_length={limit}")
    out: dict[str, memoryview] = {}
    for name, col in columns.items():
        out[name] = col if isinstance(col, memoryview) else _float64_view(struct.pack("d", col) * n)
    return n, out


def to_points(value: memoryview, path: str) -> memoryview:
    """An (N, 2) numeric buffer as a validated, flat float64 view of 2N values."""
    shape = tuple(value.shape or ())
    if len(shape) != 2 or shape[1] != 2:
        raise ValidationError(f"expected a buffer of shape (N, 2), got shape {shape}", path)
    arr = _float64_view(_float64_bytes(value, path))
    check_finite(arr, path)
    return arr


def to_counts(value: object, path: str) -> memoryview:
    """A read-only int64 column of non-negative counts."""
    try:
        mv = memoryview(value)  # type: ignore
    except TypeError:
        mv = None
    try:
        if mv is not None:
            code = _native_code(mv, path)
            if code not in _INT_CODES:
                raise ValidationError(f"expected integers, got buffer format {mv.format!r}", path)
            _check_column_shape(mv, path)
            arr = array.array("q", _flat(mv, code))
        elif isinstance(value, Sequence) and not isinstance(value, str):
            _reject_bools(value, path)
            arr = array.array("q", value)
        else:
            raise ValidationError(
                f"expected a sequence of ints or a buffer, got {describe(value)}", path
            )
    except (TypeError, OverflowError) as err:
        raise ValidationError(f"expected integers in the int64 range: {err}", path) from None
    if arr and min(arr) < 0:
        i = first_bad(arr, lambda v: v >= 0)
        raise ValidationError(f"must be >= 0, got {arr[i]}", f"{path}[{i}]")
    return memoryview(arr.tobytes()).cast("q")


def to_colors(value: object, n: int, path: str) -> bytes | None:
    """Per-item RGBA8 colors: 4*n bytes from a uint8 buffer or n Colors / color strings."""
    if value is None:
        return None
    if isinstance(value, str):
        raise ValidationError("expected per-item colors, got a single color string", path)
    try:
        mv = memoryview(value)  # type: ignore
    except TypeError:
        mv = None
    if mv is not None:
        if mv.format not in ("B", "@B", "=B", "<B", ">B", "c"):
            raise ValidationError(
                f"expected uint8 RGBA data, got buffer format {mv.format!r}", path
            )
        if mv.nbytes != 4 * n:
            raise ValidationError(
                f"expected {4 * n} bytes (4 per item for {n} items), got {mv.nbytes}", path
            )
        return mv.tobytes()  # C order, whatever the strides
    if isinstance(value, Sequence):
        if len(value) != n:
            raise ValidationError(f"expected {n} colors, got {len(value)}", path)
        out = bytearray()
        for i, c in enumerate(value):
            col = c if isinstance(c, Color) else to_color(c, f"{path}[{i}]")
            out += bytes((col.r, col.g, col.b, col.a))
        return bytes(out)
    raise ValidationError(
        f"expected a uint8 buffer or a sequence of colors, got {describe(value)}", path
    )
