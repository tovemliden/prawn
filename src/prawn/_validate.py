"""Internal validation helpers shared by the model modules.

Validators raise ``ValidationError`` with a path relative to the object
being built: a field name such as ``"width"`` or ``"dash[1]"``. Public
constructors wrap their checks in ``validating("ClassName")``, which roots
the path at the class name. ``reroot`` swaps that root for a longer prefix
when one model object is built inside another (or inside the Canvas).
"""

import math
import numbers
from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum

from prawn.errors import ValidationError


def join(prefix: str, path: str) -> str:
    if not path:
        return prefix
    if not prefix:
        return path
    if path.startswith("["):
        return prefix + path
    return f"{prefix}.{path}"


def reroot(err: ValidationError, prefix: str) -> ValidationError:
    """Replace the root of ``err.path`` (up to the first ``.`` or ``[``) with ``prefix``."""
    path = err.path
    cut = len(path)
    for sep in ".[":
        i = path.find(sep)
        if i != -1:
            cut = min(cut, i)
    rest = path[cut:].removeprefix(".")
    return ValidationError(err.message, join(prefix, rest))


def prefixed(err: ValidationError, prefix: str) -> ValidationError:
    return ValidationError(err.message, join(prefix, err.path))


@contextmanager
def validating(root: str) -> Generator[None]:
    """Prefix the path of any ValidationError raised inside with ``root``."""
    try:
        yield
    except ValidationError as err:
        raise prefixed(err, root) from None


def describe(value: object) -> str:
    text = repr(value)
    if len(text) > 60:
        text = text[:57] + "..."
    return f"{type(value).__name__} {text}" if not isinstance(value, (int, float)) else text


def number(value: object, path: str) -> float:
    """A finite float. Accepts int, float and other ``numbers.Real``; rejects bool."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValidationError(f"expected a number, got {describe(value)}", path)
    try:
        f = float(value)
    except OverflowError:
        raise ValidationError(f"number out of range, got {value!r}", path) from None
    if not math.isfinite(f):
        raise ValidationError(f"must be finite, got {f!r}", path)
    return f


def non_negative(value: object, path: str) -> float:
    f = number(value, path)
    if f < 0:
        raise ValidationError(f"must be >= 0, got {f!r}", path)
    return f + 0.0  # normalizes -0.0 to 0.0


def positive(value: object, path: str) -> float:
    f = number(value, path)
    if f <= 0:
        raise ValidationError(f"must be > 0, got {f!r}", path)
    return f


def unit_interval(value: object, path: str) -> float:
    f = number(value, path)
    if not 0.0 <= f <= 1.0:
        raise ValidationError(f"must be in [0, 1], got {f!r}", path)
    return f + 0.0


def member[E: StrEnum](cls: type[E], value: object, path: str) -> E:
    if isinstance(value, cls):
        return value
    if isinstance(value, str):
        try:
            return cls(value)
        except ValueError:
            pass
    choices = ", ".join(repr(m.value) for m in cls)
    raise ValidationError(f"must be one of {choices}, got {describe(value)}", path)


def instance[T](cls: type[T], value: object, path: str) -> T:
    if not isinstance(value, cls):
        raise ValidationError(f"expected {cls.__name__}, got {describe(value)}", path)
    return value
