"""Internal: validation of text content and font family names."""

import re

from prawn._validate import describe
from prawn.errors import ValidationError
from prawn.limits import Limits

# C0 controls other than tab, LF and CR cannot appear in XML text, nor can
# U+FFFE and U+FFFF (XML 1.0 "Char" production); DEL is rejected as well.
_BAD_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]")
_ANY_CONTROL = re.compile(r"[\x00-\x1f\x7f\ufffe\uffff]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def check_text(value: object, path: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"expected str, got {describe(value)}", path)
    limit = Limits.current().max_text_length
    if len(value) > limit:
        raise ValidationError(
            f"text has {len(value)} characters, more than max_text_length={limit}", path
        )
    if (m := _BAD_CONTROL.search(value)) is not None:
        raise ValidationError(
            f"control character or XML noncharacter {m.group()!r} at index {m.start()}", path
        )
    if (m := _SURROGATE.search(value)) is not None:
        raise ValidationError(f"lone surrogate {m.group()!r} at index {m.start()}", path)
    return value


def check_font_family(value: object, path: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"expected str, got {describe(value)}", path)
    if not value.strip():
        raise ValidationError("font family must not be empty", path)
    if len(value) > 256:
        raise ValidationError(f"font family is longer than 256 characters ({len(value)})", path)
    if (m := _ANY_CONTROL.search(value)) is not None:
        raise ValidationError(
            f"control character or XML noncharacter {m.group()!r} at index {m.start()}", path
        )
    if _SURROGATE.search(value) is not None:
        raise ValidationError("font family contains a lone surrogate", path)
    return value
