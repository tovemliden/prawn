"""Internal: the font registry that resolves ``Text.font_family`` strings.

Names are matched case-insensitively with surrounding whitespace ignored.
A CSS-style list (``"'My Font', sans-serif"``) resolves to its first
registered entry. The bundled font is registered under its family name
(``Noto Sans``) and under the generic ``sans-serif``, the default
``font_family`` of ``Text`` nodes; it is loaded on first use. There is no
system font lookup (DESIGN.md 4.6).
"""

import threading

from prawn._validate import describe
from prawn.errors import ValidationError
from prawn.font._binary import FontError
from prawn.font._font import Font
from prawn.model.text import check_font_family

__all__ = ["get", "register"]

_DEFAULT_NAMES = ("noto sans", "sans-serif")
_LOCK = threading.Lock()
_FONTS: dict[str, Font] = {}  # guarded by _LOCK; bundled names resolve lazily


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def register(font: Font, name: str | None = None) -> None:
    """Make ``font`` available to text nodes as ``name`` (default: its family).

    Registering a name again replaces the earlier font.
    """
    if not isinstance(font, Font):
        raise ValidationError(f"expected a Font, got {describe(font)}", "register.font")
    if name is None:
        name = font.family
    check_font_family(name, "register.name")
    if "," in name or name.strip()[0] in "'\"":
        raise ValidationError(
            "a font name may not contain ',' or start with a quote", "register.name"
        )
    with _LOCK:
        _FONTS[_key(name)] = font


def _lookup(name: str) -> Font | None:
    key = _key(name)
    with _LOCK:
        font = _FONTS.get(key)
    if font is None and key in _DEFAULT_NAMES:
        return Font.default()
    return font


def get(name: str) -> Font:
    """The registered font for a family name or CSS-style family list.

    Raises ``FontError`` if no entry of the list is registered.
    """
    if not isinstance(name, str):
        raise ValidationError(f"expected str, got {describe(name)}", "get.name")
    tried = []
    for part in name.split(","):
        part = part.strip()
        if len(part) >= 2 and part[0] == part[-1] and part[0] in "'\"":
            part = part[1:-1].strip()
        if not part:
            continue
        font = _lookup(part)
        if font is not None:
            return font
        tried.append(part)
    with _LOCK:
        known = sorted({*_FONTS, *_DEFAULT_NAMES})
    listed = ", ".join(known[:20]) + (f" and {len(known) - 20} more" if len(known) > 20 else "")
    raise FontError(
        f"no font registered for {', '.join(map(repr, tried)) or repr(name)}; "
        f"registered: {listed} (use prawn.font.register)"
    )
