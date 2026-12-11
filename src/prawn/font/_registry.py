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
    _check_name(name, "register.name")
    with _LOCK:
        _FONTS[_key(name)] = font


def _check_name(name: str, path: str) -> None:
    check_font_family(name, path)
    if "," in name or name.strip()[0] in "'\"":
        raise ValidationError("a font name may not contain ',' or start with a quote", path)


def use(font: Font) -> str:
    """Internal (``Canvas.text(font=...)``): the family name that resolves to ``font``.

    Registers ``font`` under its family name if that name is free. If the
    name already resolves to the same font, or to a font parsed from the
    same bytes, nothing changes. A different font under that name is never
    replaced: that raises ``ValidationError`` (path ``font``), since
    replacing it would change how other documents render.
    """
    family = font.family
    try:
        _check_name(family, "font")
    except ValidationError as err:
        raise ValidationError(
            f"cannot use family name {family!r} ({err.message}); register the font under "
            "another name with prawn.font.register(font, name) and pass font=name",
            "font",
        ) from None
    key = _key(family)
    bundled = Font.default() if key in _DEFAULT_NAMES else None
    with _LOCK:
        current = _FONTS.get(key, bundled)
        if current is None:
            _FONTS[key] = font
            return family
    if current is font or current._data == font._data:
        return family
    raise ValidationError(
        f"a different font is already registered as {family!r}; register this one under "
        "its own name with prawn.font.register(font, name) and pass font=name",
        "font",
    )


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
