"""Colors: sRGB, 8 bits per channel, straight (non-premultiplied) alpha.

``Color(r, g, b, a=255)`` takes ints in 0..255. ``Color.from_floats`` takes
floats in [0, 1]. ``Color.parse`` reads CSS color syntax: ``#rgb``,
``#rgba``, ``#rrggbb``, ``#rrggbbaa``, the CSS named colors,
``rgb()``/``rgba()`` and ``transparent``. ``"none"`` is not a color: at the
style level, "no paint" is ``None``.
"""

import math
import numbers
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Self

from prawn._validate import describe
from prawn.errors import ValidationError

__all__ = ["NAMED_COLORS", "Color"]


def _channel_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        hint = " (use Color.from_floats for floats in [0, 1])" if isinstance(value, float) else ""
        raise ValidationError(
            f"expected an int in 0..255, got {describe(value)}{hint}", f"Color.{name}"
        )
    v = int(value)
    if not 0 <= v <= 255:
        raise ValidationError(f"must be in 0..255, got {v}", f"Color.{name}")
    return v


def _unit_to_u8(value: float) -> int:
    # Round half up, deterministically.
    return math.floor(value * 255.0 + 0.5)


@dataclass(frozen=True, slots=True)
class Color:
    """An sRGB color with 8-bit channels and straight alpha. Immutable."""

    r: int
    g: int
    b: int
    a: int = 255

    def __post_init__(self) -> None:
        for name in ("r", "g", "b", "a"):
            object.__setattr__(self, name, _channel_int(getattr(self, name), name))

    @classmethod
    def from_floats(cls, r: float, g: float, b: float, a: float = 1.0) -> Self:
        """Build a color from channel values in [0, 1] (rounded half up to 8 bits)."""
        out: list[int] = []
        for name, v in zip("rgba", (r, g, b, a), strict=True):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValidationError(
                    f"expected a float in [0, 1], got {describe(v)}", f"Color.{name}"
                )
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValidationError(f"must be in [0, 1], got {v!r}", f"Color.{name}")
            out.append(_unit_to_u8(float(v)))
        return cls(*out)

    @classmethod
    def parse(cls, text: str) -> Self:
        """Parse CSS color syntax. Raises ValidationError (path ``Color``) on bad input."""
        if not isinstance(text, str):
            raise ValidationError(f"expected a color string, got {describe(text)}", "Color")
        # CSS syntax is ASCII. Checking first keeps Unicode case folding
        # ("\u212a".lower() == "k") and non-ASCII digits out of the parser.
        s = text.strip(_CSS_WHITESPACE)
        if not s.isascii():
            raise ValidationError(f"unknown color {text!r}", "Color")
        s = s.lower()
        if s.startswith("#"):
            return cls._parse_hex(s, text)
        if s.endswith(")"):
            return cls._parse_functional(s, text)
        named = NAMED_COLORS.get(s)
        if named is not None:
            return cls(named.r, named.g, named.b, named.a)
        if s == "transparent":
            return cls(0, 0, 0, 0)
        if s == "none":
            raise ValidationError("'none' is not a color; use None for no paint", "Color")
        raise ValidationError(f"unknown color {text!r}", "Color")

    @classmethod
    def _parse_hex(cls, s: str, original: str) -> Self:
        digits = s[1:]
        if len(digits) not in (3, 4, 6, 8) or not all(c in "0123456789abcdef" for c in digits):
            raise ValidationError(f"invalid hex color {original!r}", "Color")
        if len(digits) <= 4:
            digits = "".join(c * 2 for c in digits)
        values = [int(digits[i : i + 2], 16) for i in range(0, len(digits), 2)]
        return cls(*values)

    @classmethod
    def _parse_functional(cls, s: str, original: str) -> Self:
        m = _FUNCTIONAL.fullmatch(s)
        if m is None:
            raise ValidationError(f"invalid color {original!r}", "Color")
        body = m.group(2).strip(_CSS_WHITESPACE)
        if "," in body:
            parts = [p.strip(_CSS_WHITESPACE) for p in body.split(",")]
        else:
            main, slash, alpha = body.partition("/")
            parts = main.split()
            if slash:
                parts.append(alpha.strip(_CSS_WHITESPACE))
            elif len(parts) == 4:
                parts = []  # the space syntax needs "/" before alpha
        if len(parts) not in (3, 4) or any(not p for p in parts):
            raise ValidationError(f"invalid color {original!r}", "Color")
        rgb = [_css_channel(p, original) for p in parts[:3]]
        a = _css_alpha(parts[3], original) if len(parts) == 4 else 255
        return cls(*rgb, a)

    def to_hex(self) -> str:
        """``#rrggbb`` when opaque, else ``#rrggbbaa``. Deterministic, lowercase."""
        text = f"#{self.r:02x}{self.g:02x}{self.b:02x}"
        return text if self.a == 255 else f"{text}{self.a:02x}"

    def to_floats(self) -> tuple[float, float, float, float]:
        """(r, g, b, a) as floats in [0, 1] (straight, not premultiplied)."""
        """(r, g, b, a) as floats in [0, 1] (straight, not premultiplied)."""
        return (self.r / 255.0, self.g / 255.0, self.b / 255.0, self.a / 255.0)

    def __str__(self) -> str:
        return self.to_hex()


_CSS_WHITESPACE = " \t\n\r\f"
_FUNCTIONAL = re.compile(r"(rgba?)\((.*)\)", re.DOTALL | re.ASCII)
_NUMBER = re.compile(r"[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)(e[+-]?[0-9]+)?", re.ASCII)


def _css_number(text: str, original: str) -> tuple[float, bool]:
    percent = text.endswith("%")
    body = text[:-1] if percent else text
    if _NUMBER.fullmatch(body) is None:
        raise ValidationError(f"invalid number {text!r} in color {original!r}", "Color")
    value = float(body)
    if not math.isfinite(value):
        raise ValidationError(f"invalid number {text!r} in color {original!r}", "Color")
    return value, percent


def _css_channel(text: str, original: str) -> int:
    value, percent = _css_number(text, original)
    limit = 100.0 if percent else 255.0
    if not 0.0 <= value <= limit:
        raise ValidationError(f"channel {text!r} out of range in color {original!r}", "Color")
    return _unit_to_u8(value / 100.0) if percent else math.floor(value + 0.5)


def _css_alpha(text: str, original: str) -> int:
    value, percent = _css_number(text, original)
    if percent:
        value /= 100.0
    if not 0.0 <= value <= 1.0:
        raise ValidationError(f"alpha {text!r} out of range in color {original!r}", "Color")
    return _unit_to_u8(value)


def _hex_table(table: str) -> dict[str, Color]:
    out: dict[str, Color] = {}
    for line in table.split():
        name, _, value = line.partition("=")
        out[name] = Color(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    return out


# CSS Color Module Level 4, section 6.1 (148 names, including grey/gray variants).
NAMED_COLORS: MappingProxyType[str, Color] = MappingProxyType(
    _hex_table(
        """
        aliceblue=f0f8ff antiquewhite=faebd7 aqua=00ffff aquamarine=7fffd4 azure=f0ffff
        beige=f5f5dc bisque=ffe4c4 black=000000 blanchedalmond=ffebcd blue=0000ff
        blueviolet=8a2be2 brown=a52a2a burlywood=deb887 cadetblue=5f9ea0 chartreuse=7fff00
        chocolate=d2691e coral=ff7f50 cornflowerblue=6495ed cornsilk=fff8dc crimson=dc143c
        cyan=00ffff darkblue=00008b darkcyan=008b8b darkgoldenrod=b8860b darkgray=a9a9a9
        darkgreen=006400 darkgrey=a9a9a9 darkkhaki=bdb76b darkmagenta=8b008b
        darkolivegreen=556b2f darkorange=ff8c00 darkorchid=9932cc darkred=8b0000
        darksalmon=e9967a darkseagreen=8fbc8f darkslateblue=483d8b darkslategray=2f4f4f
        darkslategrey=2f4f4f darkturquoise=00ced1 darkviolet=9400d3 deeppink=ff1493
        deepskyblue=00bfff dimgray=696969 dimgrey=696969 dodgerblue=1e90ff firebrick=b22222
        floralwhite=fffaf0 forestgreen=228b22 fuchsia=ff00ff gainsboro=dcdcdc
        ghostwhite=f8f8ff gold=ffd700 goldenrod=daa520 gray=808080 green=008000
        greenyellow=adff2f grey=808080 honeydew=f0fff0 hotpink=ff69b4 indianred=cd5c5c
        indigo=4b0082 ivory=fffff0 khaki=f0e68c lavender=e6e6fa lavenderblush=fff0f5
        lawngreen=7cfc00 lemonchiffon=fffacd lightblue=add8e6 lightcoral=f08080
        lightcyan=e0ffff lightgoldenrodyellow=fafad2 lightgray=d3d3d3 lightgreen=90ee90
        lightgrey=d3d3d3 lightpink=ffb6c1 lightsalmon=ffa07a lightseagreen=20b2aa
        lightskyblue=87cefa lightslategray=778899 lightslategrey=778899
        lightsteelblue=b0c4de lightyellow=ffffe0 lime=00ff00 limegreen=32cd32 linen=faf0e6
        magenta=ff00ff maroon=800000 mediumaquamarine=66cdaa mediumblue=0000cd
        mediumorchid=ba55d3 mediumpurple=9370db mediumseagreen=3cb371
        mediumslateblue=7b68ee mediumspringgreen=00fa9a mediumturquoise=48d1cc
        mediumvioletred=c71585 midnightblue=191970 mintcream=f5fffa mistyrose=ffe4e1
        moccasin=ffe4b5 navajowhite=ffdead navy=000080 oldlace=fdf5e6 olive=808000
        olivedrab=6b8e23 orange=ffa500 orangered=ff4500 orchid=da70d6 palegoldenrod=eee8aa
        palegreen=98fb98 paleturquoise=afeeee palevioletred=db7093 papayawhip=ffefd5
        peachpuff=ffdab9 peru=cd853f pink=ffc0cb plum=dda0dd powderblue=b0e0e6
        purple=800080 rebeccapurple=663399 red=ff0000 rosybrown=bc8f8f royalblue=4169e1
        saddlebrown=8b4513 salmon=fa8072 sandybrown=f4a460 seagreen=2e8b57 seashell=fff5ee
        sienna=a0522d silver=c0c0c0 skyblue=87ceeb slateblue=6a5acd slategray=708090
        slategrey=708090 snow=fffafa springgreen=00ff7f steelblue=4682b4 tan=d2b48c
        teal=008080 thistle=d8bfd8 tomato=ff6347 turquoise=40e0d0 violet=ee82ee
        wheat=f5deb3 white=ffffff whitesmoke=f5f5f5 yellow=ffff00 yellowgreen=9acd32
        """
    )
)
