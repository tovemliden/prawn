"""``prawn.Image``: an RGBA8 premultiplied pixel buffer (DESIGN.md 6).

Pixels are stored row-major, tightly packed (stride ``4 * width``), as
sRGB-encoded RGBA8 with **premultiplied** alpha: each color channel is
already multiplied by alpha, so ``c <= a`` for every valid pixel.

Conversions between straight and premultiplied alpha round to nearest
(there are no ties):

* premultiply: ``p = (c * a + 127) // 255``
* unpremultiply: ``c = min(255, (p * 255 + a // 2) // a)``, and 0 when ``a == 0``

Every valid premultiplied pixel survives unpremultiply-then-premultiply
unchanged, so an Image written as PNG (straight alpha) decodes to the
identical Image.
"""

import os
from collections.abc import Buffer
from typing import Self

from prawn._validate import describe
from prawn.color import Color
from prawn.errors import ValidationError
from prawn.limits import Limits

__all__ = ["Image", "premultiply", "unpremultiply"]


def premultiply(straight: Buffer) -> bytearray:
    """Premultiply straight-alpha RGBA8 bytes (rounded to nearest)."""
    out = bytearray(straight)
    alphas = out[3::4]
    if alphas.count(255) == len(alphas):
        return out
    for i in range(0, len(out), 4):
        a = out[i + 3]
        if a == 255:
            continue
        if a == 0:
            out[i] = out[i + 1] = out[i + 2] = 0
            continue
        out[i] = (out[i] * a + 127) // 255
        out[i + 1] = (out[i + 1] * a + 127) // 255
        out[i + 2] = (out[i + 2] * a + 127) // 255
    return out


def unpremultiply(premultiplied: Buffer) -> bytearray:
    """Straight-alpha RGBA8 from premultiplied bytes (rounded to nearest, clamped)."""
    out = bytearray(premultiplied)
    alphas = out[3::4]
    if alphas.count(255) == len(alphas):
        return out
    for i in range(0, len(out), 4):
        a = out[i + 3]
        if a == 255:
            continue
        if a == 0:
            out[i] = out[i + 1] = out[i + 2] = 0
            continue
        half = a // 2
        out[i] = min(255, (out[i] * 255 + half) // a)
        out[i + 1] = min(255, (out[i + 1] * 255 + half) // a)
        out[i + 2] = min(255, (out[i + 2] * 255 + half) // a)
    return out


def _dimension(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"expected an int >= 1, got {describe(value)}", f"Image.{name}")
    if value < 1:
        raise ValidationError(f"must be >= 1, got {value}", f"Image.{name}")
    return value


def check_image_size(width: int, height: int, path: str = "Image") -> None:
    """Raise ValidationError if width * height exceeds ``Limits.max_image_pixels``."""
    limit = Limits.current().max_image_pixels
    if width * height > limit:
        raise ValidationError(
            f"{width} x {height} pixels exceeds Limits.max_image_pixels ({limit})", path
        )


class Image:
    """A ``width`` x ``height`` RGBA8 image with premultiplied alpha.

    ``data`` is the live ``bytearray`` (row-major, stride ``4 * width``).
    The image exports it through the buffer protocol as a writable
    ``(height, width, 4)`` array of unsigned bytes, so
    ``numpy.asarray(image)`` and ``memoryview(image)`` share its memory.
    A new image is fully transparent. ``data``, if given, is copied and
    must hold ``4 * width * height`` bytes of premultiplied RGBA8.
    """

    __slots__ = ("_data", "_height", "_width")

    def __init__(self, width: int, height: int, data: Buffer | None = None) -> None:
        w = _dimension(width, "width")
        h = _dimension(height, "height")
        check_image_size(w, h)
        if data is None:
            buf = bytearray(4 * w * h)
        else:
            if not isinstance(data, Buffer) or isinstance(data, str):
                raise ValidationError(
                    f"expected a bytes-like object, got {describe(data)}", "Image.data"
                )
            buf = bytearray(memoryview(data).cast("B"))
            if len(buf) != 4 * w * h:
                raise ValidationError(
                    f"expected {4 * w * h} bytes for {w} x {h} RGBA8, got {len(buf)}",
                    "Image.data",
                )
        self._width = w
        self._height = h
        self._data = buf

    @classmethod
    def _adopt(cls, width: int, height: int, data: bytearray) -> Image:
        """An image that takes ``data`` over without copying it (internal).

        For backends that render straight into a new image's memory
        (``render_image``, DESIGN.md 7.1): the caller hands over a
        bytearray of exactly ``4 * width * height`` bytes that nothing
        else refers to.
        """
        w = _dimension(width, "width")
        h = _dimension(height, "height")
        check_image_size(w, h)
        if type(data) is not bytearray:
            raise ValidationError(f"expected a bytearray, got {describe(data)}", "Image.data")
        if len(data) != 4 * w * h:
            raise ValidationError(
                f"expected {4 * w * h} bytes for {w} x {h} RGBA8, got {len(data)}", "Image.data"
            )
        image = cls.__new__(cls)
        image._width = w
        image._height = h
        image._data = data
        return image

    # --- shape and raw access ---

    @property
    def width(self) -> int:
        """Width in pixels."""
        """Width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Height in pixels."""
        """Height in pixels."""
        return self._height

    @property
    def stride(self) -> int:
        """Bytes per row: ``4 * width``."""
        return 4 * self._width

    @property
    def data(self) -> bytearray:
        """The pixel buffer itself (premultiplied RGBA8), not a copy."""
        return self._data

    def __buffer__(self, flags: int, /) -> memoryview:
        return memoryview(self._data).cast("B", (self._height, self._width, 4))

    def _offset(self, x: int, y: int) -> int:
        if not (0 <= x < self._width and 0 <= y < self._height):
            raise IndexError(f"pixel ({x}, {y}) outside {self._width} x {self._height} image")
        return 4 * (y * self._width + x)

    def premultiplied_pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        """The stored (premultiplied) RGBA8 of pixel (x, y)."""
        i = self._offset(x, y)
        d = self._data
        return d[i], d[i + 1], d[i + 2], d[i + 3]

    def pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        """The straight (unpremultiplied) RGBA8 of pixel (x, y)."""
        i = self._offset(x, y)
        r, g, b, a = unpremultiply(self._data[i : i + 4])
        return r, g, b, a

    # --- whole-image operations ---

    def fill(self, color: Color | str) -> None:
        """Set every pixel to ``color`` (a Color or CSS color string)."""
        if isinstance(color, str):
            color = Color.parse(color)
        elif not isinstance(color, Color):
            raise ValidationError(f"expected a Color or str, got {describe(color)}", "color")
        px = premultiply(bytes((color.r, color.g, color.b, color.a)))
        self._data[:] = bytes(px) * (self._width * self._height)

    def clear(self) -> None:
        """Make every pixel transparent (all zero)."""
        self._data[:] = bytes(len(self._data))

    def copy(self) -> Image:
        """An independent copy with its own pixel buffer."""
        """An independent copy with its own pixel buffer."""
        return Image(self._width, self._height, self._data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Image):
            return NotImplemented
        return (
            self._width == other._width
            and self._height == other._height
            and self._data == other._data
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"Image({self._width}x{self._height})"

    # --- file formats ---

    def to_png(self, *, compression: int = 6) -> bytes:
        """Encode as an 8-bit RGBA PNG (straight alpha). Deterministic output."""
        from prawn.raster import png

        return png.encode(self._width, self._height, unpremultiply(self._data), compression)

    def save_png(self, path: str | os.PathLike[str], *, compression: int = 6) -> None:
        """Write ``to_png()`` to a file."""
        data = self.to_png(compression=compression)
        with open(path, "wb") as f:
            f.write(data)

    @classmethod
    def from_png(cls, data: Buffer) -> Self:
        """Decode a PNG file's bytes (untrusted input: checked, bounded by Limits).

        Raises ``ImageDecodeError`` for malformed or unsupported files.
        """
        from prawn.raster import png

        w, h, rgba = png.decode(data)
        img = cls.__new__(cls)
        img._width = w
        img._height = h
        img._data = premultiply(rgba)
        return img

    def to_ppm(self) -> bytes:
        """Binary PPM (P6). PPM has no alpha: the premultiplied color channels
        are written, i.e. the image composited over black."""
        rgb = bytearray(3 * self._width * self._height)
        rgb[0::3] = self._data[0::4]
        rgb[1::3] = self._data[1::4]
        rgb[2::3] = self._data[2::4]
        return f"P6\n{self._width} {self._height}\n255\n".encode("ascii") + bytes(rgb)

    def save_ppm(self, path: str | os.PathLike[str]) -> None:
        """Write ``to_ppm()`` to a file."""
        data = self.to_ppm()
        with open(path, "wb") as f:
            f.write(data)
