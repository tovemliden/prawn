"""Internal: bounds-checked big-endian reads over untrusted font data.

Every read goes through ``Buf``, which raises ``FontError`` (never
``IndexError`` or ``struct.error``) when an offset or length falls outside
the buffer. A ``Buf`` is a window ``[start, end)`` over a shared
``bytes`` object; ``sub`` makes a narrower window without copying, and
``start`` is the window's absolute position, usable as a cache key.
"""

import struct

from prawn.errors import PrawnError

__all__ = ["Buf", "FontError"]


class FontError(PrawnError, ValueError):
    """A font file that is malformed, unsupported, or exceeds ``prawn.Limits``."""


_U16 = struct.Struct(">H")
_I16 = struct.Struct(">h")
_U32 = struct.Struct(">I")
_I32 = struct.Struct(">i")


class Buf:
    """A bounds-checked, read-only window over font bytes."""

    __slots__ = ("data", "end", "name", "start")

    def __init__(self, data: bytes, name: str, start: int = 0, end: int | None = None) -> None:
        self.data = data
        self.name = name
        self.start = start
        self.end = len(data) if end is None else end

    def __len__(self) -> int:
        return self.end - self.start

    def fail(self, message: str) -> FontError:
        return FontError(f"{self.name}: {message}")

    def need(self, off: int, size: int) -> int:
        """Absolute position of ``size`` bytes at relative offset ``off``."""
        if off < 0 or size < 0 or off + size > self.end - self.start:
            raise self.fail(
                f"read of {size} bytes at offset {off} is outside the table "
                f"({self.end - self.start} bytes)"
            )
        return self.start + off

    def sub(self, off: int, length: int | None = None, name: str | None = None) -> Buf:
        """A window starting at ``off`` (to the end, or ``length`` bytes)."""
        if length is None:
            length = self.end - self.start - off
        pos = self.need(off, length)
        return Buf(self.data, name or self.name, pos, pos + length)

    def u8(self, off: int) -> int:
        return self.data[self.need(off, 1)]

    def u16(self, off: int) -> int:
        return _U16.unpack_from(self.data, self.need(off, 2))[0]

    def i16(self, off: int) -> int:
        return _I16.unpack_from(self.data, self.need(off, 2))[0]

    def u32(self, off: int) -> int:
        return _U32.unpack_from(self.data, self.need(off, 4))[0]

    def i32(self, off: int) -> int:
        return _I32.unpack_from(self.data, self.need(off, 4))[0]

    def tag(self, off: int) -> str:
        pos = self.need(off, 4)
        return self.data[pos : pos + 4].decode("latin-1")

    def raw(self, off: int, size: int) -> bytes:
        pos = self.need(off, size)
        return self.data[pos : pos + size]

    def u16s(self, off: int, count: int) -> tuple[int, ...]:
        pos = self.need(off, 2 * count)
        return struct.unpack_from(f">{count}H", self.data, pos)

    def i16s(self, off: int, count: int) -> tuple[int, ...]:
        pos = self.need(off, 2 * count)
        return struct.unpack_from(f">{count}h", self.data, pos)

    def u32s(self, off: int, count: int) -> tuple[int, ...]:
        pos = self.need(off, 4 * count)
        return struct.unpack_from(f">{count}I", self.data, pos)

    def unpack(self, fmt: struct.Struct, off: int) -> tuple[int, ...]:
        return fmt.unpack_from(self.data, self.need(off, fmt.size))
