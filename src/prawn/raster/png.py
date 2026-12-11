"""PNG encoding and decoding with the standard library only (zlib + struct).

``encode`` writes 8-bit RGBA, non-interlaced, with a deterministic choice
of filter per row (None, Sub or Up, whichever leaves the most zero bytes).

``decode`` reads PNG files from untrusted sources. It supports what prawn
writes and what common tools write: color types gray, RGB, palette, gray +
alpha and RGBA; bit depths 1, 2, 4 and 8 for gray and palette, 8 and 16
for the others; all five filter types; ``tRNS`` transparency; any number
of ``IDAT`` chunks. Interlaced (Adam7) files are rejected. Everything is
checked: the signature, chunk lengths and CRCs, chunk order, ``IHDR``
fields, palette indices, filter types and the exact amount of image data.
The image size is bounded by ``Limits.max_image_pixels`` before anything
is decompressed, and decompression stops after the expected number of
bytes, so a zlib bomb costs nothing. Every failure raises
``ImageDecodeError``.

The result is straight-alpha RGBA8; ``Image.from_png`` premultiplies it.
"""

import struct
import zlib
from collections.abc import Buffer
from itertools import accumulate

from prawn._validate import describe
from prawn.errors import ImageDecodeError, ValidationError
from prawn.limits import Limits

__all__ = ["SIGNATURE", "add_bytes", "decode", "encode", "sub_bytes"]

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_CHUNK = 2**31 - 1  # the PNG spec's limit on chunk lengths and dimensions
_IHDR = struct.Struct(">IIBBBBB")
# color type -> (channels, allowed bit depths)
_COLOR_TYPES = {
    0: (1, (1, 2, 4, 8, 16)),
    2: (3, (8, 16)),
    3: (1, (1, 2, 4, 8)),
    4: (2, (8, 16)),
    6: (4, (8, 16)),
}


# --- byte-parallel arithmetic (SWAR on Python ints) ---
#
# Filters add or subtract bytes modulo 256. Doing that for a whole row at
# once on big ints keeps the Up and Sub filters out of per-byte Python
# loops: clear the top bit of every byte so no carry or borrow crosses a
# byte boundary, then fix the top bits with an xor.


def _masks(n: int) -> tuple[int, int]:
    high = int.from_bytes(b"\x80" * n, "big")
    return high, high ^ int.from_bytes(b"\xff" * n, "big")


def add_bytes(a: Buffer, b: Buffer) -> bytes:
    """Bytewise ``(a[i] + b[i]) % 256`` of two equal-length byte strings."""
    n = len(memoryview(a))
    high, low = _masks(n)
    x = int.from_bytes(a, "big")
    y = int.from_bytes(b, "big")
    return (((x & low) + (y & low)) ^ ((x ^ y) & high)).to_bytes(n, "big")


def sub_bytes(a: Buffer, b: Buffer) -> bytes:
    """Bytewise ``(a[i] - b[i]) % 256`` of two equal-length byte strings."""
    n = len(memoryview(a))
    high, low = _masks(n)
    x = int.from_bytes(a, "big")
    y = int.from_bytes(b, "big")
    return (((x | high) - (y & low)) ^ ((x ^ y ^ high) & high)).to_bytes(n, "big")


# --- encoding ---


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def encode(width: int, height: int, rgba: Buffer, compression: int = 6) -> bytes:
    """Encode straight-alpha RGBA8 pixels as a PNG file.

    ``compression`` is the zlib level, 0 (none, fastest) to 9 (smallest).
    The output depends only on the arguments.
    """
    if isinstance(compression, bool) or not isinstance(compression, int):
        raise ValidationError(f"expected an int 0..9, got {describe(compression)}", "compression")
    if not 0 <= compression <= 9:
        raise ValidationError(f"must be in 0..9, got {compression}", "compression")
    data = memoryview(rgba).cast("B")
    stride = 4 * width
    if width < 1 or height < 1 or len(data) != stride * height:
        raise ValidationError(
            f"{len(data)} bytes do not make a {width} x {height} RGBA8 image", "rgba"
        )
    z = zlib.compressobj(compression)
    parts = []
    prev = bytes(stride)
    for y in range(height):
        row = bytes(data[y * stride : (y + 1) * stride])
        up = sub_bytes(row, prev)
        sub = row[:4] + sub_bytes(row[4:], row[:-4])
        # The filter that leaves the most zero bytes (ties: None, then Sub).
        best = max(
            ((row.count(0), 0, row), (sub.count(0), 1, sub), (up.count(0), 2, up)),
            key=lambda t: (t[0], -t[1]),
        )
        parts.append(z.compress(bytes((best[1],)) + best[2]))
        prev = row
    parts.append(z.flush())
    header = _IHDR.pack(width, height, 8, 6, 0, 0, 0)
    return b"".join(
        (SIGNATURE, _chunk(b"IHDR", header), _chunk(b"IDAT", b"".join(parts)), _chunk(b"IEND", b""))
    )


# --- decoding ---


def _fail(message: str) -> ImageDecodeError:
    return ImageDecodeError(f"PNG: {message}")


def _chunks(mv: memoryview) -> list[tuple[bytes, memoryview]]:
    if len(mv) < 8 or bytes(mv[:8]) != SIGNATURE:
        raise _fail("not a PNG file (bad signature)")
    out = []
    pos = 8
    end = len(mv)
    while True:
        if pos + 8 > end:
            raise _fail("truncated chunk header (missing IEND?)")
        (length,) = struct.unpack_from(">I", mv, pos)
        kind = bytes(mv[pos + 4 : pos + 8])
        if length > _MAX_CHUNK:
            raise _fail(f"chunk length {length} too large")
        if not all(65 <= c <= 90 or 97 <= c <= 122 for c in kind):
            raise _fail(f"bad chunk type {kind!r}")
        if pos + 12 + length > end:
            raise _fail(f"truncated {kind.decode('ascii')} chunk")
        body = mv[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack_from(">I", mv, pos + 8 + length)
        if zlib.crc32(body, zlib.crc32(kind)) != crc:
            raise _fail(f"CRC mismatch in {kind.decode('ascii')} chunk")
        out.append((kind, body))
        pos += 12 + length
        if kind == b"IEND":
            break
    if pos != end:
        raise _fail("data after IEND")
    return out


def _unfilter(raw: bytes, height: int, row_bytes: int, bpp: int) -> bytearray:
    out = bytearray(height * row_bytes)
    prev = bytes(row_bytes)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        line = raw[pos + 1 : pos + 1 + row_bytes]
        pos += 1 + row_bytes
        if ftype == 0:
            row = bytes(line)
        elif ftype == 1:  # Sub: running sum per channel, in C via accumulate
            buf = bytearray(line)
            for c in range(bpp):
                buf[c::bpp] = bytes(map((255).__and__, accumulate(line[c::bpp])))
            row = bytes(buf)
        elif ftype == 2:  # Up
            row = add_bytes(line, prev)
        elif ftype == 3:  # Average
            buf = bytearray(line)
            for i in range(row_bytes):
                left = buf[i - bpp] if i >= bpp else 0
                buf[i] = (buf[i] + ((left + prev[i]) >> 1)) & 255
            row = bytes(buf)
        elif ftype == 4:  # Paeth
            buf = bytearray(line)
            for i in range(row_bytes):
                a = buf[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                buf[i] = (buf[i] + pred) & 255
            row = bytes(buf)
        else:
            raise _fail(f"bad filter type {ftype} in row {y}")
        out[y * row_bytes : (y + 1) * row_bytes] = row
        prev = row
    return out


def _unpack_bits(data: bytearray, width: int, height: int, depth: int, row_bytes: int) -> bytearray:
    """Sample values (one byte each) from rows of 1-, 2- or 4-bit samples."""
    per_byte = 8 // depth
    mask = (1 << depth) - 1
    tables = [
        bytes((v >> (8 - depth * (k + 1))) & mask for v in range(256)) for k in range(per_byte)
    ]
    out = bytearray(width * height)
    for y in range(height):
        row = data[y * row_bytes : (y + 1) * row_bytes]
        vals = bytearray(len(row) * per_byte)
        for k, table in enumerate(tables):
            vals[k::per_byte] = row.translate(table)
        out[y * width : (y + 1) * width] = vals[:width]
    return out


def decode(data: Buffer) -> tuple[int, int, bytearray]:
    """Decode a PNG file to ``(width, height, rgba)`` with straight-alpha RGBA8 pixels."""
    try:
        mv = memoryview(data).cast("B")
    except TypeError:
        raise ImageDecodeError(f"PNG: expected bytes, got {describe(data)}") from None
    chunks = _chunks(mv)
    if chunks[0][0] != b"IHDR" or len(chunks[0][1]) != _IHDR.size:
        raise _fail("the first chunk must be a 13-byte IHDR")
    width, height, depth, ctype, comp, filt, interlace = _IHDR.unpack(chunks[0][1])
    if not (1 <= width <= _MAX_CHUNK and 1 <= height <= _MAX_CHUNK):
        raise _fail(f"bad size {width} x {height}")
    if ctype not in _COLOR_TYPES:
        raise _fail(f"bad color type {ctype}")
    channels, depths = _COLOR_TYPES[ctype]
    if depth not in depths:
        raise _fail(f"bad bit depth {depth} for color type {ctype}")
    if comp != 0 or filt != 0:
        raise _fail("unknown compression or filter method")
    if interlace != 0:
        raise _fail("interlaced PNG files are not supported")
    limit = Limits.current().max_image_pixels
    if width * height > limit:
        raise _fail(f"{width} x {height} pixels exceeds Limits.max_image_pixels ({limit})")

    palette: bytes | None = None
    trns: bytes | None = None
    idat: list[memoryview] = []
    for kind, body in chunks[1:]:
        if kind == b"IHDR":
            raise _fail("duplicate IHDR")
        if kind == b"PLTE":
            if palette is not None or idat or len(body) % 3 or not 3 <= len(body) <= 768:
                raise _fail("bad PLTE chunk")
            palette = bytes(body)
        elif kind == b"tRNS":
            trns = bytes(body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            pass
        elif not kind[0] & 0x20:  # uppercase first letter: critical
            raise _fail(f"unknown critical chunk {kind.decode('ascii')}")
    if not idat:
        raise _fail("no IDAT chunk")
    if ctype == 3 and palette is None:
        raise _fail("palette image without PLTE")

    bits_pp = channels * depth
    row_bytes = (width * bits_pp + 7) // 8
    expected = height * (row_bytes + 1)
    dz = zlib.decompressobj()
    raw = bytearray()
    try:
        for part in idat:
            raw += dz.decompress(part, expected + 1 - len(raw))
            if len(raw) > expected:
                break
        if len(raw) <= expected:
            raw += dz.flush()
    except zlib.error as err:
        raise _fail(f"corrupt image data ({err})") from None
    if len(raw) != expected:
        raise _fail(f"image data has {len(raw)} bytes, expected {expected}")
    pixels = _unfilter(bytes(raw), height, row_bytes, max(1, bits_pp // 8))
    return width, height, _to_rgba(pixels, width, height, ctype, depth, row_bytes, palette, trns)


def _to_rgba(
    px: bytearray,
    width: int,
    height: int,
    ctype: int,
    depth: int,
    row_bytes: int,
    palette: bytes | None,
    trns: bytes | None,
) -> bytearray:
    n = width * height
    if depth < 8:
        px = _unpack_bits(px, width, height, depth, row_bytes)
    # A tRNS color key (gray or RGB) is matched on the samples before any reduction.
    keyed: bytearray | None = None
    if trns is not None and ctype in (0, 2):
        nsamp = 1 if ctype == 0 else 3
        if len(trns) != 2 * nsamp:
            raise _fail("bad tRNS chunk")
        values = struct.unpack(f">{nsamp}H", trns)
        if depth == 16:
            key: bytes | None = trns
        elif all(v < 1 << depth for v in values):
            key = bytes(values)
        else:
            key = None  # out of range: matches nothing
        if key is not None:
            size = len(key)
            keyed = bytearray(px[i : i + size] == key for i in range(0, len(px), size))
    if depth == 16:
        px = px[0::2]  # the high byte of each sample
    elif depth < 8 and ctype == 0:
        scale = 255 // ((1 << depth) - 1)
        px = px.translate(bytes(min(255, v * scale) for v in range(256)))
    out = bytearray(4 * n)
    if ctype == 6:
        out[:] = px
    elif ctype == 2:
        out[0::4] = px[0::3]
        out[1::4] = px[1::3]
        out[2::4] = px[2::3]
        out[3::4] = b"\xff" * n
    elif ctype in (0, 4):
        gray = px[0::2] if ctype == 4 else px
        out[0::4] = gray
        out[1::4] = gray
        out[2::4] = gray
        out[3::4] = px[1::2] if ctype == 4 else b"\xff" * n
    else:  # palette
        if palette is None:  # pragma: no cover - checked by decode
            raise _fail("palette image without PLTE")
        entries = len(palette) // 3
        if max(px) >= entries:
            raise _fail("palette index out of range")
        alpha = bytearray(b"\xff" * entries)
        if trns is not None:
            if len(trns) > entries:
                raise _fail("tRNS has more entries than the palette")
            alpha[: len(trns)] = trns
        table = [palette[3 * i : 3 * i + 3] + bytes((alpha[i],)) for i in range(entries)]
        out[:] = b"".join(table[i] for i in px)
    if keyed is not None:
        for i in range(n):
            if keyed[i]:
                out[4 * i + 3] = 0
    return out
