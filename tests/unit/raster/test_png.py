"""The stdlib PNG encoder and the hardened PNG decoder (prawn.raster.png).

Files are built by hand here (independent filter implementations, explicit
chunks), so the decoder is not only tested against prawn's own encoder.
"""

import contextlib
import random
import struct
import zlib
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prawn as pw
from prawn.raster import png

SIG = b"\x89PNG\r\n\x1a\n"


def chunk(kind: bytes, data: bytes, *, crc: int | None = None) -> bytes:
    c = zlib.crc32(kind + data) if crc is None else crc
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", c)


def ihdr(w: int, h: int, depth: int = 8, ctype: int = 6, interlace: int = 0) -> bytes:
    return chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, interlace))


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def filter_row(ftype: int, row: bytes, prev: bytes, bpp: int) -> bytes:
    """Naive PNG filtering (the inverse of what a decoder does)."""
    out = bytearray()
    for i, x in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        pred = [0, a, b, (a + b) // 2, paeth(a, b, c)][ftype]
        out.append((x - pred) & 255)
    return bytes([ftype]) + bytes(out)


def build_png(
    w: int,
    h: int,
    rows: list[bytes],
    *,
    ctype: int,
    depth: int = 8,
    filters: list[int] | None = None,
    extra: tuple[bytes, ...] = (),
    split_idat: int = 0,
) -> bytes:
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    bpp = max(1, channels * depth // 8)
    prev = bytes(len(rows[0]))
    raw = bytearray()
    for y, row in enumerate(rows):
        f = filters[y % len(filters)] if filters else 0
        raw += filter_row(f, row, prev, bpp)
        prev = row
    z = zlib.compress(bytes(raw))
    idats = [z] if not split_idat else [z[i : i + split_idat] for i in range(0, len(z), split_idat)]
    body = b"".join(chunk(b"IDAT", part) for part in idats)
    return SIG + ihdr(w, h, depth, ctype) + b"".join(extra) + body + chunk(b"IEND", b"")


def rand_bytes(n: int, seed: int) -> bytes:
    rng = random.Random(seed)  # noqa: S311 - test data
    return bytes(rng.randrange(256) for _ in range(n))


# --- decoding hand-built files ---


@pytest.mark.parametrize("ftype", [0, 1, 2, 3, 4])
def test_every_filter_type_rgba(ftype: int) -> None:
    w, h = 5, 4
    rows = [rand_bytes(4 * w, 10 * ftype + y) for y in range(h)]
    data = build_png(w, h, rows, ctype=6, filters=[ftype])
    width, height, rgba = png.decode(data)
    assert (width, height) == (w, h)
    assert rgba == b"".join(rows)


def test_mixed_filters_per_row_rgb() -> None:
    w, h = 7, 10
    rows = [rand_bytes(3 * w, 100 + y) for y in range(h)]
    data = build_png(w, h, rows, ctype=2, filters=[0, 1, 2, 3, 4], split_idat=7)
    _, _, rgba = png.decode(data)
    expected = b"".join(bytes(r[i : i + 3]) + b"\xff" for r in rows for i in range(0, 3 * w, 3))
    assert rgba == expected


@pytest.mark.parametrize("ftype", [0, 1, 2, 3, 4])
def test_gray_and_gray_alpha(ftype: int) -> None:
    w, h = 3, 3
    gray = [rand_bytes(w, y) for y in range(h)]
    _, _, rgba = png.decode(build_png(w, h, gray, ctype=0, filters=[ftype]))
    assert rgba == b"".join(bytes((v, v, v, 255)) for r in gray for v in r)
    ga = [rand_bytes(2 * w, 50 + y) for y in range(h)]
    _, _, rgba = png.decode(build_png(w, h, ga, ctype=4, filters=[ftype]))
    assert rgba == b"".join(
        bytes((r[i], r[i], r[i], r[i + 1])) for r in ga for i in range(0, 2 * w, 2)
    )


def test_palette_with_transparency() -> None:
    plte = chunk(b"PLTE", bytes((255, 0, 0, 0, 255, 0, 0, 0, 255)))
    trns = chunk(b"tRNS", bytes((128,)))  # entries past the end are opaque
    rows = [bytes((0, 1, 2)), bytes((2, 1, 0))]
    data = build_png(3, 2, rows, ctype=3, filters=[1], extra=(plte, trns))
    _, _, rgba = png.decode(data)
    red, green, blue = bytes((255, 0, 0, 128)), bytes((0, 255, 0, 255)), bytes((0, 0, 255, 255))
    assert rgba == red + green + blue + blue + green + red


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_low_bit_depth_gray_and_palette(depth: int) -> None:
    w, h = 11, 3  # not a multiple of 8: rows end in padding bits
    n = 1 << depth
    rng = random.Random(depth)  # noqa: S311
    values = [[rng.randrange(n) for _ in range(w)] for _ in range(h)]

    def pack(vals: list[int]) -> bytes:
        bits = "".join(format(v, f"0{depth}b") for v in vals)
        bits += "0" * (-len(bits) % 8)
        return int(bits, 2).to_bytes(len(bits) // 8, "big")

    rows = [pack(v) for v in values]
    _, _, rgba = png.decode(build_png(w, h, rows, ctype=0, depth=depth, filters=[2]))
    scale = 255 // (n - 1)
    assert rgba == b"".join(bytes((v * scale,) * 3 + (255,)) for r in values for v in r)
    palette = bytes(c for i in range(n) for c in (i, 2 * i % 256, 255 - i))
    extra = (chunk(b"PLTE", palette),)
    _, _, rgba = png.decode(build_png(w, h, rows, ctype=3, depth=depth, extra=extra))
    assert rgba == b"".join(bytes((v, 2 * v % 256, 255 - v, 255)) for r in values for v in r)


def test_sixteen_bit_rgba_and_gray() -> None:
    rows = [struct.pack(">4H", 65535, 32768, 0, 257)]
    _, _, rgba = png.decode(build_png(1, 1, rows, ctype=6, depth=16, filters=[4]))
    assert rgba == bytes((255, 128, 0, 1))
    rows = [struct.pack(">2H", 0x1234, 0xFFFF)]
    _, _, rgba = png.decode(build_png(2, 1, rows, ctype=0, depth=16, filters=[1]))
    assert rgba == bytes((0x12, 0x12, 0x12, 255, 255, 255, 255, 255))


def test_transparent_color_key_for_rgb_and_gray() -> None:
    trns = chunk(b"tRNS", struct.pack(">3H", 1, 2, 3))
    rows = [bytes((1, 2, 3, 4, 5, 6))]
    _, _, rgba = png.decode(build_png(2, 1, rows, ctype=2, extra=(trns,)))
    assert rgba == bytes((1, 2, 3, 0, 4, 5, 6, 255))
    trns = chunk(b"tRNS", struct.pack(">H", 7))
    _, _, rgba = png.decode(build_png(2, 1, [bytes((7, 8))], ctype=0, extra=(trns,)))
    assert rgba == bytes((7, 7, 7, 0, 8, 8, 8, 255))


def test_ancillary_chunks_are_skipped() -> None:
    text = chunk(b"tEXt", b"Comment\0hello")
    data = build_png(1, 1, [bytes(4)], ctype=6, extra=(text, chunk(b"gAMA", bytes(4))))
    assert png.decode(data) == (1, 1, bytearray(4))


# --- hostile input ---


def good() -> bytes:
    return build_png(2, 2, [bytes(8), bytes(8)], ctype=6)


def body_of(ihdr_chunk: bytes, rows_raw: bytes) -> bytes:
    return SIG + ihdr_chunk + chunk(b"IDAT", zlib.compress(rows_raw)) + chunk(b"IEND", b"")


HOSTILE: dict[str, bytes] = {
    "empty": b"",
    "signature only": SIG,
    "bad signature": b"\x89PNG\r\n\x1a\x0b" + good()[8:],
    "truncated chunk": good()[:-3],
    "bad crc": SIG
    + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0), crc=0)
    + good()[33:],
    "no IHDR first": SIG + chunk(b"IDAT", b"") + good()[8:],
    "short IHDR": SIG + chunk(b"IHDR", bytes(12)) + good()[33:],
    "zero width": body_of(ihdr(0, 1), b"\0"),
    "huge width": body_of(ihdr(2**31, 1), b"\0"),
    "bad depth": body_of(ihdr(1, 1, depth=3, ctype=0), b"\0\0"),
    "bad depth for rgb": body_of(ihdr(1, 1, depth=4, ctype=2), b"\0\0"),
    "bad color type": body_of(ihdr(1, 1, ctype=5), b"\0\0"),
    "interlaced": body_of(ihdr(1, 1, interlace=1), b"\0" * 5),
    "bad compression method": SIG
    + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 1, 0, 0))
    + good()[33:],
    "no IDAT": SIG + ihdr(1, 1) + chunk(b"IEND", b""),
    "no IEND": good()[:-12],
    "data after IEND": good() + b"junk",
    "unknown critical chunk": SIG + ihdr(1, 1) + chunk(b"ABCD", b"") + good()[33:],
    "too little data": body_of(ihdr(2, 2), b"\0" * 9),
    "too much data": body_of(ihdr(1, 1), b"\0" * 50),
    "bad filter type": body_of(ihdr(1, 1), b"\x05" + bytes(4)),
    "corrupt zlib": SIG + ihdr(1, 1) + chunk(b"IDAT", b"not zlib") + chunk(b"IEND", b""),
    "palette missing": body_of(ihdr(1, 1, ctype=3), b"\0\0"),
    "palette index out of range": SIG
    + ihdr(1, 1, ctype=3)
    + chunk(b"PLTE", bytes(3))
    + chunk(b"IDAT", zlib.compress(b"\0\x01"))
    + chunk(b"IEND", b""),
    "palette length": SIG
    + ihdr(1, 1, ctype=3)
    + chunk(b"PLTE", bytes(4))
    + chunk(b"IDAT", zlib.compress(b"\0\0"))
    + chunk(b"IEND", b""),
    "huge chunk length": SIG + ihdr(1, 1) + struct.pack(">I", 2**31) + b"IDAT",
    "zlib bomb": body_of(ihdr(1, 1), bytes(10**6)),
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile_png_is_rejected(name: str) -> None:
    with pytest.raises(pw.ImageDecodeError):
        png.decode(HOSTILE[name])


def test_pixel_limit_is_enforced_before_decompressing() -> None:
    data = body_of(ihdr(50_000, 50_000), b"")
    with pytest.raises(pw.ImageDecodeError, match="max_image_pixels"):
        png.decode(data)
    with pw.Limits(max_image_pixels=3).use(), pytest.raises(pw.ImageDecodeError):
        png.decode(good())


@settings(max_examples=200, deadline=None)
@given(st.binary(max_size=300), st.integers(8, 200))
def test_fuzzed_png_never_crashes(junk: bytes, cut: int) -> None:
    base = good()
    for data in (junk, SIG + junk, base[:cut] + junk, base[:cut] + junk + base[cut:]):
        with contextlib.suppress(pw.ImageDecodeError):
            png.decode(data)


# --- encoding ---


@settings(deadline=None)
@given(st.integers(1, 9), st.integers(1, 6), st.data())
def test_encode_decode_round_trip(w: int, h: int, data: st.DataObject) -> None:
    rgba = data.draw(st.binary(min_size=4 * w * h, max_size=4 * w * h))
    level = data.draw(st.integers(0, 9))
    encoded = png.encode(w, h, rgba, compression=level)
    assert png.decode(encoded) == (w, h, bytearray(rgba))


def test_encoding_is_deterministic_and_valid() -> None:
    rgba = rand_bytes(4 * 16 * 16, 7)
    a = png.encode(16, 16, rgba)
    assert a == png.encode(16, 16, rgba)
    assert a.startswith(SIG)
    # chunk structure: IHDR, IDAT..., IEND; CRCs valid
    pos, kinds = 8, []
    while pos < len(a):
        (n,) = struct.unpack(">I", a[pos : pos + 4])
        kind = a[pos + 4 : pos + 8]
        assert (
            zlib.crc32(a[pos + 4 : pos + 8 + n])
            == struct.unpack(">I", a[pos + 8 + n : pos + 12 + n])[0]
        )
        kinds.append(kind)
        pos += 12 + n
    assert kinds[0] == b"IHDR"
    assert kinds[-1] == b"IEND"


def test_compression_level_is_validated_and_used() -> None:
    rgba = bytes(4 * 64 * 64)
    assert len(png.encode(64, 64, rgba, compression=9)) < len(
        png.encode(64, 64, rgba, compression=0)
    )
    for bad in (-1, 10, 1.5, True):
        with pytest.raises(pw.ValidationError, match="compression"):
            png.encode(64, 64, rgba, compression=bad)  # type: ignore


def test_swar_filters_match_naive_bytes() -> None:
    a = rand_bytes(257, 1)
    b = rand_bytes(257, 2)
    assert png.add_bytes(a, b) == bytes((x + y) & 255 for x, y in zip(a, b, strict=True))
    assert png.sub_bytes(a, b) == bytes((x - y) & 255 for x, y in zip(a, b, strict=True))


# --- Image integration ---


def test_image_png_round_trip_is_lossless(tmp_path: Path) -> None:
    img = pw.Image(5, 3)
    raw = bytearray(rand_bytes(60, 3))
    for i in range(0, 60, 4):  # make it valid premultiplied data
        a = raw[i + 3]
        raw[i : i + 3] = bytes(min(c, a) for c in raw[i : i + 3])
    img.data[:] = raw
    assert pw.Image.from_png(img.to_png()) == img
    path = tmp_path / "x.png"
    img.save_png(path, compression=1)
    assert pw.Image.from_png(path.read_bytes()) == img
    img.save_png(str(path))
    assert pw.Image.from_png(path.read_bytes()) == img


def test_ppm_is_premultiplied_rgb_over_black(tmp_path: Path) -> None:
    img = pw.Image(2, 1)
    img.data[:] = bytes((10, 20, 30, 40, 255, 0, 0, 255))
    assert img.to_ppm() == b"P6\n2 1\n255\n" + bytes((10, 20, 30, 255, 0, 0))
    path = tmp_path / "x.ppm"
    img.save_ppm(path)
    assert path.read_bytes() == img.to_ppm()


@settings(max_examples=400, deadline=None)
@given(
    st.integers(1, 5),
    st.integers(1, 4),
    st.sampled_from([1, 2, 3, 4, 8, 16]),
    st.sampled_from([0, 2, 3, 4, 6]),
    st.one_of(st.none(), st.binary(max_size=40)),
    st.one_of(st.none(), st.binary(max_size=12)),
    st.data(),
)
def test_structurally_valid_but_hostile_png_never_crashes(
    w: int,
    h: int,
    depth: int,
    ctype: int,
    plte: bytes | None,
    trns: bytes | None,
    data: st.DataObject,
) -> None:
    # Valid chunk framing and CRCs, so the fuzzing reaches the IHDR checks,
    # PLTE/tRNS handling, the filters and the sample conversion: random
    # filter bytes, random lengths around the expected size, random sample
    # values (palette indices out of range, odd tRNS lengths...).
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    row_bytes = (w * channels * depth + 7) // 8
    expected = h * (row_bytes + 1)
    n = data.draw(st.sampled_from([expected, expected, expected - 1, expected + 1, 0]))
    raw = data.draw(st.binary(min_size=max(n, 0), max_size=max(n, 0)))
    if data.draw(st.booleans()):  # mostly valid filter bytes
        raw = bytearray(raw)
        for y in range(h):
            if y * (row_bytes + 1) < len(raw):
                raw[y * (row_bytes + 1)] %= 5
        raw = bytes(raw)
    extra = b""
    if plte is not None:
        extra += chunk(b"PLTE", plte)
    if trns is not None:
        extra += chunk(b"tRNS", trns)
    blob = SIG + ihdr(w, h, depth, ctype) + extra + chunk(b"IDAT", zlib.compress(raw))
    blob += chunk(b"IEND", b"")
    try:
        got_w, got_h, rgba = png.decode(blob)
    except pw.ImageDecodeError:
        return
    assert (got_w, got_h) == (w, h)
    assert len(rgba) == 4 * w * h
    img = pw.Image.from_png(blob)
    assert img.width == w
