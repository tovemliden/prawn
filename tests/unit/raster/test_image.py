"""prawn.Image: premultiplied RGBA8 pixels in a bytearray (DESIGN.md 6)."""

import pickle

import pytest
from hypothesis import given
from hypothesis import strategies as st

import prawn as pw
from prawn.raster.image import premultiply, unpremultiply


def test_new_image_is_transparent_and_tightly_packed() -> None:
    img = pw.Image(3, 2)
    assert (img.width, img.height, img.stride) == (3, 2, 12)
    assert isinstance(img.data, bytearray)
    assert img.data == bytearray(24)
    assert img.pixel(2, 1) == (0, 0, 0, 0)


@pytest.mark.parametrize(
    ("w", "h"), [(0, 1), (1, 0), (-1, 5), (1.5, 2), (True, 2), ("3", 2), (2, None)]
)
def test_bad_sizes_are_rejected(w: object, h: object) -> None:
    with pytest.raises(pw.ValidationError, match=r"Image\.(width|height)"):
        pw.Image(w, h)  # type: ignore


def test_size_is_bounded_by_limits() -> None:
    with pw.Limits(max_image_pixels=100).use():
        pw.Image(10, 10)
        with pytest.raises(pw.ValidationError, match="max_image_pixels"):
            pw.Image(10, 11)


def test_data_argument_is_copied_and_checked() -> None:
    raw = bytes(range(8))
    img = pw.Image(2, 1, raw)
    assert img.data == bytearray(raw)
    with pytest.raises(pw.ValidationError, match=r"Image\.data"):
        pw.Image(2, 1, b"\0" * 7)
    with pytest.raises(pw.ValidationError, match=r"Image\.data"):
        pw.Image(2, 1, "abcdefgh")  # type: ignore


def test_buffer_protocol_is_a_zero_copy_3d_view() -> None:
    img = pw.Image(3, 2)
    mv = memoryview(img)
    assert mv.shape == (2, 3, 4)
    assert mv.format == "B"
    assert not mv.readonly
    mv[1, 2, 3] = 255  # writes through to the image
    assert img.data[(1 * 3 + 2) * 4 + 3] == 255
    mv.release()


def test_numpy_asarray_shares_memory() -> None:
    np = pytest.importorskip("numpy")
    img = pw.Image(4, 3)
    arr = np.asarray(img)
    assert arr.shape == (3, 4, 4)
    assert arr.dtype == np.uint8
    arr[0, 0] = (10, 20, 30, 40)
    assert img.premultiplied_pixel(0, 0) == (10, 20, 30, 40)


def test_pixel_unpremultiplies_and_checks_bounds() -> None:
    img = pw.Image(2, 2)
    img.data[0:4] = bytes((64, 32, 0, 128))
    assert img.premultiplied_pixel(0, 0) == (64, 32, 0, 128)
    assert img.pixel(0, 0) == (128, 64, 0, 128)
    for x, y in [(-1, 0), (0, -1), (2, 0), (0, 2)]:
        with pytest.raises(IndexError):
            img.pixel(x, y)


def test_fill_and_clear() -> None:
    img = pw.Image(2, 3)
    img.fill(pw.Color(255, 0, 0, 128))
    assert img.premultiplied_pixel(1, 2) == (128, 0, 0, 128)
    assert img.pixel(0, 0) == (255, 0, 0, 128)
    img.fill("blue")
    assert img.pixel(1, 1) == (0, 0, 255, 255)
    img.clear()
    assert img.data == bytearray(24)


def test_equality_copy_and_repr() -> None:
    a = pw.Image(2, 2)
    b = pw.Image(2, 2)
    assert a == b
    assert a != pw.Image(4, 1)
    assert a != "image"
    b.fill("white")
    assert a != b
    c = b.copy()
    assert c == b
    c.data[0] = 0
    assert c != b
    assert "2x2" in repr(a)
    with pytest.raises(TypeError):
        hash(a)


def test_pickle_round_trip() -> None:
    img = pw.Image(3, 1)
    img.fill(pw.Color(1, 2, 3, 4))
    assert pickle.loads(pickle.dumps(img)) == img  # noqa: S301 - our own data


@given(st.integers(0, 255), st.integers(0, 255))
def test_premultiply_then_unpremultiply_is_identity_on_premultiplied(c: int, a: int) -> None:
    # Every valid premultiplied value (c <= a) survives a straight round trip,
    # so PNG files written from an Image decode to the identical Image.
    c = min(c, a)
    straight = unpremultiply(bytes((c, c, c, a)))
    assert premultiply(straight) == bytes((c, c, c, a))


def test_premultiply_rounds_half_up() -> None:
    # 255 * 128 / 255 = 128; 1 * 128 / 255 = 0.502 -> 1; 1 * 127 / 255 = 0.498 -> 0
    assert premultiply(bytes((255, 1, 1, 128))) == bytes((128, 1, 1, 128))
    assert premultiply(bytes((255, 1, 1, 127))) == bytes((127, 0, 0, 127))
    assert premultiply(bytes((9, 9, 9, 0))) == bytes(4)


def test_unpremultiply_clamps_invalid_premultiplied_values() -> None:
    assert unpremultiply(bytes((200, 0, 0, 100))) == bytes((255, 0, 0, 100))
    assert unpremultiply(bytes((5, 5, 5, 0))) == bytes(4)
