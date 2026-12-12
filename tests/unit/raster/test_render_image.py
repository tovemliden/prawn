"""The optional ``render_image`` fast path of ``prawn.render`` (DESIGN.md 7.1).

A backend may provide ``render_image(display_list, width, height, *,
antialias)`` returning a new ``Image``: it can then render straight into
the image's memory instead of compositing onto a zeroed one that
``prawn.render`` allocated. Backends without it keep working unchanged.
"""

from typing import Any

import pytest

import prawn as pw
from prawn.lower import DisplayList
from prawn.raster.image import Image


def _doc() -> pw.Document:
    c = pw.Canvas(10.5, 6, background="white")
    c.circle(4, 3, 2, fill="red")
    return c.document


class PlainBackend:
    """A backend without render_image: prawn.render allocates the image."""

    name = "plain"
    supported_ops = frozenset({"FillPolygons"})

    def __init__(self) -> None:
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def render(self, display_list: DisplayList, target: Image, *, antialias: bool = True) -> None:
        self.calls.append("render")
        pw.backends.get("reference").render(display_list, target, antialias=antialias)


class FastBackend(PlainBackend):
    """A backend with render_image."""

    name = "fast"

    def __init__(self, result: Any = None) -> None:
        super().__init__()
        self.result = result
        self.args: tuple[Any, ...] = ()

    def render_image(
        self, display_list: DisplayList, width: int, height: int, *, antialias: bool = True
    ) -> Any:
        self.calls.append("render_image")
        self.args = (display_list, width, height, antialias)
        if self.result is not None:
            return self.result
        image = Image(width, height)
        self.render(display_list, image, antialias=antialias)
        return image


def test_render_uses_render_image_when_the_backend_has_it() -> None:
    be = FastBackend()
    img = pw.render(_doc(), backend=be, antialias=False)
    assert be.calls == ["render_image", "render"]
    dl, width, height, antialias = be.args
    assert isinstance(dl, DisplayList)
    assert (width, height, antialias) == (11, 6, False)  # ceil of the document size
    assert img == pw.render(_doc(), backend="reference", antialias=False)


def test_render_without_render_image_allocates_and_composites() -> None:
    be = PlainBackend()
    img = pw.render(_doc(), backend=be)
    assert be.calls == ["render"]
    assert img == pw.render(_doc(), backend="reference")


@pytest.mark.parametrize(
    "bad",
    [bytearray(4 * 11 * 6), Image(10, 6), Image(11, 7)],
    ids=["not-an-image", "too-narrow", "too-tall"],
)
def test_a_wrong_result_from_render_image_is_an_error(bad: object) -> None:
    with pytest.raises(pw.PrawnError, match="render_image"):
        pw.render(_doc(), backend=FastBackend(result=bad))


def test_adopt_takes_ownership_without_copying() -> None:
    buf = bytearray(range(4 * 3 * 2))
    img = Image._adopt(3, 2, buf)
    assert img.data is buf
    assert (img.width, img.height) == (3, 2)


@pytest.mark.parametrize(
    ("width", "height", "data"),
    [
        (3, 2, bytearray(4 * 3 * 2 - 1)),  # wrong length
        (3, 2, bytes(4 * 3 * 2)),  # not a bytearray
        (0, 2, bytearray()),  # bad size
    ],
)
def test_adopt_validates(width: int, height: int, data: Any) -> None:
    with pytest.raises(pw.ValidationError):
        Image._adopt(width, height, data)
