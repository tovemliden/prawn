"""``render_image``: the Rust backends render straight into a new image.

``prawn.render`` uses it when a backend has it (DESIGN.md 7.1). It must give
exactly the bytes that allocating an image and calling ``render`` gives.
"""

import array
import threading

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
import strategies  # ty: ignore[import-not-found]  (tests/ is on the pytest path)
from prawn.font import FontError
from prawn.lower import ALL_OPS, DisplayList, DisplayListError, lower

pytest.importorskip("prawn_rs")
from prawn_rs import RustAmxBackend, RustAvx2Backend, RustAvx512Backend, RustBackend

CLASSES = [
    c for c in (RustBackend, RustAvx512Backend, RustAvx2Backend, RustAmxBackend) if c().available()
]


def old_path(be: RustBackend, dl: DisplayList, w: int, h: int, antialias: bool) -> pw.Image:
    image = pw.Image(w, h)
    be.render(dl, image, antialias=antialias)
    return image


@pytest.mark.filterwarnings("ignore::prawn.font.MissingGlyphWarning")
@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.builds(
        pw.Document,
        st.floats(0.5, 40.0),
        st.floats(0.5, 30.0),
        children=st.lists(strategies.nodes(max_leaves=6), max_size=3),
        background=st.one_of(st.none(), strategies.colors()),
        view_box=st.one_of(st.none(), strategies.bboxes(positive=True)),
    ),
    st.booleans(),
    st.sampled_from([1, 3, None]),
)
def test_render_image_matches_render_onto_a_new_image(
    doc: pw.Document, antialias: bool, threads: int | None
) -> None:
    with pw.Limits(max_lowered_vertices=20_000).use():
        try:
            dl = lower(doc, supported_ops=ALL_OPS)
        except DisplayListError, FontError:
            return  # over the vertex budget, or text in an unregistered font family
    w, h = -int(-doc.width // 1), -int(-doc.height // 1)
    for cls in CLASSES:
        be = cls(threads=threads)
        got = be.render_image(dl, w, h, antialias=antialias)
        assert isinstance(got, pw.Image)
        assert type(got.data) is bytearray
        assert got == old_path(be, dl, w, h, antialias), cls.name


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.name)
@pytest.mark.parametrize("background", [None, "white", "black", "#80402080", "#123456"])
def test_prawn_render_uses_it_and_matches_the_old_path(cls: type, background: str | None) -> None:
    c = pw.Canvas(200.5 if background == "#123456" else 200, 120, background=background)
    c.circles([10, 50, 199], [10, 60, 119], [8, 30, 5], fill=["red", "#00ff0080", "blue"])
    c.lines([0, 5], [0, 100], [200, 190], [120, 3], stroke="black", stroke_width=1.5)
    with c.group(opacity=0.5):
        c.rects([20], [20], [100], [50], fill="green")
    doc = c.document
    be = cls()
    dl = lower(doc, supported_ops=be.supported_ops)
    want = old_path(be, dl, dl_size(doc)[0], dl_size(doc)[1], True)
    assert pw.render(doc, backend=be) == want


def dl_size(doc: pw.Document) -> tuple[int, int]:
    return -int(-doc.width // 1), -int(-doc.height // 1)


def test_every_call_returns_a_new_independent_image() -> None:
    dl = lower(pw.Canvas(8, 8, background="white").document)
    a = RustBackend().render_image(dl, 8, 8)
    b = RustBackend().render_image(dl, 8, 8)
    assert a == b
    assert a.data is not b.data
    a.data[0] = 7
    assert b.data[0] == 255


@pytest.mark.parametrize(
    ("width", "height", "error"),
    [
        (0, 8, pw.ValidationError),
        (8, -1, pw.ValidationError),
        (8.0, 8, pw.ValidationError),
        (True, 8, pw.ValidationError),
        (100_000, 100_000, pw.ValidationError),  # over Limits.max_image_pixels
    ],
)
def test_bad_sizes_are_rejected(width: object, height: object, error: type[Exception]) -> None:
    dl = lower(pw.Canvas(8, 8).document)
    with pytest.raises(error):
        RustBackend().render_image(dl, width, height)  # ty: ignore[invalid-argument-type]


def test_bad_arguments_are_rejected() -> None:
    dl = lower(pw.Canvas(8, 8).document)
    with pytest.raises(TypeError):
        RustBackend().render_image(b"not a list", 8, 8)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        RustBackend().render_image(dl, 8, 8, antialias=1)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "changes",
    [
        {"f32": array.array("d", [1.0])},
        {"u8": "not a buffer"},
        {"n_ops": 10**30},
        {"ops": array.array("I", [77, 2])},
        {"ops": array.array("I", [2, 2])},
        {"f32": array.array("f", [float("inf")] * 4)},
    ],
)
def test_a_malformed_list_raises_display_list_error(changes: dict[str, object]) -> None:
    c = pw.Canvas(16, 16, background="white")
    c.circles([4, 9], [4, 9], [3, 5], fill="red")
    dl = lower(c.document, supported_ops=ALL_OPS)
    for name, value in changes.items():
        setattr(dl, name, value)
    with pytest.raises(DisplayListError):
        RustBackend().render_image(dl, 16, 16)


def test_concurrent_render_image_calls_agree() -> None:
    c = pw.Canvas(300, 200, background="white")
    c.circles(list(range(0, 300, 7)), [100] * 43, [6] * 43, fill="purple")
    dl = lower(c.document)
    want = RustAvx512Backend().render_image(dl, 300, 200) if RustAvx512Backend in CLASSES else None
    want = want or RustBackend().render_image(dl, 300, 200)
    bad: list[str] = []

    def work() -> None:
        for _ in range(30):
            bad.extend(c.name for c in CLASSES if c().render_image(dl, 300, 200) != want)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bad == []
