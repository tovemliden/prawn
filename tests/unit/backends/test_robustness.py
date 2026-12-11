"""Whole-pipeline robustness of the reference backend on random documents.

Any valid document must render without raising, give a valid premultiplied
image (c <= a in every pixel), and give the same bytes on any number of
threads, with or without antialiasing.
"""

import random

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import prawn as pw
import strategies
from prawn.backends.reference import ReferenceBackend, composite
from prawn.font import FontError
from prawn.lower.displaylist import DisplayListError


def premultiplied_ok(img: pw.Image) -> bool:
    d = img.data
    a = d[3::4]
    return all(c <= x for c, x in zip(d[0::4], a, strict=True)) and all(
        c <= x for ch in (d[1::4], d[2::4]) for c, x in zip(ch, a, strict=True)
    )


small_documents = st.builds(
    pw.Document,
    st.floats(0.5, 13.0),
    st.floats(0.5, 9.0),
    children=st.lists(strategies.nodes(max_leaves=6), max_size=3),
    background=st.one_of(st.none(), strategies.colors()),
    view_box=st.one_of(st.none(), strategies.bboxes(positive=True)),
)


@pytest.mark.filterwarnings("ignore::prawn.font.MissingGlyphWarning")
@settings(deadline=None, max_examples=50, suppress_health_check=[HealthCheck.too_slow])
@given(small_documents, st.booleans())
def test_random_documents_render_validly_and_deterministically(
    doc: pw.Document, antialias: bool
) -> None:
    with pw.Limits(max_lowered_vertices=20_000).use():
        try:
            one = pw.render(doc, backend=ReferenceBackend(), antialias=antialias)
        except DisplayListError, FontError:
            return  # over the vertex budget, or text in an unregistered font family
        assert premultiplied_ok(one)
        many = pw.render(doc, backend=ReferenceBackend(threads=4), antialias=antialias)
    assert many == one


@settings(deadline=None, max_examples=60)
@given(st.integers(0, 2**32), st.integers(1, 60))
def test_random_paint_and_layer_sequences_stay_premultiplied(seed: int, steps: int) -> None:
    # Spans of random colors and coverages, nested layers at random opacities:
    # every stored pixel stays a valid premultiplied color.
    rng = random.Random(seed)  # noqa: S311 - test data
    width = 7
    stack = [composite.Surface(bytearray(4 * width * 2), width, 0, 0, 2)]
    opacities: list[float] = []
    for _ in range(steps):
        k = rng.random()
        if k < 0.15 and len(stack) < 5:
            stack.append(stack[-1].new_layer())
            opacities.append(rng.choice([0.0, 1.0, rng.random()]))
        elif k < 0.3 and len(stack) > 1:
            layer = stack.pop()
            stack[-1].composite(layer, opacities.pop())
        else:
            rgba = bytes(rng.randrange(256) for _ in range(4))
            x0 = rng.randrange(width)
            x1 = rng.randrange(x0 + 1, width + 1)
            cov = rng.choice([1.0, 1e-12, 1 - 1e-12, rng.random()])
            if cov > 0.0:
                stack[-1].painter(rgba).span(rng.randrange(2), x0, x1, cov)
    while len(stack) > 1:
        layer = stack.pop()
        stack[-1].composite(layer, opacities.pop())
    img = pw.Image(width, 2, stack[0].buf)
    assert premultiplied_ok(img)


def test_many_translucent_layers_do_not_drift_past_the_color() -> None:
    # 200 nested-free layers of 10% red over blue: the result approaches red
    # monotonically and never overshoots it or loses opacity.
    c = pw.Canvas(1, 1, background="blue")
    for _ in range(200):
        with c.group(opacity=0.1):
            c.rect(0, 0, 1, 1, fill="red")
            c.rect(0, 0, 1, 1, fill="red")
    img = pw.render(c.document, backend="reference")
    r, g, b, a = img.premultiplied_pixel(0, 0)
    assert a == 255
    assert g == 0
    assert r >= 250
    assert b <= 5
