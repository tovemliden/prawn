"""Hypothesis strategies for prawn's model types.

Shared by unit and property tests (and later by the SVG round-trip tests).
Every strategy is bounded so tests stay fast: small collections, moderate
coordinates, shallow trees.
"""

import array
import math
from collections.abc import Sequence

from hypothesis import strategies as st

import prawn as pw

# Coordinates: finite, moderate, and sometimes -0.0 or tiny subnormal-ish values.
coords = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
lengths = st.floats(min_value=0, max_value=1e6, allow_nan=False, allow_infinity=False)
unit = st.floats(min_value=0, max_value=1, allow_nan=False)


def colors() -> st.SearchStrategy[pw.Color]:
    c = st.integers(0, 255)
    return st.builds(pw.Color, c, c, c, c)


def css_strings(c: pw.Color) -> list[str]:
    """CSS spellings that must all parse back to exactly ``c``."""
    hex8 = f"#{c.r:02x}{c.g:02x}{c.b:02x}{c.a:02x}"
    out = [c.to_hex(), hex8, hex8.upper(), f"  {hex8}\t\n"]
    alpha = f"{c.a / 255!r}"
    out.append(f"rgba({c.r}, {c.g}, {c.b}, {alpha})")
    out.append(f"RGB({c.r} {c.g} {c.b} / {alpha})")
    if c.a == 255:
        out.append(f"rgb({c.r},{c.g},{c.b})")
    return out


def color_strings() -> st.SearchStrategy[str]:
    """Valid CSS color strings: hex, rgb()/rgba() and named colors, mixed case."""
    named = st.sampled_from(sorted(pw.color.NAMED_COLORS)).flatmap(
        lambda n: st.sampled_from([n, n.upper(), n.title(), f" {n} "])
    )
    return st.one_of(named, colors().flatmap(lambda c: st.sampled_from(css_strings(c))))


def paints() -> st.SearchStrategy[pw.Color | pw.Inherit | None]:
    return st.one_of(st.none(), st.just(pw.INHERIT), colors())


def points() -> st.SearchStrategy[pw.Point]:
    return st.builds(pw.Point, coords, coords)


def affines() -> st.SearchStrategy[pw.Affine]:
    m = st.floats(min_value=-100, max_value=100, allow_nan=False)
    t = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False)
    general = st.builds(pw.Affine, m, m, m, m, t, t)
    angle = st.floats(min_value=-360, max_value=360, allow_nan=False)
    simple = st.one_of(
        st.just(pw.Affine.identity()),
        st.builds(pw.Affine.translate, t, t),
        st.builds(pw.Affine.scale, m, m),
        st.builds(pw.Affine.rotate, angle),
        st.builds(pw.Affine.skew_x, st.floats(-80, 80)),
        st.builds(pw.Affine.skew_y, st.floats(-80, 80)),
    )
    return st.one_of(simple, general)


def bboxes(*, positive: bool = False) -> st.SearchStrategy[pw.BBox]:
    size = st.floats(min_value=1e-3 if positive else 0, max_value=1e6, allow_nan=False)
    return st.builds(lambda x, y, w, h: pw.BBox(x, y, x + w, y + h), coords, coords, size, size)


def strokes() -> st.SearchStrategy[pw.Stroke]:
    dash = st.lists(st.floats(0, 100), max_size=4).filter(lambda d: not d or any(d))
    return st.builds(
        pw.Stroke,
        st.one_of(colors(), st.just(pw.INHERIT)),
        width=st.floats(0, 100),
        cap=st.sampled_from(pw.LineCap),
        join=st.sampled_from(pw.LineJoin),
        miter_limit=st.floats(1, 100),
        dash=dash.map(tuple),
        dash_offset=st.floats(-100, 100),
    )


def styles() -> st.SearchStrategy[pw.Style]:
    maybe_unit = st.one_of(st.just(pw.INHERIT), unit)
    return st.builds(
        pw.Style,
        fill=paints(),
        stroke=st.one_of(st.none(), st.just(pw.INHERIT), strokes()),
        fill_rule=st.one_of(st.just(pw.INHERIT), st.sampled_from(pw.FillRule)),
        opacity=unit,
        fill_opacity=maybe_unit,
        stroke_opacity=maybe_unit,
    )


def _path_from_ops(ops: Sequence[tuple[str, tuple[float, ...]]]) -> pw.Path:
    return pw.Path([(cmd, *args) for cmd, args in ops])


_ARITY = {"L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "Z": 0}


def _segment() -> st.SearchStrategy[tuple[str, tuple[float, ...]]]:
    simple = st.sampled_from(sorted(_ARITY)).flatmap(
        lambda cmd: st.tuples(st.just(cmd), st.tuples(*([coords] * _ARITY[cmd])))
    )
    arc = st.tuples(
        st.just("A"),
        st.tuples(
            lengths,
            lengths,
            st.floats(-360, 360),
            st.sampled_from([0.0, 1.0]),
            st.sampled_from([0.0, 1.0]),
            coords,
            coords,
        ),
    )
    move = st.tuples(st.just("M"), st.tuples(coords, coords))
    return st.one_of(simple, arc, move)


def paths(max_segments: int = 12) -> st.SearchStrategy[pw.Path]:
    first = st.tuples(st.just("M"), st.tuples(coords, coords))
    body = st.lists(_segment(), max_size=max_segments - 1)
    nonempty = st.builds(lambda f, b: _path_from_ops([f, *b]), first, body)
    return st.one_of(st.just(pw.Path()), nonempty)


def _point_lists() -> st.SearchStrategy[list[pw.Point]]:
    return st.lists(points(), max_size=8)


texts_content = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cc", "Cs"), blacklist_characters="\x00\ufffe\uffff"
    ),
    max_size=20,
)
font_families = st.sampled_from(["sans-serif", "serif", "Noto Sans", "monospace"])


def rects() -> st.SearchStrategy[pw.Rect]:
    return st.builds(
        pw.Rect, coords, coords, lengths, lengths, rx=lengths, ry=lengths, style=styles()
    )


def circles() -> st.SearchStrategy[pw.Circle]:
    return st.builds(pw.Circle, coords, coords, lengths, style=styles())


def ellipses() -> st.SearchStrategy[pw.Ellipse]:
    return st.builds(pw.Ellipse, coords, coords, lengths, lengths, style=styles())


def lines() -> st.SearchStrategy[pw.Line]:
    return st.builds(pw.Line, coords, coords, coords, coords, style=styles())


def polylines() -> st.SearchStrategy[pw.Polyline]:
    return st.builds(pw.Polyline, _point_lists(), style=styles())


def polygons() -> st.SearchStrategy[pw.Polygon]:
    return st.builds(pw.Polygon, _point_lists(), style=styles())


def path_shapes() -> st.SearchStrategy[pw.PathShape]:
    return st.builds(pw.PathShape, paths(), style=styles())


def text_nodes() -> st.SearchStrategy[pw.Text]:
    return st.builds(
        pw.Text,
        coords,
        coords,
        texts_content,
        font_family=font_families,
        size=st.floats(0, 500),
        anchor=st.sampled_from(pw.TextAnchor),
        baseline=st.sampled_from(pw.TextBaseline),
        style=styles(),
    )


def _column(n: int, base: st.SearchStrategy[float] = coords) -> st.SearchStrategy[object]:
    """A column of length n in one of the accepted input forms, or a scalar."""
    as_list = st.lists(base, min_size=n, max_size=n)
    return st.one_of(
        base,
        as_list,
        as_list.map(lambda v: array.array("d", v)),
        as_list.map(lambda v: memoryview(array.array("d", v))),
        # strided, as from a NumPy column slice a[:, 0]
        as_list.map(lambda v: memoryview(array.array("d", [x for x in v for _ in (0, 1)]))[::2]),
    )


def _color_column(n: int) -> st.SearchStrategy[bytes | None]:
    return st.one_of(st.none(), st.binary(min_size=4 * n, max_size=4 * n))


def _batch_style(
    fill_colors: bytes | None, stroke_colors: bytes | None
) -> st.SearchStrategy[pw.Style]:
    fill = st.just(pw.INHERIT) if fill_colors is not None else paints()
    if stroke_colors is not None:
        stroke: st.SearchStrategy[object] = strokes().map(lambda s: _with_paint(s, pw.INHERIT))
    else:
        stroke = st.one_of(st.none(), st.just(pw.INHERIT), strokes())
    return st.builds(pw.Style, fill=fill, stroke=stroke, opacity=unit)


def _with_paint(s: pw.Stroke, paint: pw.Color | pw.Inherit) -> pw.Stroke:
    return pw.Stroke(
        paint,
        width=s.width,
        cap=s.cap,
        join=s.join,
        miter_limit=s.miter_limit,
        dash=s.dash,
        dash_offset=s.dash_offset,
    )


@st.composite
def _colored(draw: st.DrawFn, n: int) -> dict[str, object]:
    fill_colors = draw(_color_column(n))
    stroke_colors = draw(_color_column(n))
    return {
        "fill_colors": fill_colors,
        "stroke_colors": stroke_colors,
        "style": draw(_batch_style(fill_colors, stroke_colors)),
    }


MAX_BATCH = 20


@st.composite
def circle_batches(draw: st.DrawFn) -> pw.CircleBatch:
    n = draw(st.integers(0, MAX_BATCH))
    cols = {
        "cx": draw(st.lists(coords, min_size=n, max_size=n)),
        "cy": draw(_column(n)),
        "r": draw(_column(n, lengths)),
    }
    return pw.CircleBatch(**cols, **draw(_colored(n)))  # type: ignore


@st.composite
def line_batches(draw: st.DrawFn) -> pw.LineBatch:
    n = draw(st.integers(0, MAX_BATCH))
    return pw.LineBatch(
        x1=draw(st.lists(coords, min_size=n, max_size=n)),
        y1=draw(_column(n)),
        x2=draw(_column(n)),
        y2=draw(_column(n)),
        **draw(_colored(n)),  # type: ignore
    )


@st.composite
def rect_batches(draw: st.DrawFn) -> pw.RectBatch:
    n = draw(st.integers(0, MAX_BATCH))
    return pw.RectBatch(
        x=draw(st.lists(coords, min_size=n, max_size=n)),
        y=draw(_column(n)),
        w=draw(_column(n, lengths)),
        h=draw(_column(n, lengths)),
        **draw(_colored(n)),  # type: ignore
    )


@st.composite
def polyline_batches(draw: st.DrawFn) -> pw.PolylineBatch:
    counts = draw(st.lists(st.integers(0, 6), max_size=8))
    m = sum(counts)
    return pw.PolylineBatch(
        x=draw(st.lists(coords, min_size=m, max_size=m)),
        y=draw(st.lists(coords, min_size=m, max_size=m)),
        counts=counts,
        **draw(_colored(len(counts))),  # type: ignore
    )


@st.composite
def text_batches(draw: st.DrawFn) -> pw.TextBatch:
    n = draw(st.integers(0, MAX_BATCH))
    return pw.TextBatch(
        x=draw(st.lists(coords, min_size=n, max_size=n)),
        y=draw(_column(n)),
        texts=draw(st.lists(texts_content, min_size=n, max_size=n)),
        font_family=draw(font_families),
        size=draw(_column(n, st.floats(0, 500))),
        anchor=draw(st.sampled_from(pw.TextAnchor)),
        baseline=draw(st.sampled_from(pw.TextBaseline)),
        **draw(_colored(n)),  # type: ignore
    )


def batches() -> st.SearchStrategy[pw.Node]:
    return st.one_of(
        circle_batches(), line_batches(), rect_batches(), polyline_batches(), text_batches()
    )


def shapes() -> st.SearchStrategy[pw.Node]:
    return st.one_of(
        rects(),
        circles(),
        ellipses(),
        lines(),
        polylines(),
        polygons(),
        path_shapes(),
        text_nodes(),
    )


def nodes(max_leaves: int = 12) -> st.SearchStrategy[pw.Node]:
    """Any node, including nested groups (bounded tree size)."""
    leaves = st.one_of(shapes(), batches())
    return st.recursive(
        leaves,
        lambda children: st.builds(
            pw.Group,
            st.lists(children, max_size=4),
            transform=affines(),
            style=styles(),
        ),
        max_leaves=max_leaves,
    )


def documents() -> st.SearchStrategy[pw.Document]:
    size = st.floats(min_value=1e-3, max_value=1e5, allow_nan=False)
    return st.builds(
        pw.Document,
        size,
        size,
        children=st.lists(nodes(), max_size=5),
        background=st.one_of(st.none(), colors()),
        view_box=st.one_of(st.none(), bboxes(positive=True)),
    )


def limits() -> st.SearchStrategy[pw.Limits]:
    """Valid Limits: every field a positive int, some left at the default."""
    from dataclasses import fields

    pos = st.integers(min_value=1, max_value=2**40)
    return st.fixed_dictionaries({}, optional={f.name: pos for f in fields(pw.Limits)}).map(
        lambda kw: pw.Limits(**kw)
    )


# --- SVG I/O (M2) -------------------------------------------------------------

xml_texts = st.text(
    alphabet=st.one_of(
        st.sampled_from(" \t\n\r&<>\"']]>"),
        st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="￾￿"),
    ),
    max_size=20,
)
"""Text content heavy on whitespace and XML metacharacters (all valid in the model)."""


def xml_text_nodes() -> st.SearchStrategy[pw.Text]:
    return st.builds(pw.Text, coords, coords, xml_texts, style=styles())


@st.composite
def xml_text_batches(draw: st.DrawFn) -> pw.TextBatch:
    n = draw(st.integers(0, 6))
    return pw.TextBatch(
        x=draw(st.lists(coords, min_size=n, max_size=n)),
        y=0,
        texts=draw(st.lists(xml_texts, min_size=n, max_size=n)),
        size=draw(_column(n, st.floats(0, 500))),
    )


def svg_documents() -> st.SearchStrategy[pw.Document]:
    """Documents for SVG round trips: ``documents()`` plus whitespace-heavy text."""
    size = st.floats(min_value=1e-3, max_value=1e5, allow_nan=False)
    extra = st.one_of(xml_text_nodes(), xml_text_batches())
    return st.one_of(
        documents(),
        st.builds(pw.Document, size, size, children=st.lists(extra, max_size=4)),
    )


# Any float the model accepts, including extremes, subnormals and -0.0.
extreme_floats = st.floats(allow_nan=False, allow_infinity=False)
extreme_lengths = st.floats(min_value=0, allow_nan=False, allow_infinity=False)

svg_font_families = st.text(
    alphabet=st.one_of(
        st.sampled_from(" &<>\"';:,"),
        st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="￾￿"),
    ),
    min_size=1,
    max_size=12,
).filter(lambda s: bool(s.strip()))
"""Font family names heavy on XML and CSS metacharacters (all valid in the model)."""


def extreme_svg_documents() -> st.SearchStrategy[pw.Document]:
    """Small documents with extreme coordinates and odd font family names."""
    text = st.builds(
        pw.Text,
        extreme_floats,
        extreme_floats,
        xml_texts,
        font_family=svg_font_families,
        size=extreme_lengths,
    )
    leaf = st.one_of(
        text,
        st.builds(pw.Circle, extreme_floats, extreme_floats, extreme_lengths),
        st.builds(pw.Line, extreme_floats, extreme_floats, extreme_floats, extreme_floats),
        st.builds(
            pw.CircleBatch,
            cx=st.lists(extreme_floats, max_size=4),
            cy=extreme_floats,
            r=extreme_lengths,
        ),
        st.builds(
            lambda xs, fam: pw.TextBatch(x=xs, y=0, texts=["a"] * len(xs), font_family=fam),
            st.lists(extreme_floats, max_size=3),
            svg_font_families,
        ),
    )
    size = st.floats(min_value=5e-324, allow_nan=False, allow_infinity=False)
    return st.builds(pw.Document, size, size, children=st.lists(leaf, max_size=4))


# --- raw polygon contours for the scanline rasterizers ---


@st.composite
def raster_contours(
    draw: st.DrawFn,
    width: int,
    height: int,
    max_contours: int = 4,
    max_vertices: int = 10,
    *,
    far: bool = True,
) -> list[list[float]]:
    """Contours (flat x, y lists) that stress a scanline rasterizer on a width x height canvas.

    Coordinates favor the cases where rasterizers go wrong: pixel and
    half-pixel boundaries, the canvas border (0 and width) and just inside
    or outside it, values one ulp apart, far off-canvas and huge values
    (unless ``far`` is false);
    vertices often repeat the previous x or y (vertical edges, horizontal
    segments that join separate parts of a row), and contours are often
    reused (coincident and overlapping edges).
    """

    def axis(limit: int) -> st.SearchStrategy[float]:
        exact = st.integers(-2 * 2, 2 * (limit + 2)).map(lambda k: k / 2)
        near = st.sampled_from([0.0, float(limit)]).flatmap(
            lambda b: st.sampled_from([b, b + 1e-12, b - 1e-12, b + 5e-324])
        )
        free = st.floats(-2.0, limit + 2.0, allow_nan=False)
        huge = [-1e30, -1e6, limit + 1e6, 1e30]
        if not far:
            return st.one_of(exact, exact, near, free, free)
        return st.one_of(exact, exact, near, free, free, st.sampled_from(huge))

    xs, ys = axis(width), axis(height)
    out: list[list[float]] = []
    for _ in range(draw(st.integers(1, max_contours))):
        if out and draw(st.integers(0, 4)) == 0:
            out.append(list(draw(st.sampled_from(out))))
            continue
        pts: list[float] = []
        for _ in range(draw(st.integers(3, max_vertices))):
            same = draw(st.integers(0, 5)) if pts else 5
            x = pts[-2] if same == 0 else draw(xs)
            y = pts[-1] if same in (1, 2) else draw(ys)
            pts += [x, y]
        out.append(pts)
    return out


# --- raw display lists with Glyphs ops (DISPLAYLIST.md 4, "Glyphs") ---


@st.composite
def _glyph_outline(draw: st.DrawFn) -> tuple[int, int, list[list[float]]]:
    """A mask size and contours whose vertices lie in [0, w - 15/16] x [0, h - 15/16]."""
    w = draw(st.one_of(st.integers(1, 9), st.sampled_from([1, 2, 16, 40])))
    h = draw(st.one_of(st.integers(1, 9), st.sampled_from([1, 2, 16, 40])))

    def coord(limit: float) -> st.SearchStrategy[float]:
        exact = st.sampled_from([v for v in (0.0, limit, limit / 2, 0.5, 1.0) if v <= limit])
        return st.one_of(exact, st.floats(0.0, limit, width=32))

    contours = draw(
        st.lists(
            st.lists(st.tuples(coord(w - 15 / 16), coord(h - 15 / 16)), min_size=1, max_size=6),
            max_size=3,
        )
    )
    return w, h, [[v for p in c for v in p] for c in contours]


@st.composite
def glyph_display_lists(draw: st.DrawFn) -> tuple[object, int, int]:
    """(DisplayList, width, height): Glyphs ops (sometimes sharing a table) on small canvases.

    Positions run from left of / above the canvas to past it, labels hold
    any glyphs (also overlapping ones, where the clamped sum matters), and
    some ops sit in a layer or follow a polygon fill.
    """
    from prawn.lower.displaylist import Builder, FillBatch, PaintColumn

    width = draw(st.integers(4, 40))
    height = draw(st.integers(4, 40))
    bg = draw(st.one_of(st.none(), colors()))
    b = Builder(float(width), float(height), bg)
    outlines = draw(st.lists(_glyph_outline(), min_size=1, max_size=4))
    table = b.glyph_table(
        array.array("I", [o[0] for o in outlines]),
        array.array("I", [o[1] for o in outlines]),
        array.array("I", [len(o[2]) for o in outlines]),
        array.array("I", [len(c) // 2 for o in outlines for c in o[2]]),
        array.array("f", [v for o in outlines for c in o[2] for v in c]),
    )
    rgba = st.builds(
        lambda c, a: bytes([*c, a]),
        st.tuples(*[st.integers(0, 255)] * 3),
        st.one_of(st.integers(0, 255), st.just(255)),
    )
    pos = st.integers(-16 * 50, 16 * 45)
    layer = draw(st.booleans())
    if draw(st.booleans()):
        fb = FillBatch()
        fb.add(draw(rgba), 0, [[0, 0, width / 2, 1, 3, height - 0.5]])
        b.fill_polygons(fb)
    if layer:
        b.layer_begin(draw(st.floats(0.0, 1.0)))
    for _ in range(draw(st.integers(1, 2))):
        counts = draw(st.lists(st.integers(0, 4), min_size=0, max_size=4))
        n = sum(counts)
        if draw(st.booleans()):
            paint = PaintColumn.shared(draw(rgba))
        else:
            paint = PaintColumn.per_item(b"".join(draw(rgba) for _ in counts))
        clustered = draw(st.booleans())  # neighbours, like the glyphs of a label
        x0, y0 = draw(pos), draw(pos)
        xs = [x0 + 16 * 3 * i + draw(st.integers(-20, 20)) if clustered else draw(pos)
              for i in range(n)]  # fmt: skip
        ys = [y0 + draw(st.integers(-20, 20)) if clustered else draw(pos) for _ in range(n)]
        b.glyphs(
            table,
            paint,
            draw(st.integers(0, 1)),
            array.array("I", counts),
            array.array("I", [draw(st.integers(0, len(outlines) - 1)) for _ in range(n)]),
            array.array("i", xs),
            array.array("i", ys),
        )
    if layer:
        b.layer_end()
    return b.finish(), width, height


# --- dense polylines (for polyline simplification) ---


@st.composite
def _dense_piece(draw: st.DrawFn, x0: float, y0: float) -> list[tuple[float, float]]:
    """One piece of a dense polyline starting after (x0, y0): points only, not the start."""
    kind = draw(st.sampled_from(["smooth", "collinear", "zigzag", "spike", "back", "jitter"]))
    n = draw(st.integers(1, 40))
    step = draw(st.floats(0.001, 2.0))
    ang = draw(st.floats(-3.2, 3.2))
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy, dx
    pts: list[tuple[float, float]] = []
    if kind == "smooth":
        amp = draw(st.floats(0.0, 20.0))
        freq = draw(st.floats(0.0, 0.5))
        phase = draw(st.floats(0.0, 6.3))
        noise = draw(st.sampled_from([0.0, 0.0, 1e-4, 0.01]))
        rng = draw(st.randoms(use_true_random=False))
        base = amp * math.sin(phase)
        for i in range(1, n + 1):
            t = i * step
            off = amp * math.sin(phase + freq * t) - base + rng.uniform(-noise, noise)
            pts.append((x0 + dx * t + nx * off, y0 + dy * t + ny * off))
    elif kind == "collinear":
        rep = draw(st.booleans())
        for i in range(1, n + 1):
            p = (x0 + dx * i * step, y0 + dy * i * step)
            pts.append(p)
            if rep:
                pts.append(p)
    elif kind == "zigzag":
        amp = draw(st.floats(0.0, 0.2))
        for i in range(1, n + 1):
            off = amp if i % 2 else -amp
            pts.append((x0 + dx * i * step + nx * off, y0 + dy * i * step + ny * off))
    elif kind == "spike":
        h = draw(st.floats(-5.0, 5.0))
        pts.append((x0 + dx * step + nx * h, y0 + dy * step + ny * h))
        pts.append((x0 + 2 * dx * step, y0 + 2 * dy * step))
    elif kind == "back":
        k = draw(st.integers(1, n))
        for i in range(1, n + 1):
            t = (i if i <= k else 2 * k - i) * step
            pts.append((x0 + dx * t, y0 + dy * t))
    else:
        rng = draw(st.randoms(use_true_random=False))
        for _ in range(n):
            x0 += rng.uniform(-step, step)
            y0 += rng.uniform(-step, step)
            pts.append((x0, y0))
    return pts


@st.composite
def dense_polylines(draw: st.DrawFn, max_pieces: int = 6) -> tuple[list[float], list[float]]:
    """x and y lists of a polyline made of dense pieces: smooth curves (with or
    without noise), collinear runs (with repeated points), zigzags, spikes,
    pieces that double back on themselves and random jitter."""
    x = draw(st.floats(-100.0, 100.0))
    y = draw(st.floats(-100.0, 100.0))
    xs, ys = [x], [y]
    for _ in range(draw(st.integers(1, max_pieces))):
        for px, py in draw(_dense_piece(xs[-1], ys[-1])):
            xs.append(px)
            ys.append(py)
    return xs, ys
