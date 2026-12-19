# prawn — High-Level Design

Status: **draft v0.1** · Date: 2026-12-11

prawn is a Python library for drawing 2D geometric primitives at high speed.
It has one fixed public API and a validated in-memory SVG model. Rasterization
is done by interchangeable backends: pure Python first, then Rust, AVX-512,
OpenGL, Intel AMX and AVX2. All backends must pass one shared conformance test suite.

---

## 1. Goals and non-goals

### Goals

1. **Throughput on many simple primitives.** The main workload is large
   counts of lines, circles, rectangles, polylines and polygons, as in plots,
   scatter plots, point clouds and synthetic ML datasets. The API and data
   layout are designed around batches, not single objects.
2. **One stable API.** It is frozen at 1.0, and an automated API snapshot test
   enforces it (§9.5). Adding a faster backend never changes user code.
3. **SVG as the model and as an output.** The library's model is a validated
   subset of SVG. It can be serialized to SVG text and parsed back.
4. **Pluggable rasterizers.** Backends are tested against a pure Python
   reference with tolerance-based image comparison.
5. **Zero runtime dependencies for the core.** `pip install prawn` pulls in
   only the standard library. Accelerated backends ship as separate, optional
   distributions.
6. **Safe by default.** Untrusted SVG input is parsed strictly and with
   hardening. The repository never contains secrets.

### Non-goals (v1)

- Gradients, patterns, clip paths, masks, filters, images and CSS
  stylesheets. The model leaves room for them later (§4.7). Text *is* in v1
  (§4.6).
- Full SVG 1.1/2 conformance. prawn reads *its subset* of SVG and rejects or
  drops the rest explicitly, never silently.
- Animation, interactivity and a GUI toolkit.

---

## 2. Architecture overview

```
           ┌─────────────────────────── public API (frozen) ───────────────────────────┐
user code ─▶  Canvas builder  ·  batch calls (circles, lines, …)  ·  prawn.svg.parse()  │
           └──────────────┬─────────────────────────────────────────────┬─────────────┘
                          ▼                                             │
                 ┌─────────────────┐   serialize    ┌──────────┐        │ parse + validate
                 │  Model (IR)     │ ─────────────▶ │ SVG text │ ◀──────┘
                 │  validated,     │ ◀───────────── └──────────┘
                 │  immutable      │     parse
                 └────────┬────────┘
                          │ lower (backend-independent)
                          ▼
                 ┌─────────────────┐   transforms applied, Béziers flattened,
                 │  Display list   │   strokes expanded, batches kept columnar
                 └────────┬────────┘
                          │ render(display_list, target)
     ┌──────────┬─────────┼──────────┬─────────────┬────────────┐
     ▼          ▼         ▼          ▼             ▼            ▼
 reference   rust      rust-avx512  rust-amx      gl         (future)
 (pure Py)   (scalar)  rust-avx2    (experimental) (GPU)
                       rust-neon
                       (SIMD)
     └──────────┴─────────┴──────────┴─────────────┴────────────┘
                          ▼
                     prawn.Image (RGBA8, premultiplied) ──▶ PNG / PPM / buffer
```

### 2.1 SVG is the model, not a text round trip

The request was "SVG as an intermediary". The design takes that to mean an
**in-memory, validated SVG model** (a typed DOM for prawn's SVG subset). It
does *not* mean writing SVG text and parsing it again before every render.
Formatting and re-parsing millions of circles would make the text step the
bottleneck. So:

- The **model** is the intermediate representation. It has exactly SVG's
  semantics and maps one-to-one onto SVG elements.
- **SVG text** is a lossless serialization of the model (`to_svg()`), and an
  input format (`prawn.svg.parse()`).
- Rasterizers never see SVG text. They consume a **display list** lowered from
  the model.

---

## 3. Public API

This is the API that gets frozen. Since 0.9 (milestone M5) it is a freeze
candidate: the exact surface, every public name with its signature, is
recorded in `tests/api/public_api.txt` (§9.5), and the sketch below uses
only that API.

```python
import prawn as pw

c = pw.Canvas(800, 600, background="white")  # background, view_box, limits: keyword-only

# Single primitives: SVG semantics, keyword-only style arguments
c.rect(10, 10, 200, 100, fill="#3a7", stroke=pw.Stroke("black", width=2))
c.circle(400, 300, 50, fill=pw.Color.from_floats(1.0, 0.2, 0.2, 0.8))
c.line(0, 0, 800, 600, stroke=pw.Stroke("blue", width=1.5, cap="round"))
c.polygon([(10, 10), (60, 10), (35, 50)], fill="gold", fill_rule="evenodd")
c.path(
    pw.Path().move_to(0, 0).cubic_to(50, 0, 50, 100, 100, 100).close(), fill=None, stroke="black"
)
c.text(400, 40, "Δt = 3.2 ms", font="sans-serif", size=14, anchor="middle", fill="black")

# Batched primitives: the fast path. Takes sequences or buffer-protocol
# arrays (array.array, memoryview, NumPy arrays) without depending on NumPy.
c.circles(cx=xs, cy=ys, r=3.0, fill="steelblue")  # scalar broadcasts
c.circles(cx=xs, cy=ys, r=rs, fill=colors_rgba_u8)  # per-item columns
c.lines(x1=a, y1=b, x2=c_, y2=d, stroke=pw.Stroke("black", width=0.5))
c.rects(x=xs, y=ys, w=ws, h=hs, fill=fills)
c.polylines(x=vx, y=vy, counts=counts, stroke="black", fill=None)  # counts: vertices each
c.texts(x=xs, y=ys, texts=labels, size=10)  # batched labels for plots

# Groups: transform, opacity and inherited style
with c.group(transform=pw.Affine.translate(100, 0) @ pw.Affine.rotate(30), opacity=0.5):
    c.circle(0, 0, 10, fill="red")

doc: pw.Document = c.document  # immutable, validated model
svg: str = c.to_svg()  # serialization; to_svg(text="outlines") writes text as paths
img: pw.Image = c.render(backend="auto", antialias=True)  # tolerance=0.1 px
img.save_png("out.png")  # stdlib-only PNG encoder (zlib + struct)
arr = numpy.asarray(img)  # (height, width, 4) uint8 view, premultiplied, no copy

doc2 = pw.svg.parse(svg, strict=True)  # parse + validate untrusted input
pw.render(doc2, backend="reference")  # or a backend object, e.g. ReferenceBackend(threads=4)
pw.backends.available()  # ['reference'], plus installed native backends

# Fonts: the bundled Noto Sans or a user font, by family name or as a Font
font = pw.Font.load("MyFont.otf")  # parsed and validated (untrusted input)
c.text(10, 580, "Hello", font=font, size=24)  # registered under font.family if free
m = pw.Font.default().measure("Δt = 3.2 ms", 14)  # width, ascent, descent, ink bbox
```

### API principles

- **Batches are first-class.** A batch call stores its data as columns, one
  flat `array.array('d')` per attribute. It does not create one Python object
  per primitive. That is the only way the pure Python core stays usable at
  10⁶ primitives, and it lets accelerated backends take the buffers without
  copying.
- **Broadcasting.** Any batch attribute can be a scalar or a column of length
  N. Mismatched lengths raise `ValidationError` (a `ValueError`) at the call
  site.
- **Keyword-only style.** `fill=`, `stroke=`, `stroke_width=`, `opacity=`,
  `fill_rule=`, `fill_opacity=`, `stroke_opacity=`, and the text options
  `font=`, `size=`, `anchor=`, `baseline=`, are keyword-only on every
  `Canvas` method (and `background=`, `view_box=`, `limits=` on `Canvas`
  itself). Positional arguments are geometry only. Left out, a style
  argument inherits from the enclosing group; `None` means no paint.
  Strings are parsed once into typed values (`Color`, `Stroke`).
  `Color(r, g, b, a=255)` takes ints in 0..255; floats in [0, 1] go through
  `Color.from_floats`, so the two are never confused.
- **Names follow the model.** Canvas arguments are named after the fields
  of the node they build (`Canvas.circles(cx, cy, r)` builds
  `CircleBatch(cx=, cy=, r=)`, `Canvas.texts(x, y, texts)` builds
  `TextBatch(texts=)`), and the model follows SVG. The one exception is
  `font=`, which takes more than the node's `font_family` string.
- **Fonts by name or object.** `font=` is a family name (or CSS-style
  list), resolved through the `prawn.font` registry when text is rendered
  or written as outlines, or a `prawn.Font`. The node stores
  `font.family`; the canvas registers the font under that name if the name
  is free, and accepts it if the name already resolves to the same font
  (the same object, or a font parsed from the same bytes). It never
  replaces a different registered font, which would change how other
  documents render: that raises `ValidationError`, and the remedy is
  `prawn.font.register(font, "Own Name")` with `font="Own Name"`. The
  registry is per process, so a document sent to another process needs its
  fonts registered there too. `Font` has no public constructor: fonts come
  from `Font.default()` and `Font.load(...)`.
- **Return values.** Every drawing call returns the node it added;
  `group()` is a context manager. `Canvas.render` and `prawn.render`
  return a new `Image`.
- **Same output on every backend.** The `backend=` argument changes speed,
  never meaning. Visual output is identical within the conformance tolerance
  (§9).
- **Errors.** One exception hierarchy: `prawn.PrawnError` ⊃
  `ValidationError` (bad input, carries a path to the offending node or
  attribute), `SvgParseError`, `FontError` (a malformed or unsupported font
  file, or an unknown family at render time; defined in `prawn.font`, also
  exported as `prawn.FontError`), `UnsupportedFeatureError`,
  `BackendUnavailableError`, `ImageDecodeError` (a malformed or unsupported
  PNG file). Warnings: `prawn.svg.SvgWarning` (lenient parsing) and
  `prawn.font.MissingGlyphWarning`.

---

## 4. The model (`prawn.model`)

Immutable, validated classes (`@dataclass(frozen=True, slots=True)`) that
mirror the supported SVG subset.

### 4.1 Nodes

| Node        | SVG element      | Fields                                  |
|-------------|------------------|-----------------------------------------|
| `Document`  | `<svg>`          | width, height (> 0), view_box, background, children |
| `Group`     | `<g>`            | children, transform, style (opacity is `style.opacity`) |
| `Rect`      | `<rect>`         | x, y, w, h, rx, ry, style               |
| `Circle`    | `<circle>`       | cx, cy, r, style                        |
| `Ellipse`   | `<ellipse>`      | cx, cy, rx, ry, style                   |
| `Line`      | `<line>`         | x1, y1, x2, y2, style                   |
| `Polyline`  | `<polyline>`     | points, style                           |
| `Polygon`   | `<polygon>`      | points, style                           |
| `PathShape` | `<path>`         | path (a `prawn.Path`: segments M, L, H, V, C, S, Q, T, A, Z), style |
| `Text`      | `<text>`         | x, y, content, font_family, size, anchor, baseline, style |
| `CircleBatch` | `<g data-prawn-batch="…">` of `<circle>` | columns cx, cy, r; style; fill_colors, stroke_colors |
| `LineBatch` | … of `<line>`    | columns x1, y1, x2, y2; style; per-item colors |
| `RectBatch` | … of `<rect>`    | columns x, y, w, h; style; per-item colors |
| `PolylineBatch` | … of `<polyline>` | columns x, y (all vertices), counts (vertices per polyline); style; per-item colors |
| `TextBatch` | … of `<text>`    | columns x, y, size; texts (tuple of str); font_family, anchor, baseline; style; per-item colors |

The node for `<path>` is called `PathShape` so that `prawn.Path` can be the
immutable path *geometry* value type, which is built fluently
(`Path().move_to(0, 0).line_to(1, 1).close()`, O(N) for N segments) and is
also used by text outlines and the lowering pass. As in SVG, a `Rect`
radius that is not given equals the other one (`Rect(..., rx=3)` has
circular corners; both default to 0). `Path.arc_to` takes its two flags as
True/False, 0/1 or 0.0/1.0; they are typed `float` so that
`arc_to(*segment.args)` round-trips, and stored as 0.0 or 1.0. A `Text`
holds one string, `content` (the element's character data); a `TextBatch`
holds its column of strings as `texts`, the plural the batch fields and
`Canvas.texts(texts=)` use (decided in the 0.9 review). Group opacity is
`Group.style.opacity` (also exposed as `Group.opacity`), the same property
as a shape's `opacity`. Shapes carry no transform of their own; transforms
live on groups.

Batch columns are read-only float64 `memoryview`s over private `bytes`
objects, so the model stays immutable (even through `memoryview.obj`) and
backends can take the buffers without copying. Column inputs may be
scalars, sequences, or buffers of any int or float format (float16/32/64,
native byte order, any strides, as NumPy produces for slices such as
`a[:, 0]`). A 2-D buffer is accepted as a column only if it is really
one-dimensional, shaped (N, 1) or (1, N); an (N, 2) array is rejected
rather than silently flattened. `Polyline`/`Polygon` points may be given as
an (N, 2) buffer. Batch nodes compare by value but are not hashable; they
(and `Path`) pickle, re-validating on load, so documents can be sent to
worker processes. Per-item colors are `bytes` of RGBA8 (straight alpha), 4 per
item; when `fill_colors` is set, `style.fill` is `INHERIT`, and when
`stroke_colors` is set, `style.stroke` is `INHERIT` or a `Stroke` whose
paint is `INHERIT` (it carries width, caps and dashes).

Batch nodes are a prawn extension. They **serialize as ordinary SVG
elements** inside a marked `<g>`, so any SVG viewer shows them correctly.
prawn's parser can re-coalesce a marked group into a batch. Unmarked groups
of circles stay individual nodes.

### 4.2 Style

- `Paint`: `Color` (sRGB, 8-bit per channel, straight alpha in the model) or
  `None` (no paint, SVG `none`). Gradients will be a later `Paint` variant.
- Every inherited property can also be `INHERIT` (the default in `Style`):
  "not specified on this node". This keeps "no paint" (`None`) distinct
  from "unspecified", which SVG needs: an unspecified fill inherits from the
  parent group, or is black at the root. `opacity` is not inherited in SVG,
  so it is always a number (default 1).
- `Stroke`: paint (a `Color`, or `INHERIT`), width ≥ 0, cap ∈ {butt,
  round, square}, join ∈ {miter, round, bevel}, miter_limit ≥ 1, dash array
  (finite, non-negative, not all zero), dash offset. `Style(stroke=None)`
  means no stroke.
- `fill_rule` ∈ {nonzero, evenodd}; `opacity`, `fill_opacity` and
  `stroke_opacity` are all in [0, 1].
- Inheritance follows SVG: the model stores what was specified, and the
  lowering pass resolves inherited values.

### 4.3 Geometry types

`Affine` (2×3 matrix, composition with `@`, the usual constructors), `Point`,
`BBox`. All coordinates are float64 in the model.

### 4.4 Validation

Validation happens **once, at construction**, so every model object that
exists is valid. Rules:

- Numbers are finite (no NaN or ±inf). Lengths and radii are ≥ 0. Opacities
  are in [0, 1]. Enums are members of their set.
- Paths are well formed: they start with a move, arc flags are 0 or 1, and
  segment arity is correct.
- Batches: column lengths agree or broadcast, and dtypes can be converted.
  Batch validation runs as one vectorized pass over the column, which a
  native backend can later accelerate. There is no per-item Python object.
- Limits that guard against hostile input: maximum document size (nodes),
  nesting depth, path segments, batch length, text length, SVG bytes,
  font bytes, the vertices one lowering call may generate and the pixels of
  an image (rendered, constructed or decoded from PNG). They are configurable through `prawn.Limits`, with sane
  defaults. The limits in effect come from a context variable (per thread
  and per task): `with pw.Limits(max_depth=16).use(): ...` sets them for a
  block, and `Canvas(..., limits=...)` for one canvas.
- Errors are `ValidationError` with a location, for example
  `Document.children[3].style.stroke.width: must be >= 0, got -1.0`. The
  path is rooted at the object being built: `Stroke(...)` reports
  `Stroke.width`, and the Canvas reports paths into the document.
- Numbers are `int` or `float` (or another `numbers.Real`); `bool` is
  rejected where a number is expected.

There is no `validate=False` escape hatch in v1. If profiling shows
validation dominates, we add a trusted fast path for batches only.

### 4.5 SVG I/O (`prawn.svg`)

```python
svg: str = pw.svg.to_svg(doc)  # also Canvas.to_svg()
doc = pw.svg.parse(svg_text_or_bytes, strict=True, limits=None)
doc, warnings = pw.svg.parse_with_warnings(data, limits=None)  # always lenient
```

- **Writer.** Deterministic output: stable attribute order, shortest
  round-trip float formatting (`repr`), and no timestamps. This makes SVG
  output usable for golden tests. Details:
  - Attributes come in a fixed order per element: geometry, then text
    properties, then style (`fill fill-opacity fill-rule stroke stroke-width
    stroke-linecap stroke-linejoin stroke-miterlimit stroke-dasharray
    stroke-dashoffset stroke-opacity opacity`). Unspecified (`INHERIT`)
    properties are omitted, `None` paint is `"none"`. Numbers are `repr`
    with a trailing `.0` dropped (`1`, `0.5`, `1e+20`; both zeros are `0`).
    Colors are `#rrggbb`, or `#rrggbbaa` when not opaque.
  - Transforms are `translate(e f)` for pure translations, otherwise
    `matrix(a b c d e f)`. Path data uses absolute commands only.
  - A `Stroke` writes only the geometry properties that differ from the
    values an SVG viewer would inherit at that element, except that a
    `Stroke` whose paint is `INHERIT` always writes `stroke-width`, which is
    how the reader tells it apart from an unspecified stroke. In SVG each
    stroke property inherits on its own, while a model `Stroke` carries its
    whole geometry (`Stroke("red")` inside a group with `Stroke(INHERIT, 2)`
    has width 1, as lowering draws it), so the writer writes `stroke-width="1"`
    there and the reader fills properties an element does not set from the
    inherited ones. Both sides then agree with SVG viewers.
  - `Document.background` is a first child `<rect data-prawn-background="true">`
    covering the viewBox (or the canvas), so every viewer shows it. The
    reader takes it as the background only in exactly that form (first child
    of the root, `x y width height` covering the viewBox or canvas, and
    nothing but a `fill` color); any other marked rect is an ordinary `Rect`
    and the marker is reported as unsupported.
  - The viewBox width and height are chosen so that `x0 + width == x1`
    exactly in float64, so the `BBox` survives the round trip.
  - Batches are `<g data-prawn-batch="circle|line|rect|polyline|text">`
    holding plain elements. The shared style (and, for text, `font-family`,
    `text-anchor`, `dominant-baseline`) is on the group; each item has its
    geometry and its per-item `fill`/`stroke` color. **Batch opacity applies
    to the batch as a whole**, like a group's opacity (a layer when several
    items overlap, §6), so it is written on the group, as lowering draws it.
    An empty batch also writes `data-prawn-colors="fill stroke"` (which
    per-item color columns exist) on the group, since it has no items to
    carry them.
  - `Text` is `<text>` with escaped content; `xml:space="preserve"` is added
    when the content would change under SVG whitespace collapsing.
    `to_svg(text="outlines")` (also `Canvas.to_svg(text=...)`) writes the
    glyph outlines instead: a `Text` becomes a `<path>` with its style, a
    `TextBatch` a `<g>` with the batch style holding one `<path>` per label
    (with its per-item colors), and text that draws nothing is left out.
    Fonts are resolved through the `prawn.font` registry, so an unknown
    `font_family` raises `FontError`; the default output never looks at fonts.
  - The writer uses an explicit stack, so deep documents cannot hit
    Python's recursion limit.
- **Reader.** It is built directly on the stdlib's expat binding
  (`pyexpat`, the parser under `xml.etree`) so the model can be built while
  streaming: no intermediate element tree, no recursion, and limits are
  checked as the document grows. Hardening:
  - The input size is checked against `Limits.max_svg_bytes` first. Bytes
    are decoded by prawn (UTF-8, UTF-16 with BOM, or ISO-8859-1 when
    declared; anything else is rejected), so the next check sees the real
    text even for UTF-16 input.
  - Any `<!DOCTYPE` or `<!ENTITY` in the text is rejected before parsing
    (this guards against XXE and billion-laughs attacks without
    `defusedxml`; the price is that such a string inside a comment is
    rejected too). As a second line of defense the expat handlers for
    doctype, entity and external-entity declarations raise, and parameter
    entity parsing is off.
  - Nothing is ever fetched: `<use>`, `<image>`, `href` and `url(...)` are
    unsupported.
  - `Limits` are enforced during streaming: nesting depth (also below
    unsupported, skipped elements), node count (every element outside a
    batch counts), batch length, text length and path segments. A limit
    violation is an `SvgParseError` in both modes, as is malformed XML.
- **Supported subset.** Root `<svg>` (`width`, `height` default to the
  viewBox size; `viewBox`; `version`; `preserveAspectRatio="xMidYMid
  meet"`), `<g>`, the shape elements of §4.1 and `<text>` (character data
  only; no `<tspan>`, no coordinate lists). Style properties may be
  presentation attributes or `style=""` declarations (which win); CSS
  comments, escapes and `!important` are unsupported. Lengths are plain
  numbers or `px`. Numbers follow the SVG grammar exactly (no `nan`, `inf`,
  `1_000` or non-ASCII digits; overflow to infinity is an error).
  Transform lists and the full path data grammar are supported (relative
  commands, implicit repeated commands, numbers and arc flags without
  separators such as `a1 1 0 00 1 1`); negative arc radii are made
  positive, as SVG specifies. Opacities may be percentages and are clamped
  to [0, 1]; `stroke-dasharray` of all zeros means solid; `inherit` means
  "not specified" (for the text properties too); `dominant-baseline="auto"`
  is `alphabetic`.
  Faithful rewrites that need no warning: a `transform` on a shape wraps the
  shape in a `Group`; style on the root `<svg>` wraps the children in a
  `Group`; `transform` on a batch group wraps the batch in a `Group`, and
  `opacity` on it is the batch's opacity. `<text>` content is whitespace-collapsed as
  in SVG 1.1 unless `xml:space="preserve"`, in which case it is kept
  verbatim (SVG 1.1 would turn newlines into spaces; prawn keeps them so
  `Text.content` round-trips). Text inside other elements is ignored if it
  is whitespace, else unsupported. `font-family` is not checked against the
  registered fonts: every valid `Document` round-trips, whatever family its
  text names, and the family is resolved when text is lowered or written
  as outlines (§4.6).
- **Strictness.** With `strict=True` (the default), valid SVG outside the
  subset (an element, attribute, property, unit or value) raises
  `UnsupportedFeatureError`; malformed values (bad numbers, colors,
  transforms, path data) raise `SvgParseError`. Messages start with a
  location such as `/svg/g[1]/circle[0]@r` (element names with their index
  among the parent's element children, then the attribute). With
  `strict=False`, unsupported or malformed parts are dropped (an attribute
  falls back to its default; an unsupported element is skipped with its
  subtree; path data keeps the segments before the first error, as SVG
  renders them) and each drop is reported as a `prawn.svg.SvgWarning`
  (a `UserWarning` with `location` and `message`). `parse(strict=False)`
  issues them through `warnings.warn`; `parse_with_warnings` returns them as
  a list. To bound memory on hostile input, at most 1000 warnings are kept
  (then one more says how many were not reported), and messages that quote
  input values are cut to 300 characters. A marked batch group that cannot be coalesced (a foreign element,
  `fill="none"` on an item, per-item colors on only some items, an item with
  an `opacity` of its own, or values the batch rejects) is an error in strict
  mode and becomes an ordinary `Group` of individual nodes in lenient mode.
- **Round-trip property.** `parse(to_svg(doc)) == doc` for every valid
  `doc`. This is tested property-based (§9.1), and `to_svg(parse(s)) == s`
  for writer output.

### 4.6 Text

Text is part of v1, so its API is designed before the freeze.

**Decided**

- **Fonts.** One openly licensed font (SIL Open Font License, which is
  compatible with any license prawn picks later) ships inside the package as
  the default, so text renders identically on every machine. Proposed: Noto
  Sans. Users can also load their own `.ttf` / `.otf` files. There is no
  system font lookup, because it would make output machine-dependent.
- **SVG output.** Text is written as real `<text>` elements by default
  (selectable, searchable, small). An option, `to_svg(text="outlines")`,
  converts text to `<path>` outlines that look exactly like the raster output.

- **Writing systems (v1).** Western scripts, left to right: Latin
  (including accented letters), Greek and Cyrillic, plus digits, punctuation
  and common symbols (math, arrows, units). Shaping is character → glyph
  mapping, kerning and standard ligatures. The API takes any Unicode `str`.
  A character the font has no glyph for is drawn as the font's `.notdef`
  glyph (usually a box) and reported in a warning, never dropped silently.
  CJK works if the user loads a font that covers it. Right-to-left and
  complex scripts (Arabic, Hebrew, Indic) are out of scope for v1. They can
  be added later, for example as an optional native shaper, without changing
  the API.

**API sketch**

```python
font = pw.Font.default()  # bundled font
font = pw.Font.load("MyFont.otf")  # user font, parsed and validated
c.text(
    100, 50, "Δt = 3.2 ms", font=font, size=14, fill="black", anchor="middle", baseline="alphabetic"
)  # font=: a family name or a Font (§3)
c.texts(x=xs, y=ys, texts=labels, size=10)  # batched labels for plots
m = font.measure("Δt = 3.2 ms", size=14)  # width, ascent, descent, bbox
```

`measure()` is essential for plot layout, so it is part of the core API.

**Pipeline.** Text never reaches a backend as text:

1. *Font parsing* (`prawn.font`, pure Python): the sfnt container and the
   `cmap`, `head`, `hhea`, `hmtx`, `maxp`, `loca`/`glyf` (TrueType quadratic
   outlines), `CFF` (cubic outlines), `kern`/`GPOS` (kerning) and `GSUB`
   (ligatures) tables. Fonts are untrusted input: every offset and length is
   bounds-checked, `Limits.max_font_bytes` caps the file size, and fixed
   internal caps bound the work per glyph (details below).
2. *Shaping*: characters → glyph IDs and positions (mapping, kerning,
   standard ligatures).
3. *Lowering*: filled labels become `Glyphs` ops (glyph masks, below):
   each glyph an outline flattened once per font, size and device linear
   transform, placed on a 1/16 px grid, so backends rasterize each
   (outline, subpixel offset) once per render and blend it wherever it
   occurs. Other text (stroked, overlapping glyphs, huge glyphs) becomes
   paths, which follow the normal flatten → `FillPolygons` route. Backends
   without `Glyphs` get the same glyphs as `FillPolygons`, as in §5.1.
4. No hinting: glyphs are rendered from unhinted outlines with the normal
   analytic anti-aliasing. That keeps every backend consistent and is how
   most modern renderers work at plot-label sizes.

**`prawn.font` (M4.5).** Public names: `Font`, `FontError`,
`MissingGlyphWarning`, `ShapedGlyph`, `TextMetrics`, `get`, `register`.

- The bundled font is the static, unhinted Noto Sans Regular TTF from
  notofonts (`src/prawn/font/data/`, with its `OFL.txt`; about 430 kB). It
  is parsed on the first `Font.default()` call (about 60 ms) and shared.
- `Font.load(path_or_bytes, *, limits=None)` accepts `.ttf` (glyf) and
  `.otf` (CFF 1, name-keyed or CID-keyed). Collections (`.ttc`), WOFF/WOFF2
  and CFF2 are rejected with `FontError`. Directory and basic tables
  (`head hhea maxp hmtx cmap name OS/2`, the `loca` index, the CFF INDEX
  headers) are validated at load; glyph outlines and layout tables are
  parsed on first use and cached per font, so a corrupt glyph raises
  `FontError` when it is first used.
- `FontError(PrawnError, ValueError)` is defined in `prawn.font`, not in
  `prawn.errors`. Bad arguments (a glyph id out of range, a negative size)
  are `ValidationError`.
- Coordinates: `glyph_outline(gid)` is a `prawn.Path` in font units, y up
  (`M L Q Z` for TrueType, `M L C Z` for CFF); `glyph_bbox` is its exact
  (curve-extrema) box. `shape(text, size=None)` returns `ShapedGlyph`
  (glyph id, cluster, x advance, x/y offset; y up as in OpenType), in font
  units or scaled by `size / units_per_em`. `measure(text, size)` returns
  `TextMetrics(width, ascent, descent, bbox)`: ascent and descent are both
  positive (hhea, or OS/2 typo metrics when `USE_TYPO_METRICS` is set), and
  the ink bbox is in SVG's y-down space with the baseline origin at (0, 0),
  `None` for blank text. `text_path(text, size, x, y, *, anchor, baseline)`
  is the outline of a whole string in y-down user space, placed at `(x, y)`
  as SVG's `text-anchor` and `dominant-baseline` place it, ready for the
  lowering pass. `anchor` shifts by the advance width (`middle`: half,
  `end`: all of it). `baseline` puts a line of the font at `y`:
  `alphabetic` the baseline, `text-top` / `text-bottom` the ascender /
  descender line (the `measure` ascent and descent), `central` halfway
  between them, `middle` half the x-height above the baseline (OS/2;
  x-height = em/2 without it), `hanging` 0.8 of the ascender (fonts carry
  no hanging baseline outside the `BASE` table, which is not read).
- Shaping: cmap (format 12 preferred, then format 4) → GSUB `liga`
  (lookup type 4 and extension type 7) → GPOS `kern` pair adjustment (type
  2, formats 1 and 2, and extension type 9). If GPOS has no `kern` feature,
  the `kern` table (format 0, horizontal) is used instead. Features come
  from the default LangSys of `DFLT`, `latn`, `grek` and `cyrl`. Lookup
  flags IgnoreBase/IgnoreLigatures/IgnoreMarks are honored via GDEF glyph
  classes; mark filtering sets and other lookup types are not applied.
  Cross-checked against HarfBuzz on the bundled font (glyph ids, advances
  and offsets agree for random Latin/Greek/Cyrillic strings).
- Missing characters map to glyph 0 (`.notdef`) and one
  `MissingGlyphWarning` (a `UserWarning`) per call lists them.
- Hardening: composite glyphs nest at most 16 deep, cycles are rejected,
  and one glyph may expand to at most 2^18 points plus components; CFF
  subroutines nest at most 10 deep (the Type 2 limit), the argument stack
  holds 48 values, and one glyph runs at most 200,000 charstring operators.
  Deprecated CFF arithmetic operators and `seac` raise `FontError`. CFF
  INDEXes are opened in O(1) (header, first and last offset) and each item's
  offsets are checked when it is read; a CID font's per-Font-DICT local
  subroutines are parsed when a glyph first needs them. Subroutines are
  interpreted in place, never copied. Overlapping layout tables (many
  lookups, subtables or ligatures at one offset) are bounded by two
  budgets: parsing GSUB/GPOS/GDEF may read at most 2^16 plus half their
  byte size in array entries and references (subtables and coverage/class
  tables at one offset are parsed once), and one shaping call may do at
  most 2^16 + 128 per glyph subtable probes and component comparisons;
  exceeding either raises `FontError`. Ligature substitution is linear in
  the text length. Cached outlines and `Path`s are capped at 2^22 segments
  per font (beyond that they are rebuilt on use), and `text_path` checks
  `Limits.max_path_segments` before building the path. A glyph count
  beyond 65535 cannot be expressed by the format, so there is no separate
  glyph-count limit.
- Thread safety: a `Font` is immutable; its caches are per-font dicts
  (single atomic reads and writes, benign duplicate work on a race) and a
  lock where one shared object must win or a shared count is updated (the
  lazy layout tables, cached outlines and `Path`s, shaped strings, the
  default font, the registry).
- Caches for repeated text: shaped strings (glyph ids, pen positions and
  the advance sum, for strings of at most 256 characters, up to 2^20
  glyphs per font; the missing-glyph warning is still issued on every
  use), and inside the layout tables each kerning lookup's result per
  glyph pair (at most 2^16 pairs per lookup) and the GDEF class per glyph.
  A memoized pair charges the shaping budget the probes it originally
  cost, so a hostile font fails the same way whether the cache is warm or
  cold.
- Registry: `register(font, name=None)` (default name: `font.family`) and
  `get(name)`. Names match case-insensitively; `get` also takes a CSS-style
  list (`"'My Font', sans-serif"`) and returns the first registered entry.
  The bundled font answers to `Noto Sans` and to `sans-serif`, the default
  `Text.font_family`. Unknown names raise `FontError`.

The SVG reader accepts `<text>` with prawn's supported attributes
(`x`, `y`, `font-family`, `font-size`, `text-anchor`,
`dominant-baseline`, fill and stroke). `font-family` resolves only to the
bundled font or fonts the caller registered. It is resolved when text is
lowered or written as outlines, where an unknown family raises `FontError`;
the reader itself accepts any family, so that `parse(to_svg(doc)) == doc`
holds for every valid document (the model accepts any family name, and the
registry can change between writing and reading). Text that paints nothing
(no visible fill or stroke) never resolves its font.

**Lowering text** (`prawn.lower.text`): a `Text` becomes
`Font.text_path(content, size, x, y, anchor=..., baseline=...)`, painted
exactly as a `PathShape` with the node's style. A `TextBatch` is like a
group of such paths: per-item `fill_colors` / `stroke_colors` replace the
fill and stroke paint of each label (the stroke geometry comes from the
batch style), all labels go into one `FillPolygons` op, and the batch
opacity is a layer when more than one label draws something (folded into
the colors for one). Empty labels and labels of size 0 draw nothing.

Filled text without a visible stroke (plot labels) takes a fast route
whose display list is *byte-identical* to that definition
(`prawn.lower.glyphs`). Flattening placed glyphs cannot be replaced by
translating cached, flattened glyphs: `ox + v·s` and Bézier points
computed from placed control points round differently from translated
ones, and the segment count of a curve can sit exactly on a boundary
(`n² = dd / 4tol`, common at round sizes), where it depends on the
label's position. So what is cached, once per glyph, scale and
tolerance, is every *decision* of flattening: the segment count and
interior-point weights of each curve, which points are output, which
contours `FillBatch` keeps and which closing vertices are dropped. A
*plan* records how far those decisions are from flipping (in units of
the placed curve flatness and point separation), and is used only where
the rounding error of placed coordinates (bounded by `(M + scale)·2⁻⁴⁶`,
`M` the largest coordinate magnitude) cannot reach that margin; other
glyphs, glyphs with more than 4096 vertices and glyphs over the cache
budget are flattened the general way, one glyph at a time (the same
subpaths, since every glyph outline starts with `M`). Placing a planned
glyph is then the same float arithmetic in the same order (`ox + v·s`,
`a·x0 + b·x1 + c·x2`, the device transform) done by list comprehensions
and one `itemgetter`, with no `Path` built and no per-segment loop.
Plans and label layouts live in a cache owned by one `lower()` call (so
no lock; at most 2^16 glyphs, 2^22 cached values and 2^16 layouts). A
batch still shapes, checks (`max_path_segments`, finite coordinates) and
places every label before flattening any, so warnings and errors come in
the same order; the vertex budget is charged before vertices are made.
Labels repeated within a call or across calls also skip shaping.

Measured on the `texts` scene of `bench/run.py` (short numeric labels,
9 px, 1024², 4-core Sapphire Rapids, best of 3 in paired alternation, ms;
`auto` is `rust-avx512`). Before, a label cost about 320 µs to lower:
`Path` validation 145, flattening 100, the device transform 35, placing
outlines 25, shaping 13 and `FillBatch` 11.

| n | lower before | lower after | raster (`auto`) | `render(auto)` before | after |
|---:|---:|---:|---:|---:|---:|
| 10³ | 317 | 24 | 16 | 327 | 36 |
| 10⁴ | 3177 | 243 | 112 | 3304 | 373 |
| 10⁵ | 35447 | 2866 | 1215 | 34940 | 3668 |

The display lists of the benchmark and of 100 more text scenes (sizes
0.3–333, every anchor and baseline, rotated and scaled) hash identically
before and after. That exact route is now the one for text that cannot use
glyph masks, and for `lower(glyph_masks=False)`.

**Glyph masks (the `Glyphs` op, DISPLAYLIST.md 4).** Exact placement
still rasterizes every glyph of every label, and lowering still flattens
or places every glyph's vertices in Python. So filled labels (no visible
stroke) are lowered to cached coverage masks instead
(`prawn.lower.glyphmasks`):

- A glyph's outline is transformed by the device linear transform and
  scale, flattened at the device tolerance, translated so that its
  vertices are relative to an integer pixel corner `xlo, ylo` below the
  glyph origin, and rounded to float32, once per (font, glyph, scale,
  linear transform, tolerance), and kept across `lower()` calls (below).
  All mask glyphs of a call form one outline table, numbered by first use
  in the call, that every `Glyphs` op of the list shares.
- Each glyph's position is snapped to 1/16 px in device space:
  `x16 = floor(16·(origin + xlo) + 0.5)` (likewise `y16`), so it moves by
  at most 1/32 px per axis, within the 0.1 px tolerance. The mask is the
  exact coverage of the outline at subpixel offset `(x16 & 15) / 16` in a
  frame of its own, so it does not depend on the integer position:
  backends compute each (outline, subpixel offset, rule) once per render
  and blend it at integer offsets.
- A label is one paint: the clamped float64 sum of its glyph masks,
  blended once. That is the coverage of the union only if no two glyph
  polygons overlap, so a label uses masks only if its glyphs' control-point
  boxes, in font units, are more than `(√2/16 + 2⁻¹⁰) / (|s|·σ_min)` apart
  along x or y (`σ_min`: the smallest singular value of the device linear
  transform; a linear map keeps disjoint sets disjoint and moves them at
  least that much apart per unit, and the snapping moves two glyphs by at
  most √2/16 px relative to each other). This works under rotation and
  skew. Labels whose glyphs come closer (kerned "AV", "To" in many fonts,
  overlapping marks), with a glyph larger than 256 × 256 px, with more than
  4096 glyphs, or so far out that 1/16 px positions would not fit int32
  keep the exact route. A batch mixes routes label by label, in order.
- Lowering is columnar: per label, the shaped run (cached per font), one
  `itemgetter` over the face's per-glyph columns, and two list maps; per
  string, a layout (outline serials, offsets in 1/16 px, the overlap test)
  cached per call and, without the serials, across calls. No per-glyph
  Python object is made after the first occurrence of a glyph.

Every backend that implements `Glyphs` computes a mask with the polygon
rasterizer on the same float64 vertices and sums masks in the same order,
so the op is byte-identical across them (reference, `prawn-rs` and `gl`).
The fallback, for backends without the op, fills each label's glyphs as
one polygon with float32 device vertices and is within 1/255 of the op (a
few pixels per text scene). The text goldens changed by the snapping: up to
17/255 at edge pixels under rotation, ink within ±0.03 % per scene.

Measured on the `texts` scene (`bench/compare/scenes.py`, short labels
"label i", 11 px; `rust-avx512`; 4-core VM shared with other jobs, so
timings vary ±20–40%; best of 3 rounds of 9 runs (3 at 10⁴), before and
after alternating, ms):

| canvas | n | lower before | after | raster before | after | `render` before | after |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024² | 10² | 3.7 | 1.5 | 4.2 | 1.5 | 8.2 | 3.3 |
| 1024² | 10³ | 35.6 | 9.0 | 52.2 | 7.2 | 88.7 | 17.3 |
| 1024² | 10⁴ | 420 | 95 | 637 | 20 | 1060 | 123 |
| 4096² | 10² | 3.7 | 1.6 | 18.3 | 15.3 | 21.5 | 15.5 |
| 4096² | 10³ | 35.7 | 9.0 | 63.0 | 21.8 | 104 | 31.0 |
| 4096² | 10⁴ | 421 | 104 | 677 | 41.5 | 1111 | 155 |

Most of what remains at 10³ labels is per-string work in Python (shaping
lookups, the layout of each distinct string, ~5 µs) and computing masks:
with random positions nearly every glyph has its own subpixel offset, so
1,000 labels need ~3,000 distinct masks (each a small scanline fill, in
parallel); 10⁴ labels reuse them. At 4096² the image itself (64 MB) takes
most of the raster time.

**Caches across calls and renders.** Repeated renders of the same or
similar text (a dashboard redrawn, labels that move) skip both:

- *Lowering* (`prawn.lower.memo.TEXT`, one per process): mask glyphs
  (flattened and framed outlines), mask layouts without their serials,
  and the segment count and extent of each shaped string are kept across
  `lower()` calls. Keys are the font object and the face's exact floats
  (`float.hex`, so 0.0 and -0.0 differ), plus the glyph or the string; the
  values depend on nothing else. A call still runs the same steps
  (numbering glyphs by first use, its own budgets, the same refusals), and
  only takes what would have been computed from the cache, so its display
  list is the same whatever earlier calls cached (checked against cold
  lowering for random call histories). A layout's reach is that of its own
  glyphs (it was the face's largest mask so far, which depended on the
  order of calls); that changes which route a label takes only within a
  glyph's size of the 2^26 px position limit. One lock guards an LRU table
  capped at 32 MiB of estimated size; values are immutable.
- *Masks* (`prawn-rs`, `maskcache`, one per process): keyed by content (a
  hash, then a full comparison of the size, contour counts, the float32
  bits of every vertex, subpixel offset, rule and antialiasing; never a
  table index), so equal outlines from different display lists hit. One
  mutex, taken twice per render (all lookups, then all additions; masks
  are computed with it released), LRU eviction past 64 MiB (down to 3/4 of
  it). A render holds the masks it uses (`Arc`), so memory is at most the
  cap plus 64 MiB per render in progress. `gl` keeps masks per render only.

Measured on the same scene, `rust-avx512`, against `main` before these
caches; *cold* is the first lower and render in a fresh process (the font
loaded and the backend initialized beforehand), *warm* the best of 8 (2 at 10⁴)
repeats in one process; best of 3 rounds alternating the two builds, ms;
4-core VM shared with other jobs (load average 4–6), so ±20–40%:

| canvas | n | cold lower before | after | cold raster before | after | warm lower before | after | warm raster before | after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024² | 10² | 3.9 | 4.8 | 2.8 | 2.6 | 1.7 | 0.6 | 1.5 | 0.3 |
| 1024² | 10³ | 28.5 | 33.2 | 11.9 | 11.8 | 10.4 | 5.1 | 11.6 | 1.6 |
| 1024² | 10⁴ | 280 | 315 | 31.1 | 28.8 | 126 | 84 | 23.8 | 13.7 |
| 4096² | 10² | 4.0 | 4.6 | 24.4 | 18.2 | 2.0 | 0.9 | 20.9 | 20.0 |
| 4096² | 10³ | 29.1 | 32.2 | 29.7 | 33.0 | 17.4 | 6.4 | 30.8 | 19.9 |
| 4096² | 10⁴ | 273 | 320 | 45.4 | 67.2 | 153 | 85 | 50.0 | 31.6 |

Warm, 1,000 labels at 1024² take 6.8 ms (5.1 lowering, 1.6 raster), 2.2×
Cairo's 3.1 ms for the same scene; cold lowering is dominated by shaping
(the first call of each string) and costs ~10 % more than before (adding
to the cache; the paired single runs vary by more than that). At 4096² the
raster stage is mostly the 64 MB image.

### 4.7 Extension points (post-v1)

`Paint` (gradients and patterns), `Group.clip` and an `Image` node are
reserved names. Each is added only together with its conformance
tests on the reference backend.

---

## 5. Lowering: model → display list (`prawn.lower`)

All geometry work that every backend needs happens here, once, in a
backend-independent way:

1. **Resolve.** Inherited style, opacity and the CTM (current transform
   matrix) are resolved for each node.
2. **Flatten.** Béziers and arcs become line segments, using the transform
   and a flattening tolerance (default 0.1 device pixel). Flattening runs in
   user space with the tolerance divided by the transform's largest
   singular value, so the bound holds in device space. Full circles and
   ellipses are *balanced* rather than inscribed: their vertices lie
   slightly outside the curve (within the same tolerance), chosen so that a
   fill has exactly the ellipse's area and a stroke's centerline has, for a
   circle, exactly its length (so stroke area and dash positions are right).
   An inscribed polygon is systematically light, by 4% for a circle of
   radius 3 px. Arcs and Bézier segments in paths, rounded-rect corners and
   glyph outlines are still inscribed (their endpoints are fixed): glyphs
   come out about 0.5% light.

   **Simplify.** Straight-segment geometry has no flattening error, so its
   flattening share of the tolerance goes to dropping vertices instead
   (`prawn.lower.simplify`): polylines and polygons, `Polylines` batches
   (native op and fallback alike) and paths with only `M L H V Z`, for fills
   and for solid strokes. A vertex is dropped when the outline moves by less
   than that share: half the tolerance, in user space with the budget
   divided by the transform's largest singular value, like flattening. One
   greedy pass keeps an anchor and extends a chord while every skipped point
   stays within a corridor of it and ahead of the anchor, tracked as an
   interval of admissible slopes, so the pass is linear, columnar (lists of
   floats, no object per vertex) and deterministic. The result keeps the
   endpoints (and a closed subpath's first vertex), is a subset of the
   input and is within the corridor of it in Hausdorff distance, including
   spikes and paths that double back. For fills the corridor is the whole
   share. For strokes it is half of it, and the other half covers the
   joins and caps: with miter and bevel joins the chord must stay within an
   angle β = min(0.25, √(E / 5.6w)) of every segment it replaces (E the
   share, w the width), corners that turn by more than 2β are kept with
   both neighbours (their joins, miter limit included, are unchanged), and
   near an open end with a butt or square cap the angle is the tighter
   E / (2√2 w), since the cap turns with the chord; round joins need no
   angle (a round-joined stroke is exactly the set of points within w/2 of
   its centerline). The derivation is in the module docstring, and
   property tests compare stroke outlines before and after for every join
   and cap. Dashed strokes are not simplified (dash positions depend on
   arc length), nor are curves (their vertices already spend the
   flattening share), text, rects and lines. It pays off for densely
   sampled smooth data and for collinear runs: five periods of a sine across
   a 1024 px line chart keep about 500 vertices whatever the sample count,
   and at 10^5 samples render about 45× faster end to end with
   `rust-avx512` (4.6 s to 0.1 s), for about 1 µs of pure-Python lowering
   per input vertex. Data whose consecutive points are not nearly collinear,
   such as a random walk, keeps its vertices (it needs a rasterizer whose
   cost does not grow with the square of the vertex count instead). To
   keep the pass cheap where it cannot help, polylines with fewer than 64
   vertices or an average segment longer than 20 times the tolerance (2 px
   by default) are left as they are.
3. **Stroke.** Strokes are expanded into fill polygons: joins, caps, dashes
   and miter limit. They are filled with nonzero. Stroking happens in user
   space and the outline is transformed afterwards, so stroke widths are
   correct under non-uniform scales and skews. The outline is a union of
   positively oriented pieces (segment quads, join and cap pieces); joins
   inside a flattened curve are round, since the true path has no corner
   there.
4. **Emit ops** into a `DisplayList`:
   - `FillPolygons(items)`: the generic op. Every backend must support it.
     Each item is a set of contours with one color and fill rule; items are
     painted in order, so a whole fallback batch is one op.
   - Specialized batch ops: `Circles`, `Lines`, `Rects` and `Polylines`,
     carrying columnar float32 arrays in device space plus per-item or shared
     colors (straight-alpha RGBA8, opacities already applied).
   - `LayerBegin(opacity)` / `LayerEnd` for group opacity that cannot be
     folded into colors (§6): a group with several children, a batch with
     several items, or a shape with both fill and stroke.

`Text` and `TextBatch` become `Glyphs` ops where their labels can use
glyph masks (filled, glyphs apart; §4.6), else glyph-outline paths through
`prawn.font` that follow the same route as paths (filled labels through
cached glyph plans, with the same output). `lower(glyph_masks=False)`
takes the exact route for all text.

What one call may generate is bounded by `Limits.max_lowered_vertices`
(default 10^8): every curve, arc, round join or cap and dash pattern is
charged to a per-call budget before its vertices are made, and exceeding it
raises `DisplayListError`. The specialized batch ops flatten nothing and are
not charged. Simplification only removes vertices and is not charged.

### 5.1 Capability negotiation

Each backend declares the ops it handles natively, for example
`{"FillPolygons", "Circles", "Lines"}`. The lowering pass **falls back** for
any op a backend lacks: a `Circles` op becomes `FillPolygons` (circles
flattened to polygons). It also falls back when a batch op cannot describe
the batch exactly in device space: circles, lines and polylines need a
similarity transform, rects an axis-aligned one (and mitered stroke
corners), polylines no fill, and no batch op takes dashed strokes. So a new backend is correct as soon as it implements
`FillPolygons`, and it gets faster op by op. Fallback and native rendering of
the same scene must agree within tolerance, and the conformance suite tests
this. To keep that true for circles, a `Circles` fallback is flattened at a
quarter of the tolerance (0.025 px by default; `CIRCLE_FALLBACK_TOLERANCE`
in `prawn.lower.lowering`), for twice the vertices; at the full tolerance
its edge pixels differ from the exact disc by up to 9/255. A `Glyphs` op
becomes one `FillPolygons` item per label holding its glyphs' outlines at
their snapped positions (float32 vertices; DISPLAYLIST.md 4), within 1/255
of the op.

### 5.2 Display list format

The display list is a flat, documented binary layout (header + op stream +
float32, uint32 and uint8 buffers). Rust and GL backends get it as
memoryviews with no copying or per-op Python calls. Its format is internal
and versioned. It is *not* part of the public API. The exact layout, the
op semantics and the validation that native code must perform are in
[DISPLAYLIST.md](DISPLAYLIST.md).

---

## 6. Raster contract (shared by all backends)

| Aspect | Decision |
|---|---|
| Coordinate system | SVG: origin top-left, y down; pixel *(i, j)* covers [i, i+1) × [j, j+1) |
| Image size | `render()` makes a `ceil(width)` × `ceil(height)` image, at most `Limits.max_image_pixels` pixels; the background is the rectangle [0, width] × [0, height], so a fractional edge column is partly covered |
| Pixel format | RGBA8, **premultiplied alpha**, row-major, tightly packed (stride = 4·width) |
| Color space | sRGB-encoded storage. Blending is done in sRGB space, as browsers and resvg do. Linear-light blending may become an opt-in later |
| Compositing | Porter–Duff *source-over* only (v1) |
| Anti-aliasing | Coverage = area of the shape inside the pixel, computed analytically. `antialias=False` means coverage is 0 or 1, sampled at the pixel center |
| Fill rules | nonzero and evenodd, correct for self-intersecting paths |
| Group opacity | Rendered to an offscreen layer and composited (SVG semantics), only when opacity < 1 and the group has more than one child; otherwise it is folded into the child's alpha |
| Rounding | Defined by the reference (below). Other backends match within tolerance (§9.2) |

**Rounding rule (reference).** A paint with straight color (R, G, B, A)
covering a pixel with coverage *c* gives α = (A / 255) · *c*, and each
channel becomes `floor(S·α + D·(1 − α) + 0.5)` in float64, where S is R, G
or B (255 for the alpha channel) and D the stored premultiplied byte. A
coverage within 10⁻⁹ of 1 counts as 1 and one at or below 10⁻⁹ paints
nothing, so an opaque paint at full coverage stores its color exactly and
a transparent one changes nothing. A layer composites each pixel L
(premultiplied) at opacity *o* with α = (L_a / 255) · *o* and
`floor(L·o + D·(1 − α) + 0.5)`. Straight ↔ premultiplied conversions
(PNG I/O, `Image.pixel`) round to nearest: `p = (c·a + 127) // 255` and
`c = min(255, (p·255 + a // 2) // a)`; every valid premultiplied pixel
survives the round trip, so PNG files written from an `Image` decode to the
identical `Image`.

**Arctangent (prawn's own).** Exact circle coverage contains an
arctangent (`reference/circle.py`). The contract defines it as
`prawn.backends.reference.atan2`, not the platform's C `atan2`: fdlibm's
algorithm written with only `+ − × ÷` and comparisons, which IEEE 754 rounds
correctly, so every backend that performs the same operations in the same
order, without fusing `a·b + c`, gets the same bits on every OS and C
library (C libraries' `atan2` results differ in the last bit between
platforms and versions, and SIMD lanes and shaders cannot call them). It is
within 2 ulp of the true value and ignores the sign of a zero. The native
ports (`prawn-rs` `src/atan2.rs` and its 8-lane AVX-512, 4-lane AVX2 and
2-lane NEON forms, `prawn-gl`'s
`datan2` with every operation `precise`) are tested against the same
golden bit patterns. The reference used `math.atan2` at first; the
switch changed no conformance golden. (Strokes still use `math.atan2`
for arc angles; their result is flattened geometry, which backends do not
need bit-identical.)

**Polygon coverage order.** A polygon's coverage is its exact area per
pixel, but floats round, so the contract also fixes how that area is
summed: the reference scanline's sub-bands, row clusters and operation
order (`reference/scanline.py`, §7.2), including the size from which a
row is split into clusters (`CLUSTER_WORK`). Every backend repeats them,
so polygons are bit-identical, not just within 1/255. A different
summation order of the same exact area moves pixels by at most 1/255, at
a rounding boundary (introducing row clusters changed none of the 61
conformance goldens).

`prawn.Image` holds width, height and a `bytearray`, and exposes the buffer
protocol (PEP 688, a writable `(height, width, 4)` view), so
`numpy.asarray(img)` works without copying. `pixel(x, y)` returns straight
RGBA, `premultiplied_pixel(x, y)` the stored bytes. It encodes PNG (RGBA8,
deterministic, a zlib level 0–9 and a per-row None/Sub/Up filter choice)
and PPM (P6: the premultiplied RGB, i.e. composited over black) with the
stdlib only. `Image.from_png` decodes 8-bit RGBA, RGB, gray and gray +
alpha, 1/2/4/8-bit gray and palette, 16-bit samples (high byte), `tRNS`,
all five filter types; interlaced files are rejected. It treats the file
as untrusted: every length, CRC and index is checked, the size is bounded
by `Limits.max_image_pixels` before decompressing, and decompression
stops at the expected size.

---

## 7. Backends

### 7.1 Interface

```python
class Backend(Protocol):
    @property
    def name(self) -> str: ...  # "reference", "rust-avx512", …
    @property
    def supported_ops(self) -> frozenset[str]: ...  # must include "FillPolygons"

    def available(self) -> bool: ...  # runtime CPU/GPU feature detection
    def render(self, dl: DisplayList, target: Image, *, antialias: bool = True) -> None: ...
```

`render` composites the display list onto whatever `target` holds
(`prawn.render` passes a transparent image). `antialias` is a render
argument rather than a backend setting, because it is part of the
public `render()` call.

A backend may also define an optional fast path, not part of the protocol
(third-party backends need not have it):

```python
def render_image(
    self, dl: DisplayList, width: int, height: int, *, antialias: bool = True
) -> Image: ...
```

It returns a **new** `width` × `height` image holding `dl` rendered onto
transparent pixels, exactly what `render` gives on a fresh `Image`.
`prawn.render` uses it when present (and raises `PrawnError` if it returns
anything but an `Image` of that size). It exists because, at small item
counts, the image's memory dominates: `render` must keep the target's
contents, so a native backend copies the target in and out (4 MB each way
at 1024²) after Python zeroed it, while `render_image` writes every byte
once. `prawn-rs` implements it by allocating an uninitialized `bytearray`
and initializing each band of rows just before the band's ops run, while
the band is in cache: zeros, or the background color itself when the
document's background is opaque and covers the whole image (§7.2). The
`Image` takes the `bytearray` over without a copy (`Image._adopt`,
internal).

Backends are discovered through `importlib.metadata` entry points (group
`prawn.backends`), so optional distributions register themselves when
installed. The entry point's name is the backend's name; it loads a
backend object or a class/factory called with no arguments. Plugins are
loaded once (lock-guarded), and one that fails to import, returns
something that is not a backend, or reports a different name is treated
as unavailable rather than breaking `import prawn`; a plugin cannot
replace `reference`. `backend="auto"` picks the first available backend in
the **auto order**, which follows the measurements in §7.2 (fastest correct
choice first). `prawn.backends.PRIORITY` is (gl, rust-avx512, rust-avx2,
rust-neon, rust, reference), with one hardware rule: a backend may define an optional
`hardware_accelerated() -> bool` (not part of the protocol, so third-party
backends need not have it), and one that returns False (or raises) is
tried only after the other backends, just before `reference`. `gl` returns
False when its `GL_RENDERER` names a CPU rasterizer (llvmpipe, softpipe,
swrast, lavapipe, WARP) or is empty. So the effective order is:

1. `gl` on a GPU (unmeasured: no hardware GPU was available; it is first
   because a GPU's parallelism should beat 4–64 CPU cores on large scenes,
   but consumer GPUs run fp64 at 1/32–1/64 rate, so revisit when measured);
2. `rust-avx512` (1.0–3.3× `rust`, byte-identical to it);
3. `rust-avx2` (the same kernels on 4 lanes, for x86-64 CPUs with AVX2 but
   not AVX-512: 1.0–2.5× `rust`, byte-identical to it);
4. `rust-neon` (aarch64 only, so never competing with the x86 variants;
   byte-identical to `rust`; 1.1–1.6× `rust` on large primitives on
   Apple Silicon, about even on small ones, §7.2);
5. `rust`;
6. `gl` on a software renderer (1.7–20× slower than `rust` on llvmpipe, but
   4.5–42× faster than `reference`);
7. `reference`.

`rust-amx` is experimental and slower than `rust-avx512` (0.5–0.65× on
polygon scenes, §7.2), so it is not in `PRIORITY` and is used only by name,
like third-party backends. Finding the order costs a probe of each backend
ahead of the chosen one: on a machine with `prawn-gl`, `auto` starts EGL
once (about 70 ms on llvmpipe) to read `GL_RENDERER`, even when it then
picks `rust-avx512`. `prawn.backends.available()` probes every registered
backend, so it also makes `rust-amx` request the AMX permission from Linux
(`auto` and other explicit names never do).
A non-blank `PRAWN_BACKEND` names the backend `auto` must use instead
(unknown or unavailable raises `BackendUnavailableError`, it does not fall
back). An explicit name, or a backend object, is never overridden.
`prawn.backends.available()` lists the usable names, `PRIORITY` order first
(it does not apply the hardware rule).

### 7.2 Backends

| Backend | Distribution | Implementation notes |
|---|---|---|
| `reference` | `prawn` (core) | Pure Python. **Clarity over speed**: it defines correct output. Native ops: `FillPolygons`, `Circles`, `Rects`, `Glyphs` (masks filled by the polygon rasterizer, cached per band and outline table, summed per label in a dict); `Lines` and `Polylines` use the polygon fallback. *Polygons*: a sparse-scanline rasterizer. Each pixel row is cut at edge endpoints into sub-bands; in a sub-band the edges are sorted, the winding number is walked (nonzero or evenodd), and every edge where the region starts or ends adds the exact area to its right, per pixel column (a running sum covers the columns after it). So coverage is the **exact area**, also where edges cross: two straight pieces cross inside a sub-band exactly when their order at its top differs from their order at its bottom; an insertion sort from one order to the other visits each crossing pair once (O(n + k) for k crossings), and each edge is split at its own crossings into pieces with a fixed role (entering, leaving or neither), each adding its exact area. **Row clusters**: cutting a whole row at every endpoint costs (cuts × edges) per row, and a long dense stroke (hundreds of overlapping pieces filled as one nonzero item) has hundreds of both in each row, so its cost grew with the square of its length. A row with enough work (edge endpoints inside it × active edges > 1024) is filled cluster by cluster instead: the connected components of the edges' column extents in the row, joined left to right until the summed direction of everything up to a cluster is the same at every height of the row (it changes where a horizontal segment or a canvas-border cut joins two components); each cluster is cut only at its own endpoints, holds only its own edges and is entered with the winding of the clusters to its left, which is exact (proof in the module docstring). Measured on the 4-core VM (raster stage, 1024², the same display lists before and after, alternating processes): the `bench/compare` line chart (4 random-walk series of 1.5 px strokes) at 1,000 / 3,000 / 10,000 points per series went from 93 / 385 / 2,990 ms to 20 / 60 / 248 ms with `rust-avx512` on one thread (4.7× / 6.4× / 12×) and from 40 / 140 / 860 ms to 7.9 / 23 / 70 ms on four (5× / 6× / 12×); with `gl` (llvmpipe) at 1,000 / 3,000 from 2.0 / 7.2 s to 58 / 193 ms; the reference at 1,000 from 1.46 s to 0.36 s (its sub-band × edge work on the chart fell 13× / 18× / 29×). The `map` scene (1,000 polygons with 0.75 px outlines) is unchanged: its rows hold at most ~50 edges in two or three clusters (splitting them would save little and cost a few percent), so its outlines stay ~5× its fills; that cost is in the stroke pieces themselves. The standard scenes are unchanged within the VM's noise. The per-pixel error is float rounding (below 10⁻⁸ of a pixel), so any difference larger than 1/255 from the reference is the other backend's. (Until 0.9 the reference ordered crossing edges per 1/16-row piece instead, which was off by up to 10/255 where near-horizontal edges cross; `ReferenceBackend(subsamples=)` was removed with it.) Edges are clipped to the canvas (parts left or right of it, classified at their midpoints, become vertical edges on its border), so off-canvas and huge geometry costs nothing per pixel; an edge's x is always evaluated from its original endpoints (x = x_a + Δx·(y − y_a)/Δy, no slope), so a band of rows computes bit-for-bit the coverage of a full render. The reference is checked pixel by pixel against independent slow oracles (`tests/unit/backends/oracle.py`: exact per-pixel area with every crossing cut, center sampling, and a disc area by inclusion–exclusion) that a new backend's tests can reuse. *Circles*: the exact area of disc ∩ pixel in closed form, with a cancellation-free integral of √(r² − u²) (accurate to ~10⁻⁹ even at r = 10⁶); rings are outer minus inner disc. *Rects*: exact products of axis overlaps; frames are outer minus inner. Full runs are painted as single spans (byte translation tables for long translucent spans). Optional `threads=N` renders horizontal bands in parallel (each band on its own copy of its rows, layers included), with output identical to one thread; it pays off on free-threaded Python. The bands share the decoded ops as bytes and arrays, copied once, never as memoryviews: slicing one memoryview from several threads races on its buffer's export count on free-threaded CPython and can release the buffer under a live view. |
| `fast-python` | `prawn` (core) | Optional later step: a faster pure Python path (integer arithmetic, `array` tricks, span filling) for users without native wheels. It is tested like any other backend. |
| `rust` | `prawn-rs` (PyO3 + maturin) | **Implemented (M6).** A scalar, line-by-line port of the reference: the same exact-area polygon coverage (row clusters, sub-bands cut at every crossing), analytic circles and rings, exact rects and frames, the same float operations in the same order and the same rounding rule, so its output is byte-identical to the reference's (59 of 62 conformance scenes with native ops, all 62 in fallback mode; the other three differ by at most 1/255). Native ops: all six. `Glyphs`: masks are gathered up front once per render for every distinct (outline table, outline, subpixel offset, rule) used on the canvas, held up to 64 MiB (beyond that computed where used), and read-only during the band pass, which sums each label in strips of at most 2^16 pixels; masks missing from the process-wide cross-render cache (keyed by content, LRU, 64 MiB; §4.6) are computed in parallel and added to it. `Lines` and `Polylines` are not analytic kernels (signed-distance coverage, as first planned, would not match the reference's exact areas): they are stroked in device space into the same positively oriented pieces the lowering's stroker makes in user space (a similarity maps one onto the other; round pieces flattened at 0.05 px, what the fallback uses at the default tolerance) and filled with nonzero, matching the fallback up to float rounding. The image is cut into horizontal **bands** (a few per thread, not tiles: the scanline algorithm is row-based and band-invariant), rendered in parallel with rayon: the calling thread claims bands in order from a shared counter and starts at once, and up to `threads − 1` pool workers join it (a worker woken late, after the ~40–55 µs it takes to wake on the test VM, finds no band left), so a small render does not wait for workers to wake; each band has its own layers, allocated on first paint and zeroed lazily (calloc), so a hostile list of 1024 nested layers touches only the memory it paints. Per call, the sections are copied out of the Python buffers and validated in Rust (DISPLAYLIST.md 5; it accepts exactly what `DisplayList.validate()` accepts), then rendering runs with the GIL released (`Python::detach`) on the copies; the module declares `gil_used = false` for 3.14t. The pixel loops sit behind a `Kernels` trait (span blend, coverage rows, layer composite, row prefix sum) whose default methods are the scalar code, so SIMD variants override methods without touching the rasterizers. Measured on a 4-core Sapphire Rapids (1024² canvas, raster stage, `bench/run.py`): 90–215× the reference from 10⁴ items up (circles 131×, rects 214×, lines 168× at 10⁵), 18–41× at 10³, where a fixed ~1 ms per render (copying the target in and out, the background) dominated until `render_image` (§7.1) removed the copies; text 69–84×. **Small scenes** (`prawn.render`, end to end from building the `Canvas`, 1024², 100 items, white background, median of 600 runs; 4-core VM whose timings vary ±20–40% between runs): about 0.3–0.4 ms with `rust-avx512` for circles, lines and rects, down from ~3 ms. What remains: writing the 4 MB image (~95 µs with warm threads to ~145 µs cold, memory-bound), drawing (~50–90 µs on 4 threads; exact circle coverage is bound by libm `atan2`, thin lines by the general scanline), and ~45–55 µs of Python (building, validating and lowering the document). OpenCV (`cv2.circle`/`line`/`rectangle` with `LINE_AA` on a `np.full` RGB image) measured 0.25–0.35 ms on the same scenes, so prawn is on par there, not ahead; prawn leads from ~10³ items. |
| `rust-avx512` | `prawn-rs` | **Implemented (M7).** Same crate and rasterizers as `rust`, with AVX-512 kernels (`std::arch`, `src/kernels/avx512.rs`) behind the `Kernels` trait, selected at runtime: available on x86-64 CPUs with AVX-512 F, BW, VL and DQ (`is_x86_feature_detected!`), otherwise `available()` is False (and on other architectures, where the crate still compiles); `PRAWN_RS_DISABLE=avx512` forces it off for testing (read once, at import: renders run detached and never call `getenv`, which would race `os.environ` writes). **Byte-identical to `rust`** (so to the reference wherever `rust` is), on every conformance scene and on random documents: every vector kernel performs the scalar kernel's float64 operations per lane in the same order. That rules out the planned 16-lane float32 (it would move roundings across `.5` ties), so lanes are 8 × float64. Vectorized: span, coverage-row and scattered-pixel blending (exact rounding rule), layer compositing, the polygon row prefix sum (sequential as the float order requires, adding only nonzero deltas), per-column edge areas, and exact disc/ring coverage (7 clamped cut candidates per pixel instead of a sort; the rows of a circle batched so small circles fill the lanes; prawn's own `atan2` (§6) on 8 lanes, each lane running its scalar branch's operations, selected by masks, so it is bit-identical to the scalar one; the circle kernels first called libm's `atan2` lane by lane, which bounded small circles). Speedups over `rust` (`bench/simd.py`, 4-core Sapphire Rapids, 1024², default threads): 2.9–3.2× for large rects, 1.5–1.8× for layers, 1.6× for large polygons, 1.5× for large circles and rings; on the standard bench scenes (small primitives) only 1.0–1.2× (1.04–1.31× single-threaded): small circles were bound by `atan2` (vectorized since: about 15% faster for 100 small circles single-threaded, as square roots and divisions remain) and square roots, small rects by scattered memory accesses, lines and text by the scalar scanline bookkeeping (a row whose active edges all span it now skips the sub-band sweep, which computes one sub-band with every edge in order there anyway: same operations, same bytes, ~10% off thin lines), and 10³-item renders by the fixed per-render cost. |
| `rust-avx2` | `prawn-rs` | **Implemented (after M9).** For x86-64 CPUs without AVX-512 (most consumer CPUs before Zen 4), which otherwise fell back to `rust`: the `rust-avx512` kernels ported to AVX2 (`src/kernels/avx2.rs`; `__m256d`, 4 × float64 lanes), runtime-detected (AVX2 and the SSE/AVX levels it implies), `PRAWN_RS_DISABLE=avx2` to force it off; after `rust-avx512` in the `auto` order. **Byte-identical to `rust`** by the same rule: per lane, the scalar kernel's float64 operations in the same order. FMA is deliberately not enabled (a fused multiply-add rounds once instead of twice), nor reciprocal approximations or reassociated sums. Without mask registers, selections are compares plus `vblendvpd` (and AND for a zeroing mask), and tails are copied through 4-element arrays. One pixel per vector in the blending kernels (its four channels), so a pixel's coverage, alpha and `1 − alpha` are computed with the scalar operations; scattered pixels are read and written per cell (AVX2 has no scatter); the row prefix sum is one vector add for a block of 4 columns with no nonzero delta, else the scalar loop; edge areas and ring coverage (with prawn's `atan2`, §6, on 4 lanes) are direct ports. Tested like `rust-avx512` (`tests/simd.rs` runs every kernel comparison for both variants; both fuzz targets; Python identity on random documents and all conformance scenes); GitHub's runners have AVX2, so CI exercises it. Speedups over `rust` (`bench/simd.py`, measured on the same 4-core Sapphire Rapids, which has both; single-threaded, default threads in parentheses): `big_rects` 2.1–2.4× (2.0–2.5×), `polygons` 1.34–1.38× (1.4–1.5×), `layers` 1.37–1.40× (1.3–1.5×), `big_circles` 1.18–1.27× (1.2–1.4×), standard scenes 1.0–1.16× (noise-level with default threads); `rust-avx512` stays 10–40% ahead of it where the kernels dominate. Not measured on a CPU without AVX-512. |
| `rust-neon` | `prawn-rs` | **Implemented.** `rust-avx512`'s kernels ported to 128-bit NEON vectors (`src/kernels/neon.rs`) for aarch64 (Apple Silicon, ARM servers), where `rust` was otherwise the only Rust backend. **Byte-identical to `rust`**, by the same construction: each of the two float64 lanes performs the scalar kernel's operations in the scalar order (no fused multiply-add: separate `vmulq_f64`/`vaddq_f64`, which LLVM does not contract without fast-math, and no `vfmaq`; no reciprocal estimates; no float32), and every selection is the scalar comparison plus a bit select (`vbslq`), never `fmax`/`fmin`, whose NaN and signed-zero rules differ from the scalar `if`. Float-to-byte is `fmin` with 255 then `fcvtzu`, which is exactly Rust's saturating `as u8` (NaN and negatives to 0). Integer (u8/u16) blending was not used: the rounding rule is defined in float64 (§6), and no integer formula reproduces `floor(S·α + D·(1 − α) + 0.5)` for every float64 α. Every kernel is vectorized as in `rust-avx512`: blending of spans, coverage rows and scattered pixels (4 pixels widened by table lookup to 8 vectors), layer compositing (16 transparent pixels skipped per test), the prefix sum (blocks of 8 zero deltas as vector adds, other blocks sequential), edge areas and ring coverage 2 per step, with prawn's `atan2` (§6) on 2 lanes; it selects each lane's branch operands before dividing, so it divides as often as the scalar code (the AVX-512 form computes all four branch quotients). NEON is part of the aarch64 baseline, so `available()` is True on every aarch64 build (compile-time `target_feature = "neon"`, no runtime detection) and False elsewhere; `PRAWN_RS_DISABLE=neon` turns it off. Tested bit for bit against the scalar kernels (the same randomized and adversarial cases as AVX-512 and AVX2, `tests/simd_cases`, run by `tests/simd_neon.rs`; on x86-64 hosts under qemu user-mode emulation) and byte for byte on renders, the conformance corpus and random documents from Python (macOS arm64 and Linux arm64 CI). **Speed** (first measurement: GitHub's macOS arm64 runner, `bench/simd.py --sizes 1000 --repeat 5`, default threads, one run, so noisy): `big_rects` 1.58×, `polygons` 1.22×, `layers` 1.18×, `big_circles` 1.12×, small circles, lines and text 0.96–1.02×, small rects 0.85×. The gain is where the 2 lanes fill up (long spans, layers, wide polygon rows); small primitives are dominated by the image fill. Circle coverage, whose vector form evaluates 6 cut windows per pixel where the scalar code sorts and visits only the distinct ones, is not slower. The CI arm64 jobs keep printing this table; a kernel that turns out slower than scalar should lose its override (the trait's default is the scalar kernel). |
| `rust-amx` | `prawn-rs` | **Implemented (M9), experimental, opt-in by name** (`backend="rust-amx"`; registered, listed by `available()`, never picked by `auto`), **because it is slower than `rust-avx512`.** Intel AMX is a tile matrix-multiply unit (eight 16 × 64-byte tiles; `tdpb**d`: INT8 dot products into INT32, or BF16 into FP32). Of the candidate uses, (a) batch affine transforms has nothing to do at raster time (the display list is in device space), and (c) many primitives against a pixel tile cannot reproduce exact float64 areas (or `atan2`) with INT8 or BF16 (8-bit mantissa) products; so `rust-amx` implements (b), the polygon row prefix sum, as an **exact integer** formulation: the float64 deltas are quantized to 64-bit fixed point (2⁻⁴⁸, ties to even; rows whose deltas could overflow use the float sum), split into 8 byte limbs, and multiplied (`tdpbusd`) by constant triangular ones tiles, giving per-limb prefix sums in INT32 that are recombined exactly (wrapping i64) with the carries of earlier 64-column blocks. Everything else is the AVX-512 kernels. The tile kernels are inline `asm!` (`ldtilecfg`/`tileloadd`/`tdpbusd`/`tilestored`/`tilerelease`: Rust 1.97 stable has no AMX intrinsics or target features), with CPUID/XCR0 detection and `arch_prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA)` once per process, on the first `rust-amx` `available()` (not at import, so other backends never enlarge the process's signal frames); `available()` is False without AMX-TILE/INT8, OS tile state or the AVX-512 kernels, off x86-64 Linux, when the kernel refuses (for example ENOSPC while a thread has a small signal stack: tested for real), or with `PRAWN_RS_DISABLE=amx`. **Output:** the tile sum equals a scalar fixed-point sum bit for bit (cargo tests), and is within ~10⁻¹⁵ of the float sum, so bytes can differ from `rust` only at rounding ties (≤ 1/255): on all 61 conformance scenes (native and fallback) and the Rust random scenes they are identical to `rust`; conformance and properties pass with no overrides. **Speed** (`bench/amx.py`, 4-core Sapphire Rapids, 1024², single-threaded): polygon-heavy scenes take 1.6–2× as long as with `rust-avx512` (speed `polygons` 0.57–0.64×, `wide_polygons` 0.51–0.55×; rows of ≥ 128 columns on the tiles); with every row on the tiles, `lines` drop to 0.30×; scenes without wide polygon rows are unchanged (0.90–1.07×, noise). Default threads give the same picture, noisier (`polygons` 0.57–0.67×, `wide_polygons` 0.54–0.69×). Per row (`examples/amx_prefix.rs`), the tile sum costs 1.7–10× the AVX-512 float sum (2.8 µs vs 0.57 µs for 1024 sparse columns; ~80 ns of tile configuration per call). Why: a sequential prefix sum is O(1) per column and the AVX-512 one adds only the nonzero deltas, whereas the matrix form needs O(64) multiply-adds per column, and above all the quantization, the 8-limb split before and the recombination after are AVX-512 passes that each cost as much as the whole AVX-512 float sum; AMX accelerates the cheapest part of the job. The exact integer formulation itself is useful without AMX: integer addition is associative, so an AVX-512 log-step scan works (3 shifted adds per 8 columns), 1.6–1.9× faster than the float sum on short or dense rows (0.7× on long sparse ones) (but not byte-identical to `rust`, which is why `rust-avx512` keeps the float order); `rust-amx` uses it for rows under 128 columns. |
| `gl` | `prawn-gl` (pure Python, ctypes) | **Implemented (M8).** Headless desktop OpenGL 4.3 core through EGL (Mesa surfaceless platform first, then EGL devices; surfaceless context, or a 1×1 pbuffer), called through `ctypes` (no compiled code, no Python dependency); needs `GL_EXT_shader_framebuffer_fetch` and fp64 shaders. `available()` is False, without raising, where any of that is missing (no libEGL, macOS, Windows, old drivers); `prawn_gl.probe()` says why. **Byte-identical to the reference** on the same display list: on all 62 conformance scenes with native ops and in fallback mode, and on random raw display lists (`Glyphs` ones included): the shaders are double precision ports of the reference code. The target is an `RGBA8UI` texture FBO (tiles of ≤ 2²⁴ px); every fragment shader blends itself through framebuffer fetch with the reference's rounding rule (fixed-function blending cannot reproduce it); an opaque background covering a tile is a clear. `Circles` and `Rects` are instanced quads with the reference's exact analytic coverage per pixel (prawn's `atan2`, §6, ported to double with every operation `precise`; GLSL has none). `FillPolygons` is neither stencil-then-cover nor MSAA (neither gives exact areas): compute shaders bin edge pieces per item and pixel row, and each item row runs the reference's sub-band scanline (row clusters found with shell sorts and a difference array in per-row scratch, no recursion; cut at every exact crossing, nonzero/evenodd), then one instanced pass blends the rows in item order. Native ops: `FillPolygons`, `Circles`, `Rects`, `Glyphs`; `Lines`/`Polylines` use the polygon fallback (as in the reference). `Glyphs`: each mask is the polygon compute passes on the mask's own canvas (its width, its subpixel offset added in double precision), packed into a mask buffer of doubles kept for the render (≤ 64 MiB); labels are summed in batches by one dispatch per glyph rank (glyph order, no two invocations on one accumulator) and blended once by an instanced draw; oversized labels are split into row bands and glyph segments, so GPU memory is bounded for any list. Group opacity: one lazily allocated layer texture per depth. One EGL context per process, renders serialized by a lock (made current per render, the thread's previous EGL context restored after); unavailable in a child forked after EGL was started (it would hang). Mesa llvmpipe only tested (4-core Sapphire Rapids, 1024², `bench/gl.py`, quiet machine): 4.5–42× the reference (circles 42× at 10⁵, rects 27×, lines 9.6×, text 16×, layers 25×, large self-crossing polygons 4.5×) but 1.7–20× slower than `rust` (llvmpipe runs double precision shaders on the same CPU); real GPUs differ. So `GLBackend.hardware_accelerated()` reports whether `GL_RENDERER` is a GPU, and `auto` ranks `gl` first only then, and after `rust` on a software renderer (§7.1). |

The native backends ship as **separate distributions** so the core stays
zero-dependency and pure Python, and each wheel can follow its own build
matrix.

---

## 8. Repository layout

```
prawn/
├── pyproject.toml              # core package, no runtime deps
├── uv.lock                     # locked dev environment
├── src/prawn/
│   ├── __init__.py             # public API (explicit __all__)
│   ├── errors.py
│   ├── color.py  geometry.py  limits.py
│   ├── model/                  # nodes, style, batches, validation
│   ├── font/                   # sfnt parsing, shaping, bundled font
│   ├── svg/                    # writer.py, reader.py
│   ├── lower/                  # resolve, flatten, stroke, displaylist
│   ├── raster/                 # image.py, png.py, backend.py, registry.py
│   └── backends/reference/     # pure Python rasterizer
├── tests/
│   ├── unit/                   # per-module tests
│   ├── api/                    # public API snapshot test + public_api.txt
│   ├── conformance/            # backend-parametrized image tests
│   │   ├── corpus/*.svg        # input scenes
│   │   └── golden/*.png        # reference renders (reviewed in PRs)
│   └── properties/             # property-based tests
├── bench/                      # benchmarks, tracked over time
│   └── compare/                # prawn vs. other libraries (optional `compare` group)
├── native/
│   ├── prawn-rs/               # Rust crate + PyO3 bindings: the `rust` backend (M6)
│   └── prawn-gl/               # GL backend (later)
└── docs/
```

---

## 9. Test strategy (test-driven)

The tests are the specification. Every feature lands as failing tests first:
unit tests, then a conformance scene. Then the reference implementation is
written, then accelerated ports.

### 9.1 Test layers

1. **Unit tests.** Model validation (accept/reject tables), color parsing,
   `Affine`, flattening error bounds and stroke geometry.
2. **SVG round-trip tests.** Writer and reader, plus a hostile-input suite:
   DOCTYPE/entities, deep nesting, huge numbers, NaN, malformed paths.
3. **Property-based tests.** Round-trip identity, transform composition, and
   "coverage sums to area": for any axis-aligned rect or polygon, the summed
   coverage of a rendered shape equals its exact area within ε. For circles
   it is within ε of πr². These invariants hold for **every** backend and need
   no golden image.
4. **Conformance suite.** Scenes in `corpus/*.svg` cover each primitive, fill
   rule, cap, join, dash, transform, opacity and edge cases: zero size,
   subpixel shapes, shapes off-canvas, huge coordinates, degenerate paths. It
   is parametrized over **every available backend** and over native ops vs.
   fallback lowering.
5. **API snapshot test** (§9.5).
6. **Benchmarks.** Separate from tests, with fixed scenes (10³–10⁷ circles,
   lines and so on). Results are recorded per backend so regressions are
   visible; CI catches slowdowns between commits by timing both, paired,
   on one runner (§9.4, `bench/regress.py`).

### 9.2 Tolerance-based image comparison

For backend output *B* and reference golden *R*, the comparison passes when
all of these hold:

- per-channel |B − R| ≤ **T_max** for every pixel (default 8/255);
- the fraction of pixels with any channel differing by more than **T_px**
  (default 2/255) is ≤ **P_budget** (default 0.5 %);
- the total coverage differs by ≤ **ε_area** (relative, default 0.002).
  On a transparent canvas the coverage is the alpha sum. On a background
  the alpha sum is the same for every image and checks nothing, so the
  coverage is the *ink*: per channel, the summed signed difference from
  the scene's background pixel, taken in the channel where the expected
  image has the most ink (with a floor of one pixel).

Thresholds are set per scene in an optional sidecar file
(`corpus/<name>.toml`, read with the stdlib `tomllib`), so a hard scene can
be loosened without loosening all of them, with a comment that records
why and what was checked:

- `[tolerance]`: `t_max`, `t_px`, `p_budget`, `eps_area` for every backend;
- `[fallback]`: further overrides for the forced `FillPolygons` fallback
  only (no scene needs one at present);
- `[resvg]`: the thresholds against resvg, or `skip = "reason"`;
- `expect_warnings = ["MissingGlyphWarning", ...]`: warnings the scene
  must raise (any other warning fails it).

On failure the test writes `actual.png`, `expected.png` and `diff.png`
(blue where the backend has less ink, red where it has more) to
`tests/conformance/_artifacts/`.

Goldens are produced only by the reference backend, with native ops:
`uv run python tests/conformance/regen_goldens.py` (`--check` reports
differences without writing). Changes to them are reviewed as images in
PRs. As an optional cross-check, the reference is also compared against
**resvg** when a `resvg` binary is on `PATH` (or named by
`$PRAWN_RESVG`). resvg is never a dependency. Where they differ, the
sidecar records the evidence; the usual referee is resvg at 16× zoom,
box-filtered back to 1×, which is close to exact coverage.

### 9.3 Tooling

The runtime needs nothing beyond the stdlib. Development uses:

- **uv** for environments, locking (`uv.lock`), running and building;
- **pytest** for tests;
- **ruff** for linting and formatting;
- **ty** for type checking.

- **hypothesis** for the property-based tests (§9.1, item 3; decided in
  §12).

These are declared as a development dependency group in `pyproject.toml`
(`[dependency-groups] dev`) and are never installed with the package.

A second, optional group, `compare`, holds the libraries that
`bench/compare/` measures prawn against (NumPy, Pillow, OpenCV, Skia,
pycairo, aggdraw, matplotlib, moderngl). It is installed only on request
(`uv sync --group compare --inexact`), never by CI's core jobs and never with
the package; `tests/unit/test_compare.py` skips each library that is absent.
The suite draws the same seeded scenes with every library (circles with and
without alpha, rects, lines, text labels, and three real-world scenes: a
scatter plot and a line chart with axes, ticks and labels, and a map of
outlined filled polygons) at several item counts and canvas sizes, and
reports each library's time (end to end, from Python data to an RGB image in
memory, best and median of rotating rounds) next to its accuracy: mean
absolute error and share of channels off by more than 8/255 against prawn's
exact coverage. Libraries that cannot draw an op (alpha in OpenCV, text in
moderngl) skip that scene. Results go to `bench/results/compare-*.json`
and a Markdown table.

### 9.4 CI matrix

- Core: CPython 3.14 and newer (including the free-threaded 3.14t build) on
  Linux, macOS and Windows. The reference backend plus all non-native tests.
- Native backends run in their own workflow (`.github/workflows/native.yml`),
  so the core jobs never need a Rust toolchain or a GL driver. Its jobs
  install the distributions next to the core with `uv pip install`; the
  core jobs still collect `native/*/tests`, which skip themselves when their
  backend is not installed.
- `prawn-rs`, Rust checks: `cargo fmt --check`, `cargo clippy -D warnings`
  (with and without the `python` feature) and `cargo test --release` on
  `ubuntu-latest`, `macos-latest` and `ubuntu-24.04-arm` (arm64: the x86-64
  kernels compile out and the NEON kernels are tested), with the runner's
  rustup (the pinned version, minimal profile).
- `prawn-rs`, Python: built with maturin (`uv pip install ./native/prawn-rs`)
  on `ubuntu-latest`, `macos-latest` and `ubuntu-24.04-arm`, for 3.14 and
  3.14t, then its own tests, the conformance suite and the properties (on
  arm64 they cover `rust-neon`). AVX-512, NEON and AMX Python tests skip
  with their reason when the runner lacks those features (the Rust tests
  print it: cargo has no skip status); GitHub's x86-64 runners have AVX2,
  so the `rust-avx2` tests do run there. The arm64 jobs also print a short
  `bench/simd.py` run (`rust` vs `rust-neon`). A self-hosted or
  dedicated Sapphire Rapids runner is needed for real AMX coverage.
- `prawn-gl`: `ubuntu-latest` with Mesa's EGL packages and
  `LIBGL_ALWAYS_SOFTWARE=1` (llvmpipe), 3.14 and 3.14t: its own tests, the
  conformance suite and the properties; the job fails rather than skips if
  `gl` is not available.
- Performance regressions: `.github/workflows/bench.yml`, on every push to
  `main` (and by hand, with an optional base ref). Absolute timings on
  shared runners vary by 20–40 % from run to run, so there is no stored
  baseline: the job builds the pushed commit and its parent (each with
  `prawn-rs`, in its own venv) and `bench/regress.py` times them **paired,
  on the same runner**: one long-lived worker process per version, speaking
  JSON lines over stdin/stdout, with the samples of each case interleaved
  in ABBA/BAAB blocks so drift hits both alike, and the workers restarted
  between passes. Cases go through `prawn.render` with `backend="auto"`
  (at 1 thread and at the default count) and with `"reference"` on small
  scenes, plus the `build` and `lower` stages alone. A case is a regression
  when the paired ratio B/A (the median over blocks) is at least 1.10 *and*
  a bootstrap over blocks gives at least 95 % confidence that B is slower,
  and a confirmation run of 24 more blocks by a fresh pair of workers
  (for cases flagged or leaning that way) shows the same on its own; the
  job then fails (red, but not a required check). The table goes to
  the job summary, the JSON to an artifact. Developers run the same check
  locally with `--refs BASE HEAD` (or two interpreters). Same-interpreter
  A/A runs show systematic per-process offsets of up to about 5 % in a few
  cases (more on a loaded machine), which is why the threshold is not lower
  and why a regression needs the confirmation run.

### 9.5 Freezing the API

`tests/api/` holds a checked-in manifest of every public name and its
signature (generated with `inspect`) in the public modules `prawn`,
`prawn.backends`, `prawn.font` and `prawn.svg` (`import prawn` also imports
the latter three; `prawn.Font` is `prawn.font.Font` and `prawn.FontError`
is `prawn.font.FontError`). `prawn.lower`, `prawn.model`, `prawn.raster`
and every `_`-prefixed name are internal. The test fails on any
difference. A deliberate API change updates the manifest in the same PR
(`uv run pytest tests/api --update-api`), which makes every API change
visible in review.

`tests/api/test_conventions.py` checks the rules of §3 across the whole
surface: every public name and public class member has a docstring (a
short, shrinking list of members owned by other areas is still exempt),
style and text options are keyword-only on every `Canvas` method, and
Canvas batch arguments are named after the batch node's fields.
`tests/api/test_docs.py` executes the §3 sketch and the README's code
blocks, so the documented API cannot drift from the real one.

**0.9 freeze candidate.** Version `0.9.0.dev0` (M5) is the candidate: the
manifest at that point is the proposed 1.0 surface, reviewed as a whole.
Until 1.0, changes to it still happen, but only to fix mistakes found in
that review, each listed in the change that makes it. From 1.0 on, the
project follows semantic versioning: removals and breaking changes only in
a major version.

---

## 10. Security and hygiene (public repository)

- **No secrets in the repo, ever.** `.gitignore` covers `.env*`, key and
  certificate files and local config. CI publishes to PyPI with **trusted
  publishing (OIDC)**, so no API token is stored anywhere. Proposed: a
  `gitleaks` secret-scanning step in CI and as a pre-commit hook.
- Hardened SVG parsing and resource limits (§4.4–4.5), because SVG is
  untrusted input in many use cases.
- Native backends validate every display-list buffer length on the Rust side
  before use. A malformed display list must never cause undefined behavior.
- Fuzzing: `cargo-fuzz` targets for the Rust backend live in
  `native/prawn-rs/fuzz` (serialized display lists, and the in-memory
  sections; whatever validates is rendered and must be band-invariant),
  run by hand on nightly Rust (`native/prawn-rs/README.md`); a
  hypothesis test compares raw, hostile display lists against the
  reference byte for byte. Later: `atheris` on the SVG reader.

---

## 11. Roadmap

| Milestone | Scope | Exit criteria |
|---|---|---|
| **M0** Scaffold ✅ | pyproject (uv), layout, CI, ruff, ty, API manifest test, secret scan, this doc | CI green on an empty package |
| **M1** Model ✅ | colors, geometry, nodes, batches, validation, limits, errors | Accept/reject tables pass |
| **M2** SVG I/O ✅ | writer, hardened reader, strict/lenient modes | Round-trip property passes; hostile-input suite passes |
| **M3** Lowering ✅ | resolve, flatten, stroke, dash, display list | Geometry property tests pass |
| **M4** Reference rasterizer ✅ | `Image`, PNG, sparse-scanline AA, analytic circles | Area invariants pass; goldens generated and reviewed |
| | *M4 status:* done: `Image` (buffer protocol, PNG/PPM), the hardened PNG decoder, the backend protocol and registry (entry points, `auto`, `PRAWN_BACKEND`), the reference backend (exact-area polygons, **exact also where edges cross** since 0.9, analytic circles, exact rects, layers, optional threads), `prawn.render` / `Canvas.render`. The conformance suite (§9.1 item 4, §9.2): 61 scenes in `tests/conformance/corpus` with reviewed goldens, run per backend in native and forced-fallback mode, an ink-based coverage check, sidecar tolerances with recorded evidence, and the optional resvg cross-check (60 scenes agree, 1 skipped with its reason); property tests in `tests/properties` for every backend (area, translation, fill-rule and opacity invariants). Balanced flattening of circles and ellipses, and a finer circle-batch fallback, so native and fallback circles agree within the default tolerance (§5) | |
| **M4.5** Text ✅ | font parsing (glyf, CFF), shaping, `Text` node, `measure()`, SVG `<text>` and outline output | Text conformance scenes pass; hostile-font suite passes |
| | *M4.5 status:* done: `prawn.font` (parsing, shaping, `measure`, `text_path`; hostile-font and HarfBuzz cross-check suites pass), text lowering to `FillPolygons`, `to_svg(text="outlines")`, `Canvas.text(font=...)` / `Canvas.texts(font=...)` with a family name or a `Font` (M5), and the text conformance scenes (sizes, anchors, baselines, kerning, ligatures, accents, Greek/Cyrillic, whitespace, missing glyphs, stroked text, text batches). The `Glyphs` op (§4.6, §5) is done (native in the reference, `prawn-rs` and `gl`) | |
| **M5** API freeze candidate (0.9) ✅ | benchmarks, docs, examples | API manifest locked for review |
| | *M5 status:* done: version `0.9.0.dev0` (not released); a whole-surface API review (§3: `font=` taking a name or a `Font`, `prawn.FontError`, no public `Font` constructor, keyword-only `Canvas(background=)` and `group(opacity=)`, `Canvas.texts(texts=)`, a `Rect` radius defaulting to the other one, `ReferenceBackend(subsamples=)` removed, the `arc_to` flag types and `Text.content` / `TextBatch.texts` decided (§4.1), a docstring on every public name and member) with its conventions test and a test that runs the §3 sketch and the README code (§9.5); `bench/run.py`, a unified benchmark (build, SVG write/parse, lower, raster per backend at 10³–10⁶ items) with `bench/results/baseline.json`; `examples/` (scatter plot, line chart, transformed pattern, text specimen, SVG to PNG); a README quick start. The manifest is ready for review | |
| | *Open after M5:* (1) glyph outlines, path arcs/Béziers and rounded-rect corners are flattened to inscribed chords, so text comes out about 0.5–0.7% light against exact coverage; every backend gets the same polygons, so the suite cannot see it (area-balanced Bézier flattening, then regenerate the goldens and re-measure the `[resvg] eps_area` values). (2) Whether a dash that crosses the start of a closed shape joins up there: prawn joins it, resvg and Skia do not (`stroke_dashes_curves`). (3) Text is slow in the reference (about 0.6 ms to lower and 1.3 ms to rasterize a short label), so the text benchmarks stop at 10⁴; the `Glyphs` op and native backends address it. (4) `Canvas.text(font=Font)` registers the font per process; a document rendered in another process needs the same registration there (documented, by design). (5) The license (§12) | |
| **M6** `rust` ✅ | scalar port + batch kernels, multithreaded | Full conformance suite passes |
| | *M6 status:* done: `native/prawn-rs` (separate distribution, maturin, PyO3 0.30, rayon; entry point `rust = "prawn_rs:RustBackend"`; installed into the dev venvs with `uv pip install -e native/prawn-rs`, see its README). The conformance suite, the raster properties and the whole test suite pass with it installed, on 3.14 and 3.14t; its own tests cover hostile display lists (Rust: one test per validation rule and 20 000 random mutations that must fail validation or render without panicking; Python: acceptance identical to `DisplayList.validate()` on mutated lists), thread-count invariance, concurrent renders and section mutation during renders on 3.14t, and the GIL being released. Byte-identical to the reference except native lines and polylines (≤ 1/255); speedups in §7.2. CI jobs for `prawn-rs` (§9.4) were added after M9. The fixed ~1 ms per 1024² render (target copy, background) was removed by `render_image` (§7.1). Open: render cost is not bounded by validation (a hostile list can still ask for a lot of work, e.g. 1024 nested layers each painted, or huge round caps at the 65536-segment cap), as for the reference | |
| **M7** `rust-avx512` ✅ | SIMD kernels | Conformance passes; benchmark speedup vs. `rust` |
| | *M7 status:* done: the `avx512` kernel variant in `native/prawn-rs` (entry point `rust-avx512 = "prawn_rs:RustAvx512Backend"`, runtime detection, `PRAWN_RS_DISABLE` for the forced-disabled path; crate MSRV 1.89 for the AVX-512 intrinsics). Byte-identical to `rust`: Rust tests compare every kernel with its scalar version bit for bit on randomized and adversarial inputs and whole renders byte for byte, both fuzz targets compare the variants, and Python tests check identity on all 61 conformance scenes and on random documents; the conformance suite and properties pass with it on 3.14 and 3.14t. Speedups and where SIMD does not help: §7.2 and `native/prawn-rs/README.md`. Open: the standard scenes gain little (≤ 1.3×); bigger wins there need algorithmic changes outside the kernels (scanline bookkeeping for small polygons). The exact vector `atan2` is done (§6: prawn defines its own `atan2`). Later: `rust-avx2`, the same kernels on AVX2 for CPUs without AVX-512 (§7.2) | |
| **M8** `gl` ✅ | headless EGL backend | Conformance passes on llvmpipe |
| | *M8 status:* done: `native/prawn-gl` (pure-Python distribution, ctypes to libEGL/libGL; entry point `gl = "prawn_gl:GLBackend"`; system packages and the proposed CI job in its README). Conformance and properties pass with it on 3.14 and 3.14t, byte-identical to the reference, with no `[gl]` tolerance overrides; its own tests cover unavailability (no EGL, macOS/Windows, GL too old, missing extension, failing shaders: all `available() == False` without exceptions), malformed and mutated display lists (rejected exactly as `DisplayList.validate()`), forced tiling/chunking/buffer splits, deep layers, concurrent renders and mutation during renders, and random display lists compared byte for byte (hypothesis). `auto` takes `gl` first only on a GPU (`hardware_accelerated()`, from `GL_RENDERER`); on llvmpipe, where it is 1.7–20× slower than `rust`, it comes after the CPU backends (§7.1). Open: `Lines`/`Polylines` not native; hardware GPUs untested (many lack desktop-GL framebuffer fetch), so the GPU rank in `auto` is not measured; a missing barrier between chunks of the polygon path may matter on real GPUs (llvmpipe orders it); an application calling `eglTerminate` on Mesa's shared surfaceless display also loses prawn's context | |
| **M9** `rust-amx` ✅ (not in `auto`) | experimental kernels | Conformance passes; ships only with a measured win |
| | *M9 status:* done, **not shipped as a default: no win.** The `amx` kernel variant in `native/prawn-rs` (`src/kernels/amx.rs`; entry point `rust-amx = "prawn_rs:RustAmxBackend"`), experimental and opt-in by name: removed from the registry's `auto` order (`PRIORITY`, §7.1). Exact INT8→INT32 tile prefix sums of fixed-point polygon row deltas (§7.2); Rust tests check the tile dot products against integer loops and the tile row sum against the scalar fixed-point sum bit for bit (row lengths around every tile boundary, ties, range limits, NaN), the availability decision for every refusal, and the real kernel refusal (ENOSPC with a small signal stack) and `PRAWN_RS_DISABLE=amx` in their own processes; Python tests cover registration, `auto` never choosing it, the permission not being requested at import, closeness to `rust` (identical on the corpus, ≤ 1/255 on random documents), and output independent of how many rows use the tiles. Conformance and properties pass with it on 3.14 and 3.14t, without overrides. Measured 0.51–0.64× of `rust-avx512` on polygon scenes, unchanged elsewhere (`bench/amx.py`; analysis in §7.2). Open: an AVX-512 integer scan beats both (a possible `rust-avx512` option if byte identity with `rust` were relaxed); `tdpbf16ps`-based uses were not pursued (BF16 cannot hold the coverage exactly) | |
| **1.0** | API frozen | — |

**Native backends after M9, measured together** (`bench/gl.py`, which runs
every available backend on the same display lists; raster stage, 1024²,
4-core Sapphire Rapids, Mesa 25.2 llvmpipe, best of 3, ms; `~` estimated,
skipped as over budget). Every image compared with the reference was
byte-identical.

| scene | n | reference | rust | rust-avx512 | rust-amx | gl (llvmpipe) |
|---|---:|---:|---:|---:|---:|---:|
| circles | 10⁴ | 912 | 7.0 | 5.4 | 5.5 | 24.9 |
| circles | 10⁵ | 9238 | 59.1 | 50.0 | 50.3 | 220 |
| rects | 10⁵ | 2417 | 12.6 | 11.0 | 10.7 | 94.8 |
| lines | 10⁵ | 6842 | 37.3 | 36.8 | 36.5 | 633 |
| texts | 10⁴ | 12488 | 143 | 137 | 142 | 774 |
| big circles and rings | 10³ | 2730 | 20.0 | 13.8 | 13.9 | 112 |
| self-crossing polygons | 10³ | 6296 | 68.3 | 39.0 | 68.8 | 1471 |
| layers | 10³ | 10106 | 38.2 | 20.6 | 20.5 | 455 |

So on this machine `auto` picks `rust-avx512` (§7.1): `rust-amx` gains
nothing where it differs (polygons, 0.57×), and `gl` on llvmpipe is
4–40× slower than `rust-avx512`.

---

## 12. Open questions

1. ~~**Minimum Python version.**~~ **Decided: 3.14+.** This also gives the
   officially supported free-threaded build (PEP 779), so the reference and
   fast-python backends may render tiles on real threads.
2. **License.** Not chosen yet. Until it is, the repository has no license
   file and accepts no outside contributions, so the copyright stays with one
   owner and any license can still be picked.
3. ~~**Blending space.**~~ **Decided: sRGB** (browser-compatible), as §6
   specifies; linear-light blending may become an opt-in later.
4. ~~**Reference sub-scanline count *S*.**~~ **Obsolete (0.9):** the
   reference now cuts its sub-bands at every edge crossing, so its coverage
   is exact everywhere and there is no *S* (§7.2).
5. **GL flavor.** Raw OpenGL via EGL + ctypes (no extra dependency) or wgpu
   (portable compute, adds a dependency to `prawn-gl` only)?
6. ~~**Batch input types.**~~ **Decided: both.** Any buffer-protocol object
   of an int or float format (NumPy arrays included, no NumPy dependency),
   and also sequences and scalars, which are copied into float64 columns
   (§4.1).
7. ~~**Text.**~~ **Decided: in v1**, with a bundled font plus user fonts,
   and `<text>` or outline SVG output (§4.6).
8. ~~**Writing systems for text.**~~ **Decided: Western scripts** (Latin,
   Greek, Cyrillic), left to right (§4.6).
9. ~~**hypothesis**~~ **Decided: yes**, as a development dependency
   (`[dependency-groups] dev`) for the property-based tests; it is never a
   runtime dependency.
10. ~~**`font=` with a `Font` object.**~~ **Decided (M5):** `Canvas.text` and
    `Canvas.texts` take a family name or a `Font`; a `Font` is registered
    under its family name only if that name is free or already means the
    same font, and never replaces another font (§3).
