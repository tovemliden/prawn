# prawn — High-Level Design

Status: **draft v0.1** · Date: 2026-12-11

prawn is a Python library for drawing 2D geometric primitives at high speed.
It has one fixed public API and a validated in-memory SVG model. Rasterization
is done by interchangeable backends: pure Python first, then Rust, AVX-512,
OpenGL and Intel AMX. All backends must pass one shared conformance test suite.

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
 (pure Py)   (scalar)  (SIMD)       (experimental) (GPU)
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

## 3. Public API (sketch)

This is the API that gets frozen. Names are provisional until the 1.0 freeze.

```python
import prawn as pw

c = pw.Canvas(800, 600, background="white")

# Single primitives: SVG semantics, keyword-only style arguments
c.rect(10, 10, 200, 100, fill="#3a7", stroke=pw.Stroke("black", width=2))
c.circle(400, 300, 50, fill=pw.Color.from_floats(1.0, 0.2, 0.2, 0.8))
c.line(0, 0, 800, 600, stroke=pw.Stroke("blue", width=1.5, cap="round"))
c.polygon([(10, 10), (60, 10), (35, 50)], fill="gold", fill_rule="evenodd")
c.path(
    pw.Path().move_to(0, 0).cubic_to(50, 0, 50, 100, 100, 100).close(), fill="none", stroke="black"
)

# Batched primitives: the fast path. Takes sequences or buffer-protocol
# arrays (array.array, memoryview, NumPy arrays) without depending on NumPy.
c.circles(cx=xs, cy=ys, r=3.0, fill="steelblue")  # scalar broadcasts
c.circles(cx=xs, cy=ys, r=rs, fill=colors_rgba_u8)  # per-item columns
c.lines(x1=a, y1=b, x2=c_, y2=d, stroke=pw.Stroke("black", width=0.5))
c.rects(x=xs, y=ys, w=ws, h=hs, fill=fills)

# Groups: transform and opacity
with c.group(transform=pw.Affine.translate(100, 0) @ pw.Affine.rotate(30), opacity=0.5):
    c.circle(0, 0, 10, fill="red")

doc: pw.Document = c.document  # immutable, validated model
svg: str = c.to_svg()  # serialization
img: pw.Image = c.render(backend="auto", antialias=True)
img.save_png("out.png")  # stdlib-only PNG encoder (zlib + struct)

doc2 = pw.svg.parse(svg, strict=True)  # parse + validate untrusted input
pw.render(doc2, backend="reference")
pw.backends.available()  # ['reference', 'rust', 'rust-avx512', ...]
```

### API principles

- **Batches are first-class.** A batch call stores its data as columns, one
  flat `array.array('d')` per attribute. It does not create one Python object
  per primitive. That is the only way the pure Python core stays usable at
  10⁶ primitives, and it lets accelerated backends take the buffers without
  copying.
- **Broadcasting.** Any batch attribute can be a scalar or a column of length
  N. Mismatched lengths raise `ValueError` at the call site.
- **Keyword-only style.** `fill=`, `stroke=`, `stroke_width=`, `opacity=`,
  `fill_rule=`, `fill_opacity=`, `stroke_opacity=`. Strings are parsed once
  into typed values (`Color`, `Stroke`). `Color(r, g, b, a=255)` takes ints
  in 0..255; floats in [0, 1] go through `Color.from_floats`, so the two are
  never confused.
- **Same output on every backend.** The `backend=` argument changes speed,
  never meaning. Visual output is identical within the conformance tolerance
  (§9).
- **Errors.** One exception hierarchy: `prawn.PrawnError` ⊃
  `ValidationError` (bad input, carries a path to the offending node or
  attribute), `SvgParseError`, `UnsupportedFeatureError`,
  `BackendUnavailableError`.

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
also used by text outlines and the lowering pass. Group opacity is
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
  nesting depth, path segments, batch length, text length, SVG bytes and
  font bytes. They are configurable through `prawn.Limits`, with sane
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

- **Writer.** Deterministic output: stable attribute order, shortest
  round-trip float formatting (`repr`), and no timestamps. This makes SVG
  output usable for golden tests.
- **Reader.** It is built on `xml.etree` with hardening: documents containing
  `<!DOCTYPE` or entity declarations are rejected before parsing (this guards
  against XXE and billion-laughs attacks without `defusedxml`), external
  references are never fetched, and the `Limits` apply.
- **Strictness.** With `strict=True` (the default), any unsupported element,
  attribute or value raises `UnsupportedFeatureError`. With `strict=False`,
  unsupported parts are dropped and reported in a returned list of warnings.
- **Round-trip property.** `parse(to_svg(doc)) == doc` for every valid
  `doc`. This is tested property-based (§9.1).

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
)  # M1 has the Text node with font_family: str; the font= argument comes with prawn.font
c.texts(x=xs, y=ys, text=labels, size=10)  # batched labels for plots
m = font.measure("Δt = 3.2 ms", size=14)  # width, ascent, descent, bbox
```

`measure()` is essential for plot layout, so it is part of the core API.

**Pipeline.** Text never reaches a backend as text:

1. *Font parsing* (`prawn.font`, pure Python): the sfnt container and the
   `cmap`, `head`, `hhea`, `hmtx`, `maxp`, `loca`/`glyf` (TrueType quadratic
   outlines), `CFF` (cubic outlines), `kern`/`GPOS` (kerning) and `GSUB`
   (ligatures) tables. Fonts are untrusted input: every offset and length is
   bounds-checked, and `Limits` cap glyph counts and table sizes.
2. *Shaping*: characters → glyph IDs and positions (mapping, kerning,
   standard ligatures).
3. *Lowering*: glyph outlines become paths, which follow the normal
   flatten → `FillPolygons` route. A specialized `Glyphs` op (glyph ID,
   position, size, color, plus a reference to cached outlines) lets backends
   that support it, such as a GL glyph atlas, render many labels fast.
   Backends without it get the fallback, as in §5.1.
4. No hinting: glyphs are rendered from unhinted outlines with the normal
   analytic anti-aliasing. That keeps every backend consistent and is how
   most modern renderers work at plot-label sizes.

The SVG reader accepts `<text>` with prawn's supported attributes
(`x`, `y`, `font-family`, `font-size`, `text-anchor`,
`dominant-baseline`, fill and stroke). `font-family` resolves only to the
bundled font or fonts the caller registered; anything else is an error in
strict mode.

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
   and a flattening tolerance (default 0.1 device pixel).
3. **Stroke.** Strokes are expanded into fill polygons: joins, caps, dashes
   and miter limit. They are filled with nonzero.
4. **Emit ops** into a `DisplayList`:
   - `FillPolygons(edges, fill_rule, color)`: the generic op. Every backend
     must support it.
   - Specialized batch ops: `Circles`, `Lines`, `Rects` and `Polylines`,
     carrying columnar float32 arrays in device space plus per-item or shared
     colors.

### 5.1 Capability negotiation

Each backend declares the ops it handles natively, for example
`{"FillPolygons", "Circles", "Lines"}`. The lowering pass **falls back** for
any op a backend lacks: a `Circles` op becomes `FillPolygons` (circles
flattened to polygons). So a new backend is correct as soon as it implements
`FillPolygons`, and it gets faster op by op. Fallback and native rendering of
the same scene must agree within tolerance, and the conformance suite tests
this.

### 5.2 Display list format

The display list is a flat, documented binary layout (header + op stream +
float32 and uint8 buffers). Rust and GL backends get it as memoryviews with
no copying or per-op Python calls. Its format is internal and versioned. It
is *not* part of the public API.

---

## 6. Raster contract (shared by all backends)

| Aspect | Decision |
|---|---|
| Coordinate system | SVG: origin top-left, y down; pixel *(i, j)* covers [i, i+1) × [j, j+1) |
| Pixel format | RGBA8, **premultiplied alpha**, row-major, tightly packed (stride = 4·width) |
| Color space | sRGB-encoded storage. Blending is done in sRGB space, as browsers and resvg do. Linear-light blending may become an opt-in later |
| Compositing | Porter–Duff *source-over* only (v1) |
| Anti-aliasing | Coverage = area of the shape inside the pixel, computed analytically. `antialias=False` means coverage is 0 or 1, sampled at the pixel center |
| Fill rules | nonzero and evenodd, correct for self-intersecting paths |
| Group opacity | Rendered to an offscreen layer and composited (SVG semantics), only when opacity < 1 and the group has more than one child; otherwise it is folded into the child's alpha |
| Rounding | Defined in the reference. Other backends match within tolerance (§9.2) |

`prawn.Image` holds width, height and a `bytearray`, and exposes the buffer
protocol, so `numpy.asarray(img)` works without copying. It encodes PNG and
PPM with the stdlib only.

---

## 7. Backends

### 7.1 Interface

```python
class Backend(Protocol):
    name: str  # "reference", "rust-avx512", …
    supported_ops: frozenset[str]

    def available(self) -> bool: ...  # runtime CPU/GPU feature detection
    def render(self, dl: DisplayList, target: Image) -> None: ...
```

Backends are discovered through `importlib.metadata` entry points (group
`prawn.backends`), so optional distributions register themselves when
installed. `backend="auto"` picks the fastest available backend, using a
static priority order (gl > rust-amx > rust-avx512 > rust > reference) that
can be overridden with `PRAWN_BACKEND`.

### 7.2 Planned backends

| Backend | Distribution | Implementation notes |
|---|---|---|
| `reference` | `prawn` (core) | Pure Python. **Clarity over speed**: it defines correct output. A sparse-scanline rasterizer with exact horizontal area coverage and *S* sub-scanlines per pixel row (default *S* = 16), which handles both fill rules exactly on self-intersecting paths. Analytic coverage for circles. |
| `fast-python` | `prawn` (core) | Optional later step: a faster pure Python path (integer arithmetic, `array` tricks, span filling) for users without native wheels. It is tested like any other backend. |
| `rust` | `prawn-rs` (PyO3 + maturin) | Scalar port of the reference, plus specialized kernels for batch ops (signed-distance coverage for circles and lines). Tiled and multithreaded (rayon). |
| `rust-avx512` | `prawn-rs` | Same crate, `std::arch` AVX-512 kernels with runtime detection (`is_x86_feature_detected!`). 16-lane f32 coverage evaluation, prefix-sum accumulation and blending. |
| `rust-amx` | `prawn-rs` | **Experimental.** Intel AMX is a tile matrix-multiply unit (BF16/INT8 dot products). It is not a natural fit for rasterization. Candidate uses: (a) batch affine transforms as matrix multiplies, (b) the scanline accumulation step, since a row prefix sum equals a multiply by a triangular ones matrix (INT8 deltas → INT32 accumulators), (c) evaluating many primitives against a pixel tile at once. It needs OS opt-in on Linux (`arch_prctl(ARCH_REQ_XCOMP_PERM)`). It only ships if benchmarks show a real win over AVX-512. |
| `gl` | `prawn-gl` | Headless OpenGL 4.3+ / GLES 3.1 through EGL. Instanced quads with analytic coverage in the fragment shader for batch ops, and stencil-then-cover or compute for `FillPolygons`. It reads back into `Image`. |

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
├── native/
│   ├── prawn-rs/               # Rust crate + Python bindings (later)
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
   visible.

### 9.2 Tolerance-based image comparison

For backend output *B* and reference golden *R*, the comparison passes when
all of these hold:

- per-channel |B − R| ≤ **T_max** for every pixel (default 8/255);
- the fraction of pixels with any channel differing by more than **T_px**
  (default 2/255) is ≤ **P_budget** (default 0.5 %);
- the total coverage (alpha sum) differs by ≤ **ε_area** (relative).

Thresholds are set per scene in a sidecar file
(`corpus/<name>.toml`, read with the stdlib `tomllib`), so a hard scene can
be loosened without loosening all of them. On failure the test writes
`actual.png`, `expected.png` and `diff.png` to an artifacts directory.

Goldens are produced only by the reference backend (`python -m
prawn.tools.regen_goldens`). Changes to them are reviewed as images in PRs.
As an optional CI cross-check, the reference is also compared against
**resvg** when it is installed. resvg is never a dependency.

### 9.3 Tooling

The runtime needs nothing beyond the stdlib. Development uses:

- **uv** for environments, locking (`uv.lock`), running and building;
- **pytest** for tests;
- **ruff** for linting and formatting;
- **ty** for type checking.

These are declared as a development dependency group in `pyproject.toml`
(`[dependency-groups] dev`) and are never installed with the package.
Whether to add **hypothesis** for the property-based tests (§9.1, item 3) is
still open (§12).

### 9.4 CI matrix

- Core: CPython 3.14 and newer (including the free-threaded 3.14t build) on
  Linux, macOS and Windows. The reference backend plus all non-native tests.
- `prawn-rs`: Linux x86-64 runners. AVX-512 and AMX tests are skipped with a
  clear reason when the runner lacks those features. A self-hosted or
  dedicated Sapphire Rapids runner is needed for real AMX coverage.
- `prawn-gl`: Mesa llvmpipe (software GL) in CI, so GPU tests run headless.

### 9.5 Freezing the API

`tests/api/` holds a checked-in manifest of every public name and its
signature (generated with `inspect`). The test fails on any difference. A
deliberate API change updates the manifest in the same PR, which makes every
API change visible in review. From 1.0 on, the project follows semantic
versioning: removals and breaking changes only in a major version.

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
- Fuzzing (later): `atheris` on the SVG reader, `cargo-fuzz` on the Rust
  rasterizer.

---

## 11. Roadmap

| Milestone | Scope | Exit criteria |
|---|---|---|
| **M0** Scaffold ✅ | pyproject (uv), layout, CI, ruff, ty, API manifest test, secret scan, this doc | CI green on an empty package |
| **M1** Model | colors, geometry, nodes, batches, validation, limits, errors | Accept/reject tables pass |
| **M2** SVG I/O | writer, hardened reader, strict/lenient modes | Round-trip property passes; hostile-input suite passes |
| **M3** Lowering | resolve, flatten, stroke, dash, display list | Geometry property tests pass |
| **M4** Reference rasterizer | `Image`, PNG, sparse-scanline AA, analytic circles | Area invariants pass; goldens generated and reviewed |
| **M4.5** Text | font parsing (glyf, CFF), shaping, `Text` node, `measure()`, SVG `<text>` and outline output | Text conformance scenes pass; hostile-font suite passes |
| **M5** API freeze candidate (0.9) | benchmarks, docs, examples | API manifest locked for review |
| **M6** `rust` | scalar port + batch kernels, multithreaded | Full conformance suite passes |
| **M7** `rust-avx512` | SIMD kernels | Conformance passes; benchmark speedup vs. `rust` |
| **M8** `gl` | headless EGL backend | Conformance passes on llvmpipe |
| **M9** `rust-amx` | experimental kernels | Conformance passes; ships only with a measured win |
| **1.0** | API frozen | — |

---

## 12. Open questions

1. ~~**Minimum Python version.**~~ **Decided: 3.14+.** This also gives the
   officially supported free-threaded build (PEP 779), so the reference and
   fast-python backends may render tiles on real threads.
2. **License.** Not chosen yet. Until it is, the repository has no license
   file and accepts no outside contributions, so the copyright stays with one
   owner and any license can still be picked.
3. **Blending space.** sRGB (browser-compatible, proposed) or linear light
   (more physically correct)?
4. **Reference sub-scanline count *S*.** 16 is proposed. It trades reference
   speed against how tight the tolerances can be.
5. **GL flavor.** Raw OpenGL via EGL + ctypes (no extra dependency) or wgpu
   (portable compute, adds a dependency to `prawn-gl` only)?
6. **Batch input types.** Accept any buffer-protocol object (proposed), or
   also arbitrary iterables, with a copy?
7. ~~**Text.**~~ **Decided: in v1**, with a bundled font plus user fonts,
   and `<text>` or outline SVG output (§4.6).
8. ~~**Writing systems for text.**~~ **Decided: Western scripts** (Latin,
   Greek, Cyrillic), left to right (§4.6).
9. **hypothesis** as a development dependency for property-based tests?
