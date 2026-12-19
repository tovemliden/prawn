# prawn display list format, version 1

Status: **internal, versioned**. This is not public API (DESIGN.md 5.2). It
is the contract between the lowering pass (`prawn.lower`, pure Python) and
the backends (pure Python reference, Rust, GL). The Python implementation
is `src/prawn/lower/displaylist.py`; keep the two in sync and bump
`FORMAT_VERSION` on any incompatible change. A new opcode is not one:
lists without it read as before, and a backend only ever receives ops it
declares (DESIGN.md 5.1), so `Glyphs` (opcode 8) was added to version 1.

## 1. Overview

A display list is a **64-byte header** followed by four **sections**:

| Section | Element type | Contents |
|---|---|---|
| `ops` | uint32 | the op stream: fixed-size op records |
| `f32` | IEEE-754 float32 | coordinates, radii and sizes, in device pixels |
| `u32` | uint32 | counts (contours per item, vertices per contour or polyline) |
| `u8` | uint8 | RGBA8 colors, fill rules |

Ops refer to ranges of the three pools by **element offset and element
count** (not bytes). Pools may contain data that no op refers to, and ops
may share ranges; everything is read-only for backends.

In memory (`prawn.lower.DisplayList`) the sections are `array.array('I')`,
`array.array('f')`, `array.array('I')` and `bytearray` in native byte order,
so native code can take them through the buffer protocol without copying.
Serialized (`to_bytes()` / `from_bytes()`) everything is **little-endian**
and the sections follow the header back to back, in the order above, with
no padding (every section but `u8` has 4-byte elements, so all sections are
4-byte aligned).

Coordinates are **device pixels**: SVG axes (origin top-left, y down; pixel
*(i, j)* covers [i, i+1) × [j, j+1)), all transforms already applied.
Values are float32, so positions far from the origin lose precision
(about 1/16 px at 10^6); lowering rejects any coordinate that overflows
float32.

Colors are **sRGB RGBA8 with straight (non-premultiplied) alpha**. All
opacities (`fill-opacity`, `stroke-opacity` and group opacity that was
folded rather than put on a layer) are already multiplied into alpha,
rounded half up. Backends premultiply when they blend (the target image is
premultiplied, DESIGN.md 6).

## 2. Header

`struct` format `<8sHHIdd4sIIIII8x` (64 bytes):

| Offset | Size | Field | Rule |
|---:|---:|---|---|
| 0 | 8 | magic | `b"PRAWNDL\0"` |
| 8 | 2 | version | `1` |
| 10 | 2 | flags | bit 0: has background; other bits must be 0 |
| 12 | 4 | header_size | `64` |
| 16 | 8 | width | float64, finite, > 0 (document width in px) |
| 24 | 8 | height | float64, finite, > 0 |
| 32 | 4 | background | RGBA8 (straight alpha); all zero if flag bit 0 is clear |
| 36 | 4 | n_ops | number of op records in `ops` |
| 40 | 4 | ops_words | length of `ops` in uint32 words |
| 44 | 4 | f32_len | length of `f32` in elements |
| 48 | 4 | u32_len | length of `u32` in elements |
| 52 | 4 | u8_len | length of `u8` in bytes |
| 56 | 8 | reserved | must be zero |

The total size must be exactly
`64 + 4*ops_words + 4*f32_len + 4*u32_len + u8_len`.

The background, when present, is composited under everything (source-over
onto a transparent target). The image size in whole pixels is the
backend's choice (the reference uses `ceil(width) × ceil(height)`).

## 3. Op records

Every op is `[opcode, nwords, field...]` in uint32 words. `nwords` counts
the whole record including the two header words and **must equal** the
fixed size below; an unknown opcode is an error (no skipping). Fields marked
*f32* hold the bit pattern of a float32. *off* fields are element offsets
into the named pool; the range they start is given in the "Range" column.

| Op | Code | Words | Fields (after `opcode, nwords`) |
|---|---:|---:|---|
| LayerBegin | 1 | 3 | opacity *f32* |
| LayerEnd | 2 | 2 | — |
| FillPolygons | 3 | 10 | n_items, colors *off u8*, rules *off u8*, item_contours *off u32*, n_contours, contour_counts *off u32*, n_vertices, xy *off f32* |
| Circles | 4 | 11 | n, cx *off f32*, cy *off f32*, r *off f32*, fill_mode, fill *off u8*, stroke_mode, stroke *off u8*, stroke_width *f32* |
| Lines | 5 | 13 | n, x1 *off f32*, y1 *off f32*, x2 *off f32*, y2 *off f32*, stroke_mode, stroke *off u8*, width *f32*, cap, ux *f32*, uy *f32* |
| Rects | 6 | 13 | n, x *off f32*, y *off f32*, w *off f32*, h *off f32*, fill_mode, fill *off u8*, stroke_mode, stroke *off u8*, stroke_wx *f32*, stroke_wy *f32* |
| Polylines | 7 | 14 | n, counts *off u32*, n_vertices, xy *off f32*, stroke_mode, stroke *off u8*, width *f32*, cap, join, miter_limit *f32*, ux *f32*, uy *f32* |
| Glyphs | 8 | 15 | n_labels, color_mode, colors *off u8*, rule, label_glyphs *off u32*, n_glyphs, glyphs *off u32*, n_outlines, outlines *off u32*, n_contours, contour_counts *off u32*, n_vertices, xy *off f32* |

Ranges:

| Op | Range |
|---|---|
| FillPolygons | colors `u8[4*n_items]`, rules `u8[n_items]`, item_contours `u32[n_items]`, contour_counts `u32[n_contours]`, xy `f32[2*n_vertices]` (x, y interleaved) |
| Circles | cx, cy, r: `f32[n]` each |
| Lines | x1, y1, x2, y2: `f32[n]` each |
| Rects | x, y, w, h: `f32[n]` each |
| Polylines | counts `u32[n]`, xy `f32[2*n_vertices]` (interleaved) |
| Glyphs | colors: mode 1 `u8[4]`, mode 2 `u8[4*n_labels]`; label_glyphs `u32[n_labels]`; glyphs `u32[3*n_glyphs]`; outlines `u32[3*n_outlines]`; contour_counts `u32[n_contours]`; xy `f32[2*n_vertices]` (interleaved) |
| paint columns | mode 0: none (offset must be 0, no range); mode 1: one shared color `u8[4]`; mode 2: one color per item `u8[4*n]` |

Enumerations: fill rule `0` nonzero, `1` evenodd; cap `0` butt, `1`
round, `2` square; join `0` miter, `1` round, `2` bevel; paint mode `0`
none, `1` shared, `2` per item.

`Glyphs` columns: `glyphs` holds three columns of `n_glyphs` words each,
one after the other: the outline index of every glyph, then its `x16`,
then its `y16` (both int32, two's complement); `outlines` holds three
columns of `n_outlines` words: every outline's mask width `w`, then its
mask height `h`, then its contour count. Its `color_mode` is a paint mode
that must be 1 or 2 (a `Glyphs` op always paints).

## 4. Semantics

Ops are executed in order with source-over compositing (DESIGN.md 6).
Within an op, items are painted in order; for an item with both a fill and
a stroke, the fill is painted before the stroke (SVG paint order). Items
of one op are separate paints: two overlapping items blend twice.

**LayerBegin(opacity) / LayerEnd.** Everything between them is rendered
into a transparent offscreen layer of the target's size, which is then
composited onto what is below with the layer's alpha multiplied by
`opacity`. Layers nest; begin and end are balanced.

**FillPolygons.** The generic op every backend must support. Item *i* has
color `colors[4i:4i+4]`, fill rule `rules[i]` and the next
`item_contours[i]` contours; contour *k* has the next `contour_counts[k]`
vertices from `xy`. Contours are closed implicitly (last vertex to first).
The item's region is the set of points whose winding number over **all
contours of that item** is nonzero (nonzero rule) or odd (evenodd rule).
Contours may self-intersect and overlap; contours with fewer than three
vertices have no area. Stroke outlines are emitted as *many overlapping
positively oriented pieces* filled with nonzero, so a backend must
implement true nonzero filling (an accumulation-buffer rasterizer that
sums signed coverage per contour without clamping per sample row is not
enough).

**Circles.** Item *i*: fill paints the disc of radius `r[i]` around
(`cx[i]`, `cy[i]`); stroke paints the ring of points whose distance *d*
from the center satisfies `|d - r[i]| <= stroke_width / 2` (when the width
exceeds the diameter, the ring is a full disc). A stroke mode of 0, or a
width of 0, means no stroke. `r` is never negative; it can be 0 after
float32 rounding of a tiny circle, in which case only the stroke shows.
Lowering drops circles SVG does not render (r = 0 in the model).

**Lines.** Item *i* is the segment (`x1`,`y1`)–(`x2`,`y2`) stroked with
`width` and `cap`: butt is the rectangle of the segment widened by
width/2 on each side; square extends it by width/2 at both ends; round adds
half discs. A zero-length segment draws nothing with butt caps, a disc of
diameter `width` with round caps, and with square caps a square of side
`width` centered on the point with sides parallel to the unit vector
(`ux`, `uy`) (the device image of the user-space x axis, as SVG 2 says).
Lines have no fill.

**Rects.** Item *i* is the axis-aligned rectangle [x, x+w] × [y, y+h]
(`w`, `h` >= 0). Fill paints it. Stroke paints the mitered frame: the
rectangle grown by `stroke_wx / 2` left and right and `stroke_wy / 2` top
and bottom, minus the rectangle shrunk by the same amounts (no hole if
that is empty). The widths differ in x and y when the user-space transform
scales x and y differently. Lowering drops rects SVG does not render (w or
h = 0 in the model); a size can still be 0 after float32 rounding, and
then only the stroke shows.

**Polylines.** Polyline *i* has the next `counts[i]` vertices from `xy`;
it is open and stroked with `width`, `cap`, `join` and `miter_limit` as in
SVG: segments widened by width/2; at each interior vertex a miter (if the
miter length / width = 1 / sin(θ/2) <= miter_limit, θ the angle between
the segments), else a bevel, or a round join; caps at both ends. Repeated
vertices are ignored; a polyline whose vertices are all equal is a
zero-length path, drawn like a zero-length line. Fewer than two vertices
draw nothing. Polylines have no fill.

**Glyphs.** Filled text as cached coverage masks (DESIGN.md 4.6). The
op draws `n_labels` labels with the fill rule `rule`; label *i* has color
`colors[4i:4i+4]` (mode 2; mode 1: the shared color) and the next
`label_glyphs[i]` glyphs. A glyph *g* has an outline index `k` (into this
op's outline table), and a position `x16`, `y16`: the top-left corner of
its mask, in 1/16 pixel. Outline *k* is a polygon in the mask's own
frame: the next `contours_k` contours, contour *c* the next
`contour_counts[c]` vertices of `xy`, as in `FillPolygons`; every vertex
lies in [0, w − 15/16] × [0, h − 15/16], where `w`, `h` (1 to 256) is the
mask's size in pixels.

*The mask.* For a glyph with outline *k* and position (`x16`, `y16`), let
`X = floor(x16 / 16)` (an arithmetic shift: `x16 >> 4`), `fx = (x16 −
16·X) / 16` (that is `(x16 & 15) / 16`, in {0, 1/16, …, 15/16}), and the
same for `Y` and `fy`. The mask `M` is the `w × h` coverage image of the
polygon whose vertices are (`u + fx`, `v + fy`) for every vertex (`u`, `v`)
of outline *k*, each sum computed in float64 (`u` converted exactly from
float32, `fx` exact; one rounding), filled with `rule` by the
`FillPolygons` rasterizer on a canvas of `w` × `h` pixels (columns
[0, w), rows [0, h); a band render still computes the whole mask): `M[j][i]`
is the coverage that rasterizer gives pixel (*i*, *j*) (exact area, or the
center sample with antialiasing off), clamped as the rounding rule clamps
it: at or below 10⁻⁹ it is 0, at or above 1 − 10⁻⁹ it is 1. Mask pixel
(*i*, *j*) covers device pixel (`X + i`, `Y + j`) (integer arithmetic,
64-bit). A mask depends only on the outline, `fx`, `fy`, the rule and
antialiasing, never on `X` or `Y`, so a backend computes it once per render
and reuses it for every glyph with the same outline and subpixel offset.

*Labels.* A label is **one paint**: its coverage at device pixel *p* is
`min(1, C)`, where `C` is the float64 sum, starting from 0.0 and in glyph
order, of `M_g` at *p* over the label's glyphs *g* whose mask covers *p*.
That coverage is blended once with the label's color by the rounding rule
(DESIGN.md 6). Pixels outside the target are skipped (masks are clipped to
the canvas and to the band). Labels are painted in order; two labels that
overlap blend twice, as two `FillPolygons` items would. The sum equals the
coverage of the union of the glyphs (what one `FillPolygons` item of all
of them would paint) where the glyphs do not overlap; lowering emits a
label as `Glyphs` only when its glyphs' polygons stay apart (by more than
the snapping can move them, DESIGN.md 4.6), so for lowered lists the sum
never exceeds 1 except by float rounding.

Every backend computes `M` with the same float operations (the polygon
rasterizer, which all backends already share bit for bit, on exactly
representable or identically rounded inputs) and sums and blends in the same
order, so `Glyphs` is byte-identical across backends that implement it.

*Fallback.* For a backend without `Glyphs`, lowering emits, for each label,
one `FillPolygons` item with the label's color and `rule`, holding every
contour of its glyphs with the vertices `float32(X + (u + fx))`,
`float32(Y + (v + fy))` (float64 sums, then one rounding to float32). That
is the same polygons placed at the same positions; it differs from the
`Glyphs` op only by that float32 rounding of device coordinates (at most
2⁻²⁴ relative, 6·10⁻⁵ px at 1000 px) and by coverage being the union's
rather than the clamped sum of separately rasterized glyphs (equal up to
float rounding for disjoint glyphs), so both render within 1/255 of each
other in practice and well within the conformance tolerance.

Batch ops (Circles, Lines, Rects, Polylines) are only emitted when they
describe the batch exactly; otherwise lowering emits the equivalent
FillPolygons (capability fallback, DESIGN.md 5.1). The test suite checks
that both describe the same shapes: `tests/unit/lower/test_fallback.py`
contains an analytic oracle for each batch op that a new backend can port.

## 5. Validation (mandatory for native code)

A display list can come from anywhere (a file, a pickle, a bug), so
native backends **must** validate it completely before touching any
buffer, and must never rely on the Python side having done so. Validation
is cheap (one pass over the op stream plus a few linear scans) compared to
rendering. `DisplayList.validate()` is the reference implementation; a
native validator must accept exactly the same inputs.

1. **Header.** At least 64 bytes; magic, version, header_size and the
   reserved bytes exactly as specified; no unknown flag bits; zero
   background bytes without the flag; width and height finite and > 0.
2. **Sizes.** Compute the expected total with 64-bit (or checked)
   arithmetic and require it to equal the buffer length exactly. When the
   sections are passed as separate buffers, check each buffer's length
   against its header count instead.
3. **Floats.** Every value in `f32` is finite (no NaN, no ±inf). One way:
   sum the pool in float64; with fewer than 2^32 float32 values the sum
   cannot overflow, so it is finite exactly when every value is.
4. **Op walk.** Walk `ops` from word 0. Before reading a record, check that
   2 words remain; read opcode and nwords; reject unknown opcodes and any
   nwords other than the fixed size; check that nwords words remain. Count
   the records; at the end the count must equal `n_ops` and the walk must
   end exactly at `ops_words`.
5. **Ranges.** For every (offset, count) pair, compute `offset + count *
   element_multiplier` in **64-bit** arithmetic (`count * 4` and `count *
   2` overflow 32 bits) and require it to be `<=` the pool length. Never
   form a pointer before the check.
6. **Counts.** FillPolygons: the sum of `item_contours` (64-bit) must equal
   `n_contours` and the sum of `contour_counts` must equal `n_vertices`.
   Polylines: the sum of `counts` must equal `n_vertices`. Only then index
   contours and vertices by running offsets.
   Glyphs, in this order (a native validator must reject the same inputs;
   the order only decides the message): color mode and range; rule;
   `label_glyphs` range, and its sum must equal `n_glyphs`; `glyphs`
   range (`3*n_glyphs`), and every outline index must be `< n_outlines`
   (the positions are any int32); `outlines` range (`3*n_outlines`), every
   `w` and `h` in [1, 256] (`MAX_GLYPH_MASK`), and the sum of the contour
   counts must equal `n_contours`; `contour_counts` range, and its sum must
   equal `n_vertices`; `xy` range; then every vertex of outline *k*
   (contours and vertices taken by running offsets) must satisfy
   `0 <= u` and `u + 15/16 <= w` and the same for `v` with `h`, compared
   in float64 (exact). So every mask covers its whole polygon at any
   subpixel offset, and a mask never has more than 256 × 256 pixels.
7. **Enumerations.** Paint modes in {0, 1, 2} and offset 0 for mode 0;
   every fill rule byte in {0, 1}; cap and join in {0, 1, 2}.
   `Glyphs`: `color_mode` in {1, 2} (0 is rejected) and `rule` in {0, 1}.
8. **Op floats.** Every *f32* field is finite. LayerBegin opacity in
   [0, 1]; widths >= 0; miter_limit >= 1. Radii and rect sizes (`r`, `w`,
   `h`) must be >= 0.
9. **Layers.** The running layer depth never goes below 0, never exceeds
   1024, and is 0 at the end.

Sections passed as separate buffers must also have the documented element
type: `ops` and `u32` 4-byte unsigned (`I`), `f32` 4-byte float (`f`),
`u8` bytes (`B`), each one-dimensional and contiguous.
`DisplayList.validate()` checks this too, since a section is a plain
attribute that Python code could replace.

**Concurrency.** The in-memory sections are ordinary mutable Python
buffers, and on the free-threaded build (or whenever native code releases
the GIL) another thread could change them between validation and
rendering. Changing an index-bearing value (an op field, a count in `u32`,
a fill rule or paint byte in `u8`) after validation would turn a validated
list into an out-of-bounds read. Native backends must therefore either
copy the sections (at least `ops`, `u32` and `u8`, which are small) and
validate and render the copy, or hold the buffer exports for the whole
render and never trust a value they have not just checked. Holding the
exports keeps the sections from being resized, but not from being
written. The Python side never mutates a `DisplayList` after
`lower()` returns it.

A validated display list can be rendered without further bounds checks.
Rendering cost is not bounded by validation, though: backends should still
clip geometry to the target and may cap the number of edges they process.
For `Glyphs`, the memory a backend spends on masks must not grow with
hostile input beyond the list's own size: `prawn-rs` holds at most 64 MiB
of masks per render (masks past that are recomputed where they are used),
keeps masks across renders in a process-wide cache capped at 64 MiB (keyed
by the outline's content, compared in full on a hit, never by a table index
alone), and accumulates a label in strips of at most 2^16 pixels, whatever
the label's extent; `gl` keeps at most 64 MiB of masks per render and sums
labels in batches of at most 32 MiB of accumulators, splitting larger
labels into row bands and glyph segments; the reference caches masks per
band and op table.

## 6. Precision and limits

* Curves are flattened so that the polyline is within the lowering
  tolerance (default 0.1 px) of the true curve in device space; strokes are
  expanded in user space and transformed afterwards, with the outline
  within the tolerance of the ideal one (half for flattening, half for
  round joins and caps). Joins inside a flattened curve are always round:
  the true path has no corner there.
* Straight-segment geometry (polylines, polygons, `Polylines` batches,
  paths without curves) has no flattening error; half the tolerance goes
  to simplification instead (DESIGN.md 5, step 2), which drops vertices so
  that the outline moves by at most that half. Fills: the whole half
  (0.05 px) is the corridor around the boundary (fills of curves spend the
  whole tolerance on flattening, so this is the stricter of the two).
  Solid strokes: the stroke's flattening half, split into a quarter of the
  tolerance (0.025 px) for the centerline corridor and a quarter for the
  joins and caps whose directions change (miter and bevel joins at
  vertices that turn by at most 2β and 4β, caps and segment pieces near
  open butt or square ends); corners are kept with their neighbours, so
  their joins are unchanged. The round pieces keep their half, so a
  simplified stroke is within the tolerance of the original's ideal
  outline. Dashed strokes, curves and text are not simplified. Lowered
  vertex counts of long polylines are therefore not those of the input; the
  op's vertices are a subset of it that keeps every polyline's endpoints.
* One curve segment produces at most 65536 line segments, and arcs, round
  joins and round caps at most 65536 per full turn (so a smaller sweep
  gets proportionally fewer); past these caps the tolerance bound no longer
  holds (only for geometry about 10^8 times larger than the tolerance).
  A dash pattern
  that would produce more than 10^6 dashes over one stroke (all subpaths of
  one element together) is ignored (the stroke is drawn solid).
* One `lower()` call makes at most `Limits.max_lowered_vertices` (default
  10^8) vertices from curves, arcs, round joins and caps and dashes: each
  is charged to a per-call budget before its vertices are made (a dashed
  stroke is charged two vertices per estimated dash), and exceeding it
  raises `DisplayListError`. Straight input segments and the specialized
  batch ops are not charged; they are bounded by the model limits.
* A transform that overflows float64 (nested scales, an extreme viewBox)
  raises `DisplayListError`. Singular transforms draw nothing; that test is
  scale invariant, so a tiny but invertible scale such as 1e-200 still
  draws.
* Layers nest at most 1024 deep; lowering raises `DisplayListError` rather
  than emit a deeper list (reachable only with a raised
  `Limits.max_depth`).
* Every pool holds fewer than 2^32 elements; lowering raises
  `DisplayListError` for larger scenes and for coordinates that overflow
  float32.
