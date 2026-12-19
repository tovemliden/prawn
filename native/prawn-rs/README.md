# prawn-rs

Rust rasterizer backends for [prawn](../../README.md), as a separate
distribution (Rust crate + PyO3 bindings, built with maturin; Python import
name `prawn_rs`). Installing it registers the `rust`, `rust-avx512`,
`rust-avx2`, `rust-neon` and `rust-amx` backends through the `prawn.backends`
entry-point group, so
`prawn.render(doc)` uses the best available one automatically
(`backend="auto"`; `rust-amx` is experimental and only used by name), and
`prawn.backends.available()` lists them. The core
`prawn` package stays pure Python and does not depend on this.

```python
import prawn as pw
from prawn_rs import RustAvx512Backend, RustBackend

img = pw.render(doc)  # "auto": rust-avx512, rust-avx2 or rust-neon, else rust (gl on GPUs first)
img = pw.render(doc, backend=RustBackend(threads=1))  # on the calling thread only
img = pw.render(doc, backend=RustAvx512Backend())
```

## What it does

* **Same output as the reference.** The rasterizers are line-by-line ports
  of the pure Python reference backend (DESIGN.md 7.2): exact-area polygon
  coverage, also where edges cross (row clusters, sub-bands cut at every
  crossing, nonzero and evenodd), analytic circles and rings, exact rects and frames,
  the same float operations in the same order, and the reference's rounding
  rule (DESIGN.md 6) for blending and layers. The result is byte-identical
  to the reference on every conformance scene except three, which differ
  by at most 1/255 (below).
* **Native ops:** `FillPolygons`, `Circles`, `Rects`, `Lines`, `Polylines`,
  `Glyphs`. Glyph masks (DISPLAYLIST.md 4, "Glyphs") are filled by the same
  polygon rasterizer on each mask's own canvas, once per render per
  (outline table, outline, subpixel offset, fill rule), in parallel, and
  held up to 64 MiB per render (`glyphs::MASK_BUDGET`; masks past that are
  computed where they are used); a band sums a label's masks in strips of
  at most `glyphs::STRIP_VALUES` pixels. Byte-identical to the reference.
  Masks are also kept **across renders** (`maskcache`): a process-wide
  cache keyed by the mask's content (a hash, then a full comparison of the
  mask size, contour counts, the float32 bits of every vertex, subpixel
  offset, fill rule and antialiasing; never a table index or pointer), so
  repeated renders of the same or similar text, from any display list,
  reuse them. One mutex, taken twice per render (look up, then add what
  was computed with the lock released); capped at 64 MiB
  (`maskcache::CACHE_BUDGET`, charged for values, outline copies and
  overhead), least recently used entries dropped first.
  `_native.mask_cache_info()` gives (entries, bytes, cap),
  `_native.set_mask_cache_budget(n)` changes the cap (0 turns it off) and
  `_native.mask_cache_clear()` empties it; none of them can change output.
  Lines and polylines are stroked in device space into the same pieces the
  lowering's stroker makes in user space (quads, miter/bevel/round joins,
  butt/square/round caps, dots for zero-length paths; round pieces
  flattened at 0.05 px, the fallback's tolerance at the default 0.1) and
  filled with nonzero, so they match the polygon fallback up to float
  rounding (at most 1/255 on the corpus).
* **Validation.** Every call copies the four sections out of the Python
  buffers (one owned copy per call, never a shared memoryview) and
  validates the copy completely in Rust (DISPLAYLIST.md 5: header, sizes,
  floats, op walk, 64-bit range checks, counts, enumerations, layers). It
  accepts exactly what `DisplayList.validate()` accepts (a property test
  checks this on mutated lists); malformed input raises
  `prawn.lower.DisplayListError`. Nothing panics across the FFI boundary,
  and the crate has no `unsafe` outside the two buffer copies in
  `src/python.rs` and the AVX-512, NEON and AMX kernels (below).
* **Parallel, GIL released.** The image is cut into horizontal bands (a few
  per thread) rendered with rayon; each band is computed bit-for-bit as in
  a full render, so the output does not depend on the thread count.
  Rendering runs detached from the interpreter (`Python::detach`), and the
  module declares `gil_used = false`, so it does not re-enable the GIL on
  free-threaded 3.14t.

## `rust-avx512`

The same rasterizers with AVX-512 kernels (`src/kernels/avx512.rs`,
`std::arch` intrinsics, runtime detection with `is_x86_feature_detected!`).
**Same bytes as `rust`**: every vector kernel performs the scalar kernel's
float64 operations, per lane, in the same order (no fused multiply-adds;
compares and blends with the scalar selections' NaN behaviour), so the
output is identical, not just within tolerance. Float32 lanes (16 wide)
would have moved roundings across `.5` ties, so the kernels use 8 float64
lanes.

* **Available** on x86-64 CPUs with AVX-512 F, BW, VL and DQ (Skylake-SP
  and later, Zen 4 and later). Elsewhere `RustAvx512Backend().available()`
  is False and `auto` picks `rust-avx2` (or `rust`); the crate compiles
  on any target.
  `PRAWN_RS_DISABLE=avx512` (a comma-separated list of kernel names)
  disables it on a CPU that has the features, for testing. The variable
  is read once, when `prawn_rs` is imported (renders run without the GIL
  and never read the environment), so set it before the import.
* **Kernels:** source-over blending of spans, per-pixel coverage rows and
  scattered pixels (gather/scatter), layer compositing (skipping
  transparent blocks), the polygon row prefix sum (sequential, as the float
  order requires, but adding only the nonzero deltas: a zero leaves the
  running sum's bits unchanged), per-column edge areas, and exact
  disc/ring coverage 8 pixels at a time (the scalar code's sorted cut
  points become 7 clamped candidates per pixel, with the same sums; the
  rows of a circle are batched so that small circles fill the lanes).
  The arctangent is prawn's own (`src/atan2.rs`, DESIGN.md 6: fdlibm's
  algorithm with only `+ - * /`), evaluated on 8 lanes with each lane's
  scalar operations, so it is bit-identical to the scalar one.
* **Unsafe:** the `#[target_feature]` entry points are called only through
  an `Avx512` value, which exists only after detection; masked or
  bounds-checked loads and stores (gather/scatter offsets are asserted in
  range first). Each block has its `SAFETY` comment.
* **Tests:** `tests/simd.rs` compares every kernel with the scalar one bit
  for bit (randomized and adversarial inputs: snapping thresholds, NaN,
  signed zeros, pixel-grid-aligned circles, sparse layers) and whole renders
  byte for byte (one test module per SIMD variant, `avx512::` and
  `avx2::`); `tests/simd_disabled.rs` and `tests/simd_avx2_only.rs` the
  disabled paths; both fuzz targets compare the variants with the scalar
  one; `tests/test_simd_backends.py` registration, identity with `rust` on
  random documents and on all conformance scenes, and the disabled paths
  from Python.

**Speedups** over `rust` (`uv run python bench/simd.py`, raster stage,
1024² canvas, 4-core Sapphire Rapids, default threads; single-threaded in
parentheses; noise about ±5%):

| scene | 10³ | 10⁴ | 10⁵ |
|---|---|---|---|
| `circles` (r 1-4) | 1.07× (1.14×) | 1.22× (1.20×) | 1.20× (1.24×) |
| `rects` (1-8 px) | 1.00× (1.10×) | 1.08× (1.26×) | 1.14× (1.31×) |
| `lines` | 1.00× (1.09×) | 1.05× (1.14×) | 1.10× (1.13×) |
| `texts` | 1.08× (1.04×) | 1.03× (1.04×) | |
| `big_circles` (r 8-60, rings) | 1.47× (1.47×) | 1.52× (1.54×) | 1.54× (1.54×) |
| `big_rects` (20-200 px) | 2.93× (3.04×) | 3.06× (3.14×) | 3.20× (3.15×) |
| `polygons` (large stars; 10² / 10³) | 1.57× (1.61×) | 1.64× (1.71×) | |
| `layers` (groups; 10² / 10³) | 1.49× (1.63×) | 1.82× (1.69×) | |

Where SIMD does not help: the standard bench scenes draw small
primitives, and their time goes elsewhere (profiles with `perf` on
`examples/render_dl.rs`). Small circles spent about a quarter of their
time in libm's `atan2`, called lane by lane, until prawn defined its own
(now vectorized; 100 small circles draw ~15% faster), and 512-bit square
roots and divisions are only a few times faster than scalar ones per
lane; small rects are bound by scattered memory accesses (the pixel loads
dominate); lines spend about half and text over 80% of their time in the
scanline bookkeeping (cutting sub-bands, sorting edges, crossings), which
is branchy, scalar and order-dependent. `prawn.render` uses the
`render_image` fast path (DESIGN.md 7.1): the image is allocated
uninitialized and written once, band by band, so the ~1 ms per 1024² render
that copying the target in and out used to cost is gone; at 10² items
writing the 4 MB image (~0.1–0.15 ms) is now the largest single cost. Large spans (big rects, layers,
polygon rows, disc interiors) are where the vector blending pays: up to
3×.

## `rust-avx2`

The `rust-avx512` kernels ported to AVX2 (`src/kernels/avx2.rs`), for
x86-64 CPUs without AVX-512 (most consumer CPUs before Zen 4), which would
otherwise run the scalar `rust`. **Same bytes as `rust`**, by the same
rule: 4 float64 lanes (`__m256d`), each performing the scalar kernel's
operations in the same order. FMA is not enabled (it would round
`a * b + c` once instead of twice), and nothing is reassociated or
approximated.

* **Available** on x86-64 CPUs with AVX2 (Haswell and later, Zen and
  later). `auto` prefers `rust-avx512` where both are available.
  `PRAWN_RS_DISABLE=avx2` disables it (read at import, like `avx512`).
* **Kernels:** the same set. Without mask registers, selections are
  compares and `vblendvpd`, and tails go through 4-element arrays. The
  blending kernels hold one pixel per vector (four channels), so a pixel's
  alpha is computed with the scalar operations; scattered pixels are
  blended per cell (AVX2 has gather but no scatter); a 4-column block of the
  row prefix sum without nonzero deltas is one vector add, other blocks
  run the scalar loop; edge areas, ring coverage and `atan2` are direct
  4-lane ports.
* **Tests:** every kernel check in `tests/simd_cases/` runs for both x86
  variants (`tests/simd.rs`: `avx512::...`, `avx2::...`); `tests/simd_avx2_only.rs` checks that
  disabling `avx512` keeps `avx2`; the fuzz targets and
  `tests/test_simd_backends.py` cover it like `rust-avx512`. GitHub's
  runners have AVX2, so CI runs them.

**Speedups** over `rust` (`bench/simd.py`, same machine and settings as
above, which has AVX-512 too; single-threaded, default threads in
parentheses; not measured on a CPU without AVX-512):

| scene | 10³ | 10⁴ | 10⁵ | `rust-avx512`, 10⁴ |
|---|---|---|---|---|
| `circles` | 1.03× (1.29×) | 1.10× (1.00×) | 1.05× (1.10×) | 1.36× (1.01×) |
| `rects` | 1.02× (1.08×) | 1.09× (0.96×) | 1.16× (0.98×) | 1.14× (1.10×) |
| `lines` | 1.06× (1.02×) | 1.11× (0.91×) | 1.12× (1.05×) | 1.07× (0.96×) |
| `texts` | 1.00× (0.98×) | 1.00× (1.02×) | | 0.93× (0.94×) |
| `big_circles` | 1.23× (1.22×) | 1.27× (1.42×) | 1.18× (0.99×) | 1.70× (1.75×) |
| `big_rects` | 2.09× (2.01×) | 2.36× (2.47×) | 2.37× (2.50×) | 2.79× (3.00×) |
| `polygons` (10² / 10³) | 1.34× (1.47×) | 1.38× (1.41×) | | 1.46× (1.45×) |
| `layers` (10² / 10³) | 1.37× (1.30×) | 1.40× (1.52×) | | 1.53× (1.76×) |

(The last column is `rust-avx512` in the same runs, at 10⁴, or 10³ for
`polygons` and `layers`.) Default-thread timings on this 4-core VM vary by
±20% between runs, so the small differences there are noise.
## `rust-neon`

The `rust-avx512` kernels on 128-bit NEON vectors (`src/kernels/neon.rs`),
for aarch64: Apple Silicon and ARM servers. **Same bytes as `rust`**, by
the same rules: each of the 2 float64 lanes performs the scalar kernel's
operations in the scalar order; no fused multiply-add (no `vfmaq_f64`, and
LLVM does not contract separate `vmulq_f64` and `vaddq_f64`: the release
build has no `fmadd`/`fmla`), no reciprocal estimates, no float32; every
selection is the scalar comparison plus `vbslq`, never `fmax`/`fmin`
(their NaN and signed-zero rules differ from the scalar `if`); float to
byte is `fmin` with 255 and `fcvtzu`, exactly Rust's saturating `as u8`.

* **Available** on every aarch64 build: NEON is part of the architecture
  (`target_feature = "neon"` is on by default), so there is no runtime
  detection; never elsewhere (the module compiles to the scalar defaults
  there). `PRAWN_RS_DISABLE=neon` turns it off, read once at import as for
  `avx512`.
* **Kernels:** all of `rust-avx512`'s: blending of spans, coverage rows and
  scattered pixels (4 pixels per step, widened by table lookup into 8
  vectors of `[r, g]` / `[b, a]`; tails through a padded copy), layer
  compositing (16 transparent pixels skipped per test), the row prefix sum
  (blocks of 8 zero deltas as vector adds, other blocks sequential), edge
  areas and ring coverage 2 per step, with prawn's `atan2` on 2 lanes. The
  vector `atan2` selects each lane's branch operands before its one
  division, so it divides as often as the scalar code. No integer (u8/u16)
  blending: the rounding rule is float64, and no integer formula
  reproduces it for every alpha.
* **Speed** (first measurement: GitHub's macOS arm64 runner,
  `bench/simd.py --sizes 1000 --repeat 5`, default threads, one run, so
  noisy): `big_rects` 1.58×, `polygons` 1.22×, `layers` 1.18×, `big_circles` 1.12×, small circles, lines and text 0.96–1.02×, small rects 0.85×. The gain comes from long spans (big rects, layers, wide
  polygon rows); small primitives are dominated by the image fill. The CI
  arm64 jobs keep printing this table; a kernel that turns out slower than
  scalar should lose its override (the trait default is the scalar
  kernel).
* **Tests:** `tests/simd_neon.rs` runs the same bit-for-bit kernel checks as
  `tests/simd.rs` (shared in `tests/simd_cases/`) plus the 2-lane `atan2`
  and every tail length; `tests/simd_neon_disabled.rs` the disabled path;
  `tests/test_neon_backend.py` registration, identity with `rust` on random
  documents and every conformance scene, and the disabled path;
  `tests/test_differential.py` compares it with the reference on raw
  display lists; both fuzz targets compare it with scalar. On x86-64 they
  run under emulation ("Testing on aarch64" below).

## `rust-amx` (experimental, opt-in by name)

`rust-avx512` with the polygon row prefix sum on Intel AMX tiles
(`src/kernels/amx.rs`). **It is slower than `rust-avx512`, so `auto` never
picks it** (it is not in the registry's priority order); use
`backend="rust-amx"` or `RustAmxBackend()`.

* **What runs on the tiles.** A polygon row's coverage is `run_k +
  cells[k]`, `run_k` the prefix sum of per-column deltas: a multiply by a
  triangular ones matrix. The float64 deltas are quantized to 64-bit fixed
  point (2⁻⁴⁸, ties to even), split into 8 byte limbs (one tile row = one
  limb of 64 columns), multiplied with `tdpbusd` by four constant
  triangular tiles (INT32 per-limb prefix sums, exact), and recombined in
  wrapping i64 arithmetic (exact) with the carries of earlier blocks. Rows
  under 128 columns use an AVX-512 integer scan instead (same bits); rows
  whose deltas could overflow (in practice only rows wider than 8191
  columns) the float sum. The other
  candidates (DESIGN.md 7.2) do not apply: there are no transforms left at
  raster time, and INT8/BF16 products cannot give the exact float64 areas.
* **Output.** The tile sum equals a scalar fixed-point sum bit for bit; it
  is within ~1e-15 of `rust`'s sequential float sum, so bytes can differ
  from `rust` by 1/255 at rounding ties only. On the 61 conformance scenes
  they are identical.
* **Available** on x86-64 Linux with AMX-TILE and AMX-INT8 (CPUID), tile
  state enabled by the OS (XCR0), the AVX-512 kernels, and the tile-data
  permission, requested with `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` once per
  process, on the first `RustAmxBackend().available()` (importing
  `prawn_rs` does not ask). The kernel refuses it, for example, while a
  thread has a signal stack too small for the AMX state (ENOSPC).
  `RustAmxBackend().unavailable_reason()` says why it is unavailable;
  `PRAWN_RS_DISABLE=amx` turns it off. Stable Rust (1.97) has no AMX
  intrinsics or target features, so the tile instructions are inline
  `asm!`.
* **Tests:** `tests/amx.rs` (tile dot products against integer loops, the
  tile row sum against the scalar fixed-point sum bit for bit, renders
  within 1/255 of `rust` and independent of threads and of how many rows
  use the tiles), `tests/amx_denied.rs` (a real kernel refusal),
  `tests/amx_disabled.rs`, `tests/test_amx_backend.py`.

**Measured** (`uv run python bench/amx.py --threads 1`, 1024², 4-core
Sapphire Rapids; speed relative to `rust-avx512`, above 1 is faster):
`polygons` 0.64× (10²) and 0.57× (10³), `wide_polygons` (stars spanning
the canvas) 0.55× and 0.51×; with every polygon row on the tiles `lines`
fall to 0.30×; scenes without wide polygon rows are unchanged within
noise. Per row (`cargo run --release --example amx_prefix`), in ns:

| columns | AVX-512 float (`rust-avx512`) | AVX-512 fixed-point scan | AMX tiles |
|---|---|---|---|
| 16, sparse | 27 | 15 | 276 |
| 128, sparse | 132 | 109 | 706 |
| 1024, sparse | 572 | 770 | 2753 |
| 1024, dense | 1378 | 823 | 2625 |

Why AMX loses: a sequential prefix sum is O(1) per column (and the AVX-512
one adds only the nonzero deltas), the matrix form O(64) multiply-adds
per column; worse, quantizing, splitting into 8 limbs and recombining are
AVX-512 passes that each cost about as much as the whole AVX-512 float
sum, and configuring the tiles costs ~80 ns per call. The exact integer
formulation pays off without AMX (an associative scan, 3 shifted adds per
8 columns), but changes bytes at ties, so `rust-avx512` keeps the float order.

## Layout

| Path | |
|---|---|
| `src/dl.rs` | display list parsing and validation (owned copies) |
| `src/render.rs` | band-parallel renderer, generic over the kernels |
| `src/kernels/` | `Kernels` trait (blending, coverage rows and scattered cells, layer composite, row prefix sum, edge areas, ring coverage) and its variants: `scalar.rs` holds the defaults, `avx512.rs` the AVX-512 kernels, `avx2.rs` the AVX2 ones, `neon.rs` the NEON ones, `amx.rs` the experimental AMX row sum |
| `src/scanline.rs`, `circle.rs`, `rect.rs`, `stroke.rs` | rasterizers (ports of the reference) and the line/polyline stroker |
| `src/surface.rs` | span sinks: where rasterizers send coverage |
| `src/python.rs` | the `prawn_rs._native` extension module (feature `python`) |
| `python/prawn_rs/` | `RustBackend`, `RustAvx512Backend`, `RustAvx2Backend`, `RustNeonBackend`, `RustAmxBackend` (the `Backend` protocol) |
| `tests/*.rs` | Rust integration tests: hostile lists, mutation fuzzing, raster invariants, memory, SIMD vs scalar (the kernel checks shared by the SIMD variants in `tests/simd_cases/`) |
| `tests/*.py` | Python tests specific to these backends, and differential tests against the reference |
| `examples/render_dl.rs` | times a serialized display list with each kernel variant (profiling aid) |
| `examples/amx_prefix.rs` | times the row prefix sum: AVX-512 float, fixed point, AMX tiles |
| `fuzz/` | cargo-fuzz targets (a separate crate, not in the package) |

**Further SIMD variants** plug in the same way (`rust-amx` did): a type in
`src/kernels/` that implements `Kernels` and overrides the methods it
accelerates (each override must give the same bytes as the default, or
document and test why not, as `amx` does; `BATCH = true` makes the circle
rasterizer batch scattered pixels for it), a `Variant` entry with its
runtime feature check, a `RustBackend` subclass with that `_kernel` name,
and an entry point in `pyproject.toml`.

## Development

From the repository root. Rust (cargo) is needed; maturin comes from PyPI
as the build backend. Install into the project venvs (the default
`uv sync` never builds Rust; note that a plain `uv sync` removes packages
it did not install, so re-run the install after it, or use
`uv sync --inexact`):

```sh
uv pip install -e native/prawn-rs                                # into .venv (3.14)
uv pip install --python .venv-ft/bin/python -e native/prawn-rs   # into .venv-ft (3.14t)
```

The Python code is editable; after changing Rust code, run the install
again (it rebuilds; maturin builds the release profile). Each interpreter
gets its own version-specific wheel (`cp314`, `cp314t`): abi3 cannot
target free-threaded builds.

Tests (CI runs the Rust checks and the Python tests below on Linux x86-64,
macOS arm64 and Linux arm64, for 3.14 and 3.14t: `.github/workflows/native.yml`):

```sh
uv run pytest native/prawn-rs/tests            # backend-specific Python tests
uv run pytest                                  # the whole suite, rust backend included
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest native/prawn-rs/tests
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest
cd native/prawn-rs
cargo test                                     # unit + integration tests (no Python needed)
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features python -- -D warnings
cargo fmt --check
```

### Testing on aarch64 from an x86-64 machine

The NEON kernels exist only in aarch64 builds. On an x86-64 Linux host the
Rust tests run under qemu user-mode emulation, with a cross linker (Debian
or Ubuntu packages; the target is installed for the pinned toolchain):

```sh
apt-get install -y qemu-user gcc-aarch64-linux-gnu libc6-dev-arm64-cross
cd native/prawn-rs
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu" \
cargo test --release --target aarch64-unknown-linux-gnu
cargo clippy --target aarch64-unknown-linux-gnu --all-targets -- -D warnings
```

(The variables are not in a `.cargo/config.toml`, so nobody else's build
depends on a cross linker.) The Python tests can run the same way: build an
aarch64 wheel with `maturin build --release --target
aarch64-unknown-linux-gnu -i python3.14` (same linker variable), and run an
aarch64 CPython (`uv python install cpython-3.14-linux-aarch64-gnu`) under
`qemu-aarch64` with that wheel, a `prawn` wheel, pytest and hypothesis on
its path (`QEMU_LD_PREFIX=/usr/aarch64-linux-gnu`; tests that start a
subprocess need qemu registered with binfmt_misc). Emulated timings say
nothing about real ARM CPUs.

To profile the kernels without Python, dump a display list
(`DisplayList.to_bytes()`) and time it with each variant:
`cargo run --release --example render_dl -- FILE.dl --threads 1`.

Long randomized runs (not part of the default test run):

```sh
# hypothesis: raw display lists (extreme coordinates, crossings, layers,
# odd canvas sizes) against the reference, byte for byte
PRAWN_RS_DIFF_EXAMPLES=30000 uv run pytest native/prawn-rs/tests/test_differential.py
# hypothesis: random documents, rust-avx512 and rust-avx2 (rust-neon) against rust, byte for byte
PRAWN_RS_SIMD_EXAMPLES=5000 uv run pytest native/prawn-rs/tests/test_simd_backends.py
PRAWN_RS_NEON_EXAMPLES=5000 uv run pytest native/prawn-rs/tests/test_neon_backend.py
# coverage-guided fuzzing (nightly Rust and `cargo install cargo-fuzz`);
# targets: display_list (serialized bytes), sections (the in-memory form)
cd native/prawn-rs/fuzz
cargo +nightly fuzz run -O display_list -- -max_total_time=300
cargo +nightly fuzz run -O sections -- -max_total_time=300
```

Both fuzz targets parse and validate arbitrary input and render whatever
validates, with and without antialiasing, on one thread and on several,
and with the AVX-512 and AVX2 kernels where the CPU has them (the NEON
kernels on aarch64), and fail on any panic, on output that depends on the band split, or on SIMD output
that differs from the scalar output.

The conformance suite (`tests/conformance`) and the raster properties
(`tests/properties`) parametrize over `prawn.backends.available()`, so they
run against `rust`, `rust-avx512`, `rust-avx2`, `rust-neon` and `rust-amx` automatically once they
are installed (and available). Benchmarks: `uv run python bench/run.py --stages raster`
measures every installed backend and prints the speedups over the
reference; `uv run python bench/simd.py` compares `rust` with `rust-avx2` and
`rust-avx512` (`rust-neon` on aarch64) head to head (and checks that they give the same bytes), `uv run python
bench/amx.py` `rust-avx512` and `rust-amx`.
