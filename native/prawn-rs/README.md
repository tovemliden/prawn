# prawn-rs

Rust rasterizer backends for [prawn](../../README.md), as a separate
distribution (Rust crate + PyO3 bindings, built with maturin; Python import
name `prawn_rs`). Installing it registers the `rust` backend through the
`prawn.backends` entry-point group, so `prawn.render(doc)` uses it
automatically (`backend="auto"`), and `prawn.backends.available()` lists it.
The core `prawn` package stays pure Python and does not depend on this.

```python
import prawn as pw
from prawn_rs import RustBackend

img = pw.render(doc)  # "auto": rust when installed
img = pw.render(doc, backend=RustBackend(threads=1))  # on the calling thread only
```

## What it does

* **Same output as the reference.** The rasterizers are line-by-line ports
  of the pure Python reference backend (DESIGN.md 7.2): exact-area polygon
  coverage, also where edges cross (sub-bands cut at every crossing,
  nonzero and evenodd), analytic circles and rings, exact rects and frames,
  the same float operations in the same order, and the reference's rounding
  rule (DESIGN.md 6) for blending and layers. The result is byte-identical
  to the reference on every conformance scene except three, which differ
  by at most 1/255 (below).
* **Native ops:** `FillPolygons`, `Circles`, `Rects`, `Lines`, `Polylines`.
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
  `src/python.rs`.
* **Parallel, GIL released.** The image is cut into horizontal bands (a few
  per thread) rendered with rayon; each band is computed bit-for-bit as in
  a full render, so the output does not depend on the thread count.
  Rendering runs detached from the interpreter (`Python::detach`), and the
  module declares `gil_used = false`, so it does not re-enable the GIL on
  free-threaded 3.14t.

## Layout

| Path | |
|---|---|
| `src/dl.rs` | display list parsing and validation (owned copies) |
| `src/render.rs` | band-parallel renderer, generic over the kernels |
| `src/kernels/` | `Kernels` trait (blend, coverage rows, layer composite, row prefix sum) and its variants; `scalar.rs` holds the defaults |
| `src/scanline.rs`, `circle.rs`, `rect.rs`, `stroke.rs` | rasterizers (ports of the reference) and the line/polyline stroker |
| `src/surface.rs` | span sinks: where rasterizers send coverage |
| `src/python.rs` | the `prawn_rs._native` extension module (feature `python`) |
| `python/prawn_rs/` | `RustBackend` (the `Backend` protocol) |
| `tests/*.rs` | Rust integration tests: hostile lists, mutation fuzzing, raster invariants, memory |
| `tests/*.py` | Python tests specific to this backend, and differential tests against the reference |
| `fuzz/` | cargo-fuzz targets (a separate crate, not in the package) |

**SIMD variants** (`rust-avx512`, `rust-amx`, next milestones) plug in
without touching the scalar code: add a zero-sized type in
`src/kernels/` that implements `Kernels` and overrides the methods it
accelerates (each override must give the same bytes as the default), a
`Variant` entry with its runtime feature check, a `match` arm in
`src/python.rs`, a `RustBackend` subclass with that `_kernel` name, and an
entry point in `pyproject.toml`.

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

Tests:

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

Long randomized runs (not part of the default test run):

```sh
# hypothesis: raw display lists (extreme coordinates, crossings, layers,
# odd canvas sizes) against the reference, byte for byte
PRAWN_RS_DIFF_EXAMPLES=30000 uv run pytest native/prawn-rs/tests/test_differential.py
# coverage-guided fuzzing (nightly Rust and `cargo install cargo-fuzz`);
# targets: display_list (serialized bytes), sections (the in-memory form)
cd native/prawn-rs/fuzz
cargo +nightly fuzz run -O display_list -- -max_total_time=300
cargo +nightly fuzz run -O sections -- -max_total_time=300
```

Both fuzz targets parse and validate arbitrary input and render whatever
validates, with and without antialiasing, on one thread and on several,
and fail on any panic or on output that depends on the band split.

The conformance suite (`tests/conformance`) and the raster properties
(`tests/properties`) parametrize over `prawn.backends.available()`, so they
run against `rust` automatically once it is installed. Benchmarks:
`uv run python bench/run.py --stages raster` measures every installed
backend and prints the speedups over the reference.
