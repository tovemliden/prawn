# prawn: conventions for contributors and agents

`docs/DESIGN.md` is the specification. Read the sections relevant to your
task before writing code. If you have to deviate from it, update the design
doc in the same change and say why.

## Commands

```sh
uv sync                              # dev environment (Python 3.14)
uv run pytest                        # all tests
uv run pytest tests/unit/<area>      # one area
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest  # free-threaded; must pass
uv run ruff check <paths>            # lint
uv run ruff format <paths>           # format
uv run ty check                      # type check
uv run pytest tests/api --update-api # after a deliberate public API change
```

Native backends (separate distributions under `native/`, never a dependency
of the core or of the default `uv sync`). The Rust backend, `prawn-rs`
(details in `native/prawn-rs/README.md`):

```sh
uv pip install -e native/prawn-rs                               # build + install into .venv
uv pip install --python .venv-ft/bin/python -e native/prawn-rs  # and into .venv-ft
uv run pytest native/prawn-rs/tests                             # its own tests; `uv run pytest`
                                                                # then covers it too
(cd native/prawn-rs && cargo test && cargo fmt --check \
  && cargo clippy --all-targets -- -D warnings \
  && cargo clippy --all-targets --features python -- -D warnings)
```

Re-run the install after changing Rust code, and after a plain `uv sync`
(it removes packages it did not install; `uv sync --inexact` keeps them).
The same install registers `rust-avx512` (AVX-512 kernels, available on
CPUs with AVX-512 F/BW/VL/DQ) and `rust-avx2` (the same kernels on 4 lanes,
AVX2 without FMA, for CPUs without AVX-512); both byte-identical to `rust`,
tests in `native/prawn-rs/tests/simd*.rs` (one module per variant) and
`test_simd_backends.py`; `PRAWN_RS_DISABLE=avx512` / `avx2` turns them off;
`uv run python bench/simd.py` compares them with `rust`; and the
experimental `rust-amx` (Intel AMX tiles; never picked by `auto`, only by
name; tests in `native/prawn-rs/tests/amx*.rs` and `test_amx_backend.py`;
`PRAWN_RS_DISABLE=amx` turns it off; `uv run python bench/amx.py` compares
it with `rust-avx512`; the `display_list` fuzz target covers it too),
and `rust-neon` (NEON kernels, aarch64 only: always available there, never
elsewhere; byte-identical to `rust`; tests in
`native/prawn-rs/tests/simd_neon*.rs` and `test_neon_backend.py`;
`PRAWN_RS_DISABLE=neon` turns it off; `bench/simd.py` compares it with
`rust` on an ARM machine). On this x86-64 host, run its Rust tests under
qemu user-mode emulation (`apt-get install -y qemu-user
gcc-aarch64-linux-gnu libc6-dev-arm64-cross`, `rustup target add
aarch64-unknown-linux-gnu`):

```sh
(cd native/prawn-rs && \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu" \
  cargo test --release --target aarch64-unknown-linux-gnu)
```

The `gl` backend, `prawn-gl` (pure Python + ctypes; needs headless EGL and
OpenGL 4.3: `apt-get install -y libegl1 libegl-mesa0 libgles2 libopengl0
libgl1-mesa-dri`; details in `native/prawn-gl/README.md`): `uv pip install
-e native/prawn-gl` (and `--python .venv-ft/bin/python`), then `uv run pytest
native/prawn-gl/tests`; `prawn_gl.probe()` says why it is unavailable;
`uv run python bench/gl.py` benchmarks it against every available backend.

Competitor benchmark: `uv sync --group compare --inexact` (Skia, OpenCV,
Pillow, Cairo, aggdraw, matplotlib, moderngl; never a dependency of prawn),
then `uv run python bench/compare/run.py` (`--help` for kinds, sizes and
canvases; results in `bench/results/compare-*`).

`backend="auto"` order (DESIGN.md 7.1): `gl` on a GPU, `rust-avx512`,
`rust-avx2`, `rust-neon`, `rust`, `gl` on a software renderer (llvmpipe),
`reference`. CI for the native backends is `.github/workflows/native.yml`
(separate from the core jobs).
Performance regressions: `.github/workflows/bench.yml` times each push to
`main` against its parent, paired on one runner (`bench/regress.py`; DESIGN.md
9.4). Locally: `uv run python bench/regress.py --refs HEAD~1 HEAD` (builds
both into venvs under `--workdir`; `--only CASE,...` for a subset).
The macOS CI job builds `prawn-rs` for arm64; before pushing Rust changes,
check that target compiles cleanly too:

```sh
(cd native/prawn-rs && rustup target add aarch64-apple-darwin \
  && cargo clippy --target aarch64-apple-darwin --all-targets -- -D warnings \
  && PYO3_CROSS_PYTHON_VERSION=3.14 cargo clippy --target aarch64-apple-darwin \
     --all-targets --features python -- -D warnings)
```

The Rust toolchain is pinned in `native/prawn-rs/rust-toolchain.toml`, and CI
installs exactly that version. Local checks must use it too (rustup picks it
up automatically inside `native/prawn-rs`). To upgrade, bump the pin and fix
any new clippy lints in the same commit.

Run the free-threaded tests in their own environment, never in the shared
`.venv`: `UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest`.
(`uv run --python 3.14t` alone switches `.venv` to the free-threaded build,
and `uv sync --python 3.14` does not switch it back, because 3.14t satisfies
"3.14". If that happens, `rm -rf .venv && uv sync`.)

## Rules

- **Test first.** Write the failing test, then the implementation. Use
  hypothesis for properties; shared strategies live in `tests/strategies.py`
  (importable as `strategies`, since `tests/` is on the pytest pythonpath).
- **Zero runtime dependencies.** `src/prawn` imports only the standard
  library. Dev tools go in `[dependency-groups] dev`. Native backends live
  under `native/` as separate distributions.
- **Python 3.14+.** Use modern syntax freely. Code must be correct on the
  free-threaded build: no unsynchronized mutable module-level state.
- **Public API** = the names in `__all__` of the modules listed in
  `PUBLIC_MODULES` in `tests/api/test_public_api.py`. Anything else is
  internal. Change the public API only deliberately, and regenerate
  `tests/api/public_api.txt` in the same change.
- **Validation at construction.** Model objects are immutable and always
  valid. Errors are `prawn.ValidationError` with a path to the bad value.
- **Batches stay columnar.** Never create one Python object per primitive in
  batch code paths; use `array.array` / `memoryview`.
- **Untrusted input** (SVG, fonts, display lists in native code): bounds-check
  everything, enforce `prawn.Limits`, never fetch external resources.
- **No secrets, ever.** This is a public repo. Don't name files `secrets.*`
  (they are git-ignored on purpose).
- ruff and ty must pass, and tests must pass on 3.14 and 3.14t, before a
  change is done. Before committing, run `uv run ruff format --check` with no
  paths: ruff also formats Python code blocks in Markdown files (README,
  docs), and CI checks the whole tree.
