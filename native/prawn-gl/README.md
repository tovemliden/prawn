# prawn-gl

Headless OpenGL rasterizer backend for [prawn](../../README.md), as a
separate pure-Python distribution (import name `prawn_gl`). It talks to
`libEGL` and the GL driver through `ctypes` only: no compiled extension,
no Python dependency besides prawn. Installing it registers the `gl`
backend through the `prawn.backends` entry-point group:

```python
import prawn as pw
from prawn_gl import GLBackend, probe

print(probe())  # "llvmpipe (LLVM 20.1.2, 256 bits) | OpenGL 4.5 ... | EGL surfaceless"
img = pw.render(doc, backend="gl")
img = pw.render(doc, backend=GLBackend(native_ops=False))  # polygons only
```

`GLBackend().available()` is False, without raising, wherever the backend
cannot run: no `libEGL` (or one that does not load), macOS, Windows, no
headless EGL display, OpenGL older than 4.3 core, a driver without
`GL_EXT_shader_framebuffer_fetch` or without enough shader storage
bindings, or shaders that the driver does not compile. `probe()` says why.
`PRAWN_GL_DISABLE=1` disables it; `PRAWN_GL_LIBEGL=/path/libEGL.so.1`
picks the EGL library; `PRAWN_GL_DEBUG=1` checks `glGetError` after every
GL call (slow; for debugging).

## System requirements

Linux (or another POSIX system with Mesa) with:

* EGL with `EGL_EXT_platform_base` and a headless display:
  `EGL_MESA_platform_surfaceless` (tried first) or an EGL device
  (`EGL_EXT_platform_device` with `EGL_EXT_device_enumeration`). The
  context is made current without a surface where the display has
  `EGL_KHR_surfaceless_context` and `EGL_KHR_no_config_context`, else on a
  1x1 pbuffer. The default (window-system) display is not used;
* desktop OpenGL 4.3 core profile or later (compute shaders, shader
  storage buffers), `GL_ARB_gpu_shader_fp64` (core since 4.0), and
  `GL_EXT_shader_framebuffer_fetch`.

Mesa's llvmpipe (software, any x86-64 or arm64 machine) provides all of
it. On Debian/Ubuntu (tested on Ubuntu 24.04 with Mesa 25.2):

```sh
apt-get update
apt-get install -y libegl1 libegl-mesa0 libgles2 libopengl0 libgl1-mesa-dri
```

(`libgl1-mesa-dri` pulls in the gallium drivers, llvmpipe among them;
`libgles2` is not used by prawn-gl but is part of the usual EGL set.)
Only Mesa llvmpipe has been tested. Hardware drivers that lack
`GL_EXT_shader_framebuffer_fetch` on desktop GL (or fp64) cannot run
prawn-gl; `available()` is then False and `probe()` names what is missing.

## Install and test

```sh
export UV_SYSTEM_CERTS=1; unset UV_NATIVE_TLS
uv pip install -e native/prawn-gl                         # into .venv
uv run pytest native/prawn-gl/tests                       # backend tests
uv run pytest tests/conformance tests/properties -k gl    # the shared suites
# free-threaded build:
uv pip install --python .venv-ft/bin/python -e native/prawn-gl
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest native/prawn-gl/tests
uv run python bench/gl.py                                 # benchmarks
```

`native/prawn-gl/tests/test_differential.py` renders random display lists
(hypothesis; `PRAWN_GL_DIFF_EXAMPLES`, default 300) and requires the same
bytes as the reference backend.

CI: the `gl` job in `.github/workflows/native.yml` installs the Mesa
packages above on `ubuntu-latest` and runs these tests, the conformance
suite and the properties with `LIBGL_ALWAYS_SOFTWARE=1`, on 3.14 and
3.14t; it fails (rather than skipping) if `gl` is not available there.

## Selection by `backend="auto"`

`GLBackend().hardware_accelerated()` is False when `GL_RENDERER` names a
CPU rasterizer (llvmpipe, softpipe, swrast, lavapipe, Windows WARP) or the
backend is unavailable. The registry (DESIGN.md 7.1) then tries `gl` only
after `rust-avx512`, `rust-neon` and `rust`, just before the reference, since on
llvmpipe `gl` is 1.7–20× slower than `rust` (below) but still faster than
the reference. On a GPU `gl` comes first; that has not been measured yet.

## How it renders

The output is **byte-identical to the reference backend** for the same
display list: on all 62 conformance scenes with native ops and in
fallback mode (antialiased and not), and on random display lists
(`Glyphs` ones included). No `[gl]` tolerance overrides are needed. The
shaders are ports of the reference's Python code, in double precision,
doing the same float operations in the same order.

* **Target and blending.** The canvas is an `RGBA8UI` texture attached to
  a framebuffer object, in tiles of at most 2^24 pixels (wider canvases
  are split in columns too). Fixed-function blending cannot reproduce the
  reference's rounding rule (DESIGN.md 6), so every fragment shader reads
  the destination pixel with framebuffer fetch (`inout uvec4`) and writes
  `floor(S*a + D*(1-a) + 0.5)` per channel itself, with
  `a = A/255 * coverage` in double precision (coverage at most 1e-9 is
  skipped, at least 1 - 1e-9 is 1, as in the reference). Fetch is ordered
  per pixel in primitive order, so overlapping items blend in display-list
  order. Device row 0 is texture row 0, so readback needs no flip; the
  target `Image` is uploaded first and read back after (rendering
  composites over it).
* **Circles and rects** are instanced quads (one instance per item and
  part, fill then stroke) over the item's device bounds, whose fragment
  shaders compute the reference's analytic coverage: exact disc and ring
  areas per pixel (the reference's cell integrals, with prawn's own `atan2`,
  DESIGN.md 6, ported to double precision with every operation `precise`,
  since GLSL has no double trigonometry),
  exact rect and frame areas, and the point-sampled forms when
  `antialias=False`.
* **Polygons** (`FillPolygons`, which includes every fallback: lines,
  paths, text) run the reference's exact-area scanline (`scanline.py`) in
  compute shaders: edges are cut into per-row pieces and binned per item
  and pixel row (counting, prefix sums, scatter), each item row is then
  computed by one invocation in the reference's edge order, split into
  the reference's row clusters (shell sorts and a difference array in
  per-row scratch) and cut at every exact crossing into sub-bands
  (nonzero and evenodd), with signed areas
  accumulated into cells and a running sum. One instanced pass then
  blends the rows onto the target, item by item. Large inputs are chunked
  (2^20 vertices per chunk, split again by items or rows when a buffer
  would exceed the driver's shader storage limit).
* **Group opacity** draws into an offscreen layer texture per nesting
  depth (allocated on first use), composited onto the parent with the
  reference's layer formula by a shader.
* **Validation**: every render copies the display list's sections (one
  private copy per call; never a shared memoryview) and validates the copy
  (`DisplayList.validate`) before drawing; malformed lists raise
  `prawn.lower.DisplayListError`. The target buffer is pinned for the
  duration of the call.

Native ops are `FillPolygons`, `Circles`, `Rects` and `Glyphs`; `Lines`
and `Polylines` use the lowering's polygon fallback (as in the reference).

* **Glyphs** (text as glyph masks, DISPLAYLIST.md 4): a mask is the
  polygon compute passes run on the mask's own canvas (`u_mask`: the
  item's width is the mask width, its vertices are moved by the subpixel
  offset in double precision, rows [0, h)), and a pack pass stores each
  row's coverage, snapped as the reference's spans are, in a mask buffer
  of doubles. Masks are kept for the render (by outline table, outline,
  subpixel offset and rule; at most 64 MiB, `_renderer.GLYPH_MASK_BYTES`,
  or one mask, past which the cache starts over). Labels are summed in
  batches (at most 32 MiB of double accumulators and 2^20 glyphs): one
  dispatch per glyph rank adds the k-th glyph of every label of the batch,
  so each pixel's sum is in glyph order and no two invocations touch one
  accumulator; one instanced draw then blends each label's `min(sum, 1)`
  once. A label whose accumulators exceed the budget is split into row
  bands, and one whose masks or glyphs do, into glyph segments summed in
  order, so GPU memory stays bounded for any list.

## Thread safety

One EGL context per process, created on first use. Renders from several
threads are serialized by a module lock: a render makes the context
current on its thread, draws, reads back, and then restores whatever EGL
context (and bound API) the thread had before, so an application that has
its own EGL context current keeps it. ctypes releases the GIL (or does not
hold the thread state, on free-threaded builds) during GL calls, so other
Python threads keep running. Concurrent renders do not run in parallel on
the GPU; use the `rust` backend for CPU parallelism.

**`fork()`.** A child forked from a process that has already started EGL
(any `available()`, `probe()` or render) cannot use it: the driver's
worker threads do not survive the fork, and a context created on the
inherited display hangs on its first draw (seen with llvmpipe). In such a
child `available()` is False, `probe()` says why, a render raises
`BackendUnavailableError`, and `backend="auto"` picks the next backend.
The module lock is recreated in the child, so a fork while another thread
was rendering does not deadlock it. To render with `gl` in subprocesses,
use the `spawn` or `forkserver` start methods (forkserver is the default
on Linux since Python 3.14), or fork before the first use.

**Memory.** Between renders the backend keeps the base tile texture, two
layer textures and storage buffers of up to 32 MiB each; deeper layers and
bigger buffers needed by one render are freed at its end.

## Limits

* One polygon row (one item, one pixel row) must fit the shader storage
  limit (128 MiB on llvmpipe: millions of edges); otherwise
  `RuntimeError`.
* Startup (loading EGL, creating the context, compiling the shaders) costs
  about 0.1-0.25 s once per process, on the first `available()` or render.

## Performance (llvmpipe)

On llvmpipe the "GPU" is the CPU: the shaders are double precision code
compiled by LLVM and run on all cores. `uv run python bench/gl.py`, raster
stage, 1024 x 1024, 4-core Sapphire Rapids, Mesa 25.2.8 llvmpipe, quiet
machine (load average about 1.5), best of 3, milliseconds (`~`: estimated,
skipped); `rust` is `prawn-rs` as built at the time of measurement:

| scene | n | gl | reference | rust |
|---|---:|---:|---:|---:|
| circles | 10^3 | 5.9 | 96 | 2.0 |
| circles | 10^5 | 231 | 9 651 | 61 |
| circles | 10^6 | 2 163 | ~96 500 | 560 |
| rects | 10^3 | 2.0 | 25 | 1.2 |
| rects | 10^5 | 92 | 2 463 | 13 |
| rects | 10^6 | 752 | 25 671 | 130 |
| lines (polygon fallback) | 10^5 | 728 | 7 019 | 38 |
| texts | 10^4 | 783 | 12 168 | 142 |
| big circles and rings | 10^4 | 1 151 | 28 909 | 210 |
| self-crossing star polygons | 10^3 | 1 482 | 6 613 | 73 |
| layers (opacity groups) | 10^3 | 450 | 11 028 | 48 |

So on a CPU, `gl` is 4.5-42x faster than the reference but 1.7-20x slower
than `rust`: llvmpipe pays for double precision fragment and compute
shaders, per-fragment framebuffer fetch, and a scanline that runs one
invocation per item row. Every measured image was byte-identical to the
reference. A hardware GPU with fp64 and framebuffer fetch would change the
picture entirely (and consumer GPUs run fp64 at 1/32-1/64 rate); none was
available to measure.
