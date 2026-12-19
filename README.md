# prawn

High-speed 2D drawing of geometric primitives for Python.

prawn builds a validated SVG model of what you draw, can write it out as SVG,
and rasterizes it with interchangeable backends: a pure Python reference, and
optional native ones (Rust, Rust with AVX-512 or NEON, headless OpenGL,
and an experimental Intel AMX variant). The core package has no runtime
dependencies.

**Status:** 0.9 API freeze candidate (milestone M5). The public API is
recorded in [`tests/api/public_api.txt`](tests/api/public_api.txt) and open
for review before 1.0. Besides the pure Python reference backend there are
two native distributions, built from source for now:
[`prawn-rs`](native/prawn-rs/README.md) (backends `rust`, `rust-avx512`,
`rust-avx2`, `rust-neon` and the experimental `rust-amx`; M6, M7, M9) and
[`prawn-gl`](native/prawn-gl/README.md) (backend `gl`, headless OpenGL;
M8).
See [docs/DESIGN.md](docs/DESIGN.md) for the design and roadmap.

## Quick start

prawn needs Python 3.14 or newer (the free-threaded 3.14t build works too).
It is not on PyPI yet; install it from a checkout:

```sh
uv add /path/to/prawn        # or: pip install /path/to/prawn
```

### Draw

```python
import prawn as pw

c = pw.Canvas(400, 300, background="white")
c.rect(20, 20, 160, 100, rx=8, fill="#3a7", stroke=pw.Stroke("black", width=2))
c.circle(280, 80, 50, fill=pw.Color.from_floats(1.0, 0.2, 0.2, 0.8))
c.line(20, 280, 380, 160, stroke=pw.Stroke("navy", width=3, cap="round", dash=(8, 4)))
c.polygon([(200, 280), (240, 200), (280, 280)], fill="gold", stroke="black")
c.path(
    pw.Path().move_to(300, 280).cubic_to(320, 180, 380, 300, 380, 200), fill=None, stroke="purple"
)

with c.group(transform=pw.Affine.translate(100, 200) @ pw.Affine.rotate(-20), opacity=0.6):
    c.ellipse(0, 0, 60, 25, fill="steelblue")  # drawn rotated, at half opacity
```

Every call validates its arguments at once (errors are `prawn.ValidationError`
with a path such as `Document.children[3].style.fill`) and returns the node
it added. Style arguments are keyword-only and the same everywhere: `fill`,
`stroke`, `stroke_width`, `opacity`, `fill_rule`, `fill_opacity`,
`stroke_opacity`. Left out, they inherit from the enclosing group; `None`
means no paint. Colors are CSS strings, `pw.Color(r, g, b, a=255)` with ints
in 0..255, or `pw.Color.from_floats(...)`.

### Batch

Batches are the fast path. Columns can be sequences, scalars (broadcast) or
any buffer such as `array.array` or a NumPy array; no Python object is
created per item.

```python
import array, random

n = 100_000
xs = array.array("d", (random.uniform(0, 400) for _ in range(n)))
ys = array.array("d", (random.uniform(0, 300) for _ in range(n)))
c.circles(cx=xs, cy=ys, r=1.0, fill="steelblue", opacity=0.5)  # one shared color
c.circles(cx=xs[:3], cy=ys[:3], r=[4, 5, 6], fill=["red", "green", "blue"])  # per item
c.lines(x1=[0, 0], y1=[10, 20], x2=400, y2=[10, 20], stroke="gray", stroke_width=0.5)
c.rects(x=[10, 30], y=[270, 250], w=15, h=[20, 40], fill=bytes([255, 0, 0, 255, 0, 0, 255, 255]))
c.polylines(x=[0, 50, 100, 0, 50], y=[0, 40, 0, 100, 60], counts=[3, 2], stroke="black", fill=None)
```

Per-item colors are a sequence of colors or RGBA8 bytes (4 per item,
straight alpha).

### Text

Text uses the bundled Noto Sans (Latin, Greek, Cyrillic) or fonts you load.
There is no system font lookup, so output is the same on every machine.

```python
c.text(200, 30, "Δt = 3.2 ms", size=14, anchor="middle", fill="black")
c.texts(x=[50, 150, 250], y=290, texts=["0", "10", "20"], size=10, anchor="middle")

font = pw.Font.load("MyFont.otf")  # .ttf or .otf, parsed as untrusted input
c.text(20, 60, "Hello", font=font, size=24)  # a Font, or a family name such as "sans-serif"
m = pw.Font.default().measure("Δt = 3.2 ms", 14)  # width, ascent, descent, ink bbox
```

`font=` takes a family name (resolved through `prawn.font.get` when the text
is rendered) or a `prawn.Font`. A `Font` is stored by its family name and
registered under it if that name is free; if a different font already has
the name, the call raises `ValidationError` rather than replacing it. Use
`prawn.font.register(font, "My Name")` and `font="My Name"` in that case.

### Save PNG and SVG

```python
from pathlib import Path

img = c.render()  # a pw.Image: RGBA8, premultiplied alpha
img.save_png("out.png")  # stdlib-only PNG encoder
svg = c.to_svg()  # <text> stays text; c.to_svg(text="outlines") converts it to paths
Path("out.svg").write_text(svg, encoding="utf-8")

doc = pw.svg.parse(Path("in.svg").read_bytes())  # hardened reader, strict by default
pw.render(doc).save_png("in.png")
```

`c.document` is the immutable, validated model (`pw.Document`) behind both.
An `Image` exposes the buffer protocol, so `numpy.asarray(img)` is a
`(height, width, 4)` uint8 view without a copy.

### Choose a backend

```python
pw.backends.available()  # ['rust-avx512', 'rust-avx2', 'rust', 'reference', 'rust-amx'] with prawn-rs
img = c.render(backend="reference")  # by name
img = c.render(backend=pw.backends.ReferenceBackend(threads=4))  # or an object
img = c.render(antialias=False)  # every pixel fully in or out
```

`backend="auto"` (the default) picks the fastest available backend, or the
one named by the `PRAWN_BACKEND` environment variable (for example
`PRAWN_BACKEND=reference`). The backend changes speed, never the meaning
of a drawing: every backend passes the same conformance suite.

The native backends are separate distributions under `native/`. Install
them from a checkout (`prawn-rs` needs a Rust toolchain; `prawn-gl` needs
headless EGL and OpenGL 4.3, e.g. Mesa's `libegl1 libegl-mesa0 libgles2
libopengl0 libgl1-mesa-dri` on Debian/Ubuntu):

```sh
uv pip install /path/to/prawn/native/prawn-rs   # rust, rust-avx512, rust-avx2, rust-neon, rust-amx
uv pip install /path/to/prawn/native/prawn-gl   # gl
```

| Backend | From | Speed on a 4-core Sapphire Rapids, 1024² | `auto` order |
|---|---|---|---|
| `gl` on a GPU | `prawn-gl` | not measured yet | 1st |
| `rust-avx512` | `prawn-rs` | 1.0–3.3× `rust` (x86-64 with AVX-512) | 2nd |
| `rust-avx2` | `prawn-rs` | 1.0–2.5× `rust` (x86-64 with AVX2, for CPUs without AVX-512) | 3rd |
| `rust-neon` | `prawn-rs` | 1.0–1.6× `rust` (aarch64; first CI measurement) | 3rd (on ARM) |
| `rust` | `prawn-rs` | 18–215× the reference (multithreaded) | 4th |
| `gl` on a CPU rasterizer (llvmpipe) | `prawn-gl` | 4.5–42× the reference, 1.7–20× slower than `rust` | 5th |
| `reference` | `prawn` | the pure Python oracle | last |
| `rust-amx` | `prawn-rs` | experimental, 0.5–0.65× `rust-avx512` on polygons | by name only |

`pw.backends.get("auto").name` tells which one `auto` picked.

### Limits

Untrusted input (SVG, fonts, huge batches) is bounded by `pw.Limits`:

```python
with pw.Limits(max_svg_bytes=1 << 20, max_document_nodes=100_000).use():
    doc = pw.svg.parse(untrusted)
```

## Examples and benchmarks

[`examples/`](examples) has short runnable scripts (scatter plot of 10⁵
points, line chart, geometric pattern, text specimen, SVG to PNG); each
writes PNG and SVG files to `examples/out/`:

```sh
uv run python examples/line_chart.py
```

`uv run python bench/run.py` times model building, SVG writing and parsing,
lowering and rasterizing for every available backend at 10³ to 10⁶
primitives, and writes `bench/results/latest.json`. The numbers for the
reference backend on one machine are in
[`bench/results/baseline.json`](bench/results/baseline.json).
`uv run python bench/regress.py --refs main~1 main` checks two commits for
a slowdown, timing them interleaved on this machine (CI runs it on every
push to `main`; DESIGN.md §9.4).

`bench/compare/` draws the same scenes (primitives, text, a scatter plot, a
line chart, a map) with prawn and with Skia, OpenCV, Pillow, Cairo, aggdraw,
matplotlib and moderngl, and reports speed next to each library's pixel error
against prawn's exact coverage. The other libraries are an optional
dependency group, never installed with prawn:

```sh
uv sync --group compare --inexact
uv run python bench/compare/run.py --canvas 256,1024,4096
```

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 or newer.

```sh
uv sync                     # create .venv with dev tools
uv run pytest               # tests
uv run ruff check           # lint
uv run ruff format          # format
uv run ty check             # type check
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest  # free-threaded build
```

If you change the public API on purpose, update the recorded API and commit
the change together with your code:

```sh
uv run pytest tests/api --update-api
```

## License

No license has been chosen yet, so no rights to use or redistribute this
code are granted for now. Outside contributions are not accepted until a
license is in place.
