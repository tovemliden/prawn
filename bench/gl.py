"""The ``gl`` backend (prawn-gl, M8): the raster stage against the CPU backends.

Renders the same display list with ``gl`` and, for comparison, ``reference``
(where it fits the time budget) and ``rust``, ``rust-avx2``, ``rust-avx512`` and
``rust-amx`` (those of them that are available, with prawn-rs installed),
and checks that ``gl`` gives the same bytes as ``reference`` wherever both
ran. Each backend renders the display list lowered for its own supported
ops (``gl`` draws ``Lines`` and text through the polygon fallback). Reported:
the best of ``--repeat`` runs, after one warm-up render (the first render
of a process also creates the EGL context and compiles the shaders; that
one-off cost is printed separately).

Scenes: the four of ``bench/run.py`` (``circles``, ``rects``, ``lines``,
``texts``: small primitives on a 1024 x 1024 canvas) and three with large
primitives:

- ``big_circles``: discs radius 8-60 and stroked rings, translucent;
- ``polygons``: large self-crossing star polygons (nonzero and evenodd);
- ``layers``: groups at opacity 0.7 holding large rects and circles.

On Mesa llvmpipe, the GL "GPU" is the CPU (LLVM-compiled shaders on every
core), so these numbers measure a software rasterizer running double
precision shaders; a hardware GPU behaves very differently (fast, if it
has fp64; prawn-gl needs ``GL_EXT_shader_framebuffer_fetch`` too).

Stdlib only. Run (with prawn-gl installed, see native/prawn-gl/README.md):

    uv run python bench/gl.py
    uv run python bench/gl.py --scenes circles,polygons --sizes 1000,100000
"""

import argparse
import array
import datetime
import json
import math
import os
import platform
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

import prawn as pw
from prawn.lower import lower

sys.path.insert(0, str(Path(__file__).parent))
import run as bench_run  # bench/run.py: the standard scenes

SIZE = bench_run.SIZE
STANDARD = ("circles", "rects", "lines", "texts")
LARGE = ("big_circles", "polygons", "layers")
SCENES = STANDARD + LARGE
DEFAULT_SIZES = (1_000, 10_000, 100_000, 1_000_000)
SCENE_SIZES = {"texts": (1_000, 10_000), "polygons": (100, 1_000), "layers": (100, 1_000)}
RESULTS = Path(__file__).with_name("results")


def _col(rng: random.Random, n: int, lo: float, hi: float) -> array.array[float]:
    return array.array("d", [rng.uniform(lo, hi) for _ in range(n)])


def build_large(scene: str, n: int) -> pw.Document:
    rng = random.Random(f"gl-{scene}-{n}")  # noqa: S311 - benchmark data, not crypto
    c = pw.Canvas(SIZE, SIZE, background="white")
    match scene:
        case "big_circles":
            c.circles(
                cx=_col(rng, n, 0, SIZE),
                cy=_col(rng, n, 0, SIZE),
                r=_col(rng, n, 8, 60),
                fill=pw.Color(70, 130, 180, 120),
            )
            c.circles(
                cx=_col(rng, n // 2, 0, SIZE),
                cy=_col(rng, n // 2, 0, SIZE),
                r=_col(rng, n // 2, 8, 60),
                stroke=pw.Color(20, 20, 20, 200),
                stroke_width=3,
            )
        case "polygons":
            for i in range(n):
                cx, cy, r = rng.uniform(0, SIZE), rng.uniform(0, SIZE), rng.uniform(30, 250)
                k = rng.choice((5, 7, 9, 11))
                step = 2 * math.pi * (k // 2) / k  # a {k/(k//2)} star: self-crossing
                pts = [(cx + r * math.cos(j * step), cy + r * math.sin(j * step)) for j in range(k)]
                c.polygon(
                    pts,
                    fill=pw.Color(rng.randrange(256), 60, 160, 110),
                    fill_rule="evenodd" if i % 2 else "nonzero",
                )
        case "layers":
            per = 8
            for _ in range(max(1, n // per)):
                with c.group(opacity=0.7):
                    c.rects(
                        x=_col(rng, per, 0, SIZE),
                        y=_col(rng, per, 0, SIZE),
                        w=_col(rng, per, 40, 160),
                        h=_col(rng, per, 40, 160),
                        fill=pw.Color(40, 160, 90, 255),
                    )
                    c.circles(
                        cx=_col(rng, per, 0, SIZE),
                        cy=_col(rng, per, 0, SIZE),
                        r=_col(rng, per, 10, 50),
                        fill=pw.Color(160, 40, 90, 255),
                    )
        case _:
            raise ValueError(f"unknown scene {scene!r}")
    return c.document


def document(scene: str, n: int) -> pw.Document:
    if scene in STANDARD:
        return bench_run.build(scene, bench_run.scene_data(scene, n))
    return build_large(scene, n)


def best(fn: Callable[[], object], repeat: int) -> float:
    out = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out = min(out, time.perf_counter() - t0)
        if out > 2.0:
            break
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=lambda s: s.split(","), default=list(SCENES))
    parser.add_argument("--sizes", type=lambda s: [int(float(v)) for v in s.split(",")])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--budget", type=float, default=30.0, help="per measurement (s)")
    parser.add_argument("--name", default="gl")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.scenes) - set(SCENES))
    if unknown:
        parser.error(f"unknown scene: {', '.join(unknown)} (known: {', '.join(SCENES)})")
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("--name may contain letters, digits, '-' and '_' only")

    t0 = time.perf_counter()
    gl = pw.backends.get("gl")
    if not gl.available():
        sys.exit("the gl backend is not available here (see native/prawn-gl/README.md)")
    import prawn_gl

    cpu = ("rust", "rust-avx2", "rust-avx512", "rust-amx")
    names = ["gl", "reference"] + [b for b in cpu if b in pw.backends.available()]
    gl.render(lower(document("circles", 10), supported_ops=gl.supported_ops), pw.Image(8, 8))
    startup = time.perf_counter() - t0
    backends = {name: pw.backends.get(name) for name in names}
    info = prawn_gl.probe()
    print(f"prawn {pw.__version__}, Python {sys.version.split()[0]}, {os.cpu_count()} CPUs")
    print(f"gl: {info}")
    print(f"first render (EGL context + shader compilation): {startup * 1e3:.0f} ms\n")
    print(f"{'scene':<12} {'n':>8} " + " ".join(f"{n + ' ms':>13}" for n in names) + "  same")
    results: list[dict[str, object]] = []
    per_item: dict[tuple[str, str], float] = {}
    for scene in args.scenes:
        for n in args.sizes or SCENE_SIZES.get(scene, DEFAULT_SIZES):
            doc = document(scene, n)
            row: dict[str, object] = {"scene": scene, "n": n}
            images: dict[str, pw.Image] = {}
            cells = []
            for name, be in backends.items():
                est = per_item.get((scene, name), 0.0) * n
                if est > args.budget:
                    row[name] = None
                    cells.append(f"{'~' + format(est * 1e3, '.0f'):>13}")
                    continue
                dl = lower(doc, supported_ops=be.supported_ops)

                def go(
                    be: pw.backends.Backend = be,
                    dl: object = dl,
                    images: dict[str, pw.Image] = images,
                ) -> None:
                    images[be.name] = img = pw.Image(SIZE, SIZE)
                    be.render(dl, img)  # ty: ignore[invalid-argument-type]

                go()  # warm-up (buffers grow to size, pages fault in)
                seconds = best(go, 1 if name == "reference" else args.repeat)
                per_item[(scene, name)] = seconds / n
                row[name] = seconds
                cells.append(f"{seconds * 1e3:>13.1f}")
            same = images["gl"].data == images["reference"].data if "reference" in images else None
            row["gl_equals_reference"] = same
            results.append(row)
            mark = {True: "yes", False: "NO", None: "-"}[same]
            print(f"{scene:<12} {n:>8} " + " ".join(cells) + f"  {mark}")
    report = {
        "name": args.name,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "prawn": pw.__version__,
        "python": sys.version.split()[0],
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "gl": info,
        "startup_s": startup,
        "canvas": [SIZE, SIZE],
        "results": results,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.name}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"\n(~: skipped, estimated over --budget)\nwrote {out}")


if __name__ == "__main__":
    main()
