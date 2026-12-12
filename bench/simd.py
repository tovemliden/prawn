"""rust vs its SIMD variants: the raster stage, measured head to head (M7).

The SIMD variants are ``rust-avx512`` and ``rust-avx2`` on x86-64 and
``rust-neon`` on aarch64 (every one this CPU has, or ``--simd NAME``). The
backends render the same display lists (they give the same bytes;
this checks it too). Runs alternate between the backends, so drift in the
machine's load hits all alike; the best of ``--repeat`` runs is reported,
with the median in the results file. A SIMD backend this CPU lacks is left
out (``rust`` is required); speedups are relative to ``rust``.

Scenes: the four of ``bench/run.py`` (``circles``, ``rects``, ``lines``,
``texts``: small primitives on a 1024 x 1024 canvas), and four with large
primitives, where vector lanes fill up:

- ``big_circles``: discs and stroked rings, radius 8-60, translucent;
- ``big_rects``: rects 20-200 px, translucent, half of them stroked;
- ``polygons``: large self-crossing star polygons (nonzero and evenodd);
- ``layers``: groups at opacity 0.7 holding large rects and circles (layer
  compositing).

Stdlib only. Run (with prawn-rs installed, see native/prawn-rs/README.md):

    uv run python bench/simd.py                  # everything, default threads
    uv run python bench/simd.py --threads 1      # single-threaded
    uv run python bench/simd.py --scenes circles,big_circles --sizes 1000,100000
    uv run python bench/simd.py --simd rust-neon # rust and one given variant
"""

import argparse
import array
import datetime
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import prawn as pw
from prawn.lower import lower

sys.path.insert(0, str(Path(__file__).parent))
import run as bench_run  # bench/run.py: the standard scenes

SIZE = bench_run.SIZE
STANDARD = ("circles", "rects", "lines", "texts")
LARGE = ("big_circles", "big_rects", "polygons", "layers")
SIZES = {"texts": (1_000, 10_000), "polygons": (100, 1_000), "layers": (100, 1_000)}
DEFAULT_SIZES = (1_000, 10_000, 100_000)
BACKENDS = ("rust", "rust-avx2", "rust-avx512", "rust-neon")


def _col(rng: random.Random, n: int, lo: float, hi: float) -> array.array[float]:
    return array.array("d", [rng.uniform(lo, hi) for _ in range(n)])


def build_large(scene: str, n: int) -> pw.Document:
    rng = random.Random(f"{scene}-{n}")  # noqa: S311 - benchmark data, not crypto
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
        case "big_rects":
            m = n // 2
            cols = [_col(rng, 2 * m, lo, hi) for lo, hi in ((-20, SIZE), (-20, SIZE), (20, 200))]
            fill = pw.Color(200, 80, 40, 100)
            x, y, w = cols
            h = _col(rng, 2 * m, 20, 200)
            c.rects(x=x[:m], y=y[:m], w=w[:m], h=h[:m], fill=fill)
            c.rects(
                x=x[m:],
                y=y[m:],
                w=w[m:],
                h=h[m:],
                fill=fill,
                stroke=pw.Color(0, 0, 0, 200),
                stroke_width=2.5,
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


def available() -> list[str]:
    """The backends of ``BACKENDS`` this machine has (``rust`` first)."""
    names = []
    for name in BACKENDS:
        try:
            ok = pw.backends.get(name).available()
        except pw.BackendUnavailableError:
            ok = False
        if ok:
            names.append(name)
        else:
            print(f"{name} is not available on this machine", file=sys.stderr)
    return names


def measure(
    scene: str, n: int, threads: int | None, repeat: int, names: list[str]
) -> dict[str, object]:
    backends = {}
    for name in names:
        be = pw.backends.get(name)
        backends[name] = type(be)(threads=threads)  # ty: ignore[unknown-argument]
    dl = lower(document(scene, n), supported_ops=backends["rust"].supported_ops)
    times: dict[str, list[float]] = {name: [] for name in names}
    images: dict[str, pw.Image] = {}
    for _ in range(repeat):
        for name, be in backends.items():
            img = pw.Image(SIZE, SIZE)
            t0 = time.perf_counter()
            be.render(dl, img)
            times[name].append(time.perf_counter() - t0)
            images[name] = img
    for name in names:
        if images[name] != images["rust"]:
            raise AssertionError(f"{scene} n={n}: rust and {name} differ")
    best = {name: min(t) for name, t in times.items()}
    return {
        **{name: round(v * 1e3, 3) for name, v in best.items()},  # best, ms
        "scene": scene,
        "n": n,
        "threads": threads or "default",
        "best_ms": {k: round(v * 1e3, 3) for k, v in best.items()},
        "median_ms": {k: round(statistics.median(v) * 1e3, 3) for k, v in times.items()},
        "speedup": {k: round(best["rust"] / v, 2) for k, v in best.items() if k != "rust"},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=lambda s: s.split(","), default=[*STANDARD, *LARGE])
    parser.add_argument("--sizes", type=lambda s: [int(v) for v in s.split(",")], default=None)
    parser.add_argument("--threads", type=int, default=None, help="default: one per core")
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--name", default="simd", help="results file name (default: simd)")
    parser.add_argument("--simd", choices=BACKENDS[1:], default=None, help="default: all available")
    args = parser.parse_args(argv)
    names = available()
    if args.simd:
        names = [n for n in names if n in ("rust", args.simd)]
    if "rust" not in names:
        return
    rows = []
    simd = [name.removeprefix("rust-") for name in names[1:]]
    head = "".join(f" {s + ' ms':>10} {'speedup':>8}" for s in simd)
    print(f"{'scene':<12} {'n':>8} {'rust ms':>10}{head}")
    for scene in args.scenes:
        for n in args.sizes or SIZES.get(scene, DEFAULT_SIZES):
            row = measure(scene, n, args.threads, args.repeat, names)
            rows.append(row)
            best: dict[str, float] = row["best_ms"]  # ty: ignore[invalid-assignment]
            speedup: dict[str, float] = row["speedup"]  # ty: ignore[invalid-assignment]
            cols = "".join(f" {best[k]:>10.2f} {speedup[k]:>7.2f}x" for k in names[1:])
            print(f"{scene:<12} {n:>8} {best['rust']:>10.2f}{cols}")
    out = {
        "name": args.name,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "canvas": SIZE,
        "results": rows,
    }
    path = bench_run.RESULTS / f"{args.name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
