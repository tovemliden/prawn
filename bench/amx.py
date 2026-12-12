"""rust-avx512 vs rust-amx: the raster stage, measured head to head (M9).

``rust-amx`` is ``rust-avx512`` with the polygon row prefix sum done on
Intel AMX tiles (DESIGN.md 7.2). To separate what the tiles contribute
from what the fixed-point formulation contributes, ``rust-amx`` runs in
three configurations (``prawn_rs._native.set_amx_min_cols``; the output
is the same in all three):

- ``amx``: as shipped (rows of 128 columns or more on the tiles, shorter
  rows with the AVX-512 fixed-point scan);
- ``amx-all``: every polygon row on the tiles;
- ``amx-none``: no tiles at all (the AVX-512 fixed-point scan only).

Runs alternate between the configurations, so drift in the machine's load
hits all alike; the best of ``--repeat`` runs is reported, with the median
in the results file. Speedups are ``rust-avx512`` time / configuration
time (above 1: faster than ``rust-avx512``). The script also reports how
many bytes differ from ``rust-avx512`` (the fixed-point sums can move a
blend across a rounding tie: at most 1/255).

Scenes: those of ``bench/simd.py`` (the four standard ones of
``bench/run.py`` and four with large primitives), plus ``wide_polygons``:
self-crossing stars spanning most of the canvas (rows of 300-1000
columns, the tiles' best case).

Stdlib only. Run (with prawn-rs installed on an AMX machine, see
native/prawn-rs/README.md):

    uv run python bench/amx.py                  # everything, default threads
    uv run python bench/amx.py --threads 1      # single-threaded
    uv run python bench/amx.py --scenes polygons,wide_polygons
"""

import argparse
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
import simd as bench_simd  # bench/simd.py: the large scenes

SIZE = bench_run.SIZE
SCENES = (*bench_simd.STANDARD, *bench_simd.LARGE, "wide_polygons")
SIZES = {**bench_simd.SIZES, "wide_polygons": (10, 100)}
CONFIGS = ("avx512", "amx", "amx-all", "amx-none")
MIN_COLS = {"amx-all": 0, "amx-none": 2**62}


def document(scene: str, n: int) -> pw.Document:
    if scene != "wide_polygons":
        return bench_simd.document(scene, n)
    rng = random.Random(f"{scene}-{n}")  # noqa: S311 - benchmark data, not crypto
    c = pw.Canvas(SIZE, SIZE, background="white")
    for i in range(n):
        cx, cy, r = rng.uniform(300, 700), rng.uniform(300, 700), rng.uniform(250, 500)
        k = rng.choice((5, 7, 9, 11))
        step = 2 * math.pi * (k // 2) / k
        pts = [(cx + r * math.cos(j * step), cy + r * math.sin(j * step)) for j in range(k)]
        c.polygon(
            pts,
            fill=pw.Color(rng.randrange(256), 60, 160, 110),
            fill_rule="evenodd" if i % 2 else "nonzero",
        )
    return c.document


def measure(scene: str, n: int, threads: int | None, repeat: int) -> dict[str, object] | None:
    from prawn_rs import RustAmxBackend, RustAvx512Backend, _native

    avx, amx = RustAvx512Backend(threads=threads), RustAmxBackend(threads=threads)
    for be in (avx, amx):
        if not be.available():
            print(f"{be.name} is not available: {be.unavailable_reason()}", file=sys.stderr)
            return None
    default_min = _native.set_amx_min_cols(0)
    _native.set_amx_min_cols(default_min)
    dl = lower(document(scene, n), supported_ops=avx.supported_ops)
    times: dict[str, list[float]] = {c: [] for c in CONFIGS}
    images: dict[str, pw.Image] = {}
    try:
        for _ in range(repeat):
            for cfg in CONFIGS:
                _native.set_amx_min_cols(MIN_COLS.get(cfg, default_min))
                img = pw.Image(SIZE, SIZE)
                be = avx if cfg == "avx512" else amx
                t0 = time.perf_counter()
                be.render(dl, img)
                times[cfg].append(time.perf_counter() - t0)
                images[cfg] = img
    finally:
        _native.set_amx_min_cols(default_min)
    ref = bytes(images["avx512"].data)
    out = bytes(images["amx"].data)
    for cfg in ("amx-all", "amx-none"):
        if bytes(images[cfg].data) != out:
            raise AssertionError(f"{scene} n={n}: {cfg} differs from amx")
    diffs = [abs(a - b) for a, b in zip(ref, out, strict=True) if a != b]
    if diffs and max(diffs) > 1:
        raise AssertionError(f"{scene} n={n}: rust-amx off by {max(diffs)}/255")
    best = {c: min(t) for c, t in times.items()}
    return {
        "scene": scene,
        "n": n,
        "threads": threads or "default",
        "best_ms": {k: round(v * 1e3, 3) for k, v in best.items()},
        "median_ms": {k: round(statistics.median(v) * 1e3, 3) for k, v in times.items()},
        "speedup_vs_avx512": {
            c: round(best["avx512"] / best[c], 2) for c in CONFIGS if c != "avx512"
        },
        "bytes_differing_from_avx512": len(diffs),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=lambda s: s.split(","), default=list(SCENES))
    parser.add_argument("--sizes", type=lambda s: [int(v) for v in s.split(",")], default=None)
    parser.add_argument("--threads", type=int, default=None, help="default: one per core")
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--name", default="amx", help="results file name (default: amx)")
    args = parser.parse_args(argv)
    rows = []
    head = "".join(f"{c + ' ms':>12}" for c in CONFIGS)
    print(f"{'scene':<14} {'n':>7}{head}   speedup amx / all / none   diff bytes")
    for scene in args.scenes:
        for n in args.sizes or SIZES.get(scene, bench_simd.DEFAULT_SIZES):
            row = measure(scene, n, args.threads, args.repeat)
            if row is None:
                return
            rows.append(row)
            ms: dict[str, float] = row["best_ms"]  # ty: ignore[invalid-assignment]
            sp: dict[str, float] = row["speedup_vs_avx512"]  # ty: ignore[invalid-assignment]
            cells = "".join(f"{ms[c]:>12.2f}" for c in CONFIGS)
            ratios = " / ".join(f"{sp[c]:.2f}x" for c in CONFIGS[1:])
            diff = row["bytes_differing_from_avx512"]
            print(f"{scene:<14} {n:>7}{cells}   {ratios:<24} {diff:>6}")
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
