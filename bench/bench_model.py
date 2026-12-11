"""Benchmark: building circle batches through Canvas.circles (milestone M1).

Measures the model's batch fast path: converting and validating array.array
columns (vectorized finiteness and range checks) and building the Document.
Stdlib only. Run with:

    uv run python bench/bench_model.py
"""

import array
import random
import sys
import time
from collections.abc import Callable

import prawn as pw


def columns(n: int) -> tuple[array.array[float], array.array[float], array.array[float]]:
    rng = random.Random(1234)  # noqa: S311 - benchmark data, not crypto
    cx = array.array("d", (rng.uniform(0, 1000) for _ in range(n)))
    cy = array.array("d", (rng.uniform(0, 1000) for _ in range(n)))
    r = array.array("d", (rng.uniform(0.5, 5) for _ in range(n)))
    return cx, cy, r


def build(cx: array.array[float], cy: array.array[float], r: object, fill: object) -> pw.Document:
    c = pw.Canvas(1000, 1000, background="white")
    c.circles(cx=cx, cy=cy, r=r, fill=fill)
    return c.document


def best_of(repeat: int, fn: Callable[..., object], *args: object) -> float:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    build_kind = "GIL" if sys._is_gil_enabled() else "free-threaded"
    print(f"Python {sys.version.split()[0]} ({build_kind})")
    print(f"{'n':>9}  {'case':<34} {'best (ms)':>10} {'ns/item':>9}")
    for n in (10**5, 10**6):
        cx, cy, r = columns(n)
        f32 = array.array("f", cx)
        colors = bytes(4 * n)
        cases = [
            ("float64 columns, scalar r, shared", (cx, cy, 3.0, "steelblue")),
            ("float64 columns, per-item r", (cx, cy, r, "steelblue")),
            ("float64 + per-item RGBA8 colors", (cx, cy, r, colors)),
            ("float32 cx (converted)", (f32, cy, r, "steelblue")),
        ]
        for label, args in cases:
            t = best_of(5, build, *args)
            print(f"{n:>9}  {label:<34} {t * 1e3:>10.2f} {t / n * 1e9:>9.1f}")


if __name__ == "__main__":
    main()
