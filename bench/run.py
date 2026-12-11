"""prawn benchmark runner: every pipeline stage, every backend, 1e3..1e6 items.

Stages, each timed on its own:

- ``build``:  Canvas batch calls from ``array.array`` columns, then ``.document``
- ``svg_write``: ``prawn.svg.to_svg(document)``
- ``svg_parse``: ``prawn.svg.parse(svg_text)``
- ``lower``:  document -> display list, for each backend's supported ops
- ``raster``: display list -> pixels, for each available backend

Every installed backend is measured (the native ``rust`` backend of the
``prawn-rs`` distribution included, when it is installed; see
``native/prawn-rs/README.md``), and the run ends with a table of raster
speedups over the ``reference`` backend per scene and size (also in the
results file, under ``speedups``). Where the reference was skipped as over
budget, the speedup uses its estimate and is marked ``estimated``.

Scenes are single batches on a 1024 x 1024 canvas: ``circles``, ``rects``,
``lines`` (stroked) and ``texts`` (short numeric labels). Sizes run from
small to large; a measurement whose time, extrapolated linearly from the
previous size, would exceed ``--budget`` seconds (default 60) is skipped
and reported as skipped, with the estimate.

Results go to ``bench/results/<name>.json`` (default name ``latest``;
``bench/results/*.json`` other than the committed ``baseline.json`` is
git-ignored). Stdlib only. Run with:

    uv run python bench/run.py                    # everything
    uv run python bench/run.py --quick            # 1e3 and 1e4 only
    uv run python bench/run.py --name baseline    # rewrite the baseline
    uv run python bench/run.py --scenes circles --stages raster --sizes 1000,100000
"""

import argparse
import array
import datetime
import json
import os
import platform
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

import prawn as pw
from prawn.lower import lower

SIZE = 1024
STAGES = ("build", "svg_write", "svg_parse", "lower", "raster")
SCENES = ("circles", "rects", "lines", "texts")
SIZES = (1_000, 10_000, 100_000, 1_000_000)
RESULTS = Path(__file__).with_name("results")


# --- scenes -----------------------------------------------------------------


def _column(rng: random.Random, n: int, lo: float, hi: float) -> array.array[float]:
    span = hi - lo
    return array.array("d", [lo + span * rng.random() for _ in range(n)])


def scene_data(scene: str, n: int) -> dict[str, object]:
    """Columns for ``n`` items of ``scene``, deterministic for a given size."""
    rng = random.Random(f"{scene}-{n}")  # noqa: S311 - benchmark data, not crypto
    match scene:
        case "circles":
            return {
                "cx": _column(rng, n, 0, SIZE),
                "cy": _column(rng, n, 0, SIZE),
                "r": _column(rng, n, 1, 4),
            }
        case "rects":
            return {
                "x": _column(rng, n, 0, SIZE),
                "y": _column(rng, n, 0, SIZE),
                "w": _column(rng, n, 1, 8),
                "h": _column(rng, n, 1, 8),
            }
        case "lines":
            x1 = _column(rng, n, 0, SIZE)
            y1 = _column(rng, n, 0, SIZE)
            dx = _column(rng, n, -10, 10)
            dy = _column(rng, n, -10, 10)
            return {
                "x1": x1,
                "y1": y1,
                "x2": array.array("d", [a + b for a, b in zip(x1, dx, strict=True)]),
                "y2": array.array("d", [a + b for a, b in zip(y1, dy, strict=True)]),
            }
        case "texts":
            return {
                "x": _column(rng, n, 0, SIZE),
                "y": _column(rng, n, 0, SIZE),
                "texts": [f"{rng.uniform(0, 1000):.1f}" for _ in range(n)],
            }
    raise ValueError(f"unknown scene {scene!r}")


def build(scene: str, data: dict[str, object]) -> pw.Document:
    """Draw ``data`` as one batch and return the validated document."""
    c = pw.Canvas(SIZE, SIZE, background="white")
    match scene:
        case "circles":
            c.circles(**data, fill=pw.Color(70, 130, 180, 200))  # type: ignore
        case "rects":
            c.rects(**data, fill=pw.Color(200, 80, 40, 180))  # type: ignore
        case "lines":
            c.lines(**data, stroke=pw.Stroke(pw.Color(0, 0, 0, 160), width=1.0))  # type: ignore
        case "texts":
            c.texts(**data, size=9, fill="black")  # type: ignore
    return c.document


# --- measuring ----------------------------------------------------------------


def best_of(fn: Callable[[], object], *, max_repeat: int = 3) -> tuple[float, int]:
    """Best wall time of up to ``max_repeat`` runs (one run if it takes over 0.5 s)."""
    best = float("inf")
    runs = 0
    while runs < max_repeat:
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
        runs += 1
        if best > 0.5:
            break
    return best, runs


class Runner:
    def __init__(self, budget: float, max_repeat: int) -> None:
        self.budget = budget
        self.max_repeat = max_repeat
        self.results: list[dict[str, object]] = []
        # (stage, scene, backend) -> seconds per item at the last size measured
        self._per_item: dict[tuple[str, str, str], float] = {}

    def over_budget(self, stage: str, scene: str, n: int, backend: str = "-") -> float | None:
        """The estimated time if it is over budget, else ``None``."""
        per_item = self._per_item.get((stage, scene, backend))
        if per_item is not None and per_item * n > self.budget:
            return per_item * n
        return None

    def measure(
        self, stage: str, scene: str, n: int, fn: Callable[[], object], backend: str = "-"
    ) -> None:
        record: dict[str, object] = {"stage": stage, "scene": scene, "n": n, "backend": backend}
        estimate = self.over_budget(stage, scene, n, backend)
        if estimate is not None:
            record |= {"skipped": "over budget", "estimate_s": round(estimate, 1)}
            print(
                f"{stage:<10} {scene:<8} {backend:<10} {n:>9}   skipped: estimated "
                f"{estimate:.0f} s > budget {self.budget:.0f} s"
            )
        else:
            seconds, runs = best_of(fn, max_repeat=self.max_repeat)
            self._per_item[(stage, scene, backend)] = seconds / n
            record |= {"seconds": seconds, "ns_per_item": seconds / n * 1e9, "runs": runs}
            print(
                f"{stage:<10} {scene:<8} {backend:<10} {n:>9} {seconds * 1e3:>11.1f} "
                f"{seconds / n * 1e9:>11.0f}"
            )
        self.results.append(record)


def bench_scene(
    runner: Runner,
    stages: list[str],
    backends: dict[str, pw.backends.Backend],
    scene: str,
    n: int,
) -> None:
    data = scene_data(scene, n)
    doc = build(scene, data)
    if "build" in stages:
        runner.measure("build", scene, n, lambda: build(scene, data))
    svg = pw.svg.to_svg(doc) if {"svg_write", "svg_parse"} & set(stages) else ""
    if "svg_write" in stages:
        runner.measure("svg_write", scene, n, lambda: pw.svg.to_svg(doc))
    if "svg_parse" in stages:
        runner.measure("svg_parse", scene, n, lambda: pw.svg.parse(svg))
    for name, be in backends.items():
        ops = be.supported_ops
        if "lower" in stages:
            runner.measure("lower", scene, n, lambda ops=ops: lower(doc, supported_ops=ops), name)
        if "raster" not in stages:
            continue
        if runner.over_budget("raster", scene, n, name) is not None:
            runner.measure("raster", scene, n, lambda: None, name)  # records the skip
            continue
        dl = lower(doc, supported_ops=ops)
        runner.measure(
            "raster", scene, n, lambda be=be, dl=dl: be.render(dl, pw.Image(SIZE, SIZE)), name
        )


def _seconds(record: dict[str, object], key: str) -> float | None:
    value = record.get(key)
    return float(value) if isinstance(value, int | float) else None


def speedups(results: list[dict[str, object]]) -> list[dict[str, object]]:
    """Raster speedup of every backend over ``reference``, per scene and size."""
    ref: dict[tuple[object, object], tuple[float, bool]] = {}
    for r in results:
        if r["stage"] == "raster" and r["backend"] == "reference":
            measured = _seconds(r, "seconds")
            estimate = _seconds(r, "estimate_s")
            if measured is not None:
                ref[(r["scene"], r["n"])] = (measured, False)
            elif estimate is not None:
                ref[(r["scene"], r["n"])] = (estimate, True)
    out: list[dict[str, object]] = []
    for r in results:
        if r["stage"] != "raster" or r["backend"] == "reference":
            continue
        base = ref.get((r["scene"], r["n"]))
        seconds = _seconds(r, "seconds")
        if base is None or seconds is None or seconds <= 0.0:
            continue
        out.append(
            {
                "scene": r["scene"],
                "n": r["n"],
                "backend": r["backend"],
                "speedup": round(base[0] / seconds, 1),
                "estimated": base[1],
            }
        )
    return out


def print_speedups(table: object) -> None:
    if not isinstance(table, list) or not table:
        return
    print("\nraster speedup over reference (~: reference time estimated)")
    print(f"{'scene':<8} {'backend':<12} {'n':>9} {'speedup':>9}")
    for row in table:
        mark = "~" if row["estimated"] else " "
        print(f"{row['scene']:<8} {row['backend']:<12} {row['n']:>9} {mark}{row['speedup']:>7}x")


def run(args: argparse.Namespace) -> dict[str, object]:
    backend_names = args.backends or pw.backends.available()
    backends = {name: pw.backends.get(name) for name in backend_names}
    runner = Runner(args.budget, 1 if args.quick else 3)
    print(f"{'stage':<10} {'scene':<8} {'backend':<10} {'n':>9} {'best (ms)':>11} {'ns/item':>11}")
    for scene in args.scenes:
        for n in args.sizes:
            bench_scene(runner, args.stages, backends, scene, n)
    return {
        "name": args.name,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "prawn": pw.__version__,
        "python": sys.version.split()[0],
        "free_threaded": not sys._is_gil_enabled(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "canvas": [SIZE, SIZE],
        "budget_s": args.budget,
        "backends": list(backends),
        "results": runner.results,
        "speedups": speedups(runner.results),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="latest", help="results file name (default: latest)")
    parser.add_argument(
        "--sizes", type=lambda s: [int(float(v)) for v in s.split(",")], default=list(SIZES)
    )
    parser.add_argument("--scenes", type=lambda s: s.split(","), default=list(SCENES))
    parser.add_argument("--stages", type=lambda s: s.split(","), default=list(STAGES))
    parser.add_argument(
        "--backends", type=lambda s: s.split(","), default=None, help="default: all available"
    )
    parser.add_argument(
        "--budget", type=float, default=60.0, help="skip measurements estimated over this (s)"
    )
    parser.add_argument("--quick", action="store_true", help="sizes 1e3 and 1e4, one run each")
    args = parser.parse_args(argv)
    if args.quick and args.sizes == list(SIZES):
        args.sizes = [1_000, 10_000]
    for value, known, what in (
        (args.scenes, SCENES, "scene"),
        (args.stages, STAGES, "stage"),
    ):
        unknown = sorted(set(value) - set(known))
        if unknown:
            parser.error(f"unknown {what}: {', '.join(unknown)} (known: {', '.join(known)})")
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("--name may contain letters, digits, '-' and '_' only")
    args.sizes = sorted(args.sizes)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    build_kind = "free-threaded" if not sys._is_gil_enabled() else "GIL"
    print(f"prawn {pw.__version__}, Python {sys.version.split()[0]} ({build_kind})")
    report = run(args)
    print_speedups(report["speedups"])
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.name}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
