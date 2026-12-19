"""prawn against other Python 2D drawing libraries: speed and accuracy.

Every library draws the same scenes (``scenes.py``: circles, translucent
circles, rects, lines, text labels, and real-world scenes: a scatter plot,
a line chart with long polylines, a map of filled polygons) at several
sizes and canvas sizes. Each measurement is a whole frame as a user would
write it: canvas creation, every primitive from columnar data, and the
finished pixel buffer (``libs.py`` says what each library is asked to do,
and where it cannot do it faithfully).

Timing: per scene, a warm-up run per library, then ``--repeat`` rounds in
which every library runs once, in rotating order, so drift in the
machine's load hits all of them alike; the best and the median are
reported. A library whose time, extrapolated from the smaller sizes of
the same scene (with the growth exponent of the last two, at least linear),
would exceed ``--budget`` seconds is skipped.

Accuracy: each library's last frame is compared with prawn's (exact area
coverage, the same on every prawn backend): the mean absolute error per
channel (0-255) and the share of pixels off by more than 8/255 in some
channel. Text depends on font rasterization (hinting, gamma, fonts), so
its errors measure difference rather than error.

Install the other libraries (optional, never a dependency of prawn):

    uv sync --group compare --inexact
    uv pip install -e native/prawn-rs     # prawn's native backends

Run:

    uv run python bench/compare/run.py                         # everything, 1024 x 1024
    uv run python bench/compare/run.py --kinds circles,scatter --sizes 100,10000
    uv run python bench/compare/run.py --canvas 256,1024,4096 --kinds circles
    uv run python bench/compare/run.py --libs prawn,skia,opencv --repeat 9
    uv run python bench/compare/run.py --images out/          # save every frame as PNG

Results: ``bench/results/compare-<name>.json`` and a Markdown summary next
to it (both git-ignored).
"""

import argparse
import datetime
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import libs as libs_mod
import scenes as scenes_mod

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def _names(s: str) -> list[str]:
    return [v.strip().lower() for v in s.split(",") if v.strip()]


def _select(adapters: list, wanted: list[str] | None) -> list:
    out = []
    for a in adapters:
        if wanted and not any(w in a.name.lower() for w in wanted):
            continue
        if a.available():
            out.append(a)
    return out


def estimate(history: list[tuple[int, float]], n: int) -> float | None:
    """Seconds for ``n`` items, from earlier (items, seconds) of the same scene.

    Uses the growth exponent between the last two sizes (at least 1: some
    costs grow faster than linearly, e.g. dense overlapping strokes).
    """
    if not history:
        return None
    n1, t1 = history[-1]
    k = 1.0
    if len(history) >= 2:
        n0, t0 = history[-2]
        if n1 > n0 > 0 and t1 > 0 and t0 > 0:
            k = max(1.0, math.log(t1 / t0) / math.log(n1 / n0))
    return t1 * (n / n1) ** k


def _time(fn) -> tuple[float, Any]:
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def quality(ref, img) -> dict[str, float]:
    """Mean absolute error (0-255) and share of pixels off by more than 8/255."""
    import numpy as np

    if ref.shape != img.shape:
        return {"mean_abs_error": float("nan"), "share_over_8": float("nan")}
    diff = np.abs(ref.astype(np.int16) - img.astype(np.int16))
    return {
        "mean_abs_error": round(float(diff.mean()), 4),
        "share_over_8": round(float((diff.max(axis=2) > 8).mean()), 5),
    }


def _have_numpy() -> bool:
    import importlib.util

    return importlib.util.find_spec("numpy") is not None


def run_scene(scene: dict, active: list, args, last: dict, images: Path | None) -> list[dict]:
    kind, n, size = scene["kind"], scene["n"], scene["size"]
    rows: list[dict] = []
    runners = []
    for a in active:
        row: dict[str, Any] = {"lib": a.name, "kind": kind, "n": n, "canvas": size}
        if not a.can_draw(scene):
            row["skipped"] = "cannot draw this scene"
            rows.append(row)
            continue
        est = estimate(last.get((a.name, kind, size), []), n)
        if est is not None and est > args.budget:
            row["skipped"] = f"over budget (~{est:.0f} s estimated)"
            rows.append(row)
            continue
        try:
            first, _ = _time(lambda a=a: a.draw(scene))  # warm-up
        except Exception as e:
            row["skipped"] = f"error: {type(e).__name__}: {e}"
            rows.append(row)
            continue
        row["samples"] = []
        rows.append(row)
        runners.append((a, row, first))
    repeat = args.repeat
    for r in range(repeat):
        order = runners[r % max(len(runners), 1) :] + runners[: r % max(len(runners), 1)]
        for a, row, first in order:
            if first * (r + 1) > args.budget and r > 0:
                continue  # slow library: fewer repeats
            t, out = _time(lambda a=a: a.draw(scene))
            row["samples"].append(t)
            row["_last"] = out
    ref = None
    for a, row, _ in runners:
        samples = row["samples"] or [0.0]
        row["best_ms"] = round(min(samples) * 1e3, 3)
        row["median_ms"] = round(statistics.median(samples) * 1e3, 3)
        row["runs"] = len(row["samples"])
        last.setdefault((a.name, kind, size), []).append((n, min(samples)))
    if args.quality and _have_numpy() and runners:
        for a, row, _ in runners:
            if "_last" not in row:
                continue
            img = a.rgb(row["_last"])
            if ref is None and a.name.startswith("prawn"):
                ref = img
            if ref is not None:
                row.update(quality(ref, img))
            if images is not None:
                from PIL import Image

                tag = "".join(ch if ch.isalnum() else "_" for ch in a.name).strip("_")
                Image.fromarray(img).save(images / f"{kind}_{n}_{size}__{tag}.png")
    for row in rows:
        row.pop("_last", None)
        row.pop("samples", None)
    return rows


def _fmt_table(rows: list[dict]) -> list[str]:
    timed = [r for r in rows if "best_ms" in r]
    base = next((r["best_ms"] for r in timed if r["lib"] == "prawn auto"), None)
    timed.sort(key=lambda r: r["best_ms"])
    out = ["| library | best ms | median ms | vs prawn auto | mean err | px > 8/255 |"]
    out.append("|---|---:|---:|---:|---:|---:|")
    for r in timed:
        rel = f"{r['best_ms'] / base:.2f}x" if base else "-"
        err = r.get("mean_abs_error")
        share = r.get("share_over_8")
        err_s = "-" if err is None else f"{err:.2f}"
        share_s = "-" if share is None else f"{share * 100:.1f}%"
        ms = f"{r['best_ms']:.2f} | {r['median_ms']:.2f}"
        out.append(f"| {r['lib']} | {ms} | {rel} | {err_s} | {share_s} |")
    out.extend(f"| {r['lib']} | skipped: {r['skipped']} | | | | |" for r in rows if "skipped" in r)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kinds", type=_names, default=list(scenes_mod.KINDS))
    p.add_argument("--sizes", type=_ints, default=None, help="item counts (default: per kind)")
    p.add_argument("--canvas", type=_ints, default=[1024], help="canvas sizes (default 1024)")
    p.add_argument("--libs", type=_names, default=None, help="name filters, e.g. prawn,skia")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--budget", type=float, default=20.0, help="seconds per measurement")
    p.add_argument("--no-quality", dest="quality", action="store_false")
    p.add_argument("--images", type=Path, default=None, help="save every last frame as PNG here")
    p.add_argument("--name", default="latest")
    args = p.parse_args(argv)
    for k in args.kinds:
        if k not in scenes_mod.KINDS:
            p.error(f"unknown kind {k!r}; one of {', '.join(scenes_mod.KINDS)}")
    active = _select(libs_mod.adapters(), args.libs)
    if args.images is not None:
        args.images.mkdir(parents=True, exist_ok=True)
    import prawn as pw

    report: dict[str, Any] = {
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(),
            "python": sys.version.split()[0],
        },
        "prawn": pw.__version__,
        "libraries": {a.name: a.notes for a in active},
        "results": [],
    }
    md = [f"# prawn vs other libraries ({report['date']})", ""]
    md += [f"{report['machine']['processor']}, {report['machine']['cpus']} CPUs, Python "]
    md[-1] += f"{report['machine']['python']}, prawn {pw.__version__}."
    md += ["", "Notes:", ""] + [f"- **{k}**: {v}" for k, v in report["libraries"].items() if v]
    last: dict = {}
    for size in args.canvas:
        for kind in args.kinds:
            for n in args.sizes or scenes_mod.DEFAULT_SIZES[kind]:
                scene = scenes_mod.make(kind, n, size)
                rows = run_scene(scene, active, args, last, args.images)
                report["results"] += rows
                title = f"{kind}, n = {n:,}, {size} x {size}"
                table = _fmt_table(rows)
                print(f"\n## {title}\n", *table, sep="\n", flush=True)
                md += ["", f"## {title}", "", *table]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"compare-{args.name}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    (RESULTS / f"compare-{args.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
