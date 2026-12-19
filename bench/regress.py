"""Paired A/B performance-regression check: is commit B slower than commit A?

Absolute timings on shared CI runners swing by 20-40 % from run to run, so
a stored baseline cannot catch a 10 % slowdown. This script measures both
versions *on the same machine at the same time* instead:

- one long-lived worker process per version (this same file, run with
  ``--worker`` by each version's interpreter), driven over a line protocol
  of JSON messages on stdin/stdout;
- for every case, timed samples alternate between the versions in ABBA /
  BAAB blocks, so drift in the machine's speed hits both alike; the workers
  are restarted between passes (``--passes``), so a lucky or unlucky
  process (memory layout, the core it landed on) does not decide alone;
- per case: the median sample of A and of B, and the paired estimate of
  B/A (the median over blocks of B's block mean over A's), with a
  bootstrap over blocks giving a 95 % interval and the confidence that B
  is slower;
- a case is a **regression** only when the paired ratio is at least
  ``--threshold`` (default 1.10) *and* that confidence is at least
  ``--confidence`` (default 0.95), over all its blocks *and* over
  ``--confirm-blocks`` (default 24) more blocks run afterwards by a fresh
  pair of workers. Only cases that are flagged or lean that way (ratio past
  half the threshold, confidence >= 0.75) get the confirmation run; it
  guards against a systematic offset between two particular processes,
  which same-version A/A runs show at up to about 5 %, and more on a busy
  machine. A flag the confirmation does not reproduce is "not confirmed".
  The exit status is 1 if any case regressed, or if a case fails on B but
  works on A.

Cases (see ``CASES``) cover the pipeline through ``prawn.render``: with
``backend="auto"`` (prawn-rs when installed) at 1 thread and at the default
thread count (thread wake-up is a large, noisy share of small renders),
with ``backend="reference"`` on small scenes, and the Python stages
``build`` (Canvas batch calls -> Document) and ``lower`` on their own. The
scenes are defined here, from long-standing public API, so the head's copy
of this file measures both versions with exactly the same work.

Output: a Markdown table on stdout and appended to ``$GITHUB_STEP_SUMMARY``
(or ``--summary``), and a JSON file (default ``bench/results/regress.json``,
git-ignored). CI runs it on every push to ``main``
(``.github/workflows/bench.yml``). Stdlib only. Locally:

    # two interpreters that each have a prawn (and prawn-rs) installed
    uv run python bench/regress.py --base-python A/bin/python --head-python B/bin/python
    # or let it build both from git refs (git archive + uv venv, into --workdir)
    uv run python bench/regress.py --refs main~1 main
    uv run python bench/regress.py --refs HEAD~1 HEAD --only render/circles/10000/auto/t1
"""

import argparse
import array
import dataclasses
import datetime
import gc
import io
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SIZE = 1024  # canvas side for the auto backend and the Python stages
SMALL = 256  # canvas side for the reference backend


# --- cases ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class Case:
    """One timed workload. ``id`` is ``stage/scene/n[/backend[/tN]]``."""

    stage: str  # "build", "lower" or "render"
    scene: str
    n: int
    backend: str = "auto"  # render only
    threads: int | None = None  # render with auto only; None = the backend's default

    @property
    def id(self) -> str:
        if self.stage != "render":
            return f"{self.stage}/{self.scene}/{self.n}"
        tail = "" if self.backend != "auto" else "/t1" if self.threads == 1 else "/tdefault"
        return f"render/{self.scene}/{self.n}/{self.backend}{tail}"


SCENES = ("circles", "rects", "lines", "texts", "polygons")
STAGES = ("build", "lower", "render")


def parse_case(text: str) -> Case:
    """The case named by ``text`` (``Case.id``'s format); ValueError if malformed."""
    parts = text.split("/")
    try:
        stage, scene, n = parts[0], parts[1], int(parts[2])
    except IndexError, ValueError:
        raise ValueError(
            f"malformed case {text!r} (expected stage/scene/n[/backend[/tN]])"
        ) from None
    if stage not in STAGES or scene not in SCENES or n < 1:
        raise ValueError(f"unknown case {text!r}")
    rest = parts[3:]
    if stage != "render":
        if rest:
            raise ValueError(f"unknown case {text!r}")
        return Case(stage, scene, n)
    match rest:
        case ["reference"]:
            return Case(stage, scene, n, "reference")
        case ["auto", "t1"]:
            return Case(stage, scene, n, "auto", 1)
        case ["auto", "tdefault"] | ["auto"]:
            return Case(stage, scene, n, "auto", None)
    raise ValueError(f"unknown case {text!r}")


def _render_auto(scene: str, n: int) -> list[Case]:
    return [Case("render", scene, n, "auto", t) for t in (1, None)]


CASES: tuple[Case, ...] = (
    *_render_auto("circles", 100),
    *_render_auto("circles", 10_000),
    *_render_auto("rects", 10_000),
    *_render_auto("lines", 10_000),
    *_render_auto("texts", 1_000),
    *_render_auto("polygons", 200),
    Case("render", "circles", 100, "reference"),
    Case("render", "polygons", 20, "reference"),
    Case("build", "circles", 10_000),
    Case("build", "texts", 1_000),
    Case("lower", "circles", 10_000),
    Case("lower", "texts", 1_000),
    Case("lower", "polygons", 200),
)
"""The default cases, a few seconds each."""


# --- the worker (runs under either version's interpreter) ------------------------------


def _document(scene: str, n: int, side: int):
    """A deterministic document: ``n`` items of ``scene`` on a ``side``-px canvas."""
    import prawn as pw

    rng = random.Random(f"{scene}-{n}-{side}")  # noqa: S311 - benchmark data, not crypto

    def col(count: int, lo: float, hi: float) -> array.array[float]:
        return array.array("d", [rng.uniform(lo, hi) for _ in range(count)])

    c = pw.Canvas(side, side, background="white")
    match scene:
        case "circles":
            c.circles(
                cx=col(n, 0, side),
                cy=col(n, 0, side),
                r=col(n, 1, 4),
                fill=pw.Color(70, 130, 180, 200),
            )
        case "rects":
            c.rects(
                x=col(n, 0, side),
                y=col(n, 0, side),
                w=col(n, 1, 8),
                h=col(n, 1, 8),
                fill=pw.Color(200, 80, 40, 180),
            )
        case "lines":
            x1, y1, dx, dy = col(n, 0, side), col(n, 0, side), col(n, -10, 10), col(n, -10, 10)
            c.lines(
                x1=x1,
                y1=y1,
                x2=array.array("d", [a + b for a, b in zip(x1, dx, strict=True)]),
                y2=array.array("d", [a + b for a, b in zip(y1, dy, strict=True)]),
                stroke=pw.Stroke(pw.Color(0, 0, 0, 160), width=1.0),
            )
        case "texts":
            labels = [f"{rng.uniform(0, 1000):.1f}" for _ in range(n)]
            c.texts(x=col(n, 0, side), y=col(n, 0, side), texts=labels, size=9, fill="black")
        case "polygons":
            for i in range(n):
                cx, cy, r = rng.uniform(0, side), rng.uniform(0, side), rng.uniform(10, side / 4)
                k = rng.choice((5, 7, 9))
                step = 2 * math.pi * (k // 2) / k  # a self-crossing star
                pts = [(cx + r * math.cos(j * step), cy + r * math.sin(j * step)) for j in range(k)]
                c.polygon(
                    pts,
                    fill=pw.Color(rng.randrange(256), 60, 160, 110),
                    fill_rule="evenodd" if i % 2 else "nonzero",
                )
    return c.document


def _with_threads(backend: object, threads: int) -> object | None:
    """``backend`` rebuilt with ``threads`` worker threads, or None if it has no such option."""
    try:
        return type(backend)(threads=threads)
    except TypeError:
        return None


def prepare(case: Case) -> tuple[Callable[[], object], str]:
    """The timed function of ``case`` and the name of the backend it uses."""
    import prawn as pw

    side = SMALL if case.backend == "reference" else SIZE
    if case.stage == "build":
        # Build from fresh columns each time: the Canvas batch calls and validation.
        scene, n = case.scene, case.n
        return (lambda: _document(scene, n, side)), "-"
    doc = _document(case.scene, case.n, side)
    auto = pw.backends.get("auto")
    if case.stage == "lower":
        from prawn.lower import lower

        ops = auto.supported_ops
        return (lambda: lower(doc, supported_ops=ops)), auto.name
    if case.backend == "reference":
        return (lambda: pw.render(doc, backend="reference")), "reference"
    if case.threads is None:
        return (lambda: pw.render(doc, backend="auto")), auto.name
    be = _with_threads(auto, case.threads)
    if be is None:
        raise LookupError(f"backend {auto.name!r} has no threads option")
    return (lambda: pw.render(doc, backend=be)), auto.name  # ty: ignore[invalid-argument-type]


def _timed(fn: Callable[[], object], reps: int) -> float:
    """Mean seconds per call over ``reps`` calls, after a garbage collection."""
    gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def worker() -> int:
    """Answer JSON-line commands on stdin until ``quit`` or end of input.

    ``hello`` -> versions; ``setup case`` -> prepare and warm up ``case``,
    reply with one call's time; ``time case reps`` -> mean seconds per call
    over ``reps`` calls; ``quit``. Every reply has ``ok``; failures carry
    ``error`` and leave the worker running.
    """
    # The protocol owns the real stdout; anything else written there (prints,
    # native code) goes to stderr instead.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    prepared: dict[str, Callable[[], object]] = {}
    for line in sys.stdin:
        try:
            msg = json.loads(line)
            cmd = msg.get("cmd")
            match cmd:
                case "hello":
                    import prawn as pw

                    reply = {
                        "python": platform.python_version(),
                        "free_threaded": not sys._is_gil_enabled(),
                        "prawn": pw.__version__,
                        "prawn_path": str(Path(pw.__file__).parent),
                        "backends": pw.backends.available(),
                        "auto": pw.backends.get("auto").name,
                    }
                case "setup":
                    case = parse_case(msg["case"])
                    fn, backend = prepare(case)
                    fn()  # warm up: imports, caches, thread pools
                    prepared[case.id] = fn
                    reply = {"seconds": _timed(fn, 1), "backend": backend}
                case "time":
                    fn = prepared[parse_case(msg["case"]).id]
                    reply = {"seconds": _timed(fn, max(1, int(msg["reps"])))}
                case "quit":
                    out.write(json.dumps({"ok": True}) + "\n")
                    out.flush()
                    return 0
                case _:
                    raise ValueError(f"unknown command {cmd!r}")
            reply["ok"] = True
        except Exception as exc:  # report and carry on: one bad case must not end the run
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()
    return 0


class Worker:
    """A worker process for one version, driven from the main process."""

    def __init__(self, python: str) -> None:
        env = os.environ | {"PYTHONHASHSEED": "0"}
        self.proc = subprocess.Popen(  # noqa: S603 - our own script, a given interpreter
            [python, "-I", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )

    def ask(self, **msg: object) -> dict[str, Any]:
        stdin, stdout = self.proc.stdin, self.proc.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("worker pipes are closed")
        stdin.write(json.dumps(msg) + "\n")
        stdin.flush()
        line = stdout.readline()
        if not line:
            raise RuntimeError(f"worker exited (status {self.proc.wait()})")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.ask(cmd="quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe is not None:
                pipe.close()


# --- statistics -------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class Decision:
    ratio: float  # paired estimate of B/A: median over blocks of B mean / A mean
    ci_low: float  # 95 % bootstrap interval of ``ratio``
    ci_high: float
    p_slower: float  # bootstrap confidence that B is slower (ratio > 1)
    verdict: str  # "regression", "faster" or "ok"


def block_order(block: int) -> str:
    """The run order within block ``block``: ABBA, then BAAB, alternately."""
    return "ABBA" if block % 2 == 0 else "BAAB"


def decide(
    a: Sequence[float],
    b: Sequence[float],
    *,
    threshold: float = 1.10,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> Decision:
    """Is B slower than A? ``a[i]`` and ``b[i]`` are block ``i``'s mean times.

    The paired statistic is the median over blocks of ``log(b[i] / a[i])``;
    a bootstrap over blocks gives its interval and the confidence that it is
    positive (ties count half). A regression needs a ratio of at least
    ``threshold`` and a confidence of at least ``confidence``; "faster" is
    the mirror image.
    """
    if len(a) != len(b) or not a:
        raise ValueError("decide: a and b must be non-empty and of equal length")
    if min(a) <= 0 or min(b) <= 0:
        raise ValueError("decide: times must be positive")
    logs = [math.log(y / x) for x, y in zip(a, b, strict=True)]
    estimate = statistics.median(logs)
    rng = random.Random(seed)  # noqa: S311 - resampling, not crypto
    n = len(logs)
    boot = sorted(statistics.median(rng.choices(logs, k=n)) for _ in range(resamples))
    slower = sum(1.0 if v > 0 else 0.5 if v == 0 else 0.0 for v in boot) / resamples
    ratio = math.exp(estimate)
    if ratio >= threshold and slower >= confidence:
        verdict = "regression"
    elif ratio <= 1 / threshold and 1 - slower >= confidence:
        verdict = "faster"
    else:
        verdict = "ok"
    return Decision(
        ratio=ratio,
        ci_low=math.exp(boot[int(0.025 * (resamples - 1))]),
        ci_high=math.exp(boot[int(0.975 * (resamples - 1))]),
        p_slower=slower,
        verdict=verdict,
    )


# --- the main process -----------------------------------------------------------------------


@dataclasses.dataclass
class Plan:
    case: Case
    reps: int = 1  # calls per sample
    blocks: int = 0
    a_samples: list[float] = dataclasses.field(default_factory=list)
    b_samples: list[float] = dataclasses.field(default_factory=list)
    a_blocks: list[float] = dataclasses.field(default_factory=list)
    b_blocks: list[float] = dataclasses.field(default_factory=list)
    backend: dict[str, str] = dataclasses.field(default_factory=dict)
    error: dict[str, str] = dataclasses.field(default_factory=dict)
    confirm_from: int | None = None  # index of the first confirmation block


def _setup(plan: Plan, workers: dict[str, Worker]) -> dict[str, float]:
    times = {}
    for side, w in workers.items():
        reply = w.ask(cmd="setup", case=plan.case.id)
        if reply["ok"]:
            times[side] = float(reply["seconds"])
            plan.backend[side] = str(reply["backend"])
        else:
            plan.error[side] = str(reply["error"])
    return times


def run_pass(args: argparse.Namespace, plans: Sequence[Plan], n_blocks: int) -> None:
    """``n_blocks`` more blocks of every plan, with a fresh pair of workers."""
    workers = {"A": Worker(args.base_python), "B": Worker(args.head_python)}
    try:
        for plan in plans:
            if plan.error:
                continue
            times = _setup(plan, workers)
            if plan.error:
                print(f"{plan.case.id:<34} error: {plan.error}", flush=True)
                continue
            if not plan.a_blocks:  # first pass: calls per sample, from one call each
                plan.reps = max(1, round(args.sample_time / max(times.values())))
            for _ in range(n_blocks):
                got: dict[str, list[float]] = {"A": [], "B": []}
                for side in block_order(len(plan.a_blocks)):
                    reply = workers[side].ask(cmd="time", case=plan.case.id, reps=plan.reps)
                    if not reply["ok"]:
                        plan.error[side] = str(reply["error"])
                        break
                    got[side].append(float(reply["seconds"]))
                if plan.error:
                    break
                plan.a_samples += got["A"]
                plan.b_samples += got["B"]
                plan.a_blocks.append(statistics.fmean(got["A"]))
                plan.b_blocks.append(statistics.fmean(got["B"]))
            plan.blocks = len(plan.a_blocks)
    finally:
        for w in workers.values():
            w.close()


def needs_confirmation(d: Decision, threshold: float) -> bool:
    """Flagged, or leaning that way (ratio past half the threshold, P(slower) >= 0.75)."""
    if d.verdict == "regression":
        return True
    return d.verdict == "ok" and d.ratio >= 1 + (threshold - 1) / 2 and d.p_slower >= 0.75


def final_verdict(overall: Decision, confirmation: Decision | None) -> str:
    """A regression must hold over all blocks *and* in the confirmation blocks alone.

    The confirmation blocks come from a fresh pair of worker processes, so a
    systematic difference between two particular processes (seen in A/A runs
    at up to about 5 %) cannot produce a regression on its own.
    """
    if overall.verdict != "regression" or confirmation is None:
        return overall.verdict
    return "regression" if confirmation.verdict == "regression" else "unconfirmed"


def _decide(plan: Plan, args: argparse.Namespace, start: int = 0) -> Decision:
    return decide(
        plan.a_blocks[start:],
        plan.b_blocks[start:],
        threshold=args.threshold,
        confidence=args.confidence,
    )


def measure(args: argparse.Namespace, cases: Sequence[Case]) -> list[Plan]:
    """Every case in ``--passes`` passes, then a confirmation pass for those that need one."""
    plans = [Plan(c) for c in cases]
    for i in range(args.passes):
        run_pass(args, plans, args.blocks // args.passes + (i < args.blocks % args.passes))
        print(f"pass {i + 1}/{args.passes} done", flush=True)
    ok = [p for p in plans if not p.error]
    suspects = [p for p in ok if needs_confirmation(_decide(p, args), args.threshold)]
    if suspects and args.confirm_blocks:
        print(f"confirming: {', '.join(p.case.id for p in suspects)}", flush=True)
        for p in suspects:
            p.confirm_from = len(p.a_blocks)
        run_pass(args, suspects, args.confirm_blocks)
    for p in plans:
        if not p.error:
            a, b = statistics.median(p.a_samples), statistics.median(p.b_samples)
            print(f"{p.case.id:<34} A {a * 1e3:9.3f} ms  B {b * 1e3:9.3f} ms  B/A {b / a:6.3f}")
    return plans


def result_rows(plans: Sequence[Plan], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in plans:
        row: dict[str, Any] = {"case": p.case.id, "backend": p.backend, "reps": p.reps}
        if p.error or not p.a_blocks:
            row |= {"verdict": "broken" if "B" in p.error and "A" not in p.error else "error"}
            row["error"] = p.error or {"A": "no samples", "B": "no samples"}
        else:
            d = _decide(p, args)
            confirmation = None if p.confirm_from is None else _decide(p, args, p.confirm_from)
            a, b = statistics.median(p.a_samples), statistics.median(p.b_samples)
            row |= {
                "median_a_ms": a * 1e3,
                "median_b_ms": b * 1e3,
                "median_ratio": b / a,
                "ratio": d.ratio,
                "ci": [d.ci_low, d.ci_high],
                "p_slower": d.p_slower,
                "verdict": final_verdict(d, confirmation),
                "blocks": p.blocks,
                "a_samples": p.a_samples,
                "b_samples": p.b_samples,
            }
            if confirmation is not None:
                row["confirmation"] = {
                    "blocks": p.blocks - (p.confirm_from or 0),
                    "ratio": confirmation.ratio,
                    "p_slower": confirmation.p_slower,
                    "verdict": confirmation.verdict,
                }
        rows.append(row)
    return rows


VERDICT_MARK = {
    "regression": "**REGRESSION**",
    "unconfirmed": "not confirmed",
    "faster": "faster",
    "ok": "",
}


def _mark(row: dict[str, Any]) -> str:
    mark = VERDICT_MARK[row["verdict"]]
    c = row.get("confirmation")
    if c:
        note = f"rerun: {c['ratio']:.3f}, P {c['p_slower']:.2f}"
        mark = f"{mark} ({note})" if mark else note
    return mark


def markdown(report: dict[str, Any]) -> str:
    a, b = report["a"], report["b"]
    lines = [
        "## Performance: B (head) vs A (base), paired on one machine",
        "",
        f"- A: `{a['label']}` (prawn {a['prawn']}, Python {a['python']}, auto = `{a['auto']}`)",
        f"- B: `{b['label']}` (prawn {b['prawn']}, Python {b['python']}, auto = `{b['auto']}`)",
        f"- {report['machine']}, {report['cpu_count']} CPUs; regression = paired ratio "
        f">= {report['threshold']:.2f} with P(B slower) >= {report['confidence']:.2f}",
        "",
        "| case | backend | A median (ms) | B median (ms) | B/A medians | paired B/A [95% CI] "
        "| P(B slower) | verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["results"]:
        be = r["backend"].get("B") or r["backend"].get("A") or "-"
        if "error" in r:
            err = "; ".join(f"{k}: {v}" for k, v in r["error"].items()).replace("|", "/")
            lines.append(f"| {r['case']} | {be} | | | | | | {r['verdict']}: {err} |")
            continue
        lo, hi = r["ci"]
        lines.append(
            f"| {r['case']} | {be} | {r['median_a_ms']:.3f} | {r['median_b_ms']:.3f} "
            f"| {r['median_ratio']:.3f} | {r['ratio']:.3f} [{lo:.3f}, {hi:.3f}] "
            f"| {r['p_slower']:.2f} | {_mark(r)} |"
        )
    flagged = report["regressions"]
    broken = report["broken"]
    lines.append("")
    if flagged or broken:
        names = ", ".join(f"`{c}`" for c in [*flagged, *broken])
        lines.append(f"**{len(flagged)} regression(s), {len(broken)} broken case(s):** {names}")
    else:
        lines.append("No regressions.")
    return "\n".join(lines) + "\n"


# --- building versions from git refs ---------------------------------------------------------


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"--refs needs {name} on PATH")
    return path


def _run(cmd: Sequence[str | Path], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, env=env)  # noqa: S603 - fixed tools


def build_ref(ref: str, workdir: Path, python: str, native: bool) -> tuple[Path, str]:
    """A venv with ``ref``'s prawn (and prawn-rs) installed; reused if already built."""
    git = _tool("git")
    sha = subprocess.run(  # noqa: S603 - fixed command; ref is the caller's
        [git, "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=True,
        cwd=HERE.parent,
    ).stdout.strip()
    root = workdir / sha[:12]
    venv = root / ".venv"
    done = root / ".installed"
    if done.exists():
        return venv_python(venv), sha
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    tar = subprocess.run(  # noqa: S603 - fixed command
        [git, "archive", "--format=tar", sha], capture_output=True, check=True, cwd=HERE.parent
    )
    with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as t:
        t.extractall(root, filter="data")
    _run([_tool("uv"), "venv", "--quiet", "--python", python, venv])
    targets: list[Path] = [root]
    if native and (root / "native" / "prawn-rs").is_dir():
        targets.append(root / "native" / "prawn-rs")  # together, so prawn-rs takes this prawn
    env = os.environ | {"CARGO_TARGET_DIR": str(workdir / "cargo-target")}
    _run(
        [_tool("uv"), "pip", "install", "--quiet", "--python", venv_python(venv), *targets], env=env
    )
    done.write_text(sha + "\n")
    return venv_python(venv), sha


# --- command line -----------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    src = p.add_argument_group("the two versions (interpreters, or git refs to build)")
    src.add_argument("--base-python", help="interpreter with version A (the base) installed")
    src.add_argument("--head-python", help="interpreter with version B (the head) installed")
    src.add_argument("--refs", nargs=2, metavar=("BASE", "HEAD"), help="build both from git refs")
    src.add_argument("--workdir", type=Path, help="where --refs builds (default: a temp dir)")
    src.add_argument("--python", default="3.14", help="--refs: Python for the venvs (default 3.14)")
    src.add_argument("--no-native", action="store_true", help="--refs: skip prawn-rs")
    src.add_argument("--base-label", help="name for A in the report (default: ref or path)")
    src.add_argument("--head-label", help="name for B in the report")
    run = p.add_argument_group("measuring")
    run.add_argument("--only", help="comma-separated case ids (default: all of CASES)")
    run.add_argument("--blocks", type=int, default=12, help="ABBA blocks per case (default 12)")
    run.add_argument("--passes", type=int, default=2, help="worker restarts + 1 (default 2)")
    run.add_argument(
        "--sample-time", type=float, default=0.05, help="target seconds per sample (default 0.05)"
    )
    run.add_argument(
        "--confirm-blocks",
        type=int,
        default=24,
        help="more blocks, with fresh workers, for cases leaning towards a regression "
        "(default 24; 0: none)",
    )
    run.add_argument("--threshold", type=float, default=1.10, help="ratio to flag (default 1.10)")
    run.add_argument("--confidence", type=float, default=0.95, help="default 0.95")
    out = p.add_argument_group("output")
    out.add_argument("--json", type=Path, default=RESULTS / "regress.json")
    out.add_argument(
        "--summary",
        type=Path,
        help="Markdown file to append to (default: $GITHUB_STEP_SUMMARY, if set)",
    )
    args = p.parse_args(argv)
    if args.worker:
        return args
    if args.refs and (args.base_python or args.head_python):
        p.error("give --refs or --base-python/--head-python, not both")
    if not args.refs and not (args.base_python and args.head_python):
        p.error("give --refs BASE HEAD, or both --base-python and --head-python")
    if args.blocks < 2 or args.passes < 1 or args.passes > args.blocks:
        p.error("need --blocks >= 2 and 1 <= --passes <= --blocks")
    try:
        args.cases = [parse_case(c) for c in args.only.split(",")] if args.only else list(CASES)
    except ValueError as exc:
        p.error(str(exc))
    if args.summary is None and os.environ.get("GITHUB_STEP_SUMMARY"):
        args.summary = Path(os.environ["GITHUB_STEP_SUMMARY"])
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return worker()
    if args.refs:
        workdir = args.workdir or Path(tempfile.mkdtemp(prefix="prawn-regress-"))
        workdir.mkdir(parents=True, exist_ok=True)
        base, head = args.refs
        args.base_python, base_sha = build_ref(base, workdir, args.python, not args.no_native)
        args.head_python, head_sha = build_ref(head, workdir, args.python, not args.no_native)
        args.base_label = args.base_label or f"{base} ({base_sha[:10]})"
        args.head_label = args.head_label or f"{head} ({head_sha[:10]})"
    labels = {"A": args.base_label or args.base_python, "B": args.head_label or args.head_python}
    info = {}
    for side, python in (("A", args.base_python), ("B", args.head_python)):
        w = Worker(str(python))
        try:
            info[side] = w.ask(cmd="hello") | {"label": labels[side]}
        finally:
            w.close()
        print(f"{side}: {info[side]}", flush=True)
    t0 = time.perf_counter()
    plans = measure(args, args.cases)
    rows = result_rows(plans, args)
    report: dict[str, Any] = {
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count(),
        "threshold": args.threshold,
        "confidence": args.confidence,
        "seconds": round(time.perf_counter() - t0, 1),
        "a": info["A"],
        "b": info["B"],
        "results": rows,
        "regressions": [r["case"] for r in rows if r["verdict"] == "regression"],
        "broken": [r["case"] for r in rows if r["verdict"] == "broken"],
    }
    table = markdown(report)
    print("\n" + table)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(table + "\n")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.json} ({report['seconds']} s of measuring)")
    return 1 if report["regressions"] or report["broken"] else 0


if __name__ == "__main__":
    sys.exit(main())
