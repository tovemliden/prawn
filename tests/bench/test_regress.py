"""bench/regress.py: the paired A/B regression check (DESIGN.md 9.4).

The statistics are tested on synthetic timings; the worker protocol and the
whole command line on this interpreter (as both A and B, so there must be no
regression). Stdlib only, and fast.
"""

import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "bench" / "regress.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_regress", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


regress = _load()


def _paired(seed: int, factor: float, noise: float, blocks: int = 10):
    """Block means for A and B: a shared drift per block (+-40 %, as on a busy
    shared runner) times independent per-side noise (+-``noise``)."""
    rng = random.Random(seed)  # noqa: S311 - synthetic timings
    a, b = [], []
    for _ in range(blocks):
        drift = rng.uniform(0.7, 1.4)
        a.append(drift * (1 + rng.uniform(-noise, noise)))
        b.append(drift * factor * (1 + rng.uniform(-noise, noise)))
    return a, b


# --- the decision --------------------------------------------------------------


def test_clear_slowdown_is_flagged():
    a, b = _paired(1, factor=1.3, noise=0.05)
    d = regress.decide(a, b)
    assert d.verdict == "regression"
    assert 1.2 < d.ratio < 1.4
    assert d.p_slower >= 0.99
    assert d.ci_low > 1.0


@pytest.mark.parametrize("seed", range(40))
def test_noise_is_not_flagged(seed):
    a, b = _paired(seed, factor=1.0, noise=0.10)
    assert regress.decide(a, b).verdict != "regression"


def test_speedup_is_not_flagged():
    a, b = _paired(2, factor=0.7, noise=0.05)
    d = regress.decide(a, b)
    assert d.verdict == "faster"
    assert d.ratio < 0.8
    assert d.p_slower < 0.01


def test_small_consistent_slowdown_is_below_threshold():
    a, b = _paired(3, factor=1.04, noise=0.01)
    d = regress.decide(a, b)
    assert d.p_slower >= 0.99  # certainly slower...
    assert d.verdict == "ok"  # ...but by less than the 10 % threshold


def test_large_but_inconsistent_ratio_is_not_flagged():
    a = [1.0] * 9
    b = [1.6, 0.7, 1.5, 0.8, 1.4, 0.75, 1.3, 0.9, 1.2]  # median ratio 1.2
    d = regress.decide(a, b)
    assert d.ratio == pytest.approx(1.2)
    assert d.p_slower < 0.95
    assert d.verdict == "ok"


def test_threshold_and_confidence_are_parameters():
    a, b = _paired(4, factor=1.06, noise=0.01)
    assert regress.decide(a, b).verdict == "ok"
    assert regress.decide(a, b, threshold=1.03).verdict == "regression"
    assert regress.decide(a, b, threshold=1.03, confidence=1.01).verdict == "ok"


def _d(ratio, p_slower, verdict):
    return regress.Decision(ratio, ci_low=0.9, ci_high=1.4, p_slower=p_slower, verdict=verdict)


def test_flagged_and_leaning_cases_get_a_confirmation_run():
    assert regress.needs_confirmation(_d(1.3, 1.0, "regression"), 1.10)
    assert regress.needs_confirmation(_d(1.12, 0.9, "ok"), 1.10)  # not confident yet
    assert regress.needs_confirmation(_d(1.06, 0.99, "ok"), 1.10)  # just under the bar
    assert not regress.needs_confirmation(_d(1.01, 0.6, "ok"), 1.10)
    assert not regress.needs_confirmation(_d(1.2, 0.6, "ok"), 1.10)
    assert not regress.needs_confirmation(_d(0.8, 0.0, "faster"), 1.10)


def test_a_regression_must_be_confirmed_by_fresh_workers():
    flagged = _d(1.2, 1.0, "regression")
    assert regress.final_verdict(flagged, _d(1.2, 1.0, "regression")) == "regression"
    assert regress.final_verdict(flagged, _d(1.02, 0.6, "ok")) == "unconfirmed"
    assert regress.final_verdict(flagged, None) == "regression"  # --confirm-blocks 0
    assert regress.final_verdict(_d(1.0, 0.5, "ok"), _d(1.3, 1.0, "regression")) == "ok"
    assert regress.final_verdict(_d(0.8, 0.0, "faster"), None) == "faster"


def test_decision_is_deterministic():
    a, b = _paired(5, factor=1.1, noise=0.2)
    assert regress.decide(a, b) == regress.decide(a, b)


def test_decide_rejects_bad_input():
    with pytest.raises(ValueError, match="equal length"):
        regress.decide([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-empty"):
        regress.decide([], [])
    with pytest.raises(ValueError, match="positive"):
        regress.decide([1.0, 0.0], [1.0, 1.0])


def test_block_means_cancel_linear_drift():
    # ABBA with time growing linearly: A at t=0,3 and B at t=1,2 have equal means.
    order = regress.block_order(0)
    assert order == "ABBA"
    assert regress.block_order(1) == "BAAB"
    times = {"A": [], "B": []}
    for t, side in enumerate(order):
        times[side].append(1.0 + 0.1 * t)
    assert math.isclose(sum(times["A"]), sum(times["B"]))


# --- the worker protocol ---------------------------------------------------------


def test_cases_have_unique_ids_and_cover_the_pipeline():
    ids = [c.id for c in regress.CASES]
    assert len(ids) == len(set(ids))
    stages = {c.stage for c in regress.CASES}
    assert stages == {"build", "lower", "render"}
    backends = {c.backend for c in regress.CASES if c.stage == "render"}
    assert backends == {"auto", "reference"}
    assert {c.threads for c in regress.CASES if c.backend == "auto"} == {1, None}


def test_worker_protocol():
    with subprocess.Popen(  # noqa: S603 - fixed command
        [sys.executable, "-I", str(SCRIPT), "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        stdin, stdout = proc.stdin, proc.stdout
        assert stdin is not None
        assert stdout is not None

        def ask(**msg):
            stdin.write(json.dumps(msg) + "\n")
            stdin.flush()
            return json.loads(stdout.readline())

        try:
            hello = ask(cmd="hello")
            assert hello["ok"]
            assert all(hello[k] for k in ("python", "prawn", "auto"))
            case = "build/circles/100"
            setup = ask(cmd="setup", case=case)
            assert setup["ok"]
            assert setup["seconds"] > 0
            timed = ask(cmd="time", case=case, reps=3)
            assert timed["ok"]
            assert timed["seconds"] > 0
            bad = ask(cmd="setup", case="no/such/case")
            assert not bad["ok"]
            assert "no/such/case" in bad["error"]
            unknown = ask(cmd="dance")
            assert not unknown["ok"]
            assert ask(cmd="quit")["ok"]
            assert proc.wait(timeout=5) == 0
        finally:
            proc.kill()


# --- the command line --------------------------------------------------------------


def test_same_interpreter_as_a_and_b_finds_no_regression(tmp_path):
    out = tmp_path / "r.json"
    summary = tmp_path / "summary.md"
    result = subprocess.run(  # noqa: S603 - fixed command
        [
            sys.executable,
            str(SCRIPT),
            "--base-python",
            sys.executable,
            "--head-python",
            sys.executable,
            "--only",
            "build/circles/100,lower/circles/100",
            "--blocks",
            "8",
            "--sample-time",
            "0.002",
            "--confirm-blocks",
            "0",
            "--threshold",
            "1.5",  # tiny samples on a busy test machine: a loose bar, no flakes
            "--json",
            str(out),
            "--summary",
            str(summary),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(out.read_text())
    assert [r["case"] for r in report["results"]] == ["build/circles/100", "lower/circles/100"]
    assert all(r["verdict"] != "regression" for r in report["results"])
    assert all(len(r["a_samples"]) == len(r["b_samples"]) == 16 for r in report["results"])
    assert report["regressions"] == []
    table = summary.read_text()
    assert "| build/circles/100 |" in table
    assert "| build/circles/100 |" in result.stdout
