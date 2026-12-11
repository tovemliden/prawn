"""Smoke test for the unified benchmark runner (bench/run.py) at tiny sizes."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

import prawn as pw

RUN = Path(__file__).parents[2] / "bench" / "run.py"


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("bench_run", RUN)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    return module


def test_every_stage_scene_and_backend_is_measured(bench: ModuleType, tmp_path: Path) -> None:
    bench.main(["--name", "smoke", "--sizes", "3,5", "--quick"])
    report = json.loads((tmp_path / "smoke.json").read_text(encoding="utf-8"))
    assert report["prawn"] == pw.__version__
    assert report["backends"] == pw.backends.available()
    seen = {(r["stage"], r["scene"], r["n"]) for r in report["results"]}
    for scene in bench.SCENES:
        for stage in bench.STAGES:
            assert {(stage, scene, 3), (stage, scene, 5)} <= seen
    for record in report["results"]:
        assert "skipped" not in record
        assert record["seconds"] >= 0
        assert record["backend"] == "-" or record["backend"] in report["backends"]


def test_sizes_over_budget_are_skipped_with_an_estimate(bench: ModuleType, tmp_path: Path) -> None:
    bench.main(
        ["--name", "budget", "--sizes", "2,4", "--scenes", "rects", "--budget", "0", "--quick"]
    )
    results = json.loads((tmp_path / "budget.json").read_text(encoding="utf-8"))["results"]
    first = [r for r in results if r["n"] == 2]
    second = [r for r in results if r["n"] == 4]
    assert first
    assert all("seconds" in r for r in first)
    assert len(second) == len(first)
    for r in second:
        assert r["skipped"] == "over budget"
        assert r["estimate_s"] >= 0
        assert "seconds" not in r


def test_bad_arguments_are_rejected(bench: ModuleType) -> None:
    with pytest.raises(SystemExit):
        bench.parse_args(["--scenes", "hexagons"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--name", "../escape"])
