"""bench/compare: scenes are deterministic, every library draws them where it should.

The competitor libraries are an optional dependency group (``uv sync --group
compare``); their tests skip when a library is missing. Each adapter is
checked against prawn's exact output on simple shapes, so a swapped color
channel, a flipped image or misplaced coordinates show up as error.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

import prawn as pw

COMPARE = Path(__file__).parents[2] / "bench" / "compare"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, COMPARE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # libs and run import their siblings by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scenes() -> ModuleType:
    return _load("scenes")


@pytest.fixture(scope="module")
def libs(scenes: ModuleType) -> ModuleType:
    return _load("libs")


def test_scenes_are_deterministic_and_well_formed(scenes: ModuleType) -> None:
    for kind in scenes.KINDS:
        a, b = scenes.make(kind, 7, 128), scenes.make(kind, 7, 128)
        assert a == b
        assert a["kind"] == kind
        assert a["size"] == 128
        assert a["ops"]
        for op in a["ops"]:
            assert op["op"] in {"circles", "rects", "lines", "polylines", "polygons", "texts"}
            if op["op"] in ("polylines", "polygons"):
                assert sum(op["counts"]) == len(op["x"]) == len(op["y"])
                assert len(op["rgba"]) == 4 * len(op["counts"])
    assert scenes.make("circles", 7, 128) != scenes.make("circles", 8, 128)
    with pytest.raises(ValueError, match="unknown scene kind"):
        scenes.make("nope", 1)


def test_prawn_draws_every_scene(scenes: ModuleType, libs: ModuleType) -> None:
    prawn = libs.Prawn("auto")
    for kind in scenes.KINDS:
        img = prawn.draw(scenes.make(kind, 20, 96))
        assert (img.width, img.height) == (96, 96)
        assert set(img.data) != {255}, kind  # something was drawn


# Upper bounds on the mean absolute error (0-255) against prawn's exact
# output, per library, on scenes without text (fonts differ by design):
# about 1.5x what each library measured, so they catch adapter mistakes (a
# swapped channel, a flipped image, misplaced shapes: errors in the tens),
# not the libraries' own approximations (Skia draws strokes under 1 px as
# faint 1 px lines, AGG and matplotlib snap edges, Pillow has no AA).
BOUNDS = {
    "skia-python": 5.5,
    "pycairo": 1.0,
    "OpenCV (LINE_AA)": 11.0,  # approximate AA; no alpha, so no translucent scenes
    "aggdraw (AGG)": 4.0,
    "Pillow (no AA)": 22.0,
    "Pillow 4x supersampled": 6.0,
    "matplotlib (Agg)": 3.7,
    "moderngl (own shaders)": 1.0,
}


def _competitors(libs: ModuleType) -> list:
    return [a for a in libs.adapters() if not a.name.startswith("prawn")]


@pytest.mark.parametrize("name", sorted(BOUNDS))
def test_competitors_draw_what_prawn_draws(name: str, scenes: ModuleType, libs: ModuleType) -> None:
    pytest.importorskip("numpy")
    run = _load("run")
    adapter = next(a for a in _competitors(libs) if a.name == name)
    if not adapter.available():
        pytest.skip(f"{name} not installed (uv sync --group compare)")
    prawn = libs.Prawn("auto")
    drew = 0
    for kind in ("circles", "rects", "lines", "map"):
        scene = scenes.make(kind, 60, 160)
        if not adapter.can_draw(scene) or (kind == "map" and not adapter.alpha):
            continue
        img = adapter.rgb(adapter.draw(scene))
        assert img.shape == (160, 160, 3), kind
        err = run.quality(prawn.rgb(prawn.draw(scene)), img)["mean_abs_error"]
        assert err < BOUNDS[name], (kind, err)
        drew += 1
    assert drew >= 3, drew
    for kind in ("texts", "scatter"):  # text: only that it draws something
        scene = scenes.make(kind, 10, 160)
        if adapter.can_draw(scene):
            assert adapter.rgb(adapter.draw(scene)).min() < 200, kind


def test_the_runner_writes_a_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _load("run")
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    args = ["--libs", "prawn auto", "--kinds", "circles,map", "--sizes", "5,9"]
    assert run.main([*args, "--canvas", "64", "--repeat", "2", "--name", "t"]) == 0
    report = json.loads((tmp_path / "compare-t.json").read_text(encoding="utf-8"))
    assert report["prawn"] == pw.__version__
    seen = {(r["lib"], r["kind"], r["n"], r["canvas"]) for r in report["results"]}
    assert seen == {("prawn auto", k, n, 64) for k in ("circles", "map") for n in (5, 9)}
    for r in report["results"]:
        assert r["runs"] == 2
        assert 0 <= r["best_ms"] <= r["median_ms"]
    assert "## circles, n = 5, 64 x 64" in (tmp_path / "compare-t.md").read_text(encoding="utf-8")


def test_the_budget_estimate_follows_superlinear_growth() -> None:
    run = _load("run")
    assert run.estimate([], 10) is None
    assert run.estimate([(10, 1.0)], 100) == pytest.approx(10.0)
    assert run.estimate([(10, 1.0), (20, 4.0)], 40) == pytest.approx(16.0)  # quadratic
    assert run.estimate([(10, 1.0), (20, 1.0)], 40) == pytest.approx(2.0)  # at least linear
