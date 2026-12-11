"""Smoke test: every script in examples/ runs and writes a PNG and an SVG."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

import prawn as pw

EXAMPLES = Path(__file__).parents[2] / "examples"
SCRIPTS = sorted(p.stem for p in EXAMPLES.glob("*.py"))


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_there_are_examples() -> None:
    assert len(SCRIPTS) >= 4


@pytest.mark.parametrize("name", SCRIPTS)
def test_example_runs(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load(name)
    monkeypatch.setattr(module, "OUT", tmp_path)
    if hasattr(module, "N"):
        monkeypatch.setattr(module, "N", 2_000)  # keep the scatter plot quick
    if name == "svg_to_png":
        module.main([])
    else:
        module.main()
    pngs = list(tmp_path.glob("*.png"))
    assert pngs
    assert list(tmp_path.glob("*.svg"))
    for png in pngs:
        image = pw.Image.from_png(png.read_bytes())
        assert image.width > 0
        assert image.height > 0
        data = bytes(image)
        assert data != data[:4] * (image.width * image.height), f"{png.name} is blank"
    for svg in tmp_path.glob("*.svg"):
        # prawn reads back what it wrote, in strict mode.
        assert pw.svg.parse(svg.read_bytes()).children, svg.name
