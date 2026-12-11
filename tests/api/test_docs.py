"""The code in docs/DESIGN.md section 3 and in README.md runs against the real API.

DESIGN.md section 3 promises that its sketch matches the public API exactly,
and the README quick start is what new users copy. Both are executed here,
with small stand-in data for the names they leave undefined, so a change to
the API that the docs do not follow fails a test.
"""

import array
import re
import types
from importlib.resources import files
from pathlib import Path

import pytest

import prawn as pw

ROOT = Path(__file__).parents[2]
SMALL_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10">'
    '<rect width="20" height="10" fill="red"/></svg>'
)


def python_blocks(text: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def design_section_3() -> str:
    text = (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    start = text.index("\n## 3. ")
    return text[start : text.index("\n## 4. ", start)]


def stand_ins() -> dict[str, object]:
    """Columns and helpers the snippets use without defining them."""
    xs = array.array("d", [10.0, 20.0, 30.0])
    ys = array.array("d", [15.0, 25.0, 35.0])
    return {
        "xs": xs,
        "ys": ys,
        "rs": [1.0, 2.0, 3.0],
        "ws": [4.0, 5.0, 6.0],
        "hs": [7.0, 8.0, 9.0],
        "a": xs,
        "b": ys,
        "c_": ys,
        "d": xs,
        "colors_rgba_u8": bytes([255, 0, 0, 255] * 3),
        "fills": ["red", "green", "blue"],
        "vx": [0.0, 10.0, 20.0, 0.0, 10.0],
        "vy": [0.0, 10.0, 0.0, 30.0, 40.0],
        "counts": [3, 2],
        "labels": ["a", "b", "c"],
        "untrusted": SMALL_SVG,
        # The snippets show the NumPy interop; the buffer protocol is what it uses.
        "numpy": types.SimpleNamespace(asarray=memoryview),
    }


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch directory with the files the snippets read."""
    (tmp_path / "MyFont.otf").write_bytes(
        files("prawn.font").joinpath("data", "NotoSans-Regular.ttf").read_bytes()
    )
    (tmp_path / "in.svg").write_text(SMALL_SVG, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_design_section_3_sketch_runs(workdir: Path) -> None:
    blocks = python_blocks(design_section_3())
    assert len(blocks) == 1
    namespace = stand_ins()
    exec(compile(blocks[0], "DESIGN.md section 3", "exec"), namespace)  # noqa: S102
    assert isinstance(namespace["doc2"], pw.Document)
    assert isinstance(namespace["img"], pw.Image)
    assert (workdir / "out.png").exists()


def test_readme_snippets_run(workdir: Path) -> None:
    blocks = python_blocks((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(blocks) >= 5
    # The batch example draws 10^5 points; 10^3 tests the same code faster.
    assert "n = 100_000" in blocks[1]
    blocks[1] = blocks[1].replace("n = 100_000", "n = 1_000")
    namespace = stand_ins()
    for i, block in enumerate(blocks):
        exec(compile(block, f"README.md python block {i}", "exec"), namespace)  # noqa: S102
    assert {p.name for p in workdir.iterdir()} >= {"out.png", "out.svg", "in.png"}
