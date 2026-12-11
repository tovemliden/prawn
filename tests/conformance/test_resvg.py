"""Optional independent cross-check of the reference goldens against resvg (DESIGN.md 9.2).

resvg is never a dependency. These tests run only when a ``resvg`` binary is
on ``PATH`` (or named by ``$PRAWN_RESVG``), e.g. after ``cargo install
resvg``. Each scene is rendered by resvg with the bundled font and compared
with prawn's golden under ``RESVG_TOLERANCE`` or the scene's ``[resvg]``
sidecar table, which records why a scene needs more (and what was checked).
"""

import os
import shutil
import subprocess
from importlib import resources
from pathlib import Path

import pytest
from comparator import compare, write_artifacts
from scenes import ARTIFACTS, Scene, load_scenes

import prawn as pw

RESVG = os.environ.get("PRAWN_RESVG") or shutil.which("resvg")

pytestmark = pytest.mark.skipif(
    RESVG is None,
    reason="resvg not installed (optional cross-check; `cargo install resvg` to enable it)",
)

FONT = resources.files("prawn.font") / "data" / "NotoSans-Regular.ttf"


def resvg_render(scene: Scene, out: Path) -> pw.Image:
    assert RESVG is not None
    with resources.as_file(FONT) as font:
        cmd = [
            RESVG,
            "--skip-system-fonts",
            "--use-font-file",
            str(font),
            "--font-family",  # resvg's default family is Times New Roman
            "Noto Sans",
            "--sans-serif-family",
            "Noto Sans",
            str(scene.svg_path),
            str(out),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)  # noqa: S603
    if done.returncode != 0:
        pytest.fail(f"resvg failed on {scene.name}: {done.stderr.strip()}")
    return pw.Image.from_png(out.read_bytes())


@pytest.mark.parametrize("scene", [pytest.param(s, id=s.name) for s in load_scenes()])
def test_reference_agrees_with_resvg(scene: Scene, tmp_path: Path) -> None:
    if scene.resvg_skip:
        pytest.skip(scene.resvg_skip)
    actual = resvg_render(scene, tmp_path / "resvg.png")
    expected = pw.Image.from_png(scene.golden_path.read_bytes())
    bg = scene.background()
    result = compare(actual, expected, scene.resvg_tolerance, background=bg)
    out = ARTIFACTS / f"{scene.name}--resvg"
    if result.ok:
        shutil.rmtree(out, ignore_errors=True)  # drop artifacts of an earlier failure
    else:
        write_artifacts(out, actual, expected, scene.resvg_tolerance.t_px, background=bg)
        pytest.fail(f"{scene.name} [resvg vs reference]: {result.describe()}\nartifacts: {out}")
