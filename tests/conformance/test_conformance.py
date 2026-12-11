"""The conformance suite (DESIGN.md 9.1 item 4, 9.2).

Every scene of ``corpus/`` is rendered by every available backend, once
with its native ops and once with lowering forced to the ``FillPolygons``
fallback, and compared with the reference golden under the scene's
tolerance. A failure writes actual/expected/diff PNGs to ``_artifacts/``.
Each scene must also survive an SVG round trip unchanged, in the model and
in the rendered pixels.
"""

import re
import shutil
import warnings

import pytest
from comparator import Tolerance, compare, write_artifacts
from scenes import (
    ARTIFACTS,
    CORPUS,
    MAX_SIZE,
    FallbackOnly,
    Scene,
    check_size,
    load_scenes,
    render_document,
)

import prawn as pw
from prawn.lower import ALL_OPS, DisplayList, lower
from prawn.raster.backend import Backend

SCENES = load_scenes()
BACKENDS = pw.backends.available()
MODES = ["native", "fallback"]


def scene_params() -> list[object]:
    return [pytest.param(s, id=s.name) for s in SCENES]


def golden(scene: Scene) -> pw.Image:
    if not scene.golden_path.exists():
        pytest.fail(
            f"no golden for {scene.name}; run: uv run python tests/conformance/regen_goldens.py"
        )
    return pw.Image.from_png(scene.golden_path.read_bytes())


def check(scene: Scene, actual: pw.Image, tol: Tolerance, label: str) -> None:
    expected = golden(scene)
    bg = scene.background()
    result = compare(actual, expected, tol, background=bg)
    out = ARTIFACTS / f"{scene.name}--{label}"
    if result.ok:
        shutil.rmtree(out, ignore_errors=True)  # drop artifacts of an earlier failure
    else:
        paths = write_artifacts(out, actual, expected, tol.t_px, background=bg)
        pytest.fail(f"{scene.name} [{label}]: {result.describe()}\nartifacts: {paths[0].parent}")


# --- the corpus itself ---


def test_corpus_is_large_enough() -> None:
    assert len(SCENES) >= 50


def test_every_golden_has_a_scene() -> None:
    goldens = {p.stem for p in (CORPUS.parent / "golden").glob("*.png")}
    assert goldens <= {s.name for s in SCENES}


def test_corpus_uses_every_path_command() -> None:
    commands: set[str] = set()
    for scene in SCENES:
        for d in re.findall(r'\sd="([^"]*)"', scene.text()):
            commands |= set(re.findall(r"[A-Za-z]", d.replace("e", "")))
    assert commands >= set("MLHVCSQTAZmlhvcsqtaz")


ARC = re.compile(r'<path d="(M[\d. ]+A)\s*([\d.]+) ([\d.]+) ([\d.]+) ([01]) ([01]) ([\d. ]+)"')


def test_path_arcs_covers_every_flag_combination() -> None:
    """Each (large-arc, sweep) pair appears on an arc where both flags matter:
    radii larger than half the chord, so flipping either flag picks another arc."""

    def draw(d: str) -> bytes:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="128">'
            f'<path d="{d}" fill="none" stroke="#000" stroke-width="2"/></svg>'
        )
        return bytes(pw.render(pw.svg.parse(svg)).data)

    scene = next(s for s in SCENES if s.name == "path_arcs")
    distinct: set[tuple[str, str]] = set()
    for start, rx, ry, rot, large, sweep, end in ARC.findall(scene.text()):

        def arc(lg: str, sw: str) -> str:
            return f"{start}{rx} {ry} {rot} {lg} {sw} {end}"  # noqa: B023

        images = {draw(arc(lg, sw)) for lg in "01" for sw in "01"}
        if len(images) == 4:
            distinct.add((large, sweep))
    assert distinct == {("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")}


@pytest.mark.parametrize("scene", scene_params())
def test_scene_is_small_and_strict_svg(scene: Scene) -> None:
    doc = scene.document()  # strict: everything in the scene is supported
    check_size(doc, scene.name)
    assert doc.width <= MAX_SIZE
    assert doc.height <= MAX_SIZE


class Recording:
    """Wraps a backend and records the op names of the display lists it gets."""

    def __init__(self, inner: Backend) -> None:
        self._inner = inner
        self.ops: set[str] = set()

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def supported_ops(self) -> frozenset[str]:
        return self._inner.supported_ops

    def available(self) -> bool:
        return self._inner.available()

    def render(
        self, display_list: DisplayList, target: pw.Image, *, antialias: bool = True
    ) -> None:
        self.ops |= {type(op).__name__ for op in display_list}
        self._inner.render(display_list, target, antialias=antialias)


LAYER_OPS = {"LayerBegin", "LayerEnd"}


def recorded_ops(scene: Scene, backend: Backend) -> set[str]:
    rec = Recording(backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pw.font.MissingGlyphWarning)
        pw.render(scene.document(), backend=rec)
    return rec.ops


def test_corpus_exercises_every_native_op() -> None:
    """Lowered for a backend with every op, the batch scenes reach every batch
    op (a scene that silently lowered to FillPolygons would leave a future
    backend's native op untested)."""
    seen: set[str] = set()
    for scene in SCENES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pw.font.MissingGlyphWarning)
            seen |= {type(op).__name__ for op in lower(scene.document(), supported_ops=ALL_OPS)}
    assert seen == ALL_OPS | LAYER_OPS


@pytest.mark.parametrize("scene", scene_params())
def test_fallback_mode_uses_fill_polygons_only(scene: Scene) -> None:
    ops = recorded_ops(scene, FallbackOnly(pw.backends.get("reference")))
    assert ops <= {"FillPolygons"} | LAYER_OPS


# --- backends x {native ops, FillPolygons fallback} vs the golden ---


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scene", scene_params())
def test_scene_matches_golden(scene: Scene, backend: str, mode: str) -> None:
    fallback = mode == "fallback"
    actual, warned = render_document(scene.document(), backend, fallback=fallback)
    assert warned == set(scene.expect_warnings)
    tol = scene.fallback_tolerance if fallback else scene.tolerance
    check(scene, actual, tol, f"{backend}-{mode}")


# --- SVG round trip: render(parse(to_svg(parse(s)))) == render(parse(s)) ---


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scene", scene_params())
def test_svg_round_trip_renders_identically(scene: Scene, backend: str) -> None:
    doc = scene.document()
    text = pw.svg.to_svg(doc)
    again = pw.svg.parse(text, strict=True)
    assert again == doc
    assert pw.svg.to_svg(again) == text
    first, warned_first = render_document(doc, backend)
    second, warned_second = render_document(again, backend)
    assert warned_first == warned_second == set(scene.expect_warnings)
    assert (second.width, second.height) == (first.width, first.height)
    assert second.data == first.data
