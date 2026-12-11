"""The conformance corpus: scene discovery, sidecar settings and rendering.

Each scene is ``corpus/<name>.svg`` (at most 256 x 256, so the pure Python
reference stays fast) with an optional sidecar ``corpus/<name>.toml``::

    # Why this scene needs looser thresholds (always say why).
    expect_warnings = ["MissingGlyphWarning"]  # warning classes rendering must issue

    [tolerance]   # overrides of the DESIGN.md 9.2 defaults, for every backend and mode
    t_max = 8     # max per-channel difference, in 1/255 steps
    t_px = 2      # a pixel "differs" when a channel is off by more than this
    p_budget = 0.005  # max fraction of differing pixels
    eps_area = 0.002  # max relative difference of the coverage (ink over the background)

    [fallback]    # further overrides for the forced FillPolygons fallback only

    [resvg]       # thresholds for the optional resvg cross-check (replace its defaults)
    skip = "reason"  # skip the resvg cross-check for this scene

Goldens are ``golden/<name>.png``, rendered by the reference backend with
native ops (``regen_goldens.py``).
"""

import math
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from comparator import RGBA, Tolerance, load_toml

import prawn as pw
from prawn.lower import DisplayList
from prawn.raster.backend import Backend

__all__ = [
    "ARTIFACTS",
    "CORPUS",
    "GOLDEN",
    "MAX_SIZE",
    "RESVG_TOLERANCE",
    "FallbackOnly",
    "Scene",
    "background_pixel",
    "check_size",
    "load_scenes",
    "render_document",
]

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
GOLDEN = HERE / "golden"
ARTIFACTS = HERE / "_artifacts"
MAX_SIZE = 256

RESVG_TOLERANCE = Tolerance(t_max=64, t_px=24, p_budget=0.02, eps_area=0.01)
"""Default thresholds against resvg. tiny-skia anti-aliases by supersampling
(4 sub-scanlines) where prawn computes exact areas, and it flattens curves
and measures dash lengths differently, so edge pixels of thin or curved
geometry differ by up to about a quarter of full coverage; interiors, colors,
blending and placement must agree."""

WARNING_CLASSES: dict[str, type[Warning]] = {
    "MissingGlyphWarning": pw.font.MissingGlyphWarning,
    "SvgWarning": pw.svg.SvgWarning,
}

_TOP_KEYS = {"expect_warnings", "tolerance", "fallback", "resvg"}


@dataclass(frozen=True)
class Scene:
    name: str
    svg_path: Path
    tolerance: Tolerance = field(default_factory=Tolerance)
    fallback_tolerance: Tolerance = field(default_factory=Tolerance)
    resvg_tolerance: Tolerance = RESVG_TOLERANCE
    resvg_skip: str | None = None
    expect_warnings: tuple[type[Warning], ...] = ()

    @property
    def golden_path(self) -> Path:
        return GOLDEN / f"{self.name}.png"

    def text(self) -> str:
        return self.svg_path.read_text(encoding="utf-8")

    def document(self) -> pw.Document:
        return pw.svg.parse(self.text(), strict=True)

    def background(self) -> RGBA:
        """The premultiplied pixel of the scene's background (coverage is ink over it)."""
        return background_pixel(self.document())


def _scene(svg_path: Path) -> Scene:
    name = svg_path.stem
    sidecar = svg_path.with_suffix(".toml")
    if not sidecar.exists():
        return Scene(name, svg_path)
    data: dict[str, Any] = load_toml(sidecar)
    where = sidecar.name
    unknown = set(data) - _TOP_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)} (known: {sorted(_TOP_KEYS)})")
    tol = Tolerance().updated(data.get("tolerance", {}), f"{where}[tolerance]")
    fallback = tol.updated(data.get("fallback", {}), f"{where}[fallback]")
    resvg_table = dict(data.get("resvg", {}))
    skip = resvg_table.pop("skip", None)
    if skip is not None and not (isinstance(skip, str) and skip.strip()):
        raise ValueError(f"{where}[resvg].skip: expected a non-empty reason, got {skip!r}")
    resvg = RESVG_TOLERANCE.updated(resvg_table, f"{where}[resvg]")
    names = data.get("expect_warnings", [])
    if not isinstance(names, list) or not all(n in WARNING_CLASSES for n in names):
        raise ValueError(f"{where}.expect_warnings: expected names from {sorted(WARNING_CLASSES)}")
    return Scene(
        name, svg_path, tol, fallback, resvg, skip, tuple(WARNING_CLASSES[n] for n in names)
    )


def load_scenes() -> list[Scene]:
    """Every scene of the corpus, sorted by name."""
    scenes = [_scene(p) for p in sorted(CORPUS.glob("*.svg"))]
    stray = {p.stem for p in CORPUS.glob("*.toml")} - {s.name for s in scenes}
    if stray:
        raise ValueError(f"sidecars without a scene: {sorted(stray)}")
    return scenes


class FallbackOnly:
    """A backend restricted to ``FillPolygons``: lowering must fall back for every batch op."""

    def __init__(self, inner: Backend) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def supported_ops(self) -> frozenset[str]:
        return frozenset({"FillPolygons"})

    def available(self) -> bool:
        return self._inner.available()

    def render(
        self, display_list: DisplayList, target: pw.Image, *, antialias: bool = True
    ) -> None:
        self._inner.render(display_list, target, antialias=antialias)


@contextmanager
def _recorded() -> Generator[list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


def render_document(
    doc: pw.Document, backend: str, *, fallback: bool = False
) -> tuple[pw.Image, set[type[Warning]]]:
    """Render ``doc`` with a named backend (native ops, or ``FillPolygons`` only).

    Returns the image and the set of warning classes rendering issued.
    """
    be: Backend = pw.backends.get(backend)
    if fallback:
        be = FallbackOnly(be)
    with _recorded() as caught:
        image = pw.render(doc, backend=be)
    return image, {w.category for w in caught}


def background_pixel(doc: pw.Document) -> RGBA:
    """The premultiplied RGBA8 pixel the reference backend stores for ``doc``'s background."""
    if doc.background is None:
        return (0, 0, 0, 0)
    blank = pw.render(pw.Document(1, 1, background=doc.background), backend="reference")
    return blank.premultiplied_pixel(0, 0)


def check_size(doc: pw.Document, name: str) -> None:
    w, h = math.ceil(doc.width), math.ceil(doc.height)
    if w > MAX_SIZE or h > MAX_SIZE:
        raise ValueError(f"scene {name} is {w}x{h}; keep scenes at most {MAX_SIZE}x{MAX_SIZE}")
