"""Tolerance-based image comparison for the conformance suite (DESIGN.md 9.2).

Backend output *B* matches the reference golden *R* when all of these hold:

* every channel of every pixel differs by at most ``t_max`` (in 1/255 units);
* the fraction of pixels with any channel differing by more than ``t_px`` is
  at most ``p_budget``;
* the total coverage differs by at most ``eps_area``, relative to the
  expected total (at least one pixel's worth).

On a transparent canvas the total coverage is the alpha sum, as DESIGN.md
9.2 says. Most scenes have an opaque background, where the alpha sum is the
same for every image and would check nothing, so coverage is measured as
*ink*: per channel, the summed (signed) difference from the background
pixel. Each channel's ink difference is taken relative to the largest
channel's expected ink, so a channel the ink barely touches (red ink on
white) does not turn rounding into a large relative error. With a
transparent background the ink of the alpha channel is the alpha sum.

Images are compared as stored: premultiplied RGBA8, all four channels. On a
mismatch, ``write_artifacts`` saves ``actual.png``, ``expected.png`` and
``diff.png`` so the failure can be looked at.
"""

import math
import tomllib
from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Self

import prawn as pw

__all__ = [
    "TRANSPARENT",
    "Comparison",
    "Tolerance",
    "compare",
    "diff_image",
    "ink",
    "load_toml",
    "write_artifacts",
]

type RGBA = tuple[int, int, int, int]

TRANSPARENT: RGBA = (0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class Tolerance:
    """Thresholds of DESIGN.md 9.2; ``t_max`` and ``t_px`` are in 1/255 steps."""

    t_max: int = 8
    t_px: int = 2
    p_budget: float = 0.005
    eps_area: float = 0.002

    def __post_init__(self) -> None:
        if not (0 <= self.t_px <= self.t_max <= 255):
            raise ValueError(f"need 0 <= t_px <= t_max <= 255, got {self}")
        if not (0.0 <= self.p_budget <= 1.0) or not (
            math.isfinite(self.eps_area) and self.eps_area >= 0.0
        ):
            raise ValueError(f"need p_budget in [0, 1] and eps_area >= 0, got {self}")

    def updated(self, table: dict[str, Any], where: str) -> Self:
        """A copy with the keys of a sidecar table applied (unknown keys are an error)."""
        known = {f.name: f.type for f in fields(self)}
        changes: dict[str, Any] = {}
        for key, value in table.items():
            if key not in known:
                raise ValueError(f"{where}: unknown tolerance key {key!r} (known: {sorted(known)})")
            want = int if key in {"t_max", "t_px"} else float
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{where}.{key}: expected a number, got {value!r}")
            if want is int and not isinstance(value, int):
                raise ValueError(f"{where}.{key}: expected an integer (1/255 steps), got {value!r}")
            changes[key] = want(value)
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class Comparison:
    """The measured differences between two images and the verdict."""

    ok: bool
    max_diff: int
    over_t_px: int
    pixels: int
    area_actual: float
    area_expected: float
    problems: tuple[str, ...]
    area_scale: float = 1.0

    @property
    def area_rel(self) -> float:
        """The coverage difference relative to the expected total (at least one pixel)."""
        return abs(self.area_actual - self.area_expected) / max(self.area_scale, 1.0)

    def describe(self) -> str:
        frac = self.over_t_px / self.pixels if self.pixels else 0.0
        stats = (
            f"max channel diff {self.max_diff}/255, {self.over_t_px} px ({frac:.3%}) "
            f"over T_px, coverage {self.area_actual:.3f} vs {self.area_expected:.3f} px "
            f"of {self.area_scale:.3f} (rel {self.area_rel:.2e})"
        )
        return "; ".join((*self.problems, stats))


def ink(data: bytes, background: RGBA = TRANSPARENT) -> tuple[list[float], list[float]]:
    """Per-channel ink of premultiplied RGBA8 ``data`` over a ``background`` pixel.

    Returns ``(signed, absolute)``: the summed difference from the
    background and the summed absolute difference, in pixels (255 = 1).
    """
    signed: list[float] = []
    absolute: list[float] = []
    for c in range(4):
        channel = data[c::4]
        b = background[c]
        total = sum(channel)
        signed.append((total - b * len(channel)) / 255)
        if b == 0:
            absolute.append(total / 255)
        else:
            counts = Counter(channel)
            absolute.append(sum(n * abs(v - b) for v, n in counts.items()) / 255)
    return signed, absolute


def compare(
    actual: pw.Image,
    expected: pw.Image,
    tol: Tolerance | None = None,
    *,
    background: RGBA = TRANSPARENT,
) -> Comparison:
    """Compare ``actual`` with ``expected`` under ``tol`` (defaults of DESIGN.md 9.2).

    ``background`` is the premultiplied pixel of the scene's background
    (transparent by default); coverage is measured as ink over it.
    """
    tol = tol or Tolerance()
    if (actual.width, actual.height) != (expected.width, expected.height):
        problem = (
            f"size {actual.width}x{actual.height} != expected {expected.width}x{expected.height}"
        )
        return Comparison(False, 255, 0, 0, 0.0, 0.0, (problem,))
    a = bytes(actual.data)
    e = bytes(expected.data)
    pixels = actual.width * actual.height
    max_diff = 0
    over = 0
    if a != e:
        t_px = tol.t_px
        for i in range(0, len(a), 4):
            if a[i : i + 4] == e[i : i + 4]:
                continue
            d = max(
                abs(a[i] - e[i]),
                abs(a[i + 1] - e[i + 1]),
                abs(a[i + 2] - e[i + 2]),
                abs(a[i + 3] - e[i + 3]),
            )
            max_diff = max(max_diff, d)
            if d > t_px:
                over += 1
    ink_a, _ = ink(a, background)
    ink_e, abs_e = ink(e, background)
    worst = max(range(4), key=lambda c: abs(ink_a[c] - ink_e[c]))
    problems: list[str] = []
    if max_diff > tol.t_max:
        problems.append(f"max channel diff {max_diff} > T_max {tol.t_max}")
    if over > tol.p_budget * pixels:
        problems.append(f"{over} pixels over T_px exceed P_budget {tol.p_budget:.3%}")
    result = Comparison(
        not problems, max_diff, over, pixels, ink_a[worst], ink_e[worst], (), max(abs_e)
    )
    if result.area_rel > tol.eps_area:
        problems.append(
            f"coverage ({'RGBA'[worst]} ink) differs by {result.area_rel:.2e} "
            f"> eps_area {tol.eps_area}"
        )
    return replace(result, ok=not problems, problems=tuple(problems))


def diff_image(
    actual: pw.Image, expected: pw.Image, t_px: int = 2, *, background: RGBA = TRANSPARENT
) -> pw.Image:
    """An opaque picture of the differences.

    Pixels within ``t_px`` show the expected image faded towards white;
    pixels beyond it are red (brighter for larger differences), or blue
    where ``actual`` has *less* ink (distance from ``background``) than expected.
    """
    w = min(actual.width, expected.width)
    h = min(actual.height, expected.height)
    out = pw.Image(w, h)
    od = out.data
    ad, ed = actual.data, expected.data
    for y in range(h):
        for x in range(w):
            ia = 4 * (y * actual.width + x)
            ie = 4 * (y * expected.width + x)
            d = max(abs(ad[ia + k] - ed[ie + k]) for k in range(4))
            o = 4 * (y * w + x)
            if d <= t_px:
                # expected composited over white, faded to a quarter of its contrast
                rgb = [255 - (255 - (ed[ie + k] + 255 - ed[ie + 3])) // 4 for k in range(3)]
                od[o : o + 4] = bytes((*rgb, 255))
            else:
                level = min(255, 96 + 4 * d)
                ink_a = sum(abs(ad[ia + k] - background[k]) for k in range(4))
                ink_e = sum(abs(ed[ie + k] - background[k]) for k in range(4))
                less = ink_a < ink_e
                od[o : o + 4] = bytes((0, 0, level, 255) if less else (level, 0, 0, 255))
    return out


def write_artifacts(
    directory: Path,
    actual: pw.Image,
    expected: pw.Image,
    t_px: int = 2,
    *,
    background: RGBA = TRANSPARENT,
) -> list[Path]:
    """Write ``actual.png``, ``expected.png`` and ``diff.png`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / "actual.png", directory / "expected.png", directory / "diff.png"]
    actual.save_png(paths[0])
    expected.save_png(paths[1])
    diff_image(actual, expected, t_px, background=background).save_png(paths[2])
    return paths


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)
