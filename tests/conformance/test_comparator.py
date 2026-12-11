"""The comparator and sidecar handling of the conformance suite (DESIGN.md 9.2)."""

from pathlib import Path

import pytest
import scenes
from comparator import Tolerance, compare, diff_image, write_artifacts
from scenes import FallbackOnly, Scene, load_scenes, render_document

import prawn as pw
from prawn.lower import DisplayList


def image(w: int, h: int, color: tuple[int, int, int, int] = (0, 0, 0, 0)) -> pw.Image:
    return pw.Image(w, h, bytes(color) * (w * h))


def poke(img: pw.Image, x: int, y: int, px: tuple[int, int, int, int]) -> None:
    o = 4 * (y * img.width + x)
    img.data[o : o + 4] = bytes(px)


def test_identical_images_match() -> None:
    a = image(10, 10, (10, 20, 30, 255))
    r = compare(a, a.copy())
    assert r.ok
    assert r.max_diff == 0
    assert r.over_t_px == 0
    assert r.area_rel == 0


def test_t_max_is_inclusive_per_channel() -> None:
    a = image(100, 100, (100, 100, 100, 255))
    b = a.copy()
    poke(b, 3, 4, (100, 108, 100, 255))
    assert compare(b, a).ok
    poke(b, 3, 4, (100, 100, 91, 255))
    r = compare(b, a)
    assert not r.ok
    assert r.max_diff == 9
    assert "T_max" in r.describe()


def test_pixel_budget() -> None:
    a = image(20, 10, (50, 50, 50, 255))  # 200 px: 0.5 % is one pixel
    b = a.copy()
    poke(b, 0, 0, (53, 50, 50, 255))
    assert compare(b, a).ok
    poke(b, 1, 0, (50, 53, 50, 255))
    r = compare(b, a)
    assert not r.ok
    assert r.over_t_px == 2
    assert "P_budget" in r.describe()
    assert compare(b, a, Tolerance(p_budget=0.01)).ok
    poke(b, 1, 0, (50, 52, 50, 255))  # within T_px: does not count
    assert compare(b, a).ok


def test_area_is_relative_alpha_sum() -> None:
    a = image(20, 10)  # 200 px: one differing pixel is within P_budget
    for x in range(10):
        poke(a, x, 0, (0, 0, 0, 255))
    b = a.copy()
    poke(b, 0, 1, (0, 0, 0, 8))  # within T_max, but the alpha sum grows by 8/255 px
    r = compare(b, a, Tolerance(eps_area=0.001))
    assert not r.ok
    assert "eps_area" in r.describe()
    assert r.area_rel == pytest.approx((8 / 255) / 10)
    assert compare(b, a, Tolerance(eps_area=0.01)).ok


def test_area_of_empty_expected_counts_one_pixel() -> None:
    a = image(10, 10)
    b = a.copy()
    poke(b, 0, 0, (0, 0, 0, 2))
    assert compare(b, a).area_rel == pytest.approx(2 / 255)


WHITE = (255, 255, 255, 255)


def test_area_counts_ink_on_an_opaque_background() -> None:
    """With an opaque background the alpha sum is constant, so coverage is
    measured as ink: how far each channel is from the background."""
    a = image(40, 40, WHITE)
    for x in range(40):
        for y in range(5):
            poke(a, x, y, (128, 128, 128, 255))  # 200 edge pixels at half coverage
    b = a.copy()
    for x in range(40):
        for y in range(5):
            poke(b, x, y, (130, 130, 130, 255))  # each 2/255 lighter: within T_px
    assert compare(b, a).ok  # transparent background assumed: alpha sums agree
    r = compare(b, a, background=WHITE)
    assert not r.ok
    assert "eps_area" in r.describe()
    assert r.area_rel == pytest.approx(2 / 127)
    assert compare(a.copy(), a, background=WHITE).area_rel == 0


def test_ink_is_relative_to_the_strongest_channel() -> None:
    """A channel the ink barely touches does not blow up the relative error."""
    a = image(20, 10, WHITE)
    for x in range(10):
        poke(a, x, 0, (250, 0, 0, 255))  # red ink: 5/255 of R, all of G and B
    b = a.copy()
    poke(b, 0, 0, (252, 0, 0, 255))
    r = compare(b, a, background=WHITE)
    assert r.area_rel == pytest.approx((2 / 255) / 10)
    assert r.ok


def test_area_on_a_translucent_background() -> None:
    bg = (0, 0, 64, 128)  # premultiplied
    a = image(10, 10, bg)
    poke(a, 0, 0, (200, 0, 64, 255))
    b = a.copy()
    poke(b, 0, 0, (0, 0, 64, 128))  # the shape is missing
    r = compare(b, a, Tolerance(t_max=255, p_budget=1.0), background=bg)
    assert not r.ok
    assert r.area_rel == pytest.approx(200 / 255)  # of at least one pixel's worth


def test_size_mismatch_fails() -> None:
    r = compare(image(3, 4), image(4, 3))
    assert not r.ok
    assert "size" in r.describe()


def test_tolerance_validation() -> None:
    with pytest.raises(ValueError, match="t_px"):
        Tolerance(t_max=2, t_px=3)
    with pytest.raises(ValueError, match="p_budget"):
        Tolerance(p_budget=2.0)
    with pytest.raises(ValueError, match="unknown tolerance key"):
        Tolerance().updated({"tmax": 3}, "x")
    with pytest.raises(ValueError, match="integer"):
        Tolerance().updated({"t_max": 3.5}, "x")
    with pytest.raises(ValueError, match="number"):
        Tolerance().updated({"eps_area": True}, "x")
    assert Tolerance().updated({"t_max": 20, "p_budget": 1}, "x") == Tolerance(
        t_max=20, p_budget=1.0
    )


def test_artifacts_are_written(tmp_path: Path) -> None:
    a = image(4, 3, (0, 0, 0, 255))
    b = a.copy()
    poke(b, 1, 1, (200, 0, 0, 255))
    poke(b, 2, 1, (0, 0, 0, 0))
    paths = write_artifacts(tmp_path / "x", b, a)
    assert [p.name for p in paths] == ["actual.png", "expected.png", "diff.png"]
    assert pw.Image.from_png(paths[0].read_bytes()).data == b.data
    assert pw.Image.from_png(paths[1].read_bytes()).data == a.data
    diff = diff_image(b, a)
    assert diff.pixel(1, 1)[0] > 0
    assert diff.pixel(1, 1)[2] == 0
    assert diff.pixel(2, 1)[2] > 0
    assert diff.pixel(2, 1)[0] == 0
    assert diff.pixel(0, 0) == (192, 192, 192, 255)  # equal: faded expected


def test_diff_marks_missing_ink_on_an_opaque_background(tmp_path: Path) -> None:
    a = image(3, 1, WHITE)
    poke(a, 0, 0, (0, 0, 0, 255))
    poke(a, 1, 0, (100, 100, 100, 255))
    b = a.copy()
    poke(b, 0, 0, (200, 200, 200, 255))  # lighter than expected: ink is missing
    poke(b, 1, 0, (0, 0, 0, 255))  # darker: extra ink
    diff = diff_image(b, a, background=WHITE)
    assert diff.pixel(0, 0)[2] > 0
    assert diff.pixel(0, 0)[0] == 0
    assert diff.pixel(1, 0)[0] > 0
    assert diff.pixel(1, 0)[2] == 0
    paths = write_artifacts(tmp_path, b, a, background=WHITE)
    assert pw.Image.from_png(paths[2].read_bytes()).data == diff.data


# --- sidecars ---


def write_scene(directory: Path, name: str, sidecar: str | None) -> None:
    (directory / f"{name}.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>', encoding="utf-8"
    )
    if sidecar is not None:
        (directory / f"{name}.toml").write_text(sidecar, encoding="utf-8")


def test_sidecar_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scenes, "CORPUS", tmp_path)
    write_scene(tmp_path, "plain", None)
    write_scene(
        tmp_path,
        "loose",
        'expect_warnings = ["MissingGlyphWarning"]\n'
        "[tolerance]\nt_max = 12\n[fallback]\np_budget = 0.1\n"
        '[resvg]\nt_px = 20\nskip = "because"\n',
    )
    loose, plain = load_scenes()
    assert plain == Scene("plain", tmp_path / "plain.svg")
    assert loose.tolerance == Tolerance(t_max=12)
    assert loose.fallback_tolerance == Tolerance(t_max=12, p_budget=0.1)
    assert loose.resvg_tolerance.t_px == 20
    assert loose.resvg_skip == "because"
    assert loose.expect_warnings == (pw.font.MissingGlyphWarning,)


@pytest.mark.parametrize(
    ("sidecar", "match"),
    [
        ("colour = 1\n", "unknown keys"),
        ("[tolerance]\nt_mx = 1\n", "unknown tolerance key"),
        ('expect_warnings = ["Nope"]\n', "expect_warnings"),
        ('[resvg]\nskip = ""\n', "reason"),
    ],
)
def test_bad_sidecars_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: str, match: str
) -> None:
    monkeypatch.setattr(scenes, "CORPUS", tmp_path)
    write_scene(tmp_path, "bad", sidecar)
    with pytest.raises(ValueError, match=match):
        load_scenes()


def test_stray_sidecar_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scenes, "CORPUS", tmp_path)
    (tmp_path / "orphan.toml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="orphan"):
        load_scenes()


# --- the suite detects broken output ---


class Shifted(FallbackOnly):
    """A deliberately wrong backend: it renders everything one pixel to the right."""

    @property
    def supported_ops(self) -> frozenset[str]:
        return frozenset({"FillPolygons", "Circles", "Rects"})

    def render(
        self, display_list: DisplayList, target: pw.Image, *, antialias: bool = True
    ) -> None:
        super().render(display_list, target, antialias=antialias)
        w = target.width
        data = target.data
        for y in range(target.height):
            row = data[4 * y * w : 4 * (y + 1) * w]
            data[4 * y * w : 4 * (y + 1) * w] = bytes(4) + row[:-4]


class Faded(FallbackOnly):
    """A subtly wrong backend: every pixel is pulled 0.8 % towards white.

    No channel moves by more than T_px, so only the coverage (ink) check can
    see that the whole image is systematically too light.
    """

    def render(
        self, display_list: DisplayList, target: pw.Image, *, antialias: bool = True
    ) -> None:
        super().render(display_list, target, antialias=antialias)
        target.data[:] = bytes(v + (255 - v) * 2 // 255 for v in target.data)


def test_scene_background_pixel() -> None:
    by_name = {s.name: s for s in load_scenes()}
    assert by_name["prim_rect"].background() == (255, 255, 255, 255)
    assert by_name["background_none"].background() == (0, 0, 0, 0)
    translucent = by_name["background_translucent"].background()
    assert 0 < translucent[3] < 255


@pytest.mark.parametrize("name", ["prim_rect", "path_curves", "text_kerning", "stroke_joins"])
def test_systematically_light_backend_fails(name: str) -> None:
    scene = {s.name: s for s in load_scenes()}[name]
    expected = pw.Image.from_png(scene.golden_path.read_bytes())
    faded = pw.render(scene.document(), backend=Faded(pw.backends.get("reference")))
    loose = Tolerance(p_budget=1.0)  # only coverage can catch it
    result = compare(faded, expected, loose, background=scene.background())
    assert result.max_diff <= loose.t_px
    assert not result.ok
    assert "eps_area" in result.describe()


BROKEN_PROBES = ["prim_rect", "path_curves", "text_kerning", "batch_circles", "stroke_dashes"]


@pytest.mark.parametrize("name", BROKEN_PROBES)
def test_broken_backends_fail(name: str) -> None:
    scene = {s.name: s for s in load_scenes()}[name]
    expected = pw.Image.from_png(scene.golden_path.read_bytes())
    doc = scene.document()
    ref = pw.backends.get("reference")
    shifted = pw.render(doc, backend=Shifted(ref))
    aliased = pw.render(doc, backend=ref, antialias=False)
    bg = scene.background()
    assert not compare(shifted, expected, scene.fallback_tolerance, background=bg).ok
    assert not compare(aliased, expected, scene.fallback_tolerance, background=bg).ok
    native = render_document(doc, "reference")[0]
    assert compare(native, expected, scene.tolerance, background=bg).ok
