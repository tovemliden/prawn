"""Backend registry (DESIGN.md 7.1): built-in reference, entry points, auto, env override."""

from collections.abc import Iterator
from typing import Any

import pytest

import prawn as pw
from prawn.lower import DisplayList
from prawn.raster import registry
from prawn.raster.backend import Backend


class FakeBackend:
    supported_ops = frozenset({"FillPolygons"})

    def __init__(self, name: str, ok: bool = True) -> None:
        self.name = name
        self._ok = ok
        self.calls = 0

    def available(self) -> bool:
        return self._ok

    def render(
        self, display_list: DisplayList, target: pw.Image, *, antialias: bool = True
    ) -> None:
        self.calls += 1
        target.fill("red")


class FakeGPUBackend(FakeBackend):
    """A backend that can tell whether it runs on real hardware (like ``gl``)."""

    def __init__(self, name: str, accelerated: bool | Exception, ok: bool = True) -> None:
        super().__init__(name, ok)
        self._accelerated = accelerated
        self.asked = 0

    def hardware_accelerated(self) -> bool:
        self.asked += 1
        if isinstance(self._accelerated, Exception):
            raise self._accelerated
        return self._accelerated


class FakeEntryPoint:
    def __init__(self, name: str, obj: Any) -> None:
        self.name = name
        self.group = registry.ENTRY_POINT_GROUP
        self._obj = obj

    def load(self) -> Any:
        if isinstance(self._obj, Exception):
            raise self._obj
        return self._obj


@pytest.fixture
def plugins(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    found: dict[str, Any] = {}

    def fake_entry_points(*, group: str) -> list[FakeEntryPoint]:
        assert group == registry.ENTRY_POINT_GROUP
        return [FakeEntryPoint(n, o) for n, o in found.items()]

    monkeypatch.setattr(registry, "entry_points", fake_entry_points)
    monkeypatch.delenv("PRAWN_BACKEND", raising=False)
    registry.clear_cache()
    yield found
    registry.clear_cache()


def test_reference_is_built_in_and_available(plugins: dict[str, Any]) -> None:
    assert pw.backends.available() == ["reference"]
    ref = pw.backends.get("reference")
    assert ref.name == "reference"
    assert isinstance(ref, Backend)
    assert ref.available()
    assert "FillPolygons" in ref.supported_ops
    assert pw.backends.get("auto").name == "reference"


def test_priority_order() -> None:
    assert pw.backends.PRIORITY == (
        "gl",
        "rust-avx512",
        "rust-avx2",
        "rust-neon",
        "rust",
        "reference",
    )


def test_experimental_rust_amx_is_opt_in_by_name(plugins: dict[str, Any]) -> None:
    # rust-amx is slower than rust-avx512 (DESIGN.md 7.2): registered and
    # usable by name, never picked by "auto".
    plugins["rust"] = FakeBackend("rust")
    plugins["rust-amx"] = FakeBackend("rust-amx")
    assert pw.backends.get("auto").name == "rust"
    assert pw.backends.available() == ["rust", "reference", "rust-amx"]
    assert pw.backends.get("rust-amx").name == "rust-amx"


def test_auto_takes_gl_first_only_on_hardware(plugins: dict[str, Any]) -> None:
    plugins["rust"] = FakeBackend("rust")
    plugins["rust-avx512"] = FakeBackend("rust-avx512")
    plugins["gl"] = FakeGPUBackend("gl", accelerated=True)
    assert pw.backends.get("auto").name == "gl"


@pytest.mark.parametrize("accelerated", [False, RuntimeError("no GL_RENDERER")])
def test_software_gl_is_demoted_below_the_cpu_backends(
    plugins: dict[str, Any], accelerated: bool | Exception
) -> None:
    # On llvmpipe gl is 1.7-20x slower than rust (DESIGN.md 7.2), but still
    # 4.5-42x faster than reference: it comes just before reference.
    gl = FakeGPUBackend("gl", accelerated=accelerated)
    plugins["gl"] = gl
    plugins["rust"] = FakeBackend("rust")
    plugins["rust-avx512"] = FakeBackend("rust-avx512", ok=False)
    assert pw.backends.get("auto").name == "rust"
    assert gl.asked >= 1
    plugins.pop("rust")
    registry.clear_cache()
    assert pw.backends.get("auto").name == "gl"
    # available() keeps listing gl in PRIORITY order; only auto's choice changes
    assert pw.backends.available() == ["gl", "reference"]


def test_auto_order_on_this_kind_of_machine(plugins: dict[str, Any]) -> None:
    # Everything installed, gl on a software renderer, rust-amx usable: the
    # measured fastest correct choice is rust-avx512 (DESIGN.md 7.1).
    plugins["gl"] = FakeGPUBackend("gl", accelerated=False)
    plugins["rust-amx"] = FakeBackend("rust-amx")
    plugins["rust-avx512"] = FakeBackend("rust-avx512")
    plugins["rust-avx2"] = FakeBackend("rust-avx2")
    plugins["rust"] = FakeBackend("rust")
    assert pw.backends.get("auto").name == "rust-avx512"
    assert registry._auto_order() == ["rust-avx512", "rust-avx2", "rust", "gl", "reference"]


def test_auto_takes_rust_avx2_without_avx512(plugins: dict[str, Any]) -> None:
    # An x86-64 CPU with AVX2 but not AVX-512: rust-avx2 (byte-identical
    # to rust, faster) comes before rust and software gl.
    plugins["gl"] = FakeGPUBackend("gl", accelerated=False)
    plugins["rust-avx512"] = FakeBackend("rust-avx512", ok=False)
    plugins["rust-avx2"] = FakeBackend("rust-avx2")
    plugins["rust"] = FakeBackend("rust")
    assert pw.backends.get("auto").name == "rust-avx2"
    assert pw.backends.available() == ["gl", "rust-avx2", "rust", "reference"]


def test_auto_order_on_an_arm_machine(plugins: dict[str, Any]) -> None:
    # aarch64 (Apple Silicon, ARM servers): rust-avx512 is unavailable and
    # rust-neon, byte-identical to rust, comes before it (DESIGN.md 7.1).
    plugins["gl"] = FakeGPUBackend("gl", accelerated=False)
    plugins["rust-avx512"] = FakeBackend("rust-avx512", ok=False)
    plugins["rust-neon"] = FakeBackend("rust-neon")
    plugins["rust"] = FakeBackend("rust")
    assert pw.backends.get("auto").name == "rust-neon"
    assert registry._auto_order() == ["rust-neon", "rust", "gl", "reference"]
    assert pw.backends.available() == ["gl", "rust-neon", "rust", "reference"]


def test_auto_order_without_a_hardware_probe(plugins: dict[str, Any]) -> None:
    # a backend without hardware_accelerated() keeps its PRIORITY place
    plugins["gl"] = FakeBackend("gl")
    plugins["rust"] = FakeBackend("rust")
    assert registry._auto_order() == ["gl", "rust", "reference"]


def test_entry_points_are_discovered_and_auto_follows_priority(plugins: dict[str, Any]) -> None:
    plugins["rust"] = FakeBackend("rust")
    plugins["rust-avx512"] = lambda: FakeBackend("rust-avx512")  # a factory is called
    plugins["gl"] = FakeBackend("gl", ok=False)  # an unavailable one is skipped
    plugins["zz-custom"] = FakeBackend("zz-custom")
    assert pw.backends.available() == ["rust-avx512", "rust", "reference", "zz-custom"]
    assert pw.backends.get("auto").name == "rust-avx512"
    assert pw.backends.get("zz-custom").name == "zz-custom"
    with pytest.raises(pw.BackendUnavailableError, match="gl"):
        pw.backends.get("gl")


def test_broken_plugins_are_unavailable_not_fatal(plugins: dict[str, Any]) -> None:
    plugins["rust"] = ImportError("missing shared library")
    plugins["rust-amx"] = "not a backend"
    plugins["gl"] = FakeBackend("other-name")
    assert pw.backends.available() == ["reference"]
    for name in ("rust", "rust-amx", "gl"):
        with pytest.raises(pw.BackendUnavailableError, match=name):
            pw.backends.get(name)


def test_plugin_cannot_replace_reference(plugins: dict[str, Any]) -> None:
    plugins["reference"] = FakeBackend("reference")
    assert type(pw.backends.get("reference")).__name__ == "ReferenceBackend"


def test_unknown_names_raise(plugins: dict[str, Any]) -> None:
    with pytest.raises(pw.BackendUnavailableError, match="nope"):
        pw.backends.get("nope")
    for bad in (3, None, b"reference"):
        with pytest.raises(pw.ValidationError, match="backend"):
            pw.backends.get(bad)  # type: ignore


def test_env_override(plugins: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    plugins["rust"] = FakeBackend("rust")
    monkeypatch.setenv("PRAWN_BACKEND", "reference")
    assert pw.backends.get("auto").name == "reference"
    monkeypatch.setenv("PRAWN_BACKEND", "  ")  # blank means unset
    assert pw.backends.get("auto").name == "rust"
    monkeypatch.setenv("PRAWN_BACKEND", "gl")
    with pytest.raises(pw.BackendUnavailableError, match="PRAWN_BACKEND"):
        pw.backends.get("auto")
    # an explicit name is not affected by the override
    assert pw.backends.get("rust").name == "rust"


def test_backend_instances_pass_through(plugins: dict[str, Any]) -> None:
    fake = FakeBackend("mine")
    assert pw.backends.get(fake) is fake
    img = pw.render(pw.Canvas(2, 2).document, backend=fake)
    assert fake.calls == 1
    assert img.pixel(1, 1) == (255, 0, 0, 255)
    with pytest.raises(pw.BackendUnavailableError):
        pw.backends.get(FakeBackend("off", ok=False))


def test_render_picks_auto_backend(plugins: dict[str, Any]) -> None:
    fake = FakeBackend("rust")
    plugins["rust"] = fake
    pw.render(pw.Canvas(1, 1).document)
    assert fake.calls == 1
