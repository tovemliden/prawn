"""Snapshot test for prawn's public API (docs/DESIGN.md, section 9.5).

The public API is every name in ``__all__`` of the modules listed in
PUBLIC_MODULES. Its shape (names, kinds, signatures, class members) is
recorded in public_api.txt. Any difference fails this test, so every API
change shows up in review. After a deliberate change, run:

    uv run pytest tests/api --update-api
"""

import difflib
import enum
import importlib
import inspect
import types
from annotationlib import Format
from collections.abc import Callable
from pathlib import Path

import pytest

PUBLIC_MODULES: tuple[str, ...] = ("prawn", "prawn.backends", "prawn.font", "prawn.svg")
MANIFEST = Path(__file__).with_name("public_api.txt")


def _signature(obj: Callable[..., object]) -> str:
    try:
        return str(inspect.signature(obj, annotation_format=Format.STRING))
    except TypeError, ValueError:
        return "(...)"


def _describe_class(qualname: str, cls: type) -> list[str]:
    bases = ", ".join(b.__qualname__ for b in cls.__bases__ if b is not object)
    lines = [f"class {qualname}({bases})"]
    if issubclass(cls, enum.Enum):
        lines += [f"    {m.name} = {m.value!r}" for m in cls]
        return lines
    for name, member in sorted(vars(cls).items()):
        if name.startswith("_") and name != "__init__":
            continue
        if isinstance(member, property):
            lines.append(f"    property {name}")
        elif isinstance(member, staticmethod):
            lines.append(f"    staticmethod {name}{_signature(member.__func__)}")
        elif isinstance(member, classmethod):
            lines.append(f"    classmethod {name}{_signature(member.__func__)}")
        elif callable(member):
            lines.append(f"    def {name}{_signature(member)}")
        else:
            lines.append(f"    attribute {name}: {type(member).__name__}")
    return lines


def _describe(qualname: str, obj: object) -> list[str]:
    if isinstance(obj, types.ModuleType):
        return [f"module {qualname}"]
    if isinstance(obj, type):
        return _describe_class(qualname, obj)
    if callable(obj):
        return [f"def {qualname}{_signature(obj)}"]
    # Constants: record the type, not the value (e.g. __version__ changes).
    return [f"{qualname}: {type(obj).__name__}"]


def build_manifest() -> str:
    lines: list[str] = []
    for modname in PUBLIC_MODULES:
        module = importlib.import_module(modname)
        public = getattr(module, "__all__", None)
        assert public is not None, f"{modname} must define __all__"
        assert len(set(public)) == len(public), f"{modname}.__all__ has duplicates"
        for name in sorted(public):
            lines += _describe(f"{modname}.{name}", getattr(module, name))
    return "\n".join(lines) + "\n"


def test_public_api_matches_manifest(request: pytest.FixtureRequest) -> None:
    actual = build_manifest()
    if request.config.getoption("--update-api"):
        MANIFEST.write_text(actual, encoding="utf-8", newline="\n")
        return
    expected = MANIFEST.read_text(encoding="utf-8") if MANIFEST.exists() else ""
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="public_api.txt (recorded)",
                tofile="current public API",
            )
        )
        pytest.fail(
            "Public API changed. If this is deliberate, run "
            "`uv run pytest tests/api --update-api` and commit the result.\n\n" + diff
        )


@pytest.mark.parametrize("modname", PUBLIC_MODULES)
def test_all_names_exist(modname: str) -> None:
    module = importlib.import_module(modname)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == []
