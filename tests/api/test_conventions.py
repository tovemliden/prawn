"""Conventions of the public API (docs/DESIGN.md, sections 3 and 9.5).

Checks that hold for the whole public surface, not one module:

- every public name and every public member of a public class has a
  docstring;
- style arguments are keyword-only on every Canvas method;
- Canvas batch methods name their arguments after the batch node's fields.
"""

import enum
import importlib
import inspect
import types

import pytest

import prawn as pw

# Same as test_public_api.PUBLIC_MODULES (test modules cannot import siblings).
PUBLIC_MODULES = ("prawn", "prawn.backends", "prawn.font", "prawn.svg")

_STYLE_ARGS = {
    "fill",
    "stroke",
    "stroke_width",
    "opacity",
    "fill_rule",
    "fill_opacity",
    "stroke_opacity",
}


def _undocumented() -> list[str]:
    missing: list[str] = []
    for modname in PUBLIC_MODULES:
        module = importlib.import_module(modname)
        if not module.__doc__:
            missing.append(modname)
        for name in module.__all__:
            obj = getattr(module, name)
            qualname = f"{modname}.{name}"
            if isinstance(obj, types.ModuleType):
                continue
            if isinstance(obj, type):
                if not vars(obj).get("__doc__"):
                    missing.append(qualname)
                if issubclass(obj, enum.Enum):
                    continue
                for member_name, member in vars(obj).items():
                    if member_name.startswith("_"):
                        continue
                    if isinstance(member, (classmethod, staticmethod)):
                        member = member.__func__
                    if (isinstance(member, property) or callable(member)) and not member.__doc__:
                        missing.append(f"{qualname}.{member_name}")
            elif callable(obj) and not obj.__doc__:
                missing.append(qualname)
    return missing


def test_public_names_have_docstrings() -> None:
    assert _undocumented() == []


def _canvas_methods() -> list[tuple[str, inspect.Signature]]:
    return [
        (name, inspect.signature(member))
        for name, member in vars(pw.Canvas).items()
        if not name.startswith("_") and callable(member)
    ]


@pytest.mark.parametrize(("name", "sig"), _canvas_methods(), ids=lambda v: str(v)[:20])
def test_canvas_style_arguments_are_keyword_only(name: str, sig: inspect.Signature) -> None:
    for param in sig.parameters.values():
        if param.name in _STYLE_ARGS | {"background", "font", "size", "anchor", "baseline"}:
            assert param.kind is inspect.Parameter.KEYWORD_ONLY, f"{name}({param.name})"


@pytest.mark.parametrize(
    ("method", "node"),
    [
        ("circles", pw.CircleBatch),
        ("lines", pw.LineBatch),
        ("rects", pw.RectBatch),
        ("polylines", pw.PolylineBatch),
        ("texts", pw.TextBatch),
    ],
)
def test_canvas_batch_arguments_are_node_fields(method: str, node: type) -> None:
    params = inspect.signature(getattr(pw.Canvas, method)).parameters
    columns = [p.name for p in params.values() if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert columns[0] == "self"
    for column in columns[1:]:
        assert column in getattr(node, "__slots__", ()), (
            f"Canvas.{method}({column}) is not {node.__name__}.{column}"
        )
