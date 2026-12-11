"""The SVG transform attribute grammar (SVG 1.1, section 7.6)."""

import pytest

from prawn import Affine, Group, SvgParseError
from prawn.svg import parse


def t(value: str) -> Affine:
    doc = parse(f'<svg width="1" height="1"><g transform="{value}"/></svg>')
    node = doc.children[0]
    assert isinstance(node, Group)
    return node.transform


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", Affine()),
        ("  ", Affine()),
        ("matrix(1 2 3 4 5 6)", Affine(1, 2, 3, 4, 5, 6)),
        ("matrix(1,2,3,4,5,6)", Affine(1, 2, 3, 4, 5, 6)),
        ("matrix( 1 , 2,3 4 5-6 )", Affine(1, 2, 3, 4, 5, -6)),
        ("translate(5)", Affine.translate(5, 0)),
        ("translate(5 6)", Affine.translate(5, 6)),
        ("scale(2)", Affine.scale(2)),
        ("scale(2, 3)", Affine.scale(2, 3)),
        ("rotate(90)", Affine.rotate(90)),
        ("rotate(90 1 2)", Affine.rotate(90, (1, 2))),
        ("skewX(30)", Affine.skew_x(30)),
        ("skewY(-30)", Affine.skew_y(-30)),
        ("translate(1,2)scale(3)", Affine.translate(1, 2) @ Affine.scale(3)),
        ("translate(1,2), rotate(45)", Affine.translate(1, 2) @ Affine.rotate(45)),
        ("translate (1 2)", Affine.translate(1, 2)),
    ],
)
def test_transform_lists(value: str, expected: Affine) -> None:
    assert t(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "matrix(1 2 3 4 5)",
        "translate()",
        "translate(1 2 3)",
        "rotate(1 2)",
        "scale(1 2 3)",
        "skewX(90)",
        "skewX(1 2)",
        "foo(1)",
        "translate(1, 2",
        "translate(1 2),",
        ",translate(1 2)",
        "translate(1 2),,scale(2)",
        "translate(nan)",
        "translate(1e400)",
        "Translate(1)",
        "translate(1px)",
    ],
)
def test_bad_transforms(value: str) -> None:
    with pytest.raises(SvgParseError, match="transform"):
        t(value)
