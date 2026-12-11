import pytest

import prawn
from prawn.errors import (
    BackendUnavailableError,
    PrawnError,
    SvgParseError,
    UnsupportedFeatureError,
    ValidationError,
)


@pytest.mark.parametrize(
    "cls", [ValidationError, SvgParseError, UnsupportedFeatureError, BackendUnavailableError]
)
def test_hierarchy(cls: type[Exception]) -> None:
    assert issubclass(cls, PrawnError)
    assert issubclass(PrawnError, Exception)


def test_validation_error_is_a_value_error() -> None:
    # DESIGN.md section 3: mismatched batch lengths raise ValueError.
    assert issubclass(ValidationError, ValueError)


def test_validation_error_carries_path_and_message() -> None:
    err = ValidationError("must be >= 0, got -1.0", "Document.children[3].style.stroke.width")
    assert err.path == "Document.children[3].style.stroke.width"
    assert err.message == "must be >= 0, got -1.0"
    assert str(err) == "Document.children[3].style.stroke.width: must be >= 0, got -1.0"


def test_validation_error_without_path() -> None:
    err = ValidationError("bad")
    assert err.path == ""
    assert str(err) == "bad"


def test_errors_are_exported() -> None:
    assert prawn.ValidationError is ValidationError
    assert prawn.PrawnError is PrawnError
    assert prawn.SvgParseError is SvgParseError
    assert prawn.UnsupportedFeatureError is UnsupportedFeatureError
    assert prawn.BackendUnavailableError is BackendUnavailableError
