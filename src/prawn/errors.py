"""prawn's exception hierarchy (docs/DESIGN.md, section 3).

``PrawnError`` is the base class. ``ValidationError`` is raised for any
invalid input to a model constructor and carries a ``path`` to the offending
value, for example ``Document.children[3].style.stroke.width``.
"""

__all__ = [
    "BackendUnavailableError",
    "ImageDecodeError",
    "PrawnError",
    "SvgParseError",
    "UnsupportedFeatureError",
    "ValidationError",
]


class PrawnError(Exception):
    """Base class for every error prawn raises on purpose."""


class ValidationError(PrawnError, ValueError):
    """Invalid input to a model object.

    ``path`` locates the bad value, rooted at the object being built
    (``"Stroke.width"``, ``"Document.children[3].r"``). ``message`` says what
    is wrong. ``str(err)`` is ``"<path>: <message>"``.
    """

    path: str
    message: str

    def __init__(self, message: str, path: str = "") -> None:
        super().__init__(message, path)
        self.message = message
        self.path = path

    def __str__(self) -> str:
        return f"{self.path}: {self.message}" if self.path else self.message


class SvgParseError(PrawnError, ValueError):
    """SVG text that is malformed or rejected by the hardened reader."""


class UnsupportedFeatureError(PrawnError):
    """Valid SVG that uses a feature outside prawn's subset (strict mode)."""


class BackendUnavailableError(PrawnError, RuntimeError):
    """The requested rendering backend is not installed or not usable here."""


class ImageDecodeError(PrawnError, ValueError):
    """An image file (PNG) that is malformed, unsupported, or over ``Limits``."""
