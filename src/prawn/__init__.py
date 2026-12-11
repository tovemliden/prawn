"""prawn: high-speed 2D drawing of geometric primitives.

Everything importable from this module and listed in ``__all__`` is public
API. It is recorded in ``tests/api/public_api.txt`` and any change to it
must be deliberate (see docs/DESIGN.md, section 9.5).
"""

from importlib.metadata import version as _version

# The public submodules prawn.backends, prawn.font and prawn.svg are imported
# so that ``pw.svg.parse(...)`` works after a plain ``import prawn``. Importing
# prawn.font does not load the bundled font (that happens on first use).
from prawn import backends, font, svg
from prawn.canvas import Canvas
from prawn.color import Color
from prawn.errors import (
    BackendUnavailableError,
    ImageDecodeError,
    PrawnError,
    SvgParseError,
    UnsupportedFeatureError,
    ValidationError,
)
from prawn.font import Font, FontError
from prawn.geometry import Affine, BBox, Point
from prawn.limits import Limits
from prawn.model import (
    INHERIT,
    Circle,
    CircleBatch,
    Document,
    Ellipse,
    FillRule,
    Group,
    Inherit,
    Line,
    LineBatch,
    LineCap,
    LineJoin,
    Node,
    Paint,
    Path,
    PathShape,
    Polygon,
    Polyline,
    PolylineBatch,
    Rect,
    RectBatch,
    Segment,
    Stroke,
    Style,
    Text,
    TextAnchor,
    TextBaseline,
    TextBatch,
)
from prawn.raster.image import Image
from prawn.raster.render import render

__version__: str = _version("prawn")

__all__ = [
    "INHERIT",
    "Affine",
    "BBox",
    "BackendUnavailableError",
    "Canvas",
    "Circle",
    "CircleBatch",
    "Color",
    "Document",
    "Ellipse",
    "FillRule",
    "Font",
    "FontError",
    "Group",
    "Image",
    "ImageDecodeError",
    "Inherit",
    "Limits",
    "Line",
    "LineBatch",
    "LineCap",
    "LineJoin",
    "Node",
    "Paint",
    "Path",
    "PathShape",
    "Point",
    "Polygon",
    "Polyline",
    "PolylineBatch",
    "PrawnError",
    "Rect",
    "RectBatch",
    "Segment",
    "Stroke",
    "Style",
    "SvgParseError",
    "Text",
    "TextAnchor",
    "TextBaseline",
    "TextBatch",
    "UnsupportedFeatureError",
    "ValidationError",
    "__version__",
    "backends",
    "font",
    "render",
    "svg",
]
