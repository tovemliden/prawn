"""``prawn.render``: document -> Image through a backend (DESIGN.md 3, 6, 7)."""

import math

from prawn.errors import ValidationError
from prawn.lower import lower
from prawn.model.nodes import Document
from prawn.raster import registry
from prawn.raster.backend import Backend
from prawn.raster.image import Image, check_image_size

__all__ = ["render"]


def render(
    document: Document,
    *,
    backend: str | Backend = "auto",
    antialias: bool = True,
    tolerance: float = 0.1,
) -> Image:
    """Rasterize ``document`` to a new ``ceil(width)`` x ``ceil(height)`` Image.

    ``backend`` is a name from ``prawn.backends.available()``, ``"auto"``
    (the fastest available one, or ``$PRAWN_BACKEND``) or a backend object.
    It changes speed, not meaning. ``antialias=False`` gives every pixel
    coverage 0 or 1, sampled at its center. ``tolerance`` is the maximum
    distance in pixels between a curve and the polygon that approximates
    it. The image size is bounded by ``Limits.max_image_pixels``.
    """
    if not isinstance(document, Document):
        raise ValidationError(f"expected a Document, got {type(document).__name__}", "document")
    if not isinstance(antialias, bool):
        raise ValidationError(f"expected a bool, got {type(antialias).__name__}", "antialias")
    be = registry.get(backend)
    width = math.ceil(document.width)
    height = math.ceil(document.height)
    check_image_size(width, height, "document")
    display_list = lower(document, supported_ops=be.supported_ops, tolerance=tolerance)
    image = Image(width, height)
    be.render(display_list, image, antialias=antialias)
    return image
