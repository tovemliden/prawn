"""Raster output: ``Image``, PNG/PPM codecs, the backend protocol and registry, ``render``.

Internal package; the public names are re-exported from ``prawn`` (``Image``,
``render``) and ``prawn.backends``.
"""

from prawn.raster.backend import Backend
from prawn.raster.image import Image

__all__ = ["Backend", "Image"]
