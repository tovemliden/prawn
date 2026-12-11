"""Rendering backends (DESIGN.md 7).

``available()`` lists the backends that can run here; ``get(name)`` returns
one (``"auto"`` picks the fastest, honoring ``$PRAWN_BACKEND``). The pure
Python ``reference`` backend is always available; optional distributions
add more through the ``prawn.backends`` entry-point group.
"""

from prawn.backends.reference import ReferenceBackend
from prawn.raster.backend import Backend
from prawn.raster.registry import PRIORITY, available, get

__all__ = ["PRIORITY", "Backend", "ReferenceBackend", "available", "get"]
