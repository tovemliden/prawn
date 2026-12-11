"""The pure Python reference backend (DESIGN.md 7.2): clarity over speed.

It defines correct output: other backends are compared against it within
the conformance tolerance (DESIGN.md 9.2). Modules:

* ``scanline``: polygons (``FillPolygons``), sparse scanline with exact
  area coverage and S sub-scanlines per row at edge crossings;
* ``circle``: ``Circles``, with exact (analytic) pixel coverage;
* ``rect``: ``Rects``, exact axis-aligned area;
* ``composite``: surfaces, source-over span painting and layers, and the
  rounding rule;
* ``renderer``: walks the display list.

``Lines`` and ``Polylines`` are not native: lowering turns them into
``FillPolygons`` (DESIGN.md 5.1).
"""

from prawn.backends.reference.renderer import ReferenceBackend

__all__ = ["ReferenceBackend"]
