"""SVG I/O: serialize a Document to SVG text and parse SVG text back (DESIGN.md 4.5).

* ``to_svg(doc)`` writes deterministic SVG text.
* ``parse(data, strict=True)`` reads SVG text or bytes with a hardened
  reader and returns a validated ``Document``.
* ``parse_with_warnings(data)`` parses leniently and returns the Document
  together with a list of ``SvgWarning`` for everything it dropped.

``parse(to_svg(doc)) == doc`` holds for every valid document.
"""

from prawn.svg.reader import SvgWarning, parse, parse_with_warnings
from prawn.svg.writer import to_svg

__all__ = ["SvgWarning", "parse", "parse_with_warnings", "to_svg"]
