"""SVG in, PNG out: parse an SVG file (untrusted input), render it, save it.

Usage::

    uv run python examples/svg_to_png.py [input.svg] [output.png]

Without arguments it converts a small built-in SVG and writes
examples/out/svg_to_png.png, plus examples/out/svg_to_png.svg, the parsed
document written back by prawn (normalized: deterministic and lossless).
The reader is strict by default; ``parse(..., strict=False)`` drops
unsupported content with warnings instead of raising.
"""

import sys
import time
from pathlib import Path

import prawn as pw

OUT = Path(__file__).with_name("out")

BUILTIN = """\
<svg xmlns="http://www.w3.org/2000/svg" width="400" height="260" viewBox="0 0 200 130">
  <rect width="200" height="130" fill="#fdf6e3"/>
  <g transform="translate(100 65) rotate(-12)">
    <ellipse rx="70" ry="38" fill="#268bd2" fill-opacity="0.85"/>
    <path d="M -40 0 C -20 -40 20 40 40 0" fill="none" stroke="#fdf6e3" stroke-width="5"
          stroke-linecap="round"/>
  </g>
  <polygon points="20,115 35,90 50,115" fill="#dc322f"/>
  <circle cx="175" cy="25" r="14" fill="#b58900" stroke="#073642" stroke-width="2"/>
  <text x="100" y="122" font-family="sans-serif" font-size="11" text-anchor="middle"
        fill="#073642">parsed by prawn.svg</text>
</svg>
"""


def main(argv: list[str]) -> None:
    if len(argv) > 2:
        sys.exit(__doc__)
    source = Path(argv[0]).read_bytes() if argv else BUILTIN
    target = Path(argv[1]) if len(argv) > 1 else OUT / "svg_to_png.png"

    t0 = time.perf_counter()
    doc, warnings = pw.svg.parse_with_warnings(source)  # lenient: report what was dropped
    for w in warnings:
        print(f"warning: {w}")
    image = pw.render(doc)  # backend="auto": the fastest available backend
    print(f"{image.width}x{image.height} in {time.perf_counter() - t0:.2f} s -> {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    image.save_png(target)
    if not argv:
        (OUT / "svg_to_png.svg").write_text(pw.svg.to_svg(doc), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
