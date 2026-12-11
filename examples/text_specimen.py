"""Text specimen: Latin, Greek and Cyrillic in the bundled font.

Shows sizes, the ``anchor`` and ``baseline`` options (with guide lines),
``Font.measure`` boxes, and both SVG text modes: real ``<text>`` elements
and outlines. Run with ``uv run python examples/text_specimen.py``; writes
examples/out/text_specimen.png, text_specimen.svg and
text_specimen_outlines.svg.
"""

from pathlib import Path

import prawn as pw

OUT = Path(__file__).with_name("out")
W, H = 760, 620
FONT = pw.Font.default()  # Noto Sans, bundled (SIL Open Font License)

SAMPLES = [
    ("Latin", "The quick brown fox jumps over the lazy dog. Æsop's café, naïve façade."),
    ("Greek", "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία. Δt = 3.2 ms, λ = 589 nm"),
    ("Cyrillic", "Съешь же ещё этих мягких французских булок, да выпей чаю."),
]


def main() -> None:
    c = pw.Canvas(W, H, background="white")
    c.text(30, 48, f"{FONT.family} specimen", font=FONT, size=30, fill="#111")
    c.line(30, 62, W - 30, 62, stroke="#bbb", stroke_width=1)

    y = 100
    for script, sample in SAMPLES:
        c.text(30, y, script.upper(), size=10, fill="#c1121f")
        for size in (11, 15, 20):
            y += size + 8
            c.text(30, y, sample, font=FONT, size=size, fill="#222")
        y += 30

    # Anchors and baselines around a guide cross, with the measured ink box.
    y0 = y + 30
    c.line(30, y0, W - 30, y0, stroke="#9ad", stroke_width=0.75)
    for x, anchor in ((110, "start"), (380, "middle"), (650, "end")):
        c.line(x, y0 - 40, x, y0 + 20, stroke="#9ad", stroke_width=0.75)
        c.text(x, y0, "Шрифт Ωmega", font=FONT, size=20, anchor=anchor, fill="#222")
        c.text(x, y0 + 34, f'anchor="{anchor}"', size=11, anchor="middle", fill="#666")
    m = FONT.measure("Шрифт Ωmega", 20)
    if m.bbox is not None:  # None only for blank text
        box = m.bbox
        c.rect(110 + box.x0, y0 + box.y0, box.width, box.height,
               fill=None, stroke=pw.Stroke("#e76f51", width=0.75, dash=(3, 2)))  # fmt: skip

    y1 = y0 + 90
    c.line(30, y1, W - 30, y1, stroke="#9ad", stroke_width=0.75)
    baselines = ["alphabetic", "middle", "central", "hanging", "text-top", "text-bottom"]
    for i, baseline in enumerate(baselines):
        x = 40 + 120 * i
        c.text(x, y1, "Hxgή", font=FONT, size=26, baseline=baseline, fill="#222")
        c.text(x, y1 + 62, f'baseline="{baseline}"', size=10, fill="#666")

    OUT.mkdir(exist_ok=True)
    c.render().save_png(OUT / "text_specimen.png")
    (OUT / "text_specimen.svg").write_text(c.to_svg(), encoding="utf-8")
    (OUT / "text_specimen_outlines.svg").write_text(c.to_svg(text="outlines"), encoding="utf-8")


if __name__ == "__main__":
    main()
