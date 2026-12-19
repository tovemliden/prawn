"""Library adapters for bench/compare: each draws a scene (see scenes.py).

An adapter has a ``name``, the set of scene ``ops`` it can draw, an
``available()`` check (its imports), ``draw(scene)``, which is what gets
timed (canvas creation, every primitive, the finished pixel buffer in the
library's own format, starting from the scene's columns, as a caller's
NumPy or array data would be), and ``rgb(result)``, an (H, W, 3) uint8
NumPy array for the quality check (not timed).

The other libraries draw one primitive per Python call (their APIs have
no batches, except matplotlib's collections), so they pay a Python call
per item; prawn takes whole columns. Where a library cannot express an
op faithfully (no alpha in OpenCV, no polygon fill in the hand-written
moderngl shaders, Hershey stroke fonts in OpenCV), ``notes`` says so; an
adapter skips scenes with ops it lacks.

The competitor libraries are optional (``uv sync --group compare``); only
the prawn adapters work without them.
"""

import importlib.util
import os
from typing import Any

from scenes import Scene, ops_used

FONT = os.path.join(
    os.path.dirname(__file__), "..", "..", "src", "prawn", "font", "data", "NotoSans-Regular.ttf"
)
ALL_OPS = frozenset({"circles", "rects", "lines", "polylines", "polygons", "texts"})


def _has(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def _np():
    import numpy as np

    return np


def _f(col) -> list[Any]:
    return memoryview(col).tolist()


def _rgba(buf: bytes) -> list[tuple[int, int, int, int]]:
    return [(buf[i], buf[i + 1], buf[i + 2], buf[i + 3]) for i in range(0, len(buf), 4)]


def _runs(op: dict) -> list[tuple[list[float], list[float]]]:
    """The polylines or polygons of an op as (xs, ys) lists."""
    xs, ys, out, k = _f(op["x"]), _f(op["y"]), [], 0
    for c in op["counts"]:
        out.append((xs[k : k + c], ys[k : k + c]))
        k += c
    return out


class Adapter:
    name = "?"
    ops: frozenset[str] = ALL_OPS
    notes = ""
    modules: tuple[str, ...] = ()
    alpha = True  # blends translucent colors

    def available(self) -> bool:
        return _has(*self.modules)

    def can_draw(self, scene: Scene) -> bool:
        return ops_used(scene) <= self.ops and self.max_size >= scene["size"]

    max_size = 1 << 30

    def draw(self, scene: Scene) -> Any:
        raise NotImplementedError

    def rgb(self, result: Any):
        raise NotImplementedError


# ---------------------------------------------------------------- prawn
class Prawn(Adapter):
    """prawn through ``Canvas`` batch calls and ``render``."""

    def __init__(self, label: str, backend: Any = "auto", notes: str = "") -> None:
        self.name = f"prawn {label}"
        self.backend = backend
        self.notes = notes

    def available(self) -> bool:
        import prawn as pw

        be = self.backend
        if isinstance(be, str):
            return be == "auto" or be in pw.backends.available()
        return be.available()

    def draw(self, scene: Scene) -> Any:
        import prawn as pw

        size = scene["size"]
        c = pw.Canvas(size, size, background="white")
        for op in scene["ops"]:
            kind = op["op"]
            if kind == "circles":
                c.circles(op["cx"], op["cy"], op["r"], fill=op["rgba"], stroke="none")
            elif kind == "rects":
                c.rects(op["x"], op["y"], op["w"], op["h"], fill=op["rgba"], stroke="none")
            elif kind == "lines":
                c.lines(
                    op["x1"],
                    op["y1"],
                    op["x2"],
                    op["y2"],
                    stroke=op["rgba"],
                    stroke_width=op["width"],
                )
            elif kind == "polylines":
                c.polylines(
                    op["x"],
                    op["y"],
                    op["counts"],
                    fill="none",
                    stroke=op["rgba"],
                    stroke_width=op["width"],
                )
            elif kind == "polygons":
                c.polylines(op["x"], op["y"], op["counts"], fill=op["rgba"], stroke="none")
            elif kind == "texts":
                r, g, b, a = op["rgba"]
                c.texts(
                    op["x"],
                    op["y"],
                    op["strings"],
                    size=op["size"],
                    fill=f"#{r:02x}{g:02x}{b:02x}{a:02x}",
                    stroke="none",
                )
        return c.render(backend=self.backend)

    def rgb(self, result: Any):
        np = _np()
        a = np.frombuffer(result.data, np.uint8).reshape(result.height, result.width, 4)
        return a[:, :, :3].copy()  # opaque white background: premultiplied == straight


# ---------------------------------------------------------------- Skia
class Skia(Adapter):
    name = "skia-python"
    modules = ("skia", "numpy")
    notes = "strokes thinner than 1 px are drawn as 1 px lines at reduced alpha (Skia's rule)"

    def __init__(self) -> None:
        self._fonts: dict[float, Any] = {}

    def _font(self, size: float):
        import skia

        if size not in self._fonts:
            self._fonts[size] = skia.Font(skia.Typeface.MakeFromFile(FONT), size)
        return self._fonts[size]

    def draw(self, scene: Scene) -> Any:
        import skia

        size = scene["size"]
        surface = skia.Surface(size, size)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorWHITE)
        paint = skia.Paint(AntiAlias=True)
        for op in scene["ops"]:
            kind = op["op"]
            if kind == "texts":
                paint.setStyle(skia.Paint.kFill_Style)
                paint.setColor(skia.Color(*op["rgba"]))
                font = self._font(op["size"])
                for x, y, s in zip(_f(op["x"]), _f(op["y"]), op["strings"], strict=True):
                    canvas.drawString(s, x, y, font, paint)
                continue
            cols = _rgba(op["rgba"])
            if kind == "circles":
                paint.setStyle(skia.Paint.kFill_Style)
                for x, y, r, c in zip(_f(op["cx"]), _f(op["cy"]), _f(op["r"]), cols, strict=True):
                    paint.setColor(skia.Color(*c))
                    canvas.drawCircle(x, y, r, paint)
            elif kind == "rects":
                paint.setStyle(skia.Paint.kFill_Style)
                cols_ = zip(_f(op["x"]), _f(op["y"]), _f(op["w"]), _f(op["h"]), cols, strict=True)
                for x, y, w, h, c in cols_:
                    paint.setColor(skia.Color(*c))
                    canvas.drawRect(skia.Rect.MakeXYWH(x, y, w, h), paint)
            elif kind == "lines":
                paint.setStyle(skia.Paint.kStroke_Style)
                paint.setStrokeWidth(op["width"])
                p = (_f(op["x1"]), _f(op["y1"]), _f(op["x2"]), _f(op["y2"]), cols)
                for x1, y1, x2, y2, c in zip(*p, strict=True):
                    paint.setColor(skia.Color(*c))
                    canvas.drawLine(x1, y1, x2, y2, paint)
            elif kind in ("polylines", "polygons"):
                stroke = kind == "polylines"
                paint.setStyle(skia.Paint.kStroke_Style if stroke else skia.Paint.kFill_Style)
                if stroke:
                    paint.setStrokeWidth(op["width"])
                for (xs, ys), c in zip(_runs(op), cols, strict=True):
                    path = skia.Path()
                    path.moveTo(xs[0], ys[0])
                    for x, y in zip(xs[1:], ys[1:], strict=True):
                        path.lineTo(x, y)
                    if not stroke:
                        path.close()
                    paint.setColor(skia.Color(*c))
                    canvas.drawPath(path, paint)
        return surface.makeImageSnapshot()

    def rgb(self, result: Any):
        import skia

        a = result.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
        return a[:, :, :3].copy()


# ---------------------------------------------------------------- Cairo
class Cairo(Adapter):
    name = "pycairo"
    modules = ("cairo", "numpy")
    notes = "text: cairo's toy font API, a system font via fontconfig (not the Noto Sans file)"

    def draw(self, scene: Scene) -> Any:
        import cairo

        size = scene["size"]
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
        ctx = cairo.Context(surf)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()
        for op in scene["ops"]:
            kind = op["op"]
            if kind == "texts":
                ctx.select_font_face("Noto Sans")
                ctx.set_font_size(op["size"])
                ctx.set_source_rgba(*(v / 255 for v in op["rgba"]))
                for x, y, s in zip(_f(op["x"]), _f(op["y"]), op["strings"], strict=True):
                    ctx.move_to(x, y)
                    ctx.show_text(s)
                continue
            cols = [tuple(v / 255 for v in c) for c in _rgba(op["rgba"])]
            if kind == "circles":
                for x, y, r, c in zip(_f(op["cx"]), _f(op["cy"]), _f(op["r"]), cols, strict=True):
                    ctx.set_source_rgba(*c)
                    ctx.arc(x, y, r, 0, 6.283185307179586)
                    ctx.fill()
            elif kind == "rects":
                cols_ = zip(_f(op["x"]), _f(op["y"]), _f(op["w"]), _f(op["h"]), cols, strict=True)
                for x, y, w, h, c in cols_:
                    ctx.set_source_rgba(*c)
                    ctx.rectangle(x, y, w, h)
                    ctx.fill()
            elif kind == "lines":
                ctx.set_line_width(op["width"])
                p = (_f(op["x1"]), _f(op["y1"]), _f(op["x2"]), _f(op["y2"]), cols)
                for x1, y1, x2, y2, c in zip(*p, strict=True):
                    ctx.set_source_rgba(*c)
                    ctx.move_to(x1, y1)
                    ctx.line_to(x2, y2)
                    ctx.stroke()
            elif kind in ("polylines", "polygons"):
                ctx.set_line_width(op.get("width", 1.0))
                for (xs, ys), c in zip(_runs(op), cols, strict=True):
                    ctx.set_source_rgba(*c)
                    ctx.move_to(xs[0], ys[0])
                    for x, y in zip(xs[1:], ys[1:], strict=True):
                        ctx.line_to(x, y)
                    if kind == "polygons":
                        ctx.close_path()
                        ctx.fill()
                    else:
                        ctx.stroke()
        surf.flush()
        return surf

    def rgb(self, result: Any):
        np = _np()
        h, w = result.get_height(), result.get_width()
        a = np.ndarray((h, w, 4), np.uint8, result.get_data(), strides=(result.get_stride(), 4, 1))
        return a[:, :, [2, 1, 0]].copy()  # BGRA in memory (little endian)


# ---------------------------------------------------------------- OpenCV
class OpenCV(Adapter):
    name = "OpenCV (LINE_AA)"
    modules = ("cv2", "numpy")
    notes = "no alpha blending (colors drawn opaque); text in Hershey stroke fonts"
    alpha = False
    S = 16  # 4 fractional bits (shift=4) for sub-pixel coordinates

    def _i(self, col) -> list[int]:
        np = _np()
        return np.rint(np.frombuffer(col, np.float64) * self.S).astype(np.int32).tolist()

    def draw(self, scene: Scene) -> Any:
        import cv2

        np = _np()
        size = scene["size"]
        img = np.full((size, size, 3), 255, np.uint8)
        aa = cv2.LINE_AA
        for op in scene["ops"]:
            kind = op["op"]
            if kind == "texts":
                color = tuple(int(v) for v in op["rgba"][2::-1])
                scale = op["size"] / 30.0
                for x, y, s in zip(_f(op["x"]), _f(op["y"]), op["strings"], strict=True):
                    cv2.putText(
                        img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, aa
                    )
                continue
            cols = [c[2::-1] for c in _rgba(op["rgba"])]  # BGR
            if kind == "circles":
                p = (self._i(op["cx"]), self._i(op["cy"]), self._i(op["r"]), cols)
                for x, y, r, c in zip(*p, strict=True):
                    cv2.circle(img, (x, y), r, c, -1, aa, 4)
            elif kind == "rects":
                x, y = np.frombuffer(op["x"]), np.frombuffer(op["y"])
                x2, y2 = x + np.frombuffer(op["w"]), y + np.frombuffer(op["h"])
                p = [np.rint(v * self.S).astype(np.int32).tolist() for v in (x, y, x2, y2)]
                for x0, y0, x1, y1, c in zip(*p, cols, strict=True):
                    cv2.rectangle(img, (x0, y0), (x1, y1), c, -1, aa, 4)
            elif kind == "lines":
                t = max(1, round(op["width"]))
                p = (self._i(op["x1"]), self._i(op["y1"]), self._i(op["x2"]), self._i(op["y2"]))
                for x1, y1, x2, y2, c in zip(*p, cols, strict=True):
                    cv2.line(img, (x1, y1), (x2, y2), c, t, aa, 4)
            elif kind in ("polylines", "polygons"):
                xs = np.rint(np.frombuffer(op["x"]) * self.S).astype(np.int32)
                ys = np.rint(np.frombuffer(op["y"]) * self.S).astype(np.int32)
                pts = np.column_stack([xs, ys])
                k = 0
                t = max(1, round(op.get("width", 1.0)))
                for cnt, c in zip(op["counts"], cols, strict=True):
                    poly = pts[k : k + cnt].reshape(-1, 1, 2)
                    k += cnt
                    if kind == "polygons":
                        cv2.fillPoly(img, [poly], c, aa, 4)
                    else:
                        cv2.polylines(img, [poly], False, c, t, aa, 4)
        return img

    def rgb(self, result: Any):
        return result[:, :, ::-1].copy()


# ---------------------------------------------------------------- Pillow
class Pillow(Adapter):
    modules = ("PIL", "numpy")

    def __init__(self, ss: int = 1) -> None:
        self.ss = ss
        self.name = "Pillow (no AA)" if ss == 1 else f"Pillow {ss}x supersampled"
        self.notes = "no anti-aliasing" if ss == 1 else f"drawn at {ss}x and box-filtered down"
        self.max_size = 1 << 30 if ss == 1 else 2048
        self._fonts: dict[float, Any] = {}

    def draw(self, scene: Scene) -> Any:
        from PIL import Image, ImageDraw, ImageFont

        ss, size = self.ss, scene["size"]
        img = Image.new("RGB", (size * ss, size * ss), "white")
        d = ImageDraw.Draw(img, "RGBA")
        for op in scene["ops"]:
            kind = op["op"]
            if kind == "texts":
                key = op["size"] * ss
                if key not in self._fonts:
                    self._fonts[key] = ImageFont.truetype(FONT, key)
                font, fill = self._fonts[key], tuple(op["rgba"])
                for x, y, s in zip(_f(op["x"]), _f(op["y"]), op["strings"], strict=True):
                    d.text((x * ss, y * ss), s, fill=fill, font=font, anchor="ls")
                continue
            cols = _rgba(op["rgba"])
            if kind == "circles":
                for x, y, r, c in zip(_f(op["cx"]), _f(op["cy"]), _f(op["r"]), cols, strict=True):
                    d.ellipse(((x - r) * ss, (y - r) * ss, (x + r) * ss, (y + r) * ss), fill=c)
            elif kind == "rects":
                cols_ = zip(_f(op["x"]), _f(op["y"]), _f(op["w"]), _f(op["h"]), cols, strict=True)
                for x, y, w, h, c in cols_:
                    d.rectangle((x * ss, y * ss, (x + w) * ss, (y + h) * ss), fill=c)
            elif kind == "lines":
                wd = max(1, round(op["width"] * ss))
                p = (_f(op["x1"]), _f(op["y1"]), _f(op["x2"]), _f(op["y2"]), cols)
                for x1, y1, x2, y2, c in zip(*p, strict=True):
                    d.line((x1 * ss, y1 * ss, x2 * ss, y2 * ss), fill=c, width=wd)
            elif kind in ("polylines", "polygons"):
                wd = max(1, round(op.get("width", 1.0) * ss))
                for (xs, ys), c in zip(_runs(op), cols, strict=True):
                    pts = [(x * ss, y * ss) for x, y in zip(xs, ys, strict=True)]
                    if kind == "polygons":
                        d.polygon(pts, fill=c)
                    else:
                        d.line(pts, fill=c, width=wd, joint="curve")
        if ss > 1:
            img = img.resize((size, size), Image.Resampling.BOX)
        return img

    def rgb(self, result: Any):
        return _np().asarray(result).copy()


# ---------------------------------------------------------------- aggdraw (AGG)
class AggDraw(Adapter):
    name = "aggdraw (AGG)"
    modules = ("aggdraw", "PIL", "numpy")

    def warm_up_text(self) -> None:
        """Draw one glyph, so aggdraw initializes its FreeType before Skia (see ``adapters``)."""
        import aggdraw
        from PIL import Image

        d = aggdraw.Draw(Image.new("RGB", (8, 8), "white"))
        d.text((0, 0), "a", aggdraw.Font((0, 0, 0), FONT, 8))
        d.flush()

    def draw(self, scene: Scene) -> Any:
        import aggdraw
        from PIL import Image

        size = scene["size"]
        img = Image.new("RGB", (size, size), "white")
        d = aggdraw.Draw(img)
        for op in scene["ops"]:
            kind = op["op"]
            if kind == "texts":
                r, g, b, a = op["rgba"]
                font = aggdraw.Font((r, g, b), FONT, op["size"], a)
                for x, y, s in zip(_f(op["x"]), _f(op["y"]), op["strings"], strict=True):
                    d.text((x, y - op["size"]), s, font)
                continue
            cols = _rgba(op["rgba"])
            if kind == "circles":
                for x, y, r, c in zip(_f(op["cx"]), _f(op["cy"]), _f(op["r"]), cols, strict=True):
                    d.ellipse((x - r, y - r, x + r, y + r), aggdraw.Brush(c[:3], c[3]))
            elif kind == "rects":
                cols_ = zip(_f(op["x"]), _f(op["y"]), _f(op["w"]), _f(op["h"]), cols, strict=True)
                for x, y, w, h, c in cols_:
                    d.rectangle((x, y, x + w, y + h), aggdraw.Brush(c[:3], c[3]))
            elif kind == "lines":
                p = (_f(op["x1"]), _f(op["y1"]), _f(op["x2"]), _f(op["y2"]), cols)
                for x1, y1, x2, y2, c in zip(*p, strict=True):
                    d.line((x1, y1, x2, y2), aggdraw.Pen(c[:3], op["width"], c[3]))
            elif kind in ("polylines", "polygons"):
                for (xs, ys), c in zip(_runs(op), cols, strict=True):
                    pts = [v for xy in zip(xs, ys, strict=True) for v in xy]
                    if kind == "polygons":
                        d.polygon(pts, aggdraw.Brush(c[:3], c[3]))
                    else:
                        d.line(pts, aggdraw.Pen(c[:3], op["width"], c[3]))
        d.flush()
        return img

    def rgb(self, result: Any):
        return _np().asarray(result).copy()


# ---------------------------------------------------------------- matplotlib (Agg)
class Matplotlib(Adapter):
    name = "matplotlib (Agg)"
    modules = ("matplotlib", "numpy")
    notes = (
        "collections for shapes (batched), one ax.text per label; includes figure setup; "
        "snaps rectilinear edges to pixels (its default)"
    )

    def draw(self, scene: Scene) -> Any:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import EllipseCollection, LineCollection, PolyCollection

        np = _np()
        size = scene["size"]
        fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, size)
        ax.set_ylim(size, 0)
        ax.axis("off")
        pt = 72 / 100  # 1 px in points at 100 dpi
        for op in scene["ops"]:
            kind = op["op"]

            def col(k: str, op: dict = op):
                return np.frombuffer(op[k], np.float64)

            if kind == "texts":
                c = tuple(v / 255 for v in op["rgba"])
                for x, y, s in zip(_f(op["x"]), _f(op["y"]), op["strings"], strict=True):
                    ax.text(x, y, s, fontsize=op["size"] * pt, color=c, family="DejaVu Sans")
                continue
            colors = np.frombuffer(op["rgba"], np.uint8).reshape(-1, 4) / 255.0
            if kind == "circles":
                d = 2 * col("r")
                offsets = np.column_stack([col("cx"), col("cy")])
                ax.add_collection(
                    EllipseCollection(
                        d,
                        d,
                        np.zeros_like(d),
                        units="xy",
                        offsets=offsets,
                        offset_transform=ax.transData,
                        facecolors=colors,
                        edgecolors="none",
                    )
                )
            elif kind == "rects":
                x, y, w, h = col("x"), col("y"), col("w"), col("h")
                corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
                verts = np.stack([np.column_stack(p) for p in corners], axis=1)
                ax.add_collection(PolyCollection(verts, facecolors=colors, edgecolors="none"))
            elif kind == "lines":
                a = np.column_stack([col("x1"), col("y1")])
                b = np.column_stack([col("x2"), col("y2")])
                segs = np.stack([a, b], axis=1)
                ax.add_collection(
                    LineCollection(
                        segs, colors=colors, linewidths=op["width"] * pt, capstyle="butt"
                    )
                )
            elif kind in ("polylines", "polygons"):
                runs = [np.column_stack(r) for r in _runs(op)]
                if kind == "polygons":
                    ax.add_collection(PolyCollection(runs, facecolors=colors, edgecolors="none"))
                else:
                    ax.add_collection(
                        LineCollection(runs, colors=colors, linewidths=op["width"] * pt)
                    )
        canvas = fig.canvas  # Agg: has buffer_rgba
        canvas.draw()
        out = np.asarray(canvas.buffer_rgba()).copy()  # ty: ignore[missing-attribute]
        plt.close(fig)
        return out

    def rgb(self, result: Any):
        return result[:, :, :3].copy()


# ---------------------------------------------------------------- moderngl
VS = """
#version 330
in vec2 corner;
in vec4 shape;   // circles: cx cy r 0 | rects: x y w h | lines: x1 y1 x2 y2
in vec4 color;
in float width;
uniform int kind;
uniform vec2 size;
out vec4 v_shape; out vec4 v_color; out float v_width;
void main() {
    vec2 c; vec2 half_size;
    if (kind == 0) { c = shape.xy; half_size = vec2(shape.z + 1.0); }
    else if (kind == 1) { c = shape.xy + shape.zw * 0.5; half_size = shape.zw * 0.5 + 1.0; }
    else { c = (shape.xy + shape.zw) * 0.5;
           half_size = abs(shape.zw - shape.xy) * 0.5 + width + 1.0; }
    vec2 p = c + corner * half_size;
    v_shape = shape; v_color = color; v_width = width;
    gl_Position = vec4(p.x / size.x * 2.0 - 1.0, 1.0 - p.y / size.y * 2.0, 0.0, 1.0);
}
"""
FS = """
#version 330
in vec4 v_shape; in vec4 v_color; in float v_width;
uniform int kind;
uniform vec2 size;
out vec4 frag;
void main() {
    float cov;
    vec2 q = gl_FragCoord.xy; q.y = size.y - q.y;
    if (kind == 0) {
        cov = clamp(v_shape.z - distance(q, v_shape.xy) + 0.5, 0.0, 1.0);
    } else if (kind == 1) {
        vec2 lo = v_shape.xy, hi = v_shape.xy + v_shape.zw;
        vec2 ov = clamp(min(q + 0.5, hi) - max(q - 0.5, lo), 0.0, 1.0);
        cov = ov.x * ov.y;
    } else {
        vec2 a = v_shape.xy, b = v_shape.zw, d = b - a;
        float t = clamp(dot(q - a, d) / max(dot(d, d), 1e-9), 0.0, 1.0);
        cov = clamp(v_width * 0.5 - distance(q, a + t * d) + 0.5, 0.0, 1.0);
    }
    if (cov <= 0.0) discard;
    frag = vec4(v_color.rgb, v_color.a * cov);
}
"""


class ModernGL(Adapter):
    name = "moderngl (own shaders)"
    modules = ("moderngl", "numpy")
    ops = frozenset({"circles", "rects", "lines", "polylines"})
    notes = (
        "hand-written instanced SDF shaders (approximate coverage); polylines as separate "
        "segments; no polygon fill or text; on this machine a software renderer (llvmpipe)"
    )

    def __init__(self) -> None:
        self._gl: dict[str, Any] = {}
        self._fbos: dict[int, Any] = {}

    def available(self) -> bool:
        if not super().available():
            return False
        try:
            self._ctx()
        except Exception:
            return False
        return True

    def _ctx(self):
        if not self._gl:
            import moderngl

            # (moderngl's stubs type **settings as dicts)
            ctx = moderngl.create_standalone_context(backend="egl")  # ty: ignore[invalid-argument-type]
            np = _np()
            self._gl["ctx"] = ctx
            self._gl["prog"] = ctx.program(vertex_shader=VS, fragment_shader=FS)
            self._gl["quad"] = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4"))
        return self._gl["ctx"]

    def draw(self, scene: Scene) -> Any:
        import moderngl

        np = _np()
        ctx = self._ctx()
        prog = self._gl["prog"]
        size = scene["size"]
        fbo = self._fbos.get(size)
        if fbo is None:
            fbo = self._fbos[size] = ctx.simple_framebuffer((size, size), components=4)
        fbo.use()
        fbo.clear(1, 1, 1, 1)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (
            moderngl.SRC_ALPHA,
            moderngl.ONE_MINUS_SRC_ALPHA,
            moderngl.ONE,
            moderngl.ONE_MINUS_SRC_ALPHA,
        )
        prog["size"] = (size, size)
        for op in scene["ops"]:
            kind = op["op"]

            def col(k: str, op: dict = op):
                return np.frombuffer(op[k], np.float64)

            colors = np.frombuffer(op["rgba"], np.uint8).reshape(-1, 4)
            width = op.get("width", 0.0)
            if kind == "circles":
                shape = np.column_stack([col("cx"), col("cy"), col("r"), np.zeros(len(colors))])
                code = 0
            elif kind == "rects":
                shape = np.column_stack([col("x"), col("y"), col("w"), col("h")])
                code = 1
            elif kind == "lines":
                shape = np.column_stack([col("x1"), col("y1"), col("x2"), col("y2")])
                code = 2
            else:  # polylines -> segments
                x, y = col("x"), col("y")
                counts = np.frombuffer(op["counts"], np.int32)
                ends = np.cumsum(counts)
                keep = np.ones(len(x) - 1, bool)
                keep[ends[:-1] - 1] = False  # no segment across polylines
                shape = np.column_stack([x[:-1], y[:-1], x[1:], y[1:]])[keep]
                colors = np.repeat(colors, counts - 1, axis=0)
                code = 2
            n = len(shape)
            inst = ctx.buffer(shape.astype("f4"))
            cbuf = ctx.buffer(np.ascontiguousarray(colors))
            wbuf = ctx.buffer(np.full(n, width, "f4"))
            vao = ctx.vertex_array(
                prog,
                [
                    (self._gl["quad"], "2f", "corner"),
                    (inst, "4f/i", "shape"),
                    (cbuf, "4f1/i", "color"),
                    (wbuf, "1f/i", "width"),
                ],
            )
            prog["kind"] = code
            vao.render(moderngl.TRIANGLE_STRIP, instances=n)
            vao.release(), inst.release(), cbuf.release(), wbuf.release()
        return np.frombuffer(fbo.read(components=4), np.uint8).reshape(size, size, 4)

    def rgb(self, result: Any):
        return result[::-1, :, :3].copy()


def adapters() -> list[Adapter]:
    """Every adapter, prawn's first (the first available prawn one is the quality reference)."""
    out: list[Adapter] = [Prawn("auto", "auto", "backend='auto' (best available, all cores)")]
    if _has("prawn_rs"):
        k = next((b for b in ("rust-avx512", "rust-avx2", "rust-neon") if _avail(b)), "rust")
        out.append(Prawn(f"{k} 1 thread", _single(k), "the same kernels on one thread"))
    out.append(Prawn("gl", "gl", "prawn-gl (here a software renderer)"))
    out.append(Prawn("reference", "reference", "pure Python"))
    agg = AggDraw()
    if agg.available():
        # skia-python and aggdraw each carry FreeType; a process in which
        # Skia draws text before aggdraw first does aborts at exit
        # ("munmap_chunk(): invalid pointer"), with or without prawn. Letting
        # aggdraw draw text first avoids it.
        agg.warm_up_text()
    out += [
        Skia(),
        Cairo(),
        OpenCV(),
        agg,
        Pillow(1),
        Pillow(4),
        Matplotlib(),
        ModernGL(),
    ]
    return out


def _avail(name: str) -> bool:
    import prawn as pw

    return name in pw.backends.available()


def _single(name: str):
    import prawn_rs

    cls = {
        "rust": prawn_rs.RustBackend,
        "rust-avx512": prawn_rs.RustAvx512Backend,
        "rust-avx2": getattr(prawn_rs, "RustAvx2Backend", None),
        "rust-neon": getattr(prawn_rs, "RustNeonBackend", None),
    }[name]
    return (cls or prawn_rs.RustBackend)(threads=1)
