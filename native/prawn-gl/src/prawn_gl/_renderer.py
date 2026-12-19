"""The GL render pipeline: programs, buffers, layers, tiles (one instance per EGL context).

Not thread-safe by itself: ``prawn_gl`` serializes every use of a
``Renderer`` (and of its context) with one lock.
"""

import array
import ctypes
import math
import operator
from bisect import bisect_right
from itertools import accumulate, repeat
from typing import Any

from prawn.lower.displaylist import (
    Circles,
    DisplayList,
    DisplayListError,
    FillPolygons,
    LayerBegin,
    LayerEnd,
    Op,
    PaintColumn,
    Rects,
)
from prawn_gl import _gl as G
from prawn_gl import _shaders as S
from prawn_gl._gl import GL, GLUnavailable

__all__ = ["Renderer", "is_software_renderer"]

INT_MAX = 2**31 - 1
INT_MIN = -(2**31)
TILE_PIXELS: int = 1 << 24  # pixels per tile (an RGBA8 tile is 64 MiB)
MAX_BATCH: int = 1 << 20  # items per draw call of a batch op
MAX_CHUNK_VERTICES: int = 1 << 20  # vertices per polygon chunk (more only for one huge item)
# Kept between renders (the rest is freed at the end of each render, so one
# deep or huge render does not hold its memory for the life of the process):
KEEP_LAYERS: int = 2  # layer surfaces (besides the base)
KEEP_BUFFER_BYTES: int = 32 << 20  # storage buffers larger than this are freed
_REQUIRED_EXTENSIONS = ("GL_EXT_shader_framebuffer_fetch",)


# GL_RENDERER substrings of CPU rasterizers: Mesa's llvmpipe, softpipe and
# swrast (also under zink, as lavapipe/llvmpipe) and Windows' WARP.
_SOFTWARE = ("llvmpipe", "softpipe", "swrast", "software rasterizer", "lavapipe", "basic render")


def is_software_renderer(renderer: str) -> bool:
    """Whether a ``GL_RENDERER`` string names a CPU rasterizer (an empty one counts as such)."""
    name = renderer.casefold()
    return not name.strip() or any(s in name for s in _SOFTWARE)


def _rgba32(rgba: bytes | memoryview) -> int:
    return int.from_bytes(bytes(rgba[0:4]), "little")


class _Buffer:
    """A shader storage buffer that grows on demand (contents are not kept when it grows)."""

    __slots__ = ("capacity", "gl", "id")

    def __init__(self, gl: GL) -> None:
        self.gl = gl
        ids = (ctypes.c_uint * 1)()
        gl.glGenBuffers(1, ids)
        self.id = ids[0]
        self.capacity = 0

    def reserve(self, nbytes: int) -> None:
        if nbytes > self.capacity:
            # a multiple of 256 bytes: glClearBufferSubData needs whole R32UI texels,
            # and binding ranges stay aligned
            cap = -(-max(nbytes, self.capacity + self.capacity // 2, 1024) // 256) * 256
            gl = self.gl
            gl.glBindBuffer(G.GL_SHADER_STORAGE_BUFFER, self.id)
            gl.glBufferData(G.GL_SHADER_STORAGE_BUFFER, cap, None, G.GL_DYNAMIC_DRAW)
            self.capacity = cap

    def upload(self, data: bytes | bytearray | memoryview | array.array[Any]) -> int:
        """Replace the start of the buffer with ``data``; returns its size in bytes."""
        raw = data if isinstance(data, bytes | bytearray) else memoryview(data).cast("B")
        n = len(raw)
        self.reserve(n)
        if n:
            src = bytes(raw) if not isinstance(raw, bytes) else raw
            gl = self.gl
            gl.glBindBuffer(G.GL_SHADER_STORAGE_BUFFER, self.id)
            gl.glBufferSubData(G.GL_SHADER_STORAGE_BUFFER, 0, n, src)
        return n

    def zero(self, nbytes: int) -> None:
        self.reserve(nbytes)
        if nbytes:
            gl = self.gl
            gl.glBindBuffer(G.GL_SHADER_STORAGE_BUFFER, self.id)
            gl.glClearBufferSubData(
                G.GL_SHADER_STORAGE_BUFFER,
                G.GL_R32UI,
                0,
                -(-nbytes // 4) * 4,
                G.GL_RED_INTEGER,
                G.GL_UNSIGNED_INT,
                None,
            )

    def read(self, typecode: str, count: int) -> array.array[Any]:
        out = array.array(typecode, bytes(count * array.array(typecode).itemsize))
        if count:
            gl = self.gl
            gl.glMemoryBarrier(G.GL_ALL_BARRIER_BITS)
            gl.glBindBuffer(G.GL_SHADER_STORAGE_BUFFER, self.id)
            addr, _ = out.buffer_info()
            gl.glGetBufferSubData(G.GL_SHADER_STORAGE_BUFFER, 0, count * out.itemsize, addr)
        return out

    def bind(self, index: int, nbytes: int) -> None:
        gl = self.gl
        if nbytes <= 0:
            self.reserve(16)
            nbytes = 16
        gl.glBindBufferRange(G.GL_SHADER_STORAGE_BUFFER, index, self.id, 0, nbytes)

    def delete(self) -> None:
        ids = (ctypes.c_uint * 1)(self.id)
        self.gl.glDeleteBuffers(1, ids)


class _Program:
    __slots__ = ("gl", "id", "locations")

    def __init__(self, gl: GL, sources: list[tuple[int, str]]) -> None:
        self.gl = gl
        self.locations: dict[str, int] = {}
        shaders = [_compile(gl, kind, src) for kind, src in sources]
        prog = gl.glCreateProgram()
        for sh in shaders:
            gl.glAttachShader(prog, sh)
        gl.glLinkProgram(prog)
        for sh in shaders:
            gl.glDeleteShader(sh)
        ok = ctypes.c_int(0)
        gl.glGetProgramiv(prog, G.GL_LINK_STATUS, ctypes.byref(ok))
        if not ok.value:
            log = _info_log(gl, prog, program=True)
            gl.glDeleteProgram(prog)
            raise GLUnavailable(f"shader program does not link: {log}")
        self.id = prog

    def use(self) -> None:
        self.gl.glUseProgram(self.id)

    def loc(self, name: str) -> int:
        loc = self.locations.get(name)
        if loc is None:
            loc = self.locations[name] = self.gl.glGetUniformLocation(self.id, name.encode())
        return loc

    def set_i(self, name: str, value: int) -> None:
        self.gl.glUniform1i(self.loc(name), value)

    def set_u(self, name: str, value: int) -> None:
        self.gl.glUniform1ui(self.loc(name), value)

    def set_d(self, name: str, value: float) -> None:
        self.gl.glUniform1d(self.loc(name), value)

    def set_i4(self, name: str, a: int, b: int, c: int, d: int) -> None:
        self.gl.glUniform4i(self.loc(name), a, b, c, d)

    def set_d4(self, name: str, a: float, b: float, c: float, d: float) -> None:
        self.gl.glUniform4d(self.loc(name), a, b, c, d)


def _info_log(gl: GL, obj: int, *, program: bool) -> str:
    n = ctypes.c_int(0)
    (gl.glGetProgramiv if program else gl.glGetShaderiv)(obj, G.GL_INFO_LOG_LENGTH, ctypes.byref(n))
    buf = ctypes.create_string_buffer(max(n.value, 1))
    (gl.glGetProgramInfoLog if program else gl.glGetShaderInfoLog)(obj, len(buf), None, buf)
    return buf.value.decode("utf-8", "replace").strip()


def _compile(gl: GL, kind: int, src: str) -> int:
    sh = gl.glCreateShader(kind)
    data = src.encode()
    strings = (ctypes.c_char_p * 1)(data)
    lengths = (ctypes.c_int * 1)(len(data))
    gl.glShaderSource(sh, 1, strings, lengths)
    gl.glCompileShader(sh)
    ok = ctypes.c_int(0)
    gl.glGetShaderiv(sh, G.GL_COMPILE_STATUS, ctypes.byref(ok))
    if not ok.value:
        log = _info_log(gl, sh, program=False)
        gl.glDeleteShader(sh)
        raise GLUnavailable(f"shader does not compile: {log}")
    return sh


def _get_int(gl: GL, pname: int) -> int:
    v = ctypes.c_int(0)
    gl.glGetIntegerv(pname, ctypes.byref(v))
    return v.value


class _Surface:
    """A tile-sized RGBA8UI texture with its framebuffer; allocated when first painted."""

    __slots__ = ("fbo", "ready", "tex")

    def __init__(self) -> None:
        self.tex = 0
        self.fbo = 0
        self.ready = False


class Renderer:
    """Programs and buffers of one context, and the render loop."""

    def __init__(self, gl: GL) -> None:
        self.gl = gl
        major = _get_int(gl, G.GL_MAJOR_VERSION)
        minor = _get_int(gl, G.GL_MINOR_VERSION)
        if (major, minor) < (4, 3):
            raise GLUnavailable(f"OpenGL {major}.{minor} is older than 4.3")
        n = _get_int(gl, G.GL_NUM_EXTENSIONS)
        exts = {(gl.glGetStringi(G.GL_EXTENSIONS, i) or b"").decode() for i in range(n)}
        missing = [e for e in _REQUIRED_EXTENSIONS if e not in exts]
        if missing:
            raise GLUnavailable(f"missing OpenGL extensions: {', '.join(missing)}")
        limits = {
            "GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS": (0x90DD, 15),
            "GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS": (G.GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS, 6),
            "GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS": (G.GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, 4),
            "GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS": (G.GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, 15),
        }
        for label, (pname, need) in limits.items():
            have = _get_int(gl, pname)
            if have < need:
                raise GLUnavailable(f"{label} is {have}, need {need}")
        self.max_buffer = min(_get_int(gl, G.GL_MAX_SHADER_STORAGE_BLOCK_SIZE), 1 << 28)
        if self.max_buffer < 1 << 24:
            raise GLUnavailable(f"shader storage blocks are limited to {self.max_buffer} bytes")
        dims = (ctypes.c_int * 2)()
        gl.glGetIntegerv(G.GL_MAX_VIEWPORT_DIMS, dims)
        self.max_size = min(_get_int(gl, G.GL_MAX_TEXTURE_SIZE), dims[0], dims[1], 16384)
        self.version = (gl.glGetString(G.GL_VERSION) or b"").decode()
        self.renderer_name = (gl.glGetString(G.GL_RENDERER) or b"").decode()
        vs, fs, cs = G.GL_VERTEX_SHADER, G.GL_FRAGMENT_SHADER, G.GL_COMPUTE_SHADER
        self.circle = _Program(gl, [(vs, S.CIRCLE_VS), (fs, S.CIRCLE_FS)])
        self.rect = _Program(gl, [(vs, S.RECT_VS), (fs, S.RECT_FS)])
        self.layer = _Program(gl, [(vs, S.LAYER_VS), (fs, S.LAYER_FS)])
        self.cover = _Program(gl, [(vs, S.COVER_VS), (fs, S.COVER_FS)])
        self.poly = [
            _Program(
                gl,
                [
                    (
                        cs,
                        S.POLY_CS.replace(
                            "#version 430 core", f"#version 430 core\n#define PASS {p}", 1
                        ),
                    )
                ],
            )
            for p in range(5)
        ]
        vao = (ctypes.c_uint * 1)()
        gl.glGenVertexArrays(1, vao)
        self.vao = vao[0]
        self.buffers: dict[str, _Buffer] = {}
        self.surfaces: list[_Surface] = []
        self.tile_size = (0, 0)
        # per-render state
        self.tile = (0, 0, 1, 1)
        self.width = 1
        self.aa = 1
        self.stack: list[_Surface] = []
        self.opacities: list[float] = []
        self.bound: _Surface | None = None
        err = gl.glGetError()
        if err != G.GL_NO_ERROR:
            raise GLUnavailable(f"OpenGL error 0x{err:x} during setup")

    # --- helpers ---

    def buf(self, name: str) -> _Buffer:
        b = self.buffers.get(name)
        if b is None:
            b = self.buffers[name] = _Buffer(self.gl)
        return b

    def _free_surface(self, s: _Surface) -> None:
        if s.tex:
            gl = self.gl
            gl.glDeleteFramebuffers(1, (ctypes.c_uint * 1)(s.fbo))
            gl.glDeleteTextures(1, (ctypes.c_uint * 1)(s.tex))
        s.tex = s.fbo = 0
        s.ready = False

    def _trim(self) -> None:
        """Free the layer surfaces and big buffers that only this render needed."""
        for s in self.surfaces[KEEP_LAYERS + 1 :]:
            self._free_surface(s)
        del self.surfaces[KEEP_LAYERS + 1 :]
        for name, b in list(self.buffers.items()):
            if b.capacity > KEEP_BUFFER_BYTES:
                b.delete()
                del self.buffers[name]

    def _surface_for(self, depth: int) -> _Surface:
        while len(self.surfaces) <= depth:
            self.surfaces.append(_Surface())
        return self.surfaces[depth]

    def _alloc_surfaces(self, tw: int, th: int) -> None:
        if self.tile_size == (tw, th):
            return
        for s in self.surfaces:
            self._free_surface(s)
        self.tile_size = (tw, th)

    def _materialize(self, s: _Surface) -> None:
        gl = self.gl
        if not s.tex:
            tw, th = self.tile_size
            ids = (ctypes.c_uint * 1)()
            gl.glGenTextures(1, ids)
            s.tex = ids[0]
            gl.glBindTexture(G.GL_TEXTURE_2D, s.tex)
            gl.glTexStorage2D(G.GL_TEXTURE_2D, 1, G.GL_RGBA8UI, tw, th)
            gl.glTexParameteri(G.GL_TEXTURE_2D, G.GL_TEXTURE_MIN_FILTER, G.GL_NEAREST)
            gl.glTexParameteri(G.GL_TEXTURE_2D, G.GL_TEXTURE_MAG_FILTER, G.GL_NEAREST)
            gl.glGenFramebuffers(1, ids)
            s.fbo = ids[0]
            gl.glBindFramebuffer(G.GL_FRAMEBUFFER, s.fbo)
            gl.glFramebufferTexture2D(
                G.GL_FRAMEBUFFER, G.GL_COLOR_ATTACHMENT0, G.GL_TEXTURE_2D, s.tex, 0
            )
            status = gl.glCheckFramebufferStatus(G.GL_FRAMEBUFFER)
            if status != G.GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError(f"prawn-gl: framebuffer incomplete (0x{status:x})")
        if not s.ready:
            gl.glBindFramebuffer(G.GL_FRAMEBUFFER, s.fbo)
            zero = (ctypes.c_uint * 4)()
            gl.glClearBufferuiv(G.GL_COLOR, 0, zero)
            s.ready = True
        self.bound = None

    def _target(self) -> _Surface:
        """The surface paint ops draw on (the innermost layer), bound as the framebuffer."""
        s = self.stack[-1]
        if not s.ready:
            self._materialize(s)
        if self.bound is not s:
            gl = self.gl
            gl.glBindFramebuffer(G.GL_FRAMEBUFFER, s.fbo)
            gl.glViewport(0, 0, self.tile[2], self.tile[3])
            self.bound = s
        return s

    def _common(self, prog: _Program) -> None:
        prog.use()
        ox, oy, tw, th = self.tile
        prog.set_i4("u_tile", ox, oy, tw, th)
        prog.set_i("u_width", self.width)
        prog.set_i("u_aa", self.aa)

    def _dispatch(self, prog: _Program, n: int) -> None:
        if n <= 0:
            return
        groups = -(-n // 64)
        gx = min(groups, 65535)
        gy = -(-groups // gx)
        prog.use()
        prog.set_u("u_n", n)
        prog.set_u("u_stride", gx * 64)
        gl = self.gl
        gl.glDispatchCompute(gx, gy, 1)
        gl.glMemoryBarrier(G.GL_ALL_BARRIER_BITS)

    def _check(self, what: str) -> None:
        err = self.gl.glGetError()
        if err != G.GL_NO_ERROR:
            raise RuntimeError(f"prawn-gl: OpenGL error 0x{err:x} in {what}")

    # --- the render loop ---

    def render(
        self,
        dl: DisplayList,
        ops: list[Op],
        target_ptr: int,
        width: int,
        height: int,
        antialias: bool,
    ) -> None:
        gl = self.gl
        gl.glBindVertexArray(self.vao)
        for cap in (G.GL_BLEND, G.GL_DEPTH_TEST, G.GL_SCISSOR_TEST, G.GL_DITHER):
            gl.glDisable(cap)
        self.width = width
        self.aa = 1 if antialias else 0
        tw = min(width, self.max_size)
        th = max(1, min(height, self.max_size, TILE_PIXELS // tw))
        self._alloc_surfaces(tw, th)
        gl.glPixelStorei(G.GL_UNPACK_ALIGNMENT, 1)
        gl.glPixelStorei(G.GL_PACK_ALIGNMENT, 1)
        gl.glPixelStorei(G.GL_UNPACK_ROW_LENGTH, width)
        gl.glPixelStorei(G.GL_PACK_ROW_LENGTH, width)
        try:
            for oy in range(0, height, th):
                for ox in range(0, width, tw):
                    self._render_tile(
                        dl,
                        ops,
                        target_ptr,
                        width,
                        ox,
                        oy,
                        min(tw, width - ox),
                        min(th, height - oy),
                    )
        finally:
            gl.glPixelStorei(G.GL_UNPACK_ROW_LENGTH, 0)
            gl.glPixelStorei(G.GL_PACK_ROW_LENGTH, 0)
            self.stack.clear()
            self.opacities.clear()
            self.bound = None
            self._trim()
        err = gl.glGetError()
        if err != G.GL_NO_ERROR:
            raise RuntimeError(f"prawn-gl: OpenGL error 0x{err:x}")

    def _render_tile(
        self,
        dl: DisplayList,
        ops: list[Op],
        target_ptr: int,
        width: int,
        ox: int,
        oy: int,
        tw: int,
        th: int,
    ) -> None:
        gl = self.gl
        self.tile = (ox, oy, tw, th)
        base = self._surface_for(0)
        self._materialize(base)
        # the full-size texture may be larger than an edge tile: only [0, tw) x [0, th) is used
        offset = 4 * (oy * width + ox)
        bg = dl.background
        # An opaque background that covers the whole tile (coverage 1 on every pixel
        # of [0, floor(w)) x [0, floor(h)), antialiased or not) replaces the target
        # there: clear to it instead of uploading the target and blending.
        opaque = (
            bg is not None
            and bg.a == 255
            and ox + tw <= math.floor(dl.width)
            and oy + th <= math.floor(dl.height)
        )
        if opaque and bg is not None:
            gl.glBindFramebuffer(G.GL_FRAMEBUFFER, base.fbo)
            color = (ctypes.c_uint * 4)(bg.r, bg.g, bg.b, bg.a)
            gl.glClearBufferuiv(G.GL_COLOR, 0, color)
            self.bound = None
            self._check("clearing to the background")
        else:
            gl.glBindTexture(G.GL_TEXTURE_2D, base.tex)
            gl.glTexSubImage2D(
                G.GL_TEXTURE_2D,
                0,
                0,
                0,
                tw,
                th,
                G.GL_RGBA_INTEGER,
                G.GL_UNSIGNED_BYTE,
                target_ptr + offset,
            )
            self._check("uploading the target")
        self.stack = [base]
        self.opacities = []
        if bg is not None and not opaque:
            self._background(bg.r, bg.g, bg.b, bg.a, dl.width, dl.height)
            self._check("the background")
        for op in ops:
            if isinstance(op, FillPolygons):
                self._fill_polygons(op)
            elif isinstance(op, Circles):
                self._circles(op)
            elif isinstance(op, Rects):
                self._rects(op)
            elif isinstance(op, LayerBegin):
                s = self._surface_for(len(self.stack))
                s.ready = False
                self.stack.append(s)
                self.opacities.append(op.opacity)
            elif isinstance(op, LayerEnd):
                self._layer_end()
            else:
                raise DisplayListError(f"the gl backend does not render {op.name} ops")
            self._check(op.name)
        self._target()
        gl.glReadPixels(0, 0, tw, th, G.GL_RGBA_INTEGER, G.GL_UNSIGNED_BYTE, target_ptr + offset)

    def _layer_end(self) -> None:
        layer = self.stack.pop()
        opacity = self.opacities.pop()
        if not layer.ready:
            return  # nothing was painted on it
        layer.ready = False
        self._target()
        gl = self.gl
        prog = self.layer
        self._common(prog)
        prog.set_d("u_opacity", opacity)
        prog.set_i("u_layer", 0)
        gl.glActiveTexture(0x84C0)  # GL_TEXTURE0
        gl.glBindTexture(G.GL_TEXTURE_2D, layer.tex)
        gl.glDrawArraysInstanced(G.GL_TRIANGLE_STRIP, 0, 4, 1)

    # --- batch ops ---

    def _paints(
        self,
        prog: _Program,
        fill: PaintColumn,
        stroke: PaintColumn,
        lo: int,
        hi: int,
        stroke_visible: bool,
    ) -> int:
        """Set the paint uniforms and color buffers; returns instances per item (0: nothing)."""
        for name, col, binding in (("fill", fill, 6), ("stroke", stroke, 7)):
            mode = col.mode
            prog.set_i(f"u_{name}_mode", mode)
            prog.set_u(f"u_{name}_color", _rgba32(col.rgba) if mode == 1 else 0)
            b = self.buf(f"{name}_colors")
            n = b.upload(col.rgba[4 * lo : 4 * hi]) if mode == 2 else 0
            b.bind(binding, n)
        has_fill = fill.mode != 0
        has_stroke = stroke.mode != 0 and stroke_visible
        parts = int(has_fill) + int(has_stroke)
        prog.set_i("u_parts", max(parts, 1))
        prog.set_i("u_first_part", 0 if has_fill else 1)
        return parts

    def _circles(self, op: Circles) -> None:
        n = len(op)
        if n == 0:
            return
        self._target()
        prog = self.circle
        self._common(prog)
        hw = op.stroke_width / 2
        prog.set_d("u_hw", hw)
        for lo in range(0, n, MAX_BATCH):
            hi = min(n, lo + MAX_BATCH)
            for k, col in enumerate((op.cx, op.cy, op.r)):
                b = self.buf(f"col{k}")
                b.bind(k, b.upload(col[lo:hi]))
            parts = self._paints(prog, op.fill, op.stroke, lo, hi, hw > 0.0)
            if parts:
                self.gl.glDrawArraysInstanced(G.GL_TRIANGLE_STRIP, 0, 4, parts * (hi - lo))

    def _rects(self, op: Rects) -> None:
        n = len(op)
        if n == 0:
            return
        self._target()
        prog = self.rect
        self._common(prog)
        hx, hy = op.stroke_wx / 2, op.stroke_wy / 2
        prog.set_d("u_hx", hx)
        prog.set_d("u_hy", hy)
        prog.set_i("u_background", 0)
        for lo in range(0, n, MAX_BATCH):
            hi = min(n, lo + MAX_BATCH)
            for k, col in enumerate((op.x, op.y, op.w, op.h)):
                b = self.buf(f"col{k}")
                b.bind(k, b.upload(col[lo:hi]))
            parts = self._paints(prog, op.fill, op.stroke, lo, hi, hx > 0.0 or hy > 0.0)
            if parts:
                self.gl.glDrawArraysInstanced(G.GL_TRIANGLE_STRIP, 0, 4, parts * (hi - lo))

    def _background(self, r: int, g: int, b: int, a: int, w: float, h: float) -> None:
        if a == 0:
            return
        self._target()
        prog = self.rect
        self._common(prog)
        prog.set_i("u_background", 1)
        prog.set_d4("u_bg", 0.0, 0.0, w, h)
        prog.set_d("u_hx", 0.0)
        prog.set_d("u_hy", 0.0)
        prog.set_i("u_fill_mode", 1)
        prog.set_u("u_fill_color", r | g << 8 | b << 16 | a << 24)
        prog.set_i("u_stroke_mode", 0)
        prog.set_i("u_parts", 1)
        prog.set_i("u_first_part", 0)
        for k in range(4):
            self.buf(f"col{k}").bind(k, 0)
        for k in (6, 7):
            self.buf("fill_colors" if k == 6 else "stroke_colors").bind(k, 0)
        self.gl.glDrawArraysInstanced(G.GL_TRIANGLE_STRIP, 0, 4, 1)

    # --- polygons ---

    def _fill_polygons(self, op: FillPolygons) -> None:
        ni = len(op)
        if ni == 0:
            return
        istart = array.array("I", accumulate(op.item_contours, initial=0))
        cstart = array.array("I", accumulate(op.contour_counts, initial=0))
        info = array.array("I", bytes(8 * ni))
        info[0::2] = array.array("I", bytes(op.colors))
        info[1::2] = array.array("I", op.rules)
        ctx = (op, istart, cstart, info)
        oy, th = self.tile[1], self.tile[3]
        i0 = 0
        while i0 < ni:
            # items [i0, i1) with at most MAX_CHUNK_VERTICES vertices (at least one item)
            v0 = cstart[istart[i0]]
            k = bisect_right(cstart, v0 + MAX_CHUNK_VERTICES) - 1
            i1 = max(i0 + 1, min(ni, bisect_right(istart, k) - 1))
            self._poly_chunk(ctx, i0, i1, oy, oy + th)
            i0 = i1

    def _poly_chunk(
        self,
        ctx: tuple[FillPolygons, array.array[int], array.array[int], array.array[int]],
        i0: int,
        i1: int,
        rlo: int,
        rhi: int,
    ) -> None:
        op, istart, cstart, info = ctx
        k0, k1 = istart[i0], istart[i1]
        v0, v1 = cstart[k0], cstart[k1]
        nv = v1 - v0
        ni = i1 - i0
        if nv == 0:
            return
        limit = self.max_buffer
        if 8 * nv > limit:
            raise RuntimeError("prawn-gl: a polygon item has too many vertices for one buffer")
        buf = self.buf
        passes = self.poly
        for p in passes:
            self._common(p)
            p.set_u("u_v0", v0)
            p.set_u("u_k0", k0)
            p.set_u("u_nc", k1 - k0)
            p.set_u("u_ni", ni)
            p.set_i("u_rlo", rlo)
            p.set_i("u_rhi", rhi)
        buf("xy").bind(0, buf("xy").upload(op.xy[2 * v0 : 2 * v1]))
        buf("cstart").bind(1, buf("cstart").upload(cstart[k0 : k1 + 1]))
        buf("istart").bind(2, buf("istart").upload(istart[i0 : i1 + 1]))
        buf("info").bind(3, buf("info").upload(info[2 * i0 : 2 * i1]))
        yr = array.array("i", (INT_MAX, INT_MIN)) * ni
        buf("yrange").bind(4, buf("yrange").upload(yr))
        self._dispatch(passes[0], nv)
        yr = buf("yrange").read("i", 2 * ni)
        # rows per item, never more than the band (a guard; the shader keeps them inside)
        spans = map(operator.sub, yr[1::2], yr[0::2], strict=True)
        band = repeat(rhi - rlo, ni)
        rows = map(min, map(max, spans, repeat(0, ni), strict=True), band, strict=True)
        rbase = array.array("I", accumulate(rows, initial=0))
        nslots = rbase[-1]
        if nslots == 0:
            return
        if 16 * nslots > limit:
            self._split(ctx, i0, i1, rlo, rhi)
            return
        buf("rbase").bind(5, buf("rbase").upload(rbase))
        cnt = buf("cnt")
        cnt.zero(4 * nslots)
        cnt.bind(6, 4 * nslots)
        buf("xrange").bind(7, buf("xrange").upload(array.array("i", (INT_MAX, INT_MIN)) * nslots))
        buf("coff").reserve(4 * (nslots + 1))
        buf("coff").bind(10, 4 * (nslots + 1))
        buf("desc").reserve(16 * nslots)
        buf("desc").bind(14, 16 * nslots)
        self._dispatch(passes[1], nv)
        self._dispatch(passes[2], nslots)
        counts = cnt.read("I", nslots)
        widths = buf("coff").read("I", nslots)
        eoff = array.array("Q", accumulate(counts, initial=0))
        coff = array.array("Q", accumulate(widths, initial=0))
        total_e, total_c = eoff[-1], coff[-1]
        if (
            64 * total_e > limit
            or 16 * total_c > limit
            or 64 * total_e + 32 * nslots > limit
            or total_e >= 1 << 31
            or 2 * total_c >= 1 << 31
        ):
            self._split(ctx, i0, i1, rlo, rhi)
            return
        buf("eoff").bind(8, buf("eoff").upload(array.array("I", eoff)))
        buf("coff").bind(10, buf("coff").upload(array.array("I", coff)))
        cnt.zero(4 * nslots)
        cnt.bind(6, 4 * nslots)
        buf("rec").reserve(64 * total_e)
        buf("rec").bind(9, 64 * total_e)
        acc = buf("acc")
        acc.zero(16 * total_c)
        acc.bind(11, 16 * total_c)
        buf("cuts").reserve(64 * total_e + 32 * nslots)
        buf("cuts").bind(12, 64 * total_e + 32 * nslots)
        buf("pcs").reserve(32 * total_e)
        buf("pcs").bind(13, 32 * total_e)
        self._dispatch(passes[3], nv)
        self._dispatch(passes[4], nslots)
        self._target()
        prog = self.cover
        self._common(prog)
        self.gl.glDrawArraysInstanced(G.GL_TRIANGLE_STRIP, 0, 4, nslots)

    def _split(
        self,
        ctx: tuple[FillPolygons, array.array[int], array.array[int], array.array[int]],
        i0: int,
        i1: int,
        rlo: int,
        rhi: int,
    ) -> None:
        """Render a chunk that does not fit the buffers in halves (items, else rows)."""
        if i1 - i0 > 1:
            mid = (i0 + i1) // 2
            self._poly_chunk(ctx, i0, mid, rlo, rhi)
            self._poly_chunk(ctx, mid, i1, rlo, rhi)
        elif rhi - rlo > 1:
            mid = (rlo + rhi) // 2
            self._poly_chunk(ctx, i0, i1, rlo, mid)
            self._poly_chunk(ctx, i0, i1, mid, rhi)
        else:
            raise RuntimeError("prawn-gl: one pixel row of a polygon has too many edges")


def tile_count(width: int, height: int, max_size: int) -> int:
    """How many tiles a render of this size takes (for tests)."""
    tw = min(width, max_size)
    th = max(1, min(height, max_size, TILE_PIXELS // tw))
    return math.ceil(width / tw) * math.ceil(height / th)
