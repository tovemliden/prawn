"""ctypes bindings: just the EGL and OpenGL entry points the backend uses.

Nothing here is imported at module load time of ``prawn_gl``: ``load()``
opens libEGL on first use and raises ``GLUnavailable`` (never anything
else) when the library, a display, a context or a required capability is
missing, so ``GLBackend.available()`` can report False cleanly.

Every OpenGL function is resolved through ``eglGetProcAddress`` (EGL 1.5 /
``EGL_KHR_get_all_proc_addresses`` return core functions too), so no
libGL/libOpenGL soname is hard-coded. Each function gets an explicit
prototype: a wrong argument type is a ctypes error, not a crash.
"""

import ctypes
import ctypes.util
import os
import sys
from collections.abc import Callable
from typing import Any

__all__ = ["GL", "EGLContext", "GLUnavailable", "load"]


class GLUnavailable(RuntimeError):
    """EGL/OpenGL cannot be used here (missing library, display, version or extension)."""


# --- types ---
c_enum = ctypes.c_uint
c_uint = ctypes.c_uint
c_int = ctypes.c_int
c_sizei = ctypes.c_int
c_sizeiptr = ctypes.c_ssize_t
c_intptr = ctypes.c_ssize_t
c_ptr = ctypes.c_void_p
c_double = ctypes.c_double
c_float = ctypes.c_float
c_char_p = ctypes.c_char_p

# --- EGL constants ---
EGL_SUCCESS = 0x3000
EGL_NONE = 0x3038
EGL_EXTENSIONS = 0x3055
EGL_VENDOR = 0x3053
EGL_OPENGL_API = 0x30A2
EGL_CONTEXT_MAJOR_VERSION = 0x3098
EGL_CONTEXT_MINOR_VERSION = 0x30FB
EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x1
EGL_PLATFORM_SURFACELESS_MESA = 0x31DD
EGL_PLATFORM_DEVICE_EXT = 0x313F
EGL_SURFACE_TYPE = 0x3033
EGL_PBUFFER_BIT = 0x0001
EGL_RENDERABLE_TYPE = 0x3040
EGL_OPENGL_BIT = 0x0008
EGL_WIDTH = 0x3057
EGL_HEIGHT = 0x3056
EGL_DRAW = 0x3059
EGL_READ = 0x305A

# --- GL constants ---
GL_NO_ERROR = 0
GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01
GL_VERSION = 0x1F02
GL_EXTENSIONS = 0x1F03
GL_NUM_EXTENSIONS = 0x821D
GL_MAJOR_VERSION = 0x821B
GL_MINOR_VERSION = 0x821C
GL_MAX_TEXTURE_SIZE = 0x0D33
GL_MAX_VIEWPORT_DIMS = 0x0D3A
GL_MAX_SHADER_STORAGE_BLOCK_SIZE = 0x90DE
GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS = 0x90D6
GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS = 0x90DA
GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS = 0x90DB
GL_MAX_COMPUTE_WORK_GROUP_COUNT = 0x91BE
GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT = 0x90DF
GL_VERTEX_SHADER = 0x8B31
GL_FRAGMENT_SHADER = 0x8B30
GL_COMPUTE_SHADER = 0x91B9
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_INFO_LOG_LENGTH = 0x8B84
GL_SHADER_STORAGE_BUFFER = 0x90D2
GL_COPY_READ_BUFFER = 0x8F36
GL_STREAM_DRAW = 0x88E0
GL_DYNAMIC_DRAW = 0x88E8
GL_DYNAMIC_READ = 0x88E9
GL_TEXTURE_2D = 0x0DE1
GL_RGBA8UI = 0x8D7C
GL_RGBA_INTEGER = 0x8D99
GL_UNSIGNED_BYTE = 0x1401
GL_UNSIGNED_INT = 0x1405
GL_INT = 0x1404
GL_RED_INTEGER = 0x8D94
GL_R32UI = 0x8236
GL_FRAMEBUFFER = 0x8D40
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_FRAMEBUFFER_COMPLETE = 0x8CD5
GL_COLOR = 0x1800
GL_TRIANGLE_STRIP = 0x0005
GL_UNPACK_ALIGNMENT = 0x0CF5
GL_PACK_ALIGNMENT = 0x0D05
GL_UNPACK_ROW_LENGTH = 0x0CF2
GL_UNPACK_SKIP_ROWS = 0x0CF3
GL_UNPACK_SKIP_PIXELS = 0x0CF4
GL_PACK_ROW_LENGTH = 0x0D02
GL_PACK_SKIP_ROWS = 0x0D03
GL_PACK_SKIP_PIXELS = 0x0D04
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_NEAREST = 0x2600
GL_DITHER = 0x0BD0
GL_BLEND = 0x0BE2
GL_DEPTH_TEST = 0x0B71
GL_SCISSOR_TEST = 0x0C11
GL_SHADER_STORAGE_BARRIER_BIT = 0x00002000
GL_BUFFER_UPDATE_BARRIER_BIT = 0x00000200
GL_FRAMEBUFFER_BARRIER_BIT = 0x00000400
GL_TEXTURE_FETCH_BARRIER_BIT = 0x00000008
GL_ALL_BARRIER_BITS = 0xFFFFFFFF

# name, return type, argument types
_GL_FUNCS: list[tuple[str, Any, tuple[Any, ...]]] = [
    ("glGetError", c_enum, ()),
    ("glGetString", c_char_p, (c_enum,)),
    ("glGetStringi", c_char_p, (c_enum, c_uint)),
    ("glGetIntegerv", None, (c_enum, c_ptr)),
    ("glGetIntegeri_v", None, (c_enum, c_uint, c_ptr)),
    ("glCreateShader", c_uint, (c_enum,)),
    ("glShaderSource", None, (c_uint, c_sizei, c_ptr, c_ptr)),
    ("glCompileShader", None, (c_uint,)),
    ("glGetShaderiv", None, (c_uint, c_enum, c_ptr)),
    ("glGetShaderInfoLog", None, (c_uint, c_sizei, c_ptr, c_ptr)),
    ("glDeleteShader", None, (c_uint,)),
    ("glCreateProgram", c_uint, ()),
    ("glAttachShader", None, (c_uint, c_uint)),
    ("glLinkProgram", None, (c_uint,)),
    ("glGetProgramiv", None, (c_uint, c_enum, c_ptr)),
    ("glGetProgramInfoLog", None, (c_uint, c_sizei, c_ptr, c_ptr)),
    ("glDeleteProgram", None, (c_uint,)),
    ("glUseProgram", None, (c_uint,)),
    ("glGetUniformLocation", c_int, (c_uint, c_char_p)),
    ("glUniform1i", None, (c_int, c_int)),
    ("glUniform1ui", None, (c_int, c_uint)),
    ("glUniform4i", None, (c_int, c_int, c_int, c_int, c_int)),
    ("glUniform1d", None, (c_int, c_double)),
    ("glUniform4d", None, (c_int, c_double, c_double, c_double, c_double)),
    ("glGenBuffers", None, (c_sizei, c_ptr)),
    ("glDeleteBuffers", None, (c_sizei, c_ptr)),
    ("glBindBuffer", None, (c_enum, c_uint)),
    ("glBufferData", None, (c_enum, c_sizeiptr, c_ptr, c_enum)),
    ("glBufferSubData", None, (c_enum, c_intptr, c_sizeiptr, c_ptr)),
    ("glGetBufferSubData", None, (c_enum, c_intptr, c_sizeiptr, c_ptr)),
    (
        "glClearBufferSubData",
        None,
        (c_enum, c_enum, c_intptr, c_sizeiptr, c_enum, c_enum, c_ptr),
    ),
    ("glBindBufferBase", None, (c_enum, c_uint, c_uint)),
    ("glBindBufferRange", None, (c_enum, c_uint, c_uint, c_intptr, c_sizeiptr)),
    ("glGenTextures", None, (c_sizei, c_ptr)),
    ("glDeleteTextures", None, (c_sizei, c_ptr)),
    ("glBindTexture", None, (c_enum, c_uint)),
    ("glActiveTexture", None, (c_enum,)),
    ("glTexStorage2D", None, (c_enum, c_sizei, c_enum, c_sizei, c_sizei)),
    ("glTexParameteri", None, (c_enum, c_enum, c_int)),
    (
        "glTexSubImage2D",
        None,
        (c_enum, c_int, c_int, c_int, c_sizei, c_sizei, c_enum, c_enum, c_ptr),
    ),
    ("glPixelStorei", None, (c_enum, c_int)),
    ("glGenFramebuffers", None, (c_sizei, c_ptr)),
    ("glDeleteFramebuffers", None, (c_sizei, c_ptr)),
    ("glBindFramebuffer", None, (c_enum, c_uint)),
    ("glFramebufferTexture2D", None, (c_enum, c_enum, c_enum, c_uint, c_int)),
    ("glCheckFramebufferStatus", c_enum, (c_enum,)),
    ("glClearBufferuiv", None, (c_enum, c_int, c_ptr)),
    ("glReadPixels", None, (c_int, c_int, c_sizei, c_sizei, c_enum, c_enum, c_ptr)),
    ("glViewport", None, (c_int, c_int, c_sizei, c_sizei)),
    ("glDisable", None, (c_enum,)),
    ("glGenVertexArrays", None, (c_sizei, c_ptr)),
    ("glDeleteVertexArrays", None, (c_sizei, c_ptr)),
    ("glBindVertexArray", None, (c_uint,)),
    ("glDrawArraysInstanced", None, (c_enum, c_int, c_sizei, c_sizei)),
    ("glDispatchCompute", None, (c_uint, c_uint, c_uint)),
    ("glMemoryBarrier", None, (ctypes.c_uint,)),
    ("glFinish", None, ()),
    ("glFlush", None, ()),
]


class GL:
    """The OpenGL functions, as attributes named like the C functions."""

    def __init__(self, get_proc: Callable[[bytes], int]) -> None:
        missing = []
        for name, restype, argtypes in _GL_FUNCS:
            addr = get_proc(name.encode())
            if not addr:
                missing.append(name)
                continue
            proto = ctypes.CFUNCTYPE(restype, *argtypes)
            setattr(self, name, proto(addr))
        if missing:
            raise GLUnavailable(f"OpenGL functions not found: {', '.join(missing)}")
        if os.environ.get("PRAWN_GL_DEBUG", "").strip() not in ("", "0"):
            self._check_every_call()

    def _check_every_call(self) -> None:
        """Debugging aid (PRAWN_GL_DEBUG=1): raise right after the call that sets a GL error."""
        get_error = self.glGetError
        for name, _, _ in _GL_FUNCS:
            if name == "glGetError":
                continue
            fn = getattr(self, name)

            def checked(*args: Any, _fn: Any = fn, _name: str = name) -> Any:
                result = _fn(*args)
                err = get_error()
                if err != GL_NO_ERROR:
                    raise RuntimeError(f"{_name}{args!r} set OpenGL error 0x{err:x}")
                return result

            setattr(self, name, checked)

    def __getattr__(self, name: str) -> Any:  # for type checkers: every gl* is a callable
        raise AttributeError(name)


def _egl_library() -> ctypes.CDLL:
    if not sys.platform.startswith(("linux", "freebsd", "openbsd", "netbsd", "dragonfly")):
        raise GLUnavailable(f"headless EGL is not supported on {sys.platform}")
    names = [os.environ.get("PRAWN_GL_LIBEGL", ""), "libEGL.so.1", ctypes.util.find_library("EGL")]
    errors = []
    for name in names:
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError as e:
            errors.append(str(e))
    raise GLUnavailable(f"libEGL not found ({'; '.join(errors) or 'no candidates'})")


class EGLContext:
    """A headless EGL display and an OpenGL 4.3+ core context (no window, no surface).

    Platforms, in order: ``EGL_MESA_platform_surfaceless``, then every
    device of ``EGL_EXT_platform_device``. A context is created without a
    config (``EGL_KHR_no_config_context``) and made current without a
    surface (``EGL_KHR_surfaceless_context``); without those, a 1x1
    pbuffer is used.
    """

    def __init__(self) -> None:
        egl = _egl_library()
        self._egl = egl
        egl.eglGetProcAddress.restype = c_ptr
        egl.eglGetProcAddress.argtypes = [c_char_p]
        egl.eglQueryString.restype = c_char_p
        egl.eglQueryString.argtypes = [c_ptr, c_int]
        egl.eglGetError.restype = c_int
        egl.eglGetError.argtypes = []
        egl.eglInitialize.restype = c_uint
        egl.eglInitialize.argtypes = [c_ptr, c_ptr, c_ptr]
        egl.eglTerminate.restype = c_uint
        egl.eglTerminate.argtypes = [c_ptr]
        egl.eglBindAPI.restype = c_uint
        egl.eglBindAPI.argtypes = [c_uint]
        egl.eglCreateContext.restype = c_ptr
        egl.eglCreateContext.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr]
        egl.eglDestroyContext.restype = c_uint
        egl.eglDestroyContext.argtypes = [c_ptr, c_ptr]
        egl.eglMakeCurrent.restype = c_uint
        egl.eglMakeCurrent.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr]
        egl.eglChooseConfig.restype = c_uint
        egl.eglChooseConfig.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_ptr]
        egl.eglCreatePbufferSurface.restype = c_ptr
        egl.eglCreatePbufferSurface.argtypes = [c_ptr, c_ptr, c_ptr]
        egl.eglQueryAPI.restype = c_uint
        egl.eglQueryAPI.argtypes = []
        egl.eglGetCurrentDisplay.restype = c_ptr
        egl.eglGetCurrentDisplay.argtypes = []
        egl.eglGetCurrentContext.restype = c_ptr
        egl.eglGetCurrentContext.argtypes = []
        egl.eglGetCurrentSurface.restype = c_ptr
        egl.eglGetCurrentSurface.argtypes = [c_int]
        self.display: int | None = None
        self.context: int | None = None
        self.surface: int | None = None
        self.description = ""
        client = egl.eglQueryString(None, EGL_EXTENSIONS) or b""
        client_ext = set(client.decode("ascii", "replace").split())
        if "EGL_EXT_platform_base" not in client_ext:
            raise GLUnavailable("EGL_EXT_platform_base is not supported")
        get_display = self._proc(
            "eglGetPlatformDisplayEXT", ctypes.CFUNCTYPE(c_ptr, c_enum, c_ptr, c_ptr)
        )
        candidates: list[tuple[str, int, int | None]] = []
        if "EGL_MESA_platform_surfaceless" in client_ext:
            candidates.append(("surfaceless", EGL_PLATFORM_SURFACELESS_MESA, None))
        if {"EGL_EXT_platform_device", "EGL_EXT_device_enumeration"} <= client_ext:
            query = self._proc("eglQueryDevicesEXT", ctypes.CFUNCTYPE(c_uint, c_int, c_ptr, c_ptr))
            devices = (c_ptr * 16)()
            count = c_int(0)
            if query(16, devices, ctypes.byref(count)):
                candidates.extend(
                    (f"device {k}", EGL_PLATFORM_DEVICE_EXT, devices[k])
                    for k in range(min(count.value, 16))
                    if devices[k]
                )
        errors: list[str] = []
        # eglBindAPI and the current context are the calling thread's (the
        # application's) state: put them back whatever happens here.
        saved = self.save_current()
        try:
            for label, platform, native in candidates:
                try:
                    self._open(get_display, platform, native)
                except GLUnavailable as e:
                    errors.append(f"{label}: {e}")
                    self.close()
                    continue
                self.description = label
                return
        finally:
            self.restore_current(saved)
        raise GLUnavailable(
            "no usable EGL display: " + ("; ".join(errors) or "no headless platform")
        )

    def _proc(self, name: str, proto: Any) -> Any:
        addr = self._egl.eglGetProcAddress(name.encode())
        if not addr:
            raise GLUnavailable(f"{name} is not available")
        return proto(addr)

    def get_proc(self, name: bytes) -> int:
        """The address of an EGL or GL function (0 if unknown)."""
        return self._egl.eglGetProcAddress(name) or 0

    def _open(self, get_display: Any, platform: int, native: int | None) -> None:
        egl = self._egl
        dpy = get_display(platform, native, None)
        if not dpy:
            raise GLUnavailable("eglGetPlatformDisplayEXT failed")
        major, minor = c_int(0), c_int(0)
        if not egl.eglInitialize(dpy, ctypes.byref(major), ctypes.byref(minor)):
            raise GLUnavailable(f"eglInitialize failed (0x{egl.eglGetError():x})")
        self.display = dpy
        ext = set((egl.eglQueryString(dpy, EGL_EXTENSIONS) or b"").decode().split())
        if not egl.eglBindAPI(EGL_OPENGL_API):
            raise GLUnavailable("desktop OpenGL is not supported by this EGL display")
        config = None
        if "EGL_KHR_no_config_context" not in ext or "EGL_KHR_surfaceless_context" not in ext:
            attrs = (c_int * 7)(
                EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE
            )
            configs = (c_ptr * 1)()
            n = c_int(0)
            if not egl.eglChooseConfig(dpy, attrs, configs, 1, ctypes.byref(n)) or n.value < 1:
                raise GLUnavailable("no pbuffer-capable EGL config")
            config = configs[0]
            pattrs = (c_int * 5)(EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE)
            surface = egl.eglCreatePbufferSurface(dpy, config, pattrs)
            if not surface:
                raise GLUnavailable("eglCreatePbufferSurface failed")
            self.surface = surface
        cattrs = (c_int * 7)(
            EGL_CONTEXT_MAJOR_VERSION,
            4,
            EGL_CONTEXT_MINOR_VERSION,
            3,
            EGL_CONTEXT_OPENGL_PROFILE_MASK,
            EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_NONE,
        )
        ctx = egl.eglCreateContext(dpy, config, None, cattrs)
        if not ctx:
            raise GLUnavailable(f"no OpenGL 4.3 core context (0x{egl.eglGetError():x})")
        self.context = ctx
        if not self.make_current():
            raise GLUnavailable(f"eglMakeCurrent failed (0x{egl.eglGetError():x})")
        self.release()

    def save_current(self) -> tuple[int | None, int | None, int | None, int | None, int]:
        """The calling thread's bound API and current EGL display, surfaces and context."""
        egl = self._egl
        return (
            egl.eglGetCurrentDisplay(),
            egl.eglGetCurrentSurface(EGL_DRAW),
            egl.eglGetCurrentSurface(EGL_READ),
            egl.eglGetCurrentContext(),
            egl.eglQueryAPI(),
        )

    def restore_current(
        self, saved: tuple[int | None, int | None, int | None, int | None, int]
    ) -> None:
        """Make ``saved`` (from ``save_current``) current again (best effort)."""
        egl = self._egl
        dpy, draw, read, ctx, api = saved
        if not (dpy and ctx and egl.eglMakeCurrent(dpy, draw, read, ctx)):
            self.release()
        if api:
            egl.eglBindAPI(api)

    def make_current(self) -> bool:
        """Bind the context to the calling thread."""
        s = self.surface
        return bool(self._egl.eglMakeCurrent(self.display, s, s, self.context))

    def release(self) -> None:
        """Unbind the context from the calling thread."""
        if self.display:
            self._egl.eglMakeCurrent(self.display, None, None, None)

    def close(self) -> None:
        """Destroy the context and terminate the display (best effort)."""
        egl = self._egl
        if self.display:
            egl.eglMakeCurrent(self.display, None, None, None)
            if self.context:
                egl.eglDestroyContext(self.display, self.context)
            egl.eglTerminate(self.display)
        self.display = self.context = self.surface = None


def load() -> tuple[EGLContext, GL]:
    """Open EGL, create a context and resolve the GL functions (raises GLUnavailable)."""
    try:
        ctx = EGLContext()
    except GLUnavailable:
        raise
    except Exception as e:  # ctypes/OS errors from a broken installation
        raise GLUnavailable(f"EGL initialization failed: {e}") from e
    try:
        gl = GL(ctx.get_proc)
    except Exception:
        ctx.close()
        raise
    return ctx, gl
