"""Path geometry: an immutable sequence of absolute SVG path segments.

Commands are ``M L H V C S Q T A Z`` (absolute only; the SVG reader converts
relative commands). Build paths with the fluent API::

    Path().move_to(0, 0).line_to(10, 0).cubic_to(1, 2, 3, 4, 5, 6).close()

Each call returns a new ``Path``; the receiver is unchanged. Building N
segments costs O(N) in total: paths that extend each other share one
append-only buffer, and a path is copied only when two paths branch off the
same prefix.
"""

import array
import threading
from collections.abc import Iterable, Iterator
from typing import NamedTuple, Self

from prawn._validate import describe, number, validating
from prawn.errors import ValidationError
from prawn.limits import Limits

__all__ = ["Path", "Segment"]

ARITY: dict[str, int] = {
    "M": 2,
    "L": 2,
    "H": 1,
    "V": 1,
    "C": 6,
    "S": 4,
    "Q": 4,
    "T": 2,
    "A": 7,
    "Z": 0,
}


class Segment(NamedTuple):
    """One path segment: an absolute command letter and its float arguments.

    ``A`` arguments are ``rx, ry, x_axis_rotation, large_arc, sweep, x, y``,
    with the flags stored as 0.0 or 1.0.
    """

    command: str
    args: tuple[float, ...]


class _Store:
    """Append-only backing buffer shared by paths that extend one another."""

    __slots__ = ("cmds", "coords", "lock")

    def __init__(self, cmds: bytearray, coords: array.array[float]) -> None:
        self.cmds = cmds
        self.coords = coords
        self.lock = threading.Lock()


def _check_args(cmd: str, args: tuple[object, ...], index: int) -> list[float]:
    """Validate one segment. Paths are relative to ``segments[index]``."""
    here = f"segments[{index}]"
    if cmd == "A":  # arc flags may be given as bools
        args = tuple(
            int(v) if isinstance(v, bool) and i in (3, 4) else v for i, v in enumerate(args)
        )
    out = [number(v, f"{here}.args[{i}]") for i, v in enumerate(args)]
    if cmd == "A":
        for i in (0, 1):
            if out[i] < 0:
                raise ValidationError(
                    f"arc radius must be >= 0, got {out[i]!r}", f"{here}.args[{i}]"
                )
        for i in (3, 4):
            if out[i] not in (0.0, 1.0):
                raise ValidationError(
                    f"arc flag must be 0 or 1, got {out[i]!r}", f"{here}.args[{i}]"
                )
    return out


class Path:
    """An immutable, validated sequence of path segments. Hashable; compares by value."""

    __slots__ = ("_n", "_nc", "_store")

    _store: _Store
    _n: int
    _nc: int

    def __init__(self, segments: Iterable[Segment | tuple[object, ...]] = ()) -> None:
        """Build a path from segments: ``Segment`` values or tuples ``(cmd, *args)``."""
        with validating("Path"):
            if isinstance(segments, (str, bytes)) or not isinstance(segments, Iterable):
                raise ValidationError(
                    f"expected an iterable of segments, got {describe(segments)}", "segments"
                )
            cmds = bytearray()
            coords: array.array[float] = array.array("d")
            limit = Limits.current().max_path_segments
            for i, seg in enumerate(segments):
                if i >= limit:
                    raise ValidationError(
                        f"path has more than max_path_segments={limit} segments", "segments"
                    )
                cmd, args = _split(seg, i)
                if i == 0 and cmd != "M":
                    raise ValidationError(
                        f"a path must start with M, got {cmd!r}", f"segments[{i}]"
                    )
                coords.extend(_check_args(cmd, args, i))
                cmds.append(ord(cmd))
        self._store = _Store(cmds, coords)
        self._n = len(cmds)
        self._nc = len(coords)

    @classmethod
    def _from(cls, store: _Store, n: int, nc: int) -> Self:
        p = cls.__new__(cls)
        p._store = store
        p._n = n
        p._nc = nc
        return p

    def _append(self, cmd: str, *args: object) -> Path:
        n = self._n
        with validating("Path"):
            if n == 0 and cmd != "M":
                raise ValidationError(f"a path must start with M, got {cmd!r}", f"segments[{n}]")
            limit = Limits.current().max_path_segments
            if n >= limit:
                raise ValidationError(
                    f"path has more than max_path_segments={limit} segments", "segments"
                )
            values = _check_args(cmd, args, n)
        store = self._store
        with store.lock:
            if len(store.cmds) == n:  # we are the tip: extend in place
                store.cmds.append(ord(cmd))
                store.coords.extend(values)
                return Path._from(store, n + 1, self._nc + len(values))
            cmds = store.cmds[:n]
            coords = store.coords[: self._nc]
        cmds.append(ord(cmd))
        coords.extend(values)
        return Path._from(_Store(cmds, coords), n + 1, len(coords))

    # --- builder ---

    def move_to(self, x: float, y: float) -> Path:
        """``M``: start a new subpath at (x, y)."""
        return self._append("M", x, y)

    def line_to(self, x: float, y: float) -> Path:
        """``L``: a straight line to (x, y)."""
        return self._append("L", x, y)

    def hline_to(self, x: float) -> Path:
        """``H``: a horizontal line to x."""
        return self._append("H", x)

    def vline_to(self, y: float) -> Path:
        """``V``: a vertical line to y."""
        return self._append("V", y)

    def cubic_to(self, x1: float, y1: float, x2: float, y2: float, x: float, y: float) -> Path:
        """``C``: a cubic Bézier to (x, y) with control points (x1, y1) and (x2, y2)."""
        return self._append("C", x1, y1, x2, y2, x, y)

    def smooth_cubic_to(self, x2: float, y2: float, x: float, y: float) -> Path:
        """``S``: a cubic Bézier whose first control point mirrors the previous one."""
        return self._append("S", x2, y2, x, y)

    def quad_to(self, x1: float, y1: float, x: float, y: float) -> Path:
        """``Q``: a quadratic Bézier to (x, y) with control point (x1, y1)."""
        return self._append("Q", x1, y1, x, y)

    def smooth_quad_to(self, x: float, y: float) -> Path:
        """``T``: a quadratic Bézier whose control point mirrors the previous one."""
        return self._append("T", x, y)

    def arc_to(
        self,
        rx: float,
        ry: float,
        rotation: float,
        large_arc: float,
        sweep: float,
        x: float,
        y: float,
    ) -> Path:
        """``A``: an elliptical arc to (x, y), with SVG's radii, rotation and flags.

        ``large_arc`` and ``sweep`` are flags: True/False, 0/1 or 0.0/1.0
        (typed ``float`` so that ``arc_to(*segment.args)`` round-trips; they
        are stored as 0.0 or 1.0 in ``segments``). Anything else is rejected.
        """
        return self._append("A", rx, ry, rotation, large_arc, sweep, x, y)

    def close(self) -> Path:
        """``Z``: close the current subpath with a line to its start."""
        return self._append("Z")

    # --- reading ---

    def _snapshot(self) -> tuple[bytes, array.array[float]]:
        store = self._store
        with store.lock:
            return bytes(store.cmds[: self._n]), store.coords[: self._nc]

    @property
    def segments(self) -> tuple[Segment, ...]:
        """The segments in order, each an absolute command letter and its arguments."""
        cmds, coords = self._snapshot()
        out: list[Segment] = []
        j = 0
        for code in cmds:
            cmd = chr(code)
            k = ARITY[cmd]
            out.append(Segment(cmd, tuple(coords[j : j + k])))
            j += k
        return tuple(out)

    @property
    def commands(self) -> str:
        """The command letters, e.g. ``"MLLZ"``."""
        return self._snapshot()[0].decode("ascii")

    @property
    def coords(self) -> memoryview:
        """All segment arguments, flattened, as a read-only float64 memoryview."""
        return memoryview(self._snapshot()[1].tobytes()).cast("d")

    def __len__(self) -> int:
        return self._n

    def __iter__(self) -> Iterator[Segment]:
        return iter(self.segments)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Path):
            return NotImplemented
        if self._n != other._n or self._nc != other._nc:
            return False
        a_cmds, a_coords = self._snapshot()
        b_cmds, b_coords = other._snapshot()
        return a_cmds == b_cmds and a_coords == b_coords

    def __hash__(self) -> int:
        cmds, coords = self._snapshot()
        return hash((cmds, tuple(coords)))

    def __repr__(self) -> str:
        if self._n > 8:
            return f"Path(<{self._n} segments>)"
        return f"Path({[(s.command, *s.args) for s in self.segments]!r})"

    def __copy__(self) -> Self:
        return self

    def __reduce__(self) -> tuple[type[Path], tuple[tuple[Segment, ...]]]:
        # Rebuilt (and re-validated) from segments; the shared store holds a lock.
        return (Path, (self.segments,))

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        return self


def _split(seg: object, index: int) -> tuple[str, tuple[object, ...]]:
    here = f"segments[{index}]"
    if isinstance(seg, Segment):
        cmd, args = seg.command, tuple(seg.args)
    elif isinstance(seg, tuple) and seg:
        cmd, args = seg[0], seg[1:]
    else:
        raise ValidationError(
            f"expected a Segment or a tuple (command, *args), got {describe(seg)}", here
        )
    if not isinstance(cmd, str) or cmd not in ARITY:
        raise ValidationError(
            f"command must be one of {' '.join(ARITY)} (absolute), got {cmd!r}", f"{here}.command"
        )
    if len(args) != ARITY[cmd]:
        raise ValidationError(f"{cmd} takes {ARITY[cmd]} arguments, got {len(args)}", here)
    return cmd, args
