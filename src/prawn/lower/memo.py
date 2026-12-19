"""A bounded cache shared by every ``lower()`` call and thread (DESIGN.md 4.6).

``TEXT`` keeps what text lowering derives from a font alone, independent of
the call: mask glyphs (outlines flattened and framed for a face), mask
layouts of shaped strings and their outline segment counts
(``prawn.lower.glyphmasks``, ``prawn.lower.text``). Its values are
immutable and depend only on their keys, so a hit gives what the work
would have given; each call still numbers its outline table by first use,
so its display list does not depend on what earlier calls cached.

Entries are charged an estimate of their size in bytes; past the cap the
least recently used ones are dropped. One lock guards the table (reads
included: a hit moves the entry to the end), so it is safe on the
free-threaded build.
"""

import threading
from collections import OrderedDict
from collections.abc import Hashable

__all__ = ["TEXT", "TEXT_CAP", "Memo"]

TEXT_CAP = 32 << 20
"""Default cap of ``TEXT``, in estimated bytes."""


def _check_cap(cap: object) -> int:
    if type(cap) is not int or cap < 0:
        raise ValueError(f"Memo cap: expected a non-negative int, got {cap!r}")
    return cap


class Memo:
    """A least-recently-used table of immutable values, capped in estimated bytes."""

    __slots__ = ("_cap", "_entries", "_lock", "_size")

    def __init__(self, cap: int) -> None:
        self._cap = _check_cap(cap)
        self._entries: OrderedDict[Hashable, tuple[object, int]] = OrderedDict()
        self._lock = threading.Lock()
        self._size = 0

    @property
    def cap(self) -> int:
        return self._cap

    def get(self, key: Hashable) -> object | None:
        """The value of ``key`` (now the most recently used), or None."""
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                return None
            self._entries.move_to_end(key)
            return hit[0]

    def put(self, key: Hashable, value: object, cost: int) -> None:
        """Keep ``value`` (not None) for ``key``, charged ``cost`` bytes, unless over the cap."""
        with self._lock:
            entries = self._entries
            old = entries.get(key)
            if old is not None:
                del entries[key]
                self._size -= old[1]
            if cost > self._cap:
                return
            entries[key] = (value, cost)
            self._size += cost
            if self._size > self._cap:
                self._trim()

    def _trim(self) -> None:
        entries = self._entries
        while self._size > self._cap:
            _, (_, cost) = entries.popitem(last=False)
            self._size -= cost

    def info(self) -> tuple[int, int, int]:
        """(entries, estimated bytes, cap)."""
        with self._lock:
            return len(self._entries), self._size, self._cap

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._size = 0

    def set_cap(self, cap: int) -> int:
        """Change the cap (0 keeps nothing), dropping entries down to it; returns the old cap."""
        cap = _check_cap(cap)
        with self._lock:
            old, self._cap = self._cap, cap
            self._trim()
            return old


TEXT = Memo(TEXT_CAP)
