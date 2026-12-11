"""The vertex budget of one ``lower()`` call (``Limits.max_lowered_vertices``).

Flattening and stroking multiply the input: one curve can become 65536
segments, each round join or cap adds an arc, and a dash pattern splits a
stroke into pieces. ``charge(n)`` is called where that happens, before the
vertices are made (per curve, arc and dash pattern, never per vertex), and
raises ``DisplayListError`` once one call has made more than its budget.

The budget lives in a context variable that ``lower()`` sets for the
duration of the call, so it is per thread and per task, and code that
flattens outside ``lower()`` is not charged.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from prawn.lower.displaylist import DisplayListError

__all__ = ["charge", "vertex_budget"]


class _Budget:
    __slots__ = ("left", "limit")

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.left = limit


_CURRENT: ContextVar[_Budget | None] = ContextVar("prawn_lower_budget", default=None)


def charge(n: int) -> None:
    """Count ``n`` vertices against the current call's budget."""
    budget = _CURRENT.get()
    if budget is not None:
        budget.left -= n
        if budget.left < 0:
            raise DisplayListError(
                f"lowering makes more than max_lowered_vertices={budget.limit} vertices"
                " (curves, arcs, joins, caps and dashes); raise the limit with prawn.Limits"
            )


@contextmanager
def vertex_budget(limit: int) -> Generator[None]:
    """Give the code inside the block a fresh budget of ``limit`` vertices."""
    token = _CURRENT.set(_Budget(limit))
    try:
        yield
    finally:
        _CURRENT.reset(token)
