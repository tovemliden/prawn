"""The backend protocol (DESIGN.md 7.1)."""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from prawn.lower.displaylist import DisplayList
    from prawn.raster.image import Image

__all__ = ["Backend"]


@runtime_checkable
class Backend(Protocol):
    """A rasterizer: renders a display list onto an ``Image``.

    ``supported_ops`` names the display-list ops the backend renders
    natively; it must include ``"FillPolygons"``, and lowering falls back to
    ``FillPolygons`` for the rest (DESIGN.md 5.1). ``available()`` reports
    whether the backend can run here (CPU features, a GPU, a shared
    library). ``render`` composites the display list onto ``target``
    (source-over onto whatever the target holds) and must give the same
    image as the reference backend within the conformance tolerance.
    """

    @property
    def name(self) -> str:
        """The backend's registry name, e.g. ``"reference"``."""
        ...

    @property
    def supported_ops(self) -> frozenset[str]:
        """Display-list ops rendered natively; must include ``"FillPolygons"``."""
        ...

    def available(self) -> bool:
        """Whether the backend can run here (CPU or GPU features, libraries)."""
        ...

    def render(self, display_list: DisplayList, target: Image, *, antialias: bool = True) -> None:
        """Composite ``display_list`` onto ``target``, over whatever it holds."""
        ...
