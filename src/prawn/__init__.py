"""prawn: high-speed 2D drawing of geometric primitives.

Everything importable from this module and listed in ``__all__`` is public
API. It is recorded in ``tests/api/public_api.txt`` and any change to it
must be deliberate (see docs/DESIGN.md, section 9.5).
"""

from importlib.metadata import version as _version

__version__: str = _version("prawn")

__all__ = ["__version__"]
