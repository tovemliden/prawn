import sys
from pathlib import Path

# Make the shared geometry checks in this directory importable as ``lowerchecks``
# (pytest runs with --import-mode=importlib, so test modules cannot import siblings).
_HERE = str(Path(__file__).parent)
if _HERE not in sys.path:
    sys.path.append(_HERE)
