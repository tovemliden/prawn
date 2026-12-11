import re
import subprocess
import sys
import tomllib
from pathlib import Path

import prawn

ROOT = Path(__file__).resolve().parent.parent


def test_version_matches_pyproject() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert prawn.__version__ == pyproject["project"]["version"]


def test_version_is_pep440_release() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?", prawn.__version__)


def test_core_has_no_runtime_dependencies() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["dependencies"] == []


def test_importing_prawn_pulls_in_no_third_party_modules() -> None:
    # A fresh interpreter, so modules loaded by pytest don't count. Only modules
    # that `import prawn` adds are checked; the interpreter may load its own
    # startup modules first (e.g. a distribution's sitecustomize).
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import prawn\n"
        "added = {n.split('.')[0] for n in set(sys.modules) - before}\n"
        "print(sorted(n for n in added if n not in sys.stdlib_module_names"
        " and n != 'prawn' and not n.startswith('_')))"
    )
    result = subprocess.run(  # noqa: S603 - fixed command, no user input
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
