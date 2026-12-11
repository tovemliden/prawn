"""``import prawn`` gives access to the public submodules (DESIGN.md 3)."""

import subprocess
import sys


def test_submodules_are_attributes_of_the_package() -> None:
    # In a fresh interpreter, so that no other test has imported them first.
    code = (
        "import prawn as pw\n"
        "assert pw.svg.parse is not None and pw.svg.to_svg is not None\n"
        "assert pw.font.Font is pw.Font\n"
        "assert {'svg', 'font', 'Font'} <= set(pw.__all__)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603 - fixed command


def test_import_does_not_load_the_bundled_font() -> None:
    code = (
        "import prawn, prawn.font._font as f\n"
        "assert not f._DEFAULT, 'the bundled font is parsed on first use only'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603 - fixed command
