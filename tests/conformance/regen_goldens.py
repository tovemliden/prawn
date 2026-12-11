"""Regenerate the conformance goldens with the reference backend (DESIGN.md 9.2).

Usage (from the repository root)::

    uv run python tests/conformance/regen_goldens.py            # all scenes
    uv run python tests/conformance/regen_goldens.py NAME ...   # some scenes
    uv run python tests/conformance/regen_goldens.py --check    # report, write nothing

Goldens are rendered by the reference backend with native ops and
antialiasing, exactly as the conformance tests render them. Review every
changed golden as an image before committing it. ``--check`` exits with
status 1 if any golden is missing or differs (byte-for-byte pixels).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scenes import GOLDEN, check_size, load_scenes, render_document

import prawn as pw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="scene names (default: all)")
    parser.add_argument("--check", action="store_true", help="only report differences")
    args = parser.parse_args(argv)
    scenes = load_scenes()
    if args.names:
        known = {s.name for s in scenes}
        unknown = sorted(set(args.names) - known)
        if unknown:
            parser.error(f"unknown scenes: {', '.join(unknown)}")
        scenes = [s for s in scenes if s.name in args.names]
    GOLDEN.mkdir(parents=True, exist_ok=True)
    changed: list[str] = []
    for scene in scenes:
        start = time.perf_counter()
        doc = scene.document()
        check_size(doc, scene.name)
        image, warned = render_document(doc, "reference")
        expected = set(scene.expect_warnings)
        if warned != expected:
            names = sorted(w.__name__ for w in warned)
            print(f"{scene.name}: warnings {names} != expected", file=sys.stderr)
            return 2
        path = scene.golden_path
        old = pw.Image.from_png(path.read_bytes()) if path.exists() else None
        same = old is not None and (old.width, old.height, old.data) == (
            image.width,
            image.height,
            image.data,
        )
        status = "same" if same else ("new" if old is None else "CHANGED")
        if not same:
            changed.append(scene.name)
            if not args.check:
                image.save_png(path, compression=9)
        print(f"{scene.name:32s} {status:8s} {time.perf_counter() - start:6.2f} s")
    stale = sorted({p.stem for p in GOLDEN.glob("*.png")} - {s.name for s in load_scenes()})
    for name in stale:
        print(f"{name:32s} golden without a scene (delete it)")
    print(f"{len(changed)} of {len(scenes)} goldens {'differ' if args.check else 'written'}")
    return 1 if args.check and (changed or stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
