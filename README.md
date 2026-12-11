# prawn

High-speed 2D drawing of geometric primitives for Python.

prawn builds a validated SVG model of what you draw, can write it out as SVG,
and rasterizes it with interchangeable backends: a pure Python reference
first, then Rust, AVX-512, OpenGL and Intel AMX. The core package has no
runtime dependencies.

**Status:** early development (milestone M0). Nothing usable yet. See
[docs/DESIGN.md](docs/DESIGN.md) for the design and roadmap.

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 or newer.

```sh
uv sync                     # create .venv with dev tools
uv run pytest               # tests
uv run ruff check           # lint
uv run ruff format          # format
uv run ty check             # type check
```

If you change the public API on purpose, update the recorded API and commit
the change together with your code:

```sh
uv run pytest tests/api --update-api
```

## License

No license has been chosen yet, so no rights to use or redistribute this
code are granted for now. Outside contributions are not accepted until a
license is in place.
