# prawn: conventions for contributors and agents

`docs/DESIGN.md` is the specification. Read the sections relevant to your
task before writing code. If you have to deviate from it, update the design
doc in the same change and say why.

## Commands

```sh
uv sync                              # dev environment (Python 3.14)
uv run pytest                        # all tests
uv run pytest tests/unit/<area>      # one area
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest  # free-threaded; must pass
uv run ruff check <paths>            # lint
uv run ruff format <paths>           # format
uv run ty check                      # type check
uv run pytest tests/api --update-api # after a deliberate public API change
```

Run the free-threaded tests in their own environment, never in the shared
`.venv`: `UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t pytest`.
(`uv run --python 3.14t` alone switches `.venv` to the free-threaded build,
and `uv sync --python 3.14` does not switch it back, because 3.14t satisfies
"3.14". If that happens, `rm -rf .venv && uv sync`.)

## Rules

- **Test first.** Write the failing test, then the implementation. Use
  hypothesis for properties; shared strategies live in `tests/strategies.py`
  (importable as `strategies`, since `tests/` is on the pytest pythonpath).
- **Zero runtime dependencies.** `src/prawn` imports only the standard
  library. Dev tools go in `[dependency-groups] dev`. Native backends live
  under `native/` as separate distributions.
- **Python 3.14+.** Use modern syntax freely. Code must be correct on the
  free-threaded build: no unsynchronized mutable module-level state.
- **Public API** = the names in `__all__` of the modules listed in
  `PUBLIC_MODULES` in `tests/api/test_public_api.py`. Anything else is
  internal. Change the public API only deliberately, and regenerate
  `tests/api/public_api.txt` in the same change.
- **Validation at construction.** Model objects are immutable and always
  valid. Errors are `prawn.ValidationError` with a path to the bad value.
- **Batches stay columnar.** Never create one Python object per primitive in
  batch code paths; use `array.array` / `memoryview`.
- **Untrusted input** (SVG, fonts, display lists in native code): bounds-check
  everything, enforce `prawn.Limits`, never fetch external resources.
- **No secrets, ever.** This is a public repo. Don't name files `secrets.*`
  (they are git-ignored on purpose).
- ruff and ty must pass, and tests must pass on 3.14 and 3.14t, before a
  change is done. Before committing, run `uv run ruff format --check` with no
  paths: ruff also formats Python code blocks in Markdown files (README,
  docs), and CI checks the whole tree.
