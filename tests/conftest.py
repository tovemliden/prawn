import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-api",
        action="store_true",
        default=False,
        help="Rewrite tests/api/public_api.txt from the current public API.",
    )
