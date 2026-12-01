"""Minimal CLI entrypoint for EGMOF."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version


def _get_version() -> str:
    try:
        return version("egmof")
    except PackageNotFoundError:
        return "0.1.0"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="egmof",
        description="EGMOF: Efficient Generative Model for Metal-Organic Frameworks.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_get_version()}",
    )
    args = parser.parse_args(argv)
    _ = args
    print(f"egmof {_get_version()} — use `from egmof import EGMOF` or `python -m egmof.prop2desc.train --help`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
