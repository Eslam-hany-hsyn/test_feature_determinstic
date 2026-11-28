#!/usr/bin/env python3
"""Pretty-print a JSON file in place, unwrapping serialized JSON responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def repair_file(path: Path) -> None:
    """Rewrite a JSON file with consistent indentation."""
    try:
        content = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"Unable to read {path}: {exc}") from exc

    try:
        data: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if (
        isinstance(data, dict)
        and set(data) == {"response"}
        and isinstance(data["response"], str)
        and data["response"].lstrip().startswith(("{", "["))
    ):
        try:
            data = json.loads(data["response"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in the response field of {path}: {exc}") from exc

    formatted = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    try:
        path.write_text(formatted, encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to write {path}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="JSON file to repair in place")
    args = parser.parse_args()

    try:
        repair_file(args.path)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Reformatted {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
