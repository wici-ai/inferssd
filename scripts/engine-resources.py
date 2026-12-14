#!/usr/bin/env python3
"""Compatibility entry point for published installers targeting newer revisions.

The canonical implementation lives in scripts/dev/engine-resources.py.
"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "dev" / "engine-resources.py"),
        run_name="__main__",
    )
