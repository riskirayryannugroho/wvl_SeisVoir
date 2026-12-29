"""Command line: ``wvl_SeisVoir [file-or-folder]``."""

from __future__ import annotations

import argparse
from importlib.metadata import version


def main() -> None:
    """Read the command line and open the viewer."""
    parser = argparse.ArgumentParser(
        prog="wvl_SeisVoir", description="Interactive SEG-Y viewer")
    parser.add_argument("path", nargs="?", help="a SEG-Y file or a folder of SEG-Y files")
    parser.add_argument("--version", action="version",
                        version=f"wvl_SeisVoir {version('wvl_SeisVoir')}")
    args = parser.parse_args()

    try:
        import tkinter  # noqa: F401
    except ModuleNotFoundError:
        parser.exit(1, "This Python has no Tkinter. Use the Python that uv installs "
                       "(uv sync --managed-python), or install python3-tk.\n")
    from wvl_SeisVoir.app import main as run

    run(args.path)
