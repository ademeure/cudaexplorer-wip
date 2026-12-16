"""Build the install's inline SASS reference with python -m lineinfo_split.inline_sass.reference_file.

The release has the engine, schemas and scheduler bundle that decide the UTC widths. Its source
directory is readable inside every person's jail and writable in none. Resolve it when the serve
imports its routes, so moving the install's current link cannot change a running front's reference.
"""
import json
from pathlib import Path

from rsi_core.io import atomic_write_bytes

PATH = Path(__file__).resolve().with_name("reference.json")


def build_json(*, require_widths: bool = False) -> bytes:
    """The exact JSON body shared by the JSON and script routes."""
    # Importing reference itself consults the engine for the supported arches.
    from lineinfo_split.inline_sass import reference
    data = reference.reference(require_widths=require_widths)
    return json.dumps(dict(data, ok=True), separators=(",", ":"), ensure_ascii=False).encode()


def publish() -> None:
    """Only the release builder writes this file. Publish the complete reference atomically."""
    atomic_write_bytes(PATH, build_json(require_widths=True), mode=0o444)


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
