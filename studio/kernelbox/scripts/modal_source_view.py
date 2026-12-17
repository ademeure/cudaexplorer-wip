#!/usr/bin/env python3
"""View repository files from inside Modal, in the mounted context the test runners use."""

from __future__ import annotations

from pathlib import Path

import modal

from _repo_paths import STUDIO_ROOT, TORCHGRAPH_PACKAGE_ROOT

SOURCE_ROOT = STUDIO_ROOT
REMOTE_ROOT = Path("/work")
# torch_graph lives in torchgraph/ now, mounted back at /work/torch_graph so old paths resolve.
TORCHGRAPH_PKG = TORCHGRAPH_PACKAGE_ROOT


def _ignore_source(path: Path) -> bool:
    # Self-contained: kernelbox is not installed in-container, so this mirrors
    # _ignore_common_source by hand.
    ignored_names = {
        ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", ".torch_graph_cache", "artifacts", "outputs", "build",
    }
    if set(path.parts) & ignored_names:
        return True
    if any(part.endswith(".egg-info") for part in path.parts):
        return True
    if any(part.startswith(".modal_") for part in path.parts):
        return True
    return path.name == ".DS_Store" or path.suffix in {".pyc", ".pyo"}


image = modal.Image.debian_slim(python_version="3.12").add_local_dir(
    SOURCE_ROOT,
    str(REMOTE_ROOT),
    ignore=_ignore_source,
).add_local_dir(
    TORCHGRAPH_PKG,
    str(REMOTE_ROOT / "torch_graph"),
    ignore=_ignore_source,
)
app = modal.App("torch-graph-source-view")


@app.function(image=image)
def _view(path: str, start: int, end: int, pattern: str) -> None:
    source = (REMOTE_ROOT / path).resolve()
    remote_root = REMOTE_ROOT.resolve()
    if not source.is_relative_to(remote_root):
        raise ValueError(f"path escapes repository: {path}")
    if source.is_dir():
        for item in sorted(source.rglob("*")):
            if item.is_file():
                print(item.relative_to(remote_root))
        return
    lines = source.read_text().splitlines()
    for lineno, line in enumerate(lines, 1):
        if pattern and pattern not in line:
            continue
        if lineno < start:
            continue
        if end and lineno > end:
            break
        print(f"{lineno:5}: {line}")


@app.local_entrypoint()
def main(
    path: str = "torch_graph/visualizer.py",
    start: int = 1,
    end: int = 120,
    pattern: str = "",
):
    _view.remote(path, start, end, pattern)
