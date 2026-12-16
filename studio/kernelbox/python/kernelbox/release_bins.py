"""Read the installer's manifest of executable files."""

from __future__ import annotations

import argparse

import json

import os

import re

from pathlib import Path

NAME = "cuda-edit"

SHA256 = re.compile(r"[0-9a-f]{64}")

def read_manifest(out=None) -> dict:
    """The manifest in ``out`` with its binaries table, whichever fetch wrote it; else ModalBinsError."""
    from kernelbox import modal_bins as mb
    path = (Path(out) if out else mb.default_out_dir()) / mb.MANIFEST
    if not path.is_file():
        raise mb.ModalBinsError([f"no {path}. Rerun uv run deploy.py with the same environment and options."])
    try:
        manifest = json.loads(path.read_text())
    except ValueError as exc:
        raise mb.ModalBinsError([f"{path}: {exc}"]) from None
    if not isinstance(manifest, dict) or manifest.get("schema") != mb.SCHEMA \
            or not isinstance(manifest.get("binaries"), dict):
        raise mb.ModalBinsError([f"{path}: not a {mb.SCHEMA} manifest with a binaries table. Rebuild with uv run deploy.py."])
    return manifest

def manifest_shas(out=None) -> dict:
    """``{name: sha256}`` of the manifest's binaries: what the images must ship."""
    from kernelbox import modal_bins as mb
    entries = read_manifest(out)["binaries"]
    return {name: (entries.get(name) or {}).get("sha256") for name in mb.NAMES}

def load(out=None) -> tuple:
    """``({name: path}, manifest)`` of the fetched binaries: each a plain executable file with its
    manifest's sha256 whose glibc needs fit the images; sass also the pin's and the ENGINE record's.
    cuda-edit is checked against its manifest alone. Raises ``ModalBinsError``."""
    from kernelbox import modal_bins as mb
    out = Path(out) if out else mb.default_out_dir()
    manifest = read_manifest(out)
    problems, found = [], {}
    for name in mb.NAMES:
        entry, path = manifest["binaries"].get(name), out / name
        if not isinstance(entry, dict) or not path.is_file():
            problems.append(f"{name}: not fetched")
            continue
        if path.is_symlink():               # the image copies a link's target at build time, which can change
            problems.append(f"{name}: {path} is a symlink. Rebuild with uv run deploy.py.")
            continue
        sha = mb._sha256(path)
        if sha != entry.get("sha256"):
            problems.append(f"{name}: {path} does not match its manifest sha256")
            continue
        try:
            bad = mb.record_problem(name, sha) if name == "sass" else None
        except mb.ModalBinsError as exc:
            problems.extend(exc.problems)
            continue
        if bad:
            problems.append(bad)
        elif not os.access(path, os.X_OK):
            problems.append(f"{name}: {path} is not executable")
        elif bad := mb.glibc_problem(path):
            problems.append(f"{name}: {bad}")
        else:
            found[name] = path
    if problems:
        raise mb.ModalBinsError(problems)
    return found, manifest

def is_recorded(manifest: dict) -> bool:
    """Whether the manifest's cuda-edit is a rollback's recorded bytes (``fetch --recorded``)."""
    entry = manifest["binaries"].get(NAME) or {}
    return (entry.get("record") or {}).get("recorded") is True

def deploy_log_path() -> Path:
    """kernelbox.deploy's log of passing preflights, ``$XDG_STATE_HOME/kernelbox/modal-deploys.jsonl``."""
    base = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(base) / "kernelbox" / "modal-deploys.jsonl"

def sha256_arg(text: str) -> str:
    """argparse's type for a whole sha256 (kernelbox.deploy's ``--expect-cuda-edit`` takes it too)."""
    if not SHA256.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole sha256 (64 lowercase hex)")
    return text
