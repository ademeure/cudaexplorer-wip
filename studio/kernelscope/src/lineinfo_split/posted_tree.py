"""The posted tree of a files build: the request's own files, main and include_dirs, as the person
or agent sent them, before the unroll transform, the legacy marker strip or the inline-SASS
pre-pass rewrite any of them (POSTED_TREE_STORE.md at tag archive-tier1-20261129, option G2).

Three places hold it. A version's artifact carries :func:`digest` of it as ``posted_tree``, so the
version id, which hashes the whole artifact, covers the whole tree, and every caller that freezes
or derives a version from that artifact inherits it. The version item a build publishes holds the
text as ``tree.json`` (``versions.posted_tree_of`` reads it, walking a derived version's lineage).
And the kernel's work dir holds the last attempt's, failed or refused or not, as
``posted_tree.json``, with ``written``, the work tree's digest once the attempt had written it
(its pre-pass included). The rebuild op builds the saved text from it: the posted text of
every file the attempt left as it wrote it, and the work tree's own only for a file someone
changed on disk since, so never the pre-pass's marked text or its twin.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

from rsi_core.io import atomic_write_json

SCHEMA = "lineinfo-split/posted-tree@1"
SAVED_FILE = "posted_tree.json"


def canonical(files: dict, main: str, include_dirs) -> dict:
    """The tree a request posted, in the one form every copy and digest takes: ``include_dirs`` as
    the build block records them ([] for none), files sorted by path."""
    return {"schema": SCHEMA, "main": main, "include_dirs": list(include_dirs or []),
            "files": {rel: files[rel] for rel in sorted(files)}}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def digest(tree: dict) -> dict:
    """What an artifact carries of ``tree``: its main, include_dirs and each file's sha256."""
    return {"main": tree["main"], "include_dirs": list(tree["include_dirs"]),
            "files": {rel: _sha(text) for rel, text in sorted(tree["files"].items())}}


def digest_sha(tree: Optional[dict]) -> Optional[str]:
    """One sha256 of :func:`digest`, for the build-memo key; None for a build with no tree."""
    if tree is None:
        return None
    return hashlib.sha256(json.dumps(digest(tree), sort_keys=True).encode()).hexdigest()


def parse(doc) -> Optional[dict]:
    """``doc`` when it is a whole posted tree of this schema, else None."""
    if not (isinstance(doc, dict) and doc.get("schema") == SCHEMA
            and isinstance(doc.get("files"), dict) and doc["files"]
            and all(isinstance(k, str) and isinstance(v, str) for k, v in doc["files"].items())
            and isinstance(doc.get("main"), str) and doc["main"] in doc["files"]
            and isinstance(doc.get("include_dirs"), list)
            and all(isinstance(d, str) for d in doc["include_dirs"])
            and isinstance(doc.get("written", {}), dict)):
        return None
    return doc


def encode(tree: dict) -> bytes:
    return json.dumps(tree, sort_keys=True, separators=(",", ":")).encode("utf-8", "surrogatepass")


def decode(data: bytes) -> Optional[dict]:
    try:
        return parse(json.loads(data.decode("utf-8", "surrogatepass")))
    except (UnicodeError, ValueError):
        return None


def save(workdir: str, name: str, tree: dict, written: dict) -> None:
    """Record ``tree`` as ``name``'s saved text, with ``written``, the digest of the work tree as the
    attempt left it. The caller holds the build lock."""
    doc = dict(tree, written=dict(written))
    atomic_write_json(os.path.join(workdir, name, SAVED_FILE), doc, sort_keys=True, fsync=False)


def saved(workdir: str, name: str) -> Optional[dict]:
    """The tree ``name``'s last attempt posted, or None before any attempt recorded one."""
    try:
        with open(os.path.join(workdir, name, SAVED_FILE), "rb") as f:
            return decode(f.read())
    except OSError:
        return None


def forget(workdir: str, name: str) -> None:
    """Drop the saved tree, for an attempt that posts one source instead."""
    try:
        os.unlink(os.path.join(workdir, name, SAVED_FILE))
    except FileNotFoundError:
        pass
