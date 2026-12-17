"""Read compiler attestation tables."""

from __future__ import annotations

import gzip

import json

import os

_TOOLS = os.path.dirname(os.path.abspath(__file__))

ROOT = os.path.dirname(_TOOLS)

import rowcache_io  # noqa: E402

def artifact_path(arch: str, root: str | None = None) -> str:
    return os.path.join(root or ROOT, "schemas", arch, "corpus_attest.json")

def _load_json(path: str):
    # A compressed schema's identity is the sha256 of its uncompressed content.
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with open(path) as f:
        return json.load(f)

class Attestation:
    """One arch's corpus_attest.json."""

    def __init__(self, d: dict):
        self.d = d

    @property
    def meta(self) -> dict:
        return self.d.get("_meta") or {}

    def rows_vk(self, vk: str) -> int:
        return int((self.d["variants"].get(vk) or {}).get("rows") or 0)

    def rows_mnemonic(self, base_name: str) -> int:
        return int(self.d["mnemonics"].get(base_name) or 0)

    def group_tokens(self, vk: str) -> list[dict]:
        """Per-group token->rows dicts parallel to the variant's modifier_groups."""
        return [g["tokens"] for g in self.d.get("group_values", {}).get(vk) or []]

    def rows_head_combo(self, vk: str, combo: str) -> int:
        return int((self.d.get("head_combos", {}).get(vk) or {}).get(combo) or 0)

    def verdict_vk(self, vk: str) -> str:
        e = self.d["variants"].get(vk)
        if e is None:
            return "not-in-schema"
        return "corpus-safe" if e["rows"] > 0 else "oracle-only"

_LOAD_CACHE: dict[tuple[str, str],
                  tuple[tuple[int, int, int, int, int], "Attestation | None"]] = {}

def load(arch: str = "sm_103a", root: str | None = None) -> Attestation | None:
    """Cached load, reloaded on file identity change; None when absent."""
    root = root or ROOT
    path = artifact_path(arch, root)
    try:
        statkey = rowcache_io.file_key(path)
    except OSError:
        _LOAD_CACHE.pop((root, arch), None)
        return None
    hit = _LOAD_CACHE.get((root, arch))
    if hit is not None and hit[0] == statkey:
        return hit[1]
    att = Attestation(_load_json(path))
    _LOAD_CACHE[(root, arch)] = (statkey, att)
    return att
