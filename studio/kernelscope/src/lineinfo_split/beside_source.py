"""The names a proof build writes beside a kernel's source while it runs: its link, the link's lock and
the temporary name the link is repointed through.

The proof's proof_link mints these names, and the parse cache (clang_setup's names fingerprint) skips
them, because their targets move from tree to tree during every build. Only the names live here,
nothing that resolves through the link, so this base-layer module is where both read them, and
test_serve_import_ratchet keeps its importers to those two."""
from __future__ import annotations

import re

#: the prefix every name below starts with
PREFIX = "proofroot-"
#: every name a proof link takes beside the tree it serves: the link itself (8 hex digits, the stable
#: name or a unique one), its liveness lock, and the temporary link renamed over it
NAME_RE = re.compile(re.escape(PREFIX) + r"[0-9a-f]{8}(?:\.lock|\.t[0-9]+-[0-9a-f]{8})?")
