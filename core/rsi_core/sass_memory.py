"""Memory dependencies of SASS rows, at address-space granularity.

Use these for possible producers of a value. Two accesses in one space
need not alias. The caller decides which paths can connect them.
"""
from __future__ import annotations

import re

# An LDGSTS itself copies from global to shared. The sm_120 fill check
# looks for a different kind of shared writer before the copy. A CALL
# counts where its callee cannot be followed.
LDGSTS_SMEM_STORES = frozenset(
    "STS STSM ATOMS ST ATOM RED STAS REDAS ATOMAS UTMALDG UBLKCP UBLKRED UMEMSETS CALL".split())
LDGSTS_FILL_ARCHES = frozenset({"sm_120", "sm_120a", "sm_120f"})


def ldgsts_fill_applies(arch):
    """Check the sm_120 family and keep the check if the SM number is unknown."""
    name = str(arch or "").strip()
    return name in LDGSTS_FILL_ARCHES or not re.search(r"sm_\d+", name)


def _by_root(**spaces):
    table = {}
    for space, roots in spaces.items():
        for root in roots:
            table[root] = (*table.get(root, ()), space)
    return table


_TENSOR_MMA = "UTCHMMA UTCIMMA UTCQMMA UTCOMMA".split()
_READS = _by_root(
    local=("LD", "LDL"),
    shared=("LD", "LDS", "LDSM", "LDSMU", "ATOMS", "ATOM", "ATOMAS", "UTMASTG", "UTMAREDG",
            "UTCCP", *_TENSOR_MMA),
    device=("LD", "LDG", "LDGMC", "LDGSTS", "ATOM", "ATOMG", "UTMALDG", "SULD", "SUATOM"),
    tensor=("LDTM", *_TENSOR_MMA),
)
_WRITES = _by_root(
    local=("ST", "STL"),
    shared=LDGSTS_SMEM_STORES | {"LDGSTS"},
    device=("STG", "ST", "ATOMG", "ATOM", "RED", "REDG", "SUST", "SUATOM", "SURED",
             "USTGR", "UREDGR", "UTMASTG", "UTMAREDG"),
    tensor=("STTM", "UTCCP", *_TENSOR_MMA),
)
# Inline SASS places a fresh LDGSTS guard after a possible shared read
# as well as after a store. Decide by opcode once, before binding rows.
SHARED_MEMORY_ROOTS = frozenset(root for table in (_READS, _WRITES)
                                for root, spaces in table.items() if "shared" in spaces)
_BULK = re.compile(r"^\s*(?:@\S+\s+)?UBLK(?:CP|RED)\.([GS])\.([GS])\b")
_BULK_SPACE = {"S": ("shared",), "G": ("device",)}


def access_spaces(root: str, text: str):
    """Spaces that may supply a value and spaces that may receive it.

    These are possible dependencies for register tracking. An empty result
    says nothing about ordering or whether an instruction can be moved.
    A generic LD or ST can name local, shared or global (device) memory.
    Bulk copies give the destination first, so UBLKCP.S.G reads global
    memory and writes shared memory. Keep both possibilities if unknown.
    """
    if root in ("UBLKCP", "UBLKRED"):
        m = _BULK.match(text)
        if m:
            return _BULK_SPACE[m[2]], _BULK_SPACE[m[1]]
        both = ("shared", "device")
        return both, both
    return _READS.get(root, ()), _WRITES.get(root, ())
