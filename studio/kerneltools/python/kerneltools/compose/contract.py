"""The function contract, checked on every tree the composer copies.
Each check refuses by name what it cannot prove."""
from __future__ import annotations

import re

from kerneltools.compose import live
from kerneltools.compose import sass as S
from kerneltools.compose.source import Refused

#: the driver's words below c[0x0][0x380] that every kernel holds alike, so a body may read them anywhere
SHARED_C0 = {
    # ptxas adds or subtracts it for cvta.local and cvta.to.local, a generic pointer to a local array; the frame
    # the program allocates holds every function's local arrays, as it holds their spills (SASS_COMPOSE.md 3)
    0x2f8: "the local window's base in the generic address space, its low word",
    0x2fc: "the local window's base, its high word",
    0x358: "the global-memory descriptor every LDG/STG names (desc[URx])",
    0x35c: "the global-memory descriptor's high word",
    0x36c: "the cluster-launch word barrier.cluster tests before falling back to BAR.SYNC 0",
    0x37c: "the stack window's top, R1 at a kernel's entry",
}
#: driver words that describe the launch (measured with CUDA 13.5 on sm_100a), named in a refusal; a function may
#: read one when its composed kernel launches as its template does (allow "c0:<offset>")
LAUNCH_C0 = {0x360: "blockDim.x", 0x364: "blockDim.y", 0x370: "gridDim.x"}
#: ptxas reads some special registers as driver words indexed by a register it computes just before, in the same
#: block (measured with CUDA 13.5 on sm_100a). Each chain lists the index's definitions from the read back: a step
#: defines {x}, from the register named next if it has one, and "?" marks a step that may be absent.
_INDEXED_C0 = {
    # the launch's cluster shape (%cluster_nctaid, %nclusterid, %cluster_nctarank), which describes the launch
    # (allow "c0:cluster"): CS2R.32 Rx, SR_CgaSize; IMAD Rx, Rx, -0xa0, RZ; [R2UR URx, Rx;] LDC c[0x0][Rx+0x2a0..]
    "cluster": ((r"?R2UR {x}, (?P<next>R\d+)", r"IMAD {x}, {x}, -0xa0, RZ", r"CS2R\.32 {x}, SR_CgaSize"),
                range(0x2a0, 0x2d0)),
    # the SM's locality domain (%locality_domain_id), the same in every kernel on the device: S2R Ry, SR_VIRTID;
    # SHF.R.U32.HI Rx, RZ, 0x16, Ry; LOP3.LUT Rx, Rx, 0x7f, RZ, 0xc0, !PT; LDC.U8 c[0x0][Rx+0x40]
    "domain": ((r"?R2UR {x}, (?P<next>R\d+)", r"LOP3\.LUT {x}, {x}, 0x7f, RZ, 0xc0, !PT",
                r"SHF\.R\.U32\.HI {x}, RZ, 0x16, (?P<next>R\d+)", r"S2R {x}, SR_VIRTID"), range(0x40, 0x41)),
}
#: rows a body may not hold, because they act on the whole kernel
FORBIDDEN_ROOTS = {"EXIT": "ends the warp", "USETMAXREG": "changes the warpgroup's register budget, the shell's job"}
#: special registers that describe the launch, which a composed body runs inside of (allow them per function)
LAUNCH_SRS = re.compile(r"\bSR_(?:CTAID|NCTAID|CLUSTERID|NCLUSTERID|CLUSTER_NCTAID)\b")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip(";")).strip()


def _last_write(texts, row: int, reg: str, rw, targets) -> int | None:
    """The row before ``row`` in its block that last writes ``reg``: None when a branch lands between them (another
    write may reach the read), a call comes first, a row cannot be read, or the block's start comes first."""
    k = row
    while k > 0 and k not in targets:
        k -= 1
        if S.root(texts[k]) == "CALL":
            return None
        got = rw(texts[k])
        if got is None:
            return None
        if reg in got[1]:
            return k
    return None


def indexed_c0(texts, row: int, reg: str, off: int, rw, targets) -> str | None:
    """Which special register's driver words an indexed ``c[0x0]`` read at ``row`` reads ("cluster" or "domain"),
    when ptxas's rows that compute its index are the index's definitions in the read's block."""
    for kind, (steps, offsets) in _INDEXED_C0.items():
        if off not in offsets:
            continue
        x, at = reg, row
        for step in steps:
            k = _last_write(texts, at, x, rw, targets)
            m = k is not None and re.fullmatch(step.lstrip("?").format(x=re.escape(x)), _norm(texts[k]))
            if not m:
                if step.startswith("?"):
                    continue
                break
            x, at = m.groupdict().get("next") or x, k
        else:
            return kind
    return None


def check(copy, caps: dict, rw) -> None:
    """Refuse a tree that breaks the contract. ``caps``: the register cap of each kind of warp that calls it."""
    tree, allow = copy.tree, set(copy.allow)
    texts = tree.source.texts
    top = -1                                     # the highest R any row names (the model names wide operands whole)
    rows = [r for f in tree.members for r in range(f.offset // S.ROW, (f.offset + f.size) // S.ROW)]
    # where a block starts: a branch lands there, or a function begins (a walk back must not run into the rows laid
    # out before the function)
    targets = {j for fn in live.functions(tree.source, tree.name, [tree.entry.offset])
               for r, js in fn.succ.items() for j in js if j != r + 1} | {f.offset // S.ROW for f in tree.members}
    for r in rows:
        text = texts[r]
        where = f"{tree.name} row 0x{r * S.ROW:x} ({text!r})"
        op = S.root(text)
        if op in FORBIDDEN_ROOTS and op not in allow:
            raise Refused(f"{where}: a body may not hold {op}, which {FORBIDDEN_ROOTS[op]}")
        m = LAUNCH_SRS.search(text)
        if m and m.group(0)[3:] not in allow:
            raise Refused(f"{where}: reads {m.group(0)}, which describes the launch, not this call; take it from "
                          f"the ctx, or allow it for this function")
        for bank, reg, off, _m in S.const_refs(text):
            if op not in ("LDC", "LDCU"):
                raise Refused(f"{where}: a constant operand outside LDC/LDCU, which the composer cannot rebind")
            if bank == 0 and reg is not None:
                kind = indexed_c0(texts, r, reg, off, rw, targets)
                if kind == "cluster" and "c0:cluster" not in allow:
                    raise Refused(f"{where}: reads the launch's cluster shape (as ptxas reads %cluster_nctaid, "
                                  f"%nclusterid and %cluster_nctarank); allow c0:cluster for this function if its "
                                  f"composed kernel launches with its template's clusters")
                if kind is None and "c0:indexed" not in allow:
                    raise Refused(f"{where}: indexes the driver's constants by {reg}, so which word it reads (perhaps "
                                  f"its own kernel's params) cannot be told")
                continue
            for word in (range(off & ~3, off + S.const_bytes(text), 4) if bank == 0 else ()):
                if word >= 0x380:
                    raise Refused(f"{where}: reads its own template's kernel params (c[0x0][0x{word:x}]); a "
                                  f"function reads its params through the pointer its runtime leaves in shared memory")
                if word in LAUNCH_C0 and f"c0:0x{word:x}" not in allow:
                    raise Refused(f"{where}: reads {LAUNCH_C0[word]} (c[0x0][0x{word:x}]), which describes the "
                                  f"launch; allow c0:0x{word:x} for this function if its composed kernel launches as "
                                  f"its template")
                if word not in SHARED_C0 and f"c0:0x{word:x}" not in allow:
                    raise Refused(f"{where}: reads the driver word c[0x0][0x{word:x}], which the composer does not "
                                  f"know to be the same in every kernel")
            if bank not in (0, 2, 3):
                raise Refused(f"{where}: reads constant bank 0x{bank:x}, which v1 does not relocate")
        got = rw(text)
        if got is None:
            raise Refused(f"{where}: the register model cannot read this row")
        top = max([top] + [int(r[1:]) for r in got[0] | got[1] if r[0] == "R" and r[1:].isdigit()])
        if "R1" in got[1] and not live.never_runs(text):
            raise Refused(f"{where}: moves the stack pointer; a function spills into the frame its program "
                          f"allocates, from the R1 it is called with")
    # Its inputs: R1 and the low word of its return address, in its registers and stack slots (the high word is
    # the callee's to set: ptxas zeroes it before each RET). Whatever else it may read before writing (what the
    # liveness cannot clear, live.py) is kept for the report when one call in its template reaches it with none of
    # that written: ptxas compiled the one copy of the function for that call too (live.template_writes). Without
    # such a call, it could be taking what some call set first, which no program does: even when each register is
    # unset at one call or another, the function may read each only on the paths its own call takes.
    allowed = {"R1"} | set(copy.convention)
    extra = live.live_ins(tree, rw) - allowed
    sites = live.template_writes(tree.source, tree.entry.offset, rw) if extra else []
    if extra and all(any(live.meets(h, w) for h in extra) for w in sites):
        taken = sorted(h for h in extra if any(live.meets(h, w) for w in sites))
        raise Refused(f"{tree.name}: may read {', '.join(sorted(extra))} before writing them, and every call of it "
                      f"in its template comes after its kernel or a function it calls may have set some of them "
                      f"({', '.join(taken)}): the function could be taking them from its template, which no program "
                      f"does (a function's inputs may be only R1 and the low word of its return address; a template "
                      f"calls each function once more where it has set nothing)")
    copy.unset_reads = frozenset(extra)
    for kind, cap in caps.items():
        usable = cap - 3
        if top > usable:
            raise Refused(f"{tree.name}: names R{top}, above R{usable}, the top of the {cap} registers its "
                          f"caller of kind {kind!r} runs at")
