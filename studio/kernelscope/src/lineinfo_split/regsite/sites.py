"""Where an inserted row may write: the units busy at a site, the scoreboard indices a kernel
event may hold, and the registers dead there (docs/KTIME_PLAN.md D17).

This moved out of ktime/direct.py unchanged (``retaddr_proofs`` out of ktime's shardplan), so
that ktime's direct capture and SASS trace ask one query. ``dead_at`` is that query: the R
registers a row inserted at a site may write.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

# Rows before a site whose writes still count as busy: a dead write lands a few cycles late.
PRIOR_WRITES = 3


def unit_bit(fl, kind: str, idx: int) -> int:
    return 1 << (fl._prog_mod.CLASS_BASE[kind] + int(idx))


def units_bits(fl, names: Iterable[str]) -> int:
    out = 0
    for n in names:
        n = str(n)
        for kind in ("UR", "UP", "R", "P"):
            if n.startswith(kind) and n[len(kind):].isdigit():
                out |= unit_bit(fl, kind, int(n[len(kind):]))
                break
    return out


def sb_live(texts, ctrl, succ) -> Optional[Tuple[List[int], List[int]]]:
    """(before, after): per row, the scoreboard indices a kernel event may hold, over every
    CFG path. An unpredicated wait clears its bits, a row's barriers set them; a row the
    entry never reaches holds all. None without ``succ``."""
    if succ is None:
        return None
    n = len(texts)
    inc: List[Optional[int]] = [None] * n
    before, after = [0] * n, [0] * n
    if not n:
        return before, after
    inc[0] = 0
    todo = [0]
    while todo:
        r = todo.pop()
        live = inc[r] or 0
        before[r] |= live
        c = ctrl[r]
        sets = sum(1 << i for i in set((c[2], c[3])) if 0 <= i < 6)
        guarded = texts[r].lstrip().startswith("@")
        live = (live if guarded else live & ~c[4]) | sets
        after[r] |= live
        for s in succ[r]:
            old = inc[s]
            new = live | (old or 0)
            if old is None or new != old:
                inc[s] = new
                todo.append(s)
    for r in range(n):
        if inc[r] is None:
            before[r] = after[r] = 0x3f
    return before, after


def depbar_indices(texts) -> set:
    """Scoreboard indices a DEPBAR names, its {...} list included; anything not spelled
    plainly bans all six (its count is not modelled)."""
    out = set()
    for t in texts:
        body = t.split(None, 1)[1] if t.lstrip().startswith("@") else t
        body = body.strip().rstrip(";").strip()
        if not body.startswith("DEPBAR"):
            continue
        try:
            out |= _depbar_one(body)
        except Exception:  # noqa: BLE001 - a doubt bans all
            out |= set(range(6))
    return out


def _depbar_one(body: str) -> set:
    named = {int(x) for x in re.findall(r"\bSB(\d)\b", body)}
    for grp in re.findall(r"\{([^}]*)\}", body):
        for x in grp.split(","):
            x = x.strip()
            if re.fullmatch(r"\d", x):
                named.add(int(x))
            elif x:
                return set(range(6))
    rest = re.sub(r"\{[^}]*\}", "", body).strip()
    parts = rest.split(None, 1)
    ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
    if not all(re.fullmatch(r"SB\d|0x[0-9a-fA-F]+|\d+", o) for o in ops if o):
        return set(range(6))
    return named or set(range(6))


@dataclass
class Site:
    role: str  # "pre" | "post" | "one"
    row: int
    pos: str  # "before" | "after"

    @property
    def slot(self) -> int:
        """Program order: before row r is 2r, after it 2r+1."""
        return 2 * self.row + (1 if self.pos == "after" else 0)


def site_busy(fl, site: Site, forbid=None) -> int:
    """Units our rows may not write at ``site``: the row's busy set and, before a row, the
    writes of the PRIOR_WRITES rows ahead of it. ``forbid``, a per-row array as
    ``retaddr_busy`` makes it, stands in for ktime's ``fl.direct_forbid`` (None: that one)."""
    k = site.row + (site.pos == "after")
    bits = fl.busy_at(site.row) | (forbid_at(fl, k) if forbid is None else row_bits(forbid, k))
    for r in range(site.row - 1, max(-1, site.row - 1 - PRIOR_WRITES), -1):
        bits |= fl.writes_at(r)
    return bits


def forbid_at(fl, row: int) -> int:
    """D13: units holding a CALL's proven return address on entry to ``row``; the edit lane
    refuses an inserted row touching any of them, dead or not."""
    return row_bits(getattr(fl, "direct_forbid", None), row)


def row_bits(arr, row: int) -> int:
    """``arr[row]`` of a per-row bit array, 0 when the array is None or empty or ``row`` is
    outside it."""
    if not arr or not 0 <= row < len(arr):
        return 0
    return int(arr[row])


def reuse_blocked(fl, site: Site) -> bool:
    """Reuse law: none of our GPR-reading rows goes between a reuse-flagged row and its reuser."""
    return slot_reused(fl, site.slot)


def slot_reused(fl, slot: int) -> bool:
    """Is program slot ``slot`` (before row r is 2r, after it 2r+1) inside a reuse window?"""
    k = (slot + 1) // 2
    return 0 <= k < fl.n and bool(fl.reuse_inside[k])


def retaddr_busy(fl, proofs) -> List[int]:
    """Per base row, the bits of every return-address register live on entry to it."""
    arr = [0] * fl.n
    for regs, live in proofs:
        bits = units_bits(fl, regs)
        for r in live:
            if 0 <= r < fl.n:
                arr[r] |= bits
    return arr


def retaddr_proofs(facts) -> List[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    """D13 THE RETURN ADDRESS: ``[(registers, live rows)]`` per local CALL, from the same proof
    the edit lane and the identity gate use; ``retaddr_busy`` turns it into per-row units.
    Asked once per function: the answer is kept on ``facts.direct_retaddr``."""
    got = getattr(facts, "direct_retaddr", None)
    if got is not None:
        return got
    # Lazy, as in shardplan where this came from: ktime's planner and verifier load regsite.
    from ..ktime.plan import call_bakes
    from ..ktime.verify import return_address_proof
    out = []
    sys_rows = dict(getattr(facts, "syscalls", None) or {})
    if any(r == "CALL" for r in facts.roots):
        calls = call_bakes(facts.function, facts.texts, facts.roots, facts.addrs,
                           facts.metas, syscalls=sys_rows,
                           labels=getattr(facts, "labels", None), prove=False)
        # One classification and CFG walk of the rows for every CALL (retaddr's shared=): every
        # plan asks this now, and a dsv4 kernel's 155 CALLs took 90 s walked one by one.
        shared: dict = {}
        for call, bake in sorted(calls.items()):
            live: set = set()
            # a CALL whose address the build writes back holds its registers on the same rows
            restore = {} if call in getattr(facts, "call_restores", {}) else None
            ok, regs = return_address_proof(
                list(facts.texts), list(facts.addrs), bake, call, live,
                function=facts.function, syscalls=frozenset(sys_rows),
                indirect_targets=getattr(facts, "brx_targets", None), shared=shared,
                restore=restore)
            if not ok:
                # No proof: the build refuses this CALL by name; hold the baked register.
                regs = {facts.texts[bake].split()[1].rstrip(",")}
                live = set(range(bake + 1, call + 1))
            out.append((tuple(sorted(str(r) for r in regs)), tuple(sorted(live))))
    try:
        facts.direct_retaddr = out
    except AttributeError:
        pass
    return out


def pair_of(free: Sequence[int], skip=frozenset()) -> Optional[int]:
    fs = set(free) - set(skip)
    return next((r for r in sorted(fs) if r % 2 == 0 and r + 1 in fs), None)


def dead_words(n: int, row: int, pos: str) -> str:
    """How many registers are dead at a site, in the words every refusal for too few uses:
    ``"3 register(s) dead at the reported case (after)"``. The caller adds what its rows needed."""
    from ..ktime.model import row_ref          # here: ktime's package imports regsite
    return f"{n} register(s) dead at {row_ref(row)} ({pos})"


def dead_at(fl, row: int, pos: str = "after", *, forbid, live=None) -> List[int]:
    """The R registers a row inserted at ``pos`` ("before" or "after") of ``row`` may write:
    dead there, never a return address, never written by the PRIOR_WRITES rows ahead.
    ``forbid`` is the caller's per-row return-address array (``retaddr_busy``); an empty one
    or None means none. It is required and never falls back to ktime's ``fl.direct_forbid``,
    so a caller outside ktime cannot pick up ktime's state. ``live`` is a per-row array of
    units the caller's own inserted rows keep live (``reads_live``); None adds nothing."""
    return fl.free_units("R", site_units(fl, row, pos, forbid=forbid, live=live))


def site_units(fl, row: int, pos: str = "after", *, forbid, live=None) -> int:
    """The units busy at ``pos`` of ``row``, the set ``dead_at`` frees from: ``site_busy``
    with the caller's ``forbid`` (None: none) and the units its rows keep live there."""
    busy = site_busy(fl, Site("one", row, pos), () if forbid is None else forbid)
    return busy | row_bits(live, row)


def reads_live(fl, reads) -> List[int]:
    """Per row, the units that rows inserted into the function keep live by reading them.
    ``reads`` maps a site ``(row, "before" | "after")`` to the units its rows read there.
    Each read stays live back to the last row that writes the unit unconditionally
    (regflow's kill), over the CFG regflow's liveness solves on, as it would in the program
    that carries the inserted rows. So a predicated write (``@P0 MOV R2, ...``) in between
    keeps it live. A row's entry is what is live into it, out of it or read at its sites, the
    way ``busy_at`` counts a row, so ``dead_at(live=...)`` keeps it off that row's sites.
    Liveness with the same kills is a union over the reads, so this answer and regflow's own
    together are the liveness of the program that carries the inserted rows."""
    n = fl.n
    after, before = [0] * n, [0] * n
    for (row, pos), bits in (reads or {}).items():
        (before if pos == "before" else after)[int(row)] |= int(bits)
    out = [0] * n
    if not any(after) and not any(before):
        return out
    kill = [int(x.kill) for x in fl.program.insts]
    gen = [(after[i] & ~kill[i]) | before[i] for i in range(n)]
    cfg = fl.cfg
    summary = []
    for start, end in cfg.blocks:
        g = k = 0
        for i in range(end - 1, start - 1, -1):
            g = (g & ~kill[i]) | gen[i]
            k |= kill[i]
        summary.append((g, k))

    def transfer(block, value):
        g, k = summary[block]
        return (value & ~k) | g

    def join(incoming):
        value = 0
        for _src, _kind, bits in incoming:
            value |= bits
        return value
    # the solver regflow's liveness runs (sass_sched.cfg.run_dataflow), so the edges are its own
    _block_in, block_out = fl._cfg_mod.run_dataflow(cfg, transfer, join, 0, direction="backward")
    for b, (start, end) in enumerate(cfg.blocks):
        value = block_out.get(b, 0)
        for i in range(end - 1, start - 1, -1):
            after_i = value | after[i]
            value = (after_i & ~kill[i]) | before[i]
            out[i] = after_i | value
    return out


# Rows the late wait and the deferred store never pass: collective or reconvergence rows
# whose own edges the CFG does not carry (ENDCOLLECTIVE loops back to its WARPSYNC).
COLLECTIVE_ROOTS = frozenset({"WARPSYNC", "ENDCOLLECTIVE", "BSSY", "BSYNC",
                              "BAR", "BMOV", "YIELD", "ELECT", "NANOSLEEP",
                              "BREAK", "CALL", "RET", "EXIT", "KILL",
                              "WARPGROUP", "CCTL"})
# Any root whose name says barrier, sync, collective, arrive, wait, fence or vote stops too.
_SYNC_NAME = re.compile(r"BAR|SYNC|COLLECTIVE|ARRIVE|ARV|WAIT|FENCE|VOTE|ELECT")


def stops_walk(root: str) -> bool:
    return root in COLLECTIVE_ROOTS or bool(_SYNC_NAME.search(root or ""))
