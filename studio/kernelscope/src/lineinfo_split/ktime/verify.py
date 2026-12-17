"""ktime identity gate: the instrumented function must equal
the original modulo the documented insertions.

Independent of the emitter: it drops the inserted rows from the patched listing and compares
what remains with the base, text exactly and control words exactly except the declared
mutations: a stall split on a declared donor or waiter, a wait-move dropping exactly the
declared bits, a bracket waiter's yield raised 0 -> 1 (``yield_raised``), and a read barrier
set on one of the kernel's last stores (``read_barrier_set``). Anything else refuses
``ktime_identity_gate`` at the first divergence; a positive control proves it can fail.
"""
from __future__ import annotations

import re

from rsi_core import ctrl as _ctrl
from rsi_core.sass_text import may_fall_through, never_transfers

from ..sasstext import own_ret_base
from .model import KtimeError, row_ref, rows_list, user_stall_floor
from . import reuse as _reuse
from .reuse import drop_reuse


def _patched(pi) -> str:
    """A row of the patched (shard) listing as its # column shows it: never a function row."""
    return "none" if pi is None else f"patched row {row_ref(pi)}"


# Rows whose last hex operand is a code address that moves with insertions: compared by origin,
# not value. LEPC forms a system call's return address pc-relative, so it is one (and may
# name the row after its CALL in both programs: ``_same_call_return``). A BRX/JMX literal is a
# table base relative to the next row, not a row; ``check_jump_tables`` proves it.
_TARGET_ROOTS = frozenset({"BRA", "JMP", "BSSY",
                           "CALL", "RET", "BREAK", "WARPSYNC", "LEPC"})
_LAST_HEX = re.compile(r"(0x[0-9a-fA-F]+)\s*;?\s*$")

# User rows whose read barrier the emitter may set: stores, which read their sources
# late, and whose sources nothing writes again after the last of them.
FINAL_STORE_ROOTS = frozenset({"STG", "ST", "STL", "STS"})


# A CALL's baked return address (``MOV R10, 0x200``): the immediate is the return row's pc.
_BAKED_RET_RE = re.compile(
    r"^\s*(?P<head>(?:@\S+\s+)?(?:MOV|IMAD\.MOV\.U32)\s+(?P<reg>R\d+),\s*"
    r"(?:RZ,\s*RZ,\s*)?)(?P<imm>0x[0-9a-fA-F]+|\d+)\s*;?\s*$")


def return_address_proof(texts, addrs, def_row, call_row, live_rows=None, function=None,
                         syscalls=None, indirect_targets=None, shared=None, restore=None):
    """sass-isa's return-address proof (``sass_sched.retaddr``): ``(True, registers)`` or
    ``(False, why)``; unavailable reads as unproven. A RET.REL based on the function's own
    symbol names its first pc. ``indirect_targets``: jump-table landings for the proof (a
    sass-isa predating them reads as unproven when any is given). ``shared``: one dict a caller
    keeps while it asks about several CALLs of the same rows, so the proof classifies the rows
    and walks their CFG once rather than once per CALL (retaddr's ``shared=``; a 10,056-row
    dsv4 kernel's 155 CALLs took 90 s without it). ``restore``: a dict for the proof of a CALL
    whose address the build writes back right after it (retaddr's ``restore=``, which fills
    ``restore["registers"]``); None asks the proof as it always was."""
    texts = own_ret_base(texts, addrs, function)
    try:
        from .plan import stall_modules
        mod = stall_modules("retaddr")["retaddr"]
        kw = {"indirect_targets": dict(indirect_targets)} if indirect_targets else {}
        if shared is not None:
            kw["shared"] = shared
        if restore is not None:
            kw["restore"] = restore
        return mod.proven_return_address(list(texts), [int(a) for a in addrs],
                                         def_row, call_row, live_rows=live_rows,
                                         syscalls=syscalls, **kw)
    except ValueError as e:
        # a shared context asked about other rows is the caller's bug, not an unproven CALL:
        # check_identity's last pass skips an unproven return, so reading it so would pass a
        # stale bake
        if shared is not None and _SHARED_MISMATCH in str(e):
            raise
        return False, "the return-address proof is unavailable (%s)" % e
    except Exception as e:  # noqa: BLE001
        return False, "the return-address proof is unavailable (%s)" % e


# retaddr's refusal of a shared= context built for other rows, addresses or jump tables
_SHARED_MISMATCH = "shared= was built for other rows"


def _inserted_touch_live(regs, live, base_addrs, patched_texts, patched_origins):
    """The first inserted row (patched index) running where the address is live and touching
    ``regs``, else None. An inserted row runs on the way into the next base row, so the
    address is live there exactly when ``live`` says so on entry to that row. Fails closed:
    an unreadable row touches."""
    try:
        from .plan import stall_modules
        cfgm = stall_modules("cfg")["cfg"]
    except Exception:  # noqa: BLE001
        cfgm = None
    b_row = {int(a): i for i, a in enumerate(base_addrs)}
    base_of = [None if o == "new" else b_row.get(int(o, 16)) for o in patched_origins]
    n = len(patched_texts)
    for i, t in enumerate(patched_texts):
        if patched_origins[i] != "new":
            continue
        nxt = next((base_of[k] for k in range(i + 1, n) if base_of[k] is not None), None)
        if nxt not in live:
            continue
        try:
            m = cfgm.metas_for([t])[0]
        except Exception:  # noqa: BLE001
            return i
        names = {str(x).split(".", 1)[0] for x in (m[0] or ())} | \
            {str(x).split(".", 1)[0] for x in (m[1] or ())}
        if names & regs:
            return i
    return None


def _return_aim(base_text, bi, base_texts, base_addrs, patched_texts, patched_addrs,
                patched_origins, function=None, syscalls=None, indirect_targets=None,
                shared=None):
    """``(old, aim)`` for a base row proven to bake a CALL's return address (a live CALL, the
    value only returned through, no inserted row touching it while live): its immediate and
    the one it must carry in the patched program (the pc right after that CALL there). Both
    relative to the function's first pc. None for a row baking no proven return address;
    KtimeError when an inserted row touches a proven one where it is live."""
    mb = _BAKED_RET_RE.match(base_text)
    if mb is None or patched_origins is None or base_addrs is None or patched_addrs is None:
        return None
    b0, p0 = int(base_addrs[0]), int(patched_addrs[0])
    old = int(mb.group("imm"), 0)
    r = {int(a) - b0: i for i, a in enumerate(base_addrs)}.get(old)
    # The immediate must name the row after a live CALL (one that can never call has no return
    # address, so the MOV above it is data and may not change) ...
    if (r is None or r == 0 or _root(base_texts[r - 1]) != "CALL"
            or never_transfers(base_texts[r - 1].strip().rstrip(";"))):
        return None
    # ... and be proven that CALL's return address.
    live = set()
    ok, regs = return_address_proof(base_texts, base_addrs, bi, r - 1, live, function=function,
                                    syscalls=syscalls, indirect_targets=indirect_targets,
                                    shared=shared)
    restore = None
    if not ok:
        # ... or proven it once the build writes the address back right after the CALL
        # (Emitter._write_returns_back), which the patched rows must then do.
        restore = {}
        ok, regs = return_address_proof(base_texts, base_addrs, bi, r - 1, live,
                                        function=function, syscalls=syscalls,
                                        indirect_targets=indirect_targets, shared=shared,
                                        restore=restore)
    if not ok or patched_texts is None:
        return None
    hit = _inserted_touch_live(set(regs), live, base_addrs, patched_texts, patched_origins)
    if hit is not None:
        # A proven return address touched by an inserted row while live is a broken return,
        # never "nothing to check" (an inserted MOV R6, RZ once sent a RET to pc 0).
        raise KtimeError(
            "ktime_identity_gate",
            f"inserted {_patched(hit)} ({patched_texts[hit].strip()!r}) runs where "
            f"base row {row_ref(bi)} ({base_text.strip()!r}) holds the return address "
            f"of the CALL at base row {row_ref(r - 1)} and touches it "
            f"({sorted(regs)}): the CALL would return to the wrong row")
    call_pc = int(base_addrs[r - 1])
    for pi, o in enumerate(patched_origins):
        if o != "new" and int(o, 16) == call_pc:
            aim = int(patched_addrs[pi]) - p0 + 16
            if restore is not None and aim != old and not _written_back(
                    restore["registers"], old, pi, patched_texts, patched_origins):
                # Never "nothing to check": the bake must move with its CALL, and a kernel row
                # reads the old value after the return.
                raise KtimeError(
                    "ktime_identity_gate",
                    f"base row {row_ref(bi)} ({base_text.strip()!r}) bakes the return pc of the "
                    f"CALL at base row {row_ref(r - 1)}, which moved, and a kernel row reads that "
                    f"address after the return: the patched rows right after the CALL must write "
                    f"0x{old:x} back into {sorted(restore['registers'])}, and they do not")
            return old, aim
    return None


def restore_rows(registers, baked: int) -> list:
    """The rows that write a CALL's baked return pc ``baked`` back into ``registers``."""
    return [f"MOV {r}, 0x{baked:x}" for r in sorted(registers)]


_WRITE_BACK_RE = re.compile(r"^\s*MOV\s+(?P<reg>R\d+),\s*(?P<imm>0x[0-9a-fA-F]+)\s*;?\s*$")


def _written_back(registers, baked: int, call: int, patched_texts, patched_origins) -> bool:
    """Are the patched rows right after the CALL at patched row ``call`` inserted rows that write
    ``baked`` back into exactly ``registers`` (``restore_rows``, unguarded, one per register)?"""
    got = []
    for i in range(call + 1, call + 1 + len(registers)):
        m = _WRITE_BACK_RE.match(patched_texts[i]) if i < len(patched_texts) else None
        if m is None or patched_origins[i] != "new" or int(m.group("imm"), 16) != baked:
            return False
        got.append(m.group("reg"))
    return sorted(got) == sorted(registers)


def _rebaked_return(base_text, patched_text, base_texts, base_addrs,
                    patched_addrs, patched_origins, bi=None, patched_texts=None,
                    function=None, syscalls=None, indirect_targets=None, shared=None):
    """``(old, new)`` when the only change is a proven CALL's baked return address moved to the
    row after the CALL in the patched program; None for any other difference."""
    mb = _BAKED_RET_RE.match(base_text)
    mp = _BAKED_RET_RE.match(patched_text)
    if mb is None or mp is None or bi is None:
        return None
    if mb.group("head").split() != mp.group("head").split():
        return None
    got = _return_aim(base_text, bi, base_texts, base_addrs, patched_texts, patched_addrs,
                      patched_origins, function=function, syscalls=syscalls,
                      indirect_targets=indirect_targets, shared=shared)
    if got is None:
        return None
    old, aim = got
    new = int(mp.group("imm"), 0)
    return (old, new) if new == aim else None


# ptxas's return-address row before a system routine call: it returns through R20:R21.
_SYSCALL_LEPC = re.compile(r"^\s*LEPC\s+R20,\s*(0x[0-9a-fA-F]+)\s*;?\s*$")
_SYSCALL_CALL = re.compile(r"^\s*CALL\.ABS\.NOINC\s+R\d+\s*;?\s*$")


# Rows below an LEPC the call-return pairing looks at (the edit lane's BAKED_RET_SCAN_ROWS).
_RETURN_SCAN_ROWS = 64


def _return_of_call(texts, addrs, row: int, writes=None, syscalls=None, function=None,
                    indirect_targets=None, shared=None):
    """The pc after the ``CALL.ABS.NOINC`` whose return address the ``LEPC R20`` at ``row`` is
    proven to form (the first such CALL in the window whose next row it names), or None.
    ``writes`` is unused; ``syscalls``: the EIATTR_SYSCALL_OFFSETS CALL rows (an unlisted
    CALL.ABS proves nothing). ``function``, ``indirect_targets`` (these rows' jump-table
    landings) and ``shared``: return_address_proof's, so a function with a jump table or a
    local callee's RET.REL proves the pair as the edit lane did."""
    if _SYSCALL_LEPC.match(texts[row]) is None:
        return None
    target = _lepc_target(texts[row])
    for j in range(row + 1, min(len(texts), row + 1 + _RETURN_SCAN_ROWS)):
        if _SYSCALL_CALL.match(texts[j]) is None or int(addrs[j]) + 16 != target:
            continue
        ok, _regs = return_address_proof(texts, addrs, row, j, function=function,
                                         syscalls=syscalls, indirect_targets=indirect_targets,
                                         shared=shared)
        return int(addrs[j]) + 16 if ok else None
    return None


def _looks_like_call_return(texts, addrs, row: int) -> bool:
    """Does the LEPC at ``row`` name the row after a CALL.ABS below it (proven or not)?"""
    if _SYSCALL_LEPC.match(texts[row]) is None:
        return False
    target = _lepc_target(texts[row])
    return any(_SYSCALL_CALL.match(texts[j]) is not None and int(addrs[j]) + 16 == target
               for j in range(row + 1, min(len(texts), row + 1 + _RETURN_SCAN_ROWS)))


def _lepc_target(text):
    m = _LAST_HEX.search(text)
    return int(m.group(1), 16) if m else None


def _same_call_return(want, text, bi, pi, base_texts, base_addrs,
                      patched_texts, patched_addrs, base_writes=None,
                      patched_writes=None, syscalls=None,
                      patched_origins=None, function=None, base_indirect=None,
                      patched_indirect=None, shared=None) -> bool:
    """Do the base LEPC at ``bi`` and the patched one at ``pi`` both form a system call's
    return address (the pc after that CALL in each program)? The edit lane re-aims such an
    LEPC so rows inserted after the CALL run on return; any other LEPC compares by the
    row it names. Texts must match with the target left out. ``base_indirect`` and
    ``patched_indirect``: each program's jump-table landings for its proof (the shipped
    cubin's own record for the patched one); ``shared``: the base rows' proof context."""
    if base_addrs is None or patched_addrs is None:
        return False
    tb, tp = _lepc_target(want), _lepc_target(text)
    if tb is None or tp is None:
        return False
    rb = _return_of_call(base_texts, base_addrs, bi, base_writes, syscalls=syscalls,
                         function=function, indirect_targets=base_indirect, shared=shared)
    b_pc = {int(base_addrs[k]) for k in (syscalls or ())}
    p_sys = {k for k, o in enumerate(patched_origins or ())
             if o != "new" and int(o, 16) in b_pc}
    rp = _return_of_call(patched_texts, patched_addrs, pi, patched_writes, syscalls=p_sys,
                         function=function, indirect_targets=patched_indirect)
    if rb is None or rp is None or tb != rb or tp != rp:
        return False
    hb, hp = _LAST_HEX.search(want), _LAST_HEX.search(text)
    return _same_text(want[:hb.start(1)] + "@ret" + want[hb.end(1):],
                      text[:hp.start(1)] + "@ret" + text[hp.end(1):])


def _root(text: str) -> str:
    parts = text.split()
    if not parts:
        return ""
    op = parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]
    return op.split(".")[0]


def canon_target(text: str, key_of_addr) -> str:
    """Replace a control-flow row's target address by ``key_of_addr``'s base row key, so a
    moved target still compares equal."""
    if _root(text) not in _TARGET_ROOTS:
        return text
    if _root(text) == "WARPSYNC" and ".COLLECTIVE" not in text:
        return text  # the literal is a lane mask, not a row
    if _root(text) == "RET":
        # A RET.REL's target is the base its register adds to (the function's first pc), so it
        # compares by value: a prologue before row 0 keeps it equal.
        return text
    m = _LAST_HEX.search(text)
    if not m:
        return text
    key = key_of_addr(int(m.group(1), 16))
    if key is None:
        return text
    return text[:m.start(1)] + f"@target{key}" + text[m.end(1):]


# A declared inserted branch names its target by label; the patched row carries the address.
_LABEL_TARGET = re.compile(r"`\((?P<label>[A-Za-z_][A-Za-z0-9_]*)\)\s*;?\s*$")


# Jump-table branches, ``BRX R4 -0xf0``: the immediate is the table base relative to the
# next row, so it moves with the row; ``check_jump_tables`` proves where it lands.
_INDIRECT_ROOTS = frozenset({"BRX", "BRXU", "JMX"})
_SIGNED_HEX = re.compile(r"(-?0x[0-9a-fA-F]+)\s*;?\s*$")


def _indirect_base(text: str, pc: int):
    """The base a BRX adds its entry to (pc + 16 + immediate), or None without an immediate."""
    m = _SIGNED_HEX.search(text.strip())
    return None if m is None else pc + 16 + int(m.group(1), 16)


def _indirect_canon(text: str) -> str:
    """A BRX row with its base immediate left out (the jump-table gate proves it)."""
    m = _SIGNED_HEX.search(text.strip())
    t = text.strip()
    return t if m is None else t[:m.start(1)] + "@table" + t[m.end(1):]


def check_jump_tables(base_texts, base_addrs, base_brx, base_order,
                      base_const2: bytes, patched_texts, patched_addrs,
                      patched_origins, patched_brx, patched_const2: bytes) -> dict:
    """The identity gate for jump tables: every base BRX still jumps where it did. ``*_brx``:
    {BRX row: target rows} (EIATTR_INDIRECT_BRANCH_TARGETS, proven complete); ``base_order``:
    the targets in record order with duplicates; ``*_const2``: the .nv.constant2 bytes
    holding the tables. A BRX lands on its base plus the loaded entry, so:

      * the BRX rows are the base's by origin, each naming the same case heads;
      * each base table is the one contiguous run of u32 words reading as its targets in
        record order (none or two refuses), and no two tables share a word;
      * in the shard each run's word reads, from the moved BRX's base, as the same moved
        row; every other word is unchanged and the section keeps its size.

    Pcs are relative to each program's first row. -> ``identity.jump_tables``; refuses
    ``ktime_identity_gate``."""
    def refuse(msg: str, **detail):
        raise KtimeError("ktime_identity_gate",
                         f"jump table: {msg}", {"reason": "jump_table", **detail})

    if not base_brx:
        if patched_brx:
            refuse(f"the shard has {len(patched_brx)} indirect branch(es) the "
                   "base does not")
        return {}
    if patched_origins is None or base_addrs is None or patched_addrs is None:
        refuse("the gate has no addresses or row origins to compare tables by")
    b0, p0 = int(base_addrs[0]), int(patched_addrs[0])
    b_pc = [int(a) - b0 for a in base_addrs]
    p_pc = [int(a) - p0 for a in patched_addrs]
    p_of = {int(o, 16) - b0: pi for pi, o in enumerate(patched_origins)
            if o != "new"}
    moved = {pc: p_pc[pi] for pc, pi in p_of.items()}
    site_of = {}  # base BRX row -> patched BRX row
    for b, ts in sorted(base_brx.items()):
        pi = p_of.get(b_pc[b])
        if pi is None or pi not in patched_brx:
            refuse(f"the indirect branch at base row {row_ref(b)} "
                   f"({base_texts[b].strip()!r}) has no proven counterpart in "
                   f"the shard ({_patched(pi)})", row=b)
        site_of[b] = pi
        got = set()
        for t in patched_brx[pi]:
            o = patched_origins[t]
            if o == "new":
                refuse(f"the record of base row {row_ref(b)} names inserted "
                       f"{_patched(t)}, not a case head", row=b)
            got.add(int(o, 16) - b0)
        if got != {b_pc[t] for t in ts}:
            refuse(f"the record of base row {row_ref(b)} names "
                   f"{sorted(hex(x) for x in got)} (base pcs) in the shard, "
                   f"{sorted(hex(b_pc[t]) for t in ts)} in the base", row=b)
    extra = sorted(set(patched_brx) - set(site_of.values()))
    if extra:
        refuse(f"the shard has indirect branch(es) the base does not "
               f"({_patched(extra[0])})")
    if len(base_const2) != len(patched_const2) or len(base_const2) % 4:
        refuse(f"the .nv.constant2 section is {len(base_const2)} bytes in the "
               f"base and {len(patched_const2)} in the shard")
    # Exact arithmetic on the sign-extended entry: modulo 2**32 let an immediate 4 GiB off pass.
    def sext(w: int) -> int:
        return w - (1 << 32) if w >> 31 else w
    nw = len(base_const2) // 4
    wb = [int.from_bytes(base_const2[4 * k:4 * k + 4], "little") for k in range(nw)]
    wp = [int.from_bytes(patched_const2[4 * k:4 * k + 4], "little") for k in range(nw)]
    claim = {}  # word index -> (base row, target pc)
    bases = {}
    for b in sorted(base_brx):
        order = (base_order or {}).get(b)
        if not order or set(order) != set(base_brx[b]):
            refuse(f"the record order of base row {row_ref(b)}'s table is "
                   "unknown, so the gate cannot locate its entries", row=b)
        bb = _indirect_base(base_texts[b], b_pc[b])
        pb = _indirect_base(patched_texts[site_of[b]], p_pc[site_of[b]])
        if bb is None or pb is None:
            refuse(f"the indirect branch at base row {row_ref(b)} prints no "
                   "base immediate", row=b)
        bases[b] = (bb, pb)
        want = [b_pc[t] for t in order]
        runs = [o for o in range(nw - len(want) + 1)
                if all(bb + sext(wb[o + k]) == want[k] for k in range(len(want)))]
        if len(runs) != 1:
            refuse(f"the table of base row {row_ref(b)} ({len(want)} entries) "
                   f"is {'in no' if not runs else 'in ' + str(len(runs))} "
                   "contiguous run(s) of the function's .nv.constant2, so the "
                   "gate cannot tell which words are its entries", row=b)
        for k in range(len(want)):
            if runs[0] + k in claim:
                refuse(f"the tables of base rows {row_ref(claim[runs[0] + k][0])} "
                       f"and {row_ref(b)} share .nv.constant2+0x{4 * (runs[0] + k):x}",
                       row=b)
            claim[runs[0] + k] = (b, want[k])
    for k in range(nw):
        if k not in claim:
            if wp[k] != wb[k]:
                refuse(f"the word at .nv.constant2+0x{4 * k:x} changed "
                       f"0x{wb[k]:x} -> 0x{wp[k]:x} and is no jump-table entry",
                       offset=4 * k)
            continue
        b, v = claim[k]
        pb = bases[b][1]
        want = moved.get(v)
        land = pb + sext(wp[k])
        if want is None or land != want:
            refuse(f"the entry at .nv.constant2+0x{4 * k:x} of base row "
                   f"{row_ref(b)}'s table lands on base pc 0x{v:x} in the base "
                   f"and on pc {hex(land)} in the shard, where "
                   f"that row is at {'none' if want is None else hex(want)}",
                   offset=4 * k, row=b)
    return {"sites": len(base_brx), "entries": len(claim),
            "bases": {str(b): [hex(x) for x in v] for b, v in sorted(bases.items())},
            "rows": sorted(int(b) for b in base_brx)}


def check_identity(base_texts, base_ctrl, patched_texts, patched_ctrl,
                   inserted_texts: list[str], declared_ctrl: dict,
                   patched_origins=None, base_addrs=None,
                   patched_addrs=None, baseline_gain=None,
                   inserted_labels=None, base_labels=None,
                   yield_raised=frozenset(), base_writes=None,
                   patched_writes=None, read_barrier_set=frozenset(),
                   function=None, syscalls=None, jump_table_rows=frozenset(),
                   base_indirect=None, kept_out=None, syscall_drain_bar=None,
                   reuse_cleared=frozenset(), words=None, freed_rows=frozenset(),
                   patched_indirect=None, reuse_stated=None, arch=None):
    """Compare the instrumented function with the original (rows ``base_*`` / ``patched_*``;
    ctrl rows are raw [stall, yield, wr, rd, wait(, reuse)]).

    ``inserted_texts``: every inserted row in program order (the emitter's ledger).
    ``declared_ctrl``: {base row: control} the emitter declared for touched user rows.
    ``patched_origins``: per-row provenance ("new" for inserted), authoritative for which rows
    are insertions (text alone misaligns when user code holds an identical CS2R).
    ``base_addrs`` / ``patched_addrs``: with origins, branch targets compare by the base row
    they name, even when the text is unchanged (an unmoved value whose row moved is a
    relocation failure).
    ``baseline_gain``: {base row: wait bits} the scheduler adds to the uninstrumented kernel
    when every row is pinned; a user row may gain exactly those (``gained_waits``), and
    without a baseline any gain refuses with reason "wait_gain".
    ``inserted_labels`` / ``base_labels``: the rows a declared inserted branch names by label;
    it matches by text with the label in place and by address once placed.
    ``base_indirect`` / ``patched_indirect``: each program's jump-table targets for its
    return-address proofs (the patched ones from the shipped cubin's own record); without
    them a function with a jump table proves no system call's return.
    ``jump_table_rows``: BRXs ``check_jump_tables`` proved, compared without their immediate;
    any other indirect branch compares as written.
    ``kept_out`` (a list): filled, once the gate passes, with the patched row of each base row
    in order (``check_gaps`` reads the gaps between them).
    ``syscall_drain_bar``: the lifetime entry timer's barrier; a listed system CALL may gain
    that one wait (``syscall_drains``).
    ``reuse_cleared``: base rows whose .reuse flags the emitter cleared (``Emitter._clear_reuse``):
    each compares without its .reuse marks, and its word (``words``: the base and patched
    128-bit words) must be the base word with exactly its reuse bits cleared.
    ``freed_rows``: base rows whose control word the build handed to the scheduler of record
    (repair, ``Emitter.freed``). apply-project's scheduler proved the control it shipped
    there, so any stall, yield, barrier or wait passes; the row's text and reuse bits are
    checked as every row's are.
    ``reuse_stated``: {patched row: slot mask (bit k = reuse bit 122 + k)} of the .reuse flags
    apply-project's own check cleared (``reuse.stated_clears``): such a row compares without
    its .reuse marks, and its word may lose exactly those flags of the base word and change nothing
    else, since clearing a flag never changes a result. An inserted row's flags are named by the
    reuse ports of its word on ``arch`` (_check_stated_insert), so a stated clear there needs it."""
    jump_table_rows = frozenset(int(r) for r in jump_table_rows)
    proofs: dict = {}   # every return-address proof here reads one walk of the base rows
    drains, drained = syscall_drains(syscalls, syscall_drain_bar), {}
    b_key = p_key = None
    if base_addrs is not None and patched_addrs is not None:
        b_row = {int(a): i for i, a in enumerate(base_addrs)}
        p_row = {int(a): i for i, a in enumerate(patched_addrs)}

        def b_key(addr):
            return b_row.get(addr)

        def p_key(addr):
            pi = p_row.get(addr)
            if pi is None:
                return None
            if patched_origins is not None:
                o = patched_origins[pi]
                if o == "new":
                    return f"new{pi}"
                try:
                    return b_row.get(int(o, 16))
                except (TypeError, ValueError):
                    return None
            return None
    # every stated clear must fall on a row of the shipped program, which the loop below holds to it exactly
    stray = sorted(p for p, m in (reuse_stated or {}).items()
                   if not (0 <= p < len(patched_texts) and 0 < m <= 0xF))
    if stray:
        raise KtimeError(
            "ktime_identity_gate",
            f"apply-project's .reuse check stated clears at row(s) {rows_list(stray[:8])}, which the "
            f"shipped program ({len(patched_texts)} rows) does not hold, or with a slot mask outside "
            f"0x1..0xf — an undeclared mutation")
    want_insert = list(inserted_texts)
    gained = {}
    rebaked = {}  # {base row: [old return pc, new return pc]}
    kept = []  # base-aligned patched index
    ins_seen = []
    labelled = []  # (patched index, target address, label)
    bi = 0

    def _ins_match(text, want):
        """The declared text, a labelled branch matched by text now and by address later."""
        m = _LABEL_TARGET.search(want)
        if m is None:
            return _same_text(text, want)
        h = _LAST_HEX.search(text)
        if h is None:
            # nvdisasm named the target by its own symbol (a copied RET.REL's base): compare
            # the texts as they are.
            label = m.group("label")
            declared = label in (inserted_labels or {}) or label in (base_labels or {})
            return not declared and _same_text(text, want)
        labelled.append((pi, int(h.group(1), 16), m.group("label")))
        return _same_text(text[:h.start(1)] + f"`({m.group('label')})"
                          + text[h.end(1):], want)

    for pi, text in enumerate(patched_texts):
        stated = (reuse_stated or {}).get(pi, 0)
        shipped = text
        if stated:
            text = drop_reuse(text)
        if patched_origins is not None:
            is_ins = patched_origins[pi] == "new"
            if is_ins:
                if not want_insert or not _ins_match(text, _stated_text(want_insert[0], stated)):
                    raise KtimeError(
                        "ktime_identity_gate",
                        f"origin=new {_patched(pi)} ({text.strip()!r}) does "
                        f"not match the next declared insertion "
                        f"({(want_insert[0].strip() if want_insert else None)!r})")
                if stated:
                    _check_stated_insert(pi, shipped, want_insert[0], stated,
                                         None if words is None else words[1][pi], arch)
                ins_seen.append(pi)
                want_insert.pop(0)
                continue
        elif want_insert and _same_text(text, _stated_text(want_insert[0], stated)):
            if stated:
                _check_stated_insert(pi, shipped, want_insert[0], stated,
                                     None if words is None else words[1][pi], arch)
            ins_seen.append(pi)
            want_insert.pop(0)
            continue
        if bi >= len(base_texts):
            raise KtimeError(
                "ktime_identity_gate",
                f"{_patched(pi)} ({text.strip()!r}) has no base "
                f"counterpart and is not the next declared insertion")
        want = drop_reuse(base_texts[bi]) if bi in reuse_cleared or stated else base_texts[bi]
        same = _same_text(text, want)
        if (b_key is not None and _root(want) == "LEPC"
                and _looks_like_call_return(base_texts, base_addrs, bi)):
            # A system call's return address compares only as the row after its CALL in each
            # program (the edit lane's re-aim), never by the row it named; unproven refuses.
            same = _same_call_return(want, text, bi, pi, base_texts,
                                     base_addrs, patched_texts,
                                     patched_addrs, base_writes,
                                     patched_writes, syscalls=syscalls,
                                     patched_origins=patched_origins, function=function,
                                     base_indirect=base_indirect,
                                     patched_indirect=patched_indirect, shared=proofs)
        elif bi in jump_table_rows and _root(want) in _INDIRECT_ROOTS:
            # A jump table's BRX: its immediate moves with the row; check_jump_tables proved it.
            same = _same_text(_indirect_canon(text), _indirect_canon(want))
        elif b_key is not None and _root(want) in _TARGET_ROOTS:
            same = _same_text(canon_target(text, p_key),
                              canon_target(want, b_key))
        if not same:
            rb = _rebaked_return(want, text, base_texts, base_addrs,
                                 patched_addrs, patched_origins, bi=bi,
                                 patched_texts=patched_texts, function=function,
                                 syscalls=syscalls, indirect_targets=base_indirect,
                                 shared=proofs)
            if rb is not None:
                rebaked[bi] = list(rb)
                same = True
        if not same:
            raise KtimeError(
                "ktime_identity_gate",
                f"row text diverged at base row {row_ref(bi)}: "
                f"{want.strip()!r} vs {text.strip()!r} "
                f"(next declared insertion: "
                f"{(want_insert[0].strip() if want_insert else None)!r})")
        if bi in reuse_cleared:
            _check_reuse_clear(bi, pi, words)
        if stated:
            _check_stated_clear(bi, pi, words, stated, emitter_cleared=bi in reuse_cleared)
        got = patched_ctrl[pi]
        drain = drains.get(bi, 0) & int(got[4]) & ~int(base_ctrl[bi][4])
        if drain:
            got = [*got[:4], int(got[4]) & ~drain, *got[5:]]
            drained[bi] = drain
        gain = _check_ctrl(bi, base_ctrl[bi], got,
                           declared_ctrl, baseline_gain, yield_raised,
                           read_barrier_set, _root(want), reuse_cleared, freed_rows,
                           reuse_may_clear=stated)
        if gain:
            gained[bi] = gain
        kept.append(pi)
        bi += 1
    if bi != len(base_texts):
        raise KtimeError(
            "ktime_identity_gate",
            f"only {bi} of {len(base_texts)} base rows survived")
    # Every proven return immediate, changed or not, must name the row after its CALL in the
    # patched program (an unchanged one above a moved CALL returns onto the CALL itself).
    for b, pi in enumerate(kept):
        if b in rebaked or _BAKED_RET_RE.match(base_texts[b]) is None:
            continue
        aim = _return_aim(base_texts[b], b, base_texts, base_addrs, patched_texts,
                          patched_addrs, patched_origins, function=function,
                          syscalls=syscalls, indirect_targets=base_indirect, shared=proofs)
        mp = _BAKED_RET_RE.match(patched_texts[pi])
        if aim is not None and (mp is None or int(mp.group("imm"), 0) != aim[1]):
            raise KtimeError(
                "ktime_identity_gate",
                f"base row {row_ref(b)} ({base_texts[b].strip()!r}) bakes its CALL's "
                f"return pc, and the patched row ({patched_texts[pi].strip()!r}) does "
                f"not name the row right after that CALL (0x{aim[1]:x}, relative to "
                f"the function's first pc): the CALL would return to the wrong row")
    if want_insert:
        raise KtimeError(
            "ktime_identity_gate",
            f"{len(want_insert)} declared insertions never appeared "
            f"(first: {want_insert[0].strip()!r})")
    for pi, addr, label in labelled:
        if patched_addrs is None or patched_origins is None:
            raise KtimeError(
                "ktime_identity_gate",
                f"inserted branch {_patched(pi)} names `({label}) but the gate "
                f"has no addresses to resolve it")
        tpi = {int(a): i for i, a in enumerate(patched_addrs)}.get(addr)
        want_pi = None
        if inserted_labels and label in inserted_labels:
            k = inserted_labels[label]
            want_pi = ins_seen[k] if k < len(ins_seen) else None
        elif base_labels and label in base_labels:
            brow = base_labels[label]
            for j, o in enumerate(patched_origins):
                if o != "new" and b_key is not None \
                        and b_key(int(o, 16)) == brow:
                    want_pi = j
                    break
        if want_pi is None or tpi != want_pi:
            raise KtimeError(
                "ktime_identity_gate",
                f"inserted branch {_patched(pi)} "
                f"({patched_texts[pi].strip()!r}) targets {hex(addr)} "
                f"({_patched(tpi)}), not the row `({label}) names "
                f"({_patched(want_pi)})")
    # model.user_stall_floor on the final words: a user WARPGROUP.DEPBAR with our row right
    # behind keeps its stall >= 2, whatever the scheduler's tables accept.
    inserted_at = set(ins_seen)
    for b, pi in enumerate(kept):
        floor = user_stall_floor(patched_texts[pi])
        if (floor > 1 and pi + 1 in inserted_at
                and int(patched_ctrl[pi][0]) < floor):
            raise KtimeError(
                "ktime_identity_gate",
                f"base row {row_ref(b)} ({base_texts[b].strip()!r}) keeps "
                f"stall {int(patched_ctrl[pi][0])} in front of the inserted "
                f"{_patched(pi + 1)} ({patched_texts[pi + 1].strip()!r}): a "
                f"WARPGROUP.DEPBAR "
                f"keeps {floor} before the next row (ptxas never writes "
                f"less)", {"reason": "depbar_floor", "row": b})
    declared_extra = set(declared_ctrl) - set(range(len(base_texts)))
    if declared_extra:
        raise KtimeError(
            "ktime_identity_gate",
            f"declared control changes for nonexistent base rows "
            f"{rows_list(sorted(declared_extra))}")
    if kept_out is not None:
        kept_out[:] = kept
    return {"kept": len(kept), "inserted": len(ins_seen),
            "gained_waits": gained, "rebaked_returns": rebaked,
            **({"syscall_drains": drained} if drained else {})}


def syscall_drains(syscalls, bar) -> dict:
    """The one legal wait gain on a kernel row: {listed system CALL row: 1 << bar}. The
    lifetime entry timer's variable-latency read arms ``bar``; it must land before a routine
    whose code is not in the cubin runs, so every such CALL waits on it (a wait only delays).
    Where the kernel shares the index (all six taken, the emitter's note) the wait may also
    hold the kernel's own events on it."""
    if bar is None or not 0 <= bar < 6:
        return {}
    return {int(r): 1 << bar for r in syscalls or ()}


# Roots that end the fall-through when they always transfer (``may_fall_through`` says when
# not): the gap check reads no gap past one. An unconditional CALL's next row runs after the
# callee returns.
_GAP_LEAVING_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU",
                                "RET", "EXIT", "KILL", "CALL"})


def _leaves(text: str) -> bool:
    """Does the row always transfer (unguarded, no ``.DIV`` / ``.CONV``)? A guard that may be
    false, or ``@!PT``, falls through."""
    t = text.split(";", 1)[0].strip()
    root = _root(t)
    if root not in _GAP_LEAVING_ROOTS:
        return False
    return not may_fall_through(t, root)


# The rows a gap refusal names in its message (all are in its detail).
GAP_NAMED = 4


def check_gaps(base_texts, base_ctrl, patched_texts, patched_ctrl, kept) -> dict:
    """Gap check (floor-arch's ask), on the shipped words: no issue gap between
    two kernel rows shrinks because of where ktime put its rows. A kernel row whose shipped stall
    is ``d`` below the original's (the gift) must run on its fall-through into ktime rows
    carrying at least ``d`` stall before the next kernel row. The walk stops at one of ours
    that leaves (``_leaves``), so its count is a lower bound and a short one refuses.

    Out of scope: a branch's gap to its target (the scheduler of record judges those edges), a
    kept row with no fall-through or an unconditional CALL, and the last kept row.

    ``kept``: the patched row of each base row in order (``check_identity``'s ``kept_out``).
    -> ``{"lowered", "covered"}``; refuses ``ktime_sched_verify`` with ``detail.reason =
    "gap_shrunk"`` and ``detail.rows`` (``row``, ``patched_row``, ``text``, ``stall``,
    ``shipped``, ``need``, ``cover``)."""
    kept = [int(k) for k in kept]
    if len(kept) != len(base_texts):
        raise KtimeError(
            "ktime_sched_verify",
            f"the gap check got {len(kept)} kept row(s) for {len(base_texts)} "
            f"base row(s) (a fault in ktime): it cannot read the kernel's gaps",
            {"reason": "gap_unchecked"})
    short, lowered = [], 0
    for b in range(len(kept) - 1):
        pi, nxt = kept[b], kept[b + 1]
        base, got = int(base_ctrl[b][0]), int(patched_ctrl[pi][0])
        need = base - got
        if need <= 0 or _leaves(base_texts[b]):
            continue
        lowered += 1
        cover = 0
        for q in range(pi + 1, nxt):
            cover += int(patched_ctrl[q][0])
            if _leaves(patched_texts[q]):
                break
        if cover < need:
            short.append({"row": b, "patched_row": pi,
                          "text": base_texts[b].split(";", 1)[0].strip(),
                          "stall": base, "shipped": got, "need": need,
                          "cover": cover})
    if short:
        named = "; ".join(
            f"{row_ref(r['row'])} `{r['text']}` stall {r['stall']} -> {r['shipped']}, "
            f"ktime's rows behind it carry {r['cover']} of the {r['need']} cycle(s)"
            for r in short[:GAP_NAMED])
        more = (f"; +{len(short) - GAP_NAMED} more (detail.rows)"
                if len(short) > GAP_NAMED else "")
        raise KtimeError(
            "ktime_sched_verify",
            f"{len(short)} of the kernel's row(s) ship a lower stall than the "
            f"original with fewer of ktime's cycles behind them on the "
            f"fall-through, so the gap to the next kernel row shrank (THE "
            f"GAP CHECK): {named}{more}",
            {"reason": "gap_shrunk", "rows": short})
    return {"lowered": lowered, "covered": lowered}


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.split()).rstrip(";") == " ".join(b.split()).rstrip(";")


def _check_reuse_clear(bi, pi, words) -> None:
    """A row whose reuse flags ktime cleared ships its base word with only those bits cleared,
    apart from the scheduling fields ``_check_ctrl`` compares: nvdisasm prints neither every
    instruction bit nor the flags, so its text cannot show that."""
    if words is None:
        raise KtimeError("ktime_identity_gate",
                         f"base row {row_ref(bi)}: ktime cleared its reuse flags, and the gate "
                         f"has no instruction words to check that nothing else changed")
    old, new = int(words[0][bi]), int(words[1][pi])
    off = ((old ^ new) & ~_ctrl.SCHED_MASK) ^ (old & _ctrl.REUSE_MASK)
    if off:
        raise KtimeError("ktime_identity_gate",
                         f"base row {row_ref(bi)}: clearing its reuse flags changed bit(s) "
                         f"{[i for i in range(128) if off >> i & 1]} of its word, which only "
                         f"bits {_ctrl.CTRL_FIELDS['reuse']} (start, width) may — an undeclared "
                         f"mutation")


def _stated_text(text: str, stated: int) -> str:
    """A declared row's text as a row whose flags apply-project's check cleared compares: without .reuse."""
    return drop_reuse(text) if stated else text


def _check_stated_clear(bi, pi, words, stated: int, emitter_cleared: bool = False) -> None:
    """A row whose .reuse flags apply-project's check says it cleared ships its base word with exactly
    those flags (``stated``, a slot mask) cleared: each was set in the base word and is clear in the shipped one,
    and no other bit differs, apart from the scheduling fields ``_check_ctrl`` compares. A stated clear that did
    not happen refuses, as on an inserted row (_check_stated_insert). On a row whose flags the emitter cleared
    too (``emitter_cleared``, _check_reuse_clear: every reuse bit goes and nothing else changes), each stated
    slot must still be one the base word set."""
    if words is None:
        raise KtimeError("ktime_identity_gate",
                         f"base row {row_ref(bi)}: apply-project's .reuse check cleared flags of it, and the "
                         f"gate has no instruction words to check that nothing else changed")
    old, new = int(words[0][bi]), int(words[1][pi])
    shift = _ctrl.CTRL_FIELDS["reuse"][0]
    bits = (stated & 0xF) << shift
    missing = bits & ~(old & ~new)
    if missing:
        raise KtimeError("ktime_identity_gate",
                         f"base row {row_ref(bi)}: apply-project's .reuse check stated the clear of slot(s) "
                         f"{_slots(stated & 0xF)}, and its word does not show it: the base word sets "
                         f"{_slots(old >> shift & 0xF)}, the shipped word {_slots(new >> shift & 0xF)} — an "
                         f"undeclared mutation")
    if emitter_cleared:
        return
    off = ((old ^ new) & ~_ctrl.SCHED_MASK) & ~bits
    if off:
        raise KtimeError("ktime_identity_gate",
                         f"base row {row_ref(bi)}: apply-project's .reuse check cleared flag(s) of it, and "
                         f"its word also changed bit(s) {[i for i in range(128) if off >> i & 1]}, which "
                         f"no clear it stated covers — an undeclared mutation")


def _slots(mask: int) -> str:
    return "".join("ABCD"[k] for k in range(4) if mask >> k & 1) or "none"


def _check_stated_insert(pi, shipped: str, declared: str, stated: int, word, arch) -> None:
    """An inserted row whose .reuse flags apply-project's check says it cleared is held as a base row is,
    slot by slot, from what the gate has of it: the declared text and the shipped word (``word``). Each declared
    mark's slot is the shipped word's reuse port that reads the mark's register (reuse.marked_slots over
    reuse.word_ports: the schema's ports for the word's variant on ``arch``, plus PRMT's C port, whose mark the
    decoder may not print), and where two ports read it, the mark's place among the printed operands that name
    it keeps them apart. The word may set no slot the
    declared text does not flag, and the declared slots it no longer sets must be exactly the stated ones
    (``stated``, a slot mask). The texts already match without their marks (check_identity)."""
    ports = None if word is None else _reuse.word_ports(arch, int(word), shipped)
    flagged = None if ports is None else _reuse.marked_slots(declared, ports)
    nibble = None if word is None else int(word) >> _ctrl.CTRL_FIELDS["reuse"][0] & 0xF
    why = None
    if word is None:
        why = "the gate has no instruction word of it"
    elif ports is None:
        why = "the arch's schema gives no reuse ports for its word"
    elif flagged is None:
        why = ("a .reuse mark of the declared insertion names a register no reuse port of its word reads, or one "
               "that several ports read while the text prints it another number of times")
    elif nibble & ~flagged:
        why = "its word sets the .reuse flag(s) in slot(s) %s, which the declared insertion does not" % _slots(
            nibble & ~flagged)
    elif flagged & ~nibble != stated & 0xF:
        why = ("it lost the declared .reuse flag(s) in slot(s) %s, and apply-project's check stated the clear of "
               "slot(s) %s" % (_slots(flagged & ~nibble), _slots(stated & 0xF)))
    if why:
        raise KtimeError("ktime_identity_gate",
                         f"origin=new {_patched(pi)} ({shipped.strip()!r}): apply-project's .reuse check cleared "
                         f"flag(s) of this inserted row ({declared.strip()!r}), and {why} — an undeclared "
                         f"mutation")


def _check_ctrl(bi, base, got, declared_ctrl, baseline_gain=None,
                yield_raised=frozenset(), read_barrier_set=frozenset(),
                base_root: str = "", reuse_cleared=frozenset(), freed_rows=frozenset(),
                reuse_may_clear: int = 0):
    """-> the wait bits this row gained (0 when unchanged). ``yield_raised``: rows whose yield
    the emitter raised to 1 on purpose. ``read_barrier_set``: the kernel's last stores
    whose read barrier went from none (7) to an index; no other barrier may change.
    ``reuse_cleared``: rows whose reuse bits must ship clear; every other row keeps its own.
    ``freed_rows``: rows whose control the scheduler of record set (check_identity).
    ``reuse_may_clear``: the slot mask of this row's reuse bits apply-project's check cleared
    (check_identity's ``reuse_stated``): exactly those bits go, and none appears. On a row the emitter
    cleared, every stated bit must be one the base row set."""
    base5, got5 = list(base[:5]), list(got[:5])
    reuse_b = base[5] if len(base) > 5 else 0
    reuse_g = got[5] if len(got) > 5 else 0
    stated_ok = reuse_may_clear and reuse_g & ~reuse_b == 0 and reuse_b & ~reuse_g == reuse_may_clear
    emitter_ok = bi in reuse_cleared and reuse_g == 0 and reuse_may_clear & ~reuse_b == 0
    if (reuse_b != reuse_g or reuse_may_clear) and not emitter_ok and not stated_ok:
        raise KtimeError(
            "ktime_identity_gate",
            f"base row {row_ref(bi)}: reuse bits changed {reuse_b:#x} -> "
            f"{reuse_g:#x} — only a clear the emitter declared (a row of ours that "
            f"had to go inside the row's reuse window) or exactly the clear apply-project's "
            f"check stated ({reuse_may_clear:#x}) may change them, so this is an undeclared "
            f"mutation")
    if bi in freed_rows:
        return 0
    if bi in declared_ctrl:
        want = list(declared_ctrl[bi][:5])
        gain = _wait_gain(bi, want, got5, baseline_gain)
        if got5[:4] + [got5[4] & ~gain] != want:
            raise KtimeError(
                "ktime_identity_gate",
                f"base row {row_ref(bi)}: control {got5} does not match the "
                f"DECLARED replacement {want}")
        # The declared change must be a legal class: a stall change, wait bits removed,
        # or a waiter's yield raised 0 -> 1; never lowered, and no barrier field moves.
        yield_ok = want[1] == base5[1] or (
            base5[1] == 0 and want[1] == 1 and bi in yield_raised)
        rd_ok = want[3] == base5[3] or (
            bi in read_barrier_set and base5[3] == 7 and 0 <= want[3] <= 5
            and base_root in FINAL_STORE_ROOTS)
        if want[2] != base5[2] or not rd_ok or not yield_ok:
            raise KtimeError(
                "ktime_identity_gate",
                f"base row {row_ref(bi)}: declared change touches yield/barrier "
                f"fields ({base5} -> {want}) — only stall, wait-bit "
                f"removal, yield 0 -> 1 on a bracket waiter and a read "
                f"barrier set on one of the kernel's last stores are "
                f"legal mutations")
        if want[4] & ~base5[4]:
            raise KtimeError(
                "ktime_identity_gate",
                f"base row {row_ref(bi)}: declared change ADDS wait bits "
                f"({base5[4]:#x} -> {want[4]:#x})")
        return gain
    if got5 == base5:
        return 0
    gain = _wait_gain(bi, base5, got5, baseline_gain)
    if got5[:4] + [got5[4] & ~gain] != base5:
        raise KtimeError(
            "ktime_identity_gate",
            f"base row {row_ref(bi)}: control changed {base5} -> {got5} with no "
            f"declaration")
    return gain


def _wait_gain(bi, want, got, baseline_gain):
    """Wait bits ``got`` carries beyond ``want``, if the scheduler's baseline drift allows them
    all; else refuse."""
    gain = got[4] & ~want[4]
    if not gain:
        return 0
    if baseline_gain is None:
        raise KtimeError(
            "ktime_identity_gate",
            f"base row {row_ref(bi)}: wait bits gained ({want[4]:#x} -> "
            f"{got[4]:#x}); no scheduler baseline to judge them against",
            {"reason": "wait_gain", "row": bi, "bits": gain})
    allowed = int(baseline_gain.get(bi, 0))
    if gain & ~allowed:
        raise KtimeError(
            "ktime_identity_gate",
            f"base row {row_ref(bi)}: wait bits gained ({want[4]:#x} -> "
            f"{got[4]:#x}) beyond the scheduler's own baseline drift "
            f"({allowed:#x}) — the instrumentation provoked a wait on a "
            f"user row",
            {"reason": "wait_gain", "row": bi, "bits": gain,
             "baseline": allowed})
    return gain


def verify_entry_timer_fixed(texts, controls, unit: str, stamp_reg: str,
                             scratch=None, readers: int = 1) -> int:
    """Entry timer (detailed capture) on the shipped rows: the timer is read exactly once by
    the fixed-latency ``CS2R.32 X, SR_GLOBALTIMERLO`` (X = ``unit``, or ``scratch`` for a UR
    unit) beside the entry stamp (the clock read into ``stamp_reg`` up to three rows before,
    or the row after on a branch-target row 0); a UR unit's one ``R2UR`` follows within three
    rows with nothing writing the scratch between; then only the exit block's ``readers``
    gathers touch the unit (the dual copy's lifetime tail reads it again), none writing
    it, waiting on the writer's barrier if it arms one. -> the first reader's row; refuses
    ``ktime_identity_gate`` otherwise."""
    def clean(t):
        return t.split(";")[0].strip()

    def dest(t):
        parts = t.replace(",", " ").split()
        if parts and parts[0].startswith("@"):  # a guarded row
            parts = parts[1:]
        return parts[1] if len(parts) > 1 else None
    texts = [clean(t) for t in texts]
    x = scratch if unit.startswith("UR") else unit
    if x is None:
        raise KtimeError("ktime_identity_gate",
                         "entry timer: a UR unit names no scratch R")
    reads = [i for i, t in enumerate(texts)
             if t == f"CS2R.32 {x}, SR_GLOBALTIMERLO"]
    if len(reads) != 1:
        raise KtimeError("ktime_identity_gate",
                         f"entry timer: {len(reads)} CS2R.32 reads of the "
                         f"global timer into {x}, not one")
    i = reads[0]
    if not any(texts[j].endswith("SR_CLOCKLO") and dest(texts[j]) == stamp_reg
               for j in range(max(0, i - 3), min(len(texts), i + 2))
               if j != i):
        raise KtimeError("ktime_identity_gate",
                         "entry timer: the global timer read is not beside "
                         f"the entry clock read into {stamp_reg}")
    w = i
    if unit.startswith("UR"):
        movs = [j for j in range(i + 1, min(len(texts), i + 4))
                if texts[j] == f"R2UR {unit}, {x}"]
        if len(movs) != 1:
            raise KtimeError("ktime_identity_gate",
                             f"entry timer: no R2UR {unit}, {x} right "
                             f"behind the read")
        w = movs[0]
        if any(dest(texts[j]) == x for j in range(i + 1, w)):
            raise KtimeError("ktime_identity_gate",
                             f"entry timer: {x} is written between the read "
                             f"and its R2UR")
    pat = re.compile(rf"(?<![A-Za-z0-9_]){unit}(?![0-9])")
    cls, k = re.match(r"([A-Z]+)(\d+)$", unit).groups()
    # An odd unit is the high half of the pair below it: ``.64`` operands name only the low.
    low = f"{cls}{int(k) - 1}" if int(k) % 2 else None
    pair = (re.compile(rf"(?<![A-Za-z0-9_]){low}\.64\b") if low else None)
    mov64_hi = (re.compile(rf"(?:@!?P[0-6]\s+)?MOV\.64 R\d+, {low}") if low else None)

    def touches(t):
        if pat.search(t):
            return True
        if pair is None:
            return False
        if pair.search(t) or (mov64_hi is not None and mov64_hi.fullmatch(t)):
            return True
        op = (t.split()[1] if t.startswith("@") and len(t.split()) > 1
              else t.split()[0] if t.split() else "")
        return ((".64" in op or ".WIDE" in op)
                and dest(t) == low)
    # a gather is a move of the unit into a bank (epilogue.gather_move, or sm_120a MOV.64):
    # predicated in the 4-lane fast path, writing only its bank (never unit itself).
    mov64_alt = rf"|MOV\.64 R\d+, (?:{unit}|{low})" if low else rf"|MOV\.64 R\d+, {unit}"
    gather = re.compile(
        rf"(?:@P[0-6]\s+)?(?:(?:MOV|IMAD\.U32|IMAD\.MOV\.U32) R\d+, (?:RZ, RZ, )?{unit}{mov64_alt})"
    )

    def _writes_unit(t):
        d = dest(t)
        if d == unit:
            return True
        if low and d == low and "MOV.64" in t:
            return True
        return False

    touch = [j for j, t in enumerate(texts) if touches(t)]
    if len(touch) != 1 + readers or touch[0] != w or \
            not all(gather.fullmatch(texts[j]) and not _writes_unit(texts[j]) for j in touch[1:]):
        raise KtimeError("ktime_identity_gate",
                         f"entry timer: {unit} is touched by rows "
                         f"{rows_list(touch[:6])}, not by its write at {row_ref(w)} and the "
                         f"exit block's {'one gather' if readers == 1 else f'{readers} gathers'}")
    r = touch[1]
    bar = controls[w][2]
    if 0 <= bar < 6 and not any(controls[j][4] >> bar & 1
                                for j in range(w + 1, r + 1)):
        raise KtimeError("ktime_identity_gate",
                         f"entry timer: no row waits on barrier {bar} "
                         f"between the write of {unit} and its reader")
    return r
