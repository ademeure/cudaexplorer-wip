"""What a function tree reads before it writes it (its live-ins), where its return addresses come from, and what
its template's kernel has written when it calls it.

The tree analyses walk each function once, backwards over its own rows, and read a call through its callee's
summary: what the callee needs at its entry, what it may write and what it surely writes. So what one caller keeps
across a call never leaks into the callee's other callers, as it would in a walk that follows each RET back to
every row after a call of it.

The liveness reads guards. A fact is a register and the condition under which a later row reads it: a read under
``@!P0`` makes its register live only while P0 is clear, a write under ``@!P0`` leaves its register live before it
only while P0 is set, and a row that writes P0 makes the facts that hang on it unconditional, or settles them when
it writes a constant (ptxas sets P0 with ``PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x8`` before each loop that moves a
per-thread value into a uniform register under ``@P0``). A row that never runs (``@!PT``) has no effect. A row no
register reading covers refuses.

A compare that ANDs its result with a predicate (``ISETP.GE.AND P0, PT, R19, R7, !P0``) reads its registers only
while that predicate holds, and one that ORs it, only while it fails.

A uniform register is the warp's, so a lane's guard decides only whether the warp writes it: ``@P0 R2UR UR8, R4``
writes UR8 when P0 holds in any lane that runs it. ``ELECT P0, URZ, PT`` (ptxas's elect.sync, whatever its mask) sets
P0 in exactly one of the lanes that run it, and every one of them runs the next row of its block too, unless
that row is a call or an exit, a ``WARPSYNC`` other than ``.ALL`` (``.EXCLUSIVE`` may run a subset of them), or a
branch leaves or lands between (``WARPSYNC.ALL`` and ``BSYNC``, which wait for other lanes, only add lanes). So
an ``@P0 R2UR`` in the ELECT's block, with no row between that writes P0, writes its uniform registers for the
warp (``_warp_writes``): ptxas moves an elected lane's operands of a bulk copy so, and reads them unguarded
after (``UBLKCP [UR8]``, or under ``VOTEU.ANY`` of P0). So does one after a convergence region that every one of
those lanes leaves together through its BSYNC (``_region``: ptxas's branch around a fence it cannot guard). Any
other lane predicate (a compare of the lane id, a guarded ELECT, an ELECT's predicate rewritten, a row past a
branch or a join) keeps its guard.

The scheduler of record's reading orders rows, so it may name registers a row's values do not depend on; the
composer reads those rows by their values (``exact``: an R2P's mask, an indexed LDC's one index register). And a
predicate read that both a try-wait's write and its function's entry value may reach refuses (``_stale_wait``).

Stack slots are facts too: every function spills into the one frame its program allocates, from an R1 none of
them moves, so ``S<offset>`` names the same word in a function and its callers. A load the walk cannot place
(``LDL R2, [R16]``) reads ``ALL_SLOTS``; a store it cannot place, or a part of a word, may write a slot but kills none.

The control flow is ptxas's: a conditional branch (a guard, or a condition operand as in ``BRA.U !UP0``,
``BRA.DIV UR4`` and ``BRA.CONV UR4``) also falls through, a guarded BRX too, and a collective region
(``WARPSYNC.COLLECTIVE R10, label`` ... ``ENDCOLLECTIVE``) may branch to its label, and its end goes back to its
WARPSYNC.COLLECTIVE and on to the label, as the scheduler of record reads it (sass_sched/CFG.md).

The liveness still over-reads where ptxas computes one predicate twice (``ISETP.GT.AND P2, PT, R31, 0x9, PT``
before a guarded load and again before its guarded use) or reads one it then ignores (``PLOP3.LUT P1, PT, P1, P0,
PT, 0xf2, 0x2f``, whose P1 matters only where the next row writes P1 again). So the contract refuses the live-ins
that the template's kernel, or a function it calls first, may have written at every call of the function
(``template_writes``), since a function could be taking those from its template, and reports the others. A BSYNC
resumes where the scheduler of record pairs it with the BSSYs of its convergence barrier (``Fn._resume``).
"""
from __future__ import annotations

import contextlib
import contextvars
import heapq
import re

from kerneltools.compose import sass as S
from kerneltools.compose.source import Refused
from rsi_core.sass_text import never_runs  # noqa: F401 (contract.py reads it from here too)

_GUARD = re.compile(r"^@(!?)(U?P[0-7T])\s+")
_ALWAYS = {"RZ", "URZ", "PT", "UPT"}
_PRED = re.compile(r"U?P[0-6]")
ALL_SLOTS = "S*"          # a load or store off R1 the walk cannot place: any stack slot
_SLOT = re.compile(r"S(?:\d+|\*)")
_LOCAL = re.compile(r"^(?:@!?U?P[0-7T]\s+)?(LDL|STL)((?:\.[A-Z0-9]+)*)\s+(?:(R\d+|RZ),\s+)?\[([^\]]*)\]"
                    r"(?:,\s+(R\d+|RZ))?\s*;?$")
_OPCODE = re.compile(r"^(?:@!?U?P[0-7T]\s+)?(\S+?);?(?:\s|$)")
_ALWAYS_BRA = re.compile(r"BRA(?:\.U)?\s+-?0x[0-9a-f]+\s*;?")     # a branch with no condition operand


def is_slot(holder: str) -> bool:
    return bool(_SLOT.fullmatch(holder))


def meets(holder: str, written) -> bool:
    """Whether ``written`` may hold what ``holder`` names (``ALL_SLOTS`` meets every slot)."""
    if holder in written:
        return True
    if not is_slot(holder):
        return False
    return ALL_SLOTS in written or (holder == ALL_SLOTS and any(is_slot(h) for h in written))


def local_slots(text: str):
    """A local load's or store's ``(kind, slots, whole)``: the words off R1 it touches, ``{ALL_SLOTS}`` when its
    address is not R1 plus a constant, and whether it covers each word whole; None for any other row."""
    m = ("LDL" in text or "STL" in text) and _LOCAL.match(text)
    if not m:
        return None
    kind, mods, addr = m.group(1), m.group(2).split("."), m.group(4).replace(" ", "")
    nbytes = next((n for mod, n in (("U8", 1), ("S8", 1), ("U16", 2), ("S16", 2), ("64", 8), ("128", 16))
                   if mod in mods), 4)
    at = re.fullmatch(r"R1(?:\+(0x[0-9a-f]+))?", addr)
    if not at:
        return kind, frozenset({ALL_SLOTS}), False
    off = int(at.group(1) or "0", 16)
    return kind, frozenset(f"S{w}" for w in range(off & ~3, off + nbytes, 4)), nbytes % 4 == 0 and off % 4 == 0


def guard_of(text: str):
    """``(predicate, negated)`` of a row's guard, or None for a row that always runs."""
    m = _GUARD.match(text)
    if not m or m.group(2) in ("PT", "UPT"):
        return None
    return (m.group(2), m.group(1) == "!")


def falls_through(text: str) -> bool:
    """Whether the row after ``text`` can run next without a branch to it: the one rule of the composer's control
    flow, a walk landing's placement and verify's normal mode. Every row falls through but an unguarded ``RET``,
    ``EXIT``, ``BRX``, ``BRXU`` or ``JMP``-family row and an unguarded ``BRA`` with no condition operand (``BRA
    0x40``, ``BRA.U 0x40``): ``BRA.U !UP0, 0x40``, ``BRA.DIV UR4, 0x40`` and ``BRA.CONV UR4, 0x40`` fall through
    when their condition fails, and a row that never runs (``@!PT``) to the row after it."""
    if never_runs(text) or guard_of(text) is not None:
        return True
    op = S.root(text)
    if op == "BRA":
        return not _ALWAYS_BRA.fullmatch(text.strip())
    return op not in ("RET", "EXIT", "BRX", "BRXU", "JMP", "JMX", "JMXU")


#: ``R2P PR, Rn[.Bk], mask``: each Pi whose bit i the mask sets takes bit 8k + i of Rn, and the other predicates keep
#: their values (measured on silicon: sass-isa/tools/stall/P2R_SEMANTICS.md). The scheduler of record reads the
#: whole bank as well, since the move reads it at issue and a predicate write still in flight then is lost (its
#: KNOWN_DEFECTS D58): that orders the rows but moves no value, so the composer reads Rn and the guard alone.
_R2P = re.compile(r"^(?:@!?(P[0-6])\s+)?R2P\s+PR,\s+(R\d+|RZ)(?:\.B[1-3])?,\s+(0x[0-9a-f]+)\s*;?$")
#: ``LDC Rd, c[bank][Ra+imm]``: the index is the one 32-bit register Ra, whatever the width (nvdisasm -plr leaves Ra+1
#: out of use there), while the scheduler of record's reading of a byte load (``LDC.U8``, its rw_synth tier) names Ra+1
_LDC = re.compile(r"^(?:@!?(P[0-6])\s+)?LDC(\.(?:U8|S8|U16|S16|64))?\s+R(\d+),\s+c\[0x[0-9a-f]+\]"
                  r"\[(R\d+)(?:\+0x[0-9a-f]+)?\]\s*;?$")


def exact(text: str):
    """``(reads, writes)`` of a row whose values the scheduler of record's reading moves less exactly than the
    composer needs (``_R2P``, ``_LDC``), or None. An R2P mask with a bit above bit 6 gets None, so the row keeps the
    scheduler of record's reading, which refuses it: those bits were measured on sm_120a alone."""
    m = _R2P.match(text.strip())
    if m:
        mask = int(m.group(3), 16)
        if mask > 0x7f:
            return None
        return (frozenset({m.group(1), m.group(2)} - {None} - _ALWAYS),
                frozenset(f"P{i}" for i in range(7) if mask >> i & 1))
    m = _LDC.match(text.strip())
    if m:
        d = int(m.group(3))
        return (frozenset({m.group(1), m.group(4)} - {None} - _ALWAYS),
                frozenset(f"R{d + i}" for i in range(2 if m.group(2) == ".64" else 1)))
    return None


def reader(arch: str):
    """``text -> (reads, writes)`` for the composer: the scheduler of record's register reading
    (``sched.row_rw``), where it is exact (``exact`` reads the rest), and for a row its learned tables do not vouch
    for, the operand model's own rule (the reader's classifier, ``module.classify``, under the same tables; a guess
    still reads None)."""
    from kerneltools.sassedit import sched
    sched.stall_on_path()
    rw = sched.row_rw(arch)
    seen = {}

    def read(text):
        if text not in seen:
            got = exact(text) or rw(text)
            if got is None:
                try:
                    g = rw.module.classify(text.strip().rstrip(";").strip(), allow_guess=False)
                    got = (frozenset(g.reads) - _ALWAYS, frozenset(g.writes) - _ALWAYS) if g.tier == "rule" else None
                except Exception:   # noqa: BLE001 - sass_rw's refusal of a guess: no reading
                    got = None
            seen[text] = got
        return seen[text]
    return read


# -- the functions of a tree and their own rows --------------------------------------------------------------------

def jump_targets(src) -> dict:
    """``{BRX offset: [target offsets]}`` from the source kernel's jump-table records."""
    from rsi_core import nvinfo_tables
    info = src.section(".nv.info." + src.kernel)
    return {branch: [t for run in runs for t in run]
            for branch, runs in nvinfo_tables.branch_targets(nvinfo_tables.records(info)).items()}


class Fn:
    """One function: its rows (source rows), each row's successors inside it, and its calls. ``where`` names the
    tree or kernel in a refusal."""

    def __init__(self, src, where, f, targets):
        self.f, self.name, self.texts = f, f.name, src.texts
        self.rows = list(range(f.offset // S.ROW, (f.offset + f.size) // S.ROW))
        first, last = self.rows[0], self.rows[-1]
        self.calls = {}                 # row -> the callee's offset
        self.succ = {}
        self.dead = set()               # the rows that never run (``@!PT``)
        self.rets = []                  # the RET rows
        self.effects = {}               # reader -> each row's effects under it (``_effects``)
        region = None                   # (row, label) of the WARPSYNC.COLLECTIVE whose region is open here
        bsync = False                   # whether a BSYNC needs the scheduler of record's pairing (``_resume``)

        def dest(r, text):
            m = re.search(r"\s(-?0x[0-9a-f]+)\s*;?$", text)
            if not m:
                raise Refused(f"{where}: a branch the composer cannot read: {text!r}")
            d = (r * S.ROW + int(m.group(1), 16)) // S.ROW
            if not first <= d <= last:
                raise Refused(f"{where}: row 0x{r * S.ROW:x} branches out of its function: {text!r}")
            return d

        for r in self.rows:
            text = src.texts[r]
            op = S.root(text)
            opcode = _OPCODE.match(text).group(1) if text else ""
            nxt = [r + 1] if r < last and falls_through(text) else []
            if op == "RET":
                self.rets.append(r)
            bsync = bsync or op == "BSYNC"
            if never_runs(text):
                self.dead.add(r)
                out = nxt
            elif op == "CALL":
                target = src.call_target(r)
                if target is None:
                    raise Refused(f"{where}: row 0x{r * S.ROW:x} is a call the composer cannot follow: {text!r}")
                self.calls[r] = target
                out = nxt                                   # the callee returns to the row after the call
            elif op in ("RET", "EXIT"):
                out = nxt
            elif op == "BRA":
                out = [dest(r, text)] + nxt
            elif op in ("BRX", "BRXU"):
                got = targets.get(r * S.ROW)
                if not got:
                    raise Refused(f"{where}: row 0x{r * S.ROW:x} is an indirect branch with no jump-table record")
                out = [t // S.ROW for t in got]
                if any(not first <= d <= last for d in out):
                    raise Refused(f"{where}: the jump table of row 0x{r * S.ROW:x} leaves its function")
                out += nxt
            elif opcode == "WARPSYNC.COLLECTIVE":   # the scheduler of record's edges (sass_sched/CFG.md)
                if region is not None:
                    raise Refused(f"{where}: row 0x{r * S.ROW:x} opens a collective region inside the one open at "
                                  f"0x{region[0] * S.ROW:x}, a shape the composer does not pair: {text!r}")
                region = (r, dest(r, text))
                out = nxt + [region[1]]
            elif op == "ENDCOLLECTIVE":
                # ptxas lays the region out as its WARPSYNC, its body, its ENDCOLLECTIVE, then its label
                if region is None or guard_of(text) is not None or r >= region[1]:
                    raise Refused(f"{where}: row 0x{r * S.ROW:x} ends a collective region the composer did not see "
                                  f"open before its label: {text!r}")
                out, region = nxt + list(region), None
            elif op in ("JMP", "JMX", "JMXU", "CALLABS", "JCAL"):
                raise Refused(f"{where}: row 0x{r * S.ROW:x} transfers control in a way the composer does not "
                              f"model: {text!r}")
            else:
                out = nxt
            self.succ[r] = out
        if bsync:
            self._resume(where, targets)
        self.pred = {r: [] for r in self.rows}
        for r, js in self.succ.items():
            for j in js:
                self.pred[j].append(r)

    def _resume(self, where, targets) -> None:
        """Give each BSYNC the rows it may resume at, as the scheduler of record pairs it (sass_sched/CFG.md): the
        targets of its convergence barrier's BSSYs whose arming reaches it, where a guarded BSSY kills no earlier
        arming, and a BSSY that a diverged sibling path may run first counts too, since a barrier is the warp's.
        The function is read alone: a RET ends its path, and a call returns to the row after it (ptxas gives a
        callee other barriers than those its caller holds across the call). A BSYNC its entry reaches that the
        pairing cannot resolve (a path there arms nothing, a BMOV sets the barrier, or a transfer the scheduler
        cannot follow comes first) refuses."""
        from kerneltools.sassedit import sched
        from rsi_core.sass_text import absolute_targets
        sched.stall_on_path()
        from sass_sched.cfg import bsync_resume, metas_for
        first, texts = self.rows[0], []
        for r in self.rows:
            text, op = self.texts[r], S.root(self.texts[r])
            if op in ("RET", "CALL"):
                guard = _GUARD.match(text)
                text = (guard.group(0) if guard else "") + ("EXIT" if op == "RET" else "NOP")
            texts.append(text)
        addrs = [r * S.ROW for r in self.rows]
        ctx = [t.split(";", 1)[0].strip() for t in absolute_targets(texts, addrs)]
        tables = {r - first: tuple(t // S.ROW - first for t in targets[r * S.ROW])
                  for r in self.rows if S.root(self.texts[r]) in ("BRX", "BRXU") and r * S.ROW in targets}
        try:
            pairing = bsync_resume(ctx, addrs, metas_for(ctx), landings=tables)
        except Exception as e:   # noqa: BLE001 - a row the scheduler's classifier cannot read: no pairing
            raise Refused(f"{where}: the scheduler of record cannot pair its BSYNCs: {e}") from None
        for k, (resume, _unknown) in pairing.items():
            r = first + k
            self.succ[r] = self.succ[r] + sorted({first + j for j in resume} - set(self.succ[r]))
        reached, work = {first}, [first]
        while work:
            for j in self.succ[work.pop()]:
                if j not in reached:
                    reached.add(j)
                    work.append(j)
        unknown = sorted(first + k for k, (_ts, un) in pairing.items() if un and first + k in reached)
        if unknown:
            r = unknown[0]
            bar = re.search(r"\bB\d+\b", self.texts[r])
            moved = [k for k in self.rows if bar and S.root(self.texts[k]) == "BMOV"
                     and re.search(rf"\b{bar.group(0)}\b", self.texts[k])]
            if moved:
                raise Refused(f"{where}: row 0x{r * S.ROW:x} waits on {bar.group(0)}, which row "
                              f"0x{moved[0] * S.ROW:x} moves through a register ({self.texts[moved[0]]!r}), as "
                              f"ptxas saves a barrier the function holds across a call whose callee it gave the "
                              f"same barrier; the scheduler of record's pairing follows no arming through a "
                              f"register, so where the BSYNC resumes is unknown: "
                              f"{self.texts[r]!r}")
            raise Refused(f"{where}: row 0x{r * S.ROW:x} waits on a convergence barrier that the scheduler "
                          f"of record cannot pair with its arming (a path there arms nothing, or a transfer it "
                          f"cannot follow comes first), so where it resumes is unknown: {self.texts[r]!r}")


#: ``{(source, offset): Fn}`` while ``kept`` runs, else None
_KEPT = contextvars.ContextVar("compose_live_kept", default=None)


@contextlib.contextmanager
def kept():
    """While the block runs, build each function's ``Fn`` once and read its rows' effects once (``_effects``), for
    analyses that walk one tree several times (``link.inspect``): building one asks the scheduler of record to pair
    its BSYNCs. Nothing outlives the block, so a compose holds one tree's functions at a time."""
    if _KEPT.get() is not None:
        yield
        return
    token = _KEPT.set({})
    try:
        yield
    finally:
        _KEPT.reset(token)


def functions(src, where, entries) -> list:
    """The functions reachable from ``entries`` (offsets), callees before callers. A call cycle refuses: no summary
    can be read first. Inside ``kept``, each function's ``Fn`` is built once."""
    targets = jump_targets(src)
    by_offset = {f.offset: f for f in src.functions}
    fns, order, state, built = {}, [], {}, _KEPT.get()

    def visit(off):
        if state.get(off) == "done":
            return
        if off not in by_offset:
            raise Refused(f"{where}: a call to 0x{off:x}, which is no function's first row")
        if state.get(off) == "open":
            raise Refused(f"{where}: {by_offset[off].name} is called within a call cycle")
        state[off] = "open"
        fns[off] = built.get((src, off)) if built is not None else None
        if fns[off] is None:
            fns[off] = Fn(src, where, by_offset[off], targets)
            if built is not None:
                built[(src, off)] = fns[off]
        for callee in sorted(set(fns[off].calls.values())):
            visit(callee)
        state[off] = "done"
        order.append(fns[off])

    for off in entries:
        visit(off)
    return order


def _effects(where, fn, read):
    """Each row of ``fn``: (guard, reads, writes, may, warp): the registers and stack slots it reads, those it writes
    whole (under its guard), those it may write, and the uniform registers it writes for the warp whatever its lane's
    guard (``_warp_writes``). A RET reads both words of its return address. Read once per function and reader, since
    each analysis of a tree reads them (callers never change them)."""
    if read not in fn.effects:
        fn.effects[read] = _read_effects(where, fn, read)
    return fn.effects[read]


def _read_effects(where, fn, read):
    out = {}
    for r in fn.rows:
        text = fn.texts[r]
        if r in fn.dead:
            out[r] = (None, set(), set(), set(), frozenset())
            continue
        got = read(text)
        if got is None:
            raise Refused(f"{where}: the register model cannot read row 0x{r * S.ROW:x}: {text!r}")
        reads, writes = set(got[0]) - _ALWAYS, set(got[1]) - _ALWAYS
        m = S.RET_REL.match(text)
        if m:
            k = int(m.group("reg")[1:])
            reads |= {f"R{k}", f"R{k + 1}"}
        may = set(writes)
        local = local_slots(text)
        if local and local[0] == "LDL":
            reads |= local[1]
        elif local:
            may |= local[1]
            if local[2]:
                writes |= local[1]
        out[r] = (guard_of(text), reads, writes, may, _warp_writes(fn, out, r, writes))
    return out


_ELECT = re.compile(r"^ELECT\s+(P[0-6]),\s+(?:URZ|UR\d+),\s+PT\s*;?$")
#: rows the elected lane's walk stops at, though no edge of the walk leaves them: a call, whose callee may rewrite
#: the predicate or exit, and a return, an exit, a kill or a trap, after which a lane may not run the next row (a
#: row that waits for other lanes, BSYNC or WARPSYNC.ALL, only adds lanes)
_LEAVE = {"CALL", "RET", "EXIT", "KILL", "BPT"}
#: the waits that may run a subset of the lanes that reach them, so the elected lane may not be among those that run
#: the row after: WARPSYNC.EXCLUSIVE, which ptxas emits for an elect.sync of a mask known only at run time, and,
#: since ptxas never puts one between an ELECT and its R2URs, any WARPSYNC but .ALL
_NARROWS = re.compile(r"^(?:@!?U?P[0-6T]\s+)?WARPSYNC(?!\.ALL\b)")


def _warp_writes(fn, eff, r, writes) -> frozenset:
    """The uniform registers row ``r``, an ``@P R2UR``, writes for the warp: those of ``writes`` when P holds in at
    least one lane that runs the row, because an unguarded ``ELECT P, URx, PT`` set it in exactly one lane earlier
    and every row between (``eff``) leaves P alone and runs on every lane that ran the one before it (no edge leaves
    it or lands after it, and it is no call or exit), or is a convergence region all those lanes leave together
    (``_region``)."""
    guard = guard_of(fn.texts[r])
    if S.root(fn.texts[r]) != "R2UR" or guard is None or guard[1] or not re.fullmatch(r"P[0-6]", guard[0]):
        return frozenset()
    k = r
    while True:
        opened = _region(fn, eff, k, guard[0]) if S.root(fn.texts[k]) == "BSYNC" else None
        if opened is not None:
            k = opened
        elif fn.pred[k] == [k - 1] and fn.succ[k - 1] == [k]:
            k -= 1
        else:
            return frozenset()
        if k in fn.dead:
            continue
        if guard[0] in eff[k][3]:
            elect = _ELECT.match(fn.texts[k])
            return frozenset(w for w in writes if w.startswith("UR")) if elect and elect.group(1) == guard[0] \
                else frozenset()
        if S.root(fn.texts[k]) in _LEAVE or _NARROWS.match(fn.texts[k]):
            return frozenset()


_BSYNC = re.compile(r"^BSYNC(?:\.RECONVERGENT)?\s+(B\d+)\s*;?$")
#: the rows a region the elected lane's walk skips may not hold besides ``_LEAVE``: those that arm, wait on or leave a
#: convergence barrier, or change which lanes run together
_REGROUP = {"BSSY", "BSYNC", "BREAK", "BMOV", "WARPSYNC", "ENDCOLLECTIVE"}


def _region(fn, eff, b, pred):
    """The row of the ``BSSY`` that opens the convergence region the unguarded ``BSYNC`` at row ``b`` closes, when
    every lane that runs that BSSY leaves the region through ``b`` only, all together, with ``pred`` as it was: no
    edge lands inside from outside or leaves but to ``b``, and no row inside writes ``pred``, leaves (``_LEAVE``)
    or regroups the lanes (``_REGROUP``). The BSYNC then waits for every lane the BSSY armed. ptxas compiles a
    branch around a row it cannot guard so (``@e fence.proxy.async.global`` under an elected lane's predicate:
    ``BSSY.RECONVERGENT B0``, ``@!P0 BRA``, ``FENCE.VIEW.ASYNC.G``, ``BSYNC.RECONVERGENT B0``). None for any other
    shape."""
    m = _BSYNC.match(fn.texts[b].strip())
    if not m:
        return None
    opens = re.compile(rf"BSSY(?:\.RECONVERGENT)?\s+{m.group(1)},")
    s = next((k for k in range(b - 1, fn.rows[0] - 1, -1) if opens.match(fn.texts[k])), None)
    if s is None or fn.succ[s] != [s + 1]:
        return None
    if any(not s <= p < b for k in range(s + 1, b + 1) for p in fn.pred[k]):
        return None
    for k in range(s + 1, b):
        if any(not s < j <= b for j in fn.succ[k]):
            return None
        if k not in fn.dead and (pred in eff[k][3] or S.root(fn.texts[k]) in _LEAVE | _REGROUP):
            return None
    return s


def _backward(fn, step):
    """A backward fixpoint over ``fn``'s rows: ``step(row, after) -> before``; ``before`` of every row."""
    before = {r: frozenset() for r in fn.rows}
    work = list(fn.rows)
    queued = set(work)
    while work:
        r = work.pop()
        queued.discard(r)
        after = frozenset().union(*(before[j] for j in fn.succ[r]))
        got = frozenset(step(r, after))
        if got != before[r]:
            before[r] = got
            for p in fn.pred[r]:
                if p not in queued:
                    queued.add(p)
                    work.append(p)
    return before


# -- liveness --------------------------------------------------------------------------------------------------------

def _must_write(fn, eff, callee_must) -> frozenset:
    """The registers ``fn`` writes on every path from its entry to a RET: its unguarded writes, and the
    uniform registers an elected lane writes for the warp (``_warp_writes``)."""
    must_in = {fn.rows[0]: frozenset()}                 # a row absent from it is not reached yet
    work = [fn.rows[0]]
    while work:
        r = work.pop()
        guard, _reads, writes, _may, warp = eff[r]
        out = set(must_in[r]) | warp
        if guard is None:
            out |= writes
            if r in fn.calls:
                out |= callee_must[fn.calls[r]]
        for j in fn.succ[r]:
            new = frozenset(out) if j not in must_in else must_in[j] & frozenset(out)
            if new != must_in.get(j):
                must_in[j] = new
                work.append(j)
    rets = [must_in[r] for r in fn.rets if r in must_in]
    return frozenset.intersection(*rets) if rets else frozenset()


_PLOP3_CONST = re.compile(r"^U?PLOP3\.LUT\s+(U?P[0-6]),\s+U?PT,\s+(!?)U?PT,\s+(!?)U?PT,\s+(!?)U?PT,\s+(0x[0-9a-f]+),")


def constant_predicate(text: str):
    """``(predicate, value)`` for a row that sets a predicate to a constant: a PLOP3 of PT and !PT only."""
    m = _PLOP3_CONST.match(text)
    if not m:
        return None
    a, b, c = (0 if neg else 1 for neg in m.group(2, 3, 4))
    return m.group(1), bool(int(m.group(5), 16) >> (4 * a + 2 * b + c) & 1)


_SETP = re.compile(r"^U?[IFD]SETP\.(?:[A-Z0-9]+\.)*?(AND|OR)\s+U?P[0-6T],\s+U?P[0-6T],\s+[^,]+,\s+[^,]+,"
                   r"\s+(!?)(U?P[0-6])\s*;?$")


def compare_condition(text: str):
    """For a compare that combines its result with a predicate (not an .EX one): the condition under which its
    compared registers matter, ``(P, negated)``. AND with a clear predicate, or OR with a set one, gives the
    same result whatever they hold."""
    m = _SETP.match(text)
    if not m or ".EX" in text.split()[0]:
        return None
    op, neg, pred = m.groups()
    holds = bool(neg)                    # (P, negated) holds while P is not negated: here, while the operand is set
    return (pred, holds) if op == "AND" else (pred, not holds)


def _settle(facts, preds, const):
    """The facts before a row that writes the predicates ``preds``: a fact that hangs on one of them becomes
    unconditional, unless the row sets that predicate to a constant ``(predicate, value)``, which keeps the facts
    it satisfies and drops the others. A fact's condition ``(P, negated)`` holds while P is ``not negated``."""
    out = set()
    for reg, g in facts:
        if g is None or g[0] not in preds:
            out.add((reg, g))
        elif const is None or const[0] != g[0]:
            out.add((reg, None))
        elif const[1] != g[1]:
            out.add((reg, None))
    return out


def _guarded_write(facts, writes, guard):
    """The facts before a row that writes ``writes`` only while ``guard`` holds."""
    unless = (guard[0], not guard[1])
    out = set()
    for reg, g in facts:
        if reg not in writes or (g is not None and g != guard):
            out.add((reg, g))
        elif g is None:
            out.add((reg, unless))          # live before the row only while the row does not write it
    return out


def _trywait(text: str) -> bool:
    """A try-wait of an mbarrier phase (``SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR6+0x1000], R0``), which ptxas
    compiles in a loop that tries again until the phase completes: a one-shot test (``SYNCS.PHASECHK.TRANS64``,
    mbarrier.test_wait) is none."""
    m = _OPCODE.match(text)
    return bool(m) and "TRYWAIT" in m.group(1).split(".")[1:]


def _apart(cond, guard) -> bool:
    """Whether no lane holds both conditions: the same predicate, one set and one clear."""
    return cond is not None and guard is not None and cond[0] == guard[0] and cond[1] != guard[1]


def _holds(cond, known):
    """Whether a condition ``(P, negated)``, which holds while P is ``not negated``, holds in every lane (True), in
    none (False) or perhaps in some (None), where each predicate of ``known`` holds its constant ``(P, value)``. No
    condition (None) holds in every lane."""
    if cond is None or (cond[0], not cond[1]) in known:
        return True
    return False if cond in known else None          # (P, negated) in known: P holds the value that fails it


def _edges(fn, r) -> list:
    """Each successor of row ``r`` with the condition a lane that goes there holds: a guarded ``BRA`` with no
    condition operand goes to its target while its guard holds and on to the next row while it fails. Every other
    edge holds none (None)."""
    text, guard = fn.texts[r], guard_of(fn.texts[r])
    if guard is None or not _ALWAYS_BRA.fullmatch(_GUARD.sub("", text).strip()):
        return [(j, None) for j in fn.succ[r]]
    target, *rest = fn.succ[r]
    assert rest in ([], [r + 1]), "Fn lists a branch's target first, then the row after it"
    return [(target, guard)] + [(j, (guard[0], not guard[1])) for j in rest]


def _stale_wait(where, fn, eff, live_in, must, may) -> None:
    """Refuse a read in ``fn`` of a predicate that both a try-wait of ``fn`` and ``fn``'s entry value may reach.
    ptxas 13.5 miscompiles a whole-program mbarrier wait so: the join after the wait reads a predicate that only its
    retry loop writes, so on the fast path it takes what the function's caller left, whatever that caller writes
    first (SASS_COMPOSE.md section 3.1). A one-shot test of the phase is no try-wait, and a try-wait in a
    callee reaches no read of its caller's.

    A walk forward from ``fn``'s entry carries two things to each row. ``known``: the predicates that hold a
    constant ``(P, value)`` on every path there. A constant write that runs in every lane (``constant_predicate``)
    adds one, any other write of it removes it, and a join keeps what its paths agree on. A row whose guard a known
    constant decides runs in every lane or in none, and a branch edge a known constant rules out is not followed.
    ``reaching``: which write of each predicate a try-wait of ``fn`` writes may reach the row, as facts
    ``(predicate, origin, condition)``, the origin being the try-wait's row or None for the entry's value, and the
    condition a guard ``(P, negated)`` that holds in every lane where that write reaches, or None. A write of the
    predicate under the fact's condition ends the fact, one under another guard leaves it holding where that guard
    fails, a write of the condition's predicate drops the condition, and a guarded branch's two edges each add their
    own. A call reads what its callee reads first (``live_in``) and writes what it surely writes (``must``). A row
    keeps the first fact the walk brings it for each predicate, condition and kind of origin (the entry, or a
    try-wait): a refusal needs only that some try-wait and the entry reach a read, and so a row changes a bounded
    number of times, however many try-waits and rows there are and in whatever order the walk meets them."""
    waits = {r: {p for p in eff[r][2] if _PRED.fullmatch(p)} for r in fn.rows
             if r not in fn.dead and _trywait(fn.texts[r])}
    waited = set().union(*waits.values())
    if not waited:
        return

    def step(r, known, facts):
        """The constants known after row ``r`` and the facts that leave it."""
        guard, _reads, sure_writes, may_writes, _warp = eff[r]
        runs = r not in fn.dead and _holds(guard, known)
        if runs is False:
            return known, facts                         # the row runs in no lane
        if r in fn.calls:
            sure_writes, may_writes = sure_writes | must[fn.calls[r]], may_writes | may[fn.calls[r]]
        writes_under = None if runs else guard          # every lane, or only where the guard holds
        out = []                                        # in order, so the first fact of each kind is the same each run
        for p, origin, cond in facts:
            if p in sure_writes and not _apart(cond, writes_under):
                if writes_under is None or cond == writes_under:
                    continue                            # the row writes p in every lane the fact holds in
                cond = (guard[0], not guard[1])         # the fact holds on only where the row skips its write
            out.append((p, origin, cond))
        out += [(p, r, guard) for p in sorted(waits.get(r, ()))]
        const = constant_predicate(_GUARD.sub("", fn.texts[r])) if runs else None
        known = frozenset({c for c in known if c[0] not in may_writes} | ({const} if const else set()))
        return known, [(p, origin, None if cond is not None and cond[0] in may_writes else cond)
                       for p, origin, cond in out]

    # rows in their order, each queued once: a join hears from the arms above it before the walk goes past it, so the
    # walk seldom takes a row twice
    known = {fn.rows[0]: frozenset()}
    reaching = {fn.rows[0]: {(p, None, True): (p, None, None) for p in sorted(waited)}}
    work, queued = [fn.rows[0]], {fn.rows[0]}
    while work:
        r = heapq.heappop(work)
        queued.discard(r)
        after, out = step(r, known[r], list(reaching[r].values()))
        for j, taken in _edges(fn, r):
            if _holds(taken, after) is False:
                continue                                # a known constant rules the edge out
            facts = reaching.setdefault(j, {})
            before = (known.get(j), len(facts))
            known[j] = known[j] & after if j in known else after
            for p, origin, cond in out:
                if not _apart(cond, taken):
                    cond = taken if cond is None else cond
                    facts.setdefault((p, cond, origin is None), (p, origin, cond))     # the first of its kind stays
            if (known[j], len(facts)) != before and j not in queued:
                queued.add(j)
                heapq.heappush(work, j)
    for r in sorted(reaching):
        guard = eff[r][0]
        if _holds(guard, known[r]) is False:
            continue                                    # the row runs in no lane, so it reads nothing
        reads = set(eff[r][1]) | (live_in[fn.calls[r]] if r in fn.calls else set())
        if guard is not None:
            reads.add(guard[0])
        for p in sorted(reads & waited):
            under = None if guard is None or guard[0] == p else guard   # a row reads its own guard in every lane
            got = {origin for q, origin, cond in reaching[r].values() if q == p and not _apart(cond, under)}
            if None in got and len(got) > 1:
                wait = min(got - {None})
                raise Refused(f"{where}: in {fn.name}, row 0x{r * S.ROW:x} ({fn.texts[r]!r}) may read the {p} that "
                              f"the try-wait at row 0x{wait * S.ROW:x} ({fn.texts[wait]!r}) writes, or, on a path "
                              f"from {fn.name}'s entry that writes no {p} first, the {p} its caller left, which is "
                              f"how ptxas 13.5 miscompiles a whole-program mbarrier wait (the join after the wait "
                              f"reads a predicate only its retry loop writes, #5606): the composed function would "
                              f"take what its program left in {p}")


def live_ins(tree, read) -> frozenset:
    """The registers and stack slots the tree may read before writing them, from its entry. A function of the tree
    whose try-wait's predicate its entry value may reach too refuses first (``_stale_wait``)."""
    live_in, must, may = {}, {}, {}
    for fn in functions(tree.source, tree.name, [tree.entry.offset]):
        eff = _effects(tree.name, fn, read)
        must[fn.f.offset] = _must_write(fn, eff, must)
        may[fn.f.offset] = _may_write(fn, eff, may)
        _stale_wait(tree.name, fn, eff, live_in, must, may)

        def step(r, after, eff=eff, fn=fn):
            guard, reads, writes, _may, warp = eff[r]
            callee = fn.calls.get(r)
            written = writes | (may[callee] if callee is not None else frozenset())
            preds = {w for w in written if _PRED.fullmatch(w)}
            if preds:
                after = _settle(after, preds, constant_predicate(fn.texts[r]) if guard is None else None)
            if callee is not None:
                reads, writes = live_in[callee], must[callee]
            if guard is None:
                when = compare_condition(fn.texts[r]) if callee is None else None
                return ({(reg, g) for reg, g in after if reg not in writes}
                        | {(reg, None if when is None or _PRED.fullmatch(reg) else when) for reg in reads})
            after = {(reg, g) for reg, g in after if reg not in warp}
            return _guarded_write(after, writes, guard) | {(reg, guard) for reg in reads} | {(guard[0], None)}

        before = _backward(fn, step)
        live_in[fn.f.offset] = frozenset(reg for reg, _g in before[fn.rows[0]])
    return live_in[tree.entry.offset]


class _Rows:
    """A range of rows that is no symbol's function: a kernel's own rows."""

    def __init__(self, offset, size, name):
        self.offset, self.size, self.name = offset, size, name


def kernel_rows(src, where) -> Fn:
    """The kernel's own rows, before its functions, as one ``Fn``."""
    if src.unit[0] == 0:
        raise Refused(f"{where} has no rows of its own before its functions")
    return Fn(src, where, _Rows(0, src.unit[0], src.kernel), jump_targets(src))


def template_writes(src, entry: int, read) -> list:
    """For each call of the function at offset ``entry`` in its template's kernel, the registers and stack slots
    that the kernel, or a function it calls, may write on some path from the kernel's entry to that call.

    The contract accepts a function's live-ins only when one call site's set holds none of them (``meets``). At that
    call they all hold the launch's leftovers on every path, and ptxas compiled the one copy of the function for
    that call too (it cannot prove a call behind a test of the kernel's own params unreachable), so the function's
    behaviour cannot hang on them. A live-in that each of two calls leaves unset only in turn proves nothing: the
    function may read each only on the paths its own call takes. A template therefore calls each function a
    second time where nothing is written: first thing, behind such a test."""
    where = f"{src.path}: {src.kernel}"
    kernel = kernel_rows(src, where)
    eff = _effects(where, kernel, read)
    may = {}
    for fn in functions(src, where, sorted(set(kernel.calls.values()))):
        may[fn.f.offset] = _may_write(fn, _effects(where, fn, read), may)
    sites = [r for r, callee in kernel.calls.items() if callee == entry]
    if not sites:
        raise Refused(f"{where} never calls the function at 0x{entry:x} from its own rows")
    written = {kernel.rows[0]: frozenset()}             # what may have been written before each row runs
    work = [kernel.rows[0]]
    while work:
        r = work.pop()
        out = written[r] | eff[r][3] | (may[kernel.calls[r]] if r in kernel.calls else frozenset())
        for j in kernel.succ[r]:
            new = written.get(j, frozenset()) | out
            if new != written.get(j):
                written[j] = new
                work.append(j)
    unreached = [site for site in sites if site not in written]
    if unreached:
        raise Refused(f"{where}: the walk from the kernel's entry reaches no path to its call of the function at "
                      f"0x{entry:x} at row 0x{unreached[0] * S.ROW:x}, so what the template sets there is unknown")
    return [written[site] for site in sites]


# -- where return addresses come from --------------------------------------------------------------------------------

_COPY = re.compile(r"^(?:@!?U?P[0-7T]\s+)?(?:MOV|IMAD\.MOV\.U32|IMAD\.MOV)\s+(R\d+),\s+(?:RZ,\s+RZ,\s+)?(R\d+)\s*;?$")
_SPILL = re.compile(r"^(?:@!?U?P[0-7T]\s+)?STL(?:\.(64|128))?\s+\[R1(?:\+(0x[0-9a-f]+))?\],\s+(R\d+)\s*;?$")
_FILL = re.compile(r"^(?:@!?U?P[0-7T]\s+)?LDL(?:\.LU)?(?:\.(64|128))?\s+(R\d+),\s+\[R1(?:\+(0x[0-9a-f]+))?\]\s*;?$")


def _slots(off, width, reg):
    """``{S<offset>: register}`` for the words a spill or fill of ``width`` bits moves between R1+off and ``reg``."""
    k, n = int(reg[1:]), int(width or 32) // 32
    return {f"S{off + 4 * j}": f"R{k + j}" for j in range(n)}


def _may_write(fn, eff, callee_may) -> frozenset:
    """Every register and stack slot ``fn`` or a callee of it may write."""
    out = set()
    for r in fn.rows:
        out |= eff[r][3]
        if r in fn.calls:
            out |= callee_may[fn.calls[r]]
    return frozenset(out)


def return_sources(tree, read) -> tuple:
    """``(bakes, entry)``: the rows (from the tree's start) whose literal becomes a return address, and what holds
    the tree's own return address at its entry (registers and ``S<offset>`` stack slots off R1).

    Each function's walk starts at its RETs from their registers and goes back through copies (MOV, IMAD.MOV),
    spills and fills off R1 (STL, LDL of any width), and calls, which add what the callee needs at its entry; a
    caller's holder that the callee may write refuses. A holder written by a literal is a bake; written in any
    other way, or under a guard, it refuses. A literal that only looks like a return address (``MOV R0, 0x400``,
    the shared window, at a row where a call happens to return) is no bake, because no RET reads it."""
    needs, may, bakes = {}, {}, set()
    for fn in functions(tree.source, tree.name, [tree.entry.offset]):
        eff = _effects(tree.name, fn, read)
        may[fn.f.offset] = _may_write(fn, eff, may)

        def refuse(r, why, fn=fn):
            raise Refused(f"{tree.name}: row 0x{r * S.ROW:x} {why}: {fn.texts[r]!r}")

        def step(r, after, fn=fn, eff=eff):
            text = fn.texts[r]
            before = set(after)
            if r in fn.dead:
                return before
            if r in fn.calls:
                callee = fn.calls[r]
                hit = sorted(h for h in after if meets(h, may[callee]))
                if hit:
                    refuse(r, f"calls a function that may write {', '.join(hit)}, which hold(s) a return address "
                              f"across the call")
                return before | needs[callee]
            if S.root(text) == "RET":
                m = S.RET_REL.match(text)
                if not m:
                    refuse(r, "is a return the composer cannot read")
                return before | {m.group("reg")}
            if not after:                                      # nothing held: a row that is no call or RET adds none
                return before
            lit, copy, spill, fill = S.MOV_LIT.match(text), _COPY.match(text), _SPILL.match(text), _FILL.match(text)
            moves = {}                                         # holder written by this row -> where its value came from
            if lit and lit.group("reg") in after:
                moves = {lit.group("reg"): None}
            elif copy and copy.group(1) in after:
                moves = {copy.group(1): copy.group(2)}
            elif spill:
                moves = {slot: reg for slot, reg in _slots(int(spill.group(2) or "0", 16), spill.group(1),
                                                           spill.group(3)).items() if slot in after}
            elif fill:
                moves = {reg: slot for slot, reg in _slots(int(fill.group(3) or "0", 16), fill.group(1),
                                                           fill.group(2)).items() if reg in after}
            else:
                written = set(eff[r][2]) & after
                if S.root(text) == "STL":   # a store off R1 the walk cannot place may hit a held slot
                    written |= {h for h in after if h[0] == "S"}
                if written:
                    refuse(r, f"writes {', '.join(sorted(written))}, which becomes a return address the composer "
                              f"cannot relocate")
            if moves and guard_of(text) is not None:
                refuse(r, f"writes {', '.join(sorted(moves))}, which becomes a return address, under a guard")
            for holder, origin in moves.items():
                before.discard(holder)
                if origin is None:
                    bakes.add(r)
                else:
                    before.add(origin)
            return before

        before = _backward(fn, step)
        needs[fn.f.offset] = before[fn.rows[0]]
    base = tree.start // S.ROW
    return frozenset(r - base for r in bakes), needs[tree.entry.offset]
