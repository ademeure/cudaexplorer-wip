"""Program model, verdicts, caching helpers, and per-row register read/write/kill helpers.

Pure, standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from ..sass_text import PCREL_RE, definite_writes
from .tokens import (
    _ADDR_ONLY,
    _ALL_REGS,
    _ANY_REG,
    _CONTROL_ROOTS,
    _FULL_WIDTH_RE,
    _INDIRECT_ROOTS,
    _NEVER,
    _RESOLVABLE_ROOTS,
    _SURE_WRITES_GUARD,
    _TRAILING_HEX,
    _VECTOR_LOAD_ROOTS,
    _VECTOR_WIDTH,
    CALL_ROOTS,
    PRIVATE_ATOM_ROOTS,
    PRIVATE_STORE_ROOTS,
    _guard_pred,
    guard_text,
    opcode_root,
)

#: a row reading: ``text -> (reads, writes)``, None for a row it cannot read
RowRW = Callable[[str], Optional[Tuple[FrozenSet[str], FrozenSet[str]]]]


def _once(prog, name: str, compute):
    """``compute()`` kept on ``prog``: a whole-program fact, found once however many pairs are
    judged on it (a program is not edited once judged). A raise keeps nothing."""
    if name not in prog.__dict__:
        object.__setattr__(prog, name, compute())
    return prog.__dict__[name]


def _per_pair(prog, pristine, name: str, compute):
    """``_once`` for a fact of the (edited, original) pair, kept for the original last judged."""
    got = prog.__dict__.get("_pair_facts")
    if got is None or got[0] is not pristine:
        got = (pristine, {})
        object.__setattr__(prog, "_pair_facts", got)
    if name not in got[1]:
        got[1][name] = compute()
    return got[1][name]


@dataclass(frozen=True)
class Verdict:
    waivable: bool
    why: str                       # the reason, always set
    detail: dict = field(default_factory=dict)


def _no(why: str, **detail) -> Verdict:
    return Verdict(False, why, detail)


def _no_row(row: int, why: str) -> Verdict:
    return _no(why, row=row)


@dataclass(frozen=True)
class _Window:
    """The rows one recheck branch inspects, both ends included: ``lo..hi`` edited, ``lo0..hi0``
    pristine; ``cover``/``cover0`` a cover's covering row. Each branch computes it once and its
    per-row checks read it, so ``pair_window`` returns what the deciding branch used."""
    lo: int
    hi: int
    lo0: int
    hi0: int
    cover: Optional[int] = None
    cover0: Optional[int] = None

    def rows(self) -> FrozenSet[int]:
        return frozenset(range(self.lo, self.hi + 1))


class Unread(Exception):
    """A row whose registers the program's reading (``Program.rw``) cannot name: nothing that rests
    on it is waived."""

    def __init__(self, text: str, why: str = ""):
        super().__init__(text)
        self.text, self.why = text, why


def _failed(prog, exc: Unread) -> Unread:
    """``exc``, counted on ``prog`` (failed_readings) before it is raised."""
    prog.__dict__["_failed_reads"] = prog.__dict__.get("_failed_reads", 0) + 1
    return exc


def failed_readings(*progs) -> int:
    """How many register readings of these programs' rows have failed (Unread) so far. A fact found
    while the count stood still rests only on readings that succeeded, which reads_writes keeps, so
    finding it again gives the same answer and it may be kept; one found past a failure is found
    again next time, so a reading that fails once and then succeeds is retried."""
    return sum(p.__dict__.get("_failed_reads", 0) for p in progs)


@dataclass
class Program:
    """One program as the waiver reads it; the fields are described in core/README.md. It caches
    what it derives from its rows (successors, liveness, the kept edges against a pristine): build
    a new one rather than changing rows in place after a judge."""
    texts: Sequence[str]
    pcs: Sequence[Optional[int]]
    stall: Sequence[int]
    wbar: Sequence[Optional[int]]
    rbar: Sequence[Optional[int]]
    wait: Sequence[int]
    addrs: Optional[Sequence[int]] = None
    resolved: Optional[Dict[int, Sequence[int]]] = None
    inserted_write_dead: bool = False
    inserted_stores_private: bool = False
    rw: Optional[RowRW] = None
    #: Only caller-owned inserted private stores (pc None, permitted root).
    #: Empty claims nothing; original or other instrumenters' stores refuse.
    private_store_rows: frozenset = field(default_factory=frozenset)
    #: the BPT.TRAP rows the caller proved never return (sass_sched.cfg.noreturn_traps, the
    #: scheduler of record's proof): each ends its path. Any other trap falls through.
    noreturn_traps: frozenset = field(default_factory=frozenset)
    #: {row: CALL row} of the rows that bake that CALL's return address, which the caller proved
    #: (sass_sched.retaddr.waiver_facts): an edit that moves the rows moves the address with them
    return_defs: Mapping[int, int] = field(default_factory=dict)
    #: on the original only: each row's live-in registers by the scheduler's liveness (regflow over
    #: sass_sched's CFG, which ktime plans its registers on), asked on first need; it, or its
    #: answer, None when it cannot say. The write rule trusts it where its own reading of the
    #: original cannot decide, and the verdict says so (core/README.md).
    sched_live_in: Optional[Callable[[], Optional[Sequence[FrozenSet[str]]]]] = None
    _by_pc: Dict[int, int] = field(default_factory=dict, repr=False)
    _rw_memo: Dict[str, tuple] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        # Its rows are fixed here: each whole-program fact is found once and kept (_once), so an
        # edit after a judgment must be a new Program, never a stale fact. A plain list (every
        # caller's) becomes a tuple, so an in-place edit raises; a sequence type of a caller's
        # own (a test's counting list) is kept as given.
        for name in ("texts", "pcs", "stall", "wbar", "rbar", "wait"):
            if type(getattr(self, name)) is list:
                setattr(self, name, tuple(getattr(self, name)))
        if type(self.resolved) is dict:
            # a None (or any non-list) landing stays as given: _resolved_ok reads it as unproven
            self.resolved = MappingProxyType({k: tuple(v) if type(v) is list else v
                                              for k, v in self.resolved.items()})
        n = len(self.texts)
        for name in ("pcs", "stall", "wbar", "rbar", "wait"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"Program.{name} has {len(getattr(self, name))} "
                                 f"entries for {n} rows")
        if self.addrs is None:
            self.addrs = (tuple(self.pcs) if all(p is not None for p in self.pcs)
                          else tuple(16 * k for k in range(n)))
        elif len(self.addrs) != n:
            raise ValueError(f"Program.addrs has {len(self.addrs)} entries "
                             f"for {n} rows")
        elif type(self.addrs) is list:
            self.addrs = tuple(self.addrs)
        by_pc: Dict[int, int] = {}
        for k, pc in enumerate(self.pcs):
            if pc is None:
                continue
            if pc in by_pc:
                raise ValueError(f"Program.pcs names pc 0x{pc:x} twice (rows "
                                 f"{by_pc[pc]} and {k}): a row's identity is "
                                 "its original pc, so the program is ambiguous")
            by_pc[pc] = k
        self._by_pc = by_pc
        self.return_defs = MappingProxyType({int(k): int(c) for k, c in
                                             dict(self.return_defs or {}).items()})
        rows = frozenset(int(k) for k in (self.private_store_rows or ()))
        for k in sorted(rows):
            if not 0 <= k < n:
                raise ValueError(f"Program.private_store_rows names row {k}, "
                                 f"which the program does not have ({n} rows)")
            if self.pcs[k] is not None:
                raise ValueError(
                    f"Program.private_store_rows names row {k} "
                    f"({self.texts[k]!r}), a row of the original program: only "
                    "an inserted store can be claimed private")
            if opcode_root(self.texts[k]) not in PRIVATE_STORE_ROOTS:
                raise ValueError(
                    f"Program.private_store_rows names row {k} "
                    f"({self.texts[k]!r}), which is no private store "
                    f"({'/'.join(sorted(PRIVATE_STORE_ROOTS))})")
        self.private_store_rows = rows

    def row_of(self, pc: int) -> Optional[int]:
        return self._by_pc.get(pc)

    def _resolved_ok(self, k: int) -> bool:
        got = (self.resolved or {}).get(k)
        if not got or _roots(self)[k] not in _RESOLVABLE_ROOTS:
            return False        # (a transfer that lands nowhere is no proof)
        try:
            return all(0 <= int(t) < len(self.texts) for t in got)
        except (TypeError, ValueError):
            return False

    def has_indirect_branch(self) -> bool:
        """An indirect branch, or a RET or register-target CALL whose landing nobody proved
        (``resolved``)."""
        return _once(self, "_indirect", self._find_indirect) is not None

    def indirect_words(self) -> Optional[str]:
        """What has_indirect_branch found first, in words, or None."""
        return _once(self, "_indirect", self._find_indirect)

    def _pc(self, k: int) -> str:
        pc = self.pcs[k] if k < len(self.pcs) else None
        if pc is None:
            return f"row {k}"
        return f"pc {int(pc, 0) if isinstance(pc, str) else int(pc):#x}"

    def _find_indirect(self) -> Optional[str]:
        roots = _roots(self)
        for k, root in enumerate(roots):
            if root in _INDIRECT_ROOTS and not self._resolved_ok(k):
                return f"an indirect branch (at {self._pc(k)})"
            if root == "RET" and not self._resolved_ok(k):
                return f"a RET (at {self._pc(k)}) whose return no proof ties to its CALLs"
            if root == "CALL" and PCREL_RE.match((self.texts[k] or "").split(";", 1)[0].strip()) is None:
                return f"an indirect CALL (a register target, at {self._pc(k)})"
        return None

    def landings(self) -> Optional[set]:
        """The rows control can land on besides falling through, or None when a target is
        unreadable or outside the program."""
        got = _landings(self)
        return None if got is None else set(got)

    def _find_landings(self) -> Optional[FrozenSet[int]]:
        at = {a: k for k, a in enumerate(self.addrs)}
        out = set()
        roots = _roots(self)
        n = len(roots)
        for k, root in enumerate(roots):
            if root not in _CONTROL_ROOTS:
                continue
            t = self.texts[k]
            body = (t or "").split(";", 1)[0].strip()
            target = None
            m = PCREL_RE.match(body)
            if m is not None:
                try:
                    target = int(m.group("target"), 0)
                except ValueError:
                    return None
            elif root == "JMP":
                h = _TRAILING_HEX.search(body)
                if h is None:
                    return None
                target = int(h.group(1), 16)
            if target is not None:
                row = at.get(target)
                if row is not None:
                    out.add(row)
                elif root != "CALL":
                    return None
            if root == "CALL" and k + 1 < n:
                out.add(k + 1)
            if self._resolved_ok(k):
                out.update(int(x) for x in self.resolved[k])
            if root == "ENDCOLLECTIVE":
                # back to its region's WARPSYNC.COLLECTIVE, on to the label
                ce = self._collective_ends()
                if k not in ce:
                    return None
                out.update(x for x in ce[k] if x != k + 1)
        return frozenset(out)

    def _collective_ends(self) -> Dict[int, List[int]]:
        got = getattr(self, "_ce_cache", None)
        if got is None:
            from . import cfg       # (cfg imports this module)
            got = cfg._collective_ends(self, cfg._succ_of(self))
            object.__setattr__(self, "_ce_cache", got)
        return got


def _landings(prog: Program) -> Optional[FrozenSet[int]]:
    return _once(prog, "_land", prog._find_landings)


def _roots(prog: Program) -> Tuple[str, ...]:
    """Cached opcode root per row, computed in one pass over ``prog.texts``."""
    return _once(prog, "_roots_cache", lambda: tuple(opcode_root(t) for t in prog.texts))


def _addr_row(prog: Program) -> Dict[int, int]:
    return _once(prog, "_addr_row", lambda: {
        a: r for r, a in reversed(list(enumerate(prog.addrs)))})


def _target_row(prog: Program, k: int) -> Optional[int]:
    memo = _once(prog, "_target_memo", dict)
    if k in memo:
        return memo[k]
    m = PCREL_RE.match((prog.texts[k] or "").split(";", 1)[0].strip())
    if m is None:
        memo[k] = None
        return None
    try:
        t = int(m.group("target"), 0)
    except ValueError:
        memo[k] = None
        return None
    # (the first row at that address)
    got = _addr_row(prog).get(t)
    memo[k] = got
    return got


def reads_writes(prog: Program, text: str) -> Tuple[frozenset, frozenset]:
    """Schema reads and writes plus guard reads; missing evidence raises Unread, so callers refuse
    rather than guess."""
    memo = prog._rw_memo
    got = memo.get(text)
    if got is not None:
        return got
    if prog.rw is None:
        raise _failed(prog, Unread(text, "no register reading was given for the program's arch"))
    try:
        r = prog.rw(text)
    except Exception as e:                              # noqa: BLE001 - unread
        raise _failed(prog, Unread(text, "%s: %s" % (type(e).__name__, e))) from e
    if r is None:
        raise _failed(prog, Unread(text))
    reads, writes = frozenset(r[0]), frozenset(r[1])
    if _NEVER.match(text or ""):
        # @!PT/@!UPT never writes or kills; retain reads conservatively.
        writes = frozenset()
    g = _guard_pred(text)
    if g:
        reads |= {g}
    memo[text] = got = (reads, writes)
    return got


def _row_reads(prog: Program, text: str) -> frozenset:
    return reads_writes(prog, text)[0]


def _row_writes(prog: Program, text: str) -> frozenset:
    return reads_writes(prog, text)[1]


def _full_width(body: str) -> frozenset:
    """Aligned single-destination loads, IMAD.WIDE and UIMAD.WIDE write every member; masks,
    predicates and extra destinations make may-writes (LDG.E.ENL2.256 R32, R36 writes only those
    two)."""
    m = _FULL_WIDTH_RE.match(body)
    if m is None:
        return frozenset()
    mods = m.group(1).split(".")
    kind = m.group(2)
    if mods[0] in _VECTOR_LOAD_ROOTS and (kind == "UR") == (mods[0] == "LDCU"):
        # LDCU.64 UR4 writes both UR4 and UR5.
        if any(x.startswith("ENL") for x in mods[1:]) or \
                _ADDR_ONLY.match(m.group(4).strip()) is None:
            return frozenset()
        widths = [_VECTOR_WIDTH[x] for x in mods[1:] if x in _VECTOR_WIDTH]
        w = widths[0] if len(widths) == 1 else 0
    elif "WIDE" in mods[1:] and (mods[0], kind) in (("IMAD", "R"), ("UIMAD", "UR")):
        # UIMAD.WIDE UR8 writes UR8 and UR9: naming UR8 alone kept a marker's dead UR9 live and
        # dropped every jump table of t007_layer
        w = 2
    else:
        w = 0
    base = int(m.group(3))
    # (RZ is R255, URZ is UR63: a run that reaches it names no register)
    if w < 2 or base % w or base + w > (255 if kind == "R" else 63):
        return frozenset()
    return frozenset("%s%d" % (kind, base + k) for k in range(w))


def _sure_writes(prog: Program, text: str) -> frozenset:
    if guard_text(text) is not None:
        return frozenset()
    body = _SURE_WRITES_GUARD.sub("", (text or "").split(";", 1)[0]).strip()
    writes = definite_writes(body, _row_writes(prog, text))
    if not writes:
        return frozenset()
    named = {"%s%s" % m.groups() for m in _ANY_REG.finditer(body)}
    run = _full_width(body)
    if run and run <= writes:
        named |= run
    return writes & named


def _kills(prog: Program, text: str) -> frozenset:
    """Sure writes for liveness and for where a late read's window ends: named destinations, none
    under a guard and none by a write that may keep part of the old value (a masked MOV, a
    sub-register destination); fewer kills keep more registers live and windows longer. Kept per
    text on ``prog``, as its reading is (a pair walk asks it at every row it passes); a reading that
    fails keeps nothing."""
    memo = _once(prog, "_kills_memo", dict)
    got = memo.get(text)
    if got is None:
        got = memo[text] = _sure_writes(prog, text)
    return got


def _mentions(prog: Program, text: str, regs) -> bool:
    reads, writes = reads_writes(prog, text)
    return bool((reads | writes) & set(regs))


def _writes_predicate(prog: Program, text: str) -> bool:
    return any(r[0] in "PU" and not r.startswith("UR")
               for r in _row_writes(prog, text))


def _control_rows(prog: Program) -> List[int]:
    return _once(prog, "_control_rows", lambda: [
        k for k, root in enumerate(_roots(prog)) if root in _CONTROL_ROOTS])


def _external_call(prog: Program, k: int) -> bool:
    """A call outside these rows may read and write every register (nvdisasm -plr's calling-
    convention clobbers)."""
    return _roots(prog)[k] in CALL_ROOTS and _target_row(prog, k) is None


def _reads_at(prog: Program, k: int) -> frozenset:
    if _external_call(prog, k):
        return _ALL_REGS
    return _row_reads(prog, prog.texts[k])


def _writes_at(prog: Program, k: int) -> frozenset:
    if _external_call(prog, k):
        return _ALL_REGS
    return _row_writes(prog, prog.texts[k])


def _kills_at(prog: Program, k: int) -> frozenset:
    return frozenset() if _external_call(prog, k) else _kills(prog, prog.texts[k])


def _rows_rw(prog: Program) -> List[Tuple[frozenset, frozenset]]:
    """Each row's (reads, writes), external calls' included. A row the reading cannot name
    raises Unread, the first such row in order, as a scan of every row's writes did.

    The list is kept on ``prog`` as ``_once`` keeps a fact. A scan that raises keeps the rows
    it read before the failing row (``_rows_rw_so_far``), never the failure, so the next call
    resumes at that row and retries its reading first: each call still counts one failure
    (failed_readings), and a reading that fails once and then succeeds is retried. A row read
    once reads the same again (a program is not edited once judged, and reads_writes keeps each
    reading), so the answer is a full scan's, but the pair checks no longer rescan every earlier
    row of a kernel with an unreadable row (py-spy: about 13 s a patch on a big B200 kernel)."""
    if "_rows_rw" not in prog.__dict__:
        rows = prog.__dict__.setdefault("_rows_rw_so_far", [])
        for k in range(len(rows), len(prog.texts)):
            rows.append((_reads_at(prog, k), _writes_at(prog, k)))
        prog.__dict__["_rows_rw"] = prog.__dict__.pop("_rows_rw_so_far")
    return prog.__dict__["_rows_rw"]


def private_store_rows_of(texts: Sequence[str], pcs: Sequence[Optional[int]]
                          ) -> frozenset:
    """The rows ``Program.private_store_rows`` may name in a program of ``texts`` with original
    ``pcs``: the inserted rows (pc None) whose root is a private store's."""
    return frozenset(k for k, (t, pc) in enumerate(zip(texts, pcs))
                     if pc is None and opcode_root(t) in PRIVATE_STORE_ROOTS)


def _private_store(prog: Program, k: int) -> bool:
    if prog.pcs[k] is not None:
        return False
    if k in prog.private_store_rows:
        return True
    if not prog.inserted_stores_private:
        return False
    root = _roots(prog)[k]
    if root in PRIVATE_STORE_ROOTS:
        return True
    return root in PRIVATE_ATOM_ROOTS and not _writes_at(prog, k)
