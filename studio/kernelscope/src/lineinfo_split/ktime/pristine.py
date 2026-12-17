"""ktime's side of the pristine-pair waiver.

apply-project (``--sched-waive-pristine``) waives a verifier hazard the original program also
has when the edit covers it no worse (``rsi_core.pristine_waiver``), printing one
``sched-waived: {json}`` line per fill. This module gates the words that ship: every waived
pair is checked again on the shard's final control words against the original's, so a later
pass that weakened it is caught. It never widens the waiver: a pair failing the check refuses
``ktime_sched_verify`` (``waived_pair_weakened``) and every passing pair is a warning.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import json
import re
from typing import Dict, List, Optional, Sequence

from rsi_core import ctrl as _ctrl
from rsi_core import pristine_waiver as _pw

from .. import operation_budget as _budget
from ..sasstext import own_ret_base
from .model import KtimeError, WaivedWarning, row_ref

__all__ = ["waived_pairs", "recheck", "PRISTINE_NOTE", "vouch", "vouched",
           "armed_for", "vouched_sha", "request_scoped", "census", "census_complete",
           "census_memo", "report_waived", "dedupe_waived", "WaivedWarning",
           "pipe_of_for", "rw_for"]

_LINE = re.compile(r"^sched-waived: (\{.*\})\s*$", re.M)

PRISTINE_NOTE = "pre-existing in ptxas's schedule"

# The sha256 of the one cubin the caller vouches is unedited compiler output; the waiver arms
# only for exactly those bytes, and nothing vouches by default.
_VOUCHED: contextvars.ContextVar = contextvars.ContextVar(
    "ktime_pristine_vouched", default=None)


def _sha(cubin: bytes) -> str:
    return hashlib.sha256(cubin).hexdigest()


def vouch(cubin: bytes):
    """Vouch for ``cubin`` in this context; returns the reset token."""
    return _VOUCHED.set(_sha(cubin))


@contextlib.contextmanager
def vouched(cubin: bytes):
    token = vouch(cubin)
    try:
        yield
    finally:
        _VOUCHED.reset(token)


def request_scoped(fn):
    """Run ``fn`` with no vouch in force and drop what it vouched for on the way out: a
    long-lived worker serves many requests on one thread, and a vouch must never leak."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        token = _VOUCHED.set(None)
        try:
            return fn(*args, **kwargs)
        finally:
            _VOUCHED.reset(token)
    return wrapper


def vouched_sha() -> Optional[str]:
    return _VOUCHED.get()


def armed_for(cubin: bytes) -> bool:
    """Is the waiver armed for these cubin bytes?"""
    v = _VOUCHED.get()
    return v is not None and v == _sha(cubin)


def _unreadable(why: str, **detail) -> KtimeError:
    # noted as the audits' unreadable lines are (driver/gates.py): a line not read judged nothing
    return _budget.transient(KtimeError(
        "ktime_sched_verify",
        f"apply-project's sched-waived line is unreadable ({why}); ktime "
        "cannot check what it waived, so it refuses",
        detail={"reason": "waived_pair_unreadable", **detail}))


# The (rule, class) pairs a waiver may name.
_WAIVABLE = {("S1", "raw"), ("S1", "waw"), ("S4", "war"), ("S7", "fast-wait"),
             ("S5", "syncs-run"), ("S5", "tma-run"), ("S5", "utc-run")}


def waived_pairs(apply_out: str) -> List[dict]:
    """The pairs apply-project waived, deduplicated on ((rule, kind, reg, producer pc, consumer
    pc), copy): a copy twin (``"copy": true``, judged on the copy image) shares its original
    pair's key and is a second pair. Anything short of whole, well-formed lines (a truncated or
    garbled line, a bad field) is an error: a gate that cannot read the waiver must not pass it as
    "nothing waived"."""
    text = apply_out or ""
    whole = list(_LINE.finditer(text))
    marked = text.count("sched-waived:")  # anywhere: a prefixed line is cut or garbled too
    if marked != len(whole):
        raise _unreadable(f"{marked - len(whole)} line(s) are cut or "
                          "malformed", lines=marked, readable=len(whole))
    out, seen = [], set()
    for m in whole:
        try:
            doc = json.loads(m.group(1))
            pairs = doc["pairs"]
            if not isinstance(pairs, list):
                raise TypeError("pairs is not a list")
            parsed = []
            for p in pairs:
                key = (str(p["rule"]), str(p["kind"]), str(p.get("reg") or ""),
                       int(p["producer_pc"]), int(p["consumer_pc"]))
                parsed.append((p, key))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise _unreadable(f"{type(e).__name__}: {e}") from e
        for p, key in parsed:
            if (key[0], key[1]) not in _WAIVABLE:
                raise _unreadable(f"a waived pair of class {key[0]} {key[1]}, "
                                  "which is never waived")
            copy = p.get("copy", False)
            if not isinstance(copy, bool):
                raise _unreadable(f"a waived pair's copy flag is {copy!r}, not a bool")
            if (key, copy) not in seen:
                seen.add((key, copy))
                out.append({**p, "key": key, "copy": copy, "tier": doc.get("tier"),
                            **({"additive": True} if doc.get("additive") is True else {})})
    return out


def _pcs(origins: Sequence) -> List[Optional[int]]:
    """Each row's pc in the original program, None for an inserted row."""
    out = []
    for o in origins:
        if o in (None, "new"):
            out.append(None)
        else:
            try:
                out.append(int(str(o), 0))
            except ValueError:
                out.append(None)
    return out


# ktime's inserted stores are private (``--sched-inserted-stores-private``). Every store
# ktime inserts goes to memory the kernel never addresses: the record buffer behind the
# appended parameter (STG.E, ATOM.E.ADD, USTGR, hang's REDG.E.OR), or the smem ring past the
# kernel's dynamic end (STS; a kernel reading its own smem size refuses ring mode). Probe
# capture applies nothing, and the dual copy's stage 1 never passes this flag: its copy rows
# hold the kernel's own stores.
STORES_PRIVATE = True


def _program(texts, his, pcs, addrs, rw=None, resolved=None,
             stores_private=False, private_rows=frozenset(),
             sched_live_in=None) -> "_pw.Program":
    """``resolved``: ``resolved_for``'s answer, whose proven traps and return-address bakes come
    along; ``sched_live_in``: the original's, ``sched_live_for``."""
    return _pw.Program(
        texts=list(texts), pcs=list(pcs), addrs=list(addrs), rw=rw,
        resolved=dict(resolved) if resolved is not None else None,
        noreturn_traps=getattr(resolved, "noreturn_traps", frozenset()),
        return_defs=getattr(resolved, "return_defs", {}), sched_live_in=sched_live_in,
        inserted_stores_private=bool(stores_private),
        private_store_rows=frozenset(private_rows or ()),
        stall=[_ctrl.get(h, "stall", hi=True) for h in his],
        wbar=[_ctrl.get(h, "wbar", hi=True) for h in his],
        rbar=[_ctrl.get(h, "rbar", hi=True) for h in his],
        wait=[_ctrl.get(h, "wait", hi=True) for h in his])


def edited_resolved(pf, pcs, pristine: "_pw.Program"):
    """``resolved_for`` of edited rows ``pf`` (original ``pcs``), their traps the original's."""
    return resolved_for(pf, traps=_pw.inherited_traps(pf.texts, pcs, pristine))


class Proven(dict):
    """``resolved_for``'s answer: ``{row: landing rows}``, with the traps that never return
    (``noreturn_traps``) and the return-address bakes (``return_defs``) the same proof found."""
    noreturn_traps: frozenset = frozenset()
    return_defs: dict = {}


def resolved_for(f, traps=None):
    """The transfers of rows ``f`` whose landings the scheduler proves (jump tables, callee RETs
    tied to their CALLs and the BSYNCs its pairing resolves: ``sass_sched.retaddr.waiver_facts``),
    the waiver's ``Program.resolved``, as KernelBox judges with, carrying the rest of those facts
    (``Proven``). Without it a RET or switch made the whole program an indirect branch and every
    pristine pair refused. ``traps``: an edited program's traps, which its original proved
    (``rsi_core.pristine_waiver.inherited_traps``). None with no such row; raises when the CFG
    cannot be read (the caller then waives nothing)."""
    if not any(_FACT_ROWS.match(t or "") for t in f.texts):
        return None
    landings = dict(getattr(f, "brx_targets", None) or {})
    memo = _PROOFS.get()
    key = (tuple(f.texts), tuple(f.addrs), tuple(sorted((k, tuple(v)) for k, v in landings.items())),
           getattr(f, "function", None), getattr(f, "arch", None),
           None if traps is None else tuple(sorted(traps))) if memo is not None else None
    if key in (memo or ()):
        return memo[key]
    from .plan import stall_modules
    ra = stall_modules("retaddr")["retaddr"]
    # An explicit map, empty when nothing is proven: an outer context filed for the same texts
    # must not lend this cubin its landings.
    function = getattr(f, "function", None)
    facts = ra.waiver_facts(own_ret_base(f.texts, f.addrs, function), list(f.addrs),
                            landings=landings, function=function, ret_base="absolute",
                            noreturn_traps=traps)
    got = Proven(facts["resolved"])
    got.noreturn_traps, got.return_defs = facts["noreturn_traps"], dict(facts["return_defs"])
    if memo is not None:
        memo[key] = got
    return got


# One build's identity gates ask for the pristine rows' proof and each shard's twice a shard
# (38 proofs, 10 distinct, on Llama-1B), and verify the original's own rows twice a shard
# (waits._original_hazards). Inside proofs_scope each is found once per content; the scope is
# one build, so the classifier tables they depend on cannot change under it.
_PROOFS: "contextvars.ContextVar" = contextvars.ContextVar("ktime_transfer_proofs", default=None)


@contextlib.contextmanager
def proofs_scope(memo: dict):
    """Share ``memo`` ({content: proof or hazards}, only read) across the resolved_for and
    waits._original_hazards calls inside."""
    token = _PROOFS.set(memo)
    try:
        yield
    finally:
        _PROOFS.reset(token)


# A row whose landing, end or bake only a proof names: a jump table, a RET, a BSYNC, a trap, a CALL.
_FACT_ROWS = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?|RET|BSYNC|BPT|CALL)\b")
_JUMP_TABLE = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?)\b")


def sched_live_for(f):
    """The original ``f``'s ``Program.sched_live_in``: regflow's liveness of its rows (what ktime
    plans its registers on), read with the waiver's R/W tables, found once on first need; None
    when regflow cannot say. The waiver trusts it only where its own reading cannot decide."""
    got: list = []

    def live():
        if not got:
            try:
                from .plan import stall_modules
                rl = stall_modules("regflow.liveness")["regflow.liveness"]
                ics = getattr(f, "ics", None)
                enc = ([(int(w) & ((1 << 64) - 1), int(w) >> 64) for w in ics]
                       if ics is not None and len(ics) == len(f.texts) else None)
                tables = {k: v for k, v in (resolved_for(f) or {}).items()
                          if _JUMP_TABLE.match(f.texts[k] or "")}
                flow = own_ret_base(f.texts, f.addrs, getattr(f, "function", None))
                got.append(rl.live_in_names(flow, list(f.addrs), f.arch,
                                            landings=tables or None, encodings=enc,
                                            rw=rw_for(f.arch)))
            except Exception:  # noqa: BLE001 - nothing is taken on trust
                got.append(None)
        return got[0]
    return live


def pipe_of_for(arch):
    """The opcode's pipe on ``arch``, the one resolver both sides of the waiver use."""
    return _pw.pipe_resolver(arch)


def rw_for(arch):
    """Rows' register reads and writes on ``arch`` from the schema's data
    (``sass_sched.row_rw``), as both sides of the waiver read them. Raises when unresolved."""
    from .. import schedule
    return schedule._load_stall_mods()["sass_sched"].row_rw(arch)


def _where(facts, row: Optional[int], pc: int) -> str:
    """One waived row for a reader: its pc, text and source line."""
    if row is None:
        return f"pc 0x{pc:x}"
    line = facts.lines[row] if row < len(facts.lines) else None
    src = f", line-table line {line}" if line else ""
    return f"pc 0x{pc:x} `{facts.texts[row].strip().rstrip(';')}`{src}"


def own_store_rows(texts: Sequence[str], origins: Sequence) -> frozenset:
    """The store rows ktime inserted (origin "new") in a program whose every inserted row is
    ktime's: the rows STORES_PRIVATE vouches for. Without one origin per row none is claimed
    (a waived pair then refuses as ``waived_pair_unchecked``)."""
    if origins is None or len(origins) != len(texts):
        return frozenset()
    return _pw.private_store_rows_of(list(texts), _pcs(origins))


def compiler_own_keys(facts, rw=None) -> set:
    """The compiler's own waivable pairs of the original ``facts``: the verifier's blocking
    hazards on its own words, keyed as the waiver keys them. Raises when the verifier or rows
    cannot be read. Kept on the facts object (_OWN_KEYS, keyed on its rows): one dual build
    reads it many times, seconds each on an 8K-row kernel. A failure is not kept."""
    from .waits import verify_hazards
    fp = _census_key(facts)
    memo = getattr(facts, _OWN_KEYS, None)
    if fp is not None and isinstance(memo, tuple) and memo[0] == fp:
        return set(memo[1])
    rw = rw if rw is not None else rw_for(facts.arch)
    pristine = _program(facts.texts, facts.his, list(facts.addrs),
                        facts.addrs, rw, resolved=resolved_for(facts))
    keys = {k for k in (_pw.key_of(h, pristine)
                        for h in verify_hazards(facts, facts.his))
            if k is not None}
    if fp is not None:
        try:
            setattr(facts, _OWN_KEYS, (fp, frozenset(keys)))
        except (AttributeError, TypeError):  # slots or frozen: no memo
            pass
    return keys


_OWN_KEYS = "_ktime_compiler_own_keys"


def _mid_pcs(mid_origins: Sequence, refuse) -> List[Optional[int]]:
    """Each stage-1 row's original pc, None for a row stage 1 inserted; any other origin refuses
    ``dual_origin_ambiguous``."""
    out: List[Optional[int]] = []
    for k, o in enumerate(mid_origins):
        if o in (None, "new"):
            out.append(None)
            continue
        try:
            out.append(int(str(o), 0))
        except ValueError:
            raise refuse("dual_origin_ambiguous",
                         f"stage-1 row {row_ref(k)} names the origin {o!r}, which is no "
                         f"pc", row=k) from None
    return out


def mid_pc_map(mid_addrs: Sequence[int], mid_origins: Sequence) -> dict:
    """Stage-1 pc -> its row's original pc (None for a stage-1 inserted row)."""
    pcs = _pcs(mid_origins)
    return {int(a): pcs[k] if k < len(pcs) else None
            for k, a in enumerate(mid_addrs)}


def compose_origins(origins2: Sequence, mid_addrs: Sequence[int],
                    mid_texts: Sequence[str], mid_origins: Sequence,
                    facts) -> List[str]:
    """Each stage-2 row's origin in the original program through the stage-1 cubin: "new"
    for a row either stage inserted, else the original pc. Refuses ``ktime_sched_verify`` on a
    missing or ambiguous link. The link proof: the rows named, in stage-2 order, must be the
    original's exactly, each once in order (both stages keep the body whole), else
    ``dual_origin_unlinked``. Without stage 2's own origins it refuses
    ``waived_pair_unchecked``."""
    def refuse(reason, why, **detail):
        return KtimeError(
            "ktime_sched_verify",
            f"the dual copy's waived pairs are judged against the original "
            f"through stage 1, and {why}; ktime cannot confirm them, so it "
            f"refuses", detail={"reason": reason, **detail})
    if origins2 is None:
        raise refuse("waived_pair_unchecked",
                     "stage 2's row origins are unavailable (see the warnings)")
    if mid_origins is None:
        raise refuse("dual_origin_unlinked", "stage 1 names no row origins")
    if len(mid_origins) != len(mid_texts) or len(mid_addrs) != len(mid_texts):
        raise refuse("dual_origin_unlinked",
                     f"stage 1's origins name {len(mid_origins)} rows of its "
                     f"{len(mid_texts)}")
    by_pc: dict = {}
    for k, a in enumerate(mid_addrs):
        if int(a) in by_pc:
            raise refuse("dual_origin_ambiguous",
                         f"two stage-1 rows sit at pc 0x{int(a):x}", pc=int(a))
        by_pc[int(a)] = k
    orig_row = {int(a): k for k, a in enumerate(facts.addrs)}
    mid_pcs = _mid_pcs(mid_origins, refuse)
    out, seen = [], {}
    for r, o in enumerate(origins2):
        if o in (None, "new"):
            out.append("new")
            continue
        try:
            pc2 = int(str(o), 0)
        except ValueError:
            raise refuse("dual_origin_unlinked", f"stage-2 row {row_ref(r)} names the "
                         f"origin {o!r}", row=r) from None
        k = by_pc.get(pc2)
        if k is None:
            raise refuse("dual_origin_unlinked",
                         f"stage-2 row {row_ref(r)} names pc 0x{pc2:x}, which no "
                         f"stage-1 row has", row=r, pc=pc2)
        pc1 = mid_pcs[k]
        if pc1 is None:
            out.append("new")  # the prologue, the copy, a pad
            continue
        j = orig_row.get(pc1)
        if j is None:
            raise refuse("dual_origin_unlinked",
                         f"stage-1 row {row_ref(k)} names pc 0x{pc1:x}, which the "
                         f"original does not have", row=k, pc=pc1)
        if pc1 in seen:
            raise refuse("dual_origin_ambiguous",
                         f"stage-2 rows {row_ref(seen[pc1])} and {row_ref(r)} both name the "
                         f"original's pc 0x{pc1:x}", pc=pc1)
        seen[pc1] = r
        out.append(hex(pc1))
    named = [int(x, 16) for x in out if x != "new"]
    want = [int(a) for a in facts.addrs]
    if named != want:
        at = next((n for n, (a, b) in enumerate(zip(named, want)) if a != b),
                  min(len(named), len(want)))
        raise refuse("dual_origin_unlinked",
                     f"stage 2's rows name {len(named)} of the original's "
                     f"{len(want)} rows, not each once in order (the first "
                     f"difference at the original's row {row_ref(at)})",
                     named=len(named), rows=len(want), first=at)
    return out


class Composed:
    """Stage 2's composed origins, built on first call and kept so the copy guard, the
    restore's judge and the recheck read one answer. A failed link refuses on each call."""

    def __init__(self, origins2, mid_facts, stage):
        self.facts = stage.facts
        self._args = (origins2, list(mid_facts.addrs), list(mid_facts.texts),
                      stage.mid_origins, stage.facts)
        self._got: Optional[List[str]] = None
        self.copy_pcs = dict(getattr(stage, "copy_pcs", None) or {})

    def __call__(self) -> List[str]:
        if self._got is None:
            self._got = compose_origins(*self._args)
        return self._got

    def kernel_view(self, pf, arch) -> List[str]:
        """The composed origins as the copy guard reads them: a copy row the copy image maps to
        its original (a faithful clone, checked against the original's row) shows as that row;
        an unmapped copy row (the copy's tail, the jump-table chain) and every row stage 2
        inserted stay "new". Without a map or an image every copy row stays "new" (stricter)."""
        out = list(self())
        copy_of = self.copy_of()
        if not copy_of:
            return out
        try:
            rw = rw_for(arch)
            f = self.facts
            pristine = _program(f.texts, f.his, list(f.addrs), f.addrs, rw,
                                resolved=resolved_for(f))
            edited = _program(pf.texts, pf.his, _pcs(out), pf.addrs, rw,
                              resolved=edited_resolved(pf, _pcs(out), pristine))
            image = _pw.copy_image(edited, copy_of, pristine)
        except Exception:                               # noqa: BLE001 — stricter
            return out
        for r, pc in enumerate(image.pcs):
            if pc is not None and r < len(out):
                out[r] = hex(pc)
        return out

    def copy_of(self) -> Dict[int, int]:
        """``{stage-2 row: the original pc its stage-1 copy row copies}`` (``DualJudge.copy_pcs``):
        a claim ``copy_image`` checks row by row."""
        out: Dict[int, int] = {}
        for r, o in enumerate(self._args[0] or ()):
            if o in (None, "new"):
                continue
            try:
                pc = self.copy_pcs.get(int(str(o), 0))
            except ValueError:
                continue
            if pc is not None:
                out[r] = int(pc)
        return out


def recheck(apply_out: str, facts, pf, words: Sequence[int],
            origins: Optional[Sequence], warnings: List[str], *,
            stores_private: bool = False,
            private_rows: Optional[frozenset] = None,
            pc_map: Optional[dict] = None,
            copy_of: Optional[Dict[int, int]] = None,
            copy_pcs: Optional[Dict[int, int]] = None) -> List[dict]:
    """Check every waived pair on the shard's final ``words`` against the original ``facts``:
    returns records for ``identity.waived_pristine`` and appends one warning per pair; a
    failing pair refuses ``ktime_sched_verify``. ``private_rows``: inserted stores vouched
    private by row; ``stores_private``: the blanket claim. ``pc_map`` (stage 2): the
    apply's pcs to the original's; a pair naming a stage-1 inserted row refuses.

    A copy twin (``"copy": true``, or in stage 2 a pair both of whose pcs are stage-1 copy rows,
    ``copy_pcs``: ``{stage-1 pc: original pc}``) is judged on ``copy_image(edited, copy_of,
    pristine)``, each copy row checked against the original's (``copy_of``: ``{row of pf:
    original pc}``). A twin with no map refuses."""
    pairs = waived_pairs(apply_out)
    if not pairs:
        return []
    if pc_map is not None:
        unlinked = []
        for p in pairs:
            rule, kind, reg, pj, pi = p["key"]
            oj, oi = pc_map.get(pj), pc_map.get(pi)
            if (oj is None or oi is None) and not p["copy"] and copy_pcs \
                    and pj in copy_pcs and pi in copy_pcs:
                # stage 2's apply judged the copy's twin against ITS input
                # (the stage-1 cubin, which holds it at the copy's pcs)
                oj, oi = copy_pcs[pj], copy_pcs[pi]
                p["copy"] = True
            if oj is None or oi is None:
                unlinked.append(p)
            else:
                p["key"] = (rule, kind, reg, oj, oi)
        if unlinked:
            k = unlinked[0]["key"]
            raise KtimeError(
                "ktime_sched_verify",
                f"{len(unlinked)} pair(s) apply-project waived as {PRISTINE_NOTE} "
                f"name a row the dual copy's stage 1 inserted (first: {k[0]} "
                f"{k[1]} pc 0x{k[3]:x} -> 0x{k[4]:x} of the stage-1 cubin): the "
                "original has no such row to confirm them against, so ktime "
                "refuses",
                detail={"reason": "waived_pair_unlinked", "n": len(unlinked),
                        "pairs": [list(p["key"]) for p in unlinked[:16]]})
        # a twin stage 2 found both ways (tagged, and by its copy pcs) is one
        seen, kept = set(), []
        for p in pairs:
            if (p["key"], p["copy"]) not in seen:
                seen.add((p["key"], p["copy"]))
                kept.append(p)
        pairs = kept
    if origins is None or len(origins) != len(pf.texts):
        raise KtimeError(
            "ktime_sched_verify",
            f"apply-project waived {len(pairs)} pre-existing pair(s) but the "
            "shard's row origins are unavailable, so ktime cannot check them "
            "on the words that ship; it refuses",
            detail={"reason": "waived_pair_unchecked", "n": len(pairs)})
    try:
        rw = rw_for(facts.arch)
    except Exception as e:  # noqa: BLE001 - fail closed
        _budget.transient_if_box(e)     # a check that could not run judged nothing
        raise KtimeError(
            "ktime_sched_verify",
            f"apply-project waived {len(pairs)} pre-existing pair(s) but the "
            f"rows' register data for {facts.arch} cannot be read "
            f"({type(e).__name__}: {e}), so ktime cannot check them on the "
            "words that ship; it refuses",
            detail={"reason": "waived_pair_unchecked", "n": len(pairs)}) from e
    try:
        # The flag apply-project judged with (absent: the stricter reading).
        pristine = _program(facts.texts, facts.his, list(facts.addrs),
                            facts.addrs, rw, resolved=resolved_for(facts),
                            sched_live_in=sched_live_for(facts))
        edited = _program(pf.texts, words, _pcs(origins), pf.addrs, rw,
                          resolved=edited_resolved(pf, _pcs(origins), pristine),
                          stores_private=stores_private, private_rows=private_rows)
    except Exception as e:  # noqa: BLE001 - fail closed
        _budget.transient_if_box(e)     # a check that could not run judged nothing
        why = (f"the shard's rows are ambiguous ({e})" if isinstance(e, ValueError)
               else f"the transfers the scheduler's CFG proves cannot be read "
                    f"({type(e).__name__}: {e})")
        raise KtimeError(
            "ktime_sched_verify",
            f"apply-project waived {len(pairs)} pre-existing pair(s) but {why}, "
            "so ktime cannot check them on the words that ship; it refuses",
            detail={"reason": "waived_pair_unchecked", "n": len(pairs)}) from e
    # The original's own flags from the verifier, never the line's word: a pair the original
    # lacks is forged or misrouted.
    try:
        keys = compiler_own_keys(facts, rw)
    except Exception as e:  # noqa: BLE001 - fail closed
        _budget.transient_if_box(e)     # a check that could not run judged nothing
        raise KtimeError(
            "ktime_sched_verify",
            f"apply-project waived {len(pairs)} pre-existing pair(s) but the "
            f"original's own verify failed ({type(e).__name__}: {e}), so "
            "ktime cannot confirm they are the compiler's; it refuses",
            detail={"reason": "waived_pair_unchecked", "n": len(pairs)}) from e
    image = None
    if any(p["copy"] for p in pairs):
        n_copy = sum(p["copy"] for p in pairs)
        if not copy_of:
            raise KtimeError(
                "ktime_sched_verify",
                f"apply-project waived {n_copy} pair(s) on the dual copy's rows "
                "as the copy's twin of a compiler-own pair, but this build names "
                "no copy map, so ktime cannot judge them on the copy image; it "
                "refuses",
                detail={"reason": "waived_pair_unchecked", "n": n_copy})
        try:
            image = _pw.copy_image(edited, copy_of, pristine)
        except Exception as e:                          # noqa: BLE001 — fail closed
            _budget.transient_if_box(e)     # a check that could not run judged nothing
            raise KtimeError(
                "ktime_sched_verify",
                f"apply-project waived {n_copy} copy twin(s) but the copy image "
                f"cannot be built ({type(e).__name__}: {e}); ktime refuses",
                detail={"reason": "waived_pair_unchecked", "n": n_copy}) from e
    records, bad = [], []
    for p in pairs:
        v = _pw.recheck(p["key"], image if p["copy"] else edited, pristine, keys,
                        pipe_of_for(facts.arch))
        rec = _record(p["key"], facts, v, copy=p["copy"])
        records.append(rec)
        if not v.waivable:
            bad.append((p, v, rec))
    if bad:
        lines = [f"{_where(facts, r['producer']['row'], p['key'][3])} -> "
                 f"{_where(facts, r['consumer']['row'], p['key'][4])}: {v.why}"
                 for p, v, r in bad[:4]]
        more = f"\n  +{len(bad) - 4} more (detail.blocking)" if len(bad) > 4 else ""
        raise KtimeError(
            "ktime_sched_verify",
            (f"{len(bad)} dependenc{'y' if len(bad) == 1 else 'ies'} that "
             f"apply-project waived as {PRISTINE_NOTE} no longer hold on "
             "the words that ship:\n  - " + "\n  - ".join(lines) + more),
            detail={"reason": "waived_pair_weakened", "n_blocking": len(bad),
                    "blocking": [r for _p, _v, r in bad]})
    for r in records:
        warnings.append(_warning(facts, r))
    return records


def _record(key, facts, v, copy: bool = False) -> dict:
    """One waived pair as an ``identity.waived_pristine`` record; ``copy``: a copy twin."""
    rule, kind, reg, pcj, pci = key
    rj = {a: k for k, a in enumerate(facts.addrs)}.get(pcj)
    ri = {a: k for k, a in enumerate(facts.addrs)}.get(pci)

    def side(pc, row):
        return {"pc": f"0x{pc:x}", "row": row,
                "text": facts.texts[row].strip() if row is not None else None,
                "line": facts.lines[row] if row is not None
                and row < len(facts.lines) else None}
    return {"rule": rule, "kind": kind, "reg": reg or None,
            "producer": side(pcj, rj), "consumer": side(pci, ri),
            "spacing": v.detail.get("spacing"),
            "pristine_spacing": v.detail.get("pristine_spacing"),
            "inserted_rows": v.detail.get("inserted_rows"),
            # the inserted rows the waiver passed only by the scheduler's liveness
            "sched_liveness_rows": len(v.detail.get("sched_liveness_rows") or ()),
            "waived": v.waivable, "why": v.why, "copy": bool(copy)}


def _pair_of(r) -> tuple:
    key = (str(r["rule"]), str(r["kind"]), str(r.get("reg") or ""),
           int(r["producer"]["pc"], 16), int(r["consumer"]["pc"], 16))
    return key, bool(r.get("copy"))


def _warning(facts, r) -> "WaivedWarning":
    """One waived pair for a reader; spacings stay in the record (they differ per shard). A copy
    twin says so: its rows are the copy's of those named."""
    twin = "the dual copy's twin of " if r.get("copy") else ""
    sides = (r["producer"], r["consumer"])
    n = r.get("sched_liveness_rows") or 0
    # a warning that says the waiver trusted the scheduler's liveness outranks fuller words,
    # so dedupe_waived never drops that
    score = (sum(s.get("row") is not None for s in sides)
             + sum(bool(s.get("line")) for s in sides) + (10 if n else 0))
    runs = {"syncs-run": ("an mbarrier init", "init"), "tma-run": ("a TMA load", "load"),
            "utc-run": ("a tensor-core MMA", "MMA")}
    if r["kind"] in runs:
        what, noun = runs[r["kind"]]
        text = (f"waived, {PRISTINE_NOTE}: {twin}"
                f"{_where(facts, r['consumer']['row'], int(r['consumer']['pc'], 16))}"
                f" (S5: {what} with no read barrier of its own); the compiler's own "
                f"{noun} run, its read barrier and wait as written")
    else:
        text = (f"waived, {PRISTINE_NOTE}: {twin}"
                f"{_where(facts, r['producer']['row'], int(r['producer']['pc'], 16))}"
                f" -> {_where(facts, r['consumer']['row'], int(r['consumer']['pc'], 16))}"
                f" ({r['rule']} {r['kind']}{', ' + r['reg'] if r['reg'] else ''}); "
                "the compiler's own pair, covered no worse by the edit")
    if n:
        text += (f"; {n} inserted {'row writes' if n == 1 else 'rows write'} a "
                 "register its guards depend on, whose deadness there rests on the "
                 "scheduler's liveness (regflow), which the waiver took on trust")
    return WaivedWarning(text, _pair_of(r), score)


def dedupe_waived(warnings) -> list:
    """``warnings`` with each waived pair warned once per ``(key, copy)``: a dual build warned it
    in the restore and the recheck of every shard (Llama-1B: 30 lines for 10 pairs). The kept one
    stands where the pair was first warned, in the fullest words (highest ``score``, first on a
    tie); every other warning is kept, in order."""
    first: Dict[tuple, int] = {}
    best: Dict[tuple, object] = {}
    for i, w in enumerate(warnings):
        pair = getattr(w, "pair", None)
        if pair is None:
            continue
        if pair not in first:
            first[pair], best[pair] = i, w
        elif getattr(w, "score", 0) > getattr(best[pair], "score", 0):
            best[pair] = w
    return [w if getattr(w, "pair", None) is None else best[w.pair]
            for i, w in enumerate(warnings)
            if getattr(w, "pair", None) is None or first[w.pair] == i]


def report_waived(waived, facts, warnings: List[str]) -> List[dict]:
    """Records and warnings for the ``[(hazard, Verdict)]`` the restore waived; the hazard's rows
    are the shard's, the key names original pcs. A third item ``True`` marks a copy twin."""
    out = []
    for item in waived:
        v, copy = item[1], bool(len(item) > 2 and item[2])
        rec = _record(v.detail["key"], facts, v, copy=copy)
        out.append(rec)
        warnings.append(_warning(facts, rec))
    return out


# The census names at most this many pairs in warnings (all are in the plan).
_CENSUS_NAMED = 6


# A census memo for one scope: ktime {check: true} reads the census, then its planner reads it
# again (~25 s each on an 8K-row kernel). Outside a scope nothing is kept, so nothing stale.
_CENSUS_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "ktime_census_scope", default=None)


@contextlib.contextmanager
def census_memo():
    """Within the block, :func:`census` answers a program it has read once from memory."""
    token = _CENSUS_SCOPE.set({})
    try:
        yield
    finally:
        _CENSUS_SCOPE.reset(token)


def _census_key(facts) -> Optional[str]:
    try:
        h = hashlib.sha256()
        # the whole words: on sm_80/86/87/89 the low word names the descriptor pair a row reads
        h.update(repr((getattr(facts, "function", None), facts.arch, list(facts.texts),
                       list(getattr(facts, "ics", None) or facts.his),
                       list(facts.addrs), list(getattr(facts, "lines", ()) or ()),
                       sorted((int(k), tuple(v)) for k, v in
                              (getattr(facts, "brx_targets", None) or {}).items()))
                      ).encode())
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def _now() -> float:
    import time
    return time.monotonic()


def census(facts, judge_budget_s: Optional[float] = None) -> dict:
    """:func:`census_complete`'s census, memoized (a copy each call) inside a
    :func:`census_memo` block, budget and all."""
    memo = _CENSUS_SCOPE.get()
    key = _census_key(facts) if memo is not None else None
    if key is None:
        return census_complete(facts, judge_budget_s=judge_budget_s)[0]
    if key not in memo:
        memo[key] = census_complete(facts, judge_budget_s=judge_budget_s)[0]
    import copy
    return copy.deepcopy(memo[key])


def census_complete(facts, judge_budget_s: Optional[float] = None) -> tuple:
    """-> ``(census, complete)``: the verifier's blocking hazards of the original program, the
    pairs that are ptxas's own, as {"records", "warnings"}. ``waivable_class`` pairs are
    waived when the instrumentation covers them no worse; ``never_waived`` ones may refuse.
    ``complete`` is False when the verifier or waiver could not run or ``judge_budget_s``
    left a pair unjudged. Never raises."""
    from .. import schedule
    try:
        ok, why = schedule.sched_available()
        if not ok:
            return {"records": [], "warnings": [
                f"the verifier's census of the compiler's own schedule was "
                f"skipped: {why}"]}, False
        # The gates' own call shape, jump-table landings included.
        from .waits import hazards_with
        haz = hazards_with(schedule._load_stall_mods(), facts, facts.his)
    except Exception as e:  # noqa: BLE001
        _budget.transient_if_box(e)     # as a ToolFailure here notes itself
        return {"records": [], "warnings": [
            f"the verifier's census of the compiler's own schedule failed "
            f"({type(e).__name__}: {e}); builds are unaffected"]}, False

    def side(row):
        if row is None or row < 0 or row >= len(facts.texts):
            return None
        line = facts.lines[row] if row < len(facts.lines) else None
        return {"row": row, "pc": f"0x{facts.addrs[row]:x}",
                "text": facts.texts[row].strip().rstrip(";"), "line": line}

    records = []
    for h in haz:
        eligible = (h.rule, h.kind) in _pw.ELIGIBLE and h.j is not None and h.j >= 0
        records.append({
            "rule": h.rule, "kind": h.kind, "reg": h.reg or None,
            "producer": side(h.j), "consumer": side(h.i),
            "spacing": h.spacing, "note": h.note,
            "waivable_class": bool(eligible), "never_waived": not eligible})
    if not records:
        return {"records": [], "warnings": []}, True
    notes = []
    # The waiver's conditions on the original (an identity edit, the best an edit can get): a
    # pair refused here refuses in every build, so say so now.
    if any(r["waivable_class"] for r in records):
        try:
            prog = _program(facts.texts, facts.his, list(facts.addrs), facts.addrs,
                            rw_for(facts.arch), resolved=resolved_for(facts))
            keys = {k for k in (_pw.key_of(h, prog) for h in haz) if k is not None}
            pipe_of = pipe_of_for(facts.arch)
            # The first verdict reads the program's facts (~2 s on 8.4K rows), later ones little:
            # past the budget a pair is marked unjudged, never guessed.
            until = (_now() + judge_budget_s) if judge_budget_s is not None else None
            for h, r in zip(haz, records):
                if r["waivable_class"]:
                    if until is not None and _now() >= until:
                        r["waiver_unjudged"] = True
                        continue
                    v = _pw.judge(h, prog, prog, keys, pipe_of)
                    if not v.waivable:
                        r["waiver_refuses"] = v.why
        except Exception as e:  # noqa: BLE001
            _budget.transient_if_box(e)     # as a ToolFailure here notes itself
            notes.append(f"(whether the waiver accepts these pairs was not "
                         f"checked: {type(e).__name__}: {e})")
    n_w = sum(r["waivable_class"] for r in records)
    n_x = len(records) - n_w
    n_r = sum(1 for r in records if r.get("waiver_refuses"))
    n_u = sum(1 for r in records if r.get("waiver_unjudged"))
    if n_u:
        notes.append(f"(the waiver's verdict on {n_u} pair(s) was not computed "
                     "within the budget: each record's waiver_unjudged says which)")
    head = (f"the verifier flags {len(records)} pair(s) in the compiler's own "
            f"schedule, before any instrumentation ({n_w} of a class ktime "
            "waives when the edit covers them no worse"
            + (f"; of those, {n_r} the waiver refuses in any build, each "
               "record's waiver_refuses says why" if n_r else "")
            + (f", {n_x} of a class it never waives and may refuse over)"
               if n_x else ")"))
    def where(x):
        if x is None:
            return "no row"
        return (f"pc {x['pc']} `{x['text']}`"
                + (f" (line-table line {x['line']})" if x["line"] else ""))

    lines = []
    for r in records[:_CENSUS_NAMED]:
        lines.append(f"  {where(r['producer'])} -> {where(r['consumer'])}: "
                     f"{r['rule']} {r['kind']}"
                     + (f", {r['reg']}" if r["reg"] else "")
                     + (f" (waiver refuses: {r['waiver_refuses']})"
                        if r.get("waiver_refuses") else ""))
    more = len(records) - len(lines)
    text = head + ":\n" + "\n".join(lines) + (f"\n  +{more} more (plan)" if more > 0 else "")
    return {"records": records, "warnings": [text] + notes}, not notes
