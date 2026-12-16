'The floors of the scheduler\'s "hardware" mode: what the silicon itself needs.'
from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import threading
from typing import Optional, Tuple

from rsi_core.arches import canonical_arch
from rsi_core import serve_mode

POSTURE = "hardware"
_MISS = object()      # a memo read's "no answer kept", since None is an answer

#: the arches whose law holds every section hardware mode reads (class-B and 64-bit
#: bounds, predicate and uniform-predicate routes, the measured pair tables)
_REQUIRED = (("forward", "class_b_bound"), ("forward", "wide_bound"), ("predicate", "guard"),
             ("predicate", "data"), ("upredicate", "guard"))
#: law rules hardware mode leaves to the existing floors in this version
_EXCLUDED_RULES = ("raw_d0", "raw_d1", "pair:to_dmma")
#: the ones a floors-only profile leaves out too: an MMA result half is the MMA's own wait
_FLOORS_ONLY_EXCLUDED = ("raw_d0", "raw_d1")



HMMA_CLASS_RULE = "hmma_operand"
_GUARD = re.compile(r"^\s*@!?(U?P[0-6T])\s+")
_STATUSES = ("CONFIRMED", "measured", "inferred")
#: what hardware mode takes by default: answers silicon measured, for the read or its class
_MEASURED = ("CONFIRMED", "measured")



UNMEASURED_ROUTES = frozenset({"consumer_unmeasured", "far_consumer_unmeasured",
                               "upred_consumer_unmeasured", "guard_reader_unmeasured"})
#: law rules measured for the exact producer and reader operand ("pair:<table>:<key>")
_PAIR_RULES = ("pred_data_producer_pair",)


def pair_measured(answer: dict) -> bool:
    """Was this law answer measured for this exact producer and reader operand?"""
    rule = answer.get("rule") or ""
    return answer.get("status") in ("CONFIRMED", "measured") and (
        rule.startswith("pair:") or rule in _PAIR_RULES)


class AtLeast(int):
    """A hardware floor that may raise the existing floor but never lower it: a generalised
    law answer for a pair NVIDIA's code reads too rarely to give a minimum."""
    at_least = True


def inputs_id(resolver=None) -> str:
    """What hardware floors are computed from: the timing law, NVIDIA's contract positions
    and the contract's rule switches. A Scheduler built on other inputs holds stale answers."""
    import stall_laws
    R = resolver or stall_laws._timing_resolve()
    return "law=%s;%s" % (R.law_digest(), contract_inputs())


def contract_inputs() -> str:
    """inputs_id's part beside the law: NVIDIA's contract positions, by content, and the
    contract's rule switches."""
    import contract_guard
    import input_identity
    from verify_schedule import positions_path
    # the file's content key: a rewrite that keeps the size and the mtime is another
    k = input_identity.key(positions_path())
    cid = "none" if k[1] is None else ":".join(map(str, k[1:]))
    return "contract=%s;rules=%r" % (cid, contract_guard._pressed_state())


class LawUnreadable(ValueError):
    """The timing law raised on a read that a floors-only profile must answer."""


def _guard_reads(ctext, reg):
    """The reads of ``reg`` the law answers for ``ctext``: (False,) an operand; (True,) the
    @-guard; (True, False) the @-guard that is also an operand, where both must be ready."""
    g = _GUARD.match(ctext or "")
    if g is None or g.group(1) != reg:
        return (False,)
    ops = (ctext[g.end():].split(None, 1) + [""])[1]
    return (True, False) if re.search(r"(?<![\w.])!?%s(?!\w)" % re.escape(reg), ops) else (True,)


def _opcode(text):
    """A row's opcode past its @-guard: what a refusal may name without the row's operands."""
    return (_GUARD.sub("", text or "").split(None, 1) or ["?"])[0]


@dataclass(frozen=True)
class HardwareProfile:
    """Which law answers hardware mode uses, and how much it pads them.

    ``admit``: the law statuses taken. CONFIRMED and measured were timed on
    silicon for this read or its class; inferred applies a bound or a class rule
    to a form or reader route the measurements did not include (the law says
    which), and is left out by default. ``margin``: cycles added to every law
    answer; it can only make the schedule slower and safer.
    ``unmeasured_routes``: with inferred admitted, also take answers whose reader
    route was never timed (UNMEASURED_ROUTES); off by default.
    ``floors_only``: the profile of law_floors, whose answers the law clamp uses only to
    raise an existing floor (partial's law labels and the law_classes census read them
    too). An answer hardware mode leaves out because it could lower a floor too far is
    kept: an inferred warp-MMA source answer (units.tensor.raw_in) and a to_dmma answer.
    A read the law cannot parse refuses (LawUnreadable) rather than keep a lower floor.
    """

    admit: tuple = _MEASURED
    margin: int = 0
    unmeasured_routes: bool = False
    floors_only: bool = False

    def __post_init__(self):
        if not self.admit or any(s not in _STATUSES for s in self.admit):
            raise ValueError("admit takes law statuses from %s" % (_STATUSES,))
        if type(self.margin) is not int or not 0 <= self.margin <= 8:
            raise ValueError("margin must be an integer from 0 to 8")


@dataclass(frozen=True)
class Decision:
    """One answer: the floor, and the law rule and status it came from.

    ``basis``: "class" (a shared rule or a load/store cell), "pair" (a pair the law
    measured, not yet grouped into a cell) or "raise_only" (NVIDIA's code never reads
    the pair, so the answer only raises the existing floor). ``nvidia``: NVIDIA's own
    minimum spacing of the pair, where its code gives one; reported, never applied."""
    cycles: int
    law: int
    rule: str
    status: str
    reason: Optional[str] = None
    basis: str = "pair"
    nvidia: Optional[int] = None


class HardwareTiming:
    """Hardware mode's posture for one arch: the law's answer for each fixed-latency read."""

    #: the lowering hook replaces the existing floor in both directions (unsafe_rows.unsafe_floor)
    replaces = True
    #: the walks may keep its floors (unsafe_rows.keyed): ``observed`` reads its arguments, and the law, NVIDIA's
    #: contract, the bound floor tables and the silicon rules, which verify_schedule.floor_key names
    keyed = True

    def __init__(self, arch: str, profile: Optional[HardwareProfile] = None, resolver=None):
        import stall_laws
        self.arch = canonical_arch(arch, alias=True)
        self.profile = profile or HardwareProfile()
        self.R = resolver or stall_laws._timing_resolve()
        entry = self.R.entry(self.arch) or {}
        missing = [".".join(p) for p in _REQUIRED if _get(entry, p) is None]
        if missing:
            raise ValueError("hardware mode needs the timing law's %s sections for %s; this law "
                             "has none of %s (the law covers %s fully)"
                             % (self.arch, self.arch, ", ".join(missing), ", ".join(supported_arches(self.R))))
        import contract_guard
        import verify_schedule
        contract_guard.contract_refresh()
        self.cells = verify_schedule.timing_module("cells")
        y1 = _get(entry, ("issue", "value1_at_y1")) or {}
        #: the least cycles any answer takes: 1 where the law timed its value-1 reads at yield 1
        self.low = 1 if y1.get("value") is True and y1.get("status") in _MEASURED else 2
        self.law_digest = self.R.law_digest()
        self.inputs = inputs_id(self.R)
        #: the files this object's read descriptions were made from (check_law)
        self.forms = self.R.describe_inputs(self.arch)
        self._memo: dict = {}
        self._nv: dict = {}
        self._rows: dict = {}
        #: the floor tables of the bundle the Scheduler loaded (bind_floors); unbound, the
        #: bundle SASS_SCHED_DATA names
        self.floor_paths = None
        self._tiers = None
        #: bumped by bind_floors: an answer computed under an older binding is not cached
        self._gen = 0
        self._lock = threading.Lock()

    # -- the law's answer for one read ---------------------------------------------------------

    def _kept(self, gen):
        """The memo a call may fill (rsi_core.serve_mode.memo): this law's own, or in a request
        that keeps nothing its batch's own, which reads through to this law's and is dropped when
        the batch ends, so no row text of the request stays on this long-lived object.
        None when the request keeps nothing and no batch is open. Callers read ``_memo`` first."""
        return serve_mode.memo(("hardware_timing", id(self), gen), self._memo)

    def _keep(self, kept, gen, key, value):
        """Store ``value`` in ``kept`` unless a bind_floors since ``gen`` made it stale."""
        if kept is not None:
            with self._lock:
                if self._gen == gen:
                    kept[key] = value

    def decide(self, ptext: str, ctext: str, reg: str) -> Optional[Decision]:
        """The hardware floor of ``ctext`` reading ``reg`` that ``ptext`` wrote, or None (keep
        the existing floor). A register read both as the @-guard and as an operand takes the
        larger of the two answers."""
        key = (ptext, ctext, reg)
        with self._lock:
            if key in self._memo:
                return self._memo[key]
            gen = self._gen
        kept = self._kept(gen)
        if kept is not None and kept is not self._memo:
            got = kept.get(key, _MISS)
            if got is not _MISS:
                return got
        d = self._decide(ptext, ctext, reg)
        self._keep(kept, gen, key, d)
        return d

    def law_value(self, ptext: str, ctext: str, reg: str) -> Optional[int]:
        """The law's own value for ``ctext`` reading ``reg`` that ``ptext`` wrote, with no
        margin, no 15-cycle cap and no NVIDIA basis: the floor every mode keeps. A
        register read both as the @-guard and as an operand takes the larger answer; None when
        the law answers neither read."""
        vals = [v for v, _st, _rule in self.law_answers(ptext, ctext, reg)]
        return max(vals) if vals else None

    def law_answers(self, ptext: str, ctext: str, reg: str) -> Tuple[Tuple[int, str, str], ...]:
        """``(value, status, rule)`` of each read ``law_value`` takes the larger of (the @-guard,
        the operand, or both), so the clamp can hold an inferred one to NVIDIA's pooled class
        floor (slice A). ``law_answers_of`` answers it from the rows' read descriptions."""
        return self.law_answers_of(self.describe(ptext, reg, "p"), self.describe(ctext, reg, "c"),
                                   self.R._kind(reg))

    # -- read descriptions -----------------------------------------------------------------------

    def describe(self, text: str, reg: str, side: str) -> tuple:
        """The read description of row ``text`` writing (``side`` "p") or reading ("c") ``reg``:
        timing/resolve.py's producer_form or consumer_form with the scheduler's register reads and
        writes as marks, and for a reader the reads law_answers takes the larger of (as the
        @-guard, as an operand, or both). It holds no register number and no text, so the law's
        answers keyed by descriptions are exact. A row the law cannot read describes as
        ("!", why), which the answer refuses. Memoized by the row's text and register; a
        request that keeps nothing keeps it in its batch only. It comes as its repr, a
        plain string, so the walks' argument tuples key it by value at the cost of a string
        (stallwalk_native._key); ``law_answers_of`` reads it back with ``_form_of``."""
        import sass_rw
        text = text.rstrip(" ;")
        # the register marks come from the scheduler's R/W model, whose tables load lazily and
        # may be replaced: its generation keys the description rather than refusing the object
        key = ("describe", side, text, reg, sass_rw.rw_generation())
        with self._lock:
            if key in self._memo:
                return self._memo[key]
            gen = self._gen
        kept = self._kept(gen)
        if kept is not None and kept is not self._memo:
            got = kept.get(key, _MISS)
            if got is not _MISS:
                return got
        from analyze_deps import classify_cached
        try:
            # the register reads and writes the scheduler's R/W model sees, as KernelScope's
            # pipeline view passes them: they settle which operands are destinations
            m = classify_cached(text)
            marks = (tuple(m[1]), tuple(m[0]))
            if side == "p":
                d = self.R.producer_form(self.arch, text, reg, marks)
            else:
                d = self.R.consumer_form(self.arch, text, reg, marks) + (_guard_reads(text, reg),)
        except Exception as e:      # noqa: BLE001 - refused where the answer is read
            d = ("!", "%s: %s" % (type(e).__name__, _opcode(text)))
        s = repr(d)
        self._keep(kept, gen, key, s)
        self._keep(kept, gen, ("form_of", s), d)
        return s

    def _form_of(self, s: str) -> tuple:
        """The description ``describe`` gave as ``s``, kept beside it: in this law's memo, or in
        a request that keeps nothing in its batch only."""
        key = ("form_of", s)
        with self._lock:
            got = self._memo.get(key, _MISS)
            gen = self._gen
        if got is not _MISS:
            return got
        kept = self._kept(gen)
        if kept is not None and kept is not self._memo:
            got = kept.get(key, _MISS)
            if got is not _MISS:
                return got
        import ast
        got = ast.literal_eval(s)       # a repr of str, int, bool, None and tuples only
        self._keep(kept, gen, key, got)
        return got

    def law_answers_of(self, pd: str, cd: str, kind: str) -> Tuple[Tuple[int, str, str], ...]:
        """``law_answers`` from read descriptions (``describe``) and the register's kind, memoized
        by exactly those."""
        key = ("law_answers", pd, cd, kind)
        with self._lock:
            if key in self._memo:
                return self._memo[key]
            gen = self._gen
        kept = self._kept(gen)
        if kept is not None and kept is not self._memo:
            got = kept.get(key, _MISS)
            if got is not _MISS:
                return got
        pd, cd = self._form_of(pd), self._form_of(cd)
        reads = cd[4] if cd[0] == "c" else (False,)
        v = tuple((a["value"], a.get("status") or "", a.get("rule") or "")
                  for a in (self._law_of(pd, cd, kind, guard) for guard in reads) if a is not None)
        self._keep(kept, gen, key, v)
        return v

    def _decide(self, ptext, ctext, reg):
        parts = []
        # the guard predicate that is also an operand: both reads must be ready
        for guard in _guard_reads(ctext, reg):
            a = self._law(ptext, ctext, reg, guard)
            d = None if a is None else self._hold(a, ptext, ctext, reg, guard)
            if d is None:
                return None
            parts.append(d)
        d = max(parts, key=lambda x: x.cycles)
        if any(x.basis == "raise_only" for x in parts):
            d = Decision(d.cycles, d.law, d.rule, d.status, d.reason, "raise_only", d.nvidia)
        return d

    def _hold(self, a, ptext, ctext, reg, guard) -> Optional[Decision]:
        """One read's floor: the law's value (1 counts as 2, see ``low``) plus the margin. None (keep the
        existing floor) when that is above 15: no admitted answer needs more than one stall
        field, so the scheduler's rule for a saturated window (one row at 15 is accepted behind
        an interlocked producer, stall_rows.SAT_INTERLOCKED) never relaxes a law value or a
        margin. Where NVIDIA's code never reads the pair, the answer only raises the existing
        floor (no sample is no permission to go lower)."""
        cycles = max(a["value"], self.low) + self.profile.margin
        if cycles > 15:
            return None
        nv, sampled = self.nvidia(ptext, ctext, reg, guard)
        basis = ("pair" if pair_measured(a) else "class") if sampled else "raise_only"
        return Decision(cycles=cycles, law=a["value"], rule=a["rule"], status=a["status"],
                        reason=a.get("reason"), basis=basis, nvidia=nv)

    def nvidia(self, ptext, ctext, reg, guard=False) -> tuple:
        """NVIDIA's own spacing of this read in its code (``timing/contract.py``), as
        ``(minimum, sampled)``.

        ``minimum`` comes from the narrowest pool with at least STRONG_MIN_N (30) reads among
        the exact pair, the pair by signature and the producer into the reader's root
        instruction; None when none has them. Reads into other instructions never count: they
        say nothing about this reader. ``sampled`` says one of those pools has any read.

        An arch without a position census (sm_100a, sm_103a) asks the bundle's floor tiers
        instead, which count the same arch's NVIDIA code by pair (``contract.floors``)."""
        import contract_guard
        from analyze_deps import kind_of
        k = kind_of(reg)
        kr = k if k in ("R", "UR") else k + (".G" if guard else ".D")
        try:
            cf = contract_guard.contract_floors(contract_guard._contract_arch(self.arch))
        except contract_guard.ContractUnavailable:
            return None, False
        if cf is None:
            return self._nvidia_floors(ptext, ctext, kr)
        if kr not in cf[0].KINDS:
            return None, False
        C, fl = cf
        key = (C.opcode(ptext), kr, C.opcode(ctext))
        with self._lock:
            hit = self._nv.get(key)
        if hit is not None:
            return hit
        hit = _pool_min(C, fl, key, kr)
        if fl.clean:
            # the clean-window rule only raises (contract.pair): every window bounds it
            every = _pool_min(C, C._every_window(fl), key, kr)
            vals = [v for v in (hit[0], every[0]) if v is not None]
            hit = (max(vals) if vals else None, hit[1] or every[1])
        with self._lock:
            self._nv[key] = hit
        return hit

    def bind_floors(self, floors_full, floors_strict):
        """Read NVIDIA's spacing from these floor tables, the ones the Scheduler loaded,
        never from whatever bundle the environment names later."""
        with self._lock:
            self.floor_paths = (floors_full, floors_strict) if floors_full and floors_strict else None
            self._tiers = None
            self._gen += 1
            self._nv.clear()
            self._memo.clear()

    def _floor_tiers(self):
        """The bound bundle's floor tiers for this arch (a contract.Floors with no census),
        read as the scheduler reads its artifacts (a raw or a .zst pickle), once per binding;
        None without them."""
        with self._lock:
            got, paths = self._tiers, self.floor_paths
        if got is not None:
            return got or None
        import artifact_io
        import predict_stall
        import verify_schedule
        C = verify_schedule.timing_module("contract")
        try:
            full_p, strict_p = paths or C.paths()
            got = C.Floors(self.arch, predict_stall._load_pickle_cached(full_p),
                           predict_stall._load_pickle_cached(strict_p), {}, pressed=False, clean=False)
        except (OSError, ValueError, artifact_io.ArtifactError):
            got = False
        with self._lock:
            if self.floor_paths == paths and self._tiers is None:
                self._tiers = got
        return got or None

    def _nvidia_floors(self, ptext, ctext, kr) -> tuple:
        """``nvidia`` from the bundle's floor tiers: the strict tier's exact pair and, for a
        register read, the mined tier's pair by signature. The minimum is the first of those
        with STRONG_MIN_N reads, and ``sampled`` says one has any. A predicate's mined row
        pools its guard and operand reads, so a predicate read counts only its strict row,
        which keeps the two apart. Without the floors no pair is sampled, so every answer
        only raises the existing floor."""
        import verify_schedule
        C = verify_schedule.timing_module("contract")
        p, c = C.opcode(ptext), C.opcode(ctext)
        key = ("floors", p, kr, c)
        with self._lock:
            hit, gen = self._nv.get(key), self._gen
        if hit is not None:
            return hit
        fl = self._floor_tiers()
        tiers = []
        if fl is not None:
            ss = fl.strict["raw"].get((p, kr, c))
            if ss is not None:
                tiers.append((int(ss[0]), int(ss[1] or 0)))
            mm = None if "." in kr else fl.mined["raw"].get((C.sig(p), kr, C.sig(c)))
            if mm is not None:
                tiers.append((int(mm[0]), int(mm[1] or 0)))
        hit = (next((v for v, n in tiers if n >= C.STRONG_MIN_N), None), any(n > 0 for _, n in tiers))
        with self._lock:
            if self._gen == gen:
                self._nv[key] = hit
        return hit

    def check_law(self):
        """Refuse when the law or NVIDIA's contract changed after this posture was built: its
        cached answers would mix two versions. Build a new Scheduler (sass_sched.load keys on
        both)."""
        now = inputs_id(self.R)
        if now != self.inputs:
            raise ValueError("the timing law or NVIDIA's contract changed after this hardware "
                             "Scheduler was built (%s -> %s); build a new one" % (self.inputs, now))
        if self.R.describe_inputs(self.arch) != self.forms:
            raise ValueError("the pipe catalogs or MMA widths the timing law's read descriptions "
                             "read changed after this hardware Scheduler was built; build a new "
                             "one")

    def _law(self, ptext, ctext, reg, guard):
        return self._law_of(self._form_of(self.describe(ptext, reg, "p")),
                            self._form_of(self.describe(ctext, reg, "c")), self.R._kind(reg), guard)

    def _law_of(self, pd, cd, kind, guard):
        # a row the law cannot describe, or whose form resolve() refused, refuses here, whichever
        # table would answer the read (a pair table needs no form, but the law cannot read the row)
        bad = pd if pd[0] == "!" else cd if cd[0] == "!" else next(
            (("!", k[1:]) for k in (pd[2], cd[2])
             if isinstance(k, str) and k.startswith(self.R._FORM_ERROR)), None)
        try:
            if bad is not None:
                raise ValueError(bad[1])
            a = self.R.raw_ready_of(self.arch, pd, cd, kind, guard=guard)
            c = None if guard else self.cells.read_of(self.arch, pd, cd, kind, resolver=self.R)
        except Exception as e:
            if self.profile.floors_only:
                # a floor that only raises cannot read "no answer" as "no raise": the read
                # refuses, naming the rows' opcodes
                raise LawUnreadable("the timing law could not read %s -> %s (%s): %s" % (
                    pd[1] if pd[0] == "p" else "?", cd[1] if cd[0] == "c" else "?", kind,
                    type(e).__name__)) from e
            return None            # hardware mode: an unmodelled read keeps the existing floor
        if kind == "UR" and not self._uniform_result_of(pd):




            return None
        if c is not None:
            # a memory operand: its load/store cell decides, unless another table answers
            # this very read (a 64-bit half) with more. That answer stands as the resolver
            # gave it: an inferred one (tables that disagree) leaves the existing floor.
            rule = (a or {}).get("rule") or ""
            other = a if rule.startswith("pair:") and not rule.startswith("pair:lsu_pairs:") else None
            a = other if other is not None and other["value"] > c["value"] else dict(c, reason=None)
        if not a or not isinstance(a.get("value"), int) or a["value"] < 1:
            return None
        if a.get("status") not in self.profile.admit:
            return None
        if (a.get("route_unmeasured") or a.get("reason") in UNMEASURED_ROUTES) \
                and not self.profile.unmeasured_routes:
            return None
        rule = a.get("rule") or ""
        floors_only = self.profile.floors_only
        if any(rule == x or rule.startswith(x + ":")
               for x in (_FLOORS_ONLY_EXCLUDED if floors_only else _EXCLUDED_RULES)):
            return None
        if (rule == "pair:raw_in" or rule.startswith("pair:raw_in:")) and not floors_only and (
                a.get("status") not in _MEASURED or not self._raw_in_timed(rule)):
            return None
        return a

    def _raw_in_timed(self, rule) -> bool:
        """Only entries qualified for every required shape may lower the class bound."""
        key = rule.split(":", 2)[2] if rule.count(":") >= 2 else ""
        entry = self.R.law()['archs'].get(self.arch) or {}
        ri = (((entry.get("units") or {}).get("tensor") or {}).get("raw_in") or {})
        e = ri.get(key) if key else None
        return isinstance(e, dict) and e.get("all_shapes_timed") is True

    def _refines_hmma_class(self, d) -> bool:
        """Does this answer time the very HMMA source register the `hmma_operand` class floor
        covers with its slowest register's value? Only a raw_in register answer where NVIDIA's
        code reads the pair does; a raise-only answer never lowers anything."""
        return d.basis != "raise_only" and (d.rule or "").startswith("pair:raw_in:")

    def operand_law(self, ptext, ctext, reg) -> Optional[int]:
        """The cycles a legacy HMMA source read takes here when its register was timed (the law
        window check reads it in place of the `hmma_operand` class value), else None."""
        d = self.decide(ptext, ctext, reg)
        if d is None or not self._refines_hmma_class(d):
            return None
        return d.cycles

    def _uniform_result_of(self, pd) -> bool:
        """Does the law describe this producer's uniform-register result: a uniform-unit op, or
        a producer with its own law entry (fixed_overrides, as R2UR and UMOV have)?"""
        mn = pd[1]
        try:
            units = set((self.R.form(pd[2]).get("units") or {}).get("value") or ())
        except Exception:          # an unparsable producer: no answer
            mn, units = "", set()
        entry = self.R.law()['archs'].get(self.arch) or {}
        own = (entry.get("fixed_overrides") or {}).get("values") or {}
        return "uniform" in units or mn in own or mn.split(".")[0] in own

    # -- the floor chain's lowering hook (unsafe_rows) -------------------------------------------

    def observed(self, cls, arch, pfs, cfs, kind, pos):
        """The hardware floor of one pair for the floor chain, or None to keep its own.

        Only RAW pairs whose texts the chain passes (``pos.texts``) are answered. The answer
        is raised to any silicon floor the scheduler holds for the pair, so a measured
        counterexample is never lowered past."""
        if cls != "raw" or canonical_arch(arch, alias=True) != self.arch or not pos:
            return None
        import barrier_flow
        import silicon_rules
        texts = getattr(pos, "texts", None)
        if not texts or len(texts) != 3 or not all(isinstance(t, str) for t in texts):
            return None
        bank = kind.split(".")[0]
        # the silicon rules are read again when their file changes, so the answer names the ones it came from
        key = ("observed", texts, bank, barrier_flow._Snap((silicon_rules.data(),)))
        with self._lock:
            if key in self._memo:
                return self._memo[key]
            gen = self._gen
        kept = self._kept(gen)
        if kept is not None and kept is not self._memo:
            got = kept.get(key, _MISS)
            if got is not _MISS:
                return got
        d = self.decide(*texts)
        v = None
        if d is not None:
            # the operand roles follow from the texts and the register, so they need no key
            from analyze_deps import classify_cached
            from mine_floors_strict import full_sig
            # a timed HMMA source register replaces the floors that pad every register to the
            # slowest one's value; every floor backed by a silicon record still holds
            refine = self._refines_hmma_class(d)
            sf = silicon_floor(self.arch, classify_cached(texts[0])[2],
                               classify_cached(texts[1])[2], bank, pos, full_sig(texts[0]),
                               **({"timed_hmma": True} if refine else {}))
            v = d.cycles if sf is None else max(d.cycles, sf)
            if d.basis == "raise_only":
                v = AtLeast(v)
        self._keep(kept, gen, key, v)
        return v

    def label(self, cls, pfs, cfs):
        return "hardware:" + cls

    def lowered(self):
        """What the build label says: the posture, its profile and the law's identity."""
        return [{"mode": POSTURE, "arch": self.arch, "law": self.law_digest, "inputs": self.inputs,
                 "admit": list(self.profile.admit), "margin": self.profile.margin,
                 "below_nvidia": "measured answers and classes, where NVIDIA's code reads the pair",
                 "guaranteed": False}]

    def owns_row(self, text: str) -> bool:
        """A fixed-latency ALU / FMA / uniform instruction (not tensor): its stall may go
        below the NVIDIA-imitation baseline when the hardware floors allow it."""
        with self._lock:
            hit = self._rows.get(text)
        if hit is not None:
            return hit
        # a request that keeps nothing keeps its rows in its batch's own memo only
        kept = serve_mode.memo(("hardware_timing.rows", id(self)), self._rows)
        if kept is not None and kept is not self._rows:
            got = kept.get(text, _MISS)
            if got is not _MISS:
                return got
        try:
            mn = self.R.operand_roles(text)[0]
            r = self.R.resolve(self.arch, mn, text)
        except Exception:          # an unparsable row keeps the baseline
            r, mn = {}, ""
        units = (r.get("units") or {}).get("value") or ()
        own = bool(r.get("fixed")) and mn.split(".")[0] not in self.R.MMA_ROOTS and \
            bool(set(units) & {"alu", "fma", "fmaheavy", "uniform"})
        if kept is not None:
            with self._lock:
                kept[text] = own
        return own


def _pool_min(C, fl, key, kr):
    """(minimum, sampled) over the narrowest of the reader-specific contract pools with
    STRONG_MIN_N reads; see HardwareTiming.nvidia."""
    pools = [pe for name, pe in C._pools(fl, key[0], kr, key[2], None)
             if pe is not None and name != "producer_any_position"]
    strong = next((pe for pe in pools if pe[1] >= C.STRONG_MIN_N), None)
    return (int(strong[0]) if strong is not None else None, any(pe[1] > 0 for pe in pools))


def _get(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def supported_arches(resolver=None) -> list:
    """The arches whose timing law holds every section hardware mode reads."""
    import stall_laws
    R = resolver or stall_laws._timing_resolve()
    return [a for a in R.archs() if all(_get(R.entry(a) or {}, p) is not None for p in _REQUIRED)]


def census_arches(resolver=None) -> list:
    """The supported arches that also have NVIDIA's position census
    (``timing/contract_positions.json``). Inline SASS needs it: its below_contract label names
    every read the block puts below NVIDIA's contract, and only the census can find them."""
    import contract_guard
    contract_guard.contract_refresh()
    out = []
    for a in supported_arches(resolver):
        try:
            if contract_guard.contract_floors(contract_guard._contract_arch(a)) is not None:
                out.append(a)
        except contract_guard.ContractUnavailable:
            pass
    return out


def silicon_floor(arch, pfs, cfs, kind, pos, pfull=None, timed_hmma=False):
    'The largest silicon-measured RAW floor the scheduler holds for this pair, or None.'
    import silicon_rules as sr
    ev = sr.raw_evidence(arch, pfs, cfs, kind) or {}
    if timed_hmma and not ev.get("fixed_pair"):
        ev = {}
    vals = [ev.get("cycles"),
            _class_floor(arch, pfs, cfs, kind, (HMMA_CLASS_RULE,) if timed_hmma else ()),
            sr.raw_prod_floor(arch, pfull or pfs, kind, cfs)]
    if pos is not None:
        pd, cr = pos[0], pos[1]
        roles = getattr(cr, "units", None) or (cr,)
        a = canonical_arch(arch)
        p_ = "LOP3" if pfs == "LOP3.LUT" else pfs
        c_ = "LOP3" if cfs == "LOP3.LUT" else cfs
        for rec in sr.position_index(a).get((p_, c_, kind), ()):
            if rec[3] and sr._pos_match(rec[0], str(pd)) and any(sr._pos_match(rec[1], str(u)) for u in roles):
                vals.append(rec[2])
    vals = [v for v in vals if isinstance(v, int)]
    return max(vals) if vals else None


def _class_floor(arch, pfs, cfs, kind, skip=()):
    """``silicon_rules.class_raw_floor`` without the class rules named in ``skip``. Only a rule
    keyed by consumer root can be left out; when a rule keyed by consumer pipe also matches,
    the full class floor stands, so leaving a rule out never guesses."""
    import silicon_rules as sr
    full = sr.class_raw_floor(arch, pfs, cfs, kind)
    if not skip or full is None:
        return full
    pr, cr = pfs.split(".", 1)[0], cfs.split(".", 1)[0]
    best = None
    for r in sr.data().get("raw_class_floors", {}).get(canonical_arch(arch)) or ():
        if not isinstance(r, dict) or kind not in (r.get("kinds") or ()) \
                or pr not in (r.get("producers") or ()):
            continue
        if not r.get("consumers"):
            return full          # a pipe-keyed rule matches the producer: keep every rule
        if r.get("name") in skip or cr not in r["consumers"]:
            continue
        if isinstance(r.get("cycles"), int) and (best is None or r["cycles"] > best):
            best = r["cycles"]
    return best


_LAW_FLOORS: dict = {}








LAW_FLOOR_PROFILE = HardwareProfile(admit=_STATUSES, unmeasured_routes=True, floors_only=True)


def law_floors(arch: str) -> Optional[HardwareTiming]:
    """The timing law's answers for ``arch``'s fixed-latency reads (LAW_FLOOR_PROFILE), which
    every mode keeps as floors; None where the law lacks a section hardware mode reads.
    One per arch and set of inputs, so a changed law is never answered from an older one: the
    key holds the law, NVIDIA's contract, and the files a read description reads
    (resolve.describe_inputs). A walk asks once per call and hands the object down."""
    import stall_laws
    a = canonical_arch(arch, alias=True)
    key = (a, inputs_id(), stall_laws._timing_resolve().describe_inputs(a))
    if key not in _LAW_FLOORS:
        try:
            _LAW_FLOORS[key] = HardwareTiming(arch, LAW_FLOOR_PROFILE)
        except ValueError:
            _LAW_FLOORS[key] = None
    return _LAW_FLOORS[key]


#: (the silicon_rules data the class_law_value memo last saw, a generation that moves when it
#: changes): a reload, or a test's stand-in table, so a memo entry never outlives its table. One
#: tuple, replaced whole, so a reader without the lock never sees a half-made pair.
_CLASS_RULES = (None, 0)
_CLASS_RULES_LOCK = threading.Lock()


def _class_rules_gen():
    global _CLASS_RULES
    import silicon_rules
    d = silicon_rules.data()
    cur = _CLASS_RULES
    if cur[0] is d:
        return cur[1]
    with _CLASS_RULES_LOCK:
        if _CLASS_RULES[0] is not d:
            _CLASS_RULES = (d, _CLASS_RULES[1] + 1)
        return _CLASS_RULES[1]


def class_law_value(law, arch, answers, pfs, kr, cfs, crole, prole):
    'class law value.'
    roles = tuple(str(u) for u in (getattr(crole, "units", None) or (crole,)))
    memo = getattr(law, "_memo", None)
    key = ("class_law_value", _class_rules_gen(), arch, tuple(answers), pfs, kr, cfs, roles,
           None if prole is None else str(prole))
    kept = None
    if memo is not None:
        with law._lock:
            if key in memo:
                return memo[key]
            gen = law._gen
        kept = serve_mode.memo(("hardware_timing", id(law), gen), memo)
        if kept is not None and kept is not memo:
            got = kept.get(key, _MISS)
            if got is not _MISS:
                return got
    import silicon_rules
    # the timing law's digest, which law_classes.py records: a class comes from timing answers
    # only, so a contract rewrite after a floor-table re-pin leaves the table in force
    digest = getattr(law.R, "timing_digest", None)
    sha = digest() if digest is not None else "none"   # an unknown law matches no table
    vals = []
    for v, status, rule in answers:
        if status not in _MEASURED and prole is not None:
            law_v = v
            # each layer answers from its own windows alone, and the lower answer stands
            for layer in silicon_rules.LAW_CLASS_LAYERS:
                fl = [silicon_rules.law_class_floor(arch, rule, law_v, pfs, cfs, kr, prole, r,
                                                    law_sha=sha, layer=layer) for r in roles]
                if fl and None not in fl:
                    bound = []
                    for r, c in zip(roles, fl):
                        f = silicon_rules.law_read_figure(arch, pfs, cfs, kr, prole, r,
                                                          law_sha=sha, layer=layer)
                        # no clean window of this read at any position: the class does not answer
                        bound.append(law_v if f is None else max(c, f))
                    v = min(v, max(bound))
        vals.append(v)
    out = max(vals) if vals else None
    if kept is not None:
        with law._lock:
            if law._gen == gen:
                kept[key] = out
    return out


def law_clamp(arch, pfs, kr, cfs, pos, m, clean=True, law=None):
    """``m`` raised to the timing law's value for this RAW read, or ``m`` itself where
    the law has no answer or ``pos`` carries neither the read's descriptions nor its rows. The law
    answers from the two rows' read descriptions (``pos.law``: the law, producer and consumer
    descriptions and the register's kind, as unsafe_rows.with_law attaches them; or ``pos.texts``,
    described here), so the answer never depends on what else the process scheduled. An
    inferred answer raises only to NVIDIA's pooled class floor where its class has the windows,
    never below the exact read's own figure at its position (in the record's layer, its slowest
    known position's where the read is not known at this one), and only for a read that has one
    (``class_law_value``). A window with no floor (None) takes the law only when it is clean: in
    any other a wait the chain trusts covers the read. ``law``: the caller's ``law_floors(arch)``,
    when it holds one. Returns (floor, raised)."""
    if m is None and not clean:
        return m, False
    reads = getattr(pos, "law", None)
    if reads is not None:
        law, pd, cd, kind = reads
    else:
        rows = getattr(pos, "texts", None)
        if rows is None:
            return m, False
        law = law or law_floors(arch)
        if law is None:
            return m, False
        ptext, ctext, reg = rows
        pd, cd, kind = law.describe(ptext, reg, "p"), law.describe(ctext, reg, "c"), law.R._kind(reg)
    v = class_law_value(law, arch, law.law_answers_of(pd, cd, kind), pfs, kr, cfs, pos[1], pos[0])
    if v is None or (m is not None and m >= v):
        return m, False
    return v, True


def load(arch: str, profile: Optional[HardwareProfile] = None) -> HardwareTiming:
    """The hardware posture for ``arch``; an arch whose law lacks a needed section refuses."""
    return HardwareTiming(arch, profile)
