"""Preserve kernel wait masks after the scheduler fills inserted rows.

The strict scheduler can demand extra waits even on untouched compiler output, which is no
authority to change a measurement. Restore the emitter's declared masks, then check the
program: only an original, local, unscoreboarded WAR observation at unchanged-or-greater
spacing is inherited. A predicated row in the window does not stop that (Triton's vadd on
sm_120a: the verifier credits no cover from a guarded setter), as long as no row of ours in
the window can write the guard (``_moves_a_guard``).
"""
import collections
import re
from typing import Optional

from .. import operation_budget as budget_clock, schedule
from ..sasstext import own_ret_base
from . import epilogue
from .model import KtimeError

# A predicate register as the scheduler's R/W classifier names it.
_PRED = re.compile(r"U?P[0-6]")
# THE UP SAVE's rows as a shard's listing prints them (epilogue.exit_site_rows).
_UP_SAVE = re.compile(r"UP2UR\.B3 UR(\d+), UPR, UR(\d+), 0xff")
_UP_RESTORE = re.compile(r"UR2UP UPR, UR(\d+)\.B3")
_UP_VOTE = re.compile(r"VOTEU\.ALL UP([0-6]), !?P[0-6]")
_UP_BRANCH = re.compile(r"BRA\.U UP([0-6]), ")
_UP_SPACER = re.compile(r"UMOV UR(\d+), ")


def _up_save_sites(texts, ours) -> set:
    """The rows of every whole THE UP SAVE site among ``ours``: our pinned NOP, the save
    into URs, the vote into UPk, the exit-word UMOV into another UR, the BRA.U on UPk and the
    restore from URs, in a row. No kernel row runs between the save and the restore, the branch leaves the kernel
    for good, and the restore writes back every UP the save read, so to a kernel row the site
    writes no predicate. A save or restore in any other shape is not one (and refuses)."""
    mine = set(ours)

    def text(q):
        return " ".join(str(texts[q]).split(";", 1)[0].split())
    rows = set()
    for q in ours:
        save = _UP_SAVE.fullmatch(text(q))
        site = range(q - 1, q + 5)
        if save is None or save.group(1) != save.group(2) or not set(site) <= mine:
            continue
        vote = _UP_VOTE.fullmatch(text(q + 1))
        branch = _UP_BRANCH.match(text(q + 3))
        back = _UP_RESTORE.fullmatch(text(q + 4))
        spacer = _UP_SPACER.match(text(q + 2))
        if (text(q - 1) == "NOP" and vote is not None
                and spacer is not None and spacer.group(1) != save.group(1)
                and branch is not None and branch.group(1) == vote.group(1)
                and back is not None and back.group(1) == save.group(1)):
            rows.update(site)
    return rows


def _p_save_sites(texts, ours) -> set:
    """The rows of every whole THE P SAVE site among ``ours`` (epilogue.p_save_site): the
    P2R of Pk alone into Rs, our ballot and count, the completion test into Pk, the exit-word
    UMOV, the branch on Pk and the ISETP that sets Pk from Rs, in a row. No kernel row runs
    between the save and the restore, the branch leaves for the exit block, which runs once no
    lane is left, and the restore puts back the Pk the save read, so to a kernel row the site
    writes no predicate (its other rows write URs and Rs only). A save or restore in any other
    shape is not one."""
    mine = set(ours)

    def text(q):
        return " ".join(str(texts[q]).split(";", 1)[0].split())
    rows = set()
    for q in ours:
        if not text(q).startswith("P2R "):
            continue
        site = epilogue.p_save_site(text, len(texts), q)
        if site is not None and set(range(site.first, site.last + 1)) <= mine:
            rows.update(range(site.first, site.last + 1))
    return rows


def _moves_a_guard(texts, origins, lo: int, hi: int, after_only: bool = False) -> bool:
    """Does a row ktime inserted in ``[lo, hi]`` write a predicate the window's own rows read? A
    guard is the kernel's only while nothing of ours can write it. A row of ours that only
    reads a predicate passes; an unclassifiable one refuses. ``after_only``: only a row after
    ours counts (a guard read before it was already read). A whole THE UP SAVE site
    (``_up_save_sites``) or THE P SAVE site (``_p_save_sites``) writes no predicate a kernel row
    sees."""
    ours = [q for q in range(lo, hi + 1) if origins[q] in (None, "new")]
    if not ours:
        return False
    from . import plan as plan_mod  # lazy: plan imports the stall tree
    mods = plan_mod.stall_modules("analyze_deps", "sass_rw")
    ad, sr = mods["analyze_deps"], mods["sass_rw"]
    saved = _up_save_sites(texts, ours) | _p_save_sites(texts, ours)

    def rw(q):
        """(reads, writes) of row ``q``: R2P / UR2UP's whole-bank effects, else the
        classifier's, the root from the parser both models use. A row of a whole UP or P save
        site writes no predicate the window's kernel rows see."""
        if q in saved:
            return set(), set()
        text = texts[q]
        try:
            if sr.parse_inst(text)[2] in ad.BANK_MOVE_ROOTS:
                m = ad.bank_move_rw(text)
            else:
                m = ad.classify_cached(text)
        except Exception:                   # noqa: BLE001 - unknown row: refuse
            return None
        return None if m is None else (set(m[0]), set(m[1]))

    if after_only:
        later = set()
        for q in range(hi, lo - 1, -1):
            m = rw(q)
            if m is None:
                return True
            if q in ours:
                if m[1] & later:
                    return True
            else:
                later |= {r for r in m[0] if _PRED.fullmatch(r)}
        return False
    read = set()
    for q in range(lo, hi + 1):
        if q in ours:
            continue
        m = rw(q)
        if m is None:
            return True
        read |= {r for r in m[0] if _PRED.fullmatch(r)}
    if not read:
        return False
    for q in ours:
        m = rw(q)
        if m is None or m[1] & read:
            return True
    return False


def _landings_context(sass_sched):
    """``sass_sched.cfg.jump_table_landings`` of the checkout, or a no-op context for one
    without it or with the older pc-only keying (which could apply one function's landings
    to another's BRX)."""
    import contextlib
    import importlib
    import inspect
    try:
        cfg = importlib.import_module(sass_sched.__name__ + ".cfg")
        jtl = cfg.jump_table_landings
        if "texts" in inspect.signature(jtl).parameters:
            return jtl
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    return lambda _by_addr, _texts: contextlib.nullcontext()


def verify_hazards(f, his, arch=None):
    """The verifier's blocking hazards of rows ``f`` with control words ``his``, in the one
    posture every ktime gate uses (strict CFG, INFO dropped, proven jump-table landings)."""
    return hazards_with(schedule._load_stall_mods(), f, his, arch)


def hazards_with(mods, f, his, arch=None):
    """``verify_hazards`` with the stall modules given."""
    vb = mods["verify_barriers"]
    landings = _landings_context(mods.get("sass_sched"))
    st, yl, wr, rd, wt = schedule._unpack_lists(his)
    # Proven jump-table landings, as the edit lane's fill saw them: without them every BRX is
    # unresolved and a callee RET beside a switch stays open.
    brx = getattr(f, "brx_targets", None) or {}
    by_addr = {int(f.addrs[k]): tuple(int(f.addrs[t]) for t in ts)
               for k, ts in brx.items()}
    arch = arch if arch is not None else f.arch
    # sm_80/86/87/89: a global-memory row reads the descriptor pair its word names, which the
    # verifier sees only when the text names it too (FunctionFacts carry the words)
    from kerneltools.sassedit import name_hidden_pairs
    texts = own_ret_base(name_hidden_pairs(f.texts, getattr(f, "ics", None), arch),
                         f.addrs, getattr(f, "function", None))
    # Filed under these texts: the other body checked in this process sees none.
    with landings(by_addr, texts):
        return vb.blocking(vb.verify_barriers(
            texts, None, stalls=st, ylds=yl, wrtdb=wr, readb=rd,
            watdb=wt, arch=arch, info=False,
            addrs=f.addrs, strict_bb=True, cfg=True, strict=True))


def _original_hazards(facts) -> list:
    """``verify_hazards`` of the original's own rows and words: the same for every shard of a
    build, so inside its proofs scope (pristine.proofs_scope) found once per content."""
    from . import pristine as pristine_mod
    memo = pristine_mod._PROOFS.get()
    key = pristine_mod._census_key(facts) if memo is not None else None
    if key is None:
        return verify_hazards(facts, facts.his, arch=facts.arch)
    got = memo.get(("hazards", key))
    if got is None:
        got = memo[("hazards", key)] = tuple(verify_hazards(facts, facts.his, arch=facts.arch))
    return list(got)


def restore(facts, patched, origins, declared, *, waive_pristine=False,
            stores_private=False,
            waived_out=None, against=None, drains=None, moved_out=None,
            forced=None, forced_out=None):
    """Return (high words, removed bits by base row, inherited observations). The caller must
    still run the full identity gate; this never writes a cubin.

    A hazard left at a kernel row that a wait on its scoreboard fixes moves that wait onto the
    nearest ktime row every path from the producer into that row passes (``_carrier``); one left
    at a row of ktime's exit block goes in that row's own word (``_own_wait``). The words
    are then checked again. ``moved_out`` ({patched row: wait bits}) gets those moves, the
    restore's third kind of change; a hazard no ktime row can carry refuses, and its refusal
    names the kernel row in ``detail.uncarried`` when a NOP of ktime's in front of that row
    could carry it (the builder's next round puts one there). A moved wait delays
    every path through its row, so in lifetime mode the builder checks ktime's own rows again on
    the words that ship: ``lifetime.verify_end_pair`` refuses a wait moved onto the
    exit timer read, which would part it from the exit clock read.

    ``waive_pristine`` (``facts`` vouched unedited): a hazard left that the original also has,
    covered no worse, is the compiler's pair, appended to ``waived_out``; others refuse.
    ``against`` (stage 2): ``(original facts, composed)``: hazards are judged against the
    original through the composed origins and its compiler-own pairs, never against the
    unvouched stage-1 cubin; a pair on an inserted row has no original pc and refuses.
    ``drains``: {base row: wait bits} the shipped row waits on wherever the scheduler put the
    wait (``verify.syscall_drains``).

    ``forced`` (force's second build only): the keys (``forced_keys``) of the records
    this shard's apply-project shipped unproven. A hazard left whose key is one of them passes
    and goes to ``forced_out``; a record the key cannot name (a pc two rows carry, a record
    without the walk's fields) is not one of them and refuses. A forced record passes before
    any move, so the restore moves no wait for it and it ships as force shipped it, the
    compiler's own pair, with no wait of ktime's added. Every other hazard, one the take-back
    or a moved wait makes included, is judged as without force."""
    drains = drains or {}
    kept = [i for i, o in enumerate(origins or ()) if o not in (None, "new")]
    if len(kept) != len(facts.his):
        return list(patched.his), {}, []
    words = list(patched.his)
    removed = {}
    for b, p in enumerate(kept):
        want = (declared[b][4] if b in declared else (facts.his[b] >> 52) & 63) | drains.get(b, 0)
        added = ((words[p] >> 52) & 63) & ~want
        if added:
            words[p] &= ~(added << 52)
            removed[b] = added
        words[p] |= drains.get(b, 0) << 52
    if not removed and words == list(patched.his):
        return words, {}, []

    def hazards(f, his):
        if f is facts and his is facts.his:
            return _original_hazards(facts)
        return verify_hazards(f, his, arch=facts.arch)

    def local_war(h, f):
        # A held reader's window is never noted floor-met; its identity vouches.
        return (h.rule == "S4" and h.kind == "war-nosb" and h.bar == -1
                and ("floor-met" in h.note or "held" in h.note.split(","))
                and 0 <= h.j < h.i < len(f.his)
                and f.cfg.block_of[h.j] == f.cfg.block_of[h.i])

    original = {}
    for h in hazards(facts, facts.his):
        if local_war(h, facts):
            original[(h.i, h.j, h.reg)] = h
    base_of = {p: b for b, p in enumerate(kept)}

    # the kernel pcs a forced record can name a row by (force's second build only)
    once = _pcs_once(origins) if forced is not None else frozenset()

    def judge():
        """``(inherited, refused, waived, passed)`` of ``words`` as they stand: the original's
        local windows inherited, then the waiver the caller armed, then the records force
        shipped."""
        inherited, refused = [], []
        for h in hazards(patched, words):
            i, j = base_of.get(h.i), base_of.get(h.j)
            prior = original.get((i, j, h.reg))
            # The overflow summary that folded a held read names only its newest folded row, and
            # the held read may sit on any path into i: every original row is its window.
            toks = h.note.split(",")
            whole = "unsb-overflow" in toks and "held" in toks
            if not (prior and local_war(h, patched) and h.spacing >= prior.spacing) \
                    or _moves_a_guard(patched.texts, origins, 0 if whole else h.j, h.i,
                                      after_only=whole):
                refused.append(h)
                continue
            # spacing rows, setter rows: the whole function, its last row too, or the window
            sp, st = ((range(len(kept)), range(len(kept))) if whole
                      else (range(j, i), range(j, i + 1)))

            def gap(b):
                return sum((words[p] >> 41) & 15
                           for p in range(kept[b], kept[b + 1] if b + 1 < len(kept)
                                          else len(words)))
            # A local original window stays in one patched block, every original row keeping its
            # spacing and setters, so no new path can borrow this evidence.
            if any(gap(b) < ((facts.his[b] >> 41) & 15) for b in sp) \
                    or any((words[kept[b]] ^ facts.his[b]) & (63 << 46) for b in st):
                refused.append(h)
                continue
            inherited.append({"producer": j, "consumer": i, "reg": h.reg,
                              "rule": "S4", "kind": "war-nosb"})
        waived = []
        if refused and against is not None:
            refused, waived = _waive_against(against, patched, words, origins,
                                             refused, stores_private=stores_private)
        elif refused and waive_pristine:
            refused, waived = _waive_pristine(facts, patched, words, origins,
                                              refused, hazards,
                                              stores_private=stores_private)
        passed = []
        if forced is not None:
            shipped = [_forced_key(h, origins, once) in forced for h in refused]
            passed = [h for h, s in zip(refused, shipped) if s]
            refused = [h for h, s in zip(refused, shipped) if not s]
        return inherited, refused, waived, passed

    # The kernel's rows keep their words, so a wait that ktime's rows or paths make necessary at
    # a kernel row goes on ktime's own row in front of it, and one that a row of ktime's exit
    # block needs goes in that row's own word (_wait_carrier); then everything is checked again.
    # Only a hazard that would otherwise refuse moves a wait, so a build that passed ships as
    # before.
    # moved_for: {row: {scoreboard: the hazard its wait was moved there for}}, which the
    # refusal names when the recheck finds the moved wait itself breaking a rule.
    moved, moved_for, rounds, idoms = {}, {}, 0, {}
    while True:
        inherited, refused, waived, passed = judge()
        step = {}
        for h in refused if rounds < _MOVE_ROUNDS else ():
            c = _wait_carrier(h, patched, origins, idoms)
            if c is not None and not (words[c] >> 52) & (1 << h.bar):
                step[c] = step.get(c, 0) | (1 << h.bar)
                moved_for.setdefault(c, {}).setdefault(h.bar, h)
        if not step:
            break
        rounds += 1
        for c, bits in step.items():
            words[c] |= bits << 52
            moved[c] = moved.get(c, 0) | bits
    if waived_out is not None:
        waived_out.extend(waived)
    if refused:
        raise _restore_refusal(refused, patched, origins, moved_for, idoms, base_of, removed)
    if moved_out is not None:
        moved_out.update(moved)
    if forced_out is not None:
        forced_out.extend(passed)
    return words, removed, inherited


# The hazards a wait on the hazard's own scoreboard index fixes (sass_sched.repair's "WAIT at i
# on index bar" rows). An S7 fast wait or a hazard with no scoreboard needs more than a wait.
_WAIT_FIXES = frozenset({("S1", "raw"), ("S1", "waw"), ("S1", "exit-uniform"), ("S4", "war")})
# Each round moves at least one new wait bit, so this only bounds a pathological recheck.
_MOVE_ROUNDS = 8
# An EXIT, guarded or not: the one kind of kernel row that may run after ktime's exit block.
_EXIT = re.compile(r"(@!?U?P[T0-7]\s+)?EXIT\b")


def _ours(origin) -> bool:
    """Is the row one ktime added (no kernel pc behind it)?"""
    return origin in (None, "new")


def _kernel_wait(h, origins) -> bool:
    """Is hazard ``h`` a wait a kernel row needs: one ``_WAIT_FIXES`` names, on a scoreboard
    index, from a known producer row, at a row of the kernel's own?"""
    n = len(origins)
    return ((h.rule, h.kind) in _WAIT_FIXES and 0 <= h.bar <= 5
            and 0 <= h.j < n and 0 <= h.i < n and not _ours(origins[h.i]))


def _own_wait(h, patched, origins) -> bool:
    """Is hazard ``h`` a wait one of ktime's exit-block rows needs: one ``_WAIT_FIXES``
    names, on a scoreboard index, from a known producer row, at a row ktime added that reads no
    clock, that runs after ktime's exit clock read (``_after_exit_stamp``) and that only ktime's
    rows and EXITs follow (``_after_kernel``)? The exit block may write a register the kernel's
    last stores still read under a read barrier (THE KERNEL'S LAST STORES), and the
    scheduler's cover for that write may sit on a kernel row, which the restore takes back. Any
    producer counts, a row of ktime's included, because the recheck is the proof. So the wait
    never delays the exit stamp or a kernel row: a row of ours in the body, a zero-ladder row
    or a row in front of the stamp never takes it, and no clock or timer read does. It can
    delay only what ktime stamps after the exit, the block-end stamp and a lifetime tail, which
    time ktime's own exit block."""
    n = len(origins)
    if not ((h.rule, h.kind) in _WAIT_FIXES and 0 <= h.bar <= 5
            and 0 <= h.j < n and 0 <= h.i < n and _ours(origins[h.i])):
        return False
    return (not _reads_clock(str(patched.texts[h.i]))
            and _after_exit_stamp(patched, origins, h.i)
            and _after_kernel(patched, origins, h.i))


def _reads_clock(text: str) -> bool:
    """Does the row read the SM clock or the global timer?"""
    return "SR_CLOCK" in text or "SR_GLOBALTIMER" in text


def _after_exit_stamp(patched, origins, i: int) -> bool:
    """Does row ``i`` run after ktime's exit clock read: is there an unpredicated clock read of
    ktime's earlier in ``i``'s own block, with only ktime's rows between? ktime pins that read
    as its store block's first issue, so the slot math after it passes, while a zero-ladder
    row (a block of its own, after the final EXIT) and a row in front of the stamp do not.
    Without a CFG no row is."""
    cfg = getattr(patched, "cfg", None)
    if cfg is None:
        return False
    for r in range(i - 1, cfg.blocks[cfg.block_of[i]][0] - 1, -1):
        if not _ours(origins[r]):
            return False
        text = str(patched.texts[r]).strip()
        if _reads_clock(text) and not text.startswith("@"):
            return True
    return False


def _after_kernel(patched, origins, i: int) -> bool:
    """Is every row that can run after row ``i`` one ktime added or an EXIT, so that ``i`` runs
    after the kernel's last row on every path? Without a CFG no row is."""
    cfg = getattr(patched, "cfg", None)
    if cfg is None:
        return False

    def kernel_rows(lo: int, hi: int) -> bool:
        return any(not _ours(origins[r]) and not _EXIT.match(str(patched.texts[r]).strip())
                   for r in range(lo, hi))
    b = cfg.block_of[i]
    if kernel_rows(i + 1, cfg.blocks[b][1]):
        return False
    stack, seen = [s for s, _kind in cfg.succ.get(b, ())], set()
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if kernel_rows(*cfg.blocks[x]):
            return False
        stack.extend(s for s, _kind in cfg.succ.get(x, ()))
    return True


def _wait_carrier(h, patched, origins, idoms: dict):
    """The row a wait for hazard ``h`` moves onto, or None: ktime's row in front of a kernel row
    (``_kernel_wait``, ``_carrier``), or ktime's exit-block row itself (``_own_wait``), whose own
    word runs before the row issues."""
    if _kernel_wait(h, origins):
        return _carrier(patched, origins, h.j, h.i, idoms)
    return h.i if _own_wait(h, patched, origins) else None


def _pc(origin) -> Optional[int]:
    """A kernel row's pc as compiled, from its origin; None for a row ktime added or an origin
    that does not read as a pc."""
    if _ours(origin):
        return None
    if isinstance(origin, int):
        return origin
    try:
        return int(str(origin), 16)
    except ValueError:
        return None


def _pcs_once(origins) -> frozenset:
    """The kernel pcs exactly one row of the program carries: a row is known by its pc only
    when no other row shares it."""
    seen = collections.Counter(_pc(o) for o in origins or ())
    return frozenset(pc for pc, n in seen.items() if pc is not None and n == 1)


def _tokens(note) -> tuple:
    """A barrier-walk note's tokens, as sched_constraints.scoreboard_record keeps them."""
    return tuple(sorted({t for t in str(note or "").split(",") if t}))


def forced_keys(records) -> frozenset:
    """The keys of the records one apply-project shipped unproven under force
    (``workflow.forced_records``): the producer's and the consumer's pc as compiled (the
    producer None for a record of one row), then the barrier walk's rule, kind and note tokens
    and the register. A record without the walk's fields, or with a field that does not read,
    gives no key, so nothing passes on it."""
    out = set()
    for r in records:
        try:
            if r.get("rule") != "scoreboard" or not r.get("walk_rule") or not r.get("walk_kind"):
                continue
            one_row = int(r["j"]) < 0
            consumer = _pc(r["origin_i"])
            producer = None if one_row else _pc(r["origin_j"])
            tokens = tuple(sorted(str(t) for t in r["walk_tokens"]))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if (consumer is None or (producer is None and not one_row)
                or not isinstance(r["walk_tokens"], list)
                or not isinstance(r.get("reg"), (str, type(None)))):
            continue
        out.add((producer, consumer, str(r["walk_rule"]), str(r["walk_kind"]), tokens,
                 r.get("reg")))
    return frozenset(out)


def _forced_key(h, origins, once) -> Optional[tuple]:
    """The ``forced_keys`` key of hazard ``h``, or None when one of its rows is a row ktime
    added or a pc that more than one row carries (``once``)."""
    def pc(r):
        return _pc(origins[r]) if isinstance(r, int) and 0 <= r < len(origins) else None
    consumer = pc(h.i)
    producer = pc(h.j) if h.j is not None and h.j >= 0 else None
    if consumer not in once or (h.j is not None and h.j >= 0 and producer not in once):
        return None
    return (producer, consumer, h.rule, h.kind, _tokens(h.note), h.reg)


def _carrier(patched, origins, j: int, i: int, idoms: dict):
    """The nearest row ktime added that every path from producer row ``j`` into consumer row
    ``i`` passes, or None (``_walk``)."""
    row, why = _walk(patched, origins, j, i, idoms)
    return row if why == "carrier" else None


def _walk(patched, origins, j: int, i: int, idoms: dict):
    """``(row, why)``: where a wait for producer row ``j`` at consumer row ``i`` can go. The walk
    goes up the patched CFG's dominators from ``i``: the rows before it in its block, then the
    rows of each block that dominates it, nearest first, so every row it meets runs on every
    path into ``i``. The first row ktime added is the carrier ("carrier") when every path from
    ``j`` into ``i`` passes it too (``_separates``), and otherwise it can run before the
    producer ("bypass"). Meeting ``j`` first means no row of ktime's dominates ``i`` after the
    producer ("before"), and ``row`` is then ktime's nearest dominating row in front of the
    producer, if any. Reaching the top with neither is "no_path". Without a CFG nothing carries.
    ``idoms`` memoizes the dominators. The recheck that follows a move is the proof; this only
    finds the row."""
    cfg = getattr(patched, "cfg", None)
    if cfg is None:
        return None, "no_path"
    if "idom" not in idoms:
        from .facts import cfg_module
        idoms["idom"] = cfg_module().dominators(cfg)
    idom = idoms["idom"]
    b, r, seen, past = cfg.block_of[i], i - 1, set(), False
    while b is not None and b not in seen:
        seen.add(b)
        while r >= cfg.blocks[b][0]:
            if r == j:
                past = True
            elif _ours(origins[r]):
                if past:
                    return r, "before"
                return r, ("carrier" if _separates(cfg, j, r, i) else "bypass")
            r -= 1
        b = idom.get(b)
        if b is not None:
            r = cfg.blocks[b][1] - 1
    return None, ("before" if past else "no_path")


def _separates(cfg, j: int, c: int, i: int) -> bool:
    """Does every path from producer row ``j`` into consumer row ``i`` pass row ``c``, which
    dominates ``i``? A path that comes back through ``j`` starts a new write, judged by itself."""
    bj, bc, bi = cfg.block_of[j], cfg.block_of[c], cfg.block_of[i]
    if bj == bc and j < c:
        return True
    if bj == bi and j < i:
        return False
    # Blocks entered at their first row: c's block passes c first (c is before i there, and
    # before j or after a new write); i's block reaches i unless j comes first; j's block writes anew.
    stack, seen = [s for s, _kind in cfg.succ.get(bj, ())], set()
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        if b == bc:
            continue
        if b == bi and not (bj == bi and j < i):
            return False
        if b == bj:
            continue
        stack.extend(s for s, _kind in cfg.succ.get(b, ()))
    return True


def _restore_refusal(refused, patched, origins, moved_for, idoms, base_of,
                     removed) -> KtimeError:
    """The refusal for the hazards left after the restore. A wait that a kernel row needs is said
    with the reason no ktime row took it (``refusal_text.kernel_wait_words``), and so is a wait
    ktime moved whose recheck found it breaking a rule (``moved_for``: {row: {scoreboard: the
    hazard it was moved for}}); any other hazard keeps the register-reuse words. The code,
    ``detail.reason`` and the detail keys are what the UI reads.

    ``detail.uncarried`` lists each wait between two kernel rows that no row ktime added can
    carry (the walk's "bypass", "before" or "no_path"), by the consumer's base row (``base_of``:
    {patched row: base row}), its scoreboard and the setter's base row, and ``taken_back``: the
    restore took a wait on that scoreboard back off the consumer (``removed``: {base row: wait
    bits}). A NOP of ktime's right in front of such a consumer may carry the wait, and the
    hazard at a consumer the restore took nothing back from may go with it."""
    from .refusal_text import (hazard_record, kernel_wait_words, kernel_waits_refusal,
                               named_refusal, row_record)
    recs, wait_lines, other, uncarried = [], [], [], []
    for h in refused:
        rec = hazard_record(h, patched.texts, origins)
        recs.append(rec)
        if _kernel_wait(h, origins):
            row, why = _walk(patched, origins, h.j, h.i, idoms)
            if why == "carrier":
                why = "stands"
            elif h.j in base_of:
                uncarried.append({"row": base_of[h.i], "bar": h.bar, "setter_row": base_of[h.j],
                                  "record": rec,
                                  "taken_back": bool(removed.get(base_of[h.i], 0) >> h.bar & 1)})
            wait_lines.append(kernel_wait_words(
                rec, h.bar, row_record(row, patched.texts, origins) if row is not None else None,
                why=why))
            continue
        cause = moved_for.get(h.i, {}).get(h.bar)
        if cause is not None:
            wait_lines.append(kernel_wait_words(
                hazard_record(cause, patched.texts, origins), h.bar,
                row_record(h.i, patched.texts, origins), why="breaks",
                rule=f"{h.rule} {h.kind}"))
            continue
        other.append(rec)
    parts = []
    if wait_lines:
        parts.append(kernel_waits_refusal(wait_lines))
    if other:
        parts.append(named_refusal(
            "restoring the kernel's wait masks leaves "
            f"{len(other)} dependenc{'y' if len(other) == 1 else 'ies'} that "
            "the original local register-reuse windows do not cover", other))
    return KtimeError("ktime_sched_verify", "\n".join(parts),
                      detail={"reason": "wait_restore_hazard", "n_blocking": len(recs),
                              "blocking": recs,
                              **({"uncarried": uncarried} if uncarried else {})})


def _waive_pristine(facts, patched, words, origins, refused, hazards,
                    stores_private=False):
    """``(still refused, waived)``: hazards left after the restore split by
    ``pristine_waiver.differential`` against the original's. Without origins, or when the
    original's verify raises, nothing is waived."""
    from . import pristine as pristine_mod
    from rsi_core import pristine_waiver as pw
    if origins is None or len(origins) != len(patched.texts):
        return refused, []
    try:
        ph = hazards(facts, facts.his)
        rw = pristine_mod.rw_for(facts.arch)
        pristine = pristine_mod._program(facts.texts, facts.his, list(facts.addrs),
                                         facts.addrs, rw,
                                         resolved=pristine_mod.resolved_for(facts),
                                         sched_live_in=pristine_mod.sched_live_for(facts))
        pcs = pristine_mod._pcs(origins)
        edited = pristine_mod._program(patched.texts, words, pcs, patched.addrs, rw,
                                       resolved=pristine_mod.edited_resolved(patched, pcs,
                                                                             pristine),
                                       stores_private=stores_private)
    except Exception as exc:  # noqa: BLE001 - judge nothing
        budget_clock.transient_if_box(exc)    # every pair stays refused for this build only
        return refused, []
    ref, waived = pw.differential(refused, edited, ph, pristine,
                                  pristine_mod.pipe_of_for(facts.arch))
    return [h for h, _v in ref], [(h, v) for h, v in waived]


def _waive_against(against, patched, words, origins, refused,
                   stores_private=False):
    """``(still refused, waived)`` for stage 2: each hazard, composed to original pcs, judged
    against the original's words and compiler-own pairs, ktime's stores private by row. Fails
    closed; a link the composed origins cannot make refuses by name (``dual_origin_*``). A
    hazard with a row on the copy is judged on the copy image (pristine_waiver.copy_image),
    its waiver tagged ``(hazard, Verdict, True)``."""
    from . import pristine as pristine_mod
    from rsi_core import pristine_waiver as pw
    orig, composed = against
    if origins is None or len(origins) != len(patched.texts):
        return refused, []
    pcs = pristine_mod._pcs(composed())
    copy_of = composed.copy_of() if hasattr(composed, "copy_of") else {}
    try:
        rw = pristine_mod.rw_for(orig.arch)
        # the same facts and liveness as _waive_pristine and the recheck, so stage 2 waives
        # what they waive
        pristine = pristine_mod._program(orig.texts, orig.his, list(orig.addrs),
                                         orig.addrs, rw,
                                         resolved=pristine_mod.resolved_for(orig),
                                         sched_live_in=pristine_mod.sched_live_for(orig))
        edited = pristine_mod._program(
            patched.texts, words, pcs, patched.addrs, rw,
            resolved=pristine_mod.edited_resolved(patched, pcs, pristine),
            private_rows=(pristine_mod.own_store_rows(patched.texts, origins)
                          if stores_private else frozenset()))
        keys = pristine_mod.compiler_own_keys(orig, rw)
        pipe_of = pristine_mod.pipe_of_for(orig.arch)
        image = pw.copy_image(edited, copy_of, pristine) if copy_of else None
    except Exception as exc:  # noqa: BLE001 - judge nothing
        budget_clock.transient_if_box(exc)    # every pair stays refused for this build only
        return refused, []
    still, waived = [], []
    for h in refused:
        on_copy = image is not None and (h.i in copy_of or h.j in copy_of)
        v = pw.judge(h, image if on_copy else edited, pristine, keys, pipe_of)
        if v.waivable:
            waived.append((h, v, True) if on_copy else (h, v))
        else:
            still.append(h)
    return still, waived
