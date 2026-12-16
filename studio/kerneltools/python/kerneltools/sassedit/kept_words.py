"""The kept-words record path of a text edit.

Today's record of a text edit can re-plan rows the edit never touched: its minimal-pin fill renumbers their
scoreboards, and when that fill fails, a full refill re-plans every row. On an RTX 5070 that made
chain_micro's prefetch edit 21.3% slower and transpose_conflicted's moved load 3.7% slower than the kernel
without the edit, with the same outputs. This path plans only the edit's own rows and keeps ptxas's word on
every other row, under these conditions:

1. The edit's rows are the rows it added, the rows it pinned, the rows whose instruction it changed among
   the pending rows, and the rows it moved: the fewest pending rows whose removal leaves every other
   original row in its original order. Every other row, a moved row's new neighbour included, is untouched.
2. An untouched row keeps ptxas's whole control word, except that its wait mask may gain a scoreboard an
   edit row sets, its stall may rise, never fall, where a floor asks for it, and it may lose reuse flags the
   edit cleared (a cleared flag only sends a read to the register file). A row the edit pinned ships the
   edit's own word.
3. An edit row may share scoreboard k with an untouched row (both have set it and no row has waited on it
   since) only if, on every path of the graph the verifier walks, each untouched row that then waits on k
   needs the edit row anyway, by the engine's own reads and writes: it reads or overwrites the edit row's
   result for a write scoreboard, or also overwrites a register the edit row reads for a read scoreboard
   (ptxas pairs loads on one scoreboard, and a moved load keeps its pair). The edit must leave the graph
   ptxas's, block for block, with each block a branch enters starting at an edit row or at ptxas's own first
   row, so every branch lands where it did. Both kernels are walked along the same paths: on every path, an
   untouched row that waits on a scoreboard meets only the untouched rows it waited for on that path in ptxas's
   kernel, so neither a wait it gained nor a wait the edit moved or removed before it has it wait for
   another untouched row. An untouched DEPBAR that counts k without draining it meets no edit row, no
   untouched row it did not count on that path in ptxas's kernel, and still counts every row it counted
   there, since a count is relative to what is outstanding and a removed or moved op would let an older one
   stay outstanding past it. So a wait for an edit row lands only where its own dependency puts one, and no
   untouched row waits for a row it did not wait for in ptxas's word. When this refuses an edit row's
   share, or a wait an untouched row gained for it, the fill runs again with that row pinned to another
   scoreboard: first its own in ptxas's word, the sharing its waiters met there, then one no untouched row
   sets, waits on or counts. No operand-reuse entry may be live, on any path of the graph,
   at an edit row or at the old place of a removed or moved row.
4. Both verifiers read the whole kernel, input and output, with no waiver. An output finding passes only
   if the input has the same finding on the same rows with a shortfall no smaller, and no edit row and no
   old place of a removed or moved row lies on its way: the rows of the graph's paths from its producer row
   to its consumer. The producer row is the one the verifier's own record of the finding names, the nearest
   producer of its kind (the same floor on the same register or resource); a finding whose record names
   none has no known way and never passes. An earlier producer that a removed row brought close enough for
   the verifier to report it too is a second finding of the same key, which no input finding covers. A
   fill that failed ships only when each of its own records is one the two verifiers decide again and
   ptxas's own: its rows untouched, with no edit row or old place between them.
5. Otherwise today's record runs (sched.reschedule_pending_rows), and the result says which path shipped
   and why. First, when a contract or a verifier demand that the edit's rows cannot meet names untouched
   rows, exactly those rows join the edit's rows (they lose their kept word and are planned like edit rows)
   and the path runs again, at most GROW_RETRIES times and GROW_ROWS rows (the growth step). The
   result says how many rows joined and why. A contract that ptxas's own words break on two untouched rows,
   with the edit off their way, names no rows: growing past it cost more than today's record (the cost
   rule; chain_micro's guarded CS2R -> STG.E.64 pairs).

It serves the presets whose promise is NVIDIA's words (KEPT_WORDS_PRESETS); a preset that promises stricter
floors on every row keeps today's record, since passing NVIDIA's own findings through would break its
promise.
"""
from __future__ import annotations

import bisect
import collections
import re

from rsi_core import ctrl as _ctrl
from rsi_core import sass_text as _sass_text
from rsi_core import sched_presets as _presets

from kerneltools.sassedit import attrs as _attrs
from kerneltools.sassedit import reschedule as _reschedule
from kerneltools.sassedit import sched as _sched
from kerneltools.sassedit import sched_check as _sched_check

#: nvidia_mimicry promises NVIDIA's own spacing, raised only where a floor needs it, and exact the closest bit
#: match with ptxas, the same promise. nvidia_mimicry_nocap, a research preset, does not set aside ptxas's own
#: spacing records (own_windows off); conservative, conservative_edits and ultraslow promise stricter floors on
#: every row, and hardware or any added lowering spaces below NVIDIA.
KEPT_WORDS_PRESETS = frozenset({"nvidia_mimicry", "exact"})
TIER = "kept-words"
#: the record_path "why" of a call that did not ask for the path. apply-project asks for every SASS edit a person
#: or agent writes, except when the instrumenters (ktime, SASS Trace, inline SASS, regflow) pass
#: --no-sched-kept-words, or when the apply arms the pristine waiver, its floors, the accept rule, force or the vouch
#: for inserted windows, whose notes and refusals (ktime's untimed points) the kept-words record does not run
#: (plan.kept_words_asked), or when a row asks for .reuse flags after the fill. A direct call of
#: reschedule_pending_rows asks only with kept_words=True
NOT_ASKED = ("the caller did not ask for the kept-words record: an instrumenter's build passes "
             "--no-sched-kept-words; an apply that arms a waiver, its floors, the accept rule, force or the vouch "
             "for inserted windows, or that has a row asking for .reuse flags after the fill, runs today's record; "
             "and a direct fill call asks only with kept_words=True")
_LOW = (1 << 64) - 1
_CTRL_HI = _ctrl.CTRL_MASK >> 64
_SCHED_HI = _ctrl.SCHED_MASK >> 64  # stall, yield, barriers and waits: the control word without its reuse bits
_REUSE_HI = _ctrl.REUSE_MASK >> 64
_NONE = _ctrl.BARRIER_NONE
#: the fill's failure records that one of the two verifiers decides again over the whole kernel: the floor
#: verifier's spacing kinds, the loop repair's loop_carried (whose residual the floor verifier reports as a
#: -loop kind; sass_sched.vouch.LOOP_RULES), and the scoreboard verifier's (sched_constraints.scoreboard_record,
#: its S-rule in walk_rule)
_JUDGED = re.compile(r"(raw|waw|war)(-loop|-law)?|loop_carried|alloc-drain|scoreboard")
_LOOP = re.compile(r".*-loop|loop_carried")
#: the growth step (point 5): at most this many runs again, with at most this many untouched rows grown. Three
#: rounds is the hard limit for every kernel
GROW_RETRIES = 3
GROW_ROWS = 32
#: Point 3: at most this many fills again with an edit row pinned to an unshared scoreboard
UNSHARE_TRIES = 4


class Refusal(str):
    """Why the path refuses a candidate schedule, with what it may try next: ``rows``, the untouched rows a
    contract or a verifier demand names (the growth step), and ``shares``, the (edit row, field) pairs whose
    scoreboard point 3 refused to share. ``final``: the cost rule's refusal, which ends the
    path whichever candidate holds it. A plain str for every other use."""

    def __new__(cls, why, rows=(), shares=(), final=False):
        self = super().__new__(cls, why)
        self.rows, self.shares, self.final = frozenset(rows), frozenset(shares), final
        return self


def serves(mode) -> bool:
    """Whether the preset spelled ``mode`` promises NVIDIA's words: one of KEPT_WORDS_PRESETS, no option added."""
    try:
        spelled = _presets.parse(mode)
    except ValueError:
        return False
    return spelled.preset.name in KEPT_WORDS_PRESETS and not spelled.options


def declines(mode, *, rows, original, origins, tiers, seed_rows, stall_floor, raise_reference,
             stall_exact=frozenset(), bar_exact=frozenset()):
    """Why today's record runs without trying this path for a call of reschedule_pending_rows, or None."""
    if not serves(mode):
        return "the %s preset promises more than NVIDIA's words, so the record plans every pending row" % mode
    if not rows:
        return "the call marks no row for the record to plan"
    if original is None or origins is None:
        return "the record has no pre-edit words to keep"
    if tiers is not None and "minimal-pin" not in tiers:
        return "the tiers asked for leave out minimal-pin, which keeps ptxas's words"
    if not raise_reference:
        return "the call reads the compiler's stalls unraised, as an audit does"
    if seed_rows:
        return "rows %s differ from ptxas's only in modifiers, and today's record tries them with ptxas's word" % (
            sorted(seed_rows)[:8])
    if stall_floor:
        return "rows %s were freed to be planned with their stalls as floors (--sched-freed-stall-floor)" % (
            sorted(stall_floor)[:8])
    if stall_exact:
        return "rows %s pin exact stall+yield with scheduler-filled barriers" % (
            sorted(stall_exact)[:8])
    if bar_exact:
        return "rows %s pin exact barriers and waits with a scheduler-filled stall+yield" % (
            sorted(bar_exact)[:8])
    return None


def edit_layout(words, pending, origins, original, explicit_rows=frozenset()):
    """``(edit rows, old places, origin rows)`` of an edit (point 1), or ``(None, why, None)``. ``original`` is
    the pre-edit kernel's words; an origin row is each edited row's pre-edit row, None for an added row. An old
    place ``g`` is the gap before edited row ``g`` where a removed or moved row stood."""
    orig = _sched._origin_rows(origins, len(original))
    if orig is None:
        return None, "an edited row's origin names no pre-edit row", None
    pending = set(pending)
    counts = collections.Counter(o for o in orig if o is not None)
    edit = {i for i, o in enumerate(orig) if o is None or counts[o] > 1} | set(explicit_rows)
    edit |= {i for i in pending if orig[i] is not None and (words[i] ^ original[orig[i]]) & ~_ctrl.CTRL_MASK}
    rows = [i for i, o in enumerate(orig) if o is not None and i not in edit]
    kept = _longest_rising(rows, orig, pending)
    if any(i not in pending for i in rows if i not in kept):
        return None, "the edit reorders rows it did not mark pending", None
    edit |= set(rows) - kept
    untouched = sorted(kept)
    at = [orig[i] for i in untouched]
    places = sorted({(untouched[k - 1] + 1 if k else 0)
                     for o in set(range(len(original))) - set(at) for k in [bisect.bisect_left(at, o)]})
    return frozenset(edit), places, orig


def _start_words(words, pending, edit, orig, his0) -> list:
    """The fill's starting control words (high 64 bits): the edit's own, except that an untouched row the edit
    marked pending (a moved row's new neighbour, a row a recipe frees) starts from ptxas's stall, yield,
    barriers and waits. Its reuse bits stay the edit's, so a recipe's clear_reuse holds;
    _reuse_reaches judges every reuse entry that could reach an edit row."""
    his = [w >> 64 for w in words]
    for i in set(pending) - edit:
        his[i] = (his[i] & ~_SCHED_HI) | (his0[orig[i]] & _SCHED_HI)
    return his


def _longest_rising(rows, orig, pending) -> set:
    """The rows of the heaviest chain in ``rows`` (in edited order) whose original rows rise, a row outside
    ``pending`` weighing more than all pending rows together: the rows the edit kept in order."""
    heavy = len(rows) + 1
    tree = [(0, -1)] * (max((orig[i] for i in rows), default=0) + 2)  # Fenwick tree of (best weight, row)
    best, back = {}, {}
    for i in rows:
        o, got, k = orig[i], (0, -1), orig[i]
        while k > 0:  # the best chain ending below original row o
            got, k = max(got, tree[k]), k & (k - 1)
        best[i], back[i] = got[0] + (1 if i in pending else heavy), got[1]
        k = o + 1
        while k < len(tree):
            tree[k], k = max(tree[k], (best[i], i)), k + (k & -k)
    end = max(rows, key=lambda i: best[i], default=None)
    chain = set()
    while end is not None and end >= 0:
        chain.add(end)
        end = back[end]
    return chain


def fill(engine, words, pending, *, texts, arch, mode, origins, original, explicit_rows, options,
         raise_reference, yield_prefs, label):
    """The kept-words record of an edit -> ``(words, path)`` to ship, or ``(None, path)`` when today's record
    must run (point 5). ``path`` is the outcome's record_path, {"path": TIER} to ship or {"why": ...} without
    its "path" when refused, with "grew" (how many untouched rows the growth step added) and "grown" (which,
    and why) when it added any. ``words`` are the edited kernel's, ``pending`` the rows the edit marks for the
    record, ``original`` the pre-edit kernel's words; the other arguments are reschedule_pending_rows'."""
    edit, places, orig = edit_layout(words, pending, origins, original, explicit_rows)
    if edit is None:
        return None, {"why": places}
    if not _sched._takes_kwarg(engine, "additive"):
        return None, {"why": "this scheduler cannot keep ptxas's scoreboards and waits (no additive fill)"}
    ptxas_kw = _sched._ptxas_kw(engine, _sched._ptxas_of(texts, origins, original))
    if not ptxas_kw:
        return None, {"why": "this scheduler does not read ptxas's program"}
    cfg, why = _sched_check._followed_cfg(texts)
    if cfg is None:
        return None, {"why": "the verifier's graph does not vouch for the edited kernel: %s" % why}
    texts0, his0 = _sched._text._sched_texts(original), [w >> 64 for w in original]
    cfg0, why = _sched_check._followed_cfg(texts0)
    if cfg0 is None:
        return None, {"why": "the verifier's graph does not vouch for the pre-edit kernel: %s" % why}
    why = _graph_changed(cfg, cfg0, edit, orig)
    if why:
        return None, {"why": why}
    try:
        rw = _sched.row_rw(arch, engine)
    except Exception as e:  # without the rows' reads and writes no shared scoreboard can be vouched for
        return None, {"why": "the rows' register reads and writes cannot be read: %s" % e}
    # both verifiers read the whole input once (point 4), whatever the candidates' own findings
    had = _findings(texts0, original, arch, mode, list(range(len(original))))
    if isinstance(had, str):
        return None, {"why": had}
    his = _start_words(words, pending, edit, orig, his0)
    addrs = [16 * i for i in range(len(words))]

    def schedule(rows):
        """The fill and the judge with ``rows`` as the edit's rows -> (his to ship, None) or (None, Refusal).
        When point 3 refuses an edit row's share of a scoreboard, the fill runs again with that row pinned to
        another scoreboard (_unshare), at most UNSHARE_TRIES times."""
        pins: dict = {}
        tried: dict = {}
        own = {i: his0[orig[i]] for i in rows if orig[i] is not None}  # a grown or changed row's word in ptxas's
        for _try in range(UNSHARE_TRIES + 1):
            start = [pins.get(i, h) for i, h in enumerate(his)]
            pinned = set(explicit_rows) | set(pins)
            free = set(rows) - pinned
            reference = _sched._fill_reference(texts, start, origins, free, pinned, original, cache={})
            # the additive fill keeps ptxas's scoreboards and waits on the untouched rows. A record of ptxas's
            # own words fails it, and its failed results go to the judge below instead of the waiver
            failed: list = []
            result, _tier, failures = _sched._or_failed(TIER, lambda: _sched._fill_ladder(
                engine, texts, start, addrs, free=free, explicit_pin=pinned, reference=reference,
                tiers=("minimal-pin",), raise_reference=raise_reference, **options, failed_results=failed,
                **ptxas_kw, additive=True, additive_fallback=False))
            candidates = [result] if result is not None else [r for _name, r in failed]
            if not candidates:
                return None, Refusal("the record found no schedule for the edit's rows with ptxas's words kept "
                                     "around them (%s)" % _first_failure(failures))
            prefs = {i: p for i, p in (yield_prefs or {}).items() if i in free}
            refused, first = [], None
            for candidate in candidates:
                filled = _packed(candidate, start)
                if isinstance(filled, Refusal):
                    refused.append(filled)
                    continue
                if prefs:
                    filled = _attrs._apply_yield_prefs(filled, prefs, texts, _attrs._yield_hard_rule())
                why = (_explicit_changed(filled, words, explicit_rows)
                       or _unjudged_failure(candidate, rows, places, cfg)
                       or _untouched_changed(filled, rows, orig, original, texts)
                       or _scoreboard_paths(texts, filled, rows, places, cfg, rw, orig, texts0, his0, cfg0)
                       or _new_findings(texts, words, filled, rows, places, orig, had, arch, mode, cfg))
                if why is None:
                    _sched.note_fill(candidate, label)
                    return filled, None
                refused.append(why if isinstance(why, Refusal) else Refusal(why))
                if first is None:
                    first, first_why = filled, refused[-1]
            # the cost rule's refusal ends the path even when another candidate's refusal came first.
            # Otherwise the first packed candidate's refusal names the shares and rows, not a pack refusal before
            # it
            why = next((r for r in refused if r.final), first_why if first is not None else refused[0])
            if why.final or first is None:
                break
            pin = _unshare(why.shares, first, texts, rows, tried, own, his, explicit_rows)
            if pin is None:
                break
            pins.update(pin)
        if len(refused) > 1:
            why = Refusal("%s (and %d more candidate schedules refused)" % (why, len(refused) - 1), why.rows,
                          why.shares, why.final)
        return None, why

    grown, grown_why = set(), []
    while True:
        filled, why = schedule(set(edit) | grown)
        if filled is not None:
            path = {"path": TIER}
            if grown:
                path.update(grew=len(grown), grown=grown_why)
            return [(w & _LOW) | (h << 64) for w, h in zip(words, filled)], path
        named = set(why.rows) - set(edit) - grown - set(explicit_rows)
        if not named or len(grown_why) == GROW_RETRIES or len(grown | named) > GROW_ROWS:
            break
        grown |= named
        grown_why.append("rows %s: %s" % (sorted(named)[:8], why))
    path = {"why": str(why)}
    if grown:
        path.update(grew=len(grown), grown=grown_why)
    return None, path


def _first_failure(failures) -> str:
    """The fill's first failure in words: its tier and the first of its messages."""
    for tier, messages in failures or ():
        for message in ([messages] if isinstance(messages, str) else messages or ()):
            return "%s: %s" % (tier, str(message)[:160])
    return "no failure reported"


def _bars(hi) -> set:
    return {_ctrl.get(hi, "wbar", hi=True), _ctrl.get(hi, "rbar", hi=True)} - {_NONE}


def _explicit_changed(filled, words, explicit_rows):
    """Why a row the edit pinned to its own control word would ship another one, or None."""
    for i in sorted(explicit_rows):
        if (filled[i] ^ (words[i] >> 64)) & _CTRL_HI:
            return "row %d, which the edit pinned, would ship another control word" % i
    return None


def _unjudged_failure(candidate, edit, places, cfg):
    """Why a failed fill's own records rule it out, or None. A record ships only when one of the two verifiers
    decides it again over the whole kernel (_JUDGED) and it is ptxas's own: its rows are untouched and no edit
    row or old place lies on a way between them. Any other record (an illegal control word, a wait on another
    warp's event, a pinned plan, a kept barrier, a guard window) refuses the candidate. A refusal by a contract
    or by a record the verifiers decide again names the record's untouched rows for the growth step, except a
    contract whose rows (two, or one against itself around a loop) are all known and untouched, with no edit
    row or old place on a way between them: that is ptxas's own spacing below the contract, which growth meets
    only kernel-wide at a cost above today's record, so it names no rows and the path falls back at once
    (the cost rule). Every record is read for such a contract before any other refuses, so
    no other record's growth runs ahead of it."""
    records = list(getattr(candidate, "infeasibilities", None) or ())
    for rec in records:
        rows = _record_rows(rec, cfg)
        if (str(rec.rule) == "contract" and rows and len(rows) == len({rec.i, rec.j})
                and not set(rows) & set(edit) and not _edit_on_way(cfg, rows, edit, places)):
            return Refusal("the fill records contract between rows %d and %d, which ptxas spaces below it away "
                           "from the edit, so the path does not grow: %s"
                           % (rows[0], rows[-1], str(getattr(rec, "note", ""))[:120]), final=True)
    for rec in records:
        rule = str(rec.rule)
        rows = _record_rows(rec, cfg)
        named = set(rows) - set(edit)
        if not _JUDGED.fullmatch(rule):
            return Refusal("the fill records %s: %s" % (rule, str(getattr(rec, "note", ""))[:120]),
                           rows=named if rule == "contract" else ())
        loop = len(rows) == 1 and rec.i == rec.j and _LOOP.fullmatch(rule)  # a loop's row against itself
        rule += " %s" % rec.walk_rule if getattr(rec, "walk_rule", None) else ""
        if len(rows) != 2 and not loop:  # a record without two rows (its producer or waiter unknown) has no way
            return Refusal("the fill records %s with no known way (rows %s, %s)" % (rule, rec.i, rec.j))
        if set(rows) & set(edit):
            return Refusal("the fill records %s at edit row %d" % (rule, min(set(rows) & set(edit))), rows=named)
        if _edit_on_way(cfg, rows, edit, places):
            return Refusal("the fill records %s between rows %d and %d, on a way the edit changed"
                           % (rule, rows[0], rows[-1]), rows=named)
    return None


def _record_rows(rec, cfg):
    """A fill record's rows (its i and j) that are rows of the kernel, sorted."""
    return sorted({x for x in (rec.i, rec.j) if isinstance(x, int) and 0 <= x < len(cfg.block_of)})


def _edit_on_way(cfg, rows, edit, places):
    """Whether an edit row, or the old place of a removed or moved row, lies on a way of the graph between
    ``rows`` in either direction (_touched)."""
    return _touched(_way(cfg, rows[:1], rows[-1]) | _way(cfg, rows[-1:], rows[0]), edit, places)


def _touched(way, edit, places):
    """Whether ``way`` holds an edit row or an old place. The old place g sits just before row g, and a way
    crosses it only by running from row g - 1 into row g, because no branch lands on the removed or moved row
    in the edited kernel: _graph_changed asks each block a branch enters to start at an edit row or at ptxas's
    own row."""
    return any(e in way for e in edit) or any(g - 1 in way and g in way for g in places)


def _graph_changed(cfg, cfg0, edit, orig):
    """Why the edited kernel's graph ``cfg`` is not ptxas's ``cfg0`` block for block, or None: the same
    blocks, entries and edges, each untouched row in the block its original row was in, and each block that a
    branch enters (a predecessor that does not end where it starts) starting either at an edit row or at the
    untouched row ptxas's block started at. Point 3 walks both kernels along the same paths (_meets). The last
    test keeps a branch on its target: a strict retarget does that for a text edit, but an apply-project recipe
    may skip the retarget, and a branch whose target it deleted then lands on another row in a graph the same
    block for block."""
    if len(cfg.blocks) != len(cfg0.blocks):
        return "the edit changes the kernel's control flow: %d blocks, where ptxas's kernel has %d" % (
            len(cfg.blocks), len(cfg0.blocks))
    if sorted(getattr(cfg, "entries", ())) != sorted(getattr(cfg0, "entries", ())):
        return "the edit changes the kernel's entry blocks"
    for b in range(len(cfg.blocks)):
        if sorted(cfg.succ[b]) != sorted(cfg0.succ[b]):
            return "the edit changes the kernel's control flow out of block %d" % b
    for i, o in enumerate(orig):
        if i not in edit and cfg.block_of[i] != cfg0.block_of[o]:
            return "untouched row %d leaves the block of the kernel's graph it was in" % i
    for b, (start, _end) in enumerate(cfg.blocks):
        jumped = any(cfg.blocks[p][1] != start for p, _kind in cfg.pred[b])
        # an edit row there is on every way into the block, which the judge already treats as changed (_touched)
        if jumped and start not in edit and orig[start] != cfg0.blocks[b][0]:
            return "block %d, which a branch enters, starts at original row %d, not at ptxas's row %d" % (
                b, orig[start], cfg0.blocks[b][0])
    return None


def _untouched_changed(filled, edit, orig, original, texts):
    """Point 2: why an untouched row's word is not ptxas's, at most with a raised stall, a wait for an edit
    row's scoreboard and reuse flags cleared, or None. A cleared flag only sends a read to the register file,
    so a recipe's clear_reuse ships, but a flag ptxas's word lacks refuses. A DEPBAR's
    bits there are not reuse flags (reschedule._is_depbar), so its word stays ptxas's whole."""
    mine = set().union(*(_bars(filled[e]) for e in edit)) if edit else set()
    for i, o in enumerate(orig):
        if i in edit:
            continue
        old = original[o] >> 64
        if filled[i] & _REUSE_HI & ~old:
            return "row %d would gain a reuse flag ptxas's word does not have" % i
        cleared = 0 if _reschedule._is_depbar(texts[i]) else _REUSE_HI
        if not _ctrl.only_waits_longer((filled[i] & ~cleared) | (old & cleared), old):
            return "row %d's word would change beyond a longer stall and more waits" % i
        added = _ctrl.get(filled[i], "wait", hi=True) & ~_ctrl.get(old, "wait", hi=True)
        if any(added >> k & 1 and k not in mine for k in range(6)):
            return "row %d would wait on a scoreboard no edit row sets" % i
    return None


def _drains(text) -> set:
    """The scoreboard an unguarded ``DEPBAR.LE SBk, 0`` waits empty; any other DEPBAR drains nothing here."""
    form = _sass_text.depbar_form(_reschedule._body(text))
    if form is None or not form.known or form.guarded or form.listed or form.count != 0 or form.sb is None:
        return set()
    return {form.sb}


def _counts(text) -> set:
    """The scoreboards a DEPBAR row waits on in any form, every one when its form is not read; none for another row."""
    if not _reschedule._is_depbar(text):
        return set()
    form = _sass_text.depbar_form(_reschedule._body(text))
    if form is None or not form.known or form.listed or form.sb is None:
        return set(range(6))
    return {form.sb}


def _needs(rw, texts, waiter, row, field) -> bool:
    """Whether row ``waiter`` needs edit row ``row`` anyway, by the engine's own reads and writes (``rw``,
    sched.row_rw): it reads or overwrites the row's result, for the write scoreboard (``wbar``), or for the read
    scoreboard also overwrites what the row reads. Not when either row cannot be read."""
    got, made = rw(texts[waiter]), rw(texts[row])
    if got is None or made is None:
        return False
    (reads, writes), (used, defs) = got, made
    return bool(reads & defs or writes & defs or (field == "rbar" and writes & used))


def _waits(text, hi) -> set:
    """The scoreboards a row waits empty: its wait mask's, and an unguarded DEPBAR.LE SBk, 0's (_drains)."""
    return {k for k in range(6) if _ctrl.get(hi, "wait", hi=True) >> k & 1} | _drains(text)


def _meets(texts, his, texts0, his0, orig, edit, cfg, cfg0) -> dict:
    """{untouched row: what it meets as it issues, on the scoreboards it waits empty or counts}. Each fact is
    ``(index, setter, now, then)``, held when some path of the graph runs to the row with that setter's event
    on that index outstanding in the edited kernel (``now``) or in ptxas's (``then``). A setter is ("u",
    original row, field) for an untouched row, ("e", row, field) for an edit row, and ("p", original row) for a
    row of ptxas's kernel that is not untouched (one the edit removed, moved, changed or grew). Both kernels walk the
    same graph (_graph_changed), each block's rows merged on its untouched rows, so a fact holds the two
    kernels' answers on one path."""
    waits = [_waits(t, h) for t, h in zip(texts, his)]
    waits0 = [_waits(t, h) for t, h in zip(texts0, his0)]
    seen = [w | _counts(t) for w, t in zip(waits, texts)]
    steps = []  # per block, as ("u" | "e", edited row) or ("p", ptxas's row)
    for (start, end), (at, stop) in zip(cfg.blocks, cfg0.blocks):
        block = []
        for i in range(start, end):
            if i not in edit:
                block += [("p", r) for r in range(at, orig[i])]
                at = orig[i] + 1
            block.append(("e" if i in edit else "u", i))
        steps.append(block + [("p", r) for r in range(at, stop)])
    met = collections.defaultdict(set)

    def walk(b, state):
        for kind, r in steps[b]:
            if kind == "u":
                met[r].update(x for x in state if x[0] in seen[r])
                drained, drained0 = waits[r], waits0[orig[r]]
                made = set()
                for f in ("wbar", "rbar"):
                    k, k0 = _ctrl.get(his[r], f, hi=True), _ctrl.get(his0[orig[r]], f, hi=True)
                    made |= {(k, ("u", orig[r], f), True, k == k0)} if k != _NONE else set()
                    made |= {(k0, ("u", orig[r], f), False, True)} if k0 not in (_NONE, k) else set()
            elif kind == "e":
                drained, drained0 = waits[r], set()
                made = {(k, ("e", r, f), True, False) for f in ("wbar", "rbar")
                        for k in [_ctrl.get(his[r], f, hi=True)] if k != _NONE}
            else:
                drained, drained0 = set(), waits0[r]
                made = {(k, ("p", r), False, True) for k in _bars(his0[r])}
            state = {(k, who, now and k not in drained, then and k not in drained0) for k, who, now, then in state}
            state = {x for x in state if x[2] or x[3]} | made
        return frozenset(state)

    out: dict = {}
    todo = collections.deque(range(len(cfg.blocks)))
    queued = set(todo)
    while todo:  # a union of facts only grows, so the walk ends
        b = todo.popleft()
        queued.discard(b)
        new = walk(b, set().union(*(out.get(p, ()) for p, _kind in cfg.pred[b])))
        if out.get(b) != new:
            out[b] = new
            for s, _kind in cfg.succ[b]:
                if s not in queued:
                    todo.append(s)
                    queued.add(s)
    return met


def _untouched_waits(rw, texts, i, facts, waits, waits0, row_of):
    """Point 3 at untouched row ``i``: a Refusal saying why, on some path, it would wait for a row it neither
    needs nor waited for on that path in ptxas's word, or a DEPBAR of it would count other rows than ptxas's
    word counted there; or None. ``facts``: what it meets (_meets); ``waits``, ``waits0``: the scoreboards it
    waits empty in the edited kernel and in ptxas's; ``row_of``: each untouched original row's edited row."""
    for k, who, now, then in sorted(facts, key=repr):
        counted = k not in waits  # a DEPBAR that counts k without waiting it empty
        if who[0] == "e" and now:
            share = {(who[1], who[2])}
            if counted:
                return Refusal("row %d's DEPBAR counts scoreboard %d, which edit row %d now holds" % (i, k, who[1]),
                               shares=share)
            if not _needs(rw, texts, i, who[1], who[2]):
                return Refusal("row %d waits on scoreboard %d for edit row %d without needing it" % (i, k, who[1]),
                               shares=share)
        elif who[0] == "u" and now and not (then and (counted or k in waits0)):
            # a row that needs the other's result (an edit moved or removed the wait it relied on) is a demand the
            # edit's rows cannot meet: the growth step plans it as an edit row. A wait it gained on k is for the
            # edit rows on k, which the fill may move off k (_unshare)
            s = row_of[who[1]]
            gained = not counted and k not in waits0
            return Refusal("row %d would wait on scoreboard %d for row %d, which it did not wait for in ptxas's word"
                           % (i, k, s), rows={i} if not counted and _needs(rw, texts, i, s, who[2]) else (),
                           shares={(w[1], w[2]) for kk, w, n, _t in facts if gained and kk == k and w[0] == "e" and n})
        elif who[0] == "p" and then and counted:
            return Refusal("row %d's DEPBAR counts scoreboard %d without ptxas's row %d, which it counted in "
                           "ptxas's word" % (i, k, who[1]))
    return None


def _scoreboard_paths(texts, filled, edit, places, cfg, rw, orig, texts0, his0, cfg0):
    """Point 3 on the verifier's graph ``cfg``, which is ptxas's ``cfg0`` block for block: a Refusal saying why
    a reuse entry could be live at an edit row or an old place, or why an untouched row would wait for a row it
    neither needs nor waited for in ptxas's word on that path (_untouched_waits); or None."""
    n = len(filled)
    for at in sorted(set(edit) | {g for g in places if g < n}):  # an old place past the last row issues nothing
        if _reuse_reaches(at, filled, texts, cfg):
            return Refusal("an operand-reuse entry could be live at row %d" % at)
    row_of = {orig[i]: i for i in range(n) if i not in edit}
    met = _meets(texts, filled, texts0, his0, orig, edit, cfg, cfg0)
    for i in sorted(met):
        why = _untouched_waits(rw, texts, i, met[i], _waits(texts[i], filled[i]), _waits(texts0[orig[i]],
                               his0[orig[i]]), row_of)
        if why:
            return why
    return None


def _packed(candidate, start):
    """A candidate fill's control words over ``start``, or a Refusal when they do not pack, so the edit takes
    today's record instead of failing (the waiver guards the same call)."""
    try:
        return candidate.packed_his(start)
    except Exception as e:  # noqa: BLE001 - words that do not pack ship nothing
        return Refusal("the record's schedule for the edit's rows does not pack: %s" % e)


def _unshare(shares, filled, texts, edit, tried, own, start, pinned=frozenset()) -> dict | None:
    """Point 3's retry: {edit row: its word ``filled`` with the scoreboard point 3 refused to share moved to another
    index}, for the first of ``shares`` (edit row, field) with an index left to try, skipping a row the edit
    ``pinned`` to its own word, whose share stays as written; None when none has one. The
    indices tried are first the row's own in ptxas's word (``own``: {edit row: ptxas's control word of its
    original row}), the sharing its waiters met there, then those no untouched row sets, waits on or counts, one
    no other edit row sets first. ``tried`` ({(edit row, field): indices}) keeps what earlier fills took. The
    pinned word waits as the row did in the fill's input (``start``), and the next fill adds only the waits it
    then needs, so no wait for a scoreboard another pin moved stays frozen in it."""
    held = set()
    for i, h in enumerate(filled):
        if i not in edit:
            held |= _bars(h) | _waits(texts[i], h) | _counts(texts[i])
    for e, f in sorted(s for s in shares if s[0] not in pinned):
        other = set().union(*(_bars(filled[i]) for i in edit if i != e))
        free = sorted((k for k in range(6) if k not in held), key=lambda k: (k in other, k))
        mine = _ctrl.get(own[e], f, hi=True) if e in own else _NONE
        paired = _ctrl.get(filled[e], "rbar" if f == "wbar" else "wbar", hi=True)
        done = tried.setdefault((e, f), {_ctrl.get(filled[e], f, hi=True)})
        for k in ([mine] if mine != _NONE else []) + free:
            if k not in done and k != paired:
                done.add(k)
                word = _ctrl.put(filled[e], "wait", _ctrl.get(start[e], "wait", hi=True), hi=True)
                return {e: _ctrl.put(word, f, k, hi=True)}
    return None


def _reuse_reaches(at, filled, texts, cfg) -> bool:
    """Whether an operand-reuse entry could be live when row ``at`` issues, on any path of ``cfg`` into it:
    reschedule._reuse_entry_live's walk back (YIELD.md: a flagged read sets an entry, and only a raw-yield-0 row,
    after its own reads, or any BRA drops the warp's entries), taken over the graph's edges, not the listing."""
    seen, todo = set(), [at]
    while todo:
        row = todo.pop()
        b = cfg.block_of[row]
        before = [row - 1] if row > cfg.blocks[b][0] else [cfg.blocks[p][1] - 1 for p, _k in cfg.pred[b]]
        for q in before:
            if q in seen:
                continue
            seen.add(q)
            if filled[q] & _reschedule._REUSE_BITS and not _reschedule._is_depbar(texts[q]):
                return True
            if (_reschedule._ldg_root(_reschedule._body(texts[q])) != "BRA"
                    and _ctrl.get(filled[q], "yield", hi=True) != 0):
                todo.append(q)
    return False


def _reach(edges, blocks) -> set:
    """The blocks one edge or more of ``edges`` ({block: [(block, kind)]}) leads to from ``blocks``."""
    seen, todo = set(), list(blocks)
    while todo:
        for nxt, _kind in edges[todo.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return seen


def _way(cfg, sources, sink):
    """The rows of some path of ``cfg`` from a row of ``sources`` to row ``sink``, both ends included; None when
    there is no source."""
    if not sources:
        return None
    rows_of = lambda blocks: {i for b in blocks for i in range(*cfg.blocks[b])}  # noqa: E731
    end = cfg.block_of[sink]
    before = rows_of(_reach(cfg.pred, {end})) | set(range(cfg.blocks[end][0], sink))
    way = set(sources) | {sink}
    for s in sources:
        start = cfg.block_of[s]
        way |= before & (rows_of(_reach(cfg.succ, {start})) | set(range(s + 1, cfg.blocks[start][1])))
    return frozenset(way)


def _findings(texts, words, arch, mode, order, cfg=None):
    """Both verifiers' findings on ``words`` (whole words) as ``(key, spacing, way, rows)``, keyed by original
    rows through ``order`` (None for an added row), or a str saying why a verifier could not run. A finding's
    way is the rows of ``cfg``'s paths from its producer row, as the verifier's own record names it, to its
    consumer (_way), None when the record names no producer row or without ``cfg``; ``rows`` are its producer
    and consumer rows in ``words``, those known."""
    addrs = [16 * i for i in range(len(words))]
    encs = [(w & _LOW).to_bytes(8, "little") + (w >> 64).to_bytes(8, "little") for w in words]
    producers: list = []
    floors = _sched.verify_emitted(texts, encs, addrs, arch, mode, producers=producers if cfg is not None else None)
    if floors["status"] == "unavailable":
        return "the floor verifier could not run: %s" % floors.get("notice", "?")
    bars = _sched.verify_written(texts, words, addrs, arch, mode)
    if isinstance(bars, str):
        return "the scoreboard verifier could not run: %s" % bars
    out = []
    found = floors.get("findings") or ()
    for (kind, addr, producer, consumer, reg, spacing, floor), made in zip(
            found, producers if len(producers) == len(found) else [None] * len(found)):
        q = addr // 16
        way = _way(cfg, [made], q) if made is not None and cfg is not None else None
        out.append((("floor", kind, order[q], producer, consumer, reg, floor), spacing, way,
                    tuple(r for r in (made, q) if r is not None)))
    for h in bars:  # S6 names the token's row i and its waiter j (reschedule._scoreboard_findings)
        made, used = (h.i, h.j) if h.rule == "S6" else (h.j, h.i)
        known = all(isinstance(x, int) and 0 <= x < len(order) for x in (made, used))
        way = _way(cfg, [made], used) if known and cfg is not None else None
        out.append((("scoreboard", h.rule, h.kind, order[made] if known else None, order[used] if known else None,
                     h.reg, h.bar), h.spacing, way, (made, used) if known else ()))
    return out


def _new_findings(texts, words, filled, edit, places, orig, had, arch, mode, cfg):
    """Point 4: a Refusal saying why the output has a finding the input's (``had``, _findings of the input) do
    not cover (_first_new), naming the finding's untouched rows for the growth step; or None."""
    shipped = [(w & _LOW) | (h << 64) for w, h in zip(words, filled)]
    got = _findings(texts, shipped, arch, mode, orig, cfg)
    if isinstance(got, str):
        return Refusal(got)
    new = _first_new(got, had, edit, places)
    if new is None:
        return None
    key, _spacing, way, rows = new
    changed = way is not None and _touched(way, edit, places)
    return Refusal("the %s verifier finds %s at original row %s, %s" % (
        key[0], key[1], key[2] if key[0] == "floor" else key[4],
        "on a way the edit changed" if changed else "which the input does not have"), rows=set(rows) - set(edit))


def _first_new(got, had, edit, places):
    """The first output finding of ``got`` that no input finding of ``had`` covers, or None. Both hold
    ``(key, spacing, way, ...)``. An output finding is covered by an input finding with its key (the same rule,
    rows and registers) and a spacing no larger, a shortfall no smaller; each input finding covers one. One
    whose way holds an edit row or an old place (_touched), or is not known, is never covered."""
    left = collections.defaultdict(list)
    for key, spacing, *_rest in had:
        left[key].append(spacing)
    for found in sorted(got, key=lambda f: (f[1] is None, f[1] or 0)):
        key, spacing, way = found[:3]
        on_way = way is None or _touched(way, edit, places)
        fits = [] if on_way else [s for s in left[key] if s == spacing or (
            isinstance(s, int) and isinstance(spacing, int) and s <= spacing)]
        if not fits:
            return found
        # the outputs come smallest spacing first, so any input that fits leaves the later ones as much
        left[key].remove(fits[0])
    return None
