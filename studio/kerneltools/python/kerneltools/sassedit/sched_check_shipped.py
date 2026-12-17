"""Shipped-hazards and original-landings checks extracted from sassedit.sched_check."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
import re
import sys

from rsi_core import ctrl as _ctrl

def _shipped_record_counts(h) -> bool:
    """A record the shipped-words gate counts: the written rules plus S7, less X3 transfer-unresolved and
    the visit-cap cut. A floor-met S4 counts (an all-pinned edit once dropped a DMMA's read
    scoreboard at the floor's 6 cycles and shipped); the input's own excuses it (``_InputRecords``)."""
    if h.rule == "X3":
        return h.kind in _WRITTEN_X3
    return h.rule in _WRITTEN_RULES + ("S7",)


def _floor_met_s4(h) -> bool:
    # a held reader's record is never floor-met: verify_barriers notes it ``held``
    return h.rule == "S4" and "floor-met" in (h.note or "")


def _s4_window(h) -> bool:
    # its spacing is one path's, so every path decides
    return h.rule == "S4" and bool({"floor-met", "held"} & set((h.note or "").split(",")))


def _windowless_finding(f: dict) -> bool:
    # ``_windowless_summary`` for a ``check_findings`` finding
    toks = (f.get("note") or "").split(",")
    return "unsb-overflow" in toks and (f.get("kind") == "scoreboard S1" or "held" in toks)


def _windowless_summary(h) -> bool:
    # an overflow summary names only its newest folded row as the producer: one that folded a held
    # read, or unscoreboarded writes (S1: no distance is safe), may hide that read or write on any
    # path into the consumer, so it is the input's only while the edit only lengthens stalls.
    # A summary of reads that were past their floor when folded keeps its pair's window.
    toks = (h.note or "").split(",")
    return "unsb-overflow" in toks and (h.rule == "S1" or "held" in toks)


def _walk_rows(h) -> tuple[int, int]:
    i = h.i if h.i is not None else -1
    j = h.j if h.j is not None else -1
    return i, j


def covering_edit(words: list[int], input_words: list[int], origin_rows) -> bool:
    """Every row is its input row, at most with a longer stall, so fewer events can be pending anywhere.
    An added wait does not qualify: inside its setter's S7 window it is a new hazard."""
    if origin_rows is None or len(words) != len(input_words):
        return False
    stall = _ctrl.field_mask("stall")
    for k, now in enumerate(words):
        if (origin_rows[k] if k < len(origin_rows) else None) != k:
            return False
        was = input_words[k]
        if now == was:
            continue
        if (was ^ now) & ~stall or _ctrl.get(now, "stall") < _ctrl.get(was, "stall"):
            return False
    return True


def _spacing_cap() -> int:
    vb = sys.modules.get("verify_barriers")
    return int(getattr(vb, "CFG_AGE_CAP", 16))


def _no_worse(ship, base) -> bool:
    """No worse than the input's record of the same rule, kind, register and rows; a floor-met input S4
    excuses no sub-floor one, and no spacing vouches for an X3 at a call."""
    if ship.rule == "X3":
        return False
    if ("floor-met" in (base.note or "")) and "floor-met" not in (ship.note or ""):
        return False
    if base.spacing is not None:
        return ship.spacing is not None and ship.spacing >= base.spacing
    return True


# every apply of a workspace walks the same input
_INPUT_WALKS_MAX = 8


def _input_walk_impl(words: list[int], *, sm, mode, landings_key):
    """``_words_walk`` of the input, cached per session by its words, ``landings_key`` and
    ``_scoped_cfg_key`` of its texts (the landings and traps in scope, which the walk reads when
    ``landings_key`` is None, and the rest of what it reads)."""
    arch = _sched._sched_arch_for_sm(sm)
    try:
        engine = (None if arch is None else
                  _sched.load_sched_engine(arch, mode) if mode else _sched.load_sched_engine(arch))
    except ValueError:
        engine = None
    scoped = texts = None
    if engine is not None and _sched.stall_on_path():
        # the texts the walk reads: the same words decode otherwise under another schema table
        texts = _sched.decode_texts(words, sm)
        scoped, held = _scoped_cfg_key(texts, engine)
    if scoped is None:
        return _sc._words_walk(words, sm=sm, mode=mode)
    sess = _session.current()
    cache = sess.input_walks
    key = (sm, mode, id(engine), hashlib.sha256(b"".join(
        int(w).to_bytes(16, "little") for w in words)).hexdigest(),
        hashlib.sha256("\0".join(map(str, texts)).encode()).hexdigest(), landings_key, scoped)
    with sess.input_walks_lock:  # threads share a session
        hit = cache.get(key)
        if hit is not None and hit[0] is engine:
            cache[key] = cache.pop(key)  # most recent last
        else:
            hit = None
    if hit is not None:
        if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
            fresh = _sc._words_walk(words, sm=sm, mode=mode)
            if repr(fresh) != repr(hit[1]):  # the walk's records compare by their fields' text
                _share_check(hit[1], fresh)
        return hit[1]
    got = _sc._words_walk(words, sm=sm, mode=mode)
    # kept only under the state it was walked in (as above)
    if got[0] is not None and _scoped_cfg_key(texts, engine)[0] == scoped:
        # the engine and the held objects ride in the value, so a reused id never matches
        with sess.input_walks_lock:
            cache[key] = (engine, got, held)
            while len(cache) > _INPUT_WALKS_MAX:
                cache.pop(next(iter(cache)))
    return got


def _original_landings_impl(data, name, words, sm):
    """Use the edit gate's checked targets for this exact compiler cubin and named section."""
    from kerneltools.sassedit import jumptables, tools

    if sm not in (100, 103, 120) or not name or jumptables.cubin_sm(data) != sm:
        return contextlib.nullcontext()
    branches = {i * 16 for i, w in enumerate(words) if jumptables.brx_kind(w.to_bytes(16, "little"))}
    if not branches:
        return contextlib.nullcontext()
    if not jumptables.fixed_original_sections(data, name):
        return contextlib.nullcontext()
    row = jumptables.kernel_jump_tables(data).get(name)
    if not row or row["text"] != b"".join(w.to_bytes(16, "little") for w in words):
        return contextlib.nullcontext()
    records = jumptables.jump_records(row, name, sm)
    if len(records) != len(row["records"]) or not (records.keys() == records.runs.keys() == branches):
        return contextlib.nullcontext()
    origins = [hex(i * 16) for i in range(len(words))]
    with _session.material(sm):
        root = tools.locate_nv_root()
        active = tools._active_schema(root)
        if not active.samefile(root / "schemas" / f"sm_{sm}a" / "schema.json"):
            return contextlib.nullcontext()
        schema = tools._load_nv(schema_path=active)[1]
        if tools._schema_arch_dir("", schema, fallback=None) != f"SM{sm}a":
            return contextlib.nullcontext()
        proven = _sched.landings_by_addr(records, origins, words, words, sm=sm, require_bounded=True)
        if not proven or proven != records:
            return contextlib.nullcontext()
        return _sched.jump_table_landings_for_texts(proven, _sched.decode_texts(words, sm))


@contextlib.contextmanager
def original_landings_scope(data, name, words, sm):
    """An unavailable optional proof leaves the ordinary verification in force."""
    with contextlib.ExitStack() as stack:
        try:
            targets = stack.enter_context(_sc._original_landings(data, name, words, sm))
        except (Exception, SystemExit):
            targets = None
        yield targets


def landings_pair(src_data: bytes, kernel: str | None, words: list[int],
                  input_words: list[int], origin_rows: list, *, sm) -> tuple:
    """(shipped, input) jump-table landings as apply-project lays them; an unreadable cubin lays none."""
    from kerneltools.sassedit import jumptables as _jt
    try:
        tables = _jt.kernel_jump_tables(src_data)
        got = (tables.get(kernel) if kernel else
               (next(iter(tables.values())) if len(tables) == 1 else None)) or {}
    except (OSError, ValueError):
        return {}, {}
    records = _jt.jump_records(got, kernel or (next(iter(tables)) if len(tables) == 1 else ""), sm)
    if not records:
        return {}, {}
    origins = ["new" if o is None else "0x%x" % (16 * o) for o in origin_rows]
    # the walk's arch schema, or the landings key apart
    off = _sched.jtcopy_offset(src_data, kernel or (next(iter(tables)) if len(tables) == 1 else None))
    identity = ["0x%x" % (16 * i) for i in range(len(input_words))]
    with _session.material(sm):
        return (_sched.landings_by_addr(records, origins, words, input_words, sm=sm,
                                        copy_table_offset=off),
                _sched.landings_by_addr(records, identity, input_words, input_words, sm=sm))


# a RET.REL's head, its numeric base dropped (``_copy_twins``)
_RET_HEAD_RE = re.compile(
    r"^((?:@!?U?P[0-6T]\s+)?RET\.REL(?:\.NODEC)?\s+R\d+)\s+-?0x[0-9a-fA-F]+$")


def _copy_twins(found, words, input_words, origin_rows, copy_of, *, sm, landings):
    """``(image rows, records, unreached, placed)`` for the floor-met or held S4s of ``found`` whose two
    rows are faithful clones on the dual copy's COPY IMAGE (``rsi_core.pristine_waiver.copy_image``
    over ``copy_of``, ``{row: input pc}``); None when there is none or no image builds (they stand).
    ``image rows``: each shipped row's input row there, else None. ``unreached``: input rows a COPYOF
    row that is no clone claims (a rebased RET, a relocated return-pc bake); that copy row is a
    new control row where the change is. ``placed``: ``image rows`` plus such a non-control copy row at
    its original's place when the window rules read nothing different."""
    # other kinds count as before: a loop-carried pair's back edge escapes the numeric window
    found = [h for h in found or () if _s4_window(h)]
    if not copy_of or not found:
        return None
    from rsi_core import pristine_waiver as _pw
    from rsi_core import sass_text as _st
    n = len(words)
    origins = ["new" if (k >= len(origin_rows) or origin_rows[k] is None)
               else "0x%x" % (16 * origin_rows[k]) for k in range(n)]
    try:
        with _session.material(sm), (_sched.jump_table_landings(landings, words)
                                     if landings is not None else contextlib.nullcontext()):
            texts = _text._sched_texts(words)
            edited, pristine, _ph, _pipe = _waiver.waiver_programs(
                None, _sched._sched_arch_for_sm(sm), texts, [w >> 64 for w in words], origins,
                input_words, [16 * i for i in range(n)], resolve=True, hazards=False)
            image = _pw.copy_image(edited, copy_of, pristine)
    except Exception:  # noqa: BLE001 - fail closed: the records stand
        return None
    rows = [None if pc is None or pc % 16 or not 0 <= pc // 16 < len(input_words)
            else pc // 16 for pc in image.pcs]
    unmapped = {y for y in image.copy_unmapped if y in copy_of}
    taken = {r for r in rows if r is not None}
    # our decoder spells a RET by its displacement, which moves with the copy: it is its original's
    # clone when the head and register match and its proven landings are the clones of the original's
    # (Llama-1B's dual copy)
    for y in sorted(unmapped):
        o = int(copy_of[y]) // 16
        if not (0 <= o < len(pristine.texts)):
            continue
        hy, ho = (_RET_HEAD_RE.match((x or "").split(";", 1)[0].strip())
                  for x in (texts[y], pristine.texts[o]))
        ly = (edited.resolved or {}).get(y)
        lo = (pristine.resolved or {}).get(o)
        if hy is None or ho is None or hy.group(1) != ho.group(1) or not ly or not lo:
            continue
        if o not in taken and all(0 <= r < n and rows[r] is not None for r in ly) \
                and sorted(rows[r] for r in ly) == sorted(lo):
            rows[y] = o
            taken.add(o)
            unmapped.discard(y)
    twins = [h for h in found if all(0 <= r < n and rows[r] is not None for r in _walk_rows(h))]
    if not twins:
        return None
    # a non-control copy row that is no clone (a jtcopy load at +S: only its constant offset differs)
    # stands at its original's place when opcode, register reads and writes and control word match
    placed = list(rows)
    fields = ("stall", "yield", "wait_mask", "rd_barrier", "wr_barrier")
    for y in unmapped:
        o = int(copy_of[y]) // 16
        if not (0 <= o < len(input_words)) or o in taken:
            continue
        ty, to = texts[y] or "", pristine.texts[o] or ""
        by = ty.split(";", 1)[0].strip()
        if _opcode(by) != _opcode(to.split(";", 1)[0].strip()):
            continue
        # a control row stands only as a clone: the window rules do not compare its landings
        if _opcode(by).split(".", 1)[0] in _CONTROL_ROOTS or _st.PCREL_RE.match(by):
            continue
        try:
            if _pw.reads_writes(edited, ty) != _pw.reads_writes(pristine, to):
                continue
        except Exception:  # noqa: BLE001 - unread: it stays new
            continue
        cy, co = (_cubin.decode_control_word(x) for x in (words[y], input_words[o]))
        if any(int(cy[f]) != int(co[f]) for f in fields):
            continue
        placed[y] = o
    # a BSSY's or BMOV's change takes effect at a BSYNC: it stays removed
    unreached = {int(copy_of[y]) // 16 for y in unmapped
                 if _opcode((texts[y] or "").split(";", 1)[0].strip()).split(".", 1)[0]
                 not in ("BSSY", "BMOV")}
    return rows, twins, unreached, placed


@contextlib.contextmanager
def _both_landings(sm, in_l, input_words, ship_l, words):
    # each program's jump-table landings, filed under its texts as this arch decodes them, for the call
    # graph's proven transfers
    with contextlib.ExitStack() as st:
        st.enter_context(_session.material(sm))
        if in_l is not None:
            st.enter_context(_sched.jump_table_landings(in_l, input_words))
        if ship_l is not None:
            st.enter_context(_sched.jump_table_landings(ship_l, words))
        yield


def shipped_hazards(words: list[int], *, sm: int | None, label: str,
                    input_words: list[int] | None = None,
                    origin_rows: list | None = None,
                    skip_rows=frozenset(), mode: str | None = None,
                    landings: tuple = (None, None), copy_of: dict | None = None,
                    accepted_pairs=(), judge_reuse: bool = True) -> dict:
    """The scoreboard hazards the shipped words carry that the input did not, from the
    verifier's walk of their own waits. An all-pinned exact apply runs no fill, so a pinned ``{B-}``
    reader of an LDG a ``DEPBAR.LE SB1, 0x1`` does not retire once shipped as PASS. Readers in
    ``skip_rows`` are left out; when the input's walk cannot finish only edited windows count.
    ``copy_of`` (``{row: input pc}``, the dual copy's COPYOF map): a floor-met or held S4 the input does
    not excuse whose rows are faithful copy clones is judged again on the copy image, as the fill's
    waiver judges the copy's twins (``copy_twins``: how many it excused). ``accepted_pairs``: the
    (rule, producer pc, consumer pc) records the fill accepted on the compiler's authority (producer None
    for a one-row record), which the fill's accept rule has judged on these words. ``stale_reuse``: the
    .reuse flags these words ship that the rule must clear (_stale_reuse), which plan._shipped_walk_gate and
    edit_gate.shipped_walk_gate refuse; ``judge_reuse`` False leaves it out, for a caller whose words a clear
    judges elsewhere. -> {"truncated", "hazards": [...]}, or {"unavailable": why}, with ``stale_reuse`` when
    there is one."""
    if (input_words is not None and origin_rows is not None
            and len(words) == len(input_words)
            and all(o == k for k, o in enumerate(origin_rows[:len(words)]))
            and len(origin_rows) >= len(words) and list(words) == list(input_words)
            and landings[0] == landings[1]):
        # the input's words under the same landings: nothing to judge (other landings can move coverage)
        return {"truncated": None, "hazards": []}
    stale = (_stale_reuse(words, sm=sm, label=label, input_words=input_words, origin_rows=origin_rows)
             if judge_reuse else {})
    ship_l, in_l = landings
    with _session.material(sm), (_sched.jump_table_landings(ship_l, words) if ship_l is not None
                                 else contextlib.nullcontext()):
        hz, texts, why = _sc._words_walk(words, sm=sm, mode=mode)
    if hz is None:
        return {"unavailable": why, **stale}
    skip = frozenset(skip_rows)
    # a text reader of a raw word's result is this gate's
    found = [h for h in hz if _shipped_record_counts(h)
             and _sb_rows(h.rule, *_walk_rows(h))[1] not in skip]
    if accepted_pairs and origin_rows is not None:
        found = [h for h in found if not _accepted_record(h, origin_rows, frozenset(map(tuple, accepted_pairs)))]
    # ONE_SIDED_WHY speaks of every record this gate counts: none may be left to another judge
    judged_all = len(found) == sum(1 for h in hz if _shipped_record_counts(h))
    local_why, n_twins, imaged, one_sided = None, 0, {}, False
    if found and input_words is not None and origin_rows is not None:
        with _both_landings(sm, in_l, input_words, ship_l, words):
            records = _InputRecords(words, input_words, origin_rows, texts)
            found, local_why = records.excuse(
                found, sm=sm, mode=mode, landings=in_l, ship_landings=ship_l)
            one_sided = records.one_sided
        twins = _copy_twins(found, words, input_words, origin_rows, copy_of, sm=sm,
                            landings=ship_l)
        if twins:
            # the dual copy's twin of an input pair: judged again on the copy image, by the same rules
            img_rows, twin_hz, unreached, placed = twins
            with _both_landings(sm, in_l, input_words, ship_l, words):
                left, _ = _InputRecords(words, input_words, img_rows, texts, window_rows=placed,
                                        unreached=frozenset(unreached)).excuse(
                    twin_hz, sm=sm, mode=mode, landings=in_l, ship_landings=ship_l)
            gone = {id(h) for h in twin_hz} - {id(h) for h in left}
            found = [h for h in found if id(h) not in gone]
            n_twins = len(gone)
            imaged = {id(h): tuple(img_rows[r] for r in _sb_rows(h.rule, *_walk_rows(h)))
                      for h in left}
    elif found:
        # nothing tells the edit's floor-met S4 from the input's own (NVIDIA's words trip it by the
        # thousand): it stays out; a held one counts
        found = [h for h in found if not _floor_met_s4(h)]
        if found:
            local_why = "no input kernel was given to tell its own records from these"
    out = [_shipped_hazard(h, texts, imaged.get(id(h))) for h in found]
    return {"truncated": _walk_cut(hz), "hazards": out,
            **({"excuse_error": local_why} if out and local_why else {}),
            **({"copy_twins": n_twins} if n_twins else {}),
            **({"one_sided": ONE_SIDED_WHY}
               if out and one_sided and judged_all and not n_twins and not local_why else {}),
            **stale}


def _stale_reuse(words, *, sm, label, input_words, origin_rows) -> dict:
    """The backstop's part of the shipped walk (the reported case's second row, reuse_cache.shipped_stale): ``{"stale_reuse":
    note}`` when the words ship a .reuse flag the rule must clear, else {}. It judges only against the input and
    its row map, as the clears judge: without them every flag would count, ptxas's own too. Every caller of this
    walk ran a clear on these words, so a finding means two judgments of one edit disagree. A check that cannot
    run here is the clear's to refuse, and the clear ran first, so it adds nothing."""
    if input_words is None or origin_rows is None or sm is None:
        return {}
    from kerneltools.sassedit import reuse_cache as _reuse
    try:
        note = _reuse.shipped_stale(words, sm, kernel=label, before=input_words,
                                    source=list(origin_rows[:len(words)]))
    except ValueError as e:
        if getattr(e, "kind", None) not in (_reuse.UNAVAILABLE_KIND, _reuse.UNNAMED_KIND):
            raise
        return {}
    return {"stale_reuse": note} if note else {}


#: why every record counted as the edit's: the shipped words' and the input's control flow, only one of
#: which ``_flow_rows_changed`` could follow (``one_sided``), when each record the gate judged is a
#: floor-met or held S4, which ``window_shortened`` then counts wherever it lies, and the input's walk
#: ran to its end, so the window was read only for a record the input has too, now counted
ONE_SIDED_WHY = ("the control flow of only one of the input and the edit could be followed, so every "
                 "dependency counts as the edit's, the input's own among them")


def _accepted_record(h, origin_rows, accepted) -> bool:
    """Is the walk's record one the fill accepted on the compiler's authority: the same rule on the
    same rows, by original pc (``(rule, None, pc)`` for a one-row record)? A record whose producer the
    patch inserted is never the compiler's, whatever its consumer."""
    def pc(r):
        o = origin_rows[r] if 0 <= r < len(origin_rows) else None
        return None if o is None else 16 * o
    i, j = _walk_rows(h)
    producer, consumer = _sb_rows(h.rule, i, j)
    producer_pc = None if j < 0 else pc(producer)
    if j >= 0 and producer_pc is None:
        return False
    return pc(consumer) is not None and (h.rule, producer_pc, pc(consumer)) in accepted


class _InputRecords:
    """The input's own records, and which shipped records they excuse. ``window_rows`` (default
    ``origin_rows``) is the input row the window rules read in each shipped row's place: on the copy
    image a non-clone copy row may stand at its original's (``_copy_twins``)."""

    def __init__(self, words, input_words, origin_rows, texts, *, window_rows=None,
                 unreached=frozenset()):
        self.words, self.input_words, self.origin_rows = words, input_words, origin_rows
        self.texts = texts
        self.wrows = origin_rows if window_rows is None else window_rows
        self.unreached = unreached
        self.n = len(words)
        self.win: dict = {}

    def _edited_rows(self) -> list:
        # per shipped row: added by the edit, or not its input row's word but for a raised stall, which
        # issues no earlier. An added wait is an edit, since inside its setter's S7 window it is a new
        # hazard (covering_edit's rule), and so is any instruction bit, in the high word or the low
        words, input_words, wrows = self.words, self.input_words, self.wrows
        stall = _ctrl.field_mask("stall")
        changed = [wrows[k] is None if k < len(wrows) else True for k in range(self.n)]
        for k in range(self.n):
            if not changed[k]:
                now, was = words[k], input_words[wrows[k]]
                changed[k] = bool((now ^ was) & ~stall) or _ctrl.get(now, "stall") < _ctrl.get(was, "stall")
        return changed

    def excuse(self, found, *, sm, mode, landings, ship_landings=None):
        input_words = self.input_words
        self.sm, self.in_l, self.ship_l = sm, landings, ship_landings
        lk = None if landings is None else tuple(sorted((int(k), tuple(v)) for k, v in landings.items()))
        with _session.material(sm), (_sched.jump_table_landings(landings, input_words)
                                     if landings is not None else contextlib.nullcontext()):
            base, self.bt, bwhy = _sc._input_walk(input_words, sm=sm, mode=mode, landings_key=lk)
        self.by_key: dict = {}
        for h in base or ():
            # the scoreboard is identity too
            self.by_key.setdefault((h.rule, h.kind, h.reg, h.bar) + _walk_rows(h), []).append(h)
        self.changed = self._edited_rows()
        self.cap = _spacing_cap()
        self.covering = covering_edit(self.words, input_words, self.origin_rows)
        self.adds_only = self.texts is not None and self._adds_only()
        # every record judged is a floor-met or held S4, which window_shortened counts wherever it lies
        # when only one program's control flow is known (ONE_SIDED_WHY)
        whole = all(_s4_window(h) and not _windowless_summary(h) for h in found)
        found = [h for h in found if not self.theirs(h)]
        cut = _walk_cut(base) if base is not None else None
        if base is None:
            # an input walk that could not run may have failed in this process alone
            _sched.not_shared()
        local_why = None
        if found and (base is None or cut):
            # an unfinished input walk may have missed NVIDIA's own record: only the edit's count
            local_why = ("the input kernel's own waits could not be walked (%s)" % bwhy
                         if base is None else "the walk of the input kernel's own waits "
                         + cut.split("waits ", 1)[-1])
            found = [h for h in found if self.edits_window(h)]
        self.one_sided = whole and bool(self.win.get("one_sided"))
        return found, local_why

    def origin(self, k):
        if k < 0:
            return -1
        return self.origin_rows[k] if k < len(self.origin_rows) else None

    def src(self, k):
        o = self.wrows[k] if 0 <= k < len(self.wrows) else None
        return o if o is not None and 0 <= o < len(self.input_words) else None

    def _adds_only(self) -> bool:
        """The edit keeps every input row, in order, as the same instruction on the same
        scoreboards, takes no wait from it and shortens no gap after it, and adds only
        straight-line rows: no path reaches a call with an input producer the input had retired
        on that path (the per-producer excuse)."""
        free = sum(_ctrl.field_mask(f) for f in ("stall", "yield", "wait", "reuse"))
        owed, nxt = 0, 0  # cycles the last input row's stall still owes; the next input row
        for k, now in enumerate(self.words):
            o = self.origin(k)
            branch = _opcode(self.texts[k]).split(".", 1)[0] in _RUN_ENDS
            if o is None:
                if branch:
                    return False
            else:
                was = self.input_words[o]
                if (o != nxt or owed > 0 or (was ^ now) & ~free
                        or _ctrl.get(was, "wait") & ~_ctrl.get(now, "wait")
                        or branch and _ctrl.get(now, "stall") < _ctrl.get(was, "stall")):
                    return False
                owed, nxt = _ctrl.get(was, "stall"), o + 1
            owed -= _ctrl.get(now, "stall")
        return nxt == len(self.input_words)

    def window_edited(self, i, j) -> bool:
        rows = [r for r in (i, j) if 0 <= r < self.n]
        if not rows:
            return True
        lo, hi = min(rows), max(rows)
        if any(self.changed[lo:hi + 1]):
            return True
        return self.wrows[hi] - self.wrows[lo] != hi - lo

    def _path(self, p, c):
        # window_touches' window: the CFG path, over the back edge for a loop-carried pair; None
        # (unknown: a CALL, RET or indirect branch hides it) is the whole kernel
        rows = self.win["rows"]
        if p < c and _straight(rows, p, c):
            return set(range(p, c + 1))
        on = _path_rows(p, c, rows, self.win["cfg"])
        if on is not None and p < c:
            on |= set(range(p, c + 1))
        return on

    def _build_win(self):
        win, words, input_words = self.win, self.words, self.input_words
        bt = self.bt
        if bt is None or len(bt) != len(input_words):
            with _session.material(self.sm):
                bt = _text._sched_texts(input_words)
        win["rows"] = list(self.texts)
        sides: dict = {}
        win["flow"], win["everywhere"] = _flow_rows_changed(list(bt), win["rows"], self.src,
                                                            self.unreached, sides)
        win["one_sided"] = sides.get("one_sided", False)
        # the landing context is keyed by texts: the same texts under other landings compared as one
        # program
        if self.in_l != self.ship_l and list(bt) == list(win["rows"]):
            win["everywhere"] = True
        win["cfg"] = {}
        # the rows _window_shrunk can name, with why; an inserted row only adds issue time
        why: dict = {}
        for k in edited_rows(input_words, words, self.src):
            o = self.src(k)
            if o is None:
                continue
            now, was = (_cubin.decode_control_word(x) for x in (words[k], input_words[o]))
            w = {x for x, hit in (
                ("stall", _raw_stall(now) < _raw_stall(was) or _issue_gap(now) < _issue_gap(was)),
                ("moved", _moved(k, o, self.src)),
                ("wait", int(was["wait_mask"]) & ~int(now["wait_mask"])),
                ("bar", any(int(now[x]) != int(was[x]) for x in ("rd_barrier", "wr_barrier"))))
                 if hit}
            if w:
                why[k] = w
        win["why"] = why

    def window_shortened(self, h) -> bool:
        """A floor-met or held S4 is the edit's when control flow changed on its CFG path, or a row on
        it issues sooner than its source (``_window_shrunk``). Every path at any spacing: the walk keeps
        a pair's first-found path's spacing and stops counting at 16, while NVIDIA's held DMMA
        windows run 584+ cycles."""
        if not self.win:
            self._build_win()
        win, n = self.win, self.n
        if win["everywhere"]:
            return True
        if not (win["flow"] or win["why"]):
            return False
        p, c = _sb_rows(h.rule, *_walk_rows(h))
        if not (0 <= p < n and 0 <= c < n):
            return True
        on = self._path(p, c)
        # off the path every row keeps its edges
        if any(on is None or k in on for k in win["flow"]):
            return True
        # a reader "moved" only by a row removed before it: that row is not on its window
        marks = [k for k, w in win["why"].items()
                 if (on is None or k in on) and not (k == p and w == {"moved"})]
        return bool(marks) and _window_shrunk(
            {"producer": p, "consumer": c}, sorted(marks), win["rows"], win["cfg"],
            self.input_words, self.words, self.src) is not None

    def pair_new(self, h) -> bool:
        # the cut-walk fallback has no input record: the pair is the input's only when both rows and
        # every input row on its path keep their instruction (control bits aside)
        if not self.win:
            self._build_win()
        n, words, input_words, src = self.n, self.words, self.input_words, self.src
        p, c = _sb_rows(h.rule, *_walk_rows(h))
        if not (0 <= p < n and 0 <= c < n) or src(p) is None or src(c) is None:
            return True
        on = self._path(p, c)
        insn = ~_ctrl.CTRL_MASK
        return any((words[k] ^ input_words[src(k)]) & insn
                   for k in (range(n) if on is None else on) if src(k) is not None)

    def edits_window(self, h) -> bool:
        # a windowless summary is the edit's unless every row only waits longer; a floor-met or held
        # S4 by its pair and path, every other record by its numeric window
        if _windowless_summary(h):
            return not self.covering
        if _s4_window(h):
            return self.pair_new(h) or self.window_shortened(h)
        return self.window_edited(*_walk_rows(h))

    def theirs(self, h) -> bool:
        i, j = _walk_rows(h)
        oi, oj = self.origin(i), self.origin(j)
        if oi is None or oj is None:
            return False
        if h.rule == "X3":
            # an X3 at a call naming its pending producer (j, _per_producer) is the input's when the
            # input left that producer pending at that call too, whatever rows the edit added
            #; one naming only the call, when the edit can add no pending event
            # (vprintf's CALL.ABS.NOINC)
            same = bool(self.by_key.get((h.rule, h.kind, h.reg, h.bar, oi, oj)))
            return same and (self.covering or j >= 0 and self.adds_only)
        cap = self.cap
        if _windowless_summary(h):
            # its folded reads may sit anywhere, so any rewritten, moved, inserted or sooner row
            # may shorten one: the input's only while every row is its own, at most waiting longer
            return self.covering and any(
                _no_worse(h, b) for b in self.by_key.get((h.rule, h.kind, h.reg, h.bar, oi, oj), ()))
        for b in self.by_key.get((h.rule, h.kind, h.reg, h.bar, oi, oj), ()):
            if not _no_worse(h, b):
                continue
            # a floor-met or held S4: every path decides, at any spacing
            if _s4_window(h):
                if self.window_shortened(h):
                    continue
                return True
            # a spacing at the saturation cap hides a shortening
            if ((h.spacing is not None and h.spacing >= cap)
                    or (b.spacing is not None and b.spacing >= cap)) \
                    and self.window_edited(i, j):
                continue
            return True
        return False


def _shipped_hazard(h, texts, twin=None) -> dict:
    i, j = _walk_rows(h)
    prod, cons = _sb_rows(h.rule, i, j)

    def _row(k):
        return "row %d `%s`" % (k, texts[k].strip().rstrip(";")) if 0 <= k < len(texts) else "row %d" % k
    sb = "" if h.bar is None or h.bar < 0 else " SB%d" % h.bar
    what = {
        "S1": "%s uses %s before %s's result is in: no wait covers it%s"
              % (_row(cons), h.reg or "it", _row(prod),
                 " (it sets%s)" % sb if sb else ""),
        "S4": "%s overwrites %s while %s may still read it: no wait covers the read"
              % (_row(cons), h.reg or "a source", _row(prod)),
        "S6": "%s runs before %s's completion token%s is waited"
              % (_row(cons), _row(prod), sb),
        "S7": "%s waits%s less than 2 cycles after %s sets it"
              % (_row(cons), sb or " a scoreboard", _row(prod)),
    }.get(h.rule, "%s -> %s: %s" % (_row(prod), _row(cons), h.note or h.kind))
    line = "%s (verify_barriers %s %s)" % (what, h.rule, h.kind)
    if twin is not None:
        # judged on the copy image too: name the twin, as the waiver's warning does
        line += ("; the dual copy's twin of input rows %d -> %d, whose copy window "
                 "is not the input's" % twin)
    # each row's text too, so a caller can check that the rows it maps are these. whole_pair says
    # that the two rows are all the record stands for; it is False for a record of one row (an X3 at a call
    # naming no pending producer: _sb_rows gives the row twice), for any overflow summary, which names only its
    # newest folded row (the reads or writes it folds may be the edit's, even a floor-met S4's, whose window
    # _windowless_summary keeps), and for the dual copy's twin, judged on the copy image
    def row_text(k):
        return texts[k] if 0 <= k < len(texts) else None
    folded = "unsb-overflow" in (h.note or "").split(",")
    return {"rule": h.rule, "kind": h.kind, "producer": prod, "consumer": cons,
            "reg": h.reg, "bar": h.bar, "note": h.note, "line": line,
            "producer_text": row_text(prod), "consumer_text": row_text(cons),
            "whole_pair": j >= 0 and not folded and twin is None}


# set while text-edit or insert gates the shipped words itself, so a truncated walk names its override
_WALK_BY_CALLER: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "kbox_walk_judged_by_caller", default=False)


@contextlib.contextmanager
def walk_judged_by_caller():
    tok = _WALK_BY_CALLER.set(True)
    try:
        yield
    finally:
        _WALK_BY_CALLER.reset(tok)


def walk_judged_elsewhere() -> bool:
    return bool(_WALK_BY_CALLER.get())


def walk_truncated(report: dict) -> bool:
    """The walk stopped at its visit cap: the verdict is unknown and the gate refuses without
    --allow-hazard."""
    return report.get("barrier_truncated") is True


def window_touches(f: dict, marks, rows: list[str], cfg: dict | None = None,
                   every: bool = False) -> bool:
    """A row of ``marks`` sits in ``f``'s window (every row on a producer-to-consumer path, or the whole
    kernel when unknown); ``every`` keeps rows on every path."""
    cfg = {} if cfg is None else cfg
    p, c = f["producer"], f["consumer"]
    if f.get("guessed") or f.get("anywhere"):
        return bool(marks)
    if f.get("single"):
        return c in marks
    if not (0 <= p < len(rows) and 0 <= c < len(rows)):
        return bool(marks)  # no window is known
    if p < c and _straight(rows, p, c):
        return any(p <= e <= c for e in marks)
    on = _path_rows(p, c, rows, cfg, every=every)
    if on is None:
        return bool(marks)
    if p < c and not every:
        on |= set(range(p, c + 1))
    return any(e in on for e in marks)


def edited_rows(before: list[int], after: list[int], origin_of) -> list[int]:
    """Rows of ``after`` the edit wrote: new, reworded, or moved (a reorder changes stall spacing)."""
    out = []
    for i, w in enumerate(after):
        o = origin_of(i)
        if o is None or before[o] != w:
            out.append(i)
            continue
        if _moved(i, o, origin_of):
            out.append(i)
    return out


def pinned_edit_hazards(before: list[int], after: list[int], *, sm: int | None,
                        label: str, edited, origin_of, after_report: dict | None = None,
                        before_report: dict | None = None) -> dict:
    """The dependencies an edit with pinned control words left short or uncovered. A finding counts when
    an edited row sits in its window and the input lacked it no worse (same spacing, no edited row
    issuing sooner or waiting less, same control flow and opcode roots); a floor-met S4 the edit adds
    counts. -> {"ok": True, "hazards", "rows"} (+ ``unchecked``, ``truncated``), or {"ok": False,
    "error"}; ``unverified`` findings warn rather than refuse."""
    rep = after_report if after_report is not None else _sched.sched_check_words(
        after, sm=sm, label=label, want_scheduler=False)
    partial = {"unchecked": written_unchecked(rep)} if written_unchecked(rep) else {}
    # a visit-cap cut rides on every reply
    cut = {"truncated": True, **partial} if walk_truncated(rep) else {}
    partial.update(cut)
    why = _check_error(rep)
    if why:
        return {"ok": False, "error": why, **cut}
    rows = [r.get("text") or "" for r in rep.get("rows") or []]
    marks = sorted(set(edited))
    cfg: dict = {}
    # an S4 WAR the edit adds counts even at the floor (nvidia_mimicry), or a pinned R3 reader before S2R
    # passed
    allf = check_findings(rep, floor_met=True)
    flow, base_rep = _edit_flow_change(allf, before, rows, origin_of, before_report, sm=sm, label=label,
                                       marks=marks, cfg=cfg)
    found = [f for f in allf if window_touches(f, marks, rows, cfg) or (flow and _window_record(f))
             or (marks and _windowless_finding(f))]
    if not found:
        return {"ok": True, "hazards": [], "rows": rows, **partial}
    if origin_of is None:
        return {"ok": False, "unverified": found, "rows": rows, **cut,
                "error": "the edited rows could not be mapped to the input kernel's rows, "
                         "so the input's own findings were not consulted"}
    if base_rep is None:
        base_rep = _sched.sched_check_words(before, sm=sm, label=label, want_scheduler=False)
    why = _check_error(base_rep)
    if why:
        return {"ok": False, "unverified": found, "rows": rows, **cut,
                "error": "the input kernel could not be checked (%s), so its own "
                         "findings were not consulted" % why}
    kept = _not_the_inputs(found, base_rep, flow=flow, rows=rows, marks=marks, cfg=cfg,
                           before=before, after=after, origin_of=origin_of)
    return {"ok": True, "hazards": kept, "rows": rows, **partial}


def _edit_flow_change(allf, before, rows, origin_of, before_report, *, sm, label, marks=(), cfg=None):
    """(why the control flow changed or None, the input's report); changed flow puts every window in
    play."""
    flow = None
    base_rep = before_report
    if origin_of is not None and any(_window_record(f) for f in allf):
        if base_rep is None:
            base_rep = _sched.sched_check_words(before, sm=sm, label=label, want_scheduler=False)
        if _check_error(base_rep):
            flow = "the input kernel could not be checked"
        else:
            flow = _sc._control_change([r.get("text") or "" for r in base_rep.get("rows") or []],
                                       rows, origin_of, marks, cfg)
    return flow, base_rep


def _not_the_inputs(found, base_rep, *, flow, rows, marks, cfg, before, after, origin_of):
    base_rows = [r.get("text") or "" for r in base_rep.get("rows") or []]
    base: dict = {}
    base_spacing: dict = {}
    for f in check_findings(base_rep, floor_met=True):
        key = (f["kind"], f["producer"], f["consumer"], f["reg"])
        base[key] = max(base.get(key, _severity(f)), _severity(f))
        if f.get("spacing") is not None:
            base_spacing[key] = min(base_spacing.get(key, f["spacing"]), f["spacing"])
    kept = []
    for f in found:
        key = (f["kind"], origin_of(f["producer"]), origin_of(f["consumer"]), f["reg"])
        if None not in key[1:3] and key in base and _severity(f) <= base[key]:
            # an inherited window record stays the input's only at unchanged-or-greater spacing; the walk
            # caps at 16, so its edited rows decide (a reorder + insert cut a 5-cycle WAR window to 2 and
            # passed)
            why = (marks and _windowless_finding(f) and (
                "an overflow summary of a held read or of unscoreboarded writes names only its newest "
                "folded row, so an edited row anywhere may shorten one it folded")) or _window_record(f) and (
                (flow and flow + ", which can route a path around or into its window")
                or _spacing_drop(f, base_spacing, key)
                or (not _floor_met(f) and _pair_rewritten(f, rows, base_rows, origin_of))
                or _window_shrunk(f, marks, rows, cfg, before, after, origin_of))
            if not why:
                continue
            f = dict(f, worse_than_input=why)
        kept.append(f)
    return kept

# imported last, for the cycle with sched_check, sched and sched_check_flow. sched takes the names it needs
# from this module, not from sched_check, so a process may import any of these modules first.
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import sched_check as _sc  # noqa: E402
from kerneltools.sassedit import sched_waiver as _waiver  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit.landings_base import _CONTROL_ROOTS  # noqa: E402
from kerneltools.sassedit.sched_check import (  # noqa: E402
    _WRITTEN_RULES,
    _WRITTEN_X3,
    _check_error,
    _floor_met,
    _opcode,
    _sb_rows,
    _severity,
    _walk_cut,
    _window_record,
    check_findings,
    written_unchecked,
)
from kerneltools.sassedit.sched_check_flow import (  # noqa: E402
    _RUN_ENDS,
    _flow_rows_changed,
    _issue_gap,
    _moved,
    _pair_rewritten,
    _path_rows,
    _raw_stall,
    _scoped_cfg_key,
    _share_check,
    _spacing_drop,
    _straight,
    _window_shrunk,
)
