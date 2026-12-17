"""Workspace assemble plans, recipe application and the `edit` verb."""
from __future__ import annotations

import argparse
import contextvars
import functools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from rsi_core import ctrl as _ctrl
from rsi_core.sass_text import absolute_targets as _absolute_targets

from kerneltools.sassedit import common as _common
from kerneltools.sassedit import session as _session
from kerneltools.sassedit import sched as _sched


def _keep_audit(a: dict | None) -> None:
    """One apply audits every edited kernel: each audit goes to ``sched_audits`` so a later one never
    replaces an earlier one (the last stays in ``sched_audit``)."""
    prev = _session.note_drop("sched_audit")
    if a:
        _session.note_append("sched_audits", a)
    if a or prev:
        _session.note("sched_audit", a or prev)


def _audit_pinned(*args, **kw) -> None:
    _keep_audit(_sched.exact_floor_audit(*args, **kw))


def _exact_walk_gate(words: list[int], *, sm, label: str) -> None:
    """exact ships its words with no floor layer and an advisory audit, so the walk of their own
    scoreboard waits must at least finish: a cut walk refuses before anything is written. Callers
    that gate the words themselves use sched.walk_judged_by_caller."""
    _shipped_walk_gate(words, sm=sm, label=label, exact=True)


def _origin_rows(origins: list[str], input_words: list[int]) -> list[int | None]:
    """Each row's input row in ``input_words`` (its origin's pc / 16), None for a new row or one whose origin
    lies outside the input."""
    rows: list[int | None] = []
    for o in origins:
        a = None if o == "new" else _project._parse_map_uint(o, 32)
        rows.append(a // 16 if a is not None and a % 16 == 0 and a // 16 < len(input_words) else None)
    return rows


def _shipped_walk_gate(words: list[int], *, sm, label: str, exact: bool,
                       input_words: list[int] | None = None,
                       origins: list[str] | None = None,
                       attrs: list[str] | None = None, judged: bool = False,
                       mode: str | None = None, jt_records: dict | None = None,
                       jt_offset: int | None = None, accepted_pairs=()) -> None:
    """The scheduler of record's walk of the words every changed plan ships (``sched.shipped_hazards``):
    an uncovered scoreboard dependency the input did not carry, or carried no worse, refuses (once
    an all-pinned exact apply ran no fill and shipped a ``{B-}`` reader of an LDG). ``judged``: a
    fill's own gate walked the plan, so an unavailable walk passes and a cut one refuses only in
    exact. Without a fill a cut walk refuses unless the edit only raised stalls (_monotone_edit). A
    refusal of uncovered dependencies records its pairs as the ``sched_shipped_refusal`` fact just
    before it raises; a pass records nothing, so sched.ahead_call can still share it."""
    if _sched.walk_judged_elsewhere():
        return
    origin_rows = None
    if input_words is not None and origins is not None:
        origin_rows = _origin_rows(origins, input_words)
    raw = frozenset(i for i, a in enumerate(attrs or ()) if _attrs._attrs_raw_word(a) is not None)
    landings = (None, None)
    if jt_records and input_words is not None and origins is not None:
        with _session.material(sm):  # the walk's own schema (sched.landings_pair)
            landings = (
                _sched.landings_by_addr(jt_records, origins, list(words), input_words,
                                        sm=sm, copy_table_offset=jt_offset),
                _sched.landings_by_addr(jt_records, ["0x%x" % (16 * i) for i in
                                                     range(len(input_words))],
                                        input_words, input_words, sm=sm,
                                        copy_table_offset=jt_offset))
    # the dual copy's map (COPYOF): a twin of the input's own pair, which no input record excuses by
    # row, is judged on the copy image, as the fill's waiver judged it
    copy_of = (_attrs._copy_of_rows(origins, attrs)
               if origins is not None and attrs is not None else {})
    # the .reuse judgment (the reported case's backstop) needs the words the clear judged: a RAW= row's word is shown to
    # this walk with another stall (_raw_sched_view), which reads as an edit of its window, and the clear refuses
    # a stale flag on a RAW= row itself
    got = _sched.shipped_hazards(list(words), sm=sm, label=label, input_words=input_words,
                                 origin_rows=origin_rows, skip_rows=raw, mode=mode,
                                 landings=landings, copy_of=copy_of or None,
                                 accepted_pairs=accepted_pairs, judge_reuse=not raw)
    from kerneltools.sassedit import edit_gate as _gate
    if got.get("stale_reuse"):
        # the backstop (the reported case's second row) on words this apply's clear already judged the same way
        raise _reuse.shipped_refusal(got["stale_reuse"], route="this apply", why=(
            "its clear left them, so two judgments of one edit disagree: report it with the kernel"))
    if "unavailable" in got:
        if judged:
            # a walk that could not run may have failed in this process alone: never a shared pass
            _sched.not_shared()
            return
        raise _common.refusal("sched", (
            "%s: the scheduler of record could not walk the words this apply would ship "
            "(%s), and no fill judged them; nothing written. An apply that ships rows "
            "as written needs that walk (the sass_sched bundle, SASS_SCHED_DATA)"
            % (label, got["unavailable"] or "unknown")))
    if got.get("truncated") and (exact or not (judged or _monotone_edit(
            words, input_words, origin_rows))):
        raise _gate.truncated_refusal(
            # the stall-only sentence holds only where _monotone_edit can pass: outside exact, with
            # the input words and the row map it compares against
            got["truncated"], dest=" (%s)" % label,
            stall_only=not exact and input_words is not None and origin_rows is not None, override=(
                "apply-project takes no override: a text-edit or insert with %s writes it "
                "anyway, marked UNCHECKED, and the kernel may then compute wrong values"
                % _gate.ALLOW_HAZARD))
    found = got.get("hazards") or []
    if not found:
        return
    n = len(found)
    war = any(f.get("rule") == "S4" for f in found)
    remedy = []
    if not all(f.get("rule") == "S4" for f in found):
        remedy.append(
            "Give the reader the wait on the producer's scoreboard (a span's B; a scoreboard "
            "is waited at least 2 cycles after it is set), or leave the reader's span off so "
            "the scheduler fills it. A counted DEPBAR.LE retires only what its count proves: "
            "global loads complete out of order.")
    if war:
        # an S4 the edit adds counts even at the WAR floor, so a pinned reader
        # whose register a later row rewrites needs a read scoreboard
        remedy.append(
            "For an overwrite of a register a reader may still read: give that reader a read "
            "scoreboard (a span's R) and a row before the overwrite the wait on it (a span's "
            "B), or leave the reader's span off so the scheduler fills it; distance alone "
            "covers no WAR the edit adds.")
    # the refused pairs as records, so a caller can map them onto its own lines: each row's
    # input row, None for a row the edit added, tells a pair of the input's own rows from one the edit
    # wrote, which no remedy above can reach
    def input_row(k):
        known = origin_rows is not None and isinstance(k, int) and 0 <= k < len(origin_rows)
        return origin_rows[k] if known else None
    _session.note("sched_shipped_refusal", {
        "label": label, "n": len(words), "rows_known": origin_rows is not None,
        "pairs": [dict(f, producer_input=input_row(f.get("producer")),
                       consumer_input=input_row(f.get("consumer"))) for f in found]})
    raise _common.refusal("sched", (
        "%s: the words this apply would ship leave %d scoreboard dependenc%s uncovered "
        "(the scheduler of record's walk of their own waits; exact drops only the floor "
        "layer, never this check)%s; nothing written:\n  %s\n%s%s"
        % (label, n, "y" if n == 1 else "ies",
           ": %s" % got["one_sided"] if got.get("one_sided") else "",
           "\n  ".join(f["line"] for f in found[:8])
           + ("\n  ... and %d more" % (n - 8) if n > 8 else ""),
           "(%s: only records whose window holds a row this edit added or changed, or "
           "spans rows it removed, are counted)\n" % got["excuse_error"]
           if got.get("excuse_error") else "", " ".join(remedy))))


def _monotone_edit(words, input_words, origin_rows) -> bool:
    """No row added, removed or moved, and changed rows only stall longer: no dependency gets less
    covered, so a cut walk hides nothing the edit did (kbm02 on sm_80 and sm_89 cut their walks). An
    added wait is not monotone: one a cycle after its setter is an S7."""
    if input_words is None or origin_rows is None or len(words) != len(input_words):
        return False
    stall = _ctrl.field_mask("stall")
    for k, (now, o) in enumerate(zip(words, origin_rows)):
        if o != k:
            return False
        was = input_words[k]
        if now == was:
            continue
        if (was ^ now) & ~stall or _ctrl.get(now, "stall") < _ctrl.get(was, "stall"):
            return False
    return True


def _origin_kernel_words(cubin_path: Path, kernel: str, current_bytes: bytes,
                         current_is_source: bool) -> list[int] | None:
    """The kernel in the dump's own cubin, whose pcs the origins are; the current bytes only when they
    are that source (``--force`` applies over another). None: the gate cannot tell an inherited
    record from the edit's."""
    try:
        from kerneltools.sassedit import cubin as _cub
        return [int.from_bytes(e, "little") for _i, _o, e in
                _cub.CubinText(Path(cubin_path).read_bytes()).instructions(kernel)]
    except Exception:                   # noqa: BLE001 - fall back below
        pass
    if not current_is_source:
        return None
    return [int.from_bytes(current_bytes[i:i + 16], "little") for i in range(0, len(current_bytes), 16)]


def _post_key(*parts) -> str:
    import hashlib
    return hashlib.sha256(repr(parts).encode()).hexdigest()


# the _PostFill children of the plan running in this context, cancelled when it ends
_POSTS: "contextvars.ContextVar[list | None]" = contextvars.ContextVar(
    "kbox_post_fill_children", default=None)


def _post_identity():
    """The verifier identity the gates read beyond their arguments, as JSON; None when it cannot be named
    or this process's code is stale (no gate passes from the child then)."""
    return _sched.share_identity()


def _shared_gate(name: str, key: str, run, *extra) -> None:
    """Run a final gate, or take the pass the child that planned this kernel ahead gave the very same
    gate (sched.ahead_call, under its _post_key, the verifier identity and ``extra``, what else the gate
    reads). Only a pass is shared: a gate that refuses there is run here and refuses here."""
    def parts():
        ident = _post_identity()
        return None if ident is None else (key, ident) + extra

    def passed():
        run()
        return True
    _sched.ahead_call("gate:" + name, parts, passed)


class _PostFill:
    """The two read-only gates an exact fill's words meet after its audit, run in a forked child beside
    the audit when the kernel speculates (rsi_core.speculate, sched._spec_enabled). The parent skips a
    gate only when the child passed it with the same inputs (_post_key) on the same disk; anything
    else, a small kernel's gates included, runs here."""

    def __init__(self, fn, rows: int | None = None):
        # forked only while this thread can hold every lock in sched._fork_locks (sched._Speculation),
        # since the child's gates read the identity (an operation thread mid-identity, the identity
        # watch's backstop mid-compare) and the row reading (the engine prewarm's build); else no
        # fork, and the gates run here
        self.spec = _sched._Speculation(fn, rows)
        self.got = None
        owned = _POSTS.get()
        if owned is not None:
            owned.append(self)

    def passed(self, name: str, key: str) -> bool:
        if self.spec is not None:
            got, self.spec = self.spec.answer(), None
            if got is not None and not got[1] and not got[2] and isinstance(got[0], dict):
                self.got = got[0]
        if not self.got or self.got.get(name) != key:
            return False
        # the disk the child read is still the one the parent reads
        ident = _post_identity()
        return ident is not None and self.got.get("identity") == ident

    def cancel(self) -> None:
        if self.spec is not None:
            self.spec.cancel()
            self.spec = None


def _shipped_rows(filled, raw_stall0, attrs, sched_rows) -> tuple[list[int], list[str]]:
    """A fill's words and attrs as the kernel ships them: a raw word shown to the scheduler with stall 1
    gets its stall 0 back, and the rows the fill took (``sched_rows``) lose their scheduler markers.
    New lists: the inputs are left as they are."""
    words = list(filled)
    for i in raw_stall0:
        if _asm._control_from_word(words[i])["stall"] == 1:
            words[i] = _asm._set_control_bits(words[i], stall=0)
    pending_set = set(sched_rows)
    attrs = [
        _attrs._attrs_without_pin(_attrs._attrs_without_pin_bar(_attrs._attrs_without_pin_stall(
            _attrs._attrs_without_reuse_auto(_attrs._attrs_without_yield_pref(
                _attrs._attrs_without_sched_pending(a)))))
            if idx in pending_set else a)
        for idx, a in enumerate(attrs)]
    return words, attrs


def _bin_and_map(words, origins, attrs, source_meta) -> tuple[bytes, str]:
    """The kernel's workspace ``.bin`` bytes and ``.map`` text for these rows, the two files of a kernel
    cuda-edit apply reads."""
    return (_tools._instruction_bytes(words),
            _text._format_map(origins, attrs, source_meta=source_meta))


def shipped_files(filled, raw_stall0, attrs, sched_rows, origins, source_meta) -> tuple[bytes, str]:
    """The ``.bin`` and ``.map`` an exact fill's kernel ships when its audit asks for no NOP pads and no
    seam is deferred: the plan's own tail makes them from the same two helpers (gate_prewarm.py predicts
    the apply's output from them)."""
    words, attrs = _shipped_rows(filled, raw_stall0, attrs, sched_rows)
    return _bin_and_map(words, origins, attrs, source_meta)


def _post_fill_gates(filled, raw_stall0, attrs, sched_rows, keys, origins, cur, *,
                     sm, label, sass_path, kernel_name, current_bytes, source_is_current,
                     ran_fill, sched_mode, copy_keys=(), stores_private=False):
    ident = _post_identity()
    if ident is None:
        return {}
    words, attrs = _shipped_rows(filled, raw_stall0, attrs, sched_rows)
    out = {}
    jt_records = _cubin_jump_tables(sass_path.parent / "cubin.cubin", kernel_name, [])
    jt_offset = _cubin_copy_offset(sass_path.parent / "cubin.cubin", kernel_name)
    if keys or copy_keys:
        try:
            out["recheck"] = _final_waiver_gate(
                words, origins, attrs, cur, keys, copy_keys,
                sm=sm, label=label, jt_records=jt_records, jt_offset=jt_offset,
                stores_private=stores_private)
        except Exception:  # the parent's boundary reports a refused proof
            pass
    input_words = _origin_kernel_words(sass_path.parent / "cubin.cubin", kernel_name,
                                       current_bytes, source_is_current)
    try:
        out["gate"] = _final_walk_gate(
            words, origins, attrs, input_words, sm=sm, label=label,
            ran_fill=ran_fill, sched_mode=sched_mode,
            jt_records=jt_records, jt_offset=jt_offset)
    except Exception:
        pass
    # the gates read one disk state from start to end
    if _post_identity() != ident:
        return {}
    out["identity"] = ident
    return out

def _final_waiver_gate(words, origins, attrs, pristine, keys, copy_keys, *,
                       sm, label, jt_records, jt_offset, stores_private=False, post=None):
    """Recheck the final words under all premises the fill's waiver used."""
    copy_keys = list(copy_keys)
    copy_of = _attrs._copy_of_rows(origins, attrs) if copy_keys else {}
    key = _post_key("recheck", list(keys), words, origins, pristine, sm, label,
                    jt_records, jt_offset, copy_keys, sorted(copy_of.items()), stores_private)
    if post is None or not post.passed("recheck", key):
        _shared_gate("recheck", key, lambda: _sched.recheck_waived(
            list(keys), words, origins, pristine, sm=sm, label=label,
            stores_private=stores_private,
            landings=_sched.landings_by_addr(jt_records, origins, words, pristine,
                                             sm=sm, copy_table_offset=jt_offset),
            copy_keys=copy_keys, copy_of=copy_of))
    return key


def _final_accept_gate(words, origins, pristine, accepted, *, label) -> None:
    """Every row on a path of a pair the fill accepted on the compiler's authority (``accepted``, their
    original addresses) keeps the compiler's control word on the words that ship, or that word with a
    longer stall or more waits (yield preferences and restored waits came after the fill)."""
    at = {_project._parse_map_uint(o, 32): i for i, o in enumerate(origins) if o != "new"}
    bad = [pc for pc in accepted
           if at.get(pc) is None or not _ctrl.only_waits_longer(words[at[pc]] >> 64, pristine[pc // 16] >> 64)]
    if bad:
        raise _common.refusal("sched",
            f"{label}: {len(bad)} row(s) of pair(s) accepted as the compiler's own no longer carry its "
            f"control word on the words that ship (first at pc 0x{bad[0]:x}); refusing")


def _compiler_pair_gates(words, origins, attrs, pristine, sink, *, label, **waiver) -> None:
    """The gates of every pair the fill took on the compiler's authority (``sink``, its waived_sink) on ``words``:
    the waiver's recheck (``waiver``: what else _final_waiver_gate reads) and the accept rule's."""
    copy_keys = list(sink.get("copy_keys") or ())
    if sink.get("keys") or copy_keys:
        _final_waiver_gate(words, origins, attrs, pristine, sink.get("keys") or (), copy_keys, label=label, **waiver)
    if sink.get("accepted"):
        _final_accept_gate(words, origins, pristine, sink["accepted"], label=label)


def _final_walk_gate(words, origins, attrs, input_words, *, sm, label,
                     ran_fill, sched_mode, jt_records, jt_offset, post=None, accepted_pairs=()):
    view = _raw_sched_view(words, attrs)[0]
    key = _post_key("gate", view, sm, label, input_words, origins, attrs,
                    ran_fill, sched_mode, jt_records, jt_offset, list(map(list, accepted_pairs)))
    if post is None or not post.passed("gate", key):
        # (the walk passes at once where the caller judges it: that switch is part of the call)
        _shared_gate("walk", key, lambda: _shipped_walk_gate(
            view, sm=sm, label=label, exact=sched_mode == "exact",
            input_words=input_words, origins=origins, attrs=attrs,
            judged=ran_fill, mode=sched_mode, jt_records=jt_records, jt_offset=jt_offset,
            accepted_pairs=accepted_pairs),
            bool(_sched.walk_judged_elsewhere()))
    return key


def _fact_list_len(key: str) -> int:
    rec = _session._RECORD.get()
    v = None if rec is None else rec.facts.get(key)
    return len(v) if isinstance(v, list) else 0


def _audit_explicit_rows(origins, attrs, sched_rows) -> frozenset[int]:
    """Rows the exact audit must judge rather than take as evidence: [NEW], pinned and filled rows. Its
    reference is built from the audited words, so a row changed in place and left out would vouch
    for its own windows (O6)."""
    return frozenset(
        i for i, (o, a) in enumerate(zip(origins, attrs))
        if _attrs._explicit_row(o, a)) | frozenset(sched_rows)


def _keeps_compiler_spacing(was: int, now: int, *, successor_gone: bool = False,
                            retargeted: bool = False) -> bool:
    """``now`` keeps the compiler's word ``was`` up to what cannot shorten a fixed-latency window: same
    instruction bits, a stall no shorter, reuse only cleared, and the same yield unless a longer stall
    reaches 12 cycles and requires yield 0. Scoreboard numbers and waits
    are the fill's barrier walk's to judge. ``retargeted``: the bits differ only in a relative target
    that still lands on the compiler's target row (_retargeted_rows).

    ``successor_gone``: the edit deleted the pre-edit row after this one, as an inline SASS junction
    does (sassedit/junction.py), and the row cannot branch (_gap_rows). The stall may then be shorter
    too, because no reference window holds it: the fill's reference keeps this row at its pre-edit
    address and nothing at the next one, and every window through the stall crosses that gap, which
    ends a mined window (mine_floors_strict.mine_reference_floors) and fails every vouch that steps
    row by row (sass_sched/vouch.py). The fill judges such a window as it judges any pinned row's."""
    return ((retargeted or (was ^ now) & ~_ctrl.CTRL_MASK == 0)
            and (_ctrl.get(now, "yield") == _ctrl.get(was, "yield")
                 or (_ctrl.get(was, "yield") == 1 and _ctrl.get(now, "yield") == 0
                     and _ctrl.get(now, "stall") >= 12
                     and _ctrl.get(now, "stall") > _ctrl.get(was, "stall")))
            # a write scoreboard may be renumbered, never dropped or added: an unscoreboarded writer runs
            # a window NVIDIA never ran
            and (_ctrl.get(now, "wbar") == _ctrl.BARRIER_NONE)
            == (_ctrl.get(was, "wbar") == _ctrl.BARRIER_NONE)
            and (successor_gone or _ctrl.get(now, "stall") >= _ctrl.get(was, "stall"))
            and _ctrl.get(now, "reuse") & ~_ctrl.get(was, "reuse") == 0)


def _retargeted_rows(words, origins, pre_edit, decode, rows=None) -> set[int]:
    """The pre-edit addresses of kept rows (of ``rows``, default all) whose instruction bits differ from
    the compiler's only because retarget-branches moved a relative target (BRA, BSSY, CALL.REL ...)
    over added or deleted rows: the same text up to the target, which still lands on the row the
    compiler's target was."""
    moved = {i: a for i, o in enumerate(origins) if o != "new" and (rows is None or i in rows)
             for a in (_project._parse_map_uint(o, 32),)
             if a is not None and a % 16 == 0 and a // 16 < len(pre_edit)
             and (pre_edit[a // 16] ^ words[i]) & ~_ctrl.CTRL_MASK}
    if not moved:
        return set()
    now = _absolute_targets(decode([words[i] for i in moved]), [16 * i for i in moved])
    was = _absolute_targets(decode([pre_edit[a // 16] for a in moved.values()]), list(moved.values()))
    landed = {16 * i: _project._parse_map_uint(o, 32) for i, o in enumerate(origins) if o != "new"}
    out = set()
    for a, n, w in zip(moved.values(), now, was):
        m, c = _common.PCREL_RE.match(n.strip()), _common.PCREL_RE.match(w.strip())
        try:
            same = (m and c and (m["head"], m["tail"]) == (c["head"], c["tail"])
                    and landed.get(int(m["target"], 0)) == int(c["target"], 0))
        except ValueError:  # a symbolic target: not judged, so not excused
            same = False
        if same:
            out.add(a)
    return out


def _gap_rows(words, origins, pre_edit, decode, skip=frozenset()) -> set[int]:
    """The pre-edit addresses of kept rows that took a shorter stall and may (_keeps_compiler_spacing's
    successor_gone): the edit deleted the pre-edit row after each, as an inline SASS junction does, so
    the reference's windows end at that gap. A row that may branch has a taken edge, along which a
    window never meets the gap, so it keeps the compiler's stall. ``decode`` reads words as texts;
    ``skip`` holds the rows the verified record does not judge this way (freed and pinned rows)."""
    present = {_project._parse_map_uint(o, 32) for o in origins if o != "new"}
    shortened = {i: a for i, o in enumerate(origins) if o != "new" and i not in skip
                 for a in (_project._parse_map_uint(o, 32),)
                 if a is not None and a % 16 == 0 and a // 16 + 1 < len(pre_edit) and a + 16 not in present
                 and _ctrl.get(words[i], "stall") < _ctrl.get(pre_edit[a // 16], "stall")}
    if not shortened:
        return set()
    texts = decode([words[i] for i in shortened])
    return {a for a, text in zip(shortened.values(), texts) if not _sched.may_branch(text)}


def _no_shorter(after, before) -> bool:
    """Every hazard record in ``after`` (verify_emitted's lines) matches its own record in ``before`` at a
    spacing no shorter. Records that differ only in spacing (two producers of one opcode into one
    consumer) pair shortest with shortest, so a second short pair under one head fails too."""
    def spacings(lines):
        out = {}
        for line in lines:
            head, _, rest = line.partition(": spacing ")
            out.setdefault(head, []).append(int(rest.split(" ", 1)[0]))
        return {head: sorted(v) for head, v in out.items()}
    was = spacings(before)
    return all(len(now) <= len(was.get(head, ())) and all(a >= b for a, b in zip(now, was[head]))
               for head, now in spacings(after).items())


def _settle_junctions(filled, attrs, origins, cur, *, sm, mode, jt_records, jt_offset) -> list[dict]:
    """Set each row a dead-run fold marked JUNCTION to the smallest stall ``mode``'s engine accepts on
    the filled words (junction.settle), in the fill's jump-table scope: lower, or in exact, whose fill
    never raises a compiler row, raised up to 15. A record in the filled words holds its pair's shortest
    path, so a short path through a row on its walk could hide behind it: such a row may only rise
    (sched.junction_walks). Lowering any other row shortens only paths through it, which its own solve
    sees, so the lowerings add no record and shorten none of the filled words' records, and a raise
    only lengthens one. The function is checked
    whole, the lowerings alone against the filled words, and if the engine's own check disagrees, every
    row ships the fill's stall. Rewrites ``filled`` and ``attrs`` in place; one report per row."""
    if not _junction.marked_rows(attrs):
        return []
    arch = _sched._sched_arch_for_sm(sm)
    texts = _text._sched_texts(filled, sm)
    addrs = [16 * i for i in range(len(filled))]
    unsettled, marked = list(filled), list(attrs)
    may_raise = mode == "exact"

    @functools.cache
    def walks():
        # two walks of the whole function, so a row whose own solve keeps the fill's stall asks for none
        return _sched.junction_walks(texts, [w >> 64 for w in unsettled], arch=arch, mode=mode)

    def keeps_fill(row):
        # a junction on a recorded short window's walk, or in a function the walks cannot read
        return walks() is None or (row in walks() and not may_raise)

    def need(words, row):
        try:
            got = _sched.junction_need(texts, [w >> 64 for w in words], row, arch=arch, mode=mode)
        except Exception:
            if keeps_fill(row):
                return None     # no solve decides this row, so none can refuse it
            raise
        fill = _ctrl.get(words[row], "stall")
        if got is not None and got >= fill and not may_raise:
            return got          # it ships the fill's stall whatever the walks say
        if keeps_fill(row) or got is None:      # the walks first: what they refuse is refused, solved or not
            return None
        return max(got, fill) if row in walks() else got

    def hazards(words):
        return _sched.verify_emitted(texts, [w.to_bytes(16, "little") for w in words], addrs, arch,
                                     mode)

    with _sched.share_scope(), _sched.jump_table_landings(
            _sched.landings_by_addr(jt_records, origins, filled, cur, sm=sm,
                                    copy_table_offset=jt_offset), filled):
        # exact's fill never raises a compiler row, so settle may (a raise only removes records)
        reports = _junction.settle(filled, attrs, need, may_raise=may_raise)
        if all(r["shipped"] == r["fill_stall"] for r in reports):
            return reports
        after = hazards(filled)
        if after["status"] == "clean":
            return reports
        # judged without the raises, which could clear a record and hide a new short pair of one head
        lowered = [filled[i] if _ctrl.get(filled[i], "stall") < _ctrl.get(w, "stall") else w
                   for i, w in enumerate(unsettled)]
        low, before = (after if lowered == filled else hazards(lowered)), hazards(unsettled)
        if low["status"] == "clean" or (low["status"] == before["status"] == "hazards"
                                        and _no_shorter(low["hazards"], before["hazards"])):
            return reports
    # the engine's own check disagrees with its solve: ship the fill's stalls
    filled[:] = unsettled
    attrs[:] = marked
    kept = _junction.settle(filled, attrs, lambda words, row: None)
    return [dict(r, shipped=k["shipped"], reverted=True) for r, k in zip(reports, kept)]


def _label_below_contract(words, sm, label, kernel, origins, explicit, mode=_sched.UNSAFE_MODE,
                          pristine_words=None, copy_of=None, waive_floors=False,
                          stores_private=False, free_rows=frozenset(),
                          pre_edit_words=None) -> None:
    """A below-contract fill's final words (nvidia_mimicry+rows, hardware): every pair below NVIDIA's
    contract must be one its mode explains (a whitelisted row, a timing-law answer), and the build carries
    the label (session fact sched_below_contract); else refuse. A fill that changed nothing below
    nvidia_mimicry is not labelled: its bytes are nvidia_mimicry's, and the verdict store keys its records
    on the bytes, so a label there would take verification from the default build of the same source."""
    if mode == _sched.HARDWARE_MODE:
        from kerneltools.sassedit import hardware as _hardware
        bc = _hardware.below_contract_audit(words, sm=sm, label=label)
        why = "no timing-law answer explains"
    else:
        bc = _sched.below_contract_audit(words, sm=sm, label=label, origins=origins,
                                         explicit_rows=explicit, pristine_words=pristine_words,
                                         copy_of=copy_of, waive_floors=waive_floors,
                                         stores_private=stores_private, free_rows=free_rows,
                                         pre_edit_words=pre_edit_words)
        why = "no whitelisted row explains"
    if bc["unexplained"]:
        raise _common.refusal(
            "sched", f"{label}: {mode} left {len(bc['unexplained'])} "
            f"finding(s) that {why}: " + "; ".join(bc["unexplained"][:6]))
    if bc["sites"] or bc["changed_rows"]:
        _session.note_append("sched_below_contract", dict(bc, kernel=kernel))
        _session.emit("%s: below NVIDIA's contract on purpose (%s), not guaranteed: %s"
              % (kernel, mode, "; ".join(
                  "%s %s %d<%d x%d" % (p["form"], "/".join(p["classes"]), p["observed"],
                                       p["contract"], p["sites"]) for p in bc["pairs"])
                  or "%d row(s) changed" % bc["changed_rows"]))


def _fact_list_truncate(key: str, n: int) -> None:
    """Drop what a fill round appended to the list fact ``key`` past ``n``: a round the NOP pads replace
    is not the outcome."""
    rec = _session._RECORD.get()
    v = None if rec is None else rec.facts.get(key)
    if isinstance(v, list) and len(v) > n:
        del v[n:]
        if not v:
            rec.facts.pop(key, None)


def _raw_sched_view(words: list[int], attrs: list[str]) -> tuple[list[int], list[int]]:
    view = list(words)
    shown = []
    for i, a in enumerate(attrs):
        w = _attrs._attrs_raw_word(a)
        if w is not None and words[i] == w and _asm._control_from_word(w)["stall"] == 0:
            view[i] = _asm._set_control_bits(w, stall=1)
            shown.append(i)
    return view, shown


def raw_word_gate(words: list[int], attrs: list[str], *, label: str) -> list[tuple[int, int]]:
    """The raw-word byte gate (INLINE_SASS_RAW.md R7): every RAW= row ships exactly its word. Returns
    ``[(row, word)]``; raises ``raw_word_needs_wait`` when only wait bits were added, else
    ``raw_word_changed``."""
    out = []
    for i, a in enumerate(attrs):
        want = _attrs._attrs_raw_word(a)
        if want is None:
            continue
        if words[i] != want:
            got_c, want_c = _asm._control_from_word(words[i]), _asm._control_from_word(want)
            added = int(got_c["wait_mask"]) & ~int(want_c["wait_mask"])
            if (words[i] ^ want) & ~_ctrl.field_mask("wait") == 0 and added:
                bits = ",".join(str(b) for b in range(6) if (added >> b) & 1)
                raise _common.refusal("raw_word_needs_wait",
                    f"raw_word_needs_wait: {label}: row {i} is a raw word "
                    f"{want:032x}, and the scheduler needed it to also wait on "
                    f"scoreboard(s) {bits}. A raw word is never changed: add B{bits} "
                    "to the word, or put a text row carrying that wait before it")
            raise _common.refusal("raw_word_changed",
                f"raw_word_changed: {label}: row {i} must ship the raw word "
                f"{want:032x}, and the build produced {words[i]:032x}; a raw word "
                "ships exactly as written")
        out.append((i, want))
    return out


def _clear_stale_reuse(words, origins, attrs, pre_edit, *, sm, kernel, pinned=None, input_words=None):
    """The words that ship with every .reuse flag cleared that reuse_cache's rule does not keep, their
    attrs, and the note that names each cleared flag (None when none is). A RAW= or pinned row's word ships as
    written, so a flag there refuses (``stale_reuse``). The caller records the note (``reuse_cleared``, which
    sched.edit_report puts in the edit's reply) once the words pass its last gate. A ``BRTGT=@delta:sha8`` anchor
    whose row a clear changed takes that row's new text, as a retarget's re-encode does (edits.restamp_anchors),
    or the next retarget would refuse the anchor. ``pinned``: the rows the fill pinned (attrs._explicit_row on the
    fill's attrs: the shipped attrs no longer mark a filled insert, which would read as pinned); None reads them
    from ``attrs``. ``input_words``: the edit's input kernel, whose pcs the origins are (_origin_kernel_words); a
    flag whose window the edit left as the input had it ships unjudged (reuse_cache.kept_as_input), and a flag is
    the person's when its word differs from that input's. None judges every flag, and compares with
    ``pre_edit``, the current bin."""
    if pinned is None:
        pinned = frozenset(i for i, (o, a) in enumerate(zip(origins, attrs)) if _attrs._explicit_row(o, a))
    base = pre_edit if input_words is None else input_words
    source = _origin_rows(origins, base)

    def cannot_clear(d):
        if _attrs._attrs_raw_word(attrs[d.row]) is not None:
            return "a RAW= row, whose word ships exactly as written"
        if d.row in pinned:
            return "a pinned row, whose word ships as written"
        return None

    def hand_written(d):
        # the person's flag: a row they inserted, or one whose text (its .reuse marks included) they changed
        src = source[d.row]
        return src is None or (words[d.row] ^ base[src]) & ~_ctrl.SCHED_MASK != 0

    new, note = _reuse.clear_words(words, sm, kernel=kernel, cannot_clear=cannot_clear, hand_written=hand_written,
                                   before=input_words, source=None if input_words is None else source)
    if not new:
        return words, attrs, None
    shipped, attrs = [new.get(i, w) for i, w in enumerate(words)], list(attrs)
    _edits.restamp_anchors(attrs, words, shipped)
    return shipped, attrs, note


def _auto_reuse_rows(words, attrs, origins, base, sched_rows, explicit_rows, sink) -> list[int]:
    """The rows auto_reuse may flag: those the fill took that ask for it, less the rows that must ship as they are,
    whatever a hand-edited listing asks:

      - a row the fill pinned (PIN beside the marker), and a raw word
      - a row of the compiler's that the fill gave back as it is in ``base``, the kernel whose pcs the origins are,
        which the stale-flag check reads too (_clear_stale_reuse). The flags and the hazards around it are excused
        as the compiler's own, and a change there would have them judged
      - every row of the compiler's, or a copy of one (COPYOF), once the fill took a pair of them on its authority
        (``sink``, the fill's waived_sink). The gates of such a pair pass before the .reuse phase. They read the
        compiler's control words (_final_accept_gate) and its texts, .reuse marks included, far outside the pair's
        own window (recheck_waived)"""
    compilers = {i for i, src in enumerate(_origin_rows(origins, base))
                 if src is not None and words[i] == base[src]}
    if any(sink.get(k) for k in ("accepted", "keys", "copy_keys")):
        compilers = {i for i, o in enumerate(origins) if o != "new"} | set(_attrs._copy_of_rows(origins, attrs))
    return [i for i in sched_rows if i not in explicit_rows and i not in compilers
            and _attrs._attrs_raw_word(attrs[i]) is None and _attrs._attrs_have_reuse_auto(attrs[i])]


def _add_auto_reuse(words, attrs, rows, *, sm, kernel):
    """The words that ship with the .reuse flags auto_reuse adds on ``rows`` (reuse_auto.add: the rows that asked,
    filled), their attrs with each changed row's BRTGT anchor restamped as _clear_stale_reuse does, and the note
    naming each flag (None when none is added). _clear_stale_reuse then judges these flags with every other flag
    of the edit."""
    new, note = _reuse_auto.add(words, sm, kernel=kernel, rows=rows, model_words=_raw_sched_view(words, attrs)[0])
    if not new:
        return words, attrs, None
    shipped, attrs = [new.get(i, w) for i, w in enumerate(words)], list(attrs)
    _edits.restamp_anchors(attrs, words, shipped)
    return shipped, attrs, note


def _reuse_phase(words, origins, attrs, pre_edit, auto_rows, *, pair_gates=None, **check):
    """The .reuse phase of one kernel's plan, on the words that ship, as _set_and_check_reuse (``check``: its other
    arguments) gives them. ``pair_gates(words, attrs=...)`` runs again the gates of the pairs the fill took on the
    compiler's authority (_compiler_pair_gates), which passed before this phase. When auto_reuse's flags make one of
    them refuse, the kernel ships without those flags: the waiver reads texts all over the kernel, so no list of
    rows to leave alone would be safe (_auto_reuse_rows leaves out the compiler's, so this seldom happens)."""
    out = _set_and_check_reuse(words, origins, attrs, pre_edit, auto_rows, **check)
    if auto_rows and pair_gates is not None and out[0] != words:
        try:
            pair_gates(out[0], attrs=out[1])
        except ValueError:
            return _set_and_check_reuse(words, origins, attrs, pre_edit, (), **check)
    return out


def _set_and_check_reuse(words, origins, attrs, pre_edit, auto_rows, *, sm, kernel, pinned, read_input):
    """``(words, attrs, reuse_note, reuse_added, input_words)`` of one kernel whose shipped words are otherwise
    ``words``. auto_reuse (Inline SASS) first sets the flags its two judges keep on ``auto_rows``
    (_add_auto_reuse), also when the fill gave every row the control its placeholder had. Then the check of the reported case
    judges every flag of the edit (_clear_stale_reuse) on each kernel the plan writes: one whose words differ from
    ``pre_edit``, the bin, and one whose words auto_reuse made the bin's again. The second is written too, because
    its source lacked the flags, and the check of the sections an edit leaves (cubin.refuse_connected_reuse) skips
    every written kernel, so without this check a flag of it that reaches a transfer would ship unjudged.
    ``reuse_added`` names the added flags that ship after the check. ``read_input()`` gives the edit's
    input kernel (_origin_kernel_words) and is called only when the check runs; ``input_words`` is None otherwise."""
    reuse_note = reuse_added = input_words = None
    if auto_rows:
        words, attrs, reuse_added = _add_auto_reuse(words, attrs, auto_rows, sm=sm, kernel=kernel)
    if words != pre_edit or reuse_added is not None:
        input_words = read_input()
        words, attrs, reuse_note = _clear_stale_reuse(words, origins, attrs, pre_edit, sm=sm, kernel=kernel,
                                                      pinned=pinned, input_words=input_words)
        if reuse_added is not None:
            reuse_added = _reuse_auto.shipped(reuse_added, words)
    return words, attrs, reuse_note, reuse_added, input_words


def _workspace_kernel_assemble_plan(*args, **kw):
    """Cancel every _PostFill child the plan started, however it ends. The kernel's fills,
    waiver and gates share one scope of whole-kernel analyses (sched.share_scope), which ends
    with the kernel."""
    posts: list = []
    token = _POSTS.set(posts)
    try:
        with _sched.share_scope():
            return _workspace_kernel_assemble_plan_one(*args, **kw)
    finally:
        _POSTS.reset(token)
        for p in posts:
            p.cancel()


def kept_words_asked(asked: bool, *, waive_pristine: bool, waive_floors: bool, accept_pairs: bool,
                     force_unproven: bool, vouch_inserted_windows: bool, sets_reuse: bool) -> bool:
    """Whether an apply-project's fill tries the kept-words record first. ``asked`` is
    apply-project's default for a SASS edit a person or agent writes, which the instrumenters turn off with
    --no-sched-kept-words. An apply-project that arms the pristine waiver, its floors, the accept rule, force
    or the vouch for windows only inserted rows lengthen (ktime's untimed points and the other waiver gates) never asks,
    whoever runs it, because the kept-words record writes none of their notes and runs none of their
    refusals. (A freed row's stall floor is declined by kept_words.declines itself.)
    Nor does a fill with a row that gets .reuse flags afterwards (``sets_reuse``), because the kept-words record
    says that only stalls and waits move. The one in-process caller that asks with the pristine waiver armed is a text edit of one function
    (linked_edit.py), as on main: it passes no waived_sink, and its own checks run after the fill."""
    return asked and not (waive_pristine or waive_floors or accept_pairs or force_unproven
                          or vouch_inserted_windows or sets_reuse)


def _workspace_kernel_assemble_plan_one(
    dump_dir: Path, key: tuple[str, str], cubin: dict, kernel: dict, row: dict[str, object], *,
    force: bool, action: str, strict_defuse: bool = False,
    require_current_source_match: bool = True, sched_tiers: tuple[str, ...] | None = None,
    sched_mode: str = _sched.DEFAULT_SCHED_MODE, sched_prune_stale: bool = False,
    sched_merge_opt: bool = False, sched_vouch_inserted_windows: bool = False,
    sched_waive_pristine: bool = False, sched_waive_pristine_floors: bool = False,
    sched_accept_pristine_pairs: bool = False, sched_force_unproven: bool = False, sched_freed_stall_floor: bool = False,
    sched_kept_words: bool = True,
    sched_inserted_stores_private: bool = False, sched_nop_pad: bool = True,
    sched_allow_fence_reorder: bool = False, timer: _common._PhaseTimer | None = None,
) -> tuple[dict[str, object], dict[str, object] | None]:
    # the steps of the caller's assemble-kernels phase, each its own phase (apply_phases in KernelScope)
    timer = timer or _common._PhaseTimer(False)
    _project._reject_kernel_level_access_to_replaced_cubin(dump_dir, cubin, action=action)
    # an old name (exact_safe, unsafe_measured) runs and reports as its new one
    sched_mode = _sched.canonical_mode(sched_mode, where="--sched-mode")
    bin_rel = PurePosixPath(str(row["bin"]))
    sass_rel = PurePosixPath(str(row["sass"]))
    bin_path = dump_dir.joinpath(*bin_rel.parts)
    sass_path = dump_dir.joinpath(*sass_rel.parts)
    if not sass_path.exists():
        raise ValueError(f"{sass_path}: missing workspace SASS source")
    if not bin_path.exists():
        raise ValueError(f"{bin_path}: missing workspace kernel bin")
    original_sha = str(row["bin_sha256"])
    current_bytes = bin_path.read_bytes()
    current_sha = _tools._sha256_bytes(current_bytes)
    # the whole pre-edit kernel: the fill's reference keeps only its own rows that a run of it
    # reaches
    pre_edit = [int.from_bytes(current_bytes[i:i + 16], "little")
                for i in range(0, len(current_bytes), 16)]
    # the edit's input kernel, whose pcs the origins are (_origin_kernel_words), read once and only when a step
    # needs it
    read_input = functools.cache(functools.partial(_origin_kernel_words, sass_path.parent / "cubin.cubin",
                                                   str(kernel["name"]), current_bytes, current_sha == original_sha))
    if current_sha != original_sha and require_current_source_match and not force:
        raise ValueError(
            f"{bin_path}: current kernel sha256 {current_sha} does not match workspace source "
            f"{original_sha}; apply and re-dump first, or pass --force to overwrite the current bin"
        )
    with timer.phase("assemble-kernels.read"):
        words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(sass_path)
        _workspace._validate_workspace_text_identity(sass_path, source_meta, cubin_dir=key[0], kernel=kernel,
                                                     row=row)
        _changes._validate_text_provenance(origins, attrs, source_meta)
    with timer.phase("assemble-kernels.defuse"):
        defuse_status, defuse_warnings = _defuse._defuse_check_words(
            words, origins, label=str(sass_path), strict=strict_defuse
        )
    sched_rows = [
        idx
        for idx, attr_text in enumerate(attrs)
        if _attrs._attrs_have_sched_pending(attr_text)
    ]
    # a hand reorder of the compiler's rows across a fence is refused unless the caller opts in: no
    # floor or scoreboard gate sees what it changes
    def _also_cut():
        # the exact walk gate below refuses the same edit when its walk is cut: one refusal names both
        if sched_mode != "exact" or _sched.walk_judged_elsewhere():
            return None
        why = _sched.words_walk_truncated(_raw_sched_view(words, attrs)[0],
                                          sm=cubin.get("sm"), label=str(sass_path))
        if not why:
            return None
        from kerneltools.sassedit import edit_gate as _gate
        return _gate.truncated_refusal(why, override=(
            "apply-project takes no override: a text-edit or insert with %s writes it "
            "anyway, marked UNCHECKED" % _gate.ALLOW_HAZARD)).args[0].split("refused: ", 1)[-1]
    with timer.phase("assemble-kernels.reorder-gate"):
        _sched.gate_manual_reorder(
            origins, words, current_bytes, sm=cubin.get("sm"), label=str(sass_path),
            allow=sched_allow_fence_reorder, also=_also_cut)
    baked_sass_text: str | None = None
    sched_tier: str | None = None
    seam_input_words = list(words)
    deferred_seams = any("AUTOSEAM=" in a for a in attrs)
    reference_wait_report: dict = {}
    stale_report: dict = {}
    seam_report: dict | None = None
    accepted_pairs: tuple = ()
    # a region whose seam waits were dropped needs a tier that derives them; with every row hand-pinned
    # no tier runs, so this check sits outside `if sched_rows:` (the sb_scope silicon gate)
    noseam = [idx for idx, a in enumerate(attrs) if _attrs._attrs_have_noseam(a)]
    if noseam and not sched_rows:
        raise ValueError(
            f"{sass_path}: row(s) {noseam} were inserted with the region seam "
            "waits DROPPED (seam_waits=false), but NO row awaits the "
            "scheduler, so no tier runs and nothing can derive the waits "
            "that seam carried. Re-edit with the seam waits kept — a region "
            "whose every row is pinned by hand gains nothing from dropping "
            "them."
        )
    # an all-pinned edit has no SCHED row: a floor-carrying mode runs the ladder anyway with no free row
    # and refuses as it would with one; exact ships the pins with a read-only floor audit instead. A raw
    # word may have stall 0 on any opcode, which the scheduler's encoding rule
    # refuses, so the scheduler sees it with stall 1; stall 0 is restored before the byte gate.
    sched_view, raw_stall0 = _raw_sched_view(words, attrs)
    pinned_edit = not sched_rows and any(_attrs._explicit_row(o, a) for o, a in zip(origins, attrs))
    if pinned_edit and sched_mode == "exact" and not _junction.marked_rows(attrs):
        _audit_pinned(
            sched_view, sm=cubin.get("sm"), label=str(sass_path), origins=origins,
            explicit_rows=frozenset(
                i for i, (o, a) in enumerate(zip(origins, attrs)) if _attrs._explicit_row(o, a)),
            pre_edit_words=pre_edit)
    # the default verifier judged these words: apply-project's verified record needs it for every changed
    # kernel. A dead-run fold's JUNCTION rows are settled on filled words, so a delete runs the fill too
    junctions = bool(_junction.marked_rows(attrs))
    ran_fill = bool(sched_rows or junctions or pinned_edit and sched_mode != "exact")
    post = None  # the gates' child beside the audit (_PostFill)
    auto_reuse_rows: list[int] = []     # the filled rows that asked for their .reuse flags (common.QRC_REUSE_AUTO_ATTR)
    pair_gates = None                   # the fill's gates on the pairs it took on the compiler's authority
    if ran_fill:
        # unmarked origin=new rows and PIN rows stay pinned in every tier (attrs._explicit_row; the
        # delete fold's junction.rederived_indices reads the same rule)
        explicit_rows = frozenset(
            idx for idx, (origin, attr_text) in enumerate(zip(origins, attrs))
            if _attrs._explicit_row(origin, attr_text))
        # dropped seam waits are safe only under a tier that regenerates barriers kernel-wide;
        # minimal-pin does not
        if noseam:
            slice_ = sched_tiers if sched_tiers is not None else _sched.SCHED_LADDER_TIERS
            if "minimal-pin" in slice_:
                raise ValueError(
                    f"{sass_path}: row(s) {noseam} were inserted with the "
                    "region seam waits DROPPED (seam_waits=false), which only "
                    "a tier that regenerates barriers kernel-wide can make "
                    "safe — but the ladder may run minimal-pin "
                    f"({', '.join(slice_)}), which cannot. Pass "
                    "--sched-min-tier barrier-realloc (or deeper), or re-edit "
                    "with the seam waits kept."
                )
        reference_words = ([int.from_bytes(current_bytes[i:i + 16], "little")
                            for i in range(0, len(current_bytes), 16)]
                           if deferred_seams else None)
        # the fill's O6 reference: rows that keep the compiler's word. The verified record (apply.py
        # unverified_why) needs each to be the pre-edit word, up to what cannot shorten a window or a
        # stall that no reference window holds (_keeps_compiler_spacing's successor_gone)
        cur = [int.from_bytes(current_bytes[i:i + 16], "little")
               for i in range(0, len(current_bytes), 16)]
        # the pre-edit words the pristine waiver reads, when it is armed; the read-only audits judge the
        # shipped words on the same terms
        pristine_for_audit = cur if (sched_waive_pristine or sched_waive_pristine_floors) else None
        freed = set(sched_rows)

        gap_after = _gap_rows(words, origins, cur, _text._decode_words, skip=freed | explicit_rows)
        retargeted = _retargeted_rows(words, origins, cur, _text._decode_words)
        ref_intact = all(
            a is not None and a % 16 == 0 and a // 16 < len(cur)
            and _keeps_compiler_spacing(cur[a // 16], w, successor_gone=a in gap_after,
                                        retargeted=a in retargeted)
            for i, (o, w) in enumerate(zip(origins, words))
            if o != "new" and i not in freed and i not in explicit_rows
            for a in (_project._parse_map_uint(o, 32),))
        # a changed row that differs from the compiler's only in modifiers (a cache hint) keeps the
        # compiler's word, verified
        seed_rows = _sched.modifier_only_rows(
            words, origins, sched_rows,
            [int.from_bytes(current_bytes[i:i + 16], "little")
             for i in range(0, len(current_bytes), 16)])
        # NOP pads (noppad.py): a floor the free rows between two rows cannot hold (dependent HMMAs
        # need 29 cycles, a row holds 15) gets NOP rows before its consumer, as ptxas does, and the fill
        # runs again. A refusal the pads cannot lift is the edit's own refusal. The cubin's jump tables
        # feed the scheduler's CFG (sass_sched.cfg.jump_table_landings).
        jt_records = _cubin_jump_tables(sass_path.parent / "cubin.cubin", str(kernel["name"]), [])
        jt_offset = _cubin_copy_offset(sass_path.parent / "cubin.cubin", str(kernel["name"]))
        # the reference's own tables (sass_sched vouch.reference_landings): the dump's records describe the
        # pre-edit words only when those are the dump's own kernel, read from the cubin itself (an apply restamps
        # bin_sha256, and a forced one is over another bin)
        jt_reference = jt_records if _origin_kernel_words(
            sass_path.parent / "cubin.cubin", str(kernel["name"]), current_bytes, False) == pre_edit else None
        nop_pads: list[int] = []
        pad_windows: list[dict] = []
        # the pairs the pristine waiver took, rechecked on the words that ship (a later pass may change a
        # window)
        waived_sink: dict = {}
        fill_outcome: dict = {}
        first_refusal = None
        first_fact = None
        exact_audit = None
        n_raised = _fact_list_len("sched_raised")
        n_restalled = _fact_list_len("sched_restalled")
        n_seed = _fact_list_len("sched_seed_kept")
        n_law_kept = _fact_list_len("sched_law_kept")
        n_accepted = _fact_list_len("sched_accepted")
        n_forced = _fact_list_len("sched_forced")
        rounds = 0
        junction_reports: list[dict] = []
        while True:
            # Padding can move every pin. Resolve the indices from this round's attributes.
            stall_exact_rows = frozenset(i for i in sched_rows if _attrs._attrs_have_pin_stall(attrs[i]))
            bar_exact_rows = frozenset(i for i in sched_rows if _attrs._attrs_have_pin_bar(attrs[i]))
            yield_prefs = {
                idx: pref
                for idx in sched_rows
                if idx not in stall_exact_rows and (pref := _attrs._attrs_yield_pref(attrs[idx])) is not None
            }
            sink: dict = {}
            # only this round's waived pairs count: a round the NOP pads replace is not the outcome
            waived_sink.clear()
            fill_outcome = {}
            # the dual copy's map (COPYOF): the waiver judges copy rows on the copy image; read each
            # round, as pads move rows
            copy_of = _attrs._copy_of_rows(origins, attrs)
            try:
                with timer.phase("assemble-kernels.fill"), \
                        _sched.reference_jump_table_landings(jt_reference, pre_edit), \
                        _sched.jump_table_landings(
                            _sched.landings_by_addr(jt_records, origins, sched_view, cur,
                                                    sm=cubin.get("sm"),
                                                    copy_table_offset=jt_offset),
                            sched_view):
                    filled, sched_tier = _sched.reschedule_pending_rows(
                        sched_view,
                        sched_rows,
                        sm=cubin.get("sm"),
                        label=str(sass_path),
                        explicit_rows=explicit_rows,
                        origins=origins,
                        tiers=sched_tiers,
                        mode=sched_mode,
                        yield_prefs=yield_prefs,
                        reference_words=reference_words,
                        pre_edit_words=pre_edit,
                        wait_report=reference_wait_report,
                        prune_stale=sched_prune_stale,
                        stale_report=stale_report,
                        merge_opt=sched_merge_opt,
                        inserted_windows=sched_vouch_inserted_windows,
                        pristine_words=(cur if (sched_waive_pristine or
                                                sched_waive_pristine_floors)
                                        else None),
                        waive_floors=sched_waive_pristine_floors,
                        accept_pairs=sched_accept_pristine_pairs, force_unproven=sched_force_unproven, freed_stall_floor=sched_freed_stall_floor,
                        kept_words=kept_words_asked(
                            sched_kept_words, waive_pristine=sched_waive_pristine,
                            waive_floors=sched_waive_pristine_floors,
                            accept_pairs=sched_accept_pristine_pairs, force_unproven=sched_force_unproven,
                            vouch_inserted_windows=sched_vouch_inserted_windows,
                            sets_reuse=any(_attrs._attrs_have_reuse_auto(attrs[i]) for i in sched_rows)),
                        inserted_stores_private=sched_inserted_stores_private,
                        waived_sink=waived_sink,
                        refusal_sink=sink,
                        seed_rows=seed_rows if not nop_pads else frozenset(),
                        copy_of=copy_of or None,
                        outcome=fill_outcome,
                        **(dict(stall_exact=stall_exact_rows) if stall_exact_rows else {}),
                        **(dict(bar_exact=bar_exact_rows) if bar_exact_rows else {}),
                    )
            except ValueError as exc:
                if not sched_nop_pad or getattr(exc, "kind", None) != "sched":
                    raise
                if first_refusal is None:
                    first_refusal = exc
                    first_fact = _session.note_drop("sched_refusal")
                records = (sink.get("record") or {}).get("infeasibilities")
                plan_ = (_noppad.pad_plan(
                    records, texts=_text._decode_words(sched_view), origins=origins,
                    attrs=attrs, free=sched_rows, explicit=explicit_rows,
                    junctions=_junction.marked_rows(attrs))
                    if rounds < _noppad.MAX_ROUNDS else {})
                if not plan_:
                    _session.note_drop("sched_refusal")
                    if first_fact is not None:
                        _session.note("sched_refusal", first_fact)
                    if exc is not first_refusal and _sched.is_budget_refusal(exc):
                        # the first round's refusal is the answer, and the padded retry's cause is told
                        first_refusal.args = (f"{first_refusal} The retry with NOP pads stopped at the "
                                              "stall repair's walk budget (repair_walk_budget).",)
                    raise first_refusal
            else:
                # each dead-run junction takes its stall on the filled words, before any gate judges them;
                # ``attrs`` keeps the marks for a padded round, which settles again
                ship_attrs = list(attrs)
                with timer.phase("assemble-kernels.settle"):
                    junction_reports = _settle_junctions(
                        filled, ship_attrs, origins, cur, sm=cubin.get("sm"), mode=sched_mode,
                        jt_records=jt_records, jt_offset=jt_offset)
                if sched_mode != "exact":
                    break
                # exact has no floor layer: the read-only nvidia_mimicry audit judges every exact fill,
                # and its findings mark the build unless pads lift them
                if post is not None:
                    post.cancel()
                post = None
                if not _has_nonzero_autoseam(attrs):
                    post = _PostFill(lambda filled=filled, keys=list(
                            waived_sink.get("keys") or ()), copy_keys=list(
                            waived_sink.get("copy_keys") or ()): _post_fill_gates(
                        filled, list(raw_stall0), list(ship_attrs), list(sched_rows), keys,
                        list(origins), cur, sm=cubin.get("sm"), label=str(sass_path),
                        sass_path=sass_path, kernel_name=str(kernel["name"]),
                        current_bytes=current_bytes,
                        source_is_current=current_sha == original_sha,
                        ran_fill=ran_fill, sched_mode=sched_mode,
                        copy_keys=copy_keys, stores_private=sched_inserted_stores_private),
                        len(filled))
                    # the apply's oracle-gate pass on the bytes these words make if the audit asks for no
                    # pads, run beside the audit (gate_prewarm.py; a no-op unless this apply opened it)
                    _gate_prewarm.offer(key, lambda f=list(filled), r=list(raw_stall0), a=list(ship_attrs),
                                        s=list(sched_rows), o=list(origins),
                                        m=None if source_meta is None else dict(source_meta):
                                        shipped_files(f, r, a, s, o, m),
                                        bin_path)
                # the audit judges the words on the terms they were made under: with the waiver armed, a
                # record the waiver itself would take (asked with the fill's own inputs) is not a change
                with timer.phase("assemble-kernels.audit"):
                    exact_audit = _sched.exact_floor_audit(
                        filled, sm=cubin.get("sm"), label=str(sass_path), origins=origins,
                        explicit_rows=_audit_explicit_rows(origins, attrs, sched_rows),
                        pristine_words=pristine_for_audit, copy_of=copy_of or None,
                        waive_floors=sched_waive_pristine_floors,
                        stores_private=sched_inserted_stores_private,
                        free_rows=frozenset(sched_rows), pre_edit_words=pre_edit)
                # pad an audit record only where the fill ran out of room: elsewhere exact met its floor
                plan_ = (_noppad.pad_plan(
                    (exact_audit or {}).get("infeasibilities"),
                    texts=_text._decode_words(sched_view), origins=origins,
                    attrs=attrs, free=sched_rows, explicit=explicit_rows,
                    stalls=[_asm._control_from_word(w)["stall"] for w in filled],
                    junctions=_junction.marked_rows(attrs))
                    if sched_nop_pad and exact_audit
                    and rounds < _noppad.MAX_ROUNDS else {})
                if not plan_:
                    break
            rounds += 1
            # what force shipped in the round the pads replace did not ship: its sched-forced line is
            # withdrawn for a reader of the lines (ktime's restore lets through only what ships)
            if fill_outcome.get("forced"):
                _session.emit("sched-forced-dropped: " + json.dumps(fill_outcome["forced"],
                                                                    sort_keys=True))
            _fact_list_truncate("sched_forced", n_forced)
            _fact_list_truncate("sched_raised", n_raised)
            _fact_list_truncate("sched_restalled", n_restalled)
            _fact_list_truncate("sched_law_kept", n_law_kept)
            _fact_list_truncate("sched_accepted", n_accepted)
            # a padded round runs without seeds: an earlier round's kept seeds are not what ships
            _fact_list_truncate("sched_seed_kept", n_seed)
            # rows move: the earlier pads and the raw stall-0 rows with them
            shift = _noppad.shift_of(plan_, len(words))
            raw_stall0 = [shift[i] for i in raw_stall0]
            moved = [shift[p] for p in nop_pads]
            for slot in plan_.values():
                pad_windows.extend(slot["windows"])
            added = _noppad.insert_pads(
                plan_, words=words, origins=origins, attrs=attrs,
                parallel=(seam_input_words,),
                nop_word=_asm._assemble_sass_word_quiet("NOP", control=None),
                texts=_text._decode_words(words))
            nop_pads = sorted(moved + added)
            sched_rows = [idx for idx, attr_text in enumerate(attrs)
                          if _attrs._attrs_have_sched_pending(attr_text)]
            explicit_rows = frozenset(
                idx for idx, (origin, attr_text) in enumerate(zip(origins, attrs))
                if _attrs._explicit_row(origin, attr_text))
            sched_view, _shown = _raw_sched_view(words, attrs)
        if sched_mode == "exact":
            # the audit's rows in the edit's own layout (inline SASS maps them to source lines)
            _keep_audit(_noppad.to_edit_layout(exact_audit, nop_pads))
            # and as a line for a subprocess caller (SASS Trace ships its probe copy in exact); a
            # failed audit says so too, never a missing line
            if exact_audit and (exact_audit.get("infeasibilities") or exact_audit.get("error")):
                # with the count of findings the mixed mode's labeller calls the input's own, so a person
                # can tell ptxas's own findings from the edit's. The origins are pcs of the dump's
                # own cubin, not of the current bin after an earlier round or under --force, and a raw
                # stall-0 row ships stall 0 (_shipped_rows), not the stall 1 the audit judged
                with timer.phase("assemble-kernels.audit-line"):
                    source = _origin_kernel_words(sass_path.parent / "cubin.cubin", str(kernel["name"]),
                                                  current_bytes, current_sha == original_sha)
                    _session.emit(_noppad.audit_line(
                        kernel["name"], exact_audit,
                        None if source is None else _sched.audit_owner(
                            filled, origins, source, sm=cubin.get("sm"), later_rows=frozenset(raw_stall0))))
        if junction_reports:
            # a settled compiler row keeps the compiler's word but its stall, which may be shorter: a stall
            # settle changed passed its whole-function check, which no reference vouches for, and one it
            # left is the fill's own (_settle_junctions)
            settled = {r["row"] for r in junction_reports}
            retargeted = _retargeted_rows(filled, origins, cur, _text._decode_words, rows=settled)
            ref_intact = ref_intact and all(
                a is not None and a % 16 == 0 and a // 16 < len(cur)
                and _keeps_compiler_spacing(cur[a // 16], filled[j], successor_gone=True,
                                            retargeted=a in retargeted)
                for j in sorted(settled) if origins[j] != "new"
                for a in (_project._parse_map_uint(origins[j], 32),))
            for r in junction_reports:
                _session.note_append("junctions", dict(r, kernel=kernel["name"], label=str(sass_path),
                                                       origin=origins[r["row"]]))
        # a compiler row the fill gave back as the input has it gains no flag: the stale-flag check reads the same
        # input (_reuse_phase), the bin only when the input cannot be read
        base = read_input() if any(_attrs._attrs_have_reuse_auto(ship_attrs[i]) for i in sched_rows) else None
        auto_reuse_rows = _auto_reuse_rows(filled, ship_attrs, origins, pre_edit if base is None else base,
                                           sched_rows, explicit_rows, waived_sink)
        # raw words shown with stall 1 get their stall 0 back (the byte gate refuses any other change),
        # and the filled rows lose their scheduler markers: shipped_files predicts the apply from the same
        words, attrs = _shipped_rows(filled, raw_stall0, ship_attrs, sched_rows)
        # callers read the same facts from the session record, never this text
        sched_line = (
            f"scheduled {len(sched_rows)} pending row(s) via sass_sched ({sched_tier}) "
            f"mode={sched_mode} "
            f"ladder={'full' if sched_tiers is None else '..'.join((sched_tiers[0], sched_tiers[-1])) if len(sched_tiers) > 1 else sched_tiers[0]}"
            + (f" stale-pruned={len(stale_report.get('pruned', ()))}"
               if sched_prune_stale else "")
            + (f" nop-pads={len(nop_pads)}" if nop_pads else "")
        )
        _session.note_append("sched", {"rows": len(sched_rows), "tier": sched_tier,
                                       "mode": sched_mode, "label": str(sass_path),
                                       "narration": sched_line,
                                       "nop_pads": len(nop_pads),
                                       # the minimal-pin words that ship are the additive tier's
                                       "additive": bool(fill_outcome.get("additive"))})
        if fill_outcome.get("record_path"):
            # which record ran: the kept-words path, or the full record and why. It reaches the
            # edit's reply (sched.edit_report), so it names the kernel and not the workspace's temporary path
            _session.note_append("sched_record_path", dict(fill_outcome["record_path"], kernel=kernel["name"]))
        if nop_pads:
            # the rows the fill added, in the shipped layout, and the floor records that needed
            # them
            _session.note_append("sched_nop_pads", {
                "label": str(sass_path), "kernel": kernel["name"],
                "rows": list(nop_pads), "windows": pad_windows})
            _session.emit("added %d NOP row(s) at %s: a floor longer than the rows "
                  "between its producer and consumer can hold, padded as ptxas "
                  "does" % (len(nop_pads), ", ".join(
                      "row %d" % r for r in nop_pads[:8])
                      + (" ..." if len(nop_pads) > 8 else "")))
            # machine-readable: SASS Trace's copy accounts for each row of the program
            _session.emit(_noppad.report_line(kernel["name"], nop_pads))
        _session.emit(sched_line)
        if deferred_seams:
            seam_report = _optimize_recipe_seams(
                words, attrs, sm=cubin.get("sm"),
                cubin_path=dump_dir / key[0] / "cubin.cubin", kernel=kernel["name"],
                input_words=seam_input_words, stall_exact=stall_exact_rows)
        if sched_mode in _sched.BELOW_CONTRACT_MODES:
            # the scheduler's view (a raw stall-0 word read as stall 1)
            _label_below_contract(_raw_sched_view(words, attrs)[0], cubin.get("sm"),
                                  str(sass_path), kernel["name"], origins,
                                  _audit_explicit_rows(origins, attrs, sched_rows), sched_mode,
                                  pristine_words=pristine_for_audit,
                                  copy_of=_attrs._copy_of_rows(origins, attrs) or None,
                                  waive_floors=sched_waive_pristine_floors,
                                  stores_private=sched_inserted_stores_private,
                                  free_rows=frozenset(sched_rows), pre_edit_words=pre_edit)
        # recheck every pair the pristine waiver took on these words: raw stall-0 rows, yield preferences
        # and restored or optimized waits all came after it; copy twins are judged on the copy image
        pair_gates = functools.partial(
            _compiler_pair_gates, origins=origins, pristine=cur, sink=waived_sink, sm=cubin.get("sm"),
            label=str(sass_path), jt_records=jt_records, jt_offset=jt_offset,
            stores_private=sched_inserted_stores_private, post=post)
        with timer.phase("assemble-kernels.final-gates"):
            pair_gates(words, attrs=attrs)
            if waived_sink.get("accepted"):
                accepted_pairs = tuple(map(tuple, waived_sink.get("accepted_pairs") or ()))
    elif deferred_seams:
        seam_report = _optimize_recipe_seams(
            words, attrs, sm=cubin.get("sm"),
            cubin_path=dump_dir / key[0] / "cubin.cubin", kernel=kernel["name"])
    # no .reuse flag ships that a later read could hit with a stale value (reuse_cache.py). It runs on
    # the words that ship, after the final gates and before the bake, so the .sass.jsonl and the bin stay
    # identical. A kernel the plan leaves as it was keeps its words, and a flag whose window the edit left as the
    # input had it keeps its word too. The input is the walk gate's below, read once. The note is recorded only
    # once the words pass the last gate.
    reuse_note = None
    reuse_added = None
    input_words = None
    if auto_reuse_rows or words != pre_edit:
        with timer.phase("assemble-kernels.reuse-check"):
            words, attrs, reuse_note, reuse_added, input_words = _reuse_phase(
                words, origins, attrs, pre_edit, auto_reuse_rows, sm=cubin.get("sm"), kernel=str(kernel["name"]),
                pinned=explicit_rows if ran_fill else None, pair_gates=pair_gates, read_input=read_input)
    if ran_fill or deferred_seams or reuse_note is not None:
        # bake the filled words (markers cleared) into the workspace source so the bin and the
        # .sass.jsonl stay bit-identical for the next edit round, keeping label/CFG provenance. The
        # bake needs only whether the source has labels, so its rows' JSON is not parsed again
        with timer.phase("assemble-kernels.bake"):
            labels = _jsonl._read_qrc_jsonl(sass_path, need_instructions=False)[1]
            baked_sass_text = _jsonl._build_program_text(
                words, origins, attrs, labels=bool(labels), source_meta=source_meta)
    if seam_report is not None:
        _session.note_append('sched_seams', dict(seam_report, kernel=kernel['name']))
    # raw words (INLINE_SASS_RAW.md): this is the R7 gate; no earlier pass is meant to touch a raw word
    for i, want in raw_word_gate(words, attrs, label=str(sass_path)):
        _session.note_append("raw_rows", {"kernel": kernel["name"], "index": i, "word": f"{want:032x}"})
    # the encode step of every project edit (text-edit, a recipe, apply-project). No word ships
    # with a stall of 12 or more and yield 1, raw words included: INLINE_SASS_RAW.md §0a keeps that
    # encoding rule for raw words, and rawword.py refuses such a word before it gets here
    with timer.phase("assemble-kernels.encode"):
        _cubin.refuse_unencodable_yield(enumerate(words), label=str(sass_path))
        new_bytes, map_text = _bin_and_map(words, origins, attrs, source_meta)
    if _jtcopy.has_markers(attrs):
        # the jtcopy lines come from the rows' markers: judge the final rows here too, as a
        # hand-edited .sass.jsonl reaches this writer without the recipe
        _jtcopy.check_program(origins, attrs, words,
                              (dump_dir / key[0] / "cubin.cubin").read_bytes(),
                              str(kernel["name"]), label=str(sass_path))
    changed = new_bytes != current_bytes
    map_path = bin_path.with_suffix(".map")
    exit_summary = _workspace._exit_metadata_summary(
        dump_dir / key[0] / "cubin.cubin",
        kernel["name"],
        origins,
        attrs,
        # every EXIT, a raw EXIT word's too:
        # a new one carries attrs EXIT, as inline SASS marks a raw EXIT
        _workspace._decoded_exit_pcs(words),
    )
    if not exit_summary["exit_metadata_matches_instructions"]:
        raise ValueError(_workspace._exit_mismatch_refusal(key[1], origins, exit_summary))
    report = {
        "id": f"{key[0]}:{key[1]}",
        "cubin_dir": key[0],
        "kernel": key[1],
        "sass": str(sass_rel),
        "bin": str(bin_rel),
        "map": str(PurePosixPath(key[0]) / map_path.name),
        "instruction_count": len(words),
        "changed": changed,
        "current_sha256": current_sha,
        "assembled_sha256": _tools._sha256_bytes(new_bytes),
        "size_delta": len(new_bytes) - len(current_bytes),
        "scheduled_instruction_count": len(sched_rows),
        "sched_tier": sched_tier if sched_rows else None,
        "sched_mode": sched_mode if sched_rows else None,
        # the default verifier judged the words that ship: nvidia_mimicry's fill, or exact's fill with a
        # clean read-only audit and no seam change after it
        "schedule_checked": (_sched.VERIFIED_MODE if ran_fill and ref_intact and (
            sched_mode == _sched.VERIFIED_MODE or sched_mode == "exact" and not exact_audit
            and not (seam_report or {}).get("changes"))
            and not any(_attrs._attrs_raw_word(a) is not None for a in attrs) else None),
        **({"reference_wait_preservation": reference_wait_report} if reference_wait_report else {}),
        # the opt-in stale prune: the wait bits it dropped, and a tier it had to retry without it
        **({"sched_stale_prune": stale_report} if sched_prune_stale and sched_rows else {}),
        **({"seam_wait_optimization": seam_report} if seam_report is not None else {}),
        "sched_max_tier": (None if sched_tiers is None else sched_tiers[-1]) if sched_rows else None,
        # the shallow end too: --sched-min-tier can skip minimal-pin
        "sched_min_tier": (None if sched_tiers is None else sched_tiers[0]) if sched_rows else None,
        "defuse_check": defuse_status,
        "defuse_warning_count": len(defuse_warnings),
        "defuse_warnings": [str(item["msg"]) for item in defuse_warnings],
        **exit_summary,
        # the bin stays, but the .reuse clear rewrites the source (a person put back a flag the last round
        # cleared), so the kernel still needs its write. The same holds when auto_reuse set again the flags the
        # bin already ships, on rows a recipe wrote without them
        **({"reuse_source_rewrite": True}
           if (reuse_note is not None or reuse_added is not None) and not changed else {}),
    }
    if changed:
        # every changed plan, in every mode (a pinned edit, a fill, a replaced row or a deletion), on the
        # words that ship: a cut walk refuses in exact, a hazard the input did not carry in every mode
        #
        with timer.phase("assemble-kernels.walk-gate"):
            if input_words is None:
                input_words = _origin_kernel_words(sass_path.parent / "cubin.cubin",
                                                   str(kernel["name"]), current_bytes,
                                                   current_sha == original_sha)
            # a fill read the jump tables already, from the same dump cubin, which a plan never writes
            if not ran_fill:
                jt_records = _cubin_jump_tables(sass_path.parent / "cubin.cubin", str(kernel["name"]), [])
                jt_offset = _cubin_copy_offset(sass_path.parent / "cubin.cubin", str(kernel["name"]))
            _final_walk_gate(
                words, origins, attrs, input_words, sm=cubin.get("sm"), label=str(sass_path),
                ran_fill=ran_fill, sched_mode=sched_mode, jt_records=jt_records,
                jt_offset=jt_offset, post=post, accepted_pairs=accepted_pairs)
    if post is not None:
        post.cancel()
    pending = None
    # a clear that made the words equal the bin again (a person put back a flag the last round cleared) still
    # rewrites the .sass.jsonl, which would otherwise keep the flag the bin does not ship. The note rides on the
    # pending write, and the caller records it once its last gate that can refuse has passed (record_reuse_notes)
    if changed or reuse_note is not None or reuse_added is not None:
        pending = {"bin_path": bin_path, "map_path": map_path, "bin": new_bytes, "map": map_text,
                   "reuse_note": reuse_note, "reuse_added": reuse_added, "origins": list(origins)}
        if baked_sass_text is not None:
            pending["sass_path"] = sass_path
            pending["sass"] = baked_sass_text
    return report, pending


def _workspace_assemble_plan(
    dump_dir: Path, *, force: bool, action: str = "assemble-all", strict_defuse: bool = False,
    timer: _common._PhaseTimer | None = None, sched_tiers: tuple[str, ...] | None = None,
    sched_mode: str = _sched.DEFAULT_SCHED_MODE,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    timer = timer or _common._PhaseTimer(False)
    with timer.phase(f"{action}.human-view-check"):
        _status._reject_workspace_human_view_conflicts(dump_dir, action=action)
    with timer.phase(f"{action}.load-manifests"):
        manifest = _project._load_dump_manifest(dump_dir)
        workspace = _workspace._load_workspace_manifest(dump_dir)
    with timer.phase(f"{action}.manifest-input-check"):
        _project._validate_manifest_input_current(dump_dir)
    with timer.phase(f"{action}.existing-change-report"):
        existing_changes = _changes._dump_change_report(dump_dir)
    if existing_changes["rows"] and not force:
        changed_cubins = ",".join(str(item) for item in existing_changes["changed_cubins"]) or "-"
        changed_kernels = ",".join(str(item) for item in existing_changes["changed_kernels"]) or "-"
        raise ValueError(
            f"{dump_dir}: refusing to assemble workspace with existing dump changes; "
            f"changed cubins={changed_cubins}, changed kernels={changed_kernels}. "
            "Apply and re-dump first, or pass --force to overwrite from workspace sources."
        )
    manifest_by_key, workspace_by_key = _workspace._matched_workspace_keys(dump_dir, manifest, workspace)

    with timer.phase(f"{action}.assemble-kernels"):
        return _assemble_workspace_rows(
            dump_dir, manifest_by_key, workspace_by_key, force=force,
            action=action, strict_defuse=strict_defuse,
            sched_tiers=sched_tiers, sched_mode=sched_mode, timer=timer)


def _rows_to_fill(dump_dir: Path, row: dict) -> int:
    """The kernel's row count when its workspace text has a row awaiting the scheduler, else 0 (a
    kernel with nothing to fill never plans ahead)."""
    try:
        sass = dump_dir.joinpath(*PurePosixPath(str(row["sass"])).parts).read_bytes()
        if _common.QRC_SCHED_PENDING_ATTR.encode() not in sass:
            return 0
        return dump_dir.joinpath(*PurePosixPath(str(row["bin"])).parts).stat().st_size // 16
    except (OSError, KeyError, TypeError, ValueError):
        return 0


def _assemble_workspace_rows(dump_dir, manifest_by_key, workspace_by_key, *,
                             force, action, selected=None, require_changed=False,
                             **schedule):
    """Plan every selected kernel before publishing any file; assemble-all selects every source,
    apply-project those whose status needs assembly. The next kernel's fills are planned ahead in a
    forked child, started at this kernel's first fill (sched.plan_ahead), and every kernel is still
    planned here in order."""
    rows, pending = [], []
    keys = [key for key in sorted(workspace_by_key) if selected is None or key in selected]
    # the gate's pass runs early only beside the last kernel's audit, over every kernel's files
    _gate_prewarm.kernels(keys)

    def plan(key):
        cubin, kernel = manifest_by_key[key]
        return _workspace_kernel_assemble_plan(
            dump_dir, key, cubin, kernel, workspace_by_key[key],
            force=force, action=action, **schedule)

    ahead: dict = {}
    # each kernel's plan starts in this context, so a child plans its kernel in it too, not in the
    # context of the kernel whose first fill forks it (that kernel's landings, scopes and posts)
    ctx = contextvars.copy_context()

    def start_after(i):
        sm = manifest_by_key[keys[i]][0].get("sm")
        for later in keys[i + 1:i + 1 + _sched.AHEAD_MAX]:
            if later in ahead:
                continue
            rows_ = _rows_to_fill(dump_dir, workspace_by_key[later])
            # only a kernel this process's loaded engine fills: another arch would load its own
            same = manifest_by_key[later][0].get("sm") == sm
            ahead[later] = (_sched.plan_ahead(lambda k=later: plan(k), rows_, ctx=ctx)
                            if rows_ and same else None)

    planned = {}
    try:
        for i, key in enumerate(keys):
            with _sched.fills_ahead(ahead.get(key), start=lambda i=i: start_after(i)):
                report, item = plan(key)
            ahead[key] = None
            # a kernel whose bin stays but whose source the .reuse check rewrites still needed assembly, so it is
            # no stale status
            if require_changed and not report.get("changed") and not report.get("reuse_source_rewrite"):
                kernel_id = f"{key[0]}:{key[1]}"
                raise ValueError(
                    f"{dump_dir}: project status for {kernel_id} was stale; source no longer needs assembly")
            rows.append(report)
            if item is not None:
                planned[key] = item
                pending.append(item)
                _gate_prewarm.planned(item)
    finally:
        for box in ahead.values():
            if box is not None:
                box.close()
    _refuse_connected_reuse(dump_dir, manifest_by_key, workspace_by_key, planned)
    return {
        "dump_dir": str(dump_dir), "assembled_kernel_count": len(rows),
        "changed_kernel_count": len(pending),
        "changed_kernels": [row["id"] for row in rows if row["changed"] or row.get("reuse_source_rewrite")],
        "rows": rows,
    }, pending


def _refuse_connected_reuse(dump_dir, manifest_by_key, workspace_by_key, planned) -> None:
    """The stale .reuse rule across .text sections (cubin.refuse_connected_reuse), once every kernel is planned and before any file
    is written. Each section the apply changes was cleared by its own plan, which judges every flag whose window
    its edit touched, so a workspace that edits several sections clears each one in its own plan. In each cubin
    the apply changes, a section it leaves as it is must then hold no flag the rule would clear when one launch
    may run it with a changed section; one that does refuses the whole apply. ``planned``: {key: pending item} of
    each kernel whose bin or source the apply rewrites. An unchanged kernel's words are its current workspace bin.
    The joins read the original cubin.cubin's relocations by section (cubin.code_addresses), and a row's own
    relocations by its origin, so a resized kernel, whose rows sit elsewhere than the original's, joins as the
    original does. Each row's origin names the input row whose relocations it keeps, as cuda-edit's provenance
    rewrite moves each relocation with its row's origin, so only a transfer an edit wrote leads everywhere: the
    item's ``origins`` for a planned kernel, and for an unchanged kernel's workspace bin the origins of the apply
    that wrote it, in the bin's .map (_map_rows), read whenever there is one, as a bin that deleted and reinserted
    a row ships the input's words without that row's relocations; equal words at equal rows only when there is
    no .map."""
    def words_of(data):
        return [int.from_bytes(data[i:i + 16], "little") for i in range(0, len(data), 16)]
    by_dir: dict = {}
    for (cubin_dir, name), item in planned.items():
        by_dir.setdefault(cubin_dir, {})[name] = (words_of(bytes(item["bin"])), item.get("origins"))
    for cubin_dir, kernels in sorted(by_dir.items()):
        data = (Path(dump_dir) / cubin_dir / "cubin.cubin").read_bytes()
        ct = _cubin.CubinText(data)

        def input_words(name, ct=ct):
            return [int.from_bytes(e, "little") for _i, _o, e in ct.instructions(name)]

        def shipped(name, cubin_dir=cubin_dir, input_words=input_words):
            row = workspace_by_key.get((cubin_dir, name))
            if row is None:
                return None
            bin_path = dump_dir.joinpath(*PurePosixPath(str(row["bin"])).parts)
            words = words_of(bin_path.read_bytes())
            return words, _map_rows(bin_path.with_suffix(".map"), words, input_words(name))
        changed = {name: words for name, (words, _o) in kernels.items()}
        origins = {name: _origin_rows(o, input_words(name)) for name, (_w, o) in kernels.items() if o is not None}
        sm = manifest_by_key[(cubin_dir, next(iter(changed)))][0].get("sm")
        _cubin.refuse_connected_reuse(data, changed, sm, shipped, origins)


def _map_rows(map_path: Path, words: list[int], input_words: list[int]) -> list[int | None] | None:
    """Each row of the workspace bin ``words``: its input row in ``input_words`` as the bin's .map at
    ``map_path`` names it (the origins of the apply that wrote the bin), None for a new row. None when there is
    no .map, so the caller matches rows by place; a .map that cannot be read or does not fit the bin names no
    row's origin, on the safe side."""
    if not map_path.exists():
        return None
    try:
        remap = _changes._parse_map_remap(map_path, 16 * len(words), 16 * len(input_words))
    except (OSError, ValueError):
        return [None] * len(words)
    rows: list[int | None] = [None] * len(words)
    for origin, pc in remap.items():
        rows[pc // 16] = origin // 16
    return rows


_WORKSPACE_VERIFY_IR_FIELDS = (
    "cubin_dir", "kernel", "sass", "bin", "changed", "size_delta", "instruction_count",
    "current_sha256", "assembled_sha256", "label_count", "edge_count", "labels", "edges",
    "original_offset_lists", "original_offset_list_hex", "expected_offset_lists",
    "expected_offset_list_hex", "original_exit_offsets", "original_exit_offset_hex",
    "expected_exit_offsets", "expected_exit_offset_hex", "instruction_exit_offsets",
    "instruction_exit_offset_hex", "exit_metadata_matches_instructions", "exit_pcs", "exit_pc_hex",
    "new_instruction_count", "new_instruction_pcs", "new_instruction_pc_hex",
    "sched_pending_instruction_count", "moved_instruction_count", "mnemonic_counts",
)


def _workspace_verify_row_from_ir(
    kernel_id: str, ir_row: dict[str, object], *, include_instructions: bool,
) -> dict[str, object]:
    row = {"id": kernel_id, **{field: ir_row[field] for field in _WORKSPACE_VERIFY_IR_FIELDS}}
    row["map"] = str(PurePosixPath(str(ir_row["bin"])).with_suffix(".map"))
    if include_instructions and "instructions" in ir_row:
        row["instructions"] = ir_row["instructions"]
    return row


def _workspace_verify_report(
    dump_dir: Path, *, force: bool, include_instructions: bool,
    timer: _common._PhaseTimer | None = None,
) -> dict[str, object]:
    timer = timer or _common._PhaseTimer(False)
    with timer.phase("verify-workspace.human-view-check"):
        _status._reject_workspace_human_view_conflicts(dump_dir, action="workspace verification")
    with timer.phase("verify-workspace.ir-report"):
        ir_report = _workspace._workspace_ir_report(dump_dir, include_instructions=include_instructions)
    with timer.phase("verify-workspace.existing-change-report"):
        existing_changes = _changes._dump_change_report(dump_dir)
    if existing_changes["rows"] and not force:
        changed_cubins = ",".join(str(item) for item in existing_changes["changed_cubins"]) or "-"
        changed_kernels = ",".join(str(item) for item in existing_changes["changed_kernels"]) or "-"
        raise ValueError(
            f"{dump_dir}: refusing to verify workspace with existing dump changes; "
            f"changed cubins={changed_cubins}, changed kernels={changed_kernels}. "
            "Apply and re-dump first, or pass --force to verify against the current bins."
        )
    ir_rows = ir_report["rows"]
    assert isinstance(ir_rows, list)
    ir_by_id = {str(row["id"]): row for row in ir_rows if isinstance(row, dict)}

    rows: list[dict[str, object]] = []
    with timer.phase("verify-workspace.row-checks"):
        for kernel_id in sorted(ir_by_id):
            ir_row = ir_by_id[kernel_id]
            if not ir_row.get("current_bin_matches_workspace_source") and not force:
                bin_path = dump_dir.joinpath(*PurePosixPath(str(ir_row["bin"])).parts)
                raise ValueError(
                    f"{bin_path}: current kernel sha256 {ir_row['current_sha256']} does not match workspace source "
                    f"{ir_row['workspace_source_sha256']}; apply and re-dump first, "
                    "or pass --force to verify against the current bin"
                )
            if not ir_row.get("exit_metadata_matches_instructions"):
                # the apply's own refusal, from the same rows
                sass_path = dump_dir.joinpath(*PurePosixPath(str(ir_row["sass"])).parts)
                origins = _jsonl._read_text_program_with_meta(sass_path)[1]
                raise ValueError(_workspace._exit_mismatch_refusal(kernel_id.split(":", 1)[-1], origins, ir_row))
            rows.append(_workspace_verify_row_from_ir(kernel_id, ir_row, include_instructions=include_instructions))

    changed = [str(row["id"]) for row in rows if row["changed"]]
    return {
        "format": "qrc-workspace-verify-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": str(dump_dir),
        "force": force,
        "kernel_count": len(rows),
        "changed_kernel_count": len(changed),
        "changed_kernels": changed,
        "instruction_count": sum(int(row["instruction_count"]) for row in rows),
        "edge_count": sum(int(row["edge_count"]) for row in rows),
        "new_instruction_count": sum(int(row["new_instruction_count"]) for row in rows),
        "would_write_kernel_count": len(changed),
        "would_write_kernels": changed,
        "checks": [
            {"name": "manifest-input", "status": "ok"},
            {"name": "workspace-manifest", "status": "ok"},
            {"name": "source-metadata", "status": "ok"},
            {"name": "text-provenance", "status": "ok"}, {"name": "label-targets", "status": "ok"},
            {"name": "assembly", "status": "ok"},
            {"name": "single-pass-ir-assembly", "status": "ok"},
            {"name": "write-boundary", "status": "no-files-written"},
        ],
        "rows": rows,
    }


def _load_workspace_recipe(path: Path) -> dict[str, object]:
    recipe = json.loads(path.read_text())
    if not isinstance(recipe, dict):
        raise ValueError(f"{path}: recipe root must be an object")
    allowed_root = {
        "format", "description", "retarget_branches", "retarget_allow_skips",
        "expect_retargeted_total", "expect_retargeted", "operations",
    }
    unknown_root = sorted(set(recipe) - allowed_root)
    if unknown_root:
        raise ValueError(f"{path}: unknown recipe root field(s) {', '.join(unknown_root)}")
    fmt = recipe.get("format")
    if fmt not in (None, _common.WORKSPACE_RECIPE_FORMAT):
        raise ValueError(f"{path}: unsupported recipe format {fmt!r}")
    ops = recipe.get("operations")
    if not isinstance(ops, list):
        raise ValueError(f"{path}: recipe operations must be a list")
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            raise ValueError(f"{path}: recipe operations[{idx}] must be an object")
        _recipe._validate_recipe_operation_fields(op, idx)
    region_ops = [
        idx for idx, op in enumerate(ops)
        if isinstance(op.get("op"), str)
        and op["op"].replace("-", "_") == "replace_region"
    ]
    if region_ops:
        # replace_region changes the row count, so every branch spanning it needs a verified new
        # displacement: a stale one decodes to the wrong row
        retarget = _recipe._recipe_bool(recipe.get("retarget_branches"), "retarget_branches", default=True)
        allow_skips = _recipe._recipe_bool(recipe.get("retarget_allow_skips"), "retarget_allow_skips", default=False)
        bad = ([] if retarget else ["retarget_branches:false"]) + (
            ["retarget_allow_skips:true"] if allow_skips else [])
        if bad:
            ops_text = ", ".join(str(i) for i in region_ops)
            raise ValueError(
                f"{path}: {' and '.join(bad)} refused: operation(s) {ops_text} use "
                "replace_region, which changes the row count, so every branch spanning "
                "the region needs a verified new displacement. Remove the flag(s); "
                "replace_region requires full branch retargeting"
            )
    return recipe


def _is_launchable_kernel(cubin_path, name):
    """Require the actual ELF STO_CUDA_ENTRY bit; no function-name fallback."""
    try:
        from elftools.elf.elffile import ELFFile
        with open(cubin_path, "rb") as stream:
            symtab = ELFFile(stream).get_section_by_name(".symtab")
            if symtab is None:
                return False
            raw, size = symtab.data(), symtab["sh_entsize"]
            if size < 6:
                return False
            return any(s.name == name and s["st_info"]["type"] == "STT_FUNC"
                       and s["st_shndx"] != "SHN_UNDEF" and raw[i * size + 5] & 0x10
                       for i, s in enumerate(symtab.iter_symbols()))
    except (OSError, ValueError, ImportError):
        return False


def seam_waits_of_fill(words, attrs, *, sm, input_words, cubin_path=None, kernel=None):
    """The seam placement apply-project gives a fill of its own (``_optimize_recipe_seams``), for another
    fill of the same pre-fill program, such as inline SASS's mode_diff partner. ``words`` are that fill's
    words, ``attrs`` and ``input_words`` the pre-fill program's (their SCHED marks are ignored, since the
    fill has run). Returns (words, report); neither input changes. The words decode as SM ``sm``
    whatever material the thread read last, as they do inside the apply."""
    out = list(words)
    with _session.material(int(sm)):
        report = _optimize_recipe_seams(out, [_attrs._attrs_without_sched_pending(a) for a in attrs],
                                        sm=sm, cubin_path=cubin_path, kernel=kernel,
                                        input_words=list(input_words),
                                        stall_exact={i for i, a in enumerate(attrs) if _attrs._attrs_have_pin_stall(a)})
    return out, report


def _has_nonzero_autoseam(attrs) -> bool:
    for a in attrs:
        for tok in _attrs._attr_items(a):
            if tok.startswith("AUTOSEAM="):
                _, mask, _ = tok.split("=", 1)[1].split(":")
                if int(mask):
                    return True
    return False


def _optimize_recipe_seams(words, attrs, *, sm, cubin_path=None, kernel=None, input_words=None,
                           stall_exact=frozenset()):
    """Optimize inherited seam waits only after every edit and retarget: a pending schedule or
    unsettled junction defers the proof until apply has fixed every set and settled junctions."""
    if not any("AUTOSEAM=" in a for a in attrs):
        return {"status": "unchanged", "changes": []}
    if any(_attrs._attrs_have_sched_pending(a) for a in attrs) or _junction.marked_rows(attrs):
        return {"status": "deferred", "reason": "schedule has pending rows", "changes": []}
    inputs = words if input_words is None else input_words
    starts, ends = {}, {}
    invalid = False
    for i, attr in enumerate(attrs):
        kept = []
        for token in _attrs._attr_items(attr):
            if token.startswith("AUTOSEAM="):
                ident, mask, bound = token.split("=", 1)[1].split(":")
                invalid |= inputs[i] != int(bound, 16)
                movable = int(mask)
                # A promoted S2 depends on the next row keeping its wait on the setter's board.
                if (i - 1 in stall_exact and _ctrl.get(inputs[i - 1], "stall") == 1
                        and _ctrl.get(words[i - 1], "stall") == 2):
                    movable &= ~_sched._set_to_wait_mask(words, i - 1)
                starts[ident] = (i, movable)
            elif token.startswith("AUTOSEAM_END="):
                ends[token.split("=", 1)[1]] = i + 1
            else:
                kept.append(token)
        attrs[i] = ",".join(kept)
    if not starts:
        return {"status": "unchanged", "changes": []}
    if invalid:
        return {"status": "kept", "reason": "region entry changed in later operation", "changes": []}
    if starts.keys() != ends.keys():
        return {"status": "kept", "reason": "region changed in later operation", "changes": []}
    seams = sorted((start, ends[ident], mask) for ident, (start, mask) in starts.items() if mask)
    if not seams:
        return {"status": "unchanged", "changes": []}
    arch = _sched._sched_arch_for_sm(sm)
    try:
        with _sched._ENGINE_LOCK:
            # optimize_seam_waits reads only the engine's arch, so the default-mode engine serves it
            engine = _sched.load_sched_engine(arch)
            optimized, report = engine.optimize_seam_waits(
                _text._sched_texts(words), [w >> 64 for w in words], seams,
                addrs=[16 * i for i in range(len(words))],
                entry_empty=bool(cubin_path and _is_launchable_kernel(cubin_path, kernel)))
    except (ValueError, AttributeError) as exc:
        return {"status": "kept", "reason": str(exc), "changes": []}
    for i, hi in enumerate(optimized):
        words[i] = (words[i] & ((1 << 64) - 1)) | (int(hi) << 64)
    return report


def _cubin_copy_offset(cubin_path: Path, kernel: str) -> int | None:
    """``sched.jtcopy_offset`` of the dump cubin; None when unreadable, so no copy BRX's
    landings are derived."""
    try:
        return _sched.jtcopy_offset(Path(cubin_path).read_bytes(), kernel)
    except OSError:
        return None


def _cubin_jump_tables(cubin_path: Path, kernel: str, indirect_records) -> dict | None:
    """``{BRX origin: (target origins)}`` from the dump cubin's EIATTR_INDIRECT_BRANCH_TARGETS, the truth
    for the return-address proof. An editable .sass ``indirect_targets`` record that disagrees refuses
    (a dropped landing would let the proof accept an unchecked re-bake); an added BRX has none.
    Unreadable: None, and the proof refuses."""
    from kerneltools.sassedit import jumptables as _jt
    try:
        data = Path(cubin_path).read_bytes()
        got = _jt.kernel_jump_tables(data).get(kernel) or {}
    except (OSError, ValueError):
        return None
    # with each table's run, for the landings' bounded-index proof
    truth = _jt.jump_records(got, kernel, _jt.cubin_sm(data))
    for r in indirect_records:
        if str(r["branch_origin"]) == "new":
            continue
        b = int(str(r["branch_origin"]), 0)
        text = [str(t) for t in r["target_origins"]]
        want = truth.get(b)
        if want is None or "new" in text or tuple(int(t, 0) for t in text) != want:
            listed = ("lists " + " ".join("0x%x" % t for t in want)) if want else "has no record"
            raise ValueError(
                f"the workspace SASS names the jump-table targets {' '.join(text) or '(none)'} "
                f"for the BRX at origin 0x{b:x} of {kernel}, but {cubin_path}'s "
                f"EIATTR_INDIRECT_BRANCH_TARGETS {listed} for it; the cubin's record is what "
                f"the BRX lands on. The fix: restore that BRX's indirect_targets in the "
                f".sass (dump the kernel again for a clean copy)")
    return truth or None


def _apply_workspace_recipe_plan(
    dump_dir: Path, recipe_path: Path, *, dry_run: bool, timer: "_common._PhaseTimer | None" = None,
) -> tuple[dict[str, object], dict[Path, str]]:
    t = timer if timer is not None else _common._PhaseTimer(False)
    with t.phase("recipe-load"):
        recipe = _load_workspace_recipe(recipe_path)
        manifest = _project._load_dump_manifest(dump_dir)
        workspace = _workspace._load_workspace_manifest(dump_dir)
    with t.phase("input-current"):
        _project._validate_manifest_input_current(dump_dir)
    manifest_by_key, workspace_by_key = _workspace._matched_workspace_keys(dump_dir, manifest, workspace)

    retarget = _recipe._recipe_bool(recipe.get("retarget_branches"), "retarget_branches", default=True)
    allow_skips = _recipe._recipe_bool(recipe.get("retarget_allow_skips"), "retarget_allow_skips", default=False)
    labels_enabled = bool(workspace.get("labels"))
    ops = recipe["operations"]
    assert isinstance(ops, list)

    operations_by_key: dict[tuple[str, str], list[tuple[int, dict[str, object]]]] = {}
    for op_index, op in enumerate(ops):
        assert isinstance(op, dict)
        key = _recipe._recipe_kernel_key(op, op_index)
        if key not in workspace_by_key:
            available = ",".join(f"{c}:{k}" for c, k in sorted(workspace_by_key)) or "-"
            raise ValueError(f"recipe operation {op_index}: unknown workspace target {key[0]}:{key[1]}; available {available}")
        operations_by_key.setdefault(key, []).append((op_index, op))

    pending_text: dict[Path, str] = {}
    rows: list[dict[str, object]] = []
    total_retargeted = 0
    total_skipped = 0
    for key in sorted(operations_by_key):
        row = workspace_by_key[key]
        cubin, _kernel = manifest_by_key[key]
        _project._reject_kernel_level_access_to_replaced_cubin(dump_dir, cubin, action="edit")
        sass_rel = PurePosixPath(str(row["sass"]))
        sass_path = dump_dir.joinpath(*sass_rel.parts)
        if not sass_path.exists():
            raise ValueError(f"{sass_path}: missing workspace SASS source")
        with t.phase("kernel-parse"):
            before_text = _files._cached_file(sass_path)[1].decode()
            words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(sass_path)
            _changes._validate_text_provenance(origins, attrs, source_meta)
            indirect_records = _recipe._recipe_indirect_records(sass_path, origins)
            before_count = len(words)
            before_sha = _tools._sha256_bytes(_tools._instruction_bytes(words))
        operation_rows: list[dict[str, object]] = []
        labels = _recipe._recipe_labels(sass_path)
        with t.phase("kernel-prefetch"):
            # regions prefetch once their seam controls are known: earlier would assemble them twice
            _asm._prefetch_recipe_words([
                (i, op) for i, op in operations_by_key[key]
                if str(op.get("op") or "").replace("-", "_") != "replace_region"])
        with t.phase("kernel-ops"):
            # the kernel's arch: an insert's ptxas_desc rows need it
            sm = cubin.get("sm")
            arch = _sched._sched_arch_for_sm(int(sm)) if isinstance(sm, int) else None
            from kerneltools.sassedit.junction import kernel_entries
            entry = str(_kernel["name"]) in kernel_entries((dump_dir / key[0] / "cubin.cubin").read_bytes())
            # an atomic an op assembles gets the kernel's own descriptor pair
            with _hidden_desc.edited_kernel(list(words)) as desc_ctx, _asm._batched_oracle_verify():
                proof_marked = restore_marked = 0
                for op_index, op in operations_by_key[key]:
                    row = _recipe._apply_recipe_operation(
                        op, op_index, words, origins, attrs, labels, arch=arch, kernel_entry=entry)
                    proof_marked += row.pop("return_proof_rows", 0)
                    restore_marked += row.pop("return_restore_rows", 0)
                    operation_rows.append(row)
                    labels = {}
                desc_ctx.check(words)
            # SASS Trace's copy map (an insert op's return_proof_origins) comes back out of the attrs here,
            # before any check reads them; only the return-address proof reads it
            proof_copy_of = _recipe._lift_return_proof_origins(attrs, proof_marked)
            # and so do the marks of the rows that write a CALL's return address back (restores_return)
            restore_rows = _recipe._lift_return_restore(attrs, restore_marked)
        retargeted = 0
        skipped = 0
        with t.phase("kernel-retarget"):
            if retarget:
                _changes._validate_text_provenance(origins, attrs, source_meta)
                # EIATTR_SYSCALL_OFFSETS: the only CALL.ABS rows the return-address proof grants the
                # system-call ABI
                try:
                    sys_at = set(_workspace._cuobjdump_plain_offset_lists_by_kernel(
                        sass_path.parent / "cubin.cubin").get(key[1], {}).get(
                            "SYSCALL_OFFSETS", ()))
                except Exception:                               # noqa: BLE001
                    sys_at = set()  # unknown: CALL.ABS proofs refuse
                # a BRX's landings for the return-address proof: the cubin's EIATTR records are the
                # truth, and the .sass `indirect_targets` must agree
                jump_tables = _cubin_jump_tables(
                    sass_path.parent / "cubin.cubin", key[1], indirect_records)
                retargeted, skipped = _edits._retarget_branch_words(
                    words, origins, allow_skips=allow_skips, attrs=attrs,
                    syscall_origins=sys_at, indirect_origins=jump_tables or None,
                    proof_copy_of=proof_copy_of or None, restore_rows=restore_rows,
                )
            _changes._validate_text_provenance(origins, attrs, source_meta)
        with t.phase("kernel-jump-tables"):
            # a copy's jump tables and declared runs against the dump's cubin: cuda-edit's refusals,
            # at edit time
            jt_decl = None
            if _jtcopy.has_markers(attrs):
                jt_decl = _jtcopy.check_program(
                    origins, attrs, words, (sass_path.parent / "cubin.cubin").read_bytes(),
                    key[1], label=f"{key[0]}:{key[1]}")
        with t.phase("kernel-seam-waits"):
            seam_report = _optimize_recipe_seams(
                words, attrs, sm=cubin.get("sm"),
                cubin_path=sass_path.parent / "cubin.cubin", kernel=key[1])
        with t.phase("kernel-build-text"):
            indirect_targets = _recipe._recipe_indirect_targets_after(indirect_records, origins)
            extra_targets = [target for targets in indirect_targets.values() for target in targets]
            after_text = _jsonl._build_program_text(
                words, origins, attrs, labels=labels_enabled, source_meta=source_meta,
                extra_label_targets=extra_targets, indirect_targets_by_branch=indirect_targets,
            )
        after_sha = _tools._sha256_bytes(_tools._instruction_bytes(words))
        changed = after_text != before_text
        if changed:
            pending_text[sass_path] = after_text
        total_retargeted += retargeted
        total_skipped += skipped
        rows.append(
            {
                "id": f"{key[0]}:{key[1]}", "cubin_dir": key[0], "kernel": key[1],
                "sass": str(sass_rel), "operation_count": len(operation_rows),
                "operations": operation_rows, "seam_wait_optimization": seam_report,
                "before_instruction_count": before_count, "after_instruction_count": len(words),
                "instruction_delta": len(words) - before_count, "before_sha256": before_sha,
                "after_sha256": after_sha, "source_changed": changed,
                "branch_retarget_count": retargeted, "branch_skip_count": skipped,
                **({"jump_tables": {
                    "copies": [{"brx": f"0x{c['brx']:x}", "row": c["row"],
                                "targets": list(c["targets"])} for c in jt_decl["copies"]],
                    "offset": None if jt_decl["offset"] is None else f"0x{jt_decl['offset']:x}",
                    "runs": {f"0x{b:x}": f"0x{r:x}" for b, r in jt_decl["runs"].items()},
                    "copied_rows": len(jt_decl["copy_of"])}} if jt_decl else {}),
            }
        )

    if "expect_retargeted_total" in recipe:
        expected = _recipe._recipe_int(recipe["expect_retargeted_total"], "expect_retargeted_total")
        if total_retargeted != expected:
            raise ValueError(f"{recipe_path}: expected to retarget {expected} branch(es), retargeted {total_retargeted}")
    per_kernel_expect = recipe.get("expect_retargeted")
    if per_kernel_expect is not None:
        if not isinstance(per_kernel_expect, dict):
            raise ValueError(f"{recipe_path}: expect_retargeted must be an object")
        by_id = {str(row["id"]): int(row["branch_retarget_count"]) for row in rows}
        for kernel_id, expected_value in per_kernel_expect.items():
            expected = _recipe._recipe_int(expected_value, f"expect_retargeted.{kernel_id}")
            got = by_id.get(str(kernel_id))
            if got != expected:
                raise ValueError(f"{recipe_path}: expected {kernel_id} to retarget {expected} branch(es), retargeted {got}")

    report = {
        "format": "qrc-workspace-recipe-apply-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": str(dump_dir), "recipe": str(recipe_path), "dry_run": dry_run,
        "operation_count": len(ops), "target_kernel_count": len(rows),
        "edited_kernel_count": len(pending_text),
        "edited_kernels": [str(row["id"]) for row in rows if row["source_changed"]],
        "retarget_branches": retarget, "retarget_allow_skips": allow_skips,
        "branch_retarget_count": total_retargeted, "branch_skip_count": total_skipped, "rows": rows,
    }
    return report, pending_text


def cmd_edit(args: argparse.Namespace) -> int:
    """Apply a guarded JSON edit recipe to a project bundle."""
    dump_dir = Path(args.dir)
    recipe_path = Path(args.recipe)
    timer = _common._timer_from_args(args)
    try:
        with timer.phase("session-preflight"):
            _project._run_session_preflight(args, dump_dir)
        with timer.phase("recipe-plan"):
            report, pending_text = _apply_workspace_recipe_plan(
                dump_dir, recipe_path, dry_run=bool(args.dry_run), timer=timer,
            )
        report["refreshed_reports"] = []
        _workspace._verify_recipe_changed_kernel_expectation(report, args)
        if args.fail_if_empty and not pending_text:
            raise ValueError(f"{dump_dir}: recipe produced no workspace SASS changes")
        if not args.dry_run:
            with timer.phase("write-workspace-sources"):
                _snapshot, refreshed_human_views = _workspace._write_workspace_sources_and_human_views(dump_dir, pending_text)
            report["refreshed_human_views"] = refreshed_human_views
            if pending_text and getattr(args, "refresh_reports", True):
                with timer.phase("write-project-reports"):
                    report["refreshed_reports"] = _status._write_project_bundle_reports(
                        dump_dir, _status._project_report_refresh_args(args), timer=timer,
                    )
            elif pending_text:
                # --no-report: the status/plan snapshots stay as the dump left them (stale until
                # apply-project rewrites them)
                report["report_refresh"] = "skipped"
        if args.verify and not args.dry_run:
            verify_report = _workspace_verify_report(
                dump_dir, force=bool(args.force), include_instructions=bool(args.instructions),
                timer=timer,
            )
            _workspace._verify_workspace_ir_expectations(verify_report, args, emit=not args.json)
            report["verify"] = verify_report
        elif args.verify and args.dry_run:
            raise ValueError(f"{dump_dir}: edit --verify cannot be combined with --dry-run")
    except (OSError, ValueError, json.JSONDecodeError, SystemExit) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _common._attach_timings(report, args, timer)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    action = "would edit" if args.dry_run else "edited"
    _session.emit(
        f"recipe {action} {report['edited_kernel_count']} workspace source(s), "
        f"retargeted {report['branch_retarget_count']} branch(es)"
    )
    rows = report.get("rows")
    if isinstance(rows, list) and rows:
        _session.emit("id\tsource_changed\tops\tinstructions_delta\tretargeted\tsass")
        for row in rows:
            assert isinstance(row, dict)
            _session.emit(
                f"{row['id']}\t{'yes' if row['source_changed'] else 'no'}\t"
                f"{row['operation_count']}\t{row['instruction_delta']}\t"
                f"{row['branch_retarget_count']}\t{row['sass']}"
            )
    refreshed_reports = report.get("refreshed_reports")
    if isinstance(refreshed_reports, list) and refreshed_reports:
        _session.emit(f"refreshed project reports: {','.join(str(item) for item in refreshed_reports)}")
    elif report.get("report_refresh") == "skipped":
        _session.emit("project reports not refreshed (--no-report)")
    _common._print_timings(args, timer)
    return 0


def cmd_verify_workspace(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    timer = _common._timer_from_args(args)
    try:
        with timer.phase("session-preflight"):
            _project._run_session_preflight(args, dump_dir)
        report = _workspace_verify_report(
            dump_dir, force=bool(args.force), include_instructions=bool(args.instructions),
            timer=timer,
        )
        _workspace._verify_workspace_ir_expectations(report, args, emit=not args.json)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _common._attach_timings(report, args, timer)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    _session.emit(
        f"workspace verified: {report['kernel_count']} kernel(s), "
        f"{report['changed_kernel_count']} changed workspace source(s), "
        f"{report['edge_count']} control-flow edge(s); no files written"
    )
    rows = report.get("rows")
    if isinstance(rows, list) and rows:
        _session.emit("id\tchanged\tinstructions\tlabels\tedges\texits\tnew\tsize_delta\tsass")
        for row in rows:
            assert isinstance(row, dict)
            _session.emit(
                f"{row['id']}\t{'yes' if row['changed'] else 'no'}\t"
                f"{row['instruction_count']}\t{row['label_count']}\t{row['edge_count']}\t"
                f"{len(row['exit_pcs'])}\t{row['new_instruction_count']}\t"
                f"{row['size_delta']}\t{row['sass']}"
            )
    _common._print_timings(args, timer)
    return 0


def cmd_assemble_all(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    timer = _common._timer_from_args(args)
    try:
        with timer.phase("session-preflight"):
            _project._run_session_preflight(args, dump_dir)
        report, pending = _workspace_assemble_plan(
            dump_dir, force=bool(args.force),
            strict_defuse=bool(getattr(args, "strict_defuse", False)), timer=timer,
            # the global default, as apply-project fills it: a preview that ran another preset would
            # not match the apply
            sched_mode=_sched.resolve_mode().mode,
        )
        written_reports: list[str] = []
        if args.fail_if_empty and not pending:
            raise ValueError(f"{dump_dir}: no workspace SASS changes")
        if not args.dry_run:
            with timer.phase("write-workspace-pending"):
                _write_workspace_pending(pending)
            if pending:
                with timer.phase("write-project-reports"):
                    written_reports = _status._write_project_bundle_reports(
                        dump_dir, _status._project_report_refresh_args(args), timer=timer,
                    )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    record_reuse_notes(pending, dry_run=bool(args.dry_run), show=not args.json)

    report = {**report, "dry_run": args.dry_run, "refreshed_reports": written_reports}
    _common._attach_timings(report, args, timer)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    action = "would write" if args.dry_run else "wrote"
    _session.emit(f"assembled {report['assembled_kernel_count']} workspace SASS file(s); {action} {len(pending)} changed kernel(s)")
    rows = report.get("rows")
    if isinstance(rows, list) and rows:
        _session.emit("id\tchanged\tsize_delta\tassembled_sha256\tsass")
        for row in rows:
            assert isinstance(row, dict)
            _session.emit(
                f"{row['id']}\t{'yes' if row['changed'] else 'no'}\t"
                f"{row['size_delta']}\t{str(row['assembled_sha256'])[:16]}\t{row['sass']}"
            )
    if written_reports:
        _session.emit(f"refreshed project reports: {','.join(written_reports)}")
    _common._print_timings(args, timer)
    return 0


def _write_workspace_pending(pending: list[dict[str, object]]) -> None:
    for item in pending:
        bin_path = item["bin_path"]
        map_path = item["map_path"]
        assert isinstance(bin_path, Path)
        assert isinstance(map_path, Path)
        bin_path.write_bytes(item["bin"])  # type: ignore[arg-type]
        map_path.write_text(str(item["map"]))
        # a scheduler-baked source keeps the .sass.jsonl bit-identical to the bin
        sass_path = item.get("sass_path")
        if isinstance(sass_path, Path):
            sass_path.write_text(str(item["sass"]))


def record_reuse_notes(pending: list[dict[str, object]], *, dry_run: bool = False, show: bool = True) -> None:
    """Stale .reuse flags: record (``reuse_cleared``) and print the note of each planned kernel whose .reuse flags the plan
    cleared (_clear_stale_reuse), which a caller does once its last gate that can refuse has passed:
    apply-project after its write, apply, redump, byte checks and re-stamp, assemble-all after its write. A dry
    run records nothing and prints each as flags it would clear (reuse_cache.note_line ``would``), a line no
    identity gate reads. ``show`` False prints nothing (a JSON reply). The flags auto_reuse added
    (_add_auto_reuse) are recorded at the same moment, as ``reuse_added``; a dry run records none."""
    _reuse.record_notes([item.get("reuse_note") for item in pending], would=dry_run, show=show)
    for note in (item.get("reuse_added") for item in pending):
        if note and not dry_run:
            _session.note_append("reuse_added", note)


def _restamp_workspace_after_apply(dump_dir: Path, assembled_ids: list[str]) -> list[str]:
    """Re-sync the manifest rows and .hsass views of the kernels an apply refreshed, so in-place
    iteration keeps working; source_bin_sha256 keeps the original provenance anchor, so an external
    bin change is still detected."""
    if not assembled_ids:
        return []
    workspace = _workspace._load_workspace_manifest(dump_dir)
    wanted = set(assembled_ids)
    restamped: list[str] = []
    for row in workspace.get("kernels", []):
        if not isinstance(row, dict):
            continue
        kernel_id = f"{row.get('cubin_dir')}:{row.get('kernel')}"
        if kernel_id not in wanted:
            continue
        bin_path = dump_dir.joinpath(*PurePosixPath(str(row["bin"])).parts)
        sass_path = dump_dir.joinpath(*PurePosixPath(str(row["sass"])).parts)
        # fail closed: only stamp a pairing provably in sync
        words, _origins, _attrs, _source_meta = _jsonl._read_text_program_with_meta(sass_path)
        bin_bytes = bin_path.read_bytes()
        if _tools._instruction_bytes(words) != bin_bytes:
            raise ValueError(
                f"{sass_path}: post-apply re-stamp found the workspace source does not "
                f"assemble to the applied bin {bin_path}; leaving the row un-stamped"
            )
        row.setdefault("source_bin_sha256", str(row["bin_sha256"]))
        row["bin_sha256"] = _tools._sha256_bytes(bin_bytes)
        row["instruction_count"] = len(bin_bytes) // 16
        row["sass_sha256"] = _tools._sha256_file(sass_path)
        human_value = row.get("human_sass")
        if isinstance(human_value, str) and human_value:
            hsass_path = dump_dir.joinpath(*PurePosixPath(human_value).parts)
            hsass_path.write_text(_text._human_text_from_qrc_text(sass_path))
            row["human_sass_sha256"] = _tools._sha256_file(hsass_path)
        restamped.append(kernel_id)
    missing = sorted(wanted - set(restamped))
    if missing:
        raise ValueError(
            f"{dump_dir}: post-apply re-stamp could not find workspace row(s) {','.join(missing)}"
        )
    (dump_dir / _common.WORKSPACE_MANIFEST_NAME).write_text(json.dumps(workspace, indent=2, sort_keys=True) + "\n")
    return restamped


# imported last: import cycles are harmless
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import status as _status  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import recipe as _recipe  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402
from kerneltools.sassedit import noppad as _noppad  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
from kerneltools.sassedit import gate_prewarm as _gate_prewarm  # noqa: E402
from kerneltools.sassedit import junction as _junction  # noqa: E402
from kerneltools.sassedit import reuse_cache as _reuse  # noqa: E402
from kerneltools.sassedit import reuse_auto as _reuse_auto  # noqa: E402
