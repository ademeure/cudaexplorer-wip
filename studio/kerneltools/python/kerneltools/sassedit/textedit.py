"""Whole-kernel text editing (`text-edit`) and the `reschedule` verb."""
from __future__ import annotations

from kerneltools.sassedit import session as _session

import collections
import contextlib
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from rsi_core import ctrl as _ctrl
from rsi_core.edit_suspension import cubin_sm as _cubin_sm

from kerneltools.sassedit import common as _common


# text-edit: the whole kernel is dumped as editable human SASS (the .hsass view: `[0xPC] SASS ;`
# for kept rows, `[NEW] SASS ;` for inserts), edited freely, and dehumanize-text reconciles it with
# the pristine .sass.jsonl by origin: unchanged rows keep their word, changed rows re-assemble,
# [NEW] rows are SCHED, dropped origins are deleted. Then resize_cubin's chain: retarget-branches
# --strict, apply-project with the sass_sched fill and the byte-verified redump.


# Every BAR form (SYNC, ARV, RED, SCAN) names its barrier first, as a literal or in a register.
_CTA_BARRIER = re.compile(r"^(?:@!?U?P(?:[0-9]+|T) )?BAR(?:\.\w+)+ (0x[0-9a-f]+|[0-9]+)\b", re.I)
_NEVER_RUNS = re.compile(r"^@!U?P[T7] ", re.I)
_ROW_COMMENT = re.compile(r"/\*.*?\*/|\(\*.*?\*\)|//.*")  # what the assembler drops from a row
CTA_BARRIERS = 16


def check_barrier_allocation(cubin, kernel, edited_text):
    """Refuse a literal CTA barrier outside this kernel's declared allocation.

    Whole-kernel edits retain ptxas's EIATTR_NUM_BARRIERS. Unlike the Inline SASS
    compiler there is no compilation of barrier resource markers at this step.
    A counted BAR names its CTA barrier first. Its thread count is independent.
    """
    if "BAR" not in edited_text.upper():
        return
    named = []
    # An unreadable row is refused under an .hsass name, as dehumanize-text does, so the editor can point at its line.
    _, rows = _direct_text._parse_human_text(edited_text, source="edited.hsass", reserved_slots=True, kernel=kernel)
    for i, (_, sass, _, _) in enumerate(rows):
        sass = re.sub(r" ?\. ?", ".", " ".join(_ROW_COMMENT.sub(" ", sass).split()))
        m = _CTA_BARRIER.match(sass)
        if m and not _NEVER_RUNS.match(sass):
            named.append((int(m[1], 16 if m[1].lower().startswith("0x") else 10), i))
    if not named:
        return

    from rsi_core import elf_sections, nvinfo_tables
    with open(cubin, "rb") as f:
        data = f.read()
    reserved = 0  # ptxas writes the record only for a kernel that uses a barrier
    for name, _, off, size in elf_sections.iter_sections(data, strict=True):
        if name == ".nv.info." + kernel:
            reserved = max((rec.payload[0] for rec in nvinfo_tables.records(data[off:off + size])
                            if rec.attr == 0x4c and rec.fmt == 2), default=0)  # EIATTR_NUM_BARRIERS, EIFMT_BVAL
    barrier, index = max(named)
    if barrier >= reserved:
        reserve = (f"Recompile with BAR.SYNC {barrier:#x} at a full-block rendezvous" if barrier < CTA_BARRIERS
                   else f"A CTA has barriers 0 to {CTA_BARRIERS - 1}: name one of them and recompile")
        raise _common.refusal(
            "barrier_allocation",
            f"barrier_allocation: {kernel} row {index} uses CTA barrier {barrier} but the cubin reserves "
            f"{reserved}. {reserve}, or use a reserved barrier with a disjoint lifetime.")


def _textedit_diff(baseline_text, edited_text, *, kernel=None):
    """added / changed / deleted / reordered summary of the edit, by dehumanize-text's origin
    reconciliation. ``identical`` is exact ordered equality (a pure reorder is not identical). None
    when either side does not parse. A mismatched kernel stamp belongs to a different edit."""

    try:
        # A previous trial can already contain W6 or R6. Comparing the
        # original bits needs no permission to write them. Dehumanize-text
        # still checks every span of an ordinary edit.
        base_labels, base = _direct_text._parse_human_text(baseline_text, reserved_slots=True)
        edited_labels, ed = _direct_text._parse_human_text(edited_text, reserved_slots=True, kernel=kernel)
    except ValueError as exc:
        if getattr(exc, "kind", None) == "source_kernel":
            raise
        return None
    norm = _common.sass_key
    bseq = [(o, norm(s)) for o, s, _, _ in base]
    eseq = [(o, norm(s)) for o, s, _, _ in ed]
    base_by = {o: s for o, s in bseq if o != "new"}
    kept = {o for o, _ in eseq if o != "new"}
    deleted = [o for o in base_by if o not in kept]
    changed = [o for o, s in eseq if o != "new" and o in base_by and s != base_by[o]]
    # a span that differs from the dump's (or any span on a [NEW] row) is a control edit the SASS diff
    # cannot see
    base_ctrl_by = {o: (c, pinned) for o, _, c, pinned in base if o != "new"}
    ctrl_changed_origins = [o for o, _, c, pinned in ed
                            if c is not None and (c, pinned) != base_ctrl_by.get(o)]
    ctrl_changed = len(ctrl_changed_origins)
    # the kept rows the edit named: a new text, a new span, or a new place
    origins = [o for o, _ in eseq]
    original = [o for o, _ in bseq]
    same_slots = origins == original
    moved = set() if same_slots else _direct_text._reordered_origins(origins, original)
    identical = bseq == eseq and ctrl_changed == 0
    if identical and base_labels != edited_labels:
        # Send a changed branch landing through dehumanize-text for its
        # diagnostic. A pasted note that no instruction names is harmless.
        for _, sass, _, _ in base:
            name = _direct_text._symbolic_target(sass)
            if name in base_labels and edited_labels.get(name) != base_labels[name]:
                return None
    return {
        "identical": identical,
        "control_dump": identical and bool(ed) and all(
            c and len(c) == len(_cubin.SCHED_FIELDS) and not any(_cubin.unsupported_controls(c))
            for _, _, c, _ in ed),
        "fixed_layout": same_slots and base_labels == edited_labels,
        "added": origins.count("new"), "changed": len(changed),
        "deleted": len(deleted), "deleted_origins": deleted, "ctrl_changed": ctrl_changed,
        "named_origins": sorted((set(changed) | set(ctrl_changed_origins) | moved) - {"new"}),
        "n_before": len(base_by), "n_after": len(ed),
    }


def _bears_control(c):
    return bool(c["stall"] or c["yield"] or c["wait_mask"]
                or c["wr_barrier"] != 7 or c["rd_barrier"] != 7)


def _deleted_runs(src, deleted_origins):
    """The runs of rows a text deletes, read from the pristine dump, for _fold_deleted_rows: None when
    every deleted row is control-neutral, so the edit runs as before. A row that sets a scoreboard
    refuses, as the indexed `delete` verb refuses it. Otherwise (the deleted rows as {origin, sass},
    each run's {what, before, after, stall, wait_mask}), where ``before`` and ``after`` are the
    surviving rows around it in the dump's order."""
    from pathlib import Path as _P
    words, origins = _direct_jsonl._read_text_program_with_meta(_P(src))[:2]
    norm = [o if o == "new" else "0x%x" % int(o, 0) for o in origins]
    gone = set(deleted_origins)
    at = [i for i, o in enumerate(norm) if o in gone]
    ctls = {i: _asm._control_from_word(words[i]) for i in at}
    if not any(_bears_control(ctls[i]) for i in at):
        return None
    texts = _direct_text._decode_words([words[i] for i in at])
    deleted = [{"origin": norm[i], "sass": t} for i, t in zip(at, texts)]
    producers = ["%s %s (%s)" % (norm[i], t, ", ".join(
        "%s%d" % (k, ctls[i][f]) for k, f in (("W", "wr_barrier"), ("R", "rd_barrier"))
        if ctls[i][f] != 7)) for i, t in zip(at, texts)
        if ctls[i]["wr_barrier"] != 7 or ctls[i]["rd_barrier"] != 7]
    if producers:
        # the verb's rule (edits.cmd_delete_sass): its readers wait on that scoreboard for what it
        # writes, and no check here sees every register it writes (predicates included)
        raise ValueError(
            "refused: deleting a scoreboard-producer: %s. Rows wait on the scoreboard it sets for "
            "what it writes, so once it is gone they would read a register nothing wrote; the indexed "
            "delete verb refuses this too. Keep the row, or change it in place, and delete only rows "
            "that set no scoreboard" % "; ".join(producers))
    spans = []    # [first, last] index of each run of consecutive deleted rows
    for i in at:
        if spans and spans[-1][1] == i - 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    runs = []
    text_of = dict(zip(at, texts))
    for first, last in spans:
        run = [ctls[i] for i in range(first, last + 1)]
        runs.append({"what": "%s..%s" % (norm[first], norm[last]) if last > first else norm[first],
                     "before": norm[first - 1] if first else None,
                     "after": norm[last + 1] if last + 1 < len(norm) else None,
                     "stall": sum(c["stall"] for c in run),
                     "wait_mask": _or_masks(c["wait_mask"] for c in run),
                     # the deleted words and texts, which the fold's reuse rule reads (junction.py)
                     "rows": [(words[i], text_of[i]) for i in range(first, last + 1)]})
    return deleted, runs


def _seam(order, run):
    """Where a deleted run sat in the edited row order ``order`` (the index of the row after it), or
    None when neither of its neighbours survived the edit."""
    pos = {o: i for i, o in enumerate(order) if o != "new"}
    if run["after"] in pos:
        return pos[run["after"]]
    if run["after"] is None and run["before"] in pos:
        return pos[run["before"]] + 1
    return None


def _explicit_seam_rows(edited_text, runs):
    """The kept rows beside a deleted run that would take its fold (the row before it a stall, the row
    after it waits) but whose control the text gives in a span. Control the
    user writes is theirs, so the edit ships such a row exactly as written, pinned in every ctrl mode,
    and the hazard gate judges the spacing and the waits across the seam. Only a row the text leaves
    without a span takes the fold."""
    _, rows = _direct_text._parse_human_text(edited_text)
    order = [o for o, _, _, _ in rows]
    out = set()
    for run in runs:
        seam = _seam(order, run)
        if seam is None:
            continue
        # the row before takes a fold whatever the run's stall (its mark is settled when applied)
        if seam and order[seam - 1] != "new" and rows[seam - 1][2] is not None:
            out.add(order[seam - 1])
        if (run["wait_mask"] and seam < len(order) and order[seam] != "new"
                and rows[seam][2] is not None):
            out.add(order[seam])
    return out


def _ruled_rows(jsonl):
    """The kept rows of the program ``jsonl`` whose control is not the compiler's word to keep: rows
    the scheduler of record fills (SCHED) and rows the text pins as written."""
    from pathlib import Path as _P
    origins, attrs = _direct_jsonl._read_text_program_with_meta(_P(jsonl))[1:3]
    return {"0x%x" % int(o, 0) for o, a in zip(origins, attrs) if o != "new" and (
        _direct_attrs._attrs_have_sched_pending(a) or _direct_attrs._attrs_have_pin(a))}


def _fold_deleted_rows(jsonl, runs, ruled=None, like=None):
    """Fold each deleted run into its neighbours in ``jsonl`` (dehumanize-text's output, the rows already
    gone) as the indexed delete verb does: its stall into the row before by the junction rule
    (junction.fold_into_predecessor), its waits into the row after. A [NEW] neighbour, or one the
    scheduler fills or the text pins (``ruled``, default :func:`_ruled_rows`), takes nothing. A check
    passes ``like``, the program the apply's mode wrote and folded, and its neighbours copy that
    program's controls instead. Returns the notes (none with ``like``)."""
    from pathlib import Path as _P
    from kerneltools.sassedit.txn import EditTxn as _EditTxn
    words, origins, attrs, meta = _direct_jsonl._read_text_program_with_meta(_P(jsonl))
    norm = [o if o == "new" else "0x%x" % int(o, 0) for o in origins]
    if ruled is None:
        ruled = _ruled_rows(jsonl)
    shipped = None
    if like is not None:
        lwords, lorigins = _direct_jsonl._read_text_program_with_meta(_P(like))[:2]
        shipped = {"0x%x" % int(o, 0): _asm._control_from_word(w)
                   for o, w in zip(lorigins, lwords) if o != "new"}
    notes, changed, texts = [], False, None
    with _EditTxn.on_lists(words, origins, attrs) as doc:
        doc_words = doc.words()
        doc_attrs = doc.attrs()
        for run in runs:
            seam = _seam(norm, run)
            if seam is None:
                continue
            prev = norm[seam - 1] if seam else None
            nxt = norm[seam] if seam < len(norm) else None
            fold_prev = prev not in (None, "new") and prev not in ruled
            waits = run["wait_mask"] if nxt != "new" and nxt not in ruled else 0
            if shipped is not None:
                if fold_prev and prev in shipped:
                    w = _asm._set_control_bits(
                        doc_words[seam - 1], stall=shipped[prev]["stall"], yield_=shipped[prev]["yield"])
                    doc_words[seam - 1] = w
                    doc.rows[seam - 1].set_word(w, keep_decoded=True)
                    changed = True
                if waits and nxt in shipped:
                    w = _asm._set_control_bits(doc_words[seam], wait_mask=shipped[nxt]["wait_mask"])
                    doc_words[seam] = w
                    doc.rows[seam].set_word(w, keep_decoded=True)
                    changed = True
                continue
            try:
                parts = []
                if fold_prev:
                    if texts is None:
                        texts = doc.ensure_decoded(_direct_text._decode_words)
                    parts.append(_junction.fold_into_predecessor(
                        doc_words, doc_attrs, texts, origins, seam, run["rows"]))
                    # the fold writes the row before the seam and may write any earlier row of its reuse
                    # window (it clears their .reuse bits and JUNCTION hints), so every row it changed goes
                    # back into the doc; the texts stay those decoded once, as before
                    for row, w, a in zip(doc.rows, doc_words, doc_attrs):
                        if w != row.word:
                            row.set_word(w, keep_decoded=True)
                        if a != row.attrs_text:
                            row.set_attrs(a)
                    # a fold that changes no stall still marks the row and may clear reuse hints
                    changed = True
                parts.append(_asm._absorb_deleted_waits(doc_words, seam, waits))
                if seam < len(doc.rows):
                    doc.rows[seam].set_word(doc_words[seam], keep_decoded=True)
                note = "; ".join(p for p in parts if p)
            except ValueError as exc:
                # the verb's words, without its command-line override, which a text edit does not take
                why = str(exc).split(" (Keeping every surviving control word", 1)[0]
                raise ValueError(
                    "refused: deleting %s: %s. In a text edit, give the row before them its own control "
                    "span (a row whose span the text gives takes no fold: it ships as written, and the "
                    "hazard gate judges the spacing across the seam), or delete fewer rows"
                    % (run["what"], why.rstrip("."))) from None
            if note:
                notes.append("%s: %s" % (run["what"], note))
    if notes or changed:
        with open(jsonl, "w") as f:
            f.write(_direct_jsonl._build_program_text(words, origins, attrs, source_meta=meta))
    return notes


def _or_masks(masks):
    out = 0
    for m in masks:
        out |= m
    return out


def _fold_report(notes, defuse_warnings):
    """What a delete folded, for the reply: the verb's control-absorb notes and def-use warnings."""
    return {**({"control_absorb": notes} if notes else {}),
            **({"defuse_warnings": defuse_warnings} if defuse_warnings else {})}


def _check_deleted_defs(fold, words, origins, kernel):
    """The `delete` verb's def-use guard (defuse._defuse_check_deleted_words) on the edited program:
    a surviving row that reads what a deleted row wrote, with no other write reaching it. It warns, as
    the verb does by default, and returns the warnings for the reply."""
    warnings = []
    for d in fold[0] if fold else ():
        _status, found = _defuse._defuse_check_deleted_words(words, origins, d["sass"], label=kernel)
        warnings += [str(w["msg"]) for w in found]
    return warnings


_SCRATCH_PURPOSE = "kbox-textedit"


@contextlib.contextmanager
def _scratch(flat_prefix):
    """One call's workspace, removed when the call ends. A killed process runs no cleanup (449 leftover
    dumps on the build box's RAM /tmp), so workspaces are named `<pid>-<start>-*` in a private
    per-user parent and each call reclaims those whose process is gone (rsi_core.pidreclaim). A call
    whose workspace vanished is marked for _once_more_if_workspace_lost."""
    import tempfile

    from rsi_core import pidreclaim
    parent = pidreclaim.parent(_SCRATCH_PURPOSE)
    if parent is None:
        td = tempfile.TemporaryDirectory(prefix=flat_prefix)
    else:
        pidreclaim.reclaim(parent)
        td = tempfile.TemporaryDirectory(prefix=pidreclaim.prefix(), dir=parent)
    with td:
        try:
            yield td.name
        except Exception as exc:
            if not os.path.isdir(td.name):
                try:
                    exc._kbox_workspace_lost = True
                except AttributeError:
                    pass
            raise


def _once_more_if_workspace_lost(fn):
    """Run ``fn`` once more when its workspace vanished under it: a lost workspace is a miss,
    not the call's error."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if not getattr(exc, "_kbox_workspace_lost", False):
                raise
        return fn(*args, **kwargs)
    return wrapper


class _EditInput(str):
    """A private cubin path shared by the dump, check, trial apply and write."""


@contextlib.contextmanager
def _edit_input(cubin):
    # The workflow uses paths. A live build can publish a new cubin while
    # the editor is open, or even between reading a stamp and a single row.
    with _scratch("kbox_textinput_") as td:
        path = _EditInput(os.path.join(td, "base.cubin"))
        with open(path, "wb") as f:
            f.write(_edit_cli.read_file(cubin))
        yield path


def _on_edit_input(fn):
    @functools.wraps(fn)
    def apply(cubin, edited_text, **kwargs):
        # The CLI, MCP and a check's nested apply already hold the same
        # private file and checked the stamp before any preprocessing.
        if isinstance(cubin, _EditInput):
            return fn(cubin, edited_text, **kwargs)
        with _edit_input(cubin) as path:
            bad = _check_base_sha(edited_text, path)
            if bad:
                raise ValueError(bad)
            return fn(path, edited_text, **kwargs)
    return apply


@_once_more_if_workspace_lost
def dump_kernel_text(cubin, *, kernel=None, ctrl=False):
    """Dump a kernel's current SASS as editable .hsass text in an ephemeral bundle: (text, info).
    ``ctrl`` adds each row's control span, which the parser strips, so an unedited dump round-trips."""
    with _scratch("kbox_textdump_") as td:
        dumpdir = os.path.join(td, "dump")
        _edit_cli._run_workflow(["dump", cubin, dumpdir])
        row = _edit_cli._resize_pick_kernel(dumpdir, kernel)
        if ctrl:
            from pathlib import Path as _P

            text = _direct_text._human_text_from_qrc_text(_P(dumpdir) / row["sass"], ctrl=True)
        else:
            with open(os.path.join(dumpdir, row["human_sass"])) as f:
                text = f.read()
    return text, {"kernel": row["kernel"],
                  "n_instructions": row["instruction_count"],
                  "labels": bool(row.get("labels")),
                  "ctrl": bool(ctrl)}


CTRL_MODES = _common.CTRL_MODES
# textedit_cubin's input_compiled: the one preset that takes it, and what its apply is then asked. The two
# flags are inline SASS's pair (inline_sass/patch.py): the accept rule runs inside the waiver's pass, so it
# needs the waiver's flag beside it (plan.py reads the pre-edit words only for the waiver).
COMPILED_INPUT_PRESET = "conservative_edits"
COMPILED_INPUT_FLAGS = ["--sched-waive-pristine-floors", "--sched-accept-pristine-pairs"]


@contextlib.contextmanager
def _draft_project(cubin, kernel, edited_text):
    """Keep the original listing for a refusal, without a second dump or a trial write."""
    from pathlib import Path

    with _scratch("kbox_textedit_") as td:
        dumpdir = os.path.join(td, "dump")
        _edit_cli._run_workflow(["dump", cubin, dumpdir])
        row = _edit_cli._resize_pick_kernel(dumpdir, kernel)
        src = os.path.join(dumpdir, row["sass"])
        # Compare edited control spans to the compiler words, even for a dump without spans.
        baseline = _direct_text._human_text_from_qrc_text(Path(src), ctrl=True)
        diff = _textedit_diff(baseline, edited_text, kernel=row["kernel"])
        try:
            yield td, dumpdir, row, src, baseline, diff
        except ValueError as exc:
            from kerneltools.sassedit import force_words
            exc.force_words_available = force_words.can_retry(baseline, edited_text, exc, diff, row["kernel"])
            raise


def _applied_hazards(src_data, kernel, sm, words, origins, *, pinned, exact, advisory,
                     allow_hazard, stamp):
    """Check the words that ship. The pinned and wait-only walks share the same origin map."""
    if not pinned and advisory and advisory.get("ok"):
        # With no mandatory pin check, a completed advisory walk suffices.
        if not advisory.get("barrier_truncated"):
            return []
        if allow_hazard is not True:
            raise _gate.truncated_refusal(advisory.get("barrier_error"))
        return _gate.unchecked_write(advisory.get("barrier_error"), stamp=stamp)

    before = _gate.kernel_words(src_data, kernel)
    aligned = len(origins) == len(words)

    def origin_of(i):
        o = origins[i] if aligned else "new"
        k = int(o, 16) // 16 if o != "new" else -1
        return k if 0 <= k < len(before) else None

    if pinned:
        edited = _sched.edited_rows(before, words, origin_of)
        gate = _gate.exact_gate if exact else _gate.hazard_gate
        return gate(before, words, data=src_data, kernel=kernel, edited=edited,
                    origin_of=origin_of if aligned else None, allow_hazard=allow_hazard, stamp=stamp)
    # No check completed, so the words' own waits must be walked.
    return _gate.shipped_walk_gate(words, sm=sm, label=kernel, allow_hazard=allow_hazard,
                                   stamp=stamp, before=before, origin_of=origin_of,
                                   src_data=src_data, kernel=kernel)


# A retry gets a fresh dump of the same input, even if the build path changed.
@_on_edit_input
@_once_more_if_workspace_lost
def textedit_cubin(cubin, edited_text, *, kernel=None, ctrl_mode="auto",
                   check_only=False, check_fill=True, allow_hazard=None,
                   allow_fence_reorder=False, sched=None, sched_default=None, function=None,
                   input_compiled=False, force_words=False, force_guard=None):
    """Whole-kernel free-text edit of a raw cubin: (patched bytes, info); the caller owns the
    oracle-gated write. A base_sha256 line must name the input bytes, on a check as well as an apply.
    Any refusal raises ValueError with the failing step's output. A refusal of the
    edit_gate checks (the pinned rows' hazard gate, the shipped words' walk) also carries ``forceable``:
    whether ``allow_hazard="sched"`` writes its findings. No other refusal carries it, and True does not
    promise that the apply then passes its later steps.

    A refusal or a check that ignores or adjusts controls can carry ``force_words_available``
    after comparing the draft with its original. True offers a fixed-layout trial. Assembly and
    metadata checks can still refuse it. A normal apply reports ``fixed_layout`` for a caller
    whose own oracle gate refuses.

    ``force_words=True`` keeps the original slots and labels, uses each control as written and
    can replace a row with ``RAW=0x`` followed by 32 hex digits. It records the returned bytes as
    unverified. ``forced_rows`` and ``findings`` describe that experiment. A history owner may pass
    ``force_guard(sha256, oracle_error_or_none)`` to raise before an existing verdict changes.

    Added rows, and changed rows that can alter a dependency, are SCHED and filled by the scheduler
    of record's ladder; a reorder marks every moved row and its new neighbour SCHED. Neutral changes
    (immediates) keep the compiler's word. A deleted row's control folds into a span-less neighbour as
    the indexed `delete` verb folds it (_deleted_runs, _fold_deleted_rows), and a row that sets a
    scoreboard refuses as that verb refuses it. A neighbour whose span the text gives takes nothing
    and ships as written, pinned in every ctrl mode, so the hazard gate judges the seam
    (_explicit_seam_rows).

    ``ctrl_mode``: ``auto`` ignores spans, ``pins`` pins rows whose span changed or carries `!`,
    ``manual`` pins every row as written. ``check_only`` returns ``(None, info)`` with the scheduler
    of record's verdicts in ``info["check"]``; when its gate says ok it also runs the apply and drops
    the bytes (``info["check"]["fill"]``), unless ``check_fill`` is False, as for a check that explains
    an apply's refusal. If the trial changes a pin, ``info["pinned_rows_changed"]`` describes the
    change in the same terms as an apply. ``allow_hazard``: False refuses a pinned edit the hazard gate flags, True
    writes it with ``info["hazards"]``, ``"sched"`` (edit_gate.SCHED_FORCE) writes only floor and
    scoreboard findings from a whole check and refuses all else, None attaches the advisory
    ``sched_verify`` only. The LDGSTS fill rule refuses unless ``allow_hazard`` is True.

    ``sched`` is this edit's scheduling preset (rsi_core.sched_presets; an old name works); unset, the
    caller's global setting ``sched_default`` (``(spelling, via)``, such as a serve's), then
    ``KG_SCHED_DEFAULT``, then nvidia_mimicry. A lowering (hardware, nvidia_mimicry+rows) is labelled
    below_contract in the verdict store and in ``info["sched"]``. ``info["sched"]`` says what ran and
    where it came from (``preset``, ``source``).

    ``function`` names one function inside a linked kernel (a persistent megakernel's component), and
    ``edited_text`` is that function's rows: the edit applies in place and keeps every other byte
    (linked_edit.textedit_function), and its check is that apply less its write, on the same rows
    (linked_edit.check_function). A fence reorder and an allowed hazard do not combine with it yet.

    ``input_compiled`` is the caller's own proof that ``cubin`` is ptxas's output, word for word (a serve
    that compiled it from source). No request field, command line or MCP input sets it, and a raw cubin
    never has it. The apply runs as any text edit's does, so an edit that applies without it ships the same
    bytes and verdict. Only when that apply refuses, a ``conservative_edits`` edit runs it once more with
    the accept rule as inline SASS does (core/README.md, "A text edit of the serve's own compile"): a
    dependency between two compiler rows that the edit left as ptxas wrote them, with every path between
    them, keeps ptxas's spacing instead of refusing the edit, and a second try that fails answers with the first
    one's words. ``info["sched"]`` lists those pairs as ``accepted`` and the pairs the waiver proved as
    ``waived``, and an output with an accepted pair is never recorded verified (apply.py
    _why_not_verified). Every other preset, an edit whose changed rows are all pinned (exact or not) and
    an edit of one ``function`` leave it unused."""
    if force_words is True:
        from kerneltools.sassedit import force_words as experiment
        experiment.require_apply(ctrl_mode, check_only, function, sched)
        return experiment.from_text(cubin, edited_text, kernel, guard=force_guard)
    if function is not None:
        if allow_fence_reorder or allow_hazard:
            raise ValueError("an allowed fence reorder or an allowed hazard does not combine with an "
                             "edit of one function inside a linked kernel yet")
        from kerneltools.sassedit import linked_edit as _linked_edit
        if check_only:
            return None, _linked_edit.check_function(cubin, function, edited_text, ctrl_mode=ctrl_mode,
                                                     sched=sched, sched_default=sched_default)
        return _linked_edit.textedit_function(cubin, function, edited_text, ctrl_mode=ctrl_mode, sched=sched,
                                              sched_default=sched_default)
    return _edit_kernel(cubin, edited_text, kernel=kernel, ctrl_mode=ctrl_mode, check_only=check_only,
                        check_fill=check_fill, allow_hazard=allow_hazard, allow_fence_reorder=allow_fence_reorder,
                        sched=sched, sched_default=sched_default, input_compiled=input_compiled)


def _edit_kernel(cubin, edited_text, *, kernel, ctrl_mode, allow_hazard, allow_fence_reorder,
                 sched, check_only=False, check_fill=True, sched_default=None, input_compiled=False,
                 before_apply=None):
    """Edit the private input. Return (None, None) if the caller declines the write."""
    if ctrl_mode not in CTRL_MODES:
        raise ValueError("ctrl_mode %r is not one of %s" % (ctrl_mode, "/".join(CTRL_MODES)))
    # a bad spelling, or a lowering the cubin's arch cannot run, refuses before any work
    choice = _sched.resolve_mode(sched, globals_=[sched_default] if sched_default else ())
    why = _sched.lowering_refusal(choice.sched, _direct_tools._sm_from_cubin(cubin))
    if why:
        raise _common.refusal("sched", why)

    from pathlib import Path as _P
    with _draft_project(cubin, kernel, edited_text) as (td, dumpdir, row, src, baseline, diff):
        if before_apply is not None and not before_apply(row["kernel"], diff):
            return None, None
        check_barrier_allocation(cubin, row["kernel"], edited_text)
        # a deleted row's control folds into its neighbours after dehumanize-text has dropped the row,
        # in a check too, so the check reads the rows the apply ships
        fold = None
        if diff is not None and diff["deleted_origins"]:
            fold = _deleted_runs(src, diff["deleted_origins"])
        # the deleted rows' neighbours whose control the text gives: pinned as written in every reading
        # of the text below, so none takes a fold
        seam_pins = sorted(_explicit_seam_rows(edited_text, fold[1])) if fold else []
        pin_argv = ["--pin-origins", ",".join(seam_pins)] if seam_pins else []
        edited_hsass = os.path.join(td, "edited.hsass")
        with open(edited_hsass, "w") as f:
            f.write(edited_text)
        ruled, mode_notes, junction_origins = None, None, set()
        if fold and check_only:
            # check mode pins every span, so which rows the apply's mode fills or pins is read from
            # that mode's own reading of the text, and so are the notes: an edited span auto ignores
            # reads as written here, but the apply folds into the compiler's word
            mode_jsonl = os.path.join(td, "fold_mode.sass.jsonl")
            _edit_cli._run_workflow(["dehumanize-text", edited_hsass, src, mode_jsonl,
                                     "--ctrl-mode", ctrl_mode] + pin_argv
                                    + (["--labels"] if row.get("labels") else []))
            ruled = _ruled_rows(mode_jsonl)
            mode_notes = _fold_deleted_rows(mode_jsonl, fold[1], ruled)
            # the rows whose stall the apply settles and pads: a window through one is the fill's
            _mw, mo, ma = _direct_jsonl._read_text_program_with_meta(_P(mode_jsonl))[:3]
            junction_origins = {"0x%x" % int(mo[i], 0) for i in _junction.marked_rows(ma)
                                if mo[i] != "new"}
        new_jsonl = os.path.join(td, "new.sass.jsonl")
        ctrl_report_path = os.path.join(td, "ctrl_report.json")
        # A check pins every written span for analysis. Only the requested mode
        # can say which controls the apply will actually use.
        dh_argv = ["dehumanize-text", edited_hsass, src, new_jsonl,
                   "--ctrl-mode", "check" if check_only else ctrl_mode] + pin_argv
        if not check_only:
            dh_argv.extend(["--report", ctrl_report_path])
        if row.get("labels"):
            dh_argv.append("--labels")
        _edit_cli._run_workflow(dh_argv)
        if mode_notes is not None:
            # the check's rows take the apply's folded control, so the check judges what ships
            _fold_deleted_rows(new_jsonl, fold[1], ruled, like=mode_jsonl)
            fold_notes = mode_notes
        else:
            fold_notes = _fold_deleted_rows(new_jsonl, fold[1], ruled) if fold else []
        # A byte-for-byte round trip has no moved address to prove. In particular
        # a compiler's system call may have a return the editor cannot re-aim.
        if (diff and diff["identical"]
                and _direct_jsonl._read_text_program_with_meta(_P(new_jsonl))[:2]
                == _direct_jsonl._read_text_program_with_meta(_P(src))[:2]):
            retargeted = new_jsonl
            ret_report = {"retargeted_branches": 0}
        else:
            retargeted = os.path.join(td, "retargeted.sass.jsonl")
            rt_argv = ["retarget-branches", new_jsonl, retargeted, "--strict", "--json",
                       *_resize.jump_table_argv(dumpdir, row, src)]
            if row.get("labels"):
                rt_argv.append("--labels")
            ret_report = _edit_cli._run_workflow(rt_argv).report("qrc-retarget-branches-v1")
        # a reorder across a fence (sass_sched.fast.row_fences), judged here so --check and the apply
        # agree and the words name this verb's override; apply-project judges it again
        rwords, rorigins = _direct_jsonl._read_text_program_with_meta(_P(retargeted))[:2]
        # what a deleted row wrote must not be read with nothing else writing it first
        defuse_warnings = _check_deleted_defs(fold, rwords, rorigins, row["kernel"])
        with open(os.path.join(dumpdir, row["bin"]), "rb") as f:
            fence_why = _sched.manual_reorder_crossing(rorigins, rwords, f.read(),
                                                       _direct_tools._sm_from_cubin(_P(cubin)))
        if fence_why is not None and not allow_fence_reorder and not check_only:
            # one refusal for both when the walk of the words this mode ships is cut too
            cut = (None if allow_hazard is True else _sched.words_walk_truncated(
                list(rwords), sm=_direct_tools._sm_from_cubin(_P(cubin)), label=row["kernel"]))
            also = (_gate.truncated_refusal(cut).args[0].split("refused: ", 1)[-1] if cut else None)
            raise _sched.fence_reorder_refusal(row["kernel"], fence_why,
                                               how="--allow-fence-reorder", also=also)
        if check_only:
            words, origins, attrs, _meta = _direct_jsonl._read_text_program_with_meta(_P(retargeted))
            unset = frozenset(i for i, a in enumerate(attrs) if _direct_attrs._attrs_have_sched_pending(a))
            sm_num = _direct_tools._sm_from_cubin(_P(cubin))
            # the pristine kernel vouches for the TRY_ALLOC drain windows it holds unchanged
            reference_words = _direct_jsonl._read_text_program_with_meta(_P(src))[0]
            report = _sched.sched_check_words(
                words, sm=sm_num, label=row["kernel"], origins=origins, unset_rows=unset,
                reference_words=reference_words)
            # the LDGSTS guard rows the edit removed or bypassed
            _ldgsts.flag_check(report, _resize.ldgsts_new(
                src, retargeted, arch=_resize.ldgsts_arch(cubin)))
            fills = unset
            if ctrl_mode in ("pins", "manual"):
                # the apply's own reading of the spans: it refuses what the apply refuses (a span-less
                # [NEW] row under manual) and names the rows a pins apply hands the scheduler; check mode
                # pins every span, so a finding there is pending, not a refusal
                pins_jsonl = os.path.join(td, "mode.sass.jsonl")
                _edit_cli._run_workflow(["dehumanize-text", edited_hsass, src, pins_jsonl,
                                         "--ctrl-mode", ctrl_mode, "--report", ctrl_report_path] + pin_argv
                                        + (["--labels"] if row.get("labels") else []))
                pattrs = _direct_jsonl._read_text_program_with_meta(_P(pins_jsonl))[2]
                sched_rows = frozenset(i for i, a in enumerate(pattrs)
                                       if _direct_attrs._attrs_have_sched_pending(a))
                # manual pins a changed span-less row at the compiler's word: only its own SCHED rows are
                # filled
                fills = sched_rows if ctrl_mode == "manual" else unset | sched_rows
            # a deleted run's junction row: the apply settles its stall and pads after it (a check's rows
            # copy the capped stall without the mark)
            fills = fills | frozenset(i for i, o in enumerate(origins)
                                      if o != "new" and "0x%x" % int(o, 0) in junction_origins)
            walk = None
            split_fills = None  # the list's split reads the gate's own fills
            gate_on = (words, origins, fills, report, ctrl_mode)
            if ctrl_mode == "auto":
                # auto ignores the edited spans: whether the walk is cut is read on the controls auto
                # ships
                auto_jsonl = os.path.join(td, "auto.sass.jsonl")
                auto_rt = os.path.join(td, "auto.retargeted.sass.jsonl")
                lab = ["--labels"] if row.get("labels") else []
                _edit_cli._run_workflow(["dehumanize-text", edited_hsass, src, auto_jsonl,
                                         "--ctrl-mode", "auto", "--report", ctrl_report_path] + pin_argv + lab)
                if fold:
                    _fold_deleted_rows(auto_jsonl, fold[1])
                _edit_cli._run_workflow(["retarget-branches", auto_jsonl, auto_rt, "--strict",
                                         *_resize.jump_table_argv(dumpdir, row, src)] + lab)
                awords, aorigins, aattrs = _direct_jsonl._read_text_program_with_meta(_P(auto_rt))[:3]
                cut = _sched.words_walk_truncated(awords, sm=sm_num, label=row["kernel"])
                walk = {"barrier_truncated": bool(cut), "barrier_error": cut}
                aunset = frozenset(i for i, a in enumerate(aattrs)
                                   if _direct_attrs._attrs_have_sched_pending(a))
                # the list's split takes the rows auto hands its scheduler (a moved row, say) as filled;
                # rows that do not line up with the check's prove nothing
                split_fills = fills | aunset if list(aorigins) == list(origins) else False
                if any(o != "new" and "0x%x" % int(o, 0) in seam_pins
                       and _direct_attrs._attrs_have_pin(a) for o, a in zip(aorigins, aattrs)):
                    # auto pinned a row beside a deleted one and the apply's hazard gate judges it, so
                    # the gate reads the words auto ships, where a span it ignores keeps the compiler's
                    # word, and judges them as pins would. The reply returns the check's own rows and not
                    # this copy's, so the list is not split
                    split_fills = False
                    arep = _sched.sched_check_words(
                        awords, sm=sm_num, label=row["kernel"], origins=aorigins, unset_rows=aunset,
                        reference_words=reference_words)
                    _ldgsts.flag_check(arep, _resize.ldgsts_new(
                        src, auto_rt, arch=_resize.ldgsts_arch(cubin)))
                    # auto's junction rows are the apply's to settle and pad, as above
                    gate_on = (awords, aorigins, aunset | frozenset(_junction.marked_rows(aattrs)),
                               arep, "pins")
            report["gate"] = check_gate(cubin, row["kernel"], *gate_on[:4], sm_num,
                                        ctrl_mode=gate_on[4], allow_hazard=allow_hazard, walk=walk,
                                        split_fills=split_fills)
            if fence_why is not None:
                # the apply refuses this edit before any fill; one refusal names both reasons when the
                # walk is cut too
                g = report["gate"]
                g["fence_reorder"] = fence_why
                if allow_fence_reorder:
                    g.setdefault("warnings", []).append(
                        "--allow-fence-reorder writes it anyway (stamped): " + fence_why)
                else:
                    also = (g["fix"] if g.get("verdict") == "refuse" and g.get("fix") else None)
                    msg = str(_sched.fence_reorder_refusal(
                        row["kernel"], fence_why, how="--allow-fence-reorder", also=also))
                    g["verdict"] = "refuse"
                    g["fix"] = msg
                    g.pop("kind", None)  # the fence finding refuses (exit 1)
                    g["hazards"] = [msg] + list(g.get("hazards") or [])
            info = {
                "kernel": row["kernel"], "n_before": row["instruction_count"],
                "n_after": len(words),
                "retargeted_branches": int(ret_report["retargeted_branches"]),
                "check": report,
                "fixed_layout": bool(diff and diff["fixed_layout"]),
                **_control_info(ctrl_report_path),
            }
            if diff is not None:
                info.update(added=diff["added"], changed=diff["changed"], deleted=diff["deleted"])
            info.update(_fold_report(fold_notes, defuse_warnings))
            # the check's own dict too, which is all a check reply carries
            report.update(_fold_report(fold_notes, defuse_warnings))
            offer = report["gate"].get("verdict") == "refuse" or info["spans_ignored"]
            if (check_fill and report.get("ok") is True and report["gate"].get("verdict") == "ok"
                    and not (diff is not None and diff["identical"])):
                fill = _check_fill(
                    cubin, edited_text, report["gate"], kernel=row["kernel"], ctrl_mode=ctrl_mode,
                    allow_hazard=allow_hazard, allow_fence_reorder=allow_fence_reorder, sched=sched,
                    sched_default=sched_default, input_compiled=input_compiled)
                # The pin list belongs with the other control fields. Send it only once, even for a large edit.
                if changes := fill.pop("pinned_rows_changed", None):
                    info["pinned_rows_changed"] = changes
                    offer = True
                if not fill["ok"]:
                    # The fill saw the apply's own refusal, including any metadata restriction.
                    offer = fill.pop("force_words_available", False)
                report["fill"] = fill
            if offer and ("fill" not in report or report["fill"]["ok"]):
                from kerneltools.sassedit import force_words
                gate = report["gate"]
                refusal = _common.refusal(gate.get("kind", "hazard"), gate.get("fix", ""))
                offer = force_words.can_retry(baseline, edited_text, refusal, diff, row["kernel"])
            # A pin alone can change the draft without changing any instruction as written.
            info["force_words_available"] = bool(offer and words != reference_words)
            return None, info
        ctrl_report = _control_info(ctrl_report_path)
        # the compiler's word per origin, to count the control words the apply rewrote (a full refill
        # rewrites the kernel: E4-2)
        pristine = {o: w for o, (w, _s, _a) in _direct_text._source_jsonl_rows(_P(src)).items()}
        final_origins = [o if o == "new" else "0x%x" % int(o, 0)  # _source_jsonl_rows' spelling
                         for o in _direct_jsonl._read_text_program_with_meta(_P(retargeted))[1]]
        # the LDGSTS guard: refuses unless allow_hazard is True (None too)
        guard = _resize.ldgsts_gate(src, retargeted, allow_hazard=allow_hazard,
                                    arch=_resize.ldgsts_arch(cubin))
        # the words as written, before the apply fills any row
        written, written_origins = _direct_jsonl._read_text_program_with_meta(_P(retargeted))[:2]
        shutil.copyfile(retargeted, src)
        patched = os.path.join(td, "patched.cubin")
        # --oracle-gate: apply-project judges the bytes it wrote, so its writer can record them verified
        # (apply.py _record_output); its `verdict` and `gate` facts ride in info for the caller's write
        apply_argv = ["apply-project", dumpdir, patched, os.path.join(td, "redump"), "--oracle-gate"]
        # a reorder across a fence is refused by apply-project unless the caller opts in
        if allow_fence_reorder:
            apply_argv += ["--sched-allow-fence-reorder"]
        all_pinned = bool(ctrl_report.get("pinned_rows")) and not any(
            _direct_attrs._attrs_have_sched_pending(a)
            for a in _direct_jsonl._read_text_program_with_meta(_P(retargeted))[2])
        # a pinned row beside a deleted control-bearing one (a span the text gives, or any row under
        # manual) took no fold, so the hazard gate judges the seam whatever allow_hazard says: None
        # leaves only the pins of an edit that deletes no such row to the advisory check
        gated = allow_hazard is not None or fold is not None
        # the preset the person asked for: the advisory floor check below judges the words by its floors
        asked = choice
        # every changed row pinned and the hazard gate below judging them: exact, so the gate decides
        # (allow_hazard None runs no gate, so the preset stays the check)
        choice = _sched.pinned_choice(choice, all_pinned=all_pinned, gated=gated)
        exact = choice.mode == "exact"
        apply_argv += ["--sched-mode", choice.mode]
        # a lowering's grant: apply-project writes its below_contract label into the verdict store,
        # and this result carries it (sched.below_contract)
        grant = (_sched.unsafe_grant("kbox sass text-edit (kerneltools.sassedit.textedit): apply-project "
                                     "records the below_contract label, and the result carries it")
                 if choice.sched.lowerings else None)
        def run_apply(argv):
            with _sched.allow_unfilled_ldgsts(allow_hazard is True), _sched.walk_judged_by_caller():
                return _edit_cli._run_workflow(argv, unsafe_measured=grant)
        try:
            applied = run_apply(apply_argv)
        except ValueError as exc:
            applied = None
            if input_compiled and choice.mode == COMPILED_INPUT_PRESET and not all_pinned:
                # the edit refused as any text edit's does. Its input is the compiler's own output, so the
                # same apply runs once more from a fresh dump, this time keeping the compiler's own pairs
                # (COMPILED_INPUT_FLAGS). An edit that applies without them never comes here, so its bytes
                # and its verdict stay as they were; a second try that refuses or fails in any way answers
                # with the first one's words. An edit whose changed rows are all pinned never tries again,
                # whatever preset it names: its words are the person's, and the hazard gate judges them.
                with contextlib.suppress(Exception):
                    dumpdir = os.path.join(td, "dump_compiled")
                    _edit_cli._run_workflow(["dump", cubin, dumpdir])
                    src, patched = os.path.join(dumpdir, row["sass"]), os.path.join(td, "patched_compiled.cubin")
                    shutil.copyfile(retargeted, src)
                    applied = run_apply(["apply-project", dumpdir, patched, os.path.join(td, "redump_compiled"),
                                         *apply_argv[4:], *COMPILED_INPUT_FLAGS])
            if applied is None:
                better = _apply_refusal(exc, retargeted, cubin, bool(ctrl_report.get("pinned_rows")))
                if better is None:
                    raise
                raise better from None
        data = _edit_cli.read_file(patched)
        if applied.facts.get("sched_nop_pads"):
            # the fill added NOP rows: the origins come from the applied workspace
            final_origins = [o if o == "new" else "0x%x" % int(o, 0)
                             for o in _direct_jsonl._read_text_program_with_meta(_P(src))[1]]
        src_data = _edit_cli.read_file(cubin)
        final_words = _gate.kernel_words(data, row["kernel"])
        sm_num = _direct_tools._sm_from_cubin(_P(cubin))
        sched_verify = None
        if ctrl_report.get("pinned_rows"):
            # pinned words were written as spelled: the floor check of the preset the person asked for
            # rides along as an advisory, never a gate (the user owns these rows)
            try:
                full = floor_check(data, row["kernel"], sm_num, asked.mode)
                sched_verify = {k: full.get(k) for k in
                                ("ok", "error", "summary", "hazards", "infeasibilities",
                                 "barriers", "elapsed_ms", "barrier_error",
                                 "barrier_truncated") if k in full}
                # only rows with a finding ride along, each marked against the same check on the input:
                # rows the edit made short come first (E4-3: a user's short pin sat 8th among NVIDIA's
                # own findings)
                all_rows = full.get("rows") or []
                findings = [r for r in all_rows if r["verdict"] != "ok"]
                _mark_baseline(findings, final_origins, len(all_rows),
                               floor_check(src_data, row["kernel"], sm_num, asked.mode).get("rows") or [])
                # the input's own pair: baseline matches the consumer only, so every row back to the
                # producer must be an input row in its own order whose whole word, its control word
                # included, the apply left as the input had it
                if findings:
                    kept = {o for o, w in zip(final_origins, final_words) if o in pristine and w == pristine[o]}
                    _mark_input_pairs(findings, [r.get("text") for r in all_rows], final_origins, final_words, kept)
                findings.sort(key=lambda r: r["baseline"])
                sched_verify["rows"] = findings
                sched_verify["new_findings"] = sum(1 for r in findings if not r["baseline"])
                if findings:
                    # the preset that judged them; the other presets' checks are a separate ask
                    # (preset_floor_checks), so an apply costs what one check costs
                    sched_verify["preset"] = asked.mode
            except Exception as exc:  # advisory: never break the apply
                sched_verify = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        stamp: dict = {}  # hazards_unchecked records an allowed write of a truncated walk
        hazards = guard + _applied_hazards(
            src_data, row["kernel"], sm_num, final_words, final_origins,
            pinned=(gated or exact) and bool(ctrl_report.get("pinned_rows")), exact=exact,
            advisory=sched_verify, allow_hazard=allow_hazard, stamp=stamp)
    n_after = len(final_words)
    # every kept row whose control word the apply rewrote: a full refill changes rows the edit never
    # named, and the reply lists them (climb_mem: "2 row(s) filled" while 29 of 200 changed). Without
    # a diff every row counts as untouched.
    named = set(diff["named_origins"]) if diff is not None else set()
    rewritten_rows = [
        {"row": i, "origin": o, "edited": o in named,
         "before": _ctrl.span(pristine[o]), "after": _ctrl.span(w)}
        for i, (o, w) in enumerate(zip(final_origins, final_words))
        if o in pristine and (w & _ctrl.CTRL_MASK) != (pristine[o] & _ctrl.CTRL_MASK)]
    ctrl_rewritten = len(rewritten_rows)
    if sched_verify and sched_verify.get("rows") and len(final_origins) == n_after:
        _mark_placed_by(sched_verify["rows"], final_origins, final_words, pristine, written, written_origins,
                        set(ctrl_report.get("pinned_rows") or ()))
    nop_pads = [r for f in applied.facts.get("sched_nop_pads") or ()
                if f.get("kernel") in (None, row["kernel"]) for r in f.get("rows") or ()]
    # apply-project reports which rows the scheduler filled and which tier landed
    sched_fills = applied.facts.get("sched") or []
    sm = sched_fills[0] if sched_fills else None
    info = {
        "kernel": row["kernel"],
        "n_before": row["instruction_count"],
        "n_after": n_after,
        "retargeted_branches": int(ret_report["retargeted_branches"]),
        "scheduling": "sass_sched" if sm else "control-preserved",
        "scheduled_rows": int(sm["rows"]) if sm else 0,
        "sched_tier": sm["tier"] if sm else None,
        # kept rows whose control word differs from the compiler's
        "ctrl_words_rewritten": ctrl_rewritten,
        "ctrl_rewritten_rows": rewritten_rows,
        # NOP rows the fill added, in the shipped layout
        "nop_pads": nop_pads,
        # modifier-only rows that kept the compiler's word, verified
        "seed_kept_rows": sorted({r for f in applied.facts.get("sched_seed_kept") or ()
                                  for r in f.get("rows") or ()}),
        "fixed_layout": bool(diff and diff["fixed_layout"]),
        **ctrl_report,
        "sched_raised": _resize.sched_raised(applied.facts.get("sched_raised")),
        **({"sched_law_kept": _resize.sched_law_kept(applied.facts["sched_law_kept"])}
           if applied.facts.get("sched_law_kept") else {}),
        "pinned_rows_changed": _changed_pins(ctrl_report["pinned_rows"], written, final_words, nop_pads),
        **({"sched_verify": sched_verify} if sched_verify is not None else {}),
        **({"hazards": hazards} if hazards else {}),
        **stamp,
        # apply-project's verdict, and its oracle gate's judgement (pass it to gated_write as judged)
        "verdict": applied.facts.get("verdict"),
        # the --allow-fence-reorder stamp
        **({"fence_reorder_allowed": applied.facts["fence_reorder_allowed"]}
           if applied.facts.get("fence_reorder_allowed") else {}),
        "oracle_gate": applied.facts.get("gate"),
        # the apply raised the declared register count (regbudget.py)
        **({"regcount_raised": applied.facts["regcount_raised"]}
           if applied.facts.get("regcount_raised") else {}),
        # the functions the hidden-descriptor gate judged and those it did not, with why
        **({"hidden_desc": applied.facts["hidden_desc"]} if applied.facts.get("hidden_desc") else {}),
        # the preset that ran, where it came from, and a lowering's label
        "sched": _sched.edit_report(choice, applied.facts),
    }
    if diff is not None:
        info.update(added=diff["added"], changed=diff["changed"], deleted=diff["deleted"])
    info.update(_fold_report(fold_notes, defuse_warnings))
    _session.note("sched_preset", info["sched"])
    return data, info


# the words of an apply the box could not finish (a timeout, a tool that did not run or load), which
# say nothing about the edit; they win over a refusal's kind, as KernelScope's apply-refusal code reads
# "unavailable"
_TRIAL_NOT_FINISHED = ("unavailable", "failed to load", "failed to run", "returned no verdict",
                       "ran longer than")
# the scheduler's own refusal words, for a refusal the apply raised without a kind
_TRIAL_SCHED_WORDS = ("scheduler-of-record", "found no valid schedule", "needs spacing >=")
_TRIAL_COST = "ran the full apply; about as long as an apply"
#: the words before an unfinished trial's own error, here and in linked_edit.check_function
_TRIAL_UNFINISHED = "the check's trial apply did not finish, so it cannot say what the apply does: "


def _trial_refuses(exc) -> bool:
    """Whether the trial apply's ValueError refuses the edit, rather than the box failing to finish
    the apply: a refusal of a known kind, or one in the scheduler's words."""
    text = str(exc)
    if getattr(exc, "_kbox_workspace_lost", False) or any(w in text for w in _TRIAL_NOT_FINISHED):
        return False
    # stale_reuse and reuse_unnamed_bit are the plan's .reuse check (reuse_cache.clear_stale): a stale flag it may
    # not clear on a RAW= or pinned row, or a set reuse bit no port names. reuse_check_unavailable is not here:
    # the check could not load, which says nothing of the edit
    return (getattr(exc, "kind", None) in ("hazard", "sched", "registers", "oracle", "stale_reuse",
                                           "reuse_unnamed_bit")
            or any(w in text for w in _TRIAL_SCHED_WORDS))


def _check_fill(cubin, edited_text, gate, **apply_kw) -> dict:
    """Run the apply a check answers for and drop its bytes, so the check's ``ok`` also means the
    scheduler of record found a schedule and every gate the apply runs passed. The hazard gate alone
    said ok to edits whose apply then found no schedule. A refusal turns ``gate`` into the apply's
    refusal, and an apply the box could not finish (a timeout, a lost workspace) turns it unavailable.
    The caller's own steps after the apply (a register-count stamp, its write) do not run here. The
    trial keeps nothing (rsi_core.serve_mode.keep_nothing), so a check still records no verdict, not
    even for an import whose own check is due again, and so it fills no shared memo either. Where the
    caller may keep RAM memos (serve_mode.memo_in_ram), its fills stay in this process for the apply
    that follows on the same input (sched._kept_fill). It runs on the caller's session, so it reuses
    that session's caches rather than warming a new one."""
    from rsi_core import serve_mode
    started = time.monotonic()

    def spent():
        # every reply says what the check cost, so an agent iterating on a big kernel knows a check
        # is an apply
        return {"cost": _TRIAL_COST, "elapsed_ms": int((time.monotonic() - started) * 1e3)}
    try:
        with _session.bound(_session.current()), \
                serve_mode.request_scope(True, memory=serve_mode.memo_in_ram()):
            _data, applied = textedit_cubin(cubin, edited_text, **apply_kw)
    except ValueError as exc:
        why = str(exc)
        kind = getattr(exc, "kind", None)
        # the hazard gate's ok view (as written, allowed) no longer describes the verdict
        gate.pop("as_written", None)
        gate.pop("allowed", None)
        gate.pop("kind", None)
        if kind != _gate.TRUNCATED_KIND and not _trial_refuses(exc):
            gate.update(verdict="unavailable", error=_TRIAL_UNFINISHED + why)
            return {"ok": False, "refused": False, "error": why, **spent()}
        # the fix is the apply's own refusal, without the "refused: " every reader puts before a fix,
        # and it is the only hazard listed, because the gate said ok and so its findings refused nothing
        fix = why[len("refused: "):] if why.startswith("refused: ") else why
        gate.update(verdict="refuse", fix=fix, hazards=[fix])
        if kind == _gate.TRUNCATED_KIND:
            # a walk cut after the fill is unavailable (exit 2), as the check's own cut walk is
            gate["kind"] = kind
        return {"ok": False, "refused": True, "error": why,
                **({"force_words_available": True} if getattr(exc, "force_words_available", False) else {}),
                **spent()}
    return {"ok": True, "scheduling": applied["scheduling"],
            "scheduled_rows": applied["scheduled_rows"], "sched_tier": applied["sched_tier"],
            **{k: applied[k] for k in ("hazards", "pinned_rows_changed") if applied.get(k)}, **spent()}


def _control_effects(info):
    """The requested controls an ordinary check or apply did not keep."""
    return {k: info[k] for k in ("spans_ignored", "pinned_rows_changed") if info.get(k)}


def _control_info(report_path):
    """Read the selected mode's report for checks and applies at either scope."""
    with open(report_path) as f:
        report = json.load(f)
    return {
        "ctrl_mode": report["mode"],
        "pinned_rows": report["pinned_rows"],
        "ctrl_changed": report["ctrl_changed"],
        "spans_ignored": report["spans_ignored"],
        "reordered_rows": report.get("reordered_rows", 0),
    }


def _changed_pins(pins, written, shipped, pads=()):
    """Pins are in draft order. The fill can add waits to them and insert NOPs ahead of them."""
    if not pins or len(written) + len(pads) != len(shipped):
        return []
    changed = []
    offset = 0
    for row in pins:
        # plan.py reports pads in increasing order in the final layout.
        while offset < len(pads) and pads[offset] <= row + offset:
            offset += 1
        after = row + offset
        if (written[row] ^ shipped[after]) & _ctrl.SCHED_MASK:
            changed.append({"row": row, "written": _ctrl.span(written[row]), "shipped": _ctrl.span(shipped[after]),
                            **({"shipped_row": after} if offset else {})})
    return changed


def _truncated_gate(out: dict, report: dict, allow_hazard) -> dict:
    """``check_gate``'s verdict when the walk was cut at its visit cap: the apply refuses (exit 2)
    unless --allow-hazard, which writes it UNCHECKED. A finding's refusal (exit 1) comes first."""
    why = report.get("barrier_error") or _sched.truncated_why()
    # the refusal's words without "refused: ", which the CLI's line adds
    cut = _gate.truncated_refusal(why).args[0].split("refused: ", 1)[-1]
    out["hazards"] = list(out.get("hazards") or ()) + [cut]
    out["truncated"] = why
    if allow_hazard is True:
        out.update(verdict="ok", as_written="refuse", allowed=True,
                   fix=out.get("fix") or cut, hazards_unchecked=why)
    elif out["verdict"] != "refuse":
        out.update(verdict="refuse", fix=cut, kind=_gate.TRUNCATED_KIND)
    return out


def check_gate(cubin, kernel, words, origins, unset, report, sm, ctrl_mode="pins",
               allow_hazard=None, walk=None, split_fills=None) -> dict:
    """What the apply's hazard gate says about the edited words taken as written, so ``--check`` and the
    apply agree: ``{verdict, fix, hazards, pending, input, warnings}``. A finding counts when an
    edited row sits in its window and the input did not carry it; one whose window holds a row the
    scheduler fills (``unset``) is ``pending``. ``auto`` pins nothing, so a refusal there becomes
    ``ok`` with ``as_written`` = ``refuse``; so does one ``allow_hazard`` lets through. The LDGSTS fill
    rule and a walk cut at its visit cap (read from ``walk`` when given) refuse in every mode.
    ``split_fills``: the rows the list's split (:func:`_mark_check_rows`) takes as filled when the apply's
    scheduler fills more than ``unset`` (auto's own SCHED rows), or False for no split; no verdict reads it."""
    ldg = [_ldgsts.fix_line(f["why"]) for f in report.get("ldgsts_guard") or ()]
    walk = report if walk is None else walk
    why = _sched_check._check_error(report)
    if why and _sched.walk_truncated(walk):
        # the walk was cut and the check failed too: the apply refuses the cut first
        return _truncated_gate({"verdict": "refuse" if ldg else "ok", "fix": ldg[0] if ldg
                                else None, "hazards": ldg, "pending": [], "input": [],
                                "warnings": ["the scheduler of record's check did not "
                                             "complete here: %s" % why]},
                               walk, allow_hazard)
    if why:
        if ldg:  # the apply refuses on the fill rule before the scheduler's check runs
            out = {"verdict": "refuse", "fix": ldg[0], "hazards": ldg, "pending": [],
                   "input": [], "warnings": ["the scheduler of record's check did not run "
                                             "here: %s" % why]}
            if allow_hazard is True:
                out.update(verdict="ok", as_written="refuse", allowed=True)
            return out
        return {"verdict": "unavailable", "error": why}
    from kerneltools.sassedit import verdict as _verdict
    base_data = _edit_cli.read_file(cubin)
    before = _gate.kernel_words(base_data, kernel)
    # the compiler's own untouched output: its report also names the pairs accepted as its own schedule
    own = _verdict.compiled(base_data)
    # the input's own check: the same report when the words did not change
    same = list(words) == list(before) and not unset
    base_rep = report if same else \
        _sched.sched_check_words(before, sm=sm, label=kernel, want_scheduler=False, compiled_own=own)
    # the report that names the accepted pairs: only the list shown below reads it, never the gate
    own_rep = base_rep if not (own and same) else \
        _sched.sched_check_words(before, sm=sm, label=kernel, want_scheduler=False, compiled_own=True,
                                 compiled_diagnostics=True, compiled_cubin=base_data)
    if not same and split_fills is not False:
        # the list's split, which no gate reads; the untouched kernel's list stays as it is
        _mark_check_rows(report, words, origins, unset if split_fills is None else split_fills,
                         before, base_rep)

    def origin_of(i):
        o = origins[i] if 0 <= i < len(origins) else "new"
        try:
            k = int(str(o), 0) // 16
        except ValueError:
            return None
        return k if 0 <= k < len(before) else None

    edited = _sched.edited_rows(before, words, origin_of)
    res = _sched.pinned_edit_hazards(before, words, sm=sm, label=kernel, edited=edited,
                                     origin_of=origin_of, after_report=report,
                                     before_report=base_rep)
    rows = res.get("rows") or [r.get("text") or "" for r in report.get("rows") or []]
    ctl = _gate._word_ctl(words)
    out = {"verdict": "ok", "fix": None, "hazards": [], "pending": [], "input": [], "warnings": []}
    if not _sched_check._check_error(base_rep):
        base_rows = [r.get("text") or "" for r in base_rep.get("rows") or []]
        listed = base_rep if _sched_check._check_error(own_rep) else own_rep
        found = _sched.check_findings(base_rep)
        if listed is not base_rep:
            # The reference in base_rep can vouch for a TRY_ALLOC drain.
            # The compiled diagnostic can add ordinary dependencies.
            fields = ("kind", "producer", "consumer", "reg", "floor", "achieved")
            base_dependencies = {tuple(f[field] for field in fields) for f in found}
            found.extend(f for f in _sched.check_findings(listed)
                         if f["kind"] in ("raw", "war", "waw")
                         and tuple(f[field] for field in fields) not in base_dependencies)
        findings, n_own = _sched_check.compiled_own_findings(listed, found)
        out["input"] = [_gate._hazard_line(f, base_rows, ctl=_gate._word_ctl(before)) for f in findings]
        n_routed = _sched_check.compiled_own_routed(listed, found)
        if n_own:
            out["input_own_accepted"] = n_own
        if n_routed:
            out["input_own_routed"] = n_routed
    if not res["ok"]:
        # the apply writes with a warning here: nothing proves the edit wrong
        out["warnings"].append("findings NOT verified against the input: %s" % res["error"])
        out["warnings"] += ["UNVERIFIED: " + _gate._hazard_line(f, rows, ctl=ctl)
                            for f in res.get("unverified") or ()]
    cfg: dict = {}
    ldg_rows = {f["idx"] for f in report.get("ldgsts_guard") or ()}
    for f in res.get("hazards") or ():
        if f["kind"] == _sched.LDGSTS_FILL_KIND and f["consumer"] in ldg_rows:
            continue  # the fill rule's line above already names this LDGSTS
        # the gate's window rule; a wait the words lack is pending whenever the apply fills a row at all
        # (its fill adds waits to every row), and a filled row closes a finding only when every path runs
        # through it
        filled = bool(unset) and f.get("as_written")
        key = ("pending" if filled or _sched.window_touches(f, sorted(unset), rows, cfg,
                                                            every=True)
               else "hazards")
        out[key].append(_gate._hazard_line(f, rows, ctl=ctl))
    # an unencodable control word is an `encoding` finding of the same check, counted the same way
    if out["hazards"]:
        out["verdict"], out["fix"] = "refuse", out["hazards"][0]
        if ctrl_mode == "auto":
            out["verdict"], out["as_written"] = "ok", "refuse"
    if ldg:
        out["hazards"] = ldg + out["hazards"]
        out["verdict"], out["fix"] = "refuse", ldg[0]
    if out["verdict"] == "refuse" and allow_hazard is True:
        out["verdict"], out["as_written"], out["allowed"] = "ok", "refuse", True
    if _sched.walk_truncated(walk):
        return _truncated_gate(out, walk, allow_hazard)
    if res.get("unchecked") and out["verdict"] == "ok" and ctrl_mode != "auto":
        # the words' own waits were not walked: this check cannot say ok
        return {"verdict": "unavailable", "error": "the words' own scoreboard waits were "
                "not checked: %s" % res["unchecked"]}
    return out


def _apply_refusal(exc, retargeted, cubin, pinned):
    """The apply-project refusal of a text edit as the gate's one-line fix (kind ``hazard``), or None:
    the ``sched_refusal`` fact holds the records deduped across the ladder's tiers."""
    from pathlib import Path as _P

    rec = (getattr(getattr(exc, "result", None), "facts", None) or {}).get("sched_refusal")
    if not rec or not (rec.get("infeasibilities") or rec.get("pin_violations")):
        return None
    try:
        words = _direct_jsonl._read_text_program_with_meta(_P(retargeted))[0]
        texts = _sched.decode_texts(words, _direct_tools._sm_from_cubin(_P(cubin)))
    except Exception:  # the refusal stands on its own words
        return None
    # nvidia_mimicry refuses an S4 the edit adds at the WAR floor too; dropping floor_met left no line to
    # render
    found = _sched.check_findings({"infeasibilities": rec.get("infeasibilities") or [],
                                   "rows": [{"text": t} for t in texts]}, floor_met=True)
    lines = _gate._distinct_lines(_gate._lead_first(found), texts,
                                      ctl=_gate._word_ctl(words))
    lines += ["pin audit: %s" % v for v in rec.get("pin_violations") or ()]
    if not lines:
        return None
    tiers = ", ".join(rec.get("tiers") or ()) or "every tier"
    if pinned:
        why = ("the scheduler of record found no valid schedule around the rows pinned as "
               "written (tiers tried: %s)" % tiers)
        tail = ("Change the spans the fix names, or pin fewer rows (--ctrl-mode auto lets the "
                "scheduler place every changed row); --allow-hazard does not bypass this: the "
                "apply cannot place the other rows around these pins")
    else:
        why = ("the scheduler of record found no valid schedule for the changed rows (tiers "
               "tried: %s)" % tiers)
        tail = "Change the rows the fix names; the full refusal is in the kbox_sass log"
    return _gate.hazard_refusal(lines, why=why, tail=tail)


def _mark_baseline(findings, final_origins, n_final, base_rows):
    """Mark an advisory finding ``baseline`` only when the input had it (text and reason) on the same
    source row, by origin; matching by text alone hid an edit's new short row once the old one went."""
    aligned = len(final_origins) == n_final

    def shipped_origin(k):
        return final_origins[k] if aligned and 0 <= k < n_final else "new"
    base = collections.Counter(
        ("0x%x" % r["addr"], r.get("text"), _by_origin(r.get("why"), lambda k: "0x%x" % (16 * k)))
        for r in base_rows if r["verdict"] != "ok")
    for r in findings:
        idx = r.get("idx")
        origin = shipped_origin(idx) if idx is not None else "new"
        k = (origin, r.get("text"), _by_origin(r.get("why"), shipped_origin))
        r["baseline"] = origin != "new" and base[k] > 0
        if r["baseline"]:
            base[k] -= 1


def _mark_placed_by(rows, final_origins, final_words, pristine, written, written_origins, pinned):
    """Give each flagged row ``placed_by``, who wrote its control word (its reuse bits aside, which move no
    dependency, as ``pinned_rows_changed`` reads it): "input" when it is the input's own word (a pin of
    that same word too), "you" for a pin that shipped as written (``written``: the
    words as written), "scheduler" for any other word (the fill's, or a pin the fill added waits to).
    ``pinned`` numbers the rows as written, before any NOP pad, so a kept row's pin is found by its
    origin, and a new row's only when no pad moved the rows; a new row in a padded apply gets none."""
    pre = [o if o == "new" else "0x%x" % int(o, 0) for o in written_origins]
    pin_of = {pre[j]: j for j in pinned if 0 <= j < len(pre) and pre[j] != "new"}  # origin -> written row
    for r in rows:
        i, o = r["idx"], final_origins[r["idx"]]
        if o in pristine and not (final_words[i] ^ pristine[o]) & _ctrl.SCHED_MASK:
            r["placed_by"] = "input"
            continue
        if o == "new" and len(pre) != len(final_words):
            continue
        j = pin_of.get(o) if o != "new" else i if i in pinned else None
        as_written = j is not None and not (final_words[i] ^ written[j]) & _ctrl.SCHED_MASK
        r["placed_by"] = "you" if as_written else "scheduler"


# the rows a reason names: a dependency's "dep P->C", or a spacing short of its floor
_DEP_ROWS = re.compile(r"(\bdep (?:[^\s>]+ )?)(\d+)->(\d+)")
_SHORT_SPACING = re.compile(r"^(\S+) .*: spacing (\d+) < floor ")


def _by_origin(why, origin_of) -> tuple:
    """The reasons with each "dep P->C" row number spelled as that row's origin, so one pair reads the
    same in the input and in an edit that moved it by adding or deleting a row above it."""
    return tuple(_DEP_ROWS.sub(lambda m: "%s%s->%s" % (m.group(1), origin_of(int(m.group(2))),
                                                      origin_of(int(m.group(3)))), w)
                 for w in why or ())


def _input_pair(r, final_origins, stalls, kept, leaders) -> bool:
    """Whether each reason of the finding ``r`` spans rows, from its producer to its consumer, that are
    the input kernel's own rows in their own order, each with the input's whole word (``kept``: their
    origins), so that the input's finding on the same row in the same words is this very pair. No row
    after the first may start a block (``leaders``, None when unknown), so the rows are straight-line
    code: nothing lands on them, and control leaves them only past the consumer. Every way from the
    producer to the consumer then runs down these rows and through no other. (A path that left them from
    a branch in their middle could come back above the producer through an edited row and, with the
    producer predicated off that time, reach the consumer.) A spacing names no
    producer row, so its window is every row the spacing reaches back to (and the stall-0 rows above
    them), and one more.
    When the rows the spacing reaches back to (with their stall-0 rows) start at row 0 already, there is no
    row above them to be the one more, so row 0 may not be a leader either.
    A reason that names neither, or a loop-carried one (a "-loop" spacing, or a dependency whose
    producer is not above its consumer), proves nothing."""
    c = r["idx"]
    whys = [w for w in r.get("why") or () if not w.startswith("advisory")]
    if not whys:
        return False
    for w in whys:
        m = _DEP_ROWS.search(w)
        if m:
            lo, hi = int(m.group(2)), int(m.group(3))
            if lo >= hi:
                return False
            hi = max(hi, c)
            if leaders is None or any(k in leaders for k in range(lo + 1, hi + 1)):
                return False
        else:
            m = _SHORT_SPACING.match(w)
            if m is None or m.group(1).endswith("-loop"):
                return False
            need, lo, hi = int(m.group(2)), c, c
            while lo > 0 and need > 0:
                lo -= 1
                need -= stalls[lo]
            if need > 0:
                return False  # no row above is that far back, so the producer came by a transfer
            while lo > 0 and stalls[lo - 1] == 0:
                lo -= 1
            # no row of the window may be a leader; the row above it (stall >= 1) may, since a path in there
            # comes later than the spacing, but row 0 has no row above it
            if leaders is None or any(k in leaders for k in range(lo, hi + 1)):
                return False
            lo = max(lo - 1, 0)
        if not _input_rows(final_origins, lo, hi, kept):
            return False
    return True


def _mark_input_pairs(findings, texts, final_origins, words, kept) -> set | None:
    """Give each finding (already marked ``baseline``) ``input_pair``, whether it is the input's own pair
    (:func:`_input_pair`). ``texts`` and ``words`` are the checked kernel's rows, and ``kept`` the origins
    of its rows that hold the input's whole word. Returns the block leaders it read, None when it read none."""
    stalls = [_ctrl.get(w, "stall") for w in words]
    # only a baseline finding reads the block leaders, so only one builds the call graph
    leaders = _block_leaders(texts) if any(r["baseline"] for r in findings) else None
    for r in findings:
        r["input_pair"] = bool(r["baseline"] and _input_pair(r, final_origins, stalls, kept, leaders))
    return leaders


def _mark_check_rows(report, words, origins, unset, before, base_rep) -> None:
    """The list's split for a check of a text that changes the kernel: mark each finding of the check's
    rows ``baseline`` and ``input_pair``, as the apply's advisory check marks its own, against the input
    kernel's check ``base_rep``. ``before`` are the input's words by row, and a row the apply's scheduler
    fills (``unset``) is not the input's row. It is a fact about rows for the list: no gate reads it, it
    calls no finding safe, and a failure here marks nothing."""
    rows = report.get("rows") or []
    try:
        findings = [r for r in rows if r.get("verdict") != "ok"]
        if not findings or _sched_check._check_error(base_rep):
            return
        final_origins = [o if o == "new" else "0x%x" % int(str(o), 0) for o in origins]
        kept = {o for i, (o, w) in enumerate(zip(final_origins, words))
                if i not in unset and o != "new" and int(o, 16) // 16 < len(before)
                and w == before[int(o, 16) // 16]}
        _mark_baseline(findings, final_origins, len(rows), base_rep.get("rows") or [])
        _mark_input_pairs(findings, [r.get("text") for r in rows], final_origins, words, kept)
    except Exception:  # noqa: BLE001 - a list's split never costs the check its verdict
        for r in rows:
            r.pop("baseline", None)
            r.pop("input_pair", None)


def _block_leaders(texts) -> set | None:
    """The rows that start a block, read from the scheduler's own call graph of the check's texts
    (sched_check._call_graph: branch and call targets, the returns sass_sched.retaddr proves for each RET,
    BSYNC resumes, a collective region's way back): every row control lands on other than from the row
    above (every successor of a row but the next one), and the row below every row control can leave
    other than to the row below. None when that graph is unproven (a jump table whose landings no record
    in scope names, say), or when the kernel holds an absolute call, whose return the graph takes on
    trust (it reads it as going past itself), so no run of rows is known to be straight-line code."""
    if any(_sched_check._opcode(t or "").startswith("CALL.ABS") for t in texts):
        return None
    try:
        graph = _sched_check._call_graph([t or "" for t in texts])
    except Exception:  # an advisory proof: a graph that cannot be built proves nothing
        return None
    if graph is None:
        return None
    landings = {y for k, ys in graph.items() for y in ys if y != k + 1}
    after_a_transfer = {k + 1 for k, ys in graph.items() if any(y != k + 1 for y in ys)}
    return landings | after_a_transfer


def _input_rows(final_origins, lo, hi, kept) -> bool:
    """Shipped rows lo..hi are input rows in their own order, each with the input's whole word."""
    if not 0 <= lo <= hi < len(final_origins) or final_origins[hi] == "new":
        return False
    top = int(final_origins[hi], 16)
    return all(o in kept and int(o, 16) == top - 16 * (hi - k)
               for k, o in ((k, final_origins[k]) for k in range(lo, hi + 1)))


def floor_check(blob: bytes, kernel: str, sm, preset: str) -> dict:
    """``preset``'s floor check of ``kernel``'s control words in the cubin ``blob``, as they are written:
    the advisory after a pinned apply, and each preset of :func:`preset_floor_checks`. A lowering's
    engine loads under a grant that names this check, which writes nothing."""
    words = [int.from_bytes(e, "little") for _i, _o, e in _cubin.CubinText(blob).instructions(kernel)]
    opts = {} if preset == _sched.DEFAULT_SCHED_MODE else {"mode": preset}
    if _sched.parse_mode(preset).lowerings:
        opts["unsafe_measured"] = _sched.unsafe_grant(
            "kbox sass text-edit's advisory floor check, which writes nothing")
    return _sched.sched_check_words(words, sm=sm, label=kernel, want_scheduler=False, **opts)


def preset_floor_checks(blob: bytes, kernel: str) -> dict:
    """Which product presets' floor checks flag each row of ``kernel`` in the cubin bytes ``blob``, for
    KernelScope's separate ``sched_presets`` ask after an apply whose own check (its preset only) found
    something; no apply runs this. ``rows``: ``[{idx, presets, short_why}]`` for every row some
    preset flags, ``presets`` in ``ENGINE_MODES`` order, and ``short_why`` ``{preset: why}`` with the
    reasons of each preset that flags the row short, so the page can tell a pair the apply proved the
    input's own (``input_pair``) from any other. ``presets_unchecked``: ``{preset: why}`` for each
    preset whose check did not run whole, which clears no row; ``why`` is a fixed phrase, never an
    error's text, which may name a server path. A check that ran with a part failed still lists its
    preset on the rows it flags: a part that raised flags nothing, and a barrier step whose walk was cut
    at its visit cap flags only what it found before the cut. hardware's pin audit always fails, since
    that preset schedules whole kernels only and refuses fill_partial, and its floors still run.
    ``presets_ms``: the time all of it took.
    The presets run one after another, and an engine once loaded stays for the process."""
    t0 = time.monotonic()
    sm = _cubin_sm(blob)
    flagged: dict = {}
    short_why: dict = {}
    unchecked = {}
    for preset in _sched.ENGINE_MODES:
        try:
            refused = _sched.lowering_refusal(_sched.parse_mode(preset), sm)
            rep = None if refused else floor_check(blob, kernel, sm, preset)
            why = "its lowering cannot run here" if refused else None
        # a preset that cannot load is named, never a failure; a missing schema raises SystemExit
        # (tools._active_schema), which a saved patch can meet after its arch's schema has gone
        except (Exception, SystemExit) as exc:
            why, rep = "its check raised %s" % type(exc).__name__, None
        if rep is not None:
            # sched_check_words says ok with a part of the check failed, which clears nothing
            part = next((k for k in ("verify_error", "fill_error", "barrier_error") if rep.get(k)), None)
            why = ("its check did not run" if not rep.get("ok")
                   else "its %s step failed" % part.split("_")[0] if part else None)
        if why:
            unchecked[preset] = why
        # a flag is real whichever part found it, while a clear needs every part: a part that raised flags
        # nothing, and a barrier step whose walk was cut at its visit cap flags only what it found before the cut
        if rep is not None and rep.get("ok"):
            for r in rep.get("rows") or ():
                if r["verdict"] != "ok":
                    flagged.setdefault(r["idx"], []).append(preset)
                if r["verdict"] == "short":
                    short_why.setdefault(r["idx"], {})[preset] = [str(w) for w in r.get("why") or ()]
    return {"rows": [{"idx": i, "presets": p, "short_why": short_why.get(i, {})}
                     for i, p in sorted(flagged.items())],
            "presets_unchecked": unchecked, "presets_ms": int((time.monotonic() - t0) * 1000)}


def _open_in_editor(seed_text):
    import tempfile
    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "nano"
    fd, tmp = tempfile.mkstemp(suffix=".hsass", prefix="kbox_sass_edit_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(seed_text)
        rc = subprocess.call(editor.split() + [tmp])
        if rc != 0:
            raise ValueError("editor %r exited %d — aborting (nothing written)" % (editor, rc))
        with open(tmp) as f:
            return f.read()
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _cubin_sha256(cubin):
    import hashlib
    return hashlib.sha256(_edit_cli.read_file(cubin)).hexdigest()


def _stamp_base_sha(text, sha):
    return "# base_sha256: %s\n%s" % (sha, text)


def _check_base_sha(edited_text, cubin):
    """Refuse an edit whose '# base_sha256:' stamp no longer matches the cubin: its origins would
    reconcile a stale buffer. No stamp proceeds. Returns an error string or None."""
    if "base_sha256" not in edited_text:
        return None
    cur = None
    for match in re.finditer(r"^[ \t]*#[ \t]*base_sha256[ \t]*:(.*)$", edited_text, re.M):
        want = match[1].strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            return ("a # base_sha256 line needs 64 hex digits. "
                    "Re-dump the current cubin and keep its stamp.")
        if cur is None:
            cur = _cubin_sha256(cubin)
        if want != cur:
            return ("the edited text was dumped from a DIFFERENT cubin "
                    "(# base_sha256 %s..., current %s...) — the [0xPC] origins no "
                    "longer line up; re-dump from the current cubin before editing"
                    % (want[:12], cur[:12]))
    return None


def _warn_input_hazards(cubin, kernel):
    """Warn on stderr when the input already carries dependencies the scheduler of record calls unsafe:
    the gate refuses only what an edit adds, so they would pass silently otherwise."""
    try:
        vh = _edit_cli.verify_hazards(_edit_cli.read_file(cubin), kernel)
    except Exception:  # advisory: never break the verb
        return
    if vh.get("ok") and vh["hazards"]:
        n = len(vh["hazards"])
        _session.emit("WARNING: the input kernel already carries %d unsafe dependenc%s (not this edit's; "
              "kept as they are): %s%s" % (n, "y" if n == 1 else "ies", vh["hazards"][0]["line"],
                                           "; `kbox sass analyze` lists all" if n > 1 else ""),
              file=sys.stderr)
    if vh.get("ok") and vh.get("own_accepted"):
        _session.emit("note: the input kernel: " + _sched_check.own_accepted_line(
            vh["own_accepted"], vh.get("own_routed", 0)), file=sys.stderr)


def _vsass_options(a) -> dict:
    """The text-edit flags as a ``vsass`` options object (KernelScope's ``sass_textedit`` key)."""
    opts = {}
    if getattr(a, "vsass_pressure", None):
        opts["on_pressure"] = a.vsass_pressure
    if getattr(a, "no_vsass_precise", False):
        opts["precise"] = False
    return opts


def _vsass_line(report, want) -> str:
    """One line naming each virtual register's physical register (with its .vreg name) and the mode."""
    names = {a.get("vreg"): n for n, a in (report.get("aliases") or {}).items()}
    pairs = ", ".join("%s -> %s" % ("%s (%s)" % (names[v], v) if v in names else v, r)
                      for v, r in (report.get("mapping") or {}).items())
    rc = report.get("regcount") or {}
    count = ("regcount %s -> %s" % (rc.get("before"), want) if want is not None
             else "regcount %s" % rc.get("before"))
    return "virtual registers: %s (%s; %s)" % (pairs or "none", report.get("mode", "none"), count)


def _draft_kernel(cubin, kernel, *, data=None):
    """Resolve the name before allocation without disassembling every row."""
    if data is None:
        data = _edit_cli.read_file(cubin)
    try:
        names = _cubin.CubinText(data).kernel_names()
    except ValueError:
        names = []
    # CubinText replaces non-ASCII bytes. Let the workspace resolve those names
    # and give the usual diagnostic for a file the section reader cannot read.
    if not names or not all(name.isascii() for name in names):
        return dump_kernel_text(cubin, kernel=kernel)[1]["kernel"]
    return names[_edit_cli._kernel_index(names, kernel)]


def _vsass_concrete(a, kernel, edited):
    """``(text, report, wanted regcount, rc)``: the edited text with its virtual registers allocated, or
    ``rc`` set when the allocation refused or a dry run ended the command."""
    from kerneltools import vsass as _vsass
    from kerneltools import vsass_edit as _vsass_edit
    report_path = getattr(a, "vsass_report", None)
    dry = bool(getattr(a, "vsass_dry_run", False))

    def write_report(obj):
        if report_path:
            with open(report_path, "w") as f:
                json.dump(obj, f, indent=1, sort_keys=True)

    if dry and getattr(a, "check", False):
        return edited, None, None, _session.refuse(
            "refused: --check and --vsass-dry-run are one or the other", rc=2, file=sys.stderr)
    virtual = _vsass.has_vsass_syntax(edited)
    if (dry or virtual) and (a.from_file or a.from_stdin):
        kernel = _draft_kernel(a.cubin, kernel)
    if not virtual:
        if dry:
            write_report({"vsass": {"mapping": {}}, "text_sha": _sha256_text(edited)[:16]})
            _session.emit("this text uses no virtual registers: an apply reconciles it as written",
                          file=sys.stderr)
            # the dry run's output is the concrete text, here the text itself
            if getattr(a, "text_out", None):
                with open(a.text_out, "w") as f:
                    f.write(edited if edited.endswith("\n") else edited + "\n")
            else:
                _session.emit(edited, end="")
            return edited, None, None, 0
        return edited, None, None, None
    try:
        text, report, want = _vsass_edit.preprocess(a.cubin, kernel, edited, _vsass_options(a))
    except _vsass.VsassError as e:
        write_report({"error": str(e), "code": e.code, "line": e.line})
        return edited, None, None, _session.refuse("refused: virtual registers: %s" % e, rc=1,
                                                   kind="vsass", file=sys.stderr)
    write_report({"vsass": report, "text_sha": _sha256_text(text)[:16]})
    # --check prints JSON and a dry run the text on stdout: the allocation lines go to stderr there
    note = sys.stderr if dry or getattr(a, "check", False) else None
    _session.emit(_vsass_line(report, want), file=note)
    for row in report.get("renamed_rows") or ():
        # rename mode moved an existing register to make room: every changed row is shown
        _session.emit("  renamed to make room: [%d] %s -> %s" % (row["index"], row["old"].strip(),
                                                                row["new"].strip()), file=note)
    if dry:
        if getattr(a, "text_out", None):
            with open(a.text_out, "w") as f:
                f.write(text + "\n")
        else:
            _session.emit(text)
        return text, report, want, 0
    return text, report, want, None


def _sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def cmd_textedit(a):
    import copy

    if getattr(a, "force_words", False):
        from kerneltools.sassedit import force_words as experiment
        experiment.require_apply(a.ctrl_mode, a.check or a.dump_only or a.vsass_dry_run,
                                 a.function, a.sched)
    with _edit_input(a.cubin) as path:
        edit = copy.copy(a)
        edit.cubin = path
        return _cmd_textedit(edit, a.cubin)


def _cmd_textedit(a, original):
    if getattr(a, "function", None):
        # one function of a linked kernel, edited in place
        from kerneltools.sassedit import linked_edit as _linked_edit
        return _linked_edit.cmd_textedit_function(a)
    # Only a dump or the interactive editor needs a listing before the
    # draft exists. For a file or stdin, use the apply's own comparison.
    kernel = a.kernel
    text = None
    if a.dump_only or not (a.from_file or a.from_stdin):
        text, dinfo = dump_kernel_text(a.cubin, kernel=kernel, ctrl=bool(getattr(a, "ctrl", False)))
        kernel = dinfo["kernel"]
        stamped = _stamp_base_sha(text, _cubin_sha256(a.cubin))
    if a.dump_only:
        if a.text_out:
            with open(a.text_out, "w") as f:
                f.write(stamped)
            _session.emit("wrote editable SASS text for kernel %r (%d instructions) to %s"
                  % (dinfo["kernel"], dinfo["n_instructions"], a.text_out))
        else:
            _session.emit(stamped, end="")
        return 0
    if a.from_file:
        with open(a.from_file) as f:
            edited = f.read()
    elif a.from_stdin:
        edited = sys.stdin.read()
    else:
        edited = _open_in_editor(stamped)
    # a decoupled dump -> edit -> apply must not reconcile a stale buffer
    bad = _check_base_sha(edited, a.cubin)
    if not bad and not a.from_file:
        # Retain the stale-editor warning after waiting for stdin or $EDITOR.
        bad = _check_base_sha(edited, original)
    if bad:
        return _session.refuse("error: " + bad, rc=2, file=sys.stderr)
    # virtual registers become physical ones first, as KernelScope's editor does (kerneltools.vsass_edit)
    edited, _, want_regcount, rc = _vsass_concrete(a, kernel, edited)
    if rc is not None:
        return rc
    if getattr(a, "force_words", False):
        from kerneltools.sassedit import force_words as experiment
        if not a.out or want_regcount is not None:
            raise ValueError("--force-words needs -o OUT.cubin and a fixed register count")
        data = _edit_cli.read_file(a.cubin)
        return experiment.write(a.out, data, *experiment.from_text(
            a.cubin, edited, kernel, baseline=text, data=data))
    if getattr(a, "check", False):
        try:
            _none, info = textedit_cubin(a.cubin, edited, kernel=a.kernel,
                                         ctrl_mode=a.ctrl_mode, check_only=True,
                                         allow_hazard=bool(getattr(a, "allow_hazard", False)),
                                         allow_fence_reorder=bool(getattr(a, "allow_fence_reorder", False)),
                                         sched=getattr(a, "sched", None))
        except ValueError as exc:
            if want_regcount is not None:
                exc.force_words_available = False
            raise
        rep = info["check"]
        gate = rep.get("gate") or {}
        # one line first (stderr; stdout stays the JSON): a refusal wins over an unavailable check
        unavailable = gate.get("verdict") != "refuse" and (
            not rep.get("ok") or gate.get("verdict") == "unavailable")
        if unavailable:
            _session.refuse("check unavailable: %s" % (rep.get("error") or gate.get("error")),
                            rc=2, file=sys.stderr)
        elif gate["verdict"] == "refuse":
            _session.refuse("refused: %s%s" % (gate["fix"], " (+%d more in gate.hazards)"
                                     % (len(gate["hazards"]) - 1) if len(gate["hazards"]) > 1
                                     else ""), rc=2 if gate.get("kind") == _gate.TRUNCATED_KIND else 1,
                            kind=gate.get("kind"), file=sys.stderr)
        elif gate.get("allowed"):
            _session.emit("ok: --allow-hazard writes it anyway; as written the apply would refuse: %s"
                  % gate["fix"], file=sys.stderr)
        elif gate.get("as_written") == "refuse":
            # auto ignores edited spans and schedules changed rows: the gate never runs
            _session.emit("ok: --ctrl-mode auto lets the scheduler place the changed rows; as written "
                  "(--ctrl-mode pins/manual) the apply would refuse: %s" % gate["fix"],
                  file=sys.stderr)
        else:
            fill = rep.get("fill") or {}
            _session.emit("ok: the apply would take these words%s" % (
                "; the scheduler of record filled %d row(s) in a trial apply" % fill["scheduled_rows"]
                if fill.get("ok") else
                "; %d finding(s) wait on rows the scheduler fills (gate.pending)"
                % len(gate["pending"]) if gate["pending"] else ""), file=sys.stderr)
        if gate.get("input"):
            _session.emit("WARNING: the input kernel already carries %d unsafe dependenc%s (not the "
                  "edit's; the apply keeps them): %s" % (
                      len(gate["input"]), "y" if len(gate["input"]) == 1 else "ies",
                      gate["input"][0]), file=sys.stderr)
        if gate.get("input_own_accepted"):
            _session.emit("note: the input kernel: " + _sched_check.own_accepted_line(
                gate["input_own_accepted"], gate.get("input_own_routed", 0)), file=sys.stderr)
        for w in gate.get("warnings") or ():
            _session.emit("WARNING: " + w, file=sys.stderr)
        if effects := _control_effects(info):
            with _session.stdout_to_stderr():
                _emit_control_feedback(effects, preview=True)
            rep.update(effects)
        if info.get("force_words_available") and want_regcount is None:
            rep["force_words_available"] = True
            _edit_cli.offer_force_words(check=True)
        _common.emit_json(rep, indent=1)
        if unavailable:
            return 2
        if gate["verdict"] == "refuse":
            # a truncated walk is a check that could not complete (2)
            return 2 if gate.get("kind") == _gate.TRUNCATED_KIND else 1
        return 0

    def should_write(name, diff):
        # The CLI promises a checked round trip when the user supplies every
        # control word and a destination. A trial with reserved bits stays a no-op.
        if diff is not None and diff["identical"] and not (a.out and diff["control_dump"]):
            _session.emit("no changes detected in the edited text — nothing written")
            _warn_input_hazards(a.cubin, name)
            return False
        if not a.out:
            raise ValueError("text-edit needs -o OUT.cubin to write the patched cubin "
                             "(or --dump-only to just emit the editable text)")
        return True

    @_once_more_if_workspace_lost
    def apply():
        return _edit_kernel(
            a.cubin, edited, kernel=kernel, before_apply=should_write,
            ctrl_mode=getattr(a, "ctrl_mode", "auto"),
            allow_hazard=bool(getattr(a, "allow_hazard", False)),
            allow_fence_reorder=bool(getattr(a, "allow_fence_reorder", False)),
            sched=getattr(a, "sched", None))

    try:
        patched, info = apply()
    except ValueError as exc:
        if want_regcount is not None or not a.out:
            exc.force_words_available = False
        raise
    if patched is None:
        return 0
    if want_regcount is not None:
        # the allocation's register count goes into both sites before the write's oracle gate
        from kerneltools import vsass_edit as _vsass_edit
        patched = _vsass_edit.stamp_regcount(patched, want_regcount, info["kernel"])
    # the apply's gate judged these bytes; the write gates again only when the register-count stamp
    # changed them; an --allow-hazard write with findings marks them
    if _resize.write_applied(a.cubin, a.out, patched, info, getattr(a, "allow_hazard", False)):
        if info.get("fixed_layout") and want_regcount is None:
            _edit_cli.offer_force_words()
        return 2
    n_ret = info["retargeted_branches"]
    summary = ""
    if "added" in info:
        summary = " (+%d added, %d changed, -%d deleted)" % (
            info["added"], info["changed"], info["deleted"])
    _session.emit("text-edited kernel %r: %d -> %d instructions%s, %s branch(es) retargeted; wrote %s"
          % (info["kernel"], info["n_before"], info["n_after"], summary,
             n_ret if n_ret is not None else "?", a.out))
    n_sched = info.get("scheduled_rows") or 0
    rewritten = info.get("ctrl_rewritten_rows") or []
    if n_sched:
        sched = ("%d row(s) filled to a valid schedule via sass_sched (the "
                 "scheduler-of-record, tier: %s); "
                 % (n_sched, info.get("sched_tier") or "?"))
    elif not rewritten and not info.get("added"):
        sched = ("schedule-neutral edit — every compiler control word "
                 "preserved; ")
    else:
        # no row scheduled, but pinned spans wrote words as given; this once claimed "every compiler
        # control word preserved" over a span that dropped a wait
        sched = "no row scheduled; %d control word(s) written as given%s%s; " % (
            len(rewritten) + (info.get("added") or 0),
            ": " + ", ".join("[%d] %s -> %s" % (r["row"], r["before"], r["after"])
                             for r in rewritten[:12]) + (" ..." if len(rewritten) > 12 else "")
            if rewritten else "",
            " (+%d new row(s))" % info["added"] if info.get("added") else "")
    _session.emit("  " + sched + "byte-verified redump; nvdisasm-oracle-gated write")
    _session.emit("  " + _sched.preset_line(info.get("sched")))
    if info.get("seed_kept_rows"):
        _session.emit("  %d row(s) changed only in modifiers kept the compiler's control "
              "word (the scheduler of record verified it): %s" % (
                  len(info["seed_kept_rows"]),
                  ", ".join("[%d]" % r for r in info["seed_kept_rows"][:12])))
    rew = [r for r in info.get("ctrl_rewritten_rows") or () if not r.get("edited")]
    if rew:
        # rows whose control word changed although the edit did not name them
        _session.emit("  %d untouched row(s) got a new control word%s: %s%s" % (
            len(rew), " (tier %s re-solves the kernel)" % info["sched_tier"]
            if info.get("sched_tier") in ("barrier-realloc", "full-refill") else "",
            ", ".join("[%d] %s -> %s" % (r["row"], r["before"], r["after"])
                      for r in rew[:12]),
            " ..." if len(rew) > 12 else ""))
    if info.get("nop_pads"):
        _session.emit("  %d NOP row(s) added to hold a floor longer than the rows "
              "around them can: %s" % (len(info["nop_pads"]), ", ".join(
                  "[%d]" % r for r in info["nop_pads"][:12])))
    _resize.print_sched_raised(info.get("sched_raised"))
    _resize.print_sched_law_kept(info.get("sched_law_kept"))
    _resize.print_regcount_raised(info.get("regcount_raised"))
    _emit_control_feedback(info)
    for line in info.get("hazards") or ():
        _session.emit("  " + line)
    _warn_input_hazards(a.cubin, info["kernel"])
    # the deleted rows' control, folded as the indexed delete verb folds it, in that verb's words
    for note in info.get("control_absorb") or ():
        _session.emit("  control-absorb: " + note)
    for warning in info.get("defuse_warnings") or ():
        _session.emit("  defuse-warning: " + warning)
    return 0


def _emit_control_feedback(info, *, preview=False):
    """Show the same control feedback for a whole kernel and a linked function."""
    changed = info.get("pinned_rows_changed") or []
    if info.get("pinned_rows"):
        detail = "" if changed else " as written"
        _session.emit(f"  control mode {info['ctrl_mode']}: {len(info['pinned_rows'])} row(s) pinned{detail}")
    if changed:
        rows = []
        for r in changed[:12]:
            moved = f"[{r['shipped_row']}] " if "shipped_row" in r else ""
            rows.append(f"[{r['row']}] {r['written']} -> {moved}{r['shipped']}")
        verb = "would ship" if preview else "shipped"
        _session.emit(f"  {len(changed)} pinned row(s) {verb} with a wait the scheduler added "
                      f"(the words lacked it): {', '.join(rows)}")
    if info.get("spans_ignored"):
        _session.emit(f"  control mode auto: {info['spans_ignored']} edited control span(s) ignored "
                      "(use --ctrl-mode pins or --ctrl-mode manual)")


def cmd_reschedule(a):
    data, sass = _edit_cli._analysis_inputs(a, why=_edit_cli.WHY_RESCHEDULE)
    if not sass:
        return _session.refuse("error: nvdisasm unavailable (needed to decode the kernel)", rc=2, file=sys.stderr)
    region = None
    if a.region:
        lo, hi = a.region.split(":")
        region = (int(lo), int(hi))
    from rsi_core.optimize_features import FEATURES
    switches = {f.name: not getattr(a, "no_" + f.name, False) for f in FEATURES}
    new, rep = _direct_reschedule.reschedule(data, sass, kernel=a.kernel, arch=a.arch,
                             regcount=a.regcount, region=region, max_threads=a.max_threads,
                             force=a.force, sched=getattr(a, "sched", None), **switches)
    preset = {k: v for k, v in (rep.get("sched") or {}).items() if k not in ("notes",)}
    _session.note("sched_preset", preset)
    if (rep.get("verification") or {}).get("status") == "unavailable":
        # no scheduler of record (no ArtifactBundle): a refusal, force included; the exit code says so.
        # "Not faster than ptxas" below is an answer and exits 0.
        return _session.refuse("error: %s; nothing written to %s" % (rep["reason"], a.out), rc=2, file=sys.stderr)
    applied = rep.get("applied", True)
    # decode-back gate: every patched slot must disassemble to the plan's text. It reads the bytes
    # before they reach --out, so a mismatch leaves nothing there.
    sass2 = _edit_cli.disasm_text(None, a.kernel, data=new) if applied else ""
    if applied and not sass2:
        # nvdisasm read the input, so bytes it cannot read back are not shipped unchecked
        return _session.refuse("error: nvdisasm cannot decode the rescheduled kernel, so the decode-back "
                               "gate did not run; nothing written to %s" % a.out, rc=2, file=sys.stderr)
    gate = None
    if sass2:
        bad = _direct_reschedule.decode_back_mismatches(new, a.kernel, rep["intended"], sass2)
        gate = "PASS (%d slots)" % len(rep["intended"]) if not bad else "FAIL"
        for i, w, h in bad[:5]:
            _session.emit("  DECODE MISMATCH [%d]: want %r have %r" % (i, w, h))
        if bad:
            _session.note_error(ValueError("DECODE MISMATCH [%d]: want %r have %r" % bad[-1]))
            return 1
    from kerneltools.sassedit import service, verdict as _verdict
    _verdict.write_cubin(a.out, new, tool="reschedule", inputs=[data], base=data, sched=preset)
    verdict = service.verdict_of(new, data, None)
    # Scheduler.verify checks the selected kernel. The store judges the whole file, even a copy.
    schedule = (rep.get("verification") or {}).get("schedule")
    result = {"schedule": verdict["state"], "verdict": verdict, "kernel_schedule": schedule}
    # the register budget, and for a whole-kernel plan its runs, regions and predicted cycles
    plan = {"plan": rep["plan"]} if rep.get("plan") else {}
    if not applied:
        if a.json:
            _common.emit_json({"applied": False, "reason": rep["reason"],
                              "region": list(rep["region"]),
                              "model_makespan": rep["model_makespan"],
                              "static_stall_sum_before": rep["static_stall_sum_before"],
                              **plan, **result, "sched": preset, "out": a.out}, indent=1)
        else:
            _session.emit("NOT APPLIED (cubin copied unchanged): %s" % rep["reason"])
            _session.emit("  cubin schedule: " + verdict["line"])
            for line in _direct_reschedule.plan_lines(rep):
                _session.emit("  " + line)
            _session.emit("  " + _sched.preset_line(preset))
        return 0
    out = {**_direct_reschedule.report_counts(rep), **plan, **result,
           "decode_back_gate": gate, "sched": preset, "out": a.out}
    if a.json:
        _common.emit_json(out, indent=1)
    else:
        _session.emit("rescheduled rows %d..%d: moved %d/%d, renamed %d, model makespan "
              "%d (was %d)%s; kernel schedule %s (Scheduler.verify); decode-back gate %s; wrote %s"
              % (rep["region"][0], rep["region"][1], rep["n_moved"], rep["n_region"],
                 rep["n_renamed"], rep["model_makespan"], rep["static_stall_sum_before"],
                 (", regcount -> %d" % rep["regcount"]) if rep["regcount"] else "",
                 schedule, gate, a.out))
        _session.emit("  cubin schedule: " + verdict["line"])
        for key in ("summary", "reason"):
            if rep.get(key):
                _session.emit("  " + rep[key])
        for line in _direct_reschedule.plan_lines(rep):
            _session.emit("  " + line)
        _session.emit("  " + _sched.preset_line(preset))
    _session.emit("NOTE: static plan — validate BIT-EXACT outputs on hardware (A/B vs the "
          "original%s) before trusting it." % (" regcount-bumped" if rep["regcount"] else ""),
          file=sys.stderr if a.json else None)
    return 0


# imported last: import cycles are harmless
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import junction as _junction  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import edit_cli as _edit_cli  # noqa: E402
from kerneltools.sassedit import edit_gate as _gate  # noqa: E402
from kerneltools.sassedit import resize as _resize  # noqa: E402
from kerneltools.sassedit import ldgsts_guard as _ldgsts  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import sched_check as _sched_check  # noqa: E402

from kerneltools.sassedit import attrs as _direct_attrs
from kerneltools.sassedit import jsonl as _direct_jsonl
from kerneltools.sassedit import reschedule as _direct_reschedule
from kerneltools.sassedit import text as _direct_text
from kerneltools.sassedit import tools as _direct_tools
