"""Region replacement, branch retargeting and the single-row edit verbs."""
from __future__ import annotations

import argparse
import re  # noqa: F401
import sys
from pathlib import Path
from kerneltools.sassedit import session as _session

_S = _session.current

#: ptxas's return through a moved bake, as its slow-path helpers end (fir_norm's __cuda_sm3x_div_rn_ftz_f32
#: slow path: `MOV R2, R10`, `HFMA2 R3, -RZ, RZ, 0, 0`, `RET.REL.NODEC R2`): an unguarded `MOV Rr, Rb` of the
#: bake register Rb, any pair, and a zeroing of Rr+1 in either order, then `RET Rr`, with at most this
#: many rows between the MOV and the RET (ptxas puts one or two there: fir_norm one, softmax_rows
#: `MOV R10, R12` one, softmax_forward_online_kernel1 `MOV R6, R0` two). The rows after the move write
#: neither Rr nor Rb and hold no branch, call or barrier. In kbm_moe_decode
#: ptxas zeroes the high half first, while the low half still holds intermediate results.
_MOVED_BAKE_ROWS = 2
#: the roots of the rows a system call's routine address may come from: a move, register arithmetic, or a
#: load from a constant bank, which no row writes while the kernel runs. A load from any other memory, which
#: a row of ours could store to first, is not one of them
_ROUTINE_ROOTS = frozenset({"MOV", "IMAD", "LDC"})

def _annotate_inserted_branch_targets(
    words: list[int], origins: list[str], attrs: list[str], start_idx: int, sass_items: list[str],
) -> None:
    """Anchor each inserted PC-relative branch's target as a BRTGT= attr: its raw displacement goes stale
    when rows shift, and _retarget_branch_words re-encodes anchored rows and fails closed on others.
    An inserted target gets the verify-only rel anchor."""
    for offset, sass in enumerate(sass_items):
        m = _common.PCREL_RE.match(sass.strip())
        if m is None:
            continue
        try:
            disp = int(m.group("target"), 0)
        except ValueError:
            continue  # label-form target: re-resolved on every load
        idx = start_idx + offset
        target_pc = idx * 16 + disp
        target_idx = target_pc // 16
        if target_pc % 16 or not (0 <= target_idx < len(words)):
            continue
        if origins[target_idx] == "new":
            # an inserted target (a block-local branch, or an earlier op's rows): anchor by row delta
            # and the target's text fingerprint, verify-only, so a recipe must never insert between them
            if target_idx != idx:
                sha8 = _attrs._row_text_sha8(_text._decode_words([words[target_idx]])[0])
                attrs[idx] = _attrs._attrs_with_branch_anchor_rel(attrs[idx], target_idx - idx, sha8)
            continue
        attrs[idx] = _attrs._attrs_with_branch_target(attrs[idx], int(origins[target_idx], 0))


def _reannotate_replaced_branch_target(
    words: list[int], origins: list[str], attrs: list[str], idx: int, sass_text: str,
) -> None:
    """A replaced word invalidates its BRTGT= anchor (retargeting through it would send the new branch to
    the old target): strip it and re-anchor as insert does; an unanchorable branch fails closed."""
    attrs[idx] = _attrs._attrs_without_branch_target(attrs[idx])
    if origins[idx] == "new":
        _annotate_inserted_branch_targets(words, origins, attrs, idx, [sass_text])

class _SkippableRefusal(ValueError):
    pass


_CLI_SKIP_HINT = (". On the command line, --allow-skips writes the output anyway and warns "
                  "for each skipped row; use it only after you have fixed those rows yourself")


def _retarget_branch_words(
    words: list[int], origins: list[str], *, allow_skips: bool, attrs: list[str] | None = None,
    syscall_origins: set[int] | None = None,
    indirect_origins: dict[int, tuple[int, ...]] | None = None,
    proof_copy_of: dict[int, int] | None = None, restore_rows: frozenset[int] | None = None,
    doc=None,
) -> tuple[int, int]:
    """``indirect_origins``: ``{BRX origin pc: (target origin pcs)}`` for the return-address proof; None
    proves no BRX, so a CALL beside one refuses. ``proof_copy_of``: _proven_return's, from a recipe insert
    op's ``return_proof_origins`` (plan.py lifts it out of the rows' attrs). ``restore_rows``:
    _proven_return's, the rows a recipe insert op's ``restores_return`` marked, lifted the same way."""
    from kerneltools.sassedit.isa_backend import get_backend as _get_backend
    from kerneltools.sassedit.txn import EditTxn as _EditTxn

    backend = _get_backend()
    if doc is not None:
        txn = _EditTxn(doc)
    else:
        txn_attrs = attrs if attrs is not None else [""] * len(words)
        txn = _EditTxn.on_lists(words, origins, txn_attrs)

    with txn as work_doc:
        decoded = work_doc.ensure_decoded(backend.decode_words)
        work_words = work_doc.words()
        words_in = list(work_words)
        work_origins = origins
        work_attrs = attrs if attrs is not None else None
        origin_to_new_pc = work_doc.origin_to_pc()

        changed = 0
        skipped = 0

        def _refuse_or_skip(msg: str) -> None:
            nonlocal skipped
            skipped += 1
            if not allow_skips:
                raise _SkippableRefusal(msg)
            _session.emit(f"retarget-warning: {msg}", file=sys.stderr)

        as_edited = list(decoded)
        shared: dict = {}
        if any(_common.RET_REL_RE.match(sass.strip()) for sass in decoded):
            max_origin = max((int(o, 0) for o in work_origins if o != "new"), default=-1)
            ret_regs = _ret_rel_registers(decoded)
            # Only the proof of the original LEPC and its entire mapped copy can
            # vouch for a copied system call. The copy follows all original rows.
            copied_syscalls: set[int] = set()
            for i, (origin, sass) in enumerate(zip(work_origins, decoded)):
                if not _common.CALL_RE.match(sass.strip()):
                    continue
                if never_transfers(sass.strip().rstrip(";")):
                    continue
                if origin == "new":
                    if (proof_copy_of and proof_copy_of.get(i) in copied_syscalls
                            and _common.CALL_ABS_RE.match(sass.strip())):
                        continue
                    j = _find_inserted_baked_return_row(decoded, work_origins, i, ret_regs)
                    if j is not None:
                        _session.emit(
                            f"retarget: inserted CALL at pc 0x{i * 16:x}: its return pc "
                            f"0x{(i + 1) * 16:x} is baked by {decoded[j].strip()!r} at pc "
                            f"0x{j * 16:x}",
                            file=sys.stderr,
                        )
                        continue
                    _refuse_or_skip(
                        f"inserted CALL at pc 0x{i * 16:x} ({sass.strip()!r}): this program "
                        "returns through RET.REL, so the call idiom bakes its return PC as an "
                        f"immediate, and no inserted row above it bakes this CALL's return pc "
                        f"0x{(i + 1) * 16:x} (the row after it) into a register a RET.REL returns "
                        "through, unwritten before the CALL (an inserted CALL has no old return pc "
                        "to re-bake from, so its author bakes the final one). Insert "
                        f"`MOV R<n>, 0x{(i + 2) * 16:x}` right above it, R<n> the register its "
                        "callee's RET.REL returns through, with no write to R<n> between them "
                        f"(0x{(i + 2) * 16:x} is the return pc once that MOV moves the CALL down "
                        "one row; each other row added above the CALL adds 0x10), or re-plan the "
                        "edit without inserting CALLs"
                    )
                    continue
                call_old_pc = int(origin, 0)
                ret_old = call_old_pc + 16
                if ret_old > max_origin:
                    continue
                new_ret = (i + 1) * 16 if ret_old in origin_to_new_pc else None
                proof_why: list[str] = []
                if new_ret == ret_old:
                    if any(o == "new" for o in work_origins[i + 1:]):
                        _find_baked_return_row(as_edited, work_origins, i, ret_old, ret_regs,
                                               syscalls=syscall_origins, indirect=indirect_origins,
                                               shared=shared, attrs=work_attrs, skips_refused=not allow_skips,
                                               proof_copy_of=proof_copy_of, restore_rows=restore_rows)
                    continue
                if new_ret is not None and _common.CALL_ABS_RE.match(sass):
                    j = _lepc_return_row(as_edited, work_origins, i, ret_old, syscalls=syscall_origins,
                                         indirect=indirect_origins, attrs=work_attrs,
                                         proof_copy_of=None if allow_skips else proof_copy_of,
                                         copied_syscalls=copied_syscalls)
                    if j is not None:
                        _session.emit(
                            f"retarget: system CALL at origin=0x{call_old_pc:x}: its return "
                            f"address comes from {decoded[j].strip()!r} at pc 0x{j * 16:x}, "
                            f"re-aimed at the row after the CALL (pc 0x{(i + 1) * 16:x})",
                            file=sys.stderr,
                        )
                        continue
                if new_ret is not None:
                    j, proof_why = _find_baked_return_row(as_edited, work_origins, i, ret_old,
                                                          ret_regs, syscalls=syscall_origins,
                                                          indirect=indirect_origins, shared=shared, attrs=work_attrs,
                                                          skips_refused=not allow_skips,
                                                          proof_copy_of=proof_copy_of, restore_rows=restore_rows)
                    if j is not None:
                        rebaked = _rebake_return_word(work_words[j], j * 16, decoded[j], new_ret)
                        work_words[j] = rebaked
                        decoded[j] = _jsonl._nvdisasm_word_at_pc(rebaked, j * 16)
                        work_doc.rows[j].set_word(rebaked, decoded=decoded[j])
                        changed += 1
                        _session.emit(
                            f"retarget: CALL at origin=0x{call_old_pc:x}: the row after it moved "
                            f"0x{ret_old:x} -> 0x{new_ret:x}; re-baked {decoded[j].strip()!r} "
                            f"at pc 0x{j * 16:x}",
                            file=sys.stderr,
                        )
                        continue
                state = f"moved to pc 0x{new_ret:x}" if new_ret is not None else "deleted"
                _refuse_or_skip(
                    f"CALL at origin=0x{call_old_pc:x}: its return point origin=0x{ret_old:x} "
                    f"{state}, and this program returns through RET.REL, so the return address "
                    f"is a BAKED immediate (e.g. `MOV R<n>, 0x{ret_old:x}`)"
                    + (
                        " that no pristine row above the CALL bakes into a register a RET.REL "
                        "returns through (or a later row overwrites it), so it cannot be re-baked"
                        if new_ret is not None else
                        " whose return row is gone, so there is nothing to re-bake to"
                    )
                    + (f" (the return-address proof: {'; '.join(proof_why)})"
                       if proof_why else "")
                    + " — the output would return to the wrong instruction whenever the called "
                    "path executes. "
                    + (f"Re-plan the edit so this CALL does not move: insert or delete rows only "
                       f"after it (origin=0x{call_old_pc:x}), and keep the row right after it"
                       if new_ret is not None else
                       f"Keep the row right after the CALL (origin=0x{ret_old:x}): the CALL "
                       "returns there")
                )

        ret_base = (_pristine_ret_rel_base(work_words, work_origins, decoded)
                    if any(o == "new" and _common.RET_REL_RE.match(s.strip())
                           for o, s in zip(work_origins, decoded)) else None)
        pcrel_targets: dict[int, int] = {}  # {row: its new target pc}, checked after the loop
        # Filter to candidate branch/transfer rows for O(changed_branches) batched retargeting
        candidates = [
            i for i, sass in enumerate(decoded)
            if not never_transfers(sass.strip().rstrip(";"))
            and (
                _common.PCREL_RE.match(sass.strip()) is not None
                or _common.RET_REL_RE.match(sass.strip()) is not None
                or _common.JMP_ABS_RE.match(sass.strip()) is not None
                or (work_origins[i] != "new" and _common.LEPC_RE.match(sass.strip()) is not None)
            )
        ]
        with backend.batched_oracle_verify():
            for i in candidates:
                ic = work_words[i]
                origin = work_origins[i]
                sass = decoded[i]
                if origin == "new":
                    stripped = sass.strip()
                    if _common.JMP_ABS_RE.match(stripped):
                        _refuse_or_skip(
                            f"inserted absolute JMP at pc 0x{i * 16:x} has no proven original target; "
                            "use a relative branch with a recorded target")
                        continue
                    pcrel_m = _common.PCREL_RE.match(stripped)
                    if pcrel_m is None and not _common.RET_REL_RE.match(stripped):
                        continue
                    new_pc = i * 16
                    anchor = (
                        _attrs._attrs_branch_target(work_attrs[i])
                        if work_attrs is not None and i < len(work_attrs)
                        else None
                    )
                    rel = (_attrs._attrs_branch_anchor_rel(work_attrs[i])
                           if work_attrs is not None and i < len(work_attrs) else None)
                    if pcrel_m is not None and rel is not None:
                        delta, sha8 = rel
                        t = i + delta
                        try:
                            cur_disp = int(pcrel_m.group("target"), 0)
                        except ValueError:
                            cur_disp = None
                        if not (0 <= t < len(work_words)) or work_origins[t] != "new":
                            _refuse_or_skip(
                                f"inserted branch at pc 0x{new_pc:x} ({stripped!r}) anchors "
                                f"{delta:+d} rows away inside its own inserted run, but that row "
                                "is gone or no longer an inserted row; the run's layout changed "
                                "under it. Re-plan the edit"
                            )
                        elif _attrs._row_text_sha8(decoded[t]) != sha8:
                            _refuse_or_skip(
                                f"inserted branch at pc 0x{new_pc:x} ({stripped!r}) anchors "
                                f"{delta:+d} rows away, but the row there no longer matches the "
                                "anchored fingerprint (a row was inserted, deleted or replaced "
                                "inside the run). Re-plan the edit"
                            )
                        elif cur_disp != delta * 16:
                            _refuse_or_skip(
                                f"inserted branch at pc 0x{new_pc:x} ({stripped!r}) carries "
                                f"displacement {cur_disp} but anchors {delta:+d} rows away; the "
                                "word and its anchor disagree. Re-plan the edit"
                            )
                        continue
                    if pcrel_m is not None and anchor is not None:
                        target_new_pc = origin_to_new_pc.get(anchor)
                        if target_new_pc is None:
                            _refuse_or_skip(
                                f"inserted branch at pc 0x{new_pc:x} ({stripped!r}) targets "
                                f"origin=0x{anchor:x}, which is no longer present in the edited program"
                            )
                            continue
                        try:
                            old_disp = int(pcrel_m.group("target"), 0)
                        except ValueError:
                            old_disp = None
                        new_disp = target_new_pc - new_pc
                        if old_disp == new_disp:
                            continue
                        new_w = _jsonl._encode_pcrel_word(sass, ic, new_disp)
                        pcrel_targets[i] = target_new_pc
                        work_words[i] = new_w
                        work_doc.rows[i].set_word(new_w)
                        changed += 1
                        continue
                    if pcrel_m is None:
                        try:
                            got = _jsonl._ret_rel_target_from_word(ic, new_pc)
                        except SystemExit:
                            got = None
                        if ret_base is not None and got == ret_base:
                            continue
                        _refuse_or_skip(
                            f"inserted RET.REL at pc 0x{new_pc:x} ({stripped!r}) returns relative "
                            f"to {('0x%x' % got) if got is not None else 'an unreadable target'}, "
                            + (f"but every pristine RET.REL of the program returns relative to "
                               f"0x{ret_base:x}" if ret_base is not None else
                               "and the program has no pristine RET.REL (or two that disagree) "
                               "whose base it could follow")
                            + ": the baked return pcs would land on the wrong rows. "
                            + (f"Encode it relative to 0x{ret_base:x}" if ret_base is not None else
                               "Leave the RET.REL out of the edit")
                        )
                        continue
                    try:
                        self_loop = int(pcrel_m.group("target"), 0) == 0
                    except ValueError:
                        self_loop = False
                    if self_loop:
                        continue
                    _refuse_or_skip(
                        f"inserted branch at pc 0x{new_pc:x} ({stripped!r}) has no recorded target "
                        f"anchor ({_common.QRC_BRANCH_TARGET_ATTR_PREFIX}<old_pc> attr): its displacement was "
                        "frozen at insertion time and cannot be verified once rows move. Re-insert it "
                        "with an insert edit, which records the anchor when its target is an "
                        "original (not inserted) row"
                    )
                    continue
                old_pc = int(origin, 0)
                new_pc = i * 16
                if old_pc != new_pc and _common.RET_REL_RE.match(sass.strip()):
                    reason = ""
                    try:
                        old_target = _jsonl._ret_rel_target_from_word(ic, old_pc)
                        if old_target is None:
                            raise ValueError(f"could not parse RET.REL target at origin 0x{old_pc:x}")
                        new_w = _jsonl._reencode_ret_rel_word(ic, new_pc, old_target)
                        work_words[i] = new_w
                        work_doc.rows[i].set_word(new_w)
                        changed += 1
                    except SystemExit as exc:
                        reason = str(exc)
                    except Exception as exc:
                        reason = str(exc)
                    if reason:
                        skipped += 1
                        if not allow_skips:
                            raise _SkippableRefusal(
                                f"RET.REL origin=0x{old_pc:x} moved to 0x{new_pc:x}; "
                                "moved RET.REL re-encoding is not yet validated"
                                f": {reason}"
                            )
                    continue
                m = _common.PCREL_RE.match(sass.strip())
                if not m:
                    absolute = _common.JMP_ABS_RE.match(sass.strip())
                    if absolute is not None:
                        old_target = int(absolute.group("target"), 0)
                        new_target = origin_to_new_pc.get(old_target)
                        if new_target is None:
                            _refuse_or_skip(
                                f"absolute JMP at 0x{old_pc:x} targets 0x{old_target:x}, "
                                "which is not a surviving instruction")
                        elif new_target != old_target:
                            from rsi_core import ctrl
                            rebuilt = backend.assemble(
                                f"{absolute.group('head')}0x{new_target:x}{absolute.group('tail')}")
                            new_w = ctrl.pack(ctrl.unpack(ic), rebuilt)
                            checked = _common.JMP_ABS_RE.match(
                                _jsonl._nvdisasm_word_at_pc(new_w, new_pc).strip())
                            if checked is None or int(checked.group("target"), 0) != new_target:
                                raise ValueError(f"absolute JMP validation failed at 0x{new_pc:x}")
                            work_words[i] = new_w
                            work_doc.rows[i].set_word(new_w)
                            changed += 1
                        continue
                    lm = _common.LEPC_RE.match(sass.strip())
                    if lm is not None:
                        d_lepc = _retarget_lepc(work_words, as_edited, work_origins, i, ic, sass, lm,
                                                old_pc, new_pc, origin_to_new_pc,
                                                _refuse_or_skip, syscalls=syscall_origins,
                                                indirect=indirect_origins, attrs=work_attrs,
                                                skips_refused=not allow_skips, proof_copy_of=proof_copy_of)
                        if d_lepc:
                            work_doc.rows[i].set_word(work_words[i])
                            changed += d_lepc
                    continue
                old_target = None
                try:
                    old_disp = int(m.group("target"), 0)
                    old_target = old_pc + old_disp
                except ValueError:
                    old_disp = 0
                if old_target not in origin_to_new_pc:
                    try:
                        old_target = _jsonl._absolute_pcrel_target(_jsonl._nvdisasm_word_at_pc(ic, old_pc))
                    except SystemExit:
                        old_target = None
                if old_target not in origin_to_new_pc:
                    skipped += 1
                    if not allow_skips:
                        if old_target is None:
                            raise _SkippableRefusal(
                                f"branch at 0x{old_pc:x} ({sass.strip()}): its target "
                                "could not be resolved, so it cannot be retargeted"
                            )
                        raise _SkippableRefusal(
                            f"row 0x{old_target:x} (row {old_target // 16}) is the target "
                            f"of the branch at 0x{old_pc:x} ({sass.strip().rsplit(None, 1)[0]}) and the edit "
                            "deletes it; a branch target cannot be deleted. Keep the row "
                            "(a NOP there is harmless), or change that branch first"
                        )
                    continue
                new_disp = origin_to_new_pc[old_target] - new_pc
                if new_disp == old_disp:
                    continue
                new_w = _jsonl._encode_pcrel_word(sass, ic, new_disp)
                pcrel_targets[i] = origin_to_new_pc[old_target]
                work_words[i] = new_w
                work_doc.rows[i].set_word(new_w)
                changed += 1
        # every re-encoded branch must read its target where it sits: one nvdisasm pass for all
        _jsonl.check_pcrel_targets(work_words, pcrel_targets)
        if work_attrs is not None:
            tmp_attrs = list(work_attrs)
            restamp_anchors(tmp_attrs, words_in, work_words)
            for idx_a, new_a in enumerate(tmp_attrs):
                if new_a != work_doc.rows[idx_a].attrs_text:
                    work_doc.rows[idx_a].set_attrs(new_a)
    return changed, skipped


def restamp_anchors(attrs: list[str], words_in: list[int], words: list[int]) -> None:
    """Give each ``BRTGT=@delta:sha8`` anchor in ``attrs`` the text of the row it names wherever a pass changed
    that row's word from ``words_in`` to ``words`` (the same rows), so the next retarget still finds the anchor
    it verified. An anchor that was already stale stays stale (attrs._restamped_anchor_sha8)."""
    for i, a in enumerate(attrs):
        rel = _attrs._attrs_branch_anchor_rel(a)
        t = i + rel[0] if rel is not None else -1
        if 0 <= t < len(words) and words[t] != words_in[t]:
            old_text, new_text = _text._decode_words([words_in[t], words[t]])
            attrs[i] = _attrs._attrs_with_branch_anchor_rel(
                a, rel[0], _attrs._restamped_anchor_sha8(rel[1], old_text, new_text))


def _syscall_return_call(decoded: list[str], origins: list[str], i: int, m,
                         old_target: int | None,
                         entered: set[int] | None = None,
                         syscalls: set[int] | None = None,
                         indirect: dict[int, tuple[int, ...]] | None = None,
                         attrs: list[str] | None = None, skips_refused: bool = False,
                         proof_copy_of: dict[int, int] | None = None,
                         copied_syscalls: set[int] | None = None) -> int | None:
    """The pristine CALL.ABS.NOINC whose return address the pristine LEPC at ``i`` forms, by the
    return-address proof, or None for a plain pc-relative LEPC. An LEPC that names the row after such
    a CALL but is not proven its return raises ValueError. The pair's shape is
    _common.syscall_call_row's (a guarded CALL, such as one that never calls, forms no return); ``m``
    and ``entered`` are unused. The CALL and LEPC passes use the same copy proof."""
    j = _common.syscall_call_row(decoded, origins, i, old_target)
    if j is None:
        return None
    ok, why = _proven_return(decoded, origins, i, j, syscalls=syscalls, indirect=indirect, attrs=attrs,
                             skips_refused=skips_refused, proof_copy_of=proof_copy_of,
                             copied_syscalls=copied_syscalls)
    if ok:
        return j
    raise ValueError(
        f"LEPC at {decoded[i].strip()!r} names the row after the system CALL "
        f"{decoded[j].strip()!r}, but it cannot be proven that CALL's return "
        f"address ({why}); re-aiming it, or leaving it, could return to the "
        "wrong row")


def _retarget_lepc(words: list[int], decoded: list[str], origins: list[str], i: int,
                   ic: int, sass: str, m, old_pc: int, new_pc: int,
                   origin_to_new_pc: dict[int, int], refuse,
                   syscalls: set[int] | None = None,
                   indirect: dict[int, tuple[int, ...]] | None = None,
                   attrs: list[str] | None = None, skips_refused: bool = False,
                   proof_copy_of: dict[int, int] | None = None) -> int:
    """Re-aim the pristine ``LEPC`` at ``i``: 1 when the word changed, 0 when its displacement holds. A
    system routine's return address (ptxas's form, _syscall_return_call) is re-aimed at the new row
    after its CALL, so rows inserted there run on return; any other LEPC keeps naming its row like a
    branch, and a deleted one refuses. ``skips_refused`` and ``proof_copy_of``: _proven_return's."""
    try:
        old_disp = int(m.group("target"), 0)
    except ValueError:
        old_disp = None
    old_target = old_pc + old_disp if old_disp is not None else None
    if old_target not in origin_to_new_pc:
        try:
            dm = _common.LEPC_RE.match(_jsonl._nvdisasm_word_at_pc(ic, old_pc).strip())
            old_target = int(dm.group("target"), 0) if dm else None
        except SystemExit:
            old_target = None
    try:
        call = _syscall_return_call(decoded, origins, i, m, old_target, syscalls=syscalls,
                                    indirect=indirect, attrs=attrs, skips_refused=skips_refused,
                                    proof_copy_of=proof_copy_of)
    except ValueError as exc:
        refuse(str(exc))
        return 0
    if call is not None:
        target_new, what = (call + 1) * 16, "the row after its CALL"
    elif old_target in origin_to_new_pc:
        target_new, what = origin_to_new_pc[old_target], "the row it names"
    else:
        refuse(
            f"LEPC at 0x{old_pc:x} ({sass.strip()}): the row it names "
            + (f"(0x{old_target:x}) is deleted by the edit" if old_target is not None
               else "could not be resolved")
            + ", so the return address it forms would name no row. Keep that row"
        )
        return 0
    new_disp = target_new - new_pc
    if new_disp == old_disp:
        return 0
    words[i] = _jsonl._reencode_lepc_word(sass, ic, new_disp, new_pc, target_new)
    _session.emit(
        f"retarget: LEPC at origin=0x{old_pc:x}: {what} moved "
        f"0x{old_target:x} -> 0x{target_new:x}; re-aimed from pc 0x{new_pc:x}",
        file=sys.stderr,
    )
    return 1


def _require_expected_instruction(verb: str, decoded: list[str], idx: int, expect: str) -> None:
    if expect not in decoded[idx]:
        raise SystemExit(
            f"{verb} expected instruction {idx} to contain {expect!r}, "
            f"got {decoded[idx]!r}"
        )


def cmd_insert_sass(args: argparse.Namespace) -> int:
    words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(Path(args.input))
    if (args.at_index is None) == (args.at_offset is None):
        raise SystemExit("insert-sass requires exactly one of --at-index or --at-offset")
    if args.at_index is not None:
        idx = args.at_index
    else:
        idx = _text._offset_to_index(args.at_offset)
    if not (0 <= idx <= len(words)):
        raise SystemExit(f"insert index {idx} outside program length {len(words)}")
    if args.expect:
        if idx == len(words):
            raise SystemExit("insert-sass --expect cannot be used when inserting at end of program")
        _require_expected_instruction("insert-sass", _text._decode_words(words), idx, args.expect)
    sass_items = [line.strip() for value in args.sass for line in value.splitlines() if line.strip()]
    if not sass_items:
        raise SystemExit("insert-sass needs at least one non-empty --sass instruction")
    # without control flags the inserted rows are SCHED and apply-project fills their words through the
    # scheduler of record; any of --stall/--wait/--wrbar/--rdbar pins them (a lone --yield-flag does not)
    auto_sched = not _asm._control_opts_out_of_sched(_asm._control_from_args(args))
    row_attrs = _attrs._attrs_with_sched_pending(args.attrs or "") if auto_sched else (args.attrs or "")
    # not batched: _assemble_sass_word turns an AssembleError into a formatted SystemExit, which a
    # deferred block would bypass; a few CLI rows make the per-row probe cheap
    # an inserted atomic gets this kernel's descriptor pair, found once for all the rows
    from kerneltools.sassedit.txn import EditTxn as _EditTxn
    with _hidden_desc.edited_kernel(list(words)) as desc_ctx:
        assembled = [_asm._assemble_sass_word(sass, args) for sass in sass_items]
    with _EditTxn.on_lists(words, origins, attrs) as doc:
        doc.splice(idx, idx, [doc.make_row(w, "new", row_attrs) for w in assembled])
        doc_words = doc.words()
        doc_origins = doc.origins()
        doc_attrs = doc.attrs()
        try:
            desc_ctx.check(doc_words)
        except ValueError as exc:      # in words, as the row's own refusal is (_assemble_sass_word)
            raise SystemExit(str(exc)) from exc
        # an inserted EXIT joins the kernel's EXIT list, as a text edit's [NEW] EXIT does
        _text._mark_new_exits(doc_words, doc_origins, doc_attrs, rows=range(idx, idx + len(sass_items)))
        _annotate_inserted_branch_targets(doc_words, doc_origins, doc_attrs, idx, sass_items)
        for k in range(len(sass_items)):
            doc.rows[idx + k].set_attrs(doc_attrs[idx + k])
        try:
            _defuse._defuse_check_words(
                doc_words, doc_origins, label="insert-sass", strict=bool(getattr(args, "strict_defuse", False))
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    _write_program_text(args.out, words, origins, attrs, source_meta=source_meta)
    _session.emit(
        f"inserted {len(sass_items)} instruction(s) at instruction {idx}; "
        f"wrote {len(words)} instruction(s) to {args.out}"
    )
    if auto_sched:
        _session.emit(
            f"scheduling deferred: {len(sass_items)} inserted instruction(s) marked "
            f"attrs+={_common.QRC_SCHED_PENDING_ATTR}; apply-project will regenerate their "
            "control words via sass_sched (pass --stall/--wait/--wrbar/--rdbar to pin them by hand)"
        )
    return 0


def _write_program_text(out, words: list[int], origins: list[str], attrs: list[str], **export) -> None:
    """Write an edited program's JSONL listing, or refuse in words and write nothing: the export refuses
    a word it cannot list, and names the field when the schema's control_legality table refuses the
    word's control word (``unencodable_yield`` for a stall of 12 or more with yield 1)."""
    try:
        text = _jsonl._build_program_text(words, origins, attrs, **export)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    Path(out).write_text(text)


def _select_instruction(args: argparse.Namespace, words: list[int], origins: list[str]) -> int:
    selectors = [args.at_index is not None, args.at_offset is not None, args.at_origin is not None]
    if sum(selectors) != 1:
        raise SystemExit("select exactly one of --at-index, --at-offset, or --at-origin")
    if args.at_index is not None:
        idx = args.at_index
    elif args.at_offset is not None:
        idx = _text._offset_to_index(args.at_offset)
    else:
        matches = [i for i, origin in enumerate(origins) if origin == args.at_origin]
        if len(matches) != 1:
            raise SystemExit(f"origin {args.at_origin!r} matched {len(matches)} instruction(s)")
        idx = matches[0]
    if not (0 <= idx < len(words)):
        raise SystemExit(f"instruction index {idx} outside program length {len(words)}")
    return idx


def cmd_replace_sass(args: argparse.Namespace) -> int:
    words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(Path(args.input))
    idx = _select_instruction(args, words, origins)
    if args.expect:
        _require_expected_instruction("replace-sass", _text._decode_words(words), idx, args.expect)
    control = _asm._control_from_args(args)
    # control the edit sets or assembles fresh is not the fold's to settle
    _junction.rewrite_mark(attrs, idx, control_set=control is not None or not args.preserve_control)
    if control is None and args.preserve_control:
        control = _asm._control_from_word(words[idx])
    if control is not None and _text._control_only_replace(args.sass, _text._decode_words(words)[idx]):
        # control-only: keep the word
        words[idx] = _text._word_with_control(words[idx], {**_text._ASM_DEFAULT_CONTROL, **control})
    else:
        with _hidden_desc.edited_kernel(list(words)) as desc_ctx:  # an atomic gets the kernel's pair
            words[idx] = _asm._assemble_sass_word(args.sass, args, control=control)
        try:
            desc_ctx.check(words)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        _reannotate_replaced_branch_target(words, origins, attrs, idx, args.sass)
    check_rows = sorted({i for i, origin in enumerate(origins) if origin == "new"} | {idx})
    try:
        _defuse._defuse_check_words(
            words, origins, label="replace-sass",
            strict=bool(getattr(args, "strict_defuse", False)), check_rows=check_rows,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    _write_program_text(args.out, words, origins, attrs, source_meta=source_meta)
    _session.emit(f"replaced instruction {idx} (origin={origins[idx]}) with {args.sass!r}; wrote {args.out}")
    return 0


def cmd_delete_sass(args: argparse.Namespace) -> int:
    words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(Path(args.input))
    idx = _select_instruction(args, words, origins)
    decoded = _text._decode_words(words)
    if args.expect:
        _require_expected_instruction("delete-sass", decoded, idx, args.expect)
    removed_control = _asm._control_from_word(words[idx])
    if not args.reclaim_stall and (removed_control["wr_barrier"] != 7
                                   or removed_control["rd_barrier"] != 7):
        raise SystemExit(
            f"delete-sass: instruction {idx} SETS scoreboard barrier(s) "
            f"(wb={removed_control['wr_barrier']} rb={removed_control['rd_barrier']}; "
            "7=none). Deleting a producer leaves its consumers' waits dangling — "
            "they pass immediately or bind to a WRONG later producer (silent stale "
            "reads). Re-point or delete the consumers first. (Keeping every surviving "
            "control word as it is, a command-line delete option, is safe only once you "
            "have re-verified every wait yourself.)")
    from kerneltools.sassedit.txn import EditTxn as _EditTxn
    removed_origin = origins[idx]
    removed_sass, removed_word = decoded[idx], words[idx]
    with _EditTxn.on_lists(words, origins, attrs, decoded=decoded) as doc:
        doc.splice(idx, idx + 1, ())
        doc_words = doc.words()
        doc_origins = doc.origins()
        doc_attrs = doc.attrs()
        doc_decoded = doc.ensure_decoded(_text._decode_words)
        try:
            notes = []
            if not args.reclaim_stall:
                # the row before takes the deleted row's stall as a dead-run junction does, settled when the
                # program is applied (junction.fold_into_predecessor); the row after takes its waits
                if idx > 0:
                    notes.append(_junction.fold_into_predecessor(
                        doc_words, doc_attrs, doc_decoded, doc_origins, idx, [(removed_word, removed_sass)]))
                notes.append(_asm._absorb_deleted_waits(doc_words, idx, removed_control["wait_mask"]))
            note = "; ".join(n for n in notes if n)
        except ValueError as exc:
            raise SystemExit(f"delete-sass: {exc}") from exc
        for k, (w, a) in enumerate(zip(doc_words, doc_attrs)):
            doc.rows[k].set_word(w, keep_decoded=True)
            doc.rows[k].set_attrs(a)
        try:
            _defuse._defuse_check_deleted_words(
                doc_words, doc_origins, removed_sass, label="delete-sass",
                strict=bool(getattr(args, "strict_defuse", False)),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    _write_program_text(args.out, words, origins, attrs, source_meta=source_meta)
    _session.emit(
        f"deleted instruction {idx} (origin={removed_origin}, sass={removed_sass!r}); "
        f"wrote {len(words)} instruction(s) to {args.out}"
    )
    if note:
        _session.note("control_absorb", note)
        _session.emit(f"  control-absorb: {note}")
    elif args.reclaim_stall:
        absorb = ("disabled (--reclaim-stall): surviving control words kept "
                  "exactly; cross-seam issue distances may shrink below fixed-latency minimums")
        _session.note("control_absorb", absorb)
        _session.emit(f"  control-absorb: {absorb}")
    return 0


def _format_signed_hex(value: int) -> str:
    return f"-0x{-value:x}" if value < 0 else f"0x{value:x}"


def cmd_retarget_branches(args: argparse.Namespace) -> int:
    if args.strict and args.allow_skips:
        raise SystemExit("--strict cannot be combined with --allow-skips")
    if args.expect_changed is not None and args.expect_changed < 0:
        raise SystemExit("--expect-changed must be non-negative")
    allow_skips = bool(args.allow_skips)
    try:
        words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(Path(args.input))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    try:
        _changes._validate_text_provenance(origins, attrs, source_meta)
        # the jump tables the text names (a --labels decompile with --indirect-targets-cubin), by origin,
        # for the return-address proof
        jump_tables = {
            int(str(r["branch_origin"]), 0):
                tuple(int(str(t), 0) for t in r["target_origins"])
            for r in _recipe._recipe_indirect_records(Path(args.input), origins)
            if str(r["branch_origin"]) != "new"
            and all(str(t) != "new" for t in r["target_origins"])}
        # given a cubin, only its own records count: the text is editable, so a record it names otherwise
        # refuses
        cubin = getattr(args, "indirect_targets_cubin", None)
        if cubin:
            if not getattr(args, "kernel", None):
                raise ValueError("--indirect-targets-cubin needs --kernel")
            eiattr = {}
            for b, ts in _project._parse_indirect_branch_targets(Path(cubin)).get(args.kernel, ()):
                if eiattr.setdefault(b, tuple(ts)) != tuple(ts):
                    raise ValueError(
                        f"{cubin} names two target lists for the BRX at origin 0x{b:x} "
                        f"of {args.kernel}")
            for b, ts in sorted(jump_tables.items()):
                if eiattr.get(b) != ts:
                    raise ValueError(
                        f"the text names other targets for the BRX at origin 0x{b:x} than "
                        f"{cubin}'s EIATTR_INDIRECT_BRANCH_TARGETS for {args.kernel}"
                        + ("" if b in eiattr else " (which lists no such BRX)"))
            jump_tables = eiattr
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    try:
        changed, skipped = _retarget_branch_words(
            words, origins, allow_skips=allow_skips, attrs=attrs,
            syscall_origins={int(x, 0) for x in (getattr(args, "syscall_at", None) or ())},
            indirect_origins=jump_tables or None,
        )
    except _SkippableRefusal as exc:
        # only a caller that can pass --allow-skips hears of it
        raise SystemExit(str(exc) + ("" if args.strict else _CLI_SKIP_HINT)) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    if args.expect_changed is not None and changed != args.expect_changed:
        raise SystemExit(
            f"retarget-branches expected to retarget {args.expect_changed} branch(es), "
            f"retargeted {changed}"
        )

    _write_program_text(args.out, words, origins, attrs, labels=args.labels, source_meta=source_meta)
    if args.json:
        # structured output for programmatic callers; the narration line stays the human default
        report = {
            "format": "qrc-retarget-branches-v1", "out": str(args.out),
            "retargeted_branches": changed, "skipped_branches": skipped,
        }
        _common.emit_json(report, indent=2, sort_keys=True)
    else:
        _session.emit(f"retargeted {changed} branch(es); skipped {skipped}; wrote {args.out}")
    return 0

# imported last: import cycles are harmless
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402, F401
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import recipe as _recipe  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402
from kerneltools.sassedit import junction as _junction  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402, F401
from kerneltools.sassedit import ldgsts_guard as _ldgsts  # noqa: E402, F401
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402, F401
from rsi_core.sass_text import never_transfers  # noqa: E402
from kerneltools.sassedit.edits_region import (  # noqa: E402, F401
    _REGION_REFUSED_ROOTS,
    _REGION_SYNC_ROOTS,
    _REGION_PIN_FIELDS,
    _recipe_region_index,
    _recipe_region_rows,
    _norm_sass,
    _region_seam_summary,
    _region_branch_targets,
    _ENTRY_BRANCH_MNEMONICS,
    _check_region_edges,
    _replace_region_rows,
)
from kerneltools.sassedit.edits_retaddr import (  # noqa: E402, F401
    _ret_rel_registers,
    _rows_write,
    _retaddr_module,
    _base_program,
    _RET_REL_BASE_RE,
    _jump_table_landings,
    _LOCAL_OR_GENERIC_MEMORY_RE,
    _proven_return,
    _WRITE_BACK_RE,
    _written_back,
    _TRANSFER_ROOTS,
    _places,
    _BARRIER_OPERAND_RE,
    _PLAIN_RECONVERGENCE_RE,
    _SYSTEM_CALL_BARRIERS,
    _OPAQUE_TRANSFER_RE,
    _UNGUARDED_EXIT_RE,
    _MNEMONIC_ROOT_RE,
    _UNANCHORED_TRANSFER_RE,
    _IMMEDIATE_CALL_RE,
    _JMP_RE,
    _returning_system_calls,
    _lands_anywhere,
    _an_original_row_lands_anywhere,
    _reconvergence_away_from_address,
    _inserted_transfer_breaks_return,
    _find_baked_return_row,
    _find_inserted_baked_return_row,
    _lepc_return_row,
    _guard_of,
    _pristine_ret_rel_base,
    _rebake_return_word,
)
from kerneltools.sassedit.edits_copy_reconv import (  # noqa: E402, F401
    _WARP_WIDE_BRA_RE,
    _NO_FALL_THROUGH_RE,
    _LEAVING_ROOTS,
    _LANDS_ANYWHERE_ROOTS,
    _BARRIER_BREAK_RE,
    _BARRIER_ROOTS,
    _COLLECTIVE_RE,
    _END_COLLECTIVE_RE,
    _MOVE_RE,
    _ZERO_HIGH_RES,
    _copy_lands_anywhere,
    _ret_through_moved_bake,
    _VALUE_REGISTER_RE,
    _root,
    _operand_registers,
    _run_start,
    _unwritten,
    _own_lepc,
    _routine_rows,
    _body_system_call,
    _copy_reconvergence,
)
