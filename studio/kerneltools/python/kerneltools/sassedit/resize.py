"""``insert`` and ``delete``: resize edits that run the workflow verbs in an ephemeral bundle."""
from __future__ import annotations

import os
import re
import shutil
import tempfile


def jump_table_argv(dumpdir, row, src):
    """retarget-branches' jump-table flags for a kernel with a BRX (EIATTR_INDIRECT_BRANCH_TARGETS feeds
    the return-address proof of a CALL beside it); [] otherwise."""
    try:
        with open(src) as f:
            text = f.read()
    except OSError:
        return []
    if not re.search(r'"s":\s*"(?:@!?U?P\w+\s+)?BRXU?\b', text):
        return []
    return ["--indirect-targets-cubin",
            os.path.join(dumpdir, row.get("cubin_dir") or "cubin0", "cubin.cubin"),
            "--kernel", row["kernel"]]


def ldgsts_arch(cubin):
    """The arch the LDGSTS fill rule reads for ``cubin``, or None (the rule then applies: fail closed)."""
    return ldgsts_rule_arch(_edit_cli.read_file(cubin))


def ldgsts_gate(before_jsonl, after_jsonl, *, allow_hazard, out=None, arch=None, mcp=False):
    """The LDGSTS fill check of a staged qrc program against the one it edits: a new finding refuses
    unless ``allow_hazard``. Returns the report lines."""
    return _ldgsts.gate(ldgsts_new(before_jsonl, after_jsonl, arch=arch),
                        allow_hazard=allow_hazard, out=out, mcp=mcp)


def ldgsts_new(before_jsonl, after_jsonl, *, arch=None):
    """The edit's new LDGSTS fill findings ``[(row, why)]``, rows mapped to source rows by origin."""
    bt, bj, bo = _ldgsts.program(before_jsonl)
    at, aj, ao = _ldgsts.program(after_jsonl)
    before_row = {o: i for i, o in enumerate(bo) if o != "new"}
    return _ldgsts.new_findings((bt, bj), (at, aj), lambda i: before_row.get(ao[i]),
                                arch or _ldgsts.program_arch(before_jsonl))


def resize_cubin(cubin, *, insert_at=None, sass_lines=(), delete_at=None,
                 kernel=None, expect=None, stall=None, yield_=None,
                 wr_barrier=None, rd_barrier=None, wait_mask=None,
                 reclaim_stall=False, allow_hazard=False, mcp=False,
                 sched=None, sched_default=None):
    """Insert or delete rows of a raw cubin in an ephemeral workspace: dump, insert-sass/delete-sass,
    retarget-branches --strict, apply-project. Explicit control values pin the inserted rows (then
    hazard_gate); otherwise sass_sched places them. A delete carries its waits forward and marks a
    junction that apply-project settles on the filled words. ``reclaim_stall`` skips that fold.
    Returns (patched bytes, info); the caller
    owns the oracle-gated write. Any refusal raises ValueError with the failing step's output.

    ``sched`` is an insert's scheduling preset, and ``sched_default`` the caller's global setting
    ``(spelling, via)``, as for textedit.textedit_cubin; ``info["sched"]`` says what ran and where it
    came from. A delete uses the global preset for its junction rather than taking an insert-side
    ``sched`` argument."""
    if (insert_at is None) == (delete_at is None):
        raise ValueError("resize needs exactly one of insert_at / delete_at")
    if delete_at is not None and any(
            v is not None for v in (stall, yield_, wr_barrier, rd_barrier, wait_mask)):
        raise ValueError("control flags only apply to insert")
    if delete_at is not None and sched is not None:
        raise ValueError("sched only applies to insert: a delete uses the global scheduling preset")
    # a bad spelling, or a lowering the cubin's arch cannot run, refuses before any work
    choice = _sched.resolve_mode(sched, globals_=[sched_default] if sched_default else ())
    why = _sched.lowering_refusal(choice.sched, _tools._sm_from_cubin(cubin))
    if why:
        raise _common.refusal("sched", why)
    with tempfile.TemporaryDirectory(prefix="kbox_resize_") as td:
        dumpdir = os.path.join(td, "dump")
        _edit_cli._run_workflow(["dump", cubin, dumpdir])
        row = _edit_cli._resize_pick_kernel(dumpdir, kernel)
        src = os.path.join(dumpdir, row["sass"])
        staged = os.path.join(td, "edit.sass.jsonl")
        retargeted = os.path.join(td, "retargeted.sass.jsonl")
        if insert_at is not None:
            argv = ["insert-sass", src, staged, "--at-index", str(insert_at)]
            for line in sass_lines:
                argv += ["--sass", line]
            for flag, val in (("--stall", stall), ("--yield-flag", yield_),
                              ("--wrbar", wr_barrier), ("--rdbar", rd_barrier),
                              ("--wait", wait_mask)):
                if val is not None:
                    argv += [flag, str(val)]
        else:
            argv = ["delete-sass", src, staged, "--at-index", str(delete_at)]
            if reclaim_stall:
                argv.append("--reclaim-stall")
        if expect:
            argv += ["--expect", expect]
        step = _edit_cli._run_workflow(argv)
        absorb = step.facts.get("control_absorb")
        ret_argv = ["retarget-branches", staged, retargeted, "--strict", "--json",
                    *jump_table_argv(dumpdir, row, src)]
        if row.get("labels"):
            ret_argv.append("--labels")
        ret_report = _edit_cli._run_workflow(ret_argv).report("qrc-retarget-branches-v1")
        guard = ldgsts_gate(src, retargeted, allow_hazard=allow_hazard, arch=ldgsts_arch(cubin), mcp=mcp)
        shutil.copyfile(retargeted, src)
        patched = os.path.join(td, "patched.cubin")
        pinned = any(v is not None for v in (stall, wait_mask, wr_barrier, rd_barrier))
        # --oracle-gate: apply-project judges the bytes it wrote, so its writer can record them verified
        # (apply.py _record_output); its fact `verdict` says which
        apply_argv = ["apply-project", dumpdir, patched, os.path.join(td, "redump"), "--oracle-gate"]
        # pinned inserted rows ship as written (exact) so the hazard gate below decides, --allow-hazard
        # included, unless the insert names its own preset
        choice = _sched.pinned_choice(choice, all_pinned=insert_at is not None and pinned, gated=True)
        apply_argv += ["--sched-mode", choice.mode]
        # a lowering's grant: apply-project writes its below_contract label into the verdict store,
        # and this result carries it (sched.below_contract)
        grant = (_sched.unsafe_grant("kbox sass insert (kerneltools.sassedit.resize): apply-project "
                                     "records the below_contract label, and the result carries it")
                 if choice.sched.lowerings else None)
        # walk_judged_by_caller: the exact apply leaves a walk cut at its visit cap to the gate below
        with _sched.allow_unfilled_ldgsts(allow_hazard is True), _sched.walk_judged_by_caller():
            applied = _edit_cli._run_workflow(apply_argv, unsafe_measured=grant)
        data = _edit_cli.read_file(patched)
    stamp: dict = {}  # hazards_unchecked: an allowed write of a truncated walk
    src_data = _edit_cli.read_file(cubin)
    before = kernel_words(src_data, row["kernel"])
    after = kernel_words(data, row["kernel"])
    n_new = len(after) - len(before)

    def origin_of(i):
        if delete_at is not None:
            return i if i < delete_at else i + 1
        return i if i < insert_at else (None if i < insert_at + n_new else i - n_new)
    # NOP rows the fill added between inserted rows (noppad, D145): the inserted lines then are not
    # consecutive
    pads = sorted({int(r) for f in applied.facts.get("sched_nop_pads") or ()
                   if f.get("kernel") in (None, row["kernel"]) for r in f.get("rows") or ()})
    if insert_at is not None and pinned:
        # the scheduler checks the pinned rows as written; under exact they skipped its floors, so this
        # gate is then their only check
        gate = exact_gate if choice.mode == "exact" else hazard_gate
        hazards = gate(before, after, data=src_data, kernel=row["kernel"],
                       edited=range(insert_at, insert_at + n_new), origin_of=origin_of,
                       allow_hazard=allow_hazard, mcp=mcp, stamp=stamp)
    else:
        # no gate judged these words (a flagless insert, a delete): the walk of their own waits must
        # still finish. Its .reuse judgment (the reported case's backstop) needs origin_of to be the row map apply-project's
        # plan cleared with, which a fill's NOP pads can move off its count by place: with pads, that clear
        # stands alone
        hazards = shipped_walk_gate(
            after, sm=_edit_sm(src_data), label=row["kernel"], allow_hazard=allow_hazard is True,
            mcp=mcp, stamp=stamp, before=before, origin_of=origin_of, src_data=src_data,
            kernel=row["kernel"], reuse_cleared_elsewhere=bool(pads))
    hazards = guard + hazards
    echo, echo_why = [], None
    if insert_at is not None:
        # the assembler may fill an operand left out, changing what the row computes: on sm_80
        # `DFMA R4, R2, R6` reads back as `DFMA R4, R2, URZ, R6`
        echo, echo_why = inserted_rows_echo(
            _analyze.disasm_by_idx(_edit_cli.disasm_text(None, row["kernel"], data=data)),
            insert_at, sass_lines, pads=pads, n_added=len(after) - row["instruction_count"])
    return data, {
        **({"inserted_rows": echo} if echo else {}),
        **({"inserted_rows_omitted": echo_why} if echo_why else {}),
        **({"nop_pads": pads} if pads else {}),
        **stamp,
        "op": "insert" if insert_at is not None else "delete",
        "idx": insert_at if insert_at is not None else delete_at,
        "kernel": row["kernel"],
        "n_before": row["instruction_count"],
        "n_after": len(after),
        "retargeted_branches": int(ret_report["retargeted_branches"]),
        "control_absorb": absorb,
        "scheduling": (("pinned" if pinned else "sass_sched") if insert_at is not None
                       else "sass_sched" if applied.facts.get("junctions") else "preserved"),
        "sched_raised": sched_raised(applied.facts.get("sched_raised")),
        **({"sched_law_kept": sched_law_kept(applied.facts["sched_law_kept"])}
           if applied.facts.get("sched_law_kept") else {}),
        "verdict": applied.facts.get("verdict"),
        "oracle_gate": applied.facts.get("gate"),
        **({"hazards": hazards} if hazards else {}),
        **({"regcount_raised": applied.facts["regcount_raised"]}
           if applied.facts.get("regcount_raised") else {}),
        # the functions the hidden-descriptor gate judged and those it did not, with why
        **({"hidden_desc": applied.facts["hidden_desc"]} if applied.facts.get("hidden_desc") else {}),
        # the preset that ran, where it came from, and a lowering's label
        "sched": _sched.edit_report(choice, applied.facts),
    }


# a standalone integer immediate, not part of a register name (R4), a float (1.5) or a modifier (.64)
_INT_IMM_RE = re.compile(r"(?<![\w.])(0x[0-9a-f]+|\d+)(?![\w.])")


def _sass_parts(text):
    """Fold one row the way same_sass_text compares it; nvdisasm prints ``MOV R4, 1`` back as ``MOV R4,
    0x1``."""
    s = text.strip().rstrip(";").strip().casefold()
    s = _INT_IMM_RE.sub(lambda m: hex(int(m.group(1), 16 if m.group(1).startswith("0x") else 10)), s)
    m = re.match(r"(@!?\w+\s+)?(\S*)\s*(.*)$", s)
    head = (m.group(1) or "").strip() + " " + m.group(2)
    rest = m.group(3).strip()
    return head, [re.sub(r"\s+", "", op) for op in rest.split(",")] if rest else []


def same_sass_text(a, b):
    """Two SASS rows say the same thing, setting aside whitespace, case, a trailing ``;`` and how
    integer immediates are spelled. A label operand (``BRA `(.L_x_0)``) is not compared; None never
    matches."""
    if a is None or b is None:
        return False
    (ha, oa), (hb, ob) = _sass_parts(a), _sass_parts(b)
    if ha != hb or len(oa) != len(ob):
        return False
    return all(x == y or x.startswith("`(") or y.startswith("`(") for x, y in zip(oa, ob))


def _submitted_rows(sass_lines):
    return [ln.strip() for value in sass_lines for ln in value.splitlines() if ln.strip()]


def inserted_rows(listing, at, sass_lines, pads=()):
    """Each inserted row as written and as it reads back from ``listing`` (disasm_by_idx of the
    returned bytes): ``[{index, submitted, assembled, differs, note?}]``. The lines skip the fill's
    NOP ``pads``; a row not read back has ``assembled`` and ``differs`` None."""
    pads = set(pads)
    rows = []
    idx = at
    for text in _submitted_rows(sass_lines):
        while idx in pads:
            idx += 1
        got = listing.get(idx)
        got = got.strip() if got else None
        row = {"index": idx, "submitted": text, "assembled": got,
               "differs": None if got is None else not same_sass_text(text, got)}
        if got is None:
            row["note"] = ("this row could not be read back (nvdisasm gave no listing), "
                           "so nothing about it was verified")
        elif row["differs"]:
            row["note"] = ("%r reads back as %r: an operand or the opcode changed, "
                           "check it computes what you meant" % (text, got))
        rows.append(row)
        idx += 1
    return rows


def inserted_rows_echo(listing, at, sass_lines, *, pads, n_added):
    """``(rows, None)``, or ``([], why)`` when the added rows are not the lines plus the pads inside the
    block: pairing them would then report a wrong row as changed."""
    n_lines = len(_submitted_rows(sass_lines))
    inside = [p for p in pads if at <= p < at + n_lines + len(pads)]
    if n_added != n_lines + len(inside) or len(inside) != len(pads):
        return [], ("the insert added %d rows for %d line(s) and %d scheduler NOP pad(s) "
                    "inside the block, so which row holds which line is not known; "
                    "read the rows from %d on yourself" % (n_added, n_lines, len(inside), at))
    return inserted_rows(listing, at, sass_lines, pads=inside), None


def sched_raised(notes):
    """The apply's ``sched_raised`` notes as ``[{kernel, rows: [[row, old, new], ...]}]``: compiler rows
    whose stall the fill raised."""
    return [{"kernel": n.get("kernel") or n.get("label"),
             "rows": [list(r) for r in n.get("rows", [])]}
            for n in (notes or []) if n.get("rows")]


def sched_law_kept(notes):
    """The apply's ``sched_law_kept`` notes as ``[{kernel, pairs: [...]}]``: compiler word pairs
    below an inferred timing-law bound that the fill kept as NVIDIA wrote them, and the
    pairs the unproven-reach rule kept at NVIDIA's spacing ("rule": "unproven-reach")."""
    return [{"kernel": n.get("kernel") or n.get("label"), "pairs": list(n.get("pairs") or [])}
            for n in (notes or []) if n.get("pairs")]


def print_sched_law_kept(kept):
    from kerneltools.sassedit import sched as _sched
    for note in kept or []:
        for line in _sched.law_kept_lines(note["pairs"], " in %r" % (note["kernel"],)):
            _session.emit("  scheduling: " + line)


def print_sched_raised(raised):
    """One line per sched_raised note, listing every row it names (a kernel whose scheduler kept
    two attempts that each raised a row has two notes): ktime's identity gate reads these lines
    and refuses one that names more rows than it lists."""
    for note in raised or []:
        rows = note["rows"]
        _session.emit("  scheduling: raised the stall of %d compiler row(s) in %r to "
              "cover a floor at the edit (never lowered): %s"
              % (len(rows), note["kernel"],
                 ", ".join("row %d %d->%d" % tuple(r) for r in rows)))


def write_applied(cubin, out, data, info, allow_hazard):
    """The oracle-gated write of bytes apply-project already judged (resize, text-edit) -> error or None.
    A lowering that moved a row keeps its below_contract label on the written bytes."""
    return _edit_cli.gated_write(out, data, src=cubin, judged=info.get("oracle_gate"),
                                 kinds=edit_kinds(info, allow_hazard))


def edit_kinds(info, allow_hazard) -> list[str]:
    """The verdict-store kinds of an edit's output: ``allow_hazard`` when it let a finding through, and
    ``below_contract`` when a lowering moved a row below NVIDIA's contract."""
    return ((["allow_hazard"] if allow_hazard and info.get("hazards") else [])
            + (["below_contract"] if (info.get("sched") or {}).get("below_contract") else []))


def _resize_counts(info):
    n_ret = info["retargeted_branches"]
    return info["kernel"], info["n_before"], info["n_after"], n_ret if n_ret is not None else "?"


def _print_resize_sched(info):
    if info.get("sched") and info["scheduling"] != "preserved":
        _session.emit("  " + _sched.preset_line(info["sched"]))
    if info["scheduling"] == "sass_sched" and info.get("op") == "delete":
        _session.emit("  scheduling: deletion junctions settled via sass_sched")
    elif info["scheduling"] == "sass_sched":
        _session.emit("  scheduling: inserted control words regenerated via sass_sched "
              "(the scheduler-of-record; --stall/--wait-mask/--wr-barrier/"
              "--rd-barrier would pin them instead)")
    elif info["scheduling"] == "pinned":
        _session.emit("  scheduling: inserted control words PINNED by explicit flags "
              "(sass_sched regeneration skipped)")
    print_sched_raised(info.get("sched_raised"))
    print_sched_law_kept(info.get("sched_law_kept"))
    print_regcount_raised(info.get("regcount_raised"))
    for line in info.get("hazards") or ():
        _session.emit("  " + line)


def edit_insert(cubin, idx, sass_lines, out, *, kernel=None, expect=None,
                stall=None, yield_=None, wr_barrier=None, rd_barrier=None,
                wait_mask=None, allow_hazard=False, sched=None):
    """The `insert` verb: insert SASS lines before row ``idx`` and write ``out`` through the oracle gate;
    ``sched`` is the insert's scheduling preset."""
    data, info = resize_cubin(cubin, insert_at=idx, sass_lines=sass_lines, kernel=kernel, expect=expect,
                              stall=stall, yield_=yield_, wr_barrier=wr_barrier, rd_barrier=rd_barrier,
                              wait_mask=wait_mask, allow_hazard=allow_hazard, sched=sched)
    _session.note("sched_preset", info["sched"])
    if write_applied(cubin, out, data, info, allow_hazard):
        return 2
    _session.emit("inserted %d instruction(s) at [%d] in kernel %r (%d -> %d instructions, %s "
                  "branch(es) retargeted); wrote %s" % (len(sass_lines), idx, *_resize_counts(info), out))
    for r in info.get("inserted_rows") or ():
        if r.get("note"):
            _session.emit("  row [%d]: %s" % (r["index"], r["note"]))
    if info.get("nop_pads"):
        _session.emit("  scheduling: added NOP row(s) at %s between the inserted lines"
              % ", ".join("[%d]" % r for r in info["nop_pads"]))
    if info.get("inserted_rows_omitted"):
        _session.emit("  rows not echoed: " + info["inserted_rows_omitted"])
    _print_resize_sched(info)


def edit_delete(cubin, idx, out, *, kernel=None, expect=None, reclaim_stall=False, allow_hazard=False):
    """The `delete` verb: remove row ``idx`` and write ``out`` through the oracle gate. The row's
    stall/yield move to its predecessor and its wait mask to its successor, so no cross-seam
    distance shrinks (a shorter one breaks fma-class spacing silently); ``reclaim_stall`` keeps the
    survivors' words instead."""
    data, info = resize_cubin(cubin, delete_at=idx, kernel=kernel, expect=expect,
                              reclaim_stall=reclaim_stall, allow_hazard=allow_hazard)
    if write_applied(cubin, out, data, info, allow_hazard):
        return 2
    _session.emit("deleted instruction [%d] in kernel %r (%d -> %d instructions, %s branch(es) "
                  "retargeted); wrote %s" % (idx, *_resize_counts(info), out))
    if info.get("control_absorb"):
        _session.emit("  control-absorb: %s" % info["control_absorb"])
    elif reclaim_stall:
        _session.emit("  control-absorb: disabled (--reclaim-stall); re-verify cross-seam "
                      "stall spacing (4cy fma-class law)")
    _print_resize_sched(info)


def print_regcount_raised(raised):
    from kerneltools.sassedit import regbudget as _rb
    for line in _rb.describe(raised or []):
        _session.emit("  " + line)


def cmd_insert(a):
    if a.reuse is not None:
        raise ValueError("--reuse does not apply to insert (whole-kernel reassembly "
                         "does not emit reuse; set it afterwards via `control`)")
    return edit_insert(a.cubin, a.idx, a.sass, a.out, kernel=a.kernel, expect=a.expect, stall=a.stall,
                       yield_=a.yield_, wr_barrier=a.wr_barrier, rd_barrier=a.rd_barrier,
                       wait_mask=a.wait_mask, allow_hazard=a.allow_hazard,
                       sched=getattr(a, "sched", None))


def cmd_delete(a):
    return edit_delete(a.cubin, a.idx, a.out, kernel=a.kernel, expect=a.expect,
                       reclaim_stall=a.reclaim_stall, allow_hazard=a.allow_hazard)


from kerneltools.sassedit import analyze as _analyze  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import edit_cli as _edit_cli  # noqa: E402
from kerneltools.sassedit import ldgsts_guard as _ldgsts  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit.edit_gate import (  # noqa: E402
    _edit_sm, kernel_words, exact_gate, hazard_gate, ldgsts_rule_arch, shipped_walk_gate)
