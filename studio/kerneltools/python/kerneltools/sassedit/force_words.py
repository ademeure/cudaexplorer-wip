"""Explicit, fixed-size SASS experiments. Loaded on a refusal or a forced write.

The editor can refuse a pattern the user wants to test on hardware. Keep
cuda-edit's bounds, metadata and byte checks. The other checks report what
they saw without changing a single bit or claiming the result is verified.
"""
from __future__ import annotations

import re
import sys

from kerneltools.sassedit import cubin, edit_gate, session, verdict

KIND = "force_words"
WARNING = "UNVERIFIED (--force-words). The kernel may hang or compute wrong results."


def parse_word(text: str) -> bytes:
    """The integer spelling printed by the editor, distinct from a byte dump."""
    if not isinstance(text, str) or not re.fullmatch(r"0[xX][0-9a-fA-F]{32}", text):
        raise ValueError("a raw instruction needs 0x and 32 hex digits, most significant digit first")
    return int(text, 16).to_bytes(cubin.INSTR_BYTES, "little")


def table_kinds(data):
    """Read instruction kinds for the offset tables even under a disputed schedule.

    For a word that nvdisasm rejects, try its body with legal timing and
    barriers. Keep all other bits, including the overloaded reuse field.
    The full cubin oracle and the writer always see the requested words.
    """
    from rsi_core import ctrl, nvinfo_tables

    arch = nvinfo_tables.cubin_arch(data)
    if arch is None:
        return None
    decode = nvinfo_tables.nvdisasm_kinds(arch)

    def kinds(words):
        out = decode(words)
        missing = [i for i, kind in enumerate(out) if kind is None]
        if missing:
            neutral = ctrl.legality_ctrl()
            retry = [(words[i] & ~ctrl.SCHED_MASK) | neutral for i in missing]
            for i, kind in zip(missing, decode(retry)):
                out[i] = kind
        return out

    return kinds


def _findings(data, new, kernel, before, after, changed):
    unsupported = False
    for i in changed:
        for why in cubin.unsupported_controls(cubin.decode_control_word(after[i])):
            unsupported = True
            yield f"[{i}] {why}"
    # These encodings cannot be interpreted by the ordinary scheduler.
    if not unsupported:
        try:
            report = edit_gate._pinned_check(before, after, data=data, kernel=kernel, edited=changed)
            for key in ("error", "truncated", "unchecked"):
                if report.get(key):
                    yield "scheduler: %s" % report[key]
            found = report.get("hazards") or report.get("unverified")
            if found:
                yield from edit_gate._distinct_lines(edit_gate._lead_first(found), report["rows"],
                                                      ctl=edit_gate._word_ctl(after))
        except Exception as exc:  # The user may be testing a bug in this check.
            yield f"scheduler unavailable ({type(exc).__name__}): {exc}"
        try:
            from kerneltools.sassedit import regbudget
            regbudget.check_cubin(new, data, grow=False)
        except Exception as exc:
            yield f"register budget ({type(exc).__name__}): {exc}"
    else:
        yield "The scheduler and register checks did not run on the unsupported controls."


def _oracle(new):
    try:
        from kerneltools.sassedit import edit_cli
        bad = edit_cli.oracle_gate_bytes(new)
        return f"nvdisasm: {bad}" if bad else None
    except Exception as exc:
        # A history that requires a readable body receives this failure via guard.
        return f"nvdisasm unavailable ({type(exc).__name__}): {exc}"


def _record(data):
    return dict(kinds=[KIND], inputs=[data], tool="sass --force-words")


def require_apply(mode, check, function, sched):
    if check or function is not None or sched is not None or mode not in ("auto", "manual"):
        raise ValueError("--force-words needs a whole-kernel apply with no scheduling preset. "
                         "Keep the [0xPC] slots in order. Controls are taken as written.")


def _assemble(sass, arch, old, fields):
    """Assemble only the body, then put back the requested schedule without routing it."""
    from kerneltools.sassedit import text
    if text._human_sass_uses_symbolic_target(sass):
        raise ValueError("a new symbolic target needs retargeting. Give the exact instruction "
                         "as RAW=0x followed by its 32 hex digits.")
    control = cubin.decode_control(old)
    del control["reuse"]  # the changed operands supply their own .reuse bits
    try:
        enc = cubin.assemble(sass, arch=arch, oracle_verify=False)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{exc}\nFor a specific encoding, supply RAW=0x and 32 hex digits.") from exc
    return cubin.put_control(int.from_bytes(enc, "little"), control | fields).to_bytes(16, "little")


def _raw_word(sass, fields):
    if fields:
        raise ValueError("RAW= supplies every bit. Remove the control span on that row.")
    return parse_word(sass[4:].rstrip(";").strip())


def _apply(data, kernel, edits, arch=None, *, guard=None):
    from kerneltools.sassedit import edit_cli, hidden_desc
    instrs = cubin.CubinText(data).instructions(kernel)
    words = {}
    with hidden_desc.edited_kernel(lambda: [int.from_bytes(e, "little") for _, _, e in instrs]) as desc:
        for i, sass, fields in edits:
            edit_cli._require_idx(instrs, i)
            old = instrs[i][2]
            if not sass:
                words[i] = cubin.put_control(int.from_bytes(old, "little"), fields).to_bytes(16, "little")
            elif sass.startswith("RAW="):
                words[i] = _raw_word(sass, fields)
            else:
                arch = edit_cli._resolve_arch(arch, data, need_tables=False)
                words[i] = _assemble(sass, arch, old, fields)
        desc.check([int.from_bytes(words.get(i, enc), "little") for i, _, enc in instrs])
    return prepare(data, kernel, words, guard=guard)


def one_row(data, kernel, idx, sass, arch, stall):
    return _apply(data, kernel, [(idx, sass, {} if stall is None else {"stall": stall})], arch)


def _draft_edits(baseline, edited, kernel):
    """Reconcile the original slots once, without assembling or writing anything."""
    from kerneltools.sassedit import common, text
    labels, src = text._parse_human_text(baseline, reserved_slots=True)
    edited_labels, rows = text._parse_human_text(edited, reserved_slots=True, kernel=kernel)
    if len(src) != len(rows) or labels != edited_labels:
        raise ValueError("--force-words requires the original slots and labels. "
                         "Use text-edit without it to resize or retarget first.")
    edits = []
    for i, ((origin, old, _, _), (at, sass, control, _)) in enumerate(zip(src, rows, strict=True)):
        if origin != at:
            raise ValueError(f"keep slot [{origin}] in place and supply an instruction at row {i}")
        changed = not common.same_sass(old, sass)
        if control is not None or changed:
            edits.append((i, sass if changed else None, control or {}))
    return edits


def can_retry(baseline, edited, exc, diff, kernel):
    """Can the original draft be tried in place? Never run an experiment to answer."""
    if (getattr(exc, "kind", None) in ("nvinfo_tables", "hidden_desc_pair", "barrier_allocation")
            or "KI-327" in str(exc)):
        return False
    if not diff or not diff["fixed_layout"] or diff["identical"]:
        return False
    if "RAW=" not in edited:
        return True
    # RAW= needs its own width and control checks.
    try:
        for _, sass, fields in _draft_edits(baseline, edited, kernel):
            if sass and sass.startswith("RAW="):
                _raw_word(sass, fields)
        return True
    except ValueError:
        return False


def from_text(path, edited, kernel, *, baseline=None, data=None, guard=None):
    """Apply a draft to the caller's private input after it checked the base stamp."""
    from kerneltools.sassedit import edit_cli, textedit
    if data is None:
        data = edit_cli.read_file(path)
    if baseline is None:
        baseline, info = textedit.dump_kernel_text(path, kernel=kernel)
        kernel = info["kernel"]
    return _apply(data, kernel, _draft_edits(baseline, edited, kernel), guard=guard)


def prepare(data: bytes, kernel, words: dict, *, guard=None) -> tuple[bytes, dict]:
    """Patch an existing kernel and mark the exact bytes before a caller can use them."""
    ct = cubin.CubinText(data)
    kernel = ct.kernel_name(kernel)
    new = cubin._patch_slots(data, kernel, words, None, None, exact=True)
    if new == data:
        raise ValueError("no instruction changed. The original verdict is unchanged.")
    before = [int.from_bytes(e, "little") for _, _, e in ct.instructions(kernel)]
    after = before.copy()
    for i, enc in words.items():
        after[i] = int.from_bytes(enc, "little")
    changed = sorted(i for i in words if before[i] != after[i])
    findings = list(_findings(data, new, kernel, before, after, changed))
    oracle = _oracle(new)
    if oracle:
        findings.append(oracle)
        findings.append("To inspect a hardware trial, use kbox run on the saved cubin with "
                        "the original launch arguments and --dry-run. Compare outputs with "
                        "the original if you decide to launch it.")
    if guard is not None:
        # A history that already holds these bytes must be able to decline
        # the edit before we change the verdict for the existing version.
        guard(verdict.sha256(new), oracle)
    # The in-memory API may hand the bytes straight to a runner without a file write.
    verdict.record_write(new, **_record(data))
    stored = verdict.lookup(new)
    if stored["state"] == "verified" or KIND not in (stored.get("written") or {}).get("kinds", ()):
        raise ValueError("--force-words: the verdict store did not record the trial as unverified. "
                         "Retry in a session that can keep verdict records.")
    info = {"kernel": kernel, "n_before": len(before), "n_after": len(after),
            "changed": len(changed), "added": 0, "deleted": 0, "force_words": True, "forced_rows": changed,
            "warning": WARNING, "findings": findings, "ctrl_mode": "manual",
            "scheduled_rows": 0, "retargeted_branches": 0}
    session.note("force_words", info)
    return new, info


def write(out, data, new, info):
    """The CLI publishes only through the normal atomic cubin writer."""
    verdict.write_cubin(out, new, base=data, **_record(data))
    session.emit(WARNING, file=sys.stderr)
    for line in info["findings"]:
        session.emit("  " + line, file=sys.stderr)
    session.emit("Wrote %s with %d changed instruction(s) in %s." % (out, info["changed"], info["kernel"]))
    return 0
