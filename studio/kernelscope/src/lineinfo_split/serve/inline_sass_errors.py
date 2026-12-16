"""Source diagnostics shared by inline-SASS replies, the page and agent clients."""
from __future__ import annotations

import json
import re


_CAUSES = {
    "syntax": "The inline SASS block has invalid syntax.",
    "compile": "The CUDA source containing the inline SASS block did not compile.",
    "match": "The inline SASS block could not be found in the compiled program.",
    "bind": "The inline SASS operands could not be matched to the compiled registers.",
    "patch": "The inline SASS instructions could not be added to the program.",
    "sched": "The inline SASS instructions could not be scheduled safely.",
    "oracle": "The generated inline SASS instructions failed verification.",
    "verification": "The generated inline SASS instructions failed verification.",
    "accept": "The patched program failed its output check.",
    "stale": "The build changed before the inline SASS patch was ready.",
    "cancelled": "The inline SASS patch was cancelled.",
    "response": "The server did not return an inline SASS result.",
    "engine": "Inline SASS could not be built on this server.",
    "unavailable": "Inline SASS is unavailable on this server.",
    "persist": "The inline SASS patch could not be saved.",
    "history": "The inline SASS patch could not be saved in history.",
    "record": "The inline SASS block information is missing or does not match this build.",
    "arch": "Inline SASS is not supported by the selected GPU architecture.",
}


# A bind refusal that is not about matching operands to registers states its own cause in place of the stage's.
_CODE_CAUSES = {
    "proxy_fence_half": "The inline SASS block writes only half of a fence.",
}


# Exceptions the scheduler never raises to refuse a block: a fill tier that raised one of these
# (the ladder records "<tier>: fill_partial raised: <exception>") hit a bug.
_BUG_EXCEPTIONS = ("KeyError", "AttributeError", "TypeError", "IndexError", "NameError", "UnboundLocalError",
                   "ZeroDivisionError", "AssertionError", "RecursionError", "NotImplementedError")


def _internal_error(*texts):
    """The cause when a fill tier raised one of _BUG_EXCEPTIONS, else None."""
    from ..ktime.refusal_text import raised_tiers
    for text in texts:
        for tier in raised_tiers(str(text or "")):
            if tier["error"].split("(", 1)[0].strip() in _BUG_EXCEPTIONS:
                return f"Internal error: the scheduler raised {tier['error']}."
    return None


def _positive(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _unknown_opcode(opcode, arch):
    """Say an opcode is absent only when the assembler's schema proves it."""
    if not isinstance(arch, str) or not re.fullmatch(r"sm_\d+[a-z]?", arch):
        return None
    from ..sasspatch import _load_assembler, schema_for_target, solver_root
    try:
        root = solver_root()
        name = schema_for_target(arch, root)
        if not name:
            return None
        _, assembler, _ = _load_assembler(root, name)
        names = {v.get("base_name") for v in assembler.schema.get("variants", {}).values()
                 if isinstance(v, dict)} - {None}
    except (OSError, ValueError, RuntimeError, ImportError):
        return None
    if names and opcode.split(".")[0] not in names:
        return f"{opcode} is not an instruction on {arch}."
    return None


# A dry register file: its unit in the reference's words (REGS), its scratch classes and its one-register class.
_DRY_FILES = {"R": ("register", "V, E, O, D, Q and X", "V"), "UR": ("uniform register", "UV, UD, UQ and UX", "UV"),
              "P": ("predicate", "VP", None), "UP": ("uniform predicate", "UVP", None)}


def _n(k, noun="", verb=("is", "are")):  # "1 register is", "2 hold"
    return f"{k}{' ' + noun if noun else ''}{'s' if noun and k != 1 else ''} {verb[k != 1]}"


def _either(routes):  # "a, b, or c.", or "" for none
    return ", ".join(routes[:-1] + [""]) + "or " * (len(routes) > 1) + routes[-1] + "." if routes else ""


def _dry_reason(d):
    """``(cause, route)`` of a dry scratch pool from bind's counts and follows, or None for another shape."""
    file = d.get("class") if isinstance(d, dict) else None
    if file not in _DRY_FILES or not isinstance(d.get("name"), str) or not all(
            isinstance(v := d.get(k), int) and not isinstance(v, bool) and v >= 0 for k in (
            "needs", "asked", "free", "live_across") + ("held", "binders") * (file in ("R", "UR"))
            + ("regcount",) * (file == "R") + tuple(k for k in ("desc_held", "late") if k in d)):
        return None
    (noun, classes, single), name, free, asked, needs = _DRY_FILES[file], d["name"], d["free"], d["asked"], d["needs"]
    head = f"The inline SASS block ran out of {noun}s ({file}) at {name}: {_n(free, noun)} free to the block"
    live = (f"the {noun}s not free, {_n(d['live_across'])} live across the block"
            + f", {_n(d.get('late', 0))} held for an earlier row's late read" * bool(d.get("late")))
    move = [f"move the block to where fewer {noun}s are live"] * (d.get("anywhere") is True)
    if single is None:
        takes = f", and its other {classes} {'name takes it' if free == 1 else f'names take all {free}'}" * bool(free)
        raw = " or ".join(p for p in (d["raw"] if isinstance(d.get("raw"), list) else ()) if isinstance(p, str))
        # in a block whose branch may split the warp, every uniform predicate name is held to the block's end
        to_end = file == "UP" and d.get("to_end") is True
        fewer = (f"reuse one {classes} name for {noun}s the block does not need at the same time and not on two ways "
                 "of that branch" if to_end
                 else f"keep fewer {classes} names live at once")
        shares = (f"A branch of the block may split the warp, so each {classes} name keeps its {noun} to the block's end"
                  if to_end else f"Two {classes} names share a {noun} only where they are never live on the same row")
        opts = _either([fewer] * bool(free)
                       + [f"write {raw} in place of {name} where the block does not need both at once"] * bool(raw)
                       + move)
        return (f"{head}{takes} (it has {asked} {classes} name{'s' * (asked != 1)}). Of {live} and the rest are the "
                f"block's own or reserved."), (
            f"{shares}, and {file}0 to {file}6 never grow" + (f", so {opts}" if opts else "."))
    grown, held, desc = d.get("grow") == "tried", d["held"], d.get("desc_held", 0)
    left = free - desc - held  # what the name could take at its rows
    place, past = d.get("place"), d.get("read_past")
    past = " and ".join(past) if isinstance(place, str) and isinstance(past, list) and past and all(
        isinstance(u, str) for u in past) else None
    fit = (f"the one place left for {name} is {place}, but by the register model a row that names {name} also reads "
           f"{past}, " + (f"which a count of {d['regcount']} keeps in reserve" if d.get("in_reserve") is True
                          else "which the block may not read") if past
           else f"each place left for {name} is followed by a register the block may not read, and by the register "
           f"model a row that names {name} reads that register too" if d.get("reads_past")
           else f"the {left} left {('has', 'have')[left != 1]} none of the alignment {name} needs" if left >= needs
           else f"{name} needs {needs}, but {_n(left, noun) if left else 'none is'} left")
    cap = f"The function was compiled with {d['regcount']} registers, and of" if file == "R" and not grown else "Of"
    cause = (f"{head} there{', counting the ones it may grow into' * grown}"
             + f", the descriptor pair bind adds for desc[AUTO] holds {desc} of them" * bool(desc)
             + f", its other {classes} names hold {held} of them while {name} is live" * bool(held)
             + f", and {fit}. {cap} {live}, "
             f"{_n(d['binders'], verb=('holds', 'hold'))} its binders and the rest are the block's own or reserved.")
    # Only routes bind followed (split) or saw at the name (alone)
    alone, s = d.get("alone") is True, d.get("split")
    by = {c: [n for n in s if s[n] == c] for c in s.values()} if isinstance(s, dict) else {}
    inside = (["write " + ", and ".join(", ".join(ns[:-1]) + " and " * (len(ns) > 1) + ns[-1] + (
        f" as a {c} name" if len(ns) == 1 and ns[0][:1] in "EO" else f" as {c} names")
        for c, ns in by.items())] * bool(by) + [f"keep fewer {classes} names live at once"] * bool(held and alone))
    routes = ["let the register count grow (on_pressure 'auto')"] * (d.get("grow") == "helps") + inside
    return cause, " ".join(p[0].upper() + p[1:] for p in ["Uniform registers never grow or spill." * (file == "UR"),
        "A name used inside the block's loop is held for the whole loop, so reuse one name for values the block does "
        "not need at the same time." * bool(d.get("loop") and held and alone),
        f"Keeping fewer names live at once cannot make room for {name}." * (not inside), _either(routes + move)] if p)


def _plain(text, arch=None, dry=None):
    """Keep the author's cause without tool output or repair commands on the page. ``dry``: the bind's
    detail, whose counts word a dry scratch pool."""
    text = str(text or "").split("\n")[0].strip()
    text = re.sub(r"^line \d+(?::\d+)?:\s*", "", text)
    unknown = re.search(r"sass_rw does not know ['\"]([^'\"]+)['\"]", text)
    if unknown:
        absent = _unknown_opcode(unknown[1], arch)
        if absent:
            return absent
        return (f"{unknown[1]} is not recognized by the register checker, "
                "so its register use cannot be verified.")
    if "scratch pool" in text or "free under this placement" in text:
        target = re.search(r"no free (?:uniform )?register for (\w+)", text)
        reason, route = _dry_reason(dry) or ("The inline SASS block needs more available registers"
                                             + (f" for {target[1]}." if target else "."), "")
        # bind's note (bind_raw._fence_note): a CALL or a row after the block that regflow counts as reading every
        # register
        note = re.search(r"\(the (?:CALL|row) at .*?so it counts that (?:CALL|row) as reading every register\)", text)
        return _joined(reason, route, note and note[0].replace("regflow", "register analysis"))
    # These tails address an API/operator, rather than the person editing the block.
    text = re.split(r"\b(?:POST /api/|help \{|repo:|see help|kbox |scripts/|python3?\s)|--[a-z]", text)[0]
    for old, new in (("cubin_b", "program instructions"), ("verify callback", "verification task"),
                     ("cubin", "compiled program"), ("pre-pass marker loops", "placeholder code"),
                     ("marker loops", "placeholder code"), ("marker twin", "unpatched program"),
                     ("marker loop", "inline SASS block"),
                     ("manifest", "block record"), ("oracle gate", "instruction check")):
        text = text.replace(old, new)
    if text.startswith(("workflow step ", "error: /", "Traceback")):
        return ""
    return text.rstrip(" :;—-.") + "." if text else ""


def _joined(*parts):
    """The non-empty parts as one text, since a fix the cause already holds is left out."""
    return " ".join(p for p in parts if p)


def diagnostics(payload, manifests=()):
    """Describe each known source problem. Unknown locations stay unknown, never line 1."""
    stage = str(payload.get("stage") or "engine").replace("inline-sass", "syntax")
    detail = payload.get("detail") or {}
    detail = detail if isinstance(detail, dict) else {}
    nested = detail.get("detail") or {}
    nested = nested if isinstance(nested, dict) else {}
    if detail.get("code") == "assemble":
        stage = "assemble"
    if payload.get("code") == "arch_unsupported":
        stage = "arch"
    if payload.get("code") in ("manifest_cubin_mismatch", "unstamped_manifest", "no_line_translation",
                               "bad_manifest", "no_manifest"):
        stage = "record"
    if payload.get("code") in ("marker_twin_not_runnable", "inline_sass_function_unpatched"):
        # a compare of an applied patch: the blocks are patched, but side 0 is the twin; a
        # refusal of p0 with a route that runs: the blocks are patched (or about to be) in another patch
        stage = ("compare_twin" if payload.get("compare") in (True, "summary")
                 else "twin" if payload.get("patch_id") == 0 and payload.get("hint") else "unpatched")
    blocks = [(m.get("file"), b) for m in manifests if isinstance(m, dict)
              for b in m.get("blocks", []) if isinstance(b, dict)]
    if stage == "record":
        blocks = []  # A mismatched record cannot supply trusted source coordinates.
    cause = {"assemble": "The inline SASS instruction did not assemble.",
             "unpatched": "The inline SASS block has not been applied to this build.",
             "twin": "Patch 0 of this build is the pre-pass marker twin, which cannot run.",
             "compare_twin": "The patch is applied, but 'compare' with no 'ref' runs the original cubin as "
                             "side 0, and for this build that is the pre-pass marker twin, which cannot run."}.get(
                 stage, _CODE_CAUSES.get(detail.get("code"),
                                         _CAUSES.get(stage, "The inline SASS patch could not be completed.")))
    reason = _plain(payload.get("error"), payload.get("arch"), nested)
    # Syntax, binding and assembly errors already name the offending instruction or operand, and
    # no_manifest names which build recorded no blocks and why.
    if (payload.get("code") == "no_manifest" and reason) or any(term in str(payload.get("error")) for term in
           ("sass_rw does not know", "scratch pool", "free under this placement")):
        cause = reason
    elif stage not in ("cancelled", "stale", "response", "unpatched", "twin", "compare_twin", "record") and reason \
            and not nested.get("problems"):
        cause += " " + reason
    # The fix the refusal names itself (the reply's hint) replaces the generic one, and is said once: not
    # again when the cause already holds it, in whatever case.
    hint = _plain(payload.get("hint")) if isinstance(payload.get("hint"), str) else ""
    fix = (("" if hint.rstrip(".").lower() in cause.lower() else hint) if hint
           else "Check the call and build again." if "counts that CALL as reading every register" in reason
           else "Build again to apply the block." if stage in ("cancelled", "stale", "response", "record")
           else "Check the block and build again.")
    from rsi_core.distribution import CUDA_ONLY_REASON
    if CUDA_ONLY_REASON in str(payload.get("error")):
        cause, fix = CUDA_ONLY_REASON, ""       # no edit of the block helps on a CUDA-only target
    internal = _internal_error(payload.get("error"), detail.get("error"), detail.get("raw_error"))
    if internal:
        cause, fix = internal, "This is a bug in CUDA Explorer, not in the block. Please report it with this message."
    # an internal error stands alone: another tier's explained dependency would hide it
    explain = {} if internal else payload.get("explain") or {}
    entries = []
    for problem in nested.get("problems") or []:
        if isinstance(problem, dict):
            entries.append((problem.get("file"), _positive(problem.get("line")),
                            _joined(cause, _plain(problem.get("message")), fix)))
    if isinstance(explain, dict):
        for dep in explain.get("deps") or []:
            if not isinstance(dep, dict) or not dep.get("sentence"):
                continue
            text = _joined(_plain(dep["sentence"]), _plain(explain.get("fix")) or fix)
            locations = [dep.get(key) or {} for key in ("producer", "consumer")]
            located = [at for at in locations if isinstance(at, dict) and _positive(at.get("line"))]
            # two of the compiler's rows: the kernel line they were compiled from, so a page never falls back
            # to the block's line for a pair the block did not write (SASS-FLOOR-GB). Only when
            # both rows are the compiler's, pre-patch rows no block holds: a pair that holds an unplaced row
            # of the block keeps the block's, and so does a one-row record, whose unnamed producer may be a
            # row of the block whose pinned control words hold the fix
            compilers = all(isinstance(at, dict) and not at.get("in_block") and at.get("base_row") is not None
                            for at in locations)
            if not located and compilers:
                located = [at["compiled_from"] for at in locations if isinstance(at.get("compiled_from"), dict)
                           and _positive(at["compiled_from"].get("line"))]
            entries.extend((at.get("file"), at["line"], text) for at in located)
            if not located:
                entries.append((None, None, text))
    if not entries:
        line = _positive(payload.get("line")) or _positive(detail.get("line")) or _positive(nested.get("line"))
        file = payload.get("file") or detail.get("file") or nested.get("file")
        bid = nested.get("block", detail.get("block"))
        candidates = [(f, b) for f, b in blocks if
                      (bid is None or b.get("id") == bid) and (not file or f == file) and
                      (line is None or b.get("line", 0) <= line <= b.get("end_line", b.get("line", 0)))]
        if file and line:
            entries = [(file, line, _joined(cause, fix))]
        elif candidates:
            entries = [(f, line or _positive(b.get("line")), _joined(cause, fix)) for f, b in candidates]
        else:
            entries = [(file, line, _joined(cause, fix))]
    out = []
    for file, line, text in entries:
        if not file and line:
            bid = nested.get("block", detail.get("block"))
            files = {f for f, b in blocks if (bid is None or b.get("id") == bid) and
                     b.get("line", 0) <= line <= b.get("end_line", b.get("line", 0))}
            if len(files) == 1:
                file = files.pop()
        where = (f" in {file}" if file else "") + (f" on line {line}" if line else "")
        message = f"Inline SASS{where}: {text}"
        item = {"file": file, "line": line, "severity": "error", "message": message,
                "actions": ["show-error", "compare-ref" if stage == "compare_twin" else "rebuild"]}
        if item not in out:
            out.append(item)
    return out


def describe(payload, manifests=()):
    """Keep machine codes and raw detail while every consumer receives the same plain message."""
    if not isinstance(payload, dict) or payload.get("ok") is True or payload.get("diagnostics"):
        return payload
    out = dict(payload)
    out["diagnostics"] = diagnostics(payload, manifests)
    out["error"] = out["diagnostics"][0]["message"]
    if payload.get("error"):
        out["detail"] = dict(payload.get("detail") or {}, raw_error=payload["error"])
    return out


def for_agent(payload):
    """An inline-SASS refusal as an MCP agent reads it (review: the fix came five or six times). Each
    diagnostic whose words are ``error``'s, past the "Inline SASS in <file> on line <n>: " lead its own file
    and line keys carry, points at ``error`` (a __clk__ pair has one per block). Nothing else changes: the
    engine's words stay verbatim in detail, and the page's reply, which the activity feed shows, keeps every
    copy, so this runs only on the MCP envelope (mcp_binding.slim_reply)."""
    if not isinstance(payload, dict) or payload.get("ok") is not False or not payload.get("diagnostics") \
            or not isinstance(payload.get("error"), str):
        return payload

    def words(message):
        return re.sub(r"^Inline SASS[^:]*: ", "", message) if isinstance(message, str) else message

    said = words(payload["error"])
    return dict(payload, diagnostics=[dict(d, message={"$same_as": "/error"})
                                      if isinstance(d, dict) and words(d.get("message")) == said else d
                                      for d in payload["diagnostics"]])


def for_operation(cfg, payload, *, manifests=None):
    """Use the recorded source coordinates, including for stale, cancelled and failed applies. A
    refusal that changed nothing (checkout_ops.expect_guard's) keeps its words: no block failed."""
    if not isinstance(payload, dict) or payload.get("diagnostics") or payload.get("nothing_changed") is True:
        return payload
    original = payload
    verification = payload.get("verification") or {}
    committed = payload.get("ok") is True
    if payload.get("ok") is True:
        if verification.get("status") != "failed":
            return payload
        payload = dict(payload, ok=False, stage="verification", error=verification.get("error"))
    if payload.get("stage") == "request" and payload.get("code") not in (
            "no_manifest", "bad_manifest", "manifest_cubin_mismatch", "unstamped_manifest",
            "no_line_translation", "marker_twin_not_runnable", "inline_sass_function_unpatched"):
        return payload
    name = payload.get("name")
    if manifests is None and isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        from .inline_sass_build import inline_sass_manifest_path
        try:
            with open(inline_sass_manifest_path(cfg.workdir, name)) as f:
                store = json.load(f)
            manifests = store.get("manifests") or []
        except (OSError, ValueError, AttributeError):
            pass
    out = describe(payload, manifests or [])
    if isinstance(out.get("run"), dict) and out["run"].get("invalidated"):
        out["run"] = dict(out["run"], invalidated_reason=out["error"], diagnostics=out["diagnostics"])
    if committed:
        out = dict(original, diagnostics=out["diagnostics"], error=out["error"], detail=out.get("detail"),
                   **({"run": out["run"]} if "run" in out else {}))
    return out
