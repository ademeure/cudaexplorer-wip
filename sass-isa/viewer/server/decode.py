"""Decode, assemble and the schema-side tools around them: /api/decode(_batch),
/api/assemble, /api/cross_decode, /api/flag_compat, /api/modcombo(_synth), /api/complete,
/api/suggest, /api/modifier_order, /api/sample_lines, /api/f2fp* and /api/value_diff. State lives on
`app.decode`.
"""
from __future__ import annotations

import base64
import contextlib
import gzip
import io
import json
import re
import sys
import threading
import time

import variant_resolve as VR
import sass_assemble as SA
import sass_assemble_text as SAT
from rsi_core.sass_text import split_operands
import schema_decode as SD
import value_divergence as VD
import viewerstore as VS
from viewer.server import config as VC
from viewer.server import assets as AS, corpus as C, disasm as D, evidence as EV
from viewer.server import memory as MEM, witness as W
from viewer.server.cache import LRU, PER_ARCH, FileMemo, file_identity, path_identity
from viewer.server.http import _instruction_hex, _json_object, _limit_offset, _qs, _str_field

try:  # F2FP three-layer consumer (tools/f2fp/layers.py), shared with the CLI.
    import layers as F2L
except ImportError:  # Not shipped (a trimmed deploy overlay).
    F2L = None


def api_value_diff(app, body: bytes) -> dict:
    """POST /api/value_diff {baseline_b64, edited_b64, dtype?, atol?, rtol?} ->
    value_divergence.diff()."""
    import base64
    req, error = _json_object(body)
    if error:
        return error
    try:
        base = base64.b64decode(req.get("baseline_b64", ""), validate=True)
        edit = base64.b64decode(req.get("edited_b64", ""), validate=True)
    except Exception as e:
        return {"ok": False, "error": f"bad base64: {e}"}
    if not base or not edit:
        return {"ok": False, "error": "empty buffer(s)"}
    dtype = req.get("dtype", "f64")
    try:
        atol = float(req.get("atol", 0.0))
        rtol = float(req.get("rtol", 0.0))
    except (TypeError, ValueError):
        return {"ok": False, "error": "atol/rtol must be finite non-negative numbers"}
    import math
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        return {"ok": False, "error": "atol/rtol must be finite non-negative numbers"}
    try:
        s = VD.diff(base, edit, dtype, atol, rtol)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"diff fail: {type(e).__name__}: {e}"}
    return {"ok": True, **s}


# Unchecked: no judge; fails: nothing builds; refused: an assembler guard. A hardware refusal needs
# encoding-bound evidence.
_UNCHECKED = (SA.OracleUnavailableError, SA.LegalityUnavailableError, SA.LegalityIdentityError,
              SA.ControlWordUnvouchedError)


def _refusal_kind(e) -> str:
    if isinstance(e, _UNCHECKED) or not isinstance(e, SA.AssembleError):
        return "unchecked"
    if type(e) is SA.AssembleError or isinstance(e, SA.ControlWordError):
        return "fails"
    return "refused"


def _assembled(asm, sass, control=None, reuse=None, offline=False) -> dict:
    """One line through the assembler as /api/assemble answers it: {ok: true, vk, sass, ic_hex, ...} or a
    refusal {ok: false, error, reasons, class, kind}. The caller holds app.asm_lock."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            # The online call is main's own, so an assembler that knows no `offline` still serves it.
            extra = {"offline": True} if offline else {}
            r = asm.assemble(sass, control=control, reuse=reuse, **extra)
    except SA.AssembleError as e:
        # Never expose the verification-off escape hatch on an interactive surface.
        out = {"ok": False, "error": str(e).replace(SA.ORACLE_ESCAPE_HINT, "").strip(), "reasons": list(e.reasons)[:8],
               "class": type(e).__name__, "kind": _refusal_kind(e)}
        if isinstance(e, SA.SmIllegalError):
            out["legality"] = e.legality
        return out
    except Exception as e:
        msg = (f"assemble fail: {type(e).__name__}: {e}").replace(SA.ORACLE_ESCAPE_HINT, "").strip()
        return {"ok": False, "error": msg, "class": type(e).__name__, "kind": "unchecked"}
    ic = r["ic"] & ((1 << 128) - 1)
    out = {"ok": True, "ins_key": r["vk"], "vk": r["vk"], "sass": r["sass"], "ic_hex": f"0x{ic:032x}"}
    # UR past the measured silicon limit encodes but faults at runtime.
    if isinstance(r.get("ur_range"), dict):
        out["ur_range"] = r["ur_range"]
    # An offline copy has no nvdisasm (scripts/viewer_download.py), so its bytes were checked
    # against our own decode only; the page says so.
    if SA.env_oracle_verify(default=True) is False:
        out["oracle_checked"] = False
    return out


def api_assemble(app, body: bytes) -> dict:
    """POST /api/assemble {sass, arch?, control?, reuse?, offline?}. `offline: true` never runs nvdisasm (the
    atlas sends it for a line the SASS Checker opened)."""
    local = getattr(app, "local_assembly", False)
    if getattr(app, "reference_note", None) and not local:  # inline atlas defaults also call this directly
        return D.off(app.reference_note)
    req, error = _json_object(body)
    if error:
        return error
    sass, error = _str_field(req, "sass")
    if error:
        return error
    sass = sass.strip()
    if not sass:
        return {"ok": False, "error": "empty sass"}
    if len(sass) > 512:
        return {"ok": False, "error": "input too long"}
    # Control 105-121 and reuse 122-125 are absent from SASS text; an int `reuse` forces 122-125.
    control = req.get("control") if isinstance(req.get("control"), dict) else None
    raw_reuse = req.get("reuse", None)
    if raw_reuse is None:
        reuse = None
    else:
        try:
            reuse = int(raw_reuse) & 0xF
        except (TypeError, ValueError):
            reuse = None
    ctx, error = app.req_ctx(req.get("arch"))
    if error:
        return error
    # A shared studio keeps nvdisasm off, so our own assembler alone makes the bytes and the answer says so.
    shared = app.cfg.shared
    with app.asm_lock:
        out = _assembled((ctx or app.primary)["asm"], sass, control, reuse,
                         offline=local or shared or req.get("offline") is True)
    if local and out.get("ok"):
        out.update(oracle_checked=False, off_note=app.reference_note)
    elif shared and out.get("ok"):
        out.update(oracle_checked=False, off_note=D.READBACK_OFF)
    # A word whose bits only nvdisasm can vouch for is refused offline (sass_assemble.py _offline_refusal);
    # here that is nvdisasm kept off, not a fault of the line.
    elif shared and out.get("class") == SA.OracleUnavailableError.__name__:
        return D.off(D.NVDISASM_OFF)
    return out


# The SASS Checker (app/asmpanel.js; docs/PAGES.md, "SASS Checker"): many lines in one request, checked by
# our own assembler only and never by nvdisasm (assemble offline=True), because the local viewer ships no
# NVIDIA tool. The page is public, so one person must not hold the assembler for everyone: one such request
# runs at a time (a cold SM loads inside it too), it answers a repeated line once, it takes the assembler lock
# a line at a time (a FifoLock, so the atlas's checks and /api/assemble asked meanwhile go next), and it stops
# at its time budget, which starts once its first line is read, naming the first line it left.
LINES_MAX = 256
LINE_CHARS_MAX = 512
# Every request the caps allow fits: the page sends each line cut one character past its cap, and JSON spells
# a character in at most 12 bytes (a character past U+FFFF escaped as two \uXXXX, as Python's json.dumps does).
LINES_BODY_MAX = LINES_MAX * (LINE_CHARS_MAX + 1) * 12 + 32 * 1024
LINES_BUDGET_S = 2.0
LINES_WAIT_S = 3.0        # another page's request waits out about one budget, then hears busy
LINES_LIMITS = {"lines": LINES_MAX, "line_chars": LINE_CHARS_MAX, "bytes": LINES_BODY_MAX,
                "seconds": LINES_BUDGET_S}
# Comments: /* ... */ (one left open runs to the end) and // to the end. Linear: a comment never spans another.
_COMMENT = re.compile(r"/\*.*?(?:\*/|\Z)|//.*", re.S)


# A byte order mark at either end of a line is space, as the page's trim() reads it, so a line that looks blank, or
# looks like NOP, is that. str.strip takes linear time; a regex here took quadratic time on a long run of
# spaces, and it runs before the line cap is read.
_SPACE_OR_BOM = "\ufeff" + "".join(c for c in map(chr, range(0x3001)) if c.isspace())


def _unmarked(line):
    return line.strip(_SPACE_OR_BOM) if "\ufeff" in line else line


# A label line of an nvdisasm listing (`.L_x_22:`, a function's `k:`, a section's `.text.k:`). nvdisasm 13.5
# defines a label in front of every instruction a per-instruction .nv.info table lists (rsi_core.nvinfo_notes),
# so a fragment pasted from its listing carries them. Lines alone cannot tell such a label from a branch's
# target, and neither needs to be told: a label holds no bytes, and a branch that names one fails on its own line.
_LABEL_LINE = re.compile(r"[A-Za-z_.$][\w.$]*:")


def _line_answer(line) -> "dict | None":
    """The answer a line gets without the assembler, or None when it needs it."""
    if len(line) > LINE_CHARS_MAX:
        return {"ok": False, "kind": "cap", "error": f"a line may have at most {LINE_CHARS_MAX} characters"}
    # Nothing but comments, spaces and semicolons: a blank line, or the hex half of a two-line nvdisasm row.
    bare = _COMMENT.sub("", line).strip()
    if not bare.replace(";", "").strip():
        return {"blank": True}
    if _LABEL_LINE.fullmatch(bare):
        return {"blank": True, "label": bare[:-1]}
    return None


def _branches(ctx, vk, ic) -> bool:
    """Whether word `ic` of form `vk` reads its target from its own address (a `branch_target` operand whose
    bias the word selects)."""
    form = (ctx["schema"].get("variants") or {}).get(vk) or {}
    ops = [o for op in form.get("operands") or () for o in [op, *(op.get("sub_operands") or ())]]
    return any(o.get("branch_target") and SAT.reads_own_address(o["branch_target"], ic) for o in ops)


# nvdisasm's address comment at the head of a line: `/*0030*/`, which it writes with four or more digits, so a
# shorter all-hex comment such as `/*abc*/` is the author's note, not an address.
_ADDRESS = re.compile(r"\s*/\*([0-9a-fA-F]{4,})\*/")


def _checked(ctx, line) -> dict:
    """`line` assembled where the assembler reads it, at address 0. A branch that writes a target says so
    (`branch: true`); one that writes none (WARPSYNC.ALL) has the same word at every address."""
    answer = _assembled(ctx["asm"], line, offline=True)
    if (answer.get("ok") and SAT.bare_numbers(_COMMENT.sub("", line))
            and _branches(ctx, answer["vk"], int(answer["ic_hex"], 16))):
        return {**answer, "branch": True}
    return answer


def _placed(ctx, line, pc) -> dict:
    """`line` assembled at address `pc`. The assembler reads a branch target as if the line were at address 0,
    so a branch is assembled with its target less `pc`, and the word that lands at `pc` goes where it says. A
    branch whose address comment names another address is refused: its target would point elsewhere."""
    answer = _checked(ctx, line)
    if not answer.get("branch"):
        return answer
    said = _ADDRESS.match(line)
    if said and int(said.group(1), 16) != pc:
        return {"ok": False, "kind": "fails",
                "error": f"these bytes start at 0x0, so this branch sits at 0x{pc:x}, not at the "
                         f"0x{int(said.group(1), 16):x} it names, and its target would move"}
    if not pc:
        return {**answer, "at": pc}
    moved = SAT.move_pcrel_target(_COMMENT.sub("", line), -pc)
    if moved is None:                           # it moves only a line with exactly one bare number
        n = len(SAT.bare_numbers(_COMMENT.sub("", line)))
        return {"ok": False, "kind": "fails",
                "error": f"its branch target cannot be placed at 0x{pc:x}: the line has {n} bare numbers, "
                         "and only a line with one names its target"}
    placed = _assembled(ctx["asm"], moved, offline=True)
    if not placed.get("ok"):
        return {**placed, "error": f"placed at 0x{pc:x} as {moved.strip()!r}: {placed['error']}"}
    # The readback is the typed line's: the moved text reads as it only at `pc`.
    return {**placed, "sass": answer["sass"], "branch": True, "at": pc}


# An indirect branch's mnemonic at the head of a readback, after its guard: `@!P0 BRX R2 -0x40`.
_INDIRECT = re.compile(r"\s*(?:@!?U?P(?:T|\d+)\s+)?(BRXU?)\b")


def _lines_cubin(arch, rows, cut) -> dict:
    """The lines' words in one minimal cubin (tools/stall/synthelf.py: an ELF header, a symbol table and
    one .text section, which nvdisasm and cuobjdump read and no GPU loads), or why there is none."""
    from stall import synthelf  # noqa: PLC0415  -- tools/ is on sys.path; only a cubin needs it
    if cut:
        return {"cubin_refused": f"a cubin needs every line checked, and {cut['error']}"}
    if any(not r.get("blank") and not r.get("ok") for r in rows):
        return {"cubin_refused": "a cubin needs every line to assemble"}
    words = [int(r["ic_hex"], 16) for r in rows if r.get("ok")]
    if not words:
        return {"cubin_refused": "there is no instruction to put in it"}
    # nvdisasm stops on an indirect branch in a cubin without the table of its targets, which this minimal one
    # cannot carry ("Could not establish the target of 'BRX'"); the same words read as a .bin
    indirect = sorted({m.group(1) for r in rows if r.get("ok") and (m := _INDIRECT.match(r.get("sass") or ""))})
    if indirect:
        return {"cubin_refused": f"a cubin with {' or '.join(indirect)} needs a table of its targets, which this one "
                                 "cannot carry, so nvdisasm could not read it; the .bin holds the same words"}
    flags = synthelf.FALLBACK_EFLAGS.get(arch)
    if flags is None:
        return {"cubin_refused": f"the ELF flags of an {arch} cubin are not known here"}
    data = synthelf.wrap_ics(words, synthelf.DonorMeta(flags, {}, None), kernel="sass_lines")
    return {"cubin_b64": base64.b64encode(data).decode("ascii")}


def api_assemble_lines(app, body: bytes) -> dict:
    """POST /api/assemble_lines {arch, lines, place?, cubin?}. rows[i] answers lines[i] with {blank: true}
    ({blank: true, label} for a label line, which holds no bytes), {ok: true, vk, sass, ic_hex, branch?} or
    {ok: false, error, kind}, up to `cut` {at, code, error}: the first line left unchecked, past the line cap
    or the time budget. Each line is read at address 0, or with `place: true` at 16 bytes past the line before
    it (a blank or label line takes none), so a branch's word goes where
    it says from where it lands. `cubin: true` places the lines and adds their words as `cubin_b64` when every
    line assembled, else `cubin_refused`. Every answer carries the caps as `limits`."""
    req, error = _json_object(body)
    if error:
        return {**error, "limits": LINES_LIMITS}
    lines = req.get("lines")
    if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
        return {"ok": False, "error": "lines must be a list of strings", "limits": LINES_LIMITS}
    if not app.decode.lines_slot.acquire(timeout=LINES_WAIT_S):
        return {"ok": False, "code": "busy", "limits": LINES_LIMITS, "_status": 503,
                "error": "the assembler is checking someone else's lines: try again in a moment"}
    try:
        ctx, error = app.req_ctx(req.get("arch"))
        if error:
            return {**error, "limits": LINES_LIMITS}
        ctx = ctx or app.primary
        place = req.get("place") is True or req.get("cubin") is True
        rows, cut, answers, pc = [], None, {}, 0
        deadline = None
        def in_time():
            # The first line the assembler reads always runs, so every request gains, and the budget starts after
            # it, so an engine that is still loading the schema (the 13.5 sm_103a one is 50 MB) cuts no other line.
            return deadline is None or time.monotonic() <= deadline

        for at, line in enumerate(lines[:LINES_MAX]):
            line = _unmarked(line)
            key = (line, pc) if place else line
            if key not in answers:
                answer = _line_answer(line)
                if answer is None and in_time():
                    with app.asm_lock:
                        if in_time():       # again, since another request may have held the lock long
                            answer = _placed(ctx, line, pc) if place else _checked(ctx, line)
                            if deadline is None:
                                deadline = time.monotonic() + LINES_BUDGET_S
                if answer is None:
                    cut = {"at": at, "code": "budget",
                           "error": f"the {LINES_BUDGET_S:g} s a check may take ran out at line {at + 1}"}
                    break
                answers[key] = answer
            rows.append(answers[key])
            pc += 0 if answers[key].get("blank") else 16
        if cut is None and len(lines) > LINES_MAX:
            cut = {"at": LINES_MAX, "code": "lines", "error": f"only the first {LINES_MAX} lines are checked"}
    finally:
        app.decode.lines_slot.release()
    out = {"ok": True, "arch": ctx["arch"], "rows": rows, "limits": LINES_LIMITS}
    if getattr(app, "local_assembly", False):
        out.update(oracle_checked=False, off_note=app.reference_note)
    if cut:
        out["cut"] = cut
    if req.get("cubin") is True:
        out.update(_lines_cubin(ctx["arch"], rows, cut))
    return out


def _flag_samples(app) -> dict:
    if app.decode.flag_samples is None:
        # Samples must belong to their arch; sibling keys can collide.
        path = AS._primary_flat_asset(app, "samples.json")
        try:
            if path is None:
                raise OSError("no samples.json for the primary architecture")
            with open(path) as fh:
                got = json.load(fh)
            app.decode.flag_samples = got if isinstance(got, dict) else {}
        except (OSError, json.JSONDecodeError):
            app.decode.flag_samples = {}
    return app.decode.flag_samples


def _set_field(ic: int, start: int, length: int, value: int) -> int:
    mask = ((1 << length) - 1) << start
    return (ic & ~mask) | ((int(value) << start) & mask)


def _flag_witness(app, schema: dict, asm, vk: str, v: dict, bit: int) -> "int | None":
    """An IC for `vk`'s route: primary samples, then canonical sample SASS and a constraint-built
    word, each re-routed live."""
    ck = (W._schema_key(app, schema), vk, bit)
    hit = app.witness.flag_witness.lookup(ck)    # one read: another thread's insert may trim it
    if hit is not None:
        return hit
    candidates: list[int] = []
    if schema is app.schema:
        raw = (_flag_samples(app).get(vk) or {}).get("sample_ic")
        if raw:
            try:
                sample_ic = int(str(raw), 0)
                candidates.extend([sample_ic & ~(1 << bit), sample_ic])
            except (TypeError, ValueError):
                pass
    sample = (v.get("sample_disasm") or "").strip()
    if sample:
        try:
            with app.asm_lock, contextlib.redirect_stdout(io.StringIO()):
                assembled = asm.assemble(sample)
            sample_ic = int(assembled["ic"])
            candidates.extend([sample_ic & ~(1 << bit), sample_ic])
        except Exception:
            pass
    try:
        candidates.append(W.base_witness_ic(v))
    except (KeyError, TypeError, ValueError):
        pass
    for ic in candidates:
        try:
            if SD.find_variant_key(schema, ic) == vk:
                app.witness.flag_witness[ck] = ic
                return ic
        except Exception:
            continue
    for ic in candidates:
        try:
            op = v.get("opcode") or {}
            if SD.bit_field(ic, op.get("start", 0), op.get("len", 0)) != op.get("value"):
                continue
            if any("value" in p and
                   SD.bit_field(ic, p.get("start", 0), p.get("len", 0)) != p["value"]
                   for p in (v.get("opcode_parts") or [])):
                continue
            if SD.routing_disqualified(v, ic):
                continue
            app.witness.flag_witness[ck] = ic
            return ic
        except Exception:
            continue
    return None


def _sass_operand_kind(token: str) -> str:
    """Coarse, stable operand shape used only for schema/oracle comparison."""
    t = token.strip()
    bare = re.sub(r"^[!~+-]+", "", t).replace(".reuse", "")
    if re.fullmatch(r"UP(?:T|\d+)", bare, re.I):
        return "UP"
    if re.fullmatch(r"P(?:T|\d+)", bare, re.I):
        return "P"
    if re.fullmatch(r"UR(?:Z|\d+)", bare, re.I):
        return "UR"
    if re.fullmatch(r"R(?:Z|\d+)", bare, re.I):
        return "R"
    low = bare.lower()
    if low.startswith("desc[") or low.startswith("gdesc[") or low.startswith("idesc["):
        return "desc"
    if low.startswith("tmem["):
        return "tmem"
    if low.startswith("c[") or low.startswith("cx["):
        return "c"
    if bare.startswith("["):
        has_ur = bool(re.search(r"\bUR(?:Z|\d+)\b", bare, re.I))
        has_r = bool(re.search(r"(?<!U)\bR(?:Z|\d+)\b", bare, re.I))
        residue = re.sub(r"\bU?R(?:Z|\d+)\b", "", bare, flags=re.I)
        has_i = bool(re.search(r"(?:0x[0-9a-f]+|\b\d+\b)", residue, re.I))
        if has_r:
            return "RURI" if has_ur and has_i else "RUR" if has_ur else "RI" if has_i else "R"
        if has_ur:
            return "URI" if has_i else "UR"
        return "mem"
    if re.match(r"^(?:0x[0-9a-f]+|0f[0-9a-f]+|\d|\.\d|INF|QNAN|SNAN)", bare, re.I):
        return "I"
    m = re.match(r"([A-Za-z][A-Za-z0-9_]*)", bare)
    return m.group(1).upper() if m else "?"


def _sass_structure(sass: str) -> dict:
    text = (sass or "").strip()
    text = re.sub(r"^@!?U?P(?:T|\d+)\s+", "", text, flags=re.I)
    head, _, tail = text.partition(" ")
    root = head.split(".", 1)[0].upper()
    operands = [_sass_operand_kind(t) for t in split_operands(tail.strip().rstrip(";")) if t]
    return {"root": root, "operands": operands, "count": len(operands)}


def _flag_compat_one(app, schema: dict, asm, arch: str, vk: str, bit: int) -> dict:
    v = (schema.get("variants") or {}).get(vk)
    base = {"vk": vk, "bit": bit}
    if not isinstance(v, dict):
        return {**base, "status": "inconclusive", "error": "unknown variant"}
    flag = next((f for f in (v.get("flags") or [])
                 if isinstance(f, dict) and f.get("bit") == bit), None)
    if flag is None:
        return {**base, "status": "inconclusive",
                "error": "bit is not a declared top-level flag"}
    base["name"] = flag.get("name") or "?"
    witness = _flag_witness(app, schema, asm, vk, v, bit)
    if witness is None:
        return {**base, "status": "inconclusive",
                "error": "no witness routes to this variant"}
    ic_off = witness & ~(1 << bit)
    ic_on = witness | (1 << bit)
    base["witness_off_hex"] = f"0x{ic_off:032x}"
    base["witness_hex"] = f"0x{ic_on:032x}"
    try:
        ours_v = SD.find_variant(schema, ic_on)
        if ours_v is None:
            return {**base, "status": "inconclusive",
                    "error": "our decoder rejects the flag-set witness"}
        ours_sass = SD.decode_ic(ours_v, ic_on)
    except Exception as e:
        return {**base, "status": "inconclusive",
                "error": f"our decode failed: {type(e).__name__}: {e}"}
    oracle = D.disasm_word(app, ic_on, arch)
    if not oracle.get("ok"):
        return {**base, "status": "inconclusive",
                "error": oracle.get("error") or "oracle rejects witness"}
    oracle_off = D.disasm_word(app, ic_off, arch)
    if not oracle_off.get("ok"):
        return {**base, "status": "inconclusive",
                "error": oracle_off.get("error") or
                         "oracle rejects cleared-bit witness"}
    oracle_sass = oracle.get("sass") or ""
    oracle_off_sass = oracle_off.get("sass") or ""
    our_shape = _sass_structure(ours_sass)
    oracle_shape = _sass_structure(oracle_sass)
    oracle_off_shape = _sass_structure(oracle_off_sass)
    declared_shape = _sass_structure(v.get("sample_disasm") or v.get("base_name") or "")
    if (not our_shape["root"] or not oracle_shape["root"] or
            not oracle_off_shape["root"]):
        status = "inconclusive"
    elif (declared_shape["root"] and
          declared_shape["root"] != oracle_shape["root"]):
        status = "opcode-routing"
    elif (our_shape["root"] != oracle_shape["root"] or
          oracle_off_shape["root"] != oracle_shape["root"]):
        status = "opcode-routing"
    elif oracle_off_shape["operands"] != oracle_shape["operands"]:
        status = ("compatible" if our_shape == oracle_shape else
                  "unmodeled-structural")
    else:
        status = "compatible"
    if status == "compatible":
        def _head_mods(sass):
            text = re.sub(r"^@!?U?P(?:T|\d+)\s+", "", (sass or "").strip(),
                          flags=re.I)
            return set(text.split(" ")[0].upper().split(".")[1:])
        fname = str(base.get("name") or "").upper()
        if fname and fname != "?" and not (
                fname in _head_mods(oracle_sass) and
                fname not in _head_mods(oracle_off_sass)):
            status = "inconclusive"
            base["error"] = "flag token does not toggle in oracle output"
    return {
        **base, "status": status, "declared": declared_shape,
        "our": {**our_shape, "sass": ours_sass},
        "oracle_off": {**oracle_off_shape, "sass": oracle_off_sass},
        "oracle": {**oracle_shape, "sass": oracle_sass},
    }


def api_flag_compat(app, body: bytes) -> dict:
    """POST /api/flag_compat {pairs: [{vk, bit}], arch?}: batched, cached schema-vs-oracle flag
    audit. Compatible = same mnemonic root and the oracle's set-state shape."""
    req, error = _json_object(body)
    if error:
        return error
    pairs = req.get("pairs")
    if not isinstance(pairs, list) or len(pairs) > 256:
        return {"ok": False, "error": "pairs must be a list of at most 256 entries"}
    ctx, error = app.req_ctx(req.get("arch"))
    if error:
        return error
    ctx = ctx or app.primary
    schema, asm, arch = ctx["schema"], ctx["asm"], ctx["arch"]
    results = []
    for pair in pairs:
        try:
            vk = str(pair.get("vk") or "")
            bit = int(pair.get("bit"))
        except (AttributeError, TypeError, ValueError):
            results.append({"status": "inconclusive", "error": "bad pair"})
            continue
        if not vk or len(vk) > 256 or not 0 <= bit < 105:
            results.append({"vk": vk, "bit": bit, "status": "inconclusive",
                            "error": "invalid variant or bit"})
            continue
        ck = (W._schema_key(app, schema), vk, bit)
        with app.decode.flag_compat_lock:
            got = app.decode.flag_compat.get(ck)
            if got is None:
                got = _flag_compat_one(app, schema, asm, arch, vk, bit)
                # Cache conclusive verdicts only; oracle outages remain retryable.
                if got.get("status") != "inconclusive":
                    app.decode.flag_compat[ck] = got
        results.append(got)
    return {"ok": True, "arch": arch, "results": results}


def _field_breakdown(v: dict, ic: int) -> list[dict]:
    """Per-field view of a decoded instruction from the real decoder; never raises."""
    out: list[dict] = []
    op = v.get("opcode") or {}
    if "start" in op and "len" in op:
        out.append({
            "kind": "opcode",
            "label": v.get("base_name") or "",
            "bits": [op["start"], op["len"]],
            "value": SD.bit_field(ic, op["start"], op["len"]),
        })
    p = v.get("predicate")
    if p:
        out.append({
            "kind": "predicate",
            "label": "@P",
            "bits": [p["start"], p["len"]],
            "value": SD.bit_field(ic, p["start"], p["len"]),
        })
    for o in v.get("operands") or []:
        bits = o.get("bits") or []
        try:
            rendered = SD.operand_str(o, ic, v.get("base_name") or "", v)
        except Exception:
            rendered = "?"
        out.append({
            "kind": "operand",
            "label": f"[{o.get('index')}] {o.get('kind') or '?'}",
            "bits": bits[0] if bits else None,
            "value": SD.bit_field(ic, bits[0][0], bits[0][1]) if bits else None,
            "text": rendered,
        })
    for g in v.get("modifier_groups") or []:
        try:
            val = SD.group_value(g, ic)
        except Exception:
            continue
        name = (g.get("values") or {}).get(str(val))
        win = ([g["start"], g["len"]] if "start" in g and "len" in g
               else (g.get("bits") or [None])[0])
        out.append({
            "kind": "modifier",
            "label": g.get("id") if isinstance(g.get("id"), str) else "modifier",
            "bits": win,
            "value": val,
            "text": name or "",
        })
    return out


# Stands in for a schema's control_code.fields, so it keeps the schema's names, which swap the
# barriers: `r-bar` [110,3] is the write barrier and `w-bar` [113,3] the read barrier
# (app/kernel.js CTRL_BITS, the engine's control_word). Same rule as ctrlword.mjs.
_DEFAULT_CTRL_FIELDS = {
    "stall": (105, 4),
    "y": (109, 1),
    "r-bar": (110, 3),
    "w-bar": (113, 3),
    "b-mask": (116, 6),
}


def _ctrl_str(schema: dict, ic: int) -> str:
    """`B…:R…:W…:Y:S…` (R the read barrier, W the write barrier) from the schema's
    control_code.fields when it has every window, else from the fixed windows."""
    fields = (schema.get("control_code") or {}).get("fields")
    complete = isinstance(fields, dict) and all(
        fields.get(k) is not None for k in _DEFAULT_CTRL_FIELDS)
    cc = fields if complete else _DEFAULT_CTRL_FIELDS
    def get(win):
        return (ic >> win[0]) & ((1 << win[1]) - 1)
    stall = f"{get(cc['stall']):02d}"
    yld = "Y" if get(cc["y"]) == 0 else "-"
    rv, wv = get(cc["w-bar"]), get(cc["r-bar"])
    rbar = "-" if rv == 7 else str(rv)
    wbar = "-" if wv == 7 else str(wv)
    bmask = get(cc["b-mask"])
    bstr = "".join(str(i) if bmask & (1 << i) else "-" for i in range(6))
    return f"B{bstr}:R{rbar}:W{wbar}:{yld}:S{stall}"


def _ranked_matches(schema: dict, ic: int) -> list:
    """Every qualified variant in resolver order (VR.ranked_matches) with its qualification
    primitive. A native schema's scan reads only the variants whose opcode `ic` may hold, which
    ranks them alike: the rank compares file positions, and the subset keeps their order."""
    if VS.is_native(schema):
        variants = schema.get("variants") or {}
        schema = VS.subset(schema, [vk for _i, vk in VS.opcode_candidates(variants, ic)])
    return VR.ranked_matches(schema, ic)


def _decoded_variant(v: dict, ic: int, vk: str, lossless: bool) -> dict:
    """The decoded variant's common wire fields for exact and ordered words."""
    try:
        with SD.lossless_fi() if lossless else contextlib.nullcontext():
            sass = SD.decode_ic(v, ic)
    except Exception as e:
        return {"ok": False, "error": f"decode fail: {type(e).__name__}: {e}"}
    return {"ok": True, "matched": True, "sass": sass, "vk": vk,
            "ins_key": v.get("ins_key") or vk, "base_name": v.get("base_name")}


def _api_decode_auto_order(hex_str: str, schema: dict, lossless: bool,
                           only_order: "str | None" = None) -> dict:
    """auto_order / order= for /api/decode: try nsight (lo||hi), be, le (first to route wins);
    `only_order` pins."""
    candidates = [
        ("nsight", SD.parse_cuobjdump_hex(hex_str)),
        ("be", int(hex_str, 16)),
        ("le", int.from_bytes(bytes.fromhex(hex_str), "little")),
    ]
    if only_order:
        candidates = [c for c in candidates if c[0] == only_order]
    for order, ic in candidates:
        ranked = _ranked_matches(schema, ic)
        if not ranked:
            continue
        vk, v, _score = ranked[0]
        out = _decoded_variant(v, ic, vk, lossless)
        if not out["ok"]:
            return out
        return {
            **out,
            "used_order": order,
            "ctrl": _ctrl_str(schema, ic),
            "alt_matches": [
                {"vk": avk, "ins_key": av.get("ins_key") or avk, "score": s}
                for avk, av, s in ranked[1:4]
            ],
        }
    return {"ok": True, "matched": False, "sass": None, "vk": None,
            "ins_key": None, "base_name": None,
            "used_order": candidates[0][0],
            "ctrl": _ctrl_str(schema, candidates[0][1]), "alt_matches": []}


# deferred_districts.json names unrouted oracle-legal values; absence is unknown.
def _load_deferred(app, label):
    import base64
    p = AS._arch_asset_path(app, label, "deferred_districts.json")
    if not p:
        return None
    try:
        doc = json.loads(open(p).read())
        loaded = []
        for d in doc.get("districts") or []:
            lo, hi = d["span"]
            loaded.append({
                "opcode": d["opcode"], "lo": lo, "mask": (1 << (hi - lo)) - 1,
                "bitmap": gzip.decompress(base64.b64decode(d["bitmap_gz_b64"])),
                "shape": d.get("shape"),
                "reason": d.get("reason"), "doc": d.get("doc")})
        return loaded
    except Exception:
        return None


def _deferred_refusal(app, arch, ic):
    label = arch or app.arch
    for d in app.decode.deferred_districts.get_or_compute(
            label, lambda: _load_deferred(app, label)) or ():
        if (ic & 0xFFF) != d["opcode"]:
            continue
        v = (ic >> d["lo"]) & d["mask"]
        if d["bitmap"][v >> 3] & (1 << (v & 7)):
            return {"shape": d["shape"], "reason": d["reason"],
                    "doc": d["doc"]}
    return None


def route_on_assembler(arch: str, schema: dict, asm, path: str, identity) -> None:
    """Route `schema`'s words on the engine its assembler uses, so the arch runs one engine, when
    that engine routes as the schema does. `identity` is the file's before `schema` and `asm` were
    read from `path`: if it has moved since, they may not be the same bytes, and the words route on
    a spill of `schema`. An arch whose assembler routes differently keeps a second engine."""
    routing_file = getattr(asm, "routing_file", None)
    file = routing_file() if routing_file else None
    if file is None:
        if routing_file:
            print(f"  {arch}: words route on an engine of their own, because the assembler's "
                  "reserved overrides can move a word to another variant", file=sys.stderr)
        return
    try:
        SD.bind_schema_path(schema, file)
    except OSError:
        return
    if file_identity(path) != identity:
        SD.invalidate_schema(schema)


def api_decode(app, body: bytes) -> dict:
    """Decode a 16-byte word against the live schema (32 hex, the raw 128-bit word); `auto_order`
    tries nsight/be/le, `order` pins one."""
    req, error = _json_object(body)
    if error:
        return error
    return _decode_request(app, req)


def _decode_request(app, req: dict, *, detailed: bool = True) -> dict:
    """Single and batch inspection share a decoded request, never HTTP re-entry."""
    hex_str, error = _str_field(req, "hex")
    if error:
        return error
    hex_str, error = _instruction_hex(hex_str)
    if error:
        return error
    # IC order is one 128-bit number; ordered decoding also accepts lo||hi.
    ic = int(hex_str, 16)
    ctx, error = app.req_ctx(req.get("arch"))
    if error:
        return error
    schema = ctx["schema"] if ctx else app.schema
    order = str(req.get("order") or "").strip().lower()
    if order and order not in ("nsight", "be", "le"):
        return {"ok": False,
                "error": f"unknown order {order!r} (want nsight|be|le)"}
    if req.get("auto_order") or order:
        return _api_decode_auto_order(hex_str, schema,
                                      bool(req.get("lossless")),
                                      only_order=order or None)
    try:
        vk = SD.find_variant_key(schema, ic)
        v = None if vk is None else schema["variants"][vk]
    except Exception as e:
        return {"ok": False, "error": f"routing fail: {type(e).__name__}: {e}"}
    if v is None:
        resp = {"ok": True, "matched": False, "sass": None,
                "vk": None, "ins_key": None, "base_name": None}
        if detailed:
            deferred = _deferred_refusal(app, req.get("arch"), ic)
            if deferred:
                resp["deferred"] = deferred
        return resp
    out = _decoded_variant(v, ic, vk, bool(req.get("lossless")))
    if out["ok"] and detailed:
        out["fields"] = _field_breakdown(v, ic)
    return out


def api_decode_batch(app, body: bytes) -> dict:
    """Bounded exact-word inspection, one verdict per row; byte order never guessed."""
    req, error = _json_object(body)
    if error:
        return error
    words = req.get("hex")
    if not isinstance(words, list) or not 1 <= len(words) <= 64:
        return {"ok": False, "error": "expected 1–64 hex words"}
    if not all(isinstance(word, str) for word in words):
        return {"ok": False, "error": "hex words must be strings"}
    rows = [_decode_request(app, {"arch": req.get("arch"), "hex": word}, detailed=False)
            for word in words]
    return {"ok": True, "results": [
        {k: v for k, v in row.items() if k in ("ok", "matched", "vk", "sass", "error")}
        for row in rows]}


def api_cross_decode(app, body: bytes) -> dict:
    """One word on every known arch: ours for schema arches (data-only), nvdisasm for all. Memoized
    per (hex, arch set + schema identities); operational errors never."""
    req, error = _json_object(body)
    if error:
        return error
    hex_str, error = _str_field(req, "hex")
    if error:
        return error
    hex_str, error = _instruction_hex(hex_str)
    if error:
        return error
    ic = int(hex_str, 16)
    exclude = str(req.get("exclude") or "").strip().lower()
    archs = C._known_archs(app)
    idents = tuple((a, file_identity(app.arch_paths.get(a))) for a in archs)
    key = (hex_str, idents)
    rows = app.decode.cross_decode.lookup(key)
    if rows is None:
        rows = []
        for a in archs:
            row: dict = {"arch": a,
                         "capable_decode": a == app.arch or a in app.arch_paths}
            if row["capable_decode"]:
                # each arch is held for its own step only, so the sibling bounds hold across the walk
                try:
                    with MEM.request(app):
                        ctx = app.arch_ctx(a)
                        schema = ctx["schema"] if ctx else app.schema
                        vk = SD.find_variant_key(schema, ic)
                        v = None if vk is None else schema["variants"][vk]
                        if v is None:
                            row["decode"] = {"matched": False, "sass": None,
                                             "vk": None}
                        else:
                            sass = SD.decode_ic(v, ic)
                            row["decode"] = {"matched": True, "sass": sass,
                                             "vk": vk}
                except Exception as e:
                    row["decode"] = {"error": f"{type(e).__name__}: {e}"}
            else:
                row["decode"] = None
            # A shared studio keeps nvdisasm off: our own rows stay, and its column says why it is empty.
            row["nvdisasm"] = (D.off(D.NVDISASM_OFF) if app.cfg.shared
                               else D._cross_disasm_one(app, ic, VC.nvdisasm_arch(a)))
            rows.append(row)
        # Operational errors remain retryable; semantic refusals and nvdisasm kept off may be cached.
        failed = any(
            (isinstance(r.get("decode"), dict) and "error" in r["decode"])
            or ("error" in (r.get("nvdisasm") or {}) and not r["nvdisasm"].get("off"))
            for r in rows)
        if not failed:
            app.decode.cross_decode.put(key, rows)
    return {"ok": True, "rows": [r for r in rows if r["arch"] != exclude]}


def _factored_groups_meta(app, arch: str) -> "dict | None":
    """`_meta` of factored_groups.json[.gz], cached by file identity; None when absent."""
    path = AS._arch_asset_path(app, arch, "factored_groups.json")
    if path is None:
        return None
    concrete = AS._concrete_asset(path)
    if concrete is None:
        return None

    def load(concrete):
        try:
            opener = gzip.open if concrete.endswith(".gz") else open
            with opener(concrete, "rt", encoding="utf-8") as fh:
                return (json.load(fh) or {}).get("_meta") or None
        except (OSError, ValueError, UnicodeError):
            return None
    return app.decode.factored_meta.get(concrete, load)


def _factored_groups_fresh(app, arch: str) -> bool:
    """A factored sidecar counts only for this arch and the exact schema served."""
    meta = _factored_groups_meta(app, arch)
    if not meta or meta.get("arch") != arch:
        return False
    want = meta.get("schema_sha256")
    return bool(want) and EV._schema_file_sha(app, arch) == want


def _modcombo_ctx(app, raw_arch):
    """(schema, arch, attest, error) for a request's arch; an arch with no schema is refused first.
    (schema, arch, attest, error) for a request's arch; an arch with no schema is refused first."""
    try:
        ctx = app.ctx(raw_arch)
    except KeyError:
        return None, None, None, {"ok": False,
                                  "error": app.schema_request_error(raw_arch)}
    except (OSError, RuntimeError, ValueError) as exc:
        return None, None, None, {
            "ok": False, "error": f"arch context unavailable: {exc}"}
    return ctx["schema"], ctx["arch"], EV._attest(app, ctx["arch"]), None


def api_modcombo(app, query_string: str = "") -> dict:
    """GET /api/modcombo: which variants can emit this modifier set? Params mods (split on ',' '.'),
    arch, mnemonic, vk, limit/offset, confirm=0. Zero rows carries `unsatisfiable`."""
    qs = _qs(query_string)
    raw_arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    schema, arch, attest, err = _modcombo_ctx(app, raw_arch)
    if err:
        return err
    import modcombo as MC
    raw_mods = qs.get("mods", [""])[0] or ""
    if len(raw_mods) > 4096:
        return {"ok": False, "error": "mods query is too long"}
    mods = MC.normalize(raw_mods)
    bad = MC.check_tokens(mods)
    if bad:
        return {"ok": False, "error": bad}
    mnemonic = (qs.get("mnemonic", [""])[0] or "").strip() or None
    vk = (qs.get("vk", [""])[0] or "").strip() or None
    if vk and vk not in (schema.get("variants") or {}):
        return {"ok": False, "error": f"unknown variant {vk!r}"}
    if mnemonic and len(mnemonic) > 64:
        return {"ok": False, "error": "mnemonic too long"}
    try:
        limit, offset = _limit_offset(qs, 50, 200)
    except ValueError:
        return {"ok": False, "error": "bad limit/offset"}
    confirm = (qs.get("confirm", ["1"])[0] or "1") not in ("0", "", "false")
    try:
        # its index is admitted under the ceiling first (memory.py)
        MEM.lab_index(app, arch, schema)
        res = MC.search(schema, mods, arch=arch, mnemonic=mnemonic, vk=vk,
                        limit=limit, offset=offset, confirm_page=confirm,
                        oracle=False, attest=attest)
    except Exception as exc:
        return {"ok": False,
                "error": f"modcombo fail: {type(exc).__name__}: {exc}"}
    res["schema_sha256"] = EV._schema_file_sha(app, arch)
    res["oracle_note"] = ("list queries never shell nvdisasm; POST "
                          "/api/modcombo_synth for an oracle-verified example")
    return res


def _certified_seed(app, arch: str, vk: str) -> tuple:
    """(ic,) of the served tree's certified default witness of `vk`, or ()."""
    ent = W._witnesses(app, arch).get(vk)
    dflt = ent.get("default") if isinstance(ent, dict) else None
    if not isinstance(dflt, dict) or dflt.get("certified") is not True:
        return ()
    try:
        return (int(str(dflt["ic_hex"]), 16),)
    except (KeyError, TypeError, ValueError):
        return ()


def api_modcombo_synth(app, body: bytes) -> dict:
    """POST /api/modcombo_synth {arch?, vk, mods, oracle?, clean_only?}: an encoding of `vk`
    printing `mods`, routed back and rendered (oracle:true disassembles it); successes cached."""
    req, error = _json_object(body)
    if error:
        return error
    schema, arch, _att, err = _modcombo_ctx(app, req.get("arch"))
    if err:
        return err
    import modcombo as MC
    raw_mods = req.get("mods")
    if not isinstance(raw_mods, (str, list, tuple)):
        return {"ok": False,
                "error": "mods must be a string or a list of strings"}
    if isinstance(raw_mods, str) and len(raw_mods) > 4096:
        return {"ok": False, "error": "mods is too long"}
    vk = str(req.get("vk") or "")
    if vk not in (schema.get("variants") or {}):
        return {"ok": False, "error": f"unknown variant {vk!r}"}
    mods = MC.normalize(raw_mods)
    bad = MC.check_tokens(mods) if mods else None  # None: the bare head.
    if bad:
        return {"ok": False, "error": bad}
    # "false" and "0" are truthy strings: parse before spawning an oracle.
    raw_oracle = req.get("oracle")
    if isinstance(raw_oracle, str):
        oracle = raw_oracle.strip().lower() not in ("", "0", "false", "no",
                                                    "off")
    else:
        oracle = bool(raw_oracle)
    # A shared studio keeps nvdisasm off: an oracle request is answered as oracle:false would be, with the
    # sentence that says why.
    off_note = D.NVDISASM_OFF if oracle and app.cfg.shared else None
    if off_note:
        oracle = False
    # Key on schema identity, engine semantics and clean_only; a dict id can be reused.
    raw_clean = req.get("clean_only")
    if isinstance(raw_clean, str):
        clean_only = raw_clean.strip().lower() not in ("", "0", "false", "no")
    else:
        clean_only = bool(raw_clean)
    # Certified seeds keep routing fields no carrier writes.
    seeds = _certified_seed(app, arch, vk)
    key = (arch, EV._schema_file_sha(app, arch), MC.SEMANTICS_VERSION,
           id(schema), vk, mods, oracle, clean_only, seeds)
    if len(vk) > 256:
        return {"ok": False, "error": "variant key too long"}
    hit = app.decode.modcombo_synth.lookup(key)
    if hit is not None:
        return dict(hit, cached=True, **({"off_note": off_note} if off_note else {}))
    try:
        MEM.lab_index(app, arch, schema)
        res = MC.synthesize(schema, vk, mods, arch=arch, oracle=oracle,
                            clean_only=clean_only, seeds=seeds, plain_ok=True)
    except Exception as exc:
        return {"ok": False,
                "error": f"modcombo synth fail: {type(exc).__name__}: {exc}"}
    res["arch"] = arch
    res["schema_sha256"] = EV._schema_file_sha(app, arch)
    res["cached"] = False
    if res.get("ok") and res.get("oracle") != "unavailable":
        app.decode.modcombo_synth.put(key, dict(res))
    if off_note:
        res["off_note"] = off_note
    return res


def api_complete(app, query_string: str = "") -> dict:
    """GET /api/complete: what can this instruction still say? mnemonic, mods, arch, limit."""
    qs = _qs(query_string)
    raw_arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    schema, arch, attest, err = _modcombo_ctx(app, raw_arch)
    if err:
        return err
    mnemonic = (qs.get("mnemonic", [""])[0] or "").strip()
    if not mnemonic or len(mnemonic) > 64:
        return {"ok": False, "error": "mnemonic missing or too long"}
    mods = qs.get("mods", [""])[0] or ""
    if len(mods) > 4096:
        return {"ok": False, "error": "mods query is too long"}
    try:
        limit = max(1, min(50, int(qs.get("limit", ["10"])[0])))
    except ValueError:
        return {"ok": False, "error": "bad limit"}
    import suggest as SG
    try:
        MEM.lab_index(app, arch, schema)    # the completions read the lab's index
        res = SG.completions(schema, mnemonic, mods, limit=limit,
                             attest=attest)
    except Exception as exc:
        return {"ok": False,
                "error": f"complete fail: {type(exc).__name__}: {exc}"}
    res["arch"] = arch
    res["schema_sha256"] = EV._schema_file_sha(app, arch)
    return res


def api_suggest(app, body: bytes) -> dict:
    """POST /api/suggest {arch?, text, k?}: oracle-verified did-you-mean, heavy-slot bounded and
    cached; the LLM assist is gated by SASS_SUGGEST_LLM."""
    req, error = _json_object(body)
    if error:
        return error
    raw_text = req.get("text")
    if not isinstance(raw_text, str):
        return {"ok": False, "error": "text must be a string"}
    text = raw_text.strip()
    if not text:
        return {"ok": False, "error": "empty text"}
    if len(text) > 512:
        return {"ok": False, "error": "input too long"}
    raw_k = req.get("k", 3)
    if isinstance(raw_k, bool) or not isinstance(raw_k, (int, float)):
        return {"ok": False, "error": "bad k"}
    try:
        k = max(1, min(10, int(raw_k)))
    except (TypeError, ValueError, OverflowError):
        return {"ok": False, "error": "bad k"}
    raw_arch = req.get("arch")
    if raw_arch is not None and not isinstance(raw_arch, str):
        return {"ok": False, "error": "arch must be a string"}
    # Control bits are absent from instruction text.
    control, control_source = None, "assembler-defaults"
    raw_ctl = req.get("control")
    if raw_ctl is not None:
        if not isinstance(raw_ctl, dict):
            return {"ok": False, "error": "control must be an object"}
        try:
            control = {"stall": int(raw_ctl.get("stall", 1)) & 0xF,
                       "yield": int(raw_ctl.get("yield", 0)) & 0x1,
                       "wr_barrier": int(raw_ctl.get("wr_barrier", 7)) & 0x7,
                       "rd_barrier": int(raw_ctl.get("rd_barrier", 7)) & 0x7,
                       "wait_mask": int(raw_ctl.get("wait_mask", 0)) & 0x3F}
        except (TypeError, ValueError, OverflowError):
            return {"ok": False, "error": "bad control field"}
        control_source = "caller-supplied"
    ctx, error = app.req_ctx(raw_arch)
    if error:
        return error
    ctx = ctx or app.primary
    asm, schema, arch = ctx["asm"], ctx["schema"], ctx["arch"]
    import suggest as SG
    import modcombo as _MC
    # Bind the schema object: the primary snapshot survives a disk replacement.
    key = (arch, EV._schema_file_sha(app, arch), _MC.schema_key(schema),
           SG.SUGGEST_VERSION, text, k, control_source,
           tuple(sorted((control or {}).items())))
    hit = app.decode.suggest.lookup(key)
    if hit is not None:
        return dict(hit, cached=True)
    try:
        MEM.lab_index(app, arch, schema)    # the suggester reads the lab's index
        sg = SG.Suggester(assembler=asm, schema=schema, arch=arch)
        with app.asm_lock, contextlib.redirect_stdout(io.StringIO()):
            res = sg.suggest(text, k=k, control=control)
    except SA.OracleUnavailableError as exc:
        # Operational: never cached, never the escape hatch.
        return {"ok": False, "error": str(exc).replace(
            SA.ORACLE_ESCAPE_HINT, "").strip()}
    except Exception as exc:
        return {"ok": False,
                "error": f"suggest fail: {type(exc).__name__}: {exc}"}
    if res.get("strict_error"):
        res["strict_error"] = res["strict_error"].replace(
            SA.ORACLE_ESCAPE_HINT, "").strip()
    res["reasons"] = [r.replace(SA.ORACLE_ESCAPE_HINT, "").strip()
                      for r in res.get("reasons") or []]
    res["arch"] = arch
    res["schema_sha256"] = EV._schema_file_sha(app, arch)
    res["control_source"] = control_source
    if control_source == "assembler-defaults":
        res["control_note"] = (
            "bits 105-121 (stall/yield/barriers) are not encoded in SASS text "
            "and were NOT supplied: every ic_hex here carries assembler "
            "defaults for them. Pass `control` to preserve an existing "
            "instruction's control word.")
    res["cached"] = False
    if res.get("ok"):
        app.decode.suggest.put(key, dict(res))
    return res



def own_modifier_order(schema: dict) -> dict:
    """The order this schema renders with: its embedded `_modifier_order` (even empty), else
    tools/modifier_order.json, as `sass decode` and the Rust loader do.
    """
    if "_modifier_order" in schema:
        table = schema.get("_modifier_order") or {}
        return table if isinstance(table, dict) else {}
    try:
        with open(SD.ORDER_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def pin_modifier_order(schema: dict) -> frozenset:
    """Give every variant the order `sass decode` uses for it, so the process-wide (primary) table
    never applies. A per-variant list wins (empty seals), else the table entry by base_name, else
    none. Before VIEWER P6 a missing entry fell through to the global table and F2FP rendered out
    of nvdisasm's order."""
    table = own_modifier_order(schema)
    variants = schema.get("variants") or {}
    orders = {}
    for (vk, own), (_vk, base) in zip(VS.field_items(variants, "modifier_order"),
                                      VS.field_items(variants, "base_name")):
        # An explicitly empty per-variant order seals the gathered order.
        if not isinstance(own, list):
            order = table.get(base or "")
            orders[vk] = order if isinstance(order, list) else []
    VS.set_modifier_orders(variants, orders)
    return frozenset(orders)


def _build_modifier_order(schema: dict, schema_path: str, arch: str,
                          pinned: "frozenset | set" = frozenset()) -> dict:
    """Render order from the live schema: `global` per opcode root, `per_variant` overrides;
    variants pin_modifier_order filled in are not overrides and stay out."""
    glob = schema.get("_modifier_order") or {}
    if not isinstance(glob, dict):
        glob = {}
    variants = schema.get("variants") or {}

    def own_orders() -> dict:
        return {vk: list(mo) for vk, mo in VS.field_items(variants, "modifier_order")
                if isinstance(mo, list) and vk not in pinned}
    # a native schema's, once per pinned set: a sibling's answer is built per request
    per_variant = VS.memo(variants, ("own_modifier_orders", frozenset(pinned)), own_orders)
    return {
        "source": "schema",
        "arch": arch,
        "schema_path": schema_path,
        "global": {k: list(vv) for k, vv in glob.items()
                   if isinstance(vv, (list, tuple))},
        "per_variant": per_variant,
    }


def _build_sample_lines(schema: dict, schema_path: str, arch: str) -> dict:
    """Per-variant sample lines from `sample_disasm`, by variant key."""
    variants = schema.get("variants") or {}

    def lines() -> dict:
        return {vk: sd.strip() for vk, sd in VS.field_items(variants, "sample_disasm")
                if isinstance(sd, str) and sd.strip()}
    out = VS.memo(variants, "sample_lines", lines)   # a native schema's, once (as above)
    return {"source": "schema", "arch": arch,
            "schema_path": schema_path, "by_variant": out}


def _schema_aux(app, query_string: str, kind: str) -> dict:
    qs = _qs(query_string)
    arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    ctx, error = app.req_ctx(arch)
    if error:
        return error
    if ctx is None:
        return app.decode.modifier_order if kind == "modifier_order" else app.decode.sample_lines
    schema = ctx["schema"]
    path = app.arch_paths[arch]
    return (_build_modifier_order(schema, path, arch, ctx.get("modorder_pinned", frozenset()))
            if kind == "modifier_order"
            else _build_sample_lines(schema, path, arch))


def api_modifier_order(app, query_string: str = "") -> dict:
    return _schema_aux(app, query_string, "modifier_order")


def api_sample_lines(app, query_string: str = "") -> dict:
    return _schema_aux(app, query_string, "sample_lines")


# F2FP taxonomy belongs to tools/f2fp/layers.py; missing indexes are unavailable.
def _f2fp_mod():
    """tools/f2fp/layers.py, or None; bound at import (tools/f2fp may not be on sys.path later)."""
    return F2L


def _f2fp_index(arch: str):
    """The arch's layer index, or None. Identity-cached inside layers.py."""
    mod = _f2fp_mod()
    if mod is None:
        return None
    try:
        return mod.load_index(arch)
    except Exception as exc:                      # pragma: no cover - defensive
        print(f"f2fp: cannot load index for {arch}: {exc}", file=sys.stderr)
        return None


def _f2fp_opinfo(app, arch: str, vk: str):
    """(opcode_int, mnemonic) of a vk, or (None, None): keys are schema-local, so the opcode joins
    the layer artifacts. Never builds a sibling context."""
    if not vk:
        return (None, None)
    path = app.arch_paths.get(arch)
    identity = path_identity(path) if path else None
    with app.decode.f2fp_opmap_lock:
        hit = app.decode.f2fp_opmap.get(arch)
        if hit is not None and hit[0] == identity:
            return tuple(hit[1].get(vk, (None, None)))
    try:
        if not arch or arch == app.arch:
            schema = app.schema
        else:
            with app.siblings_lock:
                ctx = app.siblings.get(arch)
                schema = ctx.get("schema") if isinstance(ctx, dict) else None
            if schema is None:
                if not path:
                    return (None, None)
                schema = VS.open_schema(path)
        variants = schema.get("variants") or {}
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"f2fp: cannot read {arch} schema: {exc}", file=sys.stderr)
        return (None, None)
    table = {}
    for (key, op), (_key, base) in zip(VS.field_items(variants, "opcode"),
                                       VS.field_items(variants, "base_name")):
        val = op.get("value") if isinstance(op, dict) else (
            op if isinstance(op, int) else None)
        table[key] = (val, base)
    with app.decode.f2fp_opmap_lock:
        app.decode.f2fp_opmap[arch] = (identity, table)
    return tuple(table.get(vk, (None, None)))


def _f2fp_status(app) -> dict:
    """Index resolution status for every known arch, or None."""
    mod = _f2fp_mod()
    if mod is None:
        return {"index_dir": None, "resolved": [], "dark": True,
                "reason": "tools/f2fp/layers.py not shipped"}
    return mod.index_status(sorted(app.arch_paths))


def _f2fp_arch(app, q) -> str:
    a = (q.get("arch", [""])[0]).strip().lower()
    return a or app.arch


def api_f2fp(app, query_string: str) -> dict:
    """Layer-model explanation for a variant (arch, vk, opcode/mnemonic, optional hex in /api/decode
    order and text). No index: `available: false`."""
    q = _qs(query_string)
    arch = _f2fp_arch(app, q)
    if arch not in app.arch_paths:
        return {"ok": False, "error": app.schema_request_error(arch)}
    # Validate typos before reporting unavailable data.
    vk = (q.get("vk", [""])[0]).strip()
    text = (q.get("text", [""])[0]).strip()
    hexs = (q.get("hex", [""])[0]).strip().lower().removeprefix("0x")
    mnemonic = (q.get("mnemonic", [""])[0]).strip() or None
    opcode_int = None
    raw_op = (q.get("opcode", [""])[0]).strip()
    if raw_op:
        try:
            opcode_int = int(raw_op, 0)
        except ValueError:
            return {"ok": False, "error": f"opcode= must be an integer: {raw_op!r}"}
    ic = None
    if hexs:
        if len(hexs) != 32 or set(hexs) - set("0123456789abcdef"):
            return {"ok": False, "error": "hex= must be exactly 32 hex chars"}
        ic = int(hexs, 16)
    mod = _f2fp_mod()
    idx = _f2fp_index(arch)
    if mod is None or idx is None:
        return {"ok": True, "available": False,
                "arch": arch,
                "reason": f"no F2FP layer index for {arch}"}
    if opcode_int is None and vk:
        opcode_int, schema_mnem = _f2fp_opinfo(app, arch, vk)
        mnemonic = mnemonic or schema_mnem
    try:
        ex = mod.explain_instruction(arch, ic=ic, vk=vk, opcode_int=opcode_int,
                                     mnemonic=mnemonic, rendered_text=text or None,
                                     index=idx)
    except Exception as exc:                      # pragma: no cover - defensive
        return {"ok": False, "error": f"f2fp explain failed: {exc}"}
    ex["ok"] = True
    ex.setdefault("arch", arch)
    if ex.get("available"):
        ex["taxonomy"] = mod.TAXONOMY
    return ex


def api_f2fp_combo(app, query_string: str) -> dict:
    """Live legality for every one-token change from a combination (tokens joined by '.'); a lookup
    against the exhaustive Layer 0 map."""
    q = _qs(query_string)
    arch = _f2fp_arch(app, q)
    if arch not in app.arch_paths:
        return {"ok": False, "error": app.schema_request_error(arch)}
    vk = (q.get("vk", [""])[0]).strip()
    mnemonic = (q.get("mnemonic", [""])[0]).strip() or None
    opcode_int = None
    raw_op = (q.get("opcode", [""])[0]).strip()
    if raw_op:
        try:
            opcode_int = int(raw_op, 0)
        except ValueError:
            return {"ok": False, "error": f"opcode= must be an integer: {raw_op!r}"}
    mod = _f2fp_mod()
    idx = _f2fp_index(arch)
    if mod is None or idx is None:
        return {"ok": True, "available": False, "arch": arch,
                "reason": f"no F2FP layer index for {arch}"}
    if opcode_int is None and vk:
        opcode_int, schema_mnem = _f2fp_opinfo(app, arch, vk)
        mnemonic = mnemonic or schema_mnem
    rec = None
    also: list = []
    if vk and vk in idx.variants:
        rec, how = idx.variants[vk], "variant_key"
    elif opcode_int is not None:
        rec, how, also = mod.disambiguate(idx.candidates(opcode_int, mnemonic))
    if rec is None:
        return {"ok": True, "available": False, "arch": arch,
                "reason": f"no layer artifact for this opcode on {arch}"}
    raw = (q.get("tokens", [""])[0]).strip()
    tokens = [t for t in raw.split(".") if t] if raw else []
    if tokens and tokens[0] == rec["mnemonic"]:
        tokens = tokens[1:]
    try:
        status = mod.combination_status(rec, tokens)
        axes = mod.axis_options(rec, tokens)
    except Exception as exc:                      # pragma: no cover - defensive
        return {"ok": False, "error": f"f2fp combo failed: {exc}"}
    return {
        "ok": True, "available": True, "arch": arch,
        "variant": rec["variant"], "matched_by": how, "mnemonic": rec["mnemonic"],
        "opcode": rec["opcode"], "current": status, "axes": axes,
        "taxonomy": mod.TAXONOMY,
        **({"also_measured": also} if also else {}),
    }


# the longest search text a public viewer takes from a visitor, matched literally (api_f2fp_search)
PUBLIC_PATTERN_MAX = 128


def api_f2fp_search(app, query_string: str) -> dict:
    """Search Layer 2 aliases by plain text on public viewers and regex on private viewers."""
    q = _qs(query_string)
    arch = _f2fp_arch(app, q)
    if arch not in app.arch_paths:
        return {"ok": False, "error": app.schema_request_error(arch)}
    text = q.get("q", [""])[0]
    pattern = text
    if app.cfg.public and pattern:
        # A public viewer's visitors are anyone: their text is matched literally, because a pattern in Python's
        # backtracking re could hold the viewer for minutes
        if len(pattern) > PUBLIC_PATTERN_MAX:
            return {"ok": False, "error": f"q= is longer than {PUBLIC_PATTERN_MAX} characters"}
        pattern = re.escape(pattern)
    try:
        limit_v = max(1, min(500, int(q.get("limit", ["200"])[0])))
        offset_v = max(0, int(q.get("offset", ["0"])[0]))
    except ValueError:
        return {"ok": False, "error": "limit=/offset= must be integers"}
    mod = _f2fp_mod()
    idx = _f2fp_index(arch)
    if mod is None or idx is None:
        return {"ok": True, "available": False, "arch": arch,
                "reason": f"no F2FP layer index for {arch}"}
    if not pattern:
        kind = "text" if app.cfg.public else "regex"
        return {"ok": True, "available": True, "arch": arch, "pattern": "",
                "matched": 0, "returned": 0, "results": [],
                "family": mod.family_summary(idx),
                "reason": f"pass q=<{kind}> to search the Layer 2 alias field"}
    try:
        res = mod.search_aliases(
            idx, pattern,
            mnemonic=(q.get("mnemonic", [""])[0]).strip() or None,
            vk=(q.get("vk", [""])[0]).strip() or None,
            limit=limit_v, offset=offset_v,
            ignore_case=(q.get("nocase", ["1"])[0] != "0"))
    except mod.BadPattern as exc:
        return {"ok": True, "available": True, "arch": arch, "pattern": text,
                "error": f"bad regex: {exc}", "matched": 0, "returned": 0,
                "results": []}
    res["pattern"] = text
    res["ok"] = True
    res["family"] = mod.family_summary(idx)
    return res


class State:
    def __init__(self, app):
        schema, schema_path, arch = app.schema, app.schema_path, app.arch
        self.flag_compat = LRU(8192)  # Immutable per loaded schema.
        self.flag_compat_lock = threading.Lock()
        self.flag_samples: "dict | None" = None
        self.cross_decode = LRU(256)
        self.modcombo_synth = LRU(512)
        self.factored_meta = FileMemo(PER_ARCH)
        self.suggest = LRU(256)
        self.f2fp_opmap = LRU(PER_ARCH)
        self.f2fp_opmap_lock = threading.Lock()
        self.deferred_districts = LRU(PER_ARCH)
        self.lines_slot = threading.BoundedSemaphore(1)   # one /api/assemble_lines at a time
        self.modifier_order = _build_modifier_order(schema, schema_path, arch)
        self.sample_lines = _build_sample_lines(schema, schema_path, arch)
