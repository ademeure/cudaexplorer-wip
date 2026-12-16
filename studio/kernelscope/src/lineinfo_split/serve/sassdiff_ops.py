"""/api/sass_diff: register-normalized structural diff of two persisted cubins
(hermetic). Registers and branch labels are renumbered per function by first
appearance and addresses stripped, so re-allocation and code motion do not drown
real changes; opcodes, modifiers, immediates, constant banks and RZ/PT stay.
Each row's 128-bit instruction word is compared too, because nvdisasm prints a
control-word-only change (stall, yield, scoreboards, waits) as the same text: a
row whose text matches, ``.reuse`` aside, but whose word differs is
``encoding_only``, the SASS pane's ctrl level (webui/sassdiff.js).
"""
from __future__ import annotations

import array
import ctypes
import difflib
import os
import re
import struct
import time
from typing import Dict, List, Optional, Tuple

from .. import _kscope_native, nvtools
from .compare_ops import _resolve_artifact
from .math_ab import lead_with_math_warning
from .validate import _OpConfig, _ms

# a UI payload, not an archive
_MAX_FUNC_INSNS = 20000
_MAX_FUNC_INSNS_NATIVE = 200000
_EQUAL_CONTEXT = 2          # context lines kept at each edge of an equal run
_MAX_HUNK_LINES = 400       # per changed hunk, per side

_FUNC_HDR_RE = re.compile(r"^\s*\.(?:text|section\s+\.text)\.([\w$]+)")
_INSN_RE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s*(.*?);")
_LABEL_LINE_RE = re.compile(r"^\s*([.$\w]+):\s*$")
# -hex prints each instruction word as two 64-bit halves: the low one after the
# instruction, the high one (with the control word) alone on the next line
_HEX_TAIL_RE = re.compile(r"/\*\s*0x([0-9a-fA-F]{1,16})\s*\*/\s*$")
_HEX_ONLY_RE = re.compile(r"^\s*/\*\s*0x([0-9a-fA-F]{1,16})\s*\*/\s*$")
_REUSE_RE = re.compile(r"\.reuse\b")
# UR/UP before R/P, so "UR12" is not eaten as "R12"
_CANON_RE = re.compile(
    r"\b(URZ|UPT|RZ|PT)\b"            # architectural constants: KEEP
    r"|\b(UR)(\d+)\b|\b(UP)(\d+)\b|\b(R)(\d+)\b|\b(P)(\d+)\b"
    r"|(`?\.L_[\w$]+`?)")             # branch-target labels


_DIFF_CACHE = nvtools.ListingCache(max_rows=200_000)


def _disasm_functions_uncached(cubin_path: str) -> Tuple[Optional[Dict[str, list]],
                                                         Optional[Dict[str, list]], Optional[str]]:
    """({function: [raw_insn_text, ...]}, {function: [32-hex instruction word or None, ...]},
    None) from nvdisasm, or (None, None, why). A label's word, or one the listing does not
    print, is None. The labels are the ones a build's rows have (nvtools.note_labels)."""
    try:
        text = nvtools.nvdisasm_raw(cubin_path, ("-g", "-hex"))
    except nvtools.DisasmError as e:
        return None, None, f"nvdisasm failed: {e.stderr.strip()[:300] or 'no output'}"
    funcs: Dict[str, list] = {}
    words: Dict[str, list] = {}
    cur: Optional[str] = None
    unparsed: List[str] = []
    low: Optional[str] = None            # the last instruction's low half, until its high half
    notes = nvtools.note_labels(text)
    for line in text.splitlines():
        if low is not None:
            hm = _HEX_ONLY_RE.match(line)
            if hm:
                words[cur][-1] = "%016x%016x" % (int(hm.group(1), 16), int(low, 16))
                low = None
                continue
            low = None
        m = _FUNC_HDR_RE.match(line)
        if m:
            cur = m.group(1)
            funcs.setdefault(cur, [])
            words.setdefault(cur, [])
            continue
        if line.lstrip().startswith(".section"):
            cur = None                   # a section after the code: its rows are no function's
            continue
        if cur is None:
            continue
        lm = _LABEL_LINE_RE.match(line)
        if lm:
            name = lm.group(1)
            if name.startswith(".L_") and name not in notes:
                # labels stay in-stream so block boundaries join the diff
                funcs[cur].append(name + ":")
                words[cur].append(None)
            continue
        im = _INSN_RE.match(line)
        if im:
            insn = " ".join(im.group(1).split())
            if insn:
                funcs[cur].append(insn)
                words[cur].append(None)
                tm = _HEX_TAIL_RE.search(line)
                low = tm.group(1) if tm else None
            continue
        # an unrecognized .text row could be a real instruction after a format change: refuse
        s = line.strip()
        if s and not s.startswith(("//", "/*", ".")):
            unparsed.append(s)
    if unparsed:
        return None, None, (f"{len(unparsed)} unrecognized nvdisasm row(s) — "
                            "refusing a diff that would silently drop them "
                            f"(first: {unparsed[0][:120]!r})")
    return funcs, words, None


def _disasm_functions(cubin_path: str) -> Tuple[Optional[Dict[str, list]],
                                                Optional[Dict[str, list]], Optional[str]]:
    """Content-keyed single-flight cached wrapper around ``_disasm_functions_uncached``."""
    from rsi_core import serve_mode
    if not serve_mode.process_memos():
        # a listing is a kernel's data, so it is kept process-wide only in that kernel's own worker
        return _disasm_functions_uncached(cubin_path)
    try:
        return _DIFF_CACHE.get(
            cubin_path,
            lambda sha: (sha, id(nvtools.nvdisasm_raw), id(nvtools.note_labels)),
            _disasm_functions_uncached,
            count_fn=lambda res: sum(len(v) for v in (res[0] or {}).values()),
            should_cache=lambda res: res[0] is not None,
        )
    except OSError:
        return _disasm_functions_uncached(cubin_path)


def _canonicalize(lines: List[str]) -> List[str]:
    """Register numbers and labels as first-appearance ordinals."""
    maps: Dict[str, Dict[str, str]] = {
        "UR": {}, "UP": {}, "R": {}, "P": {}, "L": {}}

    def sub(m: re.Match) -> str:
        if m.group(1):                       # RZ/PT/URZ/UPT: architectural
            return m.group(1)
        for gi, cls in ((2, "UR"), (4, "UP"), (6, "R"), (8, "P")):
            if m.group(gi):
                tab = maps[cls]
                key = m.group(gi + 1)
                if key not in tab:
                    tab[key] = f"{cls.lower()}{len(tab)}"
                return tab[key]
        lab = m.group(10).strip("`")
        tab = maps["L"]
        if lab not in tab:
            tab[lab] = f"L{len(tab)}"
        return tab[lab]

    return [_CANON_RE.sub(sub, _REUSE_RE.sub("", ln)) for ln in lines]


def _kind(x: str, y: str, wx, wy) -> str:
    """One equal-canon pair: ``same``; ``enc`` when the text matches, ``.reuse`` aside, but the
    instruction word differs (a word either side lacks compares by text alone); else ``renamed``."""
    if x == y:
        return "enc" if wx and wy and wx != wy else "same"
    return "enc" if _REUSE_RE.sub("", x) == _REUSE_RE.sub("", y) else "renamed"


def _pack_equal(raw_a: List[str], raw_b: List[str], wa: list, wb: list) -> dict:
    """An equal-canon run: identical lines collapse, renamed ones carry both raw texts, and a
    line whose instruction word alone differs is marked ``enc``."""
    n = len(raw_a)
    kinds = [_kind(x, y, p, q) for x, y, p, q in zip(raw_a, raw_b, wa, wb)]

    def line(k: int) -> dict:
        x, y = raw_a[k], raw_b[k]
        out = {"t": x} if x == y else {"a": x, "b": y}
        return {**out, "enc": True} if kinds[k] == "enc" else out

    run = {"op": "equal", "n": n, "renamed": kinds.count("renamed"),
           "encoding_only": kinds.count("enc")}
    if n <= 2 * _EQUAL_CONTEXT + 1:
        return {**run, "lines": [line(k) for k in range(n)]}
    return {**run, "head": [line(k) for k in range(_EQUAL_CONTEXT)],
            "tail": [line(k) for k in range(n - _EQUAL_CONTEXT, n)]}


def _diff_function_py(raw_a: List[str], raw_b: List[str], words_a: Optional[list] = None,
                       words_b: Optional[list] = None) -> dict:
    """``words_*``: each row's instruction word (None: unknown, so that row compares by text)."""
    wa = list(words_a) if words_a is not None else [None] * len(raw_a)
    wb = list(words_b) if words_b is not None else [None] * len(raw_b)
    canon_a, canon_b = _canonicalize(raw_a), _canonicalize(raw_b)
    sm = difflib.SequenceMatcher(None, canon_a, canon_b, autojunk=False)
    hunks = []
    stats = {"same": 0, "renamed_only": 0, "encoding_only": 0, "changed": 0,
             "added": 0, "removed": 0}
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            pk = _pack_equal(raw_a[a0:a1], raw_b[b0:b1], wa[a0:a1], wb[b0:b1])
            stats["renamed_only"] += pk["renamed"]
            stats["encoding_only"] += pk["encoding_only"]
            stats["same"] += pk["n"] - pk["renamed"] - pk["encoding_only"]
            hunks.append(pk)
            continue
        h = {"op": op,
             "a": raw_a[a0:a1][:_MAX_HUNK_LINES],
             "b": raw_b[b0:b1][:_MAX_HUNK_LINES]}
        if (a1 - a0) > _MAX_HUNK_LINES or (b1 - b0) > _MAX_HUNK_LINES:
            h["truncated"] = True
        hunks.append(h)
        if op == "replace":
            stats["changed"] += max(a1 - a0, b1 - b0)
        elif op == "delete":
            stats["removed"] += a1 - a0
        elif op == "insert":
            stats["added"] += b1 - b0
    equal_all = all(h["op"] == "equal" for h in hunks)
    return {"stats": stats, "hunks": hunks,
            # identical: every text and every known instruction word equal; modulo_regs also
            # forgives re-allocation and encoding-only rows
            "identical": equal_all and stats["renamed_only"] == 0 and stats["encoding_only"] == 0,
            "identical_modulo_regs": equal_all}


def _pack_diff_side(lines: List[str], words: Optional[list]):
    offs = array.array("I", [0])
    chunks: List[bytes] = []
    cur = 0
    for s in lines:
        b = s.encode("utf-8")
        chunks.append(b)
        cur += len(b)
        offs.append(cur)
    n = len(lines)
    wlo = array.array("Q", [0] * n)
    whi = array.array("Q", [0] * n)
    has_w = bytearray(n)
    if words is not None:
        for i, w in enumerate(words):
            if not w:
                continue
            if not isinstance(w, str) or len(w) > 32:
                return None
            try:
                val = int(w, 16)
            except ValueError:
                return None
            has_w[i] = 1
            wlo[i] = val & 0xFFFFFFFFFFFFFFFF
            whi[i] = val >> 64
    return b"".join(chunks), offs, wlo, whi, bytes(has_w)


_DIFF_OP_NAMES = ("equal", "replace", "delete", "insert")


def _diff_function_native(raw_a: List[str], raw_b: List[str], words_a: Optional[list] = None,
                          words_b: Optional[list] = None) -> dict:
    pa = _pack_diff_side(raw_a, words_a)
    pb = _pack_diff_side(raw_b, words_b)
    if pa is None or pb is None:
        return _diff_function_py(raw_a, raw_b, words_a, words_b)
    lib = _kscope_native.library()
    ab, a_offs, a_wlo, a_whi, a_hw = pa
    bb, b_offs, b_wlo, b_whi, b_hw = pb

    u32p = lambda a: (ctypes.c_uint32 * len(a)).from_buffer(a)
    u64p = lambda a: (ctypes.c_uint64 * len(a)).from_buffer(a) if a else ctypes.POINTER(ctypes.c_uint64)()
    u8p = lambda b: (ctypes.c_uint8 * len(b)).from_buffer_copy(b) if b else ctypes.POINTER(ctypes.c_uint8)()

    h = _kscope_native.Handle(lib.ks_sass_diff_free)
    try:
        lib.ks_sass_diff(
            ab, len(ab), u32p(a_offs), u64p(a_wlo), u64p(a_whi), u8p(a_hw), len(raw_a),
            bb, len(bb), u32p(b_offs), u64p(b_wlo), u64p(b_whi), u8p(b_hw), len(raw_b),
            _EQUAL_CONTEXT, _MAX_HUNK_LINES,
            h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_sass_diff returned no handle")
        s = lib.ks_sass_diff_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_sass_diff failed (status {s.status})")

        eq_lines = list(struct.iter_unpack(
            "<IIB3x", ctypes.string_at(s.eq_lines_ptr, s.eq_lines_len * 12)
        )) if s.eq_lines_len else []

        def mk_line(ai: int, bi: int, kind: int) -> dict:
            x, y = raw_a[ai], raw_b[bi]
            out = {"t": x} if x == y else {"a": x, "b": y}
            if kind == 2:
                out["enc"] = True
            return out

        hunks = []
        if s.hunks_len:
            for op, trunc, is_ht, a0, a1, b0, b1, ren, enc, eq_off, eq_len, t_off, t_len in struct.iter_unpack(
                "<BBB1xIIIIIIIIII", ctypes.string_at(s.hunks_ptr, s.hunks_len * 44)
            ):
                if op == 0:
                    run = {
                        "op": "equal",
                        "n": a1 - a0,
                        "renamed": ren,
                        "encoding_only": enc,
                    }
                    if is_ht:
                        run["head"] = [mk_line(ai, bi, k) for ai, bi, k in eq_lines[eq_off:eq_off + eq_len]]
                        run["tail"] = [mk_line(ai, bi, k) for ai, bi, k in eq_lines[t_off:t_off + t_len]]
                    else:
                        run["lines"] = [mk_line(ai, bi, k) for ai, bi, k in eq_lines[eq_off:eq_off + eq_len]]
                    hunks.append(run)
                else:
                    hk = {
                        "op": _DIFF_OP_NAMES[op],
                        "a": raw_a[a0:a1],
                        "b": raw_b[b0:b1],
                    }
                    if trunc:
                        hk["truncated"] = True
                    hunks.append(hk)

        stats = {
            "same": int(s.same),
            "renamed_only": int(s.renamed_only),
            "encoding_only": int(s.encoding_only),
            "changed": int(s.changed),
            "added": int(s.added),
            "removed": int(s.removed),
        }
        return {
            "stats": stats,
            "hunks": hunks,
            "identical": bool(s.identical),
            "identical_modulo_regs": bool(s.identical_modulo_regs),
        }
    finally:
        h.free()


def _diff_function(raw_a: List[str], raw_b: List[str], words_a: Optional[list] = None,
                   words_b: Optional[list] = None) -> dict:
    """``words_*``: each row's instruction word (None: unknown, so that row compares by text)."""
    return _kscope_native.run(
        "sassdiff_ops._diff_function",
        lambda: _diff_function_py(raw_a, raw_b, words_a, words_b),
        lambda: _diff_function_native(raw_a, raw_b, words_a, words_b),
        lambda a, b: None if a == b else "sass_diff differs",
    )


def summary_of(functions: list, only_a: list, only_b: list) -> dict:
    """The reply's one-line reading, shared with the UI chip and ref_compare; ``state`` is
    ``identical``, ``encoding_only`` (only instruction words or .reuse differ), ``regs_only``
    (register and label numbers moved too) or ``differs`` (skipped is never identical)."""
    fns = [f for f in functions if not f.get("skipped")]
    tot = {k: sum(int((f.get("stats") or {}).get(k) or 0) for f in fns)
           for k in ("changed", "added", "removed", "renamed_only", "encoding_only")}
    out = {**tot, "functions": len(fns), "only_a": len(only_a), "only_b": len(only_b),
           "skipped": len(functions) - len(fns)}
    clean = (tot["changed"] + tot["added"] + tot["removed"] == 0
             and not only_a and not only_b and not out["skipped"])
    out["state"] = ("differs" if not clean else
                    "regs_only" if tot["renamed_only"] else
                    "encoding_only" if tot["encoding_only"] else "identical")
    return out


def _cubin_of(cfg: _OpConfig, version: dict, side: str):
    rel = (version.get("resources") or {}).get("cubin")
    if not rel:
        return None, (409, {
            "ok": False, "stage": "resolve",
            "error": f"{side} version {version.get('id')!r} has no frozen "
                     "cubin — a SASS diff needs the exact bytes; re-snapshot "
                     "with a built cubin (recompile) first"})
    from ..versions import resource_path
    path = resource_path(cfg.data_dir, version, "cubin") or ""
    base = os.path.realpath(cfg.data_dir)
    if not path.startswith(base + os.sep) or not os.path.isfile(path):
        return None, (409, {"ok": False, "stage": "resolve",
                            "error": f"{side} cubin {rel!r} is missing"})
    return path, None


def _insn_text(sass) -> str:
    """One instruction's normalized text, without comments or nvdisasm annotations."""
    t = re.sub(r"/\*.*?\*/|\(\*.*?\*\)", " ", str(sass or ""))
    return " ".join(t.replace(";", " ").split())


def _same_opcodes(art, fn: str, rows: list) -> bool:
    """Whether the artifact's rows of ``fn`` are this cubin's, text for text."""
    f = ((art or {}).get("functions") or {}).get(fn) if isinstance(art, dict) else None
    mine = (f or {}).get("split_insns")
    if not isinstance(mine, list):
        return False
    # labels take part where they sit: a moved label retargets branches with
    # every text unchanged
    a = [("L", r["label"]) if isinstance(r.get("label"), str) and not r.get("sass")
         else _insn_text(r.get("sass"))
         for r in mine if isinstance(r, dict) and (r.get("sass") or r.get("label"))]
    b = [("L", str(r)[:-1]) if str(r).endswith(":") else _insn_text(r)
         for r in rows if r]
    return a == b


def _resources(art_a, cubin_a: str, fa: Dict[str, list],
               art_b, cubin_b: str, fb: Dict[str, list], names: list) -> dict:
    """``{resources: [kernels whose registers, stack, local, LDL or STL moved]}``;
    advisory, so failures become ``resources_note``."""
    try:
        from .. import localmem
        sides, unknown, no_live = [], [], []
        for side, art, cub, fx in (("a", art_a, cubin_a, fa), ("b", art_b, cubin_b, fb)):
            summ, why = localmem.summarize_checked(art if isinstance(art, dict) else {}, cub)
            if why:
                unknown.append(f"{side}: {why}")
            for fn in names:
                own = localmem.count_rows(fx.get(fn) or [])
                t = summ.setdefault(fn, {"lines": None})
                if any(t.get(k) != v for k, v in own.items()):
                    t["lines"] = None
                if not _same_opcodes(art, fn, fx.get(fn) or []):
                    # the artifact's liveness is of other rows (a SASS patch)
                    if t.get("live_peak") is not None:
                        no_live.append(f"{side}:{fn}")
                    for k in ("live_peak", "live_lines", "live_regs"):
                        t.pop(k, None)
                t.update(own)
            sides.append({fn: summ[fn] for fn in names})
        out = {"resources": localmem.compare(sides[0], sides[1])}
        if unknown:
            out["resources_note"] = ("registers and frame not compared: "
                                     + "; ".join(unknown))
        if no_live:
            out["live_note"] = ("live registers not compared for "
                                + ", ".join(no_live[:4]) + ": the artifact's "
                                "rows (instructions and labels) are not its "
                                "cubin's, so its liveness is another listing's")
        return out
    except Exception as e:
        return {"resources_note": f"no register/local-memory comparison: "
                                  f"{type(e).__name__}: {e}"}


SASS_DIFF_KEYS = frozenset({"a", "b", "function"})


def _op_sass_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/sass_diff {a, b, function?} — a/b as in /api/compare
    (artifact name = frozen current, ``v_…`` = immutable version)."""
    t0 = time.monotonic()
    got_a, err = _resolve_artifact(cfg, body.get("a"), "a")
    if err:
        return err
    got_b, err = _resolve_artifact(cfg, body.get("b"), "b")
    if err:
        return err
    va, art_a, _ea = got_a
    vb, art_b, _eb = got_b
    # History can choose a parent implicitly. Only the resolved pair identifies both targets.
    from .validate import advanced_arch_refusal
    refused = advanced_arch_refusal("sass_diff", art_a.get("arch"), art_b.get("arch"))
    if refused:
        return refused
    fn = body.get("function")
    if fn is not None and (not isinstance(fn, str) or not fn):
        return 400, {"ok": False, "stage": "request",
                     "error": "'function' must be a non-empty string or absent"}
    ca, err = _cubin_of(cfg, va, "a")
    if err:
        return err
    cb, err = _cubin_of(cfg, vb, "b")
    if err:
        return err
    if va.get("id") == vb.get("id"):
        return 200, {"ok": False, "stage": "resolve", "code": "same_version",
                     "error": "both sides resolve to the same immutable "
                              f"version {va.get('id')!r} — nothing to diff"}
    fa, wa, why = _disasm_functions(ca)
    if fa is None:
        return 200, {"ok": False, "stage": "disasm", "side": "a",
                     "error": why}
    fb, wb, why = _disasm_functions(cb)
    if fb is None:
        return 200, {"ok": False, "stage": "disasm", "side": "b",
                     "error": why}
    if fn is not None:
        # Resolve independently. Intersecting first could hide an overload
        # introduced on one side, or silently compare two different signatures.
        from ..entries import resolve_among

        matches = {}
        problems = []
        for side, table in (("a", fa), ("b", fb)):
            if fn in table:
                matches[side] = fn
            else:
                matches[side], why = resolve_among(sorted(table), fn)
                if why:
                    problems.append(f"{side} — {why}")
        missing = [side for side, symbol in matches.items() if symbol is None]
        if missing or matches["a"] != matches["b"]:
            if problems:
                detail = " ".join(problems)
            elif missing:
                detail = f"function {fn!r} not in side(s) {'/'.join(missing)}"
            else:
                detail = f"function {fn!r} names different compiled symbols. Choose a symbol common to both versions."
            return 200, {"ok": False, "stage": "resolve", "error": detail,
                         "a_functions": sorted(fa), "b_functions": sorted(fb)}
        names = [matches["a"]]
    else:
        names = sorted(set(fa) & set(fb))
    out = []
    max_func_insns = _MAX_FUNC_INSNS_NATIVE if _kscope_native.is_enabled() else _MAX_FUNC_INSNS
    for name in names:
        ra, rb = fa[name], fb[name]
        if max(len(ra), len(rb)) > max_func_insns:
            out.append({"function": name, "skipped":
                        f"{max(len(ra), len(rb))} instructions exceeds the "
                        f"{max_func_insns} diff bound — pass 'function' "
                        "to diff a specific kernel", "a_insns": len(ra),
                        "b_insns": len(rb)})
            continue
        d = _diff_function(ra, rb, wa.get(name), wb.get(name))
        d["function"] = name
        d["a_insns"], d["b_insns"] = len(ra), len(rb)
        out.append(d)
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    resources = _resources(art_a, ca, fa, art_b, cb, fb, names)
    return 200, lead_with_math_warning({
        "ok": True, "stage": "done",
        "a": {"id": va.get("id"), "label": va.get("label")},
        "b": {"id": vb.get("id"), "label": vb.get("label")},
        "summary": summary_of(out, only_a, only_b),
        "functions": out,
        "only_a": only_a,
        "only_b": only_b,
        # registers, local frame and LDL/STL moved from a to b (localmem.py)
        **resources,
        "normalized": "registers (R/UR/P/UP by first use), branch labels, .reuse; "
                      "addresses stripped; a row whose text matches but whose "
                      "instruction word or .reuse differs is encoding_only; "
                      "RZ/PT/URZ/UPT, immediates, c[bank][offset] kept semantic",
        "elapsed_ms": _ms(t0),
    }, art_a.get("nvcc_flags"), art_b.get("nvcc_flags"))
