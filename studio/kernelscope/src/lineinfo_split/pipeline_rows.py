"""An artifact function's sections: instruction rows, the line <-> part join, latency, value traces
and library attribution (pipeline.build_artifact assembles them)."""
from __future__ import annotations

import array
import ctypes
import dataclasses
import difflib
import hashlib
import io
import json
import os
import re
import stat
import struct
from collections import Counter
from types import MappingProxyType
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from . import _kscope_native, latency, library_sources, regmap, toolbox
from .inline_sass.rewrite import FENCE as _IS_FENCE
from .inline_sass.rewrite import ID_MARKER as _IS_ID_MARKER
from .inline_sass.rewrite import LOOP_TAIL as _IS_LOOP_TAIL
from .inline_sass.rewrite import SYNC_BARRIER as _IS_SYNC_BARRIER


def _insns_json(insns, line_to_part: Optional[Dict[tuple, int]] = None,
                line_src: Optional[Dict[tuple, tuple]] = None,
                line_to_parts: Optional[Dict[tuple, List[int]]] = None) -> List[dict]:
    out = []
    # A deep kernel repeats few inline chains over many rows (the llama1b megakernel: 4k chains,
    # 24k rows, 7 frames each), so each chain's frames are looked up once and copied per row.
    frames_of: Dict[tuple, List[dict]] = {}
    for i in insns:
        if i.label is not None:
            out.append({"label": i.label})
            continue
        d = {"idx": i.idx, "addr": i.addr, "sass": i.sass, "line": i.line, "file": i.file,
             "dests": regmap.dest_registers(i.sass), "srcs": regmap.source_registers(i.sass)}
        if (ic := getattr(i, "ic", None)) is not None:
            if not 0 <= ic < (1 << 128):
                raise ValueError(f"instruction encoding outside 128 bits: {ic}")
            d["ic"] = f"{ic:032x}"
        # The chain is written once, as its frames: the [file, line] pairs beside them repeated it
        # (16 of 127 MB on a 108k-row megakernel). Readers still take the pairs of an older artifact.
        if getattr(i, "chain", None) and len(i.chain) > 1:
            key = tuple(i.chain)
            frames = frames_of.get(key)
            if frames is None:
                frames = frames_of[key] = []
                for f, l in i.chain:
                    frame = {"file": f, "line": l}
                    _stamp_src_line(frame, f, l, line_src)
                    if line_to_part is not None:
                        frame["part"] = line_to_part.get((f, l))
                    frames.append(frame)
            d["inline_frames"] = [dict(frame) for frame in frames]
        if getattr(i, "deep_file", None) is not None:
            d.update(deep_file=i.deep_file, deep_line=i.deep_line)
        if line_to_part is not None:
            d["part"] = (line_to_part.get((i.file, i.line)) if i.line is not None else None)
        if line_to_parts is not None and i.line is not None:
            if (cands := line_to_parts.get((i.file, i.line))) and len(cands) > 1:
                d["part_all"] = list(cands)
        _stamp_src_line(d, i.file, i.line, line_src)
        out.append(d)
    return out


def _stamp_src_line(d: dict, file, line, line_src) -> None:
    hit = None if line_src is None or line is None or file is None else line_src.get((file, line))
    if hit is None:
        return
    src_line, phys = hit
    d["src_line"] = src_line
    if phys != line:
        d["split_line"] = phys


def unplaceable_bases(files: List[dict]) -> frozenset:
    """The basenames of the file entries mark_unplaceable stamped: their line-table numbers place
    no row, so their rows get no src_line and no part, and the page shows them unmapped rather
    than on a line the number only repeats."""
    return frozenset(os.path.basename(f["path"]) for f in files
                     if isinstance(f, dict) and f.get("line_numbers_unknown"))


# C and C++ sources that an import labels "plaintext" by their extension, or by having none as
# C++'s standard headers do; a #line in them renumbers as in any other C source
_MORE_C_SOURCES = frozenset({"", "inc", "tcc", "tpp", "txx", "ipp", "ixx", "cppm", "icc", "cuinc"})


def _numbered_text(f: dict) -> str:
    """The text whose #line directives the file's author wrote: its original, or its split source
    when it has none, since a split source adds the splitter's own #line directives, which repeat
    numbers on purpose (split_emit). Only a C, C++ or CUDA entry (an import says which, and
    _MORE_C_SOURCES adds what it calls plaintext) counts, since another language's comment, such
    as "# line up each thread", is no directive."""
    name = str(f.get("path") or "").rsplit("/", 1)[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if f.get("lang") not in (None, "cuda") and not (f.get("lang") == "plaintext" and ext in _MORE_C_SOURCES):
        return ""
    for key in ("orig_source", "split_source"):
        if isinstance(f.get(key), str):
            return f[key]
    return ""


def mark_unplaceable(files: List[dict]) -> List[dict]:
    """Stamp ``line_numbers_unknown`` on each file entry whose line-table numbers place no row,
    with the #line that makes it so ({"file", "line", "directive"}, and "names" when the directive
    names this file): the one decision every page path reads (srcstack.js, app_lines.js,
    app_sass.js, localmem) and shows, so none judges a directive for itself. A #line whose operand
    is not a plain number and a string literal (verify.line_facts) stamps every file, because it
    may set any number and name any file; a #line that names another project file stamps that
    file, which the line table then credits with this one's code; and a literal #line that
    begins a run of the file's own lines whose numbers an earlier line of it took, under any file's
    name, stamps that file ("repeats"), since the line map then gives two of its lines one number. Each file is scanned once here; ``files`` is
    returned."""
    from .verify import line_facts
    entries = [f for f in files if isinstance(f, dict) and isinstance(f.get("path"), str)]
    unplain, named, repeats = None, {}, {}
    for f in entries:
        u, n, r = line_facts(_numbered_text(f), own=os.path.basename(f["path"]))
        if u is not None and unplain is None:
            unplain = dict(u, file=f["path"])
        if r is not None:
            repeats[f["path"]] = dict(r, file=f["path"], repeats=True)
        for x in n:
            named.setdefault(x["names"], []).append(dict(x, file=f["path"]))
    for f in entries:
        # only the directive's own entry is exempt, since naming itself only renumbers; another
        # file with that basename may be the one it names
        cause = unplain or repeats.get(f["path"]) or next(
            (c for c in named.get(os.path.basename(f["path"]), ()) if c["file"] != f["path"]), None)
        if cause is not None:
            f["line_numbers_unknown"] = cause
    return files


def unplaceable_note(files: List[dict]) -> Optional[str]:
    """The artifact note that names each stamped file and the #line that stamped it, or None."""
    by_cause: Dict[tuple, List[str]] = {}
    for f in files:
        c = f.get("line_numbers_unknown") if isinstance(f, dict) else None
        if c:
            key = (c.get("file"), c.get("line"), c.get("directive"), c.get("names"), c.get("repeats"))
            by_cause.setdefault(key, []).append(f["path"])
    if not by_cause:
        return None
    why = ["%s at %s:%s %s, so no row of %s shows a source line" % (
        directive, file, line, "sets a number an earlier line of %s took" % file if repeats
        else "credits %s with code from %s" % (names, file) if names
        else "may set any line and name any file", ", ".join(paths))
        for (file, line, directive, names, repeats), paths in by_cause.items()]
    return "line numbers unknown: " + "; ".join(why) + " (pipeline_rows.mark_unplaceable)"


def build_line_src(files: List[dict], unlinkable_bases=frozenset()) -> Dict[tuple, tuple]:
    from .splitter import logical_line_numbers
    out: Dict[tuple, tuple] = {}
    skip = frozenset(unlinkable_bases) | unplaceable_bases(files)
    for f in files:
        base = os.path.basename(f["path"])
        if base in skip:
            continue
        logical = logical_line_numbers(f.get("split_source") or "")
        lm = f.get("line_map")
        lm = list(range(1, len(logical) + 1)) if lm is None else lm
        for phys, lg in enumerate(logical, 1):
            if lg is None or phys > len(lm):
                continue
            out.setdefault((base, lg), (lm[phys - 1], phys))
    return out


_GLUE_TEXT_RE = re.compile(r"__is\d+_")

_marker_pre, _sep, _marker_suf = _IS_ID_MARKER.partition("{off}")
_GLUE_MARKER_PREFIX = _marker_pre.split("asm volatile(", 1)[-1]
_GLUE_MARKER_SUFFIX = _marker_suf.rstrip(";")
_GLUE_FENCE = _IS_FENCE.split("asm volatile(", 1)[-1].rstrip(";")
_GLUE_BARRIER = re.compile(re.escape(
    _IS_SYNC_BARRIER.split("asm volatile(", 1)[-1].rstrip(";"))
    .replace(re.escape("{barrier}"), r"\d+"))
_GLUE_LOOP = _IS_LOOP_TAIL.split("while (", 1)[-1].rsplit(")", 1)[0]
del _marker_pre, _sep, _marker_suf


def _is_generated_glue_text(text) -> bool:
    t = text or ""
    return (bool(_GLUE_TEXT_RE.search(t)) or _GLUE_FENCE in t or bool(_GLUE_BARRIER.search(t))
            or (_GLUE_MARKER_PREFIX in t and _GLUE_MARKER_SUFFIX in t))


def _glue_part_indices(part_dicts: List[dict], idxs) -> set:
    glue = {i for i in idxs if part_dicts[i].get("synthetic")
            or _is_generated_glue_text(part_dicts[i].get("text"))}
    if glue:
        glue |= {i for i in idxs if (part_dicts[i].get("text") or "").strip() == _GLUE_LOOP}
    return glue


def build_line_to_part(part_dicts: List[dict], main_rel: str, unlinkable_bases: frozenset = frozenset(),
                       glue_keys: frozenset = frozenset(),
                       owner_keys: Optional[Mapping[tuple, int]] = None
                       ) -> Tuple[Dict[tuple, int], Dict[tuple, List[int]]]:
    """``(preferred Part per (base, split line), every Part's index per key)``. ``glue_keys``: lines
    of an Inline SASS block's glue alone, which no Part may take; ``owner_keys``: lines of a binder's
    glue, which its owner Part takes (serve/inline_sass_build.py, ``inline_sass.binder_keys``)."""
    candidates: Dict[tuple, List[int]] = {}
    for idx, p in enumerate(part_dicts):
        b = os.path.basename(p.get("file") or main_rel)
        if b in unlinkable_bases:
            continue
        ll = p.get("logical_line") or p.get("out_line")
        if not ll:
            continue
        candidates.setdefault((b, ll), []).append(idx)
    preferred: Dict[tuple, int] = {}
    for key, idxs in candidates.items():
        if key in glue_keys:
            continue
        glue = _glue_part_indices(part_dicts, idxs)
        user = [i for i in idxs if i not in glue]
        if not user:
            continue
        preferred[key] = user[0] if glue else user[-1]
    for key, idx in (owner_keys or {}).items():
        if 0 <= idx < len(part_dicts) and os.path.basename(key[0]) not in unlinkable_bases:
            preferred[key] = idx
            if idx not in candidates.setdefault(key, []):
                candidates[key].append(idx)
    return preferred, candidates


def extend_multiline_parts(line_to_part: Dict[tuple, int], part_dicts: List[dict], files: List[dict],
                           unlinkable_bases=frozenset(), main_rel: str = "") -> int:
    from .splitter import logical_line_numbers
    by_file: Dict[str, tuple] = {}
    skip = frozenset(unlinkable_bases) | unplaceable_bases(files)
    for f in files:
        base = os.path.basename(f["path"])
        if base in skip:
            continue
        split_src = f.get("split_source") or ""
        by_file[base] = (logical_line_numbers(split_src), split_src.splitlines(),
                         (f.get("orig_source") or "").splitlines())
    added = 0
    for idx, p in enumerate(part_dicts):
        base = os.path.basename(p.get("file") or main_rel)
        got = by_file.get(base)
        if got is None:
            continue
        logical, split_lines, orig_lines = got
        if p.get("temp"):
            continue
        start = p.get("start_line")
        lg0 = p.get("logical_line") or p["out_line"]
        if start is None or lg0 != start:
            continue
        span = (p.get("end_line") or start) - start
        out0 = p.get("out_line")
        if span <= 0 or not out0:
            continue
        for d in range(1, span + 1):
            ph, og = out0 + d, start + d
            if ph > len(logical) or logical[ph - 1] != lg0 + d:
                break
            if (ph - 1 >= len(split_lines) or og - 1 >= len(orig_lines)
                    or split_lines[ph - 1].strip() != orig_lines[og - 1].strip()):
                break
            if line_to_part.setdefault((base, lg0 + d), idx) == idx:
                added += 1
    return added


def orig_logical_to_phys_maps(files: List[dict]) -> Dict[str, Optional[dict]]:
    from .splitter import has_line_directive, logical_line_numbers
    out: Dict[str, Optional[dict]] = {}
    for f in files:
        base = os.path.basename(f["path"])
        osrc = f.get("orig_source") or ""
        if not has_line_directive(osrc.encode("utf-8", "replace")):
            out[base] = None
            continue
        rev, dropped = {}, set()
        for phys, lg in enumerate(logical_line_numbers(osrc), 1):
            if lg is None or lg in dropped:
                continue
            if lg in rev:
                del rev[lg]
                dropped.add(lg)
            else:
                rev[lg] = phys
        out[base] = rev
    return out


def crosscheck_line_map(split_json: List[dict], orig_json: List[dict], project_bases: set,
                        orig_line_maps: Optional[Dict[str, Optional[dict]]] = None) -> Optional[dict]:
    if len(split_json) != len(orig_json):
        return None
    checked = agree = skipped = 0
    first = None
    for a, b in zip(split_json, orig_json):
        if "label" in a or "label" in b:
            if ("label" in a) != ("label" in b):
                return None
            continue
        if a.get("part") is not None or a.get("src_line") is None:
            continue
        if a.get("file") not in project_bases:
            continue
        b_line = b.get("line")
        if (rev := (orig_line_maps or {}).get(a.get("file"))) is not None:
            b_line = rev.get(b_line)
            if b_line is None:
                skipped += 1
                continue
        checked += 1
        if b.get("file") == a.get("file") and b_line == a["src_line"]:
            agree += 1
        elif first is None:
            first = {"idx": a.get("idx"), "sass": a.get("sass"), "split_line": a.get("line"),
                     "src_line": a["src_line"], "orig_file": b.get("file"), "orig_line": b.get("line")}
    if not checked:
        return None
    return {"checked": checked, "agree": agree, "skipped": skipped,
            "disagree": checked - agree, "first_disagreement": first}


def split_lines_of(line_src: Dict[tuple, tuple]) -> Dict[tuple, int]:
    """``(file, original line) -> split line``: the first split line of each original line, the
    inverse of build_line_src's map, which moves nvcc's own rows into split numbering."""
    out: Dict[tuple, int] = {}
    for (base, split_line), (orig_line, _phys) in sorted(line_src.items(), key=lambda kv: kv[0][1]):
        out.setdefault((base, orig_line), split_line)
    return out


def cubin_lines_are_nvccs(art: dict) -> bool:
    """Whether ``art``'s cubin numbers its lines as nvcc's compile of the source as written, while
    the artifact's files, parts and rows number its split. That is a quick build: it serves nvcc's
    compile and places its rows by the split's (quick_rows), and every version derived from it (a
    SASS edit, an inline-SASS apply, a CompileIQ or resched snapshot) keeps its ``quick`` and that
    line table. Each reader that joins a cubin's own line table to an artifact asks this first:
    when it holds, every line of the table is the user's own line as written (plain lineinfo), and
    in_split_numbering moves a row onto the artifact's numbering (serve/edit.py,
    serve/ktime_blocks.py line_join_at, provenance.line_resolver, serve/inline_sass_ops.py
    split_line_translation_of)."""
    return isinstance(art, dict) and bool(art.get("quick"))


def in_split_numbering(insns: list, to_split: Dict[tuple, int]) -> list:
    """nvcc's rows with each line and inline frame moved into split numbering through
    ``to_split`` (split_lines_of): each then links to its statement line and to no
    sub-expression."""
    out = []
    for i in insns:
        if i.label is None:
            chain = [(f, to_split.get((f, n), n)) for f, n in i.chain] if i.chain else i.chain
            i = dataclasses.replace(i, line=to_split.get((i.file, i.line), i.line), chain=chain)
        out.append(i)
    return out


def _aligned_rows_py(a: List[str], b: List[str]) -> List[Tuple[int, int]]:
    if a == b:
        return [(i, i) for i in range(len(a))]
    match = difflib.SequenceMatcher(None, a, b)
    return [(i + k, j + k) for i, j, n in match.get_matching_blocks() for k in range(n)]


def _aligned_rows_native(a: List[str], b: List[str]) -> List[Tuple[int, int]]:
    if a == b:
        return [(i, i) for i in range(len(a))]
    lib = _kscope_native.library()
    a_offs = array.array("I", [0])
    a_chunks: List[bytes] = []
    cur = 0
    for s in a:
        enc = s.encode("utf-8")
        a_chunks.append(enc)
        cur += len(enc)
        a_offs.append(cur)
    b_offs = array.array("I", [0])
    b_chunks: List[bytes] = []
    cur = 0
    for s in b:
        enc = s.encode("utf-8")
        b_chunks.append(enc)
        cur += len(enc)
        b_offs.append(cur)
    ab = b"".join(a_chunks)
    bb = b"".join(b_chunks)
    a_op = (ctypes.c_uint32 * len(a_offs)).from_buffer(a_offs)
    b_op = (ctypes.c_uint32 * len(b_offs)).from_buffer(b_offs)

    h = _kscope_native.Handle(lib.ks_align_free)
    try:
        lib.ks_align_rows(ab, len(ab), a_op, len(a), bb, len(bb), b_op, len(b), 1, h.ref)
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_align_rows returned no handle")
        s = lib.ks_align_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_align_rows failed (status {s.status})")
        if not s.pairs_len:
            return []
        return list(struct.iter_unpack("<II", ctypes.string_at(s.pairs_ptr, s.pairs_len * 8)))
    finally:
        h.free()


def aligned_rows(a: List[str], b: List[str]) -> List[Tuple[int, int]]:
    """The index pairs (i, j) of two listings' rows that difflib aligns by instruction text, a[i] == b[j], in
    order: a row inserted, deleted or changed in ``b`` moves no other row's pair. Equal listings pair row for row."""
    return _kscope_native.run(
        "pipeline_rows.aligned_rows",
        lambda: _aligned_rows_py(a, b),
        lambda: _aligned_rows_native(a, b),
        lambda x, y: None if x == y else f"aligned_rows differ (len {len(x)} vs {len(y)})",
    )


def quick_rows(orig: list, split: list, line_src: Dict[tuple, tuple], to_split: Dict[tuple, int],
               misread: frozenset = frozenset()) -> Tuple[list, set, bool]:
    """One function's rows in Quick Split Mode (docs/VERIFY_MODES.md "What a quick build runs"): the
    original compile's instructions, byte for byte, each placed where the split compile put the same
    instruction, or else on nvcc's own line.

    ``orig`` and ``split`` are the function's rows (nvtools.Insn, labels included) from the listings
    of the original and the split compile, ``line_src`` is the split's (file, split line) ->
    (original line, physical line) map (build_line_src), and ``to_split`` its inverse
    (split_lines_of), built once per artifact. ``misread`` holds the basenames whose code the split
    compile read from the original rather than from its split copy (an absolute #include), so their
    split lines are not split numbering at all. When the two hold the same instructions with the
    same encodings row for row, every row takes its split row's file, line and inline chain, as a
    proven split's rows do. Otherwise difflib aligns the two by instruction text, and an aligned row
    keeps its split row's place only when every frame of that row's inline chain maps to the
    original row's own frame, so the split may refine nvcc's line but never contradict it. A row
    with a frame in a misread file is never placed. Every other row is plain: nvcc's file, line and
    inline chain, moved into split numbering (in_split_numbering), which links it to its statement
    and to no sub-expression.
    -> (rows, the idx of each plain row, whether the function's code was identical)"""
    code_o = [i for i in orig if i.label is None]
    code_s = [i for i in split if i.label is None]
    identical = [(i.sass, i.ic) for i in code_o] == [(i.sass, i.ic) for i in code_s]
    if identical:
        pairs = zip(code_o, code_s)
    else:
        pairs = [(code_o[a], code_s[b]) for a, b in aligned_rows([i.sass for i in code_o], [i.sass for i in code_s])]
    placed: Dict[int, object] = {}
    for o, s in pairs:
        frames = s.chain or [(s.file, s.line)]
        if any(f in misread for f, _n in frames):
            continue
        # a library header is not split, so its lines are the same in both numberings
        if identical or [(f, line_src.get((f, n), (n,))[0]) for f, n in frames] == \
                [tuple(fr) for fr in (o.chain or [(o.file, o.line)])]:
            placed[id(o)] = s
    rows, plain = [], set()
    for i in orig:
        s = placed.get(id(i))
        if i.label is not None:
            rows.append(i)
        elif s is not None:
            rows.append(dataclasses.replace(i, file=s.file, line=s.line, chain=s.chain))
        else:
            plain.add(i.idx)
            rows.append(in_split_numbering([i], to_split)[0])
    return rows, plain, identical


def mark_plain(rows_json: List[dict], plain: set) -> None:
    """Mark quick_rows' plain rows of ``rows_json`` (_insns_json's): no part, and ``plain``."""
    for d in rows_json:
        if "label" not in d and d.get("idx") in plain:
            d.update(part=None, plain=True)
            d.pop("part_all", None)
            for frame in d.get("inline_frames") or ():
                frame["part"] = None


def quick_counts(rows_json: List[dict], identical: bool) -> dict:
    """A quick build's per-function counts (``functions[fn].quick``): its rows, how many the split
    placed on a sub-expression and how many are plain, and whether the function's code was the
    split's."""
    code = [d for d in rows_json if "label" not in d]
    plain = sum(1 for d in code if d.get("plain"))
    return {"rows": len(code), "split": len(code) - plain, "plain": plain, "identical": identical}


def _resolve_inline_project(bf: Dict[str, list], tiers: List[set], unlinkable: set) -> int:
    n = 0
    for ins_list in bf.values():
        for i in ins_list:
            ch = getattr(i, "chain", None)
            if not ch or i.label is not None:
                continue
            best = next(((f, l) for tier in tiers for f, l in ch
                         if f in tier and f not in unlinkable and l is not None), None)
            if best is None or best == (i.file, i.line):
                continue
            i.deep_file, i.deep_line = i.file, i.line
            i.file, i.line = best
            n += 1
    return n


def _ptx_insns_json(insns, line_to_part: Dict[tuple, int],
                    line_src: Optional[Dict[tuple, tuple]] = None) -> List[dict]:
    out = []
    for i in insns:
        if i.label is not None:
            out.append({"label": i.label})
            continue
        d = {"idx": i.idx, "line": i.line, "ptx": i.ptx, "file": i.file,
             "part": (line_to_part.get((i.file, i.line)) if i.line is not None else None)}
        _stamp_src_line(d, i.file, i.line, line_src)
        out.append(d)
    return out


def _encode_ctrl_word(fields) -> int:
    """Older artifacts may only have the flow's unpacked control fields."""
    from rsi_core import ctrl
    keys = ("stall", "yield", "wbar", "rbar", "wait", "reuse")
    values = dict(zip(keys, fields or ()))
    # sassflow.decode_ctrl exposes logical yield. The instruction stores its inverse.
    values["yield"] = 1 - int(values.get("yield") or 0)
    return ctrl.pack({k: int(values[k]) if values.get(k) is not None else default
                      for k, default in zip(keys, (1, 0, 7, 7, 0, 0))})


def model_path(recs: Sequence[dict], rw_rows, regs, arch, table, *, width_deltas=None,
               mem_cycles=None, pos_base=0, memos=None):
    """Project one model result into the stored latency@1 row and dependency fields. ``memos`` is a
    pipewalk.Memos to reuse (its lookups depend on the arch and the timing data alone), else one per
    call."""
    from rsi_core.arches import canonical_arch
    from . import pipecells, pipemodel
    from .occupancy import canon_arch
    canon = (canonical_arch(arch, alias=True) or canon_arch(arch) or arch) if arch else "default"
    texts = [r["sass"] for r in recs]
    rows, flags, critical = [], set(), []
    end_issue = end_all = 0
    if recs:
        res = pipemodel.analyze(canon, texts, [r["ic"] for r in recs], rw_rows, regs,
                                [{"id": 0, "first": 0, "last": len(recs) - 1}],
                                edges=[], classes=table, mem_cycles=mem_cycles, _contract=False,
                                _memos=memos, _width_deltas=width_deltas)
        held = pipecells.setters(res, texts)
    for i, rec in enumerate(recs):
        t, stall = res["t"][i], res["stall"][i]
        word, setter = pipecells.why_of(res, i, texts, held)
        if word.startswith("sb") and setter is not None:
            binding = ["barrier", int(word[2:]), pos_base + setter]
        elif setter is not None:
            binding = ["stall" if word == "gap" else word, pos_base + setter]
        else:
            binding = ["start"]
        wait = max(0, t - end_issue) if word not in ("gap", "start") else 0
        end_issue = t + max(1, stall)
        complete = t + max(1, *(res[k][i] for k in ("bw", "br", "lat", "busy")))
        end_all = max(end_all, complete, end_issue)
        cls = res["cls"][i]
        item = {"idx": rec["idx"], "pos": pos_base + i, "issue": t, "stall": stall,
                "cls": res["classes"][cls] if cls >= 0 else rec["cls"],
                "wait_cycles": wait, "binding": binding, "complete": complete}
        if res["wait"][i]:
            item["waits"] = [b for b in range(6) if res["wait"][i] & (1 << b)]
        marks = [w for bit, w in pipecells.FLAG_WORDS if res["flags"][i] & bit]
        if rec.get("ctrl_missing"):
            marks.append("ctrl-missing")         # its stall and waits are defaults, not read from the row
        if marks:
            item["flags"] = marks
            flags.update(marks)
        rows.append(item)
    i = len(rows) - 1
    while i >= 0:
        critical.append(pos_base + i)
        binding = rows[i]["binding"]
        if len(binding) == 1 or binding[-1] >= pos_base + i:
            break
        i = binding[-1] - pos_base
    return {"insns": rows, "end_issue": end_issue, "end_all": end_all,
            "critical_path": critical[::-1], "flags": sorted(flags)}


def _latency_json(insns_json: List[dict], flow: Optional[dict], trace: Optional[dict] = None,
                  parts: Optional[List[dict]] = None, arch: Optional[str] = None,
                  cal_dir: Optional[str] = None, calibration=None, verbatim: bool = False,
                  main_file: Optional[str] = None):
    if flow is None:
        return None, []
    real = [i for i in insns_json if "label" not in i]
    ctrl = flow.get("ctrl")
    if not isinstance(ctrl, list) or len(ctrl) != len(real):
        return None, ["flow.ctrl length %s != %d instructions — no latency "
                      "section" % (len(ctrl) if isinstance(ctrl, list) else None, len(real))]
    recs = []
    for k, (ins, c) in enumerate(zip(real, ctrl)):
        ic = ins.get("ic")
        rec = {"idx": ins.get("idx", k), "sass": ins.get("sass") or "",
               "ic": int(ic, 16) if isinstance(ic, str) and ic else _encode_ctrl_word(c)}
        if not (isinstance(ic, str) and ic) and not c:
            rec["ctrl_missing"] = True           # neither an encoding nor control fields: stall 1 is a default
        recs.append(rec)
    calibration = calibration or _latency_calibration(arch, cal_dir)
    latency.classify_records(recs, arch, width_deltas=calibration.width_deltas)
    table, notes = calibration.table, list(calibration.notes)
    flow_rw = flow.get("rw") if isinstance(flow.get("rw"), list) and len(flow["rw"]) == len(real) else [[] for _ in real]
    flow_regs = list(flow.get("regs") or [])
    blocks_out, all_flags = [], set()
    from . import pipemodel
    from .pipewalk import Memos
    # one set of the model's lookups by form for every block: each block alone started them cold
    memos = Memos()
    try:
        for b in flow["blocks"]:
            first, last = b["first"], b["last"]
            w = model_path(recs[first:last + 1], flow_rw[first:last + 1], flow_regs, arch,
                           calibration.table, width_deltas=calibration.width_deltas, pos_base=first,
                           memos=memos)
            for item in w["insns"]:
                if not recs[item.pop("pos")].get("load_width_delta"):
                    del item["complete"]
            blocks_out.append(dict(w, id=b["id"], first=first, last=last))
            all_flags.update(w["flags"])
    except (pipemodel.TimingUnavailable, FileNotFoundError) as e:
        notes.append(f"pipemodel timing unavailable: {e}")
        return None, notes
    section = {"schema": "lineinfo-split/latency@1",
               "model": ("SM Latency Model per basic block (pipemodel.analyze)"),
               "block_model": ("isolated: every block starts at cycle 0 with a clear scoreboard — a wait "
                               "whose setter is outside the block costs 0 here; when a validated value trace "
                               "pinned the warp's executed block sequence, the additive `path` key carries "
                               "the chained whole-path evaluation"),
               "disclaimer": ("Single-warp SM Latency Model from the compiler's schedule — exact where measured, "
                              "class-estimated where unmeasured, blind to occupancy unless warps > 1 is asked."),
               "cannot_say": ["multi-warp overlap / occupancy unless modeled with warps > 1",
                              "cache behavior: global-load latency is a model input, not a cache prediction",
                              "cross-block scoreboard state in blocks[] (see block_model; path carries it across the executed sequence)"],
               "sources": {"stall/waits/barrier-indices": ("exact control bits joined from flow.ctrl / ic; a row "
                                                           "with neither defaults to stall 1 and is flagged "
                                                           "ctrl-missing"),
                           "barrier-clear times": "sass-isa timing law with calibrated class-table fallback"},
               "classes_source": calibration.source,
               "classes": {name: {"completion": c.completion, "read_release": c.read_release,
                                  **({"load_width_cost": True} if c.load_width_cost else {}),
                                  "provenance": c.provenance} for name, c in sorted(table.items())},
               "blocks": blocks_out, "flags": sorted(all_flags)}
    widths = {str(r["idx"]): r["load_width_delta"] for r in recs if r.get("load_width_delta")}
    if widths:
        section["load_width_deltas"] = widths
    section["cache_levels"] = json.loads(calibration.cache_levels_json)
    if trace is not None and parts is not None:
        isolated = {b["id"]: b["end_issue"] for b in blocks_out}
        path_sec, paths_extra, pnotes = _latency_path_json(
            recs, flow, trace, parts, insns_json, calibration, isolated, verbatim, main_file, arch=arch)
        notes += pnotes
        if path_sec is not None:
            section["path"] = path_sec
        if paths_extra is not None:
            section.update(paths=paths_extra["paths"], paths_policy=paths_extra["policy"],
                           paths_summary=paths_extra["summary"])
    return section, notes


_ELEM_BYTES = {"f32": 4, "i32": 4, "u32": 4, "f64": 8, "i64": 8, "u64": 8}


def _trace_part_map(trace: dict, parts: List[dict], verbatim: bool = False,
                    main_file: Optional[str] = None) -> tuple:
    """Artifact part -> trace sub_id, and how it joined: field by field when the trace holds the
    parts' own split (match.exact_join), else by content (match.join_trace_parts). ``verbatim``:
    the parts are a verbatim build's statements, which a trace of that build joins by source range
    (match.statement_join) within the file it traced, ``main_file`` (the artifact's
    ``files[0].path``) when the trace names none; a trace of the other build mode joins nothing
    (match.mode_switch)."""
    from .match import exact_join, join_trace_parts, mode_switch
    art = {"parts": parts, "verbatim": verbatim, "files": [{"path": main_file}] if main_file else []}
    why = mode_switch(art, trace)
    if why:
        return None, "no part<->subexpr join (%s)" % why
    # a trace of a verbatim build holds the plain split, never its statements, so it never joins
    # field by field
    exact = None if trace.get("verbatim") else exact_join(parts, trace)
    if exact is not None:
        probes = len(trace.get("subexprs") or []) - len(exact)
        return exact, ("identity (%d instrument-only probe subexprs skipped)" % probes if probes
                       else "identity")
    p2s, jnotes = join_trace_parts(art, trace)
    if not p2s:
        return None, "no part<->subexpr join (stale trace?)"
    return p2s, "%s (%d parts; %s)" % ("statement join" if verbatim else "content-join", len(p2s),
                                       "; ".join(jnotes) or "-")


_MAX_WARP_PATHS = 8


def _seq_text(seq: List[int]) -> str:
    out = []
    for b in seq:
        if out and out[-1][0] == b:
            out[-1][1] += 1
        else:
            out.append([b, 1])
    return "→".join("B%d%s" % (b, "×%d" % n if n > 1 else "") for b, n in out)


def _latency_path_json(recs: List[dict], flow: dict, trace: dict, parts: List[dict], insns_json: List[dict],
                       calibration, isolated, verbatim: bool = False, main_file: Optional[str] = None,
                       arch: Optional[str] = None) -> tuple:
    fnname = trace.get("kernel", "?")
    p2s, join_how = _trace_part_map(trace, parts, verbatim, main_file)
    if p2s is None:
        return None, None, ["latency-path: trace rejected — %s" % join_how]
    recs_by_warp: Dict[int, list] = {}
    for r in trace.get("records") or []:
        if r.get("sub_id") is None or r.get("iter") is None:
            continue
        recs_by_warp.setdefault(int(r.get("warp", 0)), []).append(r)
    if not recs_by_warp:
        return None, None, ["latency-path: trace has no records — no path"]
    warps = sorted(recs_by_warp)
    default, sections, wnotes_of = warps[0], {}, {}
    for w in warps:
        sections[w], wnotes_of[w] = _warp_path_section(recs, flow, trace, parts, insns_json, calibration, isolated, p2s,
                                                       join_how, fnname, w, recs_by_warp[w], len(warps),
                                                       arch=arch)
    notes = list(wnotes_of[default])
    path_sec = sections[default]
    if path_sec is not None:
        path_sec["warp_selection"] = ("lowest recorded (of %d traced "
                                      "warp%s)" % (len(warps), "" if len(warps) == 1 else "s"))
    span_of: Dict[int, tuple] = {}
    for w in warps:
        s = sections[w]
        if s is None or not s.get("resolved"):
            continue
        if "end_issue" in s:
            span_of[w] = (s["end_issue"], "full")
        elif "end_issue_prefix" in s:
            span_of[w] = (s["end_issue_prefix"], "prefix")
    roles: Dict[int, List[str]] = {w: [] for w in warps}
    roles[default].append("first traced warp")
    by_span = sorted(span_of, key=lambda w: (span_of[w][0], w))
    if by_span:
        roles[by_span[0]].append("min end_issue")
        roles[by_span[-1]].append("max end_issue")
        roles[by_span[(len(by_span) - 1) // 2]].append("median end_issue")
    if len(warps) <= _MAX_WARP_PATHS:
        emitted = [w for w in warps if sections[w] is not None]
        policy = ("all %d traced warp(s) emitted (bound: with more than %d traced warps only the first + "
                  "min/median/max by end_issue are emitted in full; every warp is always listed in "
                  "paths_summary — no silent sampling)" % (len(warps), _MAX_WARP_PATHS))
    else:
        keep = {default}
        if by_span:
            keep |= {by_span[0], by_span[-1], by_span[(len(by_span) - 1) // 2]}
        emitted = [w for w in warps if w in keep and sections[w] is not None]
        prefix_note = "".join("; warp %d's span is PREFIX-scoped (truncated replay)" % w for w in emitted
                              if span_of.get(w, ("", "full"))[1] == "prefix")
        policy = ("%d traced warps exceed the emission bound (%d): emitting the first warp (%d) plus "
                  "min/median/max by end_issue (warps %s); EVERY traced warp is listed in paths_summary with "
                  "its executed sequence — bounded emission, not silent "
                  "sampling%s" % (len(warps), _MAX_WARP_PATHS, default, sorted(keep - {default}) if by_span
                                  else "[]", prefix_note))
    unresolved = [w for w in warps if sections[w] is not None and not sections[w].get("resolved")
                  and w != default]
    if unresolved:
        notes.append("latency-path[%s]: warp(s) %s unresolved — flags in "
                     "paths_summary" % (fnname, unresolved))
    summary = []
    for w in warps:
        s = sections[w]
        row = {"warp": w, "records": len(recs_by_warp[w]), "emitted": w in emitted, "roles": roles[w]}
        if s is None:
            row.update(resolved=False, note="; ".join(wnotes_of[w]) or "no evidence")
        else:
            row["resolved"] = bool(s.get("resolved"))
            if w in span_of:
                row["span"], row["span_kind"] = span_of[w]
            if s.get("sequence"):
                row["sequence"] = _seq_text(s["sequence"]) + (" ⋯(prefix)" if s.get("truncated") else "")
            if heads := sorted({f.split(":", 1)[0] for f in (s.get("flags") or [])}):
                row["flags"] = heads
        summary.append(row)
    paths = [dict(_strip_visit_rows(sections[w]), selection=roles[w] or ["traced"]) for w in emitted]
    return path_sec, {"paths": paths, "policy": policy, "summary": summary}, notes


def _strip_visit_rows(sec: dict) -> dict:
    out = dict(sec)
    if isinstance(out.get("visits"), list):
        had_rows = any("insns" in v for v in out["visits"])
        out["visits"] = [{k: v[k] for k in v if k not in ("insns", "insns_capped")} for v in out["visits"]]
        if had_rows:
            out["visit_rows"] = "Per-instruction rows are stored only on latency.path for the default warp."
    return out


def _warp_path_section(recs: List[dict], flow: dict, trace: dict, parts: List[dict], insns_json: List[dict],
                       calibration, isolated, p2s, join_how: str, fnname: str, warp: int, wrecs: List[dict],
                       n_warps: int, arch: Optional[str] = None) -> tuple:
    per: Dict[int, dict] = {}
    for r in wrecs:
        s = per.setdefault(int(r["sub_id"]), {"iters": {}, "elem": None, "elided": False})
        it = int(r["iter"])
        d = s["iters"].setdefault(it, {"occ": {}, "count": None, "mixed_count": False})
        lane = int(r.get("lane", int(r.get("tid", 0)) & 31))
        d["occ"][lane] = d["occ"].get(lane, 0) + 1
        cnt = int(r.get("count", 1))
        if d["count"] is None:
            d["count"] = cnt
        elif d["count"] != cnt:
            d["mixed_count"] = True
        s["elided"] = s["elided"] or bool(r.get("elided"))
        if s["elem"] is None:
            s["elem"] = _ELEM_BYTES.get(r.get("type"))
    warp_active = max((len(d["occ"]) for s in per.values() for d in s["iters"].values()), default=0)
    rows_of: Dict[int, List[int]] = {}
    for i in insns_json:
        if "label" in i or i.get("part") is None:
            continue
        rows_of.setdefault(int(i["part"]), []).append(int(i["idx"]))
    summary_parts, amb_flags = {}, []
    for pid, sid in p2s.items():
        s = per.get(sid)
        rows = rows_of.get(pid)
        if s is None or not rows:
            continue
        ambiguous = None
        span = evals = covered = full = 0
        divergent = any_multi = False
        for it, d in sorted(s["iters"].items()):
            ks = set(d["occ"].values())
            k = max(ks)
            c = d["count"] or 1
            if len(ks) > 1:
                ambiguous = ("iter %d has unequal per-lane record multiplicities %s — the number of firings "
                             "is not recoverable" % (it, sorted(ks)))
            elif d["mixed_count"]:
                ambiguous = ("iter %d mixes differing collapsed-run counts" % it)
            elif k > 1 and c > 1:
                ambiguous = ("iter %d combines repeated firings (x%d per lane) with a collapsed run count "
                             "(x%d)" % (it, k, c))
            any_multi = any_multi or k > 1
            span = max(span, it + c)
            covered += c
            evals += k * c
            if len(d["occ"]) == warp_active:
                full += k * c
            else:
                divergent = True
        elided = s["elided"] or covered != span
        if ambiguous is None and any_multi and elided:
            ambiguous = ("repeated firings combined with elided iterations — "
                         "the omitted middles' firing counts are unknown")
        if ambiguous is not None:
            amb_flags.append("evidence-ambiguous:p%d %s; part excluded from path evidence" % (pid, ambiguous))
            continue
        trips = span + (evals - covered)
        summary_parts[pid] = {"trips": trips, "trips_full": (None if elided else full), "rows": rows,
                              "cond": bool(parts[pid].get("cond")), "elem_bytes": s["elem"],
                              "divergent": divergent, "elided": elided}
    if not summary_parts:
        if amb_flags:
            return None, ["latency-path: every traced part's evidence is "
                          "ambiguous — no path (%s)" % "; ".join(amb_flags)]
        return None, ["latency-path: no traced part has SASS rows in this function — no path evidence"]
    ep = latency.executed_path(flow, {"warp": warp, "parts": summary_parts}, insns=recs)
    all_flags = amb_flags + ep.flags
    base = {"schema": "lineinfo-split/latency-path@1", "resolved": ep.resolved, "warp": warp,
            "warp_selection": ("traced warp %d (of %d traced "
                               "warp%s)" % (warp, n_warps, "" if n_warps == 1 else "s")),
            "warp_active_lanes": warp_active, "trace_join": join_how,
            "trace_meta": {"kernel": fnname, "grid": trace.get("grid"), "block": trace.get("block"),
                           "captured": trace.get("captured")},
            "counts": [{"block": b, "count": ep.counts.get(b, 0), "source": ep.sources.get(b, "?")}
                       for b in sorted(ep.counts)] if ep.resolved else [], "evidence": ep.evidence,
            "flags": all_flags,
            "model": ("single-warp executed-path SM Latency Model: the traced warp's block sequence chained through "
                      "pipemodel.analyze — scoreboard state and the issue clock cross block boundaries, "
                      "loops are unrolled by their traced trip counts"),
            "boundaries": ("single warp: no occupancy/latency hiding unless warps > 1; global-load latency is an "
                           "input; independent-load overlap beyond the compiler's barrier schedule is not modeled; "
                           "a different warp gets a different path")}
    if not ep.resolved:
        base["fallback"] = ("isolated per-block model (blocks[]) — the "
                            "executed path could not be pinned; see flags")
        return base, ["latency-path[%s]: unresolved (%s)" % (fnname, "; ".join(all_flags) or "no flags")]
    by_id = {b["id"]: b for b in flow["blocks"]}
    flow_rw = flow.get("rw") if isinstance(flow.get("rw"), list) and len(flow["rw"]) == len(recs) else [[] for _ in recs]
    flow_regs = list(flow.get("regs") or [])
    flat_recs, flat_rw, visit_spans = [], [], []
    p_cur = 0
    for bid in ep.sequence:
        b = by_id[bid]
        lo_b, hi_b = b["first"], b["last"] + 1
        flat_recs.extend(recs[lo_b:hi_b])
        flat_rw.extend(flow_rw[lo_b:hi_b])
        visit_spans.append((bid, p_cur, p_cur + (hi_b - lo_b)))
        p_cur += (hi_b - lo_b)
    from . import pipemodel
    try:
        pw = model_path(flat_recs, flat_rw, flow_regs, arch, calibration.table,
                        width_deltas=calibration.width_deltas)
    except (pipemodel.TimingUnavailable, FileNotFoundError) as e:
        base["fallback"] = f"pipemodel timing unavailable: {e}"
        return base, [f"latency-path[{fnname}]: pipemodel unavailable ({e})"]
    flat_insns = pw["insns"]
    # the path walk's own flags (ctrl-missing past the 400 rows a visit keeps, say) join the evidence's
    base["flags"] = all_flags + [f for f in pw.get("flags") or [] if f not in all_flags]
    visits, first_seen, prev_end = [], set(), 0
    for bid, p0, p1 in visit_spans:
        v_ins = flat_insns[p0:p1]
        wait_by: Dict[str, int] = {}
        for ti in v_ins:
            if ti["wait_cycles"] > 0 and ti["binding"][0] == "barrier":
                setter = flat_insns[ti["binding"][2]]
                cls = setter["cls"] if setter else "external"
                wait_by[cls] = wait_by.get(cls, 0) + ti["wait_cycles"]
        v_start = prev_end
        v_end = (v_ins[-1]["issue"] + max(1, v_ins[-1]["stall"])) if v_ins else v_start
        prev_end = v_end
        v = {"block": bid, "start": v_start, "end_issue": v_end,
             "pos_base": p0 if v_ins else None, "n": len(v_ins)}
        if wait_by:
            v["wait_by_class"] = wait_by
        if bid not in first_seen and v_ins:
            first_seen.add(bid)
            v["insns"] = [dict(t) for t in v_ins[:400]]
            if len(v_ins) > 400:
                v["insns_capped"] = len(v_ins) - 400
        visits.append(v)
    visit_of_pos = {}
    for vi, (_bid, p0, p1) in enumerate(visit_spans):
        for p in range(p0, p1):
            visit_of_pos[p] = vi
    crit = pw["critical_path"]
    end_issue = pw["end_issue"]
    end_all = pw["end_all"]
    entries, stall_cy, wait_by_class, prev_issue = [], 0, {}, None
    for pos in crit:
        ti = flat_insns[pos]
        vi = visit_of_pos.get(pos, 0)
        delta = (ti["issue"] - prev_issue) if prev_issue is not None else ti["issue"]
        wait, wcls = 0, None
        sb = setter_idx = None
        if ti["binding"][0] == "barrier":
            wait = min(ti["wait_cycles"], delta)
            sb = ti["binding"][1]
            st = flat_insns[ti["binding"][2]]
            wcls = st["cls"] if st else "external"
            setter_idx = st["idx"] if st else None
        stall_cy += delta - wait
        if wait:
            wait_by_class[wcls] = wait_by_class.get(wcls, 0) + wait
        words = [w for w in str(flat_recs[pos].get("sass") or "").split() if not w.startswith("@")][:1]
        entries.append({"pos": pos, "visit": vi, "block": ep.sequence[vi], "idx": ti["idx"],
                        "op": words[0] if words else "?",          # the opcode, never a guard such as @P0
                        "cls": ti["cls"], "issue": ti["issue"], "delta": delta, "wait_cy": wait,
                        "wait_class": wcls, "sb": sb, "setter_idx": setter_idx})
        prev_issue = ti["issue"]
    if prev_issue is not None:
        stall_cy += end_issue - prev_issue
    top = sorted(entries, key=lambda e: -e["delta"])[:48]
    top.sort(key=lambda e: e["pos"])
    iso_sum = sum(isolated[b] * c for b, c in ep.counts.items())
    trunc = {"at_insns": ep.replayed_insns, "of_insns": ep.total_insns, "at_visits": len(ep.sequence),
             "of_visits": ep.total_visits, "replayed_fraction_of_sequence": (
                 ep.replayed_insns / ep.total_insns if ep.total_insns else 0.0)} if ep.truncated else None
    base.update({"sequence": ep.sequence, "truncated": trunc if trunc is not None else False,
                 "total_insns": ep.total_insns, "replayed_insns": ep.replayed_insns,
                 "isolated_sum_end_issue": iso_sum, "visits": visits, "critical_path": {
                     "scope": "prefix" if trunc is not None else "full", "chain_len": len(crit),
                     "span": end_issue, "stall_cy": stall_cy, "wait_by_class": wait_by_class, "top": top}})
    sfx = "_prefix" if trunc is not None else ""
    base.update({"end_issue" + sfx: end_issue, "end_all" + sfx: end_all})
    return base, []


_MANGLED_BASE_RE = re.compile(r"^_Z(\d+)")


def _source_kernel_name(fn: str) -> tuple:
    if not fn.startswith("_Z"):
        return fn, None
    if m := _MANGLED_BASE_RE.match(fn):
        n = int(m.group(1))
        rest = fn[m.end():]
        if 0 < n <= len(rest):
            return rest[:n], None
    return None, ("mangled symbol %r has no plain length-prefixed base name (namespaced/nested kernel) — "
                  "exact trace-kernel matching is impossible, so no trace is used" % fn)


def _validated_trace_for(fn: str, trace_dir: Optional[str],
                         orig_source: str, notes: List[str]) -> Optional[dict]:
    import glob
    if not trace_dir or not os.path.isdir(trace_dir):
        return None
    src_name, why_name = _source_kernel_name(fn)
    if src_name is None:
        notes.append("latency-path[%s]: %s" % (fn, why_name))
        return None
    p = None
    for cand in sorted(glob.glob(os.path.join(trace_dir, "*.trace.json"))):
        if (k := os.path.basename(cand)[:-len(".trace.json")]) == src_name:
            p = cand
        elif k and (k in src_name or src_name in k):
            notes.append("latency-path[%s]: trace %s rejected — kernel name %r != this function's source "
                         "kernel name %r (exact match required; a substring match would ground the wrong "
                         "kernel's path)" % (fn, os.path.basename(cand), k, src_name))
    if p is None:
        return None
    try:
        with open(p) as f:
            t = json.load(f)
    except Exception as e:
        notes.append("latency-path[%s]: unreadable trace %s (%s)" % (fn, os.path.basename(p), e))
        return None
    why = trace_rejection(t, src_name, orig_source)
    if not why and (t.get("symbol") or fn) != fn:
        # instantiations of one template, or an extern "C" kernel beside one, share the source name
        # and take different paths
        why = "it traced another kernel of that name, %s" % t["symbol"]
    if why:
        notes.append("latency-path[%s]: trace %s rejected — %s" % (fn, os.path.basename(p), why))
        return None
    from .trace import normalize_lane_iters
    return normalize_lane_iters(t)


def trace_rejection(t: dict, src_name: str, orig_source: Optional[str]) -> Optional[str]:
    if not isinstance(t, dict):
        return "not a trace document"
    if t.get("kernel") != src_name:
        return ("kernel field %r != this function's source kernel name %r" % (t.get("kernel"), src_name))
    if t.get("deadlock") or t.get("status") not in (0, None):
        return "kernel did not complete cleanly (status %s)" % t.get("status")
    if t.get("overflow") or t.get("cap_reached"):
        return "record capture overflowed — iteration counts incomplete"
    if t.get("source") != orig_source:
        return "stale (trace source differs from the artifact's source)"
    return None


def _path_keys(path: str) -> tuple:
    """Where ``path`` leads and how it is spelled. A path this process's read jail hides
    (toolbox.visible_path is None) leads nowhere it can see, so it has only its spelling, as a
    missing file's realpath is its spelling."""
    spelled = os.path.normpath(os.path.abspath(path))
    real = toolbox.visible_path(path)
    return (spelled if real is None else real, spelled)


def project_path_index(roots, files) -> Dict[str, str]:
    return {k: f["path"] for root in roots if root for f in files
            for k in _path_keys(os.path.join(root, f["path"]))}


def project_file_label(path: str, index: Dict[str, str]) -> Optional[str]:
    return next((lab for k in _path_keys(path) if (lab := index.get(k)) is not None), None)


class LibraryPolicy(NamedTuple):
    """A serve's rule for a build's library frames and sources (library_sources.py).

    ``deps()``: the real paths the build's dependency scan read, or None when it cannot say.
    ``depth``: the workspace's "library frames" setting. Off, a row keeps only the frames in the
    person's own files and the build lists no library source."""
    deps: Optional[object] = None
    depth: bool = True


def depth_mark(policy: Optional[LibraryPolicy]) -> dict:
    """An artifact built with depth off says so (``library_depth: false``), so a reader can tell
    "no library frames were kept" from "this kernel has none". A build with depth on carries no
    mark, and its bytes are what they always were."""
    return {"library_depth": False} if policy is not None and not policy.depth else {}


def drop_library_frames(policy: Optional[LibraryPolicy], listings, project_bases: set) -> None:
    """With ``policy.depth`` off, leave no library location in any row, in place. A row's chain is
    cut down to its frames in the project's own files. A row whose own file is not one of them
    (lineinfo_mode "deepest", or a kernel defined in a header) moves to its deepest frame in them,
    and with none it has no file and no line, as a row without line info has none."""
    if policy is None or policy.depth:
        return
    for by_function in listings:
        for insns in by_function.values():
            for i in insns:
                chain = getattr(i, "chain", None) or ()
                kept = [frame for frame in chain if frame[0] in project_bases]
                if i.file is not None and i.file not in project_bases:
                    i.file, i.line = next(((f, l) for f, l in kept if l is not None), (None, None))
                if chain:
                    i.chain = kept if len(kept) > 1 else None
                if getattr(i, "deep_file", None) is not None and i.deep_file not in project_bases:
                    i.deep_file = i.deep_line = None


# why a cited file outside what the build may read is left out (_collect_library_files)
OUTSIDE_EMBED_ROOTS = "outside what this build may read; source not embedded"
# why a cited file the build's dependency scan did not read is left out: a #line can cite any file
NOT_A_DEPENDENCY = "not read by this build's compile; source not embedded"


def _collect_library_files(sbf: Dict[str, list], path_map: Dict[str, set], project_bases: set, max_files: int,
                           max_bytes: int, project_paths: Optional[Dict[str, str]] = None,
                           embed_roots: Optional[List[str]] = None,
                           library_policy: Optional[LibraryPolicy] = None):
    """The files outside the project that the SASS's line table cites, as ``(library_files,
    library_files_index, notes)``. The index is the build's library sources: one entry per file a
    row or any frame of a row's inlining chain names, with the rows it carries (``insn_count``),
    the rows whose chain passes through it (``rows``), the library root it is under (``root``,
    library_sources.py) and its size and sha256.

    A serve passes ``embed_roots`` and a ``library_policy``, and then no text is embedded: an entry
    that can be read says ``readable``, and the page asks for one header when a person opens it.
    The policy's ``deps()`` is the real paths the build's dependency scan read, or None when it
    cannot say. A cited file outside it is not a source of this build, and when the scan cannot
    say, no cited file is. That list alone does not bound a ``#line``, which can cite any path and
    which the scan then lists too. What bounds it is that a readable entry is a file under a
    library root, a directory of headers this server's compiles search (library_sources.roots),
    and that a serve opens, sizes and hashes no other cited file. A policy with ``depth`` off lists
    nothing."""
    if library_policy is not None and not library_policy.depth:
        return [], [], []
    source_deps = library_policy.deps if library_policy is not None else None
    # rows share a few chains (1,839 in 28,431 rows of a CuTe kernel), so each distinct one is walked once
    rows_by = Counter((i.file, tuple(i.chain) if getattr(i, "chain", None) else ())
                      for fn_insns in sbf.values() for i in fn_insns if i.label is None)
    counts, reach = Counter(), Counter()
    for (file, chain), n in rows_by.items():
        if file:
            counts[file] += n
        for f in {f for f, _l in chain} | ({file} if file else set()):
            reach[f] += n
    label_of = library_sources.labeller()
    embed_text = embed_roots is None
    read_by_build: Optional[set] = None

    def a_dependency(real: Optional[str]) -> bool:
        nonlocal read_by_build
        if source_deps is None:
            return embed_roots is None       # a serve with no scan to ask lists nothing
        if read_by_build is None:
            read_by_build = source_deps() or set()
        return real in read_by_build
    # one header cited under two spellings (a link and its target) is one candidate, not two
    table = {k: set({_path_keys(p)[0]: p for p in sorted(ps, reverse=True)}.values())
             for k, ps in path_map.items()}
    proj_paths = dict(project_paths or {})
    for _k, _v in list(proj_paths.items()):
        for _kk in _path_keys(_k):
            proj_paths.setdefault(_kk, _v)
    proj_by_base = {os.path.basename(k): v for k, v in proj_paths.items()}

    # Every path here comes from the kernel's line table, which a #line can point at any file. A serve
    # passes ``embed_roots``, the directories of headers a compile reads and the kernel's own tree
    # (serve/recompile_prepare._embed_roots), and a file whose real path lies outside them is never
    # opened, sized or hashed, sandbox or not. The CLI passes None and reads what its user's
    # own build cites.
    roots = None if embed_roots is None else [os.path.realpath(r) for r in embed_roots]
    seen: dict = {}
    # a serve hashes no more than it would embed, so a #line naming many big files under the roots
    # costs a stat each, not a read
    hash_cap = 32 * 1024 * 1024 if roots is None else max_bytes

    def _under(real: str) -> bool:
        return roots is None or any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in roots)

    def _inside(path: str) -> Optional[str]:
        """``path``'s real path when this build may read it, else None."""
        real = toolbox.visible_path(path, seen)
        return real if real is not None and _under(real) else None

    def _open(path: str) -> Tuple[int, int]:
        """A descriptor on ``path`` and its size. The path is checked against the roots before the open,
        so nothing outside them is touched, and the opened file is checked again, so a link swapped in
        between cannot carry the read outside them. Only a regular file opens (never blocks on a FIFO)."""
        real = _inside(path)
        if real is None:
            raise OSError(f"{path}: {OUTSIDE_EMBED_ROOTS}")
        fd = os.open(real, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            if roots is not None and not _under(os.readlink(f"/proc/self/fd/{fd}")):
                raise OSError(f"{path}: {OUTSIDE_EMBED_ROOTS}")
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"{path}: not a regular file")
        except BaseException:
            os.close(fd)
            raise
        return fd, st.st_size

    def _size(path: str) -> int:
        fd, n = _open(path)
        os.close(fd)
        return n

    def _read(path: str, cap: int) -> bytes:
        """At most ``cap`` bytes; a file that grew past it since it was sized raises, rather than be
        read whole."""
        fd, _ = _open(path)
        with os.fdopen(fd, "rb") as fh:
            data = fh.read(cap + 1)
        if len(data) > cap:
            raise OSError(f"{path}: grew past {cap} bytes while it was read")
        return data

    def _exists(path: str) -> bool:
        real = _inside(path)
        return real is not None and os.path.exists(real)

    def _content_desc(path: str) -> dict:
        try:
            fd, n = _open(path)
            if n > hash_cap:
                os.close(fd)
                return {"bytes": n, "sha256": None}
            with os.fdopen(fd, "rb") as fh:
                data = fh.read(hash_cap + 1)
            if len(data) > hash_cap:
                return {"bytes": n, "sha256": None}
            return {"bytes": n, "sha256": hashlib.sha256(data).hexdigest()[:16],
                    "full": hashlib.sha256(data).hexdigest()}
        except OSError:
            return {"bytes": None, "sha256": None}
    library_files, index, notes, budget, n_size_skipped = [], [], [], max_bytes, 0
    # by the rows whose chain reaches the file, then by name, so two builds of one source agree
    for base, _n in sorted(reach.items(), key=lambda kv: (-kv[1], kv[0])):
        if base in project_bases:
            continue
        cnt = counts.get(base, 0)
        fulls = sorted(table.get(base, set()))
        entry, reason = {"path": base, "insn_count": cnt, "rows": reach[base], "embedded": False}, None
        hit = label_of(fulls[0]) if len(fulls) == 1 else None
        if hit is not None:
            entry["root"] = hit[0]
        if len(fulls) > 1:
            entry["candidates"] = [{k: v for k, v in _content_desc(p).items() if k != "full"} for p in fulls]
            reason = ("basename maps to %d source paths (ambiguous); source not embedded" % len(fulls))
        elif not fulls:
            reason = "no full path in the SASS line table; source not embedded"
        elif roots is not None and _inside(fulls[0]) is None:
            reason = OUTSIDE_EMBED_ROOTS
        elif not _exists(fulls[0]):
            reason = "resolved path not found on disk"
        elif not a_dependency(_inside(fulls[0])):
            reason = NOT_A_DEPENDENCY
        elif not embed_text:
            desc = _content_desc(fulls[0])
            if hit is None:
                reason = "not a library header; source not embedded"
            elif desc["bytes"] is None or desc.get("full") is None:
                reason = ("file exceeds size cap (%s bytes); source not read or embedded" % desc["bytes"]
                          if desc["bytes"] is not None else "unreadable")
            else:
                entry.update(readable=True, bytes=desc["bytes"], sha256=desc["full"])
        elif cnt == 0:
            # the CLI embeds the headers that carry rows, as it always has; a serve lists every
            # header a chain reaches and hands the page one when a person opens it
            reason = "reached only through an inlining chain; source not embedded"
        elif len(library_files) >= max_files:
            reason = "file-count cap (%d) reached" % max_files
        else:
            try:
                fsize = _size(fulls[0])
            except OSError as e:
                reason, fsize = "unreadable: %s" % e, None
            if fsize is None:
                pass
            elif fsize > max_bytes:
                n_size_skipped += 1
                reason = ("file exceeds size cap (%d bytes); source not read or embedded" % fsize)
            elif fsize > budget:
                n_size_skipped += 1
                reason = ("size cap: %d bytes would exceed the %d-byte budget (%d left); source not read or "
                          "embedded" % (fsize, max_bytes, budget))
            else:
                try:
                    # decoded as open(..., "r", errors="replace") would, newlines included
                    data = io.TextIOWrapper(io.BytesIO(_read(fulls[0], max_bytes)), errors="replace").read()
                except Exception as e:
                    reason = "unreadable: %s" % e
                else:
                    if (nbytes := len(data.encode("utf-8", "replace"))) <= budget:
                        budget -= nbytes
                        entry["embedded"] = True
                        library_files.append({"path": base, "source": data, "insn_count": cnt})
                    else:
                        n_size_skipped += 1
                        reason = ("size cap: %d bytes would exceed the %d-byte budget (%d left); source not "
                                  "embedded" % (nbytes, max_bytes, budget))
        if not entry["embedded"] and not entry.get("readable"):
            entry["skip_reason"] = reason
            # A serve hashes only a header it lists as readable: a #line can cite any file under what
            # the build may read, and a hash of one would confirm a guess at its bytes.
            if embed_text and len(fulls) == 1 and _exists(fulls[0]):
                entry["source_sha256"] = _content_desc(fulls[0])["sha256"]
        index.append(entry)
    for base in sorted(project_bases):
        if base not in proj_by_base:
            continue
        lib_paths = sorted(p for p in table.get(base, set()) if project_file_label(p, proj_paths) is None)
        if not lib_paths:
            continue
        lib_descs = [{k: v for k, v in _content_desc(p).items() if k != "full"} for p in lib_paths]
        index.append({"path": base, "insn_count": counts.get(base, 0), "embedded": False,
                      "candidates": lib_descs,
                      "skip_reason": ("basename collides with project file %s; library source not embedded "
                                      "and its insns are not part-linked (a basename cannot disambiguate "
                                      "project from library)" % proj_by_base[base])})
        notes.append("library/project basename collision %s: the SASS line table attributes this basename to "
                     "%d library file(s) (sha %s) AND project file %s; source left un-embedded and un-linked "
                     "to avoid a wrong "
                     "pick" % (base, len(lib_descs), [d["sha256"] for d in lib_descs], proj_by_base[base]))
    if index:
        notes.append("library attribution: %d non-project source file(s) carry SASS (%d insns); %d embedded "
                     "in library_files (%d bytes), %d not embedded (see library_files_index[].skip_reason)%s"
                     % (len(index), sum(e["insn_count"] for e in index), len(library_files),
                        max_bytes - budget, len(index) - len(library_files),
                        "; %d skipped for the %d-byte size cap" % (n_size_skipped, max_bytes)
                        if n_size_skipped else ""))
    collisions = {b: [_content_desc(p)["sha256"] for p in sorted(ps)]
                  for b, ps in table.items() if len(ps) > 1 and b in reach}
    if collisions:
        notes.append("library basename collision(s) %s: the SASS line table attributes these instructions to "
                     ">1 file of the same basename, which a basename-only attribution cannot disambiguate; "
                     "source left un-embedded to avoid a wrong pick" % collisions)
    return library_files, index, notes


def _attribution_stats(insns_json: List[dict], project_bases: set, unlinkable_bases: frozenset = frozenset(),
                       origin_lines: Optional[Dict[int, tuple]] = None, by_path: bool = False,
                       unknown_bases: frozenset = frozenset()) -> dict:
    base_of = (lambda f: f) if by_path else os.path.basename
    st = {"insns": 0, "part_mapped": 0, "line_only_library": 0, "line_only_project": 0,
          "line_only_ambiguous": 0, "none": 0, "line_is_none": 0, "line_disagrees_with_origin": 0}
    for i in insns_json:
        if "label" in i:
            continue
        st["insns"] += 1
        line = i.get("line")
        if line is None:
            st["line_is_none"] += 1
        if origin_lines and (want := origin_lines.get(i.get("addr"))) is not None:
            wf, wl = want
            got_b, want_b = (base_of(i["file"]) if i.get("file") else None), (base_of(wf) if wf else None)
            if line != wl or got_b != want_b:
                st["line_disagrees_with_origin"] += 1
        if i.get("part") is not None and line is not None:
            st["part_mapped"] += 1
        elif line is None:
            st["none"] += 1
        else:
            f = i.get("file")
            b = base_of(f) if f else None
            if b is not None and b in unlinkable_bases:
                st["line_only_ambiguous"] += 1
                if b in unknown_bases:          # a file whose line numbers are unknown, named apart
                    st["line_unknown"] = st.get("line_unknown", 0) + 1
            elif b is not None and b in project_bases:
                st["line_only_project"] += 1
            else:
                st["line_only_library"] += 1
    return st


def _attribution_note(fn: str, st: dict, verbatim: bool = False) -> Optional[str]:
    """The note on a function whose SASS is not all linked to a part. ``verbatim``: the build's parts are its
    statements (verify "off"), so the note says statement where a line-split build's says sub-expression."""
    covered, n = st["part_mapped"], st["insns"]
    if not n or covered >= n:
        return None
    unit = "statement" if verbatim else "sub-expression"
    unknown = st.get("line_unknown", 0)
    amb = st.get("line_only_ambiguous", 0) - unknown
    buckets = ["%d library-header (source in library_files)" % st["line_only_library"],
               "%d project prologue/epilogue/control-flow line (no %s)" % (st["line_only_project"], unit)]
    if amb:
        buckets.append("%d on a project/library-colliding basename "
                       "(which file is unknowable from the line table)" % amb)
    if unknown:
        buckets.append("%d in a file whose line numbers are unknown "
                       "(the line numbers note names the #line)" % unknown)
    buckets.append("%d without a source line" % st["none"])
    note = ("attribution[%s]: %d/%d SASS insns linked to a source %s (part); %d unlinked = "
            "%s" % (fn, covered, n, unit, n - covered, ", ".join(buckets)))
    if st["line_only_library"] / n > 0.10:
        note += ("; >10%% of this function's SASS (%d insns) is library-header code — the embedded "
                 "library_files carry that source" % st["line_only_library"])
    return note


#: the directories of an absolute path in a note, which the fingerprint leaves out
_DIRS_RE = re.compile(r"(?<!\S)/[^\s:;,'\"()]*/")


class _LatencyCalibration(NamedTuple):
    table: Mapping[str, latency.LatencyClass]
    notes: tuple
    source: str
    cache_levels_json: str
    fingerprint: str
    width_deltas: Mapping[int, int]


def _latency_calibration(arch, cal_dir=None):
    notes = []
    table = latency.calibrated_class_table(arch, cal_dir, notes=notes) \
        if arch else latency.default_class_table()
    cal_path = latency.calibration_path(arch, cal_dir) if arch else None
    used_cal = bool(cal_path and os.path.exists(cal_path))
    used_sil, _where = latency.silicon_available(arch=arch) if arch else (False, "")
    used_dc = bool(not used_sil and latency.datacenter_arch(arch))
    used_pb = bool(not used_sil and latency.preblackwell_arch(arch))
    source = (("measured calibration %s over %s (Stage-1 seed echoes do not shadow silicon-measured base "
               "entries; still-unmeasured classes keep their labeled "
               "estimates)" % (cal_path, "sass_isa silicon-derived seed" if used_sil
                               else "the B200/B300 datacenter seed" if used_dc
                               else "the L4/H100 own-arch seed" if used_pb else "the literal seed"))
              if used_cal
              else ("sass_isa silicon-derived seed table (no Stage-1 calibration file for this arch; "
                    "unmeasured classes keep their labeled estimates)" if used_sil
                    else "B200/B300 datacenter seed table (timing law + B200/B300 records, ruling A37; no "
                         "Stage-1 calibration file for this arch; unmeasured classes keep their labeled "
                         "estimates)" if used_dc
                    else "L4/H100 own-arch seed table (E0558, the L4 LDS Stage-1 run, the H100 fp64 class; "
                         "no Stage-1 calibration file for this arch; every other class is a labeled estimate)"
                    if used_pb else "uncalibrated seed table (no calibration file for this arch)"))
    cache_levels = json.dumps(latency.cache_level_options(table, arch=arch, cal_dir=cal_dir))
    _cat, catalog_ident = latency.pipe_catalog(arch)
    if _cat is None:
        notes.append("%s: compute ops (ALU/FMA/FP64/SFU/tensor) replay as unknown" % catalog_ident)
    # Contents, never paths: a patch's version id carries the fingerprint (serve/edit.py), so two
    # checkouts of the same data must agree on it. The source words follow from the flags, and a
    # note keeps its words with each path cut to its last component.
    cal_sha = None
    if used_cal:
        with open(cal_path, "rb") as f:
            cal_sha = hashlib.sha256(f.read()).hexdigest()
    widths, law = {}, None
    if arch:
        from rsi_core.arches import canonical_arch
        from .pipemodel import law_digest, timing
        T = timing()
        canon = canonical_arch(arch, alias=True)
        snapshot = T.law()
        law = law_digest()               # the stored walk times every row by the law, its default load included
        release = (snapshot["archs"].get(canon) or {}).get("release") or {}
        values = release.get("values") or {}
        for form in values:
            if form.split(".")[0] == "LDG":
                widths[T.load_width(form)] = T.load_width_delta(canon, form, path=snapshot)
    identity = (cal_sha, used_sil, used_dc, used_pb, cache_levels, sorted(widths.items()), law,
                catalog_ident.rpartition(" sha256:")[2] if _cat is not None else None,
                tuple(_DIRS_RE.sub("", n) for n in notes),
                sorted((name, dataclasses.astuple(value)) for name, value in table.items()))
    return _LatencyCalibration(MappingProxyType(dict(table)), tuple(notes), source,
        cache_levels, hashlib.sha256(repr(identity).encode()).hexdigest(), MappingProxyType(widths))
