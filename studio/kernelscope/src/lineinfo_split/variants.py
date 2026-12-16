"""Alternative compilations: named variants of a kernel (a source transform plus a flag
delta) built through ``pipeline.build_artifact`` and aligned against the base build with
``match.match_artifacts``.

A variant differs from the base by design; the only identity claimed is within each variant:
split(variant) is SASS-identical to unsplit(variant) under its own flags (``artifact["verified"]``).
``VARIANTS``: ``nounroll`` (``#pragma unroll 1`` before every main-file device loop), ``o2``
(ptxas -O2), ``fastmath`` and ``maxrreg64``. Flags ride ``NVCC_APPEND_FLAGS`` around that build
only, reaching the verification compiles too; :func:`probe_nvcc_append_flags` proves nvcc honours
it first. Pragmas go in as their own lines, applied bottom-up, so original lines keep their
order; no ``#line`` games (``LoopSite.line`` original, ``out_line`` in the variant).
"""
from __future__ import annotations

import contextlib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from rsi_core.mathmode import with_default_math

import clang.cindex as C

from . import clang_setup, cuda_shim, nvtools, source_text
from .clang_setup import get_index
from .splitter import FUNC_KINDS, is_device_fn, safe_kind


class VariantError(RuntimeError):
    """A variant that cannot be built honestly (unknown name, unprovable flags, failed transform)."""



@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    transform: str = ""                 # "" = identity source; "nounroll"
    nvcc_extra: Tuple[str, ...] = ()    # appended to every nvcc call via NVCC_APPEND_FLAGS
    opt_ptxas: Optional[str] = None     # appended "-Xptxas <level>" (ptxas is last-wins on -O),
                                        # so verification compiles run at the same level

    @property
    def applied_flags(self) -> Tuple[str, ...]:
        """The effective NVCC_APPEND_FLAGS delta. ``opt_ptxas`` rides it too because ptxas takes
        the last ``-O``, so the invariant is proven at the variant's real device level (nvcc's
        positional ``-O`` is host-only: measured)."""
        extra = tuple(self.nvcc_extra)
        if self.opt_ptxas:
            extra += ("-Xptxas", self.opt_ptxas)
        return extra


VARIANTS: Dict[str, Variant] = {
    "nounroll": Variant(
        "nounroll",
        "#pragma unroll 1 before every device loop in the main file "
        "(prevents loop unrolling)",
        transform="nounroll"),
    "o2": Variant(
        "o2",
        "device codegen at ptxas -O2 (appended -Xptxas -O2, last-wins; "
        "nvcc host opt unchanged)",
        opt_ptxas="-O2"),
    "fastmath": Variant(
        "fastmath",
        "--use_fast_math (fast div/sqrt/sin..., FTZ, contraction)",
        nvcc_extra=("--use_fast_math",)),
    "maxrreg64": Variant(
        "maxrreg64",
        "-maxrregcount=64 (cap registers per thread at 64)",
        nvcc_extra=("-maxrregcount=64",)),
}


def get_variant(name: str) -> Variant:
    v = VARIANTS.get(name)
    if v is None:
        raise VariantError("unknown variant %r; available: %s"
                           % (name, ", ".join(sorted(VARIANTS))))
    return v


# nounroll: #pragma unroll 1 injection via libclang loop extents.
PRAGMA_TEXT = "#pragma unroll 1"

_LOOP_KINDS = {"FOR_STMT": "for", "CXX_FOR_RANGE_STMT": "for",
               "WHILE_STMT": "while", "DO_STMT": "do"}
_LOOP_KEYWORDS = ("for", "while", "do")
_PRAGMA_LINE_RE = re.compile(r"^\s*#\s*pragma\b")
_UNROLL_PRAGMA_RE = re.compile(r"^\s*#\s*pragma\s+unroll\b")


@dataclass
class LoopSite:
    line: int                    # 1-based line of the loop keyword (ORIGINAL src)
    col: int                     # 1-based column of the loop keyword
    kind: str                    # "for" | "while" | "do"
    func: str                    # enclosing function spelling
    action: str                  # "inject" | "skip"
    reason: Optional[str] = None  # set when action == "skip"
    out_line: Optional[int] = None  # loop keyword's line in the VARIANT source

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class InjectResult:
    text: str                    # the transformed source
    injected: List[LoopSite] = field(default_factory=list)
    skipped: List[LoopSite] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.injected)


def _strip_comments(lines: List[str]) -> List[str]:
    """Lines with ``//`` and ``/* */`` comments removed (block state carried), deciding which
    lines between a pragma and its loop are code-free. Quote-naive: the worst outcome is a
    recorded skip, never a wrong injection."""
    out: List[str] = []
    in_block = False
    for l in lines:
        res: List[str] = []
        i = 0
        n = len(l)
        while i < n:
            if in_block:
                k = l.find("*/", i)
                if k < 0:
                    i = n
                else:
                    in_block = False
                    i = k + 2
            else:
                b = l.find("/*", i)
                s = l.find("//", i)
                if s >= 0 and (b < 0 or s < b):
                    res.append(l[i:s])
                    i = n
                elif b >= 0:
                    res.append(l[i:b])
                    in_block = True
                    i = b + 2
                else:
                    res.append(l[i:])
                    i = n
        out.append("".join(res))
    return out


def _has_unroll_pragma_above(stripped: List[str], loop_line: int) -> bool:
    """An unroll pragma already governs the loop: scanning up over code-free and other
    ``#pragma`` lines (which stack), any ``#pragma unroll`` spelling; real code ends the scan."""
    j = loop_line - 2                                   # line above, 0-based
    while j >= 0:
        code = stripped[j].strip()
        if code == "":
            j -= 1
            continue
        if _PRAGMA_LINE_RE.match(code):
            if _UNROLL_PRAGMA_RE.match(code):
                return True
            j -= 1
            continue
        return False
    return False


def _iter_device_loops(tu, main_path: str):
    """``(loop_cursor, kind, func, in_main)`` for every loop in a __global__/__device__
    definition; a macro-expanded or header loop has ``in_main`` False and is left alone."""
    main_abs = os.path.realpath(main_path)

    def in_main_file(loc) -> bool:
        try:
            return (loc.file is not None
                    and os.path.realpath(loc.file.name) == main_abs)
        except Exception:
            return False

    seen_funcs = set()
    for cur in tu.cursor.walk_preorder():
        if not (safe_kind(cur) in FUNC_KINDS and cur.is_definition()
                and is_device_fn(cur)):
            continue
        key = (cur.extent.start.offset, cur.extent.end.offset,
               getattr(getattr(cur.location, "file", None), "name", None))
        if key in seen_funcs:                # template pattern vs instantiation
            continue
        seen_funcs.add(key)
        fname = cur.spelling or "<fn>"
        seen_loops = set()
        for node in cur.walk_preorder():
            k = safe_kind(node)
            if k not in _LOOP_KINDS:
                continue
            lk = (node.extent.start.offset, node.extent.end.offset)
            if lk in seen_loops:
                continue
            seen_loops.add(lk)
            yield node, _LOOP_KINDS[k], fname, in_main_file(node.extent.start)


def inject_unroll_pragmas(path: str, src_text: Optional[str] = None,
                          arch: int = 890, parse_mode: str = "auto",
                          extra_includes: Optional[List[str]] = None,
                          pragma: str = PRAGMA_TEXT) -> InjectResult:
    """Insert ``#pragma unroll 1`` before every loop of the main file's device functions,
    skipping loops already under a ``#pragma unroll`` (idempotent), loops sharing their line
    with other code, macro-expanded loops, and header or host loops (counted in ``notes``).
    Every decision is recorded in ``injected``, ``skipped`` or ``notes``."""
    if src_text is None:
        with open(path, "rb") as f:
            src = f.read()
    else:
        src = src_text.encode("utf-8")
    mode = clang_setup.resolve_parse_mode(parse_mode)
    index = get_index()
    if mode == "cuda":
        args = clang_setup.cuda_clang_args(arch, extra_includes)
    else:
        args = cuda_shim.clang_args(extra_includes, arch)
    tu, _stand_ins = clang_setup.parse_with_missing_header_stand_ins(
        index, path, args, [(path, src)],
        C.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD)

    # a source that is not UTF-8 is refused by name, never written and compiled as replaced text
    res = InjectResult(text=source_text.utf8_text(src, path))
    main_abs = os.path.realpath(path)
    n_errs = sum(1 for d in tu.diagnostics
                 if d.severity >= C.Diagnostic.Error
                 and d.location.file is not None
                 and os.path.realpath(d.location.file.name) == main_abs)
    if n_errs:
        res.notes.append("%d parse error(s) in the source; loops inside "
                         "erroneous regions may be missed" % n_errs)

    lines = res.text.split("\n")
    stripped = _strip_comments(lines)
    other_file_loops: Dict[str, int] = {}
    targeted: set = set()
    for node, kind, fname, in_main in _iter_device_loops(tu, path):
        loc = node.extent.start
        if not in_main:
            base = os.path.basename(loc.file.name) if loc.file else "<unknown>"
            other_file_loops[base] = other_file_loops.get(base, 0) + 1
            continue
        line, col = loc.line, loc.column
        site = LoopSite(line=line, col=col, kind=kind, func=fname,
                        action="skip")
        if not (1 <= line <= len(lines)):
            site.reason = "reported line outside the source"
            res.skipped.append(site)
            continue
        ltext = lines[line - 1]
        at = ltext[col - 1:]
        if not any(at.startswith(w) for w in _LOOP_KEYWORDS):
            site.reason = ("no loop keyword at the reported location "
                           "(macro-expanded loop?); not transformed")
            res.skipped.append(site)
            continue
        if ltext[:col - 1].strip():
            site.reason = ("loop shares its line with other code; a pragma "
                           "before this line would not immediately precede "
                           "the loop — skipped (conservative)")
            res.skipped.append(site)
            continue
        if line in targeted:
            site.reason = "another loop on the same line already targeted"
            res.skipped.append(site)
            continue
        if _has_unroll_pragma_above(stripped, line):
            site.reason = "an unroll pragma already governs this loop"
            res.skipped.append(site)
            continue
        site.action = "inject"
        site.reason = None
        targeted.add(line)
        res.injected.append(site)

    for site in sorted(res.injected, key=lambda s: -s.line):
        indent = re.match(r"[ \t]*", lines[site.line - 1]).group(0)
        lines.insert(site.line - 1, indent + pragma)
    inj_lines = sorted(s.line for s in res.injected)
    for group in (res.injected, res.skipped):
        for site in group:
            site.out_line = site.line + sum(1 for l in inj_lines
                                            if l <= site.line)
    res.text = "\n".join(lines)
    res.injected.sort(key=lambda s: s.line)
    res.skipped.sort(key=lambda s: s.line)
    for base, n in sorted(other_file_loops.items()):
        res.notes.append("%d device loop(s) in %s not transformed (V1 "
                         "transforms the main file only)" % (n, base))
    if not res.injected and not res.skipped and not other_file_loops:
        res.notes.append("no loops found in device functions")
    return res


# Flag plumbing: NVCC_APPEND_FLAGS, probed, never assumed.
_probe_results: Dict[str, bool] = {}


def probe_nvcc_append_flags(arch: str = "sm_89") -> bool:
    """Prove nvcc honours ``NVCC_APPEND_FLAGS`` at ``arch``: a control compile must succeed
    (else :class:`VariantError`: the arch may be unsupported) and the same compile with a bogus
    appended flag must fail (``--version`` ignores appended flags). Cached per arch."""
    if arch in _probe_results:
        return _probe_results[arch]
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="lis_vprobe_")
    try:
        src = os.path.join(tmp, "probe.cu")
        with open(src, "w") as f:
            f.write("__global__ void _lis_probe() {}\n")
        ctrl = nvtools.compile_cubin(src, os.path.join(tmp, "probe0.cubin"),
                                     arch=arch, lineinfo=False)
        if ctrl.returncode != 0:
            raise VariantError(
                "NVCC_APPEND_FLAGS probe: the CONTROL compile (no appended flag, "
                "arch %s) failed, so a bogus-flag failure would prove nothing — "
                "cannot establish flag plumbing: %s"
                % (arch, (ctrl.stderr or "").strip()[-500:]))
        with nvcc_append_flags(("--lineinfo-split-bogus-probe-flag",)):
            r = nvtools.compile_cubin(src, os.path.join(tmp, "probe.cubin"),
                                      arch=arch, lineinfo=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _probe_results[arch] = r.returncode != 0
    return _probe_results[arch]


@contextlib.contextmanager
def nvcc_append_flags(flags: Tuple[str, ...]) -> Iterator[None]:
    """Append ``flags`` to every nvcc call for the block, preserving any existing value."""
    if not flags:
        yield
        return
    key = "NVCC_APPEND_FLAGS"
    old = os.environ.get(key)
    os.environ[key] = ((old + " ") if old else "") + " ".join(flags)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old



def variant_kernel_name(src_path: str, vname: str) -> str:
    return "%s__%s" % (os.path.splitext(os.path.basename(src_path))[0], vname)


@dataclass
class VariantBuild:
    variant: str
    base_source: str             # the original source path
    src_path: str                # the variant source file written under workdir
    kernel: str                  # artifact kernel name (<base>__<variant>)
    artifact: dict               # lineinfo-split/artifact@1 of the variant
    transform: Optional[InjectResult]   # nounroll record; None for flag variants
    notes: List[str] = field(default_factory=list)


def build_variant(src_path: str, vname: str, arch: str = "sm_89",
                  workdir: str = os.path.join("work", "variants"),
                  parse_mode: str = "auto",
                  mirror_files: Optional[List[dict]] = None,
                  base_flags: Optional[List[str]] = None) -> VariantBuild:
    """Write ``<workdir>/<vname>/<kernel>__<vname>.cu`` (flag-only variants copy verbatim; the
    filename gives the ``<kernel>__<variant>`` identity) and build its artifact under the flag
    delta. ``mirror_files`` (the base's ``files``) mirrors project headers so the variant's
    ``files[]`` matches the base's in length and order, which match._file_correspondence needs.

    Two recorded proofs: the invariant (``artifact["verified"]``), and relocation purity
    (``artifact["variant"]["relocation_check"]``): a verbatim copy at the variant location,
    compiled at base flags, must match the base, since ``__FILE__`` and the like could change
    SASS from the move alone. ``base_flags`` are the base build's nvcc flags (None: the
    fast-math default every build takes); the variant's delta is appended to them."""
    from .pipeline import build_artifact   # deferred: heavy import chain
    v = get_variant(vname)
    base = with_default_math(None) if base_flags is None else list(base_flags)
    notes: List[str] = ["variant %s: %s" % (v.name, v.description)]
    if v.nvcc_extra and all(f in base for f in v.nvcc_extra):
        notes.append("the base already builds with %s: this variant's flags add nothing (pass "
                     "--no-fast-math for an IEEE base)" % " ".join(v.nvcc_extra))
    with open(src_path, "r") as f:
        base_text = f.read()

    arch_num = int("".join(c for c in arch if c.isdigit()) or "89") * 10
    orig_dir = os.path.dirname(os.path.abspath(src_path))
    transform: Optional[InjectResult] = None
    if v.transform == "nounroll":
        transform = inject_unroll_pragmas(src_path, arch=arch_num,
                                          parse_mode=parse_mode,
                                          extra_includes=[orig_dir])
        text = transform.text
        notes += transform.notes
        notes.append("nounroll: %d pragma(s) injected, %d loop(s) skipped"
                     % (len(transform.injected), len(transform.skipped)))
        for s in transform.skipped:
            notes.append("nounroll: line %d (%s in %s) skipped — %s"
                         % (s.line, s.kind, s.func, s.reason))
    elif v.transform:
        raise VariantError("variant %r names unknown transform %r"
                           % (v.name, v.transform))
    else:
        text = base_text

    flags = v.applied_flags
    if flags:
        if not nvtools.have_toolchain():
            raise VariantError("variant %r needs the CUDA toolchain for its "
                               "flag delta %s" % (v.name, list(flags)))
        if not probe_nvcc_append_flags(arch):
            raise VariantError(
                "this nvcc does not honor NVCC_APPEND_FLAGS (probe compile "
                "with a bogus appended flag succeeded), so the flag delta %s "
                "of variant %r cannot be applied provably — refusing rather "
                "than silently rebuilding the base" % (list(flags), v.name))
        notes.append("flags %s applied to every nvcc call (including the "
                     "split-identity verification compiles) via "
                     "NVCC_APPEND_FLAGS (support probed at %s)"
                     % (list(flags), arch))

    vdir = os.path.join(workdir, v.name)
    os.makedirs(vdir, exist_ok=True)
    kernel = variant_kernel_name(src_path, v.name)
    ext = os.path.splitext(src_path)[1]
    vsrc = os.path.join(vdir, kernel + ext)
    with open(vsrc, "w") as f:
        f.write(text)

    # mirror the base's header closure so quoted includes resolve to byte-identical copies
    mirrored: List[str] = []
    for fentry in (mirror_files or [])[1:]:
        rel = fentry.get("path") or ""
        norm = os.path.normpath(rel)
        if not rel or os.path.isabs(norm) or norm.split(os.sep)[0] == "..":
            notes.append("mirror skipped for unsafe project path %r" % rel)
            continue
        dst = os.path.join(vdir, norm)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(dst, "w") as fh:
            fh.write(fentry.get("orig_source") or "")
        mirrored.append(norm)
    if mirrored:
        notes.append("mirrored %d project file(s) from the base closure into "
                     "the variant tree (%s) so file/part correspondence holds"
                     % (len(mirrored), ", ".join(mirrored)))
    elif mirror_files is None:
        notes.append("no base closure supplied: project headers resolve via "
                     "-I <original dir> and are attribution-only in this "
                     "variant (multi-file part correspondence degraded)")

    # prove the move inert at base flags before attributing any diff to the variant
    relocation: dict = {"identical": None,
                        "note": "toolchain unavailable; relocation not checked"}
    if nvtools.have_toolchain():
        from .verify import verify_equivalence
        pcopy = os.path.join(vdir, kernel + ".purity" + ext)
        with open(pcopy, "w") as f:
            f.write(base_text)
        # the base flags as a build's command lines have them, each comma list one option per path, before the
        # check's own folder joins them (build_artifact splits its own below and records the base as given)
        own = nvtools.split_search_lists(base)
        prep = verify_equivalence(src_path, pcopy, arch=arch,
                                  workdir=os.path.join(vdir, "purity_check"),
                                  extra=own, extra_split=["-I", orig_dir] + own)
        if prep.orig_error or prep.split_error:
            relocation = {"identical": None,
                          "note": ("purity compile failed — relocation not "
                                   "provable: "
                                   + (prep.orig_error or prep.split_error
                                      or "")[-300:])}
        elif prep.identical:
            relocation = {"identical": True,
                          "note": ("verbatim copy at the variant path is "
                                   "SASS-identical to the base source at base "
                                   "flags — the base->variant diff is "
                                   "attributable to the variant delta alone")}
        else:
            relocation = {"identical": False,
                          "note": ("verbatim copy at the variant path DIFFERS "
                                   "from the base source at base flags "
                                   "(path/name-sensitive code?): "
                                   + prep.summary() + " — part of the diff "
                                   "may be the relocation, not the variant "
                                   "delta")}
        notes.append("relocation check: %s" % relocation["note"])

    with nvcc_append_flags(flags):
        art = build_artifact(vsrc, arch=arch, workdir=vdir,
                             includes=[orig_dir], nvcc_flags=base)
    # every flag nvcc got, the appended delta too: what the math record and an A/B read
    art["nvcc_flags"] = list(art.get("nvcc_flags") or []) + list(flags)
    if v.opt_ptxas:
        # the appended -Xptxas level is the last -O ptxas sees; build_artifact would say -O3
        art["ptxas_opt"] = v.opt_ptxas
    art["variant"] = {
        "name": v.name,
        "description": v.description,
        "base_source": os.path.abspath(src_path),
        "nvcc_extra": list(v.nvcc_extra),
        "nvcc_append_flags": list(flags),
        "opt_ptxas": v.opt_ptxas or "-O3",
        "relocation_check": relocation,
        "mirrored_files": mirrored,
        "transform": ({"kind": "nounroll",
                       "pragma": PRAGMA_TEXT,
                       "injected": [s.to_dict() for s in transform.injected],
                       "skipped": [s.to_dict() for s in transform.skipped]}
                      if transform is not None else None),
        "invariant": ("split(variant) verified SASS-identical to "
                      "unsplit(variant) under the variant's flags: %s — the "
                      "variant is NOT SASS-identical to the base by design"
                      % art.get("verified")),
    }
    art["notes"] = list(art.get("notes") or []) + notes
    return VariantBuild(variant=v.name, base_source=os.path.abspath(src_path),
                        src_path=vsrc, kernel=kernel, artifact=art,
                        transform=transform, notes=notes)



def summarize_function_diff(fun: dict) -> dict:
    """One matched function pair's summary: counts, match rates and, for every non-1-1 block
    group, per-side totals and the group's unroll fan."""
    st = fun["stats"]
    size_a = {b["id"]: b["n"] for b in fun["cfg_a"]["blocks"]}
    size_b = {b["id"]: b["n"] for b in fun["cfg_b"]["blocks"]}
    range_a = {b["id"]: (b["first"], b["last"]) for b in fun["cfg_a"]["blocks"]}
    range_b = {b["id"]: (b["first"], b["last"]) for b in fun["cfg_b"]["blocks"]}

    def _in(idx, ranges):
        return any(lo <= idx <= hi for lo, hi in ranges)

    groups = []
    for g in fun["block_pairs"]:
        if g["kind"] == "1-1":
            continue
        ra = [range_a[x] for x in g["a"] if x in range_a]
        rb = [range_b[y] for y in g["b"] if y in range_b]
        n1 = {}
        on = {}
        for p in fun["insn_pairs"]:
            if p.get("kind") == "N-1" and _in(p["b"], rb):
                n1[p["b"]] = n1.get(p["b"], 0) + 1
            elif p.get("kind") == "1-N" and _in(p["a"], ra):
                on[p["a"]] = on.get(p["a"], 0) + 1
        groups.append({
            "kind": g["kind"], "a": g["a"], "b": g["b"],
            "a_insns": sum(size_a.get(x, 0) for x in g["a"]),
            "b_insns": sum(size_b.get(y, 0) for y in g["b"]),
            # most copies of one insn on each side (occurrence-order, docs/MATCHING.md)
            "fan_in": max(n1.values(), default=0),
            "fan_out": max(on.values(), default=0),
        })
    fan_n1 = max((p.get("iter", 0) + 1 for p in fun["insn_pairs"]
                  if p.get("kind") == "N-1"), default=0)
    fan_1n = max((p.get("iter", 0) + 1 for p in fun["insn_pairs"]
                  if p.get("kind") == "1-N"), default=0)
    ub = fun.get("unmatched_blocks") or {}
    return {"a": fun["a"], "b": fun["b"], "a_insns": st["a_insns"],
            "b_insns": st["b_insns"], "pct_a": st["pct_a"],
            "pct_b": st["pct_b"], "groups": groups,
            "unmatched_a": st["unmatched_a"], "unmatched_b": st["unmatched_b"],
            # blocks no group claimed (a restructured loop body), surfaced, never dropped
            "unmatched_a_blocks": [(x, size_a.get(x, 0))
                                   for x in ub.get("a", [])],
            "unmatched_b_blocks": [(y, size_b.get(y, 0))
                                   for y in ub.get("b", [])],
            "max_fan_base_to_variant": fan_1n,   # 1 base insn -> N variant
            "max_fan_variant_to_base": fan_n1}   # N base insns -> 1 variant


def _fmt_blocks(ids: List[int]) -> str:
    if not ids:
        return "-"
    if len(ids) <= 4:
        return "+".join("b%d" % i for i in ids)
    return "b%d..b%d(%d)" % (min(ids), max(ids), len(ids))


def headline_diffs(fun_summary: dict, max_items: int = 3) -> List[str]:
    """Headlines for one function's diff, loop structure first: an N-1 group with fan xK reads
    as a loop the variant rolled up (``loop b3 x5 -> x1``, occurrence-labelled)."""
    out: List[str] = []
    fs = fun_summary
    for g in sorted(fs["groups"], key=lambda g: -(g["a_insns"] + g["b_insns"])):
        if g["kind"] == "N-1" and g["fan_in"] > 1:
            out.append("loop %s x%d -> %s x1, %d -> %d insns"
                       % (_fmt_blocks(g["a"]), g["fan_in"],
                          _fmt_blocks(g["b"]), g["a_insns"], g["b_insns"]))
        elif g["kind"] == "1-N" and g["fan_out"] > 1:
            out.append("loop %s x1 -> %s x%d, %d -> %d insns"
                       % (_fmt_blocks(g["a"]), _fmt_blocks(g["b"]),
                          g["fan_out"], g["a_insns"], g["b_insns"]))
        else:
            out.append("blocks %s -> %s (%s), %d -> %d insns"
                       % (_fmt_blocks(g["a"]), _fmt_blocks(g["b"]), g["kind"],
                          g["a_insns"], g["b_insns"]))
        if len(out) >= max_items:
            break
    if len(out) < max_items and (fs["unmatched_a_blocks"]
                                 or fs["unmatched_b_blocks"]):
        fmt = lambda bs: "+".join("b%d(%d)" % (i, n) for i, n in bs) or "-"
        out.append("unmatched blocks A %s / B %s (restructured beyond "
                   "block matching)" % (fmt(fs["unmatched_a_blocks"]),
                                        fmt(fs["unmatched_b_blocks"])))
    if not out:
        if fs["a_insns"] == fs["b_insns"] and fs["pct_a"] == 100.0 \
                and fs["pct_b"] == 100.0:
            out.append("no structural change")
        elif fs["unmatched_a"] or fs["unmatched_b"]:
            out.append("%d -> %d insns, %d/%d unmatched (insn-level drift, "
                       "1-1 blocks)" % (fs["a_insns"], fs["b_insns"],
                                        fs["unmatched_a"], fs["unmatched_b"]))
        else:
            out.append("%d -> %d insns, no non-1-1 block group"
                       % (fs["a_insns"], fs["b_insns"]))
    return out
