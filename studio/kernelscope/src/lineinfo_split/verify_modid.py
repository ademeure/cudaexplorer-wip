"""Machine-section comparison for the identity proof: which ELF sections differ, and the
proof that a difference is only nvcc's module-id hash (a length-validated tight mask,
then a content-perturbation witness or a self-witness recompile)."""
from __future__ import annotations

import io
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

from . import nvtools
from .proof_link import (point_proof_link)


# Only the declared debug sections may differ freely; other differences require actual proof.
_DEBUG_SECTION_BASES = frozenset({
    ".debug_line", ".debug_str", ".nv_debug_line_sass", ".nv_debug_ptx_txt",
})


def _section_base(name: str) -> str:
    """``name`` without the duplicate-name disambiguator or Blackwell's ``.nv.merc`` twin prefix."""
    n = name.split("#", 1)[0]
    if n.startswith(".nv.merc."):
        n = n[len(".nv.merc"):]
    return n


# Sections that carry the source path (symbol names, `__FILE__` in an assert's message). A fast
# trial compiles from another directory than the proof link, so only these may differ there.
_PATHY_SECTION_BASES = frozenset({".symtab", ".strtab", ".shstrtab", ".nv.global.init"})


def _section_is_pathy(name: str) -> bool:
    return _section_base(name) in _PATHY_SECTION_BASES


def _section_may_differ(name: str) -> bool:
    n = _section_base(name)
    for p in (".rela.", ".rel."):
        if n.startswith(p):
            n = n[len(p) - 1:]
            break
    return n in _DEBUG_SECTION_BASES


def _read_sections(cubin) -> Dict[str, tuple]:
    """name -> (sh_type, sh_flags, sh_size, data) for every section of the cubin at a path, or of
    its bytes when the caller already read and judged them."""
    from elftools.elf.elffile import ELFFile
    out: Dict[str, tuple] = {}
    with (io.BytesIO(cubin) if isinstance(cubin, bytes) else open(cubin, "rb")) as f:
        elf = ELFFile(f)
        for s in elf.iter_sections():
            if s.name == "" and s["sh_type"] == "SHT_NULL":
                continue
            key, n = s.name, 0
            while key in out:
                n += 1
                key = f"{s.name}#{n}"
            data = b"" if s["sh_type"] == "SHT_NOBITS" else s.data()
            out[key] = (s["sh_type"], s["sh_flags"], s["sh_size"], data)
    return out


def _diff_section_maps(a: Dict[str, tuple], b: Dict[str, tuple]) -> List[dict]:
    """Structured diff of two ``_read_sections`` maps (empty = byte-identical)."""
    diffs: List[dict] = []
    for name in dict.fromkeys(list(a) + list(b)):
        sa, sb = a.get(name), b.get(name)
        if sa == sb:
            continue
        d = {"section": name,
             "orig_size": sa[2] if sa else None,
             "split_size": sb[2] if sb else None,
             "first_diff": None,
             "may_differ": _section_may_differ(name)}
        if sa and sb and sa[:2] == sb[:2]:
            da, db = sa[3], sb[3]
            k = next((i for i in range(min(len(da), len(db)))
                      if da[i] != db[i]), min(len(da), len(db)))
            d["first_diff"] = k
        diffs.append(d)
    return diffs


# nvcc's internal-linkage mangling embeds a module id
# ``_INTERNAL_<hex8>_<len>_<filename>_<hex8>[_<digits>]`` (anonymous namespaces:
# ``_GLOBAL__N__...``) in a length-prefixed name part, so the mask is validated, never a guess
_LEN_INTERNAL_RE = re.compile(rb"(\d+)(_INTERNAL_|_GLOBAL__N__)")
# the body after the marker: a second hash, a per-invocation digit tail, or (small TUs) the
# first global's mangled name; the tight mask keeps every byte but the hex8 hash runs
_MODID_BODY_RE = re.compile(rb"[0-9a-f]{8}_\d+_[A-Za-z0-9_]+")
_MODID_HASH_RUN_RE = re.compile(rb"(?<![0-9a-zA-Z])[0-9a-f]{8}(?![0-9a-zA-Z])")
_MODID_TAIL_RE = re.compile(rb"_(\d+)$")


def _mask_module_ids(s: bytes, digit_tails: bool = False) -> Tuple[bytes, int]:
    """Mask only length-validated module-id hex8 hash runs with same-length tokens.
    Filename, length prefix and mangled suffix remain byte-exact. A wider mask
    would excuse real source divergence and is forbidden."""
    out: List[bytes] = []
    pos = n_masked = 0
    for m in _LEN_INTERNAL_RE.finditer(s):
        if m.end(1) < pos:                    # the marker itself was consumed
            continue                          # by the previous component
        digits, marker = m.group(1), m.group(2)
        body_start = m.end(1)                 # first byte of the marker
        hit = None
        # the first k digits stay with the previous component, which may itself be one
        # just masked
        for k in range(max(0, pos - m.start()), len(digits)):
            ln = int(digits[k:])
            comp = s[body_start:body_start + ln]
            if (len(comp) == ln and comp.startswith(marker)
                    and _MODID_BODY_RE.fullmatch(comp[len(marker):])):
                hit = (k, ln)
                break
        if hit is None:
            continue
        k, ln = hit
        out.append(s[pos:m.start() + k])
        body = _MODID_HASH_RUN_RE.sub(b"xxxxxxxx", s[body_start + len(marker):body_start + ln])
        if digit_tails:
            body = _MODID_TAIL_RE.sub(lambda t: b"_" + b"0" * len(t.group(1)), body)
        out.append(digits[k:] + marker + body)
        pos = body_start + ln
        n_masked += 1
    out.append(s[pos:])
    return b"".join(out), n_masked


def _masked_section_repr(cubin: str, name: str, stype: str,
                         digit_tails: bool = False, raw: bool = False):
    """Build a structure-aware section representation with the tight module-id mask.
    Preserve all non-module-hash bytes and symbol structure."""
    from elftools.elf.elffile import ELFFile
    from elftools.elf.sections import SymbolTableSection

    def _m(x: bytes) -> bytes:
        return x if raw else _mask_module_ids(x, digit_tails)[0]
    if "#" in name:                     # duplicate-name instance: fail closed
        return None
    with open(cubin, "rb") as f:
        elf = ELFFile(f)
        s = elf.get_section_by_name(name)
        if s is None:
            return None
        if stype == "SHT_STRTAB":
            return [_m(x) for x in s.data().split(b"\0")]
        if stype == "SHT_SYMTAB" and isinstance(s, SymbolTableSection):
            out = []
            for sym in s.iter_symbols():
                nm = _m(sym.name.encode("utf-8", "surrogateescape"))
                e = sym.entry
                out.append((nm, str(e["st_info"]), str(e["st_other"]),
                            str(e["st_shndx"]), e["st_value"], e["st_size"]))
            return out
    return None


def _masked_equal(cubin_a: str, cubin_b: str, hard_diffs: List[dict],
                  sections_a: Dict[str, tuple],
                  digit_tails: bool = False) -> Tuple[bool, str]:
    """True iff every section in ``hard_diffs`` compares equal under the
    tight module-id mask (strtab/symtab structure-aware). Fail closed
    otherwise."""
    for d in hard_diffs:
        name = d["section"]
        stype = sections_a.get(name, (None,))[0]
        ra = _masked_section_repr(cubin_a, name, stype, digit_tails)
        rb = _masked_section_repr(cubin_b, name, stype, digit_tails)
        if ra is None or rb is None or ra != rb:
            return False, (f"section {name} differs beyond the nvcc "
                           "module-id component (no masked equality)")
    return True, ""


def make_modid_witness(link: str, split_root: str, main_rel: str,
                       spell_main: str, spell_extra: Optional[List[str]],
                       arch: str, opt: str, tmp: str):
    """Return an actual perturbation compile for the deterministic module-id proof.
    The witness changes only the proved module-id component, never source code."""
    def _wit(out_cubin: str):
        wt = os.path.join(tmp, "modidwit")
        shutil.rmtree(wt, ignore_errors=True)
        shutil.copytree(split_root, wt, symlinks=True)
        wpath = os.path.join(wt, main_rel)
        with open(wpath) as f:
            src = f.read()
        with open(wpath, "w") as f:
            f.write(src + "\n// lis-modid-witness\n")
        point_proof_link(link, wt)
        return nvtools.compile_cubin(spell_main, out_cubin, arch=arch,
                                     opt=opt, extra=spell_extra)
    return _wit


def _modid_hash_proof(oc: str, sc: str, sc_sections: Dict[str, tuple],
                      hard: List[dict], modid_witness, tmp: str) -> bool:
    """The deterministic tier's decisive check (see make_modid_witness):
    True iff the perturbation moved ONLY module-id hash runs, and every
    entry the tight mask excused (oc-vs-sc) is one the perturbation
    moves.  Any anomaly — witness compile failure, structural mismatch,
    an unmoved excused entry — is False: fail closed to the next tier."""
    witc = os.path.join(tmp, "modidwit.cubin")
    try:
        rw = modid_witness(witc)
    except Exception:
        return False
    if rw is None or getattr(rw, "returncode", 1) != 0:
        return False
    try:
        wit_sections = _read_sections(witc)
    except Exception:
        return False
    wdiffs = [d for d in _diff_section_maps(sc_sections, wit_sections) if not d["may_differ"]]
    ok, _why = _masked_equal(sc, witc, wdiffs, sc_sections, digit_tails=True)
    if not ok:
        return False        # the comment moved more than module-id runs
    for d in hard:
        name = d["section"]
        stype = sc_sections.get(name, (None,))[0]
        ro = _masked_section_repr(oc, name, stype, raw=True)
        rs = _masked_section_repr(sc, name, stype, raw=True)
        rw_ = _masked_section_repr(witc, name, stype, raw=True)
        if ro is None or rs is None or rw_ is None or \
                not (len(ro) == len(rs) == len(rw_)):
            return False
        for a, b, w in zip(ro, rs, rw_):
            if a != b and b == w:
                return False    # an excused entry the perturbation does not move: a rename
    return True


def _modid_witness_enabled() -> bool:
    """Enable the module-id perturbation witness by default.
    An explicit disable removes that proof path; it cannot excuse unwitnessed diffs."""
    return os.environ.get("KSCOPE_MODID_WITNESS", "1") not in ("0", "off")


def _prove_nondet_diffs(orig_cu: str, oc: str, sc: str,
                        sc_sections: Dict[str, tuple], hard: List[dict],
                        arch: str, opt: str, extra: Optional[List[str]],
                        tmp: str,
                        oc_sections: Optional[Dict[str, tuple]] = None,
                        witness_result=None, pre_witness=None,
                        modid_witness=None
                        ) -> Tuple[bool, List[str], List[str], str]:
    """Prove hard section differences are only module-id metadata.
    Use independently compiled control/perturbation witnesses and retain their
    shape; unmatched machine bytes remain divergence."""
    hard_names = [d["section"] for d in hard]
    ok, _why = _masked_equal(sc, oc, hard, sc_sections)
    if ok and not _modid_witness_enabled():
        # mask only (KSCOPE_MODID_WITNESS=0): the witness is a whole extra nvcc (~1 s on
        # a 148-line kernel) confirming what the tight mask already makes hard to fake
        return (True, hard_names,
                ["section(s) " + ",".join(hard_names) + " differ ONLY in "
                 "the hash runs of nvcc's module-id component "
                 "(length-validated tight mask; filenames and every other "
                 "byte identical) — the deterministic module-id hash of a "
                 "different TU, not a rename; no code section is affected. "
                 "The content-perturbation WITNESS that confirms those exact "
                 "entries move was NOT run (KSCOPE_MODID_WITNESS=1 restores "
                 "it): this claim rests on the mask alone"],
                "modid-mask")
    if ok and modid_witness is not None and \
            _modid_hash_proof(oc, sc, sc_sections, hard, modid_witness, tmp):
        return (True, hard_names,
                ["section(s) " + ",".join(hard_names) + " differ ONLY in "
                 "the hash runs of nvcc's module-id component "
                 "(length-validated tight mask; filenames and every other "
                 "byte identical), and the content-perturbation witness — "
                 "the split main recompiled with a trailing comment — "
                 "moves exactly those entries: the deterministic module-id "
                 "hash of a different TU, not a rename; no code section "
                 "is affected"],
                "modid-hash")
    ok, why = _masked_equal(sc, oc, hard, sc_sections, digit_tails=True)
    if not ok:
        return (False, [],
                ["section(s) " + ",".join(hard_names) + " differ under "
                 "IDENTICAL compile argv (the link proof leaves no path "
                 "delta to blame) and are NOT equal under the module-id "
                 "mask (" + why + ") — this is a REAL divergence"], "")
    # self-witness: the UNCHANGED original recompiled must wobble the same way
    selfc = os.path.join(tmp, "selfwitness.cubin")
    if witness_result is not None:
        rs = witness_result
    else:
        if pre_witness is not None:
            pre_witness()
        rs = nvtools.compile_cubin(orig_cu, selfc, arch=arch, opt=opt, extra=extra)
    if rs.returncode != 0:
        return False, [], ["self-witness recompile failed: " + rs.stderr[-500:]], ""
    if oc_sections is None:
        oc_sections = _read_sections(oc)
    self_diffs = [d for d in _diff_section_maps(oc_sections,
                                                _read_sections(selfc))
                  if not d["may_differ"]]
    self_names = {d["section"] for d in self_diffs}
    if not set(hard_names) <= self_names:
        return (False, [],
                ["section(s) " + ",".join(sorted(set(hard_names) - self_names))
                 + " differ under the module-id mask, but recompiling the "
                 "UNCHANGED original does not reproduce that wobble — "
                 "cannot attribute it to toolchain nondeterminism"], "")
    ok, why = _masked_equal(oc, selfc, self_diffs, oc_sections, digit_tails=True)
    if not ok:
        return (False, [],
                ["self-witness recompile of the UNCHANGED original differs "
                 "beyond the module-id mask (" + why + ") — the toolchain's "
                 "nondeterminism is wider than the documented component; "
                 "fail closed"], "")
    return (True, hard_names,
            ["section(s) " + ",".join(hard_names) + " differ only in nvcc's "
             "per-invocation module-id component: PROVEN by the "
             "self-witness — recompiling the UNCHANGED original wobbles the "
             "same sections, and both pairs are equal under the "
             "length-validated module-id mask (toolchain nondeterminism, "
             "not the split)"],
            "self-witness")
