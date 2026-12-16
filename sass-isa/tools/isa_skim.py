"""Query the installed ISA Atlas and render its reference tables."""

from __future__ import annotations

import functools

import json

import os

import re

import sys

from pathlib import Path

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "sass-isa/isa-skim@2"

DEFAULT_ARCH = "sm_120a"

ALL_ARCHES: Tuple[str, ...] = (
    "sm_75", "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a"
)

_FALLBACK_ORDER: Tuple[str, ...] = (
    "sm_120a", "sm_100a", "sm_103a", "sm_90a", "sm_89", "sm_80", "sm_75"
)

FAMILIES: Tuple[dict, ...] = (
    {
        "slug": "01_fp_alu",
        "short": "fp",
        "title": "Floating-Point & Special Math",
        "summary": "Scalar FP32, packed FP16/BF16, packed 2xFP32, packed 4xFP8, FP64, and MUFU special functions.",
        "mnemonics": (
            "FFMA", "FADD", "FMUL", "FMNMX", "FMNMX3", "FSEL", "FSET", "FSETP", "FRND", "FCHK", "FSWZADD",
            "FFMA2", "FADD2", "FMUL2", "FHADD", "FHFMA", 
            "HFMA2", "HADD2", "HMUL2", "HMNMX2", "HSET2", "HSETP2", "VHMNMX",
            "QFMA4", "QADD4", "QMUL4",
            "DFMA", "DADD", "DMUL", "DSETP",
            "MUFU",
        ),
    },
    {
        "slug": "02_int_bit_logic",
        "short": "int",
        "title": "Integer, Bitwise, Shift & Permute",
        "summary": "32/64-bit integer ALU, vector integer SIMD, 3-input LUT logic, funnel shifts, and bit manipulation.",
        "mnemonics": (
            "IADD", "IADD3", "IMAD", "IMUL", "IABS", "IMNMX", "ISETP", "LEA", "IDP", "CLMAD",
            "VIADD", "VIMNMX", "VIMNMX3", "VIADDMNMX", "VABSDIFF", "VABSDIFF4", 
            "LOP3", "SHF", "PRMT", "BMSK", "BREV", "FLO", "POPC", "SGXT",
        ),
    },
    {
        "slug": "03_conversion_pack",
        "short": "cvt",
        "title": "Conversions, Pack/Unpack & Vector Moves",
        "summary": "Fast ALU pack/unpack conversions (F2FP/I2FP/F2IP/I2IP), XU conversions, moves, and conditional select.",
        "mnemonics": (
            "F2FP", "I2FP", "F2IP", "I2IP", "F2F", "F2I", "I2F", "I2I",
            "MOV", "MOVM", "SEL", "NOP",
        ),
    },
    {
        "slug": "04_memory_lsu",
        "short": "mem",
        "title": "Memory, Matrix Load/Store, Atomics & Cache",
        "summary": "Global, shared, local, and constant loads/stores, LDSM/STSM matrix transfers, atomics, reductions, and cache ops.",
        "mnemonics": (
            "LD", "LDG", "LDS", "LDL", "LDC", "LDSM", "LDGMC", "LDGSTS", "LDTRAM",
            "ST", "STG", "STS", "STL", "STSM", "STAS",
            "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDAS",
            "CCTL", "CCTLL", "CCTLT", "QSPC",
        ),
    },
    {
        "slug": "05_tensor_tma_tcgen05",
        "short": "tensor",
        "title": "Tensor Cores, tcgen05 & TMA Bulk Copy",
        "summary": "Warp MMA (HMMA/IMMA/QMMA/OMMA), Hopper WGMMA, Blackwell tcgen05/TMEM, and TMA/bulk async engines.",
        "mnemonics": (
            "HMMA", "IMMA", "BMMA", "DMMA", "QMMA", "OMMA",
            "HGMMA", "IGMMA", "QGMMA", "BGMMA", "WARPGROUP", "WARPGROUPSET",
            "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCIMMA", "UTCBAR", "UTCCP", "UTCSHIFT", "UTCATOMSWS", "LDTM", "STTM",
            "UTMALDG", "UTMASTG", "UTMAPF", "UTMAREDG", "UTMACCTL", "UTMACMDFLUSH", 
            "UBLKCP", "UBLKPF", "UBLKRED", "ACQBULK", "ACQSHMINIT", 
        ),
    },
    {
        "slug": "06_control_pred_sync",
        "short": "ctrl",
        "title": "Control Flow, Predicate Logic & Barriers",
        "summary": "Branches, convergence barriers, CTA/cluster barriers, fences, mbarriers, and predicate manipulation.",
        "mnemonics": (
            "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "PREEXIT", "KILL", "BPT", "YIELD", "NANOSLEEP",
            "BSSY", "BSYNC", "BREAK", "WARPSYNC", "ENDCOLLECTIVE",
            "BAR", "DEPBAR", "LDGDEPBAR", "MEMBAR", "FENCE", "ERRBAR", "CGAERRBAR", "ARRIVES", "SYNCS", 
            "UCGABAR_ARV", "UCGABAR_WAIT",
            "PLOP3", "P2R", "R2P", "CSMTEST",
        ),
    },
    {
        "slug": "07_uniform_datapath",
        "short": "uniform",
        "title": "Uniform Datapath (Scalar & Uniform FP)",
        "summary": "Warp-uniform integer, bitwise, predicate, constant-load, store/reduction, and sm_120a uniform FP datapath.",
        "mnemonics": (
            "UIADD3", "UIMAD", "UIABS", "UIMNMX", "UISETP", "ULEA", "UCLEA", "UVIADD", "UVIMNMX",
            "ULOP3", "USHF", "UPRMT", "UBMSK", "UBREV", "UFLO", "UPOPC", "USGXT",
            "UMOV", "MOV64IUR", "USEL", "UP2UR", "UR2UP", "UPLOP3", "ULEPC", "R2UR", "S2UR", "CS2UR",
            "UFADD", "UFFMA", "UFMUL", "UFMNMX", "UFRND", "UFSEL", "UFSET", "UFSETP", "UFHADD", "UFHFMA",
            "UF2F", "UF2FP", "UF2I", "UF2IP", "UI2F", "UI2FP", "UI2I", "UI2IP",
            "LDCU", "ULDC", "USTGR", "UREDGR", "UMEMSETS", "USETMAXREG", "USETSHMSZ", "UGETNEXTWORKID", "UVIRTCOUNT",
            
        ),
    },
    {
        "slug": "08_shuffle_warp_special",
        "short": "warp",
        "title": "Warp Shuffles, Reductions & Special Registers",
        "summary": "Intra-warp shuffles, vote/ballot, match, warp reductions, leader election, and special-register reads.",
        "mnemonics": (
            "SHFL", "VOTE", "VOTEU", "MATCH", "REDUX", "CREDUX", "ELECT",
            "S2R", "CS2R", "B2R", "BMOV", "LEPC", "RPCMOV", "GETLMEMBASE", "SETLMEMBASE", "SETCTAID", "PMTRIG",
        ),
    },
    {
        "slug": "09_system_texture_misc",
        "short": "gfx",
        "title": "Texture, Surface, Graphics & Internal",
        "summary": "Texture fetches, surface load/store/atomics, graphics attribute I/O, and schema-only internal opcodes.",
        "mnemonics": (
            "TEX", "TLD", "TLD4", "TXD", "TXQ", "TMML", "FOOTPRINT", "PIXLD",
            "SULD", "SUST", "SUATOM", "SURED", "SUQUERY",
            "AL2P", "ALD", "AST", "IPA", "ISBERD", "ISBEWR", "OUT",
            "__HIR0X1E0",
        ),
    },
)

FAMILY_BY_SLUG: Dict[str, dict] = {f["slug"]: f for f in FAMILIES}

FAMILY_ALIASES: Dict[str, str] = {}

for _fam in FAMILIES:
    FAMILY_ALIASES[_fam["slug"]] = _fam["slug"]
    FAMILY_ALIASES[_fam["short"]] = _fam["slug"]
    FAMILY_ALIASES[_fam["slug"].split("_", 1)[1]] = _fam["slug"]

FAMILY_MAP: Dict[str, str] = {
    op: fam["slug"] for fam in FAMILIES for op in fam["mnemonics"]
}

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]

def default_skim_path() -> Path:
    return (
        _repo_root()
        / "studio"
        / "kerneltools"
        / "python"
        / "kerneltools"
        / "sass_atlas"
        / "skim.json"
    )

def default_chapters_dir() -> Path:
    return default_skim_path().parent

def _resolve_arch(arch: Optional[str]) -> str:
    a = (arch or DEFAULT_ARCH).strip().lower()
    if a in ALL_ARCHES:
        return a
    raise ValueError(f"unknown arch {arch!r}; expected one of {', '.join(ALL_ARCHES)}")

def resolve_family_slug(name: str) -> str:
    key = (name or "").strip().lower()
    if key in FAMILY_ALIASES:
        return FAMILY_ALIASES[key]
    for alias, slug in FAMILY_ALIASES.items():
        if alias.startswith(key) and key:
            return slug
    raise ValueError(
        f"unknown family {name!r}; expected one of {', '.join(f['short'] for f in FAMILIES)}"
    )

def default_recipes_path() -> Path:
    return default_chapters_dir() / "recipes.json"

@functools.lru_cache(maxsize=8)
def _load_cached(path_str: str, mtime_ns: int, size: int) -> dict:
    with open(path_str, "r", encoding="utf-8") as fh:
        return json.load(fh)

def load_skim(path: Optional[Path | str] = None) -> dict:
    """Load the prebuilt compact ISA skim artifact (cached by stat key)."""
    p = Path(path) if path is not None else default_skim_path()
    st = os.stat(p)
    return _load_cached(str(p), st.st_mtime_ns, st.st_size)

def load_recipes(path: Optional[Path | str] = None) -> dict:
    """Load the packaged Ninja SASS recipes catalog (cached by stat key)."""
    p = Path(path) if path is not None else default_recipes_path()
    if not p.is_file():
        return {"schema": "kerneltools/sass-recipes@1", "recipes": []}
    st = os.stat(p)
    return _load_cached(str(p), st.st_mtime_ns, st.st_size)

def _arch_tag(rec: dict, arches: Sequence[str]) -> str:
    present = [a for a in arches if a in rec["arches"]]
    if len(present) == len(arches):
        return f"all {len(arches)}"
    if present == ["sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a"]:
        return "sm_89+"
    if present == ["sm_90a", "sm_100a", "sm_103a", "sm_120a"]:
        return "sm_90a+"
    if present == ["sm_100a", "sm_103a", "sm_120a"]:
        return "sm_100a+"
    if present == ["sm_100a", "sm_103a"]:
        return "sm_100a/103a"
    return ", ".join(present)

def _pick_arch_record(rec: dict, arch: str) -> Tuple[str, dict]:
    if arch in rec["arches"]:
        return arch, rec["arches"][arch]
    for fallback in _FALLBACK_ORDER:
        if fallback in rec["arches"]:
            return fallback, rec["arches"][fallback]
    raise KeyError("no arch data")

def query_index(skim: dict, arch: Optional[str] = None) -> dict:
    target = _resolve_arch(arch)
    fams = []
    for f in skim["families"]:
        ops = f["mnemonics"]
        on_arch = [op for op in ops if target in skim["mnemonics"][op]["arches"]]
        fams.append({
            "slug": f["slug"],
            "short": f["short"],
            "title": f["title"],
            "summary": f["summary"],
            "total": len(ops),
            "on_arch": len(on_arch),
            "mnemonics": ops,
        })
    return {
        "schema": SCHEMA_VERSION,
        "kind": "index",
        "arch": target,
        "total_mnemonics": len(skim["mnemonics"]),
        "arch_meta": skim["arch_meta"],
        "families": fams,
    }

def query_family(skim: dict, name: str, arch: Optional[str] = None) -> dict:
    target = _resolve_arch(arch)
    slug = resolve_family_slug(name)
    fmeta = next(f for f in skim["families"] if f["slug"] == slug)
    rows = []
    for op in fmeta["mnemonics"]:
        rec = skim["mnemonics"][op]
        used_arch, info = _pick_arch_record(rec, target)
        rows.append({
            "op": op,
            "present": target in rec["arches"],
            "source_arch": used_arch,
            "arches": [a for a in skim["arches"] if a in rec["arches"]],
            "arch_tag": _arch_tag(rec, skim["arches"]),
            "desc": rec["desc"],
            "formula": rec["formula"],
            "pipe": info["pipe"],
            "cad": info["cad"],
            "raw": info["raw"],
            "rawx": info["rawx"],
            "reuse": info["reuse"],
            "mods": info["mods"],
            "op_mods": info["op_mods"],
            "forms": info["forms"],
            "sample": info["sample"],
        })
    return {
        "schema": SCHEMA_VERSION,
        "kind": "family",
        "arch": target,
        "family": fmeta,
        "rows": rows,
    }

def query_op(skim: dict, op: str, arch: Optional[str] = None, all_arches: bool = False) -> dict:
    key = (op or "").strip().upper()
    if key not in skim["mnemonics"]:
        # Match lowercase/internal spellings if any.
        exact = next((k for k in skim["mnemonics"] if k.upper() == key), None)
        if exact is None:
            raise KeyError(f"unknown mnemonic {op!r}")
        key = exact
    target = _resolve_arch(arch)
    rec = skim["mnemonics"][key]
    used_arch, info = _pick_arch_record(rec, target)
    present = target in rec["arches"]
    absent_on = [a for a in skim["arches"] if a not in rec["arches"]]
    return {
        "schema": SCHEMA_VERSION,
        "kind": "op",
        "op": key,
        "arch": target,
        "present": present,
        "source_arch": used_arch,
        "nearest_arch": None if present else used_arch,
        "absent_on": absent_on,
        "family": rec["family"],
        "desc": rec["desc"],
        "formula": rec["formula"],
        **({"ptx_ops": rec["ptx_ops"]} if rec.get("ptx_ops") else {}),
        "detail": info,
        "arches": rec["arches"] if all_arches else {a: {
            "present": a in rec["arches"],
            "pipe": rec["arches"][a]["pipe"] if a in rec["arches"] else None,
            "exec_class": rec["arches"][a].get("exec_class") if a in rec["arches"] else None,
            "cad": rec["arches"][a]["cad"] if a in rec["arches"] else None,
            "raw": rec["arches"][a]["raw"] if a in rec["arches"] else None,
            "variants": rec["arches"][a]["variants"] if a in rec["arches"] else 0,
        } for a in skim["arches"]},
    }

def query_diff(skim: dict, arch_a: str, arch_b: str) -> dict:
    a = _resolve_arch(arch_a)
    b = _resolve_arch(arch_b)
    ops_a = {k for k, v in skim["mnemonics"].items() if a in v["arches"]}
    ops_b = {k for k, v in skim["mnemonics"].items() if b in v["arches"]}
    added = sorted(ops_b - ops_a)
    removed = sorted(ops_a - ops_b)
    changed = []
    for op in sorted(ops_a & ops_b):
        ra = skim["mnemonics"][op]["arches"][a]
        rb = skim["mnemonics"][op]["arches"][b]
        diffs = {}
        for field in ("pipe", "cad", "raw", "rawx", "reuse"):
            if ra.get(field) != rb.get(field):
                diffs[field] = [ra.get(field), rb.get(field)]
        ma, mb = set(ra["mods"]), set(rb["mods"])
        if ma != mb:
            if mb - ma:
                diffs["mods_added"] = sorted(mb - ma)
            if ma - mb:
                diffs["mods_removed"] = sorted(ma - mb)
        if diffs:
            changed.append({"op": op, "family": skim["mnemonics"][op]["family"], "diffs": diffs})
    return {
        "schema": SCHEMA_VERSION,
        "kind": "diff",
        "arch_a": a,
        "arch_b": b,
        "added": [{"op": op, "family": skim["mnemonics"][op]["family"], "desc": skim["mnemonics"][op]["desc"]} for op in added],
        "removed": [{"op": op, "family": skim["mnemonics"][op]["family"], "desc": skim["mnemonics"][op]["desc"]} for op in removed],
        "changed": changed,
    }

_INTENTS = frozenset({"lookup", "write", "schedule", "replace"})

_BLACKWELL_ARCHES = frozenset({"sm_100a", "sm_103a", "sm_120a", "sm_121a"})

def _edge_matches_arch(e_arch: Optional[str], target: str) -> bool:
    toks = [t.strip().lower() for t in (e_arch or "").split("|") if t.strip()]
    if "all_blackwell" in toks and target in _BLACKWELL_ARCHES:
        return True
    return target in toks

def _sig_matches(sig: str, mods: Tuple[str, ...], op_shape: str, *, subset_ok: bool) -> bool:
    # modifiers are compared in order, because the order is meaning: QMUL4.E4M3x4.E2M1x4.E2M3x4 types its
    # operands in that order, so the same types in another order are another instruction
    ex_head, _, ex_shape = sig.partition("|")
    ex_toks = tuple(t.upper() for t in ex_head.split(".")[1:] if t)
    if ex_shape and op_shape and ex_shape != op_shape:
        return False
    if ex_toks == mods:
        return True
    # a shorter signature matches a line that holds its modifiers in its order ('in' on an iterator consumes it)
    rest = iter(mods)
    return bool(subset_ok and ex_toks and len(ex_toks) < len(mods) and all(t in rest for t in ex_toks))

def _match_illegal(leg: dict, mods: Sequence[str], op_shape: str) -> List[str]:
    if not mods or not leg.get("illegal_examples"):
        return []
    mods = tuple(str(m).upper() for m in mods)
    legal_ex = list(leg.get("legal_exceptions") or ())
    for lex in legal_ex:
        if _sig_matches(lex, mods, op_shape, subset_ok=False):
            return []
    matched = [ex for ex in leg["illegal_examples"] if _sig_matches(ex, mods, op_shape, subset_ok=False)]
    if matched or legal_ex:
        return matched
    return [ex for ex in leg["illegal_examples"] if _sig_matches(ex, mods, op_shape, subset_ok=True)]

def _mma_role_kind(producer: str, consumer: str, p_root: str, c_root: str) -> Optional[str]:
    if p_root not in ("HMMA", "QMMA", "OMMA") or c_root != p_root:
        return None
    if " " not in producer.strip() or " " not in consumer.strip():
        return None
    p_regs = re.findall(r"\bR\d+\b", producer.upper())
    c_regs = re.findall(r"\bR\d+\b", consumer.upper())
    if not p_regs or len(c_regs) < 4:
        return None
    p_dst = p_regs[0]
    if p_dst == c_regs[3]:
        return "d_to_c"
    if p_dst in c_regs[1:3]:
        return "d_to_ab"
    return None

def _edge_matches_pair(
    edge: dict, p_root: str, p_full: str, producer: str, c_root: str, c_full: str, consumer: str
) -> bool:
    ep = str(edge.get("producer") or "")
    ec = str(edge.get("consumer") or "")
    p_ok = bool(re.search(rf"\b{re.escape(p_root)}\b", ep) or (p_full and re.search(rf"\b{re.escape(p_full)}\b", ep)))
    c_ok = bool(re.search(rf"\b{re.escape(c_root)}\b", ec) or (c_full and re.search(rf"\b{re.escape(c_full)}\b", ec)))
    # an edge whose consumer names a guard ("@P guard or @P BRA") is the predicate read through a guard, so a whole
    # row meets it only under that kind of guard: @P0 FFMA does, and BRA ... or @PT BRA ..., which read none, do not.
    # c_root has lost the guard, so it alone never decides a row. A bare mnemonic ("BRA") says nothing about a guard,
    # so it keeps the name match.
    if re.search(r"@U?P\b", ec) and " " in consumer.strip():
        guard = _row_guard(consumer)
        c_ok = bool(guard and re.search(rf"@{guard}\b", ec))
    if not (p_ok and c_ok):
        return False
    if p_root in ("HMMA", "QMMA", "OMMA") and c_root == p_root:
        has_f16 = ".F16" in p_full or ".F16" in c_full
        edge_f16 = "F16" in ep.upper() or "F16" in ec.upper()
        edge_f32 = "F32/S32" in ep.upper() or "F32/S32" in ec.upper()
        if edge_f16 and not has_f16:
            return False
        if edge_f32 and has_f16:
            return False
        role = _mma_role_kind(producer, consumer, p_root, c_root)
        if role == "d_to_ab" and "(A/B" not in ec:
            return False
        if role == "d_to_c" and "(A/B" in ec:
            return False
    elif "(A/B" in ec:
        return False
    return True

_STRIP_ROW_HEAD_RE = re.compile(
    r"^(?:\[\s*(?:NEW|\d+|0x[0-9a-fA-F]+)\s*\]\s*|/\*\s*[0-9a-fA-F]+\s*\*/\s*|"
    r"(?:0x[0-9a-fA-F]+|\d+)[:.]\s*)+"
)

_STRIP_SPAN_RE = re.compile(r"^\{[^{}]*\}\s*")

_STRIP_PRED_RE = re.compile(r"^@!?(?:U?P[0-6T]|PT|UPT|U?VP\w+)\s+")

def _parse_sass_row(line: str) -> Tuple[str, str, List[str]]:
    raw = (line or "").strip()
    s = raw.split("//", 1)[0].split("/*", 1)[0] if not raw.startswith("/*") else raw
    if s.startswith("/*"):
        s = _STRIP_ROW_HEAD_RE.sub("", s)
    s = _STRIP_ROW_HEAD_RE.sub("", s.strip()).strip()
    s = _STRIP_SPAN_RE.sub("", s).strip()
    s = _STRIP_PRED_RE.sub("", s).strip()
    head = s.split(None, 1)[0].rstrip(";").upper() if s else ""
    parts = [p for p in head.split(".") if p]
    root = parts[0] if parts else ""
    mods = parts[1:] if len(parts) > 1 else []
    return root, head, mods

_GUARD_RE = re.compile(r"^@!?(U?P)[0-6]\b")

def _row_guard(line: str) -> str:
    """``P`` or ``UP`` for a row guarded by a predicate register (``@P0``, ``@!UP1``), else ``""``: no guard,
    or ``@PT``, which reads no predicate."""
    s = _STRIP_ROW_HEAD_RE.sub("", (line or "").strip()).strip()
    m = _GUARD_RE.match(_STRIP_SPAN_RE.sub("", s).strip())
    return m.group(1) if m else ""

def _operand_kinds(line: str) -> str:
    raw = (line or "").strip().split("//", 1)[0].split("/*", 1)[0]
    if raw.startswith("/*"):
        raw = _STRIP_ROW_HEAD_RE.sub("", raw)
    s = _STRIP_ROW_HEAD_RE.sub("", raw.strip()).strip()
    s = _STRIP_SPAN_RE.sub("", s).strip()
    s = _STRIP_PRED_RE.sub("", s).strip().rstrip(";").strip()
    parts = s.split(None, 1)
    if len(parts) < 2:
        return ""
    kinds: List[str] = []
    for tok in parts[1].split(","):
        t = tok.strip().upper().lstrip("-~!|")
        if re.match(r"^(?:UR\d+|URZ)\b", t):
            kinds.append("UR")
        elif re.match(r"^(?:UP\d+|UPT)\b", t):
            kinds.append("UP")
        elif re.match(r"^(?:P\d+|PT)\b", t):
            kinds.append("P")
        elif re.match(r"^(?:R\d+|RZ)\b", t):
            kinds.append("R")
        elif ".H0_H0" in t or ".H1_H1" in t or re.match(r"^(?:0X[0-9A-F]+|-?\d+(?:\.\d+)?)$", t):
            kinds.append("I")
        elif "[" in t:
            kinds.append("M")
        else:
            kinds.append("?")
    return ",".join(kinds)

_WORDS_MEMO: Dict[Tuple[Optional[str], int], Tuple[dict, Dict[str, List[str]]]] = {}

_WORDS_MEMO_CAP = 16

def _recipe_words(arch: Optional[str], cat: dict) -> Dict[str, List[str]]:
    """``{WORD: [recipe ids in catalog order]}`` over the SASS, mechanism and title of each recipe of catalog
    ``cat`` on ``arch`` (every recipe when None). A word is a run of word characters, so an op is a key exactly
    when ``\\bOP\\b`` matches a recipe's text. It is built once per catalog and arch, so a search's hits look
    their op up instead of walking the whole catalog once per hit."""
    memo = _WORDS_MEMO.get((arch, id(cat)))
    if memo is not None and memo[0] is cat:
        return memo[1]
    words: Dict[str, List[str]] = {}
    for r in (cat.get("recipes") or ()):
        if arch and arch not in (r.get("arches") or ()):
            continue
        blob = " ".join([
            " ".join(r.get("sass_after") or ()),
            " ".join(r.get("sass_before") or ()),
            str(r.get("mechanism") or ""),
            str(r.get("title") or ""),
        ]).upper()
        for word in set(re.findall(r"\w+", blob)):
            words.setdefault(word, []).append(str(r.get("id")))
    if len(_WORDS_MEMO) >= _WORDS_MEMO_CAP:
        _WORDS_MEMO.clear()
    _WORDS_MEMO[(arch, id(cat))] = (cat, words)
    return words

def _recipes_for_op(op: str, arch: Optional[str], recipes_path: Optional[Path | str] = None) -> List[str]:
    return _recipe_words(arch, load_recipes(recipes_path)).get(op.upper(), [])

_SEARCH_MAX_CHARS = 256

def _search_terms(pattern: str) -> List[str]:
    q = (pattern or "").strip()
    if not q:
        raise ValueError("search pattern must be non-empty")
    if len(q) > _SEARCH_MAX_CHARS:
        raise ValueError(f"search pattern exceeds {_SEARCH_MAX_CHARS} characters")
    return [tok.lower() for tok in q.split() if tok]

def query_search(
    skim: dict,
    pattern: str,
    arch: Optional[str] = None,
    intent: Optional[str] = None,
    recipes_path: Optional[Path | str] = None,
) -> dict:
    terms = _search_terms(pattern)
    q = (pattern or "").strip()
    target = _resolve_arch(arch) if arch else None
    if intent is not None:
        intent = intent.strip().lower()
        if intent not in _INTENTS:
            raise ValueError(f"unknown intent {intent!r}; expected one of {', '.join(sorted(_INTENTS))}")
    recipe_words = _recipe_words(target, load_recipes(recipes_path)) if intent == "replace" else {}
    syns = skim.get("ptx_synonyms") or {}
    syn_ops: Dict[str, set] = {}
    for sk, mapped in syns.items():
        if isinstance(mapped, list):
            for mop in mapped:
                syn_ops.setdefault(str(mop).upper(), set()).add(sk.lower())

    hits = []
    for op, rec in skim["mnemonics"].items():
        if target and target not in rec["arches"]:
            continue
        used_arch, info = _pick_arch_record(rec, target or DEFAULT_ARCH)
        if target:
            mod_pool = set(info["mods"]) | set(info.get("op_mods") or ()) | set(info.get("pre_mods") or ())
            pipe_pool = {info["pipe"], info.get("exec_class") or ""}
        else:
            mod_pool = set()
            pipe_pool = set()
            for ar in rec["arches"].values():
                mod_pool.update(ar.get("mods") or ())
                mod_pool.update(ar.get("op_mods") or ())
                mod_pool.update(ar.get("pre_mods") or ())
                if ar.get("pipe"):
                    pipe_pool.add(ar["pipe"])
                if ar.get("exec_class"):
                    pipe_pool.add(ar["exec_class"])
        sil = info.get("silicon") or {}
        extra_text = " ".join([
            " ".join(rec.get("ptx_ops") or ()),
            " ".join(sorted(syn_ops.get(op.upper(), ()))),
            str(sil.get("coissue") or ""),
            str(sil.get("headroom") or ""),
            " ".join(str(x) for x in (sil.get("traps") or ())),
        ])
        hay = " ".join([
            op, rec["desc"], rec["formula"], rec["family"],
            " ".join(sorted(pipe_pool)), " ".join(sorted(mod_pool)),
            extra_text,
        ]).lower()
        if all(t in hay for t in terms):
            hit = {
                "op": op,
                "family": rec["family"],
                "desc": rec["desc"],
                "formula": rec["formula"],
                "arch_tag": _arch_tag(rec, skim["arches"]),
                "pipe": info["pipe"],
                "exec_class": info.get("exec_class"),
                "cad": info["cad"],
                "mods": info["mods"][:10],
            }
            if intent == "write":
                hit["canonical"] = (info.get("canonical") or [info.get("sample")])[:2]
                hit["pre_mods"] = info.get("pre_mods") or []
            elif intent == "schedule":
                hit["raw"] = info.get("raw")
                hit["rawx"] = info.get("rawx")
                hit["coissue"] = sil.get("coissue")
                hit["edges"] = sil.get("edges")
            elif intent == "replace":
                hit["headroom"] = sil.get("headroom")
                hit["recipes"] = recipe_words.get(op.upper(), [])[:4]
            hits.append(hit)
    rec_matches = []
    if intent == "replace" or not hits:
        for r in (load_recipes(recipes_path).get("recipes") or ()):
            if target and target not in (r.get("arches") or ()):
                continue
            rb = " ".join([
                str(r.get("id") or ""), str(r.get("title") or ""),
                " ".join(r.get("symptoms") or ()), str(r.get("mechanism") or ""),
            ]).lower()
            if all(t in rb for t in terms):
                rec_matches.append({"id": r["id"], "title": r["title"]})
    return {
        "schema": SCHEMA_VERSION,
        "kind": "search",
        "pattern": q,
        "arch": target,
        **({"intent": intent} if intent else {}),
        "count": len(hits),
        "hits": hits,
        **({"recipes": rec_matches} if rec_matches else {}),
    }

def query_line(
    skim: dict,
    line: str,
    arch: Optional[str] = None,
    recipes_path: Optional[Path | str] = None,
) -> dict:
    """Resolve one pasted SASS instruction line to its arch form, legality, co-issue, and edges."""
    target = _resolve_arch(arch)
    root, full_head, mods = _parse_sass_row(line)
    if not root:
        raise ValueError("could not parse an opcode from 'line'")
    if root not in skim["mnemonics"]:
        exact = next((k for k in skim["mnemonics"] if k.upper() == root), None)
        if exact is None:
            raise KeyError(f"unknown SASS mnemonic {root!r} in line {line!r}")
        root = exact
    rec = skim["mnemonics"][root]
    used_arch, info = _pick_arch_record(rec, target)
    present = target in rec["arches"]
    absent_on = [a for a in skim["arches"] if a not in rec["arches"]]

    valid_mods = set(info.get("mods") or ()) | set(info.get("op_mods") or ())
    unknown_mods = [m for m in mods if valid_mods and m not in valid_mods]

    vr_map = info.get("variant_rates") or {}
    vrate = vr_map.get(full_head)
    if not vrate and mods:
        # Match longest variant prefix
        best_k = max((k for k in vr_map if full_head.startswith(k + ".")), key=len, default=None)
        if best_k:
            vrate = vr_map[best_k]

    leg = info.get("legality") or {}
    op_shape = _operand_kinds(line)
    matched_illegal = _match_illegal(leg, mods, op_shape)

    edges = [
        e for e in (skim.get("pair_edges") or ())
        if _edge_matches_arch(e.get("arch"), target)
        and (re.search(rf"\b{re.escape(root)}\b", e.get("producer", ""))
             or re.search(rf"\b{re.escape(root)}\b", e.get("consumer", "")))
    ]
    sil = info.get("silicon") or {}
    return {
        "schema": SCHEMA_VERSION,
        "kind": "line",
        "input": line.strip(),
        "op": root,
        "full_opcode": full_head,
        "mods": mods,
        "unknown_mods": unknown_mods,
        "arch": target,
        "present": present,
        "source_arch": used_arch,
        "absent_on": absent_on,
        "family": rec["family"],
        "desc": rec["desc"],
        "formula": rec["formula"],
        "pipe": info.get("pipe"),
        "exec_class": info.get("exec_class"),
        "cad": info.get("cad"),
        "raw": info.get("raw"),
        "rawx": info.get("rawx"),
        "reuse": info.get("reuse"),
        "pre_mods": info.get("pre_mods") or [],
        **({"variant_rate": {"pipe": vrate[0], "peak": vrate[1]}} if vrate else {}),
        **({"legality": {
            "n_tested": leg.get("n_tested"),
            "n_illegal": leg.get("n_illegal"),
            "matched_illegal": matched_illegal,
            "illegal_examples": leg.get("illegal_examples", [])[:3],
            "legal_exceptions": leg.get("legal_exceptions", [])[:3],
        }} if leg else {}),
        **({"coissue": sil["coissue"]} if sil.get("coissue") else {}),
        **({"traps": sil["traps"]} if sil.get("traps") else {}),
        **({"headroom": sil["headroom"]} if sil.get("headroom") else {}),
        **({"canonical": info["canonical"]} if info.get("canonical") else {}),
        "edges": edges[:5],
        **({"ptx_ops": rec["ptx_ops"]} if rec.get("ptx_ops") else {}),
        "recipes": _recipes_for_op(root, target, recipes_path)[:4],
    }

def query_pair(
    skim: dict,
    producer: str,
    consumer: str,
    arch: Optional[str] = None,
) -> dict:
    """Resolve pairwise RAW / interlock / scoreboard readiness between two instructions or opcodes."""
    target = _resolve_arch(arch)
    p_root, p_full, _ = _parse_sass_row(producer)
    c_root, c_full, _ = _parse_sass_row(consumer)
    if not p_root or p_root not in skim["mnemonics"]:
        raise KeyError(f"unknown producer mnemonic in {producer!r}")
    if not c_root or c_root not in skim["mnemonics"]:
        raise KeyError(f"unknown consumer mnemonic in {consumer!r}")

    p_rec = skim["mnemonics"][p_root]
    c_rec = skim["mnemonics"][c_root]
    p_src, p_info = _pick_arch_record(p_rec, target)
    c_src, c_info = _pick_arch_record(c_rec, target)

    matched_edges = [
        e for e in (skim.get("pair_edges") or ())
        if _edge_matches_arch(e.get("arch"), target)
        and _edge_matches_pair(e, p_root, p_full, producer, c_root, c_full, consumer)
    ]

    # Also consult live timing/resolve.pair_readiness when full operand text is given and resolve.py is local.
    law_pair = None
    if (" " in producer.strip() and " " in consumer.strip()):
        mreg = re.search(r"\b(R\d+|UR\d+|P\d+|UP\d+)\b", producer.upper())
        if mreg:
            try:
                timing_dir = str(_repo_root() / "sass-isa" / "timing")
                if timing_dir not in sys.path and os.path.isdir(timing_dir):
                    sys.path.insert(0, timing_dir)
                import resolve as TR  # noqa: E402
                law_pair = TR.pair_readiness(target, producer, consumer, mreg.group(1))
            except Exception:
                law_pair = None

    p_cls = p_info.get("exec_class") or p_info.get("pipe")
    c_cls = c_info.get("exec_class") or c_info.get("pipe")
    protection = "stall"
    if matched_edges:
        protection = matched_edges[0].get("protection") or "stall"
        silicon_cy = matched_edges[0].get("cycles")
        note = matched_edges[0].get("hazard")
    elif p_cls in ("xu", "fp64_sm", "lsu_sm", "shfl_sm") or p_root in ("LDG", "LDS", "LDC", "LDSM", "SHFL", "MUFU", "F2F", "F2I", "I2F"):
        protection = "write_sb"
        silicon_cy = p_info.get("raw")
        note = f"{p_root} is variable-latency ({p_cls}): guard with a write scoreboard and DEPBAR/wait mask."
    elif p_cls == "uniform" and c_cls != "uniform":
        protection = "stall"
        silicon_cy = 6
        note = "Uniform ALU/LDCU -> vector consumer requires >= 6 cy on sm_120a (12 cy on B200 after LDCU/UIADD3 into VALU)."
    elif p_cls == c_cls:
        protection = "stall"
        silicon_cy = p_info.get("raw")
        note = f"Same-side forwarding ({p_cls}): {silicon_cy or 'check pipe'} cy stall."
    else:
        protection = "stall"
        silicon_cy = p_info.get("rawx") or ((p_info.get("raw") or 4) + 1 if p_info.get("raw") else None)
        note = f"Cross-side forwarding ({p_cls} -> {c_cls}): typically +1 cy over same-side RAW."

    return {
        "schema": SCHEMA_VERSION,
        "kind": "pair",
        "arch": target,
        "producer": {"input": producer, "op": p_root, "source_arch": p_src, "pipe": p_info.get("pipe"), "exec_class": p_cls},
        "consumer": {"input": consumer, "op": c_root, "source_arch": c_src, "pipe": c_info.get("pipe"), "exec_class": c_cls},
        "protection": protection,
        "silicon_cy": silicon_cy,
        "raw_same": p_info.get("raw"),
        "raw_cross": p_info.get("rawx"),
        "matched_edges": matched_edges,
        **({"law_pair": law_pair} if law_pair else {}),
        "note": note,
    }

def query_recipe(
    recipe: Optional[str] = None,
    arch: Optional[str] = None,
    recipes_path: Optional[Path | str] = None,
) -> dict:
    """Return one Ninja SASS recipe by id, search matches by keyword, or the index of all recipes."""
    target = _resolve_arch(arch) if arch else None
    cat = load_recipes(recipes_path)
    items = list(cat.get("recipes") or ())
    q = (recipe or "").strip()
    if not q or q.lower() in ("list", "index", "all"):
        rows = [
            {
                "id": r["id"],
                "title": r["title"],
                "arches": r.get("arches") or [],
                "symptoms": r.get("symptoms") or [],
                "contract": r.get("contract"),
            }
            for r in items
            if not target or target in (r.get("arches") or ())
        ]
        return {"schema": cat.get("schema", "kerneltools/sass-recipes@1"), "kind": "recipe_index", "arch": target, "recipes": rows}

    ql = q.lower()
    exact = next((r for r in items if str(r.get("id", "")).lower() == ql), None)
    if exact is not None:
        if target and target not in (exact.get("arches") or ()):
            raise ValueError(
                f"recipe {exact['id']!r} is not supported on {target} "
                f"(supported: {', '.join(exact.get('arches') or ())})"
            )
        return {"schema": cat.get("schema", "kerneltools/sass-recipes@1"), "kind": "recipe", "arch": target, "recipe": exact}

    terms = [t for t in ql.replace(",", " ").split() if t]
    scored = []
    for r in items:
        if target and target not in (r.get("arches") or ()):
            continue
        blob = " ".join([
            str(r.get("id") or ""), str(r.get("title") or ""),
            " ".join(r.get("symptoms") or ()), str(r.get("mechanism") or ""),
            " ".join(r.get("sass_after") or ()), str(r.get("notes") or ""),
        ]).lower()
        hits = sum(1 for t in terms if t in blob)
        if hits == len(terms):
            scored.append((0 if ql in str(r.get("id", "")).lower() else 1, r))
    if not scored:
        raise KeyError(f"no SASS recipe matching {recipe!r}; pass 'list' for all {len(items)} recipe ids")
    if len(scored) == 1:
        return {"schema": cat.get("schema", "kerneltools/sass-recipes@1"), "kind": "recipe", "arch": target, "recipe": scored[0][1]}
    scored.sort(key=lambda x: (x[0], x[1]["id"]))
    return {
        "schema": cat.get("schema", "kerneltools/sass-recipes@1"),
        "kind": "recipe_index",
        "query": q,
        "arch": target,
        "recipes": [
            {
                "id": r["id"],
                "title": r["title"],
                "arches": r.get("arches") or [],
                "symptoms": r.get("symptoms") or [],
            }
            for _, r in scored
        ],
    }

def startup_card_markdown(skim: dict, arch: Optional[str] = None) -> str:
    """Compact Tier-0 (<400 token) architecture & MCP workflow card for Inline SASS optimization."""
    target = _resolve_arch(arch)
    prof = (skim.get("arch_profiles") or {}).get(target) or {}
    smem_kb = f"~{int(prof['smem_max_bytes']) // 1024} KB SMEM" if prof.get("smem_max_bytes") else "SMEM per arch spec"
    lines = [
        f"# `{target}` Tier-0 SASS Startup Card",
        f"- **SM Limits:** {prof.get('warp_slots_per_sm', '?')} warps/SM, {prof.get('cta_slots_per_sm', '?')} CTAs/SM, "
        f"{smem_kb}, NO dual-issue (4 SMSPs/SM, in-order).",
        f"- **Regs & UR:** {prof.get('regs_usable_rule', 'R0..R(N-3) usable')} | UR cap `{prof.get('ur_software_cap', '?')}` SW (`UR{prof.get('ur_silicon_max', '?')}` silicon).",
        "- **Core Execution Classes:** `FMA` (1/cy, RAW 4/5) | `ALU Class A` (0.5/cy) | `Class B` (MOV/FMNMX/FSEL/F2FP/I2FP, verify side) | `XU` (MUFU/F2F/I2F 1/8cy + write SB) | `LSU` (0.5/SM/cy -> LDG.128) | `HMMA/OMMA` (16 cy/SMSP).",
        "- **4 Fatal Traps:** (1) `S0` costs 33-34 cy per instruction (60 for the first on sm_120a, more for FP64) & needs `Y`. (2) `Y` bit is active-low (caps 1 warp to 2 cy & clears `.reuse`). (3) Writes NEVER invalidate `.reuse` -> stale reads. (4) Never touch `R(N-2)`/`R(N-1)` or exceed UR cap.",
        f"- **On-Demand Lookups:** `isa_skim {{line: \"...\", arch: \"{target}\"}}` | `isa_skim {{producer: \"A\", consumer: \"B\", arch: \"{target}\"}}` | `isa_skim {{recipe: \"list\", arch: \"{target}\"}}` | `sass_diagnose` -> `sass_banks {{suggest: true}}` -> `sass_check` -> `sass_textedit {{edits: [...]}}`.",
    ]
    return "\n".join(lines) + "\n"

def _fmt_timing(cad: Any, raw: Any, rawx: Any) -> str:
    c = f"{cad}cy" if cad is not None else "-"
    if raw is not None and rawx is not None and rawx != raw:
        r = f"{raw}/{rawx}"
    elif raw is not None:
        r = str(raw)
    else:
        r = "-"
    return f"{c} / {r}"

def family_table_markdown(skim: dict, family_slug: str, arch: str = DEFAULT_ARCH) -> str:
    """Render the deterministic schema-backed Markdown table for one chapter."""
    data = query_family(skim, family_slug, arch=arch)
    lines = [
        f"<!-- GEN:FAMILY:{family_slug} -->",
        f"| Mnemonic | Arches | Pipe ({arch}) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in data["rows"]:
        pipe = row["pipe"] or "-"
        if not row["present"]:
            pipe = f"{pipe} (on {row['source_arch']})"
        timing = _fmt_timing(row["cad"], row["raw"], row["rawx"])
        mods = ", ".join(row["mods"][:8]) + (", ..." if len(row["mods"]) > 8 else "")
        forms = "; ".join(f"`{x}`" for x in row["forms"][:2]) or "-"
        summary = (row["formula"] or row["desc"] or "-").replace("|", "\\|")
        lines.append(
            f"| `{row['op']}` | {row['arch_tag']} | `{pipe}` | {timing} | {mods or '-'} | {forms} | {summary} |"
        )
    lines.append("<!-- /GEN -->")
    return "\n".join(lines)

def _variant_peak_line(vr: dict) -> str:
    """A line card's row for its form's pipes.json entry: the catalog's peak issue rate, in SASS warp
    instructions per SM per cycle (sass-isa/docs/PIPE_CATALOG.<arch>.md). Some catalog entries are measured and
    some are not, but none is a measurement of the pasted line, so the row says that and no more.
    kerneltools.sass_atlas.skim_markdown writes the same row."""
    peak = f"`{vr['peak']}` warp inst/SM/cy" if vr.get("peak") is not None else "none in the catalog"
    return (f"- **Variant catalog peak:** {peak} on pipe `{vr['pipe']}` "
            "(the pipes.json catalog's figure for this form, not a measurement of this line)")

def render_markdown(data: dict) -> str:
    kind = data["kind"]
    if kind == "index":
        lines = [
            f"# SASS ISA Skim Index ({data['arch']}, {data['total_mnemonics']} mnemonics)",
            "",
            "| Family | Key | On arch / Total | Summary |",
            "|---|---|---:|---|",
        ]
        for f in data["families"]:
            lines.append(f"| `{f['slug']}` | `{f['short']}` | {f['on_arch']} / {f['total']} | {f['summary']} |")
        lines.append("")
        lines.append("Architectures: " + ", ".join(
            f"`{a}` ({data['arch_meta'][a]['mnemonics']} ops / {data['arch_meta'][a]['variants']} variants)"
            for a in ALL_ARCHES
        ))
        return "\n".join(lines) + "\n"

    if kind == "family":
        fam = data["family"]
        lines = [
            f"# {fam['title']} (`{fam['slug']}`, {len(data['rows'])} mnemonics, target `{data['arch']}`)",
            "",
            fam["summary"],
            "",
            "| Mnemonic | Arches | Pipe | Cadence / RAW | Key Modifiers | Operand Forms | Formula / Summary |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in data["rows"]:
            pipe = row["pipe"] or "-"
            if not row["present"]:
                pipe = f"{pipe} ({row['source_arch']})"
            timing = _fmt_timing(row["cad"], row["raw"], row["rawx"])
            mods = ", ".join(row["mods"][:8]) + (", ..." if len(row["mods"]) > 8 else "")
            forms = "; ".join(f"`{x}`" for x in row["forms"][:2]) or "-"
            summary = (row["formula"] or row["desc"] or "-").replace("|", "\\|")
            lines.append(
                f"| `{row['op']}` | {row['arch_tag']} | `{pipe}` | {timing} | {mods or '-'} | {forms} | {summary} |"
            )
        return "\n".join(lines) + "\n"

    if kind == "op":
        d = data["detail"]
        status_note = f" (absent on `{data['arch']}`; showing `{data['source_arch']}`)" if not data["present"] else ""
        lines = [
            f"# `{data['op']}` — {data['desc']}{status_note}",
            "",
            f"- **Family:** `{data['family']}` | **Formula:** `{data['formula'] or data['desc']}`",
            f"- **Pipe (`{data['source_arch']}`):** `{d['pipe']}` (`{d.get('exec_class', d['pipe'])}`) | **Cadence:** `{d['cad']}` cy/op | **Peak:** `{d['peak']}` inst/SM/cy | **RAW same/cross:** `{d['raw']}` / `{d['rawx']}` cy | **Reuse bit:** `{d['reuse']}` | **Timing status:** `{d['status']}`",
            f"- **Instruction modifiers:** {', '.join(f'`{m}`' for m in d['mods']) or 'none'}",
            f"- **Operand modifiers:** {', '.join(f'`{m}`' for m in d['op_mods']) or 'none'}",
            f"- **Pre-modifiers:** {', '.join(f'`{m}`' for m in (d.get('pre_mods') or ())) or 'none'}",
            f"- **Operand forms:** {'; '.join(f'`{x}`' for x in d['forms']) or 'none'}",
            f"- **Canonical / Sample:** `{(d.get('canonical') or [d['sample']])[0]}`",
        ]
        if data.get("ptx_ops"):
            lines.append(f"- **Common PTX:** {', '.join(f'`{x}`' for x in data['ptx_ops'])}")
        sil = d.get("silicon") or {}
        if sil.get("coissue"):
            lines.append(f"- **Co-issue:** {sil['coissue']}")
        if sil.get("traps"):
            lines.append(f"- **Traps:** {'; '.join(str(t) for t in sil['traps'])}")
        if d.get("legality") and d["legality"].get("n_illegal"):
            leg = d["legality"]
            lines.append(
                f"- **Silicon legality (`{data['source_arch']}`):** {leg['n_illegal']}/{leg['n_tested']} illegal"
                + (f" (e.g. `{leg['illegal_examples'][0]}`)" if leg.get("illegal_examples") else "")
            )
        lines.extend([
            "",
            "| Arch | Present | Pipe | Class | Cadence | RAW | Variants |",
            "|---|---|---|---|---:|---:|---:|",
        ])
        for a, ar in data["arches"].items():
            lines.append(
                f"| `{a}` | {'yes' if ar.get('present', True) else 'no'} | `{ar.get('pipe') or '-'}` | "
                f"`{ar.get('exec_class') or '-'}` | "
                f"{ar.get('cad') if ar.get('cad') is not None else '-'} | "
                f"{ar.get('raw') if ar.get('raw') is not None else '-'} | "
                f"{ar.get('variants', '-')} |"
            )
        return "\n".join(lines) + "\n"

    if kind == "line":
        lines = [
            f"# Line Card `{data['full_opcode']}` (`{data['arch']}`)",
            f"- **Mnemonic:** `{data['op']}` ({data['family']}) | **Present:** `{'yes' if data['present'] else 'no (showing ' + data['source_arch'] + ')'}`",
            f"- **Pipe / Class:** `{data['pipe']}` / `{data.get('exec_class', '-')}` | **Cadence:** `{data['cad']}` cy | **RAW same/cross:** `{data['raw']}`/`{data['rawx']}` cy | **Reuse:** `{data['reuse']}`",
        ]
        if data.get("unknown_mods"):
            lines.append(f"- **WARNING Unknown Modifiers:** {', '.join(f'`{m}`' for m in data['unknown_mods'])}")
        if data.get("variant_rate"):
            lines.append(_variant_peak_line(data["variant_rate"]))
        if data.get("coissue"):
            lines.append(f"- **Co-issue:** {data['coissue']}")
        if data.get("traps"):
            lines.append(f"- **Traps:** {'; '.join(data['traps'])}")
        if data.get("legality") and data["legality"].get("matched_illegal"):
            lines.append(f"- **ILLEGAL ON SILICON:** {', '.join(data['legality']['matched_illegal'])}")
        if data.get("canonical"):
            lines.append(f"- **Canonical:** `{data['canonical'][0]}`")
        if data.get("recipes"):
            lines.append(f"- **Recipes:** {', '.join(f'`{r}`' for r in data['recipes'])}")
        if data.get("edges"):
            lines.append("- **Key Edges:** " + "; ".join(
                f"{e['producer']} -> {e['consumer']}: {e['cycles']}cy ({e['protection']})"
                for e in data["edges"]
            ))
        return "\n".join(lines) + "\n"

    if kind == "pair":
        p, c = data["producer"], data["consumer"]
        lines = [
            f"# Pair Readiness (`{data['arch']}`): `{p['op']}` -> `{c['op']}`",
            f"- **Protection:** `{data['protection']}` | **Silicon cycles:** `{data['silicon_cy']}` | **Same/Cross RAW:** `{data['raw_same']}` / `{data['raw_cross']}`",
            f"- **Pipes:** `{p['pipe']}` (`{p['exec_class']}`) -> `{c['pipe']}` (`{c['exec_class']}`)",
            f"- **Rule:** {data['note']}",
        ]
        if data.get("matched_edges"):
            for e in data["matched_edges"]:
                lines.append(f"- **Edge:** {e['producer']} -> {e['consumer']} = `{e['cycles']}` cy ({e['protection']}) — {e['hazard']}")
        return "\n".join(lines) + "\n"

    if kind == "recipe_index":
        lines = [f"# Ninja SASS Recipes ({len(data['recipes'])})", ""]
        for r in data["recipes"]:
            lines.append(f"- `{r['id']}` ({', '.join(r.get('arches') or ())}): {r['title']}")
        return "\n".join(lines) + "\n"

    if kind == "recipe":
        r = data["recipe"]
        lines = [
            f"# Recipe `{r['id']}`: {r['title']}",
            f"- **Arches:** {', '.join(f'`{a}`' for a in r.get('arches') or ())} | **Contract:** `{r.get('contract')}`",
            f"- **Symptoms:** {', '.join(f'`{s}`' for s in r.get('symptoms') or ())}",
            f"- **Limits:** {r.get('losing_regime') or '-'}",
            "```sass",
            *(r.get("sass_after") or ()),
            "```",
        ]
        return "\n".join(lines) + "\n"

    if kind == "startup":
        return str(data["markdown"])

    if kind == "diff":
        lines = [
            f"# ISA Delta: `{data['arch_a']}` -> `{data['arch_b']}`",
            "",
            f"- **Added ({len(data['added'])}):** " + (", ".join(f"`{x['op']}`" for x in data["added"]) or "none"),
            f"- **Removed ({len(data['removed'])}):** " + (", ".join(f"`{x['op']}`" for x in data["removed"]) or "none"),
            f"- **Modified ({len(data['changed'])}):**",
        ]
        for ch in data["changed"][:40]:
            parts = []
            for k, v in ch["diffs"].items():
                parts.append(f"{k}: {v}")
            lines.append(f"  - `{ch['op']}`: {'; '.join(parts)}")
        return "\n".join(lines) + "\n"

    if kind == "search":
        lines = [f"# ISA Search: `{data['pattern']}` ({data['count']} hits)", ""]
        for h in data["hits"][:60]:
            lines.append(
                f"- `{h['op']}` ({h['family']}, {h['arch_tag']}, `{h['pipe']}`): {h['desc']} — `{h['formula']}`"
            )
        return "\n".join(lines) + "\n"

    return json.dumps(data, indent=2) + "\n"

_GEN_RE = re.compile(r"<!-- GEN:FAMILY:([a-z0-9_]+) -->.*?<!-- /GEN -->", re.S)

_ARCH_GEN_RE = re.compile(r"<!-- GEN:ARCH_MATRIX -->.*?<!-- /GEN -->", re.S)

_ARCH_NOTES: Dict[str, Tuple[str, str]] = {
    "sm_75": ("Turing", "Independent thread scheduling (`BSSY`/`BSYNC`), tensor `HMMA.884`/`IMMA`, uniform datapath (`U*`)."),
    "sm_80": ("Ampere", "`BF16`, `TF32`, `DMMA`, async copy `LDGSTS`, `ARRIVES`, `REDUX`, `S2UR`."),
    "sm_89": ("Ada Lovelace", "FP8 conversions (`Q*`/`F2FP`), `QMMA`, optical-flow/dual-FP32 throughput shifts."),
    "sm_90a": ("Hopper", "Cluster DSMEM (`ISBERD`/`ISBEWR`), `WGMMA`/`GMMA`, `UTMA*`/`TMA*`, `SYNCS` mbarrier, `CGAERRBAR`."),
    "sm_100a": ("Blackwell B200", "5th-gen `tcgen05` (`UTC*`/`LDTM`/`STTM`/`ACQBULK`), `FFMA2`/`FADD2`/`FMUL2`, `QFMA4`/`QMUL4`, `LDG.256`."),
    "sm_103a": ("Blackwell B300", "B200 plus 96-B swizzle, `K=96` (`UTCOMMA.BLOCK16`), slow `IMMA`/FP64-div shifts."),
    "sm_120a": ("Blackwell GeForce / GB202", "`OMMA.SF` block-scaled warp MMA, no `tcgen05`, `MOV` on FMA pipe, 16B shared."),
}

def arch_matrix_markdown(skim: dict) -> str:
    """Render the generated `<!-- GEN:ARCH_MATRIX -->` Markdown table from live `arch_meta`."""
    lines = [
        "<!-- GEN:ARCH_MATRIX -->",
        "| Arch | Generation | Mnemonics | Variants | Notable ISA Milestones |",
        "|---|---|---:|---:|---|",
    ]
    for arch in skim["arches"]:
        meta = skim["arch_meta"][arch]
        gen, notes = _ARCH_NOTES.get(arch, (arch, "-"))
        lines.append(f"| `{arch}` | {gen} | {meta['mnemonics']} | {meta['variants']} | {notes} |")
    lines.append("<!-- /GEN -->")
    return "\n".join(lines)

def sync_chapters(skim: dict, chapters_dir: Optional[Path | str] = None) -> List[str]:
    """Update generated `<!-- GEN:... -->` blocks in chapter files."""
    cdir = Path(chapters_dir) if chapters_dir else default_chapters_dir()
    updated = []
    idx_path = cdir / "00_index.md"
    if idx_path.is_file():
        idx_text = idx_path.read_text(encoding="utf-8")
        if "<!-- GEN:ARCH_MATRIX -->" in idx_text:
            new_idx = _ARCH_GEN_RE.sub(lambda _m: arch_matrix_markdown(skim), idx_text)
            if new_idx != idx_text:
                idx_path.write_text(new_idx, encoding="utf-8")
                updated.append(idx_path.name)
    for fam in skim["families"]:
        path = cdir / f"{fam['slug']}.md"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        block = family_table_markdown(skim, fam["slug"])
        if f"<!-- GEN:FAMILY:{fam['slug']} -->" in text:
            new_text = _GEN_RE.sub(lambda m: family_table_markdown(skim, m.group(1)), text)
        else:
            new_text = text.rstrip() + "\n\n" + block + "\n"
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")
            updated.append(path.name)
    return updated
