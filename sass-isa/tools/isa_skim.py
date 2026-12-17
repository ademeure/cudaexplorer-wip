#!/usr/bin/env python3
"""Fast, compact, schema-backed ISA skim tool for agents and the viewer API.

Hot-path queries (`index`, `family`, `op`, `diff`, `search`, `line`, `pair`, `recipe`) read the
prebuilt `skim.json` digest using only the Python standard library. The build, drift-check,
chapter-sync and doc-verification paths (`--build`, `--check`, `--sync-chapters`, `--verify-doc`)
work from the live `sass-isa/schemas/<arch>/schema.json` and `pipes.json`, `timing/law.json`,
`viewer/descriptions.json`, `tools/isa_atlas_glossary.json` and the curated silicon notes in
`tools/isa_silicon_facts.json`. Run `--build` after any of those change, and `--check` to see
whether the shipped digest is stale.
"""

from __future__ import annotations

import argparse
import functools
import gzip

import json

import os

import re

import subprocess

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

_RESERVED_RE = re.compile(r"^(?:\?\?\?\d*|INVALID\d*|UNKNOWN\d*|RESERVED\d*)$")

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

# Concise semantic formulas for mnemonics absent from isa_atlas_glossary.json.
EXTRA_FORMULAS: Dict[str, str] = {
    "ACQBULK": "wait until bulk release state completes",
    "ACQSHMINIT": "wait until shared-memory initialization completes",
    "AL2P": "D = physical address of attribute A",
    "ALD": "D = attr[A]",
    "ARRIVES": "arrive on async mbarrier for LDGSTS",
    "AST": "attr[A] = B",
    "ATOMS": "D = shared[addr]; shared[addr] = op(D, B)",
    "B2R": "D = barrier_state(B)",
    "BGMMA": "D = popc(A ^ B) + C (warpgroup)",
    "BMMA": "D = popc(A ^ B) + C (warp tile)",
    "BMOV": "B_dst = B_src",
    "BMSK": "D = ((1 << B) - 1) << A",
    "BPT": "trigger breakpoint / trap",
    "BREAK": "break convergence barrier B",
    "BRX": "PC += reg_offset",
    "BRXU": "PC += ur_offset",
    "BSSY": "set convergence barrier B to target",
    "BSYNC": "wait on convergence barrier B",
    "CALL": "call subroutine target",
    "CCTL": "cache maintenance on addr",
    "CCTLL": "local cache maintenance on addr",
    "CCTLT": "texture cache maintenance",
    "CGAERRBAR": "cluster error barrier",
    "CLMAD": "D = carry_less_mul(A, B) ^ C",
    "CREDUX": "UD = coupled_reduce(A)",
    "CS2UR": "UD = special_reg_64",
    "CSMTEST": "Pd = mask_test(Pa, imm, Ps)",
    "DEPBAR": "wait until scoreboard <= N",
    "ELECT": "Pd = one_active_lane()",
    "ENDCOLLECTIVE": "end collective mask region",
    "ERRBAR": "wait for prior memory/error completion",
    "F2IP": "D = pack_int(A, B)",
    "FCHK": "Pd = range_check(A, B)",
    "FENCE": "memory ordering fence at scope",
    "FHADD": "D = f32(f16(A) + f16(B))",
    "FHADD2": "D.xy = f32_pair(A.xy + B.xy)",
    "FHFMA": "D = f32(A * B) + C",
    "FHFMA2": "D.xy = f32_pair(A.xy * B.xy + C.xy)",
    "FHMUL2": "D.xy = f32_pair(A.xy * B.xy)",
    "FMNMX3": "D = minmax3(A, B, C)",
    "FOOTPRINT": "D = texture_footprint(coords)",
    "FSEL": "D = Ps ? A : B (float)",
    "FSET": "D = (A cmp B) ? 0xffffffff : 0",
    "FSWZADD": "D = A + swizzle_add(B)",
    "GETLMEMBASE": "D = local_mem_base",
    "HGMMA": "D = A * B + C (warpgroup FP16/BF16)",
    "HMNMX2": "D.xy = minmax(A.xy, B.xy)",
    "HSET2": "D.xy = (A.xy cmp B.xy) mask",
    "I2FP": "D = pack_fp(int_to_fp(A), int_to_fp(B))",
    "I2IP": "D = pack_int(A, B)",
    "IDP": "D = dot4(A, B) + C",
    "IGMMA": "D = A * B + C (warpgroup INT8)",
    "ISBERD": "D = shared_buf[addr]",
    "ISBEWR": "shared_buf[addr] = A",
    "JMP": "PC = target",
    "JMX": "PC = reg_target",
    "JMXU": "PC = ur_target",
    "KILL": "kill thread",
    "LDGDEPBAR": "order prior LDGSTS onto depbar",
    "LDGMC": "D = multicast_reduce_global[addr]",
    "LDTM": "D = tmem[addr]",
    "LDTRAM": "D = tram[addr]",
    "LEPC": "D = current_PC",
    "MATCH": "D = lane_mask(A == other_lanes)",
    "MEMBAR": "memory barrier at scope",
    "MOV64IUR": "D:D+1 = 64-bit imm / UR pair",
    "MOVM": "D = transpose_or_expand(A)",
    "NANOSLEEP": "sleep for ~A ns",
    "OMMA": "D = A * B + C (warp FP4/MXFP4)",
    "OUT": "emit graphics output",
    "P2R": "D = pack(predicates)",
    "PIXLD": "D = pixel_load(addr)",
    "PMTRIG": "emit perfmon trigger",
    "PREEXIT": "signal dependent grid pre-exit",
    "QADD4": "D.b3210 = A.b3210 + B.b3210 (4xFP8)",
    "QFMA4": "D.b3210 = A.b3210 * B.b3210 + C.b3210",
    "QGMMA": "D = A * B + C (warpgroup FP8)",
    "QMUL4": "D.b3210 = A.b3210 * B.b3210 (4xFP8)",
    "QSPC": "Pd = query_space(addr)",
    "R2P": "P_mask = unpack(A)",
    "RED": "mem[addr] = op(mem[addr], B)",
    "REDAS": "dsmem[addr] = op(dsmem[addr], B)",
    "REDUX": "UD = warp_reduce(A)",
    "RET": "return from subroutine",
    "RPCMOV": "D = return_PC",
    "SETCTAID": "set CTA id register",
    "SETLMEMBASE": "set local_mem_base = A",
    "STAS": "dsmem[addr] = A (async + mbar)",
    "STL": "local[addr] = A",
    "STS": "shared[addr] = A",
    "STTM": "tmem[addr] = A",
    "SUATOM": "D = surf_atom(surf, coords, B)",
    "SULD": "D = surf_load(surf, coords)",
    "SUQUERY": "D = surf_query(surf)",
    "SURED": "surf_reduce(surf, coords, B)",
    "SUST": "surf_store(surf, coords, A)",
    "SYNCS": "mbarrier op on shared[addr]",
    "SYNCSU": "mbarrier op on uniform shared[addr]",
    "TEX": "D = texture(tex, coords)",
    "TLD": "D = texel_load(tex, coords)",
    "TLD4": "D = tex_gather4(tex, coords)",
    "TMML": "D = tex_mipmap_level(tex, coords)",
    "TXD": "D = texture_grad(tex, coords, ddx, ddy)",
    "TXQ": "D = texture_query(tex)",
    "UBLKCP": "async 1D bulk copy (g<->s or s->s)",
    "UBLKL2CCTL": "L2 cache prefetch/control for bulk copy",
    "UBLKPF": "async 1D bulk prefetch to L2",
    "UBLKRED": "async 1D bulk reduction",
    "UBMSK": "UD = ((1 << UB) - 1) << UA",
    "UBREV": "UD = bit_reverse(UA)",
    "UCCTL": "uniform cache control",
    "UCGABAR_ARV": "arrive on CGA cluster barrier",
    "UCGABAR_WAIT": "wait on CGA cluster barrier",
    "UCLEA": "UD = const_lea(UA, UB, shift)",
    "UF2F": "UD = convert_fp(UA)",
    "UF2FP": "UD = pack_fp(UA, UB)",
    "UF2I": "UD = fp_to_int(UA)",
    "UF2IP": "UD = pack_int(fp_to_int(UA), fp_to_int(UB))",
    "UFADD": "UD = UA + UB (uniform FP32)",
    "UFFMA": "UD = UA * UB + UC (uniform FP32)",
    "UFHADD": "UD = f32(f16(UA) + f16(UB))",
    "UFHFMA": "UD = f32(UA * UB) + UC",
    "UFLO": "UD = leading_one(UA)",
    "UFMNMX": "UD = UPs ? min(UA, UB) : max(UA, UB)",
    "UFMUL": "UD = UA * UB (uniform FP32)",
    "UFRND": "UD = round(UA) (uniform FP32)",
    "UFSEL": "UD = UPs ? UA : UB (uniform float)",
    "UFSET": "UD = (UA cmp UB) ? 0xffffffff : 0",
    "UFSETP": "UPd = (UA cmp UB) op UPs",
    "UGETNEXTWORKID": "UD = next_work_id",
    "UI2F": "UD = int_to_fp(UA)",
    "UI2FP": "UD = pack_fp(int_to_fp(UA), int_to_fp(UB))",
    "UI2I": "UD = sat_convert_int(UA)",
    "UI2IP": "UD = pack_sat_int(UA, UB)",
    "UIABS": "UD = |UA|",
    "UIMNMX": "UD = UPs ? min(UA, UB) : max(UA, UB)",
    "ULDC": "UD = const[bank][offset]",
    "ULEPC": "UD = current_PC",
    "UMEMSETS": "async initialize shared memory",
    "UP2UR": "UD = pack(UP)",
    "UPLOP3": "UPd = LUT(UPa, UPb, UPc)",
    "UPOPC": "UD = popcount(UA)",
    "UPRMT": "UD = byte_permute(UA, UB, UC)",
    "UR2UP": "UP_mask = unpack(UA)",
    "UREDGR": "uniform async global reduction with release",
    "USEL": "UD = UPs ? UA : UB",
    "USETMAXREG": "reallocate warp register budget",
    "USETSHMSZ": "set shared memory window size",
    "USGXT": "UD = sign_extend(UA, UB)",
    "USTGR": "uniform global store with release",
    "USYNCS": "uniform mbarrier op",
    "UTCATOMSWS": "atomic on tcgen05 SW state",
    "UTCBAR": "tcgen05 commit arrival on mbarrier",
    "UTCCP": "async copy smem -> TMEM",
    "UTCHMMA": "tcgen05 MMA (FP16/BF16/TF32)",
    "UTCIMMA": "tcgen05 MMA (INT8, sm_100a)",
    "UTCOMMA": "tcgen05 MMA (FP4/MXFP4)",
    "UTCQMMA": "tcgen05 MMA (FP8/MXFP8)",
    "UTCSHIFT": "shift columns/lanes in TMEM",
    "UTMACCTL": "TMA tensor-map cache control",
    "UTMACMDFLUSH": "commit pending TMA bulk group",
    "UTMAL2CCTL": "TMA L2 cache control",
    "UTMALDG": "TMA tensor load global -> shared",
    "UTMAPF": "TMA tensor prefetch to L2",
    "UTMAREDG": "TMA tensor reduction shared -> global",
    "UTMASTG": "TMA tensor store shared -> global",
    "UTRACEEVENT": "emit uniform trace event",
    "UVIADD": "UD = packed_add(UA, UB)",
    "UVIMNMX": "UD = packed_minmax(UA, UB)",
    "UVIRTCOUNT": "read/update virtual resource counter",
    "VABSDIFF": "D = |A - B| (+ C)",
    "VABSDIFF4": "D = sum4(|A.b - B.b|) + C",
    "VHMNMX": "D.xy = minmax3(A.xy, B.xy, C.xy)",
    "VIADD": "D = packed_add(A, B, C)",
    "VIADDMNMX": "D = minmax(A + B, C)",
    "VIMNMX": "D = packed_minmax(A, B)",
    "VIMNMX3": "D = packed_minmax3(A, B, C)",
    "VISET": "D = packed_cmp(A, B)",
    "VOTEU": "UPd, UD = warp_vote(Ps)",
    "WARPGROUP": "warpgroup arrive / wait / sync",
    "WARPGROUPSET": "set warpgroup arrival count",
    "WARPSYNC": "converge threads in mask",
    "YIELD": "hint warp scheduler to yield",
    "__HIR0X1C0": "internal HIR opcode 0x1C0",
    "__HIR0X1D0": "internal HIR opcode 0x1D0",
    "__HIR0X1E0": "internal HIR opcode 0x1E0",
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

def default_facts_path() -> Path:
    return _repo_root() / "sass-isa" / "tools" / "isa_silicon_facts.json"



def _clean_sample(sample: Optional[str]) -> str:
    if not sample:
        return ""
    s = sample.strip()
    if s.startswith("@P0 "):
        s = s[4:]
    elif s.startswith("@UP0 "):
        s = s[5:]
    if s.endswith(" ;"):
        s = s[:-2]
    elif s.endswith(";"):
        s = s[:-1]
    return " ".join(s.split()).strip()


def _is_bad_sample(sample: Optional[str]) -> bool:
    if not sample:
        return True
    s = sample.strip()
    if not s or _RESERVED_RE.search(s) or "INVALID" in s or "???" in s:
        return True
    # Odd quad/wide GPR base in randomly fuzzed disasms (e.g. HMMA R3, ... or LDG.128 R5, ...).
    up = s.upper()
    head = up.lstrip("@!UPT0123456789 ").split(None, 1)[0]
    root = head.split(".", 1)[0]
    if root in ("HMMA", "QMMA", "OMMA", "IMMA", "DMMA"):
        m = re.search(r"\bR(\d+)\b", up)
        if m and int(m.group(1)) % 2 != 0:
            return True
    if any(w in head for w in (".128", ".U128", ".S128", ".256", ".U256", ".S256")):
        m = re.search(r"\bR(\d+)\b", up)
        if m and int(m.group(1)) % 4 != 0:
            return True
    return False


_PRE_MOD_SYMBOLS: Dict[str, str] = {
    "cNEG": "-",
    "cABS": "|.|",
    "cNOT": "~",
    "cINV": "!",
}


def _add_group_tokens(g: Optional[dict], target: set, *, per_component: bool) -> None:
    if not isinstance(g, dict):
        return
    if not g.get("bits") and (g.get("start") is None or g.get("len") is None):
        return
    faithful = bool(g.get("faithful"))
    compound = bool(g.get("compound"))
    for name in (g.get("values") or {}).values():
        s = str(name or "")
        if not s:
            continue
        if not faithful and _RESERVED_RE.fullmatch(s):
            continue
        for part in s.split("."):
            if not part:
                continue
            if per_component and not compound and not faithful and _RESERVED_RE.fullmatch(part):
                continue
            up = part.upper()
            if not _RESERVED_RE.fullmatch(up):
                target.add(up)


def _add_flag_tokens(
    f: Optional[dict],
    target: set,
    *,
    operand_level: bool,
    pre_target: Optional[set] = None,
) -> None:
    if not isinstance(f, dict):
        return
    if not operand_level and f.get("status") == "ignored":
        return
    if operand_level and f.get("bits") and f.get("values"):
        fg = dict(f)
        fg["faithful"] = True
        _add_group_tokens(fg, target, per_component=False)
        return
    name = f.get("name")
    if not name:
        return
    sname = str(name)
    if operand_level and sname in _PRE_MOD_SYMBOLS:
        if pre_target is not None:
            pre_target.add(_PRE_MOD_SYMBOLS[sname])
        return
    for part in sname.split("."):
        up = part.upper()
        if up and not _RESERVED_RE.fullmatch(up):
            target.add(up)


def _add_post_tokens(items: Iterable[Any], target: set) -> None:
    for tok in items or ():
        s = tok.get("token") if isinstance(tok, dict) else tok
        for part in str(s or "").split("."):
            up = part.upper()
            if up and not _RESERVED_RE.fullmatch(up):
                target.add(up)


def _extract_tokens(variant: dict) -> Tuple[List[str], List[str], List[str]]:
    inst_toks: set = set()
    op_toks: set = set()
    pre_toks: set = set()
    for g in variant.get("modifier_groups") or ():
        _add_group_tokens(g, inst_toks, per_component=True)
    for f in variant.get("flags") or ():
        _add_flag_tokens(f, inst_toks, operand_level=False)
    for t in variant.get("constant_modifiers") or ():
        for part in str(t or "").split("."):
            up = part.upper()
            if up and not _RESERVED_RE.fullmatch(up):
                inst_toks.add(up)
    for cm in variant.get("conditional_modifiers") or ():
        for part in str((cm or {}).get("token") or "").split("."):
            up = part.upper()
            if up and not _RESERVED_RE.fullmatch(up):
                inst_toks.add(up)

    for o in variant.get("operands") or ():
        if o.get("emit") == "never" and not o.get("emit_force_when"):
            continue
        _add_group_tokens(o.get("modifier_group"), op_toks, per_component=False)
        for g in o.get("extra_modifier_groups") or ():
            _add_group_tokens(g, op_toks, per_component=False)
        for f in o.get("flags") or ():
            _add_flag_tokens(f, op_toks, operand_level=True, pre_target=pre_toks)
        _add_post_tokens(o.get("constant_post") or (), op_toks)
        for sub in o.get("sub_operands") or ():
            _add_group_tokens(sub.get("modifier_group"), op_toks, per_component=False)
            for g in sub.get("extra_modifier_groups") or ():
                _add_group_tokens(g, op_toks, per_component=False)
            for f in sub.get("flags") or ():
                _add_flag_tokens(f, op_toks, operand_level=True, pre_target=pre_toks)
            _add_post_tokens(sub.get("constant_post") or (), op_toks)
    return sorted(inst_toks), sorted(op_toks), sorted(pre_toks)


def _timing_fields(law: dict, pipe_entry: dict) -> dict:
    def _val(key: str) -> Any:
        ent = law.get(key)
        return ent.get("value") if isinstance(ent, dict) else None

    pipe = _val("pipe") or pipe_entry.get("pipe") or ""
    if pipe.startswith("pipe_"):
        pipe = pipe[5:]
    return {
        "pipe": pipe,
        "pipe_label": _val("pipe_label") or pipe,
        "cat": pipe_entry.get("category") or "",
        "cad": _val("cadence"),
        "peak": _val("peak") or pipe_entry.get("peak_inst_per_sm_cy"),
        "raw": _val("raw_same"),
        "rawx": _val("raw_cross"),
        "pg": _val("pred_guard"),
        "rel": _val("release"),
        "status": (law.get("cadence") or {}).get("status") or "catalog",
    }


def _infer_exec_class(op: str, pipe: str, arch: str, fact: Optional[dict]) -> str:
    if fact and fact.get("exec_class"):
        by_arch = fact.get("exec_class_by_arch") or {}
        if arch in by_arch:
            return str(by_arch[arch])
        return str(fact["exec_class"])
    if op in ("HMMA", "QMMA", "OMMA", "DMMA", "IMMA", "BMMA", "HGMMA", "QGMMA", "IGMMA", "BGMMA",
              "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCIMMA"):
        return "tensor"
    if op in ("DADD", "DMUL", "DFMA", "DSETP"):
        return "fp64_sm" if arch in ("sm_120a", "sm_103a") else "fp64"
    if op in ("MUFU", "F2F", "F2I", "I2F", "I2I", "POPC", "FLO", "BREV", "UF2F", "UF2I", "UI2F", "UI2I"):
        return "xu"
    if op in ("SHFL",):
        return "shfl_sm"
    if op in ("FFMA2", "FADD2", "FMUL2", "HFMA2", "HADD2", "HMUL2"):
        return "fma_both" if arch in ("sm_120a", "sm_100a", "sm_103a") else pipe or "fma"
    if op in ("MOV", "FMNMX", "VIADD", "FSEL", "SEL", "FSETP", "ISETP", "IADD", "CS2R") and arch == "sm_120a":
        return "alu_steered_b"
    if op in ("FFMA", "FADD", "FMUL", "FHFMA", "FHADD"):
        return "fma_steered" if arch == "sm_120a" else (pipe or "fma")
    if op.startswith("U"):
        return "uniform"
    if op in ("LDG", "LD", "STG", "ST", "LDS", "STS", "LDL", "STL", "LDSM", "STSM", "LDGSTS",
              "ATOM", "ATOMG", "ATOMS", "RED", "REDG"):
        return "lsu_sm" if arch in ("sm_120a", "sm_100a", "sm_103a") else (pipe or "lsu")
    if pipe == "alu":
        return "alu_heavy"
    return pipe or "other"


def _load_legality_by_op(schema_arch_dir: Path) -> Dict[str, dict]:
    p = schema_arch_dir / "silicon_legality.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    verdicts = raw.get("verdicts") or {}
    grouped: Dict[str, dict] = {}
    for vk, ent in verdicts.items():
        if not isinstance(ent, dict):
            continue
        text = str(ent.get("text") or "")
        op = text.split(None, 1)[0].split(".", 1)[0].strip().upper()
        if not op:
            m = re.match(r"^(?:\d+\.)?([A-Z0-9_]+?)_", str(vk))
            op = m.group(1) if m else ""
        if not op:
            continue
        g = grouped.setdefault(op, {
            "n_tested": 0,
            "n_illegal": 0,
            "illegal_examples": [],
            "legal_exceptions": [],
            "_illegal_tk": set(),
            "_legal_tk": set(),
        })
        st = str(ent.get("status") or "")
        if "settings" in ent and isinstance(ent["settings"], list):
            g["n_tested"] += int(ent.get("n_tested") or len(ent["settings"]))
            g["n_illegal"] += int(ent.get("n_illegal") or 0)
            for s in ent["settings"]:
                if not isinstance(s, dict):
                    continue
                tk = str(s.get("text_key") or s.get("tokens") or "")
                sst = s.get("status")
                if sst == "sm-illegal" and tk and tk not in g["_illegal_tk"]:
                    g["_illegal_tk"].add(tk)
                    g["illegal_examples"].append(tk)
                elif sst == "legal" and tk and tk not in g["_legal_tk"] and st == "mixed":
                    g["_legal_tk"].add(tk)
                    g["legal_exceptions"].append(tk)
        else:
            g["n_tested"] += int(ent.get("n_tested") or 1)
            if st == "sm-illegal":
                g["n_illegal"] += int(ent.get("n_illegal") or 1)
                tk = str(ent.get("text_key") or text.split(None, 1)[0])
                if tk and tk not in g["_illegal_tk"]:
                    g["_illegal_tk"].add(tk)
                    g["illegal_examples"].append(tk)
    out: Dict[str, dict] = {}
    for op, g in grouped.items():
        if g["n_illegal"] > 0 or g["legal_exceptions"]:
            out[op] = {
                "n_tested": g["n_tested"],
                "n_illegal": g["n_illegal"],
                **({"illegal_examples": g["illegal_examples"]} if g["illegal_examples"] else {}),
                **({"legal_exceptions": g["legal_exceptions"]} if g["legal_exceptions"] else {}),
            }
    return out


def _variant_rates_by_op(pipes: dict) -> Dict[str, Dict[str, list]]:
    """{base op: {variant: [pipe, peak]}} from pipes.json's dotted keys (BAR.SYNC, F2F.BF16.F64), the one
    source of an opcode's pipe (the NCU census prior is not one)."""
    by_op: Dict[str, Dict[str, list]] = {}
    for full_op, entry in pipes.items():
        if "." not in full_op or not isinstance(entry, dict):
            continue
        pipe = (entry.get("pipe") or "").removeprefix("pipe_")
        peak = entry.get("peak_inst_per_sm_cy")
        if pipe or peak is not None:
            by_op.setdefault(full_op.split(".", 1)[0].upper(), {})[full_op] = [pipe, peak]
    return by_op


def _unreadable_variant_keys(vrates_by_op: Dict[str, Dict[str, list]], variant_tokens: Dict[str, List[set]]) -> List[str]:
    """The pipes.json dotted keys that no disassembled line can meet. query_line gives a line a key's peak when
    the line's opcode is the key or starts with the key and a dot, so a key whose op has no variant on this arch,
    or whose modifiers no one variant of its op carries, meets no line. A key whose modifiers one variant carries
    but never prints first and in that order also meets none, and this test does not find it."""
    out = []
    for op, keys in sorted(vrates_by_op.items()):
        for key in sorted(keys):
            toks = {t.upper() for t in key.split(".")[1:] if t}
            if op not in variant_tokens:
                out.append(f"pipes.json key {key} meets no line: no {op} variant")
            elif not any(toks <= vt for vt in variant_tokens[op]):
                missing = sorted(toks - set().union(*variant_tokens[op]))
                why = (f"no {op} variant carries {', '.join(missing)}" if missing
                       else f"no one {op} variant carries {', '.join(sorted(toks))} together")
                out.append(f"pipes.json key {key} meets no line: {why}")
    return out


def _load_rw_by_op(schema_arch_dir: Path) -> Dict[str, str]:
    p = schema_arch_dir / "rw_annotations.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    best: Dict[str, str] = {}
    for vk, ent in raw.items():
        if not isinstance(ent, dict):
            continue
        ops = ent.get("operands") or []
        if not ops:
            continue
        m = re.match(r"^(?:\d+\.)?([A-Z0-9_]+?)_", str(vk))
        if not m:
            continue
        op = m.group(1).upper()
        if op in best:
            continue
        w = [f"o{o.get('idx', i)}" for i, o in enumerate(ops) if isinstance(o, dict) and o.get("w")]
        r = [f"o{o.get('idx', i)}" for i, o in enumerate(ops) if isinstance(o, dict) and o.get("r")]
        if w or r:
            parts = []
            if w:
                parts.append("W:" + ",".join(w))
            if r:
                parts.append("R:" + ",".join(r))
            best[op] = " ".join(parts)
    return best


def _load_ptx_ops(sass_isa: Path) -> Dict[str, List[str]]:
    """Each mnemonic's five most frequent PTX sources, from the viewer's default schema (sm_103a)."""
    p = (sass_isa / "schema.json").resolve().parent / "ptx_correlation.json.gz"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
    except Exception:
        return {}
    s2p = raw.get("sass_to_ptx") or {}
    out: Dict[str, List[str]] = {}
    for op, counts in s2p.items():
        if isinstance(counts, dict) and counts:
            top = [k for k, _ in sorted(counts.items(), key=lambda kv: (-int(kv[1]), kv[0]))[:5]]
            out[op.upper()] = top
    return out


def build_skim(
    schemas_dir: Optional[Path | str] = None,
    descriptions_path: Optional[Path | str] = None,
    glossary_path: Optional[Path | str] = None,
    timing_law_path: Optional[Path | str] = None,
    facts_path: Optional[Path | str] = None,
    warnings: Optional[List[str]] = None,
) -> dict:
    """Build the full `sass-isa/isa-skim@2` digest from live schemas and sidecars. Each pipes.json dotted key
    that no disassembled line can meet is appended to ``warnings``, as "<arch>: <why>", when it is a list."""
    sass_isa = _repo_root() / "sass-isa"
    schemas_root = Path(schemas_dir) if schemas_dir else sass_isa / "schemas"
    desc_path = Path(descriptions_path) if descriptions_path else sass_isa / "viewer" / "descriptions.json"
    gloss_path = Path(glossary_path) if glossary_path else sass_isa / "tools" / "isa_atlas_glossary.json"
    law_path = Path(timing_law_path) if timing_law_path else sass_isa / "timing" / "law.json"
    f_path = Path(facts_path) if facts_path else default_facts_path()

    timing_dir = str(sass_isa / "timing")
    if timing_dir not in sys.path:
        sys.path.insert(0, timing_dir)

    import resolve as TR  # noqa: E402

    descriptions = json.loads(desc_path.read_text(encoding="utf-8"))
    glossary = json.loads(gloss_path.read_text(encoding="utf-8"))
    op_gloss = glossary.get("opcodes") or {}
    facts = json.loads(f_path.read_text(encoding="utf-8")) if f_path.is_file() else {}
    fact_forms = facts.get("forms") or {}
    ptx_ops_map = _load_ptx_ops(sass_isa)
    law_ref = str(law_path)

    mnemonics: Dict[str, dict] = {}
    arch_meta: Dict[str, dict] = {}
    all_seen_ops = set()

    for arch in ALL_ARCHES:
        arch_dir = schemas_root / arch
        schema = json.loads((arch_dir / "schema.json").read_text(encoding="utf-8"))
        pipes = json.loads((arch_dir / "pipes.json").read_text(encoding="utf-8"))
        legality_by_op = _load_legality_by_op(arch_dir)
        vrates_by_op = _variant_rates_by_op(pipes)
        rw_by_op = _load_rw_by_op(arch_dir)

        by_base: Dict[str, List[dict]] = {}
        variants = schema.get("variants") or {}
        items = variants.values() if isinstance(variants, dict) else variants
        for v in items:
            base = v.get("base_name") or v.get("mnemonic")
            if base:
                by_base.setdefault(base, []).append(v)
        arch_meta[arch] = {
            "variants": len(variants),
            "mnemonics": len(by_base),
        }
        all_seen_ops.update(by_base.keys())
        variant_tokens: Dict[str, List[set]] = {}   # op -> each variant's instruction modifiers

        for op, vlist in sorted(by_base.items()):
            if op not in FAMILY_MAP:
                raise ValueError(f"{arch}: mnemonic {op!r} is missing from FAMILIES partition")
            rec = mnemonics.setdefault(
                op,
                {
                    "family": FAMILY_MAP[op],
                    "desc": descriptions.get(op, ""),
                    "formula": (op_gloss.get(op) or {}).get("formula") or EXTRA_FORMULAS.get(op, ""),
                    **({"ptx_ops": ptx_ops_map[op]} if op in ptx_ops_map else {}),
                    "arches": {},
                },
            )
            inst_mods = set()
            op_mods = set()
            pre_mods = set()
            forms = []
            seen_forms = set()
            reuse = False
            sample = ""
            fallback_sample = ""
            for v in vlist:
                if v.get("reuse_gate_bit") is not None:
                    reuse = True
                it, ot, pt = _extract_tokens(v)
                variant_tokens.setdefault(op, []).append(set(it))
                inst_mods.update(it)
                op_mods.update(ot)
                pre_mods.update(pt)
                sig = ", ".join(o.get("kind", "?") for o in v.get("operands", []))
                if sig not in seen_forms:
                    seen_forms.add(sig)
                    forms.append(sig)
                raw_s = v.get("sample_disasm")
                if raw_s:
                    cs = _clean_sample(raw_s)
                    if not fallback_sample:
                        fallback_sample = cs
                    if not sample and not _is_bad_sample(cs):
                        sample = cs

            pipe_entry = pipes.get(op) if isinstance(pipes.get(op), dict) else {}
            law = TR.resolve(arch, op, path=law_ref, root=str(schemas_root))
            tf = _timing_fields(law, pipe_entry)

            fact = fact_forms.get(op)
            if fact and fact.get("arches") and arch not in fact["arches"]:
                fact = None
            canon_list: List[str] = []
            if fact:
                by_a = fact.get("canonical_by_arch") or {}
                raw_c = by_a.get(arch) if arch in by_a else fact.get("canonical")
                if isinstance(raw_c, str):
                    canon_list = [raw_c]
                elif isinstance(raw_c, list):
                    canon_list = [str(x) for x in raw_c if x]
            if canon_list:
                sample = canon_list[0]
            elif not sample:
                sample = fallback_sample

            raw_vr = vrates_by_op.get(op) or {}
            variant_rates = {
                fk: val for fk, val in sorted(raw_vr.items())
                if fk != op and (val[0] != tf["pipe"] or val[1] != tf["peak"])
            }
            if len(variant_rates) > 24:
                variant_rates = dict(list(variant_rates.items())[:24])

            silicon: Dict[str, Any] = {}
            if fact:
                for sk in ("coissue", "edges", "traps", "headroom", "bank_note", "reuse_slots", "operands"):
                    if sk in fact and fact[sk]:
                        silicon[sk] = fact[sk]

            a_entry: Dict[str, Any] = {
                "pipe": tf["pipe"],
                "pipe_label": tf["pipe_label"],
                "exec_class": _infer_exec_class(op, tf["pipe"], arch, fact),
                "cad": tf["cad"],
                "peak": tf["peak"],
                "raw": tf["raw"],
                "rawx": tf["rawx"],
                "pg": tf["pg"],
                "rel": tf["rel"],
                "status": tf["status"],
                "reuse": reuse,
                "variants": len(vlist),
                "mods": sorted(inst_mods),
                "op_mods": sorted(op_mods),
                "pre_mods": sorted(pre_mods),
                "forms": forms[:5],
                "sample": sample,
            }
            if canon_list:
                a_entry["canonical"] = canon_list
            if op in legality_by_op:
                a_entry["legality"] = legality_by_op[op]
            if variant_rates:
                a_entry["variant_rates"] = variant_rates
            if op in rw_by_op:
                a_entry["rw"] = rw_by_op[op]
            if silicon:
                a_entry["silicon"] = silicon
            rec["arches"][arch] = a_entry

        if warnings is not None:
            warnings.extend(f"{arch}: {w}" for w in _unreadable_variant_keys(vrates_by_op, variant_tokens))

    missing_partition = sorted(set(FAMILY_MAP) - all_seen_ops)
    if missing_partition:
        raise ValueError(f"FAMILIES contains unknown mnemonics not in any schema: {missing_partition}")
    missing_desc = sorted(op for op in all_seen_ops if not descriptions.get(op))
    if missing_desc:
        raise ValueError(f"descriptions.json is missing mnemonics: {missing_desc}")

    families_meta = []
    for fam in FAMILIES:
        families_meta.append({
            "slug": fam["slug"],
            "short": fam["short"],
            "title": fam["title"],
            "summary": fam["summary"],
            "count": len(fam["mnemonics"]),
            "mnemonics": list(fam["mnemonics"]),
        })

    return {
        "schema": SCHEMA_VERSION,
        "arches": list(ALL_ARCHES),
        "arch_meta": arch_meta,
        "families": families_meta,
        "provenance": facts.get("provenance") or {},
        "arch_profiles": facts.get("arch_profiles") or {},
        "pair_edges": facts.get("pair_edges") or [],
        "ptx_synonyms": facts.get("ptx_synonyms") or {},
        "known_wrong": facts.get("known_wrong") or [],
        "mnemonics": {k: mnemonics[k] for k in sorted(mnemonics)},
    }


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


_FENCE_RE = re.compile(r"```(sass|cuda)\n(.*?)```", re.S)
_LINE_RE = re.compile(
    r"^\s*(?:@!?U?P(?:T|\d+|VP\d+|UVP\d+)\s+)?"
    r"([A-Z_][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)\b(.*)$"
)
_CTRL_SPAN_RE = re.compile(r"\{[SYWRB0-9,\-\s!]+\}")
_ARCH_HINT_RE = re.compile(r"\b(sm_(?:75|80|89|90a|100a|103a|120a))\b")
_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    # A chapter may name only the public boundary, so a private machine's boundary name never reaches readers.
    ("private boundary instruction leak", re.compile(r'boundary\s*:\s*["\'](?!modal["\'])[^"\'\n]+["\']')),
    ("unverified 24-cy ISETP myth", re.compile(r"24-cy\s+ISETP|24-cycle\s+safe\s+floor", re.I)),
)


def _extract_inline_sass_blocks(code: str) -> List[str]:
    """Extract `__sass__(...) { ... }` bodies with balanced parentheses and braces."""
    blocks: List[str] = []
    i = 0
    n = len(code)
    while i < n:
        m = re.search(r"\b__sass__\s*\(", code[i:])
        if not m:
            break
        pos = i + m.end() - 1
        # Scan balanced (...) header
        depth = 0
        in_str: Optional[str] = None
        while pos < n:
            ch = code[pos]
            if in_str:
                if ch == "\\" and pos + 1 < n:
                    pos += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch in ('"', "'"):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        pos += 1
                        break
            pos += 1
        while pos < n and code[pos] in " \t\r\n":
            pos += 1
        if pos >= n or code[pos] != "{":
            i = pos + 1
            continue
        # Scan balanced { ... } body
        bstart = pos + 1
        bdepth = 0
        in_str = None
        in_lc = False
        in_bc = False
        while pos < n:
            ch = code[pos]
            nxt = code[pos + 1] if pos + 1 < n else ""
            if in_lc:
                if ch == "\n":
                    in_lc = False
            elif in_bc:
                if ch == "*" and nxt == "/":
                    in_bc = False
                    pos += 2
                    continue
            elif in_str:
                if ch == "\\" and pos + 1 < n:
                    pos += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch == "/" and nxt == "/":
                    in_lc = True
                    pos += 2
                    continue
                if ch == "/" and nxt == "*":
                    in_bc = True
                    pos += 2
                    continue
                if ch in ('"', "'"):
                    in_str = ch
                elif ch == "{":
                    bdepth += 1
                elif ch == "}":
                    bdepth -= 1
                    if bdepth == 0:
                        blocks.append(code[bstart:pos])
                        pos += 1
                        break
            pos += 1
        i = pos
    return blocks


def _extract_sass_lines_with_hints(code: str, lang: str) -> List[Tuple[str, List[str]]]:
    """Return `(clean_sass_line, line_arch_hints)` pairs extracted from a code fence."""
    out: List[Tuple[str, List[str]]] = []
    if lang == "cuda":
        body = "\n".join(_extract_inline_sass_blocks(code))
    else:
        body = code
    for raw in body.splitlines():
        if "schematic" in raw.lower():
            continue
        line_hints = _ARCH_HINT_RE.findall(raw)
        s = raw.split("//", 1)[0].split("/*", 1)[0].strip()
        if not s or s.endswith(":") or s.startswith(".") or s.startswith("#") or s.startswith("/*"):
            continue
        s = _CTRL_SPAN_RE.sub("", s).rstrip(";").strip()
        if s and _LINE_RE.match(s):
            out.append((s, line_hints))
    return out


def _normalize_inline_for_asm(line: str) -> Optional[str]:
    """Normalize `__sass__` `$var`, virtual regs (`V0`/`EV0`/`Q0`/`VP0`), `desc[AUTO]`, and labels."""
    s = line.strip()
    if any(tok in s for tok in ("<", ">", "nD", "OP", "...", "?", "N-")):
        return None
    if re.search(r"\b[A-Za-z_]*\[[^\]]*\$[^\]]*\]", s):
        s = re.sub(r"\[[^\]]*\]", "[UR4]", s)
    s = re.sub(r"desc\s*\[\s*AUTO\s*\]", "desc[UR4]", s, flags=re.I)
    # Virtual registers (ev0/ov0/v0/d0/q0/uv0/vp0/uvp0) and $var.quad_idx selectors
    s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.[0-3]\b", r"$\1", s)
    s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.H(\d+)\b", r"R4.H\2", s)
    s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.B(\d+)\b", r"R4.B\2", s)
    s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.64\b", "R4.64", s)
    s = re.sub(r"\bEV(\d+)\b", lambda m: f"R{4 + 2 * (int(m.group(1)) % 10)}", s)
    s = re.sub(r"\bOV(\d+)\b", lambda m: f"R{5 + 2 * (int(m.group(1)) % 10)}", s)
    s = re.sub(r"\bQ(\d+)\b", lambda m: f"R{4 + 4 * (int(m.group(1)) % 8)}", s)
    s = re.sub(r"\bD(\d+)\b", lambda m: f"R{4 + 2 * (int(m.group(1)) % 12)}", s)
    s = re.sub(r"\bV(\d+)\b", lambda m: f"R{4 + (int(m.group(1)) % 24)}", s)
    s = re.sub(r"\bUV(\d+)\b", lambda m: f"UR{4 + (int(m.group(1)) % 16)}", s)
    s = re.sub(r"\bUVP(\d+)\b", lambda m: f"UP{int(m.group(1)) % 6}", s)
    s = re.sub(r"\bVP(\d+)\b", lambda m: f"P{int(m.group(1)) % 6}", s)
    head = s.split(None, 1)[0].upper()
    if head.startswith(("HMMA", "QMMA", "OMMA")):
        s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "R4", s)
    elif head.startswith(("U",)):
        s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "UR4", s)
    else:
        ctr = [0]

        def _rep(_m: re.Match) -> str:
            idx = ctr[0]
            ctr[0] += 1
            return f"R{4 + 2 * (idx % 6)}"

        s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", _rep, s)
    s = re.sub(r"%[A-Za-z_][A-Za-z0-9_]*", "0x20", s)
    s = re.sub(
        r"\b(BRA(?:\.[A-Z0-9]+)*\s+(?:!?U?P(?:\d+|T),\s*)?)"
        r"(?!-?0x|-?\d|!?U?P(?:\d+|T)\b)[A-Za-z_][A-Za-z0-9_]*\b",
        r"\g<1>0x20",
        s,
    )
    s = re.sub(
        r"\b(BSSY(?:\.[A-Z0-9]+)*\s+B\d+,\s*)(?!-?0x|-?\d)[A-Za-z_][A-Za-z0-9_]*\b",
        r"\g<1>0x20",
        s,
    )
    return s


def _verify_sass_line(skim: dict, line: str, arch_hints: Sequence[str]) -> Optional[str]:
    m = _LINE_RE.match(line)
    if not m:
        return None
    head = m.group(1)
    parts = head.split(".")
    op = parts[0]
    if op not in skim["mnemonics"]:
        return f"unknown SASS mnemonic {op!r} in line {line!r}"
    rec = skim["mnemonics"][op]
    arches = [a for a in arch_hints if a in rec["arches"]] if arch_hints else list(rec["arches"])
    if not arches:
        return f"mnemonic {op!r} is absent on target arch(es) {arch_hints} in line {line!r}"
    valid_mods = set()
    for a in arches:
        valid_mods.update(rec["arches"][a]["mods"])
    for tok in parts[1:]:
        if tok in valid_mods:
            continue
        if tok in ("nD", "OP", "ND"):
            continue
        return f"modifier {tok!r} not in schema for {op} on {arches} in line {line!r}"
    return None


def _batch_assemble_check(by_arch: Dict[str, List[Tuple[str, str]]]) -> List[str]:
    """Verify concrete SASS lines with `sass-isa/regen-rs/target/{fast,pinned,release,debug}/sass assemble`."""
    if not any(by_arch.values()):
        return []
    troot = _repo_root() / "sass-isa" / "regen-rs" / "target"
    sass_bin = next((troot / prof / "sass" for prof in ("fast", "pinned", "release", "debug") if (troot / prof / "sass").is_file()), None)
    if sass_bin is None:
        return ["missing Rust sass binary under sass-isa/regen-rs/target/{fast,pinned,release,debug}/sass; cannot verify doc SASS lines"]

    def _run_slice(schema: Path, arch: str, chunk: List[Tuple[str, str]], out: List[str]) -> None:
        if not chunk:
            return
        res = subprocess.run(
            [str(sass_bin), "assemble", str(schema), *[p[1] for p in chunk]],
            text=True,
            capture_output=True,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode == 0 and "FAIL:" not in combined:
            return
        top_lines = [ln for ln in combined.splitlines() if ln and not ln[0].isspace()]
        if len(top_lines) == len(chunk) and any(ln.startswith("FAIL:") for ln in top_lines):
            for (origin, asm_txt), out_ln in zip(chunk, top_lines):
                if out_ln.startswith("FAIL:"):
                    out.append(f"{origin} ({arch}): failed Rust assembler on {asm_txt!r}: {out_ln}")
            return
        if len(chunk) == 1:
            origin, asm_txt = chunk[0]
            fail_line = next((ln.strip() for ln in combined.splitlines() if "FAIL:" in ln), "")
            msg = fail_line or (combined.strip().splitlines()[0] if combined.strip() else f"exit code {res.returncode}")
            out.append(f"{origin} ({arch}): failed Rust assembler on {asm_txt!r}: {msg}")
            return
        mid = len(chunk) // 2
        _run_slice(schema, arch, chunk[:mid], out)
        _run_slice(schema, arch, chunk[mid:], out)

    errors: List[str] = []
    for arch, pairs in sorted(by_arch.items()):
        schema = _repo_root() / "sass-isa" / "schemas" / arch / "schema.json"
        if schema.is_file() and pairs:
            _run_slice(schema, arch, pairs, errors)
    return errors


def _verify_markdown_doc(skim: dict, fname: str, raw: str, by_arch: Dict[str, List[Tuple[str, str]]]) -> List[str]:
    errors: List[str] = []
    for label, pat in _FORBIDDEN_PATTERNS:
        if pat.search(raw):
            errors.append(f"{fname}: leaked forbidden {label}")
    for m in _FENCE_RE.finditer(raw):
        lang, code = m.group(1), m.group(2)
        fence_hints = _ARCH_HINT_RE.findall(code)
        for sline, line_hints in _extract_sass_lines_with_hints(code, lang):
            hints = line_hints or fence_hints
            err = _verify_sass_line(skim, sline, hints)
            if err:
                errors.append(f"{fname}: {err}")
                continue
            head_op = _parse_sass_row(sline)[0]
            rec = skim["mnemonics"].get(head_op) or {}
            present = rec.get("arches") or {}
            cand_arches = [a for a in (hints or ("sm_120a", "sm_100a", "sm_103a")) if a in present]
            if not cand_arches and present:
                cand_arches = [next(iter(present))]
            if cand_arches:
                try:
                    linfo = query_line(skim, sline, arch=cand_arches[0])
                    bad_leg = (linfo.get("legality") or {}).get("matched_illegal") or []
                    if bad_leg:
                        errors.append(f"{fname} ({cand_arches[0]}): documented sm-illegal form {sline!r}: {bad_leg}")
                        continue
                except (KeyError, ValueError):
                    pass
                norm = _normalize_inline_for_asm(sline)
                if norm:
                    by_arch.setdefault(cand_arches[0], []).append((fname, norm))
    return errors


def verify_chapters(
    skim: dict,
    chapters_dir: Optional[Path | str] = None,
    max_bytes: int = 28 * 1024,
) -> List[str]:
    """Verify chapter completeness, generated tables, byte budget, recipes, and SASS blocks."""
    cdir = Path(chapters_dir) if chapters_dir else default_chapters_dir()
    errors: List[str] = []
    expected_chapters = ["00_index.md"] + [f"{f['slug']}.md" for f in skim["families"]] + ["10_inline_sass_idioms.md"]
    covered_ops: Dict[str, List[str]] = {}
    by_arch_asm: Dict[str, List[Tuple[str, str]]] = {}

    for fname in expected_chapters:
        p = cdir / fname
        if not p.is_file():
            errors.append(f"missing chapter {fname}")
            continue
        raw = p.read_text(encoding="utf-8")
        nbytes = len(raw.encode("utf-8"))
        if nbytes > max_bytes:
            errors.append(f"{fname}: {nbytes} bytes exceeds {max_bytes}-byte budget")
        if fname == "00_index.md":
            am = _ARCH_GEN_RE.search(raw)
            if not am:
                errors.append("00_index.md: missing <!-- GEN:ARCH_MATRIX --> block")
            elif am.group(0) != arch_matrix_markdown(skim):
                errors.append("00_index.md: generated arch matrix is out of sync with skim.json")
        if fname.startswith(("01_", "02_", "03_", "04_", "05_", "06_", "07_", "08_", "09_")):
            slug = fname[:-3]
            expected_block = family_table_markdown(skim, slug)
            m = _GEN_RE.search(raw)
            if not m:
                errors.append(f"{fname}: missing <!-- GEN:FAMILY:{slug} --> block")
            elif m.group(0) != expected_block:
                errors.append(f"{fname}: generated family table is out of sync with skim.json")
            for op_match in re.finditer(r"^\| `([A-Z0-9_]+)` \|", m.group(0) if m else "", re.M):
                covered_ops.setdefault(op_match.group(1), []).append(fname)

        errors.extend(_verify_markdown_doc(skim, fname, raw, by_arch_asm))

    recipes_file = cdir / "recipes.json"
    if recipes_file.is_file():
        rraw = recipes_file.read_text(encoding="utf-8")
        for label, pat in _FORBIDDEN_PATTERNS:
            if pat.search(rraw):
                errors.append(f"recipes.json: leaked forbidden {label}")
        rdata = json.loads(rraw)
        for rec in rdata.get("recipes") or ():
            rid = rec.get("id", "?")
            rarches = rec.get("arches") or ["sm_120a"]
            for sraw in rec.get("sass_after") or ():
                if "schematic" in sraw.lower():
                    continue
                lhints = _ARCH_HINT_RE.findall(sraw)
                s = _CTRL_SPAN_RE.sub("", sraw.split("//", 1)[0].split("/*", 1)[0].strip()).rstrip(";").strip()
                if not s or s.endswith(":") or s.startswith("."):
                    continue
                norm = _normalize_inline_for_asm(s)
                if not norm:
                    continue
                target_arches = lhints or [a for a in rarches if a in ("sm_120a", "sm_100a", "sm_103a")]
                for ta in target_arches[:1]:
                    by_arch_asm.setdefault(ta, []).append((f"recipes.json:{rid}", norm))

    errors.extend(_batch_assemble_check(by_arch_asm))

    expected_all = set(skim["mnemonics"])
    missing = sorted(expected_all - set(covered_ops))
    extra = sorted(set(covered_ops) - expected_all)
    dups = {op: fs for op, fs in covered_ops.items() if len(fs) > 1}
    if missing:
        errors.append(f"missing mnemonics in chapters 01-09: {missing}")
    if extra:
        errors.append(f"extra unknown mnemonics in chapters 01-09: {extra}")
    if dups:
        errors.append(f"duplicate mnemonics across chapters: {dups}")
    return errors


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fast schema-backed ISA skim tool")
    ap.add_argument("cmd", nargs="?", choices=("index", "family", "op", "diff", "search", "line", "pair", "recipe", "startup"))
    ap.add_argument("arg1", nargs="?")
    ap.add_argument("arg2", nargs="?")
    ap.add_argument("--skim", help="Path to prebuilt skim.json")
    ap.add_argument("--arch", default=None, help="Target SM arch (default sm_120a)")
    ap.add_argument("--all-arches", action="store_true", help="Include full per-arch detail for op")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    ap.add_argument("--families", action="store_true", help="List all 9 ISA families")
    ap.add_argument("--family", dest="opt_family", help="Show one family table")
    ap.add_argument("--op", dest="opt_op", help="Show one opcode card")
    ap.add_argument("--diff", nargs=2, metavar=("ARCH_A", "ARCH_B"), help="Compare two arches")
    ap.add_argument("--search", dest="opt_search", help="Search mnemonics/modifiers/formulas")
    ap.add_argument("--intent", help="Search focus (write, schedule, replace)")
    ap.add_argument("--line", dest="opt_line", help="Inspect one pasted SASS instruction row")
    ap.add_argument("--producer", help="Producer SASS instruction/mnemonic for pair check")
    ap.add_argument("--consumer", help="Consumer SASS instruction/mnemonic for pair check")
    ap.add_argument("--recipe", dest="opt_recipe", help="Inspect or list Ninja SASS recipes")
    ap.add_argument("--startup", action="store_true", help="Print Tier-0 startup card for --arch")
    ap.add_argument("--build", action="store_true", help="Build skim.json from live schemas")
    ap.add_argument("--out", help="Output path for --build (defaults to studio/kerneltools/.../skim.json)")
    ap.add_argument("--sync-chapters", action="store_true", help="Update generated tables in atlas chapters")
    ap.add_argument("--verify-doc", nargs="?", const="DEFAULT", help="Verify atlas chapters or a markdown doc")
    ap.add_argument("--check", action="store_true", help="Fail if skim.json or chapters are stale")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    a = ap.parse_args(argv)

    if a.build:
        warnings: List[str] = []
        skim = build_skim(warnings=warnings)
        out = Path(a.out) if a.out else (Path(a.skim) if a.skim else default_skim_path())
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(skim, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
        print(f"wrote {out} ({out.stat().st_size:,} bytes, {len(skim['mnemonics'])} mnemonics, "
              f"{len(warnings)} pipes.json keys meet no line)")
        return 0

    if a.check:
        live = build_skim()
        skim_path = Path(a.skim) if a.skim else default_skim_path()
        if not skim_path.is_file():
            print(f"missing {skim_path}", file=sys.stderr)
            return 1
        disk = json.loads(skim_path.read_text(encoding="utf-8"))
        if json.dumps(live, sort_keys=True) != json.dumps(disk, sort_keys=True):
            print(f"{skim_path} is stale: run isa_skim.py --build", file=sys.stderr)
            return 1
        errs = verify_chapters(disk)
        if errs:
            print("\n".join(errs), file=sys.stderr)
            return 1
        print(f"isa_skim check OK: {len(disk['mnemonics'])} mnemonics x {len(disk['arches'])} arches")
        return 0

    skim = load_skim(a.skim)

    if a.sync_chapters:
        changed = sync_chapters(skim)
        print("updated:" if changed else "already up to date", ", ".join(changed))
        return 0

    if a.verify_doc is not None:
        if a.verify_doc == "DEFAULT":
            errs = verify_chapters(skim)
        else:
            p = Path(a.verify_doc)
            if p.is_dir():
                errs = verify_chapters(skim, p)
            else:
                raw = p.read_text(encoding="utf-8")
                by_arch_asm: Dict[str, List[Tuple[str, str]]] = {}
                errs = _verify_markdown_doc(skim, p.name, raw, by_arch_asm)
                errs.extend(_batch_assemble_check(by_arch_asm))
        if errs:
            print("\n".join(errs), file=sys.stderr)
            return 1
        print("isa_skim verify-doc OK")
        return 0

    data: Optional[dict] = None
    if a.startup or a.cmd == "startup":
        md = startup_card_markdown(skim, a.arch)
        data = {"schema": SCHEMA_VERSION, "kind": "startup", "arch": _resolve_arch(a.arch), "markdown": md}
    elif a.opt_line or a.cmd == "line":
        data = query_line(skim, a.opt_line or a.arg1 or "", a.arch)
    elif (a.producer and a.consumer) or a.cmd == "pair":
        p_txt = a.producer or a.arg1 or ""
        c_txt = a.consumer or a.arg2 or ""
        if not p_txt or not c_txt:
            ap.error("pair requires producer and consumer")
        data = query_pair(skim, p_txt, c_txt, a.arch)
    elif a.opt_recipe is not None or a.cmd == "recipe":
        data = query_recipe(a.opt_recipe if a.opt_recipe is not None else a.arg1, a.arch)
    elif a.families or a.cmd == "index":
        data = query_index(skim, a.arch)
    elif a.opt_family or a.cmd == "family":
        data = query_family(skim, a.opt_family or a.arg1 or "", a.arch)
    elif a.opt_op or a.cmd == "op":
        data = query_op(skim, a.opt_op or a.arg1 or "", a.arch, all_arches=a.all_arches)
    elif a.diff or a.cmd == "diff":
        pair = a.diff or (a.arg1, a.arg2)
        if not pair[0] or not pair[1]:
            ap.error("diff requires two architectures")
        data = query_diff(skim, pair[0], pair[1])
    elif a.opt_search or a.cmd == "search":
        data = query_search(skim, a.opt_search or a.arg1 or "", a.arch, intent=a.intent)
    else:
        data = query_index(skim, a.arch)

    if a.json:
        print(json.dumps(data, indent=2))
    else:
        sys.stdout.write(render_markdown(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
