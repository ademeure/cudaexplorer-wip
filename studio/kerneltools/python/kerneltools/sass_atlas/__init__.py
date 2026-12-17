"""Packaged SASS Instruction Atlas, Inline SASS Optimization Guide, and fast ISA skim reader.

Reads the packaged Markdown chapters (`00_index.md`..`10_inline_sass_idioms.md`), the
verified `recipes.json` catalog (`kerneltools/sass-recipes@1`), and the prebuilt
`skim.json` digest (`sass-isa/isa-skim@2`) directly from disk using only the Python
standard library so both KernelScope and KernelBox serve schema-verified ISA data without
cross-unit imports or multi-megabyte schema parses.

Copyright (c) 2026 Aroun Demeure.
"""
from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ATLAS_DIR = Path(__file__).resolve().parent
SKIM_PATH = ATLAS_DIR / "skim.json"
RECIPES_PATH = ATLAS_DIR / "recipes.json"
DEFAULT_ARCH = "sm_120a"
ALL_ARCHES: Tuple[str, ...] = (
    "sm_75", "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a"
)
_FALLBACK_ORDER: Tuple[str, ...] = (
    "sm_120a", "sm_100a", "sm_103a", "sm_90a", "sm_89", "sm_80", "sm_75"
)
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

CHAPTERS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("00_index", "Master Index, Arch Matrix & Known-Wrong Myths", ("index", "00", "overview")),
    ("01_fp_alu", "Floating-Point & Special Math (31 ops)", ("fp", "01", "fp_alu")),
    ("02_int_bit_logic", "Integer, Bitwise, Shift & Permute (24 ops)", ("int", "02", "int_bit_logic")),
    ("03_conversion_pack", "Conversions, Pack/Unpack & Vector Moves (12 ops)", ("cvt", "03", "conversion_pack")),
    ("04_memory_lsu", "Memory, Matrix Ld/St, Atomics & Cache (25 ops)", ("mem", "04", "memory_lsu", "lsu")),
    ("05_tensor_tma_tcgen05", "Tensor Cores, tcgen05 & TMA Bulk Copy (33 ops)", ("tensor", "05", "tma", "tcgen05")),
    ("06_control_pred_sync", "Control Flow, Predicate Logic & Barriers (34 ops)", ("ctrl", "06", "sync", "barriers")),
    ("07_uniform_datapath", "Uniform Datapath & Uniform FP (54 ops)", ("uniform", "07", "ur")),
    ("08_shuffle_warp_special", "Warp Shuffles, Reductions & Special Regs (17 ops)", ("warp", "08", "shuffle")),
    ("09_system_texture_misc", "Texture, Surface, Graphics & Internal (21 ops)", ("gfx", "09", "tex", "misc")),
    ("10_inline_sass_idioms", "Inline SASS Idioms, Control Words, Banks & Ninja Tricks", ("idioms", "10", "tricks", "sched")),
)

_CHAPTER_ALIASES: Dict[str, str] = {}
for _slug, _title, _aliases in CHAPTERS:
    _CHAPTER_ALIASES[_slug.lower()] = _slug
    for _al in _aliases:
        _CHAPTER_ALIASES[_al.lower()] = _slug
_CHAPTER_META: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    slug: (title, aliases) for slug, title, aliases in CHAPTERS
}


def chapter_names() -> Tuple[str, ...]:
    """Return the canonical chapter slugs in reading order."""
    return tuple(slug for slug, _, _ in CHAPTERS)


def resolve_chapter(name: str) -> str:
    """Resolve a chapter slug or short alias to its canonical chapter slug."""
    key = (name or "").strip().lower().removesuffix(".md")
    if key in _CHAPTER_ALIASES:
        return _CHAPTER_ALIASES[key]
    for slug, _, _ in CHAPTERS:
        if slug.startswith(key) and key:
            return slug
    raise KeyError(f"unknown sass_atlas chapter {name!r}; expected one of {', '.join(chapter_names())}")


def chapter_text(name: str) -> str:
    """Return the Markdown text of one atlas chapter, or the startup card when named `startup[:arch]`. The
    chapter cache is keyed on the resolved slug, not the caller's spelling, so it holds at most one entry per
    chapter whatever names an open GET sends."""
    raw = (name or "").strip()
    low = raw.lower()
    if low == "startup" or low.startswith("startup:"):
        arch_arg = raw.split(":", 1)[1].strip() if ":" in raw else None
        return startup_card(arch_arg or None)
    return _chapter_text_of(resolve_chapter(name))


@functools.lru_cache(maxsize=len(CHAPTERS))
def _chapter_text_of(slug: str) -> str:
    return (ATLAS_DIR / f"{slug}.md").read_text(encoding="utf-8")


@functools.lru_cache(maxsize=1)
def overview_text() -> str:
    """Return the overview (`00_index.md`) plus the chapter directory."""
    intro = chapter_text("00_index").rstrip()
    menu = ["", "## Chapters", "", "| Chapter | Aliases | Size | Summary |", "|---|---|---:|---|"]
    for slug, title, aliases in CHAPTERS:
        p = ATLAS_DIR / f"{slug}.md"
        kb = max(1, round(p.stat().st_size / 1024)) if p.is_file() else 0
        menu.append(f"| `{slug}` | {', '.join(f'`{a}`' for a in aliases)} | ~{kb} KB | {title} |")
    return intro + "\n" + "\n".join(menu) + "\n"


@functools.lru_cache(maxsize=4)
def _load_skim_cached(path_str: str, mtime_ns: int, size: int) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def skim_data(path: Optional[Path | str] = None) -> dict:
    """Load the prebuilt `skim.json` digest (cached by stat key)."""
    p = Path(path) if path is not None else SKIM_PATH
    st = os.stat(p)
    return _load_skim_cached(str(p), st.st_mtime_ns, st.st_size)


def recipes_data(path: Optional[Path | str] = None) -> dict:
    """Load the packaged `recipes.json` catalog (cached by stat key)."""
    p = Path(path) if path is not None else RECIPES_PATH
    if not p.is_file():
        return {"schema": "kerneltools/sass-recipes@1", "recipes": []}
    st = os.stat(p)
    return _load_skim_cached(str(p), st.st_mtime_ns, st.st_size)


def _norm_arch(arch: Optional[str]) -> str:
    a = (arch or DEFAULT_ARCH).strip().lower()
    if a in ALL_ARCHES:
        return a
    from rsi_core.distribution import advanced_refusal
    raise ValueError(advanced_refusal(a) or f"unknown arch {arch!r}; expected one of {', '.join(ALL_ARCHES)}")


def _pick_arch(rec: dict, arch: str) -> Tuple[str, dict]:
    if arch in rec["arches"]:
        return arch, rec["arches"][arch]
    for fb in _FALLBACK_ORDER:
        if fb in rec["arches"]:
            return fb, rec["arches"][fb]
    raise KeyError("no arch data")


def _arch_tag(rec: dict, arches: Sequence[str]) -> str:
    present = [a for a in arches if a in rec["arches"]]
    if len(present) == len(arches):
        return f"all {len(arches)}"
    for prefix in ("sm_89", "sm_90a", "sm_100a"):
        idx = list(arches).index(prefix)
        if present == list(arches[idx:]):
            return f"{prefix}+"
    if present == ["sm_100a", "sm_103a"]:
        return "sm_100a/103a"
    return ", ".join(present)


def _fmt_timing(cad: Any, raw: Any, rawx: Any) -> str:
    c = f"{cad}cy" if cad is not None else "-"
    if raw is not None and rawx is not None and rawx != raw:
        r = f"{raw}/{rawx}"
    elif raw is not None:
        r = str(raw)
    else:
        r = "-"
    return f"{c} / {r}"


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


# recent word indexes by (arch, catalog object); each entry holds its catalog, so the id cannot be reused while cached
_WORDS_MEMO: Dict[Tuple[Optional[str], int], Tuple[dict, Dict[str, List[str]]]] = {}
_WORDS_MEMO_CAP = 16


def _recipe_words(arch: Optional[str], recipes: Optional[dict] = None) -> Dict[str, List[str]]:
    """``{WORD: [recipe ids in catalog order]}`` over the SASS, mechanism and title of each recipe on ``arch``
    (every recipe when None). A word is a run of word characters, so an op is a key exactly when
    ``\\bOP\\b`` matches a recipe's text. It is built once per catalog and arch, so a search's hits and
    each line of a sass_check look their op up instead of walking the whole catalog in the serve process."""
    cat = recipes if recipes is not None else recipes_data()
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


def _recipes_for_op(op: str, arch: Optional[str], recipes: Optional[dict] = None) -> List[str]:
    return _recipe_words(arch, recipes).get(op.upper(), [])


def recipe_query(
    recipe: Optional[str] = None,
    arch: Optional[str] = None,
    recipes: Optional[dict] = None,
) -> dict:
    """Query `recipes.json` by exact id, keyword search, or 'list' index."""
    target = _norm_arch(arch) if arch else None
    cat = recipes if recipes is not None else recipes_data()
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
                "measured_win": r.get("measured_win"),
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
        if all(t in blob for t in terms):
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
                "measured_win": r.get("measured_win"),
            }
            for _, r in scored
        ],
    }


def startup_card(arch: Optional[str] = None, skim: Optional[dict] = None) -> str:
    """Compact Tier-0 (<400-token) architecture and workflow startup card."""
    target = _norm_arch(arch)
    data = skim if skim is not None else skim_data()
    prof = (data.get("arch_profiles") or {}).get(target) or {}
    prov = (data.get("provenance") or {}).get(target) or {}
    measured = ", ".join(prov.get("measured_boards") or ())
    unmeasured = ", ".join(prov.get("unmeasured_boards") or ())
    prov_line = (f"- **Provenance:** Measured on {measured}." if measured
                 else "- **Provenance:** From the ISA specification only, not measured on silicon.")
    if unmeasured:
        prov_line += f" Unmeasured sibling(s) (same ISA, measure perf empirically): {unmeasured}."
    smem_kb = f"~{int(prof['smem_max_bytes']) // 1024} KB SMEM" if prof.get("smem_max_bytes") else "SMEM per arch spec"
    lines = [
        f"# `{target}` Tier-0 SASS Startup Card",
        prov_line,
        f"- **SM Limits:** {prof.get('warp_slots_per_sm', '?')} warps/SM, {prof.get('cta_slots_per_sm', '?')} CTAs/SM, "
        f"{smem_kb}, NO dual-issue (4 SMSPs/SM, in-order).",
        f"- **Regs & UR:** {prof.get('regs_usable_rule', 'R0..R(N-3) usable')} | UR cap `{prof.get('ur_software_cap', '?')}` SW (`UR{prof.get('ur_silicon_max', '?')}` silicon).",
        "- **Core Execution Classes:** `FMA` (1/cy, RAW 4/5) | `ALU Class A` (0.5/cy) | `Class B` (MOV/FMNMX/FSEL/F2FP/I2FP, verify side) | `XU` (MUFU/F2F/I2F 1/8cy + write SB) | `LSU` (0.5/SM/cy -> LDG.128) | `HMMA/OMMA` (16 cy/SMSP).",
        "- **4 Fatal Traps:** (1) `S0` costs 33-34 cy per instruction (60 for the first on sm_120a, more for FP64) & needs `Y`. (2) `Y` bit is active-low (caps 1 warp to 2 cy & clears `.reuse`). (3) Writes NEVER invalidate `.reuse` -> stale reads. (4) Never touch `R(N-2)`/`R(N-1)` or exceed UR cap.",
        f"- **On-Demand Lookups:** `isa_skim {{line: \"...\", arch: \"{target}\"}}` | `isa_skim {{producer: \"A\", consumer: \"B\", arch: \"{target}\"}}` | `isa_skim {{recipe: \"list\", arch: \"{target}\"}}` | `sass_diagnose` -> `sass_banks {{suggest: true}}` -> `sass_check` -> `sass_textedit {{edits: [...]}}`.",
    ]
    return "\n".join(lines) + "\n"


def _query_line(
    data: dict,
    line: str,
    arch: Optional[str] = None,
    recipes: Optional[dict] = None,
) -> dict:
    target = _norm_arch(arch)
    root, full_head, mods = _parse_sass_row(line)
    if not root:
        raise ValueError("could not parse an opcode from 'line'")
    if root not in data["mnemonics"]:
        exact = next((k for k in data["mnemonics"] if k.upper() == root), None)
        if exact is None:
            raise KeyError(f"unknown SASS mnemonic {root!r} in line {line!r}")
        root = exact
    rec = data["mnemonics"][root]
    used_arch, info = _pick_arch(rec, target)
    present = target in rec["arches"]
    absent_on = [a for a in data["arches"] if a not in rec["arches"]]

    valid_mods = set(info.get("mods") or ()) | set(info.get("op_mods") or ())
    unknown_mods = [m for m in mods if valid_mods and m not in valid_mods]

    vr_map = info.get("variant_rates") or {}
    vrate = vr_map.get(full_head)
    if not vrate and mods:
        best_k = max((k for k in vr_map if full_head.startswith(k + ".")), key=len, default=None)
        if best_k:
            vrate = vr_map[best_k]

    leg = info.get("legality") or {}
    op_shape = _operand_kinds(line)
    matched_illegal = _match_illegal(leg, mods, op_shape)

    edges = [
        e for e in (data.get("pair_edges") or ())
        if _edge_matches_arch(e.get("arch"), target)
        and (re.search(rf"\b{re.escape(root)}\b", e.get("producer", ""))
             or re.search(rf"\b{re.escape(root)}\b", e.get("consumer", "")))
    ]
    sil = info.get("silicon") or {}
    prov = (data.get("provenance") or {}).get(target)
    return {
        "schema": data["schema"],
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
        "recipes": _recipes_for_op(root, target, recipes)[:4],
        **({"provenance": prov} if prov else {}),
    }


def _query_pair(data: dict, producer: str, consumer: str, arch: Optional[str] = None) -> dict:
    target = _norm_arch(arch)
    p_root, p_full, _ = _parse_sass_row(producer)
    c_root, c_full, _ = _parse_sass_row(consumer)
    if not p_root or p_root not in data["mnemonics"]:
        raise KeyError(f"unknown producer mnemonic in {producer!r}")
    if not c_root or c_root not in data["mnemonics"]:
        raise KeyError(f"unknown consumer mnemonic in {consumer!r}")

    p_rec = data["mnemonics"][p_root]
    c_rec = data["mnemonics"][c_root]
    p_src, p_info = _pick_arch(p_rec, target)
    c_src, c_info = _pick_arch(c_rec, target)

    matched_edges = [
        e for e in (data.get("pair_edges") or ())
        if _edge_matches_arch(e.get("arch"), target)
        and _edge_matches_pair(e, p_root, p_full, producer, c_root, c_full, consumer)
    ]

    p_cls = p_info.get("exec_class") or p_info.get("pipe")
    c_cls = c_info.get("exec_class") or c_info.get("pipe")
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

    prov = (data.get("provenance") or {}).get(target)
    return {
        "schema": data["schema"],
        "kind": "pair",
        "arch": target,
        "producer": {"input": producer, "op": p_root, "source_arch": p_src, "pipe": p_info.get("pipe"), "exec_class": p_cls},
        "consumer": {"input": consumer, "op": c_root, "source_arch": c_src, "pipe": c_info.get("pipe"), "exec_class": c_cls},
        "protection": protection,
        "silicon_cy": silicon_cy,
        "raw_same": p_info.get("raw"),
        "raw_cross": p_info.get("rawx"),
        "matched_edges": matched_edges,
        "note": note,
        **({"provenance": prov} if prov else {}),
    }


def skim_query(
    *,
    op: Optional[str] = None,
    family: Optional[str] = None,
    search: Optional[str] = None,
    diff: Optional[Tuple[str, str] | Sequence[str]] = None,
    line: Optional[str] = None,
    producer: Optional[str] = None,
    consumer: Optional[str] = None,
    recipe: Optional[str] = None,
    intent: Optional[str] = None,
    arch: Optional[str] = None,
    all_arches: bool = False,
    skim: Optional[dict] = None,
) -> dict:
    """Query the prebuilt ISA skim digest by line, pair, recipe, op, family, search, diff, or index."""
    data = skim if skim is not None else skim_data()
    if line is not None:
        return _query_line(data, line, arch=arch)
    if producer is not None or consumer is not None:
        if not producer or not consumer:
            raise ValueError("pair lookup requires both 'producer' and 'consumer'")
        return _query_pair(data, producer, consumer, arch=arch)
    if recipe is not None:
        return recipe_query(recipe=recipe, arch=arch)
    if diff is not None:
        if len(diff) != 2:
            raise ValueError("diff requires exactly two architectures")
        a, b = _norm_arch(diff[0]), _norm_arch(diff[1])
        ops_a = {k for k, v in data["mnemonics"].items() if a in v["arches"]}
        ops_b = {k for k, v in data["mnemonics"].items() if b in v["arches"]}
        changed = []
        for name in sorted(ops_a & ops_b):
            ra, rb = data["mnemonics"][name]["arches"][a], data["mnemonics"][name]["arches"][b]
            diffs = {f: [ra.get(f), rb.get(f)] for f in ("pipe", "cad", "raw", "rawx", "reuse") if ra.get(f) != rb.get(f)}
            ma, mb = set(ra["mods"]), set(rb["mods"])
            if mb - ma:
                diffs["mods_added"] = sorted(mb - ma)
            if ma - mb:
                diffs["mods_removed"] = sorted(ma - mb)
            if diffs:
                changed.append({"op": name, "family": data["mnemonics"][name]["family"], "diffs": diffs})
        return {
            "schema": data["schema"],
            "kind": "diff",
            "arch_a": a,
            "arch_b": b,
            "added": [{"op": x, "family": data["mnemonics"][x]["family"], "desc": data["mnemonics"][x]["desc"]} for x in sorted(ops_b - ops_a)],
            "removed": [{"op": x, "family": data["mnemonics"][x]["family"], "desc": data["mnemonics"][x]["desc"]} for x in sorted(ops_a - ops_b)],
            "changed": changed,
        }

    if op is not None:
        key = op.strip().upper()
        if key not in data["mnemonics"]:
            exact = next((k for k in data["mnemonics"] if k.upper() == key), None)
            if exact is None:
                raise KeyError(f"unknown mnemonic {op!r}")
            key = exact
        target = _norm_arch(arch)
        rec = data["mnemonics"][key]
        used_arch, info = _pick_arch(rec, target)
        present = target in rec["arches"]
        absent_on = [a for a in data["arches"] if a not in rec["arches"]]
        prov = (data.get("provenance") or {}).get(target)
        return {
            "schema": data["schema"],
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
            **({"provenance": prov} if prov else {}),
            "detail": info,
            "arches": rec["arches"] if all_arches else {
                a: {
                    "present": a in rec["arches"],
                    "pipe": rec["arches"][a]["pipe"] if a in rec["arches"] else None,
                    "exec_class": rec["arches"][a].get("exec_class") if a in rec["arches"] else None,
                    "cad": rec["arches"][a]["cad"] if a in rec["arches"] else None,
                    "raw": rec["arches"][a]["raw"] if a in rec["arches"] else None,
                    "variants": rec["arches"][a]["variants"] if a in rec["arches"] else 0,
                } for a in data["arches"]
            },
        }

    if family is not None:
        slug = resolve_chapter(family)
        if slug in ("00_index", "10_inline_sass_idioms"):
            raise ValueError(f"{family!r} is an atlas prose chapter, not an instruction family")
        target = _norm_arch(arch)
        fmeta = next(f for f in data["families"] if f["slug"] == slug)
        rows = []
        for m in fmeta["mnemonics"]:
            rec = data["mnemonics"][m]
            used_arch, info = _pick_arch(rec, target)
            rows.append({
                "op": m,
                "present": target in rec["arches"],
                "source_arch": used_arch,
                "arch_tag": _arch_tag(rec, data["arches"]),
                "desc": rec["desc"],
                "formula": rec["formula"],
                "pipe": info["pipe"],
                "exec_class": info.get("exec_class"),
                "cad": info["cad"],
                "raw": info["raw"],
                "rawx": info["rawx"],
                "reuse": info["reuse"],
                "mods": info["mods"],
                "op_mods": info["op_mods"],
                "forms": info["forms"],
                "sample": info["sample"],
            })
        return {"schema": data["schema"], "kind": "family", "arch": target, "family": fmeta, "rows": rows}

    if search is not None:
        q = search.strip()
        if not q:
            raise ValueError("search pattern must be non-empty")
        if len(q) > 256:
            raise ValueError("search pattern exceeds 256 characters")
        terms = [tok.lower() for tok in q.split() if tok]
        target = _norm_arch(arch) if arch else None
        if intent is not None:
            intent = intent.strip().lower()
            if intent not in _INTENTS:
                raise ValueError(f"unknown intent {intent!r}; expected one of {', '.join(sorted(_INTENTS))}")
        recipe_words = _recipe_words(target) if intent == "replace" else {}
        syns = data.get("ptx_synonyms") or {}
        syn_ops: Dict[str, set] = {}
        for sk, mapped in syns.items():
            if isinstance(mapped, list):
                for mop in mapped:
                    syn_ops.setdefault(str(mop).upper(), set()).add(sk.lower())

        hits = []
        for m, rec in data["mnemonics"].items():
            if target and target not in rec["arches"]:
                continue
            _, info = _pick_arch(rec, target or DEFAULT_ARCH)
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
                " ".join(sorted(syn_ops.get(m.upper(), ()))),
                str(sil.get("coissue") or ""),
                str(sil.get("headroom") or ""),
                " ".join(str(x) for x in (sil.get("traps") or ())),
            ])
            hay = " ".join([
                m, rec["desc"], rec["formula"], rec["family"],
                " ".join(sorted(pipe_pool)), " ".join(sorted(mod_pool)),
                extra_text,
            ]).lower()
            if all(t in hay for t in terms):
                hit = {
                    "op": m,
                    "family": rec["family"],
                    "desc": rec["desc"],
                    "formula": rec["formula"],
                    "arch_tag": _arch_tag(rec, data["arches"]),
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
                    hit["recipes"] = recipe_words.get(m.upper(), [])[:4]
                hits.append(hit)
        rec_matches = []
        if intent == "replace" or not hits:
            for r in (recipes_data().get("recipes") or ()):
                if target and target not in (r.get("arches") or ()):
                    continue
                rb = " ".join([
                    str(r.get("id") or ""), str(r.get("title") or ""),
                    " ".join(r.get("symptoms") or ()), str(r.get("mechanism") or ""),
                ]).lower()
                if all(t in rb for t in terms):
                    rec_matches.append({"id": r["id"], "title": r["title"], "measured_win": r.get("measured_win")})
        return {
            "schema": data["schema"],
            "kind": "search",
            "pattern": q,
            "arch": target,
            **({"intent": intent} if intent else {}),
            "count": len(hits),
            "hits": hits,
            **({"recipes": rec_matches} if rec_matches else {}),
        }

    target = _norm_arch(arch)
    fams = []
    for f in data["families"]:
        on_arch = sum(1 for m in f["mnemonics"] if target in data["mnemonics"][m]["arches"])
        fams.append({
            "slug": f["slug"],
            "short": f["short"],
            "title": f["title"],
            "summary": f["summary"],
            "total": len(f["mnemonics"]),
            "on_arch": on_arch,
            "mnemonics": f["mnemonics"],
        })
    return {
        "schema": data["schema"],
        "kind": "index",
        "arch": target,
        "total_mnemonics": len(data["mnemonics"]),
        "arch_meta": data["arch_meta"],
        "families": fams,
    }


def skim_markdown(res: dict) -> str:
    """Format a `skim_query()` result as compact Markdown."""
    kind = res["kind"]
    if kind == "index":
        lines = [
            f"# SASS ISA Index ({res['arch']}, {res['total_mnemonics']} mnemonics)",
            "",
            "| Family | Key | On arch / Total | Summary |",
            "|---|---|---:|---|",
        ]
        for f in res["families"]:
            lines.append(f"| `{f['slug']}` | `{f['short']}` | {f['on_arch']} / {f['total']} | {f['summary']} |")
        return "\n".join(lines) + "\n"
    if kind == "family":
        fam = res["family"]
        lines = [
            f"# {fam['title']} (`{fam['slug']}`, `{res['arch']}`)",
            "",
            "| Mnemonic | Arches | Pipe | Cadence / RAW | Key Modifiers | Operand Forms | Summary |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in res["rows"]:
            pipe = r["pipe"] or "-"
            if not r["present"]:
                pipe = f"{pipe} ({r['source_arch']})"
            mods = ", ".join(r["mods"][:8]) + (", ..." if len(r["mods"]) > 8 else "")
            forms = "; ".join(f"`{x}`" for x in r["forms"][:2]) or "-"
            summary = (r["formula"] or r["desc"] or "-").replace("|", "\\|")
            lines.append(f"| `{r['op']}` | {r['arch_tag']} | `{pipe}` | {_fmt_timing(r['cad'], r['raw'], r['rawx'])} | {mods or '-'} | {forms} | {summary} |")
        return "\n".join(lines) + "\n"
    if kind == "op":
        d = res["detail"]
        lines = [
            f"# `{res['op']}` — {res['desc']}",
            "",
            f"- **Family:** `{res['family']}` | **Formula:** `{res['formula'] or res['desc']}`",
            f"- **Pipe (`{res['source_arch']}`):** `{d['pipe']}` (`{d.get('exec_class', d['pipe'])}`) | **Cadence:** `{d['cad']}` cy/op | **RAW same/cross:** `{d['raw']}` / `{d['rawx']}` cy | **Reuse:** `{d['reuse']}`",
            f"- **Modifiers:** {', '.join(f'`{m}`' for m in d['mods']) or 'none'}",
            f"- **Operand modifiers:** {', '.join(f'`{m}`' for m in d['op_mods']) or 'none'}",
            f"- **Pre-modifiers:** {', '.join(f'`{m}`' for m in (d.get('pre_mods') or ())) or 'none'}",
            f"- **Forms:** {'; '.join(f'`{x}`' for x in d['forms']) or 'none'}",
            f"- **Sample:** `{d['sample']}`",
        ]
        sil = d.get("silicon") or {}
        if sil.get("coissue"):
            lines.append(f"- **Co-issue:** {sil['coissue']}")
        if sil.get("traps"):
            lines.append(f"- **Traps:** {'; '.join(str(t) for t in sil['traps'])}")
        return "\n".join(lines) + "\n"
    if kind == "line":
        lines = [
            f"# Line Card `{res['full_opcode']}` (`{res['arch']}`)",
            f"- **Mnemonic:** `{res['op']}` ({res['family']}) | **Pipe / Class:** `{res['pipe']}` / `{res.get('exec_class', '-')}` | **Cadence:** `{res['cad']}` cy | **RAW same/cross:** `{res['raw']}`/`{res['rawx']}` | **Reuse:** `{res['reuse']}`",
        ]
        if res.get("unknown_mods"):
            lines.append(f"- **Unknown Modifiers:** {', '.join(f'`{m}`' for m in res['unknown_mods'])}")
        if res.get("variant_rate"):
            # the form's pipes.json entry: the catalog's peak issue rate, in SASS warp instructions per SM per
            # cycle. Some catalog entries are measured and some are not, but none is a measurement of the pasted
            # line (sass-isa/tools/isa_skim.py writes the same row)
            vr = res["variant_rate"]
            peak = f"`{vr['peak']}` warp inst/SM/cy" if vr.get("peak") is not None else "none in the catalog"
            lines.append(f"- **Variant catalog peak:** {peak} on pipe `{vr['pipe']}` "
                         "(the pipes.json catalog's figure for this form, not a measurement of this line)")
        if res.get("coissue"):
            lines.append(f"- **Co-issue:** {res['coissue']}")
        if res.get("traps"):
            lines.append(f"- **Traps:** {'; '.join(res['traps'])}")
        if res.get("legality") and res["legality"].get("matched_illegal"):
            lines.append(f"- **ILLEGAL:** {', '.join(res['legality']['matched_illegal'])}")
        if res.get("canonical"):
            lines.append(f"- **Canonical:** `{res['canonical'][0]}`")
        if res.get("recipes"):
            lines.append(f"- **Recipes:** {', '.join(f'`{r}`' for r in res['recipes'])}")
        return "\n".join(lines) + "\n"
    if kind == "pair":
        p, c = res["producer"], res["consumer"]
        lines = [
            f"# Pair Readiness (`{res['arch']}`): `{p['op']}` -> `{c['op']}`",
            f"- **Protection:** `{res['protection']}` | **Silicon cy:** `{res['silicon_cy']}` | **Same/Cross RAW:** `{res['raw_same']}`/`{res['raw_cross']}`",
            f"- **Rule:** {res['note']}",
        ]
        return "\n".join(lines) + "\n"
    if kind == "recipe_index":
        lines = [f"# Ninja SASS Recipes ({len(res['recipes'])})", ""]
        for r in res["recipes"]:
            win = f" — _{r['measured_win']}_" if r.get("measured_win") else ""
            lines.append(f"- `{r['id']}` ({', '.join(r.get('arches') or ())}): {r['title']}{win}")
        return "\n".join(lines) + "\n"
    if kind == "recipe":
        r = res["recipe"]
        lines = [
            f"# Recipe `{r['id']}`: {r['title']}",
            f"- **Arches:** {', '.join(f'`{a}`' for a in r.get('arches') or ())} | **Contract:** `{r.get('contract')}`"
            f" | **Win:** {r.get('measured_win') or '-'}",
            f"- **Symptoms:** {', '.join(f'`{s}`' for s in r.get('symptoms') or ())}",
            f"- **Why it wins:** {r.get('cycle_math') or '-'}",
            f"- **Limits:** {r.get('losing_regime') or '-'}",
            "```sass",
            *(r.get("sass_after") or ()),
            "```",
        ]
        return "\n".join(lines) + "\n"
    if kind == "diff":
        lines = [
            f"# ISA Delta: `{res['arch_a']}` -> `{res['arch_b']}`",
            "",
            f"- **Added ({len(res['added'])}):** " + (", ".join(f"`{x['op']}`" for x in res["added"]) or "none"),
            f"- **Removed ({len(res['removed'])}):** " + (", ".join(f"`{x['op']}`" for x in res["removed"]) or "none"),
            f"- **Changed ({len(res['changed'])}):** " + (", ".join(f"`{x['op']}`" for x in res["changed"][:40]) or "none"),
        ]
        return "\n".join(lines) + "\n"
    if kind == "search":
        lines = [f"# ISA Search: `{res['pattern']}` ({res['count']} hits)", ""]
        for h in res["hits"][:60]:
            lines.append(f"- `{h['op']}` ({h['family']}, {h['arch_tag']}, `{h['pipe']}`): {h['desc']} — `{h['formula']}`")
        if res.get("recipes"):
            lines.extend(["", "## Matching Recipes"])
            for r in res["recipes"]:
                win = f" ({r['measured_win']})" if r.get("measured_win") else ""
                lines.append(f"- `{r['id']}`: {r['title']}{win}")
        return "\n".join(lines) + "\n"
    if kind == "startup":
        return str(res["markdown"])
    return json.dumps(res, indent=2) + "\n"


def _arch_guide_name(target: str) -> Optional[str]:
    """Return the empirical guides topic matching normalized arch ``target``, if any."""
    if target in ("sm_120a", "sm_120"):
        return "sm120"
    if target in ("sm_100a", "sm_100", "sm_103a", "sm_103"):
        return "sm100a"
    return None


@functools.lru_cache(maxsize=16)
def cheat_sheet_markdown(arch: Optional[str] = None) -> str:
    """Build a compact, arch-tailored single-file SASS Atlas cheat sheet for paired folders."""
    target = _norm_arch(arch)
    data = skim_data()
    parts = [
        f"# KernelScope SASS Atlas Cheat Sheet (`{target}`)",
        "",
        "This file was generated for your paired folder. Use `go` to run static checks or query full chapters,",
        "for example `{\"id\": \"k1\", \"get\": [\"sass_diagnose\", \"sass_banks\"]}`,",
        "`{\"id\": \"k2\", \"get\": [{\"kind\": \"sass_check\", \"args\": {\"lines\": [...]}}]}`,",
        "`{\"id\": \"k3\", \"get\": [{\"kind\": \"isa\", \"args\": {\"op\": \"F2FP\"}}]}`, or",
        f"`{{\"id\": \"k4\", \"get\": [{{\"kind\": \"sass_atlas\", \"args\": {{\"chapter\": \"startup\", \"arch\": \"{target}\"}}}}]}}`.",
        "",
    ]
    gname = _arch_guide_name(target)
    if gname is not None:
        from .. import guides
        parts.extend([guides.text(gname).strip(), "", "---", ""])
    parts.extend([
        chapter_text("00_index").strip(),
        "",
        f"## {target} Opcode & Timing Quick Table",
        "",
        "| Mnemonic | Family | Pipe | Cadence / RAW | Key Modifiers | Summary |",
        "|---|---|---|---|---|---|",
    ])
    for f in data["families"]:
        if f["slug"] == "09_system_texture_misc":
            continue
        for op in f["mnemonics"]:
            rec = data["mnemonics"][op]
            if target not in rec["arches"]:
                continue
            info = rec["arches"][target]
            mods = ", ".join(info["mods"][:5])
            summary = (rec["formula"] or rec["desc"] or "-").replace("|", "\\|")
            parts.append(
                f"| `{op}` | `{f['short']}` | `{info['pipe'] or '-'}` | "
                f"{_fmt_timing(info['cad'], info['raw'], info['rawx'])} | {mods or '-'} | {summary} |"
            )
    parts.extend(["", chapter_text("10_inline_sass_idioms").strip(), ""])
    return "\n".join(parts)
