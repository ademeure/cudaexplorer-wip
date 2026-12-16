"""CPU-only SASS bottleneck diagnosis (`sass_diagnose`) and pre-compile syntax verification (`sass_check`).

Copyright (c) 2026 Aroun Demeure.
"""
from __future__ import annotations

import bisect
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from kerneltools import guides
from rsi_core.arches import ALL_ARCHS, canonical_arch, ur_max_index

from .. import occupancy, pipemodel
from ..inline_sass import resident, syntax as _inline_syntax
from ..inline_sass.errors import InlineSassError
from ..inline_sass.matcher import function_regcounts
from . import inline_sass_atlas, listing_src, patches, plan_lookup
from .pipe_ops import op_sass_pipe
from .validate import _OpConfig, _ms, refuse, unknown_keys

DIAGNOSE_KEYS = frozenset({
    "name", "function", "patch_id", "rows", "max_hotspots",
    "block_dim", "shmem_bytes", "format",
})
CHECK_KEYS = frozenset({"lines", "text", "arch", "context", "reg_cap", "format"})
_FORMATS = ("text", "json")
_CHECK_FORMATS = ("text", "json")
_CHECK_CONTEXTS = ("inline", "listing")
_CHECK_MAX_LINES = 128

_ADDR_PREFIX_RE = re.compile(r"^(?:\[\s*(?:NEW|\d+|0x[0-9a-fA-F]+)\s*\]\s*|/\*\s*[0-9a-fA-F]+\s*\*/\s*)+")
_PRED_RE = re.compile(r"^@!?(?:U?P[0-6T]|U?VP\w+)\s+")
_LISTING_PRED_RE = re.compile(r"^@!?(?:U?P[0-6T]|PT|UPT)\s+")
_SPAN_RE = re.compile(r"^\{[^{}]*\}\s*")
_MNEM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)")
_REG_MAX_RE = re.compile(r"\bR(\d+)\b")
_UREG_MAX_RE = re.compile(r"\bUR(\d+)\b")


def _bad(error: str, op: str) -> Tuple[int, dict]:
    return refuse(
        400,
        "request",
        "bad_request",
        error,
        hint=f'help {{topic: "keys", tool: "{op}"}} names the accepted keys',
    )


def _strip_row_head(line: str) -> str:
    s = _ADDR_PREFIX_RE.sub("", str(line or "").strip()).strip()
    s = _SPAN_RE.sub("", s)
    s = _PRED_RE.sub("", s)
    return s.strip()


def _opcode_full(line: str) -> str:
    s = _strip_row_head(line)
    return s.split()[0].rstrip(";") if s else ""


def _opcode_root(line: str) -> str:
    tok = _opcode_full(line).upper()
    m = _MNEM_RE.match(tok)
    return m.group(1) if m else ""


def _max_reg_index(sass_rows: List[Optional[str]], rx: re.Pattern) -> Optional[int]:
    hi = -1
    for row in sass_rows:
        if not row:
            continue
        for m in rx.finditer(row):
            idx = int(m.group(1))
            if idx > hi:
                hi = idx
    return hi + 1 if hi >= 0 else None


def _plan_launch_hints(cfg: Optional[_OpConfig], name: str, function: str) -> Tuple[Optional[int], Optional[int]]:
    """Read saved launch plan block_dim and shmem_bytes safely if available."""
    if cfg is None or not getattr(cfg, "workdir", None):
        return None, None
    try:
        doc, _pdir, refusal = plan_lookup.load_resolved(cfg, name, function)
    except Exception:  # noqa: BLE001
        return None, None
    if refusal is not None or not isinstance(doc, dict):
        return None, None
    blk = doc.get("block")
    if blk is None and isinstance(doc.get("launch"), dict):
        blk = doc["launch"].get("block")
    block_dim: Optional[int] = None
    if isinstance(blk, int) and not isinstance(blk, bool) and 1 <= blk <= 1024:
        block_dim = blk
    elif isinstance(blk, (list, tuple)) and blk and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in blk):
        prod = 1
        for v in blk:
            prod *= v
        if 1 <= prod <= 1024:
            block_dim = prod
    shmem_bytes: Optional[int] = None
    for k in ("shmem", "smem", "shmem_bytes"):
        sv = doc.get(k)
        if sv is None and isinstance(doc.get("launch"), dict):
            sv = doc["launch"].get(k)
        if isinstance(sv, int) and not isinstance(sv, bool) and sv >= 0:
            shmem_bytes = sv
            break
    return block_dim, shmem_bytes


def _exact_cubin_regcount(cfg: Optional[_OpConfig], L: listing_src.Listing) -> Optional[int]:
    """Read exact ELF EIATTR_REGCOUNT for L's cubin/patch without invoking nvdisasm."""
    if cfg is None or not getattr(cfg, "workdir", None):
        return None
    cubin_path: Optional[str] = None
    try:
        if not L.patch_id:
            cubin_path = patches._find_cubin(cfg, L.name)
        else:
            apath, _asha, ainfo, aref = patches._active_cubin(cfg, L.name)
            if aref is None and isinstance(ainfo, dict) and ainfo.get("patch_id") == L.patch_id and apath:
                cubin_path = apath
            else:
                pj = patches._load_patches(cfg.workdir, L.name)
                rec = (pj.get("patches") or {}).get(str(L.patch_id))
                if isinstance(rec, dict):
                    p, why = patches._record_cubin_path(cfg, L.name, rec)
                    if why is None and p:
                        cubin_path = p
        if not cubin_path:
            return None
        with open(cubin_path, "rb") as f:
            data = f.read()
        counts = function_regcounts(data)
        if not counts:
            return None
        if L.function in counts:
            return int(counts[L.function])
        cands = [v for k, v in counts.items() if k.endswith(L.function) or L.function.endswith(k)]
        if len(cands) == 1:
            return int(cands[0])
    except Exception:  # noqa: BLE001
        return None
    return None


def _sm_smem_cap(arch: str) -> int:
    if any(tag in arch for tag in ("sm_100", "sm_103", "sm_90")):
        return 233472
    if "sm_120" in arch or "sm_89" in arch:
        return 101376
    if "sm_80" in arch:
        return 167936
    return 98304


def _apply_smem_cap(occ: dict, arch: str, block_dim: int, shmem_bytes: Optional[int]) -> dict:
    if not occ or shmem_bytes is None or shmem_bytes <= 0:
        return occ
    cap = _sm_smem_cap(arch)
    smem_blocks = cap // shmem_bytes
    if smem_blocks < occ.get("blocks_per_sm", 0):
        warps_per_blk = (block_dim + 31) // 32
        warps = smem_blocks * warps_per_blk
        facts = occupancy.arch_facts(arch)
        max_w = int(facts.get("max_warps_per_sm") or 48) if isinstance(facts, dict) else 48
        out = dict(occ)
        out["blocks_per_sm"] = smem_blocks
        out["warps_per_sm"] = warps
        out["occupancy_pct"] = round(100.0 * warps / max_w, 1) if max_w else 0.0
        out["limited_by"] = "shmem"
        return out
    return occ


def _reg_summary(
    cfg: Optional[_OpConfig],
    L: listing_src.Listing,
    sass_rows: List[Optional[str]],
    block_dim: Optional[int] = None,
    shmem_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    regs = L.flow.get("regs") or []
    flow_r = _max_reg_index(regs, re.compile(r"^R(\d+)$"))
    if flow_r is None:
        flow_r = _max_reg_index(sass_rows, _REG_MAX_RE)

    exact_regs = _exact_cubin_regcount(cfg, L)
    if exact_regs is None:
        target = L.target or {}
        treg = target.get("registers") or target.get("reg_count")
        if isinstance(treg, int) and not isinstance(treg, bool) and treg > 0:
            exact_regs = treg
    if exact_regs is not None:
        regcount = int(exact_regs)
        regs_exact = True
    else:
        regcount = max(16, (flow_r + 2) if flow_r is not None else 16)
        regs_exact = False

    ur_used = _max_reg_index(regs, re.compile(r"^UR(\d+)$"))
    if ur_used is None:
        ur_used = _max_reg_index(sass_rows, _UREG_MAX_RE)

    occ128 = _apply_smem_cap(_slim_occ(occupancy.regs_limited(L.arch, regcount, 128)), L.arch, 128, shmem_bytes)
    occ256 = _apply_smem_cap(_slim_occ(occupancy.regs_limited(L.arch, regcount, 256)), L.arch, 256, shmem_bytes)
    out: Dict[str, Any] = {
        "regs": regcount,
        "regs_exact": regs_exact,
        "ur_used": ur_used or 0,
        "ur_max": ur_max_index(L.arch),
        "occ_128": occ128,
        "occ_256": occ256,
    }
    if block_dim is not None:
        out["block_dim"] = block_dim
        out["occ_plan"] = _apply_smem_cap(
            _slim_occ(occupancy.regs_limited(L.arch, regcount, block_dim)),
            L.arch, block_dim, shmem_bytes,
        )
    if shmem_bytes is not None:
        out["shmem_bytes"] = shmem_bytes
    return out


def _slim_occ(o: dict) -> dict:
    if "blocks_per_sm" not in o:
        return {}
    return {
        "blocks_per_sm": o["blocks_per_sm"],
        "warps_per_sm": o["warps_per_sm"],
        "occupancy_pct": o["occupancy_pct"],
        "limited_by": o["limited_by"],
        "next_threshold": o.get("next_threshold"),
    }


def _dominator_tree(by_id: Dict[Any, dict], edges: list) -> Tuple[Dict[Any, int], List[int], Dict[Any, list]]:
    """Compute O(N)-space immediate dominators over basic blocks reachable from entry."""
    if not by_id:
        return {}, [], {}
    root = 0 if 0 in by_id else min(by_id, key=lambda bid: (by_id[bid].get("first", 0), str(bid)))
    succ: Dict[Any, list] = {bid: [] for bid in by_id}
    pred: Dict[Any, list] = {bid: [] for bid in by_id}
    for e in edges:
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            u, v = e[0], e[1]
            if u in by_id and v in by_id:
                succ[u].append(v)
                pred[v].append(u)
    seen = {root}
    postorder: List[Any] = []
    stack: List[Tuple[Any, int]] = [(root, 0)]
    while stack:
        node, idx = stack[-1]
        nbrs = succ[node]
        if idx < len(nbrs):
            stack[-1] = (node, idx + 1)
            nxt = nbrs[idx]
            if nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, 0))
        else:
            stack.pop()
            postorder.append(node)
    rpo_nodes = postorder[::-1]
    rpo_of = {bid: pos for pos, bid in enumerate(rpo_nodes)}
    n = len(rpo_nodes)
    pred_rpos = [[rpo_of[p] for p in pred[bid] if p in rpo_of and rpo_of[p] != i] for i, bid in enumerate(rpo_nodes)]
    idom = [-1] * n
    idom[0] = 0

    def _intersect(b1: int, b2: int) -> int:
        while b1 != b2:
            while b1 > b2:
                b1 = idom[b1]
            while b2 > b1:
                b2 = idom[b2]
        return b1

    changed = True
    while changed:
        changed = False
        for pos in range(1, n):
            ready = [p for p in pred_rpos[pos] if idom[p] != -1]
            if not ready:
                continue
            new_idom = ready[0]
            for p in ready[1:]:
                new_idom = _intersect(p, new_idom)
            if idom[pos] != new_idom:
                idom[pos] = new_idom
                changed = True
    return rpo_of, idom, pred


def _dominates(d_pos: int, s_pos: int, idom: List[int]) -> bool:
    cur = s_pos
    while cur > d_pos:
        cur = idom[cur]
    return cur == d_pos


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    ranges.sort()
    merged: List[Tuple[int, int]] = []
    for a, b in ranges:
        if merged and a <= merged[-1][1] + 1:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _any_in_sorted(sorted_vals: List[int], intervals: List[Tuple[int, int]]) -> bool:
    for a, b in intervals:
        pos = bisect.bisect_left(sorted_vals, a)
        if pos < len(sorted_vals) and sorted_vals[pos] <= b:
            return True
    return False


def _count_in_sorted(sorted_vals: List[int], intervals: List[Tuple[int, int]]) -> int:
    return sum(bisect.bisect_right(sorted_vals, b) - bisect.bisect_left(sorted_vals, a) for a, b in intervals)


def _detect_loops(
    blocks: list,
    edges: list,
    idx_list: List[int],
    all_listed: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    by_id = {b["id"]: b for b in blocks if isinstance(b, dict) and "id" in b}
    rpo_of, idom, pred = _dominator_tree(by_id, edges)
    sorted_full = sorted(all_listed) if all_listed is not None else sorted(idx_list)
    sorted_win = sorted(idx_list)
    loops = []
    seen = set()
    for e in edges:
        if not isinstance(e, (list, tuple)) or len(e) < 2:
            continue
        src, dst = e[0], e[1]
        if src not in rpo_of or dst not in rpo_of:
            continue
        if not _dominates(rpo_of[dst], rpo_of[src], idom):
            continue
        bd = by_id[dst]
        body_nodes = {dst}
        if src != dst:
            body_nodes.add(src)
            work = [src]
            while work:
                cur = work.pop()
                for p in pred.get(cur, ()):
                    if p in rpo_of and p not in body_nodes:
                        body_nodes.add(p)
                        work.append(p)
        merged = _merge_ranges([(int(by_id[nid]["first"]), int(by_id[nid]["last"])) for nid in body_nodes])
        lo = merged[0][0]
        hi = merged[-1][1] + 1
        if (lo, hi) in seen or not _any_in_sorted(sorted_win, merged):
            continue
        seen.add((lo, hi))
        n_insns = _count_in_sorted(sorted_full, merged)
        if n_insns > 0:
            loops.append({
                "rows": [lo, hi],
                "insns": n_insns,
                "icache_bytes": n_insns * 16,
                "exceeds_5kb_icache": n_insns * 16 > 5120,
                "label": bd.get("label"),
            })
    loops.sort(key=lambda x: (-x["insns"], x["rows"][0]))
    return loops


def _operands(line: str) -> List[str]:
    """Return comma-separated operands from a SASS row with spans/predicates/opcode stripped."""
    s = _strip_row_head(line).rstrip(";").strip()
    parts = s.split(None, 1)
    if len(parts) < 2:
        return []
    body = parts[1].strip()
    if body.endswith("}") and "{" in body:
        start = body.rfind("{")
        if _looks_like_control_span(body[start:]):
            body = body[:start].strip()
    return [p.strip() for p in re.split(r",(?![^{]*\})", body) if p.strip()]


def _gpr_regs(text: str) -> List[int]:
    return [int(m) for m in re.findall(r"\bR(\d+)\b", text)]


def _safe_catalog_pipe(arch: str, full: str) -> Optional[dict]:
    """Return pipemodel.catalog_pipe result, or None when the timing catalog is unavailable."""
    try:
        return pipemodel.catalog_pipe(arch, full)
    except Exception:  # noqa: BLE001
        return None


def _classify_pipe(root: str, full: str, arch: str, pipe_label: Optional[str]) -> str:
    if pipe_label:
        return str(pipe_label)
    cat = _safe_catalog_pipe(arch, full)
    if cat and cat.get("pipe"):
        return str(cat["pipe"])
    if full.startswith(("HFMA2", "HADD2", "HMUL2", "FFMA2")):
        return "fma_packed"
    if root in ("FFMA", "FADD", "FMUL"):
        return "fma"
    if root in ("IMAD", "VIADD"):
        return "fmaheavy"
    if root in ("MUFU", "POPC", "FLO", "BREV", "F2F", "F2I", "I2F"):
        return "xu"
    if root in ("HMMA", "QMMA", "OMMA", "DMMA", "IMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA"):
        return "mma"
    if root in ("LDG", "LD", "STG", "ST", "LDS", "STS", "ATOMG", "RED", "LDGSTS", "LDSM", "UTMALDG", "UTMASTG"):
        return "lsu"
    if root.startswith("U"):
        return "uniform"
    if root in ("BRA", "EXIT", "RET", "BSSY", "BSYNC", "BAR", "DEPBAR", "NOP", "CS2R", "S2R"):
        return "ctrl"
    if root in ("F2FP", "I2FP", "IADD3", "LOP3", "SHF", "LEA", "PRMT", "SEL", "FSEL", "ISETP", "FSETP", "MOV"):
        return "alu"
    return "other"


_NO_GPR_DST_OPS = frozenset({
    "ST", "STG", "STS", "STL", "RED", "LDGSTS",
    "BRA", "EXIT", "RET", "BAR", "BSYNC", "BSSY", "DEPBAR", "MEMBAR", "NOP", "YIELD", "WARPSYNC", "NANOSLEEP", "BPT",
    "ISETP", "FSETP", "PSETP", "DSETP", "HSETP2", "UISET", "UISETP", "PLOP3", "R2P", "FCHK", "S2UR",
})


def _written_gpr_regs(root: str, full: str, ops: List[str]) -> List[int]:
    if not ops or root in _NO_GPR_DST_OPS:
        return []
    dst_idx = 0
    while dst_idx < len(ops) and re.fullmatch(r"!?(?:U?P[0-6T]|PT|UPT)", ops[dst_idx].strip()):
        dst_idx += 1
    if dst_idx >= len(ops):
        return []
    dst = ops[dst_idx].strip()
    if "[" in dst:
        return []
    if any(tag in full for tag in (".256", ".U256", ".S256")):
        mask = 0xFF
        for op in ops[dst_idx + 1:]:
            tok = op.strip()
            if re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|\d+)", tok):
                try:
                    mask = int(tok, 0)
                except ValueError:
                    mask = 0xFF
                break
        cand1 = None
        if dst_idx + 1 < len(ops) and "[" not in ops[dst_idx + 1]:
            c1 = ops[dst_idx + 1].strip()
            if re.match(r"^(?:R\d+|RZ)\b", c1):
                cand1 = c1
        if cand1 is not None:
            out: List[int] = []
            nibbles = (((mask >> 4) & 0xF), (mask & 0xF))
            for q_idx, cand in ((0, dst), (1, cand1)):
                mc = re.match(r"^R(\d+)\b", cand)
                if mc:
                    base_q = int(mc.group(1))
                    cnt = max(1, min(4, nibbles[q_idx].bit_count()))
                    out.extend(base_q + k for k in range(cnt))
            return out
        m0 = re.match(r"^R(\d+)\b", dst)
        if not m0:
            return []
        base0 = int(m0.group(1))
        cnt0 = max(1, min(8, (mask & 0xFF).bit_count()))
        return [base0 + k for k in range(cnt0)]
    m = re.match(r"^R(\d+)\b", dst)
    if not m:
        return []
    base = int(m.group(1))
    if root in ("HMMA", "QMMA", "OMMA"):
        w = 2 if ".F16" in full else 4
    elif any(tag in full for tag in (".128", ".U128", ".S128")):
        w = 4
    elif any(tag in full for tag in (".64", ".F64", ".U64", ".S64", ".WIDE")) or root in ("DADD", "DMUL", "DFMA"):
        w = 2
    else:
        w = 1
    return [base + k for k in range(w)]


def _ur_regs(text: str) -> List[int]:
    return [int(m.group(1)) for m in _UREG_MAX_RE.finditer(text)]


# Cycles per op on one SMSP of the uniform datapath and of the warp MMA unit (HMMA, QMMA and OMMA of every
# shape), as the packaged silicon facts give them (sass-isa/tools/isa_silicon_facts.json arch_profiles,
# exec_classes uniform and tensor, 1 / rate_smsp): sm_120a issues a uniform op every cycle and an MMA every
# 16, B200 and B300 a uniform op every 2 and an MMA every 8. An arch the facts do not measure keeps the older
# figures: 2 per uniform op, and 8 per F16 MMA or 16 per other MMA.
_UNIFORM_CY = {"sm_120a": 1, "sm_100a": 2, "sm_103a": 2}
_MMA_CY = {"sm_120a": 16, "sm_100a": 8, "sm_103a": 8}


def _loop_floor_summary(
    arch: str,
    loop_rows: List[int],
    row_cls: Dict[int, Tuple[str, str, str]],
    pipe_rep: Optional[dict],
) -> Dict[str, Any]:
    """Compute per-loop analytic SMSP throughput floor, model cycles, binding resource, bank/stall sums."""
    fma_cy = 0
    alu_cy = 0
    xu_cy = 0
    tc_cy = 0
    lsu_cy = 0
    udp_cy = 0
    n_vec = 0
    n_u = 0
    canon = canonical_arch(arch, alias=True)
    uniform_cy, mma_cy = _UNIFORM_CY.get(canon, 2), _MMA_CY.get(canon)
    for i in loop_rows:
        root, full, pcls = row_cls[i]
        if pcls == "uniform" or root.startswith("U"):
            n_u += 1
            udp_cy += uniform_cy
            continue
        n_vec += 1
        if pcls in ("fma_packed", "fma_both") or full.startswith(("FFMA2", "HFMA2", "HADD2", "HMUL2")) and ".F32" not in full:
            fma_cy += 2
        elif pcls == "fma" or root in ("FFMA", "FADD", "FMUL"):
            fma_cy += 1
        elif pcls == "fmaheavy" or root in ("IMAD", "VIADD") or ("HADD2.F32" in full):
            fma_cy += 2
        elif pcls == "alu":
            alu_cy += 2
        elif pcls == "xu":
            xu_cy += 8 if "sm_103" not in arch or root != "MUFU" or "EX2" not in full else 4
        elif pcls == "mma" or root in ("HMMA", "QMMA", "OMMA"):
            measured = mma_cy if root in ("HMMA", "QMMA", "OMMA") else None
            tc_cy += measured or (8 if ".F16" in full else 16)
        elif pcls == "lsu":
            lsu_cy += 4
    # Each vector or uniform op consumes 1 issue slot; the uniform datapath's own cost is tracked in udp_cy.
    issue_cy = n_vec + n_u
    res_costs = {
        "issue": issue_cy,
        "fma": fma_cy,
        "alu": alu_cy,
        "xu": xu_cy,
        "tc": tc_cy,
        "lsu": lsu_cy,
        "udp": udp_cy,
    }
    binding_resource, floor_cy = max(res_costs.items(), key=lambda kv: (kv[1], 1 if kv[0] == "issue" else 0))

    model_cy: Optional[int] = None
    bank_cy: Optional[int] = None
    stall_pad_cy = 0
    if pipe_rep is not None:
        t_arr = pipe_rep.get("t") or []
        bcy_arr = pipe_rep.get("bcy") or []
        stall_arr = pipe_rep.get("stall") or []
        ts = [t_arr[i] for i in loop_rows if 0 <= i < len(t_arr) and isinstance(t_arr[i], int) and t_arr[i] >= 0]
        if ts:
            last_i = max(loop_rows)
            last_st = stall_arr[last_i] if 0 <= last_i < len(stall_arr) and isinstance(stall_arr[last_i], int) else 1
            model_cy = max(0, max(ts) - min(ts) + max(1, last_st))
        bvals = [bcy_arr[i] for i in loop_rows if 0 <= i < len(bcy_arr) and isinstance(bcy_arr[i], int) and bcy_arr[i] > 0]
        bank_cy = sum(bvals)
        stall_pad_cy = sum(
            max(0, stall_arr[i] - 1)
            for i in loop_rows
            if 0 <= i < len(stall_arr) and isinstance(stall_arr[i], int)
        )
    gap_cy = max(0, model_cy - floor_cy) if model_cy is not None else None
    return {
        "floor_cy": floor_cy,
        "model_cy": model_cy,
        "binding_resource": binding_resource,
        "gap_cy": gap_cy,
        "bank_cy": bank_cy,
        "stall_pad_cy": stall_pad_cy,
    }


def _detectors(
    arch: str,
    indices: List[int],
    sass_rows: List[Optional[str]],
    pipe_rep: Optional[dict],
    loops: List[dict],
    flow: Optional[dict] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    counts: Counter = Counter()
    row_cls: Dict[int, Tuple[str, str, str]] = {}
    xu_convs: List[int] = []
    bf16_convs = False
    mufu_ops: List[int] = []
    yield_alu: List[int] = []
    spills: List[int] = []
    narrow_ldg: List[int] = []
    hmma_gaps: List[Dict[str, Any]] = []
    ur_short_hazards: List[Dict[str, Any]] = []
    bank_hotspots: List[Dict[str, Any]] = []
    stall_hotspots: List[Dict[str, Any]] = []
    loop_vec_fp = 0
    loop_uniform_fp = 0

    t_arr = (pipe_rep or {}).get("t") or []
    bcy_arr = (pipe_rep or {}).get("bcy") or []
    stall_arr = (pipe_rep or {}).get("stall") or []
    y_arr = (pipe_rep or {}).get("y") or []
    pipes_list = (pipe_rep or {}).get("pipes") or []
    pp_arr = (pipe_rep or {}).get("pp") or []

    has_flow_deps = isinstance(flow, dict) and isinstance(flow.get("raw_deps"), list) and isinstance(flow.get("regs"), list)
    raw_defs_by_use: Dict[int, List[Tuple[int, str]]] = {}
    if has_flow_deps:
        fl_regs = flow["regs"]
        for ent in flow["raw_deps"]:
            if isinstance(ent, (list, tuple)) and len(ent) >= 3:
                u_row, d_row, r_idx = ent[0], ent[1], ent[2]
                if isinstance(r_idx, int) and 0 <= r_idx < len(fl_regs):
                    rn = fl_regs[r_idx]
                    if isinstance(rn, str) and (rn.startswith("R") or rn.startswith("UR")) and rn not in ("RZ", "URZ"):
                        raw_defs_by_use.setdefault(u_row, []).append((d_row, rn))

    loop_intervals = [(lp["rows"][0], lp["rows"][1]) for lp in loops]
    in_loop = {i for i in indices if any(a <= i < b for a, b in loop_intervals)}

    prev_hmma_by_reg: Dict[int, Tuple[int, Optional[int], Tuple[int, ...]]] = {}
    prev_ur_write: Dict[int, Tuple[int, str, Optional[int]]] = {}
    prev_t = None
    pipe_ok = pipe_rep is not None
    total_bank_cy: Optional[int] = 0 if pipe_ok else None
    unknown_bank_rows: Optional[int] = 0 if pipe_ok else None
    modeled_bank_rows = 0

    for i in indices:
        raw = sass_rows[i] or ""
        full = _opcode_full(raw).upper()
        root = _opcode_root(raw)
        ops = _operands(raw)
        plabel = None
        if 0 <= i < len(pp_arr) and isinstance(pp_arr[i], int) and 0 <= pp_arr[i] < len(pipes_list):
            pe = pipes_list[pp_arr[i]]
            plabel = pe.get("pipe") if isinstance(pe, dict) else pe
        pcls = _classify_pipe(root, full, arch, plabel)
        counts[pcls] += 1
        row_cls[i] = (root, full, pcls)

        if i in in_loop:
            if root in ("FFMA", "FADD", "FMUL", "FMNMX", "FSEL"):
                loop_vec_fp += 1
            elif root in ("UFFMA", "UFADD", "UFMUL", "UFMNMX", "UFSEL", "UF2FP", "UFHFMA"):
                loop_uniform_fp += 1

        if root in ("F2F", "F2I", "I2F") and not root.endswith("P") and pcls == "xu":
            xu_convs.append(i)
            if "BF16" in full or "F16" in full or "E2M1" in full:
                bf16_convs = True
        if root == "MUFU":
            mufu_ops.append(i)
        if root in ("STL", "LDL"):
            spills.append(i)
        if full == "LDG.E" or (full.startswith("LDG.E.") and not any(w in full for w in (".64", ".128", ".256"))):
            narrow_ldg.append(i)

        st = stall_arr[i] if 0 <= i < len(stall_arr) and isinstance(stall_arr[i], int) else 0
        yv = y_arr[i] if 0 <= i < len(y_arr) and isinstance(y_arr[i], int) else None
        if yv == 0 and pcls in ("fma", "alu", "fmaheavy", "fma_packed", "fma_both") and 0 < st <= 2:
            yield_alu.append(i)

        tv = t_arr[i] if 0 <= i < len(t_arr) and isinstance(t_arr[i], int) and t_arr[i] >= 0 else None

        # Detect UIADD3 / R2UR -> STG / USTGR / UTMA* UR address hazard (< 8 cy / < 12 cy on Blackwell)
        if root in ("STG", "ST", "USTGR") or root.startswith("UTMA"):
            ur_srcs = _ur_regs(" ".join(ops))
            for ureg in ur_srcs:
                prev_u = prev_ur_write.get(ureg)
                if prev_u is not None:
                    p_idx, p_root, p_t = prev_u
                    need = 12 if p_root == "R2UR" else 8
                    cy_gap = (tv - p_t) if (tv is not None and p_t is not None) else (i - p_idx)
                    if 0 < cy_gap < need:
                        ur_short_hazards.append({"idx": i, "producer_idx": p_idx, "producer": p_root, "gap": cy_gap, "need": need})
        if root in ("UIADD3", "UMOV", "R2UR", "ULEA", "ULOP3") and ops:
            dst_tok = next((o.strip() for o in ops if not re.fullmatch(r"!?(?:U?P[0-6T]|PT|UPT)", o.strip())), "")
            m_u = re.match(r"^UR(\d+)\b", dst_tok)
            if m_u:
                prev_ur_write[int(m_u.group(1))] = (i, root, tv)

        mma_dst_regs: List[int] = []
        if root in ("HMMA", "QMMA", "OMMA"):
            reg_w = 2 if ".F16" in full else 4
            dst_bases = _gpr_regs(ops[0]) if ops else []
            mma_dst_regs = [b + k for b in dst_bases for k in range(reg_w)]
            acc_bases = _gpr_regs(ops[3]) if len(ops) >= 4 else dst_bases
            acc_regs = [b + k for b in acc_bases for k in range(reg_w)]
            matched_prev = None
            if has_flow_deps:
                acc_names = {f"R{r}" for r in acc_regs}
                for d_row, rn in raw_defs_by_use.get(i, ()):
                    if d_row != i and rn in acc_names and 0 <= d_row < len(sass_rows) and _opcode_root(sass_rows[d_row] or "") in ("HMMA", "QMMA", "OMMA"):
                        pt = t_arr[d_row] if 0 <= d_row < len(t_arr) and isinstance(t_arr[d_row], int) and t_arr[d_row] >= 0 else None
                        if tv is not None and pt is not None and tv - pt >= 20:
                            if matched_prev is None or (tv - pt) > matched_prev["gap_cy"]:
                                matched_prev = {"idx": i, "prev": d_row, "gap_cy": tv - pt}
            else:
                for r in acc_regs:
                    prev_ent = prev_hmma_by_reg.get(r)
                    if prev_ent is not None:
                        p_idx, p_t, _quad = prev_ent
                        if tv is not None and p_t is not None and tv - p_t >= 20:
                            if matched_prev is None or (tv - p_t) > matched_prev["gap_cy"]:
                                matched_prev = {"idx": i, "prev": p_idx, "gap_cy": tv - p_t}
            if matched_prev is not None:
                hmma_gaps.append(matched_prev)

        for wr in _written_gpr_regs(root, full, ops):
            old_hmma = prev_hmma_by_reg.pop(wr, None)
            if old_hmma is not None:
                for qreg in old_hmma[2]:
                    prev_hmma_by_reg.pop(qreg, None)

        if mma_dst_regs:
            quad = tuple(mma_dst_regs)
            for r in mma_dst_regs:
                prev_hmma_by_reg[r] = (i, tv, quad)

        if pipe_ok and 0 <= i < len(bcy_arr):
            bv = bcy_arr[i]
            if isinstance(bv, int):
                modeled_bank_rows += 1
                if bv > 0:
                    total_bank_cy = (total_bank_cy or 0) + bv
                    bank_hotspots.append({"idx": i, "bank_cy": bv, "sass": raw})
            elif bv is None:
                unknown_bank_rows = (unknown_bank_rows or 0) + 1

        gap = (tv - prev_t) if (tv is not None and prev_t is not None) else st
        if st >= 6 or gap >= 12:
            stall_hotspots.append({"idx": i, "stall": st, "gap_cy": gap, "sass": raw})
        if tv is not None:
            prev_t = tv

    if pipe_ok and modeled_bank_rows == 0 and (unknown_bank_rows or 0) > 0:
        total_bank_cy = None

    for lp in loops:
        a, b = lp["rows"]
        a_clamped = max(0, int(a))
        b_clamped = min(len(sass_rows), int(b))
        lrows = list(range(a_clamped, b_clamped))
        for idx in lrows:
            if idx not in row_cls:
                r_raw = sass_rows[idx] or ""
                r_full = _opcode_full(r_raw).upper()
                r_root = _opcode_root(r_raw)
                plabel = None
                if 0 <= idx < len(pp_arr) and isinstance(pp_arr[idx], int) and 0 <= pp_arr[idx] < len(pipes_list):
                    pe = pipes_list[pp_arr[idx]]
                    plabel = pe.get("pipe") if isinstance(pe, dict) else pe
                row_cls[idx] = (r_root, r_full, _classify_pipe(r_root, r_full, arch, plabel))
        if lrows:
            lp.update(_loop_floor_summary(arch, lrows, row_cls, pipe_rep))

    bank_hotspots.sort(key=lambda x: (-x["bank_cy"], x["idx"]))
    stall_hotspots.sort(key=lambda x: (-x["gap_cy"], -x["stall"], x["idx"]))

    findings: List[Dict[str, Any]] = []
    if spills:
        findings.append({
            "kind": "local_spills",
            "recipe_id": None,
            "count": len(spills),
            "sample_idx": spills[:6],
            "advice": "Local stack STL/LDL spills detected; trim live ranges or move arrays into registers/SMEM.",
        })
    if xu_convs:
        rid = "mxfp4_f2fp_scale_fold" if bf16_convs else "bf16_f16_alu_unpack"
        findings.append({
            "kind": "xu_converts",
            "recipe_id": rid,
            "count": len(xu_convs),
            "sample_idx": xu_convs[:6],
            "advice": "F2F/F2I/I2F run on XU (1/8 rate, scoreboarded). Replace with packed F2FP/I2FP on ALU (1/2 rate, 4-5 cy) where precision fits.",
        })
    if len(mufu_ops) >= 2:
        ex2_note = " On sm_103a, MUFU.EX2 runs in 4 cy and MUFU.EX2.F16x2 doubles throughput." if "sm_103" in arch else ""
        findings.append({
            "kind": "xu_mufu_bottleneck",
            "recipe_id": "xu_smsp_slot_spread",
            "count": len(mufu_ops),
            "sample_idx": mufu_ops[:6],
            "advice": f"MUFU runs on XU (1/8 rate, ~16 cy scoreboard). Spread MUFU across independent FMA/ALU work or unroll 2-4x to hide XU latency.{ex2_note}",
        })
    if loop_vec_fp >= 8 and loop_uniform_fp == 0:
        findings.append({
            "kind": "uniform_fp_offload",
            "recipe_id": "ur_address_and_uniform_fp",
            "count": loop_vec_fp,
            "sample_idx": [],
            "advice": "Hot loop runs scalar FP ops on the vector pipe with zero uniform FP ops; offload loop-invariant scalar FP math to UDP (UFFMA/UFADD/UFMUL).",
        })
    if total_bank_cy:
        findings.append({
            "kind": "register_bank_conflicts",
            "recipe_id": "ffma_serpentine_banks_reuse",
            "cycles": total_bank_cy,
            "rows": len(bank_hotspots),
            "advice": "Separate source register parity (even/odd) or call sass_banks {suggest: true} for safe .reuse / Y-drop / parity-flip hunks.",
        })
    if len(yield_alu) >= 4:
        findings.append({
            "kind": "yield_in_dense_alu",
            "recipe_id": "ffma_serpentine_banks_reuse",
            "count": len(yield_alu),
            "sample_idx": yield_alu[:6],
            "advice": "Dense ALU/FMA rows have Y set (caps 1 warp to 2 cy/insn and clears .reuse). Drop Y except periodic yield points.",
        })
    if hmma_gaps and "sm_120" in arch:
        findings.append({
            "kind": "hmma_chain_spacing",
            "recipe_id": "hmma_single_acc_interlock",
            "count": len(hmma_gaps),
            "sample": hmma_gaps[:4],
            "advice": "Same-acc F32 HMMA padded >= 20 cy; sm_120a F32/S32 HMMA hardware-interlocks at 16 cy pipe rate (29 cy ptxas pad).",
        })
    if narrow_ldg and len(narrow_ldg) >= 4:
        findings.append({
            "kind": "narrow_global_loads",
            "recipe_id": "multi_scoreboard_ldg_split",
            "count": len(narrow_ldg),
            "sample_idx": narrow_ldg[:6],
            "advice": "Narrow (<=32-bit) LDG.E detected; widen contiguous loads to LDG.E.128 (or LDG.E.256 on B200/B300) and pipeline across multiple scoreboards.",
        })
    if ur_short_hazards:
        findings.append({
            "kind": "ur_addr_short_spacing",
            "recipe_id": "ur_address_and_uniform_fp",
            "count": len(ur_short_hazards),
            "sample": ur_short_hazards[:4],
            "advice": "STG/USTGR/UTMA* reads UR address late (~8 cy after UIADD3, ~12 cy after R2UR on Blackwell); space producer->store to avoid stale UR reads.",
        })
    for lp in loops:
        if lp["exceeds_5kb_icache"]:
            findings.append({
                "kind": "large_loop_icache",
                "recipe_id": None,
                "rows": lp["rows"],
                "icache_bytes": lp["icache_bytes"],
                "advice": f"Loop {lp['rows']} is ~{lp['icache_bytes']} B (> 5 KB warm I-cache sweet spot); trim unroll depth.",
            })

    stats = {
        "pipe_mix": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "bank_conflict_cy": total_bank_cy,
        "unknown_bank_rows": unknown_bank_rows,
        "bank_hotspots": bank_hotspots,
        "stall_hotspots": stall_hotspots,
    }
    return findings, stats


def _diagnose_text(out: dict, max_hotspots: int) -> str:
    reg = out["registers"]
    occ128 = reg.get("occ_128") or {}
    occ256 = reg.get("occ_256") or {}
    lines = [
        f"sass_diagnose {out['name']} {out['function']} p{out['patch_id']} ({out['arch']}): "
        f"{out['insns']} insns in rows [{out['rows'][0]}, {out['rows'][1]})",
        f"regs: {'~' if not reg['regs_exact'] else ''}{reg['regs']}/thr, UR {reg['ur_used']}/{reg.get('ur_max', '?')} "
        f"| occ@128: {occ128.get('warps_per_sm', '?')}/{occ128.get('blocks_per_sm', '?')} w/b "
        f"({occ128.get('occupancy_pct', '?')}%, lim {occ128.get('limited_by', '?')})"
        + (f" cliff>={occ128['next_threshold']['regcount']}" if occ128.get("next_threshold") else "")
        + f" | occ@256: {occ256.get('warps_per_sm', '?')}w ({occ256.get('occupancy_pct', '?')}%)",
    ]
    if "occ_plan" in reg and reg["occ_plan"]:
        op = reg["occ_plan"]
        lines.append(
            f"occ@{reg.get('block_dim', '?')}: {op.get('warps_per_sm', '?')}/{op.get('blocks_per_sm', '?')} w/b "
            f"({op.get('occupancy_pct', '?')}%, lim {op.get('limited_by', '?')})"
            + (f" | shmem {reg['shmem_bytes']}B" if reg.get("shmem_bytes") is not None else "")
        )
    pm = ", ".join(f"{k}:{v}" for k, v in out["pipe_mix"].items())
    unk = out.get("unknown_bank_rows")
    if out["bank_conflict_cy"] is None:
        bc = f"unavailable ({unk} unknown)" if unk else "unavailable"
    elif unk:
        bc = f"+{out['bank_conflict_cy']} cy ({unk} unknown)"
    else:
        bc = f"+{out['bank_conflict_cy']} cy"
    lines.append(f"pipes: {pm or 'none'} | bank_conflicts: {bc}")
    if not out.get("pipe_model_available", True):
        err_msg = out.get("pipe_model_error") or "timing unavailable"
        lines.append(f"pipe_model: unavailable ({err_msg})")
    if out["loops"]:
        lp_parts = []
        for l in out["loops"][:4]:
            ceil_s = f" floor={l.get('floor_cy', '?')}cy({l.get('binding_resource', '?')})" if "floor_cy" in l else ""
            if l.get("model_cy") is not None:
                ceil_s += f" model={l['model_cy']}cy gap={l.get('gap_cy', 0)}cy"
            if l.get("bank_cy"):
                ceil_s += f" bank=+{l['bank_cy']}cy"
            lp_parts.append(f"[{l['rows'][0]},{l['rows'][1]}) {l['insns']}i (~{l['icache_bytes']}B){ceil_s}")
        lines.append("loops: " + "; ".join(lp_parts))
    if out["findings"]:
        lines.append("findings:")
        for f in out["findings"]:
            rtag = f"[{f['kind']}" + (f"/{f['recipe_id']}" if f.get("recipe_id") else "") + "]"
            lines.append(f"  - {rtag} {f['advice']}")
    if out["bank_hotspots"]:
        lines.append("top bank conflicts:")
        for b in out["bank_hotspots"][:max_hotspots]:
            lines.append(f"  [{b['idx']}] +{b['bank_cy']}cy  {b['sass']}")
    if out["stall_hotspots"]:
        lines.append("top stalls/gaps:")
        for s in out["stall_hotspots"][:max_hotspots]:
            lines.append(f"  [{s['idx']}] S{s['stall']} gap={s['gap_cy']}cy  {s['sass']}")
    return "\n".join(lines) + "\n"


def _op_sass_diagnose(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Single-call static bottleneck digest for a compiled kernel (CPU-only)."""
    t0 = time.monotonic()
    err = unknown_keys(body, DIAGNOSE_KEYS, "sass_diagnose")
    if err:
        return err
    if not listing_src.by_name(body):
        return _bad("/api/sass_diagnose requires 'name' and 'function'", "sass_diagnose")
    fmt = body.get("format", "text")
    if fmt not in _FORMATS:
        return _bad(f"'format' must be one of {', '.join(_FORMATS)}, got {fmt!r}", "sass_diagnose")
    max_hotspots = body.get("max_hotspots", 6)
    if isinstance(max_hotspots, bool) or not isinstance(max_hotspots, int) or not 1 <= max_hotspots <= 32:
        return _bad("'max_hotspots' must be an integer 1..32", "sass_diagnose")
    block_dim = body.get("block_dim")
    if block_dim is not None and (isinstance(block_dim, bool) or not isinstance(block_dim, int) or not 1 <= block_dim <= 1024):
        return _bad("'block_dim' must be an integer 1..1024", "sass_diagnose")
    shmem_bytes = body.get("shmem_bytes")
    if shmem_bytes is not None and (isinstance(shmem_bytes, bool) or not isinstance(shmem_bytes, int) or shmem_bytes < 0):
        return _bad("'shmem_bytes' must be a non-negative integer", "sass_diagnose")
    L, err = listing_src.load(cfg, body, "sass_diagnose")
    if err is not None:
        return err

    if block_dim is None or shmem_bytes is None:
        p_bd, p_sm = _plan_launch_hints(cfg, L.name, L.function)
        if block_dim is None:
            block_dim = p_bd
        if shmem_bytes is None:
            shmem_bytes = p_sm

    _ic, sass_rows, _addr = L.by_idx()
    listed = [i for i, s in enumerate(sass_rows) if isinstance(s, str)]
    if not listed:
        return _bad("the listing has no instructions", "sass_diagnose")
    if body.get("rows") is None:
        lo, hi = listed[0], listed[-1] + 1
    else:
        win, err = listing_src.rows_window(body, L.n)
        if err is not None:
            return err
        lo, hi = win
    indices = [i for i in listed if lo <= i < hi]
    if not indices:
        return _bad(f"rows [{lo}, {hi}) contain no listed instructions", "sass_diagnose")

    pipe_rep: Optional[dict] = None
    pipe_error: Optional[str] = None
    pipe_code, pipe_ans = op_sass_pipe(cfg, {**listing_src.post_body(L), "format": "json"})
    if pipe_code == 200 and pipe_ans.get("ok"):
        pipe_rep = pipe_ans
    else:
        pipe_error = str(pipe_ans.get("error") or pipe_ans.get("code") or f"status {pipe_code}")

    reg_info = _reg_summary(cfg, L, sass_rows, block_dim=block_dim, shmem_bytes=shmem_bytes)
    loops = _detect_loops(L.flow.get("blocks") or [], L.flow.get("edges") or [], indices, listed)
    findings, stats = _detectors(L.arch, indices, sass_rows, pipe_rep, loops, flow=L.flow)

    out: Dict[str, Any] = {
        "ok": True,
        "stage": "done",
        **L.head(),
        "rows": [lo, hi],
        "insns": len(indices),
        "registers": reg_info,
        "pipe_model_available": pipe_rep is not None,
        "pipe_mix": stats["pipe_mix"],
        "bank_conflict_cy": stats["bank_conflict_cy"],
        "unknown_bank_rows": stats["unknown_bank_rows"],
        "loops": loops[:8],
        "findings": findings,
        "bank_hotspots": stats["bank_hotspots"][:max_hotspots],
        "stall_hotspots": stats["stall_hotspots"][:max_hotspots],
    }
    if pipe_error:
        out["pipe_model_error"] = pipe_error
    if fmt == "text":
        text = _diagnose_text(out, max_hotspots)
        out = {
            "ok": True,
            "stage": "done",
            **L.head(),
            "rows": [lo, hi],
            "insns": len(indices),
            "registers": reg_info,
            "pipe_model_available": pipe_rep is not None,
            "pipe_mix": stats["pipe_mix"],
            "bank_conflict_cy": stats["bank_conflict_cy"],
            "unknown_bank_rows": stats["unknown_bank_rows"],
            **({"pipe_model_error": pipe_error} if pipe_error else {}),
            "text": text,
        }
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _normalize_check_lines(body: dict, ctx: str = "inline") -> Tuple[Optional[List[str]], set, set, Optional[Tuple[int, dict]]]:
    raw_lines = body.get("lines")
    raw_text = body.get("text")
    if raw_lines is None and raw_text is None:
        return None, set(), set(), _bad("send 'lines' (array of SASS strings) or 'text' (newline-separated SASS)", "sass_check")
    if raw_lines is not None and raw_text is not None:
        return None, set(), set(), _bad("send either 'lines' or 'text', not both", "sass_check")
    if raw_text is not None:
        if not isinstance(raw_text, str):
            return None, set(), set(), _bad("'text' must be a string", "sass_check")
        items = raw_text.splitlines()
    else:
        if not isinstance(raw_lines, list) or not all(isinstance(x, str) for x in raw_lines):
            return None, set(), set(), _bad("'lines' must be an array of strings", "sass_check")
        items = raw_lines
    cleaned: List[str] = []
    label_defs: set = set()
    dup_labels: set = set()
    for ln_no, clean_item in _inline_syntax.strip_comments(list(enumerate(items, 1))):
        no_comment = _ADDR_PREFIX_RE.sub("", clean_item.strip()).strip()
        if not no_comment:
            continue
        item_had_insn = False
        for seg in re.split(r";(?![^{]*\})", no_comment):
            s = _ADDR_PREFIX_RE.sub("", seg.strip()).strip()
            if not s:
                continue
            if item_had_insn and _looks_like_control_span(s):
                cleaned[-1] = f"{cleaned[-1]} {s}"
                continue
            lm = re.match(r"^([A-Za-z_.$][\w.$]*)\s*:(?!:)\s*(.*)$", s)
            if lm:
                lbl = lm.group(1)
                rest = lm.group(2).strip()
                if ctx != "inline" or not rest:
                    if ctx == "inline":
                        try:
                            _inline_syntax.parse_body([(ln_no, f"{lbl}:")], whole=False)
                        except InlineSassError as exc:
                            return None, label_defs, dup_labels, _bad(str(exc), "sass_check")
                    if lbl in label_defs:
                        dup_labels.add(lbl)
                    else:
                        label_defs.add(lbl)
                    s = rest
            if not s or s.startswith("."):
                continue
            cleaned.append(s)
            item_had_insn = True
    if not cleaned:
        return None, label_defs, dup_labels, _bad("no SASS instruction lines to check", "sass_check")
    if len(cleaned) > _CHECK_MAX_LINES:
        return None, label_defs, dup_labels, _bad(f"at most {_CHECK_MAX_LINES} lines may be checked per call (got {len(cleaned)})", "sass_check")
    return cleaned, label_defs, dup_labels, None


_SPAN_TOK_RE = re.compile(r"^[SYWRB](?:\d+(?:,\d+)*|-|[A-Za-z]*)$", re.IGNORECASE)


def _looks_like_control_span(group: str) -> bool:
    """True when a brace group has control-span tokens (distinguishing `{S1}` from `DEPBAR` `{3,2}`)."""
    body = group.strip()
    if not (body.startswith("{") and body.endswith("}")):
        return False
    body = body[1:-1].strip().lstrip("!").strip()
    toks = body.split()
    return bool(toks) and all(_SPAN_TOK_RE.match(t) for t in toks)


def _check_line_syntax(ln: str, ctx: str, label_defs: set) -> Tuple[Optional[str], Optional[str]]:
    """Validate span/guard syntax and branch labels before passing a line to isa_atlas."""
    if ctx == "inline":
        try:
            parsed = _inline_syntax.parse_body([(1, ln)], whole=False)
        except InlineSassError as exc:
            return None, str(exc)
        if parsed and parsed[0].branch_target:
            bt = parsed[0].branch_target
            if bt not in label_defs:
                return None, f"undefined branch label {bt!r} (define '{bt}:' in the block)"
            return inline_sass_atlas.label_bound_later(inline_sass_atlas.instruction_text(ln) or ln), None
        return inline_sass_atlas.instruction_text(ln) or ln, None
    s = ln.strip()
    if s.startswith("{") and "}" in s:
        end = s.find("}") + 1
        if _looks_like_control_span(s[:end]):
            try:
                _inline_syntax.span_control(s[:end], block_rules=False)
            except InlineSassError as exc:
                return None, str(exc)
            s = s[end:].strip()
    elif s.endswith("}") and "{" in s:
        start = s.rfind("{")
        if _looks_like_control_span(s[start:]):
            try:
                _inline_syntax.span_control(s[start:], block_rules=False)
            except InlineSassError as exc:
                return None, str(exc)
            s = s[:start].strip()
    if s.startswith("@") and not _LISTING_PRED_RE.match(s):
        return None, f"unrecognized predicate guard on {s.split()[0]!r}"
    return inline_sass_atlas.instruction_text(ln) or ln, None


_BRA_TARGET_RE = re.compile(
    r"^((?:@!?(?:U?P[0-6T]|PT|UPT)\s+)?(?:BRA(?:\.[A-Z0-9]+)*|CALL\.REL(?:\.[A-Z0-9]+)*)"
    r"\s+(?:(?:!?U?P[0-6T]|!?UPT|!?PT|~?URZ|~?UR\d+),\s*)*)(?P<t>[A-Za-z_.$][A-Za-z0-9_.$]*)$"
)
_BSSY_TARGET_RE = re.compile(
    r"^((?:@!?(?:U?P[0-6T]|PT|UPT)\s+)?BSSY(?:\.[A-Z0-9]+)*\s+(?:!?P\d+,\s*|!?PT,\s*)?B\d+,\s*)"
    r"(?P<t>[A-Za-z_.$][A-Za-z0-9_.$]*)$"
)


def _normalize_for_asm(stmt: str, ctx: str) -> str:
    """Strip row chrome, normalize inline virtual/binder tokens and unresolved branch targets for Rust sass."""
    s = stmt.strip()
    s = re.sub(r"//.*$", "", s).strip()
    s = re.sub(r"/\*\s*0x[0-9a-fA-F]+\s*\*/\s*$", "", s).strip()
    s = _ADDR_PREFIX_RE.sub("", s).strip()
    if s.startswith("{") and "}" in s:
        end = s.find("}") + 1
        if _looks_like_control_span(s[:end]):
            s = s[end:].strip()
    elif s.endswith("}") and "{" in s:
        start = s.rfind("{")
        if _looks_like_control_span(s[start:]):
            s = s[:start].strip()
    s = s.rstrip(";").strip()
    if ctx == "inline":
        s = re.sub(r"desc\s*\[\s*AUTO\s*\]", "desc[UR4]", s, flags=re.I)
        if re.search(r"\b[A-Za-z_]*\[[^\]]*\$[^\]]*\]", s):
            s = re.sub(r"\[[^\]]*\]", "[UR4]", s)
        s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.[0-3]\b", r"$\1", s)
        s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.H(\d+)\b", r"R4.H\2", s)
        s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.B(\d+)\b", r"R4.B\2", s)
        s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)\.64\b", "R4.64", s)
        s = re.sub(r"\bEV(\d+)\b", lambda m: f"R{4 + 2 * (int(m.group(1)) % 10)}", s)
        s = re.sub(r"\bOV(\d+)\b", lambda m: f"R{5 + 2 * (int(m.group(1)) % 10)}", s)
        s = re.sub(r"\bQ[V]?(\d+)\b", lambda m: f"R{4 + 4 * (int(m.group(1)) % 8)}", s)
        s = re.sub(r"\bD[V]?(\d+)\b", lambda m: f"R{4 + 2 * (int(m.group(1)) % 12)}", s)
        s = re.sub(r"\bV(\d+)\b", lambda m: f"R{4 + (int(m.group(1)) % 24)}", s)
        s = re.sub(r"\bUV(\d+)\b", lambda m: f"UR{4 + (int(m.group(1)) % 16)}", s)
        s = re.sub(r"\bUVP(\d+)\b", lambda m: f"UP{int(m.group(1)) % 6}", s)
        s = re.sub(r"\bVP(\d+)\b", lambda m: f"P{int(m.group(1)) % 6}", s)
        head_u = _opcode_root(s)
        if head_u in ("HMMA", "QMMA", "OMMA"):
            s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "R4", s)
        elif head_u.startswith("U"):
            s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "UR4", s)
        else:
            ctr = [0]

            def _rep(_m: re.Match) -> str:
                idx = ctr[0]
                ctr[0] += 1
                return f"R{4 + 2 * (idx % 6)}"

            s = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", _rep, s)
        s = re.sub(r"%[A-Za-z_][A-Za-z0-9_]*", "0x20", s)
    s = re.sub(r"(?:`|(?:32|64)@(?:lo|hi))\s*\((?:[^()]|\([^()]*\))*\)", "0x0", s)
    s = _BRA_TARGET_RE.sub(r"\g<1>0x20", s)
    s = _BSSY_TARGET_RE.sub(r"\g<1>0x20", s)
    return s


def _extract_span_tokens(ln: str) -> Optional[Tuple[Optional[int], bool, Optional[str], Optional[int], Optional[int]]]:
    """Return `(stall, y_set, wait_mask, read_sb, write_sb)` for a leading or trailing `{...}` span."""
    s = _ADDR_PREFIX_RE.sub("", (ln or "").strip()).strip()
    span = None
    if s.startswith("{") and "}" in s:
        end = s.find("}") + 1
        if _looks_like_control_span(s[:end]):
            span = s[:end]
    elif s.endswith("}") and "{" in s:
        start = s.rfind("{")
        if _looks_like_control_span(s[start:]):
            span = s[start:]
    if not span:
        return None
    body = span[1:-1].strip().lstrip("!").strip()
    stall: Optional[int] = None
    y_set = False
    wait_mask: Optional[str] = None
    read_sb: Optional[int] = None
    write_sb: Optional[int] = None
    for tok in body.split():
        tu = tok.upper()
        if tu == "Y":
            y_set = True
        elif tu.startswith("S") and tu[1:].isdigit():
            stall = int(tu[1:])
        elif tu.startswith("W") and tu[1:].isdigit():
            write_sb = int(tu[1:])
        elif tu.startswith("R") and tu[1:].isdigit():
            read_sb = int(tu[1:])
        elif tu.startswith("B"):
            wait_mask = tu[1:]
    return stall, y_set, wait_mask, read_sb, write_sb


def _atlas_suggest_failing(arch: str, failing_texts: List[str]) -> Dict[int, dict]:
    """Run inline_sass_atlas only on rows that failed Rust assembly for typo/modifier hints."""
    if not failing_texts:
        return {}
    try:
        sdir, _swhy = inline_sass_atlas.schemas_dir(arch)
        if sdir is None:
            return {}
        atlas_mod = inline_sass_atlas._load_atlas()
        res = atlas_mod.resolve_lines(arch, failing_texts, context="inline", deadline=time.monotonic() + 1.0, schemas_dir=sdir)
        return {int(v["i"]): v for v in (res.get("lines") or []) if isinstance(v, dict) and "i" in v}
    except Exception:  # noqa: BLE001
        return {}


def _static_hazards_for_lines(
    lines: List[str],
    arch: str,
    reg_cap: Optional[int],
) -> Tuple[List[List[Dict[str, str]]], List[bool]]:
    """Run deterministic alignment, reg_cap, UR cap, span, sm_illegal, and stale-.reuse checks."""
    hazards_per_row: List[List[Dict[str, str]]] = [[] for _ in lines]
    sm_illegal_flags = [False] * len(lines)
    ur_cap = ur_max_index(arch)
    reused_regs: Dict[int, int] = {}

    for idx, ln in enumerate(lines):
        row_haz = hazards_per_row[idx]
        full = _opcode_full(ln).upper()
        root = _opcode_root(ln)
        ops = _operands(ln)

        # 1. Silicon legality (operand-shape aware via isa_skim line lookup)
        try:
            lq = guides.isa_skim_query(line=ln, arch=arch)
            matched_ill = (lq.get("legality") or {}).get("matched_illegal") or []
            if matched_ill:
                sm_illegal_flags[idx] = True
                row_haz.append({
                    "code": "sm_illegal",
                    "message": f"silicon-illegal form on {arch}: {', '.join(matched_ill[:3])}",
                })
        except (KeyError, ValueError):
            pass

        # 2. Register cap & UR ceiling + 3. Per-operand register alignment
        gpr_limit = (reg_cap - 3) if reg_cap is not None else None
        _DTYPE_TOKS = ("F64", "U64", "S64", "F32", "U32", "S32", "F16", "BF16")
        _dtypes = [tok_m for tok_m in full.split(".")[1:] if tok_m in _DTYPE_TOKS]

        def _op_gpr_width(pos: int, tok: str) -> int:
            if tok.startswith("["):
                return 2 if ".64" in tok else 1
            if root in ("HMMA", "QMMA", "OMMA"):
                req_d = 2 if ".F16" in full else 4
                return req_d if pos in (0, 1, 3) else 2
            if root in ("F2F", "F2I", "I2F") and len(_dtypes) >= 2:
                dt = _dtypes[0] if pos == 0 else _dtypes[1]
                return 2 if dt in ("F64", "U64", "S64") else 1
            if root == "IMAD" and ".WIDE" in full:
                return 2 if pos == 0 else 1
            if any(w in full for w in (".256", ".U256", ".S256")):
                return 4 if len([o for o in ops if not o.strip().startswith("[")]) >= 2 else 8
            if any(w in full for w in (".128", ".U128", ".S128")):
                return 4
            if ".64" in full or root in ("DADD", "DMUL", "DFMA", "CLMAD") or any(w in full for w in (".F64", ".U64", ".S64")):
                return 2
            return 1

        cap_hit = False
        align_hit = False
        for pos, op_tok in enumerate(ops):
            tok = op_tok.strip()
            width = _op_gpr_width(pos, tok)
            if tok.startswith("["):
                for m in _REG_MAX_RE.finditer(tok):
                    rn = int(m.group(1))
                    if rn == 255:
                        continue
                    w_mem = 2 if ".64" in tok else 1
                    if gpr_limit is not None and not cap_hit and (rn + w_mem - 1) > gpr_limit:
                        cap_hit = True
                        span_lbl = f"R{rn}..R{rn + w_mem - 1}" if w_mem > 1 else f"R{rn}"
                        row_haz.append({
                            "code": "reg_cap_exceeded",
                            "message": f"{span_lbl} exceeds usable reg_cap range R0..R{gpr_limit} for reg_cap={reg_cap} (2 driver regs reserved)",
                        })
                    if w_mem == 2 and not align_hit and rn % 2 != 0:
                        align_hit = True
                        row_haz.append({
                            "code": "unaligned_64",
                            "message": f"R{rn} must be even-aligned (R%2==0) for 64-bit address in {full}",
                        })
                continue
            m_base = re.match(r"^(?:[-~!|]*)(R(\d+))\b", tok)
            if not m_base:
                continue
            rn = int(m_base.group(2))
            if rn == 255:
                continue
            if gpr_limit is not None and not cap_hit and (rn + width - 1) > gpr_limit:
                cap_hit = True
                span_lbl = f"R{rn}..R{rn + width - 1}" if width > 1 else f"R{rn}"
                row_haz.append({
                    "code": "reg_cap_exceeded",
                    "message": f"{span_lbl} exceeds usable reg_cap range R0..R{gpr_limit} for reg_cap={reg_cap} (2 driver regs reserved)",
                })
            if not align_hit:
                if root in ("HMMA", "QMMA", "OMMA") and rn % width != 0:
                    align_hit = True
                    row_haz.append({
                        "code": "unaligned_mma",
                        "message": f"R{rn} operand[{pos}] must be {width}-aligned for {full}",
                    })
                elif width >= 4 and rn % 4 != 0:
                    align_hit = True
                    row_haz.append({
                        "code": "unaligned_128",
                        "message": f"{m_base.group(1)} must be 4-aligned (R%4==0) for {full}",
                    })
                elif width == 2 and rn % 2 != 0:
                    align_hit = True
                    row_haz.append({
                        "code": "unaligned_64",
                        "message": f"{m_base.group(1)} must be even-aligned (R%2==0) for {full}",
                    })
        for m in _UREG_MAX_RE.finditer(ln):
            urn = int(m.group(1))
            if urn <= ur_cap:
                continue        # UR63 is an ordinary register on arches with 80 URs
            if urn == 63 and "UR63" in ln.upper():
                row_haz.append({
                    "code": "ur_trap_63",
                    "message": f"UR63 on {arch} aliases URZ / triggers warp trap; max writable UR is UR{ur_cap}",
                })
            else:
                row_haz.append({
                    "code": "ur_cap_exceeded",
                    "message": f"UR{urn} exceeds max writable UR{ur_cap} on {arch}",
                })

        # 4. Control spans ({S0}, Y, DEPBAR.LE, STG R-SB)
        sp = _extract_span_tokens(ln)
        if sp is not None:
            stall, y_set, _wmask, r_sb, _wsb = sp
            if stall is not None:
                if stall in (0, 12, 13, 14, 15) and not y_set:
                    row_haz.append({
                        "code": "illegal_stall_yield",
                        "message": f"{{S{stall}}} without Y is illegal on Blackwell (S0 and S12..S15 must carry Y)",
                    })
                if stall == 0 and root != "NOP":
                    row_haz.append({
                        "code": "s0_non_nop",
                        "message": f"{{S0}} on {root} costs 33-34 cy per instruction on Blackwell, 60 for the first on sm_120a (S0 is NOP-only)",
                    })
                if root == "DEPBAR" and ".LE" in full and "sm_120" in arch and stall < 3:
                    row_haz.append({
                        "code": "depbar_short_stall",
                        "message": f"DEPBAR.LE at S{stall} holds nothing back on sm_120a (requires >=S3 silicon, S4 safe)",
                    })
                if root in ("STG", "ST") and r_sb is not None and stall >= 4:
                    row_haz.append({
                        "code": "stg_r_sb_stall",
                        "message": f"STG arming R{r_sb} with S{stall} (>=4) risks stale store data under pressure [E0081]; keep stall <=2",
                    })
            if y_set:
                reused_regs.clear()

        # 5. Intra-snippet stale .reuse checks
        w_regs = set(_written_gpr_regs(root, full, ops))
        if ".reuse" in ln.lower():
            for op_tok in ops:
                if ".reuse" in op_tok.lower():
                    rm = re.search(r"\bR(\d+)\b", op_tok)
                    if rm:
                        rnum = int(rm.group(1))
                        if idx > 0 and rnum in set(_written_gpr_regs(_opcode_root(lines[idx - 1]), _opcode_full(lines[idx - 1]).upper(), _operands(lines[idx - 1]))):
                            row_haz.append({
                                "code": "reuse_after_immediate_write",
                                "message": f"R{rnum}.reuse immediately follows a write to R{rnum}; verify RAW spacing before freezing reuse",
                            })
                        reused_regs[rnum] = idx
        for wr in w_regs:
            if wr in reused_regs and reused_regs[wr] < idx:
                row_haz.append({
                    "code": "stale_reuse_overwrite",
                    "message": f"writes R{wr} while R{wr}.reuse from row [{reused_regs[wr]}] may still be cached in the reuse bank without intervening Y/reload",
                })
                reused_regs.pop(wr, None)
        if root in ("BRA", "EXIT", "RET", "BAR", "BSYNC", "BSSY"):
            reused_regs.clear()

    return hazards_per_row, sm_illegal_flags


def _op_sass_check(_cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Verify candidate SASS rows synchronously with Rust sass assembler, silicon legality, and static hazards."""
    t0 = time.monotonic()
    err = unknown_keys(body, CHECK_KEYS, "sass_check")
    if err:
        return err
    fmt = body.get("format", "text")
    if fmt not in _CHECK_FORMATS:
        return _bad(f"'format' must be one of {', '.join(_CHECK_FORMATS)}, got {fmt!r}", "sass_check")
    ctx = body.get("context", "inline")
    if ctx not in _CHECK_CONTEXTS:
        return _bad(f"'context' must be one of {', '.join(_CHECK_CONTEXTS)}, got {ctx!r}", "sass_check")
    reg_cap = body.get("reg_cap")
    if reg_cap is not None and (isinstance(reg_cap, bool) or not isinstance(reg_cap, int) or not 16 <= reg_cap <= 255):
        return _bad("'reg_cap' must be an integer 16..255", "sass_check")
    arch_raw = "sm_120a" if ("arch" not in body or body["arch"] is None) else body["arch"]
    if isinstance(arch_raw, bool) or not isinstance(arch_raw, str) or not arch_raw.strip():
        return _bad("'arch' must be a non-empty sm architecture string such as 'sm_120a'", "sass_check")
    arch = canonical_arch(arch_raw, alias=True)
    if not arch or arch not in ALL_ARCHS:
        return _bad(f"unknown arch {arch_raw!r}; expected one of {', '.join(ALL_ARCHS)}", "sass_check")
    lines, label_defs, dup_labels, lerr = _normalize_check_lines(body, ctx)
    if lerr is not None:
        return lerr
    if ctx == "inline" and dup_labels:
        return _bad(f"duplicate label definition(s): {', '.join(sorted(dup_labels))}", "sass_check")
    written = lines
    if ctx == "inline":
        # a block may spell the reuse flag `.r` (inline_sass/syntax.long_reuse). The assembler, the hazard check
        # and the atlas hints below read `.reuse`, so every row is checked in that spelling and the reply quotes
        # it as written. A preprocessor line (`#if __has_include(<a.r>)`) holds no operand and stays as it is
        lines = [ln if ln.lstrip().startswith("#") else _inline_syntax.long_reuse(ln) for ln in lines]

    syn_texts: List[Optional[str]] = []
    syn_errors: List[Optional[str]] = []
    asm_indices: List[int] = []
    asm_batch: List[str] = []
    for i, ln in enumerate(lines):
        stext, serr = _check_line_syntax(ln, ctx, label_defs)
        syn_texts.append(stext)
        syn_errors.append(serr)
        if serr is None:
            norm = _normalize_for_asm(stext if stext is not None else ln, ctx)
            asm_indices.append(i)
            asm_batch.append(norm)

    asm_errors: Dict[int, Optional[str]] = {}
    if asm_batch:
        try:
            chk = resident.assembler_check(arch)
            verdicts = chk(asm_batch)
        except InlineSassError as exc:
            return refuse(
                200,
                "assembler",
                exc.code,
                str(exc),
                hint="verify SASS_SERVE_BIN / regen-rs and the schema installation; sass_check refuses rather than guessing",
            )
        except Exception as exc:  # noqa: BLE001
            return refuse(200, "assembler", "assembler_failed", f"{type(exc).__name__}: {exc}")
        for pos, row_i in enumerate(asm_indices):
            asm_errors[row_i] = verdicts[pos] if pos < len(verdicts) else "missing assembler verdict"

    failing_idxs = [row_i for row_i, aerr in asm_errors.items() if aerr is not None]
    atlas_hints_by_idx: Dict[int, dict] = {}
    if failing_idxs:
        fail_texts = [syn_texts[i] if syn_texts[i] is not None else lines[i] for i in failing_idxs]
        raw_atlas = _atlas_suggest_failing(arch, fail_texts)
        for pos, row_i in enumerate(failing_idxs):
            if pos in raw_atlas:
                atlas_hints_by_idx[row_i] = raw_atlas[pos]

    skim_cache: Dict[str, Optional[dict]] = {}
    hazards_per_row, sm_illegal_flags = _static_hazards_for_lines(lines, arch, reg_cap)

    results: List[Dict[str, Any]] = []
    exact_count = 0
    hazards_count = 0
    for idx, ln in enumerate(lines):
        full = _opcode_full(ln).upper()
        root = _opcode_root(ln)
        if root not in skim_cache:
            try:
                skim_cache[root] = guides.isa_skim_query(op=root, arch=arch)
            except (KeyError, ValueError):
                skim_cache[root] = None
        skim = skim_cache[root]
        entry: Dict[str, Any] = {"i": idx, "line": written[idx], "op": root}
        if skim is not None:
            det = skim.get("detail") or {}
            entry["present"] = bool(skim.get("present"))
            cat = _safe_catalog_pipe(arch, full) if full else None
            if cat and cat.get("pipe"):
                entry["pipe"] = cat["pipe"]
                entry["cad"] = det.get("cad") if cat["pipe"] == det.get("pipe") else None
            else:
                entry["pipe"] = det.get("pipe")
                entry["cad"] = det.get("cad")
            entry["raw"] = det.get("raw")
            if not skim.get("present"):
                entry["error"] = f"{root} does not exist on {arch}"
        else:
            entry["present"] = False
            if root:
                entry["error"] = f"unknown mnemonic {root!r} for {arch}"

        serr = syn_errors[idx]
        aerr = asm_errors.get(idx)
        row_haz = hazards_per_row[idx]
        if row_haz:
            entry["hazards"] = row_haz
            entry["warnings"] = [h["message"] for h in row_haz]
            hazards_count += len(row_haz)

        if serr is not None:
            entry["verdict"] = "bad_syntax"
            entry["error"] = serr
        elif aerr is not None:
            entry["verdict"] = "bad_insn" if entry.get("present") else "unknown"
            entry["error"] = aerr
            av = atlas_hints_by_idx.get(idx)
            if av is not None:
                for k in ("head", "hint", "alts"):
                    if av.get(k) is not None:
                        entry[k] = av[k]
        elif sm_illegal_flags[idx]:
            entry["verdict"] = "sm_illegal"
            entry["error"] = next((h["message"] for h in row_haz if h["code"] == "sm_illegal"), "silicon-illegal instruction form")
        else:
            entry["verdict"] = "exact"
            exact_count += 1
        results.append(entry)

    all_exact = bool(results) and exact_count == len(results)
    all_safe = all_exact and hazards_count == 0
    out: Dict[str, Any] = {
        "ok": True,
        "stage": "done",
        "arch": arch,
        "context": ctx,
        **({"reg_cap": reg_cap} if reg_cap is not None else {}),
        "checked": len(results),
        "exact": exact_count,
        "all_exact": all_exact,
        "hazards_count": hazards_count,
        "all_safe": all_safe,
        "assembler": "rust",
        "lines": results,
    }
    if fmt == "text":
        tlines = [
            f"sass_check ({arch}, {ctx}): {exact_count}/{len(results)} exact"
            + (f", {hazards_count} hazard/warning(s)" if hazards_count else "")
        ]
        for r in results:
            tag = r.get("verdict") or "?"
            if r.get("verdict") in ("bad_syntax", "bad_insn", "unknown", "sm_illegal"):
                info = r.get("error") or ""
            elif r.get("pipe"):
                info = f"pipe={r['pipe']}" + (f" cad={r['cad']}" if r.get("cad") is not None else "")
            else:
                info = r.get("error") or ""
            fix = f" -> use `{r['head']}`" if r.get("head") else ""
            tlines.append(f"  [{r['i']}] {tag}: {r['line']}  | {info}{fix}")
            for w in (r.get("warnings") or ()):
                tlines.append(f"      WARN: {w}")
        out = {
            "ok": True,
            "stage": "done",
            "arch": arch,
            "context": ctx,
            **({"reg_cap": reg_cap} if reg_cap is not None else {}),
            "checked": len(results),
            "exact": exact_count,
            "all_exact": all_exact,
            "hazards_count": hazards_count,
            "all_safe": all_safe,
            "assembler": "rust",
            "text": "\n".join(tlines) + "\n",
        }
    out["elapsed_ms"] = _ms(t0)
    return 200, out
