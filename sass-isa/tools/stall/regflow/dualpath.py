#!/usr/bin/env python3
"""regflow.dualpath: dual-path dynamic load combining.

Rewrites an N x LDG.32 group (N in {2, 4}) into one wide load behind a runtime
alignment check, so it is correct for every base alignment (DESIGN.md
"Dual-path"; both modes silicon-proven). ``predicated`` (default) guards with
LOP3+ISETP and runs @!P the aligned .128 and @P the scalar loads (+3 rows);
``branchy`` branches to a fixup block carved from trailing NOP padding that
redoes the scalar loads into the same registers (+5 rows).

Control words always come from the Scheduler (conservative, barriers on, read
against ptxas's own program), and every emitted kernel must pass with zero
hazards, barrier hazards and infeasibilities and through
`verify_barriers.py --cfg`, else `schedule_gate_failed` and no cubin. This module
plans a kernel, builds its rows and holds those gates; kerneltools.regflow_emit
runs the SASS editor to emit it. Refusals:
no_free_aligned_span, no_free_guard_reg, no_free_predicate, no_padding_space,
warp_sync_in_region, guarded_group_unsupported, unsupported_address_form,
duplicate_addresses, rename_impure, schedule_gate_failed, plus every
`merge_loads` refusal.
"""

import json
import os
import re
import subprocess
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402
from regflow import costmodel  # noqa: E402
from regflow import depcheck  # noqa: E402
from regflow import memdeps  # noqa: E402
from regflow import mover as rmover  # noqa: E402
from regflow import pairs as rpairs  # noqa: E402
from regflow import emit_checks as checks  # noqa: E402
from regflow.program import (CLASS_BASE, CLASS_SIZE, Program,  # noqa: E402
                             kernel_encodings, name_hidden_desc, units_of)
from regflow.rename import KernelAnalysis  # noqa: E402

# warp-sync-sensitive roots: the fence class plus lane-exchange, vote and
# warp-reduction roots; opaque/unknown/barrier rows in the region refuse too,
# since divergence safety is proven for pure dataflow only
WARP_SENSITIVE_ROOTS = frozenset(memdeps.FENCE_ROOTS) | frozenset({
    "SHFL", "VOTE", "VOTEU", "MATCH", "ELECT", "FSWZADD", "REDUX",
    "ACTIVEMASK", "R2B",
})

# guard-synthesis address: optional desc[URn] base, R(.64) VA, optional offset
_ADDR_FORM = re.compile(
    r"^(?:desc\[UR\d+\])?\[(R\d+)(?:\.64)?(\+-?0x[0-9a-fA-F]+)?\]$")

_MAX_HOIST_CANDIDATES = 8
_INTERIM_C = [6, 0, 7, 7, 0]          # stage 1's placeholder word on a new row, which apply-project fills


def refuse(res, code, detail=None):
    res["refused"] = True
    if code not in res["refusals"]:
        res["refusals"].append(code)
    if detail is not None:
        res.setdefault("detail", {})[code] = detail
    return res


def plan_dual_path(ka, his, group, mode="predicated", arch=None):
    """Static transform plan (no GPU, no cubin) -> the transform record: hoist
    permutation, merge rewrites, guard registers, row layout and refusals
    (empty iff feasible). ``ka`` analyzes the original kernel; ``group`` are
    the load indices."""
    res = {
        "mode": mode, "group": sorted(group), "refused": False,
        "refusals": [], "span_regs": None, "renames": None,
        "guard": None, "layout": None, "hoist": None,
        "alignment": None, "scheduler": None, "gates": {},
    }
    if mode not in ("predicated", "branchy"):
        return refuse(res, "bad_mode")
    if len(group) not in (2, 4) or len(set(group)) != len(group):
        return refuse(res, "not_supported_form")
    if len(set(ka.program.addrs)) != ka.program.n:
        # flattened multi-function cubins repeat addresses: fail closed
        return refuse(res, "duplicate_addresses")

    # 1. span selection: the merge solve, then move-early hoists when no span is free
    merge = rpairs.merge_loads(ka, list(group), assume_aligned=True)
    ka2, idxs2, order = ka, list(group), None
    if merge["refused"] and merge["reasons"] == ["no_free_window"]:
        merge, ka2, idxs2, order = _hoist_and_retry(ka, his, group, arch,
                                                    merge, res)
    if merge["refused"]:
        for r in merge["reasons"]:
            refuse(res, r)
        if "no_free_window" in merge["reasons"]:
            refuse(res, "no_free_aligned_span",
                    merge.get("solve", {}).get("candidate_refusals"))
        return res

    prog2 = ka2.program
    dp = merge["dual_path"]
    res["span_regs"] = list(dp["dest_registers"])
    res["renames"] = [list(rw) for rw in merge["rewrites"]]
    res["alignment"] = {"assumption": merge["alignment_assumption"],
                        "span_bytes": 8 if len(group) == 2 else 16}

    # 2. unguarded groups only (an original guard cannot compose with the check)
    if rpairs._guard_norm(merge["merged_text"]) != "":
        return refuse(res, "guarded_group_unsupported")

    # 3. the low-bits test is valid only for R(.64) forms with an aligned offset
    span_bytes = res["alignment"]["span_bytes"]
    ops = sass_rw.parse_inst(merge["merged_text"])[4]
    m = _ADDR_FORM.match(ops[1]) if len(ops) == 2 else None
    if m is None:
        return refuse(res, "unsupported_address_form", ops[-1])
    base_reg = m.group(1)
    offset = int(m.group(2)[1:], 16) if m.group(2) else 0
    if offset % span_bytes:
        return refuse(res, "unsupported_address_form",
                       "offset 0x%x not %dB-aligned" % (offset, span_bytes))

    # 4. the post-rename body: deleted members become NOP placeholders so
    #    numeric branch targets keep their meaning; one liveness fixpoint
    #    serves the region gate and the guard-scratch set
    rewritten = {i: new for i, _old, new in merge["rewrites"]}
    deleted = {i for i, new in rewritten.items() if new is None}
    body_texts = ["NOP" if i in deleted
                  else rewritten.get(i, prog2.texts[i])
                  for i in range(prog2.n)]
    # the body keeps the real addresses (and any proven BRX map), or the
    # region gate walks a fictional CFG
    body = Program(body_texts, addrs=prog2.addrs, name=prog2.name,
                   arch=prog2.arch,
                   branch_targets=prog2.branch_targets_raw)
    lead = min(idxs2)
    liv = _body_liveness(body)

    # span units and the last consumer (a loop-carried span's consumers can
    # sit below the lead)
    span_units = 0
    for rn in res["span_regs"]:
        span_units |= 1 << (CLASS_BASE["R"] + int(rn[1:]))
    last_consumer = lead
    for p in range(lead + 1, body.n):
        if body.insts[p].reads & span_units:
            last_consumer = p

    # 5. region gate: every point a span unit is live across, which covers
    #    loop-carried consumers over a backedge (a WARPSYNC there was once
    #    accepted); over-refusal is the safe direction
    for p in range(body.n):
        if not liv.live_in[p] & span_units:
            continue
        inst = body.insts[p]
        if (inst.root in WARP_SENSITIVE_ROOTS or inst.barrier
                or inst.opaque or inst.unknown):
            refuse(res, "warp_sync_in_region",
                    {"inst": p, "root": inst.root, "text": inst.text})
    if res["refused"]:
        return res

    # 6. rename purity: the pure-rename stage must keep the reaching-def
    #    graph isomorphic modulo the renames
    diff = _depcheck_renames(ka2, idxs2, merge)
    if diff:
        return refuse(res, "rename_impure", diff[:10])

    # 7. guard scratch: a free R and predicate live-in at the merged row,
    #    span units excluded
    live = liv.live_in[lead]
    budget_hi = min(ka2.budget["max_index"], CLASS_SIZE["R"] - 1)
    guard_reg = None
    for u in range(0, budget_hi + 1):
        unit = CLASS_BASE["R"] + u
        if u == 1 or (live >> unit) & 1 or (span_units >> unit) & 1:
            continue
        guard_reg = "R%d" % u
        break
    if guard_reg is None:
        return refuse(res, "no_free_guard_reg")
    guard_pred = None
    for u in range(CLASS_SIZE["P"]):
        unit = CLASS_BASE["P"] + u
        if not (live >> unit) & 1:
            guard_pred = "P%d" % u
            break
    if guard_pred is None:
        return refuse(res, "no_free_predicate")
    res["guard"] = {"reg": guard_reg, "pred": guard_pred,
                    "base_reg": base_reg,
                    "mask": "0x%x" % (span_bytes - 1)}

    # 8. row budget: net-new rows come out of trailing NOP padding
    trailing = 0
    for t in reversed(prog2.texts):
        if t.strip().rstrip(";").strip() == "NOP":
            trailing += 1
        else:
            break
    k = len(group)
    needed = 3 if mode == "predicated" else 5
    if trailing < needed:
        return refuse(res, "no_padding_space",
                       {"trailing_nops": trailing, "needed": needed})

    guard_texts = [
        "LOP3.LUT %s, %s, %s, RZ, 0xc0, !PT" % (
            guard_reg, base_reg, res["guard"]["mask"]),
        "ISETP.NE.AND %s, PT, %s, RZ, PT" % (guard_pred, guard_reg),
    ]
    res["layout"] = {
        "order": order,  # hoist permutation (or None)
        "lead": lead,  # merged row (ka2 index space)
        "deletions": sorted(deleted),
        "guard_texts": guard_texts,
        "merged_text": merge["merged_text"],
        "unaligned_texts": list(dp["unaligned_texts"]),
        "trailing_nops": trailing,
        "nops_consumed": needed,
        "group_size": k,
        "last_consumer": last_consumer,
        # informational: every consumer reaches the lead around a loop
        "loop_carried": (last_consumer == lead
                         and bool(liv.live_out[lead] & span_units)),
    }
    # Advisory costmodel term A: one request per load, and the aligned path
    # retires k-1 of the group's. Trip-weighted (v2.1): the denominator is the
    # loads in the loop carrying the group (tree e2e: -3/8 = the measured
    # -37.5%), else the whole kernel. Assumes the guard is rarely taken
    # (FIXUP_PATH_FREQ_DEFAULT), shared with term B's fixup discount.
    n_loads_total = sum(1 for x in ka.program.insts
                        if x.root == "LDG")
    inloop = _inloop_ldg_count(ka, group)
    n_loads = inloop if inloop else n_loads_total
    res["traffic"] = {
        "n_loads_before": n_loads, "n_loads_total": n_loads_total,
        "n_loads_inloop": inloop, "in_loop": bool(inloop),
        "n_loads_removed": k - 1,
        "dreq_pct": (round(-100.0 * (k - 1) / n_loads, 2)
                     if n_loads else 0.0)}
    return res


def _inloop_ldg_count(ka, group):
    """LDG count in the innermost natural loop containing the whole group, or
    0 outside every loop (term A trip-weighting)."""
    try:
        cfg = ka.liveness.cfg
        loops = costmodel.loops_of_cfg(cfg)
    except Exception:
        return 0
    gset = set(group)
    best = None
    for _hdr, body in loops:
        bset = set(body)
        if gset <= bset and (best is None or len(bset) < len(best)):
            best = bset
    if best is None:
        return 0
    return sum(1 for i in best
               if ka.program.insts[i].root == "LDG")


def _body_liveness(body):
    from regflow.liveness import Liveness
    return Liveness(body)


def _hoist_and_retry(ka, his, group, arch, merge, res):
    """Move-early hoists (the F4 cone mover, regime 1) of rows whose last-use
    reads keep registers live at the load point; the first that lets the
    merge solve wins, in ascending order."""
    lead = min(group)
    cfg = ka.liveness.cfg
    b = cfg.block_of[lead]
    s, e = cfg.blocks[b]
    live_lead = ka.liveness.live_in[lead]
    live = ka.webs.live
    cands = []
    for j in range(lead + 1, e):
        if j in group:
            continue
        inst = ka.program.insts[j]
        if inst.opaque or inst.barrier or inst.unknown:
            continue
        if memdeps.classify_mem(inst) != memdeps.NON_MEM:
            continue
        # reads a unit that is live at the load point and dies here
        frees = inst.reads & live_lead
        if not frees:
            continue
        for u in units_of(frees):
            k = ka.webs.use_web.get((j, u))
            if k is not None and not live.live_out(j, k):
                cands.append(j)
                break
    tried = []
    for j in cands[:_MAX_HOIST_CANDIDATES]:
        mv = rmover.move_cone(ka, his, j, "earliest", regime=1,
                              arch=arch, emit=False)
        if mv["verdict"] not in ("can (verified)",
                                 "statically-movable-unverified"):
            tried.append({"inst": j, "why": mv["verdict"]})
            continue
        order = mv["new_order"]
        new_pos = {old: pos for pos, old in enumerate(order)}
        if any(new_pos[j] >= new_pos[x] for x in group):
            tried.append({"inst": j, "why": "not_above_loads"})
            continue
        prog2 = Program([ka.program.texts[o] for o in order],
                        addrs=ka.program.addrs, name=ka.program.name,
                        arch=ka.program.arch,
                        branch_targets=ka.program.branch_targets_raw)
        ka2 = KernelAnalysis(
            prog2, mode=ka.mode, max_reg=ka.budget["max_index"],
            assume_unknown_noncontrol=ka.assume_unknown_noncontrol)
        idxs2 = [new_pos[x] for x in group]
        m2 = rpairs.merge_loads(ka2, idxs2, assume_aligned=True)
        if not m2["refused"]:
            res["hoist"] = {"inst": j, "text": ka.program.texts[j],
                            "verdict": mv["verdict"], "order": order,
                            "cone": mv["cone"]}
            return m2, ka2, idxs2, order
        tried.append({"inst": j, "why": ",".join(m2["reasons"])})
    if tried:
        res.setdefault("detail", {})["hoist_attempts"] = tried
    return merge, ka, list(group), None


def _depcheck_renames(ka2, idxs2, merge):
    """Reaching-def purity of the pure-rename stage; [] == pure."""
    p = ka2.program
    renamed = {i: new for i, _old, new in merge["member_line_renames"]}
    for i, _old, new in merge["rewrites"]:
        if new is not None and i not in renamed:
            renamed[i] = new
    texts1 = [renamed.get(i, p.texts[i]) for i in range(p.n)]
    p1 = Program(texts1, addrs=p.addrs, name=p.name, arch=p.arch,
                 branch_targets=p.branch_targets_raw)
    from regflow.liveness import Liveness
    e0 = depcheck.reaching_edges(p, Liveness(p).cfg)
    e1 = depcheck.reaching_edges(p1, Liveness(p1).cfg)
    use_map, def_map = {}, {}
    placements = merge["assignment"]["placements"]
    for x in idxs2:
        dest = sass_rw.parse_inst(p.texts[x])[4][0]
        q = ka2.rename_query(x, dest)
        target = placements["dest[%d]" % x]
        delta = int(target[1:]) - p.insts[x].regs[dest].base
        if not delta:
            continue
        for j, rn in q["web"]["occs"]:
            attr = p.insts[j].regs[rn]
            for u in attr.read_units:
                use_map[(j, u)] = u + delta
            for u in attr.write_units:
                def_map[(j, u)] = u + delta
    expected = set()
    for (i, u, d, du, kind) in e0:
        mp = use_map if kind == "use" else def_map
        md = def_map.get((d, du), du)
        expected.add((i, mp.get((i, u), u), d, md, kind))
    return sorted(expected ^ set(e1))


_REUSE_RE = re.compile(r"\.reuse\b")


def _edit_row(row, new_text):
    """Template-kept register edit: text changes, control kept via `c`, `x`
    popped, `.reuse` stripped (a renamed operand's reuse would be stale)."""
    r = dict(row)
    r["s"] = _REUSE_RE.sub("", new_text).strip().rstrip(";") + ";"
    r.pop("x", None)
    return r


def _new_row(nop_v, text, **kw):
    """New row from the NOP template: old_pc null, and the template's `v`
    with a placeholder `c`, which the compact decode reads as a pair. It is
    marked SCHED, so stage 1's apply-project fills its control word: a new
    row without the mark is pinned whole, SETs included, and since 2fed2f5a54
    an edit whose rows are all pinned is floor-checked, so an inert word that
    leaves a load with no scoreboard is refused. Stage 2 re-plans
    every row's control word from the interim cubin, whose words stage 1
    filled, read against the original cubin's program, and projects the
    plan into a fresh dump of the interim."""
    r = {"old_pc": None, "s": text.strip().rstrip(";") + ";",
         "v": nop_v, "c": list(_INTERIM_C), "attrs": "SCHED"}
    r.update(kw)
    return r


def template_keys(header):
    """The dump's NOP and BRA template keys; a key is `<root>_<variant>`, such as NOP_0918."""
    meta = json.loads(header)
    nop = bra = None
    for key in meta.get("_templates", {}):
        root = key.rsplit("_", 1)[0]
        if root == "NOP":
            nop = key
        if root == "BRA":
            bra = key
    return nop, bra


def build_rows(record, header, rows):
    """Stage-1 rows (new rows marked SCHED, for apply-project to fill) and
    layout_idx, the final indices of interest."""
    lay = record["layout"]
    mode = record["mode"]
    nop_v, bra_v = template_keys(header)
    if nop_v is None:
        raise RuntimeError("kernel has no NOP template (no padding?)")
    if mode == "branchy" and bra_v is None:
        raise RuntimeError("kernel has no BRA template for the back-branch")

    # the layout shifts byte offsets, so a jump-table kernel's EIATTR records
    # cannot survive it
    checks.refuse_indirect_rows(rows, "dual-path layout")

    # The hoist is a full-program permutation, like kerneltools.regflow_emit.apply_move:
    # labels ride rows but the plan is position-bound, so re-pin labels before
    # permuting (task the reported case's silicon divergence). Reuse is stripped from every
    # row except DEPBAR, whose bits 58-61 are its scoreboard immediate.
    rows = [dict(r) for r in rows]
    if lay["order"]:
        checks.repin_labels(rows, list(lay["order"]))
        rows = [rows[o] for o in lay["order"]]
    for r in rows:
        checks.strip_reuse_row(r)

    # every rewrite's old text must match its (reuse-stripped) row
    renames = {i: (old, new) for i, old, new in record["renames"]}
    for i, (old, _new) in renames.items():
        if not checks.texts_match(rows[i]["s"],
                                   checks.strip_reuse_text(old)):
            raise RuntimeError("row %d text mismatch: jsonl=%r plan=%r"
                               % (i, rows[i]["s"], old))

    deleted = set(lay["deletions"])
    lead = lay["lead"]
    guard = record["guard"]
    bad_lbl = sorted(i for i in deleted if rows[i].get("labels"))
    if bad_lbl:
        # a label on a merged-away load has no sound relocation: fail closed
        raise RuntimeError("deleted row(s) %s carry label definitions — "
                           "refusing" % bad_lbl)
    out, idx = [], {}
    for i, row in enumerate(rows):
        if i == lead:
            idx["guard_rows"] = [len(out), len(out) + 1]
            g0 = _new_row(nop_v, lay["guard_texts"][0])
            if row.get("labels"):
                # a branch to the lead must now enter at the guard: its labels
                # move onto the first inserted guard row
                g0["labels"] = list(row["labels"])
            out.append(g0)
            out.append(_new_row(nop_v, lay["guard_texts"][1]))
            if mode == "branchy":
                idx["bra_row"] = len(out)
                out.append(_new_row(nop_v, "@%s BRA 0x0" % guard["pred"]))
                idx["merged_row"] = len(out)
                out.append(_new_row(nop_v, lay["merged_text"]))
                idx["join_row"] = len(out)      # first row after merged
            else:
                idx["merged_row"] = len(out)
                out.append(_new_row(
                    nop_v, "@!%s %s" % (guard["pred"], lay["merged_text"])))
                idx["scalar_rows"] = list(range(
                    len(out), len(out) + len(lay["unaligned_texts"])))
                for t in lay["unaligned_texts"]:
                    out.append(_new_row(nop_v, "@%s %s"
                                        % (guard["pred"], t)))
            continue
        if i in deleted:
            continue
        if i in renames and renames[i][1] is not None:
            out.append(_edit_row(row, renames[i][1]))
        else:
            out.append(dict(row))

    # absorb the net growth from trailing NOP padding (never grow)
    grow = len(out) - len(rows)
    fixup_rows = (lay["group_size"] + 1) if mode == "branchy" else 0
    need = grow + fixup_rows
    tail_nops = 0
    for r in reversed(out):
        if r["s"].strip().rstrip(";").strip() == "NOP":
            tail_nops += 1
        else:
            break
    if tail_nops < need:
        raise RuntimeError("padding accounting: need %d trailing NOPs, "
                           "have %d" % (need, tail_nops))
    if grow:
        del out[len(out) - grow:]

    if mode == "branchy":
        # join label on the first row after the merged load
        join = dict(out[idx["join_row"]])
        join["labels"] = sorted(set(join.get("labels", [])) | {"L_JOIN"})
        out[idx["join_row"]] = join
        # the fixup block takes the first trailing NOP slots, reachable only via the guard
        first_nop = len(out) - (tail_nops - grow)
        idx["fixup_rows"] = list(range(first_nop,
                                       first_nop + fixup_rows))
        for n, t in enumerate(lay["unaligned_texts"]):
            r = _new_row(nop_v, t)
            if n == 0:
                r["labels"] = ["L_FIXUP"]
            out[first_nop + n] = r
        back = _new_row(nop_v, "BRA L_JOIN", target="L_JOIN")
        back["v"] = bra_v
        out[first_nop + len(lay["unaligned_texts"])] = back
        # numeric forward displacement (value = target_pc - row_pc)
        disp = (idx["fixup_rows"][0] - idx["bra_row"]) * 16
        out[idx["bra_row"]]["s"] = "@%s BRA 0x%x;" % (guard["pred"], disp)
    return out, idx


_LBL_REF_RE = re.compile(r"^(.+?)\s+(L_[\w$]+)$")
_HEX_TGT_RE = re.compile(r"^(.+?)\s+0x([0-9a-fA-F]+)$")
# pc-relative immediate transfer roots a layout change can mis-aim
_PCREL_BRANCH_ROOTS = frozenset(("BRA", "JMP", "BSSY", "CAL", "CALL"))


def verify_interim_listing(interim, new_rows, idx):
    """Static guard on the stage-1 cubin: it must re-disassemble to the planned
    rows (opcode roots by position), and every label/branch reference must
    encode its label row's new address. Parity cannot see a mis-aimed branch on
    an untested path (task the reported case); raises, which emit turns into
    `schedule_gate_failed`."""
    addrs, got = checks.extract_sass(interim)
    if len(got) != len(new_rows):
        raise RuntimeError("interim self-check: applied cubin has %d "
                           "instructions, plan has %d"
                           % (len(got), len(new_rows)))
    unresolved = [(q, t) for q, t in enumerate(got) if "`(" in t]
    if unresolved:
        raise RuntimeError("interim self-check: unresolved symbolic "
                           "pc-relative ref at pos %d: %r — encoded-"
                           "target equality cannot be proven"
                           % (unresolved[0][0], unresolved[0][1][:60]))
    label_pos = {}
    for q, r in enumerate(new_rows):
        for lab in r.get("labels") or []:
            if lab in label_pos:
                raise RuntimeError("interim self-check: duplicate label "
                                   "%r (rows %d and %d)"
                                   % (lab, label_pos[lab], q))
            label_pos[lab] = q
    for q, r in enumerate(new_rows):
        s = checks.norm(r.get("s", ""))
        t = checks.norm(got[q])
        if checks.root_of(s) != checks.root_of(t):
            raise RuntimeError("interim self-check: pos %d root mismatch: "
                               "plan=%r encoded=%r" % (q, s[:60], t[:60]))
        want = None
        m = _LBL_REF_RE.match(s)
        if m:
            if m.group(2) not in label_pos:
                raise RuntimeError(
                    "interim self-check: pos %d references label %r with "
                    "no defining row — cannot verify its encoded target"
                    % (q, m.group(2)))
            want = addrs[label_pos[m.group(2)]]
        elif r.get("target") in label_pos:
            want = addrs[label_pos[r["target"]]]
        elif q == idx.get("bra_row"):
            # the synthesized guard branch must encode the fixup block's first row
            want = addrs[idx["fixup_rows"][0]]
        if want is None:
            if checks.root_of(s) in _PCREL_BRANCH_ROOTS \
                    and re.search(r"\s-?0x[0-9a-fA-F]+$", s):
                # a pre-existing numeric branch has no label tying it to a row,
                # so its target cannot be verified: refuse
                raise RuntimeError(
                    "interim self-check: pos %d carries a numeric "
                    "branch target that no label pins (%r) — cannot "
                    "verify it survived the layout change" % (q, s[:60]))
            continue
        mt = _HEX_TGT_RE.match(t)
        if mt is None or int(mt.group(2), 16) != want:
            raise RuntimeError(
                "interim self-check: pos %d encoded target diverges from "
                "the plan: want 0x%x, encoded %r" % (q, want, t[:60]))


def verify_barriers_gate(cubin):
    """`verify_barriers.py --cfg` on the emitted cubin must report 0 blocking;
    every per-kernel "N blocking" line is summed, and none found fails."""
    script = os.path.join(_TOOLS, "verify_barriers.py")
    env = dict(os.environ, PYTHONHASHSEED="0")
    r = subprocess.run([sys.executable, script, "--cubin", cubin,
                        "--cfg", "--show", "5"],
                       capture_output=True, text=True, env=env,
                       timeout=300)
    counts = [int(x) for x in re.findall(r"(\d+) blocking", r.stdout)]
    if r.returncode != 0 or not counts:
        return None, ("verify_barriers failed rc=%d:\n%s\n%s"
                      % (r.returncode, r.stdout[-400:], r.stderr[-400:]))
    note = " | ".join(ln.strip() for ln in r.stdout.splitlines()
                      if "blocking" in ln) or r.stdout.strip()[-200:]
    return sum(counts), note


def parse_cubin(path):
    import extract_dataset
    return extract_dataset.parse_cubin(path)


def ptxas_program(orig, kern, rows):
    """``ptxas=`` for scheduling ``kern``, a kernel rebuilt from ``orig`` (ptxas's own): orig's
    words, and for each of kern's rows (``rows``, the dump rows it was assembled from) the row of
    orig it came from by its old_pc, None for a new row. The scheduler reads from it which barriers
    ptxas's waits rely on (sass_sched.wait_keep), in ptxas's order rather than the rebuilt one."""
    if len(rows) != len(kern["texts"]):
        raise RuntimeError("the rebuilt kernel has %d rows, the rows it was assembled from %d"
                           % (len(kern["texts"]), len(rows)))
    at = {a: i for i, a in enumerate(orig["addrs"])}
    src = []
    for q, r in enumerate(rows):
        pc = r.get("old_pc")
        if pc is None:
            src.append(None)
            continue
        pc = int(pc, 16) if isinstance(pc, str) else int(pc)
        if pc not in at:
            raise RuntimeError("row %d's old_pc 0x%x names no row of the original kernel"
                               % (q, pc))
        src.append(at[pc])
    # its texts name the sm_8x descriptor pairs, as schedule_plan names kern's
    # (orig is parse_cubin's, which records its arch; kern's names it when orig's dict does not)
    texts = name_hidden_desc(orig.get("arch") or kern.get("arch"), orig["texts"], kernel_encodings(orig))
    return (texts, list(orig["his"]), list(orig["addrs"]), src)


def schedule_plan(arch, kern, ptxas=None):
    """Scheduler(conservative).schedule_kernel on a kernel -> (plan, None) or (None, why). The
    plan is read back from KernelSchedule.packed_his, which refuses a schedule with any hazard,
    barrier hazard or infeasibility (wait_keep's and the pin plan's refusals among them), so a
    refused schedule never becomes a plan. ``ptxas``: ``(texts, his, addrs, rows)`` of ptxas's
    program when ``kern`` was rebuilt from it (ptxas_program), None when it is ptxas's own. On
    sm_80/86/87/89 the texts name each descriptor pair from ``kern``'s ``los`` and ``his``
    (regflow.program.name_hidden_desc), and a kernel without them is refused as hidden_desc_words."""
    if not arch:
        return None, "arch_unknown"
    from analyze_deps import decode_ctrl
    from regflow import mobility as rmob
    sched, why = rmob._scheduler(arch)
    if sched is None:
        return None, why
    try:
        # on sm_80/86/87/89 a global-memory word reads a descriptor pair its text never prints
        texts = name_hidden_desc(arch, kern["texts"], kernel_encodings(kern))
        ks = sched.schedule_kernel(texts, list(kern["his"]),
                                   addrs=list(kern["addrs"]),
                                   want_barriers=True, verify=True, ptxas=ptxas)
        words = [decode_ctrl(h) for h in ks.packed_his(list(kern["his"]))]
    except Exception as exc:
        return None, "%s: %s" % (type(exc).__name__, str(exc)[:300])
    return {name: [w[k] for w in words] for k, name in enumerate(
        ("stalls", "yields", "wrtdb", "readb", "watdb"))}, None


def checked_plan(arch, kern, where, ptxas=None):
    """`schedule_plan` plus fill_ctrl.assert_legal_encoding: every regflow
    control-word-writing path routes through it; raises AssertionError on an
    illegal (stall, yield) pair."""
    plan, why = schedule_plan(arch, kern, ptxas)
    if plan is None:
        return None, why
    checks.assert_ctrl_legal(kern.get("texts") or [], plan["stalls"],
                            plan["yields"], where,
                            addrs=kern.get("addrs"))
    return plan, None
