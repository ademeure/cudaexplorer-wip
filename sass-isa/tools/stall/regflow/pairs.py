#!/usr/bin/env python3
"""regflow.pairs: the joint pair/vectorization solver over regflow's webs.

``solve_groups`` places groups of web closures on consecutive units of one
class at a base alignment, backtracking over bases (fewest candidates first,
in-place first); members whose regions overlap need disjoint targets. A merge
replaces min(i,j) and deletes max(i,j), so the later dest's region extends over
(min..max], and old-name scans refuse ``source_unavailable`` and
``merged_point_hazard``.

``pair_ffma2`` (FFMA+FFMA -> FFMA2) uses a lane model derived from the schema
swizzle table and sass_rw_rules._ffma2, not silicon: every result carries
``lane_model_validated: False`` and GPU emission must gate on it (the
classify and assemble checks cannot tell .HI_LO from .LO_HI).

``merge_loads`` (N x LDG.32 -> LDG.64/.128) needs identical guards, mods,
address base and webs and offsets {o, o+4[, o+8, o+12]}; any memory-ordering
row in the interval refuses ``memory_order``. Alignment is unprovable, so
results carry ``alignment_assumption`` and the CLI withholds rewrites unless
--assume-aligned. Deletions change barrier geometry: a schedule_kernel pass
must run before any silicon use.
"""

import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402
from regflow import memdeps  # noqa: E402
from regflow import regflow_native  # noqa: E402
from regflow.program import (name_of, names_of, unit_of,  # noqa: E402
                             units_of)
from regflow.rename import _sub_multi  # noqa: E402

_REG_TOK_RE = re.compile(r"^(R|UR)(\d+|Z)$")
_ADDR_RE = re.compile(r"^(.*\[[^\[\]]*?)(\+-?0x[0-9a-fA-F]+)?\]$")
_WIDTH_MODS = frozenset({"U8", "S8", "U16", "S16", "64", "128", "256"})

# the merge interval's memory/sync vocabulary is regflow.memdeps', shared
# with the mobility memory edges
_memory_blocked = memdeps.memory_blocked


# The SassAssembler emission gate (arch-selected schema, fail-closed).

_ASM = {}


def _schema_for_arch(arch):
    """-> (schema_path, schema_arch_label): SASS_ISA_SCHEMA, else the kernel's
    own arch schema (verifying against a sibling arch was the FHFMA bug), else
    the canonical sm_103a. The label names the schema that verified."""
    env = os.environ.get("SASS_ISA_SCHEMA")
    if env:
        return env, "env:SASS_ISA_SCHEMA"
    root = os.path.dirname(os.path.dirname(_TOOLS))       # repo root
    if arch:
        for cand in (str(arch), str(arch) + "a"):
            p = os.path.join(root, "schemas", cand, "schema.json")
            if os.path.exists(p):
                return p, cand
    return os.path.join(root, "schema.json"), "sm_103a"


def _assembler(arch=None):
    """Cached SassAssembler per schema -> (assembler, label); ``arch=None`` is
    the canonical sm_103a (FFMA2 is absent from sm_120a)."""
    schema, label = _schema_for_arch(arch)
    asm = _ASM.get(schema)
    if asm is None:
        tools = os.path.dirname(_TOOLS)
        if tools not in sys.path:      # regflow/cli.py puts only tools/stall on the path; sass_assemble is in tools/
            sys.path.insert(0, tools)
        import sass_assemble
        asm = sass_assemble.load(schema, allow_illegal=True)
        _ASM[schema] = asm
    return asm, label


def _assemble_verify(text, arch=None):
    """-> (canonical_text | None, reasons, schema_arch_label): only text whose
    bytes decode back to itself is accepted, returned in canonical spelling."""
    asm, label = _assembler(arch)
    try:
        out = asm.assemble(text)
    except Exception as e:
        return None, [str(e)[:160]] + [str(r)[:160] for r in
                                       getattr(e, "reasons", [])[:4]], label
    return out["sass"].rstrip(";").strip(), [], label


# Layer 1: members, groups, the joint solve.

class Member:
    """One placement-group slot: the web closure anchored at (inst, reg).
    ``pinned`` members (any rename refusal) may only no-op but keep exact
    region info; an unanalyzable closure refuses the whole solve."""
    __slots__ = ("inst", "reg", "label", "query", "pinned", "web_ids",
                 "units_mask", "width", "cls", "cur", "opts", "region",
                 "ext_forbidden", "ext_region", "excl")


def make_member(ka, inst_idx, reg, label):
    """-> (Member, []) or (None, reasons)."""
    q = ka.rename_query(inst_idx, reg)
    web = q.get("web")
    if web is None:
        return None, list(q["reasons"]) or ["member_unanalyzable"]
    bad = {"barrier_instruction", "opaque_instruction"} & set(q["reasons"])
    if bad:
        return None, sorted(bad)
    m = Member()
    m.inst, m.reg, m.label, m.query = inst_idx, reg, label, q
    m.pinned = bool(q["refused"])
    m.web_ids = frozenset(web["ids"])
    mask = 0
    for n in web["units"]:
        mask |= 1 << unit_of(n)
    m.units_mask = mask
    attr = ka.program.insts[inst_idx].regs[reg]
    m.width, m.cls, m.cur = attr.width, attr.kind, attr.base
    m.opts = {m.cur}
    if not m.pinned:
        m.opts |= {int(t[len(m.cls):]) for t in q["targets"]}
    m.region = frozenset(ka.webs.live.rows_live_in(m.web_ids) | {d for d, _n in web["defs"]})
    m.ext_forbidden = 0
    m.ext_region = frozenset()
    m.excl = frozenset()
    return m, []


def joint_exclusion(ka, members):
    """Free sets with co-members' webs excluded from the forbidden mask (they
    all move at once); solve_groups' disjointness rule re-checks them. Pinned
    members keep {cur}; the exclusion is recorded for compose_rewrites."""
    all_webs = frozenset(k for m in members for k in m.web_ids)
    for m in members:
        m.excl = all_webs - m.web_ids
        if m.pinned or not m.excl:
            continue
        q = ka.rename_query(m.inst, m.reg, exclude_webs=m.excl)
        if q["refused"]:        # cannot widen: keep the plain options
            continue
        m.opts = {m.cur} | {int(t[len(m.cls):]) for t in q["targets"]}


def _web_unit_masks(ka):
    return ka.web_unit_masks()      # cached on the analysis (M6)


def merge_extension(ka, points, exclude_web_ids, exclude_insts):
    """Merge-interval mask: units of webs live-in at ``points`` (excluded webs
    aside) plus every non-member write in the interval."""
    wu = _web_unit_masks(ka)
    excl = 0
    for k in exclude_web_ids:
        excl |= 1 << k
    m = 0
    for q in points:
        live = ka.webs.live.webs_in(q) & ~excl
        for k in units_of(live):
            m |= wu[k]
        if q not in exclude_insts:
            m |= ka.program.insts[q].writes
    return m


def _shift(mask, delta):
    return mask << delta if delta >= 0 else mask >> -delta


def solve_groups(ka, groups):
    """Joint solve of ``groups`` ([{"label", "align", "members"}]) -> {"solved",
    "bases", "moves", "placements"}, or a refusal naming the blocking group."""
    return regflow_native.run("solve_groups", _solve_groups_py, ka, groups)


def _solve_groups_py(ka, groups):
    """LEGACY: solve_groups' Python body."""
    # cross/within-group weld check: one closure cannot take two positions
    owner = {}
    for g in groups:
        for m in g["members"]:
            for k in m.web_ids:
                o = owner.get(k)
                if o is not None and o is not m:
                    return {"solved": False,
                            "reasons": ["webs_welded"],
                            "detail": "%s and %s share web %d"
                                      % (o.label, m.label, k)}
                owner[k] = m

    prepared = []
    for gi, g in enumerate(groups):
        members = g["members"]
        offs, o = [], 0
        for m in members:
            offs.append(o)
            o += m.width
        cls = members[0].cls
        if any(m.cls != cls for m in members):
            return {"solved": False, "reasons": ["mixed_class"],
                    "detail": g["label"]}
        align = g["align"]
        cands, refusals = [], {}
        universe = sorted({p - off for m, off in zip(members, offs)
                           for p in m.opts if p - off >= 0})
        for base in universe:
            if base % align:
                continue
            why, moves = [], 0
            for m, off in zip(members, offs):
                t = base + off
                if t == m.cur:
                    continue
                if m.pinned:
                    why.append("%s: pinned (%s), cannot move %s%d->%s%d"
                               % (m.label, ",".join(m.query["reasons"]),
                                  m.cls, m.cur, m.cls, t))
                elif t not in m.opts:
                    why.append("%s: %s%d not in free set"
                               % (m.label, m.cls, t))
                else:
                    moves += 1
            if why:
                refusals["%s%d" % (cls, base)] = why
            else:
                cands.append((moves, base))
        cands.sort()
        prepared.append({"gi": gi, "label": g["label"], "align": align,
                         "cls": cls, "members": members, "offs": offs,
                         "cands": cands, "refusals": refusals})

    order = sorted(range(len(prepared)),
                   key=lambda x: (len(prepared[x]["cands"]), x))
    placed = []          # (member, delta, shifted_mask, region)
    chosen = {}
    deepest = {"depth": -1, "why": {}}

    def attempt(pos):
        if pos == len(order):
            return True
        g = prepared[order[pos]]
        any_ok = False
        local = {}
        for moves, base in g["cands"]:
            new, why = [], []
            for m, off in zip(g["members"], g["offs"]):
                delta = base + off - m.cur
                sh = _shift(m.units_mask, delta)
                if sh & m.ext_forbidden:
                    why.append("%s: merge interval blocks %s%d"
                               % (m.label, m.cls, base + off))
                    break
                region = m.region | m.ext_region
                clash = None
                for (m2, _d2, sh2, r2) in placed + new:
                    if (region & r2) and (sh & sh2):
                        clash = m2
                        break
                if clash is not None:
                    why.append("%s: target overlaps %s"
                               % (m.label, clash.label))
                    break
                new.append((m, delta, sh, region))
            if why:
                local["%s%d" % (g["cls"], base)] = why
                continue
            placed.extend(new)
            chosen[g["label"]] = (base, new)
            if attempt(pos + 1):
                return True
            del placed[len(placed) - len(new):]
            del chosen[g["label"]]
            any_ok = True
        if not any_ok or pos > deepest["depth"]:
            if pos > deepest["depth"]:
                deepest["depth"] = pos
                merged = dict(g["refusals"])
                for k, v in local.items():
                    merged.setdefault(k, []).extend(v)
                deepest["why"] = merged
                deepest["label"] = g["label"]
                deepest["members"] = [
                    {"label": m.label, "pinned": m.pinned,
                     "reasons": list(m.query["reasons"])}
                    for m in g["members"]]
        return False

    if attempt(0):
        bases, moves, placements = {}, [], {}
        for g in prepared:
            base, new = chosen[g["label"]]
            bases[g["label"]] = "%s%d" % (g["cls"], base)
            for (m, delta, _sh, _r), off in zip(new, g["offs"]):
                placements[m.label] = "%s%d" % (m.cls, base + off)
                if delta:
                    moves.append((m, "%s%d" % (m.cls, base + off)))
        return {"solved": True, "bases": bases, "moves": moves,
                "placements": placements}
    return {"solved": False, "reasons": ["no_free_window"],
            "blocking_group": deepest.get("label"),
            "blocking_members": deepest.get("members", []),
            "candidate_refusals": {
                k: v for k, v in sorted(deepest["why"].items())[:40]}}


# Rewrite composition: every web's renames at once, closed-loop on the final text.

def compose_rewrites(ka, moves):
    """Apply every member move jointly -> (rewrites, per_inst_mapping, reasons);
    classify(final text) must equal the renamed sets."""
    p = ka.program
    per_inst = {}      # inst -> {old_name: (new_name, delta)}
    for m, target in moves:
        q = ka.rename_query(m.inst, m.reg, to=target,
                            exclude_webs=getattr(m, "excl", frozenset()))
        if q["refused"]:
            return None, None, ["member_move_failed:%s:%s"
                                % (m.label, ",".join(q["reasons"]))]
        delta = int(target[len(m.cls):]) - m.cur
        for j, rn in q["web"]["occs"]:
            a = p.insts[j].regs[rn]
            new = "%s%d" % (a.kind, a.base + delta)
            cur = per_inst.setdefault(j, {}).get(rn)
            if cur is not None and cur != (new, delta):
                return None, None, ["compose_conflict:%d:%s" % (j, rn)]
            per_inst[j][rn] = (new, delta)
    rewrites = []
    for j in sorted(per_inst):
        mapping = {rn: nv[0] for rn, nv in per_inst[j].items()}
        old = p.texts[j]
        new = _sub_multi(old, mapping)
        if not _verify_line(p, j, per_inst[j], new):
            return None, None, ["closed_loop_failed:%d" % j]
        rewrites.append([j, old, new])
    return rewrites, per_inst, []


def _verify_line(program, j, mapping, new_text):
    """classify(new_text) must equal the expected sets, each mapped register's
    units shifted by its own delta."""
    inst = program.insts[j]
    exp_r = set(names_of(inst.reads))
    exp_w = set(names_of(inst.writes))
    add_r, add_w = set(), set()
    for rn, (_new, delta) in mapping.items():
        a = inst.regs[rn]
        for u in a.read_units:
            exp_r.discard(name_of(u))
            add_r.add(name_of(u + delta))
        for u in a.write_units:
            exp_w.discard(name_of(u))
            add_w.add(name_of(u + delta))
    exp_r |= add_r
    exp_w |= add_w
    return _verify_expected(new_text, exp_r, exp_w)


def _verify_expected(text, exp_r, exp_w):
    try:
        rw = sass_rw.classify(text)
    except Exception:
        return False
    return set(rw.reads) == exp_r and set(rw.writes) == exp_w


# Shared merge helpers.

def _guard_norm(text):
    """The raw guard text, '' for none/@PT/@UPT; @!PT compares textually. Leading white space does not hide
    a guard (`\\t@P0 FFMA ...` is guarded)."""
    m = sass_rw.GUARD_RE.match(text.lstrip())
    if not m:
        return ""
    if m.group(3) == "T" and not m.group(1):
        return ""
    return m.group(0).strip()


def _same_block(ka, idxs):
    b = {ka.liveness.cfg.block_of[i] for i in idxs}
    return len(b) == 1


def _function_gate(ka, res):
    """The F1 function-level gates, surfaced before any member query."""
    if ka.liveness.unresolved:
        res["reasons"].append("cfg_unresolved")
    if (ka.program.unknown_control_roots
            and not ka.assume_unknown_noncontrol):
        res["reasons"].append("unknown_root_control_risk")
    return not res["reasons"]


def _split_src(tok):
    """FFMA source token -> {"kind": R|IMM|CMEM|OTHER, "prefix", "reg"}."""
    neg = tok.startswith("-")
    t = tok[1:] if neg else tok
    ab = t.startswith("|") and t.endswith("|") and len(t) > 2
    core = t[1:-1] if ab else t
    m = _REG_TOK_RE.match(core)
    if m:
        kind = "R" if m.group(1) == "R" else "UR"
        if m.group(2) == "Z":
            kind += "Z"
        return {"kind": kind, "neg": neg, "abs": ab, "reg": core,
                "tok": tok}
    if "[" in core or core.startswith(("c[", "cx[", "desc[")):
        return {"kind": "CMEM", "neg": neg, "abs": ab, "reg": None,
                "tok": tok}
    return {"kind": "IMM", "neg": neg, "abs": ab, "reg": None, "tok": tok}


def _wrap(prefix_neg, prefix_abs, core):
    if prefix_abs:
        core = "|%s|" % core
    if prefix_neg:
        core = "-" + core
    return core


# Layer 2: FFMA + FFMA -> FFMA2.

def pair_ffma2(ka, i, j):
    p = ka.program
    res = {"insts": [i, j], "refused": True, "reasons": [],
           "merged_text": None, "lane_order": None, "slot_plans": [],
           "assignment": None, "rewrites": [],
           "assemble_verified": False, "closed_loop_verified": False,
           "assemble_schema_arch": None,
           # lane routing is naming-derived and invisible to both flags above:
           # emission gates on this (emit_checks refuses FFMA2 until it flips)
           "lane_model_validated": False,
           "sm120a_runnable": False, "combos": []}
    if i == j or not all(0 <= x < p.n for x in (i, j)):
        res["reasons"] = ["inst_out_of_range"]
        return res
    for x in (i, j):
        if p.insts[x].barrier:
            res["reasons"].append("barrier_instruction")
        elif p.insts[x].opaque:
            res["reasons"].append("opaque_instruction")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res
    if not _function_gate(ka, res):
        return res
    if p.insts[i].root != "FFMA" or p.insts[j].root != "FFMA":
        res["reasons"] = ["not_ffma"]
        return res
    if not _same_block(ka, (i, j)):
        res["reasons"] = ["not_same_block"]
        return res

    gi, gj = _guard_norm(p.texts[i]), _guard_norm(p.texts[j])
    if gi != gj:
        res["reasons"].append("guard_mismatch")
    pi = sass_rw.parse_inst(p.texts[i])
    pj = sass_rw.parse_inst(p.texts[j])
    if pi[3] != pj[3]:
        res["reasons"].append("modifier_mismatch")
    if len(pi[4]) != 4 or len(pj[4]) != 4:
        res["reasons"].append("not_supported_form")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res

    # dests: plain non-RZ registers
    dests = {}
    for x, ops in ((i, pi[4]), (j, pj[4])):
        m = _REG_TOK_RE.match(ops[0])
        if not m or m.group(1) != "R" or m.group(2) == "Z":
            res["reasons"] = ["not_supported_form"]
            return res
        dests[x] = ops[0]

    # source slots: pair / register-broadcast / immediate-broadcast
    plans = []
    for slot, name in ((1, "a"), (2, "b"), (3, "c")):
        si, sj = _split_src(pi[4][slot]), _split_src(pj[4][slot])
        if si["kind"] != sj["kind"] or si["neg"] != sj["neg"] \
                or si["abs"] != sj["abs"]:
            res["reasons"].append("not_supported_form")
            continue
        k = si["kind"]
        if k == "R":
            if si["reg"] == sj["reg"]:
                plans.append({"slot": name, "kind": "broadcast",
                              "src": si})
            else:
                plans.append({"slot": name, "kind": "pair",
                              "src_i": si, "src_j": sj})
        elif k == "IMM":
            if si["tok"] != sj["tok"] or name == "a":
                res["reasons"].append("not_supported_form")
            else:
                plans.append({"slot": name, "kind": "imm", "src": si})
        else:   # RZ / UR / URZ / CMEM / OTHER — out of v1 scope
            res["reasons"].append("not_supported_form")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res

    # merged-point legality (old-name unit scans; see module docstring)
    earlier, later = min(i, j), max(i, j)
    E, L = p.insts[earlier], p.insts[later]
    if L.reads & E.writes:
        res["reasons"].append("source_unavailable")
    for q in range(earlier + 1, later):
        Q = p.insts[q]
        if Q.barrier or Q.opaque:
            res["reasons"].append("merged_point_hazard")
        elif (Q.writes & (L.reads | L.writes)) or (Q.reads & L.writes):
            res["reasons"].append("merged_point_hazard")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res

    # members
    members, mreasons = {}, []
    for x in (i, j):
        m, why = make_member(ka, x, dests[x], "dest[%d]" % x)
        if m is None:
            mreasons += why
        members[x] = m
    for pl in plans:
        if pl["kind"] != "pair":
            continue
        for x, key in ((i, "src_i"), (j, "src_j")):
            m, why = make_member(ka, x, pl[key]["reg"],
                                 "src_%s[%d]" % (pl["slot"], x))
            if m is None:
                mreasons += why
            pl[key + "_m"] = m
    if mreasons:
        res["reasons"] = sorted(set(mreasons))
        return res
    if members[i].web_ids & members[j].web_ids:
        res["reasons"] = ["dest_webs_interfere"]
        return res

    # merge-interval extension for the LATER dest web
    all_member_webs = set(members[i].web_ids) | set(members[j].web_ids)
    all_members = [members[i], members[j]]
    for pl in plans:
        if pl["kind"] == "pair":
            all_member_webs |= set(pl["src_i_m"].web_ids)
            all_member_webs |= set(pl["src_j_m"].web_ids)
            all_members += [pl["src_i_m"], pl["src_j_m"]]
    interval = list(range(earlier + 1, later + 1))
    members[later].ext_forbidden = merge_extension(
        ka, interval, all_member_webs, {earlier, later})
    members[later].ext_region = frozenset(interval)
    joint_exclusion(ka, all_members)

    guard = gi
    mods = "".join("." + t for t in pi[3])
    combo_fail = []
    a_pair = any(pl["slot"] == "a" and pl["kind"] == "pair"
                 for pl in plans)
    for f, s in ((i, j), (j, i)):
        for a_rev in ((False, True) if a_pair else (False,)):
            tag = "lane(%d,%d)%s" % (f, s, ",a_rev" if a_rev else "")
            groups = [{"label": "dest", "align": 2,
                       "members": [members[f], members[s]]}]
            for pl in plans:
                if pl["kind"] != "pair":
                    continue
                lo = pl["src_%s_m" % ("i" if f == i else "j")]
                hi = pl["src_%s_m" % ("j" if f == i else "i")]
                if pl["slot"] == "a" and a_rev:
                    lo, hi = hi, lo
                groups.append({"label": "src_" + pl["slot"], "align": 2,
                               "members": [lo, hi]})
            sol = solve_groups(ka, groups)
            if not sol["solved"]:
                combo_fail.append({"combo": tag, "solve": sol})
                continue
            # built after composition: a broadcast operand in a moved closure
            # is read at its post-rename name
            opc = "FFMA2%s" % mods
            dest_base = sol["bases"]["dest"]

            def build_merged(per_inst, _sol=sol, _a_rev=a_rev, _tag=tag):
                srcs, exp_r = [], set()
                for pl in plans:
                    if pl["kind"] == "pair":
                        sw = ("LO_HI" if (pl["slot"] == "a" and _a_rev)
                              else "HI_LO")
                        base = _sol["bases"]["src_" + pl["slot"]]
                        src = pl["src_i"]
                        srcs.append(_wrap(src["neg"], src["abs"], base)
                                    + ".F32x2." + sw)
                        exp_r |= _lane_names(base, 2)
                    elif pl["kind"] == "broadcast":
                        src = pl["src"]
                        new = per_inst.get(i, {}).get(
                            src["reg"], per_inst.get(j, {}).get(
                                src["reg"], (src["reg"], 0)))[0]
                        srcs.append(_wrap(src["neg"], src["abs"], new)
                                    + ".F32")
                        exp_r.add(new)
                    else:
                        srcs.append(pl["src"]["tok"])
                if guard:
                    gm = sass_rw.GUARD_RE.match(guard + " X")
                    exp_r.add("%s%s" % (gm.group(2), gm.group(3)))
                merged = "%s%s %s, %s" % (
                    guard + " " if guard else "", opc, dest_base,
                    ", ".join(srcs))
                # FFMA2 verifies against the canonical schema (absent from
                # sm_120a); the label says so
                canon, why, sch = _assemble_verify(merged)
                res["assemble_schema_arch"] = sch
                if canon is None:
                    res.setdefault("assemble_detail", {})[_tag] = why
                    return None, None, None, ["assemble_failed"]
                return canon, exp_r, _lane_names(dest_base, 2), []

            done = _finish_merge(ka, res, sol, earlier, later,
                                 build_merged)
            if done:
                res["lane_order"] = [f, s]
                res["slot_plans"] = [
                    {"slot": pl["slot"], "kind": pl["kind"],
                     "order": ("reversed" if (pl["slot"] == "a" and a_rev
                                              and pl["kind"] == "pair")
                               else "natural")}
                    for pl in plans]
                res["combos"] = combo_fail
                return res
            combo_fail.append({"combo": tag,
                               "reasons": list(res["reasons"])})
            res["reasons"] = []
    res["refused"] = True
    res["reasons"] = sorted({r for c in combo_fail
                             for r in c.get("reasons",
                                            c.get("solve",
                                                  {}).get("reasons", []))})
    res["combos"] = combo_fail
    return res


def _lane_names(base_name, width):
    m = _REG_TOK_RE.match(base_name)
    b = int(m.group(2))
    return {"R%d" % (b + k) for k in range(width)}


def _finish_merge(ka, res, sol, keep_idx, drop_idxs, build_merged):
    """Shared tail of both merge layers: compose the member moves first (the
    merged line uses post-rename names), build and verify the merged text with
    ``build_merged(per_inst)``, then override the merged/deleted lines. False
    with res["reasons"] on failure (the caller may retry a combo)."""
    if isinstance(drop_idxs, int):
        drop_idxs = [drop_idxs]
    rewrites, per_inst, why = compose_rewrites(ka, sol["moves"])
    if rewrites is None:
        res["reasons"] = sorted(set(why))
        return False
    merged_text, exp_reads, exp_writes, why = build_merged(per_inst)
    if merged_text is None:
        res["reasons"] = sorted(set(why))
        return False
    if not _verify_expected(merged_text, exp_reads, exp_writes):
        res["reasons"] = ["closed_loop_failed"]
        return False
    member_lines = {keep_idx} | set(drop_idxs)
    out = [[jj, old, new] for jj, old, new in rewrites
           if jj not in member_lines]
    res["member_line_renames"] = [
        [jj, old, new] for jj, old, new in rewrites if jj in member_lines]
    out.append([keep_idx, ka.program.texts[keep_idx], merged_text])
    for d in sorted(drop_idxs):
        out.append([d, ka.program.texts[d], None])
    out.sort(key=lambda r: r[0])
    res["refused"] = False
    res["reasons"] = []
    res["merged_text"] = merged_text
    res["assignment"] = {"bases": dict(sol["bases"]),
                         "placements": dict(sol["placements"]),
                         "moves": sorted(m.label for m, _t in sol["moves"])}
    res["rewrites"] = out
    res["assemble_verified"] = True
    res["closed_loop_verified"] = True
    return True


# Layer 3: N x LDG.32 -> LDG.64 / LDG.128.

def merge_loads(ka, idxs, assume_aligned=False):
    p = ka.program
    res = {"insts": list(idxs), "refused": True, "reasons": [],
           "merged_text": None, "assignment": None, "rewrites": [],
           "alignment_assumption": None, "dual_path": None,
           "assemble_verified": False, "closed_loop_verified": False,
           "assemble_schema_arch": None,
           "assume_aligned": bool(assume_aligned)}
    if len(idxs) not in (2, 4) or len(set(idxs)) != len(idxs) \
            or not all(0 <= x < p.n for x in idxs):
        res["reasons"] = ["inst_out_of_range" if any(
            not (0 <= x < p.n) for x in idxs) else "not_supported_form"]
        return res
    res["alignment_assumption"] = "8B" if len(idxs) == 2 else "16B"
    for x in idxs:
        if p.insts[x].barrier:
            res["reasons"].append("barrier_instruction")
        elif p.insts[x].opaque:
            res["reasons"].append("opaque_instruction")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res
    if not _function_gate(ka, res):
        return res
    if any(p.insts[x].root != "LDG" for x in idxs):
        res["reasons"] = ["not_ldg"]
        return res
    if not _same_block(ka, idxs):
        res["reasons"] = ["not_same_block"]
        return res

    parsed, guards = {}, set()
    for x in idxs:
        parsed[x] = sass_rw.parse_inst(p.texts[x])
        guards.add(_guard_norm(p.texts[x]))
    if len(guards) != 1:
        res["reasons"].append("guard_mismatch")
    mods0 = parsed[idxs[0]][3]
    if any(parsed[x][3] != mods0 for x in idxs):
        res["reasons"].append("modifier_mismatch")
    if set(mods0) & _WIDTH_MODS:
        res["reasons"].append("width_not_32")
    # members with an ordering/scope/volatile modifier are OPAQUE_MEM: fusing
    # two ordered accesses is a device-observable change, and the interval rule
    # below skips the members, so this is their only ordering gate
    if any(memdeps.classify_mem(p.insts[x]) != memdeps.PLAIN_LOAD
           for x in idxs):
        res["reasons"].append("ordered_load_member")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res

    # shape: dest reg + one address operand; base text + offset split
    offs, bases = {}, set()
    for x in idxs:
        ops = parsed[x][4]
        m = _REG_TOK_RE.match(ops[0]) if len(ops) == 2 else None
        am = _ADDR_RE.match(ops[1]) if len(ops) == 2 else None
        if m is None or m.group(1) != "R" or m.group(2) == "Z" \
                or am is None:
            res["reasons"] = ["not_supported_form"]
            return res
        bases.add(am.group(1))
        offs[x] = int(am.group(2)[1:], 16) if am.group(2) else 0
    if len(bases) != 1:
        res["reasons"] = ["address_mismatch"]
        return res
    base_expr = bases.pop()
    order = sorted(idxs, key=lambda x: offs[x])
    lowest = offs[order[0]]
    if [offs[x] - lowest for x in order] != [4 * k for k in
                                             range(len(idxs))]:
        res["reasons"] = ["offset_gap_wrong"]
        return res

    # address/guard identity: same read sets and webs at every load, unclobbered
    ar = p.insts[idxs[0]].reads
    if any(p.insts[x].reads != ar for x in idxs):
        res["reasons"] = ["address_mismatch"]
        return res
    uw = ka.webs.use_web
    for u in units_of(ar):
        if len({uw[(x, u)] for x in idxs}) != 1:
            res["reasons"].append("address_mismatch")
            break
    for x in idxs:
        if p.insts[x].writes & ar:
            res["reasons"].append("source_unavailable")
    lo_i, hi_i = min(idxs), max(idxs)
    memset = set(idxs)
    for q in range(lo_i + 1, hi_i):
        if q in memset:
            continue
        Q = p.insts[q]
        if _memory_blocked(Q):
            res["reasons"].append("memory_order")
        if Q.writes & ar:
            res["reasons"].append("merged_point_hazard")
    for x in idxs:                    # dest read/written before its slot
        dw = p.insts[x].writes
        for q in range(lo_i + 1, x):
            if q in memset:
                continue
            Q = p.insts[q]
            if (Q.writes | Q.reads) & dw:
                res["reasons"].append("merged_point_hazard")
    if res["reasons"]:
        res["reasons"] = sorted(set(res["reasons"]))
        return res

    members, mreasons = [], []
    for x in order:
        m, why = make_member(ka, x, parsed[x][4][0], "dest[%d]" % x)
        if m is None:
            mreasons += why
        else:
            if m.units_mask & ar:
                mreasons.append("address_dest_overlap")
            members.append(m)
    if mreasons:
        res["reasons"] = sorted(set(mreasons))
        return res
    all_webs = set()
    for m in members:
        if all_webs & m.web_ids:
            res["reasons"] = ["dest_webs_interfere"]
            return res
        all_webs |= m.web_ids
    for m in members:                 # merge-interval extension per member
        if m.inst == lo_i:
            continue
        pts = list(range(lo_i + 1, m.inst + 1))
        m.ext_forbidden = merge_extension(ka, pts, all_webs, memset)
        m.ext_region = frozenset(pts)
    joint_exclusion(ka, members)

    width = len(idxs)
    sol = solve_groups(ka, [{"label": "dest", "align": width,
                             "members": members}])
    if not sol["solved"]:
        res["reasons"] = list(sol.get("reasons", ["no_free_window"]))
        res["solve"] = {k: v for k, v in sol.items() if k != "solved"}
        return res

    mods2 = list(mods0)
    mods2.insert(1 if mods2[:1] == ["E"] else 0,
                 "64" if width == 2 else "128")
    suffix = ("" if lowest == 0 else
              "+0x%x" % lowest if lowest > 0 else "+-0x%x" % -lowest)
    guard = guards.pop()
    merged = "%sLDG.%s %s, %s%s]" % (
        guard + " " if guard else "", ".".join(mods2),
        sol["bases"]["dest"], base_expr, suffix)

    def build_merged(per_inst):
        # address/guard tokens are outside every member closure, so the text
        # already has final names; verified against the kernel's arch schema
        canon, why, sch = _assemble_verify(merged, arch=p.arch)
        res["assemble_schema_arch"] = sch
        if canon is None:
            res["assemble_detail"] = why
            return None, None, None, ["assemble_failed"]
        return (canon, set(names_of(ar)),
                _lane_names(sol["bases"]["dest"], width), [])

    ok = _finish_merge(ka, res, sol, lo_i,
                       [x for x in idxs if x != lo_i], build_merged)
    if not ok:
        res["refused"] = True
        return res

    # dual-path scaffold: the unaligned path is the original loads with dests
    # renamed onto the same final units
    renamed = {jj: new for jj, _old, new in res["member_line_renames"]}
    res["dual_path"] = {
        "alignment_assumption": res["alignment_assumption"],
        "aligned_text": res["merged_text"],
        "unaligned_texts": [renamed.get(x, p.texts[x]) for x in order],
        "dest_registers": [sol["placements"]["dest[%d]" % x]
                           for x in order],
        "register_consistency_verified": True,
    }
    if not assume_aligned:
        res["rewrites"] = []
        res["rewrites_withheld"] = True
    return res


# Generic window query (direct Layer-1 call).

def window_query(ka, inst_idx, which="all", align=None):
    p = ka.program
    res = {"inst": inst_idx, "which": which, "refused": True,
           "reasons": [], "assignment": None, "rewrites": [],
           "closed_loop_verified": False}
    if not (0 <= inst_idx < p.n):
        res["reasons"] = ["inst_out_of_range"]
        return res
    if align is not None and (not isinstance(align, int) or align < 1):
        res["reasons"] = ["bad_align"]
        return res
    inst = p.insts[inst_idx]
    if inst.barrier:
        res["reasons"] = ["barrier_instruction"]
        return res
    if inst.opaque:
        res["reasons"] = ["opaque_instruction"]
        return res
    if not _function_gate(ka, res):
        return res
    regs = []
    for m in sass_rw.REG_RE.finditer(inst.text):
        name = "%s%s" % (m.group(1), m.group(2))
        if m.group(2) in ("Z", "T") or name not in inst.regs \
                or name in regs:
            continue
        a = inst.regs[name]
        if which == "reads" and not a.read_units:
            continue
        if which == "writes" and not a.write_units:
            continue
        regs.append(name)
    if not regs:
        res["reasons"] = ["no_operands"]
        return res
    members, why = [], []
    for name in regs:
        m, w = make_member(ka, inst_idx, name, name)
        if m is None:
            why += w
        else:
            members.append(m)
    if why:
        res["reasons"] = sorted(set(why))
        return res
    joint_exclusion(ka, members)
    total = sum(m.width for m in members)
    if align is None:
        align = 1 << (max(total, 1) - 1).bit_length()
    sol = solve_groups(ka, [{"label": "window", "align": align,
                             "members": members}])
    res["align"] = align
    res["total_width"] = total
    if not sol["solved"]:
        res["reasons"] = list(sol.get("reasons", ["no_free_window"]))
        res["solve"] = {k: v for k, v in sol.items() if k != "solved"}
        return res
    rewrites, _pi, why = compose_rewrites(ka, sol["moves"])
    if rewrites is None:
        res["reasons"] = sorted(set(why))
        return res
    res["refused"] = False
    res["assignment"] = {"bases": dict(sol["bases"]),
                         "placements": dict(sol["placements"]),
                         "moves": sorted(m.label for m, _t in sol["moves"])}
    res["rewrites"] = rewrites
    res["closed_loop_verified"] = True
    return res
