"""The rows a direct point inserts, their pinned stalls, and the path gate that proves
every store's address and data on the final layout (docs/KTIME_PLAN.md D17)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .direct_size import DISCARD_LINE, _launch, discard_spread
from .model import (
    CS2R_RESULT_FLOOR, KtimeError, PlannedPoint, STORAGE_STORE, META_WORDS, slot0_offset,
)
from .spell import mad_imm, min_u32

if TYPE_CHECKING:
    from .direct import DirectPlan

# Arches whose default schema has no plain STG.E [R.64+imm]: stores name the descriptor.
DESC_ARCHES = ("sm_103a",)

# Pinned stalls: the scheduler of record's largest answer on sm_100a/103a/120a unless said
# otherwise. A variable-latency source keeps 2 so a wait comes >= 2 cycles after it (S7).
SRC_STALL = 2

# Cycles a fixed-latency producer keeps before a reader of its result.
RESULT_FLOOR = {
    "SHF": 5, "IMAD": 7, "IADD3": 5, "LEA": 9, "IMAD.WIDE": 5,
    "CS2R": CS2R_RESULT_FLOOR, "MOV": 5,
}

DEFAULT_FLOOR = 12

# (producer, reader) floors that differ from the producer's own. LOP3 -> IMAD.WIDE is 6:
# the scheduler answers 5 in ktime's shapes, the law's cross-domain RAW is 5 (E0568), kbox's
# latency-safe stall is 6. MOV R, UR -> LOP3 stays 10: nothing stands below it on sm_100a/103a.
PAIR_FLOOR = {("MOV", "LOP3"): 10, ("LOP3", "IMAD.WIDE"): 6,
              ("MOV", "VIMNMX"): 7, ("VIMNMX", "IMAD.WIDE"): 7,
              ("UIADD3", "MOV"): 6, ("UMOV", "MOV"): 3}

# A uniform result read by a vector MOV at a later site.
UR_READ_FLOOR = 7

STORE_STALL = 2

# The last entry setup row before the first MOV R, UR of the address (verified 7 on sm_90a, 6 on sm_100a+).
SETUP_TAIL_STALL = 7

VARIANT_SINGLE, VARIANT_HELD, VARIANT_SPLIT = "single", "held", "split"

ADDR_R, ADDR_UR, ADDR_REBUILD = "r", "ur", "rebuild"

# Record-address homes tried before the per-point rebuild. Tests set it: (ADDR_UR,) skips the
# R pair and () forces the rebuild. The build memo keys on it.
RECORD_ORDER = (ADDR_R, ADDR_UR)


def record_order() -> tuple:
    return RECORD_ORDER


# The ablation hook (measurement-only variants; the build memo keys on it): nostore (STG ->
# NOP), nopblock (every row -> NOP), ef (evict-first), narrow (two-STG log entry), noshare,
# only=loop / only=straight, latewait (degrade instead of rebuild), nolate, nowide.
# The entry stamp and the exit block always stay real: they measure the overhead.
ABLATE_ENV = "KTIME_DIRECT_ABLATE"

ABLATE_VALUES = ("nostore", "nopblock", "ef", "narrow", "noshare",
                 "only=loop", "only=straight", "latewait", "nolate", "nowide")


def ablate() -> frozenset:
    """The values of ``KTIME_DIRECT_ABLATE``; an unknown one refuses."""
    raw = (os.environ.get(ABLATE_ENV) or "").strip()
    got = frozenset(v.strip() for v in raw.split(",") if v.strip())
    bad = sorted(got - set(ABLATE_VALUES))
    if bad:
        raise KtimeError("ktime_selection",
                         f"{ABLATE_ENV}={raw!r}: unknown value(s) {bad}; "
                         f"known: {', '.join(ABLATE_VALUES)}")
    for a, b in (("only=loop", "only=straight"), ("latewait", "nolate")):
        if {a, b} <= got:
            raise KtimeError("ktime_selection",
                             f"{ABLATE_ENV}: {a} and {b} exclude each other")
    return got


def ablate_specs(specs, *, which: Optional[frozenset] = None):
    """The ablation hook on one site's pinned [(text, stall, extra)]: same rows and stalls."""
    which = ablate() if which is None else which
    if not which & {"nostore", "nopblock", "ef"}:
        return specs
    out = []
    for t, st, x in specs:
        if "nopblock" in which or ("nostore" in which and t.startswith("STG")):
            out.append(("NOP", st, {}))
        elif "ef" in which and t.startswith("STG.E") and ".EF" not in t:
            out.append(("STG.E.EF" + t[len("STG.E"):], st, x))
        else:
            out.append((t, st, x))
    return out


@dataclass
class DirectContext:
    """What a point's rows need from the build: launch shape, record layout, the parameter's
    c[0x0] offset and the descriptor's."""
    arch: str
    grid: tuple
    block: tuple
    param_slot: int = 0
    words_per_warp: int = 0
    table_words: int = 0
    mem_desc: Optional[int] = None
    dual_clock: Optional[int] = None  # D18: the UR holding each warp's entry clock


def _root(text: str) -> str:
    toks = text.split()
    if not toks:
        return ""
    t = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
    if t.startswith("IMAD.WIDE") or t.startswith("UIMAD.WIDE"):
        return t.split(".")[0] + ".WIDE"
    return t.split(".")[0]


def _units(text: str) -> Tuple[set, set]:
    """(written, read) R/UR names of one of our rows: the first operand is the destination,
    a store or NOP writes none, .64/.WIDE forms write a pair."""
    body = text.split(None, 1)
    if len(body) < 2:
        return set(), set()
    root = _root(text)
    ops = [o.strip() for o in body[1].split(",")]
    names = [set(re.findall(r"\bU?R\d+\b", o)) for o in ops]

    def pair(n):
        k = 2 if n.startswith("UR") else 1
        return {n, f"{n[:k]}{int(n[k:]) + 1}"}
    if root in ("STG", "STL", "NOP"):
        reads = set().union(*names) if names else set()
        for o in ops:
            m = re.search(r"\[R(\d+)\.64", o)
            if m:
                reads |= pair(f"R{m.group(1)}")
        if root == "STG":
            # Every data lane: a .64's pair.
            reads |= {f"R{u}" for u in _store_lanes(text)}
        return set(), reads
    dst = set(names[0]) if names else set()
    if dst and (root.endswith(".WIDE") or ".64" in body[0]):
        dst = pair(next(iter(dst)))
    reads = set().union(*names[1:]) if len(names) > 1 else set()
    if root.endswith(".WIDE") and names[-1]:
        reads |= pair(next(iter(names[-1])))
    return dst, reads


def _pred_units(text: str) -> Tuple[set, set]:
    """(written, read) predicates of one of our rows (an ISETP writes its first operand)."""
    body = text.split(None, 1)
    if len(body) < 2:
        return set(), set()
    ops = [o.strip().lstrip("!") for o in body[1].split(",")]
    preds = [o for o in ops if re.fullmatch(r"U?P[0-6]", o)]
    guard = re.match(r"@!?(U?P[0-6])\s", text.lstrip())
    reads = {guard.group(1)} if guard else set()
    if "ISETP" in body[0] and preds and ops[0] == preds[0]:
        return {preds[0]}, reads | set(preds[1:])
    return set(), reads | set(preds)


def pin(rows: List[Tuple[str, dict]]) -> List[Tuple[str, int, dict]]:
    """[(text, stall floor, extra)]: each row keeps the cycles its fixed-latency results need
    before their first reader; a variable-latency source is read through its barrier wait."""
    n = len(rows)
    stall = []
    for text, _x in rows:
        r = _root(text)
        stall.append(SRC_STALL if r in ("S2R", "LDC", "LDCU", "LDL")
                     else STORE_STALL if r in ("STG", "STL") else 1)
    units = [_units(t) for t, _x in rows]
    # Predicates too (the range chain's ISETP -> ISETP -> SEL).
    units = [(w | pw, r | pr) for (w, r), (pw, pr)
             in zip(units, (_pred_units(t) for t, _x in rows))]
    for j in range(n):
        for i in range(j - 1, -1, -1):
            if not (units[i][0] & units[j][1]):
                continue
            root = _root(rows[i][0])
            if root in ("S2R", "LDC", "LDCU", "LDL"):
                continue
            need = PAIR_FLOOR.get((root, _root(rows[j][0])),
                                  RESULT_FLOOR.get(root, DEFAULT_FLOOR))
            have = sum(stall[i:j])
            if have < need:
                stall[j - 1] += need - have
    return [(t, s, dict(x or {})) for (t, x), s in zip(rows, stall)]


def rebuild_rows(r: dict, ctx: DirectContext, sb: int,
                 filt: Optional[Tuple[int, int]] = None) -> List[Tuple[str, dict]]:
    """Rows leaving the warp's record address in R{pair}: buffer + t * stride, t the global
    warp index (the exit block's derivation), launch shape baked in. The sources arm ``sb``;
    the first reader waits on it. Stores add slot 0's offset to their immediates."""
    gx, gy, gz, bx, by, bz, wpb = _launch(ctx.grid, ctx.block)
    stride = int(ctx.words_per_warp) * 4
    a = r["pair"]
    rt, rc = r["tid"], r["cta"]
    extra = list(r.get("extra") or ())
    ry = extra.pop(0) if by * bz > 1 else None
    rz = extra.pop(0) if bz > 1 else None
    cy = extra.pop(0) if gy * gz > 1 else None
    cz = extra.pop(0) if gz > 1 else None
    arm = {"wr": sb}
    rows = [(f"S2R R{rt}, SR_TID.X", arm)]
    if ry is not None:
        rows.append((f"S2R R{ry}, SR_TID.Y", arm))
    if rz is not None:
        rows.append((f"S2R R{rz}, SR_TID.Z", arm))
    rows.append((f"S2R R{rc}, SR_CTAID.X", arm))
    if cy is not None:
        rows.append((f"S2R R{cy}, SR_CTAID.Y", arm))
    if cz is not None:
        rows.append((f"S2R R{cz}, SR_CTAID.Z", arm))
    rows.append((f"LDC.64 R{a}, c[0x0][{hex(ctx.param_slot)}]", arm))
    alu = []
    if ry is not None:
        alu.append(mad_imm(rt, ry, bx, rt))
    if rz is not None:
        alu.append(mad_imm(rt, rz, bx * by, rt))
    if cy is not None:
        alu.append(mad_imm(rc, cy, gx, rc))
    if cz is not None:
        alu.append(mad_imm(rc, cz, gx * gy, rc))
    if wpb == 1:
        alu.append(f"LEA.HI R{rt}, R{rt}, R{rc}, RZ, 0x1b")
    else:
        alu.append(f"SHF.R.U32.HI R{rt}, RZ, 0x5, R{rt}")
        alu.append(mad_imm(rt, rc, wpb, rt))
    if filt is not None:
        # One range: the slot inside it, unsigned; several: the range chain. Then capped at
        # the discard slot after the ranges.
        n = sum(c for _f, c in filt)
        if len(filt) == 1:
            if filt[0][0]:
                alu.append(f"IADD3 R{rt}, PT, PT, R{rt}, -{hex(filt[0][0])}, RZ")
        else:
            alu += _slot_chain(f"R{rt}", f"R{rc}", filt, gx * gy * gz * wpb,
                               uniform=False, pred=f"P{FILTER_P}")
        m = discard_spread()
        if m > 1:
            # The discard spread: the line index from the pre-cap value.
            alu.append(f"LOP3.LUT R{rc}, R{rt}, {hex(m - 1)}, RZ, 0xc0, !PT")
        alu.append(min_row(rt, n, ctx.arch))
        if m > 1:
            alu.append(f"ISETP.GE.U32.AND P{FILTER_P}, PT, R{rt}, {hex(n)}, PT")
            alu.append(f"SEL R{rc}, R{rc}, RZ, P{FILTER_P}")
            alu.append(f"IMAD.WIDE.U32 R{a}, R{rt}, {hex(stride)}, R{a}")
            alu.append(f"IMAD.WIDE.U32 R{a}, R{rc}, {hex(DISCARD_LINE)}, R{a}")
            rows.append((alu[0], {"wait": 1 << sb}))
            rows += [(t, {}) for t in alu[1:]]
            return rows
    alu.append(f"IMAD.WIDE.U32 R{a}, R{rt}, {hex(stride)}, R{a}")
    rows.append((alu[0], {"wait": 1 << sb}))
    rows += [(t, {}) for t in alu[1:]]
    return rows


def copy_rows(pair: int, ur: int) -> List[Tuple[str, dict]]:
    return [(f"MOV R{pair}, UR{ur}", {}), (f"MOV R{pair + 1}, UR{ur + 1}", {})]


def desc_rows(desc: int, ctx: DirectContext, sb: int) -> List[Tuple[str, dict]]:
    return [(f"LDCU.64 UR{desc}, c[0x0][{hex(ctx.mem_desc)}]", {"wr": sb})]


def store_row(site: dict, ctx: DirectContext, word: int, data: int, sb: int,
              dp: DirectPlan, width: int = 32):
    """The STG of R{data} to clock word ``word``, read-armed on ``sb``, in nvdisasm's
    spelling so the identity ledger matches the redump. A rebuilt address lacks slot 0's
    offset, so the immediate adds it."""
    off = 4 * (META_WORDS + int(word))
    if dp.record != ADDR_UR:
        off += slot0_offset(ctx.table_words)
    desc = site.get("desc")
    if desc is None and dp.desc is not None:
        desc = dp.desc
    if desc is not None and ctx.mem_desc is not None:
        addr = f"desc[UR{desc}][R{site['pair']}.64+{hex(off)}]"
    else:
        addr = f"[R{site['pair']}.64+URZ+{hex(off)}]"
    op = {32: "STG.E", 64: "STG.E.64"}[width]
    return (f"{op} {addr}, R{data}", {"rd": sb})


def prod_store(pp: PlannedPoint, site: dict, ctx: DirectContext, sb: int, dp: DirectPlan):
    """THE HELD PRODUCER STAMP (D4.6): the store of the producer's clock, held in its register
    since the CS2R behind the producer row, beside the post stamp's store at ``site``; [] when
    the site holds none. The site's closing wait covers it."""
    prod = site.get("prod")
    if prod is None or pp.home_prod is None:
        return []
    return [store_row(site, ctx, pp.home_prod.slots[0], prod["reg"], sb, dp)]


def prod_capture(pp: PlannedPoint) -> Optional[Tuple[int, List[Tuple[str, int, dict]]]]:
    """(producer row, pinned rows) of the CS2R that reads the producer stamp right after the
    producer row, or None when the point holds no producer stamp."""
    if pp.home_prod is None or pp.home_prod.storage != STORAGE_STORE:
        return None
    for site in pp.home_prod.store["regs"]["sites"]:
        prod = site.get("prod")
        if prod is not None:
            return prod["row"], pin([(f"CS2R.32 R{prod['reg']}, SR_CLOCKLO", {})])
    return None


def wait_row(sb: int):
    return ("NOP", {"wait": 1 << sb})


def _addr_rows(site: dict, ctx: DirectContext, sb: int, dp: DirectPlan):
    rows = []
    if site.get("copy"):
        rows += copy_rows(site["pair"], dp.unit)
    elif "tid" in site:
        rows += rebuild_rows(site, ctx, sb)
    if site.get("desc") is not None and ctx.mem_desc is not None:
        # The store waits on the descriptor load's barrier.
        rows += desc_rows(site["desc"], ctx, sb) + [("NOP", {"wait": 1 << sb})]
    return rows


def site_specs(pp: PlannedPoint, k: int, ctx: DirectContext, dp: DirectPlan):
    """(head, stamp, tail) rows of the k-th site of ``pp``; a held pair's pre site is its
    stamp alone (its store rides the post site's)."""
    home0 = pp.home_pre if pp.home_pre is not None else pp.home
    info = home0.store
    sb, regs, variant = info["sb"], info["regs"], info["variant"]
    role = info["sites"][k][0]
    home = pp.home_pre if role == "pre" and pp.home_pre is not None else pp.home
    stamp = (f"CS2R.32 {home.regs[0]}, SR_CLOCKLO", {})
    if variant == VARIANT_HELD:
        if role == "pre":
            return [], stamp, []
        a = regs["sites"][1]
        if a.get("wide"):
            # The wide store: pre in the even register and word, post in the next.
            stores = [store_row(a, ctx, pp.home_pre.slots[0],
                                regs["data"]["pre"], sb, dp, width=64)]
        else:
            stores = [store_row(a, ctx, pp.home_pre.slots[0], regs["data"]["pre"], sb, dp),
                      store_row(a, ctx, pp.home.slots[0], regs["data"]["post"], sb, dp)]
        stores += prod_store(pp, a, ctx, sb, dp)
        tail = (_addr_rows(a, ctx, sb, dp) + stores
                + ([] if a.get("wait") else [wait_row(sb)]))
        return [], stamp, tail
    site = regs["sites"][k]
    # Each site reads its stamp into its own register.
    stamp = (f"CS2R.32 R{site['stamp']}, SR_CLOCKLO", {})
    if site.get("log"):
        rows = (_addr_rows(site, ctx, sb, dp) + prod_log_rows(site, ctx, sb, dp, ctx.arch)
                + log_rows(site, dp, ctx.arch))
        store = (log_store_rows(site, ctx, sb, dp)
                 + ([] if site.get("wait") else [wait_row(sb)]))
        if role == "post" or site.get("tail"):
            return [], stamp, rows + store
        return rows, stamp, store
    store = ([store_row(site, ctx, home.slots[0], site["stamp"], sb, dp)]
             + prod_store(pp, site, ctx, sb, dp)
             + ([] if site.get("wait") else [wait_row(sb)]))
    if role == "post" or site.get("tail"):
        return [], stamp, _addr_rows(site, ctx, sb, dp) + store
    return _addr_rows(site, ctx, sb, dp), stamp, store


def loop_store_rows(lp, st: dict, ctx: DirectContext, dp: DirectPlan):
    """THE LOOP STORE (D17): the specs that put loop ``lp``'s iteration count and start clock in
    their words at one of its ends. The lead covers the counter's last bump, which may sit right
    in front; the closing wait gives the registers back. THE PASS STORE leads with the pass's
    clock and the bump itself, and stores that clock too."""
    site, sb, (count, start, *last) = st["site"], st["sb"], st["data"]
    rows = _addr_rows(site, ctx, sb, dp) + [
        (f"MOV R{count}, {lp.reg_count}", {}), (f"MOV R{start}, {lp.reg_start}", {}),
        store_row(site, ctx, lp.count, count, sb, dp), store_row(site, ctx, lp.start, start, sb, dp)]
    lead = [("NOP", UR_READ_FLOOR, {})]
    if last:
        rows.append(store_row(site, ctx, lp.last, last[0], sb, dp))
        lead = [(f"CS2R.32 R{last[0]}, SR_CLOCKLO", 2, {}),
                (f"UIADD3 {lp.reg_count}, UPT, UPT, {lp.reg_count}, 0x1, URZ", UR_READ_FLOOR, {})]
    return lead + outside_floor(pin(rows + [wait_row(sb)]))


def spill_of(pp: PlannedPoint, k: int) -> List[dict]:
    """D19: the registers the k-th site of ``pp`` spills (spill.Victim.record: reg, slot, and
    where its STL and its LDL's wait go when not right around the site's rows); [] for none."""
    home0 = pp.home_pre if pp.home_pre is not None else pp.home
    info = home0.store
    if info["variant"] == VARIANT_HELD:
        return []
    return list(info["regs"]["sites"][k].get("spill") or ())


def spill_rows(pp: PlannedPoint, k: int, dp: DirectPlan):
    """D19's rows riding the k-th site's own run: (head, tail). Head: the STL of each victim
    whose STL is not earlier, then a wait on the site's index, so every STL has read its
    register before a row of ours writes it. Tail, behind the site's closing wait: each
    victim's LDL, then a wait on the index unless every LDL's wait goes late. Every row arms
    or waits the site's own index."""
    vs = spill_of(pp, k)
    if not vs:
        return [], []
    from ..regsite import spill as spill_mod
    home0 = pp.home_pre if pp.home_pre is not None else pp.home
    sb = home0.store["sb"]
    nbytes = spill_mod.frame_bytes(dp.spill.book.slots)
    head = [(spill_mod.stl_text(nbytes, v["slot"], v["reg"]), {"rd": sb})
            for v in vs if v["stl"] is None]
    head.append(("NOP", {"wait": 1 << sb}))
    tail = [(spill_mod.ldl_text(nbytes, v["slot"], v["reg"]), {"wr": sb})
            for v in vs]
    if any(v["wait"] is None for v in vs):
        tail.append(("NOP", {"wait": 1 << sb}))
    return head, tail


def wait_of(pp: PlannedPoint, k: int) -> Optional[Tuple[int, str]]:
    """(row, pos) of the k-th site's closing wait when the late wait moved it, else None."""
    home0 = pp.home_pre if pp.home_pre is not None else pp.home
    regs = home0.store["regs"]
    if home0.store["variant"] == VARIANT_HELD:
        return regs["sites"][1].get("wait") if k == 1 else None
    return regs["sites"][k].get("wait")


def tail_of(pp: PlannedPoint, k: int) -> Optional[Tuple[int, str]]:
    """(row, pos) of the k-th site's deferred store rows, else None."""
    home0 = pp.home_pre if pp.home_pre is not None else pp.home
    regs = home0.store["regs"]
    if home0.store["variant"] == VARIANT_HELD:
        return regs["sites"][1].get("tail") if k == 1 else None
    return regs["sites"][k].get("tail")


def min_row(ri: int, k1: int, arch: str) -> str:
    """R{ri} = min(R{ri}, k1) unsigned, in nvdisasm's spelling on ``arch`` (spell.min_u32)."""
    return min_u32(ri, ri, k1, arch)


def log_rows(site: dict, dp: DirectPlan, arch: str = "sm_100a") -> List[Tuple[str, dict]]:
    """PHASE 2: rows putting this firing's log entry address in R{rb} and its point id in
    the data pair's high half (_entry_rows)."""
    lg = site["log"]
    return _entry_rows(lg["ri"], lg["rb"], site["pair"], _pid_reg(site),
                       log_tag(lg["pid"], lg.get("post")), dp, arch)


def _entry_rows(ri: int, rb: int, pair: int, tag_reg: int, tag: int, dp: DirectPlan,
                arch: str) -> List[Tuple[str, dict]]:
    """One log entry's address in R{rb} (from the record address in R{pair}) and its tag in
    R{tag_reg}, the index taken in R{ri}. The per-warp counter URc counts entries (unclamped;
    the exit block stores it); the entry is ctr & (K - 1) under "ring" (last K survive) or
    min(ctr, K - 1) under "cap" (first K - 1 and the last)."""
    c, K = dp.log["counter"], dp.log["K"]
    if dp.log.get("overflow", "ring") == "cap":
        idx = min_row(ri, K - 1, arch)  # min(ctr, K - 1)
    else:  # ring: ctr & (K - 1)
        idx = f"LOP3.LUT R{ri}, R{ri}, {hex(K - 1)}, RZ, 0xc0, !PT"
    return [(f"MOV R{ri}, UR{c}", {}),
            (f"UIADD3 UR{c}, UPT, UPT, UR{c}, 0x1, URZ", {}),
            (idx, {}),
            (f"IMAD.WIDE.U32 R{rb}, R{ri}, 0x8, R{pair}", {}),
            (f"MOV R{tag_reg}, {hex(tag)}", {})]


# A log entry's hi32 is pid + 1 with bit 31 set for a pair's post stamp, so the decoder
# never pairs two posts or a deferred pre landing behind its post. Bit 30 marks the entry of
# a wait's producer stamp (THE HELD PRODUCER STAMP), written right before that wait's post.
LOG_ROLE_BIT = 1 << 31
LOG_PROD_BIT = 1 << 30


def log_tag(pid: int, post: bool) -> int:
    return (int(pid) + 1) | (LOG_ROLE_BIT if post else 0)


def log_prod_tag(pid: int) -> int:
    return (int(pid) + 1) | LOG_PROD_BIT


def log_store_rows(site: dict, ctx: DirectContext, sb: int, dp: DirectPlan):
    """The entry's store: lo32 the clock, hi32 pid + 1, as one STG.E.64 or two STG.E."""
    lg = site["log"]
    return _entry_store_rows(site, ctx, sb, dp, lg["rb"], site["stamp"], lg["ri"],
                             lg.get("wide", True))


def _entry_store_rows(site: dict, ctx: DirectContext, sb: int, dp: DirectPlan, rb: int,
                      lo: int, hi: int, wide: bool):
    """One log entry's store at R{rb}: R{lo} to lo32 and R{hi} to hi32, as one STG.E.64 of
    the pair R{lo}:R{lo + 1} when ``wide``, else two STG.E."""
    off = 4 * (META_WORDS + int(dp.log["base_word"]))
    if dp.record != ADDR_UR:
        off += slot0_offset(ctx.table_words)
    desc = site.get("desc")
    if desc is None and dp.desc is not None:
        desc = dp.desc
    if desc is not None and ctx.mem_desc is not None:
        def addr(o):
            return f"desc[UR{desc}][R{rb}.64+{hex(o)}]"
    else:
        def addr(o):
            return f"[R{rb}.64+URZ+{hex(o)}]"
    if wide:
        return [(f"STG.E.64 {addr(off)}, R{lo}", {"rd": sb})]
    return [(f"STG.E {addr(off)}, R{lo}", {"rd": sb}),
            (f"STG.E {addr(off + 4)}, R{hi}", {"rd": sb})]


def prod_log_rows(site: dict, ctx: DirectContext, sb: int, dp: DirectPlan,
                  arch: str = "sm_100a") -> List[Tuple[str, dict]]:
    """THE HELD PRODUCER STAMP in the firing log: the producer's own entry, its clock held in
    R{reg} since the CS2R behind the producer row and tagged ``log_prod_tag``, written by the
    post site right before the post's entry, so the two take consecutive counter values. Its
    own address pair and index register (``site["prod"]["log"]``), two STG.E; the site's
    closing wait covers them. [] for a site that holds no producer entry."""
    prod = site.get("prod")
    if prod is None or prod.get("log") is None:
        return []
    e = prod["log"]
    return (_entry_rows(e["ri"], e["rb"], site["pair"], e["ri"],
                        log_prod_tag(site["log"]["pid"]), dp, arch)
            + _entry_store_rows(site, ctx, sb, dp, e["rb"], prod["reg"], e["ri"], False))


def _counter_floor(specs):
    """Pad the rows behind the counter's last UIADD3 to UR_READ_FLOOR, so the next site's MOV
    reads the incremented value (within a site, pin's UIADD3 -> MOV floor holds the rest)."""
    i = next((k for k in range(len(specs) - 1, -1, -1)
              if specs[k][0].startswith("UIADD3")), None)
    if i is None:
        return specs
    have = sum(sp[1] for sp in specs[i:])
    if have < UR_READ_FLOOR:
        t, s_, x = specs[-1]
        specs = list(specs)
        specs[-1] = (t, s_ + UR_READ_FLOOR - have, x)
    return specs


def specs_for(pp: PlannedPoint, k: int, ctx: DirectContext, dp: DirectPlan):
    """(specs, i, tail): one site's pinned specs, the stamp's index, and its deferred store
    rows ([] when they follow the stamp). A deferred stamp keeps its own result floor."""
    head, stamp, tail = site_specs(pp, k, ctx, dp)
    # D19: the STLs and their wait lead the run, the LDLs follow the store's closing wait.
    sh, st_ = spill_rows(pp, k, dp)
    head, tail = sh + head, tail + st_
    if tail_of(pp, k) is None:
        return (_counter_floor(outside_floor(pin(head + [stamp] + tail))),
                len(head), [])
    specs = pin(head + [stamp])
    t, s_, x = specs[-1]
    specs[-1] = (t, max(s_, RESULT_FLOOR["CS2R"]), x)
    return specs, len(head), _counter_floor(outside_floor(pin(tail)))


# The most cycles any of our rows keeps before a reader of its result in another site.
OUTSIDE_FLOOR = max(RESULT_FLOOR["CS2R"], RESULT_FLOOR["MOV"],
                    RESULT_FLOOR["IMAD.WIDE"])


def outside_floor(specs):
    """A row reading a register no earlier row of its site wrote reads a value an earlier
    site made, maybe one kernel row later. Nothing checks a pinned stall (Llama-1B: a pre
    stamp read 3 cycles later returned the old value in 16 waits), so keep OUTSIDE_FLOOR
    cycles from the site's first row to every such reader."""
    written: set = set()
    out = list(specs)
    for j, (t, s_, x) in enumerate(out):
        w, r = _units(t)
        # R1, an STL/LDL's base, is the kernel's and settled where a spill may go
        # (spill.keep_out); the register an STL reads is the kernel's, settled where the STL
        # goes (spill.ready).
        outside = {u for u in r if u.startswith("R") and u not in written
                   and u != "R1" and _root(t) != "STL"}
        if outside and j > 0:
            have = sum(sp[1] for sp in out[:j])
            if have < OUTSIDE_FLOOR:
                pt, ps, px = out[j - 1]
                out[j - 1] = (pt, ps + OUTSIDE_FLOOR - have, px)
        written |= w
    return out


def dual_clock_rows(dp: DirectPlan, ctx: DirectContext) -> List[Tuple[str, int, dict]]:
    """D18: every warp's entry clock into UR{dual_clock} (untouched until the exit block's
    lifetime tail reads it) through the entry setup's scratch R, pinned."""
    s = dp.entry_r[0] if dp.entry_r else None
    if s is None:
        raise KtimeError("ktime_no_budget",
                         "the dual copy's entry clock needs the entry "
                         "setup's scratch R (the record address set once at "
                         "entry)")
    return pin([(f"CS2R.32 R{s}, SR_CLOCKLO", {}),
                (f"R2UR UR{ctx.dual_clock}, R{s}", {})])


def entry_rows(dp: DirectPlan, ctx: DirectContext) -> List[dict]:
    """The pinned setup in front of row 0: the record address into the R pair (ADDR_R) or
    the UR pair (the D8 ring's slot math), and the descriptor pair. [] for a rebuild
    without a descriptor."""
    from . import emit as emit_mod
    from . import epilogue as epi
    rows: List[dict] = []
    sb = dp.entry_sb
    specs: List[Tuple[str, int, dict]] = []
    if dp.record == ADDR_R:
        rt, rc = dp.entry_r[0], dp.entry_r[1]
        site = {"pair": dp.unit, "tid": rt, "cta": rc,
                "extra": list(dp.entry_r[2:])}
        specs += pin(rebuild_rows(site, ctx, sb, filt=dp.filter))
    elif dp.record == ADDR_UR:
        ekit = epi.EpilogueKit(r_tmp=dp.entry_r[0], ur_base=dp.unit,
                               ur_t=dp.entry_ur[0], ur_one=dp.entry_ur[1])
        from .model import KtimePlan
        kplan = KtimePlan(arch=ctx.arch, kernel="", function="", points=[],
                          shards=1, warp_slots=1,
                          words_per_warp=ctx.words_per_warp,
                          param_slot=ctx.param_slot, table_words=ctx.table_words)
        got = epi.slot_math_rows(ekit, kplan, ctx.grid, ctx.block,
                                 ctx.param_slot, pin_wr=sb, lead=0)
        if dp.filter is not None:
            got = _filter_ur_rows(got, ekit, dp.filter, ctx.grid, ctx.block)
        if dp.dual and ctx.table_words:
            # D18 dual layout: slot 0 sits past region L.
            last = got[-1]
            got[-1] = dict(last, sass=re.sub(
                r"0x[0-9a-f]+(, UR\d+)$",
                lambda m: hex(slot0_offset(ctx.table_words)) + m.group(1),
                last["sass"]))
        got[-1] = dict(got[-1], control=dict(got[-1]["control"],
                                             stall=SETUP_TAIL_STALL, **{"yield": 0}))
        rows += got
    if ctx.dual_clock is not None:
        specs += dual_clock_rows(dp, ctx)
    if dp.desc is not None and ctx.mem_desc is not None:
        specs += [(f"LDCU.64 UR{dp.desc}, c[0x0][{hex(ctx.mem_desc)}]", SRC_STALL,
                   {"wr": sb}), ("NOP", 1, {"wait": 1 << sb})]
    if dp.log is not None:
        # PHASE 2: the counter starts at zero; the first site's MOV comes UR_READ_FLOOR later.
        specs += [(f"UMOV UR{dp.log['counter']}, URZ", UR_READ_FLOOR, {})]
    for text, stall, extra in specs:
        rows.append(epi._row(text, emit_mod._ctrl(max(int(stall), 1), **extra)))
    return rows


# Predicates the entry setup's range tests write: no kernel row has run yet, all are free.
FILTER_UP = 0

FILTER_P = 0


def _filter_ur_rows(rows: List[dict], ekit, filt, grid=None, block=None) -> List[dict]:
    """The UR entry setup under a warp range: URt becomes the slot inside the range or the
    discard slot n after it (unsigned compare and select: sm_100a's schema has no uniform
    min), in front of the multiply that forms the record."""
    from . import epilogue as epi
    n = sum(c for _f, c in filt)
    t = ekit.ur_t
    i = next((k for k, r in enumerate(rows)
              if r["sass"].startswith(f"UIMAD.WIDE.U32 UR{ekit.ur_base}, UR{t},")),
             None)
    if i is None:
        raise KtimeError(
            "ktime_sched_verify",
            "capture_mode 'direct': the UR entry setup has no "
            f"'UIMAD.WIDE.U32 UR{ekit.ur_base}, UR{t}, ...' row to put the "
            "warp-range test in front of (epilogue.slot_math_rows changed "
            "its spelling); planner bug, the build is refused")
    ins = []
    if len(filt) == 1:
        if filt[0][0]:
            ins.append(f"UIADD3 UR{t}, UPT, UPT, UR{t}, -{hex(filt[0][0])}, URZ")
    else:
        # The range chain in URone (free until its UMOV 0x1 behind the multiply).
        gx, gy, gz, _bx, _by, _bz, wpb = _launch(grid, block)
        ins += _slot_chain(f"UR{t}", f"UR{ekit.ur_one}", filt,
                           gx * gy * gz * wpb, uniform=True,
                           pred=f"UP{FILTER_UP}")
    m = discard_spread()
    one = ekit.ur_one
    if m > 1:
        # The discard spread: the line index from the pre-cap value, in URone.
        ins.append(f"ULOP3.LUT UR{one}, UR{t}, {hex(m - 1)}, URZ, 0xc0, !UPT")
    ins.append(f"UISETP.GE.U32.AND UP{FILTER_UP}, UPT, UR{t}, {hex(n)}, UPT")
    ins.append(f"USEL UR{t}, UR{t}, {hex(n)}, !UP{FILTER_UP}")
    if m > 1:
        ins.append(f"USEL UR{one}, UR{one}, URZ, UP{FILTER_UP}")
    # Uniform compare -> select reads keep the conservative floor.
    out = rows[:i] + [epi._row(x, epi.alu_ctrl(DEFAULT_FLOOR)) for x in ins]
    if m > 1:
        # base += line * DISCARD_LINE in front of the slot multiply, with its wait.
        out.append(epi._row(
            f"UIMAD.WIDE.U32 UR{ekit.ur_base}, UR{one}, {hex(DISCARD_LINE)}, "
            f"UR{ekit.ur_base}", dict(rows[i]["control"])))
    return out + rows[i:]


def record(pp: PlannedPoint) -> Optional[dict]:
    """A point's direct-capture facts for the report."""
    home = pp.home if pp.home is not None else pp.home_pre
    if home is None or home.storage != STORAGE_STORE or not home.store:
        return None
    info = home.store
    regs = set()
    for s in info["regs"]["sites"]:
        for key in ("stamp", "tid", "cta"):
            if s.get(key) is not None:
                regs.add(f"R{s[key]}")
        if s.get("copy") or "tid" in s:
            regs |= {f"R{s['pair']}", f"R{s['pair'] + 1}"}
        regs |= {f"R{r}" for r in s.get("extra") or ()}
        if s.get("desc") is not None:
            regs |= {f"UR{s['desc']}", f"UR{s['desc'] + 1}"}
        if s.get("prod") is not None:
            regs.add(f"R{s['prod']['reg']}")
            e = s["prod"].get("log")
            if e is not None:
                regs |= {f"R{e['rb']}", f"R{e['rb'] + 1}", f"R{e['ri']}"}
    spilled = [dict(v) for x in info["regs"]["sites"] for v in x.get("spill") or ()]
    return {"variant": info["variant"], "sb": info["sb"],
            **({"spill": spilled} if spilled else {}),
            "regs": sorted(regs, key=lambda u: (u[:1], int(re.sub(r"\D", "", u)))),
            "copy": any(s.get("copy") for s in info["regs"]["sites"]),
            "rebuild": any("tid" in s for s in info["regs"]["sites"]),
            "sites": [{"role": r, "row": row, "pos": pos}
                      for r, row, pos in info["sites"]]}


def _store_operands(text: str):
    """``(address pair base, data register)`` of a direct STG, or None."""
    m = re.search(r"\[R(\d+)\.64[^\]]*\], R(\d+)", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _store_lanes(text: str) -> List[int]:
    """Every data register a direct STG reads, in lane order."""
    body = text.split(None, 1)[1] if text.lstrip().startswith("@") else text
    m = re.search(r"\],\s*R(\d+)", body)
    if not m:
        return []
    r = int(m.group(1))
    return [r, r + 1] if ".64" in body.split()[0] else [r]


# Path-gate edge kinds. Our rows behind an edge's source and in front of its landing run
# only on a physical step to the next row; a taken edge runs neither. A system call's
# return and a local callee's RET land on the gap after the CALL (the edit lane re-aims or
# re-bakes the return pc there, D13), so the rows in front of the landing run. An ``ft``
# not to the next row is a collective's jump: taken.
STEP_KINDS = frozenset({"ft", "brft", "bsync", "sync", "skip", "sys"})

LAND_KINDS = frozenset({"sys", "ret"})

KNOWN_KINDS = STEP_KINDS | LAND_KINDS | {"br", "back", "call"}


def row_edges(cfg, n: int) -> List[Tuple[int, int, bool, bool]]:
    """[(q, r, after, before)] per row edge: whether our rows behind q and in front of r run
    on it. An unknown kind runs neither (the gate then refuses rather than credits)."""
    out = []
    for b, (lo, hi) in enumerate(cfg.blocks):
        for r in range(lo, hi - 1):
            out.append((r, r + 1, True, True))
        q = hi - 1
        for t, kind in cfg.succ.get(b, ()):
            r = cfg.blocks[t][0]
            step = kind in STEP_KINDS and r == q + 1
            land = kind in LAND_KINDS
            out.append((q, r, step and kind != "ret", step or land))
    return [e for e in out if 0 <= e[0] < n and 0 <= e[1] < n]


def _data_writer(text: str) -> bool:
    """Does our row write a store's data: the clock read, or a log entry's point id?"""
    t = text.lstrip()
    return t.startswith("CS2R") or bool(re.match(r"MOV R\d+, 0x[0-9a-f]+$", t))


def path_gate(n: int, edges, before, after, kernel_writes,
              is_ours_store, loop_stores: Optional[dict] = None) -> List[tuple]:
    """The path gate on the final layout: on every CFG path, each direct store's address
    pair was last written by our rows and its data register by our clock read, or for a loop's
    own word by the MOV that ``loop_stores`` (``{store text: MOV text}``) names. A
    must-dataflow (intersection at joins) over ``edges``; our rows before/after a row run
    only where the edge says so. -> [(row, pos, text, why)]."""
    ins_of: List[List[Tuple[int, bool, bool]]] = [[] for _ in range(n)]
    outs_of: List[List[int]] = [[] for _ in range(n)]
    for e in edges:
        q, r, aft, bef = (e[0], e[1], e[2], e[2]) if len(e) == 3 else e
        ins_of[r].append((q, aft, bef))
        outs_of[q].append(r)
    bad: Dict[tuple, tuple] = {}

    def run(rows, st, row, pos):
        st = set(st)
        for t, c in rows:
            if is_ours_store(t, c):
                ops = _store_operands(t)
                if ops is not None:
                    a, d = ops
                    if ("A", f"R{a}") not in st or ("A", f"R{a + 1}") not in st:
                        bad[(row, pos, t)] = (row, pos, t, "address")
                    if ((loop_stores or {}).get(t, "D"), f"R{d}") not in st:
                        bad[(row, pos, t)] = (row, pos, t, "data")
                    lanes = _store_lanes(t)
                    for u in lanes[1:]:
                        # A .64's second lane is a held pair's post stamp or a log entry's
                        # point id.
                        if ("D", f"R{u}") not in st and ("A", f"R{u}") not in st:
                            bad[(row, pos, t)] = (row, pos, t, "data")
            w, _r = _units(t)
            for u in w:
                if u.startswith("UR"):
                    continue
                st = {x for x in st if x[1] != u}
                st.add(("D" if _data_writer(t) else "A", u))
                if t.startswith("MOV"):
                    st.add((t, u))      # a loop's word names the very MOV it needs
        return st

    # Per row: the state behind the kernel row alone (taken edge out) and behind its
    # after-run (fall-through out).
    bare: List[Optional[frozenset]] = [None] * n
    full: List[Optional[frozenset]] = [None] * n
    todo = list(range(n))
    rounds = 0
    while todo and rounds < 64 * max(1, n):
        rounds += 1
        r = todo.pop(0)
        ins = []
        for q, aft, bef in ins_of[r]:
            src = full[q] if aft else bare[q]
            if src is None:
                continue
            ins.append(run(before[r], set(src), r, "before") if bef else set(src))
        if r == 0:
            ins.append(run(before[0], set(), 0, "before"))
        if not ins:
            continue
        st = set.intersection(*ins)
        kw = set(kernel_writes(r))
        st = frozenset(x for x in st if x[1] not in kw)
        fu = frozenset(run(after[r], st, r, "after"))
        if bare[r] != st or full[r] != fu:
            bare[r], full[r] = st, fu
            for x in outs_of[r]:
                if x not in todo:
                    todo.append(x)
    return sorted(bad.values())


def _slot_chain(t: str, acc: str, segs, total: int, *, uniform: bool,
                pred: str) -> List[str]:
    """The range chain: ``acc`` = first_i minus the sizes of earlier ranges for the range
    ``t`` falls in, else ``total``, so ``t - acc`` is an in-range warp's slot and at least
    the discard slot otherwise. One unsigned compare pair and a select per range."""
    p = "U" if uniform else ""
    tp = "UPT" if uniform else "PT"
    out = [f"{p}MOV {acc}, {hex(total)}"]
    before = 0
    for first, n in segs:
        hi = first + n - 1
        if first:
            out.append(f"{p}ISETP.GE.U32.AND {pred}, {tp}, {t}, {hex(first)}, {tp}")
            out.append(f"{p}ISETP.LE.U32.AND {pred}, {tp}, {t}, {hex(hi)}, {pred}")
        else:
            out.append(f"{p}ISETP.LE.U32.AND {pred}, {tp}, {t}, {hex(hi)}, {tp}")
        out.append(f"{p}SEL {acc}, {acc}, {hex(first - before)}, !{pred}")
        before += n
    out.append(f"{p}IADD3 {t}, {tp}, {tp}, {t}, -{acc}, {'URZ' if uniform else 'RZ'}")
    return out


def _pid_reg(site: dict) -> int:
    """The register holding a log site's ``pid + 1``."""
    lg = site["log"]
    return site["stamp"] + 1 if lg.get("wide", True) else lg["ri"]
