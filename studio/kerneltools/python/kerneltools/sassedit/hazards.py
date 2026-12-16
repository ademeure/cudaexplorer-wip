"""Dependency hazards and control advisories of a decoded kernel, judged against the measured tables."""
from __future__ import annotations

import re as _re
from typing import Optional

from kerneltools.sassedit import session as _session
from kerneltools.sassedit import timing_source as ts


# Measured half-aware thresholds (B200 probes, db/pair_thresholds.sm_100a.json): a 64-bit
# destination's halves land at different cycles. IMAD.WIDE lo is exact from stall 3, hi from 5 (the
# flat 4 was falsified for hi readers); DADD hi 8. Other arches keep the conservative defaults.
_HALF_DEP_THRESHOLD = {
    "sm_100a": {
        ("fma_wide", "alu_heavy", "lo"): 3,
        ("fma_wide", "alu_light", "lo"): 3,
        ("fma_wide", "alu_heavy", "hi"): 5,
        ("fma_wide", "alu_light", "hi"): 5,
        # a same-pipe IMAD reader's hi is exact at 4; its lo exact at 1 stays unshipped headroom
        ("fma_wide", "fma_heavy", "hi"): 4,
        ("fp64", "alu_heavy", "hi"): 8,
        ("fp64", "alu_light", "hi"): 8,
    },
}


def half_latency(producer: str, consumer: str, half: str, arch: str = "sm_120a") -> Optional[int]:
    """Measured threshold for a reader of only ``half`` of a wide producer's pair, or None."""
    rows = _HALF_DEP_THRESHOLD.get(arch)
    if not rows:
        return None
    p = _analyze.pipe_class_of(producer, arch)
    c = _analyze.pipe_class_of(consumer, arch)
    if not p or not c:
        return None
    return rows.get((p, c, half))


def find_hazards(decoded, arch: str = "sm_120a"):
    """Under-stalled fixed-latency dependencies in a decoded instruction list (dicts with idx, op, stall,
    wr_barrier, wait_mask, dest, reads).

    A fixed-latency producer is flagged when a later row reads its destination before the need
    elapses and nothing unguarded overwrote it; variable-latency producers are scoreboard-covered.
    The need is NVIDIA's contract first (_read_need), else the July pair latency raised to the law's
    observed floor; on an arch without a contract (sm_100a, sm_103a) the July latency alone. UR
    producers are checked in their own namespace where the contract stands. A warp MMA's
    sources are read at their full widths. Each hazard carries ``contract``, ``observed`` and ``basis``.

    On ptxas output a mined pipe-pair cell gives no false positives; an unmined one falls back to the
    worst floor across arches and can flag ptxas's own spacing. The predicate channel is not tracked
    (control_advisories reports SETP -> @P): its window is non-monotone on sm_100a (ISETP stalls 1-3
    exact by a bypass, 4-12 stale), so raising a predicated pair's stall can break a working kernel."""
    hazards = []
    law_c = ts.has_contract(arch)
    # the UR channel, where NVIDIA's contract times it: (dest, reads) per row
    urw = ([ur_dest_and_reads(r.get("disasm") or r["op"]) for r in decoded] if law_c else None)
    for i, a in enumerate(decoded):
        if _never_runs(a):  # @!PT / @!UPT: writes nothing
            continue
        if urw is not None and urw[i][0] is not None:
            h = _ur_hazard(decoded, i, urw, arch)
            if h is not None:
                hazards.append(h)
        if a["dest"] is not None and _analyze._mma_result(a["op"], arch) is not None:
            # a write barrier on a warp MMA is a no-op on this arch: check it either way
            h = _mma_hazard(decoded, i, arch)
            if h is not None:
                hazards.append(h)
            continue
        if a["dest"] is None or (a["wr_barrier"] != 7 and _w_ends_check(a["op"], arch)):
            continue
        max_need = _analyze.pair_latency(a["op"], None, arch)  # the July tables' worst-case consumer
        # the law's worst floor and exceptions; _read_need reads the law only with a contract
        law_win = _law_window(arch, a["op"]) if law_c else None
        if max_need is None and law_win is None:
            continue
        max_need = max(max_need or 0, law_win or 0)
        if law_win is not None:
            # a read's need may be the edge's strong contract, above every row (CS2R.32 -> STG 13 vs
            # worst row 6)
            max_need = max(max_need, ts.edge_window(arch, a["op"]) or 0)
        if arch in _analyze._MMA_RESULT:
            max_need = max(max_need, max(_MMA_OPERAND_FLOOR.values()))
        a_text = a.get("disasm") or a["op"]
        # a wide dest covers both halves, and 64-bit sources their pairs, operand-precise
        a_dst = {a["dest"] + k for k in range(dest_pair_width(a["op"]))}
        cum = 0
        for j in range(i + 1, len(decoded)):
            cum += decoded[j - 1]["stall"]
            b = decoded[j]
            # A consumer's wait does not cover this dependency: the producer sets no write barrier, so
            # any barrier the consumer waits on was armed elsewhere and protects nothing.
            if _never_runs(b):
                hit, mma_in = set(), {}  # @!PT: reads nothing
            else:
                hit = a_dst & reads_pair_expanded(b["op"], b.get("disasm", ""), b["reads"])
                mma_in = (_mma_read_regs(b.get("disasm") or b["op"], arch)
                          if _analyze._mma_result(b["op"], arch) is not None else {})
            hit |= a_dst & set(mma_in)
            if hit:
                n = _read_need(a, a_text, a_dst, b, hit, mma_in, arch)
                if n is not None and cum < n["need"]:
                    regs = "+".join("R%d" % r for r in sorted(hit))
                    hazards.append({"producer": a["idx"], "op": a["op"], "reg": regs,
                                    "consumer": b["idx"], "stall_between": cum,
                                    "need_latency": n["need"], "contract": n["contract"],
                                    "observed": n["observed"], "basis": n["basis"],
                                    "detail": "[%d] %s -> %s read by [%d] %s after only %d cy (%s)"
                                              % (a["idx"], a["op"], regs, b["idx"], b["op"], cum,
                                                 _need_note(n["need"], n["contract"], n["observed"],
                                                            n["basis"]))})
                    break
            if b["dest"] is not None and not _guard_may_skip(b):
                # an unconditional overwrite retires only the registers it writes (MOV R4 after IMAD.WIDE
                # R4 leaves R5)
                a_dst -= _overwrite_regs(b, arch)
            if not a_dst or cum >= max_need:
                break
    return hazards


def _ur_hazard(decoded, i: int, urw, arch: str) -> Optional[dict]:
    """find_hazards' check of row ``i``'s UR destination: the first reader placed below its need
    (ts.pair_need with reg="UR<n>"), or None. A pair the law does not time is not flagged."""
    a = decoded[i]
    ud = urw[i][0]
    if a["wr_barrier"] != 7 and _w_ends_check(a["op"], arch):
        return None
    win = max(_law_window(arch, a["op"]) or 0, ts.edge_window(arch, a["op"]) or 0)
    if not win:
        return None
    a_text = a.get("disasm") or a["op"]
    a_dst = {ud + k for k in range(ur_dest_width(a_text))}
    cum = 0
    for j in range(i + 1, len(decoded)):
        cum += decoded[j - 1]["stall"]
        b = decoded[j]
        b_text = b.get("disasm") or b["op"]
        hit = (set() if _never_runs(b) else a_dst & ur_reads_expanded(b_text, urw[j][1]))
        if hit:
            best = None
            for r in sorted(hit):
                n = _pair_need(arch, a_text, b_text, reg="UR%d" % r)
                if n is None or n.get("floor") is None:
                    continue
                obs = (n.get("observed") or {}).get("value")
                c = n["status"] == "contract"
                cand = {"need": n["floor"], "contract": n["spacing"] if c else None,
                        "observed": obs, "basis": "contract" if c else "law"}
                if best is None or cand["need"] > best["need"]:
                    best = cand
            if best is not None and cum < best["need"]:
                regs = "+".join("UR%d" % r for r in sorted(hit))
                return {"producer": a["idx"], "op": a["op"], "reg": regs,
                        "consumer": b["idx"], "stall_between": cum,
                        "need_latency": best["need"], "contract": best["contract"],
                        "observed": best["observed"], "basis": best["basis"],
                        "detail": "[%d] %s -> %s read by [%d] %s after only %d cy (%s)"
                                  % (a["idx"], a["op"], regs, b["idx"], b["op"], cum,
                                     _need_note(best["need"], best["contract"],
                                                best["observed"], best["basis"]))}
        if urw[j][0] is not None and not _guard_may_skip(b):
            # an unconditional overwrite retires only the URs it writes
            a_dst -= ur_overwrite_regs(b_text, urw[j][0])
        if not a_dst or cum >= win:
            break
    return None


def _law_window(arch: str, opcode: str) -> Optional[int]:
    """The largest spacing any reader of ``opcode``'s result may need per the timing law, or None: how
    far find_hazards scans past the producer."""
    rec = ts.record(arch, _analyze._form_text(opcode))
    if rec["status"] not in ("contract", "contract-unknown"):
        return None
    floors = [r["floor"] for part in ("rows", "bounds", "consumers")
              for r in (rec.get(part) or {}).values()]
    floors += [e["floor"] for e in rec.get("exceptions") or ()]
    return max(floors) if floors else None


def _shift_regs(texts, reg: Optional[str]):
    """Registers renumbered down by a multiple of 8 per kind (alignment kept), hex 0x1, one label name:
    the same pair shape shares one memo entry."""
    names = " ".join(list(texts) + [reg or ""])
    base = {}
    for kind in ("R", "UR"):
        nums = [int(n) for n in _re.findall(r"(?<![\w.])%s(\d+)\b" % kind, names)]
        base[kind] = (min(nums) // 8) * 8 if nums else 0

    def sub(t):
        t = _re.sub(r"(?<![\w.])(U?R)(\d+)\b",
                    lambda m: "%s%d" % (m.group(1), int(m.group(2)) - base[m.group(1)]), t)
        return _analyze._LABEL.sub("`(L)", _analyze._HEX_IMM.sub("0x1", t))
    return [sub(t) for t in texts], (sub(reg) if reg else reg)


def _pair_need(arch: str, producer: str, consumer: str, reg: Optional[str] = None,
               as_guard: bool = False) -> Optional[dict]:
    """ts.pair_need memoized per pair shape: a pair costs ~1 ms of law resolution and kernels repeat
    shapes."""
    R = ts.resolver()
    if R is None:
        return None
    (p, c), r = _shift_regs((_analyze._law_text(producer), _analyze._law_text(consumer)),
                            reg and reg.upper())
    key = ("analyze.pair_need", R.law_digest(), ts.contract_ident(), arch, p, c, r, as_guard)
    m = _session.current().timing_memo
    if key not in m:
        _session.memo_put(m, key, ts.pair_need(arch, p, c, reg=r, as_guard=as_guard), cap=ts._MEMO_CAP)
    return m[key]


def _read_need(a: dict, a_text: str, a_dst: set, b: dict, hit: set, mma_in: dict,
               arch: str) -> Optional[dict]:
    """What ``b``'s read of producer ``a``'s registers ``hit`` needs: {need, contract, observed, basis},
    or None when nothing is known.

    Where NVIDIA's contract stands behind the read, its floor is the need and the July tables are
    ignored. On an arch without a contract the July pair latency alone (the law's value there is a
    class-wide flip that flagged ptxas's own spacing); on sm_120a without a contract row the larger of
    the July latency and the law's observed floor."""
    b_text = b.get("disasm") or b["op"]
    lat = _analyze.pair_latency(a["op"], b["op"], arch)
    floor = max([_MMA_OPERAND_FLOOR.get(role, 0) for r in hit for role in mma_in.get(r, ())], default=0)
    if floor:
        # the tensor pipe's operand RAW floor (metadata / scale A 7)
        lat = max(lat or 0, floor)
    # Half-aware July need on sm_100a: the flat 4 both false-flagged ptxas's stall-3 lo hops and missed
    # stale hi hops.
    half = None
    if lat is not None and len(a_dst) == 2:
        if len(hit) == 1:
            hl = half_latency(a["op"], b["op"], "lo" if min(a_dst) in hit else "hi", arch)
            if hl is not None:
                lat = half = hl
        else:
            # both halves read: the hi threshold can only raise the flat need, never relax it
            hl = half_latency(a["op"], b["op"], "hi", arch)
            if hl is not None:
                lat = half = max(lat, hl)
    best = None
    law_c = ts.has_contract(arch)
    for r in sorted(hit):
        n = _pair_need(arch, a_text, b_text, reg="R%d" % r)
        obs = ((n or {}).get("observed") or {}).get("value")
        if n is not None and n["status"] == "contract":
            cand = {"need": n["floor"], "contract": n["spacing"], "observed": obs, "basis": "contract"}
        elif half is not None:
            cand = {"need": half, "contract": None, "observed": obs, "basis": "tables"}
        elif not law_c:
            # no contract on this arch: the law's raw_cross 5 flagged CUTLASS's own cross-domain 4 on
            # sm_100a 140 times
            if lat is None:
                continue
            cand = {"need": lat, "contract": None, "observed": obs, "basis": "tables"}
        elif n is not None or lat is not None:
            f = n["floor"] if n is not None else None
            cand = {"need": max(lat or 0, f or 0), "contract": None, "observed": obs,
                    "basis": ("law+tables" if f is not None and lat is not None
                              else "law" if f is not None else "tables")}
        else:
            continue
        if best is None or cand["need"] > best["need"]:
            best = cand
    return best


_GUARD_ANY = _re.compile(r"^\s*@(!?)(U?P(?:\d+|T))\s", _re.I)


def _w_ends_check(opcode: str, arch: str) -> bool:
    """Whether a write barrier on ``opcode`` ends the stall check: yes on a variable-latency producer and
    on an fp64 D-op where fp64 is fixed latency (sm_100a, E0420), where ptxas relies on the W."""
    return (_analyze.is_scoreboard_producer(opcode, arch)
            or _analyze._base_of(strip_pred(opcode or "")) in _analyze._SB_FP64)


def _guard_of(row) -> tuple:
    m = _GUARD_ANY.match(row.get("disasm") or "")
    return (m.group(1) == "!", m.group(2).upper()) if m else None


def _guard_may_skip(row) -> bool:
    """Whether the row's guard may turn it off: its write then cannot end a hazard."""
    from rsi_core.sass_text import guard_may_skip
    return guard_may_skip(row.get("disasm") or "")


def _never_runs(row) -> bool:
    from rsi_core.sass_text import never_runs
    return never_runs(row.get("disasm") or "")


def _mma_ab_regs(mnemonic: str):
    """(A, B) register counts of a warp MMA spelling from its m16n8kK shape, or None (resolve.py's rule;
    a sparse A or B takes at least 2)."""
    p = mnemonic.split(".")
    shape = next((m for m in p[1:] if m.isdigit() and m.startswith("168") and len(m) > 3), None)
    if shape is None or p[0] not in _analyze._MMA_ROOTS:
        return None
    k = int(shape[3:])
    mods = set(p[1:])
    ab = {"HMMA": 32 if "TF32" in mods else 16, "IMMA": 4 if mods & {"S4", "U4"} else 8,
          "QMMA": 8, "OMMA": 4}[p[0]]
    sp = "SP" in mods
    a = -(-(16 * (k // 2 if sp else k) * ab) // 1024)
    b = -(-(8 * k * ab) // 1024)
    return (max(a, 2), max(b, 2)) if sp else (a, b)


# operand slot -> least distance from a fixed-latency write to the MMA reading it, sm_120a (tensor
# README, card C7): A0 6, sparse metadata and scale A 7
_MMA_OPERAND_FLOOR = {(1, 0): 6, (4, 0): 7, (4, 1): 7}


def _mma_read_regs(disasm: str, arch: str) -> dict:
    """{register: [(operand, index), ...]} of every register a warp MMA reads (1 A, 2 B, 3 C, 4 metadata
    or scale A, 5 scale B); a register named twice keeps both roles, so the stricter floor applies."""
    mn = _analyze._mnemonic_of(disasm)
    ops = _mma_operands(disasm)
    res = _analyze._mma_result(mn, arch)
    ab = _mma_ab_regs(mn) or (1, 1)
    mods = set(mn.split(".")[1:])
    widths = (ab[0], ab[1], res[2] if res else 1, 2 if {"SF", "SP"} <= mods else 1, 1)
    out = {}
    for pos, r in enumerate(ops[1:6], 1):
        if r is None:
            continue
        for k in range(widths[pos - 1]):
            out.setdefault(r + k, []).append((pos, k))
    return out


def _mma_operands(disasm: str):
    """The register numbers of a warp MMA's operands [D, A, B, C, ...] (None for RZ or a non-register)."""
    body = strip_pred(disasm or "").split(";")[0]
    toks = body.split(None, 1)
    out = []
    for t in (toks[1].split(",") if len(toks) == 2 else []):
        m = _re.match(r"\s*-?R(\d+)", t, _re.I)
        out.append(int(m.group(1)) if m else None)
    return out


def _need_note(need: int, contract, observed, basis: Optional[str]) -> str:
    """The ``(need ...)`` text of a hazard: NVIDIA's contract first, the silicon value beside it."""
    if contract is not None:
        out = "need %d: NVIDIA's contract %d" % (need, contract)
        if observed is not None:
            out += "; silicon observed %d%s" % (
                observed, ", a lower bound for the unsafe mode only" if observed < contract else "")
        return out
    if basis in ("law", "law+tables"):
        return ("need %d: NVIDIA's contract unknown; silicon observed %s, a need, not proof of "
                "safety%s" % (need, observed if observed is not None else "?",
                              "; July tables" if basis == "law+tables" else ""))
    return "need %d" % need


def _role_need(row: Optional[dict], table: Optional[int]) -> Optional[dict]:
    """One read's need from a law row and the July table: the row's floor under NVIDIA's contract, else
    the larger of the law's observed floor and the table value; None when both are unknown."""
    obs = ((row or {}).get("observed") or {}).get("value")
    if row is not None and row.get("spacing") is not None:
        return {"need": row["floor"], "contract": row["spacing"], "observed": obs, "basis": "contract"}
    f = row["floor"] if row is not None else None
    if f is None and table is None:
        return None
    return {"need": max(f or 0, table or 0), "contract": None, "observed": obs,
            "basis": "law+tables" if f is not None and table is not None else "law" if f is not None
            else "tables"}


def _mma_needs(opcode: str, arch: str) -> Optional[dict]:
    """A warp MMA's result needs per reader role (d0, d1, acc, ab, meta), contract first, plus ``width``
    and ``acc_type``; None when the result is not fixed latency on ``arch``."""
    mr = _analyze._mma_result(opcode, arch)
    if mr is None:
        return None
    lo, hi, width, acc = mr
    rec = ts.record(arch, _analyze._mnemonic_of(opcode))
    rows = rec["rows"] if rec["status"] == "fixed-over-15" else {}
    to_mma = (rec.get("consumers") or {}).get("to_mma") if rec["status"] == "fixed-over-15" else None
    return {"d0": _role_need(rows.get("raw_d0"), lo), "d1": _role_need(rows.get("raw_d1"), hi),
            "acc": _role_need(rows.get("raw_acc"),
                              None if acc in ("F32", "S32") else _analyze._MMA_F16_CHAIN[arch]),
            "ab": _role_need(to_mma, _analyze._MMA_D_TO_AB[arch].get(acc)),
            "meta": _role_need(to_mma, None), "width": width, "acc_type": acc}


def _mma_hazard(decoded, i: int, arch: str, notes: Optional[list] = None):
    """The first read of warp MMA ``decoded[i]``'s result that comes too early, as a find_hazards item.

    Needs are NVIDIA's contract (_mma_needs; HMMA F32 D0/D1 28, observed 20); where neither the law nor
    a table knows an MMA -> MMA read, the landing time stands in as a lower bound and ``notes`` gets an
    advisory. Each later MMA row is held until the tensor pipe takes it (_MMA_INTERVAL): ptxas packs
    MMAs back to back and relies on the hardware to space them."""
    a = decoded[i]
    nd = _mma_needs(a["op"], arch)
    width, acc = nd["width"], nd["acc_type"]
    need = {a["dest"] + k: nd["d0" if k < 2 else "d1"] for k in range(width)}
    waw_lo, waw_hi = _analyze._MMA_WAW[arch][acc]
    waw = {a["dest"] + k: (waw_lo if k < 2 else waw_hi) for k in range(width)}
    # a later MMA's C, A/B or metadata read can need more than a half's landing time
    extra = max([nd[k]["need"] for k in ("acc", "ab", "meta") if nd[k] is not None] or [0])
    if notes is not None:
        extra = max(extra, _analyze._MMA_AB_VENDOR[arch])  # walk on to where the advisory ends
    cum, last_mma = 0, 0
    for j in range(i + 1, len(decoded)):
        cum += decoded[j - 1]["stall"]
        b = decoded[j]
        b_mma = _analyze._mma_result(b["op"], arch)
        if b_mma is not None and not _guard_may_skip(b):
            # only an MMA that surely issues holds the pipe: a guarded filler earns no credit
            cum = max(cum, last_mma + _analyze._MMA_INTERVAL[arch])
            last_mma = cum
        if not need or cum >= max(max(n["need"] for n in need.values()), extra,
                                  max(waw[r] for r in need)):
            return None
        best, hit, unproven = None, [], []
        if b_mma is not None:
            ops = _mma_operands(b.get("disasm", ""))
            reads = {} if _never_runs(b) else _mma_read_regs(b.get("disasm") or b["op"], arch)
            for r, roles in reads.items():
                if r not in need:
                    continue
                hit.append(r)
                for pos, _k in roles:
                    role = "ab" if pos in (1, 2) else "acc" if pos == 3 else "meta"
                    n = nd[role]
                    if n is None and role != "acc":  # no contract, no number: the landing time
                        n = need[r]  # (a lower bound only)
                        unproven.append(r)
                    if n is not None and (best is None or n["need"] > best["need"]):
                        best = n
            unproven = sorted(set(unproven))
            written = set(range(ops[0], ops[0] + b_mma[2])) if ops and ops[0] is not None else set()
        else:
            hit = [] if _never_runs(b) else sorted(
                set(need) & reads_pair_expanded(b["op"], b.get("disasm", ""), b["reads"]))
            for r in hit:
                if best is None or need[r]["need"] > best["need"]:
                    best = need[r]
            written = ({b["dest"] + k for k in range(dest_pair_width(b["op"]))}
                       if b["dest"] is not None else set())
        if hit and best is not None and cum < best["need"]:
            regs = "+".join("R%d" % r for r in sorted(set(hit)))
            eff = best["need"]
            return {"producer": a["idx"], "op": a["op"], "reg": regs, "consumer": b["idx"],
                    "stall_between": cum, "need_latency": eff, "contract": best["contract"],
                    "observed": best["observed"], "basis": best["basis"],
                    "detail": "[%d] %s -> %s read by [%d] %s after only %d cy (%s; a warp MMA "
                              "result has no scoreboard on %s)"
                              % (a["idx"], a["op"], regs, b["idx"], b["op"], cum,
                                 _need_note(eff, best["contract"], best["observed"], best["basis"]),
                                 arch)}
        if notes is not None and unproven and cum < _analyze._MMA_AB_VENDOR[arch]:
            regs = "+".join("R%d" % r for r in unproven)
            notes.append({"idx": a["idx"], "kind": "mma_d_to_mma_unmeasured",
                          "consumer": b["idx"], "elapsed": cum, "reg": regs,
                          "need": _analyze._MMA_AB_VENDOR[arch], "contract": None, "observed": None,
                          "detail": "[%d] %s -> %s read as an operand of [%d] %s after %d cy: "
                                    "neither NVIDIA's contract nor a measured number covers this "
                                    "MMA -> MMA read on %s (%s accumulator). %d passes the landing "
                                    "time, a lower bound only; ptxas and NVIDIA's words space a "
                                    "dependent MMA %d"
                                    % (a["idx"], a["op"], regs, b["idx"], b["op"], cum, arch,
                                       acc or "untyped", cum, _analyze._MMA_AB_VENDOR[arch])})
            notes = None  # one advisory per producer
        # an accumulate chain is ordered by the C read checked above, not by the WAW floor
        chain = b_mma is not None and len(ops) > 3 and ops[3] is not None and ops[3] in need
        early = [] if chain or _never_runs(b) else sorted(r for r in written
                                                          if r in need and cum < waw[r])
        if early:
            eff = max(waw[r] for r in early)
            regs = "+".join("R%d" % r for r in early)
            return {"producer": a["idx"], "op": a["op"], "reg": regs, "consumer": b["idx"],
                    "stall_between": cum, "need_latency": eff, "contract": None,
                    "observed": eff, "basis": "tables",
                    "detail": "[%d] %s -> %s overwritten by [%d] %s after only %d cy (need %d: "
                              "the MMA writes it later, WAW; a silicon observation, NVIDIA's "
                              "contract gives no WAW spacing)"
                              % (a["idx"], a["op"], regs, b["idx"], b["op"], cum, eff)}
        if written and not _guard_may_skip(b):
            # A possible write counts for WAW above. Only a full write
            # ends the hazard for a later read.
            replaced = written if b_mma is not None else _overwrite_regs(b, arch)
            for r in replaced:
                need.pop(r, None)
    return None


_SETP_OPS = ("ISETP", "FSETP", "DSETP", "HSETP2", "PSETP")

# uniform SETP-family ops write their leading UP run like a SETP op (no July threshold)
_USETP_OPS = ("UISETP", "UFSETP", "UPSETP")

# predicate numbers here: P0..P6 are 0..6, UP0..UP6 are _UP + 0..6 (PT / UPT: none)
_UP = 8

_PRED_TOKEN = _re.compile(r"^!?(U?)P(\d+|T)$", _re.I)

_GUARD = _re.compile(r"^@!?(U?)P(\d+)", _re.I)


def _pnum(m) -> Optional[int]:
    if m is None or m.group(2).upper() == "T":
        return None
    return int(m.group(2)) + (_UP if m.group(1) else 0)


def _pname(k: int) -> str:
    return "UP%d" % (k - _UP) if k >= _UP else "P%d" % k


def _setp_written_preds(disasm: str):
    body = strip_pred(disasm)
    parts = body.replace(";", "").split(None, 1)
    if len(parts) < 2:
        return set()
    out = set()
    for tok in (t.strip() for t in parts[1].split(",")):
        m = _PRED_TOKEN.match(tok)
        if not m:
            break
        if _pnum(m) is not None and not tok.startswith("!"):
            out.add(_pnum(m))
    return out


def _pred_consumed(disasm: str, preds) -> bool:
    """Whether this row reads a predicate in ``preds``, as its guard or as a source operand: ptxas
    lowers predicated adds to unguarded select forms (``FSEL R6, R4, R2, !P0``)."""
    g = _GUARD.match(disasm.strip())
    if g and _pnum(g) in preds:
        return True
    body = strip_pred(disasm).replace(";", "")
    parts = body.split(None, 1)
    if len(parts) < 2:
        return False
    written = _pred_dest_slots(body)
    for k, t in enumerate(t.strip() for t in parts[1].split(",")):
        m = _PRED_TOKEN.match(t)
        if k not in written and m and _pnum(m) in preds:
            return True
    return False


# roots whose leading predicate operands are written, and how many at most (``VOTE.ALL P2, P3``
# reads P3); a SETP-family op writes its whole leading run
_PRED_DESTS_FIRST = {"PLOP3": 2, "VOTE": 1, "SHFL": 1, "LOP3": 1, "FCHK": 1,
                     "UPLOP3": 2, "ULOP3": 1, "VOTEU": 1}

# roots writing predicates right after a register destination, how many at most: carry-outs
# (``IADD3 R2, P0, P1, ...``), VIMNMX's two, VOTE's result (``VOTE.ANY R9, P1, P2`` reads P2)
_PRED_DESTS_AFTER_REG = {"IADD3": 2, "IADD": 1, "LEA": 1, "IMAD": 1, "VIMNMX": 2, "VOTE": 1,
                         "UIADD3": 2, "ULEA": 1, "UIMAD": 1, "VOTEU": 1}


def _pred_dest_slots(body: str) -> set:
    parts = (body or "").replace(";", "").split(None, 1)
    if len(parts) < 2:
        return set()
    root = _analyze._mnemonic_of(body).split(".")[0]
    toks = [t.strip() for t in parts[1].split(",")]
    if _PLAIN_PRED.match(toks[0]):
        limit, first = (len(toks) if root in _SETP_OPS + _USETP_OPS
                        else _PRED_DESTS_FIRST.get(root, 0)), 0
    elif _re.match(r"^U?R(\d+|Z)$", toks[0], _re.I):
        limit, first = _PRED_DESTS_AFTER_REG.get(root, 0), 1
    else:
        return set()
    out = set()
    for k in range(first, min(first + limit, len(toks))):
        if not _PLAIN_PRED.match(toks[k]):
            break
        out.add(k)
    return out


def _written_preds(disasm: str) -> set:
    body = strip_pred(disasm or "").replace(";", "")
    parts = body.split(None, 1)
    if len(parts) < 2:
        return set()
    toks = [t.strip() for t in parts[1].split(",")]
    return {k for k in (_pnum(_PRED_TOKEN.match(toks[j])) for j in _pred_dest_slots(body))
            if k is not None}


def _pred_guard_read(disasm: str, preds) -> bool:
    """Whether this row reads a predicate in ``preds`` at the guard distance: its @-guard, or a guard
    reader's operand."""
    g = _GUARD.match((disasm or "").strip())
    if g and _pnum(g) in preds:
        return True
    return _analyze._mnemonic_of(disasm).split(".")[0] in _analyze._GUARD_READERS


# arches where ISETP -> @P at distance 1 with stall 1-3 is exact (T31: sm_100a only)
_ISETP_WINDOW_ARCHES = frozenset(next(t for t in ts.TOMBSTONES if t["id"] == "T31")["arches"])


def control_advisories(decoded, arch: str = "sm_120a"):
    """Advisory control-word findings, never auto-fixed; find_hazards deliberately does not flag them.

    - predicate_understall: a written predicate read sooner than it needs: the law's pred_guard /
      pred_data floor where NVIDIA's contract stands (ISETP 13; 14 after a 64-bit producer), else the
      July threshold. On sm_100a (T31) the ISETP window is non-monotone, so raising the stall can
      break a working pair: a human or the scheduler decides.
    - yield_long_stall: yld=1 on a long stall costs ~15.6 cy/word at one-warp occupancy (sm_100a); a
      perf note only (yield never truncates a stall).
    - mma_d_to_mma_unmeasured (sm_120a): an MMA -> MMA read covered by neither contract nor
      measurement, past the landing time but below 29 (card C7)."""
    out = []
    law_arch = ts.has_contract(arch)
    for i, a in enumerate(decoded):
        if _never_runs(a):  # @!PT / @!UPT: writes nothing
            continue
        if a.get("dest") is not None and _analyze._mma_result(a["op"], arch) is not None:
            _mma_hazard(decoded, i, arch, notes=out)  # its hazard is find_hazards' to report
        if a.get("yield") and a.get("stall", 0) >= 12:
            out.append({"idx": a["idx"], "kind": "yield_long_stall",
                        "detail": "[%d] %s: yld=1 with stall=%d — ~15.6cy/word extra at "
                                  "1-warp occupancy (sm_100a measured); prefer yld=0 on "
                                  "long stalls in low-occupancy code"
                                  % (a["idx"], a["op"], a["stall"])})
        base = a["op"].split(".")[0].upper()
        a_text = a.get("disasm") or a["op"]
        g64 = _analyze._pred64_guard(a_text, arch)
        if base in _SETP_OPS:
            preds = _setp_written_preds(a["disasm"])
            thr = _analyze.arch_latency(base, arch)
        elif g64 is not None:  # IADD.64 R, P, R, R: the carry-out predicate
            toks = strip_pred(a.get("disasm") or "").replace(";", "").split(None, 1)
            m = _re.match(r"\s*P(\d)\s*$", toks[1].split(",")[1]) if len(toks) == 2 else None
            preds = {int(m.group(1))} if m else set()
            thr = None
        elif law_arch and _written_preds(a_text):
            # another predicate writer: the law's pred rows set the need; without one it is not checked
            preds, thr = _written_preds(a_text), None
        else:
            continue
        if not preds:
            continue
        data_thr = thr if base in _SETP_OPS else None
        if g64 is not None:  # a 64-bit compare or carry-out: the guard reads it later
            thr = max(thr or 0, g64[0])
            if data_thr is None:  # IADD.64's carry-out read as data: the law's data64
                data_thr = _analyze._PRED64_DATA[arch]
        # NVIDIA's contract through the law: its rows set the scan window, pair_need each read
        use_law = False
        if law_arch:
            p0 = _pname(min(preds))
            data = ("USEL UR0, UR0, UR0, %s" if p0.startswith("U") else "SEL R0, R0, R0, %s") % p0
            probes = [_pair_need(arch, a_text, t, p0, g)
                      for t, g in (("@%s BRA 0x0" % p0, True), (data, False))]
            use_law = probes[0] is not None
            if use_law:
                thr = max([thr or 0] + [n["floor"] for n in probes if n is not None])
        if thr is None:
            continue
        # a read's need may be the edge's strong contract, a guard read's too (ISETP -> @P0 POPC 26)
        win = max(thr, ts.edge_window(arch, a_text, guard=True) or 0) if use_law else thr
        cum = 0
        for j in range(i + 1, len(decoded)):
            cum += decoded[j - 1].get("stall", 0)
            if cum >= win:
                break
            b = decoded[j]
            guard = _pred_guard_read(b["disasm"], preds)
            need, contract, observed = thr, None, None
            if g64 is not None and not guard:
                need = data_thr  # a data read of a 64-bit predicate: not the guard read
            if use_law and _pred_consumed(b["disasm"], preds):
                read = sorted(p for p in preds if _pred_consumed(b["disasm"], {p}))
                g = guard
                if read[0] >= _UP:
                    # a uniform predicate is a guard read only as an @-guard (UISETP -> BRA.U at 9, 43k
                    # reads)
                    gm = _GUARD.match((b["disasm"] or "").strip())
                    g = gm is not None and _pnum(gm) == read[0]
                n = _pair_need(arch, a_text, b["disasm"], _pname(read[0]), g)
                if n is not None:
                    need, contract = n["floor"], n["spacing"]
                    observed = (n.get("observed") or {}).get("value")
            if _pred_consumed(b["disasm"], preds) and cum < need and not _never_runs(b):
                if (base == "ISETP" and j == i + 1 and cum <= 3 and arch in _ISETP_WINDOW_ARCHES):
                    break  # the measured distance-1 bypass window (sm_100a ISETP only, T31):
                    # ptxas uses it for ISETP -> @P BRA idioms; DSETP measured monotone
                if contract is not None:
                    why = _need_note(need, contract, observed, "contract")
                elif use_law and observed is not None:
                    why = _need_note(need, None, observed, "law")
                else:
                    why = ("measured stable threshold %d%s" % (
                        need, "; window is NON-monotone — do not blindly raise the stall, see "
                              "pred_stall_correctness" if arch in _ISETP_WINDOW_ARCHES else ""))
                out.append({"idx": a["idx"], "kind": "predicate_understall",
                            "consumer": b["idx"], "elapsed": cum, "need": need,
                            "contract": contract, "observed": observed,
                            "detail": "[%d] %s writes %s read by [%d] %s after only %d cy (%s)"
                                      % (a["idx"], a["op"], _pname(min(preds)), b["idx"], b["op"],
                                         cum, why)})
                break
            # a predicate read as data in time: a later guard read may still be early
            if _written_preds(b["disasm"]) & preds and not _guard_may_skip(b):
                break  # predicate overwritten (by a row that surely runs) before any reader
    return out


def _fma_has_reuse(disasm: str) -> bool:
    """Whether a dual-issue fma op keeps the read-port reuse full rate needs: a .reuse flag or a source
    read twice (canon R4,R5,R4 measures 3.86 without .reuse; distinct sources without it 1.98)."""
    if ".reuse" in (disasm or ""):
        return True
    ops = strip_pred(disasm or "")
    srcs = _REG.findall(ops.split(",", 1)[1]) if "," in ops else []  # source registers, after the dest
    return len(srcs) != len(set(srcs))


def reuse_regression(old_disasm: str, new_disasm: str, opcode: str,
                     arch: str = "sm_120a") -> Optional[str]:
    """A warning when an edit drops .reuse on a dual-issue fma op with distinct sources: throughput is
    read-port-halved (FADD.RM 1.98 vs 3.86). The bare assembler cannot emit .reuse, so re-assembling
    is the usual way to lose it; None when reuse survives through the operand layout."""
    base = (opcode or "").split(".")[0].split("_")[0]
    if _analyze.pipe_class_of(base, arch) != "fma_dual":
        return None
    if ".reuse" in (old_disasm or "") and not _fma_has_reuse(new_disasm):
        return ("edit DROPPED .reuse on a dual-issue fma op with DISTINCT sources -> "
                "read-port-HALVED throughput; "
                "keep the original encoding's .reuse (the bare assembler can't emit it)")
    return None


from kerneltools.sassedit import analyze as _analyze  # noqa: E402
from kerneltools.sassedit.operands import (  # noqa: E402
    _PLAIN_PRED, _REG, _overwrite_regs, dest_pair_width, reads_pair_expanded, strip_pred,
    ur_dest_and_reads, ur_dest_width, ur_overwrite_regs, ur_reads_expanded)
