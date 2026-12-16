"""Per-kernel views over the tables: the annotated listing, the row analysis, kernel cost and the
critical path."""
from __future__ import annotations

import re as _re
from typing import Optional


_OFFSET_RE = _re.compile(r"/\*([0-9a-fA-F]+)\*/")

# nvdisasm's inline annotation (SpillRefill, BRANCH_TARGETS): not instruction text
_NVDISASM_ANNOT_RE = _re.compile(r'\(\*"[^"]*"\*\)')


def _insn_text(line: str) -> str:
    body = line.split("*/", 1)[-1].split(";")[0]
    return " ".join(_NVDISASM_ANNOT_RE.sub(" ", body).split())


def annotate_sass(sass_text: str, cubin: bytes, kernel: Optional[str] = None,
                  live: Optional[dict] = None) -> str:
    """Append each instruction's decoded control span (``// [idx] {S.. Y W.. R.. B..}``) to an nvdisasm
    listing of one kernel.

    ``live`` (idx -> count, from rsi_core.nvdisasm.life_counts) adds ``live=<n>``, the registers
    ``nvdisasm -plr`` counts occupied there; a row the map lacks prints ``live=?``, never 0."""
    ct = _cubin.CubinText(cubin)
    by_idx = {i: enc for i, _off, enc in ct.instructions(kernel)}
    out = []
    for line in sass_text.splitlines():
        m = _OFFSET_RE.search(line)
        if m:
            idx = int(m.group(1), 16) // _cubin.INSTR_BYTES
            enc = by_idx.get(idx)
            if enc is not None and "//" not in line.split(";")[-1]:
                line = line.rstrip() + "    // [%d] %s" % (idx, _cubin.control_str(enc))
                if live is not None:
                    n = live.get(idx)
                    line += " live=%s" % ("?" if n is None else n)
        out.append(line)
    return "\n".join(out)


def disasm_by_idx(sass_text: str) -> dict:
    """Parse an nvdisasm ``-c`` listing into {instruction_idx: mnemonic+operands}."""
    out = {}
    for line in sass_text.splitlines():
        m = _OFFSET_RE.search(line)
        if m:
            out[int(m.group(1), 16) // _cubin.INSTR_BYTES] = _insn_text(line)
    return out


def chain_latency(opcode: str, arch: str, observed: bool = False) -> tuple:
    """(cycles, basis) the critical path chains on: the law's raw_same, raw_d0 or pred_data for a
    fixed-latency row, its release otherwise (LAW_BASIS), raised to NVIDIA's contract unless
    ``observed``; else kbox's latency table (TABLE_BASIS); else (1, None), unknown."""
    r = _analyze.law_row(opcode, arch)
    lat = _analyze.arch_latency(_analyze.strip_pred(opcode or ""), arch)
    if r:
        names = ("raw_same", "raw_d0", "pred_data") if r.get("fixed") else ("release",)
        for n in names:
            if _analyze._law_known(r.get(n)):
                # the default never stands on an observed lower bound
                d = _analyze._with_contract(n, r[n])
                if lat is not None and d["value"] < lat and not (
                        d["status"] in _analyze._LAW_MEASURED or d["status"] == "contract"):
                    break  # an unmeasured law value never lowers kbox's latency
                return int(r[n]["value"] if observed else d["value"]), _analyze.LAW_BASIS
    return (lat, _analyze.TABLE_BASIS) if lat is not None else (1, None)


def kernel_cost(rows, arch="sm_120a"):
    """Static pipe-bound cost floor: each row costs 1/peak cycles of its issue port, summed per port.

    Under the timing law's issue model different pipes overlap and one pipe serializes
    (analysis/sm120/pipes/README.md §1), so ``est_cycles_per_iter`` is max(bottleneck port, issued
    rows / (4 SMSPs x per_cycle)) and ``serialize_cy`` is a loose upper bound. A row's peak is the
    law's (law_peak) unless the law says unknown or an unmeasured law rate would lower kbox's class
    peak (COST_FALLBACK_BASIS). A fma_dual row without operand reuse costs double (READ_PORT_HALVED).
    ``peak_basis`` counts the rows each source priced."""
    with _analyze._row_memo():
        return _kernel_cost(rows, arch)


def _kernel_cost(rows, arch):
    from collections import defaultdict
    port = defaultdict(lambda: [0, 0.0])  # port -> [rows, cycles]
    unknown = 0
    basis = {}
    fallback = set()
    halved = 0
    for r in rows:
        cls = r.get("pipe")
        lp = _analyze.law_peak(r["disasm"], arch) if r.get("disasm") and \
            _analyze.throughput_basis(r["disasm"], arch) == _analyze.LAW_BASIS else None
        if lp is not None and cls is not None and _analyze._pipe_peak(cls, arch) \
                and lp["value"] > _analyze._pipe_peak(cls, arch) + 1e-12 \
                and _analyze.law_interval_status(r["disasm"], arch) not in _analyze._LAW_MEASURED:
            lp = None  # an unmeasured law rate never lowers the class price
        if cls is None and lp is not None:
            # no catalog class (a no-issue entry) but a law rate: the port is the law's unit
            lu = (_analyze.law_units(r["disasm"], arch) or {}).get("value") or []
            cls = {"fmaheavy": "fma"}.get(lu[0], lu[0]) if lu else None
            if cls is None:
                lp = None
        peak = lp["value"] if lp is not None else _analyze._pipe_peak(cls, arch)
        if not peak:
            unknown += 1
            continue
        b = _analyze.LAW_BASIS if lp is not None else _analyze.COST_FALLBACK_BASIS
        if lp is None:
            fallback.add(_analyze._mnemonic_of(r.get("disasm") or "") or cls)
        # a fma_dual op without operand reuse is read-port-halved (silicon-verified); rows without a
        # disasm keep the harvested peak, which had reuse
        if cls == "fma_dual" and r.get("disasm") and not _analyze._fma_has_reuse(r["disasm"]):
            peak = peak / 2.0
            halved += 1
            b += _analyze.READ_PORT_HALVED
        basis[b] = basis.get(b, 0) + 1
        p = _analyze._port_of(cls)
        port[p][0] += 1
        port[p][1] += 1.0 / peak
    law = _analyze.issue_law(arch)
    if not port:
        n_issue = issued_rows(rows)
        issue_cy = round(n_issue / (_analyze.SMSPS_PER_SM * law["per_cycle"]), 2) if law else None
        return {"ports": {}, "bottleneck_port": None,
                "est_cycles_per_iter": issue_cy if law else 0.0,
                "unknown_insts": unknown, "issue_floor_cy": issue_cy, "law": law,
                "model": "overlap" if law else "range", "issued_insts": n_issue,
                "peak_basis": basis, "fallback_forms": sorted(fallback)[:20],
                "read_port_halved_insts": halved}
    bn = max(port, key=lambda p: port[p][1])
    overlap_cy = round(port[bn][1], 2)
    serialize_cy = round(sum(cy for _c, cy in port.values()), 2)
    n_issue = issued_rows(rows)
    issue_cy = round(n_issue / (_analyze.SMSPS_PER_SM * law["per_cycle"]), 2) if law else None
    return {"ports": {p: {"count": c, "port_cycles": round(cy, 2)}
                      for p, (c, cy) in sorted(port.items())},
            "bottleneck_port": bn,
            # with a law, different pipes overlap, bounded by issue; without one the cost lies in
            # [overlap .. serialize]
            "est_cycles_per_iter": max(overlap_cy, issue_cy) if law else overlap_cy,
            "issue_floor_cy": issue_cy,
            "overlap_floor_cy": overlap_cy, "serialize_cy": serialize_cy,
            "model": "overlap" if law else "range", "law": law,
            "n_active_ports": len(port), "unknown_insts": unknown, "issued_insts": n_issue,
            "peak_basis": basis, "fallback_forms": sorted(fallback)[:20],
            "read_port_halved_insts": halved}


def issued_rows(rows) -> int:
    """How many rows take an issue slot: all but the never-run padding after a final unguarded EXIT (its
    self-BRA and trailing NOPs)."""
    def root(r):
        d = (r.get("disasm") or "").strip()
        toks = d.split()
        return "" if not toks or d.startswith("@") else toks[0].split(".")[0]
    n = k = len(rows)
    while k and root(rows[k - 1]) == "NOP":
        k -= 1
    if k > 1 and root(rows[k - 1]) == "BRA" and root(rows[k - 2]) == "EXIT":
        return k - 1
    return k if k and root(rows[k - 1]) == "EXIT" else n


def listing_rows(sass_text: str, cubin: bytes, kernel: Optional[str] = None) -> list:
    """``(idx, line, encoding)`` per line of an nvdisasm ``-c`` listing whose slot the cubin holds, in
    listing order (decode_kernel's rows, and reschedule's)."""
    by_idx = {i: enc for i, _off, enc in _cubin.CubinText(cubin).instructions(kernel)}
    rows = []
    for line in sass_text.splitlines():
        m = _OFFSET_RE.search(line)
        if not m:
            continue
        idx = int(m.group(1), 16) // _cubin.INSTR_BYTES
        enc = by_idx.get(idx)
        if enc is not None:
            rows.append((idx, line, enc))
    return rows


def decode_kernel(sass_text: str, cubin: bytes, kernel: Optional[str] = None):
    """Decode an nvdisasm ``-c`` listing with its cubin into decode_instr() dicts, in listing order."""
    return [_cubin.decode_instr(idx, _insn_text(line), enc)
            for idx, line, enc in listing_rows(sass_text, cubin, kernel)]


def critical_path(decoded, arch: str = "sm_120a") -> dict:
    """Latency-bound estimate: the longest register-dependency chain, each row weighted by
    chain_latency (one warp, no ILP).

    Returns {cycles, observed_cycles (the chain on the law's silicon values, a lower bound),
    basis: {basis: rows}, unknown_insts, fallback_forms}."""
    with _analyze._row_memo():
        ready, ready_o, mx, mx_o = {}, {}, 0, 0
        basis = {}
        fallback = set()
        unknown = 0
        for d in decoded:
            row = d.get("disasm") or d["op"]
            lat, b = chain_latency(row, arch)
            lat_o = chain_latency(row, arch, observed=True)[0] if b == _analyze.LAW_BASIS else lat
            if b is None:
                unknown += 1
            else:
                basis[b] = basis.get(b, 0) + 1
                if b != _analyze.LAW_BASIS:
                    fallback.add(_analyze._mnemonic_of(row))
            done = max([ready.get(r, 0) for r in d["reads"]] or [0]) + lat
            done_o = max([ready_o.get(r, 0) for r in d["reads"]] or [0]) + lat_o
            if d["dest"] is not None:
                ready[d["dest"]], ready_o[d["dest"]] = done, done_o
            mx, mx_o = max(mx, done), max(mx_o, done_o)
    return {"cycles": mx, "observed_cycles": mx_o, "basis": basis, "unknown_insts": unknown,
            "fallback_forms": sorted(fallback)[:20]}


def critical_path_cycles(decoded, arch: str = "sm_120a"):
    return critical_path(decoded, arch)["cycles"]


def sass_analysis(sass_text: str, cubin: bytes, kernel: Optional[str] = None, arch: str = "sm_120a"):
    """Per-instruction rows for SASS editing and find_hazards' hazards: (rows, hazards).

    Each row has idx, disasm, op, stall, control, pipe, safe_stall, safe_stall_basis, and
    safe_stall_source where a kbox July table set the stall. A fleet arch without kbox tables
    (sm_90a) gets empty table columns (``no-tables``, ``catalog_pipe`` from its own
    pipes.json) and no hazards: no other arch's numbers stand in."""
    if arch in _analyze.FLEET_ARCHES and arch not in _analyze.KNOWN_ARCHES:
        decoded = decode_kernel(sass_text, cubin, kernel)
        rows = [{"idx": d["idx"], "disasm": d["disasm"], "op": d["op"], "stall": d["stall"],
                 "control": d["control"], "pipe": None,
                 "catalog_pipe": _analyze.catalog_pipe(_analyze.strip_pred(d["disasm"]), arch),
                 "safe_stall": None, "safe_stall_basis": "no-tables",
                 "operand_dependent": None, "cross_arch": None, "hazard": False}
                for d in decoded]
        return rows, []
    _analyze._require_known_arch(arch)
    with _analyze._row_memo():
        return _sass_analysis(sass_text, cubin, kernel, arch)


def _sass_analysis(sass_text: str, cubin: bytes, kernel: Optional[str], arch: str):
    decoded = decode_kernel(sass_text, cubin, kernel)
    # rows are looked up without their guard predicate: ``@P0 LDG`` is an LDG
    q = [_analyze.strip_pred(d["disasm"]) for d in decoded]
    rows = [{"idx": d["idx"], "disasm": d["disasm"], "op": d["op"], "stall": d["stall"],
             "control": d["control"],
             "pipe": _analyze.pipe_class_of(qi, arch), "safe_stall": _analyze.safe_stall(qi, arch),
             "safe_stall_basis": _analyze.safe_stall_basis(qi, arch),
             "operand_dependent": _analyze.operand_dependent_note(qi, arch),
             "cross_arch": _analyze.cross_arch_note(qi, arch)}
            for d, qi in zip(decoded, q)]
    for r, qi in zip(rows, q):
        src = _analyze.safe_stall_source(qi, arch)
        if src in ("tables", "law+tables"):
            r["safe_stall_source"] = src
        if r["safe_stall_basis"] == "fixed-over-15":  # a warp MMA: its row-half latencies
            r["mma_result_cycles"] = _analyze.describe(qi, arch)["mma_result_cycles"]
    hazards = _analyze.find_hazards(decoded, arch)
    hz_by_producer = {h["producer"] for h in hazards}
    for r in rows:
        r["hazard"] = r["idx"] in hz_by_producer
    return rows, hazards


from kerneltools.sassedit import analyze as _analyze  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
