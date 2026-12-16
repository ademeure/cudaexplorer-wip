"""Bounded, independently selectable edits to the compiler's schedule."""
from __future__ import annotations

import re

from rsi_core import ctrl
from kerneltools.sassedit import cubin, optimizer, regbudget, reschedule as rs, sched, wide_load

_FLOAT = {"FADD", "FMUL", "FFMA"}
_LOAD = re.compile(r"(?:LDG\.E|LDS) R\d+, \S+")
_MATH = _FLOAT | {"IMAD", "IADD3", "LOP3", "LEA", "SHF", "MOV"}


def _ports(search, word, reads):
    ports = [-1]*4
    for p in search.ports.ports(word).reads:
        if p.kind == "R" and p.reg < 255:
            ports[p.port] = p.reg
    if {r for r in ports if r >= 0} == reads:
        return ports
    return None


def _plans(rows, search, pinned, region, categories):
    lo, hi = region
    leaders = rs._kernel_leaders(rows)
    need_runs = "latency" in categories or "scoreboards" in categories
    runs = rs._schedulable_runs(rows, search.arch, 2, leaders, pinned) if need_runs else ()
    owners = {p: (a, b) for a, b in runs for p in range(a, b+1)}
    live = rs._reuse_entries((int.from_bytes(e[8:], "little") for _, _, e in rows),
                             (t for _, t, _ in rows)) if runs else ()
    facts = [{} for _ in rows]
    for i in range(lo, hi+1):
        _, t, e = rows[i]
        root = rs.root_of(t)
        w = int.from_bytes(e, "little")
        writes, reads = rs.pair_defs_reads(t)
        if ("banks" in categories and root in _MATH and not rs._PRED_OPERAND.search(t)
                and "[" not in t and i not in leaders and i not in pinned):
            facts[i].update(ports=_ports(search, w, reads), writes=sorted(writes))
        if i not in owners or live[i]:
            continue
        c = ctrl.unpack(w)
        if c["reuse"]:
            continue
        sets = sum(1 << b for b in {c["wbar"], c["rbar"]} if b < 6)
        scalar = len(writes) == 1 and rs._dest_block(t, writes) is not None
        alu = (scalar and root in _MATH and not sets and "[" not in t
               and all(r < 255 for r in reads) and ".WIDE" not in t and ".64" not in t)
        load = bool(scalar and _LOAD.fullmatch(t) and c["wbar"] < 6)
        # A fixed row can certify an earlier drain. Include read barriers in the veto.
        f = facts[i]
        f.update(run=owners[i][0]+1, wait=c["wait"], sets=sets)
        producer = load or (root in {"MUFU", "SHFL"} and len(writes) == 1 and not rs._PRED_OPERAND.search(t))
        if producer and c["wbar"] < 6 and c["wbar"] != c["rbar"]:
            f["result_bit"] = 1 << c["wbar"]
        if alu or load or "result_bit" in f:
            f.update(reads=sorted(reads), writes=sorted(writes), alu=alu, load=load, stall=c["stall"],
                     chain=alu and root in _FLOAT and c["stall"] == 4 and not c["wait"])
    return optimizer._native({"local": facts}), owners


def _holes(rows, declared):
    """Leave ABI registers alone and require a known footprint for every instruction."""
    free = set(range(4, regbudget.usable_top(declared)+1))
    for _, text, _ in rows:
        t = rs._analyze.strip_pred(text)
        if rs.root_of(t) not in rs._PLAIN_ROOTS | {"EXIT", "BRA"} or ".256" in rs.opcode_of(t):
            return set()
        free.difference_update(*rs.pair_defs_reads(t))
        free.difference_update(map(int, rs._REG.findall(t)))
    return free


def _substitute(rows, rename, free, arch):
    """One scalar definition, all its consumers, then an unconditional kill."""
    d, kill, old = rename
    new = next((r for r in sorted(free) if r % 2 == old % 2), None)
    if new is None:
        raise ValueError("No free register of the same bank fits the budget.")
    with cubin.deferred_verify():
        for i in range(d, kill):
            slot, text, enc = rows[i]
            defs, reads = rs.pair_defs_reads(text)
            if i != d and old not in reads:
                continue
            if i == d:
                t = rs._rename_text(text, {}, new)
                defs = {new}
            else:
                t = rs._rename_text(text, {old: new})
                reads = (reads - {old}) | {new}
            if rs.pair_defs_reads(t) != (defs, reads):
                raise ValueError("A register operand is implicit.")
            rows[i] = slot, t, cubin.assemble(t, arch, oracle_verify=True, **rs._kept_control(enc))
    return new


def _patch(data, kernel, rows, final, search, mode, base, moves=None):
    after = optimizer._price(final, search.arch)
    if base[0]-after[0] < 8 or base[1]-after[1] < 8 or after[2] > base[2]:
        raise ValueError("No eight-cycle gain in both the hit and miss models.")
    proof = optimizer._verify(final, search.arch, mode)
    patches = {i: e for (i, _, e), old in zip(final, rows) if e != old[2]}
    result = cubin.patch_words(data, kernel, patches, rows=moves)
    if optimizer._decode(result, kernel) != final:
        raise ValueError("The local edit differs on readback.")
    gain = dict(cycles_saved=base[0]-after[0], miss_cycles_saved=base[1]-after[1])
    return result, proof, gain


def _delay(rows, i, j, bit):
    """Move one wait bit, keeping the consumer's other waits."""
    final = list(rows)
    for q in (i, j):
        index, text, enc = rows[q]
        word = int.from_bytes(enc, "little")
        mask = ctrl.get(word, "wait")
        changed = ctrl.put(word, "wait", mask & ~bit if q == i else mask | bit)
        final[q] = index, text, changed.to_bytes(16, "little")
    return final


def _motion(rows, arch, mode, proposal, free, owner):
    """Keep every original token. Ask the scheduler for spacing only inside the edit."""
    ids = proposal["order"]
    lo, hi = min(ids), max(ids)
    seq = list(rows)
    new = _substitute(seq, proposal["rename"], free, arch) if proposal["rename"] else None
    order = list(range(len(seq)))
    order[lo:hi+1] = ids
    texts = [r[1] for r in seq]
    his = [int.from_bytes(r[2][8:], "little") for r in seq]
    addrs = [16*r[0] for r in seq]
    ref = (texts, his, addrs) if new is None else None
    plan = sched.plan_kernel_schedule(texts, his, addrs, order, (lo, hi), arch, mode=mode, reference=ref,
                                      rungs="fill" if proposal["weave"] else "preserve")
    if plan["status"] != "ok":
        raise ValueError("The scheduler could not preserve this local order.")
    final = list(rows)
    moves = {}
    for q in range(lo, hi+1):
        j = order[q]
        # For overlap, keep the entire original word with its instruction.
        # Even preserve_reschedule can tighten a stall. Both checks below
        # inspect these exact words, including all original wait masks.
        word = plan["his"][q] if proposal["weave"] else his[j]
        timing = ctrl.field_mask("stall", hi=True) | ctrl.field_mask("yield", hi=True)
        if (word ^ his[j]) & ~timing:
            raise ValueError("The edit would change a scoreboard or a reuse hint.")
        enc = seq[j][2][:8] + word.to_bytes(8, "little")
        final[q] = rows[q][0], texts[j], enc
        if j != q:
            moves[rows[q][0]] = rows[j][0]
    # Apply the editor's exit checks to the containing run. Every instruction
    # outside the much smaller patch keeps its original bytes, including stalls.
    a, b = owner
    segment = rs._Region(a, b, seq[a:b+1], [], [], int(new is not None), None, 0)
    words = [int.from_bytes(row[2][8:], "little") for row in final]
    reason = rs._run_changes_outside(segment, order, words, his, texts, rs._epi_reads_for(rows, a, b),
                                     rs._counted_scoreboards(texts))
    if reason:
        raise ValueError(reason)
    info = dict(first=lo, last=hi, renamed=new, interleaved=proposal["weave"])
    return final, order, moves, info


def optimize(data, original, kernel, search, mode, region, rename, budget, pinned, categories):
    arch = search.arch
    declared, ceiling = budget["declared"], budget["regcount"]
    span = region or (0, len(original)-1)
    rows, result = original, data
    order = list(range(len(rows)))
    facts = dict(effort="obvious", categories=categories, budget=budget)
    free = set()
    selected = set(categories)
    if rename and selected & {"latency", "coalesce"}:
        free = _holes(rows, declared)
        free.update(r+k for r in rs.open_pool(rows, ceiling, floor=declared) for k in (0, 1))

    # Wait edits leave the operand ports alone. Only motion invalidates
    # the other categories' proposals, so usually one scan is enough.
    if selected - {"coalesce"}:
        plans, owners = _plans(rows, search, pinned, span, categories)
    if "latency" in categories:
        last = "No independent work fits a local wait or recurrence."
        base = optimizer._price(rows, arch) if plans["motions"] else None
        for p in plans["motions"]:
            pool = free
            if p["rename"] and rename:
                a, b = min(p["order"]), max(p["order"])
                local = optimizer.local_free(rows, [(a, b)], ceiling)[a]
                pool = free | {r for r in local if r >= 4}
            try:
                final, perm, moves, info = _motion(rows, arch, mode, p, pool, owners[p["order"][0]])
                source = data
                if info["renamed"] is not None and (need := regbudget.need_for(info["renamed"])) > declared:
                    source = rs.set_regcount_bytes(data, need, kernel)
                result, proof, gain = _patch(source, kernel, rows, final, search, mode, base, moves)
            except ValueError as exc:
                last = str(exc)
                continue
            rows, order = final, perm
            facts["latency"] = dict(info, **gain)
            free.discard(info["renamed"])
            if selected & {"scoreboards", "banks"}:
                plans, _ = _plans(rows, search, pinned, span, categories)
            break
        else:
            search.notes.append("Latency unchanged. " + last[:240])
    if "scoreboards" in categories:
        last = "No premature wait on a known group of results."
        if plans["waits"]:
            counted = rs._counted_scoreboards([t for _, t, _ in rows])
            base = optimizer._price(rows, arch)
        for i, j, bit in plans["waits"]:
            bar = bit.bit_length()-1
            if bar in counted:
                continue
            try:
                final = _delay(rows, i, j, bit)
                result, proof, gain = _patch(result, kernel, rows, final, search, mode, base)
            except ValueError as exc:
                last = str(exc)
                continue
            rows = final
            facts["scoreboards"] = dict(first=i, last=j, scoreboard=bar, **gain)
            break
        else:
            search.notes.append("Scoreboards unchanged. " + last[:240])
    if "banks" in categories:
        reused = search.reuse(result, kernel, rows, mode, region, banks=dict(plans["banks"]))
        if reused:
            result, rows, proof, facts["reuse_added"] = reused
    if "coalesce" in categories:
        try:
            result, rows, sources, info, proof = wide_load.widen(
                result, kernel, rows, arch, mode, free, pinned, rename=rename)
            order = [None if i is None else order[i] for i in sources]
            facts["coalesced"] = info
        except (ValueError, RuntimeError) as exc:
            search.notes.append("Loads unchanged. " + re.sub(r"/[^ ]+\.jsonl:", "listing:", str(exc))[:300])
    if result == data:
        report = rs._unchanged(*span, "No local improvement passed the selected checks.", plan=facts)
    else:
        actual = rs.declared_regcount(result, kernel)
        if actual > ceiling:
            raise ValueError("Local optimization exceeded its register budget.")
        renamed = int(facts.get("latency", {}).get("renamed") is not None) + facts.get("coalesced", {}).get("renamed", 0)
        report = optimizer._report(original, rows, order, arch, proof, facts, region, renamed=renamed,
                                   regcount=actual if actual != declared else None)
    optimizer._record_edits(report, original, rows, search.notes)
    return result, report
