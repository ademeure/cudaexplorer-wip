"""Guarded widening for an unpredicated run of plain, consecutive LDG.E words.

The Rust planner checks distinct destinations, a common descriptor and address,
and exact byte coverage. One warp vote routes even a single misaligned lane to
the scalar path. Both paths write exactly the same register map before they join.
"""
from __future__ import annotations

import re

from kerneltools.sassedit import attrs, cubin, optimizer, regbudget, reschedule as rs

_LOAD = re.compile(r"LDG\.E R(\d+), desc\[UR(\d+)\]\[R(\d+)\.64((?:\+-?|-)0x[0-9a-fA-F]+)?\]")
_SCALAR = frozenset("FFMA FADD FMUL FMNMX IADD3 IMAD LEA SHF MOV LOP3 IABS PRMT SEL".split())


def scalar(text):
    if m := _LOAD.fullmatch(text):
        d, desc, addr, offset = m.groups()
        return int(d), int(desc), int(addr), int((offset or "0").lstrip("+"), 0)
    return None


def _address(desc, addr, offset):
    disp = f"+{offset:#x}" if offset else ""
    return f"desc[UR{desc}][R{addr}.64{disp}]"


def _uses(rows, end, exit_row, mapping):
    """Prove every use is an explicit scalar until a full overwrite or EXIT."""
    live = {k: v for k, v in mapping.items() if k != v}
    changes = {}
    for i in range(end, exit_row):
        if not live:
            break
        text = rows[i][1]
        writes, reads = rs.pair_defs_reads(text)
        # The ordering graph deliberately counts both halves of every
        # IMAD.WIDE source. Only the addend is a pair in this form.
        wide = re.fullmatch(r"IMAD\.WIDE(?:\.U32)? R\d+, R(\d+), 0x[0-9a-f]+, R(\d+)", text)
        if wide and not live.keys() & {int(wide[1]), int(wide[2]), int(wide[2])+1}:
            reads = set()
        # A scalar overwrite of a name now holding a different live
        # component must follow its own mapping through later uses.
        renamed_dest = None
        if writes.intersection(live.values()):
            if len(writes) != 1 or rs.root_of(text) not in _SCALAR or not rs._dest_block(text, writes):
                return None
            reg = next(iter(writes))
            if reg not in live:
                return None
            renamed_dest = live[reg]
        if reads.intersection(live) or renamed_dest is not None:
            # A multiword store or an implicit source would change the
            # register grouping. Leave that candidate to scalar loads.
            if not (rs.root_of(text) in _SCALAR or re.fullmatch(r"STG\.E \S+, R\d+", text)):
                return None
            # The text must name each moved register as a scalar of its own: a
            # pair names only its low half, so a moved high half would be lost.
            op, head, tail = rs._split_dest(text)
            named = {int(r) for r in rs._REG.findall(tail)}
            widths = {r: rs._source_width(op, head, tail, r) for r in named}
            if not named >= reads & live.keys() or any(
                    w != 1 and live.keys() & set(range(r, r + max(w, 2))) for r, w in widths.items()):
                return None
            new = rs._rename_text(text, live, renamed_dest)
            defs = {renamed_dest} if renamed_dest is not None else writes
            if rs.pair_defs_reads(new) != (defs, {live.get(r, r) for r in reads}):
                return None
            changes[i] = new
        if renamed_dest is None and writes.intersection(live):
            block = rs._dest_block(text, writes)
            if block is None:
                return None
            for reg in writes:
                live.pop(reg, None)
    return changes


def _plan(rows, start, count, exit_row, pred, free, arch, *, reuse_destinations=False):
    loads = [scalar(t) for _, t, _ in rows[start:start+count]]
    ordered = sorted(loads, key=lambda x: x[3])
    dest, desc, addr, offset = ordered[0]
    regs = [x[0] for x in ordered]
    # The first form uses the original, naturally ordered block. Otherwise
    # allocate one aligned block and use it on BOTH sides of the diamond.
    width = 8 if count >= 8 and arch == "sm_120a" and offset % 32 == 0 else 4
    mask = 4*width - 1
    address_regs = {addr, addr+1}
    if (dest % width or regs != list(range(dest, dest+count)) or offset & mask
            or address_regs.intersection(regs)):
        # Reuse scalar destinations only in the full-overwrite case.
        # No part of that block is scratch until the guard has executed.
        available = set(free)
        if reuse_destinations and not offset & mask:
            available.update(regs)
            available.difference_update((addr, addr+1))
        dest = next((r for r in sorted(available) if r % width == 0 and
                     all(r+j in available for j in range(count))), None)
        if dest is None:
            return None
    remap = {r: dest+j for j, r in enumerate(regs)}
    end = start + count
    changes = _uses(rows, end, exit_row, remap)
    if changes is None:
        return None
    # Test the low bits as soon as the address is ready. Do not issue the
    # branch until the original load site. No memory instruction is speculated.
    early = start
    while early > 0:
        t = rows[early-1][1]
        if rs.root_of(t) not in _SCALAR | {"LDC", "LDCU", "UMOV", "NOP"} or addr in rs.pair_defs_reads(t)[0]:
            break
        early -= 1
    if offset & mask:
        # A fresh vector destination doubles as scratch before either load.
        check = [f"LOP3.LUT R{dest}, R{addr}, {mask:#x}, RZ, 0xc0, !PT",
                 f"ISETP.NE.AND P{pred}, PT, R{dest}, {(-offset) & mask:#x}, PT"]
    else:
        check = [f"LOP3.LUT P{pred}, RZ, R{addr}, {mask:#x}, RZ, 0xc0, !PT"]
    check.append(f"VOTE.ANY P{pred}, P{pred}")
    fast = []
    j = 0
    while j < count:
        if width == 8 and j+8 <= count:
            # sm_120a prints the high quartet before the low quartet.
            op = f"LDG.E.ENL2.256 R{dest+j+4}, R{dest+j}"
            words = 8
        else:
            op = f"LDG.E.128 R{dest+j}"
            words = 4
        fast.append(op + ", " + _address(desc, addr, offset+4*j))
        j += words
    cold = [f"LDG.E R{remap[d]}, " + _address(desc, addr, off) for d, _, _, off in loads]
    return early, check, fast, cold, changes, remap


def _invariant(rows, start, count, back, fast):
    """The header kills all remapped values. The low address bits must survive each trip."""
    loads = [scalar(t) for _, t, _ in rows[start:start+count]]
    addr = loads[0][2]
    if {addr, addr+1} & {dest for dest, *_ in loads}:
        return False  # the next trip takes its address from a word this group loads
    stride = 32 if ".256 " in fast[0] else 16
    for _, t, _ in rows[start:back]:
        if addr in rs.pair_defs_reads(t)[0]:
            step = re.fullmatch(rf"IADD\.64 R{addr}, R{addr}, (-?0x[0-9a-f]+)", t)
            if not step or int(step[1], 0) % stride:
                return False
    return start + count <= back


def _apply(data, kernel, rows, arch, mode, start, exit_row, pred, plan, back):
    early, check, fast, cold, changes, remap = plan
    end = start + len(cold)
    declared = rs.declared_regcount(data, kernel)
    need = max(declared, regbudget.need_for(max(remap.values())))
    if need > declared:
        data = rs.set_regcount_bytes(data, need, kernel)
    # Keep one map for the edit, branch targets and readback. A loop enters
    # at the old header (now a NOP), skipping the invariant test and vote.
    order = list(range(len(rows)))
    expected = [changes.get(i, t) for i, (_, t, _) in enumerate(rows)]

    def splice(i, j, texts):
        order[i:j] = [None] * len(texts)
        expected[i:j] = texts

    splice(exit_row+1, exit_row+1, [*cold, "BRA 0x0"])
    delta = 1 + len(fast) + (exit_row - end + 1)
    branch = f"@P{pred} BRA {delta*16:#x}"
    splice(start, end, [branch, *fast])
    if back is not None:
        order.insert(start, start)
        expected.insert(start, "NOP")
    splice(early, early, check)
    dispatch = start + len(check) + int(back is not None)
    fallback = order.index(exit_row) + 1

    def transform(words, origins, marks):
        out = []
        with cubin.deferred_verify():
            for q, (i, t) in enumerate(zip(order, expected)):
                if i is not None and i != start and i not in changes:
                    out.append((words[i], origins[i], marks[i]))
                    continue
                mark = attrs._attrs_with_sched_pending("" if i is None else marks[i])
                if q == dispatch:
                    mark = attrs._attrs_with_branch_anchor_rel(mark, delta, attrs._row_text_sha8(cold[0]))
                elif q == fallback + len(cold):
                    mark = attrs._attrs_with_branch_target(mark, end*16)
                word = int.from_bytes(cubin.assemble(t, arch, oracle_verify=True), "little")
                out.append((word, "new" if i is None else origins[i], mark))
        return out, order

    result, order = optimizer.resize_program(data, kernel, mode, rows, transform)
    after = optimizer._decode(result, kernel)
    # The scheduler may pad the predicate-to-VOTE dependency. Check every
    # resolved PC independently of the displacement used for the edit.
    pads = len(after) - len(expected)
    if pads < 0 or rs.declared_regcount(result, kernel) != need:
        raise ValueError("Widening changed the row count or register allocation unexpectedly.")
    vote = early + len(check) - 1
    splice(vote, vote, ["NOP"] * pads)
    fallback += pads
    expected[dispatch+pads] = f"@P{pred} BRA {16*fallback:#x}"
    expected[fallback+len(cold)] = f"BRA {16*order.index(end):#x}"
    if back is not None:
        i = order.index(back)
        expected[i] = expected[i].rsplit(" ", 1)[0] + f" {16*order.index(start):#x}"
    tail = fallback + len(cold) + 1
    if tail < len(expected) and expected[tail].startswith("BRA "):
        expected[tail] = f"BRA {16*tail:#x}"
    for i, (_, t, _) in enumerate(after):
        want = expected[i]
        if t.replace(".reuse", "") != want.replace(".reuse", ""):
            raise ValueError(f"Readback differs at row {i}, expected {want}, got {t}.")
    proof = optimizer._verify(after, arch, mode)
    info = dict(first=start, check=early, scalar_loads=len(cold), vector_loads=len(fast),
                widths=[256 if ".256 " in op else 128 for op in fast], fallback=fallback,
                renamed=sum(a != b for a, b in remap.items()), regcount=need, loop=back is not None)
    return result, after, order, info, proof


def widen(data, kernel, rows, arch, mode, free, pinned, *, rename=True):
    # No unknown entry, live predicate mask, indirect transfer, outstanding
    # counted wait or warp role can depend on the original instruction count.
    texts = [t for _, t, _ in rows]
    if arch not in {"sm_100a", "sm_103a", "sm_120a"} or texts.count("EXIT") != 1:
        raise ValueError("Guarded loads need a supported single-exit kernel.")
    end = texts.index("EXIT")
    allowed = rs._PLAIN_ROOTS - {"P2R", "R2P", "SHFL"}
    first, header, back = 0, None, None
    for i, t in enumerate(texts[:end]):
        if re.fullmatch(r"@!?P[0-6] EXIT", t):
            first = i+1  # perform even the vote after the last bounds check
        elif back is None and (m := re.fullmatch(r"BRA\.U !?UP[0-6], (0x[0-9a-f]+)", t)):
            target = int(m[1], 0)
            if target % 16 or target >= 16*i:
                raise ValueError("The uniform branch must return to a load group.")
            header, back = target // 16, i
        elif rs.root_of(t) not in allowed or rs._CLOCK_READ.search(t) or ".256" in rs.opcode_of(t):
            raise ValueError(f"Cannot prove the register footprint and control flow at row {i}.")
    if any(t != "NOP" and not (j == end+1 and t == f"BRA {16*j:#x}")
           for j, t in enumerate(texts[end+1:], end+1)):
        raise ValueError("Guarded loads require an unused tail after EXIT.")
    used = set(re.findall(r"\bP([0-6])\b", " ".join(texts)))
    pred = next((p for p in range(7) if str(p) not in used), None)
    if pred is None:
        raise ValueError("No free predicate for the alignment check.")
    # Only a group beginning at the loop header can share a vote.
    stop = end if header is None else min(back, header + 16)
    loads = [scalar(t) if i >= first and i not in pinned else None for i, t in enumerate(texts[:stop])]
    if header is None:
        groups = optimizer._native({"loads": loads})
    else:
        groups = [(header, n) for i, n in optimizer._native({"loads": loads[header:]}) if i == 0]
    for start, count in groups:
        for compact in ([True, False] if rename and free else [rename]):
            plan = _plan(rows, start, count, end, pred, free, arch, reuse_destinations=compact)
            if plan and (back is None or _invariant(rows, start, count, back, plan[2])):
                return _apply(data, kernel, rows, arch, mode, start, end, pred, plan, back)
    if back is not None:
        raise ValueError("No loop-header load group has a proven invariant alignment and register map.")
    if groups:
        raise ValueError("No aligned register group or complete scalar use map fits this load sequence.")
    raise ValueError("No four or eight consecutive plain LDG.E words share an address.")
