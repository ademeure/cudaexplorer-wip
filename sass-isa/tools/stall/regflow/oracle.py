#!/usr/bin/env python3
"""regflow.oracle: the nvdisasm `-plr` liveness parser and SASS recovery.

`nvdisasm -c -plr -lrm narrow` prints each instruction (after a `/*hhhh*/`
offset) beside its liveness columns, so one call per cubin gives the
superset gate both. Branch-target labels (`` `(.L_x_N) ``) resolve back to
hex so regflow's CFG sees the pool path's edges. The banner names the column
groups; a class with no live register is omitted.

Each column char is one of ':', 'v', 'x', '^' (packed = regIdx*4 + mark):
live before the instruction for ':' 'v' 'x', after it for ':' 'x' '^'.
"""

import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from regflow import regflow_native  # noqa: E402

# The Rust parsers (regflow_native) hold these marks, prefixes and patterns as
# literals (regflow_native.BAKED): port a change to the Rust and to BAKED.
# mark -> packed low bits
_LIVE_MARK = {":": 0, "v": 1, "x": 2, "^": 3}
_MARK_CHAR = {0: ":", 1: "v", 2: "x", 3: "^"}
# indexed by mark: live before / after the instruction
BEFORE = (1, 1, 1, 0)
AFTER = (1, 0, 1, 1)

NAME2PFX = {"GPR": "R", "PRED": "P", "UGPR": "UR", "UPRED": "UP"}

# a `-c` branch-target label reference, resolved to its definition's address
_LABEL_REF_RE = re.compile(r"`\((\.L[A-Za-z0-9_$.]+)\)")
_LABEL_DEF_RE = re.compile(r"^(\.L[A-Za-z0-9_$.]+):")
_INSN_ADDR_RE = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/")
_TEXT_MARKER_RE = re.compile(r"\.text\.(\S+?)\s")


def parse_plr(text):
    """Parse `nvdisasm -c -plr -lrm narrow` output -> {func_name: {"regs":
    [reg_name], "rows": {addr: [packed]}, "insts": [(addr, text)]}}. Never
    raises; a malformed section yields fewer rows. libregflow answers it
    (regflow_native); _parse_plr_py is the Python body it follows."""
    return regflow_native.run("parse_plr", _parse_plr_py, text)


def _parse_plr_py(text):
    """LEGACY: parse_plr's Python body, the reference the Rust follows."""
    funcs = {}
    cur = None
    group_names = None
    cols = None  # [(char_offset, reg_name)]
    reg_index = {}
    # labels resolve after the full pass, so forward references work
    label_defs = {}  # func -> {label: addr_int}
    pend_label = None  # label awaiting the next instruction

    for line in text.splitlines():
        if line.startswith("//---") and ".text." in line:
            m = _TEXT_MARKER_RE.search(line + " ")
            cur = (m.group(1).rstrip("-").strip() if m else None)
            group_names = None
            cols = None
            reg_index = {}
            pend_label = None
            if cur is not None:
                funcs.setdefault(cur, {"regs": [], "rows": {}, "insts": []})
                label_defs.setdefault(cur, {})
            continue
        if cur is None:
            continue

        # a label definition binds to the next instruction
        mlab = _LABEL_DEF_RE.match(line)
        if mlab is not None:
            pend_label = mlab.group(1)
            # its `// |` display has no address to compare
            continue

        # instruction line: addr and text up to the `;`
        maddr = _INSN_ADDR_RE.match(line)
        if maddr is not None:
            addr = int(maddr.group(1), 16)
            rest = line[maddr.end():]
            si = rest.find(";")
            insn = rest[:si].strip() if si >= 0 else rest.strip()
            funcs[cur]["insts"].append((addr, insn))
            if pend_label is not None:
                label_defs[cur][pend_label] = addr
                pend_label = None

        bar = line.find("// |")
        if bar < 0:
            continue
        if "/*" not in line:
            if re.search(r"\b(GPR|PRED|UGPR|UPRED)\b", line):
                group_names = [NAME2PFX[g] for g in
                               re.findall(r"\b(GPR|PRED|UGPR|UPRED)\b", line)]
                continue
            if "#" in line[bar:] and re.search(r"# 0", line):
                cols = []
                g = -1
                idx = 0
                for i in range(bar + 3, len(line)):
                    ch = line[i]
                    if ch == "#":
                        g += 1
                        idx = 0
                        continue
                    if g >= 0 and ch.isdigit():
                        pfx = (group_names[g] if group_names and
                               g < len(group_names)
                               else ["R", "P", "UR", "UP"][g])
                        cols.append((i, "%s%d" % (pfx, idx)))
                        idx += 1
                fn = funcs[cur]
                for _off, name in cols:
                    if name not in reg_index:
                        reg_index[name] = len(fn["regs"])
                        fn["regs"].append(name)
            continue
        m = re.match(r"\s*/\*([0-9a-f]+)\*/", line)
        if not (m and cols):
            continue
        addr = int(m.group(1), 16)
        packed = []
        for off, name in cols:
            ch = line[off] if off < len(line) else " "
            code = _LIVE_MARK.get(ch)
            if code is not None:
                packed.append(reg_index[name] * 4 + code)
        funcs[cur]["rows"][addr] = packed

    for name, fn in funcs.items():
        labels = label_defs.get(name, {})
        if not labels:
            continue
        resolved = []
        for addr, insn in fn["insts"]:
            if "`(" in insn:
                insn = _LABEL_REF_RE.sub(
                    lambda mm: ("0x%x" % labels[mm.group(1)]
                                if mm.group(1) in labels else mm.group(0)),
                    insn)
            resolved.append((addr, insn))
        fn["insts"] = resolved
    return funcs


_HEX_PAIR_RE = re.compile(r"/\* (0x[0-9a-f]{16}) \*/")


def parse_hex(text):
    """Parse `nvdisasm -c -hex` output -> {func_key: {addr: (lo, hi)}}, keyed
    like parse_plr. A duplicated section suffix is dropped rather than
    merged: the missing encodings then surface as loud oracle-gate unders
    instead of wrong descriptor reads. libregflow answers it
    (regflow_native); _parse_hex_py is the Python body it follows."""
    return regflow_native.run("parse_hex", _parse_hex_py, text)


def _parse_hex_py(text):
    """LEGACY: parse_hex's Python body, the reference the Rust follows."""
    funcs = {}
    dropped = set()
    cur = None
    pend = None  # (addr, lo) awaiting the hi line
    for line in text.splitlines():
        if line.startswith("//---") and ".text." in line:
            m = _TEXT_MARKER_RE.search(line + " ")
            cur = (m.group(1).rstrip("-").strip() if m else None)
            pend = None
            if cur is not None:
                if cur in funcs or cur in dropped:
                    dropped.add(cur)
                    funcs.pop(cur, None)
                    cur = None
                    continue
                funcs[cur] = {}
            continue
        if cur is None:
            continue
        maddr = _INSN_ADDR_RE.match(line)
        hexes = _HEX_PAIR_RE.findall(line)
        if maddr is not None and hexes:
            pend = (int(maddr.group(1), 16), int(hexes[0], 16))
        elif pend is not None and hexes:
            addr, lo = pend
            funcs[cur][addr] = (lo, int(hexes[0], 16))
            pend = None
    return funcs


def _disasm(path, flags, timeout):
    """One nvdisasm pass through rsi_core.nvdisasm (cached) -> (text, error),
    error one of "timeout", "spawn:<msg>", "exit:<rc>", "admission-timeout" or
    "error-lines" (an error printed with exit 0, which would make a partial
    -plr page a false answer). The door also caps address space: a runaway
    nvdisasm once reached 69 GB.
    """
    tools = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from rsi_core import nvdisasm as nvd
    try:
        res = nvd.disasm(path, *flags, timeout=timeout, soft=True)
    except nvd.Unavailable as e:
        return None, f"spawn:{e}"
    return res.text, res.error


def encodings_cubin(path, timeout=60):
    """``nvdisasm -c -hex`` once -> ({func_key: {addr: (lo, hi)}}, error)."""
    out, err = _disasm(path, ("-c", "-hex"), timeout)
    if err:
        return {}, err
    try:
        return parse_hex(out or ""), None
    except (regflow_native.Unusable, AssertionError):
        raise    # a missing or stale library and a shadow-strict mismatch are loud, never a skipped cubin
    except Exception as e:  # pragma: no cover - defensive
        return {}, "parse:%s" % (e,)


def disasm_cubin(path, timeout=60):
    """``nvdisasm -c -plr -lrm narrow`` once -> (funcs, error); funcs is {}
    on any failure, so a sweep skips and counts.
    """
    out, err = _disasm(path, ("-c", "-plr", "-lrm", "narrow"), timeout)
    if err:
        return {}, err
    try:
        return parse_plr(out or ""), None
    except (regflow_native.Unusable, AssertionError):
        raise    # a missing or stale library and a shadow-strict mismatch are loud, never a skipped cubin
    except Exception as e:  # pragma: no cover - defensive
        return {}, "parse:%s" % (e,)


def decode_row(regs, packed):
    """A parsed row -> (before, after) lists of (name, mark_char); mapping to
    units is the caller's job (unit_of)."""
    before, after = [], []
    for p in packed:
        ridx, mk = p >> 2, p & 3
        name = regs[ridx]
        if BEFORE[mk]:
            before.append((name, _MARK_CHAR[mk]))
        if AFTER[mk]:
            after.append((name, _MARK_CHAR[mk]))
    return before, after
