#!/usr/bin/env python3
"""Parse `nvdisasm --print-life-ranges` output into per-instruction R/W sets.

The life-range trailer annotates each instruction line with one column per
live register, grouped into classes (GPR -> R, PRED -> P, UGPR -> UR,
UPRED -> UP). Markers: '^' assigned (write), 'v' used (read), 'x' both,
':' live-through, ' ' dead.

parse_cubin(path) -> {kernel_name: {addr: (reads, writes)}}
"""

import bisect
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsi_core import nvdisasm as nvd  # noqa: E402

CLASS_PREFIX = {"GPR": "R", "PRED": "P", "UGPR": "UR", "UPRED": "UP"}
ADDR_RE = re.compile(r"/\*([0-9a-f]+)\*/")
SECTION_RE = re.compile(r"^\.text\.(\S+):")
SECTION_DECL_RE = re.compile(r"^\s*\.section\s+([^,\s]+)")
HEADER1_RE = re.compile(r"//\s*\|.*\bGPR\b")
HEADER2_RE = re.compile(r"//\s*\|\s*#")
MARKER_RE = re.compile(r"[\^vx]")


def _parse_headers(line1, line2):
    """Build [(regname, span_start, span_end)] from the two header lines."""
    # class segments between the '|' delimiters
    bars = [i for i, ch in enumerate(line1) if ch == "|"]
    segs = []  # (start, end, classname)
    for a, b in zip(bars, bars[1:]):
        name = line1[a + 1 : b].strip()
        if name in CLASS_PREFIX:
            segs.append((a, b, CLASS_PREFIX[name]))
    cols = []
    for m in re.finditer(r"\d+", line2):
        s, e = m.span()
        for a, b, prefix in segs:
            if a <= s < b:
                cols.append((f"{prefix}{m.group(0)}", s, e))
                break
    return cols


def parse_lines(lines, with_text=False):
    """Parse nvdisasm --print-life-ranges output -> {kernel: {"insts": {addr:
    (reads, writes[, text])}, "cols": registers with a column}}. A register
    without a column is dead everywhere, so comparisons on it are
    inconclusive. Markers are sparse, so they map to columns by bisect.
    """
    kernels = {}
    cur_kernel = None
    cols = None
    col_starts = None
    col_names = None
    pending_h1 = None
    for line in lines:
        section = SECTION_DECL_RE.match(line)
        if section:
            # the section comes before its column headers
            name = section.group(1)
            cur_kernel = name[6:] if name.startswith(".text.") else None
            cols = pending_h1 = None
            if cur_kernel is not None:
                kernels.setdefault(cur_kernel, {"insts": {}, "cols": set()})
            continue
        m = SECTION_RE.match(line)
        if m:
            cur_kernel = m.group(1)
            kernels.setdefault(cur_kernel, {"insts": {}, "cols": set()})
            continue
        if HEADER1_RE.search(line) and "#" not in line:
            pending_h1 = line
            continue
        if pending_h1 and HEADER2_RE.search(line):
            cols = _parse_headers(pending_h1, line)
            col_starts = [c[1] for c in cols]
            col_names = {c[0] for c in cols}
            pending_h1 = None
            # columns attach on the first instruction: kernel N+1's header precedes its label
            continue
        am = ADDR_RE.search(line)
        if am and cols and cur_kernel is not None and "//" in line:
            kernels[cur_kernel]["cols"].update(col_names)
            addr = int(am.group(1), 16)
            trailer_at = line.rindex("//")
            reads, writes = set(), set()
            seen = set()
            for mm in MARKER_RE.finditer(line, trailer_at):
                p = mm.start()
                ci = bisect.bisect_right(col_starts, p) - 1
                if ci < 0:
                    continue
                regname, _s, e = cols[ci]
                if p > e or regname in seen:  # an inter-column gap or a repeat
                    continue
                seen.add(regname)
                ch = mm.group(0)
                if ch == "^":
                    writes.add(regname)
                elif ch == "v":
                    reads.add(regname)
                else:  # 'x'
                    reads.add(regname)
                    writes.add(regname)
            if with_text:
                text = line[am.end():trailer_at].strip()
                if text.endswith(";"):
                    text = text[:-1].rstrip()
                kernels[cur_kernel]["insts"][addr] = (reads, writes, text)
            else:
                kernels[cur_kernel]["insts"][addr] = (reads, writes)
    return kernels


def parse_text(text, with_text=False):
    return parse_lines(text.splitlines(), with_text=with_text)


def parse_cubin(path, with_text=False):
    """rsi_core.nvdisasm's capped, slotted run (a runaway nvdisasm once hit 69 GB); the table runs
    to hundreds of MB, so it is not kept in the door's store. A failed run raises."""
    text = nvd.disasm(path, "--print-life-ranges", cache=False, timeout=900)
    return parse_lines(text.splitlines(), with_text=with_text)


if __name__ == "__main__":
    import sys

    ks = parse_cubin(sys.argv[1])
    for k, info in ks.items():
        addrs = info["insts"]
        print(f"== {k}: {len(addrs)} instructions, {len(info['cols'])} cols")
        for addr in sorted(addrs)[:15]:
            r, w = addrs[addr]
            print(f"  {addr:#06x} R:{sorted(r)} W:{sorted(w)}")
