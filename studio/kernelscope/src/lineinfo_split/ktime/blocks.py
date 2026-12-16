"""Block range: time only the blocks ``first..last``; every other block runs the kernel's
original SASS.

THE LAYOUT (D18's, ktime/dualcopy.py; stage 1 is dual.build_dual with ``blocks``)::

    [entry test]  every block: its linear block index from SR_CTAID, less ``first``, one unsigned
                  compare against the range's size, then BRA.U to the original's row 0 outside
                  the range, else BRA to the copy. URs and one uniform predicate only (no R, so
                  no setmaxnreg ceiling binds it), every row pinned, a drain on every scoreboard.
    [original]    the compiler's rows, moved up by the test's rows: every bit the compiler's but
                  a CALL's baked return pc, which grows by exactly that shift, and a RET.REL's
                  displacement to its base, which shrinks by it (original_body_gate proves it
                  word by word).
    [copy]        every reachable row again: the only rows a timed build instruments.

A block's number is its linear index x + y * gridDim.x + z * gridDim.x * gridDim.y, and both ends
of the range are timed: the numbering of warps.ctas (model.WarpFilter).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from . import epilogue as _epi
from .model import KtimeError, row_ref, rows_list, rows_ref

#: the reuse flags' first bit, A (bits 122..125 are A..D: kerneltools reuse_cache.REUSE_BIT0)
_REUSE_BIT0 = 122

__all__ = ["validate_blocks", "refuse_unsupported", "check_grid", "refuse_split_cluster",
           "call_regions", "timed_view",
           "entry_test_rows", "relocations", "original_body_gate", "shipped_original_gate",
           "text_words", "outside_window", "BLOCK_CAPTURE_MODES", "BLOCK_LOOPS"]


def validate_blocks(value) -> Optional[Tuple[int, int]]:
    """The request key ``blocks``: None for every block, else ``[first, last]``, two whole numbers
    with 0 <= first <= last. The grid's own bound is the size law's (sizelaw.warp_slot_count)."""
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
        raise KtimeError("ktime_selection",
                         f"blocks must be [first, last], two whole numbers; got {value!r}",
                         {"option": "blocks", "value": value})
    first, last = int(value[0]), int(value[1])
    if first < 0:
        raise KtimeError("ktime_selection", f"blocks are numbered from 0; got [{first}, {last}]",
                         {"option": "blocks", "value": [first, last]})
    if first > last:
        raise KtimeError("ktime_selection", f"blocks needs first <= last; got [{first}, {last}]",
                         {"option": "blocks", "value": [first, last]})
    return first, last


BLOCK_CAPTURE_MODES = ("detailed",)
BLOCK_LOOPS = ("last", "ring")


def refuse_unsupported(capture_mode: str, loops: str, sel) -> None:
    """The requests ``blocks`` does not build yet, each refused by name: another capture mode or
    loop mode, a warp filter beside it (both would pick what is timed), and a selector naming
    the original's rows or PCs, which stage 2 cannot yet map onto the copy. ``sel``: the
    request's parsed selection (dual.request_selection), its warp filter from ``warps`` or from a
    Selection in ``points``."""
    if capture_mode not in BLOCK_CAPTURE_MODES or loops not in BLOCK_LOOPS:
        raise KtimeError("ktime_selection",
                         f"blocks times a range of blocks only in capture_mode 'detailed' with "
                         f"loops 'last' or 'ring' for now, and this request asks capture_mode "
                         f"{capture_mode!r} with loops {loops!r}. Fix: capture_mode 'detailed' "
                         f"with loops 'last' or 'ring', or leave blocks out to time every block",
                         {"option": "blocks", "capture_mode": capture_mode, "loops": loops})
    keys = sorted(sel.warps.request())
    if "ctas" in keys:
        raise KtimeError("ktime_selection", "blocks and warps.ctas both pick blocks; give one",
                         {"option": "blocks", "warps": keys})
    if keys:
        raise KtimeError("ktime_selection",
                         f"blocks picks the timed blocks, so it takes no warp filter beside it "
                         f"(warps.{', warps.'.join(keys)}); give one",
                         {"option": "blocks", "warps": keys})
    if sel.names_rows():
        raise KtimeError("ktime_selection",
                         "the selection names rows or PCs (force, skip, anchor pcs, sass_blocks, "
                         "marks or sections), which a block range cannot yet map onto the copy "
                         "it times (#1911); leave them out, or leave blocks out to time every "
                         "block", {"option": "blocks", "reason": "names_rows"})


def check_grid(first: int, last: int, grid) -> int:
    """The grid's block count, or the refusal of a range outside it."""
    gx, gy, gz = (tuple(int(v) for v in grid) + (1, 1, 1))[:3]
    n = gx * gy * gz
    if last >= n:
        raise KtimeError("ktime_selection",
                         f"blocks [{first}, {last}] is outside the grid: it has {n} block(s), "
                         f"0..{n - 1}", {"option": "blocks", "value": [first, last],
                                         "grid_blocks": n})
    return n


def _cluster_span(b: int, grid, cluster) -> Tuple[int, int]:
    """The least and the greatest linear index in block ``b``'s cluster, on a grid each cluster
    dimension divides (the launch plan refuses any other: plan_launch.cluster_grid_error)."""
    gx, gy, _gz = grid
    cx, cy, cz = cluster
    x, y, z = b % gx, b // gx % gy, b // (gx * gy)
    least = (x - x % cx) + (y - y % cy) * gx + (z - z % cz) * gx * gy
    return least, least + (cx - 1) + (cy - 1) * gx + (cz - 1) * gx * gy


def _band(grid, cluster) -> int:
    """The length of the runs of linear indices that clusters tile, each cluster inside one run:
    a cluster of one row (cy = cz = 1) tiles runs of cx blocks, a cluster of one plane (cz = 1)
    runs of cy grid rows, and any other runs of cz grid planes."""
    gx, gy, _gz = grid
    cx, cy, cz = cluster
    return cx if cy == cz == 1 else gx * cy if cz == 1 else gx * gy * cz


def _split_witness(first: int, last: int, grid, cluster) -> Optional[Tuple[int, int]]:
    """``(a timed block, an untimed block of its cluster)``, or None when ``[first, last]`` holds
    whole clusters. Inside a run of _band blocks, whole clusters end only at the run's ends: a
    cluster of one row is the whole run, and one two or more rows (planes) deep holds a block of
    the run's first row (plane) and one of its second, while the cluster of the second's first
    block holds the run's first block. So the range is whole exactly when both its ends are run
    ends, and a witness is read at an end that is not, in a few steps whatever the grid."""
    gx, gy, _gz = grid
    band = _band(grid, cluster)
    step = gx * gy if cluster[2] > 1 else gx   # one plane or one grid row (deep clusters only)
    if first % band:
        least, most = _cluster_span(first, grid, cluster)
        if least < first:
            return first, least
        if most > last:
            return first, most
        start = first // band * band   # first heads its cluster: the next row's first block
        return start + step, start
    if (last + 1) % band:
        least, most = _cluster_span(last, grid, cluster)
        if most > last:
            return last, most
        if least < first:
            return last, least
        end = (last // band + 1) * band - 1   # last ends its cluster: the row before's last
        return end - step, end
    return None


def refuse_split_cluster(first: int, last: int, grid, cluster, function: str) -> None:
    """A kernel compiled for a cluster: every cluster lies wholly inside the range or wholly
    outside it, until a range that splits one is proven on the GPU. The refusal names a timed
    block, an untimed block of its cluster (_split_witness), and the range of whole runs of
    clusters (_band) around."""
    if cluster is None:
        return
    grid = (tuple(int(v) for v in grid) + (1, 1, 1))[:3]
    if first == 0 and last == grid[0] * grid[1] * grid[2] - 1:
        return  # every block: every cluster whole
    cluster = (tuple(int(v) for v in cluster) + (1, 1, 1))[:3]
    if min(cluster) < 1:
        raise KtimeError("ktime_selection",
                         f"blocks [{first}, {last}]: {function!r} is compiled for clusters whose "
                         f"shape is set at launch, so ktime cannot tell which blocks share a "
                         f"cluster and keep the range to whole clusters. Fix: time every block "
                         f"(leave blocks out)",
                         {"option": "blocks", "value": [first, last], "cluster": list(cluster),
                          "reason": "cluster_shape_at_launch"})
    split = _split_witness(first, last, grid, cluster)
    if split is None:
        return
    b, m = split
    band = _band(grid, cluster)
    lo, hi = first // band * band, (last // band + 1) * band - 1
    cx, cy, cz = cluster
    raise KtimeError("ktime_selection",
                     f"blocks [{first}, {last}] splits a cluster: {function!r} is compiled for "
                     f"clusters of {cx}x{cy}x{cz} blocks, and block {b} is timed while block {m} "
                     f"of its cluster is not. ktime times only whole clusters until a range "
                     f"that splits one is proven on the GPU. Fix: a range of whole clusters, "
                     f"such as [{lo}, {hi}]",
                     {"option": "blocks", "value": [first, last], "cluster": list(cluster),
                      "reason": "splits_cluster", "whole": [lo, hi], "timed": b, "untimed": m})


def call_regions(timed_rows) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """The two bodies of a stage-2 function, as row ranges that call only themselves: the entry
    test, the original and the anchor NOP before the timed rows, then the copy. Each RET returns
    into its own (facts._cfg_with_calls ``regions``, liveness ``call_regions``)."""
    lo = int(timed_rows[0])
    return (0, lo), (lo, 1 << 62)


def timed_view(facts, lo: int, hi: int):
    """D20 stage 2: ``facts`` keeping only the copy's EXITs (rows ``lo..hi-1``), so every stage
    reads the copy as the function: its points' dominance, the exit block's sites, the registers
    free at the exits. The original's EXITs stay plain EXITs, untouched."""
    import dataclasses
    exits = tuple(x for x in facts.exit_rows if lo <= x < hi)
    if not exits:
        raise KtimeError("ktime_cfg_unresolved",
                         "block range: the copy has no EXIT row, so its records have nowhere to "
                         "go (a fault in ktime)", {"reason": "copy_no_exit"})
    return dataclasses.replace(facts, exit_rows=exits,
                               exit_reachers={x: b for x, b in facts.exit_reachers.items()
                                              if x in exits})


def entry_test_rows(*, arch: str, grid, first: int, last: int, urs: Sequence[int], up: int,
                    sb: int = 0, copy_label: Optional[str] = None):
    """-> ``(rows, index of the BRA.U to the original, index of the BRA to the copy)``.

    The linear block index goes into UR{urs[0]} (UR{urs[1]} carries SR_CTAID.Y and .Z), less
    ``first``; one unsigned compare against the range's size sets UP{up} for a block outside it
    (a block below ``first`` wraps above the size), and D18's branch tail closes the test
    (dual.branch_tail, its BRA checked against ``copy_label``). A block outside the range runs
    4 rows before the original's row 0 (S2UR, compare, drain, BRA.U), one more when ``first``
    > 0, and two more for each of the grid's Y and Z axes that is more than one block wide."""
    from ..sasstrace.model import Row
    from .dual import branch_tail
    gx, gy, gz = (tuple(int(v) for v in grid) + (1, 1, 1))[:3]
    b, o = int(urs[0]), int(urs[1])
    src, use, alu = _epi.src_ctrl(sb), _epi.use_ctrl(sb), _epi.alu_ctrl()
    rows: List = [Row(f"S2UR UR{b}, SR_CTAID.X", src)]
    for axis, width, stride in (("Y", gy, gx), ("Z", gz, gx * gy)):
        if width > 1:
            rows.append(Row(f"S2UR UR{o}, SR_CTAID.{axis}", src))
            rows.append(Row(f"UIMAD UR{b}, UR{o}, {hex(stride)}, UR{b}", use))
    # Only the first row to read an S2UR waits on its scoreboard; a UIMAD already has.
    after = use if len(rows) == 1 else alu
    if first:
        rows.append(Row(f"UIADD3 UR{b}, UPT, UPT, UR{b}, -{hex(first)}, URZ", after))
        after = alu
    # Keep the predicate-to-BRA.U gap at least 10 cycles across the branch_tail drain NOP (stall 2).
    pred_ctrl = _epi.use_ctrl(sb, 8) if len(rows) == 1 else _epi.alu_ctrl(8)
    rows.append(Row(f"UISETP.GE.U32.AND UP{up}, UPT, UR{b}, {hex(last - first + 1)}, UPT",
                    pred_ctrl))
    return branch_tail(rows, up, arch, copy_label=copy_label)


def relocations(facts, calls: Dict[int, int], shift: int) -> Dict[int, Tuple[str, int, int]]:
    """``{row: (root, the compiler's value, the value moved)}``: the original rows whose word names
    a function-relative code address, so it changes when the body moves up by ``shift`` bytes.
    A CALL's baked return pc (``calls``: {CALL row: its baking row}) grows by the shift, and a
    RET.REL's displacement to its base (the assembler's ``base - (pc + 16)``) shrinks by it."""
    from ..sasstrace.slots import ret_rel_base
    out: Dict[int, Tuple[str, int, int]] = {}
    for c, b in sorted(calls.items()):
        ret = int(facts.addrs[c + 1])  # the return pc call_bakes proves the bake holds
        out[b] = (facts.roots[b], ret, ret + shift)
    for i, text in enumerate(facts.texts):
        base = ret_rel_base(text, facts.function) if facts.roots[i] == "RET" else None
        if base is not None:
            d = base - (int(facts.addrs[i]) + 16)
            out[i] = ("RET", d, d - shift)
    return out


def original_body_gate(facts, calls: Dict[int, int], shipped: Sequence[int],
                       origins: Sequence[str], arch: str, at: int,
                       reuse_stated: Optional[Dict[int, int]] = None) -> dict:
    """Prove that an untimed block runs the compiler's rows. In the shipped function (``shipped``:
    its words; ``origins``: each row's original pc, or "new"), the original's rows sit in order
    with nothing among them, and each one's word equals the compiler's in all 128 bits, its
    control word included, except the rows :func:`relocations` names, which may differ in their
    one field only and by exactly the shift, and the .reuse flags apply-project's own check says
    it cleared (``reuse_stated``: {shipped row: slot mask}), whose row must be the
    compiler's word with exactly those bits cleared, each set in it, and no other change (clearing a flag never
    changes a result). Every stated clear must fall on a row of the original body with a slot mask in
    0x1..0xf, as check_identity holds its own. The original's row 0 is row ``at``, right behind the entry
    test. -> the record the plan carries; refuses ``ktime_identity_gate`` (``detail.reason =
    "original_not_exact"``) naming the rows."""
    from ..sasstrace.driver import INSN_MASK, field_moved
    n = len(facts.texts)
    pcs = [None if o == "new" else int(o, 16) for o in origins]
    want = [int(a) for a in facts.addrs]
    if len(pcs) != len(shipped):
        raise _not_exact(f"the shipped function has {len(shipped)} rows, its origins name "
                         f"{len(pcs)}")
    if want[0] not in pcs:
        raise _not_exact(f"the original's row {row_ref(0)} ({facts.origin(0)}) is not in the "
                         f"shipped function")
    j0 = pcs.index(want[0])
    # Each original row once, in order, with nothing among them: no other row of the shipped
    # function may claim an original pc, or its word would escape the check below.
    if pcs[j0:j0 + n] != want or any(p is not None for p in pcs[:j0] + pcs[j0 + n:]):
        raise _not_exact("the original's rows are not each in the shipped function once, in "
                         "order, with nothing among them")
    shift = 16 * j0
    if j0 != at:
        raise _not_exact(f"the original starts {shift} bytes into the shipped function, not "
                         f"{16 * at} bytes in, right behind the entry test")
    # every stated clear must fall on a row of the original body, which the loop below holds to it exactly
    stated_rows = {int(j): int(m) for j, m in (reuse_stated or {}).items()}
    stray = sorted(j for j, m in stated_rows.items() if not (j0 <= j < j0 + n and 0 < m <= 0xF))
    if stray:
        raise _not_exact(f"apply-project's .reuse check stated clears at shipped row(s) "
                         f"{rows_list(stray[:8])}, which are no rows of the original body (shipped rows "
                         f"{rows_ref(j0, j0 + n - 1)}), or with a slot mask outside 0x1..0xf",
                         stated_rows=stray[:16])
    moved = relocations(facts, calls, shift)
    bad: List[Tuple[int, str]] = []
    relocated: List[dict] = []
    reuse_cleared: List[dict] = []
    for i in range(n):
        w0, w1 = int(facts.ics[i]), int(shipped[j0 + i])
        stated = stated_rows.get(j0 + i, 0) << _REUSE_BIT0
        if stated:
            # exactly the stated flags went: each was set in the compiler's word, and nothing else differs
            if w0 & stated == stated and w1 == w0 & ~stated:
                reuse_cleared.append({"row": i, "pc": facts.origin(i), "bits": (w0 ^ w1) >> _REUSE_BIT0})
            else:
                bad.append((i, "apply-project's .reuse check stated the clear of slot(s) %s, and its word is not "
                               "the compiler's with exactly those flags cleared" % "".join(
                                   "ABCD"[k] for k in range(4) if stated >> (_REUSE_BIT0 + k) & 1)))
            continue
        if i in moved:
            root, v0, v1 = moved[i]
            if field_moved(w0, w1, root, (v0, v1), arch):
                relocated.append({"row": i, "pc": facts.origin(i), "root": root,
                                  "from": v0, "to": v1})
                continue
            bad.append((i, f"its {root} field is not the compiler's moved by {shift} bytes, or a "
                           f"bit outside that field differs"))
        elif w0 != w1:
            bad.append((i, "its control word" if not (w0 ^ w1) & INSN_MASK
                        else "its instruction bits"))
    if bad:
        i, what = bad[0]
        raise _not_exact(f"{len(bad)} row(s) of the original body differ from the compiler's "
                         f"(first: {row_ref(i)} at {facts.origin(i)}, "
                         f"{facts.texts[i].strip()!r}: {what})", rows=[r for r, _w in bad[:16]])
    return {"rows": n, "shift_bytes": shift, "identical": n - len(relocated) - len(reuse_cleared),
            "relocated": relocated, **({"reuse_cleared": reuse_cleared} if reuse_cleared else {})}


def shipped_original_gate(words: Sequence[int], origins, timed_copy: dict, orig_facts,
                          arch: str, reuse_stated: Optional[Dict[int, int]] = None) -> dict:
    """D20 on a shipped shard's words (text_words): the rows an untimed block runs are stage 1's
    entry test, word for word (``timed_copy["entry_test"]``), then the compiler's original rows
    (original_body_gate). ``origins`` (gates.read_origins) name each shipped row's pc in the
    stage-1 cubin, "new" for stage 2's own: the entry test's rows sit at stage-1 pcs 0, 0x10, ...,
    and the original ``n_prologue`` rows up. A .reuse flag either stage's apply-project says it
    cleared may be gone: stage 2's ``reuse_stated`` names shipped rows, stage 1's
    (``timed_copy["reuse_stated"]``) stage-1 rows, which ``origins`` map to shipped ones. A stage-1
    clear on a row no shipped row comes from, or with a slot mask outside 0x1..0xf, and a flag both
    stages say they cleared refuse; original_body_gate holds the rest exactly."""
    if origins is None:
        raise _not_exact("the shard's row origins are unreadable, so its original body cannot "
                         "be checked")
    n_pro = int(timed_copy["n_prologue"])
    test = [int(w, 16) for w in timed_copy["entry_test"]]
    pcs = [None if o == "new" else int(o, 16) for o in origins]
    if list(words[:n_pro]) != test or pcs[:n_pro] != [16 * k for k in range(n_pro)]:
        raise _not_exact("the rows in front of the original are not the entry test stage 1 "
                         "built")
    p0, p1 = 16 * n_pro, 16 * (n_pro + int(timed_copy["n_orig"]))
    mapped = ["0x%x" % (pc - p0) if pc is not None and p0 <= pc < p1 else "new" for pc in pcs]
    calls = {int(c): int(b) for c, b in timed_copy["calls"]}
    stage1 = {int(r): int(m) for r, m in timed_copy.get("reuse_stated") or ()}
    row_of = {pc: j for j, pc in enumerate(pcs) if pc is not None}
    unplaced = sorted(r for r, m in stage1.items() if 16 * r not in row_of or not 0 < m <= 0xF)
    if unplaced:
        raise _not_exact(f"stage 1's apply-project stated .reuse clears at its row(s) "
                         f"{rows_list(unplaced[:8])}, which no shipped row comes from, or with a slot mask "
                         f"outside 0x1..0xf")
    stated = {int(j): int(m) for j, m in (reuse_stated or {}).items()}
    for r, m in sorted(stage1.items()):
        j = row_of[16 * r]
        if stated.get(j, 0) & m:
            raise _not_exact(f"both stages' apply-project stated the clear of the same .reuse flag at "
                             f"shipped row {row_ref(j)}")
        stated[j] = stated.get(j, 0) | m
    return original_body_gate(orig_facts, calls, words, mapped, arch, at=n_pro, reuse_stated=stated)


def _not_exact(why: str, **detail) -> KtimeError:
    return KtimeError("ktime_identity_gate",
                      f"block range: {why}, so the untimed blocks would not run your kernel's "
                      f"original SASS", {"reason": "original_not_exact", **detail})


def outside_window(row: int, pc, position: str, window, sass) -> KtimeError:
    """The refusal of a row of ours placed beside a row outside the timed rows (emit.Emitter
    with ``timed_rows``): the emitter stops before the shard's gate would."""
    lo, hi = window
    return _not_exact(f"ktime would put {sass[0]!r} {position} row {row_ref(row)} ({pc}), outside "
                      f"the copy it times (rows {rows_ref(lo, hi - 1)})", rows=[int(row)])


def text_words(cubin: bytes, function: str) -> List[int]:
    """The 128-bit words of ``function``'s .text section, in row order."""
    from .driver.cubin_io import elf_section
    found = elf_section(cubin, f".text.{function}")
    if found is None:
        raise _not_exact(f"the shipped cubin has no .text.{function}")
    off, size = found
    return [int.from_bytes(cubin[off + k:off + k + 16], "little") for k in range(0, size, 16)]
