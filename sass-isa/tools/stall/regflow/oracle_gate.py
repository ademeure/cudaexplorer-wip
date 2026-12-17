#!/usr/bin/env python3
"""regflow.oracle-gate: the liveness superset gate.

regflow must never mark a live register dead (a rename would clobber it), so
against ``nvdisasm -plr`` the sound direction is oracle-live subset-of
regflow-live at every point and unit. An under is a hard failure; overs are
expected (CALL and opaque fences gen everything) and only reported.

The -plr marks carry two claims: ':', 'v' and 'x' claim liveness, while 'x'
and '^' record a write event, which is not a live-after claim (a CALL's ABI
clobber renders '^' yet is dead after). So live-before checks {':','v','x'}
against live_in, live-after checks ':' against live_out, and write events
check {'x','^'} against the row's writes. Nothing is lost: a value live after
a def is checked as live-before on later rows. RET rows skip the live-after
check, since the renderer draws helper-local ranges down to the RET.

Exit 0 also requires zero failed cubins (unless --allow-skips), an oracle row
for every instruction of every register-bearing function, and the structural
invariant (live_out covers every successor's live_in). A run that compared no
point exits 97 (NOT MEASURED), --allow-skips or not.

    python3 tools/stall/regflow/oracle_gate.py --corpus ~/corpus_build \
        [--glob '*.sm_120*.cubin'] [--learned ~/stall_data/learned_rw_v3.json]
        [--limit N] [--sample K] [--timeout S] [--allow-skips]
    python3 tools/stall/regflow/cli.py oracle-gate ...   # same, dispatched
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys
import time

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw                                            # noqa: E402
from regflow import brtargets                             # noqa: E402
from regflow import oracle                                # noqa: E402
from regflow import program as rprog                      # noqa: E402
from regflow import regflow_native                        # noqa: E402
from regflow.program import (ALL_MASK, Program, R1_UNIT,  # noqa: E402
                             is_hidden_desc_arch,
                             name_of, unit_of, units_of)
from regflow.liveness import Liveness, _RET_ROOTS         # noqa: E402
from rsi_core import identity as rsi_identity             # noqa: E402
from rsi_core import nvdisasm as rsi_nvdisasm             # noqa: E402
from rsi_core import paths as rsi_paths                   # noqa: E402
from rsi_core.arches import canonical_arch                # noqa: E402

# regflow/cli.py's: the bundle's learned table
DEFAULT_LEARNED = os.path.join(rsi_paths.sched_data_dir(),
                               "learned_rw_v3.json")

# -plr draws R1 (the ABI stack pointer) live from its LDC to the function end
# even when never read. regflow reserves R1 (never renamed), so its precise
# liveness would only report spurious unders: the comparison skips it.
_EXCLUDED_UNITS = frozenset({R1_UNIT})

# mark order ':','v','x','^' (regflow.oracle); a dead 'x' redefine is no
# live-after claim, the oracle's next row already drops the register. The Rust
# compare holds both tables as literals (regflow_native.BAKED).
AFTER_LIVE_MARKS = (1, 0, 0, 0)      # ':' only
WRITE_EVENT_MARKS = (0, 0, 1, 1)     # 'x' and '^'
X_MARK = 2                           # 'x': live before and written


def exempt_write(inst, unit, mark):
    """The one documented write event regflow does not claim: -plr marks LDGSTS's zero-fill predicate operand
    'x', while sass_rw reads it as a source by design, as PTX cp.async takes its ignore-src predicate as an
    input (tests/test_sass_rw_ldgsts.py). A guard predicate is no operand and stays an under."""
    if inst.root != "LDGSTS" or mark != X_MARK:
        return False
    name = name_of(unit)
    if not name.startswith("P"):
        return False
    text = (inst.text or "").split(";")[0].strip()
    if text.startswith("@"):
        text = text.split(None, 1)[1] if " " in text else ""
    operands = text.split(None, 1)[1] if " " in text else ""
    return any(tok.strip().lstrip("!") == name for tok in operands.split(","))


class Stats:
    """Accumulated superset-gate statistics across a sweep."""

    __slots__ = ("cubins", "cubins_failed", "failed_paths", "functions",
                 "unresolved_funcs", "brx_resolved_funcs", "regless_funcs",
                 "points", "points_allones", "exact_points", "our_live",
                 "oracle_live", "unders", "exempt", "empty", "population", "rows_missing", "coverage_fails",
                 "structural", "wallclock")

    def __init__(self):
        self.cubins = 0
        self.cubins_failed = 0
        self.failed_paths = []  # (path, error)
        self.functions = 0
        self.unresolved_funcs = 0
        self.brx_resolved_funcs = 0
        self.regless_funcs = 0  # no -plr register columns
        self.points = 0  # (inst, before/after) comparisons
        self.points_allones = 0  # of which from unresolved funcs
        self.exact_points = 0
        self.our_live = 0
        self.oracle_live = 0
        self.unders = []  # (cubin, func, addr, unit, mark, when)
        self.exempt = []  # (cubin, func, addr, unit): write events exempt_write excuses, kept apart
        self.rows_missing = 0
        self.empty = []   # cubins read without one point compared
        self.population = []  # (cubin, sha8 of what -plr gave it: functions, register columns, instructions)
        self.coverage_fails = []  # (cubin, func, n_missing, n_insts, sha8 of the missing addresses)
        self.structural = []  # (cubin, func, inst_idx, n_missing_units)
        self.wallclock = 0.0

    def over_pct(self):
        if not self.oracle_live:
            return 0.0
        return 100.0 * (self.our_live - self.oracle_live) / self.oracle_live

    def exact_pct(self):
        return 100.0 * self.exact_points / self.points if self.points else 0.0


def compare_function(program, liveness, ofunc, sink, cubin="", func=""):
    """Compare regflow liveness against one parsed oracle function, appending
    unders to sink.unders and folding counts into sink -> number of unders.
    libregflow answers it (regflow_native), into the same sink, where Python
    raises included; _compare_function_py is the Python body it follows."""
    return regflow_native.run("compare_function", _compare_function_py, program, liveness, ofunc,
                              sink, cubin, func)


def _compare_function_py(program, liveness, ofunc, sink, cubin="", func=""):
    """LEGACY: compare_function's Python body, the reference the Rust follows."""
    regs = ofunc["regs"]
    rows = ofunc["rows"]
    # R1 is excluded symmetrically from the universe and the comparison
    reg_unit = []
    for n in regs:
        u = unit_of(n)
        reg_unit.append(None if u in _EXCLUDED_UNITS else u)
    universe = 0
    for u in reg_unit:
        if u is not None:
            universe |= 1 << u

    n_under = 0
    missing = []
    allones = liveness.unresolved
    for i in range(program.n):
        addr = program.addrs[i]
        row = rows.get(addr)
        if row is None:
            # a row-less instruction is a gate failure, never a skip
            missing.append(addr)
            continue
        ob = oa = ow = 0
        marks = {}  # unit -> mark, for reporting
        for p in row:
            ridx, mk = p >> 2, p & 3
            u = reg_unit[ridx]
            if u is None:
                continue
            if oracle.BEFORE[mk]:
                ob |= 1 << u
            if AFTER_LIVE_MARKS[mk]:
                oa |= 1 << u
            if WRITE_EVENT_MARKS[mk]:
                ow |= 1 << u
            marks[u] = mk
        inst = program.insts[i]
        li = liveness.live_in[i]
        lo = liveness.live_out[i]
        # a CALL/RET or opaque fence gens all-ones: its writes are unknowable
        wcov = ALL_MASK if inst.gen == ALL_MASK else inst.writes
        if inst.root in _RET_ROOTS:
            oa = 0
        for u in units_of(ob & ~li):
            sink.unders.append((cubin, func, addr, name_of(u),
                                oracle._MARK_CHAR[marks[u]], "before"))
            n_under += 1
        for u in units_of(oa & ~lo):
            sink.unders.append((cubin, func, addr, name_of(u),
                                oracle._MARK_CHAR[marks[u]], "after"))
            n_under += 1
        for u in units_of(ow & ~wcov):
            if exempt_write(inst, u, marks[u]):
                sink.exempt.append((cubin, func, addr, name_of(u)))
                continue
            sink.unders.append((cubin, func, addr, name_of(u),
                                oracle._MARK_CHAR[marks[u]], "write"))
            n_under += 1
        our_b = (li & universe).bit_count()
        our_a = (lo & universe).bit_count()
        sink.our_live += our_b + our_a
        sink.oracle_live += ob.bit_count() + oa.bit_count()
        sink.points += 2
        if allones:
            sink.points_allones += 2
        if (li & universe) == ob:
            sink.exact_points += 1
        if (lo & universe) == oa:
            sink.exact_points += 1
    if missing:
        sink.rows_missing += len(missing)
        sink.coverage_fails.append((cubin, func, len(missing), program.n, _addrs_sha8(missing)))
    return n_under


def _addrs_sha8(addrs):
    """Which rows a coverage failure misses, in 8 hex: one hole repaired and another opened keep the count."""
    return hashlib.sha256(",".join("%x" % a for a in addrs).encode()).hexdigest()[:8]


def _hex_gap(funcs, encmap):
    """-> None when the -hex pass gave an encoding for every instruction -plr listed, else the error that fails
    the cubin. -hex output that exits 0 but lacks a function or an address (empty, cut short, or a duplicated
    section parse_hex drops) would drop the hidden UR-descriptor reads and report unders that are not
    regflow's."""
    for name, fn in sorted(funcs.items()):
        enc = (encmap or {}).get(name)
        if fn["insts"] and (enc is None or any(a not in enc for a, _t in fn["insts"])):
            return "hex-incomplete:%s" % name
    return None


def _population_sha8(funcs):
    """What -plr gave one cubin to compare, in 8 hex: each function's name, register columns, instructions and
    row marks (a row line cut short reads its missing columns as dead).
    A unders list is only as whole as this population, so the ratchet holds it as a member: a function, an
    instruction or a register column that drops out of the parsed output could otherwise take a new under
    with it and still pass."""
    h = hashlib.sha256()
    for name, fn in sorted(funcs.items()):
        rows = sorted((a, sorted(p)) for a, p in fn.get("rows", {}).items())
        h.update(json.dumps([name, fn["regs"], fn["insts"], rows]).encode())
    return h.hexdigest()[:8]


def _arch_of(cubin_path):
    """The arch from the file name (….sm_120.cubin), else from the nearest folder that names one: the 13.5
    compact corpus names it only in the folder (…/sm_80/x.cubin). A bare sm_90 or sm_120 means its
    a-variant (rsi_core.arches' alias); sm_75, sm_80 and sm_89 have none."""
    parts = os.path.normpath(cubin_path).split(os.sep)
    for part in [*parts[-1].split("."), *reversed(parts[:-1])]:
        arch = canonical_arch(part, alias=True)
        if arch:
            return arch
    return None


def process_cubin(path, stats, timeout=60, root=None):
    """Disassemble one cubin and compare every function; fold into stats. Rows name the cubin by its path
    under ``root`` (the corpus), else by its file name."""
    funcs, err = oracle.disasm_cubin(path, timeout=timeout)
    arch = _arch_of(path)
    # sm_8x hidden UR-descriptor reads live only in the encodings; without them regflow would claim fewer
    # live registers and report unders that are not its own, so a failed -hex pass fails the cubin
    encmap = None
    if err is None and is_hidden_desc_arch(arch):
        encmap, err = oracle.encodings_cubin(path, timeout=timeout)
        if err is None:
            err = _hex_gap(funcs, encmap)
    if err is not None:
        stats.cubins_failed += 1
        stats.failed_paths.append((path, err))
        return
    stats.cubins += 1
    rel = os.path.relpath(path, root) if root else os.path.basename(path)
    stats.population.append((rel, _population_sha8(funcs)))
    # parse_plr's function key is the section suffix brtargets keys by
    btmap = brtargets.load_indirect_targets(path).funcs
    points_before = stats.points
    for name, fn in funcs.items():
        insts = fn["insts"]
        if not insts:
            continue
        texts = [t for _a, t in insts]
        addrs = [a for a, _t in insts]
        encs = None
        if encmap and name in encmap:
            e = encmap[name]
            encs = [e.get(a) for a in addrs]
        prog = Program(texts, addrs, name=name, arch=arch,
                       branch_targets=btmap.get(name), encodings=encs)
        lv = Liveness(prog)
        if lv.brx_resolved:
            stats.brx_resolved_funcs += 1
        stats.functions += 1
        # the structural invariant needs no oracle: every function
        for i, bits in lv.check_structural():
            stats.structural.append((rel, name, i, bits.bit_count()))
        if not fn["regs"]:
            # a register-bearing function without -plr columns is missing coverage
            if any(inst.reads or inst.writes for inst in prog.insts):
                stats.rows_missing += len(insts)
                stats.coverage_fails.append((rel, name, len(insts), len(insts),
                                             _addrs_sha8(addrs)))
            else:
                stats.regless_funcs += 1
            continue
        if lv.unresolved:
            stats.unresolved_funcs += 1
        compare_function(prog, lv, fn, stats, cubin=rel, func=name)
    if stats.points == points_before:
        # a cubin that compares nothing hides whatever unders it holds, so it is reported, never a pass
        stats.empty.append(rel)


def sweep(cubins, timeout=60, progress_every=100, clear_cache_every=50, root=None):
    """Run the gate over an iterable of cubin paths, sequentially."""
    stats = Stats()
    t0 = time.time()
    for n, path in enumerate(cubins, 1):
        process_cubin(path, stats, timeout=timeout, root=root)
        if clear_cache_every and n % clear_cache_every == 0:
            # bound RAM: the analyze_text cache grows with distinct texts
            rprog._cache = {}
            rprog._cache_learned = None
        if progress_every and n % progress_every == 0:
            print("  [%d cubins] funcs=%d points=%d unders=%d over=%.1f%% "
                  "%.0fs" % (n, stats.functions, stats.points,
                            len(stats.unders), stats.over_pct(),
                            time.time() - t0), flush=True)
    stats.wallclock = time.time() - t0
    return stats


def _oracle_ran():
    """{tag, version, path} of the nvdisasm rsi_core.nvdisasm runs in this process, or None when it has none."""
    try:
        ident = rsi_nvdisasm.identity()
        return {"tag": ident.tag, "version": ident.version, "path": ident.path}
    except rsi_nvdisasm.Unavailable:
        return None


def write_json(path, stats, root, selected):
    """The run as JSON for the ratchet: each failure a row, cubins named by their path under ``root``, and a
    sha of the selected cubins' names and bytes, the corpus's provenance."""
    listing = hashlib.sha256()
    for p in selected:
        listing.update(("%s\0%s\n" % (os.path.relpath(p, root), rsi_identity.digest(p))).encode())
    doc = {"cubins": stats.cubins, "selected": len(selected), "listing_sha16": listing.hexdigest()[:16],
           "points": stats.points,
           # per cubin, not per row: thousands of rows on a real corpus, and a count still shows a widening
           "exempt": sorted([c, n] for c, n in collections.Counter(r[0] for r in stats.exempt).items()),
           "skipped_why": {os.path.relpath(p, root): str(e) for p, e in stats.failed_paths},
           "unders": [[c, f, a, u, m, w] for c, f, a, u, m, w in stats.unders],
           "skipped": sorted(os.path.relpath(p, root) for p, _e in stats.failed_paths),
           "structural": [[c, f, i, n] for c, f, i, n in stats.structural],
           "empty": sorted(stats.empty),
           "population": sorted([c, s] for c, s in stats.population),
           "coverage": [list(row) for row in stats.coverage_fails],
           # the nvdisasm this process ran, as the door resolves it: the ratchet holds its tag and refuses a
           # release other than its table's
           "nvdisasm": _oracle_ran()}
    with open(path, "w") as fh:
        json.dump(doc, fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description="regflow M2 liveness superset "
                                             "gate vs nvdisasm -plr")
    ap.add_argument("--corpus", default=os.path.expanduser("~/corpus_build"))
    ap.add_argument("--glob", action="append", default=None,
                    help="a cubin name pattern under --corpus, searched at any depth (repeatable; default "
                         "*.sm_120*.cubin)")
    ap.add_argument("--arch", default=None,
                    help="keep only the selected cubins of this arch (_arch_of: the file name, else the nearest "
                         "folder), so one run gates one arch's table")
    ap.add_argument("--part", default=None, metavar="I/N",
                    help="gate every Nth of the sorted selection, starting at the Ith (1-based), so a large "
                         "corpus splits into runs of a bounded length")
    ap.add_argument("--json", default=None,
                    help="also write the result as JSON: the unders, skipped cubins, structural and coverage "
                         "failures (rows name cubins by their path under --corpus), and the counts")
    ap.add_argument("--learned", default=DEFAULT_LEARNED)
    ap.add_argument("--synth", default="",
                    help="synth-probed R/W table to layer on top (default "
                         "OFF: the gate's historical subject is analytic+"
                         "learned; pass schemas/<arch>/rw_synth.json.gz to "
                         "gate the synth tier too)")
    ap.add_argument("--limit", type=int, default=None,
                    help="process at most N cubins (smoke)")
    ap.add_argument("--sample", type=int, default=20,
                    help="max under rows to print")
    ap.add_argument("--timeout", type=int, default=300,
                    help="per-cubin nvdisasm cap; the default covers the "
                         "whole corpus (largest ~62s standalone)")
    ap.add_argument("--allow-skips", action="store_true",
                    help="waive the fail-closed rule that any nvdisasm "
                         "failure/timeout fails the gate")
    args = ap.parse_args(argv)

    if args.learned and not os.path.exists(args.learned):
        # an absent table would gate the analytic tier alone; '' says so on purpose
        print("GATE REFUSES: no learned table at %s (--learned '' gates without one)" % args.learned)
        return 2
    if args.learned:
        sass_rw.load_learned(args.learned)
        print("loaded learned table: %s" % args.learned)
    if args.synth and not os.path.exists(args.synth):
        # a named table that is absent would gate the analytic tier alone and pass for the synth one
        print("GATE REFUSES: --synth %s does not exist" % args.synth)
        return 2
    if args.synth:
        # a table built for another arch refuses here, as the runtime loader refuses it
        sass_rw.load_synth(args.synth, expect_arch=args.arch)
        print("loaded synth table: %s" % args.synth)
    globs = args.glob or ["*.sm_120*.cubin"]
    cubins = sorted({p for g in globs
                     for p in glob.glob(os.path.join(args.corpus, "**", g), recursive=True)})
    if args.arch:
        mine = [p for p in cubins if _arch_of(p) == args.arch]
        print("kept %d %s cubin(s), left out %d of other or no arch" % (len(mine), args.arch,
                                                                        len(cubins) - len(mine)))
        cubins = mine
    if args.part:
        m = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", args.part)
        if not m or int(m.group(1)) > int(m.group(2)):
            print("GATE REFUSES: --part %s is not I/N with 1 <= I <= N" % args.part)
            return 2
        cubins = cubins[int(m.group(1)) - 1::int(m.group(2))]
    if args.limit:
        cubins = cubins[:args.limit]
    if not cubins:
        # an empty selection must not pass
        print("GATE FAILS: no cubins matched %s under %s"
              % (" ".join(globs), args.corpus))
        return 1
    print("sweeping %d cubins under %s (glob %s)"
          % (len(cubins), args.corpus, " ".join(globs)))

    stats = sweep(cubins, timeout=args.timeout, root=args.corpus)
    if args.json:
        write_json(args.json, stats, args.corpus, cubins)
    print("\n=== M2 oracle superset gate ===")
    print("cubins ok/failed : %d / %d (%d read with no point compared)"
          % (stats.cubins, stats.cubins_failed, len(stats.empty)))
    for pth, e in stats.failed_paths:
        print("  skipped (%s): %s" % (e, pth))
    print("functions        : %d = %d resolved-precise + %d "
          "unresolved-all-ones + %d regless"
          % (stats.functions,
             stats.functions - stats.unresolved_funcs - stats.regless_funcs,
             stats.unresolved_funcs, stats.regless_funcs))
    print("brx-resolved     : %d indirect functions precise via "
          "EIATTR_INDIRECT_BRANCH_TARGETS" % stats.brx_resolved_funcs)
    print("points compared  : %d resolved-precise (+%d all-ones, near-zero "
          "validation signal)"
          % (stats.points - stats.points_allones, stats.points_allones))
    print("exact points     : %d (%.2f%% of all)"
          % (stats.exact_points, stats.exact_pct()))
    print("over-approx      : our=%d oracle=%d live-units  (+%.1f%%)"
          % (stats.our_live, stats.oracle_live, stats.over_pct()))
    print("wallclock        : %.0fs" % stats.wallclock)
    print("row coverage     : %d instruction rows missing (%d functions)"
          % (stats.rows_missing, len(stats.coverage_fails)))
    print("structural       : %d live_out⊉succ-live_in violations"
          % len(stats.structural))
    print("exempt           : %d write events (LDGSTS's zero-fill predicate, -plr 'x'; sass_rw reads it "
          "as a source by design)" % len(stats.exempt))
    print("UNDERS           : %d" % len(stats.unders))
    fails = []
    if stats.unders:
        fails.append("unders")
        print("\n--- under sample (oracle live, regflow dead) — HARD FAIL ---")
        for row in stats.unders[:args.sample]:
            print("  cubin=%s func=%s addr=0x%x %s mark=%s (%s)"
                  % (row[0], row[1][:40], row[2], row[3], row[4], row[5]))
    if stats.structural:
        fails.append("structural")
        print("\n--- structural violations (live_out misses successor "
              "live_in) — HARD FAIL ---")
        for row in stats.structural[:args.sample]:
            print("  cubin=%s func=%s inst=%d missing_units=%d"
                  % (row[0], row[1][:40], row[2], row[3]))
    if stats.rows_missing:
        fails.append("coverage")
        print("\n--- row-coverage failures — HARD FAIL ---")
        for row in stats.coverage_fails[:args.sample]:
            print("  cubin=%s func=%s missing=%d/%d rows"
                  % (row[0], row[1][:40], row[2], row[3]))
    if stats.cubins_failed and not args.allow_skips:
        fails.append("cubins_failed (use --allow-skips to waive)")
    if fails:
        print("\nGATE FAILS: %s." % ", ".join(fails))
        return 1
    if not stats.points:
        # the waiver covers some skipped cubins, never a run that compared nothing
        print("\nNOT MEASURED: 0 points compared over %d cubin(s), %d skipped."
              % (stats.cubins, stats.cubins_failed))
        return 97                  # silicon_exec.QRC_UNREACHABLE: nothing measured, never 0
    skips = ("%d skipped cubins WAIVED by --allow-skips"
             % stats.cubins_failed if stats.cubins_failed
             else "0 skipped cubins")
    print("\nSUPERSET HOLDS: 0 unders, 0 structural violations, full row "
          "coverage, %s." % skips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
