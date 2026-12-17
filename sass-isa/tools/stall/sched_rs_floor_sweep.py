"""Pair by pair, whether the Rust scheduler's floors are ever below the Python one's, on corpus kernels.

  PYTHONHASHSEED=0 python3 sched_rs_floor_sweep.py ARCH PRESET N[:LO:HI] OUT.jsonl \\
      --corpus DIR --lib SO --bundle DIR [--squeeze floors|covers|zeros] [--min-rows N] [--max-rows N]
  python3 sched_rs_floor_sweep.py summary OUT.jsonl...

Python's scheduler is the reference. For each kernel of sched_rs_parity.py's draw, both sides check the same
words: NVIDIA's, with every stall above 1 lowered to 1. That is the tightest spacing a schedule can have, so a
pair of instructions whose floor is above the rows between them shows as a record on the side that holds the
floor, and a pair whose floor is at or below that distance can bind in no schedule. Python's records are
Scheduler.hazard_surface's, and Rust's are sched_rs_bridge.verify's hazards of the classes that surface holds
(sched_rs_parity.py's class tables), with any kind those tables do not know. The scoreboard and barrier rules
are sched_rs_parity.py's to compare. A kernel whose Python walk does not converge on the squeezed words is not
compared.

A wait on a scoreboard covers pairs: the value it waits for has landed, however few cycles went by. So a run
squeezes the words for one of two questions (``squeezed``). ``floors``, the default, also clears every wait, so
no pair is covered and each side shows the floor it holds for it. ``covers`` keeps the waits, valid as NVIDIA
wrote them, so a pair shows only where a side grants it no cover.

Under those two a side shows a floor only where it is above the rows between the pair. So a pair where Rust's
floor is lower than Python's and at or below that distance shows as py_only, beside the pairs where Rust holds no
floor at all (sm_89 FADD -> LEA two rows apart: Python 7, Rust 2). ``zeros`` separates them: it clears every wait
and sets every stall to 0, which no schedule has, so every pair has spacing 0, each side shows every floor it
holds, and rs_lower compares the floors themselves.

A pair is keyed as sched_rs_parity.py keys a record: (class, producer row, consumer row). Its verdict is

  py_only    only Python holds a floor above the spacing, so Rust would accept what Python refuses
  rs_lower   both do, and Rust's floor is lower, or Rust's still owes fewer cycles (floor less spacing)
  eq, rs_higher, rs_only   Rust asks the same or more
  present    both hold it, and no record of either side is a floor on a clock the other's records share

Each register of a pair is judged apart, and the pair takes the verdict of the one where Rust is furthest below.
Floors compare only on one clock: summed stalls, or issue cycles, in which both sides time the guard law and the
alloc drain (Python's "guard" and "drain" families, Rust's FixedRaw with rule law:guard_walk and its
TryAllocUndrained). A Rust stall-clock floor at least Python's issue-clock floor holds the pair, because stall
cycles never outnumber issue cycles. A register's records are merged over every route Python times, so a pair Rust
holds higher on one route and lower on another counts by the larger floors and debts.
  rs_opaque  Rust holds every one of Python's records of the pair at the transfer Python timed it to. At a
             transfer Rust's CFG does not follow (an unresolved BSYNC, a RET that may land anywhere, a CALL or an
             indirect branch with no proven target) a window that is still open meets every later reader and
             writer of its register. Python's opaque scan files each of them as its own pair, timed to the
             transfer, on a route whose last hop leaves that row (verify_schedule's opq_at). Rust files the
             window once, at the transfer row, with the largest floor it does not meet (sass-verify's opaque_*
             provenances). Such a record of Python's is held, and leaves the pair's comparison, when Rust's record
             of the same dependency, producer and register at that row, at a spacing no longer than Python's, has
             at least its floor and owes at least as much. Rust's record holds the largest floor over all the
             window's later readers and writers, so it shows Rust refuses what Python refuses there, not that Rust
             times this one pair. The rest of the pair's records are judged as above, and a pair where some or all
             were held is also counted as "at_transfer". A CFG route whose last branch lands on the consumer reads
             the same way, and holds nothing, because Rust files no opaque record at a branch it follows.

Where Rust holds no record of Python's class and register for a pair, Rust's other records on the same two rows
stand in, because the two sides do not always file a pair under the same class. Such a pair is also counted as
"cross". Those of the same dependency on the same register stand in first (SAME_DEPENDENCY: for Python's WAR
floor, Rust's WAR floor or its scoreboard rule on that write), and the verdict is as above when both records are
in cycles. Otherwise, and where Rust's records are only of another dependency or register, it is

  rs_rule    Rust refuses the two rows by something that is not its floor for this dependency, which leaves open
             what spacing it accepts: by a rule that is not a spacing, or by another dependency's floor (with every
             wait cleared, Rust refuses an fp64 reader's overwriter by its scoreboard rule S3 and holds a RAW law
             floor on the same two rows, which is not its answer to Python's WAR floor)

Each kernel is one JSON line: its counts per class and verdict, and every pair that is py_only, rs_lower or
rs_rule under its form "verdict class PRODUCER -> CONSUMER" (the opcodes with their modifiers), with the count, the
largest gap in cycles and one example. The first line holds the run's commit, library and draw. ``summary``
totals the OUT files per arch and preset, lists every such form, and exits 1 when there is one, when a run did not
finish, or when a cell compared nothing.

Run it as sched_rs_parity.py is run: from sass-isa/tools/stall of a worktree with no uncommitted change, with
OUT outside the worktree and --bundle a folder of the run's own. It refuses the same switches.
"""
import argparse
import collections
import json
import os
import signal
import sys
import time

import sched_rs_parity as parity
from rsi_core import arches, ctrl, sched_presets

#: the verdicts a summary lists: Rust would accept a spacing Python refuses (py_only, rs_lower), or refuses the two
#: rows only by something that says nothing about the spacing it would accept (rs_rule)
LOWER = ("py_only", "rs_lower", "rs_rule")
VERDICTS = ("eq", "rs_higher", "rs_opaque", "rs_lower", "present", "py_only", "rs_rule", "rs_only")
#: what a class counts beside its verdicts: the pairs compared across classes, and the pairs where Rust holds
#: some of Python's records at the transfer they were timed to
BESIDE = ("cross", "at_transfer")
#: Rust's provenances of a window still open at a transfer its CFG does not follow (sass-verify's opq_prov)
OPAQUE = ("opaque_ret", "opaque_call", "opaque_indirect", "opaque_bsync")
#: per class of Python's, Rust's classes that hold the same dependency: its floor, its law floor, and the
#: scoreboard rule that refuses the pair whatever the spacing
SAME_DEPENDENCY = {"raw": ("raw", "law-raw", "sb-raw"), "waw": ("waw", "law-waw", "sb-waw"), "war": ("war", "sb-war"),
                   "law-raw": ("law-raw", "raw", "sb-raw"), "law-waw": ("law-waw", "waw", "sb-waw")}
#: the rule of Rust's guard-law FixedRaw (sass_timing_db::GUARD_WALK_RULE), which counts issue cycles
GUARD_WALK = "law:guard_walk"
#: Python's surface families (surface.Spacing.family) and Rust's hazard kinds whose records count issue cycles
ISSUE_FAMILIES = ("guard", "drain")
ISSUE_KINDS = ("TryAllocUndrained",)
#: the classes of Rust's records the sweep compares: those Python's hazard surface holds, and a kind the class
#: tables do not know, which is never dropped
RUST_CLASSES = (frozenset(parity.PYTHON_CLASS.values()) - {parity.UNPAIRED}) | {parity.UNCLASSIFIED}


#: what a run's squeezed words keep of NVIDIA's stalls and waits (squeezed)
SQUEEZES = ("floors", "covers", "zeros")


def squeezed(his, squeeze):
    """The high words with every stall above 1 lowered to 1, or to 0 under "zeros", for one of SQUEEZES.

    "floors" clears every wait as well, so no wait covers a pair. "covers" keeps the waits, and lowers the stall
    of a row that sets a scoreboard to 2 and no further. A wait under 2 cycles after its scoreboard was set
    covers nothing in Python, which then judges every pair behind it by its floor, and is itself what Rust
    refuses (rule S7), still granting the cover. With a stall of 1 there the two sides would differ on every such
    pair and agree on the schedule. A stall of 0 stays, because no scheduler writes one on a row NVIDIA did
    not. "zeros" clears every wait and every stall, so that every pair has spacing 0."""
    out = []
    for hi in his:
        sets = squeeze == "covers" and min(ctrl.get(hi, "wbar", hi=True), ctrl.get(hi, "rbar", hi=True)) < 6
        most = 0 if squeeze == "zeros" else 2 if sets else 1
        hi = ctrl.put(hi, "stall", min(ctrl.get(hi, "stall", hi=True), most), hi=True)
        out.append(hi if squeeze == "covers" else ctrl.put(hi, "wait", 0, hi=True))
    return out


def owed(records):
    """The most cycles a pair's records still owe: the floor less the spacing."""
    return max(r.floor - r.spacing for r in records)


def clock(r):
    """What a record's spacing and floor count: "stall" (summed stalls), "issue" (issue cycles: Python's guard-law
    and alloc-drain records, Rust's guard-walk FixedRaw and TryAllocUndrained) or None (a rule that is not a
    spacing)."""
    if r.side == "py":
        return "stall" if r.timed else "issue" if r.provenance in ISSUE_FAMILIES else None
    return "issue" if r.provenance == GUARD_WALK or r.kind in ISSUE_KINDS else "stall" if r.timed else None


def verdict(py, rs):
    """One register's verdict and how many cycles lower Rust is, from each side's records of it, each clock
    against its own. Where Python holds a floor on a clock and Rust holds none on it, Rust is lower by Python's
    whole debt, unless Rust holds the pair by a rule (stall clock) or by a stall-clock floor at least Python's
    guard floor, which counts fewer cycles and so holds more (issue clock)."""
    if not rs:
        return "py_only", owed(py)
    if not py:
        return "rs_only", 0
    gaps = []
    for c in ("stall", "issue"):
        mine = [q for q in py if clock(q) == c]
        theirs = [x for x in rs if clock(x) == c]
        if not mine:
            continue
        if theirs:
            # the floors too, because a side timing a shorter path owes as much with a lower floor
            floor_gap = max(q.floor for q in mine) - max(x.floor for x in theirs)
            gaps.append(max(owed(mine) - owed(theirs), floor_gap) if floor_gap > 0 else owed(mine) - owed(theirs))
        elif c == "stall" and not any(clock(x) is None for x in rs):
            gaps.append(owed(mine))
        elif c == "issue":
            stall_floor = max((x.floor for x in rs if clock(x) == "stall"), default=None)
            held = stall_floor is not None and stall_floor >= max(q.floor for q in mine)
            gaps.append(0 if held else owed(mine))
    if not gaps:
        return "present", 0
    gap = max(gaps)
    return ("rs_lower" if gap > 0 else "rs_higher" if all(g < 0 for g in gaps) else "eq"), max(gap, 0)


def pair_verdict(py, rs, rules):
    """The pair's verdict on the register where Rust is furthest below Python. A register of Python's that Rust's
    records ``rs`` name only by rules, or do not name while Rust holds a rule record of the same dependency on it
    (``rules``), is rs_rule. Any other register Rust does not name is judged by all of ``rs``, because Rust may
    file a wide value under its other half."""
    judged = {}
    for reg in sorted({q.reg for q in py}):
        mine = [q for q in py if q.reg == reg]
        named = [x for x in rs if x.reg == reg]
        floors = [q for q in mine if clock(q)]
        if floors and all(clock(x) is None for x in named) and (named or any(x.reg == reg for x in rules)):
            judged[reg] = ("rs_rule", owed(floors))
        else:
            judged[reg] = verdict(mine, named or rs)
    return max(judged.values(), key=lambda j: j[1])


def mnemonic(texts, row):
    """The row's opcode with its modifiers and without its guard: "@P0 IMAD.WIDE R2, ..." -> "IMAD.WIDE"."""
    if row is None:
        return "-"
    parts = texts[row].split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].rstrip(";") if parts else "?"


def example(key, py, rs):
    """One pair as a summary prints it: its rows and register, then each side's floor and spacing, or the kind of
    Rust's rule where Rust holds the pair by rules alone."""
    _, producer, consumer = key
    a = parity.worst(py)
    floors = [x for x in rs if x.floor is not None]
    b = parity.worst(floors) if floors else None
    return {"producer": producer, "consumer": consumer, "reg": a.reg, "py_kind": a.kind,
            "py": [a.floor, a.spacing], "rs": b and [b.floor, b.spacing],
            "rs_kind": b.kind if b else rs[0].kind if rs else None}


def transfer_row(s):
    """The row of the transfer a Python surface record ``s`` was timed to, or None. verify_kernel's opaque scan
    files a window open at a row whose transfer may land anywhere against each later reader or writer ``c`` of its
    register, on a route whose last hop is (that row, c)."""
    route = s.route
    # a route of hops is a plain (rest, hop) pair; contract_guard.RowsRoute, a tuple subclass, lists rows
    if type(route) is not tuple or len(route) != 2:
        return None
    hop = route[1]
    return hop[0] if isinstance(hop, tuple) and len(hop) == 2 and hop[1] == s.consumer else None


def held_at_transfer(q, row, at_transfer):
    """Whether Rust holds Python's record ``q``, timed to the transfer at ``row``, by its own record of the same
    dependency (SAME_DEPENDENCY: Python files a law window there as raw or waw, Rust as law-raw or law-waw),
    producer and register at that row, at a spacing no longer than Python's, with at least Python's floor and
    owing at least as much."""
    return any(x.consumer == row and x.spacing <= q.spacing and x.floor >= q.floor
               and x.floor - x.spacing >= q.floor - q.spacing
               for cls in SAME_DEPENDENCY.get(q.cls, (q.cls,))
               for x in at_transfer.get((cls, q.producer, q.reg), ()))


def compare(texts, py, rs, transfers=None):
    """The counts per class and verdict of Python's records ``py`` against Rust's ``rs``, and the forms where
    Rust is lower. ``transfers`` maps the id of each of Python's records timed to a transfer to that row
    (transfer_row). Rust holds such a record when its own record at the same row does (held_at_transfer); the
    record then leaves the pair's comparison, and a pair left with none is rs_opaque. A pair of Python's that Rust
    holds under no record of the same class and register takes Rust's other records of the same two rows, and is
    counted as "cross" beside its verdict."""
    transfers = transfers or {}
    py_keys = parity.by_key(py)
    rs_keys = parity.by_key([r for r in rs if r.cls in RUST_CLASSES])
    rs_rows = collections.defaultdict(list)
    at_transfer = collections.defaultdict(list)
    for r in rs:
        rs_rows[r.producer, r.consumer].append(r)
        if r.provenance in OPAQUE and r.timed:
            at_transfer[r.cls, r.producer, r.reg].append(r)
    counts, lower, crossed = {}, {}, set()
    for key in sorted(py_keys, key=parity.key_order):
        p, r = py_keys[key], rs_keys.get(key, [])
        by_verdict = counts.setdefault(key[0], dict.fromkeys((*VERDICTS, *BESIDE), 0))
        left = [q for q in p if not (id(q) in transfers and held_at_transfer(q, transfers[id(q)], at_transfer))]
        by_verdict["at_transfer"] += len(left) < len(p)
        if not left:
            by_verdict["rs_opaque"] += 1
            continue
        p = left
        regs = {q.reg for q in p}
        if key[0] in SAME_DEPENDENCY:
            r = [x for x in r if x.reg in regs]
        on_rows = [x for rows in sorted({(q.producer, q.consumer) for q in p}, key=str) for x in rs_rows[rows]]
        same = [x for x in on_rows if x.cls in SAME_DEPENDENCY.get(key[0], ()) and x.reg in regs]
        cross = not r
        if cross:
            r = same or on_rows
            by_verdict["cross"] += bool(r)
            crossed.update(map(id, r))
        what, gap = pair_verdict(p, r, [x for x in same if clock(x) is None])
        if cross and r and (what == "present" or not same):
            what, gap = "rs_rule", owed(p)
        by_verdict[what] += 1
        if what in LOWER:
            form = f"{what} {key[0]} {mnemonic(texts, key[1])} -> {mnemonic(texts, key[2])}"
            held = lower.setdefault(form, {"n": 0, "gap": -1})
            held["n"] += 1
            if gap > held["gap"]:
                held.update(gap=gap, example=example(key, p, r))
    for key in rs_keys.keys() - py_keys.keys():
        if not all(id(r) in crossed for r in rs_keys[key]):
            counts.setdefault(key[0], dict.fromkeys((*VERDICTS, *BESIDE), 0))["rs_only"] += 1
    return {"counts": counts, "lower": lower}


def measure(sched, inputs, squeeze):
    """One kernel's comparison on its squeezed words, or the refusal that kept a side from them."""
    his = squeezed(inputs.his, squeeze)
    words = [lo | hi << 64 for lo, hi in zip(inputs.los, his)]
    try:
        surface = sched.hazard_surface(inputs.texts, his, inputs.addrs)
        py = parity.python_records(surface, [])
    except Exception as e:   # a refusal to check is a result
        return {"py_refusal": parity.refusal_text(e)}
    # python_records keeps the surface's order, one record per Spacing
    transfers = {id(q): row for s, q in zip(surface, py) if (row := transfer_row(s)) is not None}
    if any(r.cls == parity.UNPAIRED for r in py):
        return {"py_refusal": "the verify walk did not converge on the squeezed words (a path record)"}
    import sched_rs_bridge as bridge
    try:
        report = bridge.verify(inputs.arch, words, inputs.preset, elf=inputs.elf)
    except RuntimeError as e:   # rc -1 or -2, or a context that did not load
        return {"rs_refusal": parity.refusal_text(e)}
    hazards = report["hazards"]
    # Rust's guard-law floor counts issue cycles, as Python's guard records do (clock)
    rs = [rec._replace(provenance=GUARD_WALK) if h.get("detail") == GUARD_WALK else rec
          for h, rec in zip(hazards, parity.rust_records(hazards))]
    return compare(inputs.texts, py, rs, transfers)


def run(args):
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("sched_rs_floor_sweep: run with PYTHONHASHSEED=0, as the scheduler's tables need")
    parity.refuse_switches("sched_rs_floor_sweep")
    preset = sched_presets.parse(args.preset)
    if preset.spelling not in parity.PRESETS:
        sys.exit(f"sched_rs_floor_sweep: {args.preset!r} is not one of the Rust scheduler's presets {parity.PRESETS}")
    arch = arches.canonical_arch(args.arch)
    if arch is None:
        sys.exit(f"sched_rs_floor_sweep: {args.arch!r} is not an arch")
    if os.path.exists(args.out):
        sys.exit(f"sched_rs_floor_sweep: {args.out} exists; each run writes a new OUT")
    here = os.path.dirname(os.path.abspath(__file__))
    os.environ["SASS_SCHED_DATA"] = os.path.abspath(args.bundle)   # before sass_sched is imported
    # Python's own walks, the reference the native ones port, as sched_rs_parity.py runs them
    os.environ["SASS_NATIVE_WALK"] = os.environ["VB_NATIVE_WALK"] = "0"
    import sched_rs_bridge as bridge
    from sass_sched import loader
    lib_sha = parity.open_library(bridge, args.lib, args.out)
    # the very Scheduler the bridge exports its tables from, so both sides run on one table set
    sched = loader.load(arch, preset.engine)
    commit = parity.commit_of(here, [sys.modules[__name__], parity, bridge, loader, arches],
                              list(sys.modules.values()), [args.out])
    n, lo, hi = parity.parse_draw(args.draw)
    picked, pool = parity.draw(args.corpus, arch, n, args.max_rows, args.min_rows)
    picked = picked[lo:hi]
    setup = {"arch": arch, "preset": preset.spelling, "squeeze": args.squeeze, "commit": commit,
             "library": lib_sha, "draw": args.draw, "kernels": len(picked), "pool": pool,
             "max_rows": args.max_rows, "min_rows": args.min_rows}
    signal.signal(signal.SIGALRM, parity.raise_timeout)
    t0 = time.time()
    with open(args.out, "w") as f:
        f.write(json.dumps(setup) + "\n")
        for kid, cubin, function, rows in picked:
            row = {"id": kid, "arch": arch, "preset": preset.spelling, "cubin": cubin, "function": function,
                   "rows": rows}
            try:
                inputs, err = parity.read_inputs(args.corpus, row)
            except Exception as e:
                inputs, err = None, "inputs: " + parity.refusal_text(e)
            out = {"id": kid, "rows": rows}
            out.update({"error": err} if err else parity.timed(lambda: measure(sched, inputs, args.squeeze)))
            f.write(json.dumps(out) + "\n")
            f.flush()
        f.write(json.dumps({"end": True}) + "\n")
    print(f"END {arch} {preset.spelling} {args.squeeze}: {len(picked)} kernels in {time.time() - t0:.0f} s",
          flush=True)


def read_out(path):
    """(setup line, kernel lines, whether the run finished) of one OUT file."""
    lines = []
    with open(path) as f:
        for line in f:
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:   # the last line of a killed run is cut off
                break
    if not lines or "commit" not in lines[0]:
        sys.exit(f"sched_rs_floor_sweep: {path} holds no setup line")
    finished = bool(lines[-1].get("end"))
    return lines[0], [k for k in lines[1:] if "id" in k], finished


def summary(paths):
    """Print the totals per arch, preset and squeeze, and every form where Rust is lower. True when every OUT
    file is of a run that finished and compared at least one kernel, and none holds such a form."""
    outs = [read_out(path) for path in paths]
    builds = {(setup["commit"], setup["library"]) for setup, _, _ in outs}
    if len(builds) != 1:
        sys.exit(f"sched_rs_floor_sweep: the OUT files hold {len(builds)} builds; a summary takes one")
    cells = collections.defaultdict(list)
    clean = True
    for path, (setup, kernels, finished) in zip(paths, outs):
        cells[setup["arch"], f"{setup['preset']} {setup['squeeze']}"] += kernels
        if not finished:
            clean = False
            print(f"NOT FINISHED {setup['arch']} {setup['preset']} {setup['squeeze']}: {path} holds "
                  f"{len(kernels)} of {setup['kernels']} kernels")
    forms = []
    for (arch, preset), kernels in sorted(cells.items()):
        compared = [k for k in kernels if "counts" in k]
        total = collections.Counter()
        lower = {}
        for k in compared:
            for by_verdict in k["counts"].values():
                total.update(by_verdict)
            for form, got in k["lower"].items():
                held = lower.setdefault(form, {"n": 0, "kernels": 0, "gap": -1})
                held["n"] += got["n"]
                held["kernels"] += 1
                if got["gap"] > held["gap"]:
                    held.update(gap=got["gap"], example={"id": k["id"], **got["example"]})
        print(f"{arch} {preset}: {len(compared)} of {len(kernels)} kernels compared; pairs "
              + ", ".join(f"{what} {total[what]}" for what in VERDICTS)
              + f" (cross {total['cross']}, held at a transfer {total['at_transfer']})"
              + f"; forms where rust is lower: {len(lower)}")
        clean = clean and bool(compared) and not lower
        forms += [(arch, preset, form, got) for form, got in lower.items()]
    for arch, preset, form, got in sorted(forms, key=lambda f: (-f[3]["n"], f[:3])):
        e = got["example"]
        rs = (f"{e['rs_kind']} floor {e['rs'][0]} at spacing {e['rs'][1]}" if e["rs"] is not None
              else f"only the rule {e['rs_kind']}" if e.get("rs_kind") else "no record")
        print(f"  LOWER {arch} {preset} {form}: {got['n']} pairs in {got['kernels']} kernels, up to {got['gap']} "
              f"cycles; kernel {e['id']} rows {e['producer']} -> {e['consumer']} on {e['reg']}: python "
              f"{e['py_kind']} floor {e['py'][0]} at spacing {e['py'][1]}, rust {rs}")
    print(f"rust never asks less than python on these words: {'yes' if clean else 'NO'}")
    return clean


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["summary"]:
        if len(argv) < 2:
            sys.exit("usage: sched_rs_floor_sweep.py summary OUT.jsonl...")
        sys.exit(0 if summary(argv[1:]) else 1)
    p = argparse.ArgumentParser(description="Whether Rust's floors are ever below Python's, pair by pair.")
    p.add_argument("arch")
    p.add_argument("preset", help=", ".join(parity.PRESETS))
    p.add_argument("draw", help="N, or N:LO:HI for the slice [LO:HI] of the same N-kernel draw")
    p.add_argument("out", help="the JSONL output, which must not exist")
    p.add_argument("--corpus", required=True, help="the compact corpus, with index/ and cubins/")
    p.add_argument("--lib", required=True, help="the libsass_sched_rs.so to load")
    p.add_argument("--bundle", required=True, help="the scheduler's bundle, set as SASS_SCHED_DATA")
    p.add_argument("--squeeze", choices=SQUEEZES, default=SQUEEZES[0],
                   help="floors: no wait covers a pair (the default); covers: NVIDIA's waits stay; "
                        "zeros: no wait and every stall 0, so each side shows every floor it holds")
    p.add_argument("--max-rows", type=int, default=10 ** 9, help="only kernels of at most this many rows")
    p.add_argument("--min-rows", type=int, default=0, help="only kernels of at least this many rows")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
