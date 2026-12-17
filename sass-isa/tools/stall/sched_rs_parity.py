"""Parity of the Rust scheduler (sass-isa/sched_rs) with the Python one (sass_sched) on corpus kernels.

For one arch and one preset, on a seeded sample of the compact corpus, each kernel is measured three ways
and written as one JSON line:

  m1  NVIDIA's schedule: Python's checks (Scheduler.hazard_surface and Scheduler.verify_barriers) and
      Rust's verify (sched_rs_bridge.verify) on the words as ptxas built them, record against record.
  m2  The schedule: Python's schedule_kernel and Rust's schedule under the preset, their statuses, their
      wall and CPU seconds, every control field of the rows both sides scheduled, and whether their words
      are byte-equal. Where both accepted, a kernel on which Rust's static issue cycles (the body's stall
      sum) are above Python's gates, because Rust must be the same or better on every kernel.
  m3  Cross-verify: m1's comparison on Python's scheduled words (on_py), and on Rust's when Rust
      accepted (on_rs).

A record is keyed by (class, producer row, consumer row). The class tables (PYTHON_CLASS,
BARRIER_KIND_CLASS, BARRIER_RULE_CLASS, RUST_CLASS) map both sides' kinds onto shared class names. A
kind with no counterpart on the other side is "unpaired" and counted in its own block, which gates like
a disagreement, because nothing on the other side answers it. A kind the tables do not know is
"unclassified", which can never agree, so a new kind on either side shows up as a disagreement and is
never dropped.

Neither side sets aside the findings on ptxas's own spacing (own_windows): the bridge passes Rust no
compiled reference, and Python's calls assert none (compiled_own), so a preset runs as its engine on both
sides. What the tool cannot judge: the reuse bits Rust sets, which no Python check models.

Run it from sass-isa/tools/stall of a worktree with no uncommitted change, in a venv of that worktree's
own that installs the tree's packages editable (a package of the tree installed any other way is outside the
commit check), with the scheduler's bundle and the libsass_sched_rs.so that
`cargo build --release -p sass-sched-ffi` wrote in sass-isa/sched_rs. OUT goes outside the worktree, because
the run measures a clean tree:

  PYTHONHASHSEED=0 python3 sched_rs_parity.py ARCH PRESET N[:LO:HI] /elsewhere/OUT.jsonl \\
      --corpus DIR --lib SO --bundle DIR [--min-rows N] [--max-rows N]
  python3 sched_rs_parity.py summary /elsewhere/OUT.jsonl...
  python3 sched_rs_parity.py index CORPUS

--corpus is a folder with the cubins under cubins/ (most may be .cubin.zst) and an index of their kernels
under index/<arch>/kernels.jsonl, which `index CORPUS` writes for the .cubin files of cubins/.

--bundle becomes SASS_SCHED_DATA, and the schedulers write their caches into its _fastload. Pass a folder of
the run's own, never the shared bundle: links to the bundle's entries other than _fastload, beside an empty
_fastload of its own. The Python scheduler runs its own walks (SASS_NATIVE_WALK=0, VB_NATIVE_WALK=0), the
reference the native walks port, because a native library is a build outside the commit.

N is the size of the seeded draw, and LO:HI takes the slice [LO:HI] of that same draw, so several legs
can share one sample. A rerun with the same OUT resumes: finished kernels are skipped, and the kernel a
killed run was on (OUT.current) is written as a "killed" row. Each row records its build (build_id): the
commit, the hash of the library this process opened (a private copy), and the hash of the Python scheduler's
engine as sass_sched.loader keeps it, whose stamp names the bundle files of that arch and preset. Before
writing each kernel a run checks that neither that engine nor the worktree changed since the build was taken,
and stops if either did. The checks see a change that lasts until the next of them, not one made and undone
between two (a table Rust read at the bridge's first call, or a module imported then), so keep the worktree
and the bundle untouched during a leg. A rerun refuses an OUT of another build, and so does `summary`, which
takes one build per arch and preset and one commit and library across them all, totals the lines per arch and
preset, says whether parity is clean, and exits 1 when it is not. Making the Rust scheduler the default
needs it clean on every arch and preset, so give it every leg's OUT: it judges only the arches and presets it
is given, and prints each one.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from typing import NamedTuple, Optional

from rsi_core import arches, ctrl, sched_presets
from rsi_core.edit_suspension import SuspendedEditError

SEED = 20261128          # sweep.py's, so both tools draw the same sample
MEASURE_SECONDS = 240    # one measure's budget; past it the measure is "timeout"
KEEP = 400               # records kept per list and kernel; every count is whole
PRESETS = ("nvidia_mimicry", "conservative", "conservative_edits", "exact", "hardware", "ultraslow")
#: the bits of a 128-bit word outside the control word (bits 105-125), which no scheduler may change
NONCONTROL_MASK = ((1 << 128) - 1) & ~ctrl.CTRL_MASK

UNPAIRED = "unpaired"
UNCLASSIFIED = "unclassified"

# ---------------------------------------------------------------------------------------------------
# The classes

#: Python's hazard surface (surface.Spacing.kind): the verify walk's kinds, the guard law's "guard" (a
#: predicate write before its guarded read), the drain's and the law windows'
PYTHON_CLASS = {
    "raw": "raw", "waw": "waw", "war": "war",
    "raw-loop": "raw", "waw-loop": "waw", "war-loop": "war",
    "guard": "raw",
    "bar": "issue",
    "raw-law": "law-raw", "waw-law": "law-waw",
    "alloc-drain": "alloc-drain",
    "ldgsts-fill": "ldgsts-fill",
    "path": UNPAIRED,    # the verify walk did not converge: a refusal of the whole kernel
}
#: Python's barrier hazards (barrier_rules.Hazard) whose class depends on the kind
BARRIER_KIND_CLASS = {
    ("S1", "raw"): "sb-raw", ("S1", "raw-nosb"): "sb-raw",
    ("S1", "waw"): "sb-waw", ("S1", "waw-nosb"): "sb-waw",
    ("S4", "war"): "sb-war", ("S4", "war-nosb"): "sb-war",
    ("S1", "exit-uniform"): "sb-exit", ("S1", "exit-uniform-nosb"): "sb-exit",
    ("S5", "missing-readb"): "sb-S5",
}
#: and those whose class is the rule's
BARRIER_RULE_CLASS = {
    "X3": "sb-X3", "S6": "sb-S6", "S7": "sb-S7", "S5": "sb-S5",
    "S0": UNPAIRED, "S2": UNPAIRED, "S3": UNPAIRED, "S10": UNPAIRED,
    "X1": UNPAIRED, "X2": UNPAIRED,
}
#: Rust's HazardKind (sass-verify/src/lib.rs). A dict value classes the kind by the start of its
#: provenance, so a scoreboard kind with a provenance this table does not know stays unclassified.
RUST_CLASS = {
    "FixedRaw": "raw", "FixedWaw": "waw", "FixedWar": "war", "EarlierLateReaderWar": "war",
    "IssueFloor": "issue", "FlowBreak": "issue",
    "ScoreboardFixedLawRaw": "law-raw", "ScoreboardFixedLawWaw": "law-waw",
    "TryAllocUndrained": "alloc-drain",
    "Sm120aLdgstsUnfilled": "ldgsts-fill",
    "ScoreboardRaw": {"barrier.S6": "sb-S6", "barrier.S7": "sb-S7", "scoreboard.": "sb-raw"},
    "ScoreboardWaw": {"scoreboard.": "sb-waw"},
    "ScoreboardWar": {"barrier.S5": "sb-S5", "scoreboard.": "sb-war"},
    "ExitLiveScoreboard": {
        "scoreboard.D135_exit_uniform": "sb-exit",
        "barrier.X3.call": "sb-X3",
        "barrier.X3.transfer-unresolved": "sb-X3",
    },
    "ControlLegality": UNPAIRED, "OpaqueIndirectBranch": UNPAIRED, "ReuseCacheStaleWrite": UNPAIRED,
    "UnknownPairRefused": UNPAIRED, "ScoreboardReuseBeforeDrain": UNPAIRED,
}
#: the Rust kinds whose observed and required are cycles of summed stalls, as Python's "stall" unit
RUST_TIMED_KINDS = {"FixedRaw", "FixedWaw", "FixedWar", "EarlierLateReaderWar",
                    "ScoreboardFixedLawRaw", "ScoreboardFixedLawWaw", "IssueFloor", "FlowBreak"}
#: classes keyed without the producer, because one side never names it
NO_PRODUCER = {"ldgsts-fill", "sb-S5", "sb-S6", "sb-S7", "sb-X3"}
#: the classes where Python marks a loop-carried pair (a "-loop" kind) and Rust its loop_carried
LOOP_CLASSES = {"raw", "waw", "war"}


def python_class(kind):
    return PYTHON_CLASS.get(kind, UNCLASSIFIED)


def barrier_class(rule, kind):
    return BARRIER_KIND_CLASS.get((rule, kind)) or BARRIER_RULE_CLASS.get(rule, UNCLASSIFIED)


def rust_class(kind, provenance):
    cls = RUST_CLASS.get(kind, UNCLASSIFIED)
    if isinstance(cls, dict):
        cls = next((c for start, c in cls.items() if provenance.startswith(start)), UNCLASSIFIED)
    return cls


# ---------------------------------------------------------------------------------------------------
# Records and their comparison (Measures 1 and 3)

class Record(NamedTuple):
    """One hazard record of either side, in the shape the comparison reads."""
    side: str                 # "py" or "rs"
    cls: str
    producer: Optional[int]
    consumer: Optional[int]
    kind: str                 # the side's own kind name; a Python barrier hazard's is "RULE kind"
    reg: str                  # Python's reg, Rust's cell
    spacing: Optional[int]    # Python's spacing, Rust's observed
    floor: Optional[int]      # Python's floor, Rust's required
    provenance: str           # Python's surface family or barrier rule, Rust's provenance
    loop: bool                # a "-loop" kind, or Rust's loop_carried
    timed: bool               # whether spacing and floor are cycles of summed stalls


def python_records(surface, barrier_hazards):
    """Python's records: hazard_surface's Spacing records and verify_barriers' blocking hazards (whose
    row i is the consumer and j the producer, -1 for none)."""
    out = [Record("py", python_class(s.kind), s.producer, s.consumer, s.kind, s.reg, s.spacing,
                  s.floor, s.family, s.kind.endswith("-loop"), s.unit == "stall")
           for s in surface]
    out += [Record("py", barrier_class(h.rule, h.kind), None if h.j == -1 else h.j, h.i,
                   f"{h.rule} {h.kind}", h.reg, h.spacing, None, h.rule, False, False)
            for h in barrier_hazards]
    return out


def rust_records(hazards):
    """Rust's records: the "hazards" of a VerifyReport."""
    return [Record("rs", rust_class(h["kind"], h["provenance"]), h["prod_pc"], h["cons_pc"], h["kind"],
                   h["cell"], h["observed"], h["required"], h["provenance"], h["loop_carried"],
                   h["kind"] in RUST_TIMED_KINDS)
            for h in hazards]


def record_key(r):
    if r.cls == UNCLASSIFIED:   # keyed apart per side, so two unknown kinds never agree
        return (f"{UNCLASSIFIED} {r.side}", r.producer, r.consumer)
    return (r.cls, None if r.cls in NO_PRODUCER else r.producer, r.consumer)


def key_order(key):
    cls, producer, consumer = key
    return (cls, -1 if producer is None else producer, -1 if consumer is None else consumer)


def by_key(records):
    """The paired records grouped by key, so records that differ only in register share one."""
    out = collections.defaultdict(list)
    for r in records:
        if r.cls != UNPAIRED:
            out[record_key(r)].append(r)
    return out


def kinds(records):
    return "+".join(sorted({r.kind for r in records}))


def order(py_value, rs_value):
    return "eq" if py_value == rs_value else "rs_lower" if rs_value < py_value else "rs_higher"


def worst(records):
    """The record with the largest deficit (floor - spacing), the higher floor on a tie."""
    return max(records, key=lambda r: (r.floor - r.spacing, r.floor))


def as_row(r):
    return [r.side, r.cls, r.producer, r.consumer, r.kind, r.reg, r.spacing, r.floor, r.provenance]


def keep(rows, row):
    if len(rows) < KEEP:
        rows.append(row)


def compare(py, rs):
    """Measure 1's counts for Python's records ``py`` against Rust's ``rs``. A key on one side only
    counts in py_only or rs_only under its kinds, and a key on both in agreed, where the loop flags
    and, for timed records, each side's worst spacing and floor are compared too."""
    out = {"py_n": len(py), "rs_n": len(rs),
           "agreed": Counter(), "py_only": Counter(), "rs_only": Counter(),
           "spacing": {"eq": 0, "rs_lower": 0, "rs_higher": 0},
           "floor": {"eq": 0, "rs_lower": 0, "rs_higher": 0},
           "loop_flag_differs": 0,
           "unpaired": {"py": Counter(), "rs": Counter()},
           "disagreements": [], "key_disagreements": [], "unpaired_records": []}
    for r in py + rs:
        if r.cls == UNPAIRED:
            out["unpaired"][r.side][r.kind] += 1
            keep(out["unpaired_records"], as_row(r))
    py_keys, rs_keys = by_key(py), by_key(rs)
    for key in sorted(py_keys.keys() | rs_keys.keys(), key=key_order):
        p, r = py_keys.get(key, []), rs_keys.get(key, [])
        if p and r:
            out["agreed"][f"{kinds(p)} = {kinds(r)}"] += 1
            compare_key(out, key, p, r)
        else:
            out["py_only" if p else "rs_only"][kinds(p or r)] += 1
            for rec in p or r:
                keep(out["disagreements"], as_row(rec))
    return out


def compare_key(out, key, py, rs):
    """The loop flags and the timing of one key both sides hold. Guard records (issue unit), barrier
    records and Rust's flag-valued kinds are compared by presence only."""
    differs = []
    if key[0] in LOOP_CLASSES:
        py_loop, rs_loop = any(r.loop for r in py), any(r.loop for r in rs)
        if py_loop != rs_loop:
            out["loop_flag_differs"] += 1
            differs.append(("loop", py_loop, rs_loop))
    py_timed, rs_timed = [r for r in py if r.timed], [r for r in rs if r.timed]
    if py_timed and rs_timed:
        a, b = worst(py_timed), worst(rs_timed)
        for what, py_value, rs_value in (("spacing", a.spacing, b.spacing),
                                         ("floor", a.floor, b.floor)):
            verdict = order(py_value, rs_value)
            out[what][verdict] += 1
            if verdict != "eq":
                differs.append((what, py_value, rs_value))
    for what, py_value, rs_value in differs:
        keep(out["key_disagreements"], [*key, what, py_value, rs_value])


# ---------------------------------------------------------------------------------------------------
# Control fields (Measure 2)

def opcode_root(text):
    """The opcode without its guard and modifiers: "@P0 IMAD.WIDE R2, ..." -> "IMAD"."""
    parts = text.split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].rstrip(";").split(".")[0] if parts else ""


def padding_rows(texts):
    """The length of the trailing run of NOP rows."""
    n = 0
    while n < len(texts) and opcode_root(texts[len(texts) - 1 - n]) == "NOP":
        n += 1
    return n


def compare_fields(nv_words, py_words, rs_words, padding):
    """Measure 2's per-row counts, body rows and padding rows apart: each control field where both
    sides have words, and per side with words the rows whose bits outside the control word differ
    from NVIDIA's. Words are 128-bit; a side without words is None."""
    from analyze_deps import decode_ctrl
    n = len(nv_words)
    parts = {"body": range(n - padding), "padding": range(n - padding, n)}
    out = {"noncontrol_changed": {}}
    for side, words in (("py", py_words), ("rs", rs_words)):
        if words is not None:
            out["noncontrol_changed"][side] = {
                part: sum(1 for i in rows if (words[i] ^ nv_words[i]) & NONCONTROL_MASK)
                for part, rows in parts.items()}
    if py_words is not None and rs_words is not None:
        out["fields"] = {part: field_counts(decode_ctrl, nv_words, py_words, rs_words, rows)
                         for part, rows in parts.items()}
    return out


#: each control field field_counts compares, with its verdicts: the shape of every part Measure 2 writes, which the
#: summary requires of a stored row
FIELD_VERDICTS = {"stall": ("eq", "rs_lower", "rs_higher"),
                  "stall_sum": ("nv", "py", "rs"),
                  "yield": ("eq", "py1_rs0", "py0_rs1"),
                  "wbar": ("eq", "py_only", "rs_only", "same_index"),
                  "rbar": ("eq", "py_only", "rs_only", "same_index"),
                  "wait": ("eq", "rs_lower", "rs_higher"),
                  "reuse": ("eq", "py_only", "rs_only")}


def field_counts(decode_ctrl, nv_words, py_words, rs_words, rows):
    """Each control field of ``rows`` compared, Python against Rust, decoded by one decode_ctrl:
    (stall, yield, wbar, rbar, wait, reuse) raw, so yield 1 means keep issuing and a barrier 7 none."""
    c = {"rows": len(rows), **{field: dict.fromkeys(verdicts, 0) for field, verdicts in FIELD_VERDICTS.items()}}
    for i in rows:
        nv = decode_ctrl(nv_words[i] >> 64)
        py_stall, py_yield, py_wbar, py_rbar, py_wait, py_reuse = decode_ctrl(py_words[i] >> 64)
        rs_stall, rs_yield, rs_wbar, rs_rbar, rs_wait, rs_reuse = decode_ctrl(rs_words[i] >> 64)
        c["stall"][order(py_stall, rs_stall)] += 1
        c["stall_sum"]["nv"] += nv[0]
        c["stall_sum"]["py"] += py_stall
        c["stall_sum"]["rs"] += rs_stall
        c["yield"]["eq" if py_yield == rs_yield else "py1_rs0" if py_yield else "py0_rs1"] += 1
        for field, py_bar, rs_bar in (("wbar", py_wbar, rs_wbar), ("rbar", py_rbar, rs_rbar)):
            py_set, rs_set = py_bar != ctrl.BARRIER_NONE, rs_bar != ctrl.BARRIER_NONE
            c[field]["eq" if py_set == rs_set else "py_only" if py_set else "rs_only"] += 1
            c[field]["same_index"] += py_set and rs_set and py_bar == rs_bar
        c["wait"][order(bin(py_wait).count("1"), bin(rs_wait).count("1"))] += 1
        if py_reuse == rs_reuse:
            c["reuse"]["eq"] += 1
        c["reuse"]["py_only"] += bool(py_reuse & ~rs_reuse)
        c["reuse"]["rs_only"] += bool(rs_reuse & ~py_reuse)
    return c


# ---------------------------------------------------------------------------------------------------
# The corpus

def parse_draw(spec):
    """"300" -> (300, 0, None); "300:0:150" -> (300, 0, 150), the slice [0:150] of the 300-kernel draw."""
    n, lo, hi = (spec.split(":") + [None, None])[:3]
    return int(n), int(lo or 0), int(hi) if hi else None


def draw(corpus, arch, n, max_rows, min_rows=0):
    """sweep.py's seeded uniform draw of n kernels of the arch's index with min_rows to max_rows
    instructions, as (id, cubin, function, rows) in draw order, and the size of the pool. A size band
    lets a campaign stratify its draw by kernel size."""
    rows = []
    with open(os.path.join(corpus, "index", arch, "kernels.jsonl")) as f:
        for line in f:
            k = json.loads(line)
            if min_rows <= k["n_sass"] <= max_rows:
                rows.append((k["id"], k["cubin"], k["function"], k["n_sass"]))
    rows.sort()
    return random.Random(f"{SEED}:{arch}").sample(rows, min(n, len(rows))), len(rows)


def load_cubin(corpus, cubin):
    """parse_cubin's (kernels, error) for a corpus cubin, and the cubin's bytes, which Rust reads as
    the ELF. The compact corpus keeps most cubins as .zst."""
    import extract_dataset
    path = os.path.join(corpus, "cubins", cubin)
    if os.path.exists(path):
        with open(path, "rb") as f:
            elf = f.read()
        _, kernels, err = extract_dataset.parse_cubin(path)
        return kernels, err, elf
    elf = subprocess.run(["zstd", "-d", "-q", "-c", path + ".zst"], capture_output=True, check=True,
                         timeout=120).stdout
    with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
        tmp.write(elf)
        tmp.flush()
        _, kernels, err = extract_dataset.parse_cubin(tmp.name)
    return kernels, err, elf


def pick_kernel(kernels, arch, function):
    """(the one kernel of ``kernels`` with this canonical arch and name, None), or (None, why not). Arches
    compare through rsi_core's aliases, as the corpus index files them: an sm_90 cubin is indexed under
    sm_90a. A kernel whose addresses are not 16 * row is refused, so rows are the same index on both sides."""
    want = arches.canonical_arch(arch, alias=True)
    matches = [k for k in kernels
               if k["name"] == function and arches.canonical_arch(k["arch"], alias=True) == want]
    if len(matches) != 1:
        return None, f"{len(matches)} kernels named {function} for {want} in the cubin"
    k = matches[0]
    if any(a != 16 * i for i, a in enumerate(k["addrs"])):
        return None, "the kernel's addresses are not 16 * row"
    return k, None


class Inputs(NamedTuple):
    """One kernel as both sides read it. Rust reads only the words and the ELF, never the texts."""
    arch: str
    preset: str
    texts: list     # the texts with hidden descriptors named, as the Python scheduler reads them
    his: list       # NVIDIA's high words
    los: list
    addrs: list
    words: list     # NVIDIA's 128-bit words, lo | hi << 64
    elf: bytes
    padding: int


def kernel_inputs(k, arch, preset, elf):
    """(Inputs, None) for a picked kernel, or (None, why not)."""
    from regflow.program import kernel_encodings, name_hidden_desc
    encodings = kernel_encodings(k)
    if encodings is None:
        return None, "the kernel's los and his do not match its texts"
    texts = name_hidden_desc(k["arch"], k["texts"], encodings)
    return Inputs(arch=arch, preset=preset, texts=texts, his=[hi for _, hi in encodings],
                  los=[lo for lo, _ in encodings], addrs=list(k["addrs"]),
                  words=[lo | hi << 64 for lo, hi in encodings], elf=elf,
                  padding=padding_rows(texts)), None


# ---------------------------------------------------------------------------------------------------
# The measures

def refusal_text(e):
    return f"{type(e).__name__}: {e}"[:600]


def python_check(sched, inputs, his):
    """(Python's records on the high words ``his``, None), or (None, its refusal)."""
    import contract_guard
    import sass_rw
    from sass_sched import loader
    try:
        surface = sched.hazard_surface(inputs.texts, his, inputs.addrs)
        barriers = sched.verify_barriers(inputs.texts, his, inputs.addrs)
    except (sass_rw.GuessedRWError, contract_guard.ContractUnavailable, loader.Unavailable) as e:
        return None, refusal_text(e)
    return python_records(surface, barriers), None


def provenance_name(provenance):
    """A VerifyReport's CFG provenance: "WordsOnly", or the key of {"AuthenticatedElf": {...}}."""
    return provenance if isinstance(provenance, str) else next(iter(provenance))


def rust_check(inputs, words):
    """(Rust's records on the 128-bit ``words``, its CFG provenance, None), or (None, None, its refusal):
    a call that returned rc -1 or -2, or a context that did not load."""
    import sched_rs_bridge as bridge
    try:
        report = bridge.verify(inputs.arch, words, inputs.preset, elf=inputs.elf)
    except RuntimeError as e:
        return None, None, refusal_text(e)
    return rust_records(report["hazards"]), provenance_name(report["provenance"]), None


def check_both(sched, inputs, his, words):
    """Measure 1's comparison on one set of words: Python checks ``his``, Rust ``words``."""
    py, py_refusal = python_check(sched, inputs, his)
    rs, rs_provenance, rs_refusal = rust_check(inputs, words)
    out = {}
    if py_refusal:
        out["py_refusal"] = py_refusal
    if rs_refusal:
        out["rs_refusal"] = rs_refusal
    else:
        out["rs_provenance"] = rs_provenance
    if py is not None and rs is not None:
        out.update(compare(py, rs))
    return out


def python_schedule(sched, inputs):
    """(status, Python's scheduled high words or None, its counts). Its words exist whenever it
    scheduled and the arch's edits are not suspended, hazards or not."""
    counts = {}
    try:
        ks = sched.schedule_kernel(inputs.texts, inputs.his, inputs.addrs, want_yield=True,
                                   want_barriers=True, compiled_own=False)
        counts = {"py_hazards": Counter(h.kind for h in ks.hazards),
                  "py_barrier_hazards": Counter(f"{h.rule} {h.kind}" for h in ks.barrier_hazards),
                  "py_infeasible": len(ks.infeasibilities),
                  "py_barrier_cflow": getattr(ks, "barrier_cflow", None)}
        his = None if ks.edit_refusal else ks.packed_his(inputs.his, allow_hazards=True)
    except SuspendedEditError:
        return "suspended", None, counts
    except Exception as e:  # a refusal to schedule is a result
        return f"refused: {type(e).__name__}", None, {**counts, "py_detail": refusal_text(e)}
    if his is None:
        return "suspended", None, counts
    if ks.hazards or ks.barrier_hazards or ks.infeasibilities:
        return "refused: hazards", his, counts
    # schedule_kernel re-checks the floors of its schedule only in conservative mode (verify=None)
    return ("accepted" if sched.mode == "conservative" else "unverified"), his, counts


def rust_schedule(inputs):
    """(status, Rust's scheduled 128-bit words or None, its counts). Its words exist only when it
    accepted with the rows given."""
    import sched_rs_bridge as bridge
    try:
        r = bridge.schedule(inputs.arch, inputs.words, inputs.preset, elf=inputs.elf)
    except SuspendedEditError:
        return "suspended", None, {}
    except RuntimeError as e:
        return f"refused: {type(e).__name__}", None, {"rs_call_error": refusal_text(e)}
    hazards = Counter(h["kind"] for h in r["hazards"])
    counts = {"rs_hazards": hazards, "rs_infeasible": len(r["infeasibilities"]),
              "solver_rounds": r["stats"]["solver_rounds"],
              "rs_refused_opaque_only": (r["status"] == "Refused" and set(hazards) == {"OpaqueIndirectBranch"}
                                         and not r["infeasibilities"])}
    status = r["status"].lower()
    if status == "accepted" and r["words"] is None:
        status = "accepted, row count changed"
    return status, r["words"], counts


def measure_schedule(sched, inputs, scheduled):
    """Measure 2. ``scheduled`` gets each side's words for Measure 3: "py" (128-bit), "py_his" and "rs"."""
    t0, c0 = time.time(), time.process_time()
    py_status, py_his, py_counts = python_schedule(sched, inputs)
    py_seconds, py_cpu = round(time.time() - t0, 2), round(time.process_time() - c0, 2)
    py_words = None if py_his is None else [lo | hi << 64 for lo, hi in zip(inputs.los, py_his)]
    scheduled.update(py=py_words, py_his=py_his)
    t0, c0 = time.time(), time.process_time()
    rs_status, rs_words, rs_counts = rust_schedule(inputs)
    rs_seconds, rs_cpu = round(time.time() - t0, 2), round(time.process_time() - c0, 2)
    scheduled.update(rs=rs_words)
    out = {"py_status": py_status, "rs_status": rs_status, "py_seconds": py_seconds,
           "rs_seconds": rs_seconds, "py_cpu": py_cpu, "rs_cpu": rs_cpu, **py_counts, **rs_counts}
    out.update(compare_fields(inputs.words, py_words, rs_words, inputs.padding))
    if py_words is not None and rs_words is not None:
        out["words_equal"] = py_words == rs_words
    return out


# ---------------------------------------------------------------------------------------------------
# The harness

class Timeout(BaseException):
    """A measure's time limit. A BaseException, so the ``except Exception`` that records a scheduler's
    refusal never swallows it."""


def raise_timeout(_signum, _frame):
    raise Timeout()


def timed(measure):
    """``measure()``'s dict with its seconds, or its error, under MEASURE_SECONDS. A ctypes call cannot
    be interrupted, so a hung Rust call ends only at the leg's limit, as a "killed" row."""
    t0 = time.time()
    signal.alarm(MEASURE_SECONDS)
    try:
        out = measure()
    except Timeout:
        out = {"error": f"timeout after {MEASURE_SECONDS} s"}
    except Exception as e:
        out = {"error": refusal_text(e)}
    finally:
        signal.alarm(0)
    out["seconds"] = round(time.time() - t0, 2)
    return out


def save_current(current, row, running):
    """The row so far and the step it is on, for the next run to write if this one is killed."""
    with open(current, "w") as f:
        json.dump({**row, "running": running}, f)


def out_rows(out):
    """The rows OUT holds."""
    if not os.path.exists(out):
        return []
    with open(out) as f:
        return [json.loads(line) for line in f]


def kernel_key(row):
    """A kernel's measure: the same kernel under another arch, preset or build is another one."""
    return row["id"], row.get("arch"), row.get("preset"), row.get("build")


def killed_row(out, rows):
    """The kernel a killed run was on (OUT.current) as a killed row, or None when there is none or ``rows``,
    the rows OUT holds, already hold it."""
    current = out + ".current"
    if not os.path.exists(current):
        return None
    with open(current) as f:
        row = json.load(f)
    if kernel_key(row) in {kernel_key(r) for r in rows}:
        return None
    running = row.pop("running", "?")
    row["error"] = f"killed during {running}: over the unit's memory cap or the leg's time"
    return row


def commit_of(tree, named, loaded=(), outside=()):
    """tree_state's commit, refusing the run when the tree is not clean."""
    head, why = tree_state(tree, named, loaded, outside)
    if why:
        sys.exit(f"sched_rs_parity: a parity verdict needs a committed build, and {'; '.join(why)}")
    return head


def tree_state(tree, named, loaded=(), outside=(), venv=sys.prefix):
    """The HEAD commit of the git work tree holding ``tree``, and why it does not name the code that runs, so
    Python's code and the tables the bridge hands Rust (law.json, silicon_rules.json, contract_positions.json, the
    schemas) are the commit's. The tree must hold no change git sees: no edit, no untracked file (whatever
    status.showUntrackedFiles says), and no file git is told to assume unchanged or to skip. It must track the
    file of every module in ``named``, and of every module in ``loaded`` whose file lies in the tree but outside
    the venv, which catches a module git ignores. The paths in ``outside`` (the run's OUT files) must lie outside
    it, since writing them changes the tree."""
    def git(*args):
        got = subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True)
        if got.returncode != 0:
            sys.exit(f"sched_rs_parity: git {' '.join(args)} failed in {tree}: {got.stderr.strip()}")
        return got.stdout
    top = os.path.realpath(git("rev-parse", "--show-toplevel").strip())
    venv = os.path.realpath(venv)
    tracked = {os.path.join(top, p) for p in git("ls-files", "-z", "--full-name", ":/").split("\0") if p}
    files = {m.__name__: os.path.realpath(m.__file__) for m in named}
    files.update((m.__name__, os.path.realpath(m.__file__)) for m in loaded
                 if getattr(m, "__file__", None) and lies_in(top, m.__file__) and not lies_in(venv, m.__file__))
    untracked = sorted(name for name, path in files.items() if path not in tracked)
    changed = git("status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none").strip()
    hidden = [line[2:] for line in git("ls-files", "-v", ":/").splitlines() if line[:1].islower() or line[:1] == "S"]
    inside = [path for path in outside if lies_in(top, path)]
    why = [f"{tree} has changes git sees"] * bool(changed)
    why += [f"modules its commit does not track: {', '.join(untracked)}"] * bool(untracked)
    why += [f"files git is told to assume unchanged or to skip: {', '.join(hidden[:5])}"] * bool(hidden)
    why += [f"OUT files inside it: {', '.join(inside)}"] * bool(inside)
    return git("rev-parse", "HEAD").strip(), why


def lies_in(folder, path):
    return os.path.realpath(path).startswith(folder + os.sep)


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def open_library(bridge, lib, beside):
    """Open a private copy of the Rust library ``lib``, made beside ``beside`` and removed once open, and give its
    sha256: the bytes this process maps, which no later change to ``lib`` can reach."""
    own = f"{beside}.{os.getpid()}.so"
    shutil.copyfile(lib, own)
    try:
        sha = file_sha(own)
        bridge.use_library(own)
    finally:
        os.remove(own)
    return sha


def leg_changed(loader, arch, mode, engine_key, engine, tree, named, outside, commit):
    """What changed since the build was taken, or None: the engine the loader holds for this arch and mode (each
    bridge call asks the loader for it, which builds a new one once the bundle's files change, and in hardware
    mode the key names the timing law's inputs, so a changed law is a new key), or the worktree (its commit, a
    change git sees, or a module loaded since then that the commit does not track)."""
    if loader.key(arch, mode) != engine_key or loader.ENGINES.get(engine_key) is not engine:
        return "the bundle's files or the timing law changed"
    head, why = tree_state(tree, named, list(sys.modules.values()), outside)
    if why or head != commit:
        return f"the worktree changed ({'; '.join(why) or 'its commit is now ' + head})"
    return None


def engine_of(loader, arch, mode, sched):
    """The loader's key and record (sass_sched.loader.ENGINES) of the engine whose Scheduler is ``sched``. The
    record's stamp names the knobs and the bytes of each bundle file the build read (the loader checks the files
    did not change while it built), and the key names the arch, the mode, the bundle and, for hardware mode, the
    timing law's inputs."""
    k = loader.key(arch, mode)
    e = loader.ENGINES.get(k)
    if e is None or e.sched is not sched:
        sys.exit(f"sched_rs_parity: the loader keeps no engine for the {arch} {mode} scheduler it built")
    return k, e


#: build_id's form: the commit, then 16 hex digits of the library's sha256 and of the engine's
BUILD = re.compile(r"[0-9a-f]{40}/[0-9a-f]{16}/[0-9a-f]{16}")


def build_id(commit, lib_sha, engine_key, engine_stamp):
    """The build a row is measured with: the commit (commit_of's), and the first 16 hex digits of the Rust
    library's sha256 and of the Python scheduler's engine (engine_of's key and stamp), so a rebuilt library or
    a re-mined table is another build. The stamp names the bundle files of one arch and mode, so each arch and
    preset has a build of its own."""
    engine = hashlib.sha256(repr((engine_key, engine_stamp)).encode()).hexdigest()[:16]
    return f"{commit}/{lib_sha[:16]}/{engine}"


def resume(out, arch, preset, build):
    """The ids OUT already holds, once the kernel a killed run was on is written there as a killed row,
    so one kernel over the memory cap or the leg's time costs one kernel. OUT holds one arch, preset and build
    (build_id's), because the ids of another's rows would skip this run's kernels, and a rerun on another build
    would keep the old one's verdicts."""
    rows = out_rows(out)
    seen = {r["id"] for r in rows}
    killed = killed_row(out, rows)
    held = rows + ([killed] if killed is not None else [])
    other = sorted({(r.get("arch"), r.get("preset"), r.get("build")) for r in held} - {(arch, preset, build)},
                   key=str)
    if other:
        sys.exit(f"sched_rs_parity: {out} holds rows of {other}: give each arch, preset and build its own OUT")
    if killed is not None:
        with open(out, "a") as f:
            f.write(json.dumps(killed) + "\n")
        seen.add(killed["id"])
    if os.path.exists(out + ".current"):
        os.remove(out + ".current")
    return seen


def read_inputs(corpus, row):
    """(the Inputs of the row's kernel, None), or (None, why not)."""
    kernels, err, elf = load_cubin(corpus, row["cubin"])
    if err:
        return None, f"parse: {err}"[:300]
    k, err = pick_kernel(kernels, row["arch"], row["function"])
    if err:
        return None, err
    return kernel_inputs(k, row["arch"], row["preset"], elf)


def measure_kernel(sched, corpus, row, current):
    """Fill ``row`` with the kernel's three measures, or with the error that kept it from them."""
    save_current(current, row, "inputs")
    try:
        inputs, err = read_inputs(corpus, row)
    except Exception as e:
        inputs, err = None, "inputs: " + refusal_text(e)
    if err:
        row["error"] = err
        return
    row["padding"] = inputs.padding
    save_current(current, row, "m1")
    row["m1"] = timed(lambda: check_both(sched, inputs, inputs.his, inputs.words))
    scheduled = {}
    save_current(current, row, "m2")
    row["m2"] = timed(lambda: measure_schedule(sched, inputs, scheduled))
    row["m3"] = {}
    if scheduled.get("py") is not None:
        save_current(current, row, "m3 on_py")
        row["m3"]["on_py"] = timed(lambda: check_both(sched, inputs, scheduled["py_his"], scheduled["py"]))
    if scheduled.get("rs") is not None:
        save_current(current, row, "m3 on_rs")
        rs_his = [w >> 64 for w in scheduled["rs"]]
        row["m3"]["on_rs"] = timed(lambda: check_both(sched, inputs, rs_his, scheduled["rs"]))


def refuse_switches(tool):
    """Exit unless Python's side is Python's own scheduler doing the work Rust does. The loader returns Python
    under SASS_SCHED_RS=1 too, but a direct Scheduler and fill_cubin would take Rust, so an unset switch, which
    means 1, is set to 0 here and any other value is refused; a reference-free Python ignores the input's
    control words, which Rust reads."""
    if not os.environ.get("SASS_SCHED_RS", "").strip():
        os.environ["SASS_SCHED_RS"] = "0"
    for name in ("SASS_SCHED_RS", "SASS_SCHED_REFERENCE_FREE"):
        if os.environ.get(name, "0") != "0":
            sys.exit(f"{tool}: {name} must be unset or 0, so Python's side is Python's own scheduler "
                     "reading the input's control words, as Rust does")


def run(args):
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("sched_rs_parity: run with PYTHONHASHSEED=0, as the scheduler's tables need")
    refuse_switches("sched_rs_parity")
    preset = sched_presets.parse(args.preset)
    if preset.spelling not in PRESETS:
        sys.exit(f"sched_rs_parity: {args.preset!r} is not one of the Rust scheduler's presets {PRESETS}")
    arch = arches.canonical_arch(args.arch)
    if arch is None:
        sys.exit(f"sched_rs_parity: {args.arch!r} is not an arch")
    here = os.path.dirname(os.path.abspath(__file__))
    outside = [args.out, args.out + ".current"]
    # before the schedulers' code is imported, so a commit that moves while it loads is seen below
    start = commit_of(here, [sys.modules[__name__], arches], list(sys.modules.values()), outside)
    os.environ["SASS_SCHED_DATA"] = os.path.abspath(args.bundle)   # before sass_sched is imported
    # Python's own walks, the reference the native ones port: a native library is a build outside the commit
    os.environ["SASS_NATIVE_WALK"] = os.environ["VB_NATIVE_WALK"] = "0"
    import sched_rs_bridge as bridge
    from sass_sched import loader
    lib_sha = open_library(bridge, args.lib, args.out)
    t0 = time.time()
    # the very Scheduler the bridge exports its tables from, so both sides run on one table set
    sched = loader.load(arch, preset.engine)
    if sched.reference_free is not False:
        sys.exit("sched_rs_parity: the Python scheduler is reference-free, and Rust is not")
    print(f"scheduler built in {time.time() - t0:.1f} s", flush=True)
    engine_key, engine = engine_of(loader, arch, preset.engine, sched)
    # after the build, so the modules it imported are checked too
    named = [sys.modules[__name__], bridge, loader, arches]
    commit = commit_of(here, named, list(sys.modules.values()), outside)
    if commit != start:
        sys.exit(f"sched_rs_parity: the worktree moved from {start} to {commit} while the scheduler was built")
    build = build_id(commit, lib_sha, engine_key, engine.stamp)

    n, lo, hi = parse_draw(args.draw)
    picked, pool = draw(args.corpus, arch, n, args.max_rows, args.min_rows)
    picked = picked[lo:hi]
    print(f"sched_rs_parity {arch} {preset.spelling}: {len(picked)} of {pool} kernels, seed {SEED}, "
          f"bundle {os.environ['SASS_SCHED_DATA']}, library {os.path.abspath(args.lib)}, build {build}", flush=True)
    signal.signal(signal.SIGALRM, raise_timeout)
    seen = resume(args.out, arch, preset.spelling, build)
    current = args.out + ".current"
    done, t0 = 0, time.time()
    with open(args.out, "a") as f:
        # in the draw's order, so a leg that runs out of time still holds a uniform sample
        for kid, cubin, function, rows in picked:
            if kid in seen:
                continue
            row = {"id": kid, "arch": arch, "preset": preset.spelling, "cubin": cubin,
                   "function": function, "rows": rows, "build": build}
            measure_kernel(sched, args.corpus, row, current)
            changed = leg_changed(loader, arch, preset.engine, engine_key, engine, here, named, outside, commit)
            if changed:
                sys.exit(f"sched_rs_parity: {changed} during the leg, so {kid} is not written (its .current "
                         "stays, as a killed kernel); a rerun on what changed is another build, which needs an OUT "
                         "of its own")
            f.write(json.dumps(row) + "\n")
            f.flush()
            seen.add(kid)   # an id the index lists twice is measured once
            done += 1
            if done % 25 == 0:
                print(f"{done} kernels, {time.time() - t0:.0f} s", flush=True)
    if os.path.exists(current):
        os.remove(current)
    print(f"END {done} kernels in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------
# The summary

#: the counts that must all be zero for clean parity. A kernel that was not compared is no evidence of parity,
#: so a row error, a measure's error or a missing one, a check or scheduler call that failed, or a side whose
#: words an arch's edit suspension held back gates too.
NOT_COMPARED = "kernels not fully compared (an error, a missing measure, a failed check or call, or a suspension)"
RS_SCHED_REFUSED = "m2 rust scheduling refusals (no on_rs)"
#: each comparison of both sides' checks on one set of words: NVIDIA's, Python's scheduled ones, Rust's
COMPARISONS = (("m1", "m1"), ("m3 on python's words", "on_py"), ("m3 on rust's words", "on_rs"))
COMPARISON_GATES = ("python only", "rust only", "spacing differs", "floor differs", "loop flag differs",
                    "unpaired python", "unpaired rust")
#: Python's statuses that come with scheduled words, which Measure 3 checks
PY_WORDS = ("accepted", "unverified", "refused: hazards")
#: the kernels whose schedule quality Rust loses: both sides accepted, and Rust's static issue cycles (the body's
#: stall sum) are above Python's. Rust must be the same or better on every kernel, so one such kernel gates.
RS_MORE_CYCLES = "m2 kernels where rust's body stall sum is above python's"
GATES = (
    NOT_COMPARED,
    "rust call errors",
    "noncontrol changed, python",
    "noncontrol changed, rust",
    *(f"{name} {what}" for name, _ in COMPARISONS for what in COMPARISON_GATES),
    "m1 rust provenance not AuthenticatedElf",
    "m2 python accepted, rust refused (opaque branch only)",
    "m2 python accepted, rust refused (other)",
    "m2 rust accepted, python did not",
    "m2 conservative body stall rs_lower",
    RS_MORE_CYCLES,
    "m3 rust hazards on accepted python schedules",
    "m3 python hazards on accepted rust schedules",
)


def summarize(rows):
    """{(arch, preset): (gate, beside)}: the gate's counts, each of which must be zero for clean parity,
    and the numbers reported beside it (errors, refusals, field differences, unpaired kinds, statuses
    and stall sums)."""
    out = {}
    for row in rows:
        gate, beside = out.setdefault((row["arch"], row["preset"]), (Counter({g: 0 for g in GATES}), Counter()))
        add_row(gate, beside, row)
    return out


def _is_nonneg_int(v):
    return type(v) is int and v >= 0


def _is_nonneg_int_dict(d):
    return isinstance(d, dict) and all(_is_nonneg_int(v) for v in d.values())


def _valid_noncontrol(d):
    """One side's noncontrol counts as compare_fields writes them: both parts, each a count."""
    return isinstance(d, dict) and set(d) == {"body", "padding"} and _is_nonneg_int_dict(d)


def _valid_verdict(d):
    return isinstance(d, dict) and all(_is_nonneg_int(d.get(k)) for k in ("eq", "rs_lower", "rs_higher"))


def _valid_fields(fields):
    """Measure 2's control fields as compare_fields writes them: the body and the padding part, each with its row
    count and every field's verdicts, each a count."""
    return (isinstance(fields, dict) and set(fields) == {"body", "padding"}
            and all(isinstance(part, dict) and set(part) == {"rows", *FIELD_VERDICTS}
                    and _is_nonneg_int(part["rows"])
                    and all(isinstance(part[field], dict) and set(part[field]) == set(verdicts)
                            and _is_nonneg_int_dict(part[field])
                            for field, verdicts in FIELD_VERDICTS.items())
                    for part in fields.values()))


#: what compare writes for no records, so a stored comparison is checked against its writer's own keys
EMPTY_COMPARISON = compare([], [])


def _is_counter(d):
    """One of compare's Counters as JSON keeps it: each key counted at least once."""
    return isinstance(d, dict) and all(type(v) is int and v > 0 for v in d.values())


def _record_sides(rows, *, unpaired):
    """How many of ``rows`` each side holds, or None unless each row is a record as ``as_row`` writes it (its nine
    fields), unpaired in unpaired_records and paired in disagreements."""
    if not (isinstance(rows, list)
            and all(isinstance(r, list) and len(r) == 9 and r[0] in ("py", "rs") and isinstance(r[1], str)
                    and (r[1] == UNPAIRED) == unpaired for r in rows)):
        return None
    return Counter(r[0] for r in rows)


def _valid_key_disagreements(rows):
    """compare_key's rows: the key's three fields, what differs, and each side's value."""
    return isinstance(rows, list) and all(isinstance(r, list) and len(r) == 6 and isinstance(r[0], str)
                                          and r[3] in ("loop", "spacing", "floor") for r in rows)


def _valid_comparison(leg, *, require_provenance=False):
    """One comparison as check_both and timed write it: compare's keys, with Rust's provenance and the seconds
    beside them, each map with compare's keys, each record in its shape, and only counts compare can produce.
    Anything else is a malformed stored row, which is never compared."""
    if not (isinstance(leg, dict)
            and set(EMPTY_COMPARISON) <= set(leg) <= {*EMPTY_COMPARISON, "rs_provenance", "seconds"}
            and all(_is_nonneg_int(leg[name]) for name in ("py_n", "rs_n", "loop_flag_differs"))
            and all(_is_counter(leg[name]) for name in ("agreed", "py_only", "rs_only"))
            and all(isinstance(leg[what], dict) and set(leg[what]) == set(EMPTY_COMPARISON[what])
                    and _valid_verdict(leg[what]) for what in ("spacing", "floor"))
            and isinstance(leg["unpaired"], dict) and set(leg["unpaired"]) == set(EMPTY_COMPARISON["unpaired"])
            and all(_is_counter(counts) for counts in leg["unpaired"].values())
            and _valid_key_disagreements(leg["key_disagreements"])):
        return False
    paired_rows = _record_sides(leg["disagreements"], unpaired=False)
    unpaired_rows = _record_sides(leg["unpaired_records"], unpaired=True)
    if paired_rows is None or unpaired_rows is None:
        return False
    # Each side's records are its unpaired ones and those of its keys. A key both sides hold takes at least one
    # record of each, and a key one side holds alone at least one of that side's, so ``rest`` bounds the records
    # on keys a side holds alone.
    agreed = sum(leg["agreed"].values())
    unpaired = {side: sum(leg["unpaired"][side].values()) for side in ("py", "rs")}
    alone = {"py": sum(leg["py_only"].values()), "rs": sum(leg["rs_only"].values())}
    rest = {"py": leg["py_n"] - unpaired["py"] - agreed, "rs": leg["rs_n"] - unpaired["rs"] - agreed}
    # A timed key gets one spacing and one floor verdict, and each loop, spacing or floor difference one row.
    timed = sum(leg["spacing"].values())
    differs = leg["loop_flag_differs"] + sum(leg[what]["rs_lower"] + leg[what]["rs_higher"]
                                             for what in ("spacing", "floor"))
    return (all(alone[side] <= rest[side] for side in ("py", "rs"))
            and timed == sum(leg["floor"].values()) <= agreed and leg["loop_flag_differs"] <= agreed
            # each list keeps the first KEEP records behind its counts
            and len(leg["unpaired_records"]) == min(KEEP, sum(unpaired.values()))
            and all(unpaired_rows[side] <= unpaired[side] for side in ("py", "rs"))
            and len(leg["key_disagreements"]) == min(KEEP, differs)
            and min(KEEP, sum(alone.values())) <= len(leg["disagreements"]) <= KEEP
            and all(paired_rows[side] <= (rest[side] if alone[side] else 0) for side in ("py", "rs"))
            and (not require_provenance or isinstance(leg.get("rs_provenance"), str)))


def add_row(gate, beside, row):
    beside["kernels"] += 1
    if "error" in row:
        beside["kernel errors (parse, inputs, killed)"] += 1
        gate[NOT_COMPARED] += 1
        return
    raw_m1, raw_m2, raw_m3 = row.get("m1"), row.get("m2"), row.get("m3")
    m2 = raw_m2 if isinstance(raw_m2, dict) else {}
    m3 = raw_m3 if isinstance(raw_m3, dict) else {}
    py_status, rs_status = m2.get("py_status"), m2.get("rs_status")
    # Rust accepted, words or not: "accepted, row count changed" has none, and "suspended" is an acceptance whose
    # changed control words the arch's edit suspension held back, so neither has an on_rs and each gates
    rs_accepted = isinstance(rs_status, str) and (rs_status.startswith("accepted") or rs_status == "suspended")
    # the measures the statuses call for: m1 and m2 always, m3 on each side's words where it has some
    wanted_m3 = ["on_py"] * (py_status in PY_WORDS) + ["on_rs"] * rs_accepted
    legs = {"m1": raw_m1, "m2": raw_m2, "on_py": m3.get("on_py"), "on_rs": m3.get("on_rs")}
    failed = ("error", "py_refusal", "rs_refusal", "rs_call_error", "py_detail")
    noncontrol = m2.get("noncontrol_changed")
    py_noncontrol_ok = isinstance(noncontrol, dict) and _valid_noncontrol(noncontrol.get("py"))
    # where both sides have words: every control field of both parts, and Rust's noncontrol counts
    m2_has_fields = (_valid_fields(m2.get("fields"))
                     and py_noncontrol_ok
                     and _valid_noncontrol(noncontrol.get("rs")))

    # a suspended side's words were never checked, and malformed/empty stored legs are never counted as clean
    not_compared = (not (isinstance(raw_m1, dict) and isinstance(raw_m2, dict) and isinstance(raw_m3, dict))
                    or "suspended" in (py_status, rs_status)
                    or py_status not in PY_WORDS
                    or rs_status not in ("accepted", "refused")
                    or not _valid_comparison(legs["m1"], require_provenance=True)
                    or any(not _valid_comparison(legs[name]) for name in wanted_m3)
                    or (py_status in PY_WORDS and not py_noncontrol_ok)
                    or (py_status in PY_WORDS and rs_status == "accepted" and not m2_has_fields)
                    or any(key in leg for leg in legs.values() if isinstance(leg, dict) for key in failed))
    gate[NOT_COMPARED] += not_compared
    rs_sched_refused = (not not_compared) and isinstance(rs_status, str) and (not rs_accepted)
    beside[RS_SCHED_REFUSED] += rs_sched_refused
    legs = {name: leg if isinstance(leg, dict) else {} for name, leg in legs.items()}
    # Python accepted: its conservative schedule, or an unverified one (another engine's) its own check finds clean
    py_accepted = py_status == "accepted" or (py_status == "unverified" and legs["on_py"].get("py_n") == 0)
    for name, leg in legs.items():
        beside[f"{name} errors"] += "error" in leg
    beside["python schedule errors"] += "py_detail" in m2
    for name in ("m1", "on_py", "on_rs"):
        gate["rust call errors"] += "rs_refusal" in legs[name]
        beside["python check refusals"] += "py_refusal" in legs[name]
    gate["rust call errors"] += "rs_call_error" in m2

    for name, key in COMPARISONS:
        add_comparison(gate, beside, name, legs[key])
    m1 = legs["m1"]
    gate["m1 rust provenance not AuthenticatedElf"] += m1.get("rs_provenance", "AuthenticatedElf") != "AuthenticatedElf"

    noncontrol = m2.get("noncontrol_changed")
    if isinstance(noncontrol, dict):
        if _is_nonneg_int_dict(noncontrol.get("py")):
            gate["noncontrol changed, python"] += sum(noncontrol["py"].values())
        if _is_nonneg_int_dict(noncontrol.get("rs")):
            gate["noncontrol changed, rust"] += sum(noncontrol["rs"].values())
    if py_status is not None:
        beside[f"m2 status python {py_status}, rust {rs_status}"] += 1
    py_cflow = m2.get("py_barrier_cflow")
    if py_cflow is not None:
        beside[f"m2 python barrier_cflow {py_cflow}"] += 1
    if py_accepted and rs_status is not None and not rs_accepted:
        opaque = m2.get("rs_refused_opaque_only")
        gate[f"m2 python accepted, rust refused ({'opaque branch only' if opaque else 'other'})"] += 1
    # Rust accepting where Python refused, or never got as far as a schedule, is the one disagreement the
    # switch-on must never carry
    if rs_accepted and py_status not in ("accepted", "unverified"):
        gate["m2 rust accepted, python did not"] += 1
    fields_map = m2.get("fields")
    if isinstance(fields_map, dict):
        if row.get("preset") in ("conservative", "conservative_edits") and py_accepted and rs_accepted:
            stall_d = fields_map.get("body", {}).get("stall", {}) if isinstance(fields_map.get("body"), dict) else {}
            if isinstance(stall_d, dict) and _is_nonneg_int(stall_d.get("rs_lower")):
                gate["m2 conservative body stall rs_lower"] += stall_d["rs_lower"]
        for part, fields in fields_map.items():
            if not isinstance(fields, dict):
                continue
            for field, verdicts in fields.items():
                if not isinstance(verdicts, dict):
                    continue
                if field == "stall_sum":
                    for side, total in verdicts.items():
                        if _is_nonneg_int(total):
                            beside[f"m2 {part} stall sum {side}"] += total
                elif field != "rows":
                    for verdict, count in verdicts.items():
                        if verdict not in ("eq", "same_index") and _is_nonneg_int(count):
                            beside[f"m2 {part} {field} {verdict}"] += count
    cycles = rust_minus_python_cycles(row)
    if cycles is not None:
        gate[RS_MORE_CYCLES] += cycles > 0
        beside["m2 kernels where rust's body stall sum is below python's"] += cycles < 0
        beside["m2 kernels where both body stall sums are equal"] += cycles == 0
    if py_accepted and rs_status == "accepted":
        if isinstance(m2.get("words_equal"), bool):
            beside[f"m2 both accepted, words {'byte-equal' if m2['words_equal'] else 'differ'}"] += 1
    for side in ("py", "rs"):
        for what in ("seconds", "cpu"):
            if isinstance(m2.get(f"{side}_{what}"), (int, float)):
                beside[f"m2 {side} schedule {what} (centiseconds)"] += round(100 * m2[f"{side}_{what}"])

    if py_status == "accepted" and _is_nonneg_int(legs["on_py"].get("rs_n")):
        gate["m3 rust hazards on accepted python schedules"] += legs["on_py"]["rs_n"]
    if _is_nonneg_int(legs["on_rs"].get("py_n")):
        gate["m3 python hazards on accepted rust schedules"] += legs["on_rs"]["py_n"]


def rust_minus_python_cycles(row):
    """Rust's body stall sum minus Python's for one kernel both sides accepted (add_row's py_accepted, and Rust
    accepted with words), from Measure 2's fields, or None when they did not both accept or the row holds no
    valid fields."""
    m2, m3 = row.get("m2"), row.get("m3")
    if not (isinstance(m2, dict) and isinstance(m3, dict) and m2.get("rs_status") == "accepted"):
        return None
    on_py = m3.get("on_py") if isinstance(m3.get("on_py"), dict) else {}
    if not (m2.get("py_status") == "accepted" or (m2.get("py_status") == "unverified" and on_py.get("py_n") == 0)):
        return None
    fields = m2.get("fields")
    if not _valid_fields(fields):
        return None
    sums = fields["body"]["stall_sum"]
    return sums["rs"] - sums["py"]


def add_comparison(gate, beside, name, leg):
    """The gate's counts of one comparison of both sides' checks on one set of words (``compare``'s
    counts), with each unpaired kind beside them."""
    if _is_nonneg_int_dict(leg.get("py_only")):
        gate[f"{name} python only"] += sum(leg["py_only"].values())
    if _is_nonneg_int_dict(leg.get("rs_only")):
        gate[f"{name} rust only"] += sum(leg["rs_only"].values())
    for what in ("spacing", "floor"):
        verdicts = leg.get(what)
        if _valid_verdict(verdicts):
            gate[f"{name} {what} differs"] += verdicts["rs_lower"] + verdicts["rs_higher"]
    if _is_nonneg_int(leg.get("loop_flag_differs")):
        gate[f"{name} loop flag differs"] += leg["loop_flag_differs"]
    unpaired = leg.get("unpaired")
    if isinstance(unpaired, dict):
        for side, counts in unpaired.items():
            if _is_nonneg_int_dict(counts):
                gate[f"{name} unpaired {'python' if side == 'py' else 'rust'}"] += sum(counts.values())
                for kind, count in counts.items():
                    beside[f"{name} unpaired {side} {kind}"] += count


def is_clean(gate):
    return not any(gate.values())


def print_summary(paths):
    """Each arch and preset's gate and the numbers beside it, from the OUT files ``paths``, with the kernel a
    killed run was on (OUT.current) counted as killed, so a summary never misses it. A path that names no
    file, a file that holds no kernel, a kernel given twice, a build not of build_id's form, an arch and preset
    of more than one build, or builds of more than one commit and library is refused, so the verdict covers
    every leg once and one build of each arch and preset.
    True when every arch and preset is clean."""
    missing = [path for path in paths if not os.path.exists(path)]
    if not paths or missing:
        sys.exit(f"sched_rs_parity: summary needs OUT files, and these do not exist: {missing}")
    rows, empty = [], []
    for path in paths:
        held = out_rows(path)
        killed = killed_row(path, held)
        held += [killed] if killed is not None else []
        if not held:
            empty.append(path)
        rows += held
    if empty:
        sys.exit(f"sched_rs_parity: these OUT files hold no kernel: {empty}")
    keys = Counter(kernel_key(r) for r in rows)
    twice = sorted((k for k, n in keys.items() if n > 1), key=str)
    if twice:
        sys.exit(f"sched_rs_parity: these kernels are in the OUT files more than once: {twice[:5]}")
    # one verdict over every arch and preset holds only for one commit and library, and for one engine of each
    # arch and preset, whose stamp names that arch's own bundle files
    builds = {}
    for r in rows:
        builds.setdefault((r["arch"], r["preset"]), set()).add(r.get("build"))
    every = {b for held in builds.values() for b in held}
    odd = sorted((b for b in every if not isinstance(b, str) or not BUILD.fullmatch(b)), key=str)
    if odd:
        sys.exit(f"sched_rs_parity: every kernel must be measured with one build of build_id's form, and these OUT "
                 f"files hold {odd[:5]}")
    several = {k: sorted(held) for k, held in builds.items() if len(held) > 1}
    heads = sorted({b.rsplit("/", 1)[0] for b in every})
    if several or len(heads) != 1:
        sys.exit("sched_rs_parity: every kernel must be measured with one build of each arch and preset, and one "
                 f"commit and library, and these OUT files hold {several or heads}")
    print(f"commit and library {heads[0]}")
    totals = summarize(rows)
    verdicts = []
    for (arch, preset), (gate, beside) in sorted(totals.items()):
        rs_refused = beside[RS_SCHED_REFUSED]
        compared = beside["kernels"] - gate[NOT_COMPARED] - rs_refused
        # a leg that compared no kernel's words is no evidence of parity, whatever its gates say
        clean = is_clean(gate) and compared > 0
        verdicts.append(clean)
        extra = f", {rs_refused} rust scheduling refusals" if rs_refused else ""
        print(f"{arch} {preset}: parity {'clean' if clean else 'NOT clean'} "
              f"({compared} of {beside['kernels']} kernels fully compared{extra}), build {min(builds[arch, preset])}")
        for name in GATES:
            print(f"  gate  {name}: {gate[name]}")
        for name in sorted(beside):
            print(f"  info  {name}: {beside[name]}")
        py_sum, rs_sum = beside["m2 body stall sum py"], beside["m2 body stall sum rs"]
        ratio = f"{rs_sum / py_sum:.4f}" if py_sum else "n/a"
        print(f"  info  m2 body stall sum, rust / python: {ratio}")
        worse = sorted(((cycles, r["id"]) for r in rows if (r["arch"], r["preset"]) == (arch, preset)
                        for cycles in [rust_minus_python_cycles(r)] if cycles is not None and cycles > 0),
                       reverse=True)
        if worse:
            print(f"  worst kernels by rust's extra body stall cycles: "
                  f"{', '.join(f'{kid} +{cycles}' for cycles, kid in worse[:20])}")
    return all(verdicts)


def build_index(corpus):
    """Write the corpus index draw() reads, index/<arch>/kernels.jsonl, for every cubin under
    corpus/cubins (a developer's own cubins, copied or linked there): one line per kernel with its id,
    its cubin's path relative to cubins/, its name and its row count."""
    import extract_dataset
    root = os.path.join(corpus, "cubins")
    cubins = sorted(os.path.relpath(os.path.join(d, f), root) for d, _dirs, files in os.walk(root)
                    for f in files if f.endswith(".cubin"))
    by_arch = collections.defaultdict(list)
    for cubin in cubins:
        _, kernels, err = extract_dataset.parse_cubin(os.path.join(root, cubin))
        if err:
            print(f"skipped {cubin}: {err}", file=sys.stderr)
        for k in kernels:
            by_arch[arches.canonical_arch(k["arch"], alias=True)].append((cubin, k["name"], len(k["addrs"])))
    for arch, rows in sorted(by_arch.items()):
        os.makedirs(os.path.join(corpus, "index", arch), exist_ok=True)
        with open(os.path.join(corpus, "index", arch, "kernels.jsonl"), "w") as f:
            for i, (cubin, name, n) in enumerate(rows):
                f.write(json.dumps({"id": i, "cubin": cubin, "function": name, "n_sass": n}) + "\n")
        print(f"{arch}: {len(rows)} kernels")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["summary"]:
        sys.exit(0 if print_summary(argv[1:]) else 1)
    if argv[:1] == ["index"] and len(argv) == 2:
        build_index(argv[1])
        return
    p = argparse.ArgumentParser(description="Parity of the Rust scheduler with the Python one on corpus kernels.")
    p.add_argument("arch")
    p.add_argument("preset", help=", ".join(PRESETS))
    p.add_argument("draw", help="N, or N:LO:HI for the slice [LO:HI] of the same N-kernel draw")
    p.add_argument("out", help="the JSONL output; a rerun resumes it")
    p.add_argument("--corpus", required=True, help="the compact corpus, with index/ and cubins/")
    p.add_argument("--lib", required=True, help="the libsass_sched_rs.so to load")
    p.add_argument("--bundle", required=True, help="the scheduler's bundle, set as SASS_SCHED_DATA")
    p.add_argument("--max-rows", type=int, default=10 ** 9, help="only kernels of at most this many rows")
    p.add_argument("--min-rows", type=int, default=0, help="only kernels of at least this many rows")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
