"""Engine warnings with stable codes: the WARNING_CODES table, its classifier and the
provenance (points, rows, pcs, shard, warps) parsed once from each sentence."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Warnings: free text at many emission sites, keyed here so readers (the UI's grouped panel,
# an agent's caveats) get a stable code, a severity and what to do. ``code_warning`` is the
# one classifier. Severities: "blocks precision" (the numbers may be wrong), "costs cycles"
# (correct but perturbed), "informational" (nothing to fix).
SEVERITY_PRECISION = "blocks precision"

SEVERITY_CYCLES = "costs cycles"

SEVERITY_INFO = "informational"


@dataclass(frozen=True)
class Warning:
    """One engine warning with its stable key. Provenance (``pids``, ``rows``, ``pcs``,
    ``shard``, ``warps``) is parsed once here from the emitter's sentence
    (``parse_provenance``) or handed in, so the UI never parses text. Empty means "not about
    a specific one"."""
    code: str
    text: str
    severity: str
    title: str
    action: str
    pids: tuple = ()
    rows: tuple = ()
    pcs: tuple = ()
    shard: object = None
    warps: tuple = ()
    # Every shard the sentence names; ``shard`` is the first.
    shards: tuple = ()
    # A point named by its address ("FORCED point 0x310", captures before pids were used): the
    # UI joins it to every point at that pc.
    point_pcs: tuple = ()

    def as_json(self) -> dict:
        d = {"code": self.code, "text": self.text,
             "severity": self.severity, "title": self.title,
             "action": self.action,
             # The provenance contract this entry was coded under (else re-coded on read).
             "prov": PROVENANCE_VERSION}
        if self.pids:
            d["pids"] = list(self.pids)
        if self.rows:
            d["rows"] = list(self.rows)
        if self.pcs:
            d["pcs"] = list(self.pcs)
        if self.shard is not None:
            d["shard"] = self.shard
        if len(self.shards) > 1:
            d["shards"] = list(self.shards)
        if self.warps:
            d["warps"] = list(self.warps)
        if self.point_pcs:
            d["point_pcs"] = list(self.point_pcs)
        return d


PROVENANCE_VERSION = 1

# The subjects emit sites name, in their own words:
#   points  "point 4", "point(s) [3, 4]", "points [2, 3]", "pid 7", "3 (#13), 5 (#15)"
#           (driver._group_reasons; "3 (row 12)" stored); "point 0x310" names a point by
#           address -> point_pcs (older captures)
#   rows    "#13" (the pane's #, so row 12), "#52–#55", "rows #26, #35"; stored captures say
#           "row 12", "rows [25, 34]". "patched #N" is a shard listing's row, never one.
#   pcs     "producer #71 (0x460)", "(sb_wait #13, 0xc0)"; never a scheduler note's
#           "#5 (0x10)", where the hex is a wait mask
#   shard   "shard 1", "shard(s) 0, 1"; warps "warp 3", "slot 3", "warps [0, 5]"
# A number must end at a word boundary: "point 0x310" is not point 0.
_PROV_LIST = r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]"

_PROV_RES = {
    "pids": (re.compile(r"\bpoints?\s+(-?\d+(?:\s*,\s*\d+)*)\b(?![xX])"),
             re.compile(r"\bpids?\s+(-?\d+(?:\s*,\s*\d+)*)\b(?![xX])"),
             re.compile(r"\bpoints?(?:\(s\))?\s*" + _PROV_LIST),
             re.compile(r"\bpids?(?:\(s\))?\s*" + _PROV_LIST),
             re.compile(r"\bpoint\(s\)\s+keep[^()]*\(\s*(\d+(?:\s*,\s*\d+)*)\s*\)"),
             re.compile(r"(?<![\w.x])(\d+)\s+\(row\s+\d+\)"),
             re.compile(r"(?<![\w.x#])(\d+)\s+\(#\d+\)")),
    "rows": (re.compile(r"\brows?\s+(\d+)\b(?![xX])"),
             re.compile(r"\brows?\s*" + _PROV_LIST)),
    "pcs": (re.compile(r"\bproducer\s+row\s+\d+\s*\((0x[0-9a-fA-F]+)\)"),
            re.compile(r"\brow\s+\d+,\s*(0x[0-9a-fA-F]+)\)"),
            re.compile(r"\bproducer\s+#\d+\s*\((0x[0-9a-fA-F]+)\)"),
            re.compile(r"(?<![\w&#])#\d+,\s*(0x[0-9a-fA-F]+)\)")),
    "shard": (re.compile(r"\bshards?(?:\(s\))?\s+(\d+(?:\s*,\s*\d+)*)\b(?![xX])"),),
    "warps": (re.compile(r"\b(?:warp|slot)\s+(\d+)\b(?![xX])"),
              re.compile(r"\bwarps?\s*" + _PROV_LIST)),
    "point_pcs": (re.compile(r"\bpoints?\s+(0x[0-9a-fA-F]+)\b"),),
}

_PROV_NAMES_POINT = re.compile(r"\b(?:points?|pids?)(?:\(s\))?\s*[\[(]?\s*-?\d")

# A row as the pane's # column numbers it ("#52" is row 51), and a row of a shard's patched
# listing, which is none of the function's.
_PROV_ROW_REF = re.compile(r"(?<![\w&#])#(\d+)\b(?![xX])")

_PROV_PATCHED = re.compile(r"\bpatched\s+(?:rows?\s+)?#\d+(?:\s*,\s*#\d+)*")

# A quoted name (a mark's or bracket's, the caller's text) names no subject: mark "stage #5"
# is no row. Every subject is read with names blanked; an apostrophe inside a word opens no
# quote, and a backslash escape closes none.
_PROV_QUOTED = re.compile(
    r"""(?:(?<=[\s(\[])|^)"""
    r"""(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')"""
    r"""(?=[\s)\]:,;.]|$)""")


def parse_provenance(text: str) -> dict:
    """The points, rows, pcs, shard and warps one warning sentence names, in order, once each.
    A pc counts only beside a row and instruction-aligned (a "0x1" wait-bit count is not)."""
    t = _PROV_QUOTED.sub(" ", str(text or ""))
    out = {"pids": (), "rows": (), "pcs": (), "shard": None, "warps": (),
           "shards": (), "point_pcs": ()}

    def nums(key, rxs=None, text=t, shift=0, seen=None, order=None):
        seen = set() if seen is None else seen
        order = [] if order is None else order
        for rx in (rxs if rxs is not None else _PROV_RES[key]):
            for m in rx.finditer(text):
                for tok in m.group(1).split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    v = (int(tok, 16) if tok.lower().startswith("0x")
                         else int(tok)) - shift
                    if v in seen or (shift and v < 0):
                        continue
                    seen.add(v)
                    order.append(v)
        return tuple(order)

    out["pids"] = nums("pids")
    old_rows = nums("rows")
    out["rows"] = nums(None, rxs=(_PROV_ROW_REF,),
                       text=_PROV_PATCHED.sub(" ", t),
                       shift=1, seen=set(old_rows), order=list(old_rows))
    out["pcs"] = tuple("0x%x" % v for v in nums("pcs") if v % 16 == 0)
    out["point_pcs"] = tuple("0x%x" % v for v in nums("point_pcs"))
    out["warps"] = nums("warps")
    sh = nums("shard")
    out["shards"] = sh
    out["shard"] = sh[0] if sh else None
    return out


def coded_has_provenance(coded) -> bool:
    """Was a stored ``warnings_coded`` list coded under the current provenance contract (each
    entry's ``prov``)? Older documents are re-coded on read."""
    for w in (coded or []):
        if not isinstance(w, dict):
            return False
        v = w.get("prov")
        if not isinstance(v, int) or v < PROVENANCE_VERSION:
            return False
    return True


def warning_names_point(text: str) -> bool:
    """Does this sentence name a point? One that does but carries no ``pids`` is a parse gap."""
    return bool(_PROV_NAMES_POINT.search(_PROV_QUOTED.sub(" ", str(text or ""))))


# (code, regex over the text, severity, one-line title, what to do)
WARNING_CODES: tuple = (
    # The degrade's coverage line (degrade.coverage_line), first, because its clause
    # names producer stamps as producer_stamp's lines do.
    ("degrade_coverage",
     r"^not timed: \d+ point\(s\) whose stamps",
     SEVERITY_INFO,
     "Capture coverage was reduced",
     "The scheduler of record could not prove some of ktime's stamps safe beside the compiler's "
     "own pairs, so ktime rebuilt without them. plan_summary.coverage lists each untimed point "
     "with its pair."),
    # a run's schedule label (schedule.label_text), first, because its words name pairs and
    # the scheduler as other codes' do. The titles are schedule.CHANGED_TITLE and UNVERIFIED_TITLE,
    # spelled here since schedule.py imports model, which imports this table.
    ("schedule_changed_kernel",
     r"^Measured on a changed kernel: ",
     SEVERITY_PRECISION,
     "Measured on a changed kernel",
     "ktime changed control words of your kernel's own rows so that the scheduler could prove "
     "the timing build, so the durations are of the changed kernel. The run's schedule block "
     "lists every changed row. Use schedule \"proven\" to refuse instead."),
    ("schedule_unverified",
     r"^Unverified timing build: ",
     SEVERITY_PRECISION,
     "Unverified timing build",
     "The scheduler could not prove some pairs of your kernel's rows keep their order, and the "
     "run went ahead because schedule is \"force\". The run's schedule block lists them; check "
     "the outputs verdict, and use schedule \"repair\" for a proven build."),
    # a dual copy built as proven although the request asked to reschedule (the words are
    # driver/builder.py's _RESCHEDULE_DUAL_WORDS). It has no label, so this code is its notice.
    ("schedule_not_rescheduled",
     r"^schedule \"reschedule\" changed nothing here: ",
     SEVERITY_INFO,
     "Reschedule changed nothing",
     "Run it again with dual_copy: \"off\" to time the single copy, which reschedule applies to."),
    # THE RING DRAIN, next (no drain line starts as a schedule label does) and ahead of the
    # rest for the same reason as below: the planner's reason inside may read like another
    # code's ("the warp filter is counted").
    ("ring_drain_lost",
     r"\bwaits? lost in \d+ chunks? on \d+ of \d+ warps?, counted from the waits each warp "
     r"wrote|\bNo wait was lost on \d+ warps?, but some warp's chunks hold more waits than it "
     r"wrote|\bOn \d+ warps? the ring's byte count (?:reached|ran past) its 4 GiB limit",
     SEVERITY_PRECISION,
     "The drained ring lost some waits",
     "The line counts them from the waits each warp wrote and names the cause. An overwritten "
     "chunk: the ring_drain_deferred warning names the tails that could not copy. A warp at the "
     "4 GiB limit: a ring counts at most 4 GiB per warp, so time a shorter run."),
    ("ring_drain_deferred",
     r"^ring drain: ",
     SEVERITY_INFO,
     "Some ring tails leave their copy to a later tail",
     "Nothing is lost unless the ring overwrites a chunk first, and then the lost line counts "
     "its waits. The sentence names the tails and why they cannot copy: a tail at which the "
     "drain cannot show that the kernel's own bulk group is closed, or no free registers for "
     "the pool take."),
    ("ring_drain_refused",
     r"^ring drain off: |^ring_drain disabled: ",
     SEVERITY_INFO,
     "The ring copies at EXIT, not while the kernel runs",
     "The sentence names why the drain refused this kernel. The ring works as before: "
     "a ring that wraps keeps its first and newest halves, and the wrap line counts the rest."),
    # A named span or instant not timed. First: the reason inside may read like
    # another code's ("unreachable from row 0").
    ("block_not_timed",
     r"^SASS .*\bis not timed: ",
     SEVERITY_INFO,
     "A SASS block was not timed",
     "The sentence says why. A block has one way in (its first row) and "
     "one way out (after its last row); time a span that has both."),
    ("bracket_not_timed",
     r"^bracket \".*\" .*\bis not timed: ",
     SEVERITY_INFO,
     "A bracket was not timed",
     "The sentence says why. Move its first or last row so the span has "
     "one way in and one way out, or start it one row later."),
    ("mark_not_timed",
     r"^mark \".*\" .*\bis not timed: ",
     SEVERITY_INFO,
     "A mark was not timed",
     "The sentence says why. Place the mark on a row that runs and can "
     "hold a clock read (not inside an mbarrier spin loop or a collective "
     "region, not at a CALL)."),
    # runner.guard_overrun's text on a probe or hang capture read after a fault or a hang
    ("kernel_overrun",
     r"^the kernel writes past the end of one of its own buffers: it wrote into the (?:zero )?guard",
     SEVERITY_PRECISION,
     "The kernel writes past the end of one of its own buffers",
     "Its stray stores may have reached the records too, so read them with care. Fix the "
     "plan's buffer sizes against what the grid writes, then capture again."),
    # runner.guard_notes: a launch whose guard the read-back budget cut, or left out
    ("guard_reduced",
     r"\bran with (?:no overrun guard|an overrun guard of [\d,]+ of the usual [\d,]+ bytes) "
     r"in front of ",
     SEVERITY_INFO,
     "A launch ran with a smaller overrun guard, or none",
     "The read-back budget left no room for the whole 65,536-byte guard in front of the record, "
     "so a stray store past the end of the kernel's own buffers is caught only within the bytes "
     "the sentence names, or by no guard at all. The numbers stand when the kernel stays inside "
     "its buffers. A capture that reads back less, or a larger readback_bytes on the request "
     "where its cap allows one, leaves room for the whole guard."),
    ("marks_split",
     r"^marks in different launches: ",
     SEVERITY_PRECISION,
     "Marks landed in different launches",
     "Intervals between those marks carry the shards' anchor drift. "
     "Time fewer points (a type such as Markers only) so every mark "
     "fits one launch."),
    ("loop_mode_last",
     # not the immediate ring's sentence, whose "the rest stay 'last': ..." may quote this
     # reason; that sentence is ring_points'. (?s) lets the phrase stand after a
     # newline, as main's unanchored search found it
     r"(?s)^(?!immediate: \d+ of \d+ loop point\(s\) ).*keeps its LAST firing: its two stamps "
     r"bracket",
     SEVERITY_INFO,
     "A SASS block or bracket inside a loop keeps its last firing",
     "Nothing to do: its two stamps bracket the whole span. To time "
     "every iteration, bracket the whole loop."),
    ("anchor_drift",
     r"anchor point .* sits \d+ cy|anchors align across shards to a RESIDUAL",
     SEVERITY_PRECISION,
     "Shards did not see the same timing",
     "Compare waits inside one shard. For positions across shards, "
     "run with quick mode or fewer shards."),
    ("exit_mismatch",
     r"warp slots took a different EXIT across shards",
     SEVERITY_PRECISION,
     "Warps took different exits across shards",
     "The kernel's control flow differed between launches. Read each "
     "shard on its own."),
    # merge._outside_warning
    ("stamp_outside_warp",
     r"fall outside their warp's lifetime",
     SEVERITY_PRECISION,
     "Some stamps fall outside their warp's lifetime",
     "They read as unfired. A stray store probably reached the record: check the plan's buffer "
     "sizes against what the grid writes, then capture again."),
    ("timing_inconsistent",
     r"inconsistent timing in shard",
     SEVERITY_PRECISION,
     "A shard's spans exceed its own duration",
     "Treat that shard's loop totals as unreliable. Re-run the capture."),
    ("lane_varying",
     r"points .* are lane-varying",
     SEVERITY_PRECISION,
     "Some points may be captured by some lanes only",
     "The stored value comes from one elected lane. If that lane skipped "
     "the capture, the value is stale (zero, or an old value). Re-run "
     "with homes = uniform: every stamp then goes to a uniform register "
     "from a lane that captured it."),
    ("counters_lane_varying",
     r"counted points .* are inside a divergent region",
     SEVERITY_PRECISION,
     "Some counted points sit inside a divergent region",
     "Two lane groups of one warp that run such a span apart can mix their "
     "stamps, because the pre stamp's UR and the sum are per warp. A warp "
     "that runs it converged counts it correctly. counters.points marks "
     "each such point lane_varying."),
    ("sched_gain",
     r"gained wait bits lack a no-op proof|gained wait bits NOT accepted",
     SEVERITY_PRECISION,
     "The scheduler added wait bits without a no-op proof",
     "A wait may have moved. Check the named rows in the shard SASS "
     "against the baseline."),
    ("sched_noop",
     r"the scheduler-of-record added wait bits to|the scheduler-of-record "
     r"adds wait bits ptxas omitted|scheduler baseline changed non-wait "
     r"fields",
     SEVERITY_INFO,
     "The scheduler added wait bits that are proven no-ops",
     "Nothing to do. Each added wait drains nothing, or the baseline "
     "carries the same bits."),
    # The scheduler's NOP before a fast wait
    ("s7_nop",
     r"^a NOP in front of .* in every shard: the scheduler of record waits there",
     SEVERITY_CYCLES,
     "A NOP gives the scheduler's wait between two kernel rows its second cycle",
     "Nothing to do. A wait needs two cycles after its scoreboard is set (S7), and the "
     "kernel's two rows were one apart. The NOP costs its cycle there in every shard; a "
     "span around it counts it as ktime's."),
    # The scheduler's NOP that carries a moved wait
    ("carrier_nop",
     r"^a NOP in front of .* in every shard: the scheduler of record put a wait on SB\d",
     SEVERITY_CYCLES,
     "ktime added a NOP to carry a kernel row's wait",
     "Nothing to do. ktime keeps a kernel row's own wait masks. No other row ktime added ran on "
     "every path from the wait's setter to that row, so ktime put a NOP right in front of the "
     "row, and the wait goes on the NOP or on a row of ktime's between the two. The NOP costs "
     "its cycles there in every shard, and a span around it counts it as ktime's."),
    ("overhead_modelled",
     r"overhead (?:is|stays) modelled, not measured",
     SEVERITY_INFO,
     "Overhead is modelled, not measured",
     "The duration control did not run or did not match. The wait "
     "numbers stand; only the overhead ratio is a model."),
    ("overhead_noisy",
     r"duration (?:control|shard) slower than",
     SEVERITY_INFO,
     "The duration control ran slower than a measured shard",
     "An overhead ratio below 1 means nothing. Re-run for a cleaner "
     "control; the wait numbers stand."),
    ("exit_in_loop",
     r"guarded EXIT at (?:row \d+|#\d+) .* is inside a loop",
     SEVERITY_CYCLES,
     "A guarded exit inside a loop pays on every pass",
     "Expect a few issue slots per loop pass. Compare against the "
     "overhead ratio."),
    ("exit_up_saved",
     r"site saves the uniform predicates in UR\d+",
     SEVERITY_CYCLES,
     "A guarded exit saves and restores the uniform predicates",
     "Nothing to fix. No uniform predicate was free for the exit's vote, so ktime saves them "
     "all around it: three more rows on every pass that does not exit and two on the "
     "pass that does, 24 and 12 issue cycles in the sm_100a stand-in's shipped stalls (12 "
     "measured on the B200 where the warp leaves). The scheduler does not model the save's "
     "form yet: it times the save as writing every predicate, so the vote waits 7 "
     "cycles behind it there (the bank moves that were measured would need 1), and the save "
     "waits for any predicate write still in flight on a scoreboard, such as a SYNCS "
     "try-wait's. Compare against the overhead ratio."),
    ("exit_p_saved",
     r"counting site of this EXIT saves P[0-6] in R\d+",
     SEVERITY_CYCLES,
     "A counting exit site saves and restores a predicate",
     "Nothing to fix. An EXIT is not warp-uniform, so every exit site counts its leaving lanes, "
     "and no uniform predicate that no row touches and no predicate dead at the sites was left "
     "for the count's test, so ktime saves one predicate in a register around it: two "
     "more rows wherever the warp does not branch to the exit block and one where it does, "
     "which the emitter books at 2 issue cycles a row before the scheduler sets their stalls. "
     "The save goes ahead of the count's ballot, so it waits there for any write of that "
     "predicate still in flight, and its register holds no stamp. Compare against the "
     "overhead ratio."),
    ("paid_slots",
     r"pays \+\d+ cy",
     SEVERITY_CYCLES,
     "Some captures cost issue slots",
     "The planner found no stall shadow there. The overhead ratio "
     "carries the cost."),
    ("store_narrow",
     # The width note only; "stamp homes R-first ..." is a registers note.
     r"the exit block stores (?:\d+ bits|by USTGR)|no memory descriptor load",
     SEVERITY_CYCLES,
     "The exit store block is narrower than it could be",
     "More store instructions run at exit. This costs cycles after the "
     "last stamp only."),
    # Before producer_stamp: its fix (free registers) is not this one's
    ("latency_immediate",
     r"^latency '[a-z-]+': points? [\d, ]+ stores? (?:its|their) firings in an immediate ring",
     SEVERITY_INFO,
     "Which loop points have no total latency because an immediate ring keeps no producer "
     "stamp",
     # a post-only ring point's sentence does not say "(the exposed wait is)"
     "Where the sentence says \"(the exposed wait is)\", the exposed wait stands. Where it "
     "names loops 'last', that mode can time the total of each warp's last firing."),
    ("producer_stamp",
     r"producer stamp",
     SEVERITY_INFO,
     "Some waits have no producer stamp",
     "The exposed wait stands. The total (issue-to-consume) latency is "
     "missing for the named points: free registers, or force fewer "
     "points, to fit their producer stamps."),
    # hang capture turns each point note into "point N: <note>", and this note is a built
    # point's, so neither not_measured ("left out") nor coverage ("got no point") fits, so
    # it has its own code
    ("wait_one_stamp",
     r"^point \d+: the exposed wait is not measured: a branch lands",
     SEVERITY_INFO,
     "Some wait points kept one stamp, so their exposed wait is not measured",
     "Read the point's note: it says which stamp was kept and why."),
    ("not_measured",
     r"is not measured:|had no home and are not measured|^dropped pid|"
     r"shard \d+ dropped:|retry shard .* was dropped|is no longer an anchor|"
     r"got no home in this plan|"
     # hang capture: a stamp whose store would sit in a reuse window
     r"stamp at 0x[0-9a-f]+ \((?:before|after)\) not stored: a reuse window",
     SEVERITY_INFO,
     "Some points were left out",
     "Free registers or lower the point count (quick mode, skip) to "
     "fit them; a point with no window even planned alone needs registers "
     "freed at its rows."),
    ("shard_retry",
     r"had no free register window|retried alone in spare shard slots",
     SEVERITY_INFO,
     "Points were retried in extra shards",
     "Nothing to do. More launches ran so every point could fit."),
    ("loop_mode",
     r"stays? in loop mode 'last'|keeps loop mode 'last', not the ring|"
     r"counts its firings but totals no wait|"
     r"totals no wait|the ring setup needs|no uniform predicate is free",
     SEVERITY_INFO,
     "Some loop points kept the last firing only",
     "Free uniform registers or pick fewer loop points for immediate "
     "mode, or use loops = ring."),
    ("loop_clock_off",
     r"records no start clock or iteration count",
     SEVERITY_INFO,
     "Some loops record no start clock or iteration count",
     "The loop's points still keep their last firing; only the Warp timeline's loop box is "
     "missing. What helps depends on the cause the sentence names. No free registers: "
     "register_mode 'lower-occupancy' frees some. The read-back budget: a larger budget or "
     "fewer captured warps. The loop's shape, or a scoreboard index for the R2UR's hold "
     "(sm_75, sm_80 and sm_89, when the kernel uses all six): nothing in the request changes "
     "it. No point that runs in every iteration: a mark on a row every iteration runs adds "
     "one."),
    # loop_first and loop_first_kept classify the words of captures stored under the removed
    # loops "stats" / "totals"; no emitter writes them now.
    ("loop_first",
     r"keeps no first-iteration slot|of \d+ first-iteration word",
     SEVERITY_INFO,
     "Some loop points kept no first-iteration slot",
     "The loop's count and the last firing stand. Free uniform "
     "registers, or force fewer points, for a first-iteration wait."),
    ("loop_first_kept",
     r"point\(s\) keep a first-iteration slot",
     SEVERITY_INFO,
     "Which loop points keep a first-iteration slot",
     "Nothing to do. The sentence names the points and the loop's "
     "counter register."),
    ("ring_local_registers",
     r"ring: borrowing registers within each capture batch",
     SEVERITY_CYCLES,
     "Ring capture borrows registers and waits for each batch store",
     "The capture keeps the requested register cap. Store waits between "
     "batches add overhead; reduce kernel register use or allow a larger "
     "cap to make persistent capture registers available."),
    ("ring_packed",
     r"the ring packs each bracket into two words",
     SEVERITY_INFO,
     "The shared-memory ring packs each wait beside its tag",
     "Each firing's wait is stored in 24 bits beside its batch tag, because the kernel frees "
     "two batch registers. The waits stand; a wait of 16 777 215 cycles or more "
     "reads as saturated, and the ring keeps no producer sample, so no total latency. Free "
     "a register, or force fewer points, for the three-word bracket."),
    ("ring_arrival_only",
     r"^ring: points? [\d, ]+ keeps? (?:an arrival stamp|arrival stamps) only",
     SEVERITY_INFO,
     "Some ring waits keep their arrival stamp only",
     "A row rule left no room for these brackets' post stamp and store, so the ring "
     "records when each firing arrived but not how long it waited. The note on each point "
     "names the rule; loops='last' times the last firing of such a wait."),
    ("ring_wait_saturated",
     r"reached the packed bracket's 24-bit field",
     SEVERITY_INFO,
     "Some ring waits passed the packed field",
     "Those firings waited 16 777 215 cycles or more: each reads as saturated, not as a "
     "number. Free a register for the three-word bracket, or time that wait with "
     "loops='last'."),
    ("ring_stamps_only",
     r"the ring keeps arrival stamps only",
     SEVERITY_INFO,
     "The shared-memory ring keeps stamps only",
     "Each firing's arrival is recorded; its wait is not. The kernel frees two batch "
     "registers, a bracket needs three words, and the ring has more batches than the 255 a "
     "packed bracket's tag can name. Free a register, or force fewer points, to "
     "record waits per firing."),
    ("ring_shared_sb",
     r"the ring shares scoreboard \d+ with the kernel|"
     r"stores every firing on the kernel's own scoreboard",
     SEVERITY_INFO,
     "The ring shares a scoreboard with the kernel",
     "The ring's store waits on a scoreboard user rows also arm and "
     "wait on. The stamps stand; a wait of ours may drain a "
     "user event and a user wait may drain our store's read, so the "
     "schedule around the ring stores can differ a little."),
    ("loop_stats_off",
     r"nothing to aggregate|no loop point could keep a counter|"
     r"nothing to record|no loop point is eligible for the ring|"
     r"no batch registers at register_mode|"
     r"^no point stores to the (?:shared|global)-memory ring|"
     r"each loop point's final iteration, not every iteration",
     SEVERITY_INFO,
     "The loop mode ran as last",
     "Nothing to do. This function has no loop the mode can count or "
     "record; every number is a last firing."),
    ("ring_points",
     # "every firing": captures from older builds said so; the ring keeps the last ones
     r"^immediate: \d+ of \d+ loop point\(s\) store (?:every|each) firing",
     SEVERITY_INFO,
     "Which loop points keep their latest firings in a ring",
     "Nothing to do. The sentence names the points; the others keep "
     "their last firing, with the reason."),
    ("ring_kept_last",
     r"^point \d+ \(loops 'immediate'\): the ring keeps each warp's last \d+ firings",
     SEVERITY_INFO,
     "An immediate ring kept only each warp's last firings",
     # not "the end of the loop" (a conditional wait's last firings can come early) and no
     # direct log (its entries are shared by every point and two per wait firing)
     "Read those warps' numbers as part of the run only."),
    ("ring_size",
     r"^ring size auto: |^ring size \d+ B|^global ring size ",
     SEVERITY_INFO,
     "How the ring was sized",
     "Nothing to do. ring_bytes on the request sets the size by hand "
     "(a power of two, 64 B to 128 KiB per warp in shared memory, or up to 1 MiB in global)."),
    ("ring_wrapped",
     r"the (?:shared-memory|global-memory|early) ring (?:wrapped|clamped) on \d+ of \d+ warp|"
     r"the shared-memory ring wrapped on \d+ of \d+ warp",
     SEVERITY_INFO,
     "The ring wrapped or clamped: some firings were overwritten",
     "The kept firings stand; firings.total counts every batch attempt. Raise "
     "ring_bytes, switch keep mode ('ring' vs 'early'), or record fewer points."),
    # The direct firing log kept K of a warp's firings.
    ("direct_log_overflow",
     r"^direct log overflowed on \d+ of \d+ warp",
     SEVERITY_INFO,
     "The direct firing log overflowed: some firings are lost",
     "The kept firings stand; firings.total is unknown there. The warning "
     "names the fix: the warp range (warps.cta_ranges / warp_ranges) whose "
     "K holds every firing, or the other log_overflow (ring keeps the "
     "last K entries, cap the first K - 1 and the latest; a point with a "
     "pre and a post stamp takes 2 entries a firing, and 3 with a producer "
     "stamp)."),
    ("late_ring_discarded",
     r"ring record\(s\) discarded: the head and tail ranks differ",
     SEVERITY_INFO,
     "Some late-ring records were discarded",
     "Two warps shared a ring slot and interleaved their stores (THE "
     "RING LAW). The late group is the highest valid ranks; the "
     "discarded records are counted, never read."),
    # Hang capture: EXITs whose leaving lanes may be missed or write no exit id.
    ("hang_uncounted",
     r"skip its stamp and its lane count|its leaving lanes are not counted|"
     r"^EXIT at 0x[0-9a-f]+: not stored: a reuse window",
     SEVERITY_PRECISION,
     "Lanes that leave through some EXITs are not counted",
     "In a hang, a warp whose lanes left there never reads as exited: it "
     "reads stuck at its last stamp, and the headline names the EXIT. "
     "Read such a warp's last stamp before you trust its state."),
    ("hang_exit_id",
     r"never the exit id|^EXIT at 0x[0-9a-f]+: a conditional EXIT",
     SEVERITY_INFO,
     "Some EXITs write no exit id",
     "Nothing to do. The exit id is for display; the lanes words decide "
     "whether a warp left."),
    ("exit_counted",
     r"^every EXIT site counts the lanes leaving",
     SEVERITY_INFO,
     "An EXIT is not warp-uniform: every exit site counts its leaving lanes",
     "Nothing to do. Each exit site costs four rows and one entry row; "
     "the store block still runs once per warp."),
    ("classes_empty",
     r"^points\.classes names .*: no point of this function is in that class",
     SEVERITY_INFO,
     "A requested point class matched nothing",
     "Pick a class the sentence lists, or drop points.classes."),
    # points.opcode_rule "own" (the default) left out waits "any" keeps;
    # points.own_rule_warning writes both wordings
    ("opcode_own_rule",
     r"^points\.opcodes .* left out \d+ wait point\(s\) ",
     SEVERITY_INFO,
     "points.opcodes left out waits that only another producer matched",
     "Each one is in selection.opcode_dropped with the producer that matched it. Set "
     "points.opcode_rule to \"any\" to keep a wait whenever any of its producers matches."),
    ("coverage",
     r"row\(s\) are unreachable from (?:row 0|#1)|wait right at a CALL|"
     r"wait inside an mbarrier spin loop|"
     r"gather a warp right before an EXIT|wait inside a collective region|"
     r"is inside a collective region and keeps its entry point|"
     r"is a branch target: warps that branch straight to it|"
     r"post stamp fires only on the fall-through|never fired on any warp|"
     r"capture after the target row|^point \d+: partial coverage: |"
     r": pre stamp only|: post stamp only|and a branch target: taken entries skip",
     SEVERITY_INFO,
     "Some rows or warps cannot be measured",
     "Those rows got no point or those warps report nothing. The other "
     "numbers stand."),
    ("slot_dropped",
     r"slot \d+ was handed out|slot \d+ names warp|hands out slots in "
     r"arrival order",
     SEVERITY_INFO,
     "Some warp slots were dropped or differ across shards",
     "The medians are over the warps that reported. Use a warp filter "
     "for a fixed set."),
    ("cfg",
     r"CALL target does not resolve|BSSY/BSYNC pairing|RESERVED barrier "
     r"index 6|regflow's overlaid CFG|no CFG was passed|identity gate: |"
     r"attribution was switched off",
     SEVERITY_INFO,
     "The control-flow analysis was incomplete",
     "Some producers or edges are unknown. Waits are still measured; "
     "attribution may be missing."),
    ("registers",
     r"^register ceiling \d+|^regcount \d+ -> \d+|^stamp homes R-first|"
     r"^Total planning budget expired|no points were passed|"
     r"^hang capture declares \d+ registers|"
     r"^max_registers=\d+ is more than this launch can use|"
     r"^register_mode 'same-waves'",
     SEVERITY_INFO,
     "How the stamps were placed in registers",
     "Nothing to do. This records the register plan the run used."),
    ("attribution",
     r"did not propagate to a|is in another block|are in another block than|"
     r"found by the CFG dataflow|"
     r"no TRYWAIT row inside span|neither the program-order "
     r"scan nor the CFG dataflow|has no readable address operand|no SYNCS\."
     r"ARRIVE / expect_tx",
     SEVERITY_INFO,
     "Some producers could not be attributed",
     "The wait is measured. Its producer is a best match or unknown; "
     "read the point's own note."),
    ("attribution_mbar",
     r"tensor commits? \(tcgen05\.commit|were matched on the address's "
     r"defining chain",
     SEVERITY_INFO,
     "How mbarrier arrive sites were matched",
     "Nothing to do. A tensor commit (UTCBAR) is the tensor pipe's "
     "arrive; a defining-chain match proves the arrive and the wait "
     "compute one address from the same invariant sources."),
    ("numeric_gate",
     r"the numeric gate compared only|ktime numeric comparison selects",
     SEVERITY_INFO,
     "The output check compared a subset",
     "The instrumented run matched the base run on the compared "
     "elements only."),
    ("outputs_unchecked",
     r"^output param [\d, ]+ not checked: the base kernel's own two launches",
     SEVERITY_INFO,
     "An output that varies run to run was not checked",
     "The base kernel's own two launches differ on it (a clock or a "
     "latency sample), so no instrumented value can be judged against "
     "it. Every other output was checked as usual; the sentence gives "
     "the measured base-to-base spread."),
    ("outputs_unverified",
     r"^outputs not verified: every output the gate reads varies",
     SEVERITY_PRECISION,
     "No output was checked against the base run",
     "Every output the gate reads differs between the base kernel's own "
     "two launches, so the timeline stands but nothing shows the "
     "instrumented kernel computes what the original does. Give the "
     "plan an output the kernel computes deterministically to check it."),
    # Warp groups
    ("warp_groups_fallback",
     r"fell back to COUNTED mode|warps to finish \(counted mode",
     SEVERITY_INFO,
     "The warp groups fell back to counted mode",
     "The buffer for every warp was over the readback budget, so the "
     "build keeps the first warps to finish and, through a ring by "
     "finish order, the last ones. Narrow warps.ctas, or raise "
     "readback_bytes, to capture every warp."),
    ("warp_groups_launch",
     r"by launch order \(linear CTA id\)",
     SEVERITY_INFO,
     "The warp groups are by launch order",
     "The buffer for every warp was over the readback budget, so the "
     "build keeps the first and the last CTAs by linear CTA id, not by "
     "measured start time. Use by: exit for the first and last warps "
     "to finish."),
    # hang/capture.py _points_note: every warp recorded, with fewer points
    ("hang_points_budget",
     r"a hang record of every point .* read-back budget: every warp is recorded, with",
     SEVERITY_INFO,
     "A hang record of every point was over the read-back budget: every warp is recorded with fewer points",
     "Every warp is still recorded: whether it entered, the lanes that left at each EXIT, and the "
     "last stamp it took. Points are kept in this order: the ones the request named, the mbarrier "
     "waits and barriers, the other waits, then the rest. A warp stuck or spinning at a point left "
     "out shows its last kept stamp instead. The warning's Fix says what stamps every point."),
    # hang/capture.py _narrow, ahead of warp_buffer_budget, whose pattern it also
    # matches: hang mode refuses a warp filter, so its action names the budget alone
    ("hang_buffer_budget",
     r"the hang buffer for the grid's .* read-back budget: the build captures CTAs",
     SEVERITY_INFO,
     "The hang buffer was over the read-back budget: the build captured the first blocks only",
     "The capture holds the first K blocks of the grid and names the others as not recorded, "
     "so a hang among them is not seen. The warning's Fix says what captures every warp: "
     "readback_bytes on the request, or fewer points or a smaller grid where that is past its "
     "cap."),
    # driver/planner.py _note_left_out: every warp kept, with fewer points
    ("warp_points_budget",
     r"warps would be cut to \d+ by the read-back budget, so the record keeps every warp with",
     SEVERITY_INFO,
     "The ktime buffer was over the read-back budget: every warp is recorded with fewer points",
     "Every warp is recorded, and a few points are not stamped: leaving them out lost a smaller "
     "share of the points than cutting CTAs would have lost of the warps. Points are left out in "
     "Hang's order backwards: the plain points first, then the other waits, then the mbarrier "
     "waits and barriers, never one the request named. Each is listed as omitted. The warning's "
     "Fix says what stamps every point."),
    ("warp_buffer_budget",
     r"is over the .* read-back budget: the build captures CTAs",
     SEVERITY_INFO,
     "The ktime buffer was over the read-back budget: the build "
     "captured the first blocks only",
     "The document holds the first K blocks of the grid. Use "
     "warps.ctas for another range or warps.early for the first warps "
     "to finish; the warning names readback_bytes where a budget holds every warp."),
    ("warp_groups_ties",
     r"in the same (cycle|\d+ ns tick) as the group's boundary",
     SEVERITY_INFO,
     "Warp groups have ties at their boundary",
     "The clock could not order those units; their id did. Use smids "
     "for an exact per-SM order, or by: exit."),
    ("warp_groups_reference",
     r"the early / late groups are the reference launch's",
     SEVERITY_PRECISION,
     "Another shard's first and last warps differ",
     "The groups are shard 0's warps in every shard. Read group numbers "
     "of shard 0's points, or run quick mode for one launch."),
    # ktime/probe.py build_document, a KTP4 buffer
    ("probe_count_uncopied",
     r"recorded warp\(s\) left without copying their event count from shared memory",
     SEVERITY_INFO,
     "Some recorded warps left without copying their event count",
     "Nothing to do: their events are their slice's nonzero prefix, which the zeroed probe "
     "buffer makes exact. A lane group that leaves by a return of the kernel body copies it."),
    # serve/ktime_probe_op.py capture: the count stayed in global memory
    ("probe_global_count",
     r"^the probe counted each warp's events in global memory, not shared memory: ",
     SEVERITY_INFO,
     "The probe kept each warp's event count in global memory",
     "The sentence says why. Each mark is then slower, because it waits for an atomic add in "
     "global memory, so intervals between marks hold more of its cost; the timeline is still "
     "right."),
    # serve/ktime_probe_op.py capture: a shared-count build faulted or hung while the original
    # ran clean, and its rerun with the global count did not finish
    ("probe_rerun_unfinished",
     r"^the probe kept the capture of the build that counts each warp's events in shared memory: ",
     SEVERITY_INFO,
     "The probe's rerun with the event count in global memory did not finish",
     "This is the partial capture of the build that keeps the count in shared memory, as a "
     "fault or hang gave before. When the reason is the budget, a longer total_timeout lets the "
     "rerun finish."),
)

_WARNING_RES = tuple((code, re.compile(rx), sev, title, act)
                     for code, rx, sev, title, act in WARNING_CODES)


def code_warning(text: str, **prov) -> Warning:
    """Classify one warning text (unknown: ``other``). Provenance is parsed from the sentence;
    numbers an emitter passes (``pids=``, ``rows=``, ...) come first."""
    t = str(text or "")
    p = parse_provenance(t)
    for key in ("pids", "rows", "pcs", "warps", "shards", "point_pcs"):
        given = prov.get(key)
        if given:
            merged = []
            for v in list(given) + list(p[key]):
                if v not in merged:
                    merged.append(v)
            p[key] = tuple(merged)
    if prov.get("shard") is not None:
        p["shard"] = prov["shard"]
        if prov["shard"] not in p["shards"]:
            p["shards"] = (prov["shard"],) + tuple(p["shards"])
    elif p["shards"] and p["shard"] is None:
        p["shard"] = p["shards"][0]
    for code, rx, sev, title, act in _WARNING_RES:
        if rx.search(t):
            return Warning(code, t, sev, title, act, **p)
    return Warning("other", t, SEVERITY_INFO, "Other engine notes",
                   "Read the sentence. It names what it is about.", **p)


def retired_warning(item):
    """Paid instruction slots remain in the cost ledger, never warnings."""
    code = item.code if isinstance(item, Warning) else item.get("code") if isinstance(item, dict) else None
    text = item.text if isinstance(item, Warning) else item.get("text", "") if isinstance(item, dict) else str(item)
    return code == "paid_slots" or bool(re.search(r"pays \+\d+ cy", text))


def dedupe_warnings(items):
    """The same warning once, first-seen order (a per-wait emitter repeats notes word for word).
    Sentences, ``Warning``s and provenance dicts dedupe on their own content."""
    seen, out = set(), []
    for t in (items or ()):
        if retired_warning(t):
            continue
        if isinstance(t, Warning):
            key = ("W", t.code, t.text, t.pids, t.rows, t.shard, t.warps)
        elif isinstance(t, dict):
            key = ("D", tuple(sorted((k, repr(v)) for k, v in t.items())))
        else:
            key = ("T", str(t))
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def coded_warnings(texts) -> list:
    """``[Warning.as_json()]`` for a ``warnings`` list of sentences, ``Warning``s or dicts with
    their own subjects."""
    out = []
    for t in (texts or []):
        if not t or retired_warning(t):
            continue
        if isinstance(t, Warning):
            out.append(t.as_json())
        elif isinstance(t, dict):
            text = t.get("text")
            if not text:
                continue
            out.append(code_warning(text, pids=t.get("pids"), rows=t.get("rows"),
                                    pcs=t.get("pcs"), shard=t.get("shard"),
                                    shards=t.get("shards"), warps=t.get("warps"),
                                    point_pcs=t.get("point_pcs")).as_json())
        else:
            out.append(code_warning(t).as_json())
    return out
