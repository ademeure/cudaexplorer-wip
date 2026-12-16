"""Minimal lifetime capture: one 16-byte record per selected warp, one ``STG.E.128``, no
atomics, loop probes or block stamps::

    word 0  clock exit - clock entry          (u32, wraps)
    word 1  global timer at entry             (low 32 bits)
    word 2  global timer at exit              (low 32 bits)
    word 3  SMID << 24 | clock entry & 0xffffff

Counted slots are refused, so a record's slot names its warp (``slot_warp``). The entry clock
is the planned entry point's home; the entry timer is read right behind it into a unit no
kernel row touches, with the fixed-latency CS2R.32, or the capture refuses once the entry stamp
is placed and before the scheduler runs (``refuse_without_fixed_entry_timer``,
``emit_entry_timer``). The exit block reads clock and timer back to back with CS2R.32 and
leaves the scheduler no wait to put between them (``exit_block``), packs word 3 with one
PRMT (SMIDs past 255 refuse; no GPU has more than 188) and word 0 with one IADD3.

The host (``align_records``) rebuilds each entry clock per SM: the value congruent to its
low 24 bits nearest the prediction from the previous warp on that SM. The rate and its band
come from the record words alone (``unwrap_rate``), a step the band does not agree on
refuses, and the fitted rate must land in the band. Rebuilt clocks are in a per-SM epoch, so
only within-SM differences are used; one common rate is fitted from every (timer, clock)
pair and one cycle offset per SM aligns the SMs.
"""
from dataclasses import replace
from math import fsum, sqrt
import re
import struct

from . import epilogue as epi
from .regplan import desc_plain, ptxas_desc_rows
from .spell import lower
from .model import (CAPTURE_MODES, FILE_HEADER, KtimeError, SM_GHZ_NOMINAL, globaltimer_tick_ns,
                    STORAGE_R, STORAGE_UR)

SM_BITS = 8
LO_BITS = 32 - SM_BITS
LO_MASK = (1 << LO_BITS) - 1
U32 = 1 << 32
# Slots are formed in 32 bits and the two-range form needs its tail start below 2^31.
WARP_LIMIT = 1 << 31
# A rebuilt entry clock must sit within a quarter of the 2^24 window of its prediction: a
# wrong window cannot pass, while timer rounding and drift stay far inside.
UNWRAP_TOL = 1 << (LO_BITS - 2)
# With no measured rate and no nominal, the rate is only known to lie in this range (GHz).
GHZ_RANGE = (0.1, 5.0)
# The fewest timer ticks a rate's points must span.
FIT_TICKS = 8


def validate_mode(value):
    if value not in CAPTURE_MODES:
        raise KtimeError("ktime_selection", "capture_mode must be one of "
                         + ", ".join(CAPTURE_MODES))
    return value


def returning_syscalls(facts):
    """The CALL rows into a system routine (``facts.syscalls``) that may return: all but one an
    unguarded BPT.TRAP follows or the function's last row (cfg.unknown_transfers' rule)."""
    texts = facts.texts
    out = []
    for c in sorted(facts.syscalls or ()):
        nxt = texts[c + 1].strip() if c + 1 < len(texts) else None
        if nxt is None or (not nxt.startswith("@")
                           and nxt.split(None, 1)[0].startswith("BPT.TRAP")):
            continue
        out.append(c)
    return out


def validate_warps(grid, block, wf, num_sms=None):
    _, _, _, _, _, _, wpb = epi.launch_dims(grid, block)
    dims = tuple(grid) + (1, 1, 1)
    if dims[0] * dims[1] * dims[2] * wpb > WARP_LIMIT:
        raise KtimeError("ktime_selection", f"lifetime capture forms each warp's slot in 32-bit slot math: the grid must have at most {WARP_LIMIT} warps")
    if num_sms is not None and num_sms > 1 << SM_BITS:
        raise KtimeError("ktime_selection", f"lifetime capture packs virtual SM IDs into {SM_BITS} bits (0-{(1 << SM_BITS) - 1}); this GPU has {num_sms} SMs. Capture 'detailed'")
    if wf.counted or wf.groups:
        raise KtimeError("ktime_selection", "lifetime capture uses one store and no slot atomics: choose all warps, one warp per CTA, or a CTA range instead of counted/early/late capture")


def slot_warp(slot, wf, wpb):
    """The global warp index a record's ``slot`` holds under ``wf`` with ``wpb`` warps per
    block: the inverse of ``epilogue.block_slot_rows``."""
    if getattr(wf, "ranges", False):
        # Ranges: slots in range order (the slot past them all is the discard slot).
        for first, n in wf.segments(wpb):
            if slot < n:
                return first + slot
            slot -= n
        raise ValueError("a slot past the warp ranges is the discard slot")
    per_cta = 1 if wf.warp_in_cta is not None else wpb
    lo = wf.ctas[0] if wf.ctas is not None else 0
    head = (wf.ctas[1] - wf.ctas[0] + 1) * per_cta if wf.ctas is not None else 0
    if wf.tail_ctas is not None and slot >= head:
        slot, lo = slot - head, wf.tail_ctas[0]
    if wf.warp_in_cta is not None:
        return (lo + slot) * wpb + wf.warp_in_cta
    return lo * wpb + slot


def prepare_budget(budget, facts, host):
    sh = next(s for s in budget["final_shards"] if not s.duration)
    entry = next((q for q in sh.planned if q.point.kind == "entry"), None)
    end = next((q for q in sh.planned if q.point.kind == "exit" and q.point.row == host), None)
    if entry is None or end is None or entry.home.storage not in (STORAGE_R, STORAGE_UR):
        raise KtimeError("ktime_no_budget", "lifetime capture needs one entry clock home (an R or a UR) preserved to the final exit")
    if budget["kit"].gt_entry is None:
        raise KtimeError("ktime_no_budget", "lifetime capture needs a register no row touches for the entry global timer (driver._epilogue_kit found none)")
    entry.home.slots = (0,)
    end.home.slots = (1,)
    end.point.note = "warp lifetime end at the shared terminal block; the record does not identify which EXIT path was taken"
    sh.planned = [entry, end]
    sh.points = [q.point for q in sh.planned]
    sh.allocation.planned = [entry]
    sh.allocation.inits = []  # entry executes once for every launched lane
    sh.allocation.ladder = []  # no zero ladder: one stamp, at entry
    sh.exits = {host: end}
    sh.exit_slot0 = 1
    sh.words_per_warp = 4
    sh.gt_slot = 2
    sh.block_slots = (0, 0)  # no physical block stamps; omitted from built ABI
    sh.timer_slots = None
    sh.rank_slot = None
    budget["final_shards"] = [sh]
    budget["points"] = sh.points
    budget["left_out"] = []
    budget["selection"]["capture_mode"] = "lifetime"
    budget["warnings"] = [w for w in budget["warnings"] if "duration" not in w.lower()]
    choose_kit(budget["kit"], budget["free"], entry, arch=facts.arch)


def held_at_exits(lv, facts, site_rows):
    """The units a kernel row may still read or write under a scoreboard where a warp leaves
    for the exit block: the hold model's R and UR events (liveness._HoldModel) at every row an
    exit site goes in front of (the EXIT itself, or the BSYNC or BRA a moved site or a copy
    sits before, whose own wait has not run yet), and every UR and predicate a scoreboarded row
    writes anywhere (the model keeps write holds for R only). A block row that writes one needs
    a wait first, and the scheduler puts that wait on the block's first row it owns, the exit
    timer read."""
    bits = 0
    for x in site_rows:
        bits |= lv.held_before[x] | lv.held_after[x]
    base, size = lv._prog_mod.CLASS_BASE, lv._prog_mod.CLASS_SIZE
    out = {f"{k}{u}" for k in ("R", "UR") for u in range(size[k]) if bits >> (base[k] + u) & 1}
    for i, c in enumerate(facts.ctrl):
        if c[2] != 7:
            w = lv.writes_at(i)
            out |= {f"{k}{u}" for k in ("UR", "P") for u in range(size[k])
                    if w >> (base[k] + u) & 1}
    return frozenset(out)


def armed_scoreboards(ctrl):
    """The wait bits of every scoreboard index a row of ``ctrl`` arms."""
    return sum(1 << b for b in {b for c in ctrl for b in (c[2], c[3]) if 0 <= b < 6})


_DEST = re.compile(r"(?:@!?U?P[T0-9]\s+)?(\S+)\s+(UR|UP|R|P)(\d+)\b")


def written_units(texts):
    """The registers the exit block's rows write: each row's first operand, two registers for
    a 64-bit result. Stores write none."""
    out = set()
    for t in texts:
        m = _DEST.match(t.strip())
        if m is None or m.group(1).startswith(("ST", "RED", "ATOM")):
            continue
        op, kind, n = m.group(1), m.group(2), int(m.group(3))
        out.update(f"{kind}{n + k}" for k in range(2 if ".64" in op or ".WIDE" in op else 1))
    return frozenset(out)


def choose_kit(kit, free, entry, held=frozenset(), timer_off=None, *,
               arch=None, counted=False):
    """The block's quad, address pair and predicate from ``free``: the registers clear of
    ``held`` (held_at_exits) unless those leave no quad and pair, and the predicate clear of it
    unless every free one is held. On ``UR_BASE_STG_ARCHES`` (uncounted, without hidden
    descriptors), if no disjoint address pair is free alongside the quad, fall back to
    ``r_addr=None`` so the store uses ``[RZ.U32+UR_base+off]`` directly. The exit timer's
    register (quad + 2) is never ``timer_off`` (the fixed entry timer's scratch, whose
    gate wants its ``CS2R.32`` text once)."""
    home = entry.home.regs[-1]
    # An R home is read in place by the PRMT and IADD3; a UR home is copied into the quad first.
    r = int(home[1:]) if entry.home.storage == STORAGE_R else None
    regs, _, predicates = free
    held_r = {int(u[1:]) for u in held if u[0] == "R"}
    held_p = {int(u[1:]) for u in held if u[0] == "P"}
    preds = [p for p in predicates if p not in held_p] or list(predicates)
    ur_base_fallback = None
    can_ur_base = (arch in epi.UR_BASE_STG_ARCHES and not counted
                   and not getattr(kit, "desc_atom", False))
    for available in (set(regs) - held_r, set(regs)):
        quads = sorted((q for q in available if q % 4 == 0 and q + 2 != timer_off and
                        all(q + j in available for j in range(4)) and
                        (r is None or r == q or r not in range(q, q + 4))),
                       key=lambda q: (q != r, q))
        for q in quads:
            rest = available - set(range(q, q + 4)) - {r}
            pairs = [a for a in rest if a % 2 == 0 and a + 1 in rest]
            if pairs and preds:
                return replace(kit, r_addr=min(pairs), r_tmp=q + 3,
                               r_banks=((q,),), store_bits=128, p=preds[0],
                               desc_bank=None, address_bias=FILE_HEADER), q
            if can_ur_base and preds and ur_base_fallback is None:
                ur_base_fallback = (
                    replace(kit, r_addr=None, r_tmp=q + 3,
                            r_banks=((q,),), store_bits=128, p=preds[0],
                            desc_bank=None, mem_desc=None,
                            address_bias=FILE_HEADER),
                    q,
                )
    if ur_base_fallback is not None:
        return ur_base_fallback
    raise KtimeError("ktime_no_budget", "lifetime capture needs an aligned four-register store bank and an address pair, free at the terminal block")


def quad_timer_regs(free_r):
    """Every R an exit quad's timer read (quad + 2) may take from ``free_r``. The fixed entry
    timer's scratch keeps off them, so choose_kit's ``timer_off`` never rules out the quad the
    budget planned on."""
    return {f"R{u}" for u in free_r if u % 4 == 2}


def entry_point(planned, kit):
    """The planned entry point, which the entry timer goes behind, or a refusal that names what
    is missing when the shard has none or the kit has no unit for the timer, instead of the
    StopIteration a bare next() over the entries would raise."""
    entry = next((q for q in planned if q.point.kind == "entry"), None)
    if entry is None or kit.gt_entry is None:
        raise KtimeError("ktime_no_budget", "lifetime capture needs the entry stamp and a register "
                         "no row touches for the entry global timer",
                         {"reason": "lifetime_no_entry"})
    return entry


def refuse_without_fixed_entry_timer(em, planned, kit, scratch, arch):
    """Refuse, once the entry stamp is placed (``capture_after`` knows only then) and before the
    scheduler runs, unless the entry timer can be the fixed-latency ``CS2R.32`` (detailed
    capture's read: into an R unit, or into ``scratch``, an R dead at the entry stamp, and a
    courier ``R2UR`` into a UR unit). The variable-latency read was the only other way, and on
    B200 it samples up to ~280 ns late for a warp that enters or leaves while other warps run
    their exit blocks. No pairing of reads cancels that, and a clock
    rate fitted from such records can be wrong and still pass its own band check, which is
    worse than a refusal."""
    entry = entry_point(planned, kit)
    ur = kit.gt_entry.startswith("UR")
    if em.capture_after(entry):
        why = "row 0 is a branch target, so the entry stamp goes in behind it"
    elif ur and not em.can_hold_r2ur():
        why = (f"on {arch} the R2UR into {kit.gt_entry} needs a scoreboard index for its hold "
               f"and the kernel uses all six")
    elif ur and scratch is None:
        why = ("no R is free at the entry stamp to read it through (dead there, under any "
               "setmaxnreg ceiling, clear of the kernel's own timer reads and the exit block's "
               "timer registers)")
    else:
        return
    raise KtimeError(
        "ktime_no_budget",
        f"lifetime capture reads each warp's entry global timer with the fixed-latency CS2R.32, "
        f"and this kernel leaves no room for it: {why}. The variable-latency read can sample up "
        f"to ~280 ns late on B200 while other warps run their exit blocks, which would skew the "
        f"clock rate fitted from the records past what its own check sees. Capture 'detailed' "
        f"instead: it reads the entry timer where it can, else drops that word and says so",
        {"reason": "lifetime_entry_timer", "why": why})


def emit_entry_timer(em, planned, kit, scratch=None):
    """The entry global timer into ``kit.gt_entry`` right behind the entry stamp, by the
    fixed-latency read refuse_without_fixed_entry_timer allowed."""
    entry = entry_point(planned, kit)
    em.emit_entry_timer(entry, kit.gt_entry,
                        scratch=scratch if kit.gt_entry.startswith("UR") else None)


# Every scoreboard: the exit clock read's wait when the block must write a held unit.
ALL_WAITS = (1 << 6) - 1


def exit_block(kit, free, entry, plan, grid, block, held=frozenset(), armed=0, timer_off=None):
    """The terminal block: [clock exit - clock entry, timer entry, timer exit, SMID << 24 |
    clock entry & 0xffffff] in quad ``R<q>..R<q+3>``, one ``STG.E.128``.

    The clock and timer reads go back to back, so the record's end is one instant. The
    scheduler puts every wait the block needs on its first row the scheduler owns, so the
    block leaves it none to place: its clock and timer reads are the fixed-latency
    ``CS2R.32``, and the registers the block writes are clear of ``held`` (held_at_exits)
    where the free ones allow.
    When a held unit had to be taken, the pinned clock read waits on every scoreboard;
    when that wait covers a scoreboard a kernel row arms (``armed``, armed_scoreboards), a
    pinned ``NOP`` goes first, so the wait comes two cycles after a setter right before the
    block (S7). ``timer_off``: see choose_kit. The lifetime capture checks the shipped pair
    (verify_end_pair)."""
    if kit.gt_entry is None:
        raise KtimeError("ktime_no_budget", "lifetime capture needs a register no row touches for the entry global timer")
    gt_entry = kit.gt_entry
    kit, q = choose_kit(kit, free, entry, held, timer_off, arch=plan.arch,
                      counted=plan.warps.counted)
    row = epi._row
    # Pin only the clock/timer issue spacing and the waits; the scheduler owns every barrier
    # after them.
    clock = {"stall": 1, "yield": 1, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0}
    rows = [row(f"CS2R.32 R{q + 1}, SR_CLOCKLO", clock),
            row(f"CS2R.32 R{q + 2}, {epi.GLOBALTIMER_SR}")]
    e = entry.home.regs[-1]
    if entry.home.storage != STORAGE_R:
        # First, so the slot math covers its latency to the PRMT (a scheduler NOP pad there is
        # not something the identity gate takes).
        rows.append(row(f"MOV R{q}, {e}"))
        e = f"R{q}"
    rows += epi.elect_rows(plan.arch, kit.p, kit.r_addr)
    rows += epi.block_slot_rows(kit, plan, grid, block, warp_index=False)
    rows.append(row(f"S2R R{q + 3}, SR_VIRTUALSMID"))
    rows += [row(f"PRMT R{q + 3}, {e}, 0x4210, R{q + 3}"),
             row(f"IADD3 R{q}, PT, PT, R{q + 1}, -{e}, RZ"),
             row(f"MOV R{q + 1}, {gt_entry}"),
             epi._store_row(kit, 128, 0, q)]
    if held_taken(rows, held):
        clock["wait_mask"] = ALL_WAITS
    if clock["wait_mask"] & armed:
        rows.insert(0, row("NOP", {**clock, "wait_mask": 0}))
    for r in rows:
        if r.get("control") is None:
            r["attrs"] = epi.EXIT_YIELD_ATTR[epi.EXIT_YIELD_FREE_WARP]
    return kit, rows


def held_taken(rows, held):
    """The held units (held_at_exits) the block's rows write, sorted."""
    return sorted(written_units(r["sass"] for r in rows) & held)


def exit_site(rows, kit):
    # Keep the pinned spacer UMOV between the vote and the BRA.U; an unguarded branch
    # needs no exit-id UMOV.
    if len(rows) == 2 and rows[-1]["sass"].startswith("BRA "):
        return rows[1:]
    return rows


def _pair_at(rows):
    """The index of the exit block's clock read (a pinned NOP may go first, exit_block)."""
    return next(i for i, r in enumerate(rows) if r["sass"].endswith("SR_CLOCKLO"))


def end_pair(rows):
    """The exit block's clock and timer read rows."""
    i = _pair_at(rows)
    return rows[i], rows[i + 1]


def _shipped(r, arch):
    """A block row as the identity gate reads it, by Emitter._insert's steps: the ledger form
    where it has one (emit_exit), in ``arch``'s spelling (IADD3's carry pair goes before
    sm_100), and on sm_80/86/87/89 without the ``desc[URk]`` it names, because it ships ptxas's
    word, which nvdisasm prints without one (regplan.ptxas_desc_rows).
    The same steps as ``Emitter._insert``, which a test checks against its ledger."""
    sass = lower(r["sass"], arch)
    text = lower(r.get("ledger", r["sass"]), arch)
    ptxas = ptxas_desc_rows([sass], arch)
    return desc_plain(text) if ptxas is not None and ptxas[0][0] else text


def _op(text):
    parts = text.split()
    if parts and parts[0].startswith("@"):  # a guarded row
        parts = parts[1:]
    return parts[0] if parts else ""


# A branch's text names a layout address, so the block's tail stops in front of one.
_BRANCHES = ("BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BSSY", "BSYNC", "WARPSYNC")


def block_tail(rows, arch):
    """The shipped texts of the exit block's rows after its clock/timer pair, through its record
    store. They tell the block's pair from any other clock and timer read pair into the same
    registers: ptxas reads %globaltimer_lo with the same CS2R.32, and a kernel row after its
    own pair may well be an ELECT or an S2R TID."""
    out = []
    for r in rows[_pair_at(rows) + 2:]:
        t = _shipped(r, arch)
        if _op(t).startswith(_BRANCHES):
            break
        out.append(t)
        if _op(t).startswith("STG"):
            break
    return out


def verify_end_pair(texts, controls, rows, arch):
    """Check the shipped clock/timer pair: one pair, back to back one cycle apart, with no wait
    on the timer read, which would move the recorded end timer past the end clock. The block is
    the clock read that its timer read and its whole tail through the record store follow
    (block_tail; scheduler NOP pads skipped), so neither a kernel's own pair nor a pad inside the
    block's pair passes for it. exit_block leaves the scheduler no reason for a wait or a pad
    there, so one is a ktime fault."""
    i0 = _pair_at(rows)
    clock, timer = _shipped(rows[i0], arch), _shipped(rows[i0 + 1], arch)
    want = [timer] + block_tail(rows, arch)

    def follows(i):
        got = []
        for t in texts[i + 1:]:
            if t != "NOP":
                got.append(t)
                if len(got) == len(want):
                    break
        return got == want
    blocks = [i for i, t in enumerate(texts) if t == clock and follows(i)]
    i = blocks[0] if len(blocks) == 1 else None
    if (i is not None and texts[i + 1] == timer and controls[i][:2] == [1, 1]
            and not controls[i + 1][4]):
        return
    detail = {}
    if i is None:
        what = (f"{len(blocks)} copies of the exit block's clock read, timer read and rows "
                f"through its record store, not one")
    elif texts[i + 1] != timer:
        pads = texts.index(timer, i + 1) - i - 1
        what = f"{pads} NOP pad(s) between the shipped clock read and timer read"
        detail = {"row": i}
    else:
        bits = [b for b in range(6) if controls[i + 1][4] >> b & 1]
        what = (f"the shipped timer read waits on scoreboard {', '.join(map(str, bits))}"
                if bits else f"the shipped clock read has stall {controls[i][0]} and yield "
                             f"{controls[i][1]}, not stall 1 and yield 1")
        detail = {"row": i, "clock_control": list(controls[i]),
                  "timer_control": list(controls[i + 1])}
    raise KtimeError("ktime_identity_gate",
                     f"lifetime capture could not read the exit clock and the exit timer back to "
                     f"back on this kernel ({what}), so its record would not mark one end "
                     f"instant; this is a ktime fault to report. Capture 'detailed' instead",
                     {"reason": "lifetime_end_pair", **detail})


def verify_entry_timer(texts, controls, gt_entry, stamp, scratch=None):
    """Check the shipped entry timer read: detailed capture's gate for the fixed-latency read
    beside the entry clock read into ``stamp``, with the exit block's one reader."""
    from .verify import verify_entry_timer_fixed
    verify_entry_timer_fixed(texts, controls, gt_entry, stamp, scratch=scratch, readers=1)


def decode(raw, slots, words_per_warp=4, table_words=0, *, warp_of=None):
    """The records in slot order (``warp_of(slot)`` names each warp). ``entry_lo24`` holds the
    entry clock's stored bits until ``align_records`` rebuilds ``raw_clocks``. A counters record
    (counters.py) is wider: its words past the first four are ``counter_words``."""
    stride = 4 * words_per_warp
    if (words_per_warp < 4 or words_per_warp % 4 or table_words
            or len(raw) < FILE_HEADER + stride * slots):
        raise KtimeError("ktime_identity_gate",
                         f"invalid or truncated {stride}-byte lifetime buffer")
    out = []
    for slot in range(slots):
        at = FILE_HEADER + stride * slot
        delta, gt0, gt1, packed = struct.unpack_from('<4I', raw, at)
        fired = bool(delta or gt0 or gt1 or packed)
        # The merge reads clock 0 as unfired: entry=1 lets a real wrap through zero stand.
        rec = dict(smid=packed >> LO_BITS,
                   warp=warp_of(slot) if warp_of is not None else slot,
                   flags=0, exit_id=int(fired),
                   clocks=[1, 1 + delta, gt1] if fired else [0, 0, 0],
                   entry_lo24=packed & LO_MASK, timers=[gt0, gt1],
                   raw_words=[delta, gt0, gt1, packed],
                   raw_clocks=None)
        if words_per_warp > 4:
            rec["counter_words"] = list(struct.unpack_from(f'<{words_per_warp - 4}I', raw,
                                                           at + 16))
        out.append(rec)
    return out


def check_cta_sms(records, wpb):
    """Every captured warp of one CTA ran on one SM (a wrong slot mapping would show here)."""
    seen = {}
    for r in records:
        if not r.get("exit_id"):
            continue
        cta = r["warp"] // wpb
        sm = seen.setdefault(cta, r["smid"])
        if sm != r["smid"]:
            raise KtimeError("ktime_identity_gate", f"lifetime: CTA {cta}'s warps report SMs {sm} and {r['smid']}; the slot-to-warp mapping does not match the build")


def encode(delta, gt0, gt1, smid, clock_entry):
    """One record's bytes, as the exit block stores them (tests)."""
    return struct.pack('<4I', delta & 0xffffffff, gt0 & 0xffffffff,
                       gt1 & 0xffffffff,
                       (smid & 0xff) << LO_BITS | clock_entry & LO_MASK)


def clock_rate(arch):
    """The nominal rate record; ``body`` None without a measured nominal (fit it instead)."""
    ghz = SM_GHZ_NOMINAL.get(arch)
    return dict(mean=None, body=ghz, nominal=ghz, body_source="nominal SM clock; no fit yet",
                n=0, warps=0, spread=None, per_sm=[], per_shard=[], per_warp=None,
                rule="nominal clock for minimal lifetime capture", tick_ns=globaltimer_tick_ns(arch),
                unit="GHz (cycles per ns)")


def _window(lo24, pred):
    """The value congruent to ``lo24`` (mod 2^24) nearest ``pred``."""
    return lo24 + round((pred - lo24) / (1 << LO_BITS)) * (1 << LO_BITS)


# How far a timer read may sample from its clock read beside it (ns), biased the same way on
# every warp: it adds per warp (L4: ~33 ns on 15 us warps).
TIMER_SKEW_NS = 128
# The band a nominal rate is trusted to (boost, power or thermal limits).
NOMINAL_BAND = 0.2


def unwrap_rate(points, arch):
    """-> ``(GHz, lo, hi, source)``: the rebuild rate and the band the true rate lies in. From
    the pooled per-warp (duration, timer span) pairs when they span FIT_TICKS (worst-case
    error: a tick plus TIMER_SKEW_NS per warp, all one way), else the nominal within
    NOMINAL_BAND, else only GHZ_RANGE. ``points``: (r, T0, T1, delta)."""
    tick = globaltimer_tick_ns(arch)
    dt = fsum(t1 - t0 for _, t0, t1, _ in points)
    if dt >= FIT_TICKS * tick:
        cy = fsum(d for *_, d in points)
        # Warps starting together round alike: the worst case adds, it does not average out.
        err = (tick + TIMER_SKEW_NS) * len(points)
        lo = cy / (dt + err)
        hi = cy / (dt - err) if dt > err else GHZ_RANGE[1]
        return cy / dt, max(lo, GHZ_RANGE[0]), min(hi, GHZ_RANGE[1]), \
            "pooled per-warp duration / timer span"
    if SM_GHZ_NOMINAL.get(arch):
        g = SM_GHZ_NOMINAL[arch]
        return g, g * (1 - NOMINAL_BAND), g * (1 + NOMINAL_BAND), "nominal SM clock"
    lo, hi = GHZ_RANGE
    return None, lo, hi, None


def rebuild_entries(groups, ghz, lo, hi):
    """Each SM's entry clocks in its own epoch: the first warp by entry timer keeps its low 24
    bits; each next takes the value congruent to its bits nearest prev + ghz * (T0 - T0_prev).
    Every rate in [lo, hi] must pick the same window, else the SM cannot be rebuilt and the
    capture refuses (the fitted rate comes from these clocks and cannot vouch for them)."""
    mid = ghz if ghz is not None else (lo + hi) / 2
    for sm, pts in groups.items():
        pts.sort(key=lambda p: p[1])
        r0, t_prev = pts[0][0], pts[0][1]
        r0["entry_clock"] = c_prev = r0["entry_lo24"]
        for r, t0, _t1, _d in pts[1:]:
            gap = t0 - t_prev
            spread = max(mid - lo, hi - mid) * gap
            if spread > UNWRAP_TOL:
                raise KtimeError(
                    "ktime_selection",
                    f"lifetime capture: on SM {sm} two warps start "
                    f"{gap / 1e3:.0f} µs apart and the SM clock rate is only "
                    f"known to {lo:.3f}-{hi:.3f} GHz, so the entry clock's "
                    f"high bits cannot be identified (the record keeps 24 "
                    f"bits, a window of {1 << LO_BITS} cycles). Fix: capture "
                    f"every warp (consecutive warps start closer) or "
                    f"capture 'detailed'",
                    {"smid": sm, "gap_ns": gap, "ghz_band": [lo, hi]})
            r["entry_clock"] = c_prev = _window(r["entry_lo24"], c_prev + mid * gap)
            t_prev = t0


def check_entries(groups, ghz):
    """Re-derive each rebuilt entry clock: its low 24 bits are the stored ones and each gap to
    the previous warp on its SM matches the timer gap at ``ghz`` within UNWRAP_TOL. Refuses
    ``ktime_identity_gate`` otherwise."""
    for sm, pts in groups.items():
        order = sorted(pts, key=lambda p: p[1])
        for k, (r, t0, _t1, _d) in enumerate(order):
            c = r["entry_clock"]
            if c & LO_MASK != r["entry_lo24"]:
                raise KtimeError("ktime_identity_gate", f"lifetime: warp {r['warp']}'s rebuilt entry clock {c} does not carry its stored low 24 bits {r['entry_lo24']:#x}")
            if k and ghz is not None:
                pr, pt0 = order[k - 1][0], order[k - 1][1]
                off = c - pr["entry_clock"] - ghz * (t0 - pt0)
                if abs(off) > UNWRAP_TOL:
                    raise KtimeError("ktime_identity_gate", f"lifetime: on SM {sm} warp {r['warp']}'s rebuilt entry clock is {off:.0f} cycles off its timer (more than {UNWRAP_TOL}): a wrong 2^24 window")


def align_records(records, arch, ref=None):
    """Rebuild each warp's entry clock, then fit one ns/cycle slope with one intercept per SM
    from every entry and exit (timer, clock) pair. Clocks are the independent variable (the
    timer is quantized), centered per SM so epochs never touch the slope; one cycle offset per
    SM is then added, so no duration or within-SM placement depends on frequency accuracy."""
    from . import timebase

    live = [r for r in records if r.get("exit_id") and "entry_lo24" in r]
    rate = clock_rate(arch)
    if not live:
        return rate
    tick = globaltimer_tick_ns(arch)
    # ``ref``: a caller's unwrap reference (the dual copy shares the direct records' epoch).
    if ref is None:
        ref = timebase.unwrap_ref(r["timers"][1] for r in live)
    groups = {}
    for r in live:
        t0 = timebase.unwrap(r["timers"][0], ref) - ref
        t1 = timebase.unwrap(r["timers"][1], ref) - ref
        d = (r["clocks"][1] - r["clocks"][0]) & 0xffffffff
        groups.setdefault(r["smid"], []).append((r, t0, t1, d))
    for r, t0, t1, _d in (p for ps in groups.values() for p in ps):
        if t1 < t0:
            raise KtimeError("ktime_identity_gate", f"lifetime: warp {r['warp']}'s exit timer {r['timers'][1]:#x} precedes its entry timer {r['timers'][0]:#x}: a corrupt record")
    g0, g_lo, g_hi, g0_source = unwrap_rate([p for ps in groups.values() for p in ps], arch)
    rebuild_entries(groups, g0, g_lo, g_hi)
    fits = []
    for sm, pts in sorted(groups.items()):
        clock_ref = pts[0][0]["entry_clock"]
        values = []
        for r, t0, t1, d in pts:
            c0 = r["entry_clock"] - clock_ref
            values += [(r, c0, t0), (r, c0 + d, t1)]
        mc = fsum(c for _, c, _ in values) / len(values)
        mt = fsum(t for _, _, t in values) / len(values)
        xx = fsum((c - mc) ** 2 for _, c, _ in values)
        xt = fsum((c - mc) * (t - mt) for _, c, t in values)
        cs = [c for _, c, _ in values]
        ts = [t for _, _, t in values]
        fits.append(dict(sm=sm, pts=pts, values=values, mc=mc, mt=mt, xx=xx, xt=xt,
                         clock_ref=clock_ref, span=max(cs) - min(cs),
                         tspan=max(ts) - min(ts)))
    # Select on clock spread where a nominal sizes it, else on the timer: points within a few
    # ticks cannot identify a frequency.
    if rate["body"] is not None:
        min_span = FIT_TICKS * tick * rate["body"]
        usable = [g for g in fits if g["span"] >= min_span]
    else:
        min_span = None
        usable = [g for g in fits if g["tspan"] >= FIT_TICKS * tick]
    xx = fsum(g["xx"] for g in usable)
    xt = fsum(g["xt"] for g in usable)
    measured = xx > 0 and xt > 0
    if not measured and rate["body"] is None:
        raise KtimeError(
            "ktime_selection",
            f"lifetime capture: no SM's warp entries and exits span "
            f"{FIT_TICKS} global-timer ticks ({tick} ns each), so the SM "
            f"clock rate cannot be fitted, and {arch} has no measured "
            f"nominal clock to fall back on. Fix: capture more or longer "
            f"warps, or capture 'detailed'",
            {"arch": arch, "warps": len(live)})
    ghz = xx / xt if measured else rate["body"]
    if not g_lo <= ghz <= g_hi:
        # A rate outside the band the windows were chosen under means they may be wrong.
        raise KtimeError("ktime_identity_gate", f"lifetime: the fitted SM clock rate {ghz:.3f} GHz is outside the {g_lo:.3f}-{g_hi:.3f} GHz the entry clocks were rebuilt under ({g0_source or 'no rate'})")
    check_entries(groups, ghz)
    per_sm, residuals = [], []
    first = None
    for g in fits:
        # Quantize the intercept once, keeping integer clock gaps between this SM's warps.
        offset = round(ghz * g["mt"] - g["mc"])
        err = [(t - g["mt"]) - (c - g["mc"]) / ghz for _, c, t in g["values"]]
        residuals.extend(e * e for e in err)
        for r, t0, t1, d in g["pts"]:
            entry = r["entry_clock"]
            r["t0_cy"] = entry - g["clock_ref"] + offset
            r["raw_clocks"] = [entry & 0xffffffff, (entry + d) & 0xffffffff]
            r["clock_end"] = r["raw_clocks"][1]
            first = r["t0_cy"] if first is None else min(first, r["t0_cy"])
        per_sm.append(dict(smid=g["sm"], n=len(g["pts"]),
            ghz=g["xx"] / g["xt"] if g in usable and g["xt"] > 0 else None,
            clock_ref=g["clock_ref"] & 0xffffffff, origin_cy=offset,
            span_cycles=g["span"], span_ns=g["tspan"],
            residual_rms_ns=sqrt(fsum(e * e for e in err) / len(err))))
    for r in live:
        r["t0_ns"] = ref + r["t0_cy"] / ghz
        r["t_exit_ns"] = r["t0_ns"] + (r["clocks"][1] - r["clocks"][0]) / ghz
        r["t0_cy"] -= first
    for s in per_sm:
        s["origin_cy"] -= first
    values = [s["ghz"] for s in per_sm if s["ghz"] is not None]
    rate.update(mean=ghz if measured else None, body=ghz,
        n=sum(len(g["pts"]) for g in usable) if measured else 0, warps=len(live),
        body_source="within-SM entry and exit clock/globaltimer fit" if measured else "nominal fallback: insufficient within-SM spread",
        method="within_sm_entry_exit_fit" if measured else "nominal_fallback",
        alignment="one cycle offset per SM; constant common frequency",
        entry_clock="rebuilt per SM from the stored low 24 bits, the entry timer and the rate",
        unwrap_ghz=g0, unwrap_band=[g_lo, g_hi],
        unwrap_source=g0_source or f"no rate: every rate in {GHZ_RANGE[0]}-{GHZ_RANGE[1]} GHz picks the same window",
        per_sm=per_sm, spread=max(values) - min(values) if values else None,
        residual_rms_ns=sqrt(fsum(residuals) / len(residuals)),
        rule="pooled within-SM regression of globaltimer on clock over entry and exit pairs; raw cycle differences within each SM",
        tick_ns=tick, minimum_fit_span_cycles=min_span)
    return rate
