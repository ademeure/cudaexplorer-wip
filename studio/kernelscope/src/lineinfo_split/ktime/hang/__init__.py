"""ktime ``capture_mode="hang"``: a timeline that survives a hang (docs/KTIME_PLAN.md D15).

The detailed timeline keeps stamps in registers until the exit block, so a hung warp leaves
nothing. Here every stamp is stored the moment it is taken and the record's identity at entry;
KernelBox's ``salvage`` reads the buffer while the kernel hangs and after the watchdog kills it.

The store: ``CS2R Rt, SR_CLOCKLO`` (64-bit: SR_CLOCKLO wraps in 2.1 s on B300), then a plain
``STG.E.64`` read-armed on the kit's scoreboard. The address and stamp pairs are fresh registers
above the kernel's ceiling and the descriptor a never-named uniform pair. Never USTGR: a release
store would order the kernel's own traffic and could hide the race being debugged.

The record (dense slots by global warp index): u32 meta ``[smid, exit_id, flags, warp, launched,
left_1 .. left_n]`` padded to 8 bytes, then u64 clocks: entry clock, entry global timer, each
point's slots, one per EXIT. A loop point keeps its last firing, which is how the live reads
tell a livelock from a deadlock.

``analyze`` reads the final bytes and the live reads: a warp is ``never_started``, ``exited``,
``progressing`` (its record changed between the last two reads) or ``stuck``; a bracket whose
pre stamp is the warp's newest is the wait it is in.

capture builds and runs a capture, kit owns the stores and the record layout, analysis
reads the record back.
"""
from .kit import (CS2R64_FLOOR, ENTRY_SLOT, FLAG_ENTERED, GT_SLOT, GUARD_READ_FLOOR, LAUNCHED_WORD,
                  LOP3_RESULT_FLOOR, RULES, SITE_LOST, VOTE_RESULT_FLOOR, HangKit, HangLayout,
                  PAIR_KINDS, WAIT_KINDS, point_sites, choose_kit, emit_exits, emit_points,
                  launched_lanes, plan_layout, raise_note, section_spans, section_untimed,
                  site_kit)
from .analysis import analyze, decode, headline, listed_headline, recheck
from .capture import (DEFAULT_SNAPSHOTS, DEFAULT_TIMEOUT_S, DispatchDeadline, HangPreview, build,
                      dispatch_wait, document, preview, run)
from . import analysis, capture, kit

# ktime/memo.py admits pickled classes by __module__: keep the hang classes under the name records
# were written with.
for _mod in (kit, analysis, capture):
    for _cls in [v for v in vars(_mod).values()
                 if isinstance(v, type) and v.__module__ == _mod.__name__]:
        _cls.__module__ = __name__
del _mod, _cls
