"""Rust's scheduler beside the page's planner, for the record only (KBOX_SCHED_RUST=shadow).

Optimize plans a whole kernel's control words with the Python engine (reschedule.py). Before Rust's words may take
their place (rust_refill.py), this mode answers three questions on real requests: is Rust faster, are its schedules as
short, and do the checks pass them? For each whole-kernel refill in the original order it also runs Rust's fill,
judges Rust's words with the checks that would gate them, and logs one line of counts. Python's words ship,
and nothing here can change or fail the request. It does add its own time to it, so a kernel over
rust_refill.MAX_ROWS is only counted.

The line holds numbers, engine names and finding kinds (docs/sched/SASS_SCHED_RS.md lists its fields). It holds no
SASS and no kernel name, because a kernel is its owner's."""
from __future__ import annotations

import time


def record(cubin: bytes, kernel, rows, arch: str, mode: str, plans) -> None:
    """Compare the engines on ``rows`` ((index, text, 16 bytes) of ``kernel`` in ``cubin``, in its own order) and log
    the line. ``plans`` holds each plan Python made for the request, in order, with its CPU seconds."""
    line = {"arch": arch, "preset": mode, "rows": len(rows)}
    try:
        line["python"] = [{"cpu": round(cpu, 4), "status": plan["status"], "tier": plan.get("tier"),
                           "cycle_delta": plan.get("cycle_delta")} for plan, cpu in plans]
        # an infeasible plan keeps the preserve step's refusal only in its detail
        line["python_refused_input"] = bool(plans[0][0].get("baseline_invalid")) or any(
            str(d).startswith("preserve: ") for d in plans[0][0].get("detail") or ())
        if len(rows) > _rust_refill.MAX_ROWS:
            line["skipped"] = f"over {_rust_refill.MAX_ROWS} rows"
        elif not _rust_refill.whole_kernel(cubin, kernel, rows, arch):
            line["skipped"] = "the listing is not the whole kernel as the cubin holds it"
        else:
            line["rust"] = {"cpu": {}, "would_ship": False}
            compare(line["rust"], cubin, rows, arch, mode, plans)
    except (Exception, SystemExit) as e:    # noqa: BLE001 - a comparison never costs the person their request
        line["error"] = type(e).__name__    # never its text, which can quote an instruction
    _rust_refill.log(line)


def compare(out: dict, cubin: bytes, rows, arch: str, mode: str, plans) -> None:
    """Run and judge Rust on ``rows``, filling ``out`` step by step, so that an error keeps what came before it."""
    from sass_sched import rs_backend
    rs_backend.check_fill(mode)
    words = [int.from_bytes(r[2][:16], "little") for r in rows]

    def step(name, fn, *args, **kwargs):
        """``fn``'s answer, with the CPU seconds of this thread, where all of both engines' work here runs."""
        start = time.thread_time()
        try:
            return fn(*args, **kwargs)
        finally:
            out["cpu"][name] = round(time.thread_time() - start, 4)

    # Rust's first context of a preset reads the Python engine's tables, which a fill on another thread changes
    with _sched._ENGINE_LOCK:
        step("setup", _rust_refill.prewarm, arch, mode)
        # the preserve step's question, on the words as given
        timing, boards = step("check_input", rs_backend.verify_words, arch, mode, words, elf=cubin, reference=words,
                              origin=list(range(len(words))), compiled_own=False)
        out["input_refused"] = dict(rs_backend.refusal_classes(timing, boards, ()))
        fill, fresh, regenerated, closed = step("fill", rs_backend.fill_words, arch, mode, words, elf=cubin,
                                                any_refusal=True)
        out["barriers"] = "regenerated" if regenerated else "kept"
        if fresh is None:
            out["refused"] = dict(rs_backend.refusal_classes(fill.hazards, fill.barrier_hazards,
                                                             fill.infeasibilities))
            out["fail_closed"] = list(closed)         # with one of these, fill_cubin would not rerun on Python
            return
        high = [w >> 64 for w in fresh]
        out["cycle_delta"] = _sched._stall_sum(high) - _sched._stall_sum([w >> 64 for w in words])
        # against the words Python filled, since a preserved plan is the input without its reuse bits
        filled = next((p for p, _cpu in plans if p["status"] == "ok" and not p["tier"].startswith("preserve")), None)
        out["rows_as_python"] = sum(a == b for a, b in zip(high, filled["his"])) if filled else None
        verdict, _judged = _rust_refill.judge(cubin, rows, fresh, arch, mode, step)
        out.update(verdict, would_ship=_rust_refill.passes(verdict))


# imported last: import cycles are harmless
from kerneltools.sassedit import rust_refill as _rust_refill  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
