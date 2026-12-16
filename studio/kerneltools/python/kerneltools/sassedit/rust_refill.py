"""Rust's plan for Optimize's whole-kernel refill in the original order (KBOX_SCHED_RUST=on).

reschedule.py plans such a request with the Python engine, unless this switch is on. Then Rust answers it, and its
words reach the cubin only when every check of ``judge`` passes them. Whatever Rust refuses, whatever a
check does not pass and whatever raises goes to the Python planner, as if the switch were off. Each request logs one
line that says which engine answered and why, so the fallbacks can be counted. The line holds numbers, engine names
and finding kinds (docs/sched/SASS_SCHED_RS.md lists its fields), never SASS or a kernel name.

With KBOX_SCHED_RUST=shadow Python answers and rust_shadow.py compares the two engines."""
from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import sys
import time

from rsi_core import ctrl as _ctrl

SWITCH = "KBOX_SCHED_RUST"
#: what starts each line, so a log can be searched for them
TAG = "[sched-rust]"
#: the largest kernel this refill or the shadow comparison hands to Rust. Both engines were measured on kernels up to
#: this size, and a solve checks the whole kernel many times, so a larger one goes to Python
MAX_ROWS = 3000
_ENGINE = "sched_rs"
#: what names a place by its distance from the row in the decoder's text
_DISTANCE = re.compile(r"(?:@!?U?P\w+ )?(?:RET\.REL|LEPC)\b")
_REUSE = re.compile(r"\.reuse\b")


def setting() -> str:
    """``on``, ``shadow`` or ``off``, which is also what an unknown value means."""
    value = os.environ.get(SWITCH)
    return value if value in ("on", "shadow") else "off"


def prewarm(arch: str, mode: str) -> None:
    """Load what Rust's first plan of ``mode`` needs, where the switch asks for it, so that a forked worker inherits
    it. The caller holds the engine lock. Nothing raises: a request meets the same error and goes to Python."""
    if setting() == "off":
        return
    from sass_sched import rs_backend
    with contextlib.suppress(Exception):
        rs_backend.check_fill(mode)
        rs_backend.ensure_ready()
        rs_backend.prewarm(arch, mode)
        rs_backend.prewarm_decoder(arch)


def log(line: dict) -> None:
    with contextlib.suppress(OSError, ValueError):      # the log's pipe is closed
        print(TAG, json.dumps(line, sort_keys=True), file=sys.stderr, flush=True)


class NoVerdict(Exception):
    """Python's preserve step could not say whether the given words are sound."""


def whole_kernel(cubin: bytes, kernel, rows, arch: str) -> bool:
    """Whether ``rows`` ((index, text, 16 bytes)) are every instruction of ``kernel``, each with a text that says what
    the cubin's own word says. Rust reads the cubin, branch targets included, and Python's checks read the texts, so
    both must be about the same instructions. The texts are nvdisasm's, which applies relocations. The decoder here does
    not, so a kernel with a relocated jump goes to Python."""
    encs = [enc for _i, _at, enc in _cubin.CubinText(cubin).instructions(kernel)]
    if [bytes(r[2][:16]) for r in rows] != encs:
        return False
    sm = int("".join(filter(str.isdigit, arch)))
    own = _sched.decode_texts([int.from_bytes(enc, "little") for enc in encs], sm)
    return all(_agree(r[1], text, 16 * r[0]) for r, text in zip(rows, own, strict=True))


def _agree(listed: str, own: str, pc: int) -> bool:
    """Whether the two texts of the row at ``pc`` say the same, spacing, reuse hints and nvdisasm's notes aside.
    nvdisasm names the address in a RET.REL or an LEPC, the decoder the distance to it."""
    a, b = (" ".join(_REUSE.sub("", _common.NVDISASM_ANNOT_RE.sub(" ", t.split(";")[0])).split()).replace(" ,", ",")
            for t in (listed, own))
    if not _DISTANCE.match(b):
        return a == b
    (head, _, at), (own_head, _, distance) = a.rpartition(" "), b.rpartition(" ")
    try:
        # a RET.REL of distance 0 reads as its own pc (scheduler_targets), so that number could mean either: refused
        return head == own_head and int(distance, 0) != pc and int(at, 0) == pc + int(distance, 0)
    except ValueError:          # a label the listing left unresolved
        return False


def plan(cubin: bytes, kernel, rows, arch: str, mode: str, force: bool) -> dict | None:
    """Rust's plan for ``rows``, the whole ``kernel`` in its own order, in plan_kernel_schedule's shape, or None where
    Python must plan the request. ``force`` ships valid control words as they are, as the Python planner does."""
    line = {"arch": arch, "preset": mode, "rows": len(rows)}
    start = time.thread_time()
    try:
        found, line["why"] = _plan(cubin, kernel, rows, arch, mode, force)
    except (Exception, SystemExit) as e:    # noqa: BLE001 - the Python planner answers instead
        found, line["why"] = None, type(e).__name__     # never its text, which can quote an instruction
    line.update(answer="rust" if found else "python", cpu=round(time.thread_time() - start, 4))
    if found:
        line.update(tier=found["tier"], cycle_delta=found["cycle_delta"])
    log(line)
    return found


def _plan(cubin, kernel, rows, arch, mode, force):
    """(the plan or None, why it is that one)."""
    _sched.stall_on_path(required=True)
    from sass_sched import rs_backend
    rs_backend.check_fill(mode)     # a preset Rust does not fill goes to Python before any work is done
    if len(rows) > MAX_ROWS:
        return None, f"over {MAX_ROWS} rows"
    if not whole_kernel(cubin, kernel, rows, arch):
        return None, "the listing is not the whole kernel as the cubin holds it"
    texts = [r[1] for r in rows]
    words = [int.from_bytes(r[2][:16], "little") for r in rows]
    # as the Python planner judges them, without reuse flags; a DEPBAR's bits there are none (YIELD.md), and Rust
    # compares them with the cubin
    given = [w if _reschedule._is_depbar(t) else w & ~_ctrl.REUSE_MASK for t, w in zip(texts, words)]
    his = [w >> 64 for w in given]

    # Rust's first context of a preset reads the Python engine's tables, which a fill on another thread changes
    with _sched._ENGINE_LOCK:
        engine, _why = _sched.load_scheduler(arch, mode)    # it refuses here what it refuses for a Python plan
        if engine is None:
            return None, "no Python scheduler for the checks"
        rs_backend.ensure_ready()
        sound = _legal(texts, his, rows) and not any(rs_backend.verify_words(
            arch, mode, given, elf=cubin, reference=given, origin=list(range(len(given))), compiled_own=False))
        # Rust's verifier asks more than Python's preserve step and can give up, so where the answer turns on it, only
        # that step may call the given words broken: a forced request keeps sound words, and a schedule that is no
        # shorter replaces only broken ones
        if force and (sound or _python_holds(texts, his, rows, arch, mode)):
            kept = _as_plan("preserve-identity", his, his, False)
            verdict, kept["judged"] = judge(cubin, rows, given, arch, mode)
            return (kept, "valid as given") if passes(verdict) else (None, verdict)

        fill, fresh, regenerated, closed = rs_backend.fill_words(arch, mode, words, elf=cubin, any_refusal=True)
        if fresh is None:
            why = {"refused": dict(rs_backend.refusal_classes(fill.hazards, fill.barrier_hazards,
                                                              fill.infeasibilities))}
            return None, dict(why, fail_closed=list(closed)) if closed else why
        if any((a ^ b) & ~_ctrl.CTRL_MASK for a, b in zip(words, fresh, strict=True)):
            return None, "a word changed outside its control bits"
        filled = _as_plan("fill-rebar" if regenerated else "fill", [w >> 64 for w in fresh], his, not sound)
        if filled["cycle_delta"] >= 0 and not force and (sound or _python_holds(texts, his, rows, arch, mode)):
            return _as_plan("preserve-identity", his, his, False), "no shorter schedule"    # the cubin stays as it was
        verdict, filled["judged"] = judge(cubin, rows, fresh, arch, mode)
        return (filled, "shorter" if sound else "repaired") if passes(verdict) else (None, verdict)


def _python_holds(texts, his, rows, arch, mode) -> bool:
    """Whether Python's preserve step passes the given words, as it would for this request with the switch off."""
    n = len(rows)
    asked = _sched.plan_kernel_schedule(texts, his, [16 * r[0] for r in rows], list(range(n)), (0, n - 1), arch,
                                        rungs="preserve", mode=mode)
    if asked["status"] == "ok":
        return True
    if any(str(d).startswith("preserve: ") for d in asked.get("detail") or ()):
        return False
    raise NoVerdict


def _legal(texts, his, rows) -> bool:
    """The preserve step's two checks beside its verifiers: no reserved scoreboard, no illegal stall and yield."""
    from sass_sched.words import InvalidScoreboard, assert_legal_encoding, check_barrier_indices
    try:
        check_barrier_indices(his)
        assert_legal_encoding(texts, [_ctrl.get(h, "stall", hi=True) for h in his],
                              [_ctrl.get(h, "yield", hi=True) for h in his], addrs=[16 * r[0] for r in rows],
                              trusted_unresolved_bra=True)      # the rows are nvdisasm's listing of the cubin
    except (InvalidScoreboard, AssertionError):
        return False
    return True


def _as_plan(tier, new, his, baseline_invalid) -> dict:
    return {"status": "ok", "engine": _ENGINE, "tier": tier, "baseline_invalid": baseline_invalid, "his": list(new),
            "stalls": [_ctrl.get(h, "stall", hi=True) for h in new],
            "yields": [_ctrl.get(h, "yield", hi=True) for h in new],
            "cycle_delta": _sched._stall_sum(new) - _sched._stall_sum(his), "notes": []}


def judge(cubin: bytes, rows, fresh, arch: str, mode: str, step=lambda _name, fn, *a, **kw: fn(*a, **kw)) -> tuple:
    """What each check says of ``fresh``, the words planned for ``rows``: ``clean``, ``unavailable`` or the findings by
    kind. They are Rust's verifier, both of Python's, and the one for the barriers of ptxas that no verifier asks for.
    Beside it, those words' bytes with verify_emitted's whole answer, which the emission step would ask for again.
    ``step(name, fn, ...)`` runs each check, for a caller that times them."""
    from sass_sched import rs_backend
    texts, addrs = [r[1] for r in rows], [16 * r[0] for r in rows]
    words = [int.from_bytes(r[2][:16], "little") for r in rows]
    encs = [w.to_bytes(16, "little") for w in fresh]
    own = step("check_output", rs_backend.verify_words, arch, mode, fresh, elf=cubin, reference=words,
               origin=list(range(len(words))), compiled_own=False)
    timing = step("python_timing_check", _sched.verify_emitted, texts, encs, addrs, arch, mode,
                  reference=(texts, [w >> 64 for w in words], addrs), reference_words=words)
    boards = step("python_barrier_check", _sched.verify_written, texts, fresh, addrs, arch, mode)
    waits = step("python_waits_check", _sched.refill_losses, texts, words, fresh, addrs, arch, mode)
    verdict = {"own_check": dict(rs_backend.refusal_classes(*own, ())) or "clean",
               "python_timing": (dict(collections.Counter(f[0] for f in timing["findings"]))
                                 if timing["status"] == "hazards" else timing["status"]),
               "python_barriers": ("unavailable" if isinstance(boards, str)
                                   else dict(rs_backend.refusal_classes((), boards, ())) or "clean"),
               "python_waits": ("unavailable" if isinstance(waits, str)
                                else dict(collections.Counter(rule for rule, *_rest in waits)) or "clean")}
    return verdict, (encs, timing)


def passes(verdict: dict) -> bool:
    return all(v == "clean" for v in verdict.values())


# imported last: import cycles are harmless
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import reschedule as _reschedule  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
