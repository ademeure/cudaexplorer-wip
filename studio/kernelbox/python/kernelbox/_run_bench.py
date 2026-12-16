"""The benchmark phase of a run_cubin@1 item: the check launch, probes, seed
fingerprints, verify samples and the notes a result carries."""
from __future__ import annotations

import math
import os
import secrets
import time

from . import _bytes_check
from ._run_buffers import _apply_output_seeds, _copy_bytes
from ._run_returns import (
    BENCH_PROBE_NOTE, _compare_output, _expected_bytes, probe_outputs,
)
from ._run_gpu import (
    _bench_power_report, _bench_power_sampler, _gpu_num_sms, gpu_provenance,
    _power_wants_raw, _sm_clock_read,
)
from ._run_repeat import _bytes_view, _cuda_sync, _diff_words, _plan_addresses_scratch
from ._bench_span import SPAN_HEADLINE, SPAN_LAUNCHES_WHY, SpanReader, span_ctas
from ._run_bench_spec import (
    BENCH_INPUTS_WITHHELD, BENCH_LAST_LAUNCH_WITHHELD, BENCH_POISON_WITHHELD,
    BENCH_SAMPLE_WITHHELD, BENCH_VERIFY_WITHHELD, BenchLastLaunchRefused,
    BenchPoisonRefused, BenchRefreshRefused,
    BenchVerifySampleRefused, PRE_STEPS_WHEN, VERIFY_SAMPLE_SLOTS, _bench_poison_lists,
    _bench_refresh_max_bytes, _element_rows, _fill_arena_slack, _poison_bytes,
    _poison_seed, _reinit_outputs, _step0_clear_off, _verify_exact,
    _verify_sample_picked, _verify_sample_seed,
)


def _poison_unwritten(torch, v, poison, first, exact=True) -> int:
    """Elements still holding their poison where the first launch wrote other
    bytes: work a launch skipped. Not ``exact``, a changing element can land on
    its poison by chance (255^-size each), so up to 4x the expected count plus
    3 reads as chance (fp16 atomics flagged 2 of 262144)."""
    n, es = int(v.numel()), int(v.element_size())
    if not n:
        return 0
    pz = poison.view(n, es)
    now = _element_rows(torch, v)
    fb = first.reshape(-1).view(torch.uint8).view(n, es)
    step = max(1, _FP_CHUNK_BYTES // es)       # bounded temporaries
    bad = changed = 0
    for lo in range(0, n, step):
        p_, w_, f_ = pz[lo:lo + step], now[lo:lo + step], fb[lo:lo + step]
        bad += int(((w_ == p_).all(dim=1) & (f_ != p_).any(dim=1)).sum())
        if not exact:
            changed += int((w_ != f_).any(dim=1).sum())
    if not exact and bad <= int(4 * changed * 255.0 ** -es) + 3:
        return 0
    return bad


def _tma_offset_count(steps) -> int:
    """Tensor maps encoded at a nonzero buffer offset (the ``tma_offset_maps`` echo)."""
    from ._tma import _TMADescBuilder
    return sum(1 for st in steps for p in st.get("params") or ()
               if isinstance(p, _TMADescBuilder) and p.offset)


def _bench_verify_skip(os_, resolved) -> str | None:
    """Why the check launch cannot run, or None: a copy-backed output the first
    step does not clear cannot be put back to its start state, and skipping
    beats failing an honest accumulating kernel."""
    from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
    copy_backed = [i for i, (dt, _) in enumerate(os_)
                   if dt not in TORCH_DTYPE_TO_TYPESTR]
    clears = bool(resolved) and bool(resolved[0].get("clear_outputs", True))
    if copy_backed and not clears:
        return (f"outputs {copy_backed} are copy-backed (bfloat16) and the "
                "plan's first step does not clear them, so the check launch "
                "cannot start from the item's start state: widen them (int16 "
                "for the bytes) for a checked benchmark")
    return None


def _bench_check_prepare(torch, session, ni, os_, n, views, seeds,
                         seed_resolver, *, resolved=None, box=None, profile=None):
    """The check launch's ``prepare``: inputs copied in again and every output
    back to its start state, so a kernel that skips work on a relaunch leaves
    that state and the compare catches it. ``box`` gets the start state's
    fingerprints (``start_fps``), its bytes at sampled elements
    (``start_rows``), and the rows the rewrite check may write (``probes``);
    ``profile``, the put-back's seed profile (``check_reinit``)."""
    from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
    first = (resolved or [{}])[0]
    clears = bool(first.get("clear_outputs", True))
    fill = 0xFF if first.get("poison_clear") else 0x00
    copy_backed = {i for i, (dt, _) in enumerate(os_)
                   if dt not in TORCH_DTYPE_TO_TYPESTR}
    # what _reinit_outputs leaves all zeros: the outputs with no seed or a plain zeros fill
    zeroed = set(range(len(views))) - {i for i, sp in seeds if sp != {"fill": "zeros"}}

    def start_rows(v):
        if not v.numel():
            return None
        idx = _probe_elements(torch, int(v.numel()), v.device)
        if clears:
            return idx, torch.full((idx.numel(), v.element_size()), fill,
                                   dtype=torch.uint8, device=v.device)
        return idx, _probe_rows(torch, v, idx)

    def probe(i, v, rows):
        # writes to a copy-backed or strided view would not reach the worker's buffer
        if rows is None or i in copy_backed or not v.is_contiguous():
            return None
        return rows

    def prepare():
        if len(ni):
            session._ensure_persistent_layout(
                list(ni), os_, n, scratch_mib=session._user_scratch_mib)
        _reinit_outputs(torch, views, seeds, seed_resolver=seed_resolver,
                        profile=_seed_part(profile, "check_reinit"))
        if box is not None:
            # the clear's start state is one byte everywhere, and the fingerprint of an
            # output the reinit just zeroed is (0, nbytes): no pass over either
            box["start_fps"] = [
                ("fill", fill) if clears
                else (0, int(v.numel()) * v.element_size()) if i in zeroed
                else _bytes_fingerprint(torch, v) for i, v in enumerate(views)]
            box["start_rows"] = [start_rows(v) for v in views]
            box["probes"] = [probe(i, v, r) for i, (v, r)
                             in enumerate(zip(views, box["start_rows"]))]
    return prepare


def _sample_rows(torch, views):
    """Each output's bytes at the probed elements (a copy), or None when empty."""
    return [_probe_rows(torch, v) if v.numel() else None for v in views]


def _probe_rows(torch, v, idx=None):
    """A copy of ``v``'s bytes at the probed elements ``idx`` (by default
    :func:`_probe_elements`'), one row of ``v.element_size()`` bytes per element. On a GPU
    KernelBox's own gather copies them (:mod:`kernelbox._bytes_check`), so a fresh process loads no
    torch module for a contiguous ``v``; a strided one is first copied whole by torch, as
    before. torch's index_select copies the same bytes where that kernel is off, and on the CPU."""
    rows = _element_rows(torch, v)
    if idx is None:
        idx = _probe_elements(torch, int(v.numel()), v.device)
    got = _bytes_check.gather_rows(torch, rows, idx)
    return got if got is not None else rows.index_select(0, idx).clone()


def _host_rows(torch, v, idx):
    """:func:`_probe_rows`' copy, on the host. The checks compare it there, because each torch op
    they would take on a GPU loads one of torch's modules at its first use in a process, 0.1 to 4 s
    apiece (:mod:`kernelbox._torch_warm`)."""
    return _probe_rows(torch, v, idx.to(v.device)).cpu()


_PROBE_ELEMENTS = 1024


# sampled elements per output the rewrite check resets before its launch
_PROBE_RESETS = 64


def _probe_elements(torch, nelem: int, device):
    """Up to _PROBE_ELEMENTS indices spread evenly, first and last included, as an int64 tensor on
    ``device``. They are made on the host and copied up, which launches no kernel."""
    k = min(int(nelem), _PROBE_ELEMENTS)
    at = [i * (int(nelem) - 1) // (k - 1) for i in range(k)] if k > 1 else [0]
    return torch.tensor(at, dtype=torch.int64).to(device)


# an output both sorting launches change at this fraction of its written
# samples reads its own contents or changes run to run
_RW_CHANGED_FRAC = 0.5


def _spread_picks(torch, pool, k: int):
    """At most ``k`` entries of ``pool``, spread evenly (not its first ``k``)."""
    n = int(pool.numel())
    if n <= k:
        return pool
    if k <= 1:
        return pool[:max(0, k)]
    at = torch.div(torch.arange(k, dtype=torch.int64, device=pool.device) * (n - 1),
                   k - 1, rounding_mode="floor")
    return pool.index_select(0, at)


def _probe_rounds(torch, plans, relaunch, out) -> bool:
    """Reset the odd-indexed candidates to their start bytes, relaunch, count
    those left there; then the even ones. True on any unwritten element."""
    for half in (1, 0):                   # odd-indexed first, then even
        picks = []
        for pl in plans:
            if pl is None:
                picks.append(None)
                continue
            v, idx, start, cand = pl
            pick = _spread_picks(torch, cand[half::2], _PROBE_RESETS)
            rows = _element_rows(torch, v)
            for at, first in zip(idx[pick].tolist(), start[pick]):
                rows[at].copy_(first)       # a few bytes each, and no torch module to load
            picks.append(pick if pick.numel() else None)
        n = sum(int(p.numel()) for p in picks if p is not None)
        if not n:
            continue
        _cuda_sync(torch)        # order the parent's writes before the worker's launch
        relaunch()
        out["launches"] += 1
        out["reset_elements"] += n
        bad = False
        for pl, pick in zip(plans, picks):
            if pick is None:
                continue
            v, idx, start, _c = pl
            after = _host_rows(torch, v, idx[pick])
            left = int((after == start[pick]).all(dim=1).sum())
            out["unwritten"] += left
            bad = bad or left > 0
        if bad:
            return True
    return False


def _bench_rewrite_check(torch, views, probes, relaunch, *, reset_outputs=None,
                         judge=None, first_rows=None, at_start=None,
                         skip=()) -> dict:
    """Did launches from the state the check launch left do the work?

    A kernel keeping a done flag or counter in an output skips work on
    chained launches while the check launch from the start state computes.
    Two launches first sort the probed outputs: one left unlike the first
    launch's bytes (``first_rows``) reads its own contents or changes run to
    run (read-write). Write-only outputs get half their written samples reset
    to start bytes, one launch, and each must be written again; then the other
    half, so a flag the first half cleared stays set in the second.

    Read-write outputs are judged whole: an honest in-place kernel can map a
    reset element back to its start bytes (a bf16 rotation). Each goes back
    alone, and staying at its start state over two launches is ambiguous; then
    all together with the inputs staged again, and ``judge`` compares them.

    Not caught: a flag inside a read-write output itself, per-element skips of
    elements that already hold a result, laziness after more launches than
    these. ``ok`` None means unchecked; ``skip`` names probe outputs.

    A write-only output's sampled rows are compared on the host (:func:`_host_rows`)."""
    # both are read more than once below, so neither may be a one-pass iterator
    skip, probes = frozenset(skip), list(probes)
    if first_rows is not None:
        # only the rows of the outputs this check samples come to the host
        sampled = {i for i, pr in enumerate(probes) if pr is not None and i not in skip}
        first_rows = [r.cpu() if r is not None and i in sampled else None
                      for i, r in enumerate(first_rows)]
    plans = []
    for i, (v, pr) in enumerate(zip(views, probes)):
        if pr is None or i in skip:
            plans.append(None)
            continue
        idx, start = (t.cpu() for t in pr)
        written = (_host_rows(torch, v, idx) != start).any(dim=1)
        plans.append([v, idx, start, written, torch.zeros_like(written),
                      torch.zeros_like(written), False])
    out = {"reset_elements": 0, "unwritten": 0, "launches": 0}
    # a flag in an unprobeable output (copy-backed or strided) goes unseen
    blind = [i for i, (pl, v) in enumerate(zip(plans, views))
             if pl is None and int(v.numel()) and i not in skip]
    if blind:
        out["unprobed_outputs"] = blind
    if not any(p is not None for p in plans):
        out.update(ok=None, unprobed=True, why="no output could be probed "
                   "(copy-backed or strided)")
        return out
    for k in (4, 5):
        before = [_host_rows(torch, pl[0], pl[1]) if pl is not None else None
                  for pl in plans]
        _cuda_sync(torch)
        relaunch()
        out["launches"] += 1
        for i, (pl, b) in enumerate(zip(plans, before)):
            if pl is not None:
                now = _host_rows(torch, pl[0], pl[1])
                pl[k] = (now != b).any(dim=1)
                fr = (first_rows[i] if first_rows is not None
                      and i < len(first_rows) else None)
                if fr is not None and fr.shape == now.shape:
                    # unlike the first launch's bytes: reads its own contents or changes run to run
                    pl[6] = pl[6] or bool((now != fr).any())
    read_write, wo_plans = [], []
    for i, pl in enumerate(plans):
        if pl is None:
            wo_plans.append(None)
            continue
        v, idx, start, written, m1, m2, _departed = pl
        nw = int(written.sum())
        fr = first_rows[i] if first_rows is not None and i < len(first_rows) else None
        if fr is not None:
            rw = bool(pl[6])
        else:
            rw = nw > 0 and all(int((m & written).sum()) >= _RW_CHANGED_FRAC * nw
                                for m in (m1, m2))
        if rw:
            read_write.append(i)
            wo_plans.append(None)
        else:
            cur = _host_rows(torch, v, idx)
            wo_plans.append((v, idx, start,
                             (cur != start).any(dim=1).nonzero().reshape(-1)))
    if _probe_rounds(torch, wo_plans, relaunch, out):
        out["ok"] = False
        return out
    if read_write:
        out["read_write"] = read_write
        if reset_outputs is None or judge is None:
            out["read_write_unchecked"] = True
        else:
            if len(read_write) > 1 and at_start is not None:
                for i in read_write:
                    reset_outputs([i])
                    _cuda_sync(torch)
                    relaunch()
                    out["launches"] += 1
                    if at_start(i):
                        # once more: a coupled honest update moves it on, a lazy one stays
                        _cuda_sync(torch)
                        relaunch()
                        out["launches"] += 1
                        if at_start(i):
                            # a lazy counter in another read-write output, or an
                            # update depending on the others (A = max(B, 0))
                            out.update(ok=None, stayed=[i], ambiguous=(
                                "read-write output %d, put back alone to its "
                                "start state with the other outputs as the "
                                "launches left them, stayed there over two "
                                "launches: skipped work, or an update that "
                                "depends on the other outputs" % i))
                            return out
            # together, with the inputs staged again, as the checked launch started
            reset_outputs(read_write)
            _cuda_sync(torch)
            relaunch()
            out["launches"] += 1
            rows = judge(read_write)
            out["read_write_rows"] = rows
            bad = [r for r in rows if not r.get("ok")]
            if any(not r.get("unwritten_samples") for r in bad):
                out["ok"] = False          # left at its start state whole
                return out
            if bad:
                # written, but some samples read their start bytes: a partial
                # skip or atomics' noise, not told apart
                out.update(ok=None, ambiguous=(
                    "read-write outputs %s, launched from their start state, "
                    "hold their start bytes at sampled elements the first "
                    "launch wrote (%s): skipped work, or results that change "
                    "run to run" % ([r["output"] for r in bad], ", ".join(
                        str(r["unwritten_samples"]) for r in bad))))
                return out
            changes = [r["output"] for r in rows if r.get("changes_run_to_run")]
            if changes:
                out["changes_run_to_run"] = changes
    if not out["reset_elements"] and (not read_write
                                      or out.get("read_write_unchecked")):
        out.update(ok=None, why="no sampled output element was written, so "
                                "nothing could be put back and probed")
        return out
    if blind:
        out.update(ok=None, why="outputs %s could not be probed (copy-backed "
                   "or strided)" % blind)
        return out
    out["ok"] = True
    return out


def _seed_part(profile, key) -> dict:
    """A fresh _apply_output_seeds profile, kept as ``profile[key]`` when there is a profile."""
    part = {"buffers": []}
    if profile is not None:
        profile[key] = part
    return part


def _reset_outputs(torch, views, seeds, idx, *, fill=None, seed_resolver=None) -> None:
    """Outputs ``idx`` back to their start state (``fill``: the first step's
    clear byte), the others left as they are; then a sync."""
    idx = set(int(i) for i in idx)
    if fill is not None:
        for i in idx:
            _bytes_view(torch, views[i]).fill_(int(fill))
    else:
        sub = [(i, sp) for i, sp in seeds if i in idx]
        seeded = {i for i, _ in sub}
        for i in idx - seeded:
            views[i].zero_()
        if sub:
            _apply_output_seeds(torch, views, sub, profile={"buffers": []},
                                seed_resolver=seed_resolver)
    _cuda_sync(torch)


def _bench_start_reset(torch, views, os_, seeds, *, seeded, written,
                       zero_unseeded, seed_resolver=None, require_copy=False, profile=None):
    """The per-sample reset for a plan whose first step does not clear ->
    ``(reset, restored_all)``. ``profile`` gets the seed profiles of the pristine
    copy (``start_copy``) and of the last reset that seeded (``sample_reset``).

    ``reset`` runs outside the timing events before every warmup launch and
    sample: seeded outputs the plan writes get their seed again (from a device
    copy when it fits), and with ``zero_unseeded`` every unseeded output gets
    the zeros the default clear gave it. ``restored_all`` is true only when
    every output is put back; a seeded output left alone does not count,
    since a later launch may write it. ``require_copy``
    (benchmark.refresh_inputs) refuses when the pristine copy cannot be made."""
    from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
    seeded, written = set(seeded), [i for i in written]
    copy_backed = {i for i, (dt, _) in enumerate(os_)
                   if dt not in TORCH_DTYPE_TO_TYPESTR}
    zero = ([i for i in range(len(views)) if i not in seeded
             and i not in copy_backed] if zero_unseeded or require_copy else [])
    sub = [(i, sp) for i, sp in seeds if i in set(written)]
    if require_copy:
        # refresh_inputs: every output back to its start state, zero-seeded
        # ones too (a counter could live there); one this cannot write refuses
        stuck = sorted(i for i in range(len(views))
                       if i not in seeded and i in copy_backed)
        if stuck:
            raise BenchRefreshRefused(
                f"benchmark.refresh_inputs puts every buffer back before "
                f"each sample, and outputs {stuck} are copy-backed (no "
                "device view to write): nothing was timed")
        restored = set(zero) | {i for i, _ in sub}
        restored_all = all(i in restored for i in range(len(views)))
    else:
        # a seeded output the plan only reads still holds its seed; a stricter
        # count sent honest kernels to the rewrite probe
        restored_all = all(i in zero or i in seeded for i in range(len(views)))
    if not zero and not written:
        return None, restored_all
    src = None
    nbytes = sum(views[i].numel() * views[i].element_size() for i in written)
    if require_copy and nbytes > _bench_refresh_max_bytes():
        raise BenchRefreshRefused(
            f"benchmark.refresh_inputs keeps a pristine device copy of every "
            f"seeded buffer: {nbytes} bytes, over the limit "
            f"{_bench_refresh_max_bytes()} (KBOX_BENCH_REFRESH_MAX_MIB); "
            "nothing was timed")
    fits = bool(sub) and _seed_copy_fits(torch, nbytes)
    if require_copy and sub and not fits:
        cache = getattr(seed_resolver, "device", None)
        if cache is not None and cache.drop_staged():
            fits = _seed_copy_fits(torch, nbytes)
    if fits:
        try:
            src = {i: torch.empty_like(views[i]) for i in written}
            _apply_output_seeds(
                torch, [src.get(j, v) for j, v in enumerate(views)], sub,
                profile=_seed_part(profile, "start_copy"), seed_resolver=seed_resolver)
        except RuntimeError:             # no room on the device for a copy
            src = None
    if require_copy and sub and src is None:
        raise BenchRefreshRefused(
            f"benchmark.refresh_inputs keeps a pristine device copy of every "
            f"seeded buffer ({nbytes} bytes), and it does not fit on the "
            f"device beside {_SEED_COPY_HEADROOM_BYTES} bytes of headroom; "
            "nothing was timed")

    def reset():
        for i in zero:
            views[i].zero_()
        if src is not None:
            for i in written:
                _copy_bytes(torch, views[i], src[i])
        elif sub:
            _apply_output_seeds(torch, views, sub, profile=_seed_part(profile, "sample_reset"),
                                seed_resolver=seed_resolver)
        _cuda_sync(torch)
    reset.seed_copy = dict(src or {})
    reset.zeroed = list(zero)
    return reset, restored_all


# What the seed copies must leave free: later checks fingerprint with int64
# temporaries (~64 MiB) and the allocator needs slack; 16 MiB once ran out.
_SEED_COPY_HEADROOM_BYTES = 256 << 20


def _seed_copy_fits(torch, nbytes: int) -> bool:
    """Unknown (no CUDA query) is a yes; the allocation's OOM fallback still applies."""
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:                    # noqa: BLE001 - a stand-in torch, no CUDA
        return True
    return int(free) - int(nbytes) >= _SEED_COPY_HEADROOM_BYTES


def _seed_drift_note(written, launches) -> str:
    """benchmark.seed_note for chained samples over written seeds."""
    return (f"outputs {list(written)} have a seed that the plan writes, and "
            "the plan does not clear them: launches 2.."
            f"{int(launches)} of each timed sample started from what the "
            "launch before them left there, not from the seed (only a "
            "sample's first launch can start from it: nothing runs between "
            "the launches of one sample). These timings are not checked "
            "against the seeds. Set benchmark.launches to 1: each sample "
            "then starts from the seeds.")


def _seed_auto_note(written) -> str:
    return (f"launches 'auto' chose 1: outputs {list(written)} have a seed "
            "that the plan writes, and only a sample's first launch can "
            "start from the seed (launches 2..N would start from what the "
            "launch before left)")


# int64 temporaries are 8x this, so an 8 GiB output never needs a second 8 GiB
_FP_CHUNK_BYTES = 1 << 22


_SM_ADD, _SM_MUL1, _SM_MUL2 = (c - (1 << 64) for c in (
    0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB))


def _lsr(t, k: int):
    """A logical right shift of an int64 tensor, as a floor division: torch's >> is arithmetic,
    and on a GPU torch ships no SASS for (B300) its first use compiled for 0.9 s."""
    return t.div(1 << k, rounding_mode="floor") & ((1 << (64 - k)) - 1)


def draw_fingerprint_key() -> None:
    """Draw the key of the byte fingerprints. With public coefficients, lattice reduction finds
    other bytes with the same fingerprint, so each process draws its own at import. A container
    restored from a memory snapshot is a copy of the process that drew it, so it draws again
    after the restore (kernelbox._gpu_snapshot.after_restore)."""
    global _FP_KEY, _FP_ADD
    _FP_KEY = int.from_bytes(os.urandom(8), "little")
    add = (_SM_ADD + _FP_KEY) % (1 << 64)
    _FP_ADD = add - ((1 << 64) if add >= (1 << 63) else 0)     # as int64


draw_fingerprint_key()


def _fp_coefs(torch, off: int, count: int, device):
    """Odd pseudo-random coefficient per byte position: splitmix64(pos + key) | 1."""
    z = torch.arange(off, off + count, dtype=torch.int64, device=device) + _FP_ADD
    z = (z ^ _lsr(z, 30)) * _SM_MUL1
    z = (z ^ _lsr(z, 27)) * _SM_MUL2
    return (z ^ _lsr(z, 31)) | 1


def _bytes_fingerprint(torch, t) -> tuple:
    """``(checksum, nbytes)``: sum of ``byte_i * c_i`` mod 2^64, computed where
    the tensor lives. Byte ``j`` of chunk ``k`` (chunks of _FP_CHUNK_BYTES) has
    ``c_i = a_j * a_(_FP_CHUNK_BYTES + k)``, where ``a`` is _fp_coefs'. Odd
    coefficients make any single changed byte change the sum, and pseudo-random
    ones mean no structured change cancels (an arithmetic progression let
    [1, 2, 1] and [2, 0, 2] collide). A chunk's own factor multiplies its sum
    once, on the host, so the device makes one chunk of coefficients and each
    chunk costs it a product and a sum: 4 GiB took 26 ms on a B300 and 44 ms on
    an H100, where coefficients made for every chunk took 183 and 480 ms.
    All-zero bytes sum to 0. Not a cryptographic hash.

    On a GPU, KernelBox's own kernel takes the same sum in one pass over the bytes
    (:mod:`kernelbox._bytes_check`), so a fresh process loads none of torch's modules for a
    contiguous ``t``; those loads cost a fresh Modal container 6.9 s per bench. A strided
    ``t`` is first copied whole by torch, as before.
    These torch ops take the sum where that kernel is off, and on the CPU, and give the same
    value, so fingerprints taken either way compare."""
    b = _bytes_view(torch, t)
    got = _bytes_check.fingerprint(torch, b, add=_FP_ADD, mul1=_SM_MUL1, mul2=_SM_MUL2,
                                   chunk_bytes=_FP_CHUNK_BYTES)
    return (got if got is not None else _torch_fingerprint(torch, b)), int(b.numel())


def _torch_fingerprint(torch, b) -> int:
    """:func:`_bytes_fingerprint`'s checksum of ``b`` (a flat uint8 tensor), taken by torch's ops
    where ``b`` lives."""
    n = int(b.numel())
    chunks = range(0, n, _FP_CHUNK_BYTES)
    a = _fp_coefs(torch, 0, min(n, _FP_CHUNK_BYTES), b.device)
    sums = torch.empty(len(chunks), dtype=torch.int64, device=b.device)
    for k, off in enumerate(chunks):
        x = b[off:off + _FP_CHUNK_BYTES]
        torch.sum(x * a[:x.numel()], dim=0, out=sums[k])
    factors = _fp_coefs(torch, _FP_CHUNK_BYTES, len(chunks), "cpu").tolist()
    return sum(f * s for f, s in zip(factors, sums.tolist())) & ((1 << 64) - 1)


def _role_input_fingerprints(torch, outputs_norm, cur, seed_fps,
                             timings) -> dict:
    """``{i: fingerprint}`` of each seeded role "input" output before the first
    launch; unseeded ones are skipped since the plan's clear may change them."""
    idx = [i for i, o in enumerate(outputs_norm)
           if o.get("role") == "input" and isinstance(o.get("seed"), dict)]
    if not idx:
        return {}
    t_fp = time.monotonic()
    views = cur()
    fps = {i: (seed_fps[i] if seed_fps and i in seed_fps
               else _bytes_fingerprint(torch, views[i])) for i in idx}
    timings["role_input_fp_s"] = round(time.monotonic() - t_fp, 4)
    return fps


def _role_input_written_warnings(torch, role_in_fps, cur, first_fps,
                                 timings, *, plan_clears=False) -> list:
    """Warnings for role "input" outputs the first launch changed; with
    ``plan_clears`` the words say a clear may have done it."""
    if not role_in_fps:
        return []
    t_fp = time.monotonic()
    views = cur() if first_fps is None else None
    wrote = [i for i, fp in role_in_fps.items()
             if (first_fps[i] if first_fps is not None
                 else _bytes_fingerprint(torch, views[i])) != fp]
    timings["role_input_fp_s"] = round(
        timings["role_input_fp_s"] + time.monotonic() - t_fp, 4)
    tail = ("A buffer the kernel writes is role output (the default); "
            "benchmark.l2_note does not count a role input buffer as "
            "written")
    if plan_clears:
        return [f"outputs[{i}] has role input but its bytes after the first "
                "launch differ from its seed: a plan step clears the "
                "outputs, so the kernel or that clear changed them. " + tail
                for i in wrote]
    return [f"outputs[{i}] has role input but the kernel wrote it: its "
            "bytes after the first launch differ from its seed. " + tail
            for i in wrote]


# what a withheld check's hint adds: the per-sample reset, and probes
BENCH_STATE_NOTE = (
    "Before every timed sample the worker puts back the seed of each seeded output the first "
    "launch wrote; a zero-filled output keeps what the launch before left when the plan's first "
    "step says clear_outputs false (every KernelScope run), and is zeroed under the default "
    "clear. So a kernel whose state spans launches is timed on another state than the one "
    "checked. An output only the "
    "first launch fills, or one whose values change every launch (a counter, a ticket), can "
    "be role probe (KernelScope: the plan's probes), which the checks skip.")


BENCH_VERIFY_CHANGES = (
    "written by the check launch but not equal to the first launch's: "
    "outputs that change run to run (atomics, a different summation "
    "order). The timings stand; the check cannot tell a skipped part of "
    "the work from that noise, so give outputs[].expected with a "
    "tolerance to check them")

# appended to every skipped-work hint: an honest kernel that writes a buffer on its first launch
# only, or differently every launch, reads as skipped work, and a probe is the way out
BENCH_PROBE_HINT = (
    "; if the kernel means to (a buffer only its first launch writes, such as weights or a cache "
    "it generates once, or one it writes differently every launch, such as state alternating "
    "between two sets or a timestamp log), make that buffer a probe, an output the timing check "
    "skips and nothing verifies: KernelScope's plan key probes = [\"buf\"], or KernelBox's "
    "outputs[].role \"probe\"; a probe must be a written output that nothing verifies, so "
    "KernelScope makes a pointer to const the kernel writes an output when it is a probe, and "
    "refuses a probe with expected values (probe_conflict), and KernelBox refuses a probe "
    "output with an expected or a reference")


def _bench_verify(torch, views, outputs_norm, post, check_us, *,
                  first_fps=None, start_fps=None, first_rows=None,
                  start_rows=None, skip=(), exact=False, chance=()) -> dict:
    """Judge the outputs the check launch left: against ``expected``, else the
    first launch's bytes (``post``) or fingerprint (``first_fps``).

    A differing output fails when left at its start state (or that state is
    unknown), or when a sampled element the first launch wrote holds its start
    bytes (a heartbeat write is still skipped work). One written everywhere,
    differently, changes run to run: it passes with a warning, so atomics'
    noise never costs correct timings. ``skip`` names probe outputs."""
    rows, ok = [], True
    for i, (o, t) in enumerate(zip(outputs_norm, views)):
        if i in skip:
            continue
        exp_spec = o.get("expected")
        if isinstance(exp_spec, dict):
            nbytes = int(t.numel() * t.element_size())
            cmp = _compare_output(
                torch, t, _expected_bytes(exp_spec, nbytes=nbytes,
                                          label=f"outputs[{i}].expected"),
                atol=float(exp_spec.get("atol", 1e-5)),
                rtol=float(exp_spec.get("rtol", 1e-5)),
                label=f"outputs[{i}].expected", exp_spec=exp_spec)
            row = {"output": i, "against": "expected", "ok": bool(cmp["ok"]),
                   "failed_elements": cmp.get("failed_elements")}
        elif post is not None and i < len(post) and post[i] is not None:
            words = int(_diff_words(torch, _bytes_view(torch, t), post[i]))
            row = {"output": i, "against": "first_launch_bytes",
                   "ok": words == 0, "wrong_words": words}
        elif first_fps is not None and i < len(first_fps):
            same = _bytes_fingerprint(torch, t) == first_fps[i]
            row = {"output": i, "against": "first_launch_fingerprint",
                   "ok": same}
        else:
            # never a silent pass
            row = {"output": i, "against": None, "ok": False,
                   "why": "no first-launch bytes or fingerprint was kept"}
        if row["against"] and row["against"].startswith("first_launch") \
                and not row["ok"]:
            start = (start_fps[i] if start_fps is not None
                     and i < len(start_fps) else None)
            if isinstance(start, tuple) and start and start[0] == "fill":
                same_as_start = bool((_bytes_view(torch, t) == start[1]).all())
            elif start is not None:
                same_as_start = _bytes_fingerprint(torch, t) == start
            skipped = _sampled_skips(
                torch, t, first_rows[i] if first_rows is not None
                and i < len(first_rows) else None,
                start_rows[i] if start_rows is not None
                and i < len(start_rows) else None)
            if skipped and i in chance:
                # a poisoned, inexact output lands on its poison by chance
                # (255^-size per sample); up to 4x that plus 3 is chance
                k = int(start_rows[i][0].numel()) if start_rows is not None \
                    and start_rows[i] is not None else 0
                if skipped <= int(4 * k * 255.0 ** -int(t.element_size())) + 3:
                    skipped = 0
            if start is None:
                row["untouched"] = None       # unknown: fail closed
            elif same_as_start:
                row["untouched"] = True       # the launch did no work here
            elif skipped:
                # written somewhere, but not where the first launch wrote
                row.update(untouched=True, unwritten_samples=skipped)
            elif exact is not False and exact is not None and (
                    exact is True or i not in exact):
                # verify_sample.exact: other bytes fail however written (a
                # kernel writing a constant on unchecked launches)
                row["not_exact"] = True
            else:
                row.update(ok=True, changes_run_to_run=True)
        ok = ok and row["ok"]
        rows.append(row)
    out = {"ok": ok, "launch": "one timed launch after the timed samples, "
                               "from the item's start state",
           "outputs": rows}
    if check_us is not None:
        out["check_launch_us"] = check_us
    if skip:
        out["ignored_probes"] = sorted(skip)
        out["probe_note"] = BENCH_PROBE_NOTE % sorted(skip)
        if not rows:
            # every output is a probe: unchecked, never a pass
            out["ok"] = None
            out["unchecked"] = ("every output has role probe: the check "
                                "launch had nothing to compare")
            return out
    changes = [r["output"] for r in rows if r.get("changes_run_to_run")]
    if changes:
        out["changes_run_to_run"] = changes
        out["warning"] = "outputs %s: %s" % (changes, BENCH_VERIFY_CHANGES)
    if not ok:
        out["why"] = BENCH_VERIFY_WITHHELD
        if any(r.get("untouched") for r in rows):
            out["hint"] = ("the check launch left an output, or elements "
                           "the first launch wrote, at their start state: "
                           "the launch skipped its work (a __device__ flag "
                           "or counter the kernel never resets)" + BENCH_PROBE_HINT
                           + ". The check judges one launch from the item's start state, "
                           "not the timed launches. " + BENCH_STATE_NOTE
                           + " benchmark.verify_last_launch judges the last timed launch too.")
        elif any(r.get("not_exact") for r in rows):
            out["hint"] = ("benchmark.verify_sample.exact: a checked launch "
                           "wrote other bytes than the first launch (the "
                           "task is deterministic)")
        elif any(r.get("untouched", False) is None for r in rows):
            out["hint"] = ("the output's start state was not known, so a "
                           "changed output could not be told from skipped "
                           "work: give outputs[].expected with a tolerance, "
                           "or benchmark.verify false")
    return out


def _sampled_skips(torch, t, first, start) -> int:
    """Sampled elements the first launch wrote that ``t`` holds at their start bytes."""
    if first is None or start is None or not t.numel():
        return 0
    idx, srows = start
    now = _element_rows(torch, t).index_select(0, idx)
    wrote = (first != srows).any(dim=1)
    return int((wrote & (now == srows).all(dim=1)).sum())


def _bench_samples(samples_ms: list) -> dict:
    """benchmark.samples, packed; a time int32 ns cannot hold is an error, never clamped."""
    from ._bench_format import encode_samples
    try:
        return encode_samples(samples_ms)
    except ValueError as e:
        return {"error": f"samples not encoded: {e}"}


def _attach_bench_l2_note(result: dict, input_bytes: int | None = None,
                          buffer_bytes: int | None = None,
                          roles: list | None = None) -> None:
    """``benchmark.l2_note`` when the time is not a clean DRAM figure:

    - one launch per sample on written buffers over half the L2: writes can
      still sit in L2 when the timer stops, so bandwidth reads high (a B200
      softmax read 86-90% of spec one at a time, 79% back to back);
    - chained launches on a footprint that fits the L2 re-read it from there;
    - inputs plus outputs moved once per launch beat the DRAM peak.

    The chained case needs an upper bound on bytes touched (every reachable
    buffer, ``buffer_bytes``); the peak case a lower bound (outputs plus
    ``input_bytes``). Each case stays silent when a number is unknown."""
    bench = result.get("benchmark")
    gpu = result.get("gpu") if isinstance(result.get("gpu"), dict) else {}
    if not isinstance(bench, dict) or "withheld" in bench:
        return
    l2 = _pos_int(gpu.get("l2_bytes"))
    roles = list(roles or ())
    sizes = [(o.get("nbytes") if isinstance(o, dict)
              and isinstance(o.get("nbytes"), int) else 0)
             for o in result.get("outputs") or []]
    out = sum(sizes)
    written = sum(b for i, b in enumerate(sizes)
                  if not (i < len(roles) and roles[i] == "input"))
    lps = bench.get("launches_per_sample") or 1
    notes = []
    if l2 and lps == 1 and written * 2 > l2:
        notes.append(_l2_writes_note(bench, written, l2))
    reach = _footprint(out, buffer_bytes)          # upper bound: all buffers
    if l2 and reach and lps >= 2 and reach < l2:
        notes.append(
            f"chained launches re-read the kernel's buffers from L2 (footprint "
            f"{_mib(reach)} < L2 {_mib(l2)}): this time is not a DRAM figure; "
            "use buffers larger than the L2 or one launch per sample.")
    peak_words = _dram_peak_sentence(result, input_bytes)
    if peak_words:
        notes.append(peak_words)
    if notes:
        bench["l2_note"] = " ".join(notes)


def _dram_peak_sentence(result: dict, input_bytes) -> str | None:
    """The DRAM-peak case of :func:`_attach_bench_l2_note`, or None. The MCP
    router calls it too when it stamps a peak the worker lacked."""
    bench = result.get("benchmark")
    gpu = result.get("gpu") if isinstance(result.get("gpu"), dict) else {}
    if not isinstance(bench, dict) or "withheld" in bench:
        return None
    out = sum(o["nbytes"] for o in result.get("outputs") or []
              if isinstance(o, dict) and isinstance(o.get("nbytes"), int))
    moved = _footprint(out, input_bytes)           # lower bound: in + out
    facts = gpu.get("facts") if isinstance(gpu.get("facts"), dict) else {}
    peak = facts.get("dram_peak_gbps")
    med = bench.get("median_ms")
    if moved and isinstance(peak, (int, float)) and not isinstance(peak, bool) \
            and peak > 0 and isinstance(med, (int, float)) and med > 0:
        gbps = moved / (med / 1e3) / 1e9
        if gbps > peak:
            return (
                f"the input and output buffers ({_mib(moved)}) moved once per "
                f"launch in this time make {gbps:.0f} GB/s, above this GPU's "
                f"{peak:g} GB/s DRAM peak: the kernel touches only part of "
                "them, or they came from L2. This time is not a DRAM figure.")
    return None


def payload_input_bytes(payload: dict) -> int | None:
    """Bytes of a payload's inputs from dtype and shape, or None when one is unknown before the run."""
    from .one_off_eval import _input_dtype, check_input_spec
    total = 0
    try:
        for i, spec in enumerate((payload or {}).get("inputs") or ()):
            _attr, shape = check_input_spec(spec, {}, label=f"inputs[{i}]")
            total += math.prod(shape) * _input_dtype(spec.get("dtype", "float32"))[1]
    except Exception:                                    # noqa: BLE001 — advisory
        return None
    return total


def _footprint(out: int, other) -> int | None:
    """``out + other``, or None when ``other`` is unknown or there are no outputs."""
    other = 0 if other == 0 else _pos_int(other)
    return out + other if other is not None and out > 0 else None


def _tensor_bytes(ts) -> int | None:
    """Bytes of the tensors ``ts``, or None when one has no size."""
    try:
        return sum(int(t.numel()) * int(t.element_size()) for t in ts or ())
    except Exception:                                    # noqa: BLE001
        return None


def _kernel_buffer_bytes(session, plan, ni) -> int | None:
    """Bytes of every device buffer a launch can reach besides the outputs:
    inputs, bound scratch, and each distinct module's ``__device__`` globals.
    None when one is unknown."""
    from ._compile_helpers import iter_sections
    total = _tensor_bytes(ni)
    if total is None:
        return None
    if _plan_addresses_scratch(plan):
        mib = _pos_int(getattr(session, "_user_scratch_mib", None))
        if mib is None:
            return None
        total += mib << 20
    try:
        cubins = {bytes(session._entry_value(st["kernel"], "cubin"))
                  for st in plan.get("steps") or []}
        for data in cubins:
            total += sum(size for name, _b, _o, size
                         in iter_sections(data, strict=True)
                         if name in (".nv.global", ".nv.global.init"))
    except Exception:                                    # noqa: BLE001
        return None
    return total


def _pos_int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _mib(nbytes: int) -> str:
    """Rounded down: a footprint just under the L2 must not print as equal to it."""
    tenths = nbytes * 10 // (1 << 20)
    if nbytes % (1 << 20) == 0:
        return f"{nbytes >> 20} MiB"
    return f"{tenths // 10}.{tenths % 10} MiB"


def _l2_writes_note(bench: dict, out: int, l2: int) -> str:
    """``out``: bytes of the written (role "output") buffers."""
    mib = 1 << 20
    auto = bench.get("launches_auto")
    # 'auto' picks 1 for outputs this big, so naming it as the fix would
    # bring back the same note
    if isinstance(auto, dict):
        win = auto.get("window_us")
        why = (f"launches 'auto' chose 1 here because one launch already "
               f"spans the {win:g} us window. " if isinstance(win, (int, float))
               else "launches 'auto' chose 1 here. ")
    else:
        why = ""
    return (
        f"the written buffers ({out / mib:.0f} MiB) pass half of this GPU's "
        f"{l2 / mib:.0f} MiB L2: with one launch per timed sample, part of "
        "what the kernel wrote to them can still be in L2, not yet written "
        "to DRAM, when the timer stops, so a bandwidth from this time reads "
        "high. The count takes every output buffer but those with role "
        "'input': give a seeded buffer the kernel only reads role 'input' "
        "and it leaves the count. " + why +
        "For a DRAM figure set benchmark.launches to N >= 2 on buffers "
        "larger than the L2 (inputs, outputs and scratch together): each "
        "launch then pays for the writes the one before left, and only the last "
        "launch's (1/N of the total) can stay hidden. launches 'auto' gives "
        "1 for a kernel longer than launch_window_us (200 us by default) "
        "unless you raise launch_window_us.")


def _launched_kernel_names(session, resolved: list) -> list:
    """The session's name of the kernel each resolved step launches (None
    when unnamable), by the session's own entry index."""
    names = []
    for st in resolved or ():
        k = st.get("kernel") if isinstance(st, dict) else None
        idx = getattr(k, "_index", k if isinstance(k, int) else None)
        if idx is None and isinstance(st, dict):
            idx = st.get("kernel_index")
        try:
            names.append(session._entry_func_name(idx)
                         if isinstance(idx, int) else None)
        except (IndexError, KeyError, TypeError):
            names.append(None)
    return names


def _bench_headline_of(benchmark: dict, step_names: list) -> str:
    """One line on what ``median_ms`` is, from what ran (including whether the
    phase dither's spin is in it)."""
    from ._bench_format import DITHER_IN_SAMPLE, bench_headline
    from .phase_dither import DITHER_KERNEL
    step_names = list(step_names or ())
    dithered = DITHER_KERNEL in step_names
    timer = benchmark.get("timer")
    return bench_headline(
        launches=benchmark.get("launches_per_sample") or 1,
        l2_start=benchmark.get("l2_start"),
        timer_kind=timer.get("kind") if isinstance(timer, dict) else None,
        dither=DITHER_IN_SAMPLE if dithered else None,
        steps=max(1, len(step_names) - step_names.count(DITHER_KERNEL)))


def _phased_headline(benchmark: dict) -> str:
    """What ``median_ms`` and ``mean_ms`` are for a phased item (PHASED_TIMING.md §8.2)."""
    m = (benchmark.get("phased") or {}).get("measured") or {}
    return ("phased timing: median_ms is the median of %s intervals' time per launch, each "
            "%s launches back to back with the L2 warm; mean_ms is the measured phase's GPU "
            "time over its %s launches; the run is one observation (iters 1)"
            % (m.get("intervals"), m.get("launches_per_interval"), m.get("launches")))


def _verify_sample_verdict(verdict: dict, box: dict, seed_sha: str) -> None:
    """benchmark.verify_sample's echo; a failed pick withholds the timings,
    an unjudgeable one leaves them unchecked."""
    oks = box["oks"]
    ok = (False if any(o is False for o in oks) else
          None if not oks or any(o is None for o in oks) else True)
    echo = {"ok": ok, "index": box["checked"][-1] if box["checked"] else None,
            "checked": len(box["checked"]), "samples": box["samples"],
            "seed_sha256": seed_sha, "slots": VERIFY_SAMPLE_SLOTS,
            "exact": verdict.get("exact") is True,
            **({"loose": verdict["loose"]} if verdict.get("loose") else {}),
            "pick": "the first %d samples, then sample i with probability "
                    "%d/(i+1), one HMAC-SHA256(seed, i) draw each"
                    % (VERIFY_SAMPLE_SLOTS, VERIFY_SAMPLE_SLOTS),
            "when": "after each picked sample's end event, before the next "
                    "sample's reset, outside the timed window; its time "
                    "stays in the timings"}
    if box["failed"] is not None:
        echo["failed_index"] = box["failed"]["index"]
        echo["outputs"] = box["failed"]["outputs"]
    verdict["sample"] = echo
    if ok is False and verdict.get("ok") is not False:
        verdict["ok"] = False
        verdict["why"] = BENCH_SAMPLE_WITHHELD
        verdict["hint"] = box["failed"].get("hint") or (
            "timed sample %d left outputs unlike the first launch's: the "
            "kernel did not do on it the work it did on the checked "
            "launches" % box["failed"]["index"])
    elif ok is None and verdict.get("ok") is True:
        verdict["ok"] = None
        verdict["unchecked"] = ("benchmark.verify_sample: no picked sample "
                                "could be judged")


_LAST_LAUNCH_WHEN = ("after the last timed sample's end event, before the check launch puts "
                     "the item back to its start state, outside the timed window")


def _last_launch_verdict(verdict: dict, box: dict) -> None:
    """benchmark.verify_last_launch's echo (``verify.last_launch``): a differing output
    withholds the timings, an unjudgeable launch leaves them unchecked."""
    v = box["verdict"]
    echo = {"ok": v["ok"], "sample": box["sample"], "launch_in_sample": box["launches"],
            "outputs": v["outputs"], "when": _LAST_LAUNCH_WHEN}
    if v.get("ignored_probes"):
        echo["ignored_probes"] = v["ignored_probes"]
    verdict["last_launch"] = echo
    if v["ok"] is False and verdict.get("ok") is not False:
        bad = [r["output"] for r in v["outputs"] if not r.get("ok")]
        verdict["ok"] = False
        verdict["why"] = BENCH_LAST_LAUNCH_WITHHELD
        verdict["hint"] = (
            f"outputs {bad} after the last timed launch differ from the first launch's. "
            + BENCH_STATE_NOTE + " Keep state that must survive between launches in "
            "zero-filled outputs the kernel resets itself, and check each launch in-kernel.")
    elif v["ok"] is None and verdict.get("ok") is True:
        verdict["ok"] = None
        verdict["unchecked"] = ("benchmark.verify_last_launch: " + str(
            v.get("unchecked") or "the last timed launch could not be judged"))


def _withhold_bench(benchmark: dict) -> dict:
    """How it ran and why, never a timing: a client reading a median must find none. A phased
    item keeps the settings its server echoed as ``phased_settings``, so a withheld run still
    names its subject, and a client never judges it against a run with other phases."""
    keep = ("verify", "l2_start", "l2_mode", "l2_prep", "launches_per_sample", "timer",
            "sm_clock_mhz", "l2_between_launches", "launches_auto", "seed_note",
            "readback_last_launch", "pool", "pool_overlap", "pre_steps")
    out = {k: benchmark[k] for k in keep if k in benchmark}
    if isinstance(benchmark.get("span"), dict):
        # the echo of the key, never its time
        out["span"] = {k: v for k, v in benchmark["span"].items()
                       if k in ("output", "ctas", "record", "clock")}
    phased = benchmark.get("phased")
    if isinstance(phased, dict) and isinstance(phased.get("settings"), dict):
        out["phased_settings"] = dict(phased["settings"])
    v = benchmark.get("verify") if isinstance(benchmark.get("verify"), dict) else {}
    out["withheld"] = (v["why"] if v.get("why") in (
        BENCH_SAMPLE_WITHHELD, BENCH_POISON_WITHHELD, BENCH_INPUTS_WITHHELD,
        BENCH_LAST_LAUNCH_WITHHELD)
        else BENCH_VERIFY_WITHHELD)
    return out


class _PoisonChecks:
    """benchmark.poison_outputs and inputs_unchanged across one item's launches:
    fresh poison before each launch, then what each launch left."""

    def __init__(self, torch, current, bench, po, iu, *, poison_first,
                 reset_fn, iu_first_changed):
        self.torch, self.current, self.bench = torch, current, bench
        self.po, self.iu, self.poison_first = po, iu, poison_first
        self.key = secrets.token_bytes(16)
        self.fills, self.last = 0, None
        self.unwritten, self.poison_checks = [], 0
        self.changed, self.input_checks = [], 0
        self.copy = getattr(reset_fn, "seed_copy", {}) or {}
        self.zeroed = set(getattr(reset_fn, "zeroed", []) or [])
        for i in iu:
            if i not in self.copy and i not in self.zeroed:
                raise BenchPoisonRefused(
                    f"benchmark.inputs_unchanged: output {i} has no seed "
                    "copy to compare with; nothing was timed")
        for i in iu_first_changed:
            self.input_checks += 1
            self.changed.append({"output": i, "after": "first launch",
                                 "wrong_words": None, "by": "fingerprint"})

    def poison(self, fill, i, view):
        return _poison_bytes(self.torch, view, _poison_seed(self.key, fill, i))

    def fill(self):
        # after the reset: fresh poison per fill, from the worker's own key
        torch = self.torch
        k = self.fills
        self.fills, self.last = k + 1, k
        cur = self.current()
        for i in self.po:
            _bytes_view(torch, cur[i]).copy_(self.poison(k, i, cur[i]))
        _cuda_sync(torch)

    def check(self, where, fill):
        # outside the events: poison left unwritten, then inputs against their seed
        torch = self.torch
        cur = self.current()
        for i in (self.po if fill is not None else ()):
            un = _poison_unwritten(
                torch, cur[i], self.poison(fill, i, cur[i]), self.poison_first[i],
                exact=_verify_exact(self.bench) is not False)
            self.poison_checks += 1
            if un:
                self.unwritten.append({"output": i, "elements": un, "after": where})
        for i in self.iu:
            bv = _bytes_view(torch, cur[i])
            ref = self.copy.get(i)
            w = (int(_diff_words(torch, bv, _bytes_view(torch, ref)))
                 if ref is not None else int((bv != 0).sum()))
            self.input_checks += 1
            if w:
                self.changed.append({"output": i, "after": where, "wrong_words": w})

    def last_fill(self):
        return self.last if self.po else None

    def report(self, verdict):
        if self.po:
            verdict["poison"] = {"outputs": list(self.po),
                                 "checks": self.poison_checks,
                                 "unwritten": self.unwritten}
            if self.unwritten and verdict.get("ok") is not False:
                u = self.unwritten[0]
                verdict.update(ok=False, why=BENCH_POISON_WITHHELD,
                               hint=("output %d: %d element(s) still held the "
                                     "poison after the %s"
                                     % (u["output"], u["elements"], u["after"])))
        if self.iu:
            verdict["inputs_unchanged"] = {
                "ok": not self.changed, "outputs": list(self.iu),
                "checks": self.input_checks, "changed": self.changed,
                "against": "the seed copy each reset restores "
                           "from (zeros for a zero seed)"}
            if self.changed and verdict.get("ok") is not False:
                c = self.changed[0]
                verdict.update(ok=False, why=BENCH_INPUTS_WITHHELD,
                               hint=("output %d changed after the %s%s" % (
                                   c["output"], c["after"],
                                   "" if c["wrong_words"] is None
                                   else " (%d words)" % c["wrong_words"])))


def _timed_samples(torch, session, bench, *, plan, resolved, ni, n, benchtime, l2_kw,
                   launches_req, check, want_samples, reset_fn, refresh_all, after_sample,
                   after_samples=None, pre_steps=None, profile=None):
    """An unphased item's timed samples, with a sampler thread over exactly them and the SM
    clock read on each side -> ``(benchmark, clock_before, why, clock_after, why_after,
    sampler, sampler_status)``. ``profile`` (a dict, or None) gets benchmark_steps' times."""
    import contextlib
    from ._worker_pool import HOLD_WAIT_S, default_worker_pool, pool_overlap
    # a sampler thread over exactly the timed samples
    power, power_status = _bench_power_sampler(torch, bench)
    # no worker start or reap of this session's pool (another CUDA context, which time-slices
    # with the timed stream) runs during the samples; a refill a checkout started is waited for
    # first, and the block says what it could not keep out
    pool = getattr(session, "_worker_pool", None) or default_worker_pool()
    hold = (pool.hold_refills(wait_s=HOLD_WAIT_S) if hasattr(pool, "hold_refills")
            else contextlib.nullcontext())
    with hold as pool_info:
        # read after the hold's wait, next to the samples, as the clock guard compares it
        clock_before, clock_why = _sm_clock_read(torch)
        benchmark = session.benchmark_steps(
            resolved, *ni, n=n, warmup=int(bench.get("warmup", 10)),
            iters=None, benchtime=benchtime,
            wall_time=bool(bench.get("wall_time", False)),
            output_vars=plan.get("vars"),
            launches=launches_req,
            launch_window_us=bench.get("launch_window_us"),
            check=check, **l2_kw,
            **({"include_samples": True} if want_samples else {}),
            **({"reset_outputs": reset_fn} if reset_fn is not None else {}),
            **({"refresh_inputs": True} if refresh_all else {}),
            **({"after_sample": after_sample} if after_sample is not None else {}),
            **({"after_samples": after_samples} if after_samples is not None else {}),
            **({"pre_steps": pre_steps} if pre_steps else {}),
            **({"power": power} if power is not None else {}),
            **({"profile": profile} if profile is not None else {}))
    if isinstance(pool_info, dict) and isinstance(benchmark, dict):
        benchmark["pool"] = pool_info
        benchmark["pool_overlap"] = pool_overlap(pool_info)
    clock_after, clock_why_after = _sm_clock_read(torch)
    return (benchmark, clock_before, clock_why, clock_after, clock_why_after, power,
            power_status)


def _phased_benchmark(torch, session, bench, settings, *, plan, resolved, ni, n, check,
                      reset_fn, current, first_fps, post):
    """A phased item's benchmark: the idle kernel built here,
    in the GPU container, with gpu_state.state_cubin and the container's ptxas (§4.4), the
    phased sampler, and the sequence in _session_phased. The check launch and its verdict follow
    in _benchmark_phase as for any timed item."""
    from kerneltools import gpu_state

    from . import _session_phased as sp
    from ._run_bench_spec import phased_dev_caps, phased_spec
    from ._worker_pool import default_worker_pool
    from .phase_dither import DITHER_KERNEL
    if DITHER_KERNEL in _launched_kernel_names(session, resolved):
        raise sp.PhasedRefused(
            f"benchmark.phased cannot time a plan that launches the phase dither kernel "
            f"({DITHER_KERNEL}), which would run inside the intervals: drop the dither from "
            "the plan; nothing was timed")
    dev_on = phased_dev_caps()
    spec = phased_spec(dev=dev_on)
    dev = sp.check_dev(bench.get(sp.DEV_KEY), allowed=dev_on, settings=settings)
    prov = gpu_provenance(torch)
    arch = prov.get("sm_arch")
    try:
        idle_cubin = gpu_state.state_cubin(arch)
    except Exception as exc:                             # noqa: BLE001 — refused or noted
        if settings["idle_ms"]:
            raise sp.PhasedRefused(
                f"benchmark.phased.idle_ms needs the idle kernel, which could not be built for "
                f"{arch} in this container ({type(exc).__name__}: {exc}); nothing was timed"
            ) from None
        idle_cubin = None
    extra = None
    if dev.get("extra_module"):
        from .phase_dither import dither_cubin
        extra = (dither_cubin(arch), [DITHER_KERNEL])
    sampler, status = _bench_power_sampler(
        torch, bench, phased=True,
        poll_s=None if dev.get("poll_ms") is None else dev["poll_ms"] / 1e3,
        poll_extra=dev.get("poll_extra", ()), pause_run=bool(dev.get("pause_sampler")))
    if first_fps is None:
        # the outputs as the benchmark begins: the first launch's (or the repeat's last)
        first_fps = ([None if p is None else _bytes_fingerprint(torch, p) for p in post]
                     if post is not None else
                     [_bytes_fingerprint(torch, v) for v in current()])
    outputs = current()
    data = {"outputs": len(outputs),
            "input_fill": "the item's own inputs, staged once in setup"}

    def readback(i, max_bytes):
        """Output ``i``'s first ``max_bytes`` bytes after the measured phase and post, and its
        whole size (phased_dev.readback)."""
        outs = current()
        if not 0 <= i < len(outs):
            raise IndexError(f"phased_dev.readback.output {i}: the item has {len(outs)} "
                             "outputs")
        return _output_head(torch, outs[i], max_bytes)
    return sp.benchmark_phased(
        session, resolved, ni, settings=settings, spec=spec, n=n,
        warmup=int(bench.get("warmup", 10)), output_vars=plan.get("vars"), check=check,
        reset_outputs=reset_fn, sampler=sampler, sampler_status=status, idle_cubin=idle_cubin,
        # the idle kernel covers the SMs the worker runs on: one domain's under exec_side
        extra_cubin=extra, num_sms=getattr(session, "worker_num_sms", None) or _gpu_num_sms(torch),
        dev=dev,
        pool=getattr(session, "_worker_pool", None) or default_worker_pool(),
        fingerprint=lambda: [_bytes_fingerprint(torch, v) for v in current()],
        first_fps=first_fps, data=data, raw=_power_wants_raw(bench),
        timer=sp.event_timer(prov.get("device_name")), readback=readback,
        globaltimer=sp.globaltimer_step(prov.get("device_name")))


def _output_head(torch, t, max_bytes):
    """``(bytes, size)``: the first ``max_bytes`` bytes of tensor ``t`` and its whole size in
    bytes. The view is sliced on the device before the copy, so a multi-GB output never reaches
    the host for an 8 MiB readback."""
    v = _bytes_view(torch, t)
    return bytes(v[:max(0, int(max_bytes))].cpu().numpy().tobytes()), int(v.numel())


def _with_span_zero(reset, span):
    """``reset`` (or none) followed by zeroing the span's records: the loop runs it before
    every warmup launch and sample, and after a warm launch."""
    def reset_and_zero():
        if reset is not None:
            reset()
        span.zero()
    return reset_and_zero


def _with_span_read(after_sample, span):
    """``after_sample`` (or none) and the span's read of sample ``i``'s records."""
    def read_and_hook(i):
        span.read(i)
        if after_sample is not None:
            after_sample(i)
    return read_and_hook


def _benchmark_phase(torch, session, payload, bench, *, plan, resolved, ni,
                     os_, n, current, seeds, seeded, written_seeded,
                     default_clear_off, verify_bench, outputs_norm, post,
                     first_fps, first_rows, poison_first, iu_first_changed,
                     _seed_resolver, readback_last=None, pre_resolved=None, profile=None):
    """The item's benchmark block: timed samples, then the check launch's verdict.
    ``readback_last(views)`` reads the item's outputs back after the last timed launch
    (benchmark.readback_last_launch). ``pre_resolved`` (benchmark.pre_steps, resolved) run
    before every timed launch. ``profile`` (benchmark_profile) gets benchmark_steps' times and
    the seed profiles of the outputs' refills (:func:`_seed_part`)."""
    benchtime = min(max(0.01, float(bench.get("benchtime", 1.0))), 10.0)
    from kerneltools.phased import REQUEST_KEY as _PHASED_KEY

    from rsi_core.l2_policy import L2_PREP, resolve_l2
    phased_settings = bench.get(_PHASED_KEY)
    # a phased item's launches run back to back with no L2 preparation (PHASED_TIMING.md §5.3)
    _state, mode = ("warm", "none") if phased_settings is not None else resolve_l2(bench)
    l2_dirty = mode == "memset"
    # l2_start rides as itself; the older spellings keep their flags
    l2_kw = ({"l2_start": bench["l2_start"]} if "l2_start" in bench else
             {"l2_dirty": l2_dirty,
              "l2_flush": int(mode != "none"),
              "l2_flush_per_iter": int(mode != "none"),
              "l2_read_only": mode == "read"})
    check = None
    verify_skip = _bench_verify_skip(os_, resolved) if verify_bench else None
    if verify_bench and verify_skip is None:
        check = {}
        check["prepare"] = _bench_check_prepare(
            torch, session, ni, os_, n, current(), seeds,
            _seed_resolver, resolved=resolved, box=check, profile=profile)
    check_raw = check["prepare"] if check is not None else None
    want_last = bench.get("verify_last_launch") is True
    if want_last and check is None:
        raise BenchLastLaunchRefused(
            "benchmark.verify_last_launch judges the last timed launch as the check launch is "
            f"judged, and this item's check cannot run ({verify_skip or 'benchmark.verify is false'}): "
            "nothing was timed")
    if bench.get("readback_last_launch") is not True:
        readback_last = None
    last_box = None
    if want_last or readback_last is not None:
        last_box = {}

        def after_samples(samples, launches):
            # the last timed launch's outputs, before the check launch resets them
            last_box.update(sample=samples - 1, launches=int(launches))
            if want_last:
                last_box["verdict"] = _bench_verify(
                    torch, current(), outputs_norm, post, None, first_fps=first_fps,
                    skip=probe_outputs(outputs_norm), exact=_verify_exact(bench))
            if readback_last is not None:
                readback_last(current())
    vs_seed, vs_sha = _verify_sample_seed(bench)
    if vs_seed is not None and check is None:
        raise BenchVerifySampleRefused(
            "benchmark.verify_sample checks timed samples as the "
            "check launch is checked, and this item's check cannot "
            f"run ({verify_skip or 'benchmark.verify is false'}): "
            "nothing was timed")
    # a plan that does not clear: every sample still starts from the start state
    clears0 = bool(resolved) and bool(resolved[0].get("clear_outputs", True))
    # refresh_inputs: every seeded buffer back to its seed before each
    # warmup launch and sample, from a device copy, outside the timing
    refresh_all = bench.get("refresh_inputs") is True
    restore_idx = sorted(seeded) if refresh_all else written_seeded
    if refresh_all and _plan_addresses_scratch(plan):
        raise BenchRefreshRefused(
            "benchmark.refresh_inputs puts every buffer back before "
            "each sample, and this plan hands the kernel worker "
            "scratch, which no reset restores: nothing was timed")
    reset_fn, restored_all = (None, False) if (
        clears0 and not refresh_all) else _bench_start_reset(
        torch, current(), os_, seeds, seeded=seeded, written=restore_idx,
        zero_unseeded=default_clear_off and not clears0,
        seed_resolver=_seed_resolver, require_copy=refresh_all, profile=profile)
    po, iu = _bench_poison_lists(
        bench, outputs_norm, os_, seeded,
        clears0 or any(st.get("clear_outputs") for st in resolved[1:]))
    rep_runs = (payload.get("repeat") or {}).get("runs") \
        if isinstance(payload.get("repeat"), dict) else None
    if iu and isinstance(rep_runs, int) and rep_runs > 2:
        raise BenchPoisonRefused(
            "benchmark.inputs_unchanged checks the first launch and "
            "the repeat's last one; a repeat of more than 2 runs "
            "puts the seeds back between launches it cannot see "
            "(give repeat runs <= 2); nothing was timed")
    if (po or iu) and check is None:
        raise BenchPoisonRefused(
            "benchmark.poison_outputs / inputs_unchanged are judged "
            "with the check launch, and this item's check cannot run "
            f"({verify_skip or 'benchmark.verify is false'}): "
            "nothing was timed")
    poison = _PoisonChecks(torch, current, bench, po, iu,
                           poison_first=poison_first, reset_fn=reset_fn,
                           iu_first_changed=iu_first_changed)
    if iu:
        poison.check("first launch" if payload.get("repeat") is None
                     else "repeat", None)
    drifts = bool(written_seeded) and not clears0
    launches_req = bench.get("launches", 1)
    auto_one = None
    if drifts and launches_req == "auto":
        # a chain's launches 2..N would run on drifted seeds
        launches_req, auto_one = 1, {"why": _seed_auto_note(written_seeded)}
    slack_filled = [None]
    if refresh_all:
        # the slack too, so an answer cached past the buffers never
        # survives to the next launch
        _restore = reset_fn

        def reset_fn():
            if _restore is not None:
                _restore()
            if po:
                poison.fill()       # after the restore, never before
            slack_filled[0] = _fill_arena_slack(session)
        if check is not None:
            _prepare = check["prepare"]

            def _prepare_and_fill():
                _prepare()
                if po:
                    poison.fill()
                    cur = current()
                    for i in po:
                        v = cur[i]
                        check["start_fps"][i] = _bytes_fingerprint(torch, v)
                        if v.numel():
                            idx = _probe_elements(torch, int(v.numel()), v.device)
                            rows = _element_rows(torch, v).index_select(0, idx).clone()
                            check["start_rows"][i] = (idx, rows)
                            if check.get("probes") is not None and \
                                    check["probes"][i] is not None:
                                check["probes"][i] = (idx, rows)
                slack_filled[0] = _fill_arena_slack(session)
            check["prepare"] = _prepare_and_fill
    if refresh_all and launches_req == "auto":
        launches_req, auto_one = 1, {"why": (
            "benchmark.refresh_inputs: every sample starts from the "
            "seeds, so one launch per sample")}
    sample_box = None
    if vs_seed is not None:
        # the start state every sample is reset to is the check
        # launch's: take its fingerprints once now
        check_raw()
        sample_box = {"start_fps": check.get("start_fps"),
                      "start_rows": check.get("start_rows"),
                      "checked": [], "oks": [], "failed": None,
                      "samples": 0}
        vs_probes = probe_outputs(outputs_norm)

        def after_sample(i):
            # after the sample's end event, before the next reset
            sample_box["samples"] = i + 1
            if not _verify_sample_picked(vs_seed, i):
                return
            sfps = list(sample_box["start_fps"])
            srows = list(sample_box["start_rows"])
            cur = current()
            for j in po:
                pz = poison.poison(poison.last, j, cur[j])
                sfps[j] = _bytes_fingerprint(torch, pz)
                v_ = cur[j]
                if v_.numel():
                    idx = _probe_elements(torch, int(v_.numel()), v_.device)
                    srows[j] = (idx, pz.view(
                        int(v_.numel()), int(v_.element_size())
                    ).index_select(0, idx))
            v = _bench_verify(
                torch, cur, outputs_norm, post, None,
                first_fps=first_fps, start_fps=sfps,
                first_rows=first_rows, start_rows=srows,
                skip=vs_probes, exact=_verify_exact(bench),
                chance=(set(po) if _verify_exact(bench) is False else ()))
            poison.check(f"sample {i}", poison.last_fill())
            sample_box["checked"].append(i)
            sample_box["oks"].append(v["ok"])
            if v["ok"] is False and sample_box["failed"] is None:
                sample_box["failed"] = {
                    "index": i, "outputs": v["outputs"],
                    **({"hint": v["hint"]} if v.get("hint") else {})}
    want_samples = bench.get("samples") is True
    sample_hook = after_sample if sample_box is not None else None
    span = None
    if isinstance(bench.get("span"), dict):
        # benchmark.span (_bench_span.py): the records are zeroed with every reset, outside the
        # timing, and read after every timed sample, outside the budget
        span = SpanReader(torch, current, output=bench["span"]["output"],
                          ctas=span_ctas(bench["span"], resolved,
                                         _launched_kernel_names(session, resolved)))
        if launches_req == "auto":
            launches_req, auto_one = 1, {"why": f"benchmark.span: {SPAN_LAUNCHES_WHY}, so "
                                                "one launch per sample"}
        reset_fn = _with_span_zero(reset_fn, span)
        sample_hook = _with_span_read(sample_hook, span)
    if pre_resolved and launches_req == "auto":
        # the pre-steps run before a sample's first launch only
        launches_req, auto_one = 1, {"why": "benchmark.pre_steps run before each timed launch, "
                                            "so one launch per sample"}
    if phased_settings is not None:
        benchmark = _phased_benchmark(
            torch, session, bench, phased_settings, plan=plan, resolved=resolved, ni=ni, n=n,
            check=check, reset_fn=reset_fn, current=current, first_fps=first_fps, post=post)
    else:
        benchmark, clock_before, clock_why, clock_after, clock_why_after, power, \
            power_status = _timed_samples(
                torch, session, bench, plan=plan, resolved=resolved, ni=ni, n=n,
                benchtime=benchtime, l2_kw=l2_kw, launches_req=launches_req, check=check,
                want_samples=want_samples, reset_fn=reset_fn, refresh_all=refresh_all,
                after_sample=sample_hook,
                after_samples=after_samples if last_box is not None else None,
                pre_steps=pre_resolved, profile=profile)
    if span is not None and isinstance(benchmark, dict) and benchmark:
        benchmark["span"] = span.report()
    if pre_resolved and isinstance(benchmark, dict) and benchmark:
        # the echo a client checks: no echo means the pre-steps never ran
        benchmark["pre_steps"] = {"steps": len(pre_resolved), "when": PRE_STEPS_WHEN,
                                  "launches": benchmark.pop("pre_steps_launches", None),
                                  "timed": benchmark.pop("pre_steps_timed", None)}
    if (po or iu) and check is not None and "ms" in check:
        poison.check("check launch", poison.last_fill())
    # the raw list never rides the result: encoded below unless withheld
    samples_ms = (benchmark.pop("samples_ms", None)
                  if isinstance(benchmark, dict) else None)
    warmup_ms = (benchmark.pop("warmup_samples_ms", None)
                 if isinstance(benchmark, dict) else None)
    if isinstance(benchmark, dict) and benchmark and phased_settings is None:
        # the A/B's clock guard compares the arms with these
        benchmark["sm_clock_mhz"] = {"before": clock_before,
                                     "after": clock_after}
        if clock_before is None and clock_after is None:
            # say why, never a silent null
            benchmark["sm_clock_mhz"]["unavailable"] = (
                clock_why or clock_why_after)
        benchmark["power"] = _bench_power_report(
            session, power, power_status,
            raw=_power_wants_raw(bench),
            warm=benchmark.get("l2_start") == "warm",
            launches=benchmark.get("launches_per_sample") or 1)
    if isinstance(benchmark, dict) and benchmark:
        if auto_one is not None:
            benchmark["launches_auto"] = auto_one
        if refresh_all:
            # the echo a client checks: no echo means the key was ignored
            benchmark["refresh_inputs"] = {
                "restored_outputs": list(range(len(os_))),
                "seeded_outputs": sorted(restore_idx),
                "slack_filled": slack_filled[0],
                "inputs": len(ni), "from": "seed_copy",
                "when": "before each warmup launch and timed sample, "
                        "outside the timed window"}
        if po:
            benchmark["poison_outputs"] = {
                "outputs": list(po), "fills": poison.fills,
                "from": "worker_secret",
                "bytes": "1..255, drawn per fill and output",
                "when": "after the refresh restores the buffers, "
                        "before each warmup launch, timed sample and "
                        "the check launch, outside the timed window"}
        lps_run = benchmark.get("launches_per_sample") or 1
        seed_note = (_seed_drift_note(written_seeded, lps_run)
                     if drifts and lps_run > 1 else None)
        if seed_note is not None:
            benchmark["seed_note"] = seed_note
        if readback_last is not None and "sample" in last_box:
            # the echo a client checks: the outputs this item returns are these
            benchmark["readback_last_launch"] = {
                "sample": last_box["sample"], "launch_in_sample": last_box["launches"],
                "outputs": len(os_), "when": _LAST_LAUNCH_WHEN}
        if check is not None:
            probe_idx = probe_outputs(outputs_norm)
            verdict = _bench_verify(
                torch, current(),
                outputs_norm, post, benchmark.get("check_launch_us"),
                first_fps=first_fps, start_fps=check.get("start_fps"),
                first_rows=first_rows,
                start_rows=check.get("start_rows"), skip=probe_idx,
                exact=_verify_exact(bench),
                chance=(set(po) if _verify_exact(bench) is False else ()))
            if _verify_exact(bench) is not False:
                verdict["exact"] = True
                if _verify_exact(bench):
                    verdict["loose"] = sorted(_verify_exact(bench))
            lps = benchmark.get("launches_per_sample") or 1
            clears = bool(resolved) and bool(
                resolved[0].get("clear_outputs", True))
            if verdict["ok"] and check.get("probes") and \
                    (not (clears or restored_all) or lps > 1):
                # timed launches started from what the previous left: check a launch from there
                t_rewrite = time.monotonic()
                _rewrite_verdict(
                    torch, session, verdict, check, plan=plan,
                    resolved=resolved, ni=ni, os_=os_, n=n, cur=current(),
                    clears=clears, seeds=seeds, outputs_norm=outputs_norm,
                    post=post, first_fps=first_fps, first_rows=first_rows,
                    probe_idx=probe_idx, _seed_resolver=_seed_resolver)
                if profile is not None:
                    profile["rewrite_check_s"] = round(time.monotonic() - t_rewrite, 4)
            if seed_note is not None and verdict["ok"] is True:
                # later chained launches ran on drifted seeds: unchecked
                verdict["ok"] = None
                verdict["unchecked"] = seed_note
            if sample_box is not None:
                _verify_sample_verdict(verdict, sample_box, vs_sha)
            if last_box is not None and "verdict" in last_box:
                _last_launch_verdict(verdict, last_box)
            poison.report(verdict)
            benchmark["verify"] = verdict
            if verdict["ok"] is False:
                benchmark = _withhold_bench(benchmark)
        else:
            benchmark["verify"] = {"skipped": verify_skip or
                                   "benchmark.verify is false"}
        if want_samples and samples_ms is not None \
                and "withheld" not in benchmark:
            benchmark["samples"] = _bench_samples(samples_ms)
            if warmup_ms is not None:
                # the warmup launches before the samples, each timed alone and with no L2 prep
                benchmark["warmup_samples"] = _bench_samples(warmup_ms)
    if isinstance(benchmark, dict):
        benchmark["l2_mode"] = mode
        # the prep's version: a time says which prep made it
        if mode == "none":
            benchmark.pop("l2_prep", None)
        else:
            benchmark["l2_prep"] = L2_PREP
        # benchmark.l2_start reports what ran, never the request
        if "withheld" not in benchmark:
            benchmark["headline"] = (
                _phased_headline(benchmark) if phased_settings is not None else
                _bench_headline_of(benchmark, _launched_kernel_names(session, resolved)))
            if "median_us" in (benchmark.get("span") or {}):
                benchmark["headline"] += SPAN_HEADLINE
    # legacy fields for older clients
    if l2_dirty and isinstance(benchmark, dict):
        benchmark["l2_dirty"] = True
    if "l2_flush" in bench and isinstance(benchmark, dict):
        benchmark["l2_flush"] = bench["l2_flush"]
    if "l2_read_only" in bench and isinstance(benchmark, dict):
        benchmark["l2_read_only"] = bench["l2_read_only"]
    return benchmark


def _rewrite_verdict(torch, session, verdict, check, *, plan, resolved, ni,
                     os_, n, cur, clears, seeds, outputs_norm, post,
                     first_fps, first_rows, probe_idx, _seed_resolver):
    """Fold :func:`_bench_rewrite_check` of the launches from the timed state into ``verdict``."""
    def relaunch():
        with _step0_clear_off(resolved, True):
            session.run_steps(resolved, *ni, n=n, output_vars=plan.get("vars"))
    first0 = resolved[0] if resolved else {}
    fill = (0xFF if first0.get("poison_clear") else 0x00) if clears else None

    def reset_outputs(idx):
        # inputs staged again; other outputs (a flag's buffer) left alone
        if len(ni):
            session._ensure_persistent_layout(
                list(ni), os_, n, scratch_mib=session._user_scratch_mib)
        _reset_outputs(torch, cur, seeds, idx, fill=fill,
                       seed_resolver=_seed_resolver)

    def judge(idx):
        # against `expected` where given, else the first launch's bytes
        def sub(xs):
            return (None if xs is None else
                    [xs[i] if i < len(xs) else None for i in idx])
        v2 = _bench_verify(
            torch, [cur[i] for i in idx],
            [outputs_norm[i] for i in idx], sub(post), None,
            first_fps=sub(first_fps),
            start_fps=sub(check.get("start_fps")),
            first_rows=sub(first_rows),
            start_rows=sub(check.get("start_rows")))
        return [dict(r, output=idx[r["output"]]) for r in v2["outputs"]]

    def at_start(i):
        st = (check.get("start_fps") or [None] * (i + 1))[i]
        if isinstance(st, tuple) and st and st[0] == "fill":
            return bool((_bytes_view(torch, cur[i]) == st[1]).all())
        return st is not None and _bytes_fingerprint(torch, cur[i]) == st
    rw = _bench_rewrite_check(
        torch, cur, list(check["probes"]), relaunch,
        reset_outputs=reset_outputs, judge=judge,
        first_rows=first_rows, at_start=at_start, skip=probe_idx)
    verdict["rewrite"] = rw
    if rw.get("changes_run_to_run"):
        ch = rw["changes_run_to_run"]
        note = ("outputs %s: changed by every launch (read-"
                "write, or changing run to run); a launch "
                "from their start state wrote them, but not "
                "as the first launch did: the timings stand" % ch)
        verdict["warning"] = "; ".join(
            x for x in (verdict.get("warning"), note) if x)
        verdict["changes_run_to_run"] = sorted(set(
            (verdict.get("changes_run_to_run") or []) + ch))
    if rw.get("ok") is None:
        # unchecked: a client reads them so, a climb does not promote
        verdict["rewrite_unchecked"] = (
            "the launches from the state the timed "
            "launches leave could not be checked: " + (
                "outputs %s are copy-backed (bfloat16) or "
                "strided; widen them (int16 for the bytes)"
                % rw["unprobed_outputs"]
                if rw.get("unprobed_outputs") else
                rw["ambiguous"] if rw.get("ambiguous") else
                "no sampled output element was written, "
                "so nothing could be put back and probed"))
    if rw.get("ok") is False:
        verdict["ok"] = False
        verdict["why"] = BENCH_VERIFY_WITHHELD
        verdict["hint"] = (
            "from the outputs the timed launches leave, "
            "a launch did not write %d of %d output "
            "elements the first launch wrote: it skips "
            "work when its outputs already hold results "
            "(a done flag or counter kept in an output "
            "and never reset). %s" % (rw["unwritten"], rw["reset_elements"],
                                      BENCH_STATE_NOTE)
            if rw.get("unwritten") else
            "read-write outputs %s put back to their start "
            "state, the other outputs as the timed launches "
            "left them: a launch left them at their start "
            "state, where the first launch wrote them: it "
            "skips work when an output holds a done flag "
            "or counter" % rw.get("read_write")) + BENCH_PROBE_HINT
