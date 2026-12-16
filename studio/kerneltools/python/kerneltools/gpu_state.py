"""The GPU-state kernel: a defined GPU state right before a launch.

A short kernel's capture (ktime) sees whatever clock and power state the GPU was left in. This
kernel holds a named state for a wall-clock time as one more plan step on the same stream
(``per_step_dispatch`` false), built like :mod:`kerneltools.phase_dither`'s dither
(:func:`state_cubin`). ``idle``: one warp sleeps (``nanosleep``) while every other SM idles, the
closest a plan comes to a launch gap; whether clocks fall is measured, never assumed. ``load``:
:data:`LOAD_CTAS_PER_SM` CTAs per SM run chaotic FMA chains, tensor-core ``mma.sync`` chains and
shared-memory traffic, as hot as a kernel gets without global memory, so the L2 state
``l2_start`` prepared survives. Every CTA spins until ``%globaltimer`` passes one origin (the
first CTA's start) plus the duration, so the overshoot is one loop iteration. The zero-seeded
record (:func:`decode_record`) says what ran: origin and last end (``achieved_ns``) and CTA 0's
SM clock over its first and last windows (``clock64`` against ``%globaltimer``). Clients refuse
a record without :data:`RECORD_MAGIC` or with CTAs missing."""
from __future__ import annotations

import struct

from .ptx_build import DitherError, ptx_cubin

#: the kernel's entry name
STATE_KERNEL = "kbox_gpu_state"
#: the modes the kernel runs, and the ``mode`` parameter each passes
MODES = ("idle", "load")
MODE_CODES = {"idle": 1, "load": 2}
# Load grid: CTAs per SM (the worker resolves ``num_sms``) and threads per CTA.
LOAD_CTAS_PER_SM = 4
LOAD_BLOCK = 256
#: the record: u32 words, and the value CTA 0 writes last
RECORD_WORDS = 32
RECORD_MAGIC = 0x6B475354
# The per-launch watchdog is minutes; two seconds before each shard is plenty.
MIN_MS = 1
MAX_MS = 2000
#: the clock windows: a fifth of the duration, at most this long (ns)
MAX_WINDOW_NS = 1_000_000
# Compared with the work before a never-taken store, so ptxas cannot drop the work.
SINK_KEY = 0x5EED1E55

# The record's byte layout, in step with STATE_PTX::
#
# 0 u64 origin_ns (CAS)   8 u64 end_ns (atom.max) 16/24 u64 first_cy/first_ns   32/40
# u64 last_cy/last_ns  (CTA 0's windows) 48 u32 ctas_done   52 iterations   56 smid   60
# ctas   64 mode   68 magic (last store) 72 u64 dur_ns   80 u64 win_ns   124 u32 sink
# (only when the work equals SINK_KEY)
_LAYOUT = struct.Struct("<QQQQQQIIIIIIQQ")

_LOAD_STEP = r"""
	fma.rn.f32 %f0, %f0, %f0, 0fBFF33333;
	fma.rn.f32 %f1, %f1, %f1, 0fBFF47AE1;
	fma.rn.f32 %f2, %f2, %f2, 0fBFF5C28F;
	fma.rn.f32 %f3, %f3, %f3, 0fBFF70A3D;
	fma.rn.f32 %f4, %f4, %f4, 0fBFF851EC;
	fma.rn.f32 %f5, %f5, %f5, 0fBFF9999A;
	fma.rn.f32 %f6, %f6, %f6, 0fBFFAE148;
	fma.rn.f32 %f7, %f7, %f7, 0fBFFC28F6;"""

# sm_80 and up (mma.sync m16n8k16, cvt f16x2), built by ptxas for the item's plain SM.
STATE_PTX = r"""
.version 7.0
.target sm_80
.address_size 64

.shared .align 16 .b8 kbox_gs_smem[4096];
.shared .align 8 .b64 kbox_gs_origin;

.visible .entry kbox_gpu_state(
	.param .u64 kbox_rec,
	.param .u64 kbox_dur_ns,
	.param .u64 kbox_win_ns,
	.param .u32 kbox_mode,
	.param .u32 kbox_sink
)
{
	.reg .pred %p<10>;
	.reg .b32 %r<40>;
	.reg .b64 %rd<40>;
	.reg .f32 %f<40>;

	ld.param.u64 %rd0, [kbox_rec];
	cvta.to.global.u64 %rd0, %rd0;
	ld.param.u64 %rd1, [kbox_dur_ns];
	ld.param.u64 %rd2, [kbox_win_ns];
	ld.param.u32 %r0, [kbox_mode];
	ld.param.u32 %r1, [kbox_sink];
	mov.u32 %r2, %tid.x;
	mov.u32 %r3, %ctaid.x;
	mov.u64 %rd3, %globaltimer;
	mov.u64 %rd4, %clock64;
	// thread 0 of each CTA: the grid's one origin, the first CTA's start
	setp.ne.u32 %p0, %r2, 0;
	@%p0 bra ORIGIN_READ;
	mov.u64 %rd30, 0;
	atom.global.cas.b64 %rd5, [%rd0], %rd30, %rd3;
	setp.eq.u64 %p1, %rd5, 0;
	selp.b64 %rd5, %rd3, %rd5, %p1;
	st.shared.u64 [kbox_gs_origin], %rd5;
ORIGIN_READ:
	bar.sync 0;
	ld.shared.u64 %rd5, [kbox_gs_origin];
	add.u64 %rd6, %rd5, %rd1;
	sub.u64 %rd7, %rd6, %rd2;
	add.u64 %rd8, %rd3, %rd2;
	mov.u64 %rd9, 0;
	mov.u64 %rd10, 0;
	mov.u64 %rd11, 0;
	mov.u64 %rd12, 0;
	mov.u64 %rd13, %rd3;
	mov.u64 %rd14, %rd4;
	mov.u32 %r4, 0;
	setp.eq.u32 %p2, %r0, 2;
	// the load's state: eight chaotic x*x + c chains in (-2, 2), seeded
	// from the thread; four mma accumulators; a shared-memory slot
	cvt.rn.f32.u32 %f0, %r2;
	mul.f32 %f0, %f0, 0f3B000000;
	cvt.rn.f32.u32 %f8, %r3;
	mul.f32 %f8, %f8, 0f39800000;
	add.f32 %f0, %f0, %f8;
	add.f32 %f1, %f0, 0f3E000000;
	add.f32 %f2, %f0, 0f3E800000;
	add.f32 %f3, %f0, 0f3EC00000;
	sub.f32 %f4, 0f00000000, %f0;
	sub.f32 %f5, %f4, 0f3E000000;
	sub.f32 %f6, %f4, 0f3E800000;
	sub.f32 %f7, %f4, 0f3EC00000;
	mov.f32 %f8, 0f00000000;
	mov.f32 %f9, 0f00000000;
	mov.f32 %f10, 0f00000000;
	mov.f32 %f11, 0f00000000;
	mov.f32 %f12, 0f00000000;
	mov.f32 %f13, 0f00000000;
	mov.f32 %f14, 0f00000000;
	mov.f32 %f15, 0f00000000;
	mov.f32 %f16, 0f00000000;
	mov.f32 %f17, 0f00000000;
	mov.f32 %f18, 0f00000000;
	mov.f32 %f19, 0f00000000;
	mov.f32 %f20, 0f00000000;
	mov.f32 %f21, 0f00000000;
	mov.f32 %f22, 0f00000000;
	mov.f32 %f23, 0f00000000;
	and.b32 %r5, %r2, 255;
	shl.b32 %r5, %r5, 4;
	mov.u32 %r6, kbox_gs_smem;
	add.u32 %r6, %r6, %r5;
	mad.lo.u32 %r7, %r2, 0x9E3779B1, %r3;
	st.shared.v4.u32 [%r6], {%r7, %r2, %r3, %r7};
LOOP:
	@%p2 bra.uni LOAD;
	nanosleep.u32 20000;
	bra.uni TICK;
LOAD:
	mov.u32 %r8, 0;
LOAD_INNER:
""" + _LOAD_STEP * 4 + r"""
	cvt.rn.f16x2.f32 %r10, %f0, %f1;
	cvt.rn.f16x2.f32 %r11, %f2, %f3;
	cvt.rn.f16x2.f32 %r12, %f4, %f5;
	cvt.rn.f16x2.f32 %r13, %f6, %f7;
	cvt.rn.f16x2.f32 %r14, %f1, %f6;
	cvt.rn.f16x2.f32 %r15, %f3, %f4;
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f8, %f9, %f10, %f11}, {%r10, %r11, %r12, %r13}, {%r14, %r15}, {%f8, %f9, %f10, %f11};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f12, %f13, %f14, %f15}, {%r11, %r12, %r13, %r10}, {%r15, %r14}, {%f12, %f13, %f14, %f15};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f16, %f17, %f18, %f19}, {%r12, %r13, %r10, %r11}, {%r14, %r15}, {%f16, %f17, %f18, %f19};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f20, %f21, %f22, %f23}, {%r13, %r10, %r11, %r12}, {%r15, %r14}, {%f20, %f21, %f22, %f23};
	ld.shared.v4.u32 {%r16, %r17, %r18, %r19}, [%r6];
	mad.lo.u32 %r7, %r7, 1664525, 1013904223;
	xor.b32 %r16, %r16, %r7;
	xor.b32 %r17, %r17, %r10;
	xor.b32 %r18, %r18, %r12;
	add.u32 %r19, %r19, %r7;
	st.shared.v4.u32 [%r6], {%r17, %r18, %r19, %r16};
	add.u32 %r8, %r8, 1;
	setp.lt.u32 %p3, %r8, 8;
	@%p3 bra.uni LOAD_INNER;
TICK:
	mov.u64 %rd13, %globaltimer;
	mov.u64 %rd14, %clock64;
	add.u32 %r4, %r4, 1;
	// the first window closes at the first read past its own start + win
	setp.eq.u64 %p4, %rd10, 0;
	setp.ge.u64 %p5, %rd13, %rd8;
	and.pred %p4, %p4, %p5;
	@%p4 sub.u64 %rd9, %rd14, %rd4;
	@%p4 sub.u64 %rd10, %rd13, %rd3;
	// the last window opens at the first read past deadline - win
	setp.eq.u64 %p6, %rd11, 0;
	setp.ge.u64 %p7, %rd13, %rd7;
	and.pred %p6, %p6, %p7;
	@%p6 mov.u64 %rd11, %rd13;
	@%p6 mov.u64 %rd12, %rd14;
	// go on while the deadline is ahead, as one warp (mma.sync is warp-wide)
	setp.lt.u64 %p8, %rd13, %rd6;
	vote.sync.all.pred %p8, %p8, 0xffffffff;
	@%p8 bra.uni LOOP;
	@%p0 bra SINK;
	atom.global.max.u64 %rd15, [%rd0+8], %rd13;
	atom.global.add.u32 %r20, [%rd0+48], 1;
	setp.ne.u32 %p9, %r3, 0;
	@%p9 bra SINK;
	st.global.u64 [%rd0+16], %rd9;
	st.global.u64 [%rd0+24], %rd10;
	sub.u64 %rd16, %rd14, %rd12;
	sub.u64 %rd17, %rd13, %rd11;
	st.global.u64 [%rd0+32], %rd16;
	st.global.u64 [%rd0+40], %rd17;
	st.global.u32 [%rd0+52], %r4;
	mov.u32 %r21, %smid;
	st.global.u32 [%rd0+56], %r21;
	mov.u32 %r22, %nctaid.x;
	st.global.u32 [%rd0+60], %r22;
	st.global.u32 [%rd0+64], %r0;
	st.global.u64 [%rd0+72], %rd1;
	st.global.u64 [%rd0+80], %rd2;
	membar.gl;
	mov.u32 %r25, @MAGIC@;
	st.global.u32 [%rd0+68], %r25;
SINK:
	mov.b32 %r23, %f0;
	mov.b32 %r24, %f9;
	xor.b32 %r23, %r23, %r24;
	mov.b32 %r24, %f14;
	xor.b32 %r23, %r23, %r24;
	mov.b32 %r24, %f19;
	xor.b32 %r23, %r23, %r24;
	mov.b32 %r24, %f20;
	xor.b32 %r23, %r23, %r24;
	mov.b32 %r24, %f7;
	xor.b32 %r23, %r23, %r24;
	ld.shared.v4.u32 {%r16, %r17, %r18, %r19}, [%r6];
	xor.b32 %r23, %r23, %r16;
	xor.b32 %r23, %r23, %r19;
	xor.b32 %r23, %r23, %r7;
	setp.ne.u32 %p9, %r23, %r1;
	@%p9 bra DONE;
	st.global.u32 [%rd0+124], %r23;
DONE:
	ret;
}
""".replace("@MAGIC@", "%d" % RECORD_MAGIC)


class GpuStateError(DitherError):
    """The kernel cannot be built, asked for or read (said, never silently skipped)."""


def state_cubin(arch: str, *, ptxas: str | None = None) -> bytes:
    """Built with ptxas for ``arch``'s plain SM, cached by SM, PTX hash and ptxas (the dither's path)."""
    try:
        return ptx_cubin(arch, STATE_PTX, "GPU-state", ptxas=ptxas)
    except GpuStateError:
        raise
    except DitherError as e:
        raise GpuStateError(str(e).replace("dither: ", "GPU-state kernel: ", 1)
                            .replace("--no-dither", "gpu_state off")) from None


def check_request(mode, ms, *, max_ms: int = MAX_MS) -> tuple:
    """``(mode, ms)`` validated, or :class:`GpuStateError`: ``mode`` one of
    :data:`MODES`, ``ms`` an int from :data:`MIN_MS` to ``max_ms``. Only KernelBox's phased
    timing passes a higher ``max_ms``, on a dev deploy that lifts the cap; every other caller
    keeps :data:`MAX_MS`."""
    if mode not in MODES:
        raise GpuStateError(f"GPU-state mode must be one of {', '.join(MODES)}, "
                            f"not {mode!r}")
    if isinstance(ms, bool) or not isinstance(ms, int) or not MIN_MS <= ms <= max_ms:
        raise GpuStateError(f"GPU-state duration must be an int from {MIN_MS} to "
                            f"{max_ms} ms, not {ms!r}")
    return mode, ms


def window_ns(ms: int) -> int:
    """The clock window for a state of ``ms``: a fifth of it, at most
    :data:`MAX_WINDOW_NS`."""
    return min(MAX_WINDOW_NS, int(ms) * 1_000_000 // 5)


def launch(mode: str, ms: int, *, max_ms: int = MAX_MS) -> dict:
    """``{grid, block, smem, params}`` for ``mode`` and ``ms`` (checked against ``max_ms``, as
    :func:`check_request` does); ``params`` follow the record pointer, which the caller puts
    first."""
    mode, ms = check_request(mode, ms, max_ms=max_ms)
    if mode == "load":
        grid, block = [f"{LOAD_CTAS_PER_SM}*num_sms", 1, 1], [LOAD_BLOCK, 1, 1]
    else:
        grid, block = [1, 1, 1], [32, 1, 1]
    return {"grid": grid, "block": block, "smem": 0,
            "params": [{"scalar": "uint64", "value": int(ms) * 1_000_000},
                       {"scalar": "uint64", "value": window_ns(ms)},
                       {"scalar": "uint32", "value": MODE_CODES[mode]},
                       {"scalar": "uint32", "value": SINK_KEY}]}


def _ghz(cycles: int, ns: int):
    return round(cycles / ns, 4) if ns > 0 and cycles > 0 else None


def decode_record(words) -> dict:
    """The record's words -> ``{ok, why, mode, requested_ms, achieved_ms, ctas, ctas_done,
    window_ms, sm_clock_ghz: {first, last}, iterations, smid, origin_ns, end_ns}``; ``ok`` False
    without the magic, with unfinished CTAs, or inconsistent times."""
    w = [int(x) & 0xFFFFFFFF for x in (words or [])]
    if len(w) < RECORD_WORDS:
        return {"ok": False, "why": f"the record has {len(w)} words, not "
                                    f"{RECORD_WORDS}"}
    raw = struct.pack(f"<{RECORD_WORDS}I", *w[:RECORD_WORDS])
    (origin, end, c1, n1, c2, n2, done, iters, smid, ctas, mode, magic,
     dur, win) = _LAYOUT.unpack_from(raw)
    names = {v: k for k, v in MODE_CODES.items()}
    out = {"mode": names.get(mode, mode),
           "requested_ms": dur / 1e6 if dur else None,
           "achieved_ms": round((end - origin) / 1e6, 6) if end >= origin > 0 else None,
           "ctas": ctas, "ctas_done": done,
           "window_ms": win / 1e6 if win else None,
           "sm_clock_ghz": {"first": _ghz(c1, n1), "last": _ghz(c2, n2)},
           "iterations": iters, "smid": smid,
           "origin_ns": origin, "end_ns": end}
    why = None
    if magic != RECORD_MAGIC:
        why = "the kernel's record carries no magic (CTA 0 did not finish it)"
    elif done != ctas or not ctas:
        why = f"{done} of {ctas} CTAs finished"
    elif out["achieved_ms"] is None:
        why = "the record's end precedes its origin"
    elif dur and end - origin < dur:
        why = (f"it ran {(end - origin) / 1e6:.3f} ms of the "
               f"{dur / 1e6:g} ms asked")
    out["ok"] = why is None
    if why:
        out["why"] = why
    return out
