#!/usr/bin/env python3
"""SASS value-trace injection — scoreboard-correct per-lane register dumps.

Builds on sass_edit (length-changing insert + branch re-encode) and cuda_driver (bake a
side-buffer address, launch, read back). This module is the injection-template layer of
the SASS value-trace injector: it injects, after a chosen
instruction, a self-contained block that writes that instruction's destination register
for every active lane of a warp into a side buffer the kernel never reads — bit-identical
kernel output guaranteed (the master gate).

The single-instruction dump (one warp, one slot) is, injected at `inject_off`:
    MOV  Rbase_lo, side_lo ; MOV Rbase_hi, side_hi     (baked absolute side-buffer addr)
    S2R  Rlane, SR_LANEID                               (HARVESTED — SR_* won't assemble;
                                                         dest retargeted; sets free barrier)
    IMAD.WIDE Raddr, Rlane, 0x8, Rbase                  (per-lane addr = base + lane*8)
    STG.E.64 desc[UR<d>][Raddr.64], Rd                  (dump Rd; wait_mask = Rd's producer
                                                         scoreboard — torture-test-E correct)

Load-bearing correctness facts, all measured on an sm_120 GPU:
  * Scratch GPRs need `regcount >= max_scratch_reg + 3` (ptxas's own convention:
    regcount = highest_GPR + 3). We use `max_scratch + 4`.
  * S2R SR_LANEID is scoreboard-tracked, so IMAD.WIDE must WAIT on the barrier it sets;
    that barrier must be one NOT live across the injection point (else a garbage laneid
    faults). free_scoreboard() picks it.
  * The dump STG must wait on the dumped register's producer scoreboard (torture test E):
    a missing wait reads a stale value (proven: garbage vs the settled value).
  * Reuse the kernel's own generic global descriptor UR<d> (from its STG) for the dump.

The block above is the single-dump primitive (`inject_single_dump`). The full trace
(`build_full_sweep`) instruments every producer after the entry block with one shared
per-warp slot counter UR_c, persistent scratch, a buffer clamp (`max_slots`, truncation is
reported, never silent) and per-warp regions for multi-warp blocks. Two capture paths:
  * local: `capture_via_launcher` / `capture_pair` bake a side-buffer address and launch
    through cuda_driver on this host's GPU;
  * carrier (no GPU here): `instrument_carrier` computes the side address from one of the
    kernel's own pointer parameters (`ParamSide`), so a runner that allocates the buffers
    itself (the KernelBox MCP worker) returns the carrier buffer and `decode_dump` reads it.

CLI (exit 2 = a named refusal, e.g. an unsupported kernel shape; exit 3 = a torn dump, see
decode_trace; the message is the last stderr line):
    sass_vtrace.py --instrument <cfg.json>                      carrier: inst.cubin + layout.json
    sass_vtrace.py --decode <layout.json> <carrier.bin> <out.json>
    sass_vtrace.py --capture-worker <cfg.json> <cubin> [...]    local capture, pickled results
    sass_vtrace.py --selftest                                   CPU and GPU selftests
"""
from __future__ import annotations
import os, sys, subprocess, tempfile, re, struct

if __name__ == "__main__":      # its selftest imports it by name: one module, not a second run of it
    sys.modules.setdefault("sass_vtrace", sys.modules[__name__])

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import sass_edit as SE
from rsi_core import ctrl as _ctrl
from rsi_core import toolkit as _toolkit
import schema_decode as _SD

# None when no cuda-edit resolves: _gpu_ready SKIPs; explicit cuda_edit= still works.
CE_DEFAULT = SE.default_cuda_edit(required=False)
_SCHEMA = os.path.join(_HERE, os.pardir, "schema.json")


def _gpu_ready(need_gpu=True):
    """True when the toolchain (and, with need_gpu, a GPU) is present; else prints SKIP and returns
    False. Each tool resolves as the selftests run it (``_nvcc``, ``rsi_core.nvdisasm``, ``cuda_tool``),
    so CUDA off PATH is no skip. An explicit ``$CUOBJDUMP`` or ``$NVDISASM`` that is refused raises:
    a bad override is refused, never skipped."""
    from rsi_core import nvdisasm as nvd
    try:
        _nvcc(); nvd.path()
    except (VTraceError, nvd.Unavailable) as exc:
        if isinstance(exc, nvd.Unavailable) and os.environ.get("NVDISASM", "").strip():
            raise
        print("SKIP:", exc); return False
    if _toolkit.cuda_tool("cuobjdump", "CUOBJDUMP") is None:
        print("SKIP: no cuobjdump"); return False
    if not CE_DEFAULT or not os.path.exists(CE_DEFAULT):
        print("SKIP: no cuda-edit"); return False
    if need_gpu and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode != 0:
        print("SKIP: no GPU"); return False
    return True

# Only here to hold an S2R SR_LANEID to harvest: SR_* does not assemble from text.
_SR_CU = r'''extern "C" __global__ void _h(unsigned* out){
  unsigned lane, tid, ctaid;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
  asm volatile("mov.u32 %0, %%tid.x;"  : "=r"(tid));
  asm volatile("mov.u32 %0, %%ctaid.x;": "=r"(ctaid));
  out[threadIdx.x]=lane+tid+ctaid; }'''


class VTraceError(Exception):
    pass


class VTraceTorn(VTraceError):
    """A slot with no header is followed by written bytes: a capture defect,
    so `--decode` exits 3, not 2."""


class ParamSide:
    """A side-buffer address the kernel computes instead of a baked immediate.

    `cbank_off` is the constant-bank offset of a 64-bit pointer parameter
    (`kernel_param_cbank`) and `byte_off` is added to it, so the dump region
    lives inside one of the kernel's own buffers and a runner that allocates
    the buffers (the KernelBox MCP worker) needs no baked address."""

    def __init__(self, cbank_off, byte_off):
        self.cbank_off = int(cbank_off)
        self.byte_off = int(byte_off)
        if self.byte_off < 0 or self.byte_off >= 1 << 31:
            raise VTraceError("ParamSide byte_off must fit a positive 32-bit immediate")

    def __repr__(self):
        return f"ParamSide(c[0x0][0x{self.cbank_off:x}] + 0x{self.byte_off:x})"


def _sh(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def _disasm(cubin):
    """`nvdisasm -c <cubin>` through the one door (root rule 4), which caps the
    child's address space: a runaway nvdisasm once reached 69 GB and the
    OOM-killer took other jobs with it. cache=False: every cubin is one-shot."""
    from rsi_core import nvdisasm as nvd
    return nvd.disasm(cubin, "-c", cache=False)


def harvest_srs(cuda_edit=CE_DEFAULT, arch="sm_120", workdir=None):
    """{'laneid': S2R SR_LANEID, 'tid': S2R SR_TID.X, 'ctaid': S2UR SR_CTAID.X}
    words from one compiled kernel; retarget with retarget_dest_reg."""
    # a private subdir, so the fixed scratch names never clobber a caller's file
    base = workdir or tempfile.mkdtemp(prefix="vt_harvest_")
    W = tempfile.mkdtemp(prefix="srharvest_", dir=base)
    open(os.path.join(W, "h.cu"), "w").write(_SR_CU)
    cub = os.path.join(W, "h.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "h.cu"), "-o", cub])
    _sh([cuda_edit, "dump", cub, os.path.join(W, "hd")])
    hbin = open(os.path.join(W, "hd", "cubin0", "_h.bin"), "rb").read()
    out = {}
    for off, txt in _disasm_rows(cub):
        ic = int.from_bytes(hbin[off:off + 16], "little")
        if txt.startswith("S2R") and "SR_LANEID" in txt:
            out["laneid"] = ic
        elif txt.startswith("S2R") and "SR_TID.X" in txt:
            out["tid"] = ic
        elif txt.startswith("S2UR") and "SR_CTAID.X" in txt:
            out["ctaid"] = ic
    for k in ("laneid", "tid", "ctaid"):
        if k not in out:
            raise VTraceError(f"could not harvest {k}")
    return out


def harvest_laneid(cuda_edit=CE_DEFAULT, arch="sm_120", workdir=None):
    """Back-compat: just the `S2R Rd, SR_LANEID` word (single-warp callers)."""
    return harvest_srs(cuda_edit, arch, workdir)["laneid"]


def _disasm_rows(cubin, kernel=None):
    """(offset, text) rows for one kernel: every kernel's SASS restarts at
    /*0000*/, so pass `kernel` for a multi-kernel cubin."""
    rows = []
    cur = None
    for l in _disasm(cubin).splitlines():
        mk = re.match(r"\s*\.text\.([^:\s]+):\s*$", l)
        if mk:
            cur = mk.group(1)
            continue
        m = re.search(r"/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;", l)
        if m and (kernel is None or cur == kernel):
            rows.append((int(m.group(1), 16), m.group(2).strip()))
    return rows


def retarget_dest_reg(m_asm, ic, new_reg, kind="R"):
    """Rewrite the single destination of `ic` to <kind><new_reg> (R for S2R, UR
    for S2UR), checked by a canonical decode."""
    m, asm = m_asm
    vk = asm.route(ic)
    if not vk or vk not in asm.variants:
        raise VTraceError("cannot route instruction for retarget")
    for o in asm.variants[vk].get("operands", []):
        if o.get("kind") == kind:                      # first operand of this kind = destination
            wins = m._wins(o)
            if wins:
                new_ic = m._wwrite(ic, wins, new_reg)
                dec = _SD.decode_ic(asm.variants[asm.route(new_ic)], new_ic)
                if f"{kind}{new_reg}" not in dec:
                    raise VTraceError(f"retarget verify failed: {dec!r}")
                return new_ic
    raise VTraceError(f"no {kind} destination operand found")


def free_scoreboard(orig_bin, from_off):
    """A scoreboard (0..5) nothing at or after `from_off` waits on."""
    live = 0
    for o in range(from_off, len(orig_bin), 16):
        live |= _ctrl.get(int.from_bytes(orig_bin[o:o + 16], "little"), "wait")
    for b in range(6):
        if not (live >> b) & 1:
            return b
    raise VTraceError("no free scoreboard at injection point (all 6 live)")


def plan_scratch(orig_regcount):
    """Pair-aligned scratch above the kernel's regcount:
    (Rbase, Raddr, Rlane, new_regcount)."""
    e = (orig_regcount + 1) & ~1                        # even (the .64 pairs need it)
    Rbase, Raddr, Rlane = e, e + 2, e + 4
    return Rbase, Raddr, Rlane, Rlane + 4               # +4: regcount >= max_scratch + 3


def dump_words(m_asm, *, side_addr, dump_reg, desc_ur, lane_ic, scratch, rd_wait_mask, free_b):
    """The 5-instruction per-lane dump block (list of 16-byte words)."""
    Rbase, Raddr, Rlane, _ = scratch
    m, asm = m_asm
    A = lambda t, ctl: SE.assemble_word(m_asm, t, control=ctl)
    li = retarget_dest_reg(m_asm, lane_ic, Rlane)
    li = ((li & ~SE.CTRL_MASK) | m.control_word({"stall": 2, "wr_barrier": free_b})).to_bytes(16, "little")
    return [
        A(f"MOV R{Rbase}, 0x{side_addr & 0xffffffff:x}", {"stall": 8}),
        A(f"MOV R{Rbase+1}, 0x{(side_addr >> 32) & 0xffffffff:x}", {"stall": 8}),
        li,
        A(f"IMAD.WIDE R{Raddr}, R{Rlane}, 0x8, R{Rbase}", {"stall": 8, "wait_mask": 1 << free_b}),
        A(f"STG.E.64 desc[UR{desc_ur}][R{Raddr}.64], {dump_reg}", {"stall": 8, "wait_mask": rd_wait_mask}),
    ]


def inject_single_dump(orig_bin, m_asm, *, inject_off, dump_reg, desc_ur, orig_regcount,
                       side_addr, lane_ic, rd_wait_mask):
    """(new_bin, map_text, new_regcount) with a per-lane dump of `dump_reg` at
    `inject_off`; `rd_wait_mask` = scoreboards the register's producer set."""
    scratch = plan_scratch(orig_regcount)
    free_b = free_scoreboard(orig_bin, inject_off)
    words = dump_words(m_asm, side_addr=side_addr, dump_reg=dump_reg, desc_ur=desc_ur,
                       lane_ic=lane_ic, scratch=scratch, rd_wait_mask=rd_wait_mask, free_b=free_b)
    new_bin, map_text, _rep = SE.build_length_edit(orig_bin, {inject_off: words}, m_asm,
                                                   regcount=scratch[3])
    return new_bin, map_text, scratch[3]


# Full-kernel sweep: destination class and width come from tools/stall/sass_rw.py.
sys.path.insert(0, os.path.join(_HERE, "stall"))
import sass_rw as _RW

_R_RE, _UR_RE, _P_RE = re.compile(r"R\d+$"), re.compile(r"UR\d+$"), re.compile(r"U?P\d+$")


def dest_of(text):
    """(cls, base, width_bytes) by sass_rw; cls in {'gpr','pred','ur','none'}.
    For 'gpr', base is the tuple of contiguous written runs ((first_reg, n), ...):
    a dual-quad load (LDG.E.ENL2.256 R4, R16) is ((4,4),(16,4)), and width
    counts every run. 'none' is a store/branch/exit (path only)."""
    w = _RW.classify(text, allow_guess=True).writes
    grs = sorted(int(r[1:]) for r in w if _R_RE.match(r))
    if grs:
        runs = []
        for r in grs:
            if runs and r == runs[-1][0] + runs[-1][1]:
                runs[-1][1] += 1
            else:
                runs.append([r, 1])
        return ("gpr", tuple((b, n) for b, n in runs), 4 * len(grs))
    prs = sorted(r for r in w if _P_RE.match(r))
    if prs:
        return ("pred", prs[0], 0)
    urs = sorted(int(r[2:]) for r in w if _UR_RE.match(r))
    if urs:
        return ("ur", urs[0], 0)
    return ("none", None, 0)


def _store_chunks(runs, max_regs=8):
    """Exact-width store plan [(reg, n_regs, cell_byte_off), ...] for a 'gpr'
    dest, packed into the 32-byte lane cell (wider producers keep their first
    `max_regs`). Each chunk is a legal STG.E/.64/.128 with an n-aligned source
    register: the assembler and nvdisasm accept a misaligned .64/.128 silently,
    and storing a register the producer never wrote fabricates divergence."""
    out, off, left = [], 0, max_regs
    for base, n in runs:
        r, n = base, min(n, left)
        while n:
            sz = next(s for s in (4, 2, 1) if s <= n and r % s == 0 and off % (4 * s) == 0)
            out.append((r, sz, off))
            r += sz
            n -= sz
            left -= sz
            off += 4 * sz
        if not left:
            break
    return out


# Memory-data loads launder taint (their value comes from memory), matched on the
# opcode root; async copies and atomics stay tainted, the safe side.
_LAUNDER_LOADS = frozenset(
    "LD LDG LDG_64 LDL LDS LDSLK LDLU LDC LDCU ULDC LDSM LDSMU LDTM LDGMC".split())

_R1_SLOT_RE = re.compile(r"\[R1(?:\+?(-?(?:0x[0-9a-fA-F]+|\d+)))?\]")


def _r1_slot_interval(op, mods):
    """(lo, hi) of a `[R1]`/`[R1+imm]` stack-slot operand, else None. Width from
    the sass_rw rule; sub-word ops over-approximate to 4 (over-taint is safe)."""
    m = _R1_SLOT_RE.fullmatch(op.strip())
    if not m:
        return None
    off = 0
    if m.group(1):
        s = m.group(1)
        off = int(s, 16) if "0x" in s.lower() else int(s, 10)
    return (off, off + 4 * _RW.mem_width(mods))


def _env_tainted_offsets(rows):
    """Offsets whose destination is R1 (the stack pointer) or derived from it.

    R1 differs between two loaded cubins, so anything derived from it is
    environment state; instrumenting it would inject spurious divergence, so
    `build_full_sweep` skips these offsets. Taint flows across GPR, UR and
    predicate registers. A load launders it unless its guard is tainted or it
    reloads a stack slot a tainted value was stored into (canonical `[R1+imm]`
    slots by byte interval; any other tainted store stops all laundering).
    Slots are never un-tainted. Not tracked: an env value round-tripped through
    a clean-address memory slot.

    The pass is flow-sensitive and iterates to a fixpoint for loop back-edges,
    each pass seeded with the union of every state the last one saw (a clean
    overwrite after the back-edge must not erase loop-carried taint)."""
    pre = []
    for o, t in rows:
        gm = _RW.GUARD_RE.match(t)                            # a tainted guard makes the write env-derived
        guard = (gm.group(2) + gm.group(3)) if gm and gm.group(3) != "T" else None   # "P0"/"UP0" or None
        _, _, root, mods, ops = _RW.parse_inst(t)
        pre.append((o, _RW.classify(t, allow_guess=True), guard, root, mods, ops))
    skip, slots, wild, ever = set(), set(), False, {"R1"}
    while True:
        before = (frozenset(skip), frozenset(slots), wild, frozenset(ever))
        tainted = set(ever)
        for o, rw, guard, root, mods, ops in pre:
            writes = rw.writes
            gset = {guard} if guard else set()
            if not writes:
                # a store of a tainted value (or under a tainted guard) taints its slot
                br = [op for op in ops if "[" in op]
                if br:
                    addr = set()
                    for op in br:
                        addr |= set(_RW.regs_in(op, ur_width=2))
                    val = (rw.reads - addr) - gset            # non-address non-guard reads = stored value
                    if "[" not in ops[-1]:                    # trailing source operand: re-add it directly
                        mw = _RW.mem_width(mods)             # (covers a reg used as BOTH address and value)
                        val |= set(_RW.regs_in(ops[-1], width=mw, ur_width=mw))
                    if (val & tainted) or (guard and guard in tainted):
                        iv = (_r1_slot_interval(ops[0], mods)
                              if len(br) == 1 and "[" in ops[0] else None)
                        if iv is not None:
                            slots.add(iv)                     # exact canonical [R1+imm] slot
                        else:
                            wild = True                       # untracked slot: kill laundering broadly
                continue
            if "R1" in writes:                                # writes R1 (ABI stack pointer)
                skip.add(o); continue                         # R1 stays tainted (seed)
            launder = root in _LAUNDER_LOADS and not (guard and guard in tainted)
            if launder and (wild or slots):
                # a reload from a tainted slot is still env state
                iv = _r1_slot_interval(ops[-1], mods) if ops else None
                if iv is not None:                            # canonical stack reload: exact overlap
                    if wild or any(lo < iv[1] and iv[0] < hi for lo, hi in slots):
                        launder = False
                elif (rw.reads - gset) & tainted:             # tainted address: may alias any slot
                    launder = False
            if launder:
                tainted -= writes                             # loaded value is real data -> launder
            elif rw.reads & tainted:                          # derived from R1 (a source or the guard)
                tainted |= writes; ever |= writes             # env state -> skip HERE
                skip.add(o)
            else:
                tainted -= writes                             # recomputed from clean srcs (register reuse)
        if (frozenset(skip), frozenset(slots), wild, frozenset(ever)) == before:
            return skip


_P2R_R2P_RE = re.compile(r"\s*(?:@!?U?P\w+\s+)?(?:R2P|P2R)\b")


def _clamp_used_predicates(rows):
    """Predicates P0-P6 the kernel mentions anywhere, which the buffer clamp must
    avoid. R2P/P2R touch the predicate file through a mask, read by
    sass_rw.classify (unparseable: all of P0-P6). Over-marking is safe."""
    used = {int(p) for _, t in rows for p in re.findall(r"\bP([0-6])\b", t)}
    for _, t in rows:
        if _P2R_R2P_RE.match(t):
            rw = _RW.classify(t, allow_guess=True)
            used |= {int(n[1]) for n in (rw.reads | rw.writes) if re.fullmatch(r"P[0-6]", n)}
    return used


def build_full_sweep(orig_bin, m_asm, rows, *, entry_off, desc_ur, orig_regcount, max_ur,
                     side_addr, lane_ic, slot_bytes=0x420, max_slots=None, count_addr=None,
                     classes=("gpr", "ur", "pred", "none"), window=None, only=None,
                     block_dim=None, tid_ic=None, ctaid_ic=None, out_info=None):
    """Instrument every GPR-producing instruction at or after `entry_off`, with
    one per-warp UR_c counter and persistent scratch set up in the entry block.
    Each slot is [PC u32 | active mask | per-lane 64-bit values at +16], in
    dynamic issue order, and each dump waits on its producer's scoreboard.
    Returns (new_bin, map_text, new_regcount, producers), producers being
    [(off, cls, base, width)].

    `max_slots` clamps: a dump with UR_c >= max_slots is predicated off, while
    UR_c keeps counting so the drop is visible. `side_addr` / `count_addr` are
    device addresses or `ParamSide`s. `out_info` (a dict) receives
    {"count": bool[, "count_why": str]}: whether the finalize block was emitted."""
    m, asm = m_asm
    e = (orig_regcount + 1) & ~1
    # persistent: side base, side+16 and laneid (e+4/e+14/e+16 left unassigned)
    Rbase, Rbasev, Rlane = e, e + 2, e + 6
    Rc, Rhslot, Rvslot, Raddr = e + 7, e + 8, e + 10, e + 12
    Rpc, Rval = e + 18, e + 20          # Rpc:Rpc+1 = (PC, active-mask) header pair; Rval = ur/pred value
    # ParamSide: Rone = 1 and Rtmp:Rtmp+1 the pointer parameter, for the finalize
    Rone, Rtmp = e + 4, e + 16
    new_rc = Rval + 4
    ur_c = max_ur + 2
    # memoized: dump words repeat and an assemble may cost an nvdisasm round trip
    _words = {}

    def A(t, ctl):
        key = (t, tuple(sorted(ctl.items())))
        w = _words.get(key)
        if w is None:
            w = _words[key] = SE.assemble_word(m_asm, t, control=ctl)
        return w
    param_side = isinstance(side_addr, ParamSide)
    if isinstance(count_addr, ParamSide) != param_side and count_addr is not None:
        raise VTraceError("side_addr and count_addr must both be immediates or both ParamSide")
    _live = 0
    for _o in range(entry_off, len(orig_bin), 16):
        _live |= _ctrl.get(int.from_bytes(orig_bin[_o:_o + 16], "little"), "wait")
    _free = [b for b in range(6) if not (_live >> b) & 1]
    # every barrier is free at the kernel top, so when the kernel waits on all
    # six, the entry harvests may use barrier 0 there (and only there)
    if not _free and entry_off != rows[0][0]:
        raise VTraceError("kernel waits on all 6 scoreboards and entry_off is not the kernel top -- the "
                          "barrier-0 fallback is only sound at the top (nothing is pending there)")
    fb = _free[0] if _free else 0
    # Each injected store reads its registers when the memory pipe accepts it,
    # so every dump block ends with a wait on read barrier rb (sm_120a: a header
    # store read its address after the next dump rewrote it).
    rb = fb
    # Our own copy of the kernel's global descriptor, reloaded from its constant
    # slot, since a prologue dump can run before the kernel loads it.
    _first_use = next((o for o, t in rows if f"desc[UR{desc_ur}]" in t), None)
    _defs = [(o, re.search(r"c\[0x0\]\[(0x[0-9a-fA-F]+)\]", t), t) for o, t in rows
             if (_first_use is None or o < _first_use)
             and re.match(rf"(?:@!?U?P\w+\s+)?(?:LDCU|ULDC)\.64\s+UR{desc_ur}\b", t)]
    _defs = [(o, mm, t) for o, mm, t in _defs if mm]
    if not _defs:
        raise VTraceError(f"global descriptor UR{desc_ur} is not loaded by a 64-bit uniform-const load "
                          f"from a constant slot before its first use (computed/relocated descriptor) "
                          f"-- cannot re-materialize it for the injected dumps (unsupported kernel shape)")
    desc_slot = int(_defs[-1][1].group(1), 16)
    # LDCU is scoreboard-tracked; ULDC (sm_8x/9x) is fixed latency and signals no barrier
    ld_mn = "LDCU" if re.search(r"\bLDCU\.64\b", _defs[-1][2]) else "ULDC"
    ld_ctl = ({"stall": 2, "wr_barrier": fb} if ld_mn == "LDCU" else {"stall": 8})
    ud = (max_ur + 5) & ~1                       # scratch UR pair (even, past ur_c=max_ur+2 / ur_ctaid=max_ur+3)
    up = ud + 2 if param_side else ud            # ParamSide: a second scratch pair for the pointer parameter
    if up + 1 > 63:
        raise VTraceError("no free uniform-register pair for the scratch global descriptor (UR file full)")
    # the descriptor load shares `fb` with the harvests; one entry wait settles all
    desc_ld = A(f"{ld_mn}.64 UR{ud}, c[0x0][0x{desc_slot:x}]", ld_ctl)
    li = retarget_dest_reg(m_asm, lane_ic, Rlane)
    li = ((li & ~SE.CTRL_MASK) | m.control_word({"stall": 2, "wr_barrier": fb})).to_bytes(16, "little")
    # UIADD3's carry-out spelling differs per schema, so probe once
    inc_ctl = {"stall": 8, "wait_mask": 1 << rb}
    try:
        inc_word = A(f"UIADD3 UR{ur_c}, UPT, UPT, UR{ur_c}, 0x1, URZ", inc_ctl)
    except Exception:
        inc_word = A(f"UIADD3 UR{ur_c}, UR{ur_c}, 0x1, URZ", inc_ctl)

    def side_base_words(Rlo, Rlo16, first_ctl):
        """Materialize the side base into Rlo:Rlo+1 and side+16 into Rlo16:Rlo16+1;
        `first_ctl` carries the entry-barrier wait. Immediates: four MOVs.
        ParamSide: load the pointer parameter to Rtmp, then one IMAD.WIDE per base."""
        if not param_side:
            return [
                A(f"MOV R{Rlo}, 0x{side_addr & 0xffffffff:x}", first_ctl),
                A(f"MOV R{Rlo+1}, 0x{(side_addr >> 32) & 0xffffffff:x}", {"stall": 8}),
                A(f"MOV R{Rlo16}, 0x{(side_addr + 16) & 0xffffffff:x}", {"stall": 8}),
                A(f"MOV R{Rlo16+1}, 0x{((side_addr + 16) >> 32) & 0xffffffff:x}", {"stall": 8}),
            ]
        return [
            A(f"MOV R{Rtmp}, UR{up}", first_ctl),
            A(f"MOV R{Rtmp+1}, UR{up+1}", {"stall": 8}),
            A(f"MOV R{Rone}, 0x1", {"stall": 8}),
            A(f"IMAD.WIDE R{Rlo}, R{Rone}, 0x{side_addr.byte_off:x}, R{Rtmp}", {"stall": 8}),
            A(f"IMAD.WIDE R{Rlo16}, R{Rone}, 0x{side_addr.byte_off + 16:x}, R{Rtmp}", {"stall": 8}),
        ]

    # ParamSide: the pointer load rides the descriptor copy's barrier
    param_ld = ([A(f"{ld_mn}.64 UR{up}, c[0x0][0x{side_addr.cbank_off:x}]", ld_ctl)]
                if param_side else [])
    if block_dim is None:
        entry = [
            desc_ld,                                                # our scratch global descriptor
            *param_ld,
            A(f"UMOV UR{ur_c}, 0x0", {"stall": 8}),
            li,                                                      # S2R Rlane, SR_LANEID (once)
            *side_base_words(Rbase, Rbasev, {"stall": 8, "wait_mask": 1 << fb}),
        ]
    else:
        # multi-warp: each warp writes its own PWB-byte region at gtb*(PWB/32) + side
        if max_slots is None:
            raise VTraceError("multi-warp (block_dim set) requires max_slots (per-warp region cap)")
        if slot_bytes % 32 or tid_ic is None or ctaid_ic is None:
            raise VTraceError("multi-warp needs slot_bytes%32==0 and harvested tid_ic/ctaid_ic")
        pwb32 = max_slots * (slot_bytes // 32)                       # PWB / 32
        # the per-CTA warp stride is ceil(blockDim/32)*32: the decoder indexes regions densely
        pad_block = ((block_dim + 31) // 32) * 32
        Rtid, Rctaid, Rwbt, Rgtb, Rside, Rside16 = e + 7, e + 8, e + 9, e + 10, e + 12, e + 14
        ur_ctaid = max_ur + 3
        # tid reuses laneid's barrier: wait for laneid, then set fb for tid
        ti = retarget_dest_reg(m_asm, tid_ic, Rtid)
        ti = ((ti & ~SE.CTRL_MASK) | m.control_word({"stall": 2, "wr_barrier": fb, "wait_mask": 1 << fb})).to_bytes(16, "little")
        # S2UR SR_CTAID is scoreboard-tracked: a bare stall would read an unsettled ctaid
        ci = retarget_dest_reg(m_asm, ctaid_ic, ur_ctaid, kind="UR")
        ci = ((ci & ~SE.CTRL_MASK) | m.control_word({"stall": 2, "wr_barrier": fb})).to_bytes(16, "little")
        entry = [desc_ld, *param_ld, A(f"UMOV UR{ur_c}, 0x0", {"stall": 8}), li, ti, ci]
        entry += side_base_words(Rside, Rside16, {"stall": 8, "wait_mask": 1 << fb})
        entry += [
            A(f"MOV R{Rctaid}, UR{ur_ctaid}", {"stall": 8}),                       # ctaid uniform -> GPR
            A(f"IMAD R{Rwbt}, R{Rlane}, -0x1, R{Rtid}", {"stall": 8}),             # tid - laneid
            A(f"IMAD R{Rgtb}, R{Rctaid}, 0x{pad_block:x}, R{Rwbt}", {"stall": 8}), # ctaid*ceil(blockDim/32)*32 + (tid-laneid)
            A(f"IMAD.WIDE R{Rbase}, R{Rgtb}, 0x{pwb32:x}, R{Rside}", {"stall": 8}),
            A(f"IMAD.WIDE R{Rbasev}, R{Rgtb}, 0x{pwb32:x}, R{Rside16}", {"stall": 8}),
        ]
    # the clamp's predicate: the lowest one the kernel never mentions (P2R/R2P included)
    _usedp = _clamp_used_predicates(rows)
    clamp_p = next((p for p in range(7) if p not in _usedp), 7)
    if max_slots is not None and clamp_p > 6:
        raise VTraceError("kernel uses all predicates P0-P6; none free for the buffer clamp")
    pred = f"@P{clamp_p} " if max_slots is not None else ""

    def dump_block(pc, cls, base, wb):
        # the wait field covers barriers 0-5, so 1<<6 would be dropped silently
        if wb == 6:
            raise VTraceError(f"producer at 0x{pc:x} uses wr_barrier 6, which the 6-bit wait mask can't "
                              f"express — cannot guarantee a settled read (unsupported barrier)")
        wm = (1 << wb) if wb != 7 else 0
        blk = [A(f"MOV R{Rc}, UR{ur_c}", {"stall": 8})]
        if max_slots is not None:                               # buffer clamp: skip if UR_c >= MAX
            blk.append(A(f"ISETP.LT.U32.AND P{clamp_p}, PT, R{Rc}, 0x{max_slots:x}, PT", {"stall": 8}))
        blk += [
            A(f"IMAD.WIDE R{Rhslot}, R{Rc}, 0x{slot_bytes:x}, R{Rbase}", {"stall": 8}),
            A(f"IMAD.WIDE R{Rvslot}, R{Rc}, 0x{slot_bytes:x}, R{Rbasev}", {"stall": 8}),
            A(f"IMAD.WIDE R{Raddr}, R{Rlane}, 0x20, R{Rvslot}", {"stall": 8}),   # 32-byte lane cells
        ]
        if cls == "gpr":
            # exact-width, legal stores only (_store_chunks)
            for r, nreg, coff in _store_chunks(base):
                stg = {1: "STG.E", 2: "STG.E.64", 4: "STG.E.128"}[nreg]
                addr = f"R{Raddr}.64" + (f"+0x{coff:x}" if coff else "")
                blk.append(A(f"{pred}{stg} desc[UR{ud}][{addr}], R{r}",
                             {"stall": 8, "wait_mask": wm, "rd_barrier": rb}))
        elif cls == "ur":                                       # uniform value (same for the warp)
            blk += [A(f"MOV R{Rval}, UR{base}", {"stall": 8, "wait_mask": wm}),
                    A(f"{pred}STG.E desc[UR{ud}][R{Raddr}.64], R{Rval}", {"stall": 8, "rd_barrier": rb})]
        elif cls == "pred":                                     # predicate dest -> BALLOT the predicate
            blk += [A(f"VOTE.ANY R{Rval}, PT, {base}", {"stall": 8, "wait_mask": wm}),
                    A(f"{pred}STG.E desc[UR{ud}][R{Raddr}.64], R{Rval}", {"stall": 8, "rd_barrier": rb})]
        # header: PC and the active mask; off-path lanes never run the dump, so
        # the mask says which cells are valid
        blk += [
            A(f"MOV R{Rpc}, 0x{pc:x}", {"stall": 8}),
            A(f"VOTE.ANY R{Rpc+1}, PT, PT", {"stall": 8}),   # active mask (= branch submask under divergence)
            A(f"{pred}STG.E.64 desc[UR{ud}][R{Rhslot}.64], R{Rpc}",
              {"stall": 8, "rd_barrier": rb}),                  # [PC, mask]
            inc_word,                                            # UR_c += 1, after a wait on rb
        ]
        return blk

    # control transfers are skipped: the PC stream implies the fall-through
    _CTRL = frozenset("BRA BRX BRXU JMP JMX JMXU EXIT RET CALL BSSY BSYNC BREAK KILL WARPSYNC "
                      "BAR NANOSLEEP YIELD BPT RTT RPCMOV".split())
    # `window` / `only` bound the producers; localization holds only inside them
    _skip_env = _env_tainted_offsets(rows)

    producers = []                                              # [(off, cls, base, width_bytes)]
    for o, t in rows:
        if o < entry_off:
            continue
        if window is not None and not (window[0] <= o < window[1]):
            continue
        if only is not None:
            if re.sub(r"^@!?U?P\w+\s+", "", t).split(".")[0].split()[0] not in only:
                continue
        cls, base, wbytes = dest_of(t)
        if cls not in classes:
            continue
        # env-derived values (R1, in any register domain) would diverge spuriously
        if o in _skip_env:
            continue
        if cls == "gpr":
            # record the bytes the plan stores, so decode never over-reads a cell
            producers.append((o, cls, base, 4 * sum(n for _r, n, _off in _store_chunks(base))))
        elif cls == "ur":
            producers.append((o, cls, base, min(wbytes, 32)))
        elif cls == "pred" and re.fullmatch(r"P\d+", str(base)):   # per-lane predicate (not UP)
            producers.append((o, cls, base, 0))
        elif cls == "none":
            root = re.sub(r"^@!?U?P\w+\s+", "", t).split(".")[0].split()[0]
            if root not in _CTRL:
                producers.append((o, cls, None, 0))
    inserts = {entry_off: entry}
    for o, cls, base, _wbytes in producers:
        wb = _ctrl.get(int.from_bytes(orig_bin[o:o + 16], "little"), "wbar")
        inserts.setdefault(o + 16, []).extend(dump_block(o, cls, base, wb))
    # Finalize: publish UR_c to `count_addr` before every post-entry EXIT with
    # REDG.E.MAX, since divergent exits' stores are unordered and UR_c is
    # monotone (`count_addr` must start at zero). Without a RED spelling (sm_8x)
    # it is dropped and `out_info["count"]` says so.
    if out_info is not None:
        out_info["count"] = False
    if count_addr is not None:
        try:
            red = A(f"REDG.E.MAX.STRONG.GPU desc[UR{ud}][R{Rpc}.64], R{Rval}",
                    {"stall": 8, "rd_barrier": rb})
        except Exception as e:                     # schema refusal: no finalize on this arch
            red = None
            if out_info is not None:
                out_info["count_why"] = f"no assemblable MAX-reduction spelling: {str(e)[:160]}"
        if red is not None:
            if param_side:
                addr = [A(f"IMAD.WIDE R{Rpc}, R{Rone}, 0x{count_addr.byte_off:x}, R{Rtmp}", {"stall": 8})]
            else:
                addr = [A(f"MOV R{Rpc}, 0x{count_addr & 0xffffffff:x}", {"stall": 8}),
                        A(f"MOV R{Rpc+1}, 0x{(count_addr >> 32) & 0xffffffff:x}", {"stall": 8})]
            # the trailing NOP holds the EXIT until the reduction has read Rpc/Rval
            fin = [A(f"MOV R{Rval}, UR{ur_c}", {"stall": 8}), *addr, red,
                   A("NOP", {"stall": 8, "wait_mask": 1 << rb})]
            for o, t in rows:
                if o >= entry_off and re.match(r"(?:@!?U?P\w+\s+)?EXIT\b", t):
                    inserts.setdefault(o, []).extend(fin)
            if out_info is not None:
                out_info["count"] = True
    new_bin, map_text, _rep = SE.build_length_edit(orig_bin, inserts, m_asm, regcount=new_rc)
    return new_bin, map_text, new_rc, producers


# Side-buffer layout: warp g's region at g * PWB (PWB = max_slots * slot_bytes).
# Slot k is [PC u32][active_mask u32][8 reserved], then lane L's cell at
# slot+16+L*32. PC == 0 and mask == 0 ends the stream; bytes after it mean torn.

def decode_trace(buf, producers, *, slot_bytes=0x420, max_slots=None, n_warps=1, sass_map=None):
    """Raw side buffer -> {warp_index: {"warp","n_steps","clamped","torn","slots"}}.

    Each slot: {"step","off","mask","cls","width","sass","lanes":{lane:int}}, values
    for active lanes only. `clamped`: the warp filled all max_slots. `torn`: the
    index of an unwritten header with written bytes after it, else None.
    n_warps > 1 requires max_slots."""
    prod = {o: (cls, w) for (o, cls, _b, w) in producers}
    if n_warps > 1 and not max_slots:
        raise VTraceError("decode_trace: multi-warp needs max_slots (region stride)")
    pwb = (max_slots * slot_bytes) if (max_slots and n_warps > 1) else len(buf)
    warps = {}
    for w in range(n_warps):
        base = w * pwb
        bound = max_slots if max_slots else max(0, (len(buf) - base) // slot_bytes)
        slots, torn = [], None
        for k in range(bound):
            so = base + k * slot_bytes
            if so + 16 > len(buf):
                break
            pc, mask = struct.unpack_from("<II", buf, so)
            if pc == 0 and mask == 0:
                # the rest of the region must be zero, or a store landed in the wrong slot
                end = min(len(buf), base + bound * slot_bytes)
                if buf.count(0, so, end) != end - so:
                    torn = k
                break
            meta = prod.get(pc)
            cls = meta[0] if meta else None
            width = meta[1] if meta else 0
            lanes = {}
            if cls == "gpr" and width:
                for L in range(32):
                    if mask & (1 << L):
                        co = so + 16 + L * 32
                        lanes[L] = int.from_bytes(buf[co:co + width], "little")
            elif cls in ("ur", "pred"):
                for L in range(32):
                    if mask & (1 << L):
                        co = so + 16 + L * 32
                        lanes[L] = int.from_bytes(buf[co:co + 4], "little")
            slots.append({"step": k, "off": pc, "mask": mask, "cls": cls, "width": width,
                          "sass": (sass_map or {}).get(pc, ""), "lanes": lanes})
        warps[w] = {"warp": w, "n_steps": len(slots),
                    "clamped": bool(max_slots) and len(slots) == max_slots, "slots": slots,
                    "torn": torn}
    return warps


def refuse_torn(warps):
    """Raise VTraceTorn when any warp is torn: the stream is unreadable past it."""
    torn = sorted((w, wd["torn"]) for w, wd in warps.items() if wd["torn"] is not None)
    if torn:
        raise VTraceTorn("torn dump: no header at " + ", ".join(f"warp {w} slot {k}" for w, k in torn[:8])
                         + (f" (+{len(torn) - 8} more warps)" if len(torn) > 8 else "")
                         + ", yet later bytes of that warp's region are written: a dump store "
                         "landed in another slot, so the stream cannot be read")


# Capture: run the kernel plain and instrumented on one Launcher (pointers stay
# put), check instrumented output == reference bit-exactly, decode the buffer.
SLOT_BYTES = 0x420


def _hidden_desc_ur(rows, orig_bin, m_asm):
    """The global descriptor UR of a kernel whose disassembly does not show one
    (sm_8x prints `STG.E [R4.64], R7` with the UR in "reserved" bits). Re-assemble
    the first STG with `desc[URk]` for each 64-bit uniform-constant load target k
    and keep the k whose bits match; no bit position is assumed."""
    cands = sorted({int(u) for _o, t in rows
                    for u in re.findall(r"(?:LDCU|ULDC)\.64\s+UR(\d+),\s*c\[0x0\]", t)})
    row = next(((o, t) for o, t in rows
                if re.match(r"(?:@!?U?P\w+\s+)?STG\b", t) and "desc[" not in t), None)
    if row is None or not cands:
        return None
    o, t = row
    m, asm = m_asm
    orig = int.from_bytes(orig_bin[o:o + 16], "little") & ~SE.CTRL_MASK
    for k in cands:
        spelled = re.sub(r"\[R(\d+)\.64", rf"desc[UR{k}][R\1.64", t, count=1)
        try:
            ic = int.from_bytes(SE.assemble_word(m_asm, spelled, control={"stall": 1}), "little")
        except Exception:
            continue
        # the explicit spelling differs from the hidden form by one addressing bit (sm_89)
        spans = [(start, ln) for op in asm.variants[asm.route(ic)].get("operands", [])
                 for sub in (op.get("sub_operands") or []) if sub.get("kind") == "UR"
                 for start, ln in sub.get("bits", [])]
        if len(spans) != 1:
            continue                 # a split or absent UR field: refuse, don't guess
        (start, ln), = spans
        ur_bits = ((1 << ln) - 1) << start
        diff = ((ic & ~SE.CTRL_MASK) ^ orig) & ~ur_bits
        ur_val = (orig >> start) & ((1 << ln) - 1)
        if bin(diff).count("1") <= 1 and ur_val == k:
            return k
    return None


def _cuda_tool(name, override=None):
    """The compile toolkit's ``name`` by ``rsi_core.toolkit.cuda_tool`` (ROOT before ``$CUDA_BIN`` and
    PATH, because an older toolkit's cuobjdump ``-elf`` can refuse a cubin a newer one built), refused by name when missing."""
    try:
        found = _toolkit.cuda_tool(name, override)
    except ValueError as exc:
        raise VTraceError(str(exc)) from None
    if found is None:
        raise VTraceError(f"could not find {name}; install the CUDA toolkit {_toolkit.RELEASE} or set "
                          f"${override or 'CUDA_BIN'}")
    return found


def _nvcc():
    """KernelScope's nvcc: ``$CUDA_BIN``'s first (it may be a wrapper that names the host compiler, or a
    self-host release's bundled toolkit), then the compile toolkit's by ``_cuda_tool``."""
    cb = os.environ.get("CUDA_BIN")
    p = cb and os.path.join(cb, "nvcc")
    return p if p and os.path.isfile(p) and os.access(p, os.X_OK) else _cuda_tool("nvcc")


def kernel_param_cbank(cubin_path, kernel):
    """(cbank_base, {ordinal: (offset, size)}) for `kernel`'s parameters from the
    ELF's EIATTR_PARAM_CBANK / EIATTR_KPARAM_INFO (0x160 on sm_8x, 0x380 on sm_120a)."""
    elf = _sh([_cuda_tool("cuobjdump", "CUOBJDUMP"), "-elf", cubin_path]).stdout
    # match the `.nv.info.<kernel>` section header line, not the section table
    m = re.search(rf"^\.nv\.info\.{re.escape(kernel)}\s*$(.*?)(?=^\.\S|\Z)",
                  elf, re.S | re.M)
    if not m:
        raise VTraceError(f"no .nv.info.{kernel} section in {cubin_path}")
    sec = m.group(1)
    mb = re.search(r"EIATTR_PARAM_CBANK.*?Value:\s*0x[0-9a-fA-F]+\s+(0x[0-9a-fA-F]+)", sec, re.S)
    if not mb:
        raise VTraceError(f"no EIATTR_PARAM_CBANK for kernel {kernel!r} in {cubin_path}")
    base = int(mb.group(1), 16) & 0xffff
    params = {}
    for mm in re.finditer(r"EIATTR_KPARAM_INFO.*?Ordinal\s*:\s*(0x[0-9a-fA-F]+)\s+Offset\s*:\s*"
                          r"(0x[0-9a-fA-F]+)\s+Size\s*:\s*(0x[0-9a-fA-F]+)", sec, re.S):
        params[int(mm.group(1), 16)] = (int(mm.group(2), 16), int(mm.group(3), 16))
    if not params:
        raise VTraceError(f"no EIATTR_KPARAM_INFO for kernel {kernel!r} in {cubin_path}")
    return base, params


def _kernel_meta(cubin_path, kernel=None, m_asm=None, orig_bin=None):
    """(rows, entry_off, desc_ur, max_ur, orig_regcount) for `kernel`, rows
    filtered to it. entry_off is the kernel top. `m_asm` + `orig_bin` enable
    the hidden-descriptor fallback."""
    rows = _disasm_rows(cubin_path, kernel)
    if not rows:
        raise VTraceError(f"no SASS rows for kernel {kernel!r} in {cubin_path} (wrong kernel name?)")
    # the target kernel's own regcount, or the scratch registers clobber it
    elf = _sh([_cuda_tool("cuobjdump", "CUOBJDUMP"), "-elf", cubin_path]).stdout
    m = (re.search(rf"function:\s*{re.escape(kernel)}\b[^\n]*?register count:\s*(\d+)", elf) if kernel
         else re.search(r"register count:\s*(\d+)", elf))
    if not m:
        raise VTraceError(f"could not read register count for kernel {kernel!r} from {cubin_path}")
    orig_rc = int(m.group(1))
    # any global STG/RED/ATOM's descriptor works: descriptors set the space, not the address
    dsrc = next((t for _, t in rows if "desc[UR" in t and re.search(r"\b(STG|RED|ATOM)", t)), None)
    if dsrc:
        desc_ur = int(re.search(r"desc\[UR(\d+)\]", dsrc).group(1))
    else:
        desc_ur = (_hidden_desc_ur(rows, orig_bin, m_asm)
                   if m_asm is not None and orig_bin is not None else None)
        if desc_ur is None:
            raise VTraceError("kernel has no global store/atomic (STG/RED/ATOM) with a `desc[UR..]` to "
                              "borrow a global-memory descriptor from, and no STG whose bytes name a "
                              "hidden one (unsupported kernel shape for injection)")
    urs = re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows))
    max_ur = max(int(u) for u in urs) if urs else 4
    # the entry block runs before any `@P EXIT` and dumps record the active mask
    entry_off = rows[0][0]
    return rows, entry_off, desc_ur, max_ur, orig_rc


def _dump(cubin_path, workdir, cuda_edit):
    dd = os.path.join(tempfile.mkdtemp(dir=workdir), "d")
    _sh([cuda_edit, "dump", cubin_path, dd])
    return dd


def _dump_bin(dumpdir, kernel):
    """`<dumpdir>/cubin0/<stem>.bin` of `kernel`; cuda-edit hashes long names, so
    the stem comes from the dump's manifest."""
    import json
    with open(os.path.join(dumpdir, "manifest.json")) as f:
        manifest = json.load(f)
    for c in manifest.get("cubins", []):
        if c.get("dir") != "cubin0":
            continue
        for k in c.get("kernels", []):
            if k.get("name") == kernel:
                return os.path.join(dumpdir, "cubin0", k["bin"])
    raise VTraceError(f"cuda-edit dump {dumpdir} has no kernel {kernel!r} in cubin0")


def _apply(dumpdir, kernel, new_bin, map_text, workdir, cuda_edit):
    bin_path = _dump_bin(dumpdir, kernel)
    open(bin_path, "wb").write(new_bin)
    open(bin_path[:-len(".bin")] + ".map", "w").write(map_text)
    out = os.path.join(tempfile.mkdtemp(dir=workdir), "inst.cubin")
    r = subprocess.run([cuda_edit, "apply", dumpdir, out], capture_output=True, text=True)
    if r.returncode:
        raise VTraceError("cuda-edit apply failed: " + r.stderr.strip())
    inst = open(out, "rb").read()
    # an injection on a suspended arch refuses (sass_sched/suspended.py)
    sys.path.insert(0, os.path.join(_HERE, "stall"))
    from sass_sched.suspended import refuse_changed_cubin, SuspendedEditError
    try:
        base = open(os.path.join(dumpdir, "cubin0", "cubin.cubin"), "rb").read()
    except OSError:
        base = None
    try:
        refuse_changed_cubin(base, inst, "sass_vtrace injection")
    except SuspendedEditError as e:
        try:
            os.unlink(out)                  # no changed output stays on disk
        except OSError:
            pass
        raise VTraceError(str(e)) from None
    # every .nv.info table of code offsets still holds (rsi_core.nvinfo_tables)
    from rsi_core import nvinfo_tables as _tables
    problems = (_tables.check_cubin(base, inst, {kernel: _tables.map_rows(map_text)}) if base is not None
                else ["the dump's cubin0/cubin.cubin cannot be read, so the tables cannot be judged"])
    if problems:
        try:
            os.unlink(out)
        except OSError:
            pass
        raise VTraceError("nvinfo_tables: the injection would leave the .nv.info tables of code "
                          "offsets wrong, so nothing was written:\n  " + "\n  ".join(problems[:12]))
    return inst


def capture_via_launcher(cubin_path, launcher, *, max_slots=512, classes=("gpr",),
                         window=None, only=None, m_asm=None, srs=None, workdir=None, cuda_edit=CE_DEFAULT):
    """Per-warp value trace of `cubin_path` launched per `launcher.spec`:
    {warps, producers, sass_map, output, ref, gate_ok, clamped, n_warps, count,
    regcount, window, only}. gate_ok: instrumented output bit-identical to the
    reference. clamped: some warp filled max_slots, so localization past it is
    inconclusive. `window` / `only` bound the instrumented producers."""
    spec = launcher.spec
    cu = launcher.cu
    if m_asm is None:
        m_asm = SE.load_assembler(_SCHEMA)
    if srs is None:
        srs = harvest_srs(cuda_edit, workdir=workdir)
    n_warps = spec.n_warps
    if n_warps > 1 and (spec.block[1] != 1 or spec.block[2] != 1 or spec.grid[1] != 1 or spec.grid[2] != 1):
        raise VTraceError("multi-warp trace requires an x-only grid/block; 2D/3D warpid partitioning "
                          "is not supported yet (fail-loud rather than mislabel warps)")
    rows, entry_off, desc_ur, max_ur, orig_rc = _kernel_meta(cubin_path, spec.kernel)
    sass_map = {o: t for o, t in rows}
    dumpdir = _dump(cubin_path, workdir, cuda_edit)
    orig_bin = open(_dump_bin(dumpdir, spec.kernel), "rb").read()

    ref = launcher.run(open(cubin_path, "rb").read())                 # uninstrumented reference

    side_size = n_warps * max_slots * SLOT_BYTES + SLOT_BYTES         # + one guard slot
    side = cu.mem_alloc(side_size); cu.memset_d8(side, 0, side_size)
    cnt = cu.mem_alloc(4); cu.memset_d8(cnt, 0, 4)
    try:
        kw = dict(max_slots=max_slots, count_addr=cnt, classes=classes, window=window, only=only)
        if n_warps > 1:
            kw.update(block_dim=spec.block[0], tid_ic=srs["tid"], ctaid_ic=srs["ctaid"])
        new_bin, map_text, regcount, producers = build_full_sweep(
            orig_bin, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur, orig_regcount=orig_rc,
            max_ur=max_ur, side_addr=side, lane_ic=srs["laneid"], **kw)
        inst = _apply(dumpdir, spec.kernel, new_bin, map_text, workdir, cuda_edit)
        out = launcher.run(inst)                                      # instrumented run
        gate_ok = all(out[k] == ref[k] for k in ref)
        buf = cu.dtoh(side, side_size)
        count = struct.unpack("<I", cu.dtoh(cnt, 4))[0]
    finally:
        cu.free(side); cu.free(cnt)
    warps = decode_trace(buf, producers, slot_bytes=SLOT_BYTES, max_slots=max_slots,
                         n_warps=n_warps, sass_map=sass_map)
    refuse_torn(warps)                # a torn stream would compare as a shorter one
    # one warp: the finalize count is exact; multi-warp: fall back to n_steps == max_slots
    clamped = (count > max_slots) if n_warps == 1 else any(w["clamped"] for w in warps.values())
    return dict(warps=warps, producers=producers, sass_map=sass_map, output=out, ref=ref,
                gate_ok=gate_ok, clamped=clamped, n_warps=n_warps, count=count, regcount=regcount,
                window=list(window) if window else None, only=sorted(only) if only else None)


def capture_pair(base_cubin, edit_cubin, spec_json, *, max_slots=512, classes=("gpr",),
                 window=None, only=None, workdir=None, cuda_edit=CE_DEFAULT, python=None):
    """Capture both cubins in one worker subprocess sharing one context and
    Launcher, so device pointers match across the traces and an illegal launch
    (CUDA 715) wedges the child, not this tool. Returns [base, edit] results;
    raises VTraceError with the child's stderr on failure."""
    import pickle, json as _json
    py = python or sys.executable
    out = tempfile.mkdtemp(prefix="vt_cappair_", dir=workdir)
    cfg = os.path.join(out, "cfg.json")
    _json.dump({"spec": spec_json, "max_slots": max_slots, "classes": list(classes),
                "window": list(window) if window else None, "only": sorted(only) if only else None,
                "out_dir": out}, open(cfg, "w"))
    cmd = [py, os.path.abspath(__file__), "--capture-worker", cfg, base_cubin, edit_cubin]
    r = subprocess.run(cmd, capture_output=True, text=True)
    respkl = os.path.join(out, "result.pkl")
    from rsi_core import plain_pickle
    if r.returncode != 0 or not os.path.exists(respkl):
        raise VTraceError(f"capture subprocess failed (rc={r.returncode}); the instrumented launch may "
                          f"have faulted (unsupported kernel / bad edit). stderr tail:\n{r.stderr[-1200:]}")
    with open(respkl, "rb") as f:
        return plain_pickle.loads(f.read())


def _capture_worker_main(argv):
    """`--capture-worker <cfg.json> <cubin>...`; cfg = {spec, max_slots, classes,
    window, only, out_dir}. Pickles the result list to out_dir/result.pkl."""
    import pickle, json as _json
    import launch_spec as LS
    import cuda_driver as CD
    cfg = _json.load(open(argv[0]))
    cubins = argv[1:]
    spec = LS.LaunchSpec.load(cfg["spec"])
    m_asm = SE.load_assembler(_SCHEMA)
    cu = CD.Cuda()
    L = LS.Launcher(spec, cu).setup()
    srs = harvest_srs(workdir=cfg["out_dir"])
    window = tuple(cfg["window"]) if cfg["window"] else None
    only = frozenset(cfg["only"]) if cfg["only"] else None
    results = [capture_via_launcher(c, L, max_slots=cfg["max_slots"], classes=tuple(cfg["classes"]),
                                    window=window, only=only, m_asm=m_asm, srs=srs, workdir=cfg["out_dir"])
               for c in cubins]
    pickle.dump(results, open(os.path.join(cfg["out_dir"], "result.pkl"), "wb"))
    return 0


# Host-side instrumentation for a runner that allocates the buffers (the
# KernelBox MCP worker): the dump region rides inside a pointer-parameter buffer
#   carrier buffer = [payload: payload_bytes][pad to 256][side region][count u32 + pad]

def carrier_layout(payload_bytes, n_warps, max_slots, slot_bytes=SLOT_BYTES):
    """Byte offsets of the appended dump region inside the carrier buffer."""
    side_off = (int(payload_bytes) + 255) & ~255
    side_bytes = n_warps * max_slots * slot_bytes + slot_bytes      # + one guard slot
    count_off = side_off + side_bytes
    return {"slot_bytes": slot_bytes, "max_slots": int(max_slots), "n_warps": int(n_warps),
            "payload_bytes": int(payload_bytes), "side_off": side_off,
            "side_bytes": side_bytes, "count_off": count_off,
            "total_bytes": count_off + 16}


def instrument_carrier(cubin_path, kernel, *, arch, schema_path, carrier_ordinal,
                       payload_bytes, n_warps, block_dim, max_slots=512, classes=("gpr",),
                       window=None, only=None, workdir=None, cuda_edit=CE_DEFAULT):
    """Instrument `kernel` so every dump lands in the carrier layout, relative to
    pointer parameter `carrier_ordinal`. Returns (inst_cubin_bytes, layout), the
    layout being everything `decode_dump` needs. Host-only: nvcc, cuda-edit,
    nvdisasm, cuobjdump and the schema's assembler."""
    workdir = workdir or tempfile.mkdtemp(prefix="vt_inst_")
    if n_warps > 1 and block_dim is None:
        raise VTraceError("multi-warp instrumentation needs block_dim (x-only launch)")
    # fail early, as the length editor would (sass_edit._xfer_refusal); callers key on exit 2
    for _o, _t in _disasm_rows(cubin_path, kernel):
        if re.match(r"(?:@!?U?P\w+\s+)?(?:CALL|RET)\b", _t):
            raise VTraceError(f"instruction at 0x{_o:x} ({_t.split()[0]}) is a CALL/RET "
                              "subroutine boundary (e.g. an FP64 division/sqrt/transcendental, "
                              "or the FP32 IEEE-division slow path, compiled as a call); a "
                              "length-changing edit across it is not supported (fail-closed)")
    m_asm = SE.load_assembler(schema_path)
    srs = harvest_srs(cuda_edit, arch, workdir=workdir)
    dumpdir = _dump(cubin_path, workdir, cuda_edit)
    orig_bin = open(_dump_bin(dumpdir, kernel), "rb").read()
    rows, entry_off, desc_ur, max_ur, orig_rc = _kernel_meta(cubin_path, kernel, m_asm, orig_bin)
    base, params = kernel_param_cbank(cubin_path, kernel)
    if carrier_ordinal not in params:
        raise VTraceError(f"kernel {kernel!r} has no parameter ordinal {carrier_ordinal} "
                          f"(has {sorted(params)})")
    p_off, p_size = params[carrier_ordinal]
    if p_size != 8:
        raise VTraceError(f"carrier parameter {carrier_ordinal} is {p_size} bytes, not a 64-bit pointer")
    lay = carrier_layout(payload_bytes, n_warps, max_slots)
    cb = base + p_off
    kw = dict(max_slots=max_slots, count_addr=ParamSide(cb, lay["count_off"]),
              classes=classes, window=window, only=only)
    if n_warps > 1:
        kw.update(block_dim=block_dim, tid_ic=srs["tid"], ctaid_ic=srs["ctaid"])
    info = {}
    new_bin, map_text, regcount, producers = build_full_sweep(
        orig_bin, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur, orig_regcount=orig_rc,
        max_ur=max_ur, side_addr=ParamSide(cb, lay["side_off"]), lane_ic=srs["laneid"],
        out_info=info, **kw)
    inst = _apply(dumpdir, kernel, new_bin, map_text, workdir, cuda_edit)
    lay.update({
        "schema": "sass-isa/vtrace-carrier-layout@1",
        "kernel": kernel, "arch": arch, "carrier_ordinal": int(carrier_ordinal),
        "carrier_cbank_off": cb, "entry_off": entry_off, "regcount": regcount,
        "orig_regcount": orig_rc, "desc_ur": desc_ur, "count": bool(info.get("count")),
        "count_why": info.get("count_why"),
        "classes": list(classes), "window": list(window) if window else None,
        "only": sorted(only) if only else None,
        # producers: [off, cls, base, width]; base is dest_of's run tuple (lists here)
        "producers": [[o, cls, ([list(r) for r in b] if isinstance(b, tuple) else b), w]
                      for o, cls, b, w in producers],
        "sass_map": {str(o): t for o, t in rows},
    })
    return inst, lay


def decode_dump(layout, carrier_bytes):
    """Carrier bytes -> {"warps", "count", "clamped", "n_warps"}. `count` is the
    finalize's exact total, or None (then `clamped` is the per-warp
    `n_steps == max_slots` signal). A torn stream raises VTraceTorn."""
    so, sb = layout["side_off"], layout["side_bytes"]
    if len(carrier_bytes) < so + sb:
        raise VTraceError(f"carrier buffer is {len(carrier_bytes)} bytes; the dump region needs "
                          f"{so + sb} (side_off 0x{so:x} + side_bytes 0x{sb:x})")
    producers = [(o, cls, (tuple(tuple(r) for r in b) if isinstance(b, list) else b), w)
                 for o, cls, b, w in layout["producers"]]
    sass_map = {int(k): v for k, v in (layout.get("sass_map") or {}).items()}
    n_warps, max_slots = layout["n_warps"], layout["max_slots"]
    warps = decode_trace(bytes(carrier_bytes[so:so + sb]), producers, slot_bytes=layout["slot_bytes"],
                         max_slots=max_slots, n_warps=n_warps, sass_map=sass_map)
    refuse_torn(warps)
    count = None
    if layout.get("count") and len(carrier_bytes) >= layout["count_off"] + 4:
        count = struct.unpack_from("<I", carrier_bytes, layout["count_off"])[0]
    if count is not None and n_warps == 1:
        clamped = count > max_slots
    else:
        clamped = any(w["clamped"] for w in warps.values())
    return {"warps": warps, "count": count, "clamped": clamped, "n_warps": n_warps}


def _instrument_main(argv):
    """`--instrument <cfg.json>`: cfg = {cubin, kernel, arch, schema, cuda_edit?,
    carrier_ordinal, payload_bytes, n_warps, block_dim, max_slots, classes, window,
    only, out_dir}; writes inst.cubin and layout.json. A VTraceError exits 2 with
    the message on the last stderr line, so callers can tell a refusal from a crash."""
    import json as _json
    cfg = _json.load(open(argv[0]))
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    try:
        inst, lay = instrument_carrier(
            cfg["cubin"], cfg["kernel"], arch=cfg["arch"], schema_path=cfg["schema"],
            carrier_ordinal=int(cfg["carrier_ordinal"]), payload_bytes=int(cfg["payload_bytes"]),
            n_warps=int(cfg["n_warps"]), block_dim=cfg.get("block_dim"),
            max_slots=int(cfg.get("max_slots", 512)), classes=tuple(cfg.get("classes") or ("gpr",)),
            window=tuple(cfg["window"]) if cfg.get("window") else None,
            only=frozenset(cfg["only"]) if cfg.get("only") else None,
            workdir=out_dir, cuda_edit=cfg.get("cuda_edit") or CE_DEFAULT)
    except (VTraceError, SE.LengthEditError) as e:
        print(f"vtrace-unsupported: {e}", file=sys.stderr)
        return 2
    open(os.path.join(out_dir, "inst.cubin"), "wb").write(inst)
    _json.dump(lay, open(os.path.join(out_dir, "layout.json"), "w"))
    return 0


def _decode_main(argv):
    """`--decode <layout.json> <carrier.bin> <out.json>`: lane keys are strings."""
    import json as _json
    lay = _json.load(open(argv[0]))
    buf = open(argv[1], "rb").read()
    try:
        dec = decode_dump(lay, buf)
    except VTraceTorn as e:                        # a capture defect: not a refusal (2)
        print(f"vtrace-decode: {e}", file=sys.stderr)
        return 3
    except VTraceError as e:
        print(f"vtrace-decode: {e}", file=sys.stderr)
        return 2
    dec["warps"] = {str(w): dict(wd, slots=[dict(s, lanes={str(k): v for k, v in s["lanes"].items()})
                                            for s in wd["slots"]])
                    for w, wd in dec["warps"].items()}
    _json.dump(dec, open(argv[2], "w"))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--capture-worker":
        raise SystemExit(_capture_worker_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "--instrument":
        raise SystemExit(_instrument_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "--decode":
        raise SystemExit(_decode_main(sys.argv[2:]))
    if "--selftest" in sys.argv:
        import sass_vtrace_selftest
        raise SystemExit(sass_vtrace_selftest.run())
    print(__doc__)
