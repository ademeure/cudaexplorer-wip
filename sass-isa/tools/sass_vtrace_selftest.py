"""CPU and GPU selftests for sass_vtrace (`sass_vtrace.py --selftest`)."""
from __future__ import annotations
import importlib.util
import os, re, struct, subprocess, tempfile, ctypes as C

from sass_vtrace import (
    CE_DEFAULT, SE, VTraceError, _HERE, _RW, _R_RE, _SCHEMA, _clamp_used_predicates, _cuda_tool, _disasm,
    _disasm_rows, _dump, _env_tainted_offsets, _gpu_ready, _kernel_meta, _nvcc, _sh, _store_chunks,
    build_full_sweep, capture_pair, capture_via_launcher, decode_trace, dest_of, harvest_laneid,
    harvest_srs, inject_single_dump, retarget_dest_reg)
from rsi_core import ctrl as _ctrl  # noqa: E402  (sass_vtrace put tools/ on sys.path)


def _cuobjdump():
    """The cuobjdump the tool itself reads cubins with (``sass_vtrace._kernel_meta``), so a selftest's
    own reads never run an older one from PATH; the cubins come from ``_nvcc``, KernelScope's nvcc."""
    return _cuda_tool("cuobjdump", "CUOBJDUMP")


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _selftest_decode():
    """GPU-free: decode_trace on a hand-packed side buffer."""
    SLOT = 0x420
    producers = [(0x100, "gpr", 4, 8), (0x110, "ur", 200, 0), (0x120, "none", None, 0)]
    sass_map = {0x100: "DADD R4, R4, R6", 0x110: "UMOV UR200, 0x5", 0x120: "STG.E [R2], R4"}

    def pack_warp(vals100, mask100, ur110, mask110, mask120):
        reg = bytearray(4 * SLOT)  # 3 slots + terminator
        struct.pack_into("<II", reg, 0 * SLOT, 0x100, mask100)
        for L, v in vals100.items():
            struct.pack_into("<d", reg, 0 * SLOT + 16 + L * 32, v)
        struct.pack_into("<II", reg, 1 * SLOT, 0x110, mask110)
        for L in range(32):
            if mask110 & (1 << L):
                struct.pack_into("<I", reg, 1 * SLOT + 16 + L * 32, ur110)
        struct.pack_into("<II", reg, 2 * SLOT, 0x120, mask120)
        return bytes(reg)

    w0 = pack_warp({0: 1.0, 1: 2.0, 3: 4.0}, 0b1011, 0xABCD, 0b1011, 0xFF)
    w1 = pack_warp({0: 9.0, 2: 7.0}, 0b0101, 0x1234, 0b0101, 0x0F)
    buf = w0 + w1

    dec = decode_trace(buf, producers, slot_bytes=SLOT, max_slots=4, n_warps=2, sass_map=sass_map)
    ok = True
    s = dec[0]["slots"]
    ok &= dec[0]["n_steps"] == 3 and not dec[0]["clamped"]
    ok &= s[0]["cls"] == "gpr" and s[0]["width"] == 8 and s[0]["off"] == 0x100
    ok &= struct.pack("<d", 1.0) == s[0]["lanes"][0].to_bytes(8, "little")
    ok &= set(s[0]["lanes"]) == {0, 1, 3}           # lane 2 masked off -> absent
    ok &= struct.pack("<d", 4.0) == s[0]["lanes"][3].to_bytes(8, "little")
    ok &= s[1]["cls"] == "ur" and s[1]["lanes"][0] == 0xABCD and set(s[1]["lanes"]) == {0, 1, 3}
    ok &= s[2]["cls"] == "none" and s[2]["lanes"] == {} and s[2]["mask"] == 0xFF
    ok &= s[0]["sass"] == "DADD R4, R4, R6"
    # warp 1 is a DISTINCT region (stride PWB) with its own values
    s1 = dec[1]["slots"]
    ok &= dec[1]["n_steps"] == 3 and set(s1[0]["lanes"]) == {0, 2}
    ok &= struct.pack("<d", 9.0) == s1[0]["lanes"][0].to_bytes(8, "little")
    ok &= s1[1]["lanes"][2] == 0x1234
    # clamp signal: same buffer read with max_slots=3 fills exactly 3 -> clamped True
    dec_clamped = decode_trace(buf, producers, slot_bytes=SLOT, max_slots=3, n_warps=2, sass_map=sass_map)
    ok &= dec_clamped[0]["clamped"] is True and dec_clamped[0]["n_steps"] == 3
    print(f"  [P5 decode] layout GPR/UR/none + per-lane mask + 2-warp region stride + clamp flag: "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_taint():
    """GPU-free: R1 taint across GPR/UR/predicate, laundering at loads, slot
    provenance, loop back-edges, and no over-taint of clean code."""
    def off(rows):  # rows given as [(offset, text)]; return sorted skipped offsets
        return sorted(_env_tainted_offsets(rows))
    cases = {
        # direct GPR address (local-array base): skip R1 + derived, trace the DFMA on the laundered reload
        "gpr+launder": ([(0x00, "MOV R1, c[0x0][0x28]"), (0x10, "MOV R2, R1"),
                         (0x20, "IADD3 R0, R2, 0x40, RZ"), (0x30, "LDL.64 R4, [R0]"),
                         (0x40, "DFMA R6, R4, R8, R10")], {0x00, 0x10, 0x20}),
        # UR laundering: R2UR moves the stack addr to a UR, MOV brings it back -> all skipped, DFMA not
        "ur-launder":  ([(0x10, "MOV R2, R1"), (0x20, "R2UR UR8, R2"),
                         (0x30, "MOV R5, UR8"), (0x40, "DFMA R10, R10, R12, R14")], {0x10, 0x20, 0x30}),
        # predicate laundering: ISETP on the stack addr, P2R reads the predicate file back to a GPR
        "pred-launder":([(0x10, "MOV R2, R1"), (0x20, "ISETP.NE.U32.AND P0, PT, R2, RZ, PT"),
                         (0x30, "P2R R5, PR, RZ, 0x1"), (0x40, "DFMA R10, R10, R12, R14")], {0x10, 0x20, 0x30}),
        # guard predicate: a write GATED by a stack-derived predicate is load-dependent
        "guard-pred":  ([(0x10, "MOV R2, R1"), (0x20, "ISETP.LT.AND P0, PT, R2, 0x1000, PT"),
                         (0x30, "@P0 MOV R5, R6"), (0x40, "DFMA R10, R10, R12, R14")], {0x10, 0x20, 0x30}),
        # register REUSE: a tainted reg reassigned from clean sources becomes clean (not skipped)
        "reg-reuse":   ([(0x10, "MOV R2, R1"), (0x20, "IADD3 R2, R7, R8, RZ"),
                         (0x30, "DFMA R10, R2, R12, R14")], {0x10}),
        # a load under a tainted predicate must not launder
        "pred-load":   ([(0x10, "MOV R2, R1"), (0x20, "ISETP.NE.AND P0, PT, R2, RZ, PT"),
                         (0x30, "@P0 LDG.E R4, desc[UR6][R8.64]"), (0x40, "DFMA R10, R4, R12, R14")],
                        {0x10, 0x20, 0x30, 0x40}),
        # the P2R mask selects P1, not the tainted P0: R5 stays clean
        "p2r-mask":    ([(0x10, "MOV R2, R1"), (0x20, "ISETP.NE.AND P0, PT, R2, RZ, PT"),
                         (0x30, "P2R R5, PR, RZ, 0x2"), (0x40, "DFMA R10, R5, R12, R14")], {0x10, 0x20}),
        # a reload of a tainted spill slot stays tainted
        "spill-reload":([(0x00, "IADD3 R4, R1, 0x100, RZ"), (0x10, "STL.64 [R1+0x8], R4"),
                         (0x20, "LDL.64 R6, [R1+0x8]"), (0x30, "IADD3 R8, R6, 0x40, RZ")],
                        {0x00, 0x20, 0x30}),
        # a spill under a tainted guard taints the slot even with a clean value
        "guarded-spill":([(0x00, "MOV R2, R1"), (0x10, "ISETP.NE.U32.AND P0, PT, R2, RZ, PT"),
                          (0x20, "@P0 STL [R1+0x10], R5"), (0x30, "LDL R4, [R1+0x10]"),
                          (0x40, "DFMA R6, R4, R8, R10")], {0x00, 0x10, 0x30, 0x40}),
        # negative-offset canonical slot spelling ([R1+-imm]) is tracked too
        "neg-offset":  ([(0x00, "IADD3 R4, R1, 0x100, RZ"), (0x10, "STL.64 [R1+-0x10], R4"),
                         (0x20, "LDL.64 R6, [R1+-0x10]"), (0x30, "IADD3 R8, R6, 0x40, RZ")],
                        {0x00, 0x20, 0x30}),
        # slot precision: a reload from a DISJOINT stack slot still launders (no coverage lost)
        "slot-disjoint":([(0x00, "IADD3 R4, R1, 0x100, RZ"), (0x10, "STL.64 [R1+0x8], R4"),
                          (0x20, "LDL R6, [R1+0x18]"), (0x30, "IADD3 R8, R6, 0x40, RZ")], {0x00}),
        # a tainted spill through a derived base goes wild: no reload launders
        "wild-spill":  ([(0x00, "IADD3 R4, R1, 0x100, RZ"), (0x10, "STL [R4], R4"),
                         (0x20, "LDL R6, [R4]"), (0x30, "IADD3 R8, R6, 0x40, RZ")],
                        {0x00, 0x20, 0x30}),
        # matrix loads launder
        "ldsm-launder":([(0x00, "MOV R2, R1"), (0x10, "LDSM.16.M88.4 R4, [R2]"),
                         (0x20, "IADD3 R8, R4, 0x10, RZ")], {0x00}),
        # LDGSTS does not: its trailing predicate is control, not loaded data
        "ldgsts-no-launder": ([(0x00, "MOV R2, R1"), (0x10, "ISETP.NE.U32.AND P1, PT, R2, RZ, PT"),
                               (0x20, "LDGSTS.E.BYPASS.128 [R10], desc[UR6][R8.64], !P1"),
                               (0x30, "P2R R5, PR, RZ, 0x2"), (0x40, "IADD3 R9, R5, 0x1, RZ")],
                              {0x00, 0x10, 0x20, 0x30, 0x40}),
        # R7 is recomputed from R1 at the loop tail and read at the head
        "loop-backedge": ([(0x100, "IADD3 R6, R7, 0x10, RZ"), (0x180, "IADD3 R7, R1, 0x100, RZ")],
                          {0x100, 0x180}),
        # a clean recompute after the back-edge must not erase loop-carried taint;
        # the kill itself stays traced
        "loop-backedge-kill": ([(0x100, "IADD3 R6, R7, 0x10, RZ"), (0x180, "IADD3 R7, R1, 0x100, RZ"),
                                (0x190, "BRA 0x100"), (0x1a0, "IADD3 R7, R2, R3, RZ")],
                               {0x100, 0x180}),
        # no false taint: a plain FP kernel touches no stack state -> nothing skipped
        "clean":       ([(0x10, "LDG.E.64 R4, desc[UR4][R2.64]"), (0x20, "DFMA R6, R4, R8, R10"),
                         (0x30, "STG.E.64 desc[UR4][R2.64], R6")], set()),
    }
    ok = True
    for name, (rows, want) in cases.items():
        got = set(off(rows))
        good = got == want
        ok &= good
        print(f"  [taint:{name}] skip={sorted(hex(o) for o in got)} want={sorted(hex(o) for o in want)} "
              f"-> {'PASS' if good else 'FAIL'}")
    print(f"VTRACE taint (cross-domain R1): {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_widths():
    """GPU-free: dest_of reports every written run (a split dual-quad
    ENL2.256 is 32 bytes) and _store_chunks covers exactly those registers with
    legal stores. The assembler accepts a misaligned over-reading store silently,
    so the plan is the only guard."""
    ok = True

    def chk(name, got, want):
        nonlocal ok
        if got != want:
            print(f"    widths {name}: got {got!r} want {want!r} FAIL")
            ok = False

    chk("dual-quad-noncontig", dest_of("LDG.E.ENL2.256 R4, R16, desc[UR4][R2.64]"),
        ("gpr", ((4, 4), (16, 4)), 32))
    chk("dual-quad-contig", dest_of("LDG.E.ENL2.256 R4, R8, desc[UR4][R2.64]"),
        ("gpr", ((4, 8),), 32))
    chk("96b-odd-base", dest_of("LDG.E.96 R5, desc[UR4][R2.64]"), ("gpr", ((5, 3),), 12))
    chk("64b", dest_of("DADD R4, R6, R8"), ("gpr", ((4, 2),), 8))
    chk("chunks-128", _store_chunks(((4, 4),)), [(4, 4, 0)])
    chk("chunks-256-dual", _store_chunks(((4, 4), (16, 4))), [(4, 4, 0), (16, 4, 16)])
    chk("chunks-96-odd", _store_chunks(((5, 3),)), [(5, 1, 0), (6, 1, 4), (7, 1, 8)])
    chk("chunks-96-even", _store_chunks(((4, 3),)), [(4, 2, 0), (6, 1, 8)])
    chk("chunks-mma-clip", _store_chunks(((24, 64),)), [(24, 4, 0), (28, 4, 16)])
    # fuzz: plans store exactly the written registers, with size-aligned sources
    # and naturally aligned cell offsets
    import random
    rnd = random.Random(0)
    for _ in range(500):
        runs, r = [], 0
        for _k in range(rnd.randint(1, 3)):
            r += rnd.randint(1, 9)
            n = rnd.randint(1, 9)
            runs.append((r, n))
            r += n
        plan = _store_chunks(tuple(runs))
        want = [x for b, n in runs for x in range(b, b + n)][:8]
        got = [x for cr, cn, _ in plan for x in range(cr, cr + cn)]
        if got != want or any(cr % cn or coff % (4 * cn) for cr, cn, coff in plan):
            print(f"    widths fuzz: runs={runs} plan={plan} FAIL")
            ok = False
            break
    print(f"  [widths] exact dest runs + aligned exact-width store plan: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_free_pred_scan():
    """GPU-free: the free-predicate scan marks a superset of the mask-selected
    predicates (exact on hex masks) and all of P0-P6 when unparseable; a decimal
    `010` mask once raised ValueError."""
    ok = True

    def chk(name, rows, want, *, exact=True):
        nonlocal ok
        try:
            got = _clamp_used_predicates(rows)
        except Exception as e:                       # the pre-fix failure mode (ValueError)
            print(f"    free-pred {name}: raised {e!r} FAIL")
            ok = False
            return
        if (got != want) if exact else not (got >= want):
            print(f"    free-pred {name}: got {sorted(got)} want {sorted(want)}"
                  f"{'' if exact else ' (superset)'} FAIL")
            ok = False

    X = (0x30, "EXIT")
    ALL = set(range(7))
    # decimal leading-zero mask -> no crash, conservative all-used
    chk("decimal-leading-zero", [(0x00, "ISETP.GE.AND P1, PT, R2, RZ, PT"),
                                 (0x10, "P2R R5, PR, RZ, 010"), X], ALL)
    chk("plain-decimal", [(0x00, "P2R R5, PR, RZ, 8"), X], ALL)          # conservative, no misparse
    # exact hex decode (classify's mask semantics, single source of truth)
    chk("p2r-hex-0x5", [(0x00, "P2R R5, PR, RZ, 0x5"), X], {0, 2})
    chk("p2r-hex-0x18", [(0x00, "P2R R4, PR, R6, 0x18"), X], {3, 4})
    chk("r2p-hex-0x7", [(0x00, "R2P PR, R5, 0x7"), X], {0, 1, 2})
    chk("r2p-variable-mask", [(0x00, "R2P PR, R5, R6"), X], ALL)         # register mask -> all
    chk("p2r-elided-mask", [(0x00, "P2R R5, PR, RZ"), X], ALL)
    # guard + textual mentions still collected alongside the mask bits
    chk("guarded-p2r", [(0x00, "@P3 P2R R5, PR, RZ, 0x1"), X], {0, 3})
    chk("textual-only", [(0x00, "@!P2 DSETP.MAX.AND P3, PT, R4, R6, PT"), X], {2, 3})
    # superset guard on every mask form above 0..6 (under-marking is the unsafe direction)
    for mask in (0x1, 0x2, 0x40, 0x55, 0x7f):
        want = {b for b in range(7) if (mask >> b) & 1}
        chk(f"superset-p2r-0x{mask:x}", [(0x00, f"P2R R5, PR, RZ, 0x{mask:x}"), X], want, exact=False)
        chk(f"superset-r2p-0x{mask:x}", [(0x00, f"R2P PR, R5, 0x{mask:x}"), X], want, exact=False)
    print(f"  [free-pred] clamp predicate scan (classify-backed masks): {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ------------------------------------------------------------------- GPU selftest (P1a + E)
_TARGET_CU = r'''extern "C" __global__ void k(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ y[i]=x[i]*2.0+1.0; } }'''


def _selftest(arch="sm_120"):
    import cuda_driver as CD
    if not _gpu_ready(need_gpu=False):
        return 0
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode != 0:
        print("SKIP: no GPU"); return 0

    W = tempfile.mkdtemp(prefix="vt_self_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_TARGET_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    stg_off, stg_txt = next((o, t) for o, t in rows if t.startswith("STG"))
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", stg_txt).group(1))
    rd = re.search(r"\], (R\d+)", stg_txt).group(1)
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "k.bin"), "rb").read()
    consumer_wait = _ctrl.get(int.from_bytes(orig[stg_off:stg_off + 16], "little"), "wait")

    cu = CD.Cuda()
    side = cu.mem_alloc(4096)
    n = 32
    xin = [1.0 + 0.1 * i for i in range(n)]
    xdata = struct.pack(f"<{n}d", *xin)

    def apply_and_run(new_bin, map_text):
        d = tempfile.mkdtemp(dir=W)
        subprocess.run(["cp", "-r", os.path.join(W, "dump"), d + "/dd"], check=True)
        cd = os.path.join(d, "dd", "cubin0")
        open(os.path.join(cd, "k.bin"), "wb").write(new_bin)
        open(os.path.join(cd, "k.map"), "w").write(map_text)
        pc = os.path.join(d, "p.cubin")
        r = subprocess.run([CE_DEFAULT, "apply", os.path.join(d, "dd"), pc], capture_output=True, text=True)
        if r.returncode:
            raise VTraceError("apply: " + r.stderr.strip())
        cu.memset_d8(side, 0xAA, 4096)
        mod = cu.load_module(open(pc, "rb").read())
        fn = cu.get_function(mod, "k")
        dx, dy = cu.mem_alloc(n * 8), cu.mem_alloc(n * 8)
        cu.htod(dx, xdata); cu.memset_d8(dy, 0, n * 8)
        cu.launch(fn, (1, 1, 1), (n, 1, 1), [CD.CUdeviceptr(dx), CD.CUdeviceptr(dy), C.c_int(n)])
        cu.sync()
        y = struct.unpack(f"<{n}d", cu.dtoh(dy, n * 8))
        dumped = struct.unpack(f"<{n}d", cu.dtoh(side, n * 8))
        return y, dumped

    # P1a: dump the stored value Rd before the kernel STG
    nb, mt, nrc = inject_single_dump(orig, m_asm, inject_off=stg_off, dump_reg=rd, desc_ur=desc_ur,
                                     orig_regcount=orig_rc, side_addr=side, lane_ic=lane_ic,
                                     rd_wait_mask=consumer_wait)
    y, dumped = apply_and_run(nb, mt)
    hand = [x * 2.0 + 1.0 for x in xin]
    p1a = (all(dumped[i] == y[i] for i in range(n)) and
           all(abs(dumped[i] - hand[i]) < 1e-12 for i in range(n)) and
           all(y[i] == hand[i] for i in range(n)))
    print(f"  [P1a] per-lane dump {rd} pre-STG, regcount {orig_rc}->{nrc}: "
          f"{'PASS' if p1a else 'FAIL'} (lane0={dumped[0]!r}, hand={hand[0]!r})")

    # Torture test E: dump a LONG-latency LDG result immediately, wait vs no-wait
    ldg = next(((o, t) for o, t in rows if t.startswith("LDG")), None)
    te = True
    if ldg:
        ldg_off, ldg_txt = ldg
        ldg_dest = re.search(r"LDG\S*\s+(R\d+)", ldg_txt).group(1)
        ldg_b = _ctrl.get(int.from_bytes(orig[ldg_off:ldg_off + 16], "little"), "wbar")
        nbp, mtp, _ = inject_single_dump(orig, m_asm, inject_off=ldg_off + 16, dump_reg=ldg_dest,
                                         desc_ur=desc_ur, orig_regcount=orig_rc, side_addr=side,
                                         lane_ic=lane_ic, rd_wait_mask=1 << ldg_b)
        _, dp = apply_and_run(nbp, mtp)
        pos = all(abs(dp[i] - xin[i]) < 1e-12 for i in range(n))
        nbn, mtn, _ = inject_single_dump(orig, m_asm, inject_off=ldg_off + 16, dump_reg=ldg_dest,
                                         desc_ur=desc_ur, orig_regcount=orig_rc, side_addr=side,
                                         lane_ic=lane_ic, rd_wait_mask=0)
        try:
            _, dn = apply_and_run(nbn, mtn)
            neg_stale = any(dn[i] != xin[i] for i in range(n))
        except (CD.CudaError, VTraceError):
            neg_stale = True
        te = pos and neg_stale
        print(f"  [torture-E] LDG {ldg_dest} b{ldg_b}: scoreboard wait "
              f"{'LOAD-BEARING' if te else 'NOT PROVEN'} "
              f"(positive-correct={pos}, negative-stale={neg_stale})")

    ok = p1a and te
    print("VTRACE P1a + torture-E:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


_SWEEP_CU = r'''extern "C" __global__ void loopk(const double* __restrict__ x, double* __restrict__ y, int n, int iters){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double acc=x[i];
    #pragma unroll 1
    for(int k=0;k<iters;k++){ acc=acc+0.25; }
    y[i]=acc; }
}'''


def _selftest_sweep(arch="sm_120"):
    """Full sweep of a loop microkernel: PC stream, LDG and DADD values, master
    gate, clean truncation."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0

    W = tempfile.mkdtemp(prefix="vt_sweep_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_SWEEP_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
    max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
    guard_i = next(i for i, (o, t) in enumerate(rows) if "EXIT" in t and t.startswith("@"))
    entry_off = rows[guard_i + 1][0]
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "loopk.bin"), "rb").read()

    cu = CD.Cuda()
    side = cu.mem_alloc(1 << 18)
    cu.memset_d8(side, 0xEE, 1 << 18)
    nb, mt, nrc, producers = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                              orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                              lane_ic=lane_ic, classes=("gpr",))
    cd = os.path.join(W, "dump", "cubin0")
    open(os.path.join(cd, "loopk.bin"), "wb").write(nb)
    open(os.path.join(cd, "loopk.map"), "w").write(mt)
    pc = os.path.join(W, "p.cubin")
    r = subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), pc], capture_output=True, text=True)
    if r.returncode:
        print("  [P2] apply FAIL:", r.stderr.strip()); return 1
    n, iters = 32, 6
    xin = [1.0 + 0.1 * i for i in range(n)]
    mod = cu.load_module(open(pc, "rb").read())
    fn = cu.get_function(mod, "loopk")
    dx, dy = cu.mem_alloc(n * 8), cu.mem_alloc(n * 8)
    cu.htod(dx, struct.pack(f"<{n}d", *xin)); cu.memset_d8(dy, 0, n * 8)
    cu.launch(fn, (1, 1, 1), (n, 1, 1),
              [CD.CUdeviceptr(dx), CD.CUdeviceptr(dy), C.c_int(n), C.c_int(iters)])
    cu.sync()
    y = struct.unpack(f"<{n}d", cu.dtoh(dy, n * 8))

    SLOT = 0x420                                                # 32B header + 32 lanes * 32B cell
    loop_off = next(o for o, cls, base, w in producers if o >= 0x120)
    prologue = [o for o, cls, base, w in producers if o < 0x120]
    exp = prologue + [loop_off] * iters
    buf = cu.dtoh(side, (len(exp) + 1) * SLOT)
    spc = lambda k: struct.unpack("<I", buf[k*SLOT:k*SLOT+4])[0]
    sval = lambda k, l: struct.unpack("<d", buf[k*SLOT+16+l*32:k*SLOT+16+l*32+8])[0]
    ldg_off = next(o for o, t in rows if o >= entry_off and t.startswith("LDG"))
    pc_ok = all(spc(k) == exp[k] for k in range(len(exp)))
    ldg_ok = all(sval(exp.index(ldg_off), l) == xin[l] for l in range(n))
    dadd_ok = all(sval(len(prologue) + k, l) == xin[l] + (k + 1) * 0.25 for k in range(iters) for l in range(n))
    clean = struct.pack("<I", spc(len(exp))) == b"\xee\xee\xee\xee"
    gate = all(y[l] == xin[l] + iters * 0.25 for l in range(n))
    sweep_ok = pc_ok and ldg_ok and dadd_ok and clean and gate
    print(f"  [P2 sweep] {len(producers)} producers, {len(exp)} slots, regcount {orig_rc}->{nrc}: "
          f"{'PASS' if sweep_ok else 'FAIL'} (PC-stream={pc_ok} LDG={ldg_ok} DADD={dadd_ok} clean={clean} gate={gate})")

    # a small clamp: only the first MAXS dumps land
    MAXS = 3
    cu.memset_d8(side, 0xEE, 1 << 18)
    # cnt must start at zero: the finalize is a MAX reduction
    cnt = cu.mem_alloc(4); cu.memset_d8(cnt, 0, 4)
    nb2, mt2, _, _ = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                      orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                      lane_ic=lane_ic, max_slots=MAXS, count_addr=cnt, classes=("gpr",))
    open(os.path.join(cd, "loopk.bin"), "wb").write(nb2)
    open(os.path.join(cd, "loopk.map"), "w").write(mt2)
    pc2 = os.path.join(W, "p2.cubin")
    subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), pc2], check=True, capture_output=True)
    mod2 = cu.load_module(open(pc2, "rb").read())
    fn2 = cu.get_function(mod2, "loopk")
    dx2, dy2 = cu.mem_alloc(n * 8), cu.mem_alloc(n * 8)
    cu.htod(dx2, struct.pack(f"<{n}d", *xin)); cu.memset_d8(dy2, 0, n * 8)
    cu.launch(fn2, (1, 1, 1), (n, 1, 1), [CD.CUdeviceptr(dx2), CD.CUdeviceptr(dy2), C.c_int(n), C.c_int(iters)])
    cu.sync()
    y2 = struct.unpack(f"<{n}d", cu.dtoh(dy2, n * 8))
    buf2 = cu.dtoh(side, (MAXS + 2) * SLOT)
    spc2 = lambda k: struct.unpack("<I", buf2[k * SLOT:k * SLOT + 4])[0]
    count = struct.unpack("<I", cu.dtoh(cnt, 4))[0]                 # finalize-written total UR_c
    clamp_ok = (all(spc2(k) == exp[k] for k in range(MAXS)) and
                struct.pack("<I", spc2(MAXS)) == b"\xee\xee\xee\xee" and
                count == len(exp) and                              # true total captured despite the clamp
                all(y2[l] == xin[l] + iters * 0.25 for l in range(n)))
    print(f"  [P2 clamp] max_slots={MAXS} vs {len(exp)} dumps: {'PASS' if clamp_ok else 'FAIL'} "
          f"(first {MAXS} written, slot {MAXS} poison, count={count} -> dropped={count - MAXS}, gate holds)")
    return 0 if (sweep_ok and clamp_ok) else 1


def _selftest_finalize_divergent_guard_gpu(arch="sm_120"):
    """The finalize publishes the count with REDG.E.MAX at every post-entry EXIT.

    A divergent `@P0 EXIT` guard publishes an intermediate UR_c while survivors
    publish the total later, and nothing orders those writes. Checks: every
    publish is the MAX reduction; n=0 (all lanes exit at the guard) reports the
    pre-guard count; n=8 over max_slots reports the exact total."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    W = tempfile.mkdtemp(prefix="vt_finguard_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_SWEEP_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
    max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
    entry_off = rows[0][0]                              # the TOP -- the guard EXIT gets a finalize
    guard_off = next(o for o, t in rows if "EXIT" in t and t.startswith("@"))
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "loopk.bin"), "rb").read()

    cu = CD.Cuda()
    side = cu.mem_alloc(1 << 18)
    cnt = cu.mem_alloc(4)
    MAXS = 3
    nb, mt, _, producers = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                            orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                            lane_ic=lane_ic, max_slots=MAXS, count_addr=cnt,
                                            classes=("gpr",))
    cd = os.path.join(W, "dump", "cubin0")
    open(os.path.join(cd, "loopk.bin"), "wb").write(nb)
    open(os.path.join(cd, "loopk.map"), "w").write(mt)
    inst = os.path.join(W, "inst.cubin")
    if subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), inst], capture_output=True).returncode:
        print("  [fin-guard] apply FAIL"); return 1

    # every publish of count_addr is the MAX reduction
    txts = [re.sub(r"^/\*[0-9a-f]+\*/\s*", "", l.strip()).rstrip(" ;")
            for l in _disasm(inst).splitlines() if "/*" in l]
    cnt_lo = f"0x{int(cnt) & 0xffffffff:x}"
    sites = [i for i, t in enumerate(txts) if re.fullmatch(rf"MOV R\d+, {cnt_lo}", t)]
    fin_ops = [next((t.split()[0] for t in txts[i:i + 4] if re.match(r"\S*(STG|RED|ATOM)", t)), "?")
               for i in sites]
    red_ok = (len(sites) == 2 and all(op.startswith("REDG.E.MAX") for op in fin_ops)
              and any(any(re.match(r"@!?P\d+ EXIT", t) for t in txts[i:i + 6]) for i in sites)
              and any(any(re.fullmatch(r"EXIT", t) for t in txts[i:i + 6]) for i in sites))

    # (b)+(c) DYNAMIC
    mod = cu.load_module(open(inst, "rb").read())
    fn = cu.get_function(mod, "loopk")
    nt, iters = 32, 6
    xin = [1.0 + 0.1 * i for i in range(nt)]
    dx, dy = cu.mem_alloc(nt * 8), cu.mem_alloc(nt * 8)
    cu.htod(dx, struct.pack(f"<{nt}d", *xin))

    def run(n):
        cu.memset_d8(side, 0xEE, 1 << 18); cu.memset_d8(cnt, 0, 4); cu.memset_d8(dy, 0, nt * 8)
        cu.launch(fn, (1, 1, 1), (nt, 1, 1),
                  [CD.CUdeviceptr(dx), CD.CUdeviceptr(dy), C.c_int(n), C.c_int(iters)])
        cu.sync()
        return (struct.unpack("<I", cu.dtoh(cnt, 4))[0], struct.unpack(f"<{nt}d", cu.dtoh(dy, nt * 8)))

    n_pre = sum(1 for o, *_ in producers if o <= guard_off)     # dumps issued before the guard EXIT
    c0, _y0 = run(0)                                            # whole warp retires at the guard
    early_ok = n_pre > 0 and c0 == n_pre
    n_body = 8
    total = len(producers) - 1 + iters                          # the one loop DADD repeats `iters`x
    c8, y8 = run(n_body)
    gate = all(y8[l] == (xin[l] + iters * 0.25 if l < n_body else 0.0) for l in range(nt))
    count_ok = c8 == total and c8 > MAXS                        # exact total -> truncation stays honest
    ok = red_ok and early_ok and count_ok and gate
    print(f"  [fin-guard] finalize@divergent-guard: MAX-reduction-at-both-exits={red_ok} (ops={fin_ops}) "
          f"guard-path-executes(n=0: count={c0}=={n_pre})={early_ok} "
          f"exact-total(n=8: count={c8}=={total}>max_slots={MAXS})={count_ok} gate={gate} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_WIDTH_CU = r'''struct __align__(16) d2 { double x, y; };
struct __align__(32) d4 { double x, y, z, w; };
extern "C" __global__ void k(const int* __restrict__ a, int* __restrict__ z,
                             const d2* __restrict__ x2, const d4* __restrict__ x4,
                             double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ int r=a[i]*3+7; d2 v2=x2[i]; d4 v4=x4[i];
    double s=v2.x+v2.y+v4.x+v4.y+v4.z+v4.w; z[i]=r; y[i]=s; }
}'''


def _selftest_width(arch="sm_120"):
    """32/64/128/256-bit producers are captured at their widths."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    W = tempfile.mkdtemp(prefix="vt_width_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_WIDTH_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    txt_of = {o: t for o, t in rows}
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
    max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
    guard_i = next(i for i, (o, t) in enumerate(rows) if "EXIT" in t and t.startswith("@"))
    entry_off = rows[guard_i + 1][0]
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "k.bin"), "rb").read()
    cu = CD.Cuda()
    side = cu.mem_alloc(1 << 19); cu.memset_d8(side, 0xEE, 1 << 19)
    nb, mt, nrc, producers = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                              orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                              lane_ic=lane_ic, classes=("gpr",))
    cd = os.path.join(W, "dump", "cubin0")
    open(os.path.join(cd, "k.bin"), "wb").write(nb); open(os.path.join(cd, "k.map"), "w").write(mt)
    pc = os.path.join(W, "p.cubin")
    if subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), pc], capture_output=True).returncode:
        print("  [P3 width] apply FAIL"); return 1
    n = 32
    a_in = list(range(n))
    x2 = [(1.0 + 0.1 * i, 2.0 + 0.1 * i) for i in range(n)]
    x4 = [(10.0 + 0.1 * i, 20.0 + 0.1 * i, 30.0 + 0.1 * i, 40.0 + 0.1 * i) for i in range(n)]
    mod = cu.load_module(open(pc, "rb").read()); fn = cu.get_function(mod, "k")
    da, dz = cu.mem_alloc(n * 4), cu.mem_alloc(n * 4)
    d2a, d4a, dy = cu.mem_alloc(n * 16), cu.mem_alloc(n * 32), cu.mem_alloc(n * 8)
    cu.htod(da, struct.pack(f"<{n}i", *a_in)); cu.memset_d8(dz, 0, n * 4)
    cu.htod(d2a, struct.pack(f"<{2*n}d", *[c for xy in x2 for c in xy]))
    cu.htod(d4a, struct.pack(f"<{4*n}d", *[c for xyzw in x4 for c in xyzw])); cu.memset_d8(dy, 0, n * 8)
    cu.launch(fn, (1, 1, 1), (n, 1, 1), [CD.CUdeviceptr(da), CD.CUdeviceptr(dz), CD.CUdeviceptr(d2a),
                                         CD.CUdeviceptr(d4a), CD.CUdeviceptr(dy), C.c_int(n)])
    cu.sync()
    z = struct.unpack(f"<{n}i", cu.dtoh(dz, n * 4))
    SLOT = 0x420
    buf = cu.dtoh(side, (len(producers) + 1) * SLOT)
    cell = lambda k, l: buf[k * SLOT + 16 + l * 32: k * SLOT + 16 + (l + 1) * 32]
    # first producer of each width class (by role), then verify its slot
    def slot_where(pred):
        for k, (o, cls, base, w) in enumerate(producers):
            if pred(o, w):
                return k
        return None
    k32 = slot_where(lambda o, w: w == 4 and "LDG" in txt_of.get(o, ""))          # a[i]
    ki = slot_where(lambda o, w: w == 4 and txt_of.get(o, "").startswith("IMAD R"))  # r=3i+7
    k128 = slot_where(lambda o, w: w == 16)                                        # d2
    k256 = slot_where(lambda o, w: w == 32)                                        # d4
    k64 = None                                                                     # s = the LAST DADD
    for k, (o, cls, base, w) in enumerate(producers):
        if w == 8 and txt_of.get(o, "").startswith("DADD"):
            k64 = k
    # s in C order: ((((v2.x+v2.y)+v4.x)+v4.y)+v4.z)+v4.w
    def s_of(l):
        acc = x2[l][0] + x2[l][1]
        for v in x4[l]:
            acc += v
        return acc
    ok = {"32": k32 is not None and all(struct.unpack("<i", cell(k32, l)[:4])[0] == a_in[l] for l in range(n)),
          "32imad": ki is not None and all(struct.unpack("<i", cell(ki, l)[:4])[0] == a_in[l]*3+7 for l in range(n)),
          "128": k128 is not None and all(struct.unpack("<2d", cell(k128, l)[:16]) == x2[l] for l in range(n)),
          "256": k256 is not None and all(sorted(struct.unpack("<4d", cell(k256, l)[:32])) == sorted(x4[l]) for l in range(n)),
          "64": k64 is not None and all(abs(struct.unpack("<d", cell(k64, l)[:8])[0] - s_of(l)) < 1e-9 for l in range(n)),
          "gate": all(z[l] == a_in[l]*3+7 for l in range(n))}
    if k256 is not None:
        print(f"    256b cell lane0 = {struct.unpack('<4d', cell(k256, 0)[:32])} want {x4[0]}")
    allok = all(ok.values())
    print(f"  [P3 width] {len(producers)} producers ({nrc} regs): {'PASS' if allok else 'FAIL'} "
          f"(32b={ok['32']} 32b-imad={ok['32imad']} 64b={ok['64']} 128b={ok['128']} 256b={ok['256']} gate={ok['gate']})")
    return 0 if allok else 1


_DUALQ_CU = r'''struct __align__(32) d4 { double x, y, z, w; };
extern "C" __global__ void dq(const d4* __restrict__ x4, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ d4 v=x4[i]; y[i]=v.x+v.y+v.z+v.w; }
}'''


def _selftest_dualquad_gpu(arch="sm_120"):
    """A non-adjacent dual-quad LDG.E.ENL2.256 dumps both quads. nvcc allocates
    the quads adjacently, so one dest quad is retargeted above every register
    and the orphaned quad MOV-initialized; the gate compares the same patched
    binary raw vs instrumented."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    W = tempfile.mkdtemp(prefix="vt_dualq_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_DUALQ_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    rows = _disasm_rows(cub, "dq")
    off, txt = next((o, t) for o, t in rows if ".256" in t)
    m = re.match(r"(LDG\.\S+)\s+R(\d+),\s*R(\d+),\s*(desc\[.+\])$", txt)
    if not m:
        print(f"  [dual-quad] FAIL: unexpected ENL2.256 shape {txt!r}")
        return 1
    q0, q1 = int(m.group(2)), int(m.group(3))
    maxreg = max(int(r) for _, t in rows for r in re.findall(r"\bR(\d+)\b", t))
    hi = (maxreg + 4 + 3) & ~3                      # fresh quad above every kernel register ...
    while hi < q1 + 8:                              # ... and NOT adjacent to the kept quad
        hi += 4
    patched = f"{m.group(1)} R{hi}, R{q1}, {m.group(4)}"
    # MOV-init orphaned registers nothing earlier writes, so the output stays
    # deterministic (the gate needs raw == instrumented, not correct math)
    prewrites = set()
    for o2, t2 in rows:
        if o2 < off:
            prewrites |= {int(r[1:]) for r in _RW.classify(t2, allow_guess=True).writes if _R_RE.match(r)}
    orphans = [r for r in range(q0, q0 + 4) if r not in prewrites]
    dd = _dump(cub, W, CE_DEFAULT)
    binp = os.path.join(dd, "cubin0", "dq.bin")
    SE.inplace_edit(binp, off, patched, _SCHEMA)
    movs = [SE.assemble_word(m_asm, f"MOV R{r}, 0x0", control={"stall": 8}) for r in orphans]
    nb, mt, _rep = SE.build_length_edit(open(binp, "rb").read(), {off: movs} if movs else {},
                                        m_asm, regcount=hi + 8)
    open(binp, "wb").write(nb)
    open(os.path.join(dd, "cubin0", "dq.map"), "w").write(mt)
    pcub = os.path.join(W, "kp.cubin")
    _sh([CE_DEFAULT, "apply", dd, pcub])
    poff, prow = next((o2, t) for o2, t in _disasm_rows(pcub, "dq") if ".256" in t)
    runs_ok = dest_of(prow) == ("gpr", ((q1, 4), (hi, 4)), 32)

    n = 32
    spec = LS.LaunchSpec({"kernel": "dq", "grid": [1, 1, 1], "block": [n, 1, 1],
                          "inputs": [{"name": "x4", "dtype": "f64", "shape": [4 * n],
                                      "init": {"arange": [0.5, 0.25]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x4", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda()
    L = LS.Launcher(spec, cu).setup()
    srs = harvest_srs(workdir=W)
    cap = capture_via_launcher(pcub, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    prod = next((p for p in cap["producers"] if p[0] == poff), None)
    width_ok = prod is not None and prod[3] == 32 and prod[2] == ((q1, 4), (hi, 4))
    slot = next((s for s in cap["warps"][0]["slots"] if s["off"] == poff), None)
    vals_ok = slot is not None and slot["width"] == 32 and len(slot["lanes"]) == n
    if vals_ok:
        for lane, v in slot["lanes"].items():
            d = struct.unpack("<4d", v.to_bytes(32, "little"))
            mem = tuple(0.5 + 0.25 * (4 * lane + j) for j in range(4))
            # both 16-byte halves must be present
            if {d[0:2], d[2:4]} != {mem[0:2], mem[2:4]}:
                vals_ok = False
                break
    ok = runs_ok and width_ok and vals_ok and cap["gate_ok"]
    print(f"  [dual-quad] LDG.E.ENL2.256 R{hi}, R{q1} (non-adjacent quads, orphans={orphans}): "
          f"runs={runs_ok} width32={width_ok} both-quads-dumped={vals_ok} gate={cap['gate_ok']} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_DIVERGE_CU = r'''extern "C" __global__ void dvg(const double* __restrict__ x, const int* __restrict__ reps,
                               double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double r=x[i];
    if(i < 8){ int m=reps[i]; for(int k=0;k<m;k++) r=r*1.5+0.1; }   // path A: lanes 0-7 (branches)
    else     { r=r+1000.0; }                                        // path B: lanes 8-31
    y[i]=r; }
}'''


def _selftest_divergence(arch="sm_120"):
    """Under BSSY/BSYNC divergence each slot's active mask equals the lanes
    whose cells were written."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    W = tempfile.mkdtemp(prefix="vt_div_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_DIVERGE_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
    max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
    guard_i = next(i for i, (o, t) in enumerate(rows) if "EXIT" in t and t.startswith("@"))
    entry_off = rows[guard_i + 1][0]
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "dvg.bin"), "rb").read()
    cu = CD.Cuda()
    side = cu.mem_alloc(1 << 19); cu.memset_d8(side, 0, 1 << 19)
    nb, mt, nrc, producers = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                              orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                              lane_ic=lane_ic, classes=("gpr",))
    cd = os.path.join(W, "dump", "cubin0")
    open(os.path.join(cd, "dvg.bin"), "wb").write(nb); open(os.path.join(cd, "dvg.map"), "w").write(mt)
    pc = os.path.join(W, "p.cubin")
    if subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), pc], capture_output=True).returncode:
        print("  [P3 diverge] apply FAIL"); return 1
    n = 32
    xin = [1.0] * n
    reps = [i + 1 for i in range(n)]
    mod = cu.load_module(open(pc, "rb").read()); fn = cu.get_function(mod, "dvg")
    dx, dr, dy = cu.mem_alloc(n * 8), cu.mem_alloc(n * 4), cu.mem_alloc(n * 8)
    cu.htod(dx, struct.pack(f"<{n}d", *xin)); cu.htod(dr, struct.pack(f"<{n}i", *reps)); cu.memset_d8(dy, 0, n * 8)
    cu.launch(fn, (1, 1, 1), (n, 1, 1), [CD.CUdeviceptr(dx), CD.CUdeviceptr(dr), CD.CUdeviceptr(dy), C.c_int(n)])
    cu.sync()
    y = struct.unpack(f"<{n}d", cu.dtoh(dy, n * 8))
    SLOT = 0x420
    buf = cu.dtoh(side, (len(producers) + 12) * SLOT)
    slots = []
    for k in range((len(producers) + 12)):
        p_, mk = struct.unpack("<II", buf[k * SLOT: k * SLOT + 8])
        if p_ == 0 and mk == 0:
            break
        slots.append((p_, mk))
    loop_pcs = set(o for o, t in rows if t.startswith("DFMA") and o >= entry_off)
    ce = lambda k, l: struct.unpack("<d", buf[k * SLOT + 16 + l * 32: k * SLOT + 16 + l * 32 + 8])[0]
    ok_mask, saw_partial, checked = True, False, 0
    for k, (p_, mk) in enumerate(slots):
        if p_ not in loop_pcs:
            continue
        checked += 1
        if (mk & ~0xFF):
            ok_mask = False
        if 0 < mk < 0xFF:
            saw_partial = True
        written = sum(1 << l for l in range(n) if ce(k, l) != 0.0)
        if written != mk:
            ok_mask = False
    hand = []
    for i in range(n):
        r = xin[i]
        if i < 8:
            for _ in range(reps[i]):
                r = r * 1.5 + 0.1
        else:
            r += 1000.0
        hand.append(r)
    gate = all(abs(y[i] - hand[i]) < 1e-9 for i in range(n))
    ok = ok_mask and saw_partial and gate and checked > 0
    print(f"  [P3 diverge] {checked} loop slots: mask==cells-written & subset-of-path-A & partial-seen "
          f"-> {'PASS' if ok else 'FAIL'} (mask-exact+submask={ok_mask}, divergence-seen={saw_partial}, gate={gate})")
    return 0 if ok else 1


_TORTURE_P4_CU = r'''extern "C" __global__ void dvg(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double r=x[i];
    if(i < 16){ _Pragma("unroll 1") for(int k=0;k<3;k++) r=r*1.5+0.1; }   // submask A: lanes 0-15
    else      { _Pragma("unroll 1") for(int k=0;k<5;k++) r=r*0.5-0.1; }   // submask B: lanes 16-31
    y[i]=r; }
}'''


def _selftest_torture_p4(arch="sm_120"):
    """Two serialized submasks share UR_c: if it reset per submask they would
    collide in one slot and the mask would disagree with the written cells."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    W = tempfile.mkdtemp(prefix="vt_p4_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_TORTURE_P4_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    dis = _disasm(cub)
    branches = "BSSY" in dis or "BSYNC" in dis
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
    max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
    guard_i = next(i for i, (o, t) in enumerate(rows) if "EXIT" in t and t.startswith("@"))
    entry_off = rows[guard_i + 1][0]
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "dvg.bin"), "rb").read()
    cu = CD.Cuda()
    side = cu.mem_alloc(1 << 19); cu.memset_d8(side, 0, 1 << 19)
    nb, mt, nrc, producers = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                              orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                              lane_ic=lane_ic, classes=("gpr",))
    cd = os.path.join(W, "dump", "cubin0")
    open(os.path.join(cd, "dvg.bin"), "wb").write(nb); open(os.path.join(cd, "dvg.map"), "w").write(mt)
    pc = os.path.join(W, "p.cubin")
    if subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), pc], capture_output=True).returncode:
        print("  [torture-P4] apply FAIL"); return 1
    n = 32
    xin = [1.0] * n
    mod = cu.load_module(open(pc, "rb").read()); fn = cu.get_function(mod, "dvg")
    dx, dy = cu.mem_alloc(n * 8), cu.mem_alloc(n * 8)
    cu.htod(dx, struct.pack(f"<{n}d", *xin)); cu.memset_d8(dy, 0, n * 8)
    cu.launch(fn, (1, 1, 1), (n, 1, 1), [CD.CUdeviceptr(dx), CD.CUdeviceptr(dy), C.c_int(n)])
    cu.sync()
    y = struct.unpack(f"<{n}d", cu.dtoh(dy, n * 8))
    SLOT = 0x420
    buf = cu.dtoh(side, 400 * SLOT)
    ce = lambda k, l: struct.unpack("<d", buf[k * SLOT + 16 + l * 32: k * SLOT + 16 + l * 32 + 8])[0]
    slots = []
    for k in range(400):
        p_, mk = struct.unpack("<II", buf[k * SLOT: k * SLOT + 8])
        if p_ == 0 and mk == 0:
            break
        wr = sum(1 << l for l in range(n) if ce(k, l) != 0.0)
        slots.append((mk, wr))
    A, B = 0x0000FFFF, 0xFFFF0000
    mask_ok = all(mk == wr for mk, wr in slots)               # THE collision detector
    a_full = all(mk == A for mk, wr in slots if wr and (wr & ~A) == 0)
    b_full = all(mk == B for mk, wr in slots if wr and (wr & ~B) == 0)
    have_a = any(wr and (wr & ~A) == 0 for _, wr in slots)
    have_b = any(wr and (wr & ~B) == 0 for _, wr in slots)
    hand = []
    for i in range(n):
        r = xin[i]
        for _ in range(3 if i < 16 else 5):
            r = r * 1.5 + 0.1 if i < 16 else r * 0.5 - 0.1
        hand.append(r)
    gate = all(abs(y[i] - hand[i]) < 1e-9 for i in range(n))
    ok = branches and mask_ok and a_full and b_full and have_a and have_b and gate
    print(f"  [torture-P4] branches={branches}, mask==cells-written (no collision)={mask_ok}, "
          f"distinct submasks A|B={have_a and have_b}, gate={gate} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_MW_CU = r'''extern "C" __global__ void k(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ y[i]=x[i]*2.0+1.0; } }'''


def _selftest_multiwarp(arch="sm_120"):
    """Each warp writes its own region, for 2 warps in one block and 2 blocks."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    W = tempfile.mkdtemp(prefix="vt_mw_")
    m_asm = SE.load_assembler(_SCHEMA)
    srs = harvest_srs(workdir=W, arch=arch)
    open(os.path.join(W, "k.cu"), "w").write(_MW_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
    rows = _disasm_rows(cub)
    desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
    max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
    guard_i = next(i for i, (o, t) in enumerate(rows) if "EXIT" in t and t.startswith("@"))
    entry_off = rows[guard_i + 1][0]
    ldg_off = next(o for o, t in rows if o >= entry_off and t.startswith("LDG"))
    _sh([CE_DEFAULT, "dump", cub, os.path.join(W, "dump")])
    orig = open(os.path.join(W, "dump", "cubin0", "k.bin"), "rb").read()
    cu = CD.Cuda()
    SLOT, MAXS = 0x420, 32
    PWB = MAXS * SLOT

    def run(grid, block, nthreads):
        side = cu.mem_alloc(1 << 24); cu.memset_d8(side, 0, 1 << 24)
        nb, mt, nrc, prod = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
            orig_regcount=orig_rc, max_ur=max_ur, side_addr=side, lane_ic=srs["laneid"], classes=("gpr",),
            max_slots=MAXS, block_dim=block, tid_ic=srs["tid"], ctaid_ic=srs["ctaid"])
        cd = os.path.join(W, "dump", "cubin0")
        open(os.path.join(cd, "k.bin"), "wb").write(nb); open(os.path.join(cd, "k.map"), "w").write(mt)
        pc = os.path.join(W, "p.cubin")
        if subprocess.run([CE_DEFAULT, "apply", os.path.join(W, "dump"), pc], capture_output=True).returncode:
            return False
        xin = [1.0 + 0.1 * i for i in range(nthreads)]
        mod = cu.load_module(open(pc, "rb").read()); fn = cu.get_function(mod, "k")
        dx, dy = cu.mem_alloc(nthreads * 8), cu.mem_alloc(nthreads * 8)
        cu.htod(dx, struct.pack(f"<{nthreads}d", *xin)); cu.memset_d8(dy, 0, nthreads * 8)
        cu.launch(fn, (grid, 1, 1), (block, 1, 1), [CD.CUdeviceptr(dx), CD.CUdeviceptr(dy), C.c_int(nthreads)])
        cu.sync()
        y = struct.unpack(f"<{nthreads}d", cu.dtoh(dy, nthreads * 8))
        gate = all(y[i] == xin[i] * 2.0 + 1.0 for i in range(nthreads))
        nwarps = nthreads // 32
        buf = cu.dtoh(side, (nwarps + 1) * PWB)
        ok = gate
        for w in range(nwarps):
            base = w * PWB
            slot = next((k for k in range(MAXS)
                         if struct.unpack("<I", buf[base + k * SLOT:base + k * SLOT + 4])[0] == ldg_off), None)
            if slot is None:
                ok = False; continue
            for l in range(32):
                v = struct.unpack("<d", buf[base + slot*SLOT + 16 + l*32: base + slot*SLOT + 16 + l*32 + 8])[0]
                if v != xin[w * 32 + l]:
                    ok = False
        return ok

    a = run(1, 64, 64)          # 2 warps in one block
    b = run(2, 32, 64)          # 2 blocks (ctaid path)
    print(f"  [P4 multiwarp] 2-warps-1-block={a}, 2-blocks-ctaid-path={b} -> {'PASS' if (a and b) else 'FAIL'}")
    return 0 if (a and b) else 1


_HORNER_CU = r'''extern "C" __global__ void fp64_horner(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double t=x[i], p=2.0; p=p*t+3.0; p=p*t+5.0; p=p*t+7.0; p=p*t+11.0; y[i]=p; } }'''


def _selftest_capture_gpu(arch="sm_120"):
    """FP64 Horner over 8 warps via launch_spec + capture_via_launcher +
    diff_vtrace: a coefficient regression localizes to the DFMA in every warp,
    identity is IDENTICAL, the gate holds."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")

    W = tempfile.mkdtemp(prefix="vt_capture_")
    m_asm = SE.load_assembler(_SCHEMA)
    schema = _SCHEMA
    open(os.path.join(W, "h.cu"), "w").write(_HORNER_CU)
    cub = os.path.join(W, "h.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "h.cu"), "-o", cub])
    # regressed cubin: c2 DFMA immediate 5 -> 6 (same-length in-place edit)
    dfma_off, dfma_txt = next((o, t) for o, t in _disasm_rows(cub) if "DFMA" in t and re.search(r",\s*5$", t))
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    SE.inplace_edit(os.path.join(dd, "cubin0", "fp64_horner.bin"), dfma_off,
                    re.sub(r",\s*5$", ", 6", dfma_txt), schema)
    regr = os.path.join(W, "h_regr.cubin")
    _sh([CE_DEFAULT, "apply", dd, regr])

    n = 256
    spec = LS.LaunchSpec({"kernel": "fp64_horner", "grid": [4, 1, 1], "block": [64, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.01]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup()
    srs = harvest_srs(workdir=W)
    base = capture_via_launcher(cub, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    edit = capture_via_launcher(regr, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)

    gate = base["gate_ok"] and edit["gate_ok"] and not base["clamped"] and not edit["clamped"]
    xin = [1.0 + 0.01 * i for i in range(n)]
    yb = struct.unpack(f"<{n}d", base["output"]["y"]); yr = struct.unpack(f"<{n}d", edit["output"]["y"])
    delta_ok = all(abs((yr[i] - yb[i]) - xin[i] ** 2) < 1e-9 for i in range(n))
    g = TD.diff_vtrace(base["warps"], edit["warps"], dtype="f64")
    fd = g["first_divergence"]
    loc_ok = (g["verdict"] == "diverged" and fd and fd["off"] == dfma_off
              and fd["warps"] == list(range(spec.n_warps)))
    gi = TD.diff_vtrace(base["warps"], base["warps"], dtype="f64")
    id_ok = gi["verdict"] == "identical" and gi["first_divergence"] is None
    ok = gate and delta_ok and loc_ok and id_ok
    print(f"  [P6 capture] FP64 Horner {spec.n_warps} warps: regression@0x{dfma_off:x} localize-all-warps={loc_ok} "
          f"delta(t^2)={delta_ok} identity={id_ok} master-gate={gate} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_block_pad(arch="sm_120"):
    """block=48, grid=2: each thread's LDG value appears exactly once across the
    dense warp regions."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    W = tempfile.mkdtemp(prefix="vt_blockpad_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(
        'extern "C" __global__ void axpy(const double* __restrict__ x, double* __restrict__ y, int n){'
        ' int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]*2.0+1.0; }')
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    n = 96
    spec = LS.LaunchSpec({"kernel": "axpy", "grid": [2, 1, 1], "block": [48, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.25]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    cap = capture_via_launcher(cub, L, max_slots=32, m_asm=m_asm, srs=srs, workdir=W)
    xin = [1.0 + 0.25 * i for i in range(n)]
    ldg = next(o for o, cls, b, wd in cap["producers"] if cap["sass_map"][o].startswith("LDG"))
    seen = [struct.unpack("<d", v.to_bytes(8, "little"))[0]
            for wd in cap["warps"].values() for s in wd["slots"] if s["off"] == ldg
            for v in s["lanes"].values()]
    ok = spec.n_warps == 4 and cap["gate_ok"] and sorted(seen) == sorted(xin)
    print(f"  [P6 block-pad] block=48 grid=2 (4 warps): every-thread-LDG-seen-once={sorted(seen) == sorted(xin)} "
          f"(saw {len(seen)}/{n}) gate={cap['gate_ok']} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_window(arch="sm_120"):
    """`window` and `only` bound the producers to a strict subset."""
    if not _gpu_ready(need_gpu=False):
        return 0
    W = tempfile.mkdtemp(prefix="vt_window_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(
        'extern "C" __global__ void k(const double* __restrict__ x, double* __restrict__ y, int n){'
        ' int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ double t=x[i], p=2.0;'
        ' p=p*t+3.0; p=p*t+5.0; p=p*t+7.0; y[i]=p; } }')
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    rows, entry_off, desc_ur, max_ur, orig_rc = _kernel_meta(cub, "k")
    orig = open(os.path.join(_dump(cub, W, CE_DEFAULT), "cubin0", "k.bin"), "rb").read()
    lane_ic = harvest_laneid(workdir=W)
    sm = {o: t for o, t in rows}

    def prods(**kw):   # host-side only (no launch) -> just the producer list
        return build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                orig_regcount=orig_rc, max_ur=max_ur, side_addr=0x10000000,
                                lane_ic=lane_ic, classes=("gpr",), **kw)[3]

    full = prods()
    dfmas = sorted(o for o, *_ in full if sm[o].startswith("DFMA"))
    lo, hi = dfmas[0], dfmas[-1]                                    # [first DFMA, last DFMA)
    win = prods(window=(lo, hi))
    only = prods(only=frozenset({"DFMA"}))
    ok = (len(dfmas) >= 2
          and all(lo <= o < hi for o, *_ in win) and set(o for o, *_ in win) < set(o for o, *_ in full)
          and set(o for o, *_ in only) == set(dfmas) and len(only) < len(full))
    print(f"  [P7 window] full={len(full)} producers, window[{lo:#x},{hi:#x})={len(win)} (subset), "
          f"only-DFMA={len(only)}=={len(dfmas)} DFMAs -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_ctaid_scoreboard(arch="sm_120"):
    """The multi-warp entry block waits on the S2UR SR_CTAID barrier before the
    MOV reads the UR; an unsettled ctaid misplaces every dump of the warp, and
    silicon timing may hide it, so the emitted words are checked."""
    if not _gpu_ready(need_gpu=False):
        return 0
    W = tempfile.mkdtemp(prefix="vt_ctaidsb_")
    m_asm = SE.load_assembler(_SCHEMA)
    srs = harvest_srs(workdir=W, arch=arch)
    ctl = lambda w: {"wr": _ctrl.get(w, "wbar"), "wait": _ctrl.get(w, "wait")}
    # premise (GPU-measured fact this fix rests on): ptxas gave the harvested S2UR a wr_barrier
    prem = ctl(srs["ctaid"])["wr"] != 7
    open(os.path.join(W, "k.cu"), "w").write(
        'extern "C" __global__ void axpy(const double* __restrict__ x, double* __restrict__ y, int n){'
        ' int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]*2.0+1.0; }')
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    rows, entry_off, desc_ur, max_ur, orig_rc = _kernel_meta(cub, "axpy")
    orig = open(os.path.join(_dump(cub, W, CE_DEFAULT), "cubin0", "axpy.bin"), "rb").read()
    new_bin, _mt, _rc, _prod = build_full_sweep(
        orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur, orig_regcount=orig_rc,
        max_ur=max_ur, side_addr=0x10000000, lane_ic=srs["laneid"], classes=("gpr",),
        max_slots=32, block_dim=32, tid_ic=srs["tid"], ctaid_ic=srs["ctaid"])
    # locate the EMITTED S2UR (retargeted to ur_ctaid) and its consumer MOV by operand bits
    NC = ~SE.CTRL_MASK
    ur_ctaid = max_ur + 3
    Rctaid = ((orig_rc + 1) & ~1) + 8
    ci_bits = retarget_dest_reg(m_asm, srs["ctaid"], ur_ctaid, kind="UR") & NC
    mov_bits = int.from_bytes(SE.assemble_word(m_asm, f"MOV R{Rctaid}, UR{ur_ctaid}",
                                               control={"stall": 8}), "little") & NC
    words = [int.from_bytes(new_bin[o:o + 16], "little") for o in range(0, len(new_bin), 16)]
    i_s2ur = next((i for i, w in enumerate(words) if (w & NC) == ci_bits), None)
    i_mov = next((i for i, w in enumerate(words) if (w & NC) == mov_bits), None)
    found = i_s2ur is not None and i_mov is not None and i_s2ur < i_mov
    barrier = found and ctl(words[i_s2ur])["wr"] != 7
    covered = barrier and any((ctl(words[j])["wait"] >> ctl(words[i_s2ur])["wr"]) & 1
                              for j in range(i_s2ur + 1, i_mov + 1))
    ok = prem and found and barrier and covered
    print(f"  [S2UR ctaid] ptxas-scoreboards-S2UR={prem} emitted-S2UR-sets-barrier={barrier} "
          f"consumer-MOV-covered-by-wait={covered} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_REDUCE_CU = r'''extern "C" __global__ void wred(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; int lane=threadIdx.x&31;
  double s=(i<n)?x[i]:0.0;
  _Pragma("unroll") for(int o=16;o>0;o>>=1) s += __shfl_down_sync(0xffffffff, s, o);
  if(lane==0) y[blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5)] = s; }'''


def _selftest_reduction_gpu(arch="sm_120"):
    """A shuffle reduction with a late `if(lane==0)` store traces from the top:
    gate holds, SHFL/DADD producers captured, output == per-warp sum."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_reduce_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_REDUCE_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    n = 64
    spec = LS.LaunchSpec({"kernel": "wred", "grid": [1, 1, 1], "block": [64, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.5]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [2], "init": {"zero": True}}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    c = capture_via_launcher(cub, L, max_slots=128, m_asm=m_asm, srs=srs, workdir=W)
    xin = [1.0 + 0.5 * i for i in range(n)]
    y = struct.unpack("<2d", c["output"]["y"])
    sums_ok = abs(y[0] - sum(xin[0:32])) < 1e-9 and abs(y[1] - sum(xin[32:64])) < 1e-9
    shfl = sum(1 for o, cl, b, w in c["producers"] if c["sass_map"][o].startswith("SHFL"))
    dadd = sum(1 for o, cl, b, w in c["producers"] if c["sass_map"][o].startswith("DADD"))
    ident = TD.diff_vtrace(c["warps"], c["warps"], dtype="f64")["verdict"] == "identical"
    # the late guard must produce a partial mask, or the reduction never diverged
    w0 = c["warps"].get(0) or c["warps"].get("0")
    late_guard = any(0 < bin(s["mask"] & 0xffffffff).count("1") < 32 for s in w0["slots"])
    ok = c["gate_ok"] and not c["clamped"] and sums_ok and shfl > 0 and dadd > 0 and ident and late_guard
    print(f"  [reduction] warp-shuffle reduction (late-guard — NOW TRACES): gate={c['gate_ok']} "
          f"output==warp-sums={sums_ok} SHFL={shfl}+DADD={dadd} captured, partial-mask(late-guard)={late_guard} "
          f"identity={ident} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_SCATTER_CU = r'''extern "C" __global__ void scat(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ atomicAdd(&y[i], x[i]*2.0); } }'''


def _selftest_atomic_gpu(arch="sm_120"):
    """An atomic-only kernel (REDG, no STG) borrows the descriptor from the
    atomic; output == 2*x, identity is IDENTICAL."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_atomic_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_SCATTER_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    no_stg = not any("STG" in t for _, t in _disasm_rows(cub, "scat"))   # proves the descriptor is borrowed from the atomic
    n = 64
    spec = LS.LaunchSpec({"kernel": "scat", "grid": [1, 1, 1], "block": [64, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.5]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n], "init": {"zero": True}}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    cap = capture_via_launcher(cub, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    xin = [1.0 + 0.5 * i for i in range(n)]
    y = struct.unpack(f"<{n}d", cap["output"]["y"])
    out_ok = all(y[i] == xin[i] * 2.0 for i in range(n))
    ident = TD.diff_vtrace(cap["warps"], cap["warps"], dtype="f64")["verdict"] == "identical"
    ok = no_stg and cap["gate_ok"] and not cap["clamped"] and out_ok and ident
    print(f"  [atomic] scatter atomicAdd (REDG, no-STG={no_stg}): descriptor-borrowed-from-atomic + gate={cap['gate_ok']} "
          f"output==2x={out_ok} identity={ident} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_SELECT_CU = r'''extern "C" __global__ void dvg(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double v=x[i]; if(v>5.0){ v=v*2.0+1.0; } else { v=v*0.5-1.0; } y[i]=v; } }'''


def _selftest_pred_gpu(arch="sm_120"):
    """The buffer clamp must not reuse a predicate the body uses (DSETP P0;
    FSEL ..., P0); a regressed branch localizes to its DFMA."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_pred_")
    schema = _SCHEMA
    m_asm = SE.load_assembler(schema)
    open(os.path.join(W, "k.cu"), "w").write(_SELECT_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    rows = _disasm_rows(cub, "dvg")
    assert any(re.search(r"\bP0\b", t) for o, t in rows if o >= 0x80), "kernel expected to use P0 in body"
    # regress the SECOND result DFMA (the else-branch v*0.5-1) addend -> RZ
    dfmaB_off, dfmaB_txt = [(o, t) for o, t in rows if t.startswith("DFMA")][1]
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    SE.inplace_edit(os.path.join(dd, "cubin0", "dvg.bin"), dfmaB_off, re.sub(r",\s*-?\w+\s*$", ", RZ", dfmaB_txt), schema)
    regr = os.path.join(W, "kr.cubin"); _sh([CE_DEFAULT, "apply", dd, regr])
    n = 64
    spec = LS.LaunchSpec({"kernel": "dvg", "grid": [1, 1, 1], "block": [64, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.5]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    b = capture_via_launcher(cub, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    r = capture_via_launcher(regr, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    xin = [1.0 + 0.5 * i for i in range(n)]
    hand = lambda x: x * 2.0 + 1.0 if x > 5.0 else x * 0.5 - 1.0
    y = struct.unpack(f"<{n}d", b["output"]["y"])
    sel_ok = all(abs(y[i] - hand(xin[i])) < 1e-9 for i in range(n))   # P0 preserved -> correct select
    g = TD.diff_vtrace(b["warps"], r["warps"], dtype="f64"); fd = g["first_divergence"]
    loc = bool(fd) and fd["off"] == dfmaB_off
    ok = b["gate_ok"] and r["gate_ok"] and sel_ok and loc
    print(f"  [pred] select kernel uses P0 in body: clamp uses a FREE predicate -> gate={b['gate_ok']} "
          f"output==select={sel_ok} regress-localizes@0x{dfmaB_off:x}={loc} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_STENCIL_CU = r'''extern "C" __global__ void stencil(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ int l=i>0?i-1:0; int r=i<n-1?i+1:n-1; y[i]=(x[l] + 2.0*x[i] + x[r])*0.25; } }'''


def _selftest_stencil_gpu(arch="sm_120"):
    """3-point FP64 stencil: gate holds, output matches, a coefficient
    regression localizes."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_stencil_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_STENCIL_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    dfma_off, dfma_txt = next((o, t) for o, t in _disasm_rows(cub, "stencil") if t.startswith("DFMA"))
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    SE.inplace_edit(os.path.join(dd, "cubin0", "stencil.bin"), dfma_off, re.sub(r",\s*R\d+\s*$", ", RZ", dfma_txt), _SCHEMA)
    regr = os.path.join(W, "kr.cubin"); _sh([CE_DEFAULT, "apply", dd, regr])
    n = 64
    spec = LS.LaunchSpec({"kernel": "stencil", "grid": [1, 1, 1], "block": [64, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.3]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    b = capture_via_launcher(cub, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    r = capture_via_launcher(regr, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    xin = [1.0 + 0.3 * i for i in range(n)]

    def hand(i):
        l = i - 1 if i > 0 else 0
        rr = i + 1 if i < n - 1 else n - 1
        return (xin[l] + 2.0 * xin[i] + xin[rr]) * 0.25

    y = struct.unpack(f"<{n}d", b["output"]["y"])
    sten_ok = all(abs(y[i] - hand(i)) < 1e-9 for i in range(n))
    g = TD.diff_vtrace(b["warps"], r["warps"], dtype="f64"); fd = g["first_divergence"]
    loc = bool(fd) and fd["off"] == dfma_off
    ok = b["gate_ok"] and r["gate_ok"] and sten_ok and loc
    print(f"  [stencil] FP64 3-point stencil (neighbors+selects+FP): gate={b['gate_ok']} output==hand={sten_ok} "
          f"regress-localizes@0x{dfma_off:x}={loc} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# A runtime-indexed local array: an R1-derived base lands in a normal GPR, and
# GPR producers run before the kernel loads its descriptor.
_LOCALARR_CU = r'''extern "C" __global__ void larr(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  double arr[16];
  _Pragma("unroll 1") for(int j=0;j<16;j++) arr[j]=x[i]*(double)(j+1);
  int idx=((int)x[i])&15;
  y[i]=arr[idx]*1.5+2.0; }'''


def _selftest_local_array_gpu(arch="sm_120"):
    """R1-derived local-array bases are skipped while the DFMA is traced, and
    prologue dumps use our re-materialized descriptor UR."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_larr_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_LOCALARR_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    rows = _disasm_rows(cub, "larr")
    _, entry_off, desc_ur, max_ur, orig_rc = _kernel_meta(cub, "larr")
    # independent flow-sensitive R1 taint (must match what build_full_sweep skips)
    tainted = {1}; want_skip = set()
    for o, t in rows:
        c, bb, wbytes = dest_of(t)
        if c != "gpr" or not bb:
            continue
        dr = {r for rb, rn in bb for r in range(rb, rb + rn)}
        if 1 in dr:
            want_skip.add(o); continue
        isld = bool(re.match(r"(?:@!?U?P\w+\s+)?(?:LDL|LDG|LDS|LDC|LDCU|LD)\b", t))
        mm = re.match(r"(?:@!?U?P\w+\s+)?[\w.]+\s+R\d+\s*,?(.*)", t)
        srcs = {int(r) for r in re.findall(r"\bR(\d+)\b", mm.group(1))} if mm else set()
        if isld:
            tainted -= dr
        elif srcs & tainted:
            tainted |= dr; want_skip.add(o)
        else:
            tainted -= dr
    dfma = [(o, t) for o, t in rows if t.startswith("DFMA")]

    n = 64
    spec = LS.LaunchSpec({"kernel": "larr", "grid": [1, 1, 1], "block": [n, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.3]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    b = capture_via_launcher(cub, L, max_slots=128, m_asm=m_asm, srs=srs, workdir=W)
    prod_off = {o for o, *_ in b["producers"]}
    # FIX #2: every tainted (R1/derived) GPR producer is skipped; the real DFMA is traced
    leaked = sorted(o for o in want_skip if o in prod_off)
    dfma_traced = all(o in prod_off for o, _ in dfma)
    taint_ok = (not leaked) and dfma_traced and len(want_skip) >= 3   # kernel really has derived GPRs

    # FIX #1: the injected SASS re-materializes our own descriptor and dumps through it
    ud = (max_ur + 5) & ~1
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    orig_bin = open(os.path.join(dd, "cubin0", "larr.bin"), "rb").read()
    nb, mt, _, _ = build_full_sweep(orig_bin, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                    orig_regcount=orig_rc, max_ur=max_ur, side_addr=0x700000000,
                                    lane_ic=srs["laneid"], max_slots=128, count_addr=0x700100000)
    open(os.path.join(dd, "cubin0", "larr.bin"), "wb").write(nb)
    open(os.path.join(dd, "cubin0", "larr.map"), "w").write(mt)
    inst = os.path.join(W, "inst.cubin"); _sh([CE_DEFAULT, "apply", dd, inst])
    isass = _sh([_cuobjdump(), "-sass", inst]).stdout
    desc_ok = bool(re.search(rf"LDCU\.64\s+UR{ud}\b", isass)) and bool(re.search(rf"STG[^\n]*desc\[UR{ud}\]", isass))

    # regression localizes to the DFMA; identity edit stays clean + gate holds
    edit_off, edit_txt = dfma[-1]
    _sh([CE_DEFAULT, "dump", cub, dd + "r"]); _sh([CE_DEFAULT, "dump", cub, dd + "i"])
    SE.inplace_edit(os.path.join(dd + "r", "cubin0", "larr.bin"), edit_off, re.sub(r"\bR8\b", "RZ", edit_txt), _SCHEMA)
    SE.inplace_edit(os.path.join(dd + "i", "cubin0", "larr.bin"), edit_off, edit_txt, _SCHEMA)  # identity
    regr = os.path.join(W, "kr.cubin"); _sh([CE_DEFAULT, "apply", dd + "r", regr])
    iden = os.path.join(W, "ki.cubin"); _sh([CE_DEFAULT, "apply", dd + "i", iden])
    rr = capture_via_launcher(regr, L, max_slots=128, m_asm=m_asm, srs=srs, workdir=W)
    ii = capture_via_launcher(iden, L, max_slots=128, m_asm=m_asm, srs=srs, workdir=W)
    gr = TD.diff_vtrace(b["warps"], rr["warps"], dtype="f64")
    gi = TD.diff_vtrace(b["warps"], ii["warps"], dtype="f64")
    regress_loc = bool(gr["first_divergence"]) and gr["first_divergence"]["off"] == edit_off
    identity_clean = not gi["per_off"]
    gate_ok = b["gate_ok"] and rr["gate_ok"] and ii["gate_ok"]
    ok = taint_ok and desc_ok and regress_loc and identity_clean and gate_ok
    print(f"  [local-array] runtime-idx FP64 local array (R1-derived addr + pre-desc producers): "
          f"taint-skips-derived={taint_ok}(n={len(want_skip)},leak={len(leaked)}) own-desc[UR{ud}]={desc_ok} "
          f"regress-localizes@0x{edit_off:x}={regress_loc} identity-clean={identity_clean} gate={gate_ok} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# Heavy spills: the body waits on all six scoreboards, forcing the barrier-0 fallback.
_SPILL_CU = r'''extern "C" __global__ void spill(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  double b=x[i];
  double a0=b+1,a1=b+2,a2=b+3,a3=b+4,a4=b+5,a5=b+6,a6=b+7,a7=b+8,a8=b+9,a9=b+10,a10=b+11,a11=b+12,a12=b+13,a13=b+14,a14=b+15,a15=b+16;
  double s=0; s+=a0*a15;s+=a1*a14;s+=a2*a13;s+=a3*a12;s+=a4*a11;s+=a5*a10;s+=a6*a9;s+=a7*a8;
  s+=a0*a1;s+=a2*a3;s+=a4*a5;s+=a6*a7;s+=a8*a9;s+=a10*a11;s+=a12*a13;s+=a14*a15;
  y[i]=s*1.5+2.0; }'''


def _selftest_barrier_saturated_gpu(arch="sm_120"):
    """`-maxrregcount=24` spills force the barrier-0 harvest fallback: gate holds,
    a regression localizes, and per-lane LDG values equal x[lane]."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_barsat_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_SPILL_CU)
    cub = os.path.join(W, "k.cubin")
    _sh([_nvcc(), "-arch=" + arch, "-maxrregcount=24", "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    rows = _disasm_rows(cub, "spill")
    _, entry_off, _, _, _ = _kernel_meta(cub, "spill")
    orig = open(os.path.join(_dump(cub, W, CE_DEFAULT), "cubin0", "spill.bin"), "rb").read()
    live = 0
    for o in range(entry_off, len(orig), 16):
        live |= _ctrl.get(int.from_bytes(orig[o:o + 16], "little"), "wait")
    saturated = [b for b in range(6) if not (live >> b) & 1] == []   # confirm the fallback is exercised
    n = 64
    xin = [1.0 + 0.1 * i for i in range(n)]
    hand = lambda bv: sum((bv + p + 1) * (bv + q + 1) for (p, q) in
                          [(0,15),(1,14),(2,13),(3,12),(4,11),(5,10),(6,9),(7,8),
                           (0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]) * 1.5 + 2.0
    spec = LS.LaunchSpec({"kernel": "spill", "grid": [1, 1, 1], "block": [n, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.1]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    _fps = [(o, t) for o, t in rows if re.match(r"(?:@!?U?P\w+\s+)?(?:DFMA|DADD|DMUL)", t)]
    dfma = next(((o, t) for o, t in reversed(_fps) if re.search(r",\s*R\d+\s*$", t)), _fps[-1])  # regressable
    _new = re.sub(r",\s*R\d+\s*$", ", RZ", dfma[1])
    if _new == dfma[1]:                                        # ends in an immediate -> perturb a source reg
        _sr = re.findall(r",\s*(R\d+)", dfma[1]); _new = dfma[1].replace(_sr[-1], "RZ", 1) if _sr else dfma[1]
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    SE.inplace_edit(os.path.join(dd, "cubin0", "spill.bin"), dfma[0], _new, _SCHEMA)
    regr = os.path.join(W, "kr.cubin"); _sh([CE_DEFAULT, "apply", dd, regr])
    b = capture_via_launcher(cub, L, max_slots=512, m_asm=m_asm, srs=srs, workdir=W)
    r = capture_via_launcher(regr, L, max_slots=512, m_asm=m_asm, srs=srs, workdir=W)
    y = struct.unpack(f"<{n}d", b["output"]["y"])
    out_ok = all(abs(y[i] - hand(xin[i])) < 1e-6 for i in range(n))
    g = TD.diff_vtrace(b["warps"], r["warps"], dtype="f64")
    loc = bool(g["first_divergence"]) and g["first_divergence"]["off"] in {o for o, *_ in b["producers"]}
    # warp 0, lane L of the first LDG holds x[L]; a bad laneid harvest misattributes lanes
    ldg_off = next((o for o, t in rows if re.match(r"(?:@!?U?P\w+\s+)?LDG", t)), None)
    w0 = b["warps"].get(0) or b["warps"].get("0")
    cell = next((s for s in w0["slots"] if s.get("off") == ldg_off), None) if ldg_off is not None else None
    lanes = cell.get("lanes") if cell else None
    lane_ok = bool(lanes) and len(lanes) == 32 and all(
        abs(struct.unpack("<d", struct.pack("<Q", bits))[0] - xin[L]) < 1e-9 for L, bits in lanes.items())
    ok = saturated and b["gate_ok"] and r["gate_ok"] and out_ok and loc and lane_ok
    print(f"  [barrier-sat] heavy-spill FP64, all 6 scoreboards waited -> barrier-0 fallback: "
          f"fallback-exercised={saturated} gate={b['gate_ok']}/{r['gate_ok']} output==hand={out_ok} "
          f"regress-localizes={loc} per-lane-laneid-correct={lane_ok} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_capture_pair_gpu(arch="sm_120"):
    """capture_pair on the local-array kernel: both gates hold and a regression
    localizes to the edited DFMA."""
    if not _gpu_ready():
        return 0
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_cp_")
    open(os.path.join(W, "k.cu"), "w").write(_LOCALARR_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    dfma = [(o, t) for o, t in _disasm_rows(cub, "larr") if t.startswith("DFMA")][-1]
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    SE.inplace_edit(os.path.join(dd, "cubin0", "larr.bin"), dfma[0], re.sub(r"\bR8\b", "RZ", dfma[1]), _SCHEMA)
    edit_cub = os.path.join(W, "kr.cubin"); _sh([CE_DEFAULT, "apply", dd, edit_cub])
    n = 64
    spec_json = {"kernel": "larr", "grid": [1, 1, 1], "block": [n, 1, 1],
                 "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.3]}}],
                 "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                 "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]}
    base, edit = capture_pair(cub, edit_cub, spec_json, max_slots=128, workdir=W)
    g = TD.diff_vtrace(base["warps"], edit["warps"], dtype="f64")
    loc = bool(g["first_divergence"]) and g["first_divergence"]["off"] == dfma[0]
    ok = base["gate_ok"] and edit["gate_ok"] and loc and len(base["producers"]) == len(edit["producers"])
    print(f"  [capture-pair] subprocess base+edit (one context): gate={base['gate_ok']}/{edit['gate_ok']} "
          f"regress-localizes@0x{dfma[0]:x}={loc} same-instrumentation={len(base['producers'])==len(edit['producers'])} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_call_ret_refused_gpu(arch="sm_120"):
    """FP64 division calls a slowpath subroutine; a length-changing edit across
    the CALL must refuse cleanly."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    W = tempfile.mkdtemp(prefix="vt_callret_")
    open(os.path.join(W, "k.cu"), "w").write(
        'extern "C" __global__ void dv(const double* x, double* y, int n){'
        ' int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=1.0/x[i]; }')
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    has_call = any(re.match(r"(?:@!?U?P\w+\s+)?(CALL|RET)", t) for _, t in _disasm_rows(cub, "dv"))
    spec = LS.LaunchSpec({"kernel": "dv", "grid": [1, 1, 1], "block": [32, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [32], "init": {"arange": [1.0, 1.0]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [32]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": 32}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup()
    refused = False
    try:
        capture_via_launcher(cub, L, workdir=W)
    except Exception as e:
        refused = "CALL/RET" in str(e) or "subroutine" in str(e)
    ok = has_call and refused
    print(f"  [call-ret] FP64 division -> subroutine CALL/RET present={has_call}, refused-cleanly={refused} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_trace_cli_gpu(arch="sm_120"):
    """`sass_workbench trace` on the stencil: identity is IDENTICAL (rc 0), an
    `--at` regression is DIVERGED at the edited offset (rc 1)."""
    import io, json as _json, contextlib
    if not _gpu_ready():
        return 0
    swb = _load_tool("sass_workbench")
    W = tempfile.mkdtemp(prefix="vt_cli_")
    open(os.path.join(W, "k.cu"), "w").write(_STENCIL_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    dfma = next((o, t) for o, t in _disasm_rows(cub, "stencil") if t.startswith("DFMA"))
    regressed = re.sub(r",\s*R\d+\s*$", ", RZ", dfma[1])      # drop the last register addend (same-length)
    n = 64
    spec = {"kernel": "stencil", "grid": [1, 1, 1], "block": [64, 1, 1],
            "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.3]}}],
            "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
            "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]}
    spec_path = os.path.join(W, "spec.json"); _json.dump(spec, open(spec_path, "w"))

    def run(edits, max_slots=512):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = swb.cmd_trace(cub, spec_path, edits, max_slots=max_slots, as_json=True)
        return rc, _json.loads(buf.getvalue())

    rc_id, out_id = run([])                                   # identity -> IDENTICAL
    ident_ok = rc_id == 0 and out_id["verdict"] == "identical" and out_id["master_gate_ok"]
    rc_re, out_re = run([(dfma[0], regressed)])               # regression -> localize @ dfma
    fd = out_re.get("first_divergence") or {}
    loc_ok = (rc_re == 1 and out_re["verdict"] == "diverged" and out_re["master_gate_ok"]
              and fd.get("off") == dfma[0])
    # HONESTY: a too-small buffer must report LOUD (inconclusive-clamped, rc 2), never silently partial
    rc_cl, out_cl = run([], max_slots=2)                      # stencil has >2 producers -> clamped
    clamp_ok = rc_cl == 2 and out_cl["verdict"] == "inconclusive-clamped" and out_cl["clamped"]
    ok = ident_ok and loc_ok and clamp_ok and regressed != dfma[1]
    print(f"  [trace-cli] sass_workbench trace end-to-end (FP64 stencil): identity->IDENTICAL={ident_ok} "
          f"regression->localizes@0x{dfma[0]:x}={loc_ok} clamp->inconclusive-loud={clamp_ok} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# two live doubles, both stored -> lets a store's SOURCE be re-pointed without touching a producer
_TWO_STORE_CU = r'''extern "C" __global__ void two(const double* x, double* y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double a=x[i]*2.0; double b=x[i]*3.0; y[2*i]=a; y[2*i+1]=b; } }'''


def _selftest_trace_honesty_gpu(arch="sm_120"):
    """An edit that changes output without changing any dumped value (STG
    source -> RZ) must report output-diverged-unlocalized (rc 1), never IDENTICAL."""
    import io, json as _json, contextlib
    if not _gpu_ready():
        return 0
    swb = _load_tool("sass_workbench")
    W = tempfile.mkdtemp(prefix="vt_honest_")
    open(os.path.join(W, "k.cu"), "w").write(_TWO_STORE_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    stg = next((o, t) for o, t in _disasm_rows(cub, "two")
               if re.match(r"(?:@!?U?P\w+\s+)?STG", t) and re.search(r",\s*R\d+\s*$", t))
    zeroed = re.sub(r",\s*R\d+\s*$", ", RZ", stg[1])          # store a deterministic 0 instead of the value
    n = 32
    spec = {"kernel": "two", "grid": [1, 1, 1], "block": [n, 1, 1],
            "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.5]}}],
            "outputs": [{"name": "y", "dtype": "f64", "shape": [2 * n]}],
            "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]}
    spec_path = os.path.join(W, "spec.json"); _json.dump(spec, open(spec_path, "w"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = swb.cmd_trace(cub, spec_path, [(stg[0], zeroed)], as_json=True)
    out = _json.loads(buf.getvalue())
    ok = (rc == 1 and out["verdict"] == "output-diverged-unlocalized"
          and out["output_diverged"] and out["master_gate_ok"] and zeroed != stg[1])
    print(f"  [trace-honesty] store source -> RZ (output changes, no dumped value does): "
          f"verdict={out['verdict']!r} gate={out['master_gate_ok']} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_sig_adapter_gpu(arch="sm_120"):
    """launch_spec.spec_from_signature builds a working spec from a C signature:
    identity is IDENTICAL, a regressed FMUL localizes."""
    import io, json as _json, contextlib
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    swb = _load_tool("sass_workbench")
    W = tempfile.mkdtemp(prefix="vt_sigad_")
    src = ('extern "C" __global__ void k(const float *in0, float *out0, float s, unsigned int n){'
           ' unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ float x=in0[i]; out0[i]=x*s; } }')
    open(os.path.join(W, "k.cu"), "w").write(src)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    n = 64
    spec = LS.spec_from_signature(src, "k",
                                  inputs=[{"name": "in0", "dtype": "f32", "shape": [n], "init": {"arange": [1.0, 0.5]}}],
                                  outputs=[{"name": "out0", "dtype": "f32", "shape": [n]}],
                                  scalars=[{"dtype": "f32", "value": 2.0}, {"dtype": "i32", "value": n}], block=n)
    ok_map = spec["params"] == ["in0", "out0", {"scalar": {"dtype": "f32", "value": 2.0}},
                                {"scalar": {"dtype": "i32", "value": n}}]
    spec_path = os.path.join(W, "spec.json"); _json.dump(spec, open(spec_path, "w"))
    fmul = next((o, t) for o, t in _disasm_rows(cub, "k") if re.match(r"(?:@!?U?P\w+\s+)?F(MUL|FMA)", t))
    reg = fmul[1].rsplit(",", 1)[0] + ", RZ"                  # zero the multiplier (same-length)

    def run(edits):
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            rc = swb.cmd_trace(cub, spec_path, edits, dtype="f32", as_json=True)
        return rc, _json.loads(b.getvalue())

    rc_id, o_id = run([]); ident_ok = rc_id == 0 and o_id["verdict"] == "identical" and o_id["master_gate_ok"]
    rc_re, o_re = run([(fmul[0], reg)]); fd = o_re.get("first_divergence") or {}
    loc_ok = rc_re == 1 and o_re["verdict"] == "diverged" and fd.get("off") == fmul[0]
    ok = ok_map and ident_ok and loc_ok
    print(f"  [sig-adapter] spec_from_signature -> trace a real aten-op kernel (mul_scalar, FP32): "
          f"params-mapped={ok_map} identity->IDENTICAL={ident_ok} regress->localizes@0x{fmul[0]:x}={loc_ok} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_ITER_CU = r'''extern "C" __global__ void iter(const double* __restrict__ x, double* __restrict__ y, int n, int K){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double v=x[i]; _Pragma("unroll 1") for(int k=0;k<K;k++) v = 0.9*v + 0.1; y[i]=v; } }'''


def _selftest_loop_gpu(arch="sm_120"):
    """FP64 fixed-point loop: dropping the DFMA addend localizes to the first
    iteration in every warp, and only one free scoreboard is left for the harvest."""
    import functools
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    TD = _load_tool("trace_divergence")
    W = tempfile.mkdtemp(prefix="vt_loop_")
    schema = _SCHEMA
    m_asm = SE.load_assembler(schema)
    open(os.path.join(W, "k.cu"), "w").write(_ITER_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    dfma_off, dfma_txt = next((o, t) for o, t in _disasm_rows(cub, "iter") if t.startswith("DFMA"))
    dd = os.path.join(W, "dd"); _sh([CE_DEFAULT, "dump", cub, dd])
    SE.inplace_edit(os.path.join(dd, "cubin0", "iter.bin"), dfma_off, re.sub(r",\s*R\d+\s*$", ", RZ", dfma_txt), schema)
    regr = os.path.join(W, "k_regr.cubin"); _sh([CE_DEFAULT, "apply", dd, regr])
    n, K = 64, 12
    spec = LS.LaunchSpec({"kernel": "iter", "grid": [1, 1, 1], "block": [64, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.1]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}},
                                     {"scalar": {"dtype": "i32", "value": K}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    b = capture_via_launcher(cub, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    r = capture_via_launcher(regr, L, max_slots=64, m_asm=m_asm, srs=srs, workdir=W)
    hand = lambda x0, d: functools.reduce(lambda v, _: 0.9 * v + d, range(K), x0)
    xin = [1.0 + 0.1 * i for i in range(n)]
    yb = struct.unpack(f"<{n}d", b["output"]["y"]); yr = struct.unpack(f"<{n}d", r["output"]["y"])
    hb = all(abs(yb[i] - hand(xin[i], 0.1)) < 1e-9 for i in range(n))   # baseline v=0.9v+0.1
    hr = all(abs(yr[i] - hand(xin[i], 0.0)) < 1e-9 for i in range(n))   # regressed v=0.9v
    g = TD.diff_vtrace(b["warps"], r["warps"], dtype="f64"); fd = g["first_divergence"]
    loc = bool(fd) and fd["off"] == dfma_off and fd["warps"] == list(range(spec.n_warps))
    ident = TD.diff_vtrace(b["warps"], b["warps"], dtype="f64")["verdict"] == "identical"
    iters = {w: sum(1 for s in b["warps"][w]["slots"] if s["off"] == dfma_off) for w in b["warps"]}
    iters_ok = all(c == K for c in iters.values())          # EVERY warp ran the loop K times
    ok = hb and hr and b["gate_ok"] and r["gate_ok"] and loc and ident and iters_ok
    print(f"  [P8 loop] FP64 v=0.9v+0.1 x{K}, {spec.n_warps} warps: localize-loop-DFMA@0x{dfma_off:x}-all-warps={loc} "
          f"hand-recur={hb and hr} identity={ident} iters-traced-all-warps={iters_ok}(=={K}) -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# lane i breaks after i+1 iterations: the loop mask shrinks each iteration
_BREAK_CU = r'''extern "C" __global__ void brk(const double* x, double* y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  double v=x[i]; _Pragma("unroll 1") for(int k=0;k<40;k++){ if(v<1.0) break; v=v-0.1; } y[i]=v; }'''


def _selftest_loop_break_gpu(arch="sm_120"):
    """A data-dependent break: the loop-body masks shrink strictly."""
    import cuda_driver as CD
    from collections import Counter
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    W = tempfile.mkdtemp(prefix="vt_brk_")
    m_asm = SE.load_assembler(_SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(_BREAK_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    n = 32
    spec = LS.LaunchSpec({"kernel": "brk", "grid": [1, 1, 1], "block": [n, 1, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.1]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); srs = harvest_srs(workdir=W)
    b = capture_via_launcher(cub, L, max_slots=256, m_asm=m_asm, srs=srs, workdir=W)
    xin = [1.0 + 0.1 * i for i in range(n)]

    def hand(v):
        for _ in range(40):
            if v < 1.0: break
            v = v - 0.1
        return v
    y = struct.unpack(f"<{n}d", b["output"]["y"])
    out_ok = all(abs(y[i] - hand(xin[i])) < 1e-9 for i in range(n))
    w0 = b["warps"].get(0) or b["warps"].get("0")
    pc_counts = Counter(s["off"] for s in w0["slots"])
    loop_pc = max(pc_counts, key=lambda o: pc_counts[o])     # the most-recurring PC = the loop body
    masks = [bin(s["mask"] & 0xffffffff).count("1") for s in w0["slots"] if s["off"] == loop_pc]
    shrinking = (len(masks) > 2 and all(masks[i] >= masks[i + 1] for i in range(len(masks) - 1))
                 and masks[0] > masks[-1] and len(set(masks)) > 1)
    ok = b["gate_ok"] and out_ok and shrinking
    print(f"  [loop-break] divergent loop, lanes break at different iters: gate={b['gate_ok']} output==hand={out_ok} "
          f"loop-body@0x{loop_pc:x} masks-shrink-monotonically={shrinking}({masks[0]}->{masks[-1]}) "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _selftest_2d3d_refused_gpu(arch="sm_120"):
    """A multi-warp 2D block must raise VTraceError: warp ids are x-only."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    import launch_spec as LS
    W = tempfile.mkdtemp(prefix="vt_2d_")
    open(os.path.join(W, "k.cu"), "w").write(_TARGET_CU)
    cub = os.path.join(W, "k.cubin"); _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, "k.cu"), "-o", cub])
    n = 64
    # block [32,2,1] = 64 threads = 2 warps, but 2D -> must be refused
    spec = LS.LaunchSpec({"kernel": "k", "grid": [1, 1, 1], "block": [32, 2, 1],
                          "inputs": [{"name": "x", "dtype": "f64", "shape": [n], "init": {"arange": [1.0, 0.5]}}],
                          "outputs": [{"name": "y", "dtype": "f64", "shape": [n]}],
                          "params": ["x", "y", {"scalar": {"dtype": "i32", "value": n}}]})
    cu = CD.Cuda(); L = LS.Launcher(spec, cu).setup(); m_asm = SE.load_assembler(_SCHEMA)
    refused = False
    try:
        capture_via_launcher(cub, L, m_asm=m_asm, workdir=W)
    except VTraceError as e:
        refused = "x-only" in str(e) or "2D/3D" in str(e)
    ok = spec.n_warps == 2 and refused
    print(f"  [2d3d-refused] 2-warp 2D block (32,2,1) -> fail-closed: n_warps={spec.n_warps} "
          f"refused-cleanly={refused} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


_ALIGN_LIN = r'''extern "C" __global__ void lin(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ double r=x[i]; r=r*2.0+1.0; r=r*r; y[i]=r; } }'''
_ALIGN_TRIP = r'''extern "C" __global__ void tripk(const double* __restrict__ x, double* __restrict__ y, int n, int reps){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double r=x[i]; _Pragma("unroll 1") for(int k=0;k<reps;k++) r=r*1.5+0.1; y[i]=r; } }'''
_ALIGN_BR = r'''extern "C" __global__ void brk(const double* __restrict__ x, double* __restrict__ y, int n, int mode){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double r=x[i];
    if(mode!=0){ _Pragma("unroll 1") for(int k=0;k<4;k++) r=r*2.0+1.0; }
    else       { _Pragma("unroll 1") for(int k=0;k<4;k++) r=r+0.5;     } y[i]=r; } }'''


def _selftest_align_gpu(arch="sm_120"):
    """trace_divergence on two runs of one instrumented cubin: a 1-ULP input
    change localizes to the LDG, trip count 3 vs 5 is an INSERT, branch A vs B a
    REPLACE."""
    import cuda_driver as CD
    if not _gpu_ready():
        return 0
    TD = _load_tool("trace_divergence")

    W = tempfile.mkdtemp(prefix="vt_align_")
    m_asm = SE.load_assembler(_SCHEMA)
    lane_ic = harvest_laneid(workdir=W, arch=arch)
    cu = CD.Cuda(); side = cu.mem_alloc(1 << 18)
    n = 32
    dx, dy = cu.mem_alloc(n * 8), cu.mem_alloc(n * 8)          # alloc ONCE -> no pointer noise
    SLOT = 0x420

    def prep(src, name):
        open(os.path.join(W, name + ".cu"), "w").write(src)
        cub = os.path.join(W, name + ".cubin")
        _sh([_nvcc(), "-arch=" + arch, "-cubin", os.path.join(W, name + ".cu"), "-o", cub])
        orig_rc = int(re.search(r"register count:\s*(\d+)", _sh([_cuobjdump(), "-elf", cub]).stdout).group(1))
        rows = _disasm_rows(cub)
        desc_ur = int(re.search(r"desc\[UR(\d+)\]", next(t for _, t in rows if "STG" in t)).group(1))
        max_ur = max(int(u) for u in re.findall(r"\bUR(\d+)\b", "\n".join(t for _, t in rows)))
        gi = next(i for i, (o, t) in enumerate(rows) if "EXIT" in t and t.startswith("@"))
        entry_off = rows[gi + 1][0]
        dd = os.path.join(W, name + "_d"); _sh([CE_DEFAULT, "dump", cub, dd])
        orig = open(os.path.join(dd, "cubin0", name + ".bin"), "rb").read()
        nb, mt, _, prod = build_full_sweep(orig, m_asm, rows, entry_off=entry_off, desc_ur=desc_ur,
                                           orig_regcount=orig_rc, max_ur=max_ur, side_addr=side,
                                           lane_ic=lane_ic, classes=("gpr",))
        cd = os.path.join(dd, "cubin0")
        open(os.path.join(cd, name + ".bin"), "wb").write(nb); open(os.path.join(cd, name + ".map"), "w").write(mt)
        pc = os.path.join(W, name + "_p.cubin")
        if subprocess.run([CE_DEFAULT, "apply", dd, pc], capture_output=True).returncode:
            raise VTraceError("apply " + name)
        return dict(rows=rows, entry_off=entry_off, prod=prod, sass={o: t for o, t in rows},
                    mod=cu.load_module(open(pc, "rb").read()), name=name)

    def launch(k, tail):
        cu.memset_d8(side, 0, 1 << 18); cu.memset_d8(dy, 0, n * 8)
        cu.launch(cu.get_function(k["mod"], k["name"]), (1, 1, 1), (n, 1, 1),
                  [CD.CUdeviceptr(dx), CD.CUdeviceptr(dy), C.c_int(n)] + tail)
        cu.sync()
        return struct.unpack(f"<{n}d", cu.dtoh(dy, n * 8)), cu.dtoh(side, 80 * SLOT)

    _bits = lambda x: struct.unpack("<Q", struct.pack("<d", x))[0]
    _frb = lambda b: struct.unpack("<d", struct.pack("<Q", b))[0]

    # (A) value + ULP anchor
    kl = prep(_ALIGN_LIN, "lin")
    x1 = [1.0 + 0.1 * i for i in range(n)]
    x2 = list(x1)
    for L in (5, 17):
        x2[L] = _frb(_bits(x1[L]) + 1)
    cu.htod(dx, struct.pack(f"<{n}d", *x1)); yA, bA = launch(kl, [])
    cu.htod(dx, struct.pack(f"<{n}d", *x2)); yB, bB = launch(kl, [])
    hand = lambda x: (x * 2.0 + 1.0) ** 2
    gate = all(yA[i] == hand(x1[i]) for i in range(n)) and all(yB[i] == hand(x2[i]) for i in range(n))
    g = TD.diff_vtrace({0: decode_trace(bA, kl["prod"], sass_map=kl["sass"])[0]},
                       {0: decode_trace(bB, kl["prod"], sass_map=kl["sass"])[0]}, dtype="f64")
    fd = g["per_warp"][0]["first_divergence"]
    ldg = next(o for o, t in kl["rows"] if o >= kl["entry_off"] and t.startswith("LDG"))
    a_ok = gate and fd and fd["kind"] == "value" and fd["off"] == ldg and fd["lanes"] == [5, 17] and fd["ulp"] == 1

    # (B) trip-count -> control-flow insert
    kt = prep(_ALIGN_TRIP, "tripk")
    cu.htod(dx, struct.pack(f"<{n}d", *x1))
    yA, bA = launch(kt, [C.c_int(3)]); yB, bB = launch(kt, [C.c_int(5)])
    ht = lambda x, r: __import__("functools").reduce(lambda a, _: a * 1.5 + 0.1, range(r), x)
    gt = all(abs(yA[i] - ht(x1[i], 3)) < 1e-9 for i in range(n)) and all(abs(yB[i] - ht(x1[i], 5)) < 1e-9 for i in range(n))
    wa = decode_trace(bA, kt["prod"], sass_map=kt["sass"]); wb = decode_trace(bB, kt["prod"], sass_map=kt["sass"])
    rt = TD.diff_warp(wa[0]["slots"], wb[0]["slots"], dtype="f64")
    loop_offs = sorted(o for o, c in __import__("collections").Counter(s["off"] for s in wb[0]["slots"]).items() if c > 1)
    b_ok = gt and loop_offs and any(st["kind"] == "insert" and st["n_edit"] == 2 * len(loop_offs) for st in rt["steps"])

    # (C) branch -> control-flow replace
    kb = prep(_ALIGN_BR, "brk")
    cu.htod(dx, struct.pack(f"<{n}d", *x1))
    yA, bA = launch(kb, [C.c_int(1)]); yB, bB = launch(kb, [C.c_int(0)])
    hb = lambda x, m: __import__("functools").reduce(lambda a, _: (a * 2.0 + 1.0) if m else (a + 0.5), range(4), x)
    gb = all(abs(yA[i] - hb(x1[i], 1)) < 1e-9 for i in range(n)) and all(abs(yB[i] - hb(x1[i], 0)) < 1e-9 for i in range(n))
    wa = decode_trace(bA, kb["prod"], sass_map=kb["sass"]); wb = decode_trace(bB, kb["prod"], sass_map=kb["sass"])
    rb = TD.diff_warp(wa[0]["slots"], wb[0]["slots"], dtype="f64")
    offA = set(s["off"] for s in wa[0]["slots"]); offB = set(s["off"] for s in wb[0]["slots"])
    c_ok = gb and (offA - offB) and (offB - offA) and any(
        st["kind"] == "replace" and st["n_base"] > 0 and st["n_edit"] > 0 for st in rb["steps"])

    ok = a_ok and b_ok and c_ok
    print(f"  [P5 align] value+ULP(lanes[5,17],ulp1)={a_ok} trip-count-insert={b_ok} branch-replace={c_ok} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run():
    rcs = [_selftest_decode(), _selftest_taint(), _selftest_widths(), _selftest_free_pred_scan(),
           _selftest(), _selftest_sweep(),
           _selftest_finalize_divergent_guard_gpu(),
           _selftest_width(), _selftest_dualquad_gpu(),
           _selftest_divergence(), _selftest_torture_p4(), _selftest_multiwarp(),
           _selftest_align_gpu(), _selftest_capture_gpu(), _selftest_block_pad(),
           _selftest_window(), _selftest_ctaid_scoreboard(),
           _selftest_loop_gpu(), _selftest_reduction_gpu(),
           _selftest_atomic_gpu(), _selftest_pred_gpu(), _selftest_stencil_gpu(),
           _selftest_local_array_gpu(), _selftest_barrier_saturated_gpu(),
           _selftest_capture_pair_gpu(), _selftest_call_ret_refused_gpu(),
           _selftest_trace_cli_gpu(), _selftest_trace_honesty_gpu(),
           _selftest_sig_adapter_gpu(), _selftest_loop_break_gpu(),
           _selftest_2d3d_refused_gpu()]
    return next((r for r in rcs if r), 0)
