"""Straight-line reschedule and register renaming, GPU-free. Without a region, every schedulable run of
the kernel is list-scheduled at once (longest latency chain first, so loads and their address math move
up), each run's intermediate values may move to fresh registers inside the register budget (by default
the most registers that keep the kernel's warps per SM), and one scheduler-of-record plan
(``sched.plan_kernel_schedule``) fills the words of all of them; without the record a plan is refused.
Predicated rows bail (the predicate channel is non-monotone); the top two declared registers stay
reserved. Callers A/B a plan bit-exact on a GPU before trusting it."""
from __future__ import annotations

import bisect
import collections
import contextlib
import functools
import heapq
import itertools
import re as _re
import struct
import time
from dataclasses import dataclass
from typing import Optional
from rsi_core.elf_sections import sections as elf_sections
from rsi_core import ctrl as _ctrl
from rsi_core import sass_text as _sass_text


def decode_back_mismatches(new_bytes: bytes, kernel, intended, sass: str):
    """The intended slots the cubin's decode disagrees with (reuse hints and formatting aside); no
    listing raises."""
    if not sass:
        raise ValueError("nvdisasm unavailable (needed to verify patched slots)")
    def norm(text):
        return " ".join(text.split(";")[0].replace(".reuse", "").split())
    got = {i: text for i, text, _encoding in rows_from_sass(sass, new_bytes, kernel)}
    return [(i, want, got.get(i, "")) for i, want in intended if norm(got.get(i, "")) != norm(want)]


INSTR_BYTES = 16
ISSUE_GAP = 2  # measured independent issue pacing (dfma_ilp4 slope)
MAX_STALL = 15
_REG = _re.compile(r"\bR(\d+)\b")
_UREG = _re.compile(r"\bUR(\d+)\b")
UR_BASE = 512  # uniform registers sit at UR_BASE+n in def/read sets

# 64-bit pair ALU ops: the rename candidates
PAIR_ALU = ("DADD", "DMUL", "DFMA")
# roots whose every register operand is an unsuffixed 64-bit pair (an odd register faults 715 on sm_120a)
_PAIR_OPERAND_ROOTS = PAIR_ALU + ("DSETP", "CLMAD")
# the matrix family spells its register count as a trailing .2/.4
_MATRIX_COUNT_ROOTS = ("LDSM", "STSM", "MOVM")
# a 64-bit address and a memory descriptor are register pairs whatever the data width
_ADDR64 = _re.compile(r"\bR(\d+)\.64\b")
_DESC_UR = _re.compile(r"\bdesc\[UR(\d+)\]")
_PRED_TOK = _re.compile(r"^!?U?P(?:T|\d+)$")
# branches write no register: a leading UR is a read
_BRANCH_ROOTS = ("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET")
_VEC_W = {"F16x8": 4, "BF16x8": 4, "F32x4": 4, "F16x4": 2, "BF16x4": 2, "F32x2": 2}
# region hard stops: control flow, sync, memory writes, predicate writers, tensor ops
_BAIL_BASES = ("BRA", "BRX", "JMP", "RET", "EXIT", "BAR", "DEPBAR", "YIELD",
               "NANOSLEEP", "BSSY", "BSYNC", "WARPSYNC",
               "ATOM", "ATOMG", "ATOMS", "RED", "MEMBAR", "ERRBAR",
               "CCTL", "CCTLL", "SETP", "ISETP", "FSETP", "DSETP", "HSETP2",
               "PSETP", "UISETP", "UFSETP", "UPSETP", "PLOP3", "UPLOP3",
               "VOTE", "VOTEU", "MATCH", "ELECT",
               "MMA", "HMMA", "DMMA", "IMMA", "BMMA", "WGMMA",
               # found reorderable by an inventory of roots: control flow and position-dependent
               # rows
               "CALL", "BRXU", "JMX", "JMXU", "KILL", "BPT", "BREAK", "BMOV",
               "B2R", "RPCMOV", "LEPC", "PREEXIT", "ENDCOLLECTIVE", "PMTRIG",
               # synchronization and async-copy bookkeeping
               "SYNCS", "ARRIVES", "LDGDEPBAR", "FENCE", "ACQBULK",
               "UCGABAR_ARV", "UCGABAR_WAIT", "CGAERRBAR", "UGETNEXTWORKID",
               "USETMAXREG", "UVIRTCOUNT", "CREDUX",
               # memory ops this model gives no memory-order class
               "REDG", "REDAS", "STAS", "LDGMC", "UMEMSETS", "LDTM", "STTM",
               "SULD", "SUST", "SURED", "SUATOM", "SUQUERY",
               "TXD", "TXQ", "TMML",
               # graphics and attribute ops, state setters (SETLMEMBASE moves the local-memory base),
               # uniform stores
               "FOOTPRINT", "LDTRAM", "ALD", "AST", "AL2P", "OUT", "ISBERD",
               "ISBEWR", "ACQSHMINIT", "CCTLT", "SETCTAID", "SETLMEMBASE",
               "USETSHMSZ", "USTGR", "UREDGR", "ULEPC",
               # predicate-file writers: no predicate is tracked, so two could trade places
               "R2P", "UR2UP")
# families that bail by name: tensor ops (any root ending in MMA), TMA / bulk / tcgen05, textures
_BAIL_PREFIXES = ("UTMA", "UBLK", "UTC", "TEX", "TLD", "__")
# special registers whose value depends on when they are read: moving the read changes what it measures
_CLOCK_READ = _re.compile(
    r"\bSR_(?:CLOCK|GLOBALTIMER|PM|SNAP_PM|ORDERING_TICKET|THREAD_KILL"
    r"|GLOBALERRORSTATUS|WARPERRORSTATUS|CGAERRORSTATUS|CIRCULARQUEUEENTRY"
    r"|SW_SCRATCH|ESR_PC)")
# plain stores are order-pinned region members, not bails: memory-order edges against every other
# memory op, never renamed. LDGSTS writes shared memory asynchronously, so it is a store.
_STORE_BASES = ("ST", "STG", "STS", "STL", "LDGSTS", "STSM")
_LOAD_BASES = ("LD", "LDG", "LDS", "LDL", "LDSM")  # LDC/LDCU read constant space, which never changes
# a live predicate operand (P0..P6, UP0..UP6; PT/UPT are constants): the predicate channel is
# non-monotone, so its row cannot be re-timed
_PRED_OPERAND = _re.compile(r"\b!?U?P[0-6]\b")


def _body(disasm: str) -> str:
    return disasm.split(";")[0].strip()


def opcode_of(disasm: str) -> str:
    words = _body(disasm).split()
    return words[0] if words else ""


def root_of(disasm: str) -> str:
    return opcode_of(disasm).split(".")[0]


def pair_defs_reads(disasm: str):
    """(defs, reads) register-index sets, pair-aware, uniform registers at UR_BASE+n. They are the only
    order edges a reorder has, so they must never be smaller than what the row touches: over-claiming
    adds edges, never unsafe ones. The width census against sass_rw set the cases."""
    body = _analyze.strip_pred(_body(disasm))
    d, reads = _analyze.dest_and_reads(body)
    op = opcode_of(body)
    base = root_of(body)
    parts = op.split(".")
    ops = [t.strip() for t in body[len(op):].split(",")] if op else []
    width = 2 if base in _PAIR_OPERAND_ROOTS or ".64" in op else (
        4 if ".128" in op else (3 if ".96" in op else 1))
    if width == 1 and base != "SHF" and (".WIDE" in op or _operands._W64_DT.search(op)):
        # IMAD.WIDE and .F64/.S64/.U64 are pairs too (a reader of the HI half had no RAW edge); SHF.*.U64
        # stays single
        width = 2
    # a vector-typed memory op moves that many packed values per operand
    width = max([width] + [_VEC_W[p] for p in parts if p in _VEC_W])
    exp = lambda s, w=width: {x + k for x in s for k in range(w)}  # noqa: E731
    defs = set() if d is None else exp({d})
    reads = exp(set(reads))
    if d is None and ops and _PRED_TOK.match(ops[0]):
        # predicate operands, then a GPR destination (SHFL.BFLY PT, R2, ...): claim it as written too. It
        # stays a read, so FCHK P0, R4, R5 over-claims, never under-claims.
        rest = list(itertools.dropwhile(_PRED_TOK.match, ops))
        m = _re.match(r"(U?)R(\d+)$", rest[0]) if rest else None
        if m and not m.group(1):
            defs |= exp({int(m.group(2))})
        elif m:  # UIMNMX.S64 UPT, UPT, UR4, ...
            defs |= {UR_BASE + int(m.group(2)) + j for j in range(2 if width >= 2 else 1)}
    if base == "CS2R" and "32" not in parts[1:] and d is not None:
        defs.add(d + 1)  # CS2R Rd, SRZ writes Rd:Rd+1
    if base in ("MOV64IUR", "GETLMEMBASE") and d is not None:
        defs.add(d + 1)  # a 64-bit value into Rd:Rd+1,
        # from an immediate or a UR pair (MOV64IUR R8, UR8 reads UR8:UR9)
        reads |= {UR_BASE + int(u) + j for u in _UREG.findall(body) for j in (0, 1)}
    if (base == "CS2UR" and "32" not in parts[1:] or base == "LDCU" and "TEXUNPACK" in parts) and ops:
        # CS2UR writes a pair; a texture header unpack doubles its width (LDCU.64.TEXUNPACK UR8 writes
        # UR8..UR11)
        m = _re.match(r"UR(\d+)$", ops[0])
        if m:
            n = 4 if base == "LDCU" and "64" in parts else 2
            defs |= {UR_BASE + int(m.group(1)) + j for j in range(n)}
    if base in ("LDC", "LDCU", "ULDC"):
        # an indexed constant reads its index as a pair (ULDC.S16 UR8, c[0x2][UR16+0x4] reads UR16:UR17)
        for kind, n in _re.findall(r"\]\s*\[(U?R)(\d+)", body):
            reads.add((UR_BASE if kind == "UR" else 0) + int(n) + 1)
    # a constant's bank index is a UR pair (FFMA R8, R16, R24, cx[UR8][0x14] reads UR8:UR9)
    reads |= {UR_BASE + int(n) + j for n in _re.findall(r"\bcx\[UR(\d+)\]", body) for j in (0, 1)}
    if base in ("FFMA2", "FADD2", "FMUL2"):
        # packed F32 pairs: the destination is a pair, a source only when tagged .F32x2
        if d is not None:
            defs.add(d + 1)
        for t in ops[1:]:
            m = _re.match(r"-?\|?(U?)R(\d+)", t)
            if m and ".F32x2" in t:
                reads.add((UR_BASE if m.group(1) else 0) + int(m.group(2)) + 1)
    two_per_matrix = (any("TO8" in p or "1616" in p for p in parts)
                      or base == "MOVM" and ("M832" in parts or "M864" in parts))
    if base in _MATRIX_COUNT_ROOTS and (parts[-1] in ("2", "4") or two_per_matrix):
        n = int(parts[-1]) if parts[-1] in ("2", "4") else 1
        if two_per_matrix:
            # a 4-to-8-bit expansion, a 16x16 byte matrix and MOVM's 8x32/8x64 shapes double the data
            # (sass_rw, nvdisasm -plr on sm_120a)
            n *= 2
        if d is not None:  # LDSM / MOVM: the destination
            defs |= {d + k for k in range(n)}
        elif ops:  # STSM: the data operand, last
            m = _re.match(r"R(\d+)$", ops[-1])
            if m:
                reads |= {int(m.group(1)) + k for k in range(n)}
    reads |= {int(r) + 1 for r in _ADDR64.findall(body)}
    wide_addr = "E" in parts[1:]
    for br in _re.findall(r"\[([^\]]*)\]", body):
        # a global bracket is 64-bit on both sides of its `+` when the op is .E or its base is .64
        # (`[R16.64+UR18]`), and a uniform constant load's always is (LDCU.U8 UR8, [UR24+0x3] reads UR24:UR25)
        if wide_addr or ".64" in br or base in ("LDCU", "ULDC"):
            for kind, n in _re.findall(r"\b(U?R)(\d+)\b", br):
                reads |= {(UR_BASE if kind == "UR" else 0) + int(n) + j for j in (0, 1)}
    if ".256" in op or "256" in parts:
        # 256-bit forms carry two register quads
        quads = [(UR_BASE if m.group(1) else 0) + int(m.group(2)) for t in ops
                 for m in [_re.match(r"(U?)R(\d+)$", t)] if m]
        span = {q + k for q in quads[:2] for k in range(4)}
        if base in _LOAD_BASES or _re.match(r"U?R\d+$", ops[0] if ops else ""):
            defs |= span
        else:
            reads |= span
    if base in ("IMAD", "UIMAD") and "HI" in parts:
        # IMAD.HI and UIMAD.HI read their addend as a pair, negated or not (IMAD.HI.U32 R4, R12, R14, -R8)
        srcs = [t for t in ops if not _PRED_TOK.match(t)]
        m = _re.match(r"[-~!|]*(U?)R(\d+)", srcs[-1]) if len(srcs) > 1 else None
        if m:
            reads.add((UR_BASE if m.group(1) else 0) + int(m.group(2)) + 1)
    urs = _UREG.findall(body)
    if urs:
        # a leading UR is a destination except on a branch (BRA.DIV UR12 reads UR12); _NO_DEST's RED
        # would wrongly match REDUX
        um = None if base in _BRANCH_ROOTS or not ops else _re.match(r"UR(\d+)$", ops[0])
        # a 64-bit row's uniform operands are pairs too
        uw = 4 if ".128" in op else (2 if (".64" in op or width >= 2) else 1)
        for k, u in enumerate(int(x) for x in urs):
            tgt = defs if (um and k == 0 and int(um.group(1)) == u) else reads
            tgt |= {UR_BASE + u + j for j in range(uw)}
        reads |= {UR_BASE + int(u) + j for u in _DESC_UR.findall(body) for j in (0, 1)}
    # families that bail every region are seen only through their reads, and their widths depend on
    # the shape, so over-claim: texture and surface quads, tensor eights, a warpgroup MMA's accumulator
    # block, TMEM spans per .xN, TMA / bulk / tcgen05 uniform spans of 8
    if base.endswith("MMA") or base.startswith(("TEX", "TLD")) \
            or base in ("TXD", "TXQ", "TMML", "FOOTPRINT", "SULD", "SUST",
                        "SURED", "SUATOM", "SUQUERY"):
        span = 4
        if base.endswith("MMA"):
            gm = _re.search(r"\b64x(\d+)x(\d+)\b", op)  # HGMMA.64xNxK
            dm = _re.search(r"\b(\d+)x(\d+)x(\d+)\b", op) if base == "DMMA" else None
            span = 8
            if base.endswith("GMMA"):
                # sass_rw _gmma over 128 threads: accumulator 64*N*acc_bytes/512, register A 64*K*ab/512
                # (unparsed: 64x128x16)
                n_, k_ = (int(gm.group(1)), int(gm.group(2))) if gm else (128, 16)
                acc_b = 2 if "F16" in parts else 4
                ab = (1 if any(p in ("E4M3", "E5M2", "S8", "U8") for p in parts)
                      else 4 if "TF32" in parts else 2)
                span = max(8, 64 * n_ * acc_b // 512, 64 * k_ * ab // 512)
            elif dm:
                # fp64 fragments: M*K, K*N and M*N values over 32 threads, two registers each
                m_, n_, k_ = (int(x) for x in dm.groups())
                span = max(8, m_ * k_ // 16, k_ * n_ // 16, m_ * n_ // 16)
        else:
            # a texture's or surface's uniform operand is a pair
            reads |= {x + 1 for x in list(reads) if x >= UR_BASE}
        defs |= {x + k for x in list(defs) if x < UR_BASE for k in range(span)}
        reads |= {x + k for x in list(reads) if x < UR_BASE for k in range(span)}
        # a warpgroup MMA's gdesc[UR4] is a descriptor quad
        reads |= {UR_BASE + int(u) + j
                  for u in _re.findall(r"\bgdesc\[UR(\d+)\]", body) for j in range(4)}
    if base == "SYNCS" and "CAS" in parts:
        # SYNCS.CAS reads its compare operand as a quad (sass_rw synth tier)
        reads |= {x + k for x in list(reads) for k in range(4)}
    if base in ("LDTM", "STTM"):
        n = next((int(p[1:]) for p in parts if _re.fullmatch(r"x\d+", p)), 1)
        n *= 4 if "dp" in op else 1
        outside = _re.sub(r"\[[^\]]*\]", "", body[len(op):])
        span = {int(r) + k for r in _REG.findall(outside) for k in range(n)}
        if base == "LDTM":
            defs |= span
        else:
            reads |= span
    if base.startswith(("UTMA", "UBLK", "UTC")):
        reads |= {x + k for x in list(reads) if x >= UR_BASE for k in range(8)}
    if base in _BAIL_BASES or base.endswith("MMA") or base.startswith(_BAIL_PREFIXES):
        # a bailing row is seen only through its reads: count every register it names (TEX reads its
        # destination too)
        reads |= defs
    return defs, reads


def region_bail_reason(rows, arch: str) -> Optional[str]:
    """None if the region is schedulable, else why; rows are (idx, disasm, enc16)."""
    fence = _sched.record_fence_test()
    for idx, disasm, enc in rows:
        body = _body(disasm)
        if body.startswith("@"):
            return "[%d] predicated instruction (non-monotone predicate channel)" % idx
        base = root_of(body)
        if (base in _BAIL_BASES or not base or base.endswith("MMA") or base.startswith(_BAIL_PREFIXES)):
            return "[%d] unschedulable op %s" % (idx, base or "<empty>")
        if fence is None:
            return ("[%d] no scheduler-of-record checkout: its fence set "
                    "(sass_sched.fast.is_fence) is unavailable" % idx)
        if fence(body, int.from_bytes(enc[8:16], "little")):
            return ("[%d] fence %s (sass_sched.fast.is_fence: no row moves "
                    "across it)" % (idx, base))
        if _CLOCK_READ.search(body):
            return ("[%d] clock read %s (a time-dependent special register: "
                    "position-dependent)" % (idx, opcode_of(body)))
        if _PRED_OPERAND.search(body):
            return "[%d] live predicate operand (non-monotone predicate channel)" % idx
        if (_cubin.decode_control(enc)["wr_barrier"] == 7 and dependent_latency(body, arch) is None
                and pair_defs_reads(body)[0]):
            return "[%d] fixed-latency producer %s with unknown latency" % (idx, opcode_of(body))
    return None


# RAW needs follow hazards.find_hazards' rule: where the timing law
# carries NVIDIA's contract (sm_120a), ts.pair_need's floor; else the larger of the July value and
# the law's observed floor (a need, never a proof). Without the contract (sm_100a, sm_103a) the July
# tables answer alone. Every need names its basis: contract, law+tables, law or tables.
def raw_need(producer: str, consumer: str, regs, arch: str, table: Optional[int]) -> Optional[dict]:
    """What ``consumer``'s read of fixed-latency ``producer``'s ``regs`` needs, ``{need, basis, contract,
    observed, table}``, or None when neither the law nor the July ``table`` value knows."""
    law_c = _ts.has_contract(arch)
    best = None
    if law_c:
        # an operand-reuse flag is no part of the form the law reads
        producer, consumer = producer.replace(".reuse", ""), consumer.replace(".reuse", "")
        for r in sorted(regs):
            n = _hazards._pair_need(arch, producer, consumer,
                                    reg="UR%d" % (r - UR_BASE) if r >= UR_BASE else "R%d" % r)
            if n is None:
                continue
            obs = (n.get("observed") or {}).get("value")
            if n["status"] == "contract":
                cand = {"need": n["floor"], "basis": "contract", "contract": n["spacing"],
                        "observed": obs}
            else:
                cand = {"need": max(table or 0, n["floor"]), "contract": None, "observed": obs,
                        "basis": "law+tables" if table is not None else "law"}
            if best is None or cand["need"] > best["need"]:
                best = cand
    if best is None:
        if table is None:
            return None
        best = {"need": table, "basis": "tables", "contract": None, "observed": None}
    best["table"] = table
    return best


# roots the July tables never timed that the contract admits into a reorder; other untimed
# roots bail until a silicon A/B covers their UR / UP / P order edges
CONTRACT_ADMITTED = frozenset({"MOV", "CS2R", "I2FP", "IMNMX"})


def dependent_latency(text: str, arch: str) -> Optional[dict]:
    """A fixed-latency producer's need for an unknown reader, ``{value, basis, contract}``, or None: the
    July latency, or the law's worst-reader floor where it stands on NVIDIA's contract (an untimed
    root only if CONTRACT_ADMITTED). A contract-unknown record only raises the July value."""
    body = _analyze.strip_pred(_body(text))
    table = _analyze.arch_latency(opcode_of(body), arch)
    if _ts.has_contract(arch):
        rec = _ts.record(arch, _analyze._form_text(body))
        worst = (rec.get("worst") or {}).get("floor")
        if table is None and root_of(body) not in CONTRACT_ADMITTED:
            return None
        if rec["status"] == "contract":
            return {"value": worst, "basis": "contract", "contract": rec["worst"]["spacing"]}
        if rec["status"] == "contract-unknown" and table is not None and worst is not None:
            return {"value": max(table, worst), "basis": "law+tables", "contract": None}
    if table is None:
        return None
    return {"value": table, "basis": "tables", "contract": None}


def _result_latency(text: str, arch: str) -> int:
    """When a variable-latency row's result is back, for choosing an order and pricing one, never for a
    word: the timing law's latency (cost.chain_latency; an L1 hit for a load), at least ISSUE_GAP."""
    cycles, _basis = _cost.chain_latency(opcode_of(_analyze.strip_pred(_body(text))), arch)
    return max(int(cycles or 0), ISSUE_GAP)


# a read scoreboard clears once the operands are read; unmeasured, as regflow's costmodel READB_LAT
_READ_RELEASE = 25


#: what a global or local load's result takes in the second replay an answer shows: a miss to DRAM, the
#: memory latency an earlier load can hide, where the first replay prices an L1 hit
MISS_CYCLES = 400
_MISS_ROOTS = frozenset(("LDG", "LDL", "LD"))


def replay_cycles(texts, his, arch: str, miss: int = 0) -> int:
    """One warp issuing ``texts`` with control words ``his`` in listing order: each row issues its
    predecessor's stall later, or later still while it waits on a scoreboard whose setter is not back
    (a write scoreboard after the setter's _result_latency, a read one after _READ_RELEASE). The words'
    stalls already cover fixed-latency reads, so the waits are what moving a load earlier changes. A
    relative model: branches are read straight through and every row counts once. ``miss``: a global or
    local load's result takes that many cycles instead (MISS_CYCLES for an answer's second number)."""
    t, clear = 0, [0] * 6
    for text, hi in zip(texts, his):
        wait = _ctrl.get(hi, "wait", hi=True)
        t = max([t] + [clear[b] for b in range(6) if wait >> b & 1])
        wbar, rbar = _ctrl.get(hi, "wbar", hi=True), _ctrl.get(hi, "rbar", hi=True)
        if wbar < 6:
            missed = miss and root_of(_analyze.strip_pred(_body(text))) in _MISS_ROOTS
            clear[wbar] = max(clear[wbar], t + (miss if missed else _result_latency(text, arch)))
        if rbar < 6:
            clear[rbar] = max(clear[rbar], t + _READ_RELEASE)
        t += _ctrl.get(hi, "stall", hi=True)
    return t


def _run_cycles(rows, order, stalls, arch: str) -> int:
    """replay_cycles for a run before the record fills its words: the same warp, waiting on a
    variable-latency producer's result by the register dependence instead of a scoreboard."""
    t, back = 0, {}
    for k, i in enumerate(order):
        text = rows[i][1]
        defs, reads = pair_defs_reads(text)
        t = max([t] + [back[r] for r in reads if r in back])
        later = t + _result_latency(text, arch) if dependent_latency(text, arch) is None else None
        for r in defs:
            if later is None:
                back.pop(r, None)
            else:
                back[r] = later
        t += stalls[k]
    return t


# past this many cycles after the region no read needs more (the widest sm_120a edge contract is 33)
_SINK_SCAN_CY = 34
# transfers whose destination the walk cannot follow
_OPAQUE_ROOTS = ("BRX", "BRXU", "JMX", "JMXU", "CALL", "RET")


def _unknown_window(producer: str, arch: str, lat: int) -> int:
    """The most any reader may need: the record's widest floor, exceptions included (CS2R -> HADD2 24 on
    sm_120a), never below ``lat``."""
    w = _hazards._law_window(arch, _analyze.strip_pred(_body(producer)))
    return max(lat, w or 0)


@functools.lru_cache(maxsize=4)
def _row_at_address(addrs: tuple) -> dict:
    """{address: row} of a kernel's rows. Every sink walk of every run reads it, so it is built once."""
    return {a: k for k, a in enumerate(addrs)}


@functools.lru_cache(maxsize=4)
def _bsync_pairs(texts: tuple, addrs: tuple) -> dict:
    """sass_sched.cfg's BSYNC pairing of a kernel (bsync_resume), built once for every sink walk: it was
    three quarters of the walks' time on gemv_f32 when each built its own (R2)."""
    return _sched.bsync_resume(list(texts), list(addrs)) or {}


def _sink_needs(producer: str, reg: int, sink_flow, region_rows, arch: str, unknown: int):
    """Cycles each read of ``reg`` after the region needs at its last issue, less the pinned stalls on
    the way. The walk follows the control flow from ``sink_flow`` = (all_rows, lo, hi) for
    _SINK_SCAN_CY, ending a path at an unguarded redefinition or EXIT. Re-entering the region meets
    every region reader (the reorder may put any first); a transfer it cannot follow (BRX, CALL,
    RET) yields ``unknown`` less the distance so far."""
    all_rows, lo, hi = sink_flow
    texts, addrs = tuple(r[1] for r in all_rows), tuple(r[0] * INSTR_BYTES for r in all_rows)
    pos_of = _row_at_address(addrs)
    p_op = opcode_of(producer)

    def bsync_targets(p):
        """The rows a BSYNC at ``p`` resumes at, as the verifier's CFG pairs it
        (sass_sched.cfg.bsync_resume); None when it cannot pair it."""
        tg = _bsync_pairs(texts, addrs).get(p)
        return None if tg is None or tg[1] else tg[0]

    def row_at(addr):
        k = pos_of.get(addr)
        return None if k is None else [k]

    def need(text, dist):
        rn = raw_need(producer, text, {reg}, arch, _analyze.pair_latency(p_op, opcode_of(text), arch))
        return (rn["need"] if rn is not None else unknown) - dist

    seen = {}
    stack = [(hi + 1, 0)]
    while stack:
        p, dist = stack.pop()
        while 0 <= p < len(all_rows) and dist < _SINK_SCAN_CY:
            if lo <= p <= hi:
                for _i, t, _e in region_rows:
                    if reg in pair_defs_reads(_analyze.strip_pred(t))[1]:
                        yield need(_analyze.strip_pred(t), dist)
                break
            if seen.get(p, _SINK_SCAN_CY + 1) <= dist:
                break
            seen[p] = dist
            _idx, disasm, enc = all_rows[p]
            body = _body(disasm)
            stall = _cubin.decode_control(enc)["stall"]
            if _sass_text.never_runs(body):
                p, dist = p + 1, dist + stall
                continue
            bare = _analyze.strip_pred(body)
            skip = _sass_text.guard_may_skip(body)
            d, r = pair_defs_reads(bare)
            if reg in r:
                yield need(bare, dist)
            # the classifier's root: a row that can never transfer (`BRA.U !UPT`, `@!PT EXIT`) is a NOP
            base = _ldg_root(body)
            if base == "EXIT" and not _sass_text.may_skip(body):
                break  # a guarded EXIT, or one with a predicate operand (EXIT P0), may not exit
            tgts = ()  # the rows control may also go to; None: ones the walk cannot follow
            if base == "WARPSYNC" and (m := _sass_text.PCREL_RE.match(body)):
                # WARPSYNC.COLLECTIVE's label is an entry the flow reaches too
                tgts = None
                with contextlib.suppress(ValueError):
                    tgts = row_at(int(m.group("target"), 0))
            elif base == "BSYNC":
                # it resumes at a BSSY target of its register, not only below itself (`BSYNC B0; EXIT;
                # target: reader` hid the reader); one the CFG cannot pair may reach any reader
                tgts = bsync_targets(p)
            elif base in _OPAQUE_ROOTS and _sass_text.may_take(body):
                tgts = None
            elif base in ("BRA", "JMP") and _sass_text.may_take(body):
                m = _BRANCH_TGT.search(bare)
                tgts = row_at(int(m.group(1), 16)) if m else None
            if tgts is None:
                yield unknown - dist
                break
            stack.extend((t, dist + stall) for t in tgts)
            if base in ("BRA", "JMP") and tgts and not (skip or _sass_text.may_fall_through(body)):
                break
            if reg in d and not skip:
                break
            p, dist = p + 1, dist + stall


def list_schedule(rows, arch: str, sink_reads=frozenset(), sink_flow=None, needs=None, *, search=None):
    """List-schedule a straight-line region of (idx, disasm, enc16) rows: (order, stalls), order[k] the
    row issued in slot k, or None when a gap exceeds MAX_STALL. A RAW gap is raw_need's.

    ``sink_reads``: registers the epilogue reads. The final stall gives each of their last writers
    its need before the region ends: the epilogue issues right after, and a kept barrier arm at
    distance 1 does not protect it (adjacent waits never engage, measured). ``sink_flow`` (on a
    contract arch) sizes those needs per reader the control flow reaches (_sink_needs).
    ``needs``: a list that receives each RAW edge's labelled need."""
    n = len(rows)
    defs, reads, lat, tlat, dlat, rawd = [], [], [], [], [], []
    for _idx, disasm, _enc in rows:
        d, r = pair_defs_reads(disasm)
        defs.append(d)
        reads.append(r)
        # (unexpanded dest, dest pair width): hi-half staggering
        rawd.append((_analyze.dest_and_reads(_body(disasm))[0], _analyze.dest_pair_width(opcode_of(disasm))))
        # variable latency (lat None) means unknown to the tables and the contract, not "arms a
        # barrier": ptxas arms barriers on fixed-latency fp64 ops too, and moving such an armer past a
        # preserved wait makes the wait pass early
        dlat.append(dependent_latency(disasm, arch))
        lat.append(dlat[-1]["value"] if dlat[-1] is not None else None)
        tlat.append(_analyze.arch_latency(opcode_of(disasm), arch))
    is_store = [root_of(r[1]) in _STORE_BASES or bool(search and search.launch(r[1])) for r in rows]
    is_mem = [st or root_of(r[1]) in _LOAD_BASES for st, r in zip(is_store, rows)]
    ctl = [_cubin.decode_control(r[2]) for r in rows]
    raw = [[] for _ in range(n)]
    order_e = [[] for _ in range(n)]
    heavy_e = [[] for _ in range(n)]  # (target, min issue-cycle gap)
    # a store keeps its program order against every other memory op (aliasing is unprovable here;
    # loads may float past loads); cross-thread ordering needs BAR/MEMBAR/atomics, which bail
    # Between stores all loads commute. The previous store precedes each
    # load, and the next follows them all, giving the same order transitively.
    last_store, loads = None, []
    for j, mem in enumerate(is_mem):
        if not mem:
            continue
        if last_store is not None:
            order_e[last_store].append(j)
        if is_store[j]:
            for i in loads:
                order_e[i].append(j)
            last_store, loads = j, []
        else:
            loads.append(j)
    # the original issue-cycle prefix: the distance ptxas proved sufficient where it relied on spacing
    # alone
    ostall = [c["stall"] for c in ctl]
    oprefix = [0, *itertools.accumulate(ostall)]
    # live-in cover: the first reader of an externally produced register carries the wait, so every
    # later reader of it follows that one
    last_writer, readers_since, live_in = {}, {}, {}
    for j in range(n):
        for reg in reads[j]:
            if reg in last_writer:
                raw[last_writer[reg]].append(j)
            else:
                live_in.setdefault(reg, j)
            if live_in.get(reg, j) != j:
                order_e[live_in[reg]].append(j)
        for reg in defs[j]:
            if reg in last_writer:
                order_e[last_writer[reg]].append(j)  # WAW
            for k in readers_since.get(reg, ()):  # WAR
                order_e[k].append(j)
        for reg in reads[j]:
            readers_since.setdefault(reg, []).append(j)
        for reg in defs[j]:
            readers_since[reg] = []
            last_writer[reg] = j
    # barrier cover: a scoreboard hazard is safe only behind a wait on the producer's barrier, and
    # ptxas may hang that wait on a non-reader, so the anchor is the first waiter after the arm. A wr
    # barrier covers reads of the defs; a rd barrier covers writes over the reads (an in-flight LDG
    # reads its address long after issue, so a 1-cycle WAR edge is not enough). A dependent no waiter
    # covers makes the region unschedulable. Only variable-latency rows keep their arms, so only their
    # barriers need cover edges.
    waits = [c["wait_mask"] for c in ctl]
    # Walk backwards once. A read barrier needs only the next overwrite,
    # even when hundreds of loads share the same address register.
    next_def, next_wait, users = {}, [None] * 6, collections.defaultdict(list)
    releases = [[] for _ in rows]
    for j in reversed(range(n)):
        for field, regs in (("wr_barrier", defs[j]), ("rd_barrier", reads[j])):
            bar = ctl[j][field]
            read_arm = field == "rd_barrier"
            first = next_wait[bar] if bar < 6 else None
            if first is not None and (lat[j] is None or search):
                order_e[j].append(first)
                if search:
                    delay = _READ_RELEASE if read_arm else _result_latency(rows[j][1], arch)
                    slow = MISS_CYCLES if not read_arm and root_of(rows[j][1]) in _MISS_ROOTS else delay
                    releases[j].append((first, delay, slow))
            if lat[j] is not None:
                continue
            for reg in regs:
                if read_arm:
                    k = next_def.get(reg)
                    hazards = () if k is None else (k,)
                else:
                    hazards = users[reg]
                for k in hazards:
                    if bar == 7:
                        if read_arm and is_mem[j]:
                            heavy_e[j].append((k, oprefix[k] - oprefix[j]))
                    elif waits[k] & (1 << bar):
                        pass
                    elif first is None:
                        return None
                    elif k > first:
                        order_e[first].append(k)
                    else:
                        heavy_e[j].append((k, oprefix[k] - oprefix[j]))
        for r in defs[j]:
            next_def[r], users[r] = j, []
        for r in reads[j]:
            users[r].append(j)
        for bar in range(6):
            if waits[j] & (1 << bar):
                next_wait[bar] = j
    succ = [set(raw[i] + order_e[i] + [k for k, _w in heavy_e[i]]) for i in range(n)]
    pred_cnt = collections.Counter(j for s in succ for j in s)
    # Which ready row goes next (the stalls below never rest on this): the one heading the longest
    # latency chain, where a variable-latency result counts its timing-law latency, so loads and their
    # address math go first and independent rows fill a load's shadow before its readers issue.
    back = [lat[i] if lat[i] is not None else _result_latency(rows[i][1], arch) for i in range(n)]

    def edge_gap(i, j):
        # the July edge value, then NVIDIA's contract first (raw_need) where the law carries it
        g = tlat[i]
        # cross-pipe hops can need more than the chain-measured class latency (LOP3 -> FMUL stale at
        # 4, exact at 5): pair_latency's mined per-pipe-pair floors, never tighter than ptxas emitted
        if g is not None:
            need = _analyze.pair_latency(opcode_of(rows[i][1]), opcode_of(rows[j][1]), arch)
            if need is not None:
                g = max(g, need)
            # wide destinations land their halves at different cycles (IMAD.WIDE lo at 3, hi at 5 on
            # sm_100a), so a reader of the hi half gets the measured hi threshold; an unmeasured hi
            # gives a hi-only reader +1, while a both-halves read is what the class latency measured
            dn, dw = rawd[i]
            if dn is not None and dw == 2 and dn + 1 in reads[j]:
                hl = _analyze.half_latency(opcode_of(rows[i][1]), opcode_of(rows[j][1]), "hi", arch)
                if hl is not None:
                    g = max(g, hl)
                elif dn not in reads[j]:
                    g += 1
        rn = raw_need(rows[i][1], rows[j][1], defs[i] & reads[j], arch, g)
        if rn is None:
            # no July value and no law row for this read: the producer's need for an unknown reader
            rn = dict(dlat[i], need=dlat[i]["value"], observed=None, table=None)
            del rn["value"]
        if needs is not None:
            needs.append(dict(rn, producer=i, consumer=j))
        return rn["need"]

    if search:
        sinks = [0] * n
        for reg in sink_reads:
            i = last_writer.get(reg)
            if i is not None and lat[i] is not None:
                sinks[i] = lat[i]  # final words and all outside edges are checked after the search
        graph = []
        for i in range(n):
            edges = {j: [1, 0, 0] for j in succ[i]}
            for j in set(raw[i]):
                if lat[i] is None and ctl[i]["wr_barrier"] == 7 and search.uniform_setup(rows[i][1]):
                    edges[j][0] = max(1, oprefix[j] - oprefix[i])
                elif lat[i] is None:
                    edges[j][1] = back[i]
                    edges[j][2] = MISS_CYCLES if root_of(rows[i][1]) in _MISS_ROOTS else back[i]
                else:
                    edges[j][0] = edge_gap(i, j)
            for j, gap in heavy_e[i]:
                edges[j][0] = max(edges[j][0], gap)
            for j, delay, slow in releases[i]:
                edges[j][1] = max(edges[j][1], delay)
                edges[j][2] = max(edges[j][2], slow)
            graph.append(dict(edges=[[j, *v] for j, v in edges.items()], sink=sinks[i],
                              latency=back[i], stall=ostall[i]))
        return search.order(rows, graph, defs, sink_flow)
    height = [0] * n
    for i in range(n - 1, -1, -1):  # every edge points forward in program order
        height[i] = max([back[i]] + [back[i] + height[j] for j in raw[i]]
                        + [1 + height[j] for j in order_e[i]] + [w + height[j] for j, w in heavy_e[i]])
    ready_at = [0] * n
    wanted_at = [0] * n  # ready_at, and a variable-latency producer's result back
    order, stalls, t = [], [], 0
    # Three-heap O(N log N) priority queue matching exact sort key:
    # (last is not None and max(ready_at[i], t) > last, max(wanted_at[i], ready_at[i], t), -height[i], i).
    # heap_ready_now holds nodes with eff_want <= t (and thus ready_at <= t <= last);
    # heap_waiting_want holds nodes with ready_at <= last and eff_want > t;
    # heap_by_ready holds nodes with ready_at > last.
    heap_ready_now: list[tuple[int, int]] = []
    heap_waiting_want: list[tuple[int, int, int]] = []
    heap_by_ready: list[tuple[int, int, int, int]] = []
    for i in range(n):
        if pred_cnt[i] == 0:
            heapq.heappush(heap_waiting_want, (0, -height[i], i))
    issue = {}
    while len(order) < n:
        # a row whose gap would pass MAX_STALL goes last, so the plan fails only where every row would
        last = issue[order[-1]] + MAX_STALL if order else None
        if last is None:
            while heap_by_ready:
                _, ew, nh, j = heapq.heappop(heap_by_ready)
                heapq.heappush(heap_waiting_want, (ew, nh, j))
        else:
            while heap_by_ready and heap_by_ready[0][0] <= last:
                _, ew, nh, j = heapq.heappop(heap_by_ready)
                heapq.heappush(heap_waiting_want, (ew, nh, j))
        while heap_waiting_want and heap_waiting_want[0][0] <= t:
            _, nh, j = heapq.heappop(heap_waiting_want)
            heapq.heappush(heap_ready_now, (nh, j))
        if heap_ready_now:
            _, i = heapq.heappop(heap_ready_now)
        elif heap_waiting_want:
            _, _, i = heapq.heappop(heap_waiting_want)
        else:
            _, _, _, i = heapq.heappop(heap_by_ready)
        start = max(ready_at[i], t)
        if order:
            gap = start - issue[order[-1]]
            if gap > MAX_STALL:
                return None
            stalls.append(max(ISSUE_GAP, gap))
            start = issue[order[-1]] + stalls[-1]
        issue[i] = start
        t = start + ISSUE_GAP
        order.append(i)
        for j in sorted(set(raw[i])):
            if lat[i] is None:
                ready_at[j] = max(ready_at[j], start + 1)  # waits do the blocking
                wanted_at[j] = max(wanted_at[j], start + back[i])
                continue
            ready_at[j] = max(ready_at[j], start + edge_gap(i, j))
        for j in set(order_e[i]):
            ready_at[j] = max(ready_at[j], start + 1)
        for j, w in heavy_e[i]:
            ready_at[j] = max(ready_at[j], start + w)
        for j in succ[i]:
            pred_cnt[j] -= 1
            if pred_cnt[j] == 0:
                ew = max(wanted_at[j], ready_at[j])
                heapq.heappush(heap_by_ready, (ready_at[j], ew, -height[j], j))
    # keep-adjacent clamp: where the new order keeps ptxas's exact producer -> consumer adjacency, never
    # stall below ptxas's original; an adjacent ptxas stall is pair-latency ground truth, and a bump only
    # adds distance
    for k in range(len(order) - 1):
        a, b = order[k], order[k + 1]
        if b == a + 1 and b in raw[a]:
            stalls[k] = max(stalls[k], ostall[a])
    # the final stall: every last writer of a sink-read register has its need elapsed by the region's
    # end (its epilogue readers' needs on a contract arch, else dependent_latency)
    last_issue = issue[order[-1]]
    need = max(ostall[order[-1]], ISSUE_GAP)
    writer_of = {reg: i for i in range(n) for reg in defs[i]}
    exact_sink = sink_flow is not None and _ts.has_contract(arch)
    for reg in sink_reads:
        w = writer_of.get(reg)
        if w is None or lat[w] is None:
            continue
        if exact_sink:
            for k_need in _sink_needs(rows[w][1], reg, sink_flow, rows, arch,
                                      _unknown_window(rows[w][1], arch, lat[w])):
                need = max(need, issue[w] + k_need - last_issue)
        else:
            need = max(need, issue[w] + lat[w] - last_issue)
    if need > MAX_STALL:
        return None
    stalls.append(need)
    return order, stalls


# Row kinds the optimizer's passes positively know: pair_defs_reads names every register they read and
# write (its width census against sass_rw), and they neither move control, change which
# threads run, nor change what a constant bank or a fixed special register holds. A run holding a row of
# any other kind keeps every name, and the plan counts it as "unknown row kind X", so an opcode this
# list misses costs a saving, never a wrong kernel.
_PLAIN_ROOTS = frozenset((
    # vector integer, logic and moves
    "IADD3", "IADD", "IMAD", "IABS", "IMNMX", "ISETP", "LOP3", "SHF", "LEA", "MOV", "PRMT", "SEL", "POPC",
    "FLO",
    "BREV", "BMSK", "SGXT", "PLOP3", "P2R", "R2P", "VIADD", "VIMNMX", "SHFL",
    # floating point
    "FADD", "FMUL", "FFMA", "FMNMX", "FSETP", "FSEL", "FCHK", "FRND", "MUFU", "F2F", "F2I", "I2F", "F2FP",
    "I2FP", "DADD", "DMUL", "DFMA", "DSETP", "HADD2", "HMUL2", "HFMA2", "HSETP2", "HMNMX2",
    # the uniform datapath
    "UMOV", "UIADD3", "UIMAD", "ULOP3", "USHF", "ULEA", "UISETP", "USEL", "UPRMT", "UPLOP3", "UFLO",
    "UPOPC", "UBREV", "USGXT", "UBMSK", "LDCU", "ULDC", "S2UR", "R2UR",
    # special registers into vector registers, and loads and stores (their registers only)
    "S2R", "CS2R", "LDG", "LDS", "LDL", "LDC", "STG", "STS", "STL", "NOP",
))


def _unknown_kind(rows):
    """The root of the first of ``rows`` whose kind is not in _PLAIN_ROOTS, or None."""
    return next((k for k in (root_of(_analyze.strip_pred(_body(r[1]))) for r in rows)
                 if k not in _PLAIN_ROOTS), None)


def rename_region(rows, epi_reads, pool):
    """Lifetime-aware rename of pair-ALU defs (DADD/DMUL/DFMA) into fresh pairs from ``pool``. A def the
    epilogue or a scaffold row reads keeps its register (scaffold words are kept verbatim), and a
    scaffold def invalidates a live rename of its register. Returns [(new_disasm | None, row)], or
    None on an odd pair base. Rows of a kind outside _PLAIN_ROOTS keep every name."""
    if _unknown_kind(rows) is not None:
        return [(None, row) for row in rows]
    n = len(rows)
    dests, scaffold_defs = [], []
    no_rename = set(epi_reads)
    # a register the region reads before writing it may come back around a loop to the region's top, so
    # none of its defs is renamed: renaming the last would hand the next iteration the old value
    written = set()
    for _idx, disasm, _enc in rows:
        d, r = pair_defs_reads(_body(disasm))
        no_rename |= r - written
        written |= d
    for _idx, disasm, _enc in rows:
        body = _body(disasm)
        # DADD RZ, R6, R8 writes nothing: a scaffold row that reads R6
        if root_of(body) not in PAIR_ALU or not _REG.fullmatch(_split_dest(body)[1].strip(" ,")):
            dests.append(None)
            d, r = pair_defs_reads(body)
            scaffold_defs.append(d)
            no_rename |= r | {x - 1 for x in r}  # cover the pair base of a read
            # a scaffold row that may write only part of a pair keeps the pair unrenamed: one writing one half
            # (IMAD.MOV.U32 R6, RZ, RZ, RZ), a load a predicate operand may skip (LDG.E.64 R6, ..., !PT), or a
            # narrowing F2F.F32.F64 R6, which pair_defs_reads reports as R6:R7. Only a row _dest_block vouches
            # for surely writes the whole pair, so the rest leave part of the old value live where it was
            full = _dest_block(body) is not None
            no_rename |= {y for x in d if x < UR_BASE and (not full or x ^ 1 not in d) for y in (x, x ^ 1)}
            continue
        scaffold_defs.append(set())
        toks = [int(t) for t in _REG.findall(body)]
        if any(t % 2 for t in toks):
            return None
        dests.append(toks[0])
    # the last row up to the next redefinition that reads a def (its lifetime); the redefinition itself
    # may read it (DMUL R6, ... then DFMA R6, R6, ...)
    last_reader = list(range(n))
    last = {}
    for pos in reversed(range(n)):
        d = dests[pos]
        if d is not None:
            last_reader[pos] = last.pop(d, pos)
        for t in _REG.findall(rows[pos][1])[1:]:
            last.setdefault(int(t), pos)
    cur, out, free, in_use = {}, [], list(pool), {}
    for pos, row in enumerate(rows):
        d = dests[pos]
        if d is None:
            for dreg in scaffold_defs[pos]:
                cur.pop(dreg, None)
            out.append((None, row))
            continue
        for p, rel in list(in_use.items()):
            if rel < pos:
                free.append(p)
                del in_use[p]
        disasm = _body(row[1]).replace(".reuse", "")
        dest = _REG.search(disasm)
        # sources read the current renames; then the destination takes a fresh pair
        srcs = _REG.sub(lambda m: "R%d" % cur.get(int(m.group(1)), int(m.group(1))),
                        disasm[dest.end():])
        if d not in no_rename and d + 1 not in no_rename and free:
            nd = free.pop(0)
            in_use[nd] = last_reader[pos]
            cur[d] = nd
        else:
            nd = d
            cur.pop(d, None)
        out.append((disasm[:dest.start()] + "R%d" % nd + srcs, row))
    return out


def _n_renamed(renamed) -> int:
    return sum(nd is not None and nd != _body(row[1]).replace(".reuse", "") for nd, row in renamed)


def _rename_or_refuse(rows, epi_reads, pool, no_room=""):
    """``rename_region`` over ``pool``. An empty pool refuses only a region that would rename a def
    given room: a def read outside the region keeps its register, and the USETMAXREG pool is
    often empty."""
    if not pool:
        want = rename_region(rows, epi_reads, list(range(0x400, 0x400 + 2 * len(rows), 2)))
        if want is None or _n_renamed(want):
            raise ValueError("no free registers below the regcount ceiling" + no_room)
    renamed = rename_region(rows, epi_reads, pool)
    if renamed is None:
        raise ValueError("odd 64-bit pair base in region")
    return renamed


RESERVED_TOP_REGS = 2  # measured law: usable registers are R0..R(N-3) at declared N


def last_legal_pair(declared: int) -> int:
    """The highest even pair base writable at a declared regcount."""
    return (declared - 2 - RESERVED_TOP_REGS) & ~1


def open_pool(rows, declared: int, floor: Optional[int] = None):
    """Even pair bases free for renaming: above every register a row touches, operand widths included
    (rename_region never checks liveness), up to the ceiling for ``declared``. ``floor``, the
    kernel's declared count, opens the pool there when the ceiling leaves room, covering what the
    text model misses (an HGMMA accumulator block)."""
    used = {int(r) for _idx, disasm, _enc in rows for r in _REG.findall(disasm)}
    for _idx, disasm, _enc in rows:
        d, r = pair_defs_reads(disasm)
        used |= {x for x in d | r if x < UR_BASE}
    lo = (max(used, default=0) + 2) & ~1
    top = last_legal_pair(declared)
    if floor is not None and max(lo, (floor + 1) & ~1) <= top:
        lo = max(lo, (floor + 1) & ~1)
    return list(range(lo, top + 1, 2))


def same_waves_regcount(cubin: bytes, kernel: Optional[str] = None) -> int:
    """The default register budget: the most registers ``kernel`` may declare with its warps per SM
    unchanged, so its blocks per SM stay the same for any block size (registers come per warp in
    256-register granules, and the SM's warp slots cap a small count anyway)."""
    from kerneltools.sassedit import regbudget as _rb
    declared = declared_regcount(cubin, kernel)
    if declared < 1:
        raise ValueError("%s declares no registers" % (kernel or "the kernel"))
    sm = _rb._sm(cubin)
    warps = _rb.occupancy(declared, sm)["warps_per_sm"]
    top = declared
    while top < 255 and _rb.occupancy(top + 1, sm)["warps_per_sm"] == warps:
        top += 1
    return top


# roots whose one destination is the register block pair_defs_reads names at the first operand, so a later
# def of the same block overwrites the whole value (no carry or high-half form: _dest_block)
_LOAD_ROOTS = ("LDG", "LDS", "LDL", "LDC")
RENAME_ROOTS = PAIR_ALU + ("FADD", "FMUL", "FFMA", "FMNMX", "IADD3", "IADD", "IMAD", "IABS", "IMNMX", "LOP3",
                           "SHF", "LEA", "MOV", "PRMT", "MUFU", "HADD2", "HMUL2", "HFMA2") + _LOAD_ROOTS


# the load modifiers under which a load writes its whole destination whenever it runs; any other (a mask
# such as ENL2, a predicate operand) may leave part of it as it was
_FULL_LOAD_PARTS = {"E", "U", "32", "64", "128", "U8", "S8", "U16", "S16", "CONSTANT", "STRONG", "GPU",
                    "SYS", "CTA", "SM", "EF", "EL", "LU", "NA", "LTC64B", "LTC128B", "LTC256B"}


def _dest_block(text: str, defs=None):
    """``(base, width)`` of a row's one destination when a rename may move it, else None: a RENAME_ROOTS
    row whose defs are exactly an aligned block of 1, 2 or 4 registers named by its first operand, and
    which writes all of it whenever it runs (so it may also end another value's life)."""
    body = _body(text)
    op = opcode_of(body)
    parts = op.split(".")
    if parts[0] not in RENAME_ROOTS or "X" in parts[1:] or "HI" in parts[1:]:
        return None
    ops = [t.strip() for t in body[len(op):].split(",")]
    if parts[0] in _LOAD_ROOTS and (
            not set(parts[1:]) <= _FULL_LOAD_PARTS or any(t != "PT" and _PRED_TOK.match(t) for t in ops)):
        return None  # LDG.E R4, desc[UR4][R20.64], !PT leaves R4 as it was
    if parts[0] == "MOV" and len(ops) > 2 and ops[2] != "0xf":
        return None  # a lane mask
    m = _re.fullmatch(r"R(\d+)", ops[0])
    if not m:
        return None
    base = int(m.group(1))
    if defs is None:
        defs = pair_defs_reads(body)[0]
    width = len(defs)
    if width not in (1, 2, 4) or base % width or defs != set(range(base, base + width)):
        return None
    return base, width


def _rename_text(text: str, sources: dict, dest: Optional[int] = None) -> str:
    """``text`` with its source registers renamed by ``sources`` and, given ``dest``, its first operand
    (the destination) starting at R<dest>; reuse hints dropped (a reorder dirties the operand latches)."""
    op, head, rest = _split_dest(_body(text).replace(".reuse", ""))
    if head and dest is not None:
        head = _REG.sub("R%d" % dest, head, count=1)
    rest = _REG.sub(lambda m: "R%d" % sources.get(int(m.group(1)), int(m.group(1))), rest)
    return op + head + rest


def _split_dest(body: str):
    """``(opcode, destination operand with its comma, sources)`` of a row's body; the destination is
    "" when the row has none."""
    op = opcode_of(body)
    rest = body[len(op):]
    if _analyze.dest_and_reads(body)[0] is None:
        return op, "", rest
    head, _sep, rest = rest.partition(",")
    return op, head + ",", rest


def rename_intermediate(rows, free):
    """Give each intermediate value of a straight-line run its own registers while it lives: ``(rows,
    number renamed)``. An intermediate value is one a later def of the same block, inside the run,
    overwrites, so no row outside the run (nor the run's own top, when a loop comes back to it) ever
    reads it. It moves to the lowest free aligned block of ``free`` (registers no row of the kernel
    names, inside the budget), and its readers up to that overwrite read it there. Every row is checked
    closed-loop: the registers it reads and writes must be the old ones under the renames live at that
    row, or the run keeps every name, as it does when a row's kind is outside _PLAIN_ROOTS."""
    if _unknown_kind(rows) is not None:
        return list(rows), 0
    n = len(rows)
    blocks = [_dest_block(r[1]) for r in rows]
    defs = [pair_defs_reads(r[1])[0] for r in rows]
    killer = [None] * n
    next_def = {}
    for i in reversed(range(n)):
        blk = blocks[i]
        if blk is not None:
            span = range(blk[0], blk[0] + blk[1])
            j = min((next_def[r] for r in span if r in next_def), default=None)
            if j is not None and blocks[j] == blk:
                killer[i] = j
        for reg in defs[i]:
            next_def[reg] = i
    free = sorted(set(free))
    pool, taken, ends = set(free), set(), collections.defaultdict(list)
    live = {}  # old register -> its renamed register, while the value lives
    out, maps, n_renamed = [], [], 0
    for i, (idx, text, enc) in enumerate(rows):
        reads_map = dict(live)
        dest = None
        if killer[i] is not None:
            width = blocks[i][1]
            dest = next((b for b in free if b % width == 0
                         and all(b + k in pool and b + k not in taken for k in range(width))), None)
        for old in defs[i]:
            live.pop(old, None)  # the row writes its destination's old name, or the new one below
        def_map = {}
        if dest is not None:
            def_map = {blocks[i][0] + k: dest + k for k in range(blocks[i][1])}
            live.update(def_map)
            taken.update(def_map.values())
            ends[killer[i]].append(def_map)
            n_renamed += 1
        new_text = _rename_text(text, reads_map, dest) if reads_map or dest is not None else text
        out.append((idx, new_text, enc))
        maps.append((reads_map, def_map))
        for gone in ends.pop(i, ()):  # the overwrite read the value last: its registers are free again
            taken.difference_update(gone.values())
    if not n_renamed:
        return list(rows), 0
    for (_idx, old, _e), (_i2, new, _e2), (reads_map, def_map) in zip(rows, out, maps):
        d0, r0 = pair_defs_reads(old)
        d1, r1 = pair_defs_reads(new)
        if d1 != {def_map.get(x, x) for x in d0} or r1 != {reads_map.get(x, x) for x in r0}:
            return list(rows), 0
        # each source operand of several registers still reads one aligned block, its words in order:
        # single values renamed one by one may put R4.64's halves at R40 and R43, or at R41:R42 (a
        # destination moves as one aligned block, so it needs no check)
        op, head, srcs = _split_dest(_body(old))
        for h in {int(t) for t in _REG.findall(srcs)}:
            width = _source_width(op, head, srcs, h)
            base = reads_map.get(h, h)
            if width > 1 and (base % (4 if width > 2 else width)
                              or any(reads_map.get(h + k, h + k) != base + k for k in range(width))):
                return list(rows), 0
    return out, n_renamed


def _source_width(op: str, head: str, srcs: str, reg: int) -> int:
    """How many registers the source operands that name R<reg> span from it, given a row's
    ``_split_dest``: R4 in ``LDG.E R8, desc[UR4][R4.64]`` spans 2."""
    probe = _REG.sub(lambda m: "R%d" % _PROBE_REG if int(m.group(1)) == reg else m.group(0), srcs)
    return len({x for x in pair_defs_reads(op + head + probe)[1] if _PROBE_REG <= x < _PROBE_REG + 8})


_PROBE_REG = 1024  # an aligned register no kernel names


def _kernel_symbols(data, sections, table_name, kernels):
    """Read one symbol table once for all selected kernels. Mercury has its own indices."""
    table = next((s for s in sections if s.name == table_name), None)
    if table is None:
        return {}
    off, size, stride = table.offset, table.size, table.entsize
    if stride < 24 or size % stride or off + size > len(data) or table.link >= len(sections):
        raise ValueError(f"malformed {table_name}")
    strings = sections[table.link]
    so, sn = strings.offset, strings.size
    if so + sn > len(data):
        raise ValueError(f"malformed string table for {table_name}")
    names = bytes(data[so:so + sn])
    wanted = {k.encode(): k for k in kernels}
    found = {}
    for idx, pos in enumerate(range(off, off + size, stride)):
        name = struct.unpack_from("<I", data, pos)[0]
        end = names.find(b"\0", name)
        if name >= len(names) or end < 0:
            raise ValueError(f"malformed symbol name in {table_name}")
        kernel = wanted.get(names[name:end])
        if kernel is not None:
            if kernel in found:
                raise ValueError(f"ambiguous kernel {kernel!r} in {table_name}")
            found[kernel] = idx
    return found


def _regcount_offsets(data, name, off, size):
    if off + size > len(data):
        raise ValueError(f"truncated {name}")
    pos, end = off, off + size
    while pos < end:
        if pos + 4 > end:
            raise ValueError(f"truncated attribute in {name}")
        fmt, attr, val = struct.unpack_from("<BBH", data, pos)
        if fmt not in (1, 2, 3, 4):
            raise ValueError(f"unknown attribute format {fmt} in {name}")
        payload = val if fmt == 4 else 0
        if pos + 4 + payload > end:
            raise ValueError(f"truncated attribute payload in {name}")
        if fmt == 4 and attr == 0x2F:
            if val != 8:
                raise ValueError(f"malformed EIATTR_REGCOUNT in {name}")
            yield pos + 8, struct.unpack_from("<I", data, pos + 4)[0]
        pos += 4 + payload


def _kernel_regcount_records(data, sections, kernels, mercury):
    """Yield offset, section and owner of each matching EIATTR_REGCOUNT.

    A named section identifies its owner directly. Global records use the index
    in the corresponding symbol table. Passing None selects all records as a
    single group, including records without a matching text section.
    """
    for s in sections:
        name = s.name or ""
        by_index = None
        owner = None
        if name == ".nv.info" or (mercury and name == ".nv.merc.nv.info"):
            if kernels is not None:
                table = ".symtab" if name == ".nv.info" else ".nv.merc.symtab"
                found = _kernel_symbols(data, sections, table, kernels)
                if name == ".nv.info" and len(found) != len(kernels):
                    missing = next(k for k in kernels if k not in found)
                    raise ValueError(f"no symbol for kernel {missing!r} in {table}")
                if not found:
                    continue  # The optional Mercury copy has none of these kernels.
                by_index = {idx: k for k, idx in found.items()}
        elif name.startswith(".nv.info."):
            if kernels is not None:
                owner = name[9:]
                if owner not in kernels:
                    continue
        else:
            continue
        for offset, idx in _regcount_offsets(data, name, s.offset, s.size):
            if by_index is not None:
                owner = by_index.get(idx)
                if owner is None:
                    continue
            yield offset, name, owner


def _kernel_text_headers(sections, kernels):
    return [(s.header + 44, s.name[6:] if kernels is not None else None) for s in sections
            if (s.name or "").startswith(".text.") and (kernels is None or s.name[6:] in kernels)]


def _set_regcount_bytes_py(cubin: bytes, regcount: int, kernel: Optional[str] = None) -> bytes:
    d = bytearray(cubin)
    sections = elf_sections(d)
    kernels = None if kernel is None else {kernel}
    headers = _kernel_text_headers(sections, kernels)
    for info_off, _owner in headers:
        info = struct.unpack_from("<I", d, info_off)[0]
        if info >> 24:
            struct.pack_into("<I", d, info_off, (info & 0x00FFFFFF) | (regcount << 24))
    n_eiattr = 0
    for count_off, name, _owner in _kernel_regcount_records(d, sections, kernels, mercury=True):
        struct.pack_into("<I", d, count_off, regcount)
        n_eiattr += name != ".nv.merc.nv.info"
    if not headers:
        raise ValueError("no matching .text.* section")
    if n_eiattr == 0:
        raise ValueError("no matching EIATTR_REGCOUNT record found in .nv.info*")
    return bytes(d)


def set_regcount_bytes(cubin: bytes, regcount: int, kernel: Optional[str] = None) -> bytes:
    """Set the register count of ``kernel``'s metadata (every kernel's with None). Global EIATTR records
    carry a symbol index, Mercury records their own symbol table: updating a sibling's record could
    lower its allocation (CUDA error 715). sh_info's high byte changes only where the input uses it."""
    if isinstance(regcount, bool) or not isinstance(regcount, int) or not 1 <= regcount <= 255:
        raise ValueError("register count must be an integer in 1..255")
    from rsi_core import cudaparsers_native as _cn
    from rsi_core.distribution import advanced_refusal
    from rsi_core.edit_suspension import cubin_sm
    # A native refusal normally retries in Python. Apply the same rule to both paths.
    if why := advanced_refusal(cubin_sm(cubin)):
        raise ValueError(why)
    return _cn.choose(
        "set_regcount_mem",
        lambda: _cn.set_regcount_mem(cubin, regcount, kernel),
        lambda: _set_regcount_bytes_py(cubin, regcount, kernel),
    )


def _declared_regcounts(cubin, kernels):
    """Take the largest driver record for each requested kernel, or its legacy header if absent."""
    sections = elf_sections(cubin)
    headers = _kernel_text_headers(sections, kernels)
    if not headers or (kernels is not None and {owner for _, owner in headers} != kernels):
        raise ValueError("no matching .text.* section")
    counts = {}
    for off, _section, owner in _kernel_regcount_records(cubin, sections, kernels, mercury=False):
        value = struct.unpack_from("<I", cubin, off)[0]
        counts[owner] = max(value, counts.get(owner, 0))
    legacy = {}
    for off, owner in headers:
        if owner not in counts:
            value = struct.unpack_from("<I", cubin, off)[0] >> 24
            legacy[owner] = max(value, legacy.get(owner, 0))
    counts.update(legacy)
    return counts


def declared_regcount(cubin: bytes, kernel: Optional[str] = None) -> int:
    """The driver's register count. With no kernel, take the maximum across the cubin."""
    return _declared_regcounts(cubin, None if kernel is None else {kernel})[kernel]


def rows_from_sass(sass_text: str, cubin: bytes, kernel: Optional[str]):
    """``(slot, text, encoding)`` per row of an ``nvdisasm -c`` listing, labels resolved to absolute
    pcs: left as labels, every branch was an unresolved transfer to the scheduler and no target a
    leader."""
    sass_text = _sass_text.resolve_labels(sass_text)
    return [(idx, line.split("*/", 1)[-1].split(";")[0].strip(), enc)
            for idx, line, enc in _cost.listing_rows(sass_text, cubin, kernel)]


_BRANCH_TGT = _re.compile(r"\b0x([0-9a-fA-F]+)\s*$")
# sources whose target row is a block leader: direct branches and BSSY (its reconvergence point).
# BRX targets bail their regions, and the record's CFG walk fails closed on them.
_BRANCH_SRC = ("BRA", "BRX", "BRXU", "JMP", "JMX", "BSSY")


def _kernel_leaders(all_rows):
    """Positions of incoming branch and reconvergence targets. A region never contains one past its
    first row: control entering mid-region would run a reordered suffix whose prefix it skipped."""
    addr_to_pos = {r[0] * INSTR_BYTES: p for p, r in enumerate(all_rows)}
    targets = set()
    for _idx, disasm, _enc in all_rows:
        body = _body(disasm)
        # every PC-relative target the scheduler's CFG follows (a CALL.REL's callee, a
        # WARPSYNC.COLLECTIVE label); the guard is stripped below so a predicated branch counts too
        m = _sass_text.PCREL_RE.match(body)
        if m:
            with contextlib.suppress(ValueError):
                targets.add(int(m.group("target"), 0))
        body = _re.sub(r"^@!?U?P[T0-9]+\s+", "", body)
        m = _BRANCH_TGT.search(body) if root_of(body) in _BRANCH_SRC else None
        if m:
            targets.add(int(m.group(1), 16))
    return {addr_to_pos[t] for t in targets if t in addr_to_pos}


def _body_len(rows) -> int:
    """Rows through the last self-branch (`BRA` to itself) when only NOPs follow: that suffix is nvcc's
    section padding. Anything else after it may be reachable."""
    for p in range(len(rows) - 1, -1, -1):
        idx, disasm, _enc = rows[p]
        body = _body(disasm)
        if root_of(body) == "BRA":
            m = _BRANCH_TGT.search(body)
            if m and int(m.group(1), 16) == idx * INSTR_BYTES:
                return p + 1 if all(root_of(r[1]) == "NOP" for r in rows[p + 1:]) else len(rows)
    return len(rows)


def _listed_rows(cubin: bytes, kernel: Optional[str]) -> tuple:
    """``({position: why it keeps its slot}, why every row does or None)`` for the rows the kernel's
    ``.nv.info`` tables of code offsets list, jump-table targets included. A reschedule writes words
    in place (patch_words), which moves no table entry, so these rows keep their slots. Under a
    table no edit can rewrite (or a .nv.info that cannot be read) every row keeps its slot, which
    still allows a control-only refill. Bytes that are no cubin list nothing here; patch_words
    still judges whatever is written (rsi_core.nvinfo_tables)."""
    from rsi_core import nvinfo_tables as _tables
    try:
        funcs = _tables.functions(cubin)
        name = _cubin.CubinText(cubin).kernel_name(kernel)
        code, info = funcs[name]
    except (ValueError, KeyError, IndexError):
        return {}, None
    try:
        recs = _tables.records(info)
        tabs = _tables.tables(recs)
        hidden = _tables.unreadable(recs)
        why_all = ("its .nv.info holds %s, which may list code offsets that no edit can rewrite"
                   % _tables.name(hidden[0].attr)) if hidden else None
    except ValueError as exc:
        tabs, why_all = {}, "its .nv.info cannot be read (%s)" % exc
    if why_all:
        return {i: why_all for i in range(len(code) // INSTR_BYTES)}, why_all
    return {e.offset // INSTR_BYTES: "listed in " + _tables.name(abs(attr))
            for attr, entries in tabs.items() for e in entries}, None


def _bail_kind(reason: str) -> str:
    """region_bail_reason's answer as a short label for a person: the opcode root of an unschedulable
    op, else the words before the explanation in brackets."""
    words = reason.split("] ", 1)[-1]
    if words.startswith("unschedulable op "):
        return words.split()[2]
    return words.split(" (", 1)[0].split(" with ", 1)[0]


def _schedulable_runs(rows, arch: str, min_len: int, leaders=frozenset(), pinned=frozenset(),
                      blockers=None, search=None):
    """Maximal runs of at least ``min_len`` schedulable rows in the body, broken at ``leaders`` and at
    ``pinned`` rows (which a table lists). NOP-only runs never count (E4-6). ``blockers``, a Counter,
    gets a _bail_kind for every row that ends a run."""
    runs, start = [], 0
    rows = rows[:_body_len(rows)]
    for pos in range(len(rows) + 1):
        if pos < len(rows) and pos in leaders and pos > start:
            if pos - start >= min_len:
                runs.append((start, pos - 1))
            start = pos
        bad = pos == len(rows) or pos in pinned or region_bail_reason(rows[pos:pos + 1], arch)
        if (bad and search and pos < len(rows) and pos not in pinned
                and (search.launch(rows[pos][1]) or search.uniform_setup(rows[pos][1]))):
            # Keep each asynchronous launch ordered against every memory operation.
            # Only register work can cross one. Never admit a scheduler fence.
            fence = _sched.record_fence_test()
            if fence and not fence(rows[pos][1], int.from_bytes(rows[pos][2][8:], "little")):
                bad = None
        if bad:
            if blockers is not None and pos < len(rows):
                blockers["listed in a code-offset table" if pos in pinned else _bail_kind(bad)] += 1
            if pos - start >= min_len:
                runs.append((start, pos - 1))
            start = pos + 1
    return [(lo, hi) for lo, hi in runs if not all(root_of(r[1]) == "NOP" for r in rows[lo:hi + 1])]


def _region_candidates(rows, arch: str, min_len: int = 8, cap: int = 8, leaders=frozenset(),
                       pinned=frozenset()):
    """_schedulable_runs of at least ``min_len``, plus variants trimmed of edge stores (memory-order
    constraints, no reorder benefit); longest first, capped."""
    cands = []
    for lo, hi in _schedulable_runs(rows, arch, min_len, leaders, pinned):
        cands.append((lo, hi))
        lo2, hi2 = lo, hi
        while lo2 <= hi2 and root_of(rows[lo2][1]) in _STORE_BASES:
            lo2 += 1
        while hi2 >= lo2 and root_of(rows[hi2][1]) in _STORE_BASES:
            hi2 -= 1
        if (lo2, hi2) != (lo, hi) and hi2 - lo2 + 1 >= min_len:
            cands.append((lo2, hi2))
    cands.sort(key=lambda r: r[1] - r[0], reverse=True)
    return cands[:cap]


def _epi_reads_for(all_rows, lo: int, hi: int):
    """Registers any row outside [lo, hi] reads (loop-carried accumulators included), pair-smeared."""
    epi = set().union(*(pair_defs_reads(r[1])[1] for r in all_rows[:lo] + all_rows[hi + 1:]))
    return epi | {x + 1 for x in epi} | {x - 1 for x in epi}


def _ranked_regions(all_rows, cands, arch: str, pool=None):
    """Candidates ranked by model gain, best first, evaluated in the requested mode: renamed when a
    ``pool`` is given (reorder-only mis-ranks rename runs). When nothing schedules, [cands[0]], so the
    caller's infeasibility error still fires."""
    ranked = []
    for order_i, (lo, hi) in enumerate(cands):
        rows = all_rows[lo:hi + 1]
        epi = _epi_reads_for(all_rows, lo, hi)
        if pool:
            renamed = rename_region(rows, epi, list(pool))
            if renamed is not None:
                rows = [(row[0], nd if nd is not None else row[1], row[2]) for nd, row in renamed]
        sched = list_schedule(rows, arch, sink_reads=frozenset(epi), sink_flow=(all_rows, lo, hi))
        if sched is None:
            continue
        _order, stalls = sched
        static_before = sum(_cubin.decode_control(e)["stall"] for _i, _d, e in rows)
        ranked.append((static_before - sum(stalls), -order_i, (lo, hi)))
    ranked.sort(reverse=True)
    return [r[2] for r in ranked] or [cands[0]]


_MASK64 = (1 << 64) - 1
_REUSE_BITS = _ctrl.field_mask("reuse", hi=True)


def _emit_engine_plan(cubin, all_rows, regions, new_order, plan, kernel, arch, mode=None, extra=None,
                      ptxas_findings=(), ptxas_records=()):
    """Emit a scheduler-of-record plan for ``regions`` (_Region, in kernel order) reordered as
    ``new_order``: every slot's control word from the engine, bodies from the (possibly renamed) row
    that lands there; every changed slot is patched, outside the regions too. verify_emitted, under the
    plan's own preset ``mode``, is a redundant assertion that raises if it flags anything but
    ``ptxas_findings``, the findings a whole-kernel plan found NVIDIA's own schedule already had; those and
    ``ptxas_records``, the scoreboard records _move_runs found it already had on these same words, are
    counted and listed in the report's verification. ``extra`` joins
    the report."""
    lo, hi = regions[0].lo, regions[-1].hi
    in_region = {p for r in regions for p in range(r.lo, r.hi + 1)}
    out_bytes, regcount_out = cubin, None
    if any(r.n_renamed for r in regions):
        # only the registers the renames took: the declared count already covers the kernel's own, and
        # pair_defs_reads over-claims some of those (the address pair of a .128 load counts as four)
        def touched(some):
            return {x for row in some for x in set().union(*pair_defs_reads(row[1])) if x < UR_BASE}
        taken = touched(row for r in regions for row in r.rows) - touched(all_rows)
        regcount_out = max(declared_regcount(cubin, kernel), max(taken, default=0) + 1 + RESERVED_TOP_REGS)
        out_bytes = set_regcount_bytes(cubin, regcount_out, kernel)
    rows = list(all_rows)  # original row index -> (renamed) row
    for r in regions:
        rows[r.lo:r.hi + 1] = r.rows
    patches, final_texts, final_encs, intended = {}, [], [], []
    for p, j in enumerate(new_order):
        enc = rows[j][2][:8] + (plan["his"][p] & _MASK64).to_bytes(8, "little")
        final_texts.append(rows[j][1])
        final_encs.append(enc)
        if enc != all_rows[p][2]:
            patches[all_rows[p][0]] = enc
        if p in in_region or mode == _sched.HARDWARE_MODE:
            intended.append((all_rows[p][0], rows[j][1]))
    moved = {all_rows[p][0]: all_rows[j][0] for p, j in enumerate(new_order) if p != j}
    new = None
    if mode == _sched.HARDWARE_MODE:
        # The writer can clear stale reuse hints. Both checks must judge the words it returned.
        new = _cubin.patch_words(out_bytes, kernel, patches, rows=moved)
        if new == cubin:
            return cubin, _unchanged(lo, hi, "the hardware schedule left the kernel unchanged", **(extra or {}))
        text = _cubin.CubinText(new)
        kernel = text.kernel_name(kernel)
        final_encs = [enc for _, _, enc in text.instructions(kernel)]
    # the input kernel's own words vouch for the TRY_ALLOC drain windows they hold unchanged
    ref_words = [int.from_bytes(r[2][:16], "little") for r in all_rows]
    judged_encs, verification = plan.get("judged") or (None, None)
    if judged_encs != final_encs:       # rust_refill.py brings the answer of this check on these very words
        verification = _sched.verify_emitted(
            final_texts, final_encs, [r[0] * INSTR_BYTES for r in all_rows], arch,
            mode or _sched.DEFAULT_SCHED_MODE,
            reference=([r[1] for r in all_rows],
                       [int.from_bytes(r[2][8:16], "little") for r in all_rows],
                       [r[0] * INSTR_BYTES for r in all_rows]),
            reference_words=ref_words)
    left, yours = collections.Counter(ptxas_findings), []
    for h in verification.get("hazards") or ():  # counted: a second copy of NVIDIA's finding is ours
        if left[h] > 0:
            left[h] -= 1
        else:
            yours.append(h)
    if verification["status"] != "clean" and (verification["status"] != "hazards" or yours):
        # the engine flagged its own fill, or the assertion itself broke: never return bytes not
        # re-checked
        first = (yours or [verification.get("notice", "?")])[0]
        if mode == _sched.HARDWARE_MODE:
            raise _common.refusal("sched", f"hardware floor check failed on {arch}: {first}")
        raise RuntimeError(
            "scheduler-of-record post-emission verification did not come "
            "back clean (%s: %s) — engine self-inconsistency, refusing to "
            "return bytes" % (verification["status"], first))
    if ptxas_findings or ptxas_records:
        # every finding is one the input already had, where no moved run lies: the edit adds none
        verification = {"status": "clean", "schedule": "verified", "engine": verification.get("engine"),
                        "n": len(final_texts), "ptxas_findings": len(ptxas_findings) + len(ptxas_records),
                        "ptxas_hazards": list(ptxas_findings) + list(ptxas_records)}
    report = {"region": (lo, hi), "n_region": len(in_region),
              "n_moved": sum(new_order[p] != p for p in in_region),
              "n_renamed": sum(r.n_renamed for r in regions),
              "model_makespan": sum(plan["stalls"][p] for p in in_region),
              "static_stall_sum_before": sum(r.static_before for r in regions),
              "stall_cycle_delta": plan["cycle_delta"],
              "regcount": regcount_out, "intended": intended,
              # for each slot from the first region's lo to the last one's hi, the row that lands there
              "order": [new_order[p] for p in range(lo, hi + 1)],
              "n_patched": len(patches), "applied": True,
              "verification": verification,
              "sched": {"engine": plan["engine"], "tier": plan["tier"],
                        "notes": plan.get("notes", [])},
              **(extra or {})}
    if new is None:
        return _cubin.patch_words(out_bytes, kernel, patches, rows=moved), report
    # A clean engine check never makes a hardware schedule verified.
    words = [int.from_bytes(enc, "little") for enc in final_encs]
    bars = _sched.verify_written(final_texts, words, [r[0] * INSTR_BYTES for r in all_rows], arch, mode)
    if isinstance(bars, str) or bars:
        why = bars if isinstance(bars, str) else _record_text(bars[0])
        raise _common.refusal("sched", f"hardware scoreboard check failed on {arch}: {why}")
    verification["schedule"] = "below_contract"
    _session.note("sched_hardware", [dict(fact, kernel=kernel) for fact in plan["hardware"]])
    label = {
        "kind": "below_contract", "guaranteed": False, "kernel": kernel,
        "mode": mode, "law_digest": plan["law_digest"], "scope": "whole-kernel"}
    if arch in ("sm_100a", "sm_103a"):
        label["reason"] = f"Individual reads are not listed because {arch} has no position census yet."
        report["summary"] = label["reason"]
    _session.note_append("sched_below_contract", label)
    return new, report


def _unchanged(lo, hi, reason, *, makespan=None, before=None, **extra):
    """The report of a plan that leaves the cubin as it was (``applied`` False)."""
    return {"region": (lo, hi), "n_region": hi - lo + 1,
            "n_moved": 0, "n_renamed": 0, "model_makespan": makespan,
            "static_stall_sum_before": before, "regcount": None, "intended": [], "applied": False,
            **extra, "reason": reason}


def report_counts(report: dict) -> dict:
    """The report's region and counts, in the order the MCP reply and ``reschedule --json`` print."""
    return {"region": list(report["region"]), "n_region": report["n_region"],
            "n_moved": report["n_moved"], "n_renamed": report["n_renamed"],
            "model_makespan": report["model_makespan"],
            "static_stall_sum_before": report["static_stall_sum_before"], "regcount": report["regcount"],
            **{k: report[k] for k in ("summary", "reason", "warnings") if k in report}}


def plan_lines(report: dict) -> list:
    """The report's ``plan`` (the register budget, and for a whole-kernel plan its runs, regions, why
    runs kept their order, what ends runs and predicted cycles) as lines for a terminal."""
    plan, lines = report.get("plan") or {}, []
    if "runs" in plan:
        lines.append("whole kernel: %d schedulable runs, %d reordered%s" % (
            plan["runs"], len(plan.get("regions") or ()), "".join(
                "; %s %d" % kv for kv in sorted((plan.get("skipped") or {}).items()))))
    if plan.get("kept_in_place"):
        lines.append("runs kept in place to keep NVIDIA's words around them: " + ", ".join(
            "%s %d" % kv for kv in sorted(plan["kept_in_place"].items())))
    if plan.get("renames_kept"):
        lines.append("runs that kept their names: " + ", ".join(
            "%s %d" % kv for kv in sorted(plan["renames_kept"].items())))
    if plan.get("blocked_by"):
        lines.append("what ends runs: " + ", ".join("%s x%d" % kv for kv in plan["blocked_by"].items()))
    cyc = plan.get("predicted_cycles")
    if cyc:
        lines.append("predicted cycles (one warp, timing-law latencies, L1-hit loads): %d -> %d%s%s" % (
            cyc["before"], cyc["after"], "" if "before_miss" not in cyc
            else "; with %d-cycle memory loads %d -> %d" % (cyc["miss_cycles"], cyc["before_miss"], cyc["after_miss"]),
            "" if report.get("stall_cycle_delta") is None else "; stall cycles %+d" % report["stall_cycle_delta"]))
    lines.extend(plan.get("notes") or ())
    b = plan.get("budget")
    if b:
        lines.append("register budget %d (%s)%s%s" % (
            b["regcount"], b["bound"], "" if "declared" not in b
            else "; declared %d, %d warps/SM, %d at the budget" % (
                b["declared"], b["warps_per_sm"], b["warps_per_sm_at_budget"]),
            "" if "free_registers" not in plan
            else "; %d registers free for renames" % plan["free_registers"]))
    return lines


@dataclass(slots=True)
class _Region:
    """One candidate region's proposal: its rows (renamed bodies assembled), the order and stalls
    list_schedule chose, and why it cannot be reordered (None when it can)."""
    lo: int
    hi: int
    rows: list
    order: list
    stalls: list
    n_renamed: int
    not_reorderable: Optional[str]
    static_before: int
    new_order: list = None
    gain: int = 0  # _run_cycles saved by the order (a whole-kernel run)


def _propose_region(all_rows, lo, hi, arch, leaders, rename_pool, no_room="", pinned=None,
                    reorder=True, search=None):
    """Try the requested order, falling back to the identity refill to verify and repair the words.
    ``no_room`` ends the refusal of a rename with no free register; a ``pinned`` row in the region
    (``{position: table}``, from :func:`_listed_rows`) keeps it in order; ``reorder`` off keeps every row."""
    rows = all_rows[lo:hi + 1]
    if any(r[0] != rows[0][0] + k for k, r in enumerate(rows)):
        raise ValueError("region rows are not contiguous instruction slots")
    not_reorderable = None if reorder else "reordering is switched off"
    not_reorderable = not_reorderable or region_bail_reason(rows, arch)
    crossing = sorted(p for p in leaders if lo < p <= hi)
    if not_reorderable is None and crossing:
        not_reorderable = ("crosses an incoming branch/reconvergence target at row %d — reordering "
                           "across a basic-block entry is not semantics-preserving" % crossing[0])
    held = sorted(p for p in pinned or () if lo <= p <= hi)
    if not_reorderable is None and held:
        not_reorderable = ("row %d keeps its slot (%s): a reschedule rewrites words in place, "
                           "which moves no table entry" % (held[0], pinned[held[0]]))
    # registers read outside the region, before it too: in a loop an in-region def is carried into
    # the pre-region text, so it must not be renamed away or left short of its latency
    epi_reads = _epi_reads_for(all_rows, lo, hi)
    n_renamed = 0
    if not_reorderable is None and rename_pool is not None:
        if not _cubin.assembler_available():
            raise ValueError("rename requires the assembler backend (sass_isa)")
        renamed = _rename_or_refuse(rows, epi_reads, rename_pool(), no_room)
        n_renamed = _n_renamed(renamed)
        if n_renamed:
            # assemble the renamed bodies now: the engine's words splice onto these encodings; one
            # nvdisasm cross-check for the whole region (each call costs ~115 ms)
            with _cubin.deferred_verify():
                rows = [row if nd is None else (row[0], nd, _cubin.encode_control(
                            _cubin.assemble(nd, arch), **_kept_control(row[2]), reuse=0))
                        for nd, row in renamed]
        # nothing renamable: reorder-only on the original bytes and regcount (a bump only costs
        # occupancy)
    sched = None
    if not_reorderable is None:
        sched = list_schedule(rows, arch, sink_reads=frozenset(epi_reads), sink_flow=(all_rows, lo, hi), search=search)
        if sched is None:
            not_reorderable = "no model reorder schedule (uncovered hazard or stall > %d)" % MAX_STALL
    stalls = [_cubin.decode_control(e)["stall"] for _i, _d, e in all_rows[lo:hi + 1]]
    if not_reorderable is not None:
        # identity refill: keep the order (rename only unlocks reorder wins); the record verifies,
        # repairs and may tighten stalls without moving code
        return _Region(lo, hi, all_rows[lo:hi + 1], list(range(len(stalls))), stalls, 0, not_reorderable,
                       sum(stalls))
    return _Region(lo, hi, rows, *sched, n_renamed, None, sum(stalls))


def _kept_control(enc):
    c = _cubin.decode_control(enc)
    return dict(stall=c["stall"], yield_=c["yield"], wr_barrier=c["wr_barrier"],
                rd_barrier=c["rd_barrier"], wait_mask=c["wait_mask"])


MIN_RUN = 2  # the whole-kernel plan reorders every schedulable run this long or longer


def _renamed_run(rows, epi, free):
    """``(rows, number renamed)``: a run's fp64 temps (rename_region) and then its other intermediate
    values (rename_intermediate) moved into the registers of ``free``."""
    renamed = rename_region(rows, epi, [b for b in free if b % 2 == 0 and b + 1 in free])
    if renamed is None:  # an odd pair base: the fp64 temps keep their registers
        renamed = [(None, row) for row in rows]
    n_pairs = _n_renamed(renamed)
    rows = [(row[0], nd if nd is not None else row[1], row[2]) for nd, row in renamed]
    named = {x for _i, text, _e in rows for x in set().union(*pair_defs_reads(text)) if x < UR_BASE}
    rows, n_more = rename_intermediate(rows, [r for r in free if r not in named])
    return rows, n_pairs + n_more


def _outside_reads(all_rows):
    """``epi(lo, hi)``: _epi_reads_for of every run, from one pass over the kernel's reads (a register
    is read outside [lo, hi] when its first reader is before lo or its last after hi)."""
    first, last = {}, {}
    for p, r in enumerate(all_rows):
        for x in pair_defs_reads(r[1])[1]:
            first.setdefault(x, p)
            last[x] = p

    def epi(lo, hi):
        e = {x for x in first if first[x] < lo or last[x] > hi}
        return frozenset(e | {x + 1 for x in e} | {x - 1 for x in e})
    return epi


def _propose_run(all_rows, lo, hi, arch, free, force, epi, search=None):
    """One run's best order for the whole-kernel plan, its values renamed into ``free`` (_renamed_run)
    when that schedules it faster, as a _Region whose renamed rows still carry their old encodings;
    or why the run keeps its order: "no schedule", "already in order" or "no gain". ``epi``: the
    registers rows outside the run read (_outside_reads)."""
    rows = all_rows[lo:hi + 1]
    stalls0 = [_cubin.decode_control(e)["stall"] for _i, _d, e in rows]
    base = None if search else _run_cycles(rows, range(len(rows)), stalls0, arch)
    tries = [(rows, 0)]
    if free:
        renamed, n_renamed = _renamed_run(rows, epi, free)
        if n_renamed:
            tries.append((renamed, n_renamed))
    best = None
    for cand, n_renamed in tries:
        sched = list_schedule(cand, arch, sink_reads=epi, sink_flow=(all_rows, lo, hi), search=search)
        if sched is None:
            continue
        order, stalls = sched
        if n_renamed and order == list(range(len(rows))):
            continue  # a rename that moves nothing only costs registers
        gain = search.gain if search else base - _run_cycles(cand, order, stalls, arch)
        extra = search.extra if search else (0, 0, 0, 0)
        if best is None or (gain, extra) > best[:2]:
            best = (gain, extra, cand, order, stalls, n_renamed)
    if best is None:
        return "no schedule"
    gain, extra, cand, order, stalls, n_renamed = best
    if order == list(range(len(rows))) and not (search and gain > 0):
        return "already in order"
    if gain <= 0 and not force and not (gain == 0 and extra > (0, 0, 0, 0)):
        return "no gain"
    return _Region(lo, hi, cand, order, stalls, n_renamed, None, sum(stalls0), gain=gain)


def _whole_kernel(cubin, all_rows, kernel, arch, rename_pool, leaders, pinned, force, mode, budget,
                  no_room="", search=None):
    """Every schedulable run of the kernel in one scheduler-of-record plan: ``(bytes, report)``. A run is
    a candidate when _run_cycles says its new order is faster. The record plans the candidates' rows
    and only those (``free``), and every row outside a moved run keeps NVIDIA's own word byte for byte:
    a run moves only if its words keep what an outside row depends on
    (_run_changes_outside), the record wants no other word outside it, and neither verifier (floors and
    scoreboards) finds anything on the result that a moved run could cause (_move_runs). The rest keep their
    order and words. The plan is kept when replay_cycles of the result beats the input's (``force``
    keeps it anyway). The report's ``plan`` holds the ``budget``, the number of ``runs``, the
    ``regions`` reordered, the ``candidates`` the model makes faster, why the others were ``skipped`` or
    ``kept_in_place``, what ends runs
    (``blocked_by``), the ``predicted_cycles`` (L1-hit and MISS_CYCLES loads), which row kinds kept a
    run's names (``renames_kept``), and ``notes`` in words for the status line."""
    blockers = collections.Counter()
    runs = _schedulable_runs(all_rows, arch, MIN_RUN, leaders, pinned, blockers, search)
    plan_facts = {"budget": budget, "runs": len(runs), "blocked_by": dict(blockers.most_common(4))}
    if not runs:
        if search or mode == _sched.HARDWARE_MODE:
            return cubin, _unchanged(0, len(all_rows) - 1, "The kernel has no run to reorder.", plan=plan_facts)
        raise ValueError("no schedulable region found (no run of >= %d schedulable rows in the kernel "
                         "body; what ends runs: %s)" % (MIN_RUN, ", ".join(
                             "%s x%d" % kv for kv in blockers.most_common(4)) or "nothing"))
    free = sorted({b + k for b in rename_pool() for k in (0, 1)}) if rename_pool else []
    if rename_pool:
        plan_facts["free_registers"] = len(free)
    epi = _outside_reads(all_rows)
    kept, skipped, renames_kept = [], collections.Counter(), collections.Counter()
    local = {}
    if search and rename_pool and search.effort != "fast" and budget["bound"] != "USETMAXREG":
        from kerneltools.sassedit import optimizer
        local = optimizer.local_free(all_rows, runs, budget["regcount"])
        plan_facts["max_local_registers"] = max(map(len, local.values()), default=0)
    for lo, hi in runs:
        kind = _unknown_kind(all_rows[lo:hi + 1]) if free else None
        if kind is not None:  # its rows keep their names (rename_region, rename_intermediate)
            renames_kept["unknown row kind " + kind] += 1
        pool = sorted(set(free) | local[lo]) if local else free
        prop = _propose_run(all_rows, lo, hi, arch, pool, force, epi(lo, hi), search)
        if isinstance(prop, str):
            skipped[prop] += 1
        else:
            kept.append(prop)
    plan_facts["skipped"] = dict(skipped)
    plan_facts["candidates"] = len(kept)  # the runs the model says get faster
    if renames_kept:
        plan_facts["renames_kept"] = dict(renames_kept)
    n = len(all_rows)
    orig_texts = [r[1] for r in all_rows]
    orig_his = [int.from_bytes(r[2][8:16], "little") for r in all_rows]
    addrs = [r[0] * INSTR_BYTES for r in all_rows]
    before = replay_cycles(orig_texts, orig_his, arch)
    before_miss = replay_cycles(orig_texts, orig_his, arch, MISS_CYCLES)
    if rename_pool and not free and not any(local.values()) and budget and budget["bound"] == "same warps per SM":
        plan_facts["notes"] = ["no free register at the same warps per SM, so no run renamed"]
    if not search and not kept and rename_pool and not free and budget["bound"] != "same warps per SM":
        # nothing to apply, and a ceiling the caller named (or USETMAXREG's) left no room for the rename
        # that would make a run worth keeping: that is the answer, named as one region names it
        roomy = list(range(256, 320))  # past R255, so no row names them, and below UR_BASE and _PROBE_REG
        if any(not isinstance(_propose_run(all_rows, lo, hi, arch, roomy, force, epi(lo, hi)), str)
               for lo, hi in runs):
            raise ValueError("no free registers below the regcount ceiling" + no_room)
    unmoved = {"before": before, "after": before, "before_miss": before_miss, "after_miss": before_miss,
               "miss_cycles": MISS_CYCLES}
    no_gain = ("" if mode == _sched.HARDWARE_MODE else
               ", so the cubin comes back unchanged (force=True to apply anyway)")
    if not kept:
        plan_facts["predicted_cycles"] = unmoved
        return cubin, _unchanged(
            runs[0][0], runs[-1][1], "none of the kernel's %d schedulable runs gets faster under the "
            "model (%s)%s" % (
                len(runs), ", ".join("%s %d" % kv for kv in sorted(skipped.items())), no_gain), plan=plan_facts)
    if any(p.n_renamed for p in kept):
        # the record splices its words onto these encodings; one nvdisasm cross-check for them all
        with _cubin.deferred_verify():
            for p in kept:
                p.rows = [row if row[1] == old[1] else (row[0], row[1], _cubin.encode_control(
                              _cubin.assemble(row[1], arch), **_kept_control(old[2]), reuse=0))
                          for row, old in zip(p.rows, all_rows[p.lo:p.hi + 1])]
    got = _move_runs(all_rows, kept, arch, mode, epi, search=search)
    if isinstance(got, str) and got.startswith(_NO_SCOREBOARD_CHECK):
        # the record is there, but its scoreboard verifier refused this kernel: no new words go out unchecked
        return cubin, _unchanged(kept[0].lo, kept[-1].hi, got + ", so the cubin comes back unchanged",
                                 verification={"status": "unchecked", "schedule": "unchecked", "notice": got},
                                 plan=plan_facts)
    if isinstance(got, str):
        return cubin, _unchanged(kept[0].lo, kept[-1].hi, "scheduler-of-record UNAVAILABLE (%s) — refusing to "
                                 "ship an unverified plan (fix SASS_SCHED_DATA / the artifact bundle)" % got,
                                 verification={"status": "unavailable", "schedule": "unchecked", "notice": got},
                                 plan=plan_facts)
    moved, new_order, listing, words, plan, findings, records, kept_in_place, said = got
    if kept_in_place:
        plan_facts["kept_in_place"] = dict(kept_in_place)
    if findings or records:
        plan_facts.setdefault("notes", []).append("%d finding%s NVIDIA's own schedule already had" % (
            len(findings) + len(records), "" if len(findings) + len(records) == 1 else "s"))
    if said:
        plan_facts["record_infeasible"] = said[:5]
        plan_facts.setdefault("notes", []).append("the scheduler of record's reason for an infeasible plan: "
                                                  + said[0][:300])
    if not moved:
        plan_facts["predicted_cycles"] = unmoved
        if mode == _sched.HARDWARE_MODE:
            return cubin, _unchanged(kept[0].lo, kept[-1].hi,
                                     "No rows moved because " + " and ".join(kept_in_place) + ".",
                                     plan=plan_facts)
        return cubin, _unchanged(
            kept[0].lo, kept[-1].hi, "%d of the kernel's %d runs get faster under the model, but none of them "
            "moves (%s), so the cubin comes back unchanged" % (
                len(kept), len(runs), ", ".join("%s %d" % kv for kv in sorted(kept_in_place.items()))),
            plan=plan_facts)
    after, after_miss = replay_cycles(listing, words, arch), replay_cycles(listing, words, arch, MISS_CYCLES)
    plan_facts["predicted_cycles"] = {"before": before, "after": after, "before_miss": before_miss,
                                      "after_miss": after_miss, "miss_cycles": MISS_CYCLES}
    stalls = [_ctrl.get(h, "stall", hi=True) for h in words]
    delta = sum(stalls) - sum(_ctrl.get(h, "stall", hi=True) for h in orig_his)
    tied = search and after == before and after_miss <= before_miss
    if tied and after_miss == before_miss and not force:
        plan_facts["tied_order"] = True
    if after >= before and not force and not tied:
        return cubin, _unchanged(
            moved[0].lo, moved[-1].hi, "the new order of %d runs, with NVIDIA's words kept around them, is not "
            "faster: %d predicted cycles against %d (%d against %d with %d-cycle memory loads; %+d stall "
            "cycles)%s" % (
                len(moved), after, before, after_miss, before_miss, MISS_CYCLES, delta, no_gain),
            stall_cycle_delta=delta, sched={"engine": plan["engine"], "tier": plan["tier"]}, plan=plan_facts)
    plan_facts["regions"] = [[p.lo, p.hi] for p in moved]
    return _emit_engine_plan(cubin, all_rows, moved, new_order, {**plan, "his": words, "stalls": stalls,
                                                                 "cycle_delta": delta},
                             kernel, arch, mode, {"plan": plan_facts}, ptxas_findings=findings,
                             ptxas_records=records)


_NO_SCOREBOARD_CHECK = "the scoreboard verifier cannot check this kernel: "

# what _move_runs answers: the runs that move and the result, why the others stayed, and what the record said
# of the plans it found infeasible
_Moved = collections.namedtuple(
    "_Moved", "moved new_order listing words plan findings records kept_in_place record_said")


def _move_runs(all_rows, kept, arch, mode, epi, search=None):
    """The runs of ``kept`` that move. The record plans their rows and only those;
    every other row keeps NVIDIA's word. A run keeps its order and words when its new words would change
    what a row outside depends on (_run_changes_outside); when a finding of either verifier on the result
    could involve it (_runs_findings_involve): the floor verifier (verify_emitted) and the scoreboard
    verifier (verify_written), each run on the input too, so that a finding NVIDIA's own schedule already
    had passes when no moved run lies on its way; or, when the record finds no schedule for them together,
    when it gains least. The rest are planned again without it. -> a _Moved, its ``findings`` the floor
    verifier's on the result (each NVIDIA's own) and ``record_said`` the record's details of the plans it
    found infeasible, or the record's notice (a str) when it is unavailable."""
    n = len(all_rows)
    texts0 = [r[1] for r in all_rows]
    his0 = [int.from_bytes(r[2][8:16], "little") for r in all_rows]
    addrs = [r[0] * INSTR_BYTES for r in all_rows]
    ref, mode = (texts0, his0, addrs), mode or _sched.DEFAULT_SCHED_MODE
    counted = _counted_scoreboards(texts0)

    ref_words = [int.from_bytes(r[2][:16], "little") for r in all_rows]

    def check(listing, encs, order):  # both verifiers' findings, keyed by original rows
        floors = _sched.verify_emitted(listing, encs, addrs, arch, mode, reference=ref, reference_words=ref_words)
        if floors["status"] == "unavailable":
            return floors.get("notice", "?")
        bars = _sched.verify_written(listing, [int.from_bytes(e, "little") for e in encs], addrs, arch, mode)
        if isinstance(bars, str):
            return _NO_SCOREBOARD_CHECK + bars
        return floors, (_floor_findings(floors.get("findings") or (), listing)
                        + _scoreboard_findings(bars, order)), bars
    own = check(texts0, [r[2] for r in all_rows], list(range(n)))
    if isinstance(own, str):
        return own
    own = collections.Counter(key for key, _a, _b in own[1])
    moved, kept_in_place, said = sorted(kept, key=lambda p: p.lo), collections.Counter(), []
    # A failure without a culprit used to replan once per run. Bound the
    # number of whole-kernel fills even on an adversarial input.
    rounds = 0

    def trim():
        count = max(1, len(moved)//2) if search else 1
        drop = {id(p) for p in sorted(moved, key=lambda p: p.gain)[:count]}
        moved[:] = [p for p in moved if id(p) not in drop]
        return count

    while moved:
        rounds += 1
        if search and rounds > {"fast": 2, "balanced": 4, "thorough": 7}[search.effort]:
            kept_in_place["retry limit"] += len(moved)
            break
        new_order, texts, his, rows = list(range(n)), list(texts0), list(his0), list(all_rows)
        for p in moved:
            new_order[p.lo:p.hi + 1] = [p.lo + k for k in p.order]
            texts[p.lo:p.hi + 1] = [r[1] for r in p.rows]
            rows[p.lo:p.hi + 1] = p.rows
            # reuse cleared: the reorder dirties the operand latches
            his[p.lo:p.hi + 1] = [int.from_bytes(e[8:16], "little") & ~_REUSE_BITS for _i, _d, e in p.rows]
        inside = frozenset(q for p in moved for q in range(p.lo, p.hi + 1))

        def fill(order):  # the fill alone: the preserve rung would re-plan rows outside ``inside`` too
            return _sched.plan_kernel_schedule(texts, his, addrs, order, (moved[0].lo, moved[-1].hi), arch,
                                               reference=ref, rungs="fill", mode=mode, free=inside)
        plan = fill(new_order)
        if plan["status"] == "unavailable":
            return plan.get("notice", "?")
        if plan["status"] == "infeasible":
            # the record does not say which run it could not place, so the one that gains least stays
            kept_in_place["the record found the plan with it infeasible"] += trim()
            said.extend(d for d in plan.get("detail") or () if d not in said)
            continue
        if mode == _sched.HARDWARE_MODE and any(plan["his"][q] != his0[q] for q in range(n) if q not in inside):
            # Hardware cannot splice a partial solution. Refill once in the original order.
            kept_in_place["the hardware plan changed a word outside the moved runs"] += len(moved)
            break
        changed = _outside_changes(plan["his"], his0, texts0, inside)
        if changed:
            # the record wants another word on a row outside the runs, which the splice would drop: fine
            # only when it wants the same word there with the rows in their old order (its view of
            # NVIDIA's word, which the verifiers then vouch for as the input's); else a reorder needs it
            same = fill(list(range(n)))
            if same["status"] == "unavailable":
                return same.get("notice", "?")
            if same["status"] != "ok":
                said.extend(d for d in same.get("detail") or () if d not in said)
            prior = _outside_changes(same["his"], his0, texts0, inside) if same["status"] == "ok" else {}
            if any(prior.get(q) != w for q, w in changed.items()):
                kept_in_place["the record changed a word outside it"] += trim()
                continue
        words = [plan["his"][q] if q in inside else his0[q] for q in range(n)]
        live = _reuse_entries(words, texts0)
        local = _private_scoreboards(his0, words, counted, texts0) if search else None
        broke = {id(p): why for p in moved if (why := _run_changes_outside(
            p, new_order, words, his0, texts0, epi(p.lo, p.hi), counted, local, live))}
        if not broke:
            listing = [texts[j] for j in new_order]
            encs = [rows[j][2][:8] + (words[q] & _MASK64).to_bytes(8, "little") for q, j in enumerate(new_order)]
            found = check(listing, encs, new_order)
            if isinstance(found, str):
                return found
            blamed = _runs_findings_involve(found[1], own, moved)
            if not blamed:
                return _Moved(moved, new_order, listing, words, plan, found[0].get("hazards") or [],
                              [_record_text(h) for h in found[2]],
                              kept_in_place, said)
            broke = {id(p): "a verifier finding could involve it" for p in blamed}
        kept_in_place.update(broke.values())
        moved = [p for p in moved if id(p) not in broke]
    return _Moved([], None, None, None, None, [], [], kept_in_place, said)


def _floor_findings(findings, listing):
    """The floor verifier's findings as (key, first row, consumer row): the key holds the consumer's row,
    which keeps its place outside the moved runs, and the finding's fields. The finding names no producer
    row, so its way starts at the first row that could be the producer (_may_produce); None, the whole
    kernel, when none could be, one at or after the consumer could (a loop could carry it), or the
    verifier calls it a loop's."""
    out = []
    for kind, addr, producer, consumer, reg, spacing, floor in findings:
        q = addr // INSTR_BYTES
        could = [x for x, text in enumerate(listing) if _may_produce(text, producer, reg)]
        first = could[0] if could and could[-1] < q and "loop" not in kind else None
        out.append((("floor", kind, q, producer, consumer, reg, spacing, floor), first, q))
    return out


def _scoreboard_findings(records, order):
    """The scoreboard verifier's blocking records (barrier_rules.Hazard) as (key, producer row, consumer
    row), the key naming both by their original rows (``order[position]``). A record's row ``i`` waits on
    producer ``j``, but S6 names the token's row ``i`` and its waiter ``j``. A record without both rows has
    the whole kernel as its way (None); a back-edge's, its producer after its consumer, passes every run."""
    out = []
    for h in records:
        made, used = (h.i, h.j) if h.rule == "S6" else (h.j, h.i)
        known = all(isinstance(x, int) and 0 <= x < len(order) for x in (made, used))
        key = ("scoreboard", h.rule, h.kind, order[made] if known else made, order[used] if known else used,
               h.reg, h.bar, h.spacing)
        out.append((key, made if known else None, used if known else None))
    return out


def _record_text(h) -> str:
    """One scoreboard record in words, for the report (S6 names its producer, the token's row, as i)."""
    made, used = (h.i, h.j) if h.rule == "S6" else (h.j, h.i)
    return "%s %s: row %s, producer row %s, %s" % (h.rule, h.kind, used, made, h.note or h.reg or "SB%s" % h.bar)


def _runs_findings_involve(found, own, moved):
    """The moved runs that the verifiers' findings on a result could involve. A
    finding's way runs from its producer's row to its consumer's; a moved run on that way could have
    caused it, and one whose way comes back to an earlier row (a loop's back-edge carries it) or is not
    known passes every run. A finding NVIDIA's own schedule already had (``own``, counted, so a second
    copy is a new finding) blames the runs on its way; any other blames those, or every run when none
    is on its way."""
    # Runs are disjoint and in program order. Mark whole ranges with
    # difference counts so overlapping findings never visit a run twice.
    starts, ends = [p.lo for p in moved], [p.hi for p in moved]
    counts = [0] * (len(moved) + 1)
    left = collections.Counter(own)
    for key, first, last in found:
        if first is None or last is None or first > last:
            return list(moved)
        lo = bisect.bisect_left(ends, first)
        hi = bisect.bisect_right(starts, last)
        if left[key] > 0:
            left[key] -= 1
        elif lo == hi:
            return list(moved)
        counts[lo] += 1
        counts[hi] -= 1
    return [p for p, hits in zip(moved, itertools.accumulate(counts)) if hits]


def _scoreboards(hi: int):
    return _ctrl.get(hi, "wbar", hi=True), _ctrl.get(hi, "rbar", hi=True)


def _counted_scoreboards(texts) -> frozenset:
    """The scoreboards a DEPBAR of the kernel counts (``DEPBAR.LE SBn, k`` with k above 0 or in a
    register), where the order of the rows that share one matters: a wait bit or a drain waits for the
    index to empty, whatever the order. A DEPBAR spelling the grammar does not know counts all six, and
    the list of a combined ``DEPBAR.LE SBn, k, {..}``, which drains nothing, counts its indices."""
    counted = set()
    for text in texts:
        form = _sass_text.depbar_form(_body(text))
        if form is not None and not form.known:
            return frozenset(range(6))
        if form is not None and form.sb is not None:
            counted.update(form.listed)
            if form.count != 0:
                counted.add(form.sb)
    return frozenset(counted)


def _is_depbar(text: str) -> bool:
    """A DEPBAR row, whose word's reuse-flag bits are not reuse flags (YIELD.md: mostly 0, sometimes a
    mirror of the scoreboard index; its count lives in the low word)."""
    return root_of(_analyze.strip_pred(_body(text))) == "DEPBAR"


def _outside_changes(words, his0, texts0, inside) -> dict:
    """{row: word} for each row outside ``inside`` whose word in ``words`` differs from ``his0`` in more
    than its reuse flags, which the fill clears from the run on, the reuse flags aside."""
    out = {}
    for q, (word, hi) in enumerate(zip(words, his0)):
        mask = ~0 if _is_depbar(texts0[q]) else ~_REUSE_BITS
        if q not in inside and (word ^ hi) & mask:
            out[q] = word & mask
    return out


def _private_scoreboards(before, after, counted, texts):
    """A reallocated token must be wholly local in both listings.

    It has no other setter or waiter in the function and no DEPBAR.
    Both orders drain it before leaving the run or go straight to EXIT.
    The scoreboard verifier still checks each actual use including fast waits.
    """
    # A drain DEPBAR can observe a token without a control-word wait bit.
    if any(_is_depbar(t) for t in texts):
        return lambda p: set()
    span = [[len(before), -1] for _ in range(6)]
    open_at_end = set()
    for stream in (before, after):
        armed = set()
        for i, hi in enumerate(stream):
            mask = _ctrl.get(hi, "wait", hi=True)
            waits = {b for b in range(6) if mask >> b & 1}
            setters = set(_scoreboards(hi)) & set(range(6))
            armed.difference_update(waits)
            armed.update(setters)
            for b in waits | setters:
                span[b][0] = min(i, span[b][0])
                span[b][1] = max(i, span[b][1])
        open_at_end.update(armed)

    def private(p):
        # A terminal run can also leave a token for the unguarded EXIT to
        # retire, when there is no other user of that token anywhere.
        terminates = p.hi + 1 < len(texts) and _body(texts[p.hi+1]) == "EXIT"
        return {b for b, (lo, hi) in enumerate(span) if b not in counted and p.lo <= lo <= hi <= p.hi
                and (terminates or b not in open_at_end)}
    return private


def _reuse_entries(words, texts):
    """A live hint can change the next reader even across a write.
    Only raw yield 0 and a possible BRA clear earlier hints. Conservatively
    count a hint on the flush itself. See sass-isa/tools/stall/YIELD.md.
    """
    entries, live = [], False
    for w, t in zip(words, texts):
        entries.append(live)
        if _ctrl.get(w, "yield", hi=True) == 0 or _ldg_root(_body(t)) == "BRA":
            live = False
        if w & _REUSE_BITS and not _is_depbar(t):
            live = True
    entries.append(live)
    return entries


def _run_changes_outside(p, new_order, words, his0, texts0, epi, counted=frozenset(range(6)),
                         local=None, live=None):
    """Why moved run ``p`` under ``words`` (the shipped words, by position) could change what a row
    outside it depends on, or None: each of its rows keeps its write and read
    scoreboard; rows that share a scoreboard a DEPBAR counts (``counted``) keep their order, since the
    count retires them in issue order; its stall sum does not grow; a row whose value a row outside reads
    (``epi``) issues no later, in cycles from the run's first row; and no reuse-cache entry is live as it starts
    (_reuse_entry_live; the reported case: a reused operand's next reader must not move). A row outside that overwrites what a
    moved row reads is the verifiers' to check (the scoreboard verifier's S4, the floor verifier's WAR)."""
    span = range(p.lo, p.hi + 1)
    private = local(p) if local else set()
    if any(a != b and not {a, b} <= private | {7} for q in span
           for a, b in zip(_scoreboards(words[q]), _scoreboards(his0[new_order[q]]))):
        return "its new words move a scoreboard"
    on = [[j for j in (new_order[q] for q in span) if b in _scoreboards(his0[j])] for b in sorted(counted)]
    if on != [[j for j in span if b in _scoreboards(his0[j])] for b in sorted(counted)]:
        return "it reorders rows that share a scoreboard a DEPBAR counts"
    old_at, new_at, t = {}, {}, 0
    for j in span:
        old_at[j], t = t, t + _ctrl.get(his0[j], "stall", hi=True)
    old_sum, t = t, 0
    for q in span:
        new_at[new_order[q]], t = t, t + _ctrl.get(words[q], "stall", hi=True)
    if t > old_sum:
        return "its new words take more issue cycles"
    later = [(new_at[p.lo + k] > old_at[p.lo + k], text) for k, (_i, text, _e) in enumerate(p.rows)]
    if any(late and pair_defs_reads(text)[0] & epi for late, text in later):
        return "a value a row outside it reads comes later"
    if (live[p.lo] if live is not None else _reuse_entry_live(p.lo, words, texts0)):
        return "a row before it leaves an operand in the reuse cache"
    return None


def _reuse_entry_live(lo, words, texts0) -> bool:
    return _reuse_entries(words, texts0)[lo]


def _may_produce(text: str, producer: str, reg: str) -> bool:
    """Whether row ``text`` could be the producer a verifier finding names: the same opcode root, naming
    the finding's register (pair-aware for an R or UR register, by name for any other)."""
    body = _analyze.strip_pred(_body(text))
    if root_of(body) != root_of(_analyze.strip_pred(producer)):
        return False
    m = _re.fullmatch(r"(U?)R(\d+)", reg)
    if m:
        return (UR_BASE if m.group(1) else 0) + int(m.group(2)) in set().union(*pair_defs_reads(body))
    return _re.search(r"(?<![\w.])%s(?!\w)" % _re.escape(reg), body) is not None


def reschedule(cubin: bytes, sass_text: str, kernel: Optional[str] = None,
               arch: Optional[str] = None, rename: bool = True, regcount: Optional[int] = None,
               region: Optional[tuple] = None, max_threads: Optional[int] = None,
               force: bool = False, sched: Optional[str] = None,
               sched_default: Optional[tuple] = None, reorder: bool = True, effort: Optional[str] = None,
               categories: Optional[list] = None):
    """Plan and apply a reschedule, optionally renaming: (new_cubin, report). ``report["sched"]`` says
    what ran: the engine and tier, and the preset with where it came from (``preset``, ``source``).
    ``sched`` is this edit's preset (an old name works); unset, the caller's global setting
    ``sched_default`` (``(spelling, via)``), then ``KG_SCHED_DEFAULT``, then nvidia_mimicry. Hardware
    refills the whole kernel, even when no row moves. Writers must pass the result's ``sched`` to
    record_write after decode-back so the emitted bytes keep their below_contract label.

    With effort="obvious", independent categories select a local latency win, adjacent bank
    conflicts, delayed scoreboard waits and guarded vector loads. The last two are opt-in.
    This mode refuses force and leaves all other passes off.
    The pane otherwise passes an effort of fast, balanced or thorough for bounded Rust search. This also proposes
    reuse flags and, on whole kernels above fast, can remove instructions and retarget branches. The
    editor checks each change on the resulting words. Leaving effort unset keeps the fixed-size path.

    Without ``region``, every schedulable run of the kernel is reordered in one plan (_whole_kernel):
    list_schedule picks each run's order, rename_intermediate its fresh registers, and sass_sched fills
    the control words of the moved runs only; every other row keeps NVIDIA's own word byte for byte,
    and a run that would change what such a row depends on, or that a new verifier finding could
    involve, keeps its order (R2). The report's ``predicted_cycles`` price it with load latencies,
    ``regions`` lists the runs it moved, ``skipped`` and ``kept_in_place`` why the others kept their order
    and ``blocked_by`` what ends runs. With an explicit ``region``, that region is planned alone: a
    region the model cannot reorder gets an identity-order refill, which repairs hand-broken words
    whatever the delta. When nothing gets faster the cubin comes back unchanged with ``applied`` False;
    ``force`` bypasses only that. Without the record the plan is refused.

    ``regcount`` is the register budget a rename may raise the declared count to; unset, the most that
    keeps the kernel's warps per SM (same_waves_regcount). ``max_threads`` caps it at 65536 //
    max_threads; the shipped count is the minimal need; a USETMAXREG kernel renames only into
    registers every warp holds, so its count stays. ``report["budget"]`` says which bound won.
    ``report["intended"]`` feeds the decode-back gate; callers must validate bit-exactness on hardware.
    ``report["order"]`` is, for each slot from the region's first to its last, the row that lands there.
    New instructions in a resized program have no original slot and carry ``None``.
    ``rename`` and ``reorder`` are the optimizer's switches (rsi_core.optimize_features): with ``reorder``
    off every row keeps its slot, so a region gets the identity refill and a whole-kernel plan moves nothing.
    ``arch`` is the cubin's own unless an explicit one matches it."""
    choice = _sched.resolve_mode(sched, globals_=[sched_default] if sched_default else ())
    if choice.mode not in _sched.RESCHEDULE_MODES:
        raise _common.refusal("sched", (
            f"reschedule cannot write the below_contract label for {choice.mode}. "
            "Name that preset on one text edit, insert or inline SASS block."))
    if effort is not None:
        from rsi_core.optimize_features import search_categories
        categories = search_categories(effort, categories, reorder=reorder, force=force, region=region,
                                       regcount=regcount, max_threads=max_threads)
    elif categories is not None:
        raise ValueError("categories are available only for obvious improvements")
    # Only the hardware planner can attest its exact output. No later cleanup may change those bytes.
    if effort is not None and choice.mode == _sched.HARDWARE_MODE:
        raise ValueError("Hardware uses its own whole-kernel planner. Omit effort or select another preset.")
    facts = {}
    result = None
    with contextlib.ExitStack() as scope:
        if choice.mode == _sched.HARDWARE_MODE:
            from kerneltools.sassedit.api import VerbResult
            grant = _sched.unsafe_grant("The reschedule reply and verdict store both carry below_contract.")
            result = _session._RECORD.get()
            if result is None:
                result = scope.enter_context(_session.operation(VerbResult(["reschedule"], 0)))
            facts = result.facts
            scope.enter_context(_session.allow_unsafe(grant))
        new, rep = _reschedule(cubin, sass_text, kernel, arch, rename, regcount, region, max_threads,
                               force, choice.mode, reorder, effort, categories)
    if result and result.stderr:
        rep["warnings"] = result.stderr.splitlines()
    reorder_reason = (rep.get("plan") or {}).get("reorder_reason")
    if reorder_reason:
        rep["reason"] = " ".join(filter(None, (reorder_reason, rep.get("reason"))))
    if rep.get("sched_infeasible") and choice.sched.preset.compiled:
        # the ladder answers a reorder with its messages, not the records the mixed mode's labeller
        # reads (sched._PendingFill._owner), so say so rather than leave the findings unowned
        rep["reason"] += UNLABELLED % choice.mode
    # beside the engine and tier the plan reported: the preset and where it came from
    rep["sched"] = {**(rep.get("sched") or {}), **_sched.edit_report(choice, facts)}
    if choice.mode == _sched.HARDWARE_MODE and rep["applied"] and not rep["sched"].get("below_contract"):
        raise _common.refusal("sched", "The hardware schedule has no below_contract record for its output.")
    return new, rep


#: What a refused reschedule adds under a preset that labels findings (``Preset.compiled``).
UNLABELLED = (". Under %s a text edit's refusal line says whose each finding is, yours or compiled, but reschedule "
              "does not: its findings above are not labelled, so read none of them as ptxas's own")


#: Why reschedule refuses sm_80, sm_86, sm_87 and sm_89 whatever tables it has.
HIDDEN_DESC_REFUSAL = (
    "reschedule refuses %s: there a global-memory op such as `LDG.E R8, [R2.64]` reads a descriptor "
    "register pair that nvdisasm never prints (the pair `ULDC.64 UR4, c[0x0][0x118]` loads), and reschedule orders a region by nvdisasm's text, so it would see no edge from that ULDC.64 "
    "to the loads and stores that read its pair and could move one above it. Reschedule a build for "
    "an arch kbox has tables for (%s), whose text names the pair")


HARDWARE_ARCHES = ("sm_120a", "sm_100a", "sm_103a")


def hardware_arch(arch, cubin):
    """Only an explicit target or the cubin's own SM can select a hardware reschedule."""
    arch, assumed = _analyze.resolve_cubin_arch(arch, cubin, need_tables=False)
    if assumed:
        raise _common.refusal("sched", "hardware needs the cubin's SM or an explicit architecture")
    if arch not in HARDWARE_ARCHES:
        raise _common.refusal("sched", f"hardware reschedule refuses {arch}. It supports only "
                              f"{', '.join(HARDWARE_ARCHES)}.")
    _analyze._require_known_arch(arch)
    return arch


def _reschedule(cubin, sass_text, kernel, arch, rename, regcount, region, max_threads, force, mode,
                reorder, effort, categories):
    from kerneltools.sassedit.edit_cli import WHY_RESCHEDULE
    hardware = mode == _sched.HARDWARE_MODE
    if hardware:
        arch = hardware_arch(arch, cubin)
        if region is not None:
            raise _common.refusal("sched", "hardware schedules whole kernels only. Omit the row range.")
    else:
        arch, _ = _analyze.resolve_cubin_arch(arch, cubin, need_tables=True, why=WHY_RESCHEDULE)
    if _hidden_desc.is_hidden_desc_arch(arch):
        # today no such arch has kbox tables, so resolve_cubin_arch refuses first; this refusal must not
        # rest on that
        named = sorted(set(_analyze.KNOWN_ARCHES) - set(_hidden_desc.HIDDEN_ARCHES))   # never one it refuses
        raise _common.refusal("sched", HIDDEN_DESC_REFUSAL % (arch, ", ".join(named)))
    all_rows = rows_from_sass(sass_text, cubin, kernel)
    if not all_rows:
        raise ValueError("no instructions decoded (empty sass_text or wrong kernel)")
    n = len(all_rows)
    if hardware:
        if _cubin.CubinText(cubin).rows(kernel) != n or any(row[0] != i for i, row in enumerate(all_rows)):
            raise _common.refusal("sched", "hardware needs a complete listing of every instruction in the kernel")
        if not reorder:
            region = (0, n - 1)

    search = None
    if effort is not None and (reorder or categories):
        from kerneltools.sassedit import optimizer
        if all_rows != optimizer._decode(cubin, kernel):
            raise ValueError("The instruction listing does not match the input cubin.")
        search = optimizer.Search(effort, arch)
    new, rep = _plan_schedule(cubin, all_rows, kernel, arch, rename, regcount, region, max_threads,
                              force, mode, reorder, search, categories)
    if search and not categories:
        new, rep = optimizer.finish(cubin, all_rows, kernel, search, mode, region, rename, force, new, rep)
    if search and regcount is not None and (rep.get("regcount") or 0) > regcount:
        raise ValueError("The renamed kernel exceeds the requested register budget.")
    return new, rep


def _plan_schedule(cubin, all_rows, kernel, arch, rename, regcount, region, max_threads, force, mode,
                   reorder, search, categories):
    hardware = mode == _sched.HARDWARE_MODE
    n = len(all_rows)
    lo, hi = region or (0, n-1)
    if not 0 <= lo <= hi < n:
        # a reversed or past-the-end region leaked IndexError (E3-14)
        raise ValueError(
            f"region [{lo}, {hi}] must satisfy 0 <= lo <= hi <= {n - 1} "
            f"(hi is inclusive; the kernel has {n} instructions)")
    listed, why_all = _listed_rows(cubin, kernel)
    pinned = {p: listed[r[0]] for p, r in enumerate(all_rows) if r[0] in listed}
    if why_all and (region is None or categories):
        raise _common.refusal("nvinfo_tables", (
            "reschedule refuses %s: %s, so every instruction keeps its slot; name a --region (MCP "
            "region) for a control-only refill") % (kernel or "the kernel", why_all))
    from kerneltools.sassedit import regbudget as _rb
    try:
        declared = declared_regcount(cubin, kernel)
    except ValueError:
        declared = None
    bound = "regcount"
    if regcount is None and not (rename or categories):
        regcount = 255
    elif regcount is None:
        try:
            regcount, bound = same_waves_regcount(cubin, kernel), "same warps per SM"
        except ValueError:
            if search and (rename or categories):
                raise
            regcount, bound = 255, "no declared count"
    if max_threads and 65536 // max_threads < regcount:
        regcount, bound = 65536 // max_threads, "max_threads %d" % max_threads
    if search and declared and regcount < declared:
        if not bound.startswith("max_threads"):
            raise ValueError(f"This kernel already declares {declared} registers per thread. "
                             "The optimizer cannot lower the declared count.")
        regcount = declared  # an older client's cap limits renames, never what the kernel already declares

    # A USETMAXREG kernel can rename only within the smallest warp
    # allocation. Local edits leave register names alone on these kernels.
    no_room = ""
    sites = _rb._setmaxreg_rows([r[1] for r in all_rows]) if rename else []
    if sites and not categories:
        sizes = [_rb._setmaxreg_size(all_rows[i][1]) for i in sites]
        if None in sizes or not declared:
            raise ValueError(
                "rename refused: %s sets its warps' registers with USETMAXREG, and %s cannot be "
                "read, so no register is known to fit every warp. The fix: --no-rename (MCP "
                "rename=false) reorders only" % (kernel or "the kernel", "a USETMAXREG size"
                                                 if None in sizes else "its declared count"))
        regcount, bound = min(regcount, declared, *sizes), "USETMAXREG"
        no_room = (" (the kernel sets its warps' registers with USETMAXREG, so a renamed register "
                   "must fit every warp: R0..R%d; --no-rename, MCP rename=false, reorders only)"
                   % _rb.usable_top(regcount))
    elif bound == "same warps per SM":
        no_room = " (the default budget, regcount %d, keeps the kernel's warps per SM; %s)" % (
            regcount, "a larger --regcount, MCP regcount, opens more registers" if regcount < 255 else
            "255 is the most a kernel declares, so --no-rename, MCP rename=false, reorders only")

    budget = dict(regcount=regcount, bound=bound) if rename or categories else None
    if declared and budget and (region is None or categories):
        sm = _rb._sm(cubin)
        budget.update(declared=declared, warps_per_sm=_rb.occupancy(declared, sm)["warps_per_sm"],
                      warps_per_sm_at_budget=_rb.occupancy(regcount, sm)["warps_per_sm"])
    if categories:
        from kerneltools.sassedit import local_opt
        if not declared or not 1 <= declared <= 255:
            raise ValueError("Cannot read this kernel's declared register allocation.")
        return local_opt.optimize(cubin, all_rows, kernel, search, mode, region, rename and not sites,
                                  budget, pinned, categories)

    def rename_pool():
        return open_pool(all_rows, regcount, floor=declared)

    leaders = _kernel_leaders(all_rows)
    if region is None and not reorder:
        return cubin, _unchanged(0, n - 1, "reordering is switched off, so the whole-kernel plan has no row "
                                 "to move; name a region for a control-word refill")
    refill_plan = None
    if region is None:
        result, report = _whole_kernel(cubin, all_rows, kernel, arch,
                                       rename_pool if rename and _cubin.assembler_available() else None,
                                       leaders, pinned, force, mode, budget, no_room, search=search)
        # A single miss can add at most MISS_CYCLES. If more delay remains,
        # try the small edit too. It can free a register the run did not find
        # or preserve compiler waits a full refill made worse.
        costs = report.get("plan", {}).get("predicted_cycles")
        if (search and search.effort != "fast" and not force and not sites and budget and declared
                and costs and costs["after_miss"] - costs["after"] > MISS_CYCLES):
            from kerneltools.sassedit import local_opt, optimizer
            candidate, local = local_opt.optimize(cubin, all_rows, kernel, optimizer.Search("obvious", arch),
                                                   mode, None, rename, budget, pinned, ["latency", "scoreboards"])
            if local["applied"]:
                alt = local["plan"]["predicted_cycles"]
                if alt["after"] <= costs["after"] and alt["after_miss"] < costs["after_miss"]:
                    local["plan"].pop("categories")
                    saved = costs["after_miss"] - alt["after_miss"]
                    local["plan"]["notes"] = [f"A local edit saved {saved} more predicted cycles with slow loads."]
                    return candidate, local
        if not hardware or report["applied"] or report.get("verification"):
            return result, report
        # Hardware can improve spacing even when no profitable order was found.
        refill_plan = dict(report["plan"], reorder_reason=report["reason"])
        reorder = False

    # An explicit range has just one proposal. A fixed order may still need
    # an identity refill to repair hand-edited control words.
    prop = _propose_region(all_rows, lo, hi, arch, leaders, rename_pool if rename else None,
                           no_room=no_room, pinned=pinned, reorder=reorder, search=search)
    reorder = prop.not_reorderable is None
    facts = refill_plan or {"budget": budget}
    if rename and reorder and (kind := _unknown_kind(all_rows[lo:hi+1])):
        facts["renames_kept"] = {"unknown row kind " + kind: 1}
    if reorder and not search and sum(prop.stalls) >= prop.static_before and not force:
        return cubin, _unchanged(
            lo, hi, "model makespan %d does not beat the original %d — ptxas is already at/near the "
            "optimum here; returning the cubin unchanged (force=True to apply anyway)"
            % (sum(prop.stalls), prop.static_before), makespan=sum(prop.stalls),
            before=prop.static_before, plan=facts)

    orig_texts = [r[1] for r in all_rows]
    orig_his = [int.from_bytes(r[2][8:16], "little") for r in all_rows]
    addrs = [r[0] * INSTR_BYTES for r in all_rows]
    texts, his = orig_texts.copy(), orig_his.copy()
    texts[lo:hi+1] = [r[1] for r in prop.rows]
    if not hardware or reorder:
        his[lo:hi+1] = [int.from_bytes(e[8:], "little") & ~_REUSE_BITS for _, _, e in prop.rows]
    prop.new_order = [*range(lo), *(lo + k for k in prop.order), *range(hi + 1, n)]
    # Only a reorder gets a reference. A hand-broken identity input could
    # otherwise teach the scheduler an unsafe spacing.
    ref = (orig_texts, orig_his, addrs) if reorder else None

    # The one request Rust can plan today: every row of the kernel, in its own order and with its own registers. A
    # search may still add reuse flags to the result (optimizer.finish), after the checks Rust's words need.
    whole_refill = not hardware and not reorder and not search and not prop.n_renamed and (lo, hi) == (0, n - 1)
    rust = _rust_refill.setting() if whole_refill else "off"
    plans = []                 # each plan Python makes here, with its CPU seconds (rust_shadow)

    def solve(**options):
        start = time.thread_time()
        plan = _sched.plan_kernel_schedule(texts, his, addrs, prop.new_order, (lo, hi), arch,
                                           reference=ref, mode=mode, **options)
        plans.append((plan, time.thread_time() - start))
        return plan

    plan = None
    if rust == "on":
        plan = _rust_refill.plan(cubin, kernel, all_rows, arch, mode or _sched.DEFAULT_SCHED_MODE, force)
    from_rust = plan is not None
    if not from_rust:
        plan = solve()
    # A positive baseline_invalid verdict authorises an identity repair even
    # when the repaired words cost more. Force never overrides verification.
    repair = not reorder and plan.get("baseline_invalid")
    must_save = plan["status"] == "ok" and not force and not repair
    if not from_rust and must_save and plan["cycle_delta"] >= 0 and plan["tier"].startswith("preserve"):
        fill = solve(rungs="fill")
        if fill["status"] == "ok" and fill["cycle_delta"] < plan["cycle_delta"]:
            plan = fill
    if rust == "shadow":
        _rust_shadow.record(cubin, kernel, all_rows, arch, mode or _sched.DEFAULT_SCHED_MODE, plans)
    if plan["status"] == "unavailable":
        return cubin, _unchanged(
            lo, hi, "scheduler-of-record UNAVAILABLE (%s) — refusing to ship an unverified plan "
            "(fix SASS_SCHED_DATA / the artifact bundle)" % plan.get("notice", "?"),
            makespan=sum(prop.stalls), before=prop.static_before,
            verification={"status": "unavailable", "schedule": "unchecked", "notice": plan.get("notice", "?")})
    if plan["status"] == "infeasible":
        why = "region (%d, %d): %s" % (lo, hi, " | ".join(plan.get("detail", [])) or "?")
        return cubin, _unchanged(lo, hi, "scheduler-of-record found no valid schedule for any candidate "
                                 "region (exact uncoverable dependencies follow): " + why, sched_infeasible=[why])

    if must_save:
        delta = plan["cycle_delta"]
        if reorder and search:
            # Include long waits and consumers outside the range in both scenarios.
            listing = [texts[j] for j in prop.new_order]
            before = tuple(replay_cycles(orig_texts, orig_his, arch, m) for m in (0, MISS_CYCLES))
            after = tuple(replay_cycles(listing, plan["his"], arch, m) for m in (0, MISS_CYCLES))
            if after > before:
                return cubin, _unchanged(lo, hi, "This region would take longer under the wait model.", plan=facts)
            facts.update(predicted_cycles=dict(before=before[0], after=after[0], before_miss=before[1],
                                               after_miss=after[1], miss_cycles=MISS_CYCLES),
                         tied_order=after == before)
        elif delta >= 0:
            makespan = sum(plan["stalls"][lo:hi+1])
            return cubin, _unchanged(
                lo, hi, "authoritative makespan %d (scheduler-of-record fill, %+d issue cycles) does "
                "not beat the original %d — ptxas is already at/near the optimum here; returning the "
                "cubin unchanged (force=True to apply anyway)" % (makespan, delta, prop.static_before),
                makespan=makespan, before=prop.static_before, stall_cycle_delta=delta,
                not_reorderable=prop.not_reorderable, sched={"engine": plan["engine"], "tier": plan["tier"]},
                plan=facts)
    return _emit_engine_plan(cubin, all_rows, [prop], prop.new_order, plan, kernel, arch, mode, {"plan": facts})


# imported last: import cycles are harmless
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import rust_refill as _rust_refill  # noqa: E402
from kerneltools.sassedit import rust_shadow as _rust_shadow  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import analyze as _analyze  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402
from kerneltools.sassedit import cost as _cost  # noqa: E402
from kerneltools.sassedit import hazards as _hazards  # noqa: E402
from kerneltools.sassedit import operands as _operands  # noqa: E402
from kerneltools.sassedit import timing_source as _ts  # noqa: E402
from kerneltools.sassedit.ldgsts_guard import _root as _ldg_root  # noqa: E402
