"""Silicon and mined laws the predictor and the floor chain charge: root classes,
the scoreboard and guard laws, the FP64 and MMA laws, and the WAW law."""

import contextlib
import contextvars
import os
import re

import silicon_rules
import stall_knobs

# Law constants (mined and agent-validated, NOTES.md)
MIO = {"LD", "ST", "LDS", "STS", "LDG", "STG", "LDL", "STL", "LDSM", "STSM",
       "SHFL", "ATOM", "ATOMS", "ATOMG", "RED", "CCTL", "CCTLL", "LDGSTS",
       "LDGDEPBAR", "STAS"}
F_CLASS = {"IMAD", "FFMA", "FMUL", "FMUL2", "FADD", "HFMA2", "HADD2",
           "HMUL2", "IDP", "VIADD",
           # IMAD.WIDE holds the FMA pipe 4 cycles: no FADD2/FFMA2 closer in >360k pairs
           "FADD2", "FFMA2"}
# FHFMA rides the FMA datapath, but only sm_120a evidences it (IMAD.WIDE|FHFMA min 4,
# 26/26)
F_CLASS_120 = F_CLASS | {"FHFMA"}
# sm_90a dual-issues HFMA2 with a double-pumped IMAD (448/1,158 at 1)
F_CLASS_90 = F_CLASS - {"HFMA2"}
ALU3SRC = {"LOP3", "PRMT", "SHF", "SHFL", "PLOP3", "P2R", "F2FP", "LEA",
           "IADD3", "I2FP", "F2IP", "LDGDEPBAR"}
DENSE_MMA = {"HMMA", "IMMA", "QMMA", "OMMA", "BMMA", "DMMA"}
VEC_ALU = {"MOV", "IADD3", "IMAD", "FFMA", "LEA", "LOP3", "HFMA2", "FADD",
           "SEL", "PRMT", "VIADD", "FMUL", "SHF", "ISETP", "FSETP", "IADD",
           "FSEL", "IMNMX", "FMNMX", "HADD2", "HMUL2", "FLO", "POPC", "IABS"}
FP64_ROOTS = {"DADD", "DMUL", "DFMA", "DSETP", "DMNMX"}
SYNC_ROOTS = {"BSYNC", "WARPSYNC"}
BRANCH_ROOTS = {"BRA", "BRX", "BRXU", "JMP", "JMX"}
# roots whose stalls are conventions, not pipe occupancy
CTRLISH = BRANCH_ROOTS | SYNC_ROOTS | {"EXIT", "RET", "CALL", "BSSY",
                                       "BAR", "NOP", "BPT",
                                       "ENDCOLLECTIVE"}
# FP64LAWS classes.  DSETP's P consumers in DSETP_P14 gate at 14 even as datapath
# operands (datapath min 6 otherwise).
DOPS = frozenset(("DADD", "DMUL", "DFMA"))
DOPS_P = frozenset(("DADD", "DMUL", "DFMA", "DSETP"))
# D-ops that collect a 32-bit ALU result through the fp64 operand path
DOPS_C = frozenset(("DADD", "DMUL", "DFMA", "DSETP", "DSET", "DMNMX"))





BANK_READ_CONSUMERS = frozenset(("R2P", "UR2UP"))
BANK_READ_RAW = {"ISETP": 4, "FSETP": 4, "PLOP3": 4, "LOP3": 4, "IADD3": 4,
                 "LEA": 4, "HSETP2": 4, "VOTE": 4, "UISETP": 4, "UR2UP": 4,
                 "R2P": 5}
BANK_READ_MIN = max(BANK_READ_RAW.values())   # an unmeasured writer
BANK_READ_ARCHES = frozenset(("sm_103a",))


def raise_to(v, x):
    """``v`` raised to ``x``, where None is no floor: every law here is raise-only."""
    return x if v is None or (x is not None and x > v) else v


def bank_read_floor(a, proot, kind, croot, kr):
    """(floor, measured) for the predicate-bank-read RAW ``proot`` -> ``croot``, or None.
    Unmeasured, the floor is a minimum under the estimate.  The move's own guard read
    keeps its guard floor."""
    if kind not in ("P", "UP") or croot not in BANK_READ_CONSUMERS \
            or (kr or "").endswith(".G"):
        return None
    v = BANK_READ_RAW.get(proot) if a in BANK_READ_ARCHES else None
    return (BANK_READ_MIN, False) if v is None else (v, True)


def bank_read_raise(v, a, psig, kind, csig, guard):
    """Pooled RAW floor ``v`` raised to the predicate-bank-read floor, for callers that read
    the pooled floors alone; an unmeasured writer takes the largest measured value."""
    br = bank_read_floor(a, psig.split(".", 1)[0], kind,
                         csig.split(".", 1)[0], kind + ".G" if guard else kind)
    return v if br is None or (v is not None and v >= br[0]) else br[0]


DSETP_P14 = BRANCH_ROOTS | {"VOTE", "VOTEU", "EXIT", "BREAK"}
DSTORES = frozenset(("ST", "STG", "STL", "STS", "REDG"))

# Mined uniform WAR minima (war_mine.py; every arch agrees).  UMOV reads its source at
# issue; R2UR / LDCU write late, so WAR is 1 from the listed readers (USEL: sm_120a min 6;
# ULOP3 -> LDCU min 2-5).  UMOV as a writer writes back early and keeps 3.
WAR1_UMOV_WRITERS = {"UIADD3", "UIMAD", "ULEA", "ULOP3", "UMOV", "USEL",
                     "USHF", "R2UR", "S2UR", "LDCU"}
WAR1_R2UR_READERS = {"UIADD3", "UISETP", "UIMAD", "ULEA", "USHF", "ULOP3",
                     "UMOV"}
WAR1_LDCU_READERS = {"UIADD3", "UISETP", "UIMAD", "ULEA", "USHF", "UMOV"}

# FlashInfer mask-train idiom: in-place `SEL Rx, Rx, 0xff7fffff, [!]Pk` runs
MASKSEL_RE = re.compile(r"^SEL (R\d+), \1, 0xff7fffff, !?P\d")
MASKSEL_TAIL_RE = re.compile(r"^SEL (R\d+), \1, 0xff7fffff, P0\b")
MUFU_DS_RE = re.compile(r"^(?:@!?U?P\w+ )?MUFU\.\w+ (R\d+), (R\d+)")
MUFU_EX2_RE = re.compile(r"^(?:@!?U?P\w+ )?MUFU\.EX2\b")
SYNCS_RED_RE = re.compile(r"^(?:@!?U?P\w+ )?SYNCS\.ARRIVE\.TRANS64\.RED\.A1T0\b")
NEGP_BRA_RE = re.compile(r"^@!(P\d) BRA\b")
# UR -> R moves take the 5-cycle uniform -> vector floor instead of 6
URMOVE_RE = re.compile(
    r"^(?:@!?U?P\w+ )?(?:MOV R\d+, UR|IMAD(?:\.MOV)?\.U32 R\d+, RZ, RZ, UR)")
BARE_R_RE = re.compile(r"R(\d+)\b")
STS_SUBWORD_RE = re.compile(r"\bSTS\.(U8|S8|U16|S16)\b")

# Next roots that issue at least 6 cycles after a BAR .DEFER_BLOCKING: zero exceptions over both generations
BARDB_NEXT6 = {"BRA", "LDS", "SYNCS", "UMOV", "BSSY", "EXIT", "PREEXIT",
               "F2I", "I2F", "MUFU", "LDTM", "LDCU", "LDG", "LDSM", "STG",
               "STL", "S2R", "S2UR", "ACQBULK", "CALL", "YIELD", "BAR",
               "LDC"}
# Writer -> USETMAXREG.TRY_ALLOC drain floors (SEL 21 is the higher 13.3
# constant).  An RF resize racing an in-flight write is silent corruption, so missing
# classes take TRYALLOC_L_MAX.
TRYALLOC_L = {"IADD3": 15, "IMAD": 15, "LOP3": 15, "VIADD": 15,
              "VIMNMX": 15, "LEA": 15, "VIADDMNMX": 15,
              "SHF": 17, "PRMT": 17, "S2UR": 19,
              "UIADD3": 20, "UIMAD": 20, "USEL": 20, "ULEA": 20,
              "SEL": 21, "LDC": 22, "R2UR": 23, "UISETP": 24, "USHF": 20,
              "LDG": 26,
              # NVIDIA minima over 274k windows (alloc_minima.py)
              "UMOV": 22, "ISETP": 21, "MOV": 20, "ULOP3": 20, "IADD": 16,
              "ULDC": 13}
TRYALLOC_L_MAX = 26

# Static no-wait RAW minima (conservative mode): the mined pairs mix wait-crossing and
# no-wait observations, so a wait-credited short spacing polluted them.  NVIDIA's no-wait
# minima (trainB, >= 95 obs per key, zero below in val2); a scoreboarded producer is
# exempt.
STATIC_RAW_MIN = {
    ("UIADD3", "UR", "UTMALDG"): 9,
    ("UIADD3.X", "UR", "UTMALDG"): 9,
    ("ULOP3", "UR", "UTMALDG"): 9,
    ("ISETP", "P", "IMAD"): 13,
    ("ISETP", "P", "IMAD.WIDE"): 13,
    ("UIADD3", "UR", "ISETP"): 6,
    ("UIADD3", "UR", "IMAD"): 6,
    ("UIADD3", "UR", "ULEA"): 4,
    ("UIADD3", "UR", "ULEA.HI"): 4,
    ("UIADD3", "UR", "MOV"): 6,
    ("UISETP", "UP", "ULOP3"): 11,
    ("ULEA", "UR", "MOV"): 6,
}

# val3 'urtc' (sm_100a/103a): a UR written by `prod` and read as an address by `cons`;
# zero observations below in ~1.3M train pairs (reports/upipe_swarm.md LAW 1/2/4).
_V3_UALU = frozenset(("UIADD3", "ULEA", "ULOP3", "UIMAD", "UPRMT",
                      "USHF", "USEL"))


def _v3_ur_min(prod, cons, arch):
    tc = cons.startswith(("UTC", "UTMA")) or cons in (
        "UGETNEXTWORKID", "LDTM", "STTM")
    if prod in _V3_UALU:
        if tc:
            return 12 if (prod == "ULOP3" and cons == "UTCATOMSWS") else 9
        if cons == "SYNCS":
            return 12 if prod == "USHF" else 9
        # 2,149/2,149
        if cons == "STS" and arch == "sm_103a" and prod in ("ULEA", "UIMAD"):
            return 9
    elif prod == "UMOV" and tc:
        if cons == "UTCATOMSWS":
            return 9
        return 5 if cons == "LDTM" else 2
    return None






_UR_FIXED_PIPES = frozenset(("pipe_alu", "pipe_fma", "pipe_fmaheavy",
                             "pipe_uniform"))
_UR_FAR_MIN = {"pipe_cbu": 10}


def _ur_class_min(prod, cons, arch, cons_keys=()):
    """(floor, "urtc" | "urfar") or (None, None); ``cons_keys`` most specific first."""
    v = _v3_ur_min(prod, cons, arch)
    if prod in _V3_UALU:
        t = silicon_rules.pipe_class_table(arch)
        po = t["pipe_of"] if t else {}
        cp = next((po[k] for k in tuple(cons_keys) + (cons,) if k in po), None)
        if cp is not None and cp not in _UR_FIXED_PIPES:
            far = _UR_FAR_MIN.get(cp, 9)
            if v is None or v < far:
                return far, "urfar"
    return (v, "urtc") if v is not None else (None, None)


V3_CTL_RESET = frozenset(("BRA", "BRX", "BRXU", "JMP", "EXIT", "BSYNC",
                          "CALL", "RET", "WARPSYNC", "BREAK", "KILL"))
# 'exitk' (reports/exit_nop.md): t(post-EXIT) >= t(prev) + K.  UIADD3 is absent (train
# sp1 violates it).
V3_EXIT_K = {
    "SEL": 7, "VIADD": 7, "VIADDMNMX": 7, "LEA": 7, "LOP3": 7, "IADD3": 7,
    "IMAD": 7, "FADD": 7, "F2FP": 7, "F2IP": 7, "HMNMX2": 7, "MOV": 7,
    "SHF": 7, "UMOV": 9, "USEL": 12, "ULOP3": 12, "USHF": 12, "ULEA": 12,
    "UIMAD": 12, "ISETP": 13, "R2UR": 15,
}
V3_USRC = frozenset(("UIADD3", "ULEA", "ULOP3", "USHF", "USEL", "UISETP",
                     "UIMAD", "UPRMT"))
# 'barwl6': each cell n >= 30 at 100%; sm_103a pooled n=9,282, zero below 6
V3_BARWL_100 = frozenset((
    "BRA", "LDS", "SYNCS", "LDC", "UMOV", "EXIT", "BAR", "LDTM", "BSSY",
    "STS", "F2I", "LDCU", "LDSM", "LDG", "STTM", "B2R", "LD", "S2R",
    "S2UR", "MUFU", "SHFL", "I2F"))
V3_BARWL_103 = frozenset((
    "BRA", "LDS", "BAR", "EXIT", "STS", "BSSY", "LDC", "LDSM", "LDG",
    "LDCU", "B2R", "LD", "S2R", "SYNCS", "UMOV", "S2UR", "SHFL", "MUFU",
    "LDL", "STG", "ST", "STSM", "LDTM", "MEMBAR", "LDGDEPBAR", "DEPBAR",
    "WARPSYNC"))
# 'exitk2' (exit_bra_misc_rd_r4 LAW E1)
V3_EXIT_SCAN_STOP = frozenset(("BRA", "BRX", "BRXU", "JMP", "EXIT", "BSYNC",
                               "BSSY", "BAR", "CALL", "RET", "WARPSYNC",
                               "BREAK", "KILL"))
V3_SELWRAP_RE = re.compile(r"SEL (R\d+), \1, RZ, (P\d+)$")
V3_ELECTSEL_RE = re.compile(r"SEL R\d+, RZ, 0x1, !P\d+$")
V3_MOVIMM_RE = re.compile(r"IMAD\.MOV\.U32 R\d+, RZ, RZ, 0x[0-9a-f]+$")
V3_UMOVZ_RE = re.compile(r"UMOV (UR\d+), URZ$")
V3_UMOVIMM_RE = re.compile(r"UMOV UR\d+, 0x[0-9a-f]+$")
V3_USHFHI_RE = re.compile(r"USHF\.R\.S32\.HI UR\d+, URZ, 0x1f, (UR\d+)$")
V3_URMOVE_RE = re.compile(
    r"(?:IMAD\.U32 R\d+, RZ, RZ,|MOV R\d+, )(UR\d+)$")
V3_LDCU_IDX_RE = re.compile(r"c\[0x0\]\[(UR\d+)")
V3_PCHK_DST_RE = re.compile(r"SYNCS\.\S+ (PT|P\d+),")
V3_BRA_TGT_RE = re.compile(r"BRA.* (0x[0-9a-f]+)$")
V3_VOTE_R2UR_RE = re.compile(r"@P\d+ R2UR P\d+, UR\d+, R\d+")
V3_MASKSEL_RE = re.compile(
    r"(?:@!?U?P\d+ )?SEL (R\d+), \1, 0xff7fffff, P\d+$")
V3_MMTW_MOV_RE = re.compile(
    r"(?:@!?U?P\d+ )?MOV (R\d+), (\S+?)(?:\.reuse)?$")
V3_MMTW_OPS_RE = re.compile(r"\[([^\]]*)\](?:,\s*(R\d+))?")
V3_MMTW_REG_RE = re.compile(r"\bR\d+\b")


def is_fp64_pipe(sk, root):
    return root in FP64_ROOTS or (root in ("F2I", "I2F", "F2F", "FRND") and "64" in sk)


MMA_SHAPE_RE = re.compile(r"\.(\d{3,5})(?:\.|$)")


def mma_fullsig(text):
    """The full opcode token with shape digits (sig_key drops them)."""
    parts = text.split(" ", 2)
    return parts[1] if text.startswith("@") and len(parts) > 1 else parts[0]


def mma_interval(arch, root, fs):
    fs = fs or ""
    if root == "DMMA":
        return 16 if arch in ("sm_90a", "sm_100a") else 584
    if arch == "sm_90a":
        kb = 32
        m = MMA_SHAPE_RE.search(fs)
        if m:
            sh = m.group(1)  # 1684/1688/16816/16832/8816
            if sh.startswith("168"):
                kdim = int(sh[3:] or 16)
            elif sh.startswith("88"):
                kdim = int(sh[2:] or 16)
            else:
                kdim = 16
            if "TF32" in fs:
                eb = 4
            elif root in ("IMMA", "BMMA") or ".S8" in fs or ".U8" in fs:
                eb = 1
            else:
                eb = 2
            kb = kdim * eb
        return 4 if kb <= 16 else 6
    if arch == "sm_120a":




        return 11
    if root == "IMMA" and arch == "sm_103a":
        return 64
    return 8


MUFU_FUNC_RE = re.compile(r"\bMUFU\.([A-Z0-9]+)")
MUFU_DEST_RE = re.compile(r"\bMUFU\.[A-Z0-9.]+ R(\d+)\b")


def mufu_func(text):
    m = MUFU_FUNC_RE.search(text)
    return m.group(1) if m else "?"


def is_train_filler(text):
    return text.startswith("@!UPT UIADD3 URZ") or text.startswith("@!PT")


def skip_nops(metas, k, step=1):
    """The first row from k on, stepping by ``step``, that is not a NOP."""
    while 0 <= k < len(metas) and metas[k][3] == "NOP":
        k += step
    return k


DRAIN_VEC, DRAIN_UNI, DRAIN_SB, DRAIN_CTRL = 7, 12, 2, 5


def drain_class(root, wrtdb, readb):
    if root == "BPT":
        return 1  # trap padding never drains
    if wrtdb != 7 or readb != 7:
        return DRAIN_SB
    if root in VEC_ALU:
        return DRAIN_VEC
    if root.startswith("U") or root == "R2UR":
        return DRAIN_UNI
    if root in BRANCH_ROOTS or root in ("EXIT", "CALL", "RET", "BSYNC"):
        return DRAIN_CTRL
    if root in MIO or root.startswith("LD") or root.startswith("ST"):
        return DRAIN_SB
    return 1 if root == "NOP" else 2


PRED_RE = re.compile(r"\bP[0-6]\b")
GUARD_TXT_RE = re.compile(r"^@!?(P[0-6])\s")
# a UISETP-written UP guard needs >= 11 (6,657 spans + 525 corpus, zero below); a
# VOTEU-written one >= 5 (5,009 spans)
UGUARD_TXT_RE = re.compile(r"^@!?(UP[0-6])\s")
MIO_SB_P = {"ATOM", "ATOMS", "ATOMG", "RED", "SYNCS", "LDS", "LDG", "LD",
            "LDL", "LDC", "TLD", "SHFL", "VOTE", "MATCH"}
WIDE_SRC4 = {"IMAD", "VIADD"}                # FMA-pipe producers -> 4
WIDE_SRC5 = {"IADD3", "LOP3", "LEA", "MOV", "IADD"}  # int-ALU producers -> 5
XU_ROOTS = {"MUFU", "I2F", "F2I", "F2F", "FCHK", "FRND"}
_HFMA2_SPLAT_RE = re.compile(r"HFMA2\S* R\d+(?:\.reuse)?, -?RZ, RZ, ")
LDSM_TRAIN = {"HMMA", "LDSM", "F2FP", "FMUL", "FADD", "FFMA", "FMNMX",
              "FSEL", "LOP3", "IADD3", "PRMT", "MOV", "SHF", "FADD2",
              "FMUL2"}
ALU_CLASS = {"SEL", "ISETP", "MOV", "PRMT", "IADD3", "LOP3", "F2FP",
             "FSETP", "SHF", "HSET2", "IMNMX", "FLO", "POPC", "IABS",
             "I2FP", "F2IP", "P2R"}
FMA_CLASS = {"FMUL", "FADD", "FFMA", "IMAD", "VIADD", "HFMA2", "HADD2",
             "HMUL2", "FMNMX3", "IDP", "FADD2", "FMUL2", "FMNMX"}
FMA_CLASS_120 = FMA_CLASS | {"FHFMA"}

# Dep-free class pacing (FlashInfer train-B, same modes on sm_100a corpus): a
# double-pumped FMA-pipe producer holds the pipe 2 cycles; int-ALU is half-rate.
DP2_PROD = {"IMAD", "FFMA2", "FADD2", "FMUL2", "HADD2", "HMUL2", "HFMA2",
            "VIADD", "IDP"}
DP2_CONS = DP2_PROD | {"FFMA", "FADD", "FMUL"}


DP2_PROD_120 = DP2_PROD
DP2_CONS_120 = DP2_CONS | {"FHFMA"}
INT_HALF = {"MOV", "IADD3", "LOP3", "PRMT", "LEA", "SHF", "ISETP", "FSETP",
            "SEL", "IMNMX", "IABS", "FLO", "POPC", "SGXT", "BREV", "CS2R",
            # the MNMX/select family: 2 after an int-ALU producer, 1 after an FMA one
            "FSEL", "FMNMX", "FMNMX3", "HMNMX2", "VIADDMNMX", "VIMNMX"}
# sm_120a moved MOV/SEL/SETP/FSEL/FMNMX/CS2R to a rate-1 unit, leaving this core
# half-rate (LOP3|LOP3 90,621@2, zero @1)
INT_CORE_120 = {"IADD3", "LOP3", "LEA", "SHF", "PRMT", "SGXT", "IABS"}
INT_HALF_90 = INT_HALF - {"FLO", "POPC", "BREV"}

# uniform exec-pipe ALU roots and tcgen05/TMEM prefixes (the new-generation fingerprint)
UEXEC = {"UIADD3", "ULEA", "ULOP3", "USHF", "USEL", "UISETP", "UPRMT",
         "UIMAD", "UP2UR", "UPLOP3", "UFLO", "UPOPC", "UMNMX", "USGXT",
         "UBREV", "UIADD", "USHL", "USHR"}
TC_ROOTS = ("UTC", "UTMA", "LDTM", "STTM", "UVIRT", "STAS", "PREEXIT",
            "UBLKCP")


def class_pacing(arch, root, nroot, ip):
    """``ip`` (issue_pair's floor, None when unmined) where class pacing closes its
    sparsity: double-pumped FMA producers block 2, int-ALU is half-rate (per
    arch; sm_90a dual-issues HFMA2|IMAD, 8,855@1)."""
    if ip is not None and ip >= 2:
        return ip
    if arch in ("sm_100a", "sm_103a"):
        half = (root in DP2_PROD and nroot in DP2_CONS) or (root in INT_HALF and nroot in INT_HALF)
    elif arch == "sm_120a":
        half = (root in DP2_PROD_120 and nroot in DP2_CONS_120) or \
            (root in INT_CORE_120 and nroot in INT_CORE_120)
    else:
        half = arch == "sm_90a" and root in INT_HALF_90 and nroot in INT_HALF_90
    return 2 if half else ip


def _bra_dist_bucket(d):
    """A branch distance's bucket: f (forward) or b (backward), exact to 4, then 8, 16,
    64 and big."""
    if d is None:
        return "OUT"
    if d == 0:
        return "b0"
    side, n = ("f", d) if d > 0 else ("b", -d)
    if n <= 4:
        return f"{side}{n}"
    for b in (8, 16, 64):
        if n <= b:
            return f"{side}{b}"
    return side + "big"


def _pace_tree(nH, body, nMUFU, nps, nss, nrz, maxhrun):
    """Per-kernel GM-run pace (sm_103a): a depth-5 tree over the loop body's composition
    (chunk-grouped CV 89.4%)."""
    if nps <= 2:
        return 8
    if nMUFU / max(body, 1) <= 0.0679406:
        if nrz <= 1:
            if nss <= 68:
                return 5 if maxhrun <= 8 else 4
            return 5
        if nH <= 128:
            return 5 if nrz / max(nss, 1) <= 0.0731707 else 6
        return 4 if nps <= 4 else 5
    return 6


def _ldsm4(text):
    return mma_fullsig(text).endswith(".4")


_LDG_OV_RE = re.compile(r"LDG\S* R(\d+), \S*\[R(\d+)")


def _ldg_ov(text, nregs):
    mm = _LDG_OV_RE.search(text)
    if not mm:
        return False
    d, a = int(mm.group(1)), int(mm.group(2))
    return a + 1 >= d and a <= d + nregs - 1


def guard_latency(arch, wsig):
    wroot = wsig.split(".", 1)[0]
    if wroot in MIO:
        return None  # delivered via scoreboard
    if wroot == "DSETP":
        return 14



    law = guard_law_floor(arch, wsig) if not is_guard_census_row(arch) else None
    if law is not None:
        return law
    return 14 if wroot == "ISETP" and arch == "sm_120a" and "64" in wsig else 13








GUARD_LAW = {
    "sm_120a": {
        "guard": 13, "guard64": 14,
        "producers": ("ISETP", "FSETP", "PLOP3", "IADD3", "IADD.64",
                      "IMNMX.U32", "R2P", "LEA", "LOP3", "HSETP2", "IADD",
                      "IMAD.WIDE", "IMAD.HI", "VOTE", "ELECT", "R2UR"),
    },


    "sm_100a": {
        "guard": 13,
        "producers": ("ISETP", "FSETP", "PLOP3", "LOP3", "R2P", "ELECT",
                      "VOTE", "HSETP2", "R2UR"),
        "silicon": ("ISETP",),
        # NVIDIA minimum above 13 (never run at 13)
        "exclude": ("FSETP.LE.AND", "FSETP.LTU.OR"),
    },
}




_GUARD64 = frozenset(("64", "S64", "U64"))


def guard_law_row(arch):
    """The guard law's row for ``arch``: GUARD_LAW's own, else the census row
    silicon_rules.json carries (branch_guard_war[arch].guard_law), else None."""
    row = GUARD_LAW.get(arch)
    if row is not None:
        return row
    return (silicon_rules.data().get("branch_guard_war", {}).get(arch) or {}).get("guard_law")


def is_guard_census_row(arch):
    """True where the arch's guard law row is a census row: NVIDIA's figures, which only lower
    a guard read's floor (sm_100a's and sm_120a's own rows replace every observed tier)."""
    return arch not in GUARD_LAW and guard_law_row(arch) is not None




GUARD_WAR_KINDS = frozenset(("P.G", "UP.G"))


def war_kind(kind, r, guard):
    """dep()'s kind for a WAR on register ``r`` of kind ``kind`` whose reader's guard
    register is ``guard``: 'P.G' / 'UP.G' for the guard read, else ``kind``."""
    return kind + ".G" if r == guard and kind in ("P", "UP") else kind


def _sb_law_value(v, pdest):
    """An int, or ``{pdest: cycles}`` where an unknown position takes the MAX."""
    if isinstance(v, dict):
        return v[pdest] if pdest in v else max(v.values())
    return v


def sb_law_pdest(text, r):
    from analyze_deps import roles_cached
    try:
        return roles_cached(text)[0].get(r)
    except Exception:       # noqa: BLE001 - unknown form: the MAX (fail closed)
        return None


#: An sm_100a IMMA's late half, read barrier-free
SB_LAW_BARRIER_FREE = "_barrier_free"


def sb_raw_law(arch, psig, csig, kr, pdest=None, barrier_free=False):
    """The floor of a RAW its producer's write scoreboard does not
    cover, from silicon_rules sb_raw_floors, else None.  An unknown consumer class
    or position takes the max."""
    import verify_barriers as _vb     # verify_barriers imports this module
    pr = (psig or "").split(".", 1)[0]
    if pr == "DSETP":
        pc, ok = "DSETP", str(kr).startswith("P")
    elif pr in _vb.DOP_RAW_PRODUCERS:
        pc, ok = "DOP", kr == "R"
    elif pr in _vb.IMMA_RAW_PRODUCERS:
        pc, ok = "IMMA", kr == "R"
    else:
        return None
    if not ok:
        return None
    t = _vb.sb_raw_table(arch)
    row = t.get(pc) if t else None
    if not row:
        return None
    vals = {k: _sb_law_value(v, pdest) for k, v in row.items()
            if not k.startswith("_") and not k.endswith(SB_LAW_BARRIER_FREE)}
    cc = _vb.sb_consumer_class(pc, (csig or "").split(".", 1)[0], kr, arch)
    v = vals.get(cc, max(vals.values()))
    if barrier_free and cc is None:     # an unknown class: the row max, barrier-free values too
        v = max([v] + [_sb_law_value(x, pdest) for k, x in row.items()
                       if k.endswith(SB_LAW_BARRIER_FREE)])
    elif barrier_free and row.get(cc + SB_LAW_BARRIER_FREE) is not None:
        v = max(v, _sb_law_value(row[cc + SB_LAW_BARRIER_FREE], pdest))
    return v


def sb_waw_law(arch, psig, csig, kind="R"):
    'sb waw law.'
    e = silicon_rules.waw_evidence(arch, (psig or ""), (csig or ""), kind)
    return e.get("cycles") if e is not None and e.get("bind_scoreboarded") else None


def dop_raw_floor(arch, psig, csig, kr):
    import verify_barriers as _vb
    pr = (psig or "").split(".", 1)[0]
    return sb_raw_law(arch, psig, csig, kr) if pr in _vb.DOP_RAW_PRODUCERS else None


def imma_raw_floor(arch, psig, csig, kr, pdest=None, barrier_free=True):
    """sb_raw_law for an IMMA register result (NVIDIA's spacing, an inference),
    for barrier-free windows."""
    import verify_barriers as _vb
    if (psig or "").split(".", 1)[0] not in _vb.IMMA_RAW_PRODUCERS:
        return None
    return sb_raw_law(arch, psig, csig, kr, pdest, barrier_free)


def dsetp_pred_floor(arch, psig, kr, csig=None):
    pr = (psig or "").split(".", 1)[0]
    return sb_raw_law(arch, psig, csig, kr) if pr == "DSETP" else None


def guard_law_floor(arch, psig, csig=None):
    """The guard RAW for a predicate written by ``psig`` and read as the guard of
    ``csig``, or None.  On a census row (guard_law_row), a reader root outside the
    row's ``readers`` (NVIDIA's clean guard reads of it are thin or never reach the
    value) keeps the chain, and the answer is never below the exact dependency's own
    figure (``pairs``: writer spelling|reader full sig); ``csig`` None asks for the
    producer alone."""
    law = guard_law_row(arch)
    if law is None or not psig or psig in law.get("exclude", ()) or \
            not any(psig == p or psig.startswith(p + ".") for p in law["producers"]):
        return None
    if csig and "readers" in law and csig.split(".", 1)[0] not in law["readers"]:
        return None
    root, _, mods = psig.partition(".")
    wide = (root == "IADD" and mods.split(".", 1)[0] == "64") or (
        root == "ISETP" and any(m in _GUARD64 for m in mods.split(".")))
    v = law.get("guard64") if wide else law["guard"]
    if v is not None and csig and "pairs" in law:
        v = max(v, law["pairs"].get(psig + "|" + csig, 0))
    return v


def guard_ruled_floor(arch, psig, csig):
    """The ruled guard RAW for a predicate written by ``psig`` and read as the guard of
    ``csig``, or None (an ISETP guard into a predicated ATOMG holds
    at 13 cycles on every arch). The arch's branch_guard_war record carries the rule with its
    evidence (`guard_ruled`, keyed writer root|reader root). Only a 32-bit ISETP is its writer: a
    64-bit one (U64 / S64) has the wider guard (GUARD_LAW's guard64), so it keeps the chain.
    PairFloorLookups._raw_src lets it only lower an estimate tier, never below 13, the strict tier,
    the exact pair's safe clean-window ceiling, a census guard row's figure for the pair or, on
    tables that carry read figures (class-lowered ones), the read's own figure; a class
    representative's chain, the base tables' answer for the bound and floor_classes' table build
    never take it."""
    if not psig or not csig:
        return None
    root, _, mods = psig.partition(".")
    if any(m in _GUARD64 for m in mods.split(".")):
        return None
    ruled = (silicon_rules.data().get("branch_guard_war", {}).get(arch) or {}).get("guard_ruled") or {}
    entry = ruled.get(root + "|" + csig.split(".", 1)[0])
    return entry.get("cycles") if entry else None


def guard_silicon_floor(arch, psk, csk, psig, csig):
    "The silicon guard RAW for a predicate written by ``psig`` (sig key ``psk``) and read as the\n    guard of a ``csig`` reader (sig key ``csk``), or None (the guard rows above\n    ptxas's census minimum)."
    if not psig or any(m in _GUARD64 for m in psig.split(".")[1:]):
        return None
    if psig in (guard_law_row(arch) or {}).get("exclude", ()):
        return None
    rows = (silicon_rules.data().get("branch_guard_war", {}).get(arch) or {}).get("guard_silicon") or {}
    entry = rows.get("%s|%s" % (psk, csk))
    if not entry or psig not in entry["writers"] or csig not in entry["readers"]:
        return None
    return entry.get("cycles")


# The same-form MMA D -> C read: on sm_120a an F32 / S32 accumulate chain is
# interlocked on silicon, and ptxas spaces it at the pair's NVIDIA-minimum position tier.
# Every correctness check charges this contract (raise-only); below it is an unbuilt
# unsafe mode.  tests/test_mma_acc_contract.py keeps it equal to resolve().
MMA_ACC_CONTRACT = {
    "sm_120a": {
        "HMMA.16816.F16": 29,
        "HMMA.16816.F32": 29,
        "HMMA.16816.F32.BF16": 29,
        "HMMA.1684.F32.TF32": 29,
        "HMMA.1688.F16": 29,
        "IMMA.16832.S8.S8": 27,
        "IMMA.16832.S8.S8.SAT": 33,
        "QMMA.16832.F32.E4M3.E4M3": 29,
        "QMMA.16832.F32.E4M3.E5M2": 29,
        "QMMA.16832.F32.E5M2.E4M3": 29,
    },
}


def mma_acc_contract(arch, pfs, cfs, kind, pos):
    """NVIDIA's contract for a same-form MMA D -> C read (the producer's d0hK read at the
    consumer's D2hK), or None.  ``pos`` None is the position-blind MAX."""
    table = MMA_ACC_CONTRACT.get(arch)
    if not table or kind != "R" or pfs != cfs:
        return None
    value = table.get(pfs)
    if value is None or not pos:
        return value
    pdest, crole = pos
    if not (pdest and crole and pdest.startswith("d0h")):
        return None
    units = getattr(crole, "units", None) or (crole,)
    hit = any(str(u).startswith("D2h") and str(u)[3:] == pdest[3:] for u in units)
    return value if hit else None


PAIR_CLASS_CAPS = {"raw": 16, "waw": 15, "war": 8}



DMMA_DOP_LAW = {"sm_100a": 11}


def dmma_dop_floor(arch, psig, csig, kr="R"):
    a = stall_knobs.ARCH_ALIAS.get(arch, arch)
    v = DMMA_DOP_LAW.get(a)
    if v is None or (kr or "R") != "R" or (csig or "").split(".", 1)[0] != "DMMA":
        return None
    proot = (psig or "").split(".", 1)[0]
    return v if proot in DOPS and proot in _fp64_stall_only_roots(a) else None


def _fixed_fp64_law(a, pfs, kr, cfs, cls):
    """Floor for an unknown pair from a D-op on the fixed-latency fp64 family, else None.
    The miner has almost no clean windows there, so the caps would stand in for a
    measured latency: fresh at 8; NVIDIA keeps D->store 7 and DSETP ->
    guard 14, -> datapath 6."""
    proot = pfs.split(".", 1)[0]
    if proot not in DOPS_P or proot not in _fp64_stall_only_roots(a):
        return None
    if cls != "raw":
        return 8
    croot = cfs.split(".", 1)[0]
    if proot == "DSETP":
        return 14 if ((kr or "").endswith(".G") or croot in DSETP_P14) else 6
    return 7 if croot in DSTORES else 8


# The fixed-latency WAW law: issue is in order and a fixed-latency op writes a
# fixed time after it, so a pure WAW needs lat(p) - lat(c) + 1, at least 1, over the
# reader classes both ends know (a UR all three: UMOV and UIADD3 order differently per
# reader).  A lower bound only, never under a silicon WAW law.
#: the tests and the offline A/B turn it off
WAW_LAW_ON = True
_WAW_LAW_STATUS = frozenset(("measured", "CONFIRMED"))
_WAW_LAW_KINDS = frozenset(("R", "UR"))
_WAW_LAW_CLASSES = (("same", "raw_same"), ("cross", "raw_cross"), ("far", "raw_far"))
#: a unit's forwarding domain (law.json `domains`: fma and fmaheavy forward as one side)
_WAW_LAW_DOMAIN = {"fmaheavy": "fma"}
#: A wide-result form's halves land on their own timing (sm_120a forward.wide_bound 6 over
#: raw_same 4); pair writers without such a modifier are caught by their write counts.
_WAW_LAW_WIDE_MODS = frozenset(("64", "U64", "S64", "WIDE"))
#: Multi-register producers whose every destination lands with raw_same on silicon
#: (sm_103a FADD2: pairmin_sm_103a_2026-10-01_pure.json).
WAW_LAW_MULTI_REG = {"sm_103a": frozenset(("FADD2",))}
#: per arch, the spellings its silicon timed: the law lowers only between two of them.
#: None: the timing law's OWN_EXACT_FORMS.
WAW_LAW_OWN_FORMS = None
#: (inputs, arch, form) -> waw_law_latency's entry; ``inputs`` is _waw_law_inputs' key
_WAW_LAW_LAT = {}
_WAW_LAW_LAT_MAX = 1 << 16
_TIMING_RESOLVE = []
#: [(the law's digest, the overrides)]: one entry, for the law that answered last
_WAW_LAW_OVERRIDES = []


def _timing_resolve():
    """timing/resolve.py, loaded once.  A missing law refuses, so the floor chain never
    silently differs between deploys."""
    if not _TIMING_RESOLVE:
        import verify_schedule as _vs
        import contract_guard
        try:
            _TIMING_RESOLVE.append(_vs.timing_module("resolve"))
        except contract_guard.ContractUnavailable as e:
            raise RuntimeError("the fixed-latency WAW law reads the timing law: %s"
                               % e) from None
    return _TIMING_RESOLVE[0]



_DIE_FAMILY = re.compile(r"\(([A-Z]+)\d+[A-Za-z]*\)")


class _Pin:
    """The WAW-law inputs of one engine call (pinned_law_inputs): ``reads`` maps (id(R), arch) to
    (R, inputs, read set). ``open`` turns False when the call ends, so a context copied during the
    call (a thread's) reads afresh after that."""

    __slots__ = ("open", "reads")

    def __init__(self):
        self.open, self.reads = True, {}


_LAW_PIN: "contextvars.ContextVar[_Pin | None]" = contextvars.ContextVar("stall_laws_law_pin",
                                                                         default=None)


@contextlib.contextmanager
def pinned_law_inputs():
    """Every _waw_law_inputs in this block answers from one read of the timing law's files per
    resolver and arch, as silicon_rules.pinned does for the rules: each read stats about five files,
    and one fill asked it 4,562 times on a 728-row sm_103a kernel. Every later answer notes the same
    files into the rsi_core.identity readings open around it, as the read did. A block inside
    another keeps the outer one's reads. sass_sched opens one per engine call."""
    outer = _LAW_PIN.get()
    if outer is not None and outer.open:
        yield
        return
    pin = _Pin()
    token = _LAW_PIN.set(pin)
    try:
        yield
    finally:
        pin.open = False
        pin.reads.clear()
        _LAW_PIN.reset(token)


def _waw_law_inputs(R, arch):
    """Everything a WAW-law answer on ``arch`` reads besides its two forms (sched-floors-04):
    the timing law's bytes, the arch's pipe catalog and the identical-arch files resolve()
    reads, and the own-forms table in force.  A memo keyed without them kept the answers
    of a law that had since been rewritten. Inside pinned_law_inputs, read once per
    resolver and arch."""
    pin = _LAW_PIN.get()
    if pin is None or not pin.open:
        return _read_law_inputs(R, arch)
    from rsi_core import identity
    hit = pin.reads.get((id(R), arch))
    if hit is not None and hit[0] is R:
        identity.note_reads(hit[2])
        return hit[1]
    with identity.reading() as reading:
        got = _read_law_inputs(R, arch)
    pin.reads[(id(R), arch)] = (R, got, reading.capture())
    return got


def _read_law_inputs(R, arch):
    digest = getattr(R, "law_digest", None)
    here = getattr(R, "HERE", None)
    cat = None
    if isinstance(here, str):
        try:
            cat = R._identity(os.path.join(os.path.dirname(here), "schemas", arch, "pipes.json"))
        except OSError:
            pass
    idn = getattr(R, "identical_inputs", None)
    tab = WAW_LAW_OWN_FORMS if WAW_LAW_OWN_FORMS is not None else getattr(R, "OWN_EXACT_FORMS", None)
    own = tab.get(arch) if isinstance(tab, dict) else None
    return (digest() if callable(digest) else None, cat,
            idn(arch) if callable(idn) else None,
            None if own is None else frozenset(own))


def _waw_law_overrides(R):
    """(roots with a fixed_overrides entry, {arch: roots the law refuses there}).  An
    override is silicon showing a root off its class value, so the same die family's
    other arches do not trust that root's class value either."""
    digest = getattr(R, "law_digest", None)
    key = digest() if callable(digest) else None
    if not _WAW_LAW_OVERRIDES or _WAW_LAW_OVERRIDES[0][0] != key:
        own, fam = {}, {}
        for a in R.archs():
            e = R.entry(a) or {}
            vals = (e.get("fixed_overrides") or {}).get("values") or {}
            own[a] = frozenset(k.split(".", 1)[0] for k in vals)
            m = _DIE_FAMILY.search(str(e.get("silicon") or ""))
            fam[a] = m.group(1) if m else None
        refused = {}
        for a in own:
            reach = frozenset().union(*(
                roots for b, roots in own.items()
                if b != a and (fam[a] is None or fam[b] is None or fam[a] == fam[b])))
            refused[a] = reach - own[a]
        _WAW_LAW_OVERRIDES[:] = [(key, (frozenset().union(*own.values()), refused))]
    return _WAW_LAW_OVERRIDES[0][1]


def waw_law_latency(arch, form):
    """({class: lat} as producer, {class: lat} as overwriter) for ``form``, or None where
    the law does not hold.  An sm_120a class-B op lands at 4 or 5 by steering: as
    producer it takes forward.class_b_bound, as overwriter forward.same."""
    e = _waw_law_entry(arch, form, _waw_law_inputs(_timing_resolve(), arch))
    return None if e is None else e[:2]


def _waw_law_entry(arch, form, inputs):
    """waw_law_latency's pair and the form's forwarding domains, cached under ``inputs``
    (_waw_law_inputs). A miss computes the entry from the files and table in force and keeps it
    only while they still read as ``inputs``: inside pinned_law_inputs they may have changed
    since the call read them, and an entry kept under the call's older key would be served
    once they were put back."""
    key = (inputs, arch, form)
    got = _WAW_LAW_LAT.get(key, _WAW_LAW_LAT)
    if got is _WAW_LAW_LAT:
        got = _waw_law_latency(arch, form)
        if _read_law_inputs(_timing_resolve(), arch) == inputs:
            if len(_WAW_LAW_LAT) >= _WAW_LAW_LAT_MAX:
                _WAW_LAW_LAT.clear()
            _WAW_LAW_LAT[key] = got
    return got


def _waw_law_latency(arch, form):
    root, _, rest = form.partition(".")
    mods = frozenset(rest.split(".")) if rest else frozenset()
    # IMAD.HI: its one result comes from the second pump
    if not root or "MMA" in root or mods & _WAW_LAW_WIDE_MODS or (root == "IMAD" and "HI" in mods):
        return None
    R = _timing_resolve()
    tab = WAW_LAW_OWN_FORMS if WAW_LAW_OWN_FORMS is not None else getattr(R, "OWN_EXACT_FORMS", None)
    own = tab.get(arch) if isinstance(tab, dict) else None
    if own is not None and form not in own:
        return None
    anywhere, refused = _waw_law_overrides(R)
    if root in refused.get(arch, anywhere):
        return None
    r = R.resolve(arch, form)
    if r.get("fixed") is not True or "tensor" in ((r.get("units") or {}).get("value") or ()):
        return None
    lat = {}
    for k, field in _WAW_LAW_CLASSES:
        f = r.get(field) or {}
        v = f.get("value")
        lat[k] = v if (type(v) is int and f.get("status") in _WAW_LAW_STATUS) else None
    if lat["same"] is None:
        return None
    doms = frozenset(_WAW_LAW_DOMAIN.get(u, u)
                     for u in (r.get("units") or {}).get("value") or ())
    if not r.get("steered_class_b"):
        return lat, lat, doms
    fw = (R.entry(arch) or {}).get("forward") or {}
    cb, idle = fw.get("class_b_bound") or {}, fw.get("same")
    if type(cb.get("value")) is not int or cb.get("status") not in _WAW_LAW_STATUS \
            or type(idle) is not int:
            return None  # a class-B op without its bounds is not fixed enough
    return ({k: None if v is None else max(v, cb["value"]) for k, v in lat.items()},
            {k: None if v is None else min(v, idle) for k, v in lat.items()}, doms)


def waw_law(arch, pfs, cfs, half, kind, regs=None):
    """The fixed-latency WAW law's spacing for ``pfs`` -> ``cfs``, or None where it does
    not hold (a multi-register overwriter, an unproven multi-register producer,
    CONS_ULTRA).  ``half``: the producer's destination half; ``regs``: per-row write
    counts."""
    if not WAW_LAW_ON or stall_knobs.ULTRA or kind not in _WAW_LAW_KINDS \
            or half not in (0, 1) or regs is None:
        return None
    n_p, n_c = regs
    multi = pfs in WAW_LAW_MULTI_REG.get(arch, ())
    if n_c != 1 or n_p < 1 or ((n_p != 1 or half == 1) and not multi):
        return None
    inputs = _waw_law_inputs(_timing_resolve(), arch)
    lp = _waw_law_entry(arch, pfs, inputs)
    lc = None if lp is None else _waw_law_entry(arch, cfs, inputs)
    if lc is None:
        return None
    need = 1
    for k, _f in _WAW_LAW_CLASSES:
        p, c = lp[0][k], lc[1][k]
        if p is None or c is None:
            if kind == "UR":
                return None
            continue
        need = max(need, p - c + 1)
    if kind == "R" and (lp[2] != lc[2] or len(lp[2]) != 1):
        # The fixed-latency WAW law's known limit: a reader on one side of a forwarding-domain crossing sees
        # that side's end at raw_same and the other's at raw_cross (an FMA producer and
        # an ALU overwriter one cycle apart tie, 5 against 1 + 4).  A steered or unknown
        # unit may sit on either side.
        for kp, kc in (("cross", "same"), ("same", "cross")):
            p, c = lp[0][kp], lc[1][kc]
            if p is not None and c is not None:
                need = max(need, p - c + 1)
    return need


_FP64_NOSB_CACHE = {}


def _fp64_stall_only_roots(arch):
    """The fp64 D-op roots whose write barrier is a value no-op on ``arch``: their latency
    is charged behind a waited barrier (an SB-linked DFMA chain read stale)."""
    r = _FP64_NOSB_CACHE.get(arch)
    if r is None:
        import verify_barriers as _vb
        from sass_sched.barriers import FP64_ARCH_W
        r = (frozenset(FP64_ARCH_W) if _vb.ARCH_ALIAS.get(arch, arch) in _vb.FP64_FIXED_LAT_ARCHES
             else frozenset())
        _FP64_NOSB_CACHE[arch] = r
    return r
