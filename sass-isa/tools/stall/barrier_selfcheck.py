"""verify_barriers.py --selfcheck: small kernels and the hazards the scan and the cfg walk
must (or must not) report on them, so that each rule is shown to fire on a violation and to
stay silent on the fixed schedule."""

import sys

from barrier_rules import GRP, UNDERCOVER_RULE, UNSB_CAP
from barrier_scan import blocking, undercoverage_vs_reference, verify_barriers

# Synthetic per-rule fire / clean probes, module data so tests replay each one:
# (name, rows of (text, stall, wrtdb, readb, watdb), kwargs, expected blocking rules).

SELFCHECK_NOP = ("NOP", 1, 7, 7, 0)
SELFCHECK_PROBES = (
    ("S1 scoreboarded, no wait",
     (("LDG.E R4, [R2]", 1, 0, 7, 0), SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {}, ("S1",)),
    ("S1 waited -> clean",
     (("LDG.E R4, [R2]", 1, 0, 7, 0), SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 1)), {}, ()),
    ("S1 unsb LDG (no in-order cover)",
     (("LDG.E R4, [R2]", 1, 7, 7, 0), SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {}, ("S1",)),
    ("S1 unsb MUFU + later XU cover",
     (("MUFU.RCP R4, R3", 1, 7, 7, 0),
      ("MUFU.RCP R8, R7", 2, 1, 7, 0), SELFCHECK_NOP,
      ("FFMA R5, R4, R4, R4", 1, 7, 7, 2)), {}, ()),
    ("S1 unsb LDG + later LDG no cover",
     (("LDG.E R4, [R2]", 1, 7, 7, 0),
      ("LDG.E R8, [R6]", 2, 1, 7, 0), SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 2)), {}, ("S1",)),
    ("S1 counter-share same index",
     (("LDG.E R4, [R2]", 1, 1, 7, 0),
      ("LDG.E R8, [R6]", 2, 1, 7, 0), SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 2)), {}, ()),
    ("S2 wrtdb on store",
     (("STG.E [R2], R4", 1, 0, 7, 0),), {}, ("S2",)),
    ("S3 barrier on IMAD",
     (("IMAD R5, R4, R4, R4", 1, 7, 0, 0),), {}, ("S3",)),
    ("S4 store source clobber, no readb",
     (("STG.E [R2], R4", 1, 7, 7, 0),
      ("MOV R4, 0x1", 1, 7, 7, 0)), {}, ("S4",)),
    # on a B300 this schedule read wrong in every run
    ("S7 readb set at stall 1, next row waits it",
     (("MUFU.RCP R10, R12", 1, 0, 1, 0),
      ("IMAD.MOV.U32 R12, RZ, RZ, R25", 2, 7, 7, 0b10),
      ("FFMA R5, R10, R10, R10", 4, 7, 7, 0b1)), {}, ("S7",)),
    ("S7 readb set at stall 2 -> clean",
     (("MUFU.RCP R10, R12", 2, 0, 1, 0),
      ("IMAD.MOV.U32 R12, RZ, RZ, R25", 2, 7, 7, 0b10),
      ("FFMA R5, R10, R10, R10", 4, 7, 7, 0b1)), {}, ()),
    # on a B300 a read 2 cycles after the wait read wrong in every run; 4 cycles is clean
    ("S10 LDS 2 cycles after DEPBAR.LE (sm_103a)",
     (("LDGSTS.E [R25], desc[UR6][R22.64]", 4, 7, 1, 0),
      ("LDGDEPBAR", 1, 0, 7, 0),
      ("DEPBAR.LE SB0, 0x0", 2, 7, 7, 0),
      ("LDS R24, [R17+UR4]", 4, 2, 7, 0),
      ("IADD3 R3, PT, PT, R24, RZ, RZ", 4, 7, 7, 0b100)),
     {"arch": "sm_103a"}, ("S10",)),
    ("S10 LDS 4 cycles after DEPBAR.LE -> clean (adj_s1, sm_103a)",
     (("LDGSTS.E [R25], desc[UR6][R22.64]", 4, 7, 1, 0),
      ("LDGDEPBAR", 1, 0, 7, 0),
      ("DEPBAR.LE SB0, 0x0", 4, 7, 7, 0),
      ("LDS R24, [R17+UR4]", 4, 2, 7, 0),
      ("IADD3 R3, PT, PT, R24, RZ, RZ", 4, 7, 7, 0b100)),
     {"arch": "sm_103a"}, ()),
    ("S10 inactive without per-arch evidence (sm_90a)",
     (("LDGSTS.E [R25], desc[UR6][R22.64]", 4, 7, 1, 0),
      ("LDGDEPBAR", 1, 0, 7, 0),
      ("DEPBAR.LE SB0, 0x0", 2, 7, 7, 0),
      ("LDS R24, [R17+UR4]", 4, 2, 7, 0),
      ("IADD3 R3, PT, PT, R24, RZ, RZ", 4, 7, 7, 0b100)),
     {"arch": "sm_90a"}, ()),
    ("S4 readb waited -> clean",
     (("STG.E [R2], R4", 2, 7, 0, 0),
      ("NOP", 2, 7, 7, 1),
      ("MOV R4, 0x1", 1, 7, 7, 0)), {}, ()),
    ("S4 own-wrtdb waited covers WAR",
     (("LDG.E R4, [R2]", 2, 0, 7, 0),
      ("NOP", 2, 7, 7, 1),
      ("MOV R2, 0x1", 1, 7, 7, 0)), {}, ()),
    ("S4 floors flag exempts >=6cy",
     (("STG.E [R2], R4", 8, 7, 7, 0),
      ("MOV R4, 0x1", 1, 7, 7, 0)), {"war_floors": True}, ()),
    ("S5 UTMALDG without readb",
     (("UTMALDG.2D [UR4], [R2]", 1, 7, 7, 0),), {}, ("S5",)),
    # a token-less fence with no consumer is legal
    ("S6 FENCE without wrtdb",
     (("FENCE.VIEW.ASYNC.S", 1, 7, 7, 0), ("BAR.SYNC 0x0", 6, 7, 7, 0)),
     {}, ("S6",)),
    # a flow break does not end the token / DEPBAR-floor reasoning
    ("S6 token past a taken branch to the BAR",
     (("FENCE.VIEW.ASYNC.S", 2, 0, 7, 0), ("BRA 0x30", 5, 7, 7, 0),
      SELFCHECK_NOP, ("BAR.SYNC 0x0", 6, 7, 7, 0), ("EXIT", 5, 7, 7, 1)),
     {}, ("S6",)),
    ("S6 token past a taken branch, BAR waits -> clean",
     (("FENCE.VIEW.ASYNC.S", 2, 0, 7, 0), ("BRA 0x30", 5, 7, 7, 0),
      SELFCHECK_NOP, ("BAR.SYNC 0x0", 6, 7, 7, 1), ("EXIT", 5, 7, 7, 0)),
     {}, ()),
    ("S6 token, guarded branch: one path skips the wait",
     (("FENCE.VIEW.ASYNC.S", 2, 0, 7, 0), ("@P0 BRA 0x40", 5, 7, 7, 0),
      ("DEPBAR.LE SB0, 0x0", 2, 7, 7, 0), ("BRA 0x50", 5, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0), ("EXIT", 5, 7, 7, 0)),
     {}, ("S6",)),
    ("S6 token, guarded branch: both paths wait -> clean",
     (("FENCE.VIEW.ASYNC.S", 2, 0, 7, 0), ("@P0 BRA 0x40", 5, 7, 7, 0),
      ("DEPBAR.LE SB0, 0x0", 2, 7, 7, 0), ("BRA 0x50", 5, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 1), ("EXIT", 5, 7, 7, 0)),
     {}, ()),
    ("S6 token outstanding at an indirect branch -> unresolved",
     (("FENCE.VIEW.ASYNC.S", 2, 0, 7, 0), ("BRX R2 -0x10", 5, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0), ("EXIT", 5, 7, 7, 0)),
     {}, ("S6",)),
    ("S10 shared read 2 cycles after DEPBAR across a taken branch",
     (("DEPBAR.LE SB0, 0x0", 1, 7, 7, 0), ("BRA 0x40", 1, 7, 7, 0),
      ("NOP", 15, 7, 7, 0), ("NOP", 15, 7, 7, 0),
      ("LDS R24, [R17]", 4, 0, 7, 0), ("EXIT", 5, 7, 7, 1)),
     {"arch": "sm_103a"}, ("S10",)),
    ("S10 shared read 4 cycles after DEPBAR across a taken branch -> clean",
     (("DEPBAR.LE SB0, 0x0", 3, 7, 7, 0), ("BRA 0x40", 1, 7, 7, 0),
      ("NOP", 15, 7, 7, 0), ("NOP", 15, 7, 7, 0),
      ("LDS R24, [R17]", 4, 0, 7, 0), ("EXIT", 5, 7, 7, 1)),
     {"arch": "sm_103a"}, ()),
    ("S7 wait 1cy after set",
     (("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 1)), {}, ("S7",)),
    ("S7 wait 2cy after set -> clean",
     (("LDG.E R4, [R2]", 2, 0, 7, 0),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 1)), {}, ()),
    ("S7 USETMAXREG setter exempt",
     # the attested spelling (USETMAXREG_I); an operand-less one is S0
     (("USETMAXREG.DEALLOC 0x60", 1, 0, 7, 0),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 1)), {}, ()),
    ("S1 waw in-flight dest clobber",
     (("LDG.E R4, [R2]", 1, 0, 7, 0), SELFCHECK_NOP,
      ("MOV R4, 0x1", 1, 7, 7, 0)), {}, ("S1",)),
    ("S1 LDGMC unsb result",
     (("LDGMC.E.ADD.F32.RN R4, [R12]", 1, 7, 7, 0), SELFCHECK_NOP,
      ("FADD R5, R4, R4", 1, 7, 7, 0)), {}, ("S1",)),
    ("S1 LDGMC waited -> clean",
     (("LDGMC.E.ADD.F32.RN R4, [R12]", 2, 0, 7, 0), SELFCHECK_NOP,
      ("FADD R5, R4, R4", 1, 7, 7, 1)), {}, ()),
    ("S1 QSPC unsb result",
     (("QSPC.E.S P0, RZ, [R4]", 1, 7, 7, 0), SELFCHECK_NOP,
      ("SEL R5, R6, R7, P0", 1, 7, 7, 0)), {}, ("S1",)),
    ("S4 DMMA stripped readb",
     (("DMMA.884 R4, R8, R10, R4", 1, 0, 7, 0), SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {}, ("S4",)),
    ("S4 DMMA own-wrtdb waited clean",
     (("DMMA.884 R4, R8, R10, R4", 2, 0, 7, 0),
      ("NOP", 2, 7, 7, 1),
      ("MOV R8, 0x1", 1, 7, 7, 0)), {}, ()),
    ("S4 IMMA stripped readb",
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 1, 0, 7, 0),
      SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {}, ("S4",)),
    # off-gate NVIDIA ships IMMA with no scoreboards, so neither demand may fire
    ("S4 IMMA arch-gated off sm_120a",
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 1, 7, 7, 0),
      SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {"arch": "sm_120a"}, ()),
    ("S4 IMMA arch-gated off sm_90a",
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 1, 0, 7, 0),
      SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {"arch": "sm_90a"}, ()),
    ("S1 IMMA arch-gated off sm_120a",
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 1, 7, 7, 0),
      SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {"arch": "sm_120a"}, ()),
    ("S3 IMMA barrier illegal on sm_120a",
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 2, 0, 7, 0),
      SELFCHECK_NOP,
      ("STS.64 [R20], R4", 1, 7, 7, 1)), {"arch": "sm_120a"}, ("S3",)),
    ("S4 DMMA owsb gmem overwriter",
     (("DMMA.884 R4, R8, R10, R4", 1, 0, 7, 0), SELFCHECK_NOP,
      ("LDG.E R8, [R20]", 1, 1, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {}, ()),
    ("S5 UTCCP without readb",
     (("UTCCP.T.S.4x32dp128bit tmem[UR23], gdesc[UR46]", 1, 7, 7, 0),),
     {}, ("S5",)),
    ("S5 UTMAREDG without readb",
     (("UTMAREDG.4D.ADD [UR8], [UR4]", 1, 7, 7, 0),), {}, ("S5",)),
    # strict mode (B1/B2): the forbidden cover classes flag, the measured-legal covers
    # stay accepted (broad mode)
    ("strict wide-I2F under MUFU fires",        # B1: wide I2F under MUFU
     (("I2F.F32.S64 R4, R6", 2, 7, 7, 0),
      ("MUFU.RCP R8, R9", 2, 0, 7, 0),
      ("LOP3.LUT R10, R4, R8, R10, 0x96, !PT", 2, 7, 7, 1)),
     {"strict": True}, ("S1",)),
    ("strict wide-I2F self-cover clean",        # measured ELIDE 48/48
     (("I2F.F32.S64 R4, R6", 2, 7, 7, 0),
      ("I2F.F32.S64 R8, R10", 2, 0, 7, 0),
      ("LOP3.LUT R12, R4, R8, R12, 0x96, !PT", 2, 7, 7, 1)),
     {"strict": True}, ()),
    ("strict narrow-I2F under MUFU clean",      # I2FN<-XU: measured ELIDE
     (("I2F.F32.U16 R4, R6", 2, 7, 7, 0),
      ("MUFU.RCP R8, R9", 2, 0, 7, 0),
      ("LOP3.LUT R10, R4, R8, R10, 0x96, !PT", 2, 7, 7, 1)),
     {"strict": True}, ()),
    ("strict narrow cross-root XU clean",       # POPC<-XU: measured ELIDE
     (("POPC R4, R6", 2, 7, 7, 0),
      ("MUFU.RCP R8, R9", 2, 0, 7, 0),
      ("LOP3.LUT R10, R4, R8, R10, 0x96, !PT", 2, 7, 7, 1)),
     {"strict": True}, ()),
    ("strict predicated unsb cover holds",      # B2: a guarded setter's cover:
     (("REDUX.SUM UR4, R5", 2, 7, 7, 0),        # a guarded setter covers
      ("@P0 REDUX.SUM UR6, R7", 2, 0, 7, 0),
      ("@P0 MOV R10, UR6", 2, 7, 7, 1),
      ("@!P0 MOV R11, UR4", 2, 7, 7, 0)),
     {"strict": True}, ()),
    ("strict unguarded unsb cover clean",       # the cover that is real
     (("REDUX.SUM UR4, R5", 2, 7, 7, 0),
      ("REDUX.SUM UR6, R7", 2, 0, 7, 0),
      ("MOV R10, UR6", 2, 7, 7, 1),
      ("MOV R11, UR4", 2, 7, 7, 0)),
     {"strict": True}, ()),
    ("strict predicated sb cover holds",        # scoreboarded side
     (("MUFU.RCP R4, R6", 2, 1, 7, 0),          # lastww/cov advancement
      ("@P0 MUFU.RCP R8, R9", 2, 0, 7, 0),
      ("@P0 FFMA R10, R8, R8, R10", 2, 7, 7, 1),
      ("@!P0 FFMA R11, R4, R4, R11", 2, 7, 7, 0)),
     {"strict": True}, ()),
    ("strict predicated readb cover fires",     # B2, R side: lastwr /
     (("STG.E [R2], R4", 2, 7, 7, 0),           # unsb_r retirement
      ("@P0 LDS R8, [R10]", 2, 7, 0, 0),
      ("@P0 NOP", 2, 7, 7, 1),
      ("MOV R4, 0x1", 1, 7, 7, 0)),
     {"strict": True}, ("S4",)),
    ("strict unguarded readb cover clean",
     (("STG.E [R2], R4", 2, 7, 7, 0),
      ("LDS R8, [R10]", 2, 7, 0, 0),
      ("NOP", 2, 7, 7, 1),
      ("MOV R4, 0x1", 1, 7, 7, 0)),
     {"strict": True}, ()),
    # Triton masked loads: only the last, guarded LDG sets a read barrier
    ("sm_120a guarded LDG readb covers",
     (("@!P3 LDG.E R12, desc[UR4][R8.64]", 1, 2, 7, 0),
      ("@!P6 LDG.E R18, desc[UR4][R8.64+0x20c]", 2, 2, 0, 0),
      ("MOV R8, R4", 1, 7, 7, 1)),
     {"strict": True, "arch": "sm_120a"}, ()),
    ("sm_103a guarded LDG readb fires",
     (("@!P3 LDG.E R12, desc[UR4][R8.64]", 1, 2, 7, 0),
      ("@!P6 LDG.E R18, desc[UR4][R8.64+0x20c]", 2, 2, 0, 0),
      ("MOV R8, R4", 1, 7, 7, 1)),
     {"strict": True, "arch": "sm_103a"}, ("S4",)),
    ("sm_120a guarded LDG readb skips STS",     # unmeasured reader form
     (("STS [R8], R12", 1, 7, 7, 0),
      ("@!P6 LDG.E R18, desc[UR4][R10.64]", 2, 2, 0, 0),
      ("MOV R8, R4", 1, 7, 7, 1)),
     {"strict": True, "arch": "sm_120a"}, ("S4",)),
    ("sm_120a guarded LDG.E.128 readb fires",   # unmeasured setter form
     (("@!P3 LDG.E R12, desc[UR4][R8.64]", 1, 2, 7, 0),
      ("@!P6 LDG.E.128 R16, desc[UR4][R10.64]", 2, 2, 0, 0),
      ("MOV R8, R4", 1, 7, 7, 1)),
     {"strict": True, "arch": "sm_120a"}, ("S4",)),
    ("sm_120a XU orderer covers",
     (("I2F.S16 R24, R28", 1, 1, 7, 0),
      ("I2F.S16 R26, R29", 1, 2, 7, 0),
      ("MOV R28, 0x1", 1, 7, 7, 0)),
     {"strict": True, "arch": "sm_120a"}, ()),
    ("sm_103a XU orderer fires",
     (("I2F.S16 R24, R28", 1, 1, 7, 0),
      ("I2F.S16 R26, R29", 1, 2, 7, 0),
      ("MOV R28, 0x1", 1, 7, 7, 0)),
     {"strict": True, "arch": "sm_103a"}, ("S4",)),
    ("sm_120a @!PT XU orderer fires",
     (("I2F.S16 R24, R28", 1, 1, 7, 0),
      ("@!PT I2F.S16 R26, R29", 1, 2, 7, 0),
      ("MOV R28, 0x1", 1, 7, 7, 0)),
     {"strict": True, "arch": "sm_120a"}, ("S4",)),
    # per-cell fixes (B-F2/F3/F4/F6)
    ("S1 R2UR unsb result on sm_89",
     (("R2UR UR4, R5", 2, 7, 7, 0), SELFCHECK_NOP,
      ("UIADD3 UR6, UR4, UR8, URZ", 1, 7, 7, 0)),
     {"arch": "sm_89"}, ("S1",)),
    ("S3 R2UR barrier legal on sm_89",
     (("R2UR UR4, R5", 2, 0, 7, 0), SELFCHECK_NOP,
      ("UIADD3 UR6, UR4, UR8, URZ", 1, 7, 7, 1)),
     {"arch": "sm_89"}, ()),
    ("S3 R2UR barrier illegal off-gate",
     (("R2UR UR4, R5", 2, 0, 7, 0), SELFCHECK_NOP,
      ("UIADD3 UR6, UR4, UR8, URZ", 1, 7, 7, 1)), {}, ("S3",)),
    ("S1 HSET2 unsb result on sm_75",
     (("HSET2.BF.AND R4, R5, R6, PT", 2, 7, 7, 0), SELFCHECK_NOP,
      ("FADD R7, R4, R8", 1, 7, 7, 0)),
     {"arch": "sm_75"}, ("S1",)),
    # sm_80 HMMA allocations are legal NVIDIA words but not demanded (168 raw-nosb
    # records in 7 kernels: the demand tier needs zero noise)
    ("S3 HMMA barrier legal on sm_80",
     (("HMMA.884.F32.F32 R4, R8, R10, R4", 2, 0, 7, 0), SELFCHECK_NOP,
      ("IMAD R20, R4, R4, R4", 1, 7, 7, 1)),
     {"arch": "sm_80"}, ()),
    ("S1 HMMA not demanded on sm_80",
     (("HMMA.884.F32.F32 R4, R8, R10, R4", 2, 7, 7, 0), SELFCHECK_NOP,
      ("IMAD R20, R4, R4, R4", 1, 7, 7, 0)),
     {"arch": "sm_80"}, ()),
    ("strict IMMA under DMMA cover fires",  # B-F4: IMMA<-DMMA = ALLOC
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 2, 7, 7, 0),
      ("DMMA.884 R20, R8, R10, R20", 2, 1, 7, 0),
      ("LOP3.LUT R30, R4, R20, R30, 0x96, !PT", 2, 7, 7, 2)),
     {"strict": True}, ("S1",)),
    ("strict DMMA self-cover clean",        # ptxas-real at -O1
     (("DMMA.884 R4, R8, R10, R4", 2, 7, 7, 0),
      ("DMMA.884 R20, R8, R10, R20", 2, 1, 7, 0),
      ("LOP3.LUT R30, R4, R20, R30, 0x96, !PT", 2, 7, 7, 2)),
     {"strict": True}, ()),
    ("strict IMMA self-cover sm_103a clean",  # measured elide arch
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 2, 7, 7, 0),
      ("IMMA.16816.S8.S8 R20, R8.ROW, R10.COL, R20", 2, 1, 7, 0),
      ("LOP3.LUT R30, R4, R20, R30, 0x96, !PT", 2, 7, 7, 2)),
     {"strict": True, "arch": "sm_103a"}, ()),
    ("strict IMMA self-cover sm_100a fires",  # no-elis + wrt 1.000
     (("IMMA.16816.S8.S8 R4, R8.ROW, R10.COL, R4", 2, 7, 7, 0),
      ("IMMA.16816.S8.S8 R20, R8.ROW, R10.COL, R20", 2, 1, 7, 0),
      ("LOP3.LUT R30, R4, R20, R30, 0x96, !PT", 2, 7, 7, 2)),
     {"strict": True}, ("S1",)),
    ("S4 DMMA stripped readb sm_90a",       # B-F6: NVIDIA readb .578
     (("DMMA.884 R4, R8, R10, R4", 1, 0, 7, 0), SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {"arch": "sm_90a"}, ("S4",)),
    ("S4 DMMA stripped readb sm_89",        # B-F6: NVIDIA readb .282
     (("DMMA.884 R4, R8, R10, R4", 1, 0, 7, 0), SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {"arch": "sm_89"}, ("S4",)),
    ("S4 DMMA stripped readb sm_80",        # NVIDIA readb .318
     (("DMMA.884 R4, R8, R10, R4", 1, 0, 7, 0), SELFCHECK_NOP,
      ("MOV R8, 0x1", 1, 7, 7, 0)), {"arch": "sm_80"}, ("S4",)),
    # A kernel raced on an H100 because a clock stamp (CS2R) overwrote R0 after both LDS
    # issued, before the store had read it.  A deferred
    # sync orders the store before the LDS's data, not before its issue.
    ("S4 STS source after a deferred sync and an unwaited LDS (sm_90a)",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC.DEFER_BLOCKING 0x0", 6, 7, 7, 0),
      ("LDS R11, [R9]", 4, 0, 7, 0),
      ("LDS R13, [R9+0x20]", 4, 1, 7, 0),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0),
      ("STG.E desc[UR6][R4.64], R11", 1, 7, 7, 0b1),
      ("STG.E desc[UR6][R4.64+0x20000], R13", 1, 7, 7, 0b10)),
     {"arch": "sm_90a"}, ("S4",)),
    ("S4 STS source after the LDS's result is waited -> clean",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC.DEFER_BLOCKING 0x0", 6, 7, 7, 0),
      ("LDS R11, [R9]", 4, 0, 7, 0),
      ("LDS R13, [R9+0x20]", 4, 1, 7, 0),
      ("STG.E desc[UR6][R4.64], R11", 1, 7, 7, 0b1),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0),
      ("STG.E desc[UR6][R4.64+0x20000], R13", 1, 7, 7, 0b10)),
     {"arch": "sm_90a"}, ()),
    ("S4 STS source written by an LDS after a deferred sync -> clean",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC.DEFER_BLOCKING 0x0", 6, 7, 7, 0),
      ("LDS R11, [R9]", 4, 0, 7, 0),
      ("LDS R0, [R9+0x20]", 4, 1, 7, 0),
      ("STG.E desc[UR6][R4.64], R11", 1, 7, 7, 0b1),
      ("STG.E desc[UR6][R4.64+0x20000], R0", 1, 7, 7, 0b10)),
     {"arch": "sm_90a"}, ()),
    # Measured with fuzzed schedules: on an H100 a store's source overwritten
    # 6 cycles after a plain BAR.SYNC reached the store in almost every run; on an A100
    # and an L4 it never did at 6 cycles, but it did at 1 on all three GPUs.
    ("S4 STS source 6 cycles after a plain BAR.SYNC (sm_90a)",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0)),
     {"arch": "sm_90a"}, ("S4",)),
    ("S4 STS source 6 cycles after a plain BAR.SYNC -> clean (sm_80)",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0)),
     {"arch": "sm_80"}, ()),
    ("S4 STS source 1 cycle after a plain BAR.SYNC (sm_89)",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC 0x0", 1, 7, 7, 0),
      ("MOV R0, 0x1", 1, 7, 7, 0)),
     {"arch": "sm_89"}, ("S4",)),
    ("S4 STS source after a plain BAR.SYNC and the LDS's waited result -> clean",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0),
      ("LDS R11, [R9]", 4, 0, 7, 0),
      ("STG.E desc[UR6][R4.64], R11", 1, 7, 7, 0b1),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0)),
     {"arch": "sm_90a"}, ()),
)
# X1/X2 are INFO idioms: a re-set of a live index plus a wait on an idle one
SELFCHECK_X_ROWS = (("LDG.E R4, [R2]", 4, 0, 7, 0),
                    ("LDG.E R8, [R6]", 4, 0, 7, 0),
                    ("NOP", 1, 7, 7, 2))

# cfg=True probes on the 16*i branch grid: what the walk adds over the linear scan
CFG_PROBES = (
    ("CFG cross-edge wait covers",
     (("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BRA 0x30", 1, 7, 7, 0),
      SELFCHECK_NOP,
      ("NOP", 1, 7, 7, 1),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {"cfg": True}, ()),
    # linear mode: INFO only
    ("CFG cross-edge uncovered fires",
     (("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BRA 0x30", 1, 7, 7, 0),
      SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {"cfg": True}, ("S1",)),
    # the linear scan retires at the fall-through wait and misses the taken path
    ("CFG one uncovered path fires",
     (("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BRA 0x40", 1, 7, 7, 0),
      ("NOP", 1, 7, 7, 1),
      ("BRA 0x50", 1, 7, 7, 0),
      SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {"cfg": True}, ("S1",)),
    ("CFG disjoint paths proven clean",
     (("@P0 BRA 0x40", 1, 7, 7, 0),
      ("LDG.E R4, [R2]", 1, 0, 7, 0),
      SELFCHECK_NOP,
      ("EXIT", 1, 7, 7, 0),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {"cfg": True}, ()),
    ("CFG loop-carried wait covers",
     (SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 1),
      ("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BRA 0x10", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ()),
    ("CFG loop-carried uncovered fires",
     (SELFCHECK_NOP,
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0),
      ("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BRA 0x10", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ("S1",)),
    ("CFG BREAK falls through: no skip path to the BSSY target",
     (SELFCHECK_NOP,
      ("BSSY.RELIABLE B1, 0x60", 1, 7, 7, 0),
      ("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BREAK.RELIABLE B1", 1, 7, 7, 0),
      ("IMAD R5, R4, R4, R4", 2, 7, 7, 1),
      ("BSYNC.RELIABLE B1", 1, 7, 7, 0),
      ("IMAD R6, R4, R4, R4", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ()),
    ("CFG BRA to the BSSY target skips the wait: fires",
     (SELFCHECK_NOP,
      ("BSSY.RELIABLE B1, 0x60", 1, 7, 7, 0),
      ("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("@P0 BRA 0x60", 1, 7, 7, 0),
      ("IMAD R5, R4, R4, R4", 2, 7, 7, 1),
      ("BSYNC.RELIABLE B1", 1, 7, 7, 0),
      ("IMAD R6, R4, R4, R4", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ("S1",)),
    ("CFG S7 across ft edge fires",
     (SELFCHECK_NOP,
      ("LDG.E R4, [R2]", 1, 0, 7, 0),
      ("NOP", 1, 7, 7, 1),
      ("@P0 BRA 0x20", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ("S7",)),
    ("CFG S7 across ft edge 2cy clean",
     (SELFCHECK_NOP,
      ("LDG.E R4, [R2]", 2, 0, 7, 0),
      ("NOP", 1, 7, 7, 1),
      ("@P0 BRA 0x20", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ()),
    ("CFG loop-carried WAR fires",
     (SELFCHECK_NOP,
      ("MOV R4, 0x1", 1, 7, 7, 0),
      ("STG.E [R2], R4", 1, 7, 0, 0),
      ("@P0 BRA 0x10", 1, 7, 7, 0),
      ("NOP", 1, 7, 7, 1)), {"cfg": True}, ("S4",)),
    ("CFG loop-carried WAR wait covers",
     (SELFCHECK_NOP,
      ("NOP", 1, 7, 7, 1),
      ("MOV R4, 0x1", 1, 7, 7, 0),
      ("STG.E [R2], R4", 1, 7, 0, 0),
      ("@P0 BRA 0x10", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ()),
    # the consumer sits above the producer and the BRA clears the linear unsb state
    ("CFG loop-carried nosb fires",
     (("IMAD R5, R4, R4, R4", 1, 7, 7, 0),
      ("LDG.E R4, [R2]", 1, 7, 7, 0),
      ("BRA 0x0", 1, 7, 7, 0)), {"cfg": True}, ("S1",)),
    ("CFG loop-carried nosb cover clean",
     (("FFMA R5, R4, R4, R4", 1, 7, 7, 0),
      ("MUFU.RCP R4, R3", 1, 7, 7, 0),
      ("MUFU.RCP R8, R7", 2, 1, 7, 0),
      ("NOP", 1, 7, 7, 2),
      ("@P0 BRA 0x0", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ()),
    # the linear scan loses the event at the EXIT in between
    ("CFG cross-edge nosb fires",
     (("LDG.E R4, [R2]", 1, 7, 7, 0),
      ("@P0 BRA 0x30", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0)), {"cfg": True}, ("S1",)),
    ("CFG dead-path nosb clean",
     (("LDG.E R4, [R2]", 1, 7, 7, 0),
      ("BRA 0x30", 1, 7, 7, 0),
      ("IMAD R5, R4, R4, R4", 1, 7, 7, 0),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True}, ()),
    ("CFG S2UR in flight at EXIT fires",
     (("S2UR UR4, SR_CTAID.X", 2, 0, 7, 0),
      SELFCHECK_NOP,
      ("EXIT", 1, 7, 7, 0)), {"cfg": True, "arch": "sm_120a"}, ("S1",)),
    ("CFG EXIT waits the S2UR -> clean",
     (("S2UR UR4, SR_CTAID.X", 2, 0, 7, 0),
      SELFCHECK_NOP,
      ("EXIT", 1, 7, 7, 1)), {"cfg": True, "arch": "sm_120a"}, ()),
    ("CFG guarded EXIT unwaited fires",
     (("LDCU UR4, c[0x0][0x380]", 2, 0, 7, 0),
      ("@P0 EXIT", 2, 7, 7, 0),
      ("NOP", 1, 7, 7, 1),
      ("EXIT", 1, 7, 7, 0)), {"cfg": True, "arch": "sm_100a"}, ("S1",)),
    ("CFG vector write pending at EXIT clean",
     (("LDG.E R4, [R2]", 2, 0, 7, 0),
      SELFCHECK_NOP,
      ("EXIT", 1, 7, 7, 0)), {"cfg": True, "arch": "sm_103a"}, ()),
    ("CFG off the gate (sm_80) clean",
     (("S2UR UR4, SR_CTAID.X", 2, 0, 7, 0),
      SELFCHECK_NOP,
      ("EXIT", 1, 7, 7, 0)), {"cfg": True, "arch": "sm_80"}, ()),
    # an edge credits silicon only.  LDG|LDG elides at >= 4 on sm_100a; a
    # not-taken branch used to credit 7 and pass the overwrite 2 cycles after the read
    ("CFG not-taken edge credits nothing",
     (("LDG.E R6, [R4]", 1, 0, 7, 0),
      ("@P0 BRA 0x60", 1, 7, 7, 0),
      ("LDG.E R4, [R8]", 2, 1, 7, 0),
      ("IADD3 R10, R6, R4, RZ", 2, 7, 7, 3),
      ("STG.E [R2], R10", 2, 7, 7, 0),
      ("EXIT", 5, 7, 7, 0),
      ("EXIT", 5, 7, 7, 0)), {"cfg": True, "arch": "sm_100a"}, ("S4",)),
    # ... a taken stall-1 BRA keeps its redirect (the target issues 10 after it): 11 >= 4
    ("CFG taken edge keeps the redirect",
     (("LDG.E R6, [R4]", 1, 0, 7, 0),
      ("BRA 0x30", 1, 7, 7, 0),
      ("EXIT", 5, 7, 7, 0),
      ("LDG.E R4, [R8]", 2, 1, 7, 0),
      ("IADD3 R10, R6, R4, RZ", 2, 7, 7, 3),
      ("STG.E [R2], R10", 2, 7, 7, 0),
      ("EXIT", 5, 7, 7, 0)), {"cfg": True, "arch": "sm_100a"}, ()),
    # a deferred sync across an edge: the sync mark rides the frozen state into the LDS's block
    ("CFG deferred sync over an edge, an unwaited LDS fires",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC.DEFER_BLOCKING 0x0", 6, 7, 7, 0),
      ("BRA 0x30", 1, 7, 7, 0),
      ("LDS R11, [R9]", 4, 0, 7, 0),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0),
      ("STG.E desc[UR6][R4.64], R11", 1, 7, 7, 0b1)),
     {"cfg": True, "arch": "sm_90a"}, ("S4",)),
    ("CFG deferred sync over an edge, the LDS's own write is clean",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC.DEFER_BLOCKING 0x0", 6, 7, 7, 0),
      ("BRA 0x30", 1, 7, 7, 0),
      ("LDS R0, [R9]", 4, 0, 7, 0),
      ("STG.E desc[UR6][R4.64], R0", 1, 7, 7, 0b1)),
     {"cfg": True, "arch": "sm_90a"}, ()),
    # a plain sync across an edge: a plain sync's mark rides into the next block off the measured
    # arches, and a measured arch's completion does too
    ("CFG plain sync over an edge, an overwrite fires (sm_90a)",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0),
      ("BRA 0x30", 1, 7, 7, 0),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0)),
     {"cfg": True, "arch": "sm_90a"}, ("S4",)),
    ("CFG plain sync over an edge on sm_89 is clean",
     (("STS [R7], R0", 1, 7, 7, 0),
      ("BAR.SYNC 0x0", 6, 7, 7, 0),
      ("BRA 0x30", 1, 7, 7, 0),
      ("CS2R.32 R0, SR_CLOCKLO", 1, 7, 7, 0)),
     {"cfg": True, "arch": "sm_89"}, ()),
)
# An RZ prefetch isolates the reset: a dest-carrying re-setter would also be a
# loop-carried gmem WAW.
CFG_X1_LOOP_ROWS = (("LDG.E RZ, [R2]", 4, 0, 7, 0),
                    ("@P0 BRA 0x0", 1, 7, 7, 0),
                    ("NOP", 1, 7, 7, 1))
# a register in flight at an unresolved branch: a blocking X3
CFG_UNRES_ROWS = (("LDG.E R4, [R2]", 1, 0, 7, 0),
                  ("BRA 0x600", 1, 7, 7, 0),
                  ("IMAD R5, R4, R4, R4", 1, 7, 7, 0))


def selfcheck_go(rows, arch="sm_100a", **kw):
    texts = [r[0] for r in rows]
    return verify_barriers(
        texts, None, [r[1] for r in rows], [0] * len(rows),
        [r[2] for r in rows], [r[3] for r in rows],
        [r[4] for r in rows], arch, **kw)


def _rules(rows, **kw):
    return sorted({h.rule for h in blocking(selfcheck_go(rows, **kw))})


def grp_coverage_audit(tables=None, policy=None, exempt=None):
    """Every GRP root must be handled by the generator: in an allocation table, named in
    barrier_policy, or exempt with a reason in barriers.DOCUMENTED_EXEMPT (LDGMC, UTCCP, UTMAREDG,
    MOVM and CCTL once sat in GRP unallocated).  Returns sorted problems; empty == PASS."""
    from sass_sched import barriers as _bar   # lazy: no import cycle
    if tables is None:
        tables = (_bar.ALWAYS_W, _bar.VAR_W, _bar.ARCH_W, _bar.STORE_R,
                  _bar.TOKEN_R, _bar.WAR_R, _bar.ATOMICS,
                  _bar.TOKEN_WAITERS)
    if policy is None:
        policy = _bar.POLICY_NAMED
    if exempt is None:
        exempt = _bar.DOCUMENTED_EXEMPT
    covered = set(policy).union(*tables)
    problems = []
    for root in sorted(GRP):
        if root in covered:
            continue
        reason = exempt.get(root)
        if isinstance(reason, str) and reason.strip():
            continue
        problems.append(
            "GRP root %r (family %r) is in NO generator allocation "
            "table, not POLICY_NAMED, and has no DOCUMENTED_EXEMPT "
            "reason" % (root, GRP[root]))
    for root in sorted(exempt):
        if root in covered:
            problems.append(
                "DOCUMENTED_EXEMPT root %r is ALSO generator-covered "
                "-- stale exemption" % root)
        elif not (isinstance(exempt[root], str) and exempt[root].strip()):
            problems.append(
                "DOCUMENTED_EXEMPT root %r has no reason string" % root)
    return sorted(problems)


def _check(label, detail, ok, fail=None, why="", more=()):
    """One selfcheck line: ``label detail ok|FAIL<why>``, then the ``more`` lines; a
    failure adds ``fail`` (default the label) to the FAILURES list."""
    return label, detail, ok, [label] if fail is None else fail, why, more


def _selfchecks():
    """A _check per probe."""
    for name, rows, kw, want in SELFCHECK_PROBES + CFG_PROBES:
        got = _rules(rows, **kw)
        yield _check(name, "want=%-12s got=%-12s" % (",".join(want) or "-", ",".join(got) or "-"),
                     got == sorted(want))
    hz = selfcheck_go(SELFCHECK_X_ROWS)
    x1, x2 = ([h for h in hz if h.rule == r] for r in ("X1", "X2"))
    yield _check("X1 reset-live / X2 idle-wait", "X1=%d X2=%d" % (len(x1), len(x2)),
                 bool(x1 and x2), ["X1/X2"])
    # the linear probes must verify identically under the cfg walk
    par = [name for name, rows, kw, _want in SELFCHECK_PROBES
           if _rules(rows, **kw) != _rules(rows, cfg=True, **kw)]
    yield _check("CFG parity on linear probes", "mismatches=%d" % len(par), not par, par,
                 " %s" % par)
    hz = selfcheck_go(CFG_X1_LOOP_ROWS, cfg=True)
    x1 = [h for h in hz if h.rule == "X1"]
    yield _check("CFG X1 loop reset-before-wait",
                 "X1=%d blocking=%d" % (len(x1), len(blocking(hz))),
                 bool(x1) and not blocking(hz), ["CFG X1 loop"])
    hz = selfcheck_go(CFG_UNRES_ROWS, cfg=True)
    x3 = [h for h in hz if h.rule == "X3" and h.kind == "transfer-unresolved"]
    yield _check("CFG X3 unresolved refusal", "X3=%d blocking=%d" % (len(x3), len(blocking(hz))),
                 bool(x3) and blocking(hz) == x3, ["CFG X3 unresolved"])
    # B4: the under-schedule drops the reference's wait, so U1 fires exactly there
    u_texts = ["LDG.E R4, [R2]", "NOP", "IMAD R5, R4, R4, R4"]
    ref_f = ([1, 1, 1], [0, 7, 7], [7, 7, 7], [0, 0, 1])   # waited
    gen_under = ([1, 1, 1], [0, 7, 7], [7, 7, 7], [0, 0, 0])  # no wait
    under, over = (blocking(undercoverage_vs_reference(
        u_texts, None, None, arch="sm_100a", ref_fields=ref_f, gen_fields=g))
        for g in (gen_under, ref_f))
    fired = [h for h in under if h.rule == UNDERCOVER_RULE]
    yield _check("B4 >=-NVIDIA coverage assert", "under=%d over=%d" % (len(fired), len(over)),
                 len(fired) == 1 and fired[0].kind == "undercover-raw" and not over,
                 ["B4 undercoverage"])
    probs = grp_coverage_audit()
    yield _check("GRP coverage audit", "problems=%d" % len(probs), not probs, more=probs[:10])
    # UNSB_CAP overflow fails closed: 65 outstanding loads, then a consumer of the first
    ov_rows = tuple(("LDG.E R%d, [R2]" % (4 + k), 1, 7, 7, 0) for k in range(UNSB_CAP + 1)) \
        + (("IMAD R100, R4, R4, R4", 1, 7, 7, 0),)
    for cfg in (False, True):
        got = _rules(ov_rows, cfg=cfg)
        yield _check("UNSB overflow fires (cfg=%s)" % cfg, "got=%-6s" % (",".join(got) or "-"),
                     got == ["S1"], ["unsb-overflow cfg=%s" % cfg])


def run_selfcheck():
    """Synthetic probes: each rule must fire on a violation and stay silent on the
    fixed schedule. The caller has loaded the learned read/write table and the pipes."""
    fails = []
    for label, detail, ok, fail, why, more in _selfchecks():
        print("  %-34s %s %s" % (label, detail, "ok" if ok else "FAIL" + why))
        for p in more:
            print("      %s" % p)
        if not ok:
            fails += fail
    print("selfcheck: %s" % ("ALL OK" if not fails else "FAILURES: %s" % ", ".join(fails)))
    sys.exit(1 if fails else 0)
