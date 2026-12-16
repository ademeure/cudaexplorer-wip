"""Hidden constant spans: the reserved-field guard, and the cross-process cache of
schemas with their reserved-value override sidecars applied (`sass_assemble_augment` owns the
transform and its build).

The cache. An entry is the augmented schema's bytes in `aug_<sha24 of the bytes>.json`, which
the resident `sass serve` loads. It is found through an index file per (key, code map), where
the key is the sha256 of the schema's and the sidecar's bytes and the interpreter's identity,
and the code map is what the fresh interpreter that built the entry loaded
(`sass_assemble_augment.build_child_main`). An index entry is served only while every module in
its map would load the same bytes in a fresh build now (rsi_core.identity.would_load, which
also refuses bytecode older than its source), so a fix to the transform misses on an in-place
checkout, and a byte-identical checkout elsewhere hits. This process's memo of an entry it took
from the cache holds the same check, so a long-lived process sees a fix too.
"""
import contextlib
import hashlib
import importlib.machinery
import json
import os
import subprocess
import sys
import threading
import time

try:
    import fcntl                     # POSIX only; the cache lock degrades
except ImportError:                  # pragma: no cover - not POSIX
    fcntl = None

import sass_assemble_augment as _augment
from rsi_core import identity
from rsi_core.io import atomic_write_bytes, is_temp_name, read_json_object
from sass_client import _open_regular, spill_tempfile as _spill_tempfile
from sass_assemble_errors import ReservedFieldError, SchemaChangedError
from sass_assemble_text import _strip_line

# Hidden constant spans, interim. The promoted schemas lost the B6
# `reserved_overrides` sidecars, so the engine fills bits no text shows and
# nvdisasm does not print at its builder's default. Each entry is an (arch,
# routed variant) whose words the engine built wrong:
#   (((start, len, nvcc's value), ...), ((start, len, value), ...) when, evidence)
# A word holding another value is refused. `when` names the bits under which
# the span is hidden; a frozenset value matches any of its members. The
# evidence cites the b6-check row and a corpus scan ("corpus n/n"). Entries
# starting "KI-73" (`_RESERVED_LOUD`) are words nvdisasm refuses or misreads,
# so only an unverified assemble ships them. Remove an entry when its fix lands.
# The 13.5 epoch keyed each entry to the 13.5 variant that its 13.4 variant's
# words now route to, and removed six whose fix landed with the 13.5 schemas:
# sm_75 2065.MSM_LEA_R_P_R_I_I and 656.UIADD3_UR_UR_UR_UR, sm_80
# 2065.SYNTH_R_P_R_I_I, 656.UIADD3_UR_UR_UR_UR, 2193.ULEA_UR_UR_I_I and
# 2438.STG_UR_R. Each now routes to a variant (LEA_0811, UIADD3_1290, ULEA_1891,
# STG_1986) on which the old span is an operand or modifier nvcc sets, and the
# engine assembles every compact 13.5 corpus word of that variant it was tried on
# (up to 4,000 each) to nvcc's bits at the old span.
# sm_80 LDGSTS: the CONSTANT codes of the [77,5] scope group.
_LDGSTS80_CONSTANT = frozenset({1, 2, 3, 4, 9, 11, 13, 14, 15, 17, 18, 19, 20, 25, 27, 29, 30, 31})

RESERVED_FIELDS = {
    # sm_75
    ('sm_75', '2577.SYNTH_R_R_C_I'): (((64, 8, 0xff), (87, 4, 0xf),), (),
        "LEA.HI.SX32 R, R, c[]: the hidden carry-in, nvcc's !PT; b6-check "
        "tables/sm_75.json form 2577.SYNTH_R_R_C_I; corpus 150/150"),
    ('sm_75', 'ATOMS_038C'): (((64, 9, 0xff),), (),
        "b6-check tables/sm_75.json form 908.ATOMS_R_RI_R; corpus 4,855/4,855"
        "; 13.5: the variant is ATOMS_038C (13.4 908.ATOMS_R_RI_R), compact 13.5 corpus 4,401/4,401 at the guarded value"),
    ('sm_75', 'ST_1985'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "pre-existing; the address base's hidden .64 with base RZ; b6-check "
        "stageB/sm_75.breadth_analysis.json 2437.ST_RUR_R; corpus 28/28 "
        "(2,216 render the span or name a base: not judged)"
        "; 13.5: the variant is ST_1985 (13.4 2437.ST_RUR_R and 2437.ST_URI_R), compact 13.5 corpus 874/874 at the guarded value"),
    ('sm_75', 'STG_1986'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "pre-existing; the address base's hidden .64 with base RZ; b6-check "
        "stageB/sm_75.breadth_analysis.json 2438.STG_RURI_R and the elision census; corpus 2,288/2,288 "
        "(33,039 render the span or name a base: not judged)"
        "; 13.5: the variant is STG_1986 (13.4 2438.STG_RURI_R), compact 13.5 corpus 3,832/3,832 at the guarded value"),
    ('sm_75', 'LD_1980'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "pre-existing; the address base's hidden .64 with base RZ; b6-check "
        "stageB/sm_75.breadth_analysis.json 2432.LD_R_RURI and the elision census; corpus 199/199 (709 "
        "render the span or name a base: not judged)"
        "; 13.5: the variant is LD_1980 (13.4 2432.LD_R_RURI), compact 13.5 corpus 792/797 at the guarded value: "
        "the other 5 are LD.E.STRONG.CTA [URn] words, which 2432.LD_R_RURI owned too"),
    ('sm_75', 'LDG_1981'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "G5; pre-existing; the address base's hidden .64 with base RZ, as 2433.LDG_P_R_RURI; the ENGINE_kg4 "
        "corpus word gate's row at G5 (`LDG.E.64.SYS R64, [UR6]`); corpus 6,051/6,051 at base RZ (57,000 "
        "render the span or name a base: not judged)"
        "; 13.5: the variant is LDG_1981 (13.4 2433.LDG_P_R_RUR and 2433.LDG_P_R_RURI), compact 13.5 corpus 10,180/10,180 at the guarded value"),
    ('sm_75', 'ATOMG_19A8'): (((70, 1, 0x1),), ((24, 8, 0xff),),
        "G5; KI-59's residual: the `[URn+imm]` spelling's bit 70, the base's size, which no text shows (its "
        "group renders \"\" for both values), until the next epoch's absent_fill spec (ruling R5); the "
        "ENGINE_kg4 corpus word gate's row at G5 (`ATOMG.E.ADD.STRONG.GPU PT, RZ, [UR8+0xc], R142`); corpus "
        "1,094/1,094 at base RZ (no word names a base)"
        "; 13.5: the variant is ATOMG_19A8 (13.4 2472.ATOMG_P_R_RURI_R), compact 13.5 corpus 626/626 at the guarded value"),
    ('sm_75', 'RED_098E'): (((79, 1, 0x1),), ((80, 1, 0x0),),
        "KI-73; RED's weak scope (`RED.E.ADD.F32.FTZ.RN.SYS [R2], R63`): [79,2] is the semantics field, 1 no "
        "token, 2 STRONG, 0 INVALID0, nvdisasm's reading of the engine's word; 8c's follow-up to the kg4 "
        "gate B rows (g5/epoch KI-71); corpus 32/32 (24,372 .STRONG words, [80] = 1: not judged); the v6 "
        "census refuses all 32 weak corpus texts, and no other"
        "; 13.5: the variant is RED_098E (13.4 2446.RED_RI_R), compact 13.5 corpus 24/24 at the guarded value"),
    ('sm_75', 'ATOM_198A'): (((70, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; 13.5 only: the `[URn+imm]` spelling's bit 70, the hidden .64 of the base register when it is RZ "
        "(ATOMG_19A8's class); 13.5 made 13.4's reserved_bits (70,2) the base's dtype_int modifier and the engine "
        "builds 0 where nvcc writes 1, a word nvdisasm reads as nvcc's text; 13.4's 2442.ATOM_P_R_URI_R built all "
        "of them right; build7 corpus 454/454 at base RZ"),
    # sm_80
    ('sm_80', '2577.SYNTH_R_R_C_I'): (((64, 8, 0xff), (87, 4, 0xf),), (),
        "LEA.HI.SX32 R, R, c[]: the hidden carry-in, nvcc's !PT; b6-check "
        "tables/sm_80.json form 2577.SYNTH_R_R_C_I; corpus 389/389"),
    ('sm_80', '2193.SYNTH_UR_UR_I_I'): (((64, 6, 0x3f), (87, 4, 0xf),), (),
        "pre-existing; b6-check stageB/sm_80.breadth_analysis.json 2193.SYNTH_UR_UR_I_I; corpus 605/605"),
    # sm_80 LDGSTS .CONSTANT with a UR: on 13.4 nvcc routed every such text to
    # 3502.SYNTH_MEM_MEM (bit 76 set) and the engine built it through the two
    # 3502.LDGSTS_RURI_* variants; 13.5 merges all three into LDGSTS_1DAE, whose
    # .CONSTANT words ([77,5]'s CONSTANT codes) the engine still builds with [76] = 0
    ('sm_80', 'LDGSTS_1DAE'): (((76, 1, 0x1),), ((77, 5, _LDGSTS80_CONSTANT),),
        "G5; LDGSTS .CONSTANT with a UR, as sm_89's 3502.LDGSTS_RURI_RI_P; the ENGINE_kg4 corpus word gate's "
        "row at G5 (`@P4 LDGSTS.E.BYPASS.LTC128B.128.CONSTANT [R46+UR6+0x800], [R40.64]`); corpus: all 1,980 "
        ".CONSTANT words route to 3502.SYNTH_MEM_MEM and hold [76] = 1, none of the 3,741 words routed here "
        "has a .CONSTANT scope (not judged)"
        "; 13.5: the variant is LDGSTS_1DAE (13.4 3502.LDGSTS_RURI_RI_P and 3502.LDGSTS_RURI_R_P), compact 13.5 corpus 186/186 at the guarded value"),
    ('sm_80', 'LDG_1981'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "pre-existing; the address base's hidden .64 with base RZ; b6-check "
        "stageB/sm_80.breadth_analysis.json 2433.LDG_P_R_RUR; corpus 139/139 "
        "(754 render the span or name a base: not judged)"
        "; 13.5: the variant is LDG_1981 (13.4 2433.LDG_P_R_RUR), compact 13.5 corpus 25/25 at the guarded value"),
    ('sm_80', 'QSPC_19AA'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "pre-existing; the address base's hidden .64 with base RZ; b6-check "
        "stageB/sm_80.breadth_analysis.json 2474.QSPC_P_R_RURI; corpus 4/4"
        "; 13.5: the variant is QSPC_19AA (13.4 2474.QSPC_P_R_RURI), compact 13.5 corpus 21/21 at the guarded value"),
    ('sm_80', 'LD_1980'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "pre-existing; the address base's hidden .64 with base RZ; b6-check "
        "stageB/sm_80.breadth_analysis.json 2432.MSM_RR_LD_R_MEM; corpus 4/4"
        "; 13.5: the variant is LD_1980 (13.4 2432.MSM_RR_LD_R_MEM), compact 13.5 corpus 39/39 at the guarded value"),
    ('sm_80', 'RED_198E'): (((90, 1, 0x1),), ((91, 1, 0x1),),
        "KI-73; RED [R.64+imm]: bit 90 beside the .64 at [91], nvcc's 1; at 0 nvdisasm refuses the word (the "
        "descriptor UR at [64,6], KI-69, reads alike and is not judged); kg4 gate B (g5/epoch KI-71) sm_80 "
        "2446.RED_RURI_R; corpus 62,166/62,166; the v6 census refuses all 24,590 distinct corpus texts "
        "routed there and 4 usability-corpus RED texts (the engine builds no [R.64] RED right), and no "
        "other"
        "; 13.5: the variant is RED_198E (13.4 2446.RED_RURI_R), compact 13.5 corpus 3,898/3,898 at the guarded value"),
    ('sm_80', 'LDG_0381'): (((76, 1, 0x0), (90, 1, 0x0), (91, 1, 0x0),), (),
        "KI-73; LDG with a 32-bit address (`LDG.E R2, [R4]`, opcode 0x381): nvdisasm refuses [91] = 1; [76] "
        "and [90] read alike and are judged as KI-70's hidden constants are; nvcc's words route to "
        "897.SYNTH_P_R_MEM; kg4 gate B (g5/epoch KI-71) sm_80 897.SYNTH_P_R_MEM; corpus 0/0 (no corpus word "
        "routes here; all 11,418 of the opcode route to 897.SYNTH_P_R_MEM and hold 0 at all three); the v6 "
        "census refuses 4,701 of their 7,061 distinct texts where no oracle runs (those with neither an "
        "offset nor a trailing predicate; the other 2,360 assemble to nvcc's word), and no other"
        "; 13.5: the variant is LDG_0381 (13.4 897.SYNTH_R_MEM), compact 13.5 corpus 2,966/2,966 at the guarded value"),
    ('sm_80', 'F2FP_023E'): (((24, 8, 0xff),), ((78, 1, 0x1),),
        "KI-73; F2FP .MERGE_C: [24,8] is no operand there, nvcc's RZ; the engine puts the first source "
        "there, so nvdisasm reads the source at [32,8] as the next operand and loses the first (another "
        "value there is judged as KI-70's hidden constants are); nvcc's words route to "
        "574.F2FP_MUX_F2FP_R_R_R_1_R_R_R; kg4 gate B (g5/epoch KI-71) sm_80 574.F2FP_MUX_F2FP_R_R_R_1_R_R_R; "
        "corpus 0/0 (no .MERGE_C word routes here; 670,002 .PACK_AB words, [78] = 0: not judged; the 2 "
        ".MERGE_C words hold 0xff there); the v6 census refuses both .MERGE_C texts where no oracle runs, "
        "and no other"
        "; 13.5: the variant is F2FP_023E (13.4 574.F2FP_R_R_R), compact 13.5 corpus 10/10 at the guarded value"),
    ('sm_80', 'ST_1985'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; as sm_89's ST_1985 and LD_1980: with the base at RZ (`[URn+imm]`) bit 90, the base's hidden .64, "
        "which the engine builds 0 where nvcc writes 1 (`@!P0 ST.E.64.STRONG.SM [UR4], R6`); build7 corpus "
        "17/17 at base RZ (134,618 words name a base: not judged)"),
    ('sm_80', 'ATOM_198A'): (((70, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; as sm_75's ATOM_198A and ATOMG_19A8: the `[URn+imm]` spelling's bit 70, the hidden .64 of "
        "the base register when it is RZ, which the engine builds 0 where nvcc writes 1 and 13.4 refused; "
        "build7 corpus 2/2 at base RZ"),
    ('sm_80', 'ATOM_1F8A'): (((70, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; as sm_75's ATOM_198A and ATOMG_19A8: the `[URn+imm]` spelling's bit 70, the hidden .64 of "
        "the base register when it is RZ, which the engine builds 0 where nvcc writes 1 and 13.4 refused; "
        "build7 corpus 12/12 at base RZ (221 words name a base: not judged)"),
    ('sm_80', 'HFMA2_0A35'): (((87, 3, 0x0),), ((79, 1, 0x0),),
        "sweep; HFMA2.MMA R, R, c[], R: [87,3] is the fifth operand, a predicate that prints only when bit 79 is "
        "set; with bit 79 clear nvcc writes P0 (0) there and the engine PT (7), a word nvdisasm reads as "
        "nvcc's text; 13.4 refused it; a text that prints the predicate does not assemble; build7 corpus "
        "11/11 at bit 79 clear"),
    ('sm_80', 'HFMA2_0635'): (((87, 3, 0x0),), ((79, 1, 0x0),),
        "sweep; HFMA2.MMA R, R, R, c[]: [87,3] is the fifth operand, a predicate that prints only when bit 79 is "
        "set; with bit 79 clear nvcc writes P0 (0) there and the engine PT (7), a word nvdisasm reads as "
        "nvcc's text; 13.4 refused it; a text that prints the predicate does not assemble; build7 corpus "
        "1/1 at bit 79 clear"),
    ('sm_80', 'LDGSTS_1FAE'): (((101, 1, 0x0),), ((76, 1, 0x0),),
        "sweep; a `[R.64+URn]` global address outside desc[] (bit 76 clear): the 13.5 schema's first of two "
        "like-printing UR sub-operands carries emit_bit_set 101, so the engine sets bit 101 where nvcc "
        "writes 0 (`LDGSTS.E.LTC128B.128 [R213+0x2800], [R2.64+UR14], P3`); bit 101 is set only with bit "
        "76, the desc[] form, in every nvcc word; 13.4 built these right; build7 corpus 1,697 at bit 76 clear"),
    # sm_89
    ('sm_89', 'LD_1980'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "G5; the address base's hidden .64 with base RZ, as sm_75's LD_1980: the 13.5 engine builds it "
        "clear and nvdisasm 13.5 reads both words alike (`LD.E.STRONG.SM R25, [UR4+0x54]`, ENGINE-EPOCH "
        "11-13); compact 13.5 corpus: 59 of 18,044 words built wrong, all refused, no word nvcc wrote refused"),
    ('sm_89', 'ST_1985'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "G5; as sm_89's LD_1980 (`@!P0 ST.E.64.STRONG.SM [UR6], R4`); compact 13.5 corpus: 6 of 12,329 "
        "words built wrong, all refused, no word nvcc wrote refused"),
    ('sm_89', 'LDG_1981'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "G5; as sm_89's LD_1980 (`LDG.E.MMIO.SYS R5, [UR4]`); compact 13.5 corpus: 2 of 113,719 words "
        "built wrong, all refused, no word nvcc wrote refused"),
    ('sm_89', 'LDGSTS_1DAE'): (((76, 1, 0x1),), (),
        "LDGSTS .CONSTANT with a UR; b6-check tables/sm_89.json form "
        "3502.LDGSTS_RURI_RI_P; corpus 1,455/1,455"
        "; 13.5: the variant is LDGSTS_1DAE (13.4 3502.LDGSTS_RURI_RI_P), compact 13.5 corpus 239/239 at the guarded value"),
    ('sm_89', 'BAR_051D'): (((87, 3, 0x0),), ((78, 1, 0x0),),
        "the predicate nvdisasm prints only on .RED: nvcc's P0; b6-check stageB/sm_89.breadth_analysis.json "
        "BAR_051D; corpus 14/14 (3 render the span or name a base: not judged)"),
    ('sm_89', 'BAR_031D'): (((87, 3, 0x0),), ((78, 1, 0x0),),
        "the predicate nvdisasm prints only on .RED: nvcc's P0; b6-check "
        "stageB/sm_89.breadth_analysis.json BAR_031D; corpus 2/2"),
    ('sm_89', 'ATOM_198A'): (((70, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; as sm_75's ATOM_198A and ATOMG_19A8: the `[URn+imm]` spelling's bit 70, the hidden .64 of "
        "the base register when it is RZ, which the engine builds 0 where nvcc writes 1 and 13.4 refused; "
        "build7 corpus 8/8 at base RZ"),
    ('sm_89', 'LDGSTS_1FAE'): (((101, 1, 0x0),), ((76, 1, 0x0),),
        "sweep; as sm_80's LDGSTS_1FAE: for a `[R.64+URn]` global address outside desc[] the engine sets bit 101, "
        "where sm_80's nvcc writes 0; sm_89's build7 corpus holds no such word (663 rows have bit 76 clear, none "
        "with `+URn`), so no nvcc word is refused"),
    ('sm_89', 'QSPC_19AA'): (((90, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; as sm_80's QSPC_19AA: the address base's hidden .64 with base RZ, which the engine builds 0 "
        "where nvcc writes 1 (`QSPC.E.L P0, RZ, [UR6]`); build7 corpus 10/10 at base RZ"),
    ('sm_89', 'ATOM_1F8A'): (((70, 1, 0x1),), ((24, 8, 0xff),),
        "sweep; as sm_80's ATOM_1F8A: the `[URn+imm]` spelling's bit 70, the hidden .64 of the base register "
        "when it is RZ, which the engine builds 0 where nvcc writes 1; build7 corpus 24/24 at base RZ (242 "
        "words name a base: not judged)"),
    # sm_90a
    ('sm_90a', 'F2FP_1C3E'): (((64, 8, 0xff),), (),
        "b6-check stageB/sm_90a.breadth_analysis.json F2FP_1C3E; corpus 119/119"),
    ('sm_90a', '3134.F2FP_MUX_F2FP_1C3E_01_R_UR'): (((24, 8, 0xff), (64, 8, 0xff),), (),
        "zero-fill; 13.5 build7: F2FP.F16.E5M2.UNPACK_B R, UR, split from F2FP_1C3E; its Ra [24,8] and Rc [64,8] "
        "slots print nothing and nvcc fills both with RZ, the engine with R0 ("
        "schemas/zero_fill_baseline.json sm_90a); build7 corpus 2/2"),
    ('sm_90a', '3134.F2FP_MUX_F2FP_1C3E_11_R_UR'): (((24, 8, 0xff), (64, 8, 0xff),), (),
        "zero-fill; 13.5 build7: F2FP.F16.E4M3.UNPACK_B R, UR, split from F2FP_1C3E; its Ra [24,8] and Rc [64,8] "
        "slots print nothing and nvcc fills both with RZ, the engine with R0 ("
        "schemas/zero_fill_baseline.json sm_90a); build7 corpus 4/4"),
    ('sm_90a', 'FRND_1D07'): (((90, 1, 0x0),), (),
        "a modifier code that prints as nvcc's; b6-check "
        "stageB/sm_90a.breadth_analysis.json FRND_1D07; corpus 11/11"),
    ('sm_90a', 'UTMAPF_13B8'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_90a.breadth_analysis.json UTMAPF_13B8; corpus 3/3"),
    ('sm_90a', 'UBLKPF_13BC'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_90a.breadth_analysis.json UBLKPF_13BC (varying only across the rendered desc[UR] sample); "
        "corpus 1/1 (1 render the span or name a base: not judged) (rests on one corpus word)"),
    # sm_100a
    ('sm_100a', 'UTMAPF_13B8'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_100a.breadth_analysis.json UTMAPF_13B8; corpus 3/3"),
    ('sm_100a', 'UBLKPF_13BC'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_100a.breadth_analysis.json UBLKPF_13BC (varying only across the rendered desc[UR] "
        "sample); corpus 1/1 (1 render the span or name a base: not judged) (rests on one corpus word)"),
    ('sm_100a', 'FRND_1D07__F32'): (((83, 1, 0x0), (89, 2, 0x0),), (),
        "a modifier code that prints as nvcc's; b6-check "
        "stageB/sm_100a.breadth_analysis.json FRND_1D07__F32; corpus 6/6"),
    ('sm_100a', 'SULD_1F99'): (((48, 8, 0xff),), (),
        "b6-check stageB/sm_100a.breadth_analysis.json SULD_1F99; corpus 61/61"),
    ('sm_100a', 'SURED_1F9F'): (((48, 8, 0xff),), (),
        "b6-check stageB/sm_100a.breadth_analysis.json SURED_1F9F; corpus 38/38"),
    ('sm_100a', 'TXD_1F6C'): (((48, 8, 0xff),), (),
        "b6-check stageB/sm_100a.breadth_analysis.json TXD_1F6C; corpus 4/4"),
    ('sm_100a', 'F2I_1D11'): (((87, 2, 0x0),), (),
        "a modifier code that prints as nvcc's; b6-check "
        "stageB/sm_100a.breadth_analysis.json F2I_1D11; corpus 17/17"),
    # sm_103a
    ('sm_103a', 'UTMAPF_13B8'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_103a.breadth_analysis.json UTMAPF_13B8; corpus 3/3"),
    ('sm_103a', 'UBLKPF_13BC'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_103a.breadth_analysis.json UBLKPF_13BC (varying only across the rendered desc[UR] "
        "sample); corpus 1/1 (1 render the span or name a base: not judged) (rests on one corpus word)"),
    ('sm_103a', 'SUST_1F9B'): (((48, 8, 0xff),), (),
        "b6-check stageB/sm_103a.breadth_analysis.json SUST_1F9B; corpus 17/17"),
    ('sm_103a', 'TXD_1F6C'): (((48, 8, 0xff),), (),
        "b6-check stageB/sm_103a.breadth_analysis.json TXD_1F6C; corpus 4/4"),
    ('sm_103a', 'TLD4_1F63'): (((48, 8, 0xff),), (),
        "b6-check tables/sm_103a.json form 3939.MSM_TLD4_R_R_R_R_UR_I_I; "
        "stageB/sm_103a.breadth_analysis.json TLD4_1F63; corpus 20/20"),
    # sm_120a
    ('sm_120a', 'BAR_051D'): (((87, 3, 0x0),), ((78, 1, 0x0),),
        "the predicate nvdisasm prints only on .RED: nvcc's P0; b6-check "
        "stageB/sm_120a.breadth_analysis.json BAR_051D; corpus 1/1 (3 render "
        "the span or name a base: not judged) (rests on one corpus word)"),
    ('sm_120a', 'BAR_091D'): (((87, 3, 0x0),), ((78, 1, 0x0),),
        "the predicate nvdisasm prints only on .RED: nvcc's P0; b6-check "
        "stageB/sm_120a.breadth_analysis.json BAR_091D; corpus 5/5"),
    ('sm_120a', 'UTMAPF_13B8'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_120a.breadth_analysis.json UTMAPF_13B8; corpus 3/3"),
    ('sm_120a', 'UBLKPF_13BC'): (((40, 8, 0x0),), ((76, 1, 0x0),),
        "the bank of a desc[UR] nvdisasm does not print: nvcc's UR0; b6-check "
        "stageB/sm_120a.breadth_analysis.json UBLKPF_13BC (varying only across the rendered desc[UR] "
        "sample); corpus 1/1 (1 render the span or name a base: not judged) (rests on one corpus word)"),
    ('sm_103a', 'F2I_1D05'): (((83, 1, 0x0),), (),
        "KI-138; a modifier code that prints as nvcc's (the sm_120a entry's "
        "span); the kbox corpus round trip over 302,509 distinct sm_103a "
        "words: corpus 44/44 F2I.NTZ R, UR words re-assembled with [83] set"),
    ('sm_120a', 'F2I_1D05'): (((83, 1, 0x0),), (),
        "a modifier code that prints as nvcc's; b6-check "
        "stageB/sm_120a.breadth_analysis.json F2I_1D05; corpus 69/69"),
    ('sm_120a', 'F2I_1D11'): (((87, 2, 0x0),), (),
        "a modifier code that prints as nvcc's; b6-check "
        "stageB/sm_120a.breadth_analysis.json F2I_1D11; corpus 25/25"),
    ('sm_120a', 'UIMAD_18A6'): (((90, 1, 0x1),), ((74, 1, 0x0),),
        "the negation of a carry-in nvdisasm prints only at [74] = 1: nvcc's !UPT; b6-check "
        "stageB/sm_120a.breadth_analysis.json UIMAD_18A6; corpus 5/5"),
}


_RESERVED_LOUD = frozenset(k for k, (_s, _w, ev) in RESERVED_FIELDS.items()
                           if ev.startswith("KI-73"))


def reserved_field_error(text, out, arch, verified=False, table=None):
    """A ReservedFieldError when the routed variant is in `table` (default
    `RESERVED_FIELDS`) for `arch` and a span holds another value than nvcc's,
    else None.

    The message is three lines: the problem with its KNOWN_ISSUES id (which
    ops/mcp/modal_smoke.py reads), one next step (`verified` decides KI-73's),
    and the indented detail."""
    entry = (RESERVED_FIELDS if table is None else table).get((arch, out.get("vk")))
    ic = out.get("ic")
    if entry is None or not isinstance(ic, int):
        return None
    spans, when, evidence = entry

    def field(st, ln):
        return (ic >> st) & ((1 << ln) - 1)

    def holds(st, ln, want):            # `want`: one value, or a frozenset of them
        got = field(st, ln)
        return got in want if isinstance(want, frozenset) else got == want

    if not all(holds(st, ln, want) for st, ln, want in when):
        return None                     # the span's operand renders: the text's
    wrong = [(st, ln, want, field(st, ln)) for st, ln, want in spans
             if field(st, ln) != want]
    if not wrong:
        return None
    what = ", ".join(f"[{st},{ln}] holds {got:#x} where nvcc writes {want:#x}"
                     for st, ln, want, got in wrong)
    built = f"the assembler built it as {arch} {out.get('vk')}, and {what}"
    other_form = ("write it in another form (other operand kinds or modifiers), "
                  "or keep the word nvcc compiled")
    if (arch, out.get("vk")) in _RESERVED_LOUD:
        step = (f"{other_form}, until the G5 epoch fixes the schema data" if verified else
                "assemble with nvdisasm verification on (do not set "
                "SASS_ASSEMBLE_ORACLE_VERIFY=0; in Python, oracle_verify=True): it "
                "looks for a word nvdisasm reads as this text, where the schema has one")
        msg = (f"REFUSED {_strip_line(text)} on {arch}: the assembler would build a wrong "
               f"word for it, one nvdisasm may reject or read as a different instruction "
               f"(KNOWN_ISSUES KI-73).\n"
               f"next step: {step}.\n"
               f"  detail: {built}. Evidence: {evidence.replace('; ', ': ', 1)}.")
        return ReservedFieldError(msg, [msg], result=out)
    msg = (f"REFUSED {_strip_line(text)} on {arch}: the assembler cannot build a correct "
           f"word for this instruction yet; it would set hidden bits (ones no SASS text "
           f"shows and nvdisasm does not print) otherwise than nvcc (KNOWN_ISSUES KI-70).\n"
           f"next step: {other_form}; no spelling of this form assembles right until "
           f"the fix lands.\n"
           f"  detail: {built}. A readback does not catch it: nvdisasm reads most such "
           f"words as nvcc's text. The promoted schemas lost the B6 reserved-field "
           f"sidecars; the fix re-produces them or rebinds the engine. Evidence: "
           f"{evidence}.")
    return ReservedFieldError(msg, [msg], result=out)


_OVERRIDES_BASENAME = "reserved_overrides.json"
# (schema sha256, sidecar sha256) -> (entry path, the builder's code map and search path, or
# None for an entry this process built itself). Memory only; an entry a build child made is
# served from here only while a new child would run the same code.
_augmented = {}
_augmented_lock = threading.Lock()  # guards _augmented, and runs one build at a time


def held_entries():
    """The augmented schema files this process's memo serves now. A fork inherits the memo and
    hands these paths to its own `sass serve`, so a parent whose forks run in a read jail grants
    them (KernelScope's personal warm template, serve/zygote.py)."""
    with _augmented_lock:
        return sorted({entry[0] for entry in _augmented.values() if entry and entry[0]})


_CACHE_LOCK_NAME = ".gc.lock"
_CACHE_LOCK_WAIT_S = 5.0
# Past this the caller proceeds unlocked: one wedged holder anywhere on the box
# must not stall every assembler.
_CACHE_LOCK_ENABLED = True        # tests turn it off to prove the race is real


_TOUCH_MIN_AGE_S = 300.0   # a hit refreshes an entry's mtime at most this often


def _cache_lock(d, exclusive):
    """Take the cache dir's GC lock; return the fd, or None.

    The GC holds it exclusive for its whole pass and a hit holds it shared
    while refreshing an entry's mtime, so a hit lands either before the GC
    reads mtimes or after it unlinks. A lock not taken within
    _CACHE_LOCK_WAIT_S returns None and the caller proceeds unlocked."""
    if not _CACHE_LOCK_ENABLED or d is None or fcntl is None:
        return None
    try:
        os.makedirs(d, exist_ok=True)
        fd = os.open(os.path.join(d, _CACHE_LOCK_NAME),
                     os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return None
    op = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
    deadline = time.monotonic() + _CACHE_LOCK_WAIT_S
    while True:
        try:
            fcntl.flock(fd, op)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                _close_quietly(fd)
                return None
            time.sleep(0.002)


def _cache_unlock(fd):
    if fd is None:
        return
    with contextlib.suppress(OSError, AttributeError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    _close_quietly(fd)


def _close_quietly(fd):
    with contextlib.suppress(OSError):
        os.close(fd)


def _cache_dir_of(path):
    """The shared cache dir of an `aug_<hash>.json` entry, or None for a
    private per-process spill, which needs no lock file beside it."""
    d, n = os.path.split(path)
    if n.startswith("aug_") and n.endswith(".json"):
        return d
    return None


# a cache entry opens without blocking and as a regular file only, as `sass serve` is handed one
_open_entry = _open_regular


def _readable(path):
    """Whether this process can open `path` as a cache entry (_open_entry). A read jail
    (Landlock) refuses the open of a file it can still stat, as a fork whose jail was granted an
    older inode of a rebuilt entry finds."""
    try:
        _open_entry(path).close()
        return True
    except OSError:
        return False


def _touch_cache_entry(path, lock_dir=None):
    """Refresh a cache entry's mtime (GC evicts oldest first); True when it
    still exists and this process can read it. Never raises."""
    lock = _cache_lock(lock_dir, exclusive=False)
    try:
        # Refresh at most every _TOUCH_MIN_AGE_S: the resident server keys its
        # staleness on mtime, and a utime per hit churned it box-wide.
        if time.time() - os.stat(path).st_mtime > _TOUCH_MIN_AGE_S:
            os.utime(path)
        return _readable(path)
    except OSError:
        return False
    finally:
        _cache_unlock(lock)


def _is_missing_augmented(cause, path):
    """Whether `cause` is the shared cache entry `path` having gone missing, or
    become unreadable to this process (a read jail granted an older inode of it).
    FileNotFoundError names its file, which stays exact under racing threads;
    the resident server instead dies with a plain RuntimeError."""
    fn = getattr(cause, "filename", None) if isinstance(cause, FileNotFoundError) else None
    if fn:
        try:
            return os.path.realpath(os.fspath(fn)) == os.path.realpath(path)
        except (TypeError, ValueError):
            return False
    return isinstance(cause, (FileNotFoundError, PermissionError, RuntimeError)) and \
        not (os.path.isfile(path) and _readable(path))


def _augmented_schema_path(schema_path, ovr_path, want=None):
    """The path of `schema_path` with the sidecar `ovr_path` applied: a shared cache entry, or a
    private spill when the cache is off or unwritable. `want` names the sources' bytes by their
    sha256 (else their digests now), and the copy is built from those bytes or not at all. Raises
    OSError for a source that cannot be read, SchemaChangedError for one that no longer holds the
    wanted bytes or changed while the entry was built from it, and RuntimeError for a sidecar that
    does not fit the schema."""
    want = want or (identity.digest(schema_path), identity.digest(ovr_path))
    with _augmented_lock:
        cached = _augmented.get(want)
        if cached is not None and (cached[1] is None or _would_run(*cached[1])) and \
                _touch_cache_entry(cached[0], _cache_dir_of(cached[0])):
            return cached[0]
        # The cross-process cache saves each fresh process ~1-5 s of rebuilding
        # (~30 MB of JSON). Opt out: SASS_ASSEMBLE_AUGMENT_CACHE=0.
        d, key = _augmented_cache_dir(), _augment_key(want)
        found = None
        if d is not None and key is not None:
            found = _indexed_entry(d, key) or _build_shared(d, schema_path, ovr_path, want, key)
        if found is None:
            found = (_build_spill(schema_path, ovr_path, want), None)
        if found[1] is not False:       # a child's build that could not say what it ran
            _augmented[want] = found
        else:
            _augmented.pop(want, None)
        return found[0]


def _python_identity():
    """The interpreter a build runs in: its version and its executable's bytes; None when this
    process cannot name its executable, so it cannot start one."""
    exe = os.path.realpath(sys.executable) if sys.executable else ""
    if not exe:
        return None
    try:
        return hashlib.sha256(f"{sys.version}\0{identity.digest(exe)}".encode()).hexdigest()
    except OSError:
        return None


def _augment_key(want):
    """What a build is a function of besides its code: the sources' bytes and the interpreter."""
    py = _python_identity()
    return None if py is None else {"schema": want[0], "overrides": want[1], "python": py}


def _key_name(key):
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]


def _changed(schema_path, ovr_path):
    return SchemaChangedError(
        f"{schema_path} or {ovr_path} changed while the augmented "
        f"schema was built from them; construct a new SassAssembler")


def _build_spill(schema_path, ovr_path, want):
    """Build in this process into a private temp file, which no other process reads, so it needs
    no code identity."""
    try:
        data = _augment.read_keyed_sources(schema_path, ovr_path, want)
    except _augment.SourceChanged:
        raise _changed(schema_path, ovr_path) from None
    out = _augment.build_augmented(data[0], data[1], schema_path, ovr_path)
    # pid-tagged and self-reaping: atexit is silent on SIGKILL and SIGTERM
    fd, tmp = _spill_tempfile("sass_assemble_augmented_")
    with os.fdopen(fd, "wb") as f:
        f.write(out)
    return os.path.realpath(tmp)


# A fresh interpreter (-I -S: no environment, no site packages) that imports only the build
_BUILD_CHILD = ("import sys; sys.path[0:0] = sys.argv[1:]; s = list(sys.path); "
                "import sass_assemble_augment as A; A.build_child_main(s)")
# where that interpreter finds the build: beside the module this process loaded, then the rsi_core
# this process loaded, when a layout does not put it beside the tools (the repo does, through the
# tools/rsi_core link; KernelBox's Modal overlay ships the tools and rsi_core apart)
_BUILD_DIR = os.path.dirname(os.path.abspath(_augment.__file__))
_CORE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(identity.__file__)))


def _build_path():
    """_BUILD_DIR, then _CORE_ROOT when it is elsewhere, read at each build so that a _BUILD_DIR
    set after import (a test's copy of the build code) is the one the child searches first."""
    same = os.path.realpath(_CORE_ROOT) == os.path.realpath(_BUILD_DIR)
    return [_BUILD_DIR] + ([] if same else [_CORE_ROOT])


def _build_in_child(schema_path, ovr_path, want, d):
    """Run the build in a fresh interpreter; its reply (sass_assemble_augment.build_child_main)."""
    req = json.dumps({"schema": os.path.abspath(schema_path), "overrides": os.path.abspath(ovr_path),
                      "want": list(want), "dir": d})
    # -I ignores PYTHONPYCACHEPREFIX, so a bytecode folder this process was given (each cached corpus gate
    # row runs with one of its own, tests/test_gates.py) reaches the child as -X
    prefix = ["-X", f"pycache_prefix={sys.pycache_prefix}"] if sys.pycache_prefix else []
    proc = subprocess.run([sys.executable, "-I", "-S", *prefix, "-c", _BUILD_CHILD, *_build_path()],
                          input=req.encode(), capture_output=True, check=False)
    try:
        reply = json.loads(proc.stdout)
        if isinstance(reply, dict) and isinstance(reply.get("ok"), bool):
            return reply
    except ValueError:
        pass
    tail = proc.stderr.decode(errors="replace").strip().splitlines()[-3:]
    raise RuntimeError(f"the augmented-schema build for {schema_path} exited {proc.returncode} "
                       f"with no reply: {' | '.join(tail) or 'no output'}")


def _refusal(reply, schema_path, ovr_path):
    """The exception a failed build's reply stands for, or None when only the cache dir failed
    (unwritable: the caller spills instead)."""
    kind, msg = reply.get("kind"), str(reply.get("message"))
    if kind == "unwritable":
        return None
    if kind == "changed":
        return _changed(schema_path, ovr_path)
    if kind == "OSError" and isinstance(reply.get("errno"), int):
        return OSError(reply["errno"], str(reply.get("strerror")), reply.get("filename"))
    if kind == "ValueError":
        return ValueError(msg)
    return RuntimeError(msg)


def _build_shared(d, schema_path, ovr_path, want, key):
    """Build an entry into the shared dir and index it under the builder's code map: (the entry's
    path, (code map, search path)), or (path, False) when the builder could not say what it ran
    (nothing is indexed then), or None when the dir cannot be written."""
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    reply = _build_in_child(schema_path, ovr_path, want, d)
    if not reply["ok"]:
        err = _refusal(reply, schema_path, ovr_path)
        if err is None:
            return None
        raise err
    name, path = reply.get("name"), None
    if isinstance(name, str) and _is_entry_name(name):
        path = os.path.join(d, name)
    search = reply.get("search")
    if path is None or not (isinstance(search, list) and search[:1] == [_BUILD_DIR]):
        raise RuntimeError(f"the augmented-schema build for {schema_path} sent a malformed reply")
    made_by = identity.Code.from_json(reply.get("code"))
    ran = None if made_by is None else made_by.modules
    if ran is not None and _would_run(ran, search[1:]):
        _write_index(d, {"format": _INDEX_FORMAT, "key": key, "code": ran,
                         "search": search[1:], "entry": name})
        _augmented_cache_gc(d, keep=path)
        return path, (ran, search[1:])
    # a build that cannot say what it ran, or that ran other code than a new build would (stale
    # bytecode), is not indexed or remembered: only this request uses it
    _augmented_cache_gc(d, keep=path)
    return path, False


_INDEX_PREFIX, _INDEX_SUFFIX = "idx_", ".idx"
_INDEX_FORMAT = 2           # 2: the code map is checked by identity.would_load; 1 trusted bytecode
_INDEX_PER_KEY = 8          # code maps kept per key: a few checkouts of different code share one dir
_INDEX_MAX_BYTES = 1 << 20
_PYTHON_MODULE = "<python>"  # rsi_core.identity's name for the interpreter in a code map


def _is_entry_name(name):
    hexpart = name[len(_augment.ENTRY_PREFIX):-len(_augment.ENTRY_SUFFIX)]
    return (name.startswith(_augment.ENTRY_PREFIX) and name.endswith(_augment.ENTRY_SUFFIX)
            and len(hexpart) == 24 and all(c in "0123456789abcdef" for c in hexpart))


def _write_index(d, entry):
    blob = json.dumps(entry, sort_keys=True).encode()
    name = (f"{_INDEX_PREFIX}{_key_name(entry['key'])}_"
            f"{hashlib.sha256(json.dumps([entry['code'], entry['search']], sort_keys=True).encode()).hexdigest()[:16]}"
            f"{_INDEX_SUFFIX}")
    with contextlib.suppress(OSError):  # an index that cannot be written only costs a rebuild
        atomic_write_bytes(os.path.join(d, name), blob, fsync=False, create_mode=0o600)


def _indexed_entry(d, key):
    """(path, (code map, search path)) of an entry indexed under key whose code a fresh build
    would run again, or None."""
    prefix = f"{_INDEX_PREFIX}{_key_name(key)}_"
    try:
        names = [n for n in os.listdir(d) if n.startswith(prefix) and n.endswith(_INDEX_SUFFIX)]
    except OSError:
        return None
    for n in _newest_first(d, names):
        try:
            entry = read_json_object(os.path.join(d, n), max_bytes=_INDEX_MAX_BYTES)
        except (OSError, ValueError):
            continue
        code, search, name = entry.get("code"), entry.get("search"), entry.get("entry")
        if (entry.get("format") != _INDEX_FORMAT or entry.get("key") != key
                or not isinstance(code, dict) or not isinstance(search, list)
                or not isinstance(name, str) or not _is_entry_name(name)
                or not _would_run(code, [str(p) for p in search])):
            continue
        path = os.path.join(d, name)
        if _augmented_disk_ok(path) and _touch_cache_entry(path, d):
            return path, (code, [str(p) for p in search])
    return None


def _newest_first(d, names):
    def mtime(n):
        try:
            return os.stat(os.path.join(d, n)).st_mtime_ns
        except OSError:
            return 0
    return sorted(names, key=lambda n: (mtime(n), n), reverse=True)


def _find_spec(name, where):
    try:
        return importlib.machinery.PathFinder.find_spec(name, list(where))
    except (ImportError, ValueError):
        return None


def _would_run(modules, rest):
    """Whether a build child started now would run the code in its code map `modules`: each
    module resolves on the child's search path (_BUILD_DIR, then `rest`, the rest of the path the
    builder imported through) to a file, and identity.would_load finds there the bytes the map
    records, in source a new import would run (not older bytecode). A module that now resolves to
    another file, or to none, is other code. The interpreter is in the key and checked again."""
    files = _child_files(modules, [_BUILD_DIR, *rest])
    return files is not None and identity.would_load(modules, files, [_BUILD_DIR, *rest])


def _child_files(modules, search):
    """{module: the file a build child importing through `search` finds it in}, or None when
    one is not found as a file."""
    homes = {}
    files = {}

    def home(package):              # where a package's submodules are found, or None
        if package not in homes:
            parent = package.rpartition(".")[0]
            where = home(parent) if parent else search
            spec = None if where is None else _find_spec(package, where)
            homes[package] = None if spec is None else spec.submodule_search_locations
        return homes[package]

    for name in modules:
        if name == _PYTHON_MODULE:
            continue
        parent = name.rpartition(".")[0]
        where = home(parent) if parent else search
        spec = None if where is None else _find_spec(name, where)
        if spec is None or not spec.has_location or not isinstance(spec.origin, str):
            return None
        files[name] = spec.origin
    return files


# Sized to the working set (8 arch dirs x 3 checkouts thrashed at 8 slots,
# costing multi-second rebuilds); 32 x up to 36 MB stays within ~/.cache's room.
_AUGMENT_CACHE_KEEP = 32
_AUGMENT_TOUCH_EVERY_S = 30.0    # how often a live assembler re-marks its entry


def _augmented_disk_ok(path):
    """A hit must be a complete JSON object (non-empty, ending in '}'), else a
    damaged entry would be trusted forever; damaged entries are removed."""
    try:
        if os.path.getsize(path) <= 0:
            raise OSError("empty")
        with _open_entry(path) as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"}":
                raise OSError("truncated")
        return True
    except PermissionError:
        # not this process's to read now (a read jail, a lease, a mode): no hit, but it may be
        # another process's whole entry, so it stays
        return False
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(path)
        return False


def _augmented_cache_gc(d, keep=None):
    """Keep the newest _AUGMENT_CACHE_KEEP entries (counting `keep`, the
    caller's fresh one), drop the index files of evicted entries and all but
    the newest _INDEX_PER_KEY of a key's, and drop temp files (rsi_core.io's,
    and the .part files of older code) older than an hour. Runs under the
    exclusive lock, so an evicted entry was genuinely cold; a consumer holding
    it rebuilds it (SassAssembler._rebuilt_path).
    Never raises."""
    lock = _cache_lock(d, exclusive=True)
    try:
        entries, index = [], []
        for n in os.listdir(d):
            p = os.path.join(d, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if (n.startswith(".aug_") and n.endswith(".part")) or is_temp_name(n):
                if time.time() - st.st_mtime > 3600:
                    with contextlib.suppress(OSError):
                        os.unlink(p)
            elif n.startswith(_augment.ENTRY_PREFIX) and n.endswith(_augment.ENTRY_SUFFIX):
                entries.append((st.st_mtime, p))
            elif n.startswith(_INDEX_PREFIX) and n.endswith(_INDEX_SUFFIX):
                index.append((st.st_mtime_ns, n))
        # newest first, the caller's fresh one ahead of all; equal mtimes
        # tie-break by name, so processes pick the same victims
        entries.sort(key=lambda e: (e[1] == keep, e), reverse=True)
        for _mtime, p in entries[_AUGMENT_CACHE_KEEP:]:
            with contextlib.suppress(OSError):
                os.unlink(p)
        _index_gc(d, index, {os.path.basename(p) for _m, p in entries[:_AUGMENT_CACHE_KEEP]})
    except OSError:
        pass
    finally:
        _cache_unlock(lock)


def _index_gc(d, index, kept):
    """Drop index files that name an entry not in `kept`, and a key's oldest past
    _INDEX_PER_KEY (an unreadable one goes too)."""
    per_key = {}
    for mtime, n in sorted(index, reverse=True):
        try:
            name = read_json_object(os.path.join(d, n), max_bytes=_INDEX_MAX_BYTES).get("entry")
        except (OSError, ValueError):
            name = None
        group = per_key.setdefault(n[:len(_INDEX_PREFIX) + 24], [])
        if name in kept and len(group) < _INDEX_PER_KEY:
            group.append(n)
            continue
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(d, n))


def _augmented_cache_dir():
    """The shared cache dir (absolute), or None when disabled. Lives under
    $XDG_CACHE_HOME, not tmp: a tmpfs sweep must not evict it."""
    env = os.environ.get("SASS_ASSEMBLE_AUGMENT_CACHE")
    if env is not None and env.strip() in ("", "0", "off", "no"):
        return None
    return os.path.abspath(env if env else os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "sass_assemble", "augmented"))
