---
updated: 2026-12-17
sources: uarch-wiki/legality.md
---
# Legality (B200, B300, GB202)

Hand-written or patched SASS words that fault or corrupt. Tensor and copy traps: [tcgen05-isa](tcgen05-isa.md), [tma](tma.md).

## Hazards

- !! Register ceiling: with `REG:N` declared, only R0 to R(N-3) are usable; R(N-2), R(N-1) fault 715 at run time even when unused, no 8-register granule [E0300]. Offline checks stay clean → check the register before the encoding.
- !! A 64-bit destination writes a pair even when one register shows: IMAD.WIDE, CS2R without `.32`, a `desc[UR4][R.64]` address (second register stays free). Low half at R(N-2) → 715 [E0300]. Start pairs on an even register: odd MOV.64 faulted on GB202 [E0083], odd F2F.F64.F32 on B300 [U: R0036, whose fault sweep has no committed raw], and odd IMAD.WIDE.U32 `R5` on B200 [E0627] (register count unreported, so the ceiling is not excluded).
- !! An EXIT word with a zero-filled unused predicate slot decodes as `EXIT P0` with an uninitialised predicate → 715 [E0285].
- !! An illegal word faults at issue even under a false predicate, measured on GB202 only [E0086] → never rely on a false guard.
- !! The stall field is 4 bits: an authored stall of 18 or 20 spills into bit 109 → stall 2 or 4 with no-yield set; nvdisasm accepts the text [U: E0072 worklog section J, which has no sealed README] → dump the word.
- !! IMAD.WIDE.U32 high word, B200 and B300: 5 cy before an IADD3 or MOV consumer, 4 before store data [E0592, E0595]; a B300 address chase on it faulted at 4, passed at 5 [R0033]. Below → zero or stale, or a fault.
- !! A field decoded and ignored gives wrong data, not a fault: TMA `w2[22]` is honoured on B300 only [E0587].
- !! Never emit graphics opcodes ALD, ISBERD, IPA, OUT in a compute cubin [R0032, E0086].

More: `w2[22]` fault forms → [uarch-wiki](../../uarch-wiki/legality.md#legal-and-still-not-what-the-text-says)

## Verdicts

- A verdict belongs to exact bytes on one chip; old verdicts sat on bytes the assembler no longer emits, sm_100a and sm_103a included [E0324, R0032] → stale = no verdict, re-run.
- Tools are not silicon: nvdisasm refusal = build error, acceptance = a name; some words decode then trap. Only issuing on the target chip and checking values decides.
- Assembler refusal: attestation gate = prior silicon evidence; canonicalization or spelling mismatch = tool problem, named in the error [R0032]. Bytes match + wrong value → silicon or control.
- Untested or fractional share = no verdict [R0032].

More: stale counts (8 of 139 [E0324], three on B300 [R0032]) → [uarch-wiki](../../uarch-wiki/legality.md#a-legality-verdict-belongs-to-exact-bytes-on-one-chip); spelling refusals → [uarch-wiki](../../uarch-wiki/legality.md#a-refusal-is-a-tool-fact-until-silicon-says-otherwise)

## Fault codes

- 715 illegal instruction, 716 misaligned address, 700 illegal address, 719 launch failed [E0086, E0583]. A fault kills the context, never a wrong number; a trap without a fault is a hang [E0074].
- 715 causes: register ceiling, predicate slot, illegal word [E0300, E0285] → check register, then word, then toolchain. The code names the first failed rule only [E0583].

## Control word

128-bit word [U]; control bits 105-125, no-yield = bit 109 [E0521]. Dump, read back, compare fields before launch.

- Reuse bits clear: bit set → stalls 1 to 11 only (0 or 12 to 15 not encodable); bit clear → 0 to 15 [R0032, E0582]. nvdisasm verdicts on sm_100a, sm_103a; sm_120a not swept.
- Nonzero reuse narrows it [E0582]: ULEA, PLOP3.LUT codes 1, 2, 4, 5 illegal with the bit set and at stall 0 without, 3 at every key; TMA, bulk, LDCU.64 codes 1 to 5 illegal at stall 0 and with the bit at 12 to 15; 6 and 7 illegal on every opcode swept.
- TMA, bulk and sync opcodes read these bits as a scheduling key: nvdisasm refuses 99 of the 256 combinations for every TMA and bulk opcode; DEPBAR, ELECT, ERRBAR, UCGABAR_WAIT stricter; a build error, and no record tests whether silicon faults on one [E0582].

## Per-chip forms

Untested form = no verdict.

- `F2FP.F16.F32.PACK_AB`: legal on sm_100a and sm_103a on today's bytes [E0627, R0032].
- half2: plain forms 0 of 286 illegal on sm_120a [E0086]; an `F32` token illegal on sm_90a, sm_100a, sm_120a, except `HADD2.F32 Rd, -RZ, Rx` on sm_120a [E0086, E0112]; `BF16_V2` with a flush, saturate or compare flag mostly illegal on sm_120a (fractional, no verdict) → test on the target.
- `LEA.X` immediate with `PT`: legal on sm_100a and sm_103a, illegal on sm_120a [E0627, R0032, E0086].
- `IMAD.HI.X` with `PT`: legal on sm_100a, sm_103a, refused on sm_120a [E0086].

More: sm_89, sm_90a verdicts, UNPACK_B_MERGE_C, FRND, LEA.HI.SX32, IMNMX, IMAD.U32.X, I2IP → [uarch-wiki](../../uarch-wiki/legality.md#per-chip-differences-and-the-forms-that-fault)

## Test recipe

Donor kernel writes a sentinel, form in the body, control arm without it in the same batch; values back → legal on that chip. Two runs in separate submissions; store the word that ran [R0032].

## Wide instructions and register pairs

- Odd 64-bit destination pairs fault 715 on GB202 (`MOV.64` [E0083]), B300 [U: R0036], and B200 (`IMAD.WIDE.U32` odd `R5` faults 715, even `R4` exits cleanly; register count unreported, so the ceiling is not excluded) [E0627].
- B200 sm_100a legal forms, each exiting cleanly [E0627]: `IMAD.HI.U32.X` with `PT`, `LEA.X` immediate with `PT`, `F2FP.F16.F32.PACK_AB`, typed `FRND.F16 R5, R4.H1`, `FRND.BF16 R5, R4.H1` and `@!PT FRND.F16`; untyped `FRND Rd, Rs.H1` is rejected by the sm_100a schema.
- Low half `R(N-2)` pushing the high half past the declared register count faults 715 at launch [E0300].

## Unknown

- How many stale verdicts remain: full re-sweep not run [E0324, R0032].
- Whether sm_103a has hardware int8 tcgen05: ptxas 13.3 refuses `kind::i8` [E0038], a hand-edited UTCIMMA word faults 715 [E0591], but the decoder rejects that word, so the encoding may be the cause; other patched SS and TS words failed with an unrecorded error, and TS with the u8 descriptor was not run [E0638]. int8 GEMMs → widened `kind::f16`, T22 in [tensor-cores](tensor-cores.md) [E0638].
