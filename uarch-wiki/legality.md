---
updated: 2026-12-17
---
# Legality

Some SASS encodings assemble and decode cleanly and then fault or corrupt on silicon, and whether
one does depends on the exact bytes and the chip. The rules below are for people who hand-write or
patch SASS: which instructions and control words are legal, how the register file limits a hand
edited cubin, which forms fault or are refused on which chip, and where a tool verdict is not a
silicon fact. Faults on the tensor and copy paths have their own trap tables on
[tcgen05-isa](tcgen05-isa.md) and [tma](tma.md). The instruction-level traps those pages do not
own are below. The default chip is B200 (sm_100a), and B300 (sm_103a) and the RTX PRO 6000 (sm_120a, GB202) are
named in each sentence that means them.

## A legality verdict belongs to exact bytes on one chip

Legality is per architecture. A form that one part refuses can run on the next, and a single text
has flipped both ways between generations, so a verdict is never inherited. Legality is also per
exact bytes. A disassembly is a text, and the instruction that runs is the encoded word, which can
differ from the text that was tested. Of the illegal or oracle-rejected verdicts checked offline, 8
of 139 were taken on bytes that the assembler of the time no longer emits, including verdicts on
sm_100a and sm_103a [E0324]. A later pass on the B300 found three stale shapes [R0032]. When a
verdict is stale, the current text has no verdict at all, and it must be re-run rather than
inherited.

The tool that refused the encoding matters. An nvdisasm refusal is a build error, not a silicon
fault, and a schema that rejects a word is evidence about the schema. Oracle acceptance is not
silicon legality either: the disassembler in CUDA 13.4 accepts roughly 550 opcodes on the
datacenter and consumer Blackwell parts [U], and acceptance only says that the decoder has a name
for the word. The only test that says a word is legal is issuing it on the target chip and checking
the values that come back.

Find the symptom class before the location. An illegal-instruction fault (715) is a fail-stop
symptom with many causes, and two of them look identical. A register count that is too low for the
destination faults with 715, and an EXIT word whose unused predicate slot was zero filled decodes as
`EXIT P0` with an uninitialised predicate and faults with 715 [E0300, E0285]. In both cases nvdisasm
reported no errors and the offending encoding was regular, so the fault itself did not identify the
defect.

## Fault codes and when they fire

The runtime reports 715 for `CUDA_ERROR_ILLEGAL_INSTRUCTION` and 716 for a misaligned address, 700
for an illegal address and 719 for a failed launch [E0086, E0583]. A fault kills the context, so it
is fail-stop and cannot produce a wrong number that looks like a measurement. A trap that arrives
without a fault, such as a barrier that never completes, is a hang. The tensor, copy and [issue-and-stalls](issue-and-stalls.md) pages each mark the hangs they
know, such as the GB202 loop-tail hang of a hand-written loop exit [E0074].

An illegal instruction faults when it issues, even when its predicate is false. On GB202 the
mechanism controls were run and the predicated-off illegal word still killed the kernel [E0086]. The
same controls were not run on sm_103a, so do not assume a false guard protects a bad encoding.

The fault code names the first rule that failed, not every rule that fails. For the copy
instructions the silicon checks its rules in a fixed order of precedence, so a misaligned operand
and an out-of-window operand can report different codes depending on which check runs first [E0583].
Fix the reported violation and relaunch before concluding the form is illegal for another reason.

Decoder acceptance proves nothing about a trap. The tensor path has words that decode and then
trap, such as `UTCHMMA.2CTA.WS` [tcgen05-isa](tcgen05-isa.md). A word the decoder cannot attribute at
all is worse: the disassembler returns nothing that can be named, so the form has no legality
verdict and the page that owns it says so.

## The instruction word

A SASS instruction is one 128-bit word [U]. The control word occupies bits 105 to 125 [E0521], and the
rest holds the opcode and operands. A hand edit that shifts the word, writes a bit outside the
documented fields, or changes the width of a field makes a different instruction, and the
disassembler may print a plausible text for it. Dump the word, read it back, and compare the fields
against the intended instruction before launching it. A dump convention that prints the most
significant digit first is a printing choice, not the bit numbering of the hardware. The tensor
page's hex conventions say which order it uses.

The register file budget is per SM, not per thread: the SM holds 65,536 registers, and the declared
count of a kernel is per thread and decides how many CTAs fit [E0413]. The ceiling rules below are
about the declaration, and the occupancy consequence is on [placement](placement.md).

## Register-count rules for hand-edited cubins

A cubin declares a register count per kernel, named `REG:N` in the tooling, and the declared count
is a hard ceiling. With `REG:N` declared, registers `R0` through `R(N-3)` are usable, and
`R(N-2)` and `R(N-1)` fault with 715 when the kernel runs [E0300]. The ceiling does not follow the
allocation: the top two registers of the declared file fault even when nothing else uses them, and
there is no eight-register granule that would leave them usable. This was measured at `REG:48` on
sm_89, sm_90a, sm_100a, sm_103a and sm_120a, and at two other counts on sm_90a [E0300].

Two habits follow. Use `R0` through `R(N-3)`, and assert the top register of every cell, including
the implicit high half of a 64-bit destination. A 64-bit operation writes a register pair even when
the mnemonic shows one destination, so a 64-bit destination at `R(N-2)` puts the high half at
`R(N-1)` and faults. `CS2R` without the `.32` suffix and `IMAD.WIDE` are pairs of this kind. A
64-bit destination must also start on an even register where this was tested: an odd `MOV.64`
destination faulted on GB202 [E0083], and an odd `F2F.F64.F32` destination killed the launch on B300
[U: R0036, whose fault sweep has no committed raw]. On B200 an odd `IMAD.WIDE.U32` destination
(`R5`) faulted with 715 while the even one (`R4`) ran, in two runs [E0627], but that record did not
report the kernel's register count, so the fault is not fully separated from the register ceiling
above, which `R6` would hit if the count were 8. No odd `CS2R` pair was tested.

The failure mode is easy to misread. The cubins differed only in the destination register, the
encodings were regular, and offline checks were clean, so the 715 looked like a bad instruction
rather than a register limit [E0300]. Check the register against the declaration before suspecting
the encoding. The build tools enforce the ceiling twice, refusing a reserved register at build time
and at allocation, and a literal scan of generated SASS does not see an interpolated register name,
so the scanner's count is not coverage.

The uniform register file has its own limits, including the index ceiling that makes a hand-edited
cubin fault, and [pipes-and-rates](pipes-and-rates.md) owns the full list.

## Control-word encodability corners

The control word's fields are on [issue-and-stalls](issue-and-stalls.md) [E0521]. Three
encoding corners turn a text that looks legal into a word that is not the one intended.

The no-yield bit, bit 109, constrains the stall field. With the bit set and the reuse bits clear, a stall of 0 or of 12 to 15
is not encodable: nvdisasm rejects the word, ptxas never emits it, and the assembler refuses it
[R0032, E0582]. With the reuse bits clear, stalls of 1 to 11 are accepted with the bit set, and stalls
of 0 to 15 are accepted with the bit clear. A nonzero reuse code narrows this, by opclass, on the opcodes swept. On `ULEA` and
`PLOP3.LUT`, reuse codes 1, 2, 4 and 5 are illegal with the bit set and at stall 0 without it, and
code 3 is illegal at every key. On the TMA and bulk-copy opcodes, and on `LDCU.64`, codes 1 to 5 are
illegal at stall 0 and, with the bit set, at stalls 12 to 15. Codes 6 and 7 are illegal on every
opcode swept [E0582].
These are nvdisasm verdicts on sm_100a and sm_103a for the TMA, bulk, `ULEA`, `PLOP3.LUT` and `LDCU.64`
opcodes, and the sm_120a sweep is missing [E0582]. A stall of 0 is legal but slow, so see
[issue-and-stalls](issue-and-stalls.md) for its cost. A prologue that
arms a scoreboard with the no-yield bit set at stall 0, and a hand-built word with a large stall
and the bit set, both land in this corner.

The stall field is 4 bits. An authored stall of 18 or 20 does not encode a long stall, because the
value spills into bit 109 and becomes stall 2 or 4 with the no-yield bit set. nvdisasm accepts the
text because it checks the text and not what the control bits mean [U: E0072 worklog section J, no sealed README]. Verify the encoded field
by dumping the word, not by reading the text.

On the TMA, bulk and synchronisation opcodes the stall, no-yield and reuse bits are a scheduling
code rather than the ordinary control word. Of the 256 combinations, 99 are illegal for every TMA
and bulk opcode, including a stall of 0 or 12 to 15 with the bit set and any nonzero reuse at stall
0, and reuse values 6 and 7 are illegal everywhere [E0582]. The DEPBAR, ELECT, ERRBAR and
UCGABAR_WAIT forms are stricter again. nvdisasm refuses a wrong key, which is a build error, and no
record tests whether silicon faults on one [E0582]. [tma](tma.md) is the reference
for those tables. The rule kept here is that the key is not the ordinary control word.

## Per-chip differences and the forms that fault

The table lists the forms where a trap, a refusal or a legal-but-different outcome is known. It is
not a complete map of the instruction set, and an untested form has no verdict.

| form | behavior | what it costs you |
|---|---|---|
| graphics block: `ALD`, `ISBERD`, `IPA`, `OUT` | `ALD` faults 715 on B300, twice; `ISBERD` byte-matched a faulting word; `IPA` and `OUT` cannot be built today; every tested graphics text faulted on every part probed [R0032, E0086] | do not emit `ALD`, `ISBERD`, `IPA` or `OUT` in a compute cubin; no other graphics-pipeline or texture opcode was probed |
| `F2FP … UNPACK_B_MERGE_C` with a register source | illegal on sm_120a [E0086]; on sm_89, sm_90a and sm_100a it depends on the destination format, and the F16 and BF16 destinations with an E4M3 or E5M2 source are legal [E0086]; sm_103a has only 3 probed texts of the family, all illegal, none with a register source, which is not a verdict [E0086] | do not assume the sm_120a verdict is a family verdict |
| `F2FP.F16.F32.PACK_AB` | legal on sm_100a (`R5, R4.reuse, R5` exits cleanly) [E0627] and sm_103a on today's bytes, twice [R0032]; the form `R24, R0, R0` runs on B300 [E0592]; the `PACK_AB` immediate form on the BF16 mnemonic is a different form, legal on sm_89 and illegal on sm_90a [U] and on sm_120a [E0086] | an old verdict on this mnemonic is a stale byte, not a silicon flip |
| half2 with an `F32` type token | illegal on sm_90a, sm_100a and sm_120a [E0086], with one legal idiom on sm_120a: `HADD2.F32 Rd, -RZ, Rx` [E0112]; on sm_89 a per-source `.F32` in `HFMA2.MMA` is legal [E0086] | the half-to-float conversion idiom is the exception, not the rule |
| half2 with a `BF16_V2` type token | legal without a flush, saturate or compare flag (0 of 20 illegal on sm_120a) and mostly illegal with one (46 of 61 on sm_120a, fractional, so no verdict); half2 with neither `BF16_V2` nor an `F32` token had 0 of 286 illegal on sm_120a [E0086] and 0 of 29 on sm_103a in a sweep not yet sealed [U] | use plain half2 forms when a hand-written half2 path must not fault, and test a `BF16_V2` form with a flag on the target chip |
| `FRND` with a uniform source | assembles with readback and runs twice on B300 [R0032] | no refusal remains on the current stack |
| `FRND R24, R16.H1` (against typed `.F16` and `.BF16`) | untyped `FRND Rd, Rs.H1` is illegal on sm_89 [E0086], rejected by the sm_100a schema [E0627] and refused on sm_120a [E0086]; typed `FRND.F16 R5, R4.H1`, `FRND.BF16 R5, R4.H1` and guarded `@!PT FRND.F16 R5, R4.H1` are legal on sm_100a, where each exits cleanly [E0627] | distinguish untyped `FRND .H1` from typed `FRND.F16 .H1` and `FRND.BF16 .H1` |
| `LEA.X` with an immediate and `PT` | legal on sm_100a (`LEA.X R5, P0, R4.reuse, 0x10, 0x2, PT` exits cleanly) [E0627] and sm_103a [R0032, E0086], illegal on sm_120a [E0086]; the register form on sm_103a is unverified [U] | the flip is real, so test the exact shape |
| `LEA.HI.SX32` with the same immediate shape | legal on sm_89, sm_103a and sm_120a, illegal on sm_90a [E0086] | a legal sibling does not make the family legal |
| `IMAD.HI.X` with `PT` | legal on sm_100a and sm_103a, illegal on sm_89 and sm_90a, and refused by the disassembler on sm_120a [E0086]; on sm_103a the form also returns the correct signed high product [R0032]. The `IMAD.HI.U32.X` `PT` form (`R5, R4.reuse, R5, R4, PT` exits cleanly) is legal on sm_100a [E0627], illegal on sm_90a and refused on sm_120a [E0086] | re-run on sm_103a if `U32.X` with `PT` is needed |
| `IMNMX` with four operands | reported illegal on sm_103a in one unsealed sweep plus a byte match, never re-run [U] | unverified, and the record flags a possible harness artifact |
| `IMAD.U32.X` with a uniform source | illegal in one of four probed cells on sm_103a, fractional [U] | no verdict, so do not build on it |
| `I2IP` with an unsigned destination and `SATRELU` | illegal in every sm_120a cell tried, thin elsewhere [E0086] | treat as a sm_120a refusal |

Two calibrations keep the list in perspective. B200 and B300 have no flip that stands on a text
both were tested on, and the B300 sweep is partial [R0032]. An untested form carries no verdict, and
a "100 percent illegal" law is falsified by one legal member. A fractional share gives no verdict at
all, because each architecture probed different members under a different schema, so the shares are
not comparable [R0032].

## Wide instructions and register pairs

A 64-bit destination is a pair even when the disassembly shows one register. `IMAD.WIDE` writes
`Rd` and `Rd+1`, `CS2R` without `.32` writes a pair, and an address in the `desc[UR4][R.64]`
form consumes a pair whose second register must stay free. The pair must start on an even register
on GB202 for `MOV.64` [E0083], on B300 [U: R0036, no committed raw], and on B200 where `IMAD.WIDE.U32` targeting odd `R5` faults with 715 while even `R4` exits cleanly (`rc=0`) [E0627]; that record did not report the kernel's register count, so this is not fully separated from the register ceiling. Treat the high half as a destination for the register ceiling: if the
low half is `R(N-2)`, the high half is out of the declared file and the kernel faults with 715 at
launch [E0300].

A wide operation also collects its operands later than a narrow one. On B300 a LOP3 or IMAD producer into an
`IMAD.WIDE.U32` consumer was fresh at 4 cycles even across pipes [R0033]. On B200 and B300 the high
word of an `IMAD.WIDE.U32` destination needs 5 cycles before an IADD3 or MOV consumer and 4 before
store data [E0592, E0595], and on B300 an address chase that needed the new high word faulted at 4
cycles and passed at 5 [R0033]. [issue-and-stalls](issue-and-stalls.md) owns those dependency rules,
and a word scheduled below them reads a wrong value, zero or stale, or faults when that word is an
address.

## Test a form before you trust a verdict

A legality test is small. Build a donor kernel that writes a sentinel to a known output slot, put
the form under test in the body, and run it through the same batch as a control arm that omits the
form. If the launch returns 715, the word is illegal, a register is outside the declared file, or a
predicate slot is broken. Check the register first, then the word, then the toolchain. If the launch
returns values, the form is legal on that chip, and the control arm proves the harness could have
reported a fault.

Repeat the run twice in separate submissions. Dump and store the exact word that ran, because the
verdict belongs to those bytes and a later assembler version can emit a different word for the same
text [R0032]. Test the same text on each chip rather than one chip's rendering of it, because the
schemas differ and a share built from different members is not comparable. Keep both arms and the
dump in the record, and treat any single unsaturated sweep as no verdict.

## Legal, and still not what the text says

A word can be legal and still do less than its text suggests, because a field can be decoded and
ignored. In the copy engine (the TMA, see [tma](tma.md)) the 96-byte swizzle bit
`w2[22]` is honoured on B300 and ignored on B200, so the same descriptor lays out data differently on
the two chips [E0587]. It is also a legality flip. On B300 the bit with a box row over 96 bytes, a
nonzero span or atomicity, or interleave 16 B or `16U6_ALIGN16B` faults with 715, where B200 runs the
same descriptor with the swizzle its span field selects, none at span 0. An `im2col::w` load with
span 0 and the bit set runs on B300 and faults with 715 on B200, and without the bit it faults on
both [E0587]. [chips](chips.md) lists the forms. A field that a chip decodes and ignores gives wrong
data rather than a dead kernel. The copy and tensor pages own the exact field tables. The distinction kept here is that a run is not a verdict of
sameness.

## A refusal is a tool fact until silicon says otherwise

The assembler is an oracle, and its refusals are hypotheses. A refusal that comes from the
attestation gate is prior silicon evidence and deserves the benefit of the doubt. A refusal that is a
canonicalization or spelling mismatch is a tool problem, and the error text names which one it is
[R0032]. Two immediates in one arithmetic instruction, a zero offset written as an explicit
`+0x0`, and the `.RED` token on the shared-memory atomic are spelling refusals of this kind [U].

A legality verdict is only as durable as the exact bytes it was measured on. Build the cubin, dump
the word, read it back and compare it with the intended word before spending a launch on it. The
oracle-verified assembler refuses encodings that do not round-trip, and that refusal is a build
signal rather than a hardware result [R0032]. When the bytes match and the value is wrong, the
problem is silicon or control, not spelling.

Predicates did not launder an encoding on GB202. An illegal word faulted at issue even under a false
predicate, and the control was measured on GB202 only [E0086], so do not rely on a false guard on B200
or B300. A word whose control bits were overridden by a spill from the stall field is
a different word from the one the text shows [U: E0072 worklog section J, no sealed README]. Neither shows up as a build error.

## Not known

- The full re-sweep of the illegal texts on today's bytes has not run, so the number of remaining
  stale verdicts on sm_100a and sm_103a is unknown [E0324, R0032].
- Whether sm_120a can encode a stall of 0 or 12 to 15 with the no-yield bit set was not swept
  [R0032].
- The four-operand `IMNMX` verdict on sm_103a, and the `IMAD.U32.X` uniform-source verdict, are
  unverified [U].
- Whether sm_103a has a hardware int8 tcgen05 path is unknown. ptxas 13.3 refuses `kind::i8`
  [E0038], and a hand-edited `UTCIMMA` word, the int8 opcode, faults with 715 [E0591], though that
  attribution rests on the sm_103a decoder rejecting the word, so the fault may come from a missing
  path or from the encoding. Patched SS and TS words with bit 72 set and a bf16, s8 or u8
  instruction descriptor, and f16-kind words with an s8 descriptor, failed with an error code that
  was not recorded [E0638]. TS with the u8 descriptor was not run. For int8 GEMMs, trick 22 in
  [ninja-tricks](ninja-tricks.md) uses widened `kind::f16` instead [E0638].
- No Rubin (sm_107a) silicon exists here, so every Rubin encoding fact is compiler or disassembler
  output only.
