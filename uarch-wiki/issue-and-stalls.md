---
updated: 2026-12-17
---
# Issue and stalls

How an SMSP issues instructions is covered here: the control word's stall and no-yield fields, what
stalls do, the scoreboards and their wait rules, the dependency edges a consumer must respect,
instruction fetch, branches, and how the SMSP's warps share issue. An SMSP is one of the SM's four
scheduler partitions, and each SMSP issues at most one instruction per cycle. Most numbers here are
for one warp, in a warm loop, with empty queues, on B200 (sm_100a) and B300 (sm_103a). The RTX PRO
6000 (sm_120a, GB202) is named where it differs. A rate in cycles is not a time until it is divided
by the clock measured in the same kernel ([clocks](clocks.md)).

## The control word

Every instruction carries a control word in bits 105 to 125. The layout is the same on every
architecture measured [E0521, E0582].

| field | bits | width | meaning |
|---|---|---|---|
| stall | 105-108 | 4 | cycles before this warp may issue again, 0 to 15 |
| no-yield | 109 | 1 | 1 keeps issuing, 0 marks a switch point |
| write scoreboard | 110-112 | 3 | SB0 to SB5, armed on the result write. 7 means none |
| read scoreboard | 113-115 | 3 | SB0 to SB5, armed on the operand read. 7 means none |
| wait mask | 116-121 | 6 | scoreboards to wait on before issue |
| reuse | 122-125 | 4 | keep source slot A (bit 122), B (123) or C (124). Bit 125 has never been seen set |

Each warp has six scoreboards, SB0 to SB5, and a scoreboard index of 7 means that field names none
[E0521].
The reuse flag saves a register-bank read and is owned by [pipes-and-rates](pipes-and-rates.md).

Two encoding traps come before the rules.

- **The stall field is 4 bits and the no-yield bit is next to it.** An authored stall of 18 or 20
  does not encode an 18- or 20-cycle stall, because it spills into bit 109 and encodes stall 2 or
  4 with the no-yield bit set. nvdisasm still accepts the text because it checks the text, not what the
  control bits mean, and a bench builder with a range check rejects it [U: E0072 worklog erratum, unsealed]. Verify the encoded
  field, not the text.
- **With the no-yield bit set, a stall of 0 or of 12 to 15 is not encodable on sm_100a and
  sm_103a.** nvdisasm rejects it, ptxas never emits it, and the in-repo assembler refuses it
  [R0032]. Stalls 1 to 11 are legal with the bit set, and 0 to 15 are legal with it
  clear.
  sm_120a was not swept for this rule. [legality](legality.md) covers the per-chip encoding list.

## The stall field

The stall field is honoured exactly for a solo warp, with two clamps at the short end.

- **With the no-yield bit clear, a stall of 1 or 2 both clamp to the 2-cycle cadence, a stall of 3
  costs 3 cycles, and a stall of s of 4 or more costs exactly s cycles** [R0001, R0002]. NOP ladders at s = 4, 8 and 15, and an IADD3 ladder at s = 4, give
  elapsed = s·n + 2 with zero residual over rungs of 16 to 128 operations in straight-line code
  [R0001]. A ladder is the set of repeat counts that a rate is fitted over, and a rung is one of
  them.
- **With the no-yield bit set, a stall is not truncated.** A stall of 8 at the bit set spaces
  exactly 8.000 cycles per op [R0010]. A stall of 4 gives an exact dependent chain in time and
  value [R0010].
- **A stall below the dependency floor changes the value, never the time.** Dependent IADD3, FADD,
  FFMA and IMAD accumulator chains are value-exact at stalls 4, 5 and 6 at every rung and silently
  stale at stalls 1, 2 and 3, and the timing is the stall itself at stalls 3 to 6 and the 2-cycle cadence at stalls 1 and 2
  [R0002]. R0002 is a single B300 run. Timing
  alone therefore never proves a stall is safe.
- **ptxas never emits a stall of 1 to 3 for a true read-after-write pair,** so tables mined from
  compiled code miss that stale band [E0053, E0056].

**Occupancy is not protection.** At 2 to 4 warps per SMSP, IADD3 chains at stalls 1 and 2 stay
partly stale although the average spacing exceeds 4 cycles, because each warp issues in bursts with
2-cycle gaps. Values come out near-correct, 7 to 9 of 12, and vary by warp. A stall of 3 was correct
on L4 at 2 warps per SMSP and one op short on H100. Stalls 0 and 4 stayed correct at every occupancy
tested [E0065, five architectures]. Only the encoded stall protects, or a scoreboard where one
works.

## Stall 0

**Never emit stall 0.** It is pathologically slow rather than a shortcut, and its cost depends on
what is outstanding.

- **With no load outstanding, stall 0 costs 33.000 cycles per op for NOP, MOV and IADD3 on B200 and B300,
  and 34.000 on RTX PRO 6000** [E0597]. The 33.000 figure is exact from a ladder, with zero
  residual over the rungs [R0010].
- **With one load outstanding the ladder sits 222 to 336 cycles later with an unchanged slope.**
  The extra time is a fixed offset, not a second per-op cost of stall 0 [E0597].
- **HMMA at stall 0 costs 33.000 cycles per op on B300** [R0008]. That equals what NOP, MOV and IADD3 pay on both chips [E0597]. B200's HMMA stall-0 cost was not measured by ladder. **fp64 at stall 0 costs 75.0 cycles per op on
  B300** [R0004]. B200's stall-0 fp64 read 66.5 cycles per op from an 8-link chain [E0063]. The
  same method read 100.4 on B300, where the ladder gives 75.0 [R0004], so the B200 figure probably
  over-reads. MUFU at stall 0 read about 11 cycles per op above ALU from the same method [E0064].
  Neither figure was re-timed with no load outstanding, so both may include a load offset like the
  one above.
- **Because it is so slow, stall 0 reads correct values in every dependent class tested,** which
  were ALU, fp64, the HMMA accumulator, and ISETP and DSETP guards [E0053, E0063, E0051, E0054,
  E0066]. That correctness is the trap, because a small stall is more dangerous than none.
- What stall 0 is waiting for is not established.

## The no-yield bit

Bit 109 is the **no-yield bit**. Set means the warp may keep issuing and clear means the instruction
is a switch point.

- **With the bit clear, one warp issues at most once every 2 cycles on any pipe.** This is a hard
  floor, not a multiplier, and instruction-level parallelism inside the warp does not raise it
  [E0380, R0001].
- **With the bit set, one issue per cycle is the decode ceiling and the target pipe's acceptance is
  the real limit.** The measured rate of each pipe and the mix law are on
  [pipes-and-rates](pipes-and-rates.md). A mixed stream runs at
  cycles per op = max(1, the largest f_P / acceptance_P over its pipes), where f_P is the fraction of ops
  on pipe P. An alternating FFMA and IADD3 stream runs at 1.000 cycles per op, and an IADD3 to FFMA stream
  in the ratio 3:1 runs at 1.500 [E0384].
- **The bit selects the arbitration mode.** Clear is fair, set is greedy. [E0387] confirms the
  fair/greedy split on B200 and B300. On GB202 in the greedy mode the incumbent warp wins every
  cycle in which it is ready, and rivals get only its unready cycles, so even a rival on another
  pipe starves when the owner issues every cycle [U: unsealed GB202 runs]. On GB202 a handover happens only when the
  incumbent is unready, which means an encoded stall of 2 or more, a scoreboard wait, or an empty
  instruction buffer. A gap imposed by the pipe does not hand over, because the arbiter reads the
  stall counter, and a taken-branch redirect does not hand over to a rival that is not fetch-ready
  [U: unsealed GB202 runs].
- **A predicated-off instruction costs its issue slot and its pipe slot.** Predication suppresses
  the write-back, not the trip through the pipe [E0428]. With eight independent IMAD chains,
  a false guard runs at 2.00 cycles per op, a true guard at 2.04 and no guard at 2.11, all at the IMAD
  ceiling [E0428, E0433].
- **ptxas usually sets the no-yield bit.** At a stall of 11 it keeps the warp in 98.6 % of emissions
  on sm_103a and 99.5 % on sm_120a, against 58.8 % on sm_90a and 68.3 % on sm_100a [U: ptxas
  corpus]. Compiled Blackwell code is therefore mostly greedy-mode code.

## Scoreboards

A write scoreboard protects a result whose latency is not fixed. It does nothing for a result the
hardware computes in a fixed time, because there is nothing to wait on. The write and read scoreboard fields each name
one of six scoreboards, and the wait mask names the scoreboards the instruction must wait for
before it issues.

| producer class | does a write scoreboard and a wait protect the consumer? |
|---|---|
| variable-latency loads (LDG, LDS, LDC) | yes, this is the baseline contract |
| XU (the transcendental and bit-operation pipe, see [pipes-and-rates](pipes-and-rates.md); MUFU, POPC, F2F) | yes; on B300 the scoreboard resolves the result in about 18 cycles [R0003] |
| fp64 | yes on B300 and GB202, at a round trip of 44 cycles for a DADD on B300 [R0004] and up to 54 on B300 and 55 on GB202 by operand form [E0594]; on B200 it did not protect a close waiter, so space by elapsed |
| fixed-latency ALU and FMA | no; the value stays stale and issue is not serialized |
| HMMA accumulator | no; [tensor-cores](tensor-cores.md) has the floor and edges |
| predicates from ISETP | never; only elapsed time protects them |
| predicates from DSETP | yes on the slow-fp64 parts, B300 [R0015] and GB202 [E0063] |

- **A scoreboard is a no-op on a fixed-latency producer.** A write scoreboard armed and waited on
  an IADD3 [E0058, E0439] or an FADD [E0439] changes neither the value nor the timing. A stall-1
  IADD3 chain is just as stale and just as fast (2.2 cycles per op) with the scoreboard as without it, with
  the waiter at elapsed 2 cycles [R0009]. A pass that "protects" a short pair with a scoreboard
  silently corrupts results.
- **A wait on a scoreboard that was never armed, or that is quiescent, passes without waiting.**
  A wait only protects against the arms on the executed path [R0024].
- **Waits are counters.** N arms on one index need only one wait, which drains all N [E0073 GB202, U: B200 and B300].
- **The rule "latency at most 15 gets a stall, above 15 a write scoreboard" is ptxas convention,
  not hardware** [U]. On GB202 the HMMA edge to a MOV is (19, 23] with a write scoreboard that does nothing
  [E0033], and B200 fp64 has an edge of 8 with a scoreboard that did not protect a close waiter
  [E0594].

**Arm-slip.** With the no-yield bit set, arming a scoreboard becomes visible about 2 cycles after
issue; with the bit clear it is visible within 1 cycle [E0026]. A wait one cycle later, at distance
d = 1 from the armer, binds to the previous generation. It either passes at once, which gives a stale
read and can fault under a deep memory input and output (MIO) backlog, or it waits on an older
producer, in which case each op costs the round trip divided by 2 and a DADD 8-chain ends at 5.0
instead of 9.0 [E0022, E0062].

- **If the no-yield bit is set on the arming instruction and the next instruction waits on it, the
  armer needs a stall of at least 2, or one instruction in between.** A stall of 2 or
  more meets the rule, a stall of 4 is measured to cure the slip and is safe but loose [E0026,
  E0438, R0009]. ptxas has zero sites with an arm-to-wait distance below 2 in 548,909 pairs on sm_120a [E0077]
  and in 2.37 million pairs over sm_75, sm_89, sm_90a, sm_103a and sm_120a, apart from the
  documented USETMAXREG idiom on sm_90a [E0078].
- **With the no-yield bit clear, d = 1 is safe for a solo warp** [R0009, E0438]. Distance 2 is safe
  everywhere, even with about 72 loads in flight per SM, and a slipped wait does not consume the
  arm [E0073, E0077, E0078, E0080]. On GB202, twins with and without the wait at distance 2 show
  that the wait really blocks, across six instruction classes and 8 of 8 warps, with the service
  time between 3 and 47 cycles at 8 warps [E0073, E0077].
- A variant exists at warp granularity, where one warp's S2R or LDC read goes stale while the
  other warps are fine [R0030].

**Read scoreboards.** A read scoreboard releases when the instruction has read its operands, and it
is the only safe way to rewrite the source registers of a queued store under dense store pressure
[E0081]. The arming distance rule applies to read scoreboards as well. With the no-yield bit set,
put at least 2 cycles between the armer and the waiter. A d = 1 wait on a store's read scoreboard
lets the overwrite into the store and d = 2 holds. Under dense store pressure an STG reads its data register
8 or more cycles after issue on all five architectures, though never in quiet code. Under
store-queue saturation a read-scoreboarded STG whose arming stall was 4 or more stored another
register's value on all five architectures, and this is unexplained. Keep the arming stall of a
store's read scoreboard at 2 or less when a wait is used, and read the stall-4 remark in the
arm-slip rules above as covering write scoreboards only [E0081]. In a solo
warp no source hold was observed [R0018].

**XU needs the scoreboard, always.** A fixed spacing of 16 cycles holds only for one warp with an
empty XU queue [E0338, E0592]. With 8 or 32 XU ops queued ahead by the same warp, elapsed 16 is
stale on B200 and GB202. B200 is clean from 20. GB202 is clean from 20 in the small launch and with
32 ops queued, but with 8 queued the large launch still had 32 to 160 of 481,280 lanes stale at 20,
and it is clean from 24. On B300, MUFU.RCP and
I2F are stale through 24 and clean from 28, except that two large-launch cells with 8 queued ops
were still stale at 28 and clean at 32 [E0592], and E0577 found B300 clean from 32 [E0577].
MUFU.EX2 is the exception on B300. With nothing queued it was clean at 16 cycles, and for one
warp it was fresh by 14 cycles against a FADD consumer [R0003]. With 8 or 32 ops queued it was
stale through 20 and clean from 24 [E0592]. With nothing queued, in the large launch of 10 warps
per SMSP (launch geometry, not measured residency), elapsed 20 is stale in 1.7 to 5 % of lanes on
B200 and GB202, and on B300 MUFU.RCP and I2F are stale at 24 in 33 to 41 % of lanes [E0592]. These clean
points bound the tested launches only and are not safe distances. There is no interlock, not even within the XU. A dependent chain of n links at minimum
stall applies only about half of its links on all five architectures: 8 of 15 and 8 of 16 on
B200, B300 and RTX PRO 6000 in one harness and on B200 in another, but 7 of 15 on B300 in a third,
so the rounding at odd n is not settled [E0441, E0421, E0338]. Wait on the write scoreboard for every XU consumer. The intervals and the per-function
tables are on [pipes-and-rates](pipes-and-rates.md).

**fp64 has a write-after-write hazard** on B300 and GB202 when a result has no write scoreboard,
because the late result can land after, and overwrite, a younger write to the same register. On
GB202 it landed more than about 60 cycles after the last of 12 unprotected DADDs issued, and longer
gaps before the younger write were not tried, so no safe pad is known [E0440]. Arm a write
scoreboard on every slow-fp64 op whose destination is rewritten. [pipes-and-rates](pipes-and-rates.md)
has the conditions and the per-form edges.

## Dependency edges

**Elapsed** time is the issue distance from a producer to its consumer, in cycles. An **edge** is
the smallest elapsed time at which a consumer with no scoreboard wait reads the new value. An edge
written (a, b] means the consumer read the old value at a cycles and the new one at b. Every number
in this section is for one warp, with empty queues, unless a sentence says otherwise.

The base rule is that a fixed-latency result needs 4 cycles within one pipe side and 5 across the
ALU and FMA sides [E0558]. [pipes-and-rates](pipes-and-rates.md) owns the pipe-side map and the sub-pipe
model. The table gives each class's measured edge and the exceptions to the base rule.

| producer to consumer | edge (cycles) | source |
|---|---|---|
| ALU or FMA result to a consumer on the same side | 4 | [E0558] |
| ALU to FMA or FMA to ALU | 5 | [E0558, E0592, E0595] |
| MOV immediate to MOV | 4 | [E0443] |
| MOV.64 immediate to consumer | 4, RTX only | [E0083] |
| IMAD.WIDE.U32 high word to IADD3 or MOV | 5 | [E0592, E0595] |
| IMAD.WIDE.U32 low word to MOV | 3 (stale at 2) | [E0592, E0595] |
| IMAD.WIDE.U32 high word to STG data | 4 | [E0595] |
| IADD3 to STG data operand | 4 for one warp, not a floor under MIO pressure | [R0033 B300] |
| LOP3 or IMAD producer to an IMAD.WIDE.U32 consumer | 4 for a solo warp with the no-yield bit clear, even across the sides; other producers were not tried | [R0033 B300] |
| IMAD.WIDE.U32 low word to an address consumer | 1 for a solo warp, not a floor under load | [R0033 B300] |
| ISETP to @P guard | 13 (stale at 12) | [E0437] |
| ISETP to predicate read as a data operand | 4 on B300; not measured on GB202 | [R0005] |
| DSETP to @P guard | 14 on B200; 51 on B300 without a scoreboard, stale at 50, from one run | [E0595, R0015] |
| UIADD3 to `[R.U32+UR]` (`LDG`, `STG`, `ATOMG`) | 8 on B200; on B300 only STG was measured, at 8 | [E0573, E0634] |
| R2UR to `[R.U32+UR]` (`LDG`, `STG`, `ATOMG`) | 12 on B200; on B300 only STG was measured, at 12. With the no-yield bit set, where a stall of 12 does not encode, a stall of 8 and then a NOP with a stall of 4 to 6, 12 to 14 cycles in all, gave the new address | [E0573, E0634, R0032] |
| fp64 to fp64 | 8 on B200 only; wait the write scoreboard on B300 and GB202 | [E0594] |
| XU to any consumer | wait the write scoreboard; 16 is solo and empty-queue only | [E0592, E0577] |
| HMMA accumulator to itself | 15 on B200 and B300; fresh at stalls 1, 4 and 8 on GB202, by an unmeasured mechanism | [E0534, E0392, R0008] [E0653] |
| HMMA result to a non-tensor consumer | (12, 15] on B200 and (19, 23] on GB202 with a MOV, and 14 on B300 with a FADD, stale at 13; on the Workstation Edition 20 for an FADD of the first result register, and 28 by stall counts for a LOP3 of the fourth | [E0033, R0023] [E0653] |

- **A consumer at 4 cycles across the sides usually reads neither the old value nor the new one.**
  With the no-yield bit set on the producer, 36 of 44 layouts on B200 and B300 and 32 of 38 on GB202
  read neither [E0558]. What they read is often the producer's first source and sometimes zero
  [E0558, E0592]. At 1 to 3 cycles every architecture reads the old value. Never rely on a read at
  4 cycles. With the bit clear, FFMA to IADD3 at 4 cycles read the producer's first source on all
  three chips [E0592], while the cross-pipe pairs on B300, including FFMA to IADD3, read a hard
  zero [R0033], and the two records are not reconciled. A bit-set MOV producer with a cross-pipe
  consumer read shifting garbage on B300 [R0034].
- **The IADD routing on GB202 depends on surrounding work.** An independent IMAD before the producer
  or the reader can make IADD3-to-IADD3 fail at encoded gap 4 while a matched LOP3 passes. Gap 5
  passes throughout the tested matrix, no bank conflict is required, and more warps can hide the
  failure. SHF-to-IADD3 also fails at 4 and passes at 5, so reserve 5 when the producer and reader
  routes cannot both be guaranteed [U: GB202, routes not observed].
- **MOV immediate.** A 12-link chain with a distinct value at each link, run at 4 warps, reads
  stale at stalls 1 to 3 and fresh at 4 to 5 on B200, B300 and GB202 [E0443]. On GB202, MOV.64 needs an even
  destination pair. An odd one
  byte-verifies and then raises ILLEGAL_INSTRUCTION. MOV.64 is clean at 4 cycles on GB202, solo and at
  8 warps [E0083]. sm_103a has no MOV.64 variant in nvdisasm 13.4 [R0032].
- **IMAD.WIDE.U32 needs 5 cycles before an IADD3 or MOV reads the high word.** At 4 cycles an IADD3 reads
  zero, and on B200 and B300 320 of 37,888 MOV lanes read stale values, all in the first CTAs
  launched. GB202's MOV edge is 5 at 10 warps per SMSP [E0592]. The low word reached MOV at 3
  cycles, the smallest spacing tested, with an immediate multiplier [E0592]. With a register
  multiplier the low-word edge is 3 on B200 and B300, where it is stale at 2, and at most 2 on
  GB202, and the high-word edges do not move [E0595]. Store data from the high word is fresh from 4
  cycles on B200 and B300 and from 3 on GB202 [E0595]. An address that needed the new high word
  faulted at 4 cycles and passed at 5 on B300 in two runs each, but the raw output of that test was not kept [R0033]. No other address consumer
  has been measured.
- **A register that was never written reads as 0, and a destination that has never been written
  costs no extra cycles** [R0033].
- **A UISETP that reads the uniform register written by a UIADD3 needs 4 cycles of elapsed time.**
  At 1 to 3 cycles the compare silently reads the old value and a loop runs an extra lap. What
  counts is elapsed cycles, not the stall field, so three NOPs of stall 1 or one NOP of stall 3
  works like a stall of 4 [E0461-warpclock-lap-control; R0013 found a floor of 4 for a dependent UIADD3 chain on B300, from one run].
- **Load rarely moved fixed-latency edges, but it can.** Contention did not move the IADD3 edge on
  L4 [E0024] or on B300 with 7 warps on the pipe [E0031], or the BMSK and FSEL edges of 4 on GB202,
  quiet and with 7 warps [E0028]. Going from one warp per SMSP to 10 left the ISETP-to-guard edge
  of 13 and the FFMA, F2FP, IADD3 and IMAD.WIDE.U32 edges unchanged on B200, B300 and GB202, with one
  exception: GB202's IMAD.WIDE.U32 high word to MOV is clean at 4 with one warp per SMSP and needs 5
  at 10 warps per SMSP [E0592]. XU results have no fixed edge and grow with occupancy and queue
  depth (see above). Use the edge measured under load.
- **What ptxas emits is a compiler bound, not a safety bound.** The smallest dependent spacing ptxas
  emitted with no scoreboard wait over about 200 million corpus instructions is 4 cycles for the
  fixed-latency classes on every architecture, 4 for ISETP to predicate on most architectures and 5
  on sm_120a, 2 for uniform ops and 5 for CS2R [U: ptxas corpus]. These are emission floors, and each value is the smallest over all consumers of that producer. So FFMA's 4 is the same-side case, where the edge across the sides is 5 [E0558, E0592], and an ISETP guard reads at 13 [E0437]. A small
  gap in compiled code can still be correct because ptxas armed a scoreboard, and a table mined from
  compiled code cannot show the stale band below 4 [E0053, E0056].

## Predicates

**A 32-bit ISETP needs 13 cycles of elapsed time before an ALU instruction it guards reads the new
predicate, and no scoreboard shortens that.** Other predicate reads have different distances,
because the distance depends on how the predicate is read, on the producer's width, on the register
file, and on the chip.

- **The guard reads the value from two writes back at elapsed 1 to 2 cycles, from one write back at
  3 to 12, and the exact value from 13 on,** on B200 and B300 [E0437, R0005]. On GB202 the same counts hold after removing one constant stale
  generation from the raw record, which the record traces to an IADD3-to-ISETP source read longer
  than 4 cycles there [E0437]. Staleness falls
  monotonically, so raising a stall costs time but never correctness.
- **A forward @P0 BRA measures the same 13 cycles**, taken and not taken, with 1 and with 10 warps
  per SMSP [E0592]. A stall of 13 on the ISETP is enough when the guarded instruction comes directly
  after it [E0437, E0592].
- **A write scoreboard does not help.** An ISETP that sets a scoreboard which the guarded
  instruction then waits on reads just as stale as one with no wait [E0437]. Only elapsed time
  protects the guard, so fill the gap with independent work. The ptxas emission bound of 13 is
  exactly the silicon edge, so there is no hidden slack [R0005].
- **The silicon results cover a 32-bit ISETP writing P0, read by @P0, by IADD3, by MOV or by a
  forward BRA** [R0005, E0437, E0592]. The 13 cycles hold for a fixed-latency producer.
- **Predicate as a data operand needs 4 cycles on B300.** An ISETP feeding a SEL as a source on B300 is
  stale at elapsed 1 to 3 and fresh at 4, in both flip directions and in two runs [R0005]. B200 was not measured for this consumer. On GB202
  the close read that was measured is a register edge into the ISETP, stale at 4 and fresh at 8,
  and the predicate data operand itself was not measured there [E0437]. A compiler corpus gives 5
  for sm_120a, and that value is mined, not measured, so do not use it.
- **DSETP is the exception.** Its own write scoreboard does protect its predicate on the
  slow-fp64 parts, B300 [R0015] and GB202 [E0063]. A DSETP scoreboard was not tested on B200.
  [pipes-and-rates](pipes-and-rates.md) has its edges.
- **Stall 0 reads the new predicate**, because it is so slow. A loop of three instructions with it
  takes about 55 cycles per iteration, and 57 on GB202, so it is never worth emitting [R0010,
  E0437, E0054].

The table compares silicon with the smallest dependent spacing ptxas emitted with no scoreboard
wait. A ptxas bound is compiler policy, not a hardware distance, and the whole ptxas column is
compiler output [U].

| class | silicon | ptxas bound |
|---|---|---|
| ISETP to @P guard on an ALU op | 13 on B200, B300 and GB202 [E0437, E0592] | 13 |
| ISETP to @P0 BRA | 13 on B200, B300 and GB202, taken and not taken, 1 and 10 warps per SMSP [E0592] | 13 |
| ISETP to predicate data operand | 4 on B300 [R0005]; not measured on GB202 | 4, and 5 on sm_107a and sm_120a [U: compiler only] |
| 64-bit ISETP (.EX or .S64) to guard | not measured | 14 on sm_107a and sm_120a [U: compiler only] |
| UISETP to BRA.U | 8 on B300, stale at 7 or less [R0013] | 9 on every architecture [U: compiler only] |

- **There is no single predicate latency,** and no single fallback rule. The ISETP rule above is a
  guard rule for a 32-bit producer. The data-operand read is shorter, UISETP reaches BRA.U in 8
  cycles, DSETP's scoreboard works, and the compiler-only rows are untested on silicon.
- **There is no Rubin silicon,** so every sm_107a number is compiler output. The same holds for the
  sm_120a compiler bound of 5.
- **Variable-latency predicate producers have no measured bound.** In the corpus ptxas never
  emitted a read of one without a scoreboard wait, so no silicon cell exists.

## Instruction fetch

Instruction fetch is a separate limit from issue. Warm, resident code issues at its measured rate.
Code that is cold, streaming or very large pays a fetch cost that has nothing to do with stalls.

**B200 and B300** [E0385]:

- **A resident loop of NOPs at the no-yield bit set and stall 1 adds no per-op cost for bodies from 512 B to 16 KB.** Its marginal cost is exactly 1.000 cycles per op, identically on both chips.
- **Above a body size somewhere in (5120, 6144] B, each lap costs a flat 19 cycles more.** A lap of
  N instructions costs N + 36 cycles below the edge and N + 55 above it, and the per-op rate does
  not change. GB202's residency edge, [4160, 5184) B of executed footprint, is a different quantity.
  The two ranges overlap, so which part holds more code is not settled. The step above is a
  constant per lap, not a change of per-op slope, so it does not conflict with the issue-exact
  warm B300 code up to 24 KB below [E0385, R0051].
- **A first execution costs about 3.0 cycles per op on B200 and about 2.41 on B300,** against 1.05 for a
  repeat of a 16 KB body, and the cost is flat up to at least 16 KB. Never time one-shot code here
  and call it an issue rate.
- **On B200 the effective L1I capacity for straight-line code sits between 24 and 32 KiB** [E0634].
  At 1 warp per SMSP, warm 16 and 24 KiB loops run at 1.004 to 1.007 cycles per op, and 32 KiB
  loops at 1.194 for an FFMA-only body and 1.383 for a mixed body of FFMA, IADD3 and LOP3. Warm 48
  to 96 KiB loops at 1 warp per SMSP run at 3.033 to 3.047 cycles per op as the only CTA of their
  launch, but 74 SMs, one per TPC, running 48 or 64 KiB FFMA loops at once had a median of 2.524 to
  2.537. The cold pass jumps between 64 and 96 KiB, to 5.47 to 5.55 cycles per op for the FFMA body
  and 7.97 to 8.24 for the mixed one [E0634].
- **The two SMs of a B200 TPC share the L1I** [E0634]. Beside a sibling SM running an unshared
  96 KiB loop, a 24 KiB loop at 2 warps per SMSP runs at 1.51 to 1.62 cycles per op, against 1.004 to
  1.007 beside an idle sibling and 1.03 to 1.04 when both SMs run the same loop. Against an idle
  sibling, the busy one slows a 32 KiB loop 2.07 to 2.28 times at 1 warp per SMSP and 1.58 to 1.79
  times at 2 warps, and leaves a 16 KiB loop at 1 warp per SMSP unchanged [E0634].

**sm_103a fetch**, measured on one B300 board [R0001, R0051]:

- A first pass of a straight-line body that issues faster than about 4 cycles per op pays a startup
  transient of about 85 to 90 cycles, made of deterministic layout-dependent jumps. Sustained cold
  fetch runs at 2.00 to 2.14 cycles per op at 8 B/cy of demand, flat to 48 KB, and at 2.08 to 2.54 cycles per op at
  16 B/cy, rising with body size.
- Warm 1-cycle streams are issue-exact through 24 KB of body for a warp running alone and run at
  1.15 to 1.20 cycles per op at 32 KB. By 48 KB every warm stream converges to about 2.42 to 2.43
  cycles per op, including a 2-cycle NOP stream [R0051]. So a warm loop body of 24 KB fits the L1
  instruction cache (L1I) and one of 32 KB already misses, the same knee as on B200, where FFMA loops
  run at 1.004 cycles per op at 24 KiB and 1.194 at 32 KiB [R0051, E0634].
- For two warps on one SMSP, R0051 guessed a limit near 16 KB, but no warm two-warp run exists [U:
  inference in R0051]. R0047's UMOV pair crept from 2.02 to 2.34 cycles per op over timed bodies of 2
  to 8 KB, but that pass had never executed before and matches a lone warp's cold rates of 2.08 to
  2.33, so it measures cold fetch [R0047, R0051].
- At 48 to 64 KB a warm lap at 2.43 cycles per op is slower than a cold linear pass at 2.00 to 2.14 cycles per op.
  Wrapping to an evicted loop head streams worse than a first pass. The observation is recorded and
  not explained.
- **The trade against GB202 is different rather than better.** sm_103a keeps far more code
  resident than GB202 and streams it more slowly once it stops being resident [E0385, R0051]. A
  kernel whose warm straight-line code passes about 48 KB of SASS runs fetch-bound at about 2.4 cycles per op even
  with clean register banks, and it starts to creep at about 32 KB [R0051].
- Three consequences follow. Measure rates at minimum stall in a warm loop and time a later lap.
  Ops with an interval of 4 cycles per op or more are immune to the cold penalty. A real kernel pays the
  cold cost on first entry to every cold code region.

**GB202** [E0074]:

- **Streaming code is supplied at 13/12 cycles per op,** with one bubble of 2 extra cycles per 384 B, for
  NOP and CS2UR alike. The cost is at the fetch frontier, because resident loops run at 1.00 within
  a lap, and a new launch pays 13/12 again. The 13/12 comes from per-window deltas inside straight-line streams, which have no loop tail,
  so the extra lap that some of E0074's loop runners carried, which biases a whole-loop rate by
  (laps + 1)/laps, does not apply to it [E0074, E0385, E0461-warpclock-lap-control].
- **The loop residency limit lies in [4160, 5184) B of executed code.** A model of a 4 KB L0
  instruction cache plus an instruction buffer of about 48 instructions fits the range, but the two
  parts were not identified separately [U: model only].
- **Staging depends on total kernel size,** meaning the body plus a shell of about 2 KB. Up to about
  114 KB the code is staged and runs at 13/12 cycles per op throughout. At about 130 KB it is a hybrid, with
  a clean prefix of about 66 KB and then chunks of about 13 to 18 KB, with storms of 700 to 1000
  cycles at the chunk boundaries. From about 146 KB there is a prefix of about 61 KB and then 4.1 to
  4.3 cycles per op per granule, about 100 cycles per 384 B. A second dense warp per SMSP about doubles
  throughput in the granule regime, through mutual prefetch.
- **Pairs at the no-yield bit set and stall 1 run at exactly 1.00 instructions per cycle (IPC)
  combined on GB202,** measured over 4 to 64 KB at a resolution of 1 op. Pairs that run the same
  addresses take turns of 48 ops with swaps that cost nothing, and pairs on disjoint addresses take
  turns of about 24 to 40 ops. Buffer drain is the working model for the 48 [U: model only].
  Resident loop pairs alternate whole laps at 1.00, and a pair of 16 KB streaming loops with a
  ptxas-style tail shows the same beat of 48 ops. An encoded stall of 2 or more makes the warps mesh
  op by op, at 2 cycles per op each. On B300 no 48-op turns appear at any probed granularity, and a
  per-op trace there alternates one operation at a time, which is probe-scoped rather than an
  ownership rule [R0038, R0046].
- **Three or more warps per SMSP** need an incumbent that is unready for at least about 2 cycles and
  a rival with a non-empty buffer. The fetcher stages about one standby warp at a time, so fairness
  tracks the unready windows. With no unready windows, as in dense straight-line code or a bare
  backedge, one pair locks in after a startup scramble of about 800 cycles and the rest starve until
  it exits, even when resident. Which pair wins follows no simple arrival rule. A tail that is
  unready for about 50 cycles gives full 3- or 4-way rotation [U: unsealed GB202 runs]. With one
  short stall row per lap, rotation is partial [U: unsealed GB202 runs].
- **Two warps fully serialize if and only if both need branch redirects.** A straight-line rival
  always coexists [U: unsealed GB202 runs].

## Branches

**An untaken branch costs nothing beyond its issue slot** [R0022, R0050].

**A uniform (non-divergent) taken branch to a resident target on B300 costs an 8-cycle redirect, or 9 cycles when the
target sits at line offset 112 mod 128 [R0050],** the last 16 B sliver of the line. A sweep of forward
targets at 16 B resolution over 384 B finds 8 at every phase except the three whose target sits at
offset 112 mod 128, and the redirect does not depend on direction or distance [R0050]. Skips of 4, 16 or 64
rows all cost 8, and a backward taken branch costs 8 at every probed phase [R0050]. The +1 at
offset 112 appears at three different residues modulo 384, so there is no 384 B period-3 term on
B300. A backward branch to an offset-112 target cost 8 in the
one probe, so the +1 is sealed for forward targets. The scope is resident targets in a warm 3-lap
loop; the streaming target regime on sm_103a is open. These were measured on one B300 board
[R0050].

**A taken BRA to the very next instruction costs 10.56 cycles against 2.00 for a NOP,** bit-identical
on B200, B300 and GB202, and the redirect is paid whenever the branch is taken [E0435]. A
separately measured loop-redirect constant is 10.0 cycles on B200 and B300 [E0103]. The numbers
10.56, about 11, 10.0 and 8 measure different quantities. The 10.56 is an issue interval, about 11
a handover window, 10.0 a loop-tail constant, and 8 a redirect over the cadence. On B200 the
taken-minus-untaken redirect by alignment is unmeasured.

**GB202's streaming-target alignment map** [U: unsealed GB202 runs]. A taken branch to a streaming
target costs a base plus two alignment terms. The first term is the target's offset in its 128 B
line. In the far tier the cost is 24, 25, 27, 26, 29, 29, 29 and 42 cycles at offsets 0 to 112, so
never put a hot target at offset 112 mod 128, where it costs 18 cycles more. The second term is the
line's place in its 384 B group, which has a period of 3 and an effect of plus or minus 4 cycles. In
the near tier, where fetch-ahead covers the target and the stride is at most about 144 B, the base is
11 and the classes span 11 to 26 cycles. Warm and cold targets cost the same, and resident targets
cost about 0 visible cycles. A taken branch hands over only in its redirect window of about 11
cycles, and only to a rival whose instruction buffer is ready. That holds for resident code and not for
streaming code. Untaken branches open no window and
the op count is irrelevant.

**Loop-tail hang on GB202.** Long stall rows with the no-yield bit clear in a hand-written loop tail
randomly hang the SM when the multi-warp streaming bodies are dense, which means the bit set and
stall 1. The ptxas uniform loop tail is clean in 144 of 144 launches [E0074], and a vector tail with the bit
set cures it; ptxas never emits the pattern. Write loop exits the way ptxas does [E0074].

## Warp scheduling

**Two arbitration modes.** Bit 109 clear is fair and set is greedy, as described under the no-yield
bit. The rules below are measured per mode.

**One warp alone.** With the bit clear the warp issues once per 2 cycles on any pipe [E0380, R0001].
With the bit set one issue per cycle is the decode ceiling, capped by the pipe's acceptance
[pipes-and-rates](pipes-and-rates.md). Predicated-off instructions cost their slot there too
[E0428].

**Several warps in fair mode.** The issue pattern follows demand, where a warp's demand is 1 divided
by its issue period.

- On GB202, homogeneous streams whose total demand is at most 1 per cycle pack perfectly. On B200
  and B300 the bound is the pipe cap instead, which is covered below. Each warp keeps its
  cadence with its phase offset from the others, so minimum, median and maximum issue intervals
  agree. For three warps at stall 3 the pattern is 120120, and for four warps at stall 4 it is
  2103 [U: unsealed GB202 runs].
- Mixed pipes do not pack this way. A CS2UR plus IADD3 pair with a total demand of 1.0 runs at 5
  cycles per pair in a duel, against 4 cycles solo [U: unsealed GB202 runs].
- Above a demand of 1, two warps hold the two phases of the comb and about every 4 issues, about 8
  cycles, one of them swaps with a benched warp. The gaps are about 9 cycles at 3 warps and about 12
  at 4. The result is fair in the long run and bursty in the short run, and no starvation was seen.
  Rotation is round-robin over a stable order per SMSP [U: unsealed GB202 runs].
- Two warps lock into complementary combs at exactly 2.00 cycles per op each, stable over hundreds of
  cycles, and the first warp's rhythm is undisturbed when the second arrives [E0071, U: GB202
  worklog runs].
- Warps at the no-yield bit set serialize into the same order, as one queue, and the rotation
  order is not shown to follow arrival [U: unsealed GB202 runs].
- **On B300 fair mode the limit is the ALU pipe, not the issue port, and B200 was not measured with a pair.** Two ALU-pipe warps on one SMSP
  with an encoded stall of 2 run at 4.03 and 3.57 cycles per op each, 88 % overlapped, an aggregate of about
  0.53 op/cycle, which is the ALU pipe's 1 op per 2 cycles per SMSP. A solo warp at 2.0 cycles per op
  already saturates the ALU pipe, so perfect packing exists only up to the pipe cap [R0046, R0041].
  At stall 4 two MOV warps on one SMSP both run at exactly 4.00 cycles per op [R0041].
- The finishing spread, the slowest warp's time over the fastest's, stays at most 1.12 at every
  occupancy tested, 2 to 8 warps per SMSP, on all three chips [E0387].

**Several warps in greedy mode.**

- **On B300, two dense ALU-pipe streams at the no-yield bit set did not overlap inside a
  straight-line timed window of 128 to 512 MOVs.** Unprobed pairs either ran one after the other,
  with 0 % overlap at each warp's solo 2.00 cycles per op, or nested, with one warp fully stalled
  while the other ran its window. The mode is bimodal per launch, and the rates are never unfair
  [R0046]. A per-op probe pair breaks the exclusivity and makes the traced warps alternate per op;
  no ownership quanta appear in either mode [R0038, R0046]. These results come from one B300 board.
  Over a longer looped run the warps do take turns: two IADD3 warps per SMSP running 64 laps of a
  64-op body finished 18,695 to 18,708 cycles after a common barrier, within 3 cycles of each other
  and 1.78 times the 10,511-cycle solo time, on B200 and B300 [U: re-analysis of E0387 raw data].
  How often ownership changes, and whether the loop tail triggers it, was not measured. A solo warp
  at 2.0 cycles per op already fills the ALU pipe, so either way a second warp adds no ALU
  throughput. Uniform-datapath streams do share. One UMOV warp per SMSP runs at 1.00 cycles per op,
  so the SM issues at most 4 instructions per cycle, two co-SMSP UMOV warps run at 2.00 cycles per
  op each, and 8-warp UMOV streams ran concurrently [R0040, R0046].
- **B200 and B300 neither share dense greedy warps fairly nor drain them one at a time.** With 8
  IADD3 warps per SMSP at the no-yield bit set (64 laps of a 64-op body, all started by one
  BAR.SYNC), the B200 warps on SMSP 0 finished at 23,689, 35,475, 48,001, 51,932, 54,672, 62,080,
  65,870 and 69,153 cycles, and B300's staircase is within about 3 percent of it at each step
  [E0387]. The first warp's 23,689 cycles is 2.25 times the 10,511-cycle solo time, and several gaps
  are shorter than one warp's 8,192 cycles of ALU-pipe work, so several warps progressed at once. At
  4 warps per SMSP the finishes are about 3,770 cycles apart (24,222 to 35,516), and at 2 warps both
  finish together [U: re-analysis of E0387 raw data]. GB202 instead drains dense warps a pair at a
  time: at 8 warps per SMSP the first two pairs finish at 16,831, 16,839, 36,003 and 38,775 cycles
  [E0387], and at 4 warps per SMSP the first pair finishes at 16,724 and 16,811 cycles, the same as a
  lone pair, and the second at 33,486 and 33,608 [U: re-analysis of E0387 raw data].
- **Dense FP32 at 8 warps per SMSP stays fair on GB202**, with a spread of 1.040, but not on B200
  and B300, where the spread is 1.720 [E0387].
- **Occupancy hides memory latency but does not time-share dense compute.** At the bit set the cases
  measured as unfair are IADD3 at 4 or more warps per SMSP on all three chips and FFMA at 8 warps per
  SMSP on B200 and B300. FFMA at 2 to 4 warps per SMSP, where the pipe is just full, finishes fair
  in either mode [E0387]. A finishing spread cannot show short-run exclusion, so use saved per-warp
  windows and check that they overlap before quoting a multi-warp rate.

A co-resident measurement at the no-yield bit set therefore measures unfair or serialized ownership unless the
workload stalls, and a fair-mode measurement gives deterministic combs. The mode is part of the
measurement.

**Warp placement and start order.**

- **A warp's SMSP is its hardware warp slot, SR_VIRTID, modulo 4, not its CTA-local warp index.**
  This held on B200, B300 and GB202 for slots 0 to 39 with 5 co-resident CTAs per SM [E0592]. On
  GB202 a second co-resident CTA did not restart at SMSP 0 and took slots 1, 2, 3 and 0 instead
  [U: unsealed GB202 runs].
- **Start order is not warp-id order and differs by chip.** GB202 starts warps 0, 1, 6 and 7 before
  2, 3, 4 and 5 [E0071], and trios start with the high slot first [U: unsealed E0072 worklog]. B300 starts warps 6 and 7
  first and 0 and 1 last in 8 of 10 launches at block size 256; the other two ran
  [6,4,7,5,1,2,0,3], which puts warp 7 third and warp 1 fifth, and the order of the middle warps
  varies [R0040]. Do not rely on either order.
- An SM has 64 warp slots on B200 and B300 and 48 on GB202 [E0412, E0413, E0452], so GB202's occupancy has a different
  denominator ([chips](chips.md)).

## Reconvergence and barriers

**BSSY and BSYNC.** A BSSY and BSYNC pair around a non-divergent body costs a fixed 15.1 cycles on
B200 and B300, the same with 8 and with 64 body instructions [E0386]. On GB202 an empty pair in a
solo warp with the no-yield bit clear costs 20.0 cycles [E0090]. The chips and the constructions
differ, so keep each number with its chip. The cost per divergent path is unknown, because the
K-way ladder in [E0386] is non-monotone and its probe is suspect.

**bar.sync** costs exactly 12 + 2W cycles, where W is the number of participating warps. This held
for W of 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32 on B200, B300 and GB202, with a largest residual of
0.26 cycles [E0432]. Read it as a fixed part of about 12 cycles plus 2 cycles per participating
warp. Participating warp w sits on SMSP w mod 4, so at W = 4 each SMSP holds one of them, yet the
cost still rises by 2 cycles per warp. The 2 cycles per warp is therefore serialization across the
SM, not one warp's issue floor, and where it happens was not measured [E0432, E0592].

- A 1024-thread __syncthreads costs 76 cycles, which is the law at W = 32, and a 256-thread one
  costs 28 cycles, which is the law at W = 8 [E0432].
- Named barriers cost what barrier 0 costs: 28.00 cycles at W = 8 for ids 0, 1, 2, 7, 14 and 15
  [E0432].
  They are independent: a 4-warp group on barrier 1 costs 20.0 cycles whether a rival on barrier 2
  spins or sleeps 8 microseconds between arrivals, the same as with no rival, measured on B200 and GB202 [E0432].
- On B200 and B300 the count operand and the CTA size do not matter [E0432]. A 1-warp barrier costs 14.0 cycles as
  bar.sync 0, 32 or as bar.sync 0, in a CTA of 32 or of 1024 threads. An uncounted bar.sync 0 in a
  1024-thread CTA costs 76.00 = 12 + 2 x 32 cycles; the 1024-thread cells were run on B300 only [E0432].
- **On B200 a plain `if (cond)` beat `__all_sync` on a warp-uniform condition.** With a condition
  true on 24 of 32 laps guarding a `__shfl_sync`, `if (cond)` took 107.53 to 108.01 cycles per lap,
  against 120.30 to 120.49 for `__all_sync(0xffffffffu, cond)` [E0637]. The first compiles to a BSSY
  and BSYNC pair, the second to VOTE.ALL.
- **Authoring hazard.** A hand-written BAR.SYNC row with a dense stall-1 control word and no barrier
  wait issues every 4.75 cycles [E0435]. That is an arrival rate, not the barrier cost, and the row
  may not synchronise as the source implies. The 4.82-cycle figure on GB202 is the same kind of
  number, and its multi-warp hangs probably come from that control word, though this was not
  checked [E0090].
- **Give a hand-written BAR a stall of at least 6.** On B200, B300, the RTX PRO 6000 Workstation
  Edition and a GB202 whose board was not recorded, an LDS right after BAR.SYNC or
  BAR.SYNC.DEFER_BLOCKING read stale data up to stall 4 with the no-yield bit set and up to stall 5
  with it clear [R0055 B300, E0634, E0638, E0639] [E0653]. It read clean data from the next stall.
  An STS has the same floor on B200, B300 and the Workstation Edition, and so does an LDG on B200 and
  the Workstation Edition [E0634, E0638] [E0653]. On B300 an LDG right after either form was held
  and read fresh at every stall from 1 to 10, in the only harness that tested it [E0638]. The
  Workstation Edition runs used only one CTA of 128 threads, whose last warp arrived 1,283 to 2,011
  cycles late [E0653]. Under BAR.SYNC there, an IADD3, MUFU.RCP or DFMA issued before the release
  at stalls 1 to 3, and from stall 4 it or the clock read one cycle after it was held [E0653]. A
  CS2R alone issued early below the LDS floor there, as in E0639 [E0639] [E0653]. A clock read does
  not show this floor, because under BAR.SYNC on B200 and B300 the clock read after the LDS showed a
  wait from stall 4 while the LDS still read stale [E0634, E0638].
  [ordering-and-atomics](ordering-and-atomics.md) has the handoff costs.
- **BAR.SYNC.DEFER_BLOCKING lets an ALU successor run inside the wait.** An IADD3 right after it
  issued before the release at every stall from 1 to 10 on B200 and B300, and so did a DFMA on B200
  and a CS2R on the same GB202 [E0634, E0638, E0639]. On the Workstation Edition an IADD3 and a
  CS2R did too, so there a clock read after this barrier does not time its release [E0653]. After a
  MUFU.RCP, and after a DFMA on B300, the next clock read waited for the release from stall 5 with
  the no-yield bit set and from stall 6 with it clear [E0634, E0638]. On the Workstation Edition the
  MUFU.RCP and the DFMA were themselves held from those stalls [E0653].

## Not known

- What stall 0 is waiting for, and what it costs for MUFU with no load outstanding.
- The scoreboard release latency per architecture, in cycles from the producer's write to the
  waiter's release.
- Whether B200's XU edge is 15 or 16 cycles [E0421], and whether the difference comes from the chip
  or from the detector. The question is academic for scheduling, because the scoreboard is required anyway.
- The edge from the IMAD.WIDE.U32 high word into an address. Only the pass at 5 and fault at 4 are
  known on B300 [R0033].
- Why one R0033 pair reads zero at elapsed 1 to 3 and fresh at 4, which fits neither the
  stale-then-zero signature nor the cross-pipe edge of 5 [R0033].
- How a GB202 HMMA gets its own accumulator in time at stall 1 [E0653], and whether untested accumulator types do.
- Whether the resident-loop edge on B200 and B300 is set by body size or by executed footprint. The
  measured ranges overlap with GB202's.
- The exact fetch granularity, the shape of the cold-fetch penalty, the exact L1I size and which
  cache feeds a loop that overflows the L1I. Only a range is known for the size: on both B200 and
  B300 a 24 KiB loop body fits and a 32 KiB one does not [R0051, E0634].
- Whether the rotation order in fair mode is fixed or follows arrival, and whether the issue queue
  is CTA-blind across co-resident CTAs.
- Why a GB202 mixed-pipe duel (CS2UR plus IADD3) in fair mode runs at 5 cycles per pair against 4 solo, and why a trio at
  stall 4 takes phases 0, 1 and 3 rather than 0, 1 and 2.
- The per-warp release skew at bar.sync, and the latency from wake to issue for each kind of
  blocker.
- The cost per divergent path, and the cause of the GB202 multi-warp hangs.
- Whether one warp's XU or slow-fp64 edge changes when unrelated kernels are running on the SM.
- Why a read-scoreboarded STG stored another register's value under store-queue saturation.
- How GB202 stages code above about 114 KB [E0074], and whether rivals on the same pipe are gated
  by pipe acceptance as well.
- Whether the ISETP classes that were not measured behave like the guard: FSETP, PLOP3, a 64-bit
  ISETP producer, a UISETP producer on B200 or GB202, a UISETP read by a vector guard (@UP0 MOV did not assemble [R0013]), the @!P0 form, BRX, JMP and EXIT consumers, divergent
  predicates, and guarded fp64, memory, MUFU or R2UR consumers.
- Whether the sm_103a streaming-target branch regime has the alignment structure that GB202 shows.
