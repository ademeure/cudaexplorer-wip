---
updated: 2026-12-17
---
# Known-wrong values

These values must not be reused. Each row names the wrong value so a reader can recognise it, says
in one clause why it is wrong, and gives the current value or rule with the deciding record. The
owner page has the full statement and its conditions.

XU is the MUFU pipe ([pipes-and-rates](pipes-and-rates.md)), and UTCBAR is the SASS instruction of
`tcgen05.commit` ([tcgen05-isa](tcgen05-isa.md)). A seed is the first MOV immediate of a chain, the
elect envelope is the ELECT-and-branch wrapper that ptxas puts round each MMA, and a yield-1 stream
is one with the no-yield bit set ([issue-and-stalls](issue-and-stalls.md)). The [README](README.md)
defines the other terms.

## Issue, stalls and scoreboards

Owned by [issue-and-stalls](issue-and-stalls.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| 48-op ownership quanta on B200 and B300, one warp owning the SMSP for 48 operations | B200 and B300 drain dense IADD3 warps singly and pair warps only in an FFMA stream, and B300 shows no quanta at any probed density, whether or not the warps carry a probe | no fixed quantum: traced warps alternate per op, and unprobed dense no-yield warps on one SMSP run one after another or nested; the 48-op turns are GB202's | [R0038, R0046, E0387, E0074] |
| the 32/lanes rule, cycles per op = 32 / lanes per SMSP, so 16 fp32 lanes give 2 cycles | on B300 FFMA issues at 1.000 cycles per op, DADD and DMUL at 19.000, and DFMA at 16.000 or 19.000 by its c operand, which no lane count fits | read each rate from [pipes-and-rates](pipes-and-rates.md) | [R0004, R0007] |
| MOV at 1 cycle per op from a cheap-move engine, or two MOVs per SMSP per cycle | B200 and B300 run MOV at the ALU rate, and on GB202 the two-per-SMSP reading did not survive placement verification, which put every warp on one SMSP | 2.000 cycles per op with the no-yield bit set on B200 and B300; on GB202 1.000, at most one MOV per SMSP per cycle, and a 4-cycle MOV.64 floor | [R0031, E0381, E0468, E0087, E0083] |
| a MOV-to-MOV dependency into a fresh destination costs 5 cycles | no penalty exists | 4 cycles | [R0033] |
| a 2-cycle gap after the seed is tolerated | a MOV-immediate result read at elapsed 2 is stale on B300, solo | pad the seed to 4 cycles | [R0033] |
| a MOV-immediate producer floor of 3 cycles | a solo consumer of a MOV-immediate result reads stale at spacings 1 to 3 | 4 cycles, monotone | [R0033] |
| an ISETP guard reads fresh at spacings 1 to 3 and stale at 4 to 12 | every spacing below 13 is stale | 13 cycles, monotone | [R0005] |
| an ISETP guard needs 17 or 21 cycles, and 13 is only a ptxas bound | 13 is the silicon edge | 13 cycles, stale at 12 | [R0005, E0592] |
| a conversion floor of 13 to 14 cycles | it came from ptxas spacings, which count elapsed cycles by another convention | 16 cycles to an IADD3 on B300, stale at 15, and 17 is not excluded because the first fresh cell adds a NOP [U: a review note in the B300 re-measurement] | [R0014] |
| the first XU use costs 55 extra cycles | there is no wake-up term | none, and the edge is 16 cycles | [R0003, E0592] |
| an XU spacing of 16 cycles is safe | it holds only solo with an empty XU queue | wait on the write scoreboard, because with XU work queued B300 reads stale through 24 cycles | [E0577] |
| a B300 L1 instruction cache of about 32 to 48 KB for warm code | warm 1-cycle streams already run at 1.15 to 1.20 cycles per op with a 32 KB body | a 24 KB loop body fits the L1 instruction cache and a 32 KB one misses, as on B200 | [R0051, E0634] |
| a same-pipe MUFU interlock | none exists, so a minimum-stall dependent chain applies only about half of its links | wait on the write scoreboard for every XU consumer, since a 16-cycle spacing holds only for one warp with an empty XU queue on B300 | [E0441, E0338, E0577] |
| DSETP latency 23 cycles | 23 was a loop period | 14 cycles to a guard on B200 and 51 on B300, and on B300 and GB202 the DSETP write scoreboard protects it, while on B200 it was not tested | [E0595, R0015, E0063] |
| a DSETP safe stall of 15 on B300 or 8 on B200 | both fail a toggling value probe | on B300 wait on the DSETP write scoreboard or allow 51 cycles, and on B200 allow 14 cycles, because its DSETP scoreboard was not tested | [R0015, E0595] |
| UMOV at 3.9 cycles per op at stall 1 | the cadence is 2.000 with the no-yield bit clear | 2.000 cycles per op with the bit clear and 1.000 with it set, on B300 | [R0013, R0031] |
| CS2R latency 24 to 26 cycles | that is the S2R floor | 4 cycles | [R0019, E0434] |
| stall 0 costs 36, 48 to 52 or 108 cycles | solo stall 0 costs 33 or 75, and the 52 to 55 came from a B300 run that also waited on an outstanding load | 33.000 cycles per op for NOP, MOV and IADD3 on B200 and B300 and for HMMA on B300 (B200 HMMA was not laddered), 34.000 on GB202, and 75.0 for fp64 on B300 | [R0010, R0008, E0597] |
| a yield-1 stream costs 3.5 cycles per instruction, plus a 15.6-cycle surcharge | a warm stream takes one issue slot per op | NOP 1.000 and IADD3 2.000 cycles per op, with no surcharge at stall 8 | [R0001, R0010] |
| .reuse halves FFMA cost | each extra read of a distinct same-bank source costs a cycle and each .reuse flag removes one, so the gain is not a fixed half | with the no-yield bit set, an FFMA with three distinct same-bank sources costs 3.000 cycles per op without .reuse and 1.000 with two .reuse flags, and one with two distinct same-bank sources costs 2.000 | [R0007] |
| an fp64 scoreboard chain at 38.75 cycles per link | a one-rung reading, since the 312 cycles at n = 8 are 44 x 8 - 40 | 44.000 cycles per link on B300, from the slope | [R0004] |
| fp64 back-pressure of 5.6x, about 218 cycles per op at 8 warps | the ladder measures other values | 3.45x (152 cycles per link) at 2 warps per SMSP and about 13x (543 to 610 cycles) at 8 warps per SMSP, with every value exact | [R0026] |
| on GB202 an STS, LDG, IADD3 or CS2R right after a BAR waits for the release at stall 1, and a MUFU.RCP or DFMA after `BAR.SYNC.DEFER_BLOCKING` waits from stall 4 | each issued before the release, so loads read stale words and stores landed early | on the Workstation Edition, in a 128-thread CTA, an STS or LDG needs the LDS edge, stall 6 with the no-yield bit clear or 5 with it set, after either BAR kind; IADD3 and CS2R issue early at stall 1, and after `BAR.SYNC.DEFER_BLOCKING` at every stall up to 10, while MUFU.RCP and DFMA wait after it from stall 6 with the bit clear or 5 with it set | [E0639, E0653] |

## Pipes, tensor cores and tcgen05

Owned by [pipes-and-rates](pipes-and-rates.md), [tensor-cores](tensor-cores.md) and
[tcgen05-isa](tcgen05-isa.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| HMMA interval 7.25 cycles | a one-rung reading of 16 ops | 8.000 cycles per warp-op on B300 and B200 | [R0008, E0534] |
| B200 IMMA.16816 at 7.62 cycles | a one-rung reading, (124 - 2)/16, while the record's own n16 and n32 rungs give a slope of 8.00 | 8.00 cycles per IMMA.16816.S8 on B200 | [E0034] |
| the tcgen05 TS refill loop loaded its weight tiles from L2, so no LDG prefetch is needed | the loop re-read a 16 KiB set that sits in L1, and its loads all wrote the same eight registers, so ptxas probably deleted most of them and the rates contain almost no weight loading | the rates hold only for an A operand already on chip, and one real 4 KiB load per tile caps them far lower ([ninja-tricks](ninja-tricks.md) trick 12) | [E0549, E0553] |
| GB202 HMMA 14.25 cycles | one rung, (116 - 2)/8 | 16.0 cycles | [E0604] |
| IMMA int8 at 65.3 cycles | a one-rung estimate, where the 3-rung ladder gives 65.0 exactly | 65.0 cycles per IMMA.16816.S8 on B300, 8.1x the fp16 interval | [R0023] |
| B300 at 0.25 warp-MMA per SM per cycle, or 0.466 to 0.475 HMMA.16816 per SM per cycle | 0.25 is the sm_120a rate, and 0.466 to 0.475 describe E0638's one-CTA loop, timed by its slowest warp, not the pipe | 0.5 per SM per cycle, which E0605's kernel sustains on all 148 SMs at 2 to 8 warps per SMSP, 0.4923 to 0.5006 by slope | [E0604, E0638, E0652] |
| GB202 fp16 at about 1037 TFLOP/s | 1037 is an FP8 figure | 467.8 TFLOP/s dense for f16 and bf16 and 935.6 for e4m3, at the sustained 2.43 GHz | [E0605] |
| three same-parity sources cost 1 extra cycle | each distinct source after the first in one bank costs a cycle, so three cost two extra, while a repeated register is read once | with the no-yield bit set, an FFMA with three distinct same-bank sources runs at 3.000 cycles per op against 1.000, and LOP3 and IMAD at 3.000 against 2.000 | [E0383] |
| GB202 rates of 1.016, 2.031 and 3.047 cycles per op | an old harness timed 65 loop laps where it counted 64, a 65/64 factor | 1.000, 2.000 and 3.000 cycles per op | [E0383, E0384, E0461-warpclock-lap-control] |
| the XU peaks at 0.55 MUFU per SM per cycle, a pair of warps on one SMSP finishing one op per 7.24 cycles | the two warps' timed windows did not fully overlap | 0.500 per SM per cycle, which MUFU.RCP sustains on B300 at 4 to 8 warps per SMSP, 0.4996 to 0.4999; a solo warp issues one op every 8.00 cycles, two warps on one SMSP split it at 15.98 and 15.82, and whether one warp per SMSP reaches the peak is on [pipes-and-rates](pipes-and-rates.md) | [R0003, R0011, R0045, R0047, E0652] |
| a tcgen05 floor of 46.08 cycles for the issuing thread | 46.08 is the elect envelope | dense SS costs max(F_M, (M + N)/4, N/2) cycles per MMA for cta_group::1 on B200, with F_M = 23 cycles at M64 and 39 at M128 | [E0591] |
| one tcgen05 MMA completes in 113 + N/2 cycles with a free commit | the constant depends on M, and the time includes the commit and the wait | one SS MMA completes 88 + N/2 cycles after the t0 clock read at M64 and 104 + N/2 at M128 for f16, bf16 and tf32, through commit and wait, in the instrument of [tensor-cores](tensor-cores.md) | [E0590, E0591] |
| an elected tcgen05 commit completes a count-32 mbarrier | each UTCBAR is one arrival, so an elected commit gives 1 and a whole-warp commit gives 32 | set the count to the number of lanes that execute the commit | [E0598] |
| a TMEM load costs about 145 cycles | issue to dependent issue is 11 cycles at the minimum | max(11, 10 + U/2) cycles, where U counts 32x32b column units | [E0590] |
| an invalid tcgen05 descriptor hangs, and idesc f16 M64 N8 hangs | every invalid field tested traps, and f16 M64 N8 runs at 23 cycles | an invalid idesc field traps 715, a misaligned TMEM lane or column traps 716, and a TMEM footprint past column 511 or a shared-memory start past the arena traps 700 | [E0590] |
| a fence orders a UTCCP copy before the D of a TS-form MMA | the race is ordered by lane, and a fence does not fix it | a commit plus an mbarrier wait orders it | [E0591] |
| tcgen05 overtakes HMMA at N of about 47 | the crossover is lower at both M64 and M128 | between N16 and N24, for bf16 SS on B200 with cta_group::1 | [E0590] |
| an R2UR needs 6 cycles before any UTC*MMA, and queued MMAs need a scoreboard wait to drain | the distance depends on the operand, and MMAs in flight change nothing | 7 cycles before `UTCQMMA` or `UTCOMMA.4X` for the B descriptor's high word on B200 and B300, idle or with one or two MMAs in flight, and 6 for the D accumulator's TMEM address on B200 with the pipe idle, after either R2UR form | [E0590, E0637, E0640] |
| tcgen05 on sm_120a is NOT-EVALUATED | ptxas rejects every tcgen05 instruction for sm_120a | INAPPLICABLE, because the part uses QMMA and OMMA | [U] |

## fp64

Owned by [pipes-and-rates](pipes-and-rates.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| a DADD round trip of 44 cycles is wrong, because DADD equals DMUL | the claim compared an immediate-form DADD (44) with a register-form DADD (48), and the operand form sets the edge and the round trip | on B300 an immediate DADD has edge 36 and round trip 44, register DADD and DMUL both have 40 and 48, and a register-c DFMA has (44, 46] and 54, all in cycles | [E0594, E0420] |
| an fp64 edge of 8 cycles for every consumer | the edge depends on the consumer and the chip | after a register DADD, B200 needs 8 cycles for fp64 and ALU consumers, 5 for F2F and F2I and 6 for STG.E.64 data, and B300 needs 40 for a DADD, 45 for an ALU read of the high word and 43 for the low word | [E0595] |
| padding fp64 consumers to 36 cycles is safe | it holds only with an empty fp64 queue | on B300 one fp64 op issued just ahead leaves the result stale at 50 cycles, and on GB202 at 8 warps without a scoreboard 0 of 256 threads are fresh at gaps up to 40 cycles and 160 of 256 at 96 | [R0048, E0091] |
| an fp64 safe stall of 3 cycles | it is too short, so the consumer reads a stale value | on B200 8 cycles for fp64 and ALU consumers, and on B300 a write-scoreboard wait | [E0594, E0595] |
| 16 fp64 lanes per SMSP | an inference, not a measurement | no lane count | [U] |

## Memory, L2 and DRAM

Owned by [memory-hierarchy](memory-hierarchy.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| LDS, LDC and LDG round trips of 20.38, 22.12 and 27.38 cycles | one-rung readings | 23, 25 and 31 cycles from the slope | [R0006] |
| LDS at 34 cycles and LDC at 41 | values from before the slope fits | LDS 23 cycles on B200 and B300 and 28 on GB202, and LDC 25 on B200 and B300 | [R0006, E0364] |
| a 32-way LDS conflict costs 82.25 cycles | the surcharge is 62.00, and 85 is the absolute cost with the 23-cycle base | 62.00 cycles of surcharge on B300 | [R0034] |
| a pointer chase of 187 cycles at 256 KB | a single-shot 24-step average with cold-miss constants folded in, not a slope | no curve from R0012: its B300 chases touch at most 48 lines whatever the footprint label, many of them the same from cell to cell, and the label mostly sets how much the init wrote, so its cells show where the init left those lines. Lines left in L1 read 39 cycles per step (the '64 KB' cell), the same lines after a 256 KB init read 84 (part L1, part L2), lines in L2 read 310 to 317 ('1 MB' to '32 MB'), and lines at 96 to 192 MB read 785 after a 256 MB init and 896 after a 512 MB init, where each step lands on a new 2 MiB page (R0012 labels it DRAM+TLB). For latency against footprint use the fixed-length chases in [memory-hierarchy](memory-hierarchy.md) | [R0012] |
| a same-line atomic fast path of 134.5 cycles | the two rungs ran on different physical pages | no fast path: a dependent same-line chain costs a median of about 302 cycles per link on B200 and about 310 on B300 with a near home, and 700 to 725 with a far one | [E0376] |
| an ATOMG round trip of 250 to 310 cycles as one number | the round trip depends on the line's home side and state | about 350 cycles per link on B300 for a freshly touched word at one uncontrolled placement, so state the home side with any atomic figure ([ordering-and-atomics](ordering-and-atomics.md)) | [R0025] |
| a B200 DRAM read ceiling of 7.0 TB/s, or 6.2 TB/s at 349 MB | whole-kernel figures for one shape and footprint | 7.33 to 7.38 TB/s with 256-bit loads in a 1 GiB stream, and quote the footprint with any whole-kernel figure | [E0348] |
| a summed TMA DRAM-to-shared rate of 7.5 to 7.8 TB/s as B200's chip ceiling | it adds per-SM rates over windows that do not all overlap | plain loads read 7.33 to 7.38 TB/s for a 1 GiB stream and TMA spans reach 7.41 TB/s. NCU counted 7.43 to 7.57 TB/s of DRAM reads, averaged over whole kernels, when 70 or 72 SMs of a 148-CTA grid ran `%globaltimer`-synchronised 2.5 ms bursts of 2D TMA loads beside an L2-resident LDG load; this is a lower bound on the burst rate, and it counts the lines L2 promotion fetched. On L2 reads a synchronised TMA rate sat 1.9 to 4.3 percent below a summed ceiling taken on another footprint ([tma](tma.md)) | [E0348, E0585, E0589, E0635] |
| an 8.2 to 8.5 TB/s DRAM read | the reads were L2-assisted | 7.33 to 7.38 TB/s on B200 with 256-bit loads in a 1 GiB stream | [E0348] |
| TMA and LDG.E.128 together reach 134 to 153 bytes per cycle into one SM, so they are separate ingest paths | E0585 timed each side over its own window, with the producers' nested inside the loads' (up to 2.66 times as long) in six of seven one-SM cells, which most likely explains the excess [U: inference] | while both run they share 124.5 to 126.2 bytes per cycle, in shares that roughly follow the bytes each keeps in flight (−15 to +50 %) | [E0620, E0585] |
| usable L2 of 84 MB or 63 MB | those are nominal fractions, not measurements | 126.5 MiB built. One partition's displacement edge reads 59.00 MiB on B200 and 58.75 MiB on B300, but the same instrument reads only 96.65 % of an H100's driver-stated L2, so the usable size is probably about 61 MiB per side and 122 MiB in total; carrying that factor over is an inference ([memory-hierarchy](memory-hierarchy.md#l2-capacity)) | [E0533] |
| a home law of 1 XOR bits 12, 13 and 21 | more bits take part, and the orientation is a page bit | the parity of bits 12, 13, 14, 15, 17, 18, 19 and 20, XOR a page bit that moves on reallocation | [E0525] |
| E0631's one-hop chains of GEMM, residual, RMSNorm and AllGather at M = 1 and M = 8 tokens, including the one-token result of its three-buffer ring | the record put the activations, padded to 128 rows, on operand A and the weights on operand B at N = 32, which wasted 4 times the output width and distorted both its shared-memory-only baseline and its one-token against eight-token comparison (E0631 erratum) | E0632's chains with the weights on M and the tokens on N: a two-hop design, a packed `REDG.E.ADD.64` reduction and then an AllGather in inline SASS, took 5.42 to 5.46 µs per layer at hidden size 4,096 on 64 SMs of die 0 with 1 token, quiet, and 10.61 to 10.68 µs with 8 tokens. Those chains read 8 KiB of weights kept in shared memory rather than streamed (E0632 erratum) | [E0631, E0632] |
| 16-byte `LDG.sys` reads over NVLink of 369 to 382 GB/s one way, or 310 to 311 GB/s from 70 SMs of die 0 to die 0 | the kernels used only 2 of each load's 4 words, so ptxas 13.5 split every 16-byte load into two 4-byte loads at offsets 0 and 12, which halved the measured rate (E0628 and E0629 errata) | 633 to 779 GB/s one way and 1,203 to 1,206 GB/s both ways for 16-byte `LDG.sys` loads whose 16 bytes are all used, or 710 to 763 GB/s one way for 32-byte `LDG.256` loads. Those loads wrote only 2 of their 8 registers (writeback mask 0x81), so that rate assumes the link still carried 32 bytes a load [U: inference] | [E0622, E0628, E0629] |
| 128 KiB of usable L1 on the RTX PRO 6000 | a one-thread `ld.global.ca` chase misses about a third of its hops at 128 KiB | above 112 and at most 120 KiB on the Workstation Edition under the default carveout, and (64, 128] KB on the Server Edition | [E0356, E0639, E0653] |
| a chip-wide L2-to-SM ceiling of about 20.4 TB/s on B200 | it is the rate of E0635's LDG load and of its mixed TMA and LDG loads, and TMA alone passed it in the same window | a TMA ring with 12 copies of 16 KiB in flight per SM moved 21.2 TB/s, 5.2 to 5.4 % more than E0635's LDG load of 8 warps per SM, with all 148 SMs reading L2-resident data on their own die, on one 70/78 B200 at an SM clock of about 1,964 MHz. In E0589, 32 warps of `LDG.E.128.STRONG.GPU` per SM read 1.1 to 1.2 % above that record's own ring of 8 TMA copies ([tma](tma.md)) | [E0635, E0649, E0589] |
| a 4 KB translation granule with a micro-TLB of 256 to 512 entries | E0342 chased one line per page through L1, so its curve followed the number of cache lines, which is L1 and L2 capacity, and an L1 hit does not wait for a translation | an L1 TLB of 16 entries of 16 MiB, an L2 TLB of 2,048 entries of 32 MiB that reaches 64 GiB, and a last level of 16,384 entries of 32 MiB per die on B200 and B300 or 4,096 on RTX PRO 6000 ([memory-hierarchy](memory-hierarchy.md#tlb)) | [E0342, E0466, E0656] |
| address translation is nearly free on the L2 path | no record had separated translation from the data caches | a miss in the L1 TLB that hits the L2 TLB adds 10 to 12 cycles, a miss there that hits the last level adds 104 to 132 more and a page walk about 450 to 840 more (B200, B300 and RTX PRO 6000), and whole-chip random loads on B200 run at 36.4 G loads/s over 64 GiB and 7.9 over 170 GiB | [E0656] |
| L1 hit latency rises with footprint, 34.0 + 0.0326 cycles per line | L1 is empty at every launch and E0340 timed 8,192 loads per launch, so the slope is the first lap's L2 hits divided by 8,192 | 32 cycles, flat from 1 to 192 KiB on B200 and B300 when L1 is warmed inside the launch | [E0340, E0656] |
| the cold 32 MiB granule is a property of buffers just uploaded from the host | the cost is a last-level TLB miss, a page walk | the first access to a 32 MiB region that is not in the die's last-level TLB pays it, once per die, and it returns with no host action once other traffic has evicted the entries, on B200, B300, RTX PRO 6000 and RTX 5070, while a buffer a kernel has just written does not pay ([tma](tma.md)) | [E0585, E0656] |

## Ordering and atomics

Owned by [ordering-and-atomics](ordering-and-atomics.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| dropping the acquire poll's `CCTL.IVALL` saves about 850 to 1,050 ns per B200 handoff | E0633's release/acquire figures include seven serialised payload loads, which cost 976 to 1,184 ns | in E0633's harness, with the eight payload loads issued together, a release/acquire 128-byte handoff took 672 to 768 ns p50 one way within a die and 1,232 to 1,280 ns across the dies, and a relaxed poll without `CCTL.IVALL` was within 32 ns of it | [E0633, E0641] |
| a same-die flag handoff of 128 to 144 ns p50 one way on B300 | not established, because its clock offset came from one calibration round and cannot be checked | two die-0 SMs that poll tightly have a half round trip of 302.1 to 338.6 ns at p50, and how it splits between the two directions is not established | [E0638, E0651] |
| REDG.64 is 19 to 25 % faster than ATOMG.64 in a quiet B200 reduce | E0636's rows differ by worker count and board, and a port on one board did not reproduce them | E0636's rows with their boards: 18.3 to 25.1 % less time at 148 workers, and at 70 workers 20.8 to 27.4 % on a 76/72 board but 0.6 to 8.4 % with ATOMG on a 70/78 board and REDG on a 74/74 one; a port on one 70/78 board, whose ATOMG took 12 to 17 % less time than E0636's, gave 5.1 to 7.0 % at 70 and 8.1 to 15.2 % at 148 | [E0636, E0648] |
| at 2 KB the multicast receivers land 22.5 to 27.5 cycles before the issuer, so the issuer's own arrival shows that the receivers' copies landed | that is a median lead on an idle B200, and single repetitions completed up to 21.5 cycles after the issuer, so relying on it is a race | no ordering between receivers and issuer holds at any size, so wait on the mbarrier the copy credits, which is each receiver's own with `.cta_group::1` and one per pair with `.cta_group::2` ([tma](tma.md)) | [E0583, E0585] |
| a lock-free CAS loop on one word is 679 times slower than the hardware atomic | the record divided by a rounded 0.001 | about 570 times on B300 (0.0012 against 0.679 whole-GPU operations per SM-clock cycle) and about 450 times on B200, at 2048 threads | [U: re-analysis of E0375] |

## Clocks, boards and topology

Owned by [clocks](clocks.md), [chips](chips.md) and [placement](placement.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| a flat 1965 MHz on B200 under every load | tensor loads run 6.2 to 6.3 percent below NVML | calibrate the clock at the load | [E0599] |
| tensor clocks of 1.843 GHz on B200 and 1.905 GHz on B300 for any tensor load | they were measured with uniform 1.0 operand fills | they hold for uniform fills only; a random-data bf16 GEMM burst drives B200 into its 1000 W cap, where probes read 1016 to 1368 MHz, so measure the clock inside your own kernel | [E0599, E0588, E0589] |
| TPC clock domains drift about 5000 ppm apart, and clock64 epochs follow smid mod 16 | the unit is the GPC, and the drift was never measured: the SMs of one GPC keep one rate to 0.8 to 1.4 ppm over 26 ms | one clock64 epoch per GPC (8 on B200 and B300, 12 on GB202), with at most 40 cycles of spread inside a GPC on B200 and 43 on B300, while the GPCs of one 2x B200 pair ran 2,171 to 4,542 ppm apart in rate | [E0412, E0608] |
| the L2 clock equals the SM clock | that holds only at B200 boost and in B200's mid-ramp states, and B300 runs its L2 on its own phase-locked loop (PLL) | on B300 at boost the L2 runs at 1972.5 MHz, 0.971 times the SM clock, and under a power cap the SM falls 42 to 47 percent while the L2 falls 20 to 22 percent | [E0546, E0588] |
| 74 of 148 SMs per die | the split varies by board | anything from 70/78 to 78/70 per board [U]. B200 boards have shown 70/78, 72/76, 74/74, 76/72 and 78/70, B300 runs have shown 76/72 and 70/78, and a 74/74 B300 rests on pre-reboot records and peer memory [U] | [E0540, E0550, R0043, E0636, E0638] |
| RTX PRO 6000 clocks of 3.09 and 1.59 GHz, a 1.792 TB/s memory pin, and DRAM at 85.8, 85.7 and 81.8 percent of it | those records ran on a local Workstation Edition box, not the Server Edition, and Workstation Edition values, such as those of E0639's DSMEM, SM-pair write and clock runs, carry that label | on the Server Edition a 1597.6 GB/s pin, a 1538 GB/s read (96.3 percent of the pin) and a sustained loaded SM clock of 2.43 GHz | [E0463, E0605, E0639] |
| a sustained full-chip FFMA clock of 2193 to 2223 MHz on the RTX PRO 6000 Workstation Edition, and DRAM at 1656 to 1682 GB/s for reads and writes alike | it is a value the clock passes several times in its first half second under the power cap, and one range misstates the reads | from about 0.5 s the clock holds 2.22 to 2.34 GHz, with medians of 2,295.6 and 2,292.7 MHz over the last 0.5 s of two 1 s runs, while nvidia-smi reports the software power cap; at 256 MiB, writes run at 1,684.8 to 1,715.5 GB/s and the third to fifth of five timed reads at 1,612.6 to 1,625.4 GB/s | [E0639, E0654] |
| the eight supplemental SMs cut the time of a persistent B200 GEMM larger than L2 by 10.5 to 11.2 percent | the gain came with the die-aware dual queues that both of E0636's winning modes used | on a 74/74 B200 the dual queues alone took 11.07 to 11.62 percent less time than one queue with the 140 base SMs, and the eight SMs then saved 0.69 to 1.09 percent as workers or 0.15 to 0.88 percent as L2 prefetch helpers, inside the 3 percent the run's rules count as about zero | [E0636, E0644] |

## Clusters and grid synchronisation

Owned by [clusters](clusters.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| `grid.sync()` at 3,240 cycles for 592 CTAs on B300 | the record's README table, which its raw log does not reproduce | 3083.0 cycles from the raw log `stdout_103a.log`, which also gives the other B300 cells | [E0417] |
| on B200 a dynamic cluster launch without `__cluster_dims__` traps TMA cluster copies with 700 | E0637 holds no probe for it, and its run script asks for clusters through KernelBox's plan `cluster` key, which forms no cluster | through KernelBox give a cluster kernel `__cluster_dims__`; `cuLaunchKernelEx` with a cluster dimension runs a kernel without it as a cluster | [E0637, E0583, E0643] |

## Legality

Owned by [legality](legality.md).

| wrong value | why it is wrong | use instead | tag |
|---|---|---|---|
| F2FP.F16.F32.PACK_AB is illegal on sm_103a | the verdict was taken on bytes the assembler no longer emits | it assembles with exact readback and runs twice on B300 | [R0032] |
| LEA.X with an immediate shift and PT is illegal on sm_103a | the verdict was taken on stale bytes | it assembles and runs twice on B300, and the register-shift form, never re-run, has no verdict | [R0032] |
| nvdisasm refuses FRND R24, UR77 on sm_103a | the refusal does not reproduce on CUDA 13.4 | it assembles with exact readback and runs twice on B300 | [R0032] |
| 13 of 13 graphics texts fault on sm_103a, and 100 % fault on five architectures | only ALD (715 on B300, twice) and ISBERD (the build matches an attested faulting word) were tested, IPA and OUT cannot be built, and no other architecture was re-tested | no graphics opcode is usable in a compute cubin, but the count cannot be re-checked ([legality](legality.md)) | [R0032] |
| stall 12 to 15 with the no-yield bit set is reserved for some opclasses | it is not opclass-scoped: no instruction encodes the bit with stall 0 or 12 to 15, and the assembler refuses them | with the reuse bits clear, stalls 1 to 11 with the bit set and 0 to 15 without | [R0032, E0582] |

## Not known

- Which other retired values circulate. Nothing indexes them, so this list is a floor.
- Whether the un-swept sm_103a legality texts hide more stale verdicts [E0324].
