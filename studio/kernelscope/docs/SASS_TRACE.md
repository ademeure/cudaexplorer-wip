# SASS trace: every destination write of every SASS instruction

`sass_trace` is a capture verb of the Execution pane's verb bar, at the top of Overview (beside `CUDA trace`, `ktime`
and `profile`). For a contiguous range of global warps (by default every warp of block 0, up to 8), or the warps of
one block (§9), the GPU records, in execution order, **what every SASS instruction wrote**: each destination register,
each written predicate and each uniform register, for all 32 lanes, with the executed-lane mask and the SASS row that
produced it. By default it also records what each memory row read before it ran, with each lane's address (§3b).
Every untraced warp runs the original code byte for byte. The result is the `sasstrace` tab of the Execution pane: a
table of records by lanes that joins the SASS pane by pc on hover.

The engine is `src/lineinfo_split/sasstrace/`: `driver` (the GPU-free build; start here), `model` (the vocabulary),
`slots` and `regs` (what each copied row records, and the registers the instrumentation owns), `liveness` (registers
live into row 0), `emit` (prologue, body and instrumented-copy rows), `refusals` (ktime refusals in SASS trace terms),
`memo` (the build memo), `runner` and `decode` (the GPU run, and ring bytes to records), and `page` (one page of
records). The serve side is `serve/sasstrace_ops.py` (`POST /api/sass_trace`, `POST /api/sass_trace_get`). The UI is
`webui/sasstrace.js` (the widget), `outputpane.js` (`showSassTrace`), `sassedit.js` (`runSassTrace`) and
`launchpane.js` (the verb). The command line is `lineinfo-split sass-trace`.

The older whole-kernel value trace is labelled **CUDA trace** everywhere a user reads it. Its ids (`trace@1`,
`/api/trace`, the verb id `trace`, the tab id `waveform`, `output.traceWarp`) are unchanged.

## 1. Two code paths in one function

```
[prologue]           inserted before origin row 0 (row 0 stays the branch target of loops)
[original body]      byte-identical rows, control words untouched (identity gate)
[instrumented copy]  appended after the last reachable row; every reachable row
                     copied with `.reuse` stripped, branch targets relabelled
                     inside the copy, a vote + record stores around each row
                     (a jump table's BRX becomes compare-and-branch rows)
```

**NOP pads in the copy.** The copy's rows are free rows of an exact
fill, and a record can read a result later than one row's stall can
wait: on sm_120a a copied `HMMA` is followed by the `MOV` that reads its
D, 28 cycles after issue. The fill then adds NOP rows before the read
(a known scheduler defect), and apply-project lists them in its
`sched-nop-pads@1` line. The build checks every listed row (an inserted
`NOP` after the prologue) and sets it aside in the copy's count, the
identity gate, the control-law gate and the pc map; a pad the line does
not list refuses. The build's warnings and `identity.nop_pads`
count them.

**The copy carries the compiler's bits.** The edit lane assembles the
copy from text, and two words nvdisasm prints as the same text can still
differ in bits it does not print. The live serve's schema tree
assembled `HMMA.16816.F32.BF16 R4, R20, R24, R4` with bits 40..47 and 81
set; the oracle and the identity gate saw the same text, and the B300
refused the kernel with CUDA 715 (`cal_mma_sync`; swapping
only those four words back made it run). So after the apply,
`driver.restore_copy_words` gives every copied row the ORIGINAL row's
instruction bits (0..104) under the scheduler's control word (105..127).
A row whose one field the copy changes takes only that field from the
assembler (`driver._FIELDS`, read off nvcc's words): BRA, CALL.REL,
RET.REL and WARPSYNC.COLLECTIVE keep the displacement `(target - pc -
16) / 4` split over bits 16..23 and 34..81, BSSY keeps it in 34..62,
`MOV` / `IMAD.MOV.U32` keep a 32-bit immediate (a baked return pc) in
32..63, and `LEPC` keeps `target - pc - 16` in bytes, signed, over bits
24..81. The field comes from the assembler only when that layout reads the
right value out of both words; otherwise the assembler's word stays and
a warning names the row. Every later gate reads the rewritten bytes. The
build record's `identity.copy_words` counts the rows (`restored`,
`restored_roots`, `kept`), and a warning names the forms the assembler
got wrong.

**Local subroutines.** ptxas's local-subroutine idiom (fp64 divide,
`div_u16`, the tcgen05 guardrail traps) is carried: `MOV Rn, <return pc>`,
sometimes many rows above the call, then `CALL.REL.NOINC <callee>` into
the function's own text; the callee returns with `RET.REL.NODEC Rm
<base>`, which adds its register to the function's first pc. The copy
carries a copy of the callee, re-bakes each copied return pc to the row
after the copied CALL (the program's `rebaked` map, and the build
requires the bake to name exactly the original's return point) and encodes each copied
`RET.REL`'s base from its new pc. In the original body two rows may
move a field and nothing else: a MOV that bakes a return point the edit
moved, and a `RET.REL` re-encoded from its new pc; the words gate
restores both and refuses anything else there (`sasstrace_identity_gate`,
"original body"). kernelbox's retarget verifies an inserted CALL's baked
return pc (a guarded bake only vouches for a CALL under the same guard)
and an inserted `RET.REL`'s base. Its reconvergence guard refuses a
copied row that takes a reconvergence, except where the copy as a whole
runs, reconverges and returns as the original does (kerneltools
`sassedit.edits._copy_reconvergence`; a jump table that the cubin's
EIATTR_INDIRECT_BRANCH_TARGETS record lists counts there as landing on its
listed rows, and the copy's compare-and-branch seam in its place may land
only on their copies). There it frees each
copied BSSY and BSYNC, each copied branch to itself, and ptxas's
collective around a shuffle: an unguarded `WARPSYNC.COLLECTIVE Rm, L`
whose label L is the row right after its `ENDCOLLECTIVE`, freed only with
that ENDCOLLECTIVE's copy, when no row between them may leave the
straight line and nothing lands inside. A copied RET may return through
ptxas's moved bake (`MOV Rr, Rb`, the zeroing of Rr+1, `RET Rr`). A
copied barrier `BREAK` transfers nothing and is carried as a plain row,
except between a copied CALL's bake and that CALL; any other copied
barrier or collective keeps its refusal. An `RPCMOV` is carried when the
function has no call, no return and no `LEPC`: then nothing can read the
return-PC register as a pc, and ptxas is using it as a spill slot (the
grid-sync prologue of a cooperative kernel parks R2 in `Rpc.LO`). In a function that has one of them, a
park (`RPCMOV.32 Rpc.LO, Rn`) is carried with its take-back
(`RPCMOV.32 Rm, Rpc.LO`) when the take is the first row below the park
that leaves the straight line, arms or waits at a barrier, or names a pc
or `Rpc`, and nothing lands after the park up to the take: every lane
that takes the value back parked it just above, and no call or return
touches the register between (ptxas reads the cluster size this way
beside local subroutines, `slots._rpc_spill_rows`). A function
with an `RTT` or an indirect branch proves no pair, and a `BPT.TRAP`
(`__trap()`) ends the kernel outside a debugger, so the pc it would
resume at is no path of the traced run. Any other `RPCMOV` there refuses,
names the row that calls, returns or takes a pc and why this one is not
a pair, and suggests more registers for ptxas.

**System calls: printf and assert.** nvcc turns a `printf` into a
call to `vprintf` and a failed `assert` into a call to `__assertfail`.
Both routines live outside the function; the driver supplies them when
it loads the module. On sm_100a and sm_103a a fully linked cubin keeps
each call's rows in one basic block, in this form (llm.c
`reduce_add_sum_kernel` in `train_gpt2`, rows 10..25):

```
MOV R14, 0x88
LDC.64 R14, c[0x4][R14]        the routine's address: a word of constant bank 4 that
                               .rela.nv.constant4 relocates (R_CUDA_64) to __assertfail
MOV R4, UR4 ...                the arguments, in R4..R15 (__assertfail: message R4:R5,
                               file R6:R7, line R8, function R10:R11, char size R12:R13;
                               vprintf: format R4:R5, argument buffer R6:R7 on the stack)
LEPC R20, 0x1a0                the return address: the row after the CALL
CALL.ABS.NOINC R14             its pc is on the function's EIATTR_SYSCALL_OFFSETS list
```

`.text` carries no relocation for it. The routine returns through
R20:R21 (an ABI function ptxas compiles ends in `RET.ABS.NODEC R20`).
`slots.syscall_sites` carries a call only in exactly this form:

- the CALL is an unguarded `CALL.ABS.NOINC Rn`;
- its pc is on EIATTR_SYSCALL_OFFSETS;
- an unguarded `LEPC R20` earlier in the same block names the row
  after the CALL;
- no row between the two writes R20 or R21;
- no other call shares that LEPC.

Control enters a block only at its first row, so every path to the CALL
passes its LEPC. The copy relabels that LEPC like a branch, to the copy
row right after the copied CALL: the return row's first copy row (its
vote when it records, where a branch to it lands too).
`emit._check_syscall_returns` checks the displacement, so the routine
returns into the copy. The copied CALL
goes on EIATTR_SYSCALL_OFFSETS (`attrs: SYSCALL`, the name kernelbox
uses for that list), as ptxas lists the original. The identity gate
compares an LEPC by the row it names, as it compares a branch. The words
gate takes only the LEPC's displacement from the assembler:
`target - pc - 16` in bytes, signed, over bits 24..81.

What the trace shows around a system call (the build's warning says it
too):

- **Nothing inside the routine.** It runs outside the function. What
  `printf` prints is the run's output, in the document as `stdout
  {base, traced}`.
- **The registers it may overwrite.** ptxas keeps values across the
  call only in R1, R2, R16..R19, R22 and up, and UR36..UR63. Under
  register pressure it fills exactly those and spills the rest. It
  never keeps a value in UR0..UR35 or in a predicate across a call.
  That comes from probe kernels and a sweep of llm.c kernels, read with
  regflow's liveness at each return row. Any other register, and every
  predicate, may hold what the routine left there, and no record shows
  it. The kit's registers come only from the kept ones (§4). The
  liveness at entry reads a call as reading R1, R4..R15, R20:R21 and
  its address pair. So an argument register the routine does not take
  (R9, R14, R15 for `__assertfail`) can appear in the build's "may be
  read before they are written" warning.
- **The return value.** vprintf returns in R4 (CUDA's `printf` returns
  the number of arguments it parsed). No row of the function writes R4
  there, so no record carries it; the first row that reads it shows it
  in its own result. A failed `assert` does not return: `__assertfail`
  stops the kernel with CUDA 710 (§6).
- **The rows after the call.** The routine returns into the copy, and
  the rows after the call are recorded as usual. The LEPC's own records
  (R20, R21) hold the copy's return address, not the original's, as a
  re-baked return pc does for a local subroutine.

A kernel can call a local subroutine and a system routine in the same
trace. For example, a division may call a helper before `printf` prints
the result. The planner follows the local helper and treats the system
call as returning to the next row. The editor checks the copied local
return address and the copied system call's own `LEPC` against their
originals. It refuses if it cannot prove either return.

`sasstrace_call` still names a guarded `CALL.ABS`, an immediate target,
a call missing from the syscall list or a different way of forming
the return address. A call through a function pointer
(`CALL.REL.NOINC Rn`) has no known target for the copy to follow.

An `-rdc` object forms these addresses with `32@lo`/`32@hi` `.text`
relocations, and is refused as `sasstrace_relocation`. A system call is
a CALL, so the scheduler's O6 tolerance for the compiler's own windows
does not apply to its program (§6), and some kernels that call
`__assertfail` are refused in their untouched body for that reason
(`sasstrace_sched_verify`), such as llm.c's `softmax_forward_kernel5`.
Built with `-DNDEBUG`, which removes the call, they pass every host-side
gate. The serve's safe nvcc flag policy refuses `-D`. There the source removes the call
itself: `#define NDEBUG` then `#include <cassert>` at its top. The
define alone works only when the source includes `<cassert>` or
`<assert.h>` after it: nvcc has already defined `assert` through the
headers it includes before the source. `attention_forward.cu` does, and
with `#define NDEBUG` as its first line its `softmax_forward_kernel5`
traced with its outputs equal to the base run's.

**Jump tables (BRX).** A `switch`, or an if/else-if chain of 4 or more
equality tests on one value, lowers to `LDC R4, c[0x2][Rn]` (a word of
`.nv.constant2.<fn>`) then `BRX R4 imm`, which goes to `pc + 16 + imm +
entry` (cudaparsers `jumptable.rs`). ptxas lists each BRX's targets in
the function's EIATTR_INDIRECT_BRANCH_TARGETS. The plan reads that
record as ktime does (`plan.cubin_indirect_targets`, then
`plan._brx_overlay` over regflow's `apply_brx_overlay`): the CFG of
record splits at every case head and carries the case edges, regflow's
liveness follows them, and a case head is a landing like any branch
target. The plan refuses only when the record is missing, malformed or
incomplete, or the indirect branch is a JMXU, JMX or JMP
(`sasstrace_cfg_unresolved`).

The copy cannot keep the BRX. Its copied `LDC` loads the same table word
as the original's, and one table lands only one of the two BRXs in its
own rows. cuda-edit also refuses a BRX with no record, and an inserted
row has none. So the copy redispatches the table
(`slots.jump_table_dispatch`, `emit._dispatch_rows`). The record proves
the loaded entry is one of `t_k - (pc + 16) - imm`, and distinct targets
have distinct entries. In place of the BRX, the copy compares the entry
with each case's (`ISETP.EQ.U32.AND Pn, PT, R4, <entry>, PT`, or
`UISETP` into a `UPn` for a `BRXU`) and branches to that case head's
first copy row. The last case is the branch left. The predicate is the
lowest one dead on every successor of the BRX (the case heads, and a
guarded BRX's fall-through). A BRXU's uniform predicate must also be one
no row of the function names (by name, or through the `UPR` bank operand
of `UR2UP`/`UP2UR`, whose mask names its UPs; any other `UPR` row names
all seven): the warp's lanes on every path share it, so
per-row liveness cannot prove a `UISETP` harmless to lanes that are
elsewhere. A guarded BRX first branches to the copy
of the row after it where its guard is false. A form the dispatch does
not reproduce refuses by name: a predicate operand, a uniform-predicate
guard, a `BRXU` on sm_75/sm_80, or no predicate free (every one live
after the BRX, or for a BRXU named by the function).

The original body keeps both its BRXs and its table: the prologue moves
every BRX and all its targets by the same amount, so cuda-edit leaves
`.nv.constant2` as it was and moves each record with its rows. The
identity gate proves it per BRX with ktime's check
(`verify.check_jump_tables`, `driver._jump_tables_gate`): each base BRX
is in the applied program by origin, its record names the same case
heads, its table is one run that lands on them, moved, and the copy adds
no BRX. The gate also requires the table bytes to be the base's, since
the copy's compares were written from them. The build record carries
`identity.jump_tables` (with the copy's dispatch per table), the plan
summary carries `jump_tables`, and a warning names the BRX rows.

The scheduler of record asks one thing differently here. An
unscoreboarded write in flight at a BRX (NVIDIA's `LDC R1,
c[0x0][0x37c]` on row 0) is harmless only if nothing it can reach reads
or rewrites R1. The copy copies that LDC and records R1, so a
whole-function reading refused every traced switch. The verifier now
asks only the full forward closure from the BRX's proven landings: its
fall-through, back edges, callees and their every return site, further
proven tables. A uniform write in flight still refuses wherever the
closure reaches an EXIT, which drains it on Blackwell.

The prologue computes the global warp index (the ktime `linear_tid_ops`
rows, launch shape baked in — a different launch refuses
`sasstrace_launch_mismatch`), loads the appended buffer parameter
(`LDCU.64`), reads the host-written 16-byte header `{magic, first_warp,
n_warps, log2_ring}` with one `LDG.E.128`, and branches (`BRA.U UP0`) to
the original row 0 when `warp - first >= n_warps`. The traced path sets
up its ring (`align_up(buf + header, ring) + idx * ring`, base and low
word in uniform registers, the counter at zero), writes the warp's
**status record** `{ring_lo, buf_lo, idx, tag}` so the decoder can prove
where the ring sits, computes `lane * 16` and branches to the copy.
Both branches issue after a pinned drain `NOP` (wait `0x3f`, stall 2):
the two paths start from an empty scoreboard, and a `BRA.U` may not
issue within two cycles of its uniform-predicate producer.

The edit rides the kernelbox recipe (`qrc-sass-recipe-v1`): the copy is
ONE `insert` op at the end of the function (`end: true`; its EXIT rows
carry `attrs: EXIT`), applied first so the prologue's branch has an
anchored target; then one `insert` op per control run of the prologue at
origin 0. The scheduler ladder is pinned to `minimal-pin`, `exact`,
`--oracle-gate`: the free rows get their stalls, barriers and waits
filled, the original rows keep their SET bits. `cuda-edit` appends the
parameter and raises `regcount`.

## 2. Storage

Per traced warp one **ring** of `ring_bytes` (a power of two, 8 KiB to
2 GiB), base aligned to its own size; the host over-allocates one ring
of slack. The whole buffer (header, per-warp status, `count + 1` rings)
must fit the result-leg readback budget (`readback_bytes` on the
request). A request that names no `readback_bytes` gets 128 MiB
(`model.READBACK_DEFAULT_BYTES`, or `KSCOPE_READBACK_TOTAL_BYTES` when that
is larger), because an eighth of KernelBox's 1 GiB return ceiling gives one
warp a 32 MiB ring of 65,536 vector records, which holds the 34,560 records
of a 256-iteration hand-written loop of 135 records an iteration (a
kernel of ten `ATOM.E.CAS` and their clock reads, with memory reads,
§3b), and eight warps 16,384 records each. The 128 MiB applies only where
KernelBox is known to return through a volume (its capabilities list
`run_cubin_return_volume` and `fetch_blob`, and it is not storeless), and
the capabilities are read first, because a cold cache does not know a
storeless server (a storeless worker refuses an inline
return past 50,331,648 B). A storeless or inline-only KernelBox, a serve
that keeps nothing remote (a person's own backend), one without volume
returns, or one whose capabilities cannot be read gets 16 MiB
(`model.INLINE_RETURN_BYTES`, the most one inline output carries), or
the server's budget (`abi.py:readback_total_bytes`, 64 MiB on a self-host box's storeless
KernelBox) when that is larger. At 16 MiB a loop's 8 warps get 1 MiB each, 2,047 records, in a 9.5 MB
buffer. The capture's Keep all offer asks for a ring that holds every record; on a storeless
worker it is held under what that worker advertises it returns an item (80 MiB). The size chip says how many of the shown
capture's records the next capture keeps when both have one `recording_key` (the same build,
launch, inputs, recorded rows and warps): "8 warps · next keeps 16,376 of 64,896 records". A server budget set past
KernelBox's 256 MiB blob cap (`kernelbox/_run_buffers.py`) is clamped to
the cap, since a volume return cannot pass it. The reply names the budget it ran
under (`readback_bytes`, with `readback_default: true` when the request
named none). Absent `ring_bytes`, the plan sizes the ring from the program
(`driver.runs_bound`, `driver.auto_ring`). When every edge of the reachable
CFG goes forward (no cycle is possible) and there is no CALL, return,
indirect branch or control flow the CFG left unresolved, each lane runs
each row at most once, and a warp runs it once for each group of lanes
that reaches it apart: a branch on a per-lane predicate may split every
group in two, so `k` of them allow at most `min(2^k, 32)` runs of a row.
Such a program gets a ring of 32 passes of the plan's records
(`model.LOOP_FREE_PASSES`), never fewer than that bound, plus keep
`first`'s counting slot, rounded up to a power of two of at least 16
slots (`ring_why: "32 passes"`). Where 32 passes would push the buffer
past the 16 MiB the worker returns inline (`model.INLINE_RETURN_BYTES`,
for many warps or many recorded rows), it takes the largest ring that
stays inline (`runner.inline_ring`), still never fewer passes than the
bound, and `ring_why` names the passes that ring holds (`"6 passes"`).
Anything else, or anything the plan
cannot prove, may loop, and gets 256 passes (`model.LOOP_PASSES`,
`ring_why: "256 passes"`). Neither is ever more than the largest ring
whose buffer fits the budget, which then says so (`ring_why: "the
budget's largest"`; a 32 MiB ring for one warp at 128 MiB, 2 MiB at
8 MiB). For example, `wrong_block` (35 records a
pass) gets a 1 MiB ring that keeps 2,047 records and a 2.2 MB buffer for
its one warp, a looping kernel traced with `sass_blocks` (42 records a
pass) an 8 MiB ring that keeps 16,383 records, and the whole of that
kernel (1,486 records a pass) the budget's largest.

**Why 32 and 256: what an unused ring costs.** Room a warp never fills is nearly free while the buffer comes back
inline, and costs seconds past that. On the GPU side, allocating and zeroing the buffer and copying it home stay
small at every size (tens to a few hundred milliseconds). What costs is the return path: a buffer past what the
worker returns inline is written to a volume blob, which takes 1 to 3 s of task-store commit, and the host pages it
home with `fetch_blob` at about 40 ms a MB. So the trace buffer's return asks the worker to deflate it first
(`mcp_exec.run_cubin_batch_mcp` `zlib_first`, `inline_up_to`). An unused 16 MiB buffer deflates to about 16 KB in a
few tens of milliseconds and comes back inline, and the volume is written only when the deflate does not fit or the
buffer passes the worker's 16 MiB trial cap (`kernelbox/_run_returns.py` `_INLINE_COMPRESS_TRY_BYTES`). One more cost
comes once per buffer shape: the host seeds the buffer with its header and zeros, a seed as large as the buffer,
which past 1 MiB is staged as a blob (`mcp_exec._staged_path`). The first capture of a shape pays a few seconds for
that, and later ones reuse the staged copy. A loop-free program at up to 32 passes stays in the inline range for
typical sizes, while 256 passes already puts a typical loop at or past 16 MiB, so more passes for loops would add
seconds to every capture. Reading back only each warp's written prefix is not possible through `run_cubin@1`: its
`count_prefixed` return trims one buffer by the one count at its offset 0, and a trace has a ring and a count per
warp. Nor can one dispatch measure several ring sizes, since the ring size is built into the instrumented cubin.

An explicit `ring_bytes` is the ring (`ring_why:
"asked"`). One whose buffer cannot fit is cut, before any build and `plan_only`
included, to the largest ring that does, and warps past what the smallest
ring holds are cut to the most that fit, from the first, in whole warpgroups
(`sasstrace/runner.py:fit_capture`). The reply's `readback_cut.words` says
which and what to change, for example "Traced 4 of 6 warps, the most whose
records fit the 8 MiB a run brings back, even at the fewest records per warp.
Choose fewer warps, or the warps you need, to trace all of them". Only a buffer that cannot hold one warp refuses
`sasstrace_no_budget`. The reply's `ring_bytes` and `buffer_bytes`
name the ring the plan or build chose, which is the buffer the run
allocates and reads back; `readback_bytes` stays the budget it had to fit.
Why the ring is that size is said once, in the plan's `ring` (`why`, the
words above, and `note`) and, for a run, the document's `ring` (it used to travel in three places). `note` is one plain
sentence the page shows as a bullet (`driver.ring_words`), such as "Each warp
keeps room for every recorded row to run 256 times, because row 93 (@P0 BRA
0x340) goes back to row 52, so rows may run again." The explicit keys mean what they meant:
`ring_bytes` sets the ring, `readback_bytes` the budget, `warps` the warps. A **slot** is 512 bytes = 32 lanes ×
16 bytes; lane `l` owns `slot + 16 l` and writes `{value, mask, id, cnt}`
with one `STG.E.128 [R.64]` whose address is a per-lane 64-bit register
pair (see §5 for why). The slot counter `cnt` counts records (32-bit; a
2^32 wrap is unreachable inside the 60 s watchdog, and the decoder still
flags `cnt >= 2^31` as `count_near_limit`); the slot address is
`base_lo + ((cnt & (slots-1)) << 9)` in three uniform rows (`UIADD3`,
`ULOP3.LUT`, `UIMAD`): a ring aligned to its size never crosses a 4 GiB
boundary, so the high word never changes and the ring can never
overflow — it rolls, and the decoder reports `lost = max(0, total - slots)`.

**keep: which records a full ring keeps.** `keep: "newest"` is the ring
above: it rolls over, so a long run keeps its last `slots` records.
`keep: "first"` stops a warp's ring when it is full: slot `min(cnt, S)`
with `S = slots - 1`, so the first `S` records stay and the ring's last
slot takes every later record, whose count says how many were dropped
(`lost = total - S`, and the page's `newest` names where the warp got
to). A warp that wrote exactly `slots` records dropped none, so its last
slot is shown as its last record and `lost` is 0. The minimum is four uniform rows and no predicate
(`USHF.R.U32.HI h = cnt >> log2(slots)`, `UIADD3 h + 0x7fffffff`, whose
sign bit is set exactly when `h` is not zero, `USHF.R.S32.HI m`, then
`ULOP3.LUT S & (cnt | m)`), right for every 32-bit count, and it borrows
the address register that the next row rewrites anyway. A checked capture
defaults to `first`, because a hand-written kernel's question is usually
about how it starts (its first loads, its first iteration), and a crash
capture to `newest`, because its question is what ran just before the
fault. The reply says which it took (`keep`, with `keep_default: true`
when the request named none), and the document's `ring` carries `keep`
and `kept_per_warp`. A stored capture from before `keep` existed reads as
`newest`. The `lost` advice under `first` sizes a ring one slot larger,
since the last slot only counts.

```
buffer = guard (64 KiB, zero) | header(64 B) | status records (16 B × n_warps) | slack | ring_0 | … | ring_{n-1}
```

**The guard.** The worker places a run's buffers next to each other, and
the trace buffer is the last argument, so a kernel that writes past the
end of one of its own buffers lands in it. `cal_mma_sync` does: its plan
sizes `tick` at 1024 words, and 148 CTAs write 8 words each, so CTAs
128..147 overwrote the header (the base runs never showed it). Nothing
of ours writes the first 64 KiB: the host seeds it zero, the header sits
after it, and the decoder reports whatever the kernel left there
(`guard {bytes, first, last, words}` in the document, and a warning)
while the trace decodes. A write that reaches the header is refused
(`sasstrace_decode`) with that reason. A document records
`ring.guard_bytes`; a capture from before the guard has none and reads
its header at offset 0 (`Layout.of_document`).

**Record id** = `row | reg << 20 | kind << 28` with `kind >= 1`
(`KIND_R=1, KIND_P=2, KIND_UR=3, KIND_UP=4, KIND_NOTE=5, KIND_AR=6`, and the
read kinds of §3b, `KIND_IN_R=7, KIND_IN_P=8, KIND_IN_UR=9`), so a real
record is never all-zero and an unwritten slot reads as empty. `row` is
the index among the original function's non-label rows; the document's
`rows[]` carries `{idx, pc, sass, line, slots}` and the UI joins the SASS
pane **by pc**, never by row number.

**Which build a trace measured.** The document,
the run row and the reply carry `cubin_sha256` (the sha256 of the gated
subject bytes the trace was built from, as a sassrun row records it) and
`measured_version_id` (the version whose frozen cubin has exactly that
hash, from the patch's alias; `null` when the alias names other bytes).
`version_id` keeps its meaning. An older trace that has neither
reads as before (`serve/run.measured_build`).

**A saved state's trace (look mode).** A request with
`version_id: v_…` traces that state's frozen cubin, never the working
copy's build, the way a ktime capture does (`serve/look_measure.py`). The
state may be the kernel's own or its reference twin's (`<name>__ref`).
The document, the run row and the reply name it (`version_id`,
`measured_version_id`, `cubin_sha256` of its frozen bytes, `measured_from:
"look"`, `stack_version: "frozen"`), and nothing of the working copy is
written: no patch is recorded for the instrumented cubin and no plan is
evaluated. The document's `rows[]` come from the frozen cubin, so the page
joins them to the state's own listing, which look mode shows. The launch
guards that read the working copy's source are skipped, so a fault shows
as the base run's. `patch_id`, `compare`, `ref` and a stale plan refuse
beside it, as for a run.

## 3. Slots: what a row records

`sass_rw.classify(text).writes` (sass-isa, through `inline_sass.regflow_edge`)
names the written units; widths count (`LDG.E.128 R4` = R4..R7 = four
slots, `IMAD.WIDE` = two).

| written unit | slot | value captured by |
|---|---|---|
| each 32-bit R | `R`, reg = index | `MOV Rq0, Rv` |
| each per-lane P | `P`, reg = index | `VOTE.ANY Rq0, PT, Pn` (the ballot; lane `l` reads bit `l`) — never `P2R`, whose mask-selected reads the classifier under-claims |
| each UR | `UR`, reg = index | `MOV Rq0, URv` |
| a UP write | `UP`, meta only | — |
| `unknown` rows, async destinations (HGMMA family, LDTM/LDTMU, UTC*) | `NOTE`, meta only, a note says why | — |
| each 32-bit R of an async row paired with its wait (§3a) | `AR`, reg = index, id row = the async row | `MOV Rq0, Rv` at the wait |
| each register the row reads, by the `reads` key (§3b) | `inR`, `inP`, `inUR`, reg = index | the same rows, BEFORE the row |
| stores, branches, BAR, NOP, EXIT, … | none they write (a store's reads, §3b) | — |

Per recorded row the copy holds: `VOTE.ANY Rq1, PT, <guard>` BEFORE
the row (a row may write its own guard; a `@UPx` row reaches the vote
through P0: `P2R Rq2, PR, RZ, 0x1`, `PLOP3.LUT P0, PT, PT, PT, UPx, …`,
`VOTE.ANY Rq1, PT, P0`, `R2P PR, Rq2, 0x1`), the row itself, then per
slot the value row, `MOV Rq2, <id>`, `MOV Rq3, URcnt`,
`IADD3 Rd, PT, PT, Rlane16, URaddr_lo, RZ`, `STG.E.128 [Rd.64], Rq`, and
the three counter rows. The mask stays in a vector register across the
row, each lane's own: a uniform register is the whole warp's, so on a
diverged warp another path's vote could overwrite a mask held there
before this path's record stores it, and the record would carry the
other path's lanes with nothing to show it (the
`ustgr` and dead profiles still vote into a uniform register). In this
(vector) profile a `mask` bit clear on a stored lane means the lane was
active but its guard was false: the slot
holds the register's unchanged value and the UI shows it dimmed. The
`ustgr` profile (§5) has one meta quad per warp, so there `stored` is the
mask: only lanes that executed the row show a word.

Optional request `range [lo, hi)` records only those rows (the volume
lever); `sasstrace_rows_cap` refuses past 2^20 rows. `ranges`, a list of
1 to 64 such `[lo, hi)` pairs sent instead of `range`, records the rows
inside any of them, so one capture can trace several blocks. The serve sorts and merges them and hands them to the plan as
`row_spans`, the same route as the `sass_blocks` rows below, so they change
only which rows are recorded. With `sass_blocks` as well, the rows both
name are recorded.

A long function, one of more rows than `LONG_FUNCTION_ROWS` (32,768,
`serve/long_function.py`), records only a section: a `range`, `ranges`
(counted in all), or the `sass_blocks` rows (§3c), the smaller count when
both are given, of at
most that many rows. Anything else refuses with `needs_section` before the
build. Neither key cuts the instrumented copy, which still carries every
reachable row, so the two count alike.

### 3a. Asynchronous destinations: the value as of the wait

A warpgroup MMA (`HGMMA`, `IGMMA`, `QGMMA`, `BGMMA`: the sm_90a schema's
four) and a tensor-memory load (`LDTM`; sm_100a/103a) write their registers
after the row has issued, so the row's own record is a note. The plan
(`slots.async_pairs`) pairs each such row with the wait after which its
registers hold their value and records them there: one `AR` record per
32-bit destination register, `row` = the async row, read at the wait. The
page shows it as `R24@wait` (it follows as `R24`) with the note "value as
of the wait at row N (async dest of row M), recorded after|before row N";
the row table's slot carries `wait`, `at` and `wait_pc`, and a row or pc
filter (`rows`, the tab's `row N`) finds the record at either row. A CSV
(the tab's export, `format: csv`) of a page that holds an AR record adds
a last `note` column with that note; a page without one keeps its
columns. The plan summary lists the pairs and the refusals under
`async_dests`. A `range` that holds the async row but not its wait still
records at the wait (the copy carries every reachable row); a chain's last
writer outside the range leaves its registers unrecorded, and the note
says so and where to end the range.

The wait must be on the straight line after the async row, in the same
block of the CFG of record: a block is entered only at its first row, so
every path that reaches the wait ran the async row first, in the same
iteration, and no branch sits between.

* **Warpgroup MMA.** The wait is the first `WARPGROUP.DEPBAR` after the
  row. It pairs only as the unguarded `WARPGROUP.DEPBAR.LE gsb0, 0x0`
  (`wgmma.wait_group 0`: no group left pending), with a `gsb0` row at or
  after the async row and before the wait (the row's group is
  committed). Later MMA rows of the chain may read and write the same
  accumulator; the value at the wait is the last writer's, recorded once
  per register as that row's, and the earlier rows' notes say so (a
  last writer that is itself refused leaves those registers unrecorded;
  a guarded chain MMA that may write them refuses the row). The
  records sit right after the wait's copy. tma_ring on sm_90a: the four
  `HGMMA.64x64x16.F32 R24` rows (98, 109, 120, 131; 131 carries `gsb0`)
  pair with `WARPGROUP.DEPBAR.LE gsb0, 0x0` at row 132 (pc 0x840): 32
  records R24..R55 as row 131's, after the copy of row 132. Every path
  from the wait must meet an unguarded `WARPGROUP.ARRIVE` (`wgmma.fence`)
  or an `EXIT` before a warpgroup MMA that touches a captured register
  (the walk follows the CFG of record, back edges included): PTX orders a
  register access before a later wgmma only through the fence, so where
  ptxas put none (a loop going from `wait_group 0` straight into the next
  accumulating wgmma) the row refuses. The copied `WARPGROUP.DEPBAR`
  names its stall alone, `max(2, the compiler's)`, in the recipe's per-row
  `controls` (`{"stall": N}`, `emit.WG_WAIT_STALL_FLOOR`, `Row.floor`): the
  waits and barriers stay the scheduler's, which may add a wait (the
  row's guard producer); ptxas never goes under 2 there
  (133 sm_90a functions, 2,221 wait rows; all 36 `.LE gsb0,
  0x0` rows followed by an accumulator read sit at 2), while the
  scheduler of record fills 1 (its tables lump `ARRIVE` in with `DEPBAR`).
  The control-law gate reads the stall back from the artifact and refuses
  `sasstrace_control_law` below the floor; it does not compare the waits.

  **Whole warpgroups.** Only the traced warps run the copy, so one warp of
  a warpgroup in the copy's `wgmma` beside three in the original's would
  break `.sync.aligned`. When a kernel uses a warpgroup MMA,
  `WARPGROUP` or `USETMAXREG`, the trace takes warps from each block in
  whole groups, `4k..min(4k+3, warps per block - 1)` by warp rank (a
  5-warp block has groups 0-3 and 4). No selection takes the whole groups
  that hold the default's warps (§9: every warp of block 0, up to 8, so
  warps 0..4 of a 5-warp block and 0..7 of a 12-warp one; the reply's
  `warps_note`, the CLI prints it). The tab sends
  no `warps` while First warp / Warps sit at 0 / 1, and the kernelbox
  verb's `warps=None` passes no `--warps`, so both reach this default; a range that
  splits a group refuses `sasstrace_selection` naming the aligned range
  in the caller's words (`warps {"first": F, "count": C}`, the CLI's
  `--warps F,C`), and the GPU run refuses it again whatever asked. This
  held before §3a too: the copy was already undefined there, only quieter.
  A tensor-memory load is per warp: any range.
* **Tensor-memory load.** `tcgen05.wait::ld` emits no row: the load arms
  a write scoreboard and the wait is the first later row whose control
  word waits it (or an unguarded `DEPBAR.LE SBn, 0x0` on it, which is the
  wait itself: records after it). A control-word wait holds that row's
  issue, so the records sit right BEFORE the row's copy, behind an
  unguarded vote. tma_ring on sm_100a: `LDTM.16dp256bit.x8 R4` at row 201
  arms SB0; row 203 waits SB3 (not it); the `STG.E.64 ... R4` at row 209
  waits SB0: 32 records R4..R35 before the copy of row 209.

The records read the destination with the ordinary slot rows (`MOV Rq0,
Rv` and the record store), with the trace's own registers and its own
ring, and the scheduler of record places them like every copied row: no
new register, barrier or path.

**What refuses** (the row keeps its note, `...; not captured: <why>`,
and the plan's warnings and `async_dests.refused` name it; no value is
guessed): `LDTMU` (in no arch's schema, and the scheduler of record has
no latency class for it); a guarded async row; a destination that is not a vector
register, or a write set `sass_rw` does not model; no wait in the row's
block (the wait is past a branch or in another loop iteration);
`WARPGROUP.DEPBAR.LE gsb0, k` with `k > 0` first (it may not cover the
row: a pipelined loop's wait for the previous iteration) or guarded, or in
a form the rule does not read; no `gsb0` commit between the row and the
wait; no fence after the wait (above); a load that arms no scoreboard or
whose control word is unknown; a row before the wait whose control word is
unknown; a counted `DEPBAR.LE SBn, k > 0`, a guarded `DEPBAR` or an unread
`DEPBAR` form on its scoreboard (`DEPBAR.LE SB1, 0x0, {0}` names SB0 in its
list) before the wait; any other row between the async row and its wait that reads or
writes one of its destinations, that `sass_rw` does not model, or that can
take lanes away (a guarded branch, `EXIT`, a call), or an unguarded jump
every lane takes (the wait is then past a join other paths can reach). A
UTC* row writes tensor memory, not registers: its note stays as it was.
The console of a build (`--build-only` too) and of `--plan` prints each
refused row and its reason, up to 8.

### 3b. Reads: what a row reads, before it runs

A destination write alone cannot show where a load read from or what a
store wrote: `LDG R4, [R4.64]` overwrites its own address, and a store
writes no register. So a recorded row also records the registers it READS,
taken BEFORE the row runs, as records of their own kinds: `inR` (a 32-bit
register), `inP` (a predicate's ballot) and `inUR` (a uniform register).
A reader can never take a value before a row for a value after it: the
page names a read `R4@before` and marks it `read: true`, while the row's
write of R4 after it reads `R4`.

The request key `reads` picks which (`sasstrace/slots.py read_slots`,
over the same `sass_rw.classify` the write sets come from):

| `reads` | what each recorded row records before it runs |
|---|---|
| `"memory"` (the default) | a memory row's R and UR reads: its address registers and its store or atomic data. A memory row is a load, store, atomic or reduction in any space, a shared-memory matrix move or mbarrier row (`SYNCS`), a store or reduction to another block's shared memory in the cluster (`STAS`, `REDAS`, which show their registers and no address), or a TMA or bulk-copy row (`slots.MEMORY_ROOTS`). The `desc[URx]` memory descriptor is left out: it is a constant, no part of the address. |
| `"all"` | every source R, P and UR of every recorded row |
| `"none"` | no read: the trace as it was before reads existed |

The row's guard predicate is never a read record, because the record's
mask is its value. An asynchronous row (a warpgroup MMA or a tensor-memory
load, §3a) records no read: a warpgroup MMA reads its accumulators while an
earlier one may still write them, so a read beside it would race. A jump
table's BRX records none either, since the copy replaces it (§1).

**Where they go.** In the copy, a row's vote comes first (it reads the
row's own guard, and every path into the row lands on it), then the read
records, then the row, then its write records, which reuse the same vote.
The read records are ordinary records: the same value rows, the same
store and the same ring, so they take no register and the declared count
does not change (§4). They cost ring space and copy rows: the plan's
`reads.records` and `slots.by_kind` count them, and `plan_only` reports
the cost (§7).

**Addresses.** For a memory row whose address operand has one of the exact
forms, the host computes each lane's effective address from one execution's
read records (`page.py lane_address`), and the page row of the address's
first register carries it:

| form | space | address |
|---|---|---|
| `[Rn.64+imm]`, also behind `desc[URx]` | global (LDG, STG, ATOMG, REDG), generic (LD, ST, ATOM, RED) | the pair `Rn+1:Rn` plus the immediate, mod 2^64 |
| `[Rn+imm]` that the schema reads as the pair `Rn+1:Rn` (`ATOM.E.CAS ... [R30]` on sm_103a prints no `.64`) | global, generic | as above; admitted only when the opcode carries `.E` (the 64-bit address), the row's read records hold `Rn` and `Rn+1`, `n` is even, the text names `Rn` once, and no register outside the brackets can span `Rn+1` (each taken as up to eight registers wide), since `STG.128 [R2], R0` reads R3 as store data (`slots._implicit_pair`) |
| `[Rn.U32+URm+imm]`, Rn may be RZ, on sm_90a, sm_100a, sm_103a and sm_120a (`slots.UNIFORM_BASE_ARCHES`) | global, generic | the uniform pair `URm+1:URm` plus `Rn` zero-extended plus the immediate, mod 2^64. The trace's own prologue reads its header this way on those arches (`LDG.E.128 [R4.U32+UR2]`), and every trace on their GPUs read it right; ptxas spells rmsnorm_cluster's generic load of a `mapa` address `LD.E [RZ.U32+UR4]`. On sm_80/86/87/89 that UR is the memory descriptor (§4), so there the form has no address. Without `.U32`, `[Rn+URm]` and a bare `[URm]` in these spaces were never seen and stay no address |
| `[Rn+URm+imm]`, any term absent, RZ and URZ reading zero | shared (LDS, STS, ATOMS, LDSM, STSM, SYNCS), local (LDL, STL) | `Rn + URm + imm`, mod 2^32; LDSM and STSM take one address from each of 8 lanes a matrix, so `.x1` gives addresses for lanes 0-7 only, `.2` for 0-15, `.4` for all 32 (the form's `lanes`) |
| `LDGSTS [Rd+URm+imm], [Rs.64+imm]` | shared destination (written), global source (read) | each operand as its row above; the source is the form's `more`. A trailing predicate (`..., !P0`) decides per lane whether the source is read (true, with its `!`) or zeros are written (false). That was seen on an RTX PRO 6000 (sm_120a, `slots.LDGSTS_PRED_ARCHES`): conv1d_cp_async reads x row max(t, 0) with src-size `t >= 0 ? 16 : 0`, every lane whose predicate was false named row 0, and 640 lane executions whose predicate was true named the rows past it. So on sm_120a the source has an address on the lanes whose predicate is true, when the predicate is recorded (`reads: "all"`; under `"memory"` the row's note says so); on other arches only the destination has one. `PT` always reads, `!PT` never does |
| `UBLKCP.S.G [URs], [URg], n`, `UBLKCP.G.S [URg], [URs], n`, `UBLKRED.G.S.<op> [URg], [URs], n`, `UBLKPF.L2 [URg], n` | the destination first as `.S.G` or `.G.S` names it, as PTX's `cp.async.bulk` orders its operands (destination, source, size); a global operand is the pair `URg+1:URg`, a shared one the word `URs`. Seen on an RTX PRO 6000 (sm_120a, 2026-12-08): kv_scores_bulk's `UBLKCP.S.G` named shared 0x400 and 0x2400, where its LDS rows then read, and global addresses inside its K buffer; splitk_bulk's `UBLKRED.G.S` named its y buffer's base and the shared bytes its STS rows wrote | each operand's address, with the byte count `n` (a UR or an immediate) as the form's `size`; a bulk copy writes its destination and reads its source, a bulk reduction reads and writes its global bytes, and `UBLKPF.L2` only prefetches. Other directions and operand forms were never seen and stay no address |

Each form says how the row touches its bytes (`access`: `read`, `write`, `read-write` for an atomic, a
reduction and an mbarrier row, or `prefetch`), so an address map keeps reads and writes apart. A row with two
addresses gives each on the record of its own first register.

**On the page** (`webui/sasstrace.js`), a read record is named by its register and tagged `read`, typed by
its register's last loaded write (a guess, `?`, since an unrecorded row may write in between). The record
that carries `addr` is one row tagged `address` whose lanes show each lane's whole address, and the record of
the address's high word folds into it (`rowsOf` marks it `addrHalf`); the count line counts it as shown. An
`addr` with `pair: false` (a `[Rn.U32+URm]` address, whose first record is the 32-bit `Rn`) folds nothing.
Under `keep: "first"` the pane says how many later records were dropped, not overwritten. The tab's size
chip asks `plan_only` with the body a press sends and shows `plan.cost` in words; the settings dialog's
SASS trace rows set `reads`, `keep`, `sass_blocks`, the warps (`auto`: the serve's default) and the records
per warp.

Every other form shows its registers and no address, never a guess: a
scaled index, a global address that is no pair, a shared address read as a
pair, a form above whose registers no read record holds, and a TMA row's
descriptor (whose bytes §3d names from its tensor map instead). The
document's row table says which
(`rows[].address`, the recipe with any second address in `more`, or `rows[].address_note`, why not; a row
with two addresses can carry both when only one has its registers). One
execution's read records are the run of records with consecutive counts,
the row's own and in its read order, so two executions of a store back to
back each use their own registers. A lane that did not run the row (its
mask bit clear) has no address. Addresses are hex strings, because 64 bits
do not survive a JSON number.

**The dead profile.** A dead-profile record writes through registers dead
at its place (§5), and that profile plans no place before a row, where the
row's own sources are live. So a dead-profile build falls back to `reads:
"none"`: the plan's `reads` says `mode: "none"` and `why`, and its warnings
say `reads 'memory' fell back to 'none'`. The vector and ustgr profiles
record reads in their own kit, with no register to spare needed.

### 3c. The rows of the `__sass__` blocks only

`sass_blocks: true` records only the rows of the kernel's `__sass__`
blocks, and `sass_blocks: [0, 2]` only those blocks' rows (the inline SASS
manifest's block numbers, from 0); every other row runs uninstrumented, so
the trace and its ring hold just the hand-written rows. A block's rows are
exactly the rows the inline-SASS apply wrote for it
(`serve/sasstrace_blocks.py`): the apply's bind report lists each
instance's rows in order, each with its opcode and, for an authored row,
its source line. That line is in the marked file, and the apply tagged
the row with the first line the artifact's line map gives it in the split
(compiled) file, so the match looks for that line
(`inline_sass_ops.split_line_translation_of`). The traced
cubin must hold each instance as one run
of exactly those rows, where a NOP between two of them is the scheduler's
pad and joins the run. Line numbers alone are not trusted, because a row
written on a brace's line would be left out and a compiler feeder (an
`LDC`, an `LDCU`) carrying a line inside the braces would be taken in. A block whose instances cannot all be found that way,
exactly once each, is listed with its reason and not recorded, never
recorded in pieces: an edit on top of the apply that changed the block's
rows, two runs for one instance, or an older apply whose report lists no
rows. Unlike a ktime span, a
block on row 0 is recorded, and so is every instance of a block in an
unrolled loop, because a trace has no entry stamp and no cap on spans. The
rows reach the plan as `row_spans` (`driver.plan_instrumentation`), beside
`range`: a row is recorded when it lies in both. With `ranges` (§3), the
serve passes the rows the ranges and the blocks share.

The reply and the document carry `sass_blocks`, one entry per asked block:
`{block, label, lines, rows: [[lo, hi), ...]}`, or `{block, label, lines?,
why}` when it was not recorded. Refusals name their reason, with code
`sass_blocks_unavailable` (a malformed value is `bad_sass_blocks`): a kernel
whose artifact holds no `__sass__` block; the original cubin or an edit of
it, the marker twin, whose rows at a block's lines are the marker loop
standing in for the block; a block id the kernel does not have; an apply
that bound no block in this function; a line table whose rows are not
numbered like the trace's; and a request where no asked block can be
recorded, which lists every block's reason. Once the plan knows its
records, a block none of whose rows writes one (a store records only what
it reads, and a branch or barrier nothing, so a block of stores with
`reads: "none"`) is listed with that reason in place of its rows, since
the trace holds nothing of it. From a terminal,
`--sass-blocks REPORT.json[:IDS]` reads the same instances from the
`lineinfo-split inline-sass --json` report written beside the traced cubin
(its `sha_b` must be the cubin's sha256, or it refuses), with the blocks
the report bound in `--kernel` by default.

### 3d. TMA rows: the tensor map and the bytes it moved

A TMA row (`UTMALDG`, `UTMASTG`, `UTMAREDG`, `UTMAPF`) names no address: it
reads a 128-byte tensor map (a `CUtensorMap`) at the generic address in a
uniform register pair, and coordinates from uniform registers. With reads on
(§3b), its read records already hold the map's address pair and the
coordinates. The trace also records the map itself, so the page can show
the map's fields and the exact global bytes each execution moved.

**The layout.** Nothing about the map's bit layout is assumed. A probe
learned it on silicon per arch, in three ways. The GPU's driver
encodes known maps. The device's `tensormap.replace` writes each field
value, including the ones no encoder offers. TMA copies through decoded
maps are then checked byte for byte. Its output,
`src/lineinfo_split/tensormap_layout.json`, is the only source of bit
positions and codes for `sasstrace/tensormap.py`. It also keeps a few of
each run's maps and copies, which the tests decode. The layout of
sm_90a (H100), sm_100a (B200), sm_103a (B300) and sm_120a (RTX PRO 6000)
was the same, apart from two differences: sm_90a has no swizzle-atomicity
field and only element types 0 to 12, and sm_103a has a fifth swizzle mode.
Every decodable load, store and reduction those runs made (29 per arch)
moved exactly the bytes the decoder names. Their 3 prefetches per arch are
not counted, because a prefetch's bytes go only to L2, where no run can read
them back. A field a run did not learn reads null (the decoder leaves it out
rather than guess).

**The forms** (`slots.tma_form`, from sm_90a, sm_100a, sm_103a and sm_120a
builds). `ROOT.nD [URa], [URm]` reads the map at `URm+1:URm`. A load's
coordinates are `URa+2` on (after the shared tile and the mbarrier), a
store's or reduction's `URa+1` on, and a prefetch's `URa` on. Some parts of
a row change where the tile lands but not which global bytes are read or
written, so they are taken as they are:

- a trailing `desc[URx]`, which is an L2 cache hint;
- `.MULTICAST` with its trailing block-mask UR;
- `.2CTA`;
- a reduction's operation.

`.IM2COL` reads the map but leaves the pixel box undecoded, because no
encoder the probe can reach builds an im2col map. Any other modifier or
operand (`.TENSOR_GADDR`, for example) is a form never checked, so the row
says so and its map is not read.

**The record** (`emit._map_rows`, kind `map`, before the row like a read). A
TMA row is often run by one lane, so every lane that runs the row writes the
whole record at the slot base. Quad l holds `{map word l, mask, id, cnt}`
for the 15 words that hold a field (bits 0 to 479 on every arch so far,
`tensormap.words_read`). Both decoders therefore read it as an ordinary
vector record. Each word takes six rows, because the quad's top pair carries
the map's address for the load and then the id and count for the store: the
kit has no other free R pair. The loads name the kernel's own memory
descriptor, as ptxas spells a generic load (`LD.E R, desc[URd][R.64+4l]`).
The record loads the descriptor into the kit's address pair, which is free
there, because the slot base has been copied to an R first and the counter
rows rewrite it. A fixed-latency ULDC (sm_90a) holds by its stall, as the
prologue's does. Each load reads its address at least
`emit.MAP_ADDR_STALL` (8) cycles after the MOV of the address's high half,
a stall floor the scheduler adds its waits to. The copy is filled in exact
mode, and on sm_90a exact's own floor gave that window 4 cycles (6 for the
low half), below the nvidia_mimicry floor its audit checks
(`sched-audit@1`). There the load read the high
half stale, which still held the previous record's count, and an H100
faulted with CUDA_ERROR_ILLEGAL_ADDRESS. Not one of the record's quads
landed, so the warp stopped at its first load. With the floor, the audit
finds no window of the record: tma_ring on sm_90a has 94 findings with or
without map records, against 574 without the floor (2 for each of its 240
record loads). The address cannot come from the map's uniform registers
instead, because the control-law gate keeps the copy's memory rows on R
addresses (§5, "Why no memory row of the copy reads a uniform register"). The slot is the kernel's own
(`ktime.driver.kernel_desc_bank`), else 0x358 on sm_100a, sm_103a and
sm_120a and 0x208 on sm_90a. If neither is known, the row's `tma_note` says
so. A TMA row costs about 95 copy rows and one ring slot.

**Where maps are read** (`driver.MAP_RECORD_CHECKED`): only on an arch where
a traced run carried map records and decoded every copy exactly.
tma_ring's 16 loads decoded the same fields, coordinates and
bytes on an RTX PRO 6000 (sm_120a), an H100 (sm_90a), a B200 (sm_100a) and
a B300 (sm_103a). The last three ran in one dispatch per GPU with the
lane's param_read probe (a prefetch over a `__grid_constant__` map). In the
same H100 dispatch the probe without the stall floor faulted while the base
kernel ran clean beside it, and the B200 and B300 ran it either way, as
their audits had predicted. On an arch whose layout is learned later, each
TMA row says in its `tma_note` why its map is not read, and the trace runs
as it did before. Only the vector profile records a map, and only for an unguarded row:
a false guard may leave no address in the map register, and the record's
loads run on every lane that reaches the row. Every other TMA row carries a
`tma_note` in the document's row table that says why (§7).

**On the page** (`page.tma_moved`), the map record of one execution (§3b's
grouping) is joined with its coordinate records and carries `tma`:

- `op` and `coords`, the coordinates as signed 32-bit values;
- `fields`: address, rank, dims, strides (bytes), box, element strides,
  dtype, element bytes, interleave, swizzle, swizzle atomicity, L2
  promotion and fill;
- `bytes` (in-bounds bytes), `elements` (the box), `outside` (elements past
  the tensor), `ranges_total`, and the first 16 `ranges` as `[lo, hi)` hex
  strings. Ranges are listed for up to 65,536 rows of dim 0, and `listed`
  says when the list stops;
- `pattern`, which names every in-bounds byte however large the box:
  `{start, run, steps: [[count, step], ...]}` covers
  `start + sum(k_i * step_i) + t` for each `k_i` below `count_i` and `t`
  below `run`. Dim 0's in-bounds elements make the run, and each higher dim
  gives one step. A copy with nothing in bounds has none.

The tab shows `op`, `bytes` and `ranges_total` on the map record's row, and
the rest in its tip. Its CSV export puts the tip in a `tma` column, and its
JSON export keeps `tma` whole. Both leave out the record's lane values,
which are the map's words.

A load reads only in-bounds elements (the rest are filled), a store or a
reduction writes only in-bounds elements, and a prefetch brings in-bounds
bytes into L2. Past dim 0, the element `j` of dim `i` sits at
`coords[i] + j * element_strides[i]` for `j` below
`ceil(box[i] / element_strides[i])`, as silicon showed. Some copies keep
their fields but say in a few words, under `why`, that their bytes are not
named:

- a sub-byte element type or an interleaved map;
- an element stride other than 1 on dim 0, which moved contiguous
  elements on RTX PRO 6000 and B200 and hung on H100 and B300;
- a dim-0 start off a 16-byte boundary, or a store or reduction that starts
  before the tensor, both of which faulted on every GPU tried.

### 3e. The address map: every byte the whole grid read or wrote

`lineinfo-split sass-trace --address-map` (`sasstrace/addrmap.py`) answers
a different question from a trace: which bytes of the run's buffers, and of
a block's shared memory, the whole grid read and which it wrote, from one
dispatch. It is off by default. It records nothing per execution, so it
costs no ring: every warp of the grid runs the copy, and the read-back holds
the map instead of rings. It is built for sm_90a, sm_100a, sm_103a and
sm_120a, where the probes' global ops take a plain address pair and the
kernel's own memory descriptor.

**What the probes do.** Before each memory row whose address form is exact
(§3b), every lane that runs the row forms its address from the row's own
source registers. A global address is tested against each buffer, by the
pointer the kernel reads at the buffer's own parameter offset, and the bits
of the bytes the lane touches are set in that buffer's read or write bitmap
(an atomic sets both). The bits are set by test-then-set: a load of the
bitmap word, then `REDG.E.OR` only where a bit is missing, so a hot word
costs a load rather than an atomic once its bits are set. A shared address
sets bits in one shared bitmap by its offset in the block's window, which
is the same for every block (the first 0x400 bytes are the reserved window
that sm_90 and later keep). An address in no buffer, or past the shared
window, goes to a list of `{address, row, bytes, access}` entries. The list
keeps its first 4,096 entries and counts every one. The probe saves the
predicates it borrows with `P2R` and restores them with `R2P`, and it
follows the row's guard, an `LDGSTS` source's predicate (read when true,
§3b) and an `LDSM`'s address lanes.

**TMA copies.** An unguarded `UTMALDG`, `UTMASTG` or `UTMAREDG` gets a
probe on the lowest lane of the warp that runs it, once per copy. It takes
the next TMA entry and writes the row, the op and rank, the map's address,
the shared tile's address, the coordinates and the map's leading words
(§3d). The prologue writes each buffer's pointer to the region, so the host
decodes each entry's map (`tensormap.decode`), expands the copy into the
global bytes it moves (`tensormap.moved`), and sets them in the buffer they
fall in. The shared tile, `elements x element bytes` from the tile's address,
is set in shared's bitmap: a load writes it, and a store or a reduction
reads it. The map keeps 8,192 TMA entries and counts every copy, so the
document names the copies past the cap. A copy's global bytes in no buffer
(a buffer the kernel reaches only through a tensor map, say) join the list
under its same cap, and `list.count` counts them. The host walks at most
1,048,576 rows of dim 0 over all the copies it expands
(`tensormap.ROWS_EXAMINED`, the 8,192 entries at 128 rows each), and one
copy of more than 65,536 rows is not walked. A copy whose map or bytes
cannot be decoded, or that comes past those bounds, is named under
`tma.not_expanded` with its reason, never guessed.
A guarded TMA row, a prefetch (which touches none of the kernel's own
bytes) and an im2col copy are not mapped, and each says why.

**Granularity.** Each buffer's bitmaps take one bit per `k` bytes, and
`k = 2^log2k` is the finest that fits the read-back budget after the guard,
the header and a status record per warp (`choose_log2k`). A bit is set when
any of its bytes is touched, so a range is exact to `k` bytes, and the
document, the CLI and the plan's warnings name `k` whenever it is above 1.
Shared memory always takes a bit per byte. A map that does not fit even at
a bit per 64 KiB refuses (`sasstrace_no_budget`).

**What is not mapped**, each row named in `rows.unmapped` with its reason:
local memory (each thread's own stack), a bulk copy (`UBLKCP`, whose size
the map does not follow yet), a row whose bytes per lane are unknown (a
mixed width), a prefetch, and every row whose address form is not exact
(§3b). A buffer the map follows is a plain `buffer` argument with its own
pointer parameter; a packed, placed or hidden buffer is named in the notes,
and its accesses are listed. The map's room is the read-back budget the run
is checked against: the request's `readback_bytes` held under what an
inline-only KernelBox returns, or the budget in effect when it names none.

**The region**, at `Layout.addrmap_off` between the header and the status
records: a 16-byte head `{list count, TMA count, 0, 0}`, each buffer's
pointer, the list's 16-byte entries `{addr_lo, addr_hi, row, info}`, the TMA
entries (128 bytes each: row, info, map address, shared address and five
coordinates from 0, the map's words from 0x40), then each buffer's read and
write bitmaps and shared's two. A warp's status record says it entered the
copy, and a run whose count of entered warps differs from the grid's
refuses.

**The document's `addrmap`**: `k`, `warps {entered, of}`, each buffer's
`read` and `write` as `{bytes, ranges_total, ranges}` (the first 4,096
`[lo, hi)` ranges as hex offsets from the buffer's start), `shared` the
same, `list {count, kept, cap, entries}`, `tma {count, kept, cap, expanded,
not_expanded}`, and `rows {probed, probes, unmapped}`. The CLI writes the
same map as `<kernel>.sasstrace.addrmap.csv` (`addrmap.to_csv`), reads and
writes apart: for each buffer and access a `unique` line (the distinct bytes
touched) and a `range` line for each kept merged range, a `listed` line for
each listed access, and a `#` line for a granularity above a byte, for each
row not mapped and wherever the document kept fewer than the run had (ranges,
list entries or TMA copies). A buffer's name is quoted where it holds a comma,
a quote or a line break, and led by `'` where a spreadsheet would read it as
a formula.

**The scan** (`addrmap.scan_bitmap`) reads each bitmap as a view of the
read-back, 64-bit words a 1 MiB chunk at a time, with numpy. Popcounts count
every run and every covered byte, and bits are visited one by one only for
the ranges the document keeps. A 128 MiB bitmap scans in about 0.4 s at
worst (every other bit set, 536,870,912 runs) and holds at most 9 MiB beyond
the read-back. A TMA copy's bytes join the scan as extra bit
ranges, so no bitmap is copied. A trace without `--address-map` runs none of this.

The serve's `sass_trace` takes `address_map: true` alone: a request that
also names warps, rows, a ring, `keep`, `reads`, `profile` or crash mode
refuses by name, because the map has nothing for them to pick, and
`sass-trace --address-map` refuses the same flags (`--warps`, `--cta`,
`--range`, `--sass-blocks`, `--ring-bytes`, `--keep`, `--reads`,
`--profile`, `--capture-mode crash`).
`sass_trace_get {run_id, export: "map"}` returns the stored map's CSV, the
same text as the CLI's file. An export of the other kind refuses (409
`export_not_this_kind`) before the run's records are read. A map's run keeps
no ring, so its reply and its stored run say the buffer's bytes and no ring,
and `sass-trace-get --export map` reads only the document.

### 3f. The address log: every execution's address

`lineinfo-split sass-trace --address-log` (the serve's `address_log: true`)
answers what the map cannot: which address each lane used at each
execution of each memory row, in order. It is a trace whose records are only
the memory rows' address registers (`reads` "address", `slots.address_regs`):
an exact form's registers (§3b), an `LDGSTS` source's predicate where its
address needs it, a bulk row's byte-count register, and a TMA row's map pair,
coordinates and shared tile address (URa). It records no destination write
and no store data. A row
whose form is not exact keeps every register it reads, so its registers are
still on the page with the reason it has no address.

Without `warps` (or `--warps` and `--cta`) it records every warp of as many
whole blocks from block 0 as the read-back budget and the 64-warp limit hold
(`log_warps`), and the reply says when the budget cut a block. A 64-bit
address costs two 512-byte records per execution a warp, so a warp whose 20
global rows each run 100 times takes 2 MiB. The ring keeps the first records
by default, and the page and the document count what a full ring dropped.
The dead profile records nothing before a row, so a kernel left with no
fresh register refuses.

`sass_trace_get {run_id, export: "addresses"}` returns, and the CLI writes as
`<kernel>.sasstrace.addresses.csv`, one line `warp,seq,row,pc,lane,space,
access,address,bytes` for each lane that ran each recorded execution
(`page.addresses_csv`). The export is cut as a page is, by `rows`, `opcode`,
`warp` and `lanes` (`sass-trace-get --export addresses --rows --op --warp
--lanes`), and the trace tab's own export CSV holds the addresses of the
records and lanes it shows. In the tab, the Memory addresses setting picks
Off, Map, every warp (§3e) or Every access, some blocks (this log), whose
warps, blocks and rows are the trace's own settings.
A TMA copy gives one line for each global range it moved (from the copy's
pattern, however many rows it has), then one line for its whole shared tile,
`elements x element bytes` from URa, as the map sets it: a load writes the
tile and a store or a reduction reads it. Both are on the lane that issued
the copy. A load's signal to its mbarrier (URa+1) has no line; the barrier's
own `SYNCS` rows do. A copy whose bytes cannot be named has no line, and one
`#` line counts those copies with the first one's reason. A TMA row whose
map is not read (the held kit reads none, §4) has no line either, and one
`#` line counts those rows with the first one's note. The file keeps
1,000,000 lines and a last `#` line counts the rest. The export runs in the
serve's own process, so its work is bounded too: it walks at most
1,048,576 rows of dim 0 over all the copies (`tensormap.ROWS_EXAMINED`,
each copy's rows counted twice, as its bytes and then its lines walk them),
none past the line cap, and no copy of more than 65,536 rows; one `#` line
counts the copies it did not walk, and the count of lines past the cap
counts every line past it. A memory row the log records nothing of has no
line either: one whose address reads no register (`STS [RZ+0x400], R0`), or
one whose registers the trace does not record. The document's
`reads.unlogged` counts those rows and names the first, and a `#` line says
so; another `#` line counts the records the rings did not keep (`keep`
first or newest). A page walks its copies within the same
1,048,576 rows, and a copy past them says why. An export names a warp the log traced,
or refuses as that warp's page does (404 `warp_not_traced`).

## 4. Registers

`regs.choose_kit` takes the fresh vector registers above
`max(regcount - 3, highest named R)`: a 4-aligned quad, an even pair for
the address, and one single for `lane * 16`, declared count = highest + 3
(`sasstrace_regcount` past 255). The address pair, the meta pair and the
base low word stay in uniform registers that no row of the function
reads or writes, including implicit reads and wide operands. In the
vector profile the meta pair's first register holds the buffer pointer
in the prologue and nothing in the copy, since each lane votes its mask
into the quad (§3); its second is the counter. The kit always
avoids the descriptor pair UR4/UR5.

The prologue needs a quad, a single register and a predicate that are
dead on entry. If the kernel has too few registers, setup can also use
the registers the trace already reserves for the copy. The status store
finishes before the copy sets its address and lane offset. On sm_8x,
setup keeps the descriptor-form address pair separate from the quad and
single. This fallback does not increase the declared register count.

The prologue normally takes two more unused uniform registers. If only
five or six registers are free, the vector and dead profiles can borrow
one or two that the kernel writes before it reads them on every path.
The planner uses the same entry liveness as for the prologue's vector
scratch and lists borrowed registers in `registers.prologue_only`.
It returns them before either branch enters the kernel. When both are
borrowed, the copy computes the next slot in the previous slot's address
register. This adds no instructions. The same rule applies to the larger
ustgr kit and to kits with an extra descriptor pair. Address map probes
need both temporaries in the copy, so they cannot borrow them.
If no legal placement exists the plan refuses with `sasstrace_ur_budget`.

Where even that fails, the vector profile takes the held kit
(`model.Kit.ur_count`): a kernel may name all but one
of the uniform registers, as three MXFP8 GEMMs that name 76 to 79 of the
80 do. The held kit holds one uniform register across the copy, the
record count, which no row of the function names, and the copy writes no
other uniform register. A uniform register is the whole warp's: when the
lanes diverge, a value one path keeps in a register the other path never
reads is still live for the warp, and no per-path liveness shows that,
so the copy borrows none. The count must stay uniform too: both paths of
a diverged warp add to it, so their records take distinct slots, where a
count in a vector register would let lanes that skipped a record keep an
old count and write over another path's slot. The prologue runs before
the warp can diverge, borrows its seven uniform registers from those dead
on entry and lists them all in `registers.prologue_only`. In the copy,
the ring base plus `lane * 16` stays in the lane register, and each
record forms its slot's address from the count in the address pair,
with the slot arithmetic in one more fresh register, so the held kit
takes 8 fresh registers instead of 7. No record keeps an address for the
next, because a lane that skipped a record never ran its rows. A record
claims its slot first: it reads the count and advances it in the very
next row, before its slot arithmetic and its store. Another path of a
diverged warp may run its own record wherever the hardware lets it take
a turn, and a path that reads the count before this one advances it
takes the same slot. The decoder refuses that slot where the two records
differ; where they agree (one row, its guard false on every lane) it
reads one record and the other is lost. No row can read
and advance a uniform register in one step, so two adjacent rows are the
narrowest claim; one that no interleaving can split needs a memory
atomic. The full kit still advances its count after the store. A row
under a uniform predicate votes its mask through P0, which the quad's
third register saves and gives back, as the full kit's vote does, and
no tensor map is read, since the map's loads take the kernel's memory
descriptor in a uniform pair: the row's note says so. A kernel that names
every uniform register the kit may take refuses in plain words: the held
kit needs one left unnamed.

In a function that calls a system routine (§1) every
kit register must survive the call. The fresh vector registers already
do: the call's `LEPC R20` names R20:R21, and the kit starts above the
highest register a row names. The uniform ones come from UR36..UR63
only, and `sasstrace_ur_budget` then names that band (an assert can be
built out, §1). Both paths pay the occupancy change; the document
reports `registers.regcount {base, declared}` and the warp limits.

On sm_80/86/87/89 every global memory op reads a uniform pair as its
memory descriptor, and only its word names it (regflow
`program.hidden_desc_urs`). There the kit takes one more even
pair, `Kit.ur_desc`, and the prologue loads the kernel's own descriptor
into it: `ULDC.64 URd, c[0x0][off]`, at the offset ktime's builds read
off the kernel's words (`ktime.driver.kernel_desc_bank`; ptxas's
0x118 when no op resolves). Every global op of the kit names
`desc[URd]`: the record stores, the header load and the status store.
Those two used `[R.U32+URb]`, whose UR sits in the descriptor field
there, so they read the buffer pointer's pair as the descriptor. On these
arches their address goes to a kit R pair first, one clear of the
prologue's scratch quad and single (`emit._prologue_addr_pair`: the kit's
`r_addr` can sit in the scratch quad, which still holds the status record
then); the LDG descriptor form takes no immediate, so the header address is
formed whole. Each of those rows ships ptxas's word: the assembler's
`desc[URd]` word with bit 101 cleared (kernelbox recipe `insert`
`ptxas_desc`, `Row.ptxas_desc`). Its identity ledger is the text nvdisasm
prints for it, with no `desc[`. The load is a pinned prologue row at
ULDC's fixed stall (12), so its first reader comes long after it, and no
row writes the pair again.

The plan also checks that the launch still runs at the new count
(`driver._launch_refusal`, registers only), and refuses
(`sasstrace_regcount`) before any build when it cannot:

- Any launch: no block of the launch's shape fits an SM
  (`regs.block_room_words`). A 1024-thread block needs 32 warps on one
  SM, so it fits at 64 registers or fewer. The GPU would answer
  CUDA_ERROR_OUT_OF_RESOURCES.
- A COOPERATIVE launch needs every block resident at once
  (`regs.residency_words`; the op passes the GPU's SM count): it also
  refuses when the SMs cannot hold the grid.
  A cooperative kernel of 148 × 512 threads at 128 registers runs one
  block per SM, and the kit's growth past 128 left none (the GPU had
  answered 720). A 720 the GPU still returns names the lost
  residency.

These checks are also where `auto` falls back to the ustgr profile (§5).

### 4a. A kernel at the register ceiling

A kernel whose own registers already sit at the ceiling its launch allows has no fresh register for the kit. A
512-thread block needs 16 warps on one SM, and registers are allocated in steps of 8
(`ktime/regcount.py:register_warp_limit`), so a declaration of 128 still keeps 16 warps an SM while 129 to 134 keep
only 12. A megakernel that declares 127 registers therefore leaves one fresh register, R125. The vector kit needs 7
and the ustgr kit 4, and sm_120a has no USTGR anyway, so neither fits. The trace never raises the register count
beyond what the launch keeps. The ways out, cheapest first:

- **Dead registers at each record site.** The `dead` profile (§5) takes its temporaries from registers dead around
  the row (`regsite.dead_at`, the query ktime's direct capture places its values with). A place short of dead
  registers spills live ones around its record with ktime's STL/LDL spill (`regsite.spill`, §5). On such a
  megakernel this traces every recorded row, with a few hundred registers spilled at about a hundred places into a
  few frame slots.
- **A one-register profile**, not built: the ustgr slot layout with R125 holding `lane * 4`, storing each value
  straight from its register. It stays an option for a row even the spill cannot cover.
- **A recompile at a lower register cap for the traced build only** is rejected, because it traces different SASS
  from what the user sees, and `__launch_bounds__` overrides `-maxrregcount`.

## 5. Profiles

`vector` (every arch, and the `auto` choice): the metadata rides the same
per-lane 16-byte record as the value, in one plain `STG.E.128` per lane.
Seven fresh registers.

`ustgr` (sm_100a/103a/107a only — the nvdisasm oracle refuses USTGR on
sm_120a and sm_90a): 256-byte
slots, one 32-bit word per lane at `[0x00, 0x80)` through the same
per-lane address pair as the vector profile, the metadata `{mask, id,
cnt}` once per warp at `0xa0` by three pinned 32-bit
`USTGR.E.NA.STRONG.GPU` (the form ktime's exit block proved; the 64-bit
form reads a uniform PAIR, which kernelbox's def-use scan cannot
classify analytically). Four fresh registers instead of seven.

**Why `auto` is vector.** A USTGR is a release store: it waits for the
warp's earlier loads and stores to finish. So it is slow: 32 words at
eight warps per SM took 255 cycles by single-lane `STG.E` and 4225 by
USTGR on a B200. And it orders the traced kernel's own memory
traffic, which can hide the very race a trace is used to find. The
vector profile's plain stores do neither.

**When `auto` takes ustgr.** Only when the vector profile cannot get its
registers and the ustgr one can (`driver._pick_kit`): the vector
declaration would pass 255, or it leaves no block of the launch's
shape room on an SM, or a cooperative grid can no longer be resident at
once (§4). Three fewer registers is then the difference between a trace
and none. One case is uncertain: a cooperative grid on a GPU whose SM
count the catalog lacks. There `auto` takes ustgr only when vector
costs blocks per SM and ustgr costs none, so ustgr launches wherever the
kernel does; otherwise a warning names the risk and the GPU decides. Example: 1024 threads per block at 60 registers. Vector
declares 67, where no block fits; ustgr declares 64. The build's first
warning says why (`auto: the ustgr profile is used because the vector
profile cannot get its registers: ...`), and a refusal of such a build
carries the same words. When ustgr cannot help either (no USTGR in the
ISA, no USTGR rule in the R/W tier here, or its kit does not fit), the
vector refusal stands and says why. A uniform-budget refusal is never
retried: ustgr needs two more uniform registers than vector. An
explicit `ustgr` request is built as asked, where the schema has the
form.

A ustgr lane inactive at the row skips its value store and keeps an
older lap's word, and the one meta quad cannot say which lanes stored,
so the decoder reports `stored` = `mask`: an active lane whose guard
was false is left out too. The pinned rows — the id write at
`USTGR_FRESH` = 8 cycles before its store (a USTGR sees a
uniform ALU write only after 8 cycles), the three stores arming read
barrier `sb_u`, the wait NOP before the counter and the address change
— ride the copy's ONE insert op through kernelbox's per-row `controls`
(`studio/kernelbox/docs/SASS_EDITING.md`), so the copy's branches keep
their targets in one op. The control-law gate reads the applied
artifact: every USTGR arms a read barrier below 6, its immediate has
bit 5 set, and the row after the last one waits on that barrier.

`dead` (sm_100a, sm_103a and sm_120a): no fresh register at
all, so the declared count and the occupancy stay as built. It writes the
ustgr slot layout (256-byte slots, lane words at `[0x00, 0x80)`, the meta
words `{mask, id, cnt}` at `0xa0`), so the decoder reads its slots with
the ustgr reader. Its kit takes the vector kit's 7 uniform registers (the
ring address pair, the mask and counter pair, the counter's temporary,
the ring base and the warp count), not ustgr's 9, because it writes the
id through a dead register rather than from a uniform one. Every record
writes registers that are dead at its place: after its row, or at an
async row's wait (§3a). `sites.pick` asks `regsite.dead_at` for an even
pair and one more register, kept off a local subroutine's live return
address (`regsite.retaddr_busy`); a fourth, when one is free,
keeps `lane * 4` across the place's records. The copy's row i is the
original row i, and our rows write only kit URs and these registers and
read only those and the values they store. So the copy's liveness is
the original function's plus the records' reads, and `dead_at` asks
exactly that: regflow's liveness plus `regsite.reads_live` over every
planned record's stored register. That matters for a predicated row. Its
record stores the destination on every lane, so in `@P0 MOV R2, ...` the
copy reads R2 where the original may not, and R2 stays live back to its
last unconditional write: no place in that range takes it, although it
is dead there in the original. A row's own writes are busy after it, so
a record never overwrites the value it stores.

One record is the lane's slot address (`MOV Rp+1, URa_hi` and
`S2R`/`SHF.L.U32` for the lane offset, once per place when a fourth
register holds it, then `IADD3 Rp, PT, PT, Rlane, URa_lo, RZ`), the
value by `STG.E [Rp.64], Rv` straight from its own register (a P value
through `VOTE.ANY Rx`, a UR value through `MOV Rx, URn`), then `MOV Rp,
URa_lo` and the three meta words through Rx by `STG.E [Rp.64+0xa0]`,
`+0xa4` and `+0xa8`, then the usual uniform counter rows. Every memory
row addresses through R registers only (below), and every row is
a free row the scheduler fills. A record costs about 14 rows, so the
copy is large: the llama1b_mk plan's copy holds 178,554 rows for 10,630
records. The meta stores' `STG.E [Rp.64+imm]` form is accepted on all
three arches: on sm_103a too, k_ldg and k_wide built with every gate green,
the oracle gate included, although ktime's direct capture names
a descriptor there (`direct_rows.DESC_ARCHES`). The sm_8x
hidden-descriptor arches and every other arch are refused by name. In
crash mode the build fences each record (fence gpu), as for ustgr (§9).
A record is four separate stores, the lane words at `[0x00, 0x80)` and
the meta words at `0xa0`, `0xa4` and `0xa8`, so a fault that lost some
of them could leave a slot with the newest lane words under an older
lap's id, which the decoder cannot tell from a whole record.

**The spill.** A place without an even pair and one more dead register
spills live ones, as ktime's direct capture does (`regsite.spill`).
`spill.choose` names the fewest victims that complete the place's
registers: live R registers that the place's records do not store, that
no row at the place writes or still reads in flight, that hold no return
address, and whose value has settled there (`spill.ready`), the
farthest-used first. An `STL [R1-S+4k], Rv` in front of the place's
first record row saves each victim to slot k of the thread's stack, and
an `LDL Rv, [R1-S+4k]` behind its last record's rows (its fence
included) loads it back. The slots lie below R1, the stack pointer the
entry loads, and the build grows the kernel's frame and declared stack
by S, the 16-byte-rounded bytes of the most slots one place holds, before
the dump (`ktime.driver.cubin_io.grow_frame`), then reads both back off
the shipped cubin (`check_spill_stack`, `sasstrace_identity_gate`).
Places reuse the same slots, since no two places' windows overlap.

The copy is filled by the scheduler of record, so the placer runs as a
scheduled caller (`spill.keep_out(scheduled=True)`): the scheduler gives
each STL and LDL the waits its operands need, so neither slides, R1
counts as set from right behind its load in the entry block, and no reuse
window binds, because the copy carries no `.reuse`. ktime's other
keep-outs hold, and R1 itself is never a victim. The spill is always on
in the dead profile, with no request key, because it changes only the
copy, which only the traced warps run. An untraced warp runs none of its
rows; its one cost to every thread is the S bytes the declared stack
grows by. When that stack passes the 1 KiB a thread's stack gets by
default (`cudaLimitStackSize`), the build warns: the CUDA driver must
enlarge the stack for the launch, and no run has measured that yet. The
plan record, the document and the build's warnings report the places
that spilled: `spill: {sites, registers, slots, bytes, frame_before,
frame_after}`, where `sites` counts places. On the llama1b_mk copy,
every place spills at most 3 registers and S is 16 bytes (§4a).

A place cannot spill, and its `why` says which of these holds:

- the kernel's frame or declared stack cannot be read off the cubin
  (`EIATTR_FRAME_SIZE`, `EIATTR_MIN_STACK_SIZE`), so a slot's room would
  be a guess;
- row 0 is a branch target, so the entry's R1 setup runs again;
- R1 is written outside the entry block (or no row of the entry block
  sets it);
- the entry block's last write of R1 is predicated (`@P0`, or the
  never-running `@!PT`), so no row is proven to load the stack pointer
  on every lane: only an unguarded or `@PT` write counts;
- the place comes before the entry's R1 setup;
- the place is inside a callee, where a CALL has moved R1;
- no live register may spill there: each one is stored by the place's
  records, written by the place's row or by the 3 rows ahead of it,
  held by an in-flight read (the no-aging hold set), holding a return
  address, or not settled there (its value may still be in flight). The
  `why` counts the registers each reason keeps out;
- or some live registers could spill, but no set of up to 6 of them
  makes room, and the `why` counts what kept the others out.

The hold set is kept here as ktime keeps it. A later slice may relax it
for the scheduled caller, if the scheduler of record is shown to order a
record's write of such a register behind the read in flight.

A place the spill cannot help either gets no
records. The build goes on: its warnings name the first 16 such rows and
a count. The document and both replies carry `untraced: [{row, kind,
reg, why}]`, where `why` gives the dead count and the spill's reason, so
the page can tell a row that was not traced from one that never ran (the
trace pane shows one line for it). The plan record keeps `untraced` the
same list, cut to the first 16 rows' entries, and `untraced_count:
{records, rows}` for the whole list. A build in which every recorded row
is untraced refuses with `sasstrace_dead_registers`.

**When `auto` takes dead.** On sm_100a, sm_103a and sm_120a, the trace
uses the dead profile when neither vector nor ustgr can get its registers.
The build warns when it chooses this profile.

**Kernels that change register allocation.** On those same architectures,
`auto` chooses the dead profile for `USETMAXREG`. It preserves the original
register count, borrows registers within the limit at each row and checks
those limits again on the final code. The trace records destination writes
only. It leaves the `TRY_ALLOC` retry loop intact because a vote to record
the success predicate can still be writing a register when the warp resizes
its register file. The `untraced` list identifies those records. If the
selection covers only the loop, include a row outside it. Choose whole
warpgroups as described in §3a.

### Why no memory row of the copy reads a uniform register

On sm_103a, a vector store whose **address** is a uniform register reads it fresh only 8 issue cycles after a
uniform ALU write (12 after `R2UR`), the same numbers as the USTGR address path, while a vector ALU row
(`IADD3 R, .., UR`, `MOV R, UR`) reading the same register is fresh at 6, exactly the scheduler of record's
uniform-to-vector floor. Under that floor the first design (`STG.E [Rlane.U32+URaddr]`) read the previous record's
address. So **no memory row of the copy may read a uniform register**: the address is materialised per lane by
`IADD3 Rd, PT, PT, Rlane, URaddr_lo, RZ` (a datapath read the scheduler paces correctly) and the store reads
`[Rd.64]`, and the control-law gate refuses any copy memory row that reads a UR. The uniform rows themselves
(UIADD3, ULOP3, UIMAD, and the other profiles' VOTEU) and the `MOV R, UR` data feeds are paced by the scheduler and
were measured correct.

## 6. Gates (fail closed, each with a positive control)

1. **identity** — `ktime.verify.check_identity`: every original row's
   text and control word unchanged, the inserted rows exactly the ledger
   (`sasstrace_identity_gate`); a gained wait retries with the baseline
   allowance, else refuses. The baseline is the scheduler's fill of the
   untouched function with every row pinned and the function as its own
   O6 reference (`sass_workflow sched-baseline`); without that reference
   the exact model refused the compiler's own S1/S4 windows, and kernels
   with no CALL at all (llm.c fused_classifier, for example) were refused as
   "the scheduler-of-record refuses the UNINSTRUMENTED function". A
   baseline refusal that remains names its first reason.
2. **control law** — the drain NOPs keep their wait mask, the prologue's
   last row waits `0x3f`, and no memory row the copy inserts reads a UR
   as its address (`sasstrace_control_law`, `driver._ur_address_gate`).
   A USTGR is exempt, since it is a uniform store with its own pinned
   law (§5), and so is a `desc[URx]` operand, which is the memory
   descriptor rather than an address.
   For the dead profile the gate also rebuilds the applied function's
   liveness: none of a place's scratch registers may be live after its
   last record row, so no path reads a value a record wrote
   (`sasstrace_dead_gate`, `driver._dead_gate`). A spilled victim is live
   there by design, so the gate accepts it only when the shipped rows
   save and restore it (`driver._spill_gate`): the STL in front of the
   place's records stores it to its frame slot, the LDL behind them loads
   that slot back into it, every row between the two is a row of ours,
   none writes R1 or stores to local memory over the slot's 4 bytes (a
   store of any width, compared by byte range; one whose width or
   address the gate cannot bound refuses too), and the victim is dead
   right after its STL, so no row reads the saved value in between. The
   restore must run on every path the save does: no row from the STL to
   the LDL can transfer control (a branch, an exit, a call, a return, a
   trap, BSSY, BSYNC or WARPSYNC), and no branch from anywhere lands on a
   row after the STL, up to the LDL. The record rows hold no control
   flow, and a crash-mode fence (MEMBAR, ERRBAR, CGAERRBAR, CCTL) none
   either, so this costs nothing. It also checks the control words the
   scheduler of record set, independently: each STL arms a read barrier
   that the next write of its register waits on, and each LDL arms a
   write barrier that every path waits on by the next row that reads or
   writes its register. A dropped LDL, a kernel row moved inside the
   window, a read of the saved value, a 64- or 128-bit store over the
   slots, a branch out of the window or into it, and a barrier not armed
   or not waited on each refuse. The STL
   and LDL address through R1 only, so the UR-address check above holds
   for them too.
3. **oracle** — `apply-project --oracle-gate` and a redump; the
   `regcount` echo.
4. **numeric** — the traced launch's outputs equal the base run's
   (`ktime.runner.numeric_gate`), reported under `numeric`. An output
   the base kernel's own two launches already disagree on beyond its
   tolerance (a clock, an SM id, an atomic order) cannot be judged: the
   traced warp runs several times slower by design, so it is listed
   under `numeric.unchecked` with a warning instead of refusing (ktime
   does the same); every other output is still compared.
   A kernel that reads past its own buffers reads the trace buffer in
   the traced run and other memory in the base runs, so its outputs
   differ without the instrumentation being at fault. When a differing
   output word is one of the trace's own tags (`b'WARP'`, `b'STRC'`) the
   refusal names a read into the trace buffer as the likely cause
   (`runner.trace_words_read`: llm.c's `matmul_backward_bias_kernel_naive`
   reads 32768 floats from a 4096-float buffer under the default
   launch). It stops short of proof: a kernel can compute a tag's value
   itself on the slower traced path. Under DEFAULT args (no plan, no stored launch) a numeric or
   guard-overrun refusal adds that the default-sized buffers are the
   likelier cause (a kernel that came back NaN without its plan passed
   with it). Otherwise the refusal names the two causes it cannot tell
   apart: an instrumentation defect, or a kernel whose result depends on
   timing between blocks rather than synchronization. A kernel with no
   atomics or completion announcements whose readiness check meets an
   activation not yet written is the second kind.
5. **words** — every row of the original body keeps the compiler's
   instruction bits (`sasstrace_identity_gate` otherwise), and every
   copied row carries them (§1).
6. **decode** — the header echoes the request, every status record names
   its own index and the tag, ring 0 lies in the alignment window, the
   lanes of a slot agree on id and mask, `cnt mod slots` is the slot, the
   records are one contiguous seq range (`sasstrace_decode`).

Before any build the op refuses a launch that would fault or cannot be
dispatched, each by name and with the fix: `dynamic_smem_unset` (the
kernel declares `extern __shared__` and the launch carries no dynamic
bytes), `block_2d_default` (a 2-D `__shared__` tile indexed by
`threadIdx.y/.z` under the defaulted 1-D block), the worker's per-launch
buffer cap (`_no_budget`: a kernel with 16 buffer parameters leaves no
room for the trace buffer), and a GPU type the boundary cannot run.
`smem` is read as `shmem`; the two disagreeing refuses. The two launch
guards read the kernel's text where it is defined: the main file when it
shows the body, else every file libclang places the kernel in (a header,
as llm.c's `train_gpt2` keeps its kernels), the CUDA trace's own pick of
a namespaced or template symbol included. A kernel no file shows reads
as "cannot tell", and the base run then says what it hit.

The two base launches and the traced one ride one batch on one GPU, so when
only the traced launch fails the refusal (`sasstrace_run_failed`) says the
base kernel ran clean beside it and names the cause by the CUDA error
(`runner.instrumented_failure_words`): `ILLEGAL_INSTRUCTION` (715) and
`MISALIGNED_ADDRESS` are a sass_trace defect to report; `LAUNCH_FAILED`
(719) is a trap, which a kernel that relies on timing between blocks can
reach only when traced (a readiness check that assumes the timing of the
build as compiled does);
`ILLEGAL_ADDRESS` is a defect or a kernel reading past its buffers;
`ASSERT` (710) means the traced run computed a different value for a
check the base launches passed with the same dims and inputs, which is a
defect or a check that depends on timing between blocks or on bytes past
a buffer. A clean base run in the same batch rules out the generic "faulted,
hung, or the cubin does not load". A
710 in the base run itself is the kernel's own `assert` refusing the
launch, its dims or its inputs (`mcp_result._failure_hint`). Under a
defaulted 1-D block, llm.c's `matmul_backward_bias_kernel8/9` fail their
`assert(blockDim.x == 4)` this way. Under their own block (4, 8, 16)
they trace.

When the scheduler-of-record cannot cover a dependency without changing a
control word the kernel was compiled with, the refusal
(`sasstrace_sched_verify`, `driver._uncovered_words`) leads with the
producer -> consumer pairs rather than the scheduler's stderr tail, whose
advice ("raise the cap") a trace cannot take. The rule it cites is
usually S4 (a later row overwrites a register a variable-latency
instruction such as MUFU.EX2, MUFU.RCP, I2F.RP or F2F.BF16.F32 reads,
with no read scoreboard between them) or S1 (a row reads such a result
with none): the compiler relies on the cycles that pass. The scheduler
refuses that schedule in the kernel as compiled too, and accepts it only
across an untouched body entered drained, in a program with no indirect
branch whose calls the region can follow (the O6 region,
`sass_sched.vouch._pristine_region`). It follows a system call
`cfg.proven_syscalls` proves, and one form of ptxas's
local call (`vouch._local_calls`), such as the trap-only helpers ptxas
calls around `tcgen05.dealloc` or an FP64 divide's slow path: an
unguarded `CALL.REL` right below the `MOV` that bakes its return pc,
into a callee on the CALL's own side of the body, whose `RET.REL`
returns only to rows on that side, with the row above it zeroing the
address's high half. `sass_sched.retaddr`'s proof, the one both
re-bakers trust, must tie each bake to its CALL and each RET to the rows
after its callee's CALLs, and finds that nothing else reads the address.
The prologue moves the body, so the edit lane re-bakes each such CALL's
return address and the RET's base is spelled from its new pc. The
scheduler's reference keeps both rows (`sassedit.text._targets_at` moves
their literals to the original's pcs), and the region compares them by
where they land (`vouch._returns_spelled`), with the proof run on each
program on its own. A call is modeled only when the reference starts at
the original's first row, so the region is the original run from its
entry, and every CALL and RET of the program, the trace's copy included,
must take the form. A program that also calls a system routine models no
local call, and a region that runs to the program's end must end in an
unguarded EXIT or BRA. When the refusal names the calls, a build without
them may trace; ptxas's trap-only helpers cannot be dropped, so a refusal
that names only them is the tools' gap to report. A switch in the region
is modeled when the cubin's records prove its landings and they land
where the reference's own table does, row for row: its BRX goes to each
landing, and the region's walks follow those edges. A switch outside the
region enters it only at its head, a landing midway into a block counts
as an entry there, and no landing may skip a local call's bake or the
zero above its RET. The reference reads its own tables from the
original's records, which kerneltools' fill files for the vouch alone,
and only when the kernel bin is the one dumped
(`vouch.reference_landings`; the showcase's mixed-precision gemv
chain).
Such a refusal usually has all its dependencies inside the untouched
original body, in a kernel that calls a subroutine of its own (an FP64
divide's slow path, as in llm.c's `attention_query_key_kernel1`). The
refusal then says so, names the calls, and does not blame the trace's
rows (`driver._Body`). A kernel that calls a system routine gets the
same refusal, and it names the system calls (§1): five llm.c kernels
that assert, such as `softmax_forward_kernel5`, whose 6 uncovered pairs
all start at a MUFU.EX2. Two
more llm.c functions fail the same check with nothing inserted, and are
refused as such. Extending O6 is open work: to a program whose calls
and returns stay inside their own half, and to a system call whose LEPC
names its own fall-through.

A rule on one row alone is covered by the same region.
Those are the allocation rules S2, S3, S5 and S6, whose record names the
row and no producer: `[SCOREBOARD] row 70 cannot be covered without
changing a pin (a rule on this row alone, no producer row) — ...`.
Older text spells it `dep -1->70`, and the trace reads both. Triton's
sm_120a TMA copy (`tma_copy_kernel`) was refused on the compiler's own mbarrier init, `@UP0 SYNCS.EXCH.64 URZ,
[UR8+0x4000], UR6`. NVIDIA emits it with no read barrier (S5, the
s5-ptxas-elision class). The scheduler refused it inside the untouched
body, because O6 dropped every record with an end outside the program.
The copy's own SYNCS.EXCH is scheduled like any copied row and gets its
read barrier. Such a record in the body now counts as the reference's
own, like a pair (`sass_sched.api` `_grandfathered`). Outside the region,
or in a program the region cannot be proven for, it still refuses. The
refusal then names the row and what it lacks, instead of the scheduler's
stderr tail. On an RTX PRO 6000, warp 0 of CTA (0,0) of that kernel records
135 values over 91 rows, all its `LDS.128` values lie in the input tile, and
the numeric gate passes.

Arches: every fleet arch from sm_80 to sm_120a (`sasstrace_arch` refuses any
other). Before Blackwell the prologue's pins follow the arch's latency
classes (a scoreboarded `R2UR` on sm_75/80/89 arms the setup barrier and
its reader waits; `ULDC` is fixed-latency), sm_75/sm_80 branch to the
original on a vector predicate, and every inserted row is written in the
arch's spelling (`ktime/spell.py`).

Refusals (`model.REFUSALS`): `sasstrace_arch`, `_cfg_unresolved` (a
branch target that is no row, an indirect branch without compiler-proven
targets, a JMX/JMXU/JMP, a jump table the copy cannot redispatch, §1), `_call`
(a CALL in neither carried form, a function that makes both kinds, a RET
the copy cannot re-base; the local-subroutine and system-call idioms are
carried, §1), `_unsupported_row` (an LEPC outside a system call, RPCMOV
where a row may read Rpc as a pc, USETMAXREG outside the dead profile),
`_relocation`,
`_rows_cap`, `_live_in` (a register live into row 0), `_regcount` (past
255, or a cooperative grid the grown kernel cannot hold), `_ur_budget`,
`_no_budget` (buffer/readback caps, the worker's buffer count),
`_form`, `_selection`, `_sched_verify`, `_identity_gate`, `_control_law`,
`_param_append_unsupported`, `_run_failed`, `_launch_mismatch`, `_decode`,
`_engine` (a reused ktime stage refused for a reason none of the others
name; ktime's budget refusals, dispatch expansion included, map to
`_no_budget`, see `driver._CODE_MAP`).
`EIATTR_SW_WAR` and `NVSAL_SW_WAR` produce warnings on sm_100a and later.

SASS Trace can record a kernel compiled with a fixed thread block cluster.
The trace indexes its global buffer by the block's position in the grid.
The block's rank within a cluster repeats and cannot identify its warp.
The grid must contain whole clusters along each axis. Both copies of the
kernel metadata, when present, must agree before and after instrumentation.
A launch plan's `cluster` reaches the trace as it reaches a run, ktime and
a profile (`cubin_cluster.for_dispatch`, [IMPORT_BINARY.md](IMPORT_BINARY.md) §8.7). A
kernel compiled without a cluster gets the plan's shape in the bytes the
trace is built from and launches, and the document names it
(`cluster_injected`, with those bytes' hash in `dispatched_cubin_sha256`
beside the kernel's own `cubin_sha256`). A plan that repeats the compiled
shape edits no byte. Either way the launch names the plan's cluster, so
an `[exec]` plan is held to the cluster checks a run has. The serve's
trace and `lineinfo-split sass-trace` do the same. A kernel compiled for
another shape refuses `cluster_conflict`, naming both shapes, and one whose
two metadata copies disagree refuses naming the copies. Doubled brackets
are the usual cause of the first:
`__cluster_dims__((2, 1, 1))` is one argument, which C's comma operator
makes 1, so nvcc compiles the kernel for cluster [1, 1, 1].
Cooperative launches and address maps still refuse cluster kernels because
the former need a cluster residency check and the latter must distinguish
shared addresses in different blocks.

## 7. Wire

`POST /api/sass_trace {name, function, patch_id?, warps {first, count} (or a block's, or a set, §9),
ring_bytes?, readback_bytes?, range?, sass_blocks?, lanes?, profile?, reads?, keep?, plan launch keys, gpu_type?,
plan_only?, timeout?, total_timeout?, l2_start?}` (`lanes` picks the FIRST page's lanes; the capture
always holds all 32; `l2_start` is the L2 state the base and traced
launches start from, docs/LAUNCH_PLAN.md "One L2 start state", recorded
as the document's `l2_start`, `unconfirmed` when a crash-mode launch
faulted or hung; `warm` warms with the uninstrumented base cubin, recorded
as `l2_warm`, and refuses crash mode) → `{ok, run_id,
sasstrace: <kernelscope/sasstrace@1>, page, runs}`. The document carries `rows[]`, `traces[] {warp, seen, total, lost,
records, notes}`, `ring`, `warps`, `registers`, `identity`, `numeric`,
`reads {asked, mode, rows, records, addresses?, why?}` (§3b: `mode` is what
the build recorded, which differs from `asked` only where the plan fell
back and `why` says so), `ring {bytes, slots, slot_bytes, guard_bytes, keep,
kept_per_warp}` (§2),
`stdout {base, traced}` (what the kernel printed in each run, each
`{text, truncated}` or null when the worker captured nothing),
`summary.headline` (plain words with no setting names, such as "184 records from
8 of 8 warps, written by 24 rows; 25 later records not kept, because each warp keeps only its
first 15", since the page offers a button that keeps them all; when the traced warps ran to the end but recorded
nothing, it says those rows are other warps' work or did not run, and to trace other warps, another block or other
rows; and it ends with the read-back budget's cut, `readback_cut.words`, so the page shows it), `pc_map`, `new_pcs`, `build_memo` ({hit, key}: the
host-side build is kept by content in `<workdir>/.sasstrace_memo/` on
the ktime memo's rules — `sasstrace/memo.py`, `KSCOPE_SASSTRACE_MEMO=0`
disables — so the same cubin, symbol and planning skip dump/edit/apply
on the next press); the rings stay server-side in the run's capture item
beside the document, as `records.bin` (the CLI writes
`<kernel>.sasstrace.bin`). That file is the read-back
buffer compressed with zlib, named by the document's `records_encoding:
"zlib"`, because a buffer is mostly unwritten zeros and a raw 96 MiB one
filled 2 GiB of retention in 21 captures. Compressing
a 96 MiB buffer with 4 MiB of random records takes about 0.2 s and gives
4.6 MB, and reading it back about 0.1 s. A document
without `records_encoding` is a raw buffer, as every older capture stored
it, and an encoding the reader does not know refuses `sasstrace_decode`
(`decode.stored_records`, `decode.records_of`). The
instrumented cubin is kept in the run's capture too, named by its hash
(the document's `cubin_file`, `captures.cubin_ref`); no patch is recorded
for it, and a saved state's trace keeps none.

`total_timeout` (seconds) bounds the whole request. The plan checks it before each of its steps
(control flow and liveness, slots, registers, dead registers and spills, the copy's rows), and the
build and run check it at their own steps. A request that runs out stops at the next check and answers
`ktime_deadline`. The answer names SASS Trace, the seconds it ran and the step it stopped in (`phase`),
and the stop frees the artifact lane. The checks sit between steps, so a step that runs past the
deadline still runs to its end first, and nothing kills the worker at `total_timeout` as ktime's
transport deadline does. A plan reads the whole function whatever rows it records, so one step of a
long function can take minutes: before these checks, a plan of 34,168 rows ran 212 s on a 105 s
budget.

`POST /api/sass_trace_get {run_id | name, function?, patch_id?, warp?,
lanes?, offset?, limit?, format?, document?, list_only?}` → one **page**
of one warp's records for the asked lanes only (the "download only some
threads" lever; `limit` ≤ 16384); `run_id` names one stored run, else
`name` picks the artifact's newest (narrowed by `function` / `patch_id`).
The document (`sasstrace`) and the run list ride the first page only,
or on `document: true`. Both ops refuse a request key they do not read
(`code: unknown_key`, the closest known key named): a GPU verb never
guesses. `GET /api/ops` lists every key. `format` is `columns` (the tab's compact wire form,
`ktime.wire.columnar`, the default) or `rows`: one object per record
`{seq, row, pc, sass, dest, mask, stored, lanes: {lane: word}}` over the
lanes that stored it — the form for a script or an agent; both ops take
it (the first page of a capture too). A read record (§3b) has `dest`
`R4@before` and `read: true`, and the read of an exact address form's first
register carries `addr {space, operand, access, lanes: {lane: "0x..."}}`, each lane
that ran the row (in `columns` the record's `addr` holds `lanes` as a list
in the page's lane order, null where a lane did not run it; `csv` adds an
`address` column and `table` an `@ <space> <address>` after the row text).
**What a run will cost, before it runs.** A `plan_only` (or `dry_run`)
reply's `plan.cost` (`driver.Prepared.cost`), and the CLI's `--plan` file
and its `cost:` line, say what the capture will cost:
`{bytes_per_record, ring_bytes, records_kept_per_warp, keep, warps,
buffer_bytes, readback_bytes, records_per_pass, rows {original, copied,
recorded, copy}, static_slowdown, inserted_per_recorded_row}`.
`records_per_pass` is the records one pass over every recorded row
writes, so `records_kept_per_warp / records_per_pass` is roughly how many
passes (loop iterations) a ring holds. `static_slowdown` is the rows a
traced warp runs for each row of the original (prologue and copy over the
copied rows), every row counted once: a static figure, not weighted by how
often a row runs, and not cycles, since a record's 128-bit stores cost
more than an ALU row. A hand-written kernel on sm_103a with memory reads
and `keep: "first"` writes 1,486 records a pass over all 972 recorded
rows, a 15.9x static copy (20,103 rows for the original's 1,262); with
`sass_blocks: true` it writes 42 over its block's 22 rows, a 1.45x copy.
`keep: "first"` costs three uniform rows a record more than `newest`.

A page of a `keep: "first"` ring carries `keep: "first"` and, once the ring
filled, `newest {seq, row, reg, kind}`: the record in the ring's last
slot, which is where the warp got to (`written` counts every record,
`lost` the ones dropped after the first `kept_per_warp`).
The reply also says what the capture ran under: `keep` (with
`keep_default: true` when the request named none), `readback_bytes`
(with `readback_default: true`), `warps` (with `warps_default: true`
and `warps_note` when the default left warps of block 0 out), and
`lost.keep` names the ring's keep when records were not kept.
`dest` filters keep writes only: `R4` names the register a record wrote. `jsonl`, `table` and `csv` are the
CLI's text forms: the page header comes back as `page` and the records as
`text`. Both ops also take the CLI's filters and value formats
(`sasstrace/page.py`): `dest` (`"R12,UR4,P0"` or a list), `rows` (`[lo,
hi)` original rows, or `"0x..:0x.."` pcs), `opcode` (the CLI's `--op`; `"LDG"` keeps every
`LDG.*`) narrow the warp's records before the page is cut, and the page
says how many `matched`; `as` (`auto`, `hex`, `u32`, `i32`, `f32`,
`f16x2`, `bf16x2`) shows R/UR words as numbers (`auto` shows a read in hex,
since its source can be another type than what the row writes), and `collapse_uniform`
prints a record whose stored lanes hold one word once. A bad filter
refuses before any build. `sass_trace` takes `limit` (records on the
first page, default 1024) and `document: false` (the document without its
per-row tables `rows`, `pc_map`, `new_pcs`, `sass_identity`, and no run
list; `omitted` says what was left out); `sass_trace_get` takes
`document: false` too. Over `/mcp` both default to `limit: 64`, `format:
"rows"`, `document: false` (`mcp_binding.MCP_DEFAULTS`); the web UI's
requests are unchanged. `plan_only` answers the plan
summary (`kernelscope/sasstrace_plan@1`) with no build and no GPU.
A plan lists every gate in `pending_gates` and none in `passed_gates`. A
build's plan (`status: "built_verified"`, also the document's `plan`)
moves the build's gates (`assembly`, `scheduler`, `oracle`, `identity`)
to `passed_gates`; `pending_gates` keeps `numeric` and `silicon`, which
only the traced launch on a GPU runs (the document's `numeric` holds the
compare), and `gates_note` says so.

The launch comes from the kernel's launch plan like every GPU verb's. A
plan whose evaluation is missing or stale is evaluated first, and the
reply says so in `plan_evaluated`. A plan this request cannot evaluate
(python under `trust.local_python = never`, say) refuses with `stage:
plan, code: plan_unevaluated` before anything is built. `plan_only` does
the same. docs/LAUNCH_PLAN.md "Stale evaluations" has the rule.

**From a terminal or a script, no serve:** `lineinfo-split sass-trace
<k.cu|k.cubin> --kernel K --arch sm_103a --grid G --block B --args @args.json
--warps F[,N] [--ring-bytes 2^k] [--range LO,HI] [--profile auto|vector|ustgr]
[--reads memory|all|none] [--keep first|newest] [--readback-bytes N]
[--sass-blocks REPORT.json[:IDS]] [--plan | --build-only]` writes `<out>/<K>.sasstrace.json` + `.bin` and
prints a preview table; `lineinfo-split sass-trace-get <K>.sasstrace.json
[--warp W] [--lanes 0-7] [--offset N] [--limit N] --format rows|jsonl|csv|columns|table
[--out FILE] [--list]` pages the stored records. For an agent: `--format
jsonl` is a `{"page": ...}` header line, then one compact record per
line; `--dest R12[,UR4]`, `--rows LO:HI` (original row indices, or
`0xLO:0xHI` pcs; HI exclusive) and `--op LDG[,STS]` (a whole dotted
prefix: `LDG` keeps every `LDG.*`) narrow the records before the page is
cut, and the page says how many `matched`; `--as
auto|hex|u32|i32|f32|f16x2|bf16x2` shows R / UR words as numbers (the
tab's formats: shortest spellings that read back exactly, `[low, high]`
halves for the x2 formats, `"NaN"` / `"Infinity"` as JSON strings,
predicates stay words; `auto` is the tab's opcode rule, `page.py auto_format` =
`sasstrace.js autoFormat`: what the op writes when a word format can say it, an F op
f32 (FLO and a plain FSET write integers), an H op f16x2 or bf16x2 by its name or f32
when it writes `.F32`, a conversion its first type (`F2FP.F16` packs f16x2), an MMA
its accumulator, the first type after its shape; else hex. The tab types further:
"Value types" below); `--collapse-uniform` prints a record whose stored
lanes hold one word once (`uniform`, `stored_lanes`); `--compact` writes
`rows` / `columns` without indentation. Without these flags every format
is what it was. A `table` shows every lane `--lanes` (the serve's `lanes`)
lists; with no lane list it shows lanes 0-7 of the 32, says so in its first
line, and the serve's page header names them as `table_lanes`. `kernelbox.sass_trace(...)`
and `kernelbox.sass_trace_records(...)` (studio/kernelbox/python/kernelbox/
sasstrace.py) are the same two calls as Python verbs for an agent working
from a KernelBox checkout: a subprocess seam over the CLI, refusals as
`SassTraceError(code, stage)` from the CLI's error record. All three page
through `sasstrace/page.py`.

Settings: `sasstrace.first`, `sasstrace.count`, `sasstrace.ringBytes`,
`sasstrace.lanes` (the lanes the first page carries and the tab shows,
all 32 by default; a capture records every lane whatever it says),
`sasstrace.range` (`lo-hi`, or several such as `120-140, 300-310`: only
those original rows are recorded, the volume lever; one range is sent as
`range` and several as `ranges`; the SASS pane's ⚑ menu adds a range with
**SASS trace rows from here…** and then the end row, merging overlapping
ones, draws the rows as a bar on the ⚑ cell's right edge, removes one with
**Remove the SASS trace's rows …**, clears them all with **SASS trace of every
row**, and runs the trace with **Capture SASS trace**), `sasstrace.format` (a view choice: auto by type, raw hex,
u32, i32, f32, f16x2, bf16x2; the tab's format select writes it),
`trace.intFormat` (how auto shows integers: `dec`, the default, or `hex`;
the select's "auto · dec" / "auto · hex") and `trace.jumpSource` (hover,
select or no jump, the tab's jump button: what moving through records does
to the Source pane, below).

The tab's lanes box takes the same grammar as the serve (`0-7`, `0,5,31`,
`all`); anything else, including a lane past 31, is refused on the tab and
sends nothing. `load more` fetches more rows of the lanes on screen, never
an unsent edit of the box. A refused download shows its reason above the
table and keeps the loaded rows; a download still in flight when a new
capture lands is dropped.

With no capture of the function on screen, the tab opens the newest
stored run of that function by itself (once per run, like the Profile
tab's stored profile); a stored run of another function is listed, never
opened. It never changes the tab or the function under the reader, anything
shown after it asked wins, and a load dropped that way is retried on the
next list refresh. The empty tab says what a SASS trace is, how many stored captures
the picker holds, and why the capture button is off when it is. A
recorded tutorial capture leads the summary with the `recorded on <GPU>`
chip of `webui/seededchip.js` (its `seeded` block; the date is in its hover).

The table keeps its header row and its SASS and dest columns on screen
while the lanes scroll. `find` takes an opcode (a substring), a register
(`R5`, `UR4`, `P0`: the records that write it or read it, by whole name,
so R5 never matches R50; reads are counted in the source operands only, so
`LDG.E.128 R4` does not read R4 and `ISETP P0, P1, ...` writes both; an
odd register also matches the high half of a written pair (`[R2.64]` reads
R3), but a pair implied only by the opcode's type is not seen; the note
counts writes and reads, and every occurrence is marked) or `row N`; clicking a dest register follows it the same way.
The `row` column, its tips and `row N` number each row as the SASS
pane's gutter does, from 1, so the row the SASS pane, the Timeline and
the NCU profile call #19 is row 19 here too. A record's `row` in the
capture, the export and the `rows` filter stays its original row's
index, from 0, and so does every row the serve names in its notes,
warnings and refusals, such as an AR record's "value as of the wait at
row 132 (async dest of row 131)" on the row the table calls 132.

The tab joins the SASS pane both ways, always by pc: hovering a record
lights its SASS row (`kt-hov`) and a click pins it (`kt-hl`); hovering a
SASS row lights every record it produced (`st-lit`). From the keyboard the
table's region is the one tab stop: the arrows, Home and End move the focus
onto an active record (`st-act`, ruled above and below in the accent across
every cell, the sticky ones included; the row draws no focus ring of its own)
that lights its row as a hover does, and Enter or Space pins it. How to use
the rows is the record count's tip, not a line on the face. `export JSON` /
`export CSV` download the records the table shows (find applied) for the
downloaded lanes, values as the format renders them
(`kernelscope/sasstrace_export@1`). The button says `saved` (the file name
in its tip) for a moment at its own width, so the next button never moves.
The tab's controls wear the theme from the widget's own CSS, which a host
that loads only `theme.css` still gets.

**Value types** (format auto, the default). Each R, UR and
AR record is typed by the instruction that wrote it (`sasstrace.js opType`: F
ops f32, H ops f16x2 or bf16x2, D ops and `.WIDE` / `.64` results 64-bit pairs,
I, LOP, SHF, LEA, S2R and the like integers, a conversion its first type, an MMA
its accumulator, a U op as its vector twin). A row that moves bits without a type
(MOV, IMAD.MOV, SEL, SHFL, PRMT, a plain load, `HFMA2 Rd, -RZ, RZ, imm`) takes the
type the first later record's row reads the register as, before a write replaces it
(one backward pass over the loaded records, so each run of a row finds its own
reader; `readType`: an address operand is an integer, a memory descriptor
(`desc[UR4]`) a u64 pair, `R4.64`, an f64 op or a
conversion from a 64-bit type reads a pair, IMAD.WIDE's addend is 64-bit; a move, a
store's data, a bitwise op or an MMA fragment says nothing); else a data load or a
shuffle takes its sub-expression's
C++ type (the splitter's `part.dtype` through the host: `float` is f32, a pointer
u64; a constant-bank load is a parameter or a descriptor, so not those); else it is
a guess, shown as an integer and marked `i32?`. A 64-bit constant load (`LDC.64`,
`LDCU.64`) is mostly a pointer parameter that `LEA` and `LEA.HI.X` read half by
half: it is a u64 pair unless a float reader (a double or a float2 parameter) or,
with no integer reader, its part's 64-bit C++ type says otherwise. Integer readers
make it a pointer only when one takes a half through a carry (a carry out of
`IADD3` or `LEA`, a `.X` or `.EX` carry in, a `.U64` shift); plain ones read an
int2, two integers. A half nothing reads guesses its other half's type (`f32?`),
an integer when its bits are no float (a denormal or a NaN: a small or negative
integer). The type follows the register in
the dest column, and its hover says what typed it. Integers show in decimal,
addresses too (`trace.intFormat` `hex` shows them in hex). A 64-bit pair on
consecutive records of one row, one execution (`IMAD.WIDE.U32 R2`, then `R3`),
shows as the setting `sasstrace.wide` says (the table's `64-bit` select). `one value`, the default, shows the 64 bits
on the low record, whose dest reads `R2:R3`; the high record folds into that row, as an address's high word does,
and a find or a follow of `R3` finds the row. A pin on that row takes the register state after both halves, and
the exports carry both of its records. `two 32-bit halves` shows each record's own word, tagged `lo` and
`hi`, with the 64-bit value in its hover. A 128-bit load (`LDG.E.128`) always shows its four 32-bit words. A predicate shows each lane's bit
of the ballot word (§3) as `T` or `F`. "raw hex" and the word formats show every
record's words as before.

**Lanes that agree.** A record whose stored lanes all executed and hold one value
(one word, one pair, one predicate bit) shows it once across the lane columns: `U`
marks a uniform register (one value by construction), a lighter `=` a vector
register whose lanes happen to agree, and the hover says how many shown lanes.
Lanes that differ, or a stored lane that did not execute (its old value, dimmed),
keep one cell per lane. The value stays in view while the lanes scroll. Long
integers that differ only in their last digits (decimal addresses) show the
digits every lane shares once, quiet, in the first lane; the other lanes show `…`
and the digits that differ, so a column is as wide as what differs. Each cell
still holds its whole value: a selection copies it, its hover and the exports
say it.

**Columns.** `file:line` comes first and `source` after it, then `#`, `row`, `SASS`, `dest` and `active`, and
then the lanes. A click on a column's name hides that column, and a `+ name` chip over the table shows it again.
The `show source` box hides or shows both source columns, and it reads as neither on nor off when only one of
them is hidden. A drag on a header's right edge resizes its column (any lane's edge resizes every lane), and a
double-click on the edge gives it its natural width back. The page keeps both in `sasstrace.columns`, so they
survive a new capture and a reload.

**Joins to the source.** Each record shows two source columns: `source`, the sub-expression its row computes (a row with no sub-expression
of its own shows its whole source line, grey), and `file:line`, named as the SASS
pane names a row (`app_lines.js rowSource`, which the SASS gutter's hover and the
SASS search read too). Moving through records shows each row's sub-expression in
the Source pane, as hovering a SASS row does (`Panes.highlightPart`), or, for a row
with no sub-expression, its source line, as the SASS pane's line-level rows do
(`applyLineHl`, reached as `AppLive.lightLine`). The tab's jump button
(`trace.jumpSource`, the SASS and Source pane headers' button: a click steps hover,
select and no jump; select jump is the default) decides when, as the SASS
pane's `nav.jumpSass` does for its rows: a hover only with hover jump, moving the
panes to the source as a SASS row's hover does and leaving a selected SASS row's lights
alone, and a pick always, as a selection (the SASS pane then centres the picked row,
unless the choice is no jump, which lights the source and moves no pane). A row whose
sub-expression compiled to several SASS rows (an unrolled loop, a repeat) says so
after its row number, `2/8`, with the rows in the hover: it may not hold the
sub-expression's final value. All of it, and a load's C++ type, come from the host's
`subexpr(pc, sass)` (`outputpane_traces.js sasstraceSubexpr`: the listing's rows of
the row's part, span twins as one, and the row's source line, for the function on
screen only, and only where the listing's row at that pc reads as the trace's: a
capture of another build or patch joins nothing there, and its columns stay empty).

**Which build a trace describes.** The tab compares the words the capture recorded
(`sass_identity`), else its `cubin_sha256`, with the listing on screen
(`outputpane_ktime.js:captureFitsListing`, the comparison the Warp timeline uses),
never a patch number, because every source build is patch 0 again. Other bytes mark
the capture stale: a note over its records, an amber dot on the tab, a chip on its
Overview card, and no row hover, row light or source join until the bytes on screen
are the ones it measured. A build of the same words stays fresh, whatever its cubin
hash says, and each new listing is compared again. A capture or a listing that holds
nothing to compare says so and joins nothing.

**Register state.** The `state` button turns the table into one row per register:
its last write at or before the point (the pinned record, else the keyboard's,
else the last loaded), with the record that wrote it, its source and file:line (the
code a link that jumps the source), and its values as the records show them. Each lane is its
own last value: a lane not active at the last write keeps the one an earlier
record stored (marked, its record in the hover), and a pair reads as 64 bits only
while both halves are its own write. The point's own write is marked, and `‹ ›`
(side by side, before the text that changes) move the point by one record; the arrows move between registers and Enter shows
one's sub-expression. It reads the loaded records only (one linear pass): a ring
that overwrote older records and rows the trace cannot read (notes) are flagged in
its head, and the lanes are the shown lanes. In the records view a wrapped ring is
said by the headline and the warp picker (`N lost`), so the count line under them
("128 of 128 records shown") names the loss on hover only.

## 8. Measured

On a B300 (sm_103a), traced values matched the base run bit for bit: the LDG and FFMA values of small test kernels,
the accumulators a warpgroup MMA left at its wait (§3a, on an H100 and a B200 too), and the addresses of a store's
read records (`base + 4 * lane`). The vector and ustgr profiles gave the same records for the same kernel, and the
numeric gate stayed green in every run. A small ring wraps and `lost` counts the overwritten records, which the tab
shows as a band.

The costs, on a warm worker: a host-side build takes about 1 to 4 s, and a second press of the same capture builds
from the memo in milliseconds, so the whole request takes under a second. The GPU dispatch of a small kernel takes
0.3 to 0.7 s, and §2 explains why the return path, not the GPU, decides the cost of a big ring.

In a sweep of every kernel with a launch plan, most refusals were device `assert` and `printf` calls, which §1 now
follows, and programs with local calls, which the scheduler of record still refuses in their untouched body
(`sasstrace_sched_verify`, §1). A kernel whose plan was never evaluated, or is stale, no longer runs with the stored
or default launch: the run, both traces and the profile evaluate a stale TOML plan first, or refuse with the reason.
An arch-specific cubin (sm_100a) is told apart from plain sm_100 by its `.nv.compat` bit (`run.cubin_arch`), so a
trace refuses an sm_100a build on an sm_103 GPU before dispatch, naming the exact-arch rule.

## 9. Crash mode, a block and a warp, the fence

**Crash mode** (`capture_mode: "crash"`, the launch tab's "Capture mode"
setting, CLI `--capture-mode crash`) traces a kernel that faults or
hangs. It runs the traced kernel ONCE, with no base run and no numeric
gate, under a 10 s watchdog (`timeout` changes it). KernelBox reads the
trace buffer when the launch fails (`salvage.on_error`, capability
`run_cubin_salvage_on_error`, kbox_help('salvage')) or, at the watchdog,
twice while the kernel still runs (0.25 s apart) and once after the
kill. A kernel that finishes decodes as an ordinary trace.

A checked capture whose kernel faulted or hung reads no record, so its
refusal (`sasstrace_run_failed`) carries `kernel_stopped: "fault"` or
`"hang"` when the worker's own words say a launch of the kernel did
(`serve/sasstrace_ops.py:_kernel_stopped`). The page then offers crash
mode in one line, with one press that sets the mode and captures again,
on the Logs tab and on the SASS trace tab (under its note about the
earlier capture, or in its empty text);
the offer goes when the kernel, function, look, build or patch changes,
since the press captures what is on screen. The press is grey, with the
same reason, whenever the tab's own capture button is (no GPU, for one).

The document's `stopped`:

```
{trigger: "error" | "watchdog", error | timeout_s, reads: [{phase, t_s}],
 warps: [{warp, state, records, missing?, last: {seq, row, pc, sass, next, ahead}}]}
```

- `state`: `stopped` (a fault stops every warp at once), `stuck` or
  `moving` (at the watchdog: a warp whose newest record moved between
  the last two live reads is moving: a livelock, or a kernel that needs
  more time), `unknown` (at the watchdog, fewer than two live reads
  decoded), `not_started` (no status record).
- A write record follows its row, so `last` is the last row the warp
  finished. A read record (§3b) comes before its row, so when the newest
  record is a read, `last` names that row with `before: true` and `next`
  is the row itself: the warp reached it, and the read records hold its
  address. It had not run the row only where the row writes a record
  after it runs (`not_run: true`, and the headline says "reached ...
  without running it"). A store or a reduction writes none, so the warp
  may have run it and moved on, and the headline says only that it
  reached it and names the row after it, "then ..." (`hang_bar`'s STG, then the BAR.SYNC that hangs). `next` is the row after it in program order, and `ahead` the
  rows from there up to the next row that records (a store, a branch or
  a barrier records nothing). Without a branch the warp stopped in one
  of them: a hang's barrier is there. `suspects` are the memory rows of
  `ahead` (loads, stores, atomics, TMA). A CUDA error names no warp, so
  one of them is the fault only if this warp is the one that faulted,
  and the headline says "then the fault if this warp faulted". A traced
  warp may just have stopped when another warp's access faulted. In both
  kernels below the faulting access was `next`, but an unrecorded store
  can sit between the last record and the faulting load.
- The buffer is read as it was left (`decode_buffer(partial=True)`):
  records missing from a ring's window are named (`missing`), and a slot
  that still holds an older lap is dropped, where a finished trace
  refuses both.
- The ustgr profile's uniform stores do not survive a fault: on the
  B300 the same crash kept 1 of 19 records with ustgr and all 19 with
  vector (and all 19 with ustgr behind `fence gpu`). `auto` builds vector
  wherever its registers fit (§5). Where a crash-mode build ends up on
  ustgr or dead (`auto`'s fallback, or asked for) with no fence, the plan
  turns `fence gpu` on and its first warning says so. A dead record is
  four separate stores (§5), so a fault between them could pair its lane
  words with an older record's meta.

**The default warps.** A request that names no `warps` (the CLI: no
`--warps` and no `--cta`) traces every warp of block 0, up to 8
(`model.WARPS_DEFAULT`, `sasstrace_ops.default_warps`): a hand-written
kernel's block is often one or a few warps, and one warp of a larger
block hides the others. The reply carries `warps_default: true`, and
`warps_note` when block 0 holds more than 8 warps (`warps {"cta": 0,
"warp": "all"}` traces them all). A warpgroup-MMA kernel rounds the
default up to whole warpgroups (§3a).

**A block and a warp.** `warps: {cta, warp, count?}` traces warps of one
block: `cta` is its linear index or `[x, y, z]`, `warp` a warp in it or
`"all"`, `count` how many from `warp`. The serve maps it onto the global
range the prologue uses, `(x + y·gx + z·gx·gy) · warps_per_block + warp`
(ktime `_warp_index_rows`), and refuses a block or a warp outside the
launch. `{first, count}` still names the global range. UI: the "Block"
and "Warp in block" settings; CLI: `--cta X[,Y[,Z]] --warp N|all`.

**A set of warps.** `warps: {blocks: [0, 17, 40], in_block: [0, 3]}`, or
the same words as text, `"blocks=0,17,40 in_block=0,3"`, traces warps 0
and 3 of blocks 0, 17 and 40: the words the CUDA trace takes
(`warp_select.py`; [HEADLESS.md](HEADLESS.md) "Choosing the warps a CUDA trace
records"). A block is its linear index, `"40-47"` is an inclusive range,
and `in_block` defaults to `"all"`. UI: the "Block" setting takes the
text form whole, in place of a block. A set whose warps are one run of
global indices (one whole block, say) is a range and builds as one.

Any other set is a second prologue, chosen at build time (`warp_table` in
the plan, so its build has its own memo). A range's header says `{magic,
first, count, log2 ring}` and the prologue traces a warp when `its index -
first < count`, the difference being its ring. A set keeps that test and
gives every warp of the grid a 16-byte entry of its own
(`model.Layout.header`): a traced warp's entry names `first` as its index
less its ring, and every other entry holds a zero count, which no
difference is under. So the device gains one row, the `UIMAD.WIDE.U32`
that adds `16 · index` to the header's address, and the two offsets past
the header grow with it. The reply and the document carry `warps {first,
count, ids, blocks, in_block}`, `ids` being the traced warps in ring
order, and `ring.table_warps`; `sass_trace_get {warp}` takes a global
index as before.

What a set refuses: a block or a warp the launch does not have
(`warps_outside_launch`, with the valid range); more than 64 warps
(`bad_warps`); a launch past 16,384 warps, whose table would be over 256
KiB (`sasstrace_selection`); a set the read-back budget cannot hold at the
smallest ring (`sasstrace_no_budget`, with the count that fits; a range is
cut from its end instead and says so); and, in a warpgroup-MMA kernel, a
warp traced without the rest of its warpgroup (`sasstrace_selection`,
naming the `in_block` range that holds the group).

**A set by SM.** `warps: {smids: [0, 1], in_block: [0], one_block_per_sm:
true}`, or `"smids=0,1 in_block=0 one_block_per_sm=true"`, traces warp 0
of the block that runs on SM 0 and of the block on SM 1: the driver places
a block at launch, so the run resolves the set ([HEADLESS.md](HEADLESS.md) "A set by
SM" has the CUDA trace's side). The SASS trace keeps one block on each SM,
because an SM's rings are found by the SM id alone, so the request states
it: without `one_block_per_sm: true` it refuses
(`warps_one_block_per_sm_unstated`), and `blocks_per_sm` above 1 refuses
(`warps_blocks_per_sm_unsupported`; the CUDA trace keeps several).
The count of warps is the SMs times the warps traced in a block, at most
64.

It is a third prologue (`warp_table: "sm"` in the plan). The header's
16-byte entries are the range's header, then one a warp of a block, one an
SM id (1,024 of them) and one a warp of the grid (`model.Layout.sm_header`).
The prologue loads the entry of its warp in the block, which holds the
warp's rank among `in_block`, reads `SR_VIRTUALSMID`, masks it to the table
and loads that SM's entry, which holds the SM's first ring; an entry that
is not traced holds 0x40000000. The sum is the warp's ring, and the range's
own test, ring < count, sends every other warp to the original. Every warp
of the grid also stores its SM id + 1 in its own entry, traced or not.

The host reads those entries back (`model.Layout.sm_resolved`): the blocks
on a chosen SM are the blocks whose traced warps name it. One block gives
the SM's rings their warps. None leaves them empty: the document's
`warps.ids` holds null for them, a warning names the SMs, and the reply's
first page is the first traced warp's. Two or more wrote into the same rings, so
the capture refuses `one_block_per_sm_broken`, naming the SM and its
blocks, and returns no records. The reply and the document carry `warps
{smids, in_block, one_block_per_sm, ids, sms: [{smid, blocks}]}` and
`ring.sm_table`. It is built for the arches whose global ops take a plain
address (proven on sm_120a and sm_103a); an arch that reads a hidden
descriptor (sm_80, sm_89) refuses `sasstrace_arch` and says to name the
blocks. As in the CUDA trace, the SM id is read once, at the warp's start.

**The fence** (`fence: "gpu" | "sys"`, CLI `--fence`) follows each
recorded row's records with what nvcc emits on sm_103a for
`__threadfence()` or `__threadfence_system()`: `MEMBAR.SC.GPU` (or
`.SYS`), `ERRBAR`, `CGAERRBAR`, `CCTL.IVALL`. Every record is then in
memory before the kernel's next instruction runs, a faulting load
included. A release (`st.release`, which nvcc emits as `MEMBAR.ALL.GPU`
before a strong store) is the wrong tool: it orders EARLIER accesses
before that store, not our store before a later load; only the
sequentially consistent fence does that. The fence also orders the
kernel's own memory traffic, which can hide a race, and slows the traced
warp, so it is opt-in. The build's warning says it is on.

**What a crash trace shows**, on a B300, block 0 warp 1 unless noted:

| kernel | result |
|---|---|
| warp 1 loads 8 GiB past `in` | CUDA 700. The trace ends at `0xe0`, next `0xf0 LDG.E R4, desc[UR4][R4.64]`; the bad address is in the records of `0xc0`/`0xd0` (R4/R5). The same 19 records with `fence gpu`. |
| warp 1 stores 8 GiB past `out` | CUDA 700. The trace ends at `0x130`, next `0x140 STG.E desc[UR4][R4.64], R11`; the row after the store left no record, with or without the fence. |
| block 0, all warps, a barrier that never completes | Both warps stuck, last record `0xb0 FADD`; each warp's barrier is in `ahead`. |
| block 1 warp 1 (global warp 3), a spin loop | Moving; the ring kept the newest 4096 of about 10^8 records. |

KernelBox's own test adds that a plain kernel's write in the row before a bad load survives, while after a bad store
the warp runs on and its later writes land before the fault stops the kernel.
