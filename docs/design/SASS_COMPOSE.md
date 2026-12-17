# The SASS composer: one kernel linked from separately compiled SASS functions

`sass compose` builds one cubin with one kernel out of device functions that were each compiled alone, by
nvcc, in their own small kernels. It copies their SASS byte for byte, rebinds their constant-bank reads, writes a
few rows of glue that call them in a fixed order, and writes the ELF. It is built for persistent megakernels, in
which one kernel runs many components in turn. Section 9 lists the ptxas and toolchain traps that composing such a
kernel runs into.

## 1. Why compose instead of link

A megakernel linked from CUDA (whole-program ptxas or nvJitLink) lets every function's code depend on every
other function. Measured with CUDA 13.5 for sm_100a: spills spread from one function to others
that fit alone, one changed component reallocates the registers of all the others, params read through a pointer
lose their uniformity (adding extra `WARPSYNC` rows under whole-program linking), and hand-written SASS
cannot ship, because a relocatable SASS object makes ptxas drop `setmaxnreg` (C7504).

Composition removes the coupling. Each function's SASS, registers and spills are exactly what its owner built,
tested and timed in its own kernel, and nothing compiled elsewhere can change them.

## 2. The model

A composed kernel is a statically linked SASS program with three kinds of code.

| part | written by | what it is |
|---|---|---|
| the **shell** | the consumer, in CUDA, compiled by nvcc | the kernel entry: thread count, `setmaxnreg` per warpgroup, tensor-memory allocation, shared-memory size, the kernel params and the shared header. It ends each kind of warp with a call of one placeholder function (`mkc_program_<kind>`) followed by `EXIT` |
| the **programs** | the composer | one per placeholder: a short list of steps that call functions, dispatch on a word in shared memory and loop |
| the **functions** | their owners, in CUDA or SASS, compiled by nvcc in any kernel | argument-free `__noinline__` functions with their callees: components, and the consumer's runtime (the functions that fetch a record, wait for its dependencies and signal it) |

The composer knows nothing about layers, dependencies or models. Everything with run-time meaning (which record
comes next, who waits on what, which barrier separates two calls) is code in the consumer's runtime functions,
compiled by nvcc and tested like any kernel. The runtime tells a program what to call by words in shared memory,
and tells each function what its call is (its params pointer, its task) the same way. The composer is a linker: it
lays the code out, points every call at its target, merges the metadata and proves what it wrote.

```
mkc_main            the shell (nvcc's rows, kept as they are)
  ...               entry: R1, setmaxnreg, the shared header, tensor memory
  CALL mkc_program_main; EXIT        warps 0-11
  CALL mkc_program_wg3;  EXIT        warps 12-15
mkc_program_main    generated, in the placeholder's place
  [frame]
  loop: MOV Rret, 1f; CALL pre        the runtime: the next record into the header, its dependencies met
     1: if header.sel == END: break
        if lo <= tid < hi: binary search on header.sel, MOV Rret, 2f; CALL <component>
     2: MOV Rret, 3f; CALL post       the runtime: barrier, signal
     3: BRA loop
  [frame]; MOV R8, <the shell's return>; RET
pre, post, attn ... copied functions, each at its own offset, with their callees
```

### 2.1 Why the shell is CUDA and the programs are SASS

The shell holds everything that ptxas gets right and a hand emitter would get subtly wrong: the
`USETMAXREG.TRY_ALLOC` retry loop, tensor-memory allocation, the kernel's attributes and param layout. It is
configuration in the plainest form, so the template shape (threads, register caps, which warps run what) is
whatever the consumer writes. The composer only needs the placeholder calls.

The programs are SASS because CUDA glue cannot promise what the calls need: ptxas keeps values in registers,
uniform registers, predicates and convergence barriers across a call to a function it believes is small, and the
real function then overwrites them. A generated program keeps nothing across a call: after each call it reads what
it needs from shared memory again. For the same reason each placeholder call must be followed by `EXIT`, which the
composer checks, so the shell keeps nothing live across it either.

### 2.2 Why functions, not regions

A function compiled `__noinline__` has an interface that ptxas itself respects: nothing crosses it except the
return address and the arguments. A region of an inlined kernel has none, and ptxas moves code across its edges.
So the composer takes functions only, and every one is argument-free, so the return address is all that crosses.

## 3. The function contract

A function the composer copies must hold these, and `compose/contract.py` refuses by name what it cannot prove.

- **Entry.** It takes no arguments. Its inputs are R1 (the stack pointer) and the low word of its return address,
  in the register or stack slot its template's two call sites pass it in. The high word is the function's own to
  set before its `RET` (ptxas zeroes it). Whatever else it may read before writing it (a register, uniform
  register, predicate or stack slot) passes only when one call site of its template reaches it with none of those
  written on any path from the kernel's entry, by the kernel or a function the kernel calls first. At that site
  they all held whatever the launch left, and ptxas compiled the one copy of the function for that site too, so
  the function's behaviour cannot hang on them; `check` and the manifest list them (section 6). Without such a
  site the function could be taking a value its template passes, which no program does, so it is refused, even
  when each register is unwritten at one site or another: a function may read each register only on the paths
  its own call takes (thread 0 called with R20 set reads R20, the other threads called with R21 set read R21). A
  call site the walk from the kernel's entry cannot reach is refused, since it would count as writing nothing. The
  argument also needs every thread to reach that site, whatever memory holds, which the never-taken call below
  does, since a kernel param alone decides it; the composer does not yet check that of a template's call.
- **Exit.** It leaves by `RET.REL` only. It contains no `EXIT` and no `USETMAXREG`, and never moves R1: it spills
  into the frame its program allocates.
- **Params.** It reads its params through the pointer its runtime leaves in shared memory (section 4).
- **Launch.** It reads no launch geometry: no `SR_CTAID`, `SR_NCTAID` or cluster ids, no `c[0x0]` word of the
  grid, block, cluster shape or dynamic shared size, none of its own kernel's params (`c[0x0][0x380]` and up), and
  no indexed `c[0x0]` read. The driver constants that every kernel shares (the stack window, the global-memory
  descriptor, the cluster-launch word, the local window's base) are allowed; `contract.py` holds the list. The
  local window's base (`c[0x0][0x2f8]`, its high word at `0x2fc`) is what ptxas adds to a local address to make a
  generic pointer to a local array, and subtracts to go back (`cvta.local`, `cvta.to.local`). No `.nv.info`
  attribute says that a kernel reads it, so the driver cannot fill it for some kernels only, and on a B200 it held
  the same base in four kernels of different shapes, each launched three times (section 9). The array itself lives
  in the function's frame, which its program's frame holds (section 6), so a function with a local array composes
  (probe_local). Every word a load reads is
  checked, so `LDC.64 R2, c[0x0][0x37c]`, whose second word is the first params word, is refused. The allowances
  name a function's exceptions: `CTAID`, `c0:<offset>` for a launch word, `c0:cluster` for ptxas's reading of the
  cluster shape (section 9).
- **Registers.** No row names a register above the cap of a program that calls it (R(cap - 3) is the top), and
  the shell's warps hold at least that cap where they call the program's placeholder: the last `USETMAXREG` on
  every path there (a `DEALLOC`, or a `TRY_ALLOC` its `BRA.U` retries until it holds), or the kernel's register
  count where none comes first. A shell function called on the way that changes the budget, and a placeholder
  called from inside a shell function, are refused.
- **Control flow.** Every branch stays inside the function. Calls go to function entries. Indirect branches use
  ptxas's jump tables in `c[0x2]`. The analyses walk every edge ptxas emits: a conditional branch (a guard, or a
  condition operand as in `BRA.U !UP0`, `BRA.DIV UR4` and `BRA.CONV UR4`) also falls through, a guarded `BRX`
  too, a collective region (`WARPSYNC.COLLECTIVE R10, label` ... `ENDCOLLECTIVE`, which ptxas emits around
  warp-synchronous code that may run diverged, laid out as its `WARPSYNC`, body, `ENDCOLLECTIVE` and label; a
  nested region or another shape is refused) may branch to its label and go back to its start, and a `BSYNC`
  resumes where the scheduler of record pairs it (`sass_sched.cfg.bsync_resume`, read over the function's rows
  alone): at the target of each `BSSY` of its convergence barrier whose arming reaches it, where a guarded `BSSY`
  kills no earlier arming and a `BSSY` that a diverged sibling path may run first counts too, since a barrier is
  the warp's. A `BSYNC` the pairing cannot
  resolve (a path that arms nothing, a `BMOV` that sets the barrier, a target outside the function) is refused.
  ptxas allocates convergence barriers over the call graph, as it does registers, and may give a callee a barrier
  that its caller holds across the call. The caller then saves the barrier in a register and clears it
  (`BMOV.32.CLEAR R39, B2`), clears it again before each call (`BMOV.32.CLEAR RZ, B2`) and restores it before its
  `BSYNC` (`BMOV.32 B2, R39`), as probe_bmov's helpers do. The scheduler of record's pairing drops a resume edge
  at a `BMOV` into the barrier, so the refusal names that `BMOV`. Supporting it needs the pairing to carry a
  barrier's armings through the register: a `BMOV.32.CLEAR Rx, Bn` moves Bn's armings into Rx and clears Bn, and
  a `BMOV.32 Bn, Rx` moves them back, which holds only where every definition of Rx that reaches the restore is
  such a save and no callee in between writes Rx. That belongs in `sass_sched`'s pairing, which the edit gate
  reads too, not in a second pairing inside the composer (the composer's own once missed two of the scheduler's
  edges, section 9).
  A call counts as a row that leaves the caller's barriers alone, as ptxas compiles it (a callee arms other
  barriers than those its caller holds across the call); a callee that changes one is not yet refused.
- **Memory.** Neither the shell nor a template declares static shared memory (its `.nv.shared.<kernel>` holds the
  driver's 1 KiB alone), so the dynamic window starts at 0x400 in every one, where the programs and the copies
  address it. Its `__constant__` data holds no address the loader fills in (no relocation against
  `.nv.constant3`), since a copy of the bytes would lose it.

A template calls each function from two sites: where it really runs, and once more first thing in the kernel,
behind a test of a kernel param that never holds, after the `setmaxnreg` its warps run it at, and ending the kernel:

```c++
if (flags == MKC_NEVER) { asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory"); mkc_body(); return; }
```

Called from one site, ptxas bakes the return address into the callee, which then serves no other call, and the
composer refuses it. The never-run site also makes the entry rule precise: a launch would reach it with nothing in
the registers but what the launch left, and ptxas cannot prove a site behind a param test unreachable, so the
registers the template may have set at every call site are the few that site's rows write. With both sites after
the template's setup, a significant share of real-world functions can get refused for registers the setup writes and the
liveness over-reads. The fixtures' templates (`tests/compose/fixtures/mkc.cuh`) keep an older two-site form,
`MKC_CALL2`, whose functions read nothing their setup writes.

### 3.1 What the liveness reads exactly, and the read it refuses

The entry rule is as good as the liveness under it (`compose/live.py`), which reads each row through the scheduler
of record's register reading. That reading is made to order rows, so it may name more than a row's values depend
on. Here an over-read either refuses a correct function, whose template happened to write what the reading names,
or adds a false entry to `may_read_before_writing`, among which a real one hides. Three shapes are read more
exactly, each in one place of `live.py` that every analysis reads rows through, and one read is refused by name.

- **R2P** (`live.exact`). `R2P PR, Rn[.Bk], mask` sets each predicate Pi whose bit i the mask's low seven bits
  set to bit 8k + i of Rn, and leaves the other predicates as they were (measured on sm_120a). The scheduler of
  record reads all seven predicates too, because the move reads the bank at issue and a predicate write still in
  flight then is lost. That orders rows and moves no value, so the composer reads Rn and the guard, and writes the mask's predicates. The
  argument does not need the unselected predicates kept: the selected ones are bits of Rn alone, and the composer
  counts no unselected one as written, so a later read of one stays a live-in either way. The timing stays the
  scheduler's, which reads every program junction (section 8). A mask in a register (`R2P PR, R5, R6`) and a mask
  with a bit above bit 6 (`R2P PR, R5, 0xff`) keep the scheduler's reading, which refuses them: ptxas emits neither,
  and the bits above bit 6 were measured on sm_120a alone. Before, every predicate outside the mask looked read
  before written. probe_exact's two forms test four bits of a word's byte 0 and of its byte 1 (`R2P PR, R5, 0x1e`
  and `R2P PR, R5.B1, 0x1e`), and the old reading listed all seven predicates as read before written.
- **An indexed constant load** (`live.exact`). `LDC.U8 R16, c[0x0][R16+0x40]`, ptxas's read of
  %locality_domain_id (the indexed `c[0x0]` read the contract allows, `contract.py`), indexes the bank by the one
  32-bit register R16, as NVIDIA's own disassembler shows: `nvdisasm -plr` marks the next register not in use at
  every indexed LDC of the fixtures, the byte loads and a jump table's `LDC R2, c[0x2][R0+0x10]` alike. The
  scheduler of record reads a 32-bit or 64-bit load so, but its reading of a byte load (rw_synth's `LDC.U8`) names
  the next register as well. So the composer reads the index and the guard of every indexed LDC, and writes the
  destination, two registers for `.64`. probe_exact reads the domain first thing, where the old reading
  had the function read the register after the index.
- **An elected lane's uniform write across a convergence region** (`live._warp_writes`, `live._region`). An
  `@P R2UR` writes its uniform register for the warp when an unguarded `ELECT P, URZ, PT` comes before it with
  only rows between that every lane that ran the ELECT runs too, P left alone (section 6, step 2). ptxas also
  compiles an elected lane's proxy fence before its bulk copy (`@e fence.proxy.async.global`) as a branch around
  the fence: `ELECT P0`, `BSSY.RECONVERGENT B0`, `@!P0 BRA`, `FENCE.VIEW.ASYNC.G`, `BSYNC.RECONVERGENT B0`, then
  the copy's R2URs. A BSYNC waits for every lane its BSSY armed. So when no edge enters the region but through its
  BSSY and none leaves but through its BSYNC, and no row inside writes P, leaves the warp (a call, an exit) or
  regroups the lanes (another `BSSY` or `BSYNC`, a `BREAK` or `BMOV`, which take a lane out of a barrier, any
  `WARPSYNC`, a collective region), the elected lane runs the R2UR together with the lanes that ran the ELECT,
  P still set. ptxas relies on the same: it reads the copy's operands from those registers unguarded. The rule
  takes only an unguarded ELECT. An `@P0 ELECT P1` (ptxas's loop that moves each lane's operands in turn, and
  probe_elect's lane form) writes no P1 at all when P0 is clear in every lane, so its R2URs stay maybe-writes, as
  do R2URs past a join or a nested region. probe_fence is probe_elect's copy with the fence; its template writes the
  R2URs' registers before both its calls, so it was refused before the rule.
- **A try-wait's predicate read with its caller's value** (`live._stale_wait`). ptxas 13.5's whole-program
  compile may split an mbarrier wait loop: the first try writes P1 (`SYNCS.PHASECHK.TRANS64.TRYWAIT P1`), the
  retry loop writes P0, and the join after them reads P0, which on the fast path holds whatever the function's
  caller left (fuzz seed 804, probe_wait's split form; the same source compiled relocatable writes P0 on both
  paths). The never-taken site cannot vouch for such a read, since the function then really depends on its
  caller's P0, and neither can a caller that writes P0 before the call: the join then takes that caller's value.
  So the defect belongs to the function that holds the try-wait, and each function of a tree is judged at its own
  entry: a read of a predicate that a try-wait of the function writes, and that the function's entry value may
  reach too, is refused by name, whatever its callers write first. A walk forward from the function's entry
  carries, for each predicate its try-waits write, which of those writes and the entry's value may reach each row,
  each with the guard that holds wherever it reaches: a try-wait under `@P2` reaches only P2's lanes, a value
  passes it, or any other write of the predicate under `@P2`, only in the others (ptxas writes a 64-bit add's
  carry under the guard that its high word's add reads it under), and a guarded branch's taken and fall-through
  edges each hold their own guard. A row that may write P2 (a compare, an R2P, a call of a function that may)
  ends the guard. The walk also carries the predicates known to hold a constant on every path to a row: a write
  that sets one in every lane, as the liveness reads it (`PLOP3.LUT P2, PT, PT, PT, PT, 0x80, 0x8`, which ptxas
  emits before an elect loop), adds it, any other write of it removes it, and a join keeps the constants all its
  paths agree on. A row whose guard a known constant decides runs in every lane or in none, so a try-wait under
  `@P2` after that PLOP3 writes in every lane, and a branch edge a known constant rules out is not followed. The
  constants are kept apart from the guards, since a guard says which lanes a write reaches and a constant says what
  every lane holds: a constant once made the condition of a fact hid the guard of a later branch from it. Each
  predicate a row reads is judged by its own writes, and a call reads what its callee reads first. For each
  predicate and guard a row keeps the entry's value and the first try-wait whose write the walk brings it, which is
  all a refusal needs, and the refusal names a try-wait that reaches the read and the function that holds it. So
  each row changes a few times, however many try-waits and rows there are and in whatever order the walk meets
  them: with 8,192 guarded try-waits and 8,192 reads, live_ins peaks at the liveness's own 58 MiB (tracemalloc),
  where a rule that kept every try-wait ran out of 768 MiB at 2,048 of each, and 2,048 try-waits that reach a
  join of 2,048 rows one by one, after the walk has gone past it, take 0.22 s against the liveness's own 0.13 s,
  where keeping the lowest try-wait took 26 s. The rule is narrow on purpose.
  A one-shot test of the phase (`SYNCS.PHASECHK.TRANS64`, mbarrier.test_wait, probe_wait's once form) counts as no
  try-wait, since ptxas uses one to select by design (`PLOP3` sets P0 false, `@P2 SYNCS.PHASECHK.TRANS64 P0`, then
  `VOTE.ANY R6, PT, P0`), and another write that reaches the read beside a try-wait's is no reason to refuse (an
  `ELECT P0` inside a full-mask collective region after a wait loop, whose P0 reaches the read only along the
  region's edge to its label). Its limits:
  - It refuses two shapes that are correct as far as is known. The first is that `ELECT P0` region inside a loop
    that the try-wait closes, read after the region. The scheduler of record reads the region's edge to its label
    as the path of a warp that has not converged, which skips the ELECT, so that edge carries the entry's P0 and,
    around the loop, the try-wait's to the read. A full-mask region may well always run its body, but
    that is a claim about the hardware that no test checks yet. The second is a read guarded
    by a second computation of the predicate that a branch around the wait tested, since the walk matches a guard
    with a branch only when both name one predicate.
  - It misses a fast path that takes a stale value from an unrelated write inside the function, and a try-wait in
    a callee whose write reaches its caller's read. No such shape has been seen.

## 4. Params and constants

**Params through a pointer in shared memory.** A function reads its params through a pointer, which it reads
from a fixed word of the shared header with a volatile load, so ptxas cannot fold the template's own pointer into
it (the fixtures' `tests/compose/fixtures/mkc.cuh` and `probe_elect.cu`):

```c++
template <class P> static __device__ __forceinline__ const P* mkc_params() {
  return *reinterpret_cast<const P* const volatile*>(mkc_smem + MKC_ARG);
}
extern "C" __device__ __noinline__ void mkc_body() {      // argument-free
  const elect_params* p = mkc_params<elect_params>();
  ...
}
```

The template kernel stores the address of its own `__grid_constant__` params there before the call, so it runs
alone, in KernelScope too, with nothing special. In the composed kernel the runtime stores each record's params
pointer there. A program then calls a function the same way for every record, and one copy of each function
serves every call of it.

Params stay in global memory on purpose. A constant bank cannot hold a persistent kernel's params for a whole
step, because hundreds of calls' params can outgrow the 64 KB of `c[0x3]` and the 32 KB of kernel params, and some
components hand an address inside their params to TMA (a GEMV's tensor map), which must not be shared memory. A
first version of the composer rebound `__constant__` params per call with cursor registers; it needed a free
register in every body and a copy per block when none was free, and it is gone.

**Measured fact.** On sm_100a with CUDA 13.5, constant-bank operands appear only in `LDC` and `LDCU` across the
composed template corpus: no other instruction reads `c[...]` directly. So moving a constant read
is always a change to one row, never a new row. The composer refuses any other constant operand by name.

**What compose does to each constant read**, by bank:

| bank | what the function reads | compose |
|---|---|---|
| `c[0x0]` | driver constants below 0x380 | kept; refused if not on the allowed list |
| `c[0x0]` | its kernel's params (0x380 and up), or any indexed read | refused |
| `c[0x2]` | its jump tables | its unit's tables are copied once into the composed kernel's `c[0x2]`; the row's offset moves with them |
| `c[0x3]` | its unit's `__constant__` data | copied once per unit into the composed `c[0x3]`; the row's offset moves |
| `c[0x4]` and others | global-address words and the rest | refused in v1 |

## 5. The compose spec (`sass-compose/spec@1`)

The consumer writes the spec. Paths are relative to the spec's directory.

```json
{
  "schema": "sass-compose/spec@1",
  "arch": "sm_100a",
  "shell": {"cubin": "shell.cubin", "kernel": "mkc_main"},
  "functions": {
    "attn": {"cubin": "attn.cubin", "symbol": "mkc_body"},
    "pre":  {"cubin": "runtime.cubin", "symbol": "mkc_pre"},
    "post": {"cubin": "runtime.cubin", "symbol": "mkc_post"}
  },
  "programs": {
    "main": {"placeholder": "mkc_program_main", "cap": 160, "steps": [
      {"loop": [{"call": "pre"},
                {"exit_if": {"at": 144, "equals": 4294967295}},
                {"dispatch": {"select": 144, "threads": 152, "table": {"7": "attn"}}},
                {"call": "post"}]}]},
    "wg3": {"placeholder": "mkc_program_wg3", "cap": 32, "steps": []}
  }
}
```

- `functions` names each function by its cubin and symbol; the composer takes its callees with it. `allow` lists
  contract exceptions for one function. `walk` (`{"every": 1024, "parts": 1}`, both optional) gives its unit the
  landings of an instruction-cache walk, one at most `every` bytes after the one before, in `parts` chains
  (section 11); two functions of one unit that ask for different walks are refused.
- A program replaces its `placeholder` and runs at `cap` registers. Its `steps` are, in order:
  - `call`: call the function;
  - `dispatch`: the threads in `[lo, hi)` (the u32 pair at shared byte `threads`) call the function the table
    gives for the u32 at shared byte `select`, found by a search of range tests (section 6.1); a selector the
    table does not hold calls nothing; the other threads call `others`, if it is named. `weights`
    (`{"7": 120, ...}`, optional) gives each selector's expected calls per launch, a number from 0 (one it leaves
    out weighs 0), and the search is then the one of least expected cost for that mix;
  - `exit_if`: leave the loop when the u32 at shared byte `at` equals `equals`;
  - `loop`: repeat its steps, which hold at least one `exit_if` (one level only);
  - `walk`: `{"fn": F, "part": at, "per_warp": stride}`: branch through the chain of landings that the u32 at shared
    byte `at` (`+ stride * warp`) names, of the unit of `F`, a function a program calls and that asks for a walk;
    a part it does not have walks nothing. A walk runs none of the function's rows, so it is no call of it.
- Shared bytes count from the start of the dynamic shared window, where the shell keeps its header.
- `ptx` (optional) maps a cubin, the shell's or a function's, to nvcc's own `.ptx` of it. ptxas embeds a cubin's
  PTX without the `.loc` lines that place each PTX line in its source, so the composed cubin carries this text in
  its place, line for line, and a reader of the PTX maps it to source as it would a build's. A text that is not
  the PTX the cubin was built from is refused (cudaparsers/EDITING.md section 6e).
- The loader refuses a key it does not know or one that is missing, a key written twice, a number that is not an
  integer, a selector written twice (`"1"` and `"0x1"`), a `threads` pair not on 8 bytes (the program loads it
  with one `LDS.64`), and weights for a selector the table does not hold, a weight that is not a number from 0, or
  weights that are all 0.

The output is the cubin, a manifest (`sass-compose/manifest@1`: where every program and function copy sits,
its source, its return convention, what it may read before writing it, and its symbols) and the programs'
listing (`<cubin>.programs.txt`): a line for each step of each program, which the line table gives each
generated row, so the programs' rows map to a source like the copied ones.

## 6. What compose does (`compose/link.py`)

1. **Load.** Read the shell and every function's cubin. Find each function and, transitively, its callees
   (`kerneltools.sassedit.linked.functions`, CALL.REL targets). The composer copies all of a template's functions
   as one block, its **unit**, because ptxas may interleave two functions' callees.
2. **Check** each function. The analyses walk each function of its tree once, backwards, and read a call through
   the callee's summary (what it needs at entry, may write and surely writes):
   - where its return address comes from (`live.return_sources`: back from every `RET` through copies, spills and
     fills of any width, and calls; a holder written by a literal is a baked return, and one written in any other
     way, or under a guard, or across a call that may write it, is refused);
   - its live-ins (`live.live_ins`): registers, uniform registers, predicates and stack slots (`S<offset>` off R1,
     which no function moves, so a slot names the same word in a function and its callers; a load the walk cannot
     place reads every slot). The liveness reads guards: a write under `@P0` leaves its register live before it
     only while P0 is clear, and a constant predicate write settles what hangs on that predicate (ptxas sets P0
     before each loop that moves a per-thread value into a uniform register under `@P0`). A uniform register is
     the warp's, so `@P0 R2UR UR8, R4` writes UR8 when P0 holds in any lane that runs it, and it counts as written
     when an `ELECT P0, URZ, PT` (ptxas's elect.sync, whatever its mask), which sets P0 in exactly one of the lanes that run it,
     comes earlier in the row's block with no row between that writes P0, calls, exits, or is left or entered by a
     branch, or is a `WARPSYNC` other than `.ALL` (`.EXCLUSIVE` may run a subset of the lanes; `WARPSYNC.ALL` and
     `BSYNC`, which wait for other lanes, only add lanes). That is how ptxas moves the elected lane's operands of a bulk copy before the
     unguarded `UBLKCP` that reads them (probe_elect), also past a convergence region all those lanes leave
     together (probe_fence, section 3.1). Any other lane predicate keeps its guard (section 9 has ptxas's shapes): a compare of the lane
     id, an ELECT's predicate that a row rewrites, an `@P0 R2UR` past a branch or a join. An R2P and an indexed
     LDC are read by their values, and a try-wait's predicate read that the function's entry value may reach too is
     refused (section 3.1). Where ptxas computes one
     predicate twice it still over-reads, so the contract accepts the live-ins, and reports them, when one call
     reaches the function with none of them written by the template's kernel or a function it calls first
     (`live.template_writes`, a forward walk over the kernel's own rows that reads each call through the callee's
     may-write summary, gives each call's set);
   - the rest of the contract.
3. **Lay out** the text: the shell's rows without its placeholders, then the programs and the walk entries, then
   one copy of each unit a program calls into, each at its old offset modulo 128 bytes, a walked unit with its
   landings between its rows (section 11).
4. **Relocate each unit.** Its branches, calls and jump tables move with it unchanged (each is relative to its own
   row, or to the kernel's start for a jump table read by `BRX`, whose own field is relative to its row). Re-encode
   its `RET.REL` fields (relative to the kernel's start) and its baked return addresses by the copy's displacement,
   and move its constant reads (section 4), by decoding each row to text, rewriting the operand, and assembling it
   with its own control word, all rows in one batch. In a walked unit every PC-relative operand (a branch, a
   `BSSY`, a call, a `WARPSYNC.COLLECTIVE`), return, baked return address and jump-table entry also names where
   its row went past the landings.
5. **Emit the programs** as SASS text, assembled the same way (section 6.1 has the rules and their costs). Every
   `CALL` waits on all six scoreboards and every return lands on a `WARPSYNC.ALL` that waits on all six too, so no
   function inherits an open scoreboard or a diverged warp, and none leaves one behind. The program's frame is the
   largest frame of what it calls. Its own registers (the selector, the thread range, the thread index and the
   per-warp index) are the lowest that no function it calls takes its return address in (section 9). Each
   generated row needs evidence that the SM runs it: a row the assembler gives any legality advisory is refused,
   and so is one whose variant with its modifiers no real compiler emits on the arch (sass-isa's corpus
   attestation, `tools/corpus_attest.py`, 117 million ptxas rows on sm_100a) unless silicon has measured its form
   legal (`sass_legality`). A copied row keeps the form ptxas chose. Labels live apart from the spec's names, so no
   program kind or function name can capture another's.
6. **Write the ELF** with `cuda-edit compose` (section 7).
7. **Verify** (section 8) and write the manifest.

### 6.1 The programs' rows: rules and costs

A record pays its program's rows between the runtime's call that leaves its selector in shared memory and its
function's first row, and pays them cold when a large function has evicted them, so the programs are built to be
short, to take few branches and to touch few 128-byte lines.

- **Stalls.** Each program row's stall is the least the scheduler of record accepts (`link.settle`): the
  scheduler's junction solve (`Scheduler.required_stall`, every floor whose path crosses the row, the other stalls
  held) sets the rows back to front from 15, then front to back, so each ends at the least the others leave it;
  then each set-to-wait window (S7) short of its cycles takes them on its last row, and the rows are solved again
  above that. Its floors on sm_100a that the programs meet: a compare to the branch that reads its predicate 13
  cycles, a compare to the compare that reads its predicate 4, `ULEA` to the `LDS` that reads its base 9, `UMOV` to
  `ULEA` 2, a branch to a compare that rewrites its predicate 5, a `MOV` to the `STL` of its register 5, a `MOV` to
  the `RET` that reads it 4. The one rule the scheduler cannot give is a call's: it cannot see the callee, so the
  return-address `MOV` before a `CALL` keeps a stall of 7 and the `CALL` 5, as at every call site of ptxas's in the
  fixtures' templates, whose callees were scheduled for that (12 cycles from a caller's last register write to the
  callee's first row). A walk entry's rows keep their own stalls, which hold floors across the landings that its
  rows alone cannot show (section 11). `test_every_program_stall_is_the_least_the_scheduler_accepts` cuts each
  stall above its least by one and needs the scheduler to find a hazard. Without the scheduler bundle a link
  refuses by name.
- **Bursts.** A dispatch's tests compare the selector into their own predicates, P0 to P6, one after another, and
  then branch in order, so the 13-cycle wait from a compare to its branch is paid once a chain of tests rather than
  once a test, and no compare waits on a branch that read its predicate. An exit_if just before a dispatch on the
  same word joins its first burst, its branch first, so the loop leaves before any call.
- **Held registers.** What the program's registers hold is kept as the rows are written: the shared window's base
  in UR4, the thread index and which word the selector register holds. A step reuses them on the path it falls
  into, until a call (which may write every register) or a label another row branches to ends them, so an exit_if
  and the dispatch after it load the base and the word once. `test_a_held_register_is_read_only_where_every_path_loaded_it`
  checks, along every path of the generated rows, that each register a row reads was written since the last call,
  and two tests show it and the search's own run catch a reuse across a call and across a label.
- **The search.** The table is searched by range tests (`sel >= key` or `sel < key`) down to an entry, whose own
  test (`sel != key`) is left out where the tests above it leave the key the only value, as for every entry between
  two neighbours of a dense table. Without weights the tree is the balanced one, its left sides falling through. A
  dispatch may weight its selectors (`weights`, expected calls per launch); the tree is then the alphabetic tree of
  least expected cost per call (`link.plan_search`, Knuth's dynamic programme over the table's intervals, cubic in
  its entries), in a model where a test costs 1 and a taken branch 5 more (a burst's compare and branch take about
  2.5 cycles; a taken branch starts a new burst, whose first branch waits 13 for its compare). The other shape, a
  hot-first prefix of equality tests followed by the balanced search, costs more in the same model, so it is not
  built: on the synthetic kernel's mix below, the best such prefix (every entry an equality test, hottest first)
  costs 10.18 a call, against 9.95 for the alphabetic tree and 19.02 for the balanced one. One equality test of the
  hottest entry before the alphabetic tree would cost 9.82, 1.3% less, too little for a second kind of node. The
  manifest records each search (`programs.<kind>.searches`): each entry's tests and taken branches, and their means
  under the weights (equal weights without them).
- **Layout.** Each search's fallthrough chain from its root follows the dispatch's loads, so the busiest entry runs
  no taken branch before its call; every other subtree is a chain of its own in the search's cold region, which
  goes after the threads outside the range's call and before the dispatch's landing, so that every call's first
  landing after it is the one it returns to (verify's rule, section 8). The layout does not yet look at line
  boundaries: no straight run of rows is moved to start a line. On the synthetic kernel below, each selector's path
  from the landing after the runtime's call to its function's `CALL` touched 4 to 7 lines before these rules (6.11
  on average over the records), 3 to 7 without weights (5.36) and 4 to 7 with them (4.73); the busiest selector's,
  172 of the 512 records, went from 7 lines to 6 and 4.

Measured on the fixtures' main program (the scheduler's stalls as written): from the landing after the runtime's
call to the function's `CALL`, 19 rows and 49 cycles, where the hand-set program took 23 rows and 123 cycles. On a
synthetic kernel of 24 components on a B200 (three of them 48 KB of code; 512 records over 4 CTAs drawn from a Zipf
mix of exponent 1.2; 4 interleaved runs each, every output bit-equal to nvcc's whole-program build of the same
dispatch), the cycles from a record's selector becoming visible to its function's first row fell from a median of
486 (p10 to p90: 442 to 721) to 357 (317 to 593) without weights and 311 (262 to 585) with each selector weighted by
its records; after a 48 KB function, from 544 to 377 and 334. Per record, from the landing after the runtime's call
back to that call, the static cost went from 36.5 rows, 223 cycles, 5.9 taken branches and 7.1 lines to 33.1 rows,
92 cycles, 4.0 taken branches and 6.7 lines with weights.

What it costs a compose: the solve, and the scheduler's engine loads before verify rather than at its end. Loaded
beside the decoder's server (337 MB) it pushed a compose past 2 GiB, so `build` links with the programs unsettled,
decodes every row it wrote (`verify.written_texts`, which verify then reads in place of decoding them again: a
settled word differs only in its stall and yield), parks the server, and only then settles (`link.settle`). Over
the fuzzer's composed cases of seeds 750 to 849 (SASS_COMPOSE_FUZZ.md) a compose took 11.13 s at the median against
10.81 s with the composer just before these rules, and its memory peaked at 1,615 MB at the median, against 1,589
MB. On a synthetic composition of 145,720 rows (the synthetic kernel above with 36 components of about 4,000 rows
each, no weights), the compose's cgroup (`memory.peak`) peaked 2 to 30 MiB above the composer before these rules,
in three interleaved pairs: the solve costs a little memory, and parking the server keeps it under the 2 GiB cap.

A program cannot yet warm its own rows the way a walk warms a unit (section 11): a walk's landings are a unit's,
placed and relocated with its copied rows and checked by `verify.walk_problems` against the unit's source. Warming a
dispatch would need landings among the generated rows (one before the dispatch's first row reaches its whole
fallthrough chain, about 1 KB the fetcher brings after a taken branch), a walk step that names a program rather
than a function, and verify's walk checks over generated rows.

## 7. The ELF writer: `cuda-edit compose`

`cuda-edit rewrite_kernel` remaps rows of the kernel it rewrites. Composition takes rows from other cubins, so it
has a verb of its own, `cuda-edit compose <spec.json> <out.cubin>` (`cuda-edit/compose@1`, cudaparsers/EDITING.md
section 6e). The Python side gives it the final text and a list of pieces, each a range of the composed text and
where it came from (the shell, another cubin's kernel at an offset, or new). The verb:

- writes `.text.<kernel>` and the kernel symbol's size, and a local FUNC symbol per piece that names one: each
  program under its placeholder's name, each copied function as `$<kernel>$<copy>.<function>`;
- writes `.nv.info.<kernel>`: the shell's records for the shell's own rows, each piece's offset-bearing records
  (every `nvinfo::offset_layout` kind) moved by the piece's displacement, and the kernel-level attributes merged by
  rule (counts take the maximum, flags such as `SW_WAR` take the union, attributes that must agree are refused
  when they differ, and an unknown attribute is refused);
- writes the constant sections the Python side built (`.nv.constant2.<kernel>`, `.nv.constant3`) and the stack
  sizes;
- writes the line tables: each piece's rows from its own cubin's `.debug_line`, with its files (full paths) and
  inlined-call names merged into the shell's, so `nvdisasm -gi` gives every copied row its function's source line
  and inline chain, and each program's rows on their lines of the programs' listing;
- writes `.nv_debug_ptx_txt`: the shell's PTX, then each source cubin's, nvcc's own text where the spec's `ptx`
  names one;
- empties the Mercury sections, which would describe the shell's old code.

A copied piece that `continues` a function (its symbol) carries on the rows of the copied piece before it, past
new rows between them: a walked unit's function is cut by its landings into a run of such pieces, whose symbol,
offset records, jump tables and call frame (its address range, and each location its instructions advance to)
span the run (EDITING.md section 6e).

## 8. Verification (`compose/verify.py`)

Static, on every compose:

- the composed `.text` holds exactly the rows the composer laid out;
- every row the composer wrote (the programs, each copy's rewritten rows, the shell's retargeted calls) decodes to
  the text it asked for, so the assembler is never trusted row by row; every other row holds its source cubin's
  bytes and reads as its source's decode read it, so the kernel is never decoded twice;
- control flow closes over the whole kernel: every `CALL.REL` lands on a function's first row and each program's
  call on the function it means, each program call's setup (the `MOV`s and stores just before it, run in order,
  a store holding what its register held) leaves every register and stack slot of its function's return
  convention holding the call's own landing row (the first after it), every `RET.REL` is relative to the kernel's
  start, and every branch target (`BRA` in each form, `BSSY`, `WARPSYNC.COLLECTIVE`) and jump-table target stays
  inside its innermost function;
- each copied row that reads its unit's jump tables or `__constant__` data is its source row with only its
  constant offsets moved (the same bank, index register and everything else), and reads the same bytes as its
  source row, from its offset to the bank's end, since an indexed read may reach any of them; a read that starts
  past its source bank's end is refused;
- each program meets the scheduler of record's floors (`sched.verify_emitted`) and its scoreboard rules along
  every path (`sched.verify_written`, which runs `Scheduler.verify_barriers`, rules S1 to S7, on the words as
  written), so a row that waits on a scoreboard less than 2 cycles after the row that set it (S7), a pair the
  floors let through, is refused by the scheduler's own rule rather than by a copy of it;
- a walked unit, from its composed rows: its rows without the landings are its source rows, text and control word,
  with each code address moved, each landing has the one control word a landing may have, each walk entry runs
  all of its rows in order and between them only its own landings, and the scheduler of record, following every
  jump table, finds nothing in each function tree's rows with the landings that it does not find without them,
  and follows every transfer there (section 11);
- line attribution: every location `nvdisasm -gi` prints before a copied row (an inlined row's frames on lines of
  their own, innermost first) equals its source row's. nvdisasm prints a row's locations only where the innermost
  frame's file or line changes (KernelScope's `lineinfo_split/twin_listing.py` states its printing rules), so
  each listing shows every row's own innermost frame but the outer frames of the last locations it printed. Before
  the first row of a piece that both listings print locations at, those can be different rows' (the piece
  before's in the composed listing, the source's row before in the source's), so there only the innermost frame
  is compared; from that row on both show the same locations. `cuda-edit compose` starts each piece with the row
  in effect at its source offset, so the line table itself carries the right frames there (for example, trap stubs that
  ptxas gave no line rows of their own, after a piece whose last innermost frame is the same inline helper). Each
  generated row reads its own line of the programs' listing.

Two of these checks still trust the composer where they could check it: a call's setup is taken to run
from its first row, with no branch into it, and a copied row's bank-0 offsets are not compared with its source
row's, since the composer never rebinds bank 0.

Verify stops the decoder's server (`sass_client.park_idle`, about 335 MB on sm_100a) before nvdisasm lists the
composed kernel, and lists it without keeping it, so even a very large multi-unit compose fits inside a 2 GiB
memory scope. `build` parks the server earlier, before `link.settle` loads the
scheduler's engine, and verify reads the rows the composer wrote from `verify.written_texts` (section 6.1).

On a GPU, the fixtures' composition runs its records and compares each function's output with its own template
kernel's. Cluster, tensor-memory and fence cases are still to add.

## 9. Traps in a composed kernel (CUDA 13.5, sm_100a)

- `RET.REL`'s field is relative to the kernel's start, so a copied function must have it re-encoded; unchanged it
  returns to the wrong place (CUDA error 715). Baked return addresses (`MOV Rx, <offset>`) move with the copy.
  Check every relocated value, not just its opcode.
- ptxas puts a callee's spill slots in the caller's frame, addressed from R1. The composed kernel's stack must
  hold the deepest call chain's frames.
- A 512-thread kernel enters at 128 registers. A function needing more is reachable only after the shell's
  `setmaxnreg` raises its warps.
- `barrier.cluster` compiles to a test of the cluster-launch word `c[0x0][0x36c]` with a fallback to `BAR.SYNC 0`,
  so a composed kernel whose bodies use cluster barriers must always be launched with a cluster dimension, and its
  ELF carries no compile-time cluster dims if it launches with clusters of different sizes.
- The driver rewrites rows that some `.nv.info` lists name, for its SW_WAR workarounds, so a wrong list can corrupt
  code silently. Remap every list and refuse an attribute kind the writer does not know.
- A TMA read is not ordered after generic stores by another CTA, or by the previous body on the same CTA, without
  `fence.proxy.async.global` on the consumer's side after it has seen the dependency met. That fence is the
  consumer's helper's job.
- Bodies bake their shared-memory base (`UMOV UR4, 0x400`), so in v1 every body's region starts at the same byte.
- ptxas's output depends on the source path (internal names hash it). Build reference cubins at the same path.
- A header that defines `__launch_bounds__` away (as a shim for another engine's kernels may) leaves a template
  kernel compiled after it with no launch bounds: ptxas cannot tell the register count at entry and drops every
  `setmaxnreg` (C7508), so the function gets 128 registers, not 160. A template spells the attribute itself
  (`__attribute__((launch_bounds(512, 1)))`), and a template build should refuse a C7508.
- The scheduler of record lets a `CALL` whose callee it cannot see return to any row of the program it checks,
  so a return-address `MOV R2` before one call and the next dispatch's `LDS.64 R2` were a write-after-write it
  could not clear (spacing 10 cycles, floor 23). Composed functions can take their return addresses across many
  registers (R0, R2, R4, and more), so each program picks its own registers clear of all of them. The
  programs return to the shell through R8 for the same reason.
- A scoreboard is set a cycle after its row issues, so a row that waits on it and issues one cycle later does not
  wait. The programs once gave an `S2R` or an `LDS` a stall of 1 before the row that read its register,
  which then read the register's old value: an `exit_if` built a shared-memory address from a stale thread index
  and trapped (CUDA_EXCEPTION_27, an invalid shared read under memcheck), while the scheduler of record's floors
  reported the program clean. ptxas never schedules such a pair, for a write scoreboard or a read one, except
  after a `USETMAXREG.DEALLOC` at stall 0, and on a B300 a read scoreboard set at stall 1 and waited on by the next
  row gave wrong results 200 times in 200 (`sass-isa/tools/stall/barrier_selfcheck.py`). The
  scheduler of record states the rule as its S7, so the composer stalls through every window it names
  (`link.settle`) and verify runs its `verify_barriers` over each program. Without the scheduler bundle a
  link refuses by name ("the scheduler of record cannot give the programs' stalls"), and
  `test_link_stalls_its_programs_through_every_set_to_wait_window` asserts that refusal in the cpu tier, so no
  link writes its rows' own stalls.
- ptxas may emit a small `__noinline__` function as a bare label with no FUNC symbol, which the composer cannot
  name. A runtime keeps few, larger functions.
- `LDCU` at `c[0x3]` offset 0 assembles only as `c[0x3][URZ]`, and at any other offset only without the `URZ`.
- The silicon-legality data marks `LEA R5, R5, RZ, 0x3` "mixed", so a per-warp step scales the warp index with
  `SHF.L.U32`, whose RAW floor to the `LDS` that uses it is 9 cycles. Silicon has measured `ISETP`'s `.AND` forms
  but not its `.OR` ones, so the dispatch's range test is `lo <= tid` and `tid < hi`.
- `nvdisasm -gi` prints a row's locations only where the innermost frame changes, so a listing of a composed
  kernel can show a piece's first rows under the previous piece's outer frames although the line table is right
  (section 8). Read the table, or the first location printed inside the piece, before blaming `cuda-edit`.
- The composer once paired each `BSYNC` with its barrier's armings by its own reaching definitions. It missed two
  edges the scheduler of record has (a guarded `BSSY` does not kill the arming before it, and a diverged sibling's
  re-arming counts), so it now asks the scheduler, whose pairing can add resume rows that the composer's
  own missed. Asking runs the scheduler's classifier over the function's rows, which was slow while each of a
  tree's analyses built the tree's functions again, so `link.inspect` now builds each one once for all of them
  (`live.kept`).
- ptxas reads a cluster-shape word through a uniform register too (`CS2R.32 R2, SR_CgaSize; IMAD R2, R2, -0xa0,
  RZ; R2UR UR4, R2; ...; LDCU UR4, c[0x0][UR4+0x2cc]`), with unrelated rows between, so `contract.indexed_c0`
  follows the index's definitions back through its block.
- A function may read the local window's base (`c[0x0][0x2f8]` and `0x2fc`, section 3), because the driver writes
  it alike for every kernel: `tests/compose/fixtures/local_window.cu` reads it in four kernels of different shapes
  (128 to 1024 threads, 100 KiB of dynamic shared memory, clusters of 2), each launched three times, through
  `cvta.to.local` of a generic pointer to a local array. On a B200 with CUDA 13.5 all twelve launches read the
  same base, and every sum read back through the pointers was right.
- ptxas compiles a bulk copy that one lane issues after `elect.sync` as `ELECT P0`, then
  `@P0 R2UR` (often `.BROADCAST`) of that lane's operands into uniform registers, then the uniform row unguarded,
  since it runs once for the warp. Before the liveness read ELECT, those registers counted as read before
  written, and such a function was refused whenever its template's rows before the never-run call wrote any of
  them, as ptxas's loads of the test's params into `UR4` and up do. Functions passed only while their templates
  happened to write other registers. The shapes the liveness still cannot clear, each a probe_elect form: an
  elected predicate ANDed with another (`PLOP3.LUT P0, PT, P0, P1, ...`, the copy then under `@UP0` from
  `VOTEU.ANY UP0, P0`); a branch that splits the warp between the ELECT and the R2URs; lane 0 by its lane id, which
  ptxas compiles to a loop that elects under the compare (`@P2 ELECT P1, URZ, PT`); and an `elect.sync` after a
  branch ptxas cannot prove the warp reconverged from (an early return of the other warps), where ptxas adds a
  path for a diverged warp (`BRA.DIV` to an ELECT inside `WARPSYNC.COLLECTIVE` ... `ENDCOLLECTIVE`) that joins the
  converged path after its ELECT and before the R2URs. A `__reduce_or_sync` there gets the same fallback, whose
  result register is read after a collective region the walk lets it skip, so that register stays read before
  written too. An elected lane's proxy fence before its copy (`@e fence.proxy.async.global`) puts a convergence
  region between the ELECT and the R2URs, which the liveness crosses (probe_fence, section 3.1).

## 10. Left out of v1, on purpose

- A jump-table dispatch (`BRX`) instead of the search, which needs an `INDIRECT_BRANCH_TARGETS` record for a
  generated piece. The search's tests cost about 2.5 cycles each in a burst and 13 more for each taken branch
  (section 6.1).
- Layout in execution order with a cold region, beyond each search's own (section 6.1).
- Inlining a function with one call site, and turning its `RET`s into branches.
- `__device__` globals read through `c[0x4]`, which need the composed cubin to own their storage.
- Rebinding a function's shared-memory base: every function's region starts at the same byte, as in its template.

## 11. The instruction-cache walk

### Why

In a composed megakernel a CTA runs other components between two calls of one, so a call can start with its code
out of the instruction caches, in L2 or in DRAM, and its warps then wait on each fetch. There is no instruction
prefetch to ask for, but a taken branch makes the fetcher fetch the code after its target (about 1 KB, by an
earlier measurement, into the GPC's L1.5 cache). So a chain of branches, one every 1 KB of a function's code, run
by spare warps just before the function runs, brings its code close: the costs below show a 117 KB function's
first run falling from 2.5 times its hot time to within 5% of it. The chain must sit
inside the function's own code, which only a pass over its SASS can do, and the composer already copies,
relocates and reassembles every function it places.

### The rule

A function's `walk` gives its unit a **landing** before its first row and then at most `every` bytes after each
landing to the unit's end: `BRA.U UPw, <next landing>`, stall 1, no yield, scoreboards untouched, where UPw is
the highest uniform predicate that no row of the shell or of any unit names (`UPR` names them all). With none
free the composition is refused. A landing takes the last spot in its reach's second half that normal execution
never falls into: a function's first row, a row the row before never falls through to (an unconditional branch,
a `RET`), or a row of a function that no copy's tree holds. Failing that it takes the last spot there between two
rows of a block, where it changes nothing but time, after a row that keeps nothing in the reuse cache for the
next. Failing both, the same in the reach's first half, and failing that the last spot of the reach after a row
that keeps an operand in the reuse cache: the composer clears that row's reuse flags, so the row after the landing
reads its operands from the register file, which costs time only. A landing never follows a `BAR`, because the
scheduler of record's floor after a barrier counts the next row's own stall, and a landing's is 1; a reach with
no other spot is refused. A function with `LEPC` (its own pc, which the landings move) is refused.

The landings are cut into `parts` chains of consecutive landings. Each part has a **walk entry**, a generated
function that a `walk` step calls with its return address in R2: it sets UPw (`UISETP.EQ.U32.AND UPw, UPT, URZ,
URZ, UPT`), branches to its first landing, and where its last landing comes back, zeroes R3, clears UPw and
returns. Every program's first row clears UPw.

Relocation: in a walked unit each row's composed offset is its source offset plus the unit's move plus 16 bytes
for each landing before it. A branch, `BSSY`, call or `WARPSYNC.COLLECTIVE` names where its target row went (a
target row with a landing before it keeps its row, so no branch lands on a landing), a `RET.REL` stays relative
to the kernel's start, a baked return address names where its return row went, and each jump-table entry
(`target - (BRX + 16) - d`, cuda-edit's `jumptable.rs`) changes by as much as its target and branch moved apart,
in the unit's own copy of its `c[0x2]` tables. cuda-edit moves the line rows, offset records and call frames of
each piece of the run (section 7).

### Why it is sound

Outside a walk entry UPw is false: every program clears it first, no function or shell row names it, and a walk
entry clears it before it returns. A uniform predicate is the warp's, so one warp's walk leaves every other warp's
UPw alone. So in normal mode no landing is taken, and a landing is either a row normal execution never reaches
or a branch never taken, which writes no register, sets and waits on no scoreboard and only spends its control
word's cycles. Each row of the function then computes what it did unwalked, later. In a walk, UPw is true from
the entry to the last landing of the part, so each landing is taken, and the walk runs only its entry and its
landings.

### What verify checks (`verify.walk_problems`, `verify.walk_schedule`)

From the composed rows alone, for each walked unit:

- The landings are the rows that branch on UPw (`BRA.U UPw`), and each has exactly the control word stall 1, no
  yield, no scoreboard set or waited on, no reuse flag.
- Without them the unit is its source unit row for row. Each row's text is its source row's, each code address
  (branch, `BSSY` and call targets, returns, baked returns) naming where its row went, and each row's control word
  is its source row's. The one change allowed is that a row a landing follows loses its reuse flags, in its text
  and its word.
- Each jump table, read from the composed `c[0x2]` as the composed `BRX` reads it through the composed `LDC`, and
  its record, lands where its source targets went.
- Each walk entry, run as the SM runs it, runs every one of its rows once, in order, and between them only its
  part's landings, in order; it ends at its `RET` through R2 with UPw clear and R3, the return address's high
  word, zeroed on the way. Every landing is in exactly one part.
- The first landing is at the unit's start and each within `every` bytes of the next and of the end.
- Only the landings, the walk entries and each program's first row (which clears it) name UPw, a row that names
  `UPR` naming them all.

The scheduler of record judges each part's walk path as it runs (UPw's write to a landing's read is 9 cycles, a
landing's read to its next write 5 on sm_100a), and in normal mode each function tree a program calls: its entry
function's rows, then its callees', as they run from its entry, with its jump tables filed so that it follows each
`BRX` into its cases. Without the tables it follows no `BRX` (an X3 record at each), so the rows only a table
reaches went unjudged. In normal mode each landing a row can fall into (`live.falls_through`, the composer's one
rule: every row falls through but an unguarded `RET`, `EXIT`, `BRX` and a `BRA` with no condition, so `BRA.DIV`
and `BRA.U !UP0` do) stands as a row that only spends its control word's cycles. A landing after a row that never
falls through is left out, since no normal path runs it, and so are the unit's rows that no tree holds. The
scheduler must find nothing there that it does not find in the same tree's source rows. A jump table it still
does not take (an X3 record at a `BRX`: one whose targets are not all rows of the tree, or one it will not follow
while an unscoreboarded write is in flight) would leave the rows only that table reaches walked from no state,
and so would a walk it cut short (X3 `cfg-truncated`), so each refuses by name. Its other X3 records, at a `BSYNC`
it cannot pair or a callee's `RET` whose return it cannot prove (probe_nest's tree has two of each), name events
in flight across one edge it does not model; it still walks the rows past them along their fall-through, and the
source rows of the tree carry the same records, so they compare as any other finding. Each tree is checked from
its own entry because, checked as the unit's whole span, the scheduler cannot pair walk_runtime's `BSYNC`s in
mkc_pre (X3 at 0xc30 and 0xe70), which it pairs from mkc_pre's entry.

The tests break each kind of code address in turn and watch verify refuse
(`test_verify_refuses_a_walked_unit_with_a_code_address_the_landings_did_not_move`), break control words
(`test_verify_refuses_a_walked_unit_whose_control_words_are_not_its_sources`), skip a walk entry's row
(`test_a_walk_must_run_every_row_of_its_entry_in_order`), hide a jump table from the normal-mode check
(`test_the_normal_mode_check_follows_every_jump_table`), and compare a walked unit without its landings to the
unwalked composition's copy row for row, control words and the composed jump tables included
(`test_a_walked_unit_without_its_landings_is_its_unwalked_copy`). A short campaign of the composer's differential
fuzzer ([SASS_COMPOSE_FUZZ.md](SASS_COMPOSE_FUZZ.md): 24 seeds from 950, rendering version 5) walked every
function: with landings every 256 and every 1,024 bytes, and with landings every 256 bytes and a walk step of each
unit before every dispatch, run by the very warps that then run it (a measurement harness that is not part of this
repo adds the step to each case). In each, 22 of the 23 cases that built kept the verdict they have without walks
(11 composed, 11 refused by name), and the 11 composed walk-step kernels left their references' bytes on a B200.
Seed 971, composed without walks, is refused walked: the scheduler of record cuts the normal-mode walk of its fz_c0
short (X3 `cfg-truncated`) in its source rows too, which the check before these refusals hid by comparing the two.

### Costs

Measured on a B200 (SM clock 1,965 MHz, as NVML reported after each batch) through KernelBox, on the walk
fixtures: probe_walk's function built with `-DWALK_CHAIN=800` (52,704 bytes) and `=1800` (116,704 bytes), one
CTA whose 12 main warps run it on 384 threads and whose 4 spare warps walk it, a landing every 1,024 bytes; four
rounds of each, medians with ranges. The cold run is the first record after a kernel that runs 512 KB of code on
every SM, in the same `run_cubin_batch` plan, with the code left in L2 or flushed from it by 512 MiB of writes.
On the B200 a clock read right after `BAR.SYNC.DEFER_BLOCKING` can run before the barrier completes, so record
times are taken between barrier completions as the spare warps saw them.

- **Size.** 16 bytes per landing, one per KB of code (1.6%): 53 and 116 landings here; a walk entry of 5 rows
  per part and one row at each program's start.
- **Normal mode, hot.** The landings never taken cost 100 cycles a record (75 to 129) on the 52 KB function and
  154 (137 to 163) on the 117 KB one, paired by round against the unwalked composition: 1.9 and 1.3 cycles a
  landing, 0.5% of a record. Outputs are bit for bit those of the unwalked composition and of nvcc's template.
- **Cold, 117 KB.** From L2: 39,536 cycles (20.1 us) unwalked, 34,860 after 4 walkers, 32,314 after 1, against
  31,784 hot. From DRAM: 81,038 (41.2 us) unwalked, 33,102 after 4 walkers and 33,109 after 1. The walk itself
  took 9,407 cycles (4.8 us) with 4 walkers and 21,921 (11.2 us) with 1 from L2, 25,506 (13.0 us) and 52,280
  (26.6 us) from DRAM. A control with no evictor (the kernel launched twice in one `run_cubin_batch` plan) took
  32,480 cycles for the second launch's first record, so the evictor is what made it cold.
- **Cold, 52 KB.** 15,834 cycles unwalked after the evictor against 15,731 hot, and 16,536 from DRAM; the walk
  took 2,207 cycles with 4 walkers. The same control took 15,856 cycles, as many as after the evictor (15,827), so
  the evictor did not make this function cold, and its "from L2" rows measure a warm start, not the fetcher
  keeping ahead. Whether a walk pays for a 52 KB function cold from L2 is unmeasured.

So a walk pays where a function's code is large and far, and only while something else runs: from L2 the walk
and the run together take longer than the cold run alone. Spare warps walk the next component while the
previous one runs.

### Refusals

- every uniform predicate UP0 to UP6 is named by a row of the shell or of a unit;
- no row in a landing's reach can take one, since each follows a `BAR`;
- a walk of more parts than the unit has landings;
- a row that reads its own pc (`LEPC`);
- a `BRX` whose table the composer cannot find (a plain `LDC` of its register from `c[0x2]` before it in its
  function, and its record), a table entry that does not reach its record's target, two branches that read one
  entry for different targets;
- two functions of one unit that ask for different walks, a walk step of a function no program calls or that
  asks for no walk;
- in verify: a jump table the scheduler of record does not take in a tree's normal-mode check, or a walk it cuts
  short there, besides every check above that fails;
- in cuda-edit: a continuation that does not carry on the copied piece before it from where it ended, and a call
  frame instruction it cannot move (`DW_CFA_set_loc`, or an advance its operand cannot hold).

