# Inline SASS in a function with a CALL

A `__sass__` block may sit in a function that calls a local subroutine, and in that subroutine
itself when it is the user's `__noinline__` function (section 7). The common case is ptxas's
`CALL.REL.NOINC` to a subroutine after the kernel's `EXIT`: the f32 divide slow path
`$__internal_N_$__cuda_sm3x_div_rn_noftz_f32_slowpath`, the 64-bit divide
`$__internal_N_$__cuda_sm20_div_u64` of a `size_t` grid-stride trip count, or an FP64 divide or
sqrt. A CALL the matcher cannot follow refuses the match as `refused_function_shape`.

The code lives in `inline_sass/calls.py` (`call_sites`, `function_shape_blockers`,
`call_region_blockers`), `inline_sass/matcher.py` (`_call_proof_blockers`),
`inline_sass/regflow_edge.py` (`call_return_proofs`, `_refine_call_gens`,
`RegionFacts.call_fence_rows`), `inline_sass/sweep.py` (`_call_keep_rows`) and
`inline_sass/bind_raw.py` (`_fence_note`), all under `studio/kernelscope/src/lineinfo_split/`.

## 1. The free set across a CALL

`regflow_edge.region_facts` builds `regflow.Liveness(Program(texts))`. Its control-flow graph
(`sass_sched.cfg.build_cfg` plus `apply_cfg_overlay`) has no edge from a CALL into its callee. The
CALL falls through to its return point, the callee is a root of its own, and every RET gets an edge
to every call continuation. What a CALL reads therefore comes from its gen set:

* **Summarised** (`Liveness.callret_qualifies`). Every CALL is an unguarded `CALL.REL.NOINC` to a
  resolvable in-section leaf callee (no nested call, no poison row, every path ends in a RET), and
  no other barrier root is in the function. `regflow.callret` makes each CALL's gen the footprint
  F: what the callee reads or writes, R1, the call's reads, and every RET's reads (the baked return
  register). Kill stays empty, so a value live across the call stays live before it. This is sound
  because F covers what the callee reads.
* **Refined here** (`_refine_call_gens`). F also holds what the callee only writes. Such a unit is
  not live before the call, but F kept it live back into the marker loop, where ptxas's clock
  register (and helper scratch) then read as "live after the loop", and the loop was refused for
  defining it. So each CALL's gen becomes `live_in[callee entry] | call reads | R1`, intersected
  with F, and the liveness is solved once more. This is sound because the F solution
  over-approximates true liveness everywhere, callee rows included (each RET flows to every
  continuation), so the callee's entry live-in covers its upward-exposed reads. It uses regflow's
  private `Liveness._callret_gen` and `_solve`. Without them F stays, which is conservative.
* **Asked again along each return** (`region._context_live_after`). The entry live-in still joins
  every call site, so a unit read after one call of a helper is live before every other call of
  it. When a marker loop writes a unit that regflow holds live after it, and the function has a
  CALL, a forward walk from the loop's exits enters each followed CALL's callee and comes back to
  that CALL's next row only. If no path reads the unit before a sure write of it, the loop matches.
  Otherwise the refusal names the row that reads it, or the row the walk could not follow (a
  poisoned row, an unfollowed or unproven CALL, or a RET no entered CALL reaches).
* **Not summarised** (a callee `regflow.callret` cannot bound). The CALL gens every unit. That is
  sound, but every register is live up to the CALL. When that CALL is reachable from the marker
  loop, `RegionFacts.call_fence_rows` names it, and the outcome is never silent. A refusal that
  would blame the loop's own rows is `call_unsummarised` naming the CALL
  (`region._live_after_is_readable`). Bind's pressure refusals (`scratch_pool_dry`,
  `uniform_pressure`, and the reason of a `raw_register_not_free` whose register is live) end
  with a note that names the CALL and says that regflow counts it as reading every register
  (`bind_raw._fence_note`). With no such CALL after the block, the note names a poison row
  instead, one whose reads and writes regflow does not know exactly. Three kinds of these
  refusals carry no note: `bind_raw._desc_pair`'s `scratch_pool_dry`, where `desc[AUTO]` has no
  free even UR pair; `bind._check_in_loop`'s `uniform_pressure`, where two groups of the warp may
  run the block in different passes of its loop; and a `raw_register_not_free` whose reason is
  neither "it is live into the region" nor "it is live after the region".
* **Unresolved** (`Liveness.unresolved`, for example a callee RET that the scheduler's return
  proof (`ReturnProof` in sass-isa's `sass-cfg` crate) cannot tie to its CALLs). Every unit is live everywhere, and
  `cfg_unresolved` names the CALL rows.

The return register is killed by the bake (`MOV R10, 0x...`) and read by the RET (so it is in F and
in the callee's live-in). It is therefore live from the bake to the CALL and never free there.
Before the bake it is free. R1 is never free.

Other readers of the liveness facts are CALL-aware too:

* `outside_reader` (the dead-producer sweep, contract D20) walks regflow's graph, which never
  enters a callee, so a CALL row counts as a reader of everything. Otherwise a `MOV R4, RZ` read by
  a marker row and by the helper could be swept.
* `dominates_row` (the `desc[AUTO]` reuse) reads dominance on the graph plus a CALL-to-callee
  edge per `CALL.REL.NOINC`, as ktime's `adopt_call_edges` does. Without it nothing below a CALL
  would be dominated by anything, and bind would re-load a descriptor it could reuse. This is
  sound because the callee is entered only by its CALLs, so every real path is in the graph.
* `uniform_writes_pending` (the EXIT drain pins, contract D21) has the CALL row set every
  scoreboard that a callee row sets with a uniform write, which fails closed.

## 2. When the matcher follows a CALL

`call_sites(rows)` reads each CALL from the text. A CALL is followed when all of these hold:

1. It is exactly `CALL.REL.NOINC`, unguarded, with a label or pc target (not register-relative)
   that names a row of this function.
2. Its callee (a walk over direct control flow from the target) ends every path in a RET, without
   a nested CALL, an indirect transfer (BRX, JMX, JMP, RETU, LONGJMP, JCAL), an EXIT, or a path off
   the end. A callee that calls again is not followed yet. When that is a CALL's one reason, the
   refusal gives it one line together with the other such CALLs whose callees call the same
   callees, whatever the order of those calls, and are of the same kind: functions (a label that
   is not a ptxas helper's), ptxas subroutines, or callees the CALL gives no function label (an
   address, or a local label like `.L_x_9`). Which callees they call is judged by name alone
   (`calls._called`: the label the nested CALL's row gives, else "a system routine" for a system
   call, else the row's text), not by where the nested CALL goes. The line names every callee those
   callees call, with the nested CALLs' source lines. A nested CALL without a function label is
   worded for what it is: a local label, a system routine (a `printf` or an `assert` calls one), or
   the row itself. For a function, the line then names the function to inline and gives the hints
   of the ptxas helpers it calls. For a ptxas subroutine it gives its own hint, since the helpers it
   calls are ptxas's own. For any other callee it gives the address or label and the hints of the
   helpers it calls. That line also counts the rows refused only because those CALLs are not
   followed: each nested CALL that would otherwise be followed, its callee's RETs, and every RET of
   the outer callee. A CALL or RET with a reason of its own keeps its own line.
3. An unguarded `MOV Rn, imm` or `IMAD.MOV.U32 Rn, RZ, RZ, imm` within 64 rows above it bakes its
   return pc (the pc of the row after it).
4. It sits in no other followed callee.
5. sass-isa's `sass_sched.retaddr.proven_return_address(texts, addrs, bake, call)` holds, on
   `regflow_texts()` with a ``RET.REL Rn `(kernel)`` base rewritten to the function's first pc, as
   ktime's `verify.return_address_proof` does. For example, a lane that skips a write under
   `@P1 BRA` may exit under the same unchanged predicate before a later read, and the proof still
   checks for cross-lane reads through the end of that tail. A followed CALL whose return row lies
   above the first marker region is not asked, because the patch moves no row above it, so its
   bake stands and kernelbox never re-bakes it. A dead-row sweep above such a CALL would move it,
   and kernelbox then refuses it at the apply. With `regflow=False` the proof is skipped and a
   warning says so.

Every other CALL, and every RET outside a followed callee (the function's own return), stays in
`function_shape_blockers` with a `reason`, and the source-level hint (`why`: "an IEEE f32 divide:
...") is kept. The list is still built in one pass.

Then, per marker loop `[lo, hi]` (`call_region_blockers`), a followed CALL refuses when its row is
inside the loop, when its callee's rows overlap the loop, when a marker row sits in its callee, when
its return point (`call + 1`) is in the loop (the patch replaces that row, so kernelbox would have
nowhere to return to), or when `bake <= hi < call` (the loop holds the bake, or sits between the
bake and the CALL). These and the proof failures are raised together, before any other region
check. BRX, BRXU, JMX, JMXU and JMP stay in `_REFUSED_ROOTS`, because jump tables are handled
separately ([INLINE_SASS_JUMPTABLES.md](INLINE_SASS_JUMPTABLES.md)). That code can hand the proof a
jump table's landings through `FunctionRows.indirect_targets` (`{BRX row: (target rows)}`). Without
them, a BRX beside a CALL makes the proof refuse.

The lane-guard proof walks back from each guarded load to the rows that define its predicate and
the lane mask behind it (`region._reaching_defs`), and ptxas often keeps those live across a CALL.
It reads `SR_EQMASK` above a helper call, or hoists the test above a loop that holds a divide. On
regflow's graph the row after a CALL is reached from the CALL and from every RET of the function,
so the walk steps over a followed CALL instead (`region._CallSteps`). A unit keeps across the CALL
the value it had before it when no row of the callee writes it, under a guard or not. That rests on
point 5's proof, which the walk asks for every followed CALL even above the first marker region
(one proof per CALL per function, shared with the matcher's check), and on the callee being entered
by its CALLs alone. A branch into a callee refuses as the function's shape, and a callee that the
code above falls into leaves its RET unproven, so the function refuses `cfg_unresolved`. A RET of
another callee whose CALLs are all proven returns to those CALLs' next rows only, so the walk does
not follow its edge. Any other case stops the walk, and the refusal is `guarded_marker` naming the
CALL and why: a failed proof, a callee that writes the unit, or a callee row with no read and write
rule.

## 3. The edit

`patch.py` sends one `replace_region` op per instance, selected by ORIGIN, then `edit` and
`apply-project`. Nothing new is needed in the recipe, because `edit` runs kernelbox's retargeter
(`retarget_branches` on by default, `retarget_allow_skips` off), which:

* re-encodes every pristine PC-relative row (BRA, BSSY, `CALL.REL`) from its origin, so a callee
  that moved keeps its CALL aimed at it;
* re-bakes each moved CALL's return pc. `_find_baked_return_row` finds the pristine MOV above the
  CALL that bakes the old return pc and is licensed by `_proven_return` (the same return-address
  proof), and re-encodes it to the new pc. No licence, or a deleted return row, refuses
  (`_SkippableRefusal`);
* refuses an inserted row that touches a carrier where the address is live (the rows the proof
  returns in `live_rows`: bake to CALL, and the callee);
* reads syscalls (`EIATTR_SYSCALL_OFFSETS`) and jump tables (`EIATTR_INDIRECT_BRANCH_TARGETS`) from
  the cubin itself.

The matcher guarantees that the replaced rows are none of those, because the region is disjoint
from every bake-to-CALL run, callee and return point. Two deletions outside the region are kept
away from CALLs too. The hoisted-scaffold walk stops at a return point (`_hoisted_candidates`; a
kept dead `UMOV` or `NOP` is harmless), and the dead-producer sweep keeps every return point and
bake (`_call_keep_rows`). The UR constant analysis (marker bases) makes every UR a followed callee
writes unknown after its CALL, and every UR unknown after a CALL it cannot follow.

kernelbox's `_check_region_edges` still refuses a CALL or RET inside a replaced region, but the
matcher refuses that first. The scheduler of record schedules a function with CALLs, and ktime's
edits rely on it. One place is only more conservative with a CALL. `_vouched_cfg` in
`studio/kerneltools/python/kerneltools/sassedit/sched_check_flow.py` returns None for any CALL or
RET (also CALLU, CALLA, RETU, LONGJMP, any BRX, JMX or JCAL, a `WARPSYNC.COLLECTIVE`, and a branch
it cannot resolve), so `pinned_edit_hazards` (pinned rows) treats every window as open and excuses
none of the input's own findings. On inline SASS's route the fill's accept rule judges ptxas's own
pairs (`core/rsi_core/pristine_waiver/accept.py`), so with or without a CALL a compiler pair far
from the block does not refuse at `sb_scope` `block` unless the rule declines it. A pair the rule
declines, such as one whose path crosses a transfer the control-flow graph cannot resolve, is named
in the refusal with its reason, and the refusal's `explain` names the first such row or says that
the function has none. A text edit does not run the rule, so ptxas's own pairs still count against
it where its gate holds them to the floors.

## 4. A block next to a bake or a CALL

The return-address proof needs the bake and the CALL in one straight run: no control row between
them, no branch landing in `(bake, call]`, and no row between them touching the register. A marker
loop has a label (a landing) and a back-edge BRA (a control row), so a loop between the bake and
its CALL cannot be proven on the pristine rows, and the proof would refuse at apply as well. The
matcher names it first (`bake <= hi < call`). A loop that starts right after a CALL
(`lo == call + 1`) is refused, because its first row is the return point. A loop further after the
CALL in the same straight run is fine. After the return the address is dead (proof phase 3), the
region's rows run after the return, and kernelbox re-bakes nothing for that CALL, because its
return point does not move.

## 4b. A call to a system routine (`printf`, `assert`)

`printf` and a failed `assert` compile to `CALL.ABS.NOINC Rn` into the driver's `vprintf` or
`__assertfail`. `calls._syscall_why` follows one when ptxas lists its pc in
`EIATTR_SYSCALL_OFFSETS` (`FunctionRows.syscall_pcs`, read by `matcher.decode_functions`), it is
unguarded, no branch lands on it, and `LEPC R20, <the row after it>` forms its return address with
no landing, transfer or R20/R21 name in between. Such a site has no callee rows, and its `bake` is
the LEPC. Liveness summarises it by the routine's ABI (`regflow.syscall`, passed as
`region_facts(syscalls=)`), so values in the units ptxas keeps across the call stay live across it
and the rest is clobbered. The kept units are R16 to R19, R22 to R113 and UR36 to UR43 on sm_100a,
sm_103a and sm_120a, R2 on sm_100a and sm_103a, and R1 (the stack pointer) wherever the compiled
code shows it kept. The lane-guard proof (`region._reaching_defs`) crosses the call for those units
(`regflow.syscall.kept_mask` of the function's arch), so a block after a `printf` can test the lane
mask that ptxas read before the call. The return proof of section 2, point 5, does not apply,
because kernelbox re-aims the LEPC itself (`sassedit.edits._retarget_lepc`).
`call_region_blockers` keeps the marker loop away from the LEPC-to-CALL run and the return point,
as for a bake, and the sweep keeps the LEPC and the return point.

Before sm_90a, ptxas forms the return address from `LEPC R10` and arithmetic into R20:R21, which
nothing re-aims, so such a call still refuses and names that form. `print_cycles` (the section
"Timing a block" of [INLINE_SASS.md](INLINE_SASS.md)) is the first producer of these calls.

## 4c. An array binder beside a CALL

An array binder (the section "Arrays" of [INLINE_SASS.md](INLINE_SASS.md)) adds nothing new here.
The matcher binds each element, or each 16-byte group of an `_x128` array, as its own binder, so the
free set across a CALL, the return proof and the marker loop's distance from the bake treat it as
any binder of that width:

```cuda
float v[4] = {x[4 * t], x[4 * t + 1], x[4 * t + 2], x[4 * t + 3]};
__sass__( inout(v[]), in(s) ) {
    FMUL $v[0], $v[0], $s
    FMUL $v[3], $v[3], $s
}
y[t] = (v[0] + v[1]) / (v[2] + v[3]);   // the f32 divide's slow path is a CALL
```

## 5. Checking a change to this code

End to end on the CPU, with any kernel whose marker loop shares a function with an f32 divide's
slow path:

```
export KBOX_MCP_OFFLINE=1
python - <<'EOF'
from lineinfo_split.inline_sass import driver
src = open("<your kernel>.cu").read()
for arch in ("sm_120a", "sm_100a"):
    r = driver.compile_and_patch(src, arch=arch, workdir="<new dir>", keep=True,
                                 mode="nvidia_mimicry", file_label="kernel.cu")
    print(arch, r.ok, r.code, (r.reason or "")[:400])
EOF
```

`compile_and_patch` matches, binds and patches. For a dry run, call
`driver.match_and_patch(<kept compiled cubin>, <its manifest>, arch=..., dry_run=True)` on the kept
build, which stops after bind. The refusal, if any, must name a CALL with a reason from section 2,
never a scaffold row.

Then run `nvdisasm -hex` on both cubins and compare:

* The callee rows (helper label to its RET) have the same text, because nvdisasm prints targets as
  absolute addresses. They have the same words except possibly each `RET.REL`, because the decoder
  spells its base as a displacement from the row to the function's first pc, so kernelbox
  re-encodes it when the RET moves.
* Every bake holds the new pc of the row after its CALL, and every `CALL.REL` lands on its helper
  label.
* The rows outside the replaced regions are unchanged, apart from the re-encoded PC-relative rows.

Repeat with a kernel whose 64-bit trip count needs the u64 divide. Then run one GPU check of the
patched cubin against the reference build, with inputs that take the slow path (a denormal or huge
divisor for the f32 helper, a divisor above 2^32 for the u64 one), so that a wrong return pc hangs
or faults instead of passing.

## 6. Known gaps

* `regflow.callret` should gen the callee's entry live-in rather than its reads and writes.
  `_refine_call_gens` does that from outside, through regflow's private hooks.
* A callee that itself calls another subroutine is not followed.

## 7. A block inside a `__noinline__` function

A whole-program build compiles a `__device__ __noinline__` function as a local subroutine of each
kernel that calls it (`$kernel$name`, after the kernel's `EXIT`), so a block in it sits in a
followed callee. A persistent megakernel's components are such functions, and one may read its own
code address with `LEPC` there. A marker loop wholly inside a followed callee is that callee's
block, patched once for all its CALLs. Each part of the proof works as follows.

* **Where it may sit** (`calls.call_region_blockers`). The loop must lie wholly inside the callee,
  past its entry row (the row the CALL lands on) and above its RETs. A loop the callee holds only in
  part refuses, as does one that holds the entry or a RET, one in rows another callee holds too (a
  callee falling into another's entry), and one inside a collective region, which the warp runs
  again for its other lanes.
* **The lane guard** (`region._reaching_defs`). A walk that starts in a callee walks its rows, and
  from its entry on it walks above each of its CALLs, joining every CALL's definitions, since only
  its CALLs enter it. Any other way out of the callee stops the walk, and so does a block of it that
  no row of regflow's graph leads to.
* **After the loop** (`region._context_live_after`). There is one walk per CALL of the callee, with
  each RET going back to that CALL's next row.
* **Liveness**. regflow's liveness already holds a callee's rows (each RET flows to every
  continuation), so a value live across any CALL is live in the callee too.
* **The return address**. The RET reads it, so it is live through the callee and no scratch takes
  it. Every CALL of a callee that holds a block is proven
  (`matcher._call_proof_blockers(regions=)`), even one above the block, which nothing moves.
  Kernelbox's check of the inserted rows reads which registers may hold the address at each row
  (`sass_sched.retaddr.proven_return_address(holders=)`), so a block may write a register that the
  callee fills with the address only later (ptxas copies it into the RET's register just before the
  RET).
* **The uniform walk**. `_UniformWalk` already enters a callee from each CALL, so a split above any
  call site splits the callee's block.
* **The edit**. The callee grows or shrinks, so its local symbol's size follows its rows
  (`remap_text_symbols` in `cudaparsers`: its end lands where the first row the edit kept at or
  after it does), the rows after it move, and the retargeter re-encodes their CALLs. A return point
  above the callee does not move, so no bake is re-baked.

A callee that holds a collective region (ptxas's out-of-line form of a warp vote or shuffle it
cannot prove converged: `WARPSYNC.COLLECTIVE Rm, <label>` ... `ENDCOLLECTIVE`) is followed with
the scheduler's edges. The WARPSYNC goes on or to its label, and the ENDCOLLECTIVE goes on, back to
its WARPSYNC, or to that label. An ENDCOLLECTIVE that no `WARPSYNC.COLLECTIVE` of the callee opens
refuses.

An `-rdc` build makes every device function an ABI function of its own section, which returns with
`RET.ABS` to callers the matcher never sees. A block there refuses and names the build, so build the
program whole instead.
