# Inline SASS: implementation contract

The binding design of `studio/kernelscope/src/lineinfo_split/inline_sass/`
and its seams in kernelbox and sass-isa. Code cites its section numbers
(`INLINE_SASS_CONTRACT.md §9`) and decision ids (`D24`); both are kept
stable, and a retired number stays as a heading. The user guide is
[INLINE_SASS.md](INLINE_SASS.md). Where this file is short, the code holds the detail.

## 0. Decisions

| Id | Decision |
|---|---|
| D1 | Default preset `nvidia_mimicry` (once named `exact_safe`, with the same flags): NVIDIA's predicted spacing plus the raise-only evidence floor walk. The names come from `rsi_core.sched_presets`; old names are aliases on every input, and results carry the new ones. In exact mode `sass_sched` `_fill_partial_gates` skips the floor layer (exact has none) and keeps the encoding and scoreboard gates (a folded junction runs the fill even when the block's rows are all pinned and may add waits while preserving their other control fields; without a folded junction an all-pinned exact build runs no fill, so apply-project's walk of the shipped words is its scoreboard gate, in every mode; it counts an S4 WAR the edit adds even at the documented WAR floor, so a pinned `R-` reader whose register a later row rewrites refuses until it has an R and a wait before the overwrite); the resident scheduler cache is keyed by mode. Every report carries `mode_diff` against `exact` (against `nvidia_mimicry` when the mode is `exact`). The levels, most specific first: a block's `sched(...)`, the request's `mode`, the serve's `sched_default` setting, `KG_SCHED_DEFAULT`, the default; a global level never names a lowering, and every result reports `sched.preset` and `sched.source` (`block`, `request`, `global` with `via`, `default`, `force`). |
| D2 | `sched(nvidia_mimicry)`, `sched(conservative)` and `sched(exact)` (`inline_sass.syntax.SCHED_MODES`), plus the block-only below-contract opt-ins `sched(nvidia_mimicry+rows)` (was `unsafe_measured`) and `sched(hardware)` (`BELOW_CONTRACT_MODES`, labelled `below_contract`); all derive from `rsi_core.sched_presets`. `sched(nvidia_mimicry+throughput)` (was `exact_fast`) refuses, because no product fill path runs the throughput lowering, and so do the sass-isa-only `ultraslow` and `nvidia_mimicry_nocap`. `ultra`/`risky` are import-time env postures (research options), so a block asking for one is a named refusal naming the posture. |
| D3 | `mode_diff` = `fill_partial` run twice (the mode, its partner `inline_sass.modes.mode_diff_partner`) on one pre-fill program; per-row deltas of stalls, yields and scoreboards of the free rows, plus total stall inflation. |
| D4 | The `desc[AUTO]` fallback materializes `LDCU.64`/`ULDC.64 URm, c[0x0][slot]` into a free even UR pair picked by bind from the regflow free set (superseded in detail by D19). |
| D5 | `sass_rw` models `CS2UR.32` with the `_cs2r` width rule (it had killed the descriptor's UR); every free set is also gated by `Liveness.check_structural()`. |
| D6 | GPU acceptance runs over the MCP boundary: a behavioural register proof (patch `IADD3/FADD $x, $x, K` and check the readback moves by K, one batched dispatch) and `accept.py` reference-vs-patched runs under ≥8 geometry/data jitters. Memory-contender races are out of scope and the report says so. |
| D7 | The rewriter preserves the physical line count and emits no `#line` (revised by §13). |
| D8 | Only `inline_sass/patch.py` imports kernelbox (allowlisted with a reason, like `serve/textedit.py`). regflow, sass_rw, sass_sched and sass_assemble are reached through `_extern` and declared in PUBLIC_API. |
| D9 | A new recipe op `replace_region` on the public `edit` verb, with its own guards and seam baseline (§8). |
| D10 | vsass ladder = liveness pool → grow. No precise tier, no rename tier. Growth is allowed on every supported arch within region liveness, budget and the hardware ceiling. |
| D11 | No `Part` op `"sass"`; the UI shows a block through the inline-SASS report (§10). |
| D12 | Inline SASS uses the same register limit as regflow. On sm_120a it accepts UR0..UR79. |
| D13 | Monaco: three extra states in the one `cuda` grammar (`sassbinders` → `sassbody` → `sassbrace`). |
| D14 | kernelbox `iterate` calls the declared `lineinfo-split inline-sass` CLI as a subprocess with a JSON result; no kernelbox→kernelscope import edge. |
| D15 | Markers are emitted through local generic lambdas inside the block scope (a helper header would shift lines). |
| D16 | `inout` emits store + load in one asm and no echo store (the next iteration's store reads the load across the back edge); `out` loads keep the echo store. |
| D17 | `!` on a unit mapped to the `RZ`/`URZ` sentinel frees nothing and is a warning, never a refusal. |
| D18 | `__sass__(...) { ... } else { <CUDA> }`: the optional no-SASS reference (guide §14). The else lines blank out of the SASS twin; `rewrite_reference` keeps the else body verbatim at its lines and columns and refuses `REFUSED_REF` unless every block in the TU has one. Manifest field `blocks[i].ref`. |
| D19 | The default descriptor slot is invariant per arch (measured): `ULDC.64 URm, c[0x0][0x208]` on sm_90a, `LDCU.64 URm, c[0x0][0x358]` on sm_100a/103a/120a, `ULDC.64 URm, c[0x0][0x118]` on sm_80/sm_89 (guide §22). An existing load is reused only when it provably loads that slot; a custom-policy descriptor is never copied. Unmeasured arches refuse `no_descriptor` with the table named. Driver-valued immediates are never frozen into the binary. On sm_80/sm_89 the hidden pair is reused or, with no global-memory op outside the block, loaded fresh; every other shape refuses (guide §22). |
| D20 | Dead marker-only producers are swept at patch time, fail closed and time-neutrally (§7.1). |
| D21 | Block-local control flow (§2, §7.2): labels (one on the last row names the block's end) and `BRA`/`BRA.U`/`BRA.U.ANY`/`BRA.DIV` to a label of the same block, and `EXIT`, each with a guard and one condition operand as nvcc writes them (a predicate, or BRA.DIV's uniform mask; never PT). `RET`, calls, indirect jumps, `BRA.INC`/`.DEC`/`.CONV`, EXIT modifiers and `BSSY`/`BSYNC` refuse `control_flow`, each with its reason and the one sentence `syntax.CONTROL_FLOW_ALLOWED`. Branches render as per-instance numeric displacements; kernelbox anchors them `BRTGT=@<delta>:<sha8>` (`BRTGT=<old_pc>` for the row after the region) and refuses any drift. An inserted EXIT registers in `EIATTR_EXIT_INSTR_OFFSETS` and waits for every uniform-register write still pending (§7.2). |
| D22 | The viewer names the line the Source pane highlights (`src_line`), and a block's original-line span is producer-stamped (§13.2). |
| D23 | The register gates promise only that every unit `sass_rw.classify` reports is owned. The predicate-bank movers (`P2R`, `R2P`, `UP2UR`, `UR2UP`) are knowingly partial in the classifier; the gap is accepted and documented, never refused (§7). |
| D24 | Patch-time `sb_scope`, one scheduler tier each, no silent escalation: `block` (default; minimal-pin, seam waits kept), `program` (`barrier-realloc`: SETs regenerated kernel-wide and the inherited seam mask dropped), `program+stalls` (`full-refill`). A hand-written span is `explicit_pin` in every scope. Dropping the seam is durable: the first inserted row is stamped `NOSEAM` and apply-project refuses if minimal-pin could still run. `reference=` stays minimal-pin only. `program+stalls` often refuses (padding NOPs' `stall=0`), though it has passed on sm_103a sources such as `demo8_branch`. It ships because a refusal names the row. |
| D25 | Unpredicated `BAR.SYNC` / `BAR.SYNC.DEFER_BLOCKING` with one constant ID 0-15 are allowed at their written position with explicit controls. The rewriter adds one PTX `barrier.sync.aligned ID` resource marker per ID inside the marker loop; the matcher requires exactly those markers; the patch removes them with the loop and keeps the compiler's resource metadata. Other forms stay `barrier` refusals. |
| D26 | Raw instruction words (`.word`, [INLINE_SASS_RAW.md](INLINE_SASS_RAW.md) R1-R16, guide §19): decoded through `rsi_core.nvdisasm` at offset 0 and at a shifted base (`inline_sass/rawword.py`), bound as pinned rows with a reserved footprint, carried to kernelbox as a recipe row `word` stamped `PIN` and `RAW=<hex>`, never re-assembled or changed by any pass, and gated after apply by kernelbox `plan.raw_word_gate` and `patch._check_raw_words`. A build with raw words asks for `exact`, keeps `sb_scope` `block`, and carries `unverified_schedule` kind `raw_words`. A word nvdisasm rejects is an error (`raw_word_undecodable`); a raw EXIT is opaque (`rawword.RAW_OPAQUE_ROOTS`: no CFG terminator, no drain, the author's consequences), though its offset is listed in `EIATTR_EXIT_INSTR_OFFSETS` like any EXIT; stall 0 is allowed on any opcode (the scheduler sees it as stall 1, `plan._raw_sched_view`); a raw BMOV is opaque too, with bind's warp-state warning. |
| D27 | Each `out`/`inout` load is guarded by the lane predicate `lanemask_eq != 0`: true in every lane, but ptxas cannot prove it, so it cannot treat the value as warp-uniform and fold the shuffles, votes and loop reconvergence that read it. An `out`'s register starts at 0. The mask's read (`__is<N>_eq`) and its test, a `bool` (`__is<N>_lm`), are written once in C (`rewrite.LANE_MASK`) and are not volatile, so NVVM shares them across a function's blocks (or one per branch arm) and hoists them out of the user's loops: ptxas holds the predicate across the code between blocks, or redoes the read and the test just before a block (sm_89, sm_90a), and the mask dies at its test (REWRITER_VERSION 3; version 2 started an `out` at the mask and tested it in each load's asm, which kept the mask live and cost registers). The test is a declaration, not an assignment of `lm != 0u`, which the splitter would hoist onto a line of its own. A manifest block from this rewriter says `lane_guard`, and then every load must carry the guard and the matcher proves it reaches back to `S2R SR_EQMASK` (`region._lane_guards`), and that each row ptxas writes an `out`'s 0 with is overwritten by its guarded load before anything reads it (`region._lane_zero`). Liveness ignores the reads only the glue makes, so the guard is free to every block (`region._glue_reads`). The S2R, its test and a P2R that saves the test stay outside the marker loops. After replacement, `sweep._lane_glue_dead` proves which rows have no surviving reader. A replaced block reads a unit only if a row may read it before the block writes it: the units an `out` binder holds, and the units the block's head overwrites before any read, die at the block (`sweep._block_effect`). The head runs from the block's entry to its first row that may transfer control or that regflow cannot model, though a guarded `EXIT` does not end it (a lane that takes it ends there and reads only the guard), and only a row that surely writes its whole destination kills (`sweep.full_write_kill`, §4.2 item 9; a masked `MOV` does not). A raw word in the head touches its footprint and the block's `clobber` list, and kills nothing. So a block whose own predicate or scratch register takes the test's `P0` or the mask's register frees the glue too. The patch deletes those rows through kerneltools' shared `junction.fold_run`, setting the preceding stall from the active scheduler model on the surviving layout and carrying live waits forwards to the first non-NOP row. An explicit authored stall is never lowered. The D20 and lane proofs repeat with every junction keep treated as an ordinary reader. Counted DEPBAR indices, raw neighbours, function edges, branch-target waits, an author's reuse flags that the fold would clear (including a predecessor at a model delay of at least 12 cycles), and live clock-window waits keep the original run unchanged. A stall raised to at least 12 cycles requires yield 0; compiler reuse flags are cleared backwards to the nearest original yield-0 row or BRA. Delays beyond 15 cycles use pinned, source-tagged NOP carriers. Author and compiler NOPs are never selected for deletion. Removed SETs are cleared before deletion, and there is no retry. See [the deletion contract](INLINE_SASS_COMPACTION.md). |

Every GPU call passes `gpu_type` explicitly, because the boundary's default GPU
is not the arch under test.

## 1. Package layout and ownership

`inline_sass/`, in pipeline order:

| Modules | Role |
|---|---|
| `syntax`, `rawword`, `manifest` | the block grammar (spans, `block_cfg`), raw `.word` rows, the manifest the rewriter writes |
| `cycles` | `cycles(t)`: the timing rows bind wraps a block's body in (guide §23) |
| `rewrite`, `markerscan` | source -> marker loops + manifest; finding marker loops in text |
| `driver` | the pipeline (`compile_and_patch`, `match_and_patch`); start here |
| `modes`, `force`, `result` | the build's scheduling mode, `force` bypasses, the result and its verdict markers |
| `matcher`, `region`, `calls` | cubin -> block instances: markers, the loop region, CALLs beside a block |
| `jumptables`, `regflow_edge` | BRX tables; register facts about a region (the sass-isa regflow seam) |
| `bind`, `bind_checks` | instance + body -> concrete rows; the ownership and definite-assignment checks |
| `bind_core`, `bind_raw` | bind's shared vocabulary; `desc[AUTO]` and raw-word footprints |
| `hidden_desc` | sm_80/sm_89 global-memory rows: the plain spelling, the proven word, the shipped-word and spacing checks (guide §22) |
| `widths`, `immediates`, `ldgsts_guard` | vsass operand widths; immediate spellings; ptxas's LDGSTS guard rows |
| `patch`, `sweep`, `resident` | the kernelbox lanes (`patch` is the only kernelbox importer); dead producers; warm caches |
| `srcdir`, `mode_diff` | the stable directory nvcc compiles from; the report-only partner-mode diff |
| `pin_notes`, `defuse_notes`, `ftz_notes` | what a patch owes its author about overridden pins, wide writes and rows that keep denormals in a build that flushes them |
| `sched_refusal`, `sched_explain`, `sched_diagnosis` | a scheduler refusal in the author's terms |
| `tracepoints`, `blocktrace` | the block-scoped value trace |
| `accept`, `errors` | GPU acceptance over the KernelBox MCP boundary; `InlineSassError` and the arch gates |

Outside it: `vsass.py`,
`cli.py`, `serve/inline_sass_ops.py`, `serve/recompile.py`,
`webui/srcview.js` + `sasslang.js`; kernelbox `sass_workflow.py` and
`_sched_verify.py`; sass-isa `sass_sched/api.py` and `sass_rw.py`.

## 2. Surface

The guide §2-§5 is the surface. Contract points beyond it:

- A span may carry a leading `!` (accepted, ignored: every span pins); the
  normalized form spells every field at line start.
- Labels match `^[a-z_]\w*$`. `syntax.block_cfg` refuses, as
  `control_flow`, a row unreachable from the entry, a block with no
  fall-through exit, and irreducible flow, which is a loop that a path
  enters past its first row (found by dominance). Any reducible flow
  builds: loops that nest, cross or sit apart, and a step placed out of
  line that branches back to where the hot path goes on.
- Refused by name: sub-32-bit types; the other members of
  `CONTROL_FLOW_OPCODES` (`BRX JMP JMX CAL CALL RET EXIT BSSY BSYNC SSY SYNC
  PBK PCNT BRK CONT PRET BPT KILL RTT JCAL LONGJMP PLONGJMP BREAK`;
  `WARPSYNC` is allowed); unsupported `BAR*`; `MEMBAR`; `CS2R` of
  `SR_LANEID` (it reads 0: use `S2R`); writes to `R1`;
  `$`-bound predicates; `sched(ultra|risky)`; empty body; `-G`.

## 3. Rewriter
### 3.1 API
`rewrite_source(src, *, counter_base=0, file_label) -> RewriteResult
(marked, manifest, next_counter)`; with no `__sass__` in the file, `marked`
is `src` byte for byte. Errors are `InlineSassError("syntax")`.

### 3.2 Scanner
A depth-counting scanner skips comments, strings, char literals and
preprocessor lines. A `__sass__` token it cannot parse is a syntax refusal,
never a pass-through.

### 3.3 Generated code
Per block `N` (prefix `__isN_`, counters disjoint per TU), the generated
code opens a scope and, per binder k, declares its locals and references and
defines its own marker lambda (`__isN_ref_<k>in`, `__isN_ref_<k>inout` or
`__isN_ref_<k>out`) and, for a declared out or inout, its write-back lambda
(`__isN_ref_<j>wb`, j counting the write-backs in binder order); the `_2x128`
two-part forms stay shared (`__isN_st2`,
`__isN_io2`, `__isN_out2`). It then runs `do { <id marker>; [membar.cta];
<markers>; [membar.cta] } while (clock() & 3);`, the exit statement
`asm volatile("// __isN_loop_exit");` (a PTX comment, no instruction: it
gives the loop an exit block of its own, §15.9) and calls the write-backs. A
`ref_<k>` name cannot meet a binder's: a declared name may not start with
`ref_`, and no name starts with a digit. Each marker takes
one shared offset `1 + 4k` (≡ 1 mod 4, so real aligned shared traffic never
collides). A width suffix emits a `static_assert` naming the binder; an
unsuffixed binder takes 4/8/16 bytes, and 32 bytes need `_2x128`.

### 3.4 Manifest `lineinfo-split/inline_sass@1`

Top level: `schema`, `rewriter_version`, `file`, `source_sha256`,
`marked_sha256`, `cubin_sha256` (empty until the driver stamps it),
`counter_base`, `next_counter`, `blocks`. A block: `id`, `prefix`, `line`,
`end_line`, `col`, `brace_line`, `close_line`, `options` (`sched`, `fence`),
`id_marker`, `body` (`line`, `text`), optional `directives` and `segments` (§17), optional `ref` (D18), optional
`line_directive` (true when a `#line` directive renumbers the block's lines or
credits them to another file, read by `verify.moved_lines`, so only a line
translation can place the block), optional `conditional_line_directive` (the
physical line of the nearest such directive above the block when that one lies
inside an `#if`, `#ifdef`, `#ifndef`, `#elif` or `#else` region, read by
`verify.conditional_lines`; the preprocessor may keep or skip it, so no
numbering places the block and a zero-instance match beside register-held
shared rows refuses `unresolvable_base`, while a directive outside any
conditional region between them numbers the block again) and `binders`
(`name`, `role`, `width` 32/64/128/256 or null = learned per instance,
`declared`, `expr`, `line`, `col`, `markers` of kind `id`, `store`, `load`
or `echo`, with `off` and `part`, and for an array binder `array` with `length` and
`align128`, §16). Every offset is unique;
`Manifest.offset_index()` maps offset → (block, binder, kind, part), a segment's two
offsets as kind `segment`.

Generated captures and their guards are ordinary pinned block rows. They need no
compaction metadata. A proof-selected foreign run inside the window is deleted
only when its waits are vacuous along every surviving path from the start
capture. Otherwise it remains and the clock note counts it. Older bracket
manifests still receive the close-guard upgrade in `inline_sass/bracket.py:adjusted`.

## 4. Matcher

### 4.1 API and refusals

`match_cubin(cubin, manifest, *, arch, functions=None) -> MatchResult`
with `Instance` (block, function, program-order index, region rows and
origins, `BoundVar`s, scaffold rows, verified-dead hoisted scaffold,
`RegionFacts`, `DescriptorFacts`). Each refusal has a known-bad fixture:
`marker_outside_region`, `partial_instance`, `instance_count_mismatch`,
`guarded_marker`, `unresolvable_base`, `marker_base_not_uniform`,
`width_mismatch`, `foreign_row_in_region`, `live_out_def_in_region`,
`liveness_opaque`, `multi_entry_region`, `two_blocks_one_loop`,
`refused_function_shape`, `live_hoisted_scaffold`, `cfg_unresolved`,
`liveness_structural`, `cubin_sha_mismatch`, `lineinfo_mismatch`,
`line_untranslatable`, `lane_guard`. `computed_descriptor` and
`hidden_desc_unread` are found here but raised at bind, for a block that
needs the descriptor (§4.4).

### 4.2 Algorithm

1. Decode with labels, 128-bit words and line info; group by function.
2. Forward-propagate `UMOV URn, URZ|imm`. Marker candidates are `LDS`/`STS`
   at `[URn+imm]`, `[URn]` or bare `[imm]` whose absolute offset is in the
   manifest. So is a 32-bit or wider one at `[Rn+imm]` whose `imm` is in
   the manifest when `Rn` is proven 0 at the row: ptxas sets it to
   0 with one of its zero spellings (`MOV Rn, RZ`, `HFMA2 Rn, -RZ, RZ, 0,
   0`, ...) on every path to the row, and no row between may write it (a
   CALL forgets every register). Nothing is proven 0 where the analysis
   cannot place the successors of a BSYNC, a collective row or a CALL, or
   cannot read a row's opcode, and an analysis that does not settle refuses
   `cfg_unresolved`. A 32-bit or wider access at a marker offset refuses
   when its base is a `UR` of unknown value or a `UR` plus a second
   register (`unresolvable_base`), or a lone `R` not proven 0
   (`marker_base_not_uniform`). Any other row whose address is unknown
   stays unresolved, and refuses `unresolvable_base` only when a block has
   no instance and such a row may hide its markers.
3. Every backward branch defines a candidate region `[target, bra]`; all
   marker rows must lie in marker loops.
4. One loop holds exactly one block's complete marker set, once, unguarded
   but for each load's lane guard in a `lane_guard` block (D27), which is
   required there and proven, else `lane_guard` or `guarded_marker`.
5. Single entry: no outside branch into `[lo, hi]`; functions with
   `BRX/JMX/CALL/RET` refuse. An outside `BSSY` may reconverge at `lo`:
   the replacement keeps that origin on a scheduled entry NOP, before
   the body, so reconverging lanes run the whole block. Interior joins
   still refuse, and neither `BSSY` nor `BSYNC` may be removed. An
   outside `BRA` or `BRA.U` to `lo` is kept the same way (the back
   edge of a loop whose body starts with the block), unless the loop holds
   a stack-frame row (step 9), which refuses it. `_entry_branches`
   first proves it is the kernel's branch and not a second test of the
   marker loop: no row past the loop reads a predicate the loop writes
   (`_context_live_after`, walking over the rows the patch deletes; every
   other unit the loop writes that is live after it is already bound,
   written again, or refused). Without regflow it refuses. With such a
   branch, a hoisted marker base above the label that only the rows the
   patch deletes read (regflow counts it live through the branch) dies with
   the patch instead of refusing `live_hoisted_scaffold`, and an unguarded
   first-row `YIELD` is kept as the landing row in the NOP's place. The
   `replace_region` op names each such branch in `entry_branches`, and
   kerneltools refuses an outside `BRA` or `BRA.U` to `lo` that it does not
   name, a name that is no such branch, and any other branch form.
   Any other target in `[lo, hi]` refuses `multi_entry_region`.
6. Widths from `LDS/STS[.64|.128]`; `.U16/.U8` refuse; both halves of a
   256-bit binder must be 128.
7. `STS` sources are entry units, `LDS` destinations exit units. Copy
   chains (`MOV`) inside the region are followed: `regs` = the chain
   register the code after the loop reads, when one still holds the value
   at the loop's end (`region._rebind_live_chain`), else the chain end;
   `entry_regs` = the store source when they differ. The `out` echo must
   read the load or the chain end.
8. Every region row must be scaffold: marker, clock (`CS2R*`, `CS2UR*`,
   `S2R*/S2UR* SR_CLOCK*` and their consumers), fence, a D25 barrier
   marker, `UMOV URn, URZ|imm`, `NOP`, the back edge, a copy-chain row, an
   inout's copy of its store source into its load's destination before the
   load (`region._tie_copies`), in a `lane_guard` block a proven lane row
   (D27), the stack-frame row of step 9, or in a `fence` block the
   MEMBAR guard: exactly four `@!PT LDS RZ, [RZ]` rows directly in front of
   the fence's MEMBAR inside the loop and past lo, with no label on them,
   in a function with no LDGSTS and no MEMBAR outside the loop
   (`region._membar_guard`, deleted with the fence). Anything else is
   `foreign_row_in_region`.
9. A unit a region row defines that is live after the region and not a
   bound out/inout unit refuses `live_out_def_in_region`, unless an opaque
   row made regflow a full fence, when `liveness_opaque` names that row
   (checked only where a refusal is already certain). In a function with a
   CALL a walk that follows each CALL to its own return asks again
   (`region._context_live_after`): the unit counts as dead when no
   path reads it before a write that replaces it whole, and as live when a
   path reads it or the walk stops at a row it cannot follow (an unproven
   or unfollowed CALL, a poisoned row). A whole write, here and in the block
   effect and the lane-glue sweep (`sweep.full_write_kill`), is regflow's
   kill of an unguarded, `@PT` or `@UPT` row whose text names every register
   of it, or of a form `-plr` shows written whole (`sweep._WHOLE_BY_PLR`:
   `LDCU.64`, an unmasked `LDCU.256`, a 64-bit `CS2R`, `LDC.64`,
   `IMAD.WIDE`, `DMUL`, `LDS.128` and others). A
   masked MOV or UMOV, a UTCATOMSWS, a masked four-operand `LDCU.256` and a
   five-operand `LDG.256` kill nothing, here and in regflow's own liveness,
   which decides first. Nor does a load with a predicate operand
   after its address other than PT or UPT (`LDG.E.128 R56,
   desc[UR36][R40.64], P0`), because nothing proves it writes when the
   predicate is false. A unit the
   loop leaves holding one constant (every write of it an unguarded
   `UMOV URn, URZ` or `UMOV URn, <immediate>` of the same value, in a loop
   of one block), such as a scaffold zero ptxas reuses as a descriptor
   after the block, is written again in front of the body with the input
   loads and a warning, not refused. ptxas's stack-frame row
   `IADD R1, R1, -imm`, which it schedules into the marker loop of a block
   that opens the kernel, is written again there too, without a warning: the marker build runs it on every pass, the patch once, as the
   kernel without markers does. That needs regflow, one frame row, no
   other row of the loop that touches R1 or that regflow cannot read, no
   kernel branch to the loop's first row (back or forward), and no branch
   past the loop to a row before it. Otherwise the match refuses
   (`foreign_row_in_region`, or `multi_entry_region` for an entry branch
   without regflow). The check reads the row's spelling, not the arch:
   only `IADD R1, R1, -imm`, as sm_120a writes it, is known, and another
   spelling (sm_8x's `IADD3 R1, R1, -imm, RZ`) still refuses as a foreign
   row.
   Predicates follow `pred_live_out` (`warn` default, `refuse`; the setting
   is part of the match-cache key). Hoisted scaffold above the label is
   accepted when it is dead after the region. A hoisted `UMOV URn, URZ|imm`
   whose URn the code after the region reads is the compiler's own constant
   when no binder holds URn and no row of the region writes it: the patch
   keeps that row's instruction as ptxas wrote it, in the dead-producer
   sweep's keep set, and warns (`region._keeps_hoisted`). Any other live
   hoisted row refuses `live_hoisted_scaffold`. The sweep counts the reads
   of a region row the patch writes again in front of the body (an input
   load, the frame row) as kept reads (`sweep._sweep_deleted`).
10. Descriptor facts (§4.4); a block with zero instances is a warning.

### 4.3 Cross-checks

Each marker row's line must equal the block's marker line
(`lineinfo_mismatch`), through the split-line translation when the serve
patches a split cubin (§13.1).

### 4.4 Descriptor facts

Discovery keys on `desc[URn]` uses, never on "a 64-bit constant load
exists". On sm_80/sm_89 the text never prints them: the uses are the pairs
the global-memory words outside the region read (`regflow_edge.row_desc_urs`;
guide §22). A use without one consistent unguarded `(LDCU|ULDC).64 URn,
c[0x0][slot]` refuses `computed_descriptor`, but only for a block that
needs the descriptor (a `desc[AUTO]` row, or on sm_80/sm_89 any global-memory
row), so a compute-only block still builds next to a `printf`, after which
ptxas may keep the descriptor elsewhere. Reuse needs CFG dominance (`sass_sched.cfg`),
`URn, URn+1` live into the region (not on sm_80/sm_89, where the pair is in
no free set) and no other def of them; otherwise bind materializes (D19), or
on sm_80/sm_89 refuses `descriptor_policy` / `descriptor_not_dominating`.
More than one distinct UR refuses.

## 5. regflow adapter

`region_facts(texts, addrs, *, arch, regcount, lo, hi, bound_units) ->
RegionFacts` (live-in at the region and after it, free R/UR/P/UP, budget,
`grow_allowed`). A unit is free when it is outside both live sets, the
bound units, `R1` and the reserve `{regcount-1, regcount-2}`, and within
the arch's index ceiling. A unit an earlier row may still read late is not free
either (`late_held`): such a row reads late with no read barrier (the
scheduler's `barrier_rules.reads_late` with readb 7, its S5 missing-readb record,
such as a UTCCP's tmem and descriptor registers), so no wait can cover the read,
and the unit stays held on every path to the region that does not overwrite it. The
paths are the hazard check's own: a CALL enters its callee and a RET returns to every
call site, so a hold reaches the region through a callee another call site shares.

Uniform registers (UR, UP) are one per warp, so a group of the warp's lanes that
a branch sent another way can read or overwrite one while this block runs. The model: a branch on a per-lane predicate, or a BRX or JMX, may split
the warp (`may_split_lanes`); its groups may interleave anywhere, as two that hand
off through a flag in memory do; and nothing reconverges (a BSYNC regroups only the
lanes its BSSY armed). So a uniform unit is not free either when a branch the region
is reachable from may split the warp and the unit is live into one of its successors
or read or written by any row they reach outside the region (`diverged_uniform`).
A block that runs into an unguarded `BPT.TRAP` (every lane that enters it reaches the
trap) ends the walk: outside a debugger a trap ends the launch (the PTX ISA's `trap`,
and sass_sched/cfg.py's reachable-row walk reads an unguarded trap so), so its lanes run
nothing a finished launch shows. A branch whose other way
is such a block splits nothing, which is ptxas's `@!P0 BRA past` around a bounds-check
trap, and a cycle that only a trap's fall-through closes, such as a trap laid straight
before an earlier wait's out-of-line retry loop, puts no block on it
(`regflow_edge._runs_into_trap`). A debugger that resumes the trap voids this, as it
voids that walk's reading. Rows ptxas lays after a trap in the same block still count
as run, which can only refuse.
The walk enters a leaf callee through its CALL, a call to a system routine writes
every unit its ABI may clobber, and a row regflow cannot read touches every uniform
unit. bind recycles none of these units, by `!` or automatically. When the block
itself may split the warp, its lanes may leave it at different times, so bind also
keeps it off every uniform unit a row reachable from the region's exits writes
(`exit_uniform`): no scratch, descriptor pair or name the block spells or a binder
holds there (`raw_register_not_free`, which force admits as it admits any raw
name). Its uniform scratch names are then held to the block's end, so no two share
a register, and it makes no uniform release. Each block is matched against the
compiled function, where another block is still marker code, so the driver binds a
function's blocks in order and keeps each one off the uniform units of every earlier
block that may run beside it (`bind.hold_beside`, `RegionFacts.beside_held`): one
the other's diverged walk reaches, or one that, like this block, a block that splits
the warp itself reaches (that block and every block past its exits). The units of a
bound block are what its rows read or write, the UPs a `UR2UP`/`UP2UR` mask selects
and its raw words' `clobber`. A unit a block is bound to stays its own, since ptxas
placed both. Two groups may also run one block in different passes of its loop at
once, so that one pass overwrites what the other still reads, when the region lies
on a cycle and either its own branch splits the warp, or a compiled branch with two
ways back to it does (`RegionFacts.on_cycle`, `loop_split`), or a block that splits
the warp reaches it (`self_beside`); a loop's back edge whose other way leaves the
loop sends one group round alone and holds nothing, and neither does the marker's
own `BRA.U` back edge. Such a block keeps no value of its own in a uniform register:
a uniform scratch name refuses `uniform_pressure`, and a uniform register it names
`raw_register_not_free`, which force admits; a binder's unit the block only reads and the descriptor
desc[AUTO] loads, the same in every pass, stay allowed (`regflow_edge.loop_reason`).
A refusal says which branch, row or block holds the unit.
A block also keeps its writes off a uniform unit a binder holds wherever another
group of the warp's lanes may read it. A write after a row of the block that
may split the warp refuses when the code after the block reads the unit, since that
code reads whichever group wrote last, and when a row the split's other group may run
reads it, since that row may read this group's value. A write past the split's join
refuses too, even of the same value. A write anywhere in a block that two groups may
run in different passes of its loop at once refuses (a compiled branch with two ways
back to it, or another block that splits the warp, reaches it), since the other pass
writes the same unit, and so does a write to a unit that a group on another way of a
split before the block may read or write beside it (`regflow_edge.other_way_reason`),
such as the group that left a loop by its per-lane exit while another still loops.
A way is another group's when a different way of the same branch reaches the block;
what only the block's own way uses is its group's own, so a block in one arm whose
other arm leaves the unit alone, or only EXITs, may write it. The R/W model gives each
row's units, so a wide write counts its every member, and a row that never runs
(`@!PT`) neither writes nor reads. Each refuses `raw_register_not_free`, naming the
row or branch that may split the warp and, where there is one, the row that reads or
writes the unit; force admits it. A binder the block only reads stays its own. The
rule errs toward refusing: it does not follow a guard that keeps a later read to the
writing lanes, an arm of the block's own split whose lanes only EXIT, or a splitting
block before it whose BSYNC rejoined its groups.

A block whose own branch may split the warp is reconverged at its end by bind's own
rows: a `BSSY Bk` right before the block's first row and a `BSYNC Bk` right
after its last, so every lane that entered the block waits there for the others
before the code after it runs. On an A100 and an L4 the warp was still split at the
first instruction after such a block without them, so ptxas's code there, written for a converged
warp, ran with part of it. The rows are bind's, outside the person's rows, which
stay as written; a block cannot carry its own pair, since D21 keeps BSSY and BSYNC
in CUDA. The BSSY targets the row after the BSYNC, as ptxas's do. Bk is the lowest
convergence barrier no row of the compiled function names, because ptxas assigns
barriers across a kernel and its callees rather than saving them at a CALL. Every
bind of the function may take the same one: each pair closes in its own block and
each lane holds its own Bk, as ptxas reuses a barrier in the two arms of an if. With
none of the 16 free, bind refuses `reconverge`. The bind report and the build's
instance report say so (`reconverge`: the barrier, the two rows and why), and so
does a warning. The scheduler's marker-only form (the accept rule for the compiler's own
pairs, `core/rsi_core/pristine_waiver/accept.py`) admits such a run, since its lanes leave it together
(`pristine_waiver._run_reconverges`). A block in which a NANOSLEEP or a YIELD may
run after a row that may split the warp (a loop's back edge counts, and a `@!PT` row
never runs; a sleep the lanes reach together, before any split, is admitted,
untested on silicon; core's own-pair rule follows the same rule with its own per-
lane test, `_splits_lanes`) refuses `reconverge`: on an A100 no BSYNC regrouped
lanes that had run a NANOSLEEP, not bind's, not ptxas's own around a `__nanosleep`
loop, not a nested pair around the sleeping loop, while the same block with a NOP
for the sleep regrouped in every pass.
YIELD is refused the same way, untested. A `BRA.U.ANY` splits nothing, since every
active lane takes it together, so a block whose only branches are such gets no pair
(the uniform-register rules still count it). A lane that waits inside such a
block for a lane past it (a hand-off through memory) now waits forever, because that
lane waits at the BSYNC: on an A100 a BSYNC held its lanes while the others looped.
Without a sleep nothing lets it go, so bind's warning says so for a block that
loops. The uniform-register rules above still hold for a block that splits the warp:
they model lanes that leave at different times, which the BSYNC now prevents, so
they may refuse more than they need to.

`Liveness.unresolved` refuses `cfg_unresolved`,
a non-empty `check_structural()` refuses `liveness_structural`.
`KernelAnalysis` is not used. On sm_80/sm_89 the facts need every row's word
(the hidden descriptor, `hidden_desc_units`), else `inline_sass_hidden_desc`.

## 6. vsass extension

`ScratchPool(r, ur, p, up, release_r, release_ur, grow_above, unreadable_r)` passed to
`allocate(...)`: a released unit is legal for a vreg only from its release
row on; `Allocation.pool_source` says `entry`, `released@<row>` or `grown`.
With `pool=None` every register that no row names and the reserve leaves is
free. Back spans widen every R/UR group touching one (§7.2).

Register groups (INLINE_SASS_GROUPS.md): the classes are one table,
`vsass.VREG_CLASSES` (name, file, group size): `V`/`E`/`O` 1, `D` 2,
`Q` 4, `X` 8 in R; `UV` 1, `UD` 2, `UQ` 4, `UX` 8 in UR. A group is one
unit on a base divisible by its size. `allocate(widths=fn)` takes the
caller's arch-bound operand model, `fn(line) -> {token: OperandWidth(width,
file, access, reach)}` (`inline_sass.widths.width_fn(arch)`, read under
`regflow_edge.TIER_LOCK`); a token's width is the larger of the suffix's
and the model's, and the refusals carry `VsassError.code`:
`register_file_mismatch`, `group_too_narrow`, `group_misaligned`,
`unknown_operand_width`. The UR file places wider groups first (under
reuse too), narrower units avoid a free aligned octet, and a UR unit with
no aligned block refuses `uniform_pressure`. Bind maps each code to the
same bind code, builds `fn` for the instance's arch, places the
materialized `desc[AUTO]` pair as a virtual `UD` pair in the same pass
(held to the block's end, reported as `desc.ur`, never in `mapping`), and
judges every classification through `widths.classify_fixed`, which counts
the index register of `c[bank][URn+imm]` as ONE register (a marked
workaround until sass_rw reads one register there).

## 7. Binding

`bind_instance(block, inst, *, arch, mode, assembler_check=None) ->
BindResult` (rows with text, source text, control, source line and note;
the mapping; releases; `regcount_after`; the descriptor). In order:

Every binder mapping key uses its explicit `$` namespace (`$x`, `$D0`, `$Q3`).
Scratch keys remain allocator tokens. The instance report uses the same binder
keys in `binders` and `mapping`, and renders scratch keys as authored names. A
binder and scratch with the same name remain distinct, and the hover lists each
once without a naming exception. Scheduler explanations preserve the dollar prefix.

1. Parse body rows (span, guard, opcode, operands); refuse control flow,
   `BAR*` beyond D25, `MEMBAR`, an empty body.
2. Prefix rows: per-unit `MOV` when `entry_regs != regs`; the D19
   descriptor load when needed.
3. Substitute `$x`, `.k`, aliases, `.lo/.hi` with width checks per
   instance. `!x` is verified (not shared, not live after); later reads
   refuse `use_after_release`; an RZ sentinel is a warning (D17).
4. `desc[AUTO]` → `desc[URn]` (D19).
5. Raw registers: legal iff free, or (R, growth allowed) above
   `regcount-3`, which grows the count; else `raw_register_not_free`.
6. vsass `allocate(..., on_pressure="strict", pool=...)`, retried with
   `grow` when allowed; never rename or precise allocation.
7. Checks on the concrete rows through `sass_rw.classify`: no write to an
   `in` unit, `R1` or `RZ`; out and scratch definite assignment over the
   CFG; guarded rows are not writes; every unit a row writes
   (`write_illegal`) or reads (`read_illegal`) must be owned (a binder, a
   placed scratch, the descriptor pair, a grown unit, or the region's free
   set). Both passes read the classifier's own sets, never a span
   re-derived from the text. Write attribution is a probe: the row is
   re-rendered with the name at two separated fresh placements and only
   writes both see are blamed on another operand; fewer than two placements
   refuses. Probe units avoid every index the row names or the classifier
   touches (`bind_core._touched_idx`). D23 limits what this promises.
8. Spans become control dicts (`S` mandatory; omitted `W/R/B` = `-`).
9. The driver passes `assemble_batch` as `assembler_check`, so syntax
   errors surface before nvcc finishes.

### 7.1 Dead marker-only producers

After layout, `patch.py` deletes a producer ptxas emitted only to feed
marker loops when all hold: a whitelisted effect-free opcode (`UMOV`/`MOV`
from RZ/URZ/imm, `IMAD.MOV.U32` from RZ/RZ/imm), unpredicated, exactly
modelled, killing its whole write set, not a label target, and every
reachable reader a deleted row (at least one). The kernelbox `delete` op's
`reseam_waits` carries live waits to the next non-NOP row and computes the
predecessor's delay from the active scheduler model over the surviving function.
When the function holds a NOSEAM row (a region dropped its seam, D24 `program`
or `program+stalls`; stamped whenever the seam is dropped), the fill renumbers
every SET but an explicit row's (sassedit `attrs.py:_explicit_row`, the fill's own
pin rule) and re-derives the waits its register dependencies need. So in a
launchable kernel with no CALL, RET, or absolute or indirect jump, where no
event can be pending from outside, the
delete drops a wait on an index that no explicit row sets and that every setter
in the function sets unguarded, as a write barrier or as a plain load's or
store's read barrier (sassedit `junction.py:rederived_indices`), and moves the
rest on, while the delay still folds. A moved bit there would keep ptxas's index after the fill renumbered
its producers, wait for whatever landed there, and make the fill pin those
producers to their old indices as if ptxas needed the wait. A guarded setter, an
atomic's read barrier (the fill does not model a guard predicate), a device
function or a transfer that may leave the function keeps the wait, so that the
fill pins that producer as before.
`removal.py:plan_folds` judges the deletes on the same rule.
Explicit authored stalls remain lower bounds. A compiler stall can fall, except
on architectures whose hidden descriptor reads the text model cannot see.
Delays of at least 12 cycles require yield 0, and delays beyond 15 use pinned
carriers. An unprovable junction keeps its whole run, and keeps feed the deadness
proofs until stable. The complete rules and clock-count basis are in
[the deletion contract](INLINE_SASS_COMPACTION.md).
Reported as `PatchResult.dead_producers` / `sweep_warnings`.

### 7.2 Block-local labels and branches

`syntax.block_cfg` is the one CFG model (ordinals, back spans and hold spans,
reachability, `widen_release`). Bind renders each branch as its per-instance
displacement, runs must-write definite assignment for out binders and for
scratch (`bind_checks._must_write_in`), widens `!` releases to the end of their
hold span, and reserves scratch across hold spans.

Hold spans. The allocator and the releases reason in row intervals,
which is right only where no path leaves an interval and comes back. Rows run
out of text order only around a taken backward branch. So each such branch
gives a back span from its target to the branch, whether it closes a loop or
comes back from a step placed out of line, and back spans that share a row
merge into one hold span. Nested spans become the outer one, and two that only
follow each other, as rows 0..3 and 4..7 do, stay apart. Two facts make hold
spans enough:

- No path leaves a hold span and returns to it. The return would need a
  backward branch across the span's edge, and that branch's own span would
  have merged in.
- A hold span contains every loop body whole, rows placed out of line
  included, because the backward branches on a cycle cover every row from the
  cycle's lowest to its highest.

Loop bodies alone would not be enough: a step that the block jumps over and
later branches back into closes no loop, yet it runs before rows above it.
`BlockCfg.widen_release` and `bind_checks._unsafe_after` hold a released binder
over its hold span, because a binder is live from the block's first row.

A scratch name lives over a row range of its own, so the allocator holds it
more tightly (`BlockCfg.widen_range`, passed as `widen_lifetime=`). A back span
that closes a loop widens every range it touches, as it always has
(`loop_spans=`). A back span that closes no loop, a detour, widens a range only
when a path from one row of the range to another runs through its branch: a
row of the range reaches the branch, and the branch's target reaches a row of
the range. The range then takes in the detour's rows, and the rule repeats
until nothing changes. No path leaves the result and returns, by the same
argument as for hold spans, and the result is never wider than the hold spans
the range touches. So a name that is not live across an out-of-line step is
not held over it.

The asynchronous holds are a preference, as before. The fits by liveness
take them from `bind._pending_rows`, which follows the edges, so a
store issued in an out-of-line step keeps its operand's register on the rows
after the join while it may still be reading it. The answer of the older row-interval
binder, which stands unless a fit by liveness inside its bound keeps
the count as it does or needs fewer registers, carries them as row numbers (`bind._whole_rows`), and a row
number cannot carry one back over a detour's branch: there a scratch name
after the join may take that register. The scheduler's waits
and the barrier verifier guard that case, as they guard every hold the
allocator drops under pressure. Inside a loop the loop's own widening keeps the hold.

A block whose spans nest or sit apart gets one hold span per loop, as before
hold spans existed. Every block's allocation also gets its names' busy rows, the
rows' successors and the reuse distance. In the report, `cfg.loops` lists
the back spans that close a loop, and `cfg.held` lists the hold spans when
they show rows that `loops` does not. A scratch name is a borrowed register: a read
the dataflow cannot prove written on every path refuses
`scratch_read_before_write`. `@!PT`/`@!UPT` branches add no edge and never
open a loop; their rows stay may-read/may-write, never a definite write.
A `@!PT`/`@!UPT` row never runs, so its `RZ` destination is no
`write_to_rz`: ptxas's `@!PT LDS RZ, [RZ]` rows before an LDGSTS are
accepted as written, and bind inserts them itself where they are missing
(`inline_sass/ldgsts_guard.py`, INLINE_SASS.md §21). Nor is an `RZ` or
`URZ` destination of a row that ptxas itself writes that way to discard a
token or an old value, such as `SYNCS.ARRIVE`'s state or `UTCATOMSWS.AND`'s
old bitmap (`bind_checks.py:_DISCARD_DEST_OPCODES` lists them with their
corpus evidence). An
over-refusal of legal SASS is a defect whose fix is an exact probe, never a
weaker proof. kernelbox verifies `BRTGT=` anchors and never re-encodes one.

**Conditions.** `syntax.fires` reads a control row as the scheduler of record
does (`sass_sched.cfg.build_cfg`, `verify_barriers._falls_through`): a
guard, a predicate operand or `.DIV` makes it conditional (both outcomes;
what a predicate operand computes does not matter), `@!PT`/`@!UPT` never
fires, and a bare `BRA.U.ANY L` is always taken. A `PT`/`UPT` condition
operand refuses: every sass-isa walk skips it and reads the row as
unconditional, so `EXIT !PT` would be a terminator to the scheduler and a
NOP to the block. nvcc never writes one.

**EXIT.** One that always fires has no successor; a conditional one has only
its fall-through: the thread it ends leaves the program, not the block, so
the exit edge reaches neither a row nor the block's end (ordinal `n`). A row
after an unconditional EXIT or BRA must carry a label some branch reaches
(an unreachable row is a lost label, and every must-analysis is vacuous on
it). Every row must reach the block's end or an EXIT; a row that can only
loop refuses. A block whose every path exits is legal: it removes paths
from nvcc's CFG and adds none, so the region's live sets (computed on the
marker build, where the loop falls through) stay supersets. `IN[n]` in
`_must_write_in` then means "written on every path that reaches the end":
an exiting path owes no out binder, and bind walks the CFG whenever the
block has an EXIT (its branchless prefix scan assumed every path reaches
the end). `out(x = lvalue)` and `inout(x = lvalue)` write back after the
region (§3.3), so an exiting path skips them, like every later store.
nvcc and ptxas compile the marker loop as if it always falls through, so
the rewriter sets the `fence` option on every block holding an EXIT: the
two `membar.cta` keep ptxas from hoisting a later global load above the
region (run by exiting threads) or sinking an earlier store below it
(skipped by them), and they are deleted with the marker code.

**What an EXIT requires.** Only its own reads: the guard or predicate
operand, at its producer's latency or behind a wait for a variable-latency
producer (nvcc puts stall 13 between `ISETP` and `@P0 EXIT`). Nothing
pending needs to drain: a store must have issued, which program order
guarantees; its read scoreboard and in-flight loads, S2R, LDC, SHFL and
LDGDEPBAR tokens may stay pending. That is nvcc's practice (sm_120a corpus,
counted on row order within a basic block, not on paths: 22,495 unguarded
EXITs, 2,930 with a store read scoreboard pending in their block, 110 with
a vector-register write pending, none waiting a scoreboard set in their
block), and it is what sass_sched and `verify_barriers` already do for
every EXIT, so neither changes for this. The exception is uniform
registers: ptxas never lets an EXIT issue with a UR/UP write pending (0
pending, 4,511 waited by the EXIT itself on sm_120a; sm_100a and sm_103a
the same), and the hardware reason is unknown. The scheduler of record
drains them at every EXIT it schedules on sm_100a, sm_103a and sm_120a
(sass-isa's `UNIFORM_EXIT_ARCHES`), nvcc's own
EXIT after a block included: the fill adds the wait to the pinned row, as
it adds a RAW's wait to any pinned row (a span's stall and SETs stay). As
a second line, and the only one off that gate, `patch_cubin` checks every
EXIT a block wrote on the applied program (`regflow_edge.uniform_writes_pending`, a may-analysis over
sass_sched's own CFG) and pins the ones with a uniform write pending to
their scheduled word plus the missing wait bits, then applies again from a
fresh dump (at most 3 rounds; `sched.exit_drain` reports them). A
hand-written span on such an EXIT is never rewritten by these rounds: it
refuses, naming the scoreboards to add (on those arches the scheduler
has already added them, so nothing is left to refuse). The seam decision
reads the author's pins only, and a
round whose pins would leave a function with no scheduler-filled row
refuses unless the scope is `block` and round 1 raised no compiler row
(otherwise the fill that round 1 ran, its reallocation or its raises, would
silently not run again). The analysis refuses `cfg_unresolved` when the
function has a transfer sass_sched's CFG cannot resolve; the matcher refuses
such functions before bind anyway. On those arches round 1 converges on
every fixture; the rounds stay there as a second line (regflow reads a row
whose writes the R/W model does not know as a uniform write, the scheduler
does not), and they are the only drain on sm_90a, where a block's uniform
write that falls through to nvcc's own EXIT can still stay pending. predict_stall's `exitk2` EXIT completion floor
applies on sm_100a/103a only, and a span pinned on an EXIT bypasses it: from round 2 on, a drain
pin keeps the stall round 1's fill chose, which holds the floor only while
the rows before the EXIT schedule as they did in round 1. ptxas does not drain
uniform writes before a BRA (a conditional BRA leaves 15,217 pending on
sm_120a) and a `BRA.DIV`'s uniform waits are reads of its own operand, so
the drain is EXIT-only and block branches carry no such exposure.

**Barriers and convergence.** An EXIT before a `BAR.SYNC` (in the block or
after it) is the same contract as CUDA's early return before
`__syncthreads()`: the EXIT's condition must be the same for the whole CTA.
bind warns when an in-block EXIT can fire before an in-block D25 barrier
(a path reaches the EXIT without passing the barrier, or a loop brings the
barrier back after the EXIT).
nvcc exits inside its own BSSY/BSYNC regions (sm_120a: 562 EXITs), so a
block inside one may exit; a warp-collective op after a partial EXIT is the
author's problem, as in CUDA. BRA.DIV is taken while the warp is diverged
and both of its paths must be right. EXIT ends the thread, not the block or
the function: in a block inside an inlined `__device__` function it skips
the rest of the caller.

**Plumbing.** `patch._rows_of` gives an EXIT row kernelbox attrs `EXIT`, so
the edit owner lists it in `EIATTR_EXIT_INSTR_OFFSETS` (apply-project
refuses an EXIT it cannot account for). A label on the last row renders to
displacement `(n - j) * 16`, the first row after the region; the D20
dead-producer sweep keeps that row (`_end_branch_rows`). A branch keeps its
condition operands through bind. The marker build's uniform-constant CFG
(`matcher._ur_constants`) gives a guarded EXIT its fall-through and treats
BRA.DIV as conditional. A block trace reads a lane that EXITs inside a block
from the probe table's fired counters (it entered once more than it came out)
and sets aside what the other side recorded past the EXIT (INLINE_SASS.md §15).

## 8. kernelbox: `replace_region` and scheduling flags

`{"op": "replace_region", "kernel", "origin_first", "origin_last",
"expect_first", "expect_last", "rows": [{"sass", "control", "line",
"file"}]}` on the public `edit` verb. The seam baseline ORs the removed
rows' waits into the first inserted row (D24 `program` drops it). Guards:
bounds, expectations, branches into or out of the region, CALL/RET inside,
empty rows, waits with no successor, incomplete pinned spans,
assembler/oracle errors; the def-use check runs on the final program.
Multi-op recipes select by origin. Inline recipes set
`optimize_seam_waits: true`: after edits and retargeting, inherited-only
wait bits may be removed or moved to the first region row that reads or
writes a register their pending events cover, when proved
(`sass_sched/seam_waits.py`). The scan stays inside the region and may follow
a guarded EXIT's fall-through into a block nothing else enters, because a lane
the EXIT ends consumes nothing (§7.2); a pending uniform-register write stops
on the EXIT. It stops on a branch, a join, a counter reuse, an existing wait
for the same index and any row outside its small set of modelled opcodes.
Explicit waits stay pinned, unknown state keeps the baseline, and a new strict
scoreboard finding vetoes the change (`seam_wait_optimization` in the report).
`apply-project --sched-min-tier/--sched-max-tier` slice the ladder and
`--sched-mode {nvidia_mimicry,conservative,exact,hardware,nvidia_mimicry+rows}` (old names resolve) keys the scheduler cache.

## 9. Patch and driver

`compile_and_patch(source, *, arch, workdir, mode=None, mode_level=None, ...) ->
InlineSassResult` (`ok`, `code` = `PASS` or a `REFUSED_*` stage, `reason`,
manifest, instances, both cubins and shas, regcount, sched with
`mode_diff`, `preset` and `source`, `timings_ms`, `line_map`, warnings, and for a `functions=[...]`
build `unpatched_functions`: the other functions still holding marker loops,
the section "With `--function`" of [INLINE_SASS.md](INLINE_SASS.md)); `patch_cubin(...)`. `mode=None` reads
`KG_SCHED_DEFAULT`, then the default; `mode_level` (`inline_sass.modes.ModeLevel`) says which level a
caller's mode came from, for `sched.source`.
Rules:

- nvcc runs in a thread while bodies are parsed and `resident.prewarm`
  loads the assembler, scheduler and rw tiers.
- One dump, one recipe for every instance, one `apply-project --sched-max-tier
  minimal-pin --oracle-gate`, then regcount growth. The apply's structured
  `oracle-gate@1 {"accepts", "sha256", "ms"}` line is the only thing parsed,
  and the verdict is reused only when the final bytes hash to it; a regcount
  patch that moved only the two regcount fields keeps it
  (`apply-project:regcount-fields-only`), any other change is gated again.
- A workflow step's oracle gate accepts on the version snapshot's own
  `-gi -hex` listing (`nvtools.py:lists_clean` through
  `edit_cli.py:gate_listing`), so one nvdisasm run serves both. Only a clean
  listing (exit 0, no error line) can accept. Anything else, including a line
  table that melts `-gi`, leaves the verdict to the gate's own `-g -hex` pass,
  so every refusal keeps its words. A kbox command line has no such listing and
  always runs `-g -hex`.
- Caches: a process-resident match cache keyed by arch, cubin sha, the
  manifest structure without bodies and the function filter; a dump-bundle
  cache keyed by content (cubin sha, dump flags, cuda-edit identity).
  Labels stay on in the lane's dump (turning them off moves nvdisasm
  passes, it does not remove them).
- `verify="deferred"` stages the redump byte-verify and oracle gate;
  the result carries `verification: pending` and a one-shot `verify_cb`.
  `verify="parallel"` (serve op) starts that verify the moment the bytes
  are final, beside the run; a run whose bytes then fail, or whose check reaches no
  verdict, comes back `invalidated` with the check's words, never numbers, and bytes a check
  has already failed on never dispatch (`serve/run/prepare.py:prepare_launch`). The CLI stays `inline`, so its exit codes are truthful.
  The version a deferred apply freezes before its verdict runs by its id (look mode's
  `version_id`, a compare's `ref: "v_…"`, a project's baseline, `sass_capture`) or is staged
  on KernelBox (`get_version {include: ["cubin_ref"]}`) only through the same gate
  (`serve/patches.py:frozen_version_gate`), which judges its bytes as a run of a patch by
  `patch_id` is judged (`_verification_gate`). Each check that ends records its outcome for the
  cubin's sha256 in a `verification` item the kernel owns (`verifications.py`), and a text edit,
  a reschedule and CompileIQ record their pass when they apply. The gate reads every outcome
  recorded for the exact bytes, whichever patch or kernel made them and in whatever order: one
  failure refuses them, a pass with no failure runs them, and otherwise a check of them still
  running in this serve is joined, else they refuse `no_verdict`. An inline SASS edit re-applies
  with a checkout of its version (Work from here). When the version is the request's own subject
  (a look-mode measure) the refusal carries `reapply: "inline_sass"` and the look's toast offers
  Re-apply and verify, that checkout; a compare's reference, a project's baseline, a pair side or
  a capture sits beside other code, so its hint sends the person to History instead. Any other
  edit is kept only as counts, so the hint says to redo it by hand. Only a check that ran and found the bytes wrong is a failure. A check that reached no
  verdict settles nothing: one a newer patch overtook (`superseded`), and one that crashed, timed
  out, or whose tool or operation was killed (`interrupted`, which the reply's
  `verification.status` and the patch record say too). A rebuild that retires the live
  records changes nothing, because the outcomes belong to the bytes; a live record that made them
  only names the patch the words cite. A store made before these records has the verdicts
  it held on its records, slices and notes recorded once, each counting only in its own kernel,
  when a serve first opens it
  (`verifications.backfill`, whose report `D/.verification-backfill.json` lists the versions it left with
  none), and a pack never carries an outcome. A download of the bytes (`include: ["cubin"]`,
  `GET /api/version/<id>/cubin`) is not a run and carries their verdict.
- `mode_diff` never stalls on a cold scheduler: it returns `warming` and
  loads in the background.
- Every refusal is one `InlineSassResult` with the engine's words, never a
  traceback. The sha binding is enforced by the driver and the serve
  sidecar: the persisted manifest's `cubin_sha256` pins the matched cubin.

## 10. Product surfaces

CLI `lineinfo-split inline-sass` (exit 0/1/2). Serve `POST
/api/inline_sass` (`serve/inline_sass_ops.py`, a gated tree op keyed by
`name`, recorded as an `inline-sass` patch and activated; auto-run via
`_pending_cubin`). The recompile hook runs the pre-pass on every
`.cu` of the translation unit containing `__sass__` (the main and what the
preprocessor includes, from the memo key's `nvcc -M`, asked when a file
besides the main carries a token; an unknown closure refuses
`include_closure_unknown`; another project target's files are not this
build's): the original stays for display,
both compiles see the marked twin, the manifest sits beside the artifact,
and a clean build is matched, bound and patched automatically (a refusal is
shown and the artifact stays on the marker build, labelled). The splitter
sees only the marked twin. UI: `sasslang.js` and the `cuda` grammar states
(D13), an "Allocated N registers" after-decoration on each built block's
`__sass__` header (`app_source.js inlineSassDecoItems`: the general
registers, R<n>, its binders and scratch names hold, so predicates, uniform
registers and RZ count for nothing and a block bound only to them reads 0;
inlined call sites with different counts read as a range, and a binder with
no register yet makes the count "Allocated ? registers"; the hover
lists each binder's and scratch name's register, and no per-binder text is
drawn on the binder lines), and the report in the Execution pane's
Logs tab. kernelbox `iterate` calls the CLI (D14).

## 11. Tests and positive controls

Every refusal code is held by a known-bad fixture that asserts that exact code, and a gate ships
only with a fixture that makes it fail. GPU acceptance (one batched dispatch per family, with an
explicit `gpu_type`) checks that each pure-CUDA `ref_*` kernel and its inline SASS `is_*` twin agree,
runs the D6 register proof and the jitter acceptance, and re-runs passing fixtures under D24
`program`.

## 12. (retired)

Lane-only rules of the original branch. The number stays reserved.

## 13. Lineinfo fidelity

Owner bar: outside a block every row keeps nvcc's `(file, line)`; body rows
map 1:N per instance; binder glue attributes to the binder's own argument
in the header; the original pane's Parts land on the right text.

- D7 revised: each binder's glue, its marker lambda and its write-back
  lambda go on the line where its text starts, and the write-back calls
  go on the closing `}` line. The width asserts, the shared 256-bit
  helpers and the marker loop then take the free slots, one piece per
  slot and in that order (`rewrite._gen_block`). The slots are the lines
  that hold no glue, from the body's `{` line (or the line after the
  last glue line, if that comes later) up to the closing `}` line, that
  line included. Body lines count as free, because the twin keeps none of
  the body's own text. When the pieces outnumber the slots, the asserts go
  back to their binders' lines and the overflow shares the last slot. An
  inlined lambda's rows carry the lambda's line, so
  for a binder narrower than 256 bits the marker store, the constant load
  ptxas rematerialises beside it and its write-back's store are all on the
  binder's line. A `_2x128` binder's marker rows carry the shared helper's
  slot line, as before. Because a binder's lambdas take no slots,
  the marker loop often lands on a body line rather than the closing
  `}` line, so the lane guard's rows (`S2R Rn, SR_EQMASK`) show on that
  body line. The loop still lands on the `}` line when the asserts
  and helpers fill the body lines first. Manifest
  `glue_lines` lists every lambda's line.
  Generated code never matches the splitter's `\bassert\s*\(`
  line-sensitivity check.
- The split gives a split line of its own to each statement that names
  an `__isN_` helper outside its comments and literals (read with the
  splitter's own scan, so raw strings and digit separators count as the
  compiler reads them), and to the marker loop's exit, whose helper name
  is only inside its own literal, and to each statement after one of these on
  its line (`split_emit`), so a block with no binders keeps its glue line
  as well. A binder's marker
  lambda, marker call and write-back each have one, and user code that
  shares a glue line keeps its own Parts. A statement the verifier
  disabled adds no such break, though a disabled glue statement still
  starts the run after it; a disabled loop header still breaks before its
  condition and increment, as it always has. A line-sensitive
  file keeps every line whole. The restore view adds one
  owner Part per binder (op `binder`, its text in the header, `in(y)` or
  `out(x = dst[0])`; an array's units share the array's) and stores
  `inline_sass.binder_keys`, `[file, split line, Part index]` for each
  split line whose Parts are all that one binder's glue. A row there that
  names no Part joins the owner, both at restore (`attach_binder_rows`)
  and in a snapshot's join (`build_line_to_part(owner_keys=)`).
  `glue_keys` lists the other glue-only split lines, which join no Part.
- A replayed row with no line of its own is tagged by its note. An inout's
  entry copy, `prefix copy (w)`, and a sunk constant load, `input constant
  load (y)` (named for the in or inout binder whose registers it writes;
  a load that fills two binders' registers names neither), take the
  binder's own split image: the line its marker rows carry in cubin A
  (`BoundVar.home_line`, set below 256 bits). A binder with no such image
  takes its line's first image, or the block's anchor when other binders
  share its line, since their glue holds the rest. On the first line of a
  block of several lines its glue follows the `{`, which follows any user
  code before `__sass__`, hoisted pieces included, and nothing follows the
  glue, so it takes that line's last image. In a one-line block it keeps
  the first image, at statement level, since the body, any code
  after the `}` and a hoisted piece of a binder's own expression can follow
  the `{`. In a line-sensitive file whose first line splits user code
  before `__sass__` but not the binder's glue, the user code's pieces are
  that line's last images, so there they light that user code. Any other row (the reconvergence, a
  descriptor's materialisation) takes the block's anchor: the brace line,
  or the block's first line when a multi-line header writes a binder on
  the brace line, whose glue then fills that line's images. The first
  line's first image holds the block's `{`, or, when user code comes
  before `__sass__` on that line, that code (its first piece if it
  hoists), which those rows then light
  (`sched_refusal.block_anchor_line`).
- No owner sits on a split line of a line inside the block's body, blank or
  not, nor on the first image of the block's first line or of its anchor
  (a brace line no binder is written on may hold a free piece, such as a
  width `static_assert`). In the marked twin a body line holds glue (the
  marker loop, a shared 256-bit helper and their calls), and the patched
  body's rows and the lane guard's share its split lines and must keep
  their own line; those first images take the block's own rows. A
  line-sensitive file keeps a line's unsplit text on its first image and
  puts every piece of a statement it splits on logical lines past the
  file's end, so a binder written on the first line has an owner only on
  the pieces of its own glue, when that glue splits. So a one-line block, whose header is its body line, has no owner
  Parts, and its binders' rows stay at statement level.
- The marked file keeps the user's file name, so cubin A's file table
  names the real file.
- The cubin's own line table is rewritten by `cuda-edit line-map`
  (`cuda-edit/line-map@1`: `kernel`, `text_len`, rows of `new_addr`,
  `old_addr` or `file` + `line`); untouched kernels stay byte-identical.
- Parts are re-based onto the original text in character offsets (one
  conversion, in the serve).
- The oracle for these rules is nvcc's own line table on cubin A.

### 13.1 Landed surfaces

Recipe rows take `line` and a basename `file`, stored as the workspace
attr `SRC=<line>[:<file>]`. `apply-project --line-map` writes one map per
changed kernel; a kernel with any untagged new row gets none and is named.
The rewrite runs after `cuda-edit apply` and before the oracle gate and the
redump byte-verify, which then covers every workspace kernel. A per-kernel
rewrite refusal keeps that kernel's bytes and is named. The serve patches
the split cubin, so `match_and_patch(line_translation=)` maps each marked
line to its split images; a line with no image refuses
`line_untranslatable`. A file mirrored verbatim maps to None (identity: it
is compiled with the marked file's own numbers, so a block a `#line` moves
takes no placement from it, and the matcher refuses rather than call it
compiled out); a
basename two files share maps to False: a block in it refuses by name, and
a scheduling refusal reads its rows as unmapped, while a name the map lacks
is a file the build did not split (a compiler row there keeps its line).

### 13.2 The block's own line span

A patched body row has `src_line` (its original line, what the Source pane
highlights) and `line` (the split line, which lands on generated glue). The
block's span is stamped by
the producer (`artifact.inline_sass.spans = {file: [[brace, close], ...]}`
from the rewriter's manifest), never re-derived from text, and omitted
when there are no blocks, so an older artifact reads as "cannot say". The
regression gate walks every demo and fixture.

## 14. The rewritten line table that ballooned `nvdisasm -gi` (closed)

A rewritten table once made `nvdisasm -c -gi` take 41.8 s and 15.2 GB
(0.5 s for the base cubin). The cause was the `DW_LNE_NVIDIA_inlined_call`
(0x90) marker stream, not the rows. A marker's first operand is the 1-based
index, within the sequence, of its inlined-at (call-site) row, and `-gi`
prints an inlined-at chain by following that index from row to row.
`cuda-edit line-map` used to copy the index unchanged, so once a patch
removed or merged rows, a later marker could name its own row or a later
one. nvdisasm's `-gi` follows such a cycle and grows its memory without
bound. One such table came from an rmsnorm patch: in `rmsnorm_sass`, row 10
named row 10, and `-gi` was killed at 4 GB after 23 s on it, while plain `-g`
took 0.7 s and 87 MB.

Since probe generation 6 (`cuda-edit.rs:probe_cache_key`), `line-map`
renumbers each kept marker to the output row that carries its old inlined-at
row, and it emits a missing inlined-at row as a companion at the same
address, so every instruction keeps its whole chain across a row shift
(`cudaparsers/EDITING.md`). A marker that would not point strictly
backwards, which only an already corrupted input can hold, is refused by
name (`dwarf_line.rs:InlineCtxRefused`). `--inline-markers keep` then fails,
and `auto` drops the markers for that reason without running the probe. On
that `rmsnorm_sass` table, keep refuses and auto drops.

Two bounded layers remain as a backstop. `auto` still probes once (1 GiB,
15 s) when a table has 32 or more markers and, if that probe fails,
re-applies with every inlined-call context dropped (rows untouched,
reported). `serve/edit.py::_bounded_gi_disasm` runs the snapshot pass under
`KSCOPE_NVDISASM_VCAP_MB` / `KSCOPE_NVDISASM_TIMEOUT_S` and refuses by name
on a breach (a positive control proves it can fire).

A ktime of the rmsnorm patch ran `-gi` in the live serve for 1 h 48 min and
stalled it, because only the op's GPU-sized budget bounded the pass. So every nvdisasm pass
CUDA Explorer runs over a cubin now carries both bounds
(`nvtools.nvdisasm_raw`, `DisasmError.bound`), and ktime's planning decode
reads the plain `-g` pass, since it needs no inline chain. The `ktime_marks` listing does need the
chain, because a `__mark__` right before an inlined call is placed by it, so it tries `-gi` under its own tight bound
(`serve/ktime_marks.py:GI_VCAP_MB`, 1 GiB or 64 MB per MiB of cubin, and
`GI_TIMEOUT_S`; the two `KSCOPE_NVDISASM_*` knobs replace them) and falls
back to `-g` when that pass refuses. A mark that needs the chain then says
so and names the bound, and the artifact's base rows, read with `-gi`, still
tell an inlined call from a folded line. Since generation 6, re-applying
such a patch writes a renumbered table that `-gi` reads normally.

## 15. Marker facts the design rests on

Measured on sm_90a and sm_120a when the design was made:

1. PTX refuses literal shared addresses, so markers use `"r"(const)`, which
   ptxas folds into the `STS`/`LDS` immediate; offsets survive verbatim.
2. An inout needs a store and a load (without the store the initial value
   is dead-code-eliminated); ptxas then puts both on one register.
3. An out load with no in-loop consumer can sink below the back edge; the
   echo store pins it (D16).
4. Equal in-values may share a register; an inout aliasing an in gets its
   own register through a `MOV` (the copy chain of §4.2). An out may also
   take an in's register once the loop has stored the in and it is dead
   (sm_120a gave `cycles(clk)` the low half of `$g`'s pointer). The out's
   own write is then legal when no row that can run after it, the row
   itself included inside a loop, reads that register other than through
   the writer (a probe that moves the writer off it must make the read
   vanish, so an implicit wide read of the input counts), and no third out
   or inout binder, nor a second part of the writer, sits on it, since one
   register cannot carry two values out
   (`bind_checks._BlockChecks._shared_write`). A write
   by a binder sharing an inout's register gets the same check against
   later reads of the inout (`check_shared_inouts`). Of two out or inout
   binders that share a register with no in binder among them, only the one
   the marker loop loads last may write it when the register is live after
   the block, because that is the value the code there reads
   (`check_shared_outs`). When it is dead after the block any of them may
   write it, unless a row that can run after that write reads the register
   through another binder (`_check_dead_shared`). A parameter
   load ptxas sank into the loop is kept as long as every input marker
   reads that load's value alone, whatever the loop writes to the register
   afterwards (`region._input_loads`).
5. Wide markers give aligned pairs and quads; `.U16` markers do not match
   reliably, hence the 32-bit minimum.
6. The clock tail differs by arch and ptxas version, so the matcher anchors
   on offsets, not on the tail's opcodes.
7. Real `__shared__` traffic coexists; unroll and inlining give N
   self-contained instances in program order.
8. The register count lives in two places (`.text` header and
   `EIATTR_REGCOUNT`); patching one alone traps
   (`kerneltools.sassedit.reschedule.set_regcount_bytes` does both).
9. A marker loop whose exit jumps straight to a join other branches share
   (a block in one arm of a switch or an if/else-if chain) gets an
   unconditional back edge from LLVM, and ptxas on sm_120a rotates it: one
   straight-line first pass, then a bottom-tested loop. The exit statement
   of §3.3 keeps the loop's exit block its own, so the loop keeps its shape;
   every fixture and demo marker build was SASS-identical with and without
   it. A rotated loop that still appears refuses
   `marker_outside_region` with `detail.rotated` and the restructuring fix.

## 16. Arrays

The guide's §26 is the surface: `role(v[])`, `role(v[N])`, `role(v[N] = p)`, `role_x128(...)`, and in the
body `$v[i]` with a literal `i`, a wide element's parts after it, and an `_x128` array's `$v.q<k>` and
`$v.d<k>`. Code: `inline_sass/arrays.py` (the shape, slot numbering, reference resolution),
`syntax.ArraySpec`, `rewrite._array_glue` and `_array_markers`, `region._bind_array`.

- **Why slots.** The length may be the compiler's alone (a `#define` or a `constexpr` in the declaration),
  so the rewriter cannot count markers. Each array binder reserves `arrays.SLOTS` (256) offsets per marker
  kind, `off + 4 * slot`, and the generated code fills one slot per element, or one per 16-byte group of an
  `_x128` array. The manifest's binder keeps its first offset per kind; `Binder.offsets()` expands the
  rest, so `offset_index()` and every uniqueness check cover them.
- **Generated code.** Each loop over an array is a captureless lambda that reads the length from the
  array's type, with `_Pragma("unroll")`, so every element's marker gets its own constant offset as a
  scalar's does and no name enters the block's scope. The compile-time checks are `static_assert`s on
  `std::is_array`, `std::extent` and `__builtin_constant_p`, each message naming the binder and what
  to write. A declared array `v[N] = p` is a local `__isN_v` of the source's element type (the helper
  `__isN_cp`, so `cp` is reserved in a block that declares an array), copied in from and back out to
  `__isN_at_v`, the address of the source's first element taken once before the loop. An `_x128` group
  moves as a `uint4` through `__builtin_memcpy`, with `reinterpret_cast` so a const array still refuses.
- **Slot numbering.** Unaligned, slot `i` holds element `i`. With `_x128`, group `g` of an array of
  `4 << c`-byte elements sits at slot `64 * c + g` (`arrays.GROUP_SLOTS`), so the matcher reads the
  element width from the slot numbers alone.
- **Matching.** `Block.expected_offsets(found)` is the fixed offsets plus, for each slot any kind of an
  array's markers filled, every kind's offset at that slot (`array_slot_groups`), so an element missing
  one marker is a missing offset, as a scalar's would be. `_check_counts` holds the fixed offsets and
  every filled slot group to one count, so every instance of a block in one function binds an array at
  one length: a template's instances at two lengths in one function refuse, because a second length and
  a dropped element look alike in the counts. A length written as a number is checked against the
  elements the markers fill (`partial_instance`).
  `region._bind_array` learns the shape per instance (`arrays.shape_of_slots`: no gap, one element width,
  the widths the markers moved) and binds each element, or each `_x128` group, as its own binder named
  `v[i]` or `v.q<k>`. Every per-binder check (no `in` written, every `out` unit written, widths, liveness,
  force) then holds per element. `Instance.arrays` keeps the shapes.
- **Binding.** A reference resolves through `arrays.ref_units` to its unit binder and the units it names,
  then takes its member suffix as any reference does. An index past the end refuses `array_index`.
- **Lineinfo.** An array binder's copy-in and the definition of its own marker lambda (`ref_<k><role>`, as
  a scalar binder's) sit on its binder's header line, so the marker rows the inlined lambda yields carry
  that line. The call that runs the lambda per element sits in the loop; an `_x128` group's 16-byte gather,
  and for `out` and `inout` its scatter back into the array, run in that call, so a copy ptxas made for
  either would carry the loop's line (an `_x128` probe saw none: ptxas filled the quads in
  place). Its write-backs join `_gen_block`'s `post` list as
  `(binder line, text)` pairs, so each becomes a write-back lambda on that line, as a scalar
  `out(x = lvalue)`'s does. The rule of §13 then places both: an input array's loads on its own header
  argument, and an output array's write-back stores on its `out(...)` argument.
- **Manifest version.** A manifest that holds an array binder carries `rewriter_version` 4
  (`manifest.ARRAY_REWRITER_VERSION`), and every other manifest keeps 3. Code that knows only version 3
  ignores the `array` key and would read the array as a scalar, so its version check must refuse such a
  manifest, and it does. `Manifest.validate` holds a manifest to the version its blocks call for, both ways.
- **Unchanged blocks.** A block without array spellings gets no array glue, no reserved slots, no new
  manifest key and no new version, so its marked source, manifest, offsets and SASS are what they were.
  `in(v)` without brackets keeps its meaning, the decayed pointer.
- **`_array` binders are arrays.** `role width? _array(N, name)` (the guide's §2) is the array binder
  `role width? (name[N])` with its count written first. `syntax.parse_binders` reads it into the same
  `BinderSpec` (`_array_helper`; `array.length` is the count as written), so everything above applies to it and
  the compile's length check refuses a count the array does not have. `BinderSpec.count_first` is true for this
  spelling, and only two messages read it: the length check says "the count says" for it, and
  `syntax.parse_body` tells a row that writes `$name0` (the reading this form once had, N separate
  variables) to declare the array and write `$name[0]`.

## 17. Preprocessor conditionals

The guide's §27 is the surface. Code: `inline_sass/conditionals.py` (the body's reading, `conditions_reading`,
`written_rows`, `live_block`), `manifest.Segment`, `rewrite._gen_block`, `region._dropped_lines`.

- **Why the compile decides.** A condition may read a `-D` flag, a header's `#define` or a compiler macro, and one source
  builds as several kernels. A private evaluator that disagreed with the compiler once would ship the wrong rows, so
  nothing here reads a condition.
- **Generated code.** The directive lines cut the body into segments: each run of rows that a directive governs, between
  two directives. The block's scope declares `constexpr int __isN_ref_<k>segment = D;` per segment and opens a second
  scope, the directives stand on their own lines in it as they were written, and the segment's first line redeclares the
  name as `D + 4`. A line the preprocessor drops takes its declaration with it, so the name is `D + 4` exactly when the
  segment is kept. The marker loop sits below the last directive, where no condition governs it, and stores once to each
  segment's name beside the id marker. `D` and `D + 4` are two fresh marker offsets, so no other marker and no aligned
  shared access can take either.

  The kernel that ships is the marked compile with the block's rows in place of the marker loop, as for every block. It holds
  the kept rows and no instruction of a directive or a dropped row; what a dropped row settles before the compile is in the
  guide's §9.

  The loop of a block with a conditional holds one more store per segment, so the compiler may choose differently than for
  the same source with the directives and the dropped rows blank. It may number its own registers differently, and set and
  wait on its scoreboards differently. A row of the block can carry waits of the loop that it replaces (D24), so its wait mask
  may differ too. A row of the block that takes the compiler's descriptor through `desc[AUTO]` follows the new number, as the
  two `STG.E.128` rows of `demo11_width.cu` do. A row that names one of the compiler's registers by number may need the other
  number. The NOP padding after the kernel's last instruction, with it the length of the code section, and the debug,
  symbol and Mercury sections may differ too.

  In a comparison of block bodies wrapped in `#if 1` and `#endif` against the same bodies with a blank
  line for each directive (90 source files on sm_120a, and fewer on sm_80, sm_89, sm_90a and sm_100a), the
  instructions and their order, the branch targets and the general register count were the same on both
  sides. What differed was wait masks and the scoreboards rows set, in some kernels a consistent renumbering
  of the uniform registers, jump-table immediates that still landed on the same rows, and on sm_80 the
  stalls of a few compiler rows just before a block.
- **One reading of a directive.** A line is a directive when only spaces and tabs stand before its `#` and between that and
  the word. Every line that starts with `#` in any other way refuses as a row, and a directive that holds `/*`, `*/`, a
  carriage return before its end, a brace before its `//`, or `//` after a quote mark or `__has_` refuses. The manifest's
  `directives` are the lines the marked source holds, and the check that no condition reads a `[sass_defines]` name
  (`conditions_reading`) reads those, so it sees every condition the compiler sees, as it is written (what a macro in one
  expands to is not read). A row that holds a quote mark, a backslash or an unmatched brace outside a comment, and is no mark's
  row, refuses in any branch, because the check of the C++ around the block reads the whole file.
- **Matching.** `region._dropped_lines` finds exactly one of a segment's two stores in the marker loop, or refuses
  `partial_instance` naming the segment's lines: neither and both are refused, and nothing is assumed. The stores are checked
  as the id marker is: 32 bits, unguarded, on the loop's line. They stay out of `Block.expected_offsets`, so two copies of a
  block in one function may keep different rows. `Instance.dropped` holds the dropped lines.
- **Binding.** `driver._bind_all` binds `conditionals.live_block`, the block with the kept rows and marks and no segment, so
  bind, schedule, patch and verify read a block like any other. In a block with a segment the rewriter reads only what any
  branch may hold (`written_rows`: each row that parses alone), for the fence, the barrier numbers and the marks. What a
  whole body must satisfy is judged at bind, on the kept rows, by the parse and checks that judge every block. A block whose
  directives govern no row has no segment and is judged before the compile.
- **Manifest version.** A manifest with a directive carries `rewriter_version` 5 (`manifest.CONDITIONAL_REWRITER_VERSION`),
  `directives` (`line`, text) and `segments` (`first`, `last`, `off`). Every other manifest keeps its version and bytes, and a
  stored manifest of an earlier version reads as it did. Code that knows only version 4 would bind every branch, and its
  version check refuses the manifest.
