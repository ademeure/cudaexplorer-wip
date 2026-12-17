# SM Latency Model

The SASS pane, its bank and latency columns, and the SM Latency Timeline share the
same `sass_pipe` result. [PIPELINE_VIEW.md](PIPELINE_VIEW.md) describes the timing law,
the model inputs and the meaning of each column. This page covers the calibration and
trace evidence stored in an artifact.

## 1. What the control word tells us

A SASS instruction carries a stall count, a yield bit, read and write barrier
indices, a wait mask and reuse flags. The stall count contributes to the
minimum gap before the next issue. The actual gap can be longer if a unit
is busy, a barrier is pending, register reads conflict or a control-flow
rule delays issue.

A write barrier tracks when a result becomes available. A read barrier
tracks when an instruction has finished reading its sources. The consumer's
wait mask identifies the barriers it must wait for. The control word tells
us which instructions set and wait on each barrier. The timing law and
calibration supply the release times.

## 2. Model semantics

`pipemodel.analyze` walks the scheduled rows. The timeline places each issued row at
`t`, colors its busy interval by pipe and shows the result and barrier release cycles.
Hovering a row identifies the constraint that set its issue cycle. A selected block
keeps the times and dependencies from the listing. On long functions both views
use the same selected section, which starts with an empty scoreboard.

The stored `latency@1` section has a different scope. Each block starts at cycle zero.
A recorded trace can also supply the sequence of executed blocks. Its path uses
one continuous walk with the same calibration as the isolated blocks.

### 2.1 Executed-path reconstruction (`latency_path.executed_path`)

The trace records *source-level* instances; the compiler peels, unrolls and
splits loops, so "which SASS block ran how often" must be *derived*, not
assumed. The reconstruction is a small exact solver over the flow CFG:

- **Memory rows are the exact evidence.** A traced load/store part's SASS
  memory rows (LDG/LDS/STG/… — const-bank LDC excluded: that is parameter/
  descriptor setup attributed to the same line) cannot be folded away or
  duplicated in verified-identical SASS, so for each such part:
  `Σ_b units(row)·exec(b)` over its *unpredicated* rows `= traced instances`
  (predicated rows contribute `0..exec(b)`; `units` = access width /
  element size from the traced value type, so an `LDS.128` over f32 counts 4).
- **Counts must admit a single-warp CFG walk** (entry → retire consuming each
  block's count; the walk *is* the sequence). Loop-block domains are bounded
  by their loop's evidence; non-loop blocks are 0/1.
- **Arithmetic rows are never exact** (folding/rematerialization/hoisting);
  they are used only for loop blocks with *no* memory evidence and always
  flagged `arith-evidence` (assumption: op rows = source instances). Loops
  with no evidence at all are `count-inferred` (≤1, CFG structure only).
- **Labeled disambiguation ladder** when several assignments survive the
  exact constraints — every use is a flag, never silent: (1)
  `full-lane-disambiguation`: unpredicated memory rows fire full-warp, so
  they cannot account for partial-lane instances (`Σ unpred ≤ trips_full`) —
  a *filter only*, ignored when warp splits contradict it (this is what
  separates loopy's never-entered ×4-unrolled main loop from its taken
  peel+remainder path); (2) `shortest-path-assumed`: no block runs more than
  the evidence requires (guard/MUFU-slowpath legs untaken). Still ambiguous
  ⇒ `path-ambiguous`; no consistent walk ⇒ `trace-cfg-disagree` (true
  divergence/early exit) — both fall back to the isolated block model,
  loudly. Even with UNIQUE counts the visit *order* can be non-unique (a
  loop-body diamond whose legs ran on different iterations: A-then-B vs
  B-then-A both realize the counts) — the solver probes for a second
  distinct walk and flags `visit-order-assumed` when one exists (the
  deterministic stay-in-loop walk is used; cross-block scoreboard overlap
  may differ on other orders), or `visit-order-unverified` when the probe
  hit the walk cap.
- **Arithmetic evidence pins the count, not just a candidate.** When
  `arith-evidence` yields a count for a loop block, 0 is *excluded* from that
  block's domain: the traced rows are evidence the block executed, so the
  shortest-path ladder must not be able to pick a zero walk over them (that
  would be a confident wrong 0). If no CFG walk fits the arithmetic count,
  the solver reports `trace-cfg-disagree` rather than quietly zeroing.
- Every count carries its source (`trace:mem-rows`,
  `trace:arith-rows(assumed)`, `structural`, `count-inferred`,
  `assumed:full-lane`, `assumed:shortest-path`); the equations ship in the
  artifact (`latency.path.evidence`) for audit — and the UI renders each
  block's source as a chip under its band, separating reconstruction
  confidence from timing accuracy. The replay is capped at `MAX_PATH_INSNS`
  (20 000) instructions; truncation is STRUCTURED, see below.

Emission (`pipeline_rows._latency_path_json`): a trace is used only when
VALIDATED — kernel name matches EXACTLY, clean completion, no capture
overflow, source text byte-identical to the artifact's, and the
subexpr↔parts join verifies field-by-field (identity, same test the web UI
applies; content join as a labeled fallback).

**Trace selection is exact-match only** (`pipeline._validated_trace_for`):
the trace's kernel name — both the `<kernel>.trace.json` file stem and the
JSON `kernel` field, which `cli trace` sets to the source-level kernel name
it instrumented — must EQUAL the artifact function's source kernel name,
derived by `pipeline_rows._source_kernel_name`: the symbol itself for
`extern "C"` kernels, the Itanium length-prefixed base identifier for a
plain mangling (`_Z5loopyPf` → `loopy`, `_Z3fooIfEvPT_` → `foo`). A trace
whose `symbol` names another instantiation of the same template is rejected
with a note, because the two can take different paths. Nested
manglings (`_ZN…`) have no exact mapping and reject with a note. Near-miss
names (`foo.trace.json` against `foo_fast`) are rejected with a structured
note — a substring match would ground the wrong kernel's path.

**Trace evidence honesty** (repeated firings): the trace's run indexer can
merge back-to-back firings of one sub-expression into a single iteration
ordinal, so one lane may carry k>1 records at one `iter` — each is one
evaluation and counts toward `trips` (`trips = span + extra evaluations`).
When the multiplicities are not exactly recoverable (unequal across lanes,
or combined with collapsed-run counts / elided middles) the part is flagged
`evidence-ambiguous` and EXCLUDED from the evidence — affected loops degrade
to the flagged `arith-evidence`/`count-inferred` ladder, never a confident
wrong count.

One warp is the DEFAULT replay (the lowest-numbered with records, stated in
`path.warp_selection`; per-warp paths are a feature, not a bug — §8 path
dependence); §2.2 covers the multi-warp emission alongside it.
`latency.path` then carries: sequence + per-block
counts/sources/flags, per-visit start/end offsets (`visits`, with per-insn
rows for each block's first occurrence), whole-path `end_issue`/`end_all`,
the cross-block critical chain (`critical_path`, with `scope: "full"`, its
top binding constraints and the per-class wait decomposition — "your time is
made of: N cy stalls + M cy SB-waits on memory_global + …"), and
`isolated_sum_end_issue` — the naive per-visit isolated sum, kept visible so
the chaining's effect is honest. Known boundaries are restated in
`path.boundaries`.

**Truncation never masquerades as whole-path truth.** When the replay is cut
at `MAX_PATH_INSNS`, the chained replay (and therefore its issue span,
visits and critical chain) covers only a PREFIX of the executed sequence, so
the artifact renames the timing keys: `end_issue_prefix`/`end_all_prefix`
are emitted and `end_issue`/`end_all` are ABSENT (a consumer that only knows
the whole-path keys sees nothing rather than a wrong number);
`critical_path.scope` is `"prefix"`; and `truncated` is a structured object
`{at_insns, of_insns, at_visits, of_visits,
replayed_fraction_of_sequence}` instead of a bare flag. `counts` (and
`isolated_sum_end_issue`, derived from them) still cover the FULL
reconstruction. If the path cannot be resolved, the artifact records the
reason, such as `path-ambiguous` or `trace-cfg-disagree`. The live timeline
uses the listing regardless of whether the artifact contains a trace.

### 2.2 Per-warp paths (`latency.paths[]`)

The reconstruction + chained replay of §2.1 runs for EVERY traced warp,
not just the default one (`pipeline_rows._warp_path_section`, one call per warp).
The additive emission, alongside the unchanged `latency.path`:

- **`latency.paths[]`** — one full per-warp section per emitted warp (same
  shape as `path`, each with its own evidence/counts/sequence/replay/critical
  chain), plus `selection`: the warp's labeled roles (`first traced warp`,
  `min end_issue`, `median end_issue`, `max end_issue`, or plain `traced`).
  Entries omit the per-visit instruction rows (`visit_rows` says so): rows
  ship only on `latency.path` for the default warp.
- **Bounded emission, stated, never silent sampling.** Up to 8 traced warps
  every warp is emitted in full. Beyond 8, only the first warp plus the
  min/median/max by `end_issue` (deterministic ties: lower warp id; median =
  index `(n-1)//2` of the span-sorted resolved warps; a PREFIX-scoped span
  from a truncated replay is labeled in the policy) — and
  **`paths_policy`** states exactly that in the artifact.
- **`paths_summary`** — EVERY traced warp, always: warp id, record count,
  resolved?, span (+`span_kind`: `full`/`prefix`), its executed sequence as
  a compact string (`"B0→B2×7→B5"`), flag heads, emitted?, roles. Divergent
  warps are thereby STATED ("warp 3 executed B0→B2×7→B5, warp 12 executed
  B0→B2×3→B5"), never averaged away. Unresolved warps are listed with their
  flags and excluded from the span ranking.
- The default contract is untouched: `latency.path` = the lowest recorded
  warp, full rows, same fields as before (`warp_selection` still says
  "lowest recorded (of N traced warps)").

## 3. Reading a listing

Use `sass_pipe` to inspect the current listing with the page's model. The `mem_cycles`
setting is the assumed latency in cycles of a 32-bit global load. The model adds the
width cost. The page starts at 500 cycles. Omitting this parameter from an API call
uses the architecture's L1 baseline. A cache preset describes an assumption about
loads. The model does not predict hits or misses.

## 4. The numbers we need, and where they come from

Per **variable-latency class** (drives the timeline): `completion` (issue →
wbar clear) and `read_release` (issue → rbar clear). Per fixed-latency class
(display only): `completion`. That's the entire numeric surface — roughly a
dozen pairs.

### 4.1 Where the numbers come from

- **The sm_120 silicon seed.** Dependent-chain latencies measured on a GB202 (RTX PRO 6000
  Blackwell) live in the vendored sass-isa tree at `sass-isa/timing/latency/sm_120/latency.json`
  (or under `SILICON_LATENCY_RESULTS`, when that variable names another results folder). Their
  method is dependent RAW chains, differential over chain length, minimum over repeats. Sample
  values: IADD3, LOP3 and FFMA 4 cycles, MUFU 18, DFMA 64, LDS load-to-use 28, L2 about 348 and
  DRAM 507 to 908.
- **The timing law**, `sass-isa/timing/law.json`, read through its resolver, gives the
  datacenter Blackwell seed below, so a law update flows into the model.
- **The pipe catalog** per arch, `sass-isa/schemas/<arch>/pipes.json`, decides every compute
  op's latency class (section 4.4).
- **Measured cells** per arch, `measured/data/isa/<arch>/latency.jsonl.gz`, are the silicon
  reference a calibration is cross-checked against. Another arch's number is never used.

### 4.2 Published literature (estimates for non-measured entries)

Honestly labeled: these are other people's parts and methods.

- Jia, Maggioni et al., *Dissecting the NVIDIA Volta/Turing GPU architectures
  via microbenchmarking* (arXiv:1804.06826, 1903.07486) — the classic control
  word + fixed-latency decomposition; source of the "no hardware interlock for
  fixed-latency ops" model we rely on.
- Abdelkhalik et al., *Demystifying the Nvidia Ampere Architecture through
  Microbenchmarking* (2022) — Ampere PTX/SASS instruction latencies.
- Luo et al., *Benchmarking and Dissecting the Nvidia Hopper GPU Architecture*
  (2024) and the follow-up Blackwell dissection (2025) — Hopper/Blackwell
  latencies broadly consistent with the sm_120 numbers above (4-cycle ALU/FMA
  pipes, ~30 cy shared, hundreds for L2/DRAM).

### 4.3 The default table in `latency.py`

Seeded from the sm_120 silicon numbers where they exist (provenance strings
cite the exact sass_isa path), estimates elsewhere. Two entries need
calling out:

- **`memory_global` bakes in a cache-level assumption** (default: L2-hit
  ≈ 350 cy). Which level a given load hits is *not knowable statically* and is
  therefore a declared model input, not a prediction. The stored
  `latency.cache_levels` lists the levels the class table offers, and the
  SM Latency Model takes a load's cycles as its `mem_cycles` input (§3), so
  every level is a what-if. Still future: traced addresses → reuse distances
  per load site — evidence, not silent guessing.
- **`barrier_sync`**: the measured 76.6 cy syncthreads is a multi-warp
  rendezvous; a single warp's BAR.SYNC is cheaper. It stays an estimate until a
  calibration measures it.

**The Blackwell datacenter seed (sm_100a B200, sm_103a B300).**
These arches have no silicon results directory, so `latency.datacenter_seed_table`
gives them their own base (`calibrated_class_table`; a calibration file
still merges over it). The values come from the timing law at run time
(`sass-isa/timing/law.json` through the resolver, so a law update flows
through), with a labelled literal only where the law cannot answer.
B200 = B300 except fp64 and the XU class, which differ on silicon:

| class | sm_100a (B200) | sm_103a (B300) | source |
|---|---|---|---|
| alu / fma / fp16 | 4 | 4 | law forward.same |
| fp64 | 8, fixed | 48 (DFMA 54) | law: B200 full rate, fixed 8; B300 SB release |
| sfu | 17 | 18 | law units.xu.release |
| memory_shared | 23 | 23 | law release LDS |
| memory_const_ldc | 25 | 25 | law release LDC |
| s2r | 24 | 24 | law release S2R |
| warp_comm | 26 | 26 | law release SHFL.IDX |
| tensor | 15 | 14 | law HMMA D0 -> ALU; B200 held at 15 until measured |
| memory_global | 350 (held) | 313 | B300 L2 chase (L1 31, DRAM ~896); an L2-hit model input. B200 keeps the literal: B300's 313 would lower it, and a cross-arch value only fills or raises |
| atomic | 350 | 350 | B300 global atomic round trip (shared ATOMS 26) |
| control | 8 | 8 | taken-branch redirect (display only) |

On sm_100a the B300-record literals that raise its value (atomic, control)
are labelled as sm_103a silicon. The other classes (store, memory_local, tex,
barrier_sync, async_copy, unknown) keep their numbers labelled "estimate: no
B200/B300 measurement (gap G14)"; the classes of section 4.5 keep their `unmeasured:`
prefix. The DRAM what-if on these arches is 896, not GB202's
507.

**The Ada / Hopper seed (sm_89 L4, sm_90a H100).** These arches
have no results directory either. No arithmetic timing transfers
from GB202 to Ada / Hopper (the RTX differs from A100, L4 and H100 on
every producer class), so `latency.preblackwell_seed_table` keeps each class
either at the arch's own number or at the literal, labelled "estimate: no L4
(H100) measurement". A number lower than the literal needs the arch's own run.

| class | sm_89 (L4) | sm_90a (H100) | source |
|---|---|---|---|
| alu / fma | 4 | 4 | same-domain reader 4 (cross-domain 5), 2 layouts x 3 launches |
| fp16 | 5 | 5 | HFMA2 -> every measured reader 5 (raises the literal 4) |
| memory_shared | 24 | 28 (estimate) | L4 measurement: 24.03 cy, 15 trials, serial-verified |
| fp64 | 64 (estimate) | 8 (estimate) | H100 issues fp64 at 2.0 cy/op (throughput census): GB202's throttled 64 does not apply; 8 is ptxas's own sm_90a D -> D spacing, mined from its schedules. 2.0 is an issue interval, never a latency |

Every other class keeps its literal as an estimate until the arch's own
calibration run. The DRAM what-if stays GB202's, so it reads "borrowed".

### 4.4 Which class an opcode gets (`latency.classify(sass, arch)`)

The pipe an op runs on has ONE source: the arch's catalog,
`sass-isa/schemas/<arch>/pipes.json`.
CUDA Explorer keeps no pipe table. `classify` resolves in this order:

1. **Behaviour table** (`_BEHAVIOUR_CLASS`): memory space (`memory_global`,
   `memory_shared`, `memory_local`, `memory_const_ldc`), `store`, `atomic`,
   `async_copy`, `tex`, `control`, `barrier_sync`, `warp_comm`, `s2r`. These
   say how an op completes, which its pipe does not tell, so they win on
   every arch whatever the catalog names (VOTE is `pipe_alu`, LDCU
   `pipe_uniform`; both keep their behaviour class). Every op on an lsu /
   adu / cbu / tex pipe gets its class here or nowhere. The catalog also
   puts non-math ops on `pipe_tensor`; they are behaviour here, and only the
   MMA roots (HMMA, IMMA, QMMA, OMMA, BMMA, DMMA, *GMMA, UTC*MMA) take
   `tensor` / `fp64` from the catalog:
   - TMA and bulk copies (UTMALDG, UTMASTG, UTMAREDG, UTMAPF, UTMACCTL,
     UTMACMDFLUSH, UBLKCP, UBLKPF, UBLKRED) → `async_copy` (the LDGSTS class);
   - CREDUX → `warp_comm`, like REDUX; BPT (BPT.TRAP) → `control`.

   Four families have a class of their own whose latency nobody has
   measured on any arch (§4.5): `mbarrier`, `warpgroup_sync`, `fence`,
   `tensor_memory`.
2. **Unclassified on purpose** (`_UNCLASSIFIED`): ALD, IPA (graphics
   attribute ops) and USETSHMSZ (a configuration op) are `pipe_alu` in the
   catalog but not arithmetic, and no behaviour class fits; they stay
   `unknown` and flagged, as before.
3. **The catalog's compute pipe**, looked up by the full mnemonic (the
   longest dotted key whose modifiers the op carries, then the root: the
   timing resolver's rule): `pipe_alu`, `pipe_uniform` → `alu`; `pipe_fma`,
   `pipe_fmaheavy` → `fma`; `pipe_fp64` → `fp64`; `pipe_xu` → `sfu`;
   `pipe_tensor` → `tensor`.
4. **Residual compute roots** (`_NO_CATALOG_CLASS`), only where the arch's
   catalog gives no compute pipe: BFE, BFI (no entry on any arch), NOP (empty
   pipe on every arch: NCU counts no issue), HGMMA, IGMMA (entry on sm_90a
   only) keep the class they had (`alu`, `tensor`), so they never silently
   become `unknown`.
5. Otherwise `unknown` (flagged). With no catalog for the arch (no arch, an
   arch sass-isa dropped such as sm_86, no checkout) every compute op is
   `unknown`: a pipe is never borrowed from another arch.

The artifact records the class name on each row. The page reads the class and
timing columns from the model. `fp16` is no longer reachable (no catalog pipe maps to it); the class
stays so a calibration file naming it still loads, and the silicon seed
keeps its literal value for it (no measured row classifies there any more;
the other seed medians did not move: alu 4, fma 4, fp64 64, sfu 18).

### 4.5 Known families with no measured latency

The mbarrier, warpgroup, fence and tcgen05 tensor-memory families each have a
class of their own, so they neither replay as `unknown` nor borrow another class's numbers. The pipe stays the catalog's (`pipes.json`, the one pipe
source); the class says how the op behaves:

| class | roots | arches (schemas) | catalog pipe (evidence) |
|---|---|---|---|
| `mbarrier` | SYNCS, ARRIVES, UTCBAR (tcgen05.commit) | SYNCS sm_90a, sm_100a, sm_103a, sm_120a; ARRIVES sm_80+; UTCBAR sm_100a/103a | SYNCS `pipe_adu` (NCU on sm_103a, inherited elsewhere); UTCBAR tc only (NCU, sm_103a) |
| `warpgroup_sync` | WARPGROUP (.ARRIVE = wgmma.fence, .DEPBAR = wait_group) | sm_90a | `pipe_adu`, no evidence (the resolver shows it as assumed) |
| `fence` | FENCE (FENCE.VIEW.ASYNC.* = fence.proxy.async) | sm_90a+ | `pipe_lsu` (NCU, sm_103a) |
| `tensor_memory` | LDTM, LDT, STTM, STT, UTCCP, UTCSHIFT, UTCATOMSWS | sm_100a, sm_103a | `pipe_tensor` label; UTC* count on tc only (NCU, sm_103a) |

None has a measured latency, release or NVIDIA contract value in the repo,
the timing law (`sass-isa/timing/law.json` gives no release for them) or the
silicon suites, so their table entries carry the provenance prefix
`unmeasured:` (`latency.UNMEASURED_PREFIX`) and are labeled
`unmeasured` by `latency.prov_kind`. Their release stays unknown and later
times are lower bounds. A calibration entry under the class name
replaces the placeholder. B200 and B300 agree on every shared opcode except
four 64-bit converts that NCU measured on a different pipe on each part
(pipe_xu on B200, pipe_fp64 on B300), a silicon fact.

**Calibration and the arch spelling.** A calibration file `work/calibration/<arch>.json`
(a `classes` object of measured entries) merges over the seed:
`latency.load_calibration(path)` lets measured entries override and keeps every unmeasured
entry with its seed provenance, and `latency.calibrated_class_table(arch, cal_dir)` takes the
silicon seed, else the arch's own labelled seed, else the literals, and then the calibration
file on top. Results are filed as `sm_120` while a cubin says `sm_120a`, so
`latency.arch_spellings` tries every spelling of the same arch. The arches without silicon
results stay on their labelled seeds until silicon measures them.

**Chains that measure no latency.** A chain with no scoreboard wait between its ops is either
a structural rate or a stall-scheduled fixed-latency op: its differential is ptxas's stall,
NVIDIA's contract, not a silicon latency. Such a result never calibrates a class.

**sm_100a's 64-bit converts and DMMA.** B200 silicon puts the 64-bit converts (F2F.F64\*,
F2I.\*64\*, I2F.\*64\*, FRND.F64\*) on the XU pipe at 8 to 10 cycles per op, while B300 runs them
on its per-SM fp64 unit at 16 cycles per op. An NCU census on B200 measured every sm_100a FP64
form that held sm_103a's copied label: the 31 converts run on XU, and DMMA runs on the tensor
pipe, not fp64. The catalog's `pipe` shows the measurement. DMMA's scheduling floor label stays
held (`scheduling_pipe` fp64, `scheduling_held`) until a B200 silicon check clears it. A latency
class is a prediction, so `classify` follows the measured label of a held entry, and a measured
`law_label` that disagrees with the catalog: on sm_100a the converts classify as `sfu` and DMMA
as `tensor`, as on silicon.

ACTIVEMASK (`pipe_uniform` in the catalog, inherited) replays as `alu`, and that is right:
nvcc emits `__activemask()` as `VOTE.ANY R5, PT, PT` with no write scoreboard, a fixed-latency
op, so the class only names it.

## 5. Calibration from compiler schedules

For a RAW pair producer to consumer that no barrier protects, ptxas must schedule a stall sum
of at least the true latency. Over a corpus, the minimum per producer class converges onto the
true fixed latency. `latency.dependency_distances()` extracts these observations per basic
block from our own artifacts. If the table claims a fixed latency larger than an observed
unprotected distance, the number is provably too big, so compiler schedules refute bad
estimates for free. The refutation applies only to genuinely fixed-latency classes (`alu`,
`fma`, `fp16`, `control`). A variable-latency op such as LDS or DFMA can carry no write
scoreboard of its own because its scoreboard is deferred onto a sibling load, so its mined
pairs are labelled `kind: variable` and never refute the table.

## 7. Scriptable inspection

For tabular results send `sass_pipe` a kernel name, function and `format="tsv"`.
Each row names the original flow index, source line and block. Empty cells mean
unavailable values. `t` is the issue cycle and `dt` the cycles from it to the next row's issue, which is the SASS
pane's `lat` column: it equals the row's own `stall` where that stall is all that holds the next row, and it is empty
on the walk's last row, which for a section is the section's last row. The TSV's own `lat` is the row's result latency.
The `why`, `sb` and `setter_idx` columns explain what held the instruction, so the cause of a long `dt` stands on the
row below it. `t_bound` says how sure a row's own `t` is, so how sure its `dt` is stands on the row below too. A `rows`
window keeps the whole walk's numbers, so its last row's `dt` runs to a row that the window leaves out.

* `blocks="sass"` lists every source block, its copy count and the timing of the
  first shipped instance. Use `block_line` with a zero-based `instance` to inspect
  one copy. `src_lines=[lo, hi]` selects the contiguous window covering the
  inclusive range of source lines. These selectors include whole surrounding
  basic blocks in the model.
* `loop_iters` takes 1 through 8. The repeated body is one continuous walk.
  Use `iter` and `setter_iter` to follow a dependency across the back edge.
* `perspectives=true` adds a comparison table. Custom lists take up to eight
  combinations of `label`, `mem_cycles`, `warps` and `bank_stall_hides`. The
  `total_cy` column always describes one warp and uses the last iteration for a
  loop. `mw_span` covers the multi-warp walk of the whole modeled listing.
  Read `status` and `message` for unsupported variants.
* More than 250 rows or 32 KiB produces a preview and a file in the workspace.
  `save_tsv=true` also saves smaller tables. `tsv_path` selects a workspace
  file ending in `.tsv`, except on a public or personal serve, which refuses
  it and writes to its products folder. A comparison table gets its own
  `.summary.tsv` file, written before the table.

`latency_recompute` reads the cubin's instructions, flow and optional stored timing
section. Send `sections=[]` when only the listing is needed.

## 8. Model limits

The bars show one warp. On supported architectures the optional multi-warp
walk also reports an aggregate span. Neither number predicts whole-kernel
throughput, occupancy or the cost of synchronizing real warps.

The timing law describes unit occupancy and register-bank constraints.
The actual cache level, memory coalescing, shared-memory bank conflicts,
DRAM contention and TLB behavior depend on runtime state. A memory preset
sets a load latency and cannot establish which accesses hit in cache.

Traced warps can follow different paths. A path summary describes only the
recorded path and any prefix limit shown in the artifact. Times are in
cycles. Converting them to elapsed time also requires the clock frequency.

## 9. Known defect: `iter` is a loop index, and the path layer counts it as an instance count

The executed-path replay for the `loopy` demo kernel (`studio/kernelscope/tests/kernels/loopy.cu`)
refuses with:

```
trace-cfg-disagree: no execution count for B10 satisfies p19's traced
instances (divergence/early exit/predication)
```

The solver is right, and the defect is upstream of it. Part `p19` is `out[i] = acc`, a store
after the loop. Its only memory row is the `STG.E` in the exit block B10, which runs once, so its
domain is `{0, 1}`. But the trace summary gives the part 4 trips. The raw trace holds exactly 32
records for it, one per lane, which is right, but their `iter` values are 0 to 3: each lane's
post-loop probe carries the iteration index its loop happened to end on (lanes run 1 to 4 trips)
instead of 0. `pipeline` then computes `span = max(iter + count) = 4` and
`trips = span + (evals - covered) = 4`. No test pins the defect, because the captured loopy trace
needs a GPU trace run.

Two fixes are possible, and neither is applied yet:

1. *Instrumentation.* Reset the iteration counter on loop exit, so that a probe outside any loop
   records `iter = 0`. This is the semantically right place, but it changes captured trace data,
   so pinned expectations need checking again.
2. *Summary.* Stop deriving an instance count from an iteration index. Per warp, a part's dynamic
   instances are the maximum over lanes of the sum of `k * c` over that lane's records (`k` the
   per-lane multiplicity, `c` the collapse run length), which gives 4 for the in-loop `p18` and 1
   for `p19`. The catch is that the `span` formula is what recovers elided middle iterations
   under loop collapse, which a per-lane sum would undercount, so a correct patch keeps the
   span-based recovery where `elided` is set and uses the per-lane form elsewhere.
