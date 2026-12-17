# Timing two kernels on one board

`bench_pair` times two different kernels, or two builds of one kernel, in one GPU dispatch, so both
sides run on the same board and the call between them is not spoiled by board-to-board differences.
This page explains why it exists, its request and reply, how its batch is built and judged, what it
stores, its refusals, its web UI, and how `ref_compare` and a side's vouch ride on it. Read it with
[LAUNCH_PLAN.md](LAUNCH_PLAN.md) and [PLAN_SWEEPS.md](PLAN_SWEEPS.md). Code comments cite its section
numbers, so they stay stable even where a number is skipped.

Paths below are relative to `studio/kernelscope/src/lineinfo_split/` unless they start with
`studio/`, and code is named as `file:symbol`.

## 1. The problem

CUDA Explorer can time two kernels in one GPU dispatch only when the second is another build of the
same function. Two different kernels, such as a thread-per-row and a cluster-per-row RMSNorm in one
file, are timed as two separate `run {bench: true}` calls, and `bench_ledger {vs: [a, b]}` judges
the pair afterwards. Each run is its own Modal dispatch, and two dispatches often land on two boards
of the same model. Two boards of one model differ by a few percent (clocks, thermal state, the
board's own silicon), so `serve/timing_verdict.py:across_runs` makes no call when
`serve/timing_verdict.py:gpu_diff` says the rows came from different GPU UUIDs, and the reply says
"the runs were on different GPUs".

Lesson recordings hit this on the L4, the RTX PRO 6000 and the B300. The case studies showed it in 01-01 (`11_vec4_fits_ledger.json`, and 3 of the 9 pairs of its first pass), 04-02
(`22_b1_ledger.json` and `25_b1_64k_ledger.json`), 05-02 (`16_amax4_ledger.json`,
`17_one_vs_four.json`) and 06-03 (`14_scores_ledger.json`). 04-02's main result, that a cluster of
8 CTAs beats one CTA per row at batch 1, cannot be proven at all, because the two kernels have
different grids and the cluster kernel has `__cluster_dims__`, so the one-dispatch workaround does
not apply either.

Before `bench_pair`, the case studies held 58 `bench_ledger {vs}` steps. The ones that got a call got
it because both runs happened to land on one board, which is luck rather than design.

## 2. What the pair builds on

### 2.1 The same-dispatch compare

`run {compare: true}` (the op is `sassrun`, in `serve/run/execute.py:_execute_prepared_launch`)
sends side 0 (the original build, or a pinned reference) and side 1 (the patched or current build)
as two items of one `run_cubin@1` batch through `mcp_exec.py:run_cubin_batch_mcp`. With a benchmark
it adds timing-only copies of both items so that the batch runs
`serve/timing_verdict.py:COMPARE_ROUNDS` (4) rounds in ABBA order: round 0 is A B and also the
round whose outputs are checked, round 1 is B A, round 2 is A B and round 3 is B A, which is 8
items in the order ABBAABBA. `mcp_bench.py:abba_plan` splits the benchtime across the rounds (and
falls back to one round when a round would get under 10 ms, `mcp_bench.py:abba_one_round_why`), and
`mcp_bench.py:round_copy` makes each copy. `serve/timing_verdict.py:same_dispatch` then judges the
rounds with `studio/kerneltools/python/kerneltools/ab_verdict.py:paired_verdict`: the mean of the
per-round differences against the larger of their t95 interval and the per-iteration ci95, floored
at the coarsest timer step of any block. An order effect (L2 or TLB state, a clock ramp) flips sign
from round to round, so it cancels.

A pinned reference built with other `-D` defines than the current build makes the call one
between two programs. The reply and its run record then carry `built_defines` (`ref` and `build`,
from `serve/look_measure.py:built_defines`), and `timing.compare.defines_caveat`
(`serve/timing_verdict.py:defines_caveat`) names the tokens only one side has, beside the call.
Both sets come from frozen build records, the reference version's and that of the version the
working artifact was aliased to when the run started (the run record's `version_id`), and not from
the working copy's stored record, which lags an unsaved `propose_version`. A derived version
(an inline SASS apply, a textedit) has no build record of its own, so its lineage is read up to the
first one that has (`serve/look_measure.py:defines_of_version`). When either side has no readable
record, nothing is said. The caveat
never changes the call, because a define can be the edit itself. The brief's `vs_original` (`vs_ref` when side 0
was a reference), the
runs listing (after the compare's result) and ref_compare's summary when it falls back to this
compare carry it too. `bench_pair`, on which ref_compare mostly times, does not record its sides'
defines yet, and a `-D` passed in `extra_flags` under the arbitrary nvcc policy is not read
as a define.

`ref_compare` (`serve/ref_compare_ops.py:_op_ref_compare`) wrapped that compare with `ref: "ref"`
and added the SASS and value lenses. It now times on `bench_pair` (section 14), and keeps this
compare only for the few requests that need what only a run does.

The limits that make this unusable for two different kernels all come from the compare being one
run of one logical function with two cubins:

- Both sides run the same function with one plan, one argument list and one `expected`
  (`run_cubin_batch_mcp` takes `expected` and `input_transform` per dispatch, not per run). A pinned
  reference may carry its own symbol, and its arguments are remapped by name
  (`serve/ref_signature.py:ref_spec`), but it is still the same kernel's parameters.
- Side 0 may change only `grid`, `block` and `shmem`, through `ref_launch`
  (`serve/run/prepare.py:_side0_launch`), and only as literals. The plan's cluster is checked
  against side 0's grid but cannot differ, and a kernel's `__cluster_dims__` live in its cubin.
- The reply, the ledger rows, `serve/timing_verdict.py` and the web UI name the sides "original"
  and "patched".

### 2.2 The across-runs verdict

`bench_ledger {vs: [a, b]}` (`serve/ledger_ops.py:_ledger_vs`) reads two rows of one artifact's
ledger and applies `serve/timing_verdict.py:across_runs`: three standard errors of the difference
of the two medians, never under 2 %. It makes no call when the GPUs differ, when L2 was prepared
differently, when one row is a compare and the other a single run, or when the launches differ in
anything but grid, block, shared memory or cluster (`serve/timing_verdict.py:SHAPE_KEYS`). Its
`same_board` hint (`serve/ledger_ops.py:SAME_BOARD`) already tells the reader to put both kernels in
one dispatch, by hand, through `run {dry_run: "submit"}` and KernelBox's `submit_cubin_batch`.

### 2.3 The sweep is the closest precedent

`sweep` (`serve/sweep_ops.py:_sweep`) already builds items for different launches and dispatches
them together. For each point it calls `serve/launch_request_ops.py:export_request`, which resolves
a launch as a run would and returns the `run_cubin@1` item a run would send, plus a `_judge` block
(symbol, wire arguments, ctx, params, tolerances) when it is called with a judge seam
(`serve/run/verdict.py:SWEEP_SEAM` or `serve/run/verdict.py:SWEEP_COMPARE_SEAM`). It then packs
items into dispatches (`serve/sweep_ops.py:_chunks` keeps a pair together within the item and byte
limits), sends each through `mcp_exec.py:_dispatch_with_restage` with a rebuild callback that
restages cubins from the blobs `kbox_client.py:_recording_staged_blobs` recorded
(`serve/sweep_ops.py:_restaged`), decodes the results with `mcp_exec.py:decode_results`, and
collects each item's GPU UUID. When a compare sweep's dispatches ran on more than one board, it
makes no score. The design below reuses this path.

### 2.4 What KernelBox guarantees about one batch

These facts come from the KernelBox code. Paths here are under
`studio/kernelbox/python/kernelbox/`.

- One `run_cubin@1` batch is one GPU. On Modal, `_gpu_client.py` makes one `fn.spawn(payloads)` per
  batch, and `modal_sandbox.py` runs every payload of it in that one container, untrusted
  (single-use container, no retries) or trusted (the warm `TrustedGpu`). A local boundary runs one
  device. The opt-in stall retry (`KBOX_MODAL_GPU_STALL_RETRY_S`) re-spawns the whole batch, never
  part of it. A local, priority-scheduled batch may run in chunks so a person can take the GPU
  between them, but every chunk runs on the same device.
- Items run one after another in the order given (`one_off_run.py:evaluate_run_payloads_json`), and
  nothing inside a batch runs two items at once.
- Every successful item's result carries `gpu: {device_name, uuid, sm_arch, ...}`
  (`_run_gpu.py:gpu_provenance`). An item that failed early may come back as an error envelope
  with no `gpu`. After the batch, one clock snapshot is bound to the first item's UUID, and an item
  that names another UUID gets an error marker instead (`_run_gpu.py:attach_batch_clock_snapshot`).
- Items may carry different cubins, kernels, plans, grids and inputs, because each item is
  validated on its own. `gpu_type` is one setting for the whole batch.
- Without a grouped session, each item allocates its own buffers and frees them when it ends. A
  grouped session (trusted posture, or `KBOX_LOCAL_BATCH_SESSION`) shares one session between
  neighbouring items whose state key matches, and the key leaves out the launch geometry
  (`_run_launch.py:_group_key`). The batch's seed memo also keeps device copies of seeds that later
  items need (`_run_buffers.py:_BatchSeedMemo`). So the two sides' buffers can be resident at the
  same time, and KernelBox has no per-batch device-memory budget: a buffer that does not fit fails
  that item with an out-of-memory error.
- The limits that matter here are 64 items per call, 48 MiB of payload per item, 128 MiB per batch
  over RPC, a 64 MiB HTTP body, and 128 MiB of results per batch (`mcp/validate.py`,
  `_gpu_client.py`).
- A withheld benchmark keeps how it ran and a `withheld` reason, and loses every time
  (`_run_bench_spec.py`).

So two different kernels can share one batch, and the batch runs on one board. CUDA Explorer still
checks every item's UUID, because a ktime probe's capture and its overhead control once went out as
two dispatches, landed on two boards, and the refusal blamed KernelBox. The rule is that every item of a pair sits in ONE batch, and the reply is
judged only after every item's UUID has been read and found equal.

## 3. The pair in brief

A GPU op, `bench_pair`, takes two sides, `a` and `b`. Each side is a launch in its own right,
with its own function, plan, shape, version or patch, grid and inputs. The serve resolves each side
with `export_request`, as the sweep does, and sends A, B and their timing-only round copies as one
`run_cubin@1` batch in ABBA order. It checks that every item came back and that every item names
the same GPU UUID, judges the outputs, and only then judges the times, with the rule a
same-dispatch compare already uses. A call needs both sides' outputs checked and both sides doing
the same work. The pair is stored as one run with two ledger rows that share a `pair_id`, and
`bench_ledger {pair}` reads the stored call back.

## 4. The user-facing API

### 4.1 Why a new op

Three shapes were considered.

- `run {compare_with: [...]}` would put a second compare grammar inside `run`, which already has
  `compare`, `ref`, `patch_id` and `ref_launch`. Most of run's keys (`grid`, `args`, `shape`, `plan`,
  `dims`) would become ambiguous about which side they set, and run's reply, ledger rows and
  `timing.prev` are all shaped around one function.
- `bench_ledger {pair: ...}` that dispatches would turn a hermetic, serve-process read of a JSON
  file (`serve/op_table.py:_OPERATIONS` marks `bench_ledger` hermetic with `process="serve"`) into a
  GPU op. It would then need the GPU ops' worker process, hard-timeout tier, `wait_s` pending
  replies and cancel, and agents would no longer be able to call it freely as a cheap read.
- A new op, `bench_pair`, gets the GPU ops' machinery for free (worker process, `run_pending`'s
  `wait_s`, `cancel`), and its key set says per side what each launch is. This is the choice.

`bench_ledger` has only a read for pairs: `bench_ledger {name, pair: run_id}` returns a stored pair's call,
and the existing `vs` keeps its across-runs meaning.

### 4.2 Keys

| Key | Type and default | Meaning |
|---|---|---|
| `name` | string, required | the artifact both sides belong to (one artifact for both sides, section 12, question 1) |
| `a`, `b` | side objects, required | the baseline and the candidate. `delta_pct` < 0 means `b` is faster |
| `bench` | `true` or a bench object; default as below | one timing setup for both sides |
| `rounds` | even int, 2 to 16, default 4 (`COMPARE_ROUNDS`) | ABBA rounds in the one batch |
| `outputs` | `"each"` (default) or `"same"` | how outputs are judged (section 6.2) |
| `work` | `"same"` (default) or `"differs"` | `"differs"` asks for a call although the sides' work differs (section 12, question 3) |
| `gpu_type` | string | the GPU for both sides, as on `run` |
| `timeout` | seconds | per item, as on `run` |
| `wait_s` | seconds, default 45 | the pending-reply wait every GPU op takes |

The MCP layer's usual `detail` and `max_bytes` apply too.

A side object takes the launch keys `serve/launch_request_ops.py:LAUNCH_REQUEST_KEYS` already
accepts, minus the ones that belong to the pair: `function` (required), `patch_id`, `version_id`,
`plan`, `shape`, `dims`, `args`, `input`, `grid`, `block`, `shmem`, `cooperative` and
`stored_launch`. `name`, `gpu_type`, `timeout`, `bench` and `cubins` are refused inside a side with
`unknown_key`, so each of them has exactly one place to be said.

The pair's bench is resolved once, to one concrete bench object, before either side is exported,
and that object (never `true`) is what each side's export receives. This matters because
`serve/run/resolve.py` replaces `bench: true` with each side's own plan table, so passing `true`
through would let two plans time their sides differently. The rule:

- an explicit bench object in the request is used as it is;
- with `bench: true` or no `bench`, both sides' plans are read first, and each side's bench is
  what a run of it would time with: its plan's table, or `DEFAULT_BENCH`
  (`plan_eval.py:DEFAULT_BENCH`) when the plan has none. Two equal benches give that bench, so a
  plan that says `bench = true` or states the default times alike with a plan that has no table.
  Two that differ refuse with `pair_bench_differs`, because the paired verdict needs both sides
  timed the same way (the same L2 mode, warm-up and launches per sample).

### 4.3 Example

The 04-02 pair at shape `b1`:

```json
{"name": "case_studies__04-02_cross_cta_sums_dd0802c2", "gpu_type": "RTX-PRO-6000",
 "a": {"function": "rmsnorm_row", "shape": "b1"},
 "b": {"function": "rmsnorm_cluster", "shape": "b1"},
 "outputs": "same", "bench": true}
```

The reply at the default `detail: "standard"`:

```json
{"ok": true, "stage": "done", "mode": "pair", "run_id": "rn_...", "name": "...",
 "gpu": {"device": "RTX PRO 6000 Blackwell Server Edition", "gpu_uuid": "1a2b3c4d",
         "gpu_type": "RTX-PRO-6000", "items": 8, "same_gpu": true},
 "a": {"function": "rmsnorm_row", "version_id": "v_...", "patch_id": 0,
       "plan": {"name": "rmsnorm_row", "hash8": "..."}, "shape": "b1",
       "launch": {"grid": [1, 1, 1], "block": [256, 1, 1], "shmem": 0},
       "outcome": {"state": "pass"}, "median_us": 8.67, "cv": 0.01, "iters": 9000},
 "b": {"function": "rmsnorm_cluster", "launch": {"grid": [8, 1, 1], "block": [256, 1, 1],
       "shmem": 0, "cluster": [8, 1, 1]}, "outcome": {"state": "pass"}, "...": "..."},
 "outputs": {"mode": "same", "state": "pass", "n": 1, "worst": null},
 "timing": {"call": "FASTER", "delta_pct": -21.0, "noise_pct": 1.4, "rounds": 4,
            "order": "ABBAABBA", "rule": "kbox paired_verdict over 4 ABBA rounds ...",
            "time": "per_launch", "l2": "memset_read", "round_delta_pct": [-20.7, -21.3, ...],
            "launch_differs": ["cluster", "grid"], "caveat": "the two runs launch differently ..."},
 "text": "b rmsnorm_cluster FASTER -21.0 % (noise 1.4 %; 8.67 -> 6.85 us) vs a rmsnorm_row, one dispatch on RTX PRO 6000 [1a2b3c4d], 4 ABBA rounds; outputs PASS"}
```

The numbers above are illustrative, taken from the two separate runs in `22_b1_ledger.json`, not
from a pair run.

## 5. How the batch is built

The module is `serve/pair_ops.py`, with `_op_bench_pair` in the op table and
`PAIR_KEYS` / `PAIR_SIDE_KEYS` beside it. The steps:

1. **Validate the request.** Unknown keys, a bad `rounds` (odd, under 2 or over 16), and a side
   without `function` refuse with `bad_request` or `unknown_key` before anything is built. A
   boundary that is not configured refuses here with the same words the sweep uses
   (`no_boundary`), before any export.

2. **Resolve the bench, then each side.** Resolve the bench as section 4.2 says. Then call
   `serve/launch_request_ops.py:export_request` once per side with `{name, gpu_type, timeout,
   bench: <the resolved object>, **side}`, inside one `kbox_client.py:_recording_staged_blobs`
   scope, so the rebuild callback of step 6 can restage. The judge seam depends on `outputs`:
   - `outputs: "each"` uses `SWEEP_SEAM`, so each side's item is what a single run of that side
     would send: its own cubin, plan, grid, block, shared memory, cluster from the cubin, inputs,
     readback and `expected`.
   - `outputs: "same"` uses `SWEEP_COMPARE_SEAM`, which applies the compare readback shrinks and
     the not-judged marks a compare uses, and can answer `capture_off` in `_judge`. The pair checks
     `capture_off` and refuses with it, as `serve/sweep_ops.py:_sweep` does.

   Either way each side hands back its `_judge` block for decoding and judging. A side that refuses
   makes the pair refuse with `pair_side_refused`, carrying the side's own `code`, `error` and
   `hint`. That includes the arch refusal `export_request` already runs per side, so a GPU that
   cannot load one side's cubin is reported as that side's refusal.

3. **Check the pair before the GPU is spent** (section 7 has the codes). One GPU must accept both
   cubins (`launch/gpu.py:arch_accepts` for each side's `launch/gpu.py:cubin_arch`), and when
   the request names no `gpu_type`, the two sides must resolve to the same GPU type. Only GPUs
   that can be picked count, and a cubin whose arch does not read, or a serve with no catalog,
   cannot tell, so the worker decides, as run's own preflight leaves it
   (`launch/gpu.py:preflight_refusal`). The two sides' buffers must fit together on the board
   (step 5), and the items must fit one dispatch.

4. **Lay out the items.** Call `mcp_bench.py:abba_plan(bench, rounds)`, which returns `(first,
   copies)`. A0 and B0 carry `first` as their benchmark (the benchtime divided by the rounds), and
   the copies are `[(1, b), (0, b), (0, b), (1, b), (1, b), (0, b)]` for 4 rounds, each made with
   `mcp_bench.py:round_copy` from that side's own item. The batch is then A0 B0, B1 A1, A2 B2, B3 A3
   (8 items, ABBAABBA). Round 0 is the only round read back and judged. Each copy is decoded with
   its side's ctx and its arguments set to `read_back=0`, as `mcp_exec.py:_Batch.build` does.
   Each copy is still checked by KernelBox's benchmark verify: against the side's wire `expected`
   when it has one, and otherwise only against the copy's own first launch, because an expected that
   is judged on the host (a bf16 one, `mcp_exec.py:_RunOutputs._worker_expected`) never goes on the
   wire.

5. **Fit the limits.** Three limits apply, and each has its own refusal.
   - The dispatch: `mcp_exec.py:dispatch_limit_refusal` (items and inline readback) and the request
     budget (`serve/sweep_ops.py:_request_budget`) are applied to the whole batch. When they do
     not fit, the pair refuses with `pair_dispatch_too_large` before anything runs. It never drops
     the round copies to time one a b round in their place, because one round times a before b
     every time, which is the order effect the rounds exist to cancel, and the reply would read as
     a balanced pair. When only the round copies break the limits, the refusal names the
     rounds asked (`rounds_asked`) and the most even rounds that fit (`rounds_fit`, with `hint`
     "rounds: N"), or `rounds_fit: 0` when not even two rounds fit. A side whose item is large is sent with `cubins: "ref"` (staged
     once and named by sha256), through the sweep's own export helper,
     `serve/sweep_ops.py:export_item`.
   - The device: because a grouped session and the seed memo can keep both sides' buffers resident
     (section 2.4), the pair adds both sides' allocations (`launch/inputs.py:total_alloc_refusal`'s
     arithmetic over both argument lists) and refuses with `pair_inputs_too_large` past the per-run
     cap `KSCOPE_RUN_MAX_TOTAL_BYTES` (2 GiB by default). This is conservative: on an ungrouped
     batch the sides never overlap. The per-run cap was chosen over the board's memory (section 12,
     question 7).
   - The time: a split under 10 ms per item makes `abba_plan` drop to one round by itself
     (`mcp_bench.py:abba_one_round_why`). The pair reports that as `pair_one_round` too, naming the
     cause.

6. **Dispatch once.** Send the items through `mcp_exec.py:_dispatch_with_restage` with a rebuild
   callback built like the sweep's (`serve/sweep_ops.py:_restaged` over the recorded blobs), and
   decode them with `mcp_exec.py:decode_results`. Decoding also runs the worker-seed agreement
   check (`mcp_result.py:_worker_seed_disagreement`). That check only proves that items with the
   same resolved recipe saw the same bytes, so it is not, on its own, a proof that the two sides
   saw the same inputs (section 6.2 adds that). A whole-dispatch failure (a `KboxMcpError`, the
   queue, the deadline) or a cancel refuses with that failure's own code, as `run` does
   (`mcp_exec.py:_unsent_refusals`). A rebuild that has to send the cubins inline, because the
   server stopped taking staged references, fits the limits of step 5 again and refuses with the
   same `pair_dispatch_too_large`, so a retry never sends more than the first try was allowed to.

7. **Check that every item came back, and on which GPU.** `decode_results` zips results with items,
   so it would silently drop a missing slot. The pair first checks that the number of results equals
   the number of items, and refuses with `pair_results_missing` when it does not.
   `kbox_client.py:run_cubin_batch` counts first and raises, and its error carries both counts,
   so the pair answers `pair_results_missing` either way. It then reads
   `gpu.uuid` from every raw result, the copies included:
   - two different UUIDs refuse the whole pair with `pair_split_gpus`;
   - a round-0 item that failed is `pair_item_failed`, whether or not it named a GPU;
   - a copy that failed, with or without a UUID, withholds that round (`pair_timing_withheld`);
   - a successful item with no UUID makes no call (`pair_gpu_unknown`), because "one board" is then
     unproven.

   Only after this does any time get read. The check belongs in one shared helper, generalised from
   `ktime/boundary.py:batch_gpu_uuids` so that it returns a refusal rather than raising a ktime
   error, and so that the compare path can use it too. That helper is `mcp_result.py:batch_gpus`,
   which the compare path already uses (section 12, question 6).

8. **Judge outputs, then times** (section 6), store the run and its ledger rows (section 6.3), and
   reply.

`mcp_exec.py:run_cubin_batch_mcp` is not used, because it builds its items from raw runs with one
`expected` and one `input_transform` per dispatch, while the pair's items arrive already built by
`export_request`, each with its own. Several functions in `serve/timing_verdict.py` key on
`mode == "compare"` and on the side names "original" and "patched": `bench_rounds_block` (which also
hard-codes `COMPARE_ROUNDS`), `rounds_of`, `_sides_of`, `_verify_failed_why`, `withhold_times` and
`timing_block`. Every one of them takes the mode's side names as a parameter, and the pair passes
"a" and "b". A caller that names none gets the names of the reply's own mode
(`serve/timing_verdict.py:sides_of`), so the compare keeps "original" and "patched" byte for byte,
and a pair reply that reaches a caller such as the ledger is still read as two sides.
`withhold_times` matters most here: with `mode: "pair"` as the code stood, it would withhold only
a top-level benchmark and leave both sides' times readable. `serve/timing_verdict.py:subject_of`
keeps the mode "pair" too, so a pair never takes a single run's or a compare's row as its
previous run.

A sanitizer run, `numscope`, `capture` and `same_as` are not pair keys. A sanitizer run is timed by
itself on purpose, and the others belong to a single run.

## 6. The verdict and the ledger

### 6.1 The timing call

The call is `serve/timing_verdict.py:same_dispatch(a0, b0, gpu, rounds)`, the rule a compare uses: `paired_verdict` over the kept ABBA rounds, with round 0 required, unbalanced orders dropped
to the largest set with as many A-first as B-first rounds, and the noise floored at the coarsest
timer step of any block. `call` is FASTER, SLOWER, PARITY or INCONCLUSIVE.

On top of the rule, the pair adds these gates. Each one leaves the call null or INCONCLUSIVE and
names itself in `timing.why_code` as well as in words in `timing.why`.

- **The GPU.** Every item came back and named one UUID (section 5, step 7). Otherwise there is no
  call.
- **Checked outputs.** A pair compares two different kernels, so a time only counts when the result
  behind it was checked. Each side must pass its own plan's checks (outcome `pass` or `identical`),
  or the pair must have `outputs: "same"` and b must agree with a. A side whose outputs fail gets
  `pair_outputs_not_correct`, a side with nothing to check (outcome `ran`) in an `outputs: "each"`
  pair gets `pair_outputs_unchecked`, and an `outputs: "same"` pair whose sides disagree gets
  `pair_outputs_disagree`. This is stricter than `bench_ledger vs`, which only notes `unchecked`.
- **The same work.** `serve/timing_verdict.py:launch_key` is not enough to say two different kernels
  did the same work: it lists buffer counts and scalar values by parameter position and leaves out
  element types, buffer roles and input fills. The pair builds a work key per side instead, from
  each parameter by name: its kind, element type, count and role, the resolved fill recipe of each
  buffer the kernel reads (pattern, seed, salt and parameters), a buffer's placement when the plan
  sets one (`place`), and each scalar's value. A
  page_side table names the buffer it measures, and a scalar the worker supplies (`gpu_id`,
  `num_gpu`) is keyed by that spelling, not its placeholder value. Values compare with their JSON
  type (true is not 1), and a whole number past 2^53 is spelled `["int", digits]`, so the web UI
  reads the key exactly. The two keys must be equal. A difference only in launch shape (grid, block, shared memory, cluster, the
  `SHAPE_KEYS`) keeps the call and adds `launch_differs` and `SHAPE_CAVEAT`, exactly as
  `bench_ledger vs` does, because "the same work laid out differently" is the whole point of most
  pairs. Any other difference makes no call (`pair_work_differs`) and names the parameters that
  differ, unless the request opts in with `work: "differs"` (section 12, question 3).
- **The same chaining.** When the bench lets KernelBox choose the launches per sample
  (`launches: "auto"`), two kernels of different length may chain different counts, and a chained
  launch starts from the previous launch's L2 state. Sides that chained different counts get no
  call (`pair_launches_differ`), with a hint to set a fixed `bench.launches`.
- **A withheld timing.** When KernelBox withholds any round's benchmark, or an item fails, the
  pair runs `serve/timing_verdict.py:withhold_times` (generalised as section 5 says, so it moves
  both sides' times out of the reader's way) and the call is INCONCLUSIVE with
  `pair_timing_withheld`.

The reply also carries each item's `sm_clock_mhz` before and after, which KernelBox already
returns. Whether the pair should also run kbox's clock guard
(`studio/kernelbox/python/kernelbox/_remote_report.py:clock_guard`), which flags a pair whose two
arms ran at SM clocks more than 2 % apart, both in the median round and between the arms' medians,
was decided as report only (section 12, question 4): the reply carries both arms' clocks and a
caveat past 2 %, and the call stands.

### 6.2 Outputs

With `outputs: "each"` (the default), each side is judged against its own plan's `expected` and
readback, exactly as a single run of it would be, and `outputs` reports both sides' outcome states.

With `outputs: "same"`, b's round-0 outputs are also judged against a's in the same dispatch. That
is stronger than `run {same_as}`, which compares b against a stored digest of an earlier
run, because here both read the same input bytes in the same batch. Three preconditions are checked
before dispatch, and each failure refuses and names the buffers:

- **Matching outputs.** Both sides name the same output buffers, by name, with the same element
  types and counts (`pair_outputs_unmatched`).
- **The same inputs.** Every buffer the two sides name alike starts from the same bytes
  (`pair_inputs_differ`), the written ones too, because a kernel also reads a buffer passed through
  a non-const pointer, an accumulator, an in-place buffer and the unwritten part of an output.
  Each is compared by the digest of the bytes its wire seed carries, and otherwise by its fill
  recipe. The salt is part of the recipe wherever it changes the bytes
  (`seed_policy.py:position_dependent`): without an explicit one, some fill patterns are salted by
  the argument index (`seed_policy.py:fill_salt`), so the same plan fill at two parameter positions
  gives different bytes, while a zero, constant or sequence fill ignores its salt and reads alike
  at any position. A fill built on the host is compared by its bytes' sha256.
- **The same readback.** Both sides read back the same window of every compared buffer, so the
  comparison covers what it claims to (`pair_outputs_unmatched`).

The comparison itself cannot call `serve/run/verdict.py:compare_outputs` as it is, because that
pairs outputs by position, compares only the shorter of two value lists, and takes one `meta` for
both sides. The pair adds a small adapter that reorders b's outputs into a's parameter order by
name and passes b's plan tolerances, and then uses `compare_outputs` and
`acceptance.py:evaluate` the way `serve/run/verdict.py:judge_run_pair` does.

Kernels that lay out their data differently keep `outputs: "each"` with named check plans, as the
case studies already do.

### 6.3 What is stored

**The run.** Runs are rows of `rindex.json`, written by `serve/run/records.py:persist_run_record`.
The pair is one row there with `kind: "pair"`, which `serve/runs_ops.py:KINDS` gains. A row has
one `function`, `cubin_sha256` and `version_id`, and `serve/runs_ops.py:_state_match` and the
web UI's lookups rely on them, so a pair row carries b's in those fields (b is the side the person
is working on) and both sides in full under `sides: {a, b}`, each with its function, version id,
patch id, cubin sha256, plan, shape and launch. The pair's `bench_rounds` block, its `timing` and
every item's GPU UUID are stored with it. Each side's readback goes to its own run file, through
`serve/run_h5.py:write_run_h5` once per side with that side's params, and the row names both files.

**The ledger.** The ledger gets two rows through `serve/ledger_ops.py:_append_entries`, one per
side, each with:

- `mode: "pair"`, `slot` 0 for a and 1 for b, and the usual `function`, `version_id`, `patch_id`,
  `gpu_uuid`, `device_name`, `l2`, `launch` and pooled stats from `serve/timing_verdict.py:pool_side`;
- `side` set as for a single run of that side ("patched" when a patch ran, else "original"), so the
  readers that group by `side` keep working: `serve/ledger_ops.py:_summary` (baseline, best,
  fastest), `serve/runs_ops.py:_bench_join` and `serve/runs_ops.py:_with_bench`, and
  `serve/exptree.py:_bench_row`. Because both rows share one `run_id`, `_bench_join` must key a
  pair's rows by `pair_side` too, or a's time would overwrite b's;
- `pair_id` (the pair's run id) and `pair_side` ("a" or "b");
- `shape`, `plan` (name and hash8) and `input_layers` as resolved, which other ledger rows do not carry
  and which the `same_board` hint below needs;
- on b's row only, `pair_call`, `pair_delta_pct` and `pair_noise_pct`, so a listing can show the
  result without opening the run.

`mode: "pair"` keeps these rows out of `timing.prev` for single runs, as compare rows already are,
because `serve/timing_verdict.py:row_subject` includes the mode. A withheld pair's rows get
`outcome: "timing_withheld"`, as a compare's do.

**Reading it back.** `bench_ledger {name, pair: run_id}` returns the stored call and both sides,
and refuses with `not_found` when the run id is not a pair. `bench_ledger {vs: [x, y]}` keeps its
across-runs meaning. `serve/ledger_ops.py:_vs_row` would quietly take slot 1 of a run with two
rows, and `vs` refuses the same id twice, so a pair's rows cannot be addressed through `vs`. When
either id in `vs` is a pair, `vs` refuses with `pair_run` and a hint naming `bench_ledger {pair}`.

**The hint.** The `same_board` hint (`serve/ledger_ops.py:SAME_BOARD`) changes to name `bench_pair`.
It fills the two sides from the two rows it was given only when both rows carry their shape, plan
and input layers (rows written after this change). For older rows it names the functions and says
which keys to add, so it never proposes a pair that times another shape than the runs it replaces.

### 6.4 As built

The verdict is `serve/pair_verdict.py`, which judges a `serve/pair_ops.py:PairBatch` without
reading or writing a file, and `serve/pair_ops.py:_op_bench_pair`, which dispatches, judges, stores
and replies. `serve/pair_verdict.py` is its own module because the verdict is pure and the op's
module already held the request and the dispatch. These details were settled while building it.

- **The reply.** Each side carries what ran (`function`, `version_id`, `patch_id`, `plan`, `shape`,
  `launch`, `cubin_sha256`, `input_layers`, `params`), its `outputs` and own `expected_verdict`, its
  `benchmark` pooled over its rounds (`serve/timing_verdict.py:pool_side`, as a compare pools), and
  the per-side row of `serve/timing_verdict.py:_sides_of` flattened beside it (`median_us`,
  `mean_us`, `cv`, `iters`, `worker_s`, `seed_s`, `benchmark_s`, `items`). There is no
  `timing.sides`. `serve/timing_verdict.py:withhold_times` moves the flattened times
  (`serve/timing_verdict.py:SIDE_TIME_KEYS`) to `withheld_rounds_raw.<side>_flat`, so a withheld
  pair shows no time anywhere. `outputs` is `{mode, state, sides}` plus, under `"same"`, `same`
  (the state of b against a), `compare` (the compare rows) and `verdict`. The pair has no
  `timing.prev`, because no earlier run of a pair is its baseline. A side on a launch nobody set
  carries its `default_launch`, and the reply leads with a `warning` that names the side, as a run
  leads with its own. When both sides take the same params, an MCP reply lists them once, on a,
  and b's `params` reads `{"$same_as": "/a/params"}` (`serve/mcp_binding.py:slim_reply`).
- **The outcome.** `serve/run_outcome.py:side_outcome` reads each side as a single run of it, with
  a side whose benchmark or timed copy failed made `unverified` as a compare's patched side is
  (`serve/run_outcome.py:_side_held`). A timed copy that only timed out (`bench_rounds` marks it
  `timed_out`, from the worker's structured timeout) withholds its time but keeps the side's
  state. A phased run's timeout is not marked yet, since telling which side it belongs to is the
  hard part. `serve/run_outcome.py:pair_outcome` takes the worst part.
  With `"each"`, a side with nothing to check makes the pair `ran`; with `"same"`, the sides'
  agreement is the check. `serve/run_outcome.py:outcome` reads a `mode: "pair"` reply that way, so
  a stored reply reads the same again.
- **The gates' order.** All the gates that fire are listed in `timing.why_codes`, and the first
  decides the call and fills `why_code` and `why`. The order is the GPU, the withheld timing, the
  checked outputs, the work and the chaining. The withheld timing comes before the outputs (section
  6.1 lists it last) because a side whose timed copy was withheld reads `unverified`, which is the
  withheld timing's finding and not a wrong output, so the outputs gate leaves such a side to it.
- **The work key** (`serve/pair_verdict.py:work_key`) counts every buffer's starting fill, the
  written ones too, because a kernel may read a buffer it writes (the same reason the `"same"`
  precondition compares every shared buffer). Two fills are alike when the digests of their
  starting bytes agree, and otherwise when their resolved wire recipes do
  (`serve/pair_verdict.py:_same_fill`), so a packed buffer, which has a recipe and no seed of its
  own, compares with its unpacked twin. A fill whose recipe does not read never matches.
  `timing.work_differs` names the parameters, and `timing.work_caveat` and `timing.why` say what
  differs about each.
- **`outputs: "same"`** judges with b's plan tolerances and no pinned predicate, because a pinned
  predicate judges one function against its reference (`serve/pair_verdict.py:same_outputs`).
  b's judgement marks (a buffer not judged, a probe, a measured table) ride beside a's, so a
  buffer either side does not judge vouches for nothing, and a verdict that compared nothing is
  `pair_outputs_unchecked`, not a disagreement. Every written buffer must come back from both
  sides, while an input that only one side read back is not compared, and neither is a probe or a
  measured table on either side, which the precondition leaves out too.
- **The chaining** is compared round by round, because each round sets a's time against b's: the
  same counts in other rounds (a chaining 1 then 4, b 4 then 1) are `pair_launches_differ`.
- **The clocks** are `timing.clocks`: each side's `{round, before, after}` per round, the arms'
  medians (`a_mhz`, `b_mhz`), `diff_pct`, `arm_diff_pct`, `limit_pct` and `flagged`, or
  `available: false` with why. A flagged pair gets `timing.clock_caveat`. The rule is kbox's clock
  guard, which has lived in `kerneltools.power.clock_rule` since M5, so this reply and
  `studio/kernelbox/python/kernelbox/_remote_report.py:clock_guard` read one copy.
- **The thermal conditions** of a phased pair are `timing.thermal`
  (`serve/timing_verdict.py:thermal_check`, over each round's compact phased summary): each side's
  median starting temperature (`start_c`), measured-phase SM clock (`sm_mhz`), throttle shares
  (`throttle`) and unsettled rounds (`unsettled`), each with its limit and `flagged`, by the rule
  the phased-timing design fixed in advance. A flagged pair gets
  `timing.thermal_caveat`, which names each check that fired and by how much. Like the clock
  caveat it never changes the call. An unphased pair has no `timing.thermal`.
- **The run files.** b's readback goes under the pair's own run id, so a tool that reads a run's
  file by its id finds the side being worked on, and a's under an id derived from it
  (`serve/pair_ops.py:_side_file_id`). Only b's file is copied into the store as the row's `h5`
  blob, so the store holds b's readback and not a's.
- **The run row** (`serve/pair_ops.py:_run_row`) also keeps `outputs`, `outcome`, the bench, the
  whole `timing` and `bench_rounds` (which hold each item's GPU UUID). `runs` lists it as kind
  `pair` with b's time, a's as `base_median_us` (`base_side: "a"`), and a verdict such as
  `pair FASTER -21.0 %; outputs pass`. Retention reads every side's version under `sides`, so a
  side that measured a saved state keeps that state as stored evidence
  (`items/retention_projection.py:run_references`).
- **The ledger rows.** b's row also carries `pair_why_code` and `pair_why` when there is no call.
  When b disagrees with a under `outputs: "same"`, which side is wrong is not known, so both rows
  take outcome `fail` and count nowhere (`serve/timing_verdict.py:row_counts`), and exp_tree
  leaves out every pair row that does not count; a side failing its own check fails its own row.
  `input_layers` is `{args, input, dims}`, each the layers its value came from, read off run's
  `launch_from`. Single-run and compare rows gain `shape`, `plan` and `input_layers` too, because
  the `vs` rows the hint fills from are theirs. The hint (`serve/ledger_ops.py:_same_board`) keeps
  `same_board` as words and adds the filled request as `same_board_pair`, only when both rows carry
  the three keys and took their args, input and dims from the plan. Each side it fills also names
  its run's grid, block and shared memory, so the pair times the launch the run timed. A side
  names its plan and not its version, so the words say which plan and hash8 each run timed: the
  request repeats the runs only while those plans are unchanged, and bench_pair's reply names the
  hash8 each side ran.
- **The op's place.** Besides the op table and `serve/run_pending.py:WAIT_OPS`, `bench_pair` joins
  the lists `sweep` is in (`serve/phased.py:GATED_OPS` and `serve/phased.py:AUTO_VERIFY_OPS`,
  `serve/checkout_ops.py:GATED_OPS`, the cancel note), gets a run's queue credit
  (`serve/op_runner.py:_QUEUE_CREDIT_OPS`), journals a failure past the request as kind `pair`
  (`serve/failed_runs.py:KINDS`), takes the cooperative GPU lease up front
  (`kbox_client.py:GPU_LEASE_PREFETCH_OPS`), and is in the MCP `core` profile with a
  45 s `wait_s` default.

## 7. Refusals and no-call reasons

A refusal answers `ok: false` with a `code`, an `error` in words and a `hint`, and nothing is
timed. The first group refuses before the GPU is spent.

| Code | When | Hint |
|---|---|---|
| `bad_request`, `unknown_key` | a malformed request, or a side key that belongs to the pair | the key list |
| `no_boundary` | the KernelBox boundary is not configured | as `run` and `sweep` say it |
| `pair_side_refused` | one side's own launch refuses (no plan, a bad shape, a layout refusal, or the GPU cannot load its cubin); carries `side` and that side's `code`, `error` and `hint` | the side's own hint |
| `pair_arch_mismatch` | no GPU in the catalog accepts both cubins (`launch/gpu.py:arch_accepts`); an `sm_80` and an `sm_89` cubin pass, because an L4 loads both | rebuild one side for the other's GPU |
| `pair_gpu_types_differ` | the request names no `gpu_type` and the two sides resolve to different GPU types (from their plans or launch settings) | pass `gpu_type` |
| `pair_bench_differs` | the plans' bench tables differ, or only one plan has one, and the request names no bench object | pass `bench` as an object |
| `pair_dispatch_too_large` | the rounds asked (or A0 and B0 alone) pass the item, payload or inline-readback limit of one dispatch; nothing runs, and `rounds_fit` names the most even rounds that fit | `rounds: <rounds_fit>`, a smaller shape, or less readback |
| `pair_inputs_too_large` | the two sides' buffers together pass `KSCOPE_RUN_MAX_TOTAL_BYTES`, so they may not both fit on the board | a smaller shape |
| `pair_outputs_unmatched`, `pair_inputs_differ` | `outputs: "same"` on sides whose outputs, inputs or readback do not line up | use `outputs: "each"` |
| `capture_off` | `outputs: "same"` and a side's compare judge turns its capture off | as the sweep's refusal |
| `pair_same_build` | both sides run one cubin, function, launch and inputs, as when patch 0 of an inline SASS kernel runs its active patch; carries each promoted side's `patch_note` | time the patch against the else twin (`run {compare: true, ref: "ref", bench: true}`, pinned only when every block has an else body) or a CUDA-only copy |

The second group refuses after the dispatch, and writes no ledger rows.

| Code | When | What the reply keeps |
|---|---|---|
| the dispatch's own code | the whole dispatch failed or was cancelled (`mcp_exec.py:_unsent_refusals`) | the queue and wait diagnosis `run` gives |
| `pair_results_missing` | fewer results came back than items were sent | the counts |
| `pair_split_gpus` | the items name two or more GPU UUIDs | each item's UUID (8 hex), and the words "one batch should run on one GPU: retry, and if it repeats, report it as a KernelBox bug" |
| `pair_item_failed` | a round-0 item failed (a fault, a timeout, out of memory) | the side and its reason, as `run` reports a failed side |
| `sm_side_wrong_chip` | a plan's `sm_side` fill was measured on one chip and an item that ran names another chip without having measured that chip's map in place (a KernelBox older than `measured_on`, or a measured map whose bytes, digest and seed echo disagree), or names no chip (the GPU type's hint is dropped, so the next pair measures the chip it lands on), or the two sides read different maps | the side and the two chips |
| `sm_side_refused` | the worker could not measure the map of the chip it ran on (for example one locality domain); running again cannot change it, so it is not retried | the worker's words and code |

The last group does not refuse. The reply is `ok: true` and the sides' times are shown, unless they
were withheld, but `timing.call` is null or INCONCLUSIVE and `timing.why_code` says why.

| `why_code` | Call | When |
|---|---|---|
| `pair_gpu_unknown` | null | a successful item did not name its GPU UUID, so "one board" is unproven |
| `pair_timing_withheld` | INCONCLUSIVE | KernelBox withheld a round's benchmark, a copy failed its verify, or a copy failed |
| `pair_outputs_not_correct` | INCONCLUSIVE | a side's outputs failed its own checks |
| `pair_outputs_unchecked` | INCONCLUSIVE | a side had nothing to check, and the pair is `outputs: "each"` |
| `pair_outputs_disagree` | INCONCLUSIVE | `outputs: "same"` and b's outputs differ from a's |
| `pair_work_differs` | null | the sides' work keys differ in more than launch shape |
| `pair_launches_differ` | null | the sides chained different launches per sample |
| `pair_phased_differs` | null | one side was phased and the other not, or the sides' echoed phased settings differ (a phased item's launch count is the pilot's, so it is never compared) |
| `pair_one_round` | as judged | not a failure: one round was timed because a round would get under 10 ms (`left_out` says so); copies that do not fit the dispatch refuse instead (`pair_dispatch_too_large`) |

## 8. The web UI

The UI is `studio/kernelscope/webui/benchpair.js` (`window.KBenchPair`), which owns
the web UI's door to `bench_pair`, with the card's markup kept in
`studio/kernelscope/webui/timingpane.js:pairCardHtml`.

- **Time against….** The Timing tab's section bar (`studio/kernelscope/webui/timingpane.js:timingControlsHtml`)
  has a "Time against…" button right after "Perf" and "Power". It opens a small dialog
  (`studio/kernelscope/webui/benchpair.js:openPicker`) that picks the other side: another function
  of the artifact (the viewer's function list), or this function at a saved state (`KPair.states`,
  the states the compare chip lists, without the working copy itself). That side's plan (when its
  function has more than one) and shape come from its `plan` read (`plans` and `summary.shapes`).
  The kernel on screen keeps the Plan tab's plan and takes the same shape name while its own plan
  has it, until a shape is picked for it by hand. A checkbox asks for `outputs: "same"`. The
  request (`studio/kernelscope/webui/benchpair.js:pairRequest`) has the other side as `a` and the
  kernel on screen as `b`. The patch stack is the artifact's, so its top rides as `patch_id` on
  `b` and on an `a` that is another function of the working copy, and never on a saved state,
  which is its own frozen build. The bench is `true` (each plan's own, and the serve refuses two
  that differ). When both plans resolve to the same bench table with raw power readings and no
  phases, that table rides in the request so the readings can be retained. Phased timing follows
  the plan on screen. `gpu_type` follows a run's rule: none when the
  plan on screen pins one, else the run's GPU type (`SassEdit.runGpuType`). A `cancel_id` rides
  along, and the busy line's "cancel" stops the request by it (`LaunchPanel.cancelChain`).
- **Who may press.** "Time against…" and the "Time both in one dispatch" button below share one
  gate (`studio/kernelscope/webui/benchpair.js:doorWhy`): not in a look, not while a pair or a run
  is out, not without a GPU, and not while the launch pane refuses a timed run, each with its
  reason on hover. "Time against…" is also shut when there is nothing to time against. While a
  pair runs it holds the launch pane (`LaunchPanel.holdBusy`), so Run, Measure and the other verbs
  wait for it as they wait for each other, and its words read "pairing…". Perf keeps
  its idle width meanwhile, so "Time against…" keeps its place and its words. The busy line and the
  busy chip say a pair runs (`OutputPane.showBusy` with the op "pair"). A pair that lands after
  the viewer moved to another kernel only takes its spinner off that kernel's verdict line, and
  its card waits on its own kernel.
- **The pair card.** The adapter (`studio/kernelscope/webui/benchpair.js:cardOf`) speaks from A, the
  kernel on screen, whichever side of the pair that is. With A on the pair's b (Time against…,
  Time both in one dispatch), Δ = A − B is the pair's own `delta_pct`. With A on the pair's a (a
  stored pair read on its a side's kernel, or a kernel against its own saved state with the working
  build on a), every number is turned to A's view: the call FASTER becomes SLOWER, a delta d
  becomes 1/(1 + d) − 1 (b 20 % faster than a reads "A is 25.0 % slower than B"), the noise is
  taken as a share of B's time, and each round's tick is turned the same way, so the sign, the
  colour, the ticks and the tab's badge all say how A did, and a line says the numbers were turned.
  Its `kind: "dispatch"` changes three things in the card: the foot reads "one dispatch on RTX PRO
  6000 Blackwell Server Edition [1a2b3c4d], 4 ABBA rounds" (the reply's `gpu.device`,
  `gpu.gpu_uuid` and `timing.rounds`), the band is the paired verdict's noise, and
  `timing.round_delta_pct` is drawn as one tick per round on its own axis around zero, in the
  medians' grid, so an order effect shows as ticks on both sides of zero. A FASTER, SLOWER or
  PARITY call draws both medians. A null call (for example `pair_launches_differ`) or an
  INCONCLUSIVE one (for example `pair_timing_withheld`) shows `timing.why` and no time at all,
  because those two medians are not comparable, a refused pair (`ok: false`) shows its error and
  hint and no time, never a zero, and a reply still pending after the page's wait says the pair is
  still running, with its id. `timing.caveat`, `timing.work_caveat` and the reply's `warning` show
  as lines under the card, `timing.clock_caveat` and `timing.thermal_caveat` as marks under the
  sides' power with the server's words on a hover (since M5), a pair of an earlier build of the working copy
  says so, and a mark beside the sides says how the outputs read, the worse of the two sides for a
  stored pair. Two sides of one kernel are named by the state each timed ("saxpy@small at
  v_3d72"). The verdict line shows the reply's `text`.
- **History.** A pair never goes through `OutputPane.showRun`: it is the Timing tab's own result,
  kept per artifact and function for the page's session, so Overview and the other tabs keep the
  last run. `studio/kernelscope/webui/outputpane_render.js:subjectOf` files it under its own
  subject, "pair vs" its a side (for example `art · scale · pair vs saxpy@small · L2 memset_read`),
  and `recordTiming` keeps b's time and spread there when the pair made a call, so it never
  becomes a run's previous run, and a pair with no call leaves no time.
- **Compare with a state.** `studio/kernelscope/webui/outputpane_profile.js:timingPairLoad` first
  looks for a pair of B's state against A's own build, both sides this kernel
  (`studio/kernelscope/webui/benchpair.js:findStatePair`). It reads them from the ledger's rows of
  this kernel by each side's build, because the pair "Time both in one dispatch" makes is filed
  under the working copy's build and B's own runs never list it, so a reload finds it again. Such
  a pair with a call is the card. Then it takes B's timed runs and B's bench pairs. When
  `bench_ledger vs` answers `gpu: "other"` ("different GPUs"), the refusal gains "Time both in one
  dispatch" (`studio/kernelscope/webui/benchpair.js:timeBoth`): `a` is B's state (`version_id`) and
  `b` the working copy (the stack's top), and when the `vs` reply carries `same_board_pair`, its
  sides' plan, shape, grid, block and shared memory repeat the two runs' launches. The pair card
  then takes the refusal's place with the working copy as A, and the tab's badge carries A's
  delta. While the button is offered, the card leaves out the agent's `same_board` words, which say
  what the button does. When a run at B is itself a bench pair, `vs` answers `pair_run`, and the
  page reads that pair with `bench_ledger {pair}`
  (`studio/kernelscope/webui/outputpane_profile.js:timingPairRun`). A pair whose two sides are this
  kernel, one at B's state and one at A's own build
  (`studio/kernelscope/webui/benchpair.js:statePairSide`), is shown as the card with A's side as A
  when it made a call. Without a call it waits behind any other run at B that gets one, as a run
  with no call does, and the button stays offered beside it. Any other pair, or any pair while A's
  build is unknown, is named in words ("its call is against that kernel, not your working copy")
  while the next run at B is tried, with the button offered too.
- **The bench ledger listing.** The Timing tab ends with a "Bench ledger" fold
  (`studio/kernelscope/webui/benchpair.js:ledgerHtml`), read from `bench_ledger {name, limit: 400}`
  once per artifact, run on screen and landed pair. It lists the newest 12 timed runs of the
  kernel on screen, newest first: a single or compare run as one row, and a pair's two rows
  together in one box marked "pair", with the call on b's row (▼ faster, ▲ slower, ≈ the same,
  ≠ no call, with the numbers and the reason on hover) and "open", which reads `bench_ledger {pair}`
  and shows that stored pair on the card (`studio/kernelscope/webui/benchpair.js:storedCardOf`). A
  pair with no call shows no time on either row, as its card does, two rows of one kernel name
  their states, and a ⚠ marks a row whose time counts nowhere by the server's rule
  (`serve/timing_verdict.py:row_counts`: pass, identical and ran count). A pair is listed for either
  of its kernels, and a listed pair always has both rows. The side on screen is the side of this
  kernel, and of two such sides the one at the working build
  (`studio/kernelscope/webui/benchpair.js:onScreenOf`). The newest event wins the card: a pair that
  lands takes it back from an "open" made while it ran, and an "open" whose read answers after a
  newer one, or after a pair landed, is dropped. `SassEdit.storedTimingEntry` leaves pair rows out
  of the stored timing, because a pair's time belongs to its call.
- Numbers stay decimal, tips are `title`s on the tooltip layer's clock, colours are theme tokens
  (`studio/kernelscope/webui/timingpane.css`), and the controls keep their place while a pair runs
  (the CUDA Explorer UI rules).

Where this differs from the sections above: the Timing tab's fold is the web UI's only bench ledger
listing; a no-call pair hides both medians, which is stricter than section 7's
"the sides' times are shown"; a pair is the Timing tab's result rather than a run, so it does not
replace the run on Overview; and a card whose kernel on screen is the pair's a shows the server's
call and numbers turned to A's view.

## 10. The case studies

The case studies' installer and capture format are the lessons' (`demos/lessons/install.py`), and a
step is one tool call with `$from` references to earlier steps. The migration goes in two phases.

**Phase 1: the four lessons with no call.** In 01-01 (L4), 04-02 (RTX PRO 6000), 05-02 (B300) and
06-03 (B300), each `bench_ledger {vs}` step and the two timed `run` steps it pairs become one
`bench_pair` step with the same functions and shapes. Where the second run carried `same_as`, the
pair uses `outputs: "same"`. A pair whose runs carried neither `same_as` nor checked outputs (01-01's
`11_vec4_fits_ledger.json` notes "a side had no expected output to check") first needs a check: a
named check plan with `[expected]`, or `outputs: "same"` when the two kernels share their buffers,
because the pair makes no call on unchecked outputs. A pair whose kernels take different parameters
does different work by the pair's rule, and `work: "differs"` (section 12, question 3) asks for a call
anyway only when both sides' outputs are checked, so no phase-1 pair uses it. Untimed steps that teach `same_as`, `h5_diff` or a check plan stay as
they are. The lesson text that says "no call because the runs landed on different boards" is
rewritten to read the pair's call, and 04-02's main claim (the cluster beats one CTA per row at b1
and b1_64k) is stated again from its new capture. A lesson is recorded with
`install.py --root . --mcp "$KERNELSCOPE_MCP_URL" --only <id> --record`.

**Phase 1 as built.** All 15 `vs` steps of the four lessons are `bench_pair` steps, every pair whose
kernels share their buffers uses `outputs: "same"`, and no step uses `work: "differs"`. Each lesson
was recorded whole, in one fresh `install.py --record` per lesson, so every capture comes from one
build on one serve. These details were settled while building it.

- Two pairs cannot get a call, and their steps expect the no-call instead. 01-01's `soa_pair`
  (AoS against SoA at 8M particles) has nothing to check its outputs: an exact `[expected]` would
  be a 256 MB array, `outputs: "same"` needs buffers of the same names, and `work: "differs"`
  still needs each side to pass its own checks. So it answers `pair_outputs_unchecked`, then
  `pair_work_differs`. 04-02's `batch_pair` reads back only the first row of a 256 MB `y`, and
  the two kernels sum in different orders, so the whole-buffer digests differ past the window and
  `serve/run/verdict.py:compare_outputs` leaves `y` unverified (`pair_outputs_unchecked`). Both
  still show the two times and the delta from one board. A call for them needs a way for a pair
  to vouch for a side by a check-plan item of the same cubin in the same dispatch (section 13).
- A kernel of a few microseconds is a few steps of the timer, so a pair of them needs a fixed
  number of chained launches per sample, the same on both sides. 04-02's batch-1 pairs chain 32
  launches from a warm L2 (a first record at one launch a sample, since superseded, called b1
  PARITY because the timer's step set its noise band), as 01-01's `fits_pair` chains 20.
- `bench_pair` takes no `sol`, so a lesson that teaches `sol` keeps one single timed run for it
  (01-01's `scalar_big`, `scalar_fits` and `vec4_fits`, 05-02's `shfl_big`, 06-03's `tmem_big`),
  and the other GB/s figures are
  bytes over a pair's medians.
- A pair holds both sides' buffers under `KSCOPE_RUN_MAX_TOTAL_BYTES`, so 05-02's big pairs use
  a named plan `mxfp8_*@pair.toml` at 128M values (about 660 MiB a side, where shape big's 256M
  values would be 2.58 GiB for the pair and refuse with `pair_inputs_too_large`).
- The lessons installer counts `bench_pair` as a GPU verb (`demos/lessons/install.py:GPU_TOOLS`),
  so a pair step gets the lesson's `gpu_type`. Record over `--mcp`, not `--base`, because some
  run steps capture `/brief/...` pointers, which only the MCP replies carry.
- Whole records, not carried captures. A partial record that reused the unchanged GPU steps' old
  captures was built and then dropped, because nothing can prove a carried capture measured
  the current build: the cubin's sha256 depends on the serve that built it, through the line tables'
  paths, so the same source gives `a81997438211...` on one serve and `e736c0e5df09...` on
  another, and no byte-identity rule between a record-time build and a later one can be met across
  serves. So the installer keeps this rule: `--steps` re-records only the listed steps of a
  lesson whose capturing steps are the ones its captures/index.json lists, and refuses once steps
  are added or removed, so such a lesson is recorded whole. 

## 12. Design choices

These questions shaped the op, and the code follows each answer. The `work: "differs"` path
(question 3) is kept easy to drop: one key, one gate and its caveat.

1. **Two artifacts: no.** Both sides are functions of one artifact (`name`), because every
   case-study pair is two functions of one file. A side that names an artifact refuses with
   `unknown_key`. Taking a second artifact later only adds a key.
2. **`ref_compare` times on `bench_pair`: yes.** Its timing is
   `a: {version_id: <the pin>}, b: {}`, the grid and cluster limits of `ref_launch` go away, and its
   SASS and value lenses stay (section 14), and the requests that need what
   only a run does keep the run compare.
3. **Pairs that do different work: only on an explicit opt-in.** A request with `work: "differs"`
   gets a call although the work keys differ, and the reply carries the parameters that differ as a
   caveat (`work_differs`). Both sides' outputs must still pass their own checks. Without the key
   the call stays null (`pair_work_differs`). To drop the choice, remove every code line marked
   `WORK_DIFFERS_OPT_IN` (the note beside `serve/pair_verdict.py:WORK_DIFFERS_OPT_IN` lists them:
   the pair's key, its check and key hint, the schema's key, the constants, the branch in
   `serve/pair_verdict.py:pair_timing`, the words of `pair_work_differs`, and the brief's
   `work_caveat`), remove this answer's lines here (the `work` row of section 4.2, the opt-in
   clause of section 6.1, the `work_differs` and `work_caveat` words of section 6.4, and section
   10's note on kernels that take different parameters), and re-pin the tools/list ceiling in the
   op-keys schema test.
4. **The clock guard: report only.** The reply carries each arm's SM clock before and after its
   rounds, and a caveat when the two arms ran more than 2 % apart (kbox's `clock_guard` rule). The
   call stands, because the arms alternate on one board in one dispatch, so clock drift already
   shows as round-to-round noise.
5. **More than two sides: no.** The op stays a pair, so 01-01's nine comparisons are nine pair
   calls. A list of sides would need a new verdict (each side against a baseline) and a new card.
6. **The run compare checks its chips too.** `run {compare: true}` and a program compare read
   every item's chip through `mcp_result.py:batch_gpus`. Two chips withhold every time of the run,
   a failed side's reply and a program's chain times included, with a reason that names both
   boards (`serve/timing_verdict.py:split_gpus_why`). An item that ran but named no chip makes no
   call, as the sweep, ktime and the pair do, and the times stay shown.
7. **The device-memory cap: the per-run cap.** `pair_inputs_too_large` sums both sides' allocations
   against `KSCOPE_RUN_MAX_TOTAL_BYTES` (2 GiB by default), so the catalog needs no memory sizes.

## 13. Side vouching

A pair can vouch for a side whose outputs nothing checks at the size it times. Section 13.2 gives
the design and section 13.5 records how it was built and where it differs from 13.2.

### 13.2 A pair that vouches for a side

**The problem.** A pair makes no call on a side whose outputs nothing checked at the timed shape
(`pair_outputs_unchecked`). Phase 1 left two such pairs, and phase 2 adds nine. In each case a
check exists at a smaller size: a named check plan (`step_soa@check.toml`), a `check` shape whose
`[expected]` holds the answer (02-03's `count`), or a `check` shape that reads every output back
(04-02's rmsnorm pair, 05-01, 06-01). Without a vouch that check is a separate run, often on another board,
so it says nothing about the cubin that was timed.

**The design.** A pair takes one new key, `vouch`, whose value is a set of launch keys. The pair
adds one vouch item per side to its one dispatch: the side's own build (its function, version and
patch, so the same cubin) launched with the vouch's keys, judged in full and not timed. The pair's
`outputs` decides how a vouch is judged, so the key needs no mode of its own.

- **The request.** `vouch` is either one object for both sides or `{"a": {...}, "b": {...}}`. An
  object takes the launch keys `plan`, `shape`, `dims`, `args`, `input`, `grid`, `block`, `shmem`
  and `cooperative`, and nothing else. `function`, `patch_id`, `version_id` and `stored_launch`
  refuse with `unknown_key`, because a vouch always runs its side's own build, and so do `bench`
  and `gpu_type`, which are the pair's. A vouch does not inherit the side's launch keys, so
  02-03's `thr` 0.9 pair vouches at the `check` shape's own `thr`, where its `[expected]` holds. In
  `serve/pair_ops.py`, `PAIR_KEYS` gains `vouch` and a new `VOUCH_KEYS` lists the object's keys,
  both marked `PAIR_VOUCH` as `work: "differs"` is marked `WORK_DIFFERS_OPT_IN`. No plan field is
  added, because a vouch belongs to a comparison rather than to a kernel. It is all reversible:
  without `vouch`, a pair sends and replies as it would without the key.
- **The extra items.** `serve/pair_ops.py:_dispatch` exports each side's vouch through
  `serve/sweep_ops.py:export_item`, with the side's request less its launch keys plus the vouch's,
  and no bench. The judge seam follows `outputs`, as it does for the timed items. The two vouch
  items go after every timed item (A0 B0 B1 A1 A2 B2 B3 A3, then Va Vb), so they cannot change the
  L2 or the clocks the rounds start from, and they are decoded with their own ctx and full
  readback. They count toward the dispatch's limits. Neither a vouch nor a round copy is
  ever dropped: when the dispatch does not fit, the pair refuses with
  `pair_dispatch_too_large`. `serve/pair_ops.py:PairBatch` gains the
  vouch items, their judges and their decoded runs. `serve/pair_ops.py:_layout`, the round copies
  and `serve/timing_verdict.py:bench_rounds_block` see only the timed items, while
  `serve/pair_ops.py:_gpu_refusal` reads every item's UUID, so a vouch on another board is
  `pair_split_gpus` like any other item.
- **How the checked-outputs gate reads it** (`serve/pair_verdict.py:_outputs_gates`). With
  `outputs: "each"`, a vouch item is judged as a single run of its side at the vouch launch
  (`serve/run_outcome.py:side_outcome`). A timed side whose outcome is `ran` counts as checked when
  its vouch passed (`pass` or `identical`). With `outputs: "same"`, b's vouch outputs are judged
  against a's by the comparison `serve/pair_verdict.py:same_outputs` runs, generalised to
  take any two decoded items. A timed comparison that could not judge (state `unverified`, which
  is the `pair_outputs_unchecked` branch) counts as checked when the vouch comparison passed. A
  vouch never overrides a finding: a timed side that fails its own checks stays
  `pair_outputs_not_correct`, and a timed window where b disagrees with a stays
  `pair_outputs_disagree`. A vouch that fails or faults makes the side `pair_outputs_not_correct`,
  with words that name the vouch launch, because the cubin that was timed gave a wrong answer.
  `work: "differs"` still needs each side to pass its own checks, and an `"each"` vouch counts as
  that check while a `"same"` vouch does not, because comparing two different tasks proves
  nothing (the rule of section 12, question 3).
- **The reply and the ledger.** The reply gains `vouch: {mode, a, b}` with each side's launch
  (plan, shape and hash8), its outcome and its cubin sha256, plus `same` under `"same"`.
  `timing.vouched` lists the sides a vouch made checked, and `timing.vouch_caveat` says, for
  example, "a's and b's outputs were checked at shape check by the same cubins in this dispatch,
  not at the timed shape". The `text` line ends "outputs vouched at check". Each ledger row gains
  `vouch: {plan, shape, state}`, and the timed rows keep their own outcome, so
  `serve/timing_verdict.py:row_counts` reads them as before. The web UI's pair card shows
  `vouch_caveat` with the other caveat lines (`studio/kernelscope/webui/benchpair.js:cardOf`).
- **Refusals,** all before the GPU is spent. `pair_vouch_cubin_differs` when a vouch export's cubin
  sha256 is not its side's, which a plan that changes the build would cause. `pair_vouch_unchecked`
  under `"each"` when a vouch launch has nothing to check (no `[expected]` and no pinned predicate),
  because it would vouch for nothing. `pair_vouch_partial` under `"same"` when the vouch items fail
  the preconditions of section 6.2 (`serve/pair_ops.py:_same_outputs_refusal`) or read back less
  than every written buffer whole, because a vouch must compare everything it claims to.
  `pair_inputs_too_large` adds the vouch items' buffers to its sum, which is conservative and
  costs little, since a vouch is small.

**How the two phase-1 pairs would use it.** 01-01's `soa_pair` becomes
`{a: {function: "step_aos_fields"}, b: {function: "step_soa"}, outputs: "each", work: "differs",
vouch: {plan: "check"}, bench: true}`. It needs one new plan, `step_aos_fields@check.toml`: the
same eight particles and answers as `step_aos_vec4@check.toml`, because both kernels use the AoS
layout. The pair then calls with `work_caveat` and `vouch_caveat`. 04-02's `batch_pair` becomes
`{a: {function: "rmsnorm_row", shape: "batch"}, b: {function: "rmsnorm_cluster", shape: "batch"},
outputs: "same", vouch: {shape: "check"}, bench: true}`. The `check` shape reads all 327,680
outputs back, and the lesson's own `cluster_vs_row` h5_diff already shows they agree within
1e-5, the plans' tolerance. Phase 2 uses the same two forms: 02-03's compact pairs take
`vouch: {shape: "check"}` under `"each"`, and 05-01's and 06-01's take it under `"same"`.

**Alternatives considered.**

- **Read back the whole buffer at a smaller batch shape.** This changes what is timed. A whole
  readback has to fit KernelBox's 128 MiB of results per batch for both sides, so each side's
  output would sit inside the RTX PRO 6000's L2 and the DRAM-bound claim would be lost. It does
  nothing for `soa_pair`, whose problem is the missing `[expected]`, not the readback.
- **`outputs: "same"` with a tolerance over the read-back window.** This would call
  `batch_pair` from 16,384 of 67 million values and say "checked". It is the silent heuristic that
  `serve/run/verdict.py:compare_outputs` refuses on purpose, and it does nothing for `soa_pair`
  either.
- **A whole-buffer tolerance compare on the GPU.** This would check the timed shape itself, but it
  needs a new KernelBox verify mode and a worker protocol bump, which is far more than this needs.

**The recommendation is the vouch item, because it checks the very cubin that was timed, on the
same board and in the same dispatch, with a full readback and the plan's own checks, at the cost of
two small items and no KernelBox change.** It is one key and the lines marked `PAIR_VOUCH`, so it
drops as cleanly as `work: "differs"` does.

### 13.5 The vouch as built

The vouch is built as section 13.2 designs it, in `serve/pair_ops.py` (the key, the exports, the
refusals and the layout) and `serve/pair_verdict.py` (the gates, the reply and the words). Every code line it touches carries the marker
`PAIR_VOUCH`, so `git grep PAIR_VOUCH` finds them all, and the note beside
`serve/pair_verdict.py:PAIR_VOUCH` lists where they are, so it drops as `work: "differs"` does.

What it does, in order:

- **The key.** `vouch` is one object for both sides, or per side as `{a}`, `{b}` or `{a, b}`, so a
  pair can vouch only the side that needs it. Under `outputs: "same"` it needs both sides, because
  it compares b's vouch with a's. The object takes only `serve/pair_ops.py:VOUCH_KEYS`. A subject
  key (`function`, `patch_id`, `version_id`, `stored_launch`) refuses with `unknown_key` and words
  saying a vouch runs its side's own build, and a pair key (`bench`, `gpu_type`, `name`,
  `timeout`, `cubins`) refuses as a side's would. `vouch: null` is no vouch.
- **The exports.** `serve/pair_ops.py:_export_vouch` exports each vouching side's function,
  `patch_id` and `version_id` with the vouch's keys and no bench, through
  `serve/sweep_ops.py:export_item`, and drops any `benchmark` from the item, so it is untimed.
  The side's `block` and `cooperative` ride along unless the vouch sets its own
  (`serve/pair_ops.py:VOUCH_CARRIED`), so a check at another size keeps the timed
  launch's block. When the export reads any buffer the kernel writes back in part (a plan's
  `readback`, a head readback), it is asked once more with that buffer's `read_back` set to its
  count, so the vouch item is read back whole.
- **The layout.** The two vouch items go after every timed item (A0 B0 B1 A1 A2 B2 B3 A3, then Va
  Vb), and `serve/pair_ops.py:PairBatch` keeps them apart in `vouch` (a
  `serve/pair_ops.py:PairVouch` per side), so `items`, `layout`, `results`, `runs`, the round
  copies, `bench_rounds`, the clocks and the chaining see only the timed items. The GPU check reads
  every item's UUID, so a vouch on another board is `pair_split_gpus`, with the item's round named
  "vouch". When the dispatch does not fit, the pair refuses `pair_dispatch_too_large` before
  anything runs, with `vouch: true` and words saying a vouch is never dropped when A0, B0 and the
  vouch items alone do not fit, or when the timed rounds alone would have fit and the vouch items
  are what cost them. `rounds_fit` names the most even rounds that fit with the vouch items. A restage rebuild restages the vouch items too and fits the same limits again.
- **The gates.** `serve/pair_verdict.py:_outputs_gates` returns the gates and the sides a vouch made
  checked. Under `"each"` a side whose timed outcome is only `ran` counts as checked when its vouch
  passes (`pass` or `identical`). Under `"same"` a timed comparison that could not judge counts as
  checked for both sides when the vouch comparison passes and no other output gate fired. That
  includes a timed shape that reads nothing back: the compare rule fails such a verdict closed, but
  with no judged buffer out of tolerance a bench_pair stores it as `unverified`, never `fail`, so no
  ledger row fails for a wrong answer nobody saw (`serve/run_outcome.py:same_beyond`; 05-01's
  `rms_pair` was the case). Under a pinned predicate (ref_compare) the
  compare rule's `fail` stands, and a buffer the pin refused counts as out of tolerance whatever its
  plan role. A timed
  side that fails its own checks, and a timed disagreement, stay what they are. Under `work:
  "differs"` only a vouch under `"each"` counts as a side's own check, and a `"same"` vouch leaves
  the pair `pair_outputs_unchecked` with words that say so. A failed vouch item is one of two
  things. The kernel is blamed only on positive evidence that it launched and
  faulted or hung (`serve/pair_verdict.py:_kernel_faulted`), and then the side is
  `pair_outputs_not_correct` ("the cubin that was timed faulted there"), as it is when the
  outputs came back and failed the check ("gave a wrong answer there"). A result that answered
  with outputs it could not decode whole (a short readback) is a wrong answer too when the
  worker's own compare found elements beyond tolerance, or when an element that did come back
  is not the expected one (`serve/pair_verdict.py:_readable_wrong`); only a short
  readback whose elements all match did not run. `_readable_wrong` only decides between a failure
  and `not_run`, and since a vouch that did not complete holds the call (below), it can never let
  a call through, so it does not read packed layouts. Every other failure is `not_run`
  (`serve/pair_verdict.py:_not_run_why`): KernelBox's infrastructure mark (`error_code` or
  `retryable`), a short readback with nothing wrong in it, or any error with no such evidence, such as a seed the staging store dropped before the launch. The
  evidence is the worker's own CUDA status in its words, because KernelBox's error envelope
  (`studio/kernelbox/python/kernelbox/_run_launch.py:_error_result`) has no structured launch or
  stage field: KernelBox's device-exception rule
  (`studio/kernelbox/python/kernelbox/_cuda_hints.py:device_exception`, codes 700, 710 and 714 to
  719 with their names and strings), ported exactly with a citation because it is no declared
  surface, and with nothing that can suppress it, because a vouch item runs a cubin already built
  and none of its text is compiler output; a hang (702, the watchdog's
  `WorkerTimeoutError` and its words); and a captured GPU core or a hang's salvage attached to
  the result.
  Every vouch the request asked for must pass for the pair to make a call : a vouch that did not complete, for any reason
  (it did not run, its readback came back short or could not be decoded, packed or not, under
  `"each"` or `"same"`, or a `"same"` comparison could not judge), holds the call with
  `pair_vouch_not_run`, whose words say what did not complete, whether or not its side needed
  the vouch, because the request asked for that check. It finds nothing, so it fails no row,
  and `timing.vouch_not_run` names such sides. A failure (a device fault, a hang, a coredump, a
  wrong answer) fails its side's row and holds the call. Only a pass lets the call through.
  Under `"same"`, a fault on one side's vouch item stays on that side, and the other side's
  vouch reads `not_run`, because its comparison never happened.
- **The reply.** `reply.vouch` is `{mode, a, b}`, plus `same`, `differ` (the buffers b's vouch
  outputs disagree on) and `why` under `"same"`. Each vouching side carries its `plan` (name and
  hash8), `shape`, `echoed` (whether the worker echoed the cubin it loaded; the refusals already
  hold that cubin to the timed side's own `cubin_sha256`), `sizes` and `timed_sizes` (each
  written buffer's element count at the vouch and at the timed launch), `geometry` when the vouch
  launched with another block, shared memory, cluster or cooperative mode than the timed launch
  (and another grid only when the sizes agree, since a smaller check has a smaller grid by
  design), its own `outcome` as a single run of it reads, its `state` (what the vouch says of the
  side: its own verdict, `not_run`, or under `"same"` the comparison's) and `vouched`.
  `timing.vouched` lists the sides a vouch made checked, and `timing.vouch_caveat` says where, for
  example "a's and b's outputs were checked at plan check (out: 8 elements) by the same cubins,
  untimed, in this dispatch, not at the timed shape big (out: 256 elements) on a and shape small
  (out: 64 elements) on b". When the worker echoed no cubin, "the same cubins" becomes "the same
  exported cubins as the timed items (one blob per side in this dispatch, each sha256 compared as
  sent; the worker did not echo their hashes)", and a clause such as "(b's vouch launched with
  block 128x1x1 where the timed launch used 64x1x1)" for a `geometry` difference. The text line
  says the timed launch first and then where the check was ("; outputs UNVERIFIED at the timed
  launch; vouched: b's outputs were compared with a's at shape check (out: 8 elements)"), the
  brief carries `vouched`, `vouch_not_run` and `vouch_caveat`. The web UI's pair card writes its
  own vouch line from the structured facts (`timing.vouched`, `vouch.mode` and each side's plan,
  shape, sizes, geometry and echo; the stored card reads the same facts from its ledger rows), in
  its own letters, the kernel on screen being A whichever side of the pair it is. A fact the
  reply or a row lacks is unknown, never false, so the card says nothing it cannot read: a stored
  row written before the ledger kept these facts shows its own stored words as they are, with
  the note below. Server text
  (the reason, the caveats, a warning, a refusal, a worker's error) is shown word for word and
  never rewritten, because no rule can tell a side from a buffer named `b`, an article or a
  worker's own words. When the card's letters are swapped against the pair's (the
  pair's b on screen), one plain note beside that text says "In the server's words, a is this
  card's B and b is this card's A." Both cards decide their outputs mark the same way, from the
  server's own states and gates: the pair's outputs state (the stored card reads it from b's
  ledger row, `pair_outputs`, with every gate code in `pair_why_codes`; a row written before
  them falls back to the worse of the two rows), each side's state, and whether a vouch counted
  for it. `unknown`, `unverified`, `error` and `fail` are never "passed", and neither is a
  missing state, so a faulted vouch reads "✗ outputs" and an output nobody could judge "⚠
  outputs unknown" on the live and the stored card alike. A call held because a
  requested vouch did not complete never wears a check mark: both cards mark it "⚠ vouch did not
  complete" when the timed sides passed or only ran, and any other outputs gate takes the check
  mark away too. It marks the outputs "✓ outputs at a check launch" rather than "⚠ outputs unchecked" only when every side
  either passed its own checks or only ran and was vouched for, and no output gate holds the
  call, so a side the server calls unverified or failed keeps its own mark. `gpu.items` counts the vouch items. A pair without
  `vouch` replies as it did before.
- **What is kept.** Each ledger row gains `vouch: {plan, shape, state, vouched, words}`, plus the
  structured `mode`, `sizes`, `timed_sizes`, `geometry` and `echoed` the stored card writes its
  line from, where
  `words` (`serve/pair_verdict.py:vouch_words`) names where that side was checked when its vouch
  counted, and `bench_ledger {pair}` reads it back per side. The run row keeps `reply.vouch`, and
  its `timing` keeps `vouched` and `vouch_caveat`, and the `runs` listing's verdict adds where the
  vouched sides were checked ("outputs ran at the timed launch; b checked at plan check", or under
  `"same"` "b compared with a at shape check"). The stored pair card
  (`studio/kernelscope/webui/benchpair.js:storedCardOf`) shows each side's words in the card's
  letters, with the same outputs mark. The vouch items' readback goes to no run file.

Where it differs from section 13.2, and why:

- **Same bytes, inside the dispatch.** The vouch must run
  the very bytes the timed items ran. Before the GPU,
  `serve/pair_ops.py:_vouch_refusal` compares the
  export's dispatched and source cubin sha256 with its side's, so a plan or a cluster injection
  that changes the bytes refuses `pair_vouch_cubin_differs` with `found_at: "request"`. Inside the
  dispatch one rule holds for every item of a vouching side, each timed item and the vouch
  (`serve/pair_ops.py:_vouch_bytes`): the sha256
  of the cubin it carries in the batch as sent must read, read as mcp_exec reads it
  (`serve/pair_ops.py:_wire_sha`: an inline cubin's decoded bytes, a `{data_z64, sha256}`
  reference's decoded bytes, a staged `{file, sha256}` reference's sha256), never by its wire
  form, which may differ between items; the worker's echo of the cubin it loaded
  (`kernels[0].cubin_sha256`), where there is one, must equal that sha256, or the pair refuses
  `pair_vouch_cubin_differs` with `found_at: "dispatch"` (502, a KernelBox bug, with no ledger
  rows); and all of those sha256 values must be one, and the export's. A real KernelBox worker
  echoes every run result's cubin
  (`studio/kernelbox/python/kernelbox/_run_gpu.py:kernel_provenance`). When the rule holds,
  the side's items are one blob in this dispatch by construction and the vouch counts. With
  every item echoed the words say "by the same cubin"; otherwise they say what proved it, "by
  the same exported cubin as the timed items (one blob in this dispatch, its sha256 compared as
  sent; …)", ending "the worker did not echo its hash" when no item echoed, or "the worker
  echoed it for 2 of 5 items" when some did (`echoes` in the reply's vouch side counts them).
  Anything short of the rule (a sha256 that does not read, items sent other cubins) leaves the
  vouch `not_run` ("it ran, but …"), whatever it answered, so it holds the call. The
  request-only check of 13.2 was not enough, because nothing then proved what the worker
  loaded.
- **Honest words.** 13.2 had the text end "outputs vouched at check". Every place a person reads
  the call now names the vouch's plan or shape and its sizes, and says the check was not at the
  timed launch, so nobody reads it as "these timed outputs were checked" (the integrator's rule).
  No reader cuts them: names in the words are bounded at 64 characters
  (`serve/pair_ops.py:_bounded`), a sentence past `serve/pair_verdict.py:VOUCH_WORDS_MAX` (1,000)
  drops its sizes, the brief and the ledger keep it whole, the standard reply keeps a caveat to
  1,200 characters, and the text line and the `runs` verdict say "at the timed launch" before any
  name, so a cut of a long line keeps it. A passing vouch raises neither the pair's outcome nor a
  timed row's: a side that only ran still reads `ran`.
- **A new refusal, `pair_vouch_refused`.** A vouch launch that refuses on its own (a plan the
  function lacks, a bad shape) carries the vouch's `vouch_code`, `vouch_error` and hint, as
  `pair_side_refused` carries a side's. 13.2 named no code for it.
- **`pair_vouch_unchecked` reads `[expected]` only.** 13.2 also counted a pinned predicate, but a
  pair side's own outcome reads only its expected verdict, and a pinned predicate judges one
  function against its reference, so a predicate alone would still vouch for nothing.
- **A whole readback in both modes.** 13.2 had `pair_vouch_partial` for `"same"` only. The pair
  reads every vouch back whole, which also matters under `"each"` for an expected
  output judged on the host (a bf16 one), so a whole readback that the export refuses (past the
  readback budget) is `pair_vouch_partial` in either mode. Under `"same"` the code also covers the
  section 6.2 preconditions at the vouch launches, and it carries the precondition's own code as
  `precondition`.
- **A vouch whose kernel faulted or was wrong counts nowhere.** 13.2 kept the timed rows' own
  outcomes. A passing vouch still does, but a side whose vouch kernel faulted or gave a wrong
  answer gets ledger outcome `fail`, and a `"same"` vouch disagreement fails both rows, as a timed
  disagreement does, because each is evidence against the cubin that
  was timed. The pair's own outcome says so too (`fail`, or `error` when every failed vouch
  faulted, with a note naming only the side that failed), because
  `serve/run_outcome.py:pair_outcome` reads `reply.vouch`, so `outputs.state`, the text and the
  run row agree with the gate, and a stored reply reads the same again. A vouch
  that did not run (`not_run`) fails nothing, as the gates bullet says.
- **A `"same"` vouch must do the same work.** Agreeing outputs prove nothing when the two vouch
  launches take other scalars or fills (saxpy at a = 2 and scale at a = 3 both give 3 from ones),
  so under `"same"` the vouch sides' work keys (`serve/pair_verdict.py:work_differs`) must match,
  or the pair refuses `pair_vouch_partial` with `precondition: "pair_work_differs"` and the
  parameters. 13.2's preconditions compared only the buffers.
- **A `"same"` vouch that disagrees is `pair_outputs_not_correct`,** with words naming the vouch
  launch and the buffers, not `pair_outputs_disagree`, so a reader can tell that the vouch found
  it. A timed disagreement still comes first among the gates when both happen.
- **A small vouch block.** The reply's vouch sides carry no launch, no cubin sha256 (the timed
  side's own names it) and no words, and the ledger computes each row's words itself. Each side's
  `h5_path` is an item-store reference of about 90 bytes, so the MCP reply also names b's matching
  `params` by a pointer to a's (section 6.4, "The reply"). The MCP standard reply of a pair with
  both sides vouched then stays at about 7,770 bytes, under its 8,192 (measured with a faked dispatch). A pair whose work differs (with `work_caveat`), or an
  `outputs: "same"` pair over three read-back buffers, is past 8 KiB in that fake with or without
  a vouch, so it is outlined at the 8 KiB minimum `max_bytes` and whole at the 64 KiB default.
- **Help and the schema.** The schema's `vouch` key costs 125 bytes of tools/list. Its note (the per-side forms and the carried keys)
  is served by help and not by tools/list, and the loop help names the key in one clause.
- **Not built.** The named check plans that 05-01 and 06-01 need for their tolerances are lesson
  work, and `vouch: {plan: "<name>"}` takes them as it takes any named plan.

## 14. ref_compare on bench_pair

Question 2 of section 12 is built in `serve/ref_compare_ops.py`.

**The pair it sends.** `serve/ref_compare_ops.py:_pair_body` builds one `bench_pair` request.
Side a is the function at the pinned reference (`version_id`, a saved state measured from its own
frozen cubin, `serve/look_measure.py`), side b is the function at the working build, and
`outputs` is `"same"`, so b is judged against a as the old "current vs ref" did. The launch keys
the request names (`plan`, `shape`, `dims`, `args`, `input`, `grid`, `block`, `shmem`,
`cooperative`, `stored_launch`) go to both sides. `ref_launch` is side a's own `grid`, `block`
and `shmem` on top of them, as any side's launch keys, so the limits of section 2.1 are gone: the
reference's grid need not divide by the plan's cluster, and its cluster comes from its own cubin.
`ref_launch` keeps its shape (`{grid, block, shmem}`, none of them null), so callers do not break.
The bench is the request's, or `serve/ref_compare_ops.py:DEFAULT_BENCH` as before (`bench: true`
times both sides with the plan's table). The GPU is picked as before, from the reference's arch
when nothing else picks one. Before the pair, `serve/pair_ops.py:_plan_bench` evaluates b's plan,
because a saved state measures from the plan as evaluated and evaluates none itself
(`serve/look_measure.py:plan_refusal`), and side a is exported first.

**What bench_pair gained.** `serve/pair_ops.py:run_pair` is the whole pair (dispatch, judge,
store, text), which `_op_bench_pair` and `ref_compare` share. It takes two arguments that no
request key reaches. `predicate` is the reference's acceptance predicate (`ref_config`), which
judges `outputs: "same"` in `serve/pair_verdict.py:same_outputs` as a compare run applies it,
because here side a is exactly the function's pinned reference. `precheck(sides)` runs after the
pair's own checks and before the GPU is spent (`serve/pair_ops.py:dispatch_pair`): a pinned
predicate whose tolerances need tier-2 evidence (`max_ulp`, `exact_pct`) sends the request to the
run compare. A pin over plan probes needs nothing new, because the pair's compare judge already
refuses it `probe_under_pin` as a compare run does. A bench_pair request is unchanged,
except that a refusal after the sides were exported now leads with the default-launch warning and
carries each such side's `default_launch` (`serve/pair_ops.py:_with_default_launch`), so a pair that
fails on made-up sizes says so as a failed run does.

**The reply.** It keeps every field `webui/refcompare.js` and MCP callers read: `outcome` and the
`outputs` block, `perf` with `ref_median_us`, `cur_median_us`, `call`, `delta_pct`,
`noise_pct`, `rule` and `time`, `text`, `run_id`, `gpu`, `ref_launch` and the lens blocks.
`outputs` is the "same" comparison's own reading (`n` counts the compared buffers, not the pair's
three parts), with the pair's state, `sides` (`ref` and `current`, each side's own check against
its plan's `[expected]`) and `verdict` with its per-output `evaluated` evidence, which the strip's
acceptance panel reads (cut to the states past 2,500 bytes, over MCP only). The pair names the part
its outcome note is from ("same: not judged: ws"), so the reply drops "same: " and says a side's
part as `ref:` or `current:`, and the text line names the plan's unjudged buffers as before. One
reading changed on purpose: the reference is now held to the working plan's `[expected]` too, as
every pair side is, so a pin that fails the current `[expected]` reads `fail` and gets no call, where
the run compare checked only the current build's. Because that can surprise someone whose
reference was fine yesterday, the reply says it in full (`serve/ref_compare_ops.py:_expected_failed`,
from the side's own `expected_verdict`): `outputs.note`, the text line and `perf.why` read "the
reference (side a, the pinned version) fails today's plan [expected] (out: 1 of 64 element(s)
beyond atol 1e-05, rtol 1e-05 (worst abs error 2))", `outputs.expected.ref.buffers` holds the same
facts per buffer, `perf.pair_why` keeps the pair's own words, and the strip shows a red "reference
fails today's [expected]: out 1/64" chip and "perf: no call · reference fails [expected]", with the
whole sentence on hover. A worker that reports no count or worst error is said by its first bad
element instead. The current build failing its `[expected]` is said the same way. Under a predicate, the pair's disagreement gate
also counts a buffer that differs and that the predicate rejects
(`serve/pair_verdict.py:_outputs_gates`), so a pin stricter than the plan's tolerance reads
`pair_outputs_disagree`, not "could not judge". `perf` adds the pair's facts:
`path` (`bench_pair`), `rounds`, `order`, `why_code` and `why` when a gate held the call,
`caveat`, `clock_caveat`, `thermal_caveat` and `one_round`. `perf.call` stays a key when it is null. A side on a
launch nobody set leads the reply with the pair's warning and carries the structured
`default_launch` (the current build's, else the reference's, naming its side), on a call and on a
failure alike. `numscope` and `remember` that are not booleans refuse before anything runs, in a
run's words, and a malformed `readback_elements` goes to the run compare, whose run refuses it. `run_id` is the
stored pair, so its ledger rows are pair rows (section 6.3) with the reference on a. The reply of a
call, the longest no-call included, stays well under the 8 KiB of an MCP reply.

**The run compare.** A request that needs what only the one-run compare does takes it, and says
so in `perf.path` (`run_compare`) and `perf.path_why`: `bench: false` (a pair always times),
`numscope: true` (tier-2 evidence), a `readback_elements` pick other than the plan's own (the
launch pane sends `{inputs: "plan", outputs: "plan"}` on every press, which stays on the pair),
`remember: true` (a pair writes no launch record), and a pin the pair cannot run as a saved state
of this kernel (`serve/ref_compare_ops.py:_RUN_COMPARE_PINS`: another target's version, a
reference whose parameters bind only by name or under another symbol, an imported kernel). That
last one is the pair's own refusal of side a before the GPU is spent, so no GPU time is spent
twice. Every other refusal of the pair is the reply's refusal.

**Refusals and no-calls.** A pair that refuses or fails answers alone, as a failed run did: `ok:
false`, `stage: "run"`, the pair's own `code`, and `outputs` carrying its `error`, `stage`,
`hint` and `path`. The words are the pair's. Only a side's own launch refusal
(`pair_side_refused`, whose side, code and words are structured) is said as "the reference's
launch refused (<code>): <its words>" or the current build's, and any side the pair names is
`outputs.side` (`ref` or `current`); no other word is rewritten. A refusal of the plan both sides
launch from is the plan's own. A gate that holds the call leaves `ok: true` and both lenses, and the text says
`perf INCONCLUSIVE (pair_outputs_disagree): <why>` or `perf no call (<why_code>): <why>`, without
the two times, as the pair card does (section 8).

**The web UI.** The strip (`webui/refcompare.js`) never called `ref_compare` before: its first leg
was its own `sassrun {ref: "ref", compare: true}`. It now calls `ref_compare {sass: false, values:
false}` with the launch pane's keys, and keeps its own `sass_diff` and `compare` legs for their
detail. The outputs chip reads the reply's `outputs` as it read a run's outcome and verdict.
The perf chip (`studio/kernelscope/webui/refcompare.js:perfChip`) draws the two medians and the
call only for FASTER, SLOWER or PARITY, names the board and the rounds in its hover, and shows
"perf: no call · <reason>" for a held call. A refusal is a red "not compared:" chip with the pair's words, which
wraps in the popover. The reply's `warning` (a side on a launch nobody set, two builds with
different math) leads the strip as an amber chip, whole on hover, and marks the verdict line,
because the output pane that used to paint it no longer gets the compare. A compare is the strip's
result and no run of the output pane, as a pair is not (section 8): it takes its own capture kind,
so it never orphans a run, the pane keeps its last run, and its verdict line shows the reply's
`text`.
