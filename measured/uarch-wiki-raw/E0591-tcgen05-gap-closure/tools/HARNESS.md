# tc5 harness guide (for agents extending E0590 (working number E0580, sealed on-branch as E0589): tcgen05 on B200/B300 via inline SASS; this round = follow-up E0591)

Root: `SP=<scratch>`.
Committed copy of the record (read-only for you): `<records>/wiki/experiments/E0590-tcgen05-inline-sass-microbench/` (SEALED; renumbered from E0589 — the old path still resolves; files inside still say E0580) — its
README.md (~460 KB: grep it, read only the relevant sections) is the current findings summary; read it first. `encoding/*.txt` = bit-flip disassembly maps (shows exact SASS syntax of
every modifier/operand, e.g. `UTCHMMA ... idesc[UR5], UR254, UP0, 0x1` = disable-output-lane UR and scale_d imm).

## Isolation rules (several agents run at once)
- Work ONLY in your own directory `$SP/tc5/x_<topic>/`. Start with `cp -r $SP/tc5/gen/*.py $SP/tc5/gen/*.patches.json $SP/tc5/x_<topic>/`
  and fix the two `sys.path.insert(0, '../../mcp')` style imports (use the absolute path `$SP/mcp`). Never edit `$SP/tc5/gen/` or `$SP/mcp/`.
- KernelScope artifact names you create must be `tc5x_<topic>_<n>` (unique). You may READ/run existing artifacts (tc5_mma_all, tc5_sem, tc5_cp, ...).
- Never modify anything under `<records>`. Never `pkill -f` (it matches your own shell); use `ps`/`kill <pid>`.
- Shared quotas: KernelBox allows 4 concurrent GPU batches per token, KernelScope 3 concurrent operations. `kbrun.call` and `kbrun.run_batch`
  already retry on "parallel-operation limit" / "GPU cap exceeded" — just be patient; keep batches large (many items per submit) rather than many submits.

## Tools (python, in `$SP/mcp`)
- `mcpc.py <kbox|studio> list|call <tool> '<json>'|@file.json` — MCP client (KernelBox = "kbox", KernelScope = "studio").
  `python3 mcpc.py kbox call kbox_help '{"topic":"run_cubin"}'`, `python3 mcpc.py studio call help '{}'` give long docs.
- `kbrun.py`: `call(srv, tool, args)`, `item(...)` / `simple_item(...)` (KernelBox run_cubin items), `run_batch(items, gpu_type='B200'|'B300')`
  (submit_cubin_batch + poll + result), `fetch(output_entry)` -> bytes, `u32s(bytes)`, `seed_u32(words)`,
  `get_patched_cubin(name, function, patch_id, want_sha)` -> (cubin_b64, sha). ALWAYS run the PATCHED cubin obtained this way (never get_cubin).
- `cubin.py` (read/patch 128-bit instruction words in a cubin's .text), `sassdis.py` (disassemble via KernelBox sass_analyze),
  `bitflip.py` / `combo.py` (bit-flip encoding discovery).

## Build flow (inline SASS)
1. Write a CUDA scaffold `.cu` whose timed/semantic regions are `__sass__(in(x), out(y), inout(z)) { ...SASS... }` blocks
   (binders: `$x` names a C variable; scratch registers `UV#` (uniform 32-bit), `UDV#` (.x/.y uniform pair), `V#` (32-bit), `VP#` (predicate);
   raw registers like `R32` are allowed; labels `loop:` allowed). Generators: `gen_mma.py` (timing ladders), `gen_sem.py` (semantics), `gen_tm.py`,
   `gen_cp.py`, `gen_mma2.py`, `gen_cg2.py`, `gen_rl.py`.
2. `python3 ksb.py <artifact> <file.cu>` (in gen/): propose_version/kernel_new on KernelScope, then `inline_sass` (sb_scope "program+stalls",
   verify "inline") on all functions; writes `<artifact>.patches.json` = {"all": {patch_id, sha}}. The HTTP reply is sometimes lost
   (RemoteDisconnected) although the server keeps working: then poll `studio patches {"name":...}` until `active_patch` appears and run
   `python3 ksfinish.py <artifact> <one_function_name>`. A build of 50+ kernels takes 5-15 min. For B300 builds pass gpu_type "B300" (sm_103a).
3. Run with KernelBox `run_batch` items using the patched cubin; read outputs with `fetch`.

## GPU-time efficiency (Modal GPU seconds are THE cost metric)
Measured over the first 222 batches: the GPU machine was busy 9,384 s for **11 s of actual kernel execution**. The waste is fixed overhead:
- every run ITEM gets a fresh worker session on our (standard, untrusted) tier: ~0.44 s spawn + ~0.25 s teardown ≈ 0.7-0.8 s per item;
- every BATCH call cold-starts a single-use GPU machine (~10-15 s of billed time before the first item).
**What is billed (corrected 2026-10-12).** Modal bills the GPU only while the machine is up. A batch's `modal_wait_s` also contains the
wait for a machine to be placed (minutes for a cold B200 when many batches are submitted at once), which is NOT billed: the batch timeline
splits `submit_to_placed_s` (wait + container boot) from `placed_to_finished_s` (machine running your items). The ledger now charges
`kbrun.billed_s(r)` = run time + up to 15 s boot. A trap/hang costs only ~2-3 s extra (worker restart), measured on placed batches
(x_p06_commit, x_p15_b300_corr, x_p16_b300_perf). The real per-item cost is the worker session: ~1-1.5 s per item (layout ~0.7 s,
teardown ~1 s), up to ~4 s with very large buffers. `run_batch` refuses a batch whose estimate (15 s + 1.2 s/item + 3 s per risky item,
i.e. eval_timeout_s <= 5; pass `expect_traps=<n>` to override) exceeds your remaining budget.
The old figures below (modal_wait_s) include unbilled placement waits.
Calibration from 224 earlier batches: modal_wait_s ≈ 8 s for a 1-item batch, ≈ 31 s + 0.84 s/item for big ones (median 37 s at 30 items).
Rules: (1) put MANY cells in one item — one launch iterating many cfg rows, and/or many plan steps in one item (steps share the session);
(2) use FEW, LARGE batches (up to 64 items, keep under ~40 MB of embedded cubins), never one submit per cell; (3) isolate only cells you
genuinely expect may trap/hang (one per item, short eval_timeout_s), and group all of them into one batch; (4) reuse existing built artifacts
(cfg/runtime-input changes cost nothing to build); (5) validate cfgs/images/expected values on CPU before submitting, so no batch is wasted.
Enforcement: `kbrun.run_batch` REFUSES to submit unless cwd (or a parent) holds a `gpu_budget_s` file (your package dir has one), logs every
attempt's Modal GPU time to `gpu_ledger.jsonl` next to that file and to the session ledger, and refuses once your package budget or the
session-wide cap is spent. `kbrun.gpu_spent()` returns your package total — report it.

## KernelBox tricks found in round E0591 (x_p03_ws)
- **Staged cubin refs** remove the ~40 MB batch-payload limit: KernelScope `run {name, function, patch_id, dry_run: "submit", cubins: "ref"}`
  returns `{"file": "staging/blob-<sha>.bin", "sha256": <patched sha>}`; pass that dict as `cubins[i]` in an item (x_p03_ws/refs.json, myrun.py).
  A 64-item batch was 0.11 MB instead of ~75 MB.
- **Limits:** at most 64 items per batch, at most **16 buffers per item** ("worker layout has 24 buffers > 16"); pack several plan steps
  into one buffer triple with `{"ptr": "output", "idx": k, "offset": bytes}`.
- **`salvage {on_error: true}`** returns outputs after a 715 (phase after_error): put known-legal control rows before the one risky row in
  the same launch, so every trap is pinned to its row and each item carries its own positive control.
- `kbrun._run_batch_once` now returns `{'error': 'lost submission ...'}` (and run_batch retries) when the server restarted and forgot the job.

## Known gotchas (each cost hours before)
- Put `__syncwarp()` before each `__sass__` block and `#pragma unroll 1` on enclosing loops (marker/back-edge refusals otherwise).
- Use `CS2R.32 $t, SR_CLOCKLO` (not 64-bit CS2R) for timestamps.
- Binder values must be runtime values (loaded from cfg/global); compile-time constants get rematerialised into the region and break it.
- UTCOMMA and block-scaled TS forms take A as a TMEM UR pair: `tmem[UDV4]` with `UMOV UDV4.y, URZ`.
- Leave two NOPs after the R2UR setup lines (the scheduler adds stalls; measured R2UR->UTC*MMA needs 6 cy, ->LDTM/STTM/UTCCP 12 cy).
- Every `UTCBAR [UVbar], URZ` arrives exactly once on its mbarrier, after the thread's earlier tcgen05 ops complete (an empty commit
  arrives in ~46-57 cy). Two commits to the same count-1 mbarrier before a wait complete TWO phases, so a parity wait on the first
  phase then hangs (corrected 2026-10-12; the old 'dedup' note came from passing parity in bit 0). Wait: `SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31`
  with parity in bit 31 (`ph31 = phase << 31`), `@!VP0 BRA spin`, then flip phase.
- tcgen05.ld / LDTM is `.sync.aligned`: the whole warp must execute it (lane-0-only readback deadlocks).
- An M=64 MMA writes only lanes 0-15 of each 32-lane quadrant (D layout); don't poll lanes 16-31 for it.
- `FENCE.VIEW.ASYNC.T` = tcgen05.wait::st; follow STTM timing with a dependent LDTM to really wait.
- UTCQMMA `.A_KEEP` is not in the assembler schema. UTCBAR.MULTICAST outside a cluster is illegal.
- Python: don't name a file `dis.py`; when exec-ing generator sources, rename functions to avoid shadowing.
- Every batch item embeds the cubin (b64): keep (items per submit) x (cubin size) under ~40 MB or the submit fails with HTTP 413 /
  ConnectionReset and `run_batch` returns a dict WITHOUT 'results' — always check for that and never silently drop cells.
- Volume outputs (`return.mode 'volume'`) EXPIRE 300 s after the run. `run_batch` now inlines them (zlib+b64) into the returned dict, so
  `json.dump(raw, ...)` keeps the bytes; save every raw batch result, and store per-rung ladder data in your result JSON (rule 4a).
- KernelBox `disassemble_kernel` is ADMIN-ONLY for this token. To see what ptxas emits for a PTX snippet: build it on KernelScope
  (`studio kernel_new {name, source, gpu_type}` or propose_version), fetch the cubin (`get_version {id:name, include:['cubin']}`),
  then `kbox sass_analyze {cubin_b64}` (see tools/sassdis.py and $SP/tc5/donor*_build.json for the pattern).
- Use `eval_timeout_s` 3-5 s for risky (possibly hanging/trapping) items and run them one cell per item so a trap doesn't kill other cells;
  `salvage` in simple_item recovers outputs from hangs.

## The two main instruments
- Timing (`gen_mma.py`, artifact tc5_mma_all, patches json `tc5_mma_all.patches.json`): kernels `mma_<form>` (forms: h_ss h_ts i_ss i_ts q_ss
  q_ts qs_ss qs_ts o2_ss o2_ts o4_ss o4_ts hws_ss hws_ts qws_ss iws_ss), one CTA per SM, warp 0 issues; per cfg row (16 u32, see docstring and
  `cfglib.cfg`) it runs a clear MMA, a ladder of 2/4/8/16 x16 back-to-back MMAs x3 reps (slope = cycles/MMA), and single-MMA latency;
  value gate: D == nmma * expect for uniform fills. `kinds.py` maps kinds -> (form, idesc builder, fills, expect). `sweep.py: summarise/show`.
  Runtime inputs (idesc, descriptors, TMEM addresses incl. sparse metadata `meta_rel` -> tmem[UDV2.x], scale factors sfa/sfb) come from cfg,
  so new idesc/descriptor variants need NO rebuild. Sparse = idesc bit 2 + meta_rel (see `$SP/tc5/gen/sw_sp.py`).
- Semantics (`gen_sem.py`, artifact tc5_sem, `semrun.py`, `semlib.py`, examples sem1..sem6.py): per cfg, copies a 96 KiB smem image and a
  TMEM image (128 lanes x columns 256..511) from global, fills D cols [0,ncols) with a sentinel, runs 1 or 2 MMAs (first !UPT then UPT), dumps
  TMEM lanes 0..127 x cols [0,256). `Img().s` (bytearray smem), `Img().t` (np.uint32[128,256] = TMEM cols 256..511), `sem_cfg(...)`,
  `sem_item(form, cfgs, imgs)`, `run_items(items)`. Operands pointing into TMEM (TS A, scale factors, sparse metadata) must use
  rel columns 256..511 (image columns 0..255). Layout helpers: `semlib.place`, `kmajor_offsets`, codecs `bf16_code`, `e4m3_code`, ...
  Descriptor builder `cfglib.sdesc(lbo, sbo, version=1, base_off, lbo_mode, swizzle)`, idesc builders `idesc_dense`, `idesc_bs`.
  New SASS forms/modifiers (e.g. .ASHIFT, scale_d immediate, the disable-output-lane UR, BUFFERn/B_KEEP) need a copy of gen_mma.py/gen_sem.py
  with extended FORMS / mma_line and a new artifact build.

## Measurement discipline (repo rules)
- Report slopes WITH their per-rung data (ladder + per-rung elapsed) so every rate is re-derivable; keep raw outputs as JSON.
- Verdicts are CONFIRMED / REFUTED / NOT-EVALUATED; a lost cell never confirms anything. Name every miss of a law.
- Every number in your findings must name the file it comes from.
