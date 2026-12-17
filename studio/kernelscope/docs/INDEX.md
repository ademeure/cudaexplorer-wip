# KernelScope docs: a map

These pages explain how KernelScope, the studio behind CUDA Explorer's IDE, works: the contracts its code
keeps, and how to develop and operate it. The user's tutorials are in the repository's
[docs/](../../../docs/README.md) folder and in the in-app [User Guide](../webui/guide.html). An agent
changing the code starts with [AGENTS.md](../AGENTS.md) and [AGENT_REFERENCE.md](AGENT_REFERENCE.md).

## The splitter and attribution

How a CUDA line becomes split sub-expressions, and how each SASS row finds its source.

- [DESIGN.md](DESIGN.md), [FINDINGS.md](FINDINGS.md) and [MAPPING_GAPS.md](MAPPING_GAPS.md): the split
  rules and the evidence behind them.
- [PARSE_MODES.md](PARSE_MODES.md), [PREPROCESSOR.md](PREPROCESSOR.md),
  [LIBCLANG_NOTES.md](LIBCLANG_NOTES.md) and [CUTLASS.md](CUTLASS.md): how the source is read.
- [SPLITTER_QUALITY.md](SPLITTER_QUALITY.md): whether a split line is worth its line.
- [LINEINFO_ATTRIBUTION.md](LINEINFO_ATTRIBUTION.md) and [INLINE_PTX_LINEINFO.md](INLINE_PTX_LINEINFO.md):
  inlined frames and inline PTX.
- [REGISTER_MAPPING.md](REGISTER_MAPPING.md), [MATCHING.md](MATCHING.md),
  [SASS_PROVENANCE.md](SASS_PROVENANCE.md) and [VARIANTS.md](VARIANTS.md): registers, cross-version
  alignment, provenance and alternative builds.
- [BYTE_IDENTICAL_BUILDS.md](BYTE_IDENTICAL_BUILDS.md) and [VERIFY_MODES.md](VERIFY_MODES.md): what each
  build proves.

## Inline SASS and SASS editing

- [INLINE_SASS.md](INLINE_SASS.md): the user guide.
- [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md): the implementation contract.
- [INLINE_SASS_CALLS.md](INLINE_SASS_CALLS.md), [INLINE_SASS_GROUPS.md](INLINE_SASS_GROUPS.md),
  [INLINE_SASS_RAW.md](INLINE_SASS_RAW.md), [INLINE_SASS_JUMPTABLES.md](INLINE_SASS_JUMPTABLES.md) and
  [INLINE_SASS_COMPACTION.md](INLINE_SASS_COMPACTION.md): calls, register groups, raw words, jump tables
  and dead rows.
- [SASS_EDIT.md](SASS_EDIT.md), [VSASS.md](VSASS.md) and
  [design/UNVERIFIED_SCHEDULE.md](design/UNVERIFIED_SCHEDULE.md): editing compiled SASS.
- [BANK_MODEL.md](BANK_MODEL.md), [REGISTER_BANKS.md](REGISTER_BANKS.md),
  [PIPELINE_VIEW.md](PIPELINE_VIEW.md) and [LATENCY_MODEL.md](LATENCY_MODEL.md): the models behind the
  SASS pane.

## Running, timing and tracing

- [LAUNCH_PLAN.md](LAUNCH_PLAN.md): the launch plan contract, with
  [PLAN_TASKS.md](PLAN_TASKS.md), [PLAN_SWEEPS.md](PLAN_SWEEPS.md), [PLAN_DEFINES.md](PLAN_DEFINES.md),
  [SLOW_PLANS.md](SLOW_PLANS.md) and [LAUNCH_SETTINGS.md](LAUNCH_SETTINGS.md). The user tutorial is
  [docs/LAUNCH_PLAN.md](../../../docs/LAUNCH_PLAN.md).
- [KBOX_BOUNDARY.md](KBOX_BOUNDARY.md) and [GPU_BACKENDS.md](GPU_BACKENDS.md): how runs reach KernelBox.
- [ACCEPTANCE.md](ACCEPTANCE.md), [COMPARISON.md](COMPARISON.md), [COMPARISONS.md](COMPARISONS.md),
  [REF_SUBJECT.md](REF_SUBJECT.md), [INPUT_CHECKS.md](INPUT_CHECKS.md) and
  [SAME_BOARD_COMPARE.md](SAME_BOARD_COMPARE.md): verdicts, references and timing two kernels.
- [HEAD_READBACK.md](HEAD_READBACK.md), [RUN_CAPS.md](RUN_CAPS.md) and [OUTPUT_PANE.md](OUTPUT_PANE.md):
  what a run brings back and how the Execution pane shows it.
- [SASS_TRACE.md](SASS_TRACE.md), [NCU_SOURCE.md](NCU_SOURCE.md) and
  [KTIME_SASS_OPTIMIZATION.md](KTIME_SASS_OPTIMIZATION.md): traces and profiles. The ktime design
  contract is [docs/KTIME_PLAN.md](../../../docs/KTIME_PLAN.md).
- [HANG_DEBUGGING.md](HANG_DEBUGGING.md) and [SANITIZE.md](SANITIZE.md): hangs and faults.
- [IMPORT_BINARY.md](IMPORT_BINARY.md): kernels built by Triton, CuTe DSL and other tools.

## The serve and the edit loop

- [ARCHITECTURE.md](ARCHITECTURE.md), [LIVE_LOOP.md](LIVE_LOOP.md) and
  [CONCURRENCY.md](CONCURRENCY.md), with [design/LANE_CANCEL_V2.md](design/LANE_CANCEL_V2.md): the serve,
  its lanes and cancellation.
- [COMPILE_LATENCY.md](COMPILE_LATENCY.md), [ITERATION_KNOBS.md](ITERATION_KNOBS.md),
  [NVRTC_PATH.md](NVRTC_PATH.md), [BUILD_PROFILE.md](BUILD_PROFILE.md),
  [DISPATCH_CLOCK.md](DISPATCH_CLOCK.md) and [SERVE_PROOF_LOAD.md](SERVE_PROOF_LOAD.md): how fast the loop
  is and how to measure it.
- [CATALOG.md](CATALOG.md), [MULTIFILE_PLAN.md](MULTIFILE_PLAN.md),
  [PROJECT_WRITE_BACK.md](PROJECT_WRITE_BACK.md), [EXPERIMENT_TREE.md](EXPERIMENT_TREE.md),
  [STALENESS.md](STALENESS.md) and [MEGA_ARTIFACTS.md](MEGA_ARTIFACTS.md): kernels, projects and history.
- [HEADLESS.md](HEADLESS.md), [PAIR_LOOP.md](PAIR_LOOP.md) and
  [design/PAIR_LOOP_DESIGN.md](design/PAIR_LOOP_DESIGN.md): driving the studio from a script or an agent.
- [FILE_WATCH.md](FILE_WATCH.md), [LIBRARIES.md](LIBRARIES.md), [EXPLAIN.md](EXPLAIN.md),
  [SMOKE_CHECK.md](SMOKE_CHECK.md) and [OWN_GPU.md](OWN_GPU.md): editing elsewhere, header libraries,
  debug bundles, health checks and a person's own GPU.
- [TUTORIAL_BUNDLES.md](TUTORIAL_BUNDLES.md) and [TUTORIAL_KERNELS.md](TUTORIAL_KERNELS.md): the tutorials
  and how they install.

## The web UI

- [WEBUI_MAP.md](WEBUI_MAP.md): which module owns each concern.
- [CHROME.md](CHROME.md), [TOOLBAR.md](TOOLBAR.md), [COMMAND_PALETTE.md](COMMAND_PALETTE.md) with
  [ux/CMDK_EXACT_MATCH.md](ux/CMDK_EXACT_MATCH.md), [SETTINGS.md](SETTINGS.md) and
  [LAYOUT_DEFAULTS.md](LAYOUT_DEFAULTS.md): the header, pane headers, palette, settings and layout.
- [LOADING.md](LOADING.md), [SOURCE_EARLY.md](SOURCE_EARLY.md), [SOURCE_IDE.md](SOURCE_IDE.md) and
  [DIFF_PANE.md](DIFF_PANE.md): the Source and Diff panes.
- [SASS_VIEWER.md](SASS_VIEWER.md), [SASS_COLUMNS.md](SASS_COLUMNS.md), [SASS_HEAT.md](SASS_HEAT.md),
  [SASS_SEARCH.md](SASS_SEARCH.md), [SASS_TRANSFER.md](SASS_TRANSFER.md) and
  [KERNEL_TEXT_SEARCH.md](KERNEL_TEXT_SEARCH.md): the SASS pane and search.
- [WELCOME.md](WELCOME.md), [FIRST_WORDS.md](FIRST_WORDS.md) and
  [VISITOR_PREVIEW.md](VISITOR_PREVIEW.md): the first visit and the visitor's preview.
