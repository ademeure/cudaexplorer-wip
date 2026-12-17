# KernelBox as the SASS measurement substrate

KernelBox is the one substrate for SASS editing and performance measurement: the interactive
CLI editing loop, KernelScope and the MCP tools all sit on the same launch and profile
primitives, and the C worker daemon is the only process that launches kernels.

## The two primitives

1. **`run_cubin`** (primitive a, `studio/kernelbox/python/kernelbox/cubin_run.py`) launches a
   pre-built cubin with an arbitrary launch plan (grid, block, shared memory, params) through the
   C worker daemon. `make_plan(...)` and `BufferSpec(name, dwords, fill)` build the plan, and
   `run_cubin(cubin, spec, *, session=None, timeout_s=None)` runs it. The CLI is
   `python -m kernelbox.cubin_run`.
2. **`profile_cubin_ncu`** (primitive b, `studio/kernelbox/python/kernelbox/ncu_capture.py`) runs a
   one-shot private worker session whose daemon is wrapped in
   `[sudo -n] timeout --signal=KILL <s> ncu ...`, and returns a parsed metric dict for an
   arbitrary metric list. A shared session's resident daemon is never profiled. Each profile
   spawns a fresh private worker that executes exactly one launch between profile start and stop
   and exits, which reproduces the one-shot attach that external harnesses rely on. The CLI is
   `python -m kernelbox.ncu_capture`.

The MCP tools `run_cubin` and `profile_cubin` (the `run_cubin@1` and `ncu_profile@1` payloads)
reach the same primitives.

## Single sources of truth

| Concern | Owner |
|---|---|
| What a launch is | `kernelbox/launch_plan.py` (`validate_plan`), shared by the MCP tools, KernelScope and `run_cubin` |
| Who launches kernels | `tools/kbox_worker_daemon.c` and `src/worker/` (cubin `cuModuleLoadData`, parameter packing, `cuLaunchKernelEx`, `cuProfilerStart/Stop` requests) |
| Who talks to NCU | `kernelbox/_ncu_profile.py` (`normalize_ncu_config`, `build_ncu_worker_command`, `collect_metrics_csv`) |
| Pipe taxonomy and classification | the caller. KernelBox returns NCU metric names verbatim and does not interpret them |

## NCU options

- `normalize_ncu_config` takes `sudo` (None means automatic: never as root, as in a Modal
  container, and otherwise `KBOX_NCU_SUDO`) and `kill_timeout_s` (30 s by default under sudo,
  at most 600 s). `build_ncu_worker_command` prepends `sudo -n` and
  `timeout --signal=KILL <s>`, so the reaper is root and can kill a hung root ncu.
- `profile_cubin_ncu(cubin, spec, *, metrics, kernel_regex="kernel", launch_count=1,
  clock_control="base", cache_control="all", replay_mode="kernel", sudo=None,
  kill_timeout_s=None, ...)` validates `clock_control` against `NCU_CLOCK_CONTROLS` itself as
  well as at the payload, MCP and CLI edges, because the function is directly callable and the
  value is copied verbatim into the ncu argv.
- `ncu_set` or `sections` select a section set instead of the metrics-only default.
  `return_report=True` brings the raw `.ncu-rep` back, inline through `read_report_artifact` or
  through `stage_report_to_volume` when `report_sink="volume"`.
- A plan that carries setup launches makes `cap.setup` the stage-attributed outcome (below).

## Invariants

- **NCU flags.** `--clock-control <base|boost|none> --cache-control <all|none> -c 1 -k kernel`
  plus one comma-joined `--metrics` list (a section set adds `--set` or `--section`).
- **The clock frame is a default, not a constant, and it is always reported.** `base` is the
  capture API's default. Under it a B200 runs at about 1.12 GHz against about 1.85 GHz
  unprofiled, so a per-cycle figure that assumed boost would be about 1.64x low. Every result
  reports its frame (`report.clock`). A per-cycle number must state the clock it was taken at,
  measured from the same run's counters (`sm__cycles_elapsed.avg / gpu__time_duration`), never
  a constant. `sm__cycles_elapsed.sum` is not an acceptable numerator, because it is summed
  over every SM and reads about #SMs times too fast.
- **One whitelist.** The values the flag accepts are one tuple,
  `ncu_capture.NCU_CLOCK_CONTROLS`, read by the payload edge, the capture API and the CLI alike.
- **A root-owned KILL timeout** wraps the profiled process, to isolate GPU hangs.
- **Exactly one profiled launch**, enforced rather than assumed, also with setup plans. ncu picks
  the launches it profiles by name, and `collect_metrics_csv` never reads the report's
  kernel-name column, so a setup launch that matched the filter would be a real measurement of
  the wrong kernel, indistinguishable from a good one by inspection. Two rules make that
  impossible:
  - `ncu_capture` pins `kernel_name_base: "mangled"`, so ncu compares the exact ELF symbol
    rather than the demangled function base. Exact-symbol equality is then sufficient, and
    `ncu_run._parse_setup` refuses a setup kernel equal to the profiled one. A
    substring-containment rule would be needed only under ncu's `function` default, and it would
    over-reject legitimate pairs like `gemv` and `gemv_descbuild`, so do not add one without first
    changing `kernel_name_base`.
  - A setup plan also requires `func_names[0]` to be a plain symbol
    (`ncu_run._PLAIN_SYMBOL_RE`). For an ncu filter expression (`regex:`, `base:`, `demangled:`
    or metacharacters), whether the filter could also select a setup kernel is undecidable at
    validation time, and guessing wrong fails silently in the dangerous direction. The MCP layer
    already refuses non-symbols, and this rule binds the direct worker payload too.
- **The setup outcome is attributed, never inferred.** `cap.setup` is
  `{"steps": n, "ok": True|False|None}` on every return path, where `ok: None` means the run
  failed with no step attribution, so it is not known whether setup ran. The MCP server refuses a
  success whose `report.setup` echo is missing, disagrees on the step count, or says
  `ok: false` (`_apply_setup_echo_gate` in `kernelbox/mcp/tools/profile.py`), because a worker
  that predates setup plans drops the field, profiles against uninitialised device state, and
  returns `ok: true`.
- **Metric names are returned verbatim**, and the dict is empty on a hang or failure.
- **Cubin bytes ship over the worker socket**, never through a shared staging file, which
  removes a cross-session race.

## Rejected designs

- A second one-shot C launcher, because a second launcher breaks the single owner of launches.
- Profiling the resident daemon, because of the risk of attaching to the wrong kernel.
- A Python ctypes launcher, which would be a third launcher surface.
