# AGENTS.md — Blackwell Kernel Optimization Template (CUDA Explorer)

> Copy as `AGENTS.md` into your kernel repo, fill in the brackets, and set `CX_REPO` to your CUDA Explorer clone (or rely on live MCP `help` topics).

## Target & Gate
- **Chip:** `[B200 sm_100a | B300 sm_103a | GB202 sm_120a]`
- **Metric:** `[e.g., us/token + physical DRAM read BW: dram__bytes_read.sum / gpu__time_duration.sum / 1000]`
- **Correctness:** `[exact match vs CUDA else twin / golden oracle across tails, ring wraps, and run {repeat: 5} with repeat.stable == true]`

## Operating Loop
1. **Roofline & settled laws first:** Check `$CX_REPO/agent-wiki/uarch/README.md`, `uarch/known-wrong.md`, and `playbook/04-pitfalls-and-dead-ends.md`. Size grids in whole waves (`148` SMs B200/B300, `188` GB202 `[E0412]`).
2. **CPU checks before GPU:** `propose_version`, `inline_sass {dry_run: true}`, `sass_check` (`all_exact` & `all_safe`), then audit the **applied patch** (`sass_range {patch_id, opcodes: true}`, `sass_diagnose`, `sass_textedit {dump_only: true, columns: ["live", "bif"]}`, `sass_pipe`, `sass_banks`) and `ktime {check: true}`.
3. **Whole-scope `__sass__` + `else` twin** (`playbook/02-inline-sass-mastery.md`): verify via `run {compare: true, ref: "stated", repeat: 5}` (or `ref_compare`). Fit hot loops to target L1I (`<= 24 KiB` B200 `[E0634]`, `< 32 KiB` B300 `[R0051]`, `< 4,160 B` executed loop on GB202 (edge in `[4,160, 5,184) B` `[E0074]`)), `0` spills, `0` stray scoreboard leaks.
4. **4-level profiling (`playbook/03-profiling-and-debugging.md`):** Profile your first verified v1 baseline with `ktime` before refactoring. Cold NCU (`cache_control: "all"`, `launch_count: 1`, `clock_control: "none"`, separate plan without `[exec]`/`preferred_cluster`, verify pass count & `read_amp`) → `ktime` (`.mark` in `__sass__`, `__mark__` in CUDA; `direct` + `loops: "immediate"`; SQL `us(t)`/`edge_iters`) → native single-dispatch `sweep` (`help {topic: "speed"}`, never `for`-loop `run()`) and same-board `bench_pair` ABBA → `run {hang_snapshot: true}` (`bench: false`, reuse `hang_snapshot.run_id`) / `run {sanitize: true}` / `trace {scope: "block"}`.
5. **Specimen:** `$CX_REPO/agent-wiki/playbook/05-specimens-and-patterns.md` (`llama1b_b200_sass.cu`). Record source, cubin, patch, plan, clock, spread, and negative results.
