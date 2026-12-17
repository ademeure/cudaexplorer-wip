# AGENTS.md — Blackwell SASS & CUDA Explorer

Repo contents: CUDA Explorer (assembler/disassembler, KernelScope & KernelBox MCP), measured Blackwell laws (`uarch-wiki/`, dense `agent-wiki/uarch/`), and the Pure-SASS playbook (`agent-wiki/playbook/`).

- **Developing CUDA Explorer?** See [docs/development.md](docs/development.md).
- **Optimizing kernels (`B200 sm_100a`, `B300 sm_103a`, `GB202 sm_120a`)?** Follow the 5 rules below and load only the pages your task needs.

## Headspace Rules

1. **Roofline & architecture first:** Check useful bytes / measured DRAM ceiling (`uarch/README.md`) and ideal L2-overlap bound before touching inner-loop ALU. Design waves, dual-die balance, warp roles, `c[0x3]` tables, and `tcgen05` TS folding first.
2. **Whole-scope `__sass__` + `else` twin:** Own addressing, scoreboards, loop, compute, and stores inside one `__sass__` block. Verify via `run {compare: true, ref: "stated", repeat: 5}` (plain `compare: true` without `ref` refuses on inline-SASS builds).
3. **CPU checks before GPU:** Build (`propose_version`), check syntax/safety (`inline_sass {dry_run: true}`, `sass_check` for both `all_exact` & `all_safe`), audit the **applied patch** (`sass_range {patch_id, opcodes: true}`, `sass_diagnose`, `sass_textedit {dump_only: true, columns: ["live", "bif"]}`, `sass_pipe`, `sass_banks` — `propose_version`'s census is the pre-apply marker build!), and preflight `ktime {check: true}` on CPU first.
4. **Right instrument per level (and `ktime` v1 BEFORE refactoring):** Profile your first verified v1 baseline with `ktime` before blindly refactoring geometry. Cold NCU (`profile`) for chip DRAM/L2/stalls → `ktime` (`.mark` in `__sass__`, `__mark__` in CUDA; `direct` + `loops: "immediate"` if `loop_uncaptured` dominates) for cross-SM/warp critical paths → native single-dispatch **`sweep`** (`help {topic: "speed"}`, NEVER sequential Python `for`-loop `run()`) for shape sweeps and same-board `bench_pair` ABBA for close races → `run {hang_snapshot: true}` (`bench: false`) / `run {sanitize: true}` for hangs & faults.
5. **Check settled laws first & verify `repeat: 5`:** Read [uarch/known-wrong.md](agent-wiki/uarch/known-wrong.md) and [playbook/04-pitfalls-and-dead-ends.md](agent-wiki/playbook/04-pitfalls-and-dead-ends.md) before testing mechanisms; require `repeat.stable == true` across tails and ring wraps.

## Routing Table

| Need | Read | Deep reference |
|---|---|---|
| Architecture, `tcgen05` TS, 2D TMA, L1I, dual-die | [playbook/01-sol-architecture.md](agent-wiki/playbook/01-sol-architecture.md) | [uarch-wiki/start-here.md](uarch-wiki/start-here.md) |
| Whole-scope `__sass__`, `UR0..79`, scoreboards, `CREDUX` | [playbook/02-inline-sass-mastery.md](agent-wiki/playbook/02-inline-sass-mastery.md) | `help {topic: "inline_sass"}`, [sass_atlas/08](studio/kerneltools/python/kerneltools/sass_atlas/08_shuffle_warp_special.md) |
| NCU, `ktime` SQL, `bench_pair`, hang/fault triage | [playbook/03-profiling-and-debugging.md](agent-wiki/playbook/03-profiling-and-debugging.md) | `help {topic: "ktime"}`, `help {topic: "lenses"}` |
| Silicon traps, real-session bugs & dead ends | [playbook/04-pitfalls-and-dead-ends.md](agent-wiki/playbook/04-pitfalls-and-dead-ends.md) | [uarch/known-wrong.md](agent-wiki/uarch/known-wrong.md) |
| `25.45 KiB` megakernel guide & verified idioms | [playbook/05-specimens-and-patterns.md](agent-wiki/playbook/05-specimens-and-patterns.md) | [llama1b_b200_sass.cu](studio/kernelscope/demos/starting/llama1b_b200_sass/llama1b_b200_sass.cu) |
| Measured Blackwell hardware laws & 49 tricks | [agent-wiki/uarch/README.md](agent-wiki/uarch/README.md) | [uarch-wiki/README.md](uarch-wiki/README.md) |
| External repo `AGENTS.md` template & MCP setup | [agent-wiki/AGENTS.template.md](agent-wiki/AGENTS.template.md) | [docs/clients.md](docs/clients.md) |
