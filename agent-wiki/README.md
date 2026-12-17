# agent-wiki: Blackwell SASS & CUDA Explorer Knowledge Base

Dense reference for AI agents optimizing `B200 (sm_100a)`, `B300 (sm_103a)`, and `GB202 (sm_120a)` kernels with CUDA Explorer. Load only the pages your task needs.

## 1. [`playbook/`](playbook/) — Architecture, Pure SASS & Tooling
| Page | Scope |
|---|---|
| [01-sol-architecture.md](playbook/01-sol-architecture.md) | L2-overlap roofline, dual-die dense `die_rank`, 16-warp persistent CTAs, `tcgen05` TS M+N folding & B300 `K=96` (`SBO 384/512`), 2D TMA L2 prefetch, L1I limits, `[2,1,1]` `STAS.128` |
| [02-inline-sass-mastery.md](playbook/02-inline-sass-mastery.md) | Whole-scope `__sass__` + `else` (`ref: "stated"`), VRs (`UR0..79`, `out`, scratch pooling, layout), scoreboards, `CREDUX`, `SYNCS.EXCH.64`, `WARPSYNC.ALL`, `BAR.SYNC`, `UR2UP` |
| [03-profiling-and-debugging.md](playbook/03-profiling-and-debugging.md) | CPU checks → cold NCU → `ktime` (`.mark`, `direct+immediate`, verified SQL) → `bench_pair` ABBA → `hang_snapshot` / `sanitize` / `trace` |
| [04-pitfalls-and-dead-ends.md](playbook/04-pitfalls-and-dead-ends.md) | Confirmed dead ends, sanitizer-masked silicon hazards, and silent performance killers |
| [05-specimens-and-patterns.md](playbook/05-specimens-and-patterns.md) | Exact line map of `llama1b_b200_sass.cu` (`25.45 KiB`, `98` regs) + 6 parser-verified `__sass__` idioms |

## 2. [`uarch/`](uarch/README.md) — Measured Hardware Laws
~1/5-word distillation of [`uarch-wiki/`](../uarch-wiki/README.md) with `[E####]`/`[R####]` tags and 49 ninja tricks (`uarch-wiki/` wins on conflict). Start at [uarch/README.md](uarch/README.md) and [uarch/known-wrong.md](uarch/known-wrong.md).

## External Repos
Copy [AGENTS.template.md](AGENTS.template.md) as `AGENTS.md`, set `$CX_REPO`, and connect via `uv run cx.py config --for <client>` ([docs/clients.md](../docs/clients.md)).
