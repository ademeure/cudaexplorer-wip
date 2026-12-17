# Concepts and their owners

One line per concept: what it means in this repository, and the file or directory that owns it. When
two docs disagree, the owner wins, so fix the other doc. The layout of the whole repository is in
[ARCHITECTURE.md](ARCHITECTURE.md).

| Concept | Meaning | Owner |
|---|---|---|
| Unit | A top-level product directory with its own guide | `units.toml` `[[unit]]` |
| Public surface | Something another unit may depend on | `units.toml` `[[surface]]`, rendered to [PUBLIC_API.md](PUBLIC_API.md) |
| Arch fleet | The architectures the ISA covers, and the dropped ones | `core/rsi_core/arches.py` (`ALL_ARCHS`, `DROPPED_ARCHS`) |
| Env registry | Every environment variable a tree file reads, with its unit and default | `core/rsi_core/env.tsv`, listed by `python3 -m rsi_core env` |
| Schema | The per-arch machine-readable ISA: variants, fields, operands | `sass-isa/schemas/<arch>/schema.json`, changed through the replay specs in `sass-isa/tools/migrate/replay/` |
| Variant routing | Which variant a 128-bit instruction word decodes as | `sass-isa/regen-rs/crates/core/src/resolver.rs` |
| Oracle | NVIDIA's `nvdisasm` from CUDA 13.5, the truth for decode and assembly | `core/rsi_core/nvdisasm/`: `disasm` (whole inputs), `words` (instruction words), `identity` |
| Assembler | Text to bytes, fail-closed and checked against the oracle | `sass-isa/tools/sass_assemble.py` and the `sass serve` binary built from `sass-isa/regen-rs/` |
| Engine pin | The one static `sass` build that the shipped ISA data was checked against | `sass-isa/tools/ruler.py` (`GENERATIONS`, `ACCEPTED`), refreshed by `scripts/repin_assembler.py` ([development.md](development.md#pin-a-changed-assembler)) |
| Attestation | Which encodings a real compiler emitted | `sass-isa/tools/corpus_attest.py`, written to `sass-isa/schemas/<arch>/corpus_attest.json` |
| Silicon legality | Encodings measured illegal on the SM | `sass-isa/schemas/<arch>/silicon_legality.json` |
| Control word | Stall, yield, scoreboard and reuse bits of an instruction | `core/rsi_core/ctrl.py` (`sass-isa/tools/ctrl_layout.py` only re-exports it) |
| Scheduler of record | The one scheduler every SASS edit uses to fill or check control bits | `sass-isa/tools/stall/sass_sched/`, with its bundle in `scheduler/` (`SASS_SCHED_DATA` overrides, `rsi_core.paths`) pinned by `sass-isa/tools/stall/bundle_pins.json` |
| Rust scheduler | The Rust decoder, CFG verifier and stall scheduler, loaded unless `SASS_SCHED_RS=0` | `sass-isa/sched_rs/`, reached through `sass-isa/tools/stall/sched_rs_bridge.py` |
| Silicon rules | Measured scheduling laws the scheduler obeys | `sass-isa/tools/stall/silicon_rules.json` |
| Pristine-pair waiver | Standard-library rules that decide which verifier hazards in edited SASS are ptxas's own and covered no worse than ptxas | `core/rsi_core/pristine_waiver/` |
| Edit suspension | Arches whose schedule-changing edits refuse | `core/rsi_core/edit_suspension.py`, with its Rust twin `cudaparsers/src/suspended.rs` |
| Cubin edit | Rewriting words, line tables, params and register counts in a cubin | `cudaparsers/` (`cuda-edit`), described in [cudaparsers/EDITING.md](../cudaparsers/EDITING.md) |
| SASS composer | Linking one megakernel from separately compiled template cubins without recompiling them | `studio/kerneltools/python/kerneltools/compose/` and `cudaparsers/src/compose/` ([SASS_COMPOSE.md](design/SASS_COMPOSE.md)) |
| Native libraries | Python-loaded Rust libraries with ABI and source stamps | `scripts/native_libs.py` (`LIBS`), built by `make native-libs` |
| Repo lint prefilter | The Rust judge of the secret lint and the other whole-tree lints | `scripts/kg-check/`, driven by `scripts/kg_check.py` |
| GPU boundary | Remote GPU execution: `run_cubin@1` batches on a KernelBox MCP server | `studio/kernelbox/python/kernelbox/mcp/`, with the client `core/rsi_core/mcp.py` |
| Worker protocol | The wire format between KernelBox's Python and its C worker | `studio/kernelbox/tools/kbox_protocol.h` (`WORKER_PROTOCOL_VERSION`) |
| Phased timing settings and result | A timed item's settle, idle warm-up, measured intervals and cool-down: the `benchmark.phased` settings, the `kbox-phased@1` result block and the raw power series | `studio/kerneltools/python/kerneltools/phased.py:check_bench`, with `schema`, `validate`, `decode` and `decode_raw` beside it |
| Phased timing interval statistics | How a phased item's sensor readings become its numbers: power and energy per interval and phase, the mean SM clock and its reasons, energy per launch, the settle rule and the `%globaltimer` fit | `studio/kerneltools/python/kerneltools/phased_stats.py:interval_table`, with `phase_summary`, `settle_check` and `fit_clock` beside it |
| Power numbers and pooling | The `benchmark.power` request, one power block and `sm_clock_mhz` read into a fixed shape, and one arm's power pooled over its rounds | `studio/kerneltools/python/kerneltools/power.py:pool_power`, with `check_power`, `decode_power` and `decode_sm_clock`; the sampler is `studio/kernelbox/python/kernelbox/power_sampler.py` |
| Clock and thermal guards | Whether two sides of an A/B, a Compare or a pair ran at different SM clocks or under different thermal conditions, each a caveat in KernelScope and a promotion guard in KernelBox | `studio/kerneltools/python/kerneltools/power.py:clock_rule` and `power.py:thermal_rule`; the adapters are `studio/kernelbox/python/kernelbox/_remote_report.py:clock_guard` and `studio/kernelscope/src/lineinfo_split/serve/timing_verdict.py:mismatch_flags` |
| KernelScope op | One HTTP `/api/<op>` and MCP operation: its handler, keys and where it runs | `studio/kernelscope/src/lineinfo_split/serve/op_table.py` (`_OPERATIONS`) |
| ktime | Measured per-instruction timing of a kernel | `studio/kernelscope/src/lineinfo_split/ktime/` |
| Inline SASS | `__sass__` blocks inside CUDA source | `studio/kernelscope/src/lineinfo_split/inline_sass/` |
| Reference | A kernel's pinned reference (`ref:<name>`), `ref_function`, and this source's own reference (`<name>__ref`, built on demand, `ref: "stated"`) | `studio/kernelscope/src/lineinfo_split/versions.py`, `serve/ref_ops.py`, `serve/ref_blocks_build.py` ([COMPARISONS.md](../studio/kernelscope/docs/COMPARISONS.md)) |
| Run comparison | Which target a run compares with (`none`, `ref`, `stated`, `original`, `stateB`), the `ref_<p>` side-0 H5 capture, and scoped acceptance | `studio/kernelscope/webui/launchrules.js`, `serve/run/prepare.py`, `serve/run_h5.py` ([COMPARISONS.md](../studio/kernelscope/docs/COMPARISONS.md)) |
| Expected outputs | A plan's `[expected]` check (`expected: bool`) and the separate `expected_<p>` H5 dataset role | `studio/kernelscope/src/lineinfo_split/serve/run_h5.py`, `serve/run/execute.py` ([COMPARISONS.md](../studio/kernelscope/docs/COMPARISONS.md)) |
| Op dump | A captured PyTorch op's tensors, handed to KernelBox and NumScope | `torchgraph/tg_opdump/` (`torchgraph-opdump@2`) |
| Test tier | What a test needs to run, by its mark: cpu (none), corpus, browser, gpu or modal; the tier runner runs each unit's tests per tier | `testing/rsi_pytest.py` (the marks), `testing/tier.py` (the legs), `units.toml` `tiers` ([TEST_TIERS.md](dev/TEST_TIERS.md)) |
| Fork-safe state | Module locks and caches that a forked child gets free or empty, inherited SQLite connections a child leaves open, and the inherited descriptors a speculation child keeps | `core/rsi_core/forksafe.py` (`fresh`, `held`, `abandon`, `Owned`), `core/rsi_core/speculate.py:drop_inherited_fds` |
