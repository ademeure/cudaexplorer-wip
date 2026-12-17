# kerneltools agent reference

The kerneltools guide ([AGENTS.md](../AGENTS.md)) and the SASS editor's guide
([sassedit/AGENTS.md](../python/kerneltools/sassedit/AGENTS.md)) keep the commands and rules every session
needs. This page holds the reference they point to, so read the section a task needs.

## The kerneltools guide

### What it is

- kerneltools is a plain Python library, with no server and no GPU code of its own. It holds the
  SASS-editing and measurement code that both apps need, so that neither app has to import or start the
  other.
- The engines (sass-isa, `cuda-edit` and `rsi_core`) sit below this library and the apps above it, so code
  here may import the engines and third-party packages but never an app.
- The import name is `kerneltools` and the distribution is `rsi-kerneltools`. It requires Python 3.11 or
  later.
- It holds the SASS editor (`sassedit`, whose `ab` verb stays in KernelBox as
  `studio/kernelbox/python/kernelbox/sass_ab.py`), the SASS composer (`compose/`), the SASS workflow and its
  worker pool, seed patterns and the seed mix, quantize, GPU state, the A/B verdict, the GPU-arch helper, the
  operator lines, the agent guides both MCP servers serve (`guides/`), the data files with their one
  resolver (`python/kerneltools/data_files.py`), and the parts of the GPU catalog, roofs and launch limits
  that KernelScope reads.
- The old `kernelbox.*` import paths that `studio/kernelbox/python/kernelbox/_moved.py` lists keep working
  for outside callers. Under pytest, using one fails with `OldPathImport`, and `KG_MOVED_STRICT` is the
  switch behind that.
- The one native piece is the seed mix's C loop, `src/seedmix.c`. This unit's `make seedmix` builds it into
  `build/lib/`, where `python/kerneltools/seed_mix.py` loads it.

### Entry points

- `import kerneltools` loads nothing beyond the package itself (`python/kerneltools/__init__.py`). Callers
  import the modules they need.
- The command lines stay in KernelBox, which registers its own extra verbs and then calls into this
  library.

### Common tasks

| Task | Start at | Prove it with |
|---|---|---|
| Add a module that both apps use | `python/kerneltools/`, free of app imports | `make extra-tests ARGS="extra-tests/kerneltools"` |
| Change virtual registers (vsass) | `python/kerneltools/vsass_edit.py:preprocess` (the edit ladder) and `vsass.py:allocate`. KernelScope's vsass modules are aliases of these. | `extra-tests/kerneltools/test_vsass_*.py` |
| Ship a new file in the Modal images | nothing to add once it is committed, because the staging reads the files Git tracks (`studio/kernelbox/python/kernelbox/modal_shared.py:_kerneltools_files`) | a deploy check |
| Turn a regflow rewrite into cubin bytes | `python/kerneltools/regflow_emit.py`. regflow in sass-isa plans and checks the rewrite, and this module drives the editor. | the SASS editor's tests |
| Make a child process import this library | `core/rsi_core/paths.py:child_pythonpath`, which every spawning site uses | the callers' tests |

### Pitfalls

- In the Modal images the `studio/` folder is on `PYTHONPATH`, so the unit directory there would import as
  an empty namespace package if `kerneltools/python` did not come first. The image builders and the `kbox`
  launcher put this unit's `python/` beside KernelBox's in the same order.
- Keep the `python/kerneltools/` layout mirroring KernelBox's, because moved code does `parents[N]`
  arithmetic.

### Data and env overrides

- The moved modules keep their own env names (`KBOX_*`), which `core/rsi_core/env.tsv` lists.
  `import kerneltools` itself reads none.

### Directory map

| Path | What |
|---|---|
| `python/pyproject.toml` | the `rsi-kerneltools` distribution |
| `python/kerneltools/` | the package |
| `python/kerneltools/data/` | the GPU catalog, the SASS timing tables and the GPU peaks, found through `data_files.py` |
| `python/kerneltools/vsass*.py` | virtual registers in SASS text: the language and pool allocator (`vsass.py`), directives (`vsass_expand.py`), placement by liveness (`vsass_precise.py`), operand widths (`vsass_widths.py`), the read and write tier loader (`vsass_rw.py`) and the edit ladder both apps call (`vsass_edit.py`) |
| `python/kerneltools/compose/` | the SASS composer: one kernel linked from separately compiled SASS functions, inside its template contract ([SASS_COMPOSE.md](../../../docs/design/SASS_COMPOSE.md), which also covers `cuda-edit compose`). `compose/verify.py` checks a composed cubin. |
| `python/kerneltools/phased.py`, `phased_stats.py`, `power.py` | phased timing |
| `python/kerneltools/ab_verdict.py` | the A/B verdict |
| `python/kerneltools/sass_atlas/` | the SASS atlas, Markdown pages on each instruction family |
| `src/seedmix.c`, `Makefile` | the seed mix's C loop, which `make seedmix` builds into `build/lib/` |

## The sassedit guide

### Overview

The SASS editor reads a cubin's SASS with the control bits nvdisasm hides, edits it (one row, a recipe, or
the whole kernel as text), reschedules or resizes it, and writes a patched cubin that the nvdisasm oracle
accepts and the scheduler of record vouches for. KernelBox's `kbox sass` runs this editor, and the
user-facing reference is [SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md). Module names below are
files in the `sassedit` package.

### What it is

- **Public surface.** `api.py` (`__all__`, re-exported by `__init__.py`): `run(argv)` runs one verb in
  process into a `VerbResult` (`rc`, `reports`, `facts`, `error`, `error_kind`, `log`), and the rest are thin
  named functions. Nobody parses a verb's printed text.
- **Control bits** (bits 105 to 125 of each word) are the schedule. Too small gives a silently wrong result,
  and too large gives a slower kernel.
- **The rule.** `sass_sched`, the scheduler of record, reached only through `sched.py`, fills an edit's
  control words or checks the ones it pins. Rows an edit adds or changes in a dependency-relevant way are
  filled by its ladder, and neutral changes (an immediate) keep the compiler's word.
- **Writes** go through `cuda-edit` and then the oracle gate: the redumped bytes must match and nvdisasm
  must accept them. Without `cuda-edit` there is no write, and the refusal says so.

### Entry points

- The CLI is `kbox sass <verb>`, that is `python -m kernelbox.sassedit <verb>`, which reaches
  `cli.py:command_line`. The reading verbs are `info`, `disasm`, `analyze`, `cost`, `lookup`, `diff`,
  `locate` and `schema-check`. The edit verbs (`edit_cli.py`) are `control`, `text`, `asm`, `insert`,
  `delete` (`resize.py`), `text-edit` and `reschedule` (`textedit.py`). The project workflow is `dump`,
  `status`, `edit`, `apply-project`, `export-cubins`, `import-cubins` and `batch` (many verbs in one process,
  with shared caches).
- `ab` is the guarded A/B, and `--remote` crosses the boundary. It runs on a GPU, so it lives in KernelBox
  (`kernelbox/sass_ab.py`), and the `kernelbox` package lends it to this command line through
  `kerneltools/sass_verbs.py:register_verb`. With nothing registered, `edit_cli.py` refuses it by name
  (`AB_REFUSAL`). A resident pool worker is promised only the editor's own verbs, so
  `workflow_pool.py:run_batch` hands back a batch plan that runs a lent verb (`sass_verbs.needs_lending`,
  nested plans included), and the caller's batch process runs it.
- In process, `api.run([...])` is thread-safe, and `session=` picks the caches. The MCP `sass_lookup`,
  `sass_analyze`, `sass_reschedule`, `sass_resize` and `sass_textedit` tools call `service.py` from
  `kernelbox/mcp/tools/sass.py`.
- KernelScope calls in process through the declared API only. `git grep -l kerneltools.sassedit
  studio/kernelscope/src` lists its callers.

### Common tasks

| Task | Start at |
|---|---|
| Change a verb's behaviour | its owner (`edit_cli.py`, `textedit.py`, `reschedule.py`, `resize.py`, `apply.py`, `analyze.py`, `cost.py`) |
| Add a verb or flag | the parser in `cli.py`, or `edit_cli.py` for edit verbs |
| Change a scheduling preset's plumbing (`--sched`, `KG_SCHED_DEFAULT`, the pinned switch, a reply's `sched`) | `_sched_modes.py` (`parse_mode`, `resolve_mode`, `pinned_choice`, `edit_report`, which callers reach through `sched.py`) and `sched.py` (`lowering_refusal`). The table itself is `rsi_core.sched_presets`. |
| Change how words are filled or checked | `sched.py` (fill and plans), `sched_check.py` (the words check), `sched_waiver.py`, `noppad.py` |
| Change a gate | `edit_gate.py` (hazards), `regbudget.py`, `jumptables.py`, `ldgsts_guard.py`, `suspension.py`. [SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md) has the refusal words. |
| Change the verdict store | `verdict.py`, `identity.py`. KernelScope reads the store too (`serve/verdict.py`). |
| Change an MCP `sass_*` reply | `service.py`, `kernelbox/mcp/tools/sass.py` |
| Change `lookup` or `analyze` timing | `timing_source.py`, which puts NVIDIA's contract first and the measured law beside it |

### Invariants

1. Control words are filled or checked only through `sched.py`. A filled row needs the scheduler's checkout
   as well as its bundle. The hazard gate is `edit_gate.py`, its refusal names the fix, and the gates that
   refuse when they cannot run are `hazard_gate`, `exact_gate` and `shipped_walk_gate`, in `control` and
   `text` as in every other verb. `--allow-hazard` (MCP `allow_hazard=true`) writes with the findings
   attached.
2. Output is written only through `verdict.write_cubin`, and the write is atomic.
3. On a suspended arch a changed control field (bits 105 to 127) or row count refuses before any write.
4. A `verified` record has the posture `ptxas` or `nvidia_mimicry` (which a store written by an older
   release spells `exact_safe`). Every other record only takes verification away, and an `nvidia_mimicry`
   record is bound to the verifier identity (`identity.py`).
5. `session.DEFAULT` is the process's `Session`, `session.bound(...)` picks another for a block, and the
   material arch is a ContextVar.
6. Cross-unit names come only from `api.py`. `sass_edit_cli.py` and `sass_workflow.py` are flat entry
   points, so edit the owners here, never those files.
7. Neither a global default nor apply-project's request names a below-contract lowering
   (`sched.resolve_mode`). A below-contract lowering (`hardware`, `nvidia_mimicry+rows`) comes only from an
   inline block's `sched(...)` or one `text-edit` or `insert`, and a whole-kernel `reschedule` may name
   `hardware` and labels its output `below_contract`. An engine built under a research knob
   (`rsi_core.sched_presets.RESEARCH_KNOBS`) refuses.
8. `parse_mode` runs at every entry, with `ENGINE_MODES` and `resolve_mode` for the levels. An old name
   (`exact_safe`, `unsafe_measured`) is accepted on input, and a mode is always reported by its canonical
   name. Engines load by the table's engine string, so an old name never builds a second engine.

### Pitfalls

- `identity.py` hashes whole trees by content: the `kerneltools` package, `sass-isa/tools`, the stall tree,
  schemas, timing, `core` and the measured data, plus the bundle pins, binaries and every env knob the
  deciding code reads. It skips docs, tests and `core/rsi_core/env.tsv` (`identity.py:skip_file`). Any
  other change there gives a new identity, so earlier verified records stop applying.
- Shared-library inspection runs its fixed `ldd` command in an isolated child of our own interpreter, so a
  compiler's tool sandbox cannot hide the verifier's own dependencies. A failed probe of a dynamic ELF gives
  no identity, and only a confirmed static or non-ELF input may have no libraries.
- A verified record is written only while every identity input is older than the process
  (`identity._stale_process`), so a long-lived process (a serve, a `workflow_pool` worker) that outlives a
  code edit stops vouching until it restarts. A setting that changes which binaries the verifier runs after
  the first solver call refuses too (`identity._bins_moved` names the binary), so a process that forks
  workers warms under their settings.

### Data and env overrides

- `SASS_SCHED_DATA`, `SASS_ISA_ROOT`, `SASS_ISA_TOOLS`, `SASS_ISA_STALL`, `CUDA_EDIT`, `NVDISASM`,
  `KBOX_SASS_ASSEMBLER_DIR` and `SASS_SERVE_BIN` (the regen-rs `sass` binary) are resolved by `tools.py`
  through `rsi_core.paths`.
- `KBOX_DEPCAPS_CACHE` and `KBOX_DEPCAPS_TTL` set the tool-provenance cache (`provenance.py`). The TTL
  bounds what a process reads from disk.
- The measured tables are in `kerneltools/data/`, with per-arch `pipes.json` from the schema tree.

### Directory map

| Module | What |
|---|---|
| `api.py`, `__init__.py`, `__main__.py`, `cli.py`, `edit_cli.py` | the public API and the command lines |
| `session.py`, `common.py`, `files.py`, `tools.py`, `provenance.py` | per-session caches, constants, the file cache, tool location and provenance |
| `cubin.py`, `cubins.py`, `project.py`, `redump.py`, `workspace.py`, `status.py` | cubin words and sets, the project bundle (`cuda-edit dump`), redump and the workspace |
| `text.py`, `jsonl.py`, `asm.py`, `attrs.py`, `operands.py` | `.hsass` text, JSONL rows, assembly, row attributes and operand reads and writes |
| `textedit.py`, `edits.py`, `plan.py`, `recipe.py`, `resize.py`, `reschedule.py`, `changes.py` | the edit verbs |
| `edits_region.py`, `edits_retaddr.py`, `edits_copy_reconv.py` | `edits.py`'s region replacement, return-address proof and re-bake, and dual-copy reconvergence proof (`edits.py` re-exports their names) |
| `apply.py`, `apply_gates.py` | `apply.py` stages the output, runs the oracle and handles the redump and rollback, and `apply_gates.py` checks the proposed cubins before publication |
| `verdict.py`, `identity.py`, `identity_bake.py`, `ctrl_delta.py` | the verdict store, the verifier identity, and the judgement of a variant that changes only stall words |
| `sched.py`, `_sched_modes.py`, `sched_check*.py`, `sched_audit.py`, `sched_waiver.py`, `noppad.py`, `timing_source.py`, `hardware.py` | the scheduler-of-record bridge, the scheduling presets' names and resolution (`sched.py` re-exports them), word checks, audits, NOP pads, the timing source, and hardware mode's lowering and label |
| `edit_gate.py`, `hazards.py`, `defuse.py`, `regbudget.py`, `ldgsts_guard.py`, `suspension.py` | the gates |
| `jumptables.py`, `jtcopy.py`, `landings*.py` | jump-table landings and their proofs |
| `analyze.py`, `cost.py` | read-only table views: pipes, stalls, latencies and kernel cost |
| `service.py` | the MCP `sass_*` service |
