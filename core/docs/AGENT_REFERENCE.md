# core agent reference

The core guide ([AGENTS.md](../AGENTS.md)) keeps the commands and rules every session in `core/` needs. This
file holds the reference it points to, so read the section a task needs. [README.md](../README.md) is the
deeper reference by topic.

## How the rest of the repository gets it

`rsi_core` imports only the standard library at module level. Its two third-party uses, the `mcp` SDK in
`rsi_core.mcp` and `blake3` in `rsi_core.digest`, are imported on first use. Nothing is resolved or read at
import time.

sass-isa tools run under `/usr/bin/python3` with no venv and import the package through the relative
symlink `sass-isa/tools/rsi_core -> ../../core/rsi_core`, because `tools/` is already on their `sys.path`.
`scripts/rsi_core` is the same kind of link for the standalone scripts. Everything else puts `core/` on
`PYTHONPATH` or `sys.path`: the test runners (`tests/unit.py`), the launchers (`scripts/dedicated.py`,
`studio/cloud/bootstrap.py`) and the Modal images. `core/pyproject.toml` also makes it an installable
package, `rsi-core`, whose `rsi` command is `python3 -m rsi_core`.

## Entry points

| Module | What it owns |
|---|---|
| `paths` | the one resolver: `unit_root`, `tools_dir`, `stall_dir`, `cuda_edit`, `sass_bin`, `sass_bin_env`, `schema_path`, `data_dir` (`environ=` reads a mapping), `sched_data_dir`, `import_tool`, `clear_cache`, `UNITS`, `Unresolved`; `package_root` and `child_pythonpath`, the one way to pin a Python child's `PYTHONPATH` to this process's copies |
| `arches` | the arch fleet: `ALL_ARCHS`, `DROPPED_ARCHS`, `NEVER_GENERATED`, `ARCH_ALIAS`, `LOCALITY_ARCHES`, `canonical_arch`, `sm_token` (both take `suffixes=` and `error=`), `locality_capable`, `locality_refusal` (the GPUs with two CUDA locality domains), `WARP_SLOTS` (warp slots per SM, which kerneltools' register budget and KernelScope's occupancy model read), `device_sm_arch` |
| `distribution` | the architecture capabilities of this build, which the source packager sets together, with no environment override |
| `io` | `sha256_file/bytes/stream`, `is_sha256`, `read_json`, `read_json_object` (bounded, lstat-regular), and the one atomic-write family ([README](../README.md#atomic-writes-rsi_coreio)): `atomic_open`, `atomic_path`, `atomic_write_bytes/text/json`, `stage_files`/`put_in_place`, `sync_dir`, `note_rename`, `dir_syncs`, `sweep_temps`, `is_temp_name`, `atomic_publish_json`, `json_bytes` |
| `secrets` | checked reads and writes of local secret files, which must be regular files owned by this user with no group or other access |
| `digest` | digests that name their algorithm (`"<alg>:<hex>"`, sha256 or blake3): `parse`, `hasher`, `of_bytes`, `available`, `preferred`, and the seed-fill readers `recipe_digest`, `recipe_wire`, `row_digest`, `echo_digest` |
| `ctrl` | `CTRL_FIELDS`, the masks, `legality_ctrl`, `get`/`put`/`pack`/`unpack` (full word or `hi=True`), `only_waits_longer`: the control bits of a 128-bit SASS word |
| `sched_records` | `dependency_rows` returns a scheduler finding's producer and consumer in that order, from row numbers or the corresponding offsets in the original program |
| `sched_presets` | the scheduling presets: the one table of preset names, aliases, parts and labels that every package reads |
| `optimize_features` | the one table of the order and register optimizer's switches, which the page's menu, `kbox sass reschedule --no-<name>` and the MCP `features` key all read |
| `sass_text` | `norm_sass` (the audit form), `squash_ws`, `PCREL_RE`, `absolute_targets`, `resolve_labels`, and `definite_writes`, the registers a row fully replaces when its guard holds |
| `sass_memory` | `access_spaces` follows possible memory dependencies; the scheduler and the editors share the LDGSTS store list and its architecture rule here |
| `sass_reference` | reads the installed inline SASS reference; the standalone installer can load this file alone |
| `names` | `kernel_file_stem`, `cap_stem`, `symbol_hash8`: names over 128 bytes become an 80-byte prefix plus 8 hex digits (twin of `cuda-edit dump`) |
| `elf_sections` | the one ELF64 little-endian section-table reader: `sections` (every header in index order, with its name and its own file offset; `named=` and `plain=` refuse more) and `iter_sections`, the older `(name, header, offset, size)` walk |
| `nvinfo_tables`, `nvinfo_notes` | the tables of code offsets in a function's `.nv.info.<function>` section and the check that an edit leaves each of them true; the listing labels that mark no place control can go |
| `edit_suspension` | arches whose schedule-changing edits are suspended (sm_75): `SUSPENDED_EDIT_ARCHS`, `refuse_changed_cubin`, `refuse_changed_words`; twin of `cudaparsers/src/suspended.rs` |
| `cudaparsers_native` | the bridge to `cudaparsers/ffi`, the native ports of the listing readers, the line-table decoders and the ELF reads: `choose` (each call site's `CUDAPARSERS_NATIVE` rule: `1` native, `0` the Python original, `shadow-strict` both, raising on any difference; a port's `REFUSED` or `OUTSIDE` runs the original, so a caller gets the original's own exception), `library` (raises `NativeLibraryError` naming `make cudaparsers-ffi` when the library is missing, stale or broken), `source_digest` (a sha256 of the crate's build inputs, no git). Both of its errors derive from `NativeError`, a `RuntimeError` |
| `exact_ints` | the MCP reply rule for ints past `SAFE_MAX` (2**53 - 1): `exact_reply` writes them as decimal strings plus a top-level `big_ints` block |
| `wire`, `_mcp_outputs` | the inline binary codec (`encode_bytes`, `decode_bytes`: base64, optionally zlib); run outputs checked against the request (`fetch_output`) |
| `mcp` | the KernelBox MCP client transport: `resolve_boundary`, `using`, `call`, `user_client` (one context's calls as a user of this process's token, with their fair-turn weight), `list_tools`, `probe`, `call_once`, `list_tools_once`, `KboxMcpError` (with a `stage`), `set_budget_clock`; `boundary_chosen_by` and `unchosen_billed_error`, the rule that a billed boundary refuses unless the caller chose it; the seams a test fakes: `dispatch`, `dispatch_list_tools`, `call_async`, `open_streams`, and `answered_by`, which fakes a whole boundary |
| `_mcp_journal` | the in-flight journal of the GPU runs KernelBox holds for this process, and the follow loops of a GPU verb that answered pending; `mcp` calls it through the module and re-exports its public names: `JOURNAL_ENV`, `JOURNAL_SCHEMA`, `STOPPED_WORDS`, `journal_label`, `journal_stopped`, `run_ended`, `cancel_batch`, `cancel_unfinished`, `cancel_labels`, `cancel_journal`, `read_journal` |
| `_mcp_boundaries`, `_mcp_error` | boundary configuration: the offline and cpu-only settings, the config folder, the endpoint and token files, the named registry, URL redaction, `resolve_agent`, `resolve_boundary`, `resolve_config`, `configured`. `mcp` re-exports every public name, and both modules call them through `mcp`, so a patch there reaches every caller. `_mcp_error` is the leaf that holds `KboxMcpError` and `stage_hint` |
| `_mcp_relay` | the relay through a person's browser tab, over a socket that a lane worker of their serve inherited (`KBOX_MCP_RELAY_FD`); `mcp` re-exports `RELAY_FD_ENV`, `RELAY_URL`, `relayed`, `relay_broken` and `relay_send_check`, and keeps the frame limit `RELAY_MAX_FRAME_BYTES` itself |
| `live_optin` | the one opt-in that lets a test reach a real boundary: `KG_LIVE=1` plus a named boundary (`KBOX_MCP_URL` or `KBOX_MCP_BOUNDARY`) |
| `calllog` | a call log, one JSON line per call a server answers, which KernelScope's serve and KernelBox's MCP server write; a record holds the call's facts, never what it carried |
| `http_guard` | standard-library HTTP parsing, constant-time comparison and outbound URL checks, shared by KernelScope, the ISA viewer and the front door |
| `serve_mode` | the public server modes: `cpu_only` (`KG_CPU_ONLY=1`, no GPU run), `check`, `refusal`, `request_scope` and `keep_nothing` for a request marked keep-nothing, and the memo owner of a request: `local_memo_scope`, `carry_local_memos`, `remote_keep_nothing` |
| `studio_start` | the numeric parts of a personal Studio start that can travel in a status reply |
| `target_arch` | the arch a command targets when its caller named none: `resolve`, `Target`, `ArchUnresolved`, `local_device` ([README](../README.md#the-target-arch-rsi_coretarget_arch)) |
| `deploy_guard` | the Modal deploy rules: `environment` (`--env` or `MODAL_ENVIRONMENT`, never Modal's default), `tracked_changes`/`clean_tree` (no tracked changes unless `--allow-dirty`), `refuse_raw_modal_deploy`, `Refused`; the checks of a web address's suffix and host (`is_label_suffix`, `modal_host`, `modal_host_parts`, `modal_source`, `suffix_in_host`, `host_keeps_label`, `modal_web_source`); `stopped_refusal` and `EPHEMERAL_APP_STATES` for apps Modal shows stopped or temporary; `modal_deploy_target` and `modal_deploy_ref`, the environment and app reference a `modal deploy` run names; and the supported-deploy mark (`unsupported_deploy`, `supported_child_env`, `supported_deploy`, `KG_SUPPORTED_DEPLOY`) |
| `release_records` | the release record files that a deploy ignores when it compares its tree with the release commit |
| `l2_policy` | the L2 state a timed launch starts from and the preparation that makes it, shared by KernelBox and KernelScope: `resolve_l2`, `resolve_l2_mode`, `wire_l2_keys`, `l2_state`, `l2_prep_of`, `l2_prep_mismatch`, `ncu_cache_control`, `L2_STARTS`, `L2_MODES`, `L2_PREP` |
| `launch_attrs` | a launch's cluster, L2 and shared-memory carveout attributes: one vocabulary and one set of value checks for KernelScope's plan keys and KernelBox's `run_cubin@1` `launch_attrs`, raising `LaunchAttrError` with a `code` |
| `tensormap` | a `CUtensorMap` parameter bound to a named buffer: `normalize`, `check`, `wire` (the launch-plan `tma_desc` row), `wire_offset` |
| `run_cubin_schema` | the `run_cubin@1` item's key sets, limits and structural checks, shared by the KernelBox MCP validator, the worker, the registry's remote item and KernelScope's program runs, so the layers cannot drift: `SCHEMA_KIND`, `ITEM_CORE_KEYS`, `MCP_ITEM_KEYS`, `WORKER_PAYLOAD_KEYS`, `check_item_keys`, `validate_item_core`, `validate_plan_structure`, `validate_exec_side`, `check_exec_side_l2`, `validate_cubin_ref`, `validate_defines` |
| `pristine_waiver` | which verifier hazards of an edited program are ptxas's own pairs, covered no worse, and the accept rule beside it: `Program`, `judge`, `recheck`, `differential`, `accept_pair`, `copy_image`, `key_of` ([README](../README.md#the-pristine-pair-waiver-rsi_corepristine_waiver)) |
| `plain_pickle` | a cache's pickle read back as untrusted input: `loads`, `Unpickler` and `class_table` make only the plain types and the classes a reader admits, never anything else a file names |
| `mathmode` | a CUDA build's floating-point math: `with_default_math` (the fast-math default for user kernels and the `--no-fast-math` opt-out), `math_mode` (the `math` reply record), `flushes_denormals`, `flush_switch`, `math_mismatch_warning` (what an A/B of two builds leads with) |
| `proc` | the child-process memory cap (`mem_cap_bytes`, `capped_argv`, `run_capped`) and a data-size limit on one command and its children (`data_capped_argv`); `descendants`, a process tree that no exiting thread can hide a child from; `tool_env`, the allowlisted environment for a subprocess that compiles posted code (no credentials); `effective_cpu_count`, `cpu_pressure_path`/`cpu_pressure`; `set_pdeathsig` and `ParentGoneError`; the cgroup v2 readers `cgroup_events`, `cgroup_procs`, `cgroup_populated`, `cgroup_memory_stats`, and `cgroup_kill_and_wait` |
| `toolkit` | the pinned CUDA toolkit, stdlib only: `VERSION`, `RELEASE`, `ROOT`, `PTX_ISA`, `system_cuda_roots`; the ISA oracle `ORACLE_RELEASE`, `ORACLE_BUILD`, `ORACLE_ROOT`; `NVDISASM_FIX`; the toolkit epoch `EPOCHS`, `EPOCH` (`KG_TOOLKIT_EPOCH`) and `epoch_refusal` ([README](../README.md#the-toolkit-epoch)) |
| `nvdisasm` | the one door to nvdisasm (`nvdisasm/`): `disasm` (whole inputs, kept as compressed listing files, or as SQLite rows in a serve owner's own store), `words` (instruction words, offset-0 text, kept as SQLite rows), `identity`, `interactive`, `kernels`, `life_counts`, `forget` (this process's memos); one store under one cap, with slots; CLI `python3 -m rsi_core.nvdisasm` |
| `pidreclaim`, `darwin_proc` | per-process scratch directories reclaimed once their creator is gone, and guarded signal helpers (`signal_group`, `signal_popen`, `signal_pid`); macOS stand-ins for `/proc` |
| `private_tmp` | per-user private directories in the shared temp directory: `private_tmp_dir` (`<stem>-<euid>`, made 0700), `still_private` (the check again on every use), `PrivateDirRefused` |
| `spans` | named timing spans that library code marks (`span`, `add`) and a host records (`set_sink`); with no sink a span is a shared null context. KernelScope's op timings are the sink, so `sassedit:<verb>`, `sched:evidence_*` and `nvdisasm:{slot_wait,run,store_read,store_write}` land in an op's rollup |
| `fairq` | fair turns between people wherever their work queues: `fair_key` (person, else address, else session; admins weigh `ADMIN_WEIGHT`), `Waiter`, `FairState`, `pick` (a person waiting `AGE_S` since their last turn first, then weighted stride with kept charges, then a person's interactive work before their background work), `FairGate` (a semaphore that grants by `pick`) |
| `fdwait` | waits for descriptors with poll(2), never select(2), whose `FD_SETSIZE` refuses a descriptor of 1,024 or more: `ready(objs, event, timeout)`, `readable`, `writable`, `READ`, `WRITE`; a descriptor that is not open counts as ready, so its read or write raises |
| `fdpull` | hands open descriptors to another process without sending them over a socket, because the kernel limits descriptors in flight per Unix user |
| `pidfd` | a process held by a descriptor, so a signal never reaches a recycled pid: `PidFd` (`poll_exit`, `send_signal`, `detach`, `from_fd`), `available`; a session leader's other members pinned, stopped and killed while the leader is provably alive: `session_of`, `session_members`, `pin_member`, `pin_session`, `stop_session`, `kill_pinned`, `kill_session`, `unpin` |
| `treewalk` | a general tree walk through opened directory descriptors: `walk_tree` (yields `TreeEntry`; a link is classed before it is followed, a directory met again is not entered twice unless the caller passes `dedup_dirs=False`, and `WalkLimitError` stops it at the entry bound), `scan_dir`, `resolve_links`, `trace_links`, `ancestor_chain`, the settle guards `stat_sig`, `is_settled`, `links_settled`, and the dist-info RECORD readers. It is not the verifier identity's walk, `identity.walk_tree` |
| `speculate` | runs a call in a forked child beside other work and keeps its answer only when needed: `live_children`; fair forks (`allow`, `refusal`, `speculative_fork`, `write_gate`, `gate_admit`); `drop_inherited_fds`, so a speculation child shares no open file with its parent |
| `forksafe` | module state renewed in a forked child: `fresh` (a lock free, a container or `threading.local` empty), `held` (a lock every fork takes); SQLite connections a forked child inherits and leaves open: `abandon`, `Owned` |
| `fswatch` | inotify watches that tell a memo nothing changed, so it can skip its stats: `Watch` and `watching()`; only on ext4, xfs, btrfs and tmpfs, never under gVisor, and anything it cannot vouch for reads as a change; `FORCE_OFF` turns it off for a test |
| `identity`, `idwalk` | cache identity, the one way a cache keys on what its computation read: `Store` (a persisted cache that sweeps itself), `Reads`, `reading` and `note` (a read set), `digest` and `stat_digests`, `code` (the Python code this process loaded), `tool` (an executable and the files it runs with), `CodeMaps`, `mark_used` and `sweep`, and `walk_tree`, the verifier identity's walk of its trees. `walk_tree` and `stat_digests` run in libidwalk ([native/idwalk](../native/idwalk/README.md)); `idwalk` holds its public names |
| `env` | `env.tsv`, `registry`, `get`, `literal_reads`; `python3 -m rsi_core env [--unit U] [--undocumented]` ([README](../README.md#the-env-registry)) |
| `corpus_licences` | the corpus catalog's licence verdicts, shared by corpus indexing and release builds |

## Common tasks

Run each test command from the repository root.

| Task | Start at | Prove it with |
|---|---|---|
| Add or change a shared helper | the owning module above; keep it stdlib-only | `make test`, then the readers' tests with `make extra-tests ARGS="extra-tests/<package>"` |
| Read a new environment variable | a literal `os.environ` read, and its row in `rsi_core/env.tsv` (the name, then the folder that reads it) | `make extra-tests ARGS="extra-tests/core/test_env_registry.py"` |
| Change resolver order or a resolver | `paths.py` ([rules](../README.md#resolver-rules)) | `make test`, which loads the scheduler bundle and the assembler through the resolvers |
| Change the MCP transport | `mcp.py` ([README](../README.md#the-mcp-transport-rsi_coremcp)) | `extra-tests/core/test_mcp_tool_surface.py` and KernelScope's `kbox_client` tests in `extra-tests/kernelscope/` |
| Change the pristine-pair waiver or the accept rule | `pristine_waiver/` ([rules](../README.md#the-pristine-pair-waiver-rsi_corepristine_waiver)) | KernelScope's ktime and inline SASS tests in `extra-tests/kernelscope/` |
| Change the target-arch order | `target_arch.py:resolve` ([order](../README.md#the-target-arch-rsi_coretarget_arch)) | KernelScope's `lineinfo_split/arch_resolve.py` callers and their tests |
| Change the identity walk | `identity.py` and `native/idwalk/` together | `make idwalk-native`, `make native-tests`, then a run with `RSI_IDWALK_NATIVE=shadow-strict` |

## Pitfalls

- The two symlinks `sass-isa/tools/rsi_core` and `scripts/rsi_core` are how tools that run under
  `/usr/bin/python3` reach the package, so neither is dead code.
- Importing `rsi_core` wraps the import system's `SourceLoader.get_code` and the bytecode read and load
  inside it (`rsi_core/_import_watch.py:_watch`), so `identity.code()` knows which bytecode file each later
  import ran even after that file is rewritten, and it wraps pytest's rewriter cache when pytest is loaded
  first. A module imported before the watch is judged by the bytecode file that the watch noted as it
  began, so the `kernelbox`, `kerneltools` and `lineinfo_split` packages import `rsi_core` first.
- `paths.data_dir(env, default)` and `paths.sched_data_dir()` treat an empty value as unset.
  `sass-isa/timing/contract.py` reads `SASS_SCHED_DATA` itself and falls back to its tracked floors.
- `RESOLVER_DEBUG=1` prints each resolver's winner and the aliases it ignored.

## Data and environment overrides

- `rsi_core/env.tsv` lists every environment name the repository reads, by the folders that read it.
  `python3 -m rsi_core env --unit core` lists the names core reads.
- Resolver overrides: `SASS_ISA_ROOT` (aliases `NVSP_DIR` and `KBOX_SASS_ASSEMBLER_DIR`), the engine's
  `SASS_SERVE_BIN` (aliases `SYNTH_SASS_BIN` and `SASS_BIN`, which must name the same file; a tool that
  pins the engine sets all three with `paths.sass_bin_env`), `CUDA_EDIT`, `SASS_SCHED_DATA`;
  `RESOLVER_DEBUG=1`.
- MCP client: the `KBOX_MCP_*` rows; configuration in `~/.config/kernelbox-mcp/` (`boundaries.json`,
  `tokens.json`).
- The identity's tree walk runs in libidwalk (`make idwalk-native`), the only path: a missing or stale
  library raises `rsi_core.idwalk.Unusable` at the first walk or hash. `RSI_IDWALK_LIB` names another
  library (default `native/idwalk/target/release/libidwalk.so`), and `RSI_IDWALK_NATIVE` is the switch that
  goes with the legacy Python walk: `1` or unset for libidwalk, `0` for the Python walk, and `shadow` or
  `shadow-strict` for both, compared field by field, `shadow-strict` raising on a difference. A walk or a
  batch hash in libidwalk defers a Ctrl-C until its call returns.
- The listing and line-table parsers run in libcudaparsers_ffi (`cudaparsers/ffi`, `make cudaparsers-ffi`),
  one of the native libraries in `scripts/native_libs.py`. With `CUDAPARSERS_NATIVE` unset or `1`, a missing
  or stale library raises `cudaparsers_native.NativeLibraryError`, `0` runs the Python originals and
  `shadow-strict` runs both and raises on a difference. `CUDAPARSERS_NATIVE_LIB` names another library
  (default `cudaparsers/ffi/target/release/libcudaparsers_ffi.so`), read at the first load, blank as unset,
  and checked against the crate's sources like the default.

## Directory map

| Path | What |
|---|---|
| `rsi_core/` | the package (modules above); `__main__.py` is the `rsi` CLI (`env`, `toolkit`) |
| `rsi_core/nvdisasm/` | the nvdisasm door: process pool, admission, listing store and word decoder |
| `rsi_core/pristine_waiver/` | the waiver and the accept rule, one module per concern (its `__init__.py` lists them) |
| `native/idwalk/` | libidwalk, the identity walk's native twin |
| `native/nvdisasm_forkserver/` | the nvdisasm fork server, an `LD_PRELOAD` library that spares each run nvdisasm's own table build |
| `../extra-tests/core/` | core's CPU tests |
