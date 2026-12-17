# Iteration-speed knobs

KernelScope's edit-to-result loop is fast because of a set of caches, overlaps and guards, and each of
them has one switch. Every default is the fast, safe path. Touch a knob only to debug, by turning a
mechanism off and measuring again, or to fit the serve onto a small machine.

All of these are environment variables that the serve or its workers read. Restart the serve after you
change one, because warm workers keep the old values.

## Build and proof

| Knob | Default | What it does | Touch it when |
|---|---|---|---|
| `KSCOPE_SPLIT_FIRST` | `1` | The first paint is the split parts view, which the proof build publishes early, so there is no separate phase-A compile. A source that does not compile answers as soon as the proof's original-side compile fails, with that compile's stderr. | `0` restores the original-first order, to isolate a fault in the split build. |
| `KSCOPE_SPLIT_REFINE_S` | `600` | How long the background refine of a build whose split search kept statements whole may run (`serve/split_refine.py`). It narrows that set with trial compiles beside your edits, saves what it reached in the kernel's split memory, and the page rebuilds once it finds a finer split. `0` starts no refine. | `0` keeps a busy machine's compilers for builds. Raise it for a big kernel whose refine stops at the limit. |
| `KSCOPE_SUPERSEDE` | `1` | A new edit stamps the previous build's supersede marker when it is admitted, so the stale phase B stops at its next checkpoint. | `0` serializes builds while you debug preemption. |
| `KSCOPE_VERIFIED_GATE` | `auto` | With `auto`, a run that arrives before the identity proof finishes executes the outstanding build's own cubin at once, marked as such, and a failed proof voids it visibly. If any of the artifact's last 3 completed proofs failed, the gate waits for the proof until 3 pass again. `block` always waits, and `fast` never does. | `block` for a benchmarking session where a voided number is worse than waiting. |
| `KSCOPE_UPGRADE_WAIT_S` | `3600` | Bounds how long the collect step waits for a parked phase B (`serve/phased.py`). | A wedged collect while debugging. |
| `KSCOPE_PROOF_OVERLAP` | `1` | The identity proof switches its link to the split tree as soon as the original's nvcc has started cicc, because by then nvcc has read every project path. The split compile then overlaps the original's cicc and ptxas. It is used only with nvcc 13.4 or 13.5, the releases this was verified on, and it is off where /proc lists no child processes, and under `-G`, `-src-in-ptx`, `--threads`, `-gencode`, `-split-compile`, an options file (`-optf`) or `NVCC_PREPEND_FLAGS`/`NVCC_APPEND_FLAGS`. A build that falls back says so in its timings (`counters.proof_compiles_serial`). | `0` compiles the two sides one after the other. |
| `KSCOPE_MODID_WITNESS` | `1` | Runs the self-witness compile that backs the masked `.strtab`/`.symtab` proof, speculatively beside the pair. | `0` skips it when the masked proof alone is acceptable. |
| `KSCOPE_NVRTC` | on | A build whose compiler choice is `auto` or `nvrtc` may use NVRTC in the warm server ([NVRTC_PATH.md](NVRTC_PATH.md)). `off` turns it off for this serve, so `auto` always uses nvcc and `nvrtc` refuses. | `off` rules NVRTC out of a build fault. |
| `KSCOPE_TRACE_MEMO` | `1` | A CUDA trace keeps the cubin it compiled (`trace_memo.py`), keyed by the device text nvcc compiled, so a repeat trace of the same source and settings skips nvcc. A trace whose main file, flags and toolchain match a kept build first reruns nvcc's device preprocessing to look it up, which costs about a quarter of a compile. A kernel whose cubin could name its own file is never kept: a device assert's `__FILE__`, an anonymous namespace, a static device function nvcc did not inline, or `__builtin_FILE` or `source_location` anywhere in its preprocessed text, toolkit headers included. That excludes every kernel that includes CUB, Thrust, `cuda_fp8.h`, `cuda_fp6.h`, `cuda_fp4.h`, `cooperative_groups.h`, `cuda/barrier` or several `cuda::std` headers. The reply's timings count `trace_memo_hits` and `trace_memo_misses`. | `0` rules the memo out of a trace fault. |

## Memos and caches

| Knob | Default | What it does | Touch it when |
|---|---|---|---|
| `KSCOPE_FN_PRODUCT_MEMO` | `1` | Phase B adopts phase A's flow and latency products for each code image, held in RAM. `KSCOPE_FN_PRODUCT_MEMO_MB` (default 96) budgets it. | `0` when you compare adopted products against recomputed ones. |
| `KSCOPE_FN_PRODUCT_MEMO_DISK_MB` | `512` | The disk tier of the same memo, so a recycled worker skips re-assembly. It lives under `KSCOPE_FN_PRODUCT_MEMO_DIR` (default `$XDG_CACHE_HOME/kernelscope/prodmemo`, or `~/.cache` when that is unset), a directory of its own that a sweep may empty, or in the kernel's `.products/prodmemo` inside a serve op. A put sweeps the directory back to its budget at most once an hour (`rsi_core.identity.sweep`), least recently used first, and keeps what was put or used within the hour, so the budget is soft. Each entry holds the code identity that made it (`code_identity.py`), which should make stale products impossible. `0` disables it. | Disk pressure, or a suspicion of stale products. |
| `KSCOPE_RECORDS_MEMO` | `1` | Keeps one parsed `-g -hex` record list per cubin content, shared by the proof, the view and salvage, budgeted by `KSCOPE_RECORDS_MEMO_MAX_ROWS` (400000). It also keeps one parsed `-gi` listing per cubin content and flags for `nvtools.disasm` (200000 rows), so the verified artifact reuses the parts view's parse. | `0` measures the raw parse cost. |
| `KSCOPE_PLR_MEMO` | `1` | Keeps one parsed `-plr` table per code image, so phase B adopts phase A's. | `0` forces fresh oracle passes. |
| `SASS_SCHED_FASTLOAD` | `1` | Keeps content-keyed pickles of the audited read/write tier and the built floor tables beside the bundle, so building the scheduler takes seconds instead of about 15 s. | `0` when the cache itself is the suspect. |
| `KSCOPE_PATCH_HISTORY_CAP` | `64` | Compaction drops the oldest droppable `patches.json` records past the cap. Active ancestry, records pending verification and diagnostic records are spared, so the count can exceed the cap. `KSCOPE_KTIME_SHARD_RUNS` (default 6, and `0` keeps every run) bounds how many ktime runs keep their instrumented cubins. | Raise it to keep a long forensic history. |
| `INLINE_SASS_BUNDLE_ROOT` | `$TMPDIR/inline_sass_bundles-<euid>` | Where the pristine dump bundles live. | Point it away from a shared /tmp. |
| `INLINE_SASS_SRC_ROOT` | `$TMPDIR/inline_sass_src-<uid>` | Where an inline-SASS build writes the marked source that nvcc compiles. There is one directory per file name and text, so the path that the cubin's line info carries is the same on every build of that text, which gives the same cubin bytes (duplicate detection in a climb, cubin-keyed cache hits). Because the path is in the cubin, it names no user. A directory that no build touched for a day is removed. | A temp directory that changes from one build to the next. |
| `LINEINFO_SPLIT_PCH_DIR` | `$XDG_CACHE_HOME/lineinfo_split/pch` | The process-wide folder of clang's precompiled toolkit headers (`clang_setup._pch_dir`). A serve that owns its memos keeps a user's precompiled headers in its session folder and puts only public ones here. | Point it away from a shared cache. `LINEINFO_SPLIT_NO_PCH=1` turns precompiled headers off when they are the suspect. |
| `LINEINFO_SPLIT_CUDA_PATH` | the epoch root, else `/usr/local/cuda` or the newest `cuda-*` | The CUDA install that clang parses against and passes as `--cuda-path` (`clang_setup._find_cuda_path`, which does not read `CUDA_HOME`). If no candidate holds `include/cuda_runtime.h`, a parse refuses. | A machine whose clang parses against the wrong toolkit. |

## Workers and background work

| Knob | Default | What it does | Touch it when |
|---|---|---|---|
| `KSCOPE_BG_IDLE_GRACE_S` | `0.25` | A patch's background tail (verify, snapshot, mode diff) waits for its lane to go idle instead of racing the next op. | `0` restores the race, for A/B timing. |
| `KSCOPE_MODE_DIFF_INLINE` | off | An inline-verified apply (the page's edit, an armed Run, `kernel_new`) returns before its report-only mode diff, which the background tail settles and stores on the patch record, as for a deferred apply (see `mode_diff` in [INLINE_SASS.md](INLINE_SASS.md)). | `1` computes the diff before the reply, for A/B timing or when the tail is the suspect. |
| `KSCOPE_WORKER_MEM_BUDGET_GB` | RAM/8, or (limit − 8 GiB)/8 under a cgroup limit, at least 1 GiB | Retires idle lane workers past a resident-byte budget, while the minimum worker count stays. A worker's bytes include its children: its `sass serve` processes, nvdisasm and the `sass_workflow` pool workers it spawned. See the section below. Set in GB, it replaces both rules, and `0` means a count-only limit. | Small machines, a serve that shares a loaded machine, or a cgroup whose limit or request is not what the serve may use. |
| `KSCOPE_WORKER_ZYGOTE` | `1` | New lane workers are forked from one warm process, the zygote (`serve/zygote.py`), instead of each starting a new interpreter and loading the scheduler, the inline-SASS engine and the ktime tables itself. See the section below. | `0` spawns every worker, when a forked worker is the suspect. |
| `KSCOPE_WORKER_IDLE_REAP_S` | `900` | How long an idle lane worker (about 1.5 GB) may sit before it is retired for its memory. Its replacement forks from the zygote in about 0.06 s while the zygote lives, and its `sass serve` respawns behind it in about 1.5 s. A replacement spawned without a zygote pays every cold load again, about 15 s. The idle time counts from the lane's last op of any kind, or from a person's last opening of its kernel's SASS editor. | Raise it on a big machine that keeps many kernels open. `KBOX_WORKFLOW_WARM_IDLE_S` is the same idea for the `sass_workflow` workers. |
| `KSCOPE_ZYGOTE_IDLE_S` | `7200` | How long the zygote may sit unused before it retires, never sooner than `KSCOPE_WORKER_IDLE_REAP_S`. It counts as used while one of its workers lives. Over the worker byte budget it retires after `KSCOPE_WORKER_IDLE_REAP_S` instead, before a recently used worker is evicted. Keeping it lets the first click after a break fork a worker instead of warming a new zygote, for about 1.3 GB held. | Lower it to give the memory back sooner. |
| `KSCOPE_ZYGOTE_EXTRA_ARCHS` | none | Archs, comma or space separated, whose inline-SASS engine, scheduler and first-fill tables the owner's zygote warms beside the serve's own arch, under the same `KERNELSCOPE_NO_PREWARM` switch. It warms the serve's own arch last, since only the last arch's read/write tiers stay live. A worker forked for a kernel of a listed arch shares that engine (about 850 MiB) instead of loading its own, and the zygote holds that much more. An arch that fails to warm is logged once, and its workers load their own. A person's zygote ignores it. | A serve whose workers often edit kernels of another arch than its own. |
| `KSCOPE_MAX_PARALLEL_OPS` | `3` | Caps concurrent op dispatch. It is a semaphore, not a serializer. | A last-resort lever for a wedge. `1` makes everything take turns, so expect a slower serve. |
| `KERNELSCOPE_OP_FRESH` | unset | Uses a fresh worker per op, with no warm lanes. | Reproducing cache-coherence bugs only, because everything gets slower. |

### The worker memory budget

On a plain machine the budget is physical RAM/8. When a cgroup memory limit below RAM applies, as in a
container or a systemd unit with `MemoryMax` or `MemoryHigh`, the budget is (limit − 8 GiB)/8, at least
1 GiB, which is 3 GiB at a 32 GiB limit. The limit is the tightest cgroup v2 `memory.max` or `memory.high`
on the serve's cgroup and its ancestors, else cgroup v1 `memory.limit_in_bytes`. An unreadable or garbled
file counts as no limit (`rsi_core.proc`).

When the cgroup also sets a memory request, the request counts as the limit for both rules
(`rsi_core.proc.container_memory_bound` takes the minimum of RAM, `memory.max`, `memory.high` and the
request). A Modal function's `memory=(request, limit)` puts the request in cgroup v2 `memory.low` and the
limit in `memory.max`. Modal treats memory above the request as lent and may kill a container that
exceeds its request well under the limit, which is why the request rules. So a 4/32 GiB container gets the
1 GiB floor, 16/32 GiB gives 1 GiB and 24/32 GiB gives 2 GiB. The request is read as a positive
`memory.low` on the root of the cgroup tree that the serve sees, below that root's limit and RAM. A
`memory.low` further down is a systemd `MemoryLow=`, which is reclaim protection rather than a request, so
it is ignored. A change of the Modal request is picked up at the next read.

Under such a limit, a second rule also evicts idle workers while the cgroup's free room is under limit/8.
The free room is the limit (or the request, when one is set) less the cgroup's whole working set,
including the viewer and every `sass serve`. The reason for both rules is that in a container physical RAM
is the host's, and the viewer and the serve hold memory that no worker does, so the 8 GiB reserve and the
pressure rule cover what the per-worker sum cannot see.

The owner's own serve keeps the idle inline-SASS worker that a person used most recently past the budget
for 600 s from their last use of it (`serve/worker_pool.py:_held_lane`), so someone who comes back to that
kernel meets a warm worker. It holds only that one worker, and never one bigger than the whole budget.
Each reap judges the hold again. A shed request or the worker-count cap ends it at once, while its
deadline, a lack of room for one more warm worker, the worker outgrowing the budget or going stale end it
at the next reap. The maintenance loop runs that sweep about once a minute, so the held worker usually
outlives its hold by up to about a minute. Once the hold ends, the worker is judged like any other idle
worker. The byte budget and the worker cap retire first the workers a person used longest ago, whatever
agents or warm-ups ran on them since (`serve/worker_pool.py:_person_used`). A person's serve, a public
serve and one behind a gateway hold no worker this way.

### The zygote

The zygote warms once, in roughly 7 to 11 s. A forked worker runs its first op in about 0.06 s and shares
about 700 MB of the zygote's pages copy-on-write. Only fully warmed workers, an artifact's or a project's
lane, are forked, and the dump and light lanes spawn in about 0.2 GB. A worker is spawned the old way
while the zygote warms, after it failed (a failed zygote is replaced at the next sweep), when the serve's
environment differs from the zygote's, and when the serve's `sys.path` holds an entry that the zygote's
lacks, which the serve logs once.

Once warm, the zygote builds the memos that a worker's first ops read (module digests, the code digest,
each arch's static fields and first fill), so its forks inherit them. A full worker spawned cold on any
serve but a person's builds them for its own arch at the end of its background prewarm
(`zygote.warm_worker_memos`). The zygote's own resident size, about 1.3 GB, counts in the worker byte
budget. A worker that outlives its zygote reports no exit code.

## Disassembler bounds

| Knob | Default | What it does | Touch it when |
|---|---|---|---|
| `KSCOPE_NVDISASM_VCAP_MB` / `KSCOPE_NVDISASM_TIMEOUT_S` | min(8192, half the hard memory limit or RAM) MB, and 60 s plus 10 s per MiB of input | Address-space and wall-clock bounds on every nvdisasm pass that CUDA Explorer runs over a cubin (`nvtools.nvdisasm_raw`, the snapshot's `-gi -hex` pass, and `sasspatch`'s oracle pass). Raw instruction words (`inline_sass/rawword.py`) and KernelBox's own listings keep their own defaults, and neither reads a line table. A breach is a named refusal (`DisasmError.bound` is `memory` or `time`), never a silent fallback to `-g`. The wall bound applies even when the op's own budget is longer, because a ktime budget is its GPU dispatch deadline, which can be an hour or more, and a runaway `-gi` pass would otherwise stall the serve for that long. The address-space bound is enforced by the kernel on the child, so it holds even while a cgroup over `memory.high` delays every timer in it. The cap is half of a smaller container's hard limit (`memory.max`, since `memory.high` bounds no address space) or a smaller machine's RAM, at least 256 MB, so nvdisasm meets it before the container's limit (`rsi_core.proc.effective_ram_bytes(soft=False)`). A value you set is used as is. | A serve whose `MemoryHigh` leaves less than 8 GB over its workers needs a smaller cap. |
| `KSCOPE_NVDISASM_REFUSALS` | `$XDG_CACHE_HOME/kernelscope/nvdisasm_refused` | Where a pass that hit one of those bounds is remembered, as one small file per nvdisasm, input, flags and bounds (`nvtools.refused_before`, `nvtools.remember_refusal`). The next worker then skips a pass that would fail the same way, for good after the memory bound and for 10 minutes after the time bound. ktime's source-line mapping reads it, because its `-gi` pass fails on every SASS-patched cubin and each capture would otherwise pay the bound, about 4 s, for no answer. `0` turns it off, which the test run does. | Point it at a scratch directory to start clean. |

## Multi-person serves

These apply to a serve that is shared by several signed-in people, either behind a gateway or under
personal retention.

| Knob | Default | What it does | Touch it when |
|---|---|---|---|
| `KSCOPE_PERSON_OPS` | `2` | On a gateway-fronted serve, extra op slots that only a signed-in person may take, and their waiters go first. A person's own serve keeps one of its slots for the person instead. | `0` puts people back in the same queue as agents. |
| `KSCOPE_PERSON_BUILDS_PER_HOUR` | `60` | Under personal retention, the most builds one signed-in person may start over a rolling hour, counted at the front whatever their outcome (`serve/person_budget.py`). Past it the front answers 429 `person_hour_budget` with the time the next one frees up. The owner is never counted. A value that is not a whole number refuses the serve at its start. | `0` switches the budget off, and a machine with more room may raise it. |
| `KSCOPE_PERSON_GPU_RUNS_PER_HOUR` | `120` | Under personal retention, the most GPU dispatches on the shared GPU that one signed-in person may start over a rolling hour (`serve/person_budget.py`), refused as the builds are. Most GPU ops cost one each, and a preview or a run on the person's own Modal GPU costs none. The charges are meant for a page-only public install. On a personal install that is not page-only, a sweep or a climb try can start more dispatches than it is charged. | `0` switches the budget off. |
| `KSCOPE_PERSON_REQUEST_RATE` | `20,150` | Under personal retention, each signed-in person's requests per second at the front, as `RATE,BURST`: a bucket of BURST requests per person, refilled at RATE per second (`serve/person_rate.py`). Every request of theirs that reaches the front counts, from their page and their agents alike, except the page's scripts, styles and vendor files, and the owner is never counted. A part of an own-GPU run's answer costs one request whatever its size, and any other request costs one more for each MiB of its body. Past the limit the front answers 429 `too_fast` with a `Retry-After`, before it reads the body. A value that is neither `RATE,BURST` nor `0` keeps the default and is logged once. | `0` switches it off. The default is far above normal use, so only a load test that sends one person's requests faster than that needs its own value. |
| `KSCOPE_REQUIRE_PERSON_ISOLATION` | `0` | `1` makes a person's workspace fail closed: the front starts no serve for them unless its filesystem view, its CPU share and memory cap, and a cap on all persons together are all in place. Any value other than `0` or `1` refuses the serve's start. The owner's `GET /api/status` reports `person_isolation` as `required` or `off`. | Set `1` on a studio whose people must be kept apart. |

The escape hatches (`KSCOPE_SPLIT_FIRST`, `KSCOPE_SUPERSEDE`, `KERNELSCOPE_OP_FRESH`,
`SASS_SCHED_FASTLOAD` and the memo switches) exist so that any mechanism can be taken out of an experiment
with one restart. They are not configuration. If a knob must stay off its default to keep a machine
healthy, that is a bug, so file it.

## Test and gate knobs

The test suite and the gates read these, not a running serve.

| Knob | Default | What it does | Touch it when |
|---|---|---|---|
| `CI_VERIFY_JOBS` | `min(4, cpus)` | How many files one stage of the llm.c SASS-identity gate (`studio/kernelscope/scripts/ci_verify.py`, `extra-tests/kernelscope/test_ci_verify_llmc.py`) verifies at once, each in a spawned worker. The report and the verdict match the serial run's, file by file, and `1` is the serial in-process path. | A small machine, or a failure you want to debug in one process. |
| `NVCC_CCBIN` | unset | nvcc's own host-compiler override, not a CUDA Explorer knob. The build memo keys on the compiler it names, or on a `-ccbin` in `NVCC_PREPEND_FLAGS` or `NVCC_APPEND_FLAGS`, else on `gcc` and `g++` as PATH finds them. | Never for CUDA Explorer, because the memo already follows it. |
