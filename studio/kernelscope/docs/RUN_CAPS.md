# Run caps

This page lists the limits a run, a trace and a plan meet in CUDA Explorer, the settings that move them,
and how wide kernels bind through KernelBox's 16-buffer worker layout.

## 1. Pack groups: wide kernels bind through the 16-buffer layout

A launch plan may declare named pack groups and bind several kernel
pointer params into ONE allocated uint8 buffer at **stated** byte
offsets:

```toml
[packs.wires]
bytes = 262144            # int or dim expression

[args]
s_q = { pack = "wires", offset = 0,     fill = { fill = "randn", n = 4096, seed = 1 } }
s_k = { pack = "wires", offset = 65536, fill = { fill = "randn", n = 4096, seed = 2 } }
```

`mcp_exec.build_run_item` emits one `run_cubin@1` output per group and params `{"ptr": "output", "idx": g,
"offset": bytes}`. KernelBox's `launch_plan` resolves the offsets on the host, so the C worker and the wire
protocol need nothing new. Readback slices the members out of the group's bytes on the host. There is no
wall on the number of pointer parameters: a 41-pointer kernel binds through 14 buffers, and only the
cooperative `kernelParams` ABI still caps a kernel at 64 parameters.

The full contract, the refusals and the wire shape are in [LAUNCH_PLAN.md](LAUNCH_PLAN.md), "Pack groups".

## 2. Two-tier per-buffer cap: generated data is bounded by bytes

The 64 Mi-element per-buffer cap applies only to value-carrying buffers (`init: "bytes"`, h5 and plan
arrays), whose bytes must exist on a wire or in a file. Recipe-fill buffers, the patterns a worker
regenerates (`zero`, `lis`, `linspace`, `constant`, `randn`, `randbytes`, the quantized fills such as
`e4m3_randn`, `e2m1_randn` and `q2_randn` with their `*_scales` twins, the `*_uniform` fills, `ue8m0`,
`e5m2`, and the NVFP4, fp8+f32 and AWQ int4 fills of [LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.3), are capped by
bytes instead, at 4 GiB per buffer (`KSCOPE_MAX_GEN_BUF_BYTES`). Recipes expand bit-identically in the plan
evaluator and on the GPU worker. `randbytes` is u8 only, for random byte pools, and each quantized fill has
one storage element and carries its layout parameters on the recipe.

The related settings all fall back to their defaults when a value is bad:

| Env | Default | What |
|---|---|---|
| `KSCOPE_MAX_GEN_BUF_BYTES` | 4 GiB | per recipe-fill buffer |
| `KSCOPE_RUN_MAX_TOTAL_BYTES` | 2 GiB | all-buffers allocation per run |
| `KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY` | unset | that cap for a run on a named KernelBox boundary, as `boundary=bytes` pairs joined by commas (`mybox=17179869184`); every other boundary keeps `KSCOPE_RUN_MAX_TOTAL_BYTES`. The boundary is the one the run goes to (the request's `boundary`, else the serve's default), and the run's, compare's, pair's and sweep's gates and a reply's `limits.max_total_bytes` all read it through `launch/inputs.py:run_total_cap`, so a refusal and `limits.max_total_bytes_from` name the setting that set the cap. Any bad pair (a count that is not a positive int, a repeated or empty boundary) drops the whole setting with one line on stderr, so a typo never raises a cap. A boundary that serves several GPU types (such as `modal`) gives all of them its cap, and a person's own serve names no boundary, so the setting does nothing there. |
| `KSCOPE_PLAN_EVAL_MEM_BYTES` | 8 GiB | plan-eval RLIMIT_AS |
| `KSCOPE_READBACK_TOTAL_BYTES` | 64 MiB, or 8 MiB behind Modal's web front | the result-leg budget: raw readback bytes one dispatch brings back inline over every run (`abi.py:readback_total_bytes`; set, it applies to every KernelBox, held under the cap of one that returns everything inline). The 64 MiB default is held under the cap the KernelBox advertises, and is 32 MiB from one that advertises none ([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md)) |
| `KSCOPE_PLAN_EVAL_TIMEOUT_S` | 30 s | plan-eval wall (clamp 5–600); it also bounds the evaluation a GPU verb runs first for a stale plan, where a timeout refuses the run (`plan_unevaluated`, cause `timeout`; LAUNCH_PLAN.md "Stale evaluations") |
| `KSCOPE_DISPATCH_EXPAND_MAX_BYTES` | 256 MiB | recipe expansion at dispatch WITHOUT an eval-computed sha, per buffer AND summed over the run's buffers (`mcp_exec.seed_preflight`; two 256 MiB `lis` buffers each pass alone, 512 MiB together does not) — over it: refusal, not OOM; the general run path (`build_run_item`) and ktime share it. A fill the worker cannot build from its recipe (a pattern or tuning key it does not advertise, e.g. `fast:mix`) would ship as bytes built here: its refusal names the missing capability, redeploying the worker as the fast route and, when it passes, the plan edit (`fast = false` on those fills, with what the full draw costs to evaluate). Before refusing it probes the boundary once more without wiping the shared cache (`kbox_client._fresh_caps`), only when the cached answer is over 60 s old and at most once a minute per process; no answer keeps the refusal. |
| `KSCOPE_ITEM_BUILD_TIMEOUT_S` | 120 s | the time one `run_cubin_batch` dispatch may spend building its items (validation, seeds, staging, the KernelBox capability probe), nested inside any request budget (`mcp_exec.item_build_timeout_s`). It is checked on every bounded wait and again when each item's build returns, so CPU-bound seed generation that ends past it also refuses. Past it: refusal `item-build-timeout`, nothing executed. When one item of a batch is refused, every other item's refusal carries it: the reason names the run and quotes its error, and `detail.sibling` holds `{index, kernel, reason, code, detail}` |
| `KSCOPE_KTIME_TIMEOUT_MAX_S` | 1800 s | the most one ktime may run. Its budget is the serve's EXEC tier (KernelBox's dispatch deadline plus 120 s: 480 s against a 360 s one, 900 s against Modal's 780 s), or its `total_timeout` when that asks for more, up to this ceiling; an explicit `--op-timeout` still bounds it. Every ktime reply carries `deadline {effective_s, asked_s, max_s, why?}`: what it got from the moment the serve read it (queue included) and why that differs from what it asked . The serve's kill waits 10 s past the deadline, so the worker's own refusal, naming the phase it stopped in, is the answer. Over /mcp a ktime past `wait_s` (default 45 s) answers `{pending, id}` for `run_status` / `run_result` (`serve/run_pending.py`) |
| `KSCOPE_PUBLIC_GPU_CALL_MAX_S` | `20,run=10,perf=15,power=25,sweep=30,ktime=30,ktime_probe=15,hang=10,trace=15,crossval=15` | the most GPU time one press's GPU call may hold on a public serve (`KSCOPE_PUBLIC=1`, a deployment whose GPU its visitors share): a number of seconds for every kind, then named kinds (`lineinfo_split/public_gpu.py`, which lists them: `pair` is pair timing and vs ref, `profile` NCU, and `sass_trace` SASS Trace, both 20 s), each at least 1 s, and never above KernelBox's own deadline (`config.gpu_task_timeout_s`, 120 s while its capabilities are unknown), which it refuses to exceed for a caller who is not its admin; a value of another form keeps the defaults, said once on stderr. It is KernelBox's deadline for the whole call (`gpu_task_timeout_s`, which bounds the start-up, the run and the read-back together), sent with every `run_cubin_batch`, `submit_cubin_batch` and `profile_cubin` call. A run, Perf or Power press is told apart by its items; Warp Timeline's probe mode makes two calls of 15 s. NCU's own watchdog gets 5 s less than the profile's limit, which is also the most its `timeout` may ask. A press cut at its limit is drawn as a note ("Stopped at this server's GPU limit", the limit on hover), never as an error. On such a serve the wrong-chip retry of a plan with an SM map runs once (`smside_ops.on_the_maps_chip`), and a CUDA trace with no kernel named is refused when the source defines more than one. A visitor's own Modal GPU ([OWN_GPU.md](OWN_GPU.md)) and a private serve, a private Modal deployment included, send no such deadline. Not bounded by it: KernelBox's own retries of a failed Modal call |
| `KSCOPE_WORKER_SEED_MIN_BYTES` | 1 MiB (`0`/`off` = off) | a generated fill with no eval-computed sha, at least this big, is BUILT ON THE WORKER from its recipe (`mcp_exec._worker_builds`): the recipe rides with no sha, nothing is expanded or hashed here, and the worker's `seeds` echo must carry the sha of what it wrote (the trust `kbox run` gives the same recipe). Within one batch every run that shares a recipe must echo the same sha, or each is refused (`seed-echo`, `mcp_result._worker_seed_disagreement`): ktime and SASS trace send one args list to the base and every instrumented run, so a worker whose expansion drifts cannot hand them different inputs. The recipe keeps the host-reproducible salt (`fill_salt`), so `kerneltools.seed_patterns` rebuilds the same bytes on any host. Only when the worker advertises the pattern and every tuning key; never under an input transform or for a pack member. Such a fill does not count toward `KSCOPE_DISPATCH_EXPAND_MAX_BYTES`, and the host no longer spends seconds generating a big fill just to hash it |
| `KSCOPE_TRACE_SEED_MAX_BYTES` | 256 MiB (hard max 1 GiB) | seeds the value trace, crossval and `/api/sass_capture` build on the host, summed over a launch's buffers: the fixed table's (one element per launched thread each), and the general ABI binder's pack groups and fills no bytes-free form carries, which `KSCOPE_DISPATCH_EXPAND_MAX_BYTES` caps one by one; over it: `seed_bytes_over_cap` before any seed is built (`trace_inputs.SEED_MAX_BYTES`). The knob is clamped to a 1 GiB ceiling, since building and staging a seed holds several copies of it |
| `KBOX_ONE_OFF_MAX_OUTPUT_BYTES` | 8 GiB | kbox aggregate output budget (set on the boundary process): the most one item's buffers may total. KernelBox's router refuses an item whose literal counts total more at submit, before a GPU container starts. A profile (`--ncu`) keeps KernelBox's own 8 GiB (`KBOX_NCU_MAX_TOTAL_BUFFER_BYTES`). The Modal deploy sets 10 GiB, and a serve's `KSCOPE_RUN_MAX_TOTAL_BYTES` for a boundary should not pass that boundary's value |
| `KBOX_RETURN_INLINE_MAX_BYTES` / `KBOX_TRACE_VOLUME_RETURN_BYTES` | 1 MiB / 16 MiB | the two-tier RETURN cap the crossval SASS dump obeys (payload + `warps x max_slots x 1056 B`): inline under the first, the task-store volume up to the second when the worker offers it, else a refusal naming the size and the knob (`crossval.VtraceCapture`). The CUDA trace's probe returns the same way (1.4 MB raw inline, `mcp_trace._MAX_TRACE_RETURN_BYTES`, the volume cap above); a block trace's table must come back whole, so one over the cap refuses as `too_big` before any launch (`blocktrace.run_block_trace`, `mcp_trace.whole_table_refusal`) |
| `KBOX_MCP_STORAGE_RPM` / `_BURST` | 600 / 100 | the kbox boundary's STORAGE token bucket (stage_blob and fetch_blob), separate from the GPU bucket, so pack-seed chunk bursts do not eat GPU calls |

KernelBox's output-spec literal cap is 1 << 33 elements, and an expression in an output spec cannot
bypass it.

## 3. Symbolic grid cap

A grid's X dim may be `"num_sms"` or `"N*num_sms"`
(docs/LAUNCH_PLAN.md "Symbolic grid"). N is capped at 64
(`gridsym.MAX_MULT`): 64 blocks per SM is a sane amount of work per SM,
and the resolved X stays far under the x-axis grid cap. The resolved
geometry still passes the normal launch caps (`_check_launch_bounds`:
per-axis grid, 1024 threads/block, total-thread ceiling) with real
numbers — the serve refuses a symbolic grid it cannot resolve to a
number, never guesses one.

## 4. Packed launches in ktime and the CUDA trace

Ktime applies the same resolved plan pack groups as ordinary runs, after request input overrides. The final physical allocation includes group gaps and passes the shared allocation cap before instrumentation. A resized member that invalidates a plan group is reported in `pack_note`, including in the saved capture. The runner uses the existing per-parameter unpacking for numeric comparison; no worker ABI change is needed.

The CUDA trace (`/api/trace`, its block scope, and `/api/project_trace`)
binds the same resolved pack groups as a run, so it launches on the same
memory layout as the run. `run.finalize_trace_inputs` lands the plan's
`pack`/`packs` after the request's args and input, in the run's order
(pack, then placement, then the allocation cap); a request's own
`args[i].pack` outranks the plan's binding, and a group a request resize
broke is dropped and reported in `pack_note`. `mcp_trace` checks the
layout with the shared validator, then composes each group as
`mcp_exec.build_run_item` does: one `uint8;n=<bytes>` output, member seeds
at their offsets, member params `{"ptr": "output", "idx": g, "offset":
off}`. The trace's worker buffers are the probe output plus one per
unpacked buffer and one per group, against kernelbox's
`WORKER_MAX_BUFFERS`. A kernel that does not fit is refused by name, and
never reaches the GPU. With the symbol pinned, or on the fixed table (which
packs nothing), the refusal comes before the instrument compile, off the
exact count. The name path knows the exact spec only from the compiled
symbol, so it first counts from the members the layers will pack
(`run._trace_pack_groups`) and refuses before the compile when even that
does not fit. A group that finalization then drops (a request resize broke
it) can only add buffers, so that kernel is refused after the compile, by
the exact count checked before dispatch. The capture's input identity
records each member's `pack` and its own seed sha.

## 5. The per-launch watchdog

Each run item carries `eval_timeout_s`: the worker's per-launch
watchdog, which kills a launch that has not finished
(`WorkerTimeoutError: Kernel execution timed out after N s`). A CUDA
trace sends its `timeout` plus 5 s, at most 60 s; a SASS trace sends
what is left of its budget, at most 60 s; every other run item (run,
ktime) goes through `mcp_exec.cap_eval_timeout`, also at most 60 s.
60 s is the worker's cap (`kernelbox.one_off_run.EVAL_TIMEOUT_MAX_S`).
The MCP server refuses an item above it (`exceeds the per-launch
watchdog cap of 60 s`) rather than clamping it. The watchdog is not the
dispatch deadline (`gpu_task_timeout_s`, 120 s by default) and has
nothing to do with the queue.

An operator can raise the 60 s to at most 120 s for their own work (see "An operator's raised
limits", §6). KernelBox then takes up to that for a caller above the person tier, and the
serve that works for the install's owner lets the `timeout` of a run or a bench go up to it
when the selected KernelBox says it takes it. Every other ask (ktime, SASS trace, the CUDA
trace, the inline-SASS checks, a CompileIQ export) is clamped to 60 s.

The boundary can lower it. kbox_mcp clamps the watchdog of an agent (an
llm-class caller on its priority scheduler) to 2 s by default, so a
hung fuzz kernel cannot hold a shared GPU as long as its client asked.
It reports the clamp in the batch envelope (`eval_timeout_cap_s`,
`eval_timeout_capped_items`), and `kbox_client` copies both keys into
each result's `_envelope`. The refusal hint then names the clamp: a
larger `timeout` cannot lift it, so run a smaller launch, or run as a
person.

## 6. An operator's raised limits

The operator of a self-host install can raise two limits for the owner's own work:
the all-buffers cap of a run and the 60 s ceiling of a run's `timeout`. Each default is the
ordinary limit, a value under the
default changes nothing, and no person ever gets a raised limit. The owner sets them in
`install.json`, and the supervisor turns them into
settings of its KernelBox and of the owner's serve. The serve's two are:

| Env | Default | What |
|---|---|---|
| `KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES` | unset | the all-buffers allocation cap of a run in the serve that works for an install's owner, when it is above `KSCOPE_RUN_MAX_TOTAL_BYTES`. A boundary's own cap (`KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY`) still comes first. The refusal and a dry run's `limits.max_total_bytes_from` name the setting. KernelBox must take as much for the serve's token (`KBOX_MCP_MAX_OUTPUT_BYTES`), which the supervisor sets with it. Its process-wide aggregate (`KBOX_ONE_OFF_MAX_OUTPUT_BYTES`, 8 GiB) is not raised |
| `KSCOPE_OPERATOR_RUN_TIMEOUT_MAX_S` | 60 s | the most seconds the per-launch `timeout` of a run or a bench may be in that serve, from 60 to 120. It holds only towards a KernelBox that names as much to the serve (`capabilities.eval_timeout_max_s`, from `KBOX_MCP_EVAL_TIMEOUT_MAX_S`, which the supervisor sets with it), and the smaller of the two is the ceiling (`mcp_exec.run_watchdog_cap_s`). Another boundary keeps 60 s. The submission timeout (`KBOX_MCP_SUBMISSION_TIMEOUT_S`, 120 s) still bounds the watchdog, and the dispatch deadline (`gpu_task_timeout_s`, 120 s) the whole dispatch, so a launch that needs nearly 120 s ends at that deadline as a failed dispatch, not at its watchdog |

Neither name is marked `personal`, so neither crosses into a person's serve
, and `sasspatch.operator_limits_apply` refuses both in a person's
backend and in a public serve (`KSCOPE_PUBLIC=1`) whatever their environment holds. A bad value
keeps the default and says so once on stderr.

KernelBox's side is two of its own settings ([ENV_VARS.md](../../kernelbox/ENV_VARS.md)), and it
holds its person tier to the ordinary values whatever they are:

- `KBOX_MCP_EVAL_TIMEOUT_MAX_S` raises the 60 s ceiling of `eval_timeout_s` to at most 120 s
  for a caller above the person tier. The refusal names the ceiling the caller has.
- `KBOX_MCP_MAX_OUTPUT_BYTES` raises the most one item's outputs may total, above the
  process's `KBOX_ONE_OFF_MAX_OUTPUT_BYTES` (8 GiB), for a caller above the person tier. The
  router writes the raised cap into that caller's item (`max_output_bytes`, a key no caller may
  send), and the worker checks the sizes it resolves against it. A person's item carries none,
  so the worker holds it to the process's cap, a count it works out from the plan's vars
  included.

Neither is in `MODAL_IMAGE_ENV`, and neither reaches a caller where the GPU is Modal's, so a
Modal deploy keeps the defaults.

`server_status` shows a caller what is raised for it as `capabilities.eval_timeout_max_s` and
`capabilities.max_output_bytes`. Each key is absent where nothing is raised for the caller.

The readback of a buffer is not among these limits, because it needs none. An inline return
that names no `max_bytes` brings back 16 MiB, and one that names it gets that much, up to the
item's 80 MiB inline total (`max_return_total_bytes` in `server_status`).

A large fill that is not a recipe is not among these limits. A buffer that carries values ships
as literal data, 64 Mi elements at most, and the serve draws `rand`, `perm` and `ones` on the
host, so a large random input is a recipe fill such as `randn`.

## 7. Launch geometry caps

| Bound | Cap |
|---|---|
| total threads | 2³⁰ (1,073,741,824) |
| grid x | 2³¹-1 blocks (the CUDA u32 bound) |
| grid y, z | 65535 blocks (the device limit) |

The total-thread number is a guard against runaway geometry, not a device limit, so it sits where a
mistyped grid still trips it while an ordinary launch such as `grid=[80000,1,1] block=[1024,1,1]` passes.
The x cap matches KernelBox's own launch check (`launch_plan._MAX_DIM = 2**31-1`), so a big x is refused
nowhere.

One helper writes the refusal for all three gates:
`sasspatch.grid_over_axis_cap`, used by `run_cubin`, the serve request
gate (`serve/validate.py::_check_launch_bounds`), and jitter accept
(`inline_sass/accept.py::_geometry_legal`). y and z keep 65535 because
the hardware does. The plan contract (`plan_eval._check_launch_caps`)
uses the same helpers, `grid_over_axis_cap`, `block_over_cap`,
`threads_over_cap` and `shmem_over_cap`, so a plan that evaluates green is
not refused at the run for its geometry or its dynamic shared memory.

`shmem_over_cap` is the one dynamic shared-memory sentence: `run_cubin`,
the sassrun, profile, ktime and sass-trace request gates, a plan's smem on
the trace verb, project trace and the plan contract all use it. Its bound
is 233472 bytes, the opt-in ceiling the worker asks for.

Below that ceiling each GPU has its own per-block maximum (static plus
dynamic, opted in): `ktime/model.py:SMEM_PER_CTA_MAX` less the 1 KiB the
driver keeps per block from sm_80 on (`smem_per_block_max`; sm_89 and
sm_120a 101376, sm_90a to sm_103a 232448). When the target GPU's arch is
known before the GPU (the catalog cache or the in-tree catalog), the run's
prepare (preview, dry run, run, export) and the trace preview refuse a block
over it with `code: "smem_over_arch_limit"` (`sasspatch.shmem_over_arch_cap`),
counting the kernel's static bytes where its `.nv.shared.<fn>` section's
meaning is measured (sm_89; sm_90a and up hold the system KiB too). An arch the table lacks refuses
nothing, because the GPU decides. The plan contract runs before any GPU is chosen and keeps the ceiling only.

## 8. Known limits

- **`/api/profile` runs unpacked.** It ignores the plan's pack layout,
  so a >16-pointer kernel still cannot profile. Same seam as the run and
  trace paths (`plan_wire["pack"]`).
- **Worker-side expected compare on packed members is refused**
  (they are judged on the host instead, as bf16 outputs are). Per-member
  worker compare would need a worker change.
- **Real weights on the run surface.** `put_artifact {h5, dataset, elem?}` (`serve/put_artifact.py`)
  stages one dataset once as an artifact, in 256 MiB shards with a manifest, and a run's
  `input.per_buffer {<buffer>: {artifact: <handle>}}` binds it on the worker with no byte of it on this
  host. KernelBox evicts an artifact whole: past its client's 1 GiB of artifacts, 72 h after its last use
  (a run that binds it renews it), or under the store's 2 GiB limit, which takes the store's least recently
  used blobs whichever client's they are, but never while a queued or running job names it. It is off the
  default MCP menu, so list it with `/mcp?profile=all` or call it by name. A weight past 1 GiB, a page
  control for it, and a trace, profile, input transform or packed buffer bound to an artifact (each refuses
  it by name) are not supported.
- **Pack-group seeds ship as literal bytes** (staged ≥ 4 KiB), never
  as recipes; group size is bounded by the value-carrying tier
  (64 MiB), which is plenty for scale/wire packs. An all-recipe
  group format would lift that if ever needed.
- **Unpacked big recipes dispatch without their bytes only with an eval-computed `fill_digest`** (a python
  plan's `run()` materializes in plan evaluation). A declarative plan that never materializes has no sha,
  so its recipes over 256 MiB refuse at dispatch. The ways out are the setting above or a python plan,
  because expanding multi-GiB pools at dispatch time would run the serve out of memory.
