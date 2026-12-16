"""Generalized raw-cubin / plan execution — the ``run_cubin`` GPU-side half.

This is the execution contract KernelScope's MCP boundary runs on: arbitrary
pre-built cubins (or NVRTC source) + the ONE declarative launch-plan shape +
spec-driven inputs + seedable/readable output buffers, with optional expected
outputs (tolerance compare on the worker) and optional benchmarking. Unlike
``one_off_eval`` it needs no registered task and no reference kernel, and it
RETURNS OUTPUT BYTES (zlib+b64, per-output caps) so callers can attach real
results to their own provenance/analysis (KernelScope's H5 explorer does ULP
and histogram work host-side on these bytes).

Like ``one_off_eval`` this module accepts only JSON payloads — it never
imports or executes user Python. Seeded in/out buffers reuse the exact model
kernelscope's kbox_runner proved: every seedable buffer is a kernelbox OUTPUT,
pre-written through the session's VMM views, read back through the normal
``run_steps`` return. The plan's default clear before step 0 keeps a seed:
with any output seeded (any seed but ``{"fill": "zeros"}`` or the ``"zero"``
pattern without ``nonfinite`` edits), step 0 that does not name
``clear_outputs`` does not clear, and the
outputs with no seed still start every run at zero. An explicit ``"clear_outputs": true`` zeroes every
output, seeds too, and the result's ``warnings`` say so.

Which GPU, and the wait for it (MCP run tools): an omitted ``gpu_type``
runs on the server's default GPU (gpu_catalog's ``default_gpu_type``), not
the one a cubin was built for. A result's ``gpu.device_name`` and
``gpu.sm_arch`` name the GPU that ran; ``gpu.gpu_type_requested`` is there
only when the call named one. ``gpu.note`` says when that board is not the
one the catalog names for the asked type ("H100" is always an H100 board
and "H200" an H200). On Modal a GPU type with no machine up first waits for one: often
seconds, a cold B200 3-5 minutes. The server waits up
to server_status ``config.placement_s`` (default 300 s) for it on top of the
run's budget, so the wait is not charged to the run; Modal bills the GPU
while its machine is up. For a call that may start cold, submit_cubin_batch
returns at once and batch_status shows the wait.

Payload (``run_cubin@1``)::

    {
      "cubins_b64": [b64, ...] | "kernel_source": str|[str],
      "func_names": [str, ...],           # required with cubins; with
                                          #   kernel_source one per source,
                                          #   or 1..16 distinct kernels of
                                          #   ONE source: compiled once, one
                                          #   slot per name ('kernel': i is
                                          #   func_names[i]). A kernel that
                                          #   is not extern "C" (a template,
                                          #   or in a namespace) is named by
                                          #   its mangled symbol (_Z...); a
                                          #   template is in the cubin only
                                          #   once instantiated (template
                                          #   __global__ void k<128, 8>(..);).
                                          #   A kernel_source name the
                                          #   build lacks is refused with
                                          #   its mangled entries and their
                                          #   C++ names
      "defines": {...}?, "kernel_scratch_mib": int?,
      "math": "fast"|"ieee"?,             # kernel_source only: absent or
                                          #   "fast" compiles with
                                          #   --use_fast_math (the default),
                                          #   "ieee" without; result "math"
                                          #   names the build's
      "plan": {"steps": [...]},           # launch_plan shape, validated;
                                          #   step 0's default clear keeps
                                          #   seeded outputs' seeds (see
                                          #   above; kbox_help('plan'))
      "cooperative": bool = false,        # item-level default for every plan
                                          #   step that does not set its own
                                          #   "cooperative" — the single-launch
                                          #   form. Cooperative launches go
                                          #   through cuLaunchKernelEx +
                                          #   CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
                                          #   which is what makes
                                          #   this_grid().sync() a real grid
                                          #   barrier. Size the grid from the
                                          #   `num_sms` plan expression; a grid
                                          #   too large to co-reside fails with
                                          #   CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE
      "exec_side": 0|1|"any"?,            # the worker runs on that locality
      "exec_supplemental": bool?,         #   domain's SMs only (a green
      "exec_sm_count": int?,              #   context on one B200/B300 die:
      "exec_coschedule": int?,            #   70 SMs on a B200, %smid stays
                                          #   physical, plan num_sms = the
                                          #   count the split grants).
                                          #   exec_supplemental adds the
                                          #   domain's supplemental SMs and
                                          #   "any" takes every domain's
                                          #   guaranteed SMs (driver API 13050);
                                          #   exec_sm_count asks for fewer SMs,
                                          #   exec_coschedule sets the split's
                                          #   coscheduledSmCount. Echo: result
                                          #   "exec_side". kbox_help(
                                          #   'exec_side')
      "share_identical_cubins": bool = false,  # trusted batch groups only:
                                          #   reuse an entry an earlier item
                                          #   of the group loaded when the
                                          #   bytes are identical (same
                                          #   module + same arena pages)
                                          #   instead of starting a new
                                          #   session — see _partition_batch
      "own_session": bool?,               # true: run this item in a session of
                                          #   its own, never in a grouped one, so
                                          #   it shares no CUDA context with
                                          #   another item (local memory and
                                          #   registers outlive a launch). Absent:
                                          #   an item in a compare (it names a
                                          #   reference or is named) does so too
                                          #   unless the box proves it carries
                                          #   nothing. false: the caller vouches
                                          #   that a compare may share
      "launch_attrs": {...}?,             # launch attributes every launch of
                                          #   the item carries, set by the worker
                                          #   and reset after it (one GPU):
                                          #   "preferred_cluster": [x, y, z]
                                          #   (sm_100+; a multiple of the
                                          #   launch's cluster in x and y, the
                                          #   same z), "cluster_policy":
                                          #   "default"|"spread"|"load_balancing",
                                          #   "portable_cluster_size": "default"|
                                          #   "require_portable"|"allow_non_portable"
                                          #   (the three act on a clustered
                                          #   launch only), "l2_window": {buffer:
                                          #   {output|input: j}, offset?, bytes?
                                          #   (default the rest of the buffer,
                                          #   capped at the GPU's window maximum),
                                          #   max_bytes? (without bytes: stop
                                          #   there, still capped; a pack member),
                                          #   hit_ratio 0..1 = 1, hit_prop =
                                          #   "persisting", miss_prop =
                                          #   "streaming" (or "normal", never
                                          #   persisting)} and "l2_persist_bytes":
                                          #   the persisting L2 set-aside (capped
                                          #   at the GPU's maximum; MIG refuses
                                          #   it; exec_side refuses the two L2
                                          #   keys), "smem_carveout": -1..100 or
                                          #   "default"|"max_l1"|"max_shared"
                                          #   (the preferred shared-memory
                                          #   carveout, a preference the driver
                                          #   may override; -1 sets nothing).
                                          #   Echo: result "launch_attrs"
      "n": int = 1,                       # spec-string n context
      "inputs": [one_off input spec, ...]?,   # + encoding "zlib+b64" for raw;
                                          #   distribution "file" reads exact
                                          #   bytes GPU-side from the
                                          #   task-store volume ("path":
                                          #   "staging/<name>", staged via
                                          #   `modal volume put
                                          #   kbox-task-store <local>
                                          #   staging/<name>`) — for payloads
                                          #   far beyond the inline caps
      "outputs": [
        {"spec": "float32;n=4096",
         "seed":     {"data_b64": str, "encoding": "b64"|"zlib+b64"}
                   | {"fill": "zeros"}
                   | {"pattern": str, "elem"?: str, "seed"?, "salt"?,
                      "value"?, "digest"?|"sha256"?}  # seed_patterns;
                                                  # elem "f32" or the spec
                                                  # spelling "float32";
                                                  # absent: the spec's
                                                  # dtype (refused when
                                                  # the spec has none); a
                                                  # named elem wins
                   | {"file": "staging/<name>", "sha256"?}   # task-store
                                                  # volume (stage_blob)
                   | {"fill": "page_side",
                      "buffer": {"output": j} | {"input": j}}
                      # uint8, n = pageside.table_len(the target's bytes):
                      # the L2 side of each 2 MiB page of buffer j, measured
                      # on THIS run's memory before the first launch
                   | {"fill": "side_hash"}       # uint32;n=1: the in-page
                                                  # bits whose XOR parity
                                                  # flips the side. Result
                                                  # "page_side" block;
                                                  # kbox_help('page_side')
                   | {"fill": "sm_side", "method"?: "register"|"race"}
                   | {"fill": "sm_supplemental"}?,  # uint8;n=256 maps
                                                  # by %smid (run_cubin.seeds)
         "return":   {"mode": "inline"|"full"|"volume"|"head"|"none",
                      "max_bytes": int?,       # the prefix to return; default
                                               # the whole buffer up to 256 MiB
                                               # for volume, 16 MiB otherwise
                      "hash": bool?,           # default true; false copies
                                               # only max_bytes, skips full hash
                                               # (mode none skips D2H entirely)
                      "layout": "flat"|"count_prefixed",
                      "header_bytes": int?, "record_bytes": int?,
                      "offset": int?}?,        # bytes: a slice, not the
                      # prefix (return_offset/end; kbox_help('traps'))
                      # NO "return" at all: inline when the buffer is at
                      # most 64 KiB, else CAPPED — entry {encoding:
                      # "capped", nbytes, sha256 (of the whole buffer),
                      # head (base64 of the first 256 bytes), head_dtype,
                      # head_values (the first 16 elements as numbers),
                      # capped (how to get all of it)}; the bytes are NOT
                      # under "data". "full" (= "inline") returns the whole
                      # buffer up to max_bytes (16 MiB), the old default.
                      # "volume": the bytes go to the task-store volume
                      # (returns/blob-<sha256>.bin; entry {encoding:
                      # "volume", file, sha256 (of the blob), returned_bytes})
                      # and the client pages them with the MCP fetch_blob
                      # tool — nothing large rides the GPU->server result
                      # leg. With no max_bytes it carries the whole buffer
                      # up to the 256 MiB blob cap, and a flat buffer past
                      # the cap is REFUSED before the launch (name max_bytes
                      # to take a prefix). "head": the first head_bytes
                      # (default 64, at most 4096) ride inline AND the
                      # bytes up to max_bytes go to the volume for fetch_blob
                      # (entry "full": {file, sha256, nbytes}), only when
                      # the bytes kept after max_bytes are longer than
                      # head_bytes; a prefix alone is
                      # "inline" with max_bytes, which writes no blob. Any
                      # entry whose returned or fetchable bytes stop short
                      # of the content (flat:
                      # nbytes; count_prefixed: header + count records) has
                      # "truncated": true and "full_sha256" (the whole
                      # buffer's digest, absent with hash=false). An
                      # inline entry (encoding "zlib+b64") that carries the
                      # WHOLE buffer and has at most 128 elements also has
                      # "values": the elements as JSON numbers in the
                      # declared type (ints as ints, a "uint32" output
                      # unsigned; a float as the shortest decimal that
                      # reads back to the same value; NaN/Inf as
                      # "nan"/"inf"/"-inf"), when values plus data fit
                      # 3 KiB: any 4-byte or narrower type does at 128
                      # elements, a long f64/i64 output may not and then
                      # has no "values". "data" is unchanged.
         "expected": {"data_b64": str, "encoding": ..., "atol": float?,
                      "rtol": float?}
                   | {"file": "staging/<name>", "sha256"?, "atol"?, "rtol"?}
                   | {"pattern": ..., "elem"?: ..., "atol"?, "rtol"?}?,
         "role": "output" | "input" | "probe" = "output"},
                      # "probe": values change every launch (timestamps);
                      # returned, never verified, no expected; out of the
                      # bench check (verify.ignored_probes) and repeat.
                      # "input": the plan only READS this buffer. It is
                      # seeded, laid out and returned exactly as an output
                      # (same bytes, same arena place), but
                      # benchmark.l2_note does not count it as written
                      # (its footprint cases still count it: the kernel
                      # reads it). A seeded role "input" buffer whose
                      # bytes the first launch changed is named in the
                      # result "warnings" ("outputs[i] has role input but
                      # the kernel wrote it"); the benchmark puts back
                      # every seeded buffer the first launch changed,
                      # whatever its role. Any other value is refused.
        ...],
      "eval_timeout_s": float?,           # per-launch watchdog (<= 60)
      "eval_timeout_max_s": float?,       # the MCP boundary's alone: an operator's raised
                                          #   ceiling for eval_timeout_s (<= 120, _run_gpu's
                                          #   eval_timeout_max_s)
      "max_output_bytes": int?,           # the MCP boundary's alone: an operator's raised cap
                                          #   on the outputs' total (_run_buffers's
                                          #   output_bytes_cap)
      "l2_start": "full-clean" | "full-dirty" | "warm" | "none"?,
                                          # the L2 state the FIRST launch (the
                                          #   one whose outputs come back)
                                          #   starts from: memset scratch then
                                          #   a read sweep (full-clean; a step 0
                                          #   that clears its outputs clears
                                          #   them before the sweep), the
                                          #   sweep then memset (full-dirty), or the
                                          #   kernel's own previous run (warm:
                                          #   the full-clean prep, the plan
                                          #   once, the inputs copied in again,
                                          #   the outputs back to zeros or
                                          #   seeds, then the launch; module
                                          #   state the plan does not name and
                                          #   worker scratch are not restored,
                                          #   so warm refuses a scratch plan
                                          #   and repeat). Absent: no
                                          #   preparation, as before. Result
                                          #   echo "l2_start" (the state).
                                          #   kbox_help("l2_start")
      "warm_steps": [plan step, ...]?,    # with l2_start warm: what the warm
                                          #   launch runs instead of the plan
                                          #   (kernels by index into this
                                          #   item's cubins; the plan's vars
                                          #   and cooperative apply; no
                                          #   background or scratch step).
                                          #   ktime and the traces warm with
                                          #   the uninstrumented kernel this
                                          #   way. Result echo "l2_warm":
                                          #   "steps", or "plan" without them
      "salvage": {"outputs": [int] | "all" = "all",
                  "snapshots": int = 2,   # 0..8 live reads before the kill
                  "interval_s": float = 0.25}?,
                                          # a HANG: when a launch runs past
                                          #   eval_timeout_s the error envelope
                                          #   carries "salvage" = {kind:
                                          #   run_cubin_salvage@1, trigger,
                                          #   timeout_s, outputs, snapshots:
                                          #   [{phase: "live" | "after_kill",
                                          #   t_s, outputs: [{index, ...one
                                          #   result.outputs entry}]}]}: the
                                          #   named outputs read while the
                                          #   kernel still ran, then after the
                                          #   worker was killed. The parent owns
                                          #   the arenas, so both reads see what
                                          #   the kernel wrote. kbox_help("salvage")
      "coredump": true | {"memory": bool = false, "keep_file": bool = false}?,
                                          # a DEVICE EXCEPTION, after the
                                          #   sanitizer did not explain it: a
                                          #   fresh worker whose driver writes
                                          #   a GPU core, read by cuda-gdb; the
                                          #   result (or error envelope) carries
                                          #   "coredump" = {captured, exception,
                                          #   kernel, function, pc, pc_offset,
                                          #   sass, address, coordinates,
                                          #   summary, kept, why, ...}.
                                          #   memory: global/shared/
                                          #   local memory in the core;
                                          #   keep_file: the raw core for
                                          #   fetch_blob (<= 256 MiB). Not with
                                          #   sanitizer or benchmark.
                                          #   kbox_help("coredump")
      "repeat": {"runs": int <= 10000,    # re-run the plan runs-1 more times
                 "outputs": [int]?,       #   from the SAME buffers (before
                                          #   every run EVERY output is copied
                                          #   back to its seeded or zero bytes
                                          #   from a device snapshot, the
                                          #   inputs are copied in again; cost:
                                          #   the output bytes per run, device
                                          #   to device; the L2 and unnamed
                                          #   module state are not reset) and
                                          #   report whether the
                                          #   judged outputs stay byte-identical
                                          #   to the first run: a schedule race
                                          #   shows as a differing run. Needs
                                          #   zero-copy output dtypes. Result
                                          #   key "repeat" (see _repeat_runs).
                 "reference": {"item": int,
                               "atol": float?, "rtol": float?, "judge": bool?}?,
                                          # an EARLIER item of the same batch
                                          #   call: every run (the first one
                                          #   too) is compared on the GPU with
                                          #   that item's first-run bytes;
                                          #   wrong_runs / wrong_words /
                                          #   first_wrong_run / wrong come back
                                          #   and a wrong run makes ok false.
                                          #   The original build is item A
                                          #   (runs: 2 = its determinism
                                          #   check), each patched build is a
                                          #   later item naming A. Only the
                                          #   judged outputs are compared,
                                          #   by index: item A must have
                                          #   each of them (the counts may
                                          #   differ).
                                          #   atol / rtol (finite, >= 0; the
                                          #   other one defaults to 0): judge
                                          #   float outputs within tolerance
                                          #   instead of byte for byte. The
                                          #   reference item's output must
                                          #   have the same element type
                                          #   (int32 against float32, or
                                          #   bfloat16 against float16, is
                                          #   refused). Values are compared
                                          #   in float64. An element passes
                                          #   when its bytes equal the
                                          #   reference's, or both are finite
                                          #   and |got - ref| <= atol + rtol *
                                          #   |ref|. NaN
                                          #   equals NaN only when the bytes
                                          #   are equal; +0 equals -0; inf
                                          #   equals only the same inf, and
                                          #   a NaN or inf against
                                          #   anything else fails at any
                                          #   tolerance. float64 only: two
                                          #   finite numbers whose difference
                                          #   overflows (-1e308 against
                                          #   1e308) fail at any tolerance
                                          #   unless the bytes are equal. Result
                                          #   repeat.tolerance = {atol, rtol,
                                          #   ok, n_bad (most bad elements in
                                          #   one run), bad_runs, max_abs,
                                          #   max_rel (finite pairs; rel to
                                          #   |ref|, a difference from a
                                          #   zero ref is inf, capped at
                                          #   1.8e308),
                                          #   first_bad_run}, per judged
                                          #   output; wrong (so ok) and
                                          #   first_wrong_run follow it,
                                          #   while wrong_runs / wrong_words
                                          #   / first_run_wrong_words /
                                          #   wrong_words_runs still count
                                          #   differing bytes. An integer
                                          #   judged output is refused.
                                          #   Without atol / rtol the compare
                                          #   is byte for byte, as before.
                                          #   judge false: stats only, not
                                          #   judged (kbox_help('repeat')).
                 "digests": bool?},       # opt-in: per judged output the
                                          #   sha256 prefix of every run and
                                          #   wrong_words_runs (per run).
                                          #   Result: runs (what RAN), judged,
                                          #   unstable_runs / unstable_words /
                                          #   first_unstable_run / stable, and
                                          #   with a reference wrong_runs /
                                          #   wrong_words / first_run_wrong_
                                          #   words / first_wrong_run / wrong;
                                          #   globals {name: sha256, ...}.
                                          #   A client must refuse a result
                                          #   without "repeat".
      "background_stop": {"output": int}?,# after every launch of the plan
                                          #   (first run and repeats) fill this
                                          #   output with 0x01 bytes and join
                                          #   the worker's streams: the stop
                                          #   flag a "background": true plan
                                          #   step (a co-resident noise kernel
                                          #   on the second stream) polls.
                                          #   Plan steps also take "globals"
                                          #   (launch_plan: zero / write /
                                          #   read a module __device__ symbol
                                          #   per launch; reads join the
                                          #   repeat verdict under
                                          #   repeat.globals).
      "benchmark": {"benchtime": float = 1.0, "wall_time": bool = false,
                    "l2_start": "full-clean" | "full-dirty" | "warm" | "none",
                    "l2_mode": "read" | "none" | "memset" | "memset_read",
                    "launches": int 1..1024 | "auto" = 1,
                    "launch_window_us": float 10..100000 = 200,
                    "verify": bool = true, "samples": bool = false,
                    "power": true|false|"raw" = true,
                    "refresh_inputs": bool = false,
                    "verify_sample": {"seed": "<hex>"},
                    "verify_last_launch": bool = false,
                    "readback_last_launch": bool = false,
                    "poison_outputs": {"outputs": [int, ...]},
                    "inputs_unchanged": {"outputs": [int, ...]},
                    "span": {"output": int, "ctas": int?},
                    "pre_steps": [plan step, ...],
                    "phased": true | {"pre_ms", "idle_ms", "measure_ms",
                                      "interval_ms", "post_ms": int}}?,
                                          # refresh_inputs: capped by the
                                          # server's KBOX_BENCH_REFRESH_MAX_MIB
                                          # setting on the server.
                                          # verify_sample (needs
                                          # refresh_inputs; capability
                                          # run_cubin_bench_verify_sample):
                                          # timed samples picked from the
                                          # seed (32..128 hex) are checked
                                          # as the check launch is, right
                                          # after their end event (sample
                                          # i with p = min(1, 8/(i+1)));
                                          # echo benchmark.verify.sample
                                          # {index, checked (a count),
                                          # samples, ok, seed_sha256}
                                          # (never the seed).
                                          # poison_outputs /
                                          # inputs_unchanged (need
                                          # refresh_inputs; capability
                                          # run_cubin_bench_poison): the
                                          # named outputs filled with
                                          # bytes 1..255 drawn per fill
                                          # after every reset; the named
                                          # seeded buffers compared with
                                          # their seed after the first,
                                          # each checked and the check
                                          # launch. Echo
                                          # benchmark.poison_outputs,
                                          # verify.poison,
                                          # verify.inputs_unchanged.
                                          # verify_last_launch (capability
                                          # run_cubin_bench_verify_last_launch;
                                          # needs verify): the outputs the
                                          # last timed launch left, before
                                          # the check launch, are judged as
                                          # the check launch's are (probes
                                          # skipped); a difference withholds
                                          # the timings. Echo
                                          # benchmark.verify.last_launch
                                          # {ok, sample, launch_in_sample,
                                          # outputs}.
                                          # readback_last_launch (capability
                                          # run_cubin_bench_readback_last_launch):
                                          # the item returns (and judges
                                          # against expected) the outputs
                                          # the last timed launch left, not
                                          # the first launch's; refused with
                                          # repeat, numscope,
                                          # per_gpu_readback or an output
                                          # reference. Echo
                                          # benchmark.readback_last_launch
                                          # {sample, launch_in_sample}.
                                          # span (capability
                                          # run_cubin_bench_span): the
                                          # kernel's own time, earliest
                                          # CTA entry to last CTA exit,
                                          # from the stamps each CTA
                                          # writes into the probe output
                                          # span.output (spec int64):
                                          # 4 x 64-bit words
                                          # per CTA at 4 * (linear block
                                          # index), %globaltimer at entry
                                          # and at exit, %smid, unused.
                                          # Zeroed before and read after
                                          # every timed sample, outside
                                          # the timing; ctas defaults to
                                          # the grid of the one step
                                          # besides a phase dither. Needs
                                          # launches 1 ("auto" picks 1);
                                          # refused with phased. Echo
                                          # benchmark.span {output, ctas,
                                          # median_us, cv, ... as the
                                          # block's own stats,
                                          # entry_spread_us, tick_ns,
                                          # last_sample_smid} or
                                          # {withheld: why}.
                                          # pre_steps (capability
                                          # run_cubin_bench_pre_steps): plan
                                          # steps (kernels by index into the
                                          # item's cubins, params into its
                                          # outputs) queued after each timed
                                          # sample's L2 prep and warm launch,
                                          # right before its start event, the
                                          # check launch's too, outside the
                                          # timing: another kernel on the same
                                          # grid, a prefetch, a spin; the
                                          # first launch runs without. No
                                          # background, scratch or clear;
                                          # a plan whose first step clears
                                          # and launches > 1 ("auto" picks
                                          # 1) refuse; refused with phased.
                                          # The per-sample reset and the
                                          # check do not undo their writes.
                                          # Echo
                                          # benchmark.pre_steps {steps, when,
                                          # launches: how often they ran,
                                          # timed: before timed samples
                                          # and the check launch}.
                                          # launches: launches per timed
                                          # sample, back to back between one
                                          # event pair; every stat is per
                                          # launch. Outputs near the L2
                                          # size: one launch can stop the
                                          # timer with part of its writes
                                          # still in L2, so its bandwidth
                                          # reads high; N >= 2 on buffers
                                          # larger than the L2 makes each
                                          # launch pay for the writes
                                          # before it ("auto" gives 1 for a
                                          # kernel longer than
                                          # launch_window_us; a one-launch
                                          # result whose written buffers
                                          # (role "output") pass half
                                          # the L2 says so in
                                          # benchmark.l2_note). The same
                                          # note says "not a DRAM figure"
                                          # when the inputs plus outputs
                                          # per launch beat the DRAM peak,
                                          # or when chained launches
                                          # re-read a footprint (every
                                          # buffer the kernel can reach)
                                          # that fits the L2.
                                          # One launch per pair is
                                          # timed on the GPU's completion
                                          # tick (~2.05 us on an RTX PRO
                                          # 6000). auto: N so a sample spans
                                          # launch_window_us. Launches 2..N
                                          # start from the L2 and outputs the
                                          # one before left: under full-clean
                                          # or full-dirty only launch 1 starts
                                          # from the prepared L2 (a chained
                                          # full-clean time of a kernel whose
                                          # data fits L2 is a warm time;
                                          # kbox_help('l2_start')). verify: after
                                          # the timed samples, one more timed
                                          # launch from the item's start
                                          # state (inputs restored, outputs
                                          # re-seeded); an output that
                                          # fails `expected` (tolerance), or
                                          # that it left at its start state
                                          # (skipped work), withholds the
                                          # timings and ok is false
                                          # (benchmark.verify says why); one
                                          # written but unlike the first
                                          # launch's changes run to run: the
                                          # timings stand, verify.warning
                                          # says so. Where the timed launches
                                          # kept the outputs the launch
                                          # before left (a chain, or a plan
                                          # that does not clear), a launch
                                          # from that state must rewrite
                                          # sampled elements put back to
                                          # their start (verify.rewrite);
                                          # an in-place output (two
                                          # launches change it) is put back
                                          # whole and must match the first
                                          # launch (rewrite.read_write).
                                          # A plan that does not clear its
                                          # outputs still starts every
                                          # warmup launch and timed sample
                                          # from the item's start state for
                                          # the seeded outputs it writes
                                          # (their seed again) and, when a
                                          # seed turned step 0's default
                                          # clear off, for the unseeded
                                          # ones (zeros); launches 2..N of
                                          # a chain cannot: on a seed the
                                          # plan writes, "auto" picks 1 and
                                          # an N > 1 keeps its timings
                                          # unchecked (verify.ok null,
                                          # verify.unchecked and
                                          # benchmark.seed_note say why).
                                          # The result's benchmark
                                          # echoes launches_per_sample,
                                          # timer, verify, sm_clock_mhz.
                                          # samples: benchmark.samples =
                                          # {unit ns, per launch, order
                                          # launch, count, total, stride,
                                          # encoding zlib+b64, dtype <i4,
                                          # data}: each timed sample's time
                                          # / launches, in launch order, at
                                          # most 8192 (samples[0::stride]);
                                          # none when withheld; {error} if a
                                          # launch took >= 2^31 ns (int32).
                                          # the state every timed launch starts
                                          # from, default full-clean (l2_mode
                                          # memset_read: memset scratch, then
                                          # read a buffer no kernel sees);
                                          # warm = the plan once, untimed, right
                                          # before each timed launch (not with
                                          # a scratch plan). One of the two
                                          # keys; preparation is outside
                                          # events. Result always echoes
                                          # l2_start (the benchmark's own
                                          # report) and l2_mode.
      "per_step_dispatch": bool?,         # default: true for >1 step; kbox_help('plan')
      "per_gpu_readback": {...}?,         # a multi-GPU plan: result "per_gpu"
                                          #   holds every GPU's copy of each
                                          #   output — see below
      "numscope": true | {"max_cases": int <= 32, "html": bool,
                          "bitwise": bool,
                          "truth": {"item": int, "outputs": [int]?}?}?,
                                          # opt-in accuracy taxonomy over
                                          #   the outputs that carry
                                          #   `expected`, or (truth) over
                                          #   the others against an EARLIER
                                          #   batch item's first run:
                                          #   kbox_help('numscope')
      "return_compiled": {"cubin": bool, "sass": "spans"|"plain"|false,
                          "resources": bool}?,
                                          # kernel_source payloads only:
                                          #   what the worker compiled, as
                                          #   result "compiled" — see below
    }

``numscope`` adds ``result["numscope"]`` = ``{"cases": [...],
"cases_skipped": int}``: one case of aggregate stats per output with
``expected``, never values, never changing ``ok`` (kbox_help('numscope')).

Result (``run_cubin_result@1``): ok, per-output ``outputs`` (nbytes, sha256
of the FULL buffer unless ``return={mode: none, hash: false}``, inline
zlib+b64 payload trimmed per ``return``, and ``values``, the decoded
numbers in the declared type, when the whole buffer came back, has at most
128 elements and its values plus data fit 3 KiB), optional
``compare`` (per-output max_abs/max_rel/worst-K/NaN-Inf stats + allclose
verdict), optional ``benchmark`` (with ``headline``, one line on what
its ``median_ms`` is, and ``l2_note`` when the time is not a DRAM figure:
one launch per sample timed written buffers (outputs whose role is not
"input") over half the L2; chained
launches re-read a footprint that fits the L2, where the footprint is an
upper bound on what the kernel touches (inputs, outputs, bound scratch and
module globals; a buffer of unknown size silences this case); or the inputs
plus outputs per launch beat the DRAM peak, a lower bound on the bytes moved
(bound scratch the kernel may barely touch is not counted)), ``gpu`` provenance (device name,
capability, sm_arch, l2_bytes), ``timings``, ``input_sha256`` (one sha256
hex per payload ``inputs`` entry, in order, of the bytes the kernel got:
after a "raw" input's base64 / zlib decode and any transform. Two runs
saw the same payload inputs when every entry matches and none is null.
null = not hashed: an input over the server's KBOX_INPUT_SHA256_MAX_MIB
cap (256 MiB by default) or one not read back, and ``input_sha256_note``
says which; a null proves nothing. Seeded outputs, role "input" ones too,
are not in it: their seed in the request names their bytes, and
``seeds`` echoes it), and ``cooperative: true`` ONLY when a launch really
carried the cooperative flag. ``warnings`` (a list of strings) is there
only when a plan or warm step says ``"clear_outputs": true`` while outputs
have a seed (it names the step and the seeded outputs it zeroed), or when
the first launch changed a seeded output whose role is "input" ("outputs[i]
has role input but the kernel wrote it"; when a plan step clears the
outputs, the warning says that clear may have changed it instead).

``per_gpu_readback: {"returns": [...], "before_launch": [i, ...]}`` adds
``result["per_gpu"]``, one block per GPU in device order, ``{"gpu": i,
"outputs": [...]}``, whose list mirrors ``outputs`` entry for entry.
``returns`` gives one copy return per output (null or mode "none" for no
copy, else "inline" or "volume" with ``max_bytes``; no sha256). An output
with role "input", or named in ``before_launch``, is read from each GPU
before the first launch (``captured: "before_launch"``), every other one
after it (``"after_launch"``). The copies count against the item's inline
caps. Only GPU 0 is still checked and timed. A client that asked must refuse
a result without ``per_gpu``.

``gpu.clocks_mhz`` is ONE NVML read per batch, taken once its launches are
done (``scope: post_batch``), with no launch running: ``current.sm`` is the
SM clock at that moment (``max.sm`` is the board's maximum), not a measure
of the clock your kernel ran at. ``benchmark.sm_clock_mhz``
``{before, after}`` is one NVML read right before and one right after the
timed launches, none during them. Neither is read while the kernel runs:
for its rate, read cycles and time together (clock64() against
%globaltimer in the kernel), or count the cycles with KernelScope's ktime.

``benchmark.power``: NVML power over the timed samples, or ``{off|
unavailable: why}``; false: off, "raw": every reading too.

``benchmark.phased`` (capability run_cubin_phased_timing, whose value is
the settings schema with this server's bounds and defaults; true means its
defaults): the item runs in phases, a settle wait (pre_ms), the idle
kernel (idle_ms), the measured launches back to back in intervals of
about interval_ms for measure_ms, and a cool-down (post_ms). The result's
benchmark.phased holds the phases, the interval table with each
interval's GPU time, power, clocks and temperature, the starvation check
and the clock alignment; median_ms, cv and min/max describe the
intervals' time per launch, mean_ms is the measured phase's GPU time over
its launches, and iters is 1 (the run is one observation). It refuses the
keys the schema's refuses map names (benchtime, launches, the l2 keys
but l2_start "warm", wall_time, refresh_inputs, samples, verify_sample,
poison_outputs, inputs_unchanged). benchmark.power then describes the
measured phase.

Which number to quote. ``benchmark.headline`` says in one line what
``median_ms`` is, from the settings that ran. The default (one launch per
sample, L2 full-clean, no dither) is what a FIRST call sees from a cold
L2, launch overhead and event tick included. When the board's launch
overhead is under 1 % of the median, the headline says it is fine to
quote as the kernel's time. For a short kernel, consider a phase-dithered
benchmark or a chain of warm launches
(``benchmark.launches``, ``l2_start: "warm"``). A plan of several steps
reads "per plan (N steps)". Compare numbers only under matching
headlines.

``kernels`` lists ``{function, cubin_sha256}`` in payload-local order, hashed
from the successful KernelSession's own bytes before CUDA IPC. It includes
all supplied entries, not a claim that every entry ran or a driver load
attestation. Older workers omit this additional provenance.

``math`` (kernel_source items) = ``{mode: fast|ieee|mixed, flags, opt_out?}``,
the math the source compiled with; ``opt_out`` names the item key that turns
fast math off.

``compiled`` (only with ``return_compiled``; also on the error envelope of a
run that failed after compiling) = ``{kind: run_cubin_compiled@1, cubins:
[{sha256, bytes, sm_arch, cubin?: {data_z64, sha256} | {capped, sha256,
bytes, head}, sass?, sass_format?,
sass_bytes?, sass_truncated?, instructions?: {function: n}, resources?:
{function: {registers, stack_bytes, shared_bytes, local_bytes,
constant_bytes: {bank: n}}}, <key>_error?}], kernels: [{function, cubin:
index}]}``, one ``cubins`` row per distinct compiled cubin. ``cubin`` is the
inline compressed form a ``cubins[i]`` slot of run_cubin or profile_cubin
accepts as is, up to 1 MiB of base64 per block; past that, or over the 10 MiB
cubin cap, it is ``{capped, sha256, bytes, head}`` (the first 256 bytes). ``sass: "spans"`` is one row per instruction, every function
of the cubin::

    [0x90] {S13 Y W- R- B-} ISETP.GT.U32.AND P0, PT, R106, 0x5ff, PT ;

S = stall cycles, Y present = the warp may yield (raw yield bit 0), W/R =
the write/read scoreboard the row sets, B = the scoreboards it waits on: the
spelling of ``sass_textedit`` and inline SASS. ``"plain"`` is
nvdisasm's own ``-c`` listing. ``resources`` are cuobjdump's
``--dump-resource-usage`` numbers. SASS text is capped at 1 MiB per cubin.

The ``cooperative`` key is an ECHO, on the same discipline as ``seeds`` and
the transform echo: its ABSENCE is the one reliable signal that the run was
NOT cooperative — including on an older worker that ignored the request and
would otherwise return plausible numbers from a plain launch with every grid
barrier a no-op. A client that asked for cooperative MUST refuse a result
without the echo.

``launch_attrs`` echoes an item's launch attributes on the same discipline:
``applied`` (the key as the worker got it), ``attributes`` (each one as
set, by its cuda.h name, with the window's ``num_bytes`` and the set-aside
as applied), ``launches`` and ``clustered_launches`` (the launches that
carried them: every launch of the item's kernels, a warm launch and an
attach step included), ``compute_capability`` and ``l2`` (the GPU's maximum window
and set-aside, the limit before the item and after its reset). A cluster
key that no launch could carry fails the item (launch_attrs_no_cluster).

Input distributions (``inputs[i].distribution``, default ``"randn"``).
Each random distribution draws from torch's generator on the GPU, seeded
with ``seed + 104729 * i`` (each input has its own stream). ``"randn"``,
``"normal"``, ``"special"``, ``"rand"`` and ``"uniform"`` draw in float32
and then cast to ``dtype`` (a float rounds to nearest, so a draw just below
``high`` can round up to ``high`` in f16/bf16; an integer dtype truncates
toward zero, so ``"rand"`` into int32 is mostly 0: use ``"randint"``).
The same seed gives the same values on the same GPU model; another model
may give other values, so compare runs on one GPU, or send ``"raw"``
bytes:

* ``"randn"`` / ``"normal"``: normal, ``mean`` (default 0) and ``std``
  (default 1); unbounded.
* ``"rand"`` / ``"uniform"`` (the same law): uniform ``[low, high)``,
  default ``[-1, 1)``, symmetric around zero. For ``[0, 1)`` write
  ``{"distribution": "rand", "low": 0, "high": 1}``. ``low`` and ``high``
  are finite numbers with low < high, checked at submit (``lo``/``hi``
  are refused, not ignored).
* ``"randint"``: uniform integers in ``[low, high)``, default ``[0, 10)``.
  It draws integers directly (in the integer ``dtype`` itself, or in
  int64 and then cast for a float ``dtype``), so no float32 draw is
  involved. For an integer ``dtype``, ``high`` itself never comes out.
  For a float ``dtype`` the cast rounds an integer the dtype cannot hold
  exactly to the nearest one it can, ties to even (above 2048 in
  float16, 256 in bfloat16, 2^24 in float32), and that can be ``high``:
  ``low`` 2051, ``high`` 2052 in float16 gives 2052 every time.
* ``"bernoulli"``: 1 with probability ``p`` (default 0.5), else 0: a
  float32 draw below ``p`` gives 1, so every value is exactly 0 or 1.
* ``"special"``: ``"randn"``, then the first elements are overwritten with
  0, -0, 1, -1, inf, -inf, nan (floats), 0, 1, -1 (max for unsigned),
  min, max (ints), or False, True (bool).
* ``"zeros"``, ``"ones"``: every element 0 or 1. ``"arange"``: element k
  (row-major) is k, counted in float32 then cast (exact to 2^24).
* ``"raw"``: exact bytes from ``data_b64`` (``encoding`` ``"b64"`` or
  ``"zlib+b64"``); ``"file"``: exact bytes from a staged ``path``. Neither
  uses the seed, and the byte count must match dtype x shape exactly.

Two randns: the input one above is torch's generator on the GPU; the
seed pattern "randn" below is numpy's default_rng, as is KernelScope's
randn fill. For the same seed they give different bytes: share bytes by
sha256 or data, not by seed.

Output seed fills (``outputs[j].seed``): ``{"fill": "zeros"}`` is all zero
bits; ``{"fill": "page_side"}`` and ``{"fill": "side_hash"}`` are the
measured L2-side tables (kbox_help('page_side')); ``{"fill": "sm_side"}``
(uint8;n=256) is the SM -> die-side map of a two-die GPU, made here before
the first launch: bit 7 the side, bits 0..6 the SM's rank on its side by
%smid, 0xFF past the device's SMs. Where server_status's locality_sreg is
true (driver API 13050) it is read exactly from %locality_domain_id in
one short launch, checked (every SM seen, two domains, each side at least its
guaranteed SMs) and else made by a latency race between two buffers put on
each side with the CUDA 13.4 locality API; the result's ``sm_side`` block
says which (``method`` "register" or "race", ``method_why``), and the
seed's ``method`` forces one. ``{"fill": "sm_supplemental"}``
(uint8;n=256) is 1 for a supplemental SM (past the guaranteed count), 0
for a guaranteed one and 0xFF past the device's SMs, read from
%locality_domain_supplemental_sm in the same launch, so give the
supplemental SMs smaller or stealable work; it has no race fallback
(result ``sm_supplemental`` block). Either refuses with ``code``
one_side, no_locality_api or no_locality_sreg when it cannot be made
(server_status capabilities.run_cubin_sm_side and
run_cubin_sm_supplemental). An output seeded with a map measured
earlier may name its chip, ``outputs[j].measured_on = {"fill":
"sm_side" | "sm_supplemental", "chip": "<gpu uuid>"}``: on that chip the
seed serves as sent, and on another chip the map is measured here
instead and its block names the chip it replaced (``instead_of``) and
carries the bytes (``map_b64``). A ``{"pattern": ...}``
recipe is expanded on the worker by ``kerneltools.seed_patterns``, which
defines its bytes; a host that needs them imports that module (as
KernelScope does) and does not rebuild them from this summary, and
sends ``sha256`` to pin them. Two generator keys, both numpy's
``default_rng``: ``"randn"``, ``"rand"``, ``"randint"``, ``"perm"``,
``"randbytes"``, ``e4m3_uniform``, ``e2m1_uniform``, ``q2_uniform``,
``ue8m0`` and ``e5m2`` draw from the one scalar key ``(seed & 0xFFFFFFFF)
* 1000003 + salt``. The paired quantized fills (every ``*_randn`` code
fill, its ``*_randn_scales`` half, and the ``u4_awq`` triple) cut the
matrix into chunks (one ``block``-row for e4m3, 64 rows for e2m1, q2,
nvfp4 and e4m3_f32, one K-group for AWQ) and draw chunk c from the key
``[seed & 0xFFFFFFFF, pair & 0xFFFFFFFF, c]``, where ``pair`` defaults to
``salt``. The index and constant fills use no generator. ``"fast": true``
repeats rotated copies of one generated 64 KiB tile, and ``"fast": "mix"``
on randn, rand or randbytes is the mix fill, which has no period and goes
only to a worker that lists ``fast:mix``. A KernelScope plan sends
``"mix"`` for an absent or true fast, except in a task plan and on a row
that carries its eval digest. The fills:
``"zero"`` all zero bits; ``"lis"`` floats ``((i + salt*5) % 13) * 0.5 +
0.5`` (0.5..6.5), ints ``i + salt``; ``"constant"`` ``value`` everywhere;
``"seq"`` the index i; ``"linspace"`` floats ``i / (n-1)`` (0..1, both
ends), ints i; ``"randn"`` normal, optional ``mean``/``std``; ``"rand"``
uniform ``[0, 1)`` (float elems); ``"randint"`` integers in ``[lo, hi]``,
BOTH ends included; ``"perm"`` ``group`` distinct values from ``[0,
pool)``; ``"offsets"`` balanced segment offsets 0..``total``; ``"bits"``
the 32-bit word ``value`` repeated over the bytes; ``"randbytes"`` u8
0..255. The quantized fills follow one of three laws. The codes of
``e4m3_randn``, ``e2m1_randn``, ``q2_randn``, ``nvfp4_randn``,
``e4m3_f32_randn`` and ``u4_awq`` quantize a hidden normal sample of
``std`` (default 1; 0.02 for ``u4_awq``). The scales of ``q2_randn_scales``,
``nvfp4_randn_scales``, ``e4m3_f32_randn_scales``, ``u4_awq_scales`` and
``u4_awq_zeros`` come from that same sample, as a checkpoint's would.
The rest draw uniformly, with no sample: ``e4m3_randn_scales`` and
``e2m1_randn_scales`` are exponent codes in ``[lo, hi]``;
``e4m3_uniform`` is any of the 254 non-NaN e4m3 codes; ``e2m1_uniform``
and ``q2_uniform`` are bytes 0..255; ``ue8m0`` is exponent codes in
``[lo, hi]`` (default 127); ``e5m2`` is an exponent field in ``[lo, hi]``
(default 15) with a uniform 2-bit mantissa (and a random sign when
``signed``). server_status capabilities.run_cubin_seed_patterns lists
every name.

Worked A/B: kbox_help('ab') has a whole run_cubin_batch of two versions
of a kernel (B checked against A on the GPU, both timed, and the
FASTER / SLOWER call in results[1].benchmark.vs_reference), and how to
judge within a tolerance.
"""
from __future__ import annotations

import base64
import contextlib
import copy
from dataclasses import dataclass, field
import json
import math
import time
from typing import Any

from rsi_core import run_cubin_schema as _schema
from ._worker_ipc import WorkerPreemptedError

from . import _hang_salvage
from .launch_plan import validate_plan
from .one_off_eval import (
    _MAX_INPUTS,
    _build_session,
    _coerce_scratch,
    _kernel_source_from_payload,
)
from ._run_buffers import (  # noqa: F401  (re-exported)
    NUMSCOPE_KEYS, NUMSCOPE_TRUTH_KEYS, _BatchSeedMemo, _COREDUMP_MIN_TIMEOUT_S,
    _DIGEST_SLICE_BYTES, _DeviceSeedCache, _MAX_DECODED_BLOB_BYTES,
    _MAX_RUN_BATCH_ITEMS, _MAX_RUN_PAYLOAD_BYTES, _MAX_TOTAL_OUTPUT_BYTES,
    _NUMSCOPE_COPY_MAX_NUMEL, _RUN_PAYLOAD_KEYS, _SANITIZER_MIN_TIMEOUT_S,
    _SEED_CACHE, _SEED_DEVICE_CACHE_MIN_BYTES, _SeedBytesCache,
    _apply_output_seeds, _check_total_output_bytes, _decode_blob, output_bytes_cap,
    _host_tensor_over, _input_digest_fields, _input_sha256,
    _input_sha256_max_bytes, _materialize_input, _max_total_output_bytes,
    _reject_unknown_payload_keys, _seed_identity, _seed_raw_bytes,
    _seed_tensor_like, check_numscope_truth_reference,
    check_numscope_truth_spec, numscope_truth_label,
    numscope_truth_missing_text, numscope_truth_outputs, short_elem_outputs,
    zero_inputs,
)
from ._run_returns import (  # noqa: F401  (re-exported)
    BENCH_PROBE_NOTE, DEFAULT_INLINE_CAP_BYTES, OUTPUT_ROLES, RETURN_KEYS, CompareCompileStuck,
    SMALL_OUTPUT_VALUES, SMALL_OUTPUT_VALUES_BYTES, _CAPPED_HEAD_VALUES,
    _DEFAULT_RETURN_MAX_BYTES, _MAX_INLINE_WIRE_BYTES, _check_output_returns,
    _compare_output, _encode_return, _expected_bytes, _head_values,
    _normalize_outputs, _output_return, _return_policy, _returns_root,
    _trim_returned, _write_return_to_volume, probe_outputs,
)
from ._run_gpu import (  # noqa: F401  (re-exported)
    EVAL_TIMEOUT_MAX_S, MAX_FUNC_NAMES_PER_SOURCE, _MAX_CUBIN_REF_BYTES,
    _NVML, _batch_clock_snapshot, eval_timeout_max_s,
    _bench_power_report, _bench_power_sampler, _check_cubin_arch,
    _compile_named_kernels, _cubin_sm_version, _gpu_device_uuid, _gpu_facts,
    gpu_provenance, kernel_provenance, _nvml_clocks,
    resolve_cubin_refs, _sm_clock_mhz, _sm_clock_read, _smi_clocks,
    attach_batch_clock_snapshot, check_kernel_source_func_names,
)
from ._run_repeat import (  # noqa: F401  (re-exported)
    _DIFF_SLICE_BYTES, _MAX_REPEAT_RUNS, _MAX_REPEAT_SNAPSHOT_BYTES,
    _RepeatJudge, _ToleranceJudge, _batch_reference_targets, _bytes_view,
    _coop_launch_count, _cuda_sync, _diff_words, _diff_words_bytes, _kw,
    _note_reference_outcome, _numscope_preflight, _numscope_truth_layout_check,
    _plan_launcher, _plan_with_item_cooperative, _refs_for,
    _refuse_bench_with_globals, _remap_plan, _repeat_judged,
    _repeat_layout_check, _repeat_preflight, _repeat_runs, _resolve_reference,
    batch_reference_items, check_reference_outputs, check_repeat_payload,
    new_refs_ctx, normalize_repeat_spec, numscope_truth, refuse_repeat_scratch,
    repeat_reference,
)
from ._run_bench_spec import (  # noqa: F401  (re-exported)
    BENCH_INPUTS_WITHHELD, BENCH_LAST_LAUNCH_CAPABILITY, BENCH_LAST_LAUNCH_WITHHELD,
    BENCH_PRE_STEPS_CAPABILITY, PRE_STEPS_WHEN,
    BENCH_READBACK_LAST_CAPABILITY,
    BENCH_POISON_CAPABILITY, BENCH_POISON_WITHHELD,
    BENCH_REFRESH_CAPABILITY, BENCH_REFRESH_MAX_BYTES_DEFAULT,
    BENCH_SAMPLE_WITHHELD, BENCH_VERIFY_SAMPLE_CAPABILITY,
    BENCH_VERIFY_WITHHELD, BenchPoisonRefused, BenchRefreshRefused,
    BenchVerifySampleRefused, MAX_BENCH_LAUNCHES, VERIFY_SAMPLE_SLOTS,
    _element_rows, _keep_seeds, _poison_bytes, _verify_sample_picks,
    _pre_plan_of, _warm_plan_of, normalize_bench_pre_steps, normalize_run_benchmark,
    normalize_run_l2_start, normalize_run_warm_steps,
)
from ._run_bench import (  # noqa: F401  (re-exported)
    BENCH_VERIFY_CHANGES, _FP_CHUNK_BYTES, _SEED_COPY_HEADROOM_BYTES,
    _attach_bench_l2_note, _bench_check_prepare, _bench_headline_of,
    _bench_rewrite_check, _bench_start_reset, _bench_verify, _bench_verify_skip,
    _bytes_fingerprint, _dram_peak_sentence, _fp_coefs, _launched_kernel_names,
    _poison_unwritten, _probe_elements, _reset_outputs, _seed_auto_note,
    _seed_copy_fits, _seed_drift_note, _tma_offset_count, _withhold_bench,
    payload_input_bytes,
)
from ._run_launch import (  # noqa: F401  (re-exported)
    _EXCLUDED_FROM_RESIDUAL, _ItemProgress, _RESIDUAL_KEYS, _STDOUT_ECHO_BYTES,
    _attach_logs_to_exc, _cubin_fnv, _error_result, _group_key,
    _launch_and_report, _logs_from_session, note_seed_s,
    _seed_memo_for, _stamp_seed_memo, _stamp_seed_memo_dicts, _unattributed_s,
)
from ._run_json import (
    _check_object_payload_size, _decode_json_batch, _encode_isolated_result,
    _ensure_json_result, _normalize_json_value, _rejected_batch_too_long,
)


def evaluate_run_payload(payload: dict[str, Any], *, _seed_resolver=None,
                         _refs=None) -> dict[str, Any]:
    """One run_cubin@1 payload -> one run_cubin_result@1 dict.

    ``sanitizer`` wraps the worker daemon under compute-sanitizer; a faulting
    run still fails, with the report on the error envelope, since only the
    faulting run says what the kernel touched. The report is read after the
    session closes: the tool writes its summary when the process exits."""
    from . import _run_coredump, run_sanitizer
    core_cfg = _run_coredump.normalize(payload.get("coredump"))
    if core_cfg is not None:
        return _evaluate_with_coredump(
            payload, core_cfg, _seed_resolver=_seed_resolver,
            **({"_refs": _refs} if _refs is not None else {}))
    san_cfg = run_sanitizer.normalize(payload.get("sanitizer"))
    if san_cfg is None:
        return _evaluate_run_payload(payload, _seed_resolver=_seed_resolver,
                                     **({"_refs": _refs} if _refs is not None else {}))
    # an empty options object enables memcheck too
    payload = dict(payload, sanitizer=san_cfg)
    ctx = run_sanitizer.begin(san_cfg)
    try:
        try:
            result = _evaluate_run_payload(payload, _seed_resolver=_seed_resolver,
                                           **({"_refs": _refs} if _refs is not None else {}))
        except BaseException as exc:
            # the session is torn down by now, so the log is complete
            try:
                exc._kbox_sanitizer = run_sanitizer.finish(ctx)
            except Exception:
                pass
            raise
        result["sanitizer"] = run_sanitizer.finish(ctx)
        return result
    finally:
        run_sanitizer.end(ctx)


def _refuse_coredump_combinations(payload) -> None:
    """Refused before any GPU time, with the reason and the fix."""
    def said(key):
        return payload.get(key) is not None and payload.get(key) is not False
    if said("sanitizer"):
        raise ValueError(
            "coredump and sanitizer cannot go together: compute-sanitizer and "
            "a GPU coredump both use the driver's debugger interface on the "
            "worker. Run them as two items: the sanitizer first")
    if said("benchmark"):
        raise ValueError(
            "coredump and benchmark cannot go together: with coredumps armed "
            "the driver keeps faulted warps from exiting (cuda.h "
            "CU_COREDUMP_NO_ERRBAR_AT_EXIT), so the time is not the plain "
            "kernel's. Drop benchmark, or time the kernel in its own item")


def _evaluate_with_coredump(payload, core_cfg, *, _seed_resolver=None, **refs):
    """Run the item in a fresh worker spawned with the driver's
    coredump-on-exception environment (armed for this spawn only). The core is
    read after the session closes, so the file is whole."""
    from . import _cuda_hints, _run_coredump
    _refuse_coredump_combinations(payload)
    payload = dict(payload, coredump=core_cfg)
    ctx = _run_coredump.begin(core_cfg)
    try:
        try:
            result = _evaluate_run_payload(payload, _seed_resolver=_seed_resolver,
                                           **refs)
        except BaseException as exc:
            texts = [str(exc), *_cuda_hints.exception_diagnostics(exc)]
            try:
                exc._kbox_coredump = _run_coredump.finish(
                    ctx, error=exc, device_exception=any(
                        _cuda_hints.device_exception(t) for t in texts))
            except Exception:
                pass
            raise
        block = _run_coredump.finish(ctx)
        if block.get("captured"):
            # A core was written but the run did not raise: skip_abort let a
            # __trap or device assert finish cleanly. Coredump must never
            # change the verdict, so force the failure the fault is.
            exc = RuntimeError(
                "the kernel raised a device exception (a GPU core was "
                "written): " + (block.get("summary") or block.get("exception")
                                 or "no exception named by cuda-gdb"))
            exc._kbox_coredump = block
            raise exc
        result["coredump"] = block
        return result
    finally:
        _run_coredump.end(ctx)


class _PreparedItem:
    """Per-item declarations and buffer preparation, shared by both execution
    paths; never owns a session."""

    def __init__(self, payload, outputs_norm, plan):
        from . import _page_side_run, _sm_side_run, run_sanitizer
        self.payload = payload
        self.outputs = outputs_norm
        self.input_specs = payload.get("inputs") or []
        if not isinstance(self.input_specs, list):
            raise ValueError("payload.inputs must be a list when provided")
        if len(self.input_specs) > _MAX_INPUTS:
            raise ValueError(
                f"payload.inputs too long: {len(self.input_specs)} > {_MAX_INPUTS}")
        self.n_ctx = payload.get("n", 1)
        if not isinstance(self.n_ctx, int) or self.n_ctx < 1:
            raise ValueError("payload.n must be a positive int")
        self.input_seed = int(payload.get("seed", 0))
        with _page_side_run.refusals():
            self.page_items = _page_side_run.plan(outputs_norm, self.input_specs)
            _page_side_run.refuse_clearing_steps(self.page_items, plan, payload)
        with _sm_side_run.refusals(outputs_norm):
            self.sm_side_items = _sm_side_run.plan(outputs_norm, plan, payload)
        timeout = payload.get("eval_timeout_s")
        self.timeout = (None if timeout is None else
                        max(0.05, min(eval_timeout_max_s(payload), float(timeout))))
        if run_sanitizer.deploy_wide():
            # every worker runs under the tool, which slows kernels 10-100x
            self.timeout = max(self.timeout or 0.0, _SANITIZER_MIN_TIMEOUT_S)

    def execution_options(self, plan, refs):
        bench = normalize_run_benchmark(self.payload.get("benchmark"))
        normalize_run_l2_start(self.payload)
        normalize_run_warm_steps(self.payload)
        normalize_bench_pre_steps(self.payload)
        steps = plan.get("steps") or []
        _refuse_bench_with_globals(bench, steps)
        _repeat_preflight(self.payload, self.outputs, plan, refs)
        truth = _numscope_preflight(self.payload, self.outputs, refs)
        per_step = self.payload.get("per_step_dispatch")
        if per_step is None:
            per_step = len(steps) > 1
        return bench, truth, bool(per_step)

    def materialize(self, torch, timings):
        from . import _run_buffers
        from ._undead_workers import wait_out_undead_workers
        # an item's first GPU work (its generated inputs, in this process's context), on the
        # grouped path too: none starts beside a killed worker that has not exited
        wait_out_undead_workers()
        kept_unzeroed = len(_run_buffers._UNZEROED_INPUTS)
        try:
            return self._materialize_once(torch, timings)
        except Exception as exc:
            from ._run_launch import _out_of_memory
            from ._worker_spawn import drain_arena_pool
            # the parent's pool of idle arena slabs holds GPU memory that torch's allocator cannot
            # reach, as cuMemCreate's own retry knows: give it back and try once more, with the same
            # seeded bytes, unless the first try left inputs it could not zero (its own, named in
            # _kbox_teardown, or a transform's dropped tensor, which only _UNZEROED_INPUTS keeps)
            if (not _out_of_memory(exc) or getattr(exc, "_kbox_teardown", None) is not None
                    or len(_run_buffers._UNZEROED_INPUTS) != kept_unzeroed
                    or drain_arena_pool() == 0):
                raise
        # after the except clause, whose traceback kept the first try's inputs on the device
        return self._materialize_once(torch, timings)

    def _materialize_once(self, torch, timings):
        from ._session_bench import _timed
        transforms: list[Any] = []
        inputs: list = []
        try:
            with _timed(timings, "inputs_s"):
                for i, spec in enumerate(self.input_specs):
                    inputs.append(_materialize_input(
                        torch, dict(spec), index=i, seed=self.input_seed, applied=transforms))
                digest = _input_digest_fields(torch, inputs, timings)
        except BaseException as exc:
            # the caller never gets the ones already made
            unzeroed = zero_inputs(torch, inputs)
            if unzeroed:
                exc._kbox_teardown = unzeroed
            raise
        return inputs, transforms, digest

    def bind(self, torch, session, inputs, plan, ns_truth, refs, timings, *,
             previous_places=None):
        from . import _page_side_run, _sm_side_run
        from ._session_bench import _timed
        with _timed(timings, "layout_s"):
            ni, os_, n, _, _, _, _ = session._resolve_inputs_and_outputs(
                tuple(inputs), n=self.n_ctx, output_vars=plan.get("vars"))
            _check_total_output_bytes(torch, os_, output_bytes_cap(self.payload))
            _check_output_returns(torch, os_, self.outputs)
            _repeat_layout_check(torch, self.payload, os_, self.outputs, refs,
                                 plan=plan, ni=ni, n=n)
            _numscope_truth_layout_check(torch, ns_truth, os_, refs)
            with _page_side_run.refusals():
                checked = (_page_side_run.check_layout(
                    torch, self.page_items, self.outputs, os_, ni)
                           if self.page_items else [])
            with _sm_side_run.refusals(self.outputs):
                _sm_side_run.check_layout(self.outputs, os_)
            in_places = [s.get("place") if isinstance(s, dict) else None
                         for s in self.input_specs]
            out_places = [o.get("place") for o in self.outputs]
            # a shared session also clears its predecessor's placement
            if any(p is not None for p in in_places + out_places) or previous_places:
                session.set_buffer_places(input_places=in_places,
                                          output_places=out_places)
            profile: dict[str, Any] = {}
            session._ensure_persistent_layout(
                list(ni), os_, n, scratch_mib=session._user_scratch_mib,
                profile=profile)
        # nested diagnostics overlap layout_s; the residual excludes them
        timings["layout_profile"] = profile
        return ni, os_, n, checked

    def measure_page_side(self, torch, session, checked, timings):
        from . import _page_side_run
        from ._session_bench import _timed
        if not checked:
            return None
        with _timed(timings, "page_side_s"):
            try:
                return _page_side_run.resolve(
                    torch, session, self.payload, checked, self.outputs,
                    gpu=gpu_provenance(torch))
            except Exception as exc:
                exc._kbox_page_side = _page_side_run.refusal_block(exc)
                raise

    def measure_sm_side(self, torch, session, timings):
        from . import _sm_side_run
        from ._session_bench import _timed
        with _sm_side_run.refusals(self.outputs):
            # before the chip is asked: a map sent for its chip never reaches a second GPU. The
            # built session's count is the one every way of asking for several GPUs reaches
            _sm_side_run.check_gpu_count(self.outputs,
                                         int(getattr(session, "gpu_count", 1) or 1))
        # a map seeded for another chip than this one is measured here (its measured_on)
        moved = _sm_side_run.moved(self.outputs, lambda: _gpu_device_uuid(torch))
        items = sorted(self.sm_side_items + moved)
        if not items:
            return None
        with _timed(timings, "sm_side_s"):
            with _sm_side_run.refusals(self.outputs):
                blocks = _sm_side_run.resolve(items, self.outputs, gpu=gpu_provenance(torch))
        return _sm_side_run.note_moved(blocks, moved, self.outputs)

    def seed_outputs(self, torch, session, os_, timings, seed_resolver, *,
                     sync_in_seed_s, views=None):
        from ._session_bench import _timed
        # page-side measurement can replace recipes, so read seeds afterwards
        seeds = [(i, o["seed"]) for i, o in enumerate(self.outputs)
                 if o.get("seed") is not None]
        echo: list = [{"source": "none"} for _ in self.outputs]
        profile = None
        if seeds:
            profile = {"buffers": [], "sync_in_seed_s": sync_in_seed_s}
            timings["seed_profile"] = profile
            with _timed(timings, "seed_s"):
                echo = _apply_output_seeds(
                    torch, session._current_outputs(os_) if views is None else views,
                    seeds, profile=profile, seed_resolver=seed_resolver)
                if sync_in_seed_s:
                    with _timed(profile, "sync_s"):
                        _cuda_sync(torch)
        return seeds, echo, profile


@dataclass
class RunContext:
    """Mutable per-item GPU evaluation state and teardown accounting."""

    t0: float = field(default_factory=lambda: time.monotonic())
    timings: dict[str, Any] = field(default_factory=dict)
    session: Any = None
    restore_sms: Any = field(default_factory=lambda: lambda: None)
    compiled: Any = None
    item_result: Any = None
    failure: BaseException | None = None
    inputs: list[Any] = field(default_factory=list)

    def finish(self, torch) -> None:
        """Tear down session, zero device inputs, and record container timing totals."""
        from ._session_bench import _timed
        self.restore_sms()
        if self.session is not None:
            # close() kills the worker and frees the arenas inside this item's
            # window; the grouped path pays it once per group
            with _timed(self.timings, "teardown_s"):
                with contextlib.suppress(Exception):
                    self.session.close()
        # an arena teardown that could not confirm the GPU was done leaked them
        leak = getattr(self.session, "_poisoned", None)
        leaks = ([f"arena teardown: {leak}"] if isinstance(leak, str) else []) + [
            why for why in [zero_inputs(torch, self.inputs, self.timings)] if why]
        if leaks:
            msg = "; ".join(leaks)
            if self.item_result is not None:
                self.item_result["teardown_error"] = msg
            if self.failure is not None:
                self.failure._kbox_teardown = msg
        self.timings["container_total_s"] = round(time.monotonic() - self.t0, 4)
        # subtract named non-overlapping phases only
        self.timings["unattributed_s"] = _unattributed_s(
            self.timings, self.timings["container_total_s"])


def _evaluate_run_payload(payload: dict[str, Any], *, _seed_resolver=None,
                          _refs=None) -> dict[str, Any]:
    # The worker reads no "kind": the MCP always sends _schema.SCHEMA_KIND, and a payload that
    # reaches the worker by another route runs whatever kind it names, as it always has.
    _reject_unknown_payload_keys(payload)
    import torch
    from ._session_bench import _timed
    from .dev import KernelSession

    ctx = RunContext()
    timings = ctx.timings

    plan = payload.get("plan")
    if not isinstance(plan, dict):
        raise ValueError("payload.plan must be a dict")
    validate_plan(plan)
    # After validate_plan, so its sentences win, and with no byte or constants cap, which the
    # worker never had here: the grouped route (_run_launch._group_key) checks neither, and a
    # payload must not pass one route and fail the other. The step and param caps equal
    # validate_plan's own (256 each), so this call refuses nothing validate_plan passed.
    _schema.validate_plan_structure(plan, label="payload.plan", max_bytes=None,
                                    max_constants=None)
    plan = _plan_with_item_cooperative(plan, payload)

    resolve_cubin_refs(payload)
    kernel_source = _kernel_source_from_payload(payload)
    from .nvrtc import WIRE_OPT_OUT, check_wire_math, resolve_math
    from rsi_core.mathmode import math_mode
    math = check_wire_math(payload.get("math"), label="payload",
                           kernel_source=payload.get("kernel_source") is not None)
    # the build's math, named on the result: absent math is fast, the product default
    math_rec = (math_mode(resolve_math(math), opt_out=WIRE_OPT_OUT)
                if payload.get("kernel_source") is not None else None)
    from ._compiled_view import normalize_return_compiled
    return_compiled = normalize_return_compiled(
        payload.get("return_compiled"), label="payload.return_compiled")
    if return_compiled is not None and payload.get("kernel_source") is None:
        raise ValueError(
            "payload.return_compiled is for kernel_source payloads: a cubins "
            "payload already holds its bytes (sass_analyze disassembles one)")
    outputs_norm = _normalize_outputs(payload.get("outputs"))
    out_specs = [o["spec"] for o in outputs_norm]
    _hang_salvage.normalize_salvage(payload.get("salvage"),
                                    n_outputs=len(outputs_norm))

    buffers = _PreparedItem(payload, outputs_norm, plan)
    from . import _page_side_run, _sm_side_run

    eval_timeout_f = buffers.timeout
    if payload.get("sanitizer"):
        # compute-sanitizer slows kernels 10-100x: the 0.75 s default watchdog
        # would report a hang where the tool was about to name the fault
        eval_timeout_f = max(eval_timeout_f or 0.0, _SANITIZER_MIN_TIMEOUT_S)
    if payload.get("coredump"):
        # the 0.75 s default would kill the worker mid-dump
        eval_timeout_f = max(eval_timeout_f or 0.0, _COREDUMP_MIN_TIMEOUT_S)

    bench, ns_truth, per_step = buffers.execution_options(plan, _refs)

    try:
        ctx.inputs, inputs_transform, input_digest = buffers.materialize(torch, timings)
        _check_cubin_arch(torch, kernel_source)
        with _timed(timings, "session_s"):
            k_source, k_names, k_defines = _compile_named_kernels(
                payload, kernel_source)
            ctx.session = _build_session(
                KernelSession, payload,
                kernel_source=k_source,
                plan=plan,
                outputs=out_specs,
                defines=k_defines,
                func_names=k_names,
                kernel_scratch_mib=_coerce_scratch(
                    payload.get("kernel_scratch_mib")),
                timeout=eval_timeout_f, math=math)
        ctx.restore_sms = _bind_worker_num_sms(ctx.session)
        provenance = kernel_provenance(ctx.session)
        if return_compiled is not None:
            # built before the launch, so a faulting kernel still hands back its SASS
            from ._compiled_view import compiled_block
            with _timed(timings, "compiled_s"):
                ctx.compiled = compiled_block(
                    [(ctx.session._entry_func_name(i),
                      ctx.session._entry_value(i, "cubin"))
                     for i in range(ctx.session.kernel_count)],
                    return_compiled)

        ni, os_, n, ps_checked = buffers.bind(
            torch, ctx.session, ctx.inputs, plan, ns_truth, _refs, timings)

        page_side_block = buffers.measure_page_side(
            torch, ctx.session, ps_checked, timings)
        sm_side_block = buffers.measure_sm_side(torch, ctx.session, timings)
        seeds, seed_echo, _ = buffers.seed_outputs(
            torch, ctx.session, os_, timings, _seed_resolver, sync_in_seed_s=True)

        result = ctx.item_result = _launch_and_report(
            torch, ctx.session, payload, plan=plan, ni=ni, os_=os_, n=n,
            per_step=per_step, warm_plan=_warm_plan_of(payload, plan),
            pre_plan=_pre_plan_of(payload, plan),
            outputs_norm=outputs_norm, bench=bench,
            seeds=seeds, seed_echo=seed_echo,
            inputs_transform=inputs_transform, input_digest=input_digest,
            kernel_provenance=provenance, timings=timings,
            _seed_resolver=_seed_resolver, _refs=_refs)
        _page_side_run.attach(result, page_side_block)
        _sm_side_run.attach(result, sm_side_block)
        if ctx.compiled is not None:
            result["compiled"] = ctx.compiled
        if math_rec is not None:
            result["math"] = math_rec
        return result
    except Exception as exc:
        note_seed_s(exc, timings)
        _page_side_run.carry(exc, locals().get("page_side_block"))
        _sm_side_run.carry(exc, locals().get("sm_side_block"))
        # the caller builds the error envelope after the finally closes the
        # session: stash diagnostics now
        ctx.failure = exc
        _attach_logs_to_exc(exc, ctx.session)
        if ctx.compiled is not None:
            try:
                exc._kbox_compiled = ctx.compiled
            except Exception:                            # noqa: BLE001
                pass
        raise
    finally:
        ctx.finish(torch)


def evaluate_run_payload_json(payload_json: str, *, _seed_resolver=None,
                              _refs=None) -> str:
    from ._receipts import mark_tracked
    mark_tracked()
    if isinstance(payload_json, (str, bytes)) \
            and len(payload_json) > _MAX_RUN_PAYLOAD_BYTES:
        raise ValueError(
            f"run payload too large: {len(payload_json)} bytes "
            f"(max {_MAX_RUN_PAYLOAD_BYTES})")
    payload = json.loads(payload_json)
    return _encode_isolated_result(_run_isolated(payload, _seed_resolver=_seed_resolver, _refs=_refs))


def _can_bypass_json() -> bool:
    """Return True only when all batch/single/group JSON evaluators remain unpatched."""
    return (
        evaluate_run_payloads_json is _DEFAULT_EVALUATE_RUN_PAYLOADS_JSON
        and evaluate_run_payload_json is _DEFAULT_EVALUATE_RUN_PAYLOAD_JSON
        and _evaluate_grouped is _DEFAULT_EVALUATE_GROUPED
    )


def _can_fast_eval_json() -> bool:
    """Return True when the encoded JSON batch fast path sees all relevant hooks unpatched."""
    return (
        evaluate_run_payload_json is _DEFAULT_EVALUATE_RUN_PAYLOAD_JSON
        and _evaluate_grouped is _DEFAULT_EVALUATE_GROUPED
        and _stamp_seed_memo is _DEFAULT_STAMP_SEED_MEMO
        and _batch_clock_snapshot is _DEFAULT_BATCH_CLOCK_SNAPSHOT
        and attach_batch_clock_snapshot is _DEFAULT_ATTACH_BATCH_CLOCK_SNAPSHOT
    )


def evaluate_run_payloads(items: list, *, batch_session: bool = False,
                          clock_snapshot: bool = True) -> list[dict[str, Any]]:
    """Evaluate a batch of run_cubin@1 payload dicts directly without JSON roundtrips."""
    from ._receipts import mark_tracked
    from .returns_store import scope
    mark_tracked()
    with scope():
        return _evaluate_run_payloads(items, batch_session=batch_session,
                                       clock_snapshot=clock_snapshot)


@dataclass
class _BatchContext:
    """Shared seed-memo and cross-item reference lifecycle for a batch run."""

    parsed: list[Any]
    seed_resolver: Any
    shared_memo: bool
    memo_s: float
    memo_mark: float
    refs_ctx: dict[str, Any]

    @classmethod
    def open(cls, seed_items: list[Any], parsed: list[Any]) -> _BatchContext:
        t_memo = time.monotonic()
        seed_resolver, shared_memo = _seed_memo_for(seed_items)
        return cls(
            parsed=parsed,
            seed_resolver=seed_resolver,
            shared_memo=shared_memo,
            memo_s=time.monotonic() - t_memo,
            memo_mark=getattr(seed_resolver, "outside_s", 0.0),
            refs_ctx=new_refs_ctx(parsed),
        )

    def __enter__(self) -> _BatchContext:
        return self

    def __exit__(self, *_exc) -> None:
        if self.shared_memo:
            self.seed_resolver.release_call()
        else:
            self.seed_resolver.release()
        from ._run_buffers import zero_cuda_tensors
        rem = [t for rec in self.refs_ctx["references"].values() for t in (rec.get("outputs") or ())]
        if rem:
            zero_cuda_tensors(None, rem, sync=True)
        self.refs_ctx["references"].clear()

    def run_isolated(self, items: list[Any], run_fn) -> list[Any]:
        def _item_done(i: int) -> None:
            self.seed_resolver.item_finished(self.parsed[i])
            _note_reference_outcome(self.refs_ctx, i, done[i])

        done = _ItemProgress(len(items), on_done=_item_done)
        for i, item in enumerate(items):
            done[i] = run_fn(
                i,
                item,
                self.seed_resolver,
                _refs_for(self.refs_ctx, i, self.parsed[i]),
            )
        return [done[i] for i in range(len(items))]

    def total_memo_s(self) -> float:
        return self.memo_s + getattr(self.seed_resolver, "outside_s", 0.0) - self.memo_mark


def _evaluate_run_payloads(items: list, *, batch_session: bool,
                           clock_snapshot: bool) -> list[dict[str, Any]]:
    if len(items) > _MAX_RUN_BATCH_ITEMS:
        return [_rejected_batch_too_long(len(items), max_items=_MAX_RUN_BATCH_ITEMS)]
    for it in items:
        _check_object_payload_size(it, limit=_MAX_RUN_PAYLOAD_BYTES)
    work_items = [copy.deepcopy(it) for it in items]
    with _BatchContext.open(work_items, work_items) as batch:
        if batch_session:
            results = _evaluate_grouped_objects(
                work_items, _seed_resolver=batch.seed_resolver, _refs_ctx=batch.refs_ctx)
        else:
            results = batch.run_isolated(
                work_items,
                lambda _i, p, resolver, refs: _run_isolated(
                    p, _seed_resolver=resolver, **_kw(_refs=refs)),
            )
    results = _stamp_seed_memo_dicts(results, batch.total_memo_s())
    if batch_session:
        results = [_normalize_json_value(r, set()) for r in results]
    else:
        results = [_ensure_json_result(r) for r in results]
    if not clock_snapshot:
        return results
    return attach_batch_clock_snapshot(results)


def evaluate_run_payloads_json(payloads_json: list,
                               *, batch_session: bool = False,
                               clock_snapshot: bool = True) -> list:
    """Evaluate a batch of run_cubin@1 payload JSON strings.

    ``batch_session`` routes through the grouped multi-kernel executor
    (``_group_key``). One clock snapshot follows the whole batch unless
    ``clock_snapshot`` is false (LocalGPU attaches it after its reserve
    refill starts). Signature frozen by GPU_POSTURE_REFACTOR.md §4. The
    batch is one call of the returns store, so its returns outlive its
    own later writes."""
    from ._receipts import mark_tracked
    from .returns_store import scope
    mark_tracked()
    with scope():
        return _evaluate_run_payloads_json(payloads_json, batch_session=batch_session,
                                           clock_snapshot=clock_snapshot)


def _evaluate_run_payloads_json(payloads_json: list, *, batch_session: bool,
                                clock_snapshot: bool) -> list:
    if len(payloads_json) > _MAX_RUN_BATCH_ITEMS:
        return [json.dumps(_rejected_batch_too_long(len(payloads_json), max_items=_MAX_RUN_BATCH_ITEMS))]
    if _can_fast_eval_json():
        parsed, decode_errs = _decode_json_batch(payloads_json, limit=_MAX_RUN_PAYLOAD_BYTES)
        with _BatchContext.open(parsed, parsed) as batch:
            if batch_session:
                if decode_errs:
                    raise decode_errs[min(decode_errs)]
                dict_results = _evaluate_grouped_objects(
                    parsed, _seed_resolver=batch.seed_resolver, _refs_ctx=batch.refs_ctx)
            else:
                def _eval_fast(i, p, resolver, refs):
                    if i in decode_errs:
                        raise decode_errs[i]
                    return _run_isolated(p, _seed_resolver=resolver, **_kw(_refs=refs))

                dict_results = batch.run_isolated(parsed, _eval_fast)
        dict_results = _stamp_seed_memo_dicts(dict_results, batch.total_memo_s())
        if clock_snapshot:
            attach_batch_clock_snapshot(dict_results)
        if batch_session:
            return [json.dumps(r) for r in dict_results]
        return [_encode_isolated_result(r) for r in dict_results]

    # Fallback when tests monkeypatch evaluate_run_payload_json or _evaluate_grouped.
    parsed = []
    for p in payloads_json:
        try:
            parsed.append(json.loads(p) if isinstance(p, (str, bytes)) else p)
        except Exception:
            parsed.append(None)
    with _BatchContext.open(payloads_json, parsed) as batch:
        if batch_session:
            results = _evaluate_grouped(payloads_json, _seed_resolver=batch.seed_resolver,
                                        _refs_ctx=batch.refs_ctx)
        else:
            results = batch.run_isolated(
                payloads_json,
                lambda _i, p, resolver, refs: evaluate_run_payload_json(
                    p, _seed_resolver=resolver, **_kw(_refs=refs)),
            )
    results = _stamp_seed_memo(results, batch.total_memo_s())
    if not clock_snapshot:
        return results
    return _batch_clock_snapshot(results)


# batch_session=True: state-equivalent payloads share one KernelSession
# holding every payload's cubins as entries (GPU_POSTURE_REFACTOR.md §5).
# 1. Every item's outputs and scratch are zeroed, whatever the plan says:
#    item B must never return item A's bytes and pass.
# 2. The group key is a state-equivalence contract: when in doubt, isolate
#    (a false group is a wrong number, a needless isolated run only money).
#    Grouping is contiguous only, since process-global state makes order
#    observable, and never holds two cubins with the same worker FNV hash.
# 3. On any fault the shared session is destroyed first and the rest of the
#    group runs isolated; if destruction is unconfirmed, nothing more is
#    measured.

# the worker's 64-entry cubin cache less the two scrub kernels' own entries;
# past it a new group starts
_MAX_GROUP_ENTRIES = 62


def _bind_worker_num_sms(session):
    """A run item starts on ``session``: bind ``num_sms`` to the SMs the session's worker runs on
    (an exec_side domain), and start the item's own record of cluster fits there -> a restore
    callable."""
    from .launch_plan import override_num_sms
    getattr(session, "exec_side_item_start", lambda: None)()
    return override_num_sms(getattr(session, "worker_num_sms", None))


class _GroupState:
    """Shared-session state for one group, with the explicit fault signal.
    ``scrub`` is ``(entry index, SMs, dynamic shared memory, threads per SM)``
    of the shared-memory poison kernel, with the local-memory one the next
    entry (_group_scrub), ``launched`` the FNVs of the
    cubins an earlier item launched, ``resets`` their globals reset ops,
    ``session_used`` whether an earlier item bound buffers on ``session``."""
    __slots__ = ("sources", "func_names", "session", "faulted",
                 "destruction_failed", "scrub", "launched", "resets",
                 "arena_min_sizes", "session_used")

    def __init__(self):
        self.sources: list = []
        self.func_names: list = []
        self.session = None
        self.faulted = False
        self.destruction_failed = False
        self.scrub = None
        self.launched: set = set()
        self.resets: dict = {}
        self.arena_min_sizes: tuple = (0, 0, 0, 0, 0, 0)
        self.session_used = False


class _ShapeStub:
    """Lightweight tensor-shape proxy for batch high-water-mark sizing."""
    __slots__ = ("shape", "ndim", "_numel")

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = tuple(int(d) for d in shape)
        self.ndim = len(self.shape)
        self._numel = int(math.prod(self.shape))

    def numel(self) -> int:
        return self._numel


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _estimate_group_arena_hwm(payloads: list, live: list[int], *, torch=None) -> tuple[int, int, int, int, int, int]:
    """Compute max per-arena bytes across ``live`` payloads without allocating GPU buffers.

    Returns a 6-tuple ``(in, out, s0_in, s0_out, s1_in, s1_out)`` bounded by safe caps so
    a grouped batch sizes all arenas once before its first item binds.
    """
    from kerneltools.knobs import env_int
    from . import locality
    from ._output_buffers import _resolve_outputs
    from ._worker_proto import _ARENA_ALIGN, _arena_slot, _dtype_elem_size
    from .launch_plan import build_expr_context
    from .one_off_eval import _input_dtype, _shape_from_spec

    slot_cap_mib = env_int("KBOX_BATCH_ARENA_HWM_CAP_MIB", 2048, low=0, low_mode="clamp")
    if slot_cap_mib <= 0:
        return (0, 0, 0, 0, 0, 0)
    per_slot_cap = slot_cap_mib * 1024 * 1024
    total_cap = min(max(4096 * 1024 * 1024, 2 * per_slot_cap), 6 * per_slot_cap)
    if torch is not None:
        try:
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_initialized():
                free_bytes, _total_bytes = torch.cuda.mem_get_info()
                if free_bytes > 0:
                    total_cap = min(total_cap, int(free_bytes) // 2)
        except Exception:                       # noqa: BLE001
            pass

    hwm = [0] * 6
    for idx in live:
        pl = payloads[idx]
        if not isinstance(pl, dict):
            continue
        try:
            plan = pl.get("plan") or {}
            input_specs = pl.get("inputs") or []
            outputs_norm = _normalize_outputs(pl.get("outputs"))
            stubs = []
            in_sizes = []
            in_places = []
            first_dt = None
            for i, spec in enumerate(input_specs):
                if not isinstance(spec, dict):
                    raise ValueError("non-dict input spec")
                attr, itemsize = _input_dtype(spec.get("dtype", "float32"), label=f"inputs[{i}]")
                shape = _shape_from_spec(spec.get("shape"), {}, label=f"inputs[{i}]")
                stub = _ShapeStub(shape)
                stubs.append(stub)
                in_sizes.append(stub.numel() * itemsize)
                in_places.append(spec.get("place"))
                if i == 0 and torch is not None:
                    first_dt = getattr(torch, attr, torch.float32)

            if first_dt is None and torch is not None:
                first_dt = torch.float32
            n_ctx = int(pl.get("n", 1))
            out_specs_raw = [o["spec"] for o in outputs_norm]
            expr_ctx = (build_expr_context(stubs, variables=plan.get("vars"))
                        if plan.get("vars") is not None or stubs else None)
            os_ = _resolve_outputs(out_specs_raw, first_dt, n_ctx, expr_ctx)
            out_sizes = [int(on) * _dtype_elem_size(dt) for dt, on in os_]
            out_places = [o.get("place") for o in outputs_norm]

            cursors = [0] * 6
            side_planned = [0, 0]
            for kind, sizes, places in (
                    ("in", in_sizes, in_places),
                    ("out", out_sizes, out_places)):
                for size_i, place in zip(sizes, places):
                    if place is None:
                        slot = _arena_slot(kind, None)
                        cursors[slot] = _align_up(cursors[slot], _ARENA_ALIGN) + int(size_i)
                    else:
                        p = str(place).strip().lower()
                        p = "stripe" if p == "both" else p
                        if p == "stripe":
                            continue
                        if p == "side0":
                            chosen = 0
                        elif p == "side1":
                            chosen = 1
                        elif p == "any":
                            chosen = 0 if side_planned[0] <= side_planned[1] else 1
                        else:
                            continue
                        slot = _arena_slot(kind, chosen)
                        cursors[slot] = _align_up(cursors[slot], _ARENA_ALIGN) + int(size_i)
                        side_planned[chosen] += int(size_i)
        except Exception:                       # noqa: BLE001
            continue
        for s in range(6):
            if cursors[s] > hwm[s]:
                hwm[s] = cursors[s]

    if any(hwm[2:]) and locality.available() is not None:
        hwm[2:] = [0, 0, 0, 0]
    hwm = [min(v, per_slot_cap) for v in hwm]
    total = sum(hwm)
    if total > total_cap > 0:
        hwm = [(v * total_cap) // total for v in hwm]
    return tuple(hwm)


def _run_isolated(payload: dict[str, Any], *, _seed_resolver=None,
                  _refs=None) -> dict[str, Any]:
    """One payload on a fresh session, errors folded into the standard envelope."""
    if isinstance(payload, dict) and isinstance(payload.get("cubins_b64"), list):
        # resolve_cubin_refs expands staged and compressed cubins in place, so the item gets a
        # list of its own: a batch keeps its items to the end, and would otherwise hold every
        # item's expanded cubin bytes until then rather than one item's at a time
        payload = dict(payload, cubins_b64=list(payload["cubins_b64"]))
    try:
        return evaluate_run_payload(payload, _seed_resolver=_seed_resolver,
                                    **({"_refs": _refs} if _refs is not None else {}))
    except WorkerPreemptedError:
        raise                     # the batch caller re-runs the item
    except Exception as exc:
        return _error_result(exc)


def _eval_in_group(torch, payload: dict[str, Any], state: _GroupState, *,
                   entries: list[int], timings: dict, _seed_resolver=None,
                   _refs=None) -> dict[str, Any]:
    """One payload on the shared session (built on first use); the caller
    owns fault isolation and closing it."""
    from ._session_bench import _timed
    from .dev import KernelSession

    plan = payload["plan"]
    remapped = _plan_with_item_cooperative(
        _remap_plan(plan, entries), payload)
    outputs_norm = _normalize_outputs(payload.get("outputs"))
    out_specs = [o["spec"] for o in outputs_norm]

    buffers = _PreparedItem(payload, outputs_norm, plan)
    from . import _page_side_run, _sm_side_run
    eval_timeout_f = buffers.timeout
    bench, ns_truth, per_step = buffers.execution_options(remapped, _refs)

    inputs: list = []
    failure = None
    restore_sms = lambda: None  # noqa: E731
    try:
        inputs, inputs_transform, input_digest = buffers.materialize(torch, timings)

        if state.session is None:
            with _timed(timings, "session_s"):
                state.session = _build_session(
                    KernelSession, payload,
                    kernel_source=list(state.sources),
                    plan=remapped,
                    outputs=out_specs,
                    defines=payload.get("defines"),
                    func_names=list(state.func_names),
                    kernel_scratch_mib=_coerce_scratch(
                        payload.get("kernel_scratch_mib")),
                    timeout=eval_timeout_f)
                if any(getattr(state, "arena_min_sizes", ())):
                    getattr(state.session, "set_arena_min_sizes", lambda _: None)(
                        state.arena_min_sizes)
            state.session_used = False
        session = state.session
        if hasattr(session, "set_outputs"):
            session.set_outputs(out_specs)
        elif hasattr(session, "outputs_arg"):
            session.outputs_arg = out_specs
        restore_sms = _bind_worker_num_sms(session)
        provenance = kernel_provenance(session, entries)

        cleared_whole = False
        if state.session_used:
            # the earlier item's kernel could have written any byte of any mapped arena slot:
            # this item finds them all zeroed, whatever the two layouts, as on a fresh session
            with _timed(timings, "arena_clear_s"):
                cleared_whole = bool(getattr(session, "_zero_arenas_whole", lambda: 0)())
        # before the bind, which may copy this item's inputs in and then refuse
        state.session_used = True

        ni, os_, n, ps_checked = buffers.bind(
            torch, session, inputs, remapped, ns_truth, _refs, timings,
            previous_places=getattr(session, "_buffer_places", None))

        # every reused item starts with zeroed outputs, whatever the plan says
        from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
        with _timed(timings, "init_outputs_s"):
            for i, (dt, _cnt) in enumerate(os_):
                if dt not in TORCH_DTYPE_TO_TYPESTR:
                    # _group_key should have isolated this; a copy-backed view's
                    # zero_() would silently not reach the arena
                    raise RuntimeError(
                        f"outputs[{i}]: dtype {dt} has no zero-copy VMM "
                        "view — grouped execution cannot guarantee "
                        "per-item output initialisation for it")
            views = session._current_outputs(os_)
            if not cleared_whole:
                # _zero_arenas_whole already zeroed and fenced every mapped arena slot and kept
                # placed buffer before bind, and bind only copied inputs or zeroed new allocations
                for view in views:
                    view.zero_()
            # scratch is addressable even at size zero: clear all of it
            session.zero_scratch()

        page_side_block = buffers.measure_page_side(
            torch, session, ps_checked, timings)
        sm_side_block = buffers.measure_sm_side(torch, session, timings)
        seeds, seed_echo, seed_profile = buffers.seed_outputs(
            torch, session, os_, timings, _seed_resolver,
            sync_in_seed_s=False, views=views)
        if torch.cuda.is_available() and (not cleared_whole or bool(seeds)):
            # the fence after grouped zero-fills and seeds, outside seed_s
            with _timed(seed_profile, "sync_s"):
                torch.cuda.synchronize()

        _scrub_before_launch(session, state, entries, os_, n, timings)

        try:
            return _sm_side_run.attach(_page_side_run.attach(_launch_and_report(
                torch, session, payload, plan=remapped, ni=ni, os_=os_, n=n,
                per_step=per_step,
                warm_plan=_warm_plan_of(payload, plan, entries),
                pre_plan=_pre_plan_of(payload, plan, entries),
                outputs_norm=outputs_norm, bench=bench,
                seeds=seeds, seed_echo=seed_echo,
                inputs_transform=inputs_transform, input_digest=input_digest,
                kernel_provenance=provenance, timings=timings,
                views=views,
                security_extra={"session_scope": "grouped_multi_kernel"},
                _seed_resolver=_seed_resolver, _refs=_refs), page_side_block), sm_side_block)
        except Exception as exc:
            _page_side_run.carry(exc, page_side_block)
            _sm_side_run.carry(exc, sm_side_block)
            raise
    except BaseException as exc:
        failure = exc
        note_seed_s(exc, timings)
        raise
    finally:
        restore_sms()
        unzeroed = zero_inputs(torch, inputs, timings)
        if unzeroed and failure is None:
            # this process could not zero its own memory: the item fails and its session goes,
            # as after any fault, rather than the group carrying on over it
            raise RuntimeError(unzeroed)
        if unzeroed:
            failure._kbox_teardown = unzeroed


def _scrub_before_launch(session, state: _GroupState, entries: list[int],
                         os_, n, timings: dict) -> None:
    """Clear what earlier items of the session left (_group_scrub): the
    globals of a module one of them launched, before this item's first
    launch of it, and every SM's shared and local memory, now."""
    from . import _group_scrub
    from ._session_bench import _timed
    fnvs = {_cubin_fnv(state.sources[e]): e for e in entries}
    resets = {}
    for fnv, e in fnvs.items():
        if fnv in state.launched:
            if fnv not in state.resets:
                state.resets[fnv] = _group_scrub.module_resets(state.sources[e])
            if state.resets[fnv]:
                resets[fnv] = state.resets[fnv]
    session._module_resets = resets
    index, num_sms, smem, threads = state.scrub
    if getattr(session, "worker_num_sms", None):
        # an exec_side domain runs the item's kernels on its own SMs only
        num_sms = int(session.worker_num_sms)
    try:
        with _timed(timings, "scrub_s"):
            # local first: its blocks' launch leaves bytes in the reserved shared memory the
            # shared poison then covers (416 words on the RTX 5070 the other way round)
            _group_scrub.scrub_local(session, index + 1, out_specs=os_, n=n,
                                     num_sms=num_sms, threads=threads)
            _group_scrub.scrub_shared(session, index, out_specs=os_, n=n,
                                      num_sms=num_sms, smem=smem)
    except WorkerPreemptedError:
        raise                   # the batch caller re-runs the whole call
    except Exception as exc:
        raise _ScrubFailed(f"{type(exc).__name__}: {exc}") from exc
    state.launched.update(fnvs)


class _ScrubFailed(RuntimeError):
    """A poison launch failed, not the item's own kernel."""


def _stuck_compare_left_session_clean(exc: BaseException, payload: dict[str, Any]) -> bool:
    """Whether a grouped item failed only because a compare could not run beside a stuck compare
    compile, leaving the shared session as clean as a passing item does. Not when its inputs could
    not be zeroed, nor when it set launch attributes: when an item raises,
    _launch_attrs.applied() sends their CLEAR and hides its failure. Launch attributes that cannot
    be read again count as set, so that item takes the fault path too."""
    if not isinstance(exc, CompareCompileStuck) or getattr(exc, "_kbox_teardown", None) is not None:
        return False
    from ._launch_attrs import KEY, normalize
    try:
        return normalize(payload.get(KEY)) is None  # as applied() reads it: then it sends no CLEAR
    except Exception:  # noqa: BLE001 - not known clean, so the fault path rather than a raise here
        return False


def _run_group_item(torch, payload: dict[str, Any], state: _GroupState, *,
                    entries: list[int],
                    prep_s: float | None = None, _seed_resolver=None,
                    _refs=None) -> dict[str, Any]:
    """Per-item timings around ``_eval_in_group``; exceptions propagate to
    the group loop. ``prep_s`` (cubin decode + FNV,
    before the item's window) is reported as ``group_prep_s``, outside the
    residual."""
    t0 = time.monotonic()
    timings: dict[str, Any] = {}
    if prep_s is not None:
        timings["group_prep_s"] = prep_s
    try:
        return _eval_in_group(torch, payload, state,
                              entries=entries, timings=timings,
                              _seed_resolver=_seed_resolver, _refs=_refs)
    finally:
        timings["container_total_s"] = round(time.monotonic() - t0, 4)
        timings["unattributed_s"] = _unattributed_s(
            timings, timings["container_total_s"])


def _close_group_session(state: _GroupState) -> tuple[bool, float]:
    """Destroy the shared session -> (destroyed confirmed, secs). A failing
    ``close()`` escalates to a forced worker kill and VMM release, and only a
    complete teardown counts."""
    t0 = time.monotonic()
    session, state.session = state.session, None
    try:
        session.close()
        # leaked arenas are not a completed teardown
        return (not isinstance(getattr(session, "_poisoned", None), str),
                round(time.monotonic() - t0, 4))
    except Exception:
        pass
    destroyed = False
    try:
        session._stop_worker(force=True)
        destroyed = True
    except Exception:
        pass
    try:
        session._free_vmm_chunks()
    except Exception:
        destroyed = False
    try:
        # close() failed, so release the placed buffers here
        getattr(session, "_free_placed_bufs", lambda: None)()
    except Exception:
        pass
    return destroyed, round(time.monotonic() - t0, 4)


def _run_group(torch, group_num: int, grec: dict, payloads: list,
               results: dict, *, _seed_resolver=None, _refs_ctx=None) -> None:
    """Run one contiguous state-equivalent group on one shared session.
    ``grec`` holds the cubins decoded once at partition time."""
    indices = grec["indices"]
    cubins_by_idx = grec["cubins"]
    # arch precheck before the session exists, so one bad cubin cannot poison the group
    live = []
    for idx in indices:
        try:
            _check_cubin_arch(torch, cubins_by_idx[idx])
        except Exception as exc:
            err = _error_result(exc)
            err["group"] = {"mode": "isolated",
                            "reason": "cubin_arch_mismatch"}
            results[idx] = err
        else:
            live.append(idx)
    if not live:
        return

    state = _GroupState()
    # load only the entries a live payload addresses, compacted in slot order
    used = sorted({slot for idx in live for slot in grec["entries"][idx]})
    compact = {slot: j for j, slot in enumerate(used)}
    for slot in used:
        cub, fn = grec["entry_list"][slot]
        state.sources.append(cub)
        state.func_names.append(fn)
    entries = {idx: [compact[slot] for slot in grec["entries"][idx]]
               for idx in live}
    from . import _group_scrub
    try:
        arch, num_sms, smem, threads = _group_scrub.device_shape(torch)
        scrub = _group_scrub.scrub_cubin(arch, _group_scrub.local_scrub_bytes(state.sources))
    except Exception as exc:
        # without the scrub an item could read what an earlier one left in
        # shared or local memory, so each runs on its own session
        reason = f"session scrub unavailable: {type(exc).__name__}: {exc}"[:300]
        for idx in live:
            pl = payloads[idx]
            res = _run_isolated(pl, **_kw(_seed_resolver=_seed_resolver,
                                          _refs=_refs_for(_refs_ctx, idx, pl)))
            res["group"] = {"mode": "isolated", "reason": "scrub_unavailable",
                            "detail": reason}
            results[idx] = res
        return
    state.scrub = (len(state.sources), num_sms, smem, threads)
    state.sources.extend((scrub, scrub))
    state.func_names.extend((_group_scrub.SCRUB_FUNC, _group_scrub.LOCAL_SCRUB_FUNC))
    state.arena_min_sizes = _estimate_group_arena_hwm(payloads, live, torch=torch)

    last_grouped = None
    for idx in live:
        pl = payloads[idx]
        if state.faulted:
            if state.destruction_failed:
                # an unconfirmed-dead session can perturb anything measured
                # after it: loud errors, never plausible numbers
                results[idx] = {
                    "kind": "run_cubin_result@1",
                    "ok": False,
                    "error": (
                        "RuntimeError: group session destruction "
                        "unconfirmed after an earlier fault; refusing "
                        "to measure the remainder of this group"),
                    "error_type": "RuntimeError",
                    "outputs": [],
                    "mode": "gpu_run_cubin_error",
                    "group": {"mode": "aborted_after_destroy_failure",
                              "group": group_num},
                }
                continue
            # after any fault the rest of the group runs isolated
            res = _run_isolated(pl, **_kw(_seed_resolver=_seed_resolver,
                                          _refs=_refs_for(_refs_ctx, idx, pl)))
            res["group"] = {"mode": "isolated_after_fault",
                            "group": group_num}
            results[idx] = res
            continue
        scrub_failed = None
        # scrub: _scrub_before_launch cleared what earlier items left
        grouped = {"mode": "grouped", "group": group_num, "scrub": True, "size": len(live),
                   "entry_base": entries[idx][0], "entries": list(entries[idx]),
                   "shared_entries": grec["shared"].get(idx, 0)}
        try:
            res = _run_group_item(torch, pl, state,
                                  entries=entries[idx],
                                  prep_s=grec["prep"].get(idx),
                                  _seed_resolver=_seed_resolver,
                                  _refs=_refs_for(_refs_ctx, idx, pl))
        except Exception as exc:
            if _stuck_compare_left_session_clean(exc, pl):
                # The kernel ran and the session is sound: only a compare could not run beside the
                # stuck compare compile. So this item alone fails, and the session and the group
                # go on, rather than each later item starting its own worker beside that compile.
                _attach_logs_to_exc(exc, state.session)     # its printf output, not the next's
                results[idx] = {**_error_result(exc), "group": grouped}
                last_grouped = idx                          # the last item that used the session
                continue
            # Destroy first: a raise while formatting the report must never
            # leave the poisoned session alive. The printf capture is taken
            # before the destroy.
            _attach_logs_to_exc(exc, state.session)
            destroyed = False
            destroyed_s = None
            if state.session is not None:
                destroyed, destroyed_s = _close_group_session(state)
                state.destruction_failed = not destroyed
            state.faulted = True
            if isinstance(exc, WorkerPreemptedError):
                # the batch caller re-runs the whole call
                raise
            if isinstance(exc, _ScrubFailed) and destroyed:
                # rerun below, once the traceback no longer holds this attempt's inputs
                scrub_failed = str(exc)[:300]
            else:
                err = _error_result(exc)
                err["group"] = {
                    "mode": "grouped", "group": group_num, "fault": True,
                    "session_destroyed": destroyed,
                    "session_destroyed_s": destroyed_s,
                }
                results[idx] = err
        else:
            res["group"] = grouped
            results[idx] = res
            last_grouped = idx
        if scrub_failed is not None:
            # the item never launched: it runs alone, as the rest of the group will
            res = _run_isolated(pl, **_kw(_seed_resolver=_seed_resolver,
                                          _refs=_refs_for(_refs_ctx, idx, pl)))
            res["group"] = {"mode": "isolated_after_fault", "group": group_num,
                            "reason": "scrub_failed", "detail": scrub_failed}
            results[idx] = res

    if state.session is not None:
        destroyed, teardown_s = _close_group_session(state)
        if last_grouped is not None:
            # outside the item's window and the residual
            results[last_grouped].setdefault("timings", {})["group_teardown_s"] = teardown_s
            if not destroyed:
                results[last_grouped]["group"]["teardown_failed"] = True


def _payload_uses_side_place(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    for key in ("inputs", "outputs"):
        for spec in payload.get(key) or ():
            if isinstance(spec, dict) and spec.get("place") is not None:
                place = str(spec["place"]).strip().lower()
                if place not in ("stripe", "both"):
                    return True
    return False


def _evaluate_grouped_objects(payloads: list, *, _seed_resolver=None,
                              _refs_ctx=None) -> list[dict[str, Any]]:
    """batch_session=True on already-decoded payload dicts: partition, execute, reassemble.

    Only contiguous equal-key payloads share a session. A run splits past
    _MAX_GROUP_ENTRIES or when a cubin's FNV hash is already in the group,
    unless the payload set ``share_identical_cubins`` and the bytes are
    identical: then it reuses the loaded entry (same module and arena
    pages), whose globals _group_scrub puts back before the item launches
    it; a module whose globals it cannot reset splits. A true hash collision always splits."""
    from . import _group_scrub
    from ._run_repeat import batch_reference_items
    # every item of a compare: one that names a reference, and the one it names
    compared = set()
    for i, pl in enumerate(payloads):
        named = batch_reference_items(pl) if isinstance(pl, dict) else ()
        if named:
            compared.update((i, *named))
    # Units in payload order: ("isolated", idx, reason) or ("group", grec).
    # Cubins are decoded once here and timed per item (group_prep_s).
    units: list = []
    cur = None
    for i, pl in enumerate(payloads):
        try:
            resolve_cubin_refs(pl)
        except Exception:
            # the isolated path re-raises the same error, keeping the text
            # the stale-staging retry matches
            units.append(("isolated", i, "cubin_ref_unresolved"))
            cur = None
            continue
        key, reason = _group_key(pl)
        if key is None:
            units.append(("isolated", i, reason))
            cur = None
            continue
        t0p = time.monotonic()
        cubins = [base64.b64decode(c) for c in pl["cubins_b64"]]
        fnvs = [_cubin_fnv(c) for c in cubins]
        # the box's own listing of a compare's cubins is prep too (carries_nothing)
        alone = _group_scrub.keeps_alone(cubins, pl, compared=i in compared)
        prep_s = round(time.monotonic() - t0p, 4)
        if alone is not None:
            units.append(("isolated", i, alone))
            cur = None
            continue
        share = bool(pl.get("share_identical_cubins", False))
        # reuse an entry only on opt-in with identical (bytes, func_name); a
        # hash match with other bytes is a collision and refuses the join
        plan_entries, n_new, n_shared, collision, dup = [], 0, 0, False, False
        if cur is not None and cur["key"] == key:
            for cub, fnv, fn in zip(cubins, fnvs, pl["func_names"]):
                hit = cur["by_fnv"].get(fnv)
                if hit is None:
                    plan_entries.append(None); n_new += 1
                    continue
                if hit[0] != cub:
                    collision = True
                    break
                if not share or not _group_scrub.shares_globals(cub, pl):
                    # a reused module keeps its globals, so it is shared
                    # only when the next item can have them reset
                    dup = True
                    break
                slot = cur["by_entry"].get((fnv, fn))
                if slot is None:
                    plan_entries.append(None); n_new += 1
                else:
                    plan_entries.append(slot); n_shared += 1
        joins = (cur is not None
                 and cur["key"] == key
                 and not collision and not dup
                 and len(cur["entry_list"]) + n_new <= _MAX_GROUP_ENTRIES)
        if not joins:
            cur = {"key": key, "indices": [], "cubins": {}, "prep": {},
                   "entry_list": [], "by_fnv": {}, "by_entry": {},
                   "entries": {}, "shared": {}}
            units.append(("group", cur))
            plan_entries, n_shared = [None] * len(cubins), 0
        entries = []
        for cub, fnv, fn, slot in zip(cubins, fnvs, pl["func_names"],
                                      plan_entries):
            if slot is None:
                slot = len(cur["entry_list"])
                cur["entry_list"].append((cub, fn))
                cur["by_fnv"].setdefault(fnv, (cub, slot))
                cur["by_entry"][(fnv, fn)] = slot
            entries.append(slot)
        cur["indices"].append(i)
        cur["cubins"][i] = cubins
        cur["entries"][i] = entries
        cur["shared"][i] = n_shared
        cur["prep"][i] = prep_s

    import torch
    if _refs_ctx is None:
        _refs_ctx = new_refs_ctx(payloads)
    finished = getattr(_seed_resolver, "item_finished", None)

    def _item_done(i):
        if finished is not None:
            finished(payloads[i])
        _note_reference_outcome(_refs_ctx, i, results[i])
    results: dict = _ItemProgress(len(payloads), on_done=_item_done)
    group_num = 0
    # Each unit builds its own session on a fresh worker, so a warm container's pool starts the
    # later units' workers now rather than one at a time behind each checkout. Only units whose
    # session takes its worker from the pool count (a group's session is built for its first item).
    # A batch of one such unit expects it too when an item is timed: the refill its checkout
    # would start (a worker's own CUDA context, 0.42 s on a B300) then waits for the batch's end,
    # where the benchmark had waited for it, since no worker may start beside timed samples.
    from ._worker_pool import KernelWorkerPool, default_worker_pool
    from .one_off_eval import takes_pooled_worker
    pool = default_worker_pool()
    pooled = 0 if pool is None else sum(
        takes_pooled_worker(payloads[u[1] if u[0] == "isolated" else u[1]["indices"][0]])
        for u in units)
    timed = any(isinstance(p, dict) and isinstance(p.get("benchmark"), dict) for p in payloads)
    expect_kw = {}
    if (pool is not None and (pooled > 1 or (pooled and timed))
            and isinstance(pool, KernelWorkerPool)):
        placed_indices = []
        for u in units:
            if u[0] == "isolated":
                idx = u[1]
                if takes_pooled_worker(payloads[idx]) and _payload_uses_side_place(payloads[idx]):
                    placed_indices.append(idx)
            else:
                idxs = u[1]["indices"]
                if idxs and takes_pooled_worker(payloads[idxs[0]]):
                    placed_indices.extend(i for i in idxs if _payload_uses_side_place(payloads[i]))
        if placed_indices:
            side_hwm = _estimate_group_arena_hwm(payloads, placed_indices, torch=torch)[2:]
            if any(side_hwm):
                expect_kw["side_arena_sizes"] = side_hwm
    with (pool.expect(pooled, **expect_kw) if pooled > 1 or (pooled and timed)
          else contextlib.nullcontext()):
        for unit in units:
            if unit[0] == "isolated":
                _, idx, reason = unit
                res = _run_isolated(payloads[idx],
                                    **_kw(_seed_resolver=_seed_resolver,
                                          _refs=_refs_for(_refs_ctx, idx, payloads[idx])))
                res["group"] = {"mode": "isolated", "reason": reason}
                results[idx] = res
            else:
                _run_group(torch, group_num, unit[1], payloads, results,
                           _seed_resolver=_seed_resolver, _refs_ctx=_refs_ctx)
                group_num += 1
    return [results[i] for i in range(len(payloads))]


def _evaluate_grouped(payloads_json: list, *, _seed_resolver=None,
                      _refs_ctx=None) -> list:
    """JSON wrapper over ``_evaluate_grouped_objects`` preserving size and JSON errors."""
    payloads = []
    for p in payloads_json:
        if isinstance(p, (str, bytes, bytearray)) \
                and len(p) > _MAX_RUN_PAYLOAD_BYTES:
            raise ValueError(
                f"run payload too large: {len(p)} bytes "
                f"(max {_MAX_RUN_PAYLOAD_BYTES})")
        payloads.append(json.loads(p))
    return [json.dumps(r) for r in _evaluate_grouped_objects(
        payloads, _seed_resolver=_seed_resolver, _refs_ctx=_refs_ctx)]


_DEFAULT_EVALUATE_RUN_PAYLOAD_JSON = evaluate_run_payload_json
_DEFAULT_EVALUATE_RUN_PAYLOADS_JSON = evaluate_run_payloads_json
_DEFAULT_EVALUATE_GROUPED = _evaluate_grouped
_DEFAULT_STAMP_SEED_MEMO = _stamp_seed_memo
_DEFAULT_BATCH_CLOCK_SNAPSHOT = _batch_clock_snapshot
_DEFAULT_ATTACH_BATCH_CLOCK_SNAPSHOT = attach_batch_clock_snapshot
