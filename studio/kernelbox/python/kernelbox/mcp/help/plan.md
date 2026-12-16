A declarative launch plan (JSON) for run_cubin / profile_cubin items.
No Python is executed — only safe arithmetic on these variables:
  n        the item's `n` argument (default 1) in run_cubin and
           run_cubin_batch: SET IT, it is not the first input's size
  rows     shape[0] of first input
  cols     shape[1] of first input (1 if 1D)
  ndim     number of dimensions
  num_sms  SM count of the GPU the plan runs on (persistent-grid sizing)
  + any key in "constants"

Example plan:
{
  "constants": {"BLOCK": 256},
  "steps": [
    {
      "kernel": 0,
      "grid": "(n + BLOCK - 1) // BLOCK",
      "block": "BLOCK",
      "params": [
        {"ptr": "input", "idx": 0},
        {"ptr": "output", "idx": 0},
        {"scalar": "uint32", "expr": "n"}
      ]
    }
  ]
}

Param types:
  {"ptr": "input"|"output"|"scratch", "idx": 0, "offset": 0}
  {"scalar": "uint32"|"float32"|..., "expr": "n"} or {"scalar": ..., "value": 42}
  {"gpu_id": "uint32"} or {"num_gpu": "uint32"}
    The device's zero-based ordinal or the actual participating device count.
    Both accept int32, uint32, int64 and uint64.
  {"tma_desc": {"kind": "output", "index": 0, "dtype": "uint8",
                "shape": [...], "box_shape": [...], "strides": [...],
                "swizzle": 3, "offset": 0}}
    a CUtensorMap the worker encodes at launch against buffer
    (kind, index), innermost dimension first, strides in bytes. "offset"
    (capability run_cubin_tma_offset) starts the tensor that many bytes
    into the buffer, so several maps share one buffer: a multiple of 16
    (32 with interleave 32B), and offset + reach must fit the buffer
    (reach = element bytes x shape[0] + sum((shape[i] - 1) x
    strides[i - 1])). A worker without the capability ignores the key and
    encodes at the base, so check it first; the result echoes
    "tma_offset_maps" (how many maps it encoded at an offset). A tensor
    map forces the kernelParams launch, which holds at most 64 params.
  {"bytes": "<base64>"}
    copied into the parameter buffer verbatim, with no padding (a
    captured parameter buffer replays as bytes rows with ptr rows at its
    8-aligned address fields)

Params per step: at most server_status capabilities.max_plan_step_params
(256; a server without the key takes 64). A step that launches through the
kernelParams path, which a tma_desc param or "cooperative": true forces,
takes at most 64.

Scratch params require allocating user scratch with kernel_scratch_mib > 0
on the item. The scratch size is in MiB and defaults to 0.

Multi-GPU selection lives beside steps in the plan. A fixed server uses device
0 by default. A gpu_id or num_gpu parameter implies all available devices,
up to 8, unless gpu_count is explicit. Set multi_gpu=false to use only device 0.
Set multi_gpu=true to enable multiple devices explicitly. gpu_count accepts
an integer 1..8 or "auto"; an exact count fails if it is unavailable.

Modal always defaults to one GPU, including plans with GPU constants. To
allocate more, set multi_gpu=true. With no explicit count, or gpu_count="auto",
Modal allocates 2 GPUs. For example:
  {"multi_gpu": true, "gpu_count": 2, "steps": [...]}
Every buffer starts identically on each device, at addresses 1 TiB apart.
Only GPU 0 supplies checked outputs and timings; the item key
"per_gpu_readback" also returns every GPU's copy of each output
(kbox_help("run_cubin")). NCU multi-GPU replay is currently unsupported.
Physical side placement applies to each replica.

Optional per-step flag "cooperative": true launches that step cooperatively,
which is what makes cooperative_groups::this_grid().sync() a real grid
barrier. Size such a grid as blocks_per_sm * num_sms. See
kbox_help("cooperative").

Optional per-step flag "clear_outputs" zeroes every output before that step.
The default is true for step 0 and false for later steps, so an output one
step writes and the next reads as an intermediate survives between them.
An output with a seed (any seed but {"fill": "zeros"} or the "zero"
pattern; an input sent as a seeded output, as KernelScope's export does,
is one) keeps it: when any output has one, the default on step 0 does not
clear, and an output with no seed still starts every run, repeat runs
too, at zero. An explicit "clear_outputs": true zeroes every
output, seeds too; the result's "warnings" then name the step and the
seeded outputs.
In a benchmark, every warmup launch and timed sample of a plan that
does not clear starts from the item's start state too: a seeded output
the plan writes gets its seed again before it (outside the timed
window), and, when the seed turned step 0's default clear off, an
output with no seed gets zeros (an explicit "clear_outputs": false
leaves those as the launch before left them, as it always did). The
launches 2..N of one sample (benchmark.launches N > 1) run back to
back, with nothing between them: when the plan writes a seeded output,
launches "auto" picks 1, and an explicit N > 1 keeps its timings but
not as checked (benchmark.verify.ok null; verify.unchecked and
benchmark.seed_note say why).

Item key "per_step_dispatch" (default: true when the plan has more than
one step, false for one step) sets how the first run and each repeat run
send the plan to the GPU. It never changes what a step computes:
  true   each step is its own request. The host waits for a step to
         finish before it sends the next one (a "background" step
         excepted: it returns at once), and copies the inputs into the
         arena again before every step, so a step that writes an input
         does not pass that write to the next step.
  false  the whole plan goes out as one request. The steps queue back to
         back, with no host wait between them (only after the last step,
         or after a step with "sync": true). A "background" step runs on
         the worker's second stream; the others share one stream.
clear_outputs means the same either way. It does not change benchmark
timing: benchmark always times the whole plan as one request. A
"background" step overlaps the steps after it either way; only under false
can it also overlap steps queued before it (under true those have
finished). Items that differ in it never share a session in a batch.

Expressions: + - * // % ** min() max() abs() and ternary (a if cond else b)

A KernelScope TOML launch plan (args by parameter name, fills, shapes) is
not this format: it binds names from the kernel's .cu, which this server
never sees. KernelScope converts it: its tool run {name, function,
dry_run: "submit"} (max_bytes: 0 for the whole cubin, or cubins: "ref")
returns that launch as the item submit_cubin_batch and run_cubin_batch
take as they are (its submit is {items, gpu_type}; cubins: "ref" ships
staged cubin refs instead of the bytes; without either, a large cubin's
bytes are left out of the reply). See examples/scale.json in the checkout for
a complete run_cubin request you can pass to cx.py.
