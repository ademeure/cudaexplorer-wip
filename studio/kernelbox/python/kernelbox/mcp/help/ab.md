run_cubin_batch A/B: two versions of a kernel in ONE call, the second
checked against the first on the GPU and both timed.

Worked A/B: the same kernel before (A) and after (B) an edit, on the same
seeded input, B's output compared BYTE FOR BYTE with A's on the GPU, both
timed. These are the arguments of ONE run_cubin_batch call (one dispatch,
one GPU); put the two cubins' base64 where the <...> are. `n` is what the
plan's `n` means (the item's n, default 1: set it). A re-runs once (runs
2) to prove it is deterministic; B names A as its reference::

    {"priority": "background", "items": [
      {"cubins": ["<A.cubin as base64>"], "func_names": ["scale"],
       "inputs": [{"dtype": "float32", "shape": [1048576],
                   "distribution": "randn"}],
       "seed": 1, "n": 1048576,
       "plan": {"constants": {"BLOCK": 256}, "steps": [
         {"kernel": 0, "grid": "(n + BLOCK - 1) // BLOCK", "block": "BLOCK",
          "params": [{"ptr": "input", "idx": 0}, {"ptr": "output", "idx": 0},
                     {"scalar": "float32", "value": 2.0},
                     {"scalar": "uint32", "expr": "n"}]}]},
       "outputs": [{"spec": "float32;n=1048576", "return": {"mode": "none"}}],
       "repeat": {"runs": 2, "outputs": [0]},
       "benchmark": {"benchtime": 0.5}},
      {"cubins": ["<B.cubin as base64>"], "func_names": ["scale"],
       "inputs": [{"dtype": "float32", "shape": [1048576],
                   "distribution": "randn"}],
       "seed": 1, "n": 1048576,
       "plan": {"constants": {"BLOCK": 256}, "steps": [
         {"kernel": 0, "grid": "(n + BLOCK - 1) // BLOCK", "block": "BLOCK",
          "params": [{"ptr": "input", "idx": 0}, {"ptr": "output", "idx": 0},
                     {"scalar": "float32", "value": 2.0},
                     {"scalar": "uint32", "expr": "n"}]}]},
       "outputs": [{"spec": "float32;n=1048576", "return": {"mode": "none"}}],
       "repeat": {"runs": 1, "outputs": [0], "reference": {"item": 0}},
       "benchmark": {"benchtime": 0.5}}
    ]}

Read it: results[0].repeat.stable true = A is deterministic (if not, no A/B
verdict means anything). results[1].repeat.wrong false and wrong_words 0 = B
wrote exactly A's bytes; a difference makes results[1].ok false and
first_wrong_run / wrong_words say how much. results[i].benchmark gives
median_us, mean_us and mean_ci95_us (the 95% interval of the mean). The
call is results[1].benchmark.vs_reference: call FASTER / SLOWER /
PARITY (within the noise) / INCONCLUSIVE, delta_pct (< 0 is faster),
noise_pct, launch_differs; kbox's A/B rule (remote_run.paired_verdict)
on one board (one gpu.uuid). call null says why. launch_differs true:
it compares the two plans, not one kernel at one launch. For source
kernels, replace cubins/func_names with kernel_source and add
"return_compiled": {"sass": "spans"} to see what each compiled to.

Within a tolerance: when B may round differently from A (a reordered
sum, a fused multiply-add), give B's reference a tolerance instead:
"repeat": {"runs": 1, "outputs": [0], "reference": {"item": 0, "atol":
1e-5, "rtol": 1e-4}}. results[1].repeat.tolerance.ok says whether every
element is within it, n_bad how many are not, max_abs / max_rel how far
apart the two are. To check two outputs of ONE plan against each other
(a fast kernel against a simple one), run each kernel as its own item
with the same inputs and seed, the simple one first, and name it as
the reference: no check kernel is needed.
