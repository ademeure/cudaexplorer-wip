run_cubin / run_cubin_batch `repeat`: the fuzz-verdict loop
(2026-09-19). {"runs": N <= 10000, "outputs": [i...],
"reference": {"item": k, "atol"?, "rtol"?, "judge"?: bool}?,
"digests": bool?}. After the first
run the plan is launched runs-1 more times, each from the same
buffers: before every run EVERY output (judged or not) is put
back to its seed or zeros, and the inputs are copied in again. A
stray word one rare run writes is gone before the next run: it
counts once. Cost: the output bytes once per run, device to device
from a snapshot when the outputs total at most 2 GiB; above that
there is no snapshot and every run writes zeros and the seeds
again (an inline or file seed crosses from the host each run).
Either way timings.repeat_restore_s; the input copy is in
repeat_launch_s. Only the judged outputs' first-run bytes are
kept for the compare (all of them for a reference item). Not reset: the L2 (an l2_start prep
is the first launch's only) and module __device__ state no step
"globals" op zeroes or writes. Each run is compared on the
GPU with run 0 (unstable_runs / unstable_words) and, with a
reference, with an EARLIER item k of the SAME batch call
(wrong_runs / wrong_words / first_run_wrong_words /
first_wrong_run / wrong; ok goes false). `outputs` is required
when every return mode is none. The reference compare reads only
the outputs this item judges, and pairs them by index: item k must
have each of them, but the two items may have different output
counts (when this item has 2 outputs and item k has 1, give this
item "outputs": [0]). If this item judges an output index that
item k does not have, the call is refused when it is submitted,
before it queues. On a box that groups items, this item and item k
each run in a session of their own (group.reason "reference_pair"),
about 0.25 s each, so neither can read the local or shared memory
the other left, unless the box proves from the cubins that nothing
can carry over. "own_session": false skips that check and lets them
share: send it only when you have proved the same. A plan that hands a kernel worker scratch
({"ptr": "scratch"} or a tma_desc of kind "scratch") cannot be
repeated, since nothing puts scratch back between runs: that call
is refused at submit too. Plan steps take "globals":
[{"name": sym, "zero": true} | {"name", "write": {"input": i,
"nbytes": n}} | {"name", "read": n}] — zero / write / read a
module __device__ symbol per launch (reads join the verdict under
repeat.globals, keyed name or name#step) — and "background":
true (launched on the worker's second stream, not waited; the
payload's background_stop {"output": i} fills that output with
0x01 after every launch of the plan and joins both streams: a
co-resident noise kernel polls it).

WITHIN A TOLERANCE. By default the reference compare is byte for
byte. Add "atol" and/or "rtol" (finite numbers >= 0; the other one
is 0) to the reference to judge float outputs within a tolerance.
The reference item's output must have the same element type as
this item's: int32 against float32, or bfloat16 against float16,
is refused before the item runs. Values are compared in float64.
An element passes when its bytes equal the reference's, or when
both are finite and |got - ref| <= atol + rtol * |ref|. NaN equals
NaN only when the bytes are equal; +0 equals -0; inf equals only
the same inf; a NaN or inf against anything else fails at any
tolerance (a -inf masked score against a 0 is a bad element). For
float64 outputs, two finite numbers whose difference overflows
(-1e308 against 1e308) fail at any tolerance unless the bytes are
equal. The
result adds repeat.tolerance = {atol, rtol, ok, n_bad, bad_runs,
max_abs, max_rel, first_bad_run}, keyed by judged output: n_bad =
the most failing elements in one run, bad_runs = runs with any,
max_abs / max_rel = the largest differences over pairs that are
both finite (max_rel divides by max(|ref|, 1e-30); a ratio past
the float range reads 1.8e308). wrong, ok and first_wrong_run
follow the tolerance (first_wrong_run = first_bad_run, or an
earlier run whose module-global reads differ); wrong_runs,
wrong_words, first_run_wrong_words and wrong_words_runs still
count the words whose bytes differ, so they may be non-zero on a
result that passes. The server puts tolerance (ok first), wrong and
byte_counts (that sentence) at the head of the block, and the
compact line says "tol ok max_abs 3.9e-3" or "tol FAIL n_bad N".
An integer judged output is refused (leave it
out of "outputs"). No output size is refused: a large output is
judged in slices. server_status.capabilities:
run_cubin_repeat_tolerance says this server checks for it; the
compare itself runs on the GPU worker, which is deployed apart from
the server. A worker older than the server compares bytes and
sends no repeat.tolerance: the server turns that item into ok
false, error_type RepeatToleranceNotJudged (its byte verdict stays
under repeat). Never read a result without repeat.tolerance as a
tolerance verdict.

STATS ONLY. Add "judge": false to the reference to get the numbers
without a verdict: {"item": 0, "judge": false} or {"item": 0,
"judge": false, "atol": 1e-4}. repeat.tolerance comes back as above
(n_bad at the given atol / rtol, 0 and 0 when absent: every element
whose value differs), with judged: false and no ok. Any n_bad also
leaves benchmark.vs_reference with call null (a faster wrong kernel is
not faster): give an atol every element fits to keep the call. The item is not
judged: the result has no wrong and no first_wrong_run, ok does not
follow the compare, and repeat.note says "not judged". wrong_runs and
wrong_words still count differing bytes. The type rules are those of
atol / rtol (float outputs, the same element type). judge must be true
or false; true is the default. server_status.capabilities:
run_cubin_repeat_reference_judge. A GPU worker older than the server
refuses the key or judges the item: the server turns that item into ok
false, error_type RepeatReferenceJudged.

Worked example: does a fast kernel match a simple one within 1e-4?
Run each as its own item of ONE run_cubin_batch call, with the same
inputs, seed and n, the simple one first:
  items[0]: the simple kernel, "repeat": {"runs": 1, "outputs": [0]}
  items[1]: the fast kernel, "repeat": {"runs": 1, "outputs": [0],
            "reference": {"item": 0, "atol": 1e-4, "rtol": 1e-4}}
Read results[1].repeat.tolerance: ok true = every element is within
1e-4 + 1e-4 * |ref|; n_bad and max_abs say how far it is when not.
This replaces a check kernel that diffs two outputs of one plan.

THE ECHO. result.repeat.runs says what RAN. A result without a
`repeat` key, or with the wrong `runs`, is a server that did not
do it — REFUSE it (a 2026-09-19 server ignored the key and one
launch was read as 200). Unknown item or payload keys are
refused. server_status.capabilities: run_cubin_repeat,
run_cubin_repeat_reference, run_cubin_repeat_digests,
run_cubin_repeat_restore_all, run_cubin_plan_globals,
run_cubin_background_step. A server without
run_cubin_repeat_restore_all (before 2026-09-30) restored only the
outputs whose bytes its FIRST run changed (result.repeat.
restored_outputs): a word a later run wrote into another output
stayed, and every run after it counted as wrong. There, make the
first run change a byte of every output a later run may write (a
non-zero marker word; storing zeros to a zeroed buffer is not a
change). One worker session per call needs identical inputs across the items (put
the seeds inside one item as several inputs/outputs/steps).
