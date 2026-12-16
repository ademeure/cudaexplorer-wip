run_cubin / run_cubin_batch `numscope`: accuracy stats for the outputs
that carry `expected`. numscope is the repo's accuracy-analysis package;
KernelBox runs it on the GPU worker after readback, on the same bytes
the `expected` check compared.

numscope: true, or {"max_cases": 1..32 (default 8), "html": bool,
"bitwise": bool, "truth": {...} (below)}. false or absent: off. Any other key is refused at
submit. run_cubin_batch also takes a tool-level numscope: the default
for every item that names none (an item's own numscope, false
included, wins).

The result gains numscope = {"cases": [...], "cases_skipped": int}.
One case per output that has `expected` ("case": "outputs[i]", its
"ok", and "outputs": numscope's summary of that output). A float output
gets the ULP taxonomy: n, dtype, error categories with counts and
fractions, pathologies, ULP stats and percentiles, bits_correct,
within_ulp, bias_ulp (the mean signed ULP error, + = the output reads
high), rel percentiles, abs (the absolute error |out - truth|: max,
mean, p99, and "at": the max's index, pos, candidate and truth) and a
one-line headline. A ULP is the spacing of the output's dtype at the
truth's value. An
integer or bool output gets the exact compare (kind "exact", exact,
mismatch, mismatch_frac). Cases past max_cases are counted in
cases_skipped. An output past 16M elements reports a skip instead of
stats (the analysis holds several float64 copies on the host).

bitwise adds per case "bitwise": for each output, whether the two
buffers hold the same bits (n, n_mismatch, mismatch_frac, identical,
bit_dtype, first_mismatch: up to 8 element indices). It answers "same
bytes?", which the ULP stats do not, and has no size cap.

truth: {"item": k, "outputs"?: [i, ...]} (run_cubin_batch) takes batch
item k's first run as the truth: the bytes repeat.reference {item: k}
compares with on the GPU, so no volume return, promote_blob or second
dispatch. k must be an earlier item of the same call (one worker, one
GPU), with each compared output at the same index, dtype and element
count; run_cubin (one item) refuses it. Each output gets one truth per
case: an output with `expected` keeps it; without truth.outputs every
other output takes item k; naming an output that has `expected` is
refused. Each case says its truth ("truth": "expected" or "item k first
run"); a first-run case has no "ok" (it is no verdict). The block
echoes "truth": {"item", "outputs"}. If item k failed before its first
run, those cases go and the block's "error" says why; the item still
runs. A tool-level truth reaches item 0 too: give item 0 numscope false.
capabilities.run_cubin_numscope_truth says this server takes it; an
older GPU worker ignores it, and its block comes back as an error
(error_type NumscopeTruthNotHonoured). Every case reads the output's
first run, the bytes `expected` judged; past 16M elements a repeated or
benchmarked output needs the repeat's copy (in repeat.outputs), else its
case is an error saying the first-run bytes are not kept.

html stores ONE full numscope report (the first case with a pathology,
else the first case) as an artifact: numscope.artifact names it, read
it with artifact_read. Past 4 Mi (4,194,304) elements per output it
covers the first 4 Mi (flat order) and html_slice says so. html_error
says why there is none.

Without html, only aggregates leave the worker. The html report holds
values (actual and expected), the same data a run's outputs already
return, so numscope needs no admin tier. An analysis failure is reported inside the block ("error"
on the case); numscope never changes ok. Its time is
timings.numscope_s.

Where the truth comes from, first route first:
- another kernel in the same batch: truth {"item": k} (above), no copy
  and no second call;
- a run's volume return (returns/...): promote_blob {file} copies it to
  staging/ on the server, then name it as expected {"file": ...};
- `expected` in outputs[i] (kbox_help('run_cubin.outputs')): inline
  {"data_b64", "encoding"}; a seed pattern {"pattern", ...}; or
  {"file": "staging/<name>", "sha256"?}: bytes already on the task-store
  volume. A file must be a relative path under staging/ (no other
  directory, no symlink out of it); stage_blob uploads one from your
  machine and returns that path (staging/blob-<sha256>.bin).
An output with neither `expected` nor a truth item gets no case.

server_status.capabilities: run_cubin_numscope and
run_cubin_numscope_bitwise say this server takes the keys. The
load-bearing check is the result's numscope block: an older GPU worker
sends none, so a result without it has no stats.
