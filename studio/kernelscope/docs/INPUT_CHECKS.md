# Input checks: a compare on random seeds and with NaN and Inf

A compare run judges the kernel against its reference on the compare's own inputs. Input checks
also judge it on a few fresh random inputs, and on one input set that holds a few NaN, +Inf and
-Inf values. They need no extra dispatch, because every input set is one more pair of items in
the compare's own dispatch.

## What runs

- **Your inputs.** The compare's own pair runs exactly as it would without the checks. It is the
  only pair that is timed (with its ABBA rounds), and it is the pair whose outputs are
  previewed, saved to the .h5 and kept as side 0 for the next compare.
- **Random seeds.** There are `seeds` further pairs (default 3, at most 16). Each gives every
  buffer with a seeded fill (`randn`, `rand` or `randbytes`) a fresh seed, and keeps that fill's
  distribution and salt. Seed k is the starting seed plus k. When no starting seed is given, a
  fresh one is drawn for every run.
- **NaN and Inf.** When `nonfinite` is above 0 (default 3, at most 96), one more pair runs on the
  next seed. KernelBox then writes that many values, cycling through NaN, +Inf and -Inf, into
  each generated floating-point buffer (f16, bf16, f32 or f64) after its fill. The values go at
  seeded positions, and both sides get the same ones. Zero-filled buffers (outputs) and captured
  data get none.

Seeding and NaN and Inf placement follow each buffer's fill, not its role. That is because a role
comes from the C type, and a non-const pointer is often an input.

The further sets read nothing back, because the GPU server judges every element of each, so they
spend none of the dispatch's readback budget.
Each further set also loads its modules afresh and is not timed, so a kernel's `__device__` state
never carries over from an earlier set. That costs about 0.6 s per set on a warm B300, so
the defaults (3 seeds and the NaN and Inf set) add about 2.5 s to a compare.

## The verdict

- **Every element.** KernelBox compares every element of every judged output of each pair
  against that pair's side 0 (`outputs[].reference`). It uses the one definition of close,
  `_run_returns.compare_tensors`: NaN agrees only with NaN, an infinity only with the same
  infinity, and every other element must be within the tolerance.
- **Passing.** An output counts as judged on a set when it was compared element by element:
  read back whole, judged whole on the GPU server, or equal to the last bit by its whole-buffer
  digests. Each set then gets one of three results:
  - It **fails** when any judged output fails, or the GPU server reports that the kernel's run
    on it failed (a fault, a hang or a launch error).
  - It is **not checked** in these cases, provided nothing failed: some output could not be
    judged (for example, the reference's copy did not fit in GPU memory), the side it is
    compared against did not run on it, the GPU service ran nothing of the kernel (a worker that
    did not start, a refused payload), or the serve could not confirm the kernel's result (for
    example, a missing echo).
    Such a set is named, never counted as a pass, and never fails the run.
  - Otherwise it **passes**.

  The run fails when any further set fails. Otherwise the compare's own verdict stands.
- **The reply.** `verdict.input_checks` lists every set with its `label` ("your inputs",
  "seed 123", "NaN and Inf (seed 126)"), whether it passed (`true`, `false`, or `null` for not
  checked) and why, the outputs it could not judge (`unjudged`), and its compare rows. It also
  lists the `failed` and `unchecked` labels and any notes.
- **The Overview note.** It leads with what a reader must not miss, because a narrow pane cuts
  the note after about 20 characters. It reads, for example, "all 5 input sets pass, every
  element compared on each", "1 of 5 input sets fail: NaN and Inf (seed 126)", "1 not checked
  (seed 125), 4 of 5 input sets pass: why", "no NaN and Inf set: why; all 4 input sets pass, …",
  or the compare's own note followed by "; 1 of 5 input sets not checked: why".

## Running one set

A compare keeps the data of only one set, so a failure on seed 123 has nothing to look at. To see
it, run that set alone: send `{"only": {"seed": 123}}`, or `{"only": {"seed": 126, "nonfinite": 3}}`
for the NaN and Inf set. The set then is the run's own inputs. Both sides run on it and nothing
else runs, so the .h5, the NumScope report, the reply's outputs and every difference view hold its
data, and the reply's `input_set` names it. A kept reference result for the same seed can stand in,
so an edit loop on one seed costs what a plain compare costs. An untimed lone pair also asks for one
grouped session when its sides may share a context, so the pair loads two modules in one context.

A set that cannot run refuses with `input_set_refused` rather than running other inputs: the inputs
are captured, the plan fixes the expected outputs, a buffer is packed, the run is an export, no
input takes a seed, or the GPU server cannot write NaN and Inf. `only` needs no compare, because
"debug the fault" keeps the set and turns the compare off.

Every compare's reply and .h5 name the set their data comes from: `input_set` is `{label, only}` or
`{label: "your inputs", others}` in the reply, and the attributes `input_set` and
`input_sets_other` in the file. The H5 pane and the NumScope report say the same in their headers.

## When the checks turn themselves off

The compare runs as before, and the note says why, when any of these holds:

- the inputs are captured;
- the plan fixes the expected outputs;
- a buffer is packed (its members cannot be judged whole);
- the run is an export;
- the compare judges no output against the reference;
- the predicate pins a ULP or exact-% statistic, which numscope measures on read-back values;
- the GPU server is older and cannot compare whole buffers (`run_cubin_reference_compare`).

A GPU server that cannot write NaN and Inf (`run_cubin_seed_nonfinite`) runs the random seeds
without the NaN and Inf set, and the note says so.

A worker timeout fails a further set only when its error names the actual `RUN` request
(`worker_request: "RUN"`). A setup timeout, an ambiguous batch timeout, or an older worker's
timeout without that identity leaves the set not checked; none proves the kernel hung.

Random seeds are skipped when no buffer takes a seed. The NaN and Inf set is skipped when no buffer
has a generated floating-point fill. A malformed count refuses the request.

## A timed compare

A timed compare runs the same input sets as any compare, and only its own pair is timed, with its
ABBA rounds. That holds for a Time press on a patched kernel and for the vs-ref strip. The further
sets need the run compare, so the strip no longer times through `bench_pair` unless the compare
checks your inputs alone (both counts at 0, or "your inputs" in the dropdown). The two sides are
still timed by rounds in one dispatch, and the hover of the strip's perf chip says "not timed as a
pair". The strip names what its verdict covers: the set it ran, "5 input sets", or "your inputs
alone". A launch that reads an output back nothing cannot run the further sets, so the strip times
it as a pair, with `input_checks: {off: why}` in the reply. A failing set removes the speed call,
as a failing output does. So do the two things a pair holds on: a reference that fails today's
`[expected]`, and sides that chained different launches per sample (`pair_launches_differ`). A set
the run could not judge is never counted as checked, so the strip says "1 of 5 input sets, 4 not
checked".

A Pair card in the Timing tab (`bench_pair`) and a `ref_compare` or `sassrun` request with no
`input_checks` still judge your inputs alone, and the card's outputs mark says "on your inputs".

## Where to set them

- **On the page:** the Run settings "Random seeds to check" and "NaN and Inf values to check"
  apply to every compare, the vs-ref strip's included (`LaunchRules.inputChecksOf`). Set both
  to 0 to compare your inputs only. The dropdown beside the compare choice, shown only while there
  is a compare, picks several seeds (the default), your inputs, or one set by its number, and the
  seed field beside it picks one seed you type (`only: {seed}`; empty goes back to several seeds).
  Each seeded fill takes its values from the seed, so the same seed gives the same inputs. A failed
  set's line has "run only this seed", which picks that set and runs it, turning the compare choice
  back on if it was none. A pick lasts per kernel
  until the page reloads, because it narrows what a compare proves.
- **Through HTTP and MCP:** `sassrun` (MCP `run`, with `compare: true`) and `ref_compare` take
  `input_checks: {seeds, nonfinite, seed}`. An empty object means the defaults, and an absent
  one means no checks. Both also take `input_checks: {only: {seed, nonfinite?}}`.

The code is in `serve/run/input_checks.py:prepare`, `serve/run/input_checks.py:judge`,
`serve/run/execute.py:_execute_prepared_launch` and `mcp_dispatch.py:run_cubin_batch_mcp`, and in
KernelBox's `_run_buffers.py:_apply_output_seeds` and `_seed_nonfinite.py`.
