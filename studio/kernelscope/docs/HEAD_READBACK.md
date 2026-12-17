# Head readback

## What it is

The **save line** at the foot of the Execution pane's Overview (always
open, under the values; each choice names what it resolves to for the plan
on screen, [OUTPUT_PANE.md](OUTPUT_PANE.md) "Buffer values in Overview") defaults to
the plan's per-buffer readback counts, and saves the first 65,536 values
(`abi.READBACK_ELEMS`) of each buffer the plan gives no count. Inputs and outputs each offer the default,
**Off**, and explicit element counts or percentages. **Keep whole buffers
in the run's H5** (the save line's "whole", Settings' "Full buffers in H5") is a separate Auto/On/Off
selector, defaulting to **Off**, so saving input and output values "just in case" is opt-in.
Off reads a run exactly as Auto does: the same returns, glimpses, budget cut,
early-run collection, digests and verdicts, so it is never refused (`readback.resolve_storage`). The
one difference is that no Off return takes the head form, so KernelBox stages no rest of any buffer,
the `.h5` keeps only what comes back, and nothing waits to be fetched or can be lost
(`readback.stages_rest`, `mcp_exec.build_run_item`'s `stage_rest`). Where Auto keeps a 10-value glimpse of a buffer and stages the rest, Off keeps the
glimpse alone. An Off request collects only an early run that also ran Off, and an Off early run
serves only an Off request (`readback.early_storage_serves`), so no rest another setting staged
reaches an Off run's `.h5`. Auto retains
full buffers only when all buffer allocations combined are **less than
1 MiB**; at or above 1 MiB it copies only the selected values. The threshold
includes inputs, outputs, and buffers with readback off. Packed groups count
once at their full allocation size, including gaps. On and Off override it.
`webui/settings.js` holds the default and `webui/launchrules.js` falls back to
the same value; a request that names no `readback_storage` (MCP, HTTP) still
takes `"auto"`, below.

With retention off past 1 MiB, where Auto selects, requesting 10 float32
values copies only 40 bytes from the GPU and skips the full-buffer hash.
Where Auto reads whole, Off reads and hashes whole too, but nothing beyond
the readback values is staged for later H5 access. Buffers whose readback is off
incur no return copy or hash.
Expected-output checks still inspect the full expected output independently.

The default window, as the serve applies it: the request names
`readback_elements` side `"plan"`, and `launch/args.py:resolve_args` marks each
buffer on that side the plan leaves unsized `read_back_default`, at
`min(count, 65,536)`. A buffer whose count a plan or an args override resizes
takes the window of its new count, unless the request names that buffer's
`read_back` itself. It neither cuts such a buffer to fit nor counts it in the
budget there, because only the dispatch knows the storage and the worker.
`serve/run/readback.py:settle_default_window` then settles it. A plain
head-mode run whose storage keeps whole buffers (On, or Auto under 1 MiB)
still sends it as the 10-value glimpse and stages the whole buffer, so the
`.h5` holds every element once opened. A packed buffer never takes that
glimpse, because its group's one return is its readback and nothing is staged
whole. Every other run keeps the window as asked, and it is never shrunk to a glimpse.

A run is never refused for its readback size. When the result would pass the
result-leg budget (`abi.py:readback_total_bytes`: 64 MiB, or 8 MiB behind Modal's web front,
[KBOX_BOUNDARY.md](KBOX_BOUNDARY.md); both sides of a compare and every GPU's copies counted),
`serve/run/readback.py:cut_to_budget` cuts the readback to fit, in this order. Where the storage
keeps whole buffers behind a glimpse, buffers first come back as a glimpse with the rest staged
(`serve/run/readback.py:_stage_to_budget`), so the `.h5` still holds them whole once opened. Then
every GPU's copies give way, then the inputs before the outputs, and on each side a capture nobody
asked for before an asked one (`launch/args.py:cut_readback`). A buffer the host judges against an
expected gives way last, and its verdict judges the values that came back (its `numel`). One
buffer never brings back more than the per-buffer cap or the budget in bytes
(`launch/args.py:cap_to_buffer`). The run's reply carries `readback_cut`
(`serve/run/readback.py:cut_of`): the most each side kept and one sentence, for example "Kept the
first 52,428 values of each output, to fit the 8 MiB a run brings back." A plain run's reply
carries the glimpse of a default-window buffer while its `.h5` holds the window
(`trim_default_values`, the same rule `trim_compare_values` applies to a compare). A request that
names no `readback_elements` (an MCP agent, an HTTP client, kbox) keeps its derived captures, as
it did before the save line's picks (`serve/run/prepare.py:_launch_arguments`). Each buffer
brings back the `read_back` the request's own `args` name, else the plan's `readback` as
written, else its first 65,536 values (`abi.py:derive_args`), and the reply carries those
values. On a head-mode run (the default `readback: "head"`, not a compare, on a worker with the
head form) a capture nobody asked for comes back as the 10-value glimpse instead. Where the
storage keeps whole buffers (On, or Auto under 1 MiB of buffers) the whole buffer is staged
behind the glimpse, so the `.h5` holds every element once opened. Under Off, which takes the same
glimpse where Auto does, or Auto with 1 MiB of buffers or more, nothing is staged, so the glimpse is
all the run keeps. Under `capture:
outputs` each input keeps only its glimpse. Past the budget these captures are cut in the order
above.

`/api/readback_preview` (`serve/readback_preview.py:_op_readback_preview`)
answers what the next run would save, executing nothing: each buffer's count
and bytes, the result leg against the budget, what was cut to fit it (`cut`, as
the run's `readback_cut` says it), and the same for every choice of the save
settings. It runs the steps above on a dry copy of the request, so it cannot
disagree with the run. The page's save line draws only from it. It prepares the plan's own
readback with prepare's readback gates off (`prepare_launch(readback_gates=False)`)
and replays every pick from there, so every pick is answered with what it keeps, even when the
plan's own readback is over the budget. A request that names no picks is answered as it runs,
with its derived captures: each storage choice is that request with the storage, each pick is
what a client that sends it gets, and its `picks` name no side. The file's size counts every dataset the writer keeps: beside each output with a reference
(the plan's expected, else a compare's other side) that reference and both
differences, at the dtypes the writer keeps them (`serve/run_h5.py:ref_dtype`,
`diff_abs_dtype`; an expected's dataset dtype rides in the run's args), and `run_h5.write_run_h5` keeps all of an output it read back,
expected or not. The preview only reads: a reference preview does not wait for
a twin's build, because that wait deletes a mark past its deadline.

API: `readback_elements: {inputs: "plan", outputs: "10"}` controls counts
(each `plan`, an element count per buffer such as `"4096"`, or a percent of
each buffer such as `"25%"`, a side's pick applying to every buffer on it;
a buffer's own name takes a pick of its own, as in
`{inputs: "0", stamps: "100%"}`; `abi.READBACK_PICK_DOC` is the one wording, used
by the validator's refusal and the op schema; the UI offers `10`, `4096`,
`65536`, `25%`, `100%`). A selection over a limit is cut to fit as above,
and the reply's `readback_cut` says what was kept; the whole-buffer routes
need no readback (the run's `digests`, `same_as`, `compare`). When a run's
`readback_truncated` rows appear, `h5_elements` is what the `.h5` holds now
and `stored_elements` what it grows to: `h5_meta`, `h5_slice`, `h5_stats`,
`h5_diff` and `h5_accuracy` page the stored bytes home before they read, and
`h5_diff` and `h5_accuracy` say `partial` when a dataset is still shorter than
its buffer;
`readback_storage: "auto"` selects by the combined size, as the save line's
Auto does, and is the API default for every caller, MCP and HTTP as well as
the page. Under
`"auto"` a run whose buffers total 1 MiB or more (`mcp_exec.AUTO_WHOLE_BYTES`)
reads back only the selected elements, sliced on the GPU and unhashed, so a
buffer that comes back only in part has a null digest and the run cannot be
a `same_as` baseline (a buffer that comes back whole through a volume return
still has one). `"auto"` selects only where that is known to work
(`mcp_exec.auto_whole_reason`): on a KernelBox that does not advertise
`run_cubin_return_bounded`, an older or bring-your-own one, or whose
capability probe went unanswered, it reads every buffer whole, as every run
did before; so does a compare on a KernelBox without
`run_cubin_reference_compare`, so that whole-buffer digests still decide its
equality. `"selected"` (the page's Off) reads exactly as `"auto"` does, so it
is never refused, but its dispatch stages no rest of any buffer, so its `.h5`
keeps only what comes back. `mcp_exec`'s own
dispatch storage `"selected"`, which a serve request no longer reaches, still
always bounds. `"full"` keeps the retention policy below and hashes every
buffer whole, which costs seconds for GiB buffers.

A dry run and the readback preview never decide `"auto"` past 1 MiB, because
the run decides it from the capabilities it reads when it starts, and any
cached answer can be stale either way: a run asks a cached "no" again, and a
KernelBox can stop bounding returns after the cache was filled. Their `"auto"`
is undecided, whatever the cache holds. A dry run's reply says
`used: "auto"` with `undecided: true`, a `hint` of what the last capabilities
known would make of it (`"selected"` or `"full"`, absent with none cached), and
a note that the run decides it and that `readback_storage: "full"` keeps every
buffer whole either way. The hint weighs the same sides as the undecided
`"auto"`, a compare's larger one. A dry `same_as` run with an explicit
`"auto"` is refused in the run's own words (`same_as_unusable`) where the hint
says the run would select, and with nothing cached its note says that a
`same_as` run needs whole buffers, which `"full"` guarantees. The preview
shows the storage setting as asked, marks its Auto choice and the answer
`undecided`, and the page says "up to" and "decided when the run starts".
Below 1 MiB `"auto"` keeps every buffer whole on any KernelBox, and `"full"`
is the request's own, so those answers stay decided on any cache. A
`"selected"` reads as `"auto"` does, so a dry run's reply says `used: "auto"`
where Auto's is undecided, but whichever way the run goes its `.h5` keeps only
what comes back, so no reply calls it undecided: the dry run's note says what
Off keeps (`readback.OFF_NOTE`), and the preview prices it on Auto's ways with
only what comes back saved (`readback.saves_of`). Where those ways keep
different counts, the answer says `kept_differ` and `saved_differ`, and the
save line says the sizes as the most ("up to", "at most"). A decided Off is
also priced with head returns and without, unless the cache says the
KernelBox has them, because a head return shrinks a derived capture to its
glimpse and Off stages nothing behind it, and the run asks a cached "no"
again (`readback._shapes`).

An undecided Auto is priced at the most of the ways the run may go
(`readback._shapes`), buffer by buffer and size by size: every buffer whole,
only the selected elements on a KernelBox that bounds returns, and the same on
a KernelBox without head returns, because a head return keeps a 10-value
glimpse of a derived capture when the run ends, where any other keeps the
capture. Every way is priced on the most capable KernelBox
(`mcp_exec.UNKNOWN_CAPS`: head returns whose rest the serve fetches, volume
returns for a pack group past the inline threshold, and bounded returns)
joined with the cache, whatever the cache holds, because the run reads the
capabilities again and a refresh may add what the cache lacks, such as a
volume return that keeps a packed pick the cache would cut. Its "up to" is
meant never to be below what the run keeps, whether the page counts what the
.h5 holds once opened or, under Your Modal GPU, when the run ends, but it is an
estimate, and it can still understate in these known cases: each GPU's copies under
`h5_every_gpu` are priced at prepare's earlier cut; a host-judged output with an `[expected]`
(bf16, or a packed member) that prepare raised to whole can be priced at its earlier pick; and a
decided storage (`"full"`, or an `"auto"` or `"selected"` under 1 MiB) is priced on a cache that
may be stale. A related case lies outside the price: under
readback `"head"`, whole storage and no compare, a Run can bring a host-judged
buffer back at its earlier pick rather than whole. A cut that only some
of those ways make is shown as one the run may make (`readback.MAY_CUT`, and
"may be cut to fit" on a choice). Where the ways that cut do not cut the same
way, each of their cuts is shown once, as examples rather than every way a
KernelBox may take. Where the ways keep different counts or sizes, cut or
not, when the run ends (`kept_differ` on the answer) or once the .h5 is opened
(`saved_differ`), the save line says those counts and sizes as the most, a
size rounded up, though the chip's "up to", the choices' sizes and the
"in all" size still round to nearest, not up. Under
`saved_differ` the line promises no copy of a staged rest, only the most the .h5 may hold (below). Where
only the run's end differs and no staged rest shows in the most, one way still
keeps fewer values when the run ends and stages the rest, so the line says
what the .h5 holds as the most too. Under Your Modal GPU the .h5 saves only
what comes back when the run ends, so only `kept_differ` matters there. A cut
of either kind says that what the KernelBox can do when the run starts decides
the way (`readback.WAYS`), which covers Off as well as an undecided Auto. Neither the dry run nor the preview asks the
KernelBox anything, or starts a refresh behind an answer: both run inside
`abi.caps_from_cache`, where every capability read comes from kbox_client's
cache, `inline_only` (`ask=False, refresh=False`) and the readback's own reads
(`return_head`, `return_volume`, the staged rest's lifetime) included. A
decided storage is priced on the cache alone, or on `mcp_exec.UNKNOWN_CAPS`
with nothing cached, and `mcp_exec.assuming` adds what each way of an
undecided one assumes.

A plan's `[expected]` pointed at a run's .h5 needs every value of the
output there, and an h5 seed every value of its buffer. A dataset that is a
run's selection of a larger buffer (in a file with a run's own marker, its
`convention` attribute, a `count` attribute over the values it holds:
`launch/inputs.py run_selection_of`) is refused for both with the
remedy (`inputs.whole_rerun`): a rerun with
`readback_elements: {"outputs": "100%"}` (`"inputs"` for a run's input),
whose values come back with the run whatever the storage, and
`readback_storage: "full"` too for a buffer past that run's readback budget,
which it stages whole behind a head return. `"full"` alone is no remedy,
since a pick past the 4,096-byte head return comes back as just its window.
Where the run wrote under a Saved outputs cap below the buffer (the
dataset's `saved` attribute), the remedy asks for Saved outputs set to all
or the plan's saved count, since a rerun under that cap keeps no more: as
well as the read-back, or instead of it where the cap alone cut the dataset
and the file would have held the whole buffer without it (`saved_cut`).
An output's reference and differences (`ref_`, `diff_abs_`, `diff_rel_`)
hold only what the run read back, because only its `out_` dataset stages
its rest, so where the buffer does not fit that run's readback budget, a
rerun like it does not fill them, and their remedy says so. A run file that
an early Saved outputs writer wrote gave a staged output's `ref_` and `diff_` datasets the `out_`
dataset's `saved_cut`, so their remedy there asks for Saved outputs alone,
which leaves them holding only what the run read back. A
person's .h5, without a run's marker, loads as before whatever its attributes.

A run .h5 dataset that is still a glimpse while its whole buffer is on its way
from KernelBox (`full_file`) is waited for as an H5 read waits. The wait and
the refusal follow only the datasets the binding reads, so another dataset
still on its way never holds up a complete one. A binding whose own dataset is
still a glimpse waits for the fetch of its whole file, though, so it can wait
behind other pending datasets of that file, up to the request's deadline, and
is then refused as still on its way. All of one request's loads
share one deadline, `h5_fetch.READ_WAIT_S` (30 s) after the first wait
(`inputs.h5_loads`). It holds where no fetch thread serves the workspace too
(an op worker, a private serve), where the load fetches the file itself: that
fetch, its locks and its commit wait end at the deadline
(`run_h5.maybe_fetch_full`'s `until`), and a load after the deadline starts no
fetch. Where the fetch failed, the refusal says the whole bytes are lost and to
rerun the run that wrote the file with `readback_storage: "full"`; where it
kept its reference, as for a boundary this serve no longer defines, it names
that reason and loses nothing. Where the buffer is still on its way, which is
so of any dataset still a glimpse after the fetch, it says to open that .h5 in
the H5 view while KernelBox still holds it. A serve that calls no KernelBox
(`KBOX_MCP_OFFLINE`, a cpu-only serve) fetches nothing and refuses, naming the
dataset. So does a load outside the serve, such as the CLI's (`plan-args`, the
bindings of a ktime or sass_trace `--plan-file`), whose refusal says to wait
until the serve's fetch thread has paged the file home, or to open it in the H5
view, then run again.
The loads of ktime, profile, trace and sass_trace each wait on their own, with
no deadline shared by the request (`launch_args._EachLoadWaits`): up to
`READ_WAIT_S` on the fetch thread, and without one within the fetch's own 60 s
budget. A dry run and the preview fetch and wait for nothing: their replies
name each such dataset in `h5_pending`, which a run waits for, and its glimpse
stands for the whole buffer. An export (`dry_run: "submit"`, and the items of
a sweep, a bench_pair or CompileIQ) prepares as a dry run, but its
items run, so it loads as a run does. Anywhere but a dry run or the preview, a
seed whose bytes hold fewer values than it stands for is refused
(`inputs._short_seed`), so a glimpse is never padded into a buffer with zeros.

Every run reply, a compare's and a dry run's included, states what it used in
`readback_storage`: `{asked, default, used, buffer_bytes}`, plus
`side0_used` when a compare's reference used the other storage, and a `note`
when a side kept only the selection (run again with
`readback_storage: "full"` for whole-buffer digests, a `same_as` baseline,
or an .h5 that can grow past the selection) or when an `"auto"` past 1 MiB
read whole (and why). A run's row records `used`, and a compare's row
`side0_readback_storage` too when side 0 differs. `used` is what each side's
dispatch used, as its result says (`RunResult.readback_storage`, from the
item's context), not what prepare expected: the encoder reads the
capabilities again, and where they no longer include bounded returns an
`"auto"` reads those buffers whole, so the reply and the record say `"full"`
and why. `run {dry_run: "submit"}` says its item's storage, which is always
`"full"`. A collected early run (`early_run_token`) serves only a request
whose storage it satisfies, as a fresh run of that request would resolve it
here (an `"auto"` on a KernelBox
that reads whole counts as `"full"`): one that would read whole buffers
never gets an early result that kept only the selection, and runs the build
anew instead. An early result filed by a serve whose replies did not yet
carry this block is judged by its digests: it serves unless one of them is
null. Storage is judged only after the local delivery check, so a result
whose build is gone refuses without a KernelBox capability probe, and a
`readback_storage` that names no storage refuses before the collect waits.

`same_as` needs whole-buffer digests on both runs. A `same_as` run that
names no storage takes `"full"`; one that names a storage which would keep
only the selected elements of its buffers is refused before any step that
can reach the GPU (`same_as_unusable`), and so is a baseline whose every
digest (every named one, under `same_as_outputs`) is null. Exported items
(`run {dry_run: "submit"}`, `bench_pair`, sweeps and scores) are always
`"full"`, so a sweep's rows keep the digests its reference row is judged by.
`ref_compare` passes `readback_storage` to its run compare, and its reply
carries that run's `readback_storage` block, note included; its pair path
reads whole buffers anyway.

A plan's `[expected]` and a compare still judge whole buffers under
`"auto"`: the worker compares an `[expected]` output against the GPU
buffer, a bf16 or packed one judged on the host reads its whole buffer back,
and KernelBox compares a compare's sides element by element
(`run_cubin_reference_compare`). The benchmark's check launch judges the
GPU buffers too. Where KernelBox could not judge a selected buffer whole (its
reference copy did not fit in GPU memory, say), the compare reads
`unverified` and its note names `readback_storage: "full"`, whose
whole-buffer digests can decide the rest.
A compare normally leaves a buffer the plan reads none of (`readback =
{act = 0}`) unjudged, and refuses a request's own `read_back 0` on an
output (`compare_capture_off`). `compare: "summary"` judges such buffers
all the same, on the GPU server against side 0's, so a pass needs no bulk
readback at all: each row has `max_abs_diff` and `rms_err`, and a buffer
the plan shapes 2-D or more also gets `argmax_match` per row of its last
extent (a model's logits, one row a token; KernelBox capability
`run_cubin_compare_summary`, without which `argmax_match.error` says so).
A summary run always runs side 0 beside side 1, never a side 0 an earlier
compare kept (`serve/run/ref_side.py`). A buffer the GPU server could not
judge (a KernelBox without `run_cubin_reference_compare`, a packed member)
reads `unverified` with `whole_unavailable` saying why, never a pass by
omission, and the other buffers' verdicts stand. A buffer the reference takes no
parameter for (a split-K workspace it never had, say) is not compared,
as in a plain compare, and the verdict names it; any other judged buffer
the GPU server's compare leaves unpaired refuses `compare_capture_off`
when nothing of it is read back.
`compare: "summary"` is `sassrun`'s alone: a sweep and a program take true
or false. `brief` gives each judged buffer's `judge` row (`by` gpu, host,
digest (equal whole-buffer digests), window or none, `max_abs`, `rms_err`,
`rows`, or `rows_error` when the row length does not divide the buffer)
and the run's `cost`: `w:layout`,
`w:reference_compare` and `gpu_held_ms`, in ms.
Selected storage requires worker capability `run_cubin_return_bounded` and
uses flat `return: {mode: "inline"|"volume", max_bytes: N, hash: false}`.
Packed buffers return the prefix through the last captured member.

With retention on, the worker keeps bytes in a `returns/` blob for about
5 minutes, subject to the size cap below. A serve's fetch thread
(`serve/h5_fetch.py`) copies them into the run's `.h5` right after the run,
for each kernel's two newest runs (`h5_fetch.FETCH_RUNS`); an older run's
file is fetched when a read opens it. A person's private serve has no such
thread, and it stages nothing either, because it keeps nothing on KernelBox
(`serve_mode.remote_keep_nothing`, so `kbox_client.inline_only` and no head
return). This incurs a full GPU copy and hash at run time.

What the save line says of a staged rest. Where the run
stages the rest of a buffer, the effect says what the `.h5` keeps when the
run ends and then "Right after the run, this server copies the rest from the
GPU server into it: ..., unless two newer runs of this kernel come first."
(the fetch thread's `FETCH_RUNS`), and the chip says what the file then holds. Where
only some of the ways an undecided Auto may go stage it (`saved_differ`), the
run may stage nothing, so the line promises no copy and says only the most:
"If the run keeps whole buffers, this server copies the rest into it right
after the run, at most ... in all." The line never names a window an open
must come in.

Why: Modal's async result leg gets ~0.5 s slower past ~8 KiB.
The old default read back up to 65536 elements per buffer (256 KiB for
f32), so almost every run paid that cliff. A 10-value glimpse plus a
fetch-on-demand path keeps the result leg small and loses no data.

## The pieces

- `abi.HEAD_ELEMS` (env `KSCOPE_HEAD_ELEMS`, default 10): the glimpse size, and the Overview's rows per buffer
  (`FIRST_N` in `webui/outputpane.js`). Applies only to DERIVED readbacks
  on plain runs.
- Wire: `return.mode "head"` with `head_bytes` (inline) and `max_bytes`
  (staged to a `returns/` blob). Worker capability:
  `run_cubin_return_head`. Client cap for the staged size:
  `KSCOPE_HEAD_FULL_MAX_BYTES` (default 32 MiB per buffer).
- A buffer bigger than that cap is stored only up to it (a 2^24-element
  f32 buffer keeps 8,388,608 elements), and the run says so: the output
  row carries `full_truncated: true` and `full_elements`, the reply and
  the run record list `readback_truncated: [{name, count,
  stored_elements}]` (with `side` in a compare), and the `.h5` dataset
  keeps `truncated = 1` and `stored_elements` after the upgrade.  A
  store whose size the worker does not state counts as truncated, and
  the upgrade re-marks from the blob it actually paged home.  The same
  flag marks a readback too wide for the head form (more than 4 KiB),
  which stages nothing beyond itself: under full storage its
  `full_elements` is the readback.  A `capture: outputs` glimpse and
  `selected` storage are prefixes by request and carry no flag.
  `readback_storage` still names what was asked for.
- A pack group never asks for a head return, so a packed member has no
  `full` reference or digest of its own; the record holds its readback.
  Under full storage a member read back short of its buffer carries
  `full_truncated` and `full_elements` (= the readback it holds), as an
  unpacked one without a store does.  A malformed store size (a boolean, a
  negative number) is no size: it counts as unstated.
- The run record and the `.h5` carry `full_file` / `full_sha256` /
  `full_nbytes` per dataset, plus a root `full_pending` attr and a root
  `full_boundary` attr.
- `full_boundary` names the boundary whose task-store volume holds the
  blobs (`""` = the single-boundary path). It is stamped from
  `rsi_core.mcp.current_boundary_name()`, NOT `selected_boundary()`: the
  run can be routed by the registry file's own `default` with nothing
  selected in the process, and stamping `""` there would pin the reader
  to whatever that file defaults to at open time. The task-store is per
  boundary and the serve's default boundary moves, so the upgrade pins
  this one with `rsi_core.mcp.using()`. A boundary the registry no
  longer defines is refused without a network call: the fetch could
  only time out. That refusal KEEPS the reference — a boundary comes
  back, an expired blob does not.
- `serve/run_h5.maybe_fetch_full(path)`: pages the blobs home and
  rewrites the datasets at full length, then deletes KernelBox's copy of
  each buffer once the full file is in place (`kbox_client.delete_blob`).
  The serve calls it in the background right after each run whose reply
  names a run `.h5` (`serve/h5_fetch.py`), for the `.h5` of the two newest
  runs (`h5_fetch.FETCH_RUNS`, the two the default Keep previous H5 keeps),
  each only up to its Saved outputs cap, so the buffers come home before KernelBox's
  sweep (`KBOX_RETURNS_TTL_S`, 300 s) and a read later finds them whole.
  The queue is the files' own `full_pending`, so a serve restart looks
  again at start and resumes a fetch it cut short. A fetch never brings
  back a `.h5` the two-run rule removed while it ran. The H5 reads run in
  the serve with no lane (`serve/op_reads.py`) and never page a buffer
  themselves: a read of a file still waiting hands it to the background
  fetch and waits for it up to `h5_fetch.READ_WAIT_S` (30 s).
- Fetch cost: the boundary's `fetch_blob` waits up to 20 s for a return
  its GPU container has not committed yet. A warm trusted container
  commits a result's head full stores after the reply has left, because
  nobody reads them until a fetch (the run says
  `timings.task_store_commit: "behind"`), so a file opened straight after
  its run may take about a second to appear, and one whose commit outlasts
  the 20 s wait is lost, since a miss drops the reference. That race is
  per CONTAINER, not per blob, so the upgrade asks for the wait only on a
  file written in the last 2 minutes, and drops to `wait_s=0` for the rest of a file
  only after a miss that SAYS the blob is not on the volume — a
  transport error or a hash mismatch says nothing about the commit.
  Opening one stale 3-buffer run took 62 s before that rule and 2 s
  after it. One upgrade is also budgeted (`_UPGRADE_BUDGET_S`), and the
  budget rides into each fetch as an `operation_budget` scope so one
  slow blob cannot run to the client's 240 s default. What the budget
  leaves keeps `full_pending` and a later open resumes.
- Legacy request opt-out: body `{"readback": "all"}` — full derived captures
  return with the run, exactly the pre-head behaviour. With this API option,
  each run's `.h5` also auto-opens in the H5 pane (`H5View.openRun`):
  the first run lands on the H5Web tab, and later runs keep the
  selected tensor and tab — an auto-rerun loop needs no clicks. Close
  the pane and it stays closed for that page load.
- Scope: body `{"capture": "outputs"}` — full data (full readback and
  the `.h5` fetch) covers OUTPUT buffers only. Inputs keep their
  10-value glimpse and nothing is staged for them: they are
  reproducible seeds. Default `"both"` over HTTP; an MCP `run` defaults
  to `"outputs"` (`mcp_binding.MCP_DEFAULTS`, because a first run could
  otherwise stage a 32 MB input), yielding to the request's `capture` and the
  plan's (`MCP_PLAN_YIELDS`), and its reply's `capture_note` names the
  inputs that kept a glimpse. API only: the page has no
  control for it (the input readback choice, **Off** or a count, covers
  the same need). Needs no capability — the input bytes are
  dropped by request, not preserved.
- There is no per-buffer capture UI any more (the old "capture sizes"
  row). Capture policy is: the glimpse, "full readback", and "outputs
  only". `args[i].read_back` stays a server API for plans and
  programmatic callers, and is never shrunk.

## What never shrinks

- An explicit `args[i].read_back` (request or plan).
- A buffer with a plan `expected` (the bf16 host verdict and numscope
  tier 2 judge over the readback).
- Compare runs (the compare verdict reads the captured values). The GPU
  readback, the verdict and the digests cover the whole window, but the
  reply carries only the first `abi.HEAD_ELEMS` values of each buffer the
  run's `.h5` stores whole, since three 1024x1024 f32 buffers made an
  8 MB reply. The `.h5` stores the patched side's buffers, and the
  original side's outputs unless the plan's expected takes their place.
  An original buffer the compare found bit-identical over its whole
  window counts as held when the patched copy is (the inputs, normally);
  any other original buffer, and every buffer of a run with no `.h5`,
  ships whole. Each row's `read_back`
  says what was compared, `h5_slice` and `h5_diff` read the rest, and
  `readback: "all"` ships everything as before
  (`serve/run/readback.py:trim_compare_values`). The `.h5` keeps the
  values only while retention keeps the run (the newest 50 runs and
  2 GiB per kernel by default).
- Any run when the boundary lacks the capability (offline tests, an
  old worker): the derived default stays the old full readback.

Validation is untouched in all cases: the worker always compares WHOLE
buffers against the plan's expected, server side.

## What the upgrade does not do

`ref_` and `diff_` datasets stay verdict-length. They record what the
verdict actually compared. Only inputs and `out_` datasets grow, and an
`out_` dataset that Saved outputs capped (its `saved` attribute,
[SETTINGS.md](SETTINGS.md)) grows only to that count.
If the blob expired (>5 min) before the fetch ran (a serve that was
down, or an older run that Keep previous H5 kept), the dataset
keeps its glimpse and gets a `full_error` attr; nobody retries. `/api/h5_meta` reports those reasons
as `full_fetch_failed` (and anything the budget left as
`full_fetch_deferred`), so the pane can say why a buffer is short.
