# NCU per-instruction stalls and executed counts (`kernelscope/ncu_source@1`)

A profile that collects Nsight Compute's `SourceCounters` knows, per SASS
instruction, where the PC sampler found the warps, why they were not
issuing, and how many times the instruction ran. CUDA Explorer reads that page
out of the returned report on the serve host, proves it lines up with the SASS
it profiled, stores it next to the report, and draws it as the SASS pane's
`ncu` column (stalls) and `exec` column (executed counts, off by default). The
Profile tab lists the hottest rows.

Code: `src/lineinfo_split/serve/ncu_source.py` (parser, join proof, sidecar),
`serve/profile_ops.py` (`_persist_source`, `/api/profile_source`),
`webui/ncusource.js` + `webui/ncusource.css` (columns, list).

## Pipeline

1. **Collect.** `profile: "full_no_pm"` (the UI default, `launch.profileMode`),
   `full`, `detailed` and `sections` collect `SourceCounters` (the `sections` set,
   `profile_diff.DEFAULT_SECTIONS`, includes it and `WarpStateStats`).
   `metrics`, the API default, is a metrics-only replay and has no page, unless
   its `metrics` name SourceCounters' own per-instruction metrics (below, "Request
   knob"): then its page has their counts and no stall samples.
2. **Bring the report back.** When the mode collects the page, the profile
   asks the worker for the report (`return_report`, the `volume` sink), even
   with `report: false`. The report is read, then kept only if `report: true`
   asked for it. No worker change: this is the existing report path.
3. **Read the page on the serve host.** No GPU is needed:
   `ncu --import <report> --page source --csv --print-source sass --print-kernel-base mangled`.
   The CSV is parsed by its header, so columns ncu adds or drops do not shift
   anything (`parse_source_csv`).
4. **Prove the join.** A row maps to the listing by its offset from the
   function's first address. The offsets must be one contiguous run in
   16-byte steps. At every offset, the profiled cubin's own nvdisasm row
   (`matcher.decode_functions`, the seam every listing uses) must have the
   same guard and opcode with modifiers. Any difference refuses the whole page
   (`ncu_source_mismatch`, up to 8 differences in `detail`). A shifted guess
   never draws.
5. **Store.** `<data>/ncu_reports/<artifact>-<fn>-<stack>-<run_id>.source.json`
   (mode 0600, written by temp + rename). The rindex row gets a `source`
   object: `{requested, stored, filename, bytes, sha256, function,
   sass_sha256, rows, samples, parser}`, or `{requested, stored: false, code,
   why, hint}` when it failed. The `/api/profile` reply carries the same plus
   `summary` (the top 12 rows, with text).

Which cubin: the original, the patch the profile ran (`patch_id`), or the
pending phase-A build. A phase-A profile has no stored row, so its page rides
the reply as `source_page`. Nothing is stored for it.

The reply's timings carry two stage spans: `ncu:report` (the fetch) and
`ncu:source` (import, parse, proof).

### Request knob

`/api/profile` takes `source` (bool). It defaults to on for the modes that
collect the page. `source: true` on a mode that cannot collect it is a 400
`source_not_collected`. `source: false` restores the wire as it was before
the page (no report fetch unless `report: true`).

Mode `metrics` collects the page when its `metrics` name one of
SourceCounters' own per-instruction metrics (`ncu_source.SOURCE_METRICS`:
`inst_executed`, `thread_inst_executed`, the `memory_*` ones and the rest).
Such a page has counts and no stall samples, and its `summary.sampled` is
false, so the Profile tab says "no stall samples (this profile counted named
metrics)" rather than calling the kernel too brief to sample, the SASS pane's
`ncu` column stands aside (its zero cells would read "never executed"), and
the `exec` column shows the counts. This is the way to per-instruction counts
on a kernel whose SASS NCU's default profile breaks: on the SASS megakernel,
SourceCounters hangs, while `inst_executed` and `thread_inst_executed` finish.
That press's line (`ncu_hangs_on_sass`) carries
`offers` (`profile_request.NCU_COUNT_GROUPS`), and its **Count instructions**
button launches a profile in mode `metrics` with them (refused with a note
while another press runs, not queued: the press queue knows a waiting press
by its verb alone) and switches the `exec` column on once the profile comes
back. A press that has to build first keeps mode `metrics` and its metrics
for the build's run (`launchrun.js` stepOf), but leaves the `exec` column as
it was, because its launch answers before the build's run does. The SASS pane shows the newest
stored page (`profile_read_ops._source_row`), so a page of counts hides the
`ncu` column until the next sampled profile. A public serve takes only the
NCU metrics it knows (`profile_request.public_metric_names`), at most 64,
under its NCU limit.

## The page (`kernelscope/ncu_source@1`)

| key | meaning |
|---|---|
| `schema`, `parser` | `kernelscope/ncu_source@1`, parser version (1) |
| `function`, `arch`, `results` | the profiled symbol; how many ncu results of it the rows sum, one per profiled launch (so a kernel launched more than once counts each launch) |
| `reasons` | the stall reasons the report's columns name, in ncu's order |
| `rows` | per row `{addr, samples, not_issued, stall{reason: n}, stall_ni{…}, executed, threads, pred_on?, divergent?, mem?}`; zeros are omitted, `pred_on` only when it differs from `threads` |
| `totals` | `samples`, `not_issued`, `executed`, `threads`, `stall`, `stall_ni`; a count whose column the profile did not collect is null (a page stored by an older parser says 0), and so is each row's `executed` in `top` and the views |
| `top` | the 12 rows with the most samples: `{addr, text, samples, share, reason, executed}`; text in nvdisasm's spelling |
| `sass_identity` | `{arch, instructions: [[addr, 32-hex encoding], …]}` of the profiled cubin |
| `sass_sha256` | sha256 of `instructions` as compact JSON (`separators=(",", ":")`) |
| `ncu` | `base_address`, the CSV `columns`, `host_version` |
| provenance | `run_id`, `artifact`, `stack_version`, `patch_id`, `version_id`, `cubin_sha256`, `profile_mode`, `created_at`, `gpu_type`, `gpu`, `launch` |

Reason keys drop the `stall_` prefix; ncu's `stall_sleeping (Not Issued)` is
folded into `sleep`.

## `/api/profile_source` (hermetic, no GPU)

Request: `name` (artifact), plus `function`, `run_id` or `sass_sha256`.

- `run_id`: that profile.
- `function` + `sass_sha256`: the newest stored page whose listing digest is
  this one. The UI always asks this way. With no match the reply is 200
  `ok: false`, `code: no_matching_profile`, with `latest` (the newest profile
  of the function and its `source` object) so the UI can say why.
  A page request in this form reads in the serve process, so it waits for neither a build lane
  nor a worker startup. It reads a stored page only and never starts ncu. A row view still uses
  the worker because it can disassemble the profiled cubin.
- `function` alone: the newest stored page, else the newest profile.

A profile picked by `run_id` or `function` alone that has a stored report
but no page is extracted on demand (reply `extracted: true`; not stored).
The report is read the way the download route reads it
(`profile_reports._read_stored_report`): its size and sha256 must be the ones
the run recorded, and ncu reads those verified bytes from a private copy.
A report that changed refuses (`report_changed`), as does a record with no
digest to check (`bad_record`) or a missing file (`report_gone`). A stored
page of an older parser is still served when its report cannot be used.

Reply: `{ok, schema, name, run_id, selected_by, extracted, profile, page}`.
Refusals are structured: `no_profile`, `unknown_run` (404), `source_gone`
(the file is missing or its sha256 changed), `no_source` (with the row's own
`code`, `why`, `hint`), `cubin_gone`, the extraction codes below, and 400s
for bad keys (`unknown_key` lists the allowed ones).

### The row view (for agents)

Any of `top`, `min_share`, `reason` or `with_text`, or `format: "text"`,
turns the reply from the page into the row view: the page's SAMPLED rows,
filtered, ranked and cut. With none of them (or `format: "json"` alone) the
reply is the page above, byte for byte: the web UI reads that.

| key | meaning |
|---|---|
| `top` | the N hottest rows; `0` (the /api default) keeps every matching row |
| `min_share` | drop rows under this share (0..1) of all the page's samples |
| `reason` | only rows whose samples include this stall reason (a page `reasons` key such as `long_sb`; ncu's `stall_long_sb` works too), ranked by that reason's count; an unknown one refuses `unknown_reason` with `detail.reasons` |
| `with_text` | each row's SASS text in nvdisasm's spelling, read from the PROFILED cubin (`_profiled_cubin`, by the run's `cubin_sha256`) and proved to be the page's listing (its `sass_sha256`). Asked for explicitly, a missing cubin refuses `cubin_gone` and another listing `text_mismatch`; the text format's implicit text is dropped instead and `text_missing` says why |
| `format` | `json` (rows as objects), `text` (a legend line, then one TSV line a row: idx, addr, samples, share, [the reason's count,] top reason, executed, text) or `page` (the page itself, whatever else is set: over `/mcp`, whose defaults set `top` and `format: "text"`, the way to the page) |

Rows rank by samples (or the reason's count), ties by address. A row
carries `idx` (0-based: the UI's `#` is idx + 1, as `help {topic: "lenses"}` says),
`addr` (hex, the address the UI shows with numbers off), `samples`,
`share`, `reason` (its top stall reason), `executed`, `reason_samples` when
ranked by a reason, the page row's other counters (`not_issued`, `stall`,
`stall_ni`, `threads`, `mem`, …) in JSON, and `text`.

Reply: `{ok, schema, name, run_id, selected_by, extracted, profile,
function, sass_sha256, totals {samples, not_issued, executed}, reasons,
view {format, top, min_share, reason, with_text}, rows_total, rows_sampled,
rows_matched, rows_shown, rows_cut, more?, text_missing?, rows | text}`.
`more` names how many matching rows were cut and how to get them.

Over `/mcp` the defaults are `format: "text"`, `top: 50`
(`mcp_binding.MCP_DEFAULTS`); an explicit value wins. A 2000-row page is
260-440 KB of JSON (130-220 B a row); its /mcp default answer is
about 4 KB with text.

## `/api/profile_get` (hermetic, no GPU)

Request: `name`, then `run_id` (one run) or, without it, the newest stored
profile of the artifact, narrowed by `function` and `patch_id` (every named
field filters, as in `ktime_get`). The stored record of one profile run,
read back from its rindex row: `{ok, name, run_id, function, patch_id,
stack_version, version_id, cubin_sha256, gpu_type, gpu, runner,
created_at, profile_mode, seeded? (a recorded demo's capture,
[TUTORIAL_BUNDLES.md](TUTORIAL_BUNDLES.md)), profile (the row summary), ncu_summary, report
(the report record, with its download link), source (the page's lookup
keys, or null; a stored page adds its `summary`, read from the page and
never kept on the row, or `code: source_gone` when the page is missing or
changed), launch, sections, elapsed_ms, record (profile-record@1:
compare_key, metrics, summary, stalls, clock, report), next}`. A realistic
full-mode record answers in about 9 KB. The Profile tab asks for the
newest one when its subject shows no profile. Refusals: `unknown_run`
(404: no such profile run of this artifact, or one another named field
excludes; `runs {name, kind: "profile"}` lists them), `no_profile` (200,
`ok: false`, as `profile_source` says it: nothing stored for what was
named is a normal state, and the tab asks on every visit), `bad_request`, `unknown_key`.

### Fail closed

| code | when |
|---|---|
| `ncu_missing` | no ncu: `NCU` (must be executable), then `$CUDA_BIN/ncu` (default `/usr/local/cuda/bin`), then `PATH`; the hint names `NCU` |
| `ncu_import_failed`, `ncu_import_timeout` | ncu exited non-zero, or ran past 120 s |
| `ncu_source_parse`, `ncu_source_empty` | the CSV is not a source page, or has no rows |
| `ncu_source_kernel` | the report or the cubin has no such function |
| `ncu_source_layout` | offsets not contiguous, or summed results disagree |
| `ncu_source_mismatch` | an opcode or guard differs from the profiled cubin |
| `ncu_source_encodings` | nvdisasm gave rows without encodings |

A cell that is not a finite number (text, `nan`, `inf`) refuses the page
(`ncu_source_parse`): an unreadable count is not a zero.

A failed extraction never fails the profile: the metrics, the diff and the
report are kept, and the row says why the page is missing.

## In the UI

**The `ncu` column** (SassCols id `ncu`, order 65, `sass.col.ncu`;
[SASS_COLUMNS.md](SASS_COLUMNS.md)). One cell has three parts side by side,
none drawn over another:

- a small track, filled by this row's samples against the hottest row's;
  its hue is the top reason's class in the timeline palette (`--kt-vmem`
  memory waits, `--kt-smem` short scoreboard and MIO, `--kt-sync` barriers,
  `--kt-alu` wait and math, `--kt-other`, `--info` selected, `--muted` not
  selected), its strength the row's share of the kernel (under 1 %, 5 %,
  20 %, above);
- the row's share of the samples;
- the top reason as a short code: `lsb` long scoreboard, `lg`, `tex`, `ssb`
  short scoreboard, `mio`, `math`, `wait`, `bar`, `mbar`, `slp`, `br`,
  `disp`, `drn`, `noi` no instruction, `misc`, `nsel`, `sel`.

Rows with no samples show a quiet dot. Rows with at least half the hottest
row's samples (and two or more samples) are bold and tint the whole row in
their reason's hue. The hover lists the counts, every reason ranked, the
executed and thread counts, predication, memory sectors, and whose profile
this is (run, build, mode, GPU, time). The column's option (and the setting
`sass.ncu.samples`) switches between all samples and not-issued samples.

**The `exec` column** (SassCols id `exec`, order 66, `sass.col.exec`, off by
default) says how many times NCU saw each instruction execute, with modes in
the column's options. It reads the same
page as the `ncu` column, so a default profile already has its numbers: it
needs no other metric and no more profile time. The columns menu's switch (the
setting `sass.exec.mode`) picks what the number is:

| mode | header | the number |
|---|---|---|
| `total` (default) | `exec` | ncu's Instructions Executed: how many times warps executed the instruction, over every launch the profile ran |
| `warp` | `exec/warp` | that, over the launches (the page's `results`) times the warps of one launch (the grid's blocks times a block's threads over 32, rounded up): an average over every warp launched, also the ones that never got there |
| `launch` | `exec/launch` | that, over the launches: the same as `total` after a profile of one launch, which is the default |
| `share` | `exec %` | that, as a part of all the instructions the kernel's warps executed |
| `threads` | `threads` | ncu's Thread Instructions Executed over Instructions Executed: the mean of a warp's 32 threads that were active when it ran, whatever its predicate |

A number takes at most six characters (`1,592`, `99.5`, `1.23M`), and an average
under 1,000 keeps a decimal. Its hover says what the mode's number is, then gives
every mode's in full. A row reads brighter when it ran at least half as often as
the busiest row, and faint when it never ran. The page leaves zeros out, so a row
without a count reads `0`, or `·` where the mode's number needs what the page
does not give (`threads`, and per warp or per launch as below). `?` is a number
that the page cannot give: per warp without the page's `launch`, per warp and per
launch without its `results`, `threads` on a row with no thread count, every mode
on a row with threads and no count, and every row's share once one row's count is
unknown, as the page's total then leaves that row out. The page cannot tell a
count ncu printed as `-` from a zero (both are left out), so a row with neither
count nor threads reads as never run.

**Both show only on the SASS the profile ran.** The browser asks for the page
by the sha256 of the listing's own `[addr, encoding]` pairs, then compares
the page's pairs to the listing again, exactly. On any other listing (a
rebuild, another patch, a ktime shard) the columns hide and the view strip
says why:

| note | meaning |
|---|---|
| `ncu: other SASS` | the newest page is of other SASS; profile again |
| `ncu: no per-row page` | the newest profile's extraction failed (its why), or it is a sampling-mode profile from before pages were kept |
| `ncu: not collected` | the newest profile's mode samples no rows (`metrics`, `sol`, …); a page of named counts (mode `metrics`) hides the `ncu` column, and fills `exec` when it counted `inst_executed` |

A failed page request leaves the column hidden without adding a view-strip note.

When the same SASS was profiled on another build, the column draws and the
note reads `ncu: from another build`; its hover names the profile's run id and
that build.

Never profiled: no note. Diff-vs-ref mode: neither column.

**Profile tab: "Per instruction".** The top 8 rows of the reply's summary in
the same three-part form under one header line (share, top stall reason in
ncu's own words, row, SASS), with the row number and text. A stored profile
(`profile_get`) carries the same summary, so the tutorial captures list
their rows too; a stored page without one says its sample and row counts,
never "no page". A click scrolls the
SASS pane to the row and flashes it, but only when the listing on screen has
the profile's digest. Otherwise the button dims and says so. If the page
was not stored (a failed write), the rows are listed without jumps and the
head says why; a phase-A page rides the reply, so its rows still jump. A
mode that collects no page says which modes do. When NCU could not collect
the page because its instrumented passes break the kernel's SASS
(`ncu_hangs_on_sass`) or did not finish in time
(`instrumented_part_unfinished`, or `instrumented_part_remembered` when an
earlier press of the same cubin and workload did not finish them, see
[OUTPUT_PANE.md](OUTPUT_PANE.md)), the line ends with an **Open SASS trace** button. It opens
the SASS trace tab, whose capture records the chosen warps' register writes
without NCU; it does not start a capture. A line with a `cut` (the limit the
full profile did not finish within) also has **Try the full profile**, which
launches `full_no_pm` with that limit as its `timeout`.

**Profile tab: the card.** A stored profile says what it is: "stored
profile · <when> · run <id>", and a tutorial capture adds the one
`recorded on <GPU>` chip (`webui/seededchip.js`; the recording date, and
another build or arch, in its hover and words). The verdict line does not
call it "profiled": a stored capture keeps the stored-captures line
([OUTPUT_PANE.md](OUTPUT_PANE.md), "Stored captures"). Its missing `.ncu-rep` is the row's own
reason, quietly. The tiles are the
summary's (duration, SM and DRAM throughput, occupancy, hit rates,
registers, waves; one ncu did not collect keeps its tile, dashed and muted,
with "not collected" in its hover), the record's top stall reason (`stalls.reasons`, the
issuing `selected` left out; the hover says what the reason means), and the
raw counters the tutorials point at when the profile collected them: DRAM
bytes read and written, shared-memory bank conflicts, global load sector
use. Under the tiles one line names ncu's frame from the record's
`compare_key` (launch count, `cache_control`, and the `clock` with its measured
GHz unless the title line's clock chip already shows the clock); why that differs from Timing is the line's hover, not a second
sentence. The verdict line's duration says "ncu": ncu's duration is in its
own frame (by default one launch, caches flushed, the base clock), the
Timing tab's is a median of many launches in its frame (its L2 mode, the
GPU's own clocks), so they differ (softmax_rows: 22.46 µs vs 17.09 µs). The raw metrics fold is sorted by name, numbers
right-aligned with separators (the exact value on hover), with a filter
box. The stored profile follows the subject: a kernel that loads or changes
while the tab is open asks `profile_get` again, and another kernel's card is
not left standing.

## Measured cost

On a B300 with `--set full`, a small kernel (`complex_math`, 128×32 threads,
32 rows) gave a 113 KB `.ncu-repz` report, and the host part (fetch, ncu
import and parse) took about 2.6 s, of which the ncu import was about 1.8 s,
for a 7 KB page. A large MoE expert kernel (128×256, 8,440 rows) gave a
365 KB report and about 6 s of host work for a page of about 0.8 MB, about
0.1 MB gzipped on the wire.

## Limits

- PC sampling is a sample: a short kernel gets few (47 on `complex_math`),
  so its shares are coarse. The hover shows the counts.
- A `sass_sha256` request only matches pages already stored. Older full
  profiles that kept their report can be read by `run_id`; the column does
  not extract them on its own.
- A page stored by an older parser is re-extracted only when its report was
  kept.
- The column needs instruction encodings in the listing (`ic`); a listing
  without them hides the column (`this listing has no instruction
  encodings` in the columns menu).

## Tests

`extra-tests/kernelscope/test_ncu_source_empty_last_cell.py` checks the parser
on a page whose last column is empty in some rows, as NCU writes it for
`UTMALDG` on the B200.
