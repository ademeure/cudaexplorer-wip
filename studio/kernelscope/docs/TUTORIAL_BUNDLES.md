# Tutorial bundles, installs and upgrades (`tutorial@1`)

This is the contract for the recorded demo bundles (`tutorial@1`) and for the
machinery that installs every shipped kernel under `demos/tutorial/`: the bake,
the offer to an existing store, the seed of a recording, the seeded chip and
banner, the upgrade of an unedited older version, the restore, and the repairs.
Both kinds of shipped kernel go through it. The recorded demos seed their
captures, and the sources-only flagship tutorial (`inline_sass_tour`) is built,
tagged and bookmarked through the same steps with nothing seeded.
[TUTORIAL_KERNELS.md](TUTORIAL_KERNELS.md) covers how a sources-only tutorial
is written and what a reader sees, so read it first when you add or edit one.

Code cites the headings below by name, so keep them as they are.

## The recorded demos

Five demos were made to ship recorded GPU captures. They were the tutorial set until the
sources-only tutorials replaced it, and they stay installed as ordinary kernels
with their recordings, but they are no longer in `tour.json`, so they carry no
`tutorial` tag and do not appear in the picker's Tutorials group. In this release
four of them ship their recordings. `transpose_banks` ships its source and plans
only, so it installs as a sources-only kernel.

| Kernel | Functions | Shows | Arches recorded |
|---|---|---|---|
| `softmax_rows` | `softmax_rows` | inline SASS, run timing, ktime, CUDA trace of the no-SASS reference twin, block trace (your SASS vs the reference), SASS trace, NCU profile | sm_90a, sm_100a, sm_103a, sm_120a (RTX PRO 6000 on Modal); sm_89 builds and reads sm_90a's |
| `transpose_banks` | `transpose_conflicted`, `transpose_padded` | conflicted vs padded shared-memory transpose: NCU bank-conflict counters, ktime and run timing for both functions | none shipped in this release |
| `bug_hunt` | `histogram_crash`, `flag_hang` | a fault and a deadlock: a crash-mode SASS trace (`histogram_crash`), a hang-mode ktime and a CUDA trace with a hang verdict (`flag_hang`) | sm_90a, sm_100a, sm_103a, sm_120a (RTX PRO 6000 on Modal) |
| `mma_tile` | `mma_tile` | a tensor-core GEMM tile (cp.async, ldmatrix, mma.sync) and its FFMA twin, the kernel's reference (the `__trace_diff__` block's else) | sm_90a, sm_100a, sm_103a, sm_120a (RTX PRO 6000 on Modal); sm_89 reads sm_90a's |
| `tma_ring` | `tma_ring` | a TMA + mbarrier ring (3 stages, a producer warp) feeding each arch's own MMA (wgmma on sm_90a, tcgen05 and TMEM on sm_100a and sm_103a, mma.sync on sm_120a) and its cp.async twin, the kernel's reference | sm_90a (H100), sm_100a (B200), sm_103a (B300), sm_120a (RTX PRO 6000; it shows only its own recording, `own_recording_only`) |

The set an install builds is `tutorial.installed_kernels()`: every tutorial the
registry names (`tutorial.tutorial_kernels()`, a directory whose `.cu` has a
tutorial header line and whose name `tour.json` lists) plus every directory with
a `recorded/<arch>/`. A recorded demo's captures were recorded once, with the
real tools on the GA toolkit, on a real GPU. The panes say so ("recorded on
B300", the recording date in its hover), and the user's own runs replace them.
No new recording is made: new tutorials ship as sources only.

## Layout

```
demos/tutorial/<kernel>/
  <kernel>.cu              tracked source
  <function>.toml          one tracked launch plan per function (docs/LAUNCH_PLAN.md)
  build.json               optional: the build record (nvcc_policy, extra_flags) and the
                           kernel's arch floor (min_sm, min_sm_why; never sent to the build)
  recorded/<arch>/         a recorded demo only: one directory per GPU arch
    manifest.json          schema "tutorial@1", human-readable
    captures.tar.xz        ONE archive holding every payload of this arch
  recorded/unverified.json optional: the recordings are of an earlier source, or were made
                           with an older nvcc than the compile toolkit's (Seeding rule 7)
```

The manifest's `source_sha256` binds the recordings to the source's bytes, so
any edit of a recorded demo's `.cu`, a comment included, stops its recordings
from seeding (`source_mismatch`), except through an unverified mark (Seeding
rule 7).

No path component in a bundle is named `build`, `target`, `node_modules` or
`__pycache__` (the release packager drops those). The tar is deterministic:
members sorted, mtime 0, uid/gid 0, no owner names, single-threaded xz, so
generating twice from the same state gives the same bytes.

`manifest.json`:

```
schema            "tutorial@1"
kernel            the artifact name (= the directory name)
functions         [names], one per <function>.toml
arch              "sm_103a"
gpu               {gpu_type, device_name}                what it was recorded on
recorded_at       ISO date of the newest capture
toolkit           {nvcc, ptxas, nvdisasm}                release lines on the generating host
source_sha256     sha256 of <kernel>.cu (its bytes)      the importer refuses a different source
plan_sha256       {function: sha256 of <function>.toml}
build             {cubin_sha256, function_sass_sha256, base_cubin_sha256, patch_kind,
                   recorded_ids: {version_id, patch_id, artifact_sha256,
                                  ref_version_id, ref_artifact_sha256}}
archive           {file, sha256, bytes}                  of captures.tar.xz
captures[]        {kind, function, member, sha256, bytes, label,
                   payloads: [{role, member, sha256, bytes}], ...kind fields}
```

`member` is the catalog row (or rows) as recorded, minus the host-local
fields (`actor`, the plan's `dir`). `payloads` are the stored files, byte
for byte, except that every JSON string value that is a URL (the recording
boundary's endpoint in `execution` and `run_provenance` blocks) becomes
`"<url: not shipped>"`, because live URLs stay out of the repo. The count is the
member's `redacted_urls`, and any URL left anywhere refuses (`host_url`). Every
`sha256` is of the decompressed member as shipped.

| kind | row | payloads |
|---|---|---|
| `timing` | the bench-ledger entry of the run | `ref` (the twin's entry of the same compare run), when the run was one; `phased` and `power_raw` (the run's power payloads, serve/power_store.py), when it was timed with Power. The seed publishes them under the seeded run after every row is written, so the Power card reads them as a live run's |
| `run` | the `sassrun` rindex row | none |
| `ktime` | the `ktime` rindex row | `doc` (the ktime@1 document) |
| `sasstrace` | the `sasstrace` rindex row | `doc`, `records` (the read-back buffer, zlib-compressed when the doc's `records_encoding` says `zlib` and raw without it; `sasstrace.decode.records_of` inflates it) |
| `trace` | the tindex row of the CUDA trace: of the no-SASS `<kernel>__ref` twin when the current build's is built, else of the kernel | `trace` |
| `btrace` | `{a, b, tdiff}`: both block-trace rows and their diff row | `a`, `b`, `tdiff` |
| `profile` | the `profile` rindex row (`ncu_summary`, the profile record) | `source` (the per-instruction page `profile_source` serves), when the profile stored one |

The `.ncu-rep` is never shipped, because it is large and only ncu opens it. The
shipped row says `report.stored: false` with the reason.

## Picking the captures

The generator (`studio/kernelscope/scripts/record_tutorial.py`) reads the recording's CURRENT build
of the kernel: the version the `<kernel>.json` alias names, the active patch
(the top of the stack), and the reference twin its source states, as recorded
for that build (`versions.stated_reference`, `tutorial_bundle.stated_ref_id`). Per
function and kind it ships the newest ok row whose version, patch and cubin are
that build's, and rows of older builds in the same recording are never picked.
The timing entry ships only with its own run (the run picked is the newest
that has a bench-ledger entry of an unjudged (`ran`) or passed (`pass`) run,
and a failed one never ships). When that run is a compare run against the
twin (`run {compare: true, ref: "stated", bench: true}`, or `ref: "ref"` with
the twin pinned), the twin's entry of the same run ships beside it as the
payload `ref`, if its `ref_version_id` is that twin's. The twin counts only
when it is the twin of the current source (its source sha256 is the one
`inline_sass.driver.reference_twin` gives now). The recording is read
through its catalog files, and its store is never opened. It
refuses when the recording's current build is of another source than the
tracked `.cu` (`recording_stale`), when a required kind is missing
(`capture_missing`), or when any member names the recording host's paths.

The manifest's `toolkit` names what built the recording, not only the host
that writes the bundle. The build's version descriptor names the nvcc release
that built it (`build.toolchain.nvcc`) and the compiler that ran
(`build.compiler.used`), and the generator writes this host's tool lines only
when its nvcc is of that release (`check_recorded_toolkit`). It refuses
`toolkit_mismatch` when the releases differ, and `toolkit_unknown` when the
build was an NVRTC build or names no release, because then nothing says which
toolkit built it. The build number in the manifest (such as `V13.4.92`) comes
from this host's nvcc, because the descriptor records the release only. A
derived version, such as an inline SASS apply or a twin patched from a `__ref__`
branch with SASS, has no build block of its own, so the generator reads the
first source build its lineage (`parent_id`) leads to, and refuses
`toolkit_unknown` when there is none. Every reference build that a picked
capture names passes the same check: the twin's CUDA value trace, a compare
run's verdict (its `ref_version_id`, timed or not, whether the twin or another
artifact's version the run named, read wherever the store keeps it) and the
twin's side of a compare run's timing. A compare run with no `ref_version_id`
compared a patch with the kernel's own base build, so it names no reference.
A block trace names none either, because both its sides are the kernel's rows
and its reference side is compiled when it is captured. So a reference built by
another release, or one that cannot say, refuses too and names that version,
and the hint says to build the kernel and its reference again on this host.
It also
refuses `seeded_capture` when a picked row was seeded from a shipped recording
(it carries `seeded`), because a state baked from the bundles holds such rows
mapped onto its own build, and recording one would ship the old capture again
as new.

What ships per function is what exists: `bug_hunt` has no run (its kernels
fault and hang) and that is fine. `--require` makes a kind mandatory:
`all`, `KIND` (every function) or `FUNCTION:KIND`, repeatable.

## Seeding

`seed(cfg, kernel_dir, arch=None)` (`lineinfo_split.tutorial`) loads one
bundle into a data dir whose kernel is already built under artifact name =
kernel name (recompile, then `inline_sass` and `inline_sass_ref` when the
source has a `__sass__` block, then one plan per function).

1. It checks every member against the manifest, then the built source
   against `source_sha256`, and another source refuses (`source_mismatch`).
   Captures of another source are never labelled recorded, except the one
   earlier source an unverified mark names (rule 7).
2. It maps every record onto this host's ids: the current `version_id`, the
   active patch's `patch_id` and `stack_version`, the `artifact_sha256` of
   the kernel and of its reference twin, and new run and trace ids. The ids
   it mints are derived from the bundle (kernel, arch, function, kind,
   member sha256), so seeding twice replaces the same rows and makes no duplicates.
   A `timing` capture's `ref` payload (the twin's side of a compare run)
   goes to the twin's own ledger (`<kernel>__ref`) as that build's row.
   Its version is this host's twin of the current build, with `side: "original"` and `timed_as:
   "ref"`. The twin's Timing tab and `bench_ledger {name: "<kernel>__ref"}`
   read it there.
3. The instrumented cubins of a ktime shard or a SASS trace are not
   shipped, so a seeded ktime has no shard `patch_id` or `cubin_file` (the
   Timeline shows no dead shard chips) and a seeded SASS trace has no
   `instrumented_patch_id` or `cubin_file`.
4. Every seeded row and document carries
   `seeded: {bundle: "tutorial@1", kernel, arch, gpu, recorded_at, build_match, host_arch}`.
   `build_match` is true when this host's patched build has the recorded
   `function_sass_sha256` on the recorded arch, which means the same SASS whatever
   the checkout path (the cubin's own sha256 moves with the `-lineinfo`
   paths). The readers pass it on: `ktime_get`, `sass_trace_get` (and their
   run lists), `bench_ledger`'s entries, `profile_get`, the tindex rows.
5. Arch: the host's own recording when there is one, else the nearest of
   the same family (compute-capability major, so sm_100a and sm_103a
   are one), nearest minor first, else the nearest in the fleet order
   (`rsi_core.arches.ALL_ARCHS`). A tie goes to the newer arch. `seeded.arch`
   and `seeded.host_arch` then differ, and the UI says so.
6. A kernel whose build runs another path on some arch than the one
   its recordings ran lists that arch in `build.json` `own_recording_only`
   (fleet arch names), with `own_recording_why` (a phrase). Such an arch
   shows only a recording made on itself, and its recording stands in for
   no other arch (`standin_recordings`, `pick_recording`). With none, the
   bake and the offer build the kernel natively and seed nothing. The bake's
   row in `tutorial_bake.json` then carries `not_recorded`: "not recorded on
   this arch (<why>); build and run it yourself on a GPU" (`NOT_RECORDED_HERE`,
   `not_recorded_here`). On a kernel tagged as a tutorial the catalog's
   `tutorial` block carries the same words, and the picker badges the row
   with them (see "In the picker"). No recorded demo is a tutorial now, so
   that badge shows on none of them. tma_ring lists sm_120a, because GB202
   runs its mma.sync path while the recordings ran wgmma or tcgen05. Every
   kernel without the field picks as in rule 5.
7. Recordings were made once, at release, and they wait for the next release
   to be made again. A kernel whose shipped recordings are no longer current
   ships `recorded/unverified.json`, which is written by hand and says why:
   `{schema: "tutorial-unverified@2", source_sha256, why, toolkit: {nvcc,
   why}, rerecord: "at release"}` (`unverified_mark`). It names at least one
   of two reasons, and `rerecord` says when the recordings are made again.

   The first reason is an edit since the recordings that keeps the code byte
   for byte (comments only). `source_sha256` names the source the recordings
   were made from, and `why` says what changed. A recording of that source
   then seeds onto a build of the shipped `<name>.cu`, and only that one, so
   an edited build still refuses `source_mismatch` (`earlier_source`). Every
   seeded row carries `seeded.unverified: {why, rerecord}`, so its chip says
   "recorded on <gpu> (earlier source)". Its numbers hold, but the source
   lines its captures name are the earlier file's, so the CUDA trace pane
   shows its traces as stale. Such rows get ids of their own (keyed on the
   build's source too), so an offer that upgrades the earlier version leaves
   that version's rows bound to it.

   The second reason is a move of the compile toolkit (`rsi_core.toolkit.VERSION`)
   since the recordings were made. `toolkit.nvcc` names the nvcc build the
   recordings were made with, such as `13.4.92`, which is the build in the
   manifests' `toolkit.nvcc` line (`recording_nvcc`), and its `why` says what
   the move does to this kernel's SASS. Every row seeded from a recording of
   that build carries `seeded.toolkit: {nvcc, why}`, and the chip's hover says
   the why as a sentence. The chip's words stay the same, because the SASS
   comparison below already says "different build" wherever the new toolkit
   builds other SASS. A bump of `VERSION` therefore needs the mark on every
   recording made with an older nvcc build, and the re-record that makes the
   recordings current removes it again.

   In this release every shipped recording was made with nvcc 13.4.92, while
   the toolkit is CUDA 13.5, so each recorded demo ships such a mark.

   The re-record is the regeneration that clears the mark.
   `studio/kernelscope/scripts/record_tutorial.py` (`tutorial.record`) writes the new recording,
   whose toolkit is the one that built it and whose captures are its own (see
   "Picking the captures"), and then drops each part of the mark that no shipped recording still has
   (`settle_unverified`). The earlier source stays while a recording of it
   ships, and the toolkit stays while a recording made with its nvcc build
   ships, so a release that re-records one arch at a time keeps the mark until
   the last arch. Once nothing is left, it removes the file. The script prints
   what the mark still says and the recordings still owed (`owed_rerecords`:
   each arch whose recording is of another source than the shipped one, or was
   made with another nvcc build than `VERSION`).

   A scheduler change that moves the built SASS of an unchanged source on the
   same toolkit needs no mark. Seeding compares the SASS (rule 4), so every row
   carries `build_match: false`, and its chip says "different build" in the
   warning colour, with a hover that says the numbers describe the recorded
   build. The Warp timeline then paints no measured cell on the SASS rows,
   because the recorded instructions are not this listing's. A toolkit move
   that changes the SASS shows the same way, and its mark adds why. A recording
   that also carries the earlier-source mark says both: "different build,
   earlier source".

## A sources-only course

A tutorial that ships no recording, such as `inline_sass_tour`, is always built this
way: the bake and the offer build, tag and bookmark it and seed nothing,
whatever the store's policy (`_bake_kernel` treats a kernel with no
`recorded/<arch>/` as sources-only).

A store can also take the recorded demos as sources and builds with no recordings, as the
lessons and case studies always install. `bake --sources-only` and
`offer --sources-only` (`bake(sources_only=True)`, `offer(sources_only=True)`)
build, tag and mark every kernel as usual, the arch fallback included, but
never call `seed`, so no run, ktime, trace or profile row enters the store, and
each kernel's report row says `sources_only: true` with `seeded: []`. An
offer then also skips the repairs, because every repair re-seeds a recording.

The store's offered record (the item store's `tutorials` head, which
`python -m lineinfo_split.tutorial offered --data DATA` prints; in a store carried from the old
layout, that first read turns the carried `tutorials_offered.json` into the head, so it may
write) carries
`sources_only: true` from then on. A sources-only bake writes it before its
first build, whole or `--kernel`, so a bake that fails part-way still leaves
the policy. The key is apart from the offered names. A kernel joins `names`
and `installed` only once it is built, so one whose build failed is neither
offered nor taken for deleted, and the next offer installs it, sources only.
Every offer of such a store writes the key again, and so does a sources-only
offer that has nothing left to offer. The hosted studio's start-up offer passes the
option (`studio/cloud/_app_image.py` `offer_tutorials`), so a store restored from the
Volume that was seeded before the hosted tutorials went sources-only records it and
seeds no recording again. An offer without the option reads it there and keeps to it, so the serve's
`tutorial_offer` op and a supervisor's start never seed recordings into
such a store. The record decides, rather than each caller, because it
travels with the store, so no caller has to remember how the store was
installed. A store that already holds seeded rows keeps them, because the option
stops new seeds and removes nothing.

## Starting kernels for a new person

Every new account, including a temporary account, gets its starting kernels when the workspace
is made. The tutorials above stay separate.
Changes to `demos/starting/starting_kernels.toml`, the only list, reach only accounts
created after the release. Each row gives the workspace `name` and exactly one of `source` and
`template`. The `default` row opens first. The `guest` row is for the door's preview alone. A
`retired` row is no new workspace's, but its `arch` and `ref` still apply to the copies older
installs made, and New kernel offers fresh copies of it under Tutorials.

A `source` names a directory under `demos/`, either a tutorial's own directory or one under
`demos/starting/`. Its CUDA file is named after the directory and each plan after the function
it launches. A `template` names a [New kernel template](CATALOG.md#the-templates). The bake calls
`kernel_new` with the row's name and template id, so the files, main file, saved plan and any
inline SASS patch match what the dialog creates.

| Workspace name | Template id | Minimum target |
|---|---|---|
| `base_sass` | `sass_playground` | `sm_90` |
| `base_microbenchmark` | `sass_microbench` | `sm_80` |
| `base_multifile` | `multi_file` | No template minimum |

Below a template's minimum target, the bake reports that kernel as `unbuildable` and continues
with the other rows.

Most `demo_*` rows, and `megakernel_llama3_sota`, set `compare = true`. The install writes
`compare_default: true` in the kernel's `meta` head, which travels in the bake's pack and appears on
its `/api/subjects` row. The owner's install writes the same mark. Existing kernels keep their metadata.
The mark leaves the kernel in the ordinary picker list and [starts Run and Perf on the source's
reference](COMPARISONS.md#3-run-and-perf-compare-chooser-lxcomparesel) when available, or on the pinned reference when a starting row names `ref`.

A row may also set `arch` (for example `arch = "sm_100a"`) to compile and verify that kernel for a
specific SM architecture even when the workspace targets another, and `ref` to pin an earlier
non-guest starting kernel as its separate-file comparison reference (`ref_set`). The retired
`megakernel_llama3_sota_ref` and `megakernel_llama3_sota` rows use both, so the workspaces that got
them hold the standalone pure-CUDA reference and the SASS-only Llama-3.2-1B dual-die B200 decode
megakernel ready to compare on B200.

A new person's serve builds none of them. The people front builds the set once per release, arch and
build settings, which is the bake (`serve/starting_bake.py`), and every new person's serve imports
that one build. The bake is a child process, `python -m lineinfo_split.serve.starting_bake bake`, at
nice 19 in a person's cgroup of its own, so the people's memory counts it. It starts once the front's
admission lets its room through, `admission.INSTALL` (3.25 GiB, what one person's install reserved when
each person built their own, or the whole of what admission lets through under a smaller people's cap), and
holds that room until it ends (`serve/people.py:_bake_room`). It runs
`lineinfo_split/starting_kernels.py:install` offline into a store that belongs to no person,
`<people dir>/.starting/<arch>-<key>/home/`, waits up to `BAKE_CHECK_WAIT_S` (600 s) for each kernel's
inline SASS check that the install left running and fails a kernel whose check did not pass, deletes from the store whatever a kernel that failed
part-way left there (waiting up to as long again for a check that still holds its kernel), then exports that store as one `.kscopepack` and writes the bake's record,
`bake.json`, last. The record holds the key, the pack's sha256, each kernel the install built with its
artifact's cubin sha256 (an imported DSL kernel names its cubin under `import`), each kernel that failed
with its words, the failed kernels no try would build for the arch (`unbuildable`), which try of the key
it was, the passes of the run gate the bake's checks recorded, and the map of the Python code that built
it (`rsi_core.identity.CodeMaps`). The bake process runs `serve/starting_bake.py` as `-m`, which the code
map leaves out, so it imports that module under its own name too, and the map names it beside
`starting_kernels`: a release that changes only either file bakes again. The child passes the serve's
`kernel_delete` in to `starting_kernels.py:bake`, which imports nothing of the serve.

The key (`starting_kernels.py:bake_inputs`) covers the bytes of the manifest, the source directories
of the rows a person gets and `serve/kernel_templates.py` when any of those rows uses a template.
It also covers the arch, the people's build settings as a person's serve writes them
(`serve/personal_backend.py:person_settings`), the build child's environment (`tutorial_ops.child_env`,
which holds no credential: not even the people's KernelBox token, `KSCOPE_PERSONAL_KBOX_TOKEN`) less what differs between processes of one release (`TMPDIR`, `HOME` and the
like, the start time and console id the supervisor stamps on each front, `KSCOPE_DEPLOYED_AT` and
`KSCOPE_OWNER_CONSOLE_ACTOR`, and `pipe_memo`'s stamp on each child), nvcc and every file its plan runs
(`toolchain_identity.nvcc_release`), every NVRTC library a build may load by its bytes (a link by the bytes it resolves to), nvdisasm and
cuobjdump (by the file `PATH` finds when `CUDA_BIN` has none), and the inline SASS verifier's identity
(`inline_sass/patch.py:verifier_identity`, read from disk even in a front whose own code went stale).
The release's stamps, `KSCOPE_RELEASE_SHA` among them, count too, so a release of other files bakes
again even where nothing else in the key names a file it changed, such as a table the scheduler reads. A
bake of that key is reused only while the code map matches the code this front runs, so a release
that changes the build code bakes again. A front bakes at its start (`serve/startup.py`), at a
change of the people's settings or arch, and at a new person's start if none began, the arch changed,
or the last bake failed for good 15 minutes (`BAKE_AGAIN_S`) before. After a release switch the new front's
key is a new one, so new people wait with the waiting words until its bake stands, about 3 minutes on a
quiet box and longer while it waits for its admission room. The release before's bake is not offered
meanwhile, because a build reads release files that nothing cheap proves unchanged (headers the build's own
defines include, files the release's links resolve to), and only the release's stamps in the key cover them.

The key names nvcc's files by their stat less the ctime that a release's prune moves
(`starting_kernels.py:_nvcc_identity`), and in a stamped self-host release it names the release's folder alike
however it is spelled (`release_spellings`): `KG_HOME/current`, the real folder, and what a caller adds. Each time
a bake stands, the front writes `inputs.json` into its folder (`starting_bake.py:BAKE_INPUTS`, mode 600): the arch, the settings, the
build child's environment, and a digest of each part of the key. It withholds the value of any name that may hold a
credential (`_WITHHELD`: a credential's word anywhere in the name, a URL with a password, every name
`RSI_TOOL_ENV_PASS` lets through) and lists those names.

An update reads it before its switch. The new release's `cudaexplorer bake-fastload` runs
`studio/cloud/selfhost/_kg_service.py:bake_starting_ahead` last, within what the fast-load bakes left of their 600 s
bound, and only for a release of the live release's bundle. That runs the new release's
`python -m lineinfo_split.serve.starting_bake ahead` in the live front's environment as it will be after the switch
(`starting_ahead_env`): the new release's sources, scheduler data, stamps, oracle pin and real folder, and the
front's other `KG_HOME/current` paths as they are, because the inline SASS verifier's identity holds most of its
knobs by their literal value. Until the switch those paths name the live release's toolkit, which a release of the
same bundle shares. It bakes the start kernel, then the whole set, into `.starting/` beside the live front's bake,
which it leaves alone, and keeps the whole set only if no kernel failed. A front leaves a bake made ahead for
another release alone for as long as that release's folder is there, across its own restarts (`_made_ahead`).
After the switch the new front finds that bake ready, offers it at once, and says the line the release checks wait
for (`_say_baked`: "are baked for <arch> in 0 s (try 1, made before the switch)"). A new bake made ahead for a
release removes the older ones made for it (`_drop_ahead`). When anything differs, the new front's key differs, so
`_ready` refuses the bake and the front bakes at its start as before, and it says which parts of the key differed, and which
names of the environment, never a value. A box with no record (a new install, a front that never baked) makes no
bake ahead and says nothing.

A bake in which kernels failed is offered at once, so new people get the others, and is made again 2
minutes later (`BAKE_RETRY_S`) into a folder of its own, `<arch>-<key>-<try>`, three tries in all
(`BAKE_TRIES`); a kernel no try would build for the arch (a DSL build made for other arches, a kernel
below its floor, inline SASS the arch does not take) is no reason to try again. A try that fails more
kernels leaves the bake that stands. A bake that failed as a whole is tried again the same way, and new
people wait meanwhile. The
verifier's identity can take tens of seconds the first time a process asks for it on a busy box (and
milliseconds after that), so even a reused bake is offered about that long after a front starts. When a bake stands, the front
removes the bakes of other keys and keeps the other tries of its own. The `.starting` directory is no person's: `people_store.py:person_dir_ok` refuses a dot name, no
person's read roots or view include it, `people_store.py:personal_data_present` counts it as no person's
bytes, and a switch away from personal retention removes it.

A new store's serve takes the bake (`serve/starting_bake.py:take`). The front copies the pack into the
new home and names it, with its sha256 and the record, in the serve's start config. If the bake is
still running, the front names it in a `starting` note once it stands, and `/api/subjects` says
`starting_queued: true` meanwhile. The serve checks the pack's sha256 and imports it with the store
import's own checks (`serve/store_ops.py:import_checked`), which re-root each kernel's picker row into
the person's own work dir. It reads the pack only as a regular file of the bake's size, since the home is the
person's. It records each pass of the bake's record for exactly that kernel's cubin among the bytes the
pack laid (`verifications.STARTING`, which counts in its own kernel only), because a pack carries no
verification; a kernel an earlier import laid before it was cut off counts as laid, so its passes are
recorded at the next start, from whichever try of the key its cubin shows it came from (each offer names the
other ready tries of its key), even one the try that stands failed. A kernel of the pack that names a
kernel the store took before (an alias of another kernel's version, an item path in one of its JSON files) is
left out with it, and so are a kernel and its reference twin together (`items/pack.py:_Pack.leave_out`), as
that kernel may be gone. Such a kernel is named in `starting_failed` with the words "it builds on a starting
kernel this account took earlier", unless the store already holds a kernel of the person's own by its name,
which it keeps, as the import would. Then it removes the pack and updates the
store's install record, `.starting_kernels.json`, which also keeps the bake's key and kernels for the release checks.
Nothing is compiled, nothing runs on a GPU, and no op worker starts. Each person's copy is their own
files and never a link, because every person's serve runs as one Unix user, so a shared inode would
reach everyone. A kernel the bake could not build is missing from every new person's store and named
in their `starting_failed`; the others are there. While another try of the bake is to come, a store with
a failed kernel stays unfinished, so the person's next start takes the kernels a later try built. A bake
that failed for good leaves the store's install unfinished too, so the person's next start takes the
next bake.

While the front makes a key's whole set, it first bakes the start kernel alone (`starting_bake.first_names`:
the default, the kernels it is pinned to as its reference and every kernel pinned to any of those) into
`.starting/first/<arch>-<key>/`. That takes seconds; its child is stopped after `FIRST_TIMEOUT_S` (300 s)
once its room in the people's memory is let through, and a stand while no whole set stands may make it again.
The front offers the result as `partial`. A new person's serve takes it, so their page opens the start kernel while the whole
set is made, and then takes the whole set from the front's next note, which leaves out what the first take
laid. The whole set's offer names the first bake among its earlier tries, so a cut-off import of the start
kernel still gets its passes. The first bake's folder is one level down, so nothing that looks for a
whole set takes it for one, and its log line never says "are baked" or "bake failed", which the release
checks wait for. A key whose whole set stands is offered whole, as before.

A starting kernel's cubin and PTX name the path they were built at, because the line table and
nvcc's module ids hold the absolute source path. So a person's
starting kernels name the bake's folder, `<people dir>/.starting/<arch>-<key>/home/work/...`, which
names no person, and a kernel the person builds again names their own folder, as any build does.

The install reads nothing but the release's files, so no edit by the owner or by another person can
reach the next new person. For CUDA source directories, `starting_kernels.py:person_copy` replaces
each other starting tutorial's id in comments with that kernel's workspace name, so "Next: mma_tile"
reads "Next: demo_tensor_core_profiling". A kernel keeps its own id because its function and
help topic use that name. Ids of tutorials outside the set stay unchanged too.
The import leaves alone a name the store already holds.
While it runs, `/api/subjects` says `starting_pending: true`, its `start_kernel`
names the default, and `starting_failed` names any kernel that did not build, with the refusal's
words, because a person serve's own output goes nowhere. Once it ends, `starting_bake` gives the
bake's key and kernels. A page that opened before the kernels were in waits for them and then opens
the default (`webui/app_nav.js:awaitStartingKernel`).

The default is `demo_saxpy_fma`, a SAXPY whose inline SASS multiplies and adds
in two roundings where its reference twin's FFMA rounds once, so its run's H5 shows where they
differ. `/api/subjects` names the default on every serve, the owner's included, and a page with no
saved pick opens it whenever the workspace holds it, else `inline_sass_tour` or `complex_math`
when the workspace holds one (`webui/app_nav.js:welcomeKernelPick`), else the first kernel listed. An owner's workspace
existed before the set, so it gets a starting kernel only when the owner asks:
`tutorial_offer {starting: true, only: ["demo_saxpy_fma"]}` on its serve, or the door's owner API
`starting-kernels` on a hosted studio, builds each named kernel
the workspace lacks and keeps every kernel it holds. Without `only` it offers the whole set. The
owner's store gets no install record, so a later person's install is unaffected.

### The default starting kernel's recorded results

In a person's workspace, only the default starting kernel gets the recording in its source
directory (`demos/starting/saxpy_fma/recorded/<arch>/`, the same `tutorial@1` bundle as a tutorial's),
so the first page a new person opens shows a run, its traces, its timeline and its timing
before anything ran (`starting_kernels.py:_seed_recorded`). The guest preview uses its own row.
This release ships no recording for `saxpy_fma`, so its install row's `recorded.why` says so and the
kernel installs without seeded results until one is recorded.
Recorded results carry the usual `seeded` block, so the page labels them as recordings.
The bake's pack delivers the default kernel's results to each new person. A starting
kernel is not named after its directory, so the recording is made and seeded under the kernel's name in
the store: `record_tutorial.py --kernel demos/starting/saxpy_fma --name demo_saxpy_fma`, and
`tutorial.seed(..., name=)`. A recording of another name or another arch seeds nothing, and so does a
bundle that is broken in any way. A recording of another source follows the seeding rules above (it
seeds only as the earlier source that `recorded/unverified.json` names). In each case the kernel
installs all the same, and its install row's `recorded.why` says why nothing was seeded.

### A starting kernel a DSL built: demo_triton_dsl

`demo_triton_dsl` is a Triton kernel. No serve has Triton, so its
PTX and SASS cannot be made again on the serve, and the release ships the build instead. Its
directory, `demos/starting/triton_dsl/`, holds no `.cu` but one directory per arch: `sm_120a/`
(RTX PRO 6000 and RTX 5070) and `sm_103a/` (B300), both captured on Modal with
Triton 3.7.1. Each holds the capture's import bundle in `bundle/` (the cubin, PTX, IR stages, the
Triton source and a launch captured on that cubin, [IMPORT_BINARY.md](IMPORT_BINARY.md)) and the
plan of each function beside it (`vadd_kernel.toml`, a `[param_bytes]` plan that replays that
launch). The bundle cannot hold the plan, because the validator refuses any file it does not list.

The install imports the bundle of the workspace's arch under the row's name
(`tutorial.py:import_kernel`). It goes through the serve's own import op in process, with the name
as a keyword the op takes from no request (`serve/import_ops.py:_op_import_binary`), so the kernel
carries everything an import writes (its `import.json`, the stored launch, the IR sidecars and the
index row's `origin: "import"`), and storage treats its build as one it can never make again. The
code that once knew an import only as `imp__<subject>` asks its import record instead: the page's
launch overlay (`serve/import_launches.py:overlay_name`), `load_export`, whose entry keeps the
subject's `imp__` name because the program's loader looks it up that way, and `import_ir`'s version
check. Its catalog row shows the kernel by its name. Then the plan goes in as any starting kernel's
does. A workspace whose arch has no build does not get the kernel, and `starting_failed` says which
arches the release ships. A resumed install takes the kernel as its own only while its import record
names the shipped cubin, it has no SASS edit and its plans are the release's.

An imported kernel runs only by replaying a launch captured on its exact cubin, so a build for a new
arch needs a run of the Triton program with the capture on, on a GPU of that arch:
`capture/examples/triton_vadd_modal.py` runs the capture's GPU launch case `triton_vadd` on a
Modal GPU and writes the bundle it checked. Its ptxas check reads verified on a serve with the
shipped ptxas builds (`KSCOPE_IMPORT_PTXAS_DIR`, which holds the 13.1.80 build that Triton 3.7.1 used).

## An install that existed before the tutorials

A first start copies the image's baked seed, tutorials included. A state
that already exists (an install updated with its state kept) gets nothing
from the seed, because its catalog, run, trace and version items would have to
be merged by hand. Instead, after the door is
up, the studio's lease holder (`studio/cloud/app.py` `offer_tutorials`) asks
its live serve for the `tutorial_offer` op (`{"arch": "sm_90a"}`). The op
holds the lanes of every shipped kernel name and its `__ref` twin
(`serve/tutorial_ops.py:lane_names`), so a user's op on one of them queues
behind it, and it holds the shared side of the serve's RW gate, so the
idle loop's picker warm-up does not run until it ends. It runs

```bash
python -m lineinfo_split.tutorial offer --data DATA --work WORK --arch sm_90a [--again]
```

as one child process at nice 19, which builds each shipped kernel the
state was never offered through the same ops as the bake, and seeds it when it
is a recorded demo and the store is not sources-only. A shutdown stops
the serve, and the op with it, before the last sync.

A release script for a long-running serve can ask it the same way, after the
switch: first a dry run (`{"dry_run": true}`), which changes nothing and
reports `would_upgrade`, `would_install` and the rest, so the release log shows
a replacement before it happens, then the offer itself. An op does not stop
when its client goes, so a slow first offer goes on in the serve.

- The store's offered record (`tutorial-offered@1`, the item store's
  `tutorials` head, `tutorials_offered.json` in a store from the old layout)
  records the shipped set's content hash (`set`, from `set_hash`: sources,
  build.json, plans, manifests, `shipped_sources.json` and `tour.json`) and
  the names offered. The same set
  does nothing on the next start, and an unrelated release leaves the hash
  unchanged. The registry is in the hash because a change of reading order or
  membership must re-tag the catalog, so a `tour.json` edit re-offers. A whole
  bake writes the record too, so a first start's offer does nothing.
- Before a kernel's first write the record names it `pending`. An install
  cut off before it wrote anything under its name (see "in use" below), or
  whose leftovers are all provably its own, is done on the next start.
  Provably its own (`tutorial.own_leftovers`) means only work dirs are left,
  with no artifact, catalog row or version-store build, and every file in them
  matches by its path and exact content, never by its name alone. That is a
  file the install's `launch_spec` step writes (its lock included), with the
  bytes that step writes when run on a scratch state, or the kernel's source
  with the shipped bytes. Those files go first. Each one is moved aside within its
  directory, through directory handles that never follow a symlink, and judged
  by its bytes again before it goes, so a file written meanwhile stays.
  One cut off later is left as the user's, because the user may have changed
  or added anything there since (a source, a plan, a build setting, a SASS
  undo, a file), and nothing tells that apart from the install's own writes.
  `not_upgraded` then says to delete it and offer it again, which installs it
  afresh (`again: true`, which also works after an upgrade history). A failed
  install leaves what it wrote, for the same reason, except leftovers provably
  its own, which go (`artifact_delete` could not remove a bare work dir).
  `failed` says what failed, briefly, and what to do: delete it (and its
  reference twin) and offer the tutorials again, or only offer them again when
  nothing is left. `failed_errors` keeps the whole error. What a failed install
  leaves keeps the name in use, so no later install builds over it, and it is
  no installed tutorial, so no upgrade does either. An interrupted or a failed
  install is recovered that way, by hand. Redoing one on its own would need
  proof that nothing under its name changed since it began, and on a hosted
  studio that takes a guard that refuses the user's writes to a name while it
  installs. Add one if the logs ever show cut-off installs are common. A name
  stays `pending` (and `upgrading`, for an upgrade) until its own work ends,
  so a second cut-off start still sees the first one's names. A start
  that resumes a cut-off run counts toward `MAX_ATTEMPTS` before its first
  write.
- A kernel offered before and deleted since is not offered again, even
  when the set changes. `again: true` (the op, or `--again`) asks for every
  shipped kernel the state lacks. A name in use is never touched
  (`tutorial_bundle.name_unused`): an artifact, a catalog row or a work dir
  of the kernel or its `__ref` twin, a build of either still in the version
  store, or a reference pin on anything but the twin's own build. What
  `artifact_delete` keeps on purpose does not count, because it is a deleted
  kernel's history that a new install sets again: the version descriptors and
  aliases whose snapshot files it removed, the patch and variant builds, the
  twin build the reference pin holds, and the run rows.
- Every outcome is one log line (`[studio] tutorials: ...`, in the
  container's log, not the installer's) and the status's
  `container.boot.tutorials`, which the owner console shows as its
  Tutorials row. A failed install that wrote nothing is tried again when the
  set changes. A pending install is redone only from nothing (above), and a set
  whose offers keep getting cut off is given up after `MAX_ATTEMPTS` (3)
  starts.
- An unknown state offers nothing: an unreadable `data/index.json` (the
  first build's index merge would replace it), run catalog (`rindex.json`) or
  trace catalog (`tindex.json`), whose rows the seed adds to, or an unreadable
  record. An unreadable registry (`tour.json`) also offers nothing, and refuses
  `registry_unreadable` before any write (`tutorial.registry_unreadable`),
  because discovery would find no tutorial in it and retire every one.
- A state seeded before the record existed (an image that baked the
  recorded demos before this rule) with any of them still present counts every
  recorded demo as offered, so a missing one was deleted. A sources-only
  tutorial that shipped later was never offered to such a state, so the offer
  installs it.
- Every start also repairs. The studio's default persistence
  (`essentials`, `studio/cloud/persist.py`) keeps the run and trace indexes
  but not `ktime/`, `sasstrace/`, `ncu_reports/` or the trace files, so an
  installed, unedited recorded demo whose seeded files a restore dropped is
  seeded again (`report.repaired`), the set unchanged or not.
- The seed (an install's, a repair's, a re-seed's) stamps every row it writes
  (a run, a trace, a block-trace diff, a timing entry) with `seeded_sha256`,
  the sha256 of the row's own content. It replaces or drops a row already
  there under one of its ids only while that row is still its own
  (`tutorial_bundle.seed_owns`: the stamp is still its content, or a row
  seeded before stamps still has its `seeded` block, because no op edits a
  seeded row in place). Each row also records the sha256 of every file it
  names (`seeded_files`), and a file already there is written over only when
  it has those bytes (a trace's `trace_sha256` and a profile page's `sha256`
  do for rows seeded before them) or the very bytes the seed writes. A row
  somebody changed, or one whose file somebody changed or left with no row,
  stays with its files, and the seed's report marks it `kept`. A seeded file
  that is missing is written again either way. The seed replaces and removes
  files the same way as the leftovers above (moved aside and judged again,
  a new file linked into place so nothing that appeared meanwhile is written
  over), and a file with another hard link is never the seed's. The seed
  judges a run or trace row inside its catalog's lock, and refuses a bench
  ledger it cannot read, because its writer would read it as empty.

## Upgrading a tutorial an offer installed

A kernel an offer (or the image's bake) installed keeps the source it was
built from. When a later release changes that source (a reworded comment, say),
the next offer replaces the installed copy, but only when it is
an unedited older shipped version (`tutorial_bundle.upgrade_check`):

- the record's `installed` names it (never a kernel the user had) and its
  artifact is still there (a deleted tutorial stays deleted);
- its source's sha256 is in `demos/tutorial/shipped_sources.json`
  (`tutorial-shipped@1`), which lists every version of each `<kernel>.cu`,
  launch plan and build record (`build.json`) ever committed. It is generated
  from git history plus the working tree by `studio/kernelscope/scripts/tutorial_shipped.py`
  (never by hand; `--check` says whether it is current, and a shallow clone
  refuses), and run it whenever a tutorial's source, plan or build record
  changes. It ships with the rest of `demos/tutorial`;
- every launch plan in `work/<kernel>/plans/` (the twin launches with these,
  so plans an older build left in `work/<kernel>__ref/plans/` count for
  nothing) and the build record in the kernel's and the twin's
  `launch_spec.json` are shipped versions too (or, for the twin, the record
  its last build wrote, which the same write keeps beside it as `twin_build`;
  an edit of the record leaves `twin_build` as it was, so the two differ), no
  patch is a SASS edit (only the build's own `inline-sass` patch, and the
  patches a tool records for its own measurement, which carry a kind in
  `patch_stack.py:TOOL_PATCH_KINDS`, such as a Warp timeline's ktime shards),
  and the twin built for the current build is the twin of that source (a twin
  of an earlier build is replaced by the next build of the twin), so an edit
  of any of them is the user's;
- each kernel's source in `work/` (`<kernel>.cu`, or `<kernel>.cu.orig` where
  the inline-SASS pre-pass keeps the source beside its rewrite) is its
  artifact's source, and every file the last build's `tree_record.json` names
  still has its recorded bytes, so a hand edit there is the user's too (a
  source with no artifact beside it, which a build cut off before its artifact
  leaves, counts as edited);
- the user did not put it back after an earlier upgrade (the `from` of a
  finished or restored entry in the record's `upgraded[<kernel>]`; see below
  for what counts as finished);
- nothing is lost: every build the rebuild moves off (the artifact's version,
  each patch's, the twin's) is in the version store with its snapshot files,
  where its runs and captures stay readable.

Anything else is left as it is, and the report says why under `not_upgraded`
(`its source 1a2b3c4d5e6f is no shipped version (edited, or one this release
does not list)`, `its launch plan bug_hunt/flag_hang is edited`, ...). With no
readable list, nothing is replaced and the report says so.

The replacement is the bake's build under the same name (recompile, twins,
plans, seed when recorded, tag, bookmark), so it adds a version and rows and
deletes none. Before its
first write the record names it `pending` and gets an `upgraded` entry
`{from, to, prior_version_id, prior_ref_version_id, arch, build?, prior, at}`,
and the prior source, plans and build record go to
`data/tutorials_prior/<kernel>/<sha12>/<kernel>/` with `prior.json` beside it.
So the prior version stays readable. Its build is in the version store (the
History pane, `GET /api/version/<prior_version_id>/source`, MCP
`get_version`), and its runs, captures and recorded rows keep pointing at it.
A finished upgrade marks its entry `done_at`. A failed rebuild puts the prior
version back (`upgrade_failed` says so). When the artifact is at the prior
source after that, nothing was replaced, so the entry is dropped even if part
of the undo failed (`undo_failed` says what), because a kept entry would read
as the user putting the prior back. When the source moved and the
prior cannot be rebuilt, the entry stays so that `restore` still works, marked
`failed: <why>`. Either way the record's `retry_upgrade` names the kernel,
and the next offers try the upgrade again, even of the same set, up to
`MAX_ATTEMPTS` times per set (then the start says it gave up, and `again: true`
tries once more). An offer that refuses a retry for now (a guard above fails)
keeps it queued and counts it as a try, and a kernel whose tries are spent is
left alone even when another one's retry starts the offer. A failed install
leaves what it wrote (see above). "Put back by the user" comes only from an
entry marked `done_at` or from one that `restore` marked (`restoring`,
`restored_at`), never from one marked `failed`. An entry from before these
marks counts as finished unless it is the kernel's last, the artifact is at
its `from`, its `to` is the shipped source with a recording for its arch, and
the state holds no seeded capture of any build of `to`
(`tutorial_bundle.never_finished`), because a finished upgrade always seeded
one and a failed bake never got that far. The offer drops such an entry and
retries it. An upgrade cut off half-way (`pending`) is finished as an upgrade
on the next start, never redone as an install (a failed install removes what
is under its name). A kernel with any upgrade history (an `upgraded` entry,
`upgrading`, or a `tutorials_prior/<kernel>/` snapshot) takes the install path
in one case only. That case is `again`, for a kernel the user deleted whole:
its kernel, its twin and both work dirs are gone, and no work of its name is
open (`pending` or `upgrading`). The install then ends its history first. The
prior snapshots move aside to `tutorials_prior/<kernel>.closed-<time>/` (kept,
so a later upgrade saves its own), and the `upgraded` entries move to the
record's `closed_upgrades` (the report says `history_closed`, a dry run
`would_close_history`), so a restore has no prior to rebuild over the new kernel.
If that install is cut off, it resumes as any install does.
Otherwise such a kernel goes on as an upgrade only when every guard above
holds, else it is left and `not_upgraded` says why (a deleted one stays deleted).

To put a replaced kernel back, see first what a restore would do (a dry run
writes nothing), then restore:

```bash
# the serve's op (holds the tutorial lanes, like the offer); MCP: tutorial_offer {restore: "bug_hunt", dry_run: true}
curl -s -X POST localhost:8321/api/tutorial_offer -d '{"restore": "bug_hunt", "dry_run": true}'
curl -s -X POST localhost:8321/api/tutorial_offer -d '{"restore": "bug_hunt"}'
# or on the serve's host
python -m lineinfo_split.tutorial restore --data DATA --work WORK --kernel bug_hunt --dry-run
python -m lineinfo_split.tutorial restore --data DATA --work WORK --kernel bug_hunt
```

The restore's dry run reports `would_restore {from, to, arch, prior_version_id,
prior, redo}` (from is the source now, to is the prior one, and redo means it
finishes a restore cut off half-way), or `would_refuse`, the exact refusal the
restore would give (`{ok: false, stage, code, error, hint?}`, `edited` with what
changed, or `no_prior`). Both run the same checks (`tutorial._restore_plan`),
so they cannot disagree. `restore` takes no other key but `dry_run`, and it
must name a kernel in `installed_kernels()`.

It rebuilds the saved prior inputs for the arch they were built for. On the
same paths and toolkit that is the same build (`same_build: true`), so its runs
are current again. A restore refuses (`no_prior`) when no upgrade replaced the
kernel or it is the prior version already, (`other_version`) when its source
is another shipped version than the upgrade made, and (`edited`) when it changed
in any other way since the upgrade. Later offers leave a restored kernel alone.
Each upgrade's offer result carries the same restore line, dry run first.

The dry run (`tutorial_offer {"dry_run": true}`, `offer --dry-run`) writes
nothing at all and reports `would_upgrade {kernel: {from, to}}`,
`would_install`, `would_repair`, `would_reseed`, `not_upgraded` and
`not_reseeded`. The host release prints it first. The studio's start does not,
because no one reads a start's log before the offer acts, the replacement is
reversible, and a second pass would double each start's offer cost. Its
`[studio] tutorials:` line and `container.boot.tutorials` name what was
replaced and how to restore it.

The repair of dropped capture files counts only the current build's seeded rows.
A replaced build's rows keep their files where the state still has them, and a
re-seed of the new build could not bring theirs back.

A native recording that ships later replaces a stand-in on the next offer, also
through the repair path (the source is unchanged, so no upgrade would). An
installed kernel whose current build shows another arch's recording (sm_120a
showed the B300 one, "different build") while `pick_recording` now picks its own
arch's, recorded from the same source, is seeded with that one. The stand-in's
seeded traces, block-trace diffs and timing entries of that build go. Its run
rows stay, as every run row does (the run catalog is history), and the new rows
are the newest, which every reader shows. A stand-in row or file somebody
changed (its file no longer has the bytes the row records) stays. The report
names it under `reseeded {kernel: {from, to}}` (dry run: `would_reseed`). A
kernel the user edited (its source, a launch plan, its build settings, a SASS
edit, its twin, which are the upgrade's checks) keeps its stand-in, and
`not_reseeded` says why. Once the native rows are there, later offers do
nothing. A newer recording of the same arch and source (a re-record) is seeded
the same way, reported with `newer: true`. Each seeded block names its bundle
(`archive`, the archive's sha256 prefix, since `recorded_at` is only a day; a
block seeded before it existed compares `recorded_at`). Once the picked
recording's rows are there, the files the replaced recording's run rows name no
longer count for the repair of dropped files, because no re-seed brings them back.

`studio/kernelscope/scripts/tutorial_state_fixture.py --data D --work W --out DIR` makes a small
test state from a real one in the item store's layout. It only reads: the layout
stamp, the offered record, the tutorials' artifacts, heads, every item of theirs
whole and their work dirs. It renders the views again from what it copied, and it
writes `fixture_manifest.json` with every copied file's sha256. A real
state holds a host's paths and its user's kernel names, so a fixture stays
machine-local.

## An edited lesson's launch plan

A shipped kernel's launch plan is sized for its shipped source, so an edit of a
size in the source (a row width, a block size) can outgrow the plan's grid and
buffers, and a run then reads past them. For a kernel an offer installed, the
reply of the plan op, of a build and of every GPU op on the kernel or its twin
carries a line in `warnings` while the plan file the op reads is byte for byte
a shipped one and the source is no shipped version (`tutorial_bundle.plan_note`;
a build judges the source it posts). Every MCP detail level keeps the line. It
refuses nothing. It goes once the plan is saved with other bytes, the op names
another plan, or the source is a shipped version again. `shipped_sources.json`
pairs no plan with a source, so the line cannot tell whether the edit changed a
size.

## Loading needs no GPU and no ncu

The stored-capture readers are hermetic: `ktime_get`, `sass_trace_get`,
`bench_ledger`, the static trace files, `profile_get` (by `run_id`, or the
newest for `{name, function?, patch_id?}`) and `profile_source` (the
shipped per-instruction page). The NCU profile tab asks `profile_get` on the
way in when the subject shows no profile and draws the stored row
(`ncu_summary` tiles, the raw metrics, a "stored profile" line). Before any
run, Overview and Timing draw the newest timed `bench_ledger` entry of the
build on screen (the seeded one on a first visit to a recorded demo). Every
pane that draws a seeded row labels it with one chip from
`webui/seededchip.js`: `recorded on <gpu>`, plus `(<arch>)` when the nearest
recording was seeded (Seeding rule 5) and `different build` when `build_match` is
false. Its hover holds `recorded_at` (OUTPUT_PANE.md "Recorded captures"). One
pill at the end of the pane bar (`webui/seededbanner.js`, which covers no pane
and moves nothing) says once per kernel that the results are recordings and who
can run kernels here: a signed-in person reads that they can too, and on a serve
of one's own with a GPU boundary (`Panes.execAvailable`) it says that Build runs
them on the user's GPU. Without a boundary it says only "These results are
recordings from <gpu>.". It is stronger when `seeded.arch` != `seeded.host_arch`,
and only that stronger pill speaks to a guest on the door's preview, saying that
registered users can run kernels on this server's GPU. The preview holds the
guest starter's kernel alone (`preview_build.py` installs the starting list's
guest row and refuses a catalog with anything else), and each pane labels its
own recordings.

### Screenshots of a stored capture without a GPU

For screenshots of a real capture with no GPU run, use the shipped tutorial
recordings. Make a private webui folder that symlinks every file of
`studio/kernelscope/webui/` except `data/`, with its own `data/` and work folder
on a disk with room. Start a serve from `studio/kernelscope/` with
`KBOX_MCP_OFFLINE=1`
(`../.venv/bin/python -m lineinfo_split.cli serve --port <free> --webui <dir> --data <dir>/data --workdir <work>`);
then `POST /api/tutorial_offer {"arch": "sm_120a"}` installs the tutorials with
their stored runs (about 10 minutes on a busy box). In Playwright call
`AppLive.loadKernel('<name>.json')`, `selectFunc(fn)` and
`OutputPane.selectTab('sasstrace')`: the stored run loads by itself, and
`KSettings.set('ui.theme', 'light'|'dark')` switches themes. Stop the serve's python by its own PID, and its warm pool workers
after it.

## Commands

```
# write recorded/<arch>/ from a recording serve's dirs (read only)
python3 studio/kernelscope/scripts/record_tutorial.py --kernel softmax_rows \
    --data <recording data dir> --work <recording workdir> --require all

# image build time: build every shipped kernel and seed each recorded demo, in
# process, compile only, no GPU, no network; writes <out>/data, <out>/work and
# <out>/tutorial_bake.json (a serve's --data and --workdir)
python -m lineinfo_split.tutorial bake --out <dir> --arch sm_103a

# the same with no recording seeded ("A sources-only course")
python -m lineinfo_split.tutorial bake --out <dir> --arch sm_103a --sources-only

# serve a bake (from studio/kernelscope; from elsewhere add
# --webui studio/kernelscope/webui, or / answers 404)
python -m lineinfo_split.cli serve --host 127.0.0.1 --port 8321 \
    --data <dir>/data --workdir <dir>/work

# a running serve: install the shipped set through its op, as the studio's start does
curl -s -X POST localhost:8321/api/tutorial_offer -d '{"arch": "sm_103a"}'
```

The bake calls the serve's op functions in process with an `_OpConfig`
whose `compile_only` is the arch, and forces the KernelBox boundary absent
while it runs (`KBOX_MCP_OFFLINE=1`, put back as it was after), so a stray
dispatch refuses instead of reaching a GPU. First start only copies the
baked dirs. Each kernel's build ends with `tutorial.mark_original`, which
bookmarks the patched working state and its twin as the protected
**original**. `bake --unrecorded` builds only the registered tutorials and
writes no `tutorials_offered.json`, so it is a check and never an image's bake.

The Modal studio image does not bake the tutorials. Its seed, which a first
start with nothing persisted copies into its state dir, is the gallery of
starting kernels (`scripts/install_examples.py`, run by `_build_gallery` in
`studio/cloud/_app_image.py`), and New kernel offers every tutorial. At start
the studio offers the tutorial set (sources only) only to a workspace that took
it from an earlier image (`took_tutorials`), so such a workspace gets the
set's updates.

The reference twin `<kernel>__ref` (`inline_sass_ref`) is built for a
source with a `__sass__` block (the else of each block) or a
`__trace_diff__` block (its else path), `tutorial_bundle.twin_ops`. mma_tile's twin
is the `__trace_diff__` block's FFMA path, with the same loads, plan and inputs.

An arch can refuse a kernel's inline SASS. sm_75 and sm_86 have none
(sm_89 builds softmax_rows natively since inline SASS came to sm_8x), and
the scheduler of record may refuse a block on one arch that it accepts on
another. An arch can also be below what the source needs. `build.json`
`min_sm` (mma_tile: 80, for cp.async and the m16n8k16 mma.sync with f16
inputs and f32 results) refuses sm_75 before any build. When `inline_sass` or
`inline_sass_ref` refuses, or the arch is below `min_sm`, the bake builds
that kernel for its nearest recorded arch at or above the floor instead,
seeds that recording, and records `fallback: {from, to, why}` on the kernel
in `tutorial_bake.json`. Its seeded rows say `arch` (the recording's, which
the kernel was built for) and `host_arch` (the arch the bake asked for). A
sources-only build of a kernel with no recording falls back the same way to the
nearest fleet arch that supports inline SASS, at or above the floor.
The other kernels still bake for the requested arch. Any other
refusal (recompile, plan, seed) stops the bake. The source says the floor
too: mma_tile's `#error` names it when a user rebuilds it for sm_75.

## Size

Payloads are xz-compressed in one archive per arch. The budget is 4 MB per
kernel per arch, manifest and archive together.

## In the picker

The kernel picker ([CATALOG.md](CATALOG.md)) groups the tutorial kernels first. It
reads one block off each scratch row of `GET /api/subjects`, next to the
`tutorial` tag, which `tutorial.tag_catalog` writes at the end of each install:

```
tutorial: {order: 1, of: 5, title: "Inline SASS basics, on a small matrix multiply"}
tutorial: {order, of, title, not_recorded: "not recorded on this arch (...); ..."}
```

`not_recorded` (Seeding rule 6) paints a badge on the row, "not recorded on
this arch", with the whole sentence as its hover.

`order` is the 1-based place (an integer), `of` the size of the set (at least
`order`, and when absent or smaller it reads as `order`) and `title` a short
phrase (it may be empty). The row paints as `Tutorial 1 of 1 - <title>`.
`tutorial_info` takes `title` from the source's first line,
`// TUTORIAL: <name>. <title>.`, `order` from `tour.json` (beside the kernel,
else the shipped one), and `of` from the number of tutorials in the registry,
never from the header. The legacy `// TUTORIAL 1 of 3 — <name>: <title>.` still
parses, and its N stands in for an order the registry does not give. A named
header the registry does not list is no tutorial, which is how the recorded
demos stopped being tutorials while keeping their sources. When an install
meets such a kernel with the `tutorial` block an earlier release wrote, it
removes only the block and the `tutorial` tag, on an edited copy too, and keeps
the row's other tags. A row without the block is the user's own, so a
`tutorial` tag its user set stays. An offer that changes the set also does this for every row with a
`tutorial` block whose name the registry no longer holds, when no directory is
left to visit (`tutorial.untag_retired`). A renamed tutorial is the usual case:
when `sgemm_sass` became `inline_sass_tour`, a store's `sgemm_sass` left the
Tutorials group and stayed an ordinary kernel with its source, edits and
history, while `inline_sass_tour` installed as a new tutorial. A block that is
not an object with a valid `order` is ignored and the kernel stays in scratch,
because the UI never guesses an order. A reference
twin (`<kernel>__ref`) is part of its kernel, so no list shows it.

## Checking the tours

`studio/kernelscope/scripts/tutorial_tour_serves.sh` starts GPU-free serves of the shipped set for
a manual walk in a browser, as "Checking a tutorial" in
[TUTORIAL_KERNELS.md](TUTORIAL_KERNELS.md) asks. It runs from any checkout and
touches nothing in it.

`tutorial_tour_serves.sh start` bakes the shipped kernels of the checkout it
lives in, one bake per arch, and starts one GPU-free serve per arch on 127.0.0.1
(`KBOX_MCP_OFFLINE=1`, no boundary, so every GPU action must refuse). With
`--updated PORT` (on by default, 8426) it also builds a state from the example
kernels only (an install from before the tutorials), serves it and posts
`tutorial_offer {"arch": "sm_90a"}` to it, as the studio does on start.
Everything runs at nice 15, and every build dir stays under DIR (the bake and
the example-kernel pipeline run from their own dirs, so nothing lands in the
checkout). Each serve's PID and start time go to `DIR/serves.pids`. `stop`
signals a recorded serve only while its PID still has that start time. It
signals the process group, then every descendant it found under `/proc` before
the serve died (lane workers start their own sessions), by PID and start time,
never by name. An ARCH label names a directory, so it must be letters, digits,
`_ . -` with no `..`. `--unrecorded` passes `bake --unrecorded`, which builds
only the registered tutorials.

```bash
cd studio/kernelscope
export TOUR_SERVES_DIR=/path/to/tour-serves      # off the checkout; no default
scripts/tutorial_tour_serves.sh start          # sm_90a:8421 sm_100a:8422 sm_103a:8423
                                               # sm_120a:8424 sm_89:8425, updated :8426
# (or just two: scripts/tutorial_tour_serves.sh start --no-updated sm_90a:8421 sm_103a:8423)
scripts/tutorial_tour_serves.sh stop
```

`--reuse` keeps a finished bake. A bake takes a few minutes per arch.
