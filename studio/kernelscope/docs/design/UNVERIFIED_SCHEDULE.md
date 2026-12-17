# Unverified schedule: one marker for every build the scheduler did not vouch for

Some builds ship control words that the scheduler of record did not verify against its floors:

* **forced**: the author asked an inline SASS build to go past an `nvidia_mimicry` floor refusal, for
  example a synthetic microbenchmark that wants a stall shorter than the floor.
* **raw words**: a `__sass__` block written as raw 128-bit words, control bits included, so the schedule
  is pinned exactly as written.
* **audited exact**: an `exact` build whose words the read-only floor audit flags (section 2a).
* **below contract**: a build scheduled with `nvidia_mimicry+rows` or `hardware`, which space rows closer
  than NVIDIA's contract on purpose.
* **sched_forced**: a SASS text edit applied with `sched_force` or `force_words` ([SASS_EDIT.md](../SASS_EDIT.md),
  "Forcing an apply").

All of them use one marker, the field `unverified_schedule`, with one banner and one set of carriers. In
KernelScope the marker is provenance, not policy: nothing in KernelScope reads it to decide whether to run
a gate. KernelBox's `kbox climb` does read it. It refuses a marked build before the GPU unless it is given
`--allow-unverified`, and then journals the mark ([CLIMB.md](../../../kernelbox/docs/CLIMB.md)).

## 1. The field

`unverified_schedule` is absent on a verified build. When present it looks like this:

```json
{
  "kind": "forced",
  "reason": "forced past the scheduler's floor",
  "refused_mode": "nvidia_mimicry",
  "shipped_mode": "exact",
  "note": "The list is what nvidia_mimicry refused. ...",
  "deps": [
    {
      "sentence": "Line 62: `{S2 W- R- B-} FMUL V1` lets `FADD $x, V0, V1` (line 63) read V1 2 cycles after it is written; FMUL's result needs 4.",
      "pair": "`{S2 W- R- B-} FMUL V1` → `FADD $x, V0, V1`",
      "rule": "raw", "rules": ["raw_or_dep", "raw"],
      "reg": "R6", "names": ["V1"],
      "need": 4, "pinned": 2, "short": 2,
      "producer": {"row": 15, "sass_row": 16, "sass": "FMUL R6, R4, R4", "line": 62,
                   "file": "demo13_sched.cu", "text": "{S2 W- R- B-} FMUL V1, $y, $y",
                   "in_block": true, "span": true},
      "consumer": {"row": 16, "sass_row": 17, "sass": "FADD R0, R5, R6", "line": 63, "...": "..."}
    }
  ]
}
```

* `kind` is the machine-readable class: `forced` (the one force mechanism, which lists every bypassed
  check under `forced`), `forced_floor` (the older spelling of the same thing, still read), `raw_words`,
  `exact_pinned_audit`, `below_contract` or `sched_forced`. A `below_contract` mark also carries
  `guaranteed: false`, `variant` (the mode), `pairs` (`[{form, observed, contract, row, classes, sites}]`),
  `sites` and `law_digest`. Its `deps` is empty and its `note` names the pairs. A `sched_forced` mark has
  empty `deps` and lists the diagnostics under `findings`. A trial with `force_words` also records
  `forced_rows`, and it carries the warning in `note` even when `findings` is empty. A new kind needs no
  UI change.
* `reason` is shown verbatim as the banner's title line, for example `"forced past the scheduler's floor"`
  or `"raw words: schedule pinned as written"`.
* `deps` holds one entry per dependency (it may be empty, and raw words may have none), never repeated
  across scheduler tiers. It has the same entry shape as the scheduling refusal's `explain.deps`
  (`inline_sass/sched_explain.py`), so a refusal and the forced build it becomes list the same rows.
  `sass_row` is the row as the SASS pane numbers the patched kernel (from 1, the only numbering the UI
  shows), and `row` is the scheduler's own index of the same row (from 0). `line` and `file` are the
  author's source line, `text` is that line's `__sass__` text with V names, and `names` are the V or
  binder names bound to `reg`. `need` is the spacing the floor wants and `pinned` is the most that the
  pinned control words give.
* `refused_mode` and `shipped_mode` are optional and name the scheduling mode that refused and the one
  that shipped. They are absent for raw words.
* `note` is an optional sentence that the banner prints under the list, for example what the list does
  not cover.

## 2. Where it is set and carried

| Where | Name | Set by |
|---|---|---|
| engine result | `InlineSassResult.unverified_schedule` (`inline_sass/result.py`) | the raw-word path in the driver, and the serve's force path on the retried result |
| request | `POST /api/inline_sass` with `force: true`, or `force: "<base_sha256>"` naming the refused build, so that a rebuild in between is never forced. The refusal card sends the sha. | the refusal card's "Build anyway (unsafe)" button, for one request only, never stored and never a setting |
| reply | the top-level `unverified_schedule` of every `/api/inline_sass` reply of that op (the success, and any refusal after the fork, whose run may have dispatched), verbatim from the result | `serve/inline_sass_ops.py` |
| history | the inline SASS history node (the `patches.json` record of that patch) and its `bind_report` keep it verbatim, so a reload redraws the banner | `serve/inline_sass_ops.py` |
| history text | the node's `canonical_sass` ends `, UNVERIFIED schedule (<reason>)` in history lists and titles | the same |
| version | the snapshot's `lineage.unverified_schedule`. The lineage is hashed into the version id, so only a forced build's id changes. | the same |
| version catalog | each `vindex.json` row's `lineage.unverified_schedule` without `deps`, which `deps_count` counts instead, because no catalog reader reads the list and the lists of many forced builds made the catalog large. The version descriptor (MCP `get_version`) keeps it whole. | `versions.py:_catalog_row` |
| experiment tree | the event's `unverified` (the reason), and a synthesized version node's `unverified` from its lineage | `serve/exptree.py` |
| runs | every `/api/sassrun` reply of that patch and its `rindex.json` row, copied from the patch record. The run that rides the patch is marked by the reply it rides. | `serve/run/` |
| comparisons | `sassrun` keeps the candidate's `schedule_verdict` and any `unverified_schedule` at the top level, and the frozen reference's own fields under `reference`. `bench_pair` returns them under `a` and `b` and saves them under `sides.a` and `sides.b`. | `serve/run/`, `serve/pair_verdict.py`, `serve/pair_ops.py` |
| climb | the CLI's `--json` report beside the candidate's cubin. `kbox climb` copies the kinds, reason, modes, bypassed checks and rows into its journal record and `climb.json`. | `studio/kernelbox/python/kernelbox/climb/build.py` |
| text edit | a `sass_textedit` apply with `sched_force: true` that wrote a finding, or with `force_words: true`: its reply, the patch record and its title, the version's lineage and the run that rides the apply carry kind `sched_forced` | `serve/textedit.py` |
| share links | nothing to carry, because a link holds the kernel's compiled build as `artifact_view.view_of` projects it, never a patch | n/a |
| badges | `schedule_verdict` (the verdict store's word: `state`, `line`, `why`) on the `/api/inline_sass` reply, the patch record and its `bind_report`. Every `/api/sassrun` reply looks up the bytes it dispatches at run time. The page's badge passes only on the store's `verified`, so a missing verdict reads unverified and the marker says why. A deferred check that is still running (`pending: true`) reads `checking…` in the warning colour, with the `why` in its hover. | `serve/inline_sass_ops.py`, `serve/run/`, `webui/outputpane_insass.js` `scheduleBadge` |
| cubin bytes | KernelBox's verdict store, keyed by the bytes' sha256 (`kerneltools.sassedit` `cubin_verdict`). The driver records the marker's kinds as the cubin's provenance. `/data/*.cubin` and `/api/version/<id>/cubin` (header `X-KernelScope-Verdict`), MCP `get_version` (`verdict`) and CompileIQ winners carry the store's word. | `inline_sass/driver.py`, `serve/verdict.py` |

KernelBox's `apply-project` facts are not a carrier. A forced build is an ordinary
`apply-project --sched-mode exact` run, and its `sched` fact already names the mode. The marker is a
KernelScope build fact.

Version downloads and runs combine the verdict for the cubin's bytes with the version's own schedule
warning. A warning rules out `verified`, and `below_contract` on either source takes precedence.

The verdict store's one positive fact, a verified record, is written only by a compile (ptxas's own
output, read from the private directory nvcc wrote it to) and by `apply-project` (also the one inside
`kbox sass insert`, `kbox sass delete` and MCP `sass_resize`) when nvidia_mimicry's fill judged every
kernel it changed, from verified words, and NVIDIA's contract audit read clean. KernelBox's
[CLIMB.md](../../../kernelbox/docs/CLIMB.md) lists every condition. A forced build runs its apply relaxed
(`kerneltools.sassedit.session.relaxed`), so it never records. A forced, raw-word, audited-exact or
below-contract build is therefore unverified by construction, any byte change makes a new sha with no
record, and a copy reads the same as its source.

An nvidia_mimicry record counts only under the verifier identity that wrote it
(`kerneltools/sassedit/identity.py`). The identity is coarse and fails closed. It covers, by content and
not by git, every file of the trees the verifier resolves (the sass-isa tools and timing data, the
schemas it serves, the register read/write data, the measured floors, `rsi_core` and the KernelBox
package), the scheduler bundle exactly as its pins name it, the verifier's environment variables, and the
nvdisasm, cuda-edit and `sass` oracle binaries. A missing tree, an unpinned bundle or an unresolved binary
gives no identity, so nothing records verified. A record holds only for its exact trees. The provenance the
store keeps beside it (kinds, sites, law digest, and the input shas whose kinds it carried) is information
only.

## 2b. What the verdict store defends, and what it does not

The verdict store (`kerneltools/sassedit/verdict.py`) and its verifier identity are an integrity aid, not
a security boundary. They defend against accidents, so any of the following making a wrong schedule read
verified is a defect:

* concurrent processes writing and reading the store;
* crashed or partial writes (records land by rename, and a torn one is unreadable and reads unverified);
* a store that grows without bound. A record never carries the earlier records of its own bytes, carries
  each fact of its inputs once, and is not appended again when an identical one is there. A record file
  over `MAX_RECORD_BYTES` (16 MiB) reads as unreadable without being parsed, so every lookup costs bounded
  memory and time;
* editors and formatters saving files in the verifier's trees;
* a git checkout or rebase under a running serve. A process writes a verified record only while every
  verifier input is older than the process itself, every file it saw is still there, and every tree holds
  the files, stat keys (inode and ctime included) and root inode it held when the solver was first
  imported. So code or data loaded before a change never vouches for the new trees, whether the change
  was an edit, a deletion or a whole tree renamed into place as a release deploy does. A fork child counts
  from when its parent imported the identity;
* stale caches (every digest is keyed by device, inode, size, mtime and ctime);
* a reinstall over a release, and a materialized tree rebuilt in place;
* environment changes between sessions. The identity's environment is every variable that the code which
  decides a verdict reads, loaded or not, what the Rust children read, and every `CUDA_*` and `NVDISASM*`
  variable. A loaded deciding module that reads a variable `core/rsi_core/env.tsv` does not declare blocks
  any record. `PATH`, `HOME`, `PYTHONPATH`, a venv and the like only locate binaries, modules and files,
  which enter by content as resolved, and `LD_LIBRARY_PATH` and `LD_PRELOAD` enter by the libraries the
  binaries map. Serve and transport variables (`KBOX_MCP_*`, `KSCOPE_*`, `XDG_*`) are not inputs, so an
  agent's shell and the KernelScope serve agree on a record;
* a deferred verify (`--defer-verify`, then `verify-applied`) across a checkout. The staged verdict carries
  the identity that judged the schedule, and `verify-applied` records only under that same identity.

It does not defend against deliberate tampering by someone with write access to the trees or the store:
git index flags set to hide an edit (content hashing in fact catches this, but it is not a goal), a
replaced `.pyc` that keeps its source's size and mtime header, a symlink race by a local writer, a digest
cache or tree manifest edited by hand, or a forged record.

A process writes a record only when nothing it loaded can differ from what the identity names. The
KernelBox and solver trees are snapshotted when `kerneltools.sassedit` is imported, before any of its
modules load, and the data trees and binaries at the first solver call. A solver module loaded before the
import snapshot, a loaded module whose `.pyc` is older than its source's last save, a fork child counted
from its own start instead of its parent's, or any difference from a snapshot means no record until the
process restarts, and the process says why on stderr once per reason. A lookup whose record does not hold
says why in its verdict and header (`why=`). A contract table that the timing law does not pin audits as
unknown, never `n/a`, and so does a table that holds fewer than `CONTRACT_MIN_KEYS` (8,000) of an arch's
keys.

The identity is path-independent: trees enter by content under their relative paths, so two checkouts
with the same files agree. A lookup re-checks every input by stat after its walk, so one that raced a save
reads no identity (unverified), never the identity from before the save. The store takes the identity
again where it uses it (a lookup's compare, a record's write) and needs the two to be equal.

**The file watch.** The trees are walked once per process, under a file watch
(`kerneltools/sassedit/identity_watch.py`, Linux inotify) armed just before that walk, and every later
identity drains the watch instead of walking the trees again. Each directory is watched before it is
listed, and each file reached through a symlink or holding more than one hard link is also watched by its
inode. Each drain also stats every root and every symlink in the trees against the inode it named when
the watch was armed. Any change the watch sees, even one undone since, and a queue overflow make the
process stale, so it records nothing verified until it restarts. The watch vouches only on a local file
system (ext4, xfs, btrfs, tmpfs, zfs or f2fs). NFS, FUSE, overlay and anything else walk every time, as
does a process with `KBOX_IDENTITY_WATCH=0`. A forked child arms a watch of its own. A backstop walk
(`identity.py:BACKSTOP_S`, 120 s) checks the watch from a thread of its own, and a difference the watch
raised no event for turns the watch off for good and makes the process stale.

**Sealed images.** A deployed image sets `KBOX_IDENTITY_WATCH=sealed`. Its code, tables and tools stay as
they are while it runs, so the identity checks only what can still change there, its environment and its
scheduler data directory, instead of looking at every file on every call.

Every nvdisasm call goes through `rsi_core.nvdisasm`, which resolves the binary and the fork-server
directory itself, and the identity names the same two, so caller and identity agree within one process.

## 2a. An edit whose every row is pinned

* **nvidia_mimicry and conservative floor-check it and refuse.** `apply-project` runs the ladder with no
  free row (`kerneltools/sassedit/plan.py`), which refuses with the same records and words as a partly
  pinned block.
* **exact ships the pins as written**, because exact has no floor layer. The scoreboard gate stays:
  `apply-project` walks the words it ships in every mode (`sched.shipped_hazards`), and a dependency they
  leave uncovered that the input kernel did not carry refuses, never becomes a marker. For floors it is
  never silent either. KernelBox runs the nvidia_mimicry ladder read-only over the same words on every
  exact build (`sched.exact_floor_audit`, fact `sched_audit`), and the words that ship never change. A
  floor that the free rows cannot hold first gets NOP pads (`kerneltools/sassedit/noppad.py`), and what
  pads cannot meet stays a finding. Every finding counts, fail closed: a floor dependency the ladder
  refuses, every row the ladder could only pass by changing (`changes`), and an audit that cannot run
  (`error`). Any finding marks the build `unverified_schedule` with kind `exact_pinned_audit`. A
  straight-line floor dependency whose rows, and every row between them, ship as the base kernel's own
  words at consecutive rows carries `compiled_own: "<function>:<p>:<c>"` (`sched_refusal.own_pairs`). The
  page lists those last, as one closed group, while `deps` keeps every pair. The driver sets the marker
  (`inline_sass/sched_explain.py` `audit_unverified`), so the engine result, the CLI JSON and the serve
  all carry it, and the serve never derives it again. Raw-word blocks, which require `sched(exact)`, take
  the same path with kind `raw_words`.

## 3. Gates: what a forced or raw-word build skips and what it still runs

A forced build is the same `/api/inline_sass` request run once more in sched mode `exact`, after the
`nvidia_mimicry` run refused with spacing records only (timing floors, NVIDIA's contract, the guard law).
It is not a second code path.

It skips only these:

* the **fixed-latency floor layer** (the floor tables and the `raw`, `war`, `waw` and `raw_or_dep` records
  of `Scheduler.fill_partial`), which `exact` does not have;
* **NVIDIA's contract and the guard law on the author's pinned rows**, when `nvidia_mimicry` refused them.
  The run in `exact` judges them again, and the spans ship as written unless `exact` refuses on its own.
  Each refused dependency becomes a `forced:` warning.

`exact` also differs in two other ways. Free rows get the toolchain-exact stalls without
`nvidia_mimicry`'s raise-only floor walk, so they can be tighter. And `nvidia_mimicry` may raise the stall
of the compiler's own untouched row just before a block to cover a floor (`sched.raised`), which `exact`
never does.

These still run unchanged, and each refusal is returned as it is, never retried:

* **assembler refusals**: reserved-field and illegal-word refusals when the block text is assembled, and
  the encoding legality of every control word;
* **scoreboard checks**: `verify_barriers` runs in `exact` too. A `scoreboard` or `pin-plan` refusal is not
  forceable, and a force request whose refusal carries one is answered with the refusal and a note;
* **the oracle gate**: nvdisasm must read back the patched bytes;
* **attributes**: the row attribute stamps (`PIN`, `SCHED`, `AUTOSEAM`), the seam waits and the yield
  rule applied to free rows;
* **register count**: `--set-regcount` growth and its gate;
* the KernelBox MCP boundary's checks on any GPU run of the patched cubin.

## 4. Where the banner and marker render

* `webui/outputpane_insass.js`
  * `insassUnverifiedHtml(u)` draws the banner from `unverified_schedule` alone: the reason, the modes,
    the deps list and the `findings` list when they are not empty, the `note`, and "these rows may read
    stale values". The inline SASS result draws it above the instance table, and the SASS editor draws it
    under its apply line.
  * `insassUnverifiedBadge(r)` draws the red `UNVERIFIED schedule` badge on the one-line verdict and on
    every run title of that patch. A floor-checked inline SASS build that nothing forced is the normal
    state, not an unverified one. The serve marks its verdict `inline_sass: "floor-checked"`
    (`serve/cubin_ref.py` `inline_floor_note`), and the badge is then a neutral `floor-checked` label
    (`insassFloorChecked`). The serve marks it so only while the store's own word is a plain
    `unverified`. Raw words, a forced or below-contract build, `exact` and a check still running keep the
    red badge or `checking…`. A `sched_forced` mark's badge says `checks bypassed`, as a forced inline SASS
    build's does.
  * The Timing tab's history key gains ` · unverified schedule`, so a forced run never shares a sparkline
    or a "previous run" with verified ones.
* `webui/liveinline.js`: the status strip after a patch shows `UNVERIFIED schedule` instead of the green
  check, in the warning colour, and a run that rides the patch carries the marker to its card.
* `webui/app.js` `paintSassViewStrip`: the SASS pane's view label reads `patched pN · unverified`, and its
  title says why.
* `webui/history.js`: an `unverified schedule` chip on the experiment-tree node and on the run row.
* `webui/sasseditor.js`, after a forced text edit: the apply line leads with a red `UNVERIFIED` label in
  place of `PASS`, and the banner sits under it while that patch is the active one of the draft the
  editor shows ([SASS_EDIT.md](../SASS_EDIT.md), "The SASS editor's Apply anyway").

The force control itself is the explained refusal card (`outputpane_insass.js` `insassExplainedHtml`). It
draws **Build anyway (unsafe)** only when the serve marked the refusal `explain.forceable`, and the button
calls `LiveEdit.forceInlineSass(name)`, which runs the same patch once more with `force` set. The card
shows the fix as a sentence only, with no one-click apply.

## Two words, two checks: `kbox_reschedule`'s "verified" and a run's `schedule_verdict`

A `kbox_reschedule` reply can say its schedule is verified while every run of the patch it recorded reads
`schedule_verdict.state: "unverified"`. Both are true, because they answer different questions, and the
run does not carry the first into the second.

* **The reschedule's word** is the scheduler of record's own check of the plan it just built (its fill
  against the floors, and the decode-back gate). It describes the plan, at build time.
* **The run's `schedule_verdict`** is the verdict store's word on the exact bytes the run dispatches,
  looked up by their sha256 at run time (`cubin_verdict`, `serve/run/execute.py` `_stamp_verdict`). The
  reschedule records the new cubin in the store as written by `kbox reschedule` with no verifying
  evidence, so its state stays `unverified` until something verifies those bytes, which is the hardware
  A/B that the reply's `next` field makes mandatory.

Carrying the reschedule's word into the run label would turn a build-time claim about a plan into a
statement about bytes no check has judged. The run label stays the store's word, and the A/B is the
evidence that lifts it. A run reply also says `patch_id: null` with `pending_apply` for an apply-with-run
before the apply has its id, and once the apply is clean the block carries the applied patch id.
