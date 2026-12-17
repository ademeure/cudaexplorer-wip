# Personal retention: one ordinary serve per person

Status: built. Paths under `serve/` are in `studio/kernelscope/src/lineinfo_split/`, and paths under `webui/` in
`studio/kernelscope/`.

Personal retention is a retention policy in which each person has a workspace of their own and no kernels are
shared. A person's workspace is kept for N hours after their last action, every action resetting that clock, and
holds at most X MiB. Past X, the files a build makes again go first, then the person's oldest runs and captures,
and never the open kernel's newest run or any kernel's current version. Inside those bounds, results older than a
day go at the workspace's upkeep. N, X and the upkeep's age are visible settings: 72 hours, 1024 MiB and 24 hours by
default (`retention.py`, `DEFAULTS["personal"]`).

In the item store ([ITEM_STORE.md](ITEM_STORE.md)) this is a policy, not a new store. A person's workspace is an
ordinary data and work pair served by an ordinary serve, so isolation, deletion and expiry need nothing new:
removing a workspace is removing a directory.

## 1. The two policies

| Policy | Serve | Who sees what | How long data lives |
|---|---|---|---|
| `shared` (the serve's default) | a normal serve | everyone shares one workspace | forever, apart from version retention (`retention.py`, [BOOKMARKS_AND_RETENTION.md](BOOKMARKS_AND_RETENTION.md)) and the workspace rules ([WORKSPACE_RULES.md](WORKSPACE_RULES.md)), which remove what is made again from an idle kernel |
| `personal` | a normal serve started with `--retention personal` | each person sees only their own workspace, and admins share the root workspace | a person's workspace goes whole N hours after their last action, and past X MiB the files a build makes again go first, then their oldest runs and captures |

The serve's `--retention` flag defaults to `shared`, because tests and development serves rely on one shared
workspace. It still accepts `none`, an older spelling, which it reads as `shared` with a warning
(`cli_args.py:_retention_policy`). `--people DIR` names the directory that holds every person's home, by default
`people` beside the `--data` directory.

A serve that moves from shared to personal keeps its store as the root workspace, because the root serve uses the
same data and work pair. The owner and admins see everything the shared workspace held, and every other person
starts in an empty workspace of their own. Nothing is deleted by the move.

Going back to `shared` is refused at startup with `personal_workspaces_present` while the people directory holds
anything but an empty `.trash`, an empty `.remote-sessions`, the empty lifetime locks and the `.removed` notes
(`serve/people_store.py:personal_data_present` and `check_people_policy`). A home whose erase failed after it was
parked in `.trash` counts too, because only a personal front finishes that erase.

Personal retention needs persistent storage that the serve owns. A serve inside a Modal container
(`MODAL_IS_REMOTE=1`) refuses the policy at startup (`serve/people_store.py:policy_refusal`), because the hosted
studio's persistence mirror does not keep personal homes across restarts.

**Where a kernel's caches live.** The caches a serve makes for one kernel (disassembly, parser, source and capture
derivatives) live in `work/<kernel>/.products`, so they count toward that kernel's size and go with its delete. The
two caches a serve reads back as pickles, ktime's attempt memo and its pristine cache, live beside the kernels
instead, in `work/.serve-memos/<kernel>/` with each directory mode 0700 (`product_cache.py:pickle_memo_dir`),
because a kernel's tools may write the kernel's own directory and a planted pickle would run code when read. They
count as that kernel's caches for the size rule, and its delete erases them.

**Memos in memory.** A memo whose keys and values come only from public content (tool tables, decoder and scheduler
tables, the libclang PCH of the toolkit headers) is process-wide. A memo that may hold what an operation derived from
a kernel's data is process-wide only in a process that serves that one kernel, one of its own workers, which
resides in the kernel's `.products` directory (`core/rsi_core/serve_mode.py:reside`). Everywhere else such a memo
lasts only for its batch (`core/rsi_core/serve_mode.py:process_memos`). A kernel's worker may also read other
kernels, such as the version its reference pins, so each worker carries a stamp of every kernel it may have read
(`serve/op_runner.py`, `_lane_pin`), and a kernel's delete stops every worker stamped with it before
it erases anything (`serve/kernel_delete.py:_stamped`).

## 2. Who a person is

A person needs a name that outlives one cookie, so the front door keeps a small person registry
(`studio/cloud/door_people.py`). It is one JSON file, `people.json`, in the door's own state directory, written
whole by an atomic replace with mode 600. Each entry is a person id (`p` followed by 12 lowercase base-32
characters, drawn with `secrets`), a label the owner chose and the time it was made. Nothing else about a person is
kept, and the serve never reads the file. A registry that cannot be read refuses to load, because starting empty
would give every person a new id and orphan their workspaces.

The door signs a person's requests as the user `guest-<id>`, so their actor at the serve is `human:guest-<id>`,
stable across sign-ins and restarts. A session cookie slides while the person is active and lasts at most 14 days
(`studio/cloud/_frontdoor_consts.py:SESSION_S` and `PERSON_MAX_S`).

An agent token whose `owner` names a person (`"owner": "guest-<id>"`) signs nothing in, at the door
(`door_people.py:person_owned`) or at the serve (`serve/principal.py:person_owned`), so nobody, the owner included,
works in a person's workspace through such a token. An agent whose owner is the studio's owner works in the root
workspace.

## 3. Which workspace a request uses

The personal front (`serve/people.py:PersonalFront`) resolves each request's principal before it opens a backend or
a home, and proxies that person's HTTP and MCP requests, data files and status to one ordinary serve with fixed
roots. An unknown identity refuses with `principal_required`.

| Principal | Backend |
|---|---|
| `human:owner`, an admin, or a genuine loopback `human:local` | the root ordinary serve |
| `human:guest-<id>` | the ordinary serve rooted at `<people>/<id>/data` and `<people>/<id>/work` |
| any other identity | refused |

The front names each request's actor to the backend in `X-KScope-Person-Actor`, as a JSON string, beside the
backend's boot key. The backend believes that header only with its boot key, and only for a named human or agent,
never the loopback human or an anonymous one (`serve/people_store.py:person_actor`). The front never passes on the
door's signature headers or an agent's bearer token (`serve/people.py:_FRONT_HEADERS`).

The front binds each serve's listening socket on the loopback address itself and hands it over at the fork
(`serve/people_backends.py:_spawn_held`). It relays only while that socket still listens on that loopback address and port,
checked before it connects and again before it sends anything. So a serve can neither name another port, such as
another person's serve or the front's own, nor move its socket elsewhere for the front to send a person's requests
and boot key to. Static paths cannot reach into person homes or the root pair, and a person's `/data` routes use only
that backend's data.

## 4. The lifetime rule

Every admitted action, reads included, resets the person's clock. Before it forwards the action, the front
atomically writes `<people>/<id>/activity.json`, which also names the open kernel. A reset survives an ordinary
process restart without a disk synchronization on every request. Only a new home's first record is synchronized,
so a crash just after a home is made does not restart its clock. A machine or power failure can still lose the last
few seconds of resets (one journal commit, 5 seconds by default on ext4), and closing that window would put a disk
flush on every request, so it stays a limit.

The person can write their own activity record, so the front trusts it only as far as it can never keep a home past
its lifetime. A missing, linked or malformed clock on an existing home restarts when the front loads it, which is
never earlier than the person's real last action, so the home expires one lifetime later unless it is used and never
early. A clock dated in the future counts as the load time.

**When a clock cannot be written.** On a full disk, with no inode left, on a read-only filesystem, or in a home whose
person's serve changed its permissions, the action still goes on. The front keeps the clock in memory and writes it
again every 10 seconds (`serve/people.py:CLOCK_RETRY_S`) until a write succeeds. So that a front restart in between
cannot read the older clock and expire the home early, a failed write first sets the person's clock floor, the
modification time of the empty file `<people>/.clock-floor-<id>`, to the use it could not record, and only then does
the request reach the serve (`serve/people_store.py:_clock_failed`). A front that loads a clock from the record
expires it no sooner than one lifetime after that floor. The next write that puts a clock at least that late on disk
removes the floor. The cost of a failed write is at most one more lifetime for that person's own workspace, and
nobody else's.

When the person's floor cannot be made either (no inode, no file descriptor), the failed write moves the box's floor,
`<people>/.clock-floor` (`CLOCKS_FILE`), forward instead, which puts off every clock a front reads. Moving an existing
file's times needs no free block, inode or open file, so this always takes the failure. Once the front has written
every clock whose failure went on the box's floor, it sets that floor back to where it started. A front that finds
the box's floor missing while homes exist takes its own start as the floor, since a write may have failed with no
trace. A directory that has neither the floor nor the front lock was served by a release from before the floors, so
a front that starts there takes 0 (`serve/people_store.py:_hold_people_dir`, `_clock_floor`). One case stays open:
a front that stops while the filesystem is read-only, and whose next start comes only after it is writable again,
trusts the older clock.

**One front per people directory.** The front holds a POSIX lock on `<people>/.front.lock` for its whole life. A
second front waits 30 seconds (`FRONT_LOCK_WAIT_S`) and then refuses to start with `personal_front_running`
(`serve/people_store.py:_front_lock`). A front that cannot make the lock file goes on without it, and then never moves
the box's floor back, because another front may be serving the same directory.

**Expiry and removal.** The front checks expiry once a second, a cost proportional to people rather than their data,
and checks the person's activity again after it takes their removal slot. At expiry, or when the owner removes a
workspace, it stops the serve's process tree, kills it after ten seconds if it has not exited, confirms that every
worker and helper of that backend has stopped, parks any remote cleanup records outside the home, and removes the
home through `.trash`. An owner's hold stops a person's serve and pauses their clock until the owner releases it.

Before a removal starts it leaves a note, `<people>/.removed/<id>.json`, that holds only the reason (`expired` or
`owner`). While the note is there, the person's next request gets one plain sentence saying the workspace was removed
and why (`serve/people_http.py:Removed`). A browser navigation gets that page, and a data or API request gets a 410
`workspace_removed`, which the open page turns into the same page by reloading (`webui/kssession.js`). The page's
"Start a new workspace" button posts to `/start-again`, which deletes the note and opens an empty workspace. A note
beside a home that still exists means a removal stopped part way, so after a restart the front finishes it before
anything opens the home. A note goes after 14 days (`REMOVED_NOTE_S`), the longest a sign-in made before the removal
lasts.

A file response already being sent when its workspace is removed may finish, but it closes and releases its bytes no
later than 30 seconds after the removal.

**Idle stop.** After 15 minutes with no request (`serve/people.py:IDLE_STOP_S`), a person's serve and its workers stop,
and the data stays until the lifetime ends. A visible page's own polls put the stop off only for 4 hours after the
person's last request (section 5.1). A backend still working on a run whose request answered "pending" is not idle,
and when that run's final record is written a fresh 15 minutes starts, so its caller can still collect it. The next
request starts a new serve from the warm template.

## 5. The size rule

The person's limit X (`retention.personal.max_mib`) is the one size rule for everything in the workspace. No kind of
data has a cap of its own beside it, and nothing escapes it: a verdict, a review or a star protects no run from it.

The one other rule is for a run's `.h5` file, which holds every buffer the run read back and would soon fill the
limit by itself. Each new run's `.h5` removes every older run's `.h5` but the newest, across all the person's
kernels, unless the person ticks "Keep previous H5" (`keep_previous_h5`). It removes only `.h5` files, never a run, and
what it keeps still counts toward X. A run still in flight keeps its `.h5`, because the op holds a lock on a mark for
each of the run's files from before the first write until the run is stored (`serve/run_h5.py:in_flight`). A
workspace that holds many older `.h5` files sheds them 32 per new run (`_PRUNE_BATCH`), so no single run waits for all
of them. The owner's root workspace has the same `.h5` rule and no size limit.

**What counts.** A person's usage is logical bytes: every item row and payload, every head, and every kernel's own
files and work directory, views, indexes, memo buckets and compiler scratch included. The item store keeps its
metadata, payload and head total on each transaction, so reading it costs one row. Work directories are measured per
kernel after an op that touched that kernel, so no op walks the whole workspace. The physical SQLite files are not
counted again.

**When it applies.** After every write op, if usage is above X, the serve (`serve/usage.py:WorkspaceUsage`) removes
data in this order until usage is below X:

0. What the workspace rules would remove, before anything the person made: the caches (but the top
   `build_memo.json` and `.deps_digests.json`) and the build leftovers of every kernel but the open one and its
   reference twin (`<name>__ref`), the kernel whose newest file is oldest first, whatever their idle time and the
   rules' mode. The rules' own holds still apply, so a kernel that a run job holds, that a page showed in the last 15
   minutes, that was imported, or that a request holds stays whole (`serve/space_rules.py:free_made_again`, called by
   `serve/usage.py:WorkspaceUsage._free_made_again`). The rule then measures again. A grouped workspace (section 10)
   skips this step.
1. `run`, `runnote`, `capture`, `compare` and `failed` items, and run files that no stored run owns, oldest first,
   except the newest run of the open kernel and what that run owns (`serve/usage.py:first_tier`). The scratch files
   of a run that nothing can store any more are one candidate too, aged by its oldest file (`scratch_tier`). A run's
   files are written to `<workdir>/<kernel>/runs/` before its row exists, and nothing can store it any more once it
   has no row, no held phase-A record waits for its build (`serve/phase_a_runs.py:held_runs`) and no request on its
   kernel is running. The rule makes sure of the last by taking the kernel's family exclusively and checking again
   under that hold.
2. `version` items that no head names, from kernels other than the open one, oldest first
   (`serve/usage.py:second_tier`).

Each removal is an ordinary item removal: the views re-render and the store's bounded sweep erases the bytes. The
rule judges each item against the whole store and then checks it once more inside the removal's own write, because
a writer of a kernel the rule does not hold could name it in between. Every writer waits while that write runs, so
the check reads only the publications written after the judgment's mark (`items/ref_index.py:mark`). When the mark's
row has gone, the new rows cannot be told apart, and the item stays for a later pass.

A trace or other input goes together with the comparisons that name it, and those may belong to other kernels, so
the rule holds the family of every kernel the removal reaches, and a busy one keeps the input for a later pass. While
a comparison that the open kernel's newest run owns names an input, the input stays.

**When nothing more can go.** If usage is still above X, the next build, run, capture or import refuses with
`space_full` (HTTP 507), naming the usage, the limit and the largest kernels, with a hint to delete kernels
(`serve/usage.py:space_full_refusal`). Reads and deletes always work. The size rule never removes a kernel, and never
any kernel's current version.

**The per-kind caps stand aside.** The size rule, the upkeep, version retention and the workspace rules are what
remove a person's data, so the per-kind caps do not apply in a person's backend
(`core/rsi_core/serve_mode.py:is_private_backend`). They still apply in the root workspace and on a shared serve:
the newest 50 traces, trace diffs and comparisons per group (`captures.py:KEEP`), the newest 40 NCU reports within
1 GiB (`serve/profile_reports.py:prune_reports`) and the newest 200 failed runs (`serve/failed_runs.py:KEEP`). Two
small bounds stay in a person's workspace, because the size rule cannot remove what they bound: the newest 2,000
History events (`serve/exptree.py:MAX_EVENTS`) and the newest 1,000 rows of each kernel's bench ledger
(`serve/ledger_ops.py:_LEDGER_MAX_ENTRIES`).

**Version retention and the workspace rules in a person's serve.** Version retention runs there in the root's mode,
which the root's settings snapshot carries (`serve/personal_backend.py:settings_snapshot`), or in a mode of the
person's own while the root's allows it (`retention.py:MODES_UNDER`: only `on` under `on`, any under `preview`, only
`off` under `off`). A person's mode that equals the root's last one follows the root's next one
(`serve/personal_backend.py:keep_cheaper`), and the root's other version settings never reach a person. A settings
push reaches a running serve only at its person's next request, so an idle serve keeps its mode until its idle stop.
The workspace rules run there too, with the root's settings of the class `personal`, so an idle kernel's caches, build
leftovers and regenerable plan inputs go after 2 hours. That class has no free-space floor by default, because a home
very likely shares its disk with the root workspace, so the size rule bounds a home and the floor does not.

Of the caches, the ktime build, attempt and SASS trace memos and the pristine cache are bounded so that a small
kernel holds about 0.25 GiB of them together (`ktime/memo.py:KEEP_BYTES`). The others (the product memo, the launch
memo, the CUDA trace's build memo, the kept `sass_pipe` answers, the nvdisasm store and the inline SASS bundles) keep
their own bounds.

### 5.1 The upkeep: results for a day

Inside the workspace's lifetime and its limit X, each person's workspace has an upkeep (`serve/personal_upkeep.py`):
what a new run or build makes again goes once it was last written `results_hours` (24) ago, and 0 turns it off. It
runs the free of old data (`serve/space.py:free_old`, section 6) in its upkeep form. That takes only runs, run notes,
captures, comparisons, failed runs, run files, the caches and the build leftovers of a kernel the serve compiles.
Versions, sources, plan files and their inputs, kernel notes, history, imported kernels' files, and every result a
verdict, a review, a bookmark or a plan names stay. The upkeep removes no version, so a person's versions are
bounded only by X and the lifetime.

**What it cannot judge it keeps, and counts.** It keeps a result with no time, one whose document or owner cannot be
read, and, when a plan file or folder cannot be read whole (unreadable, a link, longer than 64 MiB, or a plan history
too big or broken to parse), every candidate. Its answer's `kept_unsure` counts these, and the serve's log says it
too. An old file whose delete failed is counted there as well and brings the next pass within the hour
(`IN_USE_AGAIN_S`). The upkeep is best effort: what a request is using stays for the next pass, and it never marks the
workspace full, which stays the size rule's word. It answers what it freed and `next_due`, the Unix time at which the
oldest remaining result turns `results_hours` old, or null when none is left.

**Who runs it, and when.** Only the person's own serve runs it, inside its own confinement, so the root never opens a
person's files. The serve runs it only when the front asks over the control channel it already holds (command
`("upkeep", policy)`, `serve/server.py:upkeep_for_front`), with the front's `results_hours` as of now. No page or MCP
client reaches that channel, and the ask is not a request, so the person's clock does not move. The front asks only
while the serve is not serving its person, so the upkeep never runs beside a person's work:

1. **Just before an idle stop** (`serve/people_backends.py:_stop_idle`), which comes only once the serve runs nothing.
2. **When a stopped person's due time comes.** The front starts their serve quietly, asks for the upkeep, keeps the
   next due time and stops the serve again (`serve/people_backends.py:_quiet_upkeep`). A quiet start admits nobody,
   so neither clock moves, and it never starts a workspace past its lifetime, being removed, failed or held. Quiet
   starts go one person at a time, only while the box is not busy, the people's memory is not pressed and no release
   drains the front.

The front keeps `max(next_due, now + 1 hour)` for each stopped person, with the `results_hours` it was reckoned by, in
its own file in the root's data directory (`serve/people.py:UPKEEP_FILE`), which no person's serve can reach. So a
stopped person is started at most once an hour, and only while something of theirs is still to come of age. A serve's
start forgets its person's due time, because they may make data while it runs. A change of `results_hours` forgets
every due time, so each stopped person gets one upkeep by the new policy. The idle stops and quiet upkeeps run on a
worker of their own (`serve/people.py:_lifetime_jobs`), because each may wait for a serve's pass, so a person's page
start, memory relief, a release's drain and the expiries never wait behind someone's upkeep.

**What counts as a poll.** A studio tab in view polls about once a second and reads the status every two minutes.
If those polls counted as actions, a tab left open would keep a serve running and its upkeep would never come. So
the polls put the idle stop off only for `POLL_KEEPS_S` (4 hours) after the person's last real request, and a poll's
open request never holds the stop off (`serve/people_store.py:_idle_since` and `_busy_requests`). The polls still move
the expiry clock, so an open tab keeps the whole workspace from expiring. While the serve is stopped the front answers
these polls itself, so none starts it. A poll is exactly a GET marked with `X-KScope-Poll` (`POLL_HEADER`) of one of
`/api/status`, `/api/import_events`, `/api/gpu_queue` and `/api/gpu_warm`, or a marked POST of `/api/page_settings`
(`serve/people.py:POLLED`, decided by `serve/people_http.py:page_poll`, and kept the same at the door by
`studio/cloud/_frontdoor_http.py`). Two requests move no clock at all and reach only a running serve
(`CLOCKLESS`): the page's say of which kernel it shows (`/api/kernel_open`), and the settings table's keep-alive,
because a hidden tab sends both every 5 minutes.

So a result of a person who has gone goes 24 to 25 hours after it was last written, or later while the box is busy,
and a person who left a tab in view gets their idle stop, and their upkeep, 4 hours and 15 minutes after their last
request. Someone who keeps making requests all day has no idle stop, and so no upkeep, until they pause.

**A pass is never cut part way.** The serve runs one pass at a time, on a thread of its own, holding the exclusive
side of the serve's op lock for the whole pass (`serve/server.py:_gated_upkeep`). Every request takes that lock shared,
so no plan, bookmark or verdict can be saved between the pass's reading of them and its removals, and a request that
comes during a pass waits for it to end. The serve answers the front within 90 seconds (`_UPKEEP_ANSWER_S`), with
`running` for a pass still under way, so the front need not give up on the channel. These stops wait for a pass under
way:

- the front's idle stop and its memory relief, through the serve's `running` count
  (`serve/personal_backend.py:stop_would_lose`);
- the serve's own exit when its control channel closes or it gets SIGTERM, which waits up to 90 seconds for the pass
  (`_UPKEEP_STOP_S`, `serve/personal_backend.py:stopper`);
- an owner's hold, a returning person's request that finds the channel closed, and the front's other stops after an
  upkeep ask got no answer, which wait up to 120 seconds (`serve/people.py:UPKEEP_WAIT_S`,
  `serve/people_backends.py:_upkeep_stop_wait_s`) for the serve to exit before they kill it.

A workspace's removal or expiry deletes the whole workspace, so it does not wait. Even a pass that is killed loses
nothing it judged, because one removal (`items.remove`) is one SQLite transaction that deletes the rows, what they own
and the comparisons naming them, and queues their files for erasure, which the next start's `items.prepare` finishes.

## 6. Settings and what people see

N, X and the upkeep's age are root settings, `retention.personal.ttl_hours` (72, from 1 hour to a year),
`retention.personal.max_mib` (1024, from 16 MiB to 1 TiB) and `retention.personal.results_hours` (24, 0 for off, else
at least 1 hour), in the root workspace's `settings.json` (`retention.py:_personal`). Only an admin can change them, in
the file or with the `workspaces` op. A person cannot alter the server's policy.

**The status block.** Every serve answers `GET /api/status` with a `workspace` block, and so does the `retention` op
(`serve/server.py:workspace_report`). The page's top bar shows it as one short item, such as "0.4 of 1 GiB"
(`webui/wsdata.js`), whose popover explains the rules in plain words. The block is
`{policy, usage_bytes, max_mib, ttl_hours, full, age_s, shared, line}`, and `line` says the same in a sentence.

- **A person's backend** says `"policy": "personal"`, with X, N and `results_hours`, the usage the size rule last
  measured, whether the workspace is full, and `person`, `last_activity`, `expires_at` and `person_cgroup`
  (section 11). Its line reads like "Your work is kept 3 days after your last action, up to 1 GiB of data; you are
  using 312 MiB.", followed by the upkeep's sentence when the upkeep is on.
- **Every other serve**, the root workspace included, says `"policy": "shared"`, with null `max_mib` and `ttl_hours`,
  and is never full. Its `usage_bytes` is the whole workspace, counted as the size rule counts a person's, and stays
  cheap (`serve/usage.py:SharedUsage`): the item store's part is its own total, and the files' part comes from a walk
  that only the serve's maintenance thread makes, so no status call walks a directory. `age_s` says how old that walk
  is, and `usage_bytes` is null until the first one ends. At the root of personal workspaces the block adds
  `personal_workspaces: true`, `person_cgroups` and `people: {ttl_hours, max_mib, results_hours}`.

The page sizes its top-bar item from the first paint, because the serve stamps the policy on the shell's `<html>` as
`data-kg-workspace` (`serve/server.py:workspace_stamp`): `personal:<max_mib>` on a person's page, and elsewhere
`shared:<magnitude>` once the first walk has measured the workspace (`m`, `g`, `gg`, `ggg` or `t`,
`serve/server.py:size_magnitude`), or `shared` before it. The front stamps the person it has just admitted, so the
stamp always agrees with the admission.

**The breakdown.** The popover asks for a breakdown with the `workspace_usage` op when the pointer or focus reaches
the item. It measures the workspace now and answers `{usage_bytes, parts, rebuild, counts, owners, rest}`
(`serve/space_report.py:report`). Every byte the size rule counts falls in exactly one part and under one owner, so
the parts add up to `usage_bytes`:

| Part | What counts there |
|---|---|
| builds | versions, their notes and build memo keys, each kernel's current and phase-A artifact, the cubins and PTX beside its sources, and its builds' schedule verdicts |
| results | runs, their notes and failed runs, each run's files (`.h5`, phased timeline, power series, bench rows, NCU report), run scratch files, and value traces, SASS traces, ktime captures and numscope reports with their comparisons |
| inputs | the evaluations of launch plans (`<plan>.resolved.json`, `<plan>.inputs.h5` and their shape points) and the data saved for them, shown as "Plan inputs" |
| work | heads and History events, sources, plan files, patches, drafts, settings, logs, derived views and every file not named in another part |
| caches | a kernel's product cache and the tools' memos (`.products/`), its build memo and shadow include tree, and its two memos in `work/.serve-memos/<kernel>/` |

An owner is a project (its own files and its targets' kernels), a kernel outside any project, or the workspace
itself. `owners` names the largest five, and `rest` sums the others.

**Freeing what is made again.** `rebuild` gives, per part, the bytes that are made again when needed, and
`workspace_free {}` deletes exactly those (`serve/space_free.py:free`): the product cache's entries, the build memo,
and every file of the ktime build, attempt and SASS trace memos and the pristine cache (`OWNED_MEMOS`,
`serve_memo_files`). The free deletes the very files the report marks, so the two agree by construction. Each
kernel's caches go under its family held exclusively without waiting, so a kernel a request is using keeps its
caches, and `kept_bytes` says how much stayed.

**Freeing old data.** `workspace_free {older_than_days: N}` (0 to 3660 days, where 0 means everything that is made
again), and its `dry_run: true` form that sizes the button, is the person's own explicit act, so it takes more than
the size rule does (`serve/space_free.py:free_old`). It deletes old runs, captures, comparisons and run files, the
caches, the build leftovers of a kernel the serve compiles (`space_report.py:rebuildable`), old versions that nothing
keeps (`serve/space_keep.py:version_keeps`), the tools' memos, and kernel folders that nothing names and that hold only
files a build makes again. Two optional lines, on by default (`serve/space_keep.py:LINES`), also take the `.h5` files
of runs that only a bench ledger names, and the plan inputs that a run draws again from their seeds. It keeps what
the retention rules protect, every result a verdict, a review, a bookmark or a plan text names, every source, plan
text and note, an imported kernel's own files, and, while any Python plan has code that reads files, every old run and
version, because no text search can say which runs such code reads. Where it cannot read a plan text whole, it keeps
everything that text might name. The rule errs towards keeping, because a miss can lose a plan's input while a false
keep only frees less, and the dry run shows it.

A free removes in batches of up to 200 items (`BATCH`). Each batch takes its kernels' families exclusively without
waiting, reads the plan texts outside any store write, then opens one store write and judges the batch again inside
it, with a budget of 1 second (`serve/space_free.py:IN_WRITE_S`) checked between steps and by SQLite's progress
handler. A batch whose texts moved since it read them, or whose judgment ran out of time, removes nothing and is
counted as changed or slow for the next free. So no other writer can change the store between the judgment and the
removal, and another writer waits for at most about 1 second of judgment and one removal. A serve runs one real free
at a time and refuses a second with 409 `free_running`, and a release's drain stops a free between two batches.

Only a person frees old data: an agent's request and any request over MCP get `person_only`
(`serve/usage.py:_person_frees`), while the dry run and `{}` stay open to anyone. At the root of personal workspaces, a
free by the owner or an admin also frees the workspace of every person whose serve is running, four at a time
(`serve/people_store.py:free_each`). Each such serve frees its own workspace inside its own confinement, because the
root never opens a person's files: any path in a home may be a link its person planted to another person's. A
stopped person's workspace is left as it is, and its old results go at its own quiet upkeep.

## 7. How it is built: one ordinary serve per person

`serve/people.py:PersonalFront` owns identity routing, durable activity, process lifetime and the root's retention
policy for `serve --retention personal`. The front door remains the identity proxy. Each person's backend is an
ordinary `LiveServer` with fixed data and work roots, its own item store and size collector, and no table of other
people's work. Admins and genuine loopback requests use the root serve.

A public-only warm parent (`serve/zygote.py:Zygote`) forks the backends. It holds nothing of any person and never
held the root's secrets, because the serve starts it as a new interpreter with an environment of its own
(`serve/zygote.py:person_environment`). A start that arrives during its warm-up waits for it, at most 60 seconds
(`WARM_WAIT_S`), because a backend forked without the warm tables loads them again in each worker. When that wait runs
out, or the warm parent failed, the front uses one temporary cold template instead, and both waits together last at
most 150 seconds (`TEMPLATE_WAIT_S`). The front reads what a person's serve sends it, at start and in reply to a
control command, as JSON only, at most 1 MiB and within that exchange's deadline (`serve/zygote.py:wire_recv`,
`WIRE_MAX_BYTES`), because an unpickled message would run whatever code it names, as the owner.

`serve/personal_backend.py:bootstrap` points `XDG_CACHE_HOME`, `TMPDIR` and `NVDISASM_CACHE_DB` at the person's work
root and confines the process before it reads any private state. After confinement and before any thread starts, the
backend forks its own warm fork server, so its workers and helpers are its descendants, inherit its confinement,
and die with it. Backends and workers bind the kernel's parent-death signal before reading person configuration, so
losing the public parent cannot leave them running. The backend also stops when its control pipe from the front
closes.

After each proxied write, the front sends a one-way usage request on the control pipe, which marks usage dirty and
wakes the serve's store-maintenance thread to measure and apply the size rule. No request waits for that scan, and
the usage report may be unknown at first. A stopped backend has no live usage report.

**What it costs.** The front adds one loopback hop and one atomic activity write per action, and neither to a public
page file. Foreground requests never walk the store for quota, and expiry examines people rather than kernels or
items. Memory grows with active backends, bounded by the idle stop.

## 8. Confinement of a person's serve

Every person's serve runs as the same Unix user as the front, so the jail must refuse, call by call, what one person
could do to another's processes and files. [PERSONAL_JAIL.md](PERSONAL_JAIL.md) is the table of what is refused and by
which layer. In short:

- **Landlock** (`serve/personal_backend.py:confine_reads`, `confine_reach`, and `toolbox.confine_workspace`) limits
  files that are opened or listed to the person's home and the public read roots, scopes signals and abstract UNIX
  sockets to the backend's own processes, lets TCP bind only port 0, and lets TCP connect only to the ports of the
  KernelBox boundaries the backend finds named when it starts (`kernelbox_reach`). So a person's serve cannot reach
  the front's loopback port, where a request counts as the owner's, or another person's serve.
- **A seccomp filter** (`confine_syscalls`) refuses what Landlock does not govern: ptrace and its kin, new namespaces,
  the kernel keyring, bpf, perf_event_open, io_uring, MPTCP sockets and `MSG_FASTOPEN` sends (the two routes around
  the TCP rule), every UNIX-domain `socket()` and datagram socket pair (because Landlock does not govern `connect()`
  to a UNIX path), and `clone3`'s `CLONE_INTO_CGROUP`. The filter knows only x86_64's call numbers.

Personal retention therefore needs Landlock ABI 6 and x86_64. A front below that refuses to start with
`personal_landlock_unavailable` or `personal_arch_unsupported`, and there is no degraded mode. Run
`python3 studio/kernelscope/src/lineinfo_split/serve/landlock_probe.py` on a host to see its ABI and whether a
personal front would start there.

A KernelBox boundary reached through an HTTP proxy needs the proxy's port instead of its own. A proxy on loopback
could relay a CONNECT to the front, so a front whose boundary goes through one refuses to start with
`personal_loopback_proxy`. A boundary added after a person's serve started may have a port that serve cannot reach,
so a call to it refuses with `personal_boundary_unreachable` (`core/rsi_core/mcp.py:limit_ports`), and the serve picks
the boundary up at its next start.

**Secrets.** A person's serve holds none of the front's identity secrets. Its environment is opt-in: it keeps only the
names that the env registry (`core/rsi_core/env.tsv`) marks as read by a person's process, the toolchain's fixed
names, the interpreter's and locale's own names, and the network settings (`serve/zygote.py:network_name`).
[PERSONAL_ENV.md](PERSONAL_ENV.md) lists each name that crosses and the ones that stay out on purpose. A proxy setting
that carries credentials (any `@`), a query, a fragment or a control character never crosses
(`serve/zygote.py:proxy_withheld`), and when that proxy is the one the serve itself takes to the people's KernelBox,
the person's serve is GPU-off with words that say why (`person_proxy_refusal`). The backend also scrubs the door's
actor key, the agents' tokens and the owner's session bus and SSH and GPG agent addresses from its environment and
from the start-up copy its children inherit (`serve/personal_backend.py:FRONT_SECRETS`, `scrub_environment`).

**Paths a person cannot see.** Landlock refuses the open of another person's file but not its lookup, so the product
must never answer according to whether a path outside a person's read roots exists. One rule, `toolbox.py:visible_path`,
resolves every path a request or a compiler names, walking it as the kernel does and stopping at the first component
outside the read roots. The dependency and line-table lists are filtered through it where they are made
(`toolbox.py:visible_only`). A compiler that a person runs can still tell whether a path outside their read roots
exists, because Landlock answers such an open with "Permission denied" where a missing path gives "No such file",
and the preprocessor opens paths in ways no scan of the source can follow. A person can also list `/proc`, so they can
learn which process ids are live. They can never read the content of such a file, a directory listing, or another
process's environment or command line. Only a mount and pid namespace per person would hide the rest.

**Compiler flags.** Personal mode refuses the `arbitrary` nvcc flag policy at startup with
`personal_nvcc_flags_arbitrary`, because nvcc passes `-Xcompiler` text to a shell, so a posted flag could run a host
program in the tool jail. The serve sets `KSCOPE_NVCC_ARBITRARY_REFUSED=1`, so a refusal of a flag under the safe
policy never suggests the arbitrary one (`serve/nvcc_policy.py:validate_flags`).

## 9. GPU work from a person's serve

A person's GPU work goes to a storeless KernelBox, one that keeps no task store, artifact store or staging and sends
NCU reports and power series back inline, so it keeps nothing past the person's workspace. Each private operation
takes its form from that KernelBox's `server_status` when it starts (`kbox_policy.py:private_mode`), and refuses its
runs when the KernelBox did not answer, so it never guesses. Before each run is sent, the client checks that it holds
a current answer that the server is storeless and treats its token as person tier
(`kbox_policy.py:_require_storeless_server`). A KernelBox that keeps runs is refused before any input is sent, and
KernelBox refuses a person-tier token on a server that keeps runs too, so neither side alone can send a person's work
to a store.

Each person's serve sends its requests under a client id of its own, which the front makes
(`serve/private_remote.py:person_client_id`): `k-` and 32 hex digits of an HMAC of the person's workspace key under a
secret in `<people>/.kbox-client-key`, which no person's serve can read. The id is stable for the person, differs
between people, and cannot be computed from a login name, so the people's shared person-tier token keeps each
person's jobs apart by it. The front never hands a serve that token itself. It sends the person's own credential,
`kp-<client>.<until>.<mac>`, an HMAC of the id and a Unix time a day after the serve's start under the people's token
(`serve/private_remote.py:person_kbox`, `CREDENTIAL_LIFE_S`). KernelBox checks it
(`studio/kernelbox/python/kernelbox/mcp/auth.py:person_dated_mac`), runs each call that bears it as that id, and
refuses it once its time has passed. Each restart of the serve brings a new credential, and from ten minutes before
the date (`serve/people.py:FORCED_STOP_MARGIN_S`) the front stops the serve whatever runs. So code in a person's serve
can reach only that person's own jobs, and a credential copied out of it works only until its date. A front with no
client id for a person gives that serve no credential, so it is GPU-off.

## 10. People who are likely the same person

This section applies only to a serve started with `KSCOPE_LIKELY_POOL=1` (`serve/likely.py:pooling`), and it is off by
default. A link can be induced from a shared network, and a linked person's fresh data then removes another person's
oldest runs, which a studio whose people sign in with their own login does not need. With it off, the serve reads no
tag for a person, keeps and restores no sighting and forms no group, so each person keeps section 5's own limit. The
front then reads only the network tag, to count the networks active in the last hour for the owner
(`serve/likely.py:network_of`), and keeps it in memory with no person beside it.

With it on, the front tracks people who sign in separately but share a network or a browser, shows the owner these
groups, and gives each group one shared limit of `max_mib`, so the size rule removes the oldest data across all of
the group's workspaces.

### 10.1 What links two people

The door is the only process that sees a request's network address and cookies, so it turns them into two short
tags and sends the serve only the tags (`studio/cloud/door_seen.py`).

- **Network.** The client's IPv4 address, or the /64 prefix of its IPv6 address, because one home or phone line
  holds a whole /64 and privacy addresses change within it. Behind a proxy on the box the door takes the last entry of
  `X-Forwarded-For` only when the install says such a proxy appends it (`--forwarded-for`), and otherwise a loopback
  peer has no network, because anyone who reaches the door directly could write that header. Only a global address
  names a network.
- **Browser.** At sign-in the door gives the browser a `kg_device` cookie of 128 random bits, unless it has one.
- **The tags.** A tag is `n` or `b` followed by the first 16 hex digits of an HMAC-SHA256 of the value, keyed with 32
  random bytes in `seen.key` beside `people.json`. The serve never gets that key, so a tag cannot be turned back into
  an address. The door logs neither value.
- **Transport.** The door sends a person's tags in `X-KScope-Seen` and signs them, bound to the request's actor and
  timestamp, in `X-KScope-Seen-Sig`. It drops both headers from what a client sends. The front records only tags
  whose signature checks (`serve/likely.py:signed_tags`) and drops both headers before the person's backend.

### 10.2 What the serve keeps

The front keeps each person's latest tag of each kind, with when it was seen, in their activity record, beside the
last usage their backend reported, so neither adds a write. Nothing else is kept. Removing a workspace forgets its
tags. Two people are linked while their latest tag of one kind is the same and current for both: a network sighting is
current for an hour and a browser sighting for 12 hours (`serve/likely.py:CURRENT_S`), so a cafe or an office links no
one who has left it. A group is a connected set of two or more linked people.

### 10.3 The shared limit

Each workspace still lives in its own backend, which alone may change its store, so the front decides how far removal
goes and each backend removes its own part (`serve/likely.py:LikelyPools`). A grouped backend never prunes by itself:
its size rule only measures, removes its candidates at or below the cutoff the front sends, and takes its full state
from the front (`serve/usage.py:WorkspaceUsage.set_pool`).

After a write by any member, one job on the front's pool passes the group, at most once a second:

1. It asks each member for its last measured usage. A stopped member's last report stands, because no other process
   changes its store, and one with none is started for the pass, at most four per pass (`POOL_STARTS`). A member that
   holds data and cannot be asked holds the pass, so nothing younger goes in place of its older data, and the group
   stays full until it can be asked. Every reply is checked, so one backend can never size another's removals.
2. If the members' total is within the limit, each member is told it is not full.
3. Otherwise, with excess E, each member lists its removal candidates in section 5's order with the bytes each frees,
   until they cover E. A candidate's rank is its tier, then its creation time.
4. The front merges the lists by rank and walks them oldest first until they cover E. The rank where it stops is the
   cutoff (`serve/likely.py:cutoff`). It lists the members again to catch any change since, starts over when a
   member shrank or the limit rose, and then sends the cutoff to every member, each of which removes its own
   candidates at or below it with section 5's rechecks. So no candidate goes while a lower-ranked one stays anywhere in
   the group, except where a busy family or a member the directive cannot reach keeps its own for the next pass.
5. If all candidates together cannot cover E, every member is marked full, and a growing operation refuses with
   `space_full`, saying the limit is shared with other workspaces that seem to be the person's, without naming them.

Starting a stopped backend for a pass goes through neither admission nor the clock, so the person's expiry does not
move, and it never starts a home whose removal is pending, whose clock is unknown or which is past its lifetime. The
idle stop leaves such a serve up for 60 seconds (`POOL_HOLD_S`), so the removals sent to it apply.

### 10.4 What the owner sees

The `workspaces` op adds `likely_groups`. Each group gives its people's ids, what links them (`network`, `browser` or
both), the members' last known total usage, the limit and whether the group is full.

## 11. Per-person cgroups

Each person's serve, and every tool it starts, runs in a cgroup of its own, so one person cannot exhaust the box's
memory or process table, and the CPU is shared per person rather than per process. `serve/person_cgroups.py` holds the
mechanism, and the front calls it.

The serve's systemd unit must delegate its cgroup (`Delegate=yes`) and start its processes in a leaf of it
(`DelegateSubgroup=`), because cgroup v2 lets a cgroup give controllers to its children only while it holds no
process itself. At start the front enables `memory` and `pids` (and `cpu` when the unit has it) for the unit's
children, and makes `people/` beside the serve's leaf to hold every person's cgroup. For each person's serve it makes
`people/kgp-<front pid>-<front start time>-<random>`, never the person's name, because `/proc/self/cgroup` shows the
name to the person. A starting front kills and removes the cgroups of a front that is gone, and leaves a live
front's alone. The serve joins its cgroup by writing `0` to its `cgroup.procs` as the first thing it does with its
configuration, before any thread or process starts, so everything it starts is born inside it. When the serve is
reaped, the front kills whatever is left and removes the cgroup.

| File | Value | Why |
|---|---|---|
| `people/memory.max` | three quarters of the memory the serve may use, or `KSCOPE_PEOPLE_MEM_MAX` | so the people together cannot fill the box |
| `people/memory.high` | 15/16 of the people's cap (`SHARED_HIGH`) | past it the kernel slows and reclaims rather than kills, while the front's relief takes idle memory back |
| `people/cpu.weight` | 100, the serve leaf's | so the people together take at most an equal share of the CPU from the owner's side |
| `memory.max` | a quarter of the memory the serve may use, at most 8 GiB on a public front, or `KSCOPE_PERSON_MEM_MAX` | so one person cannot take the others' memory |
| `memory.oom.group` | 1 | an out-of-memory kill ends the whole cgroup, so no tool outlives its serve |
| `memory.swap.max` | 0, where the kernel accounts swap | so a capped person cannot spill into the shared swap |
| `pids.max` | 4096 tasks, threads included | so one person cannot fill the process table |

A person's cgroup has no `memory.high`, because it slows every process in the cgroup, the serve's request threads
included, and a serve held there hangs rather than fails. `KSCOPE_PERSON_MEM_MAX` takes a size like `16G`, and `0`
means no cap.

The serve's read jail hides its own cgroup's files, so the front sends the serve its cap, and the serve sets
`RSI_MEMORY_MAX`, which `rsi_core.proc` counts as this process's own limit, so its workers' memory budget and its
workflow pool's slots size by the cap rather than the host's RAM. A person's serve keeps warm workers up to a
third of its cap (`serve/worker_memory.py:_worker_mem_budget_bytes`, `_PERSON_BUDGET_SHARE`), measured against what
the kernel charges its cgroup, and the rest is room for a running build's compilers.

Nothing in one person's serve bounds all people's warm workers together, and at the shared cap the kernel kills
whichever person holds the largest task, busy or not. So while the people hold more than 7/8 of the shared cap
(`SHARED_MARK`), the front stops one idle person's serve each second, the least recently used, through the idle stop's
own steps (`serve/people_backends.py:_relieve_shared_cap`). An idle person here has no open request, no run or build
still working and no uncollected reply. The rule looks once a second, so a fast rise can still reach the shared cap
first, and the kernel's kill stays the backstop.

A person stopped by a cap is told which one. The front reads the cgroup's `memory.events` and `pids.events` before
each request it passes on, and names a cap only for a rise since then, so a request that failed while the kernel
killed in the cgroup, or that failed to fork at the tasks cap, is refused with `personal_memory_cap` or
`personal_pids_cap` and a sentence that names the cap and its value.

The serve's Landlock rules refuse every write and directory creation under `/sys/fs/cgroup` and its listing, and the
seccomp filter refuses `clone3`'s `CLONE_INTO_CGROUP`, which Landlock does not see, so a person cannot leave their
cgroup. A cgroup guards fairness, not confidentiality, so on a host where the serve's cgroup cannot be used (no
delegation, a missing controller, an unwritable cgroup file) the front still serves, and its status
(`workspace.person_cgroups`) and log say the cgroups are off and why. A person's own status says whether their serve
runs in a cgroup of its own (`workspace.person_cgroup`, from `person_cgroups.joined`), so a check of a public studio,
where strangers sign up, can fail loudly when it is off.
