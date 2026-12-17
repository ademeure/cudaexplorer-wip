# File watch: edit in Cursor, build in CUDA Explorer

A person edits a kernel in their own editor, such as Cursor, and CUDA
Explorer rebuilds, reruns or retimes it on every save. This page is the
design of record. It names the deployment modes, picks one mechanism per
mode, and states the security posture. Working with a local agent (a trigger file, results written back, a
queue of steps) is [PAIR_LOOP.md](PAIR_LOOP.md).

Plain rule: **the editor follows the disk while a watch is on. A
change is an edit, so it goes through the same build chain a keystroke goes
through, under the same Auto-build rule.**

## 1. The deployment modes

| mode | serve runs | browser runs | the files live | can the serve read the files? | can the browser read the files? |
|---|---|---|---|---|---|
| (a) local | the user's box, loopback 8321 | same box | same box | yes | yes (Chromium) |
| (b) remote serve, local files | a remote box, behind the gateway or an SSH tunnel | the laptop | the laptop | **no** | yes (Chromium) |
| (c) remote serve, remote files | a remote box | the laptop | the remote box (Cursor Remote-SSH) | yes | **no** |
| (d) the serve has not answered | none answering | anywhere | anywhere | no serve | yes (Chromium), but nothing can build until a reload |

### While the serve has not answered

`liveedit.js` `paintMode` reads `/api/status` once. Until a read answers,
the editor is read-only and the live controls collapse to a hint line,
because a build is a serve verb and the browser never compiles on its own.

## 2. The three mechanisms

### (1) Browser-side: the File System Access API

`window.showOpenFilePicker({multiple: true})` returns `FileSystemFileHandle`
objects. The page polls `handle.getFile()` on an interval and compares
`lastModified` and `size`. A change reads the text and pushes it into the
editor.

Facts that shape the design:

- Chromium only (Chrome, Edge, Arc). Firefox and Safari do not ship
  `showOpenFilePicker`, and Brave ships with the File System Access API
  turned off. The popover says so, and points at (2) when the serve watches files.
- The picker needs a user gesture. Permission is per handle, `read` mode.
- Handles survive a reload when stored in IndexedDB (structured clone).
  After a reload `queryPermission({mode: "read"})` answers `prompt`, and
  `requestPermission` needs one click. So the popover shows a one-click
  `Re-allow` button. Nothing is read before that click.
- `FileSystemObserver` exists behind a flag in some Chromium builds. It
  is not on by default everywhere, so polling is the mechanism and the
  observer is a follow-on. Polling one `getFile()` per second per file is
  a metadata stat; it costs nothing visible.
- A deleted file makes `getFile()` throw `NotFoundError`. Editors that
  save by rename (write temp, rename over) look like delete + create for
  one tick. The watch keeps the handle, reports `missing`, and recovers on
  the next tick when the path is back.

Security: the browser never exposes a path, only a name. The page reads
what the user picked and nothing else. No serve change, no config, no
token. This is the zero-install path.

### (2) Serve-side: a watch registry behind an allow-list

`POST /api/watch {"action": "add", "path": "...", "name": "<artifact>"}`
registers one file. A thread in the serve `stat()`s every registered path
twice a second. A change bumps a sequence number and stores an event that
carries the new text (capped). The UI long-polls
`GET /api/watch?since=<seq>&wait=<s>` (wait capped at 25 s; the gateway's
upstream inactivity bound is 610 s, so a long-poll passes through it).

A poll may add `sync=1` (`GET /api/watch?since=<seq>&wait=0&sync=1`; `1` or
`true` turns it on and any other value leaves it off). The serve then waits
for the watch thread to finish a pass that started after the request
arrived, and answers as usual. So the answer carries every save made before
the request arrived, including one the watch thread had not reached yet,
which can otherwise take up to half a second. The page asks this way before
it fires an agent folder's `go`, and before it lands a serve trigger's
change ("Serve watches in the same UI" in §4).

- Every pass runs in the watch thread, so no request thread runs a pass (an
  add still reads the file it adds, for its reply). A sync poll wakes the
  thread early, and a pass that was already
  running when the poll arrived started too early to count, so the poll
  waits for the next one.
- No pass starts sooner than 50 ms (`watch.SYNC_GAP_S`) after the last one
  ended, whether a poll woke the thread or not. Every poll that arrived
  before a pass started is answered when that pass ends, so several tabs
  share passes and cannot add up to a busy loop.
- A sync poll waits at most 1 s (`watch.SYNC_WAIT_S`), which keeps it under
  the page's 2 s bound even when a read is stuck on a hung mount, and then
  answers without a pass. A pass that failed covers no poll, and the thread
  tries again after the gap. A changed file that cannot be read is not a
  save, and a file whose open fails with a transient error (EIO, EAGAIN,
  EINTR, ENOMEM, ETIMEDOUT, ESTALE, EBUSY, ENFILE, EMFILE, or one of a
  dropped network mount: ENOTCONN, ECONNRESET, ECONNABORTED, ENETDOWN,
  ENETUNREACH, EHOSTUNREACH; listed in `watch.TRANSIENT_ERRNOS`) is not a
  deletion: no event is emitted, the
  file's old (mtime, size) stays, and the next pass tries again. Every other
  open error keeps the meaning it always had: a socket or other special
  file in its place (ENXIO) is `refused`, and EACCES, a root turned into a
  looping symlink and the rest count as the file being gone.
- A read that fails for good (any errno outside that list) means what it
  always did in a pass: the change is emitted without its text.
- An add tries a quick transient failure of its own open, fstat or read 3
  times, 50 ms apart (`watch.ADD_TRIES`, `watch.ADD_RETRY_S`), so a one-off
  blip does not refuse a file the page is restoring. A failure that took
  100 ms or longer, such as a hung mount timing out, is not tried again. The
  add holds the registry's file lock meanwhile (one file read at a time), so
  a pass can wait behind it. When every try fails quickly, that wait is
  about 100 ms more than a single try. The worst case is two quick failures
  of just under 100 ms each and then a slow third try, which holds the lock
  for that slow try plus about 300 ms (the two quick tries and the two
  sleeps). The cutoff is measured in wall time, so a quick error on a thread
  that the box does not run for 100 ms or more counts as slow, and the add
  is refused with "try again" a little sooner than it had to be. That is an
  accepted trade-off. A new file that still fails registers nothing and is refused
  with 400 "could not be opened or read just now; try again", and one whose
  read or fstat fails for good is refused at once with the reason, such as
  "could not be read (Invalid argument)", because the page's first sight of
  a file's text must be the add's reply. An event above the add's floor
  would land as a change, so a trigger would run the request already in
  the file. A re-add of a file the serve already watches answers 200 with
  `existing: true` and no text instead, as it always did, and the watch
  keeps its state, so the text comes with the next change.
- So while one watched file cannot be read, every sync answer says
  `synced: false`, even when the other files' saves are in it, and the
  thread tries that file again every 50 ms while a poll waits.
- At most 8 sync polls wait at once (`MAX_WAITERS`, counted apart from the
  long polls). A further one answers at once with `busy: true` and
  `retry_ms`.
- A sync poll answers at once with nothing new when the watch is off, when it
  watches nothing (also when the last watch is removed while it waits), and
  when its thread is not running (stopped, never
  started or dead). A sync poll never long-polls, so its `wait` is ignored.

Every sync answer carries `synced`. It is true only when a pass that started
after the request arrived covered the answer, or when nothing is watched, so
there is nothing to miss. It is false when the watch is off or its thread is
not running, when the poll was refused as busy, and when no pass covered it
within 1 s, because the passes failed or a read was stuck. A poll without `sync` has no `synced` key.

A pass sees a save only through the file's (mtime, size). So a save that
keeps the size and lands within one timestamp tick of the file system after
a pass looked at the file is invisible to the watch, and `synced: true`
cannot vouch for it. Local file systems keep nanoseconds, so this is rare
there, but sshfs (SFTP version 3) reports whole seconds, and NFS follows the
server. This limit is as old as the watch.

Why `stat()` polling and not inotify: no dependency, works on NFS and
sshfs, and the registry holds a handful of files. The loop is one thread
with one condition variable.

Security posture. A serve-side watch reads any file the serve user can
read. So it is an explicit operator opt-in, off by default:

- `KSCOPE_WATCH_ROOTS` (`os.pathsep`-separated absolute directories) or
  `--watch-root DIR` (repeatable) turns it on. Empty means off:
  `GET /api/status` reports `watch.enabled = false`, and every
  `POST /api/watch` answers 403 in words. This holds on loopback and
  through the gateway alike.
- A path must resolve (`realpath`) under one root's `realpath` at add
  time, and every later open walks from the root's directory fd one
  component at a time with `O_NOFOLLOW` (`watch.open_inside`). So a
  symlink placed anywhere below the root after the add, a parent swapped
  for a symlink, or a FIFO/device in place of the file is `refused`, with
  no window between a check and the read. Only regular files. Files over
  the cap (2 MiB) are watched but their text is not shipped; the event
  says `too_large` and the UI says so. Only the newest event of a watch
  keeps its text, so memory is bounded by watches x cap. At most 8
  long-polls wait at once; further ones answer at once with `busy: true`
  and `retry_ms`, and the UI waits that long before polling again. A
  watch's display `name` is at most 256 characters.
- `--no-allow-run` refuses the watch too (`allow_run` gates it, the same
  gate every compile verb sits behind). A watch exists to feed compiles.
- The registry is in memory. A restart drops it; the UI notices its ids
  are gone and re-adds them. The add reply carries the file's current text,
  so the editor syncs at once (also on a document switch back).
- Ids carry a per-boot nonce (`w<n>-<boot>`): a restarted serve never
  hands out an id that a page from the previous boot still holds, so a
  change to one file can never land in a tab that follows another. The UI
  also matches each event's `path` against its row, and treats a row as
  live only while the registry lists its id FOR ITS PATH. A poll whose
  `since` is past the registry's sequence (a cursor from before a restart)
  answers at once, so the page re-registers without waiting out the poll.
  The page then asks from 0, once an add answers with a new nonce or a
  reply's `seq` is below the cursor it asked with. Each row registers
  again with a floor that skips its older events, so a row first added in
  the new boot (before the poll saw the restart) keeps its first save.
- The add reply's `seq` is the sequence read BEFORE its text. The UI skips
  that watch's events at or below it: they are older than the reply's
  text, and a late one would put an older text back. File reads run one at
  a time, and a poll's read and the event it emits are one step to an add,
  so every event above the reply's `seq` comes from a read made after the
  add's own.
- The add reply also carries `mtime_ns` and `size`, the pair of its own
  read (null when it read nothing), and every event carries the pair of
  the save it reports. A re-add of a file the serve already watches can
  read a save the watch thread has not reported yet, and the thread's next
  pass then reports that same save as an event above the reply's `seq`.
  So the page takes the row's first event above the floor whose pair
  equals the add's as the save it already has, and lands nothing, and a
  plain-text trigger fires once for it. Only that first event
  is compared, because every later one is a later save, also within one
  batch: a later event of the batch that has the add's pair again is a
  save put back, and it lands. The reply's pair is that of its text: when
  an fstat after the add's read differs from the one before it (a write in
  place during the read), the add reads again, up to `watch.ADD_TRIES`
  reads, until the two agree. When they never agree, the reply carries no
  pair, and the page lands that save's event as before. The `watch`
  object's own pair cannot serve for this: for a file the serve already
  watches, it is the pair the last pass saw. Two saves with the
  same size inside one timestamp tick have the same pair, so when the add
  read the first of them, the page takes the second for it and does not
  land it. That is the limit a pass has already (below). The page reads
  `mtime_ns` as a JavaScript number, which rounds it to 256 ns, well below
  any file system's tick.
- One watch per path, shared by every page. A remove emits a `removed`
  event that ends every held long-poll, so another page that follows the
  same file sees its id gone and registers the path again at once. The
  gone watch's text is dropped from the log, so memory stays bounded by
  the live watches.
- Through the gateway: anyone who holds the prefix and the credentials can
  already `POST /api/recompile` arbitrary code on that box. Reading files
  under an operator-named root is not more privilege than that. So with
  roots set, a gateway user may add watches. With roots unset, nobody can.

### (3) A local helper CLI (`kernelscope watch`)

For mode (b) in a non-Chromium browser: a small CLI on the laptop watches
the file and posts its text to `/api/recompile` (or to the project build
endpoint) on change. It needs the gateway URL, the Basic credentials and
the prefix, so it is one more secret to hold on the laptop.

**Not built.** Modes (a), (b) and (d) are covered by (1) for every Chromium
browser, and (c) by (2). The CLI would post the same body the Source pane's
Build posts, so the serve would need no change for it.

## 3. Decision per mode

| mode | mechanism | why |
|---|---|---|
| (a) local | (1) browser watch; (2) works too | (1) needs no config and no path exposure. (2) is the fallback for Firefox/Safari on the same box. |
| (b) remote serve, local files | (1) browser watch | the serve cannot see the laptop. Non-Chromium: (3) later, or the Source pane's copy / bulk / paste tools (⋯ drawer, Text). |
| (c) remote serve, remote files | (2) serve watch; or `Save to a folder…` | the browser cannot see the remote disk. Opt-in roots on the serve. A serve that names no root (the default) leaves the person a copy: `Save to a folder…` writes the files to the laptop and watches them there, which turns (c) into (b) (§4 "Save to a folder"). |
| (d) the serve has not answered | nothing builds | the watch button stays hidden with the rest of the live controls; the hint line already says a serve is needed. |

Mechanisms (1) and (2) ship with the UI. (3) is not built.

## 4. The UI (`webui/filewatch.js`, `webui/filewatch_popover.js`, `webui/pairfolder.js`, `webui/filewatch.css`)

`filewatch.js` owns the watch's state and the button's face. The popover is its own file,
`filewatch_popover.js` (`FileWatchPopover.create`), which index.html loads just before
`filewatch.js`. It holds no watch state: it paints what `filewatch.js` `popoverView` gives it and
asks for every change through `filewatch.js` `popoverActs`.

The agent folder's own files are `pairfolder.js` (`PairFolder.create`), which index.html loads
before both. It reads and checks the folder's manifests (`kscope-project.json` and
`kscope-workspace.json`), runs Pair in a folder (open or make the folder's kernel, or write this
kernel's project, guide and manifest into it), makes an agent workspace, keeps the manifest
following the kernel, and asks before Stop leaves typing behind. `filewatch.js` attaches the folder
as a watch source: its go, the rows of the files its manifest names, and the order the folder's
reads land in ("The agent folder" below). The two talk through one context object that `filewatch.js`
passes to `PairFolder.create`, whose functions the head of `pairfolder.js` lists: the document on
screen, the attached folder, attach and detach, the folder pass and its warning line, and the
typing Stop asks about. `PairFolder.logic` (the manifest checks and the agent's guide text) runs in
node like `FileWatch.logic`.

### The header: one button

The source header's core holds ONE control, in the static slot `#srcWatch`
(a `data-tb-id="watch"` item of toolbar.js, [TOOLBAR.md](TOOLBAR.md)). It has the
lowest priority in that header, so a narrow header moves it into the ⋯
drawer first. Its face is all it shows, at most about 110 px:

| state | face | meaning |
|---|---|---|
| idle | eye + `watch` | nothing watched |
| ok | eye with a green dot + `N files` | every file is followed |
| warn | amber dot, amber outline | a file is missing, needs a tab, needs a re-allow, is over the serve's cap, or the last change warned |
| paused | hollow grey dot, dashed outline | nothing is followed until Resume |

The dot pings once when a change lands. Hovering names the files and the
last change (idle: what the button does); the tooltip is off while the
popover is open, since it would cover it. Nothing else lives in the
header: the browser-support note, Pause and the serve roots are in the
popover. Hidden under `body.ks-mobile`: a phone has
no picker and no Cursor.

### The popover

A click on the button opens it. Esc closes it and returns focus to the
button; a press outside it, or focus moving to another control, closes it
too. It is appended to `<body>` and placed with `Panes.placePop`, because
the header clips and a spilled button lives in the drawer. While open it
reads the button's rect once per frame, so it moves with the button
(a pane split dragged, a spill, a window resize) and closes when a spill
hides the button in the closed drawer; keyboard focus inside it then moves
to the ⋯ button, where the watch now lives. Top to bottom:

1. **Watch files** and the status: `N files · last change hh:mm:ss ·
   rebuild queued`, `paused · N files`, or `nothing watched yet`. Then the
   alerts, most actionable first: `Re-allow` after a reload, a missing
   file, a file with no tab, a file over the serve's text cap, the last
   conflict warning.
2. **On this computer**: `Pick files…` (mechanism 1), and `Save to a
   folder…`, which writes the document's files into a folder first (see
   "Save to a folder"). Where the API is missing (Firefox, Safari)
   `Pick files…` is disabled and one line says why and what to use
   instead, and the second button is `Download files`.
3. **On the serve**: a path box and `Add`, the serve's roots listed under
   it (mechanism 2). A serve without `--watch-root`
   has no section.
4. **Watching**: one row per file: name → tab (a select), `local` or
   `serve`, the state (`ok`, `missing`, `needs OK`, `no tab`, `too large`,
   `waits`), the trigger toggle (a bolt mark; filled when on), and ✕ to stop watching.
   **Results**: `Write to a file…`, then the result file's name, when it was
   last written, and ✕ (see "The result file").
   **Agent**: `Pair in a folder…`, then the folder's name, when the state
   was last written (or `running <id>`, `needs OK`, `not written`), and
   `Stop`; while a pick is under way the folder's name and what the page does
   with it (`writing the project`, `opening matmul`, `making matmul from the
   folder`) stand in that place. Under it the person's controls: `requests`
   on/off, the kinds the agent may run (time, timeline, NCU, SASS trace,
   CUDA trace) and `fast`/`cheap` (see "Pair in a folder" and "The agent
   folder").
5. **When a file changes**: the rule in force, in words (below), the
   `watch.immediate` toggle (inert, with a `turn it on` link, while
   Auto-build is off), and the conflict rule (`watch.conflict`).
6. **Pause** / **Resume**, and `Settings…`, which opens the Edit loop
   section (the poll period lives there).

### One watched file, start to end

1. Each picked file maps to an open source tab **by base name**. One tab
   matches: done. No tab matches: the user picks one in the list. Several
   match (two `common.h`): the user picks. Single-file artifacts map an
   unmatched name to the main document, unless another watched file already
   feeds it by name or two unmatched names would share it (a `go` picked
   with `kernel.cu` once replaced the kernel's text with its own). The
   mapping is pure logic (`FileWatch.logic.mapNames`) and tested in node.
2. The first read compares the disk text with the editor text. Equal:
   in sync, nothing happens. Different: the disk text is applied (the user
   asked the editor to follow this file). Text typed before the row took
   its tab gives way, because the pick is the answer for it. Text typed
   after that, while the first read waits (a pause, a question, a slow
   read), is typing, and the conflict rule below decides about it.
3. Every later change is applied to the tab's model as ONE minimal edit
   (common prefix and suffix kept, so the cursor and the scroll stay). It
   is an EDIT, written through `SrcView.writeIf`: the undo stack keeps the old
   text and the model change runs LiveEdit's own dirty path. `filewatch.js`
   never re-implements a build.
   The edit is its OWN undo step: the model's open undo element is closed
   before and after it (`pushStackElement`), so it never merges with the
   typing just before or just after it.
4. The mapped tab carries a dot (`ft-watch`) and a title with the file name.

**One editor model, one source row.** Two rows whose text lands
in one model would each take the other's text for typing, and a write-back
would put it in their own file. So a row never takes a tab whose model
another row already holds, and a trigger with a tab counts, because it
lands its own text there. Rows are compared by the model the tab opens
(`LiveEdit.modelKey`), never by the tab's name, because in a one-file
document every name opens its one source. What the person does by hand
takes the tab from the row that holds it: a file or a folder picked, a
serve path added, or a tab chosen in the list, and it takes it from every
row on that model. A pick of a file or folder that already has rows
changes nothing, as anywhere else, so a row of it that waits keeps
waiting until its tab is chosen. A row whose tab was only assumed gives it
up to a row that has it by name or as stored. Any other new row (a
restored one, a stored serve trigger) waits instead, and so does a re-add
of a row that has no tab while another row holds the model. A row that
waits, or that gave its tab up, reads `pick a tab…`, and its alert names
the row that holds the tab now, so choosing that tab in its list moves it.
A trigger that waits is a signal file. When the row that has a tab goes,
a row that waited for it keeps waiting, and its alert then asks for a tab,
so choosing the tab in the row's list gives it back (a serve row also
takes it again when it is added again and no row holds the model, but it
never takes it back by itself). A row
that waits is stored as waiting, so a reload or a document switch never
hands the tab back to the row the person moved it from, and a serve row
restored as waiting leaves the folder's file the person chose. The rule is
checked when a row takes a tab,
so a document whose tabs later collapse to one (a multi-file build that
becomes a one-file one) is not checked again.

### Save to a folder

This is for a kernel whose files exist only on the serve, such as a
project created or uploaded in CUDA Explorer, or any kernel on a remote or
hosted serve that names no watch root. `Save to a folder…`
(`showDirectoryPicker`, readwrite, Chromium) asks for a folder on the
laptop. The page writes each of the document's source tabs into it
(`tabs()`, so library tabs are left out), with the text the editor holds
now, typing not built yet included. Each file keeps its path relative to
the project, so `inc/h.cuh` lands in `inc/`. Each path is resolved first
(`a/../b.h` is `b.h`). When one is absolute or climbs out with `..`, every
path loses the directories they all share, so a one-file kernel's serve
path becomes its file name, and files whose paths are all absolute keep
their places beside each other, so an include of `../include/u.h` between
them still finds the saved header. A `..` that is left over (a relative
path that climbs above the others) becomes a directory named `_up`, so
nothing is
written outside the folder (`logic.savePaths`). Two paths that differ only
in letter case are one path on macOS and Windows disks, so the second is
not saved, and the popover names it. An artifact that names no source
file is saved as `<name>.cu`. A known limit: an artifact with no source at
all (a binary import) still has one empty editor model, so the save writes
an empty `<name>.cu` and watches it.

The page then watches the written files exactly as it watches picked ones
(`adopt`, as a pick by hand). Each goes to its own tab, every save in
another editor lands as an edit, and after a reload they ask for
`Re-allow` like any picked file. A row of the same name that reads another
file (an earlier folder's, or a serve row's) gives way, as it does to an
agent folder picked by hand, except a row of a file in the attached agent
folder (one it brought, or one saved there before it was attached), which
a reload would bring back: that row stays, and the popover names the saved
file as not watched. Each written file's row starts as an in-sync first
read leaves it (its text and its file's time and size), so typing done
after the write stays in the editor. Rows are one per name, so of two files
that share a name
(`a/util.h` and `b/util.h`) both are written and the first is watched, and
the popover names the one that is not. The folder is not an agent folder:
it gets no `go` and no state file, and the person's typing is not written
back to it. That is on purpose, because the agent folder makes `go` the
trigger, and a trigger holds every other file's save until `go` changes,
so a person saving in their editor would see nothing land. `Pair in a
folder…` on the same folder afterwards makes it one.

Before anything is written, the page reads what the folder already holds
at those paths. A file with the same text is left as it is, and an empty
one holds nothing to lose, so it is written like a missing one. A file
with other text, or one the page cannot read, holds the save, and the
popover asks (`kern.cu in work/ holds other text.`). `Overwrite` writes those
files too, except one the page cannot read, which it names as not written.
`Load the folder's` leaves them as they are and watches them,
so the first read brings their text into the editor as an edit, and
Ctrl/⌘Z brings the editor's text back. `Cancel` writes nothing. The answer
starts the save again from the folder's texts as they are then, and each
file is written with the editor's text at the moment of its write, so
typing done while the question waited, or while the folder was read, is
what gets written. A file created or changed in the folder meanwhile is
asked about again, never written over. Each write reads the file once more
before it swaps in, and a file that changed since keeps its text. A
document switch, or a newer save, stops a save between its steps and drops
its question, and a write it stops is never swapped in (it may leave an
empty file and the directories it made, which nothing deletes). A newer
save reads the folder only once an older save's writes have ended, so an
older write never lands after it. A write that never ends (a hung disk)
holds a later save 10 s at most, and that save then says so. A save that works takes down the warning
line an earlier save left.

Where the browser has no `showDirectoryPicker` (Firefox, Safari, Brave by
default), the button reads `Download files`. One file downloads as itself,
and several as one `.zip` named for the kernel that keeps their paths
(`logic.zipStore`: stored entries with UTF-8 names). Nothing is watched
then. The serve takes no part in any of this, so there is no new op, no
new privilege, and no write into its tree.

### What a change triggers

A watched change lands in its tab as an edit, exactly like typing. So
WHETHER it builds is the edit loop's own Auto-build rule
(`edit.autoRecompile`, the source header's `auto`); the watch adds only
WHEN (`watch.immediate`):

| Auto-build | `watch.immediate` | a saved change |
|---|---|---|
| off | either | updates the editor; nothing builds. The popover says `Auto-build is off: a change only updates the editor. Press Ctrl/⌘⏎ to build.` |
| on | on (default) | builds at once: `LiveEdit.recompile({fromAuto: true, launch: LiveEdit.autoBag()})`, the build the idle timer presses. A save is one discrete event; there is no typing to wait out. |
| on | off | waits for the same idle delay as typing: the edit armed LiveEdit's idle timer, and the watch adds nothing. |

The popover states the row in force, for example `Auto-build is on (then
run): each save builds at once.` The `then` step (`edit.then`) runs after
that build as after any other. A save that puts the editor back on the
built text builds nothing, as typing back to it does.

A change that lands while a build runs queues exactly ONE rebuild, fired
when `LiveEdit.isBusy()` clears. If a build starts after the change landed
first (the idle timer, a manual Build), that build read the models live and
carries the text, so the queue is dropped: the watch compares
`LiveEdit.dispatchSeq()` (bumped each time a build takes the models) with
the value it stamped when it queued. Turning Auto-build or
`watch.immediate` off voids a queued rebuild. Ten saves during one build
give one rebuild with the last text. The apply is an edit, so
`edit.cancelStaleAuto` (default on) also applies: a save during an
automatic build cancels that stale build, and the queued rebuild takes its
place. Either way the last build carries the last text. The decision table
is pure logic (`FileWatch.logic.mode` / `decide` / `drain`) and tested in
node.

### A save during a build (`saved_during_build`)

The serve stamps each working source a build writes, and a save of that
source which lands while the build runs (the page's own write-back through
`/api/watch` action `sync`, or an agent's edit of the watched file) makes it
refuse the build with 409 `saved_during_build`. The build writes nothing over
the save and keeps nothing of its own, and the reply names every saved file
(`files`, paths in the document, whose first is also `file`). The page keys
on the code, never on the words. The sentence's
last part tells an API caller to send the file's current text, and the page
shows its button in that part's place.

The source strip shows the serve's sentence, with a "Build the saved text"
button and a `details` toggle whose paragraphs open at once, floating above
the footer (`livestatus.js renderSavedDuringBuild`), so the editor never
moves. There is no badge, because the sentence says nothing was built and a
~700 px Source pane's footer has room only for the button and the toggle.
The line stays when the save lands in the editor and makes the document
dirty (`liveedit.js computeDirty`), and it is never shown as an outcome for
older text, since it is about that very change (`livebuild.js
applyOutcome`).

The button calls `FileWatch.loadSaved(replace, files)`. It checks again that
watched sources feed every saved file, then reads every watched source from
disk at that moment, not from the last poll, and compares it with its editor:

| the editor | what happens |
|---|---|
| holds the disk's text | it builds |
| lacks the save, and nobody typed since the watch last landed a text | the disk's text lands as one undo step that replaces only the changed middle (`writeDisk`, the apply every watched change uses), then it builds |
| holds typing the disk lacks | nothing builds. The line names the file, and a second button, "Replace typing & build", lands the saved text over the typing (Ctrl/⌘Z brings it back) and builds. The header's Build builds the typing instead |
| the save waits for the agent's go | no button: it lands with that go |

The button is offered only when watched sources feed every file the refusal
names (`FileWatch.covers(files)`). In a one-tab document any watched source
feeds its one file. Otherwise a file needs a source on exactly its tab: a
watch of `other/inc/h.cuh` does not feed `inc/h.cuh`. With a saved file
unwatched the page cannot read that save, and a build would post the
editor's older text over it, so the line offers "Watch the file…" (the
popover), names the unwatched file, and offers no build. The press checks the
coverage again, because a watch can be removed after the line was drawn, and
falls back to that line when a saved file lost its watch. A serve that does
not answer the press's read shows as unreachable ("server not running"), not
as a save the page could not read.

How this meets `edit.cancelStaleAuto`. A save that reaches the editor during
an automatic build still cancels that stale build, and the queued rebuild
carries the save, so the refusal is never seen. A save the editor has not
taken (a manual build, Auto-build off, the poll not there yet) lets the build
run on, and the serve refuses it. Nothing rebuilds on its own after the
refusal, beyond the one rebuild the watch queued for a change that landed.

A phased build's phase B never retries older text over a save. A phase B
refused `saved_during_build` shows the line above and posts nothing, and the
line replaces a "verified" verdict that phase B pushed (build_watch) before
its refusal. Any other failure of phase B (`upgrade_lost`,
`tree_superseded`, which a save during phase B's compile can cause) retries
the build's text once, as a plain build (`livebuild.js deliverPhaseA`). That
retry carries `_fallback_of`, the token of phase A, because only the serve
can tell whether a file moved: it holds phase A's stamps of every file it
wrote, a file the page does not watch among them, and it knows its own
rewrites (unroll, inline SASS), which the page would take for a save. The
serve refuses the retry with `saved_during_build` when a file moved since
phase A, which shows the line above, and with `fallback_unverified` when it
can no longer prove that nothing moved. That code shows its own line
(`livestatus.js renderFallbackUnverified`): the serve's sentence and a plain
Build button, which builds the editor's text as the header's Build does. No
other build carries `_fallback_of`.

An older setting, `watch.onChange` (`build` / `idle` / `none`), chose what a
change did apart from Auto-build, so a watch could build while Auto-build
was off. It is retired. A stored `idle` or `none` becomes
`watch.immediate = false`, `build` becomes the default, and Auto-build
itself is never flipped ([SETTINGS.md](SETTINGS.md) "Storage").

### Conflict rule (`watch.conflict`)

The watcher remembers the last text it wrote per tab (or, after an
in-sync first read, the text it found, or before any read, the text the tab
held when the row took it). If the editor text differs from
that when the disk changes, the user typed in the browser. All
comparisons run in LF space: Monaco keeps one end-of-line per model, so
a CRLF file and its LF twin are the same text.

- `disk` (default): the disk wins, the text is applied, and the popover
  warns `the disk replaced your typing · Ctrl/⌘Z restores it` (the button
  turns amber). The apply is an edit and its own undo step, so ONE undo
  brings back exactly the text the user had typed, even when the save
  landed straight after a keystroke. Nothing is lost and the loop never
  stalls.
- `keep`: the disk change is skipped and the popover warns `skipped a disk
  change: you typed here`. The next disk change tries again.

The default is `disk` because the user who turns a watch on has named
Cursor as the editor of record. Refusing would stall the loop they asked
for.

### The trigger file

A row's trigger toggle (the bolt) makes it the trigger ([design/PAIR_LOOP_DESIGN.md](design/PAIR_LOOP_DESIGN.md)
§3a). While a row is a trigger, nothing else moves the editor: another
file's change is read and held (its row says `waits`, the summary counts
them); a change to the trigger applies every held text, then its own text
when it maps to a tab, then builds ONCE under Auto-build, at once whatever
`watch.immediate` says and even when nothing changed (the agent asked to
measure again). A newer text of a row that waits replaces the one it
held, even while the row has no tab, and a newer text that lands, or
that the editor already shows,
ends the wait, so an older held text never lands after it. During a
build it queues that one build (the drain's
`force`). With Auto-build off the texts land and nothing builds. The
trigger's first read (a pick, a reload, a re-add) is a baseline, never a
go. A trigger needs no tab: its select reads `signal`, and a row that
was only assumed onto the main document drops that tab when it becomes the
trigger. A signal file's text may name the steps (`time ktime`, all perf's
words): that build runs them in order instead of `edit.then`. Turning the
last trigger off lands what waited as an ordinary change. The flag is
stored with the row (IndexedDB / `localStorage`).

A document has one go trigger, though. Several rows may be
triggers, but while an agent folder is attached and a disk `go` row is a
trigger that can fire (read granted; also after a refused state write took
the folder's write grant, and also a `go` picked by hand that the folder
kept), a serve trigger named `go` (the document's
`/srv/go`, say) is paused: it stays registered and stored, its row reads
`paused`, it holds no text, and a change to it builds nothing, so one save
of a go that both rows read (a serve path inside the folder) never builds
twice. A change the page reads from the paused file is noted instead ("The
serve's go changed at HH:MM:SS but is paused while the agent folder is
attached"), and so is a first read (a load, a re-add) that holds a request
not answered yet (one without an id included), so an agent writing through
the serve is not ignored in silence. A read again of the same text keeps
the first time. When the folder's go fires the same text within two
seconds (the one save both rows read), there is nothing to note. What the
page read from the paused go never runs, then or later: a later first
read of the same text is a baseline, so the agent writes a request again
once the folder goes (Pause and Resume can still let such a text through,
and and a deleted folder go keeps the serve go paused until the folder goes).
The serve go fires again once no disk go can: Stop, a reload
waiting for Re-allow when the folder's go waits for permission too, or
another document. No path removes it any more:
a restore, Re-allow and a folder picked by hand all keep it stored,
paused, and the restore's retry of a serve go refused with "try again"
does not give way to the go that pauses it.

### The result file

`Write to a file…` (`showSaveFilePicker`, Chromium) picks a file the page
may write. After every build and the steps after it, LiveEdit announces
one `kscope:loop` record and the watch writes it whole as
`kernelscope-loop@1` JSON (`logic.loopDoc`; the shape is in
[design/PAIR_LOOP_DESIGN.md](design/PAIR_LOOP_DESIGN.md) §3b); `createWritable` swaps the file in on
close, so a reader never sees half of it. A trigger that builds nothing
writes why (`built: false`, `why`). The handle is stored per document;
after a reload the browser asks again through the same `Re-allow`. Leaving
the document writes one last record (`why`: the page left it), so an agent
waiting on a trigger is answered. Every loop is written, a person's builds
too: an agent matches its own by a nonce in the trigger text (design/PAIR_LOOP_DESIGN.md §3b).

### Pair in a folder

`Pair in a folder…` under Agent (`showDirectoryPicker`, readwrite,
Chromium) is the one way to start, stop and resume work with a local agent
([PAIR_LOOP.md](PAIR_LOOP.md)). The folder it picks becomes a complete
project folder: everything needed to make the kernel again and everything
the agent works with. What one pick does depends on what the folder holds.

- **A folder with no `kscope-project.json`** (an empty one, say) gets this
  kernel's project, written by the same pass as "Save to a folder": every
  source tab as the editor holds it, each saved launch plan (the plan of
  the function on screen as `launch.toml`, which a go's `plan` names, and
  each other function's as `launch.<function>.toml`, or `.py` for a Python
  plan), the agent's guide (`kscope-guide.md`, the inline SASS reference,
  the request helper `kgo.py`, and an `AGENTS.md` and a `CLAUDE.md` when the folder has none: PAIR_LOOP.md
  "The agent's guide"), and last the manifest `kscope-project.json`. A file the folder already holds
  with other text asks first, as a save does: `Overwrite`, `Load the
  folder's` (the folder's text arrives as an edit) or `Cancel`. A source
  whose name is one of the pair's own files (`go`, `kscope-state.json`,
  `kscope-extra.json`, `kscope-project.json`, `kscope-workspace.json`,
  `kscope-history/`, `kscope-results/`, and the guide's files) refuses the pick. The folder is then the agent folder
  at once (below): `go` is created and becomes the trigger, the written
  sources are watched, each starting in sync with the text it was written
  with, and `kscope-state.json` and `kscope-extra.json` are written.
- **A folder with a `kscope-project.json`** opens the kernel it names,
  and the function it was made for, from whatever kernel or project is on
  screen, and pairs there. When this CUDA Explorer has no such kernel
  (another computer, another deployment, a deleted kernel), the page first
  makes it from the folder. A scratch kernel gets the manifest's build
  record (`launch_spec`) first and then `kernel_new` with the folder's
  sources and the manifest's arch, so its first build compiles under the
  record. A project is saved from the manifest's project document and the
  folder's files, the record is put under the build's name (the
  manifest's file, which the project and target decide), and the target
  builds once under it. Then each launch plan the
  manifest lists is saved, and whatever could not be made is named once
  the kernel is open. Where the folder's sources differ from the kernel's
  text in the store, the folder wins the way `Load the folder's` does: each
  file's first read lands its text as an edit, its own undo step, so
  Ctrl/⌘Z brings the store's text back. After a reload that holds back
  the person's edits the agent has not seen, a file whose folder text
  differs from the person's lands the person's text instead, and the
  folder's waits for the agent's go (`personText` in pairloop.js). A watch of one of the folder's
  files made before the pick joins the folder the same way, and leaves
  with it at Stop; a row a restore brought back takes the pick's handle.
  Nothing is written over.
- **A folder made by New › Agent workspace** (`kscope-workspace.json`)
  opens its workspace project as it always has.

The manifest (`kscope-project@1`) names the kernel (`kernel`, its working
name, and `file`, the catalog file the page opens), its `project` and
`target`, the `function` it was made for, the `gpu_type` its builds go to
and its `arch`, the sources (`main`,
`files` in tab order, and `tabs`, the tab each was written from), the
launch plans by function (`plans: {function: {file, format}}`), the build
record (`build`, as `launch_spec` stores it, and `nvcc_flags`, the flags
it resolves to) and `state` (`version`, the code's content id, and
`written`, when). The page writes it again whenever the pair starts, after
every build and at Stop, so it follows the kernel. The plan files are
written only when the folder is made: after that `launch.toml` is the
agent's file, and the page saves it only when a go names it.

`Stop` is one click. The person's typing that has not gone back to its
file yet is written first, the manifest is written once more, and then the
folder lets go: the rows it brought (its `go` and sources) leave,
and nothing in the folder is deleted. Typing that cannot go back (the
agent's newer change to that file waits for its `go`, the file changed on
disk, or the folder's permission is gone) asks first, naming the files:
`Stop anyway` stops and leaves that typing only in CUDA Explorer, and
`Cancel` keeps pairing. The question goes by itself once its cause is
gone. An agent change that waits for its `go` stays in the folder, since
no `go` asked for it. A later `Pair in a folder…` on the
same folder resumes, here or from any other kernel. The agent folder polls
every 50 ms (`PAIR_MS`), and once a second (`HIDDEN_MS`) while the page's
tab is hidden, because browsers run a hidden tab's timers no more often than
that (Chromium only once a minute after five minutes). A tab shown again
polls at once. Any other watch keeps the same hidden pace. A poll is one `getFile()` (a file's time and
size) of `go`; the folder's other watched files get theirs when `go`
changed, before it fires, when they have no first read yet, and every
250 ms in any case, so a change that waits for `go` still shows. A text is
read only when its time or size changed. A serve
source the agent saves just before its `go` lands first through the sync
batch ("The agent folder" below).

### The agent folder

The agent folder is the folder `Pair in a folder…` pairs (or, for an agent
workspace, the folder New › Agent workspace set up). The watch creates an
empty `go` there and makes it the trigger, and watches the files the
folder's manifest names, each on its tab. A
JSON `go` is a request: `pairloop.js` answers it in `kscope-state.json`,
`kscope-extra.json` and `kscope-history/`. While the folder is set, the person's typing in a
watched tab is written back to its file on the next poll, only while the
disk still holds what the page last read; a file changed meanwhile, or an
agent change waiting for `go`, is a conflict (an alert here, `conflicts` in
`kscope-extra.json` and the file in the state's `not_on_disk`), and the conflict rule above settles it when the change lands. A
file outside the folder stays read only. The handle is stored per document
and asks again through `Re-allow` after a reload; `Stop` lets the folder go, and
the rows it brought (its `go` and sources) go with it; another folder
replaces a row of the same name that reads another file (a serve `go` is
paused instead, "The trigger file"), and takes the tab of a row of another
name, which waits for a tab ("One editor model, one source row"). A restore
keeps the document's own serve rows instead: a file in the folder named
like one of them, or one the folder brought for a serve row's tab (a
one-file kernel's source of another name), is not watched (when the
restore reads the folder first, that file's row leaves once the serve
row registers, and so does a folder row it takes back from the stored
picked files). A folder file whose tab another restored row holds waits
for a tab instead of taking it.
So the folder's file never sits beside a serve source
on its tab, where a write-back would put the serve's text in it. A stored serve trigger is
matched by its name only: the folder's file of its name leaves and the
trigger takes that file's tab, and a folder file of another name keeps
its tab, so the trigger waits as a signal file.
Re-allow of the
restore's own folder (one it left waiting, or one whose state write was
refused while the restore read it), which completes that restore, keeps
the serve rows the same way, while any other Re-allow is a pick. A
folder the person picks during the restore is a new pick: its file
replaces the serve row, also when the serve row registers after it and
when it is the folder the restore had just read. A hand pick of a file
the list already holds as a picked file changes nothing, so a pick of the
folder's a.cu made while the restore's serve add is still at the serve
gives way to the serve row, as the restore's own row does. Picking the
file again once the serve row shows adds it.
While the folder's pair reads its state back after a pick, nothing the
watch reads lands, so the pair's first picture is the folder as the agent
left it. The folder is then read once, after the serve poll's next batch
(the read waits at most 2 s for a serve that does not answer), and the
watch reads none of its picked files before that read. So a serve
source the agent saved meanwhile lands before the folder's `go`, and a
serve `go` lands after that read. A restore of a document with a stored
folder (a reload, a switch back) keeps the same order: it registers the
document's serve sources before the folder and its serve triggers after
it. The texts of those serve sources wait as for a trigger until the
restore ends, also when the folder's `go` row was removed from the
picked files, because the folder brings its `go` back. A source with no
tab waits too, so the `go` lands it once the person maps the source,
and a newer text of the source replaces the one it held. The picked
files do not wait. When the page has not heard the serve's status yet,
or its last answer failed, a restore whose picked files hold a trigger
waits for an answer for at most 2 s. A status still unknown after that,
or unknown with no trigger among the picked files, makes the restore
read the folder first, and its serve triggers' texts then wait until
every serve source is registered. A pick made while a restore still
has serve rows to register reads its `go` once the restore ends, within
the same 2 s it waits for the serve.
Until a restore with a stored folder ends, a poll (the folder's timer,
Resume's) takes only the first read of a picked file, its baseline, and
no change, so a `go` changed meanwhile is never read without its pair.
With the stored folder granted, a picked trigger with no tab that holds
a pair request is not taken as a baseline then: its first read waits
for the restore's end, which can answer it. That read keeps the text
it found. Once the guard is off, it lands as the first read, after the
poll's sources: the pair answers it if one is there, and otherwise (the
folder was dropped, or turned out not granted) it is the baseline, so
a request saved since still builds. A blank text withdraws it and is
the baseline instead. A text signal written over it (no request, not
blank) withdraws it too, but lands as a change once the guard is off,
with the kept read as its baseline, so the signal builds and the kept
request does not run.
The restore reads the picked files once at its end, and only then do
its serve triggers' texts land (also when the stored folder is denied),
so a request in one runs after the sources saved before it. A file the
person picks while that read runs is read before they land too: the end read goes again as long as a pick added a row since its
last pass began. Any pick made while a poll reads is read as soon as
that poll ends, not on the next timer poll, because the poll under way
listed its rows before the pick. A pick waits only for a poll of its own
document: a poll of a document the page has left, whose read may never
end, is not waited for. A folder
the person picks or drops during the restore is the newer choice: the
restore stops waiting for the stored folder (its state read and its
permission answers) and for the permission answers of its picked files
and its result file, also those it asks after the pick. A picked file,
or the result file, whose answer has not come waits for it, or for
Re-allow. From then on the restore's hold lasts only while it still has
serve rows to register, which it counts before its first await, so a
pick at any point finds them, and a restore that waits on the browser
for ever never holds the newer folder's reads. A picked trigger that
changed (the folder's `go`, at a pick or any later poll) also
waits for one serve batch asked with `sync=1` (§2), which the serve
answers after a check of its watched files that began after the ask.
So a serve source the agent saved before its `go` lands first, even
when the serve's watch thread has not seen the save yet.
The folder's other files land before that wait, held for the `go`, so a
serve trigger that fires meanwhile lands them too. An answer that says `synced: false` (a busy serve, or no check
within its 1 s) is asked again after 100 ms. The wait ends with an answer that
checked, a failed ask, Pause (Resume reads the `go` again), a document
switch, or after 2 s, so a `go` never sits unfired. A serve that has not
answered since a failed ask or a wait that ran out is not waited for
until it answers again, so the 2 s never comes on top of another wait
that just ran out. A document with no serve source does not wait. A pick still takes the
folder as it stands: a plain-text `go` changed just before it, or during
this wait, is its baseline, while a JSON request not answered yet runs.
The controls are settings (`pair.agent`, `pair.allow`, `pair.mode`;
`pair.history` sizes the history ring), [SETTINGS.md](SETTINGS.md) "The agent".

### Pause

Pause stops everything the watch does until Resume: no disk text lands
and nothing builds. A rebuild queued before Pause (a save that landed
during a build) is held, not dropped. A file picked or added while paused
is registered (a serve watch is registered on the serve at once), but its
text is not applied. Resume catches up ONCE: picked files are read again,
a serve watch added while paused is asked again for its newest text, and
the serve's events since the pause land (only the newest text of each
watch). A first read that waited for Resume (a row a restore registered
while paused, or a serve trigger's text kept while a restore or a pair's
attach ran) is still a first read when Resume asks again and finds the
same text, so an unchanged trigger is its baseline and builds nothing. A
text that changed meanwhile, a change that was kept, and a watch the
person added while paused (also when a restore then adds the same path)
land as a change. The
picked files are read after one batch of those events (at
most 2 s), and no other poll (the folder's timer) reads them before
Resume's own read, so a serve source saved while paused lands before an agent
folder's `go`, and a folder picked while paused gets its first read
then. The edit loop's rule then decides the build, exactly as for one
save: one build, or one queued rebuild if a build is running, and the held
rebuild is consumed by it. Whatever voids a queued rebuild (Auto-build or
`watch.immediate` off, a build that already took the text) still voids it
while paused. The drain's hold is pure logic (`FileWatch.logic.drain`,
`paused`).

### Settings (`watch.*`, `settings.js`, Edit loop › File watch)

| id | type | default | meaning |
|---|---|---|---|
| `watch.immediate` | bool | true | with Auto-build on: build at once on save (true) or after the idle delay (false) |
| `watch.conflict` | select | `disk` | `disk` / `keep` as above |
| `watch.intervalMs` | number | 1000 | poll period per picked file (250..10000); serve watches push and ignore it, and an agent folder ([PAIR_LOOP.md](PAIR_LOOP.md)) polls every 50 ms |

### Reload and lost handles

Handles are stored in IndexedDB (`ks-filewatch`, store `handles`), keyed by
the mount path plus the artifact name (two CUDA Explorer mounts on one
origin never share handles), with the tab each maps to. On load the module reads
them and calls `queryPermission`. `granted`: the watch resumes. `prompt`:
the button turns amber and the popover shows `Re-allow`; one click calls
`requestPermission` on each. `denied` or a missing handle: the entry is
dropped. A stored agent folder that holds neither manifest
(`kscope-project.json` or `kscope-workspace.json`), such as one paired
before Pair in a folder wrote manifests, names no files to watch, so it is
not attached. Once the page may read it (at load, or after `Re-allow`), it
is forgotten with the rows it brought, and the popover says, that one
time, `Agent folder not attached: pair <folder>/ again with Pair in a
folder…`. Pairing it again writes its manifest, as for any folder without
one ("Pair in a folder" above). A stored folder the page cannot read at
all (moved, renamed, or on a drive that is not there) is not known to lack
its manifests, so it is only left unattached for that load, with the note
`Agent folder not attached: <folder>/ cannot be read; pick it again with
Pair in a folder… if it moved`, and the next load tries it again. Each row comes back on the tab it was
stored with. A row stored with no tab (a trigger whose bolt was turned off, such as the agent
folder's `go`) is never assumed onto the document's only tab, where its
text would land, and asks for a tab instead. A tab that now has the
row's exact name still takes it.

The browser answers each `queryPermission` asynchronously, and the user
may switch documents meanwhile. Every await of the restore (the IndexedDB
read, each `queryPermission`, the status probe, each serve add) re-checks
the document: whatever was read for the document the user left is
dropped, never listed under, saved for, or applied to the new one. The
picker does the same. Until a document's stored lists are in memory,
nothing writes them: a save before then (a pick, a remove) would erase the
rows not loaded yet. When the restore ends it saves once, so a file picked
or added while it ran is kept.

### Serve watches in the same UI

A serve watch is an entry whose source is `serve` and whose id is the
registry id. The UI long-polls `GET /api/watch` while it has any. An event
with `text` goes through the same apply path as a browser change. The
registry is per-serve memory, so the UI re-posts its serve watches on
load (from `localStorage`, keyed by artifact file). A re-add the serve
refuses (it restarted without `--watch-root`) says so in the popover and
retries every 3 s, never in a tight loop. A stored row that the serve
refuses during the restore for a passing reason (its error ends with
"try again", such as a transient open error) is added again after the
restore ends: 1 s later, then 2 s, 4 s and so on, at most 30 s apart,
until it registers or the serve refuses it for a lasting reason. It stays in the stored list meanwhile. A retry gives way to any
file watched from disk: its add stands only while the row is still
unregistered and no watched disk file (picked by hand, or brought by an
agent folder, the document's restored folder included) has its name or
its tab, checked before the add and again when the serve answers. So a
row the person adds, or adds and removes, while a retry's add waits
stays as they left it, and a retry never writes the serve's text over a
folder's own copy of the file. When the document's restored folder
brought a watched file of the row's name or on the row's tab, that file
stays watched instead of the serve row, and the row stays stored for the
next load. A stored serve go is the exception while an agent
folder is attached: its retry does not give way to a disk go that pauses
it, because the two are kept, the serve go paused ("The trigger file").
With no folder, it gives way to a go picked by hand like any file. Once the path registers, the warning about its refusal goes, if
it is still the last warning and names that path. A row refused for a lasting
reason stays stored too, and the next load tries it again. A `/api/status` probe that
failed is not kept: the next document's restore asks again (through
`Panes.refreshStatus`, because the panes keep a failed answer too), so
once the serve answers, a switch back registers the stored watches
without a reload. A restore asks again once, for at most 2 s, so a
status fetch that hangs counts as a failed answer and never holds it.

A serve trigger's change waits for one more batch, asked with `sync=1`.
A pass checks its files one after another, so when the agent
saves a serve-watched source and then the serve-watched `go`, and both
saves fall between the pass's check of the source and its check of `go`,
the pass reports the `go` alone. The page keeps the trigger's text and
asks again at once with `sync=1`. That pass starts after the ask, so after
the `go`'s save, and sees the source, which lands first, and then the
trigger fires. The trigger also waits through an answer that says
`synced: false`, and the page asks again. A newer save of the trigger in
that answer replaces the kept text and waits in turn, so two saves fire
once, and it keeps the first change's 2 s limit below, so a `go` saved
again and again on a serve whose answers never check still lands. Pause holds the kept text like any other, and Resume asks for the
newest. A re-add while the change waits (a serve restart's, or the
person's add of the same path) keeps the text it reads in the same wait,
as a change, with the same 2 s limit below. A re-add that cannot read the
file (the serve already watches it, so it answers with no text) keeps the
change it would have replaced, since that change's event was spent; this
holds for Resume's re-add of a change kept before the Pause too, which
then lands with the next reply after Resume. A re-add that reads the file
while paused (the person's, or the reply to Resume's re-add when a second
Pause comes first) keeps such a change aside with the newer text it read,
so a later Resume whose re-add cannot read still fires it, with that text. An answer that did not check
is asked again after 100 ms, in this wait and in an agent folder's `go`
wait (§4 "The agent folder"), so a serve whose watch thread died, which
answers `synced: false` at once, is asked at most ten times a second. A
document switch or the row's removal drops it with its row, and
the switch's last result record answers an agent that waits. When no
answer that checked has come 2 s after the trigger's change (a failed or
hung ask, a dead serve), the trigger lands as it would have without the
wait, so a `go` never sits unfired. If a pick of the agent folder holds
the watch's texts then, it waits no longer for a check and lands with the
poll's next reply after the folder's read, as any kept text does. A
document with no serve source fires the trigger with its batch, as before. A trigger's change that
a hold already keeps (Resume's catch-up, a pick's or a restore's read of
the folder) lands as before, with the next reply after the hold ends.

A document switch releases the old document's serve watches: a hidden
watch would keep its file polled and hold one of the serve's 64 slots, so
a page that visited many documents could not add another. The list stays
stored, and a return registers the watches again through the same
restore. Registry mutations (add, remove) run one at a time, in the order
asked: a switch's removes reach the serve before the next add, so a quick
switch back can never lose a watch to a late remove (the registry shares
one watch per path), and an add that lands after its document or its row
is gone is removed again at once. A closed page cannot release its
watches; they stay until the serve restarts or a page removes them.

## 5. Syncing the pair's source files


`POST /api/watch` with `action: "sync"` and a registered `id` reads that file under the watch's root rules.
With `expected` and `text`, it replaces the file only if the exact expected text still holds at the last read
before the swap. A changed file refuses with HTTP 409. Pair write-back uses this for serve-watched files before
publishing its state, and to restore the person's code after a refused JSON request. Plain watched files and
text triggers keep the conflict setting described above.
