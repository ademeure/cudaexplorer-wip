# Project write-back: how a source-pane edit reaches the project document

The project document is the source of truth for a project target. When the
Source pane recompiles a project target, it posts the full file set to
`/api/project_build` as `files`. The server writes those files into the
document first, then builds from the document. The document is never
clobbered: the server judges every posted file before it writes.

## The three contents

For each posted file the server looks at three contents:

| Name | What it is |
|---|---|
| posted | the text the pane sent |
| doc | the text the document holds now |
| base | the text the pane edited from |

The rules:

| Case | Result |
|---|---|
| posted == doc | nothing to write |
| posted == base | skip: the pane did not edit this file and the doc is newer |
| doc == base | write: a real edit, the doc did not move |
| all three differ | conflict: the build is refused, the doc keeps its text |
| the doc lacks the file | skip when the posted text is the base, else conflict: a build never brings back a deleted file |
| no base is known | write only when the target is up to date, else conflict |

## Who knows the base

The pane knows its base. It sends `base_sha256`, a map of `relpath` to the
sha256 of the text it edited from. That text is one of:

- the artifact text the pane loaded (the source document's `base` in
  `webui/liveedit.js`);
- the bytes of the pane's own last write-back (its `documentBase`);
- the document text the user loaded with "take document".

The server uses the pane's hash for every file the map names. For a file
the map does not name, the server uses the newest record the target's
project-index row holds of that file:

1. `written_sha256`: the bytes this caller's own base-less write-backs to
   this target put in the document since its last build stamp
   (`written_by` names the caller's principal, `cfg.actor`: an agent
   token's, a gateway-signed user's, or `human:local` for every tokenless
   loopback caller; another principal's write-back is not a base you
   edited from; `written_ns` keeps the newer save's record when two
   servers record out of order). A post that names its own base (the web
   pane) is not recorded, and clears the file's record;
2. `pending_build.file_sha256`: the phase-A record of a build in flight;
3. `file_sha256`: the last successful build's content.

A build stamp replaces the row, which drops `written_sha256`: from then
on the stamp is the base. A phase-A record keeps it, so a lost upgrade
leaves the document and the base agreeing.

## Why a refused build moves the base

The write-back moves the document before the compile runs. If the base
moved only when a build succeeded, then after a refused build:

- doc = the broken text (the write-back put it there);
- base = the last good build;
- posted = the fix.

Three different contents: every fix would be refused as a conflict, and
posting the last good text would be skipped (posted == base), so the build
would compile the broken document again. An MCP client cannot hash its text,
so it could not recover at all.

So the write-back records what it wrote (`written_sha256`), refused build or
not. The document and the base agree after every build for the caller who
posted: posting the last good text restores it, and any other edit is a
clean write. A save by another writer (`project_save`), or another
caller's post, moves no base of yours, so an edit over it still conflicts.

Builds of two targets of one project run on two lanes, so the save pins the
document's `updated_ns` that the judging read. When another writer saved in
between, the server reads the document again and judges again, so an edit the
other build also touched now conflicts. After a few such retries it refuses
the build and writes nothing.

## Every reply names the document's hashes

`project_build` (ok, refused, or conflict), `project_load`, `project_save`
and `project_entries` carry `file_sha256`, the document's `{relpath:
sha256}`. A client that loaded the document's text can pass that file's
hash as `base_sha256` and continue its loop, or restore a file, with only
what the replies gave it.

## When the pane's base moves

- A build reply carries `write_back: {wrote, skipped}`. Every posted file
  that was not skipped is now in the document. The pane sets `documentBase` for
  those files to the bytes it posted. A failed build does the same: the doc
  took the bytes before the compile ran.
- A conflict reply carries no `write_back`. Nothing moves.
- "merge & rebuild", "keep mine", and "take document" set `documentBase` to the
  text the document holds after the action.
- `documentBase` is keyed like the editor models. It follows them across kernel
  switches and the post-build rename. It is dropped when a model is filled
  again from artifact text (a new model, a clean-file sync, a reload).

## The base is the pane's claim

The server does not verify that the pane really loaded the text it names.
A caller that can post `files` can also save the document directly, so this
is not a new trust boundary. The pane keeps its claim honest by these rules:

- A request keys its base by the document it was dispatched for. A reply
  that lands after a kernel switch adopts under that document, never the
  one on screen.
- A conflict offer belongs to the document it was computed for. A switch
  during its load makes no offer. A click after a switch does nothing but
  say so.
- Merge and keep-mine change the pane (model text, bases) only after the
  guarded save succeeds. A refused save recomputes the offer.
- A project-only file keeps its own model key in single-file mode, so its
  offer never reads or writes the main file.

## When a conflict is real

Two panes edit the same file, or the Project pane saves the file while the
Source pane holds an older base. The refusal names the files and offers
one-click actions under the status line:

- **merge & rebuild** when the two edits touch different lines (a
  line-based three-way merge; it never guesses through an overlap);
- **keep mine** to overwrite the document's newer text with the pane's;
- **take document** to load the document's text into the pane (undo keeps
  the pane's text).

Only one action row is shown at a time. A new outcome on the status line
retires the previous offer.

## Wire shape

Request (`/api/project_build`):

```json
{"id": "llmc", "target": "gelu",
 "files": {"llmc/gelu.cuh": "..."},
 "base_sha256": {"llmc/gelu.cuh": "<sha256 hex of the base text>"}}
```

A malformed `base_sha256` is a 400. A conflict reply:

```json
{"ok": false, "stage": "conflict", "conflicts": ["llmc/gelu.cuh"],
 "base_of": {"llmc/gelu.cuh": "pane"},
 "file_sha256": {"llmc/gelu.cuh": "<sha256 hex of the document's text>"}}
```

`base_of` says which base judged each refused file: `pane` (the posted
hash), `index` (the target's project-index record), or `none` (no base was
known).
