# KernelScope's item store (design of record, 2026-10-24)

KernelScope keeps every retained fact in one of three places, and in no other:

1. **Items.** An item is an immutable metadata row in the authoritative `D/store.sqlite` database. Its optional
   payload files live in `D/items/<kind>/<id>@<nonce>/`. Metadata-only items have no payload directory and no
   persistent `item.json`. Payload files and their directories become durable before the row is committed.
2. **Heads.** A head is a small mutable JSON document in the same SQLite database, owned by one kernel. A
   transaction can validate item references and replace several heads atomically. SQLite uses WAL and NORMAL
   synchronization for ordinary writes. Deletion uses FULL and an erase queue for retired filesystem paths.
3. **The kernel's own files.** `D/<name>.json` (its current artifact), `D/<name>.fast.json` (its phase-A artifact)
   and the work directory `W/<name>/` (sources, plans, drafts, launch spec, patch stack, memos, build scratch).
   They belong to that one kernel. Projects keep `D/projects/<pid>.*` the same way, owned by the project.

Everything else under D and W is **derived** (re-rendered from the three above, and deletable at any time) or
**scratch**. That is the whole design. It replaces the subject-graph store (`graph.sqlite`, its blobs, oplog,
projections and backfill), and it is why deleting a kernel, expiring a run and thinning old versions
each become "remove these items and heads, then re-render the derived views".

This document is the contract the store's code keeps. The core API is
`studio/kernelscope/src/lineinfo_split/items/` (section 4).

## 1. Rules

1. **One owner per fact.** `D/store.sqlite` owns item metadata, kernel claims and head documents.
   Every payload file belongs to one immutable publication. Authored artifacts, kernel work and
   project files keep their ordinary paths. A catalog is never an authority.
2. **Items are immutable.** A publication has a fresh nonce. Metadata-only publications create
   no directory. Optional payload files become durable before the metadata row is committed.
   A later attachment is a child item; it does not modify the parent's publication.
3. **Derived views are pure.** Catalogs depend only on current authoritative rows and ordinary
   owned files. They contain no unique fact and are omitted from packs and snapshots.
4. **Readers keep the public shapes.** Item documents and head JSON shapes remain public APIs.
   Carried IDs and URLs remain valid. Readers query rows for their selected kernel; whole
   catalogs are rendered only at the page transport boundary.
5. **History is user data.** Versions, events and runs are ordinary immutable records. There is
   no custom durability journal, recovery window, head predecessor mirror or catalog oplog.
   SQLite owns transaction recovery through its native WAL.
6. **Removal includes owned data.** A FULL transaction removes the selected rows and descendants,
   removes dependent comparisons when requested, and queues exact payload or authored roots.
   Erasure follows outside the transaction. Retried work cannot erase a recreated path.
7. **A head never falls back.** An unavailable referenced item produces a named refusal.
   Readers do not substitute the newest surviving version.
8. **Retention is policy.** Rules select ordinary items and remove their exact captured nonces.
   The final reference judgment and removal share a metadata transaction. Personal expiry
   stops its whole backend tree before offline removal of its data and work roots.
9. **Old stores need the offline bridge.** The current stamp is `kscope-items@2`. An old layout,
   an unknown database schema or a missing authoritative database refuses. Payload directory
   scans never rebuild or replace authority. The installer carries the stopped old pair into
   an unpublished fresh pair before its existing switch journal promotes it.

## 2. Layout

```text
D/format.json                         {"layout":"kscope-items@2"}
D/store.sqlite                        authoritative item metadata, heads and kernel claims
D/store.sqlite-wal, -shm               SQLite's native transaction files
D/items/<kind>/<id>@<nonce>/<file>     optional immutable payloads; no item.json
D/items/.stage/<kernel>/...            unpublished payloads owned by one kernel
D/heads/.kernel-locks/...              stable family and writer locks, never head documents
D/<kernel>.json, <kernel>.fast.json    current authored artifacts
D/projects/<project>.*                authored project documents
W/<kernel>/...                        sources, plans, drafts, launches and owned tool products
```

A first start writes `format.json` last, once the new database is durable. So a database with no
`format.json` beside it that holds no rows can only be a killed first start's own, and the next start
deletes and remakes it. A database that holds any row without that stamp is refused, and needs the
offline carry-over.

No user runs an initialize step. The first writer of a data directory without the stamp lays a fresh
store there, as a serve's start does (`items/__init__.py:_writable`). It lays the directory itself but
never a missing parent, and an old store (`store/`, `items/`, or `heads/` with more than its
`.kernel-locks`) still refuses. A reader never writes (`items/__init__.py:_readable`): a directory no
store was made in, such as a plan's own directory that `kbox bench` reads, answers as an empty store
and gains no file. A reader that finds an old store or an unstamped database waits for a first start
in progress, and refuses when the stamp is still missing. A writer whose data directory has lost its parent,
such as a personal home that expiry removed, refuses `store_gone` rather than lay that parent again.

The stable store admission lock lives beside D and is named by
`items.family.store_lock_path`. Restore keeps that inode while it replaces a data tree.
Every family lease also holds this gate shared. Store restore takes it exclusively, so
neither an existing request nor creation of a previously unseen family can cross restore.
A personal backend's parent-side lock stays inside its own person home.

The canonical tables are small and direct:

| Table | Authority |
|---|---|
| `pubs` | `(kind,iid)` uniquely selects `name`, resolved kernel owner, owner reference, publication time, JSON document and logical byte charge. `name` is unique per kind. |
| `heads` | `(kernel,name)` uniquely selects its JSON document and generation. |
| `kernels` | One explicit liveness fact per claimed kernel; its lifetime identity is an owned head. |
| `store_state` | Store identity, current generation, erasure generation and maintained logical byte total. |
| `erase_queue` | Exact source and private retirement path, device and inode, until erasure and directory durability finish. |

Native indexes cover item kind, kernel, owner and publication order. A missing or corrupt
index can be repaired by SQLite maintenance; a missing authority cannot be inferred from
payload files. A read that needs a query index declares it in `_SCHEMA` (below), because the
reconcile drops any index the code does not declare. Indexes never become a second metadata
projection, producer-stamped mirror or per-request directory scan. Run-list reads use them
without schema writes; a bounded plain-run lookup shares the latest-kind read snapshot.

The schema has a numbered base version and a reconciled rest, both in `items/database.py`. The
five tables above are the base. `_BASE_V1` holds them as version 1 laid them and never changes,
and each later version is a numbered step in `_STEPS` with its stamp in `_STAMPS`. A new store
lays version 1 and runs every step, so it equals an upgraded one by construction.
`PRAGMA user_version` records the version. Version 1 keeps the hash stamp that the store carried
before it had numbered versions, so the code from before still opens it, and version n >= 2
stamps n. Every connection refuses a store at another version with `store_schema`: an older one
until a serve's start upgrades it, and a newer or unknown one always, because older code must
never open a newer store. A step runs only at a serve's start (`items.prepare`), so the first
one needs a deploy that can roll an upgraded store back. An update of a self-hosted install
that adds one is taken by hand, after a backup of the data folder. A serve's start adds missing
indexes first, under the store's gate shared, so a CLI's run beside it does not stop it. Any other
upgrade holds the gate exclusively, so no request in flight reads or writes the store across the
change. If another request still holds the gate after a short wait (`family.EXCLUSIVE_WAIT_S`),
the start refuses with `store_busy`. An idle serve holds no gate between requests, so a second
serve with older code on the same store would refuse each of its later requests with
`store_schema` after the upgrade. A data directory has one serve.

Everything else is declared in `_SCHEMA`: the indexes, the triggers, and the derived tables the
triggers keep (`kind_counts`, `job_keys`, `comparison_refs`). A serve's start compares them with
the store's `sqlite_master` by name and SQL text. When they match it writes nothing and takes no
lock. Otherwise it reconciles them under that gate and the layout lock: it drops what the code no
longer declares, lays what is missing and replaces what changed. When any trigger or derived
table differs, it lays all of them again and refills the derived tables (`_REFILL`, one refill
per derived table) and `store_state`'s byte total from the base tables, because a changed trigger
may have kept its table differently. A CLI write (`items.ensure_layout`) only adds the indexes its
code declares and the store lacks, because a running serve's queries cannot mind an index they
do not name, while dropping or replacing an index, or changing a trigger, could break a live
serve. A library writer and a read-only process change no schema, so a store that only they open
keeps the schema of its last serve or CLI writer. So adding, changing or dropping an index, a
trigger or a derived table needs no version and no release step, and a rollback to code that
reconciles lays the older schema again at its start. A store gets a new trigger or derived table
only at a serve's start, though: a CLI on a store that lacks its code's triggers or derived
tables, or has different ones, refuses with `store_schema`, which tells it to start a serve.
Dropping or renaming an index is safe only once no older serve that still uses the store names
it in an `INDEXED BY` clause, because that serve's query fails once the index is gone.

Python's existing NaN and signed infinity metric values remain in the original document
text through storage and JSON transport. Startup checks the actual SQLite runtime for JSON5
scalar and validation-flag support before any store mutation. Selectors use JSON5 validation
when needed. They never reserialize a whole document through SQLite JSON functions, because
those functions normalize NaN to SQL null. Control timestamps and sizes remain finite typed
integers. See [SQLite's JSON5 contract](https://www.sqlite.org/json1.html#json5).

## 3. Item publication and durability

The JSON transport document retains this shape:

```json
{"schema":"kscope-item@1","kind":"run","id":"rn_example","kernel":"gemm",
 "owner":null,"created_ns":1,"published_ns":2,"files":{"result.h5":8192},
 "meta":{}}
```

An owned child may have a null direct kernel in its JSON. Its SQL row records the root
kernel resolved through its existing owner. Owner insertion and deletion share the same
native write transaction, so publication either finds a live owner or refuses `owner_gone`.
A replacement cannot make a cycle by naming a child that its own removal would delete.

`items.stage` retains the family's lease from preparation through publication or discard.
`Stage.add` accepts bytes or a regular-file path and streams path sources.
Payloads must be plain owned regular files. Sources are copied; staging has no carry-only
hardlink branch. Publication names stay unique, including after deletion and ID reuse.

Preparation creates optional payload directories outside the metadata transaction. One
bounded parallel wave fsyncs the files and their directories together, because nothing names
them until the row commits after the wave, so a crash before it leaves at most an unpublished
orphan. A failed sync publishes no row. The short SQL transaction then checks the claim,
owner, exact replacement and final guard, and inserts the immutable document. A bulk
publication prepares all payloads first and inserts owner-first rows atomically.

A payload file may be stored gzip-encoded under its ordinary name. What the item holds is the
decoded bytes, so a reader goes through `items.read_payload`, `items.payload_stream` or
`items.payload_exceeds`, which tell the encodings apart by the gzip magic `1f 8b` that no JSON
text starts with. Any hash an item records, such as a version's `meta.hashes.artifact_sha256`, is
of the decoded bytes. The decoded length of a gzip-encoded file is measured by decoding it
(`payload_exceeds` stops just past its limit). The length its gzip trailer names
(`payload_claimed_size`) is the file's own claim, which a file from someone else's pack can make
up, so it may label a size or refuse early but never admits work under a limit or sets a
`Content-Length`. No reader decodes past `items.DECODED_MAX` (1 GiB, a pack's own cap), which
it refuses as a damaged file, so a file from someone else's pack that decodes 1000 to 1 costs no
more than a plain file could. A hosted saved copy (`studio/cloud/persist.py`) judges an item
deleted only when no live item has its kind, id and publication time, so an item a newer serve
moved to a new publication name is no delete. A `/data` request for such a file gets it as
stored with `Content-Encoding: gzip` when it accepts gzip. Otherwise it gets the decoded bytes
with a measured `Content-Length` for bodies up to 16 MiB or for HTTP/1.0. Larger HTTP/1.1
replies use chunks. Before sending a measured length or the final chunk, the handler checks
that decoding consumed the original file size, including every gzip member.
`X-JSON-Bytes` carries the measured length or else
the claim, which the page uses only to refuse a load early.

A version's `artifact.json` is written gzip-encoded this way (`items.gzip_bytes` or
`items.gzip_writer`: level 1, no time or name in the header), or plain when it is past
`items.DECODED_MAX`. Its `meta.hashes.artifact_sha256` stays the sha256 of the decoded bytes, so
its id, its references and every proof are unchanged.

A payload may be re-encoded into a new publication when its decoded bytes are unchanged
(`items.reencode`). This is the one way an item's publication changes without a new row. The new
publication is written beside the old one with no family lock held: the encoded files, copies
(never links) of the others, a check that each encoded file decodes to the bytes it was read
from, and a durability barrier. Then the kernel's family is taken exclusively, without waiting,
for one FULL transaction that checks the row still names the old publication and swaps its
publication name, its `files` sizes and its byte charge. The id, owner, times, meta and owned
children stay, which a replacing publication would not keep, and the store's logical total
drops at once by the bytes saved. An empty file is never encoded, so a version's repair still
finds it empty, and neither is a file past `items.DECODED_MAX`, which every reader would refuse
encoded. A file whose size is not the one its row records refuses the re-encode, so damage stays
visible. The same transaction queues the old directory for erasure under the item's
kernel as kept (`reusable` 2 in `erase_queue`), because a reader may have resolved it a moment
earlier and a served file's unlink resets its response. The serve's drains leave a kept row.
The item's removal releases it in the same transaction (`_delete_rows`), so a kernel delete,
retention or a replacing publication erases the old directory with the item and cuts its open
responses. Otherwise the next serve start's `sweep_orphans` erases it, so the disk space comes
back then. A hosted saved copy (`studio/cloud/persist.py`) keeps an entry of the old name while
its item keeps that id and publication time, so a sync never reads the move as a delete. A busy
family, which is also checked before the encode so that a kernel a long build holds costs no
encode on every tick, or a failed check refuses and leaves nothing behind.

The serve's maintenance tick re-encodes the version artifacts stored plain before this encoding,
about a second of work per tick (`versions.ArtifactGzip`). It walks the version rows by rowid
once per serve start, reading two bytes of each artifact (14,000 in 0.09 s warm), so once the
walk is done a tick costs a query or two. A row added later gets a higher rowid while the last
row walked stays. When that row goes, SQLite may give its rowid to a new row, such as one an
import lays, so the walk starts again from the first row. A version whose re-encode raised is
tried again on the next ticks, and one that fails three times keeps its plain artifact until
the next start. A busy kernel costs no try.

SQLite uses WAL and NORMAL synchronization for ordinary writes. A power failure may lose
recent metadata transactions; a surviving row can never point at payloads that were waiting
for their first durability barrier. `items.flush` makes preceding metadata commits durable
through a FULL transaction and a native TRUNCATE checkpoint. An active metadata reader
that prevents the barrier causes a named `store_busy` refusal. Shutdown and offline
promotion use this barrier. There is no filesystem-wide syncfs in the live store.

Deletion uses FULL. The one exception is a history cap's trim of metadata-only rows (the oldest
events past the experiment tree's cap, which every op that records one pays on its reply path).
It commits as a publication does, with no erasure barrier, because it retires no file and
nothing a person asked to erase, and a power loss that undoes it leaves one more row for the
next trim. A trim whose selection owns files refuses and removes nothing. Before this, the
trim's FULL commit and checkpoint also happened to make every earlier NORMAL publication durable
before the reply of each op at the cap; now a workspace at the cap is as durable as one below
it, so a power loss can roll back the newest commits there too, an acknowledged version
included. Whether publications should commit FULL is an open store-policy question.

A FULL removal's transaction records exact erase paths before changing filesystem names.
Cleanup renames the selected inode to a private retirement name, removes it, and syncs the
surviving parent before forgetting the queue entry in another FULL transaction.
Recovery repeats the absent-name directory barrier too. A stale drainer deletes only its
exact queue ID and retirement name. Native WAL checkpointing retires deleted metadata.
A removal or a cleared head answers as done once its FULL commit lands. Its TRUNCATE
checkpoint, which retires the deleted bytes from the WAL file, never waits for a reader,
in a request or in the maintenance tick, because a checkpoint that waits holds the write
lock and stalls every writer meanwhile. While an older read snapshot holds those bytes,
the checkpoint stays pending, `items.database.try_flush` logs that, and the maintenance
tick or the next start retries it.

A normal startup calls `items.prepare` before it serves path-based artifacts. This finishes
queued retirements before a recreated claim can expose an old authored root. Explicit
startup maintenance may sweep orphan payloads from interrupted unpublished transactions;
ordinary reads never walk the store to rediscover rows.

An already accepted file response may finish. Its old inode becomes unreachable on close,
and the response has an absolute lifetime of at most 30 seconds after deletion is acknowledged.
There is no additional grace period after close and no reliance on an inactivity timeout.
Surviving shared hardlinks remain owned by their live publications. The serve's existing
10-second maintenance tick observes its fixed store's authoritative erasure generation,
clears retired process bodies once and retries the durable erase queue. Failed removal
certification does not repeatedly invalidate unchanged caches. There is no independent
cache observer, private-root registry or persisted usage record. A live payload stage
keeps its native admission; maintenance defers its retirement without reporting it as
an erasure failure. Explicit removals stay strict about their filesystem paths.

## 4. The core API (`lineinfo_split/items/`)

| Surface | Contract |
|---|---|
| `ensure_layout`, `prepare` | Initialize a fresh authority or open a current store; prepare also completes queued erasure. |
| `publish`, `stage`, `publish_many` | Preserve item JSON shapes; payloads precede row commit; owner-first bulk rows are atomic. |
| `get`, `list_items`, `list_located` | Decode authoritative rows. Located results remain `(document,directory)` and may name an absent directory for a metadata-only item. |
| `publication_name`, `path`, `ref`, `resolve` | Resolve selected publication identity and declared payload files. Exact old nonce paths refuse after replacement. Existing `items/kind/id/file` URLs remain valid. |
| `remove` | Select exact nonces, close owner edges and optionally comparison references, and durably erase. |
| `read_payload`, `decode_payload`, `payload_stream`, `payload_exceeds`, `payload_claimed_size` | Read a payload file's decoded bytes whichever way it is stored, measure its decoded length against a limit, or read the length a gzip-encoded file claims (section 3). |
| `gzip_bytes`, `gzip_writer`, `payload_gzipped` | Write a payload file gzip-encoded, or tell whether one is (section 3). |
| `reencode` | Store an item's named files gzip-encoded in a new publication whose decoded bytes are unchanged, keeping its row's identity and children (section 3). |
| `items.held` | Explicit native FULL metadata transaction for a final grouped decision. Prepare files before entering. |
| `logical_size`, `logical_total` | UTF-8 JSON metadata plus declared payload lengths; total also includes head JSON bytes and is maintained in one scalar row. |
| `export_metadata`, `import_metadata` | Versioned JSON transport; no raw SQLite crosses pack, browser or mirror boundaries. |
| `flush` | Certify native metadata for shutdown or an offline switch; payloads are already durable. |
| `retire_kernels` | Remove claims, heads and owned item rows and queue exact authored paths together. |
| `erase_workspace` | Offline whole-root adapter, called only after the supervisor stops the complete process tree. |

`kscope-store@1` transport holds kernel names, item entries with their original publication
names and documents, and head entries with kernel, name and document. Import validates
names, paths, ownership and file lengths, preserves publication names and IDs, and refuses
a nonempty destination. Call `prepare` before laying payload files. Import can stream from
an explicit payload root or validate files already laid in the destination. Payloads are
flushed before one row/head transaction and the final SQLite barrier.

Test fixtures use the same authority as the app. Initialize an empty root with
`items.prepare`, claim each kernel explicitly, and publish its owned documents through
`items.publish` or the producer that owns their shape. Use `catalog_heads.put_picker_row`
for picker facts. Writing `index.json`, `vindex.json` or `tindex.json` creates a standalone
export, so it cannot establish live store state. Read those shapes through `items.views`.
Tests for idle cleanup exercise the fixed serve's maintenance tick; process row encodings
are the cache to inspect, rather than the removed whole-catalog projections. Generated
products count through the owning kernel's files, without a separate views-size record.

## 5. Heads and request lifetime

A head is a mutable JSON row owned by a claimed kernel. `read` and `read_snapshots` return
owned decoded documents. `update` and `updates` serialize per-kernel preparation with the
same writer lock used by other kernel writers. JSON encoding happens before the final SQL
transaction. Grouped head changes and final reference checks share that transaction; failure
rolls back the group through SQLite rather than restoring predecessor files.

`claim` explicitly creates a kernel. `alive` checks its liveness fact. Ordinary writers never
create a missing claim implicitly. Request dispatch holds every named family for its whole
lifetime. `heads.carried` takes helper leases when work is scheduled, so a delayed helper
keeps admission continuously until its final write. `family.exclusive` refuses busy families,
including helpers lent by a current exclusive creator. `restore_exclusive` excludes all
families through the stable parent gate and supports nesting by its existing exclusive owner.

Final version-reference checks refuse `version_gone`; bookmark checks refuse `thinned`.
Each new claim inserts a reserved `lifetime` head containing a fresh UUID in the same
transaction. Claiming an already-live kernel does not change it or add a write. Only
retiring the kernel removes this identity; application head updates cannot edit it.
Whole-store snapshots and restores preserve it. Older metadata without this head has
one stable legacy lifetime, which restore preserves. Portable packs omit the head so
their imported kernels receive destination identities.

A delete-only saved copy compares these identities, so deleting and recreating one
name erases its saved predecessor without saving the replacement. Item caps and
publication replacement do not change the lifetime. Inverse reference decisions query
the same authoritative heads and item rows inside the final transaction.

| Head | Contents |
|---|---|
| `lifetime` | Reserved identity of this claim; only a new claim creates it. |
| `current` | Current version ID. |
| `aliases` | Named versions and reference configuration. |
| `positions` | Undo and bookmark positions by actor. |
| `actors` | Per-actor heads and checkouts. |
| `picker` | Kernel catalog row. |
| `meta` | Tags and archived state. |
| `run_jobs` | Pending and recent run records. |

## 6. Shared records and kernel deletion

A kernel delete holds its complete family exclusively and stops its private workers and
remote producers. A request holds its families shared from its admission, so the delete first
cancels the serve's requests that hold the family and have not started (queued for a lane, a
capacity slot or a spawn, or admitted with their job not yet sent), under the lanes lock. It then
waits up to `kernel_delete.py:FAMILY_WAIT_S` (30 s) for the family's work that began to end, and
past that it refuses `kernel_busy` in one sentence. A request that had started is never
cancelled. The delete cancels only while the serve sees none of that started work (a run that
began, or a run whose result is still to come), checking again on each try, so a delete that
refuses behind it leaves the waiting requests alone. A holder the serve cannot see, such as
another process on the same store, can still make the delete refuse after it cancelled them.
It removes the family's settings overrides, tutorial offering and shared
ledger entries before its FULL removal transaction. A cleanup failure returns a named
refusal while the claim remains available for retry. Ordinary filesystem erasure and
rendering never hold the global pending-run writer pass lock.

The native transaction removes every selected claim, head and owned item row and records
its exact payload, artifact, work, draft, prior and tool-scratch paths. Comparison references
close over removed inputs. Cleanup erases those queued roots, finishes their directory
barriers, and clears process caches. Other kernels' rows and owned files remain intact.
Deletion with an expected fingerprint refuses if the subject changed after its preview.
The offline personal supervisor instead stops the whole backend tree and erases its complete
person home, including its private cache and tool roots.

The native `store_state.retirement_generation` counts explicit item and kernel removals.
Project removal advances it before unlink and again after removal, so calls admitted during
the unlink window cannot publish a lasting response. MCP pages bind this counter and the store
identity before reading inputs, then check them with one bounded query before publication and
lookup. This catches a subject created and removed between checks. Replacing a run's payload
does not advance the counter. Bounded event, failure, capture, report and run-payload caps
pass `retire_readers=False` when replacing the oldest entries, so ordinary publication at a
full cap keeps existing snapshots and can publish its own paged reply. Personal workspace size
eviction follows the same rule. Explicit deletions, version-retention erasure and whole-person
expiry keep the default reader retirement.

## 7. Views

Normal run and version readers query the authoritative SQLite rows by kernel or immutable
ID. Current aliases, bookmarks, actors, copy relations and project provenance are actual
head documents. There are no derived key tables, head callbacks or catalog parsers on
these named read paths. A project provenance head names the authoring files that may own
its kernel; the reader confirms the current raw project and build record before answering.

Whole catalogs are explicit responses. `items.views.render(data_dir, name)` renders the
existing JSON shape for a `/data` request. `document` decodes that response for a whole
catalog adapter. `open_file` gives older JSON readers a request-local stream. Static export
uses `export_file` with an explicit destination. Ordinary publication never renders a
catalog, and ordinary requests never create persistent catalog files.

| View | HTTP path | Authoritative source |
|---|---|---|
| `rindex` | `/data/rindex.json` | Runs with their notes merged in publication order. |
| `vindex` | `/data/vindex.json` | Version descriptors, each without its unverified schedule's `deps` list (`versions.py:_catalog_row`), and current alias heads. |
| `xindex` | `/data/xindex.json` | Events and actor heads. |
| `tindex`, `sindex`, `mindex` | Their existing `/data/*.json` paths | Captures and comparisons. |
| `index` | `/data/index.json` | Picker heads. |
| `kernel_meta` | `/data/kernel_meta.json` | Metadata heads. |
| `tutorials_offered` | `/data/tutorials_offered.json` | The workspace tutorial head. |

A whole catalog is one native metadata snapshot, read under the store's gate alone with no family
lease (`items.views.render`), and it holds nothing while its response is sent. Catalogs once took
every claimed kernel's family shared, one open flocked descriptor each, so a store with more kernels
than the serve's open-file limit could render none (2,091 kernels against an open-file limit of 1,024), and a
family held exclusively for long (a kernel delete's removal, `kernel_new`'s build after its claim, a
checkout's take-back, a retention batch) held up every catalog until it ended. A renderer reads only that snapshot's rows, never a payload file, so a change
committed during the render alters nothing it reads, and restore still waits for the gate. What a
catalog may show now is the committed rows of a kernel whose family another request holds
exclusively. Because it holds no family, a delete can commit after a catalog's snapshot and before
its first byte. Every catalog watches every claimed kernel by the rule below, as under the leases,
because its rows may name any kernel (the tutorial record names each installed kernel's upgrade
history), except the kernel listing (`items.views.CLAIMS_WATCHED`). Each of its rows is the listed
kernel's own picker head, so it watches only the claims of the kernels it lists, each by its
lifetime head, and a cap trim of their publications never cuts it off. The tutorial record's legacy
file, which its catalog reads while the record has no head, is watched by its inode. A delete, or a name deleted and claimed again, makes the serve drop the unsent
answer and read again, rather than reset the connection as the rule below would. One deadline,
`items.views.SNAPSHOT_WAIT_S` (3 s), bounds the wait for the store's gate, the SQLite busy wait and
those reads. Past it the catalog refuses `catalog_busy`. The serve answers a busy catalog
(`items.views.BUSY`) 503 with a Retry-After, and any other catalog failure 500 with its
traceback in the serve's log. A file response (a `/data/` GET or a whole-workspace
export) is never cut off unless a delete erases what it read, so a slow build or a slow link
costs nothing. It watches exactly what it read, by identity: each file it opened (its inode), and
for a rendered catalog or the export the kernels that snapshot included, each by its claim's
lifetime and its first and last publication, which a replace leaves. A cap trim that takes both
counts as a delete. Its sending thread rechecks between short sends and stops at most 30 seconds
after the delete (`lineinfo_split/served_lifetimes.py`). Bytes already handed to a proxy hop or the
kernel's send buffer are out of scope. An already accepted response may finish after deletion
unlinks its names, and closing it releases the old inode. No response admission lock postpones
a normal delete, and there is no grace period after close.

A bounded process memo can reuse an encoded immutable row by its exact publication nonce
and automatic loaded-code identity. A run row also includes the ordered publication nonces
of its notes. The memo holds at most 64 MiB. The canonical scoped erasure signal clears
retired encodings, and an epoch captured before reading inputs prevents a late refill.
Unchanged idle stores keep warm encodings. Catalog bodies, parsed catalogs, patch journals,
row hints and candidate files are not cached or published on disk.

New version IDs bind the logical owning kernel and complete content identity. Carried
legacy IDs and immutable URLs remain unchanged. The isolated legacy resolver prefers the
original plain-ID row and can use a surviving carried copy only while complete identities
agree. Divergent copies refuse. Explicit kernel reads remain strictly owned, and new
kernel-bound IDs never fall back to another owner. An ordinary current artifact reads its
committed working head's immutable payload; a mutable build output ahead of that head is
not authority. A missing committed payload gives a named refusal.

## 8. Modes

Every backend uses the same authoritative SQLite metadata and immutable optional payload
directories. Data and work roots carry the current layout stamp. A format mismatch refuses
before admission; an old raw index or browser database is never promoted into authority.
The release switch keeps matching old/new data and work pairs for rollback. Carry-over belongs
to the stopped one-release bridge, not ordinary server startup.

| Mode | Where data and work live | Lifetime |
|---|---|---|
| Shared, the serve's default | one ordinary disk pair | kept until explicit deletion or configured retention |
| Personal, `--retention personal`, the self-host install's default | one fixed-root ordinary process per person | 72 hours after the last action and 1024 MiB of logical data by default (2048 until 2026-12-04); both settings are visible |

No item has an age clock of its own. An item goes only when someone deletes it, when configured retention, a
per-kind count cap (such as the newest 200 failed runs) or a person's data limit removes it, or with its whole
workspace. KernelScope's no-retention serve, which kept a session tree on tmpfs, was removed on
2026-10-29.

Personal mode keeps one ordinary serve per person. The front resolves
stable authenticated person identity, proxies requests to the person's warm-forked process and
syncs activity before forwarding each action. Root/admin traffic uses the root ordinary serve.
Idle processes stop after 15 minutes while their data remains until expiry. Read/write confinement
prevents one backend from opening another person's files. Quota counts row/head logical bytes and
retained authored files outside payload directories; a foreground write never scans the store.
Expiry stops and reaps the whole backend tree before ordinary offline erase. Unconfirmed remote
cleanup keeps a token-free pin and refuses erasure/admission for retry; local process exit is not
an acknowledgment of remote `session_end`. A file response already sending may finish but closes
and releases its bytes within the absolute 30-second bound after delete acknowledgment.

The metadata export carries versioned JSON metadata and regular payload/authored files. It never
contains the authoritative `store.sqlite` file, WAL, shared-memory index or journal. Core
`items.export_metadata` emits `kscope-store@1` claims, immutable publication names/documents and
head documents from one snapshot. `items.import_metadata` validates the ownership graph and
payloads, syncs incoming payloads when durable, and commits rows/heads together. Publication names
and public URLs are preserved. Whole replacement takes the restore-exclusive family gate around
raw-file overlay and metadata commit; pending erasure is drained before new payloads are laid.
Readers render only the derived views they request.

Hosted persistence uses the same versioned metadata export plus selected payload and authored
files, never derived views or a raw SQLite backup. The one-release bridge stages an old supported
pair read-only and commits a complete native candidate before opening traffic. A refused carry
keeps the source and refuses the switch. Personal retention is unavailable on the hosted Modal
mirror because it does not preserve person homes across container restarts. Old pairs, archived
copies and pre-cutover unowned source caches must be retired in the approved quiet window before
new traffic can promise deletion of carried data.

## 9. What users lose

- **Store restore** (rewind the whole workspace to a past point) goes. History, checkout, undo and bookmarks
  stay, because they move heads over version and event items.
- **Store export and import stay**, through `items/pack.py`. A `.kscopepack` is a deterministic
  gzip tar stamped `pack.json` with `{"format": "kscopepack@3"}`. Its `metadata.json` comes from
  `items.export_metadata`: the authoritative kernel claims, publication documents and heads in
  the native JSON transport format. Payload files, current artifacts, owned work files and
  projects accompany that inventory. Derived catalogs, memo keys, pending jobs, locks and build
  scratch stay out. So do the outcomes of checks (`verification` items) and a kernel's schedule
  verdicts (`.products/verdicts`), because a pack anyone can make by hand must never vouch for bytes:
  an import lays neither, even from such a pack, and the importing store checks the bytes again
 . Export takes one snapshot, including kernels whose claim has no items yet. It
  writes a plain tar to an unnamed file in the work dir under the kernels' locks, then compresses
  that to a second one after releasing them, so memory stays flat and the size is limited by the
  disk. The GET sends any size from that file, while the POST and MCP form, base64 in JSON, refuses
  a pack over 1 GiB with `pack_too_large`. Import refuses a pack over 1 GiB too, so a larger pack is a
  one-way download.
  Import reads only this format, since no release wrote an older one. It validates the whole
  input before writing, holds the family of each kernel it may create exclusively, as every
  creator does, and adds absent kernels and projects. Existing destinations are named in `skipped` and
  `skipped_projects`. Imported items receive new publication names and the import clock, with
  owners before their children and history assigned destination-local sequence positions.
  Verified legacy version identities may receive a kernel instance ID when another owner has
  the same content ID; conflicting identities refuse. References are remapped consistently.
  Before it lays any file, the import claims every kernel it adds, and the projects, with a
  durable `pack_import` head that names each file it will lay there with the digest of its bytes.
  Each kernel's items, its heads and the end of its claim then commit in one transaction. Whatever
  still carries a claim was left by a failed or killed import, so the failure, or else the next
  import that brings it, settles it. A kernel holding only the claim's own bytes is retired whole
  and laid again, and a project is retired when some of its files are missing and kept when all
  are there. Work that differs from the claim or was added since stays as it is, only the claim
  ends, and the import skips that kernel or project. File bytes are prepared outside metadata
  write transactions. A member's name is at most 128 parts, 255 bytes a part and 4,096 bytes
  (`pack_member`). Named refusals include `pack_format`, `pack_member`, `pack_corrupt`,
  `pack_too_large`, `pack_incomplete`, `item_exists` and `pack_dest`. The serve's op policy
  controls availability.
- **Old data dirs** are refused by a normal serve. At the cut-over, the stopped old data/work pair
  is carried into a fresh pair through `carryover/__init__.py:carry_over`, before the new serve
  starts. Kernels, projects, versions, history, runs, captures and settings are carried; derived
  caches, operational state and the schedule verdicts are left out. The new serve's first start
  records, once, the check verdicts the carried patch histories, version slices and notes hold
  (`verifications.backfill`), each of which counts for its own kernel's bytes only. The report names
  every unsupported or missing entry.
  The installer prepares an unpublished private pair while the stopped old pair remains selected.
  A failed preparation leaves that source unchanged; retry rebuilds only the journal-owned stage.
  The new serve starts after durable promotion and never imports or reads an incomplete stage.
  Item payloads are copied independently of the rollback archive. Current artifacts gain normal
  working snapshots without repairing missing historical evidence. The operator accepts the
  result and then retires the rollback archive.
- **Byte sharing across kernels** goes: two kernels with identical bytes keep two copies.
