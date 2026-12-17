# Share links: a kernel's build behind one public link for 7 days

Status: built and in use on a plain serve, and on a personal install whose people front keeps its people's links
(section 10, off unless `install.sh --share-links on`). Paths under `lineinfo_split/` are in
`studio/kernelscope/src/`, and paths under `webui/` in `studio/kernelscope/`.

A share link lets a person show one kernel to anyone, signed in or not: its source, its SASS and the sub-expression
lineinfo that ties them together, as the person's own Source and SASS panes show it. The owner's requirement: "'Share Public
Link' allows the user to create a persistent link for 7 days. This is always code-only+SASS+(compressed?)
sub-expression lineinfo, i.e. equivalent of what one can get in 'Preview - Compile Only'." So a link carries no run,
trace, profile, H5 file, edited SASS (patch stack) or GPU result, and opening one builds nothing. It lives 7 days from
when it was made, and opening it never extends that. A link is at most 512 KiB compressed, the oldest links go first
once the store passes 5 GB, and each person may make 20 a day.

The code is `lineinfo_split/share_store.py` (the store and its rules), `lineinfo_split/serve/share_ops.py` (the
`share_create` op, the limits and the daily sweep), `lineinfo_split/serve/handler_api.py:_share_route` (the route
that serves a link) and `webui/share.js` (making and opening links in the page).

## 1. Which serves offer them

A serve offers share links unless one of these holds, and then both `share_create` and the route refuse with the
code named here (`share_ops.py:off_reason`):

- `KSCOPE_SHARE_DIR=off` turns them off (`share_off`). Such a serve keeps no store and checks no overlap.
- A serve in a Modal container with no `KSCOPE_SHARE_DIR` (the hosted studio) keeps them off (`share_not_hosted`),
  because it has no share Volume and no forwarded client address yet, so a link there would die with its
  container.

A personal workspace (`--retention personal`) refuses `share_create` with `private_workspace`, because personal
retention keeps each person's kernels to themselves and their serve holds no store, unless the install keeps share
links (`--share-links on`): its people front then answers `share_create` and a link's read itself, and a
person's serve answers the front only the bytes of the link (section 10).

A public serve (`KSCOPE_PUBLIC=1`) refuses `share_create` to its page with `public_serve`
(`serve/page_surface.py:PUBLIC_ONLY_FORBIDDEN_OPS`), because its clients are anonymous: a link would publish the
shared workspace's kernels, and every client would count against one actor's limits. It still serves links it holds.
The one exception is a person's serve under a public people front that keeps links, which answers the front's
`share_create` (section 10).

`GET api/status` says `share_links: true` only where `share_create` makes links for its caller
(`share_ops.py:offered`): not on a public serve or in a personal workspace, except a person's serve whose people
front keeps links, and not while `off_reason` refuses. The
page offers "Share public link…" only then.

## 2. Making one

`share_create {name, label}` shares kernel `name`'s latest build on this serve: its current artifact, read through the
artifact loader (`serve/artifact_parse.py:load`, which refuses any file of the share store), projected by
`lineinfo_split/artifact_view.py:view_of`. The link is called `label`, by default `name`: the page sends a project
target's own name, so a target's link never shows its artifact's machine name (`<project>__<target>_<sha8>`). A
`label` is a name made of letters, digits, `-` and `_` (`names.py:_NAME_RE`), as every project target id is, never a
sentence, since it shows in the page's own chrome; anything else refuses as `bad_request`. Nothing is compiled again, so the link shows exactly the SASS and the
attribution the person saw, a full split's included, and the build ran at the person's own priority. A kernel with
no build refuses in one sentence, `share_no_build` ("saxpy has no build to share yet. Build it, then share it."), an
imported kernel (a Triton or other import, `import_artifact.is_import`) refuses with `share_imported`, since the
link's view is a native build's and leaves out what an import draws from, and an unknown name refuses with
`share_unknown_name`.

A kernel with an active SASS edit (an inline-SASS patch or any other retained patch) is drawn by the person's SASS
pane from that edit's rows, not from the artifact, which for an inline-SASS kernel holds only its stub's compile. So
`share_bundle` puts the active edit's rows and flow into each function of the view, read as the pane reads them
(`serve/latency_ops.py:_op_latency_recompute`), and marks `inline_sass.patched`; an edit whose rows cannot be read
refuses with `share_patch_unread`, never sharing the stub. A kernel with no active edit gets the bundle it got
before. A link made before this change shows the stub's SASS for such a kernel and must be shared again.

`view_of` is a closed projection: at each level it keeps only the keys the Source and SASS panes draw from (the
files with their source, split text and line map, the split's parts, and for each function its split rows, its
plain-lineinfo rows, its attribution and its flow), so no server path, register map, latency model, PTX or build
note leaves the serve. Of the proof it keeps whether it held and each function's counts, never its note, which
explains the proof in the build's own words; a build from before artifacts said `verbatim` named its mode only in
that note, so its view says `verbatim` instead (`versions.is_verbatim`). Each line, column, offset and row index that
the view's spec lists as one value (its `whole` keys) is a whole number or None, and any other value there is left
out. Lists of them, such as a file's line map, the inline SASS spans and a part's reads, and a flow block's first and
last row and a row's part index, are kept as plain values and not checked this way. A visitor's compile-only build
(`serve/guest_build.py`) answers with the same projection.

The bundle is `{"format": "kscope-share@2", "name", "view"}`. When the link's 7 days began is its file's mtime in the
store (section 5), and the route gives the end in `Expires`, so the bundle carries no time of its own. The two halves
are separate functions, so the people front reuses both rather than copying them: `share_ops.py:share_bundle` makes
the bundle from a serve's own files, with the whole artifact as its view, and `ShareStore.put` stores it. The view is
projected once, by the store (`share_store.py:encode`), so the store keeps only the closed projection whoever calls
it, and a serve that sends a bundle elsewhere sends encode's bytes.

The reply is `{ok, id, name, expires_at, note}`, where `expires_at` is in Unix seconds and the note says "A share link
lasts 7 days from when it is made, and opening it never extends that. The link records your address and browser."
The page opens the link at `<the page's address>#share=<id>`.

## 3. Identity and dedup

The link id is the base64url SHA-256 of the bundle's canonical JSON (keys sorted, no extra whitespace), which are the
stored bytes, 43 characters with no padding. So the same build under the same name always gives the same link, and
the store keeps it once. Sharing the same build again starts its 7 days over, by moving the file's mtime.

## 4. The checks on a bundle

- The bundle has exactly its three keys, its format is `kscope-share@2`, its name is 1 to 128 printable characters,
  and its view is a non-empty object that encodes as plain JSON text.
- At most 512 KiB after gzip at level 9 (about 80 bytes a SASS row, so a 2,000-row function fits) and at most 8 MiB
  after inflating, which also caps a decompression bomb on read.

Every check runs before any limit counts, so a bad request costs the person nothing, and the store encodes and
compresses a bundle before it takes its lock, so a large one, refused or not, never holds up another link's opening.

## 5. Storage

`KSCOPE_SHARE_DIR` names the store. It must be an absolute path, and by default it is
`${XDG_STATE_HOME:-~/.local/state}/kernelscope/shares`, outside every tree a serve serves. The store holds
`<id[0:2]>/<id>.json.gz`, one file per link, written to a temporary name and renamed into place. Several serves on
one box may share a store, because it is content-addressed and keeps its own daily count.

- **No route can reach it.** A serve refuses to start when the share dir overlaps a directory it serves files from
  (`share_store.py:served_overlap`, called from `lineinfo_split/serve/startup.py`). Every route that serves a file
  by path refuses one inside the share dir, through a symlink or a hard link too (`share_store.py:open_served`,
  `share_store.py:inside_share_dir`). The store's root holds a marker file, so a route refuses every file below it
  wherever the store is renamed, moved or copied to. The store empties a file before it lets go of it, so a hard
  link someone made to a creator record never keeps its bytes.
- **One lock.** Every change to the store (a new link, a renewal, an eviction, a sweep) and every opening takes one
  exclusive lock, so a sweep never deletes a link that is being opened.
- **The 7 days.** A link's file has its creation as its mtime. Reading a link refuses one past its 7 days, checks
  that the inflated bytes hash to its id, and changes nothing, so an opening never extends a link. A link of the
  first format (`kscope-share@1`, which held source files and plans and had no page) reads as none.
- **Eviction.** A new link that would take the store past 5 GB first evicts the oldest links. A daily sweep removes
  the links past their 7 days. The serve runs it at start and then once a day on a thread of its own
  (`lineinfo_split/serve/server.py`, `share_ops.py:sweep_store`).
- **The operator** removes a link by id with `lineinfo-split share rm <id>`, which takes its creator record too. A
  browser that already opened the link keeps its copy until the link's 7 days end (section 8), so a removal reaches
  only those who open it afterwards.

## 6. Who made it

Each link keeps a record of who made it beside the link, as `<id[0:2]>/<id>.who.jsonl`. It holds one line per
creator, with the client's address, the person (the serve's actor), the time and the `User-Agent`. The address is
the one the per-address limit counts, after the serve's trusted-proxy rule, and when it differs from the socket's
peer the line also names the peer as `via`.

- A share of the same build by another person adds a line, and a repeat by the same person adds none.
- A link keeps at most 1,000 lines: the first and the newest 999.
- The record lives exactly as long as its link, because eviction, the sweep and `share rm` take both, and it counts
  toward the 5 GB. It is written before its link becomes readable.
- Only an operator reads it, with `lineinfo-split share who <id>`. No reply, route or page ever returns it, and the
  share route serves only the bundle.

This record is the one thing a serve keeps about a person who made a link, so the op's reply says so.

## 7. Limits

Each person may make 10 links in any 10 minutes and 20 a day, and each client address may make 60 a day. These
counts live in the serve's memory and reset when it restarts, which is why the op runs in the serve process. The
store itself keeps a count of 5,000 new links a day for the whole store, so every serve that shares it agrees. That
count bounds how fast the store fills rather than stopping a flood: 5,000 links of up to 512 KiB is about 2.6 GB a
day, so someone with many accounts and addresses could fill the 5 GB in about two days and evict other people's
links, the oldest first.

Every successful `share_create` counts, a share of a build that already has a link included, so the creator record
cannot be flooded either. A refusal is HTTP 429 with the code `share_rate_limited`, `retry_after_s` (the whole
seconds until the oldest counted save leaves its window) and a `Retry-After` header, and its error names the limit.
The 10-minute window slides rather than resetting.

## 8. Opening one

`GET api/share`, with the link's id in the `X-KScope-Share` header (`share_store.SHARE_HEADER`), returns the bundle;
the page reads a link so, and no URL path or query holds the id, where a log, a proxy or a browser's history could
keep it. The serve still answers the older `GET api/share/<id>`. The bundle comes gzip-encoded when the client
accepts it, with its expiry in `Expires`, and `Vary` names the header, so a browser keeps each link's answer apart. What
a link shows never changes while it lives, so the reply is `Cache-Control: private, max-age=<seconds left>,
immutable` (`share_ops.py:link_headers`): the browser keeps it for this person alone until the link expires, and an
opening reaches the server once. A malformed id answers 400 `bad_share_id`, and a link that was removed or is past
its 7 days answers 404 `share_not_found` ("This shared link has expired or was removed.").

The page (`webui/share.js`, `window.KShare`):

- **Making.** "Share public link…" in a kernel row's ⋯ menu (the picker) and in the command palette (for the kernel
  on screen) posts `share_create`, on a serve whose status says `share_links` (section 1). A small dialog gives the
  link with a Copy button and one sentence: "Anyone with this link can see the source and SASS of this kernel's
  latest build until <date>, without signing in. Nothing else of yours is shared." It is the latest build, not an
  earlier version or an unbuilt edit on screen. A refusal says its sentence in the catalog's alert.
- **Opening.** The link's `#share=<id>` never reaches a server, so the door serves the usual shell. `app.js` main
  hands the id (`subject.js:parseHash`) to `KShare.open` in place of the boot's kernel, and its hashchange does the
  same for a link pasted into an open page. The view loads as the kernel that lives only in this page
  (`webui/browserkernel.js`), under the reserved subject `in_browser`, whose net answers every request that names
  it, so nothing of the share is saved, remembered as the last kernel or sent to the person's serve. Each opening
  starts every file of the editor from the link's own text, so no earlier link or edit shows through. The address
  keeps `#share=<id>`, so a reload opens the link again. An opening is a navigation of the page
  (`subject.js:acceptHash`), begun before the read: a kernel picked or another link opened while it reads takes the
  screen, and the late link paints nothing and says nothing.
- **A signed-in person** sees it read-only, with one strip above the source: "Shared link · <name> · read-only ·
  expires <date> [Add to scratch] [Add to project] [×]". Add to scratch opens the New kernel dialog on its copy
  card (`app_nav.js:copySourceOfScreen` hands it the share's source with no kernel name, so no build settings or
  plans are copied, and the card says "the shared link's source"). Add to project is the Project pane's
  `newProject` seeded with the share's files. × or picking another kernel leaves the share and opens the person's
  own kernel (their last pick), under an address that names it.
- **A visitor** (a stamped preview) gets the
  same view in compile-only mode: a one-file share is editable, and Build compiles the edit through the guest build;
  a share of several files asks them to sign in. On a first visit the Welcome explains compile-only mode, as for
  any first visitor. The strip has no Add buttons, and it stays through a build, which is an edit of the link.
- **A link that is gone** (404) says so in the strip ("This shared link has expired or was removed.") and opens the
  person's own kernel under an address that names it. Any other failure says so in its own words ("This shared link
  could not be read: <why>."). Where a reload may help (a busy door, 429 or 5xx, or no answer) it adds "Reload the page
  to try again." and opens the person's own kernel under the link's address, so a reload tries the link again. A bad
  id (400) adds "Check that the whole link was copied.", and links that are off (403) say only why; both open the
  person's own kernel under its own address.
- **While a link is on screen** the kernel select names the reserved subject, with a disabled option of its own, so
  every control that reads it (Pin this version among them) asks about the browser-only kernel and the net answers.
  Picking a function keeps the address `#share=<id>`, and a visitor's build that lands after another link opened
  paints nothing.
- **Every string of a share is text.** A share is a stranger's text, so the page puts each of its strings on the
  page as text, never as markup, and the Source pane's part hover, which Monaco draws from Markdown, escapes every
  punctuation character of a part's text (`app_source.js:mdText`). A line, column, offset or row index that the
  view's spec lists as one value is never a string at all: the view keeps one only as a whole number
  (`artifact_view.py`), and a pack import refuses an artifact that holds another (`serve/store_ops.py`), in its
  `artifact.json`, in the file its artifact resource names, or in a kernel's current artifact. The values the spec
  keeps plain (the projection, above) are not checked so, and a string among them is text like any other.

## 9. Proof

The store and op tests run on the cpu tier, and the page's on the browser tier:

- `studio/kernelscope/tests/test_share_store.py`: the closed bundle and the store's own projection, the size caps, a
  bundle encoded before the lock, the id and dedup, the hash check on read, a link of the first format, the 7-day
  rule (an opening never extends a link, a share of the same bytes again renews it), the daily sweep and the 5 GB rule
  on a fake clock, an opening racing a sweep, the store's daily count, and the creator record with its 1,000-line cap.
- `studio/kernelscope/tests/test_share_ops.py`: a link holds the view of the kernel's current build and nothing else
  and follows its latest build, a kernel with no build refuses in a sentence and counts toward no limit, a creator
  record hard-linked as an artifact never rides, each limit refusing at its count with the right `retry_after_s` on
  a fake clock, the personal workspace's and the hosted serve's refusals, which serves offer links and a public
  serve's refusal, the route's 200 with `Expires` and its caching headers, its refusals and an expired link's 404,
  the daily sweep, and `share rm` and `share who`.
- `studio/kernelscope/tests/test_share_routes.py`: no route of the serve, taken from the serve's own tables, returns
  a creator record, even when a record is planted with a symlink and a hard link in every root the serve reads.
- `studio/kernelscope/tests/test_share_link_ui.py`: the ⋯ menu's dialog and the palette, and neither where the serve
  makes no links; both ways of opening a link and both Add buttons; ×; each link showing its own source; a late link
  painting nothing over a newer choice; a link that is gone and one that could not be read; a visitor's build of
  their edit under the link's strip and a share of several files; and a view whose every string is markup rendering
  as text on every pane, tab, hover and Add flow, on a real test serve.

## 10. A personal install

The owner's requirement: "a 'Share URL' that lets anyone open that URL and become that kind of guest immediately to
see/edit/compile that specific kernel without needing to register". It is off unless `install.sh --share-links on`,
which needs `--preview-builds on` and `--preview public`.
Each person's serve is jailed and has no store, so the people front keeps the links (`serve/person_links.py`):

- **Making one.** The front answers a person's `share_create` itself. It starts their serve if it is stopped and
  asks it, which answers in a personal workspace whose links are on the base64 of `share_store.encode`'s gzip of
  the kernel's latest build (`share_ops.py:_op_share_create`). The front re-encodes those bytes through the same
  closed projection, so it keeps nothing the projection leaves out, under `share_create`'s per-person limits
  (section 7). Under `CUDA Explorer --page-only` the front is public, and so is each person's serve, which inherits
  its `KSCOPE_PUBLIC`. That serve still answers the front's `share_create`, because `page_surface.public_refusal`
  lets it through in a process that belongs to one person and whose front keeps links. Every other op a
  public serve refuses stays refused there. A link is a copy: it never reads or writes the person's workspace again, and a visitor's edits and
  builds of it reach the guest serve alone.
- **Its token.** 256 random bits (`secrets.token_urlsafe(32)`, 43 characters, the id's shape), never the content's
  hash, so two people who share the same bytes hold two links, and nobody can tell whether some bytes were shared.
  The address is `<page>#share=<token>`, as on a plain serve, so the token reaches a server only in the page's own
  reads and builds. Its files are named by the token's SHA-256 (`<people>/.share-links/<sha256>.json.gz`, beside
  `index.json`, mode 600), and no log line names it.
- **Opening one.** Every live link opens for a person, and for a visitor whose door sends the read on (the door's
  `_visitor_share`, then the front's guest relay, `serve/guests.py`). A read is `GET api/share` with the token in
  the `X-KScope-Share` header, so the token is in no URL path or query; the older path form opens no link of the
  front's. A visitor's read makes their network one of the link's guests. A link takes a new network only while
  fewer than 20 of its guests have read or built in the last 5 minutes, and a network among those keeps its place.
  A revoked, expired or unknown token gets one answer, 404 `share_not_found`. Every answer carries
  `Cache-Control: no-store`, so a revoke holds at once, and `Referrer-Policy: no-referrer`.
- **A guest.** A visitor sees, edits and compiles the copy in compile-only mode, as on a plain serve (section 8). Every
  build of a network counts among the builds of each live link that network has read or built in the last hour, 20 a
  minute per link (`PersonLinks.build_turn`), once the relay has given it its turn, so one link posted publicly cannot
  take every visitor's builds. Each read and build renews the hour, and the front keeps each link's guests beside it
  (`<sha256>.guests`, written when a network joins them, else at most once a minute, and at the front's close), so a
  restart still counts their builds; a crash can lose the renewals since a link's last write, up to an hour old on a
  quiet link. A restart starts the minute's count and the places again, so every guest then reads the link again to
  hold a place, and a step back of the box's clock drops the builds and places it stepped back past. A build
  keeps a guest's place among the link's 20 but gives a lapsed guest none back. The page sends nothing for it, so no
  build can leave its link out. A build carries only its source, so a network that opened no link builds as any visitor
  of the preview does, under the door's limits of 60 builds per network in 10 minutes, one at a time: that is the bound
  on a client that reads a link from one network and builds its copy from another. A guest has no GPU run, no MCP, no
  search and no other kernel, because the door, the relay and the guest serve each let through only the guest paths and
  this one read. A share of several files opens view-only, because a guest build takes one file. The strip reads the
  door's `data-kg-registration` through the visitor dialog's own code (`preview.js` `byInvite`, `appendNotPublic`), so
  its words on an invite are the dialog's. It shows "Register to keep your work" when the value is `open`, or `invite`
  with an invite the tab holds. With `invite` and no invite held, it shows the door's "Registration is not publicly
  available right now. To get an account, ask the studio's owner for an invite." and the owner's line from
  `data-kg-registration-contact`. With `closed`, a door with no sign-up, it shows "Registration is not publicly
  available right now.", where the dialog still offers Register. With no value it says nothing of registration.
- **Listing and revoking.** "Shared links…" in the palette lists the person's own links (`share_list`), each with
  Copy link and Revoke (`share_revoke`), which act on their own links alone. A person has 50 live links, and the
  links take 5 GB in all, past which a new one is refused and none evicted. Of that, the links temporary accounts
  make, live or detached at their expiry, take at most 1 GiB (`TEMPORARY_STORE_MAX_BYTES`, by the door's
  `X-KScope-Temporary` mark on their requests), past which only a temporary account's new link is refused
  (`share_temporary_full`), and everyone else's links take the rest, so throwaway accounts never refuse a
  registered person's link. A person makes one link at a time,
  and their 50 are counted before their serve is asked anything. Erasing, resetting or suspending a person revokes
  all of theirs (`PersonalFront.remove`, `hold`), a link being made then included; a removal of their workspace
  alone keeps them. Automatic expiry of a temporary account (`workspaces {"erase": <id>, "deleted": true,
  "keep_links": true}`) calls `PersonLinks.detach_all(key)`, clearing the `person` field so the link lives its full
  7 days with no residual person id while explicit delete, logout-delete, and suspension still revoke it. A front
  that starts with links off removes them all, so none outlives an erasure while they were off, and turning them on
  again opens none of before. A front whose `index.json` cannot be read at its start keeps the links' files, opens
  none and makes none; an erasure, reset, suspension or expiry then reads it again, and when it still cannot, removes
  every link, since none can be told from another, and reports a failure if it cannot remove them, so no erased
  person's link opens again after the index is mended.
  The store's folder exists only while it holds a link.
- **Visitors' links in a day.** All visitors without an account together make at most
  `GUEST_BYTES_PER_DAY` of links in a rolling day, a seventh of what the visitors' half of the store holds, with each
  link counted as at least `GUEST_CHARGE_MIN` (64 KiB). Visitors from many addresses of one network, which the
  per-address limits see apart, can then stop new visitor links for a day at most, and a week of tiny links never
  fills the index, which would refuse everyone's links (`share_guests_day`, `PersonLinks.create_guest`).
- **The owner's takedown.** The owner removes any one live link, a visitor's too, with its stored build:
  `POST /_kg/api/share-takedown {"link": "<the link's address or its id>"}` with the owner token or the owner's
  console session. The door asks the serve's `workspaces {"take_down": …}`, which answers the owner console alone
  (`PersonLinks.take_down`), and logs each takedown it asks the serve for as an owner action, naming the link by its
  files' name, never its token. A takedown whose answer was lost may still have removed the link, and asking again
  says which.
  Nobody else reaches it: a person, a temporary account, a visitor and an agent are refused.
- **Toolbar button and compile-only guest shares.** The Source pane header includes a prominent **Share** button
  (`#srcShareBtn`, `data-tb-id="share"`, `data-tb-prio="98"`) positioned to the right of the compile-only arch/CUDA
  selectors and to the left of SASS heat, visible whenever share links are available for either signed-in users or
  compile-only visitors. A compile-only visitor creates a 7-day link by sending `"share": true` (and optional
  `"label"`) to `POST /lineinfo/api/guest_build`: the door refuses when share links are off (`403 visitor_shares_off`),
  the guest relay checks per-network guest share rate limits (`share_ops._LIMITS`, 10 per 10 minutes and 20 per day
  per network tag), strips `"share"` and `"label"` before forwarding to the guest serve (reusing its build memo),
  re-encodes the compiled view through `share_store.encode`, and stores it via `PersonLinks.create_guest` under a
  dedicated guest storage cap (`GUEST_STORE_MAX_BYTES`, half of `STORE_MAX_BYTES`).
- **Proof.** `studio/kernelscope/tests/test_person_links.py` (the store on a fake clock and a real people front),
  `studio/cloud/tests/test_door_share_links.py` (the door) and the two newest tests of
  `studio/kernelscope/tests/test_share_link_ui.py` (the page).
