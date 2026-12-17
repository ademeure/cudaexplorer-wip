# A visitor's preview of the page

A visitor with no account can look at the real CUDA Explorer page on one bundled
kernel (`demo_saxpy_fma`). No serve stands behind them: the front door answers a
fixed set of recorded read requests from a snapshot in its memory, and refuses
every other request (the door's side is `studio/cloud/door_preview.py`). A page load of a path the snapshot does not hold (a GET whose `Accept`
names `text/html`) gets a 302 to the guest IDE at the door's root when the
preview is public. Protected paths, unfinished sign-ups and doors without a
public preview keep the redirect to `/_kg/login?next=<path>`.
Other refused requests get HTTP 401 and the JSON `{"error": "...", "code":
"preview_sign_in"}`, on which the page asks the visitor to sign in. The door
counts a visitor's requests by address in windows of 10 minutes, each from the
address's first counted request (`door_preview.Visits`), and an address that
has made 3,000 in its window gets HTTP 429 for each further one until the
window ends. The door's own routes, `/_kg/login`, join, invite, account, gate,
logout and `/_kg/api/`, are answered before that count, so such a visitor can
still sign in. A door may also let a visitor compile one file and see its
SASS, which it hands to a serve ("Compile only", below). This document is the
page's side: what it does so that a visitor can look around everything, is
asked to sign in when they try to do something, and costs the box nothing
while their tab is open. The code is `webui/preview.js`
(`window.KPreview`).

## How the page knows

The door gives two signs, and either one puts the page in preview:

- it stamps the shell it serves, `<html data-kg-preview="1">`, as the serve
  stamps `data-kg-workspace`, so the page knows from its first line;
- its `GET api/status` answers with `"preview": true` (and `"allow_run":
  false`).

`Panes.preview()` (`webui/panes_base.js`, beside `Panes.allowRun()`) is the one
test of either, and every module asks only that. `preview.js` loads before
any module that sends anything and installs its net at once; until
`panes_base.js` has loaded it reads the stamp itself. A page that has only the
status sign is not in preview until the status answers, so the first-open
claim waits for the status (`app_nav.js` `firstOpenPost`), and every loop that
could start in that window asks `Panes.preview()` again on each turn.

A visitor always gets the stamped shell: the door shows no snapshot whose
page's `<html>` tag lacks the stamp or names a person
(`studio/cloud/door_preview.py` `Snapshot.for_box`). It reads the stamp without
parsing the HTML, because Python's parser and a browser disagree in many
corners. A snapshot holds only replies whose content type is on the door's
list, which has no XML type and no SVG, so the only reply a browser builds a
document out of markup from is one typed `text/html`.
That page must have been recorded as `text/html; charset=utf-8` (or with no
charset), and the door serves it as that, so a browser decodes the bytes the
door read. It must begin with `<!doctype html>` and then the `<html>` tag, with
plain lower-case names, each once, and double-quoted ASCII values, and hold
`<html` only once. A browser makes that tag the root element whatever follows,
so the tag the door checks is the one the browser builds.

A page that is in preview by its status alone is therefore a person's own tab
whose session ended on a door that shows a preview. It sends nothing, as any
preview, but it is not a visitor's: it keeps its person's
storage until the door confirms the session ended after a refused read.
Then `signout.js` returns to the guest IDE on a public door, where the
header offers **Sign in**, or to sign-in elsewhere.

## Whose browser storage it is

The preview has the same address as a person's page, so the same browser
storage. `webui/personstore.js`, which runs before every other script, takes a
stamped preview's storage over for the visitor (`PersonStore.VISITOR`), as it
does for each person a serve stamps with `data-kg-person`: the preview finds
nothing a person left in this browser, and a person's page clears the preview's
storage. A visitor's take-over keeps only the tab's sign-up invite
(`kg_invite` and the two notes beside it, `KEPT_FOR_VISITOR`, below). A person's take-over
of storage whose recorded
owner is exactly the visitor keeps two localStorage keys (`KEPT_FROM_VISITOR`). One is the second the
Welcome's tutorial was left at (`ks:welcome:film`, WELCOME.md "The film"), because the
tutorial teaches registering and the person who just registered should not lose their
place in it. The other is the id of the Welcome text the visitor was shown
(`ks:welcome:seen`, WELCOME.md "When it opens"), so the Welcome does not open a second
time after a sign-in. Every other take-over wipes both.

After **Temporary account** succeeds, the tab can pass the edited guest source
once through `sessionStorage` to the person named in the door's reply.
The next page removes it before clearing storage and accepts it only at the
same door, for that person, within ten minutes.

A person whose two weeks ran out on a door that shows
a preview loses what they left in the browser (unbuilt edits are on the serve
too) at their next load, which shows the preview. If `personstore.js` fails to
load, `kssession.js` and `filewatch.js` use no stored choice, link or folder on
a preview, as on a person's stamped page. `webui/signout.js` never takes a
preview's 401 for an ended session: a visitor has none.

## What the page never sends

In preview the page sends no write and no action: nothing that would compile,
run on a GPU, profile, save, create, delete or change any state. The one
exception is a compile-only preview's guest build ("Compile only", below).

- **The net.** `preview.js` wraps the page's `fetch` (after `readshare.js`,
  inside `app_load.js`'s look-mode net). In preview a GET or HEAD goes out as
  it is. A POST goes out only when it reads, by an exact rule:
  `READ_FORMS` in `preview.js` lists each op the page reads with and every key
  that op's read form may carry, and a POST to `api/<op>` is a read only when
  its op is listed and every key of its JSON body is on that op's list (the
  per-request `req_id` and `cancel_id` aside). Everything else is a write: an
  op not listed, a key not listed, a body that is not JSON text (a Blob,
  FormData, a buffer or a stream), and any other method. The lists follow the
  serve's own read predicates (`serve/op_reads.py` `READ_REQUESTS`,
  `admission.acts`, the op handlers), so the keys that make an op write are on
  none of them: a plan's `source`, `update` or `copy_from`, a run's `run_id`,
  an `exp_tree` `select`, a `ref_set` `version` or `clear`, a `ref_config`
  `acceptance` or `clear`, a `launch_spec` `launch`. `readshare.js` `READS` is
  a different list, of the replies reads may share, so it is not used here.
  One key may carry only one value: `h5_meta` leaves only with `fetch: false`
  (`READ_VALUES`), because its default pages a run's buffers home from
  KernelBox, so `h5view.js` sends that form in preview.
  A write is answered in the page with the door's own 401 `preview_sign_in`
  and never reaches the network.
- **No say.** A say tells a serve something and reads nothing: `GET
  api/kernel_open` says which kernel a tab shows (`app_load.js`
  `sayKernelOpen`, on load, when the tab is shown again and every 5 minutes),
  which a serve's workspace rules count as that kernel's use. A visitor has no
  workspace, so in preview the net answers a say in the page with
  `{"noted": false, "ok": true}`, as a serve answers one it notes nothing of
  (`SAYS` in `preview.js`). It never reaches the network: an idle tab asks the
  door nothing, and the snapshot builder, which records the page in preview,
  never sees one and still refuses one that reached it.
- **A refused read once.** A read the door refused is final: the net
  remembers it (by its method, address and body less its per-request ids) and
  answers it in the page the next time any pane asks, and a copy sent while
  the first is out waits for that answer, so no read reaches the door twice
  to be refused.
- **Your own Modal GPU.** `kboxlink.js` signs its KernelBox calls and sends them
  on the browser's own fetch (`KSession.raw`), around the net, so the refusal
  is in its one sender, `kboxPost`, and covers every caller, a new one too:
  keep-warm, cancel, stop, key revocation and the status and queue reads send
  nothing in preview. A call a press made asks to sign in, as the net does
  for a write (`KPreview.askIfPressed`), and the dialog that offers setup and
  "Limit and disconnect…" asks instead of opening.
- **No timed draft.** In a stamped preview neither the autosave 2 s after an
  edit nor the pagehide copy saves a draft of unbuilt text (`app_state.js`):
  neither keeps a copy in this browser or sends `draft_save`. In any preview
  the Launch plan does not save itself 1 s after typing stops
  (`launchpane.js` `scheduleSave`): the edit stays in the plan editor, on
  this page only, and the plan's status line says "unsaved — kept on this
  page only" where it would say when the plan saves. The net would stop the
  timed saves too, but a write it stops within a second of a press asks to
  sign in ("The dialog", below), so a key that only moved the caret just
  before one of them would open the dialog. The pagehide copy's
  `navigator.sendBeacon` would also go around `fetch`. A press that saves a
  draft ("Work from here", undo, redo or reset) or the Launch plan (such as
  a change of its GPU settings) still reaches the net, which stops it and
  asks to sign in, as for any press. Such a draft save keeps no copy in this
  browser on a stamped preview (`saveDraft`), and a plan save never kept
  one. A copy that a preview page from before this rule kept in storage that
  `personstore.js` handed to the visitor is never offered, and a load
  removes it (`offerDrafts`); where `personstore.js` did not run, a load
  removes nothing. A page in preview by its status alone keeps its person's
  copy and its timed draft: a load neither offers the copy nor removes it,
  and the autosave and a press that saves a draft still keep a copy of what
  was typed there before the net stops their `draft_save`. The person's
  page can offer that copy once they sign in again, unless a stamped preview
  loads in this browser first and takes its storage over ("Whose browser
  storage it is", above). A key just before the autosave there asks them to
  sign in, which their ended session needs anyway. The pagehide copy is
  skipped there too, as in any preview. A compile-only preview keeps the
  source's edit in this browser itself ("The source", below).
- **No claim.** The first-open hint (`app_nav.js`) claims nothing, because its
  claim and its click are writes.
- **No GET that acts.** The GPU chip never probes `api/boundary` (nor its
  `?force=1`), and the Settings "check" button reads no `api/gpu_warm`: both
  open the dialog instead.

## What the page never polls

An idle tab makes no request at all, nor does a hidden tab that comes back
(`visibilitychange`, `focus`, `pageshow`, `online`), so a crowd of open tabs
costs the box nothing. Every timer and wake-up handler in `webui/` that can
lead to a request was checked; each is silent in preview for one of these
reasons.

It never starts, or stops at its next turn when the status said preview late:

- `agentactivity.js`: the `api/activity` poll (state `unavailable`);
- `wsdata.js`: no workspace item, so no 2-minute `api/status` read;
- `panes_base.js`: the status recheck, and `watchUpgrade`'s `api/lanes` ticks
  (no verify upgrade is waited for);
- `boundary.js`: no `api/boundary` probe (nor `?force=1`), and the GPU
  popover's 3 s `api/gpu_queue` and `api/gpu_warm` interval;
- `kboxlink.js`: no KernelBox status, keys or retry, and no
  `api/kbox_link/cell`, even in a browser that stored its own GPU link;
- `importview.js`: the `api/import_events` follow;
- `app_nav.js`: `awaitStartingKernel` and `keepListing` (a visitor has no
  install to wait for), which ask on every turn, and the first-open claim;
- `launchpane.js`: the plan re-read on `focus` and `visibilitychange`;
- `outputpane_traces.js`: the trace tabs' size chips are not shown, so they
  never ask the serve to plan a capture.

It reads once and a refused read is final:

- the preview's net answers a read the door refused again in the page (see
  above), so no pane can reach the door twice with it;
- `project.js` (the projects list) and `app_nav.js` `loadSubjects` take a
  recorded "loading" reply as final, so they set no timer to ask again;
- `outputpane_insass.js` `followModeDiff`: a stored result whose mode diff was
  still computing reads its patch once, then says it was not computed;
- `sasspane.js` counts `preview_sign_in` as final, as it does `too_large`;
- `panes_sass.js` takes any refusal in words as final, and a refused read now
  carries `ok: false`;
- `app_state.js` (the working state's patches read) settles after one failed
  read, so nothing waits for it, and `launchpane.js` (the Warp timeline form's
  patches read) does not re-arm after a failed read.

It runs only after a write, which the net stops: `splitrefine.js`,
`filewatch.js` (`api/watch`, its retry and its folder poll), `livebuild.js`
(`api/build_watch`), `livestatus.js` and `outputpane.js` (the lanes and queue
ticks of a build or a run), `compileiq.js`, `pairloop.js`, and the
`run_result` reads of a pending run. Of the page's two timed saves, the Launch
plan's save 1 s after typing stops sends nothing in any preview, and the Source
pane's autosave sends nothing in a stamped one; on a page in preview by its
status alone the autosave still runs, and the net stops its `draft_save` ("No
timed draft", above). Its other timers (toasts, hover,
animation, the other debounces, the Welcome) send nothing.

## The dialog

Every action a visitor tries opens one dialog, `#ksVisitorAsk`, in the What's
new dialog's frame (`chrome.css` `.ks-wn`, `.ks-visitor`): it says this is a
preview of CUDA Explorer on one example kernel, that building, running,
profiling, editing and saving need an account (in a compile-only preview, that
compiling one file is open and running, profiling, editing other files and
saving need an account), and offers **Login** and **Register**, links to the door's `/_kg/login` and `/_kg/join`. Their address is
the door's root, as the workspace popover finds its account page
(`OwnerLink.doorRoot()`: the page's origin and its path before its last
`/lineinfo/`), so they work under any mount prefix. Where the tab can sign up in
the Welcome (`KPreview.signUpHere()`: it holds the invite the join page kept in
its `sessionStorage` when the visitor opened the link), a press on any Register,
here, in the marker or in a pane, reopens the Welcome at its sign-up form
instead ([WELCOME.md](WELCOME.md), `:::register`); a press with a modifier key still
follows the link, and so does any press when the Welcome holds no form (its
fallback text). Elsewhere, a door open to everyone included, Register opens the
join page with no invite in its address (`studio/cloud/frontdoor.py`
`JOIN_HTML`), so a visitor who only looks makes no sign-up frame.
The dialog takes the focus
on Login, keeps Tab inside it, and closes on Escape, its ×, or a press on its
backdrop, and the focus goes back to the control that opened it (`chrome.js`).

A plain press on any **Login** link (this dialog's, the marker's, the Welcome's Login section) opens the Login
dialog, `#ksLogin`, on the page rather than the door's login page (`KPreview.openLogin`). It
posts `{username, password}` as JSON to the door's `/_kg/login`, exactly as that page does, so every check of the
door's holds: the same-origin JSON post, the 4 KB limit, the failure limits and their 429, the captcha (its pass in
`X-KG-Pass`, owed after a refusal that says `X-KG-Challenge: required`), the known-browser cookie and the suspended
answer. A refusal shows the door's own sentence and empties the password, which the page never keeps; the door's yes
replaces the preview with the door's root. Closing the dialog lets go of a login still out and of its captcha, and
leaves the form ready for the next open. A Welcome that is open closes, no Welcome opens while the Login is (one
still loading its words included), and no "Log in to do this" dialog opens over it. A press with a modifier key follows the link, as does any press
where the page says registration is closed (`data-kg-registration="closed"`): a door with no logins, whose login
page is the owner token's own form, or one whose owner paused sign-ups, whose login page still takes a password. So
does any press in a browser that
left its sign-up while the door was still making the account (it holds the join page's `kg-signup-pair`), whose
page signs it in by its claim. The dialog does not ask the door first whether the browser is signed in, as its page
does, so an owner who came from another site, whose Strict cookie the page did not get, types the password or reloads.
The door's page still works for anyone who has it bookmarked.

A door that makes temporary accounts stamps the shell `data-kg-temporary="1"`
(`studio/cloud/door_preview.py` `TEMPORARY_MARK`, on a public preview of a
self-host install unless `install.json` says `"temporary_accounts": false`).
Then the dialog also says that a temporary account needs no sign-up and is
deleted with everything in it 1 hour after its last action, or 2 hours while a
tab of it stays open, unless it is kept with a username and a password, and
leads with **Temporary account**, which takes the focus in place of Sign in.
Its press POSTs `{}` to the door's `/_kg/temporary`. Where the install's user turned the captcha on, the press
first opens it from `/_kg/challenge`, and the POST then carries the one-use `X-KG-Pass` header.
The page opens the captcha at once when visitor state sets `temporary_challenge`, and else asks the door
first. A 403 with `challenge_required` then opens the captcha in the same press.
The temporary account's text and errors never mention the captcha, so if a gateway cannot reach it, the page
says that temporary accounts are unavailable right now. Where only visitor state had asked for it, the page still
sends one request without a pass, and the door decides. Cancelling the captcha sends no further request. The net lets both requests out as it lets out a guest build
(`doorPost`). On the door's yes the browser is signed in and the page
opens the workspace the answer names; on a refusal (sign-ups paused, the
studio full or busy, too many from this network) the door's own sentence shows
under the button, which stays for another try (`studio/cloud/frontdoor.py`
`Door._temporary`, `studio/cloud/docs/PERSON_DATA.md` "Temporary accounts").

When it opens:

- A control that only acts calls `KPreview.ask()` itself: `LaunchPanel.launch`
  (`launchrun.js`), so Build, Run, perf, power, the Warp timeline, the traces
  and the profile from a button, a key or the palette; LiveEdit's Build and
  Ctrl+Enter (`liveedit.js`), except in a compile-only preview, where they
  build; the source's run commands, palette Build and
  marks (`srcide.js`); + New and Alt+N (`catalog.js`); the SASS `edit` toggle
  (`sasstextedit.js`); the bulk SASS dialog's Replace (`sasstransfer.js`); the
  diff toggle with no reference pinned (`sassdiff.js`); the GPU chip's
  Re-probe (`boundary.js`); Your Modal GPU's dialog and calls (`kboxlink.js`);
  and the Settings "check" button (`settingsdialog.js`).
- A write the net stopped opens it only for a visitor's press: a capture
  listener notes the last `pointerdown` or `keydown` outside the dialog, and
  the net opens the dialog once per such press and only within one second of
  it. A write a timer or a load sent later is refused quietly, and so is one
  after a press on the dialog itself (its ×).
- It never opens over the first-visit Welcome, which decides up to 3 s after
  load whether to open (`welcome.js`): a press before it has decided waits for
  it (`KWelcome.ready()`), but the whole wait ends one second after the press,
  as above, and if the Welcome opens, the dialog does not.

The controls that only act stay visible and pressable, so a visitor finds them
and gets the dialog: no launch verb is greyed (`blocked`, `gpuBlocked` and
`chainBlocked` say nothing), Build stays on the source pane (`liveedit.js`
`paintMode`), and the SASS `edit` toggle and + New stay on screen.

Where the page already has words for a serve that does not build
(`allow_run: false`), preview's words come first: `LiveEdit.readOnlyWhy`, the
source's command notes (`srcide.js`), the SASS editor's refusals
(`sasseditor.js`) and an op refused for preview (`livestatus.js`), so a visitor
never reads "this serve does not allow builds".

## The marker

The top bar shows `#ksVisitor` right of the reference chip: the word "Preview"
("Preview · compile only" in a compile-only preview; its title says what it
means) and the same Sign in and Register links. Where the tab can sign up in
the Welcome, Register is the marker's main button, in the accent's colours,
whose tip says who invited them and the places left. It is hidden outside preview. The GPU chip says what a person who registers on this
box gets, from the door's mark on the shell's `<html>` tag (never from the
recorded `api/boundary` reply, which is the build serve's). Where they get no
GPU (a cpu-only box, or a personal one whose guests have no KernelBox), the
mark is `data-kg-cpu-only="1"`, the live page's own, so the chip says "no GPU"
and the launch pane shows Build alone, which asks to sign in. A signed-in
person on a cpu-only box sees a "Build for" picker there instead: its targets
come from the serve's status, which the snapshot does not hold for this box,
and a pick is a setting a visitor cannot keep, so the preview says plainly
that nothing runs on a GPU. Where they get a GPU, the mark is
`data-kg-preview-gpu="NAME"` (nvidia-smi's name of the first GPU) and
`data-kg-preview-arch`, so the chip shows the name shortened by the signed-in
page's own rule (`boundary.js` `boardName`) and the arch, the Execution pane
says "Sign in to run on NAME.", and the run verbs show and ask to sign in. It
can still differ from a signed-in page on a box with several GPUs (the preview
names the first, a signed-in page its default) or a KernelBox whose catalog
names the board otherwise. A shell with neither mark (a door from before the
marks) says "no GPU in this preview" in the chip's calm grey face. The rules
are `panes_base.js` `cpuOnly`, `boundary.js` `chipState`, `launchpane.js`
`verbShown` and `launchpaint.js` `gpuLineHtml`; the door stamps the mark from
its own install settings (`studio/cloud/door_preview.py`).

## The boot's replies in the page

The door answers every visitor the same recorded replies, so the builder also
writes the boot's JSON replies into the shell it records
(`studio/cloud/preview_build.py` `with_boot_replies`). They go in one
`<script type="application/json" id="ks-boot-replies">` just before
`</body>`, which never runs. It holds each reply of the API and of `data/`
up to 128 KB, in the order the walk asked for them, while the block stays
within 640 KB. Its JSON writes every `<` as `\u003c` and every `/` as `\/`,
so no reply can end the element and no path reads as one long run of base64's
alphabet. The page with its block must still pass the scan as plain text, so
the builder leaves out any reply whose written piece is not plain text.
`bootreplies.js` (`window.KBootReplies`) loads
right after `kboxlink.js`. On a stamped page it answers the first read of
each such request from the block, matched by method, path and JSON body (less
the door's volatile keys), with no round trip. A read sent before the parser
reaches the block waits for it. After 30 s, or after any request that could
write (a POST outside the builder's reads, or a method other than GET, POST,
HEAD and OPTIONS), it answers nothing more, so a visitor's own build never gets the
snapshot's state. A far visitor's SASS rows painted about 1.2 s sooner with
these replies at hand.

## A read the preview does not hold

A read the snapshot does not hold gets the door's 401 `preview_sign_in`. It
never opens the dialog, because a visitor did not try to do anything. The net
rewrites such a reply's `error` to the quiet line's words, "Not part of the
preview. Sign in to see this.", so every pane that prints a failed read's error
says it calmly and ends its wait as for any failed read. `KPreview.refused(reply)`
tells a pane the reply was such a refusal, and `KPreview.quietHtml()` draws the
line with its sign-in link in neutral grey.

Some reads the page sends are not part of the preview at all: the ops in
`QUIET_READS` (`preview.js`), such as the Compiler tab's "Dim inactive #if"
(`source_preprocessed`), a project's entries, the H5 diff and accuracy, the
SASS lint, a profile diff, the trace list and the CompileIQ servers. A POST to
one is answered in the page as a read the door refused, in the quiet line's
words, even just after a press: it never opens the dialog and sends nothing.
Each is a read by the serve's own lists (`admission.READ_OPS`, or an op that
neither builds nor acts), which the read-table test checks. The panes a look around opens draw
it in place of their error: the Project pane (`project.js`), the H5 Explorer
(`h5view.js`), the Sweep tab's list (`sweeppane.js`, `sweeplist.js`), the
SM Latency Model (`sasspipe.js`, in its idle face, never the red box), the
Diff pane (`srcpair.js`) and the launch plan (`launchpaint.js`, with no "try
again"). The browser itself logs each 401 as a failed load
in the console; the page logs nothing of its own.

## What degrades

- The workspace item and its popover (data size, invite, account link) are
  not shown.
- The agent activity feed does not run, so no agent's work shows in the busy
  chip.
- The GPU chip shows the door's mark (above); its popover reads no queue and
  no warm state, and its controls are writes, so they ask to sign in.
- Your own Modal GPU link is not used, and the preview's storage handover
  (above) deletes the one this browser stored (`kscope-kbox`), so a person
  whose session ran out and who then loaded the preview links Your Modal GPU
  again after signing in.
- The kernel lists come from the snapshot's recorded `data/index.json` and
  `api/subjects`, so the snapshot should hold the one kernel.
- The ISA Atlas works as a person's does where the door lets a visitor read the
  SASS ISA Viewer, which a public preview's door does and says by stamping the shell
  `data-kg-preview-isa="1"`. The viewer's page and its schema for an arch are
  tens of MB, and the preview's first-run layout shows the pane, so the pane asks
  the viewer nothing, neither its every-instruction page nor an inline
  hover's reading or its prewarm, until the visitor first opens an instruction in
  the pane: a click on an opcode, Alt+I or the palette (`atlaspane.js`
  `viewerHeld`). Until then the pane shows its start text, which says how, and a
  cold load fetches none of the viewer. Hovering a SASS opcode still asks the
  viewer for that opcode's evidence, a few hundred bytes (`app_lines.js`). The
  door keeps the viewer's builder (`POST /isa/api/modcombo_synth`) for people
  who sign in, so the Encoding card of a line with binders, such as the
  `__sass__` block's `FMUL V_ax, $a, $input`, says "no word for FMUL: not part
  of the preview", and the atlas asks the builder once a page, which the
  browser logs as one 401. Without the mark
  the pane says that an account shows each instruction's encodings there, with
  Register and Sign in (`KPreview.atlasHtml`).
- The guide (`guide.html`), the pages it links to, the inline SASS
  reference (`sassref.html`), Pair with an agent (`pair.html`) and the guide to
  bringing a Triton or CuTe DSL kernel (`dsl.html`), and the Plan
  tab's launch plan reference (`planref.html`) are in the
  snapshot with their files (`preview_build.py` `DOC_PAGES`), so a visitor reads
  them as a person does, and their link back to `index.html` opens the page.
- The Compiler tab's CompileIQ card asks no KernelBox server for its list
  (`compileiq.js` `probe`), so it says "not checked yet".
- The SASS trace tab shows the recorded capture's first page, every lane of
  its first warp, which is all the snapshot holds of it. So the tab's warp,
  lanes and "load more" controls are greyed and point a screen reader at the
  words that stand where "show lanes" was: "Loading more needs an account."
  (`outputpane.js` `PREVIEW_NO_FETCH`), or "Loading more needs your own
  workspace." for a person in line (`LINE_NO_FETCH`). It goes by
  `Panes.preview()`, so a page in preview by its status alone greys them too
  (at its next paint, or at a press), while a page that names its person
  (`data-kg-person`), which is never a preview, keeps them when its session
  runs out, and its next refused read triggers the session check above.

## Who may register

The door stamps the shell `data-kg-registration`: `open`, `invite` or `closed`. With `invite`, and no
invite in the tab's `sessionStorage` (`kg_invite`, which the door's join page
keeps, with the door's word on it in `kg_invite_note`, and `personstore.js` keeps
for a visitor), `KPreview.byInvite()` is true:
the sign-in dialog, the marker and the Welcome's note offer Sign in alone, the
marker's tip says "Sign in to …", and the dialog and the note end with
"Registration is not publicly available right now. To get an account, ask the
studio's owner for an invite." and the owner's line from
`data-kg-registration-contact`, each set as text (`KPreview.appendNotPublic`).
Where the Welcome shows the three account choices, the Login section holds these instructions.
The pages' own prompts and tips say "sign in" in place of "sign in or
register", and the door refuses a visitor's write with "Sign in to do this. You
are looking at a preview." The sign-in dialog's
words, the refusal and the live status line's short form of it are the owner's,
in `webui/first_words.md` ([FIRST_WORDS.md](FIRST_WORDS.md)).
`open` and `closed` keep the prompts as they were before the stamp.

## Compile only

A door that lets visitors compile one file stamps the shell
`data-kg-preview-builds="1"` besides `data-kg-preview="1"`, and
`KPreview.builds()` reads it, once, as the preview's own stamp is read. The
page is then the preview above with one more thing a visitor may do: edit the
source and press **Build** to see its SASS, with lineinfo.

- **The net** lets out one write more, `POST api/guest_build` whose JSON body
  carries only `source`, `split`, `arch`, `compiler`, `cuda`, `unroll` and `req_id` (`GUEST_POSTS` in `preview.js`).
  A guest build with any other key, sent as a `Request` object, or sent by the
  read-only preview stops in the page as any write does. The SASS columns'
  reads of posted rows, `sass_pane` and `sass_pipes`, are read forms already.
- **The editor** takes edits. Build, Ctrl/⌘+Enter, the palette's Build and
  the Execution pane's build button post the main file's whole text, with
  `split` "quick" unless the person's split setting is off (`liveedit.js`
  `guestBuild`). Auto is hidden and held off, so nothing compiles without a
  press, and the Settings dialog leaves its row out.
- **The arch.** A select beside Build (`#edGuestArch`, `liveedit.js`
  `paintGuestArch`) names the arch Build compiles for: first the box's own,
  which the door stamps on the shell of a GPU box (`data-kg-preview-arch`;
  a CPU-only one says "this box's arch") and a build naming none gets, then
  each other arch of `guest_build.GUEST_ARCHES`
  (the list in `serve/guest_sched.py`, which the page shows as its arch
  menu). The pick stays in this browser
  (`ks:guest-arch`), and the status line says "compiled for <arch>". Each arch
  costs a guest worker about 5 MiB more and the serve about 3 MiB, all shared
  by every visitor, so nothing caps them.
- **The compiler.** A second select beside it (`#edGuestCompiler`,
  `liveedit.js` `paintGuestCompiler`) offers the Compiler card's
  choices, built by the same `compilepane.js` `KCudaPick` from the status's
  `cuda_releases`, which the snapshot's status keeps (`preview_build.py`
  `STATUS_FIELDS`): CUDA (the default), NVCC and NVRTC on the pinned release, then
  NVCC and NVRTC of each other release, a release the box lacks disabled with its
  reason on hover. It stays hidden while the status lists none. The pick stays
  in this browser (`ks:guest-compiler`). A build sends `compiler` and `cuda`
  only for a pick other than the default on the pinned release, so a visitor who
  picks nothing posts the body a guest build always posted. A reply that
  carries `compiler` adds "Built with NVCC <release>, tools <release>" to the status
  line (`livestatus.js` `releaseNote`), and the release refusals
  (`cuda_release_refused`, `cuda_not_installed`, `cuda_arch_unbuilt`,
  `guest_compiler_refused`) show as every other guest refusal does.
- **The forced unroll.** The Source header's unroll select (`#edUnrollSrc`)
  shows here too. A visitor has no build record, so the pick
  stays in this browser (`ks:guest-unroll`, `app_source.js` `guestUnroll`)
  and each Build sends it as `unroll`, one of the four modes a person's
  record holds (`launch_spec.UNROLL_MODES`); "auto" sends none and compiles
  the source as written, so a `// kernelscope: unroll=` comment does nothing
  here. The worker applies the mode as a person's build does
  (`unroll_view.apply_unroll1_files`), with its one libclang parse in a child
  forked for it (`guest_build._unrolled`), under the worker's memory limit and
  inside the build's 20 s. The worker checks the child's text as it checks
  a visitor's source, so a child whose parser the source took over can
  compile nothing a visitor could not post. Both texts must have the same line count and agree on
  whether they contain any `__sass__` blocks. Each edit must add the length
  of an inline pragma or a rewritten pragma's prefix, and the edits must
  account for the change in length. The view gets the visitor's
  own text and offsets back (`unroll_view._restore_user_text`), and the
  split source shows the pragmas on the lines they govern. The memo keys a
  build with a mode apart from the same text without one.
- **The serve's op** is `guest_build` (`serve/guest_build.py`), which every
  serve answers. It refuses, each in one sentence with a stable code, a body
  key other than the seven the net lets out, an `arch` not in `GUEST_ARCHES`
  (`guest_arch_refused`), an `unroll` that is neither null nor one of the four
  modes (`guest_unroll_refused`, checked before anything reads the source), a
  source holding `ks-unroll1` with a mode (the same code: the transform's undo
  of that retired marker would turn a comment the checks pass into a directive),
  a source over 8 MiB (the most a share link holds, so a visitor can build every
  link they open), a NUL byte, text that is
  not UTF-8, any include but one of the CUDA toolkit's own `<...>` headers and
  the host's `<stdint.h>` and `<stddef.h>` (which `<cuda.h>` includes), a
  `#line` marker, every CUDA Explorer token but `__sass__` (`__mark__`,
  `__trace__` and the others are syntax for a run), a source with `__sass__`
  blocks for an arch other than the serve's own on a serve with no arch lanes
  (below): "Inline SASS builds only for this box's arch, sm_120a."
  (`guest_inline_sass_arch`, `guest_build.build_arch`), and an arch this box's
  nvcc does not build: "This box's compiler does not build for <arch>."
  (`guest_arch_unbuilt`, `validate.compile_arches`, asked once in the serve;
  when nvcc cannot say, the compile decides). Dispatch checks the body,
  once, since every transport reaches the op through it, and answers a refused
  body before it takes a slot. It runs on two slot lanes of its own (`@guest0`
  first, `@guest1` when that one is busy, and `@guest1` alone for inline SASS
  for the serve's own arch, below), or on an arch lane for another arch's
  inline SASS (below); a build waits 5 s for a lane and then hears "The
  preview's compiler is busy. Try again in a few seconds." (503). A build whose
  worker dies in it runs once more on a fresh worker when the one that died had served an
  earlier build (which points at what it kept, not at this source), only
  within 30 s of its start, and never for content a worker died in before, so
  a source that kills its worker on purpose costs one worker, not two.
- **The serve's memo** answers a build of the very same content again, with
  no worker: dispatch keeps each whole reply as JSON, keyed by the source, the
  split, the unroll mode when there is one, the arch the build compiles for, the flags and the build memo's request-free
  inputs (`buildmemo.static_material`: the compilers', nvdisasm's and the
  header libraries' identities, the toolchain's environment and the package's
  code; nvcc's dry run writes a temp dir of its own, which its tools may write
  outside a build too, `toolbox.tools_write`), and a fingerprint of every
  file in the include trees a guest source's compile searches, the toolkit's
  and the host compiler's, by path, size, mtime, ctime and inode
  (`guest_build.header_fingerprint`). That walk
  of about 8,000 files takes about 55 ms, so it is taken once per process (a
  guest worker's at its start, the serve's at its first guest build) and
  again by the serve at each maintenance turn while visitors build
  (`guest_build.upkeep`), so a header edited in place moves every key within
  10 s; dispatch hands the serve's fingerprint to the worker, which takes its
  own again when the two differ. Dispatch takes a build's key once, before the
  build (`guest_build.remembered`), and keeps its reply under that key, so a
  header that moves while the build runs never files the old program under the
  new key. A serve no visitor uses reads none of the
  key's inputs at its upkeep. When the toolchain's environment adds an include
  directory (`CPATH`, or `-I` in `NVCC_APPEND_FLAGS`), whose files no key
  holds, nothing is kept. An entry goes once no build has used it for 13.5
  minutes (`serve_mode.LastUse`, swept at each maintenance turn and at each
  lookup), so it is gone within the 15 minutes the owner set, and an hour
  after it was made however often it is used, since the serve outlives every
  worker. One rule decides what is kept (`guest_build._keep`): only a reply
  every part of which is whole, never a compile error, refusal, timeout or
  failure, nor a reply that depends on timing or load (a quick split that was
  cut, failed, or whose own split did not compile or list, each of which
  answers phase A with `split_skipped` saying why), nor one whose listing came
  back without its flow and liveness. Each hit is a fresh copy whose `stages` is
  `{"memo": true}`. An inline-SASS build is its worker's to remember (below).
- **The guest workers** serve visitors' builds one at a time. Each is forked
  from the serve's warm parent, which never reads a visitor's bytes, ahead of
  the build it serves: on a serve that keeps the guest lanes warm
  (`guest_lanes_warm`, the guest serve), each lane gets one as soon as it has
  none, and on any other serve a lane forks at its first build and its idle
  worker retires after the lanes' usual 15 minutes. An idle worker 55 minutes
  old is renewed, one a maintenance turn, its replacement forked before it
  goes (`worker_pool.tend_guest_lanes`); no build starts on one 58 minutes old,
  which both the serve and the worker check; and its own alarm ends it half a
  minute before an hour, so nothing that read a visitor's bytes lives an hour.
  At its start, before any thread, it takes `SCHED_IDLE` at nice 19, which
  `RLIMIT_NICE` (0, 0) keeps it and its compilers from leaving
  (`guests.lower_priority`), and marks itself a guest worker, which is the
  only thing that turns these rules on, so a signed-in person's worker is
  unchanged; it dumps no core and is not dumpable (but in the guest serve,
  whose NVRTC server takes each build's channel from it by `pidfd_getfd`, and
  where Landlock's ptrace scoping keeps every other serve and the other worker
  from its memory), takes a umask of 077, may map 1 GiB more than it started
  with (1.25 GiB more again when it was spawned without the scheduler,
  below), and keeps its nvdisasm memo to 16 MiB; in the guest serve it then
  takes its own layer over its scratch root (`guests.confine_build`); past 256 MiB of private memory after a reply
  (more than it held after the build that loaded a scheduler, in a worker that
  loaded one itself), it ends before it takes another build, its lane forks a
  fresh one, and the serve's next maintenance turn removes its scratch root,
  as it does for a worker its alarm ended. What it keeps across builds in RAM
  (the nvdisasm memo, and the tables of inline SASS below) drops what no build
  has used for 13.5 minutes, swept before each build and at each wait for a
  job. The op log
  keeps a failed build's code, never its words, which may quote the source.
- **Each build** runs every compiler under the tool sandbox (`toolbox.py`) on
  every serve, whatever the serve chose for its other workers, because a
  toolkit header's computed include can be aimed by the visitor's own macro at
  any file: the compiler can open only the toolkit, the system's compiler
  directories, the worker's scratch root and `/dev/null`, so no device that
  never stops giving bytes (`/dev/zero`, `/dev/urandom`; `toolbox.DEV_FINITE`).
  Each compiler nvcc starts also takes at most the very busy box's memory
  (2 GiB of data, `box_level.COMPILE_LIMITS`), on every serve, and the NVRTC
  server holds a memory budget of its own; a compile past either reads its
  limit as a compile-only build's, never as the box's level. Every child a
  guest worker starts runs under the compiler guard (`toolbox._guarded`),
  which refuses `setsid` and the like, keeps every signal of the child's
  process group inside the group, and ends the group with the child or with
  the worker process (not with the thread that started the child), and a
  child still running when its build ends is stopped then
  (`toolbox.stop_guarded`), so no process a build starts outlives it but the
  ones the worker keeps for its later builds: inline SASS's `sass serve`
  engines and nvdisasm pipe daemons (`guest_build._kept_children`). A child
  the worker forks itself, the quick split's parse below, and each compile in
  the NVRTC server can start no process at all
  (`rsi_core.speculate.forbid_new_processes`). A build keeps nothing on disk:
  it compiles in a directory of its own under the worker's one scratch root,
  everything in which goes before it answers (`toolbox.remove_tree`; should
  anything stay, or a child have been running, the serve retires the worker),
  and writes no product memo and no nvdisasm store row. The root stays for the
  worker's life, so the tools' sandbox, and the nvdisasm pipe daemons it keys,
  are the same for every build; only inline SASS's word calls use those
  daemons (one started cold took about 0.3 s a build), and a plain build's
  listing of its cubin always runs cold. Inline SASS's dump bundles are in no
  file, but in the worker's RAM (below), so a build's tools cannot change
  them. The serve removes a retired worker's root however the worker
  ended, and a guest worker's start removes the roots a serve that died left. A build stops at 20 s, and its op's
  hard timeout is 60 s. A build its 20 s wall clock stopped reads "Hit the
  20-second limit. Build again." (`guest_timeout`), which names the limit and
  the next step on its own, with "This preview gives a build 20 seconds. A
  busy server or heavy code can need more." as its help tip. A build that
  runs on to the hard timeout reads "The preview's compiler is not answering.
  Try again in a few seconds." (`guest_serve_unavailable`) from the people
  front, whose own 60 s wait for the reply (`guests.HOP_TIMEOUT_S`) starts
  before the op's clock and so ends first.
  "off" is basic lineinfo, the
  build's first phase (nvcc's statement lines, no PTX). The reply is `{ok, view, split, split_skipped,
  stages}`; a compile error is `{ok: false, stage: "compile", error, stderr}`,
  and its messages name no server path: the file is `kernel.cu`, a library
  header is named by its label (`thrust/mr/memory_resource.h`), and any other
  absolute path reads "(a path on the server)". A file the compiler could not
  open "cannot be opened in a compile-only build", whatever the reason, since
  "Permission denied" against "No such file or directory" would tell a visitor
  which paths exist; a fatal error for another reason, such as a full disk,
  keeps its words. A failure of the server's own (an exception, a worker
  that died) reads "The preview's compiler failed on this build. Try again in
  a few seconds." (`guest_failed`), and the serve's log keeps its words.
- **Quick split.** "quick" is S5's quick build of phase A's cubin
  (`pipeline.quick_split`): each SASS row sits on the
  sub-expression where one compile of the all-split tree made the same
  instruction, and on nvcc's statement line elsewhere (`plain`). Its split side,
  the parse and emit of the split tree, the split's compile and its listing,
  starts with phase A and runs beside it (`guest_build.quick_split`), so the
  build takes the longer of the two, not their sum; the cubin is read once
  phase A has written it (`original_ready`). The side is cut once phase A is
  ready and has waited for it twice as long as phase A took (0.5 s at least,
  `QUICK_WAIT_S`), so a quick reply takes at most three times phase A's time,
  and at the build's 20 s. An earlier cut at 0.5 s of phase A's compile fired
  on half of gemm_rb's builds on a limited guest, and since a cut reply is never
  kept, an unchanged build there rebuilt every time (1,994 ms against 289 ms
  signed in), so it went. A
  cut holds from then on (`stages.quick_cut` says which and when), and phase
  A, which is ready, then answers, with
  `split_skipped` saying why ("The quick split took longer than this preview
  gives it"), never a timeout. It answers the same way when the side failed,
  or when its own split did not compile or list (`quick_fallback` on S5's
  artifact): "The quick split did not finish". The status line adds that each
  row links to its statement, and the memo keeps none of them. In one
  measurement the side's work after phase A took 0.15 to 0.83 s, where
  phase A took 0.59 to 1.61 s, at most 0.8 times as long, so a fixed 0.5 s
  after phase A would have cut 7 of its 24 quick builds, and this rule cuts
  only a side far slower than any of them.
  The libclang parse is the one parser of native code a visitor's text reaches,
  so it runs in a child the worker forks for that build
  (`verify._tree_in_child`, `rsi_core.speculate.json_in_child`), which shares
  no open file with the worker but its answer's pipe and sends the emitted tree
  back as plain JSON, which the worker checks only by building the split from
  it. A parser the source took over can so change nothing the worker keeps for
  later visitors. The worker parses one public kernel at its start, before any
  thread or build, so each child inherits libclang loaded and the toolkit's
  header precompile found, which halves the child's parse (about 0.2 s), and
  the worker itself never parses a visitor's source. A personal template,
  which the guest serve forks from, holds that precompile for each arch of
  `GUEST_ARCHES` (`serve/zygote.py`, 0.9 s and 11 MB an arch at its start):
  a build keeps nothing, so a worker without one built it in each quick split
  of that arch, and the split side was cut.
- **Inline SASS for another arch.** The guest serve builds inline SASS for up
  to N arches beside its own, two unless the owner sets another number. Each takes an arch
  lane of its own (`@guest2` to `@guest6`, `lanes.GUEST_ARCH_LANES`), whose one
  worker forks at that arch's first build with that arch, starts its
  assembler, and loads its scheduler at that build (`_load_scheduler`, 5.0 to
  6.4 s, after which the worker holds 705 to 868 MiB), outside the build's
  20 s. It keeps it for
  later builds of that arch until its lane has been idle for the lanes' usual
  15 minutes, when the maintenance loop retires it under the lane's lock
  (`worker_pool.tend_guest_lanes`, as the idle reap spares the guest lanes the
  guest serve keeps warm), or until it is renewed at 55 minutes; the lane then
  holds nothing until its next build, which loads the scheduler again. A build for an
  arch no lane holds takes an empty lane, else the idle lane built on longest
  ago, whose worker retires before the new one forks, only once idle, under
  the lane's lock (`guest_build.arch_lanes`,
  `worker_pool.guest_arch_worker`); a retire that fails refuses the build as
  busy and forks nothing, and its worker stays on the lane, serving its arch
  unless it outlived its kill. With every lane busy a build waits
  the usual 5 s and hears the guest lanes are busy. While a build waits for
  its scheduler the page reads "Loading the sm_89 scheduler…", with "Loading
  this arch's scheduler takes about 5 s, once; later builds are quick." on
  hover: its status ask (`POST api/guest_status`, `browserkernel.js
  status`) reaches the front, which asks the running guest serve on the same
  path (`guests.GuestServe.loading`, `guest_build.loading`: an arch lane busy
  on a worker that has answered no build yet).

  The worker loads the scheduler only from a fast-load cache, because a guest
  worker may write none, and a cold build that may not write its entries took
  41 to 165 s in the jail, past the op's 60 s. So a release that serves guest
  builds bakes the guests' folder, `<release>/guest_sched` (`serve/guest_sched.py`
  `bake_archs` names what goes in it), outside any jail before it serves: every
  arch of `GUEST_ARCHES` and the box's own, after which its files are 0444 and
  the folder 0555. The release's environment names it:

  - `KSCOPE_GUEST_SCHED` — the release's guests' scheduler folder by its real path, set only where the release has one; the guest serve takes it only once the bake has left it read-only (`guest_sched.folder`).

  The guest serve then sets `SASS_SCHED_FASTLOAD_DIR` to the folder for itself and every
  process it forks, so each fast-load lookup reads there, and its jail grants
  the folder read-only and leaves out the scheduler bundle's own `_fastload`
  (`guests.GuestServe.read_roots`), which other processes write and which
  holds the row reader's answers, row text that some process read. It also
  drops the row readers it inherited from the warm template it was forked
  from, whose answers came from that `_fastload`
  (`resident.forget_row_readers`), so its own readers open their answers in
  the folder. Nothing of a person's is in the folder, because every entry
  derives from the release's bundle, schemas and code. A release without a
  complete folder leaves the guest serve reading the bundle's `_fastload`, as
  before the folder existed.
  Where the cache the guest serve reads holds no tables for that arch
  (`resident.fastload_ready`, which builds nothing), the build answers at once,
  before any load or compile: "Inline SASS for sm_89 unavailable here."
  (`guest_arch_unprepared`), with "This server lacks sm_89's scheduler tables.
  Plain CUDA still builds for sm_89." on hover. With N at 0, inline SASS for
  another arch reads "Inline SASS builds only for this box's arch, sm_120a."
  (`guest_inline_sass_arch`). Only the guest serve that the people front starts
  takes arch lanes (`personal_backend.py`), so a serve without that front, such
  as a plain `lineinfo-split serve` or the one the preview's build tests run
  against, answers the same for any N. N is the owner's one setting:

  - `KSCOPE_GUEST_EXTRA_ARCHES` — how many arches beside the box's own a visitor's inline SASS builds for: 0 to 5, or `all`; unset, 2. The front cuts it to what the people's memory cap can spare, and logs it.

  Each arch adds `person_cgroups.GUEST_ARCH_MEM` (2,048 MiB) and 64 tasks to
  the guests' cgroup. A lane's worker and its children came to at most 1.85e9 B
  through a first build. The front
  takes the lanes' shares out of the people's cap at its start, whether the
  lanes are live or idle, as it takes the guests' own 2,560 MiB, and keeps the
  largest N whose share still leaves the people as much
  (`guest_arches_fitting`); it never turns visitors' builds off for N. On a
  box whose people's cap is 32 GiB, two lanes leave the people 26,112 MiB.
  A plain build of any arch never takes an arch lane and never waits for a
  scheduler, and every other serve keeps N at 0
  (`LiveServer.guest_extra_arches`).
- **Inline SASS.** A source with `__sass__` blocks for the serve's own arch
  builds on `@guest1` alone, whose worker starts the assembler's engine at its
  start, and again,
  on threads, as each such build arrives, with the nvdisasm pipe daemon the
  assembler's oracle check calls, so phase A covers a cold start after a quiet
  spell (`guest_build.warm_engines`). The build runs the pure steps of a
  person's inline-SASS build in order, sharing their code
  (`guest_build._inline_build`): the pre-pass's rewrite of the one file
  (`inline_sass_build.rewrite_file`), phase A of the marked bytes, the
  authored text back on the artifact (`inline_sass_restore_view`), the patch
  with its oracle gate inline (`driver.match_and_patch`), in the preset the
  warm parent loaded for this serve (`sched_setting.warm_preset` of its data
  directory, so a visitor sees what a signed-in person's default build shows
  there, whatever `sched_default` the serve's settings name), and the analysis of the patched
  bytes on that artifact (`edit._snapshot_cubin_variant`, given the artifact
  instead of reading `data/<name>.json`). After its rewrite it refuses, in one
  sentence each, more than 8 blocks, more than 256 body rows, and a block's
  `sched(...)` of another preset; a server without the patch chain or the
  scheduler's data answers "Inline SASS is not available in this preview: this
  server has no scheduler data for it. Plain CUDA still builds."
  (`guest_inline_sass_off`) before it compiles, and only its log says why. The
  analysis's liveness listing of the patched bytes runs beside the oracle
  gate, and `stages.patch` names every step, the EXIT drain check
  (`exit_drain`) included. That check, and the view's listings of the patched
  bytes, are derived from the gate's listing in the worker's RAM memo
  (`nvdisasm.stored`), as a signed-in build's are from the store, so neither
  runs nvdisasm again (it cost a guest about 0.4 s). Each step from the patch
  on first checks the build's 20 seconds (`guest_build._in_time`), the retry
  of a dead engine included, so a late build answers `guest_timeout`. The
  engine's own refusal is `{ok: false, stage: "inline-sass", code, error,
  line}`, its words with no server path. A worker that was spawned while the
  warm parent was not ready, or on a serve whose warm parent is off, holds no
  scheduler: its first inline build loads one before the build (about 4 s and
  1.1 GiB, which its limits leave room for when the scheduler's fast-load cache
  holds the arch's tables), and the worker keeps it, so that build is slower.
  Where the release baked the guests' folder (above), that cache is the folder,
  which holds the box's own arch too. Without it, a worker whose cache lacks
  the arch's tables never builds them in its own heap: the build
  answers `guest_arch_unprepared` at once, as for another arch (above), and
  plain CUDA still builds. A guest serve
  forked from the people front's cold template holds no scheduler, so a
  request that would start the guest serve waits, as a person's start does,
  while the people front's warm template still warms after a restart, at
  most 60 s (`people.PersonalFront._template`). Meanwhile the page asks
  `api/guest_status`, which the front answers itself
  (`guests.GuestServe.starting`), and says "The compiler is starting after
  an update. Your build runs as soon as it is ready." (`liveedit.js`
  `guestBuild`). Only after the warm template failed or outwarmed that wait
  does a guest serve fork from the cold one. Its
  inline builds then answer "Inline SASS is not available in this preview: its
  engine did not start on this server. Plain CUDA still builds."
  (`guest_inline_sass_off`, with the missing part as `cause`), and plain
  builds work. Once a new warm template is ready, the first visitor's request
  that finds no other one on its way to the guest serve replaces it with a
  fork of the warm one (`guests.GuestServe._serve`). cuda-edit runs under the tool launcher in a guest worker
  (`toolbox._trusted_set`), since it parses a cubin a stranger's source made.
  The view carries the blocks the Source pane draws (`inline_sass`: each file's
  spans, their ids and edges, the glue and binder keys) and `patched`, which
  tells the page its rows are the patched program, so it hides no marker loop
  (`app.js` `inlineSassBuild`).
- **The worker's memo of inline builds.** The serve's memo cannot name the
  engines an inline build reads, so its worker keeps its own, as plain bytes:
  each reply, keyed as the serve's are (above) and by the preset and the
  engine's, cuda-edit's, the schema's and the scheduler bundle's files'
  identities (`guest_build._inline_tools`), which answers an unchanged build;
  and each
  phase A, its artifact taken before any later step changes it and its cubin,
  keyed by the marked bytes, so a body-only edit, whose marked bytes are the
  same, compiles nothing and reads a fresh copy. Two visitors whose sources
  share a marked twin each get their own bodies. The dump bundle cache keeps
  its bundles, keyed by the base cubin's bytes, in the worker's RAM, each as a
  tar of its files (`patch._GUEST_BUNDLES`, at most 4 and 16 MiB), rather than
  in the build's own memo directory, so a body-only edit restores the first
  build's dump instead of running it again, and no tool a later build runs,
  nor the quick split's parse in its child, can change a kept bundle. That
  cache, the match cache and the engine
  client's memo of assembled lines (`sass_client`) also drop what no build has
  used for 13.5 minutes in a guest worker, and each sweep there clears the
  `functools.lru_cache` memos of SASS text, which cannot stamp their entries
  (`serve_mode.clear_at_sweep`), so they last one build. The engines
  themselves park after 5 idle minutes, and nothing they hold outlives the
  worker's hour.
- **On a plain serve** the op is for loopback use and tests. The protections
  that matter for strangers are those of the guest serve a personal install's
  people front starts: its namespace view, its cgroup, its filter and its own
  Landlock layer. A serve that runs nothing (`--no-allow-run`) refuses it, as
  it refuses every build, though its hard timeout is the 60 s of the ops that
  run nothing on a GPU (`op_table._op_tier_kind`).
- **The view** is `src/lineinfo_split/artifact_view.py` `view_of`: a closed
  projection of the build that keeps only the keys the Source and SASS panes
  draw from (the files, the split's parts, each function's split and plain
  lineinfo rows, attribution and flow, and an inline-SASS build's blocks), so
  no server path, register map,
  latency model, PTX or note reaches the page, the proof's note included (the
  view keeps whether the proof held). Every record in it, at any depth, down
  to a row's inline frames and a flow's blocks, keeps only its listed keys,
  and any other value is kept only when it holds no record; a line, column,
  offset or row index is kept only as a whole number. A share link stores the
  same shape.
- **The browser-only kernel** (`webui/browserkernel.js`, `KBrowserKernel`)
  shows the view. It loads under the reserved subject `in_browser`, which no
  kernel may take (`names.py` `RESERVED_NAMES`, with its working copy
  `in_browser_live`), so the page answers every request that names it, in
  the quiet line's words, and none reaches the door. It is never remembered as
  the last kernel, the address keeps naming the kernel the visitor came from,
  and the PTX pane says "Not part of a compile-only build."
- **A compile error** marks the editor and fills the status line and the
  Execution pane through the build's usual error path (`livestatus.js`). Build
  with an empty editor says so in the status line and sends nothing.
- **The source** is kept in this tab per kernel (`ks:guest-source:<kernel>`
  in `sessionStorage`), never in a cookie, which would go to the server with
  every request, and never in `localStorage`, where the next visitor in the
  same browser would read it, since every visitor is the same one to
  `personstore.js`. Each edit is kept as it is made. After a reload, and each
  time the visitor opens that kernel again in the tab, it comes back as an
  unbuilt edit, a cleared editor included; a new tab starts from the example.
  Text
  typed while a build compiles stays an unbuilt edit over its view. After a
  build that compiles, the Source pane and the Editor pane each keep the
  caret, the selection and the scroll they had, if they still show the same
  text; an Editor pane that showed a library header shows the main file
  instead (`liveedit.js` `guestBuild`, `srcview.js` `holdView`). Back on the
  kernel a build came from, its status line reads "edited" over the kept
  edit, or "Ready", and never the build's stopped clock (`liveedit.js`
  `guestBuild`, `selectDocument`).
- **Every other action** asks to sign in, Run included.
- **A share link** (`#share=<id>`, `webui/share.js`) opens in the same mode,
  seeded with the shared view in place of the example kernel and with the strip
  "Shared link · <name> · expires <date> [×]", which stays through a build. A
  one-file share is editable and Build compiles the visitor's edit, whose
  source is kept under that link; a
  share of several files asks them to sign in, because a guest build compiles
  one file. On a first visit the Welcome explains the mode in the Guest
  section where the account choices appear, or in the compile-only note.
- **Where it runs.** On a self-host install with `--preview-builds on`, the
  door forwards a visitor's build and the two SASS columns, signed as a
  visitor of their network, and the people front relays them to its guest
  serve (`serve/guests.py`), a serve of its own with no store, no KernelBox,
  a home on tmpfs and the three paths alone. A box that cannot jail it
  refuses every build with 503 `guest_builds_off` and the sentence "Builds
  are off in this preview.", which the status line shows; the reason goes to
  the front's log. The jail is `serve/guests.py`'s, with the person jail's
  layers.

## A person waiting for a seat

The front door lets at most a set number of signed-in people work at once
(`studio/cloud/door_room.py`). A person without a seat who loads the workspace
gets this same demo, and the door stamps its shell `data-kg-line="1"` beside
`data-kg-preview="1"` (`door_preview.py` `Snapshot.in_line`), with the person's
id as `data-kg-line-person` (`door_preview.for_person`), which keeps the
browser storage theirs and names whose tab it is for the presence ping
(below). The page is a preview
in every way described above, and `webui/line.js` (`window.KLine`) adds the
line to it. Two things differ. The browser storage stays the person's
(`personstore.js`): what their workspace stored is kept, though the demo stores
none of it and opens none of their databases. And the person is signed in, so
the quiet line and the Welcome's preview note say the door's words for them,
with no Sign in or Register. The door puts those words on the page's `<html>`
tag (`data-kg-line-quiet` and `data-kg-line-welcome`), so they hold from the
first pane, before the page has asked the door anything. The preview's own
sentences that the page scripts hold, such as the Build button's tip, have a
version for a person in line too, which says what opens once they have a seat.
Each script picks it while `KLine.on()`.

The page asks the door where the person is, `GET <door root>/_kg/line`, and
shows the answer in the line's box over the demo, in the same dialog frame as
the sign-in dialog. The box opens at the first answer and again whenever the
state changes, and the person may close it. Its words are the door's: the
title, the text and, at a turn or after a lost seat, one button whose press
the page sends back as `POST /_kg/line` with `{"take": true}` or
`{"join": true}`. The page writes no words about the line of its own, because
they all live in `studio/cloud/frontdoor.py` (`LINE_*`), the start of a turn's
tab title too (`tab`, `LINE_TAB`). The one exception is the design's: the
top-bar marker says "In line: 4" (`preview.js` `IN_LINE` and the door's
`place`). At other states the marker shows the door's title, and
pressing it opens the box again. One such state is `network_full`, which the
door answers a newcomer whose network already holds its share of the seats
and places (`DOOR_SEATS.md`, "One network's share"): the box says so, has no
button, and asks again every 20 seconds. In place of the sign-in dialog, an action the
demo cannot do opens the box, which says the door's `action` sentence while
the person waits and its usual words at other states.

The page asks again after the answer's `again_s` seconds, and while the tab is
hidden at most once a minute, which is inside the two minutes the door keeps a
place (`door_room.LINE_KEEP_S`). It asks at once when the tab is shown again.
After a lost seat or a missed turn it asks once a minute. Those asks keep the
person away and never bring them back into line by themselves
(`door_room.Room.ask`), and the box shows it when their agent or another of
their tabs has.
There is one timer at most, so a press, an ask on show and a timed ask that
overlap leave one chain. An ask that fails, or has no answer in 15 s, keeps
what the box showed, adds the door's `lost` line from the last good answer,
and is tried again after 5, 10 and 20 s, then every minute. A 401 marked
`X-KG-Preview: 1` returns to the guest IDE, and an unmarked 401 leads to
sign-in. When the door says `seated`, after a take or because
another tab took the seat, the page reloads and the door serves the workspace,
but a hidden tab only once it is shown, because the load counts as the
person's action and would keep a seat nobody is at.
The asks go around the preview's net (`KSession.raw`), which would stop the
POST. The door's own plain line page (`frontdoor.py` `LINE_HTML`), for a door
that shows no demo, follows the same rules.

A temporary account's line tab also tells the door it is still open, as the
studio's tabs do (`frontdoor.py` `Door._presence`), so the account goes 2
hours after its last action rather than 1. For a temporary account the line
answer carries `person` and `presence_s`, and the page then posts
`{"person": id}` to `<door root>/_kg/presence` every `presence_s` seconds,
visible or hidden. The ping is no action. It is bound to the person the page
was served for: `line.js` pings only while the line answer's `person` is the
shell's `data-kg-line-person`, and the door's own line page only while it is
the `PERSON` the door wrote into the page as it served it (`Door._line`). So a
tab left open from an account the browser has since left keeps nobody else's
alive. The ping stops for good at a 401, 403, 404 or 409, which say there is
no temporary account here to keep, or no door that takes a ping (one rolled
back to before it).

A seated person's page can lose its seat while it is open: their next request
gets HTTP 503 with `{"code": "in_line"}`. On a page that is not in line,
`line.js` wraps `fetch` before any module sends anything, reads only 503
replies (from a clone, so each caller gets its reply as it came), and reloads
the page once at the first `in_line`, so the door shows the demo with the box.
On a page in line, a read the demo does not hold gets the demo's own refusal
(401, `preview_sign_in`, or the 403 a gateway with a Basic login makes of it),
which the page shows as its quiet line in the door's words, and keeps for its
own API reads. A 503 `in_line` stays with its caller.

## Live temporary-account state and guest sharing

In the Welcome, **Guest (compile only)**, **Temporary Account (GPU)** and **Login** come first in the body,
above the film on every screen. The buttons share a row and stack on phones. Each has a short tip and
opens its explanation and action between the choices and the film.
Only one section opens at a time. The public invite bar and invite sign-up form still take precedence.
In the temporary account's section, **Start a temporary account** opens the same captcha
when the door requires it.
Choosing Guest, choosing Login or closing Welcome while the captcha loads or runs cancels the request.
See [Welcome](WELCOME.md#visitor-3-option-entry).
Visitors and temporary accounts can reopen the dialog with **Welcome** just left of `?`.
After **Log out and delete it**, the page returns to the door's root with Welcome open for the visitor.

The door lists the available films in `data-kg-film`. The **Overview** shows one row of play buttons
for the available cuts, **Chiptune** (`promo`) and **Not Chiptune** (`promo-plain`), near the bottom of
the poster. **Blissful Silence** starts the first available cut muted. The player lets visitors switch
audio or adjust the volume while watching. Each prefix starts three names of the form
`<prefix>.<16 hex>.<ext>` for the WebM, MP4 and WebVTT files. The **Tutorial** (`welcome`) has one play
button and a disabled **Next** arrow that says **(coming soon)** underneath. When both stages are available,
the **Tutorial** arrow goes right and **Overview** goes back left. Only the tutorial remembers a playback time.

When the door stamps `data-kg-temporary="1"`, `preview.js` queries `GET api/visitor_state` at page load and whenever
the Welcome dialog or sign-in dialog opens (`KPreview.askVisitorState`). When temporary accounts are blocked by server
overload, full active seats, paused sign-ups, account caps, or low disk, both dialogs disable the start action.
Welcome shows the reason in the temporary account's section. The sign-in dialog shows it on hover.
Both work with `ui.tooltips` turned off.

When the door stamps both `data-kg-preview-builds="1"` and `data-kg-share-links="1"`, `preview.js` permits `"share"`
and `"label"` in `POST api/guest_build` (`KPreview.shares()`) and `share.js` shows the Source pane toolbar's **Share**
button (`#srcShareBtn`, `data-tb-prio="98"`), allowing compile-only visitors to compile and create 7-day public share
links without an account.

## Testing the page in preview

A test serve is a normal serve, so a browser test puts the page in preview the
way the door would: one Playwright route takes every request, stamps
`index.html`, fetches the serve's own status and fulfils it with `"preview":
true, "allow_run": false` added, and answers any read the test names with the
door's 401 `preview_sign_in` (a strict door refuses every `/api/` request but
the status). The same route logs every request that reached the network, which
is what the door would see, and can mount the page under a prefix. A test of
this kind checks the page's own
`KPreview.readForms` against the serve's key lists, then uses it to judge what
the page sent.
