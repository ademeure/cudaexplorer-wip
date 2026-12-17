# Loading and first paint

What the page shows from the first byte until it has settled, and the rules
that keep it from jumping. Owner files: `webui/loading.css` (the pre-boot
paint), and `webui/sassblocks.js` with the stylesheets that replaced the former
`style.css` (card heights).

## The boot sequence

1. `index.html` paints. Only the brand is final; `chrome.js`, `boundary.js`
   and `catalog.js` fill the header and `panes.js` builds the workspace.
   The page's own stylesheets and scripts come in packs, the head's and
   the body's three parts (`serve/shellpack.py`), each running its files
   one by one, so a cold load asks for the shell, the four packs, the cpp
   grammar and Monaco's files, about 17 requests where it asked for about
   230, and a warm one asks for no pack, since each is immutable under its
   files' token. The body's parts grow (about 1/6, 1/3 and 1/2 of its
   bytes, cut by `<!-- ks-pack cut` comments in `index.html`), so the first
   ones run while the later ones still come in, where one pack left the
   page idle until all 6.8 MB had come. A script that declares no global
   name runs as the code of a
   function in its pack, so the browser compiles it as it streams the pack
   in and keeps the compiled code for a later load (V8's code cache, which
   Chrome writes on a script's second load from its cache and reads from
   the third); the two dozen scripts that declare global names go in as
   inline scripts, as each file did before, and get no such cache. A pack
   is one script, so a file the browser cannot parse would stop all of it:
   each pack marks its tag as it ends, and an inline script after the tag
   writes the run's own tags in its place when the mark is missing
   (`shellpack.py FALLBACK`). A packed script comes with each line that
   holds only a `//` comment emptied, a fifth of the scripts' bytes, but
   for a licence's lines (`jscomments.py`); each line keeps its number,
   and the preview's builder checks the same emptying. When the source
   pane boots, `srcview.js` preloads all the files a first load of Monaco
   needs (`MONACO_FIRST`), so they come in one wave of round trips, not
   three. Monaco's first run is one task of about half a second on the
   main thread, so it waits for the page's boot. On a visitor's first visit (a preview page where this
   Monaco version has not run yet: localStorage `ks-monaco-ran`) its
   files come about when the boot draws the SASS rows, and it often ran
   first and held them back by that long. There the loader runs those
   files only once the SASS pane has painted its rows (`SrcView.sassDrawn`,
   from `app_sass.js`). Every other load runs them once the page has
   booted and painted (`body.ks-booted`): there its files are cached, and
   since the body's scripts came in ordered packs they ran between two
   packs and held the loading line back by up to 0.6 s on a return
   visit, while waiting for the SASS rows made Monaco ready 0.3-1.0 s
   later. Either way Monaco runs at once when the early view steps aside
   from the Source pane's text or refuses a key meant for the editor, when
   the Editor pane (which has no early view) shows, or when the page has
   no kernel (`SrcView.want`), and 3 s after `srcview.js` boots at the
   latest, booted or not. Until Monaco has started, the Source pane shows its text in the early
   view (`srcearly.js`), drawn as Monaco will draw it, and Monaco takes over
   on the same pixels ([SOURCE_EARLY.md](SOURCE_EARLY.md)).
2. The kernel list (`data/index.json`) and the subjects (`/api/subjects`)
   are asked for by `bootreads.js`, as soon as the page's nets are in place:
   the fetch choke point (`kssession.js`, which stamps the subjects read with
   the page's person), `kboxlink.js`, `readshare.js`, `knet.js` and the
   visitor preview's and waiting line's nets (`preview.js`, `line.js`). So
   the serve answers them while the rest of the page's scripts load and run.
   On a cold open that is about 400 ms in which the boot had asked for
   nothing: the body's scripts run as one long task, and `app.js` used to
   ask only at its end. The nets that load later (`buildprofile.js`,
   `signout.js`) see the boot's next read instead. `app.js` takes those two
   replies (`KBootReads.take`; a failed kernel list is asked again, a failed
   subjects read is final as before) and asks for the version catalog
   (`data/vindex.json`) and the trace catalog (`data/tindex.json`). Once the
   kernel list has landed, the boot names the kernel it will open from the
   list alone (the link's, else the person's last pick) and asks for that
   kernel's own rows of the subjects (`/api/subjects?file=`, the read a build
   makes in `app_nav.js` `loadSubjectRows`). It goes on with whichever lands
   first, those rows or the whole subjects list (`bootSubjects`): the whole
   list took 1.1 to 1.4 s on a store of about 2,100 kernels. It fills the kernel menu, then adds `body.ks-booted`
   (`reveal()`): at once, or after the waits below for a link that names
   another version or is edited while the boot waits.

   On the visitor preview the boot's first reads of each request (the kernel
   list, the subjects, the kernel, its patches, the patched rows and their
   columns) are answered from replies the preview builder wrote into the page,
   with no round trip (`bootreplies.js`, and "The boot's replies in the page"
   in [VISITOR_PREVIEW.md](VISITOR_PREVIEW.md)).

   While the kernel's own rows stand for the subjects, they say what the
   kernel on screen is and what the kernels they name are, and nothing about
   any other kernel, which may be archived or a project's. So the picker shows
   only a wait line ("loading the kernel list…", for the list it shows) and
   no row or footer action; the breadcrumb's menus and the command palette
   offer only the kernels those rows name (`subjectsName`; the phone's native
   kernel menu lists every kernel, grouped as those rows can); and a click on
   the target menu is noted for the first-open hint, which only the whole list
   carries, so that hint's colour lands a moment after the menu's face. A link
   edited while the boot waits is read again with the whole list (and the
   version catalog, if it names a version). After the boot, an edit of the
   link to another kernel (or a share link) and a navigation to coordinates
   those rows cannot place (another project's target, from the project pane)
   wait for the whole list (`wholeSubjects`): each claims the navigation and
   stops the load under way at once, as it would at any time, and goes on
   only if no other edit, navigation or explicit load came after it (an edit
   of only the pane meanwhile is the held edit's own; an explicit load begun
   under a held edit stands, and the address follows it). An edit of the kernel on screen
   or loading (its function, its version) goes on at once, as ever. The rows
   are stamped as a build's rows are, so the whole list, asked for earlier,
   never takes one back. When the whole list lands it takes their place, the
   menus and the open picker are painted again, the kernel on screen is
   announced again, with its project's files, if the whole list places it in
   another project, and a new person's starting kernels are followed
   (`wholeListLanded`, `keepListing`). If that read fails, or has not answered
   in 25 s (the boot note's own limit), and no newer read of the list is on
   its way (each gets 25 s of its own), the subjects are empty, as after a
   failed boot read, the waits above end, and the kernel on screen keeps the
   coordinates it opened under; a whole list that lands later still does all
   of the above. A boot that waits on an explicit load (`AppLive.loadKernel`)
   gives way to a navigation claimed while it waits for the whole list, and a
   new person's starting kernels are followed once (`keepListingOnce`). A link the list alone cannot name (a project
   target whose artifact the naming rule does not single out), a share link,
   a boot with no link and no saved pick (a new person's first open among
   them) and a cold serve's "loading" answer wait for the whole list, as
   before. A link naming another version waits for the version catalog first
   (below). Until then `main`, the pane bar and the variant banner
   are `visibility: hidden` (`panes_dock.css`, "boot reveal").
3. The boot then opens what it opens: the link's kernel, else the saved
   pick, else the default, or the welcome when there is none. The artifact is
   fetched (`loadKernel`), rendered, and its slow parts (patch history,
   pipes, stored trace, profile) arrive.

The version and trace catalogs take no lease on a kernel's family
(`items/views.py:render`), so another person's build or delete, which holds one
family exclusively, never makes them wait. The boot still
waits for neither unless a link names another version (step 2), because the
menu and the kernel need only the kernel list, the subjects and the
artifact. Each late catalog repaints what is on screen when it lands:
`loadVindex` repaints its readers (the state bar, the crumb's version names,
the build chip, the variant banner, which says it is loading the base's
saved builds until then, and the working state through `kscope:working`),
and the trace catalog judges the trace of the function on screen again
(`app_traces.js traceCatalogLanded`), so its stored trace appears, or the
catalog's error.
Until the first trace catalog lands the CUDA trace tab says it is loading,
never "No CUDA trace", and the Overview draws no CUDA trace card, so nothing
there moves when it lands for a function with none (`noCatalog`). Trace
catalog reads install in the order they started (`loadTraceCatalog`), so an
older read that lands late never replaces a newer one's catalog or error.

The four reads run in the serve's main process under one GIL, so a read that
holds it long holds up the two the boot waits for. On a large store the four
once took 2.4 to 4 s together, against 0.6 s for the kernel list alone,
because two reads did most of their work again on every load: the version
catalog parsed every stored version document, most of whose bytes were the
`deps` lists of forced builds, and the subjects listing hashed every file of
every recorded tree. Now the version catalog parses only the documents it has not encoded before and counts a
forced build's `deps` rather than listing them (`versions.py`
`render_vindex`, `_catalog_row`), and the listing hashes a tree file again
only when its stat changed (`serve/tree_record.py` `stat_sha`, through
`rsi_core.identity.digest`). A write through a shared mmap can keep a file's
stat, so the checks that let a build, a trace or a run use a tree still read
its bytes. Each catalog response also watches the kernels it read, so that a
delete can stop it mid-send (`served_lifetimes.py:note_kernels`). That watch
is one statement of key reads, about 20 ms, where a scan of every lifetime head
per kernel once took 0.32 s of every catalog response.

A page opened at a link naming a version (`v=`) other than the one
`/api/subjects` gives its kernel cannot judge that version without the
version catalog, so its boot waits for the catalog before `reveal()`, as
every boot did before the catalogs came late. The "Loading CUDA Explorer" note
stays up and nothing opens. When the catalog lands, the link opens that
version read-only as a look, or the working copy when it names the working
version, and a catalog that never answers leaves the page on the note, after
the one reload below. A
project target's own URL names the version `/api/subjects` gives that
target, so it needs no catalog and opens at once, as every other link does.
After the boot nothing waits for the version catalog. A `v=` the page
navigates to while the catalog is still late (a link edited in the tab, or
CompileIQ's apply) gets what a page with no catalog gets (`app_state.js
applyHashExtras`). On a scratch kernel the working copy stays on screen, a
notice says the version cannot be checked, and the URL names what is on
screen, so Run runs what the URL names. On a project target, whose working
version `/api/subjects` gives, another `v=` starts a look, which reads the
catalog itself (`startLook`) as an `s=` link does: until that read lands the
working copy stays on screen and runnable under the link's URL, as it does
while any look's artifact loads. Reloading the page opens such a
link, because its boot waits for the catalog.
The boot has no state of its own after it opens something, so what a person
does while a catalog is late behaves as it does after any boot.

## The bytes on the wire

The packs, Monaco's files and the other text replies go compressed. A
browser that names zstd in its `Accept-Encoding` gets zstd: Chrome 123 and
later and Firefox 126 and later do, over HTTPS only. Every other browser
gets gzip as before, which means Safari and any browser over plain HTTP.
The serve makes zstd at level 9 (`serve/handler.py:ZSTD_LEVEL`), once per
file version and only when a client asks for it, which costs about what its
gzip does. The guest door makes it at level 19 (`door_preview.py:ZSTD_LEVEL`)
on a thread of its own once it shows a snapshot (`Snapshot.compress`), and
sends gzip until it is made. A guest's first visit once measured 4.50 MB as
gzip -9 and 3.56 MB as zstd -19. A page itself stays gzip, because a gateway
in front of the door or the serve may write into one and undoes only gzip to
do it.

## Rules

- **Before boot only the brand paints.** Every other header child is
  `visibility: hidden` (not `display: none`), so the booted header has the
  same boxes and the reveal moves nothing. One line, "Loading CUDA Explorer…",
  sits at a fixed position (`#ksBootNote`) and says "still waiting" after
  10 s. Three timers in `index.html`'s head put classes on `<html>`:
  `ks-boot-note` (250 ms, so a fast load never flashes the line), `ks-boot-late` (6 s)
  and `ks-boot-stuck` (10 s). `ks-boot-late` is the way out of a failed boot: the hidden
  header controls (help, settings) come back, so a dead page still has doors.
  These are classes, not CSS animations, because `style.css` turns every
  animation off under `prefers-reduced-motion`.
- **A boot that never finishes loads the page once more.** The boot's reads
  have no deadline of their own, so a read that never came back would leave
  the note up for good. A boot still
  unfinished 25 s after `bootnote.js` ran in the head reloads the page. The
  clock starts there, not at `DOMContentLoaded`, so a pack that never arrives,
  which holds up the parser, is covered too. A load that is itself a reload
  never does, so this cannot loop, and a person who reloaded by hand is not
  reloaded again.
- **A shell older than its files loads again.** A release that changes the web
  UI between a page's shell and its packs would hand the page files whose
  hashes its policy does not name, so nothing would boot. A pack URL whose
  token is not the serve's current one answers a few lines that reload the
  page instead, at most once a minute (`shellpack.py STALE_PACK`).
- **The retired desktop selects** (`.ks-kernel-native`, `.ks-func-native`) are
  hidden by static CSS, not by a rule a script injects.
- **While the artifact is on the wire** `loadKernel` raises
  `body.ks-loading-kernel`. The pane shows "loading SASS…" and its elapsed time
  through `elapsed.js:loading`. The overlay takes no layout space and keeps the
  same clock until the artifact and its columns have arrived.
- **The SM Latency Model (1 Warp) panel says it is loading** at once: a spinner, "Loading SM Latency Model…"
  and elapsed time from the first frame (`sasspipe.js` WAIT_WORDS; the count is text, so reduced
  motion keeps it). See "First look" in [PIPELINE_VIEW.md](PIPELINE_VIEW.md).
- **The SASS pane never claims "NOT in this cubin" while the patched rows
  are loading.** `applyPrePatchVeil` says "loading the patched SASS…" for
  that state.
- **A block card reserves its rows.** A card is built empty and its rows land
  over several frames, and the whole list is rebuilt on every phase of a
  load. Without a reserved height every card below the first moved each
  time (CLS about 0.9 over a cold load). `.sbbody` now has
  `min-height: rows x row height`: `sassblocks.js` writes each card's row and
  label count (`--sbr`, `--sbl`) and measures the row height once from a
  probe row in the first open card (`--sbrh`; measured again whenever the
  listing resizes, so a text-size change re-reserves). The count is the rows
  the fill will emit (labels past the cap are not drawn and reserve nothing),
  and `.sbbody` is `content-box` so its 6 px of padding is not taken out of the
  reservation. The reservation is a floor, so a taller row (a truncation
  line, diff rows) only grows the card. A re-render takes the last measured
  row height instead of measuring a probe row again.
- **The blocks view holds a few screens of rows.** A card fills when it comes
  within 800 px of the scrollport and empties again past 3,200 px, keeping the
  height its rows had (`card.style.minHeight`, from the observer's rectangle),
  so nothing moves; a fill or a fold lets go of that height. The card holding
  the pinned row or the focused opcode stays filled. A pane hidden at render
  gets its first 400 rows after 1.5 s. Callers that need a far row reveal it:
  `Panes.rowFor` fills its card, a part highlight fills the cards holding the
  part (`Panes.registerReveal`'s part revealer), Home and End fill the first
  or last card, and an arrow step off the end of a card fills the next shown
  one (`SassFlow.fillBlocksNext`). Before this, a timer filled every card 1.5 s after a render,
  which on the llama1b megakernel was 5,000 rows and 142,000 DOM nodes that
  every hover, click and scroll laid out.
- **A re-render of the same listing keeps its cards.** Pipes, marks, patches
  and layers arriving for the rows on screen re-render the listing; when the
  rows, flow, cap, diff layer and fold key are unchanged, the cards, rails and
  scroll place stay and only the filled cards' rows are rebuilt.
- **The cards have their final width from the first paint.** The block rails
  are SVGs whose width is their lane count, set when the edges are drawn; until
  then an SVG with no width is 300 px in a flex row, which squeezed the cards
  to about 80 px and wrapped every chip, then un-wrapped them a frame later.
  `renderBlocks` draws the edges once, synchronously, from the reserved
  geometry, and `.sbrail` has a 15 px default. A card head never wraps its
  id, count, loop badge or caret. (A permanent `scrollbar-gutter` on the pane
  was tried and dropped, because it cost 15 px at narrow widths, and the
  rails were the cause.)
- **The SASS pane's chrome arrives before the rows are seen.** The view strip
  (pre-patch | patched) keeps its row from the artifact's arrival on an
  inline-SASS build (`#sassPane.svs-reserve`, laid out but invisible while
  `[hidden]`). `sasscols.js:setPlan` reserves the column header synchronously
  before either renderer draws rows. Its labels can be measured in a later
  frame without inserting the header above an already visible listing.
  A null plan removes the header immediately for a listing without flow.
  The reserved strip is as tall as a populated one
  (one invisible option button of the same font and padding), so it scales
  with the text size. Both insertions used to drop the whole
  listing (CLS about 0.13 per load).
- **The SASS pane draws a listing once, with its columns.** A new listing (a kernel, a function, a
  rebuild, a patch's rows) is drawn only when its pipe, bank and ncu cells are known
  (`app_sass.js` `holdSass`; each column says what it still waits for: `Panes.pipesPending`,
  `SassBank.pending`, `NcuSource.pending`), and, for a live kernel, once the page knows which cubin
  it shows (`activeSassPending`: the first `/api/patches` answer, then the active patch's rows), so
  an inline-SASS kernel never shows its marker loops before its patched rows. The answers are asked
  when the rows are derived (`deriveSassRows`), so the serve models them while the page draws its
  other panes. While they are out, a rebuild of the function on screen keeps its rows, inert, for
  up to 1 s; another function hides the listing and its column header at once, keeping their boxes,
  and one dim line, "loading SASS…", shows its clock immediately. A column that is off, or
  does not apply to the arch, or is hidden by the pane's width, is neither asked for nor waited for
  ([SASS_COLUMNS.md](SASS_COLUMNS.md), "a column that is off"). A rebuild that
  keeps a scrolled listing waits for the whole bank answer because its first rows may be off screen.
  A build's phase A reply carries those answers for the listing it shows when the page asks for them
  (`columns`, `serve/reply_columns.py`), and each column keeps them under the request it would send
  itself (`app_sass.js` `takeSassSeed`), so a rebuild draws without another round trip.
  A refusal draws the column's `?` or words; 10 s is
  the way out when an answer never comes. The pipe column stays shown once a row's pipe is answered
  (`body.pipe-known` is no longer dropped per subject), and a stored profile landing in the Execution
  pane no longer makes the ncu column forget and ask again (`NcuSource.adopt`). The blocks view fills
  the cards in view in the render's own task: its observer reports after the next paint, which drew
  them empty for a frame.
- **The stale-trace note is out of flow.** `.pane-bar > .valstale` is
  positioned inside the pane bar's own row. It used to be a full-width row,
  empty most of the time, whenever a trace tab was open: a blank 22 px strip
  between the pills and the panes. Its visible words are short ("⚠ CUDA
  trace is stale"), and the explanation is its title.

## A rebuild draws each thing once

An edit, its build and the armed run after it used to repaint a dozen
elements through states that lasted a frame or two each. The rule is the
first-paint rule's twin: what is on screen stays until its replacement is
ready, and a box whose words change keeps its width.

- **The Execution results stay until the build's own run lands.** The build's
  saved version moves the working state, which drops every result that did not
  measure it. When the edit loop will run that build (a run or a timed run is
  armed, and the build, its inline-SASS patch, its loop or the run is still
  out: `outputpane.js runPending`, `LiveEdit.loopOpen`), the last run is held
  instead, marked "earlier build" (`HELD_RUN`, `earlierOf`). The new run
  replaces it; if the loop ends with none (`kscope:loop`), `settleHeldRun`
  drops it then. Before, the Overview read "No results yet." and then a
  stored run of another GPU for a few frames.
- **A state move keeps the stored recordings of another build.** A stored
  capture (profile, Warp timeline, SASS trace) that did not measure the last
  state is held until the new state's stored listing lands (`reconcileHeld`):
  it stays when the listing names the same run for its kind, else it goes. The
  listing's own cards and tab marks show the last read's "other build" rows
  meanwhile (`outputpane_traces.js prevOther`, `storedSummary`, `tabHas`,
  `lookTabMark`). A capture the last state measured still goes at once.
- **The CUDA trace card of another build stays through the reload.** A rebuild
  reloads the trace (`app_load.js selectFunc`) and judges it once the catalog
  names the new build (`app_traces.js updateWavePane`, `screen_unknown`). A
  trace drawn as another build's is another build's on the new build too, so
  its card and tab mark stay (`outputpane_traces.js showTrace` `held`) until
  that verdict, never drawn as "loading the CUDA trace…", then as this build's,
  then as another build's again. A trace of the build on screen still gives
  way at once.
- **The SASS header keeps its controls.** The edit toggle keeps the kernel's
  last `/api/patches` answer through a rebuild's pre-verify view, which reads
  none (`sasstextedit.js setKernel`, `refresh`), so bulk, copy, diff and the
  jump button do not slide 49 px left and back, and the SM Latency Model chip does
  not come out of the ⋯ drawer. The build chip dates a build of this page from
  its arrival until its version row lands (`app_load.js builtHere`,
  `sassarch.js`), so its time does not blank.
- **The split badge says "verifying" in the ✓ badge's box.** A view whose proof
  is still out (phase A, or a parts view with `upgrade_pending`) shows "…
  verifying" (below 1920 px the words are its title), never "SASS differs";
  the glyph sits in a 1em cell and the badge has the ✓ badge's padding
  (`#equiv .eq-g`, `.eq-pend`), so the proof landing moves nothing beside it.
- **The run row keeps its words, and stays busy from the build to its run.**
  The verb in flight is marked `aria-busy="true"` (the progress pointer; the
  busy word is on its hover and the verdict line), never relabelled "auto
  run…", which moved the seven verbs after it about 35 px and back
  (`launchpaint.js`). The armed fire holds the row from its start and hands the
  hold to the step's own in one task (`livearmed.js fireArmed`, `bridge`), so
  the verbs do not light up while the step waits for the SASS pane's run state.
- **The SM Latency Model stays idle while only the bank column asks.** Open and
  not yet used, the panel shows its hint while the listing's
  answer is out, not "Loading SM Latency Model…" (the bank column asks the same
  answer under the same key). The calibration badge keeps the last answer
  under the same arch and law while the new one is out: it is the law's, so it
  is the new listing's too (`sasspipe.js paintHead`). The global load box
  shows the page's own number (the viewer's, else the Default Estimate) and
  waits for no answer.
- **The H5 size shows once.** The reply's estimate holds the size's place
  unseen (`.op-h5size-est`) until the file's own read fills it
  (`outputpane_insass.js paintH5Store`); the buttons never wait for it. A
  failed read shows no size, and a 404 reads "file deleted".
- **The source footer keeps one build face.** Compile, proof, save and inline patch stages say
  "building…" in the same place. Stage details remain on the hover. The build and Execution totals
  show a quiet placeholder until the dispatch settles, then show their final number once
  (`livestatus.js`, `buildprofile.js`). An inline patch keeps the build face until its own result is ready.
- **The source keeps its last marks.** A build of the current text keeps the gutter heat, token tints and inline bindings
  until a verified mapping and any active inline patch can replace them together. Unbuilt edits clear
  those marks and label the other panes as stale. Source joins refuse dirty text and pending mappings
  (`app_source.js:sourceMarksPending`).
- **The SASS history chip keeps its place.** A rebuild keeps the last history text inert until the
  replacement history or inline patch arrives (`sassedit.js paintChip`). A different kernel clears it.

## Not done, and why

- The Execution pane picks its tab (Overview to CUDA trace) when the stored
  trace lands. It is a content swap inside the pane, not a move of the
  chrome.
- The GPU chip changes width when its probe answers ("probing…" to
  "H100 · modal"); the chip is right-aligned and the neighbours are flexible,
  so only the crumb's trailing space moves.
