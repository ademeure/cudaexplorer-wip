# The Welcome dialog

On a browser's first visit, CUDA Explorer opens Welcome unless the visitor
followed a shared link. The dialog introduces the tool to someone who knows
CUDA. Its text is the author's own, and reads top to bottom:
in a visitor's tab that can sign up, the sign-up form (below); what the tool
is, what this server offers and what is coming, signed by its author; in a
visitor's preview, what the visitor may do; the help links; the things to try
first, starting with the theme. Discover More covers picking a demo, the SASS
pane's columns, the SM Latency Model, the Tips switch and arranging panes. Good to
know follows in a person's own hosted workspace. With Discover More folded
the text fits a 1440 px tall screen. The header's `?`
menu has a **Welcome** row that opens it again at any time.
The command palette calls it **Welcome**. Visitors and people with temporary
accounts also have a **Welcome** button just left of `?`.

The dialog's **text is one section of one file**, the `# Welcome` of
`webui/first_words.md`, which also holds the About box's, the login page's and
the sign-in dialog's words ([FIRST_WORDS.md](FIRST_WORDS.md)). A release
changes that file and nothing else; no JavaScript, no image and no serve
changes. This page says how the Welcome is read, how to write it, and how to
redeploy the file alone.

## The pieces

| File | What |
|---|---|
| `webui/first_words.md` | the text, its `# Welcome` section: the ONE file to edit per release |
| `webui/welcome.js` `fetchDoc` | fetches `first_words.md` and reads its `# Welcome` section |
| `webui/welcome.js` | `window.KWelcome`: parse, render, when to open |
| `webui/welcome.css` | the look (tokens only, like `chrome.css`) |
| `webui/index.html` | the Help menu row `#ksHelpWelcome`, the header's Welcome button `#ksWelcomeBtn` and the two includes |
| `src/lineinfo_split/serve/server.py` | `KSCOPE_WEBUI_OVERLAY`: a directory whose `first_words.md` wins |
| `webui/welcome.js` "the film" | the player that the Overview and the tutorial share, with their posters, buttons and arrows |

All paths are relative to `studio/kernelscope/`.

## The public introduction

`first_words.md` may also hold a `# Public introduction` section, in the same format as the Welcome. It is the
Welcome of the public deployment, www.cudaexplorer.com. Where the file holds it, the Welcome's footer has a button,
**See public deployment's introduction**, that shows it in the same box, and a button there goes back to this
server's own Welcome (**Back to the self-hosted welcome**). The section is optional (`first_words.py` `OPTIONAL`), so
an operator's copy of the file from before it was added still reads, and its Welcome has no such button. The public
introduction belongs to another server, so it draws none of this server's guest bar, visitor choices or
temporary-account buttons, and its notice is styled as a statement of whose text it is.

## The file format

The lines under `# Welcome`, up to the next message's heading: front matter, a
line of `---`, then a small Markdown subset. A `#` heading inside the text must
not be one of the file's message headings ([FIRST_WORDS.md](FIRST_WORDS.md)).

```
id: source-1
title: Welcome to CUDA Explorer
update: show
---
Text. **bold**, `code`, [a link](guide.html).

## A heading
- a list item with a [link](guide.html#ops)

:::tooltips
The callout text. The buttons are added by the page.
:::
```

- `id` is the content version. Change it and the dialog is shown again
  (below). A file without an `id` gets one from a hash of its bytes, so any
  edit still counts as a new version.
- `title` sits on the left of the top bar. A last word in brackets (`Welcome to
  CUDA Explorer [BETA]`) is drawn as a small tag after it.
- The optional `notice` appears as plain text on the right, before the close
  button. At 1440 px the title and sharing notice share one line. At 390 px
  the notice moves below the title and the close button stays at the top right.
- Beyond paragraphs, `- ` lists and `## ` headings, the text knows a few more
  pieces:
  - `1. ` items make a numbered list.
  - `##+ Heading` starts a folded section: its heading is a button that opens
    and closes it, and it holds everything up to the next heading. Discover More
    starts open with a subtle outline around each transparent box. Other sections
    start closed. A redraw keeps each as the reader left it. A block's own heading may
    be `##+` too. A folded section whose blocks are all left out is left out.
  - `{small:words}` draws the words in a smaller, lighter type (in a heading
    too).
  - `{*:words}` draws a small `*` whose tooltip is the words, on hover, on
    keyboard focus and on a tap (a phone has no hover). Escape hides a shown
    tooltip before it closes the dialog, and a click elsewhere puts a tapped
    one away. A plain `*` in the text stays a plain `*`.
  - A line that is only `![alt text](welcome.png)` is a picture, centred,
    from a path beside the page.
- `update` is `show` (default) or `quiet`. It says what a returning user, who
  has seen an older `id`, gets: `show` opens the dialog again; `quiet` only
  puts a dot on the `?` button and the Welcome row until they open it. Use
  `quiet` for a small edit (a fixed link) and `show` for a real release.
  A rewrite may ship `quiet` too, so that people who closed the old text are
  not interrupted by the new one.
  Both settings open the dialog on a first visit unless a shared link or
  one of the options below suppresses it.
- Links: a path beside the page (`guide.html`, `guide.html#ops`), `http(s)://`,
  or `viewer:`, which is the SASS ISA Viewer: the setting, else the sibling on a
  gateway, else the URL the serve advertises (`Panes.sassIsaBase`, the answer
  every other ISA link gets). Where none resolves, a list item whose link is
  `viewer:` is left out altogether, because a bullet that leads nowhere is
  worse than none; the item returns on its own when the viewer is set while
  the dialog is open. Any other
  scheme (`javascript:`...) is dropped to its label. All links open in a new
  tab.
- `{gpu}` and `{arch}` anywhere in the Welcome name the GPU a visitor's preview
  offers to registered people: the door's `data-kg-preview-gpu` mark, shortened
  as the Execution line and the GPU chip shorten it (`Boundary.boardName`), and
  its `data-kg-preview-arch` mark. Words that promise that GPU are written as a
  part, `{gpu:...}`, which shows only where the door marks a GPU, and a bullet
  that is all such a part goes with it. So where no GPU is marked (a cpu-only
  box, no mark, or no preview at all) the Welcome's two GPU promises, a run on
  its GPU and the Execution pane's GPU, are left out rather than naming a GPU
  the studio does not have. The preview notes' "running, profiling
  ... need an account" and the Run bullet are not such parts yet. Inside a part that
  shows, a part in brackets that names an unknown `{arch}` is left out.
- Everything is HTML-escaped before the subset is applied: the file cannot
  inject markup.
- A `:::name` block is a callout. A block may open with a `## heading` line,
  which is drawn above it and left out with it. A blank line inside a note or
  a block that points at a place starts a new paragraph in it, as in the text;
  `:::register`, `:::preview`, `:::compile-only` and `:::theme` are one
  paragraph each, so there a blank line is a space. The blocks that point at a
  place on the page get a **Show me where** button at their top right, with
  the text flowing round it (below), and each is left out when the page has no
  such place:
  - `:::targets`: the header's target menu (on a phone, the header's kernel
    select). It is left out where that menu offers one kernel alone, as a
    preview of one example does, since there is nothing else to pick. The count is the header's kernel select's (`#kernel`), the
    kernels the page offers on every width; before it lists any, the block
    shows, and an open Welcome is drawn again once a kernel comes on screen.
  - `:::tooltips`: the header's Tips switch. The page adds a live copy of that
    switch (`KHelpTips.pill`: ? → on → off) beside Show me where (see below).
  - `:::columns`: the SASS pane's columns button. The text may draw the button
    with `{columns}`.
  - `:::perfmodel`: the SASS pane header's **SM Latency Model** button, which is off
    by default; the block is left out where the page has no such button.
  - `:::workspace`: Data & Privacy - Good To Know, folded. It is a card with a Show me where button where
    `/api/status` says this is a person's own hosted workspace (`workspace.policy` is `personal` and
    `workspace.shared` is false). A visitor of a door's preview, who is about to get such a workspace, reads the
    same words as a plain note, with "a set time" and "a set size" for the numbers the page does not know yet. A
    local serve and the owner's root draw none of it, because none of it is true there. `{idle}` and `{size}` in its text become that
    workspace's live idle window and data limit (`workspace.ttl_hours`,
    `workspace.max_mib`), in the words of the header's workspace popover
    (`wsdata.js` `hoursText` and `limitText`), so no number is typed into the
    file. They are the numbers the workspace item shows (`KWsData.workspace()`),
    which reads the status again on its own every two minutes; each status it
    paints (the `kscope:workspace` event) draws the block again when its words
    change. A local serve, the owner's root and a shared studio keep everything
    and show no such block. Its Show me where rings the header's workspace
    button.
  Any other `:::name` block renders as a plain note.
- `:::preview` is a plain note drawn only in a visitor's preview
  (`Panes.preview()`, true from the door's `<html data-kg-preview="1">` stamp
  before the status answers; see [VISITOR_PREVIEW.md](VISITOR_PREVIEW.md)), so a signed-in
  person never sees it. `{login}` and `{join}` in its text become the door's
  Login and Register links, drawn by `KPreview.linkHtml` in `preview.js` as
  the sign-in dialog draws them. Where sign-up needs an invite the visitor does
  not hold (`KPreview.byInvite()`), " and {join}" is left out and the note ends
  with the door's words on how to get an account (`KPreview.appendNotPublic`),
  so keep " and {join}" whole on one line. The rest of the Welcome stays as it is in
  preview: its steps read as a tour of what an account can do, and pressing
  one opens the sign-in dialog, which this note explains.
- `:::register` is the sign-up block, first in the text, drawn only in a visitor's
  tab that can sign up here (`KPreview.signUpHere()`: the door's preview stamp,
  and an invite the tab holds, never a door's open sign-up alone). It shows the door's
  word on the invite ("You've been invited by ann." and the places left where
  few are, or "Fewer than 10 places left." for the door's public invite once
  fewer than ten are left, whose exact count a visitor never reads), the
  block's own words, and the sign-up
  form, which is the door's
  join page in a frame of the same origin (`studio/cloud/_frontdoor_pages.py`
  `JOIN_HTML`, framed), so the one sign-up script runs it. The frame is made
  once the block is in the dialog and the page has loaded, and a body drawn
  again keeps the block in place, so the frame keeps what was typed. An invite
  the door said is used, expired, withdrawn or not valid gets the block's one
  line and no form. A tab that an invite's link has just landed in opens the
  Welcome whatever this browser read before (once per landing: the join page
  clears `kg_invite_shown`), and the top bar's Register reopens it at the
  block (`KWelcome.openSignUp`) until the person has an account.
- `:::compile-only` is the same note for a preview whose door lets visitors
  compile one file (`KPreview.builds()`, the door's `data-kg-preview-builds="1"`
  stamp): it is drawn there in place of `:::preview`, and says to paste a file
  of their own and press Build ([VISITOR_PREVIEW.md](VISITOR_PREVIEW.md), "Compile only"; the
  example builds as it is, its inline SASS included). Its text may hold several
  paragraphs, and words written as `{share:...}` show only where the door makes
  share links (`KPreview.shares()`, the door's `data-kg-share-links="1"` stamp).
- `:::theme` is a callout whose text sits beside a select of the Settings
  theme (`ui.theme`): every theme Settings offers, with the labels Settings
  gives them less "(default)" (dark, light, "paper (warm light)", "dusk (plum
  dark)", "ember (warm dark)", high contrast), then "follow the system". A choice there
  is the setting itself. The select follows a theme
  changed elsewhere (Settings, another tab). Where the block comes immediately
  before a bulleted list, it becomes the first bullet, as in **Let's explore!**
- `:::panes` shows on a computer and `:::panes-phone` on a phone or in a
  window 700 px wide or less (the page's mobile mode, one pane at a time,
  full window), so each says what that screen has. Both are drawn and the
  mode shows one, so a window that crosses 700 px with the dialog open
  switches them. The note about dragging the line between panes comes last
  in Discover More.
- Blocks follow the order in the file. The guest bar takes the preview note
  into its expandable section. Where the three account choices appear instead,
  the preview paragraph appears only in the Guest section and any invite
  instructions appear in the Login section.

- In a block, `{grip}`, `{maximise}` and `{columns}` draw those controls as the
  page shows them: a pane's grip and maximise buttons, and the SASS pane's
  columns button.
- At most 20,000 characters are read, and the serve ignores an overlay file
  over 64 KiB, or one whose messages do not all read.
- The front matter holds only `id`, `title`, `notice` and `update`. A block of
  other `key: value` lines above a `---` is ordinary text.
- A shortcut written for both systems in the text, `Ctrl/⌘+K`, is spelled for the
  reader's at render time, as the header gear's tip does: `Ctrl+K` on Linux
  and Windows, `⌘K` on a Mac (`KChrome.isMac`). The file stays readable as
  written, and the id is the front matter's, so the change reopens nothing.

A page that cannot fetch `first_words.md`, or whose file has no `# Welcome`
section: the dialog shows the built-in `FALLBACK` text in
`welcome.js` (the guide and Compare, nothing else) under the id `fallback`.

### The guest bar

Where the door holds a public invite (an invite link anyone may use, up to a set
number of places), a visitor's Welcome opens with one highlighted bar above the first
paragraph, below the film if it leads the text (`welcome.js` `guestBar`). It is a
`<details class="ks-wc-guestbar">`, closed at every opening of the dialog.

- Its closed line says what the preview is and that registering is free,
  such as "Guest preview: compile only · Register free for GPU access".
  Once fewer than ten places are left, the places follow under them, said
  approximately: "Fewer than 10 places left" (`preview.js` `publicSays`,
  its `few`). From ten places up the bar says no count, in its closed line
  or its opened words, while the sign-in dialog says
  "Fewer than N places left" at every count, N being the smallest multiple
  of ten above the places left (25 left give 30, 10 give 20). A visitor
  never reads the exact count or the limit, in the line, the opened words
  or a tip. "for
  GPU access" shows only where the door marks a GPU for its box. The second
  half is the register link itself, so a press on it goes straight to the
  join page, and a press anywhere else on the line opens the bar. Once the
  places are taken it says "Registration is full", and once the invite has
  ended with places left, "Registration is closed for now"; neither is a
  link.
- Opened, it holds the `:::preview` or `:::compile-only` note, which is then
  not drawn at its own place, so the notice shows once. Under it are the
  bar's own words: the Register link, which is the public invite's link, and
  Login. A full or closed bar offers Login alone and ends with the
  door's words on asking for an invite.
- The page asks the door about the public invite as it loads and at each
  opening of the Welcome (`preview.js` `askPublic`), only on a visitor's page
  whose door stamps `data-kg-registration="invite"`. The answer "off" or a
  refusal draws no bar, and the Welcome is then exactly as without this
  feature. A door too busy to answer (429 or a 5xx) or a lost connection
  keeps the last answer. A signed-in person and a person in line never see
  the bar.
- The bar's words are constants in `welcome.js` (`GUEST_BAR`), not blocks of
  `first_words.md`, because the text is fetched fresh at each opening while
  a tab keeps the script it loaded: a new block would show as a plain note
  in every tab still running the older script.

## When it opens

A shared link takes precedence over every automatic opener, including
`?welcome=show`, an invite and a late first-open hint. The page reads
`KSubject.parseHash(location.hash).share` on arrival, just as `app.js` does.
If the address contains a nonempty `#share=<id>`, that page stays quiet
even if the link expires or navigation changes the address. The visitor
can still press **Welcome**. Following the link alone leaves the Welcome
unread.

On an ordinary visit the page follows these steps.

1. The page fetches `first_words.md` uncached (`no-store`) as a page file and
   reads its `# Welcome` section, so a reload shows a new file and the visitor
   preview records it as the repo's own bytes (FIRST_WORDS.md).
2. The browser remembers the last shown `id` in `localStorage`
   (`ks:welcome:seen`). Opening the dialog by any route sets it.
3. After the page's `load`: no mark yet means open; a different `id` means open
   (`update: show`) or paint the dot (`update: quiet`); the same `id` means do
   nothing.
4. Private mode or blocked storage: it opens on every load, which is the safe
   direction.

A visitor who logs in, registers or starts a temporary account lands in the
studio's main page, or the line's demo while every seat is taken, and the
Welcome stays closed there. The new person's page wipes what the visitor
stored, but it keeps `ks:welcome:seen` (`personstore.js` `KEPT_FROM_VISITOR`).
In the visitor's own tab it also counts as a page session that showed the
Welcome, so a new person's first open (`KWelcome.firstOpen`) does not open it
either. Someone who never saw it as a visitor still gets it on their first
page. One case still opens it again. A browser that holds the cookie of a
deleted account gets its storage cleared by the door's reply to the next
sign-in. The page that starts a temporary account writes the mark back
(`PersonStore.holdVisitor`), but the door's own login and sign-up pages do
not.

After **Log out and delete it**, the door answers the temporary account's logout
with JSON. Once `signout.js` verifies the reply and clears storage, it replaces
the page with `OwnerLink.doorRoot() + "/#welcome"`. The fragment survives the trip
to the preview. `welcome.js` removes it with `history.replaceState` before kernel
navigation reads it and opens the dialog once, even if the visitor has seen it.
Reloading follows the usual first-visit rule.

### Test hook (an automated browser is left alone)

Every other browser test opens `/index.html` and must never meet a modal. So an
automated browser (`navigator.webdriver`) skips the dialog and dot by default
and leaves `ks:welcome:seen` alone. The following flags apply on ordinary visits.

| URL | Behaviour |
|---|---|
| `?welcome=auto` | the real first-run logic, even under automation (what the Welcome's browser tests use) |
| `?welcome=show` | open it now, whatever was seen before (support, screenshots) |
| `?welcome=off` | never open by itself, even for a human |
| `#welcome` | open once when there is no `welcome` query flag |

The menu row, the palette entry, the header button where shown and `KWelcome.open()` always work.

## The Welcome button

The header button (`#ksWelcomeBtn`) opens the same dialog as **Welcome**
in the `?` menu (`welcome.js` `wireWelcomeButton`). Everyone keeps the menu row.

- Visitors get Welcome on a stamped preview (`data-kg-preview="1"`), including
  compile-only mode. People waiting for a seat (`data-kg-line="1"`) are
  already signed in and get no button.
- A signed-in person gets Welcome only when the door reports `temporary: true`
  and no username. The button follows the `kscope:account` events from
  `signout.js` and `account.js` and disappears when the person sets a username.
  An invite alone does not qualify. Owners and local serves get no button.
- The footer points to **Welcome** at the top right when available and to
  **?** then **Welcome** otherwise (`paintHint`).
- The button keeps its **Welcome** label beside the info icon. The text and
  border use the accent colour. Hover fills the button and keyboard focus
  adds an outline. The Help row shares the heavier accent label and has
  its own hover and focus states. The header fits the button alongside the
  other controls (`chrome.js` `sizeHeader`).
- When the button first appears with Welcome closed, an accent glow pulses
  twice, for 1.2 seconds each time. Only the shadow changes, so the button
  stays in place and the phone header keeps its two rows. Shared links and
  browsers set to reduce motion skip the animation.
- Opening Welcome stops the glow immediately. An automatic opening, the
  header button, the `?` menu and the command palette all set
  `ks:welcome:opened` in `localStorage`. The button then stays still on later
  visits, even if the text changes. A content ID saved by an earlier release
  also counts as an opening. Until the browser remembers an opening, the
  glow can run once per page load.

## Show me where

Each pointing block's **Show me where** rings its place while the dialog stays
open, because a reader presses the first one before reading the rest. For
3.6 s (`KWelcome.flash.ms`) the backdrop clears, a ring pulses round the place, and the
dialog steps aside by the shortest move left, right, up or down that uncovers
it and stays inside the window. Where no whole move fits, it goes above or
below the place, made shorter (its text scrolls, as it always may), when that
leaves it at least 280 px tall (`MIN_H`); a phone's header control is ringed
this way. Where neither fits, the dialog fades to a trace instead. A polite live region inside the dialog
says what was ringed in one sentence, such as "Ringed: the SM Latency Model button
in the SASS header.", or "Ringed: the way to ..." while the ring is on what
leads to the place, and is emptied when the flash ends. The dialog's scroll and the focus on the pressed button
never move, and the page behind stays inert.

The flash ends after 3.6 s, at another Show me where, or at the reader's next
key or press:

| During a flash | What happens |
|---|---|
| A press inside the dialog's box (where it rests or is sliding to), while the dialog shows (not faded) | The press goes through, and the flash ends at its `click`, not at the press, so the dialog does not slide away from under the pointer. A press on another Show me where starts that one's flash. |
| A press anywhere else (the backdrop, the ringed control), or anywhere while the dialog is faded | The press only brings the dialog back. The flash ends, and that press's `pointerdown`, `mousedown`, `pointerup`, `mouseup` and `click` are swallowed in the capture phase, so neither the page's control nor the faded text is activated and the dialog does not close. The hold on that press ends at its click, 0.4 s after its release or a context menu, at once at a `pointercancel`, the same pointer pressing again, any key, the window losing focus or the dialog closing, and in any case 1 s after the press. Another pointer's press leaves it alone, and a click with `detail` 0 (a key or assistive technology) is never swallowed. |
| Escape | Ends the flash and does not close the dialog. While that Escape stays down (until its `keyup`, at most 2 s), its repeats and the dialog's `cancel` are refused, so holding it does not close the dialog. A second Escape closes it as usual. |
| Enter or Space on a focused Show me where | Ends the flash and does not start it again. The key is held the same way: its repeats are refused, and so is Space's `keyup`, because Space presses a button when it comes up; a modifier pressed meanwhile changes nothing. |
| A repeat of a held key | Neither ends nor restarts a flash. |
| Tab or any other key | Ends the flash, then does what it does. |
| A bare modifier (Shift, Control, Alt, AltGraph, Meta, CapsLock) | Nothing. |

A close by any route, or a reopening, ends a flash and also cancels a Show me
where that is still bringing its place out, so a late one draws nothing. Only
a press that both went down and came up on the backdrop closes the dialog, so a
selection dragged out of the text does not. `KWelcome.lastEnd()` says why the
last flash ended (`timeout`, `key`, `press`, `click`, `gone`, `close` or
`next`).

The ring is a fixed element inside the dialog, so it is in the top layer above
every pane and no pane's `overflow` clips it, and it follows the place's box on
every animation frame. Whenever that box or the window size changes (a pane
that settles, a drawer that opens, a resize, the ring handed to what leads to
the place), the dialog makes room again: it steps aside, stays put or fades,
whichever now fits. The choice depends only on the place's box and the window,
measured against where the dialog rests, so the same box always gets the same
answer and the dialog never swings between two. The dialog moves through its
insets, not a transform, because a transform would make it the ring's
containing block. Under `prefers-reduced-motion` the dialog snaps and the ring
holds still.

A redraw of the body while a flash runs (the SASS ISA Viewer found, a new person's
first open, a status that changes Good to know) waits until the flash ends.
When it runs, it keeps the reader's scroll and puts the focus back on the same
control in the same block (a link by its target, then its words), or on
**Got it** where that block is gone.

A place the page hides is brought out first, the way `app_nav.js` revealPane
shows a pane named in the URL: a hidden SASS pane is shown, another pane's
maximise ends, a phone switches its one pane to SASS, and a control a narrow
header folded into its ⋯ drawer pins that drawer open (`KToolbar.reveal`).
What was opened stays open after the flash, since the reader asked to see it.
Where the place still cannot show (no listing yet, so no columns header), the
ring goes round what leads to it: the SASS header's ⋯, the SASS pane, or the
pane's name in the pane bar. A place that leaves the page during the flash
(its header drawn again) is looked up afresh, and one that is hidden goes to
what leads to it only when the fresh lookup finds nothing that shows. While
the ring is on what leads to the place, the place is looked for every frame,
and the ring moves to it when it turns up. While
nothing of the place shows, the ring hides rather than marking a corner, and
the flash ends if nothing turns up. `KWelcome.pointing()` says what the
dialog points at and how it made room (`aside`, `faded` or `clear`).

## The films

The Welcome offers two cuts of the **Overview** and one **Tutorial**.
The door serves any combination of them from one folder. Each film has a WebM,
an MP4 and a WebVTT file. The door lists the files in that order for each
film, skipping absent films in the table below. Each name uses the first 16
hex digits of that file's SHA-256 digest. A partial set leaves the Welcome
without films (`studio/cloud/door_film.py`).

| Film | File name |
|---|---|
| Tutorial | `welcome.<16 hex>.<ext>` |
| Overview, Chiptune | `promo.<16 hex>.<ext>` |
| Overview, Not Chiptune | `promo-plain.<16 hex>.<ext>` |

- **The stage.** The Overview appears first when available. One low row
  of play buttons sits near the bottom of the poster, clear of the title.
  The available cuts appear in order, **Chiptune** then **Not Chiptune**.
  **Blissful Silence** always follows them and starts the first available
  cut muted. Each button is one low pill: a play disc, then the name over
  the length ("60s") from its cut's
  WebVTT cue. The tutorial keeps its single play button.
- **Overview audio.** The same choices stay in the control bar. The
  selected button is highlighted and has `aria-pressed="true"`. Click or
  tap a button, or Tab to it and press Enter or Space. Both cuts have the
  same picture and timing. Switching cuts seeks to the same time once
  the new metadata arrives and resumes only if the film was playing.
  A canvas holds the old picture until the new cut presents a frame at
  that time, the switch fails or eight seconds pass. **Blissful Silence**
  mutes the current cut without loading or seeking. Pick either cut to hear it.
- **Volume.** Both stages have a speaker button and a volume slider in
  the bar. The speaker mutes or unmutes the current film. Moving the slider
  also unmutes it, returning from **Blissful Silence** to the last sounding
  cut. The browser keeps the level from 0 to 1 in `localStorage` under
  `ks:welcome:volume` for the next film. Muting leaves the level unchanged.
- **The arrows.** When both stages are available, the **Tutorial** arrow
  points right and the **Overview** arrow points back to the left. Tab reaches
  the arrow after the play buttons. Enter and Space switch stages and keep
  focus on the arrow. The dialog announces each change. The tutorial also
  shows a disabled right arrow with **Next** above **(coming soon)**.
- **The poster.** The Overview uses the first available version. The tutorial
  has its own poster. A muted, paused inline video reads the first frame
  from the same WebM or MP4 as the player. It asks for metadata
  with `#t=0.001`, which stays in the browser. The door gets its usual
  same-origin GET for the named file, with no query or body, and accepts
  byte ranges. The stage shows `welcome.png` until the first frame loads
  and if it fails. The stage copies the first presented frame to a canvas
  and releases the decoder. If the copy fails or looks black, the stage
  shows the paused video instead. A poster failure leaves the play button
  and the count of failed plays alone.
- **Where it sits.** When the door holds any Overview, the stage leads the text
  on every window, below the three account choices and any section they open.
  Where the separate guest bar appears instead, it follows the leading stage.
  A thin rule separates it from the opening paragraph. With the tutorial
  alone the stage leads on a small window and takes the picture's place
  on a larger one. An Overview that fails still counts here, so the stage
  stays where the reader pressed Play.
- **Playback.** Reopening the Welcome on the same page keeps the selected
  stage. A reload starts with the Overview when available. Each version
  plays straight through from the start, without chapters or pauses. Its
  button gives the length in whole seconds under 100 s (`lengthWords`).
  Only the tutorial keeps a resume time.
- **A film that fails** three times loses its own button. The other films
  remain available. Starting a different film closes any film playing in
  Picture-in-Picture.

## The film

Where the door has the tutorial, the play button over its first frame
says "Tutorial · 5 min" for a five-minute cut
(`welcome.js` "the film"). The length is where the film's chapters file's
last cue ends, in whole minutes, the nearest and never 0, so a new cut says
its own length and no number of minutes is written in the code. The door
serves the film beside the page as three files, an AV1 WebM, an H.264 MP4
and a WebVTT chapters file, each named
`welcome.<16 hex>.<ext>` (`studio/cloud/door_film.py`). With no playable films
the Welcome shows its picture alone.

- **How the page learns there is a film.** The first opening of Welcome on
  each page checks for films. A preview page (`<html data-kg-preview="1">`) reads the file
  names from the door's mark `data-kg-film` and asks nothing for them, so the
  snapshot's builder, which walks that page with no mark, has no film and
  never sees a film request. Any other page asks `GET <door root>/_kg/film`,
  the door root being `OwnerLink.doorRoot()`; a 404 (no film, or a serve with
  no door) or any failure means no film, and an answer that comes after the
  Welcome opened draws it again.
- **The chapters file** gives the play button its length (`askLength`).
  The page asks for it when Welcome first draws the film or its arrow, and
  again after the door's 503 ("The chapters" below), so a preview page asks
  for it too, though the film's names come from the mark.
  The file is a few hundred bytes, and the door lets any cache keep it, so
  the player's own read of it at play finds it in the browser's cache.
  The button says "Tutorial" until the length arrives. If the request
  fails, the player can supply the length when playback starts.
- **Play** opens the player, a modal dialog over the page dimmed to 70 %
  black, with the Welcome put away under it. The film is as wide as the window
  allows, 1280 px at most, at 16:9, its lengths at the page's UI scale like
  every box's, and the player is never narrower than its bar at its smallest
  (240 px), unless the window is, so a short window (a phone on its side)
  keeps Close in reach. The bar sits below the picture, clear of the captions.
  It offers play or pause, the time, a scrub bar with a tick at each chapter's
  start, the audio controls above, the browser's own Picture-in-Picture
  where the browser has the API, full screen (on iPhone Safari, which cannot
  put the player in full screen, the film alone in the system's own player,
  whose button is off until the film's first data is there, since that player
  refuses the film before), and Close with its `Esc`. Narrow players shorten
  the volume slider and reduce spacing. On a 390 px phone the Overview
  hides the time and Picture-in-Picture so all three audio labels, both
  sliders and Close fit on one line. Under
  the bar is the chapter row, one line of buttons, one a chapter, each its
  name and start, the playing one lit; a press plays from that chapter's start.
  The `<video>` gets the WebM first, its codec named in `type`
  (`WEBM_TYPE`), and the MP4 second, and `play()` is called inside the
  press. It has `playsinline`, so an iPhone plays the film in the page. A
  refused `play()` leaves the player open and paused, every control there.
  There is no captions track and no in-page pop-out.
- **The chapters** come from the chapters file, which the player reads after
  the press. A cue named "Cold open" is no chapter and is not in the row. A
  cue's two times must each be a whole WebVTT time, `[hh:]mm:ss.ttt` with its
  minutes and seconds under 60, and its end must come after its start, or
  the cue is skipped (`VTT_TIME`). The door's 503, its busy answer, passes,
  so it is asked again 1 s later, four tries in all (`CHAPTERS_TRIES`), and
  the page's ask for the length does the same. A file that comes late, while
  the film plays, keeps every turn the film has not reached. A file that
  cannot be read leaves the film playing with no row and no pauses.
- **Your turn.** The film pauses itself at the end of each chapter but the
  last, a frame early (`FRAME_S`), and then sets its time just inside the
  chapter's cue, so the picture is that chapter's last, its "your turn" hold,
  never the next chapter's first. A small card names the chapter: **Continue**
  (also Space) plays on, and **Try it now** closes the player and the Welcome,
  keeping the film's second. A turn that comes while iPhone Safari's own
  player shows the film leaves that player first, so the card shows. The card
  sits over the picture but clear of the film's own caption, whose band is
  part of the frames and takes at most 22 % of the picture's height (two
  lines). The card's foot is 32 px (at the page's UI scale) above that band,
  so its shadow stays off the caption's words, and it is measured from the
  picture itself, which full screen puts between black strips when the
  window is not 16:9. The card is never wider or taller than the picture. A
  long chapter name in it is cut with an ellipsis, Try it now goes under
  Continue where the two do not fit side by side, and a picture too short
  for the card above the caption (a short window) has the card at its top,
  over the caption's band. While the card shows, the bar's time says the
  second of the chapter's end, which is where the next chapter starts in the
  chapter row when their cues meet, as the film's do, and the play button's
  "Resume" says that second too. Any play
  is a Continue, wherever it comes from (the bar, the
  Picture-in-Picture window, a media key, the browser's menu on the film):
  the film's own `play` event puts the card away. A turn whose end
  lies within half a second after where the film last played or was moved
  from (`TURN_SLACK_S`) does not stop it, so neither a Continue nor a resume
  stops again at the turn it left, and neither does a turn that a seek or a
  chapter's button passed.
- **Escape, Close or a press on the backdrop** (the way out on a touch screen,
  counted only for a press that also went down there) brings the Welcome back
  with the focus on its play button, which then says "Resume m:ss". The
  player removes its sources and
  calls `load()` before its element goes, so the film's fetch ends and the
  door's turn returns, and the chapters file's fetch is stopped. The film's own
  second, as the film has it, is kept in this page and in `localStorage`
  (`ks:welcome:film` holds the tutorial's three names and the second), inside
  try/catch, every 2 s while it plays, at each pause, at the close and as the
  page goes, so it survives a reload and a page that keeps no storage still
  resumes until it reloads. The next play starts from it, unless the reader
  moves the film before its first data has come (a chapter's button, an
  arrow key): that choice wins. Everything that says a second (the bar, the
  chapter row and the button) says it with
  one function, `clock`: the whole seconds of the time's whole millisecond,
  the chapters file's own unit. A turn leaves the film 0.2 ms inside its
  chapter's end (`INSIDE_S`), the same millisecond, so the bar there says the
  end's second, and the kept second is the film's own, so the button
  says what the bar said. A film whose names changed starts again
  from 0, and a film played to its end says its length again.
- **Picture-in-Picture** is how a reader follows along. When the film enters
  it, the player and the Welcome close, so no dialog holds the page, and the
  film plays on in the browser's own window; its `<video>` stays in the page,
  unseen in the closed player (`park`). The turns still stop it there, and a
  play pressed in that window is a Continue. The Welcome's play button
  brings the film back into the player and out of
  Picture-in-Picture (`unpark`). Leaving that window while the player is
  away is one of two things, told apart by whether the film still plays a
  quarter of a second later (`SETTLE_MS`, `leftWindow`), whatever order the
  browser sends the pause and the leave in. The window's "Back to tab"
  (Safari's restore) leaves the film playing, and the player opens again in
  the page at the film's second, with the focus on the film. The window's
  own close pauses the film, which then ends as at a Close: its second is
  kept, its sources go and `load()` is called, and the Welcome then offers
  "Resume m:ss". That close moves no focus, not even in a Welcome the reader
  opened again meanwhile. A film already paused in that window, at a turn
  say, counts as closed.
- **Registering keeps the place.** The film teaches registering, and the
  page of the person who just registered takes the browser's storage over
  from the visitor's preview (`personstore.js`). That take-over keeps this
  key (`KEPT_FROM_VISITOR`), when the storage's recorded owner is exactly the
  visitor, so the Welcome the new person opens offers "Resume m:ss".
  It keeps only a value whose names are the door's three, in the door's
  order, and whose second is finite and not below 0, and it writes that
  value afresh from those two fields, never the visitor's own string
  (`placeInFilm`). A newer place, written while the take-over waits for its
  database deletes (the new person playing the film meanwhile), is the one
  the take-over's second clear keeps.
  Every other take-over clears it: a sign-in as another person, a preview
  after a person, storage with no recorded owner. Since the value can cross
  that boundary, `resumeAt` reads it as if it could hold anything: a finite
  number above 0, short of the film's length once the page knows it, for
  exactly the door's three names, else 0. A second past the end of the film
  the player loads starts the film from 0 (`onMedia`).
- **A film that will not load or play** (an error on the last `<source>`, or
  on the `<video>`) closes the player, keeping its second. The page cannot
  tell why, and the likeliest cause is a busy door (a `503` for each file,
  which passes in a moment), so the picture comes back with its play button
  and one line on it, "The film is busy just now. Try again in a moment."
  (`FILM_BUSY`), and the next press tries again. A film that fails three
  times in one page load (`FILM_TRIES`) loses its button until a reload.
- **A small window**, a phone's or one under 800 px tall (`SMALL_H`), draws
  the poster above the Welcome's text. The three account choices stay
  above it, or the separate guest bar follows it. A window resized, or
  a phone turned, across that rule while the Welcome is open draws its text
  again, at the same scroll and focus, so the poster leads it or goes back
  into it as a fresh open would draw it.
- **Keys.** Every control is a button with a name (the poster's says it
  plays: "Play the tutorial, 6 min" for the 5:34 cut, "Play the tutorial"
  until the length is known, or "Resume the tutorial at m:ss"; a
  chapter's button has its whole name as its title, since the row may cut it),
  and the player is a modal dialog, so the focus stays inside it and goes back
  where it was when it closes. Space plays or pauses (Continue at a turn)
  and the arrow keys step 5 s, only while the player is open, and never
  where a control takes the key itself (a button presses on Space, the scrub
  bar moves on the arrows). A held Space is one press, by the page's focus
  rule (`focusrule.js`). The keys the player takes, and Escape, its dialog's
  cancel, go no further than the player, because two of the page's own
  Escape listeners (`panes_sass.js`, `sbfocus.js`) clear what they hold on
  any Escape that nothing prevented, and a dialog's cancel is the key's
  default action. Nothing in the player moves but the film, so reduced
  motion needs nothing more.
- **Limits.** Safari may end Picture-in-Picture for a film whose element
  sits in a closed dialog, as the parked player's does; no test here can
  show it. Such a leave finds the film playing, so the player opens again in
  the page, as at "Back to tab". A turn is caught at the page's animation
  frames, so on a busy page the film may show a frame of the next chapter
  before it stops; it then goes back inside the chapter (`yourTurn`), and
  the cut holds each chapter's last quarter second still and opens the next
  on a title, so that frame shows little.

`KWelcome.film()` says what the page knows of the film and where the player
stands, for tests and support.

## The tooltips callout and its anchor

The callout points at the Tooltips switch. It finds it as
`[data-kscope-tooltips-toggle]` first, then `#ksTipsBtn` (today's header
button), and only when that element exists and is not hidden. A page without
it shows no callout and nothing throws. Whoever moves the control keeps that
data attribute on it; the dialog needs nothing else.

## Deploying one changed file

The serve reads the file each time it serves the page, so each host below only
needs the new `first_words.md` to reach the place the serve reads it from.
Nothing is rebuilt and, with the overlay, nothing restarts. The overlay reaches
the page's words only: the front door's login page and refusals read the
shipped file when the door starts ([FIRST_WORDS.md](FIRST_WORDS.md)).

### The mechanism: `KSCOPE_WEBUI_OVERLAY`

| Variable | Default | Meaning |
|---|---|---|
| `KSCOPE_WEBUI_OVERLAY` | unset | a directory whose `first_words.md` is used instead of the shipped one (only that name; the Modal studio sets it to `/vol/overlay`) |

If the serve's environment names a directory, the page shell carries the words
of `<dir>/first_words.md` when that file exists and all its messages read, else
those of the shipped `webui/first_words.md`, and `GET /first_words.md` answers
the overlay's file the same way. It is read at every request, so a new file is
live at the next page load. Only the names in `WEBUI_OVERLAY_FILES`
(`serve/handler.py`; today just `/first_words.md`) are ever overlaid, so the directory cannot replace code; a
symlink out of the directory, or a file over 64 KiB, is ignored. The
page works with either copy, which is the promise a name in that list makes.

### (a) The local serve

Edit `webui/first_words.md` and reload the page. To try a text without touching
the checkout: `KSCOPE_WEBUI_OVERLAY=/some/dir kernelscope serve ...` with
`/some/dir/first_words.md`, a whole copy of the file. Add `?welcome=show` to see
it again.

### (b) A long-running serve on your own machine

A serve that runs a pinned release should not have files edited inside its
release directory. Instead give the serve an overlay directory once, then drop
files into it:

1. Once, in the serve's environment: `KSCOPE_WEBUI_OVERLAY=<a directory the
   serve's user can read>`. This needs one restart.
2. Per release: copy the new `first_words.md` into that directory. The next
   page load carries its words.
3. Remove the file (or ship the same text in the next release) to go back to the
   release's own copy.

Without step 1, the text rides the normal release: merge the edit and release as
usual.

### (c) The Modal studio image

`studio/cloud/app.py` bakes the whole repo into the image, `first_words.md`
included, so the shipped copy changes only with an image build (or the
published image of a release, `KG_STUDIO_IMAGE=1`). To change it alone:

1. The studio's serves already read an overlay: `serve_env`
   (`studio/cloud/_app_serves.py`) sets `KSCOPE_WEBUI_OVERLAY` to `/vol/overlay`,
   a directory on the data Volume that the persisted-state mirror (`/vol/kscope`)
   never touches.
2. Per release: `modal volume put <app>-data first_words.md /overlay/first_words.md
   --force`. The Volume is `<app name>-data`, for example `cudaexplorer-studio-data`
   (`APP_NAME` in `studio/cloud/app.py`, set by `KG_STUDIO_APP`).
3. A running container reads the Volume as it was when the container started,
   so it keeps the old text until it restarts (its warm window ends, or a
   redeploy). A new container has the new file.
4. `modal volume rm <app>-data /overlay/first_words.md` returns to the baked copy.
   An overlay file named `welcome.md`, from before the Welcome moved into
   `first_words.md`, is no longer read.

## Visitor 3-option entry

When the door offers temporary accounts (`data-kg-temporary="1"`), visitors see three choices unless the public
invite bar or an invite sign-up form takes their place. The choices come first in the body, above the film
on every screen. The buttons share one row in equal widths. In a window of 670 px or less they stack in the
same order.
Each button has a short tip and opens its section below all three buttons and above the film.
Pressing another switches sections. Pressing the open choice again closes it. Each button names its
section with `aria-controls` and reports its state with `aria-expanded`. A redraw keeps the current
choice. Reopening Welcome starts with all sections closed.

- **Guest (compile only)** shows the `:::compile-only` paragraphs or, on a door without builds,
  the `:::preview` paragraphs. It is what holds unless the visitor presses another choice, so it has no button of
  its own to choose it, and its name is drawn a shade stronger than the other two.
- **Temporary Account (GPU)** shows the temporary account's text, which the top bar's **Create account** dialog
  shows too (`KPreview.temporaryParagraphs` in `preview.js`): the private workspace, GPU access where available,
  that the account is deleted 1 hour after its last action or 2 hours while a tab stays open, that
  **Make my account permanent** keeps it with a username and password, and how long share links last where offered.
  A studio installed without a GPU leaves "(GPU)" out of the name.
  **Start a temporary account** sends one `POST /_kg/temporary`. Where the install's user turned the captcha on,
  the visitor first clicks the unplugged cable in a picture of a server rack.
  The section's words and its errors never mention the captcha.
  If the visitor edited the example, the new workspace opens that CUDA source (up to 64 KiB in UTF-8)
  as an unbuilt edit on the starting kernel and saves it as a draft. If saving fails, the editor
  keeps the text and the page says it is not saved yet.
  Switching choices or closing Welcome while the captcha loads or runs sends no account request.
- **Login** explains how to return to a saved workspace, shows any invitation instructions
  and links to the door's `/_kg/login`.

The page asks `GET api/visitor_state` at load and whenever Welcome opens
(`preview.js` `askVisitorState`). When temporary accounts are unavailable (server overload, all active seats in use,
sign-ups paused, account caps, or low disk), the section still opens. The start button is disabled and the
section shows the server's reason even with tooltips off. The section and start button reference the reason
with `aria-describedby`. A failed request reports the error in the same alert.

## A temporary account's two buttons

A temporary account's Welcome starts with two buttons in place of the three choices (`welcome.js` `accountEntry`).
**Make my account permanent**, faintly green, shows only where the door lets the account be kept (the account state's
`can_set`). It closes Welcome and opens the account box at its login form. **Log out and delete my account**, faintly
red, closes Welcome and opens the Log out dialog, as the account box's Log out does. Both press the account box's own
buttons (`account.js` `KAccount`), so neither is a new way to keep or delete an account. The account box and the Log
out dialog draw the same two buttons in the same faint green and red, from each theme's `--ok` and `--bad`.
