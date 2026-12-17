# SASS pane find — Ctrl/⌘+F inside the listing

The SASS listing is not an editor. It is a windowed list of HTML rows
(`webui/rowwin.js`): a 26,000-row kernel paints about a hundred rows and a
spacer. The browser's own find sees only those hundred, and Monaco's find
widget is not there. `webui/sasssearch.js` (`window.SassSearch`) is the pane's
own find: it searches the **data** (the row array the pane renders), draws the
matches on the rows that are painted, and scrolls the current match into view
through the window.

## What the reader sees

- **Open it**: Ctrl/⌘+F while the SASS pane is the one in use, or the magnifier
  button in the pane header (`#sassFindBtn`). The bar is a row of its own: it
  sticks under the pane title and the view strip and above the column header,
  pushes the listing down by its own height while it is open, and gives the room
  back on Esc. It covers no row and no block header (it used to float over
  block B0's chips and the first rows). It takes the
  keyboard. A second Ctrl/⌘+F selects the query again. In a very narrow pane
  its buttons wrap to a second line; `sasssearch.js` `place()` measures what
  sticks above it, and writes the bar's height to `--sfind-h` on the pane.
- **Type**: the query is debounced (90 ms) and scanned in slices. The counter
  reads `3 of 120`; while a long listing is still being searched it reads
  `3 of 120+`; no match reads `No results`; a bad regex reads `Bad regex` (the
  engine's message is its tooltip) and the field turns red.
- **Enter / Shift+Enter** (or the arrows) step to the next and previous match
  and wrap. The arrows read as unavailable while there is no match to step to. F3 and Ctrl/⌘+G do the same while the SASS pane is in use. Enter
  pressed right after typing flushes the debounce first: it never steps through
  the matches of the old query.
- **Esc** closes the bar, clears every mark and gives focus back to what had it
  (the pane, if that is gone). Esc inside the bar does not reach the pane's own
  Esc (un-pin, un-maximise). The query is kept: the next open shows it again.
- **Toggles**: `Aa` match case (Alt+C), `ab` whole word (Alt+W), `.*` regular
  expression (Alt+R). Case is off by default. A plain query is literal: `.` and
  `[` are text. A whole word needs a word boundary on each edge that is itself a
  word character (`R4` is not in `R44`; `LDG` is a word in `LDG.E`; `.L_x_1`
  asks nothing of its dot).
- **Scopes**, three toggles, at least one always on:

  | scope | searches | default |
  |---|---|---|
  | `code` | the instruction text as the row shows it: guard, opcode, modifiers, operands, and a label row's `name:` | on |
  | `addr` | the hex address (`0x0010`) and the instruction number (`#3`) | off |
  | `src` | the source line the row maps to: `main.cu:42` and that line's text, when the file is embedded | off |

  Labels are in `code`, not `addr`, because a label row
  *is* SASS text in the listing and `.L_x_5` is what a reader types to find
  where a branch goes. Reversible: move the label text to `addr` in
  `textFor`.
- **Marks**: every occurrence in the painted rows is highlighted in the text
  (the CSS Custom Highlight API: `::highlight(sass-find)`, the current one in
  `sass-find-cur`), a row with any match carries `.sfind-hit` (a thin amber
  edge), the current match's row carries `.sfind-cur`. `addr` and `src` matches
  have no text range in the row, so they mark the row only.

## How it works

- **Pure half** (node-tested, `tests/js_sasssearch_logic.mjs`): `compile`
  (query + options -> a matcher, or `{ok:false, error}`; never throws),
  `findInText`, `createScan` (an incremental scan: `step(maxRows, deadline)`
  appends matches in row order, so an index into them is stable while it runs),
  `firstAtOrAfter`, `stepIndex`, `countText`.
- **The scan** runs in slices of about 10 ms (`setTimeout 0` between them), so a
  10,000-row listing stays responsive and a 60,000-row one does not block a
  frame. The current match is chosen as soon as the first match at or below the
  reader's top row is found. A step (Enter) with the scan unfinished finishes
  it synchronously first: the list wraps, so it needs the whole list.
- **Reaching a row**: `RowWin.of(#sass).atRow(i, true)` paints the band that
  holds row `i` and returns its element (a label row has no `data-i`, so a
  `[data-i]` query cannot find it); `Panes.scrollIntoBand` puts it in the pane's
  comfort band. The blocks view goes through `Panes.rowFor` (its revealer).
- **Marks survive paint**: `RowWin.onPaint` repaints the marks over every fresh
  row node, so scrolling a match out and back in, and a re-render that replaces
  every node, keep them. The text ranges are computed on each painted row's own
  `.code` text, so they line up even where a layer wraps registers in spans.
- **State is per pane, in `SassSearch`**: query, options, scopes, the scan, the
  current index. `renderSass()` calls `SassSearch.rendered()`: the same
  function keeps the query and the reader's place (a new array of rows, as
  after an apply, is scanned again quietly and does not scroll); a different
  kernel/function (the provider's `key()`) drops the whole search, query
  included. `app.js` hands over `rows()`, `key()` and `srcText(ins)` through
  `SassSearch.setProvider`.

## Where the key is ours

Ctrl/⌘+F is intercepted only when the SASS pane is the one in use:

1. the event's target is inside `#sassPane`; or
2. nothing is focused (the page body) and the pointer is over the pane, or, with
   the pointer over no pane, the last click was in it.

A field, button or editor elsewhere (the source Monaco, the Execution pane, a
dialog) keeps its key: the browser or Monaco default runs.

**Edit mode** (the SASS pane's `edit` toggle swaps the listing for a Monaco
diff editor, `sasseditor.js`) uses **Monaco's own find widget**, so the key
means "find in the SASS" there too. Inside the editor Monaco already has the
key and we do nothing. From the pane's header or strips, `monacoFind` focuses
the editor and runs its `actions.find`. The listing's bar never opens in edit
mode, and an open one is closed when the pane enters edit mode (a class watch on
`#sassPane`, since the toggle does not render the listing).

## Limits (known, accepted)

- **Blocks view cap.** The blocks view (the default) paints the first
  5,000 rows (`Panes.INSN_CAP`) and says so on a cap card. A match below the cap
  is counted; stepping to it presses the card's "show all", as the reader
  would, and fills the card holding the match in one task. On a kernel with one
  giant block that is the same pause the button warns about; with ordinary
  blocks it is the one card. A re-render (a layer toggle, an apply) paints to
  the cap again, so the current match can be off screen until the next step
  (the counter still names it).
- **A subject is a kernel and function.** A rebuild of the same function (the
  edit loop) keeps the query and scans the new rows quietly; another kernel or
  function drops the search.

- It searches rows the pane shows: with the tail hidden (`sasstail.js`) the
  hidden padding rows are not searched, as they are not listed.
- Removed-reference rows of the diff-vs-reference mode are inert and are not
  searched or marked.
- A catastrophic regex (`(a+)+b` on a long row) can stall one slice; rows are
  short (under 200 characters), so it takes a deliberate pattern.
- No search across kernels or functions: the bar searches the function on
  screen (the function selector is the other half).

## Files and tests

| File | What |
|---|---|
| `webui/sasssearch.js` | the pure half and the DOM half |
| `webui/sassfind.css` | the bar and the marks (theme tokens only) |
| `webui/rowwin.js` | `atRow`: an element by data-i that also finds a label row |
| `webui/index.html`, `webui/app.js` | the script, the header slot, the provider, `rendered()` |
| `tests/js_sasssearch_logic.mjs` | the matcher and the scan, in node |
| `extra-tests/kernelscope/test_sass_search_ui.py` | the bar in Chromium: key, highlights, cycle, toggles, scopes, a 12,000-row listing, re-render, subject switch, edit mode |
