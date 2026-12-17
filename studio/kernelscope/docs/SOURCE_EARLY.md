# The Source pane before Monaco (the early view)

On a first visit the page's own scripts run, the SASS pane paints from the page's data, and only then does Monaco's
editor arrive: its files come as the page's last pack does, and its start, which waits for the page's boot (on a
visitor's first visit, for the SASS rows' paint: srcview.js letMonacoRun), takes about half a second of the main
thread.
Without the early view the Source pane would stand empty for that time, about 0.45 s on a 40 ms link and 0.6 s
on a 180 ms one. `webui/srcearly.js` (`window.SrcEarly`) paints the text at once, as plain HTML that looks exactly
as Monaco will, and Monaco takes over in place. The early view keeps three promises:

- the early view uses Monaco's font, line height and gutter, so nothing jumps when Monaco takes over;
- the scroll position and the selection carry over (and the focus);
- a key typed before the editor is ready is kept or visibly refused, never lost silently. The early view refuses
  it: a note in the pane says the editor is still loading.

## How it flows

1. `LiveEdit.openFile` (liveedit.js) asks `SrcView.showEarly(text, opts)` for the tab's text (`fileText`, the same
   choice `fileModel` makes) while `SrcView.isReady()` is false.
2. `SrcView.showEarly` (srcview.js) passes the text, the language, whether the file is read-only and the CUDA grammar
   (`cudaLanguage`, the one Monaco runs) to `SrcEarly.show`, which paints into `#mon`. It paints the glyph margin
   Monaco starts with (its default, on); the heat lane turns Monaco's off later, as before, when the lane has none.
   When browserkernel.js will put a visitor's kept edit into the editor as it comes, it calls `SrcEarly.stayAway()`
   and the pane waits for Monaco, which it then asks for at once (`SrcView.want`), so the text shown never changes
   under the visitor.
3. When Monaco is ready and its ready callbacks have opened the file and set the editor's options,
   `SrcEarly.handOver` carries the early view's scroll position and its DOM selection (as a Monaco selection in the
   same direction) to the editor when the editor shows the same text, and the focus in any case. From then on the
   early view takes no click, key or Tab; it stays two frames for Monaco to draw, and goes. When an early view went
   away earlier while it had the focus (a resize, a look it does not paint), the editor takes the focus when it
   comes, unless the person has put it somewhere else meanwhile.

`SrcView.isShown()` is true from the early view's first paint; `SrcView.isReady()` still means Monaco.

While it shows, the early view follows the page as Monaco would: a setting that changes the look (theme, the
system's light or dark, font, UI scale, wrap, folding, guides, bracket colours) paints it again, or removes it when
the new look is one it does not paint; a resize paints it again and keeps the selection. Only the latest file asked
for paints once the CUDA grammar has loaded, and while the grammar loads, no other file's text stays in the pane.

## Keys before the editor is ready

The early view is a read-only box (`role=textbox`, `aria-readonly`) that scrolls, selects and copies. A key that
would edit in Monaco is refused, and a note beside the view says "Not typed: the editor is still loading, and takes
keys in a moment" for 2.5 s after the last one, past the hand-over if need be. Refused: any character (an Option or
AltGr one too), Enter, Tab, Backspace and Delete with any modifier, an IME's or a dead key, Alt with an up or down
arrow, Monaco's undo, redo, comment and indent shortcuts and its Ctrl+K chords, on a Mac the Cocoa text keys Monaco
keeps (Ctrl with H, D, K, T, J or O), on Linux Ctrl+Shift+A (block comment), and paste and cut. A drop is refused by
the browser itself: the box takes none, so the dragged text stays where it was. Ctrl+A (Cmd+A) selects the text.
Keys that only move, select, copy or reach the browser go through. cmdk.js counts the early view as an editor, so
Ctrl+K there is the editor's, not the command palette's, and catalog.js counts it as a text field, so a Mac's ⌥N
there is a dead key, refused, not New kernel.

A key typed while the focus is elsewhere on the page goes where it went before, as it would with Monaco there. A
selection made in the early view is drawn by the browser; Monaco draws it again in its own style (rounded ends, and
dots on selected spaces under `src.whitespace` "selection") when it takes over, so only a selection's look changes.

## What it copies from Monaco

Each rule is Monaco's own, read from the vendored `webui/vendor/monaco/vs/editor.api-*.js`. A Monaco update (a
new `MONACO_V` in srcview.js) must check these rules again, by comparing the early view and Monaco pixel by
pixel.

- **Font.** Monaco's family string (the page font, then the platform's default list after it), the size from
  `KSettings.monaco.fontSize(0, "orig")`, a line height of `round(1.35 × size)` (1.5 on a Mac), ligatures off.
  Widths are measured as Monaco measures them: 256 copies of a character in a span, its `offsetWidth / 256`.
- **Gutter.** The glyph margin (one line height when the heat lane is on), the line numbers
  (`round(max(digits of the line count, 5) × the widest digit)`), and 10 px of decorations plus 16 px when folding
  is on; the text starts at their sum. Line 1's number in the active colour, the last empty line's number dimmed on
  Linux, the one-pixel nudge of `lh-odd` numbers on Linux, and line 1's gutter mark (`src.cursorLine` "gutter").
- **Line breaks.** With `ui.editorWrap` on, Monaco's monospace break computer: the wrapping column from the layout
  (`(width − gutter − 14 − 2) / the width of "n"`), its break-before and break-after characters, and the wrapped
  rows' indent ("same", or "none" when settings.js `wrapIndent` says so).
- **Colours.** The CUDA grammar run by a small Monarch interpreter (states, includes, cases, groups, brackets and the
  `.cu` postfix as Monarch runs them), and Monaco's token theme built from `KSettings.monaco.theme()` (settings.js
  `monacoTheme`, the theme Monaco is given) over the vs or vs-dark base rules. Bracket pair colours by nesting level,
  and indentation guides by Monaco's rules for blank lines (plain text is off-side, as Monaco registers it) and for
  wrapped lines (none on the rows after the first when they start at the left edge).
- **Spans.** A glyph can sit a fraction of a pixel apart across a span's edge, so the spans are Monaco's: neighbouring
  tokens of the same colour, style and kind (comment, string, regex or other) are one span, as Monaco's tokenizer
  merges them, each coloured bracket is a span of its own, and no span is longer than 50 characters. The text is
  clipped at the gutter's edge, so an italic glyph's overhang stays out of the gutter.
- **Right edge.** The 14 px overview ruler with its border and line 1's cursor mark, and the scrollbar thumb as
  Monaco's first layout shows it (at least 20 px, sized and placed by the scroll). Monaco takes the pane's width and
  height cut to whole pixels, and so does the early view. Monaco fades its thumb half a second after it takes over.

## Where it stays away

It paints only what it can paint exactly, so for these the pane waits for Monaco, which it asks for at once
(`SrcView.want`):

- the high-contrast theme, a theme with its own scrollbar thumb colour, a minimap, rendered whitespace, a
  cursor-line style other than the gutter's, and sticky scroll (`src.stickyScroll`: Monaco pins the enclosing lines
  once the view is scrolled into a scope);
- a font size Monaco would clamp (below 6 px or above 100 px), a font so small that Monaco measures a character under
  5 px wide (it takes any such width as 5 px, which moves the gutter and the wrap), and a font family with anything
  but names, spaces, commas, quotes, dots and hyphens (it goes into a style sheet);
- with bracket colours on, a text whose closing brackets would search the open ones too far in all (a million steps:
  thousands of unmatched brackets deep inside others), since the paint runs before the panes do;
- more than 100,000 characters, a line of 20,000 characters or more (Monaco leaves it untokenized), and anything but
  printable ASCII and line ends: a tab, a control character, and any other character, since Monaco marks invisible
  ones such as U+00A0 with a box and counts some as wide;
- unwrapped lines wider than the pane, indentation Monaco would read as other than four spaces, a language other than
  CUDA and plain text, and a pane with no size.
