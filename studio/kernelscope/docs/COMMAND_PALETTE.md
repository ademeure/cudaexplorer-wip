# The command palette

One search box over everything the page can do. Press **Ctrl+K** (⌘K on a
Mac) anywhere outside a code editor, or **Ctrl+Shift+P** (⌘⇧P) anywhere,
type a few letters, press Enter.

The palette exists so that no control has to be visible to be usable. Pane
headers show a small core set and keep the rest in their ⋯ drawers
([TOOLBAR.md](TOOLBAR.md)); on a laptop screen some core items spill into
the drawer too. The palette reaches all of them by name, whatever the width.

Code: `webui/cmdk.js` (`window.KCmdk`) and `webui/cmdk.css`.

## What it finds

| Kind | Entries | Enter does |
|---|---|---|
| Action | Build, Build unroll (its value list is the header select's modes; Enter picks one, which saves it and builds), Run, Time, Warp timeline, CUDA trace, SASS trace, NCU profile, Warp timeline: mark / begin bracket / end bracket at the pinned row, stop the running launch, compare with a state (opens the state bar's B menu), compare against the reference, new kernel, search kernels, settings, compiler settings, watch files, copy source / SASS, open a header's ⋯ drawer, ISA Atlas: the selected SASS row / the inline SASS line at the cursor, Leave the editor / Leave the editor backwards (listed only when the palette was opened from a code editor) | what the control does: a click on its button, or `LaunchPanel.launch(verb)`; the marks entries open the ⚑ column's name field (`SassMarks`, [INLINE_SASS.md](INLINE_SASS.md) §17); the atlas entries `AtlasPane.openPinnedRow` / `openCursorLine`; the leave entries move the focus to the next Tab stop after the editor, or the one before it (`leaveEditor`, which the editor's own F1 list runs too, for Firefox) |
| Toggle | the header switches, core and ⋯ drawer (SASS heat, all levels, auto-build, word wrap), the Source pane's two highlight settings (tints at rest, part tooltips), SASS diff, light theme | flips the same state the switch writes |
| Pane | every pane (show or hide), saved layouts, reset the layout | `Panes.setPaneVisible`, `Panes.restoreLayout`, `Panes.resetLayout` |
| Execution | every tab of the Execution pane (`Execution: Plan`, ...) | shows the Execution pane and selects the tab |
| Kernel | every loadable project target and scratch kernel (the picker's tree), found by its label and by its names (file stem, target, project; a function symbol finds its Function entry; a kernel's reference twin is part of its kernel and has no entry); tutorials rank 1-2-3 on a tie, and a derived row (an index variant) matched only by its group's name ranks last (`kernelEntries`, `rank`) | `KSubject.navigate`, like the picker |
| Function | the functions of the kernel on screen; with 3+ letters (or `@`), the functions of every kernel | navigates to that function |
| Symbol | only under `$` (Ctrl+Alt+O, ⌥⌘O on a Mac, or the Action "Go to symbol in project…"): every kernel, function, struct, enum, enumerator, typedef, macro, namespace and file-scope variable that the person's own C, C++ and CUDA files on screen declare, read from the text on screen ([SOURCE_IDE.md](SOURCE_IDE.md) "Go to Symbol in the project"). A row shows the name, its C kind where other rows show theirs, and its file and line; a query matches the name first and the file name after it (`symbolEntries`) | opens the file in Source with the cursor on the name |
| Size | UI scale (its value list is a short list, `KSize.PICKS`, plus the scale on screen; Alt = and Alt − step 5 %, ⌃ on macOS), UI scale: bigger / smaller / 100% (with their keys, Alt = − 0 or ⌃ = − 0), Text size: \<pane\> for every text pane (a value list in px) | `KSettings.set` of `ui.scale` or the pane's `*.fontDelta`, as the ⋯ drawers' Size group does (`KSize`, webui/uisize.js); these ids leave the Setting list |
| Setting | every option in the settings dialog | a bool flips; a select opens its value list (the current value is ticked); anything else opens the dialog on its row |
| Help | guide, keyboard shortcuts, welcome, what's new, about; each row says what it opens | opens it |

Icons: the Run triangle is for the verbs that launch a capture (Run, Time,
the traces, Profile, Timeline). Search, copy, new, stop, compare, watch, the
scale keys, the marks and the atlas rows have icons of their own. A number
setting shows its value, and `(default)` after it when it is the default.
The header's palette key reads "Commands" and the keycaps (the word goes below
1280 px); the kernel picker beside the brand searches kernels only.

An entry that cannot run right now stays in the list, dimmed, with the
reason's head where its description would be ("needs a live serve", "needs
a GPU"; `whyFace` cuts at the first dash or full stop, and the whole reason
is the row's hover). Enter on it runs
nothing and says why on the palette's status line (`#cmdkWhy`); the palette
stays open. A search lists it after every entry that can run, except when
the query IS its whole title (or one of its names): then it leads, so Enter
names what you typed instead of running a neighbour. The suggested list
never offers it. While rows sit below the fold the list's bottom edge fades. With no kernel on the serve (an empty
catalog) the suggestions lead with New kernel, Open projects and Guide.

With an empty query the palette shows what you ran recently (per browser)
and a short suggested list.

## Typing

- Letters match in order. A match at the start of a word counts most, so
  `sh` finds "SASS heat" and `st` finds "SASS trace". Scattered letters
  must still start words: `heat` does not find "Hovering a live register
  paints its roles".
- Several words must all match, in any order: `heat sass`.
- A first character narrows the search: `>` commands (actions, toggles,
  panes, output tabs, help), `@` functions, `#` settings, `/` kernels,
  `$` the project's symbols. Ctrl+Alt+O (⌥⌘O) opens the palette on `$` from
  anywhere, the Source editor included; pressed again, it starts the symbol
  search over.
- ↑ ↓ (or Tab) move, Page Up/Down jump, Enter runs, Esc closes. In a value
  list, Esc or Backspace on an empty query goes back.

## Rules for the code

- The palette owns no state. Each entry calls the module that owns the
  thing, exactly as that module's own control does. When a control changes
  how it works, its palette entry keeps working because it clicks the
  control or calls the same public function.
- Entries are built when the palette opens, so they always reflect the
  current page: which panes exist, which settings this serve offers
  (`KSettings.visible`), which output tabs have results.
- Inside a Monaco editor Ctrl+K is left alone, because Monaco uses it as the
  first key of chords (Ctrl+K Ctrl+C comments a line). Ctrl/⌘+Shift+P works
  everywhere; F1 is still Monaco's own palette with the editor's commands
  ([SOURCE_IDE.md](SOURCE_IDE.md)).
- Recent entries live in `localStorage["ks:cmdk:recent"]`, a per-browser
  convenience; every read and write tolerates storage being unavailable. A
  symbol is not remembered, so a few jumps do not push the commands out of
  Recent.
- The symbols are read once per opening, when `$` first asks
  (`SrcIde.symbolsOnScreen`), never while the palette is closed.
- The query field is a control: `--control-font-size`, like every input.
