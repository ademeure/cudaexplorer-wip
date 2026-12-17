# The source pane as an IDE

The Source pane is Monaco (vendored, offline). `srcview.js` is the editor
core. `srcide.js` adds the IDE layer on top of it. `cudahelp.js` is the CUDA
help table. Nothing here talks to the network.

This page lists what the pane offers next to Compiler Explorer, VS Code and Cursor, and how each
feature is provided. In the table, **free** means Monaco already does it and the page only switches
it on, **provider** means a small Monaco language provider, **app** means the page's own code,
**exists** means the pane had it in another form already, and **out** means it is out of scope, for
the reason given.

## Features

| Feature | Verdict | Where |
|---|---|---|
| Highlight other uses of the symbol under the cursor | app | `srcide.js` occurrences; `threadIdx.x` is one symbol; a ringed box under the text, so it reads on SASS heat |
| Highlight all matches of the selected text | app | same collection, class `mn-occ-sel` |
| Rename symbol in this file (F2) | provider | whole-word, code only (comments, strings and `#include` lines stay); textual, not scope-aware; refuses builtins |
| Find / replace (Ctrl+F, Ctrl+H) | free | Monaco find widget; no page handler steals the keys |
| Go to line (Ctrl+G) | free | Monaco |
| Multi-cursor, add next match (Ctrl+D), select all matches (Ctrl+Shift+L) | free | Monaco |
| Toggle comment (Ctrl+/), block comment | free | from the cpp language configuration |
| Bracket matching, jump to bracket, bracket pair colours | free | `src.bracketColors`; no bracket-pair guides |
| Auto-closing pairs, auto-indent on Enter and paste | free | from the cpp language configuration |
| Code folding | free + provider | Monaco's folding with a provider for brace blocks, functions and comments; the header's fold menu; `src.folding` (see "Folding") |
| Indentation guides | free | `src.indentGuides`; all alike, no active-block highlight |
| Sticky scroll (the enclosing function stays on top) | free + provider | OFF by default (see "Sticky scroll: why it is off"); needs the symbol provider; `src.stickyScroll` |
| Render whitespace | free | `src.whitespace` |
| Minimap, word wrap | exists | `ui.editorMinimap`, `ui.editorWrap` (Appearance; wrap is on by default, off in Settings or the palette; it uses `wrappingIndent: "same"`, switched to "none" while the text holds a wrapping line indented past half the pane, so the tutorials' ~78-column tour comments fit a 1366 two-pane Source pane and a wrapped line keeps its number and SASS rows); also in the palette |
| Source text size (the status bar's A− / A+, the ⋯ drawer's Size group) | app | `src.fontDelta` on top of the code font size (Appearance › Pane text). Alt = / Alt − / Alt 0 (⌃ on macOS) are the page's UI scale, in the editor too ([SETTINGS.md](SETTINGS.md#sizes-and-presets)) |
| Cursor line highlight | free | `src.cursorLine` (gutter by default, so SASS line joins stay readable) |
| Cursor position and selection size in a status bar | app | `#srcStatus` under the editor |
| The caret line's SASS count (the heat lane's keyboard route) | app | `#srcStatHeat` in the status bar, shown while the lane has a cell on that line; a click pins the line's rows |
| Right-click context menu | free | `src.contextMenu`; the pane's own actions are in it |
| Command palette (F1) with the pane's verbs | app | build / run / time / trace / profile / timeline / toggles / settings |
| Keyboard shortcut list | app | Help › Keyboard shortcuts, the palette, or the `?` button in the status bar. One dialog for the whole page, in three sections: Anywhere, SASS pane, Source editor (`SrcIde.shortcutGroups`, spelled for the OS) |
| Tab indents in every code editor | app | Tab and Shift+Tab indent and outdent in the writable source, SASS and launch-plan editors, always, so Tab never leaves them; the palette's "Leave the editor" (Mod+Shift+P) does, and so does the same row in the editor's own F1 list, which Firefox needs because it keeps Ctrl+Shift+P for its private window (`editorWayOut`). When Tab or Shift+Tab brings the focus into a writable editor, a line in its bottom right corner says so until the editor takes a key or a click or loses the focus. Monaco's page-wide Tab-moves-focus flag wins over the editor option, so `KSettings.monaco.register` replaces its command (Ctrl+M, ⌃⇧M on a Mac) with one that does nothing. A read-only view (a diff's base side, a library header, a static page) has nothing to indent, so Tab moves on from it, except the SASS editor while Apply holds it read-only and the plan editor while a GPU setting saves (`keepTab`). The plan's textarea before Monaco loads indents the same way (`LaunchParts.indentLines`) |
| Hover help for CUDA Explorer's own syntax: its constructs anywhere, and inline SASS words where they mean something (binder roles, widths, options, sched modes, body directives, operands, scratch registers, control span fields, the `else` after a block) | provider | `cudahelp.js` `kernelscope` rows and `INLINE` (by `ctx`), each with a one-line example and a guide link, placed by `srcide.js:inlineHelpAt`; `src.hoverHelp`. CUDA builtins, intrinsics and PTX have no hover, because this is an expert tool and the page gives no "how CUDA works" tips |
| Completion by place inside inline SASS | provider | `srcide.js:inlineCompletions`: binder roles and widths in a binder list, modes inside `sched(`, directives at a body row's start, the block's own `$name` binders mid-row, an `_array` binder's array `$rows` included (`SrcIde.binderNames`, which the ISA Atlas reads too) |
| Completions and snippets for CUDA idioms | provider | `cudahelp.js`; `src.completions` |
| Inline SASS: how the ISA Atlas reads a `__sass__` row (hover card), quiet hints on rows it reads only closely, quick fixes (Ctrl+.), a click updates an open Atlas and Alt+I opens it | provider | `inlineatlas.js`; `src.atlasHints`; answers from the SASS ISA Viewer's `/api/atlas_resolve` ([SASS_VIEWER.md](SASS_VIEWER.md)) |
| Outline of kernels and functions, go to symbol (Ctrl+Shift+O) | provider | DocumentSymbolProvider; the status bar shows the enclosing symbol |
| Go to symbol in the project (Ctrl+Alt+O, ⌥⌘O on a Mac) | app | the command palette scoped to `$`, over the names every own C, C++ and CUDA file declares (see "Go to Symbol in the project") |
| Problems view of nvcc diagnostics with click-to-line | app | status bar chip opens `#srcProblems`; links to the compiler output and the compiler tab |
| Inline squiggles for nvcc diagnostics | exists | `liveedit.js` already sets Monaco markers on a failed build |
| Next / previous problem (F8 / Shift+F8) | free | Monaco marker navigation |
| Go to Definition and Peek (F12, Ctrl/⌘-click, the right-click menu) | provider | DefinitionProvider + editor opener, Monaco's own keys and menu. A name goes to its declaration in the person's own project files (see "Go to Definition"); an `#include` line opens that file, where the including file's directory wins, then the exact path, a suffix, the base name. With `src.libraryDefinitions` on, a name or an `#include` the project does not answer goes on to the library headers the build read (see "Go to Definition into library headers") |
| Save (Ctrl+S) | app | Ctrl+S builds, the same as Ctrl+Enter; the browser save dialog never opens |
| Dirty indicator per file tab | exists | amber dot on the tab, "edited" badge in the strip |
| Click a source line to scroll the SASS to it | exists | click pins the part; the SASS pane follows |
| SASS row to source reveal | exists | hover or pin a SASS row |
| Line colour linking (Compiler Explorer's rainbow) | out | the pane joins per sub-expression and by heat, which carries more than one colour per line |
| Format document | out | needs clang-format on the serve; "Reindent lines" is in the palette |
| Vim keybindings | out | monaco-vim is not vendored and the UI is offline; add it to `webui/vendor/` first |

## Settings (category "Source editor")

`src.occurrences`, `src.selectionMatches`, `src.stickyScroll`,
`src.indentGuides`, `src.whitespace`, `src.cursorLine`, `src.bracketColors`,
`src.folding`, `src.contextMenu`, `src.hoverHelp`, `src.completions`,
`src.statusBar`, `src.atlasHints`. Minimap and wrap stay under Appearance;
the Source text size `src.fontDelta` sits with every pane's own under
Appearance › Pane text.

## Folding

The page ships Monaco 0.55, which has the folding model, the gutter and the actions (Fold All, Unfold All, Fold All
Block Comments, Fold All Except Selected, Fold All Regions, each in F1 and on its own keys). Everything starts
expanded. What the page adds:

- One folding-range provider for `cuda`, `srcide.js:foldRanges`. A provider replaces Monaco's indentation folding,
  so it starts from those same ranges: `srcide.js:indentRanges` is a port of Monaco's own computeRanges with the C++
  `#pragma region` markers and Monaco's 5000-region trim. On top of them, one range per start line and none crossing another (Monaco would drop one):
  - a function from its name line to the end of its body (`srcide.js:outline`), when the outline is sure of the
    body: its closing brace exists and every `#if` branch inside leaves the brace depth where it found it (braces in
    a `#define` do not count, a continued line inside a string included). It replaces a shorter indentation range on
    its name line, because a column-0 `#pragma unroll` or `#if` mid-body, or an Allman brace after a parameter list
    over two lines, cuts Monaco's own fold short. That line's fold then hides the whole body, more than Monaco's own
    would, and the indentation ranges that start inside it stay. A range that reaches past the body, or one it would
    cross, keeps its place, and then the function has no whole range;
  - kind comment, which Monaco's Fold All Block Comments folds: a run of two or more lines that start with `//`, and
    a `/* */` or a backslash-continued `//` over two or more lines. A comment that starts its line takes the place of
    a range on that line only when that range holds nothing but the comment's lines (a `/* */` whose inner lines are
    indented); otherwise the code's fold wins, because a provider gives one range per line and the code's fold is one
    Monaco gives today. A comment that would cross a fold is cut back to where it nests, and dropped when less than
    two lines are left.

  Monaco keeps at most 5000 regions from a provider, so a function or comment range on a line of its own is added
  only while the indentation ranges leave room, and no indentation range is dropped to make room for one.

  The scanner reads braces in comments, strings, raw strings over lines and backslash-continued lines as the compiler
  does (line splicing before escapes), and a digit separator (`1'000`) starts no character literal.
- The Source header's fold button (`#srcFoldAll`) opens the same two-column
  [menu](TOOLBAR.md#the-fold-menu) as the SASS header. The Fold column offers every region, every function,
  functions without SASS and comments. Folding every function leaves a list of functions. The Unfold column
  offers every region, functions with SASS and comments. Unfolding functions with SASS also opens every fold
  inside and around them, including enclosing namespaces. The Ctrl+K palette lists the same seven actions
  under Collapse and Expand. The palette disables them while no source is open or folding is off.
  Each action sets regions in Monaco's folding model (`srcide.js` `flipFolds`),
  the way Monaco's own Fold All Regions works by kind, so every region and comments fold as Monaco's Fold All and
  Fold All Block Comments do. The four Monaco has no action for are in F1 as Fold All Functions, Fold All Functions
  Without SASS, Unfold All Functions With SASS and Unfold All Block Comments. A choice closes the menu and
  the status bar reports the result. If the button has moved into the drawer, the drawer stays open.
- A function has SASS when a row of the SASS listing on screen names one of its lines, from the first line of its
  declaration (a `template <...>` or a return type above the name) to its closing brace, at any inlining level,
  whatever `src.allLevels` says (`srclevels.js` `shownLines`). The listing is the function picked in the function
  list, the one whose rows the heat lane and the line highlights already mark. So with kernel `k` picked, `k` and
  the helpers inlined into it have SASS, and every other function folds: host code, a function nothing calls, a
  device function `k` calls without inlining, and the file's other kernels.
  The action folds a function only through its whole range; one without (see above) stays open, and the status bar
  says how many. A one-line or empty body has nothing to fold and is not counted. The status bar always says what it
  did and names the listing ("collapsed 5 functions without SASS in k: …"): which functions it collapsed, that they
  were already collapsed, or that every function in the file has SASS in it, since a fold of nothing looked like a
  verb that did not work. The listing's name is the one the function picker shows (its option's
  text), never the picker's value, which is the mangled symbol. A file with no function at all says "no function in
  this file". The functions without SASS are often below the lines in view (a
  reference twin at the end of the file), so a fold that changed nothing on screen still looked broken. So when no line any menu pick folded or unfolded is in view, the first comes near the top of the editor.
  The listing on screen is all the action reads, so it works in a view that holds only the picked function's rows
  (a one-function slice, a cancelled partial build). While no listing is on screen, no row carries line info, or
  the source has changed since the build (the rows name the built source's lines), the action says so and folds
  nothing. A kernel with no function leaves no listing on screen: `app_load.js` `loadKernel` empties `sassInsns`
  for it, where the previous kernel's rows once stayed and sorted the new file.
- A SASS hover never opens a fold: a hovered part inside a collapsed region keeps it collapsed, and the editor scrolls
  at most to the fold's first line, without moving sideways. A jump someone asks for opens the folds that hide the
  line (`srcview.js` `revealBand`), as Monaco does when the cursor moves there, so the part lands on its line. That
  means a click that pins a row (SASS, split, import-view, latency waveform), a pick in the SASS trace or ktime
  timeline, a click on a critical-wait entry, and a link. With a pane's jump set to no jump, its clicks light the
  source without moving it, so they open no fold either. A pin's later repaints (scrolling the SASS pane, a deps setting) and a ktime view switch
  re-light it without opening a fold the user closed since (`panes_highlight.js` `pinAnchor` passes `apply(true)` only
  for the click).

## Sticky scroll: why it is off

Monaco's sticky scroll keeps the enclosing scope headers (kernel, loop, `if`) pinned at the top of
the editor. The Source pane is short, so up to three such headers covered code and read as lines
stuck on screen, and because the outline provider returns no scope for some kernel heads (an
`extern "C" __global__ ... __launch_bounds__(...)` head), the pinned set was uneven too. So
`src.stickyScroll` defaults to false. The setting, the `kscope.toggleSticky` palette action and the
provider stay for whoever wants it. Monaco's own default is on, so every other Monaco editor on the
page (the SASS plain and diff editors, the plan editor) passes `stickyScroll: { enabled: false }`,
and a new editor must pass it too.

## Shortcuts the pane adds

| Keys | Action |
|---|---|
| Ctrl/⌘+Enter, Ctrl/⌘+S | build |
| Alt = / Alt − / Alt 0 (⌃ on macOS) | the UI scale, every pane and the header: bigger / smaller / 100 % (`ui.scale`; the page's key, not the editor's; Ctrl/⌘ + − 0 stay the browser's zoom) |
| A− / A+ (status bar) | the Source text alone (`src.fontDelta`) |
| F1 | command palette |
| Ctrl+Shift+O | go to a symbol in this file |
| Ctrl+Alt+O (⌥⌘O) | go to a symbol in the project, in the command palette (the page's key, so it works outside the editor too) |
| F2 | rename in this file |
| F12, Ctrl/⌘-click | go to the definition, or open the file an `#include` names (Monaco's own key) |
| F8 / Shift+F8 | next / previous problem |
| Alt+I (⌥I) | open the inline SASS row at the cursor in the ISA Atlas pane |
| Ctrl+. | quick fixes on an inline SASS row: `Use <head>`, `Open in ISA Atlas` |

Monaco's own keys (find, go to line, multi-cursor, comment, fold) are listed
in the shortcut dialog, which also lists the page-wide keys and the SASS
pane's. The dialog's rows are data in `srcide.js` (`KEYS_ANYWHERE`,
`KEYS_SASS`, `SHORTCUTS`); a key goes in the section of the module that
reads it, and the palette's rows (`cmdk.js`) must show the same keys.

## Known limits of the shortcut dialog

- The source editor's rows in the shortcut dialog are Monaco's, spelled with
  the Control key where Monaco uses it on a Mac (go to line, completions) and
  with ⌘ elsewhere; F1 in the editor lists the exact keys for the OS.

## Rules

- Occurrence decorations live in their own collection with their own
  classes (`mn-occ`, `mn-occ-cur`, `mn-occ-sel`). They never touch the
  part, role, heat or line collections, and hover highlights stay on top.
  They are overlay decorations (Monaco `className`), not inline ones: a
  ringed box a full line tall, drawn under the text. The heat tint and a
  hover are inline, on the text's own band, so they paint over the box's
  middle and the ring shows above and below them. An inline class shared
  the heat's span and drowned under it, and Monaco
  splits an inline range per token, so a ring would box `threadIdx`, `.`
  and `x` apart.
- Nothing marks the block around the cursor: no bracket-pair guides and no
  active indent guide.
- Every colour is a theme token. No raw hex.
- The IDE layer reads the editor through `SrcView._editor()`. The per-file
  model registry stays in `srcview.js`: an `#include` target that has no
  model yet goes through `SrcView.ensure` with the key `liveedit.js` uses,
  so the tab later opens the same model.
- Code that changes a Source model on its own goes through `SrcView.writeIf`.
  A writer that read the model before an await names what it read, the whole
  text or the model's version, and a model that has moved since stays as it
  is, so typing is never replaced by accident. `{now: true}` compares nothing,
  so it is only for a press that asks for that exact text and for a writer
  that read the model in the same turn. The file watch keeps its own conflict rule
  ([FILE_WATCH.md](FILE_WATCH.md)), which decides before it writes.
- Diagnostics come from the last build's markers (owner `nvcc`), for the
  artifact on screen only. The panel never re-parses stderr.
- Only the left mouse button pins or unpins a part; the right button opens
  the context menu. A pin draws its box (`.mn-pin`) over the part or line it
  holds, except inside an inline `__sass__` block, where the lit SASS rows say
  what is pinned and a box over the block's lines only hid them
  (`app_source.js` `pinMark`).
- The pure logic (word finding, occurrences, outline, declarations, include
  resolution, help lookup) has no DOM, so it runs in node too.
- ISA Atlas hints are Hint-severity markers (Monaco's dotted underline) with
  owner `isa-atlas`. They are advice, not problems: the problems list and
  F8 skip them, and a hint never says "error". The build stays the judge.
- The atlas card and hints show only inside a `__sass__` block body (one
  instruction per line, between the brace lines; labels, spans alone and
  `.` directives are skipped), only with a SASS ISA Viewer that serves
  `/api/atlas_resolve`, and at most 32 rows per pass, one request at a time.

## Go to Definition

F12, Ctrl/⌘-click and the right-click menu's Go to Definition and Peek are Monaco's own, behind the one definition
provider (`srcide.js:definitionFor`). They answer in the page from the text on screen, with no serve call: an open
file's model, unsaved edits included, and for a file with no model yet the artifact's text, from which the jump makes
its model. Only the person's own C, C++ and CUDA project files are searched (`SrcView.CUDA_EXTENSIONS`, the list
Monaco reads as cuda too), never a library header, a README's code fence or a script, and a file whose text the page
does not have is skipped. An `#include` line opens any project file it names.

`srcide.js:declarations` indexes one file. It takes the outline's functions, structs, classes, unions, namespaces and
macros, then walks the statements between them for function prototypes, variables and constants at file and namespace
scope, typedef and `using` aliases, enums and their enumerators, struct members and forward declarations. A struct
declared inside a function is that function's, not the file's. A literal `#if 0` group is skipped up to its `#elif`,
`#else` or `#endif`; no other condition is read, so both sides of any other `#if` count. A chunk the scan cannot tell
is a declaration, such as a for loop's condition, `std::cout << n` or a call's `&x` argument, declares nothing, and
after an initialiser that holds a `<` (a comparison or `foo<float, N>()`) the rest of its statement declares nothing.
An `if`, `while` or `switch` condition, or a `for` loop's first clause, declares only with an initialiser (`if (int x
= f())`, `for (auto& v : list)`), so `if (a && b)` declares nothing. A local `A & b` or `A && b` declares only with
an initialiser, and `A * b` declares nothing when `A` is a local or a parameter in scope, because then it is a
product.
A miss leaves the lookup to the file's index, which beats a jump to a line that declares nothing. Each index is cached by the
model's version, so nothing runs on a keystroke and a second jump scans nothing, and a function's parameters and
locals are read once per version, on the first lookup inside it. The scan takes about as long as the outline's own,
about 4 ms for a 1,551-line file in node.

`srcide.js:definitionsAt` picks the answer in this order:

1. the nearest parameter or local of the function around the cursor that is in scope there: its template
   parameters (in its return type too) and parameters, a lambda's parameters inside the lambda, a local to the end of
   its block (after a `case` label too), a struct declared in the function, and a for, if, while or switch header's
   variable to the end of the statement it heads, an if's through its else;
2. otherwise the definitions of the name (a body, or a variable that is not `extern`) before its declarations, and
   this file's before the other files';
3. on a definition, its declarations elsewhere, and on a declaration, its definitions, as IDEs do.

Several answers (overloads, the same name in two files) open Monaco's Peek, which lists them by file name, because a
file's model URI ends in its path (`srcview.js:mkModel`). Ctrl-hover previews the declaration's line. Monaco
guesses the preview's language from that file name, and the page ships no module for its own guesses, `c` for `.h`
and `cpp` for `.hpp`, so `srcview.js` registers `cuda` for the C, C++ and CUDA extensions, which wins the guess. After `.` or `->` only members answer (fields, and
functions declared in a struct or named `A::f`), or nothing. A bare name answers a member only when nothing else has
its name, so a type's name answers the type and not its constructors. A
keyword, a number, a CUDA built-in, a word in a comment or a string, and a name nothing declares answer nothing, so
nothing happens. The scan is textual: it knows no types and no scopes beyond the enclosing function, so overloads are
not told apart and a member is matched by its name alone.

## Go to Definition into library headers

With the Source group's "Go to definitions in library headers" on (`src.libraryDefinitions`, off by
default), a name the person's own files do not declare goes on to the library headers the build of the
kernel's version on screen read: CUB, Thrust, libcudacxx, a shipped library such as CUTLASS, and the toolkit's own,
never the host's (libstdc++, the C library). It needs "Library headers" on, and with that off it asks
nothing. `srcide.js:libraryDefinition` asks the serve which of those headers declare the name
(`library_symbol`), reads them one at a time in the serve's order (`AppLive.librarySource`, which calls
`library_source`), and runs this page's own `declarations` scan on each.

Which declaration answers:

- When the name follows `X::`, `X<...>::`, `X.` or `X->`, the page works out the class `X` names in one
  step: the class a `typedef` or `using` alias `X` in the person's own files names (the last name of its
  target before any `<`), else `X` itself. It sends that class as `library_symbol`'s `class`, which puts
  the headers that declare it first, and the first header that declares the name inside that class's
  braces answers alone. So `typename BR::TempStorage`, with `using BR = cub::BlockReduce<float, 128>`,
  opens BlockReduce's own `TempStorage`, after one header read.
- Otherwise each header's best declaration counts (a member after `.` or `->`, else not one, and a
  definition before a declaration). When one is best, it answers; when several tie and nothing tells
  them apart, every one answers, so Monaco shows its Peek list rather than a guess. A name that several
  headers declare then costs one read per header, up to the 8 the serve names.

The header opens read-only in Source at the name, through the same editor opener a cross-file F12 uses
(`openByUri`), and only then joins the kernel's library header tabs. From the Editor pane it opens in
the Editor pane; if that pane cannot show it, no cursor moves, so a jump never lands in the person's
own file. An `#include <...>` line naming such a header opens it at its first line (`libraryInclude`).

A Ctrl-hover asks what F12 asks, so its preview shows, but it changes nothing on the page: no header
joins the tabs and nothing is written in the status bar. Only a jump (F12, Alt+F12, Ctrl/⌘-click or
the editor's menu, within 1.5 s) may write a message there.

An answer is kept per build and question, so a second F12 on the same name asks nothing until the next
build the page sees complete, also one that makes the same cubin, after which the first F12 asks again;
a refusal, an error, a header that did not come, or a reply that knows no list for the build (a kernel
built before builds kept one) is asked again on the next F12. A reply that lands after another build came on screen (another kernel, or a
build of other code: `AppLive.buildIdentity`, the kernel's file and its cubin's sha256), during a look
at another version, or after the person typed answers nothing and makes no model, because its list and
its line belong to what was on screen when it asked. A function's slice or the full load after a parts
view is the same build, so a reply that lands after one still answers. Two lookups in
flight never share a header read unless they ask for the same header and copy. Nothing runs on a
keystroke or a build, nothing at all with the setting off, and nothing in a look at an older version,
whose headers the build on screen need not have read. When the only header that declares
the name is under a root this reader may not see (the toolkit's own headers for anyone but the studio's
owner), F12 writes "Defined in a library header that cannot be shown here." with the reason in the
status bar, and no header text is asked for. [LIBRARIES.md](LIBRARIES.md) has the serve's side.

## Go to Symbol in the project

Ctrl+Alt+O (⌥⌘O on a Mac), the palette's own "Go to symbol in project" row and the editor's F1 row of the same name
open the command palette with the query `$`, which lists the symbols of the project on screen
([COMMAND_PALETTE.md](COMMAND_PALETTE.md)). Ctrl+Shift+O stays Monaco's outline of the open file. Each row shows the
name, its kind (kernel, function, struct, enum, enumerator, typedef, macro, namespace or variable) and its file with
the line, and Enter shows the Source pane, opens that file in it and puts the cursor on the name, through the same
editor opener a cross-file F12 uses (`srcide.js:openByUri`). Choosing a row neither edits nor saves anything.

The rows come from the same per-file index Go to Definition reads (`srcide.js:ownIndexes`, then the pure
`projectSymbols`), over the same files: the person's own C, C++ and CUDA files, read from a file's model where it has
one, unsaved edits included, and else from the artifact's text. A file the page has no text for is left out. A field,
a parameter and a local are not listed, and a name the project defines lists only its definitions, so a header's
prototype or `extern` does not stand beside them. The palette reads the list once per opening, when the `$` scope
first asks and before it paints any row, and each file's index is the one cached by its model's version, so nothing
runs on an editor keystroke or a build. Measured in Chromium on the page (`SrcIde.symbolsOnScreen`), a three-file
project's list takes about 2.6 ms when no file has been scanned and under 0.1 ms once each is, and a project of the
48 example files (19,735 lines, 712 symbols) takes 44 to 51 ms the first time and 0.2 ms after.

The list holds the person's own files only, also with "Go to definitions in library headers" on: listing a library's
names as a query is typed would need a prefix search over every header the build read and rows that arrive after the
person's own, which is left for later. F12 on a library name reaches its header.

The key is Ctrl+Alt+O because neither Monaco, nor the page, nor Chrome on Linux, Windows or macOS uses it, and it
sits beside Ctrl+Shift+O. Where Ctrl+Alt is AltGr (Windows layouts such as Polish) and types a character there, the
key types it and the palette stays closed.

## The pane's chrome

What a first-time reader meets above and below the code (`webui/srcpane.css` holds its look):

- **A click on a line with no SASS says so.** The status bar shows
  `line N: no SASS in this function · line M has some ›` (`#srcStatNote`, a
  polite live region), M being the nearest line below, else above, that the
  heat lane counts. The lane counts the selected function, hence "in this
  function": a line of another kernel in the same file made SASS there. The
  button goes to M and pins its rows, as a click on its lane cell does. Only
  while the lane is shown and the text is the built one; blank lines say
  nothing. The note follows the lane (a repaint re-aims it or retires it,
  heat off retires it), goes on a subject change, the next click, a caret
  move or an edit, and after 8 s, but never while it holds focus or the
  pointer. A narrow footer (`ks-foot-narrow`, a phone included) shows the
  short face `no SASS in this function · line M ›`; Ln/Col and the
  problems chip step aside while it speaks (the build verdict, the squiggles
  and F8 still carry the problems). With the status bar off there is no note.
  The tutorial's tour says "click any line", and the first line a reader
  clicks is that comment.
- **A lane cell shows no popup**, because one covered the line it was about. The status bar's count carries its words, "click
  to light them up in the SASS pane" included.
- **The symbol slot** reads `outline` outside every function (the outline's
  door, Ctrl+Shift+O), never a bare `—`.
- **The build key** is written the way this platform writes it: `Ctrl+Enter`,
  or `⌘⏎` on a Mac, in the status line and in Build's hover alike.
- **A problem row says its place once**: the row's column names
  `file:line`, so the message drops nvcc's own `file(line): ` prefix (the
  Monaco hover keeps the whole diagnostic).
- **The notice row** (`#edHint`) is one line, its why behind `details` (muted
  and dotted, as in the build status). It speaks for what only this pane knows: a read-only look or
  import, a serve that has not answered, a compile-only serve. A missing GPU is not one of
  them: the header's `no GPU` chip says it (what still works, the why and the
  recipe in its hover), and the row stays away rather than repeat it.
- **An empty catalog** shows the welcome card without the blank, read-only
  editor box under it: `body.ks-nokernel` hides `#mon` and keeps its room
  (chrome.css, c8), so the footer stays at the pane's bottom. The first
  kernel marks the pane `src-has-kernel` (`LiveEdit.setKernel`), which hides
  a card drawn after it.
- **The footer keeps its layout.** A−, A+ and F1 commands keep their space while the build status
  ellipsizes. Narrow panes use the same width-based layout before, during and after a build. A cut status
  carries its full text on hover, unless an error already has its own hover. A build with problems moves the
  problems chip to the front of the editor bar (`webui/srcide.js:fitFoot`).
- **A build has one running face.** Compilation, proof, saving and patched-pane adoption all show
  `building…` with cancel available. Their details stay on hover. The final verdict appears with its complete
  elapsed time after the dispatch settles (`webui/livestatus.js:setBuildStatus`). A newer operation or a changed
  document prevents a late status from replacing the current one.

- **The build loop** keeps its compact face (`[switch] [N] s [step]`, unroll
  beside Build at 1600 two-column); each of its controls carries its own
  hover title, and the capsule's title is the whole sentence (chrome.js).
- **Tab in a code editor** always indents. The `?` list
  says so on its Tab row. The palette's "Leave the editor" moves the focus on,
  as does the same row in the editor's own F1 list.

## Jump

Jump is one choice per pane: `nav.jumpSource` decides
what a hover or click in the Source pane does to the SASS pane, and
`nav.jumpSass` what a hover or click in the SASS pane does to the Source pane.
Source defaults to `hover` and SASS to `select`. The options read "hover",
"select" and "no jump", since each face's tooltip says what jumps where, and "no jump" is
stored as `never`. A screen reader still hears the whole "hover jump" and
"select jump" in the button's name. Each face is a button in its own header
(`#edJump` in Source, `#sassJump` in SASS, wired by `app_source.js`
wireJumpButtons), and a click steps hover, select, no jump and back. The three
words share one grid cell, so the button keeps its width. The settings dialog
shows both under Source pane › Highlight.

The two replaced `nav.jump` (one choice for both panes), which
had replaced the bool `nav.jumpOnHover`. At load a saved `nav.jump` carries
into each pane's setting that holds no choice of its own, a saved
`nav.jumpOnHover: false` reads as `select` for both, and both old keys are
consumed (`settings_migrate.js`). An imported settings file maps either
old name onto both (`RENAMED_IDS`, where the newer `nav.jump` wins).

- **hover** (hover jump): a hover in the pane lights and scrolls the other one.
- **select** (select jump): a hover joins nothing across panes (the Monaco hover in
  `app_source.js`, the listings' `[data-part]` hover in `panes_highlight.js`
  wireHover, the line-level `[data-lk]` hover in `app_sass.js`); a click
  still pins and jumps.
- **no jump**: a click still pins and lights the other pane, but no pane
  scrolls or switches its file tab. An explicit link, such as the SASS
  trace's register-state link, still jumps (`highlightPart(p, {jump: true})`).

Every reader names the pane a hover or click came from, as
`Panes.jumpOnHover(from)` and `Panes.jumpFollows(from)` with `from` set to
`"source"` or `"sass"`:

| Reader | Pane |
|---|---|
| the Monaco hover and click, the source line joins (`applyLineHl` from `app_source.js`), `srclevels.js` line hovers | Source |
| the other part-bearing views: split source, PTX, the CUDA trace grid, variables (`panes_highlight.js` jumpPaneOf: any wireHover container outside `#sassPane`) | Source, because they show the code or values the SASS was compiled from, and they kept the behaviour they had |
| SASS rows' `[data-part]` and `[data-lk]` hovers and clicks, a SASS row's source frames, the file-tab switch and editor reveal a SASS-side highlight makes | SASS |
| the SASS trace (`outputpane_traces.js`), the ktime table and the latency view | SASS, because their rows are SASS rows |

`highlightPart` takes the pane as `opts.from`. Without it, origin `"source"`
means the Source pane, a lit element (`opts.srcEl`) names its own pane
(`Panes.jumpPaneOf`: `"sass"` inside `#sassPane`, else `"source"`), and
anything else is the SASS pane. The callbacks see it as `how.from`, and
`Panes.highlightFrom()` gives the current highlight's pane across repaints.
A windowed pane repaints by replacing its rows, so
a pin decides its pane when it is made and closes over it: a detached element
has no pane (`jumpPaneOf` answers null). A re-run of a highlight already
made moves no pane, reveals nothing and switches no tab, whatever the
settings say (`opts.still`, seen as `how.still`). This covers a pin reapplied
after a repaint or settings change and a pinned line key restored after
an import-follow reload (`AppLive.selectLineKey`). A pin's first apply is the click, which jumps as its
pane allows: a Split Source part click with the Source pane's select jump
reveals its SASS rows. The Source editor never scrolls under its own pointer:
a hover or press there lights and moves the other panes but reveals nothing in
the editor itself (`app_source.js` `fromEditorPointer`). A press there once
brought a line outside the editor's middle half to the middle under a pointer
that had not moved, so a double-click's second press landed on another line.
The line-level `[data-lk]` rows (SASS, Split Source, PTX and the IR ladder)
follow their own pane's choice through `applyLineHl`'s `from`, and the IR
ladder moves its SASS marks as the pane that lit the line allows. A hover in a
SASS-row view (the SM Latency Timeline, ktime, the SASS trace) moves the listing only
with the SASS pane's hover jump; a click or pick moves it unless there is no
jump. Clicking a row in the SM Latency Timeline pins it and jumps as
a SASS row's click does. An instruction with no part joins its source line by
its line key, and the pin shows the row's detail until its release. A line lit by one pane is lit again when
another pane selects it, under that pane's choice, and a row without a line
key clears a lit line only when the pane that lit it joins on hover. ktime's
"follow SASS" toggle (`kt.followHover`) is an explicit opt-in, so its dwell
follows the listing whatever the SASS pane's jump setting says, while no pin
holds.

While a pin is active, no hover moves the pinned mark, replaces the pinned
detail or scrolls any pane, in any pane, and no light a hover made outlives a
pin being set, re-pinned or released. Two pieces carry it.

- The pin empties every pane's hover layer in one place
  (`panes_highlight.js resetHoverLayers`): before a new pin draws, and after a
  released pin's marks go. Each pane registers the function that empties its
  own hover layer, never its pin's, with `Panes.onHoverReset`. The Warp
  timelines (the Execution pane's, the A | B comparison's B, their activity
  graphs) share one reset and one held check through `Ktimeline.resetHovers`
  and `Ktimeline.setHeld`, which outputpane.js sets once, so the widget never
  reads `Panes` itself.
- Under a pin, a hover guard skips only its lighting, never its clearing. A
  pane whose hover and pin share one layer (the SM Latency Timeline's SASS mark and
  detail line, a SASS trace record's source line) skips the whole hover there,
  since its clear would take the pin's mark; its hover layer is empty under the
  pin anyway, because the pin reset it. The Split Source, PTX and other
  `wireHover` panes go through `Panes.highlightPart`, which refuses an unforced
  call while pinned.

A Warp timeline pin (a click on a band or a mark, N and P, a strip row, a SASS
wait cell's click) is the page's pin too: the widget's `onPick` reaches
`Panes.pinAnchor` (`outputpane_ktime.js holdKtimePagePin`), so the hover layers
empty and hold as under any pin, and the timeline's release releases the page's
pin. The pin has no element of its own, so it names the Warp timeline tab's
panel as its host (`Panes.pinnedHost`; not `#ktHost`, which a run card's
result swap replaces): closing the Execution pane, or maximising another pane,
releases it as it does a pin inside that pane. Maximising the Execution pane
keeps it, and the announcement then says "Escape releases the pin before it
restores the workspace": the pinned tips, the timeline's full window, a
timeline-only view and the pin each take an Escape of their own first. A
click the timeline acts on itself (a band, a mark, a box, a warp label, a
dense row, a strip row, a card row, the end of a drag) is marked
`kscopeOwnClick`, and a pinned tip (`.kt-pintip`) is in `PIN_SKIP`, so the
page's click-to-pin leaves both; an empty click in the timeline unpins as a
click elsewhere does. Another pin or a click elsewhere releases the page's pin
and puts out the timeline's light in the other panes, while the widget keeps its
own pinned band and tips until they are closed. A row link in a pinned tip
(`ktimeGoto`) pins the same point again with that row's source lit, so the
page's pin stays ([OUTPUT_PANE.md](OUTPUT_PANE.md#the-warp-timeline-tab)). Escape closes
the innermost thing only: its first press closes the pinned tips (kttips.js),
and a later press, once no tip or other layer of the widget is open, releases
the page's pin.

The hover paths listen to different events (mouseover, the SM Latency Model's
pointerover, the warp timeline's mousemove that also drives its tip and drags),
so no single event gate could tell a highlight from a tip, a menu or a drag.
That is why each pane must take part in both pieces above. A pane's own transient cue that leaves
the pin alone may stay: the tooltips (the warp timeline's tip still follows the
pointer), the SASS range's foot line, a SASS diff's moved-row partner, a SASS
blocks edge's two end cards, and the SM Latency Model's scene, which follows the SASS
row under the pointer by the `sass-row-hover` contract (app_lines.js) but
lights and scrolls nothing outside its panel.

The migration runs once per browser, behind the localStorage marker
`ks:settings@1:jumpPerPane`. Choosing a pane's default removes its key, so
without the marker a tab still on older code that wrote `nav.jump` again would
override both choices at the next load; after the first run an old key is only
dropped.

`sass.follow` still decides whether the SASS scrolls on a hover; the Perf
Model's own hover follow (`sass.pipe.jumpOnHighlight`) is separate. A keyboard
caret move joins nothing either way (no caret join exists).

## The Editor pane

The Editor pane (`editorpane.js`, pane id `editor`, off by default) is a plain Monaco editor beside Source. It replaced the source
drawer's "two editors" (`src.twoEditors`, retired by `settings.js` retireIds).
It shows the Source pane's own models (`SrcView.createPlain` and `showPlain`;
SrcView keeps one model per file), so an edit in either pane shows in the other
at once, with one undo history, and it is read-only wherever Source is
(`LiveEdit.fileModel` names the model, its text and its options for both).

It is linked to nothing: no heat, lineinfo, hover links, tints, jumps or
SASS-driven scrolls reach it, and its header says so ("unlinked: no SASS").
Its tab strip (`#epTabs`, built with the Source tabs by `app_load.js`
buildTabs) picks its own file, so it can show another file than Source; a
document switch keeps its file when the new document has it. The library
headers a build only lists show no strip on their own, so a one-file kernel
loads without one; the first header either pane shows for a kernel brings the
strips up for that kernel (`app_load.js` showLibraryStrips). Auto build and
watch are set only in the Source header and apply to edits in either pane,
because `liveedit.js` and `filewatch.js` watch the models, whichever editor
typed. Ctrl/⌘-Enter builds from it as from Source. Monaco is made only when
the pane first shows.

## Kernel lenses

When the artifact holds more than one function, the Source pane draws a line
with no number (a Monaco CodeLens) above each `__global__` kernel's
declaration (`fnlens.js`, `FnLens`). The declaration
starts at its first token after any preprocessor lines (`srcide.js` outline's
`declLine`), so a `template<...>`, `__launch_bounds__` or `extern "C"` line
keeps the lens above the whole head. The active kernel's line reads "active
kernel" and is no link. Another kernel's reads "make active", and a click
switches to it through the function picker's own path (`app_load.js`
requestFunc), so a slice or a partial view loads it the way the picker would.
The lenses follow every switch through `kscope:subject`, and the picker's
rebuild after a cancelled build.

A kernel matches the artifact's functions by base name (`FnNames.base`), in
one function, `FnLens.declIn`, which the jump below shares. That
covers kernels local to their file under the names nvcc gives them.
Without `-rdc`, `static` changes nothing and an anonymous namespace is a
`_GLOBAL__N_…` part of the mangled name. An `-rdc` or `-ewp` build also puts
the file's `__nv_static_<n>_<file id>_` prefix before both kinds
(`app_lines.js:fnUnstatic`), so the picker and the breadcrumb show these
kernels by name too. A
template built more than once gets one lens per build, each with the mangled
tail the picker shows ("make active ‹IdEvPdS0_›"). Overloads and same-named
kernels in different namespaces share a base name, so the build's rows decide:
each function's lens goes on the kernel whose span holds one of its attributed
lines (a row's `src_line`, or its `line` where no split renumbered the file,
and its inline frames). Without such a line (no rows, a slice's other
functions, a file stamped `line_numbers_unknown` or an ambiguous basename,
which place no line, as `app_lines.js:classifyLineKey` rules) the function
gets a lens on every kernel of its name, as a base name alone allows. Those lines are
compared with the outline of the text the build compiled, never the edited
text, and the chosen kernel is carried to the edited text as the same name at
the same place among its namesakes (`fnlens.js:carry`). When an edit since the
build changed how many kernels have that name, the function gets no lens until
the next build. A function none of
whose SASS rows the artifact attributes to the file on screen gets no lens in
it (a slice's other functions are not loaded, so they get lenses wherever
their name is). Only kernels get a lens, because
the active function is always a kernel, and the outline reads no macros, so a
kernel declared through a macro gets none, nor does one whose name and `(`
sit on different lines. Monaco's lenses are off in the
Editor pane (`codeLens: false`) and in its diff editor (the compare view), so
the lenses stay in Source. Monaco repaints a lens only when its line is in
view.

## Jump to a kernel's declaration

A kernel, target or project the person picks in a menu (the breadcrumb's
menus, kernel search, the native `#kernel` and `#func` selects, the command
palette) scrolls Source to that kernel's declaration once the pick paints, and
the line flashes once in the accent (`SrcView.markLine`, `.mn-jump`); the
focus stays where it was. This makes it easy to move between kernels in a file
that holds many of them. `fnlens.js:declOf` finds the file: of the
build's files, its library headers and the project's other files, judged on
the text the build compiled, the one file where `declIn` finds the kernel, or
else the one file whose kernel span holds an attributed line
(`fnlens.js:pickFile`). Two files left, such as static kernels in `a/k.cu` and
`b/k.cu` whose rows both read `k.cu`, are no answer: the view stays and nothing
is marked. A multi-file kernel opens its file first, and the declaration is
carried to the text as edited since the build the way the lenses carry it.
With no rows to go on (a slice's other functions) the base name alone decides,
and of several kernels of that name in the file none is chosen, so nothing moves. An unbuilt agent workspace, which announces no function, jumps by the
kernel the person picked or else by the workspace's entry name
(`workspace.function`).

Only those menu handlers arm the jump, through `FnLens.pick(coords, go)`. A
kernel picked with no place of its own (the function select or menu) belongs
to the subject it was picked on. The first subject announced after the pick
(`kscope:subject`) ends it: it jumps when that subject is the pick, and
otherwise the pick is dropped, so a navigation that supersedes it also ends
it. `app_load.js` tells `FnLens.noteLoad` every artifact load: the load the
pick's own navigation starts becomes the pick's file, and a failed load or a
load of another file ends the pick. A pick of the subject already on screen is
spent at once, but only when its navigation started no load and none is in
flight, and a pick expires after 30 s. A kernel that is only in a project file
outside the build is found only once the project's files have arrived
(`refreshProjectFiles` is asynchronous), so a target pick right after opening
may not jump to it. Every other road to `requestFunc` or `KSubject.navigate`
(the boot's pick, a hash link or edit, a restored session, an agent's go, a
lens click, a version pick) arms nothing, so the view never moves under the
person.

## Imported DSL kernels

An imported artifact ([IMPORT_BINARY.md](IMPORT_BINARY.md)) shows its Python files, keyed
by display path, read-only, in Monaco's own python grammar
(`SrcView.open(key, text, {language: "python"})`; the grammar is the one
vendored chunk `vendor/monaco/vs/python-Cr0UkIbn.js`). The CUDA-only IDE
parts (the help table, `#include` resolution, nvcc markers) find nothing
there to act on. Hover and click-to-pin still join each line to its SASS
rows and to the IR Ladder.
