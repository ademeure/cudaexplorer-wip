# Mega artifacts: the size guard, slices, row caps and long functions

A megakernel's artifact can be over 100 MB. One build of the DeepSeek V4
megakernel had two functions of 52,930 and 43,218 instructions in a 115.6 MB
artifact. The web UI used to fetch such a file whole, parse it on the main
thread and paint every row, which froze the tab for about 8 s on a fast
machine with a local serve, and the saved-kernel restore reloaded the same
artifact on every reopen, so the tab could not escape it. The rules below keep
a big artifact responsive: the main-thread block on load fell from 6.4 s to
about 0.8 s, the SASS rows in the DOM from 60,484 to a few thousand, and the
JS heap from 235 MB to 24 MB while the banner shows.

## 1. Never load blind

`loadKernel` learns the artifact's size before it reads any body. It takes the
index row's `bytes` field when the row has one (`pipeline.run_pipeline` and the
live recompile write it, and `/api/subjects` rows carry it too), and otherwise
the GET's own size, cancelled after the headers when it is over the limit.
There is never an extra HEAD request or a second fetch on the small path.

Over `MEGA_LIMIT` (25 MB, `webui/app_load.js`), the picker shows a banner at
once that names the file and its size and offers two choices: **open one
function** (the slice path below) and **load whole artifact anyway**. Consent
is per file and per session. The restore of the saved kernel at boot goes
through the same guard.

Under that limit but over `SECTION_LIMIT` (2 MB), the first paint loads only
the sections the visible panes need (`split_insns`, `flow`, `register_map`,
and `orig_insns` when the plain-lineinfo overlay is the saved mode). The other
sections travel when their pane opens. One 24.9 MB artifact became a 1.3 MB
first fetch this way.

## 2. Load the slice, not the world

`GET /api/artifact_slice?name=<file>` (`serve/artifact_slice.py`) returns part
of an artifact:

- `function=<mangled>` keeps one entry of `functions`, with every global
  section intact.
- `sections=` names the heavy sections to include (`split_insns`,
  `orig_insns`, `ptx_insns`, `flow`, `latency`, `register_map` and the global
  `ptx_source`). The small sections always ship. `function` and `sections`
  compose, and `sections` alone keeps every function.
- `fields=` projects dotted paths, and `rows=[lo, hi)` cuts the row-indexed
  values (`ROW_RULES` in the same file).
- With none of these, the reply is the `slice` descriptor alone: every
  function in artifact order with its instruction count and the total bytes.
  The banner's picker needs only this.

Kept values are byte-for-byte the artifact's, dropped sections are absent and
never stubbed, and an unknown function, section, field or artifact is a
structured refusal that names what exists. The artifact is parsed once per
version and shared with the serve's other readers (`serve/artifact_parse.py`),
and the descriptor is cached by file identity.

The UI renders a slice under the artifact's identity, with a `slice: <fn>`
badge on the subject line and in the build chip. The function selector lists
all functions, and selecting one that is not loaded fetches its slice
(`requestFunc`). Work across functions needs the full artifact, and the
badge's tooltip says so. When the function list cannot be read, the banner
offers only the full load and says why.

The "open one function" answer holds while the file stays on screen. A reload
of the same file (coming back from a look at a version, or a rebuild) opens a
slice of the function it asks for, or of the one last opened, without the
banner. A function the file no longer has brings the banner back, and opening
another file drops the answer.

## 3. No unbounded rows

The list views (`Panes.renderInsns`, `SassFlow.renderList`) are windowed by
`webui/rowwin.js`: only the rows near the scrollport paint, between spacers,
so the scrollbar still measures the whole list. Lists of 600 rows or fewer
paint whole.

The blocks view cannot window its cards and rails, so it draws at most 5,000
rows (`Panes.insnCap`) and ends with one cut line from `Panes.capRowHtml`:
"showing first N of M rows — show 5,000 more / show all". The line wraps, so
both buttons stay inside the card in a narrow pane. The cap resets on every
function or kernel switch.

"show all" works but costs time on a megakernel. On the DeepSeek V4 Flash
megakernel (34,344 rows drawn as 2,752 cards), the press was one 1.3 s task
and the listing settled 2.4 s after it on a loaded Linux host. Cards fill as
they come near the scrollport and empty far from it, but style and layout
still visit every card, so scrolling ran at about 117 ms per frame against
35 ms with the cap. A card is not windowed inside itself, so a single block of
tens of thousands of rows is far slower.

## 4. Aborted, not orphaned

Every superseded artifact load is aborted with an `AbortController`, and a
consented big body streams in chunks, so the abort lands mid-transfer.
Switching kernels or projects never waits on a mega-load.

## Long functions

A function with more SASS rows than `LONG_FUNCTION_ROWS` (32,768,
`serve/long_function.py`) is a long function. The SM Latency Model
(`sass_pipe`), the Warp timeline (`ktime`), the SASS trace and the CUDA trace
work on a section of a long function, never on all of it, and the sections of
one request may reach at most `LONG_FUNCTION_ROWS` rows together. A request
that would reach more is refused with `needs_section`, whose `detail` gives
the function's `rows` and the `most` allowed, and whose hint names the op's
own keys for a section (for the SASS trace, `range`, `ranges` or
`sass_blocks`).

The row count is read from the cubin's ELF section table alone (the
function's `.text` section size over 16), so the refusal costs no
disassembly. `/api/status` publishes the limit as `long_function_rows`, so the
page refuses the same requests without asking the serve. The limit exists
because the SM Latency Model's walk of a 190,152-row composed kernel took the
serve 94 s cold and answered 94.8 MB, which the page then took 16 s to draw.
