# SASS provenance: where each instruction comes from

A SASS row inside inlined calls carries a stack of source locations, not one
line: `inline_frames` in the artifact, deepest first, from `nvdisasm -gi`.
The deepest frame is often a one-line helper (an `asm`, an intrinsic) that
says nothing about *which* multiply or load it is; the frame that
discriminates is usually one or two call sites out
([LINEINFO_ATTRIBUTION.md](LINEINFO_ATTRIBUTION.md)). This page defines one
index over those stacks and the three surfaces that read it:

| surface | where | reads |
|---|---|---|
| the SASS footer and the source stack panel | `webui/srcstack.js` (`window.SrcStack`), app.js | the listing on screen |
| `lineinfo-split provenance` | `src/lineinfo_split/provenance.py` | an artifact file |
| `POST /api/sass_provenance` (and the MCP tool of the same name) | `serve/provenance_ops.py`, `serve/op_schemas.py` | an artifact of the serve |

The JavaScript and the Python implement the same rules, and must give
identical keys, ranks, groups, `direct` counts, primary keys, resolved frames
and dead-tail cuts over the same artifact. The
Python reads JSON values as JavaScript does: a number is a double, and
`String()`, `Number()` and `>` keep their JavaScript results, so a key the
web UI builds names the same group in the Python.

## The stack

For each non-label row, its frames are its `inline_frames`, or the legacy
`inline` pairs `[file, line]` when `inline_frames` is missing or empty (an
empty list is no chain). New artifacts write only
`inline_frames`, because a megakernel's rows carried the chain twice. A row without a chain but with lineinfo
(`file`, `line`) is a one-frame stack made of its own `file`, `line`,
`src_line` and `part`. A row without lineinfo has an empty stack.

A frame marked `glue: true` is left out of the chain. The Inline SASS restore view
(`serve/inline_sass_build.py mark_glue_call_frames`) marks every call frame, never a row's deepest, that sits on
a glue split line (`inline_sass.glue_keys`, the frame's file matching the key's whole, so a library header's
label never takes a project file's key): in a block's marker twin, that is the marker loop calling a binder's
marker store. The plain listing (`orig_insns`, read when `src.hoverHighlight` is "plain") names marked lines, and a
call there is marked when every split line its marked line became is a glue key. That call is the rewriter's
code, so the source pane's "All inlined frames" never lights a binder's rows on the body line, and the binder's
rows keep lighting its argument. Since every reader takes the chain from here, the frame also leaves the binder
rows' source stack in the SASS pane, the provenance groups (the footer, `rowsThrough` and `sass_provenance`), the
heat lane's "via inlining" totals, and the call sites ktime's mark placement reads
(`serve/ktime_marks.py _base_call_sites`). A patched build's rows carry no such mark.

The row's **primary frame** is its own attribution: `{file, line, src_line,
part}` of the row itself, resolved like any frame. It is usually the deepest
frame. When the deepest frame is a header and the pipeline attributed the row
to the project line that called it (project-first), the primary is that
line: the one the SASS pane and the source highlight use. If no frame of the
chain has the primary's key, the primary joins the stack as its deepest
entry, so a row always belongs to its own group.

The artifact stores frames deepest first. Every surface SHOWS them
outermost first, like a stack trace: depth 0 is the kernel's own line, the
last frame is the innermost inlined location.

## Library headers

A frame in a library header names the header by its label: the path under the library root that
the compile searched, such as `cub/block/block_scan.cuh` (`library_sources.py`). gcc's own include
directories hold a `stdint.h`, a `stddef.h` and a `limits.h` as the C library's do, so their labels
begin `gcc/` (`gcc/stdint.h` beside `stdint.h`). Two shipped libraries that hold one relative path
still give one label, which the index lists as ambiguous and unreadable. A project frame names a
basename, as before. One list of directories (`library_sources.roots`) both labels a header and
bounds what a `#line` can make a serve's build size and hash. It holds the toolkit's include
directories, each shipped library's, and the host's C++, C and gcc headers, a release's own
compiler's included. The artifact's `library_files_index` lists every header a chain reaches, with
its `root` (`cccl`, `toolkit`, `host`, or a pinned library's name), the rows it carries
(`insn_count`), the rows whose chain passes through it (`rows`), and, when the serve may read it,
`readable`, `bytes` and `sha256`. One header that the line table cites under two spellings, such as
a link and its target, is one file.

A serve's artifact holds no header text. The page lists the readable headers behind "+N more",
each marked as a library file and read-only, and asks `library_source {name, path}` for one
header the first time a person opens it. The serve reads that header by its label under its root,
and only while it still has the recorded sha256. A root may hold one label in several of its
directories, so each is tried, and the header has changed only when none has those bytes. Opening
the stack, or walking it with the arrow keys, asks for nothing. A header with no text yet still
groups, counts and steps.

Two settings bound this. "Library headers" (`library_depth`, a person's own, on by default) off:
a build drops every library frame and lists no header (the artifact says `library_depth: false`).
A row whose own location is in a library header (under `lineinfo_mode` "deepest", or in a kernel
defined in a header) moves to its deepest frame in the person's files, and with none it has no
`file` and no `line`, as a row without line info has none. The page shows only the person's own
frames for any artifact, with no request. The owner's `library_text_owner_only` names the roots
whose text only the owner may open (the toolkit's by default: NVIDIA's licence does not allow
showing those files to others); the frame still shows.

## Resolving a frame

A frame names a basename and a SASS-reported line. It is resolved to what
the Source pane shows, in this order:

1. **Owner.** The one loaded file (project files, then embedded library
   headers) whose basename equals the frame's file. No owner: the frame
   keeps its own line as `shown`; a header that is not embedded still
   groups, counts and steps (`← k/N →`), though the Source pane has no
   text to light for it. Several owners: the basename is ambiguous and
   nothing is shown (no part, a `r:` key). A project basename that
   `library_files_index` lists is ambiguous too: the producer lists one
   only when the SASS also names a library file of that basename
   (`skip_reason` "basename collides with project file …"), and since a
   basename cannot tell the two files apart it links neither.
2. **Line map.** A project frame without `src_line` (older artifacts) maps
   its line through the split source: `#line N` directives set the logical
   line, and the file's `line_map` turns the physical split line into the
   original one. The row anchor (below) overrides the result. A file whose
   entry the producer stamps `line_numbers_unknown` places no frame by
   line at all, in plain-lineinfo mode and imports too, a stored
   `src_line` and `part` included, and plain mode is not offered while
   any file is stamped. The stamp names the `#line` that caused it
   (`{"file", "line", "directive"}`, with `"names"` for a named file).
   The producer reads every file with the
   proof's directive scan, which skips comments and strings
   (`pipeline_rows.mark_unplaceable`, `verify.line_facts`). A `#line`
   whose operands are not a plain number and a string literal (a macro,
   as in `#line LN`) stamps every project file, since it may set any
   number and name any file; a `#line` that names another project file
   (its name read as a C string, escapes decoded) stamps that file, and
   every other file with that basename, which the line table then
   credits with code from the first; and a literal `#line` that begins a
   run of the file's own lines whose numbers an earlier line of it took,
   under any file's name, stamps that file (`"repeats"`), since the line
   map reads no names and then gives two of its lines one number. The compiler's numbers there are unknown here and may
   repeat numbers before the directive, so the frame shows nothing
   (unmapped) rather than a line its number only repeats. The page never
   judges a directive for itself, and the producer gives such files' rows
   no `src_line` and no part. The Source pane mark and the
   split pane (`app_lines.js`, `app_sass.js`) read the same stamp.
3. **Part.** A frame with no `part` field (an older producer, or a
   partless recompute of a patched cubin) takes the part whose `out_line`
   is the frame's split line, in the part's file. A part without `file`
   belongs to the main file: `files[0]`, or for an artifact without
   `files` the one file the web UI makes of it, `<kernel>.cu`. It never
   takes a `synthetic` part: that is inline-SASS glue, and no row may name
   one. A frame whose `part` is `null` keeps it: the producer's join found
   no part on that line, and the source highlight shows the frame's
   `src_line`. Looking one up anyway moved the # tooltip, the footer and
   the stack off that line. A patched inline SASS row on a glue line, for
   example, would show the `__sass__(...)` header.
4. **Part line.** A frame with a part shows the part's `start_line`.
5. **Shown.** `src_line`, else the frame's own line for a library header or
   in plain-lineinfo mode, else nothing (unmapped).

The row anchor of a key `file:line` is the `src_line` of the first row, in
listing order, with that `file` and `line` and a `src_line`.

In plain-lineinfo mode (`src.hoverHighlight = plain`, the listing is
`orig_insns`), steps 2 and 3 are skipped.

## Keys

Each frame gets one grouping key. There are two groupings:

- **`part`** (sub-expression, the default): a frame with a part groups by
  the part. Span twins, two parts over the identical `(file, start_off,
  end_off)`, are one sub-expression: every part maps to the smallest id of
  its span. A part without `file` is the main file's here too, so it pools
  with a part whose `file` spells the main path. A frame without a part
  groups by its line.
- **`line`** (lineinfo): every frame groups by its source line.

| key | meaning |
|---|---|
| `p:<part>` | a sub-expression (canonical twin id) |
| `l:<path>:<line>` | an original line of a loaded file (`path` = the file's path in the artifact: its project path in a project build, `l:a/x.cu:12`; `<name>.cu` in a single-file one) |
| `r:<file>:<line>` | the SASS-reported location, unmapped (header not embedded, ambiguous basename, no line map) |

## Groups and ranks

The group of a key is every row whose stack holds the key at ANY depth, in
listing order (address order; labels skipped). A row counts once per key
even if two of its frames share it.

A frame's **rank** `k/N`: the row is the `k`-th of the `N` rows of the
frame's group. Stepping `←`/`→` on a frame moves to the previous/next row of
that group; the stack of the new row holds the same key, so the same
sub-expression stays selected. `direct` counts the rows whose PRIMARY frame
has the key (the rows that are this sub-expression's own); the rest reach it
through inlining.

The index stops at `CAP` = 400 000 entries, one per row and distinct key of
its stack, and says so (`truncated`); later rows are not indexed.

## The dead tail

ptxas ends every function with a branch that jumps to its own address and
NOP words that pad the function to its alignment. Nothing reaches them, and
they carry the kernel's last line, its closing brace, as its `EXIT` does:
counted, they would put a dozen or more rows in that line's group, where the SASS pane lists the `EXIT`
alone. The pane hides them (the setting `sass.showTail`, off by default)
and indexes what it lists, so the listing is cut FIRST: the dead rows are
in no stack, group, rank or count. The cut is a suffix, so every row that
stays keeps its position `i` and its `idx`.

The rule and its proofs are
in [SASS_VIEWER.md](SASS_VIEWER.md), "The padding at the end of every
kernel": that section is the contract. `webui/sasstail.js` implements it
for the web UI, and `src/lineinfo_split/sass_tail.py` is its Python twin,
which must give identical answers. Where the
JavaScript throws on a malformed `flow` (a null block or edge, `edges` that
is not a list), the Python hides nothing.

The proof reads the function's `flow`, the split build's CFG, when there is
one. The web UI cuts both lineinfo modes with it: in plain mode the pane
lists the split rows re-attributed from `orig_insns` (app_source.js
`plainOverlay`). The document reads `orig_insns` itself. When they read as
the split rows do (the same labels and instruction text), the flow cuts
them at the same place, the pane's. A verified build reads the same:
verify.py compares the instruction text, whose branches name their labels,
and the
pane offers plain mode only for a verified build. `orig_insns` that read
differently are another build's code, which that CFG says nothing about:
they are cut on their own rows by the proof that needs no CFG, and a trap
without its label row, which only a CFG can prove dead, stays.

`--tail` (`tail: true`) keeps the dead rows, as `sass.showTail` does.

## The web UI

- **SASS footer.** Left of the register view, the hovered or selected
  row's two groups, its line first: `7 line · 5 op`. The line figure is
  the row's primary key in the `line` index, the op figure its primary key
  in the `part` index. Each is `N +M`: `N` = `direct`, `M` = the rest of
  the group (the rows that reach it only through inlining). When both
  figures are the same numbers, or the row has no sub-expression, one
  figure says it: `12 SASS +3`. A hovered source part shows its
  sub-expression with the line of its frame (`keyOf(f, "line")`); a hovered
  line shows the line alone. The tooltip spells both out with the
  sub-expression's and the line's text. Then a stack button with the row's
  stack depth. A pin freezes the footer with every other highlight.

  Both indexes are built together when the listing renders, from ONE
  resolution of every distinct raw frame (a frame is
  `{file, line, src_line, part}`, so its content is its key), and are
  rebuilt together when the rows, the artifact or the lineinfo mode
  change. The footer's column is as wide as the widest face the function
  can make (every row's pair, every sub-expression with its line, every
  line alone), set at that build and never on a hover. The heat lane's
  number for a line, with all levels off, is the footer's line `N` for any
  row the line owns: both count the rows whose own attribution it is.
- **Source stack box.** The stack button opens it (a SASS row click only
  selects the row). One level per frame, outermost first, the primary frame
  selected. Every level has two navs: its
  sub-expression's (`op`, the `part` grouping) on top and its source line's
  (`line`, the `line` grouping) below, each `←  k/N  →`. The line's `N` is
  never less than the op's. A level without a sub-expression (a header
  frame, a line without a part) shows `–` for the op. A two-line legend,
  `op` over `line`, sits above the counts. The primary frame's location
  reads in the text's colour and weight (the other levels' are muted), and
  its hover and its
  accessible name say "this row's own attribution".
- **The active grouping.** The grouping last stepped is the active one
  (bold and underlined on the selected level). It decides what the source
  pane lights (the sub-expression, or the whole line) and which rows the
  SASS pane marks. A line step lands on the new row's level on that line:
  the one at the same depth when several are, else the outermost. Keys:
  `↑`/`↓` pick a level (the grouping stays), `←`/`→` step its op (a level
  without one steps its line), `Shift+←`/`→` step its line, Esc closes.
  An Esc that something open over the box takes (the palette, a popover,
  a menu), or one that closes the Timeline's kept tips, closes only that;
  the next one closes the box.
  Alt, Ctrl and ⌘ with an arrow stay the browser's.
- **Where the box sits.** It is a floating box
  ([CHROME.md](CHROME.md) "Floating boxes"): drag it by its bar, or move it
  with the arrow keys on the grip at the bar's left (Home, or a double-click
  on the bar, puts it back). It is always fully on screen and opens where
  you last put it (the hidden setting `sass.stackPos`). With nothing stored
  it opens with its left edge at the stack button and its top a quarter of
  the way down the SASS list, moved up to clear the footer when it can. If
  it would then hide the selected row and no scroll of the list can bring
  the row clear (the row sits near an end of the listing), it opens just
  above or below the row instead. Where the list is too short for that, it
  opens past the list in the window's free band nearest that spot, a band
  that keeps the row and both of its openers (the row's stack button and
  the footer's) clear, so either button still closes it. It covers list rows
  or the SM Latency Model rather than an opener, and where no band holds it whole
  it opens shortened to the tallest one and scrolls inside until it is moved. In a shortened box an arrow
  key moves the focus to the selected level's own button, as in a list box,
  and the box scrolls to show that level under its title bar. A window
  resize places it again from its whole height, keeping its scroll, so it
  takes its whole height once the window has room and stays put when its
  band did not change.
- **A step keeps the pressed arrow under the pointer.** The box is anchored
  by its top edge, so levels added or dropped below the stepped frame move
  nothing. When the stepped frame has a new depth (levels came or went above
  it), the box moves up or down by that much instead; at the top of the
  window its inner scroll takes the rest, and the arrow drifts only when both
  are at a limit. A key step keeps the selected frame in place the same way.
  The stepped row is scrolled into the SASS list's free band above or below
  the box (the band it is in, else the larger one the scroll can reach).
- **Copy.** The bar's `copy` puts the stack on the clipboard as text: the
  instruction (`#16  S2R R11, SR_TID.Z  (0x00f0)`), then one line per frame
  with its location, `op k/N · line k/N` (`–` for a count the level does not
  have), its source line and `[op: …]`, its sub-expression.

## For agents

`lineinfo-split provenance ARTIFACT.json` and `POST /api/sass_provenance`
(the MCP tool of the same name) return the same document. Neither compiles
or runs anything; the op is hermetic, so a serve started with
`--no-allow-run` still answers it.

| CLI | request key | meaning |
|---|---|---|
| `ARTIFACT.json` | `name` (required) | the artifact: a file for the CLI, an artifact name in the serve's data dir for the op |
| `--function F` | `function` | the kernel, a key of the artifact's `functions`; optional when there is only one |
| `--by part\|line` | `by` | the grouping, `part` by default |
| `--plain` | `plain` | the plain -lineinfo listing (`orig_insns`) instead of `split_insns` |
| `--tail` | `tail` | keep the dead branch trap and NOP pad at the end of the function, which the document leaves out as the SASS pane does ([The dead tail](#the-dead-tail)) |
| `--key KEY` | `key` | only this group: an EXACT `groups[].key` (`p:12`, `l:prov.cu:17`, `r:util.cuh:2`), never a prefix. `rows` and `groups` keep that group alone and `groups_total` counts every group (with `rows: false`, its spans; with `opcodes`, the groups that own its rows). An unknown key refuses `unknown_group` with `detail.keys`, the valid keys (the first 200), never with every group. |
| `--groups-only`, `--rows LO:HI` | `rows` | `false`: the groups alone, each with the idx spans of its rows; `[lo, hi]`: the rows with `lo <= idx < hi` |
| `--opcodes` | `opcodes` | count the kept rows instead of listing them: per group, its own rows by mnemonic (below) |
| `--json` | `format` | the CLI prints text unless `--json`; the op returns the document, and `format: "text"` adds the text as `text` |
| `--top N` | `top` | the text lists the `N` largest groups (20) |

The document, cut down from a real one (a kernel whose `outer()` inlines
`middle()`, which inlines `inner()`; `...` marks the cuts):

```json
{"schema": "kernelscope/sass-provenance@2",
 "function": "_Z11prov_kernelPKfPK13__nv_bfloat16PK6__halfPfi",
 "by": "part", "plain": false, "tail": false, "key": null,
 "instructions": 44, "tail_hidden": 12, "indexed": 44, "truncated": false,
 "rows": [{"i": 22, "idx": 22, "addr": "0x0160", "sass": "FFMA R9, R2, R3, 1",
           "primary_key": "p:20",
           "stack": [{"depth": 0, "file": "prov.cu", "line": 17, "path": "prov.cu",
                      "shown": 8, "part": 12, "key": "p:12", "rank": 7, "of": 24,
                      "text": "out[i] = outer(a, w[i], h[i]) + outer(a * 2.0f, w[i], h[i]);",
                      "subexpr": "outer(a, w[i], h[i])"},
                     ...,
                     {"depth": 3, "file": "prov_helpers.cuh", "line": 7,
                      "path": "prov_helpers.cuh", "shown": 6, "part": 20,
                      "key": "p:20", "rank": 1, "of": 8,
                      "text": "return a * b + 1.0f;", "subexpr": "a * b + 1.0f"}]},
          ...],
 "groups": [{"key": "p:12", "kind": "part", "path": "prov.cu", "file": "prov.cu",
             "line": 8, "part": 12,
             "text": "out[i] = outer(a, w[i], h[i]) + outer(a * 2.0f, w[i], h[i]);",
             "subexpr": "outer(a, w[i], h[i])", "n": 24, "direct": 0,
             "idx": [15, 16, 17, 19, ...]},
            ...]}
```

- `instructions` counts the non-label rows the document covers: the
  listing without its dead tail, or all of it with `tail`. `tail_hidden`
  counts the instructions the cut left out: 0 when there was nothing to
  cut, and always with `tail`, which the document echoes. `indexed` counts
  the rows the index holds, all of `instructions` unless `truncated`.
  `rows` holds the indexed rows, or with `key` that group's rows.
- `i` is the row's position in the listing. Labels take positions too, so
  `i` runs ahead of `idx`, the pipeline's instruction index, after each label.
  `groups[].idx` holds each group's rows as `idx`, the number the row-reading
  tools use: `sass_deps {idx}` for one row, or `sass_range {rows: [idx, idx + 1]}`.
  A group's list is not a window: `sass_range {rows}` takes `[lo, hi)`, so a
  list such as `[3, 5]` would read idx 3 and 4. For a group's rows as windows,
  ask `rows: false`, whose `spans` are `[lo, hi)` runs. With `plain: true` the
  indexes are the plain listing's, which `sass_range` does not read. A row with
  no `idx` is left out, as its spans leave it.
  Schema `@1` held listing positions there, as `groups[].rows`, which read the
  wrong instructions a few rows on after each label, so `@2` renamed the
  field, and a reader of the old one fails instead of reading the wrong rows. `addr` is the byte offset as the SASS pane prints it: lowercase
  hex, at least four digits.
- `primary_key` is the key of the row's own attribution, null without
  lineinfo. The stack runs outermost first.
- A frame's `file` and `line` are what the SASS reports. `path` is the
  loaded file it resolved to (null: no single owner), `shown` the line the
  Source pane shows (null: unmapped), `text` that original line (null when
  unmapped), `part` the frame's sub-expression and `subexpr` its text (the
  canonical twin's). `subexpr` is set in both groupings.
- A group's `kind` is its key's prefix: `part`, `line` or `raw`. `path`,
  `file`, `line` and `text` are those of its first frame in listing order
  (for `raw`, the SASS-reported line). `part` and `subexpr` are set for a
  sub-expression. `n` counts its rows and `direct` the rows it is the
  primary of. Groups come largest first, then by key.
- `opcodes: true` counts rows instead of listing them: `rows` is empty and
  each row that `key` and `rows: [lo, hi]` keep (every row without them;
  `rows: false` counts every row too) is counted once, under its own group
  (its `primary_key`), by mnemonic: the row's first word with its
  modifiers, its guard predicate dropped (`LDGSTS.E.BYPASS.128`). The
  counter is `sass_range {opcodes: true}`'s (`sassrange.opcode_counts`).
  The groups are then the ones that own a kept row, in the same order, each
  with `opcodes` `{mnemonic: rows}` (most first) in place of its spans and
  rows, `n` and `direct` still over the whole listing; `no_lineinfo` counts
  the kept rows with no attribution, and past the index's CAP (`truncated`)
  `unindexed` counts the kept rows the index never reached (in no group:
  `key` cannot filter them). Own rows partition the listing, so the groups,
  `no_lineinfo` and `unindexed` sum to sass_range's count over the same rows. It
  answers "which source line does each SASS family come from" in a few KB:
  mma_tile's `{by: "line", opcodes: true}` is 6 KB, where its rows read is
  141 KB.

The text: two header lines (a third when the dead tail was cut: how many
instructions it left out, and `--tail` to keep them), the `top` groups with
`n`, `direct` and the rest (via inlining), then per instruction its address
and SASS, its stack as `file:line[k/N] › … › file:line[k/N]` with `*` after
the primary frame, and the primary frame's sub-expression (`= …`) or line
(`| …`). A frame no loaded source maps prints its SASS-reported line and
`(raw)`. With `key` it answers
"every instruction this sub-expression produced, and where each sits in its
own call chain".

Refusals. The op answers the shared envelope `{ok: false, stage, code,
error, hint?, detail?}`. The CLI prints `error: no provenance [code]: …` on
stderr and exits 2, and it reports a missing or unreadable file as
`error: no such file` or `error: cannot read`, also exit 2.

| code | HTTP | when |
|---|---|---|
| `bad_request` | 400 | a missing `name`, or a bad `function`, `by`, `plain`, `tail`, `key`, `format`, `top`, `rows` or `opcodes` value |
| `unknown_key` | 400 | a request key the op does not read |
| `unknown_artifact` | 404 | no `<name>.json` in the data dir |
| `unreadable_artifact` | 500 | the artifact file is not JSON |
| `unsupported_schema` | 409 | the file is not a `lineinfo-split/artifact@1` (another schema, or none) |
| `function_required` | 400 | several functions and none named; `detail.functions` lists them |
| `unknown_function` | 404 | no such function; `detail.functions` lists them |
| `unknown_group` | 404 | `key` names no group of this grouping; the error names the largest and the closest ones, and the dead tail when one was left out |
| `no_functions` | 409 | the artifact has no functions (a failed build) |
| `no_listing` | 409 | the function has no `split_insns` (with `plain`: `orig_insns`) |

`unknown_group` is not `unknown_key`: across the serve, `unknown_key` means
a request key the op does not read.

Size: the document grows with instructions times stack depth. A 50 000-row
listing with stacks three to four frames deep is 42 MB and builds in about
3 s. Past 4 MB the MCP binding answers a truncation error instead, so
narrow the request with `key`, or read it over HTTP.

## Reading a big kernel: `format: "lines"`, `match` and `own`

A JSON row carries its whole inline stack, with every frame's source text and sub-expression, so it
costs 0.7 to 1.9 KB. A real kernel's hot loop, let alone a 10,000-row tcgen05 kernel, does not fit in a
reply that way. Two things help.

- `format: "lines"` replaces the JSON `rows` and `groups` with `lines`, a list of one line per row
  (`idx  SASS  S<n>`), and `stacks`, which names each distinct inline stack once: its frames outermost
  › innermost, `*` on the frame the row is attributed to, their group keys (which tell apart two
  sub-expressions of one line), and that frame's sub-expression or source text. A row with no lineinfo
  shows `-`. On the shipped `mma_tile` tutorial (204 rows, sm_90a) the whole listing is
  15,943 B, 78 B a row, against 148,274 B as JSON. The ranks k/N stay in the JSON rows only.
- `match` keeps the rows whose SASS holds one of a few words joined by `|` (`"HMMA|UTCHMMA"`), each
  starting with `^` to match only at the row's start (`"^LDG"`). It is literal text, not a regex, so no
  pattern can hold a worker. It is case-sensitive, a `^` anywhere but a word's start is text, spaces
  at a word's ends are dropped, and `|` cannot be searched for. `^LDG` misses a predicated row such as
  `@P0 LDG.E ...`; `LDG` finds both. `own` keeps the rows attributed to one group key. A key the
  listing does not hold refuses as `key` does, with its hints; a real group that owns none of the
  rows, such as a template's call site, keeps none and `filtered.note` says to read it with `key`. `own` is not `key`: `key` keeps every row whose stack holds that
  line or sub-expression, so a template's call site holds every row it inlines, while `own` keeps only
  the rows attributed to it. Both work with every format and with a `rows` window, and the reply's
  `filtered` says `{match, own, kept, of}`. They need the rows, so they refuse with `rows: false` and
  with `opcodes`.

Filtering by loop or basic block is not done yet, and `lineinfo-split provenance` has no flags for
`lines`, `match` or `own`: they are the serve op's alone.
