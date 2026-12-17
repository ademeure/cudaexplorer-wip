# Inlined frames: what a SASS row's source line means

A SASS row's source attribution comes from the cubin's line table, which gives each row a stack
of frames when code was inlined: the deepest frame first, then each call site outwards. The
artifact keeps the whole stack per row (`inline_frames`, deepest first), but every join in the
page uses one line per row: its part, or its `file:line` key. This page explains which line that
is, why it is often not the most useful one, what the viewer does about it today, and the two
measured defects that remain.

## The viewer: all lineinfo levels

The setting `src.allLevels` ("All inlined frames" in Settings, on by default) adds the rest of
each row's stack to the page's joins. `webui/srclevels.js` owns it.

What it does when on:

* Hover any source line. Every SASS row that names the line at any level lights. A row that
  reaches the line only through inlining wears a blue left bar, strongest when the line is the
  row's deepest frame. `sass.follow` scrolls the SASS pane to the rows as usual.
* Hover a SASS row. Every line of its stack gets a faint blue band in the editor: `mn-lvl0` for
  the deepest frame, lighter for each call site outwards. The band lies under the whole line, so
  the row's yellow sub-expression and the heat tints stay readable on top. A tab the stack reaches
  in another file gets a diamond mark, and switching to that tab shows its lines.
* Turn on SASS heat. Every line any stack names gets a cell in the heat lane at the editor's left
  edge, counting its rows at every level ([SASS_HEAT.md](SASS_HEAT.md)). The status bar count's
  tooltip shows `N direct · M via inlining`, where direct means the row's own attribution is this
  line and via means the line sits deeper or higher in the row's stack.
* Click an inlined-only line to pin it, the same as any other anchor.

What it does not do, and says so in a pane title:

* Split rows join by their own line. An inlined frame names an original source line, and the
  split layer has no line for it.
* Bindings carry no lineinfo. They join by part and register only.
* Library tabs light on hover and get the heat lane's line totals, but no sub-expression tints,
  because parts exist for the project file only.

Frames resolve through `sourceFrame` (`SrcStack.makeResolver`,
[SASS_PROVENANCE.md](SASS_PROVENANCE.md)): the same anchors, line maps and parts the source stack
panel uses, so a frame lights the line that panel names. The reverse index (line to rows at any
level) builds once per row array and holds at most 2,000,000 entries. Past that cap a row keeps
its own line, as with the levels off, and loses only its inlined frames. The count tooltip
mentions the cap, and a note above the editor says how many rows it cut.

## Which frame a row's own line is

`_resolve_inline_project` in `src/lineinfo_split/pipeline_rows.py` picks each row's line. It scans
the frames deepest first, tier by tier (project files before library files), and takes the first
eligible frame, keeping the deepest one in `deep_file` and `deep_line`. It only discriminates
library against project, so when every frame is in the project file the deepest frame wins.

That is the wrong answer for code that factors arithmetic into `__forceinline__` helpers. In a
measured gemv kernel (sm_120a), the 128 `FHFMA` instructions that do the real work all report the
same line, the `asm("fma.rn.f32.f16 ...")` inside a four-line `fhfma` wrapper whose body is one
instruction. The information is one frame out:

| frame | what it is | distinct lines over the 128 FHFMAs |
|---|---|---|
| `inline_frames[0]` (the row's own line) | the `asm` in `fhfma` | 1 |
| `inline_frames[1]` | the `acc = fhfma(...)` line in the `fhfma8` helper | 16 |
| `inline_frames[2]` | the call site in the kernel | 1 |

It is not a quirk of one kernel. In the same kernel 613 of 936 instructions (65.5%) take their
line from an inner, inlined frame, and the biggest collapse is a warp-sum loop line that collects
388 instructions, most of them from a toolkit intrinsic header that project-first resolution pulls
onto the project line that called it.

A fix would select the informative frame per function: group rows by their innermost frame, walk
outward to the shallowest frame index whose value varies across the group, attribute the group
to that frame and keep the original in `deep_file` and `deep_line`. It must change nothing when
no frame varies, and the chosen frame and the reason belong in the record, because "line 60" and
"line 74" are different claims. This selection is not implemented. The all-levels viewer above is
how the page shows the outer frames today.

### Why the splitter does not solve it

The sub-expression splitter works on the text of the kernel body, and a call site such as
`float part = fhfma8(wv.x, wv.y, wv.z, wv.w, ap, 0.f);` has nothing to split. The splitter enters
helpers per helper (`split_collect._enter_inline_helper`, and
[SPLITTER_QUALITY.md](SPLITTER_QUALITY.md)): it declines a helper nothing calls, declines one
that only forwards calls, and enters one that computes. Entering a helper that computes at its own
level pays off (llm.c's `reduce_sum_max_op` gains 4 parts owning 141 instructions, with SASS still
byte-identical), but entering `fhfma8` would change the attribution of no instruction, because the
FHFMAs' deepest frame is the `asm` one level below it, where no split can reach. Two helper calls
on one logical source line still share a part, because DWARF gives no call-site discriminator to
split them by.

## The second defect: the right frame still lands on the wrong line

Even the outer frame is only approximately right. The 128 FHFMAs over 16 source lines should be 8
each, but the `nvdisasm -gi` frame-1 counts on the original cubin are:

    69:8  70:13  71:3   72:10  73:3  74:18  75:2  76:8
    79:7  80:8   81:10  82:7   83:8  84:10  85:5  86:8

The scheduler does not cause this. `fhfma8` is a strictly serial 16-deep fp32 chain seeded with
`0.f`, and fp add is not reassociable, so ptxas cannot reorder it: position k in the chain is
statement k. Two independent recoveries from SASS alone (following each FHFMA's accumulator
operand, and tracing its multiplicands back to the defining `F2FP` and `LDS.128`) agree on 8 per
line.

The PTX is exact too. With `nvcc -lineinfo -ptx`, every `fma` carries its own `.loc ... inlined_at`
and the distribution is the ideal 8 per line. And ptxas publishes the exact map: a `-lineinfo`
cubin carries `.nv_debug_line_sass` (each SASS instruction to a PTX line) and
`.nv_debug_ptx_txt` (the PTX text ptxas consumed) beside `.debug_line`. `nvdisasm -gp` renders
the first, and scored against the ground truth it is right on 128 of 128 FHFMAs.

The loss is in the DWARF line table that `-gi` reads. Its rows are keyed on the innermost source
location. Across six builds of four kernels (19,192 instructions), a change of the innermost line
opened a row every time but once, while a change visible only in an outer (`inlined_at`) frame
never opened one (582 cases, none kept). So two adjacent instructions that differ only in which
call site they came from share a row, and the second silently inherits the first's whole chain,
including the outer frames that differ. At `-O0` there are no such changes and `-gi` is exact;
with the scheduler on, the interleaving becomes invisible to the row key.

Measured accuracy against the independent ground truths:

| | `-gi` | `-gp` plus the PTX `.loc` stream |
|---|---|---|
| gemv FHFMA, frame 1 (128) | 80 (62.5%) | 128 (100%) |
| gemv F2FP, frame 2 (64) | 22 (34.4%) | 64 (100%) |
| an independent-FFMA probe (60) | 22 (36.7%) | 60 (100%) |

The fix this points to, not yet implemented, is to attribute from `.nv_debug_line_sass` and the
PTX `.loc` stream and keep `-gi` as a cross-check. `nvdisasm` accepts `-gi -gp` in one launch
(about 17% more text and no measurable time on a 13,752-instruction kernel), and
`nvtools_parse` already records each PTX instruction's `text_line` as `-gp` counts it. The chain
would be rebuilt as a location stack from the `.loc` run at that PTX line, truncated and flagged
where a frame's parent is ambiguous (3% of sites on the largest kernel measured, none on the
others). The embedded `.nv_debug_ptx_txt` keeps the `-ptx` output's line numbering with `.loc`,
comment, `.b8` and `.file` lines blanked, so a separately compiled `-ptx` can be proved to be the
text ptxas consumed before the `-gp` answer is trusted.
