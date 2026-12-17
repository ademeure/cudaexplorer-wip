# Tutorial kernels

Tutorials ship as source code and launch plans. CUDA Explorer builds them,
patches their inline SASS and builds their plain CUDA twins. The reader's
own runs produce every timing, output and trace. The first tutorial is
`inline_sass_tour`, a tiled matrix multiply with three inline SASS blocks.
Each tutorial after it covers one large feature: `warp_timeline` the Warp
timeline, `cuda_sass_trace` the CUDA trace and the SASS trace,
`crash_hang_debug` faults and hangs, `ref_twins_diffs` references, twins
and diffs, `plans_timing` launch plans and timing, `pipes` the pipes inside
the SM and the SM Latency Model, `scheduling` stalls and presets, `raw_sass` raw
instruction words, force and clobber, and `sass_editing` editing compiled
SASS with History. The flagship's last chapter lists them, so a new
tutorial adds its line there.

## The set

`demos/tutorial/tour.json` is the registry of tutorial names, titles and
reading order. It contains no recorded measurements or tool-call scripts.
A tutorial's source starts with `// TUTORIAL: <name>. <title>.` and its
registry entry supplies its order. A tutorial is named by the CUDA Explorer
feature it shows, in both its name and its title, never by its algorithm.
The title may add the algorithm after a colon, as in "Warp timeline: decode
attention over a KV cache". Kernel functions and their `<function>.toml`
plans keep their algorithm names, so `inline_sass_tour` holds the function
`sgemm_sass`. Discovery includes sources without recordings. The picker
derives “Tutorial n of N” from the installed set.

The older `softmax_rows`, `transpose_banks`, `bug_hunt`, `mma_tile` and
`tma_ring` demos remain installed as ordinary kernels. Their existing
sources, recordings, edited copies and history remain available. They do
not appear in the Tutorials group or become the first subject on a fresh
profile.

## Layout

Each tutorial lives in `demos/tutorial/<name>/` and contains:

- `<name>.cu`, which holds the summary, kernel and chapters.
- `<function>.toml`, one launch plan per kernel function.
- `build.json`, when compile settings or a minimum architecture are needed.

Tutorials are short. The source opens with a few lines: what the tutorial
shows, one line on the kernel, where to start, how to reset to **original**,
and a compact chapter list. Inside the code, a comment is one short line,
only where the code is not obvious, and it spends its words on what
CUDA Explorer shows rather than on the algorithm. The chapters follow the
kernel in `/* */` comments, as lettered steps that name the actual panes and
buttons, strongest payoff first, with nothing a CUDA engineer already knows.
Lines are at most 100 characters.

Each exercise explains what to change, what to observe and how to return
to the protected **original** bookmark. A hardware measurement belongs to
the reader's run, so comments quote no GPU-dependent time, ratio, counter
or wait. Build properties such as instance counts and aligned register
widths may be stated after checking the emitted instructions.

## Installation

`tutorial.build_kernel` uses the supported build operations in this order:
compile settings, recompile, inline SASS patch, plain CUDA twin
(`ref_set {_stated: true}`, which pins nothing) and each function's launch
plan, which the twin launches with too. A kernel whose plan sets `[defines]`
or `[sass_defines]` also saves its plans right after the first recompile and
compiles again, because a plan's values reach the build and the `#NAME` rows
only once it is saved on a built kernel. A kernel built already whose saved
plan sets them compiles again the same way, because its first recompile
reads that plan, as an upgrade whose plans drop the values does, or the
rollback of one that failed after saving its own. `tutorial.mark_original` bookmarks
the patched working state and its twin. Nothing is pinned, so compares use
the twin as this source's reference, and the version chip offers
**original** to restore the shipped source and plans after an exercise.

A new tutorial needs no recording to bake or offer. Both paths build, tag
and bookmark it without seeding outputs, timing, traces or profiles. The
existing sources-only store policy also prevents legacy recordings from
being seeded on subsequent offers. A build below the tutorial's minimum
architecture uses a supported build architecture for inspection and
reports why it changed. It does not pretend that this build runs on the
older GPU.

`inline_sass_tour` is the default subject on a fresh browser profile whose workspace holds no
`demo_saxpy_fma`, the starting kernels' default (TUTORIAL_BUNDLES.md, "Starting kernels for a new
person"), which comes first. Its first
paint starts at source line 1, with Source and SASS above Execution and ISA
Atlas, the Overview tab selected and the SM Latency Model closed until a person opens it.
The Welcome dialog points at the target menu, which lists the tutorials.

## Over MCP

`help {topic: "tutorials"}` returns the small registry and a source-reading
call for each installed tutorial. Adding `name` selects one tutorial. It
also names tutorials that are missing or whose name belongs to another
kernel. The walkthrough itself lives in the source comments. Reading the
registry never runs a GPU or scans stored measurements.

## Checking a tutorial

Build and patch every supported architecture, evaluate the launch plan,
and check the emitted words and source mapping. On the chosen GPUs,
compare all outputs with the plain CUDA twin and a separate CPU reference.
Use the actual browser to walk the source's steps, including its edits,
refusals and resets. Capture the first paint and each settled step outside
the repository. New tutorials are never recorded or re-recorded.

## Upgrading a tutorial an offer installed

An offer installs names it has never offered and replaces an unedited
older shipped version. Edited or deleted user kernels stay as they are.
Prior source and plans remain available for restore. Patches recorded by the
Warp timeline or SASS trace for their own measurement
do not count as personal SASS edits. A hand SASS edit still protects the kernel
and its twin from replacement.

The generated `shipped_sources.json` identifies committed source, plan and build versions;
`studio/kernelscope/scripts/tutorial_shipped.py` is its writer. The set hash
includes the registry because changes to reading order or tutorial
membership must refresh the catalog tags.
The full upgrade guards, the restore and the repairs are in
TUTORIAL_BUNDLES.md, "Upgrading a tutorial an offer
installed".

## Legacy recorded bundles

The `tutorial@1` recording reader and seeder remain for the ordinary demos
and existing stores. Their deterministic archives, identity checks, seeded
labels, architecture fallbacks and repair rules still apply. Retiring a
demo from the registry removes only its tutorial tag, including on an
edited copy, and preserves its other tags, source, plans and history.
Renaming a tutorial retires its old name the same way: the next offer
untags the old kernel, which stays as an ordinary kernel, and installs the
new name as a new tutorial.
TUTORIAL_BUNDLES.md holds that contract: the bundle
layout, picking the captures, the seeding rules, the sources-only store policy,
the offer to an install that existed before the tutorials, and the seeded chip
and banner.
