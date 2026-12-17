# The reference as a subject

This page explains how the reference of a kernel can be read, opened and run as the subject, alongside the
comparisons that read it. It was built in three slices (A, B and C, named below) that landed together.

It was asked for three things:
- to see the SASS of the reference version, in all three cases: a `__ref__` block, a `__sass__ … else` block, and
  a previous kernel pinned by hand;
- to keep pinning a previous kernel possible;
- to run the reference as the main subject in every pane, SASS trace and the warp timeline included.

## How the reference is stored

There is one slot per kernel: the alias `ref:<name>` in its heads, pointing at a version (`serve/ref_ops.py`).
Compares with `ref: "ref"` read that slot. It holds only what a person or an agent pinned, and no build writes it.
Compares with `ref: "stated"` read this source's reference instead, the twin built from what the source states. For
the full comparison rules see [COMPARISONS.md](COMPARISONS.md).

- **A `__ref__ { A } else { B }` block.** The kernel builds from B, and A is this source's reference, built as the
  twin `<name>__ref` when something asks for it (`serve/ref_blocks_build.py`). The twin is a full artifact, with its
  own source, SASS rows and patch graph. It reads the parent kernel's current launch plan. A `__sass__` block
  that the twin keeps is patched onto it, and that patch is the reference.
- **A `__sass__ … else` block.** The twin is built the same way, from the else bodies (`serve/inline_sass_ref.py`).
- **A previous kernel pinned by hand.** `ref_set {name, version}` pins a version of `<name>` (or of any kernel).
  Passing `version: "current"` (or `"current:<other>"`) on an inline-SASS build
  resolves to the runnable promoted patch `patch:<target>:p<top>` instead of the unrunnable marker twin. The
  page's pin chip (`refcompare.js`) pins whichever version the pane shows, including from Look mode
  (`Pin <shortId> as reference`) and from History rows (`pin as ref`). Pressing **Unpin** (`ref_set {name, clear:
  true}`) clears `ref:<name>` and `ref_function`, and nothing is pinned until someone pins again. **Pin source's
  ref** (`ref_set {name, version: "stated"}`) builds this source's reference when needed and pins it.
- **Another kernel's function pinned by hand.** `ref_set {name, version, function}` also names the function of that
  version a compare runs as the reference, by its symbol or its name (`ref_ops._pin_function`). It is kept in the
  kernel's heads beside the pin (`ref_function`), and a later pin or a clear drops it. A run's compare then binds that
  function's parameters to this kernel's by name (`ref_signature.resolve`, `pinned_symbol`), and `ref_compare` runs
  it as a run compare (resolving `function` against the cubin symbol). The ref chip's popover offers it as "Pin another kernel": a project, a target, one of that
  target's kernel functions, and a version (`#refOtherVer`, defaulting to current and listing earlier `v_...` builds
  of that kernel), opening on the kernel on screen's own project and target, so another function or version is a
  pick and Pin (`refcompare.js:paintOther`). The SASS pane's diff reads that function of the pinned version.
  The whole-version lenses, `ref_compare`'s SASS and values legs and the ref strip's own `sass_diff` and `compare`,
  pair functions by name, so with a pin of another function they say "not compared" rather than diff the wrong one.
  Three paths run the same function on both sides, so they refuse such a pin by name rather than run the pinned
  version's namesake: an imported kernel's run, which replays a captured launch of its own function
  (`ref_function_import`), a sweep (`ref_function_sweep`) and a program's baseline (`ref_function_program`).

## Both kinds of reference coexist (slice A, serve)

A pin by hand and this source's reference live side by side. The record `<workdir>/<name>/.twin-stated.json` names
the twin built for the kernel's current build (`ref_blocks_build.stated_twin`), and `ref_blocks_build.ensure_stated_twin`
builds it on demand, whatever is pinned: for `ref: "stated"` runs, sweeps and compares, for `ref_compare` with nothing
pinned, for `inline_sass_ref`, and for the page's `ref_set {name, _stated: true}`. The page sends
that only while something on it uses the twin (`refcompare.js:twinWanted`): the Run and Perf chooser aimed at
`source ref (else)`, or the SASS pane's **vs plain CUDA** view. None of these pins it.

- Every `ref_set` reply carries `stated`, that twin in the shape of `ref`, whenever it is built for the current build.
  The page tells the two kinds apart by comparing `ref.version_id` with `stated.version_id`.
- A person's **Unpin** (`ref_set {name, clear: true}`) clears both `ref:<name>` and `ref_function`, and nothing is
  pinned until a person or an agent pins again. Pressing **Pin source's ref** (`ref_set {name, version: "stated"}`)
  builds this source's reference when needed and pins it by hand.
- A build's reply carries `ref_pin`, the pin as it stands, so the page holds it at once. A build never changes it.
- Only the current build can record its twin. The serve checks the kernel before compiling (`_twin_locked`) and again
  when recording the result (`_note_stated`), after any `__sass__` patch passes verification (`ref_ops.patch_gate`).
  If the kernel changed, the request reports `superseded`. If the metadata transaction or the record
  write fails, the serve reports the failure at stage `ref_record`.
- The serve's dispatch refuses any write to the twin by its own name, a `.json` spelling
  included, with `part_of_kernel` (`ref_blocks_build.write_refusal`): a plan, a `plan_eval` that saves one, a delete
  of the twin alone, and the rest that `agent_copy._writes` counts, but not `ktime_marks`. The builds of this source's
  reference write it through direct calls, and deleting the kernel deletes its twin.

## Seeing the reference (slice A, page)

- The ref chip's popover offers "Open the reference" (`refcompare.js:refOpenEntries`). Every twin version in a
  `ref_set` reply, in `ref` and in `stated`, carries `stands`, which is true when the twin opened as itself shows that
  version right now (`ref_ops.twin_stands`): its head is at it with no patch on top, or it is the patch on top of the
  stack, made over the head's cubin. The twin opens as the subject only then, and in look mode at that version
  otherwise. The page reads the pin again at the click, because any client's build moves the twin. A version pinned
  by hand opens in look mode, under its own kernel, and a pinned version that is gone offers nothing to open. When a
  hand pin and a stated twin both exist, the entries read "Open the pinned version" and "Open the source's reference".
- The twin as the subject is read-only (`statebar.js` mode `twin`, `liveedit.js:editable`,
  `launchpane.js:planFrozen`, `compilepane.js:frozen`): Build, source, SASS, plan and compiler-setting edits, pin and
  compare are off, and the state bar offers "Back to <kernel>". Its Execution verbs stay live, and so do warp-timeline
  marks, which annotate the twin rather than change it. The picker still hides twins, but a deep link or a reload
  keeps the twin on screen.

## Running the reference (slice B)

- The twin runs every Execution verb by its own name.
- A twin's state can also be measured under its kernel's name (`look_measure.members`), so "Time against… the
  reference" works with a twin's version id.
- The twin has no launch plans of its own. Every plan read for it goes to its kernel (`plan_names.plan_owner`), so it
  launches exactly as the compare's reference side does, and a plan save, conversion, evaluation or grant naming the
  twin refuses `part_of_kernel`.
- Rebuilding a stale twin rebuilds only the twin.
- Look mode's Measure menu offers an untimed Run beside perf, the warp timeline and NCU (`lookmeasure.js:KINDS`).

## The traces (slice C)

SASS trace and the CUDA trace take `version_id`, the way run, ktime and profile do, so look mode can trace an earlier
version, and their replies say `measured_from: "look"`.

- The SASS trace runs the saved state's own cubin, a SASS edit included (`serve/sasstrace_ops.py`).
- The CUDA trace (`serve/run/trace.py`) rebuilds from the version's frozen source and build settings. It refuses
  with a named `look_trace_*` code when it cannot do that faithfully. A SASS edit refuses with
  `look_trace_sass_edit` and names the source build it was made from, because a CUDA trace compiles source and never
  sees SASS edits. Other codes cover a target arch the serve cannot build (`look_trace_arch`), headers that changed
  since the build (`look_trace_live_headers`) and a pre-pass whose output no longer matches its recorded sha256
  (`look_trace_prepass_differs`). A saved kernel whose arguments differ from the working copy's launch refuses
  the way look runs do (`look_measure.signature_refusal`).
- The warp timeline and the trace tables ignore the line numbers of the synthetic glue a trace adds
  (`webui/waveform.js`, `pipeline_rows._trace_part_map`), so a look trace lines up with its source.
