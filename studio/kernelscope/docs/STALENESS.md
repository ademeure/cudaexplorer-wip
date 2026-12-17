# Out-of-date builds and copies of tutorials

Scratch kernels and project targets share the same freshness model. Each item
reports `freshness.stale` and a list of reasons with a code and a short sentence about
the build. A build is out of date only when it no longer matches what it would be built
from now: a saved source newer than the build, a different GPU architecture, changed
compiler settings, or a changed recorded pipeline version. For a single-file build, the source
includes the files its build read beside it, such as `inc/op.cuh` under `<workdir>/<name>/`: the
build's record keeps each one's sha256 (`serve/tree_record.py`, the `beside` files), and one that
changed or is gone makes the build out of date, as the readers that compile it again already
refused. A file that changed while the build ran leaves the cubin holding either text, so
that build is out of date until a build settles it. A build whose dependency scan could not say
which files it read, and a put-back of a saved build that does not keep them, are held to their
source alone: the readers that compile again still refuse them, but a run, a timing or a profile
is let through, so that a scan that timed out under load does not refuse every measurement. A run
of a pending phased build's cubin is held to the same rules when phase A knew the files, that is
when its scan had finished before phase A wrote its marker, and to its source alone otherwise,
because phase A never waits for the scan. A copy of a tutorial that
differs from its shipped original is never out of date, and neither is an unknown
original or a missing recording.

Architecture is checked against the GPU the measurement actually selects, after resolving its
launch plan. A cold catalog's compile fallback does not establish that a build is out of date.
Source, compiler-setting and pipeline changes still refuse before preparing the measurement.
A measurement that names a GPU checks the build against that GPU. The catalog
continues to describe the saved default; a request override does not change it.
A starting kernel whose manifest row names an `arch` of its own (`starting_kernels.py:own_arch`, the B200
megakernels) is never out of date for the workspace's GPU while it is built for that arch, and a rebuild keeps the
arch. On a server with no such GPU its plan's `allowed_arches` refuses a run, and the run bar says which GPU it needs.

A demo or tutorial is the person's copy, and editing it is normal. Each catalog row
carries `demo`, built from `serve/demo_state.py`, and `demo.differs` says the built source
is not today's shipped text, whether the person edited it or a release shipped a newer
text. It never makes a build stale or refuses a measurement.

A build that fails to compile leaves its text saved, so the build is behind its saved source. The build records
the hash of what it compiled, with its settings (`serve/staleness.py:note_build`,
`<workdir>/<name>/compile_failed.json`). That hash covers the single source, the files beside it that its last good
build read (such as `inc/op.cuh`), the source tree a `files` build or a project target writes, and a project target's
revision. So a change to any of them since the failure, the source edited again or a header it read fixed, makes the
build out of date rather than an edit that does not compile, because only a build can say whether it compiles now. A header that only the failed edit includes is not in that last good build's list, so fixing it alone still
reads as an edit that does not compile. While they and the settings are still the saved ones, the
build's source reasons become one `edit_does_not_compile` reason (`serve/staleness.py:_broken`), for a scratch
kernel and a project target alike. A run, compare, timing or trace is then refused with code `edit_does_not_compile`
and a sentence that says what to do. On a tutorial copy it reads "Your edit doesn't compile, so there's nothing to
run yet. Fix the error, or Restore original.", and the reply's `restore` is the rebuild request that restores it.
Anything else, a project target included, has no original, so the sentence ends at "Fix the error.". A saved
edit that was never built keeps `stale_build`, and so does an architecture refusal, which is the GPU's and not the
edit's. The page says the same sentence in the notice, and in the execution pane while it holds the build's error
itself, where "the error" shows the line and, on a tutorial copy, **Restore original** is a button. Rebuild is not
offered there, because it would fail again.

Opening an out-of-date item preserves the existing build. A run, trace or timing
request must rebuild it explicitly before measuring. Opening an item that has
never been built can still build it. A frozen version remains an explicit choice
of the historical build.

A phased build writes its source before its upgrade lands, so the item is out of date in that
window too, but rebuilding would only open a new window. The phase gate answers first for the
operations it holds (a fast-mode run becomes the pending build's own run), and the freshness
refusal for any other measurement says the upgrade has not landed and how to land it. Both
give the same hint. A run of the pending build's own cubin, whether asked for with `phase_a` or
converted by the fast gate, is admitted only while a finished build of what it compiled would
be fresh, so the same freshness model judges it. Its pending marker keeps what the finished
build's index row will say (the source, the settings, the pipeline and, for a project target,
the revision), and a marker without that record refuses.

The notice under the header follows the built state the serve reports, so typing never adds
or drops it (the Source pane's Build button says when there are unbuilt edits). It shows for
three things. An out-of-date build gets "Out of date:" before its reasons, in the warning
colour, and **Rebuild**. A copy that differs from its tutorial's original gets the line
"Your copy differs from the tutorial's original.", in a neutral colour even beside a
warning, and **Restore original**. That line is a fact, not a warning, so its ✕ hides it for
every kernel (`layout.differsNotice`), because no row is forced on a person; Settings ›
Layout brings it back, and the kernel list's "differs" badge and ⋯ **Restore original** stay.
A rebuild's refusal stays until that item's build changes. Each button's hover and accessible
name, in `index.html`, say what it does.

**Rebuild** builds the item again from its current source and settings. It keeps the
person's text, saved edits included, and never takes a newer shipped text. **Restore
original** builds today's shipped text in place of the copy, so the line goes, and the
copy's versions stay in History. It never loses the person's text and never refuses
because of it. Saved text that no build holds (its hash is neither the current build's nor
any History version's) is kept first as a draft of the state the restore leaves, which the
page offers back as "Unbuilt edits from …". That covers a failed build's saved text and a
legacy row that recorded no working-source hash. So Restore also shows on a tutorial copy
whose saved source is ahead of its build, because a failed build leaves its text saved and
Rebuild would fail again. It waits while there is typed text, and the picker row's ⋯
offers the same **Restore original**. The rebuild operation's `original` key takes
`restore`; `update`, the page's older word for a plain rebuild, still means one.

A failed tree build's edited files are kept together as a draft too. If the restored tutorial
has a different file layout, the offer says **Save files** and downloads those edits with
their paths. Saving them keeps the draft available after a reload; only **Discard** deletes it.
Names that would collide on a case-insensitive disk are kept together in a JSON file map.

The row comes and goes in the frame that draws its item. A rebuild's or a restore's progress, clock and
stop are the busy chip's, in the pane bar (`busy.js`), so it can be cancelled from any item; the
notice keeps its words while one runs. A rebuild of an item with unbuilt edits is the Source pane's
build, so the chip shows it as one build whose stop cancels it by the rebuild's cancel id. The
rebuilt item's new version loads only if that item is still on screen and clean once the lists
refresh, so a rebuild never pulls the person back from where they went. The page rebuilds one
item at a time, the one the person asked for. The picker has no Rebuild all: each stale kernel
wears its badge there, and opening it shows its notice with its own **Rebuild**. (The serve's
`rebuild` op still takes several `items` for an agent or another client.) Rebuilds use the
existing scratch or project build operations, preserve versions, and never regenerate GPU recordings. A dirty
editor must be saved or built before its item can be replaced, and a build that
changed while waiting refuses rather than overwriting the newer version.

Inline-SASS builds compare the authored source before the marker rewrite. A changed
authored source still requires a rebuild before a patched build can run.
