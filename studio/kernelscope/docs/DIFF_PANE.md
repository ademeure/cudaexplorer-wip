# The CUDA C++ Diff pane

Open **Diff** in the pane bar to compare the file selected in Source. Diff starts
closed and sits to the left of Source. Its visibility, position and width use the
same saved layout as the other panes.

**Versions** steps through saved source versions, including the first recorded
version and the last build, plus up to 50 watched-folder writes retained in
memory for the open document. Reloading or switching documents clears these
unsaved writes. Looking at a saved version preserves them. Every history lists a source snapshot
only for files it contains. **Runs** groups consecutive measurements
of the same version and keeps the newest run in each group.
**Agent changes** steps through changes delivered through the attached agent
folder's **go** file. Each history has previous and next arrows, which stop at
either end. **Alt+Left** and **Alt+Right** step while Diff has keyboard focus.
The position label's tooltip names the two sources being compared.
An unsaved edit reads **after version N of N** and does not add a saved version.

**Step by step** shows adjacent sources with the newer source in green.
**Against now** puts the selected source on the left and the current Source text
on the right. The arrows then move the left side. In Runs, the initial comparison
uses the previous run when Source matches the latest run. If Source has changed,
it uses the latest run against Source. A later run refreshes that default until
you use an arrow to choose an older comparison. Returning to the newest
comparison resumes following new runs, edits and agent changes.

For an agent step, **Against what it replaced** uses the exact text before that
change, including any human edits. **Against the agent’s last change** skips
those intervening edits on the left. The first agent change has no earlier agent
change and says so. Against now uses the selected agent change against Source,
so the agent baseline control is disabled in that style. The attached pair keeps
up to 50 go source changes in memory. Reloading or detaching the pair clears
these session changes; saved versions and runs remain in their existing history.
An empty go or a request that changes no source adds no change.

Within **Agent changes**, **Your edits** compares the agent’s last view with
current Source. The "Your edits for the agent" button opens this view on a changed
file for the current page session. Detaching the agent folder or leaving its
kernel restores the saved Diff mode. Only choosing a mode in the menu saves that
preference. Press **Your edits** again to return to the saved comparison view.
History stepping and comparison style do not apply to the pending view.

The default is one unified listing with three surrounding lines per change.
**Context** accepts any nonnegative whole number or **all** for the whole file.
Monaco's hidden-region controls reveal more context locally. **Side by side**
shows both texts beside each other. The Diff pane section of Settings, which
the pane's gear opens, and the agent's settings table expose `diff.mode`,
`diff.compare`, `diff.agentBase`, `diff.contextLines` and `diff.sideBySide`.
All five preferences persist.

Both sides are read-only and use Source's CUDA syntax, theme, font, wrapping and
display settings. Click a line to select its equivalent in current Source.
Each past side is mapped directly to Source through Monaco, so a line removed
in an intermediate version and restored now still reaches its current location. A line
removed since that version says that it no longer exists. Removed lines in a
comparison whose right side is current Source jump to their insertion point.
Source is revealed in maximised and phone layouts too. Hidden-line controls
expand context in place. Dragging selects text for copying or finding within Diff.
An edit or file switch cancels any pending jump.

`webui/diffpane.js` owns rendering and navigation. `webui/diffhistory.js` selects
existing history records, and `webui/srcpair.js` reads frozen version sources.
`webui/filewatch.js` supplies the exact source snapshots at the go boundary to
`webui/pairloop.js`; these snapshots never go into browser storage.
Diff reads the selected sources and only the neighbouring saved sources needed
to merge folder writes. These neighbouring sources load concurrently, with at
most four reads in flight. Run grouping reads version IDs without loading sources.
An unavailable frozen source is remembered in this pane until reload.
A ready Monaco view model replaces the visible comparison once. A superseded
read or computation cannot publish. Short updates keep the previous view in its
reserved space, while updates lasting over 500 milliseconds show a steady
updating status. First opens and reopens wait for ready content. Scroll and
locally expanded context survive updates when the file and region boundaries
still match. Each arrow step starts the new pair at its first change. Typing
while a historical pair is displayed leaves its view model intact; clicking a
line computes that side's mapping to current Source when needed.
An explicit Context change applies new defaults. Comparisons stop after five
seconds, with a six-second watchdog for a worker that does not answer. A missing
file or source shows a plain reason. SASS comparisons remain in the SASS pane.

`extra-tests/kernelscope/test_diff_pane_ui.py` covers Monaco rendering, context, updates and line
navigation. `extra-tests/kernelscope/test_diff_history_ui.py` covers the history modes, arrow bounds,
run defaults, go changes, past line mapping, preferences and sampled stepping frames.
