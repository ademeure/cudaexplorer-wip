# References, run comparisons, and expected outputs

Comparisons and expected checks in KernelScope are explicit, independently toggleable, and visible on both the
server API and the UI. Every automatic default can be turned off cleanly and stays off until re-enabled.

## 1. The reference pin and this source's reference

Each kernel has a reference slot, `ref:<name>` in the store's aliases head. Only a person or an agent can set a
new pin. Builds, checkouts, tutorial and lesson installs, resets and comparisons leave existing pins alone
(`serve/ref_blocks_build.py`).

- **A pin** is a specific version, a patch, another kernel's function, or this source's reference, set with
  `ref_set` (the `ref` popover's choices below, `pin as ref` in history, or an agent's call).
- **Unpin** (`ref_set {name, clear: true}`) clears `ref:<name>` and `ref_function`, and nothing is pinned until a
  person or an agent pins a version again.
- **This source's reference** is the twin `<name>__ref`, which a source states when its blocks all carry a
  `__ref__` or a `__sass__ ... else` branch. It is a compare target of its own, `ref: "stated"`, and is built only
  when something asks for it: a run, sweep or `ref_compare` that names it, `ref_compare` with nothing pinned, the
  page's `ref_set {name, _stated: true}` (sent while the Run and Perf chooser aims at `source ref (else)` or the SASS
  pane compares **vs plain CUDA**), and `inline_sass_ref`. None of these pins it. (The block trace compiles its own
  else side as it captures, and needs no twin.) The twin built for a
  build of the kernel is recorded for that build (`.twin-stated.json`), so every `ref_set` reply names it under
  `stated` and a later compare of the same build reuses it. If the page starts building the twin when the
  kernel opens, **Run** waits for that build and uses its result. If the kernel changes while the serve compiles,
  patches or verifies the twin, it skips the record and reports `superseded`. Send the request again for the new
  build. A request that may build the twin is admitted and charged as a build
  (`serve/admission.py:builds`, `serve/person_budget.py`). A SASS patch or edit whose body is too
  large for a person's front to read is charged by what its first 8 KiB show: a run there that names `ref: "stated"`
  is charged as a build, while a run the front cannot see is charged as a GPU run without a build, so the one
  reference build such a body may make goes uncharged. A run or sweep whose body is too large to read is likewise
  charged and admitted as the plain run it almost always is, so its reference build goes uncharged too.
- **Pinning this source's reference** is a hand pin like any other: **Pin source's ref** in the `ref` popover, or
  `ref_set {name, version: "stated"}`, builds the twin when it is not built for the current build and pins it. It
  refuses `409 no_stated_reference` when the source has no complete reference blocks, and `400` when `function` is
  also passed.

A build's reply still names the pin as it stands (`ref_pin`), so a page that built can show it without a second read.
A checkout into a new agent copy carries the version the base's person or agent pinned, with its acceptance
predicate, so the copy runs as its base does (`checkout_ops._carry_into_copy`). It never carries a pin of the base's
own twin: the copy's counterpart is its own source's reference, which needs no pin.

A run's plan file may name `ref = "stated"` too, but only a request that names it builds the twin, because the
front charges and admits a request by what the request says. A plan's `"stated"` reads the twin already built for
the current build, and refuses `no_stated_reference` when there is none, naming the request key that builds it.

Older releases could pin a twin automatically. The store does not always say who made a pin, so old pins stay
until someone unpins them. Starting a serve or importing a store pack keeps each pinned version and its function.
A run with `ref: "ref"` uses the pin. A run with `ref: "stated"` uses the current build's twin and leaves the pin alone.

### Pinning another kernel, patch, or older version

You can pin a version in several places (`serve/ref_ops.py`).

- **Another kernel or older version in the `ref` popover (`#refOther`)**: four selects cover project, target, kernel
  function, and version (`#refOtherVer`, defaulting to the current version and listing earlier `v_...` versions for the
  selected kernel via `AppLive.versionsFor`). Cross-file and cross-project function pins store `ref_function` beside
  `ref:<name>` and bind parameters by name.
- **History timeline and experiments (`history.js`)**: rows with a known runnable version expose a `pin as ref` action.
- **Look mode (`refcompare.js`)**: while viewing an earlier state read-only (`KSubject.looking()`), the `ref` popover
  offers `Pin <shortId> as reference` (`lookPassFor("ref_set")` lets intentional reference-pin writes pass the
  read-only preview gate via `X-KScope-Look-Pass`).
- **Inline-SASS `current` pins**: calling `ref_set` with `version: "current"` or `"current:<other>"` on an inline-SASS
  build resolves to the runnable promoted patch `patch:<target>:p<top>` rather than the unrunnable marker twin.

## 2. The plain-CUDA twin diff

Turn on **diff** in the SASS header to show **vs plain CUDA** (`#sdTwin`, `sassdiff.js`) for an eligible
kernel with no B selected. Turning diff off removes the button. Clicking it builds the source's twin for inspection with
`ref_set {name, _stated: true}`, which pins nothing. One that fails keeps the pin and the recorded twin as they were.
Over HTTP and MCP, `inline_sass_ref {name}` builds the plain-CUDA twin of a kernel's `__sass__` blocks the same way
and pins nothing either (`inspect: true` reports eligibility only).

## 3. Run and Perf compare chooser (`#lxCompareSel`)

The browser saves explicit choices per kernel in `localStorage` under `ks:compare@2` (`webui/launchrules.js`
migrates `ks:compare@1` on first read). A saved choice, including `off`, always wins.

With no choice, Run and Perf start on `"none"` (`off`) except for shipped tutorials and
starting kernels installed with `compare = true`.
Those start on `"stated"` while the source has complete `else` coverage or `__ref__` blocks. Removing the
reference returns the default to `off`. Only tutorials show "(tutorial default)" beside the automatic choice.

`webui/launchpaint.js` draws five targets.

| Value | Label | Side 0 compared against |
|---|---|---|
| `"none"` | off | Runs the subject alone (no compare). |
| `"ref"` | ref · v_… | `ref:<name>`, what a person or an agent pinned. The label is "ref · source ref" when the pin is this source's reference, and "ref (nothing pinned)" when nothing is pinned. |
| `"stated"` | source ref (else) | This source's `__ref__`/`else` twin (`ref: "stated"`), without moving `ref:<name>`; offered when the pin is not already that twin. The label adds " · not built yet", " · building" or " · did not build" until the twin of the current build is built, and choosing it asks the serve to build it. |
| `"original"` | original | Unpatched build on top of a SASS patch (refused on inline-SASS marker twins). |
| `"stateB"` | state B · v_… | The state selected as B in the state bar. |

There is **no silent fallback**. If the chosen target is unavailable (for example `"ref"` when unpinned/off, `"original"`
on an inline-SASS build, `"stated"` when the source lacks reference blocks, or `"stateB"` when no B is set), the UI
displays `#lxCmpWarn` with **Run alone** and **Turn off** buttons, and gates Run and Perf until resolved. Both **Run**
and **Perf** follow `#lxCompareSel`; **Power** (`powerCapture: true`) runs solo phased capture. `sassrun` and
`ref_compare` accept `ref: "stated"` alongside `"ref"`, `"v_..."`, and `"patch:..."`, and `sweep` accepts `ref: "stated"`
too.

`ref_compare` names the kernel build in `current_version_id`. For `"stated"` this is the build recorded with
the twin. A request for a stated reference on a binary without source returns `no_source`.
Once both sides are staged, the serve waits up to two seconds for the kernel's write lock and checks
the build before dispatching the pair or run. If the lock stays busy, the serve returns `409 kernel_rebuilding`.
If a rebuild replaced the build, it returns `409 kernel_rebuilt`. In either case, send the compare again.
A rebuild after dispatch leaves the measurement in place.

When an inline SASS patch runs in place of the marker build, `patch_id` names the patch and the SASS diff
and stored values use its saved `measured_version_id`. If no saved patch matches the bytes, `lens_note`
explains that those comparisons describe the build. A kernel without a saved version can still compare
its working artifact against a pin or a named version.

## 4. Plan `[expected]` toggle (`#lxExpected`) and `.h5` separation

When the active launch plan defines `[expected]` outputs, Overview shows an **expected** checkbox (`#lxExpected`,
persisted per kernel under `ks:expected@1`, default on). Unticking it passes `expected: false` on `/api/sassrun` and
`/api/ref_compare`, skipping `plan_expected` evaluation while marking the run `expected_skipped: true`.

Compare runs that also have `[expected]` store both side 0 and the plan's expectation separately inside `<run_id>.h5`
(`serve/run_h5.py`):

- Side 0 reference outputs are saved as `ref_<param>` (`buffer_role = "ref"`, `expected_from = "reference"|"original"`).
- Plan `[expected]` values are saved as `expected_<param>` (`buffer_role = "expected"`, `expected_from = "plan"`).
- Output diffs (`diff_abs_<param>`, `diff_rel_<param>`) compare against `ref_` in compare runs and `expected_` in solo
  runs.
- `h5view_list.js`, `h5view_diff.js`, `numscope_ops.py`, and `h5x.py` read each dataset's role from its `role` attr
  and pair a buffer's datasets by their `param` attr, never by their names, so an input called `ref_y` or
  `expected_y` is never taken for a reference. A file without those attrs pairs by name prefix.
- Run files written before this separation kept the plan's values as `ref_<param>` with `expected_from = "plan"` and
  no `expected_<param>`; they read as before.
- `readback_preview` takes `expected` as the run does, so the save line prices the run it will start, and an edit's
  run (`inline_sass`, `sass_textedit`) and a build's `early_run` take `expected: false` too.

## 5. CUDA block trace toggle (`#edTraceRef`)

In the CUDA trace tab (`trace.py`, `launchpane.js`, `livearmed.js`), `#edTraceRef` (**vs else**) defaults on for block
traces and can be unchecked per session to send `reference: false`, skipping the reference side when only inline-SASS
values need tracing.

## 6. Scoped acceptance predicates and named verdicts

Stored acceptance predicates (`ref_config`, evaluated in `serve/run/execute.py`) are scoped strictly to comparisons
against the pin: a run with `ref: "ref"`, a sweep with `compare: true, ref: "ref"`, and the pair `ref_compare` times
against the pin (`LaunchContext.against_pin`). `predicate` and `authored_for_version_id` are never applied to
`"original"`, `"stated"`, or ad-hoc `v_...`/`patch:...` comparisons, nor to a plain `bench_pair`.

A run compared against a reference (`ref` `"ref"`, `"stated"`, a version, or the plan's `ref`) carries
`payload["reference"]` with `{version_id, label, arch, artifact, kind}`, plus `function` when the pin names another
function. A run compared against the original carries no `reference`. So `webui/outputpane_render.js` names the actual
side and short version id in verdict headings (for example `source ref v_...`, `ref fn (v_...)`, `v_...`, or
`original`) plus `(expected skipped)` when applicable.
