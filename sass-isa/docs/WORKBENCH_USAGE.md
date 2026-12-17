# SASS Workbench — usage (humans & LLMs)

The CLI flow for iterating directly on assembly: **decode → edit → run+diff →
waveform**, fail-closed at every step. Linux + CUDA + a GPU. The schema targets
`sm_103a`; on Blackwell its `.text` is byte-identical to `sm_120`, so you can
assemble and run on any sm_120 GPU.

Prereqs: `cuda-edit` built (`make cuda-edit` at the repository root); `nvdisasm`
on `PATH`; the repo's `schema.json`. Override paths with `$CUDA_EDIT`, `$NV_SCHEMA`.

## 1. See the kernel (decode)

```bash
python3 tools/sass_workbench.py decode kernel.cubin            # human
python3 tools/sass_workbench.py decode kernel.cubin --json     # for an LLM
```
Each instruction shows its **byte offset**, SASS, decoded **control word**
(stall / yield / barriers / wait / reuse), and 128-bit hex. The offset is the
edit address.

## 2. Edit a line → runnable cubin (edit)

```bash
# Preview (no write), machine-readable:
python3 tools/sass_workbench.py edit kernel.cubin --at 0x1c0="DFMA R6, R4, 4, R6" --dry-run --json
# Apply one or more same-length edits, emit a runnable cubin:
python3 tools/sass_workbench.py edit kernel.cubin -o patched.cubin \
    --at 0x1c0="DFMA R6, R4, 4, R6" --at 0x120="DFMA R6, R2, R6, R4"
```
Same-length edits only (operand / opcode / immediate). The original **scheduling
control word is preserved**, so the kernel still runs correctly. **Fail-closed**:
any line that won't assemble aborts the whole edit — no wrong bytes are ever
written. Length-changing edits (insert/delete) are not yet supported.

**Register-set lint.** Preserving the control word is only sound if the edit keeps
the instruction's register read/write set. If an edit changes it (e.g. a different
destination register), `edit` prints a `⚠ lint` warning that the preserved
scoreboard may no longer protect that row; `--strict` refuses such edits outright.

## 3. Prove it stayed correct (tune = edit + run + diff + waveform)

Provide a *runner* that runs the kernel on fixed inputs and writes its raw output
buffer: invoked as `<runner> <cubin> <out_buffer>`. Then:

```bash
python3 tools/sass_workbench.py tune kernel.cubin \
    --runner ./run_dump --at 0x1c0="DFMA R6, R4, 4, R6" \
    --dtype f64 --html wave.html
```
Runs the baseline and the edited cubin, diffs every output element, and writes a
**value-waveform** page. Exit code: `0` if identical/within-tol, `1` if diverged.
`--json` emits the full report. `--atol/--rtol` set tolerance; default is
bit-exact.

## 3b. Pinpoint WHERE it diverged (per-instruction trace)

Output divergence tells you *that* values changed; the per-instruction trace tells
you *which instruction* first changed them, across all warps. Use the `trace`
subcommand — the SASS-injection tracer (a length-changing edit dumps every
instruction's per-lane result into a side buffer; the real output stays bit-exact).
It needs a declarative launch spec (`tools/launch_spec.py`) instead of an opaque runner,
because it must own the launch to allocate + read back that side buffer.

```bash
python3 tools/sass_workbench.py trace kernel.cubin \
    --launch spec.json --at 0x1c0="DFMA R6, R4, 4, R6" --dtype f64
# baseline = kernel.cubin; edited = kernel.cubin + the --at edit (none => identity)
# master gate: ✓ instrumented == uninstrumented
# ✗ DIVERGED  first divergence at /*01c0*/ DFMA ...  (value, all 8 warps, dyn-step 12)
```

`spec.json` describes the launch as data:
```json
{"kernel":"my_kernel","grid":[8,1,1],"block":[128,1,1],
 "inputs":[{"name":"x","dtype":"f64","shape":[1024],"init":{"arange":[1.0,0.5]}}],
 "outputs":[{"name":"y","dtype":"f64","shape":[1024]}],
 "params":["x","y",{"scalar":{"dtype":"i32","value":1024}}]}
```
`--max-slots N` bounds the per-warp side buffer; a clamped (truncated) trace is
reported LOUD as inconclusive, never silently partial.

It single-steps one thread through both the baseline and edited cubin via
`cuda-gdb` (`break_on_launch` — works on a stripped cubin, no `-G`, no kernel
modification), records the live registers at every SASS instruction, and
attributes divergence to the **producing** instruction (so uninitialized-register
noise is ignored and you get the exact origin). Slower than the output diff; use it
to localize a regression. Lower-level tools: `sass_vtrace.py` (capture one trace) and
`trace_divergence.py` (diff two traces; `--selftest` is GPU-free).

## 4. Diff two buffers directly (value_divergence)

```bash
python3 tools/value_divergence.py base.bin edited.bin --dtype f64 --html wave.html
```
Classifies every element **exact / within-tol / diverged** with abs, rel, and
**ULP** distance (the FP64 correctness metric); surfaces NaN/Inf transitions.
`--selftest` runs a GPU-free check. Open `wave.html` (or `viewer/value_waveform.html`
and drop the `--json` file): flat = matched, spikes = diverged (height ∝ log ULP).

## The LLM loop

1. `decode --json` → find the instruction + offset to change.
2. `edit --dry-run --json` → confirm the new bytes assemble and what changed.
3. `tune --json` → apply, run, and read the `divergence.verdict` (+ `max_ulp`).
4. If `diverged` and that was unintended, revise the SASS and repeat; if
   `identical`/`within-tol`, the edit is numerically safe.

Every step is fail-closed and machine-readable, so an agent gets the same signal a
human sees in the waveform.

## Reproduce / verify everything

```bash
tools/workbench_test.sh            # one command: every self-test (GPU-free + GPU)
tools/roundtrip_selftest.sh        # just the round-trip, end-to-end on the local GPU
tools/fp64_demo.sh                 # the FP64 north-star demo (docs/FP64_DEMO.md)
```

`workbench_test.sh` runs the unit self-tests, the `/api/value_diff` endpoint smoke
(both GPU-free), and the GPU end-to-end checks (which self-skip without a GPU). It
exits 1 if a check that ran failed, else 97 (NOT MEASURED) if one skipped, unless
`--allow-skip`; the two GPU scripts exit 97 on their own skips the same way.
