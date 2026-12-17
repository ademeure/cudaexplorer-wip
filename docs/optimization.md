# Try a different build or instruction order

How does turning off loop unrolling change register use in a matrix multiply?
You can answer that question without a GPU.

Use [Everything on Modal](modal.md#first-install) or the
[Linux studio](local.md#use-the-local-cli-and-mcp-server). For Linux, insert
`--config "$CX_CONFIG"` after `cx.py`. The commands on this page run on the
CPU. `gpu_type` selects a compilation target. If a name is taken, use the
suggested `free_name` in every command for that kernel.

## Change one compiler setting

Create [Tiled matrix product](../studio/kernelscope/demos/starting/gemm/gemm.cu)
for an L4. Read the saved build options, turn off unrolling and rebuild the
same source.

```sh
uv run cx.py --studio call kernel_new '{"name":"tile_loop","template":"starter_gemm","gpu_type":"L4"}'
uv run cx.py --studio call launch_spec '{"name":"tile_loop"}'
uv run cx.py --studio call launch_spec '{"name":"tile_loop","build":{"unroll":"none_all"}}'
uv run cx.py --studio call propose_version '{"name":"tile_loop","gpu_type":"L4"}'
```

`launch_spec` saves settings. `propose_version` without source reads the last
version and compiles it. Check `unroll_mode`, `compiler.used` and
`vs_previous.kernels[0].registers`. The last field is a **difference**.
`kernels[0].registers` is the count for this build. With CUDA 13.5 and NVRTC
on `sm_89`, our example went from 38 to 24 registers per thread. Find
the inner loop that reads `As` and `Bs`. What happened to the multiply-adds
and the branch back to the start of the loop?

In the browser, use **unroll** in the Source toolbar. Check **⋯** if the
toolbar is narrow. Choose **none (all loops)** and press **Build**. The
**respect pragmas** choices leave explicit unroll requests in place.
Return to **auto** to let the compiler decide again. From the terminal,
restore the default and rebuild with the same target.

```sh
uv run cx.py --studio call launch_spec '{"name":"tile_loop","build":{"unroll":"default"}}'
uv run cx.py --studio call propose_version '{"name":"tile_loop","gpu_type":"L4"}'
```

### Check the compiler and math settings

In **Execution**, open **Compiler**. The **CUDA** choice can select NVRTC or
NVCC. Look at the build reply to see which one ran. **Max registers** sets a
compiler limit. Reducing it can cause spills. Check the resulting register use
and memory instructions before drawing conclusions.

**Fast math** is on by default. To turn it off for one build, use the command
below. Read `math.flags` in the reply. This experiment keeps the source and
unroll settings fixed. See [Division precision](examples.md#compare-two-ways-to-divide)
for a way to request a particular rounding behavior in the source itself.

```sh
uv run cx.py --studio call propose_version '{"name":"tile_loop","gpu_type":"L4","nvcc_flags":["--no-fast-math"]}'
```

## Inspect an optimizer proposal

The measured optimizer needs Blackwell tables for `sm_100a`, `sm_103a` or
`sm_120a`. An L4 build supports [inline SASS and scheduling](examples.md#read-a-scoreboard)
but gives `arch_unsupported` for this optimizer. Compile a separate
[Register banks](../studio/kernelscope/demos/starting/registers/registers.cu)
example for an RTX PRO 6000. Line 12 is inside the `__sass__` block.

```sh
uv run cx.py --studio call kernel_new '{"name":"register_order","template":"starter_registers","gpu_type":"RTX-PRO-6000"}'
uv run cx.py --studio call inline_sass_optimize '{"name":"register_order","line":12}'
uv run cx.py --studio call inline_sass_optimize '{"name":"register_order","line":12,"force":true}'
```

If the optimizer returns `applied: false`, check `reason`. The `force`
option asks for a candidate even without a predicted gain. Read `changed`,
`diff` and `verification`. On our build, two adds traded places. Both
requests return proposals. The saved kernel stays unchanged until you
build the edited source.

## Reschedule the active cubin

For the whole function, open **⋯** in **SASS** and choose **optimize order/regs**.
You can allow row reordering, register renaming or both. Leave **Rows** empty
for the entire function. Start with **Saved default** under **Stall & Scoreboard
Scheduling**. Press **Optimize** or use this command on the same fresh project.

```sh
uv run cx.py --studio call kbox_reschedule '{"name":"register_order"}'
```

For a cubin with one kernel, omit `function`. For more than one, pass the
chosen kernel's `symbol` from the build reply. It can differ from its CUDA name.

This operation can **save a new patch**. If `applied` is false, read `reason`.
If true, inspect the patch with the SASS diff, including the control words.
The counts in `n_moved` and `n_renamed` describe the edit. Estimated cycles
are predictions. **Force** asks for a candidate without a predicted gain.
The verifier can still reject a schedule, and identical bytes save no patch.

### Choose a scheduling preset

| Preset | What it changes |
| --- | --- |
| NVIDIA mimicry | Starts with predicted compiler stalls and raises short waits to meet dependency minimums. This is the default. |
| conservative | Uses the shortest observed waits for a dependency. An unseen pair waits for the full result latency. |
| conservative edits | Uses conservative timing but can set aside verification findings on untouched compiler code. |
| exact | Uses the raw prediction without enforcing minimum waits. The result is unverified. |
| hardware | Allows shorter waits where silicon measurements support them. This requires the whole function and leaves the result unverified. |

An explicit `sched(...)` in an inline block takes precedence over the saved
preset when building that block. Try the [preset example](examples.md#follow-a-register-through-the-block).
In the SASS editor, the control mode also matters. **auto** schedules
changed or added rows, **pins** keeps edited control words and rows marked
with `!`, and **manual** keeps every control word as written.
Stop at an unverified result and inspect the diagnostic before considering a run.

## Test the hypothesis

For a verified change, [check the plan](LAUNCH_PLAN.md), compare outputs
on the matching GPU and measure both versions on the same inputs. A smaller
register count or fewer instructions may have no effect on time. Use
[timings, traces and profiling](clients.md#5-compare-measure-and-trace) to
find out where the time went. These steps incur GPU cost on Modal.
