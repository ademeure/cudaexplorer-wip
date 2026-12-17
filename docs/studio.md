# A first experiment in the IDE

Can two kernels pass the same test and still return different numbers? This short tour
finds out with a multiply followed by an add, and shows you the main parts of the IDE on
the way. The first half needs only a compiler. The second half runs on a GPU, which costs
money on Modal.

## Find one line in the machine code

1. Open the IDE. On [Modal](modal.md), use the sign-in link that `uv run deploy.py`
   printed, or get a new one with `uv run deploy.py open`. On
   [Linux](local.md#build-and-inspect-kernels-on-linux), it's at http://127.0.0.1:8764/.
2. Choose `demo_saxpy_fma` in the project search, and an L4 or another card that supports
   inline SASS. For a clean copy, press **Alt+N**, choose **Multiply-add rounding** under
   **Starters, short examples and tutorials** and give it a new name.
3. Press **Build** and select `FMUL` in the source. The SASS pane shows the multiply and the
   `FADD` that uses its result, and clicking a SASS row takes you back to its source. With
   the cursor on `FMUL`, **Alt+I** opens the **ISA Atlas**. **Ctrl+click** the opcode
   (**⌘+click** on a Mac) to open its exact 128-bit word in the **Encoding Lab**.
4. Pin this version with **ref** in the header. Replace the two instructions with the
   commented-out `FFMA`, build again and turn on **diff** in the SASS pane. One instruction
   now stands where there were two. None of this needs a GPU.

Every build saves the project, and you can reopen an older version from the header. If you
can't find a pane, press **Ctrl+Shift+P** (**⌘+Shift+P** on a Mac) and type part of its
name. The **?** menu has the illustrated guide and the keyboard shortcuts.

### What do the instruction bytes mean?

In the ISA Viewer, choose **SM 89**, open **Instruction Atlas** and find `FFMA`. Choose
**SASS Static Check**, press **Try FFMA**, then **Decode** to see the operands and control
fields of the encoded word. Change a register and compare. You can also do this
[without CUDA](local.md#assemble-in-the-offline-viewer), or
[set the control fields yourself](assembler.md#read-an-instruction-both-ways).

## Compare the answers

Open **Execution** and look at the **Plan** tab, which sets the grid, block, inputs,
output and tolerance. It's worth reading before you run unfamiliar code. Both versions
here share the same plan.

1. Select the original version. In **Overview**, choose **source ref (else)** next to
   **Run**, then **Compare vs ref**. The CUDA reference uses `fmaf`, which rounds once,
   while the separate multiply and add round twice.
2. Open **H5 Explorer** from the command palette and pick the run on the left. Select `y`,
   switch between **value**, **reference** and **|Δ|**, and choose **Line** to plot the
   absolute error.
3. Do the same with the fused version, and look at the largest error even if both pass.
   For timing, use **Perf** on the same card with the same inputs. A shorter instruction
   sequence can still take the same time.

![H5Web’s line plot of the absolute error in the first 256 outputs, with three peaks just below 2.5 × 10⁻⁷](absolute-error.png)

This comparison on an RTX PRO 6000 passed. The largest error among the 256 values plotted
was 2.38 × 10⁻⁷, and across all 65,536 values it was 4.77 × 10⁻⁷. Download the `.h5` file
and [open it in NumScope](local.md#analyze-saved-outputs-with-numscope) to see which values
differed most and by how many floating-point steps. It works offline.

The version you pin for a diff and the reference you choose for a run answer different
questions, so check both.

A kernel whose plan has no expected outputs still tells you whether an edit changed them.
Each **Run** hashes every output buffer of up to 64 MiB whole and compares the hashes with
the newest earlier run of the same function on the same inputs, so the result says "same
outputs as the last run" or names the outputs that changed. That earlier run was never
checked, so this is no pass or fail. An agent asks for the same check with
`run {name, function, same_as: "auto"}`.

### Keep the results

A run can check all 65,536 outputs but store only the first 256. The count beside each
buffer says how much you can plot or download. To keep more, set **Whole buffers** to **On**
under **Inputs** and **Outputs** in **Overview** before you run, and check the estimated
sizes.

To save your work, open the chevron next to **Copy the source** in **Source**, choose the
current file or the whole project, and press **download**. On Modal, run files can vanish
when the IDE scales down unless you [keep run history](modal.md#keep-run-history), so
download anything important. Check the last successful save in the **console** before you
stop or update.

### Work in a folder with your editor or an agent

In Chrome or Edge, **Save to a folder** under **watch** in the Source header copies the
source files to disk and follows your edits. If the header is narrow, look under **⋯**.
Pause watching before you edit the same file in both places, because a save on disk
replaces the text in the browser.

To build from a terminal, or let an agent work on the project, choose **Pair in a folder**
under **Agent** instead. Pick an empty folder, allow writes, leave **requests** on and keep
the tab visible. Then run these in that folder.

```sh
python3 kgo.py                          # read the current project state
python3 kgo.py '{"want":["build"]}'     # ask the IDE for a CPU build
```

Look for `done` and the build result. If it times out, `python3 kgo.py --wait ID` picks up
the same request. To try an agent without setting up MCP, start it in this folder and ask it
to read `kscope-guide.md`. Every GPU action starts allowed, and each one costs money on Modal,
so switch off under **watch** the ones you do not want the agent to run. The browser remembers
your choice. **Stop** next to the folder name disconnects.

## Go further

| Question | Try this |
| --- | --- |
| Which instructions wait on a load? | Build [Manual scoreboards](examples.md#read-a-scoreboard) and look at the load waits in **Warp timeline**. |
| Why did two lanes diverge? | Create **Loop trace**, then use **CUDA trace** for source values and **SASS trace** for registers, on the same warp and lanes. |
| Can a different instruction order help? | With a Blackwell target (`sm_100a`, `sm_103a` or `sm_120a`), choose **optimize order/regs** under **⋯** in the SASS pane, then [compare both versions](optimization.md#inspect-an-optimizer-proposal) on the same card. |
| Can I edit just the machine code? | Choose **edit** in the SASS pane. **Apply** assembles a new version and checks its schedule, and **A/B** in the Project pane compares it with the original. |
| What do the hardware counters say? | **NCU profile** runs [Nsight Compute](modal.md#enable-blackwell-optimization-and-profiling) on the selected GPU. Start with one metric. |

If verification refuses a schedule, read its message before you try a run. The
[examples](examples.md) go further into control words, registers and launch plans, and
[KernelScope](clients.md) repeats any of this from a terminal or an agent.
