# Editing and scheduling SASS

Build a CUDA baseline with the same inputs and target as your edit. Keep it
open in the other pane. In KernelScope use the inline_sass topic for source
blocks or vsass for editing the disassembly. In KernelBox use sass_analyze,
sass_lookup and sass_textedit. Start with a small span and keep automatic
scheduling enabled while you check the arithmetic.

Read every input, output, predicate and live temporary across the span.
A register name can also stand for the first register of a wider operand.
For manual control words, check the wait mask against the earlier read and
write barriers on every incoming path. The stall field sets issue spacing.
Use the scoreboard for operations whose completion time varies.

Compare outputs before timing. Include tail tiles, the smallest valid
launch and the real problem size. If the results agree, time both versions
on one GPU with the same inputs. Check spills, registers per thread and
occupancy if the smaller instruction count costs more time.
