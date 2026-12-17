compute-sanitizer on run_cubin / run_cubin_batch — what a
faulting kernel actually touched.

Set "sanitizer": true on an ITEM. The worker daemon (the
process that launches the kernel) is spawned under
compute-sanitizer for that item, and the parsed report comes
back as result["sanitizer"].

WHERE THE REPORT LANDS. A kernel that faults still fails: the
result is an error envelope, not ok:true. The report rides that
envelope, which is the whole point — you ask for the sanitizer
BECAUSE the run failed, so the failing result is where the
answer has to be.

THE REPORT.
  status        clean | errors | no_output | truncated | unavailable
                (truncated: the tool printed output but no ERROR
                SUMMARY, e.g. the watchdog killed it; not clean)
  error_count   the tool's own ERROR SUMMARY count (null when
                the summary line is missing)
  faults[]      one record per reported fault:
    kind        e.g. "Invalid __global__ read of size 4 bytes"
    access      read | write | atomic;  space  global|shared|local
    size_bytes  width of the access
    function    the kernel signature the tool named
    pc_offset   BYTE OFFSET INTO THE KERNEL of the faulting
                instruction. Disassemble the same cubin and this
                is the instruction address — the one field that
                turns a fault into a source line.
    source      {file, line} when the cubin carries line info
    thread,block  the reporting lane
    address     the bad device address; detail says how far it
                is from the nearest allocation
  raw_tail      the tail of the tool's own log, path-scrubbed

A CLEAN MEMCHECK IS NOT A BOUNDS PROOF. KernelBox packs the
inputs into one arena allocation and the outputs into another. A
read or write a little past a buffer lands in the next buffer or
in padding, which memcheck sees as valid memory, so it reports 0
errors. Shared memory is the same: memcheck checks an access
against the block's whole shared window (static plus dynamic),
not against one array, so an access a few bytes past a shared
array passes. A clean memcheck result carries a note that says
so. To catch a global overrun, use a guard pad: make the buffer
longer and fill the tail with a known value (NaN in an input
shows up in the outputs; an output's tail keeps its seed fill:
step 0's default clear keeps a seed, but "clear_outputs": true
zeroes it). For either kind, check the output values.

A CLEAN INITCHECK SEES LITTLE HERE. initcheck checks global
memory only, not shared memory. KernelBox writes every plan
buffer before the launch (inputs, output seeds or clears,
scratch), so a plan buffer never counts as uninitialized. In
practice it flags only reads of memory the kernel mallocs
itself. A clean initcheck result carries a note that says so.

status="unavailable" means compute-sanitizer is not installed
on the worker. The kernel then ran UNSANITIZED — that is not
evidence that it is clean.

The wrap is per WORKER PROCESS and per DISPATCH: it never rides
the server environment, so one caller's sanitized item cannot put
another caller's kernel under the tool.

COST. Instrumented kernels run 10-100x slower, so the item's
per-launch watchdog is raised to at least 30 s and the item
never shares a session with another (the wrap is per worker
PROCESS). Keep the grid small when you sanitize: one faulting
block is as diagnostic as ten thousand, and the whole dispatch
still has to finish inside gpu_task_timeout_s.

OTHER TOOLS. sanitizer={"tool": "racecheck"} for shared-memory
data races, "synccheck" for illegal barrier/warp-sync use,
"initcheck" for reads of uninitialized global memory (in
practice: memory the kernel mallocs). memcheck
is the default and the one to reach for on
CUDA_ERROR_ILLEGAL_ADDRESS.
