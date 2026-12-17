GPU coredump on run_cubin / run_cubin_batch — where a faulting
kernel stopped. Off unless an item asks.

WHEN. Not the first thing to try. On a device exception
(CUDA_ERROR_ILLEGAL_ADDRESS 700, MISALIGNED_ADDRESS 716,
ILLEGAL_INSTRUCTION 715, LAUNCH_FAILED 719, HARDWARE_STACK_ERROR
714, ...) run the item with "sanitizer": true first
(kbox_help('sanitizer')). If the cause is still unclear, set
"coredump": true on the same item: the driver writes a GPU core
at the exception and cuda-gdb reads it, which names the faulting
instruction even where memcheck cannot see the cause (an
illegal instruction, a stack error, a trap).

THE KEY. "coredump": true, or {"memory": false|true,
"keep_file": false|true}. Absent or false: nothing changes.
  memory     false (default): the core has no global, shared or
             local memory, so it stays small (the constant banks,
             which hold the kernel's parameters, stay). true: the
             memory too; it can be very large, so it is refused
             unless the operator enabled it
             (KBOX_COREDUMP_ALLOW_MEMORY) — the default core plus
             keep_file is the standard path.
  keep_file  true: the raw core also goes to the returns volume
             (fetch_blob pages it), up to 256 MiB; a larger core is
             not kept and `why` says so.

THE BLOCK. result["coredump"], and on the error envelope when the
run failed, which is the case it is for:
  requested, memory   echo of the ask
  captured            a core was written (false + why when not:
                      "the kernel raised no device exception")
  cores, file_bytes, sha256   the core cuda-gdb read (the first)
  exception           e.g. "Warp Illegal Address"
  kernel, function    the kernel's name; its symbol (mangled for
                      C++), the cubin function pc_offset is in
  pc, pc_from         the error PC ($errorpc), or $pc when the
                      exception recorded none (pc_from says which)
  pc_offset           BYTE OFFSET INTO THE FUNCTION of that
                      instruction: disassemble the same cubin and
                      it is one SASS row (sanitizer faults[].pc_offset
                      is the same unit)
  sass                that instruction as cuda-gdb disassembles it
  coordinates         {kernel, grid, device, sm, warp, lane,
                      block: [x,y,z], thread: [x,y,z]} of the focus
  address             the memory address that instruction used for
                      the focused thread (coordinates), as hex: a
                      virtual address for global and generic, the
                      offset into the window for shared and local.
                      cuda-gdb prints none, so it is worked out from
                      the address operand and that thread's registers
                      in the core. A warp exception does not say
                      which lane faulted: this one's address can be
                      fine while another lane's was not
  address_space       global, shared, local or generic
  address_operand     the operand it came from, e.g. "[R2.64+0x20]"
  address_from        "registers" when address is set, else null
  address_why         why address is null: it is null rather than
                      possibly wrong, e.g. when the instruction
                      overwrote its own address register (LDG R3,
                      [R2.64]), a loop could have run it again, or
                      it is not a load, store or atomic
  summary             one line of the above; its address is
                      marked as the focused thread's
  summary_tail        the end of cuda-gdb's own transcript
  kept                {encoding: volume, file, sha256,
                      returned_bytes} for fetch_blob, or null
  why                 what is missing and why, or null

NO cuda-gdb. Every GPU image carries cuda-gdb now (FAST's since
c50). On a worker that still lacks it, captured is true, summary
is null and `why` names it. Use keep_file: true and read the core
locally with `cuda-gdb -nx -batch -ex 'target cudacore <file>'`.

COST AND LIMITS. The item gets a fresh private worker (never a
pooled one) and never shares a session; its per-launch watchdog
is at least 15 s, because the driver writes the core before the
failing launch returns. It cannot go with sanitizer (both use
the driver's debugger interface: run two items), benchmark (with
coredumps armed the driver holds faulted warps at exit, so a time
is not the plain kernel's). repeat,
background_stop and salvage work as usual.
