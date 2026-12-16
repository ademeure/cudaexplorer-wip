# Editing instructions and metadata

## 1. Decide what moves

For an in-place opcode or immediate change, update the kernel's `.bin` file.
For additions, deletions or reordering, also provide the
[offset map](TOOLCHAIN.md#write-a-map-for-a-real-edit). A successful rewrite
only says the editor accepted the binary structure. Recheck scheduling,
branches, memory access and numerical results.

## 2. Keep byte offsets and instruction indices distinct

An instruction index of 3 corresponds to byte offset `0x30`. A map records
the old offset at each new position. The [parser](src/toolchain/map_file.rs)
checks the map against the original length and the new body.

## 3. Check which offsets follow a move

The editor can update relocation sites, instruction-offset lists and the
indirect-branch records it understands. The
[offset inventory](src/cubin/validate.rs) marks which
sites the rewriter handles. Run `target/release/cuda-edit nvinfo-layouts`
from this directory to list the supported metadata layouts.

## 4. Review control flow

The assembler must recompute branch immediates for the final layout. An
offset map alone cannot change the meaning of a branch instruction.
For duplicated indirect branches, see the `jtcopy`, `jtcopy-offset` and
`jtrun` headers in the [map parser](src/toolchain/map_file.rs).
Check the original and copied targets separately.

## 5. Account for resources

The optional map headers `regcount`, `shared` and `frame` declare registers
per thread, static shared memory in bytes and stack frame size in bytes.
Each header may appear once, before the instruction rows. Check the
[binary layout notes](FORMAT.md) when an edit changes parameters or resource use.

## 6. Choose a more specific edit

Run `target/release/cuda-edit --help` for each command's arguments.

### 6a. Update source mappings

`line-map` takes a JSON line map. Use it when the generated instructions
should point to different source lines in a debugger or profiler.

### 6b. Append a pointer parameter

`param-append` adds one trailing eight-byte pointer to the kernel metadata.
Update the launch arguments and any instructions that need the new pointer.

### 6c. Declare register and stack resources

`regcount` sets the declared register count. Check that every register the
kernel still uses fits before reducing the count. `frame-grow` increases
the frame and stack allocation by a multiple of 16 bytes. It requires
existing frame and stack records.

### 6d. Change the cluster dimensions

`cluster-dims` sets the three cluster dimensions in the cubin. Check the
launch configuration against the new dimensions before running the kernel.

### 6e. Compose a kernel from multiple inputs

`cuda-edit compose` consumes a `cuda-edit/compose@1` JSON specification and
writes a new cubin. Relative input paths resolve next to the specification.
The shell kernel supplies launch settings and parameters. The pieces supply
code and the provenance for rebuilding symbols, metadata and source mappings.
See the [specification parser](src/compose/spec.rs)
and the [composition steps](src/compose/mod.rs).
