# How to use cuda-edit

Start with the [build and round-trip example](README.md). Run the commands
below from `cudaparsers/`. They use the same `work` directory as that example.

## What the dump contains

`manifest.txt` and `manifest.json` describe the original input and its cubins.
Keep the original file in place while editing. Use `cuda-edit list` to find
the exact path of each kernel's machine code. The demo has one kernel, stored
in `cubin0/vadd_kernel.bin`. A dump made with `--no-disasm` needs no NVIDIA
tools. Applying it reads the binary edits directly.

If the body changes length, `apply` needs a file with the same stem and a
`.map` extension. It uses this **provenance map** to move metadata along with
the instructions. Reordering instructions also needs a map, even when the
byte count stays the same.

## Try an identity map

Write a map that leaves all instructions at their original positions.
The first three lines will be `0x0`, `0x10` and `0x20`.

```sh
body="$work/dump/cubin0/vadd_kernel.bin"
python3 - "$body" <<'PY'
from pathlib import Path
import sys

body = Path(sys.argv[1])
size = body.stat().st_size
assert size % 16 == 0
body.with_suffix(".map").write_text("".join(f"{i:#x}\n" for i in range(0, size, 16)))
PY
target/release/cuda-edit apply "$work/dump" "$work/mapped.cubin"
target/release/cuda-edit dump "$work/mapped.cubin" "$work/check" --no-disasm
cmp "$body" "$work/check/cubin0/vadd_kernel.bin"
```

The last command compares **kernel bytes**. An explicit map requests a
metadata rewrite, so the surrounding cubin can differ. An unedited dump
without a map preserves the entire original file.

## Write a map for a real edit

Write one line for each 16-byte instruction, in the order the instructions
appear in the new body. Give the original byte offset for a moved instruction. Each original
offset must be aligned, in range and unique. Write `new` for an inserted
instruction, or `new EXIT` to register a new exit in the exit-offset list.
The following map describes four instructions with a new one inserted second.

```text
0x0
new
0x10
0x20
```

An identity map is valid only if instruction positions and identities stay
unchanged. For a length-change error, check the file name, then check that
you have one entry per **output** instruction. Review [the metadata and
control-flow rules](EDITING.md) before running edited code.

For integration with a separate assembler, `apply --assembler COMMAND` runs
the supplied command on each kernel with a `.sass` file. It reads SASS from
standard input and should produce raw code bytes on standard output or write
to `CUDA_EDIT_DEST_BIN`. The map belongs at `CUDA_EDIT_MAP`. The
[standalone assembler](../docs/assembler.md) prints hexadecimal words and
also reports the instruction variant, so its output needs conversion first.
