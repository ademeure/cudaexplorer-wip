# QuickRunCUDA compatibility

`kbox quickrun` is the migration surface for scripts that used the retired
QuickRunCUDA harness. It keeps the active legacy ABI and artifact convention
while delegating compilation, isolated execution, VMM buffers, and event timing
to KernelBox.

```bash
kbox quickrun kernel.cu -A 1048576 -B 1048576 -C 1048576 \
  -t 256 -b 120 -s 0 -0 1 -1 2 -2 3 -T 100
```

The kernel entry point remains:

```cpp
extern "C" __global__ void kernel(
    void *A, void *B, void *C, int arg0, int arg1, int arg2);
```

Supported compatibility flags:

- source: positional path or `-f/--kernel-filename`;
- artifact reuse: `--reuse-cubin` reads `./output.cubin`;
- math: the source compiles with `--use_fast_math`; `--no-fast-math`
  compiles it IEEE (a kbox addition; the Compiled line on stderr names it);
- buffers: `-A/-B/-C` sizes in 32-bit words;
- launch: `-t`, `-b`, `-s`, and `-p` (one block per SM);
- scalars: `-0`, `-1`, `-2` signed 32-bit integers;
- timing: `-T` event-timed launches after one initial run;
- initialization: `--randomA`, `--randomB`, `--randomMask`, `--randomSeed`;
- C I/O: `--load-c`, `--dump-c`, and `--dump-c-format` with `raw`,
  `int_csv`, or `float_csv`.

Compiling always writes a native `output.cubin` atomically in the current
directory. `--load-c` requires exactly `C * 4` bytes. CSV output preserves the
legacy sparse-field convention: zero dwords are empty fields, so comma position
still identifies the original word index.

This is a compatibility bridge, not a second KernelBox workflow. New kernels
should use `kbox iterate` and a test file so verification, richer launch plans,
and persistent sessions are explicit.
