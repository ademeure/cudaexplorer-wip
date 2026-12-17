# saxpy: the smallest streaming kernel

`out[i] = a * x[i] + y[i]` over `n` floats. It moves 12 bytes and does 2
flops per element, so it is bound by memory bandwidth at every size: the
fraction of the GDDR7 peak (`SOL bw` in `kbox climb status`) is the score.

## Why it matters

The same access pattern is every elementwise op in a model step: the
residual add, a bias add, an optimizer's `p -= lr * g`. What makes this
kernel fast makes all of them fast.

## The shapes

- `small` (64 K elements): launch-bound; a guard.
- `odd` (262147): not a multiple of 4, so a vector kernel needs a tail.
- `mid` (1 M, a target): 12 MB; the inputs come from DRAM (the benchmark
  cleans L2 before each launch), the output stays in L2.
- `big` (64 M, a target): 768 MB a launch, DRAM-bound.

The baseline is a persistent grid-stride loop with one 256-thread CTA per
SM. It is correct and simple, and it starves the memory system: 48 K
threads with 8 bytes of loads in flight each, where Little's law asks for
about 1.6 MB in flight (1.6 TB/s times ~1 us). One element per thread with
a CTA per 128 elements already reaches about 99% of the GDDR7 peak on `big`
(measured with this harness, 2026-09-30); past that, what is left is launch
latency on the small shapes.

## Ideas an expert would try

1. 128-bit loads and stores (`float4`), with a scalar tail for `n % 4`.
2. More bytes in flight per thread: two or four `float4` per thread, all
   loads issued before the first store.
3. Streaming cache hints: `__ldcs` / `__stcs` (evict-first), so the output
   does not push the inputs out of L2.
4. 256-bit loads on sm_120a (`ld.global.v8.f32`, PTX 8.8+).
5. The launch first: enough CTAs to fill every SM several times over, or
   a persistent loop with far more threads (`// climb-launch:`).

`candidates/` holds the three kernels of the recorded run in
[CLIMB.md](../../../docs/CLIMB.md): one slower, one faster, one wrong.
