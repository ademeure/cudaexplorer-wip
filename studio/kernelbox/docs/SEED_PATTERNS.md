# Seed patterns: the recipe format

`kerneltools.seed_patterns` defines the bytes of every `run_cubin@1` pattern
seed. A seed is a recipe, not bytes: `{"pattern": "randn", "elem": "bf16",
"seed": 1, "salt": 2}`. The worker expands it right before the launch, so a
6 MiB random input costs about 100 bytes on the wire. KernelScope expands the
same recipe for its host reference. Both sides import this one module; a host
copy would be exactly the drift the digest echo exists to catch.

`elem` takes the short name (`bf16`, `f32`, ...) or the output-spec spelling
(`bfloat16`, `float32`): `check_elem`. `salt` is the parameter index on the
KernelScope side, so distinct buffers differ while staying a pure function of
the caller's seed.

## Plain patterns

The formulas are KernelScope's historical ones, bit for bit, so a recipe and the inline
bytes it replaced are the same buffer. `rng` below is
`numpy.random.default_rng((seed & 0xFFFFFFFF) * 1000003 + salt)`.

| Pattern | Bytes |
|---|---|
| `zero` | all zero bits |
| `lis` | floats `((i + salt*5) % 13) * 0.5 + 0.5`; ints `i + salt` |
| `constant` | `value` in every element |
| `seq` | the index `i` |
| `linspace` | floats `i / (n-1)`; ints `i` |
| `randn` | `rng.standard_normal(n)`, rounded to storage (ints truncate toward zero, then wrap). Optional `std` (> 0) and `mean`, float elems only: `z * std + mean` in f64 before the same rounding, so `std=1, mean=0` is the plain fill. Not the generator of `inputs[i].distribution "randn"` (torch, on the GPU). |
| `rand` | `rng.random(n)`, uniform `[0, 1)`; float elems only |
| `perm` | every `group` consecutive elements are `group` distinct values from `[0, pool)` (`rng.permutation(pool)[:group]`). Integer elems; `pool` required (at most `2^24`: each group draws a whole permutation), `group` defaults to `pool`. For routing indices. |
| `randint` | `rng.integers(lo, hi + 1, size=n)` (the int64 draw, narrowed after; chunked draws are the same stream). `lo`, `hi` required, both ends included. A float elem refuses a range it cannot hold exactly (`FLOAT_EXACT_INT`). Not a `fast` pattern. |
| `offsets` | no randomness: `offsets[i] = i * (total // parts) + min(i, total % parts)` with `parts = count - 1`, so `offsets[0] = 0` and `offsets[parts] = total`. Integer elems; `total` required. For balanced MoE expert offsets. |
| `bits` | `value` as a 32-bit word repeated over the storage bytes, little end first (`cuMemsetD32`). `value` is `0..2^32-1` or its signed spelling. For poison fills, a chosen NaN or denormal. |
| `randbytes` | `u8` only: `rng.integers(0, 256, size=n).astype(uint8)`. The draw must stay int64 and narrow after: `integers(..., dtype=uint8)` takes another path and draws a different stream. |

`wrap: N` on `seq` or `linspace` cycles the index: element `i` uses
`j = i % N` (`linspace` gives `j / (N - 1)`). A wrapped fill is exactly
periodic, so it is built one period at a time.

## Quantized fills

Random weights in the narrow formats quantized kernels read, built from a
hidden Gaussian sample so the bytes look like a real checkpoint. All are `u8`
except `e4m3_f32_randn_scales` (f32) and the AWQ scales and zeros (bf16).
Params ride beside `seed`/`salt` (`QUANT_PARAM_KEYS`).

| Pattern | Layout |
|---|---|
| `e4m3_randn` / `_scales` | fp8 codes `[rows, cols]`; ue8m0 scales `[ceil(rows/block), ceil(cols/block)]`, `block` 128. Never the NaN codes 0x7F/0xFF: the sample clamps to ±448 before the RNE cast. |
| `e4m3_uniform` | uniform over the 254 finite e4m3 codes |
| `e2m1_randn` / `_scales` | fp4 nibbles, low nibble first, `[rows, cols/2]`; ue8m0 scales `[rows, cols/group]`, `group` 32 |
| `e2m1_uniform`, `q2_uniform` | every code is valid: exactly `randbytes` |
| `q2_randn` / `_scales` | the Q2 format: 2-bit codes, four per byte little end first, `[rows, cols/4]`; two e5m2 bytes (s1 signed outlier, s2 >= 0) per `group` (16): `[rows, cols/group, 2]`. The quantizer (outlier on s1, 10 Lloyd iterations for s2) runs in numpy f32; torch's summation order can move about 1 group in 10^4 to the neighbouring s2 code against refs_synth. These bytes are the definition; both are valid Q2. |
| `nvfp4_randn` / `_scales` | e2m1 nibbles `[rows, cols/2]`; ue4m3 scales `[rows, cols/group]`, `group` 16. `scale = e4m3(amax / (6 * gs))`, `code = e2m1(x / (decode(scale) * gs))`, with `gs` the power of two `nvfp4_global_scale(std)` that puts a 4-sigma group at the top of e4m3. Weight: `dequant_nvfp4`. |
| `e4m3_f32_randn` / `_scales` | e4m3 codes `[rows, cols]`; f32 scales `[rows, cols/group]`, `group` 128. `scale = amax / 448` (1.0 for an all-zero group). Weight: `dequant_e4m3_f32`. |
| `u4_awq` / `_scales` / `_zeros` | the AWQ int4 triple of a W4A16 GEMM. Sample `W [K, N]`. Codes u8 `[K/2, N]`, two int4 per byte along K, even k in the low nibble. Scales and zeros bf16 `[K/group, N]`. Per group and column in f32: `s = bf16(max(wmax - wmin, 1e-8) / 15)`; `z = clamp(rint(-wmin / s), 0, 15)`, or with `frac` the unrounded value rounded to bf16 (catches a kernel that rounds its zero-points); `q = clamp(rint(W / s + z), 0, 15)`. The codes use the stored `s` and `z`, so the triple means exactly the weight it encodes. `std` defaults to 0.02. K comes from the count. Never `fast`. Weight: `dequant_u4_awq`. |
| `ue8m0` | uniform exponent codes `lo..hi` (1..254) |
| `e5m2` | finite e5m2 bytes: exponent `lo..hi` (0..30), random mantissa, sign only with `signed` |

A code fill and its scale fill are a pair, and the AWQ fills a triple: all
derive from one hidden sample, so every part carries the same params; only the
pattern name and `count` differ. The stream key is `(seed, pair, chunk)`;
`pair` defaults to `salt`, so buffers that must agree state the same `pair`.

Chunking is part of the format. The matrix is cut into chunks: one block-row
for e4m3, `ROW_CHUNK` (64) rows for e2m1/q2/nvfp4/e4m3_f32, one K-group for
AWQ. Chunk `c` owns `default_rng([seed & 0xFFFFFFFF, pair & 0xFFFFFFFF, c])`.
It draws the scale exponents first (`integers(lo, hi + 1)`, e4m3/e2m1 only),
then `standard_normal(rows_in_chunk * cols)`; the value is `x = f32(z * std)`
and the code is `x * 2^(127 - e)` rounded to the format (round to nearest
even). The default `lo = hi = 127 + ceil(log2(4 * std / fmax))` is the
checkpoint rule at a 4-sigma block max; with `std = 1/sqrt(K)` a deep GEMV
chain stays finite.

## Fast fills

The generator is the slow half of a big random fill (q2 about 5 MB/s, e4m3
about 50 MB/s). `"fast": true` generates one tile (`FAST_TILE_BYTES`, 64 KiB)
and fills the rest with rotated copies, 20-100x faster; `"fast": <int>` sets
the tile in output bytes (at least `FAST_MIN_TILE_BYTES`). What a rotation
moves is part of the format:

- `randn`/`randbytes` rotate whole elements, so every element is a real draw;
  the tile is the slow fill's prefix.
- a quantized fill rotates whole rows and whole scale groups inside its chunk.
  Both halves of a pair derive the tile and rotations from the format's params
  alone, so every group keeps its exact `(codes, scale)` pairing. A layout
  that does not split into whole-byte groups skips the group rotation on both
  halves.

`"fast": "mix"` on `randn`, `rand` or `randbytes` (`MIX_PATTERNS`) is a
different fill: three pools of real draws (lengths 2^20 - 3, 3 * 2^18 + 1 and
655373) combined at pseudo-random offsets that change every 32-64 Ki
elements, so the buffer has no period and N(0, std^2) stays exact. It runs at
memory speed in `kerneltools.seed_mix`, whose docstring is its format. Its
bf16 rounds half away from zero (`(f32 bits + 0x8000) >> 16`), while the full
draw rounds to nearest even.

On a recipe, an absent or `false` `fast` is the full draw. A KernelScope
plan's `randn`, `rand` or `randbytes` fill is different: it draws the mix
fill when `fast` is absent or `true`, and sends `"fast": "mix"` on the
recipe. Such a plan asks for the full draw with `fast = false`. A plan with
a `[task]` table keeps the recipe's meanings
([LAUNCH_PLAN.md](../../kernelscope/docs/LAUNCH_PLAN.md) §1.0, "A task plan
keeps fill rules 2").

`fast` is accepted only on the patterns with a random stream. A tile (`true`
or a size in bytes) is accepted on `FAST_PATTERNS` and `"mix"` on
`MIX_PATTERNS`, so `rand` takes `"mix"` and refuses a tile. Index and constant
fills refuse `fast` in words. It is part of the recipe, so the digest echo
covers it.

## Digests

Determinism across machines rests on numpy's `Generator` stream stability
(PCG64 and ziggurat), which is why a caller should send a digest and the
worker must compare: a drifted numpy is refused, never run. The digest
(`rsi_core.digest`) is `"<alg>:<hex>"` on the recipe key `digest`, alg
`sha256` or `blake3`; the old key `sha256` (bare hex) still works. `expand`
hashes once with the named algorithm; `pattern_echo` is the worker's echo
(`digest`, plus `sha256` when it is one). With no digest the echo is a
sha256. The worker lists the algorithms it checks in `server_status`
`capabilities.run_cubin_seed_digests`. `recipe_digest_of` hashes a recipe in
bounded memory, in several algorithms at once.

## Where the worker makes the bytes

A recipe's bytes are always `expand`'s bytes, and its echo is always the digest of that expansion;
only where the worker makes them differs. `_run_buffers._apply_output_seeds` tries these routes in
order for each `outputs[i].seed`, and a route that cannot serve a recipe exactly passes it on, so
the last route, the worker's CPU, takes whatever the others pass on.

| Route (profile `path`) | Recipes it serves | Where the bytes are made |
|---|---|---|
| word (`device_uniform`) | `zero`, `constant` and `bits` at 1 MiB or more, in a whole number of words | on the GPU, one `fill_` of the word each Run |
| period (`device_period`) | `seq` and `linspace` at 1 MiB or more, with a `wrap` period of at most 1 MiB that is shorter than the buffer | one period on the worker's CPU, once; the GPU copies it across the buffer each Run |
| offsets (`device_offsets`) | `offsets` at 1 MiB or more, a `total` below 2^63, on a little-endian worker | on the GPU in exact int64 arithmetic each Run; its hash, once per worker process, builds the whole expansion on the CPU |
| tile (`device_tile`) | `randn` and `randbytes` at 1 MiB or more with a tile of at most 1 MiB, on CUDA with Triton | one tile on the worker's CPU, once; the GPU writes its rotations each Run |
| device cache (`device_cache`) | a recipe or digest-pinned staged blob the dispatch writes twice | a GPU copy of its first write |
| mix on the GPU (`device_mix`) | a `randbytes` mix fill of 32 MiB or more that the byte cache does not keep, on the GPU whose self-check passed at KernelBox's start | one launch of a precompiled kernel (`kernelbox/seed_mix_fill.cu`, shipped as SASS with no PTX) each Run, over the CPU fill's pools and segment rows, uploaded each Run and freed at once; any failure takes `host_mix` |
| mix (`host_mix`) | the mix fill at 1 MiB or more, unless the byte cache below keeps it | the worker's CPU each Run (`kerneltools.seed_mix`, at memory speed), then one copy to the GPU |
| general | everything else | the worker's CPU (`expand`, which hashes as it goes) each Run, unless the process-wide byte cache (1 GiB, `KBOX_SEED_CACHE_BYTES`) holds a digest-checked copy |

For a big staged weight buffer, send the same `file` and `sha256` on each use in a batch.
The first write reads the owner's blob, checks its hash and pads the destination. A later
reset or item can copy that snapshot within this dispatch. The key includes the owner's
staged path, digest, destination type, shape and device. A kernel gets its own writable
copy each time. Shared paths, arbitrary filenames and artifacts still take their usual
paths. File bytes never enter the process-wide recipe cache.

Look for `device_cache` in the buffer's seed profile and the benchmark's check reinitialization.
The cache keeps buffers of at least 1 MiB under both its memory budget and the free-memory
limit. Set `KBOX_SEED_DEVICE_CACHE_BYTES=0` to measure the uncached route.

The word, period, offsets, tile and mix routes hash a recipe once per worker process
(`_seed_device._MEMO`, an LRU of 32 recipes) and check a carried digest there. The word, period,
offsets and tile routes stream the generator `expand` uses. The mix route hashes the very bytes it
regenerates and copies, on the Run that finds the memo cold; later Runs regenerate them with the
same generator, which is deterministic, and hash nothing.
The word, period, offsets and mix routes then read back the buffer's first and last elements and
refuse to run when they differ from the expansion's. The GPU mix route instead falls back to
`host_mix` and turns itself off for the server's process. Its kernel is loaded, and checked against
the CPU fill for a 16 MiB sample, once at KernelBox's start (`LocalGPU.prewarm`,
`_seed_device.prewarm_device_mix`) and never inside a Run; until that check passes, and for good
once it fails, every Run takes `host_mix`. Only a KernelBox server on a local GPU (`kbox mcp` with
the local backend, `kick_local_prewarm`) runs that start-up check, and only while
`KBOX_LOCAL_PREWARM` is on, as it is by default. A Modal container and a one-off evaluator never
run it, so there every `randbytes` mix fill takes `host_mix`, as before the route existed. On the
Run that finds the memo cold, the route reads the whole buffer back and hashes exactly those bytes
against the carried digest; when they differ, the CPU fill decides as `host_mix` does, and the
route turns off if the CPU's bytes match (`_seed_device._device_mix`). It copies the buffer back in
64 MiB chunks through one pinned host buffer, which the process's first such Run takes and keeps
until the process ends, because a pageable copy ran at about 1.8 GB/s and made the cold Run slower than
`host_mix`'s. A Run that finds that buffer in use, or a process that could not pin
it, copies through pageable memory, with the same bytes and checks. The Run's seed profile names
the way it took in `read_back` (`pinned` or `pageable`). A recipe that carries no digest has only
the start-up check behind its device bytes. The kernel is the generated `seed_mix_fill.fatbin`,
which `python -m kernelbox._fatbins` rebuilds with the pinned toolkit; never edit it by
hand.

The routes, that memo and the byte caches assume the generator (`seed_patterns` and `seed_mix`) is
fixed for the life of the worker process. `_seed_device` takes `seed_patterns.generator_token()`
when it loads: every value bound at module level in the two modules (their functions, classes,
tables and constants), with what each holds that could change in place: a function's code,
defaults, keyword defaults and closure contents (six levels deep), a container's items and an
array's bytes, with the dtype, shape and strides it reads them through. And the C mix fill: taking
a token never loads it (its load runs a self-check of some 70 ms), and `seed_mix` records the fill
the process's first load returns, so the token checks that the bound fill is still that one. The
load publishes the fill and its record in one assignment, under a lock the token reads them
under. Each process makes its own lock on its first use, under its pid with `dict.setdefault`, so
a forked child never waits on a lock its parent's thread held, and every thread of the child gets
the same lock, even two that an at-fork callback registered before seed_mix's starts at once. In
the child, a load half published answers "changed", and a load that published both but had not
yet marked itself tried counts as tried, so the child never binds a second fill. A tracer at
opcode granularity can still see the assignment's two stores apart and answer "changed" once,
during the process's one first load; that fails closed (a check made there sends that call's Runs
down the general path and spends the one warning) and writes no wrong byte. The tables that never
change at run time are read-only: mappings behind `MappingProxyType` and tuples, which the token
compares as objects, and arrays over immutable bytes. A check costs about 60 µs. Once the token no
longer holds, every route and cache declines, and each recipe takes the general path, which
expands it with the generator as it is now, hashes the bytes it writes and echoes that digest. This
lasts only while the generator differs from the one the process loaded: once the token holds again,
the routes and caches serve again. The first time it stops holding, the worker logs one warning
(logger `kernelbox._seed_device`), since its Runs are slower while it differs and their replies do
not say so.

A token watches only arrays of a plain built-in number type: bool, integer, float or complex, with
no fields, subarray shape, titles or metadata. Any other dtype can change in place (a structured
dtype's field names can be renamed under a dtype that still compares equal) or holds objects of
its own, so neither keeping it nor copying it could be trusted. Taking a token refuses such an
array with a ValueError that names where it is bound and its dtype; `_seed_device` then turns
every route and seed cache off for the process and logs why once, so no Run fails because of it.
Neither module binds such an array today.

What the token guards, and what it does not. It catches the generator changing the ways code
changes in a running process: a reload, a rebound or patched function or method, a swapped
`__code__`, a changed constant, default or table, and another C fill. Deliberate tampering with
private state inside the process that seeds is outside it: state more than six levels deep in a
closure, state behind a bound method or any other object that is neither a container, an array
nor a function (compared as itself), the dict under a read-only mapping, or the private records
the token reads. A plan cannot reach that state: a plan is data, and the kernels run in a
separate process. Python code that runs in the worker process can, such as the test file a person
hands KernelBox's iterate runtime, whose `run()` and `kernel_mode()` run in that process unless
the session is isolated (`kernelbox/_iter_runtime.py`). That code could as well patch hashlib or
the echo itself, so state it changes there is that person's own deliberate tampering, which is
outside the token. Code below the two modules (numpy, ctypes, the digests) is assumed fixed, and
the caches each module fills at run time (`_RUN_TIME_STATE`: seed_mix's pools and segments, the AWQ
siblings) are compared as objects, since their entries are bytes, or arrays over immutable bytes,
computed from a recipe alone. `seed_mix` hands each fill fresh views of its cached arrays, so a
caller that changes a view's dtype or shape changes no later fill.

A profile (`ncu_run`) writes `zero`, `constant` and `bits` with the word route too, and expands
every other recipe on the worker's CPU. Such a buffer's echo comes from the digest memo before
`run_cubin` writes it, so a generator changed in between refuses the profile rather than write
bytes the echo may not name. An `expected` given as a pattern is expanded on the worker's CPU each
Run, and hashed only when it carries a digest.
