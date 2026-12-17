# Launch a kernel with a plan

A KernelScope launch plan binds a function's arguments to buffers and scalars,
sets its grid and block sizes, and says which results to compare. Save the plan
once and reuse it across edits.

## Preview a launch without a GPU

Use [Everything on Modal](modal.md#first-install) or a [Linux studio](local.md#use-the-local-cli-and-mcp-server).
For Linux, add `--config "$CX_CONFIG"` immediately after `cx.py` in the CPU examples.
The following commands compile for an L4 and run on the CPU.

```sh
uv run cx.py --studio call kernel_new '{"name":"plan_lesson","template":"starter_scoreboards","gpu_type":"L4"}'
uv run cx.py --studio call plan '{"name":"plan_lesson","function":"weighted_sum","format":"toml"}'
uv run cx.py --studio call plan_eval '{"name":"plan_lesson","function":"weighted_sum","shape":"tail"}'
uv run cx.py --studio call launch_preview '{"name":"plan_lesson","function":"weighted_sum","shape":"tail"}'
```

`kernel_new` saves the [CUDA source](../studio/kernelscope/demos/starting/scoreboards/scoreboards.cu)
and the [complete TOML plan](../studio/kernelscope/demos/starting/scoreboards/weighted_sum.toml).
If the name is taken, use `free_name` throughout. Open the new kernel in the
browser to follow along. The `source` field of `plan` shows the saved text.

| Plan key | What it does here |
| --- | --- |
| `[dims]` | `N` counts elements and `T` sets threads per block. |
| `grid`, `block`, `smem` | Launch `(N + T - 1) // T` blocks of `T` threads with zero bytes of dynamic shared memory. |
| `[args]` | Seed `a` and `b`, zero `scaled` and `out`, and pass `scale = 0.75` and `n = "N"`. Buffer sizes count elements. |
| `readback` | Return up to 1,024 elements per output. |
| `atol`, `rtol` | Set absolute and relative error tolerances to zero for this comparison. |

For the default `tail` shape, look for `resolved.dims` of `N = 515` and `T = 128`.
The preview reports `launch.grid` of `[5, 1, 1]` and `nthreads` of 640. Only
three threads in the last block pass the kernel's bounds check.

## Change the workload

Replace `tail` in **both** `plan_eval` and `launch_preview` above. If a preview
reports `plan_pending` with an empty grid, evaluate that shape first.

| Shape | Where it comes from | Blocks | Threads per block | Elements returned per output |
| --- | --- | ---: | ---: | ---: |
| `tail` | `[shapes.tail]` | 5 | 128 | 515 |
| `stream` | `[shapes.stream]` | 8,192 | 128 | 1,024 |
| `T64` | `[sweep]` | 9 | 64 | 515 |

To try your own dimensions, save a second plan. This merges two TOML overrides
into a copy of the main plan. Check `resolved.dims` for 257 elements and 64
threads per block. A direct `dims` override on a launch would leave the saved
buffer sizes unchanged, so KernelScope refuses it.

```sh
uv run cx.py --studio call plan '{"name":"plan_lesson","function":"weighted_sum","plan_name":"tiny","copy_from":"weighted_sum","source":"[dims]\nT=64\n[shapes.tail]\nN=257\n"}'
uv run cx.py --studio call plan_eval '{"name":"plan_lesson","function":"weighted_sum","plan_name":"tiny"}'
```

## Compare on an L4

**This command requests a GPU on Modal.** It uses the main plan and compares
the first inline SASS edit with the CUDA `else` branch. Check that
`inline_sass_patch.patch_id` from the fresh build is 1.

```sh
uv run cx.py --studio --boundary modal --gpu-type L4 call run '{"name":"plan_lesson","function":"weighted_sum","patch_id":1,"compare":true,"ref":"stated","wait_s":30}'
```

Inspect `verdict.pass` and `outcome.note`. For the live MCP schema, valid
keys and input patterns, ask the running studio.

```sh
uv run cx.py --studio describe plan
uv run cx.py --studio call help '{"topic":"plan_keys"}'
uv run cx.py --studio call help '{"topic":"fills"}'
```
