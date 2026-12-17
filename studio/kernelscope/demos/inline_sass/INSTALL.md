# Install the demos into a running serve

The demo sources ship in this folder, but a serve's kernel list starts without them. Install them with the
installer, run from the repository root:

```bash
python3 studio/kernelscope/scripts/install_demos.py --arch sm_120a
```

Pass the architecture of your GPU: an RTX 5090 uses `sm_120a` and a B300 uses `sm_103a`. The installer talks
to `http://127.0.0.1:8321` by default (`--base` overrides it) and signs in with the local agent token, so it
works against your own serve with no further setup. It rebuilds demos that are already installed, and their
saved version history remains. It exits nonzero with the names of any demo that failed to install. Every build
already builds and pins its demo's reference, so the installer's `--refs` flag, which asks for the references
of demo1, demo7 and demo14 once more, adds nothing.

For each demo the installer makes the same two calls that the web editor makes:

1. `POST /api/recompile` with `{"name": "<demo>", "source": "<file text>", "arch": "<arch>", "need_ptx": false}`
   builds the artifact and stages the inline-SASS manifests.
2. `POST /api/inline_sass` with `{"name": "<demo>", "expect": <the recompile reply's working>}` patches the
   marker loops with the blocks' SASS. The installer skips this call for a file without a `__sass__` block,
   which is `demo17_trace_diff` and `demo18_clk`.

The demo then appears in the serve's kernel list (`#kernel=<demo>`), already patched. A patch reply lists one
instance per patched copy of a block, so the count is the number of blocks in the file times the copies the
compiler made of each.

| Demo | Instances | Why |
|---|---|---|
| `demo1_alias` | 1 | one block |
| `demo2_desc_auto` | 1 | one block |
| `demo3_vregs` | 1 | one block |
| `demo4_unroll` | 4 | one block, unrolled four times |
| `demo5_multiblock` | 2 | two blocks |
| `demo6_kitchen_sink` | 2 | two blocks |
| `demo7_else` | 2 | two blocks |
| `demo8_branch` | 6 | three blocks, and the third is unrolled four times |
| `demo9_release` | 1 | one block |
| `demo10_pred` | 1 | one block |
| `demo11_width` | 2 | two blocks |
| `demo12_desc_zero` | 1 | one block |
| `demo13_sched` | 2 | two blocks |
| `demo14_fast_div` | 1 | one block |
| `demo15_conservative` | 2 | two blocks |
| `demo16_trace` | 2 | two blocks, and block 1 is wrong on purpose so that you can trace it |

The build is idempotent. Posting the same source again lands the same artifact, and the patch replaces the
previous one.

`demo15_conservative` asks for `sched(conservative)`. The scheduling mode is a choice for the whole build, so
every block in one file must ask for the same mode. Separate files are independent, and the installer builds
each file on its own.

A new release does not reinstall the demos. The serve notices when an installed demo's source differs from
the file in this checkout and says so on the kernel, and rerunning the installer brings every demo up to date.

## Tracing a block (demo16)

`demo16_trace` has a block that does not do what its `else` clause says. To see which value it got wrong,
press `trace` in the UI, or send the serve's `trace` op (`POST /api/trace`, or the MCP tool of the same
name) this body:

```json
{"name": "demo16_trace", "scope": "block", "blocks": [1]}
```

`"blocks": [1]` traces one block. Tracing both blocks at once needs more probe code than the scheduler can
place around this patch, and the reply says so. The guide is [INLINE_SASS.md](../../docs/INLINE_SASS.md).

## The `else` reference demos (demo1, demo7, demo14)

Every `__sass__` block in these demos carries an `else` body, so the demo states a reference: the file with
each block replaced by its `else`, built when a compare asks for it. No further call is needed. With nothing
pinned, the ref panel's `Compare vs ref` builds that reference and compares the patched SASS against the
semantics of the `else` bodies, and `Pin source's ref` pins it.
