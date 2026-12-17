# KernelScope developer scripts

These are the tools for working on KernelScope itself. Each script's docstring says how to run it and what it
needs. Run them from `studio/kernelscope` unless the docstring says otherwise.

## Generators of shipped files

Each one writes a file that the release ships, so run it after changing its inputs and commit both.

| Script | Writes | Needs |
| --- | --- | --- |
| `gen_theme.py` | `webui/theme.css` and `webui/theme_tokens.js`, from the colour table in the script | Python |
| `gen_plan_keys.py` | `src/lineinfo_split/plan_keys.json`, from `webui/planhelp.js` and `webui/planref.html`. `--check` fails when the file is stale | node |
| `gen_macro_gap.py` | `src/lineinfo_split/macro_gap.json`, the macros NVRTC lacks and nvcc has, which decides when a build goes to nvcc | nvcc 13.5 and NVRTC |
| `gen_result_gpu.py` | `webui/resultgpu.js`, from the GPU catalog | Python |

## Speed and load

| Script | What it measures |
| --- | --- |
| `bench_edit_to_result.py` | edit to painted result in a real page, driven as a person drives it (headless Chromium) |
| `bench_compile_visible.py` | edit to visible SASS in a real page |
| `bench_runtime_loop.py` | CPU timings of the build loop, with warm and cold nvdisasm caches |
| `op_costs.py`, `page_costs.py` | each operation's and page's wait, CPU time and memory on a scratch serve (Linux cgroups) |
| `serve_page_replay.py` | page loads against a serve |
| `serve_watch.py` | samples a live serve's queues and slots |
| `serve_mix.py`, `serve_mix.json` | replays a recorded mix of agents' and a person's operations against a serve with fake GPU work, to measure scheduling |
| `calllog_report.py` | summarises a serve's call log: calls per operation with p50 and p95 times, refusals and clients |

The page tools need `pip install playwright` and `playwright install chromium`.

## Web UI checks

- `check_webui_contracts.mjs` checks the webui's JavaScript with no dependencies: syntax, script-order collisions,
  calls across files' namespaces and JSDoc arity. Run `node --experimental-vm-modules scripts/check_webui_contracts.mjs`.
- `check_waits.py` checks that every "…" the UI shows is a real wait.
- `shot.py` starts a scratch serve over the real webui and screenshots a page.
- `pair_demo.py` plays the agent's side of the pair-folder protocol, so you can watch the loop work.

## The splitter's guarantee on real code

The splitter must leave a kernel's SASS byte-identical. These check it on public code, and need network access and
the CUDA toolkit.

- `validate_real_kernels.sh` fetches eleven llm.c `dev/cuda` files and checks every kernel.
- `validate_corpus2.sh` fetches flash-attention-minimal, cooperative-groups samples and cub examples at pinned
  commits and checks them.
- `ci_verify.py` and `ci_expect_llmc.txt` are the llm.c identity gate that
  `extra-tests/kernelscope/test_ci_verify_llmc.py` runs, with every known divergence named.
- `splitq.py` measures split quality: whether each split line owns SASS a reader would point at.
- `cutlass_split_experiment.py` splits inside CUTLASS itself and checks that the SASS still matches.
- `helper_split_probe.py` measures how far the splitter reaches into inlined helpers.
- `junction_census.py`, `junction_census_plugin.py` and `junction_cost.py` take a census of inline SASS junctions
  with goldens and measure the CPU cost of each junction model call. They run the inline SASS marker-elision test
  of the KernelScope test suite.

## Tutorials and demos

- `record_tutorial.py` writes a tutorial's recorded GPU bundle from a serve where it was built and run.
- `tutorial_tour_serves.sh` starts GPU-free serves of each architecture's tutorial build, to walk the tours in a
  browser.
- `tutorial_state_fixture.py` makes a small test state from a real store, for upgrade tests.
- `tutorial_shipped.py` lists every tutorial version ever committed.
- `install_demos.py` builds a folder of demo kernels into a running serve. The example installers import its
  `post`.

## Health

`smoke_check.py` is a read-only PASS/FAIL walk of a running studio: the ISA Viewer, the serve, a patch stack, the
execution boundary, the textedit dump and the vsass import. See [docs/SMOKE_CHECK.md](../docs/SMOKE_CHECK.md).
