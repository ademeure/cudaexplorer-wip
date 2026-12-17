# torchgraph test guide

The suite lives in `extra-tests/torchgraph/` at the repository root. It needs PyTorch, which the
repository's quick and extra CPU suites (`tests/unit.py`, `tests/extra.py`) do not install, so there
every file of it is left out of collection. Run it in an environment with the `torch` and `test`
extras, from the repository root:

```bash
uv venv /tmp/torchgraph-venv --python 3.12
uv pip install --python /tmp/torchgraph-venv torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /tmp/torchgraph-venv -e 'torchgraph[torch,test]' -e core \
  -e studio/kerneltools/python pytest-timeout
/tmp/torchgraph-venv/bin/python -m pytest -q extra-tests/torchgraph
```

With the CPU wheel, tests marked `gpu` or gated on `torch.cuda.is_available()` skip. To run the
KernelBox handoff tests too (rendered scripts, the reference registry, the remote items), add
kernelbox without its dependencies, which keeps your torch:
`uv pip install --python /tmp/torchgraph-venv --no-deps -e studio/kernelbox/python`.
Tests that need kernelbox skip without it.

The viewer tests (`test_viewer_*_ui.py`) drive the page in a headless Chromium through Playwright,
and skip when Playwright or its browser is missing.

Linux is the reference platform. On macOS the CPU suite runs, but treat CUDA and capture behaviour
seen there with care.

## Focused capture gates

Capture/install changes interact across output layout, mutations, SymInts,
variant dispatch, and cache metadata. Run the sibling regression files
together, not just a newly added test:

```bash
python -m pytest -q \
  extra-tests/torchgraph/test_capture_ir_regressions.py \
  extra-tests/torchgraph/test_capture_edges.py \
  extra-tests/torchgraph/test_capture_explain_regressions.py \
  extra-tests/torchgraph/test_auto_install.py \
  extra-tests/torchgraph/test_install.py \
  extra-tests/torchgraph/test_multi_step.py \
  extra-tests/torchgraph/test_standalone.py \
  extra-tests/torchgraph/test_buffer_mutation.py
```

Tests that touch `torch_graph.auto_install` must restore the `_config` object,
patched state, optimizer registries, and Dynamo state in teardown; the rules
are below. `extra-tests/torchgraph/conftest.py` also resets `_config` to its defaults around
every test, so a `configure()` key one test sets cannot reach the next test on
the same xdist worker.

## Rules for adding or editing tests

Each of these has caused a real silent failure.

1. **A fixture that touches `torch_graph.auto_install` snapshots and restores
   `ai._config` (the object) and the patched state.** `configure()` merges, so
   a teardown that re-patches leaks the test's config (for example
   `capture_optimizer=False`) into every later test in the session; that once
   shipped standalone scripts with no optimizer ATen. The model is the fixture
   in `extra-tests/torchgraph/test_capture_edges.py`. Also clear `_installed`,
   `_optimizer_captured` and `_registered_optimizers` and call
   `torch._dynamo.reset()` in both setup and teardown. The `conftest.py`
   backstop covers only the config object; the patched state, the registries
   and Dynamo stay the fixture's job.
2. **No fixture parameter defaults.** `def test_x(fixture=None)` silently
   skips the injection.
3. **No fixed-name `load_inline` modules.** torch's extension cache is keyed
   by module name, so under `pytest -n` two workers building one name import
   each other's binaries. Use content-hashed names, or a per-worker
   `TORCH_EXTENSIONS_DIR`.
4. **Budget compiles.** A cold `load_inline` compile takes 40-50 s. Prefer
   NVRTC-style harnesses (about 0.5 s a test) for new GPU checks.
5. **GPU gating** is `@pytest.mark.skipif(not torch.cuda.is_available(), ...)`.
   A capture-logic bug behind a GPU gate surfaces only on a GPU box, so when
   the logic is CPU-testable, write the CPU test too.
6. **Pin behaviour, not implementation text.** Source-text pins go stale and
   block refactors. If a doc or source pin is unavoidable, gate it behind
   `KBOX_TEST_DOC_PINS=1` like the kernelbox doc-pin suites.
7. **Wire-contract tests test resolution** (a round trip through the
   consumer), not serializer self-consistency: the idx/index drift survived
   four self-consistency tests.

`test_aten_op_coverage.py`'s
`_ACCELERATE_MM_SLACK = 1e-13` is Darwin-only (Linux stays exact): H5 replay
loses strides, `t(t(weight))` becomes a transposed view, and Apple
Accelerate's sgemm reassociates the K reduction (deterministic ~7e-15). Do not
widen it; a real capture bug still fails (signal ~1e-8).

## CUDA and compile-heavy tests

GPU tests skip when `torch.cuda.is_available()` is false. Batch GPU validation at a natural gate,
such as a release, rather than per change.

## What the suite covers

- managed capture, install, optimizer replay, mutation layout, and cache safety;
- multi-fragment export and explicit rejection of unsupported install paths;
- IR JSON, editor/visualizer/explain, H5 export, and kernelbox generation;
- registry projections and the aten variant audit;
- Triton capture/replacement;
- standalone and external-model paths when their optional prerequisites exist.

Known design limits, including unsupported multi-fragment install, belong in
the support matrix rather than being duplicated as test-count snapshots here.
Do not stamp literal suite counts into this file; use `pytest --collect-only`
when a live inventory is needed.
