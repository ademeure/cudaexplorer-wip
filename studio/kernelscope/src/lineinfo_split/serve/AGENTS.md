# KernelScope serve

## What it is

The backend behind `kernelscope serve`. `op_table.py:_OPERATIONS` is the one list of ops, and the `/api`
routes, the `/mcp` tools and `GET /api/ops` all come from it. `dispatch.py:DispatchMixin.dispatch` runs an op
in the serve process or on its artifact's lane, which is a warm worker subprocess. Start-up code lives in
`startup.py`.

## Commands

Run these from the repository root.

- **An op or key change.** `make test`, which includes `extra-tests/core/test_mcp_tool_surface.py`, the
  check of the tool list that agents see.
- **A local serve change.** `make extra-tests ARGS="extra-tests/security/test_local_serve.py"`.
- **A serve that runs only hermetic ops.** `kernelscope serve --port 0 --no-allow-run`. Port 8321 is the
  default serve, so keep experiments off it.

## Rules

- **Add an op** as a row in `op_table.py`, a handler in its `*_ops.py`, and a `*_KEYS` set with its schema in
  `op_schemas_measure.py` or `op_schemas_manage.py`. HTTP and MCP share the one dispatch.
- **Identity comes from the transport** (`principal.py`), never from the request body.
- **Warm workers keep globals** from one op to the next, so give a new module-level global the per-op reset
  that `op_worker.py` gives stages and the boundary.
- **The main process must stay cheap.** `serve`, `remote` and `named` ops and `serve_read` requests run there,
  hold the GIL and cannot be cancelled. So read rows through narrow readers (`versions.catalog_versions`), and
  read a version's source or proof with `versions.resolve_snapshot(need="source")` or `need="proof"`.
- **A write of the working copy** checks the `expect` it names with `checkout_ops.py:expect_guard`, under the
  kernel's write lock, so a state that moved is refused with 409 and nothing is written.
- **Before you call a difference between the UI and an agent a bug**, check `mcp_binding.py:MCP_DEFAULTS`.

## Docs

- [AGENT_REFERENCE.md](../../../docs/AGENT_REFERENCE.md) "serve guide": how it works, entry points, the task
  router, pitfalls, the data and work dirs, knobs and the module map.
- [CONCURRENCY.md](../../../docs/CONCURRENCY.md): lanes, workers and cancel. Read it before you change them.
- [LAUNCH_PLAN.md](../../../docs/LAUNCH_PLAN.md): the plan file contract.
  [RUN_CAPS.md](../../../docs/RUN_CAPS.md): run limits.
- [EXPERIMENT_TREE.md](../../../docs/EXPERIMENT_TREE.md): history and versions.
