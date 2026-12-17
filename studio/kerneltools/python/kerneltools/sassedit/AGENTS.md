# kerneltools.sassedit: agent guide

## What it is

The SASS editor. It reads a cubin's SASS with its control bits, edits, reschedules or resizes it, and writes a
patched cubin through `cuda-edit` that the nvdisasm oracle accepts and `sass_sched` vouches for.
`kbox sass <verb>` runs it (`cli.py:command_line`), the MCP `sass_*` tools call `service.py`, and KernelScope
calls `api.py` in process.

## Commands

- **Test.** `make extra-tests ARGS="extra-tests/kerneltools extra-tests/kernelbox"` at the root, and
  `make test`.

## Rules

- **Control words.** Fill or check them only through `sched.py`. A filled row refuses without the scheduler's
  bundle, and a pinned word refuses on a hazard or a gate that cannot run unless `--allow-hazard` is given.
- **Output bytes.** Write a verb's output cubin only through `verdict.write_cubin`, which judges it first, and
  write nothing on a refusal.
- **Verified means a `verified` verdict record**, and nothing else. A below-contract schedule comes only
  through an `unsafe_grant`, is labelled `below_contract` and is never verified. Negative facts are
  append-only.
- **Suspended arches.** On an arch in `rsi_core.edit_suspension.SUSPENDED_EDIT_ARCHS` (today `sm_75`), a
  changed control field or row count refuses before any write, even with `--allow-hazard`.
- **Session state.** Keep caches on `session.Session`, never at module level, so threads never share a
  schema. Export cross-unit names only from `api.py`.
- **Never set `SASS_SCHED_QUIET` here**, because the verifier identity reads it and verdicts would split
  from a serve's.
- **A running serve goes stale.** A serve or pool worker that is older than your edit here writes no verified
  records until it restarts, so restart your own before you read its verdicts.

## Docs

- [AGENT_REFERENCE.md](../../../docs/AGENT_REFERENCE.md#the-sassedit-guide): entry points, a task router,
  invariants, pitfalls, env and the module map.
- [SASS_EDITING.md](../../../../kernelbox/docs/SASS_EDITING.md): verbs, gates, refusals and remote A/B (jump
  by heading).
