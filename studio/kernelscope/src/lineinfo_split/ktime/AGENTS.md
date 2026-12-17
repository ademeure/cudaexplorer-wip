# ktime

## What it is

ktime rebuilds a kernel into shard cubins with clock stamps, runs the base and every shard in one KernelBox
dispatch, and reports where each warp waited, for how long and on which producer. The code is in three
places, so grep all three: `driver/` plans and builds with no GPU and `runner.py` runs, `../ktime_*.py` read a
stored capture, and `../serve/ktime_*.py` are the ops. Comments in the code cite the design decisions of
[KTIME_PLAN.md](../../../../../docs/KTIME_PLAN.md) by D-number (D23 and so on).

## Commands

Run these from the repository root.

- **Plan with no GPU.** `kernelscope ktime <src.cu|cubin> --plan-file k.toml --plan-only`.
- **Test your area.** `make extra-tests ARGS="extra-tests/kernelscope/test_ktime_<area>.py"`. The shipped
  ktime tests are `test_ktime_clock_room.py`, `test_ktime_mode_pick.py` and `test_ktime_outputs_trim.py`.

## Rules

- **Keep the user's instructions.** Our inserted rows take their control words from `sass_sched`, plus any
  wait that `waits.py` moves onto them. A user's row changes only as `verify.py:_check_ctrl` allows, or by a
  reuse clear that `verify.py:_check_reuse_clear` checks.
- **Change a row's own word, never its text.** Do not rebuild a row from nvdisasm text, which does not print
  every bit.
- **Never loosen the output gate.** A capture whose instrumented output differs from the base run's beyond the
  plan's `tol` is refused (`output_gate.py:numeric_gate`). The one exception is an output on which the base
  kernel's own two launches already differ beyond its `tol` (a clock or latency sample). It is not compared,
  and the run names it in `base_run.outputs_unchecked` with the measured spread, never as verified.
- **The default capture touches no memory** until the exit epilogue (`detailed` with `loops: "last"`), except
  on a kernel with mbarrier waits, where a serve request that leaves the choice open stamps those waits alone
  in a shared-memory ring (D23).
- **Give every warning a stable code** in `warning_codes.py`, or readers see it as `other`.
- **A new build knob** is a request field if it can be. Otherwise list an env switch that changes the built
  bytes in `memo.py:BUILD_ENV`, one that does not in `memo.py:NOT_BUILD_ENV` with its reason, and a module
  flag in `memo.py:_module_switches`. A knob left out of the memo key serves stale cubins.

## Docs

- [KTIME_PLAN.md](../../../../../docs/KTIME_PLAN.md): the design contract, with each decision under the
  D-number the code cites.
- [AGENT_REFERENCE.md](../../../docs/AGENT_REFERENCE.md) "ktime guide": the pipeline, capture modes, entry
  points, the task router, pitfalls, caches and the module map.
- [HEADLESS.md](../../../docs/HEADLESS.md): reading and querying a capture.
- [HANG_DEBUGGING.md](../../../docs/HANG_DEBUGGING.md): hang captures.
