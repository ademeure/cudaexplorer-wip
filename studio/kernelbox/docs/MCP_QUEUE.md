# The KernelBox MCP GPU queue

A KernelBox MCP server queues every GPU launch itself. Clients that need many launches, such as
a fuzz campaign checking thousands of patched kernels, send their work through the server rather
than running a raw CUDA process on the GPU box, so every launch takes its turn in one queue and
a timing-sensitive run is never disturbed by another client's launch. This page is the server
side of that contract: what a verdict call looks like, what quiet means, and the order in which
the queue hands out the GPU.

## Capabilities

`server_status.capabilities` advertises what the server supports, among them
`run_cubin_repeat`, `run_cubin_repeat_reference`, `run_cubin_repeat_digests`,
`run_cubin_repeat_restore_all`, `run_cubin_plan_globals`, `run_cubin_background_step`,
`whole_step_hint`, `short_lane_items`, `priority_hint`, `max_request_body_bytes`,
`max_plan_steps` and `max_run_cubin_items`. A client gates on these, adopts the server's limits
from them instead of hard-coding them, and then trusts only the echoes in the result.

## The verdict call

A verdict is one `run_cubin_batch` call with `"session": true`, which puts every item with the
same buffer layout and input bytes into one worker session (the result's `group` says so). Put
one item per (kernel, build), and put the seeds inside one item as several inputs, outputs and
plan steps, because items with different input bytes cannot share a session. The original
build repeats itself to check its own determinism, and the patched build names it as its
reference.

The `repeat` contract (runs, judged outputs, the reference item, tolerance, per-run restore of
every output, module-global reads and the background noise step) is documented in the MCP help
topic `kbox_help('repeat')`, which ships in `python/kernelbox/mcp/help/repeat.md`. The rules a
client must hold to are these:

- **A result that does not say what ran is an error, never a verdict.** `result.repeat.runs`
  must equal the request. A result with no `repeat` key, or with another `runs`, comes from a
  server that did not run the repeat, and the client must refuse it.
- Check the judged indexes and the reference item against the request even when the worker
  withholds timings, because a reference to the wrong item can turn the comparison into a
  self-comparison.
- An unknown item key at the MCP boundary and an unknown payload key in the evaluator are errors,
  never ignored.
- A request above `max_request_body_bytes` gets an HTTP 413 that the `mcp` client library does
  not surface, so the call waits for its whole read timeout. Clients must split calls to stay
  under the advertised cap and refuse an item that is too big on its own.
- `gpu_task_timeout_s` above the larger of the server's task and submission timeouts
  (`server_status` `config.gpu_task_timeout_s` and `config.submission_timeout_s`) is refused, and
  above the task timeout it is admin-only. Leave it out and size a call to finish inside the
  default.
- Prefer `run_cubin_batch`, even with one item, over the single `run_cubin` tool.

A client must never retry a call that timed out, because the launch series may still be running
and a second send would launch it twice and move the module globals the verdict depends on. A
refusal that proves nothing ran (a rate limit, a per-agent cap, a connection never made) is safe
to retry. When a connection drops, the client can compare `server_status.started_at` to learn
whether the server restarted, which drops every call in flight.

## Quiet mode

A server started with `--gpu-concurrency 1` runs one GPU dispatch at a time, so a
timing-sensitive batch is quiet with respect to every other MCP client by construction. Other
GPU tenants outside this queue are not covered. NCU attribution (`profile_cubin`) needs no lock,
because NCU serialises and replays the kernel itself and its counters are per launch.

Quiet means one dispatch at a time, not one batch at a time. The items of a background batch can
have another caller's run between them (the queue policy below). An item that needs a warm L2 or
other state from the item before it must set that state up in its own plan (`warm_steps`). A
`repeat.reference` pair always runs in one call.

## Queue policy

With `KBOX_MCP_PRIORITY_SCHED=1`, a free slot goes in this order to:

1. **A human run**, from a `human`-class token such as the one a KernelScope UI server uses. A
   background batch hands the slot over at its next item boundary, or kills the item in flight
   ([KBOX_PREEMPTION.md](KBOX_PREEMPTION.md)).
2. **A declared whole step**: a `run_cubin`, `run_cubin_batch` or `submit_cubin_batch` sent with
   `whole_step: true` and at most `KBOX_MCP_SCHED_SHORT_ITEMS` items (default 8, and 0 turns the
   lane off). A running bulk background batch yields to it at its next item boundary, without
   killing anything. An undeclared call of any size is bulk. Declared runs of different clients
   take round-robin turns, FIFO within one client.
3. **A batch that yielded** goes back in ahead of every fresh batch, so a yield costs it only the
   interruption. Its results still come back together, in order, in one reply.
4. **Other background work**, round-robin between clients and FIFO within one. A client is a
   token's agent id or, for a token with `"subclients": true`, the `X-Kbox-Client` sub-client
   inside it ([MCP_AUTH.md](../MCP_AUTH.md)). `rsi_core.mcp` sends one id per agent session, so
   two agents on one token alternate instead of queueing in arrival order. Turns go token by
   token, then session by session inside a token, so a token's sessions together get one turn
   against another token. Inside a token with `"fair": true` the sessions take weighted turns
   instead, and a background hint orders only that session's own jobs.

Bulk work cannot starve: once queued bulk work has gone `KBOX_MCP_SCHED_SHORT_STARVE_S` (default
5 s) without the slot, it goes before further short runs. A background call is one sent with
`priority="background"` (what `kbox run` sends, and what `KBOX_MCP_PRIORITY=background` makes a
client send) or one on an `llm`-class token.

**Who declares `whole_step`.** A caller sets it only when this call's results are by themselves
enough for it to resume its work: one run, one A/B, one ktime capture. It never splits a larger
step into several declared calls, and a step with many arms is one undeclared batch. The item
count alone cannot tell one step from a slice of a bigger one, so the server trusts the
declaration and caps it at the item limit. `kbox run` and `kbox sass ab --remote` declare it (for
the A/B, both its gate call and its timing call), and `--no-whole-step` turns that off, which a
shell loop over either command should pass. The KernelScope client declares it for a ktime
capture and a sass-trace, and `KBOX_MCP_WHOLE_STEP=0` turns that off.

**Why the short lane exists.** Agents that share one token look like one client to step 4, and
even with sub-clients, round-robin alone does not put a one-item run ahead of another client's
bulk batch. On a busy self-hosted server, one- and two-item runs that found the GPU busy waited
tens of seconds behind whole campaign batches. Replaying the same traffic with the short lane cut
their median wait to about a tenth of a second, while bulk batches finished only about as much
later as the short runs' own GPU time. Cutting every batch at every item instead would have
delayed bulk batches by minutes.

A batch is cut only where no later item's `repeat.reference` reaches back across the cut. A batch
whose items all name item 0 is one chunk, so a short run still goes before every queued batch
but waits out the one in flight.

## Watching the queue

The `gpu_queue` tool shows the line. A row's `yields` counts its hand-overs, and the server log
names each one ("... yielded the GPU slot to a short background run ..."). A row from a
sub-client names its `client`, and `mine` is true on your own sub-client's rows only (a call
without the header sees its whole token as `mine`).

The rate limit (`KBOX_MCP_RPM`, 30 GPU requests a minute by default) is per client too. Each
sub-client has its own bucket, and all of a `subclients` token's requests together also draw on a
token-wide bucket of ten times that, so one host's agents do not refuse each other and cannot
flood the server either.
