# Your own Modal GPU: the server's side

A person on a personal-retention server, or an admin of any server, can run their GPU work on a
KernelBox they deployed in their own Modal workspace, instead of on the server's KernelBox. The
server never learns that KernelBox's address and holds nothing that could use the person's Modal
account: the person's browser tab calls their KernelBox, and the server hands the tab each KernelBox
call that tab's GPU ops make. This page describes the server's side as built. The wire contract with
the page, the design and the tab's side are in `docs/design/BYO_GPU.md`, and KernelBox's page routes
are in PAGE_LINK.md.

The rule the build keeps by construction is that a stamped op never reaches any KernelBox except
through the tab that asked for it, so it never runs on the server's GPU or on another person's.

## Where it is offered

On a person's own backend behind the personal front (`--retention personal`, `serve/people.py`),
every request is that one person's, so each person's ops, page workers and waiting calls live in
their own processes. Any other serve, a shared one or the personal front's root, offers it only to a
signed human admin (`KSCOPE_ADMINS`, where the self-host install lists its owner), so only admins'
stamped ops ever run in its page workers, and a page worker serves the person of its first op for
its whole life (`serve/own_gpu.py:PageRelay.serves`). `serve/own_gpu.py:relays` says whether a serve
offers it to the request's principal, and any other stamp is refused with 400
`page_gpu_unsupported`. The status then carries `serve_mode.own_gpu`
(`serve/own_gpu.py:status_block`) with the header name, the answer route, the stampable ops, `setup`
(whether `GET /api/kbox_link/cell` has a bundle to offer) and, on a serve pinned to one GPU type,
`pinned`.

## The stamp and the stream

The tab sends a GPU op as usual, plus `X-KScope-GPU-Job: <rid>` (16 random bytes in unpadded
base64url) and `Accept: application/x-ndjson`. The stampable ops are `serve/own_gpu.py:OPS`:
sassrun, project_run, bench_pair, profile, ktime, trace and sass_trace. sweep is not stampable,
because the page never sends it. The handler (`serve/handler.py:LiveHandler._gpu_stamped`)
refuses a malformed rid (`bad_gpu_job`), a serve that does not relay, an op outside the list
(`page_gpu_op`), a request without the stream (`page_gpu_needs_stream`), on a page-only serve an op or
key the page does not send (`serve/page_surface.py:public_refusal`, as for an unstamped request) and,
on a pinned serve, a GPU type that cannot load the serve's builds (`gpu_arch_not_built_here`), each as
plain JSON with a real status before any stream.

Otherwise the reply is a 200 NDJSON stream: `{"running": true}`, any number of `kbox_call` lines,
`{}` whenever nothing was written for 15 s, then `{"result": ..., "code": ..., "end_line": true}` and
`{"end": true}`. The dispatch (`serve/dispatch.py:DispatchMixin._dispatch_bound`) recognises the
stamp before the cpu-only refusal, so a cpu-only serve, or one with no KernelBox configured, still
runs a person's GPU work on their own GPU. A stamped op never turns into a pending run (its `wait_s`
is dropped), and it never collects an early run, whose GPU work was the server's.

## The page worker

A stamped op never runs in the serve process. It holds its kernel's `#page` lane
(`serve/lanes.py:_with_page_lane`) for its worker, and also the lanes an unstamped op of its kind
holds, so its writes stay ordered with the kernel's edits and runs. All of them are taken in
dispatch's one global order, so two requests cannot deadlock. Because `#page` is a side lane,
`serve/lanes.py:_lane_artifact` maps it back to its kernel, and the family stamp, a kernel delete,
a cancel, the idle reap and the worker cap all cover the page worker as any other.

The `#page` lane's worker is forked with one end of a socketpair as `KBOX_MCP_RELAY_FD`
(`serve/worker_pool.py:WorkerPoolMixin._ensure_worker`). It drops every KernelBox variable
(`serve/personal_backend.py:without_kernelbox`), and on a person's backend it also confines its
reads away from KernelBox's files, so it has no other path to any KernelBox. A root serve's page
worker is not read-confined: only its admins' ops run there, and they already run their other ops on
the server's KernelBox, whose token every other worker of that serve holds. Its calls still go only
through the relay, because the relay carries every KernelBox call of the process. rsi_core's relay
transport (`rsi_core/_mcp_relay.py:relay_call` and `relay_cancel`) then carries every KernelBox call of
that process over the socket, from helper threads too: calls, cancels and the in-flight journal's
records. A process the worker starts inherits the variable but not the socket, and reaches no
KernelBox at all. Under the relay, `kbox_client` skips the rule that the server's KernelBox be
storeless, keeps its answers in memory under `rsi_core.mcp.RELAY_URL` and writes none of them to
disk, and lists KernelBox's page tools (`kbox_client.RELAYED_TOOLS`), so a run submits and polls
rather than making one blocking call. Every relayed call waits at most 120 s, because Modal ends a
web request at 150 s. A stamped op also skips the form a private operation takes toward the
people's KernelBox (`serve/op_worker.py:run_op_here`), which it never reaches, and GPU
sharing at the server's KernelBox (`kernelbox/mcp/sched.py`) never sees it. An answer the worker
could not read (text that is not UTF-8, or one past the relay's frame limit) fails its own call with
`page_gpu_bad_answer`, and a relay that ever falls out of step with its serve fails every later call
by name and ends its worker after the op.

The serve's end of the socket is `serve/own_gpu.py:PageRelay`, one per page worker for its whole
life. It hands each call to the stamped op bound to that worker right now
(`serve/op_runner.py:OpRunnerMixin._run_op` binds it before the job is sent and unbinds it after),
and with no op bound it fails the call at once with `page_gpu_ended`. So a helper left over from one
op can reach only the same person's GPU, during their next stamped op on the same kernel.

## Calls and answers

`serve/own_gpu.py:PageJob` writes each call as a `kbox_call` line on its request's own stream, so a
call can reach only the request that made it, and waits a little less than the call's deadline for
the answer. The tab posts the answer to `POST /api/gpu_relay/answer` in parts, with `X-KScope-Call`
and `X-KScope-Part: <k>/<n>` headers and at most 4 MiB per part, because the personal front refuses
a body over 8 MiB. Each part takes one token of the person's request rate whatever its size
(`serve/person_rate.py`), and the tab sends a part the rate refused again after its Retry-After, at
most five times, so a large answer is not lost to the person's other tabs and agents. Once the
op's stream has closed nothing waits for the answer, so no part is sent again.
`serve/own_gpu.py:PageCalls.answer` checks the call id and the answering person
from the headers before it reads a body, keeps the parts in order until the last one, then parses
the text once and hands it to the waiting call. An answer is at most 96 MiB in all, an error answer
at most 64 KiB and a `submit_cubin_batch` answer at most 1 MiB. A second answer is
`already_answered`, an answer to another person's or an unknown call is `unknown_call`, and a call
that ended leaves a tombstone for a minute past its deadline, so a late answer is `call_ended` and
the tab cancels whatever that answer started.

## Endings

- A call with no answer in time ends with `page_gpu_no_answer`.
- While a call waits, the request's socket is peeked every second. Once the tab has gone, the call
  and every later call of that op end at once with `page_gpu_gone`, so a closed tab frees the op's
  lanes. Through the personal front this takes up to one heartbeat, because a proxy notices a closed
  client only on its next write.
- Just before the result line, the serve sends a `batch_cancel` call for every run the op submitted
  and never collected. Nobody waits for those answers.
- A relayed call is never made inside an item-store write (a head update or a write transaction,
  `items.write_block`), because the person's other tabs would wait for the store as long as the
  call waits for the page. Such a call is refused with `page_gpu_in_store_write`.

## Tests

`extra-tests/kernelscope/test_own_gpu_relay.py` drives real personal backends, a personal front's root and a shared
serve with admins with a fake tab that reads the stream and answers in parts. Fake KernelBoxes
listen on the server's `KBOX_MCP_URL` and on a named boundary, and every test checks that they
received no request at all while the tab saw every call.