# Debugging a faulting kernel: compute-sanitizer in CUDA Explorer

An illegal address looks like this:

```
REFUSED_RUN RuntimeError: Kernel execution failed in worker (status=1):
CUDA_ERROR_ILLEGAL_ADDRESS (700)
```

It says the kernel faulted. It does not say what the kernel touched.
compute-sanitizer says that: which access, in which thread, at which
byte offset into the kernel. CUDA Explorer holds the same cubin, so it
turns that offset into one SASS instruction and one source line.

## Use it

In the UI: run the kernel. When it fails with a fault, the Logs tab
shows **debug the fault ▸**. Press it. The same launch runs again with
the tool on, and the report replaces the bare error. The tool runs one
side at a time, so a compare's fault reruns your kernel alone, on the
same input set, and the page warns that the compare is off. To debug the
reference, use **Open the reference** on the reference chip.

Over HTTP or MCP: add `sanitize` to the run.

```
POST /api/sassrun {"name": "mykernel", "function": "add", "sanitize": true}
```

`true` means `memcheck`. Name another tool to change what it looks for:

| tool | finds |
|---|---|
| `memcheck` (default) | out-of-bounds and misaligned accesses; not small overruns (see "what a clean report cannot see") |
| `racecheck` | shared-memory data races |
| `synccheck` | illegal barrier and warp-sync use |
| `initcheck` | reads of global memory nothing wrote. In KernelBox runs that means memory the kernel mallocs itself: plan buffers are written before the launch, and shared memory is not checked |

```
POST /api/sassrun {"name": "mykernel", "function": "add",
                   "sanitize": {"tool": "racecheck"}}
```

The MCP `run` tool takes the same key.

## What comes back

The response carries a `sanitizer` block. It rides the FAILING response
too — that is the point. You ask for the tool because the run failed, so
the failing result is where the answer has to be.

When the tool found the cause, the failing reply leads with it
(`run.lead_with_sanitizer`): `stage: "sanitizer"`, `code:
"sanitizer_found"`, `error` is the finding, and the worker's own words
(`CUDA_ERROR_...`, the context teardown) move to `worker_error`. A failure
the tool did not explain keeps `code: "REFUSED_RUN"`.

```json
{"ok": false, "stage": "sanitizer", "code": "sanitizer_found",
 "error": "memcheck found the cause: Invalid __global__ write of size 4
           bytes at STG.E [R4.64], R7 (demo.cu:12)",
 "worker_error": "... CUDA_ERROR_ILLEGAL_ADDRESS (700) ...",
 "sanitizer_headline": "Invalid __global__ write of size 4 bytes at
                        STG.E [R4.64], R7 (demo.cu:12)",
 "sanitizer": {
   "sanitizer_tool": "memcheck",
   "status": "errors",
   "error_count": 1,
   "faults": [{
     "kind": "Invalid __global__ write of size 4 bytes",
     "access": "write", "space": "global", "size_bytes": 4,
     "function": "add_kernel(float *, int)",
     "pc_offset": 112,
     "thread": [33, 0, 0], "block": [0, 0, 0],
     "address": "0x7f2c00000084",
     "detail": "and is 4 bytes after the nearest allocation ...",
     "sass": {
       "addr": 112, "text": "STG.E [R4.64], R7",
       "file": "demo.cu", "line": 12,
       "context": [ ... a few instructions either side ... ]}}],
   "raw_tail": "========= ERROR SUMMARY: 1 error"}}
```

`pc_offset` is the byte offset of the faulting instruction inside the
kernel. `sass` is what this server made of it: the instruction at that
address in the executed cubin, its source line, and a small window of
context with the faulting row marked.

### status

| status | meaning |
|---|---|
| `errors` | the tool reported faults; read `faults` |
| `clean` | the tool ran and found nothing. Read its `note`: memcheck and initcheck miss some faults. On a failed run, whatever faulted is not something this tool sees — try another one |
| `truncated` | the tool wrote output but never its summary: it was killed first. **Absence of a fault here is not evidence** |
| `no_output` | the tool produced no log at all |
| `unavailable` | compute-sanitizer is not installed on the GPU worker. **The kernel ran unsanitized** |
| `unsupported` | this kernelbox MCP server ignored the request. **The kernel ran unsanitized** |
| `not_run` | nothing was dispatched — the refusal beside this block says why |

A parsed fault always outranks a `0` summary: a record in the log and
"0 errors" cannot both be true, and calling that run clean is the one
answer that would hide a real fault. Summaries are **summed** across the
per-process logs, so a worker that respawned cannot report its clean
first process over its faulting second one.

The last two matter. "No faults found" and "the tool never ran" must
never look the same, so an absent report becomes an explicit
`unsupported` block instead of silence. `server_status.capabilities
.run_cubin_sanitizer` says whether the server honours the key; redeploy
the kernelbox MCP app if it does not.

### what a clean report cannot see

A clean `memcheck` or `initcheck` report carries a `note` that names what the
tool could not see. "No errors" is not a proof.

* **memcheck, global memory.** KernelBox packs a run's buffers into shared
  arena allocations. A read or write a little past one buffer lands in the
  next buffer or in padding, which memcheck sees as valid.
* **memcheck, shared memory.** memcheck checks a shared access against the
  block's whole shared window (static plus dynamic), not against one array.
  An access a few bytes past a shared array lands in the next array or in
  unused space, and passes.
* **initcheck.** It checks global memory only, not shared memory. KernelBox
  writes every plan buffer before the launch, so a plan buffer never reads as
  uninitialized, even where the kernel reads bytes it never wrote. In
  practice it flags only reads of memory the kernel allocates with `malloc`.

To catch these, use a guard pad (a longer buffer whose tail holds a known
value) or check the output values. `kbox_help('sanitizer')` has the details.

### which function the offset belongs to

**The name the tool reported wins, not the kernel you launched.**
compute-sanitizer reports an offset relative to the function that
*contains* the fault, and that is not always the kernel: a `__device__`
helper the compiler did not inline is its own function with its own
addresses, starting at 0 like every other. Looking that offset up in the
launched kernel finds a real instruction — the wrong one. The launched
symbol is the fallback, for when the tool named something this cubin
does not hold.

A race carries two locations. The first is the record's `pc_offset` /
`function` / `source`; any others are appended to `also_at` rather than
overwriting it.

### when a fault has no `sass`

The report keeps the fault and adds `sass_note` saying why:

* the cubin could not be disassembled;
* the tool's name matches several functions in this cubin (overloads);
* **the offset is past the end of the chosen function** — that means the
  fault is in another function and this cubin does not say which, so
  nothing is shown rather than a plausible wrong instruction.

Nothing is invented and nothing is lost. When the offset falls *between*
two instruction addresses, the nearest preceding row is used and
`sass_approx: true` is set.

## Cost

Instrumented kernels run 10 to 100 times slower. So:

* the per-launch watchdog rises to at least 30 s (the request asks for
  40 s; the worker enforces its own 30 s floor);
* the item never shares a GPU session with another, and never checks out
  a pooled worker — the wrap is per worker PROCESS, and a pooled worker
  was spawned plain;
* teardown waits up to 20 s instead of 3 s: the daemon exits first and
  the TOOL then writes its ERROR SUMMARY, so a short wait would cut off
  the report the run was asked for;
* the whole dispatch still has to finish inside the server's
  `gpu_task_timeout_s` (120 s by default, and the client cannot raise
  it). The three budgets are sized to compose:

      30 s  worker start, under the tool
    + 40 s  the launch itself
    + 20 s  teardown, while the tool writes its summary
    ------
      90 s  worst case for ONE sanitized item

**A sanitized compare is refused.** Two of those do not fit one
dispatch, and a timeout with no report is exactly what this feature
exists to prevent. Run the side you want to debug alone — the same body
with `"compare": false` and the `patch_id` you suspect.

Keep the grid small when you sanitize. One faulting block is as
diagnostic as ten thousand.

## How it works

The worker daemon is the process that launches kernels, so that is the
process the tool wraps.

```
/api/sassrun {sanitize}
  -> mcp_exec.build_run_item(..., sanitizer={"tool": ...})
     -> run_cubin@1 item key "sanitizer"
        -> kernelbox.mcp.validate.validate_run_cubin_item  (tool allowlist)
           -> kernelbox.one_off_run.evaluate_run_payload
              -> run_sanitizer.begin()   arms a ContextVar for THIS task
                 -> one_off_eval._build_session reads it
                    -> KernelSession(worker_sanitizer=...)
                       -> _worker_spawn._spawn_worker_daemon spawns the daemon
                          UNDER the tool
              -> the run happens (and usually fails)
              -> session.close()          the tool flushes its ERROR SUMMARY
              -> run_sanitizer.finish()  parse -> result["sanitizer"]
  <- serve/sanitize_ops.annotate  pc_offset -> SASS instruction + source line
```

The wrap travels on a **ContextVar**, never on the process environment.
Up to ten GPU dispatches share the server process on a local backend, and
an env var would put an unrelated caller's kernel under the tool — 10-100x
slower, with a report attributed to the wrong run. `asyncio.to_thread`
copies the caller's context into the worker thread, so the setting is that
dispatch's alone.

The deploy-wide `KBOX_WORKER_SANITIZER` / `_TOOL` / `_LOG` env still works
(`_worker_spawn.py` reads it; the `submit()`-side rerunner that set it went to
kbox-arena); the per-payload config wins when both are present.

The report is read after teardown on purpose: compute-sanitizer writes
its summary when the wrapped process exits, so a read before then sees a
report with no verdict in it.

Two consequences of the tool being the tracked process rather than the
daemon:

* a sanitized daemon is spawned in its **own process group**, and
  teardown kills the group — otherwise a watchdog SIGKILL would hit the
  wrapper and orphan the daemon holding the GPU;
* the log is a `%p` pattern in a private directory, so a session that
  respawns its worker keeps both processes' reports instead of the second
  truncating the first.

## Related

* KernelBox: `kbox_help('sanitizer')` for the worker-side
  contract, `python/kernelbox/run_sanitizer.py` for the parser.
* [KBOX_BOUNDARY.md](KBOX_BOUNDARY.md), the run_cubin@1 boundary this rides on.
