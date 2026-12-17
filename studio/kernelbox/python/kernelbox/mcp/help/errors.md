Refusals are raised as exceptions whose TEXT names the fix; the
MCP frame carries them as a tool error (an agent reads the message).
The stable shapes:

  Rate limit exceeded for agent '<id>'. Retry after <n>s. Limit: <rpm>
      GPU requests/min.        -> wait <n> s and retry (per-agent cap);
                                  batch items in one run_cubin_batch call
  Token-wide rate limit exceeded for agent '<id>' (all of its
      sub-clients together). Retry after <n>s.
                               -> the same wait: every X-Kbox-Client
                                  session of your token shares it
  Storage rate limit exceeded for agent '<id>'. Retry after <n>s.
                               -> the blob tools (stage_blob, fetch_blob,
                                  promote_blob, share_blob) have their own budget;
                                  wait <n> s
  Per-agent GPU cap exceeded for '<id>' (cap=<n>)
                               -> wait for your in-flight calls to
                                  finish before sending more
  GPU queue full (<d> waiting; the cap is <max>). The GPU was busy...
      -> the server's queue is full for everyone; poll, then retry, or
         submit_cubin_batch (queues without holding a connection)
  Evaluation timed out after <n>s. ... -> the request was stopped and
      is not queued; retry in 30 s or use submit_cubin_batch
      On Modal the <n> is the start allowance plus the run budget (the
      text names both): a cold GPU machine can take several minutes to
      start (a B200: 3-5), and that wait is not charged to the run.
      Every deadline ends with one note of what was seen then:
      [state at the deadline: no container seen for it in <n> s (Modal
      showed no container of this GPU type up); the pool looked cold or
      short of this GPU type, most likely not the kernel] -> send it again
      later or on another gpu_type. The note reads the pool's counters
      from a probe within 4.5 s of the deadline, not the call's own record
      (Modal keeps none that outlives a single-use container), so it never
      says nothing ran. "running on a GPU for <n> s" means it was placed,
      and "placement unknown" (idle or booting containers, a busy pool, an
      older or missing probe, a spawn in flight) that it may have run.
      batch_status and the refusal carry code gpu_timeout.
      While a call waits for a GPU, its pending reply's and batch_status's message
      starts "waiting for placement on <a GPU>", with gpu_wait.waited_s, and
      gpu_queue shows its row as state waiting_for_placement.
  These say "Retry in <n> s" or "Send it again" and end in one "(operator: ...)"
  sentence for the server's operator. A submit_cubin_batch job they
  end shows queued_id and retry_after_s in batch_status.
  <label>: unknown keys [...]; the item keys are [...]
      -> a run_cubin item carried a key this server does not honour
  Compile error in <name>: ... cannot open source file ...
      The include jail refused a file
      -> on a local server a kernel_source may #include only the CUDA
         toolkit's headers; paste your own header's text into the source
  priority '<x>' is not accepted; it can only be one of
      ['background', 'llm', 'low', 'defer'] or absent
  gpu_type '<x>' is not in the GPU catalog ... gpu_catalog() lists them
  gpu_type '<x>' is not opened for standard-tier selection
      -> pick a GPU gpu_catalog() marks selectable at your tier
  PermissionError: ... admin tier   -> server_status().capabilities
      names every admin-gated tool as false at your tier; do not retry
  MCP artifact store is not configured (+ hint)
      -> server_status().artifact_store.enabled; the artifact_*
         tools need it

Result envelopes: run_cubin_batch answers {ok, results: [...],
count, submission_id, duration_s, queue_wait_s, agent}; run_cubin
answers its ONE result with those keys (and the envelope's notices)
on it. A per-item failure sits INSIDE results[i] as {ok: false,
error, error_type, ...}; error_type is the class name of what
failed, e.g. ValueError (the worker refused the item; the text says
why) or RuntimeError (the kernel or the worker failed; the text says
which). The server retries a CUDA context error itself.
WorkerStartError is not the kernel: the GPU worker process did not
start, so nothing ran. It adds error_code (worker_start_timeout,
worker_exited_early, worker_spawn_failed, worker_connect_failed, worker_handshake_timeout, pageable_host_memory, pageable_access_unknown, confinement_unavailable, gpu_recovering), retryable, and retry_after_s when a retry can help: run the item
again after that wait. A worker_start_timeout also carries worker_spawn_s, how
long the spawn waited. retryable false means the GPU host needs its
operator first.
CompareCompileStuck is not the kernel either: the kernel ran, but its
warm GPU container's compile of the compare kernels is stuck, so an
expected output above 4194304 elements was not judged. It adds
error_code compare_compile_stuck and retryable. retryable true means
that container has asked to be stopped, so run the item again;
retryable false means its request failed, and a run sent now may land
on it again.
run_cubin adds PageSideNotConfirmed (an item asked for page_side
tables and the result does not carry exactly those; the text says
what differs; kbox_help('page_side')), RepeatToleranceNotJudged
(an item asked for repeat.reference atol/rtol and the GPU worker,
older than the server, compared bytes instead; kbox_help('repeat'))
RepeatReferenceJudged (an item asked for repeat.reference judge:
false and the GPU worker, older than the server, refused the key or
judged the item; kbox_help('repeat')) and ReturnOffsetNotHonoured (an
output asked for return.offset and the GPU worker, older than the
server, returned the prefix; its bytes are dropped and the entry says
'omitted'; kbox_help('run_cubin.outputs')).
profile_cubin adds its own: SetupNotConfirmed (the setup launches
did not confirm), ProfileFrameNotConfirmed, ParamImageNotConfirmed,
TmaDescNotConfirmed (an echo did not match what was asked) and
ResultCountMismatch (kbox_help('profile_cubin')). submit_cubin_batch
answers {submission_id, hint} and says what to poll. A blocking call
(run_cubin, run_cubin_batch, run_harness, profile_cubin[_batch]) still
running after its wait_s (the server's default: 45 s; 0: never; above 50 s
cut to 50, since a client that times out first cancels the run) answers {pending:
true, submission_id, state, waited_s, keeps_running, next, cancel}
instead: the run goes on, batch_result(submission_id, wait_s=30)
returns its reply (or raises its error) once it ends, and
batch_cancel(submission_id) stops it.
