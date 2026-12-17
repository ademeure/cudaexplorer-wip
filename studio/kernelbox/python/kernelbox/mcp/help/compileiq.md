CompileIQ tunes PTXAS heuristics ("Advanced Controls", an ACF file
applied with ptxas --apply-controls) with real GPU feedback on this
MCP server. The engine is an OPTIONAL operator install: call
compileiq_capabilities first; available=false carries the reason and
the setup hint.
Start with compileiq_start(request, gpu_type).
request = {ptx, arch, cases:[{item:<run_cubin tool input>, compare_outputs:[indices]}],
budget?:{trials:32, seconds:900, holdout_rounds:6, min_speedup:1.01}, search_space?:{tag, pool_size:8}}.
Each case needs one baseline cubin, one function and one launch step. A case
whose item runs under exec_side, and whose buffers the client sized from a grid
of num_sms, may add host_sm_count (that count): a result whose split granted
another count is refused (exec_sm_count_mismatch).
The selected outputs are checked in full against the baseline, byte-for-byte.
Every candidate is paired with the original on the same GPU; a winner must
pass fresh alternating A/B validation in every case (99% confidence interval).
Campaign GPU work queues at priority='background', behind interactive runs.
Poll compileiq_status(campaign_id, after=trial_cursor); compileiq_result returns
full evidence and ACF/cubin bytes only for a validated improvement.
compileiq_result(campaign_id, trials='top:3' | 'all' | '3,7') adds those trials'
ACF and cubin and the untuned default.cubin, SHA-checked (trial_artifacts; up to
1 MiB inline, else one fetch_blob bundle); a server offers it when server_status
capabilities.compileiq_result_trials is present. Usually not needed: read them
when a big jump needs explaining.
Use compileiq_cancel to stop and drain work; compileiq_list reconnects to jobs.
One campaign runs per client (the token, or its X-Kbox-Client session), 3 per
token (all its sessions), 4 per server. Another start is accepted as
status='queued' (queue_position, queue_length, waiting_for) and starts by
itself, first come first served; an immediate one answers 'starting'. At most
4 per client, 8 per token and 16 in all wait: past that start refuses. A queued campaign's budget and rate-limit charge
start when it does; cancel removes it; a server restart marks it interrupted.
Jobs are owner-scoped (a session sees its own; the token without a sub-client
sees all of its sessions') and respect normal GPU authorization, quotas and Modal routing.
KernelScope: Output > compiler tab > CompileIQ section; the section lists the
servers that offer it and uses the kernel's saved launch plan.
Check the active endpoint's tools and compileiq_capabilities first.
Use describe compileiq_start to see the accepted request fields.
Every dispatch counts against the owner's GPU rate limit; a refusal is waited out
(record.rate_limited). The ACF is opaque: read the effect (registers, spills, SASS).
The stock deployment may have no CompileIQ engine. In that case use
run_cubin's benchmark to compare your changes.
Static SASS objectives are not implemented: gpu_latency is the only objective
(compileiq_capabilities() lists them).
