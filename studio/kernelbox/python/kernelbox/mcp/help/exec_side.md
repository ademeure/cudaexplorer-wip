run_cubin / run_cubin_batch / submit_cubin_batch `exec_side`: run the
item's worker on one locality domain's SMs, that is one die of a B200 or
B300. `exec_side` is 0 or 1; absent means the whole GPU. server_status
capabilities.run_cubin_exec_side says the server takes the key.

The worker's CUDA context is a green context made from the domain's SM
group (cuDevSmResourceSplit with the locality domain flag), so every grid
the item launches runs on that domain's SMs only. It is a plain worker,
not an MPS client, so a fault stays in its own process, and buffers
placed with `place` or made by an `sm_side` or `page_side` seed work as
they do on the whole GPU.

What changes (B200, driver 620.70.06, measured):
- 70 SMs per domain instead of 148. The plan expression `num_sms` is the
  count the worker's split grants, so a grid of `num_sms` blocks fits.
  Size a persistent grid from it, never from %nsmid or the device's
  SM-count attribute, which still say 148 inside the green context.
- %smid stays physical (up to 147), so an sm_side map measured on the
  whole GPU still applies.
- `exec_supplemental: true` adds the domain's supplemental SMs (76 and 72
  on a B200). It needs driver API 13050 (CUDA 13.5: an R620 driver, or a cuda-compat-13-5 library).
- `exec_side: "any"` runs on every domain's guaranteed SMs at once (140 on
  a B200, 70 per die, no supplemental SMs), so a symmetric kernel gets the
  same SM count on both dies. It needs driver API 13050 too.
- `exec_sm_count: N` runs on N of those SMs (say 32 of side 0, to measure
  how a kernel scales per side), and `exec_coschedule: N` sets the split's
  coscheduledSmCount, the SMs guaranteed to sit together for a cluster.
  Both are even; exec_coschedule is at most 32, and exec_sm_count must be
  a multiple of it. exec_coschedule alone lets the split derive the count
  (64 of 70 for 16), so a plan that sizes a grid of num_sms on the host
  sets exec_sm_count beside it. server_status().locality's domain_sms and
  any_sms say each split's count before a run. capabilities.run_cubin_exec_split says
  the server takes "any", exec_sm_count and exec_coschedule.

The echo: a result that really ran on the domain carries
"exec_side": {domain, sm_count, supplemental, smid: "physical"}, and so
does a failed item whose worker started there. sm_count is the count the
split granted; with exec_sm_count or exec_coschedule the echo also names
sm_count_asked and coschedule. The result's `gpu` block still names the
whole chip. A client that asked for exec_side must refuse a result
without the echo, or one naming another domain or other counts, because
an older server ignores the key and runs on every SM. A client that sized
buffers or a grid from num_sms must also refuse a granted sm_count other
than the one it sized from (KernelScope and KernelBox report
exec_sm_count_mismatch).

Refused by name, with the result's error_code: `no_locality_api` (a
driver below the CUDA 13.4 API), `one_side` (a GPU with one locality
domain, such as an H100), `needs_r620` (exec_supplemental or "any" on an
older driver), `exec_sm_count_over` (more SMs than the domain has) and
`exec_split_refused` (a split the driver refuses for the counts asked).
The server refuses before the queue `exec_any_supplemental` ("any" with
exec_supplemental) and counts the split cannot take (`exec_sm_count`,
`exec_coschedule`). Also refused: exec_side with a multi-GPU plan, and
profile_cubin / profile_cubin_batch, which profile on the whole GPU for
now. Items on different domains never share a worker session.

Clusters: at the first launch of a kernel and shape that needs a
thread-block cluster, before any timing starts, the worker asks
cuOccupancyMaxActiveClusters inside the green context, with the launch's
cluster, block and shared memory, and keeps the answer until the kernel's
module is unloaded, so a timed launch carries no query. A cluster that
fits nowhere there (the answer is 0, or the driver refuses the query)
fails the launch with error_code `exec_side_cluster`, naming the
cluster's dims and the green context's SM count. Otherwise it launches,
and the echo's `clusters` lists each cluster shape this item launched,
however many: {cluster, block, smem, max_active_clusters, sm_count}. A 2-CTA cluster
for tcgen05's cta_group::2 fits a 70-SM domain; exec_coschedule sets how
many SMs the split keeps together for clusters. capabilities.
run_cubin_exec_side_cluster says the server does this, and an older one
refuses every cluster on a domain.
