Batch small GPU tests

Send up to 64 independent items in one run_cubin_batch. On Modal the
whole batch takes one GPU dispatch. For a long run, use submit_cubin_batch
and collect the results with batch_result. If several launches need the
same buffers, put their steps in a single item's plan.

Check server_status().your_posture for your default on Modal.

* An untrusted batch gets one single-use container. Its items run in
  separate worker sessions. Put a kernel that may trap or hang in a
  separate call with posture='untrusted' so it cannot spoil the batch.
* A trusted batch can reuse a warm machine for the same GPU type.
  Compatible items can share a worker session. Use share_identical_cubins
  only if the module state may carry over between items. See
  kbox_help('share_identical_cubins').

The operator grants trust separately from your permission tier. A trusted
worker stays billable while idle. The default idle window is 5 seconds
and shutdown can take longer. To change the window for this GPU pool
until the next deploy, pass keep_warm_s to run_cubin_batch or
submit_cubin_batch, or call gpu_warm(action='set', keep_warm_s=30).

After 6 calls of at most 2 items within 10 minutes, a small call's reply
includes batching advice.
