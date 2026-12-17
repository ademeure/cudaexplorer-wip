metric_instances — per-unit-instance NCU values, for the metrics
Nsight Compute stores instances of (read LIMIT below first)

Set "metric_instances": true on a profile_cubin / profile_cubin_batch
item. ncu then collects and re-imports with
--print-metric-instances values, and the result carries
  metric_instances:     {metric: [v_0, v_1, ...]}  one value per
                        instance NCU stores, the aggregate excluded
                        (it stays in `metrics`)
  metric_instances_raw: {metric: '<ncu csv cell>'}  untouched, so a
                        parser or ncu format drift is visible.
LIMIT, measured 2026-09-09 (B200, ncu 2026.3): Nsight Compute stores
NO instance values for hardware counters (lts__*, sm__*, l1tex__*):
their .sum/.avg/.max/.min rollups come back with an EMPTY list, and
the base name without a suffix is not a metric. Only metrics Nsight
documents as instanced carry values here (launch__occupancy_per_*,
source/SASS metrics). So this flag cannot name the L2 slice of an
address. To learn which addresses share a slice use the exact
test from experiment E0519. Touch K units with weights 2^k
and read lts__t_sectors_op_atom.max — the busiest slice's count
decodes to the set of units on it. Off by default.
