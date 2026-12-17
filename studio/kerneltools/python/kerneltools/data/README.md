# The package's data files

Every file here is found through `kerneltools/data_files.py` (`data_path(name)`, with the
names in `DATA_FILES`), by the package's own readers and by the producers and readers
outside it, so the directory can move with the package. A missing file raises, naming it.

- `gpu_catalog.json`: the execution catalog (GPU types, prices, SM counts, facts), read by
  `kerneltools.gpu_catalog`.
- `stall_table.json`, `latency_table.json`, `subpipe_table.json`, `pair_floors.json`: the SASS
  timing tables, read by `kerneltools.sassedit.analyze`. They are generated from measurements, so
  never edit them by hand.
- `measured_gpu_peaks.json`: the measured peaks of each board, read by
  `kerneltools.climb.roofs.peak_table()`. It is generated from the boards' benchmark results, so
  never edit it by hand.
- `published_gpu_peaks.json`: authored, described below.

## Published GPU peaks

`published_gpu_peaks.json` is authored hardware reference data. It is separate
from `gpu_catalog.json`, which controls execution availability and prices.
`kerneltools.climb.roofs.peak_table()` exposes it as each physical GPU row's
`published` block, with exact device aliases and primary source URLs.

Rates are per GPU, decimal GB/s and TFLOPS; FMA counts as two FLOPs. BF16 is
dense Tensor Core throughput: a published sparse rate is divided by two only
when NVIDIA states its sparsity basis. T4 has no native BF16 Tensor Core peak.
RTX PRO 6000 Server's published BF16 sparsity basis is unstated, so its dense
published value is omitted; measured and observed-clock rates remain separate.

Physical editions stay distinct: A100 80GB PCIe versus SXM, A10 versus A10G,
and RTX PRO Server versus Workstation. Current HGX B200/B300 publications state
7.7 TB/s; the older B200 catalog's 8 TB/s fact is preserved in `spec` rather
than silently replaced. The L40S dense BF16 value is transcribed as printed
in NVIDIA's current full specification, including its inconsistent sparse
counterpart. Each affected row documents the choice beside its source URLs.

The peak table includes published-only physical SKUs without adding execution
choices. An actual device name wins over a requested pool label. Unknown
editions refuse; upgrade pools without an actual device do not select a
physical board for server timing arithmetic. Updates must review source URLs,
units, dense/sparse basis and exact aliases, then run the tests of the peak table.
