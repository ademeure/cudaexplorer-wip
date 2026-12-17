# CompileIQ acceptance example

This small integer kernel has deterministic output for every lane. The
preparer compiles its baseline at **PTXAS -O0** on purpose, while the
campaign compiles candidates at `-O3`, so the example exercises correctness
checks, GPU search, holdout and winner export. It is not a claim about gains
over a normally optimized production kernel.

```sh
python examples/compileiq/prepare.py --arch sm_100a --out /tmp/ciq-case
kbox compileiq doctor --boundary compileiq-preview
kbox compileiq start --boundary compileiq-preview --request /tmp/ciq-case/request.json \
  --gpu B200 --wait --out /tmp/ciq-result
```

Use a boundary whose server offers CompileIQ (`kbox compileiq doctor` says
so). The preparer needs `nvcc` and `ptxas` on PATH; the search engine and
the GPU run on the MCP server. Choose an architecture matching the selected
GPU. The request's budget is small (6 trials, 4 holdout rounds, 300 s), so
the stochastic search may produce no validated winner: read `evidence.json`
rather than assuming the example must win.

[Full workflow and setup](../../docs/COMPILEIQ.md).
