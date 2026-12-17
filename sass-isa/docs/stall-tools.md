# Scheduler development tools

These command-line tools check the stall scheduler (`sass-isa/tools/stall`) and the
assembler on kernels you compile yourself. None of them runs in the product. Run them
from `sass-isa/tools/stall` in the checkout's virtual environment, with
`SASS_SCHED_DATA` pointing at the scheduler bundle (the checkout's `scheduler/`
folder works). If `rsi_core` does not import, add `..` to `PYTHONPATH`.

## Build a pool from your own cubins

Most evaluation tools read a chunk pool: a folder of `chunk_NNNNN.pkl` files, each a
list of kernels with their instruction texts, addresses and control words
(`{arch, name, addrs, texts, los, his, ptxas}`). `extract_dataset.py` builds one from a
folder of cubins with `cuobjdump`, so it needs the CUDA 13.5 toolkit, which means
Linux x86-64 in practice.

```sh
python3 extract_dataset.py --root ~/my-cubins --out ~/pools/mine --workers 8
```

The cubins can be for any arch the scheduler supports. The same cubins in the same
order always make the same chunks. If some kernels contain an indirect branch (`BRX`
or `JMX`), build their jump-table maps too, so that `regflow` and `depcheck` can analyse
them from the pool:

```sh
PYTHONHASHSEED=0 python3 regflow/brtargets_sidecar.py build --chunk-dir ~/pools/mine --cubin-root ~/my-cubins
```

## Measure the stall predictor

`predict_stall.py` runs the predictor over every kernel of a pool and compares each
predicted stall with the one ptxas chose. It prints, per arch, the share of
instructions predicted exactly, too low and too high, and how much longer the
predicted schedule is in total, followed by the most frequent misses.

```sh
PYTHONHASHSEED=0 python3 predict_stall.py --tables "$SASS_SCHED_DATA/tables_v10.json" \
    --learned "$SASS_SCHED_DATA/learned_rw_v3.json" --chunk-dir ~/pools/mine --conservative
```

These tools take the same pool and look deeper at what the predictor gets wrong:

| Tool | What it reports |
| --- | --- |
| `slack_under.py` | Too-low predictions after allowing for where the padding was placed, so placement differences do not count as errors |
| `under_forensics.py` | Each too-low prediction classified as a real hardware hazard or a compiler choice; `--nvidia` checks NVIDIA's own schedule against the floors |
| `error_report.py` | Confusion matrices and per-opcode views as a markdown report with graphs (`collect`, then `plot`, which needs matplotlib) |
| `audit_lift_holes.py` | Raised stalls that move a dependency to a spacing NVIDIA never uses (`mine` builds the spacing histogram from a pool, `audit` checks predictions) |
| `audit_cross_edges.py` | Dependencies that cross a branch, checked over every control-flow path |
| `lc_verify.py` | Dependencies carried around a loop |
| `validate_rw.py`, `rw_oracle_rows.py` | The register read and write classifier (`sass_rw`) compared with `nvdisasm --print-life-ranges` on a cubin |
| `audit_schema_rw.py` | Every variant of a shipped schema checked for a register read and write classification |

`sched_cache.py build --chunk-dir POOL` precomputes the per-instruction data these
tools share, which saves time when you run several of them over a large pool. A
sidecar is bound to the code that built it, so after an edit it is rebuilt rather than
read.

## Compare the Rust and Python schedulers

`sched_rs_parity.py`, `sched_rs_cost.py` and `sched_rs_floor_sweep.py` check that the
Rust scheduler in `sass-isa/sched_rs` gives the Python scheduler's answers and
floors, and measure each one's time and peak memory. They read a corpus folder with
the cubins under `cubins/` and an index of their kernels, which the parity tool
writes. Run them from `sass-isa/tools/stall` with `sass-isa/tools` on `PYTHONPATH`, which
is where they find `rsi_core`:

```sh
export PYTHONPATH=..
mkdir -p ~/corpus/cubins && cp ~/my-cubins/*.cubin ~/corpus/cubins/
python3 sched_rs_parity.py index ~/corpus
(cd ../../sched_rs && cargo build --release -p sass-sched-ffi)
PYTHONHASHSEED=0 python3 sched_rs_parity.py sm_120a conservative 200 /tmp/parity.jsonl \
    --corpus ~/corpus --lib ../../sched_rs/target/release/libsass_sched_rs.so --bundle ~/bundle-copy
python3 sched_rs_parity.py summary /tmp/parity.jsonl
```

Run them from a worktree with no uncommitted change, because each output row records
the commit it measured. The module docstrings give the details.

## Check the native walks where they are deployed

`native_smoke.py` checks that the three native libraries (`libstallwalk`, `libcfgwalk`
and `libsassrw`) load and are stamped, then compiles the plain-CUDA demos in
`studio/kernelscope/demos/starting` with `nvcc` and schedules each arch's largest
kernel natively and in Python. It fails when a library is missing, when a native walk
answered nothing with the environment's own settings, or when any answer differs.

```sh
python3 native_smoke.py --data "$SASS_SCHED_DATA" --arch sm_100a,sm_120a
```

## Model a kernel cycle by cycle

`sm-model` (in `sass-isa/regen-rs/crates/sm-model`) replays a kernel's control words
over one warp or a whole SM and reports per-pipe use, the bottleneck and whether the
kernel is bound by compute, dispatch or latency. It also writes a Perfetto trace. Its
pipe latencies per arch are in `configs/`, tagged MEASURED or GUESS, and
`gen_sm_config.py` regenerates them from the scheduler's tables. `dump_schedule.py`
turns one kernel of a pool into the model's input:

```sh
python3 dump_schedule.py ~/pools/mine/chunk_00000.pkl --name my_kernel > prog.json
(cd ../../regen-rs && cargo run --release -p sm-model -- ../tools/stall/prog.json -o trace.json)
```

The model is a rough guide. Use `ktime` or NCU on a GPU for real timings.

## Time the assembler

`sass-isa/tools/perf` times every text of a word list through `sass serve` and compares
two runs, for work on the assembler's speed. `asm_words.py` makes a word list from the
shipped gallery, and `asm_time.py` runs on Linux, because it reads the server's CPU
time from `/proc`.

```sh
cd sass-isa/tools/perf
python3 asm_words.py sm_120a words.json --n 2000
python3 asm_time.py ../../regen-rs/target/release/sass ../../schemas/sm_120a/schema.json words.json old.jsonl
# rebuild the assembler, then
python3 asm_time.py ../../regen-rs/target/release/sass ../../schemas/sm_120a/schema.json words.json new.jsonl
python3 asm_compare.py old.jsonl new.jsonl
```

`asm_compare.py` exits 1 when a reply changed, when a text newly timed out, or when a
text the old build never answered is now refused.

## Quick checks of the viewer and assembler

| Tool | What it checks |
| --- | --- |
| `sass-isa/tools/sanity_check.py` | The viewer's JSON files parse, the main tools parse, and the built assembler encodes a known line |
| `python3 sass-isa/tools/sass_client.py [SCHEMA] [N]` | `sass serve` decodes N sample words of the schema exactly as the `sass decode` command does |
| `sass-isa/tools/atlas_compose_sweep.py` | Every line the ISA Atlas composes assembles, or the page says it does not (needs the built assembler, Node and `nvdisasm`) |
| `node sass-isa/tools/audit_modifier_semantics.mjs --app sass-isa/viewer/app.js SCHEMA...` | The viewer's modifier projection on every modifier group of the given schemas |

The fuzz targets for the assembler and the `sass serve` protocol are described in
[ENGINE_TEMPLATE.md](ENGINE_TEMPLATE.md#fuzzing).
