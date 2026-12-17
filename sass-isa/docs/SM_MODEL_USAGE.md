# sm-model: usage guide

sm-model is a cycle model of one SM. It reads a kernel's scheduled control words (the stall, yield,
barrier and reuse bits ptxas wrote) and predicts how the SM behaves cycle by cycle: how busy each pipe
is, how much latency the warps hide, what the bottleneck is, and, given a measured cycle count, how far
off the prediction is. The crate is `sass-isa/regen-rs/crates/sm-model`, and the tools below live in
`sass-isa/tools/stall/`. Run the commands from `sass-isa/`, and the `cargo` ones from
`sass-isa/regen-rs/`.

## 1. Turn a real kernel into the model's input

The model reads one kernel as JSON: each instruction's control word, its pipe, a result latency, the
registers it reads and writes, its reuse flags and resolved branch targets. `dump_schedule.py` writes
that JSON from a chunk pool, which `extract_dataset.py` builds from a folder of cubins:

```
python3 tools/stall/extract_dataset.py --root DIR_OF_CUBINS --out POOL_DIR
python3 tools/stall/dump_schedule.py POOL_DIR/chunk_00000.pkl --index I > kernel.json   # one kernel by position
python3 tools/stall/dump_schedule.py POOL_DIR/chunk_00000.pkl --name N  > kernel.json   # or by name
```

The model picks the machine configuration for the kernel's architecture
(`crates/sm-model/configs/<arch>.json`). Pass `-c cfg.json` to use another one, and `--dump-config` to
print the one it would use.

## 2. Run it, from one warp to a full SM

```
cargo run -p sm-model -- kernel.json                               # one warp
cargo run -p sm-model -- --warps 64 kernel.json -o trace.json      # 64 warps on the SM, with a trace
cargo run -p sm-model -- --warps 64 --metrics kernel.json          # no trace, for sweeps
```

The report gives each pipe's utilisation, the bottleneck and an assessment: compute-bound,
dispatch-bound or latency-bound. One warp is latency-bound. Adding warps hides latency until a pipe,
dispatch or the MIO queue saturates.

## 3. Find what limits the kernel

```
cargo run -p sm-model -- --sweep kernel.json          # IPC against the number of warps
cargo run -p sm-model -- --sensitivity kernel.json    # which machine parameter moves IPC most
```

`--sensitivity` changes each machine parameter in turn at full occupancy and ranks the change in IPC.
The top one is the kernel's main hardware limit, and among the guessed parameters it is the one worth
measuring first. For example, a DFMA-heavy kernel that gains far more from "every load hits L1" than
from "FP64 twice as fast" is limited by memory latency, not by FP64, so locality is what to improve.

## 4. Explain each stall

`stall_reasons.py` explains every stall, yield and barrier: the constraint that sets it, what would
happen if that constraint were relaxed, and the timing rule behind it (an FP64 read-after-write, a
predicate guard, and so on). `--reasons` puts one such sentence per instruction into the kernel's JSON,
and the trace's tooltips then show it:

```
python3 tools/stall/dump_schedule.py POOL_DIR/chunk_00000.pkl --index I --reasons > kernel.json
cargo run -p sm-model -- --warps 16 kernel.json -o trace.json
```

## 5. Look at the trace

`-o trace.json` writes a Chrome trace that opens in [ui.perfetto.dev](https://ui.perfetto.dev). For
each scheduler it shows the warp lanes and the pipe lanes together, the spans where a warp waits, and
counters for IPC, warps in flight and MIO queue depth, plus a group for what the SM shares (the MIO
queue and the memory requests in flight). Arrows link each instruction to the pipe or MIO slot it used
and to the producers it waited on, and the tooltips give its pipe, stall, latency, read-after-write
dependencies and the memory level that served it.

## 6. Check it against silicon and calibrate

Run the kernel on a GPU, take the cycle count per SM, and compare:

```
cargo run -p sm-model -- --warps N --measured CYCLES kernel.json
cargo run -p sm-model -- --warps N --calibrate l1_hit_rate --measured CYCLES kernel.json
```

`--measured` prints the signed error and whether the model predicts too many or too few cycles.
`--calibrate KNOB` (`l1_hit_rate`, `l2_hit_rate`, `mio_queue_depth` or `lsu_drain_per_cy`) searches for
the value of that guessed parameter that best matches the measurement, which turns one measured count
into a calibrated configuration value.

A captured per-warp trace, for divergent warps or real addresses, replays exactly:

```json
{ "warps": [ { "arch": "sm_100a", "insts": [ ..., {"root": "LDG", ..., "mem_latency": 612} ] }, ... ] }
```

`mem_latency` fixes a load's observed latency instead of modelling the memory hierarchy, and
`branch_target` and `branch_uncond` drive divergence and loops.

## 7. What is measured and what is guessed

Pipe issue intervals and per-instruction latencies come from the timing tables (measured or mined from
compiled kernels). Memory hit rates, the MIO queue depth, `decode_cycles` and each architecture's memory
latencies are guesses, which point the right way but are not exact until calibrated as in section 6.
Each configuration field says which it is, in `crates/sm-model/src/config.rs` and the per-arch JSON, and
the engine itself hardcodes none of them.
