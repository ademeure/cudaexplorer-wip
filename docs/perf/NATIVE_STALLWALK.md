# Native stall walks for repair_schedule and verify_kernel

The scheduler's two stall walks, `verify_kernel` (in `sass-isa/tools/stall/verify_schedule.py`) and
`repair_schedule` (in `sass-isa/tools/stall/predict_stall.py`), run in Rust by default. The Rust crate is
`sass-isa/native/stallwalk` (library `libstallwalk`), and its Python side, which packs the inputs, answers the floor
callback and rebuilds the records, is `sass-isa/tools/stall/stallwalk_native.py`. The Python walks stay the
reference: they run wherever the library is missing, stale or refuses a call, and `SASS_NATIVE_WALK=0` turns the
native walks off. The loader that both this library and its twins share is `sass-isa/tools/stall/native_lib.py`.
This note covers only the speed path, and the walks' rules are described in the Python.

The library follows the crate pattern, loader rules and shipping of verify_barriers' native cfg walk, which
[NATIVE_WALKS.md](NATIVE_WALKS.md) describes.

## Why it exists

The walks dominated the time of a minimal-pin `fill_partial`, which the Llama-1B audit runs twice, once with the
reference schedule and once without, side by side, so one attempt is the critical path. One attempt took about
30 s on a shared Linux server under a load average of about 25. The walk passes of `verify_kernel` and
`repair_schedule` were about 45 % of that, `verify_barriers`' cfg walk about 23 %, the opaque scans about 12 %,
`generate_barriers` about 7 % and Python setup about 5 %. The target was one attempt in under 5 s with
byte-identical results, which needed both this port and the cfg walk's.

The comment on `native_lib.py`'s stale-library warning records the cost of losing the native walks today: Python
runs them 2 to 3 times slower, and a warm Inline SASS patch of a 1,645-row kernel took 19 to 23 s instead of 6 s.

## One engine, two modes

The two walks are twins in the Python, and the code marks each shared rule with "== verify_kernel" or
"== repair_schedule". One Rust walk (`walk.rs`, `join.rs`, `state.rs`) runs the path passes over the rows, with the
joins and edge snapshots, the issue floors and flow breaks, the RAW, WAW, WAR and earlier-reader checks, the
cover rules, `GuardMasks`, the fixed point (`_canon_back` equality) and the `path` refusal, and then the opaque
scans by consumer form.

- **Verify mode** (`stallwalk_verify`, called from `verify_kernel` through `stallwalk_native.verify_walk`) returns
  every record in order, with its producer and route, including the saturation rules (`_sat_spacing`,
  `_sat_refuses`). Python then appends the loop-carried, contract and LDGSTS records as before, so `verify_kernel`
  returns the same list.
- **Repair mode** (`stallwalk_repair_new` and `stallwalk_repair_round`, driven by `stallwalk_native.RepairWalk`)
  stops at the first violation not in `skipped` and returns it with its pass and row. The round loop itself stays
  in Python: the deficit distribution, the constraints and infeasibilities, `skipped` and the raised-row
  bookkeeping. Python passes the current stalls, the lowest raised row and whether the last violation was skipped
  into each round, and Rust keeps the last walk's opaque-source snapshots and checkpoints in its handle. After a
  native refusal mid-call, Python runs the rest of the call. The rows either walk visits count against the same
  work budget (`repair_parts.walk_limit`).

The opaque scans read the packed consumer forms (the `OF_*` sections) only at a row with the `RF_OPQ` flag
(`opaque_cands` in the crate). So `stallwalk_native.pack` builds the forms only for a kernel with such a row, and
sends a kernel without one empty forms, which pass the crate's layout check. A crate change that reads the forms
anywhere else must build them for every kernel again.

### Repair resume

Two parts of the Python walk's resume machinery are ported, and they are what makes the repair walk cheap on
loop-heavy kernels:

- The first pass keeps checkpoints every `CKPT_K` = 64 rows, or more sparsely on long kernels so that a pass holds
  at most about 512 (`walk.rs`). A round resumes its first pass at the latest checkpoint before its lowest raised
  row.
- A register-only pass (`dirty_regs` in `join.rs`, the masked fixed point) applies when a pass's backward joins
  differ from the last pass's in at most `REG_PASS_MAX` = 48 registers. It walks those registers alone and takes
  every other register's windows from the last pass's snapshot. Most passes on loop-heavy kernels are register-only,
  and this cut the native repair walk about 2.5 times on a loop-heavy corpus kernel (from 105 to 38 CPU-seconds). The
  stamp covers the `repair_parts` helpers it ports (`PORTED_PARTS`).

The fixed-point test stops at the first difference (`back_equal`) instead of building both canonical forms, which
saved about 25 % on the same kernels.

Later passes' checkpoints and the last-pass resume (`_back_in_limit`, `_last_pass_ckpts` in `repair_parts.py`)
are deliberately not ported. Built and measured side by side on two loop-heavy kernels, they saved 1 to 7 %, within
the noise of the loaded server. A raise inside a loop changes its head's joins, which bounds every later pass's
resume, while each checkpoint copies the walk state, and the register-only passes already take that time.

### Floor-free plans

`_junction_program.py` uses a third entry, `stallwalk_native.compile_verify`. For a focused, unpruned verify walk
it packs the rows once (`pack_compact`, with a caller-owned `RowArena` and `PreparedVerifyPacket` that hold only
structural row templates) and runs the walk in a compile-probe mode, in which every floor query is recorded with an
id at or above `PLAN_BASE` = 2^50 instead of being asked. The resulting `NativePlan` is evaluated later against live
floors. It runs only while `SASS_NATIVE_WALK` is `1` (or unset), the chain is a stock pure floor chain and no edge
sink is set, and a floor callback during compilation refuses the plan.

## Floors come from Python through one callback

Rust never computes a floor. Each floor function takes the producer side and the consumer side as argument
tuples, never row indices: `_raw_pa` and `_dep_pa` (and `_sb_pa`, `_sbw_pa`, `_ewar_pa`) for the producer, and
`_raw_ca`, `_dep_ca`, `_sb_ca` and `_ewar_ca` for the consumer. Python interns both tuples per row and register
into ids, so equal values get the same id. `stallwalk_native._key` decides what may be keyed by value: plain values,
tuples of them, an `analyze_deps.Units` by its type, string value and attributes, and an `unsafe_rows.Row` by its
`key()`. Any other type refuses the call (`gate:`), because its state or `__eq__` is nothing a key can trust.

Rust's memo key is (kind, producer id, consumer id, clean, chain), and the memo lives for one call
(`Floors` in `input.rs`). The reference and calibration overlays are set on the chain for the whole `fill_partial`
call, so they are fixed within a walk, and a new call starts with an empty memo, so no answer outlives an overlay.

On a miss Rust calls one ctypes callback with representative rows, and the callback runs the live Python floor
function for that kind (`K_RAW`, `K_WAW`, `K_WARO`, `K_WARW`, `K_EWAR`, `K_LAW`, `K_SBW`, the two `floor_bound`
kinds and `K_SATW`). No floor's code is ported, so every knob a floor reads (`CONS_ULTRA`, `CONS_NOCAP`,
`SASS_SCHED_CEILING`, `FLOORS_CALIB`, the overlays) is read inside the callback exactly as the Python walk reads it.
A callback that raises, or returns anything but None or an integer of magnitude below 2^40, makes Rust abandon the
call with a negative code, and the Python walk runs it. A `KeyboardInterrupt` or `SystemExit` caught in the
callback is raised again once control is back in Python, never turned into a silent rerun.

### floor_bound

`verify_schedule.floor_bound` (the walks' `_hb`, and the horizon of `GuardMasks`) is ported as aggregation only,
in `walk.rs`. The floors stay Python's: the callback asks the walk's own `floor_of` (`verify_kernel`'s `_floor_of`,
`repair_schedule`'s `_hb_floor`). The packer reads the `rd` and `wr` tables straight off the walk's `_hb` closure
(`stallwalk_native._bound_rows`), so it runs no loop of its own. A bound is the largest floor over the first row of
each consumer key, RAW over the register's readers and then WAW over its writers, clean then covered, starting at 0,
and it is memoized by `(pkey(p, r), r)` as Python does. The context's `_floor_of`, `_ckey`, `_pkey` and `_hb` must be
the stamped functions' own closures, or the call refuses as `patched:` (`_bound_fns`).

### The timing laws

The law values stay Python's and are asked through the callback, but the walk follows their shape:

- The RAW law is per register, because it depends on the producer's destination position of the register
  (`stall_laws.sb_law_pdest`). The law's producer id is therefore per write slot (section `W_SBPID`).
- A WAW-law producer's scoreboarded window counts (row flag `RF_WAWNB`). `verify_kernel` charges it its law only
  (kind `K_SBW`, per-slot id `W_SBWPID`), `repair_schedule` asks it through the window's own WAW floor, both opaque
  scans open it for WAW, and `floor_bound`'s WAW producer id carries it too.
- A row whose root is not in `stall_rows.SAT_INTERLOCKED` gets `RF_SATR`, so its saturated RAW window refuses. A
  saturated WAW from such a row onto any writer that is not interlocked is answered by `_sat_waw_refuses` itself,
  asked by the two rows' full signatures (kind `K_SATW`, section `FSIG_ID`): a warp-MMA train on
  `stall_rows.SAT_MMA_TRAIN` passes unless the producer's WAW law names MMA overwriters.

`law_window_records` (in `law_windows.py`) and the loop edges stay Python and never run inside the native walks.

## What Python packs

Each call sends one flat int64 array of sections named in `stallwalk_native._SECTIONS` (the crate's `S_*`
constants), with interned register ids:

- per row, its reads and writes in operand order (CSR), its sig and full-sig ids, guard, flags, predicate writes,
  control fields and the per-row cover tables (`cq`, `cqs`, `crq`, `crqs`, `crqr`, `crqg`, `cwr`, `xrd`, ...);
- per read and write slot, the floor argument ids by kind;
- the issue-floor tables (`silicon_rules`) per producer key;
- the path edges (forward, backward, opaque, the jumps) and their filters, also as CSR;
- the opaque scan's consumer forms, when the kernel has an opaque row.

## When native runs, and when it refuses

Native runs only where the Python speed paths run:

- `verify_kernel` needs a stock floor chain that passes `_MemoChain.fits` (a `PairFloors` with pure lookups, its
  ledger off, no `EDGE_SINK`, and no lowering but a keyed one), its floor memo and the form scan.
- `repair_schedule` needs to be quiet, with the repair memo and form scan on and a floor chain whose lowering is
  keyed (`unsafe_rows.keyed`).

Every module flag and table the walk reads is packed live per call, so a patched flag reaches the native walk
through the data. `stallwalk_native._state` takes those tables, flags and the chain's overlays as a value before each
call (each repair round) and compares after it, so a floor callback that changes one mid-call refuses the call.

Refusals by design start with `patched:`, `bound:`, `shape:`, `gate:` or `callback:` (`STATS` in
`stallwalk_native.py`). A Rust panic is caught at the FFI boundary (`catch_unwind` in `ffi.rs`) and returned as a
negative code, and a buffer of length 0 or a null pointer reads as empty (`slice_in`). In every case Python runs
that call, so native never guesses.

## Versioning and the port stamp

- **ABI.** `stallwalk_abi()` must equal `stallwalk_native.ABI` (10 today). It is bumped whenever the packed layout,
  the callback or the record format changes.
- **Port stamp.** The crate's `REF_SHA` must equal the sha256 of the ported Python, which is four lists in
  `stallwalk_native.py`: `PORTED` (from `verify_schedule`, `verify_kernel` itself included, because the walk body
  lives inside it), `PORTED_REPAIR` (from `predict_stall`, `repair_schedule` included), `PORTED_PARTS` (from
  `repair_parts`) and `QUERY_FORMS` (from `floor_queries`). So any code edit to either walk turns native off until
  the port follows, which is conservative by design. `python3 sass-isa/tools/stall/stallwalk_native.py --write`
  writes a new stamp after a port.
- **Code, not text.** The stamp hashes each object's syntax tree without docstrings (`native_lib.canon_source`)
  plus its functions' defaults, so a comment, docstring or line-wrapping edit keeps it and any code edit changes it.
  Each stamped function must also be its module's own (its file, its globals, no closure, no wrapper) and run the
  code its source file compiles to, so a `__code__` swapped in before the load refuses.
- **Live check.** At each call `native_lib.Library.live_ok` checks that every ported object is still the stamped one,
  with the same code and defaults, so a test's patch turns native off for the length of the patch.
- **Stale library.** The crate's `build.rs` hashes every `src/**/*.rs` file (SHA-256 over each path, length and
  bytes, in path order) into the library. Where the checkout has the crate, `native_lib.src_hash` computes the same
  hash, and a library built from other sources refuses.
- **Logging.** The first refusal of each kind is logged once per process to the logger `sass_sched.native_walk`
  (`native_lib.tell_python`), never into a reply. A stale library is also said once on the process's own stderr,
  because a walk that is merely slow shows no other sign.

`PACKED` lists what the packer and callback read of `verify_schedule` per call. No test in this tree checks that
list or the ported lists against the code, so a change to what the walk reads must update them by hand.

## Shadow runs

`SASS_NATIVE_WALK=shadow` runs both walks and reports a difference, and `shadow-strict` raises on one and on any
refusal that is not by design. For `verify_kernel` the full record list is compared. For `repair_schedule` each
round's violation and flow-break flag is compared, and the native handle is dropped after a difference. In both
shadow modes every `floor_bound` value the walk computed, and the bound of every write slot (`stallwalk_bounds`),
is compared with a fresh Python `floor_bound` asked in the same order. A difference saves the inputs as a pickle
under `$TMPDIR` (`native_lib.save_repro`).

`STALLWALK_REGPASS_CHECK=1` walks every register-only pass in full as well and refuses the round (`regpass:`, which
shadow-strict raises on) unless both give the same violation, backward joins, source snapshots and the sharing
between them, loop-head setters and fixed-point verdict. It costs about three times the walk.

## Build and tests

`make stallwalk-native` (or `make native-libs`) builds `target/release/libstallwalk.so` (`.dylib` on macOS) with
`cargo build --locked --release`. The crate has no dependencies, is its own Cargo workspace and builds with
opt-level 3, one codegen unit and thin LTO. `scripts/native_libs.py` checks that it loads with its stamp, and
`python3 sass-isa/tools/stall/native_smoke.py` proves a deployed tree, as [NATIVE_WALKS.md](NATIVE_WALKS.md)
describes. The Rust unit tests (`make native-tests`, or `cargo test --release` in the crate) cover the FFI's
rejection of a null handle, early refusals and `back_equal`.

## Environment

- `SASS_NATIVE_WALK`: unset or `1` (the default) runs both walks natively when the library loads, is stamped and the
  call is one the Python speed paths take, and Python otherwise. `0` is the off switch, `auto` is the same as `1`,
  and `shadow` and `shadow-strict` run both and report or raise on a difference.
- `SASS_NATIVE_WALK_LIB=/path/libstallwalk.so` names the library instead of
  `sass-isa/native/stallwalk/target/release/libstallwalk.so`.
- `STALLWALK_REGPASS_CHECK=1` checks each register-only pass against a full one, as above.
- `STALLWALK_PROF=1` prints on stderr where each native walk's time went: packing, the rounds, the floor callbacks by
  kind, and a repair walk's passes, register-only passes and rows walked.
