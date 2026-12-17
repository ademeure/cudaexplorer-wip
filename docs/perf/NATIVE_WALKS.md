# Native cfg walk for verify_barriers, and native sass_rw

Two Rust twins of the barrier verifier's Python run by default. `sass-isa/native/cfgwalk` (`libcfgwalk`) is
verify_barriers' control-flow-graph walk, `_cfg_walk` in `sass-isa/tools/stall/verify_barriers.py`, loaded by
`sass-isa/tools/stall/cfgwalk_native.py`. `sass-isa/native/sassrw` (`libsassrw`) is `sass_rw.classify` and
`sass_rw.operand_roles`, loaded by `sass-isa/tools/stall/sassrw_native.py`. In both cases the Python stays the
reference and answers every call the library cannot or will not answer. This note covers only the speed path. The
scheduler's stall walks follow the same pattern and are described in [NATIVE_STALLWALK.md](NATIVE_STALLWALK.md).

## Why the cfg walk is native

The Llama-1B decode megakernel's strict cfg walk took 8 s in Python on a Linux server, after a constant-factor pass
that had already brought it down from 22 s, while the ktime build that runs it needs well under 10 s in total. Reuse
across calls measured weak, because the edit adds NOP pads and exit blocks inside the persistent loop, so most of the
loop's state changes between calls. The native walk takes that walk to about 0.6 to 1 s, with byte-identical records.

## What moves and what stays

**Native** is `_cfg_walk` from the entry worklist to its refusal records:

- `_cfg_sim_block` with its retire step and per-key cover windows (`_cfg_unmarked`), the touch index (`_Touchable`),
  `_cfg_unsb_push`, `_exit_uniform`, and `_shared_store_sync` with its STS holds (`_sts_hold`);
- freeze, thaw and the de-duplication of frozen states, and the widening join (`_CfgJoinAcc`);
- the visit cap and `cfg-truncated`;
- the refusal records `transfer-unresolved`, `cfg-unresolved`, `call-depth` and `call-unresolved`, with the events
  each leaves unmet;
- emit's de-duplication, in which a later path's HAZ record replaces an INFO record for the same hazard.

**Python** keeps everything before the walk (classification, the metas, the linear scan and the local rules,
`_cfg_build`, `proven_landings`, `_split_blocks`, `unknown_transfers`, `_landing_scopes` and every per-arch table)
and turns the native records into `Hazard` tuples in the same order.

## Binding

The crate is a cdylib with no dependencies, in its own Cargo workspace, built with opt-level 3, one codegen unit and
thin LTO. It exports:

    cfgwalk_run(int64 sections, names, -> records, strings)  0 ok, <0 refused or panicked
    cfgwalk_free(...)                                         frees the outputs
    cfgwalk_abi() -> u32                                      the packed layout's version (4 today)
    cfgwalk_ref_sha(char out[64])                             the stamp of the Python it ports
    cfgwalk_src_hash(char out[64])                            the hash of the sources it was built from

`cfgwalk_native.pack` builds one flat int64 array of sections (`_SECTIONS`, the crate's `S_*`) plus a names blob for
the root and register names. The output is 13 int64 per record plus a string blob.

### Data layout

Python precomputes everything per call, and Rust only reads it:

- **Interned ids.** Roots, groups, queues, guard strings and register names are interned. Registers are numbered in
  name order, so a `sorted()` on names becomes a sort on ids, which the overflow summary needs. Each guard id carries
  its negation's id, its predicate bit and its never-runs, may-skip and `UP` flags. Each register carries its
  uniform flags and its register class.
- **Per row.** The control fields, root, group and guard ids, the reads, writes and read registers (CSR), the
  predicate-write mask, the lane range, the DEPBAR parse, the CTA-sync facts, the flags the block machine reads, the
  opcode token and the call target. The packer decides which plain `BAR.SYNC` completes the STS holds
  (`bar_sync_completes_sts` for the arch and the row's stall), so the crate holds no per-arch set.
- **Per id or pair, from the live module tables at call time,** so a patched table or a forced `CFG_*` constant
  reaches the native walk: queue flags, the `_completes_after` admissions, the fixed-latency roots, the `_war_elided`
  table, the `CFG_*` constants, `UNSB_CAP`, `UNSB_READ_DISJOINT_KEEP`, and a `war_floor` matrix over the root pairs a
  walk can meet. The packer builds that matrix with `war_floor_of` over each root's `war_labels`, taken once per
  root, and a pair it did not fill refuses.
- **Graph.** Block starts and ends, the edges with their class ids (CSR), the charge per class, the entries, the
  jump-table landings and the scopes the unmet events are read against.

### Exactness rules the port keeps

- BFS order, with visited states keyed by (block, frozen state, return stack).
- The exact-join count and the `CFG_JOIN_AFTER` switch to widening joins.
- The visit cap, `max(CFG_MAX_VISITS, blocks * (CFG_JOIN_AFTER + 16))`, computed with saturating arithmetic where
  Python's integers would not wrap (`bfs.rs`).
- The freeze de-duplication keeps the latest duplicate.
- Sequence order (`_cfg_seq`: a read queued just before its own write takes the write's sequence number) for the
  order a row touches events in and for the retire windows' bisection.
- Join order by (position, kind), first seen first on ties, with `R < W` as strings compare.
- Record order is first discovery, with the HAZ-replaces-INFO rule above.

A frozen state is a canonical struct with a precomputed hash, so equality is exact.

## Versioning and fallback

The cfg walk has its own loader in `cfgwalk_native.py`, built on the helpers of `native_lib.py`.

- **What the port covers.** Four declarations in `cfgwalk_native.py` say what the Rust follows. `PORTED` is the
  functions and classes it re-implements, plus `war_floor`, whose matrix the packer builds from its two parts.
  `PACKED` is what the packer reads from verify_barriers live, per call. `PRE_WALK` is what `_cfg_walk` reads before
  either walk runs. `BAKED` holds the constants the Rust keeps as literals, and native runs only while each still has
  its value. No test in this tree checks these lists against the code, so a new helper called from a ported function
  must be added by hand.
- **ABI.** `cfgwalk_abi()` must equal `cfgwalk_native.ABI`.
- **Port stamp.** `cfgwalk_ref_sha()` must equal the sha256 of the `PORTED` objects' syntax trees
  (`native_lib.canon_source`). An edit to a comment, a docstring or the line wrapping keeps the stamp, because the
  syntax tree has none of them, and any code edit switches native off until the port follows.
  `python3 sass-isa/tools/stall/cfgwalk_native.py --write` records a new stamp in the crate's `REF_SHA`.
- **Stale library.** The crate's `build.rs` hashes every `src/**/*.rs` file (SHA-256 over each file's path, length
  and bytes, in path order), and the library carries that hash. Where the checkout has the crate,
  `native_lib.src_hash` computes the same hash, and a library built from other sources refuses without an ABI bump.
- **Live check at each call.** Native runs only while every `PORTED` attribute of verify_barriers is the stamped
  object with the same code and defaults, each is verify_barriers' own code (its file, its globals, no closure, no
  wrapper), and every `BAKED` constant holds. The check runs again after the walk, so a patch that lands mid-call also
  refuses.
- **Caching.** Each load's answer is kept per process, a stale library's refusal included, because that check reads
  and hashes the ported sources (about 0.24 s, per the loader's docstring) and would otherwise run on every walk. The
  exception is a refusal made under a test's patch of a ported helper, which is decided before any source is read
  and is not kept, so it ends with the patch.
- **Errors.** A Rust panic is caught at the FFI boundary (`catch_unwind`). A refusal (an unfilled `war_floor` pair,
  an `UNSB_CAP` that leaves no event to fold), a packing failure or an integer past plus or minus 2^40 returns a
  negative code or raises `Refused`. In every case the Python walk runs that call.
- **Lookup.** `VB_NATIVE_LIB` overrides the path, and otherwise
  `sass-isa/native/cfgwalk/target/release/libcfgwalk.so` (`.dylib` on macOS) is used. No library means Python runs.
- **Logging.** The first refusal of each kind is logged once per process to the logger `sass_sched.native_walk`,
  never into a reply. That logger carries a `NullHandler`, so a CLI with no logging of its own prints nothing. A stale
  library is also said once on the process's own stderr, because Python then runs the walks 2 to 3 times slower and a
  slow walk shows no other sign.

With `VB_NATIVE_WALK=0`, verify_barriers imports neither `cfgwalk_native` nor `ctypes`. Because verify_barriers
classifies through sass_rw, that switch also turns libsassrw off while `SASSRW_NATIVE` is unset, and regflow's
`REGFLOW_NATIVE=0` does the same for the regflow passes. `SASSRW_NATIVE` is the finer switch for libsassrw alone,
and when it is set it decides on its own.

### Shadow runs

`VB_NATIVE_WALK=shadow` runs both walks and compares the records, every field in order, types included. The rest of
the `verify_barriers` return (the local rules) is computed once and shared, so the full return differs exactly where
the walk's does. A difference goes to stderr with a repro pickle under `$TMPDIR`, a native refusal is counted
(`cfgwalk_native.STATS`) and reported once per reason, and the Python records are returned. `shadow-strict` raises on
a difference, and on a refusal that is not by design (anything but a patched helper or table, or an input past the
bound).

## Build, deployment and the smoke check

`make cfgwalk-native` (or `make native-libs`, which builds every native library the Python loads) runs
`cargo build --locked --release` for the crate. `scripts/native_libs.py` is the one list of those libraries, and it
loads each through its own loader and says when one does not load with its stamp. The studio image
(`studio/cloud/app.py`, `NATIVE_LIBS`) builds every library on that list. The KernelBox images ship libsassrw but not
libcfgwalk or libstallwalk (`studio/kernelbox/python/kernelbox/modal_shared.py`, `NATIVE_LIBS`), so the walks run in
Python there. `extra-tests/core/test_native_lib_lists.py` holds the Makefile's and the studio image's lists to
`scripts/native_libs.py`.

`python3 sass-isa/tools/stall/native_smoke.py`, run in a service's environment, proves a deployed tree. It compiles
the plain-CUDA demos in `studio/kernelscope/demos/starting` for each arch, runs `fill_partial` with a seeded 70 % of
the rows pinned (which runs repair_schedule, verify_kernel and verify_barriers) and verify_barriers on the words as
written, and compares the native and Python answers field by field. It fails when a library is missing or stale, when
either walk answers nothing with the knobs as the environment has them, when libsassrw answered no call with those
knobs in the run or earlier in the process, or when an answer differs. The scheduler keeps each text's
classification across kernels and knob settings, so the smoke's Python run may reuse classifications the native run
made. The smoke therefore proves that the libraries load and the walks agree, and the parity of classification itself
rests on the shadow runs. `extra-tests/isa/test_native_smoke.py` tests the smoke.

The Rust unit tests (`make native-tests`, or `cargo test --release` in the crate) cover the freeze de-duplication,
the age cap and thaw round trip, and the join order and its idempotence.

## Environment

- `VB_NATIVE_WALK`: unset or `1` (the default) runs the cfg walk natively when the library is present and stamped,
  and Python otherwise. `0` is the off switch, `auto` is the same as `1`, and `shadow` and `shadow-strict` run both
  and report or raise on a difference.
- `VB_NATIVE_LIB=/path/libcfgwalk.so` names the library instead of
  `sass-isa/native/cfgwalk/target/release/libcfgwalk.so`.
- `CFGWALK_PROF=1` prints the native walk's timings on stderr.

## Native sass_rw: classify and operand_roles

libsassrw is the Rust twin of `sass_rw.classify` and `sass_rw.operand_roles`. It also holds the synth tier (the
`rw_synth` artifact's tables) as a compact image mapped from a file, so a process does not keep the tier as a large
dict of dicts. The Python classifier (`sass_rw`, `sass_rw_rules`, `sass_rw_roles`) and the Python load of the
artifact stay the reference, and Python answers every row and every artifact the port refuses. The image format is
described at the top of `sass-isa/native/sassrw/src/format.rs`.

### Build

`make sassrw-native` builds `target/release/libsassrw.so` (`.dylib` on macOS). Unlike the two walks' crates it has
four dependencies from crates.io (flate2, memmap2, rustc-hash and serde_json), pinned by its committed `Cargo.lock`,
which Cargo fetches on the first build. It has no `build.rs`: `lib.rs` embeds its own sources with `include_bytes!`
and computes a 64-bit FNV-1a hash of them (`SRC_HASH`), which `sassrw_native.expected_src_hash` recomputes from the
crate's `src` folder to spot a stale library.

### Who does what

- **Rust parses and builds.** `sass_rw.load_synth` reads the artifact's bytes and hands them to the library
  (`srw_store_build_artifact`, gzip chosen by the path's `.gz` suffix). Rust accepts only what Python's `json` and
  `gzip` read the same way and refuses the rest: invalid JSON or trailing data, an entry that is not exactly five
  integers or the six-key object with a `conf` of 1.0, a duplicate spec key or posset, or a `barrier_keys` or
  `source_forms` value of another shape. A refused artifact goes down the Python path whole.
- **The audits stay Python's.** The narrowing and source-form audits run over the image's tables before the image is
  cached. In `shadow` and `shadow-strict`, every cold build is also compared table by table with Python's parse of
  the same bytes.
- **The cache.** An image is stored as `$XDG_CACHE_HOME/cudaexplorer/sassrw/<sha256 of the artifact>-<the library's
  source hash as 16 hex digits>.srw` (under `~/.cache` when the variable is unset), so two checkouts with different
  libraries keep two images. Its header names the library that built it and a digest of the whole file, and an open
  refuses another version, another builder or a digest that does not match, so the image is built again. An image
  that cannot be written stays in memory and still serves. After an image is stored,
  `artifact_io.image_cache_sweep` sweeps the image folder by the fast-load sweep's limits. It never follows a symlink
  out of that folder, and a folder whose own name is a symlink is not swept at all, so such a folder grows until it
  is cleaned by hand.
- **The mapping.** An image is written read-only (mode 0444 less the umask) under a temporary name and only ever
  replaced by a rename, and nothing opens an image for writing.

### When the port answers

The library loads only with its ABI (`sassrw_native.ABI`), when its source hash matches the crate's `src` on disk,
and when it carries the `REF_SHA` of the Python it copies (`python3 sassrw_native.py --stamp` prints it, and
`--write` writes it into the crate after a port). At run time a flag per watched module (`MODULES_OK`) and
`RULES.intact` turn the port off while a watched name or a rule is patched. Nothing else about the Python is checked
at each call, because comparing each ported function's code and defaults at each call measured 12 % of the path's
time (a benchmark of 2,880 texts a pass, three runs, on a Linux server), so it was taken out (see the limits below).

The port hands a row to Python when it is a learned-tier row, a misaligned spec, text outside its
domain (non-ASCII, or a register number it cannot hold), or a guess that `SASS_RW_ALLOW_GUESS` does not allow. A
failed native call gives Python's answer, is reported once, and raises in shadow-strict. An explicit
`SASSRW_NATIVE_LIB` that does not load is an error rather than a fallback.

### Stated limits

The guards exist to catch a library that no longer matches its source, not a process that edits itself on purpose.
Nothing in the repository does any of the following, and none of them is detected:

- Data reached behind a read-only view. The MMA width memo an image installs is a read-only mapping, but its backing
  dict can still be reached, through the other operand's `__eq__` in a comparison or through `gc`.
- A write that goes around a table's own writers, such as `dict.__setitem__(RULES, ...)`, which `RULES.intact` does
  not see.
- A write into a watched module's `__dict__` that goes around `setattr`, such as `vars(sass_rw)["rw_key"] = f`.
- The code or the defaults of a ported function changed in place after the load (`__code__`, `__defaults__`,
  `__kwdefaults__`), because the stamp reads them once, at the load.
- The code or the defaults of a function inside `sass_rw_rules` or `sass_rw_roles` changed in place at any time,
  before the load too. Those two modules are stamped whole from their files on disk and watched by name only.
- A method of `RW` replaced or added on the class after the load. The watch sees a rebinding of the name `RW`, not a
  write into the class.
- A method that `@dataclass` generated for `RW` replaced, before the library loads, by a Python function compiled
  from text other than the module's file with the same defaults.
- `sass_rw` imported or reloaded on one thread while another thread loads the library for the first time. The other
  thread can still publish what it found against the earlier import.
- An image whose bytes were changed and whose digest was then recomputed. The digest catches an accident, not an
  attacker.
- A mapped image truncated or rewritten in place, by root or after a `chmod`, which can end a reader with SIGBUS as a
  shared library truncated under a running program would. A write after the open is not seen either, because the
  digest is checked only at the open.

### Environment

- `SASSRW_NATIVE`: unset runs classify and operand_roles natively when libsassrw loads, except under
  `VB_NATIVE_WALK=0` or `REGFLOW_NATIVE=0`. `1` asks for libsassrw whatever those say, `0` runs Python only and never
  imports `ctypes`, `auto` falls back to Python when the library is unavailable, and `shadow` and `shadow-strict`
  report or raise on a difference.
- `SASSRW_NATIVE_LIB=/path/libsassrw.so` names the library instead of
  `sass-isa/native/sassrw/target/release/libsassrw.so`, and refuses loudly when that file does not load.

The Rust tests in the crate (`cargo test --release`) cover the image's checks, the parse contract and classify with no
store.
