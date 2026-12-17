# core: `rsi_core`, the shared foundation

`rsi_core` is the package that every other part of CUDA Explorer imports. It holds where each part of the
repository is, sha256 and atomic writes, the arch fleet, the SASS control-word layout and text forms, the
child-process memory cap, the env registry, the KernelBox MCP client, and a few shared domain rules. It
imports only the standard library at module level. Its two third-party uses, the `mcp` SDK and `digest`'s
`blake3`, are imported on first use. Nothing is resolved or read at import time, except the toolkit names
that `rsi_core.toolkit` reads once ([The toolkit epoch](#the-toolkit-epoch)).

The module table, pitfalls and how the rest of the repository imports the package are in
[docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md), and the rules every session needs are in
[AGENTS.md](AGENTS.md). This file is the reference for the rules behind a few modules.

## Atomic writes (`rsi_core.io`)

Every module that publishes a whole file writes it through `rsi_core.io`, and the atomic-writer lint of
`make lint` ([Run the repository lints](../docs/development.md#run-the-repository-lints)) refuses a module
that pairs its own temp file with a rename. Hand-written versions of this pattern tended never to flush,
to share a fixed `path.tmp` name between concurrent writers, and to each have their own idea of permission
bits and symlink safety.

Pick the entry point by how the bytes arrive:

| The bytes come from | Use |
|---|---|
| memory, in one piece | `atomic_write_bytes`, `atomic_write_text`, `atomic_write_json` (the exact bytes of `json_bytes`) |
| code that writes a file object (json.dump, gzip, pickle, a copy) | `with atomic_open(path) as f:` (`text=True` for text) |
| a tool that writes by name (a compiler, sqlite, h5py, numpy) | `with atomic_path(path, suffix=".npz") as tmp:` |
| several files that must be flushed together and renamed later under a lock | `stage_files` and `put_in_place` (the KernelScope save path) |

What every one of them guarantees:

- A reader sees the old file or the new one, never a mix. The temp is
  `.<name>.<12 hex>.tmp` in the target's directory (or `tmp_dir=`), made
  with `O_CREAT|O_EXCL|O_NOFOLLOW`, so a planted symlink is refused and two
  writers never share a temp; `os.replace` then replaces a symlink at the
  target rather than following it.
- `fsync=True` (the default) flushes the bytes before the rename, so a crash
  or power loss leaves a whole file. Turn it off only for a file that can be
  rebuilt (a cache, a derived catalog) on a hot path.
- `fsync_dir=True` makes the rename itself durable. Inside a `dir_syncs(...)`
  block the directory syncs are deferred to the block's end, one per
  directory, which is what the KernelScope save path does; write only to the
  block's filesystem there.
- Permission bits: `mode=` sets them exactly, `keep_mode=` keeps the rwx bits
  of the file being replaced, otherwise `create_mode` minus the umask. The
  temp is born with the final bits plus the owner's read and write (so a tool
  can reopen a 0444 file's temp), never wider for anyone else, so a 0600
  secret is never readable in its temp. (mkstemp and NamedTemporaryFile gave 0600; plain
  `open()` gives 0666 minus the umask: a migration keeps whichever the old
  code produced.)
- `before_replace=` runs after the flush and before the rename, and a raise
  there publishes nothing (KernelScope's operation budget). `overwrite=False`
  links the file into place and never replaces an existing one.
- An exception inside the block removes the temp. A writer killed between
  creating its temp and renaming it leaves one dot-file; `sweep_temps(dir,
  older_than_s=...)` removes those (aged by the later of mtime and ctime, so
  a fresh copy that kept an old mtime is safe) and `is_temp_name` recognises
  them for a store's own sweep or a listing that must skip them (`temp_target` names the file a
  temp stands for).
- A temp keeps up to 200 bytes of its target's name, so a reader that parses
  its own names (a holder tag, say) can read them in its temps too.
- `stage_files` uses one fixed name per target (`.<name>.staged.tmp`), which
  the next stage of that target replaces under its caller's lock, so no sweep
  touches it. Fixed temp names are offered for nothing else: two writers of one
  path would take each other's temp.

What stays outside it is listed, each with its reason, in the lint's baseline file: moves and directory
swaps, backup restores, finished tool outputs, symlink swaps, and code that runs where `rsi_core` cannot be
imported (the Modal stalltool image, the CUDA shim, the stdlib-only capture client).

## The MCP transport (`rsi_core.mcp`)

The one way CUDA Explorer talks to a KernelBox MCP server. It resolves the
boundary (env, `~/.config/kernelbox-mcp`, the named registry
`boundaries.json`, the agents in `tokens.json`), keeps one resident session
per (url, token) with a heartbeat, drains finished SSE bodies so the
connection is pooled, retries transients (never a timeout: the tool may
have run), waits out KernelBox's busy answer (an HTTP 503 with
`X-Kbox-Busy` and `Retry-After`, sent before the server read the request)
and sends the call again, and remembers a boundary that proved down for
30 s. Every
failure is a `KboxMcpError` with a `stage`. Importing it needs only the
standard library, because the `mcp` SDK is imported inside the functions that
connect. The `KBOX_MCP_*` names it reads are rows in `env.tsv`.

A billed boundary refuses unless the caller chose it, at the door: `call()`
and `call_once()` check every tool except
`server_status` and `gpu_catalog`, the two read-only answers a caller needs
before it can choose (its backend, its GPU's arch). `boundary_chosen_by()`
says how the next call's boundary was chosen: a selected name
(`using`, `set_default_boundary`, `KBOX_MCP_BOUNDARY`) or a set
`KBOX_MCP_URL`. The installer's placeholder in `KBOX_MCP_URL` chooses only
while no registry entry wins over it (a hosted studio's serve, whose
address is learnt into `KBOX_MCP_CONFIG_DIR`). The registry's `default` and
a URL discovered in the config dir choose nothing. A one-shot caller that
picked the URL itself says how with `call_once(..., chosen_by=...)`.

A call nothing chose first reads that server's `server_status`, every
time, inside the call's own timeout, and goes out only when it names a
`local` GPU backend. Any other backend, or none, refuses at stage
`boundary` with nothing else sent (`unchosen_billed_error`, the words
kbox's `Remote.preflight` uses too). When the status read itself fails,
the error says which call it stood before ("the boundary check before
run_cubin_batch could not read server_status: ..."), and an error reply is
never read for a backend. A chosen call is never asked first. An explicit
`config=` does not choose by itself, so a caller that resolved its
credential under `using(name)` calls under it too. `kbox doctor` and
`Remote` label a boundary with the same answer. `studio/kernelbox/python/kernelbox/compileiq_cli.py`
keeps an MCP session of its own for a campaign, but `rsi_core.mcp` picks its
server, and it calls `refuse_unchosen_billed` before it sends any CompileIQ
tool.

A GPU run KernelBox takes for a process (a `submit_cubin_batch`, or a
blocking verb that answers pending) keeps a GPU busy until it ends or is
cancelled, whether or not that process lives to collect it. So `call()` and
`call_once()` record every such run in the process's in-flight journal
before anything waits for it, and forget it only once KernelBox answers
that it ended (`run_ended`: a batch's envelope, `batch_status` with
`terminal: true`, a pending verb's own reply, or an answered `batch_cancel`)
to the client and token the run went with. A refusal, a reply that did not
decode and a running state never end a run, so the follower or the killer
still cancels it. `journal_label(label, stopped)` labels the runs a context
starts, and its `stopped` token makes a GPU verb refuse before it goes out
and cancels a run that lands meanwhile. `cancel_unfinished(label)` and
`cancel_labels(labels)` cancel this process's own, and a run whose cancel
failed stays recorded for the next try. When the process that will kill
this one hands it a file (`KBOX_MCP_JOURNAL`, an absolute path), each record
is also one appended line there, starting with a newline so a record cut
short never joins the next, with the run's id, its URL, its credential's
fingerprint (never the token) and the headers it went with. A record the
file takes only part of refuses the call and cancels its run. The killer
reads the file a line at a time once the process is dead (`cancel_journal`)
and cancels each run it names over its own connection, as the same client,
with a credential it finds by fingerprint among its configured ones whatever
the offline setting says, because being offline stops new GPU work, never
the cancel of a run already submitted. It marks each answered run done in
the file, so a second pass sends only what is left. An unreadable line, a
run with no matching credential (a token rotated since) and an unanswered
cancel are each reported. One window stays open: KernelBox makes a run's
`submission_id` itself and takes no key the client chose, so a process
killed after KernelBox took a run and before its reply was recorded leaves a
run nobody can name. The file records each GPU verb as it goes out, and the
reader reports one still on its way when its writer died. The journal and the follow loops of a pending run live in
`rsi_core/_mcp_journal.py`, and the relay through a person's browser tab in
`rsi_core/_mcp_relay.py`. Each reads the transport (with its `time` and
`os`) through `rsi_core.mcp` when it runs. `rsi_core.mcp` calls each through
the module and re-exports only its public names.

Boundary configuration lives in `rsi_core/_mcp_boundaries.py`: the offline
and cpu-only settings, discovery, the endpoint and token files, the named
registry and its selection, URL redaction, and `resolve_agent`,
`resolve_boundary` and `resolve_config`. `rsi_core.mcp` re-exports all of its
public names, and because tests in every unit patch those names on
`rsi_core.mcp`, both modules call them there: `mcp` as its own names, and
`_mcp_boundaries` as `mcp.X`. `KboxMcpError` and `stage_hint` live in the
leaf `rsi_core/_mcp_error.py`, which the other transport modules import at
their top. It keeps `rsi_core.mcp` as its `__module__`.

KernelScope's client sits on it and keeps its own policy:

- **KernelScope** (`lineinfo_split.kbox_client`): the probe, catalog and
  capability caches, blob staging, the batch verbs and the priority hint.
  It reads the transport's names on `rsi_core.mcp` when it runs and
  re-exports only `KboxMcpError`, so a test patches a transport name on
  `rsi_core.mcp` itself. A test that fakes the wire patches the
  transport's own seams instead: `dispatch`, `dispatch_list_tools`,
  `call_async` and `open_streams`. It installs its request deadline with
  `set_budget_clock(operation_budget)`.

### Patching the transport in a test

KernelScope's `kbox_client` reads the transport's names on `rsi_core.mcp` when it runs and
re-exports only `KboxMcpError`, so a test patches a transport name on `rsi_core.mcp`
(`monkeypatch.setattr(mcp, "resolve_config", ...)`), never on `kbox_client`, where the name no
longer exists and the patch fails (a plain assignment such as `kbox_client.call = fake` still
passes silently, so use `monkeypatch.setattr`). A test that fakes the wire patches
`rsi_core.mcp.dispatch` (or `call_async`, `open_streams`) itself, or fakes a whole boundary
with `rsi_core/mcp.py:answered_by`, and forgets the down memo with
`rsi_core/mcp.py:clear_down_memos`. A test patches a name on the module that owns it:

| Name | Patch it on | Who sees the patch |
|---|---|---|
| the transport's, with `time`, `os` and `RELAY_MAX_FRAME_BYTES` | `rsi_core.mcp` | each caller that reads it through `mcp` when it runs, the boundaries, the journal and the relay included (a `from rsi_core.mcp import` binding keeps the old object, and kbox_client's own `time` and `os` are its own, patched on `kbox_client`) |
| a public boundary name, such as `resolve_config` or `load_boundaries` | `rsi_core.mcp` | every caller, `mcp`'s own calls and the boundaries' too, which call each as `mcp.X` (a `from rsi_core.mcp import` binding keeps the old object) |
| the boundaries' private state, such as `rsi_core/_mcp_boundaries.py:_process_default` | `_mcp_boundaries` | the boundaries, `mcp` and the journal |
| the journal's own, such as `rsi_core/_mcp_journal.py:_PENDING_POLL_S` | `_mcp_journal` | the journal |
| the relay's own, such as `rsi_core/_mcp_relay.py:RELAY_CANCEL_GRACE_S` | `_mcp_relay` | the relay and the journal |
| a public name `mcp` re-exports from the journal or the relay, such as `relayed` | `rsi_core.mcp` | only callers that read it through `mcp` (KernelScope's), never `mcp`'s own calls |

A test outside core should not patch `_mcp_relay`, `_mcp_journal` or `_mcp_boundaries`, which are private
to core, so it sets the state instead: a relayed worker is `KBOX_MCP_RELAY_FD=<fd>:<pid>`, and a
process default is `set_default_boundary(name)` on `rsi_core.mcp`.

## The pristine-pair waiver (`rsi_core.pristine_waiver`)

An instrumenter (ktime) inserts rows into a compiler schedule and asks the
scheduler of record's verifier to prove the result. The verifier is stricter
than the hardware on some of ptxas's own pairs (three back-to-back
`SYNCS.EXCH.64`, an `F2F` writing its source, a `SHFL` overwriting what three
earlier rows read, a fast-math `MUFU`). Those pairs are in the original
program too, so refusing the edit over them blocks every instrumented build
of such a kernel.

The rule is differential. The caller runs the same verifier on the original
and on the edited program; each blocking hazard is keyed by rule, class,
register and the original pcs of its producer and consumer (`key_of`). An
edited hazard is waived only when:

- its class is a timing pair with a real producer (the RAW/WAW/WAR cover
  records, the SYNCS fast-wait, the fixed-latency `floor` records); never a
  structural unknown (X1-X3, the S2/S3/S5/S6 allocation rules, an S10 depbar,
  a null producer, an encoding or pin-plan record);
- the original program flags the same key;
- the window's kernel rows are the original's, in order, as one straight
  line: no control row but a conditional branch that leaves it (its not-taken
  path is the pair's), the original's own BSSY rows (a BSSY only arms where a
  BSYNC resumes lanes) and its own unguarded BAR rows (one always runs, then
  falls through), besides the BAR of a BAR floor, which may be guarded because
  the floor counts from its issue (at a flow break the branch's own stall
  counts too). ptxas may rest a pair on the BAR itself (a plain
  BAR.SYNC completes an earlier STS's source read, as measured on silicon), so for a BAR strictly
  inside the window neither its own stall nor the spacing from it to the
  consumer may be shorter than the original's (`_bar_gaps`; a BAR floor's own
  BAR is held by the window's spacing, and at a flow break so is the spacing
  past it, `FLOW_BREAKS`; the guards of the pair's own two rows join the
  guard rule whatever their kind); no
  branch target inside; a
  branch literal may move with the rows, its target may not; no indirect
  branch unless a proof resolves it (`Program.resolved`). Every inserted row
  is a clock or uniform move (`INSERTED_ROOTS`) that sets no scoreboard and is
  not on the producer's pipe (an XU producer may rely on in-order completion);
- for a fixed-latency floor pair, no guarded branch leaves the window. The
  pair runs on that branch's not-taken line, so only where the branch falls
  through, and an edit may change where that is: the pair could then run
  where the original's never ran. The waiver does not try to prove that the
  branch decides as before. At minimal-pin the fill's raise fallback pads such
  a pair to the record's own floor instead (sass_sched.partial). It does so
  only when the fill has a reference, the record is a raw, WAR or WAW record
  the walk timed on the straight line (never a contract or path record), and
  no branch target or join point lies after the producer through the
  consumer; otherwise the fill refuses the pair. No other tier may raise the
  compiler's stalls: at sb_scope program (barrier-realloc) the fill refuses
  the pair, and program+stalls re-stalls it. Exact mode's all-pinned law
  window skip, in a mode labelled unverified, still keeps such a pair
  at the original's spacing. A scoreboard record can span an outward branch
  when the edit preserves its decision. Each body of a ktime dual copy can
  set its own predicate if the other body cannot read that write.
- For both floor and scoreboard pairs, each kept branch that can reach the
  pair must still read what the original's branch read. The waiver checks
  this with `_branches_unperturbed`. No inserted write, rewritten
  or removed row, bank move or new path touches the registers and predicates
  a kept control row's inputs are computed from, as the guard rule below asks
  for a guard. A bank move is harmless when the guard and branch checks have
  no inputs to preserve. If a vote or shuffle feeds a branch, an
  inserted control row must preserve the lanes it reads (see "Exit paths").
  Replacing an unconditional branch at its original PC can expose a pair
  even when that branch reads no registers. A branch above the window decides
  whether the pair runs at all. An always-taken `@P0 BRA` hid it from every run of
  the original, so an edit that turns the ISETP setting P0 would run it for
  the first time at a spacing nothing proved. The fill then re-stalls the
  pair. KernelBox's minimal-pin fill asks the same of the window it vouches
  as NVIDIA's own and of the timing law's clamp (`sass_sched.vouch.branches_turned`).
  A floor recheck reads every edited row's registers even if no branch reaches
  the pair. A scoreboard recheck always reads the window and follows guard
  and branch inputs outside it. An unreadable row in either scan refuses.
  The waiver rules out an inserted `STS` as a source of a branch's `LDG` when
  the original loads from writable memory only through `LDG` and its kept
  stores are all `STS`. A spill reload preserves a branch input only if the
  save reaches it on a straight path with the slot and base intact and no
  intervening kept write to the register.
- when the window's guarded rows carry two or more guards, the edit cannot
  change what they read: ptxas may space a pair on a relation between two
  guards, never on one predicate's value alone. So no inserted bank move
  (R2P, UR2UP), no inserted write to the guards' slice that a kept row may
  read unless it stands in for rows whose results ptxas could not know
  (both below), the original rows in order, no new landing among them, and,
  when a guard comes from a lane exchange (a vote or shuffle), no inserted
  control row but those of exit paths (below);
- coverage is no weaker: issue spacing at least the original's, the same
  barriers set, each kernel row's wait mask a superset of the original's.

A known limit: at a flow break the verifier records a floor twice under one
key, to the branch and to the issue after it, and the waiver cannot tell which
record it judges, so it holds both spacings. An edit that moves stall from the
floor's producer onto the branch therefore refuses even when the floor to the
branch still holds in both programs. It fails closed.

Two more cases are judged by their own windows: S5's missing read barrier on
an mbarrier init in a run of inits whose last carries the barrier, waited
before the next overwriter of their sources (`SYNCS_RUN`), or on an unguarded
TMA load (`UTMALDG`) whose first later `UTMALDG` sets an unguarded read barrier,
waited before any row rewrites the first load's operands (`TMA_COVER`, the
CuTe DSL group GEMMs; key class `tma-run`), or on an unguarded tensor-core MMA
(`UTCHMMA`) the same way (`UTC_COVER`, TE's row_col_rht_gemm; `utc-run`; a guarded
row inside either queue's window is kept, at its ends it refuses); and a WAR on a
shared-memory load's address covered by a later load of the same in-order
queue whose write barrier is waited before the address is rewritten
(`MIO_COVER`; predicated-off setters cover too), or a bulk L2 prefetch's URs covered by a later
prefetch's waited read barrier (`BULK_PF_COVER`).

An S7 on a wait the scheduler adds to a kept row is a new pair and refuses
(TE's quantize_gated_mxfp8: a flush right after an mbarrier invalidation,
which ptxas waits two rows later). Every waived pair keeps the waits ptxas
wrote; an edit may only lengthen its window. Dropping or moving the added wait
would let ptxas's rows run before the invalidation lands, and whether they
may rests on the addresses they read, which an edit can change anywhere in the
program. An S7's key names no scoreboard, so the line rule also
refuses one whose waiting row gained a wait on any scoreboard the setter arms:
that wait is the fast wait itself.

Anything else refuses. `differential` returns `(refused, waived)`; the
caller reports every waived pair as a warning and runs `recheck` on the words
that ship.

**Exit paths.** A lane exchange reads the lanes that run it together, so an
inserted control row that moves lanes could change what a kept vote or
shuffle sees. The rows of an exit path move no lane among the original's rows
(`_exit_paths`): every path from them ends at an unguarded EXIT through
inserted rows only, none of which meets other threads (a barrier, WARPSYNC,
BSSY, BSYNC, BREAK; `_exit_only`, on the edited CFG with the BSYNC resume
edges). Each edge onto one carries only lanes the original ends at once: a
kept edge onto a kept unguarded EXIT, a fall from straight inserted rows
whose kept row falls onto such an EXIT in the original, or the taken branch of
ktime's counted exit site (`_counted_sites`). A site ballots the lanes its
kept `@g EXIT` ends, removes them from the remaining lanes (one entry
`VOTEU.ANY URr, UPT, PT` sets URr) and branches to the exit block only when
none remain, so every live lane is then leaving, however the warp's groups
interleave. A lane on an exit path runs no kept row but its EXIT, so no kept
lane exchange counts it, as for a lane that left. A program with a reachable
row that may go anywhere has no exit path.

**Inserted writes.** An inserted write to the slice refuses unless no kept
row can read it. The edit's own liveness decides first (inserted rows pass
sources on only through a live result; private stores pass none). A write it
calls live is still dead where it sits in the original (`_dead_at_point`):
lanes enter its straight run of inserted rows only by falling from the kept
row a above it (or at launch) and leave only into the kept row b below it or
onto an exit path, and the register is dead at b in the original. The edit
keeps the original's paths and rows, so no kept row reads that value as the
register, and the value must reach none another way (`_derived_out`): not
through an inserted row that copies it into a register a kept row reads where
that row sits, nor through memory or other lanes (an unclaimed store, an
atomic, a lane exchange). A
uniform register is warp-wide, so it counts as dead only when no kept row
reads it or the run is the launch's, before the warp can split, and an inserted
row that writes one a kept row reads passes its sources on, since a diverged
sibling group may read it on a path this thread's liveness never walks.
A known limit: the guard slice follows registers, not memory, so a
write a kept store carries to memory, or an unclaimed inserted store, can reach
a guard through a kept load unseen. ktime's stores are claimed private and its
registers are dead by regflow, so ktime does not reach it; an inline SASS block
or a KernelBox edit that stores, or writes a register a kept store reads, can. A run nothing
enters, after a trap that never returns, runs on no path. Another known limit:
a deleted loop that some lanes never leave, because it tests a
value it never changes (the thread index, say), tells ptxas that every lane
past it passed the test, and the guard rule does not count a deleted test. The
original hangs on those lanes, so only an edit that removes a loop which never
ends reaches it.

**Stand-ins.** An inline SASS block compiles first as a marker region: a loop
of a misaligned shared load, which gives the block's outputs, shared stores and
a clock test. The block's rows then replace the whole region. ptxas could not
know the values the region hands on, so any relation it drew between two
guards holds whatever those values are, and it still holds for the values the
block computes instead. So the guard rule counts neither the writes of such a
run nor the region's (`_opaque_excused`). A run of inserted rows qualifies when
all of these hold:
- lanes enter it only by falling from the kept row above it and leave it only
  into the kept row below it;
- every original row between those two kept rows is gone, and the original
  entered those rows only from the row above and left them only into the row
  below;
- no row of the run moves control, writes or orders memory, or synchronizes;
- every register the run writes that a kept row may read past it (and every
  uniform register it writes that any kept row reads) is one the region left
  live;
- the region is a marker region. Its only memory rows are constant loads and
  marker accesses (`_marker_access`): shared loads and stores of whole
  registers at an immediate offset of 1 mod 4 from a base that every path sets
  to zero, which every marker has and at which no aligned access of the kernel
  starts (the rule rests on ptxas never forwarding a store into a load it only
  overlaps), and no two marker accesses share a byte (`_markers_overlap`:
  markers sit four bytes apart whatever their width, so a wide one reaches its
  neighbour, and two loads of one word return equal values; two stores may
  share bytes). The region may also hold unguarded CTA barriers
  (`MEMBAR.SC.CTA`, `_MARKER_FENCE`), which a block's `fence` option puts at
  both ends of the marker code and which are deleted with that code. A barrier
  orders the marker accesses and returns no value, so it tells ptxas nothing
  about the values the region hands on; other barrier spellings stay memory
  rows. Its branches decide only on values it makes itself on every path to
  them, from the clock and immediates alone through moves and integer
  arithmetic (`_EXIT_ARITH`), never a constant-bank operand (bound or
  bindless), another special register or other machine state
  (`_exit_reads_unknowns`: the marker loop tests the clock).
  On every path through it, each register it left live was last written by a
  marker load or a clock or timer read (`_opaque_def`). A guarded write ends no
  path, except a marker load under the lane guard (`_lane_guarded_marker`):
  the glue moves the lane mask into each value a block hands on and
  then loads the marker under `@p`, with p a test that the lane's `SR_EQMASK` is
  not zero. A running lane's own bit is set in its mask, so p holds in every
  lane that runs and the load always overwrites the move. The rule proves p
  from every write that may reach the load: `ISETP.NE[.U32].AND p, PT, m, RZ,
  PT`, with every write of m that may reach it an `S2R` of `SR_EQMASK` or a
  register copy of one (`_lane_mask`), or a PLOP3 that copies such a predicate
  by its truth table.

A load ptxas could relate to a store (an aligned address, a base that may not
be zero, or an overlapping marker store), a loop whose exit tests the loaded
value, a register from before it or one a kept row can read again (a lane id),
or a deleted store a kept load may read would each let ptxas know something
about the values, so none qualifies. A block with a 64-bit or wider `out` or
`inout` binder therefore gets no stand-in, because that binder's load shares
bytes with its own echo or store, and nor does a wide `in` binder followed by a
binder that loads. The guard rule judges such a block as before. A wide `in`
binder followed only by stores keeps the stand-in.

A register the region left live that the run does not write keeps its value
from before the region, which the original also allowed there. A known limit:
the rule trusts that the kernel itself reads no marker's bytes, so a kept byte
or half-word load of a marker's offset, or a kept access through a base
register that is not 4-byte aligned, could read what a dropped marker store
wrote. Only a kernel written to read the markers' scratch bytes does that.
Another: every lane's marker load reads the same address, so ptxas may treat
the value as warp-uniform (an `R2UR` of it). A block that writes a lane-varying
value there breaks that kernel whatever its schedule, and a compare run shows
it, so the rule does not check that the block keeps a uniform value uniform.

**The scheduler's liveness, on trust.** The waiver's own reading of the
original is coarser than regflow's, the liveness ktime picks its registers
with. It reads an atomic's destination as a source, a 64-bit write such as
`IADD.64 R42` does not kill R43, a callee's RET returns to every proven
continuation (regflow's summary of a leaf callee is exact per call site), and
a `@!PT` branch may be taken. Wherever its own reading calls a register live
at the point, whatever the reason, the original's `Program.sched_live_in`
(regflow over sass_sched's CFG, read with the waiver's R/W tables) decides
there under the same rules, including what `_derived_out` carries. The waiver
takes it on trust, and says so: the verdict's words name how
many inserted rows rest on it, its detail lists them (`sched_liveness_rows`),
and ktime's warning and KernelBox's `sched-waived:` line repeat it. Without
that field, or when regflow cannot say, those writes refuse as before. On the
Llama-3.2-1B megakernel's direct capture, the edit's liveness called 105 of
the inserted writes to the pair's guard slice live: 16 are dead by the
waiver's own rules and 89 by regflow's.

Register reads and writes are never parsed from text here: the caller hands
in `Program.rw` from the schema's own data (sass-isa `sass_sched.row_rw`), and
a row it cannot read refuses every pair resting on it. A CALL to a callee
outside the rows reads and writes every register; a `@!PT` row writes
nothing.

`Program` fields: `pcs[k]`, the row's pc in the original program (None for
an inserted row); `addrs[k]`, its address in this program's frame (default
`pcs`, else 16 per row); `stall`, `wbar`, `rbar` (7 = none) and `wait` (6-bit
mask), the control word as it ships; `resolved`, `{row: landing rows}` for
proven jump tables, RETs and the BSYNCs the scheduler pairs (any other row
named there refuses the program; an unpaired BSYNC resumes at every BSSY of
its register); `noreturn_traps`, the traps the scheduler proves never return
(any other trap falls through; an edited program's are its original's, by pc,
`inherited_traps`, since rows inserted after a trap hide the layout the proof
reads); `return_defs`, `{row: CALL row}` of the
return-address bakes the scheduler proves, which may move with the rows;
`sched_live_in`, above (sass-isa `sass_sched.retaddr.waiver_facts` and
`regflow.liveness.live_in_names` supply them);
`inserted_write_dead`, every inserted write is dead where it sits;
`inserted_stores_private`, every inserted store writes memory no kept row
reads (default False: an inline SASS block or a kbox edit may store to the
kernel's own memory); `rw`, the row reading. A program is not edited once
judged: its whole-program facts (landings, guard slices, the inserted rows'
live writes) are found once and kept on it, so judging many pairs costs one
scan of the rows, not one a pair.

The copy image (`copy_image`): ktime's dual layout appends a verbatim copy of
the body, whose rows are all inserted, so the copy's twin of a compiler-own
pair would never be waived. The image gives each copy row that faithfully
clones the original row `copy_of` names (an inserted row, the map injective,
the pristine row's text but for `.reuse` flags it drops, a relative branch's
target the copy of the original's target) that row's pc, and every other row
none; `judge` and `recheck` then run on it unchanged. The image never carries
`inserted_write_dead` or `inserted_stores_private`; `image.copy_unmapped` says
why a named row did not map.

What a recheck reads (`pair_window`, `guard_slice`, `PLACEMENT`): an
instrumenter placing rows around a waived pair keeps out of the rows the
recheck inspects for it (the window its waiving branch computed: the line's
producer through its consumer, a queue cover's producer through the cover's
wait, an S5 run's init, TMA load or MMA through its cover's wait) and writes
no register of the pair's guard slice (the slice the guard rule computed).
Both come from the judge's own run, so they cannot drift from it; a waived
pair whose branch named no window raises rather than answer no rows. They are
necessary, not sufficient: the recheck also reads the whole program
(`PLACEMENT` lists what else a placement must meet), and the recheck of the
placed program, and of the words that ship, stays the authority.

## Accepting the compiler's own pairs (`rsi_core.pristine_waiver.accept_pair`)

The waiver above proves a pair differentially, so it declines many pairs of a compiler row with itself:
a window that is not one straight line, a guarded branch that leaves it, a loop back edge. Beside it
stands a second rule, which is the default route for inline SASS. It rests on one fact: ptxas's spacing
is NVIDIA's spacing, so a compiler row keeps it whenever the patch leaves the row and every path to it
as ptxas wrote them. An edit never goes below NVIDIA's spacing that way, even where a floor the
scheduler holds is higher than what ptxas wrote.

`inline_sass/patch.py` always passes the hidden flag `--sched-accept-pristine-pairs` to its own
apply-project. No `inline_sass` key, MCP input or field of a request reaches it, and a text edit
(`sass_textedit`) passes it in the one case under "A text edit of the serve's own compile" below, so
every other text edit keeps its gate. The rule judges the records the waiver
did not pass: a floor pair, a scoreboard record, a keep-barrier record, and a one-row record such as
S5. The fill calls it from `sassedit/sched_waiver.py`, and a kernel with copy rows (the timing build's
duplicate of its own rows) does not get the rule, and its refusal says so (a keep-barrier record of such
a kernel refuses, because only the rule judges one).

The pairs this rule accepts rest on the compiler's schedule. They are accepted on the compiler's
authority and are not proven by the verifier. The reply says so in `sched.accepted` and a
`sched-accepted:` line, with each pair's rows, registers, spacing and floor. The build carries no
`unverified_schedule` marker, because this is the normal route. `sassedit/apply.py`'s
`_why_not_verified` still keeps such a build out of the verified store, because nothing proved those
pairs.

### A text edit of the serve's own compile

A text edit gets this rule, unchanged, only when all of these hold, and otherwise refuses as before:

- The preset that runs is `conservative_edits`, the mode that is strict about the edit's own rows and
  takes ptxas's rows as ptxas wrote them. No other preset arms the rule, and neither does an edit whose
  changed rows are all pinned (its words are the person's, whether it runs `exact` or the preset it
  names) or an edit of one `function`.
- The caller proves the input is ptxas's output. `textedit_cubin(..., input_compiled=True)` is that
  proof, and only KernelScope's serve sets it (`serve/textedit.py:compiled_input`): the edit base is the
  kernel's own compile, with no inline SASS apply and no earlier patch under it, the kernel is not an
  import, and the build's artifact names the very bytes being edited by their sha256. A raw cubin
  (`kbox sass text-edit`, KernelBox's MCP) never has it, and no field of a request sets it.
- The edit was refused without the rule. The apply runs first exactly as every text edit's does, and
  only after its refusal runs once more with inline SASS's two flags. So an edit that applies today
  ships the same bytes with the same verdict, and a second try that refuses, or fails in any other
  way, answers with the first one's words.

The reply's `sched.accepted` lists the accepted pairs and `sched.waived` the pairs the waiver proved,
one record per kernel, and the page's apply line says "accepted, N compiled". The build stays out of
the verified store, as above.

### The conditions

A pair is two rows of a record, the producer and the consumer. Each condition below is named by what it
guards against.

**The two forms.** The rule asks less of an edit that touched only the regions ptxas could not see
through. An edit is *marker-only* (`_marker_only`) when all of these hold:

- Every inserted run replaces a whole marker region of the original (as "Stand-ins" defines one, its
  unguarded CTA barriers included), proven to hide its values from the
  compiler (`_marker_unproven`, where a zero move that gives a marker its base counts only while no row
  the patch kept reads it). The walk that looks for that reader (`_kept_reader`) leaves a callee only by
  the CALL it entered by, as described under "Which rows a pair is judged on". It follows one thread's
  paths, so a uniform register the run itself writes counts as read wherever any kept row reads it,
  because a diverged group of the warp that the walk cannot follow shares it, when the original still
  holds that register past the region (a zero base handed on here, or one the region never wrote in the
  bullet below on what a run hands on), and one it does not hold there is not covered.
- A marker load must start at a different address from every other marker load or store,
  even across regions. Two loads of one word can give the compiler equal values. KernelScope
  assigns separate offsets to the two halves of an `inout` binding. The waiver also checks the
  original listing because it can receive a program without a manifest. A whole-register
  shared access with a marker offset and a base that may be nonzero can reach any marker.
  A load at a store's address can return a known value that kept two guards mutually exclusive
  before the edit. The accept rule still allows wide markers four bytes apart to overlap, on the
  assumption about ptxas under "Stand-ins". The guard rule checks every byte.
- Each run is entered only from the row above it and left only into the row below it.
- No run holds a row that ends lanes (an exit, guarded or not, a kill, a return or a trap) or regroups
  them (a `BSSY`, `BSYNC`, `WARPSYNC`, `BMOV`, `BREAK` or `ENDCOLLECTIVE`). Lanes such a row ends never
  reach a vote below the run, so a kept `VOTE.ANY` there reads fewer lanes than one above did, and two
  rows its results kept apart can run together. The one such pair allowed is the run's own reconvergence
  (`_run_reconverges`, inline SASS bind's rows around a block that may split the warp): an
  unguarded `BSYNC Bk` as the run's last row and one unguarded `BSSY Bk` before it with no control
  row above it in the run, whose target is the row after the run, every branch between them landing after
  the BSSY and no further than the BSYNC, no NANOSLEEP or YIELD that a branch of the run that may split the
  warp reaches (`_splits_lanes`; on an A100 no BSYNC regrouped lanes that had slept apart, and one the lanes
  reach together is admitted, untested), and no row outside the run naming Bk but another inserted run's own `BSSY` or
  `BSYNC` (each lane holds its own Bk, as `BMOV.32 R, Bk` reads it, and ptxas reuses a barrier in the two
  arms of an if). Every lane that enters the run then arms Bk, every way out passes the BSYNC, and the lanes
  leave the run together, as they left the region it replaced. A branch that stays inside the run, such as a block's
  wait loop, is allowed, but a per-lane one (a BRX, or a guard that is neither a uniform predicate nor
  one only unguarded votes wrote, as the `VOTE.ALL P0, P0` a real wait loop branches on) may leave
  lanes apart, because on sm_70 and later only a `BSYNC` or `WARPSYNC` regroups them. So when a run holds
  one, no kept row that reads which lanes run together (a `VOTE`, `VOTEU`, `SHFL`, `MATCH`, `REDUX`,
  `CREDUX`, `ELECT` or a read of the active mask) may be reachable from the run before a kept `BSYNC`
  or whole-warp `WARPSYNC` that must execute (`_split_lanes_meet_vote`). A `BSYNC` regroups only
  the lanes that armed its barrier, so it counts only while the split lanes cannot reach a `BSSY`
  of that barrier first.
- Each run writes no register the original still holds past its region unless the region wrote it too,
  so the run hands on only what the region handed on.
- Every row the patch removed elsewhere is dead (no kept row may read what it wrote), is no control row
  (a removed branch or exit writes no register, yet lanes it sent elsewhere now run on) and, if it
  touches memory, is a marker access.
- The rows the patch kept stay in the original's order, because two kept rows swapped change what a
  third reads.

A marker-only edit left every value ptxas could know as it was, because a marker region's outputs are
opaque loads, so ptxas assumed nothing about them and its spacing holds for any value they take. A pair
of such an edit needs only its guards written by the compiler's own rows (`_guards_kept`). Any other edit
may have rewritten a row ptxas could see through, so it also needs every guard still computed as the
original computed it (`_slice_unperturbed`) and every branch that can reach those rows still deciding as
it did (`_branches_unperturbed`). A pair the compiler knew could not run together, because of a value it
computed, could otherwise run together after the edit changes that value.

**Which rows a pair is judged on.** A path is a run of rows from the producer to the consumer that meets
neither again, and its length is the sum of the stalls of its rows in the patched program. A walk that
enters a callee by a CALL leaves it only by that CALL's return when the callee's RET is proven to return
there (`call_context_step`). A branch keeps the CALLs a walk holds. A RET returns to every return site the
graph gives when the walk holds no CALL (for example it began inside the callee, or it branched in while
it held none) or when the RET is not proven to return to the walk's last CALL, and the walk then holds
none. Past `CALL_DEPTH` (4) nested CALLs, the walk enters the next callee holding none, and the CALL's own
next row keeps what the walk held. A floor record, and an S4 record of
an unscoreboarded read whose floor the verifier found met (`floor-met` and not `held`), is judged on its
two rows and on the rows of its paths shorter than `_FLOOR_FAR_CYCLES`. Two rows that run at least that far
apart meet any floor of the arch's tables whatever the rows between them hold, because every row issues no
earlier than its stall after the one before it, so those longer paths need no check. The exception is a
reader of a group in `barrier_rules.arch_rule_sets`'s `floors_na`, the fp64 D-ops on an arch that throttles
fp64, whose operand reads are queued about 70 cycles: the verifier still notes its record `floor-met`, but
it is judged like a held one (`sched_waiver._queued_read`). Any other scoreboard record, a held source's
and a keep-barrier record among them, is judged on every row of every path, because no cycle count bounds
its window: the verifier flags a held source at any distance, and a load's result may arrive later still. A
fill that shortens a long path of such a pair therefore declines it.

**Compiler's own rows and no new paths.** Every row the pair is judged on must be the original's, in
place, and read as it did (`_same_row`, which lets a branch literal, a RET.REL base or a return address
that moved with the code count as unchanged when it still names the same row). No row of a path may have
a new way in or out: its successors and predecessors must be the original's. A patched region on either
side stands in for the rows it replaced, so a path may meet an inserted run only where the original met
the rows that run replaced. An inserted row the pair is judged on declines it.

**Control words.** A row on those paths keeps the compiler's control word, or that word with a longer
stall or more scoreboard waits (`ctrl.only_waits_longer`). A longer stall or an added wait issues no
earlier than ptxas's own, so the spacing the pair relied on can only grow. Any other change (a lowered
stall, or other barrier, yield or reuse fields) declines the pair. An added wait can still make a record
of its own, a fast wait (S7) inside its setter's window, which the record check below declines.

So "the compiler's words" is exact on a row the fill left alone, and only two kinds of row differ from
ptxas's, both by issuing later. A row within `ACCEPT_SEAM_ROWS` of a patched place (an inserted row, or
the gap a removed row left) may get a raised stall, an added wait, or a cleared `.reuse` hint, since the
operand it reused may now come from a different row. Every other row keeps ptxas's word except that it
may gain scoreboard waits, because the fill keeps every wait ptxas wrote and may add more, never fewer
(`sass_sched/partial.py`, rule O3: input waits are add-only); on the real kernels these were the
`SYNCS.EXCH.64` rows of an mbarrier initialisation. A wait whose scoreboard has already retired costs
nothing, and otherwise it delays the row, so neither kind is ever below ptxas's spacing. Rows whose
non-control bits differ are the PC-relative ones (`BRA`, `BSSY`, `CALL.REL`), which kernelbox
re-encodes so they still name the same rows. The reply lists every raised stall (`sched.raised`).

**One-row records.** A record with no producer (S5, a token row's read scoreboard) guards the row's late
read of its sources. It is accepted when the row is the compiler's own, carries the compiler's control word
under `only_waits_longer`, and every path from the row to a later row that may overwrite one of those
sources is the compiler's, judged as a scoreboard pair of the row and that overwriter (`_accept_one_row`).
A walk for a source stops at the first row that surely writes it, and that pair's paths are only those on
which the source is not surely overwritten before the overwriter (`_pair_paths`). A path past an earlier
sure overwrite belongs to that overwrite's window, which is judged as a pair of its own. A sure write
(`_kills`) is not guarded, writes every byte of the register, and either names it or writes it as a member
of a full-width wide write (an aligned vector load such as `LDG.E.64 R4`, which also writes R5, or an
`IMAD.WIDE` or `UIMAD.WIDE`). A MOV with a byte mask other than `0xf` and a sub-register destination such
as `R6.H1` therefore end no window. So a cover wait the patch removed, a spacing it shortened, a guard it
recomputed or an overwrite it inserted declines the record at any distance, and so does a transfer the
control-flow graph cannot resolve before the overwrite. The verdict names every row of those paths, so the
check of the words that ship reads them all.

**What the conditions guard against.**

- The record itself: a verifier record is the compiler's only when the original's own walk carries the
  same record (rule, kind and register) on the same rows (`sched_waiver._accept_refused`). A record the
  edit made, such as a fast wait that a wait the fill added one cycle after its setter makes, is the
  edit's own however unchanged its rows are. An S6 record names its producer first, as the walk does. An
  overflow summary of a held read or of unscoreboarded writes names only its newest folded row, so it is
  declined, as the waiver declines it. A floor or keep-barrier record is the fill's, not the walk's.
- Reach: a pair ptxas never saw run says nothing about its spacing, so the original must have a path
  from the producer to the consumer. A pair whose path rows the original's reach does not wholly hold is
  accepted only when the edit leaves the program's control flow as it was (`sched._control_flow_change`,
  which a marker-only edit has already met because it reached nothing the original did not).
- Predicates: a guard that decides whether the pair runs. Its writes must be the compiler's own rows
  (`_guards_kept`), and any edit that is not marker-only must keep the guard and the branches that reach
  the rows computing as before, so the pair runs together only where the compiler's listing let it.
- Interior rows: a row the pair is judged on that the patch changed, moved, inserted or removed could change
  the time or registers between the pair, so any of those declines it.
- Calls: a path through a transfer the control-flow graph cannot resolve is declined, because it might
  land anywhere. The graph uses the CFG's proven CALL, RET and switch landings (`Program`).

A declined pair is named with its reason in the refusal. A program with a row whose registers cannot be
read declines every pair, because none of this can be checked.

### What the fill does

Inline SASS's fill first tries once, when the rows the fill may choose are at most half the program,
a fill that pins every row more than `ACCEPT_SEAM_ROWS` rows from a free row to the compiler's own words
(`sched._PendingFill._accept_seamed`). What that leaves below a floor is judged by the waiver and this rule,
and if it ships the compiler's words stay on every row far from the patch. Any other outcome falls
through to the ordinary ladder, whose failed tiers are judged the same way. A tier that rewrote compiler
rows and was declined only over its own words is filled once more with every pair's rows pinned
(`_accept_refill`).

The words that ship are checked again. `plan._final_accept_gate` refuses when a row on an accepted
pair's paths no longer carries the compiler's control word on the final words, under
`only_waits_longer`. The shipped-words walk (`sched_check.shipped_hazards`, the `accepted_pairs`
argument) excuses exactly the accepted records, by (rule, producer pc, consumer pc), with a producer of
None for a one-row record. A record whose producer the patch inserted is never excused, and any other
hazard the walk finds still refuses the build. Where the input's own walk cannot finish, only records in
windows the edit touched count, and there a row whose word differs from the input's by a raised stall
alone is untouched; an added wait or any instruction bit, in the high word or the low, is an edit.

## The target arch (`rsi_core.target_arch`)

What a verb compiles or times for when its caller gave no `--arch`: the
arch of the GPU that will RUN the code. One function, `resolve`, answers for
the KernelScope CLI verbs and serve, `kernelbox.ktime`
(through that CLI) and `kbox sass lookup` / `asm`, in this order:

1. `--arch`;
2. an explicitly selected boundary (`--boundary`, `KBOX_MCP_BOUNDARY`, or an
   exported `KBOX_MCP_URL`): its GPU catalog's default GPU, or the
   `--gpu-type` named;
3. this machine's GPU 0 (the CUDA driver through `ctypes`), only for a caller
   whose work runs on this machine (`local_runs=True`: kbox's lookup/asm, since
   `kbox iterate` and `kbox sass ab` run here); KernelScope never, because it
   runs everything on a boundary; skipped when a `--gpu-type` is named;
4. the boundary the configuration falls back to (the registry's `default`
   or the config dir's URL), its catalog as in 2;
5. `ArchUnresolved`, naming `--arch` and `KBOX_MCP_BOUNDARY`.

A catalog GPU, the default included, must be `selectable` by the caller, and
a boundary that reports `local_probe_error` (it could not see its own device)
refuses: its default is then not the GPU it runs. A catalog that cannot be
read refuses rather than falling through: the work would still go to that
boundary. A resolved arch is printed on stderr in one line
(`lineinfo-split: arch sm_103a from boundary 'b300'
(KBOX_MCP_BOUNDARY): its default GPU B300; --arch overrides`). The catalog is
the `gpu_catalog` tool unless the caller passes a reader: KernelScope reads it
live for a verb about to dispatch and from its 24 h cache otherwise.
`local_device` names its GPU's target with `rsi_core.arches.device_sm_arch`, the
one rule that turns a device name and compute capability into a cubin target,
which KernelBox's device probes call too.

## The toolkit epoch

CUDA Explorer runs CUDA 13.5.37. `rsi_core.toolkit` names the toolkit every part of the repository uses:
its build (`VERSION`), its release (`RELEASE`), its usual install root (`ROOT`), the PTX ISA the corpus
generators emit (`PTX_ISA`), and the nvdisasm build that the ISA data was checked against (the `ORACLE_*`
names). With no variable set, the module keeps the pinned split: the compilers and cuobjdump are
13.5.37 (`VERSION`), the nvdisasm oracle is the 13.5 row's 13.5.37 too (`SPLIT_ORACLE_RELEASE`, because
the ISA data's evidence was earned under it), and the corpus generators emit PTX 9.4. So every tool,
nvdisasm included, runs from the 13.5.37 install, and the launchers (`scripts/dedicated.py` for local and
dedicated installs, `studio/cloud/bootstrap.py` for hosted ones) set no variable. The oracle moves apart
from the compilers only when the evidence is earned again under another nvdisasm.

A toolkit epoch pins a whole process tree to one toolkit root instead: `KG_TOOLKIT_EPOCH=13.5` runs only
`/usr/local/cuda-13.5`'s 13.5.37 tools (nvcc, ptxas, cuobjdump and the nvdisasm oracle) and emits PTX 9.5.
The epoch reaches everything the process starts.

The rules:

- `EPOCHS` maps a release to its build, its PTX ISA, the oracle build its evidence names and its root. The
  next release is one more row, and nothing else in this module moves.
- `KG_ORACLE_BUILD=<build>` moves the oracle alone (every `ORACLE_*` name) to the row with that build, and
  leaves the compilers and `PTX_ISA` where they are. A serve that runs another nvdisasm than the split's
  sets it beside `$NVDISASM`, so its checks and refusals name the binary it runs: a self-hosted release
  sets it to the nvdisasm its lock installed (`studio/cloud/selfhost/_kg_common.py:child_env`), and a
  machine that keeps an old toolkit's nvdisasm sets `KG_ORACLE_BUILD=13.4.92` with that binary as
  `$NVDISASM`. Modal images take the deploying process's oracle (the slim ones install it, the devel ones
  build only when their base's nvdisasm is it) and carry a selected `KG_ORACLE_BUILD` into their
  containers (`kernelbox/modal_shared.py:_oracle_env`). A build that no row has, or one that is not the
  epoch's build under an epoch, raises at import.
- The variables are read once, when the module is imported, as `KBOX_CUDA_TOOLKIT_VERSION` is, because
  every part of the repository imports these names by value. These three are the only environment reads
  at import time in `rsi_core`. An empty value is unset. A release with no row, or a
  `KBOX_CUDA_TOOLKIT_VERSION` that is not the epoch's build, raises at import, so a misspelt epoch stops
  the process rather than run a mixed toolchain.
- Selection is explicit, never ambient. Under an epoch no resolver looks at `PATH`, `$CUDA_BIN`,
  `$CUDA_HOME` or the `/usr/local/cuda` symlink: `cuda_tool` and `prefer_oracle` answer from the root or
  not at all, `system_cuda_roots` is the root alone, and an explicit `$CUOBJDUMP` or `$NVDISASM` outside the
  root is refused (`toolkit.epoch_refusal`). nvcc is also refused when one of the children it runs from its
  install (`NVCC_CHILDREN`: cicc, ptxas, fatbinary and the rest) is missing from the root or links out of
  it.
- `prefer_oracle` never lets another CUDA release's `nvdisasm` stand in for an absent oracle unless
  `KBOX_CUDA_STRICT=0` (or `false`, `no`, `off`; `toolkit.cuda_best_effort`) asks for best effort. The same
  value relaxes kerneltools' NVRTC pin, and a `KG_TOOLKIT_EPOCH` run ignores it. A hit outside a versioned
  CUDA install (a wrapper, a distribution's `/usr/bin/nvdisasm`) is kept whatever the value.
- A resolver elsewhere asks `toolkit.resolve(name, ambient, override=...)`: without an epoch it is the
  caller's own search, unchanged, and under one it is the root's tool or a `ValueError` naming the root.
  `toolkit.cuda_home(ambient, override=...)` does the same for an install a caller reads headers or
  libraries from (KernelBox's NVRTC headers, KernelScope's clang CUDA path). KernelBox's NVRTC must load
  from the root too (`kerneltools.cuda_toolchain.ensure_nvrtc`).
- `toolkit.record()` names what a build in this process runs and what may select it: nvcc, cuobjdump,
  nvdisasm and nvcc's children by real path, build and sha256 (`tool_entry`), the selectors in
  `SELECTOR_ENV` (the nvcc flag variables, the tool and NVRTC overrides, `CPATH`, `LIBRARY_PATH`,
  `LD_LIBRARY_PATH` and the rest), `nvcc.profile` in every CUDA bin, the CUDA, Triton and cuTile wheels,
  Triton's bundled tools, ccache and the host compiler. A build reply or a corpus's provenance carries it,
  and `toolkit.build_id()` is the short form a cache key adds beside its tools' bytes. `toolkit.check()`
  lists what makes a record mixed, and `check(rec, digests=True)` also holds a stored record to its files.
- `python3 -m rsi_core toolkit` prints the toolkit this shell resolves and exits 1 when it is mixed,
  because a session started before a toolkit move still carries the old `PATH`.
- `SCHED_BUNDLE_PTXAS_RELEASE` does not move with an epoch, because only re-learning the scheduler bundle
  moves it.
- Code that cannot import the module follows the variables by hand. The Rust resolvers follow `$NVDISASM`
  or `PATH`, which an epoch's process tree must point at the root.

## Resolver rules

Every part of the repository resolves the same way:

1. the override and its aliases (`SASS_ISA_ROOT`, then `NVSP_DIR`, then
   `KBOX_SASS_ASSEMBLER_DIR` for sass-isa). An empty value is unset. An
   override must prove itself or it is **refused**. When several aliases
   are set, the first listed wins (the documented "canonical wins" rule);
   `RESOLVER_DEBUG=1` names the ignored ones;
2. a walk up from `rsi_core`'s real location, nearest proving directory
   first;
3. `Unresolved` (a `FileNotFoundError`) naming the override.

`sass_bin()` is the one finder of the Rust `sass` engine, which the engine
client (`sass-isa/tools/sass_client.py`), synthlib, the gates and the studio
all call. Three names choose it (`SASS_BIN_ENV`): `SASS_SERVE_BIN`,
`SYNTH_SASS_BIN` and `SASS_BIN`. They grew up in different tools and are now
aliases of one choice, so there is no "canonical wins" rule here. When one is
set, or several name the same real file, that file wins, and it is refused
unless it is an executable file. When several name different files,
`sass_bin()` refuses and names each one, because picking one would be a guess.
With none set, the sass-isa root's own `regen-rs/target/{fast,release}/sass`
wins, fast first, where the root is `unit_root("sass-isa")`. So a
`SASS_ISA_ROOT` brings its own engine, and a process never pairs one tree's
schemas with another tree's engine. `SASS_ORACLE_BIN`, this resolver's old
name, is retired: nothing set it, and `sass_bin()` refuses it by name. A tool
that pins the engine for itself or its children sets every name, with
`sass_bin_env(path)`, so no alias it inherits can disagree.

`sass_bin()` caches its answer and re-checks it on every call. The cached file
is returned while the names, the root's overrides and their real paths, and the
file itself (its stat, and each set name still naming it) are unchanged, and
while no faster build ahead of it has appeared. Otherwise the call looks again,
so a fast build made later, a root or engine name retargeted to another file
(a re-pointed symlink included), or a removed executable bit is seen on the
next call. `clear_cache()` forgets it. A refusal's `expected` is the file it
wanted, or `None` when there is no one file.

Nothing resolves at import time. Found answers are memoised on the override
values and their real paths; refusals are not. A memoised root is not
re-proved: a checkout that loses its proof files mid-process keeps its
answer until `paths.clear_cache()`. The memos take no lock, because each store
is one dict operation, so a child forked from a threaded process never
inherits a held lock. `RESOLVER_DEBUG=1` prints each winner.

## The env registry

`rsi_core/env.tsv` lists every environment name the repository reads, one tab-separated row per name:
the name, the folders that read it, a default and a description (both may be empty), and an optional
`personal` mark for a name that a person's process gets from its serve. `rsi_core.env.registry()` reads it,
and `python3 -m rsi_core env [--unit U]` prints it. `rsi_core.env.literal_reads` finds the literal
environment reads in a source file, the scan the registry's rows come from.

`extra-tests/core/test_env_registry.py` checks that each row's folders exist in the checkout and that each
registered name is still mentioned somewhere outside the registry, so add a row with a new read and remove
it with the last one.
