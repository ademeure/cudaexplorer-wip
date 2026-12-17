# nvdisasm fork-server ("keep it warm")

`nvdisasm --binary <arch> <file>` pays a **fixed ~160ms per invocation**: it
rebuilds ~39MB of arch decode tables in the heap every process (pure CPU,
input-independent — measured flat from 1 to 10,000 instructions). Marginal
decode is only ~6.7µs/instruction. So for the many *small* probe batches the
schema pipeline issues, that 160ms is ~99% pure overhead.

nvdisasm has no server/stream mode and refuses a pipe (it `fstat`s + reads the
whole file, so a FIFO gives "Memory allocation failure"). But `strace` shows it
`fopen`s the input **twice**: read #1 → build tables (~107ms) → **re-open** for
the decode pass. The decode pass is self-contained on the re-opened file
(verified: warm on FFMA, redirect the 2nd `fopen` to a UIADD3 file → output is
UIADD3). That is an AFL-style fork-server hook.

`nvfs.c` is an `LD_PRELOAD` that hooks `fopen`:
- read #1 → real file → tables build **once**;
- read #2 → the warm parent becomes a fork-server. Shared socket mode
  pre-forks an **80-worker reserve by default**; each zero-prepares 16 MiB of
  reusable allocator backing before accepting a request. A worker returns the
  request file from `fopen` (and `freopen`s stdout to the request's output),
  decodes once, and exits; the parent reaps and replenishes it. Workers inherit
  the architecture tables via copy-on-write.

The two warm layers are distinct: the template removes nvdisasm's ~110–170 ms
architecture-table build, while the ready worker reserve moves `fork()` and
the decode pass's ~10 MiB of minor-fault/COW setup off the request path.
`<socket>.ready` is published as soon as the first worker is prepared, so an
unexpected first miss is not held behind the rest of the pool. `<socket>.full`
exists only while the complete reserve is prepared and idle. Proactive
pipeline warm-up waits for that full marker before yielding to real work and
prepares both predictable shapes: the normal decode and the PC-relative pass
at `--base-address 0x4000000`.

Runtime controls:

```bash
NVFS_PREFORK=80       # latency reserve; 0 restores fork-on-demand
NVFS_PRETOUCH_MB=16   # private prepared heap per worker; 0 disables
NVFS_REFILL_CONCURRENCY=2  # replacement preparations while reserve is healthy
NVFS_REFILL_LOW_WATER=16   # at/below this ready count, refill is uncapped
NVFS_IDLE_EXIT_S=3600      # a daemon leaves after this long without a request; 0 = the default
NVFS_CLIENT_TIMEOUT_MS=20000  # a client waits this long on a daemon that does not answer, then runs nvdisasm itself
NVFS_NO_SPAWN=1            # use only a running daemon: never start or repair one
```

A pipe daemon (`NVFS_REQ_FD`) leaves at EOF, or after `NVFS_IDLE_EXIT_S` seconds without a
request. rsi_core.nvdisasm sets that to ten minutes and has no idle timeout of its own, though it
does stop an idle daemon to make room for another and when a session ends. It starts pipe daemons
only on a shim that holds the string `nvfs-pipe-idle-exit`, so a build from before this idle exit
never keeps them.

A socket daemon outlives the job that started it, so it leaves on its own
after `NVFS_IDLE_EXIT_S` seconds without a request. It first refuses new
connects (a refused connect is the dead-daemon repair below: the client
respawns), answers every request already queued or being decoded, then
removes its socket, `.ready` and `.full` under the spawn lock, only while the
path still names its own socket. The value is lifecycle only, not part of
the daemon key: the daemon keeps the value it started with. Every daemon
leaves: unset, 0 or not a number is the default, since a daemon that never
leaves holds its starter's systemd scope open until it is killed. Nor can a
client hold one: a request must arrive whole within 10 s of its connect
(`NVFS_REQ_TIMEOUT_MS`), or it is answered `ERR`, and a reserve none of
whose workers gets ready within 30 s gives up (`NVFS_STARTUP_TIMEOUT_MS`;
both build-time constants in `nvfs.c`).

Nor can a daemon hold a client. One that is alive but stopped (a frozen container, or a memory
snapshot restored without it running) still accepts connections in the kernel, so the client's
connect, request and reply each give up after `NVFS_CLIENT_TIMEOUT_MS` (20 s by default, 50 ms to
600 s), and the client runs nvdisasm itself. A call that timed out on its reply also retires that
socket, under the spawn lock and only while the path still names the socket it reached, so the
next call starts a fresh daemon instead of waiting the bound again. A daemon that is only slow, one
call taking longer than the bound, is replaced the same way and leaves at its idle exit, so the bound
sits far above the longest call (rsi_core's hold at most 4096 words, tens of milliseconds). A stop
and continue of the client waits out what is left of the bound, never a fresh one. The bound is not
in the daemon key, since the answer is the same either way. A worker that resumes after its client gave up
removes the output files it made, because nobody will read them.

A sandbox whose seccomp refuses `bind` or `connect`, as the KernelScope ephemeral jail's does, can
never reach a daemon, and a daemon it starts can never bind. Before it starts one, the client binds,
listens on and connects to a probe socket beside the daemon's, and removes it again. If that probe
fails, or a later connect is refused, or no client socket can be made, the call runs nvdisasm at once
and says why on one stderr line (`nvdisasm_warm: running cold: ...`). Under `NVFS_REQUIRE_WARM=1` it
prints that line and then exits 125 instead of running cold, as it does whenever no daemon answers. A refused connect never repairs the daemon's socket either,
since a daemon outside the sandbox may be serving everyone else from it. A daemon that exits before
its `.ready` appears is seen at once, with its exit status on the same kind of line, rather than
waited for. Before this, every such call waited out the 5 s spawn wait first.

`NVFS_NO_SPAWN=1` makes a client use only a daemon that is already running and never start, repair
or retire one: a check run from another session than the serve that owns the daemons would otherwise
start one in its own cgroup, which the serve's calls would then use. With no running daemon such a
call runs cold, or under `NVFS_REQUIRE_WARM=1` exits 125 and says so.

`NVFS_WAIT_FULL=1` and `NVFS_REQUIRE_WARM=1` are used by the proactive helper:
the command waits for a newly restored full pool and fails instead of silently
taking the normal cold fallback. Ordinary decode calls set neither and remain
correctness-fail-open.

The 80×16 default intentionally trades memory for cold-miss latency. Exact
flag shapes (including `--base-address`) have separate daemons, so size for
the number of shapes a workload keeps hot. Refill begins only after a one-shot
worker exits. While more than 16 workers remain ready, only two replacements
prepare concurrently so normal throughput work is not flooded. At or below
16, refill becomes uncapped to protect the serial-latency reserve. Constrained
hosts can select 4–8 MiB or fewer workers without changing oracle answers.

## Measured on a 32-core Linux workstation, with a 64-worker reserve

| measurement | result |
|---|---:|
| resident socket request, SM103a | **0.692 ms p50**, 1.182 ms p95 |
| complete drop-in subprocess call | **1.878 ms p50**, 2.438 ms p95 |
| one 64×16 MiB arch/flag-shape pool | 1.066 GiB aggregate PSS |
| four base-0 architectures fully ready | 199 ms wall, 4.288 GiB PSS |
| all four base-0 + shifted-base shapes fully ready | 245 ms wall, 8.4 GiB peak |
| healthy-reserve refill budget | 2 concurrent preparations |
| emergency low-water refill | uncapped at ≤16 ready workers |
| live legal/illegal/mixed/base parity | exact across SM90a/100a/103a/120a |

For comparison, a real cold one-instruction nvdisasm process measured
110–171 ms across those architectures. Deterministic decode + persistent
cache still apply on top (never probe the same IC twice); this makes the
remaining cache-miss path cheap instead of catastrophic.

## Why a whole-cubin listing cannot be warmed here

The hook works only in `--binary` mode, where nvdisasm reads its input, builds its tables and then
opens the input again for the decode. With a cubin it reads the whole ELF twice in its first few
milliseconds, before it builds any table, and reads no input after that. So a fork at the second
`fopen` comes before all of the cost, and the worker does the whole job itself. The worker's error
lines also name the warm-up file, not the request's (`File .../nvfs-warm-sentinel.cubin is an
invalid ELF file`).

Measured with CUDA 13.5.37 on a busy build machine. Under strace, the
two opens of a 45 KB sm_120a cubin came at 5 ms and its first output at 479 ms. For a 1.3 MB sm_103a
cubin listed with `-gi -hex`, the opens came at 2 ms and the first output at 740 ms. A pipe template
warmed on a cubin answered `-g -hex`, `-gi -hex`, `-c` and `-plr -c -lrm count` listings of sm_90a,
sm_100a, sm_103a and sm_120a cubins byte for byte as a cold run did, and just as slowly: 257 to
368 ms against 239 to 398 ms cold. Calling nvdisasm's `main` again, in a fork of a process that had
already listed a cubin, was no faster either (311 to 346 ms against 303 to 354 ms cold). nvdisasm
keeps nothing between runs that a fork could share, so a warm listing would need a change in
nvdisasm itself.

## Use
    ./build.sh        # builds nvfs.so + nvdisasm_warm from source (both gitignored;
                      # never commit the binaries — a committed ELF silently lags its .c)

`uv run local.py` and the studio image build it. A binary older than a source beside it is a build of
other code, which build.sh remakes. Until it does, the wrapper runs cold (`NVFS_REQUIRE_WARM=1` exits 125
and names the file), and so does `rsi_core.nvdisasm`.

The wire protocol has ONE definition: **`nvfs_proto.h`** (request
`<in>\t<out>\t<err>\n` → response `<rc>\n` or `ERR <what>\n`), included by both
C sides, so they cannot drift silently. `<in>` must be ABSOLUTE (clients realpath it; the daemon's cwd is
not theirs). An `ERR` response marks a transport/infra failure (fork failed,
worker could not `freopen` its output, bad request): the request was NOT
decoded, so clients treat it as "fork-server unavailable" and go cold — it is
never surfaced as an oracle result and never written to any cache. Protocol is
intentionally tiny so any nvdisasm consumer can adopt it as the spawn backend.

## Checking a deployment

    python3 core/native/nvdisasm_forkserver/smoke.py [--service YOUR_STUDIO_UNIT]

It decodes a fixed word set through `rsi_core.nvdisasm` with the fork server this tree built and
again cold, checks that every answer is the same, and prints each side's p50. It exits 1 when an
answer differs, the fork server is not built there, or a warm call was not answered by it.
`--service` lists the fork server's processes in that systemd user unit's cgroup with their RSS and
PSS, and uses only the daemons that serve already runs (`NVFS_NO_SPAWN=1`), so the check never
starts one outside the serve's cgroup. The hosted studio image builds the fork server in the image.

## Drop-in wrapper for any nvdisasm consumer (e.g. the solver)

`rsi_core.nvdisasm` (the one door to nvdisasm) uses `nvdisasm_warm` for its
`--binary` calls when this directory is built. For other consumers that spawn
`nvdisasm` as a subprocess and locate it via `$NVDISASM`, use `nvdisasm_warm`, a drop-in `nvdisasm` that routes `--binary` decodes through a
shared **concurrent** hot daemon (one per exact arch/flag shape), started on
first use:

    ./build.sh
    export NVFS_SO=$PWD/nvfs.so NVFS_REAL_NVDISASM=$(command -v nvdisasm)
    export NVDISASM=$PWD/nvdisasm_warm

The daemon uses a UNIX socket and forks a copy-on-write worker per request
(preforked, reaped, and replenished; workers report their exit code via a
wrapped `main`, since nvdisasm returns from `main` rather than calling
`exit()`). `--version` and any failure exec the real nvdisasm, so it can never
change results.

Daemons are keyed by a fingerprint over the **full flag set AND the oracle's
identity** — realpath+size+mtime of the real nvdisasm, realpath+size+mtime of
`nvfs.so`, and `NVFS_PROTO_VERSION` — and are warmed with the caller's exact
flags: the solver's PC-relative probe decodes every blob a second time at
`--base-address 0x4000000`, so that shape gets its own daemon that honors the
base (keying on arch alone would silently drop the flag and neuter the probe),
and a CUDA/nvdisasm upgrade or shim rebuild can never be served by a daemon
warmed on the old binary. The semantically identical `--binary SMxx`,
`-b SMxx`, and `--binary=SMxx` forms share a daemon (the solver's Python
batches use the equals form). A call the
wrapper cannot fully account for — an unknown value-taking flag whose value
would be mistaken for the input file — execs the real nvdisasm instead of
guessing. So does any call that names an options file (`--options-file`,
`-optf`): the daemon key holds flag strings, not the file's contents.

Robustness: the input path is realpath'd client-side before it is sent (the
daemon runs from `/`, not from any client's cwd); the daemon writes its protocol
version into `<sock>.ready` and clients verify it (a stale or incompatible
daemon is never spoken to); a dead daemon behind a live-looking `.ready` is
detected at `connect()`, its residue removed, and the daemon respawned once —
no permanent silent cold path; the daemon closes every inherited fd above 2
before it execs (it lives until its idle exit, an hour by default, so an
inherited `flock` fd from a `flock <lock> <cmd>` caller would hold that lock
that long), and for the same
reason it drops its starter's `TMPDIR`, `TMP`, `TEMP`, `SYNTH_TMP` and the
test reaper's `RSI_REAP_SESSION` and starts in `/` (a test leg deletes its
scratch when it ends). Every other variable passes through as the cold path
sees it, so keep `XDG_CACHE_HOME`, `NVFS_SO` and any library path the daemon
needs outside scratch it should outlive (a relative `LD_LIBRARY_PATH` entry
resolves from `/` in the daemon; nvdisasm links only libc and libpthread); socket paths that would overflow `sun_path`
(107 bytes; very deep `XDG_CACHE_HOME`) fall back cold explicitly instead of
binding a truncated, colliding name. Gates: `extra-tests/core/test_nvdisasm_forkserver.py`
and `python3 -m rsi_core.nvdisasm selftest` (exercises legal/illegal/bisection/PC-relative
through the warm path when this directory is built).

A warm call took 2 to 4 ms where a cold one took 104 to 115 ms, with identical output on a batch of
4,000 instructions and with 16 callers at once.
