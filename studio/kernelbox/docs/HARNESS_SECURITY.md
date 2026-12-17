# run_harness security

`run_harness` runs **posted Python** on a GPU: the caller's own test file, with torch and the CUDA
toolkit. It is a standard-tier tool. It runs only on the Modal backend, inside a sandbox container,
and that container is the security boundary.

- A local-GPU server never runs posted Python and refuses the tool.
- The fast package deploys no harness container and refuses it too
  (`release_package.NO_HARNESS_REFUSAL`).

This page says what the sandbox holds, the evidence for it, the risks that remain, and what every
harness result records. The code lives in `kernelbox/modal_sandbox.py` (`HarnessGpuEvaluator`),
`kernelbox/harness_eval.py` and `kernelbox/mcp/tools/run.py` (`_harness_provenance`).

## The router boundary

Modal unpickles the container's reply in the router, which is the MCP server process, so a reply
that is an object would run its `__reduce__` there. Posted harness code runs at module scope in the
container process and can rebind anything that process uses (`json.dumps`, the size caps,
`result_spill`, even `modal._serialization.serialize`, which Modal consults after the method
returns), so no check inside that process can stop it. The boundary is therefore a process one:

- `HarnessGpuEvaluator.run_batch` runs no posted code itself. It calls
  `harness_eval.run_harness_batch_isolated`, which spawns a fresh Python interpreter (in its own
  process group, with an empty working directory, and with `PYTHONPATH` kept so that `kernelbox`
  imports) to run `evaluate_harness_payloads_json`. Posted code runs only in that throwaway child.
- The child's only channel back is a file of bytes. The parent reads it, parses it with its own
  untouched `json`, and returns the result strings that the parse produces. When the child crashed,
  exited non-zero, timed out (its process group is then killed), or wrote an oversized, invalid or
  wrong-length result, the parent makes one error string per item instead.
- Spilling and committing run in the parent, so `result_spill` and the list handed to Modal's
  serializer are untouched by posted code.
- The router also refuses a reply that is not a list of plain strings
  (`_gpu_client._require_plain_results`), as a second guard against a rogue container.

So a hostile harness cannot put an object on the wire to the router.

**Process and privilege boundary.** On Linux, when the container runs as root, the parent also
drops the child to the unprivileged `kboxuser` account (`KBOX_NVRTC_CHROOT_USER`). The child gets a
private `0700` work directory under a `0711` temporary root, an allowlisted environment
(`_harness_child_env`, stripped of Modal, MCP and auth secrets), `RLIMIT_CORE=0`,
`PR_SET_NO_NEW_PRIVS=1` and `PR_SET_DUMPABLE=0`. Together with Modal's single-use gVisor container
(`block_network=True`, `restrict_modal_access=True`, no secrets), this means posted code cannot read
the parent's secrets or touch its imports. The operator switch `KBOX_MCP_HARNESS` remains the
deploy-wide kill and tier gate. A harness result's own fields are still the caller's claims: the
`provenance` record is the router's, while `gpu` and the cost come from the container.

## The container

`HarnessGpuEvaluator` is declared with these settings:

- `single_use_containers=True`: one batch, then the container is discarded.
- `block_network=True`.
- `restrict_modal_access=True`.
- `retries=0`.
- `scaledown_window=2`.
- No `secrets=` and no volumes in the decorator. Its app, `kernelbox-gpu`, is created with no
  secrets either.

The only volume mounted is a fresh `modal.Volume.ephemeral()`, one per dispatch, for large results
(`_gpu_client.run_harness_batch_on_modal_gpu`). The router validates the payload with pure JSON,
base64 and zlib checks and decompression-bomb guards, and never imports or runs it. `kernel_mode()`
planning runs in the isolated subprocess, which has no GPU.

### Evidence from inside the container

A probe harness, run on an L4 on Modal, reported the following from inside the container:

| Check | Result |
|---|---|
| TCP to 1.1.1.1:443 and 8.8.8.8:53 | `Network is unreachable` |
| DNS (`example.com`), HTTPS to api.modal.com | name resolution fails |
| `modal.Dict.from_name(...).get` | `AuthError` 401 |
| Mounts | the image overlay, Modal's runtime files and one fuse volume (the per-call spill volume), and no task store |
| `/var/kbox-task-store`, `/root/.modal.toml`, `/root/.config` | absent |
| Environment | toolkit, image and Modal runtime variables. The only credential-like name is `MODAL_IDENTITY_TOKEN` (below) |
| User | uid 0, with the default container capability set (inside Modal's sandbox runtime) |

### Residual risks of the harness class

- **`MODAL_IDENTITY_TOKEN` is readable by posted code.** It is Modal's OIDC token for the container,
  and it names the workspace, app and function. It sits in `/proc/1/environ` and in the entrypoint's
  environment, so dropping it from `os.environ` changes nothing. It grants nothing unless the
  workspace trusts Modal OIDC tokens at a cloud provider, so **do not configure OIDC federation
  that trusts the `kernelbox-gpu` app**, or scope any such trust to other apps.
- **Every field of a harness result except `provenance` is the caller's own claim**, and the
  child can write anything to its call's spill volume.
- **The router reads that volume back defensively** (`result_spill`). It reads only
  `returns/<writer name>` inside that one volume, caps the declared size before reading, requires
  the committed size to equal the declared size, stops a read that grows past it, and checks the
  SHA-256 and the length. The volume dies with the dispatch.
- **The GPU itself is Modal's to clean between containers.**

### Readers that unpickle what other containers can write

This is an accepted risk that matters before a KernelBox on Modal is opened to more people.

- **Writers.** `CpuNvrtcCompiler` and `CpuNvrtcBatchCompiler` set neither `restrict_modal_access`
  nor `block_network`, and `TrustedGpu` sets no `restrict_modal_access`, so their containers can
  open every Dict below by name and write it.
- **What runs in them.** The compilers take the cubin straight from NVRTC, which compiles posted
  source in a jailed child process with an allowlisted environment (the jail is on by default; with
  it off, NVRTC runs in the compiler's own process). When a caller asks for diagnostics they also
  run `nvdisasm`, as a child that is not jailed, on cubins made from posted source or taken from the
  cache. `TrustedGpu`'s worker compiles posted source, runs `ptxas` on posted PTX, runs `nvdisasm`
  for requested SASS, runs Nsight Compute profiles and loads cubins through the driver. A bug that
  let code run in any of these could leave bytes that the readers below later unpickle.
- **The router** unpickles Modal's return envelope of the calls it collects, with Modal's default
  pickle format, before its own type and JSON checks: the compilers' replies as `map()` yields them,
  and every GPU class's reply in `FunctionCall.get()`, remote exceptions included. Replies in CBOR
  take another path, Modal pickles a container's startup failures whatever the call's format, and
  spill files are read as checked bytes and JSON. The router also reads the four Dicts in
  `mcp/modal.py` (and unpickles their keys when it restores the tracker and the rate limiter and
  scans the spend Dict), `kbox-gpu-app` (`gpu_app_state.py`) and `kbox-gpu-warm`
  (`_modal_gpu_warm.py`).
- **The studio's own Modal app** (`studio/cloud/app.py`) reads `kbox-gpu-app`, `kbox-gpu-warm` and
  its own `<app name>-state` Dict, whose keys it enumerates on restore, when it runs in the same
  Modal environment as KernelBox.
- **`TrustedGpu`** reads its window and stop records in `kbox-gpu-warm` and the deploy record in
  `kbox-gpu-app`, and pops `kbox-gpu-cancelled` (`_gpu_cancel.py`).
- **The caches.** The compilers read `kbox-cubin-cache` and `kbox-disasm-cache` entries that other
  compiles wrote, when a call reads the cache. `cubin_cache_sweep` unpickles the cubin cache's keys
  and values and pops entries, with the deploy's generated `mcp` Secret attached. It is deployed
  whether or not its daily schedule is on.
- **Who reaches the compilers and `TrustedGpu`.** `precompile_kernels` and `disassemble_kernel`
  need the admin tier. By default a studio token's run goes to `OneOffGpuEvaluator` and a harness
  run to `HarnessGpuEvaluator`, even when it asks for the trusted posture. `TrustedGpu` takes the
  trusted posture's runs (the configured agents and the page link's own agent), warm profiling and
  the `gpu_warm` boot.

Modal unpickles a Dict's keys and values whatever they hold, so storing data-only values does not
close a read while a container that runs posted input can still write the Dict. Closing it needs
three things:

- no container that runs posted input may be able to open a Dict or cache that any reader above
  reads, which means `restrict_modal_access` and `block_network` on the compilers, and either
  `TrustedGpu` confined the same way or its Dicts kept apart from every other reader's;
- replies, startup failures included, that the router decodes as data whatever format the
  replying container declares (to be checked against Modal's client first);
- the router as the only reader and writer of the cubin and disassembly caches, with the sweep run
  by the router or removed.

## The warm trusted class

`TrustedGpu` runs cubins, never posted Python, for the callers that the MCP boundary trusts
(`KBOX_TRUSTED_POSTURE_AGENTS`, and the page link's own agent), and one warm container serves
several of them in turn. It is declared with `block_network=True` and without
`restrict_modal_access`.

`block_network` covers every connection the container opens itself, so nothing in it can reach
the internet or a host, or resolve a name. Modal's upload of a large return is one of those
connections: in a test, a 4 MiB return failed inside the container in the client's direct
connection to Modal's blob store (`ClientConnectorDNSError`). So `TrustedGpu` spills a reply past
its call's inline budget to the task-store volume as references, as the restricted classes do (a
SYNC call carries about 1.9 MiB inline and a spawned call 7,600 bytes, `_gpu_client._start_call`),
and commits the volume before the reply leaves (`kernelbox.result_spill`,
`_modal_committer._spill_reply`). The router reads the committed files. A failed commit is tried again, up to three commits in all, and a reply
whose commit keeps failing, or outlasts its 10 s wait, leaves without it. The router then waits up
to 30 s (`KBOX_RESULT_SPILL_WAIT_S`) for the files to show, and fails the batch with an explanation
if they do not. No commit of the container's own committer runs while the spill writes, because a
commit reloads the mount. A spill that finds one still running after 30 s writes nothing, and the
batch fails as `spill_unavailable`, in words that say it may be sent again. Modal's background
commit is not the committer's, and nothing holds it back.

A refusal of the whole call before it runs (from a retired container, for a late call, or for a
profile call of another cleanup version) is never spilled. Its items never pass 6 KiB together,
however many there are. The first item's reason is cut to keep that item within 2 KiB. Once the
items together would pass 2 KiB, those after the first carry only their code, and a call with so
many items that even those would pass 6 KiB gets the first item alone, which only a direct call can
reach, since the router sends at most 64 (`_gpu_cancel.one_per_item`). An item refused during the
run, such as one whose staged files a skipped reload may not show, is a result like any other and
spills with the rest.

One size the class does not bound: an exception that leaves a method goes to the caller as Modal's
error, at whatever length it has, and is not spilled. A direct run call whose payload is not valid
JSON, for example, raises its decode error, which can hold that payload. The router sends only JSON
it wrote itself (`json.dumps`). Whether Modal can send such an error past 8 KiB under
`block_network` was not measured. The methods' own refusals are replies, never exceptions, and the
profile route's version refusal shows at most 40 characters of the value a caller sent.

`block_network` does not cover the calls Modal's client makes to Modal's API through the runtime.
The same test found these working under the flag: a 4 MiB argument arrived whole, a Dict put and
get worked, a volume commit and reload worked (the caller then read the container's Dict write and
its committed file), and the stop request returned. `TrustedGpu` needs each of them, for its pool's
Dicts (the idle window, the stop time and the cancel marks), its task-store reloads and commits, and
its stop request.

### Residual risks of the warm class

- **Code that gets past a host flaw in the container keeps the app's Modal identity.** A cubin
  runs on the GPU and cannot call Modal itself, but a flaw in the CUDA driver's cubin loader, in
  Nsight Compute or in KernelBox's own code could let it run on the host. That code would hold the
  `kernelbox-gpu` app's identity, so through Modal's API it could read and rewrite the
  environment's Modal Dicts (spend, the GPU app's state, the warm pools' records, the
  `kbox-cubin-cache` cubin cache), read and write the `kbox-task-store` volume, start billed GPU
  calls, and copy another caller's files into its own replies. Only `restrict_modal_access` takes
  that away, and that needs the Dict protocols above moved off Modal's API first.
- **The whole task store is mounted read-write**, so every caller's staged files and spilled
  results are there to read and to write.

## Provenance

- **`provenance` (`run_harness_provenance@1`)** is written by the router. It rides every result,
  failures included, and is never taken from the container. It holds the submission id, agent,
  sub-client, tier and UTC time, the server's `code_version` and package, the GPU type asked for,
  the payload by hash (the `test_source` and `kernel_mode_code` bytes and sha256, and each staged
  file's name, decoded bytes and sha256), and the run options.

  A dispatch that raises or is cancelled, with no result to carry the record, keeps a compact copy
  (submission id, time, commit, the source's sha256, the file count and bytes) in the per-agent
  submission tracker. The caller sees its last five as `server_status.your_stats.recent`, and the
  tracker keeps at most 100 rows per agent for 24 hours. The server log line names the source's
  sha256.
- **`gpu`** is on every result the container returns, failures and rejected payloads included.
  - Its uuid is read with nvidia-smi before the posted code runs, and `gpu.read` says so. That
    guards against honest failures (a harness that crashed before reporting), not a hostile one:
    the posted code can rewrite any field the container returns, `gpu`, `gpu.read` and
    `est_gpu_usd` included.
  - It is read without torch on purpose, because a CUDA context made there would exist before the
    harness's `init()` could set its CUDA environment.
  - A success keeps the full block it reads after the run. When that uuid differs from the one read
    before, it adds `uuid_before_posted_code`.
  - A result that the container returned without a usable `gpu` block (absent, null, or not an
    object) gets `{uuid: null, why}` from the router.
