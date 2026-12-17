# The smoke check: is a running studio healthy?

`scripts/smoke_check.py` is a read-only health check of a running CUDA Explorer studio. It walks the whole serving
surface (the ISA Viewer, the KernelScope serve, a kernel's patch stack, the execution boundary, the textedit dump
path and the offline vsass import), prints one `PASS` or `FAIL` line per check, and exits non-zero if any check
failed. A self-hosted studio can run it after an upgrade, or every morning from cron, and a red line names the part
to look at.

```
cd studio/kernelscope
export KSCOPE_URL=http://127.0.0.1:8764 KSCOPE_VIEWER_URL=http://127.0.0.1:8765
export KSCOPE_SMOKE_KERNEL=<artifact> KSCOPE_SMOKE_FUNCTION=<mangled symbol>
python3 scripts/smoke_check.py           # free, about 1 to 20 s
python3 scripts/smoke_check.py --json    # machine-readable
```

The ports above are those `uv run local.py --cpu` and `--gpu` use. `KSCOPE_SMOKE_FUNCTION` (`--function`) is the
**mangled** symbol the cubin carries, for example `_Z16cg_reduce_kernelPKfPfi`, not the C++ name
`cg_reduce_kernel`. The dump looks the function up in the cubin's symbol table, so a C++ name fails the dump check.

A green run looks like this:

```
PASS  ISA viewer /api/archs    8 arches, current=sm_103a, first=sm_75 [100 ms]
PASS  kscope /api/status       nvcc 13.5 at /usr/local/cuda/bin, parse_mode cuda [11 ms]
PASS  patch stack              cg_reduce_live arch=sm_103a active_patch=0 stack=[] known=0 [3 ms]
PASS  execution boundary       modal (B300) gpu=modal, queue waiting=0 active=0, uptime 1169.3s [256 ms]
PASS  textedit dump_only       _Z16cg_reduce_kernelPKfPfi: 48 instructions, regcount 14, base_sha256 f27739469724, active_patch 0 [248 ms]
PASS  vsass import + dry loop  4 expanded lines, V0 -> R0, mode strict (src …/kernelscope/src) [72 ms]

6/6 ok — the studio is healthy
```

## Properties

* **stdlib only, any python3.** There is no project import at module scope, because the check has to run when the
  studio's Python environment is the thing that broke (the vsass check tests exactly that).
* **No GPU money.** Every check is read-only or dump-only. Nothing mutates the patch stack and nothing dispatches a
  kernel, so the smoke check does not prove a GPU round trip. Use a KernelBox run or the IDE's **Run** for that.
* **Every request has a timeout**: 10 s for plain calls, 30 s for the boundary, and 60 s for the textedit dump,
  because a cold dump can take about 18 s. A check that hangs is worse than one that fails, since cron would stack
  instances and you would learn nothing.
* **Fail closed.** A check passes only on the exact positive evidence it looks for. A non-200, an unparseable body,
  a missing key and an unreachable host are all `FAIL`, with the observed evidence in the detail column. A non-200
  is a `FAIL` whatever the body says, though the body is still parsed, so a refusal's `error` and `stage` reach the
  detail column.

The targets are required and have no default, because a default would be one machine's address and one person's
kernel: `--url`, `--viewer-url`, `--kernel` and `--function`, or the variables `KSCOPE_URL`, `KSCOPE_VIEWER_URL`,
`KSCOPE_SMOKE_KERNEL` and `KSCOPE_SMOKE_FUNCTION`. A missing one is refused with exit status 2 before any request
is made, naming the flag and the variable.

## What each check proves, and what its failure means

### `viewer_archs`: `GET <viewer>/api/archs`

It proves that the ISA Viewer is up and that its schema index is readable (a non-empty `archs`). A viewer started
against a bad data folder answers 200 with an empty list, which a plain port check would call healthy. A failure
usually means that the viewer process died or was started with the wrong data root.

### `serve_status`: `GET <serve>/api/status`

It proves that the serve answers and that `toolchain.available` is true, so nvcc is still visible to it. The compile
half of every edit depends on that. A failure usually means that the serve died (read its log for the traceback or
an out-of-memory kill) or that the CUDA toolkit moved and `cuda_bin` no longer resolves. An answer with `ok: false`
is the serve saying that it came up degraded, so read its `error` and `stage`.

### `patches`: `GET <serve>/api/patches?name=<kernel>`

It proves that the kernel's artifact is registered and that its patch metadata is readable, and it prints the
active patch id. A non-zero `active_patch` means the cubin that runs is not the pristine build, which explains many
surprising results later. A failure usually means that the artifact or its work folder is missing, for example
because the serve restarted against another `work/` folder.

### `boundary`: `GET <serve>/api/boundary` (30 s timeout)

It proves that the serve's default execution boundary answers and that its KernelBox MCP server reports the GPU
backend that boundary stands for. The check requires that the probed boundary is the serve's `default_boundary` and
is in the serve's boundary registry, and that `backends.gpu` matches the boundary: a Modal-hosted boundary
(`https://*.modal.run`) must report `modal`, and any other boundary is a dedicated machine whose server must report
`local`, its own GPU.

This is a status call, with no GPU dispatch and no cost. On Modal it can take about 5 s when the control plane is
cold, hence the longer timeout. A failure usually means that the boundary is unreachable (a tunnel down, a machine
off, Modal credentials expired, an app not deployed) or, the dangerous case, that `backends.gpu` does not match the
boundary, so kernels would run somewhere whose numbers you must not trust. Do not run kernels until it matches.

### `textedit_dump`: `POST <serve>/api/sass_textedit {dump_only: true, base: true}`

It proves the read half of the editing loop: finding the cubin, disassembling it and rendering readable SASS, in
one call that changes nothing. It prints `base_sha256`, the token every apply is checked against, and the active
patch, and it checks that the sha is 64 lowercase hex characters, because nothing can be applied against a dump
without one. A `409` usually means that the artifact was rebuilt since the last dump, so dump again before applying
anything. Another failure usually means that the function is no longer in the cubin.

### `vsass_offline`: no server at all

It imports `lineinfo_split.vsass` from this checkout (`src/` next to `scripts/`, plus `../kernelbox/python`) and runs
`expand()` and `allocate()` over a five-line kernel with one virtual register `V0`. It checks that `{i}` was
interpolated, that `V0` was mapped to a physical register and that no `V0` survived allocation. A failure usually
means a syntax error in `vsass.py`, a broken Python environment, or a missing `studio/kernelbox`. It passes even
when every other check fails, so it tells "the serve is down" apart from "the code is broken".

## Machine-readable output

`--json` prints one object:

```json
{"ok": true, "failed": 0, "ran": 6, "skipped": 0, "serve_url": "...",
 "viewer_url": "...", "kernel": "my_kernel", "function": "_Z9my_kernelPKfPfi",
 "results": [{"check": "viewer_archs", "label": "...", "ok": true,
              "skipped": false, "detail": "...", "ms": 78}, ...]}
```

The `check` keys are stable: `viewer_archs`, `serve_status`, `patches`, `boundary`, `textedit_dump` and
`vsass_offline`. `ran` and `failed` count executed checks only, and `ok` is `failed == 0`. The exit status is 0
when every executed check passed, so `--json` and the exit status agree, and either alone is a valid gate.

## Running it every morning

With cron, at 08:00, keeping a log:

```cron
0 8 * * * python3 <checkout>/studio/kernelscope/scripts/smoke_check.py --json >> <log folder>/smoke.jsonl 2>&1
```

With a systemd user timer, `~/.config/systemd/user/kscope-smoke.service`:

```ini
[Unit]
Description=CUDA Explorer smoke check (read-only, no GPU)

[Service]
Type=oneshot
Environment=KSCOPE_URL=http://127.0.0.1:8764 KSCOPE_VIEWER_URL=http://127.0.0.1:8765
Environment=KSCOPE_SMOKE_KERNEL=<artifact> KSCOPE_SMOKE_FUNCTION=<mangled symbol>
ExecStart=python3 <checkout>/studio/kernelscope/scripts/smoke_check.py --json
StandardOutput=append:<log folder>/smoke.jsonl
StandardError=append:<log folder>/smoke.jsonl
```

and `~/.config/systemd/user/kscope-smoke.timer`:

```ini
[Unit]
Description=Run the CUDA Explorer smoke check every morning

[Timer]
OnCalendar=*-*-* 08:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

Then run `systemctl --user daemon-reload && systemctl --user enable --now kscope-smoke.timer`. The unit is a
`oneshot` with bounded timeouts, so runs cannot pile up, and a non-zero exit marks the unit failed in
`systemctl --user list-units --failed`. Keep the log on a disk rather than in a RAM-backed `/tmp`.

## Where to look when it goes red

| symptom | first place to look |
|---|---|
| `serve_status` or any serve check unreachable | the serve's log; the serve died |
| `viewer_archs` unreachable | the viewer's process and its data root |
| `textedit_dump` 409 | the artifact was rebuilt; dump again, never apply an old file |
| `boundary` ok:false or the wrong backend | the default boundary's server: a dedicated machine and its tunnel, or the Modal deployment and credentials. Run no kernels until the backend matches the boundary |
| `vsass_offline` fails while everything else is green | the code or the Python environment; `git diff` on `src/lineinfo_split/vsass.py` |
| everything red | the machine, not the studio |
