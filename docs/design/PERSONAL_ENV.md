# The environment of a person's process

On a personal-retention install, a person's warm parent, the serve forked from it and every process that serve
starts begin with an environment of their own, never the operator's serve's. The environment is built by
`studio/kernelscope/src/lineinfo_split/serve/zygote.py:person_environment`, and
[PERSONAL_RETENTION.md](PERSONAL_RETENTION.md) explains why each person runs in a serve of their own. Paths below
under `serve/` are in `studio/kernelscope/src/lineinfo_split/`.

Crossing is opt-in. A name reaches a person's process only when it is one of these:

- a name whose row in the env registry `core/rsi_core/env.tsv` carries a fifth field `personal`
  (`core/rsi_core/env.py:Var.personal`);
- one of the toolchain's fixed names in `core/rsi_core/proc.py:TOOL_ENV_ALLOW`, such as `PATH`, `HOME`, `TMPDIR`
  and `LD_LIBRARY_PATH`, except the three `MODAL_*` names, which point at the operator's Modal credential file;
- one of the interpreter's own names or a locale category, each by its full name (`zygote.py:_INTERPRETER_NAMES`
  and `_LOCALE_NAMES`), so an operator's invented `PYTHON_*` or `LC_*` name stays out;
- a network setting (`zygote.py:network_name`): one of the four proxy names httpx reads (`http_proxy`,
  `https_proxy`, `all_proxy`, `no_proxy`) in any case, `REQUEST_METHOD`, or one of the four certificate settings
  (`SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`). A proxy setting stays out when its
  value holds an `@`, a `?`, a `#` or a control character, because such a value may carry a credential
  (`zygote.py:proxy_withheld`).

`person_environment` then sets two names of its own. `KBOX_MCP_DISCOVER=0` stops a person's process from finding a
KernelBox in a config directory. `RES_OPTIONS=use-vc` makes glibc ask the resolver over TCP, because a person's
process may open no UDP socket ([PERSONAL_JAIL.md](PERSONAL_JAIL.md) lists that rule).

Nothing else crosses, whatever its name or value looks like. The reason is that rules which judge a name or a value
cannot catch a secret in the value of an ordinary-looking name: a token in a package index's path
(`KBOX_CUDA_WHEEL_INDEX`), a key assigned inside a command (`SASS_SUGGEST_LLM_CMD`), or a credential whose name a
word list misses. No prefix crosses either, because a prefix admits any name an operator invents. nvcc's own three
settings, `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS` and `NVCC_CCBIN`, cross because their rows are marked. A person's
process still hands its own tools what `core/rsi_core/proc.py:tool_env` allows, prefixes included, but only the
names that crossed are there to hand on.

So the warm parent holds no secret, and nor does the guest serve that is forked from it for visitors
(`serve/guests.py`). Everything a person's serve needs beyond this environment comes in its start config from its
front (`serve/personal_backend.py:_bootstrap`), as the sections below describe.

## Adding a name

A name that a person's process reads but that does not cross takes its default there. Leaving a needed name out
therefore turns that setting off for people without any message, and letting the wrong name in can leak the
operator's secret into every person's process. Mark a name `personal` in `core/rsi_core/env.tsv` only when both of
these hold:

1. code that a person's serve, its op workers or the tools they start actually reads the name, and
2. its value can never be a credential, a command, a path to the operator's own files, or an outside URL that may
   carry a credential.

The marked rows today cover the KernelBox client's timeouts and retries (`KBOX_MCP_*` but never `KBOX_MCP_URL` or
`KBOX_MCP_TOKEN`), nvdisasm's cache and slot settings, the resolvers of the SASS tools (`SASS_ISA_*`, `SASS_BIN`
and the like), the scheduler's and stall model's switches in `sass-isa/tools/stall/`, the SASS editor's and the
workflow pool's settings in `kerneltools`, and KernelScope's own build, run and trace settings. The registry is the
list of record, so this note does not repeat it.

## The people's KernelBox

The install names the people's KernelBox with `KSCOPE_PERSONAL_KBOX_URL` and `KSCOPE_PERSONAL_KBOX_TOKEN`. Neither
crosses. The front reads the pair and sends each person's serve, in its start config, the URL and that person's own
credential made from the token (`serve/private_remote.py:person_kbox`). The serve passes them to
`zygote.py:person_kernelbox`, which removes the root serve's KernelBox names from `os.environ` and from what
`/proc/self/environ` shows (`personal_backend.py:scrub_environment`) and sets the pair as the process's own
`KBOX_MCP_URL` and `KBOX_MCP_TOKEN`. Its forks inherit them, and whoever holds that credential acts at KernelBox
only as that person. The serve also gets a KernelBox client id of its own, so the root's client id never reaches
a person's forks.

Without both names, a person's fork is GPU-off and refuses GPU work in plain words without contacting any
KernelBox. It is also GPU-off when the proxy the front reaches that KernelBox through is one that
`proxy_withheld` keeps out (`zygote.py:person_proxy_refusal`), so a person's call never takes a different way to
the KernelBox than the front's.

## Names a person's process reads that stay out on purpose

Each group below is read by code that a person's process imports, and each stays out for the reason given.

### Credentials, and settings only the front or the operator's serve reads

- `XDG_CONFIG_HOME` names the folder that holds the install's endpoint key (`saved_endpoint.py:key_path`). A
  person's serve reads no key file. Its front sends it an HMAC of the person's id under the install's key
  (`saved_endpoint.py:person_key`), which `_bootstrap` hands to `saved_endpoint.use_key`. So a person's records
  digest KernelBox endpoints under a key that no file beside their data holds. `use_key` also sets
  `KSCOPE_ENDPOINT_KEY_FILE=off`, so a process the serve starts afresh keeps no key at all rather than make one.
- `KSCOPE_ZYGOTE_EXTRA_ARCHS` stays the operator's serve's setting, because a person's warm parent warms only its
  own arch (`zygote.py:extra_archs` ignores the name when `personal` is set).
- `KSCOPE_ALLOWED_HOSTS` lists the extra host names a serve with nothing in front of it answers for
  (`serve/principal.py:foreign_request`). Only a person's front reaches their serve, so the name has no use there.
- `KSCOPE_GUEST_EXTRA_ARCHES` and `KSCOPE_GUEST_SCHED` are read by the front alone
  (`serve/person_cgroups.py:extra_arches` and `serve/guest_sched.py:folder`). The front sends the guest serve the
  number of extra arches whose memory fits (`guest_arches`) and the scheduler folder (`guest_sched`) in its start config.
- `KSCOPE_BOUNDARY_BY_ARCH` routes the operator's runs to the root's KernelBox boundaries by arch
  (`serve/server.py:boundary_by_arch`). A person's serve runs on the people's KernelBox from its start config, where
  those boundary names mean nothing.
- `KSCOPE_PERSON_MEM_MAX` and `KSCOPE_PEOPLE_MEM_MAX` are the front's memory caps (`serve/person_cgroups.py`). A
  person's process receives its own cap as `RSI_MEMORY_MAX` (`core/rsi_core/proc.py`).
- `KSCOPE_PERSON_BUILDS_PER_HOUR`, `KSCOPE_PERSON_GPU_RUNS_PER_HOUR` and `KSCOPE_PERSON_REQUEST_RATE` set limits that
  the front enforces (`serve/person_budget.py`, `serve/person_rate.py`), so a person's serve never needs them.
- `KSCOPE_REQUIRE_PERSON_ISOLATION` is read by the front (`serve/people.py`), which hands a person's serve only
  `require_person_isolation` in its start config.
- `KSCOPE_RUN_PREBOOT` boots a Run's GPU while its build compiles (`serve/run_preboot.py`), and the owner pays for
  each boot, even for a build that fails. The front's hourly budget counts a person's runs but not boots, so a
  person's process boots nothing and the switch stays the operator's.
- `KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES` and `KSCOPE_OPERATOR_RUN_TIMEOUT_MAX_S` raise run limits for the owner's own
  work. They stay out so that no person ever gets a raised limit, and `sasspatch.py:operator_limits_apply` refuses
  both in a person's backend whatever its environment holds.
- `KSCOPE_PERSONAL_KBOX_URL` and `KSCOPE_PERSONAL_KBOX_TOKEN`, as the section above explains.

### An operator's command, library or outside URL

Names such as `SASS_SUGGEST_LLM_CMD` and `KBOX_CUDA_WHEEL_INDEX` may carry a credential. A person's process never asks
the operator's model to rank suggestions and installs nothing from the operator's package index, so these stay out.

### The native libraries' switches and library overrides

A person's process takes the default, which is the native library built and checked by the serve's own checkout
(`scripts/native_libs.py`). A person must never point a process at another shared library through a `*_LIB`
override, nor switch to a legacy Python path. The switches that select the Python reference implementations
(`CUDAPARSERS_NATIVE`, `KSCOPE_FAST_NATIVE`, `TIMING_NATIVE`) stay operator-only for the same reason, and so does
`SASS_SCHED_RS_NATIVE_LIB`, the Rust scheduler's library. `SASS_SCHED_RS`, which chooses the Rust scheduler over
the Python one, does cross, so a person's process uses the scheduler the operator chose.

`SASS_ENGINE_NATIVE` works the other way round. Its default is the `sass serve` subprocess, and the switch asks for
the engine inside the process. A person's process takes the subprocess, and in a guest build's worker
`sass-isa/tools/sass_client.py:_refuse_native` refuses the library anyway, because a schema loaded inside the
worker would break its memory limits.

### The NVRTC include jail's chroot

`KBOX_NVRTC_CHROOT_DIR` and `KBOX_NVRTC_CHROOT_USER` are set by the GPU image
(`studio/kernelbox/python/kernelbox/modal_shared.py:_nvrtc_chroot_env`) and read by the jail
(`studio/kerneltools/python/kerneltools/include_jail.py`). They stay out, so a person can never point the jail at
another directory or run its compile as another user.

### The two links every page shows

`KSCOPE_REPO_URL` and `KSCOPE_ISA_VIEWER_URL` may hold a URL with credentials, so a person's serve gets them from
its start config instead (`serve/people_store.py:public_links`). The front sends the repo link in the checked form
the About box shows, and the viewer's URL only when it names no user, password, query or fragment. A token in the
path of either link would still reach the person's serve, but the pages already show that person the same two
links, so it is no secret from them.

### The operator's caches, stores and roots

A person's process keeps its caches in its own workdir, through the `XDG_CACHE_HOME`, `TMPDIR` and
`NVDISASM_CACHE_DB` that `serve/personal_backend.py:environment` sets, and may not read or write the operator's.
`XDG_CACHE_HOME` and `TMPDIR` cross and are then overridden. The operator's other cache and store locations stay
out, so they take their defaults under these folders.

### Names a person's serve sets for itself

- `KSCOPE_SPAWNED_AFTER_NS` is set by `serve/pipe_memo.py:stamp_child` just before each tutorial or install child
  starts. The operator's value does not cross.
- `SASS_SCHED_FASTLOAD_DIR` is set only by the guest serve, to the guests' scheduler folder its start config names
  (`_bootstrap`, using `guest_sched.FASTLOAD_DIR_ENV`). The operator's value does not cross, so a person's serve keeps
  the bundle's own fast-load cache.
- `KSCOPE_ENDPOINT_KEY_FILE` is set to `off` by `saved_endpoint.use_key`, as described above.

### Toolchain selectors and the oracle switch

`core/rsi_core/toolkit.py:record` writes every name in `SELECTOR_ENV` into a build's record of what selected its
tools. Many of them cross (`CUDA_HOME`, `KG_TOOLKIT_EPOCH`, nvcc's three settings and others), but the ones that do
not, such as the Triton tool paths and `CCACHE_DIR`, are recorded as unset in a person's process, which is what its
tools see.
`KBOX_CUDA_STRICT=0` lets an install without the pinned nvdisasm oracle fall back to the host's nvdisasm, and lets
kerneltools compile with an NVRTC that is not the pin (`toolkit.py:cuda_best_effort`, `prefer_oracle`). It stays out,
so a person's process is strict, as the default is everywhere.

### Debug output on stderr

Debug switches that print to stderr are pointless in a person's process, because `personal_backend._bootstrap` and
`personal_backend.confine_worker` point file descriptors 1 and 2 at `/dev/null`. A worker may serve several kernels,
so even a private log could keep a deleted kernel's compiler messages. One consequence for debugging: a grep of a
serve log for a print made inside a person's serve, the guest serve or their op workers finds nothing and proves
nothing. Read the process's state through `/proc`, or make the build's reply carry the fact.

### Names only native code or the C library reads

The registry is built from the repo's Python, so a few names read by native tools have no row: cuda-edit's
`CUDA_EDIT_CACHE_DIR` and `CUDA_EDIT_LINEMAP_PROBE_MIN`, the sass engine's `SASS_ASM_TRACE`, `SASS_ASM_STATS` and
`SASS_REPAIR_DEBUG`, and the nvdisasm fork server's `NVFS_*` settings other than `NVFS_REAL_NVDISASM`, which
`core/rsi_core/nvdisasm/` sets itself for the daemons it starts. None of these crosses, so each takes its default, and cuda-edit keeps its cache under the
person's own `XDG_CACHE_HOME`. Names that the C library or a numeric library reads, such as `MALLOC_ARENA_MAX`, `OMP_NUM_THREADS`
and `TZ`, are not marked and stay out too.
