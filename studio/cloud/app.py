"""Run KernelScope, the ISA viewer and their authenticated front door on Modal.
GPU work crosses the KernelBox MCP boundary. Settings are versioned in the Dict;
one fenced lease holder mirrors studio state to the Volume. Preemptible and
nonpreemptible web functions redirect to whichever the settings select.
Run uv run deploy.py at the checkout root. See docs/modal.md for recovery.
"""
from __future__ import annotations

import glob
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

if sys.modules.get("app", sys.modules[__name__]) is not sys.modules[__name__]:
    raise ImportError(f"app is loaded already, and {__name__} would be a second copy that shares its state")
sys.modules.setdefault("app", sys.modules[__name__])

_IMAGE_READY_AT = time.time()

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if len(HERE.parents) > 1 else HERE
if modal.is_local():
    for _p in (REPO / "studio" / "kernelbox" / "python", REPO / "studio" / "kerneltools" / "python",
               REPO / "core", HERE):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from rsi_core import deploy_guard as _deploy_guard
    # The studio deploys only through deploy.py deploy or the installer, which mark the `modal deploy` they start
    # as theirs; any other refuses at once, before any lookup, and so does one under the router's name, given by
    # --name or as the studio's own (KG_STUDIO_APP, which deploy.py and the installer refuse too)
    try:
        _UNSUPPORTED = _deploy_guard.unsupported_deploy(
            studio=True, router=os.environ.get("KG_STUDIO_APP", "cudaexplorer-studio") == _deploy_guard.ROUTER_APP)
    except _deploy_guard.Refused as _exc:
        _UNSUPPORTED = f"refused `modal deploy` of studio/cloud/app.py: {_exc}. Nothing was deployed"
    if _UNSUPPORTED:
        raise SystemExit(f"[deploy] {_UNSUPPORTED}.")
    _deploy_guard.refuse_raw_modal_deploy("studio/cloud/app.py (deploy it with "
                                          "studio/cloud/deploy.py deploy --env <env>)",
                                          root=REPO)

APP_NAME = os.environ.get("KG_STUDIO_APP", "cudaexplorer-studio")
# Full and fast package definitions are coupled to installer/deploy preflight.
PACKAGE_ARCHES = {"full": "sm_75,sm_80,sm_89,sm_90a,sm_100a,sm_103a,sm_120a",
                  "fast": "sm_89,sm_90a,sm_100a,sm_103a,sm_120a"}
PACKAGE_NAMED = os.environ.get("KG_STUDIO_PACKAGE", "").strip() or None
PACKAGE = PACKAGE_NAMED or "full"
if PACKAGE not in PACKAGE_ARCHES:
    raise SystemExit(f"KG_STUDIO_PACKAGE={PACKAGE!r}: one of {', '.join(PACKAGE_ARCHES)}")
DEFAULT_ARCHES = PACKAGE_ARCHES[PACKAGE]
ARCHES = os.environ.get("KG_STUDIO_ARCHES", DEFAULT_ARCHES)
# The studio image's base: plain Ubuntu, to which the image adds NVIDIA's CUDA 13.5 wheels and Nsight Compute.
SLIM_BASE_IMAGE = "ubuntu:24.04"
PORT = 8000
REGION = os.environ.get("KG_STUDIO_REGION", "") or None
# Where Modal takes in every request to the web functions: they set no routing_region, so Modal's default. A
# container placed far from it pays the distance on every request (docs/perf/EDIT_LOOP.md section 16).
ROUTING_REGION = "us-east"
# cpu-only (KG_CPU_ONLY=1, bootstrap --cpu-only, deploy.py deploy --cpu-only): the studio has no
# KernelBox, so nothing here calls one or manages its apps, and the serve refuses GPU work
# (rsi_core.serve_mode, read the same way here: an image build step has no rsi_core on its path).
# It reaches the containers through the deployment Secret only (CPU_ONLY_FN_ENV, below).
_CPU_ONLY_RAW = os.environ.get("KG_CPU_ONLY", "").strip()
if _CPU_ONLY_RAW not in ("", "0", "1"):
    raise SystemExit(f"KG_CPU_ONLY={_CPU_ONLY_RAW!r} is invalid: 1 is on, 0 or unset is off")
CPU_ONLY = _CPU_ONLY_RAW == "1"
# The web functions' address labels. A new install draws a 10-hex-digit suffix once, so its addresses are
# <app>-<suffix> and <app>-np-<suffix> and the app-named address answers 404; unset, they are the app name
# as before. The deploy shell names it: deploy.py hands app.py its token file's, bootstrap.py its recovered
# one. A Secret of its own carries it to the containers (LABEL_SUFFIX_SECRETS), so one image serves both,
# and there only the door's hop between the two reads it (_app_control.py), with the hosts' source the
# deploy found (WEB_SOURCE_ENV), which a host too long to read it from needs; the studio's named Secret keeps
# the installer's recovery copy under another key (deploy.py:LABEL_SUFFIX_COPY), which nothing here reads.
# A deploy refuses a malformed suffix, then an address that would move, which it asks Modal for itself
# (deploy.py:check_addresses); a container takes the value as it is, so no value can stop its import.
LABEL_SUFFIX_ENV = "KG_STUDIO_LABEL_SUFFIX"
WEB_SOURCE_ENV = "KG_STUDIO_WEB_SOURCE"
LABEL_SUFFIX = os.environ.get(LABEL_SUFFIX_ENV, "").strip()
WEB_LABEL = f"{APP_NAME}-{LABEL_SUFFIX}" if LABEL_SUFFIX else APP_NAME
WEB_NP_LABEL = f"{APP_NAME}-np-{LABEL_SUFFIX}" if LABEL_SUFFIX else f"{APP_NAME}-np"
WEB_SOURCE = ""
if modal.is_local():
    if LABEL_SUFFIX and not _deploy_guard.is_label_suffix(LABEL_SUFFIX):
        raise SystemExit(f"{LABEL_SUFFIX_ENV}={LABEL_SUFFIX!r} is invalid: 10 lowercase hex digits, or unset")
    try:                                                 # None outside a `modal deploy`, the installer's included
        _DEPLOY_ENV = _deploy_guard.modal_deploy_target(APP_NAME)
    except _deploy_guard.Refused as _exc:
        raise SystemExit(f"[deploy] refused `modal deploy` of studio/cloud/app.py: {_exc}. Nothing was "
                         "deployed.") from None
    if _DEPLOY_ENV is not None:
        import deploy as _deploy                         # studio/cloud/deploy.py, beside this file
        WEB_SOURCE = _deploy.check_addresses(APP_NAME, _DEPLOY_ENV, LABEL_SUFFIX, door=True)["source"]
CPU_ONLY_WHY = "this studio is cpu-only: it has no KernelBox and runs nothing on a GPU"
MCP_NOTES = (
    "KernelScope and its GPUs (a KernelBox) run on Modal here. "
    "(1) A GPU type with no warm container can take up to about a minute to start: if "
    "your client gives up first, the server keeps going; read status and runs before "
    "retrying, and pass lock_wait to queue behind it. "
    "(2) A kernel the batch pipeline built refuses propose_version under its own name: "
    "build it under <name>_live, its editable copy. "
    "(3) artifact_slice names the source orig_source.")
# Modal ENV rejects quote characters in these refusal messages.
FAST_NCU_WHY = ("Nsight Compute (ncu) is not available in the fast package, so the "
                "per-instruction page of a profile cannot be read here: use ktime and SASS "
                "traces, or deploy the full package (KG_STUDIO_PACKAGE=full, "
                "or --package full in the install cell OPTIONS)")
FAST_ARCH_WHY = ("it is not in the fast package; deploy the full package "
                 "(KG_STUDIO_PACKAGE=full, or --package full in the install cell OPTIONS) "
                 "for every arch")
if CPU_ONLY:          # no GPU, so nothing of KernelBox, NCU or GPU start-up to say
    MCP_NOTES = ("KernelScope runs on Modal here, cpu-only: it builds, splits and edits SASS and "
                 "shows the tutorials' recorded GPU results, but runs nothing on a GPU. "
                 "(1) A kernel the batch pipeline built refuses propose_version under its own "
                 "name: build it under <name>_live, its editable copy. "
                 "(2) artifact_slice names the source orig_source."
                 + (f" (3) This is the fast package: scheduler data for {DEFAULT_ARCHES} only."
                    if PACKAGE == "fast" else ""))
elif PACKAGE == "fast":
    MCP_NOTES += (" (4) This is the fast package: no Nsight Compute, so no NCU profiles or "
                  "per-instruction profile pages (use ktime and SASS traces), and scheduler "
                  f"data for {DEFAULT_ARCHES} only.")
else:
    MCP_NOTES += (" (4) Nsight Compute: KernelScope's profile {name, function} runs it on the "
                  "full package, and KernelBox's own profile_cubin is open to any tier "
                  "(capabilities.profile_cubin says so). ktime and SASS traces work "
                  "everywhere.")
if not CPU_ONLY:      # Modal's web hop, cold starts and capacity, for every GPU deployment
    MCP_NOTES += (" (5) Every call pays Modal's web hop, about 0.12 s from Europe, so ask for the "
                  "compact forms and put every arm of an A/B in one call. A call longer than 150 s "
                  "comes back through Modal's redirect on its own, so wait for it rather than retry. "
                  "After an idle spell the first call waits 11-14 s and the first run 5-10 s more, "
                  "and a 500 on that first call (Modal taking a memory snapshot) is safe to retry once. "
                  "(6) A run refused because no GPU container was seen for it within KernelBox's GPU "
                  "task timeout (KBOX_MCP_GPU_TASK_TIMEOUT_S, 300 s when the installer deployed "
                  "KernelBox, else 120 s) is most likely not the kernel's fault, though it may still "
                  "have run. The refusal says where it waited: in the "
                  "server's admission queue, for KernelBox's GPU image to import, or for Modal to "
                  "place it. A placement wait is Modal's capacity, so retry later or pick another GPU "
                  "of the same arch family, such as RTX-PRO-6000 for Blackwell.")

# Snapshot imports/viewer only; restore state before KernelScope starts.
SNAPSHOT = os.environ.get("KG_STUDIO_SNAPSHOT", "1") != "0"
R = "/opt/kg/repo"                 # the checkout, in the image
BIN = "/opt/kg/bin"
STALL = "/opt/kg/stall"            # the installed scheduler bundle
IDENTITY_BAKED = "/opt/kg/identity.baked.json"   # the verifier identity's bake, outside its trees
IMPORT_PTXAS = "/opt/kg/import-ptxas"            # the import check's exact ptxas builds
IMPORT_PTXAS_PINS = REPO / "studio/kernelscope/src/lineinfo_split/import_ptxas.json"
STATE = "/state"                   # KernelScope's data and work: local disk
VOL = "/vol"                       # the data Volume's mount
LEASE_S = 45

# The container's CPUs: Modal reserves the request and lets a burst reach the limit. KernelScope's ops
# fork speculations only within the reservation (KSCOPE_FORK_CPUS, serve/fair_forks.py), since the
# cgroup it reads shows the limit.
CPU_REQUEST, CPU_LIMIT = 2.0, 8.0
FORK_CPUS = max(1, int(CPU_REQUEST))

# Lane budgets read the cgroup limit; an explicit env override disables that rule.
MEMORY_LIMIT_MIB = 32768
MEMORY_REQUEST_DEFAULT_GIB = 4
MEMORY_REQUEST_MIN_GIB = 4
MEMORY_REQUEST_MAX_GIB = MEMORY_LIMIT_MIB // 1024
MEMORY_REQUEST_ENV = "KG_STUDIO_MEMORY_REQUEST_GIB"

# Image build can import this module before sibling modules are available.
DEFAULTS = {"warm_minutes": 3, "nonpreemptible": False,
            "persist_mode": "essentials", "persist_cap_mb": 4096,
            "kbox_router": "scale-to-zero", "kbox_router_idle_min": 3,
            "memory_request_gib": MEMORY_REQUEST_DEFAULT_GIB}
MAX_WARM_MIN = 360
MAX_KBOX_IDLE_MIN = 60
KBOX_ROUTERS = ("scale-to-zero", "always-on")
KBOX_APP = "kernelbox"
KBOX_GPU_APP = "kernelbox-gpu"
KBOX_GPU_POOL = ("TrustedGpu", "run_batch")
KBOX_GPU_WARM_DICT = "kbox-gpu-warm"
# KernelBox's own (modal_sandbox.TRUSTED_GPU_SCALEDOWN, GPU_WARM_STATE_DICT; gpu_app_state's deploy
# records: the Dict, then its last-ready and latest keys)
KBOX_GPU_IDLE_DEFAULT_S = 5
KBOX_GPU_DEPLOY = ("kbox-gpu-app", "ready", "deploy")
RELEASE_WHAT = ("router", "gpus", "studio", "all")
RESTORE_PREFIX = "release_restore:"
RELEASING_KEY = "release_until"
OFFER_HOLD_KEY = "offer_hold_until"     # a container's start-up offer holds it until then
# The last real request, flushed apart from last_activity. last_activity is the
# guard's idle clock and counts a running job's sightings, so a start that took the job hold's
# ceiling from it would push the ceiling forward each restart.
LAST_REQUEST_KEY = "last_request"
# The start-up offers of one tutorial set that never got the serve's answer: counted
# here before each is posted, because an offer that kills its container dies before the serve's
# own count of cut-off offers reaches the Volume. OFFER_MAX_TRIES is the serve's MAX_ATTEMPTS
# (lineinfo_split/tutorial_bundle.py), so neither count lets a set be tried more often.
OFFER_TRIES_KEY = "offer_tries"
OFFER_MAX_TRIES = 3
# The tutorial module's offered record (tutorial_bundle.OFFERED_FILE and OFFERED_SCHEMA). The
# image's tutorial bake writes one into the seed, naming the set it baked (set_hash).
OFFERED_FILE, OFFERED_SCHEMA = "tutorials_offered.json", "tutorial-offered@1"
KBOX_CIQ_TERMINAL = {"completed", "failed", "cancelled", "timed_out", "interrupted"}
RELEASE_WAIT_S = 90.0
SETTINGS_COPY = "deployment/settings.json"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(f"{APP_NAME}-data", create_if_missing=True)
state = modal.Dict.from_name(f"{APP_NAME}-state", create_if_missing=True)
secret = modal.Secret.from_name(APP_NAME)

def _sparse_keep():
    rules = []
    for line in (REPO / "scripts" / "macos" / "sparse-serve.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rules.append(line)

    def match(pat: str, rel: str) -> bool:
        pat = pat.strip("/")
        if pat == "*":
            return True
        if "*" in pat:
            import fnmatch
            head = "/".join(rel.split("/")[:pat.count("/") + 1])
            return fnmatch.fnmatch(head, pat)
        return rel == pat or rel.startswith(pat + "/")

    def keep(rel: str) -> bool:
        ok = False
        for r in rules:                  # git's rule: the last match wins
            neg = r.startswith("!")
            if match(r[1:] if neg else r, rel):
                ok = not neg
        return ok
    return keep


# Modal anchors ignore patterns at the copied dir, so nested caches need **/; a shipped file
# rewritten after a build starts (a .pyc another image job recompiles) makes Modal refuse the build.
STALLTOOL_IGNORE = ("**/__pycache__", "**/*.pyc")
_KEEP = None
_NEVER = (".git", ".venv", ".venvs", "target", "build", "__pycache__", ".pytest_cache",
          "node_modules", ".mypy_cache")
#: the native libraries the installer builds, as (crate or workspace folder, library stem, cargo package or ""): the ones
#: the Python loads, the Rust scheduler's among them, which it loads while SASS_SCHED_RS is on (scripts/native_libs.py
#: LIBS, which extra-tests/core/test_native_lib_lists.py holds this to)
NATIVE_LIBS = (("sass-isa/native/cfgwalk", "cfgwalk", ""), ("sass-isa/native/stallwalk", "stallwalk", ""),
               ("studio/kernelscope/native/tracedec", "tracedec", ""), ("core/native/idwalk", "idwalk", ""),
               ("sass-isa/native/regflow", "regflow", ""), ("cudaparsers/ffi", "cudaparsers_ffi", ""),
               ("sass-isa/native/sassrw", "sassrw", ""), ("sass-isa/native/viewerstore", "viewerstore", ""),
               ("sass-isa/native/timing", "timing", ""), ("sass-isa/sched_rs", "sass_sched_rs", "sass-sched-ffi"))
# The image's Python (_python_command): python-build-standalone's CPython 3.12.16, put over the 3.12.1
# that Modal 1.5.5's add_python mounts, whose SQLite is older than SQLITE_MIN. The sha256 is
# the release's SHA256SUMS line and GitHub's digest of the asset (both read 2026-12-10).
PY_STANDALONE_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
                     "cpython-3.12.16%2B20261201-x86_64-unknown-linux-gnu-install_only.tar.gz")
PY_STANDALONE_SHA256 = "ed82eead6b80ced86c75b6c7ecaa204e2dc4cb5b780eea0475f68414595afe55"
#: the oldest SQLite the item store runs on: json_valid's flags argument (items.database.check_runtime)
SQLITE_MIN = (3, 45)


#: the course's trees: their lessons, plans and recorded captures go only into the maintainer's own self-host
#: installs (whose bundle uses _repo_ignore alone), never into a hosted image
_COURSE_TREES = ("studio/kernelscope/demos/lessons", "studio/kernelscope/demos/case_studies")


def _repo_ignore(path: Path) -> bool:
    global _KEEP
    if _KEEP is None:
        _KEEP = _sparse_keep()
    rel = path.as_posix()
    rel = rel[2:] if rel.startswith("./") else rel      # not lstrip: a dot-dir keeps its dot
    if any(part in _NEVER for part in rel.split("/")):
        return True
    return not _KEEP(rel)


SEEDGEN_SHA256 = "94e01002068f59de28fe5cf11b5542ff0375d64600b1b70514d4be34753e6192"


BUNDLE_PIN_TIMEOUT_S = 300
WARM_BAKE_TIMEOUT_S = 600
#: the line warm.py prints when it starts on the Rust scheduler's context under SASS_SCHED_RS=1 (its RUST_PHASE)
WARM_RUST_PHASE = "now the Rust scheduler's context"


def _bake_caches(*, jobs: int = 1, verify: bool = False):
    """Warm independent architectures in separate processes within the image build budget."""
    from concurrent.futures import ThreadPoolExecutor
    env = dict(os.environ)
    sched = ARCHES_BAKED.split(",")
    fallback = [] if SERVE_FALLBACK_ARCH in sched else [SERVE_FALLBACK_ARCH]
    sources = {Path(p).parent.name: Path(p) for p in glob.glob(f"{R}/sass-isa/schemas/*/rw_synth.json*")}
    synths = set(sources)
    rw_only = sorted(synths - set(sched) - set(fallback))
    # Fleet evidence reads the per-architecture rw_synth tables, independently
    # of scheduler floors and Rust contexts. A complete personal image can
    # prepare just those tables first and reserve one worker for the fleet.
    overlap = verify and jobs > 1 and not fallback and synths == set(sched)
    failed, rust_broken, t0 = [], [], time.time()
    todo = ([(a, []) for a in sched] + [(a, ["--tables-only"]) for a in fallback]
            + [(a, ["--rw-only"]) for a in rw_only])

    def bake(job):
        arch, extra = job
        start = time.monotonic()
        try:
            result = subprocess.run([sys.executable, f"{HERE_IN_IMAGE}/warm.py", arch, *extra],
                                    env=env, capture_output=True, text=True, timeout=WARM_BAKE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            result = None
        return result, time.monotonic() - start

    def checked(args):
        subprocess.run([sys.executable, f"{HERE_IN_IMAGE}/warm.py", *args],
                       env=env, check=True, timeout=WARM_BAKE_TIMEOUT_S)

    def size(arch):
        # Put the longest loads at the front. Missing tables must still
        # reach the ordinary check and produce the same diagnostics.
        try:
            return sources[arch].stat().st_size if arch in sources else 0
        except OSError:
            return 0

    def results():
        if jobs == 1:
            yield from map(bake, todo)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                if overlap:
                    # No fleet reader can race the creation of a synth table.
                    order = sorted(sched, key=size, reverse=True)
                    list(pool.map(checked, ([arch, "--rw-only"] for arch in order)))
                    print(f"bake: read/write tables ready in {time.time() - t0:.1f}s. "
                          "Building fleet evidence alongside scheduler caches.", flush=True)
                    fleet = pool.submit(checked, [SERVE_FALLBACK_ARCH, f"--jobs={jobs}", "--fleet"])
                order = sorted(range(len(todo)), key=lambda i: size(todo[i][0]), reverse=True)
                pending = {i: pool.submit(bake, todo[i]) for i in order}
                for i in range(len(todo)):
                    yield pending[i].result()
                if overlap:
                    fleet.result()

    # Keep diagnostics in architecture order and account for every process,
    # including timeouts and failures that happen beside a slower build.
    for (arch, extra), (r, elapsed) in zip(todo, results(), strict=True):
        what = f"bake {arch}{' (' + extra[0][2:] + ')' if extra else ''}"
        if r is None:
            failed.append(arch)
            print(f"{what}: FAILED (timed out after {WARM_BAKE_TIMEOUT_S}s)", flush=True)
            continue
        tail = (r.stdout + r.stderr)[-400:].strip()
        if r.returncode:
            # A failure once warm.py started on the Rust scheduler's context (SASS_SCHED_RS=1) stops the image.
            # No library, a stale one, a failed export or a crash is what the serve's first fill_cubin or --sched
            # call on this arch would meet too, since the Rust scheduler never falls back to Python, and a context
            # the fast-load cache does not keep means a broken cache folder, so every cold serve would build it
            # again. Only a kill by SIGKILL (the memory cap's) or a timeout is a slow or crowded box, which costs
            # run time only, so that arch is one more failed arch.
            if r.returncode != -signal.SIGKILL and WARM_RUST_PHASE in r.stdout:
                rust_broken.append(arch)
            else:
                failed.append(arch)
            print(f"{what}: FAILED (rc {r.returncode}) after {elapsed:.1f}s: {tail}",
                  flush=True)
        else:
            print(f"{what}: {elapsed:.1f}s {tail}", flush=True)
    print(f"bake: {len(todo) - len(failed) - len(rust_broken)} of {len(todo)} arches baked in "
          f"{time.time() - t0:.1f}s"
          + (f"; FAILED (paid at run time instead): {', '.join(failed)}" if failed else ""), flush=True)
    if rust_broken:
        raise SystemExit(f"bake: the Rust scheduler's context failed for {', '.join(rust_broken)} (its lines are "
                         "above), so the image is not built")
    if verify:
        # Serial and partial builds finish the synth tiers with the scheduler
        # tables. Always reopen the complete cache in a fresh process.
        if failed:
            raise SystemExit(f"bake: incomplete scheduler cache for {', '.join(failed)}")
        if not overlap:
            checked([SERVE_FALLBACK_ARCH, "--fleet"])
        checked([*sched, "--check"])
        print(f"bake: verified all {len(sched)} scheduler caches and fleet evidence "
              f"in {time.time() - t0:.1f}s total", flush=True)


HERE_IN_IMAGE = f"{R}/studio/cloud"
ZYGOTE_READY = "/tmp/kg-zygote.ready"            # kszygote.py READY
ZYGOTE_TIMELINE = "/tmp/kg-zygote.timeline"      # kszygote.py TIMELINE
ZYGOTE_LIMIT_S = 150.0    # a serve started from the zygote that is not up by then: the plain start
VIEWER_TRIES = 3          # starts of the ISA viewer before it is reported failed
SERVE_FALLBACK_ARCH = "sm_89"
ARCHES_BAKED = ARCHES

# Link packages whose import roots differ from their repo directories.
PYLINK_DIR = "/opt/kg/pypath"
PYLINKS = {"numscope": "studio/numscope"}

_ENV = {
    "PYTHONPATH": ":".join([f"{R}/studio/kernelscope/src", f"{R}/studio/kernelbox/python",
                            f"{R}/studio/kerneltools/python",
                            f"{R}/core", PYLINK_DIR,
                            f"{R}/torchgraph", f"{R}/studio/cloud"]),
    "PYTHONDONTWRITEBYTECODE": "1",
    "SASS_SCHED_FASTLOAD_KEEP_DAYS": "0",
    # The warm process that compile workers fork from loads these engines beside the default GPU's, so the first
    # inline-SASS patch for a B200 or an RTX PRO 6000 need not (about 850 MiB each, shared by the workers).
    "KSCOPE_ZYGOTE_EXTRA_ARCHS": "sm_100a sm_120a",
    # What the warm workers and that process may hold together. The default for a container, 3 GiB here, is about what
    # the process holds alone, so workers were retired and warm-ups skipped with most of the 32 GiB limit free.
    "KSCOPE_WORKER_MEM_BUDGET_GB": "12",
    "SASS_SERVE_BIN": f"{BIN}/sass", "CUDA_EDIT": f"{BIN}/cuda-edit",
    "SASS_SCHED_DATA": STALL, "SASS_RW_LEARNED": f"{STALL}/learned_rw_v3.json",
    "KG_STUDIO_ARCHES": ARCHES, "KG_STUDIO_APP": APP_NAME,
    "KG_STUDIO_REGION": REGION or "",
    "KG_STUDIO_SNAPSHOT": "1" if SNAPSHOT else "0",
}
if PACKAGE != "full":
    _ENV.update({"KG_STUDIO_PACKAGE": PACKAGE, "KSCOPE_NCU_UNAVAILABLE": FAST_NCU_WHY,
                 "KSCOPE_ABSENT_ARCH_NOTE": FAST_ARCH_WHY, "VIEWER_ABSENT_ARCH_NOTE": FAST_ARCH_WHY})


def _compile(*dirs: str) -> str:
    ds = [f"{R}/{d}" for d in dirs]
    return ("python -c \"import compileall, os, sys; "
            "ds = [d for d in sys.argv[1:] if os.path.isdir(d)]; "
            "ok = all([compileall.compile_dir(d, quiet=1, workers=0) for d in ds]); "
            "print('byte-compiled', ds, '' if ok else '(some files failed: they compile at run time)')\" "
            + " ".join(ds))


# Keep nvcc device compilation, cubin readers, headers, runtime/stubs and ncu import.
SLIM_SPEC = {
    "cuda": ["compat", "compute-sanitizer", "extras/CUPTI", "extras/Debugger", "bin/compute-sanitizer",
             "bin/tileiras", "bin/cuda-gdb*", "bin/ncu-ui", "bin/nsys", "bin/nsys-ui", "bin/nsight-sys"],
    "lib_prefixes": ["libcublas", "libcufft", "libcufile", "libcurand", "libcusolver", "libcusparse", "libnpp",
                     "libnvjpeg", "libnvblas", "libcupti", "libnvperf_", "libpcsamplingutil", "libcheckpoint"],
    "lib_keep_static": ["libcudart_static.a"],
    "ncu": ["host", "docs", "extras", "ncu-ui"],
    "ncu_target": "linux-desktop-glibc_2_11_3-x64",
    "other": ["usr/local/bin/nsys", "usr/local/bin/nsys-ui", "opt/nvidia/nsight-systems"],
}


def _in_root(p: str, rootr: str, *, resolve_target: bool = False) -> bool:
    import os as _os
    target = _os.path.realpath(p if resolve_target else _os.path.dirname(p.rstrip("/")))
    return target == rootr or target.startswith(rootr.rstrip("/") + "/")


def _prune_guard(rootr: str, paths: list, label: str, verb: str = "delete") -> list:
    outside = [p for p in paths if not _in_root(p, rootr)]
    if outside:
        raise SystemExit(f"{label}: refusing to {verb} outside {rootr}: {outside[:5]}")
    return paths


def _delete_path(v: str, *, count_dirs: bool = False) -> tuple:
    import os as _os
    import shutil as _shutil
    if not (_os.path.isdir(v) and not _os.path.islink(v)):
        size = _os.lstat(v).st_size
        _os.unlink(v)
        return 1, size
    n = size = 0
    for d, ds, fs in _os.walk(v):
        sized = fs if count_dirs else fs + [x for x in ds if _os.path.islink(_os.path.join(d, x))]
        n += len(fs) + len(ds) if count_dirs else len(sized)
        size += sum(_os.lstat(_os.path.join(d, x)).st_size for x in sized)
    _shutil.rmtree(v)
    return n + (1 if count_dirs else 0), size


def _run_image_checks(label: str, prefix: str, root: str, probe_code: str, build_steps, *,
                      run_ldconfig: bool = False, check_fn=None) -> dict:
    import os as _os, shutil as _shutil, subprocess as _sp, tempfile as _tf
    checked, tmp = {}, _tf.mkdtemp(prefix=prefix)       # /tmp: never exported, removed below
    try:
        if run_ldconfig and root == "/" and _os.geteuid() == 0:
            _sp.run(["ldconfig"], check=True)
        src = _os.path.join(tmp, "probe.cu")
        with open(src, "w") as f:
            f.write(probe_code)
        cubin = _os.path.join(tmp, "probe.cubin")
        steps, env = build_steps(tmp, _os.path.join(root, "usr/local/cuda/bin"), src, cubin)
        for name, argv in steps.items():
            r = _sp.run(argv, capture_output=True, text=True, timeout=600, cwd=tmp, env=env)
            ok = r.returncode == 0 if check_fn is None else check_fn(name, r)
            checked[name] = ok
            if not ok:
                shown = " ".join(argv[:3] if label == "diet" else argv)
                raise SystemExit(f"{label} check {name} failed (rc {r.returncode}): {shown}\n"
                                 f"{(r.stdout + r.stderr)[-2000:]}")
        print(f"{label}: checked {', '.join(checked)}", flush=True)
        return checked
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)


def _prune_victims(victims: list, rootr: str, fn_name: str, prefix: str) -> dict:
    _prune_guard(rootr, victims, fn_name)
    totals = [_delete_path(v) for v in victims]
    n, size = sum(c for c, _ in totals), sum(b for _, b in totals)
    print(f"{prefix}: deleted {n} files, {size / 1e9:.2f} GB ({len(victims)} paths)", flush=True)
    return {"paths": len(victims), "files": n, "bytes": size, "checked": {}}


def _assert_gone(checked: dict, key: str, left: list, msg: str, limit: "int | None" = None) -> None:
    checked[key] = not left
    if left:
        raise SystemExit(f"{msg}: {left[:limit] if limit else left}")


def _slim_toolkit(spec, root: str = "/", check: bool = True) -> dict:
    import glob as _glob, os as _os
    rootr = _os.path.realpath(root)
    cuda = _os.path.join(root, "usr/local/cuda")
    lib = _os.path.join(cuda, "targets/x86_64-linux/lib")
    spec = spec or {"cuda": [], "lib_prefixes": [], "lib_keep_static": None, "ncu": [],
                    "ncu_target": None, "other": []}
    victims = [p for pat in spec["cuda"] for p in _glob.glob(_os.path.join(cuda, pat))]
    if _os.path.isdir(lib) and spec["lib_keep_static"] is not None:
        victims.extend(_os.path.join(lib, n) for n in sorted(_os.listdir(lib))
                       if n.startswith(tuple(spec["lib_prefixes"])) or (
                           n.endswith("_static.a") and n not in spec["lib_keep_static"]))
    for ver in sorted(_glob.glob(_os.path.join(root, "opt/nvidia/nsight-compute/*/"))
                      if spec["ncu_target"] else []):
        victims += [_os.path.join(ver, n) for n in spec["ncu"]]
        victims += [t.rstrip("/") for t in sorted(_glob.glob(_os.path.join(ver, "target/*/")))
                    if _os.path.basename(t.rstrip("/")) != spec["ncu_target"]]
    victims = [v for v in dict.fromkeys(victims + [_os.path.join(root, p) for p in spec["other"]])
               if _os.path.lexists(v)]
    sample = None
    if check:
        reps = _glob.glob(_os.path.join(root, "opt/nvidia/nsight-compute/*/extras/**/*.ncu-rep"), recursive=True)
        if reps:
            with open(min(reps, key=_os.path.getsize), "rb") as f:
                sample = f.read()
    out = _prune_victims(victims, rootr, "_slim_toolkit", "slim")
    if not check:
        return out
    probe_code = ("#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cuda_fp8.h>\n"
                  "#include <cooperative_groups.h>\n#include <mma.h>\n#include <cuda/barrier>\n"
                  "#include <cub/cub.cuh>\n#include <cublas_v2.h>\n#include <curand_kernel.h>\n"
                  "__global__ void probe(float *o) {\n"
                  "  curandStatePhilox4_32_10_t s; curand_init(1, threadIdx.x, 0, &s);\n"
                  "  o[threadIdx.x] = __bfloat162float(__float2bfloat16(curand_uniform(&s)));\n}\n")

    def build_steps(tmp, b, src, cubin):
        report = None
        if sample is not None:
            report = _os.path.join(tmp, "sample.ncu-rep")
            with open(report, "wb") as f:
                f.write(sample)
        vers = sorted(_glob.glob(_os.path.join(root, "opt/nvidia/nsight-compute/*/ncu")),
                      key=lambda p: [int(x) if x.isdigit() else -1
                                     for x in _os.path.basename(_os.path.dirname(p)).split(".")])
        if report is None or not vers:
            raise SystemExit("slim check: no Nsight Compute sample report (extras/) or no "
                             "nsight-compute/<ver>/ncu to prove `ncu --import` with")
        page = ["--page", "source", "--csv", "--print-source", "sass", "--print-kernel-base", "mangled"]
        return ({"cubin": [f"{b}/nvcc", "-arch=sm_90a", "-O3", "-lineinfo", "-cubin", src, "-o", cubin],
                 "ptx": [f"{b}/nvcc", "-arch=sm_120a", "-lineinfo", "-ptx", src, "-o", src + ".ptx"],
                 "deps": [f"{b}/nvcc", "-arch=sm_100a", "-M", "-MT", "x", src],
                 "nvdisasm": [f"{b}/nvdisasm", "-c", "-hex", cubin],
                 "cuobjdump": [f"{b}/cuobjdump", "-elf", cubin], "ncu": [f"{b}/ncu", "--version"],
                 "ncu_import": [f"{b}/ncu", "--import", report, *page],
                 "ncu_import_ver": [vers[-1], "--import", report, *page]},
                dict(_os.environ, HOME=_os.path.join(tmp, "home")))

    out["checked"] = _run_image_checks(
        "slim", "kg-slim.", root, probe_code, build_steps, run_ldconfig=True,
        check_fn=lambda name, r: r.returncode == 0 and (not name.startswith("ncu_import") or '"Address"' in r.stdout))
    return out


NO_NCU_SPEC = ["opt/nvidia/nsight-compute", "usr/local/cuda/bin/ncu", "usr/local/cuda/bin/ncu-ui",
               "usr/local/cuda-*/bin/ncu", "usr/local/cuda-*/bin/ncu-ui", "usr/local/bin/ncu",
               "usr/local/cuda/nsight-compute*", "usr/local/cuda-*/nsight-compute*"]


def _drop_nsight_compute(spec, root: str = "/", check: bool = True) -> dict:
    import glob as _glob, os as _os, shutil as _shutil
    rootr, victims, seen = _os.path.realpath(root), [], set()
    for pat in spec:
        for v in sorted(_glob.glob(_os.path.join(root, pat))):
            key = (_os.path.realpath(_os.path.dirname(v.rstrip("/"))), _os.path.basename(v.rstrip("/")))
            if key not in seen and _os.path.lexists(v):
                seen.add(key)
                victims.append(v)
    out = _prune_victims(victims, rootr, "_drop_nsight_compute", "no-ncu")
    if not check:
        return out
    left = [p for p in [_os.path.join(root, "usr/local/cuda/bin/ncu"),
                        *_glob.glob(_os.path.join(root, "opt/nvidia/nsight-compute*"))] if _os.path.lexists(p)]
    if root == "/":
        left += [p for p in [_shutil.which("ncu")] if p]
    _assert_gone(out["checked"], "no_ncu", left, "no-ncu check: Nsight Compute is still in the image")
    probe_code = ("#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cub/cub.cuh>\n"
                  "__global__ void probe(float *o) { o[threadIdx.x] = "
                  "__bfloat162float(__float2bfloat16(1.5f)); }\n")

    def build_steps(_tmp, b, src, cubin):
        tool = {t: _os.path.realpath(f"{b}/{t}") for t in ("nvcc", "nvdisasm", "cuobjdump")}
        return {"cubin": [tool["nvcc"], "-arch=sm_89", "-lineinfo", "-cubin", src, "-o", cubin],
                "nvdisasm": [tool["nvdisasm"], "-c", "-hex", cubin],
                "cuobjdump": [tool["cuobjdump"], "-elf", cubin]}, None

    out["checked"].update(_run_image_checks("no-ncu", "kg-noncu.", root, probe_code, build_steps))
    return out


# Diet only removes duplicate bytes/debug data and unused tooling; no runtime rebuild.
DIET_SPEC = {
    "twins": [["usr/local/lib/libpython3.*.so", "{name}.1.0"],
              ["usr/local/cuda/targets/x86_64-linux/lib/libnvvm.so.4", "../../../nvvm/lib64/libnvvm.so.4"]],
    "orphans": ["usr/local/cuda/nvvm/lib64/libnvvm.so.*.*"],
    "strip": ["usr/local/lib", "usr/local/bin"],
    "delete": [
        "var/lib/apt/lists/*", "usr/local/lib/python3.*/site-packages/pip",
        "usr/local/lib/python3.*/site-packages/pip-*.dist-info", "usr/local/bin/pip", "usr/local/bin/pip3",
        "usr/local/bin/pip3.*", "usr/local/lib/python3.*/site-packages/*/tests",
        "usr/local/lib/python3.*/site-packages/*/*/tests", "usr/local/lib/python3.*/site-packages/*/*/*/tests",
        "usr/share/doc/*", "usr/share/man/*", "usr/share/locale/*", "usr/share/info/*",
        "usr/share/lintian/*", "var/lib/dpkg/info/*"],
    "unused": {
        "nvrtc": ["usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so*",
                  "usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so*",
                  "usr/local/cuda/targets/x86_64-linux/lib/libnvJitLink.so*"],
        "gcc": ["usr/libexec/gcc/x86_64-linux-gnu/*/lto1", "usr/bin/lto-dump*",
                "usr/bin/x86_64-linux-gnu-lto-dump*", "usr/lib/gcc/x86_64-linux-gnu/*/lib*san.*",
                "usr/lib/gcc/x86_64-linux-gnu/*/lib*san_preinit.o", "usr/lib/x86_64-linux-gnu/lib*san.so*",
                "usr/lib/x86_64-linux-gnu/libc.a", "usr/lib/x86_64-linux-gnu/libm.a",
                "usr/lib/x86_64-linux-gnu/libm-*.a"],
        # Tcl/Tk 8 is Modal's add_python's, 9 (its libraries only _tkinter loads) PY_STANDALONE_URL's
        "tk": ["usr/local/lib/tcl[89]*", "usr/local/lib/tk[89]*", "usr/local/lib/Tix*", "usr/local/lib/itcl*",
               "usr/local/lib/thread[23]*", "usr/local/lib/libtcl9*", "usr/local/lib/python3.*/tkinter",
               "usr/local/lib/python3.*/idlelib",
               "usr/local/lib/python3.*/turtledemo", "usr/local/lib/python3.*/turtle.py",
               "usr/local/lib/python3.*/lib2to3", "usr/local/lib/python3.*/ensurepip",
               "usr/local/lib/python3.*/lib-dynload/_tkinter*", "usr/local/bin/idle3*", "usr/local/bin/2to3*"],
        "perl": ["usr/bin/perl", "usr/bin/perl5*", "usr/bin/perlbug", "usr/bin/perlthanks",
                 "usr/bin/perlivp", "usr/bin/perldoc", "usr/bin/cpan", "usr/bin/cpan5*",
                 "usr/lib/x86_64-linux-gnu/perl", "usr/lib/x86_64-linux-gnu/perl5",
                 "usr/lib/x86_64-linux-gnu/perl-base", "usr/lib/x86_64-linux-gnu/libperl.so*",
                 "usr/share/perl", "usr/share/perl5"]},
    "package_list": ["var/lib/dpkg/status", "opt/kg/dpkg-list.txt"],
}


def _diet(spec, root: str = "/", check: bool = True) -> dict:
    import glob as _glob, os as _os, shutil as _shutil, subprocess as _sp, sys as _sys, tempfile as _tf
    rootr = _os.path.realpath(root)

    def touch(pat):
        return _prune_guard(rootr, sorted(_glob.glob(_os.path.join(root, pat))), "_diet", "touch")

    def same(a, b):
        if _os.path.getsize(a) != _os.path.getsize(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while (x := fa.read(1 << 20)) == (y := fb.read(1 << 20)):
                if not x:
                    return True
        return False

    def real_files(pat):
        return [f for f in touch(pat) if not _os.path.islink(f) and _os.path.isfile(f)]

    out = {"linked": [], "deleted": [], "stripped": 0, "bytes": 0, "kept": [], "checked": {}, "cuts": {}}
    for pat, twin in spec["twins"]:
        for copy in real_files(pat):
            rel = twin.format(name=_os.path.basename(copy))
            target = _os.path.join(_os.path.dirname(copy), rel)
            _prune_guard(rootr, [target], "_diet", "touch")
            if not (_os.path.isfile(target) and _in_root(target, rootr, resolve_target=True)):
                out["kept"].append(f"{copy}: no {rel} beside it")
            elif _os.path.samefile(copy, target):
                out["kept"].append(f"{copy}: already one file with {rel} (a hard link)")
            elif not same(copy, target):
                out["kept"].append(f"{copy}: not the same bytes as {rel}")
            else:
                out["bytes"] += _os.lstat(copy).st_size
                tmp = copy + ".diet-link"
                _os.symlink(rel, tmp)
                _os.replace(tmp, copy)
                out["linked"].append(copy)
    for pat in spec["orphans"]:
        for f in real_files(pat):
            d = _os.path.dirname(f)
            named = {_os.path.normpath(_os.path.join(d, _os.readlink(_os.path.join(d, n))))
                     for n in _os.listdir(d) if _os.path.islink(_os.path.join(d, n))}
            if _os.path.normpath(f) not in named:
                out["bytes"] += _os.lstat(f).st_size
                _os.unlink(f)
                out["deleted"].append(f)
    if spec.get("package_list"):
        src, dst = (_os.path.join(root, p) for p in spec["package_list"])
        _prune_guard(rootr, [src, dst], "_diet", "touch")
        if _os.path.isfile(src):
            with open(src, encoding="utf-8", errors="replace") as fh:
                paras = fh.read().split("\n\n")
            rows = ["\t".join(f.get(k, "") for k in ("Package", "Version", "Architecture", "Status"))
                    for para in paras
                    for f in [{k: v.strip() for line in para.splitlines()
                               if line[:1] not in (" ", "\t") and ":" in line for k, _, v in [line.partition(":")]}]
                    if f.get("Package")]
            _os.makedirs(_os.path.dirname(dst), exist_ok=True)
            if not _in_root(_os.path.dirname(dst), rootr, resolve_target=True):
                raise SystemExit(f"_diet: refusing to write {dst}: its directory is outside {rootr}")
            # Replace a path through an exclusive temp file; never follow a destination symlink.
            fd, tmp = _tf.mkstemp(dir=_os.path.dirname(dst), prefix=".dpkg-list.")
            try:
                with _os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write("".join(r + "\n" for r in sorted(rows)))
                _os.chmod(tmp, 0o644)
                _os.replace(tmp, dst)
            except BaseException:
                if _os.path.lexists(tmp):
                    _os.unlink(tmp)
                raise
    cuts = [(None, p) for p in spec["delete"]] + [(c, p) for c, ps in (spec.get("unused") or {}).items() for p in ps]
    for cut, pat in cuts:
        for v in touch(pat):
            try:
                _os.lstat(v)
            except FileNotFoundError:
                continue            # reached twice (an alias link to a package dir): gone already
            entries, size = _delete_path(v, count_dirs=True)
            out["bytes"] += size
            out["deleted"].append(v)
            if cut:
                c = out["cuts"].setdefault(cut, {"paths": 0, "entries": 0, "bytes": 0})
                c["paths"], c["entries"], c["bytes"] = c["paths"] + 1, c["entries"] + entries, c["bytes"] + size
    strip = _shutil.which("strip")
    for top in spec["strip"]:
        top = _os.path.join(root, top)
        if not _os.path.isdir(top):
            continue
        if strip is None:
            raise SystemExit("_diet: no `strip` (binutils) to strip debug sections with")
        for d, _ds, fs in _os.walk(top):
            for f in fs:
                p = _os.path.join(d, f)
                if _os.path.islink(p) or not _os.path.isfile(p) or not _in_root(p, rootr):
                    continue
                with open(p, "rb") as fh:
                    if fh.read(4) != b"\x7fELF" or b".debug_info" not in fh.read():
                        continue
                size, tmp = _os.path.getsize(p), p + ".diet-strip"
                r = _sp.run([strip, "--strip-debug", "-o", tmp, p], capture_output=True, text=True)
                if r.returncode or not _os.path.isfile(tmp):
                    if _os.path.exists(tmp):
                        _os.unlink(tmp)
                    out["kept"].append(f"{p}: strip failed: {(r.stderr or '').strip()[:200]}")
                    continue
                _shutil.copymode(p, tmp)
                saved = size - _os.path.getsize(tmp)
                _os.replace(tmp, p)        # a new inode: a running process keeps its mapping
                out["stripped"] += 1
                out["bytes"] += max(saved, 0)
    print(f"diet: {len(out['linked'])} linked, {len(out['deleted'])} deleted, {out['stripped']} "
          f"stripped, {out['bytes'] / 1e9:.2f} GB" + (f"; kept: {out['kept']}" if out["kept"] else ""),
          flush=True)
    for cut, c in sorted(out["cuts"].items()):
        print(f"diet: unused {cut}: {c['entries']} entries, {c['bytes'] / 1e6:.1f} MB ({c['paths']} paths)",
              flush=True)
    if not check:
        return out
    left = [p for pats in (spec.get("unused") or {}).values() for pat in pats
            for p in _glob.glob(_os.path.join(root, pat))]
    _assert_gone(out["checked"], "unused_gone", left, "diet check unused_gone failed: still in the image", 10)
    probe_code = ("#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n"
                  "__global__ void probe(float *o) { o[threadIdx.x] = "
                  "__bfloat162float(__float2bfloat16(1.5f)); }\n")

    def build_steps(tmp, b, src, cubin):
        py = ("import ctypes, sqlite3, ssl, zlib, numpy, yaml, zstandard, h5py, hdf5plugin, sys\n"
              "import os, clang.cindex as ci\n"
              "ci.Config.set_library_file(os.path.join(os.path.dirname(ci.__file__), 'native', 'libclang.so'))\n"
              "ci.Index.create()\n"
              "cfg = hdf5plugin.get_config()\n"
              "missing = set(cfg.build_config.embedded_filters) - set(cfg.registered_filters)\n"
              "assert not missing, f'hdf5plugin filters not registered: {sorted(missing)}'\n"
              "a = numpy.arange(4096, dtype='f4')\n"
              "with h5py.File(sys.argv[1], 'w') as f:\n"
              "    f.create_dataset('x', data=a, **hdf5plugin.Blosc2(cname='lz4', clevel=5))\n"
              "with h5py.File(sys.argv[1]) as f:\n"
              "    assert (f['x'][...] == a).all()\n"
              "assert zstandard.ZstdDecompressor().decompress(zstandard.ZstdCompressor().compress(b'kg' * 99)) == b'kg' * 99\n"
              "print('diet python ok', sys.version.split()[0])\n")
        tool = {t: _os.path.realpath(f"{b}/{t}") for t in ("nvcc", "nvdisasm")}
        return {"python": [_sys.executable, "-c", py, _os.path.join(tmp, "probe.h5")],
                "cubin": [tool["nvcc"], "-arch=sm_90a", "-lineinfo", "-cubin", src, "-o", cubin],
                "deps": [tool["nvcc"], "-arch=sm_90a", "-M", src, "-o", _os.path.join(tmp, "probe.d")],
                "nvdisasm": [tool["nvdisasm"], "-c", "-hex", cubin]}, None

    out["checked"].update(_run_image_checks("diet", "kg-diet.", root, probe_code, build_steps, run_ldconfig=True))
    return out


SEED_DIR = "/opt/kg/seed"
SEED_KERNELS = ("complex_math", "gemm", "loopy")      # studio/kernelscope/tests/kernels/<name>.cu
SEED_ARCH = os.environ.get("KG_STUDIO_SEED_ARCH", "sm_89")
TUTORIAL_ARCH = SEED_ARCH


def _bind_app_modules() -> tuple:
    """Load sibling Deployment mixins and image helpers when studio/cloud is on sys.path."""
    try:
        import _app_control
        import _app_image
        import _app_serves
        import _app_sync
    except ImportError as exc:
        if exc.name not in {"_app_control", "_app_image", "_app_serves", "_app_sync"}:
            raise
        return ()
    _app_image._LINKS = None
    g = globals()
    for name in _app_image.__all__:
        g[name] = getattr(_app_image, name)
    return (_app_sync._AppSyncMixin, _app_serves._AppServesMixin,
            _app_control._AppControlMixin, _app_image._AppImageMixin)


def _modal_shared():
    from kernelbox import modal_shared
    return modal_shared


_MIXIN_BASES = _bind_app_modules()


# A pulled image baked _ENV at its release: these reach its containers through the deployment
# Secret instead.
_DEPLOYMENT_ENV = ("KG_STUDIO_APP", "KG_STUDIO_REGION", "KG_STUDIO_SNAPSHOT")
PULLED_IMAGE = modal.is_local() and bool(os.environ.get("KG_STUDIO_IMAGE", "").strip())
# cpu-only belongs to the deployment, never to the image, so it is never in _ENV: a built image
# stays the GPU install's own (cached, its bakes unchanged), and every container, pulled or built,
# the guard's small image included, reads it from the deployment Secret. It is there only when it
# is on, so a default deploy's Secret is unchanged.
CPU_ONLY_FN_ENV = {"KG_CPU_ONLY": "1"} if CPU_ONLY and modal.is_local() else {}

# KernelScope's endpoint key (studio/kernelscope/src/lineinfo_split/saved_endpoint.py), under which its saved
# records name the KernelBox endpoint a call went to. The container keeps no ~/.config across a restart, so
# the hosted studio keeps the key in the Modal Secret ENDPOINT_KEY_SECRET, as ENDPOINT_KEY_ENV (64 hex
# digits), which `deploy.py endpoint-key` makes once from a value it draws itself and never prints. `deploy.py
# deploy` attaches it when it exists and sets ENDPOINT_KEY_SECRET_ENV, which the deployment Secret then
# carries to the containers, so their import attaches the same Secrets (Modal hydrates them by position);
# it is there only when it is on, so a deploy without it is unchanged. A deploy before the Secret exists
# works as before: KernelScope makes a new key at each start, and the records saved before it name an
# endpoint it can no longer check.
ENDPOINT_KEY_SECRET = f"{APP_NAME}-endpoint-key"
ENDPOINT_KEY_ENV = "KSCOPE_ENDPOINT_KEY"
ENDPOINT_KEY_SECRET_ENV = "KG_STUDIO_ENDPOINT_KEY_SECRET"
ENDPOINT_KEY_ATTACHED = os.environ.get(ENDPOINT_KEY_SECRET_ENV, "").strip() == "1"
ENDPOINT_KEY_SECRETS = [modal.Secret.from_name(ENDPOINT_KEY_SECRET)] if ENDPOINT_KEY_ATTACHED else []
#: where a container writes the key for KernelScope (KSCOPE_ENDPOINT_KEY_FILE): its own default, outside
#: the Volume and the saved state
ENDPOINT_KEY_FILE = os.path.join(os.path.expanduser("~"), ".config", "kernelscope", "endpoint-key")


def take_endpoint_key() -> tuple:
    """``(key, what the boot record says of it)``: the 32 bytes the Secret gives this container, taken out
    of this process's environment, so no child it starts inherits them, or None when the Secret is not
    attached or its value is not 64 hex digits. Never logs the key."""
    raw = os.environ.pop(ENDPOINT_KEY_ENV, None)
    if raw is None:
        return None, (f"no Secret {ENDPOINT_KEY_SECRET}: KernelScope makes a new key at this start, so the "
                      "records saved before it name an endpoint it cannot check")
    try:
        key = bytes.fromhex(raw.strip())
    except ValueError:
        key = b""
    if len(key) != 32:
        return None, (f"the Secret {ENDPOINT_KEY_SECRET}'s {ENDPOINT_KEY_ENV} is not 64 hex digits: KernelScope "
                      "makes a new key at this start")
    return key, f"the Secret {ENDPOINT_KEY_SECRET}'s"


def write_endpoint_key(key: bytes) -> "str | None":
    """Write ``key`` whole to ENDPOINT_KEY_FILE, a regular file only this user may read, where KernelScope
    reads it -> None, or why it could not."""
    from rsi_core.io import atomic_write_bytes    # not at import: an image build step has no rsi_core
    try:
        os.makedirs(os.path.dirname(ENDPOINT_KEY_FILE), mode=0o700, exist_ok=True)
        atomic_write_bytes(ENDPOINT_KEY_FILE, key, mode=0o600)
    except OSError as exc:
        return f"not written ({type(exc).__name__}): KernelScope makes a new key at this start"
    return None


# A pulled image keeps the release's example projects, which name the card they were built for (the
# L4). The install's own GPU sets the arch of the tutorials it offers and of the serve's fallback.
DEPLOYMENT_FN_ENV = {**({k: _ENV[k] for k in _DEPLOYMENT_ENV} if PULLED_IMAGE else {}),
                     **({"KG_STUDIO_SEED_ARCH": SEED_ARCH} if PULLED_IMAGE else {}),
                     **CPU_ONLY_FN_ENV,
                     **({ENDPOINT_KEY_SECRET_ENV: "1"} if ENDPOINT_KEY_ATTACHED and modal.is_local() else {})}


DEPLOYMENT_FN_STAMP = _deploy_stamp() if modal.is_local() else {}
# Secret order is positional: always one deployment Secret first; named Secret wins.
DEPLOYMENT_FN_SECRETS = [modal.Secret.from_dict({
    "KG_STUDIO_DEPLOY_ENV": "secret" if PULLED_IMAGE else ("image" if modal.is_local() else "container"),
    **DEPLOYMENT_FN_ENV, **DEPLOYMENT_FN_STAMP})]
# The address suffix rides in a Secret of its own, last in every function's list, because a later Secret
# wins: a container then reads the suffix this deploy labelled its web functions with, whatever key a named
# Secret (the studio's, the endpoint key's) holds ("" for an install without one), and the hosts' source
# the deploy found. Always one Secret, so the list keeps its positions.
LABEL_SUFFIX_SECRETS = [modal.Secret.from_dict({LABEL_SUFFIX_ENV: LABEL_SUFFIX if modal.is_local() else "",
                                                WEB_SOURCE_ENV: WEB_SOURCE})]


image = _studio_image() if modal.is_local() else modal.Image.debian_slim()
if PULLED_IMAGE:
    guard_image = image
else:
    guard_image = modal.Image.debian_slim(python_version="3.12").env({"KG_STUDIO_APP": APP_NAME})
    if modal.is_local():   # the guard reads the settings too (/root is on its path)
        guard_image = (guard_image.add_local_file(str(HERE / "versioned.py"), "/root/versioned.py")
                       .add_local_file(str(HERE / "guard_policy.py"), "/root/guard_policy.py"))


def _settings_store():
    import versioned          # compare-and-set: see versioned.py for why
    return versioned.Versioned(state, "settings")


def _merged(got) -> dict:
    got = got or {}
    return {**DEFAULTS, **{k: v for k, v in got.items() if k in DEFAULTS}}


def load_settings_rev() -> tuple:
    """(revision, settings): the revision orders reads (newer replaces older)."""
    n, got = _settings_store().head()
    return n, _merged(got)


def load_settings() -> dict:
    return load_settings_rev()[1]


def write_settings(change) -> tuple:
    return _settings_store().update(lambda got, n: change(_merged(got), n))


class StaleSettings(ValueError):
    http_status = 409


def check_settings(body: dict, current: dict) -> dict:
    if not isinstance(body, dict):
        raise ValueError("settings are a JSON object")
    new = dict(current)
    for k, v in body.items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown setting {k!r} (known: {', '.join(DEFAULTS)})")
        new[k] = v
    try:
        w = int(new["warm_minutes"])
    except (TypeError, ValueError, OverflowError):
        raise ValueError("warm_minutes is a whole number of minutes")
    if not 1 <= w <= MAX_WARM_MIN:
        raise ValueError(f"warm_minutes must be 1..{MAX_WARM_MIN} (6 hours at most)")
    new["warm_minutes"] = w
    if not isinstance(new["nonpreemptible"], bool):
        raise ValueError("nonpreemptible is true or false")
    import persist
    new["persist_mode"], new["persist_cap_mb"] = persist.check_settings(
        new["persist_mode"], new["persist_cap_mb"])
    if new["kbox_router"] not in KBOX_ROUTERS:
        raise ValueError(f"kbox_router is one of {', '.join(KBOX_ROUTERS)}")
    idle = new["kbox_router_idle_min"]
    if isinstance(idle, bool) or not isinstance(idle, int) or not 1 <= idle <= MAX_KBOX_IDLE_MIN:
        raise ValueError(f"kbox_router_idle_min is a whole number of minutes, 1..{MAX_KBOX_IDLE_MIN}")
    if not _memory_gib_ok(new["memory_request_gib"]):
        raise ValueError("memory_request_gib is a whole number of GiB, "
                         f"{MEMORY_REQUEST_MIN_GIB}..{MEMORY_REQUEST_MAX_GIB}")
    return new


INSTALLER_KEYS = frozenset({"memory_request_gib"})


def _installer_only(n: int, got) -> bool:
    return bool(n) and isinstance(got, dict) and bool(got) and set(got) <= INSTALLER_KEYS


class _NewerSettings(Exception):
    pass


def _memory_gib_ok(v) -> bool:
    return (not isinstance(v, bool) and isinstance(v, int)
            and MEMORY_REQUEST_MIN_GIB <= v <= MEMORY_REQUEST_MAX_GIB)


def _stored_settings():
    if not _STORED:
        import versioned
        try:
            got = versioned.Versioned(modal.Dict.from_name(f"{APP_NAME}-state"), "settings").head()[1]
        except modal.exception.NotFoundError:
            got = None
        _STORED.append(_merged(got) if got else None)
    return _STORED[0]


_STORED: list = []


# Image-build imports may have no siblings; keep these guard constants synchronized.
GUARD_SCHEDULED_ENV = "KG_STUDIO_GUARD_SCHEDULED"
GUARD_PERIOD_MIN = 30


def _guard_scheduled() -> tuple:
    """(is the guard scheduled?, why)."""
    if not modal.is_local():
        return os.environ.get(GUARD_SCHEDULED_ENV) == "1", "as deployed"
    import guard_policy       # a deploy: beside this file
    return guard_policy.decide(os.environ.get("KG_STUDIO_GUARD"), _stored_settings)


GUARD_SCHEDULED, GUARD_WHY = _guard_scheduled()
GUARD_SCHEDULE = modal.Period(minutes=GUARD_PERIOD_MIN) if GUARD_SCHEDULED else None
GUARD_ENV = {GUARD_SCHEDULED_ENV: "1" if GUARD_SCHEDULED else "0"}
if modal.is_local():
    print("[studio] guard schedule: " + (f"every {GUARD_PERIOD_MIN} min" if GUARD_SCHEDULED
                                         else "none") + f" ({GUARD_WHY})", flush=True)


def _memory_request() -> tuple:
    """(the web containers' memory request in GiB, why)."""
    raw = os.environ.get(MEMORY_REQUEST_ENV, "").strip()
    try:
        named = int(raw) if raw else None
    except ValueError:
        named = None
    rng = f"a whole number of GiB, {MEMORY_REQUEST_MIN_GIB}..{MEMORY_REQUEST_MAX_GIB}"
    if not modal.is_local():
        if _memory_gib_ok(named):
            return named, "as deployed"
        return MEMORY_REQUEST_DEFAULT_GIB, "an older deploy: the default"
    if raw:
        if not _memory_gib_ok(named):
            raise SystemExit(f"{MEMORY_REQUEST_ENV}={raw!r}: {rng}")
        return named, f"{MEMORY_REQUEST_ENV}={named}"
    try:
        got = _stored_settings()
    except Exception as exc:                       # noqa: BLE001 - not the default over an owner's 32
        raise SystemExit(f"[studio] memory request: the stored settings could not be read "
                         f"({type(exc).__name__}: {str(exc)[:200]}): set {MEMORY_REQUEST_ENV} "
                         "(deploy.py) or --memory-request (installer) to deploy anyway") from None
    if got is None:
        return MEMORY_REQUEST_DEFAULT_GIB, "no stored settings: the default"
    v = got["memory_request_gib"]
    if not _memory_gib_ok(v):
        return MEMORY_REQUEST_DEFAULT_GIB, f"the stored memory_request_gib {v!r} is not {rng}: the default"
    return v, "the stored settings"


MEMORY_REQUEST_GIB, MEMORY_WHY = _memory_request()
MEMORY_ENV = {MEMORY_REQUEST_ENV: str(MEMORY_REQUEST_GIB)}
if modal.is_local():
    print(f"[studio] memory: request {MEMORY_REQUEST_GIB} GiB, limit {MEMORY_LIMIT_MIB // 1024} GiB "
          f"({MEMORY_WHY})", flush=True)


def _ago(seconds: float) -> str:
    s = max(0.0, seconds)
    if s < 120:
        return f"{int(s)} s"
    if s < 90 * 60:
        return f"{int(s // 60)} min"
    return f"{int(s // 3600)} h"


def _utc(t: "float | None", ref: "float | None" = None) -> str:
    """A unix time as UTC words: the clock time alone on ``ref``'s day."""
    if t is None:
        return "an unknown time"
    day = time.strftime("%Y-%m-%d", time.gmtime(t))
    same = ref is not None and day == time.strftime("%Y-%m-%d", time.gmtime(ref))
    return time.strftime("%H:%M:%SZ" if same else "%Y-%m-%d %H:%M:%SZ", time.gmtime(t))


def _bytes(n: int) -> str:
    return f"{n >> 20} MB" if n >= 1 << 20 else f"{n >> 10} KB" if n >= 1 << 10 else f"{n} bytes"


def _save_line(f: dict, now: float) -> "str | None":
    if f["state"] not in ("behind", "frozen", "stalled"):
        return None
    age = (f"the last good save was {_ago(now - f['last_good_at'])} ago"
           if f["last_good_at"] is not None else "nothing was saved since this container started")
    n = f["unsaved_files"]
    what = (f"{n} file{'s' if n != 1 else ''} ({_bytes(f['unsaved_bytes'])}) not saved yet"
            if n else "")
    retry = ("; retrying" if f["state"] == "behind" and f.get("next_retry_s") is not None
             else "")
    return "; ".join(x for x in (f"Saving is {f['state']}: {age}", what, f["reason"]) if x) + retry


def guard_status(s: dict) -> dict:
    """What the status (and the console) say about the guard for settings ``s``."""
    import guard_policy       # the web container: on its PYTHONPATH (R/studio/cloud)
    why = guard_policy.needs(s)
    out = {"scheduled": GUARD_SCHEDULED, "needed": why,
           "effective_warm_minutes": s["warm_minutes"] if GUARD_SCHEDULED
           else min(s["warm_minutes"], guard_policy.WARM_HOLD_MIN)}
    if why and not GUARD_SCHEDULED:
        out["note"] = (f"warm_minutes {s['warm_minutes']} acts as {guard_policy.WARM_HOLD_MIN} "
                       "until the studio is deployed again with its guard: run the installer "
                       "again (an update) or `deploy.py deploy`; the guard then takes one of "
                       "Modal's 5 scheduled functions per workspace")
    elif GUARD_SCHEDULED and not why:
        out["note"] = ("the guard is scheduled but these settings do not need it: the next "
                       "update (or `deploy.py deploy`) leaves it out and frees its slot")
    return out


def memory_status(s: dict) -> dict:
    """What the status (and the console) say about the memory request for settings ``s``."""
    out = {"request_gib": MEMORY_REQUEST_GIB, "limit_gib": MEMORY_LIMIT_MIB // 1024,
           "setting_gib": s["memory_request_gib"]}
    if s["memory_request_gib"] != MEMORY_REQUEST_GIB:
        out["note"] = (f"the setting ({s['memory_request_gib']} GiB) applies at the next update: run "
                       "`uv run deploy.py` with the same environment")
    return out


KBOX_URL_DIR = "/tmp/kg-kbox-mcp"
NOTES_FILE = "/tmp/kg-deployment/notes.json"
# Restart notice stays outside mirrored data/work so restore cannot replay an old notice.
RESTART_FILE = "kg_restart.json"
KBOX_URL_POLL = (2.0, 300.0, 30.0)
# the prefix of every name KernelScope's KernelBox client reads (rsi_core.mcp): URL, token, token
# file, boundary and boundaries, config dir, posture. A cpu-only studio's serves get none of them.
KBOX_CLIENT_PREFIX = "KBOX_MCP_"
# The serve's KernelBox client id where its Secret names no agent (Deployment.start_serves)
SERVE_CLIENT_ID = "kscope-serve"
# the settings that act on KernelBox, which a cpu-only studio does not have
KBOX_SETTINGS = ("kbox_router", "kbox_router_idle_min")


KBOX_PENDING_HOST = "kernelbox-not-deployed-yet.invalid"


def kbox_url_pending(url) -> bool:
    import urllib.parse
    try:
        host = (urllib.parse.urlsplit((url or "").strip()).hostname or "").rstrip(".")
    except ValueError:
        return False
    return host == KBOX_PENDING_HOST


_kbox_url_lock = threading.Lock()


def learn_kbox_url() -> "str | None":
    if CPU_ONLY:
        return None
    try:
        web = modal.Function.from_name(KBOX_APP, "mcp_server").get_web_url()
    except Exception:                               # noqa: BLE001 — not deployed (yet)
        return None
    if not web:
        return None
    url = web.rstrip("/") + "/mcp"
    from rsi_core.io import atomic_write_text    # not at import: an image build step has no rsi_core
    with _kbox_url_lock:
        os.makedirs(KBOX_URL_DIR, mode=0o700, exist_ok=True)
        # learned again at every start, so never flushed
        atomic_write_text(os.path.join(KBOX_URL_DIR, "url"), url + "\n", fsync=False)
        os.environ["KBOX_MCP_URL"] = url
    return url


def kbox_url() -> "str | None":
    url = (os.environ.get("KBOX_MCP_URL") or "").strip()
    if not url:
        return None
    return learn_kbox_url() if kbox_url_pending(url) else url


def watch_kbox_url(stop: threading.Event) -> "str | None":
    if CPU_ONLY:
        return None
    fast_s, fast_for_s, slow_s = KBOX_URL_POLL
    t0 = time.time()
    while not stop.is_set():
        url = learn_kbox_url()
        if url:
            print(f"[studio] KernelBox's URL learnt after {time.time() - t0:.1f} s "
                  "(the Secret held the installer's placeholder)", flush=True)
            return url
        if stop.wait(fast_s if time.time() - t0 < fast_for_s else slow_s):
            break
    return None


def _kbox_router_fn():
    if CPU_ONLY:
        return None, CPU_ONLY_WHY
    url = (kbox_url() or "").rstrip("/")
    url = url[:-len("/mcp")] if url.endswith("/mcp") else url
    try:
        fn = modal.Function.from_name(KBOX_APP, "mcp_server")
        mine = (fn.get_web_url() or "").rstrip("/")
    except Exception as exc:                        # noqa: BLE001 — not deployed here
        return None, f"no {KBOX_APP} app in this workspace ({type(exc).__name__})"
    if not url or mine != url:
        return None, (f"the studio's KernelBox is not this workspace's {KBOX_APP} app; "
                      "its own deploy sets its router")
    return fn, None


def apply_kbox_router(s: dict) -> dict:
    """KernelBox's MCP router: always on (min_containers 1) or scaled to zero."""
    want = 1 if s["kbox_router"] == "always-on" else 0
    fn, why = _kbox_router_fn()
    if fn is None:
        return {"managed": False, "why": why}
    if want:
        fn.update_autoscaler(min_containers=1)
    else:
        fn.update_autoscaler(min_containers=0, scaledown_window=s["kbox_router_idle_min"] * 60)
    return {"managed": True, "router": s["kbox_router"], "min_containers": want,
            "idle_min": None if want else s["kbox_router_idle_min"]}


def _kbox_tool(name: str, args: dict) -> dict:
    """One KernelBox MCP tool call with the studio's own KernelBox token."""
    import urllib.request as ur
    if CPU_ONLY:
        raise RuntimeError(CPU_ONLY_WHY)
    url, tok = kbox_url(), os.environ.get("KBOX_MCP_TOKEN")
    if not url and kbox_url_pending(os.environ.get("KBOX_MCP_URL")):
        raise RuntimeError("KernelBox's URL is not known yet: its deploy has not "
                           "finished (the studio's Secret holds the installer's placeholder)")
    if not url or not tok:
        raise RuntimeError("the studio has no KernelBox URL or token")
    h = {"Authorization": "Bearer " + tok, "Content-Type": "application/json",
         "Accept": "application/json, text/event-stream"}

    def post(i, method, params, sid=None):
        hh = dict(h, **({"Mcp-Session-Id": sid} if sid else {}))
        r = ur.urlopen(ur.Request(url, data=json.dumps({"jsonrpc": "2.0", "id": i, "method": method,
                                                        "params": params}).encode(), headers=hh),
                       timeout=60)
        raw = r.read().decode()
        if "data:" in raw:
            raw = [ln[5:] for ln in raw.splitlines() if ln.startswith("data:")][-1]
        return json.loads(raw), r.headers.get("Mcp-Session-Id") or sid
    _, sid = post(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "cudaexplorer-studio", "version": "1"}})
    out, _ = post(2, "tools/call", {"name": name, "arguments": args}, sid)
    res = out.get("result") or {}
    text = (res.get("content") or [{}])[0].get("text") or "{}"
    if res.get("isError"):
        raise RuntimeError(text[:300])
    return json.loads(text)


def kbox_busy() -> dict:
    st = _kbox_tool("server_status", {})
    q = st.get("gpu_queue") or {}
    active = q.get("active")
    running = (q["active_count"] if "active_count" in q
               else sum(active.values()) if isinstance(active, dict) else 0)
    waiting = q.get("waiting") or 0
    busy = {"gpu_running": int(running or 0),
            "gpu_waiting": len(waiting) if isinstance(waiting, (list, dict)) else int(waiting),
            "campaigns": 0}
    # A failed campaign response is unknown activity, not an empty campaign list.
    caps = _kbox_tool("compileiq_capabilities", {}) or {}
    if caps.get("available"):
        if "open_campaigns" in caps:                # every token's, as KernelBox counts them
            busy["campaigns"] = int(caps["open_campaigns"] or 0)
        elif st.get("your_tier") != "admin":        # an older KernelBox: other tokens' are unknown
            raise RuntimeError("this KernelBox lists the studio's standard token only its own "
                               "CompileIQ campaigns")
        else:
            rows = (_kbox_tool("compileiq_list", {"limit": 100}) or {}).get("campaigns") or []
            busy["campaigns"] = sum(1 for c in rows if isinstance(c, dict)
                                    and c.get("status") not in KBOX_CIQ_TERMINAL)
    return busy


#: _drain reads a pool's runners this far apart while it waits for them to stop. Tests set it to 0 rather than
#: replacing time.sleep, which is the whole process's
DRAIN_POLL_S = 2


def _drain(stats, shorten, restore, label: str, wait_s: "float | None" = None) -> dict:
    st = stats()
    out = {"what": label, "running": st.num_total_runners}
    if not st.num_total_runners:
        out["result"] = "nothing running"
        return out
    shorten()
    t = time.time()
    wait_s = RELEASE_WAIT_S if wait_s is None else wait_s
    try:
        while time.time() - t < wait_s:
            time.sleep(DRAIN_POLL_S)
            st = stats()
            if not st.num_total_runners:
                break
    finally:
        if restore:
            restore()
    out["result"] = ("stopped" if not st.num_total_runners else
                     f"not stopped within {wait_s:.0f} s ({st.num_running_inputs} running); its "
                     "idle time is back, so it stops when that runs out")
    out["secs"] = round(time.time() - t, 1)
    return out


def release_router(s: dict, restore: bool = True) -> dict:
    fn, why = _kbox_router_fn()
    if fn is None:
        return {"what": "router", "result": "not managed here: " + why}
    if s["kbox_router"] == "always-on":
        return {"what": "router", "result": "kept: kbox_router is always-on"}
    if not fn.get_current_stats().num_total_runners:   # asking it would start it
        return {"what": "router", "running": 0, "result": "nothing running"}
    try:
        busy = kbox_busy()
    except Exception as exc:                        # noqa: BLE001 — unknown: keep it
        return {"what": "router", "result": f"kept: could not ask KernelBox what it is "
                                            f"running ({type(exc).__name__}: {exc})"}
    if any(busy.values()):
        return {"what": "router", "result": "kept: KernelBox is busy (" + ", ".join(
            f"{v} {k.replace('_', ' ')}" for k, v in busy.items() if v) + "); release it after"}
    idle = s["kbox_router_idle_min"] * 60
    return _drain(fn.get_current_stats,
                  lambda: fn.update_autoscaler(min_containers=0, scaledown_window=2),
                  (lambda: fn.update_autoscaler(min_containers=0, scaledown_window=idle))
                  if restore else None, "router")


def _kbox_gpu_types() -> list:
    """Every GPU type in KernelBox's GPU catalog. The web container imports the catalog module
    (its PYTHONPATH, ``_ENV``, holds the repo's packages), so the file is found where the package
    keeps it. A catalog that cannot be read raises GpuCatalogError naming why: an empty list
    would make release_gpus release nothing and still report success."""
    from kerneltools.gpu_catalog import catalog_gpu_types
    return list(catalog_gpu_types())


def _kbox_deployed_at() -> float:
    """When KernelBox's GPU app last went ready, 0.0 when unknown: a pool window set or saved
    before then was reset by that deploy."""
    try:
        d = modal.Dict.from_name(KBOX_GPU_DEPLOY[0], create_if_missing=True)
        for key in KBOX_GPU_DEPLOY[1:]:
            rec = d.get(key)
            if isinstance(rec, dict) and rec.get("state") == "ready":
                return float(rec.get("ready_at") or rec["at"])
    except Exception:                               # noqa: BLE001 — unknown: records stand
        pass
    return 0.0


def release_gpus() -> list:
    fn, why = _kbox_router_fn()
    if fn is None:
        return [{"what": "GPUs", "result": "not managed here: " + why}]
    try:
        windows = modal.Dict.from_name(KBOX_GPU_WARM_DICT, create_if_missing=True)
    except Exception:                               # noqa: BLE001
        windows = None
    deployed = _kbox_deployed_at()
    cls_name, method = KBOX_GPU_POOL
    from kerneltools.gpu_arch import modal_gpu_request

    def one(label):
        # The pool as Modal is asked for it, which keys KernelBox's window records too ("H100" is
        # Modal's strict "H100!": kerneltools.gpu_arch.modal_gpu_request).
        gpu = modal_gpu_request(label)
        try:
            rec = windows.get(f"{cls_name}:{gpu}") if windows is not None else None
            prev = int(rec["window_s"]) if isinstance(rec, dict) and rec.get("window_s") \
                and float(rec.get("applied_at") or deployed) >= deployed else KBOX_GPU_IDLE_DEFAULT_S
            obj = modal.Cls.from_name(KBOX_GPU_APP, cls_name).with_options(gpu=gpu)()
            key = f"{RESTORE_PREFIX}{cls_name}:{gpu}"

            def shorten():
                # Persist the old idle window before draining so a later container can restore it.
                state.put(key, {"gpu": gpu, "window_s": prev, "at": time.time()})
                obj.update_autoscaler(scaledown_window=2)

            def restore():
                for attempt in (1, 2):
                    try:
                        obj.update_autoscaler(scaledown_window=prev)
                        break
                    except Exception:               # noqa: BLE001
                        if attempt == 2:
                            raise
                state.pop(key, None)
            return _drain(getattr(obj, method).get_current_stats, shorten, restore, f"GPU {label}")
        except Exception as exc:                    # noqa: BLE001 — report, go on
            return {"what": f"GPU {label}", "result": f"error: {type(exc).__name__}: {exc}"}
    from concurrent.futures import ThreadPoolExecutor
    types = _kbox_gpu_types()
    with ThreadPoolExecutor(max_workers=max(1, len(types))) as ex:
        return list(ex.map(one, types))


def warm_hold(s: dict, idle_s: float) -> bool:
    warm = s["warm_minutes"] * 60
    return GUARD_SCHEDULED and warm > 3600 and idle_s < warm - 3600


def apply_autoscaler(s: dict, idle_s: float = 0.0, job_hold: "str | None" = None,
                     inactive_only: bool = False) -> dict:
    active, other = ("WebNP", "Web") if s["nonpreemptible"] else ("Web", "WebNP")
    if inactive_only:
        modal.Cls.from_name(APP_NAME, other)().update_autoscaler(scaledown_window=60)
        return {"active": active, "inactive_only": other}
    warm = s["warm_minutes"] * 60
    keep = warm_hold(s, idle_s)
    held = bool(job_hold) or keep
    why = job_hold or (f"warm_minutes {s['warm_minutes']} is above Modal's 60" if keep else None)
    modal.Cls.from_name(APP_NAME, active)().update_autoscaler(
        scaledown_window=min(warm, 3600), min_containers=1 if held else 0)
    modal.Cls.from_name(APP_NAME, other)().update_autoscaler(
        scaledown_window=60, min_containers=0)
    return {"active": active, "scaledown_s": min(warm, 3600), "held": held, "why": why}


KSCOPE_URL = "http://127.0.0.1:8321"
_NO_LANES_ROUTE: set = set()


def _get_json(url: str, timeout: float):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def kscope_jobs(base: str = KSCOPE_URL, timeout: float = 3.0) -> list:
    base = base.rstrip("/")
    st = None
    if base not in _NO_LANES_ROUTE:
        try:
            st = _get_json(base + "/api/lanes", timeout)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            _NO_LANES_ROUTE.add(base)
    if st is None:
        st = _get_json(base + "/api/status", timeout)
    lanes = (st.get("lanes") if isinstance(st, dict) and isinstance(st.get("lanes"), dict)
             else st)
    if not (isinstance(lanes, dict) and isinstance(lanes.get("active"), list)
            and isinstance(lanes.get("pending"), list)):
        raise ValueError("the KernelScope serve gave no lanes block (active, pending)")
    keys = ("op", "name", "actor", "lane", "stage", "elapsed_ms")
    rows = [{k: r.get(k) for k in keys} for r in lanes["pending"] if isinstance(r, dict)]
    held = {r["lane"] for r in rows if r.get("lane")}
    rows += [{k: r.get(k) for k in keys} for r in lanes["active"]
             if isinstance(r, dict) and r.get("op") and r.get("lane") not in held]
    return rows


def _stop_taking_requests() -> None:
    """Modal ends this container once its requests in flight are done."""
    try:
        import modal.experimental
        modal.experimental.stop_fetching_inputs()
    except Exception as exc:                       # noqa: BLE001
        print(f"[studio] stop_fetching_inputs: {exc}", flush=True)


def _proc_start_unix(pid: str = "1", *, root: str = "/", ticks=None):
    try:
        hz = ticks or os.sysconf("SC_CLK_TCK")
        with open(os.path.join(root, "proc", "stat")) as f:
            btime = next(float(ln.split()[1]) for ln in f if ln.startswith("btime "))
        with open(os.path.join(root, "proc", str(pid), "stat"), "rb") as f:
            data = f.read()
        fields = data[data.rfind(b")") + 2:].split()
        return round(btime + int(fields[19]) / float(hz), 3)
    except (OSError, ValueError, IndexError, StopIteration):
        return None


class Deployment(*_MIXIN_BASES):
    """Everything one web container does besides the two serves."""

    JOB_HOLD_MAX_S = MAX_WARM_MIN * 60

    def __init__(self, cls_name: str, nonpreemptible: bool):
        import frontdoor
        import persist
        self.persist = persist
        self.cls_name, self.np = cls_name, nonpreemptible
        self.me = f"{cls_name}:{os.environ.get('MODAL_TASK_ID', secrets.token_hex(4))}"
        now = time.time()
        self.boot, self.procs = {"t0": now}, {}
        self.viewer_up = threading.Event()
        self.dirty, self.stop = threading.Event(), threading.Event()
        self.sync_lock, self._dirty_lock, self._notes_lock = (
            threading.Lock(), threading.Lock(), threading.Lock())
        self._release_lock, self._apply_lock, self._adopt_lock = (
            threading.Lock(), threading.Lock(), threading.Lock())
        self.last_activity = self.last_request = self._looked_at = self._last_change_at = now
        self._active_mutations = 0
        self._mutations_drained = threading.Condition(self._dirty_lock)
        self._request_seq = self._polled_seq = self._late_syncs = self._retries = 0
        self._jobs_polled = self._job_seen_at = self._probed_at = self._synced_at = 0.0
        self._settings_at = self._flushed_activity = self._flushed_request = 0.0
        self.jobs = {"running": None, "rows": [], "read_at": None, "error": None, "error_since": None}
        self.hold = {"held": False, "why": None, "at": None}   # what Modal was last set to
        self._uncommitted = {}     # {rel: bytes} copied since the last good commit
        self._unsaved = {"files": 0, "bytes": 0}
        self._counts = {"commit_failures": 0, "copy_failures": 0, "refused_syncs": 0}
        self._commit_pending = self.retired = self.retiring = self.passive = False
        self.viewer_failed = self._offer_since = self.last_sync = self._last_good_at = None
        self._dirty_since = self._frozen = self._save_error = self._retry_at = self._save_running = None
        self._heartbeat_thread = self._synced_sig = self._notes_facts = self._closing = None
        self._applied_rev = self.kbox_router = self.release_state = self._settings_copied = None
        # Fencing is permanent: refuse requests and all subsequent Volume writes.
        self.host = self.fenced = self.lease = self.restart = None
        self.settings, self.settings_rev = DEFAULTS, -1   # only a newer revision replaces the snapshot
        # Release waits for startup apply so startup cannot overwrite its drain window.
        self._after_door_done = threading.Event()
        self._after_door_done.set()
        self.tokens = frontdoor.Tokens(os.environ.get("KG_STUDIO_TOKENS_JSON", ""))
        self.endpoint_key = None
        self.install_endpoint_key()                # before any child starts

    def install_endpoint_key(self) -> None:
        """KernelScope's endpoint key from the Secret into its file: taken out of this process's environment
        (:func:`take_endpoint_key`) and written (:func:`write_endpoint_key`). Each start runs it again before
        the serves start, because a start that restores a memory snapshot may find the Secret's value back
        in its environment, or the file gone."""
        if ENDPOINT_KEY_ENV in os.environ or getattr(self, "endpoint_key", None) is None:
            self.endpoint_key, self.boot["endpoint_key"] = take_endpoint_key()
        if self.endpoint_key is not None:
            why = write_endpoint_key(self.endpoint_key)
            if why is not None:
                self.boot["endpoint_key"] = why


_COMMON = dict(image=image, secrets=[*DEPLOYMENT_FN_SECRETS, secret, *ENDPOINT_KEY_SECRETS, *LABEL_SUFFIX_SECRETS],
               volumes={VOL: data_vol}, cpu=(CPU_REQUEST, CPU_LIMIT),
               memory=(MEMORY_REQUEST_GIB * 1024, MEMORY_LIMIT_MIB), timeout=3600,
               max_containers=1, scaledown_window=DEFAULTS["warm_minutes"] * 60, region=REGION, enable_memory_snapshot=SNAPSHOT,
               env={**GUARD_ENV, **MEMORY_ENV})


class _Base:
    nonpreemptible = False

    if SNAPSHOT:
        @modal.enter(snap=True)
        def _warm(self):
            self.dep = Deployment(type(self).__name__, self.nonpreemptible)
            self.dep.before_snapshot()

        @modal.enter(snap=False)
        def _start(self):
            self.dep.start()
    else:
        @modal.enter()
        def _start(self):
            self.dep = Deployment(type(self).__name__, self.nonpreemptible)
            self.dep.before_snapshot()
            self.dep.start()

    @modal.exit()
    def _stop(self):
        self.dep.shutdown()


@app.cls(**_COMMON)
@modal.concurrent(max_inputs=200)
class Web(_Base):
    @modal.web_server(PORT, startup_timeout=900, label=WEB_LABEL)
    def web(self):
        pass


@app.cls(**_COMMON, nonpreemptible=True)
@modal.concurrent(max_inputs=200)
class WebNP(_Base):
    nonpreemptible = True

    @modal.web_server(PORT, startup_timeout=900, label=WEB_NP_LABEL)
    def web(self):
        pass


@app.function(image=guard_image, schedule=GUARD_SCHEDULE, timeout=120,
              secrets=[*DEPLOYMENT_FN_SECRETS, secret, *LABEL_SUFFIX_SECRETS], env=GUARD_ENV)
def guard():
    """Outside the web container: once idle past warm_minutes (+10 min), drop every minimum
    container and restore KernelBox's router and GPU pools to what settings and releases
    left. Scheduled only when guard_policy.py says the settings need it.
    """
    return guard_body()


def guard_body() -> dict:
    s = load_settings()
    idle = time.time() - float(state.get("last_activity") or 0)
    offer_until = float(state.get(OFFER_HOLD_KEY) or 0)
    if offer_until > time.time():
        out = {"released": False, "idle_s": round(idle),
               "offer": f"a start-up tutorial offer holds the container up to "
                        f"{_utc(offer_until, time.time())}"}
    elif idle > s["warm_minutes"] * 60 + 600:
        for name in ("Web", "WebNP"):
            modal.Cls.from_name(APP_NAME, name)().update_autoscaler(
                min_containers=0, scaledown_window=60)
        out = {"released": True, "idle_s": round(idle)}
        if float(state.get(OFFER_HOLD_KEY) or 0) > time.time():
            # an offer began after the first read: its key is written before its hold is set
            modal.Cls.from_name(APP_NAME, "WebNP" if s["nonpreemptible"] else "Web")(
            ).update_autoscaler(min_containers=1)
            out = {"released": False, "idle_s": round(idle),
                   "offer": "a start-up tutorial offer began during the release: its hold is back"}
    else:
        out = {"released": False, "idle_s": round(idle)}
    releasing = float(state.get(RELEASING_KEY) or 0) > time.time()
    try:   # KernelBox's router as the settings say (a release-all or a redeploy changed it)
        out["kbox_router"] = ({"deferred": "a release is running"} if releasing
                              else apply_kbox_router(s))
    except Exception as exc:                        # noqa: BLE001
        out["kbox_router"] = {"managed": None, "why": f"{type(exc).__name__}: {exc}"}
    restored = restore_gpu_windows()
    if restored:
        out["gpu_windows_restored"] = restored
    return out


def restore_gpu_windows() -> list:
    if CPU_ONLY:
        return []
    if float(state.get(RELEASING_KEY) or 0) > time.time():
        return []
    restored, deployed = [], None
    for key in [k for k in state.keys() if str(k).startswith(RESTORE_PREFIX)]:
        rec = state.get(key) or {}
        if time.time() - float(rec.get("at") or 0) < 300:
            continue
        deployed = _kbox_deployed_at() if deployed is None else deployed
        if float(rec.get("at") or 0) < deployed:   # KernelBox deployed since: the pool is reset
            state.pop(key, None)
            continue
        try:
            cls_name = key[len(RESTORE_PREFIX):].split(":")[0]
            modal.Cls.from_name(KBOX_GPU_APP, cls_name).with_options(gpu=rec["gpu"])().update_autoscaler(
                scaledown_window=int(rec["window_s"]))
            state.pop(key, None)            # (the guard and a container may both get here)
            restored.append(rec["gpu"])
        except Exception as exc:                    # noqa: BLE001
            restored.append(f"{rec.get('gpu')}: {type(exc).__name__}")
    return restored
