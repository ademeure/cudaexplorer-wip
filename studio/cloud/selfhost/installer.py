"""CUDA Explorer's self-host installer (docs/self-hosting.md).

install.sh fetches uv, gets Python 3.12 from it and runs this file; it is stdlib only. It
fetches the bundle (an OCI image of our own code and data, build_bundle.py) by digest, builds a
release directory with a venv, NVIDIA's CUDA wheels and a host compiler, mints the secrets on the
first install, smokes the release on spare ports, switches to it, starts the service and prints
how to reach it. Rerunning it upgrades in place. It prints no token. The one credential it can
print is the owner's one-time sign-in link (valid 10 minutes), and only on a first install whose
output is a terminal; `cudaexplorer open --owner` prints one at any time.

    python installer.py [--cpu-only] [--course-sources-only] [--lock-clocks SM[,MEMORY]] [--port N]
                        [--bundle REF|DIR] [--home DIR]
    python installer.py --uninstall [--purge]

KG_HOME gets a marker file (.cudaexplorer-home) before anything else, so an uninstall acts only on
a directory an install made, and removes only what the install put there.
"""
from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import ctypes
import errno
import gzip
import hashlib
import io
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

LAYER_KEY = "org.kernelgod.layer"
FORMAT = "kernelgod-bundle@2"
# the layers each format has: @2 gave the schemas their own layer, which an installer that reads only
# @1 would leave out of a release it still completes, so it refuses @2 by name instead
FORMATS = {"kernelgod-bundle@1": ("lock", "tree", "bin", "sched", "stubs"),
           FORMAT: ("lock", "tree", "schemas", "bin", "sched", "stubs", "corpus")}
HOME_FORMAT = "kernelgod-home@1"
MARKER = ".cudaexplorer-home"                             # install.sh writes the same record
DEFAULT_BUNDLE = os.environ.get("KG_BUNDLE", "")      # install.sh pins the release's digest here
REGISTRY_HOST = "ghcr.io"     # where build_bundle.py --push publishes bundles: the saved read token is for it alone
DEFAULT_PORT = 8800
SERVE_PORT, VIEWER_PORT, KBOX_PORT = 8321, 8765, 8801  # the inner ports' first choices
# install.json's ports; personal_kbox_port is an older install's persons' KernelBox's, which a rerun
# drops and never counts as its own (main)
PORT_KEYS = ("port", "serve_port", "viewer_port", "kbox_port", "personal_kbox_port")
CPU_ARCH = "sm_90a"            # what a cpu-only install builds for: the tutorials were recorded on H100
START_WAIT_S = 900             # how long `cudaexplorer start` waits for every readiness check
SMOKE_WAIT_S = 1800
# The fast-load bake of a release before its switch (kernelgod.py bake_fastload): its scope's MemoryMax and how long
# it may run. Measured for sm_120a at loads 15 to 22: from a cold cache
# the largest step (warm.py --fleet) peaked at 7,138,922,496 B and the whole bake took about 230 s; from a warm one,
# where every entry was there to read, the bake took 137 s and peaked at 3,319,431,168 B. A release window script
# may read the next line byte for byte before each bake, to see whether the box has the cap and 4 GiB more available,
# so keep it as it is, giving whole GiB as "<n>G" with nothing before or after it, and keep it the only line of this
# file that names the cap.
FASTLOAD_BAKE_MEMORY = "12G"
FASTLOAD_BAKE_S = 600
BAKE_FAILED = 3                # `cudaexplorer bake-fastload`'s exit when the bake failed and its FAILED line said why
# a release's guests' scheduler folder (KernelScope's serve/guest_sched.py FOLDER), which its bake leaves read-only,
# so whatever removes a release makes it writable first (writable_guest_sched)
GUEST_SCHED = "guest_sched"
INLINE_SASS = "repo/studio/kernelscope/src/lineinfo_split/inline_sass"
STORE_COPY_MAX = 5e9           # bytes: a larger store is neither copied for the smoke nor snapshotted (snapshot_room)
NO_SNAPSHOT = 3                # --check-snapshot's exit when no snapshot can be kept, and --require-snapshot's (NoSnapshot)
DRIVER_MIN = 580                                       # CUDA 13's minor-version compatibility floor
GXX_MAX = 16                                           # the newest host gcc nvcc 13.5 accepts
DISK_GB = {"cpu": 4, "gpu": 9}
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
RELEASE_RE = re.compile(r"[0-9a-f]{40}-(cpu|gpu)")
# the name preserve_snapshot gives an older pair: <release>.before-<secrets.token_hex(8)>
KEPT_OLDER_PAIR_RE = re.compile(RELEASE_RE.pattern + r"\.before-[0-9a-f]{16}")
# a release someone patched by hand before hot updates existed holds this file; its sources are no
# one commit's, so nothing reuses it as a bundle's release (hot releases say what they are in their
# record instead: hotupdate.py:identity)
HAND_MARK = "HOTFIX-NOT-A-BUNDLE.txt"
# what hotupdate.py:prepare built a release from: `cudaexplorer update --bake-only` leaves one, built and baked, which
# the next update keeps once it has checked it (hotupdate.py:still_prepared), so a prune waits for it, for
# at most PREPARED_WAIT_S after the mark was written. The window's update follows its bake by at most about 75 minutes
# (a fetch of up to 300 s, a bake of up to 610 s, then a warning of up to 3600 s), and a mark that a failed update or a
# rollback left must not hold every prune
PREPARED_MARK = ".prepared"
PREPARED_WAIT_S = 7200
ARCH_RE = re.compile(r"sm_[0-9]{2,3}[af]?")
# a plain file name: no "/", and never "." or ".." (conda-forge's _openmp_mutex starts with "_")
FILE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+-]*")
# what an install makes under KG_HOME, which uninstall removes; the store (data/, snapshots/)
# and the marker go only with --purge
# preview/: the door's preview snapshot, rebuilt by `cudaexplorer preview-build` (kernelgod.py PREVIEW_DIR); previews/:
# the snapshots releases bring, one per release's page inputs (kernelgod.py PREVIEWS_DIR)
HOME_PARTS = ("releases", "toolchains", "cache", "logs", "run", "tmp", "preview", "previews")
HOME_LINKS = ("current", "previous", ".current.new", ".previous.new")
# door/: the front door's person registry; door-snapshots/: its rotating copies (door_backup.py)
STORE_PARTS = ("data", "snapshots", "door", "door-snapshots")
# the release's source directories, which the supervisor's children find on PYTHONPATH
# (kernelgod.py child_env) and the release venv also lists in a .pth file
SOURCE_DIRS = ("studio/kernelscope/src", "studio/kernelbox/python", "studio/kerneltools/python",
               "core", "torchgraph", "studio/cloud")
# The KernelBox bundle's path secret (KernelScope's serve/kbox_link.py), beside the other secrets.
BUNDLE_TOKEN_FILE = "kbox-bundle-token"
# The tokens file of the persons' ephemeral KernelBox that installs before 2026-10-29 ran. Nothing
# reads it now; it stays so a rollback to such a release still starts that KernelBox, and --purge
# removes it.
PERSONAL_KBOX_TOKENS = "kbox-personal-tokens.json"
# This install's own KernelBox tokens (kscope-admin and agent), which every release reads, so it never
# holds the persons' token: a KernelBox from before the person tier would read that one as standard.
KBOX_TOKENS = "kbox-server-tokens.json"
# The persons' token, in a file of its own (mint_personal_kbox_tokens): tier person, with sub-clients,
# so each person is a client of their own.
PERSON_TOKEN = "kscope-person"
PERSON_TOKENS = "kbox-person-token.json"
# What the supervisor writes at each start for the one KernelBox it runs (its --tokens-file): the
# install's own tokens plus the persons' token (write_shared_tokens).
SHARED_TOKENS = "kbox-shared-tokens.json"
# The key that digests KernelBox endpoints in saved records (lineinfo_split/saved_endpoint.py), which the serve makes
# on its first run. kernelgod.py:child_env names it here, beside the other secrets, rather than in the user's own
# ~/.config/kernelscope, which a KernelScope checkout of the same account also uses and an uninstall must not touch.
ENDPOINT_KEY_FILE = "endpoint-key"


def carry_endpoint_key(cfg: Path, environ=None) -> "str | None":
    """Copy the endpoint key an older release's serve made, at ${XDG_CONFIG_HOME:-~/.config}/kernelscope/endpoint-key
    (saved_endpoint.key_path with no KSCOPE_ENDPOINT_KEY_FILE), to ``cfg``/ENDPOINT_KEY_FILE, once, while that is
    absent. Saved records hold endpoints digested with the key, so a new one would leave a pending power record
    unable to reach its KernelBox (power_store._through). Copied, not moved, because a KernelScope checkout of the
    same account reads the old file too. Returns a line when it copied."""
    environ = os.environ if environ is None else environ
    new = cfg / ENDPOINT_KEY_FILE
    config = environ.get("XDG_CONFIG_HOME", "").strip()
    if not os.path.isabs(config):
        config = os.path.join(environ.get("HOME") or os.path.expanduser("~"), ".config")
    old = Path(config) / "kernelscope" / ENDPOINT_KEY_FILE
    if new.exists() or new.is_symlink() or old.is_symlink() or not old.is_file():
        return None
    private_dir(cfg)
    replace_file(new, old.read_bytes(), 0o600)
    return f"the endpoint key {old} is copied to {new}, so saved records still name the same KernelBox"
# the files an install makes in ~/.config/cudaexplorer: --purge removes these and nothing else
CONFIG_FILES = ("studio.json", BUNDLE_TOKEN_FILE, "agent-token", "kbox-agent-token", ENDPOINT_KEY_FILE,
                "kbox-server-tokens.json", PERSONAL_KBOX_TOKENS, PERSON_TOKENS, SHARED_TOKENS,
                "install.json", "mcp/claude-code.json", "mcp/codex.toml")
# each MCP server's token: the one-token file `cudaexplorer mcp-headers` reads, and the variable
# Codex reads it from
TOKEN_FILE = {"kscope": "agent-token", "kbox": "kbox-agent-token"}
TOKEN_ENV = {"kscope": "KERNELGOD_AGENT_TOKEN", "kbox": "KERNELGOD_KBOX_TOKEN"}
# How long an agent waits on one tool call, as the repo's .mcp.json sets it: a client's 60 s default gives up on
# a long build or GPU op that has no pending reply.
MCP_TOOL_TIMEOUT_S = 900
UNIT = "cudaexplorer.service"
# the root unit that fixes the GPU clocks at boot (--lock-clocks,
# studio/kernelbox/docs/FIXED_CLOCKS.md): the install prints it and the admin installs it as
# root; nothing here runs as root, and it writes no file root later reads
CLOCKS_UNIT = "cudaexplorer-clocks.service"
# the declaration KernelBox reads (kernelbox/clock_lock.py:DECLARATION), under the unit's
# RuntimeDirectory, so it exists only while the unit's locks do
CLOCKS_DECLARATION = "/run/kernelgod/clocks"
LAUNCHER_TAG = "# cudaexplorer launcher for KG_HOME="
MANIFESTS = ("application/vnd.oci.image.manifest.v1+json",
             "application/vnd.docker.distribution.manifest.v2+json")
INDEXES = ("application/vnd.oci.image.index.v1+json",
           "application/vnd.docker.distribution.manifest.list.v2+json")
# conda-forge's gcc for hosts without a usable g++, fetched by micromamba from the bundle's
# explicit list (lock/gcc.txt: each package's URL and sha256)
MICROMAMBA = ("https://github.com/mamba-org/micromamba-releases/releases/download/2.9.0-0/"
              "micromamba-linux-64",
              "366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3")


class Refused(SystemExit):
    """A check the box failed, with the reason and what to do."""

    def __init__(self, msg: str):
        super().__init__(f"cudaexplorer: {msg}")


class NoSnapshot(Refused):
    """An install with --require-snapshot whose store got no snapshot: nothing was switched, and the release that ran
    before runs, started again if it had been stopped. It has an exit of its own (NO_SNAPSHOT), so an update script
    tells it from an install that failed."""


class _RemovedPersonalUrl(argparse.Action):
    """--personal-kbox-url and --personal-kbox-token-file, which named an ephemeral KernelBox."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is refused: it named an ephemeral KernelBox, and that mode was "
                     "removed. --own-personal-kbox gives guests the install's own, which keeps no "
                     "runs, with a token of their own")


def say(msg: str) -> None:
    print(f"cudaexplorer: {msg}", flush=True)


def home_dir(arg: "str | None") -> Path:
    return Path(arg or os.environ.get("KG_HOME") or Path.home() / ".local/share/cudaexplorer").expanduser().absolute()


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "cudaexplorer"


def private_dir(p: Path) -> Path:
    """``p``, made mode 700 when this call creates it; a directory that was already there keeps
    its mode, because the install did not make it."""
    if not p.is_dir():
        p.mkdir(parents=True, mode=0o700)
        p.chmod(0o700)
    return p


def write_private(p: Path, text: str) -> None:
    """A file only its owner may read, written whole (mode 600 before any byte lands): a temp file
    beside it, synced to disk, then renamed over it, so a crash leaves the old file or the new one,
    never a part of either."""
    private_dir(p.parent)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- KG_HOME's marker ------------------------------------------------------------------------

def read_marker(home: Path) -> "dict | None":
    """The marker's record, None when KG_HOME has none, or Refused when it is not ours."""
    m = home / MARKER
    if not m.is_file():
        return None
    try:
        rec = json.loads(m.read_text())
    except ValueError:
        rec = None
    if not isinstance(rec, dict) or rec.get("format") != HOME_FORMAT:
        raise Refused(f"{m} is not a {HOME_FORMAT} record: nothing was changed")
    if rec.get("uid") != os.getuid():
        raise Refused(f"{home} belongs to the install of uid {rec.get('uid')}, not to you "
                      f"(uid {os.getuid()}): nothing was changed")
    return rec


def claim_home(home: Path, cfg: Path) -> dict:
    """Mark KG_HOME as this install's, before anything else lands in it. A directory that holds
    files but no marker is someone else's, so the install refuses it."""
    rec = read_marker(home)
    if rec is not None:
        return rec
    existed = home.exists()
    if existed and (not home.is_dir() or any(home.iterdir())):
        raise Refused(f"{home} exists, is not empty, and holds no {MARKER}, so it is not a "
                      "CUDA Explorer install: pass --home with a new or empty directory")
    # An empty directory made before the install (mkdir /srv/cx, then --home /srv/cx) still has the mode its
    # maker's umask gave it, often 755, which would let other accounts read the store; it holds nothing yet, so
    # the install makes it private as it would have made a new one.
    private_dir(home).chmod(0o700)
    rec = {"format": HOME_FORMAT, "uid": os.getuid(), "home_existed": existed,
           "config_existed": cfg.exists()}
    (home / MARKER).write_text(json.dumps(rec) + "\n")
    return rec


# --- the box ---------------------------------------------------------------------------------

def glibc_version() -> "tuple | None":
    try:
        name, ver = os.confstr("CS_GNU_LIBC_VERSION").split()
    except (ValueError, OSError, AttributeError):
        return None
    return tuple(int(x) for x in ver.split(".")[:2]) if name == "glibc" else None


#: the Landlock ABI a person's serve needs (serve/landlock_probe.py:PERSONAL_ABI, which the release's own
#: probe checks again after its build, check_landlock); a test holds the two equal
PERSONAL_LANDLOCK_ABI = 6
#: the Landlock ABI a public serve, which a page-only studio runs, needs to sandbox the tools its ops start
#: (lineinfo_split/toolbox.py:MIN_LANDLOCK_ABI, which refuses to start the serve below it); a test holds the two
#: equal
PUBLIC_LANDLOCK_ABI = 1
#: what a refusal offers instead. A shared studio can invite people only as a page-only studio, because a guest
#: of a shared serve with its MCP server would reach an API that runs posted code unjailed (kernelgod.py:Supervisor,
#: people only when page-only or personal), and a page-only studio needs Landlock ABI 1 for its tool sandbox.
SHARED_ALONE = "for yourself and your agents alone, rerun with --retention shared (and without --page-only)"
SHARED_WAY_OUT = ("to invite people, rerun with --retention shared --page-only, which shares one workspace and "
                  "serves people the page only, with no MCP server for agents, on Linux 5.13 or later (its GPU runs "
                  "need the kernel's Landlock version 8, which Linux 7.0 has, so on a GPU machine with an older "
                  "kernel add --cpu-only: docs/self-hosting.md); "
                  + SHARED_ALONE)


def landlock_abi() -> int:
    """The kernel's Landlock ABI, or 0 when it has none: lineinfo_split/landlock.py:abi, copied because
    nothing of the release is here before its download."""
    if not sys.platform.startswith("linux"):
        return 0
    try:
        # landlock_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION)
        value = ctypes.CDLL(None, use_errno=True).syscall(444, None, ctypes.c_size_t(0), 1)
    except (OSError, AttributeError):
        return 0
    return value if value > 0 else 0


def check_kernel(retention: str, page_only: bool) -> None:
    """Refused before anything is downloaded when the studio cannot start on this kernel, with the way out
    that can: personal retention needs Landlock ABI 6, and a page-only studio's public serve ABI 1.
    check_landlock asks the release's own probe again once it is built."""
    if retention != "personal" and not page_only:
        return
    found = landlock_abi()
    # the way out that this kernel can start: page-only needs ABI 1 too
    way_out = SHARED_WAY_OUT if found >= PUBLIC_LANDLOCK_ABI else (
        f"a page-only studio, which can invite people, needs Landlock too (Linux 5.13 or later), so {SHARED_ALONE}")
    if retention == "personal" and found < PERSONAL_LANDLOCK_ABI:
        raise Refused(f"personal_landlock_unavailable: personal retention, the default, needs Landlock ABI "
                      f"{PERSONAL_LANDLOCK_ABI}, which Linux 6.12 and later have, and this kernel "
                      f"({platform.release()}) has {found or 'no Landlock'}. Nothing was downloaded; {way_out}")
    if page_only and found < PUBLIC_LANDLOCK_ABI:
        raise Refused(f"public_landlock_unavailable: a page-only studio sandboxes the tools its ops start with "
                      f"Landlock, which Linux 5.13 and later have, and this kernel ({platform.release()}) has none. "
                      f"Nothing was downloaded; {SHARED_ALONE}")


def check_box(cpu_only: bool, home: Path) -> dict:
    """What the box is, or Refused with the reason (docs/self-hosting.md)."""
    if platform.system() != "Linux":
        raise Refused(f"this installer is for Linux; this is {platform.system()}")
    if platform.machine() != "x86_64":
        raise Refused(f"this installer is for x86_64; this is {platform.machine()} "
                      "(an aarch64 build needs a new engine pin first)")
    glibc = glibc_version()
    if glibc is None or glibc < (2, 28):
        raise Refused(f"needs glibc 2.28 or later; this box has "
                      f"{'.'.join(map(str, glibc)) if glibc else 'none (musl?)'}")
    info = {"glibc": ".".join(map(str, glibc))}
    free = shutil.disk_usage(home if home.exists() else home.parent).free / 1e9
    need = DISK_GB["cpu" if cpu_only else "gpu"]
    if free < need:
        raise Refused(f"needs {need} GB free under {home}; {free:.1f} GB is free")
    info["disk_free_gb"] = round(free, 1)
    if not cpu_only:
        info.update(check_gpu())
    return info


def check_gpu() -> dict:
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise Refused("found no NVIDIA driver (no nvidia-smi). Install the driver, or add "
                      "--cpu-only for compiles and SASS views without GPU runs")
    try:
        out = subprocess.run([smi, "--query-gpu=name,driver_version,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused(f"nvidia-smi failed ({exc}); add --cpu-only to install without GPU runs")
    rows = [r.split(", ") for r in out.stdout.strip().splitlines() if r.count(",") >= 2]
    if out.returncode or not rows:
        raise Refused("nvidia-smi lists no GPU; add --cpu-only to install without GPU runs")
    name, driver, cap = rows[0][0], rows[0][1], rows[0][2]
    if int(driver.split(".")[0]) < DRIVER_MIN:
        raise Refused(f"the NVIDIA driver is {driver}; CUDA 13 needs R{DRIVER_MIN} or later")
    major, minor = cap.split(".")
    say_hmm(smi, driver)
    return {"gpu": name, "driver": driver, "sm": f"sm_{major}{minor}", "gpus": len(rows)}


# nvidia_uvm's parameter that turns the driver's HMM off: Y there, and N where the driver may turn it on
HMM_OFF = Path("/sys/module/nvidia_uvm/parameters/uvm_disable_hmm")


def hmm_found(smi: str) -> "str | None":
    """What shows that this box's driver lets a kernel reach the host memory of the process that runs it (HMM), or
    None when nothing does. A GPU whose Addressing Mode ``smi -q`` gives as anything but None shows it, and where
    ``smi -q`` names an Addressing Mode, that is what the driver does now and decides what is said here. Only an
    nvidia-smi that names none (an older one) leaves it to nvidia_uvm's uvm_disable_hmm reading N. A box where
    neither can be read (the module not loaded yet) shows nothing here. Whatever is said here, the worker's own
    question to the driver at its start decides whether it runs."""
    try:
        out = subprocess.run([smi, "-q"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    modes = {mode.strip() for mode in re.findall(r"^\s*Addressing Mode\s*:(.*)$", out, re.M)} - {"N/A", ""}
    if modes:
        on = sorted(modes - {"None"})
        return f"nvidia-smi -q says Addressing Mode : {on[0]}" if on else None
    try:
        if HMM_OFF.read_text().strip() == "N":
            return f"{HMM_OFF} reads N"
    except OSError:
        pass
    return None


def hmm_switch_works(driver: str) -> bool:
    """Whether KernelBox's GPU worker can turn the driver's HMM off for its own process with this driver: nvidia_uvm
    530 to 595 or 610 on, the versions whose UVM_INITIALIZE takes the worker's switch on x86-64, the only machine
    this installer takes (check_box; studio/kernelbox/src/worker/worker_uvm.c, choose_bit). nvidia_uvm ships in the
    driver's package with the driver's version, so nvidia-smi's is taken for it. The worker reads the version itself
    from /sys/module/nvidia_uvm/version at its start, and refuses where it cannot, so this is a prediction, which the
    install's GPU check proves or refutes."""
    found = re.match(r"\d+", driver)
    major = int(found.group()) if found else 0
    return 530 <= major <= 595 or major >= 610


def say_hmm(smi: str, driver: str) -> None:
    """Tell the owner, before the release is downloaded, what the driver's HMM means for GPU runs (docs/self-hosting.md
    "Kernels and the host's memory (HMM)"). Where the worker can turn it off for its own process (hmm_switch_works)
    GPU runs go on, and the install's check, which runs a kernel on the GPU, shows that it held unless the operator's
    KBOX_WORKER_PAGEABLE_ACCESS=allow lets the kernel past the driver's question (never on a page-only install, whose
    KernelBox is not given it: _kg_common.host_memory_setting). Elsewhere GPU runs are refused while HMM is on, and
    the owner gets the check and the way to turn it off. The install goes on either way, since the worker's own
    question to the driver decides, and its smoke fails if the worker refuses the GPU run (kernelgod.py cmd_smoke),
    so an install stops there and an update keeps the release it had."""
    found = hmm_found(smi)
    if not found:
        return
    if hmm_switch_works(driver):
        say(f"the driver's HMM is on: {found}. With it on, a kernel could read and write the host memory of the "
            f"process that runs it, so CUDA Explorer's GPU worker turns it off for its own process, which driver {driver} "
            "lets it do, and runs a kernel only once the driver says it is off. The install's check runs a kernel on "
            "the GPU, so it fails, with the worker's reason, if that does not hold (except on an install that is not "
            "page-only with KBOX_WORKER_PAGEABLE_ACCESS=allow in the environment of this command and of the studio, "
            "which lets the kernel past the driver's question). To turn HMM off for every process instead: "
            "docs/self-hosting.md, \"Kernels and the host's memory (HMM)\"")
        return
    say(f"GPU runs will be refused on this box as it is: {found}. With the driver's HMM on, a kernel can read and "
        "write the host memory of the process that runs it, and CUDA Explorer's GPU worker cannot turn it off for its own "
        f"process with driver {driver}, so it starts no GPU worker")
    say("check: `nvidia-smi -q | grep -i 'Addressing Mode'` must read None, and "
        f"`cat {HMM_OFF}` must read Y")
    say("to turn it off, as root: put `options nvidia_uvm uvm_disable_hmm=1` in a file under /etc/modprobe.d/, run "
        "`update-initramfs -u` where the initramfs holds nvidia-uvm.ko, then reboot, or stop every process that "
        "uses CUDA and load nvidia_uvm again")
    say("the install's check runs a kernel on the GPU, so it fails while HMM is on: an install stops there, and an "
        "update keeps the release you had. --cpu-only installs compiles and SASS views without GPU runs. On a machine "
        "that runs only its owner's kernels, KBOX_WORKER_PAGEABLE_ACCESS=allow in the environment of this command and "
        "of the studio lets them past the driver's question instead, on an install that is not page-only: "
        "docs/self-hosting.md, \"Kernels and the host's memory (HMM)\"")


PROFILER_LOCK_DIR = Path('/run/lock/kernelgod-profiler')
PROFILER_LOCK_CONF = Path('/etc/tmpfiles.d/kernelgod-profiler.conf')


def profiler_lock_config() -> str:
    """Empty files, keyed by physical UUID, shared across service users and recreated at boot."""
    result = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
                            capture_output=True, text=True, check=True, timeout=10)
    uuids = sorted(set(line.strip().lower() for line in result.stdout.splitlines() if line.strip()))
    if not uuids or any(not re.fullmatch(r'gpu-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', u)
                        for u in uuids):
        raise Refused('cannot identify physical GPU UUIDs for the shared profiler locks')
    return ('d /run/lock/kernelgod-profiler 0755 root root -\n'
            + ''.join(f'f /run/lock/kernelgod-profiler/{u}.lock 0644 root root -\n' for u in uuids))


def setup_profiler_locks() -> None:
    """Describe optional host setup. The default install never elevates privileges."""
    config = None
    try:
        config = profiler_lock_config()
        paths = [Path(line.split()[1]) for line in config.splitlines()]
        ready = True
        for path in paths:
            info = path.lstat()
            ready = ready and info.st_uid == 0 and not info.st_mode & 0o022
            ready = ready and (stat.S_ISDIR(info.st_mode) if path == PROFILER_LOCK_DIR else
                               stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1
                               and bool(info.st_mode & stat.S_IROTH))
        if ready:
            return
    except (OSError, subprocess.SubprocessError, Refused):
        # A GPU inventory or an inaccessible /run must never prevent installation.
        pass
    say('Optional administrator setup: share GPU profiler locks between KernelBoxes.')
    say('Profiling works without this setup, but concurrent instances cannot take turns.')
    say('An administrator can run these commands (existing lock files are preserved):')
    say('  sudo install -d -m 0755 -o root -g root /run/lock/kernelgod-profiler')
    say("  nvidia-smi --query-gpu=uuid --format=csv,noheader | tr 'A-Z' 'a-z' | "
        "while IFS= read -r gpu; do sudo touch \"/run/lock/kernelgod-profiler/$gpu.lock\"; "
        "sudo chown root:root \"/run/lock/kernelgod-profiler/$gpu.lock\"; "
        "sudo chmod 0644 \"/run/lock/kernelgod-profiler/$gpu.lock\"; done")
    if config is not None:
        import shlex
        say('For systemd hosts, also recreate the files at boot:')
        say('  printf %s ' + shlex.quote(config) + ' | sudo tee ' + str(PROFILER_LOCK_CONF))
        say('  sudo systemd-tmpfiles --create ' + str(PROFILER_LOCK_CONF))


def gpu_arch_supported(sm: str, arches: list) -> "str | None":
    """The fleet arch for a GPU's sm_XY (sm_90 runs sm_90a code), or None."""
    for a in arches:
        if a.rstrip("af") == sm:
            return a
    return None


# --- fixed clocks (studio/kernelbox/docs/FIXED_CLOCKS.md) -----------------------------------

def parse_lock(text) -> dict:
    """``--lock-clocks SM[,MEMORY]`` in MHz -> ``{"sm_mhz": .., "memory_mhz": ..}``. A rerun's
    saved choice comes through here again, so install.json can't put anything else in the unit."""
    if isinstance(text, dict):
        text = ",".join(str(text[k]) for k in ("sm_mhz", "memory_mhz") if k in text)
    parts = [p.strip() for p in str(text).split(",")]
    if not 1 <= len(parts) <= 2 or not all(p.isdigit() and 0 < int(p) < 100000 for p in parts):
        raise Refused(f"--lock-clocks {text!r} is not SM[,MEMORY] in MHz, e.g. 2550 or 2550,14001")
    out = {"sm_mhz": int(parts[0])}
    if len(parts) == 2:
        out["memory_mhz"] = int(parts[1])
    return out


def supported_clocks(smi: str) -> dict:
    """``{GPU uuid: {memory MHz: [graphics MHz, ...]}}`` for every GPU nvidia-smi lists: one
    root unit fixes them all to the same values, so each must support them."""
    try:
        out = subprocess.run([smi, "--query-supported-clocks=gpu_uuid,memory,graphics",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused(f"nvidia-smi could not list the supported clocks ({exc})")
    boards: dict = {}
    for row in out.stdout.splitlines():
        cells = [c.strip() for c in row.split(",")]
        if len(cells) == 3 and cells[0] and cells[1].isdigit() and cells[2].isdigit():
            boards.setdefault(cells[0], {}).setdefault(int(cells[1]), set()).add(int(cells[2]))
    if out.returncode or not boards:
        raise Refused("nvidia-smi lists no supported clocks for this GPU, so --lock-clocks "
                      "cannot be checked")
    # a board whose rows did not parse (N/A) would drop out here, and the unit locks it too
    try:
        listed = subprocess.run([smi, "--query-gpu=uuid", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused(f"nvidia-smi could not list the GPUs ({exc})")
    missing = [u for u in (ln.strip() for ln in listed.stdout.splitlines()) if u and u not in boards]
    if listed.returncode or missing:
        raise Refused("nvidia-smi lists no supported clocks for "
                      + (", ".join(missing) or "the GPUs") + ", and one unit locks every GPU, so "
                      "--lock-clocks cannot be checked")
    return {u: {m: sorted(g) for m, g in t.items()} for u, t in boards.items()}


def check_lock(lock: dict, boards: dict) -> None:
    """Refuse values any GPU does not support, naming the ones it does."""
    mem = lock.get("memory_mhz")
    for uuid, table in boards.items():
        who = f" on {uuid}" if len(boards) > 1 else ""
        if mem is not None and mem not in table:
            raise Refused(f"memory {mem} MHz is not a clock this GPU supports{who} "
                          f"({', '.join(map(str, sorted(table, reverse=True)))} MHz)")
        # an SM-only lock runs at the top memory clock under load, so its steps are that clock's
        graphics = table[mem] if mem is not None else table[max(table)]
        sm = lock["sm_mhz"]
        if sm not in graphics:
            # a value the board does not list is a typo; the declaration records what the
            # driver applies either way (clocks_unit)
            below = [g for g in graphics if g < sm]
            above = [g for g in graphics if g > sm]
            near = ", ".join(str(g) for g in (below[-1:] + above[:1]))
            raise Refused(f"SM {sm} MHz is not a clock this GPU supports{who}"
                          + (f" at memory {mem} MHz" if mem is not None else "")
                          + (f"; the nearest are {near} MHz" if near else
                             f"; it supports {graphics[0]}-{graphics[-1]} MHz"))


ROOT_SMI = "/usr/bin/nvidia-smi"


def root_smi() -> str:
    """The one nvidia-smi the root unit runs: ``/usr/bin/nvidia-smi``, where the NVIDIA driver's
    packages and its .run installer put it. It and every directory above it must be real (no
    symlink), root's, and writable by nobody else, so no user can change what root runs. Any
    other layout refuses rather than resolve a path that a symlink could redirect later."""
    why = None
    for q in ("/", "/usr", "/usr/bin", ROOT_SMI):
        try:
            st = os.lstat(q)
        except OSError:
            why = f"{q} is missing"
            break
        if stat.S_ISLNK(st.st_mode):
            why = f"{q} is a symlink"
        elif st.st_uid != 0:
            why = f"{q} is not owned by root"
        elif st.st_mode & 0o022:
            why = f"{q} is writable by a group or other users"
        elif not (stat.S_ISREG if q == ROOT_SMI else stat.S_ISDIR)(st.st_mode):
            why = f"{q} is not a {'regular file' if q == ROOT_SMI else 'directory'}"
        if why:
            break
    if why:
        raise Refused(f"--lock-clocks runs only the NVIDIA driver's {ROOT_SMI}, but {why}")
    return ROOT_SMI


# How long the read-back waits for every GPU's clocks to settle near the request, in 1 s tries.
SETTLE_TRIES = 10


def _declare_applied(smi: str, domains: list) -> str:
    """The command that writes the declaration from what NVML reads once the locks took: a
    driver may apply a step below the request (an RTX 5070 asked for 2497,14001 runs at 2490 MHz
    SM and 13801 MHz memory), and KernelBox compares the declaration with NVML's current clocks.
    ``domains`` is ``[(declaration key, nvidia-smi field, requested MHz)]``. Every GPU nvidia-smi
    lists must answer, by index, a number from 95 % of the request up to the request; until all
    do, it reads again each second, SETTLE_TRIES times, so a clock still moving after the lock is
    never declared. A domain's value is one MHz, or LO-HI when the GPUs differ. A failed query, a
    row out of order or missing, or clocks that never settle fail the start with a line saying
    which, and nothing is declared. ``$$`` is systemd's escape for the shell's ``$``, and the
    program uses no ``%``, which systemd would read as a specifier."""
    fail = 'fail() { echo "cudaexplorer-clocks: $$*" >&2; exit 1; }; '
    read = (
        "r() { f=$$1; k=$$2; want=$$3; low=$$((want * 95 / 100)); t=0; "
        "while :; do "
        f"q=$$({smi} --query-gpu=index,count,$$f --format=csv,noheader,nounits) "
        '|| fail "nvidia-smi could not read $$f"; '
        "set -- $$q; i=0; n=; lo=; hi=; ok=1; "
        "while [ $$# -ge 3 ]; do "
        '[ "$$1" = "$$i," ] || fail "nvidia-smi listed $$f out of order"; '
        '[ -n "$$n" ] || n=$$2; '
        '[ "$$2" = "$$n" ] || fail "nvidia-smi gave two GPU counts for $$f"; '
        'case $$3 in *[!0-9]*) fail "a GPU read $$f as $$3";; esac; '
        'if [ "$$3" -lt "$$low" ] || [ "$$3" -gt "$$want" ]; then ok=; v=$$3; fi; '
        'if [ -z "$$lo" ] || [ "$$3" -lt "$$lo" ]; then lo=$$3; fi; '
        'if [ -z "$$hi" ] || [ "$$3" -gt "$$hi" ]; then hi=$$3; fi; '
        "i=$$((i + 1)); shift 3; done; "
        '[ $$# -eq 0 ] && [ "$$i," = "$$n" ] || fail "nvidia-smi did not read $$f on every GPU"; '
        '[ -z "$$ok" ] || break; t=$$((t + 1)); '
        f'[ "$$t" -lt {SETTLE_TRIES} ] || fail "$$f read $$v MHz, not within 5 percent below $$want MHz"; '
        "/bin/sleep 1; done; "
        'if [ "$$lo" = "$$hi" ]; then d="$$d $$k=$$lo"; else d="$$d $$k=$$lo-$$hi"; fi; }; ')
    calls = "".join(f"r {field} {key} {int(mhz)}; " for key, field, mhz in domains)
    return f"/bin/sh -c 'set -ef; d=; {fail}{read}{calls}echo $$d > {CLOCKS_DECLARATION}'"


def clocks_unit(smi: str, lock: dict) -> str:
    """The root unit: persistence mode on (an idle driver would drop the lock), then the locks,
    then the declaration KernelBox reads, all before any user's systemd manager starts, so every
    self-host instance's serve and KernelBox (each instance its own user) starts on
    fixed clocks: every user@UID.service is ordered after its user-UID.slice, which is ordered after
    user.slice.
    ExecStopPost resets the clocks after a stop and after a start that failed halfway, and the
    declaration goes with the RuntimeDirectory. Every value is a literal from ``parse_lock``; the
    declaration holds what the board applied (``_declare_applied``)."""
    sm, mem = int(lock["sm_mhz"]), lock.get("memory_mhz")
    # both domains are reset first and after every stop, so a lock an earlier version of this
    # unit set (memory, say) never outlives the values that dropped it
    reset = [f"-{smi} --reset-gpu-clocks", f"-{smi} --reset-memory-clocks"]
    start = [f"-{smi} --persistence-mode=1", *reset, f"{smi} --lock-gpu-clocks={sm},{sm}"]
    domains = [("sm_mhz", "clocks.current.sm", sm)]
    if mem is not None:
        mem = int(mem)
        start.append(f"{smi} --lock-memory-clocks={mem},{mem}")
        domains.append(("memory_mhz", "clocks.current.memory", mem))
    start.append(_declare_applied(smi, domains))
    return "\n".join([
        "[Unit]",
        "Description=Fixed GPU clocks for CUDA Explorer (KernelBox reads them and never sets them)",
        "Documentation=man:nvidia-smi(1)",
        "After=nvidia-persistenced.service",
        "Before=user.slice",
        "",
        "[Service]",
        "Type=oneshot",
        "RemainAfterExit=yes",
        "TimeoutStartSec=60",
        "RuntimeDirectory=kernelgod",
        "RuntimeDirectoryMode=0755",
        "UMask=0022",
        *(f"ExecStart={c}" for c in start),
        *(f"ExecStopPost={c}" for c in reset),
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        ""])


def lock_words(lock: dict) -> str:
    return f"SM {lock['sm_mhz']} MHz" + (f", memory {lock['memory_mhz']} MHz"
                                         if lock.get("memory_mhz") is not None else "")


def clocks_removal() -> list:
    return [f"            sudo systemctl disable --now {CLOCKS_UNIT} && "
            f"sudo rm -f /etc/systemd/system/{CLOCKS_UNIT} && sudo systemctl daemon-reload"]


def clocks_steps(lock: "dict | None", was: "dict | None", smi: "str | None" = None) -> list:
    """The lines that tell the admin what to run as root, which this install never does. The
    unit goes in as printed text (a heredoc), never from a file a user could change first."""
    if lock is None:
        if was is None:
            return []
        return [f"  Clocks:   no longer fixed by this install; if {CLOCKS_UNIT} is installed, as root:",
                *clocks_removal()]
    unit = clocks_unit(smi or root_smi(), lock)
    return [f"  Clocks:   to fix them at {lock_words(lock)} from every boot, run this once as root:",
            "",
            f"sudo tee /etc/systemd/system/{CLOCKS_UNIT} > /dev/null <<'EOF'",
            *unit.rstrip("\n").split("\n"),
            "EOF",
            f"sudo systemctl daemon-reload && sudo systemctl enable {CLOCKS_UNIT} && "
            f"sudo systemctl restart {CLOCKS_UNIT}",
            "",
            "            (then KernelBox reports them fixed on every run; --no-lock-clocks undoes it)"]


# --- the bundle ------------------------------------------------------------------------------

class Bundle:
    """An OCI image, from a local image layout (a directory) or a registry (host/repo@digest).
    Every blob is checked against its digest before it is used, and cached by digest. ``shared``
    is another install's cache on this box (KG_BUNDLE_CACHE), whose blobs are taken before any
    download, checked the same way: two instances of one box then fetch each layer once."""

    def __init__(self, ref: str, cache: Path, token_file: "Path | None" = None,
                 shared: "Path | None" = None):
        if shared is not None and not (shared / "blobs").is_dir():
            # a mistyped path would fetch every layer again without a word
            raise Refused(f"the shared cache {shared} holds no blobs/ directory: give another install's "
                          "KG_HOME/cache, or leave out --shared-cache and KG_BUNDLE_CACHE")
        self.ref, self.cache, self.shared = ref, cache, shared
        self.local = Path(ref) if not re.match(r"^[a-z0-9.-]+\.[a-z]{2,}(:\d+)?/", ref) else None
        self._auth = ""
        self.token_file = token_file
        self.downloaded = 0
        self.from_shared = 0
        if self.local is not None:
            if not (self.local / "index.json").is_file():
                raise Refused(f"{ref}: neither an image layout (no index.json) nor host/repo@sha256:...")
            idx = json.loads((self.local / "index.json").read_text())
            self.digest = idx["manifests"][0]["digest"]
        else:
            if "@sha256:" not in ref:
                raise Refused(f"{ref}: a bundle is pinned by digest (host/repo@sha256:...)")
            self.name, self.digest = ref.split("@", 1)
            self.host, self.repo = self.name.split("/", 1)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", self.digest):
            raise Refused(f"{ref}: the manifest digest {self.digest[:80]!r} is not sha256:<64 hex>")

    # registry access: a token read by path (--token-file, or the saved one for REGISTRY_HOST), sent to the
    # registry's own https host only
    def _open(self, url: str, accept: str = ""):
        req = urllib.request.Request(url)
        if accept:
            req.add_header("Accept", accept)
        if self._auth:
            req.add_unredirected_header("Authorization", self._auth)
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code != 401 or self._auth:
                raise
            self._login(e.headers.get("WWW-Authenticate", ""))
            req.add_unredirected_header("Authorization", self._auth)
            return urllib.request.urlopen(req, timeout=120)

    def _login(self, header: str) -> None:
        ch = dict(re.findall(r'([A-Za-z]+)="([^"]*)"', header))
        realm = urllib.parse.urlsplit(ch.get("realm", ""))
        if realm.netloc != self.host or realm.scheme != "https":
            raise Refused(f"the registry's token service ({ch.get('realm')!r}) is not https on "
                          f"{self.host}: the token is not sent there")
        q = urllib.parse.urlencode({"service": ch.get("service", self.host),
                                    "scope": f"repository:{self.repo}:pull"})
        req = urllib.request.Request(urllib.parse.urlunsplit(realm._replace(query=q)))
        token_file = self.token_file
        if token_file is None and self.host == REGISTRY_HOST:     # the saved token is for our registry only
            token_file = Path(os.environ.get("KG_INSTALL_TOKEN_FILE") or config_dir() / "registry-token")
        tok = ""
        if token_file and token_file.is_file():
            tok = token_file.read_text().strip()
        if tok:
            req.add_unredirected_header(
                "Authorization", "Basic " + base64.b64encode(f"cudaexplorer:{tok}".encode()).decode())
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.loads(r.read(1 << 20))
        except urllib.error.HTTPError as e:
            if tok:
                raise Refused(f"the registry {self.host} refused the pull token (HTTP {e.code})")
            where = token_file or "a file you name with --token-file"
            raise Refused(f"the registry {self.host} wants a read token (HTTP {e.code}): put one in {where} "
                          "(mode 600)")
        self._auth = "Bearer " + str(body.get("token") or body.get("access_token") or "")

    def blob(self, digest: str, size: "int | None" = None) -> Path:
        """The blob's file in the cache, downloaded and checked if it is not there yet."""
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(digest)):
            raise Refused(f"the bundle names a blob {str(digest)[:80]!r}, which is not sha256:<64 hex>")
        hexd = digest.split(":", 1)[1]
        dst = self.cache / "blobs" / hexd
        if dst.is_file() and sha256_file(dst) == hexd:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        tmp.unlink(missing_ok=True)
        other = self.shared / "blobs" / hexd if self.shared is not None else None
        if other is not None and other.is_file() and not other.is_symlink():
            try:
                os.link(other, tmp)            # a cache blob is never written again, only replaced
            except OSError:
                shutil.copyfile(other, tmp)
            if sha256_file(tmp) == hexd and (size is None or tmp.stat().st_size == size):
                self.from_shared += tmp.stat().st_size
                os.replace(tmp, dst)
                return dst
            tmp.unlink()                       # not that blob after all: fetched as usual
        if self.local is not None:
            shutil.copyfile(self.local / "blobs/sha256" / hexd, tmp)
        else:
            with self._open(f"https://{self.host}/v2/{self.repo}/blobs/{digest}") as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    self.downloaded += len(chunk)
                    f.write(chunk)
        got = sha256_file(tmp)
        if got != hexd or (size is not None and tmp.stat().st_size != size):
            tmp.unlink(missing_ok=True)
            raise Refused(f"blob {digest[:19]} arrived with sha256 {got[:12]}: refused")
        os.replace(tmp, dst)
        return dst

    def manifest(self) -> dict:
        if self.local is not None:
            raw = (self.local / "blobs/sha256" / self.digest.split(":", 1)[1]).read_bytes()
        else:
            with self._open(f"https://{self.host}/v2/{self.repo}/manifests/{self.digest}",
                            ", ".join(MANIFESTS + INDEXES)) as r:
                raw = r.read(4 << 20)
            self.downloaded += len(raw)
        if "sha256:" + hashlib.sha256(raw).hexdigest() != self.digest:
            raise Refused("the bundle's manifest does not match its pinned digest")
        m = json.loads(raw)
        if m.get("mediaType") in INDEXES:
            raise Refused("the bundle is an image index; pin the linux/amd64 manifest's digest")
        return m

    def layers(self) -> dict:
        return {(l.get("annotations") or {}).get(LAYER_KEY): l for l in self.manifest()["layers"]}


def extract(tgz: Path, dest: Path) -> None:
    """A layer into ``dest``: relative paths only, regular files, dirs and in-tree symlinks."""
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(dest, filter="data")


def extract_corpus(tgz: Path, dest: Path, arches: list) -> None:
    """Extract last, into a fresh directory. Check archive entries before tar can follow or replace a link."""
    if os.path.lexists(dest / "corpus"):
        raise Refused("another layer already placed a corpus in the release")
    dirs = {"corpus", *(f"corpus/{arch}" for arch in arches)}
    missing = {f"corpus/{arch}/{name}" for arch in arches
               for name in ("meta.json", "kernels.jsonl", "search.v3")}

    def checked(entries):
        for entry in entries:
            if entry.isdir() and entry.name in dirs:
                dirs.remove(entry.name)
            elif entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and entry.name in missing:
                missing.remove(entry.name)
            else:
                raise Refused(f"unexpected entry in the corpus layer: {entry.name!r}")
            yield entry

    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(dest, members=checked(tf), filter="data")
    if missing:
        raise Refused(f"the corpus layer is missing {', '.join(sorted(missing))}")


def _member_path(dest: Path, m: tarfile.TarInfo) -> Path:
    return dest / m.name.lstrip("/")        # as tar's data filter writes it


def disk_sha256(path: Path) -> str:
    """A written file's sha256 as the disk holds it: its cached pages are dropped first (they are clean once synced),
    so the read comes from the disk and not from the copy in memory that was written (both flips seen on one box
    were in what reached the disk)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        try:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass                            # no such call here: the read may come from memory
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _write_member(src, tmp: Path) -> None:
    """A layer file's bytes from ``src`` into the new file ``tmp``, on the disk before it returns."""
    with open(tmp, "wb") as f:
        shutil.copyfileobj(src, f, 1 << 20)
        f.flush()
        os.fsync(f.fileno())


class LayerReadWrong(Exception):
    """One pass over a layer read other bytes than the blob the bundle pins, or gzip's own check of what it
    unpacked failed: what that pass found says nothing, and the pass is made again from a checked blob."""


class _Hashed(io.RawIOBase):
    """A file read through, hashing every byte read."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        if n:
            self.h.update(memoryview(b)[:n])
        return n


def _each_member(tgz: Path, digest: "str | None", visit) -> None:
    """visit(member, its bytes) for each member of the layer, in one pass that hashes the blob as it reads it and
    unpacks it through gzip's own length and CRC check, both read to the end. A pass whose blob is not the one the
    bundle pins (``digest``; a flip in memory after Bundle.blob checked it) or whose unpacking went wrong raises
    LayerReadWrong, so nothing it saw is believed (tarfile's r|gz checks neither)."""
    with open(tgz, "rb", buffering=0) as raw:
        hashed = _Hashed(raw)
        buf = io.BufferedReader(hashed, 1 << 20)
        try:
            gz = gzip.GzipFile(fileobj=buf, mode="rb")
            with tarfile.open(fileobj=gz, mode="r|") as tf:
                for m in tf:
                    visit(m, tf.extractfile(m) if m.isreg() else None)
            while gz.read(1 << 20):             # to its end, where gzip checks the CRC and length of all it unpacked
                pass
        except (gzip.BadGzipFile, EOFError, zlib.error, tarfile.TarError) as exc:
            raise LayerReadWrong(f"unpacking it failed: {' '.join(str(exc).split())[:120]}") from None
        while buf.read(1 << 20):
            pass
    if digest is not None and "sha256:" + hashed.h.hexdigest() != digest:
        raise LayerReadWrong(f"the blob read as sha256 {hashed.h.hexdigest()[:12]}, not the bundle's {digest[7:19]}")


def layer_mismatches(tgz: Path, dest: Path, digest: "str | None" = None) -> "tuple[dict, int]":
    """({path in the layer: what it must be}, bytes read) for every file the layer holds that ``dest`` holds
    otherwise, or not at all: a regular file's sha256 as the disk holds it (disk_sha256), and a regular file there and
    not a link to one; a symlink's target. One pass over the layer, whose blob is the bundle's own record of each
    file's bytes, proven by its pinned ``digest`` in the same pass (_each_member, which raises LayerReadWrong when it
    is not)."""
    bad, total = {}, 0
    os.sync()                               # the layer's pages clean, so disk_sha256 can drop them and read the disk

    def visit(m, src):
        nonlocal total
        if m.islnk():                       # build_bundle.py writes none, and the check could not follow one
            raise Refused(f"the layer holds a hard link {m.name!r}, which no bundle carries: refused")
        if not (m.isreg() or m.issym()):
            return
        path = _member_path(dest, m)
        if m.issym():
            try:
                ok = os.readlink(path) == m.linkname
            except OSError:
                ok = False
            if not ok:
                bad[m.name] = "-> " + m.linkname
            return
        want = hashlib.sha256()
        while chunk := src.read(1 << 20):
            want.update(chunk)
        total += m.size
        try:
            got = disk_sha256(path) if stat.S_ISREG(os.lstat(path).st_mode) else "not a regular file"
        except OSError:
            got = None
        if got != want.hexdigest():
            bad[m.name] = want.hexdigest()
    _each_member(tgz, digest, visit)
    return bad, total


#: how many times a file that reads back other than the bundle's is written again before the install gives up
#:
REWRITE_TRIES = 5


class _HashedReader:
    """A member's bytes read through, hashing what was read."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n=-1):
        data = self.f.read(n)
        self.h.update(data)
        return data


def _rewrite_members(tgz: Path, dest: Path, names, digest: "str | None") -> int:
    """Each named file afresh from the layer, into a new file (or link) beside it with the mode and mtime tar's
    extraction gives it. A new file is renamed over the old one only once the whole pass has proven it read the
    bundle's blob (a LayerReadWrong replaces nothing) and the new file reads back from the disk as the bytes that pass
    unpacked, so a running release never gets a file worse than the one it had. -> files replaced."""
    staged = []

    def visit(m, src):
        if m.name not in names:
            return
        path = _member_path(dest, m)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".kg-again-")
        os.close(fd)
        tmp = Path(tmp)
        if m.issym():
            staged.append((tmp, path, m.linkname))
            tmp.unlink()
            os.symlink(m.linkname, tmp)
        else:
            hashed = _HashedReader(src)
            staged.append((tmp, path, hashed))
            _write_member(hashed, tmp)
            os.chmod(tmp, stat.S_IMODE(tarfile.data_filter(m, str(dest)).mode))
            os.utime(tmp, (m.mtime, m.mtime))
    replaced = 0
    try:
        _each_member(tgz, digest, visit)
        for tmp, path, want in staged:
            if (os.readlink(tmp) == want if isinstance(want, str)
                    else disk_sha256(tmp) == want.h.hexdigest()):
                os.replace(tmp, path)
                replaced += 1
    finally:
        for tmp, _path, _want in staged:
            with contextlib.suppress(OSError):
                tmp.unlink()
    return replaced


def verify_layer(tgz: Path, dest: Path, name: str, fetch=None, digest: "str | None" = None) -> int:
    """Read every file the ``name`` layer wrote into ``dest`` back from the disk and compare it with the layer's own
    bytes (layer_mismatches, proven against the bundle's pinned ``digest`` in the same pass). A file that differs is
    named and written afresh from the layer (_rewrite_members), up to REWRITE_TRIES times, each time from the layer
    ``fetch()`` returns (Bundle.blob, which checks the cached blob against the digest first and fetches it again when
    it changed), and the whole layer is read back again after each write. One that still differs refuses, so the
    install switches only to a release whose every file matches the bundle (one bit of a large
    file has been seen to flip on its way to the disk, twice, on a box whose RAM a memory check then caught flipping
    bits). A pass that reads other bytes than the bundle's is made again, up to REWRITE_TRIES times too. -> bytes
    checked."""
    layer, writes, wrong_reads, wrong = tgz, 0, 0, ""
    while True:
        try:
            bad, total = layer_mismatches(layer, dest, digest)
        except LayerReadWrong as exc:
            wrong_reads, wrong = wrong_reads + 1, str(exc)
            if wrong_reads > REWRITE_TRIES:
                raise Refused(f"every read of the {name} layer gave other bytes than the bundle's ({wrong}): this "
                              "machine's disk or memory changes what is read, so nothing was switched")
            say(f"the check of the {name} layer read other bytes than the bundle's ({wrong}): checked and read again")
            layer = fetch() if fetch is not None else tgz
            continue
        if not bad:
            if writes:
                say(f"the {name} layer's files match the bundle after {writes} write(s) again")
            return total
        if writes == REWRITE_TRIES:
            raise Refused(f"{', '.join(sorted(bad)[:5])} of the {name} layer still differ from the bundle after "
                          f"{writes} writes from the checked layer: this machine's disk or memory changes what is "
                          "written, so nothing was switched")
        say(f"{len(bad)} file(s) of the {name} layer read back other than the bundle's "
            f"({', '.join(sorted(bad)[:5])}): written again from the layer ({writes + 1} of {REWRITE_TRIES})")
        layer = fetch() if fetch is not None else tgz
        try:
            _rewrite_members(layer, dest, set(bad), digest)
            writes += 1
        except LayerReadWrong as exc:       # nothing was replaced, so it counts as a wrong read, not a write
            wrong_reads, wrong = wrong_reads + 1, str(exc)
            if wrong_reads > REWRITE_TRIES:
                raise Refused(f"every read of the {name} layer gave other bytes than the bundle's ({wrong}): this "
                              "machine's disk or memory changes what is read, so nothing was switched")
            say(f"writing the {name} layer's files again read other bytes than the bundle's ({wrong}), so none was "
                "replaced")


def release_mismatches(bundle: "Bundle", layers: dict, info: dict, rel: Path, cpu_only: bool) -> dict:
    """{layer name: {path: what it must be}} for an installed release, every layer of its flavor read against the
    bundle as an install reads it back (a check alone: nothing is written)."""
    found = {}
    for name in FORMATS[info["format"]]:
        if name not in layers or (name == "stubs" and cpu_only):
            continue
        for _ in range(2):
            blob = bundle.blob(layers[name]["digest"], layers[name]["size"])
            try:
                bad = layer_mismatches(blob, rel, layers[name]["digest"])[0]
                break
            except LayerReadWrong as exc:
                say(f"the check of the {name} layer read other bytes than the bundle's ({exc}): read again")
        else:
            raise Refused(f"every read of the {name} layer gave other bytes than the bundle's: refused")
        if bad:
            found[name] = bad
    return found


# --- the release -----------------------------------------------------------------------------

def run(cmd, **kw) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise Refused(f"{Path(str(cmd[0])).name} {' '.join(map(str, cmd[1:3]))}... failed:\n"
                      f"{(r.stdout + r.stderr)[-3000:]}")
    return r.stdout


def host_gxx() -> "Path | None":
    """The host's g++ when nvcc 13.5 accepts its version (gcc 16 or older), else None."""
    gxx = shutil.which("g++")
    if not gxx:
        return None
    try:
        v = subprocess.run([gxx, "-dumpversion"], capture_output=True, text=True, timeout=30).stdout
        return Path(gxx) if 8 <= int(v.strip().split(".")[0]) <= GXX_MAX else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def gcc_rows(spec: Path) -> list:
    """lock/gcc.txt's rows as (url, sha256, md5), each checked: an https URL whose last part is a
    plain file name (it names the cached file), and hex digests."""
    rows = []
    for row in spec.read_text().splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        parts = row.split()
        if len(parts) != 3:
            raise Refused(f"lock/gcc.txt has a malformed row: {row[:120]!r}")
        url, sha, md5 = parts
        name = url.rsplit("/", 1)[-1]
        if (not url.startswith("https://") or not FILE_RE.fullmatch(name)
                or not re.fullmatch(r"[0-9a-f]{64}", sha) or not re.fullmatch(r"[0-9a-f]{32}", md5)):
            raise Refused(f"lock/gcc.txt names a package this installer will not fetch: {row[:120]!r}")
        rows.append((url, sha, md5))
    return rows


def build_compiler(rel: Path, cache: Path, toolchains: Path, pinned: bool = False) -> str:
    """rel/hostbin/{gcc,g++,cc,c++}, first on the serve's PATH, where nvcc looks by default
    (not NVCC_CCBIN, which turns two traces off). The host's g++ when it fits, else
    conda-forge's gcc 14 from the bundle's list (lock/gcc.txt: each package's URL, sha256 and
    md5), each package checked here before micromamba installs it offline."""
    hb = rel / "hostbin"
    hb.mkdir(exist_ok=True)
    gxx = None if pinned else host_gxx()
    if gxx is not None:
        gcc = shutil.which("gcc") or str(gxx).replace("g++", "gcc")
        links = {"gcc": gcc, "cc": gcc, "g++": str(gxx), "c++": str(gxx)}
        what = f"the host's g++ ({gxx})"
    else:
        spec = rel / "lock/gcc.txt"
        if not spec.is_file():
            raise Refused("this box has no g++ that nvcc 13.5 accepts (gcc 8 to 16), and the "
                          "bundle carries no compiler list: install g++ and run this again")
        say("fetching conda-forge's gcc 14" + ("" if pinned else " (no g++ here that nvcc 13.5 accepts)"))
        mm = fetch_checked(MICROMAMBA[0], MICROMAMBA[1], cache / "micromamba")
        mm.chmod(0o755)
        pkgs = private_dir(cache / "conda")
        lines = ["@EXPLICIT"]
        for url, sha, md5 in gcc_rows(spec):
            p = fetch_checked(url, sha, pkgs / url.rsplit("/", 1)[1])
            lines.append(f"{p.as_uri()}#{md5}")
        # a conda env holds its own absolute prefix, so it is made where it stays: one per list,
        # shared by every release that pins the same one
        prefix = toolchains / f"gcc-{sha256_file(spec)[:12]}"
        if not (prefix / ".complete").is_file():
            shutil.rmtree(prefix, ignore_errors=True)
            explicit = cache / "gcc.explicit.txt"
            explicit.write_text("\n".join(lines) + "\n")
            run([str(mm), "create", "-y", "-q", "--offline", "-p", str(prefix), "--file", str(explicit)],
                env=dict(os.environ, MAMBA_ROOT_PREFIX=str(cache / "mamba")))
            (prefix / ".complete").write_text("\n")
        bindir = prefix / "bin"
        links = {"gcc": bindir / "x86_64-conda-linux-gnu-gcc", "cc": bindir / "x86_64-conda-linux-gnu-gcc",
                 "g++": bindir / "x86_64-conda-linux-gnu-g++", "c++": bindir / "x86_64-conda-linux-gnu-g++"}
        what = "conda-forge's gcc 14"
    for name, target in links.items():
        if not os.access(target, os.X_OK):
            raise Refused(f"the compiler {target} is missing")
        (hb / name).unlink(missing_ok=True)
        (hb / name).symlink_to(target)
    return what


def fetch_checked(url: str, sha: str, dst: Path) -> Path:
    """``url`` into ``dst`` (kept as a cache), refused unless its sha256 is ``sha``."""
    if dst.is_file() and sha256_file(dst) == sha:
        return dst
    tmp = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if sha256_file(tmp) != sha:
        tmp.unlink()
        raise Refused(f"{url} arrived with the wrong sha256: refused")
    os.replace(tmp, dst)
    return dst


IMPORT_PTXAS_SCHEMA = "lineinfo-split/import-ptxas-pins@1"


def build_import_ptxas(rel: Path, toolchains: Path) -> str:
    """The import check's exact ptxas builds (lineinfo_split/import_ptxas.py) in
    toolchains/import-ptxas/<version>/ptxas, read-only: each from the NVIDIA cuda_nvcc archive
    that rel/lock/import_ptxas.json pins, the archive and then the binary refused unless its sha256
    is the pin's. A build already there with its pin is kept, so an upgrade fetches only what is
    new. The serve never downloads them."""
    pins = json.loads((rel / "lock/import_ptxas.json").read_text())
    if pins.get("schema") != IMPORT_PTXAS_SCHEMA:
        raise Refused(f"lock/import_ptxas.json is not an {IMPORT_PTXAS_SCHEMA} file")
    root = private_dir(toolchains) / "import-ptxas"
    root.mkdir(exist_ok=True)
    fetched = 0
    for version, pin in sorted(pins["ptxas"].items()):
        out = root / version / "ptxas"
        if out.is_file() and not out.is_symlink() and sha256_file(out) == pin["sha256"]:
            continue
        with tempfile.TemporaryDirectory(dir=root) as t:
            arc = fetch_checked(pin["archive"]["url"], pin["archive"]["sha256"],
                                Path(t) / "archive.tar.xz")
            part = Path(t) / "ptxas"
            with tarfile.open(arc, "r:xz") as tf:
                member = tf.getmember(pin["member"])
                src = tf.extractfile(member) if member.isfile() else None
                if src is None:
                    raise Refused(f"{pin['archive']['url']} holds no file {pin['member']}")
                with src, open(part, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            if sha256_file(part) != pin["sha256"]:
                raise Refused(f"the ptxas in {pin['archive']['url']} is not the pinned build: refused")
            part.chmod(0o555)
            out.parent.mkdir(exist_ok=True)
            os.replace(part, out)
        fetched += 1
    return f"import ptxas: {fetched} of {len(pins['ptxas'])} fetched"


def build_cuda(rel: Path, uv: str) -> None:
    """rel/cuda, a CUDA_HOME made of NVIDIA's pinned wheels (lock/nvidia.txt), laid out the way
    the studio's slim images lay theirs (kernelbox/modal_shared.py:_add_cuda_toolkit_slim)."""
    with tempfile.TemporaryDirectory(dir=rel) as t:
        run([uv, "pip", "install", "--quiet", "--no-deps", "--require-hashes", "--target", t,
             "-r", str(rel / "lock/nvidia.txt"), "--python", str(rel / "venv/bin/python")])
        root = Path(t) / "nvidia/cu13"
        cuda = rel / "cuda"
        for sub, dst in (("bin", "bin"), ("include", "include"), ("nvvm", "nvvm"), ("lib", "lib64")):
            if (root / sub).is_dir():
                shutil.copytree(root / sub, cuda / dst, symlinks=True, dirs_exist_ok=True)
    lib = rel / "cuda/lib64"
    for so in ("libnvrtc.so", "libnvrtc-builtins.so", "libcudart.so", "libnvJitLink.so"):
        found = sorted(lib.glob(so + ".*"))
        if found and not (lib / so).exists():
            (lib / so).symlink_to(found[0].name)
    if not (rel / "cuda/lib").exists():
        (rel / "cuda/lib").symlink_to("lib64")
    for tool in ("nvcc", "nvdisasm", "cuobjdump", "ptxas"):
        if not os.access(rel / "cuda/bin" / tool, os.X_OK):
            raise Refused(f"NVIDIA's wheels gave no {tool}")


def corpus_arches(record: dict) -> list:
    """Only architecture names from the bundle or its installed record can name member directories."""
    members = record.get("corpus_arches", [])
    if (not isinstance(members, list) or not all(isinstance(a, str) and ARCH_RE.fullmatch(a) for a in members)
            or len(set(members)) != len(members)):
        raise Refused("the bundle must name each corpus member by a distinct architecture")
    return members


def bundle_info(bundle: Bundle, layers: dict) -> dict:
    """lock/BUNDLE.json, with every field this installer builds a path or a setting from
    checked: the commit (it names the release directory) and the arches."""
    lockt = bundle.blob(layers["lock"]["digest"], layers["lock"]["size"])
    with tempfile.TemporaryDirectory() as t:
        extract(lockt, Path(t))
        info = json.loads((Path(t) / "lock/BUNDLE.json").read_text())
    if not isinstance(info, dict) or info.get("format") not in FORMATS:
        raise Refused(f"the bundle's format is {info.get('format') if isinstance(info, dict) else None!r}, "
                      f"not one of {', '.join(FORMATS)}: get a newer install.sh")
    commit = info.get("commit")
    if not isinstance(commit, str) or not COMMIT_RE.fullmatch(commit):
        raise Refused(f"the bundle's commit {str(commit)[:80]!r} is not 40 lowercase hex "
                      "characters: refused")
    arches = info.get("arches") or []
    if not isinstance(arches, list) or not all(isinstance(a, str) and ARCH_RE.fullmatch(a) for a in arches):
        raise Refused(f"the bundle's arches {str(arches)[:120]!r} are not all sm_XY names: refused")
    known = FORMATS[info["format"]]
    if other := sorted(str(n) for n in layers if n not in known):
        raise Refused(f"the bundle has layers this installer does not know ({', '.join(other)}): get a "
                      "newer install.sh")
    if missing := [n for n in known if n not in ("stubs", "corpus") and n not in layers]:
        raise Refused(f"the {info['format']} bundle has no {', '.join(missing)} layer: refused")
    members = corpus_arches(info)
    if bool(members) != ("corpus" in layers):
        raise Refused("the bundle's corpus layer and its list of members disagree")
    if members:
        info["corpus_digest"] = layers["corpus"]["digest"]
    return info



def build_release(bundle: Bundle, home: Path, uv: str, python: str, cpu_only: bool,
                  pinned_gcc: bool = False) -> tuple:
    """KG_HOME/releases/<commit>-<cpu|gpu>, complete, or Refused. Returns (path, BUNDLE.json, notes)."""
    layers = bundle.layers()
    for need in ("tree", "bin", "sched", "lock"):
        if need not in layers:
            raise Refused(f"the bundle has no {need} layer")
    info = bundle_info(bundle, layers)
    need = info.get("glibc_needed")
    have = glibc_version()
    if need and have < tuple(int(x) for x in need.split(".")[:2]):
        raise Refused(f"this bundle's binaries need glibc {need}; this box has "
                      f"{'.'.join(map(str, have))}")
    flavor = "cpu" if cpu_only else "gpu"         # a GPU release adds torch, its stubs, KernelBox
    if not cpu_only and "stubs" not in layers:
        raise Refused("this bundle carries no GPU set (no stubs layer); add --cpu-only")
    releases = private_dir(home / "releases")
    rel = releases / f"{info['commit']}-{flavor}"
    if rel.parent.resolve() != releases.resolve() or not RELEASE_RE.fullmatch(rel.name):
        raise Refused(f"the release directory {rel} would not sit in {releases}: refused")
    if (rel / ".complete").is_file():
        if not foreign_release(rel, info["commit"]):
            # Two builds of one commit can carry different subsets, or only one can carry a subset.
            installed = json.loads((rel / ".complete").read_text())
            if (installed.get("corpus_digest") != info.get("corpus_digest")
                    or corpus_arches(installed) != corpus_arches(info)):
                raise Refused(f"{rel.name} is already installed with different corpus data. "
                              "Build the new bundle at a new commit.")
            # .complete is written before the smoke, so a retry after a red smoke lands here: a release of this very
            # bundle (or one that records none) is used again only if every file of it still reads back as the
            # bundle's (public 26's flipped corpus file). One that differs refuses: it may be running, after a hot
            # reload too, so it is neither removed nor changed here, and what it built from the flipped file (its
            # pch, bake and reference) would outlive a repair. One from another bundle of this commit is left to
            # install()'s --bundle-digest check.
            if installed.get("bundle_digest") in (None, bundle.digest):
                say(f"{rel.name[:12]} is already installed: reading its files back against the bundle")
                differ = release_mismatches(bundle, layers, info, rel, cpu_only)
                if differ:
                    paths = sorted(p for bad in differ.values() for p in bad)
                    raise Refused(f"the release {rel.name} that is here already holds {len(paths)} file(s) that "
                                  f"differ from this bundle ({', '.join(paths[:5])}), so nothing was switched. Once "
                                  f"neither {home}/current nor {home}/previous names it, remove that release's "
                                  "folder and run this again, so it is built and checked afresh")
            say(f"{rel.name[:12]} is already installed, checking its inline SASS reference")
            write_release_pth(rel)                     # a release installed before the .pth had none
            build_sass_reference(rel, home, reuse=True)
            return rel, info, ["the release was already installed"]
        # a directory of this name that is not this bundle's release: a hot update's (which a
        # collision alone could name so), one patched by hand, or another commit's record
        cur = home / "current"
        if cur.is_symlink() and cur.resolve() == rel.resolve():
            raise Refused(f"the running release {rel.name} is not {info['commit'][:10]}'s bundle "
                          "release (it was patched by hand or by a hot update), and this bundle's "
                          "release needs its name: `cudaexplorer update` to another commit first, or "
                          "`cudaexplorer rollback`, then run this again")
        say(f"{rel.name} is not this bundle's release (patched or hot), so it is built again")
    # built where it stays (a venv and its scripts hold absolute paths), and complete only once
    # .complete is written last; a half-built one is rebuilt from scratch
    part = rel
    writable_guest_sched(part)                 # its bake left it read-only, which would keep it here
    shutil.rmtree(part, ignore_errors=True)
    private_dir(part)
    notes = []
    t0 = time.time()
    checked, t_check = 0, 0.0
    for name in FORMATS[info["format"]]:
        if name not in layers or (name == "stubs" and cpu_only):
            continue
        say(f"fetching the {name} layer ({layers[name]['size'] / 1e6:.0f} MB)")
        blob = bundle.blob(layers[name]["digest"], layers[name]["size"])
        if name == "corpus":
            extract_corpus(blob, part, info["corpus_arches"])
        else:
            extract(blob, part)
        t1 = time.time()
        checked += verify_layer(blob, part, name,
                                lambda name=name: bundle.blob(layers[name]["digest"], layers[name]["size"]),
                                layers[name]["digest"])
        t_check += time.time() - t1
    notes.append(f"layers in {time.time() - t0:.0f} s, of which {t_check:.0f} s read {checked / 1e6:.0f} MB back "
                 "against the bundle")
    t0 = time.time()
    say("making the Python environment")
    run([uv, "venv", "--quiet", "--python", python, str(part / "venv")])
    run([uv, "pip", "sync", "--quiet", "--require-hashes", "--python", str(part / "venv/bin/python"),
         str(part / "lock" / ("studio.txt" if cpu_only else "gpu.txt"))])
    say("fetching NVIDIA's CUDA wheels (nvcc, nvdisasm, ptxas, NVRTC)")
    build_cuda(part, uv)
    say("fetching the exact ptxas builds the import check rebuilds Triton imports with")
    notes.append(build_import_ptxas(part, home / "toolchains"))
    if not cpu_only:
        # torch's math libraries, which KernelBox never calls, were left out of gpu.txt: the
        # prebuilt stubs stand in for them (kernelbox/_torch_stubs.py), checked against torch's bytes
        say("putting in the torch stubs")
        py = str(part / "venv/bin/python")
        run([py, str(part / "repo/studio/kernelbox/python/kernelbox/_torch_stubs.py"), "apply-prebuilt",
             "--prebuilt", str(part / "stubs"), "--python", py, "--stripped-absent"])
    notes.append(build_compiler(part, home / "cache", home / "toolchains", pinned_gcc))
    # packages whose import root differs from their directory (app.py PYLINKS)
    (part / "pylink").mkdir(exist_ok=True)
    (part / "pylink/numscope").unlink(missing_ok=True)
    (part / "pylink/numscope").symlink_to("../repo/studio/numscope")
    write_release_pth(part)
    run([str(part / "venv/bin/python"), "-m", "compileall", "-q", "-j", "0",
         *[str(part / "repo" / d) for d in ("core", "studio", "sass-isa/tools")
           if (part / "repo" / d).is_dir()]])
    notes.append(f"environment in {time.time() - t0:.0f} s")
    build_sass_reference(part, home)
    notes.append(build_release_pch(part, home, info.get("arches") or []))
    (part / ".complete").write_text(json.dumps({"installed": time.time(), **info}) + "\n")
    return rel, info, notes


def sass_reference_env(home: Path) -> dict:
    """What the installer and a direct release-sass-reference command inherit from the shell."""
    # Let the release's child_env supply all tool and table paths. It otherwise inherits
    # checkout aliases such as NVSP_DIR and KBOX_SASS_ASSEMBLER_DIR, and native library overrides.
    keep = ("HOME", "XDG_CONFIG_HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["KG_HOME"] = str(home)
    return env


def build_sass_reference(rel: Path, home: Path, *, reuse: bool = False) -> None:
    """Build with the release's own tools and tables. An older installer or update may have
    sealed this release without its reference, so reuse only a file that passes the same checks."""
    rel = rel.resolve()
    if not (rel / INLINE_SASS / "reference_file.py").is_file():  # before the prebuilt reference
        return
    if reuse:
        try:
            _check_sass_reference(rel)
            return
        except OSError:
            pass
    say("building the inline SASS reference")
    try:
        run([str(rel / "venv/bin/python"), "-I", "-B", str(rel / "repo/studio/cloud/selfhost/kernelgod.py"),
             "release-sass-reference", str(rel)], timeout=300, env=sass_reference_env(home))
        _check_sass_reference(rel)
    except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired, Refused) as exc:
        raise Refused(f"inline_sass_reference_failed: {exc}") from exc


def _check_sass_reference(rel: Path) -> None:
    """Use the front's reader even under install.sh's isolated, standard-library-only Python."""
    try:
        from rsi_core.sass_reference import read_sass_reference
    except ModuleNotFoundError:
        import runpy
        reader = rel / "repo/core/rsi_core/sass_reference.py"
        read_sass_reference = runpy.run_path(str(reader))["read_sass_reference"]
    read_sass_reference(rel / INLINE_SASS / "reference.json", os.geteuid(), require_0444=True)


# seconds the header precompile step of an install or a hot update may take in all (build_release_pch)
PCH_STEP_S = 600.0


def build_release_pch(rel: Path, home: Path, arches: list) -> str:
    """rel/pch, the header precompile each person's parses read where their view keeps the release
    read-only (lineinfo_split/release_pch.py), built here because its keys name the release's own path.
    The header libraries a serve searches (kernelgod.child_env's KSCOPE_LIBRARY_DIR) are in every key
    too, so they are laid down first, as a start would (kernelgod.fetch_libraries), which then finds
    them in place; pins already laid down are kept, not fetched again. The build itself runs in the
    environment the release's serve gets (`cudaexplorer release-pch`, kernelgod.child_env), so it
    computes the keys the serve's parses do. Never a refusal: without the set every parse builds its
    own PCH, as before, so a failure is only a note. The whole step has PCH_STEP_S: a first fetch of
    the libraries may take most of it, and the build of eight arches takes about 10 s."""
    if not arches:
        return "no header precompile: the bundle names no arch"
    py = str(rel / "venv/bin/python")
    env = {k: v for k, v in os.environ.items() if not k.startswith("KSCOPE_")}   # the release's own pins
    t0 = time.monotonic()
    try:
        subprocess.run([py, "-s", "-P", str(rel / "repo/studio/kernelscope/src/lineinfo_split/libraries.py"),
                        "fetch", str(home / "toolchains/libraries"), "--warn", "--limit", "300"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=330, env=env)
        said = subprocess.run([py, str(rel / "repo/studio/cloud/selfhost/kernelgod.py"), "release-pch", str(rel),
                               *(x for a in arches for x in ("--arch", a))],
                              capture_output=True, text=True, errors="replace",
                              timeout=max(60.0, PCH_STEP_S - (time.monotonic() - t0)),
                              env={**os.environ, "KG_HOME": str(home)})
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"no header precompile ({type(e).__name__})"
    lines = said.stdout.strip().splitlines() or said.stderr.strip().splitlines()[-1:] or ["it said nothing"]
    return f"header precompile in {time.monotonic() - t0:.0f} s: {'; '.join(lines)[:400]}"


def foreign_release(rel: Path, commit: str) -> bool:
    """``rel`` holds something other than the bundle release of ``commit``: a hot release's record, a
    hand-patch mark, or a record of another commit."""
    try:
        rec = json.loads((rel / ".complete").read_text())
    except (OSError, ValueError):
        return True
    return (not isinstance(rec, dict) or rec.get("kind") == "hot" or rec.get("commit") != commit
            or (rel / HAND_MARK).exists())


def write_release_pth(rel: Path) -> None:
    """List the release's source directories in a .pth file of its venv, because a ``python -I``
    ignores PYTHONPATH but still reads the venv's .pth files."""
    site = sorted((rel / "venv/lib").glob("python3*/site-packages"))
    if len(site) != 1:
        raise Refused(f"the release venv has {len(site)} site-packages directories, not one")
    # real paths: a job's sandbox binds real directories only, so a home reached through a link
    # would name paths the sandbox does not have
    real = rel.resolve()
    lines = [str(real / "repo" / d) for d in SOURCE_DIRS] + [str(real / "pylink")]
    (site[0] / "kernelgod-release.pth").write_text("".join(f"{x}\n" for x in lines))


def mark_smoked(rel: Path) -> None:
    """The release passed its smoke; only such a release is one a rollback may go back to."""
    (rel / ".smoked").write_text(json.dumps({"at": time.time()}) + "\n")


def mark_served(rel: Path) -> None:
    """A hot release, which has no smoke of its own, came up and answered; a rollback may go back to it."""
    (rel / ".served").write_text(json.dumps({"at": time.time()}) + "\n")


# --- secrets and settings --------------------------------------------------------------------

def bundle_token(cfg: Path) -> str:
    """This server's KernelBox bundle path secret: 64 hex digits (256 bits) in a mode-600 file
    under ~/.config/cudaexplorer, minted the first time and kept after, so a rerun or an update keeps
    the address the page shows. A file anyone else may read, or that holds anything else, is
    replaced by a new secret. Never printed."""
    p = cfg / BUNDLE_TOKEN_FILE
    try:
        st, text = p.lstat(), p.read_text().strip()
        if stat.S_ISREG(st.st_mode) and not st.st_mode & 0o077 and re.fullmatch(r"[0-9a-f]{64}", text):
            return text
    except (OSError, UnicodeDecodeError):
        pass
    token = secrets.token_hex(32)
    write_private(p, token + "\n")
    return token


def gain_token_flags(entry: dict, flags: tuple) -> list:
    """A KernelBox token entry from an install made before ``flags`` (such as "subclients" and
    "fair") gains each one it lacks, set true in place, with its token, tier and other keys kept.
    An operator's own false stays false, and "fair" is not added where sub-clients are off, because
    fair turns are between sub-clients. The hosted installer (bootstrap.py) uses it too. -> the
    flags it gained, empty when nothing changed."""
    missing = [f for f in flags if f not in entry]
    if "fair" in missing and entry.get("subclients") is False:
        missing.remove("fair")
    entry.update(dict.fromkeys(missing, True))
    return missing


def mint_secrets(cfg: Path, cpu_only: bool) -> list:
    """The first install's tokens, each in a mode-600 file under ~/.config/cudaexplorer; never
    printed. Existing files are kept, so a rerun signs nobody out."""
    made = []
    studio = cfg / "studio.json"
    if not studio.is_file():
        # the agent token is the owner's: its work counts against the owner's fair share
        # (serve/principal.py:person_of), and its runs wait behind the owner's own interactive ones
        write_private(studio, json.dumps({
            "owner": secrets.token_urlsafe(32),
            "agents": {"agent": {"token": secrets.token_urlsafe(32), "owner": "owner"}},
            "actor_key": secrets.token_hex(32)}, indent=1) + "\n")
        made.append(studio.name)
    s = json.loads(studio.read_text())
    agent = s.get("agents", {}).get("agent")
    if isinstance(agent, dict) and "owner" not in agent:
        agent["owner"] = "owner"              # an install from before fair turns, tokens kept
        write_private(studio, json.dumps(s, indent=1) + "\n")
    write_private(cfg / TOKEN_FILE["kscope"], s["agents"]["agent"]["token"] + "\n")
    bundle_token(cfg)
    if not cpu_only:
        kfile = cfg / "kbox-server-tokens.json"
        if not kfile.is_file():
            # KernelBox's own server tokens (kbox-mcp --tokens-file): the serve's admin token, so
            # Profile works on the owner's own box, and the agents' non-admin one. The serve's
            # token allows sub-clients, so each of its users is a client of their own in KernelBox
            # (their own rate bucket and turn; serve/principal.py:kbox_client_id), and is fair, so
            # those turns are weighed by role (rsi_core.fairq).
            write_private(kfile, json.dumps({"agents": {
                "kscope-admin": {"token": secrets.token_urlsafe(32), "tier": "admin",
                                 "subclients": True, "fair": True},
                "agent": {"token": secrets.token_urlsafe(32), "tier": "standard"}}}, indent=1) + "\n")
            made.append(kfile.name)
        servers = json.loads(kfile.read_text())
        serve_token = servers["agents"].get("kscope-admin")
        if isinstance(serve_token, dict) and gain_token_flags(serve_token, ("subclients", "fair")):
            write_private(kfile, json.dumps(servers, indent=1) + "\n")
        kb = servers["agents"]["agent"]["token"]
        write_private(cfg / TOKEN_FILE["kbox"], kb + "\n")
    return made


def person_token_entry() -> dict:
    """A new persons' token for this install's KernelBox (PERSON_TOKEN): tier person, which runs,
    compiles and profiles but reads nothing stored and only its own sub-client's jobs, with sub-clients,
    because each person's calls go as a client of their own. It is random, so it is none of the
    install's other tokens."""
    return {"token": secrets.token_urlsafe(32), "tier": "person", "subclients": True}


def set_person_token(person: Path, own: Path, want: bool, repair: bool = True) -> bool:
    """The persons' token file ``person``, checked against this install's own KernelBox tokens file
    ``own`` (person_token): with ``want``, kept when it passes the checks and, with ``repair``, nobody
    else may read it, else made anew (only when it is missing, without ``repair``); without, removed. A
    file others could read gets a new token, because the old one may be known. True when it changed."""
    if not want:
        if not (person.exists() or person.is_symlink()):
            return False
        person.unlink()
        return True
    try:
        st = person.lstat()
    except FileNotFoundError:
        st = None
    if st is not None:
        exposed = repair and not (stat.S_ISREG(st.st_mode) and not st.st_mode & 0o077)
        try:
            person_token(person, own)
            if not exposed:
                return False
        except Refused:
            if not repair:
                raise
    write_private(person, json.dumps({"agents": {PERSON_TOKEN: person_token_entry()}}, indent=1) + "\n")
    return True


def mint_personal_kbox_tokens(cfg: Path, want: bool = True) -> bool:
    """The persons' token file under ``cfg`` (set_person_token): with ``want`` kept when it passes the
    checks, else made anew, and without it removed. An install from before that file kept the token in
    its own KernelBox tokens file, which loses it here. True when either file changed. The installer
    calls this only at the switch, while the service is stopped, because the running serve holds the
    old token: a rerun whose smoke fails leaves both as they were (the smoke has a token of its own,
    kernelgod.py:cmd_smoke). The old persons' KernelBox's own file (PERSONAL_KBOX_TOKENS) is left as it
    is."""
    own = cfg / KBOX_TOKENS
    moved = False
    try:
        servers = json.loads(own.read_text())
        if isinstance(servers.get("agents"), dict) and PERSON_TOKEN in servers["agents"]:
            del servers["agents"][PERSON_TOKEN]
            write_private(own, json.dumps(servers, indent=1) + "\n")
            moved = True
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError) as exc:
        raise Refused(f"{own} is not a KernelBox tokens file with \"agents\" ({type(exc).__name__})") from None
    return set_person_token(cfg / PERSON_TOKENS, own, want) or moved




def mcp_servers(settings: dict, launcher: Path) -> dict:
    """The MCP servers an agent reaches. Claude Code asks `cudaexplorer mcp-headers` for each
    one's Authorization header on every connection, so no config holds a token."""
    def helper(name: str) -> str:
        return f"{shlex.quote(str(launcher))} mcp-headers {name}"
    def server(name: str, port: int) -> dict:
        return {"type": "http", "url": f"http://127.0.0.1:{port}/mcp", "headersHelper": helper(name),
                "timeout": MCP_TOOL_TIMEOUT_S * 1000}
    servers = {"kscope": server("kscope", settings["port"])}
    if not settings.get("cpu_only"):
        servers["kbox"] = server("kbox", settings["kbox_port"])
    return servers


def write_mcp_configs(cfg: Path, settings: dict, launcher: Path) -> None:
    """Agent configs for Claude Code and Codex (mode 600). Neither holds a token: Claude Code
    runs the header helper, and Codex reads the token from the variable bearer_token_env_var
    names."""
    servers = mcp_servers(settings, launcher)
    write_private(cfg / "mcp/claude-code.json", json.dumps({"mcpServers": servers}, indent=1) + "\n")
    toml = []
    for name, s in servers.items():
        toml += [f"[mcp_servers.{name}]", f'url = "{s["url"]}"',
                 f'bearer_token_env_var = "{TOKEN_ENV[name]}"', f"tool_timeout_sec = {MCP_TOOL_TIMEOUT_S}", ""]
    write_private(cfg / "mcp/codex.toml", "\n".join(toml))


# --- ports -----------------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_taken(port: int) -> bool:
    """Something listens on 127.0.0.1:``port``. The bind sets SO_REUSEADDR as our servers do, so
    the TIME_WAIT connections a stopped server leaves behind do not count."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


#: where the inner ports (the serve's, the viewer's and KernelBox's) come from: below every common ephemeral range,
#: so no outgoing connection on the box holds one while the studio is stopped and keeps it from starting again.
#: `--inner-ports FIRST-LAST` moves it, for a box whose ports there belong to something else, and a rerun keeps that.
INNER_SPAN = range(8300, 9000)
INNER_PORTS_RE = re.compile(r"(\d{4,5})-(\d{4,5})")


def inner_span_choice(flag: "str | None", old: dict) -> range:
    """The span the inner ports come from under this run: ``--inner-ports FIRST-LAST`` when given, else the old
    install.json's ``inner_ports``, else INNER_SPAN. A span outside 1024-65535, or of fewer ports than the inner
    ports it places, is refused."""
    text = flag if flag is not None else old.get("inner_ports")
    if text is None:
        return INNER_SPAN
    found = INNER_PORTS_RE.fullmatch(text) if isinstance(text, str) else None
    first, last = (int(found[1]), int(found[2])) if found else (0, 0)
    if not (found and 1024 <= first and last <= 65535 and last - first + 1 >= 3):
        raise Refused(f"inner ports {text!r} are not FIRST-LAST with 1024 <= FIRST, LAST <= 65535 and at least 3 "
                      "ports; rerun with --inner-ports FIRST-LAST")
    return range(first, last + 1)
#: the kernel's range of local ports for outgoing connections, and Linux's own default for when it cannot be read
EPHEMERAL_FILE = Path("/proc/sys/net/ipv4/ip_local_port_range")
EPHEMERAL_DEFAULT = (32768, 60999)


def ephemeral_range() -> "tuple[int, int]":
    """The first and last port the kernel hands outgoing connections (EPHEMERAL_FILE), or EPHEMERAL_DEFAULT."""
    try:
        low, high = (int(n) for n in EPHEMERAL_FILE.read_text().split())
    except (OSError, ValueError):
        return EPHEMERAL_DEFAULT
    return low, high


def pick_ports(door: int, old: dict, ours: bool, span: range = INNER_SPAN) -> dict:
    """The door's port and the inner ones, as one set with no two alike. An inner port lies in ``span`` and
    outside the box's ephemeral range. It keeps the install's old value when that is such a port and still ours
    (``ours``: our service may hold it) or free, else takes its first choice when that is such a port and free,
    else the first free one of the span. An old value that moves is said, and an install is refused when fewer
    such ports are left than inner ports to place. The door's port is the owner's choice, and one in the span is
    left out of the inner ports. An older install's persons' KernelBox port is dropped, because the persons now
    use the install's own KernelBox."""
    low, high = ephemeral_range()
    out = {"port": door}
    inner = [("serve_port", SERVE_PORT), ("viewer_port", VIEWER_PORT), ("kbox_port", KBOX_PORT)]
    for key, want in inner:
        was = old.get(key) if isinstance(old.get(key), int) and not isinstance(old.get(key), bool) else None
        used = set(out.values())
        pick = next((p for p in (was, want, *span)
                     if p in span and not low <= p <= high and p not in used
                     and ((ours and p == was) or not port_taken(p))), None)
        if pick is None:
            raise Refused(f"no port from {span[0]} to {span[-1]} is free and outside this box's "
                          f"ephemeral range ({low}-{high}, {EPHEMERAL_FILE}) for the studio's {key}: free one, or "
                          "move the ephemeral range off them")
        if was is not None and was != pick:
            say(f"{key} moves from {was} to {pick}" + (
                "; agents set up with `cudaexplorer mcp claude` or `cudaexplorer mcp codex` need it run again"
                if key == "kbox_port" else ""))
        out[key] = pick
    return out


# --- stores and snapshots --------------------------------------------------------------------

# KernelScope names its data dir's layout in data/format.json (lineinfo_split/items, a versioned
# format read here by name, since this unit is stdlib only). An older serve's store has data/store and
# no stamp, and this release's serve refuses it (store_layout).
STORE_LAYOUT = "kscope-items@2"
LAYOUT_FILE = "format.json"


def fresh(data: Path) -> bool:
    """The serve's store holds nothing yet (a settings file and the layout stamp at most)."""
    for d, _ds, fs in os.walk(data):
        if any(not (Path(d) == data / "data" and f in ("settings.json", LAYOUT_FILE)) for f in fs):
            return False
    return True


def read_layout(stamp: Path) -> dict:
    """An unreadable stamp refuses the operation; it is never evidence of another layout."""
    for attempt in range(3):
        try:
            doc = json.loads(stamp.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or not isinstance(doc.get("layout"), str):
                raise Refused(f"{stamp} is not a readable layout stamp")
            return doc
        except FileNotFoundError:
            raise
        except ValueError as exc:
            raise Refused(f"{stamp} is unreadable ({exc})") from exc
        except OSError as exc:
            if attempt == 2:
                raise Refused(f"{stamp} is unreadable ({exc})") from exc
            time.sleep(0.01 * (attempt + 1))




def pair_layout(pair: Path) -> "str | None":
    """The storage layout of the data/work pair ``pair``: its stamp, the old graph layout for a store
    with data/store/graph.sqlite and no stamp, or None for neither. An unreadable stamp refuses."""
    try:
        return read_layout(pair / "data" / LAYOUT_FILE)["layout"]
    except FileNotFoundError:
        return "kscope-graph" if (pair / "data/store/graph.sqlite").is_file() else None


def release_layout(release: Path) -> str:
    """The storage layout declared by a release's item-store implementation, or the legacy layout."""
    module = release / "repo/studio/kernelscope/src/lineinfo_split/items/__init__.py"
    try:
        source = module.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "kscope-graph"
    for stmt in ast.parse(source).body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LAYOUT" for t in stmt.targets):
            value = ast.literal_eval(stmt.value)
            if isinstance(value, str):
                return value
    raise Refused(f"{module} does not declare its storage layout")


# The retention policy of an install whose owner never chose one. install.json's "retention" is the policy the install runs, which the supervisor and a
# rollback read, and "retention_chosen" says whether it is the owner's own choice. Installers before
# the personal default wrote "shared" whether or not the owner chose it, so an unmarked "shared" is no
# choice, while they wrote "personal" only when the owner asked for it, so an unmarked one is.
DEFAULT_RETENTION = "personal"


def install_retention(flag: "str | None", old: dict) -> "tuple[str, bool]":
    """The policy this run installs, and whether the owner chose it: ``--retention`` when given,
    else the old install.json's when the owner chose it (retention_chosen_by_owner), else the default."""
    if flag:
        return flag, True
    if retention_chosen_by_owner(old):
        return old["retention"], True
    return DEFAULT_RETENTION, False


def retention_chosen_by_owner(cfg: dict) -> bool:
    """Whether install.json's policy is the owner's own choice: marked so, or an unmarked "personal",
    which installers before the personal default wrote only on --retention personal."""
    if cfg.get("retention") not in ("shared", "personal"):
        return False
    chosen = cfg.get("retention_chosen")
    return chosen is True or (chosen is None and cfg["retention"] == "personal")


def runs_personal(cfg: dict) -> bool:
    """Whether an install runs retention personal: install.json's ``retention``, else the default
    for an install that records none."""
    return (cfg.get("retention") or DEFAULT_RETENTION) == "personal"


# Who may look around the default kernel at the door without an account (docs/self-hosting.md): nobody, anyone,
# or a browser that opened a valid invite link. install.json's "preview" holds a mode other than "off", which the
# supervisor reads (kernelgod.py preview_snapshot); the default is off until the preview is switched on for main.
PREVIEW_MODES = ("off", "public", "link")


def preview_choice(flag: "str | None", old: dict, page_only: bool, retention: str, registration: str) -> str:
    """The preview mode this run installs: ``--preview`` when given, else the old install.json's, else off. A "link"
    preview is for people with an invite, so it needs a door that keeps people (page-only, or personal retention),
    and is refused on any other. A "public" preview on a door that keeps people lets strangers register, so that
    door must keep each of them apart and cap them: personal retention, where each person has a workspace of
    their own, and page-only, whose serve is public (KSCOPE_PUBLIC=1), which gives each person at most 8 GiB
    unless the owner set a cap (KernelScope's serve/person_cgroups.py PUBLIC_MEM_MAX) and answers only what the
    page sends (public_preview_unguarded). Unless ``registration`` is "invite" (registration_choice): then nobody
    registers without an invite, as under a "link" preview, and the public preview is only a look around."""
    mode = flag or old.get("preview") or "off"
    if mode not in PREVIEW_MODES:
        raise Refused(f"preview_unknown: install.json's preview is {mode!r}, not one of {', '.join(PREVIEW_MODES)}; "
                      "rerun with --preview off, public or link")
    if mode == "link" and not (page_only or retention == "personal"):
        raise Refused("preview_link_needs_people: --preview link shows the preview to people who opened an invite "
                      "link, and this studio keeps no people. Rerun with --retention personal or with --page-only, "
                      "or with --preview off")
    if public_preview_unguarded(mode, page_only, retention, registration) and retention == "personal":
        raise Refused("preview_public_needs_page_only: --preview public lets anyone register on this studio, which "
                      "keeps people, so it must be page-only, where each person's memory is capped as on any public "
                      "studio. Rerun with --page-only, with --registration invite, or with --preview link or off")
    if public_preview_unguarded(mode, page_only, retention, registration):
        raise Refused("preview_public_needs_personal: --preview public lets anyone register on this studio, and on "
                      "a page-only studio with shared retention everyone who registers works in one shared "
                      "workspace, so a stranger would see every person's kernels. Rerun with --retention personal, "
                      "with --registration invite, or with --preview link or off")
    return mode


def preview_builds_choice(flag: "str | None", old: dict, preview: str, retention: str) -> bool:
    """Whether this run lets the preview's visitors compile one file each (docs/self-hosting.md "Compile only"):
    ``--preview-builds on`` or ``off`` when given, else the old install.json's, else off. Their builds run in the guest
    serve a people front starts (KernelScope's serve/guests.py), so they need personal retention and a preview."""
    on = (flag == "on") if flag else old.get("preview_builds") is True
    if on and retention != "personal":
        raise Refused("preview_builds_need_personal: --preview-builds on runs visitors' builds in the guest serve of a "
                      "personal studio's people front. Rerun with --retention personal, or with --preview-builds off")
    if on and preview == "off":
        raise Refused("preview_builds_need_preview: --preview-builds on lets the preview's visitors build, and this "
                      "studio shows no preview. Rerun with --preview public or link, or with --preview-builds off")
    return on


def share_links_choice(flag: "str | None", old: dict, preview: str, builds: bool) -> bool:
    """Whether people here may make share links of one kernel, which anyone opens as a compile-only guest
   : ``--share-links on`` or ``off`` when given, else the old install.json's,
    else off. A link's visitor compiles in the guest serve that --preview-builds starts, and opens it with no sign-in,
    which only a public preview's door lets every visitor do."""
    on = (flag == "on") if flag else old.get("share_links") is True
    if on and not builds:
        raise Refused("share_links_need_builds: --share-links on lets a link's visitors compile its kernel in the "
                      "guest serve, which --preview-builds on starts. Rerun with --preview-builds on, or with "
                      "--share-links off")
    if on and preview != "public":
        raise Refused("share_links_need_public: --share-links on opens a link with no sign-in, which a door lets "
                      "every visitor do only under --preview public. Rerun with --preview public, or with "
                      "--share-links off")
    return on


def public_preview_unguarded(mode: str, page_only: bool, retention: str, registration: str) -> bool:
    """Whether a "public" preview would let strangers register where they must not (preview_choice). A studio that
    keeps people (page-only, or personal retention) lets anyone register under a public preview, so it must be
    both: personal retention, else everyone who registers on a shared page-only studio shares one workspace and
    sees every person's kernels; and page-only, else a stranger's memory is not capped. A shared studio that is
    not page-only keeps no people, so nobody registers there and its public preview is only a look around. So is
    one whose ``registration`` is "invite": nobody registers there without an invite, as under a "link" preview."""
    keeps_people = page_only or retention == "personal"
    return (mode == "public" and registration != "invite" and keeps_people
            and not (page_only and retention == "personal"))


# Who may register (install.json's "registration", the same two as frontdoor.py REGISTRATIONS): "open", the default,
# lets a public preview's visitors register without an invite, and "invite" asks everyone for one. With "invite", the
# owner may set one line on how to ask for an invite, which a public preview shows its visitors (registration_contact).
REGISTRATIONS = ("open", "invite")
REGISTRATION_CONTACT_MAX = 200


def registration_choice(flag: "str | None", old: dict) -> str:
    """Who may register under this run: ``--registration`` when given, else the old install.json's, else open. Only
    a missing key is open: any other value that is not one of REGISTRATIONS is refused, never read as open."""
    registration = flag or old.get("registration", "open")
    if registration not in REGISTRATIONS:
        raise Refused(f"registration_unknown: install.json's registration is {registration!r}, not open or invite; "
                      "rerun with --registration open or invite")
    return registration


# What a sign-up invite's link opens where a preview is shown (install.json's invite_opens, frontdoor.py INVITE_OPENS):
# the preview, whose Welcome holds the sign-up form, the default, or the sign-up form at once, as before
INVITE_OPENS = ("preview", "signup")


def invite_opens_choice(flag: "str | None", old: dict) -> str:
    """What an invite's link opens under this run: ``--invite-opens`` when given, else the old install.json's, else
    the preview. Any other value is refused, never read as the default."""
    opens = flag or old.get("invite_opens", "preview")
    if opens not in INVITE_OPENS:
        raise Refused(f"invite_opens_unknown: install.json's invite_opens is {opens!r}, not preview or signup; rerun "
                      "with --invite-opens preview or signup")
    return opens


# How many sign-up invites each person may make of their own, from their account page (install.json's
# person_invites, frontdoor.py Door._person_invite). 0, the default, lets nobody but the owner
# invite; `cudaexplorer people --more-invites` raises one person's or everyone's.
PERSON_INVITES_MAX = 100


def person_invites_choice(flag: "int | None", old: dict) -> int:
    """How many invites each person may make under this run: ``--person-invites`` when given, else the old
    install.json's, else 0. Any other value is refused, never read as 0."""
    n = flag if flag is not None else old.get("person_invites", 0)
    if not (isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= PERSON_INVITES_MAX):
        raise Refused(f"person_invites_unknown: install.json's person_invites is {n!r}, not a whole number from 0 to "
                      f"{PERSON_INVITES_MAX}; rerun with --person-invites N")
    return n


def isolation_choice(old: dict, retention: str) -> dict:
    """install.json's require_person_isolation as this run writes it. An install that gives each person a workspace
    of their own from this run, a fresh one or one that was shared, requires person isolation, so no person's serve
    starts without its own view of the filesystem and its own cgroup. A rerun keeps what the earlier install.json
    holds: true, false (`cudaexplorer people --isolation off`), or nothing at all for a personal install from before
    this default, which stays as it was."""
    kept = old.get("require_person_isolation")
    if isinstance(kept, bool):
        return {"require_person_isolation": kept}
    if retention == "personal" and old.get("retention") != "personal":
        return {"require_person_isolation": True}
    return {}


def registration_contact_problem(text) -> "str | None":
    """Why ``text`` cannot be the line a public preview shows a visitor on how to ask for an invite, or None. It is
    plain text on one line of at most REGISTRATION_CONTACT_MAX characters, with no control or format character: no
    newline, and no right-to-left override that would make it read as other words. The door shows it escaped, as
    text, never as HTML or a link (frontdoor.py show_preview)."""
    if not isinstance(text, str):
        return "is not text"
    if len(text) > REGISTRATION_CONTACT_MAX:
        return f"is longer than {REGISTRATION_CONTACT_MAX} characters"
    if not text.isprintable():
        return "holds a newline, a control character or a format character"
    return None


def registration_contact_choice(flag: "str | None", old: dict) -> str:
    """The owner's line on how to ask for an invite: ``--registration-contact`` when given, where an empty one
    removes it, else the old install.json's, else none."""
    text = old.get("registration_contact", "") if flag is None else flag.strip()
    why = registration_contact_problem(text)
    if why:
        raise Refused(f"registration_contact_bad: the line on how to ask for an invite {why}; rerun with "
                      "--registration-contact and one line of plain text, or with --registration-contact ''")
    return text


# A personal install's guests send their GPU work to the install's own KernelBox, which runs
# storeless, with a token of their own: install.json's
# "personal_kbox": "shared", which an older install's "own" (a second, ephemeral KernelBox) now means
# too. Without it, this is what the installer and `cudaexplorer status` say.
GUESTS_OFF_GPU = ("guests cannot run kernels on the GPU until the installer runs again with "
                  "--own-personal-kbox, which gives them the install's own KernelBox with a token of "
                  "their own; the owner's runs are unaffected")
# How `cudaexplorer status` names the persons' way to the GPU when it does not answer (service_up reads
# it, from the running release's status, so an older release's wording counts too)
PERSONS_KBOX = "the persons' KernelBox"


def shared_personal_kbox(cfg: dict) -> bool:
    """Whether the persons' serves use the install's own KernelBox, under credentials made from the persons'
    token: a personal
    GPU install whose install.json says "personal_kbox": "shared", or "own" as installers before
    2026-10-29 wrote it (personal_kbox_choice)."""
    return not cfg.get("cpu_only") and runs_personal(cfg) and cfg.get("personal_kbox") in ("shared", "own")


def guests_gpu(cfg: dict, up: "bool | None" = None) -> "str | None":
    """Where a personal GPU install's guests run on the GPU, in one sentence: the install's own
    KernelBox (and whether it answers the persons' token, ``up``, when known), or GUESTS_OFF_GPU.
    None for a shared or cpu-only install."""
    if cfg.get("cpu_only") or not runs_personal(cfg):
        return None
    if shared_personal_kbox(cfg):
        return ("guests' GPU work goes to the install's own KernelBox on "
                f"127.0.0.1:{cfg.get('kbox_port', KBOX_PORT)}, which keeps no runs (storeless), as "
                "clients of the persons' token"
                + {True: ", which it answers", None: "",
                   False: f", which it does not answer (its log: {Path(cfg.get('home') or home_dir(None))}"
                          "/logs/kbox.log)"}[up]
                + "; the owner's runs and the guests' take turns in its one GPU queue")
    return GUESTS_OFF_GPU


def person_token(tokens: Path, own: Path) -> str:
    """The persons' token (PERSON_TOKEN) of the persons' token file ``tokens``, checked: tier person in
    any spelling KernelBox accepts, with sub-clients, because each person's calls go as a client of
    their own, and none of the other tokens there or in this install's own KernelBox tokens file
    ``own``, which reach other users' jobs. An unreadable ``own`` refuses, because then that cannot be
    checked. Never printed."""
    try:
        agents = json.loads(Path(tokens).read_text())["agents"]
        entry = agents[PERSON_TOKEN]
        token = entry["token"]
    except (OSError, ValueError, KeyError, TypeError):
        raise Refused(f"{tokens} has no readable {PERSON_TOKEN} token") from None
    try:
        own_agents = json.loads(Path(own).read_text())["agents"]
        own_agents.items()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise Refused(f"this install's own KernelBox tokens file {own} is unreadable, so the persons' "
                      "token cannot be checked against it") from None
    if not isinstance(token, str) or not token.strip():
        raise Refused(f"the {PERSON_TOKEN} token in {tokens} is empty")
    if entry.get("subclients") is not True:
        raise Refused(f"the {PERSON_TOKEN} token in {tokens} does not allow sub-clients, which each "
                      "person's calls need")
    # KernelBox reads a tier without regard to case or spaces (kernelbox/mcp/auth.py:_normalize_tier)
    if str(entry.get("tier") or "").strip().lower() != "person":
        raise Refused(f"the {PERSON_TOKEN} token in {tokens} is not tier person, so it could reach "
                      "what the persons must not")
    others = {str(e.get("token", "") if isinstance(e, dict) else e).strip()
              for name, e in agents.items() if name != PERSON_TOKEN}
    others |= {str(e.get("token", "") if isinstance(e, dict) else e).strip() for e in own_agents.values()}
    if token.strip() in others:
        raise Refused(f"the {PERSON_TOKEN} token in {tokens} equals another of this install's KernelBox "
                      "tokens, which reach other users' jobs")
    return token.strip()


# install.json's key for the guests' KernelBox (personal_kbox_choice)
PERSONAL_KBOX_KEYS = ("personal_kbox",)
# what an older install.json may also hold, which named an ephemeral KernelBox: read by nothing now,
# and dropped by the next install, whose guests then use the install's own
OLD_PERSONAL_KBOX_KEYS = ("personal_kbox_url", "personal_kbox_token_file")
# install.json's keys for the door's limits on sign-ups, set by hand (the door's door_logins.SIGNUP_LIMITS holds
# the defaults; this file runs before a release is unpacked, so it names them itself)
SIGNUP_LIMIT_KEYS = ("signups_per_address_hour", "signups_per_address_day", "signups_per_minute")
# install.json's keys for the door's own snapshots, set by hand (door_backup.DEFAULTS holds the defaults)
DOOR_SNAPSHOT_KEYS = ("door_snapshot_hours", "door_snapshots_keep")
# install.json's keys for the free-disk floors, set by hand (kernelgod.py holds the defaults, 20 and 5 GiB)
FREE_DISK_KEYS = ("signup_free_gib", "growth_free_gib")
# install.json's keys for how many accounts the door makes, in all and within 24 hours, set by hand (unset: no cap)
PEOPLE_CAP_KEYS = ("max_people", "max_people_per_day")
# install.json's key for whether a public preview offers visitors a temporary account, set by hand (unset: it does;
# frontdoor.py Door._temporary, door_temporary.py)
TEMPORARY_KEYS = ("temporary_accounts",)
# install.json's keys for how many people the door lets work at once and the room's other settings, set by hand
# (frontdoor.py SEATS holds the default seats, 20, and 0 lets everyone in at once; door_room.py ROOM_SETTINGS names
# the others and holds their defaults)
SEATS_KEYS = ("seats", "seat_idle_minutes", "turn_seconds", "seat_limit_minutes", "seats_per_network")
# install.json's key for the folder the Welcome's film is delivered to, set by hand (unset: KG_HOME/film; the
# supervisor's film_folder reads it, studio/cloud/door_film.py checks the folder)
FILM_KEYS = ("welcome_film",)
# install.json's keys for the limits an owner may raise for their own work, set by hand, each a whole number from
# its least, which is the default that holds while the key is unset, to its most (docs/self-hosting.md "Raising your
# own limits"; kernelgod.py:operator_limits hands them to the KernelBox and the owner's serve alone):
#   limit_eval_timeout_s    the most seconds the per-launch timeout of a run or a bench may be
#   limit_run_total_bytes   the bytes all buffers of one run may take together
OPERATOR_LIMITS = {"limit_eval_timeout_s": (60, 120), "limit_run_total_bytes": (2 << 30, 1 << 40)}
# install.json's keys a rollback keeps as the install.json in use has them, rather than as the older release's own
# copy (its .install.json) has them, so going back moves no port but an inner one another program holds now, which goes
# back to the older release's own, and turns off no admission or isolation choice, but
# the part of the preview the older release's retention cannot hold, which it turns off (preview_turned_off,
# _kg_update.keep_current_settings).
# The older release's other keys, such as its arch, retention and KernelBox, are what its code was smoked with.
# "require_person_isolation" is _kg_common.ISOLATION_KEY, which this file cannot import, and
# "person_undated_credentials" is UNDATED_KEY, below.
ROLLBACK_KEEPS = ("port", "serve_port", "viewer_port", "kbox_port", "inner_ports", "require_person_isolation",
                  "people_memory_max",
                  "likely_pooling", "forwarded_for", "page_only", *PERSONAL_KBOX_KEYS, "preview", "preview_builds",
                  "share_links", "own_gpu", "registration", "registration_contact", "invite_opens", "person_invites",
                  *SIGNUP_LIMIT_KEYS, *DOOR_SNAPSHOT_KEYS, *FREE_DISK_KEYS, *PEOPLE_CAP_KEYS, *SEATS_KEYS,
                  *TEMPORARY_KEYS, *FILM_KEYS, *OPERATOR_LIMITS, "person_undated_credentials", "nightly_scrub")


def preview_holds(cfg: dict) -> bool:
    """Whether install.json ``cfg``'s preview, its builds and its share links pass the checks an install makes of
    them (preview_choice and the rest) beside its page-only, retention and registration."""
    try:
        page_only, retention = bool(cfg.get("page_only")), cfg.get("retention") or DEFAULT_RETENTION
        preview = preview_choice(None, cfg, page_only, retention, registration_choice(None, cfg))
        share_links_choice(None, cfg, preview, preview_builds_choice(None, cfg, preview, retention))
    except Refused:
        return False
    return True


# what a rollback turns off, the least first, when the older release's retention cannot hold the preview set now
PREVIEW_STEPS_OFF = ({"share_links": False}, {"preview_builds": False, "share_links": False},
                     {"preview": "off", "preview_builds": False, "share_links": False})


def preview_turned_off(cfg: dict) -> dict:
    """The least of PREVIEW_STEPS_OFF that makes install.json ``cfg``'s preview settings pass (preview_holds): {}
    when they pass as they are, and the preview with its builds and share links off when nothing less does."""
    if preview_holds(cfg):
        return {}
    return next((off for off in PREVIEW_STEPS_OFF if preview_holds(dict(cfg, **off))), PREVIEW_STEPS_OFF[-1])


# The operator's switch for the install's KernelBox to take a person's credential without a date, as a front older
# than dated credentials makes it (studio/kernelbox/MCP_AUTH.md, "A person's own credential"), read as KernelBox reads
# it: exactly "1" is on. install.sh records it in install.json, which the supervisor hands KernelBox alone
# (_kg_supervisor.py:kbox_env), so a systemd user service and a background process start KernelBox alike, whatever
# environment each one starts in. install() reads it by its literal name, so the environment registry's scan finds the
# read (core/rsi_core/env.tsv).
UNDATED_ENV = "KBOX_MCP_PERSON_UNDATED_CREDENTIALS"
UNDATED_KEY = "person_undated_credentials"


def undated_choice(raw: str, old: dict) -> "tuple[dict, list]":
    """install.json's undated switch from ``raw``, the installing shell's value of UNDATED_ENV ("" when unset) ->
    ({UNDATED_KEY: True} or {}, the lines to say): on for exactly "1", off for "0", the earlier install's choice when it
    is unset or empty, and off for any other value, which KernelBox reads as off, with a line that says so."""
    if raw == "":
        return ({UNDATED_KEY: True} if old.get(UNDATED_KEY) is True else {}), []
    if raw == "1":
        return {UNDATED_KEY: True}, []
    if raw == "0":
        return {}, []
    return {}, [f"{UNDATED_ENV}={raw!r} is not 1, so the switch is off, as KernelBox reads every value but 1"]


def personal_kbox_choice(a, old: dict, cpu_only: bool, personal: bool) -> dict:
    """install.json's key for the guests' KernelBox on this run: ``"personal_kbox": "off"`` for none
    (--no-personal-kbox-url), else ``"personal_kbox": "shared"`` on a ``personal`` GPU install, whose
    guests then use the install's own KernelBox. A rerun keeps the choice, an older install's "own"
    becomes "shared", and --own-personal-kbox goes back to the default."""
    if a.no_personal_kbox_url and a.own_personal_kbox:
        raise Refused("--no-personal-kbox-url and --own-personal-kbox contradict each other: send one")
    if cpu_only and a.own_personal_kbox:
        raise Refused("--own-personal-kbox sends guests' GPU work to a KernelBox, and a --cpu-only "
                      "install runs none")
    if a.no_personal_kbox_url:
        return {"personal_kbox": "off"}
    if not a.own_personal_kbox and old.get("personal_kbox") == "off":
        return {"personal_kbox": "off"}
    return {"personal_kbox": "shared"} if personal and not cpu_only else {}


def personal_workspaces_present(home: Path) -> bool:
    """Whether a policy change would leave personal data or pending erasure behind.

    This restates the serve's rule, lineinfo_split/serve/people.py:personal_data_present, because
    this file runs standalone from install.sh. Change both together, and
    studio/cloud/tests/test_personal_policy_cleanup.py checks that they give the same answers.
    """
    directory = home / "data/kscope/people"
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return False
    for name in names:
        path = os.path.join(directory, name)
        try:
            st = os.lstat(path)
            if name in ('.trash', '.remote-sessions') and stat.S_ISDIR(st.st_mode) and not os.listdir(path):
                continue
            if re.fullmatch(r'\.lifetime-[0-9a-f]{24}\.lock', name) and stat.S_ISREG(st.st_mode) and not st.st_size:
                continue
            if name == '.removed' and stat.S_ISDIR(st.st_mode):
                continue    # the serve's removal notes say only why a workspace went
            if name == '.front-tally.json' and stat.S_ISREG(st.st_mode):
                continue    # the front's counts and times, no person's (people.py:TALLY_FILE)
            if name == '.person-budget.json' and stat.S_ISREG(st.st_mode):
                continue    # keys and an hour's times, which the serve removes as it starts outside personal
                            # retention (people.py:check_people_policy)
            if name == '.person-usage.json' and stat.S_ISREG(st.st_mode):
                continue    # keys and the totals of their use, which that start removes too (person_usage.py)
            if re.fullmatch(r'\.activity-\d{4}-\d{2}-\d{2}\.jsonl|\.activity-now\.json'
                            r'|\.\.activity-now\.json\.[0-9a-f]{12}\.tmp', name) and stat.S_ISREG(st.st_mode):
                continue    # the owner's activity log, a day of operations, the ones under way or a cut write of them,
                            # naming nobody (activity_log.py:OWN_FILE_RE)
            if name in ('.clock-floor', '.front.lock') and stat.S_ISREG(st.st_mode) and not st.st_size:
                continue    # the front's clock floor and its hold on the directory, no person's (people.py:CLOCKS_FILE,
                            # FRONT_LOCK)
            if re.fullmatch(r'\.clock-floor-[A-Za-z0-9_-]{1,64}', name) and stat.S_ISREG(st.st_mode) and not st.st_size:
                continue    # a person's own clock floor, a time and no bytes of theirs (people.py:PERSON_FLOOR)
            if name == '.kbox-client-key' and stat.S_ISREG(st.st_mode):
                continue    # the front's key for people's KernelBox client ids, no person's bytes
            if name == '.starting' and stat.S_ISDIR(st.st_mode):
                continue    # the release's build of the starting kernels, no person's bytes (people.py:STARTING_DIR)
        except FileNotFoundError:
            pass  # Only a home being parked into .trash vanishes mid-scan, so count it as present.
        return True
    return False


def check_personal_retention(home: Path, retention: str) -> None:
    if retention != "personal" and personal_workspaces_present(home):
        raise Refused("personal_workspaces_present: keep retention personal until the owner removes "
                      "the personal workspaces; shared retention would stop their expiry")


LANDLOCK_PROBE = "repo/studio/kernelscope/src/lineinfo_split/serve/landlock_probe.py"


def check_landlock(rel: Path, retention: str) -> None:
    """A personal front refuses to start below its Landlock floor (serve/people.py:check_people_policy),
    so an install or update to such a release refuses before it switches. The new release's own probe
    answers on this host, with that release's floor. A release without the probe has no floor."""
    probe = rel / LANDLOCK_PROBE
    if retention != "personal" or not probe.is_file():
        return
    p = subprocess.run([sys.executable, "-I", str(probe)], capture_output=True, text=True, timeout=60)
    if p.returncode == 0:
        return
    last = (p.stdout.strip().splitlines() or [""])[-1]
    why = last.partition("refuses, ")[2]
    if p.returncode != 1 or not why.startswith("personal_"):      # a named refusal, such as the arch's
        why = (f"personal_landlock_unavailable: the Landlock probe of {rel.name[:12]} exited "
               f"{p.returncode} without a verdict: {(p.stderr.strip() or last)[-300:]}")
    raise Refused(f"{why}. Nothing was switched, because {rel.name[:12]}'s personal serve would not start "
                  f"here; {SHARED_WAY_OUT}")


VIEW_PROBE = "repo/studio/kernelscope/src/lineinfo_split/serve/person_view.py"
# The front's own probe of the view, loaded by its path as the front loads it (person_view._PROBE): it needs nothing
# of the package, and it makes its interpreter copy beside the release's interpreter, where the profile looks.
VIEW_PROBE_CODE = ("import importlib.util, sys; found = importlib.util.spec_from_file_location('person_view', "
                   "sys.argv[1]); view = importlib.util.module_from_spec(found); found.loader.exec_module(view); "
                   "print(view.probe() or 'on')")
# the oldest systemd whose units take DelegateSubgroup=, which gives the serve the cgroup it divides among people
# (_kg_service.unit_text)
DELEGATE_SYSTEMD = 254
APPARMOR_PROFILE = "/etc/apparmor.d/cudaexplorer-serve"


def view_gap(rel: Path) -> "str | None":
    """Why people's serves of the new release ``rel`` would get no view of the filesystem of their own on this box,
    or None. The release's own probe answers (person_view.probe), run by the release's interpreter. A release without
    the probe answers None."""
    probe = rel / VIEW_PROBE
    if not probe.is_file():
        return None
    try:
        p = subprocess.run([str(rel / "venv/bin/python"), "-I", "-c", VIEW_PROBE_CODE, str(probe)],
                           capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"the view's probe did not run: {exc}"
    said = p.stdout.strip()
    if p.returncode == 0 and said == "on":
        return None
    return said or f"the view's probe exited {p.returncode}: {p.stderr.strip()[-300:]}"


def systemd_user() -> bool:
    """A systemd user manager runs and reads its units from our HOME (a manager whose HOME
    differs would never see the unit written here)."""
    if not shutil.which("systemctl"):
        return False
    r = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, text=True, timeout=30)
    if r.returncode:
        return False
    env = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return Path(env.get("HOME") or "/nonexistent") == Path.home()


def cgroup_gap() -> "str | None":
    """Why the studio would get no cgroup of its own to divide among people's serves on this box, or None, with the
    step that gives it. The cgroup comes from the systemd user service, which `cudaexplorer start` uses wherever a user
    manager answers for this account and this HOME (systemd_user), whether or not this run starts the service, on
    systemd DELEGATE_SYSTEMD or later."""
    uid = os.getuid()
    try:
        if os.environ.get("KG_NO_SYSTEMD") == "1":
            return "KG_NO_SYSTEMD=1 starts the studio without systemd, which gives it no cgroup; unset it"
        if not shutil.which("systemctl"):
            return f"this box has no systemctl, and only a systemd {DELEGATE_SYSTEMD} or later service gives a cgroup"
        r = subprocess.run(["systemctl", "--version"], capture_output=True, text=True, timeout=30)
        found = re.match(r"systemd (\d+)", r.stdout)
        if found and int(found[1]) < DELEGATE_SYSTEMD:
            return (f"systemd here is {found[1]}, and a service gives the studio its cgroup to divide only from "
                    f"systemd {DELEGATE_SYSTEMD}, so the box needs a newer system")
        if not systemd_user():
            return ("no systemd user manager answers for this account and this HOME, so the studio would start "
                    f"without systemd and with no cgroup; as root, `loginctl enable-linger {uid}` keeps one running, "
                    f"and a shell from sudo needs -H and XDG_RUNTIME_DIR=/run/user/{uid} to reach it")
    except (OSError, subprocess.SubprocessError) as exc:
        return f"the check for systemd did not run ({exc})"
    return None


def say_isolation_gaps(rel: Path, home: Path) -> None:
    """On an install that requires person isolation, say before it finishes what this box lacks for it, the step
    that gives it, and the way to run without it, so the owner learns it before a person is refused."""
    view, cgroup = view_gap(rel), cgroup_gap()
    if view is not None:
        say(f"WARNING: person isolation is required, and {view}. As root, save this as {APPARMOR_PROFILE} and load "
            f"it with `apparmor_parser -r {APPARMOR_PROFILE}` (docs/self-hosting.md, \"Person isolation\"):\n"
            "  abi <abi/4.0>,\n  include <tunables/global>\n"
            f"  profile cudaexplorer-serve {home.resolve()}/releases/*/venv/bin/kscope-warm-python.* "
            "flags=(unconfined) {\n    userns,\n  }\n"
            "A second install on this box needs a profile of its own, in a file of another name and with that name "
            "after `profile`, because loading one of the same name replaces the first")
    if cgroup is not None:
        say(f"WARNING: person isolation is required, and {cgroup}")
    if view is not None or cgroup is not None:
        say("WARNING: until then no person's serve starts, and a preview's visitors build nothing; "
            "`cudaexplorer people --isolation off` lets them start without it from the studio's next start")


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def protected_snapshot(path: Path) -> bool:
    """A snapshot no prune removes: a layout switch's pair, an older pair kept under a .before- name,
    or a published pair with no receipt. Every snapshot this code or main's publishes has its
    receipt before its pair moves in, so only an interrupted publication by older code of this
    branch leaves the last, with nothing to say whose work it holds, or an interrupted
    remove_kept_snapshot, which the same `cudaexplorer snapshots --remove` finishes. A hidden name is
    a stage."""
    try:
        receipt = json.loads((path / "SNAPSHOT.json").read_text())
        return receipt.get("layout_switch") is True or receipt.get("preserved") is True
    except FileNotFoundError:
        return (path / "kscope").is_dir() and not path.name.startswith(".")


def publish_snapshot(home: Path, release: str, pair: Path, receipt: dict) -> Path:
    """Put the stopped data/work pair ``pair`` at KG_HOME/snapshots/<release>/kscope. This is the
    one way a snapshot is published. The receipt goes in first and the pair moves in by one
    rename, so a published pair always has its receipt, and an interrupted call is repeated from
    ``pair``, which is still where it was. An older pair under that name is kept as
    <release>.before-<hex> when it is protected, and replaced otherwise. Returns the snapshot."""
    dst = private_dir(home / "snapshots") / release
    if (dst / "kscope").exists():
        if protected_snapshot(dst):
            preserve_snapshot(dst)
        else:
            shutil.rmtree(dst)
    write_private(dst / "SNAPSHOT.json", json.dumps(receipt) + "\n")
    for directory in (dst, dst.parent, home):        # the new names reach the disk before the pair moves
        sync_directory(directory)
    os.replace(pair, dst / "kscope")
    sync_directory(dst)
    sync_directory(pair.parent)
    return dst




def preserve_snapshot(path: Path) -> None:
    """Free the release's snapshot name while retaining its previous pair and receipt. A pair that an
    interrupted publication by older code left without a receipt gets one now."""
    if path.is_symlink() or not path.is_dir():
        raise Refused(f"{path} is not a snapshot directory")
    receipt = path / "SNAPSHOT.json"
    try:
        metadata = json.loads(receipt.read_text())
    except FileNotFoundError:
        metadata = {"release": path.name, "at": time.time()}
    metadata['preserved'] = True
    write_private(receipt, json.dumps(metadata) + '\n')
    sync_directory(path)
    os.replace(path, path.with_name(path.name + '.before-' + secrets.token_hex(8)))
    sync_directory(path.parent)


def drop_snapshot(home: Path, release: str) -> None:
    """Remove the snapshot of ``release``, unless it is protected (protected_snapshot): it no longer matches the
    store, so no rollback may put it back."""
    path = home / "snapshots" / release
    if path.is_dir() and not path.is_symlink() and not protected_snapshot(path):
        shutil.rmtree(path)


def prune_snapshots(home: Path, keep: str = "") -> None:
    """Remove every snapshot but ``keep``'s and the protected ones. An update calls it only once its new release
    has come up, with ``keep`` the release it left, the one `cudaexplorer rollback` goes back to."""
    snapshots = home / "snapshots"
    if not snapshots.is_dir():
        return
    for path in snapshots.iterdir():
        if path.name != keep and not protected_snapshot(path):
            shutil.rmtree(path)
    if not any(snapshots.iterdir()):
        snapshots.rmdir()


def rollback_journal_readable(path: Path) -> bool:
    """Whether kernelgod.py's rollback_done and finish_rollback can read the rollback journal at
    ``path``: the two releases, whether it restores a pair, and that pair's and the aside's paths."""
    try:
        job = json.loads(path.read_text())
        return (all(isinstance(job[k], str) and RELEASE_RE.fullmatch(job[k]) for k in ("from", "to"))
                and isinstance(job["restore"], bool)
                and all(isinstance(job[k], str) for k in ("snap", "aside")))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def check_no_open_journal(home: Path) -> None:
    """An unfinished rollback (kernelgod.py:finish_rollback) needs the pairs where they are, so this install
    changes nothing while its journal is there."""
    rollback = home / "run/rollback.json"
    if not (rollback.exists() or rollback.is_symlink()):
        return
    if not rollback_journal_readable(rollback):
        raise Refused(f"{rollback} is the journal of a rollback that cannot be read, so nothing was "
                      "switched. Look at it and move it aside by hand, then run this one")
    raise Refused(f"{rollback} is the journal of a rollback that may not have finished, so nothing was "
                  "switched. Run `cudaexplorer start`, which removes it once the rollback is done and "
                  "otherwise says what to do, then run this one")


def check_store_layout(home: Path, rel: Path) -> None:
    """The store must already be in ``rel``'s storage layout, because this installer no longer
    carries a store between layouts. Only a store that holds nothing yet (fresh) has none."""
    store = home / "data/kscope"
    have, want = pair_layout(store), release_layout(rel)
    if have is None and not fresh(store):
        raise Refused(f"the store in {store} holds files but neither a layout stamp (data/{LAYOUT_FILE}) "
                      "nor a graph store (data/store/graph.sqlite), so its storage layout is unknown and "
                      "nothing was switched. Look at the store by hand, then run this one")
    if have is not None and have != want:
        raise Refused(f"{rel.name[:12]} reads the {want} storage layout, but the store in {store} is in "
                      f"the {have} layout, and this installer no longer switches a store between "
                      "layouts, so nothing was switched")


def tree_bytes(p: Path) -> int:
    n = 0
    for d, _ds, fs in os.walk(p):
        for f in fs:
            try:
                n += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return n


def copy_tree(src: Path, dst: Path, exclude=()) -> None:
    """``src`` to a new ``dst`` with `cp -a --reflink=auto`: a reflink copy, which costs no
    space, where the filesystem has them. ``exclude`` names paths under ``src`` that stay out,
    such as "people" or "work/.calllog"."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if exclude:
        dst.mkdir()
        for child in src.iterdir():
            if child.name in exclude:
                continue
            deeper = {e.split("/", 1)[1] for e in exclude if e.startswith(child.name + "/")}
            # a link is copied as a link (cp -a), never followed into what it points at
            copy_tree(child, dst / child.name, deeper if child.is_dir() and not child.is_symlink() else ())
        return
    r = subprocess.run(["cp", "-a", "--reflink=auto", str(src), str(dst)], capture_output=True, text=True)
    if r.returncode:
        shutil.rmtree(dst, ignore_errors=True)
        raise Refused(f"copying {src} to {dst} failed: {r.stderr.strip()[-500:]}")


def retained_store_bytes(store: Path) -> int:
    """Bytes eligible for a long-lived rollback snapshot or smoke copy, excluding personal work."""
    if not store.is_dir():
        return 0
    return sum(tree_bytes(child) if child.is_dir() else child.lstat().st_size
               for child in store.iterdir() if child.name != "people")


def snapshot_room(home: Path) -> "tuple[int, str | None]":
    """(the bytes a snapshot of the store would hold now, why none is taken, or None when one is). This function and
    STORE_COPY_MAX are the whole rule: snapshot_store takes a snapshot by it, --require-snapshot refuses an install by
    it, and --check-snapshot asks it, so a change here changes every install that must keep one."""
    store = home / "data/kscope"
    if not store.is_dir() or fresh(store):
        return 0, "it holds nothing yet"
    size = retained_store_bytes(store)
    if size > STORE_COPY_MAX:
        return size, (f"it is {size / 1e9:.2f} GB, more than the {STORE_COPY_MAX / 1e9:g} GB a snapshot may hold "
                      "(installer.py STORE_COPY_MAX)")
    return size, None


def need_snapshot(why: "str | None") -> None:
    """--require-snapshot: refuse an install that could keep no snapshot of the store, ``why`` being snapshot_room's."""
    if why:
        raise NoSnapshot(f"no snapshot of the store can be kept: {why}, and this install must keep one "
                         "(--require-snapshot), so nothing was switched")


def snapshot_store(home: Path, old_release: str, required: bool = False,
                   room: "tuple[int, str | None] | None" = None) -> str:
    """One snapshot of the store as the release ``old_release`` left it, at
    KG_HOME/snapshots/<old_release>/kscope, so a rollback to it can put the store back.

    The caller stops every writer of the store first (the installer's stop, or a hot update's): the copy takes the
    SQLite files and the artifact folders one after another, so only a store nothing writes meanwhile gives a
    snapshot whose parts agree. A serve that is only drained still answers requests, and a read may write.

    It replaces only the older snapshot of ``old_release``, which no longer matches the store. The snapshots of
    other releases stay until the caller has seen the new release come up and calls prune_snapshots, because a
    release that does not come up is put back with its own previous release, whose snapshot a rollback still needs.
    A store that gets none (too big, or empty) loses the older snapshot of ``old_release`` too, and with
    ``required`` it is refused before anything changes. ``room`` is snapshot_room's answer when the caller has
    already read it with every writer stopped (a hot update reads it again after its stop), so the copy and its
    receipt follow that reading instead of measuring the store a third time. A copy that fails raises Refused, so the caller switches nothing. Returns a
    line saying what it did."""
    if not RELEASE_RE.fullmatch(old_release):
        raise Refused(f"the current release {old_release!r} is not a release name: no snapshot")
    store = home / "data/kscope"
    size, why = room if room is not None else snapshot_room(home)
    if why:
        if required:
            need_snapshot(why)
        drop_snapshot(home, old_release)
        return f"no snapshot of the store: {why}" + (", so a rollback keeps the store as it is" if size else "")
    snaps = private_dir(home / "snapshots")
    tmp = snaps / f".{old_release}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    # A rollback snapshot may outlive every personal TTL. Keep the shared root only; rollback
    # moves the live people directory across instead of making any second copy of it. The call log
    # names people by id, and its records live a bounded time only (studio/cloud/docs/PERSON_DATA.md),
    # so no snapshot carries it.
    try:
        copy_tree(store, tmp, exclude={"people", "work/.calllog"})
    except Refused:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    dst = publish_snapshot(home, old_release, tmp, {"release": old_release, "at": time.time(),
                                                    "bytes": size})
    return f"kept a snapshot of the store ({size / 1e6:.0f} MB, {time.time() - t0:.1f} s) in {dst}"


# --- the launcher, the switch and uninstall --------------------------------------------------

def launcher_path() -> Path:
    return Path.home() / ".local/bin/cudaexplorer"


def launcher_home(p: Path) -> "str | None":
    """The KG_HOME a cudaexplorer launcher at ``p`` runs, or None when ``p`` is not one."""
    try:
        for line in p.read_text(errors="replace").splitlines()[:3]:
            if line.startswith(LAUNCHER_TAG):
                return line[len(LAUNCHER_TAG):]
    except OSError:
        pass
    return None


def check_launcher(p: Path, home: Path) -> None:
    if p.exists() or p.is_symlink():
        other = launcher_home(p)
        if other is None:
            raise Refused(f"{p} exists and is not a cudaexplorer launcher: move it away, then run this again")
        if other != str(home):
            raise Refused(f"{p} runs the CUDA Explorer install in {other}: uninstall that one first, "
                          f"or install there")


def install_launcher(home: Path, b: Path) -> Path:
    """~/.local/bin/cudaexplorer, which runs the current release's CLI."""
    b.parent.mkdir(parents=True, exist_ok=True)
    tmp = b.with_name(f".{b.name}.{os.getpid()}.tmp")
    tmp.write_text("#!/bin/sh\n"
                   f"{LAUNCHER_TAG}{home}\n"
                   f'if [ -z "${{KG_HOME:-}}" ]; then KG_HOME={shlex.quote(str(home))}; fi; export KG_HOME\n'
                   'exec "$KG_HOME/current/venv/bin/python" "$KG_HOME/current/repo/studio/cloud/selfhost/kernelgod.py" "$@"\n')
    tmp.chmod(0o755)
    os.replace(tmp, b)
    return b


def relink(link: Path, target: str) -> None:
    tmp = link.with_name(f".{link.name}.new")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, link)


def switch_current(home: Path, rel: Path) -> "str | None":
    """Point KG_HOME/current at ``rel``, and KG_HOME/previous at the release it pointed at
    before (when that differs). Returns the previous release's name."""
    cur = home / "current"
    old = os.readlink(cur) if cur.is_symlink() else None
    if old is not None and Path(old).name != rel.name:
        relink(home / "previous", old)
    relink(cur, str(rel.relative_to(home)))
    return Path(old).name if old is not None and Path(old).name != rel.name else None


# The prune of old release folders. Nothing else removes them, and since each release builds its own
# header precompile set (build_release_pch), a hot release keeps about 84 MiB of its own.
#: release folders a prune keeps, the newest by their record, besides the ones releases_kept names
KEEP_RELEASES = 3
#: folders one prune removes at most, oldest first, so a box that kept hundreds sheds them over several updates
PRUNE_AT_MOST = 20
#: seconds one prune may spend removing; a folder it did not finish stays renamed, and the next prune ends it
PRUNE_BUDGET_S = 120.0
#: the suffix of a folder a prune is removing, which no longer has a release's name
PRUNING = ".pruning"


def releases_kept(home: Path, running: tuple = ()) -> dict:
    """{release name: why no prune removes it}: current, previous (the rollback target), the ``running`` ones (the
    release the supervisor started from and the one its children run, which differ after a reload, and which
    `update --no-restart` leaves behind current and previous), the two a rollback journal names, and each one a
    snapshot pair under KG_HOME/snapshots is kept for. Each name keeps the folder it resolves to as well, so a link
    inside releases/, which no prune removes, protects its target too. Raises ValueError for a rollback journal
    that kernelgod.py's rollback could not finish (rollback_journal_readable), because it may name any release."""
    releases, kept = home / "releases", {}

    def keep(name: str, why: str) -> None:
        for n in (name, Path(os.path.realpath(releases / name)).name):
            kept.setdefault(n, why)

    for link in ("current", "previous"):
        if (home / link).is_symlink():
            keep(Path(os.path.realpath(home / link)).name, link)
    for name in running:
        keep(name, "the running studio uses it")
    journal = home / "run/rollback.json"
    if journal.exists() or journal.is_symlink():
        if not rollback_journal_readable(journal):
            raise ValueError(f"{journal} cannot be read")
        job = json.loads(journal.read_text())
        for key in ("to", "from"):
            keep(job[key], "a rollback journal names it")
    snapshots = home / "snapshots"
    for path in sorted(snapshots.iterdir()) if snapshots.is_dir() else ():
        m = RELEASE_RE.match(path.name)
        if m:
            keep(m.group(0), "a snapshot pair is kept for it")
    return kept


def prepared_from_current(home: Path) -> "str | None":
    """The name of a release in KG_HOME/releases whose PREPARED_MARK, written in the last PREPARED_WAIT_S, says it
    was built from current: one that `cudaexplorer update --bake-only` built and baked for the next update, which keeps
    it once it has found both trees unchanged (hotupdate.py:still_prepared). None when there is none, or no current."""
    releases, cur = home / "releases", home / "current"
    if not cur.is_symlink() or not releases.is_dir():
        return None
    now = Path(os.path.realpath(cur)).name
    for path in sorted(releases.iterdir()):
        if path.is_symlink() or path.name == now or not RELEASE_RE.fullmatch(path.name):
            continue
        mark = path / PREPARED_MARK
        try:
            was = json.loads(mark.read_text())
            age = time.time() - mark.stat().st_mtime
        except (OSError, ValueError):
            continue
        # a mark more than a minute in the future (a clock set back) holds nothing, so no mark holds a prune for
        # longer than PREPARED_WAIT_S of the clock as it now reads
        if isinstance(was, dict) and was.get("from") == now and -60 < age < PREPARED_WAIT_S:
            return path.name
    return None


def releases_to_prune(home: Path, running: "tuple | None" = (),
                      switching_to: "str | None" = None) -> "tuple[list, dict, str]":
    """(the folders the next prune removes, oldest first; {name: why it stays} for each other folder in
    KG_HOME/releases; why nothing at all goes, or ""). A folder a prune left renamed (<release>.pruning) goes
    first. A release goes only when its folder is a real directory directly in KG_HOME/releases with a release's
    name and a .complete record (an install or an update builds into its folder before it writes that record),
    releases_kept keeps none of it, and KEEP_RELEASES newer ones stay. At most PRUNE_AT_MOST go. Nothing goes
    while an unreadable rollback journal is left, because it may still need any release, nor when ``running`` is None, which says the supervisor's record does not name the release
    its children run, nor while prepared_from_current names a release that waits for its update.
    ``switching_to`` names the release an update prunes for just before it switches to it (kernelgod.py's
    _prune_before_start): it stays, and when it is not current already no prepared mark holds that prune."""
    releases = home / "releases"
    if releases.is_symlink() or not releases.is_dir():
        return [], {}, f"{releases} is not a folder of its own"
    if running is None:
        return [], {}, "the running supervisor does not record which releases its children run, until it restarts"
    # releases share files by hard link, so any removal changes the ctime of files a prepared release shares with
    # current, and the update that would keep it finds its tree changed and builds and bakes again. The
    # wait ends at the next switch, when current moves on and that update prunes, or PREPARED_WAIT_S after the mark
    # was written, so a mark that a failed update or a rollback left holds no prune for long.
    # An update's own prune, just before it switches, waits for no mark: it has kept its release already, and its
    # switch leaves every other mark from current naming a release that is no longer current. One that "switches"
    # to current (an update cut short after its switch) moves nothing, so the marks still hold it.
    switches = switching_to not in (None, Path(os.path.realpath(home / "current")).name)
    waiting = None if switches else prepared_from_current(home)
    if waiting is not None:
        return [], {}, (f"{waiting} was prepared from current for the next update, which prunes before it switches:"
                        " a removal now would make that update build and bake it again (the wait ends"
                        f" {PREPARED_WAIT_S // 60} minutes after it was prepared)")
    try:
        kept = releases_kept(home, running)
    except ValueError as e:
        return [], {}, str(e)
    if switching_to:
        kept.setdefault(switching_to, "the update under way switches to it")
    left, done, stay = [], [], {}
    for path in sorted(releases.iterdir()):
        name = path.name
        if path.is_symlink() or not path.is_dir():
            continue
        if name.endswith(PRUNING) and RELEASE_RE.fullmatch(name[:-len(PRUNING)]):
            left.append(path)
        elif not RELEASE_RE.fullmatch(name):
            stay[name] = "not a release's name"
        elif name in kept:
            stay[name] = kept[name]
        elif not (path / ".complete").is_file():
            stay[name] = "it has no .complete record: a build that did not finish, or one under way"
        else:
            done.append(path)
    done.sort(key=lambda path: (path / ".complete").stat().st_mtime)
    old = done[:max(0, len(done) - KEEP_RELEASES)]
    for path in done[len(old):]:
        stay[path.name] = f"one of the {KEEP_RELEASES} newest others"
    go = left + old
    for path in go[PRUNE_AT_MOST:]:
        stay[path.name] = f"past this prune's {PRUNE_AT_MOST}: a later one removes it"
    return go[:PRUNE_AT_MOST], stay, ""


def writable_guest_sched(release: Path) -> None:
    """Make release ``release``'s guests' scheduler folder (GUEST_SCHED) writable again, which its bake leaves
    read-only, so that the release can be removed, since nothing in a read-only folder can be. A release without one
    is left as it is, and a failure is quiet: the removal then says what it could not remove."""
    folder = release / GUEST_SCHED
    try:
        if folder.is_dir() and not folder.is_symlink():
            folder.chmod(0o755)
    except OSError:
        pass


def prune_releases(home: Path, running: "tuple | None" = (), switching_to: "str | None" = None) -> str:
    """Remove the folders releases_to_prune names: each is renamed out of the releases' names first, then removed
    by `rm` within PRUNE_BUDGET_S, after which the rest wait for the next prune. The rm runs at idle IO priority,
    which only some IO schedulers honour and none applies to the filesystem's own journal writes, so what bounds
    a prune is PRUNE_AT_MOST folders and PRUNE_BUDGET_S. A folder rm cannot remove stays renamed, and the prune
    goes on to the next one.
    Returns one line for the summary, "" when there was nothing to remove. It never raises, because a release
    left on disk costs only space. A removed release can no longer be rolled back to."""
    try:
        go, _stay, why = releases_to_prune(home, running, switching_to)
    except OSError as e:
        return f"no old release was removed ({e})"
    if not go:
        return f"no old release was removed: {why}" if why else ""
    idle = ["ionice", "-c", "3", "-t"] if shutil.which("ionice") else []   # -t: rm runs even where idle is refused
    end, removed, failed = time.monotonic() + PRUNE_BUDGET_S, 0, []
    for path in go:
        if time.monotonic() >= end:
            break
        doomed = path if path.name.endswith(PRUNING) else path.with_name(path.name + PRUNING)
        try:
            if doomed != path:
                os.rename(path, doomed)
        except OSError:
            failed.append(path.name)                 # it keeps its own name, and a later prune tries it again
            continue
        writable_guest_sched(doomed)
        try:
            subprocess.run([*idle, "rm", "-rf", "--one-file-system", "--", str(doomed)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=max(1.0, end - time.monotonic()), check=True)
        except subprocess.TimeoutExpired:
            break
        except (OSError, subprocess.SubprocessError):
            failed.append(doomed.name)
            continue
        removed += 1
    left = len(go) - removed - len(failed)
    return (f"{removed} old release folder(s) removed"
            + (f", {len(failed)} could not be removed (the first is {failed[0]})" if failed else "")
            + (f", {left} left for the next update" if left else ""))




def take_update_lock(home: Path) -> "int | None":
    """KG_HOME/run/update.lock, taken without waiting, as an fd its caller closes, or None while another holds it.
    An install (hold_update_lock), an update and a prune of old releases (kernelgod.py:update_lock) each hold it:
    two at once would build into one directory, switch `current` under each other, or remove a release one of
    them reuses (build_release) before it switches to it."""
    import fcntl
    fd = os.open(private_dir(home / "run") / "update.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def hold_update_lock(home: Path) -> int:
    """take_update_lock for this install, which refuses while an update or a prune holds the lock."""
    fd = take_update_lock(home)
    if fd is None:
        raise Refused(f"an update or a prune of old releases holds {home / 'run/update.lock'}, so nothing was "
                      "installed: run this again once it ends")
    return fd


def unit_file() -> Path:
    return Path.home() / ".config/systemd/user" / UNIT


def unit_is_ours(home: Path) -> bool:
    try:
        # the exact line kernelgod.py:unit_text writes (sd_quote), so /a/b never matches /a/bc
        want = 'Environment="KG_HOME=' + str(home).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'
        return want in unit_file().read_text().splitlines()
    except OSError:
        return False


def remove_tree(path: Path) -> None:
    """Remove the folder ``path`` and everything in it, read-only folders too (the header libraries under
    toolchains/libraries and a baked release's guests' scheduler folder are kept read-only, and nothing in a
    read-only folder can be removed). A link is removed, never followed. A failure is quiet: the caller checks
    what is left (left_behind) and says it."""
    if path.is_symlink() or not path.is_dir():
        with contextlib.suppress(FileNotFoundError, IsADirectoryError):
            path.unlink()
        return
    for top, dirs, _files in os.walk(path):
        for name in [".", *dirs]:
            with contextlib.suppress(OSError):
                d = os.path.join(top, name)
                if not os.path.islink(d):
                    os.chmod(d, stat.S_IMODE(os.lstat(d).st_mode) | stat.S_IRWXU)
    shutil.rmtree(path, ignore_errors=True)


def left_behind(home: Path, parts) -> list:
    """The folders of ``parts`` under ``home`` that a removal left, which it says before it stops."""
    left = [str(home / d) for d in parts if os.path.lexists(home / d)]
    if left:
        say(f"could not remove {', '.join(left)}; the install's marker stays, so once they can be removed, "
            "`sh studio/cloud/selfhost/install.sh --uninstall` (with --purge if you gave it) from a checkout "
            "finishes the removal")
    return left


def remove_install(home: Path, cfg: Path, purge: bool) -> bool:
    """Remove what the install at ``home`` made: the releases, caches, logs, links, the unit and
    the launcher when they are this install's, and with ``purge`` the store, the marker and the
    config files it wrote. Acts only when KG_HOME holds the marker; the service is stopped
    first by the caller. Returns False when there was nothing of ours to remove, or when a folder
    could not be removed, in which case the marker and the secrets stay so that a retry can finish."""
    rec = read_marker(home)
    if rec is None:
        say(f"{home} holds no {MARKER}, so it is not a CUDA Explorer install: nothing was changed")
        return False
    if unit_file().is_file() and unit_is_ours(home):
        if shutil.which("systemctl"):
            subprocess.run(["systemctl", "--user", "disable", UNIT], capture_output=True)
        unit_file().unlink()
        if shutil.which("systemctl"):
            subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
    for d in HOME_PARTS:
        remove_tree(home / d)
    for link in HOME_LINKS:
        (home / link).unlink(missing_ok=True)
    if left_behind(home, HOME_PARTS):
        return False
    if launcher_home(launcher_path()) == str(home):
        launcher_path().unlink()
    if not purge:
        say(f"removed the studio; kept the store ({home / 'data'}) and the secrets ({cfg}): "
            "--purge removes them too")
        return True
    for d in STORE_PARTS:
        remove_tree(home / d)
    if left_behind(home, STORE_PARTS):
        return False
    for f in CONFIG_FILES:
        (cfg / f).unlink(missing_ok=True)
    for d, made in ((cfg / "mcp", True), (cfg, not rec.get("config_existed", True))):
        if made and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    (home / MARKER).unlink()
    if not rec.get("home_existed", True) and not any(home.iterdir()):
        home.rmdir()
    left = [p.name for p in cfg.iterdir()] if cfg.is_dir() else []
    say("removed the studio, its store and its secrets"
        + (f"; kept what the install did not make in {cfg}: {', '.join(sorted(left))}" if left else ""))
    return True


def uninstall(home: Path, cfg: Path, purge: bool) -> int:
    try:
        locked = json.loads((cfg / "install.json").read_text()).get("lock_clocks")
    except (OSError, ValueError, AttributeError):
        locked = None
    if locked:
        # root's unit is the admin's to remove; it keeps fixing the clocks at boot until then
        say(f"this install fixed the GPU clocks through {CLOCKS_UNIT}; to stop that, as root:")
        for line in clocks_removal():
            print(line)
    if read_marker(home) is None:
        if home.exists():
            say(f"{home} holds no {MARKER}, so it is not a CUDA Explorer install: nothing was changed")
            return 1
        say(f"nothing is installed under {home}")
        return 0
    cur = home / "current"
    if (cur / "venv/bin/python").exists() and (cur / "repo/studio/cloud/selfhost/kernelgod.py").is_file():
        # the release's own CLI stops the service, then removes the install
        kernelgod(cur.resolve(), "uninstall", *(["--purge"] if purge else []),
                  env=dict(os.environ, KG_HOME=str(home)), stream=True)
    else:
        # no release was ever switched to, so nothing was started: remove what is there
        return 0 if remove_install(home, cfg, purge) else 1
    return 0


# --- smoke, start, print ---------------------------------------------------------------------

def kernelgod(rel: Path, *args, env=None, check=True, timeout=None,
              stream=False) -> subprocess.CompletedProcess:
    """The release's `cudaexplorer` CLI (its kernelgod.py). ``stream`` shows its lines as they come (a smoke or a
    start can take minutes), and a run past ``timeout`` is stopped with a plain refusal."""
    cmd = [str(rel / "venv/bin/python"), str(rel / "repo/studio/cloud/selfhost/kernelgod.py"), *args]
    what = f"cudaexplorer {args[0]}"
    if not stream:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise Refused(f"{what} did not finish within {timeout} s")
        if check and r.returncode:
            raise Refused(f"{what} failed:\n{(r.stdout + r.stderr)[-3000:]}")
        return r
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    late = threading.Event()

    def overdue():
        late.set()
        p.terminate()          # the exact child this call started; a smoke then stops its servers
        try:
            p.wait(90)
        except subprocess.TimeoutExpired:
            p.kill()
    timer = threading.Timer(timeout, overdue) if timeout else None
    if timer:
        timer.daemon = True
        timer.start()
    lines = []
    try:
        for line in p.stdout:
            print(line.rstrip("\n"), flush=True)
            lines = (lines + [line])[-200:]
        p.wait()
    finally:
        if timer:
            timer.cancel()
    if late.is_set():
        raise Refused(f"{what} did not finish within {timeout} s, so it was stopped "
                      f"(its logs are under {(env or os.environ).get('KG_HOME', 'KG_HOME')}/logs)")
    if check and p.returncode:
        raise Refused(f"{what} failed (exit {p.returncode}); its lines are above")
    return subprocess.CompletedProcess(cmd, p.returncode, "".join(lines), "")


def smoke_takes(rel: Path, option: str) -> bool:
    """Check the release's own CLI because older bundles refuse options they do not know."""
    try:
        cli = (rel / "repo/studio/cloud/selfhost/kernelgod.py").read_text(encoding="utf-8")
    except OSError:
        return False
    return f'"{option}"' in cli or f"'{option}'" in cli


def smoke(rel: Path, env: dict, cpu_only: bool, arch: str, retention: "str | None" = None,
          guests_kbox: "dict | None" = None, page_only: "bool | None" = None,
          undated: "bool | None" = None, preview: "str | None" = None) -> None:
    """Smoke the release on spare ports against a scratch copy of the store. Pass the proposed
    install settings that the release understands so the viewer and KernelBox start as they will after the switch."""
    more = []
    if retention is not None:
        more += ["--retention", retention]
    if preview is not None and smoke_takes(rel, "--preview"):
        more += ["--preview", preview]
    if page_only is not None and smoke_takes(rel, "--no-page-only"):
        more.append("--page-only" if page_only else "--no-page-only")
    if guests_kbox is not None:
        more += ["--personal-kbox", json.dumps(guests_kbox)]
    if undated is not None:
        more += ["--undated-credentials", "on" if undated else "off"]
    kernelgod(rel, "smoke", "--root", str(rel), "--cpu-only" if cpu_only else "--gpu", "--arch", arch,
              *more, env=env, timeout=SMOKE_WAIT_S, stream=True)


def bake_fastload(rel: Path, env: dict, cpu_only: bool, arch: str, guests: "bool | None" = None) -> bool:
    """The release's fast-load bake (`cudaexplorer bake-fastload`, kernelgod.py:bake_fastload), run by the release's
    own CLI, so it bakes with that release's code and child_env: the install's after its smoke and before the old
    release stops, and a hot update's before its switch (kernelgod.py:bake_release), so the new serve's first
    schedules read tables built here. ``guests`` says whether it bakes the guests' scheduler folder too: the install
    names its own choice, which its install.json does not hold yet, and None (a hot update's) leaves it to the
    command, which reads install.json, so that a release from before the flag still bakes. The command says its own
    line, how long the bake took or why it failed. This says the FAILED line only for a command that could not say
    one (it did not run, it failed another way, or it outlived its bound and a margin for its stop). Returns whether
    the bake finished; the install goes on either way."""
    try:
        r = kernelgod(rel, "bake-fastload", "--root", str(rel), "--arch", arch, "--cpu-only" if cpu_only else "--gpu",
                      *(() if guests is None else ("--guests" if guests else "--no-guests",)),
                      env=env, check=False, timeout=FASTLOAD_BAKE_S + 180, stream=True)
        if r.returncode in (0, BAKE_FAILED):
            return r.returncode == 0
        why = f"`cudaexplorer bake-fastload` exited {r.returncode}"
    except (Refused, OSError) as exc:
        why = str(exc).removeprefix("cudaexplorer: ")
    say(f"fast-load bake FAILED (paid at run time instead): {why}")
    return False


def start(rel: Path, env: dict) -> str:
    """Start the service and wait until every readiness check passes; returns how it runs."""
    r = kernelgod(rel, "start", env=env, timeout=START_WAIT_S + 120, stream=True)
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "started"


def stop(rel: Path, env: dict) -> None:
    """Stop the running service for this install's restart. It drains first, so people's work finishes (up to
    kernelgod.py's DRAIN_MAX_S, 60 s, and a last status read), then the supervisor gets 45 s to stop."""
    kernelgod(rel, "stop", "--drain", env=env, timeout=180, stream=True)


def give_notice(current: Path, env: dict, seconds: int) -> None:
    """--notice: every open page counts ``seconds`` down to this install's restart, and the install waits that long
    (docs/self-hosting.md, "Update"). It is given right before the stop, after the build, the smoke and the bake,
    so the restart comes when the count ends. The release that still serves gives it, and the next start ends it
    (cmd_notice). When it cannot be given, no page counts down, so nothing is waited for."""
    try:
        r = kernelgod(current.resolve(), "notice", "--in", str(seconds), env=env, check=False, timeout=60)
        why = "" if r.returncode == 0 else f"`cudaexplorer notice` exited {r.returncode}"
    except (Refused, OSError) as exc:
        why = str(exc).removeprefix("cudaexplorer: ")
    if why:
        say(f"no notice could be given ({why}), so no page was warned of the restart")
        return
    say(f"a {seconds} s notice to every open page, then the restart")
    time.sleep(seconds)


def service_up(current: Path, env: dict) -> "tuple[bool, bool]":
    """(whether the installed service runs and answers as ours, whether the persons' way to the GPU
    answers too), from the running release's cudaexplorer status. Only the persons' KernelBox not
    answering still counts as ours, because a rerun is what repairs its token."""
    if not (current / "repo/studio/cloud/selfhost/kernelgod.py").is_file():
        return False, False
    r = kernelgod(current.resolve(), "status", env=env, check=False, timeout=120)
    if r.returncode == 0:
        return True, True
    try:
        missing = json.loads(r.stdout)["not_answering"]
    except (ValueError, KeyError, TypeError):
        return False, False
    return bool(missing) and all(str(m).startswith(PERSONS_KBOX) for m in missing), False


def sign_in_code(rel: Path, env: dict) -> str:
    """The printed link is for whoever ran the install, the owner, so it signs in the owner even on
    a shared studio, where a plain link would add a new person to the door's registry each run."""
    r = kernelgod(rel, "open", "--owner", "--code-only", "--ttl", "600", env=env, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="install.sh", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup-profiler-locks", action="store_true",
                    help="print optional administrator commands for shared GPU profiler locks, then exit")
    ap.add_argument("--cpu-only", action="store_true", help="no KernelBox, no torch, no driver check")
    ap.add_argument("--gpu", action="store_true", help="turn GPU runs back on after --cpu-only")
    ap.add_argument("--page-only", action="store_true",
                    help="a studio several people share through its door: the serve answers only what "
                         "its page sends (KSCOPE_PUBLIC=1, no MCP endpoint)")
    ap.add_argument("--no-page-only", action="store_true", help="turn --page-only back off")
    ap.add_argument("--forwarded-for", action="store_true",
                    help="the door sits behind a proxy on this box that appends the client's address to "
                         "X-Forwarded-For (Tailscale Funnel, cloudflared, nginx, Caddy), so personal "
                         "retention can link people who share a network, and the seats hold one network "
                         "to its share (seats_per_network)")
    ap.add_argument("--no-forwarded-for", action="store_true", help="turn --forwarded-for back off")
    ap.add_argument("--preview", choices=PREVIEW_MODES,
                    help="who may look around the default kernel without an account: off (the default), public "
                         "(anyone, who may also register without an invite unless --registration invite) or link (a "
                         "browser that opened a valid invite link); `cudaexplorer preview-build` makes the snapshot it "
                         "shows (a rerun keeps it)")
    ap.add_argument("--registration", choices=REGISTRATIONS,
                    help="who may register: open (the default) lets a public preview's visitors register without an "
                         "invite; invite asks everyone for an invite, so a public preview is only a look around, and "
                         "it says registration is not publicly available right now (a rerun keeps it)")
    ap.add_argument("--registration-contact", metavar="TEXT",
                    help="with --registration invite, one line of plain text, at most 200 characters, that a public "
                         "preview shows its visitors on how to ask for an invite; an empty TEXT removes it (a rerun "
                         "keeps it)")
    ap.add_argument("--invite-opens", choices=INVITE_OPENS,
                    help="what an invite link opens where a preview is shown: preview (the default) lands on the "
                         "preview, whose Welcome says the visitor is invited and holds the sign-up, which alone "
                         "spends the invite; signup opens the sign-up form at once (a rerun keeps it)")
    ap.add_argument("--person-invites", type=int, metavar="N",
                    help=f"let each person invite N people of their own, 0 to {PERSON_INVITES_MAX}, from their "
                         "account page: each invite is one sign-up within 7 days, and every limit on sign-ups still "
                         "holds; 0, the default, lets only you invite (a rerun keeps it; cudaexplorer people "
                         "--more-invites gives one person or everyone more)")
    ap.add_argument("--preview-builds", choices=("on", "off"),
                    help="on lets the preview's visitors compile one file each, on a personal studio, in a guest "
                         "serve with no store and the lowest priority (docs/self-hosting.md); off (the default) "
                         "keeps the preview read-only (a rerun keeps the choice)")
    ap.add_argument("--share-links", choices=("on", "off"),
                    help="on lets each person share one kernel by a link that anyone opens, with no account, to see, "
                         "edit and compile a copy of it in the guest serve; it needs "
                         "--preview public and --preview-builds on; off (the default) makes no link (a rerun keeps "
                         "the choice)")
    ap.add_argument("--own-gpu", choices=("on", "off"),
                    help="off hides Your Modal GPU: no page offers a person to run on their own Modal GPU, and the "
                         "serve relays no such run and serves no KernelBox bundle; on (the default) offers it where "
                         "the install has a bundle (a rerun keeps the choice)")
    ap.add_argument("--retention", choices=("shared", "personal"),
                    help="personal (the default) gives each person a private workspace with an "
                         "inactivity lifetime and size limit; shared keeps one workspace for everyone "
                         "(a rerun keeps the choice)")
    # The removed option refuses by name: it named an ephemeral KernelBox, and that mode is gone.
    ap.add_argument("--personal-kbox-url", "--personal-kbox-token-file", action=_RemovedPersonalUrl,
                    nargs=1, help=argparse.SUPPRESS)
    ap.add_argument("--no-personal-kbox-url", action="store_true",
                    help="no KernelBox for the guests, so they cannot run on the GPU (a rerun keeps it)")
    ap.add_argument("--own-personal-kbox", action="store_true",
                    help="the default: the guests' GPU work goes to the install's own KernelBox, which "
                         "keeps no runs, with a token of their own, undoing --no-personal-kbox-url")
    ap.add_argument("--course-sources-only", action="store_true",
                    help="from now on, no tutorial recording (recorded runs and captures) is "
                         "seeded into the store: tutorials go in as sources and builds, as the "
                         "lessons do. Recordings the store already holds stay there. The store "
                         "and a rerun keep the choice")
    ap.add_argument("--lock-clocks", metavar="SM[,MEMORY]",
                    help="fix the GPU clocks at these MHz from every boot: the install writes a root "
                         "unit and prints the one sudo step that installs it; a rerun keeps the "
                         "choice")
    ap.add_argument("--no-lock-clocks", action="store_true", help="turn --lock-clocks back off")
    ap.add_argument("--port", type=int, default=None, help=f"the port (default {DEFAULT_PORT})")
    ap.add_argument("--inner-ports", metavar="FIRST-LAST",
                    help=f"where the serve's, the viewer's and KernelBox's ports come from (default "
                         f"{INNER_SPAN[0]}-{INNER_SPAN[-1]}); a rerun keeps the choice")
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE, help="host/repo@sha256:... or an image layout dir")
    ap.add_argument("--bundle-digest", metavar="sha256:...",
                    help="install only the bundle whose manifest has this digest, and never a release of the same commit "
                         "that another bundle left here: anything else is refused, with nothing switched")
    ap.add_argument("--home", help="install root (default ~/.local/share/cudaexplorer, or KG_HOME)")
    ap.add_argument("--token-file", type=Path, default=None,
                    help="a file holding a read token for the bundle's registry (mode 600). Without it a bundle on "
                         f"{REGISTRY_HOST} takes the saved one (KG_INSTALL_TOKEN_FILE, or registry-token in the "
                         "config folder), and a bundle on another registry is fetched with no token")
    ap.add_argument("--no-service", action="store_true", help="install, smoke and stop: start nothing")
    ap.add_argument("--require-snapshot", action="store_true",
                    help="switch nothing unless a snapshot of the store is kept, which a rollback can put back, and exit "
                         f"{NO_SNAPSHOT} when none can be; without this, an install whose store is too large for one says "
                         "so and goes on")
    ap.add_argument("--notice", type=int, metavar="S",
                    help="an upgrade first lets every open page count S seconds (1 to 3600) down to its restart, right "
                         "before it stops the running release")
    ap.add_argument("--check-snapshot", action="store_true",
                    help="only say whether an install would keep a snapshot of the store now, then exit: 0 when it "
                         f"would, {NO_SNAPSHOT} when not")
    ap.add_argument("--pinned-gcc", action="store_true",
                    help="use conda-forge's pinned gcc 14 even when the host has a g++")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--purge", action="store_true", help="with --uninstall: the store and secrets too")
    ap.add_argument("--shared-cache", type=Path, default=os.environ.get("KG_BUNDLE_CACHE") or None,
                    help="another install's bundle cache on this box (its KG_HOME/cache), whose blobs "
                         "this one takes, checked, before it downloads any (KG_BUNDLE_CACHE)")
    ap.add_argument("--uv", default=os.environ.get("KG_UV") or shutil.which("uv") or "uv")
    ap.add_argument("--python", default=os.environ.get("KG_PYTHON") or sys.executable)
    a = ap.parse_args(argv)
    if a.setup_profiler_locks:
        setup_profiler_locks()
        return 0
    home, cfg = home_dir(a.home), config_dir()
    if a.uninstall:
        return uninstall(home, cfg, a.purge)
    if a.check_snapshot:
        size, why = snapshot_room(home)
        say(f"no snapshot of the store can be kept: {why}" if why else
            f"a snapshot of the store can be kept: it is {size / 1e9:.2f} GB, at most {STORE_COPY_MAX / 1e9:g} GB")
        return NO_SNAPSHOT if why else 0
    if a.purge:
        raise Refused("--purge goes with --uninstall")
    if not a.bundle:
        raise Refused("no bundle: this install.sh names none (pass --bundle host/repo@sha256:...)")
    if a.bundle_digest is not None and not re.fullmatch(r"sha256:[0-9a-f]{64}", a.bundle_digest):
        raise Refused(f"--bundle-digest {a.bundle_digest[:80]!r} is not sha256:<64 hex>")
    if a.port is not None and not 1024 <= a.port <= 65535:
        raise Refused(f"--port {a.port} is not a port from 1024 to 65535")
    if a.notice is not None and not 1 <= a.notice <= 3600:
        raise Refused(f"--notice {a.notice} is not a whole number of seconds from 1 to 3600")
    # checked before anything lands in KG_HOME: this install would keep what that switch asked it
    # to keep nothing of (rsi_core.serve_mode.retired_mode_refusal, which this stdlib file cannot import)
    if (os.environ.get("KG_EPHEMERAL") or "").strip() not in ("", "0"):
        raise Refused("KG_EPHEMERAL is set in this run's environment: KernelBox's ephemeral server "
                      "mode was removed, and an install's own KernelBox runs storeless. Unset it")
    t_start = time.time()
    claim_home(home, cfg)                          # first: the marker, before anything lands here
    lock_fd = hold_update_lock(home)
    try:
        return install(a, home, cfg, t_start)
    except NoSnapshot as exc:
        print(exc.code, file=sys.stderr, flush=True)
        return NO_SNAPSHOT
    finally:
        os.close(lock_fd)


def record_bundle(rel: Path, digest: str, layers: "dict | None" = None) -> None:
    """Add the digest of the bundle that ``rel`` was just built from to its record, so an update script can tell whether
    another install runs this very bundle, and with ``layers`` the digest and size of each layer it was built from and
    when they were laid down (the record's "installed", written once build_release has written every file), which the
    nightly scrub reads the release back against (scrub.py) and a hot release carries over from its base. It is kept
    out of build_release because that function is the release's recipe (hotupdate.py RECIPE), whose every change needs
    a full bundle. A record without the digest, as an interrupt just before this leaves it, only says that the bundle
    is not known."""
    record = json.loads((rel / ".complete").read_text())
    extra = {"layers": layers, "layers_at": record["installed"]} if layers and "installed" in record else {}
    write_private(rel / ".complete", json.dumps({**record, "bundle_digest": digest, **extra}) + "\n")


def release_layers(bundle: Bundle, info: dict, cpu_only: bool) -> "dict | None":
    """{layer name: {digest, size}} for each layer build_release extracted for this flavor, as record_bundle keeps it,
    or None when the bundle's manifest cannot be read again (a registry gone away since the build), which leaves the
    release unscrubbed rather than unrecorded."""
    try:
        layers = bundle.layers()
    except (Exception, Refused) as exc:       # noqa: BLE001 - a registry fails in many ways; Refused is a SystemExit
        say(f"the bundle's layers were not recorded for the nightly scrub ({type(exc).__name__})")
        return None
    return {name: {"digest": layers[name]["digest"], "size": layers[name]["size"]}
            for name in FORMATS[info["format"]] if name in layers and not (name == "stubs" and cpu_only)}


# the scrub's name for the one pass over a layer that proves its blob (scrub.py), outside the release recipe
each_member = _each_member


def install(a, home: Path, cfg: Path, t_start: float) -> int:
    """The install ``a`` asks for into ``home``, under the update's lock (main, hold_update_lock)."""
    launcher = launcher_path()
    check_launcher(launcher, home)
    settings_file = cfg / "install.json"
    old = json.loads(settings_file.read_text()) if settings_file.is_file() else {}
    check_no_open_journal(home)
    cpu_only = a.cpu_only or (bool(old.get("cpu_only")) and not a.gpu)     # a rerun keeps the choice
    page_only = a.page_only or (bool(old.get("page_only")) and not a.no_page_only)
    retention, retention_chosen = install_retention(a.retention, old)
    check_personal_retention(home, retention)
    # An install that records no choice moves to the default. Installers before 2026-10-29 wrote
    # "shared" whether or not the owner chose it, so a recorded shared moves too, and says so loudly.
    flipped = bool(old) and not retention_chosen and old.get("retention") != "personal"
    if flipped and page_only:
        # A page-only studio has guests, and personal retention would hide from them what they made
        # in the shared workspace, so its owner chooses, whatever the store holds.
        raise Refused(
            "retention_not_chosen: this page-only studio's install.json says "
            f"{old.get('retention') or 'nothing'} about retention without saying the owner chose it, "
            "because installers before 2026-10-29 never did, and personal retention, the new default, "
            "would hide what guests made in the shared workspace from them. Rerun install.sh with "
            "--retention shared to keep one workspace for everyone, or --retention personal to give "
            "each person a workspace of their own while the shared one stays the owner's")
    guests_kbox = personal_kbox_choice(a, old, cpu_only, retention == "personal")
    shared_kbox = shared_personal_kbox(dict(guests_kbox, retention=retention, cpu_only=cpu_only))
    undated, undated_said = undated_choice(os.environ.get("KBOX_MCP_PERSON_UNDATED_CREDENTIALS", ""), old)
    for line in undated_said:
        say(line)
    # no way back: once the supervisor has recorded it in the store's offered record,
    # no tutorial offer seeds a recording there whatever install.json says; it adds no seeds,
    # and removes none the store held before
    course_sources_only = a.course_sources_only or bool(old.get("course_sources_only"))
    port = a.port or old.get("port") or DEFAULT_PORT
    if a.lock_clocks and a.no_lock_clocks:
        raise Refused("--lock-clocks and --no-lock-clocks contradict each other: send one")
    box = check_box(cpu_only, home)
    check_kernel(retention, page_only)
    registration = registration_choice(a.registration, old)
    registration_contact = registration_contact_choice(a.registration_contact, old)
    invite_opens = invite_opens_choice(a.invite_opens, old)
    person_invites = person_invites_choice(a.person_invites, old)
    preview = preview_choice(a.preview, old, page_only, retention, registration)
    builds = preview_builds_choice(a.preview_builds, old, preview, retention)
    shares = share_links_choice(a.share_links, old, preview, builds)
    if flipped:
        say("retention: MOVED to personal, the new default: each person gets a workspace of their own "
            "and the shared workspace stays the owner's. "
            + ("install.json said shared, but installers before 2026-10-29 wrote shared whether or not "
               "the owner chose it, so this one cannot tell a choice from the old default. "
               if old.get("retention") == "shared" else "install.json recorded no policy. ")
            + "Rerun with --retention shared to keep one workspace for everyone")
        say("retention: once a guest has a workspace, going back to shared is refused until the "
            "owner removes the guests' workspaces")
    lock = smi = None
    try:
        lock = (parse_lock(a.lock_clocks) if a.lock_clocks else None if a.no_lock_clocks
                else parse_lock(old["lock_clocks"]) if old.get("lock_clocks") else None)
        if lock is not None and cpu_only:
            raise Refused("--lock-clocks fixes a GPU's clocks, and a --cpu-only install runs none")
        if lock is not None:
            smi = root_smi()
            check_lock(lock, supported_clocks(smi))
    except Refused as exc:
        # a rerun takes the saved choice again, so leaving the flag out would not get past this
        raise Refused(f"{str(exc.code).removeprefix('cudaexplorer: ')}. To install without fixed "
                      "clocks, rerun with --no-lock-clocks, or lock them by hand "
                      "(studio/kernelbox/docs/FIXED_CLOCKS.md)") from None
    say(f"glibc {box['glibc']}, {box['disk_free_gb']} GB free"
        + ("" if cpu_only else f", {box['gpu']} ({box['sm']}), driver {box['driver']}"))
    current = home / "current"
    installed = current.is_symlink()
    env = dict(os.environ, KG_HOME=str(home))
    if a.require_snapshot and installed:
        need_snapshot(snapshot_room(home)[1])      # before the build and the stop; again as the snapshot is taken
    # a port the install had is ours only while our service runs and holds it. An older install's
    # persons' port never is: this release runs nothing there, a hot update leaves the port in
    # install.json for whatever holds it, and the new supervisor would refuse a door on a taken port.
    up, _ = service_up(current, env) if installed else (False, False)
    # with no service of ours running, pick_ports keeps an old port only while it is free anyway
    held = {k: v for k, v in old.items() if k != "personal_kbox_port"}
    if port_taken(port) and not (up and port in {held.get(k) for k in PORT_KEYS}):
        if up and port == old.get("personal_kbox_port"):
            raise Refused(f"port {port} was the guests' KernelBox's in an older release, and something "
                          "still holds it (that KernelBox, or another program); pass --port N with "
                          "another free one")
        raise Refused(f"port {port} is taken on 127.0.0.1 by another program; pass --port N "
                      "with a free one")
    span = inner_span_choice(a.inner_ports, old)
    ports = pick_ports(port, held, up, span)
    bundle = Bundle(a.bundle, private_dir(home / "cache"), a.token_file,
                    shared=Path(a.shared_cache).expanduser() if a.shared_cache else None)
    if a.bundle_digest and bundle.digest != a.bundle_digest:
        raise Refused(f"the bundle at {a.bundle} is {bundle.digest}, and --bundle-digest asks for {a.bundle_digest}, so "
                      "nothing was switched")
    rel, info, notes = build_release(bundle, home, a.uv, a.python, cpu_only, a.pinned_gcc)
    if notes != ["the release was already installed"]:      # that one may be from another bundle of this commit
        record_bundle(rel, bundle.digest, release_layers(bundle, info, cpu_only))
    elif a.bundle_digest:
        came = json.loads((rel / ".complete").read_text()).get("bundle_digest")
        if came != a.bundle_digest:
            raise Refused(f"the release {rel.name} that is here already came from {came or 'a bundle it does not name'}, "
                          f"and --bundle-digest asks for {a.bundle_digest}, so nothing was switched. Once neither "
                          f"{home}/current nor {home}/previous names it, remove that release's folder and run this again")
    if notes == ["the release was already installed"]:
        # one recorded from this very bundle before the installer recorded its layers gets them now (scrub.py)
        came = json.loads((rel / ".complete").read_text())
        if came.get("bundle_digest") == bundle.digest and "layers_at" not in came:
            record_bundle(rel, bundle.digest, release_layers(bundle, info, cpu_only))
    check_landlock(rel, retention)
    isolation = isolation_choice(old, retention)
    if isolation.get("require_person_isolation") is True and retention == "personal":
        say_isolation_gaps(rel, home)
    check_store_layout(home, rel)              # before the smoke and the stop; again after the stop
    arch = CPU_ARCH
    if not cpu_only:
        arch = gpu_arch_supported(box["sm"], info["arches"])
        if arch is None:
            raise Refused(f"{box['gpu']} is {box['sm']}, which has no schema here "
                          f"({', '.join(info['arches'])}); add --cpu-only for compiles without runs")
    made = mint_secrets(cfg, cpu_only)
    new = {"cpu_only": cpu_only, "page_only": page_only, "retention": retention,
           "retention_chosen": retention_chosen, **guests_kbox,
           "home": str(home), "arch": arch, **ports,
           # where the inner ports come from, when the owner moved it (--inner-ports): a rerun keeps it
           **({"inner_ports": f"{span[0]}-{span[-1]}"} if span != INNER_SPAN else {}),
           **({"course_sources_only": True} if course_sources_only else {}),
           **undated,                       # KernelBox takes undated credentials (undated_choice): a rerun keeps it
           # the owner's choice to link people who seem to be one person (off unless set by hand): a rerun keeps it
           **({"likely_pooling": True} if old.get("likely_pooling") is True else {}),
           **({"lock_clocks": lock} if lock is not None else {}),
           # what all persons together may use (cudaexplorer people --memory-max): a rerun keeps it
           **({"people_memory_max": old["people_memory_max"]} if old.get("people_memory_max") else {}),
           # people's serves only with their isolation: a fresh personal install's default, and the owner's
           # choice (cudaexplorer people --isolation) that a rerun keeps
           **isolation,
           **({"forwarded_for": True} if a.forwarded_for or (old.get("forwarded_for") and not a.no_forwarded_for) else {}),
           **({"preview": preview} if preview != "off" else {}),
           **({"preview_builds": True} if builds else {}),
           **({"share_links": True} if shares else {}),
           # Your Modal GPU turned off (--own-gpu off): a rerun keeps it
           **({"own_gpu": "off"} if (a.own_gpu or old.get("own_gpu")) == "off" else {}),
           # the nightly scrub turned off by hand (scrub.py SETTING): a rerun keeps it
           **({"nightly_scrub": False} if old.get("nightly_scrub") is False else {}),
           # who may register, and the owner's line on how to ask for an invite: a rerun keeps them
           **({"registration": registration} if registration != "open" else {}),
           **({"registration_contact": registration_contact} if registration_contact else {}),
           # what an invite's link opens: a rerun keeps it
           **({"invite_opens": invite_opens} if invite_opens != "preview" else {}),
           # how many invites each person may make: a rerun keeps it
           **({"person_invites": person_invites} if person_invites else {}),
           # the door's limits on sign-ups, when the owner set any (door_logins.SIGNUP_LIMITS): a rerun keeps them
           # and the owner's own raised limits (OPERATOR_LIMITS)
           **{k: old[k] for k in SIGNUP_LIMIT_KEYS + DOOR_SNAPSHOT_KEYS + FREE_DISK_KEYS + PEOPLE_CAP_KEYS + SEATS_KEYS
              + TEMPORARY_KEYS + FILM_KEYS + tuple(OPERATOR_LIMITS) if k in old}}
    if not cpu_only:
        setup_profiler_locks()
    say("smoking the release on spare ports")
    smoke(rel, env, cpu_only, arch, retention=retention, page_only=page_only, preview=preview,
          # the guests' KernelBox this run installs, so a replaced or removed token file smokes as
          # what it becomes, never as the old install.json's
          guests_kbox=guests_kbox if guests_kbox or any(
              k in old for k in PERSONAL_KBOX_KEYS + OLD_PERSONAL_KBOX_KEYS) else None,
          # and the undated switch it records, named only when this run or the last one turned it on, so a smoke
          # that takes no such keyword is called as before
          **({"undated": bool(undated)} if undated or UNDATED_KEY in old else {}))
    mark_smoked(rel)
    # the new serve's first schedules read tables built now, while the old release still serves
    bake_fastload(rel, env, cpu_only, arch, guests=builds)
    # only now does anything the running service uses change: stop it, snapshot the store,
    # switch, then write the settings and the agents' configs
    old_rel = Path(os.readlink(current)).name if installed else None
    if installed:
        if a.notice and up:
            give_notice(current, env, a.notice)
        stop(rel, env)
    # again after the stop and before any settings are written, which an older installer's recovery
    # reads, for a journal left during the build or the smoke. The old release stays stopped, and the
    # refusal says what clears the journal.
    check_no_open_journal(home)
    try:
        # The old serve could create its first personal workspace during build or smoke.
        # Its writers have stopped now, so this is the final policy check before switching.
        check_personal_retention(home, retention)
    except Refused:
        if installed and up:
            say("the retention policy cannot change, so the old release is started again")
            start(current.resolve(), env)
        raise
    write_private(rel / ".install.json", json.dumps(new, indent=1) + "\n")
    sync_directory(rel)
    try:
        # again after the stop: the old serve may have filled an empty store during the build or the smoke
        check_store_layout(home, rel)
        if old_rel is not None and old_rel != rel.name:
            notes.append(snapshot_store(home, old_rel, required=a.require_snapshot))
    except Refused:
        if installed and up:
            say("nothing was switched, so the old release is started again")
            start(current.resolve(), env)
        raise
    prev = switch_current(home, rel)
    if mint_personal_kbox_tokens(cfg, want=shared_kbox) and shared_kbox:
        # only now, with the service stopped, since the running serve holds the old token; an
        # install whose guests use no KernelBox of its own loses the token instead
        made.append(PERSON_TOKENS)
    if shared_kbox and old.get("personal_kbox") == "own":
        notes.append(f"the guests' GPU work moved from their own ephemeral KernelBox to the install's own, "
                     f"which keeps no runs now; {cfg / PERSONAL_KBOX_TOKENS} is no longer used, and it stays "
                     "so `cudaexplorer rollback` can start the old release's KernelBox")
    if shared_kbox and old.get("personal_kbox_url"):
        notes.append("the guests' GPU work moved from the KernelBox personal_kbox_url named to the install's own")
    write_private(settings_file, json.dumps(new, indent=1) + "\n")
    write_mcp_configs(cfg, new, launcher)
    install_launcher(home, launcher)
    service = ("stopped (--no-service): `cudaexplorer start` starts it" if installed
               else "not started (--no-service)")
    code = ""
    if not a.no_service:
        service = start(rel, env)
        # the link signs the owner in, so only a person watching a first install gets one: an upgrade's
        # output, and any output that is no terminal, may end in a log
        if not installed and sys.stdout.isatty():
            code = sign_in_code(rel, env)
    if (home / "previous").is_symlink():
        # only now that the release came up (or, with --no-service, passed its smoke), keeping the snapshot of the
        # release `cudaexplorer rollback` goes back to: a start that fails raises above and keeps every snapshot
        prune_snapshots(home, Path(os.readlink(home / "previous")).name)
    took = time.time() - t_start
    print()
    print(f"cudaexplorer {info['commit'][:10]} is {'running' if not a.no_service else 'installed'}"
          f" ({took:.0f} s, {bundle.downloaded / 1e6:.0f} MB of bundle downloaded"
          + (f", {bundle.from_shared / 1e6:.0f} MB taken from {a.shared_cache}" if bundle.from_shared else "")
          + ").")
    print()
    print(f"  Open:     http://127.0.0.1:{port}/")
    if code:
        print(f"  Sign in:  http://127.0.0.1:{port}/_kg/login#code={code}")
        print("            (for you, the owner; valid 10 minutes, once; later: `cudaexplorer open --owner`"
              " prints a new one)")
    elif not a.no_service:
        print("  Sign in:  `cudaexplorer open --owner` prints a one-time link for you, the owner")
    print()
    kb = ports["kbox_port"]
    tunnel = f"-L {port}:127.0.0.1:{port}" + ("" if cpu_only else f" -L {kb}:127.0.0.1:{kb}")
    print(f"  From your laptop:  ssh -N {tunnel} <you>@<this box>")
    print(f"  Tailscale:         tailscale serve --bg {port}     (your tailnet only)")
    print()
    if page_only:
        print("  Page only: the serve answers only its page's requests, and has no MCP endpoint;")
        print("             an agent works through its agent folder's go file.")
    else:
        print(f"  Agents: MCP configs are in {cfg}/mcp/ (mode 600, no token in them):")
        print("    Claude Code:  claude-code.json   (`cudaexplorer mcp claude` says how to add it)")
        print("    Codex:        codex.toml         (`cudaexplorer mcp codex` says how to add it)")
    print()
    print(f"  Service:  {service}")
    if guests := guests_gpu(new):
        print(f"  Guests:   {guests}")
    if new.get("require_person_isolation") is True and "require_person_isolation" not in old:
        print("  Isolation: each person's serve starts only in its own view of the filesystem and cgroup;")
        print("             a box that restricts user namespaces needs an AppArmor profile from root first")
        print("             (docs/self-hosting.md, \"Person isolation\"), or `cudaexplorer people --isolation off`.")
    if flipped:
        print("  Retention: moved to personal, the new default; rerun with --retention shared to keep")
        print("             one workspace for everyone, before a guest has a workspace of their own.")
    if prev:
        print(f"  Upgraded from {prev[:10]}; `cudaexplorer rollback` goes back.")
    if made:
        print(f"  New secrets in {cfg}: {', '.join(made)} (mode 600)")
    print(f"  Launcher: {launcher}" + ("" if str(launcher.parent) in os.environ.get("PATH", "").split(":")
                                       else f"  (add {launcher.parent} to PATH)"))
    for line in clocks_steps(lock, old.get("lock_clocks"), smi):
        print(line)
    sys.stdout.flush()      # the summary is out before the prune, which may take PRUNE_BUDGET_S
    notes.append(prune_releases(home))
    for n in filter(None, notes):
        print(f"  note: {n}")
    return 0



def replace_file(p: Path, data: bytes, mode: int) -> None:
    """``p`` holds ``data`` with ``mode``, as a new file renamed over it: never a write into the old
    inode, which the release ``p`` was linked from shares."""
    tmp = p.with_name(f".{p.name}.hot{os.getpid()}")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.chmod(tmp, mode)
    os.replace(tmp, p)


def replace_link(p: Path, target: bytes) -> None:
    tmp = p.with_name(f".{p.name}.hot{os.getpid()}")
    tmp.unlink(missing_ok=True)
    os.symlink(os.fsdecode(target), tmp)
    os.replace(tmp, p)


_OPS_EXPORTS = (
    "TEXT_MAX",
    "link_tree",
    "repoint",
    "write_shared_tokens",
    "old_store",
    "kept_pairs",
    "kept_snapshots",
    "kept_pair_refusal",
    "remove_kept_snapshot",
    "freed_bytes",
)


class _ThisFile:
    """This copy of the file, as the functions in _installer_ops.py read it: each name as it is now, a test's patch
    of it included. It stands in for the module object, which a copy loaded by file cannot always find (nothing has
    to hold such a copy in sys.modules, and two may have one name)."""

    def __getattr__(self, name: str):
        names = globals()
        return names[name] if name in names else names["__getattr__"](name)


_OPS = None             # this copy's own _installer_ops, once loaded


def _load_ops():
    """The functions that live in _installer_ops.py, loaded on the first use of one of them. Each copy of this file
    that a process holds (installer, selfhost.installer, a test's own) loads a copy of them for itself alone, by
    file and under no name another copy could find, because they read this file's names through the one copy they
    were given (_installer_ops.set_facade): shared between two copies, they would raise one copy's Refused where
    the other copy's caller catches its own. A run of this file from standard input (install.sh) has no file beside
    it and never comes here."""
    global _OPS
    if _OPS is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            f"_installer_ops_of_{__name__}", Path(__file__).resolve().with_name("_installer_ops.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.set_facade(_ThisFile())
        _OPS = mod
    return _OPS


def __getattr__(name: str):
    if name in _OPS_EXPORTS:
        ops = _load_ops()
        val = getattr(ops, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals()) | set(_OPS_EXPORTS))


if __name__ == "__main__":
    sys.exit(main())
