"""The pinned CUDA toolkit, stdlib only. Every unit reads the toolkit's version, its release, its
PTX ISA version, its usual install root and the nvdisasm build the evidence was earned under from
here, so the next toolkit move is a bump of this module plus the measured hashes (the tool and NVRTC
sha256 pins in ``kerneltools.cuda_toolchain``, the cubin shas and the re-earned evidence).
``kerneltools._cuda_roots`` re-exports the names that predate this module.

Values that are measured facts stay beside their measurement, not here: the cuda-compat package's
path (``kernelbox/tools/cuda_compat_entrypoint.py``), the cuda-gdb deb (``kernelbox/_gpu_cuda_gdb.py``),
the noise cubin's bytes (``kernelbox/stress/plan.py``), the strace-verified front-end release
(``lineinfo_split/nvtools.py:FRONT_END_VERIFIED_RELEASES``) and the self-host redist and wheel pins
(``cloud/selfhost/natives.py``).

Code that cannot import this module still restates the release, and moves by hand with it:

- shell: ``scripts/consolidated_proof.sh``, ``sass-isa/tools/build_search_subset.sh``
  and the corpus generator's own scripts;
- the Modal devel images' base tag ``nvidia/cuda:13.5.0-devel-ubuntu24.04``
  (``kernelbox/modal_shared.py:CUDA_BASE``), whose own toolkit they run, and which their build checks
  against these pins;
- the release's messages in ``studio/kernelbox/Makefile`` and the docs that name a number.

A toolkit epoch (``KG_TOOLKIT_EPOCH``, :data:`EPOCHS`) puts a whole process tree on one release, the
ISA oracle and the PTX ISA included (core/README.md, "The toolkit epoch").
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable

#: The toolkit epochs, by release: (its build, as the tools' banners print it after "V"; the PTX ISA the
#: corpus generators emit under it; the oracle build its bound evidence names; its install root).
#: ``KG_TOOLKIT_EPOCH=<release>`` pins a whole process tree (a corpus campaign, a KernelScope
#: deployment) to that root: its nvcc, ptxas and cuobjdump compile and read code (VERSION, ROOT), its
#: nvdisasm is the ISA oracle (ORACLE_*), and the generators emit its PTX ISA (PTX_ISA). Under an epoch
#: no resolver looks at PATH, $CUDA_BIN, $CUDA_HOME or the /usr/local/cuda symlink, and a tool outside
#: the root is refused (epoch_refusal), so the selection is explicit, never ambient. 13.4 is the old
#: toolchain whole (its evidence names the 13.4.46 RC that earned it); 13.5 is the new one whole. The
#: scheduler bundle's release (SCHED_BUNDLE_PTXAS_RELEASE) does not move, because only re-learning the
#: bundle moves it. Unset or empty keeps the pinned split the constants below name, exactly as before
#: epochs existed. The variable is read once, at import, as ``KBOX_CUDA_TOOLKIT_VERSION`` is, because
#: every unit imports these names by value; an unknown release is refused there. The next release is
#: one more row.
EPOCHS = {
    "13.4": ("13.4.92", "9.4", "V13.4.46", "/usr/local/cuda-13.4"),
    "13.5": ("13.5.37", "9.5", "V13.5.37", "/usr/local/cuda-13.5"),
}
#: The epoch this process runs under, or None for the pinned split.
EPOCH = os.environ.get("KG_TOOLKIT_EPOCH", "").strip() or None
if EPOCH is not None and EPOCH not in EPOCHS:
    raise RuntimeError(f"KG_TOOLKIT_EPOCH={EPOCH} names no toolkit epoch (rsi_core.toolkit.EPOCHS has "
                       f"{', '.join(EPOCHS)}); unset it for the pinned split")
_EPOCH_BUILD, _EPOCH_PTX_ISA, _EPOCH_ORACLE_BUILD, _EPOCH_ROOT = EPOCHS[EPOCH] if EPOCH else (None,) * 4

#: The toolkit build every artifact is verified against. ``KBOX_CUDA_TOOLKIT_VERSION`` overrides it,
#: except that under an epoch it may only repeat the epoch's build.
VERSION = os.environ.get("KBOX_CUDA_TOOLKIT_VERSION", _EPOCH_BUILD or "13.5.37")
if EPOCH is not None and VERSION != _EPOCH_BUILD:
    raise RuntimeError(f"KBOX_CUDA_TOOLKIT_VERSION={VERSION} is not toolkit epoch {EPOCH}'s build "
                       f"{_EPOCH_BUILD} (KG_TOOLKIT_EPOCH): unset one of them")


def numeric_version(version: str) -> tuple[int, ...]:
    """``"13.4.46rc1"`` -> ``(13, 4, 46)``."""
    head = version.split("rc")[0].split("+")[0]
    out: list[int] = []
    for part in head.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def _release_root(release: str) -> str:
    """Where ``release`` is installed: its last ``KG_CUDA_ROOTS`` entry (ROOTS_ENV below, which
    refuses a malformed one), else NVIDIA's ``/usr/local/cuda-X.Y``."""
    root = f"/usr/local/cuda-{release}"
    for entry in os.environ.get("KG_CUDA_ROOTS", "").split(","):
        named, sep, path = entry.partition("=")
        if sep and named.strip() == release and os.path.isabs(path.strip()):
            root = path.strip()
    return root


#: The ``X.Y`` release of :data:`VERSION`, as nvcc's banner prints it ("release 13.4").
RELEASE = ".".join(str(n) for n in numeric_version(VERSION)[:2])
#: Where the release is installed (_release_root), or the epoch's root. It survives a
#: ``/usr/local/cuda`` symlink that points elsewhere. A version with no ``X.Y`` (an empty override)
#: leaves only ``/usr/local/cuda``.
ROOT = _EPOCH_ROOT or (_release_root(RELEASE) if RELEASE.count(".") == 1 else "/usr/local/cuda")
#: The PTX ISA version the corpus generators emit (the corpus enumerators, sass-isa's ptxsynth). It
#: moves with the corpus, not with VERSION: nvcc 13.5 emits PTX 9.5 for real kernels on its own, while
#: the corpus stays the one the schemas were attested on. An epoch sets its own.
PTX_ISA = _EPOCH_PTX_ISA or "9.4"

#: ``KG_ORACLE_BUILD=<build>`` moves the ISA oracle alone (every ORACLE_* name below) to the EPOCHS row
#: whose build it names, and nothing else: the compilers (VERSION, ROOT) and PTX_ISA stay where they are.
#: A serve that runs another nvdisasm than the split's names its build here beside $NVDISASM (a
#: self-host release, kernelgod.py:child_env; a build box's serves, a systemd drop-in), so the checks
#: and messages that name the oracle of record name the binary that runs. Modal's slim images install
#: the nvdisasm wheel at the deploying process's ORACLE_VERSION, and its devel images build only when
#: their base's nvdisasm is that build, so they move only with a deploy run under it, and then carry
#: ORACLE_SELECTED into their containers (kernelbox.modal_shared). Unset or empty keeps
#: the split; under an epoch it may only repeat the epoch's build; a build no EPOCHS row has is refused at
#: import, as an unknown epoch is. ORACLE_SELECTED is the build it names, or None.
ORACLE_SELECTED = os.environ.get("KG_ORACLE_BUILD", "").strip() or None
_ORACLE_EPOCH = next((rel for rel, row in EPOCHS.items() if row[0] == ORACLE_SELECTED), None)
if ORACLE_SELECTED is not None and _ORACLE_EPOCH is None:
    raise RuntimeError(f"KG_ORACLE_BUILD={ORACLE_SELECTED} is no toolkit epoch's build (rsi_core.toolkit.EPOCHS has "
                       f"{', '.join(row[0] for row in EPOCHS.values())}); unset it for the pinned oracle")
if EPOCH is not None and ORACLE_SELECTED not in (None, _EPOCH_BUILD):
    raise RuntimeError(f"KG_ORACLE_BUILD={ORACLE_SELECTED} is not toolkit epoch {EPOCH}'s build {_EPOCH_BUILD} "
                       "(KG_TOOLKIT_EPOCH): unset one of them")
#: The release whose nvdisasm is the ISA oracle when neither an epoch nor KG_ORACLE_BUILD picks one. The
#: bound evidence (witnesses, the modifier and JDI schema evidence) has been earned under nvdisasm 13.5.37
#: since 2026-11-13, and the split followed it on 2026-12-17; it was 13.4 before. It moves only when the
#: evidence is re-earned on a new nvdisasm, never with a bump of VERSION.
SPLIT_ORACLE_RELEASE = "13.5"

# The ORACLE_* names below are that row's, or the epoch's or KG_ORACLE_BUILD's row when one is chosen.
_ORACLE_ROW = EPOCHS[EPOCH or _ORACLE_EPOCH or SPLIT_ORACLE_RELEASE]
#: the oracle's release, as its banner prints it
ORACLE_RELEASE = EPOCH or _ORACLE_EPOCH or SPLIT_ORACLE_RELEASE
#: the oracle's build, as its banner prints it (the build its bound evidence names)
ORACLE_BUILD = _ORACLE_ROW[2]
#: where the oracle's release usually installs, ROOT when it is the compilers' release, or an epoch's root
ORACLE_ROOT = _EPOCH_ROOT or (ROOT if ORACLE_RELEASE == RELEASE else f"/usr/local/cuda-{ORACLE_RELEASE}")
#: the one action that fixes a missing or wrong nvdisasm
NVDISASM_FIX = (f"install the CUDA {ORACLE_RELEASE} toolkit at {ORACLE_ROOT}: toolkit epoch {EPOCH} runs "
                f"only its nvdisasm" if EPOCH else
                f"install the CUDA {ORACLE_RELEASE} toolkit, or export "
                f"NVDISASM={ORACLE_ROOT}/bin/nvdisasm "
                f"(the path of any CUDA {ORACLE_RELEASE} nvdisasm)")
#: The oracle build that runs. nvdisasm stays on it when VERSION moves, because the schemas, corpus and
#: evidence are attested against its listing text, and each release's nvdisasm prints different listing
#: text (13.5's differs from 13.4's for every cubin). It is the GA build of ORACLE_RELEASE, and the
#: version of the nvdisasm wheel an image installs.
ORACLE_VERSION = _ORACLE_ROW[0]
#: The tools that read code into ISA text, so they follow ORACLE_VERSION and never VERSION. cuobjdump
#: is not one: it follows the compilers, because cuobjdump 13.4's ``-elf`` refuses a 13.5-built cubin
#: ("Unrecognized opcode 10" in its .debug_line), while nvdisasm 13.4 reads one as 13.5 does.
ORACLE_TOOLS = ("nvdisasm",)
#: The ptxas release whose output the scheduler of record's bundle (``bundle_pins.json``: the pred
#: floors, the latency tables, the learned read/write model) was learned from. It stays on 13.4 when
#: VERSION moves to 13.5: the bundle
#: schedules 13.5 code too and never refuses it for its toolkit. The pred floors were mined on
#: 2026-09-19, the day the pin moved from 13.4.46 (RC) to 13.4.92 (GA), and the bundle never recorded
#: which build it read, so only the release is stamped. Moving it means re-learning the bundle.
SCHED_BUNDLE_PTXAS_RELEASE = "13.4"
_RELEASE_DIR = re.compile(r"/cuda-(\d+\.\d+)(?:\.\d+)?/bin/[^/]+$")


def install_release(path: str) -> str | None:
    """The ``X.Y`` of the CUDA install whose ``bin/`` holds the tool at ``path`` (by its real path,
    ``.../cuda-X.Y[.Z]/bin/<name>``), else None (a wrapper, a test's fake, a wheel)."""
    m = _RELEASE_DIR.search(os.path.realpath(path))
    return m.group(1) if m else None


def _in_root(path: str) -> bool:
    root = os.path.realpath(ROOT)
    return os.path.commonpath([root, os.path.realpath(path)]) == root


# What nvcc runs from its install, the one list of them. Its nvcc.profile searches nvvm/bin, then
# bin, then PATH, so under an epoch each child must be in the root, and no copy may link out of it.
NVCC_CHILDREN = ("cicc", "ptxas", "fatbinary", "nvlink", "cudafe++", "bin2c", "nvprune", "tileiras",
                 "__nvcc_device_query")
_NVCC_DIRS = (os.path.join("nvvm", "bin"), "bin")
#: Children with no build to read: __nvcc_device_query (an 11 KB helper -arch=native runs) names
#: none and asks the driver for devices when run, so only its path and sha256 are recorded.
UNBUILT = ("__nvcc_device_query",)


def _runnable(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def nvcc_children(top: str) -> dict[str, str | None]:
    """Each of NVCC_CHILDREN as the nvcc of the install ``top`` runs it: the first executable file in
    its nvvm/bin, then its bin, else None (that nvcc would search PATH)."""
    return {child: next((p for d in _NVCC_DIRS if _runnable(p := os.path.join(top, d, child))), None)
            for child in NVCC_CHILDREN}


def _nvcc_children_not_root() -> list[str]:
    """The children of the root's nvcc that are missing from it or have a copy linking out of it."""
    out = [f"{child} is missing" for child, path in nvcc_children(ROOT).items() if path is None]
    for child in NVCC_CHILDREN:      # a dangling link, a directory or a file without +x is missing
        out += [f"{rel} links to {os.path.realpath(os.path.join(ROOT, rel))}"
                for rel in (os.path.join(d, child) for d in _NVCC_DIRS)
                if os.path.lexists(os.path.join(ROOT, rel)) and not _in_root(os.path.join(ROOT, rel))]
    return out


def epoch_refusal(path: str, name: str) -> str | None:
    """Why the tool at ``path`` may not run in this process: under an epoch, its real path lies
    outside the epoch's root (PATH, ``/usr/local/cuda``, another install, a wrapper), or, for nvcc,
    a child it runs is not the root's own (_nvcc_children_not_root). None without an epoch."""
    if EPOCH is None:
        return None
    if not _in_root(path):
        return (f"{name} {os.path.realpath(path)} lies outside toolkit epoch {EPOCH}'s root {ROOT} "
                f"(KG_TOOLKIT_EPOCH), and an epoch runs only its root's tools")
    out = _nvcc_children_not_root() if name == "nvcc" else []
    if out:
        return (f"toolkit epoch {EPOCH}'s root {ROOT} is not whole ({'; '.join(out)}), so its "
                f"nvcc would run another install's tools")
    return None


def cuda_best_effort() -> bool:
    """Whether KBOX_CUDA_STRICT=0 (or false, no, off) is set, asking to run a CUDA tool that is not
    the pin rather than refuse: kerneltools' NVRTC and :func:`prefer_oracle`'s nvdisasm. Strict is
    the default in every checkout, install, release and image, and nothing but this explicit value
    turns it off. A toolkit epoch ignores it: an epoch runs its root's tools or none."""
    if EPOCH is not None:
        return False
    return (os.environ.get("KBOX_CUDA_STRICT") or "").strip().lower() in ("0", "false", "no", "off")


def oracle_tool(name: str) -> str | None:
    """``ORACLE_ROOT/bin/<name>`` when it is an executable file, else None. Under an epoch it is that
    file's real path, and None when the real path leaves the root (a link to another install)."""
    p = os.path.join(ORACLE_ROOT, "bin", name)
    if not (os.path.isfile(p) and os.access(p, os.X_OK)):
        return None
    if EPOCH is not None:
        return None if epoch_refusal(p, name) else os.path.realpath(p)
    return p


def prefer_oracle(found: str | None, name: str) -> str | None:
    """The oracle tool a resolver may run, given the one it found on PATH, ``$CUDA_HOME`` or
    ``/usr/local/cuda``. A hit inside a CUDA install (its real path is ``.../cuda-X.Y[.Z]/bin/<name>``)
    is returned as that real path when ``X.Y`` is ORACLE_RELEASE, so a later move of a
    ``/usr/local/cuda`` symlink cannot change what a long-lived caller runs. A hit in another
    release's install yields to ORACLE_ROOT's. When ORACLE_ROOT is not installed the answer is None,
    which the caller refuses with NVDISASM_FIX, unless ``KBOX_CUDA_STRICT=0`` asks for best effort
    (:func:`cuda_best_effort`), when it is the discovered tool's real path. Any other hit (a
    wrapper, a test's fake) is kept. An explicit choice (``$NVDISASM``) never comes here. Under an
    epoch the answer is the epoch root's nvdisasm, whatever was found, or None."""
    if EPOCH is not None:
        return oracle_tool(name)
    if not found:
        return found
    real = os.path.realpath(found)
    m = _RELEASE_DIR.search(real)
    if not m:
        return found
    if m.group(1) == ORACLE_RELEASE:
        return real
    oracle = oracle_tool(name)
    if oracle is not None:
        return oracle
    return real if cuda_best_effort() else None


# The variable each compile tool's callers pass to cuda_tool as its override, so record() and
# check() see the file those callers run.
TOOL_OVERRIDES = {"cuobjdump": "CUOBJDUMP"}


def cuda_tool(name: str, override: str | None = None) -> str | None:
    """The compile toolkit's ``name`` (cuobjdump, nvcc), never an oracle tool: ``$<override>`` when that
    is set, else the first executable of ``ROOT/bin``, ``$CUDA_BIN``, PATH, ``$CUDA_HOME/bin``,
    ``$CUDA_PATH/bin`` and ``/usr/local/cuda/bin``, as a real path. ROOT comes first because KernelScope's
    NVRTC builds load ROOT's libnvrtc, and a newer reader reads an older cubin but not the reverse:
    cuobjdump 13.4's ``-elf`` refuses a 13.5-built cubin, so a ``$CUDA_BIN`` or PATH that still names
    13.4 must not decide. A ``$CUDA_BIN`` newer than ROOT (a staged next toolkit) loses the same way, so
    staging one sets ``$CUOBJDUMP`` or ``KBOX_CUDA_TOOLKIT_VERSION`` too. Under an epoch only the
    epoch root's tool is a candidate, and an override must lie in that root (epoch_refusal). Raises
    ValueError when the override names no executable file or, under an epoch, one outside the root,
    and returns None when nothing is found, so each caller refuses in its own words."""
    if name in ORACLE_TOOLS:
        raise ValueError(f"{name} is an oracle tool: resolve it through rsi_core.nvdisasm")
    if override and os.environ.get(override):
        p = os.path.realpath(os.path.expanduser(os.environ[override]))
        if os.path.isfile(p) and os.access(p, os.X_OK):
            why = epoch_refusal(p, name)
            if why:
                raise ValueError(f"${override}: {why}")
            return p
        raise ValueError(f"${override} does not name an executable file: {p}")
    if EPOCH is not None:
        p = os.path.join(ROOT, "bin", name)
        found = os.path.isfile(p) and os.access(p, os.X_OK)
        why = found and epoch_refusal(p, name)      # the root's entry may be a link to another install
        if why:
            raise ValueError(why)
        return os.path.realpath(p) if found else None
    cands = [os.path.join(d, name) for d in (os.path.join(ROOT, "bin"), os.environ.get("CUDA_BIN")) if d]
    cands.append(shutil.which(name))   # PATH as a shell reads it (an empty entry is the current directory)
    cands += [os.path.join(r, "bin", name)
              for r in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")) if r]
    for p in cands + [os.path.join("/usr/local/cuda/bin", name)]:
        p = p and os.path.expanduser(p)
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return os.path.realpath(p)
    return None


def resolve(name: str, ambient: Callable[[], str | None] | None = None, *,
            override: str | None = None) -> str | None:
    """The compile tool ``name`` a resolver runs, the one "under an epoch, else the old lookup" for
    every caller. Without an epoch it is ``ambient()``, the caller's own search (PATH's by default),
    unchanged. Under one it is the root's alone (cuda_tool, ``$<override>`` held to the root), and a
    refusal or a tool the root lacks raises ValueError naming the root."""
    if EPOCH is None:
        return ambient() if ambient is not None else shutil.which(name)
    found = cuda_tool(name, override)
    if found is None:
        raise ValueError(f"{name} not found in toolkit epoch {EPOCH}'s root {ROOT}")
    return found


def cuda_home(ambient: Callable[[], str | None], override: str | None = None) -> str | None:
    """The CUDA install a caller reads headers or libraries from: without an epoch ``ambient()``, and
    under one the root, or ``$<override>`` when that lies in the root (else ValueError)."""
    if EPOCH is None:
        return ambient()
    chosen = os.environ.get(override or "") or ROOT
    if not _in_root(chosen):
        raise ValueError(f"${override}={chosen} lies outside toolkit epoch {EPOCH}'s root {ROOT}")
    return chosen


#: the compile tools a run names in its header, beside the oracle (nvdisasm)
REPORTED = ("nvcc", "ptxas")
#: the compile tools whose PATH spelling a shell can get wrong (a shell older than a toolkit move)
PINNED = ("nvcc", "ptxas", "cuobjdump")
_BANNER_VERSION = re.compile(r"\bV(\d+\.\d+\.\d+)")
#: the bin KernelScope builds with when $CUDA_BIN is unset (lineinfo_split.nvtools.CUDA_BIN)
SYSTEM_BIN = "/usr/local/cuda/bin"


def tool_version(path: str | None) -> str | None:
    """The ``X.Y.Z`` a CUDA tool's ``--version`` banner names ("V13.5.37"), or None."""
    if not path:
        return None
    import subprocess
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = _BANNER_VERSION.findall(out)
    return found[-1] if found else None


def compile_bin() -> str | None:
    """The bin directory of the compile toolkit :func:`cuda_tool` resolves (nvcc's), or None."""
    p = cuda_tool("nvcc")
    return os.path.dirname(p) if p else None


def _own_dir(d: str) -> bool:
    """Is ``d`` a real directory of this user that nobody else may write?"""
    import stat
    try:
        st = os.lstat(d)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o022


def link_base() -> str:
    """Where :func:`oracle_bin` keeps its links: ``/tmp/rsi-toolkit-<uid>``, one per user and box, never
    under $TMPDIR, because a test that points TMPDIR at an empty directory and checks it stays empty
    (analysis/stall_fuzz/test_no_temp_leaks.py) starts a pytest, which pins PATH."""
    return os.path.join("/tmp", f"rsi-toolkit-{os.getuid()}")


def oracle_bin() -> str | None:
    """A directory holding only links to the ORACLE_TOOLS of ORACLE_ROOT (the oracle's nvdisasm), so a bare
    ``nvdisasm`` ahead of the compile toolkit's bin still runs the oracle; or None when no oracle tool
    is installed or no such directory can be made. It lives in this user's own :func:`link_base` (mode
    700; never the user's cache, which a run outside a checkout must leave alone, nor $TMPDIR),
    and is trusted only while that subdirectory is the user's and each link names the oracle. A
    symlink is enough for nvdisasm, which finds nothing relative to itself (nvcc does, so the compile
    tools stay in their own bin)."""
    import hashlib
    links = {name: os.path.realpath(t) for name in ORACLE_TOOLS if (t := oracle_tool(name))}
    if not links:
        return None
    key = hashlib.sha256(repr(sorted(links.items())).encode()).hexdigest()[:12]
    base = link_base()
    root = os.path.join(base, f"oracle-{key}")

    def ready() -> bool:
        try:
            # base (mode 700, this user's) keeps everyone else out of what is under it
            return _own_dir(base) and all(
                os.readlink(os.path.join(root, "bin", n)) == t for n, t in links.items())
        except OSError:
            return False
    if not ready():
        try:
            os.makedirs(base, mode=0o700, exist_ok=True)
            if _own_dir(base):
                tmp = tempfile.mkdtemp(dir=base, prefix=f"oracle-{key}.tmp-")
                try:
                    os.makedirs(os.path.join(tmp, "bin"))
                    for name, target in links.items():
                        os.symlink(target, os.path.join(tmp, "bin", name))
                    os.rename(tmp, root)        # whole or not at all; a racing process made it first
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
        except OSError:
            pass
    return os.path.join(root, "bin") if ready() else None


def pin_path(environ=os.environ) -> str | None:
    """Put :func:`compile_bin` first on ``environ["PATH"]``, so a bare ``nvcc`` or ``shutil.which``
    in this process and its children runs the toolkit every unit resolves, whatever PATH the shell
    was started with (a shell older than the toolkit move kept the old release first). The oracle
    stays put: :func:`oracle_bin` goes ahead of it, so a bare ``nvdisasm`` still runs ORACLE_ROOT's.
    Every PINNED tool's own bin goes too, in case one resolves elsewhere (a $CUDA_BIN ptxas).
    Empty entries (the current directory) are kept, and an unset PATH starts from os.defpath.
    Calling it again changes nothing. -> the compile bin, or None when no toolkit resolves."""
    d = compile_bin()
    if d:
        links = oracle_bin()
        tools = [os.path.dirname(t) for t in map(cuda_tool, PINNED) if t]
        first = list(dict.fromkeys(os.path.realpath(x) for x in (links, d, *tools) if x))
        path = environ["PATH"] if "PATH" in environ else os.defpath
        rest = [e for e in path.split(os.pathsep) if not e or os.path.realpath(e) not in first]
        environ["PATH"] = os.pathsep.join([*first, *rest])
    return d


def resolved() -> dict:
    """``{"nvcc", "ptxas", "nvdisasm": {"path", "version"}}``: the tools a run uses, as cuda_tool and
    rsi_core.nvdisasm resolve them, with the version each one's banner names (None when a tool is
    missing or names none). An nvdisasm rsi_core.nvdisasm refuses has ``path`` None and its refusal
    as ``why``. A run record stores it (testing/tier.py RunRecord), and :func:`describe` prints it."""
    from . import nvdisasm as _nvd
    out = {}
    for name in REPORTED:
        p = cuda_tool(name)
        out[name] = {"path": p, "version": tool_version(p)}
    try:
        nvd = _nvd.path()
        out["nvdisasm"] = {"path": nvd, "version": tool_version(nvd)}
    except _nvd.Unavailable as e:
        out["nvdisasm"] = {"path": None, "version": None, "why": str(e)}
    return out


def describe(tools: dict) -> str:
    """One line for :func:`resolved`'s tools: ``nvcc V (path), ptxas V (path), nvdisasm V (path, the
    ISA oracle)``, with ``not found`` or ``unavailable (why)`` for a tool that did not resolve."""
    parts = []
    for name in (*REPORTED, "nvdisasm"):
        t = tools.get(name) or {}
        oracle = ", the ISA oracle" if name == "nvdisasm" else ""
        parts.append(f"{name} {t.get('version') or '?'} ({t['path']}{oracle})" if t.get("path") else
                     f"{name} unavailable ({t['why']})" if t.get("why") else f"{name} not found")
    return ", ".join(parts)


def report() -> tuple[str, str | None]:
    """(one line naming the nvcc, ptxas and nvdisasm a run uses, each with its version and path
    (:func:`describe` of :func:`resolved`); one warning, or None, when the caller's PATH runs other
    compile tools, or when the toolkit KernelScope builds with ($CUDA_BIN, else
    /usr/local/cuda/bin) is another one). Call it before :func:`pin_path`, which makes PATH agree."""
    line = describe(resolved())
    differ = [(name, on_path, want) for name in PINNED
              for want, on_path in [(cuda_tool(name), shutil.which(name))]
              if want and on_path and os.path.realpath(on_path) != want]
    why = []
    if differ:
        ran = ", ".join(f"{name} {tool_version(on_path) or '?'} ({on_path})" for name, on_path, _w in differ)
        why.append(f"this shell's PATH runs {ran}, not the toolkit above. Tests and the scripts a run "
                   f"starts get the pinned one, but a tool you type here does not: start a new shell, or "
                   f"put {os.path.dirname(differ[0][2])} first on PATH")
    # KernelScope builds with $CUDA_BIN, else /usr/local/cuda/bin (lineinfo_split.nvtools), which PATH
    # does not move: say when that bin names another toolkit than the pinned one
    want = cuda_tool("nvcc")
    label = "$CUDA_BIN" if os.environ.get("CUDA_BIN") else SYSTEM_BIN
    nv = os.path.join(os.environ.get("CUDA_BIN") or SYSTEM_BIN, "nvcc")
    if want and os.path.isfile(nv) and os.path.realpath(nv) != want:
        why.append(f"{label} holds nvcc {tool_version(nv) or '?'} ({os.path.realpath(nv)}), which "
                   f"KernelScope builds with, not the toolkit above")
    if want and any(oracle_tool(n) for n in ORACLE_TOOLS) and oracle_bin() is None:
        why.append("no directory of this user's under /tmp takes the nvdisasm oracle's link, so a "
                   "bare nvdisasm in a run gets the compile toolkit's, not the oracle")
    warning = "; ".join(why) or None
    return "toolkit: " + line, warning


def system_cuda_roots() -> list[str]:
    """CUDA roots, best first: ``KBOX_CUDA_HOME``, ``CUDA_PATH`` and ``CUDA_HOME`` as pathfinder
    orders them, then ``/usr/local/cuda`` and :data:`ROOT`; under an epoch its root alone."""
    if EPOCH is not None:
        return [ROOT]
    roots: list[str] = []
    for var in ("KBOX_CUDA_HOME", "CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(var)
        if val:
            roots.append(val)
    roots += ["/usr/local/cuda", ROOT]
    seen, out = set(), []
    for r in roots:
        r = r.rstrip("/")
        if r and r not in seen:
            seen.add(r)
            out.append(r)
    return out


# ---- what a build ran and what may select it ---------------------------------------------------

#: The environment that selects or changes what the toolchain runs, recorded by :func:`record`:
#: the tool and NVRTC overrides, the nvcc flag variables, and what the host compiler and the
#: loader search (CPATH and the rest), which an epoch refuses (check).
SELECTOR_ENV = ("KG_TOOLKIT_EPOCH", "KG_ORACLE_BUILD", "KBOX_CUDA_TOOLKIT_VERSION", "KBOX_CUDA_HOME", "CUDA_HOME",
                "CUDA_PATH", "CUDA_BIN", "NVDISASM", "NVFS_REAL_NVDISASM", "CUOBJDUMP", "PTXAS",
                "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN", "TRITON_PTXAS_PATH",
                "TRITON_CUOBJDUMP_PATH", "TRITON_NVDISASM_PATH", "CCACHE_DISABLE", "CCACHE_DIR",
                "KBOX_NVRTC_LIB", "KBOX_NVRTC_SOURCE", "KBOX_CUDA_STRICT", "CUDACXX", "CPATH", "C_INCLUDE_PATH",
                "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH")
#: Selectors an epoch refuses when set: each changes what nvcc's host compiler includes or links.
EPOCH_UNSET_ENV = ("CUDACXX", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH")
#: The build a CUDA tool's banner, or for cicc (no banner) its embedded string, names.
BUILD_RE = re.compile(r"\bV(\d+\.\d+\.\d+)\b")
_EMBEDDED_BUILD_RE = re.compile(rb"Cuda compilation tools, release \d+\.\d+, V(\d+\.\d+\.\d+)")
_WHEEL_PREFIXES = ("nvidia-cuda-", "cuda-", "triton", "nvidia-cutile", "cutile")


def tool_entry(path: str | None, banner: str | None = None, *, build: bool = True) -> dict:
    """A tool by real path, its build and its sha256 (all None when missing): the build ``banner``
    names when given, else the one its ``--version`` prints, else for a tool with no banner (cicc)
    the one its binary embeds. ``build=False`` records only the path and sha256 (nvcc.profile)."""
    if not path or not os.path.isfile(path):
        return {"path": None, "build": None, "sha256": None}
    import subprocess
    from rsi_core import identity
    found = None
    if build:
        if banner is None:
            try:
                banner = subprocess.run([path, "--version"], capture_output=True, text=True,
                                        timeout=20).stdout
            except (OSError, subprocess.SubprocessError):
                banner = ""
        m = BUILD_RE.search(banner or "")
        found = m.group(1) if m else _embedded_build(path)
    try:
        digest = identity.digest(path)
    except OSError:
        digest = None
    return {"path": os.path.realpath(path), "build": found, "sha256": digest}


def _embedded_build(path: str) -> str | None:
    try:
        with open(path, "rb") as fh:
            m = _EMBEDDED_BUILD_RE.search(fh.read())
    except OSError:
        return None
    return m.group(1).decode() if m else None


def record() -> dict:
    """What a build in this process runs and what may select it, for a build reply or a corpus's
    provenance: the epoch, VERSION, ROOT and PTX_ISA; ptxas, nvcc, cuobjdump, fatbinary, nvlink and
    TileIR's tileiras as :func:`cuda_tool` resolves them and nvdisasm as rsi_core.nvdisasm does, each
    by real path, banner build and sha256; and the hidden selectors: :data:`SELECTOR_ENV`, nvcc.profile
    in the root's bin and in every CUDA bin on PATH, the installed CUDA, Triton and cuTile wheels
    (their own nvrtc, nvcc and bindings), Triton's bundled ptxas, cuobjdump and nvdisasm, and ccache
    and the host compiler nvcc would run. It runs each tool once for its banner."""
    import importlib.metadata
    import importlib.util
    tools = {}
    for name in ("nvcc", "cuobjdump"):
        try:
            tools[name] = tool_entry(cuda_tool(name, TOOL_OVERRIDES.get(name)))
        except ValueError as exc:
            tools[name] = {"path": None, "build": None, "sha256": None, "refused": str(exc)}
    nvcc = tools["nvcc"]["path"]
    top = os.path.dirname(os.path.dirname(nvcc)) if nvcc else ROOT
    tools.update({child: tool_entry(path, build=child not in UNBUILT)
                  for child, path in nvcc_children(top).items()})
    from rsi_core import nvdisasm
    try:
        tools["nvdisasm"] = tool_entry(nvdisasm.path())
    except nvdisasm.Unavailable as exc:
        tools["nvdisasm"] = {"path": None, "build": None, "sha256": None, "refused": str(exc)}
    profiles = {}
    bins = [os.path.join(ROOT, "bin")] + [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    for d in dict.fromkeys(os.path.realpath(b) for b in bins):
        prof = os.path.join(d, "nvcc.profile")
        if os.path.isfile(prof):
            profiles[d] = tool_entry(prof, build=False)["sha256"]
    wheels = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if name.startswith(_WHEEL_PREFIXES):
            wheels[name] = dist.version
    bundled = {}
    try:
        spec = importlib.util.find_spec("triton")
    except (ImportError, ValueError):
        spec = None
    for loc in (spec.submodule_search_locations or []) if spec else []:
        for name in ("ptxas", "cuobjdump", "nvdisasm"):
            p = os.path.join(loc, "backends", "nvidia", "bin", name)
            if os.path.isfile(p):
                bundled[f"triton/{name}"] = tool_entry(p)
    gcc = os.environ.get("NVCC_CCBIN") or shutil.which("gcc")
    return {
        "epoch": EPOCH, "version": VERSION, "root": ROOT, "ptx_isa": PTX_ISA,
        "oracle_version": ORACLE_VERSION, "tools": dict(sorted(tools.items())),
        "env": {k: os.environ.get(k) for k in SELECTOR_ENV},
        "nvcc_profiles": profiles, "wheels": dict(sorted(wheels.items())), "bundled": bundled,
        "ccache": shutil.which("ccache"),
        "host_compiler": os.path.realpath(gcc) if gcc and os.path.exists(gcc) else gcc,
    }


def build_id() -> str:
    """The toolkit a cache key names beside its tools' bytes: the epoch, its build and root, or the
    pinned split's compiler and oracle builds."""
    if EPOCH is not None:
        return f"epoch {EPOCH}: {VERSION} at {ROOT}"
    return f"split: compilers {VERSION} at {ROOT}, oracle {ORACLE_VERSION}"


def check(rec: dict | None = None, *, digests: bool = False) -> list[str]:
    """What makes a toolkit record (:func:`record`, or one a build stored) mixed or ambient; empty
    when every tool is one build from one root, or the pinned split's two (``python3 -m rsi_core
    toolkit``). Under an epoch each tool must lie in the root, and the selectors that would reach
    another install (an NVRTC wheel or library outside the root, CPATH and the rest, another
    install's libraries on LD_LIBRARY_PATH) are refused. ``digests`` also holds each tool's
    recorded sha256 to its file now, for a record a build stored."""
    rec = record() if rec is None else rec
    problems = []
    want = VERSION.split("rc")[0]
    for name, t in rec["tools"].items():
        if t["path"] is None:
            problems.append(f"{name}: {t.get('refused') or 'not found'}")
            continue
        if name not in ("nvdisasm", *UNBUILT) and t["build"] != want:
            problems.append(f"{name} {t['path']} prints build {t['build']}, not VERSION {want}")
        if name == "nvdisasm" and t["build"] != ORACLE_VERSION:
            problems.append(f"nvdisasm {t['path']} prints build {t['build']}, not ORACLE_VERSION {ORACLE_VERSION}")
        if EPOCH is not None and epoch_refusal(t["path"], name):
            problems.append(epoch_refusal(t["path"], name))
        if digests and tool_entry(t["path"], build=False)["sha256"] != t["sha256"]:
            problems.append(f"{name} {t['path']} is not the file the record names (sha256 differs)")
    env = rec.get("env") or {}
    for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        if env.get(k):
            problems.append(f"{k} is set, and it changes every nvcc command line")
    if EPOCH is not None:
        problems += [f"{k} is set, and it changes what nvcc's host compiler includes or links"
                     for k in EPOCH_UNSET_ENV if env.get(k)]
        if (env.get("KBOX_NVRTC_SOURCE") or "").strip().lower() == "wheel":
            problems.append("KBOX_NVRTC_SOURCE=wheel loads a pip wheel's NVRTC, not the root's")
        if env.get("KBOX_NVRTC_LIB") and not _in_root(env["KBOX_NVRTC_LIB"]):
            problems.append(f"KBOX_NVRTC_LIB={env['KBOX_NVRTC_LIB']} lies outside toolkit epoch "
                            f"{EPOCH}'s root {ROOT}")
        problems += [f"LD_LIBRARY_PATH names another CUDA install's libraries ({d})"
                     for d in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep)
                     if d and other_cuda_dir(d)]
    return problems


# ---- the first compile's release -------------------------------------------------------------------

#: The releases a person may pick for the first compile, nvcc's or NVRTC's, each with the build we
#: tested (NVIDIA's newest redist of that release on 2026-12-10). Only that compile moves: nvdisasm,
#: cuobjdump, the parsers and the scheduler stay on VERSION, because a newer tool reads an older
#: release's cubin. Another build of a listed release compiles too, and
#: every cache keys on the binary that ran. RELEASE resolves exactly as it always has.
FRONTENDS = {"13.0": "13.0.88", "13.1": "13.1.115", "13.2": "13.2.86", "13.3": "13.3.73",
             "13.4": "13.4.92", "13.5": "13.5.37"}
#: ``KG_CUDA_ROOTS=13.0=/opt/cuda-13.0,13.1=/opt/cuda-13.1`` names where a release is installed; a
#: release it does not name is looked for at ``/usr/local/cuda-X.Y``, NVIDIA's own install path.
ROOTS_ENV = "KG_CUDA_ROOTS"
DEFAULT_ROOT = "/usr/local/cuda-{}"
#: ``KG_CUDA_ROOTS_ONLY=1`` offers no older release that KG_CUDA_ROOTS does not name, so the machine's own
#: /usr/local/cuda-X.Y installs stay out: a self-hosted studio sets it (_kg_common.child_env), because its people
#: compile with its release's toolkit and only the toolkits its owner names.
ROOTS_ONLY_ENV = "KG_CUDA_ROOTS_ONLY"


class FrontendRefused(ValueError):
    """A release that cannot compile here, as the one sentence a person reads."""


def frontend_releases() -> tuple[str, ...]:
    """The releases this process may compile with: every FRONTENDS row up to RELEASE, since the tools
    after the first compile are RELEASE's and read only an older or equal release's cubin, or under an
    epoch its own release alone, because an epoch runs one root's tools."""
    if EPOCH is not None:
        return (RELEASE,)
    older = tuple(r for r in FRONTENDS if numeric_version(r) < numeric_version(RELEASE))
    if os.environ.get(ROOTS_ONLY_ENV) == "1":
        try:
            named = _named_roots()
        except FrontendRefused:            # a malformed KG_CUDA_ROOTS offers nothing it might have meant
            named = {}
        older = tuple(r for r in older if r in named)
    return older + (RELEASE,)


def _named_roots() -> dict[str, str]:
    """KG_CUDA_ROOTS as ``{release: path}``. A malformed entry or a release we do not offer is
    refused, never skipped, so a typo cannot quietly send a release to /usr/local."""
    out: dict[str, str] = {}
    for entry in filter(None, (e.strip() for e in os.environ.get("KG_CUDA_ROOTS", "").split(","))):
        release, sep, path = entry.partition("=")
        release, path = release.strip(), path.strip()
        if not sep or release not in FRONTENDS or not os.path.isabs(path):
            raise FrontendRefused(f"{ROOTS_ENV} has an entry that is not <release>=<absolute path> for a "
                                  f"release of {', '.join(FRONTENDS)}")
        out[release] = path
    return out


def _safe_stat(st: os.stat_result) -> bool:
    """An entry of an install: owned by root or this user, and writable by nobody else."""
    return st.st_uid in (0, os.getuid()) and not st.st_mode & 0o022


def open_to_others(path: str, st: os.stat_result) -> bool:
    """Whether group or others may write the folder at ``path`` (``st`` is its lstat), other than a sticky
    root-owned one (/tmp), where only an entry's owner may move or replace it. The one place a folder's
    mode is judged, so a test whose temp folder sits under a shared 775 one replaces it for the folders
    above that temp folder alone (core/tests/test_toolkit_frontends.py), never the check itself."""
    return bool(st.st_mode & 0o022) and not (st.st_mode & stat.S_ISVTX and st.st_uid == 0)


def folder_others_may_write(path: str) -> str | None:
    """The first folder at or above ``path`` (from its nearest existing folder up) that group or others
    may write, so an install there would be refused, or None. scripts/install_cuda_release.py asks
    before it downloads anything."""
    path = os.path.realpath(path)
    while not os.path.lexists(path):
        path = os.path.dirname(path)
    while True:
        if open_to_others(path, os.lstat(path)):
            return path
        if path == os.path.dirname(path):
            return None
        path = os.path.dirname(path)


def _unreadable(exc: OSError) -> None:
    raise exc


#: How many links one path may pass through before it is refused as a loop, as the kernel's own limit.
MAX_LINK_HOPS = 40


def _ancestors(path: str) -> frozenset:
    """Every folder above ``path``, ``/`` included."""
    out, parent = set(), os.path.dirname(path)
    while parent not in out:
        out.add(parent)
        parent = os.path.dirname(parent)
    return frozenset(out)


def _resolve_judged(path: str, judged: dict, trusted: frozenset) -> str | None:
    """``path`` (absolute) resolved as the kernel resolves it, one name at a time through every link
    wherever it sits, or None when someone other than root or this user could change where it leads:
    a folder on the way that group or others may write (:func:`open_to_others`) or that belongs to
    another user, an entry of a sticky folder that belongs to another user, who may replace it, or a
    loop. The owner of a folder in ``trusted`` (those above the install) is not judged, so an admin
    account that owns /mnt is trusted like root. The end itself is not
    judged; when it is missing, the rest of the path is joined on unresolved. ``judged`` keeps each
    folder's verdict for one ``trusted``."""
    real, rest, hops = "/", path.split("/")[::-1], 0
    while rest:
        name = rest.pop()
        if name in ("", "."):
            continue
        if name == "..":
            real = os.path.dirname(real)
            continue
        if real not in judged:
            st = os.lstat(real)
            judged[real] = (not open_to_others(real, st) and (real in trusted or st.st_uid in (0, os.getuid())),
                            bool(st.st_mode & stat.S_ISVTX))
        closed, sticky = judged[real]
        if not closed:
            return None
        entry = os.path.join(real, name)
        try:
            st = os.lstat(entry)
        except FileNotFoundError:
            return os.path.join(entry, *rest[::-1])
        if sticky and st.st_uid not in (0, os.getuid()):
            return None
        if stat.S_ISLNK(st.st_mode):
            hops += 1
            if hops > MAX_LINK_HOPS:
                return None
            target = os.readlink(entry)
            rest.extend(target.split("/")[::-1])
            if target.startswith("/"):
                real = "/"
        else:
            real = entry
    return real


def _missing_safe(path: str) -> bool:
    """Whether nobody else may create ``path``, a link's missing target: its nearest existing folder is
    root's or this user's and writable by nobody else. A sticky /tmp is not, since anyone may make a
    new entry there."""
    parent = os.path.dirname(path)
    while not os.path.lexists(parent):
        parent = os.path.dirname(parent)
    st = os.stat(parent)
    return stat.S_ISDIR(st.st_mode) and _safe_stat(st)


#: More entries than any CUDA install holds (NVIDIA's full 13.4 toolkit has about 4,000): a root with
#: more, such as a conda env, is refused unwalked, because the serve's main process walks it.
MAX_INSTALL_ENTRIES = 50_000


def _tree_problem(root: str) -> str | None:
    """Why someone other than root or this user could change what a compile from ``root`` runs or reads,
    as the end of a sentence, or None. Every folder and file in the install, and through every link the
    file it leads to or the whole folder, must be owned by root or this user and writable by nobody
    else, and every path to them must pass :func:`_resolve_judged`; a link to nothing must point where
    nobody else may create it. One walk."""
    unsafe = "may be changed by another user, so it is not used"
    judged: dict = {}
    trusted = _ancestors(root)
    walked: list = []
    todo = [root]
    entries = 0
    try:
        while todo:
            top = todo.pop()
            if any(os.path.commonpath([top, w]) == w for w in walked):
                continue
            walked.append(top)
            if _resolve_judged(top, judged, trusted) != top or not _safe_stat(os.lstat(top)):
                return unsafe
            for folder, dirs, files in os.walk(top, onerror=_unreadable):   # a folder it cannot list is unsafe
                entries += len(dirs) + len(files)
                if entries > MAX_INSTALL_ENTRIES:
                    return (f"holds more than {MAX_INSTALL_ENTRIES:,} files, which no CUDA install does, "
                            "so it is not used")
                for name in dirs + files:
                    path = os.path.join(folder, name)
                    st = os.lstat(path)
                    if not stat.S_ISLNK(st.st_mode):
                        if not _safe_stat(st):
                            return unsafe
                        continue
                    end = _resolve_judged(path, judged, trusted)
                    if end is None:
                        return unsafe
                    if not os.path.lexists(end):
                        if not _missing_safe(end):
                            return unsafe
                    elif any(os.path.commonpath([end, w]) == w for w in walked + todo):
                        continue                                    # judged by a walk
                    elif os.path.isdir(end):
                        todo.append(end)                            # a folder outside: walked whole
                    elif not _safe_stat(os.stat(end)):
                        return unsafe
    except OSError:
        return unsafe
    return None


#: What nvcc must find in an install, or its nvcc.profile would search PATH for it and a "Built with
#: nvcc 13.0" would run another release's program. nvprune and tileiras are left out: no first compile
#: runs them and NVIDIA's 13.0 to 13.4 redist archives hold neither.
REQUIRED_CHILDREN = ("cicc", "ptxas", "fatbinary", "nvlink", "cudafe++", "bin2c")


def install_problem(release: str, root: str) -> str | None:
    """Why the CUDA install at ``root`` (a real path) may not compile for ``release``, as the end of a
    sentence that starts "CUDA <release> on this server", or None: a missing program nvcc runs, anything
    in or above it another user may change (:func:`_tree_problem`), or an nvcc that prints another
    release. Also run by scripts/install_cuda_release.py on what it installs."""
    missing = [c for c, p in nvcc_children(root).items() if c in REQUIRED_CHILDREN and p is None]
    if missing:
        return f"is incomplete (it has no {', '.join(missing)})"
    out = [rel for rel in ("bin/nvcc", *(os.path.join(d, c) for c in NVCC_CHILDREN for d in _NVCC_DIRS))
           if os.path.lexists(os.path.join(root, rel))
           and os.path.commonpath([root, os.path.realpath(os.path.join(root, rel))]) != root]
    if out:
        return f"is not whole ({out[0]} leads out of it, so it would run another install's program)"
    why = _tree_problem(root)
    if why is not None:
        return why
    build = tool_version(os.path.join(root, "bin", "nvcc"))
    if build is None or ".".join(build.split(".")[:2]) != release:
        return f"is another release (its nvcc prints {build or 'nothing'})"
    _FRONTEND_BUILD[root] = build
    return None


#: install_problem's verdict by (release, root, the root folder's and nvcc's identity): (why or None,
#: when). The walk and nvcc's run happen once per process; a refusal is judged again after
#: FRONTEND_RETRY_S, so a timeout on a loaded box does not disable a release for good, and a broken
#: install starts no nvcc on every status read.
_FRONTEND_SEEN: dict[tuple, tuple] = {}
_FRONTEND_BUILD: dict[str, str] = {}
FRONTEND_RETRY_S = 600.0


def _named_root(release: str) -> str:
    """Where ``release`` is installed here, as a real path: KG_CUDA_ROOTS's entry, else
    /usr/local/cuda-X.Y. Raises FrontendRefused for a malformed KG_CUDA_ROOTS."""
    return os.path.realpath(_named_roots().get(release) or DEFAULT_ROOT.format(release))


def frontend_root(release: str) -> str | None:
    """The CUDA install whose nvcc, ptxas, headers and NVRTC compile for a person who picked
    ``release``, as a real path; None for RELEASE, which keeps today's resolution untouched. Raises
    FrontendRefused, naming the release, when we do not offer it, when it is not installed where
    KG_CUDA_ROOTS or /usr/local/cuda-X.Y says, or when :func:`install_problem` finds it unfit."""
    if release == RELEASE:
        return None
    if release not in frontend_releases():
        raise FrontendRefused(f"CUDA {release} is not a release this server compiles with "
                              f"({', '.join(frontend_releases())})")
    root = _named_root(release)
    nvcc = os.path.join(root, "bin", "nvcc")
    if not _runnable(nvcc):
        raise FrontendRefused(f"CUDA {release} is not installed on this server")
    top, st = os.stat(root), os.stat(nvcc)
    key = (release, root, top.st_dev, top.st_ino, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    why, when = _FRONTEND_SEEN.get(key, (None, None))
    if when is None or (why is not None and time.monotonic() - when > FRONTEND_RETRY_S):
        why = install_problem(release, root)
        _FRONTEND_SEEN[key] = (why, time.monotonic())
    if why is not None:
        raise FrontendRefused(f"CUDA {release} on this server {why} (it is checked again after "
                              f"{FRONTEND_RETRY_S / 60:.0f} minutes)")
    return root


def named_frontends() -> dict[str, str]:
    """``{release: root}`` of every release other than RELEASE whose nvcc is where KG_CUDA_ROOTS or
    /usr/local/cuda-X.Y says, as real paths, for the roots a compile's sandbox may read and run from.
    Only the root and the folders above it are judged (:func:`_resolve_judged`), never the tree, so a
    build on the pinned release walks no install: a grant runs nothing by itself, and what runs from an
    install is judged whole by :func:`frontend_root` before any compile that picks it."""
    out: dict[str, str] = {}
    for release in frontend_releases():
        if release == RELEASE:
            continue
        try:
            root = _named_root(release)
            if (_runnable(os.path.join(root, "bin", "nvcc"))
                    and _resolve_judged(root, {}, _ancestors(root)) == root
                    and _safe_stat(os.lstat(root))):
                out[release] = root
        except FrontendRefused:
            return {}
        except OSError:
            continue
    return out


def frontend_build(release: str) -> str | None:
    """The ``X.Y.Z`` build of ``release``'s nvcc here (VERSION for RELEASE), or None when it is
    refused."""
    try:
        root = frontend_root(release)
    except FrontendRefused:
        return None
    return VERSION if root is None else _FRONTEND_BUILD.get(root)


#: The releases whose crt/math_functions.h declares rsqrt and rsqrtf without the noexcept that glibc
#: 2.41 and later give them, so their nvcc refuses every file on such a host ("exception
#: specification is incompatible"); 13.2 changed the header. :func:`host_math_shim` gives them a copy
#: of the host's bits/mathcalls.h without that one declaration (CUDA's header declares both itself),
#: found first through -isystem; NVIDIA's files stay as shipped. Measured on glibc 2.43, 2026-12-10:
#: with the shim 13.0 and 13.1 build CUB, Thrust and cooperative-groups code, and 13.2's and 13.5's
#: cubins are the same bytes with or without it.
RSQRT_CLASH = ("13.0", "13.1")
_RSQRT_DECL = b"__MATHCALL_VEC (rsqrt,,"
_SHIM_SEEN: dict[str, tuple] = {}


def _host_mathcalls() -> str:
    """The host's glibc math declarations, which math.h includes as <bits/mathcalls.h>."""
    return f"/usr/include/{os.uname().machine}-linux-gnu/bits/mathcalls.h"


def host_math_shim(release: str) -> str | None:
    """The include directory ``release``'s nvcc must search first on this host, or None when it needs
    none: a release outside RSQRT_CLASH, or a host whose glibc declares no rsqrt. The directory lives
    in this user's :func:`link_base` (mode 700), named by the host file's sha256, so a glibc update
    makes a new one, and is trusted only while its file holds exactly the expected bytes."""
    import hashlib
    if release not in RSQRT_CLASH:
        return None
    host = _host_mathcalls()
    try:
        st = os.stat(host)
        seen = _SHIM_SEEN.get(host)
        if seen is None or seen[0] != (st.st_ino, st.st_size, st.st_mtime_ns):
            with open(host, "rb") as fh:
                data = fh.read()
            kept = b"".join(ln for ln in data.splitlines(keepends=True)
                            if not ln.lstrip().startswith(_RSQRT_DECL))
            seen = _SHIM_SEEN[host] = ((st.st_ino, st.st_size, st.st_mtime_ns), data, kept)
    except OSError:
        return None
    _stamp, data, kept = seen
    if len(kept) == len(data):
        return None
    base = link_base()
    shim = os.path.join(base, f"glibc-shim-{hashlib.sha256(data).hexdigest()[:16]}")
    target = os.path.join(shim, "bits", "mathcalls.h")

    def ready() -> bool:
        try:
            with open(target, "rb") as fh:
                return _own_dir(base) and fh.read() == kept
        except OSError:
            return False
    if not ready():
        try:
            os.makedirs(base, mode=0o700, exist_ok=True)
            if _own_dir(base):
                from rsi_core.io import atomic_write_bytes
                # whole or not at all; a racing process writes the same bytes
                atomic_write_bytes(target, kept, mkdir=True)
        except OSError:
            pass
    return shim if ready() else None


def other_cuda_dir(path: str, root: str | None = None) -> bool:
    """Whether ``path`` lies in a CUDA install (``.../cuda-X.Y[.Z]/...`` or ``/usr/local/cuda``) other
    than ``root`` (the epoch's by default), by its real path."""
    real, top = os.path.realpath(path), os.path.realpath(root or ROOT)
    in_root = os.path.commonpath([top, real]) == top
    return bool(re.search(r"/cuda(-\d+\.\d+(\.\d+)?)?(/|$)", real)) and not in_root
