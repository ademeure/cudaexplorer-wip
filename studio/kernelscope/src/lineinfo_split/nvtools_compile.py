"""Compiling CUDA on the host (nvtools.py:compile_cubin, compile_ptx and compile_parse_ptx): the toolchain's
paths and environment, the watch on nvcc's front end and its release, the scratch directories, the argv and
flags of a compile, the ptxas step and the inline PTX line edit between nvcc -ptx and ptxas, and the NVRTC
route. nvtools.py re-exports every name here.

Tests patch names on nvtools.py, so the code here reads each name a test patches, _record_compiled (which
nvtools.py keeps) and _ERROR_LINE (nvtools_deps.py imports this module, so a direct import back would be
circular) through :func:`_nv` when it runs.
"""
from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from rsi_core import forksafe
from rsi_core import io as _rio
from rsi_core import nvdisasm as _nvd
from rsi_core import toolkit
from rsi_core.proc import data_capped_argv, descendants, tool_env

from . import box_level, libraries, operation_budget as budget_clock, stages, toolbox
from .names import SHELL_LIVE
from .nvtools_disasm import _open_regular
from .nvtools_parse import PtxInsn, parse_ptx


def _nv():
    """nvtools.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import nvtools
    return nvtools


CUDA_BIN = os.environ.get("CUDA_BIN", "/usr/local/cuda/bin")


def _tool_env():
    """The allowlisted environment every compile-like child of posted code runs under: the
    toolchain's own vars, never the serve's credentials (rsi_core.proc.tool_env)."""
    return tool_env()


def _repo_tool_env(extra=None, *, extra_allow=(), extra_prefixes=()):
    """The environment of a child that runs the repo's own tools on the serve's data (sass_vtrace,
    the tutorial build): the toolchain allowlist plus every name sass-isa and rsi_core read (their
    rows of rsi_core's env registry: the scheduler bundle and laws, resolver overrides) and the
    interpreter's own settings (PYTHON*, its venv), and never a serve credential (tool_env)."""
    from rsi_core.env import registry
    names = [n for n, v in registry().items() if {"sass-isa", "core"} & set(v.unit.split(","))]
    return tool_env(extra=extra, extra_allow=[*names, "VIRTUAL_ENV", *extra_allow],
                    extra_prefixes=("PYTHON", *extra_prefixes))


#: The tools of the first compile, which follow the release a person picked (nvrtc_path.active_release);
#: every other tool (nvdisasm, cuobjdump) stays on the pinned toolkit, which reads any release's cubin.
FIRST_COMPILE_TOOLS = ("nvcc", "ptxas")


def tool_path(name: str) -> str:
    """``$CUDA_BIN/<name>`` when it exists, else the bare name. The oracle (nvdisasm) of another CUDA
    release yields to the oracle release's (rsi_core.toolkit.prefer_oracle). Under a toolkit epoch it
    is the epoch root's ``bin/<name>`` whatever $CUDA_BIN says, so a missing tool fails by that name
    and nothing ambient is run. A first-compile tool of a build on another release than
    toolkit.RELEASE is that release's install's (rsi_core.toolkit.frontend_root), and one that is not
    installed raises toolkit.FrontendRefused, which names it."""
    if name in FIRST_COMPILE_TOOLS:
        from . import nvrtc_path
        root = toolkit.frontend_root(nvrtc_path.active_release())
        if root is not None:
            return os.path.join(root, "bin", name)
    if toolkit.EPOCH is not None:
        p = os.path.join(toolkit.ROOT, "bin", name)
        why = toolkit.epoch_refusal(p, name) if os.path.exists(p) else None
        if why:
            raise ValueError(why)
        return p
    p = os.path.join(_nv().CUDA_BIN, name)
    if not os.path.exists(p):
        return name
    if name not in toolkit.ORACLE_TOOLS:
        return p
    # another release's oracle with none installed: the bare name, so the door decides and refuses
    return toolkit.prefer_oracle(p, name) or name



def _record_nvcc_tool_times(csv_path: str) -> None:
    """Fold nvcc's ``--time`` CSV into the stage ledger as nvcc:preproc/cicc/ptxas rows."""
    try:
        with open(csv_path) as f:
            for ln in f:
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) < 3 or parts[-1] != "ms":
                    continue
                phase = parts[1]
                try:
                    ms = float(parts[-2])
                except ValueError:
                    continue
                if "preprocessing" in phase:
                    stages.add("nvcc:preproc", ms)
                elif phase == "cicc":
                    stages.add("nvcc:cicc", ms)
                elif phase == "ptxas":
                    stages.add("nvcc:ptxas", ms)
    except Exception:
        pass


# nvcc reads every project path in its preprocessor, then resolves the input's realpath for
# cicc's --orig_src_path_name, and only then starts cicc; cicc, ptxas and nvcc itself touch no
# project path after that (strace of CUDA 13.4 -cubin, preprocessor reads and the readlinks
# before cicc's execve, nothing after). A tool from this set running means the front end is done.
_PAST_FRONT_END = frozenset({"cicc", "ptxas", "nvlink", "fatbinary"})


def can_watch_front_end() -> bool:
    """Whether /proc lists a process's children, which _FrontEndWatch needs."""
    return os.path.exists("/proc/self/task/%d/children" % threading.get_native_id())


# The nvcc releases that premise was observed on (strace of 13.4.92 and of 13.5.37,
# -cubin with a project -I header: no project path is opened after cicc's execve).
# Any other release compiles the proof's two sides one after the other until someone checks it.
FRONT_END_VERIFIED_RELEASES = ("13.4", "13.5")
_NVCC_RELEASE: Dict[tuple, Optional[str]] = {}


def nvcc_release() -> Optional[str]:
    """The ``X.Y`` release ``nvcc --version`` reports, or None; asked once per binary."""
    path = _nv().tool_path("nvcc")
    try:
        st = os.stat(shutil.which(path) or path)
    except OSError:
        return None
    key = (path, st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in _NVCC_RELEASE:
        rel = None
        try:
            out = subprocess.run([path, "--version"], capture_output=True, text=True,
                                 timeout=30, env=_tool_env())
            m = re.search(r"release (\d+\.\d+)", out.stdout or "")
            rel = m.group(1) if m and out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            pass
        _NVCC_RELEASE[key] = rel
    return _NVCC_RELEASE[key]


def _past_front_end(pid: int) -> bool:
    for k in descendants(pid)[:64]:
        try:
            with open("/proc/%d/comm" % k) as f:
                if f.read().strip() in _PAST_FRONT_END:
                    return True
        except OSError:
            continue
    return False


class _FrontEndWatch:
    """Polls a running nvcc's process tree and sets ``event`` once one of its tools past the
    front end runs. A compile that returns first never sets it (one that failed in its front end
    must not flip a link): its waiter watches the compile's own completion too."""

    def __init__(self, event: threading.Event):
        self.event = event
        self._done = threading.Event()

    def start(self, proc) -> None:
        if _nv().can_watch_front_end():
            threading.Thread(target=self._run, args=(proc.pid,), name="lis-nvcc-front-end",
                             daemon=True).start()

    def _run(self, pid: int) -> None:
        while not self._done.is_set() and not self.event.is_set():
            if _past_front_end(pid):
                self.event.set()
                return
            self._done.wait(0.005)

    def stop(self) -> None:
        self._done.set()


#: the private output directory of a host compile, beside its output (_compile_cubin_host)
NVCC_SCRATCH_PREFIX = toolbox.SCRATCH_TMP_PREFIX
#: the names scratch_dir gives (a host compile's, then trace_scan's value-trace and preprocessed-view
#: --keep-dirs, then source_preprocessed's own directory around the latter); the serve's kill of an op
#: worker removes a directory of one of these names only while that worker holds it open
#: (worker_pool._held_scratch)
SCRATCH_PREFIXES = (NVCC_SCRATCH_PREFIX, "keep-", "pp-", "sp-")


#: how deep empty_dir goes: a compile's scratch is two levels deep (the --keep-dir inside it)
SCRATCH_DEPTH = 16


def empty_dir(dfd: int, depth: int = 0) -> bool:
    """Remove everything inside the directory open at ``dfd``, never following a symlink -> whether
    it is empty now. Each entry is opened as a directory first: what opens is walked through that
    descriptor and its name removed only while it still names that directory; what is not a directory
    (or is a symlink) loses its name. Whatever is inside the directory when the walk opens it goes,
    including anything moved into it, which for a scratch_dir takes a rename into KernelScope's private
    (0700) directory by the serve's own uid. Never raises: what it cannot remove, or finds nested past
    SCRATCH_DEPTH, stays."""
    import errno
    try:
        with os.scandir(dfd) as it:
            names = [e.name for e in it]
    except OSError:
        return False
    empty = True
    for name in names:
        try:
            sub = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
        except OSError as e:
            try:
                if e.errno not in (errno.ENOTDIR, errno.ELOOP):
                    raise
                os.unlink(name, dir_fd=dfd)
            except OSError:
                empty = False
            continue
        try:
            if depth < SCRATCH_DEPTH and empty_dir(sub, depth + 1) and \
                    os.path.samestat(os.fstat(sub), os.lstat(name, dir_fd=dfd)):
                os.rmdir(name, dir_fd=dfd)
            else:
                empty = False
        except OSError:
            empty = False
        finally:
            os.close(sub)
    return empty


def _reopen_dir(fd: int, flags: int = os.O_RDONLY) -> int:
    """Another descriptor on the very directory ``fd`` names (an O_PATH one cannot be listed, and a
    readable one is no claim), opened through /proc's link to that inode, never through its name."""
    return os.open("/proc/self/fd/%d" % fd, flags | os.O_DIRECTORY)


@contextlib.contextmanager
def scratch_dir(prefix: str, parent: str):
    """A private directory (mkdtemp) that this process holds open, with an O_PATH descriptor, for as
    long as it exists, removed on exit. That hold is what claims it: a killed op worker never reaches
    the exit, so the serve removes the scratch directories the frozen worker holds this way
    (worker_pool._held_scratch). Nothing else in an op worker's own process opens a directory O_PATH
    (include_jail's O_PATH opens run in the jailed NVRTC children), so a scandir or walk that happens
    to have a scratch-named directory open lends it no claim, and no name, marker file or command line
    can make one.

    The claim goes only on what mkdtemp made: the directory is first opened readable (no claim),
    checked to be empty, of this uid and closed to group and others, and only then held O_PATH through
    that same descriptor; anything else refuses the build (something replaced it at its name) and
    nothing is claimed or removed. On exit the contents go through the held inode (empty_dir) and the
    name only while it still names that inode, so whatever was moved into the name meanwhile stays,
    unless it is an empty directory moved in between that check and the rmdir. A kill between the
    mkdtemp and the hold leaves this one directory behind. Without /proc's links (no O_PATH, or no
    /proc/self/fd) the readable descriptor is kept instead: the build runs as before, a killed worker
    leaves the directory, and the exit removes it by name while the name still holds it."""
    if not prefix.startswith(SCRATCH_PREFIXES):
        raise ValueError("scratch_dir: %r is not one of SCRATCH_PREFIXES" % prefix)
    import stat
    path = tempfile.mkdtemp(prefix=prefix, dir=parent)
    # mkdtemp's own 0700 directory always opens: a failure means something else is at the name now,
    # which is left alone
    dfd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        st = os.fstat(dfd)
        if os.listdir(dfd) or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise OSError("scratch_dir: %s is not the empty private directory mkdtemp made "
                          "(something replaced it at its name); nothing was claimed" % path)
    except BaseException:
        os.close(dfd)
        raise
    fd, claimed = dfd, False
    if getattr(os, "O_PATH", 0):
        try:
            fd, claimed = _nv()._reopen_dir(dfd, os.O_PATH), True
            os.close(dfd)
        except OSError:
            pass                        # no /proc/self/fd: keep the unclaimed readable hold
    try:
        yield path
    finally:
        try:
            rfd = _nv()._reopen_dir(fd) if claimed else os.dup(fd)
        except OSError:
            rfd = None
        try:
            if rfd is not None:
                if empty_dir(rfd) and os.path.samestat(os.fstat(rfd), os.lstat(path)):
                    os.rmdir(path)
            elif os.path.samestat(os.fstat(fd), os.lstat(path)):
                shutil.rmtree(path, ignore_errors=True)     # no /proc now: by name, as before
        except OSError:
            pass
        finally:
            if rfd is not None:
                os.close(rfd)
        os.close(fd)                    # held until the directory is gone


# gcc, which nvcc runs to preprocess, quotes the source line a diagnostic points at from the file a
# line marker names, so a posted `#line 1 "<path>"` before an #error or a #warning would put a line
# of any file the compiler may read into the stderr a caller receives. This turns the quote (and
# the line numbers beside it) off.
GCC_NO_QUOTED_LINE = "-fno-diagnostics-show-caret"
# nvcc's own front end and NVRTC quote the line of the text they compiled, every header included, so
# an error a person makes fall inside a toolkit header printed that header's line. This turns their
# quote off (nvcc and NVRTC take the same spelling), and the serve puts back the lines a reader may
# see (requote.py).
NO_QUOTED_LINE = "--brief-diagnostics=true"


#: the environment variables nvcc reads around every command line, in the order it applies them
NVCC_ENV_FLAGS = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")


def env_flags() -> Dict[str, List[str]]:
    """``{variable: its flags}`` of NVCC_ENV_FLAGS in this process's environment (an unparsable value
    counts as empty)."""
    out = {}
    for var in NVCC_ENV_FLAGS:
        try:
            out[var] = shlex.split(os.environ.get(var) or "")
        except ValueError:
            out[var] = []
    return out


def applied_flags(flags, env: Optional[Dict[str, List[str]]] = None) -> Optional[List[str]]:
    """``flags`` as nvcc applies them: NVCC_PREPEND_FLAGS before them and NVCC_APPEND_FLAGS after them
    (``env``, :func:`env_flags`'s shape; this process's by default), or None when ``flags`` is not a list.
    A build's math record and its inline SASS notes read its math from this."""
    if not isinstance(flags, (list, tuple)):
        return None
    env = env_flags() if env is None else env
    return list(env.get("NVCC_PREPEND_FLAGS") or []) + list(flags) + list(env.get("NVCC_APPEND_FLAGS") or [])


def server_flags() -> List[str]:
    """What the server puts after a person's own flags on every nvcc command line that reads
    posted source, so that it wins: the shipped libraries' ``-isystem`` directories, then
    :data:`GCC_NO_QUOTED_LINE` for gcc and :data:`NO_QUOTED_LINE` for the front end."""
    return (libraries.system_flags() + ["-Xcompiler", GCC_NO_QUOTED_LINE, NO_QUOTED_LINE]
            + host_shim_flags())


def host_shim_flags() -> List[str]:
    """``-isystem <dir>`` when the release of this compile needs the host's math header without its
    rsqrt declaration (rsi_core.toolkit.host_math_shim), else nothing, so every other release's
    command line is the one it always was."""
    from . import nvrtc_path
    shim = toolkit.host_math_shim(nvrtc_path.active_release())
    return ["-isystem", shim] if shim else []


def shell_live_path(*paths) -> Optional[str]:
    """Why nvcc must not be started on these paths, or None. nvcc quotes each path into the shell lines it
    runs its steps by, so a file name holding ``$(...)`` would run a command. A posted name cannot hold one
    (serve/validate.py:_relpath_error); this is the last gate, before any nvcc starts, for a name that reached
    the disk another way, such as a workspace pack's import or an owner's own file. The reason names the file but
    never a folder above it, which may be a host's own."""
    for path in paths:
        parts = os.fspath(path).split(os.sep)
        for k, part in enumerate(parts):
            hit = next((c for c in SHELL_LIVE if c in part), None)
            if hit is not None:
                said = "a line end" if hit in "\n\r" else f"a {hit!r}"
                where = f"the name {part!r}" if k == len(parts) - 1 else f"a folder above {parts[-1]!r}"
                return (f"{where} holds {said}, which nvcc's own shell would read, so nvcc was not started; "
                        "rename it to a plain name")
    return None


#: nvcc's header-search options, long forms first, whose values nvcc splits at commas; ``-I`` and ``-include`` also
#: take an attached value. Every channel's include folder is held to header_value_problem (trace_scan's flags, which
#: also refuse an '@' anywhere, the value trace's preprocess, and the final command line of every nvcc start,
#: nvcc_argv_refusal).
HEADER_SEARCH = ("--include-path", "--system-include", "--pre-include", "-isystem", "-include", "-I")


def header_value_problem(v: Optional[str]) -> Optional[str]:
    """Why ``v`` cannot be a header-search value, or None: a comma (nvcc would read a second path), a leading '-' or
    '@' after nvcc trims blanks (an option or an options file), a shell or quote character, or an all-blank value
    (nvcc drops it with its flag). An '@' further in, as in a work folder ``build@2``, is a plain character to nvcc."""
    if not v or not v.strip():
        return "no value"
    if "," in v:
        return "a comma"
    if v.strip()[0] in "-@":
        return f"a leading {v.strip()[0]!r}"
    hit = next((c for c in SHELL_LIVE if c in v), None)     # a blank inside the quotes is inert
    if hit is not None:
        return "a newline" if hit in "\n\r" else f"a {hit!r}"
    return None


def search_options(args, lenient: bool = True):
    """``args`` read as nvcc reads its options, for every reader of a build's header-search paths:
    depscache.nvcc_options over HEADER_SEARCH and the options whose spaced value is another tool's flag, a file or a
    macro (nvtools_deps._PASS_ON), so ``-Xcompiler -I/x,-Wall`` and ``-D -Ia,b`` each hold one value and no search
    folder. ``lenient`` passes a non-string argument through rather than raising TypeError."""
    from .depscache import nvcc_options      # local: depscache reaches nvtools, which imports this module
    from .nvtools_deps import _PASS_ON       # local: nvtools_deps imports this module
    attached = tuple(n for n in HEADER_SEARCH if not n.startswith("--"))
    names = HEADER_SEARCH + tuple(n for n in _PASS_ON if n not in HEADER_SEARCH)
    return nvcc_options(list(args), names, attached=attached, lenient=lenient)


def spelled(name, value, form) -> List:
    """One option search_options read, written back in the form it came in: ``[value]`` for any other argument,
    ``[name, value]`` when spaced (``[name]`` at the end of the list), else ``name=value`` or ``name`` with ``value``
    attached."""
    if name is None:
        return [value]
    if form == "spaced":
        return [name] if value is None else [name, value]
    return [name + ("=" if form == "=" else "") + value]


#: the host compiler's options that name a search folder, either attached or as the next option (depscache's wider
#: _HOST_SEARCH lists every option that can change the host's header search, for the dependency cache to refuse)
_HOST_FOLDER_OPTIONS = ("-isystem", "-iquote", "-idirafter", "-I")


def host_search_folders(value: str, move, waiting: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """A host compiler value (``-Xcompiler``'s), which nvcc splits at commas into the host compiler's own options,
    with each search folder it names passed through ``move``: the folder of ``-I``, ``-isystem``, ``-iquote`` or
    ``-idirafter``, attached (``-I/x``) or as the next option (``-isystem,/x``). The host compiler reads every host
    value of a command line as one run of options, in order, so an option that ends one value takes its folder from
    the next one's first option: ``waiting`` names the option the values before this one left waiting, and the second
    item returned names the one this value leaves, or is None. Every other option stays as written, so ``-I/x,-Wall``
    keeps its ``-Wall``, and so does a folder that names none of the build's (:func:`_host_folder`)."""
    out = []
    for part in value.split(","):
        if waiting is not None:
            out.append(_host_folder(waiting, part, move))
            waiting = None
            continue
        name = next((n for n in _HOST_FOLDER_OPTIONS if part.startswith(n)), None)
        if name is None:
            out.append(part)
        elif part == name:
            out.append(part)
            waiting = name
        else:
            out.append(name + _host_folder(name, part[len(name):], move))
    return ",".join(out), waiting


def _host_folder(name: str, folder: str, move) -> str:
    """The ``folder`` that the host search option ``name`` takes, through ``move``, unless gcc reads it as no folder
    of the build's: gcc's ``-I-``, which splits the quote and angle searches, a folder led by ``=``, which gcc reads
    under its sysroot (depscache._plain_dir), and an empty one, left for the compiler to refuse."""
    if not folder or folder.startswith("=") or (name == "-I" and folder == "-"):
        return folder
    return move(folder)


def split_search_lists(flags) -> List:
    """A person's own ``flags`` with each header-search value that lists paths between commas written as one option
    per path, in the same form (``-I a,b`` becomes ``-I a -I b``, ``--include-path=a,b`` becomes
    ``--include-path=a --include-path=b``), as nvcc reads the list. Each path then meets every rule a separately
    written option meets (nvcc_argv_refusal). A list with an empty or all-blank path, or a path that starts with
    ``=``, which written alone after an attached ``-I`` would read as the ``-I=`` form, stays as written, so the final
    gate refuses its comma. Only flags a person wrote come here, where they enter a compile and before the server
    adds or moves any path of its own: a build's recorded flags (pipeline.py, recompile_prepare.py's scan flags, the
    compile advisor, ktime_probe_op.source_of), a verified split's own flags (verify_tree.py,
    verify_salvage.refine_split), a variant's base flags, the reference twin's and the CLI's inline-sass
    ``--nvcc-flag``. A build's flags reach verify_tree.py and refine_split already split by pipeline.py, and a split
    list comes back unchanged, so the second pass changes nothing. A value the server builds from a path does not
    come here, so a folder whose name holds a comma stays one argument, and the gate refuses it.
    The value of an option that takes another tool's flags, a macro or a file stays as written: nvcc itself splits
    ``-Xcompiler -I/x,-Wall`` into the host compiler's ``-I/x`` and ``-Wall``, a search folder the final gate holds only
    to shell_live_path, as it does every such value (only the arbitrary flag policy admits one)."""
    out: List = []
    for name, value, form in search_options(flags or ()):
        paths = value.split(",") if name in HEADER_SEARCH and isinstance(value, str) else [value]
        if not all(isinstance(p, str) and p.strip() and not p.startswith("=") for p in paths):
            paths = [value]
        for path in paths:
            out += spelled(name, path, form)
    return out


def nvcc_argv_refusal(argv) -> Optional[str]:
    """Why the command line ``argv`` must not start nvcc, or None: the last gate before an nvcc start, over every
    argument after the program, read as split_search_lists reads them (search_options), so the value of an option that
    takes another tool's flags, a macro or a file is that option's and no search folder. Each header-search value
    must be one path nvcc keeps whole and inert (header_value_problem), so a comma is refused: a person's own comma
    list was split where their flags entered (split_search_lists), and any other comma is part of one folder's name.
    Every other argument and value is held to shell_live_path: none may hold a character that stays live inside the
    double quotes nvcc puts a path in. That is all the gate checks. nvcc pastes an ``-Xcompiler`` value into its
    shell lines unquoted, where a ``;``, ``|``, ``>`` or blank is live too, and splits it at commas into host compiler
    options, a search folder among them; only the arbitrary flag policy lets a person write such a value, and it
    admits all of that by the operator's choice. Under the safe policy nothing honest fails the gate: the policy
    admits none of these characters, a recorded define is an identifier or a number, and every other path is the
    server's own. A command line whose program is not nvcc (this toolkit's, or any named ``nvcc``), such as a test's
    stand-in, has no such shell and passes. The reason names no folder above the last one, which may be a host's
    own."""
    if not argv:
        return None
    program = os.fspath(argv[0])
    if os.path.basename(program) != "nvcc" and program != _nv().tool_path("nvcc"):
        return None
    args = [os.fspath(a) if isinstance(a, os.PathLike) else a for a in argv[1:]]
    for name, value, _form in search_options(args):
        if name not in HEADER_SEARCH:
            unsafe = shell_live_path(value) if isinstance(value, str) else None
            if unsafe is not None:
                return unsafe
            continue
        why = header_value_problem(value if isinstance(value, str) else None)
        if why == "no value":
            return f"{name} has no value, so nvcc was not started"
        if why is not None:
            leaf = os.path.basename(value.rstrip(os.sep)) or value
            return (f"the {name} value ending in {leaf!r} has {why}, which nvcc would not keep as one inert "
                    "path, so nvcc was not started; name the folder by a plain path")
    return None


def _refused_nvcc(cmd) -> Optional[subprocess.CompletedProcess]:
    """A failed run that started nothing when ``cmd`` starts nvcc on an argument nvcc_argv_refusal refuses, or
    None. Every nvcc start of the runners below passes it, whichever caller built the command line."""
    why = nvcc_argv_refusal(cmd)
    return None if why is None else subprocess.CompletedProcess(cmd, 2, "", why)


def host_argv(src_path: str, out_cubin: str, *, arch: str, lineinfo: bool, opt: str,
              extra: Optional[List[str]], times: str, keep: Optional[str] = None) -> List[str]:
    """The nvcc command line that compiles ``src_path`` into ``out_cubin`` on the host, its tool
    times going to ``times`` and, with ``keep``, its intermediates into that directory. The CUDA
    trace's build memo keys on it (trace_memo.py)."""
    cmd = [_nv().tool_path("nvcc"), f"-arch={arch}", opt, "-cubin", src_path, "-o", out_cubin]
    if lineinfo:
        cmd.insert(3, "-lineinfo")
    if extra:
        cmd[3:3] = extra
    cmd += server_flags() + ["--time", times]
    if keep is not None:
        cmd += ["--keep", "--keep-dir", keep]
    return cmd


def _run_tool(cmd: List[str], limits, priv: str, watch=None) -> subprocess.CompletedProcess:
    """One tool of a host compile under the compile's limits, its temporaries in ``priv``."""
    refused = _refused_nvcc(cmd)
    if refused is not None:
        return refused
    # nvcc echoes the failing source line byte for byte: a non-UTF-8 byte must not turn the
    # user's compile error into a decode crash; nvcc's intermediates (tmpxft_*) go in the scratch
    # too, so a killed compile leaves none in the serve's TMPDIR
    r = budget_clock.run(data_capped_argv(cmd, limits.data_bytes), capture_output=True, text=True,
                         errors="replace", cancel=limits.cancel, env={**_tool_env(), "TMPDIR": priv},
                         **({"on_spawn": watch.start} if watch is not None else {}))
    return limits.said(cmd, r)


#: nvcc -cubin command shape -> the ptxas argv its own -dryrun shows, with "\0ptx" and "\0out" for
#: the input and the output, or None when the dry run shows no single ptxas step writing the output
_PTXAS_STEP: Dict[tuple, Optional[List[str]]] = forksafe.fresh({})
_PTXAS_STEP_LOCK = forksafe.fresh(threading.Lock())


def _without_keep_and_time(cmd: List[str]) -> List[str]:
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] in ("--time", "--keep-dir"):
            i += 2
            continue
        if cmd[i] != "--keep":
            out.append(cmd[i])
        i += 1
    return out


#: flags whose meaning lives outside the command line (a file nvcc reads), so no memo may answer for them
_FLAGS_FROM_FILES = ("--options-file", "-optf")


def _release_line(tool: str) -> Optional[str]:
    """``tool --version``'s "Cuda compilation tools, release X.Y, VX.Y.Z" line, asked once per binary."""
    try:
        st = os.stat(tool)
    except OSError:
        return None
    key = (tool, st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in _RELEASES:
        got = None
        try:
            out = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=30,
                                 env=_tool_env())
            m = _TOOLS_RELEASE.search(out.stdout or "")
            got = m.group(0) if m and out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            pass
        _RELEASES[key] = got
    return _RELEASES[key]


_RELEASES: Dict[tuple, Optional[str]] = {}
_TOOLS_RELEASE = re.compile(r"Cuda compilation tools, release [\d.]+, V[\d.]+")


def _ptxas_step(cmd: List[str], src_path: str, out: str, priv: str, limits) -> Optional[List[str]]:
    """The ptxas command nvcc runs for the one-step ``cmd`` (its own ``-dryrun``), with the input
    and output left as placeholders: the ptxas beside the nvcc that runs, of the same release.
    Asked once per command shape, nvcc binary, its nvcc.profile and the NVCC_* and PTXAS_*
    environment variables nvcc reads flags from (PTXAS_FLAGS reaches ptxas through the profile); a
    command that reads flags from a file, on its own line or through those variables, is asked
    every time. The release check comes first, so a ptxas replaced since is caught."""
    base = _without_keep_and_time(cmd)
    nvcc = os.path.realpath(shutil.which(cmd[0]) or cmd[0])
    ptxas = os.path.join(os.path.dirname(nvcc), "ptxas")
    try:
        st = os.stat(nvcc)
    except OSError:
        return None
    release = _nv()._release_line(nvcc)
    if release is None or _nv()._release_line(ptxas) != release:
        return None
    try:
        profile = os.stat(os.path.join(os.path.dirname(nvcc), "nvcc.profile")).st_mtime_ns
    except OSError:
        profile = None
    flag_env = tuple(sorted((k, v) for k, v in _tool_env().items() if k.startswith(("NVCC_", "PTXAS_"))))
    key = (nvcc, st.st_ino, st.st_mtime_ns, profile, flag_env,
           tuple("\0src" if w == src_path else "\0out" if w == out else w for w in base))
    # any mention at all, so an environment value shlex cannot read counts too (a miss only costs
    # a dry run)
    memo = not any(f in w for w in base + [v for _, v in flag_env] for f in _FLAGS_FROM_FILES)
    with _PTXAS_STEP_LOCK:
        if memo and key in _nv()._PTXAS_STEP:
            got = _nv()._PTXAS_STEP[key]
            return None if got is None else list(got)
    dry_cmd = base[:1] + ["-dryrun"] + base[1:]
    try:
        dry = budget_clock.run(data_capped_argv(dry_cmd, limits.data_bytes), capture_output=True,
                               text=True, errors="replace", cancel=limits.cancel,
                               env={**_tool_env(), "TMPDIR": priv})
    except (OSError, subprocess.SubprocessError):
        return None
    if dry.returncode != 0:
        return None                     # a cancel, a limit or a refusal: the one step answers it
    step = None
    runs = [ln[3:] for ln in dry.stderr.splitlines() if ln.startswith("#$ ")]
    try:
        steps = [shlex.split(r) for r in runs if r.split(None, 1)[0].endswith("ptxas")]
    except ValueError:
        steps = []
    if len(steps) == 1 and runs[-1].split(None, 1)[0].endswith("ptxas"):
        argv = steps[0]
        inputs = [k for k, w in enumerate(argv) if w.endswith(".ptx")]
        outs = [k + 1 for k, w in enumerate(argv[:-1]) if w == "-o"]
        # nvcc names its own ptxas bare (found on the PATH it sets, its own directory); a path to
        # any other ptxas is not the one the release check read
        own = not os.path.isabs(argv[0]) or os.path.realpath(argv[0]) == os.path.realpath(ptxas)
        if own and len(inputs) == 1 and len(outs) == 1 and argv[outs[0]] == out:
            argv[inputs[0]], argv[outs[0]] = "\0ptx", "\0out"
            argv[0] = ptxas
            # nothing else of this compile's own scratch may appear: the step must be reusable
            if not any(priv in w or "tmpxft" in w for w in argv):
                step = argv
    if memo:
        with _PTXAS_STEP_LOCK:
            _nv()._PTXAS_STEP[key] = step
            while len(_nv()._PTXAS_STEP) > 64:      # a shadow tree's own -I makes most keys new
                _nv()._PTXAS_STEP.pop(next(iter(_nv()._PTXAS_STEP)))
    return None if step is None else list(step)


#: the largest file asm_lines reads, and the most files the asm-token check follows from a source
_ASM_READ_MAX = 16 << 20
_ASM_SCAN_FILES = 256
_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*(?:"([^"\n]+)"|<([^>\n]+)>)', re.M)
#: every #include line, a macro-named one (#include KERNEL_HEADER) too
_ANY_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include\b', re.M)
#: nvcc's flags that include a file before the source
_FORCED_INCLUDE = ("-include", "--pre-include")


def _asm_roots(src_path: str, extra: Optional[List[str]]) -> List[str]:
    """The directories whose files asm_lines may read: the source's own and each ``-I`` one."""
    roots = [os.path.dirname(os.path.realpath(src_path))]
    flags = list(extra or [])
    for k, f in enumerate(flags):
        d = flags[k + 1] if f in ("-I", "--include-path") and k + 1 < len(flags) else \
            f[2:] if f.startswith("-I") and len(f) > 2 else None
        if d:
            roots.append(os.path.realpath(d))
    return roots


def _read_project_file(path: str, roots: List[str]) -> Optional[bytes]:
    """A regular file of at most _ASM_READ_MAX bytes under one of ``roots``, opened without blocking."""
    real = os.path.realpath(path)
    if not any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in roots):
        return None
    fd = _open_regular(real)
    if fd is None:
        return None
    try:
        if os.fstat(fd).st_size > _ASM_READ_MAX:
            return None
        return _nv()._read_regular(fd, _ASM_READ_MAX)
    except OSError:
        return None
    finally:
        os.close(fd)


def _asm_reader(src_path: str, extra: Optional[List[str]]) -> Callable[[str], Optional[bytes]]:
    """What asm_lines may read: a file the PTX names that lies under the source's directory or a
    ``-I`` directory of the compile; any other is left as NVVM wrote it."""
    roots = _asm_roots(src_path, extra)
    return lambda path: _read_project_file(path, roots)


def _define_values(flags: List[str]) -> List[str]:
    """The value of each macro a compile's flags define: ``-DNAME=V``, ``-D NAME=V`` and ``--define-macro``
    spelled either way, so no other flag's ``=`` (``--include-path=/opt/asm``) reads as one."""
    out = []
    for i, f in enumerate(flags):
        if f in ("-D", "--define-macro"):
            d = flags[i + 1] if i + 1 < len(flags) else ""
        elif f.startswith("--define-macro="):
            d = f[len("--define-macro="):]
        elif f.startswith("-D"):
            d = f[2:]
        else:
            continue
        if "=" in d:
            out.append(d.split("=", 1)[1])
    return out


def _project_has_asm(src_path: str, extra: Optional[List[str]]) -> bool:
    """Could the source, or a file of the project it includes, hold an asm statement asm_lines
    would read (_asm_reader)? Only then does a split compile take two steps. A quoted name is
    looked up beside its includer and then in the ``-I`` directories, an angled one in those.
    ``extra`` is the compile's flags as nvcc applies them (applied_flags). A forced include
    (``-include``, ``--pre-include``) or an ``#include`` of a macro name may bring in a file this
    scan cannot name, so either answers yes."""
    from . import asm_lines
    if any(f in _FORCED_INCLUDE or f.startswith(tuple(p + "=" for p in _FORCED_INCLUDE))
           for f in extra or []):
        return True
    # a define whose value is the keyword (-DPTX_ASM=asm) makes asm statements no file names
    if any(asm_lines.has_asm_token(v.encode("utf-8", "replace")) for v in _define_values(extra or [])):
        return True
    roots = _asm_roots(src_path, extra)
    todo, seen = [os.path.realpath(src_path)], set()
    while todo and len(seen) < _ASM_SCAN_FILES:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        data = _read_project_file(path, roots)
        if data is None:
            continue
        if asm_lines.has_asm_token(data) or \
                len(_ANY_INCLUDE.findall(data)) != len(_INCLUDE.findall(data)):
            return True
        for m in _INCLUDE.finditer(data):
            quoted = m.group(1) is not None
            name = (m.group(1) or m.group(2)).decode("utf-8", "replace")
            for d in ([os.path.dirname(path)] if quoted else []) + roots[1:]:
                cand = os.path.realpath(os.path.join(d, name))
                if os.path.isfile(cand):
                    todo.append(cand)
                    break
    return len(seen) >= _ASM_SCAN_FILES and bool(todo)   # past the bound: assume it may


#: flags whose caller reads what nvcc kept or printed of its own steps (trace_scan's scanned compiles pass --keep,
#: --keep-dir and --verbose, then read cicc's kept input and the #$ ptxas line): such a compile takes nvcc's one step
_SHOWS_NVCC_STEPS = ("--keep", "-keep", "--keep-dir", "-keep-dir", "--save-temps", "-save-temps", "--verbose", "-v",
                     "--dryrun", "-dryrun")
#: flags whose next word is another tool's option, not nvcc's own (``-Xptxas -v`` is ptxas's verbosity)
_WRAPS_NEXT = ("-Xptxas", "--ptxas-options", "-Xcompiler", "--compiler-options", "-Xnvlink", "--nvlink-options",
               "-Xlinker", "--linker-options", "-Xarchive", "--archive-options", "-Xfatbin", "--fatbin-options")


def _nvcc_own_flags(flags: List[str]) -> List[str]:
    """``flags`` without the words a wrapper flag (:data:`_WRAPS_NEXT`) hands another tool, read left
    to right as nvcc reads them, so in ``-Xlinker -Xptxas --keep`` the ``--keep`` is nvcc's own."""
    own, handed = [], False
    for f in flags:
        if handed:
            handed = False
            continue
        own.append(f)
        handed = f in _WRAPS_NEXT
    return own


def _takes_two_steps(src_path: str, extra: Optional[List[str]], *, lineinfo: bool, opt: str = "") -> bool:
    """Whether a compile takes the two steps (docs/INLINE_PTX_LINEINFO.md): one with -lineinfo,
    without -G (in ``extra`` or as ``opt``), without a flag that keeps or prints nvcc's own steps
    and without an options file (which may hold either), of a source whose project files may hold
    an asm statement. The flags are read as nvcc applies them, NVCC_PREPEND_FLAGS and
    NVCC_APPEND_FLAGS included, so a -G or a forced include there counts (NVRTC reads neither, so
    it is only more careful there)."""
    if not lineinfo:
        return False
    applied = applied_flags(list(extra or []))
    own = _nvcc_own_flags(applied)
    if any(f in _SHOWS_NVCC_STEPS + _FLAGS_FROM_FILES
           or f.startswith(("--keep-dir=", "-keep-dir=", "--options-file=", "-optf=")) for f in own):
        return False
    return not _device_debug(applied + [opt]) and _project_has_asm(src_path, applied)


def _device_debug(extra: Optional[List[str]]) -> bool:
    """``-G``: the byte-identity proof of the two steps covers -lineinfo builds only."""
    return any(f in ("-G", "--device-debug") or f.startswith("--device-debug=") for f in extra or [])


def _stopped(limits) -> bool:
    """Has a limit or the caller's cancel stopped this compile? Then nothing runs again."""
    return limits.time_up() or bool(limits.cancel is not None and limits.cancel())


def _lined_asm_ptx(text: str, src_path: str, extra: Optional[List[str]]) -> Optional[str]:
    """The PTX ``text`` with each inline asm instruction on its own source line (asm_lines); None
    when it holds no block that changes, or when the edit failed, which only costs the finer
    lines. ``extra`` is the compile's flags: headers are found through the include roots nvcc
    applies, an environment -I included, as the gate's asm scan found them."""
    from . import asm_lines
    if "// begin inline asm" not in text:
        return None
    try:
        rw = asm_lines.rewrite_ptx(text, _nv()._asm_reader(src_path, applied_flags(list(extra or []))))
    except Exception as exc:              # never a build lost to the line edit
        stages.note(asm_lines_error=f"{type(exc).__name__}: {exc}"[:200])
        return None
    stages.note(asm_lines_blocks=len(rw.blocks))
    return rw.ptx if rw.changed else None


def line_ptx_file(ptx_file: str, src_path: str, extra: Optional[List[str]], *, arch: str,
                  opt: str = "-O3", by_nvrtc: Optional[bool] = None) -> None:
    """Give the PTX file a PTX compile wrote the lines :func:`_lined_asm_ptx` gives, in place
    (at a link's target), when the cubin compile of the same source and flags takes the two steps,
    so the PTX shown is the PTX ptxas reads; else it stays as NVVM wrote it, as the cubin's lines
    do. ``by_nvrtc``: whether that cubin compile goes to NVRTC, asked of :func:`_nvrtc_builds` when
    None; NVRTC's takes the two steps only when :func:`_nvrtc_ptxas_plan` names its ptxas."""
    if not _nv()._takes_two_steps(src_path, extra, lineinfo=True, opt=opt):
        return
    if by_nvrtc is None:
        by_nvrtc = _nvrtc_builds(src_path, arch=arch, opt=opt, extra=extra)
    if by_nvrtc and _nvrtc_ptxas_plan(src_path, arch=arch, lineinfo=True, opt=opt, extra=extra) is None:
        return
    try:
        with open(ptx_file, encoding="utf-8", errors="surrogateescape") as f:
            lined = _nv()._lined_asm_ptx(f.read(), src_path, extra)
        if lined is not None:
            _rio.atomic_write_bytes(os.path.realpath(ptx_file), lined.encode("utf-8", "surrogateescape"),
                                    fsync=False, create_mode=0o600)
    except OSError as exc:                # never a build lost to the line edit
        stages.note(asm_lines_error=f"{type(exc).__name__}: {exc}"[:200])


def _lined_ptx(ptx_file: str, src_path: str, extra: Optional[List[str]]) -> Optional[str]:
    """``ptx_file`` with each inline asm instruction on its own source line, written beside it;
    None when no line moves or the edit failed (:func:`_lined_asm_ptx`)."""
    try:
        with open(ptx_file, encoding="utf-8", errors="surrogateescape") as f:
            lined_text = _nv()._lined_asm_ptx(f.read(), src_path, extra)
        if lined_text is None:
            return None
        lined = os.path.splitext(ptx_file)[0] + ".lined.ptx"
        with open(lined, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.write(lined_text)
        return lined
    except OSError as exc:                # never a build lost to the line edit
        stages.note(asm_lines_error=f"{type(exc).__name__}: {exc}"[:200])
        return None


def _compile_cubin_lined(cmd: List[str], step: List[str], src_path: str, tmp_out: str, priv: str,
                         extra: Optional[List[str]], limits,
                         past_front_end: Optional[threading.Event]
                         ) -> Tuple[subprocess.CompletedProcess, Optional[str]]:
    """A compile's two steps (docs/INLINE_PTX_LINEINFO.md): ``nvcc -ptx`` with the one-step
    command's own flags, the inline asm lines, then the ptxas step nvcc itself would run. The
    result, as one compile's, and the PTX ptxas consumed (None when the one step ran instead)."""
    base = _without_keep_and_time(cmd)
    ptx_file = os.path.join(priv, os.path.splitext(os.path.basename(src_path))[0] + ".ptx")
    to_ptx = [ptx_file if w == tmp_out else "-ptx" if w == "-cubin" else w for w in base]
    if "--time" in cmd:
        to_ptx += ["--time", cmd[cmd.index("--time") + 1]]
    front = _nv()._run_tool(to_ptx, limits, priv)
    if front.returncode == 0 and not os.path.isfile(ptx_file) and not _nv()._stopped(limits):
        # a front step that answered but wrote no PTX: never a build lost to the line edit
        stages.note(asm_lines_no_ptx=1)
        return _nv()._run_tool(cmd, limits, priv), None
    if front.returncode != 0 or not os.path.isfile(ptx_file):
        front.args, front.returncode = cmd, front.returncode or 1
        return front, ptx_file
    consumed = _lined_ptx(ptx_file, src_path, extra) or ptx_file
    if past_front_end is not None:          # the last read of a project path is behind us
        past_front_end.set()

    def ptxas(inp: str) -> subprocess.CompletedProcess:
        argv = [inp if w == "\0ptx" else tmp_out if w == "\0out" else w for w in step]
        t0 = time.perf_counter()
        r = _nv()._run_tool(argv, limits, priv)
        stages.add("nvcc:ptxas", (time.perf_counter() - t0) * 1e3)
        return r

    back = ptxas(consumed)
    if back.returncode != 0 and consumed != ptx_file and not _nv()._stopped(limits):
        # never a build lost to the line edit: the PTX as NVVM wrote it, statement-level lines
        consumed = ptx_file
        back = ptxas(consumed)
        if back.returncode == 0:            # a PTX error of the source's own fails both runs
            stages.note(asm_lines_refused=1)
    # the result as the one step's: its command, both tools' words
    back.args = cmd
    back.stdout, back.stderr = front.stdout + back.stdout, front.stderr + back.stderr
    return back, consumed


def _compile_cubin_host(src_path: str, out_cubin: str, arch: str = "sm_89",
                        lineinfo: bool = True, opt: str = "-O3",
                        extra: Optional[List[str]] = None,
                        cancel=None, ptx_path: Optional[str] = None,
                        past_front_end: Optional[threading.Event] = None,
                        two_steps: bool = False
                        ) -> subprocess.CompletedProcess:
    """Compile locally in a private output dir, timing each tool; cancel kills the whole group
    and only successful bytes are published. Retained PTX is what ptxas actually consumed.
    ``two_steps``: :func:`compile_cubin`'s line edit between ``nvcc -ptx`` and ptxas."""
    os.makedirs(os.path.dirname(os.path.abspath(out_cubin)), exist_ok=True)
    # the bytes recorded as ptxas's own are the ones it wrote, read before anything can swap them;
    # the --time file and --keep-dir live in the same directory, so the serve's one removal of a
    # killed worker's held scratch (worker_pool._held_scratch) takes them all
    with scratch_dir(NVCC_SCRATCH_PREFIX, os.path.dirname(os.path.abspath(out_cubin))) as priv:
        tmp_out = os.path.join(priv, os.path.basename(out_cubin))
        fd, times = tempfile.mkstemp(prefix="nvcc_time_", suffix=".csv", dir=priv)
        os.close(fd)
        # a private dir keeps same-basename compiles from sharing intermediates
        keep = tempfile.mkdtemp(prefix="kscope_nvcc_", dir=priv) if ptx_path else None
        cmd = _nv().host_argv(src_path, tmp_out, arch=arch, lineinfo=lineinfo, opt=opt, extra=extra,
                        times=times, keep=keep)
        unsafe = nvcc_argv_refusal(cmd)       # the source, the outputs and every -I or other argument
        if unsafe is not None:
            return subprocess.CompletedProcess(cmd, 2, "", unsafe)
        watch = _FrontEndWatch(past_front_end) if past_front_end is not None else None
        try:
            with stages.span(stages.NVCC):
                limits = box_level.CompileLimits(cancel)
                refused = limits.stopped_before(cmd)
                if refused is not None:         # a limit already stopped a compile of this build
                    return refused
                step = _ptxas_step(cmd, src_path, tmp_out, priv, limits) if two_steps and lineinfo else None
                if step is None:
                    r, consumed = _nv()._run_tool(cmd, limits, priv, watch), None
                else:
                    r, consumed = _compile_cubin_lined(cmd, step, src_path, tmp_out, priv, extra,
                                                       limits, past_front_end)
            _record_nvcc_tool_times(times)
            if r.returncode == 0:
                with open(tmp_out, "rb") as f:
                    written = f.read()
                _nv()._record_compiled(written, arch)
                os.replace(tmp_out, out_cubin)
            if r.returncode == 0 and ptx_path is not None:
                retained = consumed or os.path.join(
                    keep or priv, os.path.splitext(os.path.basename(src_path))[0] + ".ptx")
                if os.path.isfile(retained):
                    os.makedirs(os.path.dirname(os.path.abspath(ptx_path)), exist_ok=True)
                    shutil.copyfile(retained, ptx_path)
            return r
        finally:
            if watch is not None:
                watch.stop()


def _nvrtc_attempt(src_path: str, *, arch: str, lineinfo: bool, opt: str,
                   extra: Optional[List[str]], cancel, ptx_arch: Optional[str] = None):
    """The build's NVRTC compile (nvrtc_path) of ``src_path``: ``(reply, argv, None)`` when NVRTC
    answers for it, ``(None, argv, CompletedProcess)`` for a refusal or a cancel, and
    ``(None, None, None)`` when nvcc compiles it instead: the choice is nvcc, or ``auto`` met an
    ineligible source, an unavailable NVRTC, a source NVRTC failed on or one whose inline asm only
    nvcc would give its lines (:func:`_keeps_nvvm_asm_lines`). ``ptx_arch`` (``compute_XX``): NVRTC
    stops at PTX, for the asm lines' own ptxas step."""
    from . import nvrtc_path
    choice = nvrtc_path.choice_for(src_path)
    if choice == "nvcc":
        nvrtc_path.note(src_path, "nvcc")
        return None, None, None
    plan, why = nvrtc_path.plan(src_path, lineinfo=lineinfo, opt=opt, extra=extra, auto=choice == "auto")
    # after the plan, so a source NVRTC would not build anyway (host code, an include, NVRTC off) says that
    if plan is not None and choice == "auto" and \
            _keeps_nvvm_asm_lines(src_path, arch=arch, lineinfo=lineinfo, opt=opt, extra=extra):
        nvrtc_path.note(src_path, "nvcc", "its inline PTX gets each instruction's own line only from nvcc's "
                                          "two steps in this build")
        return None, None, None
    argv = nvrtc_path.argv_label(src_path, arch, plan.opts if plan else [])
    reply = None
    if plan is not None:
        # the operation's deadline bounds this compile as it bounds nvcc's (BudgetExpired)
        limit = budget_clock.left(nvrtc_path.COMPILE_TIMEOUT_S)
        with stages.span(stages.NVRTC):
            reply, why = nvrtc_path.compile_source(plan, ptx_arch or arch, cancel=cancel, timeout=limit)
        if why == "cancelled":
            return None, argv, subprocess.CompletedProcess(argv, -9, "", "[cancelled]")
        if why == "timed out":
            budget_clock.left()               # raises BudgetExpired when the deadline passed
            why = f"NVRTC did not answer within {limit:.0f} s"
        if reply is not None and reply["rc"] != 0 and choice == "auto":
            first = next((ln.strip() for ln in reply["log"].splitlines() if _nv()._ERROR_LINE.search(ln)),
                         "its first error is in the log")
            reply, why = None, "NVRTC failed on it (" + first[:200] + ")"
        elif reply is not None and choice == "auto" and "#1097-D" in reply["log"]:
            # an attribute NVRTC does not know ([[gnu::noinline]], vector_size) is one it
            # ignored, where nvcc honours it or refuses: auto keeps nvcc's reading
            reply, why = None, "NVRTC ignored an attribute it does not know (warning #1097-D)"
    if reply is None:
        nvrtc_path.note(src_path, "nvcc", why)
        if choice == "nvrtc":
            return None, argv, subprocess.CompletedProcess(argv, 1, "", nvrtc_path.refusal_text(why))
        return None, None, None
    nvrtc_path.note(src_path, "nvrtc")
    return reply, argv, None


def _nvrtc_ptxas_options(src_path: str, *, lineinfo: bool, opt: str,
                         extra: Optional[List[str]]) -> Optional[List[str]]:
    """The CLI ptxas options that do what NVRTC's own ptxas step does for this build, when the
    source has an asm token and every NVRTC option it takes is one whose ptxas half the CLI can be
    told the same; else None, and the build takes NVRTC's one step."""
    from . import asm_lines, nvrtc_path
    opts, why = nvrtc_path.translate(extra, lineinfo=lineinfo, opt=opt)
    if why or "--generate-line-info" not in (opts or []):
        return None
    try:
        with open(src_path, "rb") as f:
            if not asm_lines.has_asm_token(f.read()):
                return None
    except OSError:
        return None
    out = ["--generate-line-info"]
    for o in opts:
        if o.startswith("--maxrregcount="):
            out.append(o)
        elif o.startswith("--ptxas-options="):
            out.append(o.split("=", 1)[1])
        elif not (o == "--generate-line-info" or o.startswith(("-D", "-U", "-std=", "--std="))):
            return None                   # a math or vectorisation switch reaches ptxas too
    return out


def _nvrtc_ptxas_plan(src_path: str, *, arch: str, lineinfo: bool, opt: str,
                      extra: Optional[List[str]]) -> Optional[List[str]]:
    """The CLI ptxas options when NVRTC's cubin compile of ``src_path`` stops at PTX for
    :func:`_nvrtc_lined`, else None, and NVRTC's own one step builds it: an arch that is not
    ``sm_``, an option the CLI ptxas cannot be told (:func:`_nvrtc_ptxas_options`), or a warm NVRTC
    seen within ``_NVRTC_RELEASE_TTL`` to be of another release than this ptxas."""
    if not arch.startswith("sm_"):
        return None
    pto = _nvrtc_ptxas_options(src_path, lineinfo=lineinfo, opt=opt, extra=extra)
    seen = _nv()._NVRTC_RELEASE_SEEN.get(_nv()._nvrtc_ptxas()) if pto is not None else None
    if seen is not None and seen[0] != _nv()._release_line(_nv()._nvrtc_ptxas()) \
            and time.monotonic() - seen[1] < _NVRTC_RELEASE_TTL:
        return None                       # this NVRTC and this ptxas differ: NVRTC's one step
    return pto


def _keeps_nvvm_asm_lines(src_path: str, *, arch: str, lineinfo: bool, opt: str,
                          extra: Optional[List[str]]) -> bool:
    """Would NVRTC's compile of ``src_path`` keep NVVM's own lines for its inline asm, where nvcc's
    two steps give each instruction the line of the string piece it is written in? It does when
    the compile should take the two steps (:func:`_takes_two_steps`) but NVRTC's cannot
    (:func:`_nvrtc_ptxas_plan`: a math switch such as the default --use_fast_math, or an NVRTC of
    another release than the CLI ptxas). NVVM's lines are wrong for such a source: on sm_100 and
    later it numbers each PTX line of a block as the statement's line plus one per line before it,
    so a piece that holds two PTX lines pushes every later instruction onto the next piece and past
    the statement (an inline asm that reads %tid). An ``auto`` compile then goes to nvcc."""
    return _nv()._takes_two_steps(src_path, extra, lineinfo=lineinfo, opt=opt) and \
        _nvrtc_ptxas_plan(src_path, arch=arch, lineinfo=lineinfo, opt=opt, extra=extra) is None


def _nvrtc_builds(src_path: str, *, arch: str, opt: str, extra: Optional[List[str]]) -> bool:
    """Would a compile of ``src_path`` go to NVRTC (:func:`_nvrtc_attempt`'s choice and plan, on a
    server where NVRTC is not turned off)? An ``auto`` compile NVRTC then fails on, or one whose
    warm NVRTC does not start, goes to nvcc after all, which this cannot know."""
    from . import nvrtc_path
    choice = nvrtc_path.choice_for(src_path)
    return choice != "nvcc" and nvrtc_path.unavailable_reason() is None \
        and not (choice == "auto" and _keeps_nvvm_asm_lines(src_path, arch=arch, lineinfo=True, opt=opt,
                                                            extra=extra)) \
        and nvrtc_path.plan(src_path, lineinfo=True, opt=opt, extra=extra, auto=choice == "auto")[0] is not None


def _nvrtc_release_matches(ptx: str) -> bool:
    """Was ``ptx`` written by the release of the CLI ptxas, the one :func:`_nvrtc_lined` runs on it?"""
    made = _TOOLS_RELEASE.search(ptx[:4096])
    return made is not None and made.group(0) == _nv()._release_line(_nv()._nvrtc_ptxas())


def _nvrtc_ptxas() -> str:
    return os.path.realpath(shutil.which(_nv().tool_path("ptxas")) or _nv().tool_path("ptxas"))


#: CLI ptxas binary -> (the release the warm NVRTC last wrote PTX with, when), so a build whose NVRTC
#: and ptxas differ goes straight to NVRTC's one step for _NVRTC_RELEASE_TTL seconds; then one build
#: asks again, since the warm NVRTC can be replaced under a running serve
_NVRTC_RELEASE_SEEN: Dict[str, Tuple[str, float]] = {}
_NVRTC_RELEASE_TTL = 600.0


def _nvrtc_lined(reply: dict, argv, src_path: str, out_cubin: str, *, arch: str,
                 ptxas_opts: List[str], cancel, ptx_path: Optional[str]
                 ) -> Optional[subprocess.CompletedProcess]:
    """NVRTC's PTX for ``src_path``, each inline asm instruction on its own line
    (:func:`_lined_asm_ptx`), through the CLI ptxas of the same release as the NVRTC that wrote it.
    That ptxas runs whether a line moves or not, so a source with asm pays one front end.
    None, so the build takes NVRTC's one step and gets its answer, when the releases differ or
    ptxas fails; a limit or the cancel that stopped ptxas is the build's answer. The CLI ptxas writes its own build string into ``.note.nv.tkinfo``, so its cubin
    is not a one-step compile's twin (docs/INLINE_PTX_LINEINFO.md); every compile of a source with
    asm takes this path alike, so an original and its split stay twins."""
    ptx = reply.get("ptx") or ""
    made = _TOOLS_RELEASE.search(ptx[:4096])
    ptxas_bin = _nv()._nvrtc_ptxas()
    if made is not None:
        _nv()._NVRTC_RELEASE_SEEN[ptxas_bin] = (made.group(0), time.monotonic())
    if made is None or made.group(0) != _nv()._release_line(ptxas_bin):
        stages.note(asm_lines_release_differs=1)
        return None
    ptx = _nv()._lined_asm_ptx(ptx, src_path, None) or ptx
    out_dir = os.path.dirname(os.path.abspath(out_cubin))
    try:
        os.makedirs(out_dir, exist_ok=True)
        with scratch_dir(NVCC_SCRATCH_PREFIX, out_dir) as priv:
            lined = os.path.join(priv, "nvrtc.lined.ptx")
            with open(lined, "w", encoding="utf-8", errors="surrogateescape") as f:
                f.write(ptx)
            tmp_out = os.path.join(priv, os.path.basename(out_cubin))
            limits = box_level.CompileLimits(cancel)
            cmd = [ptxas_bin, f"-arch={arch}", "-m64", *ptxas_opts, lined, "-o", tmp_out]
            refused = limits.stopped_before(cmd)
            if refused is not None:           # a limit already stopped a compile of this build: no rerun
                refused.args = argv
                return refused
            t0 = time.perf_counter()
            r = _nv()._run_tool(cmd, limits, priv)
            stages.add("nvrtc:ptxas", (time.perf_counter() - t0) * 1e3)
            if r.returncode != 0:
                if _nv()._stopped(limits):          # a limit or the cancel stopped ptxas: that is the answer
                    r.args = argv
                    return r
                # never a build lost to the line edit: NVRTC's one step, statement-level lines
                stages.note(asm_lines_refused=1)
                return None
            with open(tmp_out, "rb") as f:
                code = f.read()
    except OSError as exc:                # the scratch, the edited PTX or ptxas's cubin: the one step
        stages.note(asm_lines_error=f"{type(exc).__name__}: {exc}"[:200])
        return None
    _rio.atomic_write_bytes(out_cubin, code, fsync=False, create_mode=0o600, mkdir=True)
    _nv()._record_compiled(code, arch, compiler="nvrtc")
    if ptx_path is not None:
        _rio.atomic_write_bytes(ptx_path, ptx.encode("utf-8", "surrogateescape"),
                                fsync=False, create_mode=0o600, mkdir=True)
    return subprocess.CompletedProcess(argv, 0, r.stdout, (reply.get("log") or "") + r.stderr)


def _compile_cubin_nvrtc(src_path: str, out_cubin: str, *, arch: str, lineinfo: bool, opt: str,
                         extra: Optional[List[str]], cancel, ptx_path: Optional[str],
                         two_steps: bool = False) -> Optional[subprocess.CompletedProcess]:
    """compile_cubin through NVRTC, as nvcc's CompletedProcess, or None for nvcc. ``two_steps``:
    NVRTC stops at PTX and :func:`_nvrtc_lined` runs the ptxas step, when it can."""
    pto = _nvrtc_ptxas_plan(src_path, arch=arch, lineinfo=lineinfo, opt=opt, extra=extra) \
        if two_steps else None
    reply, argv, done = _nvrtc_attempt(src_path, arch=arch, lineinfo=lineinfo, opt=opt,
                                       extra=extra, cancel=cancel,
                                       ptx_arch=None if pto is None else "compute_" + arch[3:])
    if done is not None or reply is None:
        return done
    if pto is not None and reply["rc"] == 0:
        lined = _nvrtc_lined(reply, argv, src_path, out_cubin, arch=arch, ptxas_opts=pto,
                             cancel=cancel, ptx_path=ptx_path)
        if lined is not None:
            return lined
        reply, argv, done = _nvrtc_attempt(src_path, arch=arch, lineinfo=lineinfo, opt=opt,
                                           extra=extra, cancel=cancel)
        if done is not None or reply is None:
            return done
    log = reply.get("log") or ""
    if reply["rc"] != 0:
        return subprocess.CompletedProcess(argv, 1, "", log)
    if not reply.get("is_cubin"):
        return subprocess.CompletedProcess(argv, 1, "", log + "\nNVRTC returned no cubin")
    # NVRTC's outputs land whole, 0600 as they always have, and unflushed: a build rebuilds them
    _rio.atomic_write_bytes(out_cubin, reply["code"], fsync=False, create_mode=0o600, mkdir=True)
    _nv()._record_compiled(reply["code"], arch, compiler="nvrtc")
    if ptx_path is not None and reply.get("ptx"):
        _rio.atomic_write_bytes(ptx_path, reply["ptx"].encode(), fsync=False, create_mode=0o600,
                                mkdir=True)
    return subprocess.CompletedProcess(argv, 0, "", log)


def compile_cubin(src_path: str, out_cubin: str, arch: str = "sm_89",
                  lineinfo: bool = True, opt: str = "-O3",
                  extra: Optional[List[str]] = None,
                  cancel=None, ptx_path: Optional[str] = None,
                  past_front_end: Optional[threading.Event] = None
                  ) -> subprocess.CompletedProcess:
    """Compile a .cu file to a cubin (CPU-side; no GPU needed). ``past_front_end`` is set once
    nvcc will read no more project paths (see _FrontEndWatch). A compile with -lineinfo of a
    source whose project files hold an asm token takes two steps (docs/INLINE_PTX_LINEINFO.md):
    it compiles to PTX, gives each inline asm instruction and operand of the source's own files
    its own line, then runs the ptxas step the one-step compile runs, so the machine code is the
    same and only the line table moves. Every other compile, and this one with lineinfo off or
    under -G, takes the one step."""
    # absence means no PTX was retained, never a previous build's output
    if ptx_path is not None:
        try:
            os.unlink(ptx_path)
        except FileNotFoundError:
            pass
    retain = ptx_path if _nv().can_retain_ptx(extra) else None
    two_steps = _nv()._takes_two_steps(src_path, extra, lineinfo=lineinfo, opt=opt)
    rtc = _compile_cubin_nvrtc(src_path, out_cubin, arch=arch, lineinfo=lineinfo, opt=opt,
                               extra=extra, cancel=cancel, ptx_path=retain, two_steps=two_steps)
    if rtc is not None:
        return rtc
    return _nv()._compile_cubin_host(src_path, out_cubin, arch=arch,
                               lineinfo=lineinfo, opt=opt, extra=extra,
                               cancel=cancel, past_front_end=past_front_end, two_steps=two_steps,
                               **({"ptx_path": retain} if retain else {}))


def can_retain_ptx(extra=None) -> bool:
    owned = {"-keep", "--keep", "-keep-dir", "--keep-dir",
             "-save-temps", "--save-temps"}
    return (_nv().have_toolchain()
            and not any(flag.split("=", 1)[0] in owned for flag in (extra or [])))


def ptx_argv(src_path: str, out_ptx: str, arch: str = "sm_89",
             opt: str = "-O3",
             extra: Optional[List[str]] = None) -> List[str]:
    """The one ``nvcc -ptx`` argv."""
    cmd = [_nv().tool_path("nvcc"), f"-arch={arch}", opt, "-lineinfo", "-ptx",
           src_path, "-o", out_ptx]
    if extra:
        cmd[3:3] = extra
    return cmd + server_flags()


def _out_err(out: Optional[bytes], err: Optional[bytes]) -> Tuple[str, str]:
    """stdout as the filesystem spells it (nvcc -M prints raw path bytes, and a replaced byte
    would name another file), stderr for reading (it echoes source lines byte for byte)."""
    return (os.fsdecode(out or b""), (err or b"").decode("utf-8", "replace"))


def _run_group_cancellable(cmd, cancel, timeout: Optional[float] = None
                           ) -> subprocess.CompletedProcess:
    """Run ``cmd`` in its own process group, polling ``cancel`` every 50 ms; a fired cancel
    kills the group (rc -9, ``[cancelled]``), so it stops the sibling ptx and deps passes, and a
    passed ``timeout`` kills the group too, then raises TimeoutExpired. nvcc's intermediates go in a
    scratch directory of this process (:func:`scratch_dir`, under TMPDIR), removed when the command
    ends, and by the serve when it kills an op worker that held it. In a per-op sandbox the
    scratch is inside the op's own tmp dir, and toolbox.wrap keeps it as the child's TMPDIR."""
    if cancel is not None and cancel():
        return subprocess.CompletedProcess(cmd, -9, "", "[cancelled]")   # nothing to start
    refused = _refused_nvcc(cmd)
    if refused is not None:
        return refused
    with scratch_dir(NVCC_SCRATCH_PREFIX, tempfile.gettempdir()) as priv:
        # the level's limits on one compile (box_level.py), beside the pass's own timeout: a build whose
        # compile ran into the time limit leaves no side pass of the same source running behind it
        limits = box_level.CompileLimits(cancel)
        refused = limits.stopped_before(cmd)
        if refused is not None:                 # a limit already stopped a compile of this build
            return refused
        try:
            cp = _run_group_in(data_capped_argv(cmd, limits.data_bytes), cancel, timeout,
                               {**_tool_env(), "TMPDIR": priv},
                               time_up=limits.time_up if limits.seconds is not None else None)
        except subprocess.TimeoutExpired as late:
            late.cmd = cmd                  # the caller's own command, never the wrap's shell line
            raise
        return limits.said(cmd, cp)


def _run_group_in(cmd, cancel, timeout, env, time_up=None) -> subprocess.CompletedProcess:
    """:func:`_run_group_cancellable`'s run, under ``env``. A timeout kills the whole group, so no
    cicc or gcc child keeps writing into the scratch while it is removed. ``time_up``
    (the busy level's time limit, box_level.CompileLimits) stops it as a cancel does, and leaves a
    caller's own ``timeout`` raising as before."""
    if cancel is None:
        if timeout is None and time_up is None:
            cp = subprocess.run(cmd, capture_output=True, env=env)
            return subprocess.CompletedProcess(cmd, cp.returncode, *_out_err(cp.stdout, cp.stderr))
        cancel = _never
    asked = cancel
    if time_up is not None:
        cancel = lambda: asked() or time_up()       # noqa: E731
    # its own group (the cancel's killpg) in the caller's session (the op worker's kill sweeps it)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            process_group=0, env=env)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            out, err = proc.communicate(timeout=0.05)
            return subprocess.CompletedProcess(cmd, proc.returncode, *_out_err(out, err))
        except subprocess.TimeoutExpired:
            timed_out = deadline is not None and time.monotonic() >= deadline
            if cancel() or timed_out:
                try:
                    os.killpg(proc.pid, 9)
                except OSError:
                    proc.kill()
                out, err = proc.communicate()
                if timed_out and asked is _never and not (time_up is not None and time_up()):
                    raise subprocess.TimeoutExpired(cmd, timeout, out, err)
                out, err = _out_err(out, err)
                return subprocess.CompletedProcess(cmd, -9, out, err + "\n[cancelled]")


def _never() -> bool:
    return False


def compile_ptx(src_path: str, out_ptx: str, arch: str = "sm_89", opt: str = "-O3",
                extra: Optional[List[str]] = None,
                cancel=None) -> subprocess.CompletedProcess:
    """Compile to PTX (host-side, no GPU), each inline asm instruction on the line the cubin
    compile of the same source and flags gives it (:func:`compile_cubin`), so the PTX shown is the
    PTX ptxas reads."""
    os.makedirs(os.path.dirname(os.path.abspath(out_ptx)), exist_ok=True)
    reply, argv, done = _nvrtc_attempt(src_path, arch=arch, lineinfo=True, opt=opt, extra=extra,
                                       cancel=cancel)
    if done is not None:
        return done
    if reply is not None:
        if reply["rc"] != 0 or not reply.get("ptx"):
            return subprocess.CompletedProcess(argv, 1, "", reply.get("log") or "")
        _rio.atomic_write_bytes(out_ptx, reply["ptx"].encode(), fsync=False, create_mode=0o600)
        r = subprocess.CompletedProcess(argv, 0, "", reply.get("log") or "")
        if not _nvrtc_release_matches(reply["ptx"]):
            return r                      # NVRTC's cubin compile takes its one step (_nvrtc_lined)
    else:
        argv = _nv().ptx_argv(src_path, out_ptx, arch=arch, opt=opt, extra=extra)
        unsafe = nvcc_argv_refusal(argv)
        if unsafe is not None:
            return subprocess.CompletedProcess(argv, 2, "", unsafe)
        r = _nv()._run_group_cancellable(argv, cancel)
    if r.returncode == 0 and os.path.isfile(out_ptx):
        line_ptx_file(out_ptx, src_path, extra, arch=arch, opt=opt, by_nvrtc=reply is not None)
    return r


def compile_parse_ptx(src_path: str, out_ptx: str, arch: str = "sm_89",
                      opt: str = "-O3", extra: Optional[List[str]] = None,
                      include_labels: bool = False, cancel=None
                      ) -> Tuple[Optional[str], List[PtxInsn]]:
    """Compile ``src_path`` to PTX with -lineinfo and parse it."""
    r = compile_ptx(src_path, out_ptx, arch=arch, opt=opt, extra=extra,
                    cancel=cancel)
    if r.returncode != 0 or not os.path.exists(out_ptx):
        return None, []
    text = open(out_ptx).read()
    return text, parse_ptx(text, include_labels=include_labels)


def have_toolchain() -> bool:
    try:
        _nvd.path()
    except _nvd.Unavailable:
        return False
    return bool(shutil.which(_nv().tool_path("nvcc")) or os.path.exists(_nv().tool_path("nvcc")))


def compile_status() -> dict:
    """``/api/status``'s ``execution.compile``: whether the host toolchain, the only compiler, resolves."""
    # provider and mode are constants now, but serve-status@1 only adds keys, so they stay
    out = {"provider": "host", "mode": "auto", "available": _nv().have_toolchain()}
    if not out["available"]:
        out["why"] = (f"no local CUDA toolchain (nvcc/nvdisasm) resolves (CUDA_BIN={_nv().CUDA_BIN})"
                      " — install CUDA")
    return out
