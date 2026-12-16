"""The CUDA trace's build memo: a cubin the value trace compiled, kept under the text its device
compiler compiled, so a repeat trace of the same source and settings skips nvcc.

Before a compile that may hit, the memo takes nvcc's plan for the command line the seam runs
(``nvtools.host_argv`` with ``trace_scan.scanned_flags``) and runs that plan's device
preprocessing again into a file of its own. That text already holds whatever the compile would
read: every header wherever the search found it, an ``#embed`` table, each ``__has_include``
answer, the clock macros' values. The key is that text, the command line, every command of the
plan (cicc's and ptxas's arguments among them), the toolchain
(``toolchain_identity.nvcc_release``) and the environment nvcc runs under. Line markers stay in
the text, because ``__builtin_LINE``, ``__builtin_FILE`` and ``source_location`` read them even
without ``-lineinfo``.

The store (an ``rsi_core.identity.Store`` that records the code that made each value, so a change
to the code retires them all) holds three kinds of value. A build is a cubin under its key. A plan
is nvcc's ``--dryrun`` answer, kept under what it depends on (the command line, the working
directory, the toolchain, the environment), so nvcc is asked once per request. A hint is that
plus the main file's bytes, left by each build kept. Most presses follow an edit of the main
file, and a preprocess that only finds a miss makes them slower, so a press with no hint compiles
at once, and only one with a hint preprocesses and looks up. A hint serves nothing: a stale one
costs a needless preprocess. Every put sweeps the store down to ``MAX_BYTES``, the least recently
used first (each hit marks its build, hint and plan used), though anything used in the last
hour stays.

A compile is kept under the texts nvcc's own cicc compiled, and only when nvcc ran exactly the
plan's commands, the toolchain's files are still those the key names, and, after a preprocess, it
compiled the memo's texts byte for byte (``trace_scan._compile_scanned`` hands both over). So a
header edited between the two reads, a tool switched while nvcc ran, or a seam that changed the
command line in a way the key does not name keeps nothing.

A trace compiles in directories of its own each time: its run directory, and in the serve a private
copy of the source (``serve/tree_record.py:private_copy``). Their names in the key and in the plan
are replaced by placeholders, so a repeat press finds the entry. So nothing whose bytes could
depend on those names is looked up or kept: a text that names one outside a line marker
(``__FILE__``), a text that uses ``__builtin_FILE``, ``__builtin_FILE_NAME``,
``__builtin_source_location`` or ``source_location`` anywhere, which can fold a name into a
number no byte of the cubin shows (the toolkit's own headers count too, so a kernel that includes
CUB, Thrust, cuda_fp8.h, cuda_fp6.h, cuda_fp4.h or the cuda::std math, complex and memory headers is
never kept), a cubin that holds one, or a name that hashes the source's path (an anonymous namespace's,
or a static function's that nvcc did not inline, which cooperative_groups.h, cuda/barrier and several
cuda::std headers leave too). Nor is a failed or refused compile. ``KSCOPE_TRACE_MEMO=0`` turns the memo off.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence

from rsi_core import identity

MEMO_DIRNAME = ".trace_build_memo"
#: the store's bound on disk, kept on every put: the least recently used entries past it go
MAX_BYTES = 32 << 20
#: how long nvcc's plan or the device preprocess may take before the press compiles without the memo
TOOL_TIMEOUT_S = 60.0

# a GCC line marker, ``# <line> "<file>" <flags>``, its file quoted as a C string
_MARKER = re.compile(rb'^# \d+ "(?:[^"\\\n]|\\.)*".*$', re.M)
#: what can fold a file's name, a run directory's among them, into a value no byte of the cubin
#: shows (``__builtin_strlen(__builtin_FILE())``), wherever it is written: a default argument or
#: ``source_location::current`` names the caller's file
_FILE_BUILTIN = re.compile(
    rb"\b(?:__builtin_FILE(?:_NAME)?|__builtin_source_location|source_location)\b")
#: how every placeholder for a run's own directory starts; a text that holds it is never memoized
_HOLE = "\0@"
#: the placeholders for the compile's scratch: its intermediates, its cubin's directory, its times
_KEEP, _OUT, _TIME = (f"{_HOLE}{name}\0" for name in ("keep", "out", "time"))
#: mangled names that hash the path of the source: an anonymous namespace's, and a static function's
#: that nvcc did not inline (as twin_listing.py's marks)
_PATH_HASHED = (b"_GLOBAL__N_", b"_INTERNAL_")
#: one setting of nvcc's plan, ``NAME=value``, which nvcc exports to the tools it runs
_SETTING = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
#: what a preprocessing command line may hold for its shell words to be shlex's: no expansion,
#: redirection or escape
_PLAIN_LINE = re.compile(r'[\w\-=.,/+:@% "\t]*')


def enabled() -> bool:
    """On unless ``KSCOPE_TRACE_MEMO`` turns it off."""
    return os.environ.get("KSCOPE_TRACE_MEMO", "1").strip().lower() not in (
        "0", "false", "no", "off")


def memo_dir(workdir: Optional[str]) -> Optional[str]:
    """Where a trace keeps its memo (``sasstrace/memo.py:memo_dir``): its serve owner's directory,
    else beside the caller's work directory; None when the memo is off or there is neither."""
    if not enabled():
        return None
    from rsi_core import serve_mode
    from .sasstrace.memo import memo_dir as _memo_dir
    if workdir is None and not serve_mode.owned_memos():
        return None
    try:
        return _memo_dir(workdir, MEMO_DIRNAME)
    except OSError:
        return None                       # the owner's scope ended: nothing may be kept for it


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Compile:
    """One scanned compile of ``src`` into ``out`` with ``how``, the arguments the seam hands
    ``trace_scan._compile_scanned`` (``arch``, ``lineinfo``, ``opt``, ``extra``, ``nvcc_flags``),
    memoized in the store at ``root``. ``roots`` are the directories that are new on each trace.
    ``key`` is the text-keyed lookup's key, None when the memo did not look up (it cannot name
    the compile, or no hint matched); a compile it can name is still kept."""

    def __init__(self, root: str, src: str, out: str, how: dict, roots: Sequence[str]):
        from . import code_identity
        self.store = identity.Store(root, code_of=lambda: code_identity.code_of(),
                                    max_bytes=MAX_BYTES)
        # each spelling its own placeholder (as given, absolute, real), so a plan's line names
        # the same places again in another run's directories
        holes: Dict[str, str] = {}
        for i, r in enumerate(roots):
            for kind, spelled in zip("gar", (r, os.path.abspath(r), os.path.realpath(r))):
                if spelled:
                    holes.setdefault(spelled, f"{_HOLE}{i}{kind}\0")
        self._roots = holes
        self._src, self._out, self._how = src, out, how
        self._home = os.path.dirname(os.path.abspath(out))
        self.key: Optional[str] = None
        self.texts: List[bytes] = []
        self.plan: Optional[List[str]] = None
        self._asked = self._request()
        if self._asked is not None and self.store.get(self._hint) is not None:
            self.store.touch(self._hint)  # used now, so the sweep drops it after colder ones
            self._look_up()

    def _named(self, text: str, own: Dict[str, str]) -> str:
        """``text`` with each of this compile's directories (``own`` first: its scratch) named by
        its placeholder, the longest spelling first, so a directory inside another is named by
        itself."""
        for spelled, hole in sorted({**self._roots, **own}.items(), key=lambda kv: -len(kv[0])):
            text = text.replace(spelled, hole)
        return text

    def _named_bytes(self, data: bytes) -> bytes:
        for spelled, hole in sorted(self._roots.items(), key=lambda kv: -len(kv[0])):
            data = data.replace(os.fsencode(spelled), hole.encode())
        return data

    def _unnamed(self, text: str, own: Dict[str, str]) -> str:
        for spelled, hole in {**self._roots, **own}.items():
            text = text.replace(hole, spelled)
        return text

    def _plan_of(self, runs: List[str], keep: str, made: str) -> List[str]:
        return [self._named(line, {keep: _KEEP, made: _OUT}) for line in runs]

    def _argv(self, mine: str):
        """``(the command line the seam runs with its scratch in mine, the scratch's directory
        for intermediates, for the cubin, each scratch path's placeholder)``."""
        from . import nvtools
        from .trace_scan import scanned_flags
        how = self._how
        keep, made = os.path.join(mine, "keep"), os.path.join(mine, "out")
        times = os.path.join(mine, "time.csv")
        argv = nvtools.host_argv(
            self._src, os.path.join(made, os.path.basename(self._out)), arch=how["arch"],
            lineinfo=how["lineinfo"], opt=how["opt"], times=times,
            extra=scanned_flags(keep, extra=how["extra"], nvcc_flags=how.get("nvcc_flags")))
        return argv, keep, made, {keep: _KEEP, made: _OUT, times: _TIME}

    def _request(self) -> Optional[str]:
        """What a lookup knows before any preprocess -> the key of nvcc's plan for the command
        line, or None when the memo cannot name the request. Sets ``_hint``: that plus the main
        file's bytes, which a kept entry leaves behind so a later press preprocesses only when
        it might hit."""
        from . import nvtools
        from .toolchain_identity import UNREADABLE, nvcc_release
        from .trace_scan import scan_refusal
        if scan_refusal(extra=self._how["extra"], nvcc_flags=self._how.get("nvcc_flags")) is not None:
            return None                   # the compile refuses before it runs anything
        tools = nvcc_release()
        if UNREADABLE in tools:
            return None                   # a tool the key cannot name could change under it
        self._env = nvtools._tool_env()
        argv, _keep, _made, own = self._argv(os.path.join(self._home, "pp-memo"))  # names only
        self._named_argv = [self._named(w, own) for w in argv]
        self._envsha = _sha(json.dumps(sorted(self._env.items())).encode())
        self._tools = _sha(tools.encode())
        try:
            with open(self._src, "rb") as f:
                main = self._named_bytes(f.read())
        except OSError:
            return None
        asked = json.dumps({"plan": [self._named_argv, os.getcwd(), self._tools, self._envsha]})
        self._hint = json.dumps({"hint": asked, "main": _sha(main)})
        return asked

    def _plan_now(self) -> Optional[List[str]]:
        """nvcc's plan for the request: kept under ``_asked`` by the first press that needed
        it, which asked nvcc (``--dryrun``) in a scratch directory of the memo's own."""
        from . import nvtools
        from . import operation_budget as budget_clock
        plan = self.store.get(self._asked)
        if isinstance(plan, list):
            self.store.touch(self._asked)
            return plan
        with self._scratch() as mine:
            argv, keep, made, _own = self._argv(mine)
            if nvtools.nvcc_argv_refusal(argv) is not None:
                return None               # the compile refuses this command line, so no dry run starts
            got = budget_clock.run(argv + ["--dryrun"], capture_output=True, text=True,
                                   errors="replace", env=self._env, stdin=subprocess.DEVNULL,
                                   timeout=TOOL_TIMEOUT_S)
            if got.returncode != 0:
                return None
            plan = self._plan_of(nvtools.split_verbose(got.stderr)[0], keep, made)
        self.store.put(self._asked, identity.Reads.EMPTY, plan)
        return plan

    @contextlib.contextmanager
    def _scratch(self):
        """A scratch directory of the memo's own beside the compile's, with the plan's
        directories made in it."""
        from . import nvtools
        os.makedirs(self._home, exist_ok=True)
        with nvtools.scratch_dir("pp-", self._home) as mine:
            _argv, keep, made, _own = self._argv(mine)
            os.mkdir(keep)
            os.mkdir(made)
            yield mine

    def _look_up(self) -> None:
        """Run the plan's device preprocessing again and key the lookup on its texts."""
        plan = self._plan_now()
        if plan is None:
            return
        with self._scratch() as mine:
            _argv, keep, _made, own = self._argv(mine)
            texts = _preprocess([self._unnamed(line, own) for line in plan], keep, mine,
                                self._env)
        if texts is not None:
            self.key, self.texts, self.plan = self._key_of(plan, texts), texts, plan

    def _key_of(self, plan: List[str], texts: List[bytes]) -> Optional[str]:
        named = []
        for text in texts:
            body = _MARKER.sub(b"", text)
            if _HOLE.encode() in text or any(os.fsencode(s) in body for s in self._roots):
                return None               # __FILE__ or the like: the text names where it ran
            # the whole text, markers included: a raw string can hold a line that looks like a marker, and a
            # marker itself only names a file
            if _FILE_BUILTIN.search(text):
                return None               # it may fold where it ran into the cubin
            named.append(_sha(self._named_bytes(text)))
        return json.dumps({"argv": self._named_argv, "plan": plan, "texts": named,
                           "tools": self._tools, "env": self._envsha}, sort_keys=True)

    def load(self) -> Optional[bytes]:
        """The cubin kept for this compile, else None. A hit marks its build used, as the lookup
        marked the hint and the plan that led to it, so the store's sweep drops the least
        recently used first."""
        if self.key is None:
            return None
        value = self.store.get(self.key)
        try:
            cubin = base64.b64decode(value["cubin"], validate=True)
        except (KeyError, TypeError, ValueError):
            return None
        if _sha(cubin) != value.get("cubin_sha256"):
            return None
        self.store.touch(self.key)
        return cubin

    def keep(self, seen: dict, cubin: bytes) -> bool:
        """Keep ``cubin``, which the scanned compile made, ``seen`` saying what it ran and
        compiled (``_compile_scanned``'s) -> whether it was kept. The key is the texts nvcc's
        cicc compiled. Nothing is kept unless nvcc ran the plan's commands, with the toolchain
        the key names, and, when the memo preprocessed first, compiled the same texts, nor a
        cubin whose bytes depend on where it ran."""
        from .toolchain_identity import nvcc_release
        texts, runs, keep = seen.get("texts"), seen.get("runs") or [], seen.get("keep")
        made = _cubin_dir(runs)
        if self._asked is None or not texts or keep is None or made is None:
            return False
        if self.plan is not None and texts != self.texts:
            return False                  # a file changed between the memo's read and nvcc's
        plan = self.plan if self.plan is not None else self._plan_now()
        if plan is None or self._plan_of(runs, keep, made) != plan:
            return False
        key = self._key_of(plan, texts)
        if key is None or any(m in cubin for m in _PATH_HASHED) or any(os.fsencode(s) in cubin for s in self._roots):
            return False
        # every tool's file again, not a cache: one switched while nvcc ran made another cubin
        if _sha(nvcc_release().encode()) != self._tools:
            return False
        if not self.store.put(key, identity.Reads.EMPTY,
                              {"cubin": base64.b64encode(cubin).decode(),
                               "cubin_sha256": _sha(cubin)}):
            return False
        self.store.put(self._hint, identity.Reads.EMPTY, True)
        # the store sweeps itself once a day; the bound holds after every put instead
        identity.sweep(self.store.root, max_bytes=MAX_BYTES, every_s=0, wait=True)
        return True


def _preprocess(runs: List[str], keep: str, mine: str, env: dict) -> Optional[List[bytes]]:
    """The text each device preprocessing command of nvcc's plan (``runs``, its intermediates in
    ``keep``) writes when run again, in the environment nvcc gives it, into ``mine``; None when
    the plan cannot be run again as it stands."""
    from . import operation_budget as budget_clock
    from .trace_scan import _cicc_inputs
    inputs, bad = _cicc_inputs(runs, keep)
    if bad is not None:
        return None
    settings, commands = {}, []
    for line in runs:
        m = _SETTING.fullmatch(line)
        if m:
            settings[m.group(1)] = m.group(2)
        elif _PLAIN_LINE.fullmatch(line):
            commands.append(shlex.split(line))
    run_env = dict(env, **settings)
    texts = []
    for n, ii in enumerate(inputs):
        # the one command that writes the text cicc reads, run as nvcc's shell would run it
        writers = [w for w in commands if "-E" in w and w.count("-o") == 1
                   and w.index("-o") + 1 < len(w) and os.path.abspath(w[w.index("-o") + 1]) == ii]
        if len(writers) != 1:
            return None
        argv = list(writers[0])
        mine_ii = argv[argv.index("-o") + 1] = os.path.join(mine, f"{n}.ii")
        prog = shutil.which(argv[0], path=run_env.get("PATH"))
        if prog is None:
            return None
        argv[0] = prog
        got = budget_clock.run(argv, capture_output=True, env=run_env, stdin=subprocess.DEVNULL,
                               timeout=TOOL_TIMEOUT_S)
        if got.returncode != 0:
            return None
        with open(mine_ii, "rb") as f:
            texts.append(f.read())
    return texts


def _cubin_dir(runs: List[str]) -> Optional[str]:
    """The directory nvcc's one ptxas run wrote the cubin into, from its command lines."""
    from .trace_scan import _PTXAS_ARGV0, _PTXAS_LINE, _run_words
    outs = []
    for line in runs:
        if _PTXAS_LINE.match(line) and line.startswith(_PTXAS_ARGV0 + " "):
            argv, bad = _run_words(line, _PTXAS_ARGV0, "assembler (ptxas)")
            if bad is not None or argv.count("-o") != 1 or argv[-1] == "-o":
                return None
            outs.append(os.path.dirname(argv[argv.index("-o") + 1]))
    return outs[0] if len(outs) == 1 else None
