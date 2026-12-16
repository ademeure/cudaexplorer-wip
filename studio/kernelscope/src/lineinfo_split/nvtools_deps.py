"""A compile's dependencies and diagnostics (nvtools.py:scan_dependencies, device_dependencies and
arch_feature_defines; clip_stderr, compile_error_summary, failed_on_the_source and arch_refusal; and
resource_usage): the include closure nvcc's preprocessor reads, the arch's feature macros, the reading of a
failed compile's stderr, and cuobjdump's resource usage. nvtools.py re-exports every name here.

Tests patch names on nvtools.py, so the code here reads each name a test patches through :func:`_nv` when it
runs.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

from rsi_core import toolkit

from . import depscache
from .nvtools_compile import _tool_env, nvcc_argv_refusal, server_flags, shell_live_path


def _nv():
    """nvtools.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import nvtools
    return nvtools


#: cuobjdump resource names -> build reply keys (LOCAL holds spills and local arrays)
_RESOURCE_KEYS = {"REG": "registers", "SHARED": "shared_bytes",
                  "LOCAL": "local_bytes", "STACK": "stack_bytes"}


def resource_usage(cubin_path: str, timeout: float = 30.0):
    """``({symbol: {registers, shared_bytes, local_bytes, stack_bytes}}, None)`` from
    ``cuobjdump --dump-resource-usage`` (SHARED includes the arch's reservation), or ``(None, why)``.
    cuobjdump is the compile toolkit's (``rsi_core.toolkit.cuda_tool``: ``$CUOBJDUMP``, then ROOT before
    ``$CUDA_BIN`` and PATH), as every cubin reader's is, else the bare name."""
    try:            # under an epoch the root's, or a refusal (the bare name could run another release's)
        exe = toolkit.resolve("cuobjdump", lambda: toolkit.cuda_tool("cuobjdump", "CUOBJDUMP"),
                              override="CUOBJDUMP")
    except ValueError:              # the reply goes to the poster, so it names the variable, not the path
        return None, ("cuobjdump did not run: $CUOBJDUMP names no executable file"
                      if toolkit.EPOCH is None else
                      f"cuobjdump did not run: no CUDA {toolkit.EPOCH} cuobjdump (toolkit epoch)")
    exe = exe or "cuobjdump"
    try:
        r = subprocess.run([exe, "--dump-resource-usage", cubin_path],
                           capture_output=True, text=True, timeout=timeout, env=_tool_env())
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"cuobjdump did not run: {type(exc).__name__}"
    if r.returncode != 0:
        return None, f"cuobjdump exited {r.returncode}"
    out, fn = {}, None
    for line in r.stdout.splitlines():
        m = re.match(r"\s*Function\s+(\S+?):?\s*$", line)
        if m:
            fn = m.group(1)
            continue
        if fn is not None and "REG:" in line:
            row = {}
            for k, v in re.findall(r"\b([A-Z]+):(\d+)", line):
                if k in _RESOURCE_KEYS:
                    row[_RESOURCE_KEYS[k]] = int(v)
            out[fn] = row
            fn = None
    if not out:
        return None, "cuobjdump printed no per-function resource usage"
    return out, None


#: prefix of each command line ``nvcc --verbose`` / ``--dryrun`` writes to stderr
VERBOSE_MARK = "#$ "


def split_verbose(stderr: Optional[str]) -> Tuple[List[str], str]:
    """``nvcc --verbose`` stderr -> (its command lines in run order, the rest). Lines end at
    newlines only, as for the shell, so a form feed or U+2028 in a flag stays in its line."""
    runs, rest = [], []
    for line in re.findall(r"[^\n]*\n|[^\n]+$", stderr or ""):
        if line.startswith(VERBOSE_MARK):
            runs.append(line[len(VERBOSE_MARK):].rstrip("\n"))
        else:
            rest.append(line)
    return runs, "".join(rest)


#: one error-severity diagnostic line (cudafe, gcc, ptxas, nvcc), not the "N errors detected"
#: count or an echoed source line
_ERROR_LINE = re.compile(
    r"^(?:ptxas|nvlink|nvcc)\s+(?:error|fatal)\s*:"
    r"|[:)]\s+(?:catastrophic |fatal )?error\s*:", re.I)


#: a reply keeps a compile's stderr head (where a cascade's first error is) and tail
STDERR_KEEP = 4000
STDERR_HEAD = 1500


def clip_stderr(text: Optional[str], limit: int = STDERR_KEEP,
                head: int = STDERR_HEAD) -> str:
    """Cut ``text`` to ``limit`` chars keeping head and tail around ``... [N chars cut] ...``,
    on line ends when one is near (the UI matches diagnostics line by line). Idempotent."""
    text = text or ""
    if len(text) <= limit:
        return text
    marker_room = 40                    # "\n... [NNN chars cut] ...\n"
    if limit < 2 * marker_room:         # no room for a marker: the tail
        return text[len(text) - max(0, limit):]
    head = max(0, min(head, limit - marker_room))
    tail_n = max(0, limit - head - marker_room)
    h = text[:head]
    nl = h.rfind("\n")
    if nl >= head // 2:                 # end the head on a whole line
        h = h[:nl + 1]
    t = text[len(text) - tail_n:] if tail_n else ""
    nl = t.find("\n")
    if 0 <= nl < tail_n // 2:           # start the tail on a whole line
        t = t[nl + 1:]
    cut = len(text) - len(h) - len(t)
    sep = "" if h.endswith("\n") or not h else "\n"
    return f"{h}{sep}... [{cut} chars cut] ...\n{t}"


def compile_error_summary(stderr: str) -> str:
    """The first error, directory-free, plus how many followed (``f.cu(774): error: ... (and
    23 more errors)``), read from the whole stderr: callers keep only its tail."""
    lines = [ln.strip() for ln in (stderr or "").splitlines()
             if _ERROR_LINE.search(ln.rstrip())]
    if not lines:
        return "nvcc failed without printing an error line"
    first = re.sub(r"^\S*/", "", lines[0])
    more = len(lines) - 1
    return first + (f" (and {more} more error{'s' if more > 1 else ''})"
                    if more else "")


# A diagnostic line, anchored where the tool prints it, so source text nvcc echoes (indented) never counts:
# ptxas's "ptxas <file>, line N; error   : <msg>" and the front end's "<file>(N): error: <msg>". ptxas's closing
# "fatal : Ptx assembly aborted" names nothing; nvcc's own errors are never about a missing instruction.
_DIAG_LINE = re.compile(r"^ptxas\b[^\n]*?;\s*error\s*:\s*(?P<ptxas>.*)$"
                        r"|^\S[^\n]*?\(\d+\): (?:catastrophic )?error(?: #[\w-]+)?: (?P<front>.*)$"
                        r"|^nvcc (?:error|fatal)\s*:\s*(?P<nvcc>.*)$")
# A failed compile is a verdict on the source only when a tool names a place in it: the front end's
# "<file>(N): error" or catastrophic error, "At end of source: error", the host compiler's
# "<file>:N:M: error:" or "fatal error:", or ptxas's "<file>, line N; error" (or "; fatal", its
# parse error, which inline-asm typos give). The place leads the
# line and its path holds no quote or ": ", so a diagnostic quoted inside a warning never counts. A
# bare "nvcc fatal" or "ptxas fatal" names no place: an unresolved extern or a bad -arch takes the
# slower path that compiles again, which is still right. No pattern tells a failed read (EIO on an
# include) from the source's error, so this is only the filter: verify confirms a verdict with a
# second compile before anything reports it.
_LOC = r'(?:(?!: )[^"\s])(?:(?!: )[^"\n])*?'
_SOURCE_DIAG = re.compile(r"^" + _LOC + r"\(\d+\): (?:catastrophic )?error\b"
                          r"|^At end of source: (?:catastrophic )?error\b"
                          r"|^" + _LOC + r":\d+(?::\d+)?: (?:fatal )?error:"
                          r"|^ptxas " + _LOC + r", line \d+; (?:error|fatal)\s*:", re.M)
# Words of a machine that ran short, even on a located line: cicc out of memory reports itself as a
# catastrophic error at whatever header it was reading.
_RESOURCE = re.compile(r"out of memory|Memory allocation failure|Cannot allocate memory"
                       r"|No space left on device|File too large|Too many open files"
                       r"|Resource temporarily unavailable|virtual memory exhausted"
                       r"|Failed to preprocess host compiler properties", re.I)
# A tool that died: nvcc's own report, or the shell's words for a signal (under nvcc --threads N a
# killed child leaves a bare "Killed" and exit 255).
_TOOL_DIED = re.compile(r"died (?:due to signal|with status)"
                        r"|^(?:Killed|Aborted|Terminated|Bus error|Segmentation fault"
                        r"|File size limit exceeded|CPU time limit exceeded)\b", re.M)


_TMPXFT = re.compile(r"tmpxft_[0-9a-f]+_[0-9a-f]+-\d+")


def located_diagnostics(stderr: Optional[str]) -> frozenset:
    """The located diagnostic lines of a compile (``_SOURCE_DIAG``): two compiles failed the same
    way when these are equal. nvcc's temporary names (``tmpxft_...``) are folded, because ptxas
    names the PTX it was handed; nothing else is."""
    return frozenset(_TMPXFT.sub("tmpxft", ln.rstrip()) for ln in (stderr or "").splitlines()
                     if _SOURCE_DIAG.match(ln))


def failed_on_the_source(result) -> bool:
    """Whether a failed compile says the source is wrong: nvcc exited 1 to 127, or 255 (its exit
    when ptxas rejects the PTX, an arch refusal among them), printed a diagnostic located in the
    source, no tool died and nothing ran short. 128 to 254 is a shell's signal death (137 is
    SIGKILL). Anything else is worth compiling again."""
    rc = getattr(result, "returncode", None)
    if not isinstance(rc, int) or not (1 <= rc <= 127 or rc == 255):
        return False
    err = getattr(result, "stderr", None) or ""
    return (bool(_SOURCE_DIAG.search(err)) and not _TOOL_DIED.search(err)
            and not _RESOURCE.search(err))


# clip_stderr's marker: the cut middle may hold the one error that is not about the arch
_CLIPPED = re.compile(r"^\.\.\. \[\d+ chars cut\] \.\.\.$", re.M)
# CUDA 13.4's words (the ptxas and cudafe++ format strings) for "the target arch lacks this", each naming what.
_ARCH_LACKS = (re.compile(r"^(?:Instruction|Feature) '(?P<what>[^']+)' not supported on \.target '(?P<arch>sm_\w+)'"),
               re.compile(r"^(?:Instruction|Feature) '(?P<what>[^']+)' cannot be compiled for architecture "
                          r"'(?P<arch>sm_\w+)'"),
               re.compile(r"^Unsupported instruction '(?P<what>[^']+)' used when compiling for '(?P<arch>sm_\w+)'"),
               re.compile(r"^(?P<what>\S+) is not supported for this GPU architecture"),
               re.compile(r"^cannot specify (?P<what>.+?) for this GPU architecture"))
_ARCH_FLOOR = re.compile(r"^(?:Instruction|Feature|Modifier) '(?P<what>[^']+)'(?: on '[^']+')? requires "
                         r"\.target (?P<floor>sm_\d+\w*)(?: or higher)?")
_ARCH_MISSING_CAP = 8


def arch_refusal(stderr: Optional[str], arch: Optional[str]) -> Optional[dict]:
    """What a failed build's target arch lacks, by the compiler's own lines: ``{"arch", "missing",
    "floor"}``. None unless every error line says the arch lacks something, because another GPU fixes
    nothing for a typo beside it, and None for a clipped stderr, whose cut middle is unread. ``floor`` is the highest "requires .target sm_N or higher" when every
    missing name came with one, else None: a floor says nothing about a name that came without one."""
    if _CLIPPED.search(stderr or ""):
        return None
    missing: List[str] = []
    floors: List[str] = []
    unfloored = False
    for ln in (stderr or "").splitlines():
        d = _DIAG_LINE.match(ln.rstrip())
        if not d:
            continue
        msg = d.group("ptxas") or d.group("front")
        if msg is None:
            return None                        # nvcc's own error: not a missing instruction
        m = _ARCH_FLOOR.match(msg)
        if m:
            missing.append(m.group("what"))
            floors.append(m.group("floor"))
            continue
        for rx in _ARCH_LACKS:
            m = rx.match(msg)
            if m:
                missing.append(m.group("what"))
                unfloored = True
                if "arch" in rx.groupindex:
                    arch = arch or m.group("arch")
                break
        else:
            return None
    if not missing:
        return None
    floor = None if unfloored or not floors else max(floors, key=lambda a: int(re.sub(r"\D", "", a)))
    return {"arch": arch, "missing": list(dict.fromkeys(missing))[:_ARCH_MISSING_CAP],
            "floor": floor}


#: forced make target for ``nvcc -M``: a derived one makes "the first colon" land inside a
#: filename like ``src:colon.cu``
DEP_TARGET = "__kscope_deps__"


#: nvcc's own dependency options, which it refuses beside -E ("'-MD'/'-MMD' is not supported
#: when '-E' is also specified"), and the ones of them that take a value
_DEP_FLAGS = ("-M", "-MM", "-MD", "-MMD", "-MP", "--generate-dependencies",
              "--generate-nonsystem-dependencies", "--generate-dependencies-with-compile",
              "--generate-nonsystem-dependencies-with-compile", "--generate-dependency-targets")
_DEP_VALUED = ("-MF", "-MT", "--dependency-output", "--dependency-target-name")
#: options whose spaced value is another tool's flag, a file's, a directory's or a macro's
#: name, which stays whatever it spells (an options file's own flags are not read here)
_PASS_ON = ("-Xcompiler", "--compiler-options", "-Xptxas", "--ptxas-options", "-Xlinker",
            "--linker-options", "-Xnvlink", "--nvlink-options", "-Xarchive", "--archive-options",
            "-Xfatbin", "--fatbin-options", "-Xcudafe", "-optf", "--options-file", "-include",
            "--pre-include", "-I", "--include-path", "-isystem", "--system-include", "-D",
            "--define-macro", "-U", "--undefine-macro", "-o", "--output-file", "-odir",
            "--output-directory", "-ccbin", "--compiler-bindir", "-L", "--library-path", "-l",
            "--library", "--keep-dir", "-x", "--x")


def without_dependency_flags(flags: List[str]) -> List[str]:
    """``flags`` without nvcc's dependency options, which only say where a build writes its rule,
    which nvcc refuses beside -E, and which beside -M write the rule to the build's own file
    rather than to the scan's output."""
    out, it = [], iter(flags)
    for w in it:
        if w in _PASS_ON:
            out.append(w)
            value = next(it, None)
            if value is not None:
                out.append(value)
            continue
        if w in _DEP_FLAGS:
            continue
        if w in _DEP_VALUED:
            next(it, None)
            continue
        if any(w.startswith(n + "=") or (not n.startswith("--") and w.startswith(n))
               for n in _DEP_VALUED):
            continue
        out.append(w)
    return out


#: flags that name the target themselves, past the ``-arch`` a scan is given
_ARCH_FLAGS = ("-arch", "--gpu-architecture", "-code", "--gpu-code", "-gencode",
               "--generate-code")
#: arch_feature_defines' answers, by nvcc's path and file identity, arch and flags; a failed dry
#: run is never kept, so a passing hiccup does not outlive itself
_FEATURE_DEFINES: Dict[tuple, Tuple[str, ...]] = {}


def arch_feature_defines(arch: str, flags: Optional[List[str]] = None
                         ) -> Optional[Tuple[str, ...]]:
    """The ``-D__CUDA_ARCH...`` macros nvcc's cubin compile with ``flags`` defines for ``arch``
    that its ``-E`` leaves out (``__CUDA_ARCH_SPECIFIC__``, ``__CUDA_ARCH_FAMILY_SPECIFIC__`` and
    ``__CUDA_ARCH_FEAT_SM120_ALL`` for sm_120a, under CUDA 13.4), so a scan with ``-E`` reads the
    branches the compile does; None when nvcc's dry run does not say. The flags go to the dry
    run too, because one can name the target itself (``--gpu-architecture``, ``-code``)."""
    flags = [str(f) for f in without_dependency_flags(list(flags or []))]
    # the environment's nvcc flags and an options file can name the target too, unseen here,
    # and an options file can change under the same name
    env = _tool_env()
    env_flags = tuple(env.get(k, "") for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"))
    optf = any(f.startswith(("-optf", "--options-file")) for f in flags)
    if re.fullmatch(r"sm_\d+", arch or "") and not any(env_flags) and not optf and not any(
            f.startswith(_ARCH_FLAGS) for f in flags):
        return ()                  # a plain target: its compile defines no arch-specific macro
    nvcc = _nv().tool_path("nvcc")
    try:
        st = os.stat(shutil.which(nvcc) or nvcc)
    except OSError:
        return None
    key = (nvcc, st.st_ino, st.st_size, st.st_mtime_ns, arch, tuple(flags), env_flags)
    hit = None if optf else _nv()._FEATURE_DEFINES.get(key)
    if hit is not None:
        return hit
    out = _probe_feature_defines(nvcc, arch, flags)
    if out is not None and not optf:
        if len(_nv()._FEATURE_DEFINES) >= 256:
            _nv()._FEATURE_DEFINES.clear()
        _nv()._FEATURE_DEFINES[key] = out
    return out


def _probe_feature_defines(nvcc: str, arch: str, flags: List[str]) -> Optional[Tuple[str, ...]]:
    def said(mode):
        argv = [nvcc, *mode, f"-arch={arch}", *flags, "--dryrun", "-x", "cu", os.devnull, "-o", os.devnull]
        if nvcc_argv_refusal(argv) is not None:
            return None                          # the build's flags hold what nvcc must not be started with
        try:
            cp = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=60,
                                env=_tool_env())
        except Exception:                        # noqa: BLE001 — no answer, said by None
            return None
        if cp.returncode != 0:
            return None
        return set(re.findall(r"-D(__CUDA_ARCH\w*(?:=\d+)?)", cp.stdout + cp.stderr))
    full, pre = said(["-cubin"]), said(["-E", "-cubin"])
    if not full or pre is None:
        return None
    return tuple("-D" + d for d in sorted(full - pre))


def dep_argv(src_path: str, arch: str = "sm_89", opt: str = "-O3",
             extra: Optional[List[str]] = None) -> List[str]:
    cmd = [_nv().tool_path("nvcc"), f"-arch={arch}", opt, "-M", "-MT", DEP_TARGET,
           src_path]
    if extra:
        # a build's own -MD -MF would take the rule this scan reads from stdout
        cmd[3:3] = without_dependency_flags(list(extra))
    return cmd + server_flags()


def parse_dep_rule(text: str, gcc: bool = False) -> Optional[List[str]]:
    """Absolute paths from a ``nvcc -M -MT <DEP_TARGET>`` make rule, in a person's backend only
    those its read jail shows (toolbox.visible_only), since a #line's name is listed too. Each path
    keeps its spelling, made absolute but not normalised, because removing ".." by text names
    another file when the path follows a symlinked directory: gcc reads ``link/../dep.cuh`` from
    where the link leads, and a key that hashed ``dep.cuh`` instead served an old build after the
    header changed.

    The two writers quote a name differently. nvcc's own rule puts a backslash before a blank and
    writes ``$`` and ``#`` as they are. ``gcc``: the host compiler's rule (the device pass's ``-MD``)
    writes ``$`` as ``$$``, puts a backslash before a blank or ``#`` and doubles the backslashes
    already before one, and leaves every other backslash as it is (``dollar$.h`` was read as
    ``dollar$$.h``, a file that does not exist)."""
    head, sentinel, rhs = text.partition(DEP_TARGET)
    if not sentinel:
        return None
    rhs = rhs.lstrip()
    if rhs.startswith(":"):
        rhs = rhs[1:]
    rhs = rhs.replace("\\\n", " ")
    out = _gcc_rule_names(rhs) if gcc else _nvcc_rule_names(rhs)
    seen = set()
    paths = []
    from .toolbox import spelled_path, visible_only
    for dep in out:
        ap = spelled_path(dep)
        if ap not in seen:
            seen.add(ap)
            paths.append(ap)
    return visible_only(paths) or None


def _nvcc_rule_names(rhs: str) -> List[str]:
    """The names of nvcc's rule, split at blanks: a backslash makes the next character literal."""
    out: List[str] = []
    token = ""
    esc = False
    for ch in rhs:
        if esc:
            token += ch
            esc = False
        elif ch == "\\":
            esc = True
        elif ch.isspace():
            if token:
                out.append(token)
                token = ""
        else:
            token += ch
    if token:
        out.append(token)
    return out


def _gcc_rule_names(rhs: str) -> List[str]:
    """The names of the host compiler's rule, split at blanks: ``$$`` is one ``$``, and a run of
    backslashes before a blank or ``#`` is halved, an odd one making that character literal. Any other
    backslash is part of the name."""
    out: List[str] = []
    token = ""
    i = 0
    while i < len(rhs):
        ch = rhs[i]
        if ch == "\\":
            j = i
            while j < len(rhs) and rhs[j] == "\\":
                j += 1
            n = j - i
            if j < len(rhs) and rhs[j] in " \t#":
                token += "\\" * (n // 2)
                if n % 2:
                    token += rhs[j]
                    j += 1
            else:
                token += "\\" * n
            i = j
            continue
        if ch == "$" and rhs[i + 1:i + 2] == "$":
            token += "$"
            i += 2
            continue
        if ch.isspace():
            if token:
                out.append(token)
                token = ""
        else:
            token += ch
        i += 1
    if token:
        out.append(token)
    return out


def dependency_spellings(src_path: str, arch: str = "sm_89", opt: str = "-O3",
                         extra: Optional[List[str]] = None, cancel=None) -> Optional[List[str]]:
    """The preprocessor's include closure, each path as it spelled it (parse_dep_rule), or None. Never memoised: the proof's mirror (verify._nvcc_only_headers) asks
    which file each spelling names in the tree as it is now."""
    if shell_live_path(src_path) is not None:
        return None                     # nvcc's own shell would read the name, so no nvcc starts
    try:
        r = _nv()._run_group_cancellable(dep_argv(src_path, arch=arch, opt=opt, extra=extra),
                                   cancel, timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        r.stdout.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return _nv().parse_dep_rule(r.stdout)


def device_dependencies(src_path: str, arch: str = "sm_89", opt: str = "-O3",
                        extra: Optional[List[str]] = None,
                        cancel=None) -> Tuple[Optional[List[str]], str]:
    """Every file the device pass's preprocessor reads, the main source among them, as its rule
    names them -> ``(paths, "")`` or ``(None, why)``. A cubin's compile runs the device pass
    alone, where ``__CUDA_ARCH__`` and the arch feature macros are defined, so a header included
    only under them is in this list and not in ``nvcc -M``'s. The device pass's preprocessor is
    the host compiler's, which writes the rule. ``cancel``: polled while nvcc runs, and a fired
    one kills its process group."""
    unsafe = shell_live_path(src_path)
    if unsafe is not None:
        return None, "the device-pass dependency scan did not run: " + unsafe
    flags = without_dependency_flags(list(extra or []))
    # -E leaves out the arch macros the cubin compile defines, which can guard an include
    macros = arch_feature_defines(arch, flags)
    if macros is None:
        return None, (f"nvcc's dry run did not say which macros its compile defines for {arch}, "
                      "so the device-pass dependency scan cannot preprocess as it does")
    with tempfile.TemporaryDirectory(prefix="kscope-device-deps.") as d:
        rule = os.path.join(d, "device.d")
        if "," in rule:
            return None, (f"the device-pass dependency scan's rule file {rule} holds a comma, "
                          "which -Xcompiler would split")
        # the compile's optimization level reaches the device pass's preprocessor (__OPTIMIZE__)
        argv = [_nv().tool_path("nvcc"), "-E", "-cubin", f"-arch={arch}", opt, *macros, *flags,
                *server_flags(), src_path, "-o", os.devnull, f"-Xcompiler=-MD,-MF,{rule},-MT,{DEP_TARGET}"]
        try:
            # in the caller's session, so a kill of the worker sweeps it
            cp = _nv()._run_group_cancellable(argv, cancel, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, f"the device-pass dependency scan did not run ({type(e).__name__}: {e})"
        if cancel is not None and cancel():
            return None, "the device-pass dependency scan was stopped by a cancel"
        if cp.returncode != 0:
            said = clip_stderr(cp.stderr or "").strip().splitlines()
            return None, ("the device-pass dependency scan (nvcc -E -cubin) failed"
                          + (f": {said[0]}" if said else ""))
        try:
            with open(rule, "rb") as f:
                text = f.read().decode("utf-8")
        except (OSError, UnicodeDecodeError) as e:
            return None, f"the device-pass dependency scan wrote no readable rule ({e})"
    paths = _nv().parse_dep_rule(text, gcc=True)
    if not paths:
        return None, "the device-pass dependency scan listed no file"
    return paths, ""


def scan_dependencies(src_path: str, arch: str = "sm_89", opt: str = "-O3",
                      extra: Optional[List[str]] = None,
                      cancel=None) -> Optional[List[str]]:
    """The preprocessor's include closure with compile-matching flags, or an explicit failure.
    nvcc's ``-M`` preprocesses the device pass (``__CUDA_ARCH__`` and the arch feature macros
    defined) as well as the host pass and lists what either reads, so a header included only
    under ``__CUDA_ARCH__`` is in it (CUDA 13.4's dry run shows both ``gcc -E`` steps)."""
    def _scan() -> Optional[List[str]]:
        try:
            # bounded: serve/buildmemo.AsyncDepScan runs this on a daemon thread, and a hung
            # `nvcc -M` would live forever (observed scans take ~0.5 s)
            r = _nv()._run_group_cancellable(
                dep_argv(src_path, arch=arch, opt=opt, extra=extra),
                cancel, timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0:             # includes rc -9 on cancel
            return None
        try:
            # a path that is not UTF-8 has no name the memo, the caches and the page can carry:
            # no dependency list (each caller then rescans or refuses), never a replaced name
            r.stdout.encode("utf-8")
        except UnicodeEncodeError:
            return None
        return _nv().parse_dep_rule(r.stdout)

    if shell_live_path(src_path) is not None:
        return None                     # nvcc's own shell would read the name, so no nvcc starts
    # an already-cancelled call never gets a cached result
    if cancel is not None and cancel():
        return _scan()
    return depscache.scan_or_reuse(src_path, arch, opt, extra, _scan)
