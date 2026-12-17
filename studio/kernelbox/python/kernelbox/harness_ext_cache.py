"""Per-workspace torch-extension build cache across child, parent and router.

The child offers only builds torch imported; the parent derives keys from its own facts and
checks the bytes; the router (:mod:`kernelbox.harness_ext_store`) picks the caller's workspace.
Every load verifies sha256, tenant bytes never cross workspaces, and an unknown build dependency
means a rebuild. Standard library only when it loads: the tree digest imports rsi_core.treewalk
when it first keys a directory, and the child imports torch."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time

# Caller configs are discarded: only the router and parent author this field.
CONFIG_FIELD = "_kbox_ext_cache"
# Bump to orphan every entry.
KEY_VERSION = 1
SPILL_IN = "ext_cache/in"
SPILL_OUT = "ext_cache/out"

OUT_MAX_PER_ITEM = 8
SHIP_MAX_ENTRIES = 16
#: a content-hashed path tree may hold this many files / bytes per call
TREE_MAX_FILES = 4096
TREE_MAX_BYTES = 64 << 20
RECORD_MAX_BYTES = 8 << 20

# Build environment paths are keyed by content outside the image.
ENV_KEYED = ("PATH", "CXX", "CC", "CUDA_HOME", "CUDA_PATH", "CUDAHOSTCXX",
             "CUDA_INC_PATH", "CUDNN_HOME", "CUDNN_PATH", "PYTORCH_NVCC",
             "ROCM_HOME", "ROCM_PATH", "PYTORCH_ROCM_ARCH", "TORCH_XPU_ARCH_LIST",
             "TORCH_CUDA_ARCH_LIST", "TORCH_DONT_CHECK_COMPILER_ABI",
             "LD_LIBRARY_PATH", "LD_RUN_PATH", "SOURCE_DATE_EPOCH")
_PATH_TOOLS = ("ninja", "c++", "g++", "gcc", "cc", "nvcc", "ld", "as", "ar")
# Keyed by value, not as paths.
_ENV_NOT_PATHS = ("TORCH_CUDA_ARCH_LIST", "TORCH_DONT_CHECK_COMPILER_ABI",
                  "PYTORCH_ROCM_ARCH", "TORCH_XPU_ARCH_LIST", "SOURCE_DATE_EPOCH")
# Cacheable only with the image's own value.
ENV_UNCACHEABLE = ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH",
                   "LIBRARY_PATH", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
                   "NVCC_CCBIN", "GCC_EXEC_PREFIX", "COMPILER_PATH",
                   "DEPENDENCIES_OUTPUT", "SUNPRO_DEPENDENCIES",
                   # nvcc.profile appends these from the environment.
                   "INCLUDES", "SYSTEM_INCLUDES", "LIBRARIES", "CUDAFE_FLAGS",
                   "PTXAS_FLAGS", "CICC_PATH", "NVVMIR_LIBRARY_DIR",
                   # The host compiler's and loader's own.
                   "GCC_COMPARE_DEBUG", "COLLECT_GCC", "COLLECT_GCC_OPTIONS",
                   "COLLECT_LTO_WRAPPER", "OBJCPLUS_INCLUDE_PATH", "LD_PRELOAD",
                   "LD_AUDIT",
                   # No depfiles: the headers a build read cannot be listed.
                   "TORCH_EXTENSION_SKIP_NVCC_GEN_DEPENDENCIES")

_PATH_PREFIXES = ("-I", "-isystem", "-iquote", "-idirafter", "-include",
                  "-imacros", "-L", "-B", "-T", "--include-path=", "--library-path=",
                  "--pre-include=", "-Xlinker")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_STAGING = "@staging"
_BUILD = "@build"
# Bounds on external-header depfile rows and their JSON.
DEPS_MAX = 128
DEPS_JSON_MAX = 64 << 10
# Caps charge the body, the dependency JSON and per-entry overhead.
ENTRIES_MAX = 256
ENTRY_OVERHEAD = 4096


class NotCacheable(Exception):
    """This call is built as before and not cached; the message says why."""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def cache_key(record: dict, facts: dict) -> str:
    """sha256 of the call's record and the container's facts."""
    blob = canonical({"v": KEY_VERSION, "record": record, "facts": facts})
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


def _cmd_version(argv: list) -> "str | None":
    exe = shutil.which(argv[0])
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, *argv[1:]], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=30)
    except Exception:                                    # noqa: BLE001
        return None
    text = (proc.stdout or "") + (proc.stderr or "")
    return f"rc={proc.returncode} " + "\n".join(text.strip().splitlines()[:4])


def _nvcc() -> str:
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home and os.path.isfile(os.path.join(home, "bin", "nvcc")):
        return os.path.join(home, "bin", "nvcc")
    return "nvcc"


def host_facts(gpu_type: "str | None" = None) -> dict:
    """What the container is, measured by the parent before the child runs: the image, torch,
    nvcc, the host compiler, the Python ABI. Never raises."""
    import importlib.metadata
    import sysconfig
    try:
        torch_version = importlib.metadata.version("torch")
    except Exception:                                    # noqa: BLE001
        torch_version = None
    return {
        "image": os.environ.get("MODAL_IMAGE_ID"),
        "torch": torch_version,
        "nvcc": _cmd_version([_nvcc(), "--version"]),
        "cxx": _cmd_version([os.environ.get("CXX") or "c++", "--version"]),
        "python": sys.version,
        "soabi": sysconfig.get_config_var("SOABI"),
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "machine": platform.machine(),
        "libc": "-".join(platform.libc_ver()),
        "gpu_type": gpu_type if isinstance(gpu_type, str) else None,
    }


def _ce():
    import importlib
    return importlib.import_module("torch.utils.cpp_extension")


def _image_prefixes() -> list:
    """Image path names and targets as the parent measured them, so a CUDA_HOME set later by
    posted code cannot redefine the image."""
    out = []
    for p in (sys.prefix, sys.base_prefix, os.environ.get("CUDA_HOME"),
              os.environ.get("CUDA_PATH"), "/usr"):
        if p:  # a venv is often a link
            out.extend((os.path.abspath(p), os.path.realpath(p)))
    return sorted(set(out))


def _in_image(path: str, prefixes) -> bool:
    """Both the path name and its resolved target must be in the image."""
    return _under(os.path.abspath(path), prefixes) and _under(os.path.realpath(path), prefixes)


def _crosses_link(path: str) -> bool:
    """A directory on the way to ``path`` (or ``path`` itself) is a symlink: a '..' after it
    leaves the link's target, while ninja and the key read the name textually."""
    return os.path.realpath(path) != os.path.abspath(path)


def _under(path: str, prefixes) -> bool:
    return any(path == p or path.startswith(p.rstrip(os.sep) + os.sep)
               for p in prefixes)


class _Budget:
    def __init__(self):
        self.files = 0
        self.bytes = 0

    def take(self, nbytes: int) -> None:
        self.files += 1
        self.bytes += nbytes
        if self.files > TREE_MAX_FILES or self.bytes > TREE_MAX_BYTES:
            raise NotCacheable(f"the files the call names pass {TREE_MAX_FILES} "
                               f"files or {TREE_MAX_BYTES >> 20} MiB")


def _file_sha(path: str, budget: _Budget) -> str:
    st = os.stat(path)
    budget.take(st.st_size)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_digest(top: str, prefixes, budget: _Budget) -> str:
    """The digest of every file under ``top`` (a real directory), in os.walk's top-down order with
    each directory's files and subdirectories sorted. A directory that cannot be listed is left out,
    as os.walk leaves it; a file that goes or cannot be read during the walk raises. rsi_core is
    imported here, not when the module loads, which stays standard library only."""
    from rsi_core import treewalk

    h = hashlib.sha256()

    def skip_pyc(name: str, real_dir: str) -> bool:
        # Source is keyed; staged bytecode embeds changing mtimes.
        return os.path.basename(real_dir) == "__pycache__" and name.endswith(".pyc")

    # Directory links are not followed, so a directory that repeats an ancestor (a bind mount, or a
    # file system that reuses inode numbers) is walked as os.walk walked it, never cut.
    for entry in treewalk.walk_tree(top, skip_file=skip_pyc, follow_dir_symlinks=False, dedup_dirs=False):
        if entry.kind == "dir_link":
            # os.walk skips directory links that compilers follow.
            raise NotCacheable(f"a symlinked directory under {top}")
        if entry.kind not in ("file", "special", "broken"):
            # an entry this digest has no record for would leave its bytes out of the key
            raise NotCacheable(f"a {entry.kind} entry under {top} the tree digest cannot key")
        # the name as the os.walk loop spelled it, os.path.relpath(dir, top) joined to the file's
        # name, so a file at the top is "./a.h" and every stored key stays as it was
        rel = os.path.join(os.path.dirname(entry.rel) or ".", entry.name)
        full = entry.path
        # A fresh lstat, as the os.walk loop took of each file just before it read it: the walk's
        # own stat is older, and an entry replaced by a link since then is keyed as the link.
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            target = os.path.realpath(full)
            h.update(f"L {rel} -> {os.readlink(full)}\n".encode("utf-8", "replace"))
            if _under(target, prefixes):
                continue
            if os.path.isfile(target):
                h.update(_file_sha(target, budget).encode())
            continue
        if stat.S_ISREG(st.st_mode):
            h.update(f"F {rel} {st.st_mode & 0o777:o}\n".encode("utf-8", "replace"))
            h.update(_file_sha(full, budget).encode())
        else:
            h.update(f"O {rel} {stat.S_IFMT(st.st_mode)}\n".encode("utf-8", "replace"))
    return h.hexdigest()


def fingerprint(path: str, *, prefixes, budget: _Budget) -> "dict | None":
    """A path the build may read: its real name inside the image, its content
    elsewhere; None when absent."""
    if not os.path.lexists(path):
        return None
    real = os.path.realpath(path)
    if _in_image(path, prefixes):
        return {"image": real}
    if os.path.isdir(real):
        return {"tree": _tree_digest(real, prefixes, budget)}
    if os.path.isfile(real):
        return {"sha256": _file_sha(real, budget)}
    return {"other": stat.S_IFMT(os.stat(real).st_mode)}


def _norm(s: str, staging: "str | None") -> str:
    if staging:
        for root in {staging, os.path.realpath(staging)}:
            s = s.replace(root, _STAGING)
    return s


def _jsonable(value, staging):
    """An argument as JSON, the staging path spelled ``@staging``."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise NotCacheable("a non-finite number argument")
        return value
    if isinstance(value, str):
        return _norm(value, staging)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, staging) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise NotCacheable("a dict argument with a non-string key")
        return {_norm(k, staging): _jsonable(v, staging) for k, v in value.items()}
    raise NotCacheable(f"an argument of type {type(value).__name__}")


def _str_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return list(value)
    raise NotCacheable("a flag or path list that is not strings")


def _path_candidates(token: str, depth: int = 0) -> list:
    out = [token]
    for p in _PATH_PREFIXES:
        if token.startswith(p) and len(token) > len(p):
            out.append(token[len(p):])
    if token.startswith("-") and "=" in token:
        rest = token.split("=", 1)[1]
        out.append(rest)
        if depth < 2:                               # -Xcompiler=-I/a,-I/b
            for part in rest.split(","):
                if part and part != rest:
                    out.append(part)
                if part and depth < 2:
                    out.extend(_path_candidates(part, depth + 1)[1:])
    if depth < 2 and (token.startswith("-Wl,") or token.startswith("-Xcompiler,")
                      or token.startswith("-Xlinker,")):
        for part in token.split(",")[1:]:          # -Wl,-L/tmp/lib: the -L too
            if part:
                out.extend(_path_candidates(part, depth + 1))
    return out


def _no_flag_file(token: str) -> None:
    """Response and options files are uncacheable: the key cannot follow them."""
    if "@" in token:
        # -Wl,@f and -Xcompiler=@f read more flags.
        raise NotCacheable("a flag with '@' (a response file the key cannot follow)")
    if token in ("--options-file", "-optf") or token.startswith(("--options-file=", "-optf=")):
        raise NotCacheable("an nvcc options file (--options-file) the key cannot follow")


_SPLIT_NEXT = ("-Xcompiler", "-Xlinker", "--compiler-options", "--linker-options")


def _flat_flags(tokens: list) -> list:
    """Shell-split compound flags, including forwarded compiler and linker flags."""
    out = []
    for token in tokens:
        try:
            words = shlex.split(token) or [token]
        except ValueError:
            raise NotCacheable("a flag that does not parse as shell words") from None
        for w in words:
            out.append(w)
            if len(out) > 1 and out[-2] in _SPLIT_NEXT and "," in w:
                out.extend(p for p in w.split(",") if p)      # -Xcompiler -fPIC,-isystem/d
            for carrier in ("-Xcompiler=", "-Xlinker=", "-Xcompiler,", "-Xlinker,", "-Wl,", "-Wp,",
                            "--compiler-options=", "--compiler-options,", "--linker-options=",
                            "--linker-options,"):
                if w.startswith(carrier):
                    out.extend(p for p in w[len(carrier):].split(",") if p)
    return out


def _is_path_token(token: str) -> bool:
    """Only path-only flags normalize staging; -D and source text stay literal."""
    if any(c.isspace() for c in token):
        return False                    # "-I/x -DW=..." in one item: source text too
    if os.path.isabs(token) or token.startswith("./"):
        return True
    return any(token.startswith(p) and len(token) > len(p) for p in _PATH_PREFIXES)


_NOT_KEYED = ("verbose", "build_directory")
_SYSTEM_DIR_FLAGS = ("-isystem", "-idirafter", "--system-include", "--sysroot", "-isysroot",
                     "--include-directory-after")


# The Python that runs the harness, where the image's own ninja lives.
_PYTHON_PREFIXES = tuple({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix)})


def _image_program(path: str, prefixes) -> None:
    """A build program must resolve into the image or the harness's Python: a wrapper elsewhere
    may read files or run another compiler, and the key holds only its own bytes. By
    target, so /bin/g++ on a merged-/usr system is the image's /usr/bin/g++. A relative path
    (../cc, or a relative PATH entry) is refused, since ninja resolves it from the build dir."""
    if "/" in path and not os.path.isabs(path):
        raise NotCacheable("compiler outside the image: " + _short(path, 80))
    if not os.path.lexists(path):
        return
    roots = {*prefixes, *(os.path.realpath(p) for p in prefixes), *_PYTHON_PREFIXES}
    if not _under(os.path.realpath(path), roots):
        # the router keeps 120 characters of a skip reason: leave them to the path
        raise NotCacheable("compiler outside the image: " + _short(path, 80))


def default_build_dir(name: str) -> "str | None":
    """Where torch builds ``name`` without a build_directory
    (``_get_build_directory`` minus its mkdir)."""
    try:
        import torch
        ce = _ce()
        root = os.environ.get("TORCH_EXTENSIONS_DIR")
        if root is None:
            if torch.version.hip is not None:
                acc = f'rocm{torch.version.hip.replace(".", "")}'
            elif torch.version.cuda is not None:
                acc = f'cu{torch.version.cuda.replace(".", "")}'
            else:
                acc = "cpu"
            py = f'py{sys.version_info.major}{sys.version_info.minor}{getattr(sys, "abiflags", "")}'
            root = os.path.join(ce.get_default_build_root(), f"{py}_{acc}")
        return os.path.join(root, name)
    except Exception:                                    # noqa: BLE001
        return None


def image_env(environ=None) -> dict:
    """The build-relevant environment as the image set it (the devel base sets LIBRARY_PATH and
    LD_LIBRARY_PATH), read before posted code runs; a differing child value is posted code's."""
    environ = os.environ if environ is None else environ
    # An empty value is kept: "" and unset differ to a compiler (GCC_EXEC_PREFIX).
    return {k: environ[k] for k in (*ENV_UNCACHEABLE, *ENV_KEYED) if k in environ}


def build_record(fn: str, bound: dict, *, staging: "str | None",
                 arch_flags=None, env=None, cwd: "str | None" = None,
                 prefixes=None, image_environ: "dict | None" = None,
                 trees: "list | None" = None) -> dict:
    """The call's half of the key: its arguments, the files they name (by content outside the
    image), the build environment and torch's arch flags. Raises :class:`NotCacheable`.
    ``trees`` gets the real path of each directory keyed by its whole content."""
    env = os.environ if env is None else env
    cwd = os.getcwd() if cwd is None else cwd
    prefixes = _image_prefixes() if prefixes is None else prefixes
    name = bound.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise NotCacheable("the extension name is not a plain identifier")
    if bound.get("is_python_module", True) is not True:
        raise NotCacheable("is_python_module=False")
    if bound.get("is_standalone"):
        raise NotCacheable("is_standalone")
    if bound.get("sycl_sources") or bound.get("with_sycl") or bound.get("extra_sycl_cflags"):
        raise NotCacheable("a SYCL extension")
    base = image_environ or {}
    for var in ENV_UNCACHEABLE:
        if env.get(var) != base.get(var):
            raise NotCacheable(f"{var} was unset" if var not in env
                               else f"{var} is set" if var not in base
                               else f"{var} was changed")
    for arg in ("cpp_sources", "cuda_sources"):
        for text in _str_list(bound.get(arg)):
            _no_absence_probe(text.encode("utf-8", "replace"), arg)
    # ninja looks programs up from the build dir, the key from here: a relative or empty
    # entry (the cwd) can name a different program there.
    for entry in (env.get("PATH") or "").split(os.pathsep) if env.get("PATH") else ():
        if not os.path.isabs(entry):
            raise NotCacheable("relative PATH entry: " + (_short(entry, 80) or "'' (the cwd)"))
    budget = _Budget()
    files: dict = {}

    def note(label: str, path: str, search: bool = False) -> None:
        if "\x00" in path:
            raise NotCacheable("a path with a NUL")
        full = path if os.path.isabs(path) else os.path.join(cwd, path)
        if search and os.path.isdir(full) and not _in_image(full, prefixes) \
                and _crosses_link(full):
            raise NotCacheable("an include search dir outside the image crosses a symlink: "
                               + _short(_norm(path, staging), 60))
        keep(_norm(label, staging), full, fingerprint(full, prefixes=prefixes, budget=budget))

    def keep(label: str, full: str, fp) -> None:
        if fp is not None and files.get(label, fp) != fp:
            # two paths normalized to one label: the key would hold only the last
            raise NotCacheable("two paths share one key label: " + _short(label, 60))
        if fp is not None:
            files[label] = fp
            if trees is not None and "tree" in fp:
                trees.append(os.path.realpath(full))

    for var in ENV_UNCACHEABLE:  # the image's value; any other was refused above
        val = env.get(var)
        if not val:
            continue
        for w in _flat_flags([val]):
            _no_flag_file(w)
            for c in {*_path_candidates(w), *(p for p in w.split(os.pathsep) if p)}:
                note(f"env:{var}:{c}", c)
            if "/" not in w and not w.startswith("-"):
                found = shutil.which(w, path=env.get("PATH") or "")
                if found:
                    note(f"env:{var}:program:{w}", found)
    for var in ENV_KEYED:
        if var in _ENV_NOT_PATHS or var == "PATH" or not env.get(var):
            continue
        for part in str(env[var]).split(os.pathsep):
            if part:
                note(f"env:{var}:{part}", part)
    # Key the resolved build programs, not whole PATH directories.
    named = []
    for var in ("CXX", "CC", "CUDAHOSTCXX", "PYTORCH_NVCC"):
        try:                            # the shell ninja runs reads the quotes
            words = shlex.split(str(env.get(var) or ""))
        except ValueError:
            raise NotCacheable(f"{var} does not parse as a command") from None
        if any(w.startswith(("-", "@")) for w in words):
            # its flags reach the compiler past every flag check below (-isystem, a charset)
            raise NotCacheable(f"{var} carries compiler flags")
        named.extend(words)
    for tool in (*_PATH_TOOLS, *named):
        found = tool if "/" in tool else shutil.which(tool, path=env.get("PATH") or "")
        if found:
            _image_program(found, prefixes)
            note(f"path_tool:{tool}", found)
    for arg in ("extra_cflags", "extra_cuda_cflags", "extra_ldflags",
                "extra_include_paths"):
        tokens = _flat_flags(_str_list(bound.get(arg)))
        for i, token in enumerate(tokens):
            _no_flag_file(token)
            define = None
            if arg in ("extra_cflags", "extra_cuda_cflags"):
                _no_absence_probe(token.encode("utf-8", "replace"), arg)   # a -D is source text
                if token in ("-Xpreprocessor", "-I-") or token.startswith(
                        ("-iprefix", "-iwithprefix", "--include-prefix", "--include-with-prefix")) or (
                        token.startswith("-finput-charset=")
                        and token[16:].lower() not in ("utf-8", "utf8")):
                    # a flag passed on unread, or source text the directive search cannot read
                    raise NotCacheable(f"{_short(token, 40)}: a flag the cache cannot read past")
                define = (tokens[i + 1] if token in ("-D", "--define-macro") and i + 1 < len(tokens)
                          else token.split("=", 1)[1] if token.startswith("--define-macro=")
                          else token[2:] if token.startswith("-D") and len(token) > 2 else None)
                if define is not None:
                    # no tenant #if follows a -D body, so a call, paste or probe in it refuses
                    _n, body, func = _split_define(define.replace("=", " ", 1).encode(
                        "utf-8", "replace"))
                    if _RISKY_BODY.search(body) or (not func and _operand_like(body)) or (
                            _n in _SAFE_CALLS and _IDENT.search(body)):     # a builtin aliased
                        raise NotCacheable("a -D flag defines a macro that may probe: "
                                           + _short(define, 40))
                sysdir = (tokens[i + 1] if token in _SYSTEM_DIR_FLAGS and i + 1 < len(tokens)
                          else next((token[len(f):].lstrip("=") for f in _SYSTEM_DIR_FLAGS
                                     if token.startswith(f) and len(token) > len(f)), None))
                if sysdir is not None and not _in_image(
                        sysdir if os.path.isabs(sysdir) else os.path.join(cwd, sysdir), prefixes):
                    # gcc -MMD leaves system headers out of the depfile: nothing rechecks them
                    raise NotCacheable(f"{token.split('=')[0][:20]}: a system include dir "
                                       "outside the image")
            if arg != "extra_include_paths" and define is None \
                    and (i == 0 or tokens[i - 1] not in ("-D", "--define-macro")) and any(
                        not os.path.isabs(c) and ("/" in c or c in (".", ".."))
                        for c in (x.lstrip("=") for x in _path_candidates(token))
                        if not c.startswith(("-", '"', "'", "<", "$"))):
                # ninja runs the compiler and the linker in the build dir, while the key reads
                # from here; torch makes extra_include_paths absolute itself
                raise NotCacheable(f"{_short(token, 40)}: a relative path, which the "
                                   "compiler reads from the build dir")
            for cand in _path_candidates(token):
                note(f"{arg}:{cand}", cand, search=arg != "extra_ldflags")
            prog = None
            if token in ("-ccbin", "--compiler-bindir") and i + 1 < len(tokens):
                prog = tokens[i + 1]
            elif token.startswith(("-ccbin=", "--compiler-bindir=")):
                prog = token.split("=", 1)[1]
            elif token.startswith("-fuse-ld="):
                v = token.split("=", 1)[1]
                prog = v if "/" in v else f"ld.{v}"
            if prog:
                found = prog if "/" in prog else shutil.which(prog, path=env.get("PATH") or "")
                if not found:
                    raise NotCacheable(f"{token}: a program the key cannot find")
                _image_program(found, prefixes)
                note(f"{arg}:program:{prog}", found)
    if fn == "load":
        for src in _str_list(bound.get("sources")):
            full = src if os.path.isabs(src) else os.path.join(cwd, src)
            if os.path.isfile(full):
                data = _read_regular(full, TREE_MAX_BYTES)
                if data is None:
                    raise NotCacheable("a source that cannot be read")
                _no_absence_probe(data, _norm(src, staging))
            note(f"source:{src}", src)
            full = src if os.path.isabs(src) else os.path.join(cwd, src)
            note(f"source_dir:{src}", os.path.dirname(full) or ".", search=True)
    bdir = bound.get("build_directory")
    if bdir is not None:
        if not isinstance(bdir, str):
            raise NotCacheable("a build_directory that is not a string")
        full = bdir if os.path.isabs(bdir) else os.path.join(cwd, bdir)
        fp = fingerprint(full, prefixes=(), budget=budget)
        files["build_directory"] = fp
        keep("build_directory", full, fp)
    else:
        d = default_build_dir(name)
        if d is not None and os.path.lexists(d):
            keep("default_build_directory", d, fingerprint(d, prefixes=(), budget=budget))
    # Normalize staging only in paths: source and -D text change compiled bytes.
    args = {}
    for k, v in sorted(bound.items()):
        if k in _NOT_KEYED:
            continue
        if k in ("extra_include_paths", "sources"):
            args[k] = _jsonable(v, staging)
        elif k in ("extra_cflags", "extra_cuda_cflags", "extra_ldflags") \
                and isinstance(v, (list, tuple)):
            args[k] = [_norm(t, staging) if isinstance(t, str) and _is_path_token(t)
                       else _jsonable(t, None) for t in v]
        else:
            args[k] = _jsonable(v, None)
    return {
        "fn": fn,
        "name": name,
        "args": args,
        "files": files,
        "env": {k: env[k] for k in ENV_KEYED if k in env},
        "cwd": _norm(cwd, staging),
        "arch_flags": _jsonable(arch_flags, None),
    }


def build_deps(build_dir: str, *, staging: "str | None", prefixes=None,
               ninja: "str | None" = None, roots=None, keyed=()) -> dict:
    """``{path: sha256}`` of every header outside the image the build read, from
    ``ninja -t deps``, rechecked on a hit since the key cannot see text includes. Image
    headers under the ctime roots are skipped. :class:`NotCacheable` when an object
    lacks deps, the list is too big, or the tenant's own directives may probe for a header or
    include through a link (:class:`_Macros`), or a header outside the image lies outside the
    ``keyed`` directories, whose whole content the key covers."""
    prefixes = _image_prefixes() if prefixes is None else prefixes
    given = list(prefixes if roots is None else roots)
    all_roots = sorted({*(os.path.abspath(r) for r in given), *(os.path.realpath(r) for r in given)})
    exe = ninja or shutil.which("ninja")
    if not exe:
        raise NotCacheable("no ninja to list the headers the build read")
    try:
        proc = subprocess.run([exe, "-C", build_dir, "-t", "deps"], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=60)
    except Exception as exc:                             # noqa: BLE001
        raise NotCacheable(f"ninja -t deps failed: {type(exc).__name__}") from None
    if proc.returncode:
        raise NotCacheable("ninja -t deps failed")
    targets: dict = {}
    current = None
    for line in proc.stdout.splitlines():
        if line and not line[0].isspace():
            target, _, rest = line.partition(":")
            current = target.strip()
            targets[current] = {"valid": "(VALID)" in rest, "deps": []}
        elif line.strip() and current is not None:
            targets[current]["deps"].append(line.strip())
    if _crosses_link(build_dir):
        # the sources' own dir: a '..' include from main.cpp leaves the link's target
        raise NotCacheable("the build directory crosses a symlink")
    objects = [f for f in os.listdir(build_dir) if f.endswith(".o")]
    if not objects or any(not targets.get(o, {}).get("valid") for o in objects):
        raise NotCacheable("an object of the build has no valid depfile")
    real_build = os.path.realpath(build_dir)
    own = {os.path.join(real_build, f) for f in ("main.cpp", "cuda.cu", "sycl.sycl")}
    budget = _Budget()
    out: dict = {}
    macros = _Macros()
    for o in objects:
        for dep in targets[o]["deps"]:
            full = os.path.abspath(dep if os.path.isabs(dep) else os.path.join(build_dir, dep))
            # The name the compiler opened, not where a link points today.
            real = os.path.realpath(full)
            image = _in_image(full, prefixes)
            if real in own or (image and _under(full, all_roots) and _under(real, all_roots)):
                # The ctime roots cover name and target resolution;
                # absolute absence probes escape them.
                body = _read_regular(real, TREE_MAX_BYTES)
                if body is None:
                    raise NotCacheable("a header the build read cannot be read: " + _short(full))
                if real in own:
                    macros.read(body, real, _norm(full, staging))
                else:
                    _no_absolute_probe(body, full)
                continue
            if not image and _crosses_link(os.path.dirname(
                    dep if os.path.isabs(dep) else os.path.join(build_dir, dep))):
                # its dir is a search dir of the headers it includes
                raise NotCacheable("a header outside the image read through a symlink: "
                                   + _short(full, 60))
            if not image and (not _under(os.path.dirname(full), keyed)
                              or "__pycache__" in full.split(os.sep)):
                # a quoted include searches the dir of the name the compiler opened first (not a
                # link target's, and that dir crosses no link here), so a header made there later
                # would win unseen by the key; a tree's digest leaves out __pycache__
                raise NotCacheable("a header outside the image and the keyed dirs: "
                                   + _short(full, 60))
            abs_build = os.path.abspath(build_dir)
            label = (full.replace(abs_build, _BUILD, 1) if _under(full, [abs_build])
                     else full.replace(real_build, _BUILD, 1) if _under(full, [real_build])
                     else _norm(full, staging))
            if label in out:
                continue
            if not os.path.isfile(full):
                raise NotCacheable("a header the build read is gone")
            body = _read_regular(os.path.realpath(full), TREE_MAX_BYTES)
            if body is None:
                raise NotCacheable("a header the build read cannot be read")
            # Image headers outside the scanned roots need content and absence checks.
            _no_absence_probe(body, label)
            if not image:
                macros.read(body, os.path.realpath(full), label, where=os.path.dirname(full))
            budget.take(len(body))
            out[label] = hashlib.sha256(body).hexdigest()
            if len(out) > DEPS_MAX:
                raise NotCacheable(f"the build read more than {DEPS_MAX} headers outside the image")
    if len(canonical(out)) > DEPS_JSON_MAX:
        raise NotCacheable("the list of headers the build read is too long")
    macros.check(keyed)
    return out


def _deps_ok(deps: dict, *, build_dir: "str | None", staging: "str | None") -> bool:
    """Every header a stored build read still has the bytes it had."""
    budget = _Budget()
    for label, sha in deps.items():
        if label.startswith(_BUILD):
            if not build_dir:
                return False
            path = build_dir + label[len(_BUILD):]
        elif label.startswith(_STAGING):
            if not staging:
                return False
            path = staging + label[len(_STAGING):]
        else:
            path = label
        try:
            if not os.path.isfile(path) or _file_sha(path, budget) != sha:
                return False
        except (OSError, NotCacheable):
            return False
    return True


def _deps(raw) -> "dict | None":
    if not isinstance(raw, dict) or len(raw) > DEPS_MAX:
        return None
    out = {}
    for k, v in raw.items():
        if not (isinstance(k, str) and 0 < len(k) <= 1024 and "\x00" not in k
                and isinstance(v, str) and _HEX64.match(v)):
            return None
        out[k] = v
    return out


# Most files the image-change check stats per call; past it, not cached.
IMAGE_SCAN_MAX = 300_000


def _compiler_search_dirs(cxx: str) -> list:
    """The host compiler's include search paths (c++ -E -v), with the ones it skips as missing,
    since a later compile searches them once they exist."""
    try:
        proc = subprocess.run([cxx, "-E", "-x", "c++", "-v", "-"], input="",
                              capture_output=True, text=True, timeout=30)
    except Exception:                                    # noqa: BLE001
        return []
    out, inside = [], False
    for line in proc.stderr.splitlines():
        if line.startswith('ignoring nonexistent directory "'):
            out.append(line.split('"')[1])
        elif line.startswith("#include <...> search starts here") \
                or line.startswith('#include "..." search starts here'):
            inside = True
        elif line.startswith("End of search list"):
            inside = False
        elif inside and line.startswith(" "):
            out.append(line.strip().split(" (")[0])
    return out


# programs build_record keys that run no preprocessor
_NOT_COMPILERS = ("ninja", "ld", "as", "ar", "nvcc")       # by exact name, and every ld.*


def record_compilers(record: dict) -> tuple:
    """Every host compiler the build may run, as build_record found and keyed them (CXX, CC,
    CUDAHOSTCXX, c++ and the rest on PATH, nvcc's -ccbin), so their search lists are watched
   . A -ccbin naming a directory stands for the gcc and g++ in it."""
    out = []
    for label, fp in (record.get("files") or {}).items():
        path = fp.get("image") if isinstance(fp, dict) else None
        if not (isinstance(path, str) and (label.startswith("path_tool:") or ":program:" in label)):
            continue
        if os.path.isdir(path):
            out.extend(os.path.join(path, c) for c in ("g++", "gcc")
                       if os.path.isfile(os.path.join(path, c)))
        else:
            name = os.path.basename(label.split(":")[-1])     # as keyed: ld, not ld.bfd
            if name not in _NOT_COMPILERS and not name.startswith("ld."):
                out.append(path)
    return tuple(sorted(set(out)))


def _image_include_roots(prefixes, extra=(), compilers=("c++",)) -> tuple:
    """Real image include roots (torch, Python, toolkit, each compiler's): ctime scans see created
    or rewritten headers, where absence probes would be unsafe. Also the nearest existing parent of
    each root that is missing, whose ctime moves when the root is created, returned apart
    because a parent covers nothing under it: ``(roots, watch)``."""
    import glob
    import sysconfig
    roots = list(extra)
    try:
        ce = _ce()
        try:
            roots.extend(ce.include_paths("cuda"))
        except TypeError:
            roots.extend(ce.include_paths(True))
    except Exception:                                    # noqa: BLE001
        pass
    roots.append(sysconfig.get_paths().get("include") or "")
    for p in prefixes:
        roots.append(os.path.join(p, "include"))
        roots.extend(glob.glob(os.path.join(p, "targets", "*", "include")))
    roots.extend(("/usr/include", "/usr/local/include"))
    for cxx in compilers:
        roots.extend(_compiler_search_dirs(cxx))
        try:
            roots.append(subprocess.run([cxx, "-print-file-name=include"], capture_output=True,
                                        text=True, timeout=30,
                                        stdin=subprocess.DEVNULL).stdout.strip())
        except Exception:                                # noqa: BLE001
            pass
    out, watch = [], []
    for r in roots:
        if not r or not os.path.isabs(r) or not _in_image(r, prefixes):
            continue
        if os.path.isdir(r):
            out.extend((os.path.abspath(r), os.path.realpath(r)))
        elif not os.path.exists(r):
            # missing, or a link to a missing dir: the parents of both names see it appear
            for p in (os.path.abspath(r), os.path.realpath(r)):
                parent = os.path.dirname(p)
                while not os.path.lexists(parent):
                    parent = os.path.dirname(parent)
                watch.extend((parent, os.path.realpath(parent)))
    return sorted(set(out)), sorted(set(watch))


def _links_changed(path: str, since: float) -> "str | None":
    """A symlink component replaced since the start, or None."""
    cur = "/"
    for part in os.path.abspath(path).split("/")[1:]:
        cur = os.path.join(cur, part)
        try:
            st = os.lstat(cur)
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode) and st.st_ctime > since:
            return cur
    return None


def image_changed_since(roots, since: float, watch=()) -> "str | None":
    """The first file under ``roots``, or directory of ``watch`` itself, written after ``since`` by
    ctime (which no process can set back), or None; too many files counts as changed."""
    n = 0
    for r in (*roots, *watch):
        moved = _links_changed(r, since)
        if moved:
            return moved
    for w in watch:
        try:
            if os.lstat(w).st_ctime > since:
                return w.rstrip("/") + "/"
        except OSError:
            return w                                    # a watched parent went away
    # Longest first, so nested roots are not scanned twice.
    todo = sorted({os.path.realpath(r) for r in roots}, key=len, reverse=True)
    seen = set()
    while todo:
        root = todo.pop()
        if root in seen or any(_under(root, [s]) for s in seen):
            continue
        seen.add(root)
        if os.path.isfile(root):
            try:
                if os.lstat(root).st_ctime > since:
                    return root
            except OSError:
                pass
            continue
        for dirpath, dirs, files in os.walk(root, followlinks=False):
            for d in dirs:                  # a linked dir: scan where it points
                full = os.path.join(dirpath, d)
                if os.path.islink(full):
                    try:
                        if os.lstat(full).st_ctime > since:
                            return full     # the link itself re-pointed
                    except OSError:
                        pass
                    todo.append(os.path.realpath(full))
            for f in files:
                n += 1
                if n > IMAGE_SCAN_MAX:
                    return f"more than {IMAGE_SCAN_MAX} files under the image's include dirs"
                try:
                    if os.lstat(os.path.join(dirpath, f)).st_ctime > since:
                        return os.path.join(dirpath, f)
                except OSError:
                    continue
            try:
                if os.lstat(dirpath).st_ctime > since:      # a header added or removed
                    return dirpath + "/"
            except OSError:
                pass
    return None


def _short(label: str, n: int = 90) -> str:
    return label if len(label) <= n else "..." + label[-(n - 3):]


# The preprocessor joins line splices before it reads tokens: a backslash (or the trigraph ??/),
# blanks (a NUL among them), and a newline, where gcc also counts a lone carriage return
# as one.
_SPLICE = re.compile(rb"(?:\\|\?\?/)[ \t\f\v\0]*(?:\r\n?|\n)")
# Any case and trailing underscores: CCCL's _CCCL_HAS_INCLUDE and gcc's __has_include__.
_ABS_PROBE = re.compile(rb"has_(?:include|embed)(?:_next)?_*\s*\(\s*[\"<]\s*/", re.I)


def _no_absolute_probe(data: bytes, label: str) -> None:
    """Absolute __has_include probes escape the include-directory ctime coverage."""
    if _ABS_PROBE.search(_SPLICE.sub(b"", data)):
        raise NotCacheable("__has_include of an absolute path in " + _short(label))


def _no_absence_probe(data: bytes, label: str = "") -> None:
    """__has_include observes absence that depfiles cannot record, in any spelling."""
    data = _SPLICE.sub(b"", data).lower()
    if b"has_include" in data or b"has_embed" in data:
        raise NotCacheable("__has_include in " + (_short(label) if label else "a source"))


# The tenant's own text (its sources, and its headers outside the image) is searched, never lexed,
# so a directive-like spelling counts even in a comment or a string: a false one costs a cache miss,
# never a stale hit. Each rule covers something -MMD misses:
# - A system header's includes leave the depfile: `system_header`, a GNU line marker
#   (`# 1 "t.h" 3`) or a _Pragma not given one plain string refuses.
# - A probe for a missing header leaves no dep, and may be pasted
#   (C10_CONCATENATE(__has_, include)) or wrapped (_CCCL_HAS_INCLUDE) in an image header the
#   depfile never lists: a tenant #if may not call a macro or name one whose tenant body may call,
#   paste or probe, and an object-like tenant macro may not look like a probe's operand.
# - ninja stores link/../h.h as h.h while gcc opens the link target's parent: an
#   include through '..' after a named directory, or a computed one, refuses.
# one /* */ comment, matched one way only, so a failed search never retries its splits
_C = rb"/\*[^*]*\*+(?:[^*/][^*]*\*+)*/"
_GAP = rb"(?:[ \t\f\v\0]|" + _C + rb")*"          # blanks and comments the compiler skips
# The gap and name are a lookahead, so a fake '#/*' in a comment cannot consume the real
# directives before a later '*/ if': every introducer is tried on its own.
_DIRECTIVE = re.compile(rb"(?:#|%:|\?\?=)(?=" + _GAP
                        + rb"(if|elif|define|include_next|include|import|embed)\b)", re.S)
# a line number (digit separators allowed), then the file name a flag of 3 may follow; g++ also
# takes a prefixed string such as R"(t.h)" there
_LINE_MARKER = re.compile(rb"(?:#|%:|\?\?=)" + _GAP + rb"[0-9][0-9']*" + _GAP + rb'\w*"', re.S)
_BUILT_PRAGMA = re.compile(rb'_Pragma(?!\s*\(\s*(?:u8|u|U|L)?"(?:\\.|[^"\\\n])*"\s*\))')
_COMMENT = re.compile(_C)
# a directive's text before its first quote, // or unclosed /*
_CODE = re.compile(rb"(?:[^\"'/]|/(?![*/])|" + _C + rb")*")
# an identifier, with the $, UTF-8 and \\u spellings gcc also takes
_ID = rb"[A-Za-z_$\x80-\xff\\][A-Za-z0-9_$\x80-\xff\\]*"
_IDENT = re.compile(_ID)
# a call starts at a name's first character, so a long name is not retried from each of its own
_CALL_AT = rb"(?<![A-Za-z0-9_$\x80-\xff\\])(" + _ID + rb")\s*\("
_CALL = re.compile(_CALL_AT)
_DEFINED = re.compile(rb"\bdefined\s*(?:\(\s*" + _ID + rb"\s*\)|" + _ID + rb")")
# what a body may hold that an #if could turn into a probe: a call, a paste, a probe
_RISKY_BODY = re.compile(_CALL_AT + rb"|##|%:%:|\?\?=\?\?=|has_include|has_embed",
                         re.I)
# a body that could stand as a probe's operand: a string or a <header-name>
_OPERAND_LIKE = re.compile(rb'"|<[A-Za-z0-9_./+-]+>')
_HEADER_NAME = re.compile(rb'\s*(?:' + _C + rb'\s*)*(?:"([^"\n]*)"|<([^>\n]*)>)', re.S)


def _code_of(text: bytes) -> bytes:
    """One directive line's text without the comments that come before any quote: a // ends it and
    a /* */ is a space. From a quote on, nothing says what is a comment, so all of it stays."""
    m = _CODE.match(text)
    head = _COMMENT.sub(b" ", m.group())
    return head if text.startswith(b"//", m.end()) else head + text[m.end():]


def _operand_like(body: bytes) -> bool:
    """An object-like macro body that could be an image probe's operand, as in an image
    __has_include(OPT_HEADER) reading the tenant's OPT_HEADER: it holds a string, a
    <header-name> or a call. A function-like macro serves only an image that calls it."""
    return bool(_OPERAND_LIKE.search(body) or _CALL.search(body))


def _split_define(text: bytes):
    """``NAME body`` or ``NAME(params) body`` -> (name, body, function-like)."""
    m = _IDENT.search(text)
    if m is None:
        return None, b"", False
    rest = text[m.end():]
    func = rest.startswith(b"(")
    return m.group(), rest[rest.find(b")") + 1:] if func else rest, func


_SAFE_CALLS = frozenset((b"defined", b"__has_attribute", b"__has_cpp_attribute",
                         b"__has_c_attribute", b"__has_builtin", b"__has_feature",
                         b"__has_extension", b"__has_declspec_attribute", b"__has_warning"))


def _allowed_call(name: bytes) -> bool:
    """``defined`` and the compiler's builtins that probe no file. A name that only looks like one
    may be the tenant's own macro, so the list is fixed."""
    return name in _SAFE_CALLS


def _dotdot_after_name(path: bytes) -> bool:
    """A '..' after a named component: ninja stores link/../h.h as h.h, the compiler opens the
    link's target's parent. A leading '..' is resolved from a dir already checked."""
    named = False
    for part in path.split(b"/"):
        if part == b"..":
            if named:
                return True
        elif part not in (b"", b"."):
            named = True
    return False


class _Macros:
    """The tenant's own #define, #if and #include lines (its sources and its headers outside
    the image), checked after a build by :meth:`check`."""

    def __init__(self):
        self.files: set = set()         # (real path, dir of the name opened) of each file read
        self.bodies: dict = {}          # name -> its bodies, joined
        self.ifs: list = []             # (label, the text of each #if or #elif)
        self.ups: list = []             # (includer's dir, quoted, name, label) of a leading '..'

    def read(self, data: bytes, real: str, label: str, where: "str | None" = None) -> None:
        """``where``: the dir of the name the compiler opened (``real``'s by default)."""
        where = os.path.dirname(real) if where is None else where
        if (real, where) in self.files:     # each alias's dir is its own search start
            return
        self.files.add((real, where))
        label = _short(label, 60)
        data = _SPLICE.sub(b"", data)
        if b"system_header" in data or _LINE_MARKER.search(data) or _BUILT_PRAGMA.search(data):
            raise NotCacheable(f"a system_header pragma, a line marker or a built _Pragma in {label}")
        for m in _DIRECTIVE.finditer(data):
            end = data.find(b"\n", m.end(1))
            kind, text = m.group(1), data[m.end(1):end if end >= 0 else len(data)]
            if kind in (b"if", b"elif", b"define"):
                j = text.rfind(b"/*")
                if j >= 0 and b"*/" not in text[j + 2:]:
                    # a comment that spans lines carries the directive on past this one
                    raise NotCacheable(f"a #{kind.decode()} in {label} runs on in a comment")
                text = _code_of(text)
            if kind == b"define":
                name, body, func = _split_define(text)
                if name is None:
                    continue
                if not func and _operand_like(body):
                    raise NotCacheable(f"{label} defines a macro an image probe may read: "
                                       + name.decode("utf-8", "replace")[:40])
                self.bodies[name] = self.bodies.get(name, b"") + b" " + body
            elif kind in (b"if", b"elif"):
                self.ifs.append((label, text))
            else:
                h = _HEADER_NAME.match(text)
                if h is None:
                    raise NotCacheable(f"a computed #{kind.decode()} in {label}")
                name = h.group(1) or h.group(2)
                if _dotdot_after_name(name):
                    raise NotCacheable(f"an #{kind.decode()} through '..' after a name in {label}")
                if b"__pycache__" in name.split(b"/"):
                    # a tree's digest leaves __pycache__ out, so nothing watches the name
                    raise NotCacheable(f"an #{kind.decode()} of a __pycache__ name in {label}")
                if b".." in name.split(b"/"):
                    # include_next starts past the includer's dir, so it never looks beside it
                    quoted = h.group(1) is not None and kind != b"include_next"
                    self.ups.append((where, quoted, name, label))

    def check(self, keyed=()) -> None:
        """Not cacheable: a tenant #if or #elif that calls a macro, or that names (other than
        as defined's operand, which is never expanded) a tenant macro whose body, following
        tenant definitions, calls, pastes or probes; or a leading '..' include that did not
        resolve beside its includer inside the ``keyed`` dirs. Each search dir's parent is a
        candidate for it, and no key watches a parent for a header made there later."""
        for where, quoted, name, label in self.ups:
            got = os.path.normpath(os.path.join(where, os.fsdecode(name)))
            if not (quoted and os.path.isfile(got) and _under(os.path.dirname(got), keyed)):
                raise NotCacheable(f"an #include through '..' that no key watches in {label}")
        risky: dict = {}

        def is_risky(name: bytes, seen=()) -> bool:
            if name not in risky:
                body = self.bodies.get(name)
                risky[name] = body is not None and name not in seen and (
                    bool(_RISKY_BODY.search(body)) or any(
                        is_risky(x, (*seen, name)) for x in _IDENT.findall(body)))
            return risky[name]

        for label, text in self.ifs:
            for m in _CALL.finditer(text):
                # a fallback "#define __has_builtin(x) 0" is safe; a body naming a macro is not
                if not _allowed_call(m.group(1)) or _IDENT.search(self.bodies.get(m.group(1), b"")):
                    raise NotCacheable(f"a #if in {label} calls a macro: "
                                       + m.group(1).decode("utf-8", "replace")[:40])
            for x in _IDENT.findall(_DEFINED.sub(b" ", text)):
                if is_risky(x):
                    raise NotCacheable(f"a #if in {label} expands a macro that may probe: "
                                       + x.decode("utf-8", "replace")[:40])


def _arch_flags(bound: dict):
    """The -gencode flags torch passes nvcc (TORCH_CUDA_ARCH_LIST, else the visible GPU)."""
    try:
        return {"flags": list(_ce()._get_cuda_arch_flags(
            list(_str_list(bound.get("extra_cuda_cflags")))))}
    except Exception as exc:                             # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _read_regular(path: str, cap: int) -> "bytes | None":
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > cap:
            return None
        chunks, total = [], 0
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            total += len(b)
            if total > cap:
                return None
            chunks.append(b)
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)


def _manifest(raw) -> dict:
    out = {}
    if not isinstance(raw, dict):
        return out
    for key, row in raw.items():
        if not (isinstance(key, str) and _HEX64.match(key) and isinstance(row, dict)):
            continue
        sha, n, deps = row.get("sha256"), row.get("bytes"), _deps(row.get("deps", {}))
        if isinstance(sha, str) and _HEX64.match(sha) and isinstance(n, int) \
                and not isinstance(n, bool) and n >= 0 and deps is not None:
            out[key] = {"sha256": sha, "bytes": n, "deps": deps}
    return out


def _exc_line(what: str, exc: BaseException) -> str:
    """A bounded skip reason: hostile exception strings must not propagate."""
    try:
        msg = str(exc)
    except Exception:                                    # noqa: BLE001 — a hostile __str__
        msg = "?"
    return f"{what}: {type(exc).__name__}: {msg[:80]}"


class ChildExtCache:
    """The child's hook, one per payload: ``call`` stands in for
    torch's ``load``/``load_inline``."""

    def __init__(self, cfg: dict, *, staging: "str | None"):
        self.facts = cfg["facts"]
        self.in_dir = cfg.get("in_dir")
        self.manifest = _manifest(cfg.get("in"))
        self.out_dir = cfg["out_dir"]
        self.entry_max = int(cfg["entry_max"])
        self.staging = staging
        ie = cfg.get("image_env")
        self.image_environ = {k: v for k, v in ie.items() if isinstance(k, str)
                              and isinstance(v, str)} if isinstance(ie, dict) else {}
        t0 = cfg.get("started_at")
        self.started_at = float(t0) if isinstance(t0, (int, float)) \
            and not isinstance(t0, bool) else None
        self._roots: dict = {}                 # compilers -> (roots, watch)
        self._compilers: tuple = ()
        self._call_image_paths: list = []
        pre = cfg.get("prefixes")
        self.prefixes = [p for p in pre if isinstance(p, str) and os.path.isabs(p)] \
            if isinstance(pre, list) else ["/usr"]
        self.hits = self.misses = self.skipped = self.refused = 0
        self.hit_keys: list = []
        self.skip_why: dict = {}
        self.n_out = 0
        self._build_dir: "str | None" = None

    @classmethod
    def from_payload(cls, payload, staging) -> "ChildExtCache | None":
        """The parent's config in ``payload``, or None (the run is uncached)."""
        cfg = payload.get(CONFIG_FIELD) if isinstance(payload, dict) else None
        if not isinstance(cfg, dict) or cfg.get("role") != "child" \
                or not isinstance(cfg.get("facts"), dict) \
                or not isinstance(cfg.get("out_dir"), str) \
                or not isinstance(cfg.get("entry_max"), int):
            return None
        return cls(cfg, staging=staging)

    def _skip(self, why: str) -> None:
        self.skipped += 1
        self._why(why)

    def _why(self, why: str) -> None:
        why = why[:120]
        if why in self.skip_why or len(self.skip_why) < 16:
            self.skip_why[why] = self.skip_why.get(why, 0) + 1

    def key_for(self, orig, fn: str, args, kwargs) -> tuple:
        import inspect
        try:
            bound = inspect.signature(orig).bind(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            raise NotCacheable(f"the arguments do not bind: {exc}") from None
        bound.apply_defaults()
        b = dict(bound.arguments)
        trees: list = []
        record = build_record(fn, b, staging=self.staging, arch_flags=_arch_flags(b),
                              prefixes=self.prefixes, image_environ=self.image_environ,
                              trees=trees)
        # Paths keyed as image (by name) outside the scanned roots.
        image_paths = [fp["image"] for fp in record["files"].values()
                       if isinstance(fp, dict) and isinstance(fp.get("image"), str)]
        self._call_image_paths = image_paths
        compilers, touched = record_compilers(record), None
        if image_paths or compilers != self._compilers:     # -ccbin adds a compiler's dirs
            self._compilers = compilers
            touched = self._image_touched(image_paths)
        if touched:
            raise NotCacheable("image file changed since the start: " + _short(touched))
        self._build_dir = b.get("build_directory") if isinstance(
            b.get("build_directory"), str) else default_build_dir(b["name"])
        return cache_key(record, self.facts), record, b["name"], trees

    def _image_roots(self) -> list:
        if self._compilers not in self._roots:
            self._roots[self._compilers] = _image_include_roots(
                self.prefixes, compilers=self._compilers or ("c++",))
        return self._roots[self._compilers][0]

    def _image_touched(self, extra=()) -> "str | None":
        if self.started_at is None:
            return None
        roots = self._image_roots()
        return image_changed_since([*roots, *extra], self.started_at,
                                   watch=self._roots[self._compilers][1])

    def call(self, orig, fn: str, args, kwargs, note: dict):
        """torch's ``orig(*args, **kwargs)`` or the stored build of the same inputs;
        ``note["cache"]`` says hit, miss or skip."""
        try:
            self._compilers = ()
            touched = self._image_touched()
            if touched:
                raise NotCacheable("image file changed since the start: " + _short(touched))
            # this call's own keyed dirs: a build may overlap another (harness_eval)
            key, record, name, trees = self.key_for(orig, fn, args, kwargs)
        except NotCacheable as exc:
            self._skip(str(exc))
            note["cache"] = "skip"
            return orig(*args, **kwargs)
        except Exception as exc:                         # noqa: BLE001 — never break a build
            self._skip(_exc_line("the key failed", exc))
            note["cache"] = "skip"
            return orig(*args, **kwargs)
        try:
            module = self._load_hit(key, name)
        except Exception as exc:                         # noqa: BLE001 — build instead
            self._why(_exc_line("lookup failed", exc))
            module = None
        if module is not None:
            self.hits += 1
            if len(self.hit_keys) < 64:
                self.hit_keys.append(key)
            note["cache"] = "hit"
            return module
        self.misses += 1
        note["cache"] = "miss"
        module = orig(*args, **kwargs)      # a failed build raises: nothing offered
        try:
            self._offer(record, name, module, trees)
        except Exception as exc:                         # noqa: BLE001 — the build stands
            self._why(_exc_line("not stored", exc))
        return module

    def _load_hit(self, key: str, name: str):
        row = self.manifest.get(key)
        if row is None or not isinstance(self.in_dir, str):
            return None
        if not _deps_ok(row["deps"], build_dir=self._build_dir, staging=self.staging):
            self._why("rebuilt: a header the stored build read has changed")
            return None
        data = _read_regular(os.path.join(self.in_dir, f"{key}.so"), row["bytes"])
        if data is None or len(data) != row["bytes"] \
                or hashlib.sha256(data).hexdigest() != row["sha256"]:
            self.refused += 1
            return None
        d = tempfile.mkdtemp(prefix="kbox_ext_hit_")
        with open(os.path.join(d, f"{name}.so"), "wb") as fh:
            fh.write(data)
        try:
            return _ce()._import_module_from_library(name, d, True)
        except Exception as exc:                         # noqa: BLE001 — rebuild instead
            self.refused += 1
            self._why(_exc_line("rebuilt: the stored build did not import", exc))
            return None

    def _offer(self, record: dict, name: str, module, trees=()) -> None:
        """Copy a build torch made and imported to the outbox: ``<n>.so``, then
        ``<n>.json``, which marks it whole."""
        if self.n_out >= OUT_MAX_PER_ITEM:
            return
        path = getattr(module, "__file__", None)
        if not isinstance(path, str) or os.path.basename(path) != f"{name}.so":
            self._why("not stored: torch renamed the build (a reloaded name)")
            return
        touched = self._image_touched(self._call_image_paths)
        if touched:
            self._why("not stored: image file changed: " + _short(touched))
            return
        try:
            deps = build_deps(os.path.dirname(path), staging=self.staging,
                              prefixes=self.prefixes,
                              roots=[*self._image_roots(), *self._call_image_paths],
                              keyed=trees)
        except NotCacheable as exc:
            self._why(f"not stored: {exc}")
            return
        data = _read_regular(path, self.entry_max)
        if data is None:
            self._why("not stored: the built .so is over the entry cap")
            return
        os.makedirs(self.out_dir, exist_ok=True)
        n = self.n_out
        self.n_out += 1
        with open(os.path.join(self.out_dir, f"{n}.so"), "wb") as fh:
            fh.write(data)
        with open(os.path.join(self.out_dir, f"{n}.json"), "w", encoding="utf-8") as fh:
            fh.write(canonical({"record": record, "name": name, "bytes": len(data),
                                "deps": deps}))

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "skipped": self.skipped,
                "refused": self.refused, "hit_keys": list(self.hit_keys),
                "skip_why": dict(self.skip_why)}


class ParentState:
    def __init__(self, spill_root: str, work: str, facts: dict, entry_max: int,
                 *, image_environ: "dict | None" = None):
        self.spill_root = spill_root
        self.work = work
        self.entry_max = entry_max
        # Snapshot image paths, time and environment before posted code runs.
        self.prefixes = _image_prefixes()
        self.started_at = time.time()
        self.image_environ = image_env(environ=image_environ)
        self.facts = dict(facts, image_prefixes=self.prefixes, image_env=self.image_environ)
        self.items: dict = {}           # index -> {"out_dir", "in": manifest}


def _clamp_count(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 1_000_000 else 0


def parent_prepare(payloads_json: list, spill_root: str, work: str,
                   *, child_env: "dict | None" = None):
    """Give each payload carrying the router's config the child's config -> ``(payloads,
    state)``; never raises (failure drops every config)."""
    if not asked_for(payloads_json):
        return payloads_json, None
    try:
        return _parent_prepare(payloads_json, spill_root, work, child_env=child_env)
    except Exception:                                    # noqa: BLE001
        return [_drop_config(p) for p in payloads_json], None


def _drop_config(p):
    try:
        obj = json.loads(p) if isinstance(p, str) else None
    except ValueError:
        return p
    if isinstance(obj, dict) and CONFIG_FIELD in obj:
        obj.pop(CONFIG_FIELD, None)
        return json.dumps(obj)
    return p


def _parent_prepare(payloads_json, spill_root, work, *, child_env=None):
    state = None
    out = []
    for i, p in enumerate(payloads_json):
        obj = None
        if isinstance(p, str) and CONFIG_FIELD in p:
            try:
                obj = json.loads(p)
            except ValueError:
                obj = None
        cfg = obj.get(CONFIG_FIELD) if isinstance(obj, dict) else None
        if not isinstance(cfg, dict):
            out.append(p)
            continue
        obj.pop(CONFIG_FIELD, None)
        if cfg.get("role") != "router":
            out.append(json.dumps(obj))
            continue
        entry_max = cfg.get("entry_max")
        if not isinstance(entry_max, int) or isinstance(entry_max, bool) or entry_max <= 0:
            entry_max = 64 << 20
        if state is None:
            state = ParentState(spill_root, work, host_facts(cfg.get("gpu_type")),
                                entry_max, image_environ=child_env)
        in_dir = os.path.join(spill_root, SPILL_IN)
        verified = {}
        for key, row in _manifest(cfg.get("in")).items():
            data = _read_regular(os.path.join(in_dir, f"{key}.so"), row["bytes"])
            if data is not None and len(data) == row["bytes"] \
                    and hashlib.sha256(data).hexdigest() == row["sha256"]:
                verified[key] = row
        out_dir = os.path.join(work, "ext_out", str(i))
        nonce = cfg.get("nonce")
        state.items[i] = {"out_dir": out_dir, "in": verified,
                          "dropped": len(_manifest(cfg.get("in"))) - len(verified),
                          "nonce": nonce if isinstance(nonce, str) else None}
        obj[CONFIG_FIELD] = {"role": "child", "facts": state.facts,
                             "prefixes": state.prefixes, "started_at": state.started_at,
                             "image_env": state.image_environ,
                             "in_dir": in_dir, "in": verified,
                             "out_dir": out_dir, "entry_max": entry_max}
        out.append(json.dumps(obj))
    return out, state


def parent_collect(results: list, state: "ParentState | None") -> list:
    """Each item's ``ext_cache``: the child's counts (clamped) and ``out``, the entries this
    process keyed, hashed and wrote to the spill volume. Never raises."""
    if state is None:
        return results
    out = list(results)
    for i, item in state.items.items():
        try:
            out[i] = _collect_one(out[i], i, item, state)
        except Exception:                                # noqa: BLE001 — RecursionError too
            out[i] = _without_cache(out[i])
    return out


def _without_cache(result_str):
    """Drop child cache claims; malformed JSON becomes a parent-authored error."""
    try:
        r = json.loads(result_str)
        if isinstance(r, dict):
            r.pop("ext_cache", None)
            return json.dumps(r)
    except Exception:                                    # noqa: BLE001
        pass
    return json.dumps({"kind": "run_harness_result@1", "ok": False, "passed": None,
                       "error": "the harness result could not be read back",
                       "error_type": "RuntimeError", "mode": "run_harness_error"})


def _collect_one(result_str, i, item, state):
    r = json.loads(result_str)
    if not isinstance(r, dict):
        return result_str
    child = r.get("ext_cache") if isinstance(r.get("ext_cache"), dict) else {}
    shipped = item["in"]
    ec = {k: _clamp_count(child.get(k)) for k in ("hits", "misses", "skipped", "refused")}
    ec["refused"] += item.get("dropped", 0)
    hk = child.get("hit_keys")
    ec["hit_keys"] = [k for k in (hk if isinstance(hk, list) else [])[:64]
                      if isinstance(k, str) and k in shipped]
    # Only the parent sees the router nonce.
    ec["nonce"] = item.get("nonce")
    why = child.get("skip_why")
    if isinstance(why, dict):
        ec["skip_why"] = {str(k)[:120]: _clamp_count(v)
                          for k, v in list(why.items())[:16]}
    ec["out"] = _offered(item["out_dir"], state)
    r["ext_cache"] = ec
    return json.dumps(r)


def _offered(out_dir: str, state: ParentState) -> list:
    rows: list = []
    seen: set = set()
    dest = os.path.join(state.spill_root, SPILL_OUT)
    try:
        os.makedirs(dest, exist_ok=True)
    except OSError:
        return rows
    # The child could write the spill volume: a planted link is refused.
    want = os.path.join(os.path.realpath(state.spill_root), *SPILL_OUT.split("/"))
    if os.path.realpath(dest) != want or os.path.islink(dest) \
            or os.path.islink(os.path.dirname(dest)):
        return rows
    for n in range(OUT_MAX_PER_ITEM):
        try:
            row = _offered_one(out_dir, n, dest, seen, state)
        except Exception:                                # noqa: BLE001 — RecursionError too
            row = None
        if row is not None:
            rows.append(row)
    return rows


def _offered_one(out_dir: str, n: int, dest: str, seen: set, state: ParentState):
    """Key and hash outbox bytes from the parent's facts; reject malformed rows."""
    raw = _read_regular(os.path.join(out_dir, f"{n}.json"), RECORD_MAX_BYTES)
    if raw is None:
        return None
    meta = json.loads(raw.decode("utf-8"))
    if not isinstance(meta, dict) or not isinstance(meta.get("record"), dict):
        return None
    name = meta.get("name")
    record = meta["record"]
    deps = _deps(meta.get("deps"))
    if deps is None or len(canonical(deps)) > DEPS_JSON_MAX:
        return None
    if not isinstance(name, str) or not _NAME.match(name) or record.get("name") != name:
        return None
    data = _read_regular(os.path.join(out_dir, f"{n}.so"), state.entry_max)
    if not data:
        return None
    key = cache_key(record, state.facts)        # THIS process's facts
    if key in seen:
        return None
    seen.add(key)
    sha = hashlib.sha256(data).hexdigest()
    path = os.path.join(dest, f"{key}.so")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError:
        return None
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)
    return {"key": key, "sha256": sha, "bytes": len(data), "name": name, "deps": deps}


def asked_for(payloads_json) -> bool:
    return isinstance(payloads_json, list) and any(
        isinstance(p, str) and CONFIG_FIELD in p for p in payloads_json)


def wrote_entries(spill_root: str) -> bool:
    """Did this container write any entry (so the volume needs a commit even without spills)?"""
    try:
        return bool(os.listdir(os.path.join(spill_root, SPILL_OUT)))
    except OSError:
        return False


__all__ = ["CONFIG_FIELD", "ChildExtCache", "DispatchSession", "ExtCacheStore",
           "NotCacheable", "asked_for", "build_record", "cache_key", "ext_cache_stats",
           "host_facts", "parent_collect", "parent_prepare", "store_from_settings",
           "workspace_id",
           "wrote_entries"]


_ROUTER_NAMES = frozenset({
    "DispatchSession", "ExtCacheStore", "_WS_REL", "_h32", "ext_cache_stats",
    "payloads_for_dispatch", "store_from_settings", "workspace_id"})


def __getattr__(name):
    # The router's half lives in harness_ext_store, which imports this module: resolve lazily.
    if name in _ROUTER_NAMES:
        from . import harness_ext_store
        return getattr(harness_ext_store, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
