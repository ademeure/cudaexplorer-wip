"""The directories a sandboxed tool may read: the system's public paths, the CUDA toolkit with its
Nsight Compute install and the deployment's own toolchain, each found from the serve's own environment
and never from a request.

A normal serve's op worker grants :func:`tool_read_roots` to the tool sandbox (toolbox.py), and a
personal backend grants :data:`PUBLIC_READ_PATHS` and :func:`default_ro_binds` to its Landlock
confinement (personal_backend.py:public_reads) as well. Every root is checked against the user's
secrets (``~/.ssh``, ``~/.config``, ``/etc``, ...) and refused when it is one, holds one or is the
home directory itself.
"""
from __future__ import annotations

import os
import shutil
import sys
from typing import List

from rsi_core import toolkit

from .. import libraries, library_sources

# The fixed system paths every confined process may read: read-only system paths with no user secret
# in them. They never include /home, /root, /var, /mnt or any config dir, so a compile cannot read an
# SSH key, a token file or another path by include. The caller adds the repo, the interpreter and the
# CUDA toolkit with its Nsight Compute (default_ro_binds).
PUBLIC_READ_PATHS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64",
                     "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
                     "/etc/nsswitch.conf", "/etc/localtime", "/etc/resolv.conf")


def _symlink_target_dirs(path: str) -> set:
    """The directory holding each symlink hop's target along ``path``, as real dirs, so binding
    them lets the chain resolve under a confinement that grants paths by name. Grants the containing
    dir, never a symlink leaf (a bind mount would recreate the leaf as a symlink and then fail to mount
    anything under it)."""
    out = set()
    cur = os.path.abspath(path)
    for _ in range(40):
        if not os.path.islink(cur):
            break
        target = os.readlink(cur)
        cur = target if os.path.isabs(target) else os.path.normpath(
            os.path.join(os.path.dirname(cur), target))
        # bind the directory of an INTERMEDIATE symlink target (a symlink farm, whose entries
        # dangle for other lanes), never the directory of the final real target, which would be a
        # shared store holding every lane's venv.
        if os.path.islink(cur):
            out.add(os.path.dirname(cur))
    return {d for d in out if d and os.path.isdir(d) and not os.path.islink(d)}


def _interp_store(exe: str) -> set:
    """The store dirs the interpreter lives in: the ``python`` dir that holds every version (uv
    lays interpreters out as ``…/uv/python/<build>/bin/python``), else the version's own dir."""
    real = os.path.realpath(exe)
    d = real
    for _ in range(6):
        d = os.path.dirname(d)
        if os.path.basename(d) == "python" and os.path.isdir(d):
            return {d}
    return {os.path.dirname(os.path.dirname(real))}


# Toolchain env a confined tool needs so ktime, the SASS trace and SASS editing actually run on an
# installed-release image, where the tools are not on a default PATH. Every value comes from the
# SERVE's own environment (the deployment), never from a posted request. A BINARY mounts its directory
# (for co-located libraries) and goes on PATH ONLY when that directory resolves under a known toolchain
# root (the repo/release tree, the venv/interpreter store, the CUDA toolkit, or a public system path
# already mounts) — a positive allowlist, so a binary in $HOME, a credential dir or anywhere else is
# refused and a secret is never granted. A DATA file is granted as the FILE itself (never its
# directory, so a secret sibling is never exposed) and refused if it is a known secret.
_TOOLCHAIN_BIN_ENV = ("NVDISASM", "CUOBJDUMP", "CUDA_EDIT", "SASS_SERVE_BIN")
_TOOLCHAIN_DATA_ENV = ("SASS_RW_LEARNED",)
# KSCOPE_NVCC_FLAGS_POLICY is a policy word (nvcc_policy.POLICIES: "safe"/"arbitrary"), not a path, so
# it is forwarded as a plain value. The boot posture gate already refuses "arbitrary" on a hardened
# host, so a running hardened serve only ever forwards "safe" (or a chosen non-arbitrary value).
_TOOLCHAIN_WORD_ENV = ("KSCOPE_NVCC_FLAGS_POLICY",)
# Secret dotfiles/dirs a data file must never resolve to; a binary is covered by the root allowlist.
_SECRET_DIR_NAMES = (".config", ".ssh", ".gnupg", ".aws", ".docker", ".kube")
_SECRET_FILE_NAMES = (".netrc", ".modal.toml", ".git-credentials")


def _home_real() -> str:
    try:
        return os.path.realpath(os.path.expanduser("~"))
    except OSError:
        return "/root"


def _is_overbroad_dir(real: str) -> bool:
    """``/``, the home directory itself, or any ancestor of it (``/home``, ``/home/<user>``): binding
    one would mount the user's dotfile secrets (``~/.netrc``, ``~/.modal.toml``, ``~/.ssh``, ...) into
    a confined tool, so it is never a valid toolchain bind, and a bad CUDA_HOME cannot widen the root set to
    the home directory."""
    home = _home_real()
    return real == "/" or real == home or (home + os.sep).startswith(real + os.sep)


def _secret_paths() -> list:
    """Credential locations that must never be mounted, each resolved so a symlink is caught by its
    real target: the per-user credential dirs/files under $HOME (adapts to whoever runs the serve),
    plus the system credential store /etc (which holds /etc/shadow and the like) and, only when the
    serve is NOT itself root-homed, /root. A confined tool still gets the specific /etc/* files it needs
    through PUBLIC_READ_PATHS; this list only keeps those paths out of the toolchain allowlist, never a
    legit toolchain root (none lives at /etc or /root)."""
    home = _home_real()
    names = [os.path.join(home, n) for n in _SECRET_DIR_NAMES + _SECRET_FILE_NAMES]
    names.append("/etc")
    if home != "/root":                            # a root-homed serve keeps its code/tools under /root
        names.append("/root")
    out = []
    for n in names:
        try:
            out.append(os.path.realpath(n))
        except OSError:
            pass
    return out


def _is_secret(real: str) -> bool:
    """``real`` would expose a credential path if mounted: it IS a secret, sits UNDER one, or is an
    ANCESTOR of one. The ancestor case matters because binding a directory mounts everything beneath
    it — so a path that resolves to, say, the parent of a symlinked ~/.config must be refused too."""
    for s in _secret_paths():
        if real == s or real.startswith(s + os.sep) or s.startswith(real + os.sep):
            return True
    return False


# Where a .deb or .rpm install puts Nsight Compute. The toolkit's ncu is a shell wrapper that execs the
# newest version under it, so a tool that cannot read it refuses "nsight-compute directory is not found"
# (serve/ncu_source.py). A root-owned vendor tree with no user data in it.
NSIGHT_COMPUTE_PACKAGE_ROOT = "/opt/nvidia/nsight-compute"


def safe_root(real: str) -> bool:
    """Whether the real path ``real`` may be a read root: neither overbroad (:func:`_is_overbroad_dir`)
    nor a secret (:func:`_is_secret`)."""
    return not _is_overbroad_dir(real) and not _is_secret(real)


def _toolkit_roots() -> set:
    """The CUDA toolkit's directories and its Nsight Compute install, as real paths: all a job's tools
    may read beyond the system's compiler directories (toolbox.py). A path is dropped if it does not
    exist, or if it is overbroad (``/`` or $HOME) or a secret, exactly as :func:`_base_roots` drops one,
    so a bad ``CUDA_HOME=/`` cannot widen a tool's reads to the whole filesystem. Both a normal serve's
    tool sandbox and a personal serve's outer jail read these, so ncu runs in either."""
    out = set()
    # the installs of the other releases a person may pick for the first compile, each root and the
    # folders above it judged but no tree walked (rsi_core.toolkit.named_frontends; frontend_root judges
    # a compile that picks one whole), and the math-header shim the oldest of them need on this host
    frontends = toolkit.named_frontends()
    shims = [toolkit.host_math_shim(r) for r in frontends if r in toolkit.RSQRT_CLASH]
    for p in (toolkit.ROOT, toolkit.ORACLE_ROOT, "/usr/local/cuda", os.environ.get("CUDA_HOME", ""),
              NSIGHT_COMPUTE_PACKAGE_ROOT, *frontends.values(), *filter(None, shims)):
        if not p or not os.path.exists(p):
            continue
        real = os.path.realpath(p)
        if safe_root(real):
            out.add(real)
    return out


def tool_read_roots() -> list:
    """The directories a job's tools may read and exec beyond the system's compiler dirs: the CUDA
    toolkit with its Nsight Compute install and the deployment's own toolchain binaries (the host
    compiler, nvdisasm, cuobjdump, cuda-edit, the sass engine and the learned-rw data), from
    :func:`_toolchain_passthrough`. A normal serve's op worker and a personal backend grant these to the
    tool sandbox (toolbox.py), so nvcc can exec the host compiler and the toolkit tools run wherever the
    install put them, while the repo, the venv and secrets stay unreadable."""
    roots = set(_toolkit_roots())
    roots |= {b for b in _toolchain_passthrough()[1] if b}
    # the pinned header libraries every compile searches (lineinfo_split/libraries.py): each intact
    # tree, never the directory above it, which also holds a fetch's work and older pins
    roots |= {tree for _name, tree in libraries.roots()}
    return sorted(r for r in roots if r and os.path.exists(r))


def _base_roots() -> set:
    """The read-only roots a job always needs — the repo/worktree (or release) tree, the venv and
    interpreter store, and the CUDA toolkit with its Nsight Compute — as real directories. These are
    also the ONLY directories a trusted toolchain binary may live under; a binary env var pointing
    anywhere else is refused rather than binding an arbitrary, possibly secret, directory. An overbroad
    or missing entry is dropped, so a bad CUDA_HOME cannot widen the set to the home directory."""
    roots = set()
    here = os.path.dirname(os.path.abspath(__file__))              # …/lineinfo_split/serve
    src_root = os.path.realpath(os.path.join(here, "..", ".."))    # …/studio/kernelscope/src
    roots.add(src_root)
    roots.add(os.path.realpath(os.path.join(src_root, "..", "..", "..")))   # the worktree/release root
    roots.add(os.path.realpath(sys.prefix))                        # the venv
    roots.add(os.path.dirname(os.path.realpath(sys.prefix)))
    roots |= _symlink_target_dirs(sys.prefix)
    roots |= _symlink_target_dirs(sys.executable)
    roots |= _interp_store(sys.executable)                         # the interpreter store
    # The interpreter's own library, where the program that runs is a copy of the interpreter and
    # not a link into its store: a personal warm parent started from its own fresh copy
    # (person_view.parent_program) reads its library from here.
    roots.add(os.path.realpath(sys.base_prefix))
    roots |= _toolkit_roots()
    # GUARD each candidate on its RESOLVED path — some entries (from _symlink_target_dirs) are
    # intermediate symlink-hop dirs that could lexically pass the guards yet resolve to $HOME or a
    # secret — but KEEP the original path for binding, because _symlink_target_dirs intentionally
    # binds the intermediate hop dir, not the final shared store behind it. So neither default_ro_binds
    # nor the binary allowlist (both rely on this set) can be poisoned into binding $HOME, a credential
    # dir, or a system store like /etc, while the venv's symlink chain still resolves when granted.
    out = set()
    for r in roots:
        if not r:
            continue
        rr = os.path.realpath(r)
        if os.path.isdir(rr) and safe_root(rr):
            out.add(r)
    return out


def _under_toolchain_roots(real_dir: str) -> bool:
    """``real_dir`` is one of, or inside, the base roots or the system directories every confined
    process may read (``PUBLIC_READ_PATHS``: /usr, /lib, /etc/alternatives, ...) — i.e. a place a trusted toolchain
    binary legitimately lives. The system directories are filtered the same way as the base roots, so
    the allowlist never disagrees with the bind safety check on a secret or overbroad path."""
    sysroots = [rp for rp in (os.path.realpath(p) for p in PUBLIC_READ_PATHS)
                if os.path.isdir(rp) and safe_root(rp)]
    roots = list(_base_roots()) + sysroots
    return any(real_dir == r or real_dir.startswith(r + os.sep) for r in roots)


def _link_chain(path: str) -> List[str]:
    """Each hop of the symlink chain starting at ``path``, as the absolute path the previous link
    names (normalized, NOT resolved, so a symlinked directory inside a hop stays as written); the
    last entry is the final target. Empty when ``path`` is not a link. None when a relative target
    climbs (``..``) out of a directory reached through a symlink: the kernel climbs from the real
    directory but a bind mount, which mounts that directory where it is named, would climb from the
    name, so the chain cannot be reproduced there."""
    hops = []
    cur = os.path.abspath(path)
    for _ in range(40):
        if not os.path.islink(cur):
            break
        target = os.readlink(cur)
        here = os.path.dirname(cur)
        if (not os.path.isabs(target) and ".." in target.split("/")
                and os.path.realpath(here) != os.path.normpath(here)):
            return None
        cur = os.path.normpath(target if os.path.isabs(target) else os.path.join(here, target))
        hops.append(cur)
    return hops


def _host_compiler():
    """``(path_dirs, binds)`` for the host C/C++ compiler nvcc runs for the host side of every build.
    A self-hosted release puts ``gcc``/``g++`` links first on the serve's PATH (its ``hostbin``,
    installer.build_compiler), pointing at the host's g++ or, on a box without a usable one, at
    conda-forge's gcc in ``KG_HOME/toolchains``. nvcc runs ``gcc`` (and ``g++`` to link) from PATH,
    so a confined tool needs that link directory first on its PATH and the compiler's whole prefix
    (``bin``, ``libexec/gcc``, ``lib``, its sysroot) bound read-only.

    Each is resolved from the serve's own PATH (the deployment, never a request), absolute entries
    only. Trust comes from where the links live: the link directory, and the directory of every
    intermediate link in the chain, must be a public read path or lie under a toolchain root
    (the release tree holds hostbin), so a chain through, say, ``~/.local/bin`` binds nothing. The
    prefix the chain ends in is then bound when it holds gcc's own layout (``libexec/gcc`` or
    ``lib/gcc``) and is neither overbroad nor a secret. It is bound both where the chain names it
    (so the link resolves even through a symlinked directory) and at its real path (gcc
    finds ``cc1plus`` and its headers from its real location). gcc and g++ are taken together, from
    one directory, or not at all, so the directory put first on the tool's PATH gives it the
    same gcc the serve runs. A compiler under a public read path (``/usr``) adds nothing, so the
    PATH keeps its order. A relative PATH entry is never searched: it names a directory under
    whatever the serve's cwd is, which the release does not vouch for."""
    mounted = [os.path.realpath(p) for p in PUBLIC_READ_PATHS if os.path.exists(p)]

    def _mounted(d: str) -> bool:
        rd = os.path.realpath(d)
        return any(rd == m or rd.startswith(m + os.sep) for m in mounted)

    search = os.pathsep.join(d for d in (os.environ.get("PATH") or "").split(os.pathsep)
                             if os.path.isabs(d))
    path_dirs, binds, link_dirs = [], [], set()
    for name in ("gcc", "g++"):
        link = shutil.which(name, path=search) if search else None
        if not link:
            return [], []
        link_dir = os.path.dirname(os.path.abspath(link))
        link_dirs.add(link_dir)
        if len(link_dirs) > 1:
            return [], []                 # gcc and g++ from different directories
        chain = _link_chain(link)
        if chain is None:
            return [], []
        named = chain[-1] if chain else os.path.abspath(link)
        named_prefix = os.path.dirname(os.path.dirname(named))
        real_prefix = os.path.dirname(os.path.dirname(os.path.realpath(link)))
        if not (os.path.isdir(os.path.join(real_prefix, "libexec", "gcc"))
                or os.path.isdir(os.path.join(real_prefix, "lib", "gcc"))):
            return [], []                 # not a gcc prefix: nothing of it is bound
        hop_dirs = [os.path.dirname(h) for h in chain[:-1]]
        if not all(_mounted(d) or _under_toolchain_roots(os.path.realpath(d))
                   for d in [link_dir] + hop_dirs):
            return [], []                 # links outside the release tree are not trusted
        need = [c for c in [link_dir] + hop_dirs + [named_prefix, real_prefix] if not _mounted(c)]
        if any(_is_overbroad_dir(os.path.realpath(c)) or _is_secret(os.path.realpath(c))
               for c in need):
            return [], []
        if not _mounted(link_dir) and link_dir not in path_dirs:
            path_dirs.append(link_dir)
        binds += [c for c in need if c not in binds]
    return path_dirs, binds


# the release's own compiler's headers are library headers too, and they bound what a build may hash
# (library_sources.roots); this layer alone decides which compiler it trusts
library_sources.host_prefixes = lambda: _host_compiler()[1]


def _toolchain_passthrough():
    """Read the toolchain allowlist from the serve's environment. Returns ``(env, binds, path_dirs)``.
    Every value comes from the SERVE's environment (the deployment), never a posted request. A BINARY
    (NVDISASM, ...) is forwarded, its directory bound and put on PATH, ONLY when the directory resolves
    under a known root (_under_toolchain_roots: _base_roots, which holds the toolkit and Nsight
    Compute, and PUBLIC_READ_PATHS); a binary elsewhere ($HOME, a credential dir, the rest of /opt) is
    refused, so the tool is never granted a secret.
    A DATA file (SASS_RW_LEARNED) is bound as the FILE itself (never its
    directory) and refused if it is a known secret. CUDA_HOME, when a real non-overbroad, non-secret
    directory, defines a root and is bound. The nvcc policy word is forwarded verbatim. A name that is
    unset or names no existing path is skipped, so a misconfiguration falls back to the worker's own
    resolution. The host compiler (:func:`_host_compiler`) comes first on PATH, with its prefix
    bound."""
    env, binds, path_dirs = {}, [], []
    cuda_home = (os.environ.get("CUDA_HOME") or "").strip()
    if cuda_home and os.path.isdir(cuda_home):
        real = os.path.realpath(cuda_home)
        if safe_root(real):
            env["CUDA_HOME"] = real
            binds.append(real)
            path_dirs.append(os.path.join(real, "bin"))
    for name in _TOOLCHAIN_BIN_ENV:
        v = (os.environ.get(name) or "").strip()
        if not v or not os.path.exists(v):
            continue
        real = os.path.realpath(v)
        d = real if os.path.isdir(real) else os.path.dirname(real)
        if not d or not os.path.isdir(d) or _is_overbroad_dir(d) or not _under_toolchain_roots(d):
            continue                      # only a binary under a known toolchain root is bound
        env[name] = real
        binds.append(d)                   # the binary's directory, for co-located libraries
        path_dirs.append(d)
    for name in _TOOLCHAIN_DATA_ENV:
        v = (os.environ.get(name) or "").strip()
        if not v or not os.path.isfile(v):
            continue
        real = os.path.realpath(v)
        if _is_secret(real):
            continue                      # never bind a known secret file, even as a single file
        env[name] = real
        binds.append(real)                # the FILE itself, never its directory (no secret sibling)
    for name in _TOOLCHAIN_WORD_ENV:
        v = (os.environ.get(name) or "").strip()
        if v:
            env[name] = v
    # the host compiler's links go first on PATH, as they do in the serve's own environment
    cc_dirs, cc_binds = _host_compiler()
    binds += cc_binds
    return env, binds, cc_dirs + path_dirs


def default_ro_binds() -> List[str]:
    """The read-only paths a job needs: the base roots (the repo/release tree, the venv and
    interpreter store, the CUDA toolkit; never a symlink leaf or /home itself) plus the toolchain the
    worker needs beyond the toolkit (nvdisasm, cuobjdump, cuda-edit, the sass serve binary, the
    learned-rw data), each located from the serve's own environment. A data file is bound as the file
    itself, so the filter admits a file as well as a directory; _minimal still drops anything already
    inside a broader bound directory."""
    binds = set(_base_roots())
    binds |= set(_toolchain_passthrough()[1])
    return _minimal(b for b in binds if b and os.path.exists(b) and b != "/")


def _minimal(dirs) -> List[str]:
    """Drop any dir that is already inside another in the set, so no bind's target sits under a
    symlink or a narrower bind."""
    uniq = sorted(set(dirs))
    out = []
    for d in uniq:
        if not any(d != o and (d + os.sep).startswith(o + os.sep) for o in uniq):
            out.append(d)
    return out
