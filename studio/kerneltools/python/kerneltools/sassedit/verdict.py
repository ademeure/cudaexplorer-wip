"""Is a cubin's schedule verified? One sha256 lookup (``lookup``) in a store shared by KernelBox and
KernelScope: ``$KBOX_VERDICT_STORE``, else ``$XDG_CACHE_HOME/cudaexplorer/verdicts``. Only a ``verified``
record makes bytes verified (a compiler's output, or apply-project's verifier under the identity that
wrote it); every other record only takes verification away, unreadable reads unverified, and negative
facts are append-only."""
from __future__ import annotations

from kerneltools.sassedit import session as _session

import hashlib
import json
import os
import re
import stat
import struct
import time

from rsi_core import sched_presets as _presets
from rsi_core.idwalk import Unusable as _Unusable
from rsi_core.io import atomic_path, atomic_write_bytes

ENV = "KBOX_VERDICT_STORE"
VERSION = 1
# the postures whose pass is a verified record: the compiler's, and apply-project's nvidia_mimicry fill
# (sched.VERIFIED_MODE). A record written before release K names the latter by its old name exact_safe
POSTURES = ("ptxas", "nvidia_mimicry")
_SHA = re.compile(r"[0-9a-f]{64}")
_BAD = {"unreadable": True}
# One record file, at most. A record grows with its inputs and the distinct facts they carry
# (record_write), and the largest seen (an apply over a cubin of 1774 kernels, one input sha each) is
# 124 KB. A member past the cap reads unreadable without being parsed, so a damaged or runaway store
# costs every lookup bounded memory and time: on 2026-10-16 a 4.5 GB member grown by stacked carried
# lists took a serve worker to 23 GB.
MAX_RECORD_BYTES = 16 << 20
# the words of every reason a check that passed was not recorded verified because this process had no
# verifier identity (record_verified, apply.py)
NO_IDENTITY = "no verifier identity"


def root() -> str:
    from rsi_core import serve_mode
    private = serve_mode.session_memo_dir("verdicts")
    if private is not None:
        return private
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.environ.get(ENV) or os.path.join(base, "cudaexplorer", "verdicts")


def _can_record() -> bool:
    """Whether this call may record: always under a serve owner, whose directory (or temporary
    directory, for a request that keeps nothing) bounds what it keeps, and elsewhere only when the
    request keeps something."""
    from rsi_core import serve_mode
    return serve_mode.session_memo_dir("verdicts") is not None or not serve_mode.keep_nothing()


def sha256(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def _bytes_of(x) -> bytes | None:
    """The bytes of ``x`` given as bytes or as a regular file; None for a sha or no such file."""
    if isinstance(x, (bytes, bytearray, memoryview)):
        return bytes(x)
    if _SHA.fullmatch(str(x)) and not os.path.lexists(str(x)):
        return None
    try:
        # a regular file only: a FIFO or device never blocks a lookup
        if not stat.S_ISREG(os.stat(str(x)).st_mode):
            return None
        fd = os.open(str(x), os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "rb") as f:
            fd = -1
            return f.read()
    except OSError:
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def _input_bytes_and_sha(x) -> tuple[bytes | None, str | None]:
    """Read a path once so its bytes and their digest always refer to the same build."""
    data = _bytes_of(x)
    if data is not None:
        return data, sha256(data)
    if _SHA.fullmatch(str(x)) and not os.path.lexists(str(x)):
        return None, str(x)
    return None, None


def _sha_of(x) -> str | None:
    """The sha of bytes, a file's content, or a sha itself; None: no such file."""
    return _input_bytes_and_sha(x)[1]


def text_sections(data: bytes) -> dict | None:
    """``{".text.<name>": words}`` of an ELF64 cubin, or None."""
    from rsi_core.elf_sections import iter_sections
    data = bytes(data)
    try:
        return {n: data[o:o + s] for n, _h, o, s in iter_sections(data, strict=True)
                if n.startswith(".text.")}
    except (ValueError, IndexError):
        return None


def arch_key(arch) -> str:
    """One spelling per arch (an ``f`` family member reads as its ``a`` member); an unknown one stays as
    is."""
    from kerneltools.sassedit import sched as _sched
    return _sched.contract_arch(arch) or str(arch)


def _vk(arch: str, words_sha: str) -> str:
    return sha256(("%s:%s" % (arch_key(arch), words_sha)).encode())


def _dir(kind: str, sha: str) -> str:
    return os.path.join(root(), kind, sha[:2])


def _read(path: str, key: str, dir_fd=None):
    """One record file: None when absent, _BAD when it is not a regular file (lstat first: never opens a
    FIFO or follows a link), larger than MAX_RECORD_BYTES (never parsed), not JSON, another version or
    another key."""
    try:
        st = os.lstat(path, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError:
        return _BAD
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_RECORD_BYTES:
        return _BAD
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError:
        return _BAD
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return _BAD
        with os.fdopen(fd, "rb") as f:
            fd = -1
            # read one byte past the cap: a file that grew since the lstat is refused too
            raw = f.read(MAX_RECORD_BYTES + 1)
            if len(raw) > MAX_RECORD_BYTES:
                return _BAD
            got = json.loads(raw)
    except (OSError, ValueError):
        return _BAD
    finally:
        if fd >= 0:
            os.close(fd)
    if not isinstance(got, dict) or got.get("key") != key or got.get("version") != VERSION:
        return _BAD
    return got


def _path(kind: str, sha: str) -> str:
    return os.path.join(_dir(kind, sha), sha + ".json")


def _set_path(kind: str, sha: str) -> str:
    return os.path.join(_dir(kind, sha), sha)


def _parent(kind: str, sha: str):
    """An fd of ``<root>/<kind>/<sha[:2]>``, each component opened O_NOFOLLOW; None when absent."""
    # A full store cannot prove a positive verdict. Its existing negative facts still apply.
    if kind not in ("written", "wkernel", "audit") and os.path.lexists(os.path.join(root(), ".full")):
        return _BAD
    try:
        fd = os.open(root(), os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        return None
    except OSError:
        return _BAD
    for part in (kind, sha[:2]):
        try:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except FileNotFoundError:
            os.close(fd)
            return None
        except OSError:
            os.close(fd)
            return _BAD
        os.close(fd)
        fd = nxt
    return fd


def _load(kind: str, sha: str | None):
    if not sha or not _SHA.fullmatch(str(sha)):
        return None if not sha else _BAD
    pfd = _parent(kind, sha)
    if pfd is None or pfd is _BAD:
        return pfd
    try:
        got = _read(sha + ".json", sha, dir_fd=pfd)
    finally:
        os.close(pfd)
    return got if got is None or got is _BAD or _valid(kind, got) else _BAD


def _load_set(kind: str, sha: str | None) -> tuple:
    if not sha:
        return [], False
    if not _SHA.fullmatch(str(sha)):
        return [], True
    pfd = _parent(kind, sha)
    if pfd is None:
        return [], False
    if pfd is _BAD:
        return [], True  # a symlinked ancestor: unverified
    try:
        dfd = os.open(sha, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pfd)
    except FileNotFoundError:
        return [], False
    except OSError:
        return [], True  # a link, a file, a race: unverified
    finally:
        os.close(pfd)
    out, bad = [], False
    try:
        with os.scandir(dfd) as it:
            names = sorted(e.name for e in it)
        for n in names:  # every member (writes land by rename)
            got = _read(n, sha, dir_fd=dfd)
            if got is None or got is _BAD or not _valid(kind, got):
                bad = True
            else:
                out.append(got)
    except OSError:
        bad = True
    finally:
        os.close(dfd)
    return out, bad


def _body(obj: dict, key: str) -> bytes:
    """A record file's exact bytes: what _atomic writes and what _add compares."""
    return json.dumps(dict(obj, key=key, version=VERSION), indent=1, sort_keys=True).encode()


def _atomic(path: str, obj: dict, key: str, *, keep: bool = False, body: bytes | None = None) -> None:
    """Write ``obj`` (as ``body`` when given) atomically; ``keep``: never replace a file already there
    (link, first wins). A request that keeps nothing (rsi_core.serve_mode.keep_nothing) writes
    nothing: every record of the store passes here, so no caller can leave one behind."""
    from rsi_core import serve_mode
    if not _can_record():
        return
    if serve_mode.session_memo_dir("verdicts") is not None:
        from kerneltools.sassedit import verdict_session
        with verdict_session.room(root(), len(body if body is not None else _body(obj, key))):
            _atomic_unchecked(path, obj, key, keep=keep, body=body)
        return
    _atomic_unchecked(path, obj, key, keep=keep, body=body)


def _atomic_unchecked(path, obj, key, *, keep=False, body=None):
    # the temporary file lives outside every set (whose members are all read) and renames into
    # place, or with ``keep`` links in only where no file is; 0600, as mkstemp made it before
    try:
        atomic_write_bytes(path, body if body is not None else _body(obj, key), create_mode=0o600,
                           fsync=False, mkdir=True, overwrite=not keep,
                           tmp_dir=os.path.join(root(), ".tmp"))
    except FileExistsError:
        if not keep:
            raise


def _int_or_none(x) -> bool:
    return x is None or (isinstance(x, int) and not isinstance(x, bool) and x >= 0)


def _strs(x) -> bool:
    return isinstance(x, list) and all(isinstance(k, str) for k in x)


def _shas(x) -> bool:
    return isinstance(x, list) and all(isinstance(k, str) and _SHA.fullmatch(k) for k in x)


def _str_or_none(x) -> bool:
    return x is None or isinstance(x, str)


def _dicts(x) -> bool:
    return isinstance(x, list) and all(isinstance(k, dict) for k in x)


_BASE = {"key", "version"}
_CARRIED = {"from": lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x)), "kinds": _strs,
            "sites": _int_or_none, "law_digest": _str_or_none,
            "below_contract": _dicts, "forced": _dicts}
# kind -> {field: check}; an unlisted field or a failed check makes a record unreadable (unverified,
# never raises)
_SCHEMA = {
    "verified": {"sha256": lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x)),
                 "arch": lambda x: isinstance(x, str), "posture": lambda x: _posture(x) in POSTURES,
                 "checked": lambda x: isinstance(x, str), "law_digest": _str_or_none,
                 "verifier": _str_or_none,
                 "kernels": lambda x: isinstance(x, dict) and all(
                     isinstance(k, str) and isinstance(v, str) and bool(_SHA.fullmatch(v))
                     for k, v in x.items()),
                 "identity": lambda x: x is None or isinstance(x, dict),
                 "regcounts": lambda x: isinstance(x, dict) and all(
                     isinstance(k, str) and (v is None or _int_or_none(v)) for k, v in x.items()),
                 "when": lambda x: isinstance(x, str)},
    "written": {"sha256": lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x)),
                "kinds": _strs, "sites": _int_or_none, "law_digest": _str_or_none,
                "tools": _strs, "inputs": _shas,
                "carried": lambda x: isinstance(x, list) and all(
                    isinstance(c, dict) and set(c) <= set(_CARRIED)
                    and all(_CARRIED[k](v) for k, v in c.items()) for c in x),
                "below_contract": _dicts, "forced": _dicts},
    "audit": {"state": lambda x: x in ("clean", "unsafe", "n/a", "unknown"),
              "sites": _int_or_none, "reason": lambda x: isinstance(x, str),
              "kernels": lambda x: isinstance(x, dict), "arch": lambda x: isinstance(x, str)},
    "vkernel": {"arch": lambda x: isinstance(x, str), "kernel": lambda x: isinstance(x, str),
                "cubin": lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x)),
                "words": lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x))},
    "wkernel": {"cubin": lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x))},
    "why": {"why": lambda x: isinstance(x, str) and bool(x),
            "hint": lambda x: x is None or x in _HINTS,
            "kinds": lambda x: isinstance(x, list) and all(isinstance(k, str) for k in x)},
}


def _valid(kind: str, rec: dict) -> bool:
    schema = _SCHEMA.get(kind)
    if schema is None:
        return isinstance(rec, dict)  # stress: information, shown as is
    try:
        if not set(rec) <= set(schema) | _BASE or \
                not all(schema[k](v) for k, v in rec.items() if k in schema):
            return False
        if kind in ("verified", "written") and rec.get("sha256") != rec.get("key"):
            return False
        if kind == "audit":
            st, n = rec.get("state"), rec.get("sites")
            return {"clean": n == 0, "n/a": n == 0, "unknown": n is None,
                    "unsafe": isinstance(n, int) and n >= 1}[st]
        return True
    except Exception:
        return False


def _put(kind: str, sha: str, obj: dict, *, keep: bool = False) -> None:
    _atomic(_path(kind, sha), obj, sha, keep=keep)


def _has_member(kind: str, sha: str, body: bytes, name: str | None = None) -> bool:
    """A member of the set (only ``name`` when given) already holds exactly ``body``, compared as bytes,
    so a member too large to parse counts too. Never follows a link or opens a FIFO."""
    d = _set_path(kind, sha)
    try:
        names = [name + ".json"] if name else os.listdir(d)
    except OSError:
        return False
    for n in names:
        p = os.path.join(d, n)
        try:
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode) or st.st_size != len(body):
                continue
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            with os.fdopen(fd, "rb") as f:
                fd = -1
                if f.read(len(body) + 1) == body:
                    return True
        except OSError:
            pass
        finally:
            if fd >= 0:
                os.close(fd)
    return False


def _add(kind: str, sha: str, obj: dict, name: str | None = None) -> None:
    """Append ``obj`` to the set, unless a member already says exactly this: a fact repeated (the same
    patch made again, the same audit) adds nothing, so a set grows with distinct facts only. Two writers
    at once may both append it; that costs a duplicate, never a fact."""
    body = _body(obj, sha)
    if _has_member(kind, sha, body, name):
        return
    name = name or "%d-%d-%s" % (time.time_ns(), os.getpid(), os.urandom(4).hex())
    _atomic(os.path.join(_set_path(kind, sha), name + ".json"), obj, sha, body=body)


def current_identity(arch, capture=False):
    from kerneltools.sassedit import sched as _sched
    return _sched.verifier_identity(arch, capture=capture)


def _identity_holds(ident, arch) -> bool:
    """The identity still stands where it is used: read again through the same current_identity and
    equal. Writer and reader both call it, so neither trusts an identity a save has
    overtaken. The writer's read runs inside walked_fresh, so it computes; a reader's may get
    identity()'s last answer while nothing that answer was computed from moved (identity.identity)."""
    try:
        return ident is not None and current_identity(arch) == ident
    except _Unusable:
        # libidwalk missing or stale (said with its fix): never read as another identity
        raise
    except (Exception, SystemExit):
        return False


def _posture(posture):
    """A stored posture by its new name (exact_safe reads as nvidia_mimicry); anything else as it is."""
    if not isinstance(posture, str) or posture == "ptxas":
        return posture
    try:
        return _presets.canonical(posture)
    except ValueError:
        return posture


#: the nvdisasm fork server's binaries in an identity's "binaries" part (identity.binaries_spelled)
_FORK_SERVER = ("nvfs.so", "nvdisasm_warm")


def _record_holds_under(then, now) -> bool:
    """Whether a verified record taken under identity ``then`` still holds under ``now``: they are
    equal, or ``then`` names both of the fork server's binaries absent where ``now`` names both
    present, and every other part is equal. Such a record was earned with the cold nvdisasm, the
    reference the fork server only has to reproduce (a sandboxed op worker turns the warm path off,
    toolbox.enable_local, so it records them absent while an unsandboxed serve finds them). The two
    come as a pair, so a state with one of them present explains neither, and is another identity on
    either side; so is the reverse, a record taken with them that are now absent or other bytes. Only
    this answer changes: every cache and store keys on the exact identity."""
    if then == now:
        return True
    if not (isinstance(then, dict) and isinstance(now, dict)):
        return False
    a, b = then.get("binaries"), now.get("binaries")
    if not (isinstance(a, dict) and isinstance(b, dict)) or \
            any(a.get(role) != "absent" for role in _FORK_SERVER) or \
            any(not isinstance(b.get(role), str) or b[role] == "absent" for role in _FORK_SERVER):
        return False
    return {**then, "binaries": {**a, **{r: b[r] for r in _FORK_SERVER}}} == now


def _record_ok(rec, sha) -> bool:
    """A readable verified record for exactly ``sha``; an nvidia_mimicry one only under the identity
    that wrote it."""
    if not (isinstance(rec, dict) and rec is not _BAD and _posture(rec.get("posture")) in POSTURES
            and rec.get("sha256") == sha) or rec.get("kinds"):
        return False  # a positive record with kinds is negative
    if rec["posture"] == "ptxas":
        return True
    try:
        ident = current_identity(rec.get("arch"))
    except _Unusable:
        raise
    except (Exception, SystemExit):  # an identity that fails: unverified
        return False
    return ident is not None and _record_holds_under(rec.get("identity"), ident) and \
        _identity_holds(ident, rec.get("arch"))


def record_verified(data: bytes, *, arch: str, posture: str, checked: str,
                    law_digest: str | None = None, verifier: str | None = None,
                    expect_identity: dict | None = None) -> dict:
    """Record that ``data`` and each of its kernels passed ``posture``. A good record stays; a stale or
    bad one is replaced. ``expect_identity``: the identity a deferred verify judged under; another now
    refuses. An old name records as its new one."""
    posture = _posture(posture)
    if posture not in POSTURES:
        raise ValueError("a verified record is written for %s only, not %r"
                         % (" or ".join(POSTURES), posture))
    texts = text_sections(data)
    if not texts:
        raise ValueError("not a cubin with .text sections: nothing to verify")
    sha, arch = sha256(data), arch_key(arch)
    ident = None
    if posture != "ptxas":
        ident = current_identity(arch, capture=True)
        if ident is None:
            from kerneltools.sassedit import identity as _ident
            raise ValueError("%s: %s: nothing recorded"
                             % (NO_IDENTITY, _ident.last_refusal() or "no solver checkout"))
        if expect_identity is not None and ident != expect_identity:
            raise ValueError("the verifier changed since the schedule was judged: "
                             "nothing recorded")
        # walked now even inside a caller's shared_walk block, whose later reads it then serves
        from kerneltools.sassedit import identity as _ident
        with _ident.walked_fresh():
            holds = _identity_holds(ident, arch)
        if not holds:
            raise ValueError("a verifier input changed while recording: nothing recorded")
    kernels = {nm[6:]: sha256(w) for nm, w in texts.items()}
    old = _load("verified", sha)
    try:
        keep = _record_ok(old, sha) and "regcounts" in old
    except _Unusable:
        keep = False    # libidwalk cannot confirm the old record, so this one replaces it
    # the parent first: a kernel pointer only names a written parent; a good record stays unless it lacks
    # register counts
    _put("verified", sha, {
        "sha256": sha, "arch": arch, "posture": posture, "checked": checked,
        "law_digest": law_digest, "verifier": verifier, "kernels": kernels,
        "regcounts": declared_regcounts(data, kernels),
        "identity": ident, "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        keep=keep)
    for name, ks in kernels.items():
        # one pointer per parent: the words stay verified while any parent is
        _add("vkernel", _vk(arch, ks), {"arch": arch, "cubin": sha, "kernel": name,
                                        "words": ks}, name=sha)
    return _load("verified", sha)


def record_compiled(data: bytes, *, arch: str, compiler: str = "nvcc") -> dict | None:
    """ptxas's own output is verified by definition; None for a non-cubin or an unwritable store."""
    try:
        return record_verified(data, arch=arch, posture="ptxas",
                               checked="the compiler's own output (%s), unedited" % compiler)
    except (OSError, ValueError):
        return None


def declared_regcount(data: bytes, kernel: str) -> int | None:
    """``kernel``'s declared register count (EIATTR_REGCOUNT, as the driver reads it), or None."""
    from kerneltools.sassedit.reschedule import declared_regcount as _declared
    try:
        return int(_declared(bytes(data), kernel))
    except (ValueError, IndexError, struct.error):
        return None


def declared_regcounts(data: bytes, kernels) -> dict[str, int | None]:
    """Read a cubin once, keeping each kernel's own count even if a sibling cannot be read."""
    from kerneltools.sassedit.reschedule import _declared_regcounts
    names = tuple(kernels)
    if len(names) > 1:
        try:
            counts = _declared_regcounts(bytes(data), set(names))
        except (ValueError, IndexError, struct.error):
            # A bad local section or an ambiguous symbol can affect just one kernel.
            pass
        else:
            return {k: counts.get(k) for k in names}
    return {k: declared_regcount(data, k) for k in names}


class VerifiedParents:
    """The verified cubins used by one apply. A later apply reads its own verdicts."""

    def __init__(self, arch: str):
        self.arch = arch
        self._parents = {}

    def _counts(self, sha):
        """Each distinct kernel body maps to its smallest verified register count."""
        if sha in self._parents:
            return self._parents[sha]
        rec = verified(sha)
        if not rec or rec.get("arch") != arch_key(self.arch):
            return {}
        # Identical kernels share one pointer. A record with no count
        # vouches for the words alone, never for a particular allocation.
        counts = rec.get("regcounts") or {}
        smallest = {}
        for name, words in (rec.get("kernels") or {}).items():
            old = smallest.setdefault(words, None)
            n = counts.get(name)
            if isinstance(n, int) and (old is None or n < old):
                smallest[words] = n
        self._parents[sha] = smallest
        return smallest

    def verifies(self, words_sha: str, regcount: int | None = None) -> bool:
        ptrs, bad = _load_set("vkernel", _vk(self.arch, words_sha))
        if bad:
            return False
        lost = None
        for p in ptrs:
            if p.get("words") != words_sha:
                continue
            try:
                counts = self._counts(p.get("cubin"))
            except _Unusable as exc:
                lost = exc  # another parent, for instance ptxas, may still verify the words
                continue
            if words_sha in counts:
                n = counts[words_sha]
                if regcount is None or (n is not None and n <= regcount):
                    return True
        if lost is not None:
            raise lost
        return False


def kernel_verified(words_sha: str, arch: str, regcount: int | None = None) -> bool:
    """Does a verified cubin list these words within the requested register budget?"""
    return VerifiedParents(arch).verifies(words_sha, regcount)


def verified(data_or_sha) -> dict | None:
    """The verified record of these bytes when lookup() reads them verified, else None."""
    v = lookup(data_or_sha)
    return v["verified"] if v["state"] == "verified" else None


def compiled(data_or_sha) -> bool:
    """True when these exact bytes read verified on the compiler's own record (record_compiled): a build
    wrote them, or an import whose code and control bytes equal a rebuild's. An edit's verified record
    has another posture, and bytes with a negative written record do not read verified, so the SASS and
    its control fields are the compiler's. The store is no authorization boundary: this decides only
    what a hazard list shows, never what an edit gate accepts. Never needs libidwalk: only a record of
    another posture reads the identity, and that record answers False either way."""
    try:
        rec = verified(data_or_sha)
    except _Unusable:
        return False
    return rec is not None and rec.get("posture") == "ptxas"


def _canon_facts(facts) -> list:
    """Below-contract records by their preset's new name: a store written before release K names it
    unsafe_measured."""
    return [dict(x, mode=_posture(x["mode"])) if isinstance(x, dict) and isinstance(x.get("mode"), str)
            else x for x in facts]


def _merge(entries: list) -> dict | None:
    if not entries:
        return None
    out = {"kinds": [], "carried": [], "inputs": [], "tools": [], "sites": None,
           "law_digest": None, "below_contract": [], "forced": []}
    for e in entries:
        for k in ("kinds", "carried", "inputs", "tools", "below_contract", "forced"):
            got = e.get(k) or []
            if k == "carried":
                # a record written before carried lists held each fact once reads as if it had
                got = [dict(c, **{f: _once(c[f]) for f in ("below_contract", "forced") if c.get(f)})
                       for c in got]
                got = [dict(c, below_contract=_canon_facts(c["below_contract"]))
                       if c.get("below_contract") else c for c in got]
            elif k == "below_contract":
                got = _canon_facts(got)
            out[k] += [x for x in got if x not in out[k]]
        if e.get("sites"):
            out["sites"] = max(int(e["sites"]), int(out["sites"] or 0))
        out["law_digest"] = out["law_digest"] or e.get("law_digest")
    return out


def _written(sha: str, sets: dict | None) -> tuple:
    """``_load_set("written", sha)``, read once per ``sets`` (one record_write's cache)."""
    if sets is None:
        return _load_set("written", sha)
    if sha not in sets:
        sets[sha] = _load_set("written", sha)
    return sets[sha]


def provenance(sha: str | None, *, _skip=(), _sets: dict | None = None) -> dict | None:
    """What our tools recorded writing ``sha`` (a cubin, or a kernel's words through its pointers), or
    None; a record that cannot be read adds the kind unreadable, behind a pointer too. record_write
    passes ``_skip`` (the cubin it writes, whose own records it never carries) and ``_sets``."""
    got, bad = _written(sha, _sets)
    if not got and not bad:
        ptrs, bad = _load_set("wkernel", sha)
        got = []
        for p in ptrs:
            if p.get("cubin") in (None, sha) or p["cubin"] in _skip:
                continue
            members, unreadable = _written(p["cubin"], _sets)
            got += members
            bad = bad or unreadable
    ent = _merge(got)
    if bad:
        ent = ent or _merge([{}])
        ent["kinds"] = list(dict.fromkeys(ent["kinds"] + ["unreadable"]))
    return ent


def _kinds(entry: dict | None) -> list:
    out = list((entry or {}).get("kinds") or [])
    for c in (entry or {}).get("carried") or ():
        out += c.get("kinds") or []
    return list(dict.fromkeys(out))


def _first(entry: dict | None, key: str, pick=None):
    vals = [(entry or {}).get(key)] + [c.get(key) for c in (entry or {}).get("carried") or ()]
    vals = [x for x in vals if x]
    return (pick(vals) if pick else vals[0]) if vals else None


def _once(facts, seen: set | None = None) -> list:
    """Each fact once, in first-seen order; ``seen`` holds what earlier lists of the same record
    already carry, so a fact rides once across them. Stacking them doubled a record each time a patch
    made the same words again (the words lead back to every earlier write of them), up to a 4.5 GB
    member on 2026-10-16."""
    out = []
    seen = set() if seen is None else seen
    for x in facts:
        k = json.dumps(x, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


class _UnrecordedLowering(OSError):
    """The store could not keep a current below_contract label."""


def record_write(data: bytes, *, kinds=(), sites=None, law_digest=None, inputs=(),
                 tool: str | None = None, below_contract=None, forced=None, sched=None) -> dict:
    """Append what a tool of ours wrote: its ``kinds``, ``sites``, ``law_digest`` and detail, and its
    ``inputs``, whose kinds, sites and detail it carries forward. A record grows with its inputs and
    the distinct facts they carry, never with how often the same bytes were written: it never carries
    the output's own earlier records (an apply names the words it wrote, which lead back to them),
    each fact rides once across its carried entries (else an apply over N kernels whose words all lead
    to one cubin held N copies of its N facts), and a record already in the set is not added again
    (_add). A record past MAX_RECORD_BYTES drops its detail lists, so it stays readable unless its
    inputs alone pass the cap. An edit can pass its schedule report as ``sched``. Only the records
    for the emitted words count, since a preset name alone says nothing about the bytes."""
    entry, _ = _record_write(data, kinds=kinds, sites=sites, law_digest=law_digest, inputs=inputs,
                             tool=tool, below_contract=below_contract, forced=forced, sched=sched)
    return entry


def _lookup_input(sha, output_sha, sets) -> dict:
    """An unconfirmed verification cannot clear an input's carried warnings."""
    try:
        return _lookup(sha, _skip=(output_sha,), _sets=sets)
    except _Unusable:
        written = provenance(sha, _skip=(output_sha,), _sets=sets)
        kinds = _kinds(written)
        return {"state": "below_contract" if "below_contract" in kinds else "unverified",
                "written": written, "kinds": kinds, "sites": _first(written, "sites", max)}


def _inputs_below(data: bytes, inputs) -> bool:
    """Judge apply's inputs without recording a write."""
    sha, sets = sha256(data), {}
    input_below = False
    for s in dict.fromkeys(map(_sha_of, inputs)):
        if s and _lookup_input(s, sha, sets)["state"] == "below_contract":
            input_below = True
    return input_below


def _record_write(data: bytes, *, kinds=(), sites=None, law_digest=None, inputs=(),
                  tool=None, below_contract=None, forced=None, sched=None) -> tuple[dict, bool]:
    """Also tell apply whether any input reads below_contract, using the same reads as provenance."""
    bc = (sched or {}).get("below_contract")
    if bc:
        kinds = ["below_contract", *kinds]
        sites = sum(int(x.get("sites") or 0) for x in bc) or None
        law_digest = next((x["law_digest"] for x in bc if x.get("law_digest")), None)
        below_contract = [{k: x[k] for k in ("kernel", "mode", "pairs", "sites", "law_digest",
                                             "changed_rows", "scope", "reason") if k in x} for x in bc]
    sha = sha256(data)
    ent = {"sha256": sha, "kinds": list(dict.fromkeys(str(k) for k in kinds)),
           "sites": int(sites) if sites else None, "law_digest": law_digest,
           "tools": [tool] if tool else [], "inputs": [], "carried": [],
           "below_contract": _once(below_contract or []), "forced": _once(forced or [])}
    sets: dict = {}            # each cubin's written set, read once for every input that leads to it
    carried_seen = {"below_contract": set(), "forced": set()}
    kept: set = set()          # the kernels the inputs already had
    input_below = False
    # An unchanged apply still has to judge its input. No write carries itself.
    seen = set() if tool == "apply-project" else {sha}
    for x in inputs:
        raw, s = _input_bytes_and_sha(x)
        if raw is not None:
            kept.update(sha256(w) for w in (text_sections(raw) or {}).values())
        elif s:
            rec = _load("verified", s)   # a cubin named by its sha: the kernels its record lists
            kernels = rec.get("kernels") if isinstance(rec, dict) and rec is not _BAD else None
            kept.update(k for k in (kernels or {}).values() if isinstance(k, str))
        if not s or s in seen:
            continue
        seen.add(s)
        source = _lookup_input(s, sha, sets)
        if source["state"] == "below_contract":
            input_below = True
        if s == sha:
            continue
        ent["inputs"].append(s)
        p = source["written"] or {}
        if source["kinds"]:
            c = {"from": s, "kinds": source["kinds"], "sites": source["sites"],
                 "law_digest": _first(p, "law_digest")}
            for k in ("below_contract", "forced"):
                got = _once(list(p.get(k) or []) + [x for cc in p.get("carried") or ()
                                                     for x in cc.get(k) or []], carried_seen[k])
                if got:
                    c[k] = got
            ent["carried"].append(c)
    if len(_body(ent, sha)) > MAX_RECORD_BYTES:
        # so it stays readable: the kinds, sites, law digest and inputs decide a lookup, while the
        # lists of bypasses and pairs are detail
        ent = dict(ent, below_contract=[], forced=[],
                   carried=[{k: v for k, v in c.items() if k not in ("below_contract", "forced")}
                            for c in ent["carried"]])
    lowered = input_below or "below_contract" in ent["kinds"]
    if lowered and not _can_record():
        raise _UnrecordedLowering("this request cannot record below_contract")
    try:
        _add("written", sha, ent)
        if _kinds(ent):
            # Only the words this write made lead back to it. Kept words stay the input's.
            kept.update(ent["inputs"])
            for w in (text_sections(data) or {}).values():
                if sha256(w) not in kept:
                    _add("wkernel", sha256(w), {"cubin": sha}, name=sha)
    except OSError as e:
        # An ordinary reschedule can also reproduce bytes that already carry a warning.
        if lowered or (sched is not None and _lookup_input(sha, sha, {})["state"] == "below_contract"):
            raise _UnrecordedLowering(f"cannot record below_contract ({e})") from e
        raise
    return ent, input_below


class _GateRefused(Exception):
    """The gate refused the bytes, so their temp file is not published."""


def write_cubin(path, data: bytes, *, gate=None, base=None, **record) -> str | None:
    """Write ``data`` atomically and record it. ``gate(tmp_path)`` judges the bytes first; its error is
    returned and nothing is written. On a suspended arch a changed control field, or no
    ``base``, refuses before anything is written."""
    from kerneltools.sassedit import suspension as _suspension
    _suspension.check_cubin(base, data, "the write of %s" % path)
    try:
        # 0600, as the mkstemp temp this replaced made it; the gate judges the temp's bytes
        with atomic_path(path, create_mode=0o600, fsync=False, allow_empty=True) as tmp:
            with open(tmp, "wb") as f:
                f.write(bytes(data))
            bad = gate(tmp) if gate is not None else None
            if bad:
                raise _GateRefused(bad)
            lowered = (record.get("sched") or {}).get("below_contract")
            try:
                record_write(data, **record)
            except OSError as e:
                if lowered or isinstance(e, _UnrecordedLowering) or (
                        base is not None and lookup(base)["state"] == "below_contract"):
                    raise ValueError(f"below_contract record failed, nothing written to {path} ({e})") from e
                import sys
                _session.emit("verdict store: %s not recorded (%s)" % (path, e), file=sys.stderr)
            # Publish a hardware reschedule only after its verdict can be read back.
            if lowered and lookup(data)["state"] != "below_contract":
                raise ValueError("The verdict store could not confirm the below_contract label.")
    except _GateRefused as refused:
        return refused.args[0]
    return None


def record_stress(data_or_sha, record: dict) -> None:
    """A stress validation of these bytes (the latest stays); never verifies."""
    sha = _sha_of(data_or_sha)
    if sha:
        try:
            _put("stress", sha, dict(record, cubin_sha256=sha))
        except OSError:
            pass  # evidence is information: a store failure loses it


def contract_audit(data: bytes, arch: str, *, keep: bool = True) -> dict:
    """NVIDIA's contract over every kernel (sched.contract_audit): ``state`` clean, unsafe, n/a (no
    contract) or unknown (never clean). Appended to the store unless ``keep`` is False."""
    from kerneltools.sassedit import sched as _sched
    try:
        got = _sched.contract_audit(bytes(data), arch)
    except Exception as e:  # an audit that fails says so
        got = {"state": "unknown", "sites": None,
               "reason": "the audit failed: %s: %s" % (type(e).__name__, e)}
    got = dict(got, arch=arch_key(arch))
    if keep:
        try:
            _add("audit", sha256(data), got)
        except OSError:
            pass  # the result is returned; callers act on it
    return got


def lookup(data_or_sha) -> dict:
    """The verdict: ``state`` verified, below_contract or unverified, with the records behind it. A
    libidwalk that is missing or stale leaves a verified record unconfirmed: when the store's own
    records of these bytes decide (an unsafe audit, written kinds, an unreadable record), that verdict
    comes back with ``why`` and ``error`` the library's text; otherwise (kinds carried from an input
    included) rsi_core.idwalk.Unusable is raised, naming the fix, for the caller's boundary to say.
    Never raises otherwise; a shadow-strict difference (rsi_core.idwalk.ShadowMismatch) is a
    BaseException and passes."""
    try:
        return _lookup(data_or_sha)
    except _Unusable:
        raise
    except (Exception, SystemExit) as e:
        try:
            sha = _sha_of(data_or_sha)
        except Exception:
            sha = None
        return {"sha256": sha, "state": "unverified", "guaranteed": False,
                "kinds": ["unreadable"], "sites": None, "law_digest": None, "from": [],
                "verified": None, "record": None, "written": None, "audit": None,
                "stress": None, "error": "%s: %s" % (type(e).__name__, e)}


def _lookup(data_or_sha, *, _skip=(), _sets=None) -> dict:
    sha = _sha_of(data_or_sha)
    raw = _load("verified", sha)
    why = ("the session's verification store is full"
           if os.path.lexists(os.path.join(root(), ".full")) else None)
    lost = None
    try:
        rec = raw if _record_ok(raw, sha) else None
        if rec is None and isinstance(raw, dict) and raw is not _BAD and raw.get("identity"):
            why = _identity_mismatch(raw)
    except _Unusable as e:
        # libidwalk missing or stale: the verified record cannot be confirmed, so the written kinds
        # and audits below decide, and else the error is raised below
        rec, why, lost = None, str(e), e
    if rec is not None:
        # a record from before release K reads under the posture's new name
        rec = dict(rec, posture=_posture(rec["posture"]))
    written, bad_w = _written(sha, _sets)
    audits, bad_a = _load_set("audit", sha)
    own = _merge(written)
    own_kinds = list((own or {}).get("kinds") or [])
    ent = own if own is not None else provenance(sha, _skip=_skip, _sets=_sets)
    unsafe = [a for a in audits if a.get("state") == "unsafe"]
    kinds = _kinds(ent)
    if unsafe and "below_contract" not in kinds:
        kinds.append("below_contract")
    bad = bad_w or bad_a or raw is _BAD
    if bad and "unreadable" not in kinds:
        kinds.append("unreadable")
    # Carried kinds yield only to a verified record of these exact bytes.
    blocked = bool(unsafe or own_kinds or bad)
    if rec and not blocked:
        state = "verified"
    else:
        state = "below_contract" if "below_contract" in kinds else "unverified"
    if lost is not None and not blocked:
        # only the record it cannot confirm could decide (kinds carried from an input yield to a
        # verified record): the caller says its fix
        raise lost
    sites = [_first(ent, "sites", max)] + [a.get("sites") for a in unsafe]
    return {"sha256": sha, "state": state, "guaranteed": state == "verified", "kinds": kinds,
            "sites": max((s for s in sites if s), default=None),
            "law_digest": (rec or {}).get("law_digest") or _first(ent, "law_digest"),
            "from": [c["from"] for c in (ent or {}).get("carried") or ()],
            "verified": rec if state == "verified" else None, "record": rec,
            "written": ent, "audit": unsafe[-1] if unsafe else (audits[-1] if audits else None),
            **({"why": why} if why and state != "verified" else {}),
            **({"error": "Unusable: %s" % lost} if lost is not None else {}),
            "stress": _load("stress", sha) if _load("stress", sha) is not _BAD else None}


# Suggested checks for an unverified edit, on every surface
GPU_CHECK = ("Run it on a GPU and compare its outputs with the original's (KernelBox "
             "run_cubin or sass_ab; KernelScope run with compare: true). A match is "
             "evidence for those inputs, not a proof of the schedule.")
# A deliberately unchecked instruction word or control span may itself be
# the subject of the experiment. Do not prescribe executing that schedule.
_INSPECT = ("Inspect the unchecked instructions and controls before using a GPU. "
            "Replace raw words with instructions, remove any force option and "
            "rebuild with schedule checks enabled. A matching output cannot "
            "verify a schedule.")
# the way to a verified verdict, by the kind of reason
_HINTS = {
    "input": "For a verified verdict, start from a cubin compiled on the machine that "
             "makes the edit (KernelScope and kbox climb record their nvcc output), "
             "with no check relaxed on it; a cubin uploaded to a remote server reads "
             "unverified there.",
    "relaxed": "For a verified verdict, redo the edit without the relaxed check.",
    "contract": "For a verified verdict, drop the lowering (hardware or nvidia_mimicry+rows, "
                "named by a block's sched(...) or an edit's sched), so every row keeps NVIDIA's "
                "documented timing.",
    "identity": "For a verified verdict, redo the edit with the tools installed here.",
    "schedule": "For a verified verdict, let the default scheduler (nvidia_mimicry) fill "
                "the edited rows: give them no control span.",
    "preset": "Another scheduling preset filled these rows, and only nvidia_mimicry's fill is "
              "verified. For a verified verdict, name nvidia_mimicry on the edit, or drop the "
              "setting that chose the other preset (the reply's sched.source names its level: an "
              "edit's sched, a block's sched(...), a request's mode or a global default); raw "
              "words and a forced build always run exact.",
    "deferred": "If the check is still running, look again in a few seconds. Otherwise "
                "redo the edit with the check inline (KernelScope inline_sass verify: "
                "\"inline\"; apply-project --oracle-gate).",
}
# the writer's reason while its deferred check is owed (until verify-applied records the bytes):
# explain() marks the verdict ``pending``. The store keeps DEFERRED_WHY instead, since a later
# lookup cannot know the check still runs.
PENDING_WHY = ("the check has not finished: verify-applied records these bytes as "
               "verified once its oracle gate and redump byte-verify pass on them")
PENDING_NEXT = ("Nothing has failed yet. Once verify-applied has run on the same dump "
                "(KernelScope runs it in the background), look up the verdict again: "
                "it reads verified if the check passed, and says why if it failed.")
DEFERRED_WHY = ("a deferred check (verify-applied: the oracle gate and the redump "
                "byte-verify) has not recorded these bytes as verified: it may still be "
                "running, or it failed or never ran")
# the reason for bytes no tool of ours recorded
NO_RECORD = ("nothing on this machine recorded these bytes as verified: this machine "
             "did not compile them, and no checked edit here wrote them")


# hints a store never holds, for an older reader rejects an unknown one: explain() derives each from its why
_DERIVED_HINTS = ("deferred", "preset")


def preset_why(why: str | None) -> bool:
    """``why`` says another preset than nvidia_mimicry filled the rows (apply.py ``unverified_why``; a
    reason kept before release K spells it exact_safe)."""
    why = why or ""
    names = ("nvidia_mimicry", "exact_safe")
    for p in names:
        marker = "outside %s's fill (mode " % p
        if marker in why:
            # "(mode nvidia_mimicry)", kept before the reason named what the fill did not cover, is no
            # other preset
            return why.split(marker, 1)[1].split(")", 1)[0].strip() not in names
    return False


#: the hints (_HINTS) of a kept reason that is the bytes' own, which the same tools give again: a relaxed or
#: forced check (--force and --sched-force-unproven included), a lowering, another preset, rows kept outside
#: nvidia_mimicry's fill
OWN_HINTS = ("relaxed", "contract", "preset", "schedule")
#: kept reasons that are the bytes' own when no hint came with them (a writer before the hint, service.py), each
#: asked for by the edit's own flag or tool: --force, --sched-force-unproven and a relaxed check (the relaxed
#: hint's), a register count the edit set below its input's (apply._regcount_why), and sass_reschedule's
#: output, which is never recorded verified (service.py). Every other reason stops an image, the judgement
#: calls too: fewer registers than every verified parent, an output apply-project did not build, no oracle
#: gate and redump on the bytes.
_OWN_REASONS = re.compile(r"--force$|--sched-force-unproven$|a check was relaxed\b"
                          r"|--set-regcount \S+=\d+ is not a raise over the input$"
                          r"|sass_reschedule's output is never recorded verified\b")


def tools_reason(v: dict) -> str | None:
    """Why bytes that are not verified owe that to the tools or the machine, else None. None for verified and
    below_contract bytes, for bytes whose own record names kinds (raw words, a forced or relaxed check: such
    a record blocks a verified one), and for a kept reason of their own (OWN_HINTS, _OWN_REASONS). Kinds carried
    from an input yield to a verified record of these bytes, so with only those a kept reason of the tools
    still counts. Every other case is the tools' or the machine's: no verifier identity, a deferred check that
    never recorded, a store that failed, is full or cannot be read, a record that does not hold here, or no
    record at all. Read in the store ``v``'s lookup read (root); an image's gallery bake refuses any
    (scripts/install_examples.py)."""
    if v.get("state") in ("verified", "below_contract"):
        return None
    if v.get("why"):
        return v["why"]     # the lookup's own: a full store, a record under other tools, libidwalk
    if "unreadable" in (v.get("kinds") or ()):
        return "a verdict-store record of these bytes cannot be read"
    sha = v.get("sha256")
    own, _bad = _load_set("written", sha)
    if (_merge(own) or {}).get("kinds"):
        return None
    rec = _load("why", sha)
    why = rec.get("why") if isinstance(rec, dict) and rec is not _BAD else None
    if not isinstance(why, str) or not why:
        return None if v.get("kinds") else NO_RECORD    # with carried kinds alone: the input's own
    hint = rec.get("hint") or ("preset" if preset_why(why) else None)
    return None if hint in OWN_HINTS or _OWN_REASONS.match(why) else why


def record_why(data: bytes, why: str, hint: str | None = None, *, kinds=()) -> None:
    """Keep the latest reason a writer did not record ``data`` verified, for explain(); never changes a
    verdict. ``kinds``: the kinds the writer recorded for ``data`` that this reason explains, so
    explain() gives it in place of its general words for them."""
    if why:
        kinds = sorted({str(k) for k in kinds})
        _put("why", sha256(data), {"why": str(why), "hint": hint if hint in _HINTS
                                   and hint not in _DERIVED_HINTS else None,
                                   **({"kinds": kinds} if kinds else {})})


def explain(v: dict, why: str | None = None, hint: str | None = None) -> dict | None:
    """``{"why", "next"}`` for a verdict that is not verified: why not, then the GPU check and the way to
    a verified verdict. Forced and raw edits get inspection advice first. None when verified.
    ``why``/``hint``: the writer's own reason, else the stored
    one. ``why`` == PENDING_WHY adds ``pending: True``."""
    if v.get("state") == "verified":
        return None
    own = [k for k in ((v.get("written") or {}).get("kinds")) or () if k != "unreadable"]
    kinds = list(v.get("kinds") or [])
    rec = _load("why", v.get("sha256"))
    stored = rec if isinstance(rec, dict) and rec is not _BAD \
        and isinstance(rec.get("why"), str) and rec["why"] else None
    if stored is not None and not v.get("why"):
        if why is None:
            why, hint = stored["why"], stored.get("hint")
            if why == DEFERRED_WHY and hint is None:
                # stored with no hint: an older reader rejects an unknown one
                hint = "deferred"
            elif hint is None and preset_why(why):
                hint = "preset"
        elif hint is None and why == stored["why"]:
            hint = stored.get("hint")
    if own and "below_contract" not in own and stored is not None \
            and set(own) <= set(stored.get("kinds") or ()):
        why, hint = stored["why"], stored.get("hint")      # the writer's own reason for its kinds
    elif own and "below_contract" not in own:
        why, hint = ("a check was relaxed or skipped when these bytes were written (%s)"
                     % ", ".join(own)), "relaxed"
    elif why == PENDING_WHY and v.get("state") == "unverified":
        return {"why": why, "next": PENDING_NEXT, "pending": True}
    elif not why and v.get("why") and not v.get("error"):
        # (a why with an error is libidwalk's text beside records that decided: they explain it)
        changed = _identity_change_words(v["why"])
        why, hint = (("these bytes passed the check under other tools or settings than the "
                      "ones running now (%s), so that record does not hold here: %s"
                      % (changed, v["why"])) if changed else
                     ("these bytes were verified, but that record does not hold here: %s"
                      % v["why"])), "identity"
    elif v.get("state") == "below_contract" and any(
            r.get("scope") == "whole-kernel" for r in (v.get("written") or {}).get("below_contract") or ()):
        why, hint = "The hardware schedule can go below NVIDIA's spacing (below_contract).", "contract"
        reason = next((r["reason"] for r in v["written"]["below_contract"] if r.get("reason")), None)
        if reason:
            why += " " + reason
    elif v.get("state") == "below_contract" and not why:
        sites = " at %d place(s)" % v["sites"] if v.get("sites") else ""
        why, hint = ("these bytes break NVIDIA's documented timing rules%s "
                     "(below_contract)" % sites), "contract"
    elif not why and "unreadable" in kinds:
        why, hint = ("a verdict-store record of these bytes cannot be read, so they count "
                     "as unverified"), None
    elif not why and kinds:
        why, hint = ("a check was relaxed or skipped for an input these bytes came from (%s)"
                     % ", ".join(kinds)), "relaxed"
    elif not why:
        why, hint = NO_RECORD, "input"
    inspect = {"raw_words", "forced", "sched_forced"}.intersection(kinds + own)
    advice = _INSPECT if inspect else GPU_CHECK
    return {"why": why, "next": " ".join(x for x in (advice, _HINTS.get(hint)) if x)}


#: the most of explain()'s reason a header or a line carries
REASON_MAX = 400
#: how describe() begins the line of bytes the store's lookup gave no reason about, before explain()'s
#: (the writer's kept reason, else NO_RECORD). A store's own reason (a record under other tools, a full or
#: unreadable store) comes in parentheses and kinds after a colon, so a reader that asks whether the store
#: holds anything about the bytes tells them apart by this prefix (KernelScope's serve/verdict.py).
BECAUSE = "unverified, because "


def _reason(v: dict) -> str | None:
    """explain()'s reason for a verdict that is not verified, cut to REASON_MAX; None when verified. A store
    that cannot be read says so in its place, since a header or a line never fails."""
    try:
        why = (explain(v) or {}).get("why")
    except (OSError, ValueError) as e:
        why = "the reason could not be read from the verdict store: %s" % e
    if not why:
        return None
    return why if len(why) <= REASON_MAX else why[:REASON_MAX - 3] + "..."


def header(v: dict) -> str:
    """The compact form for an HTTP header: state, sha, law digest, kinds, why a verified record does
    not hold here, and for every other verdict that is not verified explain()'s reason (``reason=``).
    Printable ASCII: a why can name a library's path, whose CR or LF would start another header line and
    whose other characters an HTTP header (sent as Latin-1) cannot carry, so a value with any character
    outside printable ASCII comes escaped as a Python literal (unicode_escape)."""
    reason = None if v.get("why") or v.get("state") == "verified" else _reason(v)
    s = "; ".join(["%s; sha256=%s" % (v["state"], v["sha256"])]
                  + (["law=%s" % v["law_digest"]] if v.get("law_digest") else [])
                  + (["kinds=%s" % ",".join(v["kinds"])] if v.get("kinds") else [])
                  + (["why=%s" % v["why"]] if v.get("why") else [])
                  + (["reason=%s" % reason] if reason else []))
    return s if all(" " <= c <= "~" for c in s) else s.encode("unicode_escape").decode("ascii")


# a verifier identity's parts (identity._compute), in words
_IDENTITY_PARTS = {"bundle": "the scheduler bundle", "env": "a setting the verifier reads",
                   "binaries": "a tool binary", "libs": "a shared library", "trees": "the code",
                   "python": "the Python interpreter", "site": "an installed package"}


def _identity_change_words(slug: str) -> str | None:
    """What changed between a verified record's identity and this process's, in words, from
    :func:`_identity_mismatch`'s ``recorded-under-another-identity(trees.core,env)``; None for
    another reason."""
    m = re.fullmatch(r"recorded-under-another-identity\((.+)\)", str(slug or ""))
    if m is None:
        return None
    words = []
    for part in m.group(1).split(","):
        top, _, sub = part.partition(".")
        words.append("the %s code" % sub.replace("_", "-") if top == "trees" and sub
                     else _IDENTITY_PARTS.get(top, top))
    words = list(dict.fromkeys(words))
    return "%s %s" % (", ".join(words), "differs" if len(words) == 1 else "differ")


def _identity_mismatch(rec) -> str | None:
    """Why a verified record of these bytes does not hold in this process."""
    try:
        now = current_identity(rec.get("arch"))
    except _Unusable:
        raise
    except (Exception, SystemExit) as e:
        return "no-identity-here(%s)" % type(e).__name__
    if now is None:
        return "no-identity-here"
    if not _identity_holds(now, rec.get("arch")):
        return "a-verifier-input-changed-during-the-lookup"
    then = rec.get("identity") or {}
    if _record_holds_under(then, now):
        return None
    parts = []
    for k in sorted(set(now) | set(then)):
        a, b = now.get(k), then.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            parts += ["%s.%s" % (k, x) for x in sorted(set(a) | set(b)) if a.get(x) != b.get(x)]
        else:
            parts.append(k)
    return "recorded-under-another-identity(%s)" % ",".join(parts) if parts else None


def describe(v: dict) -> str:
    """One line: ``verified (ptxas)``; ``unverified: below_contract (3 sites, law abc123), from
    <sha12>``; ``unverified (<the store's reason>)``; or ``unverified, because <explain()'s reason>``
    (BECAUSE)."""
    if v["state"] == "verified":
        rec = v["verified"]
        law = ", law %s" % rec["law_digest"] if rec.get("law_digest") else ""
        also = "; its inputs carried %s" % ", ".join(v["kinds"]) if v["kinds"] else ""
        return "verified (%s%s)%s" % (rec["posture"], law, also)
    if not v["kinds"]:
        if _identity_change_words(v.get("why")):
            # a verified record the tools running now do not vouch for (an update, a redeploy, a
            # setting the verifier reads)
            return "unverified (verified under other tools or settings)"
        if v.get("why"):
            return "unverified (%s)" % v["why"]
        reason = _reason(v)
        return BECAUSE + reason if reason else "unverified"
    ev = ", ".join(x for x in ("%s sites" % v["sites"] if v["sites"] else "",
                               "law %s" % v["law_digest"] if v["law_digest"] else "") if x)
    s = "unverified: " + ", ".join(
        k + (" (%s)" % ev if k == "below_contract" and ev else "") for k in v["kinds"])
    if v["from"]:
        s += ", from " + ", ".join(x[:12] for x in v["from"][:3])
    if isinstance(v.get("stress"), dict) and v["stress"].get("label"):
        s += "; stress: %s" % v["stress"]["label"]
    return s
