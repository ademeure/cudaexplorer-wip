"""The two GET routes that let a user deploy their own KernelBox for this page ("My Modal GPU").

``GET /api/kbox_link/cell`` answers the KernelBox install script (KernelBox's own
``page_install/install_cell.py``), byte for byte, with the current bundle's sha256 and the script's and
the bundle's paths on this server, for the page to build the command from: ``{"ok": true, "script",
"script_sha256", "script_path", "bundle_sha256", "bundle_path"}``, or 503 ``no_bundle``. Behind a front
door only signed-in callers get it.

``GET /kbox/script/<token>/<sha256>/kbox_install.py`` serves that script, for ``uv run <URL>``, under
the same path secret and rules as the bundle: only while ``<sha256>`` is the script's own.

``GET /kbox/bundle/<token>/<sha256>.tar.gz`` serves that bundle with no login: the install script, run
with the user's own Modal CLI, fetches it. The token is this server's random path secret (64 hex
digits, 256 bits), read from the mode-600 file ``KSCOPE_KBOX_BUNDLE_TOKEN_FILE`` names, so the address
cannot be guessed from the public sha256; the cell checks the bytes against the sha256 anyway. Only
the exact path is served, only from ``KSCOPE_KBOX_BUNDLE_DIR``, only a regular file whose bytes hash
to its name, and there is no listing. Any other path answers as any unknown path does, and no path
under ``/kbox/`` is logged. Without both settings the server offers no bundle.

The bundle directory is what ``python -m kernelbox.page_bundle build --out DIR`` writes:
``<sha256>.tar.gz`` files and ``current.json`` naming the latest.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from pathlib import Path
from typing import Optional, Tuple

CELL_PATH = "/api/kbox_link/cell"
BUNDLE_PREFIX = "/kbox/"
_BUNDLE_RE = re.compile(r"/kbox/bundle/([0-9a-f]{64})/([0-9a-f]{64})\.tar\.gz")
_SCRIPT_RE = re.compile(r"/kbox/script/([0-9a-f]{64})/([0-9a-f]{64})/kbox_install\.py")
_TOKEN_RE = re.compile(r"[0-9a-f]{64}")
_MAX_BUNDLE = 64 << 20


def turned_off() -> bool:
    """Whether the install turned Your Modal GPU off (KSCOPE_OWN_GPU=off, the installer's --own-gpu off): then no
    serve relays a person's GPU work to their own KernelBox, offers its setup or serves its bundle."""
    return (os.environ.get("KSCOPE_OWN_GPU") or "").strip() == "off"


def bundle_dir() -> Optional[Path]:
    d = (os.environ.get("KSCOPE_KBOX_BUNDLE_DIR") or "").strip()
    return Path(d) if d and not turned_off() else None


def path_token() -> Optional[str]:
    """This server's bundle path secret: the 64 hex digits in the file KSCOPE_KBOX_BUNDLE_TOKEN_FILE
    names, when that is a regular file of this user's that nobody else may read; else None."""
    name = (os.environ.get("KSCOPE_KBOX_BUNDLE_TOKEN_FILE") or "").strip()
    if not name or turned_off():
        return None
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
            return None
        text = os.read(fd, 129).decode("ascii", "replace").strip()
    except OSError:
        return None
    finally:
        os.close(fd)
    return text if _TOKEN_RE.fullmatch(text) else None


def _bundle_sha(path: str, pattern=_BUNDLE_RE) -> Optional[str]:
    """The sha256 a request's whole path (query included) names, when it is this server's exact
    bundle path (or script path, with ``_SCRIPT_RE``); the token is compared in constant time."""
    m = pattern.fullmatch(path)
    if m is None:
        return None
    token = path_token()
    if token is None or not hmac.compare_digest(m.group(1), token):
        return None
    return m.group(2)


def _verified(path: Path, sha: str) -> Optional[bytes]:
    """The bytes of ``path`` when it is a regular file under the cap whose bytes hash to ``sha``.
    The file is opened without following a link and read once; those very bytes are hashed and
    returned, so a file changed or swapped meanwhile can never be served under this name."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks, n = [], 0
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            n += len(chunk)
            if n > _MAX_BUNDLE:
                return None
            chunks.append(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    data = b"".join(chunks)
    return data if hashlib.sha256(data).hexdigest() == sha else None


def current_sha(d: Optional[Path] = None) -> Optional[str]:
    """The sha256 of the bundle current.json names, when that file is there and hashes to it."""
    d = bundle_dir() if d is None else d
    if d is None:
        return None
    try:
        sha = json.loads((d / "current.json").read_text()).get("sha256")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        return None
    return sha if _verified(d / f"{sha}.tar.gz", sha) is not None else None


def _cell_source() -> Path:
    from rsi_core import paths
    return Path(paths.unit_root("kernelbox")) / "page_install" / "install_cell.py"


def cell_reply(actor: str) -> Tuple[int, dict]:
    """The install script's exact bytes (the page shows and copies them unchanged, the same bytes
    its command runs), and the script's and the bundle's paths the page's command names. Only a
    person a gateway or front door signed in (``actor``, principal.resolve_actor with no address)
    gets it, because it names the bundle's secret path: a bare loopback caller may be any user of
    the box. The refusal comes first, so it says nothing about whether a bundle is offered."""
    if not actor.startswith("human:"):
        return 403, {"ok": False, "code": "sign_in_required",
                     "error": "the KernelBox install command is shown only to a signed-in user",
                     "hint": "open the studio through its sign-in URL"}
    sha, token = current_sha(), path_token()
    if sha is None or token is None:
        return 503, {"ok": False, "code": "no_bundle",
                     "error": "this server offers no KernelBox bundle (KSCOPE_KBOX_BUNDLE_DIR and "
                              "KSCOPE_KBOX_BUNDLE_TOKEN_FILE)"}
    try:
        data = _cell_source().read_bytes()
        text = data.decode("utf-8")
    except Exception as exc:                     # noqa: BLE001 - said in words
        return 503, {"ok": False, "code": "no_cell",
                     "error": f"the KernelBox install script is not readable here: {exc}"}
    script_sha = hashlib.sha256(data).hexdigest()
    return 200, {"ok": True, "script": text, "script_sha256": script_sha, "bundle_sha256": sha,
                 "script_path": f"kbox/script/{token}/{script_sha}/kbox_install.py",
                 "bundle_path": f"kbox/bundle/{token}/{sha}.tar.gz"}


def is_bundle_path(path: str) -> bool:
    """Whether a request's whole path (query included) is this server's exact bundle or script path."""
    return _bundle_sha(path) is not None or _bundle_sha(path, _SCRIPT_RE) is not None


def script_bytes(path: str) -> Optional[bytes]:
    """The install script for ``GET path``, or None (a 404) unless the path names its own sha256."""
    sha = _bundle_sha(path, _SCRIPT_RE)
    if sha is None:
        return None
    try:
        data = _cell_source().read_bytes()
    except OSError:
        return None
    return data if hmac.compare_digest(hashlib.sha256(data).hexdigest(), sha) else None


def bundle_bytes(path: str) -> Optional[bytes]:
    """The bytes for ``GET path``, or None (a 404) for anything but an exact, verified bundle."""
    sha = _bundle_sha(path)
    d = bundle_dir()
    if sha is None or d is None:
        return None
    return _verified(d / f"{sha}.tar.gz", sha)
