"""/api/share_create: a 7-day public link to one kernel's build.

A link is the build on the sharer's screen: the kernel's current artifact on this serve, projected to the
fields the page draws its Source and SASS panes from (``artifact_view.view_of``, which carries the source files
and leaves out every run, trace, GPU result and server path). Nothing is compiled again, so the link shows
exactly the SASS and attribution the sharer saw. The two halves are separate, so a people front reuses both:
:func:`share_bundle` makes the bundle from this serve's own files, and ``share_store.ShareStore.put`` keeps it.

The per-user and per-address limits are counted in this process's memory and reset by a restart, so the op
runs in the serve process. A personal workspace refuses it (``private_workspace``), unless its people front keeps
share links (install.sh --share-links), which then answers the page's share_create itself and asks this op only for
the link's bytes (serve/person_links.py). A serve in a Modal container (the hosted studio) keeps share links off
(``share_not_hosted``) unless KSCOPE_SHARE_DIR names a store for it.
"""
from __future__ import annotations

import base64
import contextvars
import math
import os
import threading
import time
from collections import deque
from email.utils import formatdate
from typing import Dict, List, Optional, Tuple

from .. import share_store as _ss
from .validate import _NAME_RE, _OpConfig, _sanitize_name

SHARE_CREATE_KEYS = frozenset({"name", "label"})

KEEP_NOTE = ("A share link lasts 7 days from when it is made, and opening it never extends that. The link "
             "records your address and browser.")

# (key, the limit's words, how many, in how many seconds, whose)
_RULES = (
    ("user_10m", "10 share links in any 10 minutes per user", 10, 600, "user"),
    ("user_day", "20 share links a day per user", 20, 86400, "user"),
    ("addr_day", "60 share links a day per client address", 60, 86400, "addr"),
)
_ADDR_MAX_BYTES = 64
_UA_MAX_BYTES = 512

# The request's client, from its transport: the address the per-address limit counts (the serve's
# trusted-proxy rule applied), the socket peer and the User-Agent. The handler sets it for each
# request, and an op that runs in the serve process reads it on the same thread.
_CLIENT: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar(
    "kscope_share_client", default=None)


def _clip(text: str, limit: int) -> str:
    return (text or "").encode("utf-8", "replace")[:limit].decode("utf-8", "ignore")


def note_client(addr: str, peer: str, user_agent: str) -> None:
    _CLIENT.set({"addr": _clip(addr, _ADDR_MAX_BYTES), "peer": _clip(peer, _ADDR_MAX_BYTES),
                 "ua": _clip(user_agent, _UA_MAX_BYTES)})


def _client() -> dict:
    return _CLIENT.get() or {"addr": "", "peer": "", "ua": ""}


class Limits:
    """Sliding windows of successful calls per user and per client address, by ``rules`` (rows of
    _RULES' shape; share_create's by default, and serve/gpu_warm_stop.py keeps its own)."""

    def __init__(self, clock=time.time, rules=_RULES):
        self.clock = clock
        self.rules = rules
        self._span = {key: span for key, _w, _n, span, _who in rules}
        self.lock = threading.Lock()
        self._hits: Dict[Tuple[str, str], deque] = {}

    def _expire(self, now: float) -> None:
        for k in list(self._hits):
            q = self._hits[k]
            while q and now - q[0] >= self._span[k[0]]:
                q.popleft()
            if not q:
                del self._hits[k]        # a stream of new users or addresses never grows the map

    def refusal(self, user: str, addr: str) -> Optional[Tuple[str, int]]:
        """``(the limits' words, retry_after_s)`` when this call would pass a limit, or None; the
        wait is the longest of the limits that refuse. Call it under ``lock``."""
        now = self.clock()
        self._expire(now)
        hit = []
        for key, words, limit, span, whose in self.rules:
            q = self._hits.get((key, user if whose == "user" else addr))
            if q is not None and len(q) >= limit:
                # the call is allowed once enough of the oldest entries leave the window
                hit.append((words, max(1, math.ceil(q[len(q) - limit] + span - now))))
        if not hit:
            return None
        return " and ".join(w for w, _r in hit), max(r for _w, r in hit)

    def count(self, user: str, addr: str) -> None:
        now = self.clock()
        self._expire(now)
        for key, _w, _n, _span, whose in self.rules:
            self._hits.setdefault((key, user if whose == "user" else addr), deque()).append(now)


_LIMITS = Limits()


def _refuse(code: int, err_code: str, error: str, **extra) -> Tuple[int, dict]:
    return code, {"ok": False, "stage": "request", "code": err_code, "error": error, **extra}


_HTTP = {"share_rate_limited": 429, "share_too_large": 413, "share_corrupt": 500,
         "share_dir_bad": 500, "share_unknown_name": 404, "share_no_build": 409, "share_imported": 409, "share_store_full": 507,
         "share_patch_unread": 409}


def refused_reply(e: _ss.ShareRefused) -> Tuple[int, dict]:
    extra = {"retry_after_s": e.retry_after_s} if e.retry_after_s is not None else {}
    return _refuse(_HTTP.get(e.code, 400), e.code, e.error, **extra)


def hosted_without_store() -> bool:
    """A serve in a Modal container with no share dir named: the hosted studio has no share Volume
    and no forwarded client address yet, so a link there would die with its container."""
    return (os.environ.get("MODAL_IS_REMOTE") == "1"
            and not os.environ.get(_ss.SHARE_DIR_ENV, "").strip())


def off_reason(data_dir: Optional[str] = None) -> Optional[Tuple[int, dict]]:
    """Why this serve offers no share links, as the refusal both share_create and the route
    answer, or None when it offers them. ``data_dir`` names the serve; the reasons are
    process-wide today."""
    if _ss.share_links_off():
        return _refuse(403, "share_off", f"share links are off on this serve ({_ss.SHARE_DIR_ENV}=off)")
    if hosted_without_store():
        return _refuse(403, "share_not_hosted",
                       "share links are off on this hosted serve until it has a share store",
                       hint=f"set {_ss.SHARE_DIR_ENV} to a persistent directory to turn them on")
    return None


#: In a personal workspace, whether its people front keeps share links (install.sh --share-links): set once by
#: personal_backend as it starts the person's serve, and read by share_create, which runs in that serve's process,
#: and by page_surface.public_refusal, which then lets a public person's serve answer the front's share_create
#:. It must stay False in the front, the guest serve and every shared serve, whose share_create it would
#: open to anonymous clients. It is no field of the op's config, so what a run snapshot pickles is the same with
#: links on or off (serve/run_snapshots.py SCHEMA).
FRONT_KEEPS_LINKS = False


def offered(srv) -> bool:
    """Whether serve ``srv``'s page offers share links, as /api/status tells it (``share_links``). A person's serve
    offers them only where its people front keeps them (install.sh --share-links), which then answers share_create
    itself (serve/person_links.py), and so even when the person's serve is public under a page-only front.
    Any other public serve does not, because it refuses share_create to its anonymous page
    (page_surface.PUBLIC_ONLY_FORBIDDEN_OPS), and no serve does while off_reason refuses."""
    if getattr(srv, "personal_client", lambda: False)():
        return getattr(srv, "share_links", False) is True
    return not getattr(srv, "public", False) and off_reason() is None


# -- the bundle -------------------------------------------------------------------------
def share_bundle(cfg: _OpConfig, name: str, label: Optional[str] = None) -> dict:
    """The share bundle of kernel ``name``'s current build on this serve, called ``label`` (by default
    ``name``), or ShareRefused saying why there is none. The artifact is read through the artifact loader,
    which refuses a file of the share store, so a creator record hard-linked into the data dir never rides
    out. Its view is the whole artifact, which ``share_store.encode`` cuts to the closed projection once, so
    a caller that sends a bundle elsewhere sends encode's bytes."""
    from .. import versions
    from .artifact_parse import load
    try:
        art = load(versions.artifact_path(cfg.data_dir, name))
    except (OSError, ValueError):
        art = None
    if not (isinstance(art, dict) and isinstance(art.get("functions"), dict) and art["functions"]):
        if not versions.artifact_claimed(cfg.data_dir, name):
            raise _ss.ShareRefused("share_unknown_name", f"There is no kernel named {name!r} on this serve.")
        raise _ss.ShareRefused("share_no_build", f"{name} has no build to share yet. Build it, then share it.")
    from ..import_artifact import is_import
    # the link's view (artifact_view.py) is a native build's; an imported kernel's draws from fields it leaves out
    if is_import(art):
        raise _ss.ShareRefused("share_imported", f"{name} is an imported kernel, which a link cannot show yet.")
    return {"format": _ss.FORMAT, "name": label or name, "view": _with_active_patch(cfg, name, art)}


def _with_active_patch(cfg: _OpConfig, name: str, art: dict) -> dict:
    """``art`` as the sharer's SASS pane shows it. The artifact holds the build's own compile, which for an inline-SASS
    kernel is its stub's; the pane draws the active patch's version instead, the patched program's artifact that
    edit._snapshot_cubin_variant made on this one (latency_ops.snapshot_read). So with a patch active the view is that
    version's artifact, shaped as a visitor's guest build's view is (inline_sass_build.patched_view). It is read only
    once saved, and only when it is small enough to parse in the serve, at most a link's MAX_INFLATED_BYTES, so a share
    never disassembles or recomputes anything here. With no patch active, ``art`` comes back as it is. A patch whose
    version cannot be read refuses, never shares the stub."""
    from .. import versions
    from ..patch_stack import _patches_path
    from . import latency_ops, patches
    from .inline_sass_build import patched_view
    try:
        big = os.path.getsize(_patches_path(cfg.workdir, name)) > _ss.MAX_INFLATED_BYTES
    except OSError:
        big = False                                     # no history: no patch
    pj = None if big else patches._load_patches(cfg.workdir, name)
    if pj is None or patches._history_load_refusal(pj, name) is not None:
        raise _ss.ShareRefused("share_patch_unread", f"{name}'s SASS edit history cannot be read here, so it cannot "
                                                     "be shared.")
    pid = int(pj["stack"][-1]) if pj.get("stack") else 0
    if pid == 0:
        return art
    rec = (pj.get("patches") or {}).get(str(pid))
    vid = rec.get("version_id") if isinstance(rec, dict) else None
    desc = view = None
    small = saved = False
    try:
        if isinstance(vid, str) and vid:
            small = latency_ops._small_snapshot(cfg, name, rec, limit=_ss.MAX_INFLATED_BYTES)
            if small:
                desc, view = versions.resolve_snapshot(cfg.data_dir, vid, kernel=name)
            else:
                saved = versions.descriptor_of(cfg.data_dir, vid, kernel=name) is not None
    except (OSError, ValueError):
        view = None
    if saved:
        raise _ss.ShareRefused("share_too_large", f"{name}'s SASS edit p{pid} is too big to share as a link.")
    if not _current_version(view, desc, rec, art):
        raise _ss.ShareRefused("share_patch_unread", f"{name}'s SASS edit p{pid} has no saved version this server can "
                               "share yet. Share it again in a minute.")
    # an inline-SASS kernel's rows are the patched program's own; another kernel's version keeps its nvcc rows
    return patched_view(view) if isinstance(view.get("inline_sass"), dict) else view


def _current_version(view, desc, rec, art: dict) -> bool:
    """Whether ``view``, the saved version artifact of patch record ``rec`` (``desc`` its descriptor), is what the
    sharer's pane shows of that patch, as latency_ops._disk_snapshot_entry and snapshot_read take one: the version of
    the very cubin the record names, of the build's arch, analysed by today's code, with a flow for every function."""
    from ..occupancy import canon_arch
    from . import latency_ops
    functions = view.get("functions") if isinstance(view, dict) else None
    if not (isinstance(functions, dict) and functions and isinstance(rec, dict)):
        return False
    sha = rec.get("sha256")
    if not (isinstance(sha, str) and sha and ((desc or {}).get("hashes") or {}).get("cubin_sha256") == sha):
        return False
    if canon_arch(view.get("arch")) != canon_arch(art.get("arch")):
        return False
    if latency_ops._snapshot_code_why({"code": (view.get("cubin_variant") or {}).get("analysis_code")}) is not None:
        return False
    return all(isinstance(F, dict) and isinstance(F.get("flow"), dict) for F in functions.values())


def link_headers(expires_at: float, now: float) -> Dict[str, str]:
    """The caching headers of a link's GET: what a link shows never changes while it lives, so the browser
    keeps it, for this person alone, until the link expires, and asks the server nothing meanwhile. The
    page reads the link's expiry from ``Expires``."""
    left = max(0, int(expires_at - now))
    return {"Cache-Control": f"private, max-age={left}, immutable",
            "Expires": formatdate(expires_at, usegmt=True)}


# -- the op -----------------------------------------------------------------------------
def _store(cfg: _OpConfig) -> _ss.ShareStore:
    return _ss.ShareStore(_ss.share_dir())


def _op_share_create(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Make a 7-day share link of kernel ``name``'s current build, which the link calls ``label`` (a project
    target's own name) when one is given. In a personal workspace whose people front keeps links (install.sh
    --share-links), answer the front the link's bytes instead, base64 of share_store.encode's gzip, which the front
    keeps (serve/person_links.py); anywhere else a personal workspace refuses."""
    personal = getattr(cfg, "private_workspace", False)
    if personal and not FRONT_KEEPS_LINKS:
        return _refuse(403, "private_workspace", "personal workspaces keep their kernels private")
    off = None if personal else off_reason(cfg.data_dir)
    if off is not None:
        return off
    name = body.get("name")
    if not isinstance(name, str) or not name or _sanitize_name(name) != name:
        return _refuse(400, "bad_request", "'name' must be a kernel's name")
    label = body.get("label")
    # the link's name shows in the page's own chrome, so it is a name, never a sentence
    if label is not None and (not isinstance(label, str) or not label or _NAME_RE.search(label)):
        return _refuse(400, "bad_request", "'label' must be a kernel's or a target's name")
    if personal:
        # the page's share_create goes to the front, which keeps the link; an agent's would get bytes and no link
        if getattr(cfg, "via_mcp", False):
            return _refuse(403, "share_from_page", "A share link is made from the page here: Share public link… in "
                                                   "a kernel's ⋯ menu.")
        try:
            _sid, _raw, gz = _ss.encode(share_bundle(cfg, name, label))
        except _ss.ShareRefused as e:
            return refused_reply(e)
        return 200, {"ok": True, "stage": "bundle", "name": name, "bundle": base64.b64encode(gz).decode("ascii")}
    client = _client()
    user = cfg.actor or "unknown"
    try:
        bundle = share_bundle(cfg, name, label)
        store = _store(cfg)
        with _LIMITS.lock:
            hit = _LIMITS.refusal(user, client["addr"])
            if hit is not None:
                words, retry = hit
                return _refuse(429, "share_rate_limited",
                               f"over the limit of {words}; try again in {retry} s",
                               retry_after_s=retry)
            who = {"addr": client["addr"], "user": user, "ua": client["ua"]}
            if client["peer"] and client["peer"] != client["addr"]:
                who["via"] = client["peer"]
            try:
                sid, expires_at = store.put(bundle, who)
            except OSError as e:
                return 200, {"ok": False, "stage": "persist", "code": "share_store_failed",
                             "error": f"the share store could not be written: {e.strerror or e}"}
            _LIMITS.count(user, client["addr"])
    except _ss.ShareRefused as e:
        return refused_reply(e)
    return 200, {"ok": True, "stage": "done", "id": sid, "name": name, "expires_at": expires_at,
                 "note": KEEP_NOTE}


# -- the daily sweep --------------------------------------------------------------------
def sweep_store() -> List[str]:
    """One sweep of this serve's store, when it offers share links; the ids it removed."""
    if off_reason() is not None:
        return []
    root = _ss.share_dir()
    if not os.path.isdir(root):
        return []                      # no link was ever made here: nothing to sweep, nothing made
    return _ss.ShareStore(root).sweep()
