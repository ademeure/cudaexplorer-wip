"""The serve's start-up: make_server builds the live server, serve() is the CLI entry that decides
the tool sandbox and runs the boot (_serve_until_stopped), and the prewarm helpers ready workers
in the background.  It lives apart from the package's __init__.py because the test conftest calls
load_server there after collection, so any edit to __init__.py selects every KernelScope test,
while an edit here selects only the tests that reach start-up.  The package still answers
make_server and serve (__init__.py:__getattr__); a test or caller that rebinds one of these
names patches this module, because the boot reads them from here."""
from __future__ import annotations

import contextlib
import errno
import os
import signal
import socket
import sys
import threading
from rsi_core import distribution, forksafe
import time
from functools import partial
from typing import List, Optional

from . import load_server
# Importing _surface loads the whole server in the order it has always loaded.  The names below
# are the ones start-up reads, so a test that rebinds one patches this module.
from ._surface import (LiveHandler, LiveServer, _arm_stack_dump,
                       _LANE_MISC, _spawn_lane_worker, _spawn_sassdump_worker, textedit_caps)
from rsi_core import mcp as _mcp
from ..gc_tune import tune_gc  # op_worker and zygote read it here too, where tests stub it


def make_server(host: str = "127.0.0.1", port: int = 8321,
                webui_dir: str = "webui", data_dir: Optional[str] = None,
                workdir: str = os.path.join("work", "serve"),
                allow_run: bool = True, arch: Optional[str] = "sm_89",
                lock_wait: float = 60.0, op_timeout: Optional[float] = None,
                gpu_type: Optional[str] = None, nvcc_flags_policy: Optional[str] = None,
                watch_roots: Optional[List[str]] = None,
                keep_warm_s: Optional[int] = None, retention: str = "shared",
                people_dir: Optional[str] = None, personal_backend=None, warm_parent=None,
                listen_sock=None, preview_builds: bool = False, share_links: bool = False) -> LiveServer:
    """Build, but do not start, the live server.  Port 0 gives an ephemeral one.

    ``host`` defaults to LOOPBACK: this server compiles and runs arbitrary
    posted code, so binding every interface must be an explicit caller decision
    (``--host 0.0.0.0``) and never a silent default.

    ``listen_sock`` is a listening socket the server adopts instead of binding: the one a personal
    front bound for a person's serve (people.py:PersonalFront._spawn_held).
    ``retention`` is the serve's --retention policy: ``shared`` (one shared workspace) or ``personal``,
    which keeps each person's workspace under ``people_dir`` (PERSONAL_RETENTION.md; default
    ``people`` beside the data dir). With ``preview_builds`` a personal serve's front starts a guest
    serve for the door's visitors (serve/guests.py), and with ``share_links`` too its people share kernels by links
    that it keeps (serve/person_links.py)."""
    load_server()
    webui_dir = os.path.abspath(webui_dir)
    if data_dir is None:
        data_dir = os.path.join(webui_dir, "data")
    handler = partial(LiveHandler, directory=webui_dir)
    srv = LiveServer((host, port), handler, webui_dir=webui_dir, retention=retention,
                     data_dir=data_dir, workdir=workdir, allow_run=allow_run,
                     arch=arch, lock_wait=lock_wait, op_timeout=op_timeout, gpu_type=gpu_type,
                     nvcc_flags_policy=nvcc_flags_policy, watch_roots=watch_roots,
                     keep_warm_s=keep_warm_s,
                     people_dir=people_dir, personal_backend=personal_backend, warm_parent=warm_parent,
                     listen_sock=listen_sock, preview_builds=preview_builds, share_links=share_links)
    # a kernel under this work dir compiles with its compiler choice in this process too (the
    # ops that run here, and the lane zygote that forks from it), as in its lane workers
    from .. import nvrtc_path
    nvrtc_path.serve_root(srv.workdir)
    _check_share_dir(srv)
    from .share_ops import off_reason
    if off_reason(srv.data_dir) is None:
        srv.start_share_sweep()
    return srv


def _client_roots(cfg) -> list:
    """Every tree a client may read files from by path: the data dir, the workdir, and the H5,
    numscope, import and watch roots, each as its real path, once."""
    from . import h5_ops, import_ops, numscope_ops
    roots = [getattr(cfg, "data_dir", None), getattr(cfg, "workdir", None)]
    roots += h5_ops._allowed_roots(cfg) + numscope_ops._allowed_roots(cfg)
    roots += import_ops.read_roots()
    roots += [p for p in os.environ.get("KSCOPE_WATCH_ROOTS", "").split(
        os.pathsep) if p.strip()]
    return list(dict.fromkeys(os.path.realpath(os.path.expanduser(r))
                              for r in roots if r))


def _check_share_dir(srv) -> None:
    """Refuse to start when the share store overlaps a tree the serve reads files from by path:
    every client read root (:func:`_client_roots`), plus the webui dir, the welcome overlay, the H5Web bundle
    dir and the watch roots. A compile reads the workdir and the include dirs below it, which no
    fd-checked helper guards, so an overlap is never run with share links off: the operator moves
    the store or sets ``KSCOPE_SHARE_DIR=off``, with which no store is made or swept. A relative
    KSCOPE_SHARE_DIR refuses too, and a serve that offers no share links has no store to check."""
    from . import share_ops
    if share_ops.off_reason() is not None:
        return
    from .. import share_store
    from .handler_api import ApiRoutesMixin
    try:
        share = share_store.share_dir()
        roots = [*_client_roots(srv._op_config()), srv.webui_dir, srv.webui_overlay,
                 ApiRoutesMixin._h5web_bundle_dir(),
                 *getattr(getattr(srv, "watch", None), "roots", ())]   # --watch-root too
        why = share_store.served_overlap(share, roots)
    except ValueError as e:
        why = str(e)
    if why is not None:
        srv.server_close()
        raise ValueError(why)


def _sassdump_prewarm_off() -> bool:
    """``KSCOPE_SASSDUMP_PREWARM=0`` or ``KERNELSCOPE_NO_PREWARM=1``: no dump-lane worker at the serve's
    start, so no warm parent either, and no inline-SASS warm-up, whose worker forks from that parent."""
    return (os.environ.get("KSCOPE_SASSDUMP_PREWARM", "1").strip().lower() in ("0", "off", "no", "false")
            or bool(os.environ.get("KERNELSCOPE_NO_PREWARM")))


# The deploy walk (_walk_when_idle): how often it looks again for an idle serve, how long it looks
# before it gives up until its next go (seconds), and how many walks a request may stop first
_TREE_WALK_POLL_S = 1.0
_TREE_WALK_QUIET_WAIT_S = 600.0
_TREE_WALK_TRIES = 5


class _TreeWalkGo:
    """The deploy walk's go (_walk_server_trees), which a serve keeps as
    ``srv._server_trees_go``. The thread that named the trees waits on ``wake``; ``asked`` says a go
    was given that the walk has not given up on (_walk_when_idle), and ``lock`` makes the give and
    the give-up one step each."""

    def __init__(self):
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.asked = False

    def give(self) -> None:
        """Ask for the walk. Only a go given while none is pending wakes its thread: a person's
        backend gives one at each answered request on a kernel (dispatch._kick_tree_walk), and a
        wake at each would cut short the second look the walk waits for, so a page polling faster
        than _TREE_WALK_POLL_S would keep it from ever starting."""
        with self.lock:
            if not self.asked:
                self.asked = True
                self.wake.set()


def _fix_server_trees(srv, *never):
    """Fix the trees whose listings this serve keeps for its life (as
    kerneltools.workflow_pool.fix_server_trees): its tool code, site directories and scheduler
    bundle, as it resolves them now, with its data, work and people directories and ``never`` (a
    person's home) left out. On a thread of its own, so the boot does not wait for it; a helper start
    that comes first lists them in its batch, as before. The same thread then waits for the deploy
    walk's go and an idle serve, and lists the trees once (_walk_when_idle). Returns the go, a
    _TreeWalkGo, which the serve keeps as ``srv._server_trees_go``, or None."""
    owned = [srv.root_data_dir, srv.root_workdir, getattr(srv, "people_dir", None), *never]
    try:
        from kerneltools.workflow_pool import fix_server_trees, walk_server_trees
        go = _TreeWalkGo()

        def fix_then_walk():
            fix_server_trees([d for d in owned if d])
            try:
                _walk_when_idle(srv, go, walk_server_trees)
            except Exception:               # noqa: BLE001 - the first helper start lists them
                pass
        threading.Thread(target=fix_then_walk, daemon=True, name="kscope-server-trees").start()
        return go
    except Exception:                       # noqa: BLE001 - every listing then lives in its batch
        return None


def _walk_server_trees(go):
    """The deploy walk (kerneltools.workflow_pool.walk_server_trees): let the thread that
    named the serve's trees (_fix_server_trees, whose ``go`` this is; None: nothing was named and
    nothing is walked) list them once, so the first ktime finds their listings kept. It only gives
    the go, so neither the boot nor a request waits for a thread to start, and the walk runs once
    however often it is given. The shared serve gives it on the line before serve_forever, and a
    person's backend once the person acts, at each answered request on one of their kernels
    (dispatch._kick_tree_walk), so a sign-in that runs nothing pays nothing and a walk that gave up
    looks again. The walk then waits for
    the serve to be idle and stops as soon as a request comes or another walk begins
    (_walk_when_idle), so it never shares the interpreter with a person's request or batch for
    longer than one step of its walk: a directory, a RECORD, a site's ownership test, the
    environment's paths or the scheduler bundle. Its thread keeps the serve's priority: one starved at a lower
    one could hold the interpreter's lock from every request thread."""
    if go is not None:
        go.give()


def _serving(srv) -> bool:
    """Whether a dispatch runs in ``srv`` now, any transport's or the serve's own (drain.InFlight)."""
    counter = getattr(srv, "_dispatching", None)
    return counter is not None and counter.n > 0


def _walk_when_idle(srv, go, walk) -> None:
    """The deploy walk's thread once the trees are named: wait for a go, then for the serve to be
    idle, and list the trees with ``walk`` (workflow_pool.walk_server_trees), which stops as soon as
    a dispatch runs. Idle is: the catalog warm-up has made its first pass, the box is not busy
    (box_level.holds_optional: a busy box starts no work ahead of need), and no dispatch ran at two
    looks _TREE_WALK_POLL_S apart. A walk a request stopped looks again, up to _TREE_WALK_TRIES
    walks. One that looked for _TREE_WALK_QUIET_WAIT_S, or was stopped that often, gives up, says so
    in the shared serve's log (a person's backend keeps none), and waits for its next go, which
    looks afresh."""
    from .. import box_level
    until, began, quiet, tries = None, None, 0, 0
    while True:
        go.wake.clear()                     # before the reads below, so no go given after them is missed
        if go.asked:
            subjects = getattr(srv, "subjects", None)
            idle = (not (subjects is not None and subjects.catalog_loading())
                    and not box_level.holds_optional(box_level.current()) and not _serving(srv))
            quiet = quiet + 1 if idle else 0
            if quiet >= 2:
                if walk(stop=lambda: _serving(srv)) is not False:
                    return                  # listed, or it cannot be: done either way
                quiet, tries = 0, tries + 1
            if until is None:
                began = time.monotonic()
                until = began + _TREE_WALK_QUIET_WAIT_S
            if time.monotonic() >= until or tries >= _TREE_WALK_TRIES:
                print(f"[serve] the walk of the tool trees ahead of the first ktime gave up after "
                      f"{time.monotonic() - began:.0f} s and {tries} stopped walk(s): the catalog was still "
                      "loading, the machine stayed busy or requests kept coming; the first ktime lists "
                      "them", file=sys.stderr, flush=True)
                with go.lock:
                    go.asked = False            # the go it gave up on: it waits for the next
                until, began, quiet, tries = None, None, 0, 0
                continue
        go.wake.wait(_TREE_WALK_POLL_S if go.asked else None)


def _prewarm_sassdump(srv):
    """Start the shared dump lane's worker in the background, so the first SASS editor open
    after a restart meets a warm process (one ~0.2 GB process, retired by the idle reap).
    ``KSCOPE_SASSDUMP_PREWARM=0`` or ``KERNELSCOPE_NO_PREWARM=1`` skips it.  Returns the
    thread, or None when nothing was started."""
    load_server()
    if _sassdump_prewarm_off():
        return None

    def _go():
        try:
            if not textedit_caps().get("sass_textedit_available"):
                return
        except Exception:
            return
        # a serve that fell back to sm_89 for want of a catalog asks KernelBox for it first, so the zygote
        # this spawn starts warms the GPU's arch (server.arch_from_catalog)
        fix = getattr(srv, "arch_from_catalog", None)
        if callable(fix):
            fix(live=True)
        _spawn_sassdump_worker(srv)
    try:
        t = threading.Thread(target=_go, daemon=True, name="kscope-sassdump-prewarm")
        t.start()
        return t
    except Exception:
        return None


_INLINE_WARM_ONCE = forksafe.fresh(threading.Lock())
# how long the restart warm-up waits for the warm parent to be started and ready, and how often it
# asks (seconds)
_INLINE_WARM_PARENT_WAIT_S = 150.0
_INLINE_WARM_POLL_S = 0.5


def _prewarm_inline_sass(srv, names=None, actor: str = "unknown", from_loopback: bool = False):
    """Ready one kernel's lane for its first inline-SASS patch on a daemon thread, once the warm
    parent its worker forks from is up (kick_edit_warm with ``inline_sass``, whose op runs
    serve/inline_sass_warm.py:warm_in_scope). A first apply after a restart otherwise loads all of it
    itself: 4.5 s against 0.9 s for the second on the dev serve. With ``names`` None, at the serve's
    start, the kernel is the newest one built with __sass__ blocks that
    the picker shows, picked once the warm parent is up. A person's serve passes the kernels
    of a request of theirs instead, with its ``actor``, because an op in a person's workspace runs
    only as them (dispatch.py:_kick_dump_lane); a request on no such kernel leaves the warm-up for a
    later one. Once per serve, so one kernel at most, and never with the warm parent or the boot's
    dump-lane warm-up turned off, since a worker started without a warm parent loads the whole serve
    cold. At boot it also starts the @misc worker when a warm-up has room, so the first run's
    H5 metadata does not wait for a fresh interpreter. A person's lanes already fork from their
    warm parent, so a request starts no extra worker. Returns the thread, or None when nothing was
    started."""
    if srv.__dict__.get("_inline_warm_kicked") or not srv.allow_run:
        return None                           # first: a person's serve asks at each request until then
    from . import zygote as _zygote
    from .inline_sass_warm import latest_open, note, open_arch, prewarm_refusal

    def skipped(why, **facts):
        # each reason once per serve: a person's serve asks again at each request until one starts
        said = srv.__dict__.setdefault("_inline_warm_said", set())
        if why not in said:
            said.add(why)
            note("skipped", why=why, **facts)
        return None
    why = prewarm_refusal() or (None if _zygote.enabled() else "the warm parent is turned off") or (
        "the dump lane's warm-up is turned off" if _sassdump_prewarm_off() else None)
    if why is not None:
        return skipped(why)

    def shown(name):
        from .. import catalog_heads
        return catalog_heads.picker_row(srv.data_dir, name) is not None

    if names is not None:
        try:
            names = [n for n in names if open_arch(srv.workdir, n) and shown(n)]
        except Exception as e:                # noqa: BLE001 - advisory
            return skipped(f"the kernels could not be read: {type(e).__name__}")
        if not names:
            return skipped("no kernel of the request has a build with __sass__ blocks")
    with _INLINE_WARM_ONCE:
        if srv.__dict__.get("_inline_warm_kicked"):
            return None
        srv._inline_warm_kicked = True

    def _go():
        with contextlib.suppress(Exception):   # advisory: the patch loads it itself
            # forked from a warm parent the worker runs in 0.1 s; spawned before it is up, it would
            # load the whole serve first (zygote.py). It waits for the parent the dump lane's warm-up
            # starts, and never starts one itself, which would load it beside the first page. It asks
            # twice a second, not in wait_ready's 20 ms loop, because each wake-up takes the
            # interpreter lock from the boot serving its first page (30 ms slower at the median).
            until = time.monotonic() + _INLINE_WARM_PARENT_WAIT_S
            while True:
                z = _zygote.started(srv)
                if z is not None and z.wait_ready(0.0):
                    break
                if getattr(z, "state", None) == "failed":
                    note("skipped", why="the warm parent failed")
                    return
                if time.monotonic() >= until:
                    note("skipped", why="the warm parent was not up in "
                         f"{_INLINE_WARM_PARENT_WAIT_S:.0f} s" + ("" if z else " (none started)"))
                    return
                time.sleep(_INLINE_WARM_POLL_S)
            name = names[0] if names is not None else latest_open(srv.workdir, shown)
            if name is None:
                note("skipped", why="no kernel has a build with __sass__ blocks")
            else:
                srv.kick_edit_warm(name, actor=actor, from_loopback=from_loopback, inline_sass=True)
                if names is None:
                    _spawn_lane_worker(srv, _LANE_MISC, "misc lane", room=True)
    try:
        t = threading.Thread(target=_go, daemon=True, name="kscope-inline-sass-prewarm")
        t.start()
        return t
    except Exception:
        return None


def _prewarm_nvrtc(arch: Optional[str]) -> None:
    """Start the warm NVRTC compiler on a thread (nvrtc_path.prewarm), so a build that chose NVRTC
    never waits for its start. It runs as a subprocess, so the serve itself loads no CUDA library."""
    from .. import nvrtc_path

    def _go():
        why = nvrtc_path.prewarm(str(arch or "sm_100a"))
        print(f"[serve] NVRTC compiler {'not started: ' + why if why else 'warm'}")
    threading.Thread(target=_go, daemon=True, name="kscope-nvrtc-prewarm").start()


def _log_sched_to_stderr() -> None:
    """The scheduler's log lines (a native walk that runs in Python, say) go to the serve's stderr,
    its journal. Its loggers carry a NullHandler, so a serve without this would drop them."""
    import logging
    log = logging.getLogger("sass_sched")
    if logging.getLogger().handlers or any(getattr(h, "_kscope_serve", False) for h in log.handlers):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler._kscope_serve = True
    handler.setFormatter(logging.Formatter("[serve] %(message)s"))
    log.addHandler(handler)


def _drop_kbox_config_if_cpu_only() -> None:
    """A cpu-only serve holds no KernelBox address or token, so no child of it can find one:
    every KBOX_MCP_* setting leaves the environment and discovery is off. A bad KG_CPU_ONLY
    value is left for the startup check to refuse."""
    from rsi_core import serve_mode
    try:
        if not serve_mode.cpu_only():
            return
    except ValueError:
        return
    for name in [n for n in os.environ if n.startswith("KBOX_MCP_")]:
        del os.environ[name]
    os.environ["KBOX_MCP_DISCOVER"] = "0"


def tool_sandbox_choice(host: str, public: bool, raw: Optional[str]):
    """Whether a normal serve sandboxes every tool its ops start (toolbox.py), and why:
    ``(True or False, why)``, or ``(None, refusal)`` for a public serve told to turn it off.

    A serve is public when it binds beyond loopback or is told so (KSCOPE_PUBLIC, ``public``), and a
    public serve always sandboxes. A loopback serve that is not public leaves it off, so a kernel that
    includes a header from anywhere still builds, unless ``raw`` (KSCOPE_TOOL_SANDBOX) asks for it.
    ``off``, ``no`` or 0 turns it off, and any other value counts as on, so a typo fails closed. The
    serve writes the answer back as KSCOPE_TOOL_SANDBOX=1 or 0, the one value its op workers read
    (op_worker._enable_tool_sandbox)."""
    val = (raw or "").strip().lower()
    off = val in ("0", "off", "no")
    if host not in ("127.0.0.1", "::1", "localhost", "") or public:
        if off:
            return None, ("a public serve must sandbox the tools its ops start; unset KSCOPE_TOOL_SANDBOX "
                          "or set it to 1")
        return True, "this serve is public"
    if off:
        return False, f"KSCOPE_TOOL_SANDBOX={val} turns it off"
    if val in ("", "auto"):
        return False, ("this serve binds loopback and KSCOPE_PUBLIC is not 1, so it counts as private; "
                       "set KSCOPE_TOOL_SANDBOX=1 to turn it on")
    return True, "KSCOPE_TOOL_SANDBOX asks for it"


def default_acl_warnings(srv, on: bool) -> List[str]:
    """The start-up warnings on default ACLs that open a sandboxed tool's files to others. A default ACL is
    the operator's choice, so it is said, not refused. The work dir is read when this serve's tools are sandboxed
    (``on``), and the people dir always, because each person's serve, whose tools always are, makes its own work
    dir below it, which inherits that ACL. A folder that is both is read once."""
    from .. import toolbox
    dirs = ([srv.workdir] if on else []) + ([] if srv.people is None else [srv.people_dir])
    return [line for line in map(toolbox.default_acl_warning, dict.fromkeys(dirs)) if line]


def account_check_warning(srv) -> Optional[str]:
    """The start-up warning when the serve may not tell its own Unix account's programs from others' on this computer
    (principal.loopback_peer_is_ours), on a serve where that decides who a caller is (principal.loopback_names_someone,
    and neither public nor a person's own), or None. Off Linux, where the serve reads no socket's owner, every such
    caller counts as the serve's own account, unless its launcher made a launch key (rsi_core.launch_key), which
    every caller must then carry, so there is nothing to warn of. On Linux, a serve that runs as the overflow uid, or cannot read the
    socket table of its listener's family (tcp for an IPv4 listener, tcp6 for an IPv6 one), takes every one for
    another account's; a table that does not list the serve's own listening socket under its uid suggests it may;
    a listener on "::" or an IPv4-mapped address that can read only tcp6 takes a caller from an IPv4 socket, whose
    row is in tcp, for another account's; and an IPv4 listener that can read only tcp, on a computer that may give
    programs IPv6 sockets (opens_ipv6_sockets), takes a caller from an IPv6 socket that dials ::ffff:127.0.0.1,
    whose row is in tcp6, for another account's. A server that names no address of its own has no listening socket
    to look up, and gets no warning for it."""
    import ipaddress
    from .principal import (PROC_NET, READS_SOCKET_OWNERS, loopback_names_someone, overflow_uid, own_listener_listed,
                            socket_table_readable)
    if (getattr(srv, "public", False) or getattr(srv, "person", None) is not None
            or not loopback_names_someone()):
        return None
    keyed = bool(os.environ.get("KSCOPE_ACTOR_KEY"))
    if not READS_SOCKET_OWNERS:
        from rsi_core import launch_key
        if launch_key.configured() is not None:     # every caller must carry the launcher's key instead
            return None
        return ("[serve] WARNING: this serve reads which account owns a socket only on Linux and Android, so here it "
                "takes a program of any account on this computer that calls it on loopback with no token for "
                + ("KSCOPE_LOCAL_ACTOR" if keyed else "its owner")
                + ". uv run local.py starts it with a launch key that every caller must carry "
                  f"({launch_key.ENV}), which closes that")
    refused = ("no such caller is taken for KSCOPE_LOCAL_ACTOR" if keyed else
               "every such caller gets 401 not_this_account, the owner's own browser and agents included, unless it "
               "sends a token the serve lists in KSCOPE_ACTOR_TOKENS_JSON or asks for the KernelBox bundle or "
               "install script")
    if os.geteuid() == overflow_uid():
        return (f"[serve] WARNING: this serve runs as uid {os.geteuid()}, the overflow uid under which the socket "
                "table also lists every account its user namespace does not map, so it cannot confirm that any "
                f"caller on this computer runs as its own Unix account, and {refused}")
    address = getattr(srv, "server_address", None)
    try:
        listener = ipaddress.ip_address(address[0])
    except (TypeError, ValueError):             # no address of its own: as an IPv4 listener
        listener = ipaddress.ip_address("127.0.0.1")
    family = "tcp6" if listener.version == 6 else "tcp"
    # asked before any table is read: making an IPv6 socket can load the kernel's IPv6 module, which adds tcp6
    ipv6 = opens_ipv6_sockets()
    if not socket_table_readable(family):
        return (f"[serve] WARNING: this serve cannot read the socket table {PROC_NET}/{family}, so it cannot confirm "
                f"that any caller on this computer runs as its own Unix account, and {refused}")
    if address is not None and not own_listener_listed(*address[:2]):
        return (f"[serve] WARNING: the start-up check could not find this serve's own listening socket under its uid "
                f"in {PROC_NET}/{family}, so the serve may be unable to confirm that a caller on this computer runs as "
                "its own Unix account, and "
                + ("such callers may not be taken for KSCOPE_LOCAL_ACTOR" if keyed else
                   "such callers may get 401 not_this_account, the owner's own included, unless they send a token the "
                   "serve lists in KSCOPE_ACTOR_TOKENS_JSON"))
    if family == "tcp6" and (listener.is_unspecified or listener.ipv4_mapped) and not socket_table_readable("tcp"):
        return (f"[serve] WARNING: this serve cannot read the socket table {PROC_NET}/tcp, so it cannot confirm that a "
                "caller from an IPv4 socket, which reaches its listener on an IPv4-mapped address, runs as its own "
                f"Unix account, and {refused}")
    if family == "tcp" and ipv6 and not socket_table_readable("tcp6"):
        return (f"[serve] WARNING: this serve cannot read the socket table {PROC_NET}/tcp6, so it cannot confirm that "
                "a caller from an IPv6 socket, which reaches its IPv4 listener on an IPv4-mapped address such as "
                f"::ffff:127.0.0.1, runs as its own Unix account, and {refused}")
    return None


# the kernel's IPv6 settings, which exist only where the kernel has IPv6 (absent with ipv6.disable=1)
KERNEL_IPV6 = "/proc/sys/net/ipv6"


def opens_ipv6_sockets() -> bool:
    """Whether this computer may give a program an IPv6 socket. Only a kernel without IPv6 says no: the probe gets
    EAFNOSUPPORT and the kernel has no KERNEL_IPV6 folder either. There is then no tcp6 table and no caller from an
    IPv6 socket, so an IPv4 listener has nothing to warn about. A refusal of this process alone says nothing of other
    programs, which may still dial ::ffff:127.0.0.1, so it counts as yes: a permission it lacks, its descriptors used
    up, or EAFNOSUPPORT from a filter on this process only (systemd's RestrictAddressFamilies, a seccomp filter)
    while the kernel has IPv6."""
    try:
        socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close()
    except OSError as exc:
        return exc.errno != errno.EAFNOSUPPORT or os.path.isdir(KERNEL_IPV6)
    return True


def serve(args) -> int:
    """CLI entry (see cli.cmd_serve)."""
    from .server import removed_mode_refusal
    from .people import policy_refusal
    why = removed_mode_refusal() or policy_refusal(getattr(args, "retention", None) or "shared")
    if why:
        print(f"[serve] refused to start: {why}", file=sys.stderr, flush=True)
        return 2
    # the flag sets the env, so every child of the serve reads the same mode
    if getattr(args, "cpu_only", False):
        os.environ["KG_CPU_ONLY"] = "1"
    _drop_kbox_config_if_cpu_only()
    load_server()
    tune_gc()
    _log_sched_to_stderr()
    from . import sched_setting as _sched_setting
    try:
        # the global scheduling preset every op of this serve falls back on: a bad one refuses now
        _sched_setting.check_env()
    except ValueError as e:
        print(f"[serve] refused to start: {e}", file=sys.stderr, flush=True)
        return 2
    _arm_stack_dump("serve")
    # A bad mode, MCP or public value refuses here, before the tool sandbox is built.
    from rsi_core import serve_mode as _sm
    from .server import mcp_switch, public_switch
    try:
        _sm.check()
        mcp_switch()
        public_flag = public_switch()   # the one strict parser of KSCOPE_PUBLIC (server.py)
    except ValueError as e:
        print(f"[serve] refused to start: {e}", file=sys.stderr, flush=True)
        return 2
    if getattr(args, "preload_sass_reference", False) and (
            getattr(args, "retention", "shared") != "shared" or public_flag or args.host != "127.0.0.1"):
        print("[serve] refused to start: --preload-sass-reference needs a private shared workspace on loopback",
              file=sys.stderr, flush=True)
        return 2
    if getattr(args, "keep_warm_s", None) is not None and _sm.cpu_only():
        print("[serve] refused to start: --keep-warm-s needs a serve that keeps a GPU pool warm; a "
              "cpu-only serve keeps none", file=sys.stderr, flush=True)
        return 2
    from .. import toolbox
    on, why = tool_sandbox_choice(getattr(args, "host", "127.0.0.1"), public_flag,
                                  os.environ.get("KSCOPE_TOOL_SANDBOX"))
    if on is None:
        print(f"[serve] refused to start: {why}", file=sys.stderr, flush=True)
        return 2
    os.environ["KSCOPE_TOOL_SANDBOX"] = "1" if on else "0"  # the one value every op worker reads
    if not on:
        print(f"[serve] tool sandbox off: {why}. The compilers and tools an op starts read whatever this "
              "account can read", file=sys.stderr, flush=True)
    else:
        try:
            toolbox.build()                 # prove the launcher once here, so a bad host fails closed now
        except toolbox.ToolboxUnavailable as e:
            print(f"[serve] refused to start: the tool sandbox is unavailable on this host: {e}",
                  file=sys.stderr, flush=True)
            return 2
        print("[serve] tool sandbox on: every compiler and tool an op starts reads only the toolkit and "
              "its own kernel", file=sys.stderr, flush=True)
    # after the refusals of its settings above, so a refused setting leaves the limit as it was, and before
    # make_server starts any worker, warm parent or person's front, which inherit the raised limit
    from . import zygote as _zygote
    _zygote.raise_serve_open_files()
    try:
        srv = make_server(host=args.host, port=args.port, webui_dir=args.webui,
                          data_dir=args.data, workdir=args.workdir,
                          allow_run=args.allow_run, arch=args.arch, op_timeout=args.op_timeout,
                          gpu_type=getattr(args, "gpu_type", None),
                          nvcc_flags_policy=getattr(args, "nvcc_flags_policy", None),
                          watch_roots=(getattr(args, "watch_roots", None) or None),
                          keep_warm_s=getattr(args, "keep_warm_s", None),
                          retention=getattr(args, "retention", None) or "shared",
                          people_dir=getattr(args, "people", None),
                          preview_builds=getattr(args, "preview_builds", False),
                          share_links=getattr(args, "share_links", False))
    except ValueError as e:
        print(f"[serve] refused to start: {e}", file=sys.stderr, flush=True)
        return 2
    for line in default_acl_warnings(srv, on):
        print(line, file=sys.stderr, flush=True)
    warning = account_check_warning(srv)
    if warning:
        print(warning, file=sys.stderr, flush=True)
    if getattr(args, "keep_warm_s", None) is not None:
        from .. import keep_warm as _keep_warm
        _keep_warm.announce("[serve]", srv.gpu_type or _keep_warm.gpu_of(args), args.keep_warm_s)
    # A stop by PID (SIGTERM) leaves the way Ctrl-C does, from here on, the boot included, so
    # server_close retires the lane workers and their children instead of leaving them to init.
    # A SIGTERM interrupts until the shutdown starts, and then does nothing, so it never cuts
    # server_close short. The mark is set in the shutdown, not by the handler: a first interrupt
    # that something swallowed leaves the next SIGTERM still able to stop the serve.
    on_main = threading.current_thread() is threading.main_thread()
    closing = [False]

    def _on_sigterm(signum, frame):
        if not closing[0]:
            raise KeyboardInterrupt
    before = signal.getsignal(signal.SIGTERM) if on_main else None
    try:
        if on_main:
            signal.signal(signal.SIGTERM, _on_sigterm)
        _serve_until_stopped(srv, args)
    except KeyboardInterrupt:
        pass
    finally:
        closing[0] = True                  # first, before any call can run the handler
        try:
            srv.server_close()
        finally:
            if on_main:
                signal.signal(signal.SIGTERM, before if before is not None else signal.SIG_DFL)
    return 0


def _unknown_code() -> Optional[list]:
    """None when this process knows its code identity (code_identity.known), or when the check itself failed, which
    never stops the boot. Otherwise the modules identity.unknown_modules() names, which may be none: the check stops
    at the first module whose code it finds unknown, and never keeps its verdict on an import still running on
    another thread, whose module is unknown for that moment only."""
    try:
        from rsi_core import identity
        from .. import code_identity
        return None if code_identity.known() else identity.unknown_modules()
    except Exception:                       # noqa: BLE001 - a warning never stops the boot
        return None


def _warn_if_code_unknown(rechecks_s=(1.0, 5.0, 30.0), sleep=time.sleep) -> Optional[threading.Thread]:
    """Say when this serve cannot know its code identity, naming the first module whose code it found unknown. The
    caches keyed by that identity then keep nothing, so their reads redo their work, and the only other sign is a
    slow page: a live serve ran so for most of a day, because a venv's bytecode no longer matched its source after
    the venv's interpreter changed. A worker's own code is not judged here.

    The first check runs on the boot's thread, so a named module is said before the serve answers. An unknown that
    names no module is checked again on one thread of its own after each wait in ``rechecks_s``, because
    make_server's threads import lazily, and an import they still run hides every module after
    it. A module named then is said; a check that finds the code known ends it quietly; an unknown that still
    names none after the last is said with what it can tell of the cause. Returns that thread, if one started."""
    named = _unknown_code()
    if named is None:
        return None
    if named or not rechecks_s:
        _say_code_unknown(named)
        return None

    def again():
        for wait in rechecks_s:
            sleep(wait)
            found = _unknown_code()
            if found is None:
                return
            if found:
                break
        _say_code_unknown(found)
    try:
        thread = threading.Thread(target=again, name="code-identity-recheck", daemon=True)
        thread.start()
    except RuntimeError:                    # no thread to spare: a warning never stops the boot
        return None
    return thread


def _say_code_unknown(named) -> None:
    """Print _warn_if_code_unknown's warning for the unknown modules ``named``, which may be none."""
    try:
        from rsi_core import identity
        if named:
            found = "; ".join(name if path is None else f"{name} ({path})" for name, path in named)
            why = (f"The check stopped at the first module whose code it found unknown: {found}. A module whose "
                   f"bytecode no longer matches its source needs that bytecode compiled again ({sys.executable} -m "
                   f"py_compile <its file>) and a restart, and one edited after the start needs only the restart. "
                   f"Another module may then be named the same way.")
        elif identity.process_start_ns() is None:
            why = "No module is to blame: this process's start time could not be read."
        else:
            why = ("No module was named at any check, so either this process's interpreter could not be read, or an "
                   "import or a file was still changing at each check (rsi_core.identity.code).")
        print(f"[serve] WARNING: this serve cannot know its code identity, so the caches keyed by it keep nothing "
              f"and their reads redo their work. {why}", file=sys.stderr, flush=True)
    except Exception:                       # noqa: BLE001 - a stderr closed by a stop, say: a warning never fails
        pass


def _serve_until_stopped(srv, args) -> None:
    """The boot after make_server, then serve_forever."""
    host, port = srv.server_address[:2]
    if getattr(args, "preload_sass_reference", False):
        # Older preview recorders ask to pay the first request's build cost at startup.
        from .handler_api import inline_sass_reference_json
        inline_sass_reference_json(srv)
    if not srv.allow_run:
        mode = "run disabled (--no-allow-run)"
    elif getattr(srv, "cpu_only", False):
        mode = "CPU ONLY — /api/recompile runs nvcc on posted source; nothing runs on a GPU"
    else:
        _bname = _mcp.current_boundary_name()
        mode = ("RUN ENABLED — /api/recompile runs nvcc on posted source; /api/trace EXECUTES posted "
                "code on a GPU through the KernelBox MCP boundary" + (f" {_bname!r}" if _bname else ""))
    print(f"[serve] http://{host}:{port}/  webui={srv.webui_dir}")
    print(f"[serve] data={srv.root_data_dir}  workdir={srv.root_workdir}")
    if getattr(srv, "people", None) is not None:
        print(f"[serve] retention personal: each person's workspace is under {srv.people_dir}")
        srv.people.bake_soon()      # the starting kernels, built once before the first new person comes
    print(f"[serve] {mode}")
    if srv.watch.enabled:
        print(f"[serve] file watch ON under {srv.watch.roots}")
    if not os.path.isfile(os.path.join(srv.webui_dir, "index.html")):
        print(f"[serve] WARNING: {srv.webui_dir} has no index.html — the state defaults "
              "(--webui/--data/--workdir) are anchored at the kernelscope package, so an "
              "explicit relative --webui pointing elsewhere is the usual cause; pass a correct "
              "--webui",
              file=sys.stderr, flush=True)
    # a --port 0 serve names its port only here: a supervisor reading a pipe must see it now
    sys.stdout.flush()
    _warn_if_code_unknown()                # after the port line: a cold code identity takes up to a second
    srv.start_capability_probes()          # the first /api/status answers at once
    # a serve that runs nothing, or a cpu-only one (it still compiles, so allow_run stays on),
    # can capture nothing, so a marks read starts no ktime worker
    from . import ktime_marks
    ktime_marks.PREWARM_ALLOWED = bool(srv.allow_run) and not getattr(srv, "cpu_only", False)
    go = None
    if srv.allow_run:
        _prewarm_nvrtc(getattr(args, "arch", None))
        go = srv._server_trees_go = _fix_server_trees(srv)
        _prewarm_sassdump(srv)
        _prewarm_inline_sass(srv)
    srv.subjects.start_catalog_warm()  # the catalog reads say "loading" until it is done
    if not distribution.SOURCE_DISTRIBUTION:
        # Personal installs warm one model on opening its first listing.
        from .pipe_ops import start_prewarm_pipes
        start_prewarm_pipes()
    # every boot step is started; the walk waits for an idle serve (_walk_when_idle)
    _walk_server_trees(go)
    srv.serve_forever()
