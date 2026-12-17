"""Fixed-root person backend bootstrap, before any person file is opened."""
from __future__ import annotations

import contextlib
import ctypes
import json
import os
import socket
import tempfile
import threading


_ENVIRONMENT_SPAN = None


class Person:
    """A person's backend serve's own state, held as ``LiveServer.person`` (None on every other
    serve). :func:`_bootstrap` fills it from the front's start config before the first request."""

    def __init__(self, guest: str):
        self.guest, self.boot_key, self.policy, self.activity, self.read_roots = guest, "", None, {}, ()
        self.front = None           # the front's word on its queue, for /api/status (people.FRONT_HEADER)
        self.paths = None           # the only paths this serve answers, or None for all: the guest serve's (guests.PATHS)
        self.import_memory = (None, 0)  # (memory cap, size before the read jail) for import_binary, from _bootstrap

    def admit(self, actor: str, headers, usage):
        """None for this person's request over the front's hop (people.person_actor names a principal
        only beside the boot key), else its ``(status, payload)`` refusal. The front, never a body,
        sets the policy and activity, and the newest hop's stand."""
        from .people import ACTIVITY_HEADER, FRONT_HEADER, POLICY_HEADER, guest_id
        from .principal import person_of
        if guest_id(person_of(actor)) != self.guest:
            return 403, {"ok": False, "stage": "request", "code": "personal_backend_identity",
                         "error": "this backend serves only its authenticated person"}
        try:
            policy = json.loads(headers[POLICY_HEADER])
            activity = json.loads(headers[ACTIVITY_HEADER])
            with usage.state.mu:
                if activity["last_activity"] >= self.activity.get("last_activity", 0):
                    changed = policy != self.policy
                    self.policy, self.activity = policy, activity
                    usage.state.kernel = activity.get("kernel")
                    if changed:
                        usage.policy_changed()
        except (KeyError, ValueError, TypeError):
            return 400, {"ok": False, "code": "personal_front_headers",
                         "error": "the backend admission headers are invalid"}
        try:
            front = json.loads(headers.get(FRONT_HEADER) or "null")
        except ValueError:
            front = None
        self.front = front if isinstance(front, dict) else None
        return None


# Design section 4: the front's stop for room waits for a finished run's reply until it is collected or this long
# after the run finished (stop_would_lose).
UNCOLLECTED_KEEP_S = 15 * 60


def stopper(srv):
    """The serve's own stop, on its front's closed control channel, a SIGTERM or its warm parent's failure: in a
    thread, it waits for a workspace upkeep under way (server.py:upkeep_for_front) to end, for _UPKEEP_STOP_S at
    most, and then shuts the serve down, so no exit of the serve's cuts a pass of up to that long partway. A longer
    one is cut, but each of its removals is made whole or not at all (items.remove). A front that gave up on
    its upkeep ask closes the channel (people_backends.py:_ask), and an owner's hold waits for this
    (people_store.py:hold). A removal or expiry of the workspace waits for none of it."""
    def stop(*_args):
        def end():
            srv.upkeep_wait(srv._UPKEEP_STOP_S)
            srv.shutdown()
        threading.Thread(target=end, daemon=True).start()
    return stop


def stop_would_lose(srv) -> int:
    """What a stop of this serve would lose, which the front's idle stops and its memory relief wait for (its
    "running" control answer): each run until its reply is collected, for UNCOLLECTED_KEEP_S at most after it
    finished, each phased build its page has not collected (upgrade_lost), each worker's background work past its
    op's reply, and a workspace upkeep under way (server.py:upkeep_for_front), so none cuts its deletions. Asking
    the workers may fail, and then one counts as owed, because the control thread that answers stops its serve on
    any error it does not expect."""
    from . import run_pending
    try:
        owed = srv.background_owed()
    except Exception:
        owed = 1
    return run_pending.REGISTRY.held(UNCOLLECTED_KEEP_S) + srv.parked_builds() + owed + int(srv.upkeep_running())


def take_level(srv, level) -> None:
    """The front's note of how busy the box is: kept for this serve's next ops' configs, and written to the
    level file in its work dir, which a heavy build waiting in a worker reads (box_level.wait_while_very_busy).
    Nothing is sent to a worker: a worker's control channel is the one a cancel uses, and nothing may block it."""
    from .. import box_level
    box_level.set_current(level)
    box_level.write_level(srv.workdir, box_level.current())


def take_pressure(srv, pressed) -> None:
    """The front's note of whether the people's memory is pressed (over their mark, or an action waits short of
    memory): while it is, this serve keeps an idle warm worker only worker_pool._PRESSED_KEEP_S, and when it begins
    the maintenance loop sweeps them at once, on its own thread, never this control one. A box very busy on CPU
    alone keeps them."""
    was, srv.memory_pressed = srv.memory_pressed, pressed is True
    if srv.memory_pressed and not was:
        srv._last_reap = float("-inf")
        wake = getattr(srv, "_maintenance_wake", None)
        if wake is not None:
            wake.set()


def _install_starting(srv) -> None:
    """A new person's starting install, on a thread of its own (_bootstrap): the import of the front's bake of the
    starting set (serve/starting_bake.py), which builds nothing. A bake the front is still making is waited for,
    and the page says so (app_nav.js:awaitStartingKernel); the front's note ("starting") names it when it stands.
    A partial offer (the start kernel's own bake) is taken at once, so the page opens the start kernel, and the
    install then waits for the note of the whole set, which it takes too. A whole set's offer is taken in two steps,
    the start kernel's kernels (the offer's first) and then the rest, for the same reason."""
    from rsi_core import mcp
    from .. import starting_kernels
    from . import starting_bake
    try:
        def workers():                          # the op workers this install's thread has started (worker_lifecycle.py)
            return dict(getattr(srv, "_worker_start_counts", None) or {}).get("starting_import", 0)
        # counted on this thread alone, as the page opens the start kernel while the rest is laid, and the workers that
        # starts are not the import's
        srv._starting_import_thread = threading.current_thread()
        # a start kernel an earlier start of this serve took counts as laid, for the page's words
        laid = bool((starting_kernels.read_record(srv.data_dir) or {}).get("done"))
        calls, started, taken, ahead_ms = [], 0, None, 0
        while True:
            if not srv.starting_ready.is_set():
                srv.starting_queued = not laid              # the page's words: nothing of the bake is in yet
                srv.starting_ready.wait()
            srv.starting_queued = False
            # cleared before the offer is read, so a note that comes after the read sets it again
            srv.starting_ready.clear()
            offer = srv.starting_offer
            if offer is taken:
                continue
            taken = offer
            partial = isinstance(offer, dict) and offer.get("partial") is True
            before = workers()
            try:
                with mcp.observing_calls(lambda tool, *_: calls.append(tool)):
                    # the start kernel first, from the whole set's pack, so the page opens it before the other kernels
                    # are in; a start kernel this store took before (its first bake's take) is not taken again
                    first = offer.get("first") if isinstance(offer, dict) and offer.get("pack") and not partial else None
                    had = set((starting_kernels.read_record(srv.data_dir) or {}).get("done") or ())
                    if first and not set(first) <= had:
                        try:
                            ahead = starting_bake.take(srv.data_dir, srv.workdir, offer, only=first,
                                                       flags_policy=getattr(srv, "nvcc_flags_policy", None))
                            laid = laid or bool(ahead["installed"] or ahead["kept"])
                            ahead_ms = ahead["ms"]
                        except Exception:        # noqa: BLE001 - the take of the whole set lays what this one did not
                            pass
                    rep = starting_bake.take(srv.data_dir, srv.workdir, offer,
                                             flags_policy=getattr(srv, "nvcc_flags_policy", None))
                laid = laid or bool(rep["installed"] or rep["kept"])
            except Exception:                    # noqa: BLE001 - the whole set's take lays what this one did not
                if not partial:
                    raise
            finally:
                started += workers() - before
            if not partial:
                break
        # what the imports cost beyond this store's own files, for the release check to hold at none: the op
        # workers this serve started during them and the KernelBox calls they made
        rec = starting_kernels.read_record(srv.data_dir) or {}
        if isinstance(rec.get("bake"), dict):
            # the import's time is both takes of the whole set's offer, where it took the start kernel first
            starting_kernels.write_record(srv.data_dir, dict(rec, bake=dict(
                rec["bake"], ms=(rec["bake"].get("ms") or 0) + ahead_ms, workers_started=started,
                kbox_calls=sorted(calls))))
        srv.starting_failed = {str(n): str(why)[:500] for n, why in rep["failed"].items()}
    except Exception as e:                       # noqa: BLE001 - said on the page, never fatal
        srv.starting_failed = {"(all)": f"{type(e).__name__}: {e}"[:500]}
    finally:
        srv.starting_pending = srv.starting_queued = False


def _environment_span():
    """Keep the inherited environment's address range before read confinement.

    A fork inherits these mappings, while its parent's Landlock rule for proc
    metadata cannot grant access to the new child's /proc/self/stat.
    """
    global _ENVIRONMENT_SPAN
    if _ENVIRONMENT_SPAN is None:
        with open('/proc/self/stat', 'rb') as stream:
            _ENVIRONMENT_SPAN = tuple(int(value) for value in
                                     stream.read().rsplit(b')', 1)[1].split()[47:49])
    return _ENVIRONMENT_SPAN


def public_reads(excluded):
    """The public dependency read roots (tool_roots.py), less the stores inside a release tree.

    Landlock grants cannot exclude a child of a granted directory. Split only ancestors of an
    excluded root into their siblings; this visits the boundary, never the excluded store. A root
    given through a link (/lib on a merged /usr) is kept in that spelling too, beside its real path,
    so that toolbox.visible_path may resolve a path spelled through it.

    A root that is the filesystem root is refused by name (personal_read_root), and so are a
    scheduler folder (SASS_SCHED_DATA) and a shipped library tree that is the home directory, a
    folder above it, or a secret (tool_roots.safe_root): every person's serve would read it whole,
    so the front's start refuses instead.
    """
    from . import tool_roots
    from .. import libraries
    from rsi_core import paths
    blocked = [os.path.realpath(p) for p in excluded]

    def checked(path, what):
        real = os.path.realpath(path)
        if not tool_roots.safe_root(real):
            raise ValueError(f"personal_read_root: {what} resolves to {real}, which is the filesystem root, the "
                             "home directory or a folder above it, or a secret, so no person's serve may read it")
        return path
    # No KernelBox file: a person's GPU work goes to the people's KernelBox with the person's own
    # credential, which zygote.person_kernelbox puts in KBOX_MCP_TOKEN, with discovery off, so it reads none.
    # Each whole tree of a shipped header library, which every compile searches and the tool
    # sandbox inside this jail grants too (tool_roots.tool_read_roots); never the directory above.
    roots = [*tool_roots.PUBLIC_READ_PATHS, *tool_roots.default_ro_binds(),
             checked(paths.sched_data_dir(), "SASS_SCHED_DATA, the scheduler data,"),
             *(checked(tree, f"the shipped library {name}") for name, tree in libraries.roots())]
    # The release's header precompile set, which a person's parses read where their view keeps it
    # read-only (clang_setup._release_set). This front's environment names it, and like a toolkit
    # root it is never the home directory, above it, or a secret.
    release_pch = os.environ.get("LINEINFO_SPLIT_RELEASE_PCH", "")
    if os.path.isabs(release_pch) and tool_roots.safe_root(os.path.realpath(release_pch)):
        roots.append(release_pch)
    result = set()

    def add(path):
        real = os.path.realpath(path)
        if real == os.path.sep:
            raise ValueError("personal_read_root: a public dependency cannot be the filesystem root")
        if not os.path.exists(real) or any(real == b or real.startswith(b + os.sep) for b in blocked):
            return
        if any(b.startswith(real + os.sep) for b in blocked):
            for name in os.listdir(real):
                add(os.path.join(real, name))
        else:
            result.add(real)
            spelled = os.path.normpath(os.path.abspath(path))
            # normpath removes ".." by text, so the spelling is kept only where it leads to the
            # directory that was checked
            if spelled != real and os.path.realpath(spelled) == real:
                result.add(spelled)
    for path in roots:
        add(path)
    return sorted(result)


def kernelbox_reach():
    """The TCP ports a KernelBox call from this host connects to, sorted: the only ones a person's
    serve may connect to (:func:`confine_reach`). For each boundary URL (KBOX_MCP_URL's, the
    people's KernelBox's in KSCOPE_PERSONAL_KBOX_URL, the config directory's and the registry's),
    it is the URL's own port, or its proxy's when the proxy variables send it through one
    (rsi_core.mcp.connect_target). A person's serve runs it after zygote.person_kernelbox has made
    the people's KernelBox its KBOX_MCP_URL, so its GPU work there (127.0.0.1:8802 on a self-host
    whose supervisor runs it) is allowed. Landlock names a port, not a host, so a boundary on 443
    lets a person's serve reach any host's 443, but no loopback port of the front or of another
    person's serve. A proxy on loopback could relay a CONNECT to any of those, so it is refused by
    name (ValueError), and the front does not start (people.People). A person's serve reads all
    this when it starts, so a registry the owner fixes or extends counts from the next start of
    each serve on. A person's serve opens no UDP socket (:func:`syscall_filter`), so where a host it
    connects to is a name, the list holds DNS_PORT too, the box's resolver's, which glibc then asks
    over TCP (RES_OPTIONS=use-vc, zygote.person_environment)."""
    from rsi_core import mcp
    chosen = os.environ.get("KBOX_MCP_URL", "")
    # Discovery names the owner's config-directory KernelBox. It counts only where a call could use
    # it: discovery is on, and no KBOX_MCP_URL (a person's serve has the people's) chooses for it.
    chooses = bool(chosen.strip()) and not mcp.url_pending(chosen.strip())
    found = "" if chooses or not mcp.discovery_enabled() else (mcp.discover().get("url") or "")
    urls = [chosen, os.environ.get("KSCOPE_PERSONAL_KBOX_URL", ""), found]
    try:
        urls += [spec.get("url") or "" for spec in mcp.load_boundaries()[0].values()]
    except mcp.KboxMcpError:
        pass  # A malformed registry names nothing, and the owner's own calls report it.
    ports = set()
    for url in urls:
        target = mcp.connect_target(str(url))
        if target is None:
            continue  # not a URL, so no call connects there
        host, port, via_proxy = target
        if via_proxy and _is_this_host(host):
            raise ValueError(f"personal_loopback_proxy: a KernelBox boundary goes through the proxy "
                             f"on {host}:{port}, a loopback port from which a person's serve could "
                             f"reach the front; name the boundary's host in NO_PROXY, or use a proxy "
                             f"that is not on loopback")
        ports.add(port)
        if _looked_up(host):
            ports.add(DNS_PORT)
    return sorted(ports)


#: The box's resolver's port, which a person's serve may connect to when a KernelBox host it calls
#: is a name (kernelbox_reach): it opens no UDP socket, so glibc asks over TCP.
DNS_PORT = 53


def _looked_up(host):
    """Whether a connect to ``host`` asks the box's resolver first: a name other than localhost. An
    IP literal, in brackets or not, with a zone or not, needs no lookup."""
    import ipaddress
    bare = host.strip("[]").split("%")[0]
    try:
        ipaddress.ip_address(bare)
    except ValueError:
        return bare.lower() != "localhost"
    return False


def _is_this_host(host):
    """Whether ``host`` names this machine, in any spelling (127.1, 2130706433, 0x7f000001,
    ip6-localhost, this host's own name): some address it resolves to is loopback, unspecified,
    or one of this host's own, which a socket can bind. A name that does not resolve is no
    proxy any call could reach."""
    import ipaddress
    import socket
    try:
        found = socket.getaddrinfo(host.strip("[]"), None, type=socket.SOCK_DGRAM)
    except (OSError, UnicodeError):
        return False
    for family, _type, _proto, _name, address in found:
        ip = ipaddress.ip_address(address[0].split("%")[0])
        if ip.is_loopback or ip.is_unspecified:
            return True
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.bind((address[0], 0, *address[2:]))
            return True                      # only an address of this host's own binds
        except OSError:
            pass
    return False


#: What a person's serve must not hold: the door's actor signing key and the owner's agents'
#: bearer tokens, which the front door accepts from any client, and the addresses of the
#: owner's session bus and SSH and GPG agents, which are UNIX path sockets that Landlock does not
#: govern. The serve trusts the actor its front names under its boot key instead
#: (people.person_actor), and its own person's agents, each with only its owner, which its start
#: config names (people.person_agents, :func:`confine_person`). The agents'
#: addresses stay on the list because ssh-agent listens in a directory of a random name under
#: /tmp, which the serve's read layer does not let it list, so without SSH_AUTH_SOCK it cannot
#: find that socket. A socket at a well-known path under XDG_RUNTIME_DIR, such as the bus or
#: gpg-agent's, stays reachable, and dropping its variable only keeps children from being
#: pointed at it. Of KernelBox the serve holds only its own person's credential, never the persons'
#: token (private_remote.person_kbox).
FRONT_SECRETS = ("KSCOPE_ACTOR_KEY", "KSCOPE_ACTOR_TOKENS_JSON", "DBUS_SESSION_BUS_ADDRESS",
                 "SSH_AUTH_SOCK", "GPG_AGENT_INFO")


def scrub_environment(names) -> None:
    """Drop ``names`` from this process's environment, including the start-up copy that
    /proc/self/environ shows, which a fork keeps from the process it came from and which
    os.environ.pop leaves in place. Refuses by name when one stays."""
    wanted = {name.encode() for name in names}
    for name in names:
        os.environ.pop(name, None)
    start, end = _environment_span()
    at = start
    for entry in ctypes.string_at(start, end - start).split(b"\0"):
        if entry.partition(b"=")[0] in wanted:
            ctypes.memset(at, 0, len(entry))
        at += len(entry) + 1
    kept = wanted & {entry.partition(b"=")[0] for entry in ctypes.string_at(start, end - start).split(b"\0")}
    if kept:
        raise RuntimeError("personal_credentials_kept: /proc/self/environ still names "
                           + ", ".join(sorted(k.decode("latin-1") for k in kept)))


def without_kernelbox() -> None:
    """A role that never sends GPU work through a KernelBox of the server's drops every name that
    finds one: KernelBox's variables (rsi_core.live_optin.BOUNDARY_VARS), the serve's own
    (zygote._ROOT_KBOX_NAMES), the people's (zygote._PEOPLE_NAMES), and KernelBox's config discovery,
    so it holds no KernelBox token in its environment."""
    from rsi_core.live_optin import BOUNDARY_VARS
    from .zygote import _PEOPLE_NAMES, _ROOT_KBOX_NAMES
    scrub_environment(tuple(dict.fromkeys((*BOUNDARY_VARS, *_ROOT_KBOX_NAMES, *_PEOPLE_NAMES))))
    os.environ["KBOX_MCP_DISCOVER"] = "0"


def pin_nvdisasm_slots():
    """Fix this serve's nvdisasm slot count, at the box's, before it joins its own cgroup, while /proc/meminfo is
    still readable. The read jail hides it, and the fallback of 2 slots has no interactive reservation, so a
    person's decodes queued behind every batch decode on the box (11 to 60 s of slot wait under load, against
    1 s of decoding). The person's memory cap would shrink it too, since slots() counts half of a cgroup's
    limit: a cap under 24 GiB gave 2 slots and one under 32 GiB gave 3, and with fewer than 4 the version
    snapshot's passes then no longer ran beside the oracle gate (edit.snapshot_warms, which now needs 2), so
    each apply of new bytes ran both after it (a fresh person's apply took 1.8 s against 0.75 s with the box's
    count)."""
    from rsi_core import nvdisasm
    os.environ.setdefault("NVDISASM_SLOTS", str(nvdisasm.slots()))
    return nvdisasm.slots()


def tell_memory_bound(memory_max) -> None:
    """Name this serve's memory bound in ``RSI_MEMORY_MAX`` before its read jail hides /sys/fs/cgroup:
    the smaller of the cap the front placed it under (person_cgroups.py) and the container's hard limit,
    whichever are set. rsi_core.proc counts it, so worker budgets and pool slots size by it rather than
    by the host's RAM, also where person cgroups are off and the front names no cap. Only the
    hard limit: proc applies RSI_MEMORY_MAX to address-space caps too, which memory.high or a request
    must not shrink."""
    from rsi_core import proc
    bounds = [b for b in (memory_max, proc.cgroup_memory_limit(soft=False)) if b and b > 0]
    if bounds:
        os.environ["RSI_MEMORY_MAX"] = str(min(bounds))


def confine_reads(roots, home):
    """Read only public dependencies, this person's files and this process's proc metadata."""
    from .. import landlock, toolbox
    from rsi_core import pidreclaim
    # every step runs inside the try, so the slot files' descriptors are closed however it ends
    try:
        # the jail grants this process's own /proc entry, not its forks', so the scratch reclaim's view of /proc
        # is read now, and the workers it forks inherit it
        pidreclaim.keep_proc_view()
        reads = landlock.EXECUTE | landlock.READ_FILE | landlock.READ_DIR
        # REFER is implicitly denied by every stacked ruleset, even a read-only layer.
        # Explicitly retain ordinary atomic renames only under the already-owned home.
        owned = os.path.realpath(home)
        grants = [(path, reads | (landlock.REFER if os.path.realpath(path) == owned else 0))
                  for path in [*roots, home, *toolbox.DEV_WRITE, "/proc/self", "/proc/thread-self"]]
        # Listing process IDs does not grant their bodies, descriptors' targets or memory. Since
        # Landlock does not mediate a listing's names or a stat, it does show, for every process of
        # this uid (the owner's serve too), its start time, its entry names, its thread ids and its
        # descriptors' numbers and open modes; only a pid
        # namespace or a uid per person would hide them.
        # the slot files are granted from the descriptors confine_workspace made them with, so a link the person
        # swaps in at their slot directory meanwhile cannot point these grants at anyone else's files
        try:
            granted = landlock.restrict(reads | landlock.REFER, [*grants, ("/proc", landlock.READ_DIR)],
                                        held=toolbox.admission_descriptors())
        except OSError as exc:
            raise toolbox.ToolboxUnavailable("personal read confinement failed: " + exc.strerror) from None
    finally:
        toolbox.close_admission()
    toolbox.note_read_layer([path for path in granted if path != "/proc"])


_RELAY_END: list = []                  # a page worker's relay socket, for the process's life


def confine_worker(data_dir, *, memo_root=None, reads=None, dump=False, relay=None) -> None:
    """Confine an op worker before its first op (op_worker.py:_worker_main names the arguments)."""
    from rsi_core import mcp, serve_mode
    if memo_root:
        if not data_dir:
            raise RuntimeError('personal worker has no data directory')
        serve_mode.private_backend()
        os.environ.update(environment(memo_root))
        # A worker may serve several kernels, so even a namespace-wide log could retain a
        # deleted kernel's compiler diagnostics. Errors still return through the operation
        # reply and its owned calllog; discard the background console copy.
        fd = os.open(os.devnull, os.O_WRONLY | os.O_CLOEXEC)
        try:
            os.dup2(fd, 1)
            os.dup2(fd, 2)
        finally:
            os.close(fd)
    if relay is not None or (reads is not None and dump):
        # A page worker of any serve holds no KernelBox name, so the relay is the only KernelBox it
        # knows of. Only a person's backend also confines its reads: a root serve's page worker runs
        # only its admins' ops, and its other workers hold the server's token anyway.
        without_kernelbox()
    if reads is not None and (dump or relay is not None):
        confine_reads(reads, os.path.dirname(data_dir))
    if relay is not None:
        # before any thread of this process can make a call; held for the process's life, because
        # closing the object would close the descriptor
        _RELAY_END.append(relay)
        os.environ[mcp.RELAY_FD_ENV] = f"{relay.fileno()}:{os.getpid()}"


def environment(workdir):
    """All fallback source caches and temporary files count toward ordinary workspace usage. The
    warm NVRTC compiler's lock and ready line live in the work dir too, reached through a short
    link (nvrtc_compile.private_link, made before confinement), so a person's build takes NVRTC
    exactly when a shared serve's would, and the jail can read and write nothing new. The compiler
    itself answers on a channel this serve inherits, not a socket there (_start_nvrtc)."""
    from kerneltools.nvrtc_compile import SOCKET_DIR_ENV, link_path
    cache, tmp = os.path.join(workdir, ".cache"), os.path.join(workdir, ".worker-tmp")
    return {"XDG_CACHE_HOME": cache, "TMPDIR": tmp,
            "NVDISASM_CACHE_DB": os.path.join(cache, "nvdisasm.sqlite"),
            SOCKET_DIR_ENV: link_path(_nvrtc_dir(workdir))}


def _nvrtc_dir(workdir):
    return os.path.join(workdir, ".nvrtc")


def _own_nvrtc_dir(workdir) -> None:
    """Make this person's NVRTC directory a plain folder of this user, mode 0700, by descriptor: ``work`` and its
    ``.nvrtc`` are opened without following a link, because before its jail the serve acts as the studio's user, and
    the person's code may have put a link at either name. Raises OSError for anything else there."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    work = os.open(workdir, flags)
    try:
        with contextlib.suppress(FileExistsError):
            os.mkdir(".nvrtc", 0o700, dir_fd=work)
        own = os.open(".nvrtc", flags, dir_fd=work)
    finally:
        os.close(work)
    try:
        if os.fstat(own).st_uid != os.getuid():
            raise PermissionError(f"{_nvrtc_dir(workdir)} is not this user's folder")
        os.fchmod(own, 0o700)
    finally:
        os.close(own)


def _link_nvrtc(config) -> bool:
    """This person's short link to its NVRTC directory, in the user's runtime directory
    (nvrtc_compile.private_link) -> whether it is there. It is made before the serve enters its
    view of the filesystem, where that directory is read-only like everything outside the home, and
    so before every layer: the directory is first made or checked by descriptor (_own_nvrtc_dir), so
    the link's making never follows one of the person's own."""
    from kerneltools.nvrtc_compile import private_link
    from .. import nvrtc_path
    if nvrtc_path.unavailable_reason() is not None:
        return False
    try:
        _own_nvrtc_dir(config["workdir"])
        private_link(_nvrtc_dir(config["workdir"]))
        return True
    except OSError:
        return False


def _start_nvrtc(config, linked: bool):
    """Before the file layers: this person's warm NVRTC server (nvrtc_compile.start_ahead), behind
    the link _link_nvrtc made, started outside the read jail as a shared serve's is, so it
    can name its code and library for the build memo. Each compile in it still reads no file. The
    system call filter is already in place, so neither the server nor its clients could make a Unix
    socket, and the server answers on a socket pair channel that this serve and every process it
    forks later hold. -> the function that waits for it to be ready, or None when NVRTC is off here
    or the link cannot be made, and then builds use nvcc."""
    from kerneltools.nvrtc_compile import start_ahead
    if not linked:
        return None
    try:
        return start_ahead((str(config.get("arch") or "sm_100a"),))
    except OSError:
        return None


def settings_snapshot(server):
    """Server policy only; root retention overrides, source maps and the owner's own choice of
    the person-kept settings (handler_api.PERSONAL_KEYS) never cross to a person. The workspace
    rules (retention.rules) cross whole: a person's serve runs them on its own workspace with the
    ``personal`` class's days (serve/space_rules.py). So does the root's version-retention ``mode``, as the
    root runs it (its stored mode, else the default, and preview when its setting cannot be read): a person's
    serve runs version retention in it unless the person chose another that it allows (keep_cheaper)."""
    import inspect
    from .. import retention as _ret
    from .handler_api import PERSONAL_KEYS
    from .server import _load_settings
    raw = _load_settings(server.data_dir)
    from . import run_h5
    excluded = {"boundary", "retention_by_person", "gpu_type", "retention", "server_values",
                run_h5.KEEP_PREVIOUS_MAX_SETTING, *PERSONAL_KEYS}
    values = {name: raw.get(name) for name in inspect.signature(server.update_settings).parameters
              if name not in excluded}
    pol = _ret.load(server.data_dir)[0]
    values.update(gpu_type=server.gpu_type, retention={"personal": server.personal_settings(),
                                                       "rules": pol["rules"], "mode": pol["mode"]})
    # the arches this nvcc builds, which a person's confined serve cannot ask nvcc for itself: compile only, a
    # person's own setting (handler_api.PERSONAL_KEYS), offers and checks them (validate.seed_nvcc_codes)
    from .validate import nvcc_codes_now
    # the ceiling on each person's "Keep previous H5", decided here by the root, whose ``public`` a page-only
    # studio sets (KSCOPE_PUBLIC=1, read once at its start): 3 there unless the owner chose another
    keep_max = run_h5.keep_ceiling(raw.get(run_h5.KEEP_PREVIOUS_MAX_SETTING), bool(getattr(server, "public", False)))
    return {"values": values, "gpu_types": dict(server.gpu_type_by_boundary), "nvcc_codes": nvcc_codes_now(),
            "keep_previous_max": keep_max}


def person_settings(snapshot) -> dict:
    """The settings a person's serve writes into its store from the front's snapshot (settings_snapshot), before the
    person's own (_bootstrap); the starting kernels' bake is built with them too (starting_bake.py)."""
    values = {name: value for name, value in snapshot["values"].items() if value is not None and name != "gpu_type"}
    values.update(default_gpu_type=snapshot["values"]["gpu_type"], gpu_type_by_boundary=snapshot["gpu_types"])
    return values


def server_ceilings(snapshot) -> dict:
    """The server's own value of each capped key (handler_api.CAPPED_KEYS) in a settings snapshot: the most a
    person's choice may cost."""
    from . import run_h5
    from .server import _coerce_verify_mode
    values = snapshot["values"]
    # a snapshot from a root before the ceiling sets none, which is no ceiling
    return {"verify_mode": _coerce_verify_mode(values.get("verify_mode")),
            "default_gpu_type": values.get("gpu_type") or None, "retention": values["retention"],
            "keep_previous_h5": snapshot.get("keep_previous_max", True),
            "saved_outputs": run_h5.saved_value(values.get(run_h5.SAVED_OUTPUTS_SETTING))}


def keep_cheaper(old: dict, ceilings: dict) -> dict:
    """The person's own value of each capped key in ``old``, their serve's settings.json, that still costs no
    more than ``ceilings``, the server's values now (handler_api.CAPPED_KEYS); a dearer one gives way to the
    server's. A value is the person's own when it differs from the server's value their serve last took
    (``server_values``), so a server value copied into the file never outlives the server's next choice, and a
    file from before that record holds none of theirs. Retention's own part is every key but ``personal`` and
    ``rules``, which only the server sends. A ``mode`` equal to the one the server last sent is not part of it
    either, because it was copied, not chosen. The part is kept whole or not at all, so a mode of the person's own
    stays only while the server's mode allows it (retention.MODES_UNDER)."""
    from .. import retention as _ret
    from ..h5_keep import bounded
    from .handler_api import CAPPED_KEYS
    from .server import _coerce_verify_mode
    before = old.get("server_values")
    if not isinstance(before, dict):
        return {}
    # a count stored before the serve refused one past the page's most reads as that most, which the store
    # takes (h5_keep.bounded), so a push of the root's settings never fails on it; the server's value the file
    # recorded reads the same way, so a count copied from the server stays the server's
    mine = {"verify_mode": _coerce_verify_mode(old.get("verify_mode")),
            "default_gpu_type": old.get("default_gpu_type") or None,
            "saved_outputs": bounded(old.get("saved_outputs"))}
    out = {k: v for k, v in mine.items()
           if v != bounded(before.get(k)) and CAPPED_KEYS[k](v, ceilings[k]) is None}
    stored = old.get("retention") if isinstance(old.get("retention"), dict) else {}
    own = {k: v for k, v in stored.items() if k not in ("personal", "rules")}
    took = before.get("retention") if isinstance(before.get("retention"), dict) else {}
    if "mode" in own and own["mode"] == took.get("mode"):
        del own["mode"]                     # the server's mode, copied by its last push or start
    server_ret = ceilings["retention"]
    # a stored policy this build cannot read is refused in words, so none of it is kept
    if own and CAPPED_KEYS["retention"](_ret.merged(server_ret, own), server_ret) is None:
        out["retention"] = own
    return out


def apply_settings(server, snapshot):
    """The root's settings, pushed to a running person's serve after the root's change, with the person's
    own capped values kept while they still cost no more (keep_cheaper). The push sends ``personal``, ``rules``
    and the server's ``mode``, and the person's own retention, kept whole while it costs no more, goes over it, as
    at their serve's start (_bootstrap), so the server's mode replaces theirs only when it no longer allows theirs.
    The stored retention becomes exactly that, as a start writes it, so an own choice keep_cheaper refused goes whole.
    All of it runs under ``capped_settings_lock``, which a person's save holds from its last check to its write.
    A settings file that does not read as a JSON object is written from the root's, as a start would; any other
    error reading it, such as EIO, raises before anything is written, so the person's own keys stay and the next
    push or start writes them (:func:`answer_settings`)."""
    from .. import retention as _ret
    from .server import SettingsUnreadable, _settings_to_change
    with server.capped_settings_lock:
        ceilings = server_ceilings(snapshot)
        try:
            old = _settings_to_change(server.data_dir)
        except SettingsUnreadable:
            old = {}
        own = keep_cheaper(old, ceilings)
        values = dict(snapshot["values"])
        if "retention" in own:
            values["retention"] = _ret.merged(values["retention"], own["retention"])
        # update_settings merges the retention it is given into the stored one, so each stored key the push does
        # not set is named with None, which drops it
        stored = old.get("retention") if isinstance(old.get("retention"), dict) else {}
        values["retention"] = dict({k: None for k in stored if k not in values["retention"]}, **values["retention"])
        # the root's settings, which its owner chose, so the retention in them is a person's; a file that does not read
        # as a JSON object is written from them, as its next start would (_bootstrap)
        server.update_settings(**dict(values, server_values=ceilings, retention_by_person=True,
                                      replace_unreadable=True,
                                      verify_mode=own.get("verify_mode", ceilings["verify_mode"]),
                                      saved_outputs=own.get("saved_outputs", ceilings["saved_outputs"])))
        wanted = dict(snapshot["gpu_types"])
        if "default_gpu_type" in own:
            wanted[server._bkey(server.default_boundary)] = own["default_gpu_type"]
        for boundary in set(server.gpu_type_by_boundary) | set(wanted):
            server.update_settings(gpu_type=wanted.get(boundary), boundary=boundary)


def answer_settings(server, snapshot) -> dict:
    """The answer to the front's push of the root's settings (people.py:PersonalFront.admit): {"ok": True} once
    :func:`apply_settings` wrote them, else ``ok`` False with the error, so a failed push, such as one whose read of
    settings.json met EIO, leaves the control thread answering. The front then refuses that request and pushes
    again at the next, since this serve's settings generation did not move."""
    try:
        apply_settings(server, snapshot)
    except Exception as exc:                        # noqa: BLE001 - the control thread must outlive a failed push
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True}


# ---- reach between people: Landlock scopes and TCP ports, and a system call filter -------------

_FS_REFER = 1 << 13
_NET_BIND_TCP, _NET_CONNECT_TCP = 1 << 0, 1 << 1
_SCOPE_ABSTRACT_UNIX_SOCKET, _SCOPE_SIGNAL = 1 << 0, 1 << 1


def confine_reach(connect_ports):
    """Keep this process and everything it starts away from other people's processes: a signal
    (kill, a parent-death signal, SIGIO) and an abstract UNIX socket reach only processes it
    started after this call, and TCP may bind no port, an ephemeral one included, and connect only
    to ``connect_ports`` (:func:`kernelbox_reach`). The serve answers on the listener its front bound
    and handed it, and an outgoing connect takes its own port without a bind, so nothing in a
    person's serve needs one, and refusing it keeps a person from holding the box's local ports; a
    listen() that would bind a port without a bind() is the system call filter's to refuse
    (:func:`syscall_filter`). So B's serve can neither stop A's nor reach the loopback port of A's
    serve or of the front, where a request counts as the owner's.

    :func:`confine_person` calls it before the warm NVRTC server starts, so that server and every
    later child is inside the scope and this serve can still stop it, and after setting
    no_new_privs, which Landlock needs. It is a Landlock layer of its own that
    governs no file right but REFER, which every layer denies unless a rule grants it, and it grants
    that beneath the root, so it changes nothing that the file layers decide."""
    from .. import toolbox
    from .landlock_probe import personal_refusal
    refusal = personal_refusal(toolbox.landlock_abi())
    if refusal is not None:
        raise toolbox.ToolboxUnavailable(refusal)
    libc = ctypes.CDLL(None, use_errno=True)

    class PortRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed", ctypes.c_uint64), ("port", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    def checked(value):
        if value < 0:
            raise toolbox.ToolboxUnavailable("personal reach confinement failed: " +
                                             os.strerror(ctypes.get_errno()))
        return value
    attr = (ctypes.c_uint64 * 3)(_FS_REFER, _NET_BIND_TCP | _NET_CONNECT_TCP,
                                 _SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL)
    ruleset = checked(libc.syscall(444, attr, ctypes.c_size_t(ctypes.sizeof(attr)), 0))
    try:
        root = os.open("/", os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(_FS_REFER, root)
            checked(libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0))   # LANDLOCK_RULE_PATH_BENEATH
        finally:
            os.close(root)
        # Bind is a handled right with no rule, so every bind() is refused, port 0 included.
        for port in connect_ports:
            rule = PortRule(_NET_CONNECT_TCP, int(port))
            checked(libc.syscall(445, ruleset, 2, ctypes.byref(rule), 0))   # LANDLOCK_RULE_NET_PORT
        checked(libc.syscall(446, ruleset, 0))
    finally:
        os.close(ruleset)


# x86_64's numbers: the calls the filter looks at, and the calls a person's serve never makes:
# tracing or reading another process (ptrace, process_vm_readv and _writev, kcmp,
# process_madvise; pidfd_getfd stays, because a person's own processes hand descriptors to each
# other with it, rsi_core.fdpull, and Landlock's ptrace rule refuses it on anyone else's), joining a namespace (setns), the kernel keyring every process of this uid
# shares (add_key, request_key, keyctl), bpf, perf_event_open, and io_uring (setup, enter,
# register), whose sends no filter sees. Personal retention refuses other arches
# (landlock_probe.py:personal_refusal), because this filter knows only this one.
_AUDIT_ARCH_X86_64, _NR_SECCOMP = 0xC000003E, 317
_NR_CLONE, _NR_CLONE3, _NR_UNSHARE, _NR_SOCKET, _NR_SOCKETPAIR = 56, 435, 272, 41, 53
_NR_SENDTO, _NR_SENDMSG, _NR_SENDMMSG = 44, 46, 307
_DENIED = (101, 310, 311, 312, 440, 308, 248, 249, 250, 321, 298, 425, 426, 427)
# Every person's serve, the front and its warm parent run as one Unix user, and the kernel lets a
# process act on any object of its own user unless something refuses. Landlock governs files that are
# opened, TCP ports, signals and abstract sockets. These it does not govern, and nothing in a
# person's tree needs them:
#  - System V shared memory, semaphores and message queues, and POSIX message queues: their keys
#    and names are one namespace for the user, so one person could read, change or remove another
#    process's;
#  - setting extended attributes, which needs only ownership of the file, not an open of it;
#  - process_mrelease, and file handles by name (name_to_handle_at, open_by_handle_at);
#  - inotify and fanotify, which watch any directory the user owns, opened or not, and whose
#    instances are counted per user. rsi_core.fswatch falls back to stats when they are refused;
#  - io_setup, whose contexts come out of one count for the whole box (fs.aio-max-nr), and
#    file_setattr, which sets a file's flags by path and needs only ownership.
_DENIED += (29, 30, 31, 67, 64, 65, 66, 220, 68, 69, 70, 71,          # shm*, sem*, msg*
            240, 241, 242, 243, 244, 245,                             # mq_*
            188, 189, 190, 197, 198, 199, 463, 466,                   # setxattr and removexattr, all forms
            448, 303, 304,
            253, 294, 254, 300, 301,                                  # inotify_*, fanotify_*
            206, 469)                                                 # io_setup, file_setattr
# listen() on a TCP socket that no bind() gave a port binds one the kernel picks, on every address, which Landlock's
# bind rule does not see (it governs bind() alone), so a person could hold the box's local ports and take connections.
# A person's serve answers on the socket its front bound and set listening (server.py LiveServer._listen), and nothing
# in its tree listens, so listen() is refused on any socket.
_DENIED += (50,)                                                      # listen
# Calls that take a process as their target and may only name the caller here, as 0: the kernel
# allows them on any process of the same user, so a person could change another serve's or the
# front's resource limits, CPU priority, CPU set, scheduling class or I/O priority.
# setpriority and ioprio_set name a kind of target first, and with the process-group or the user
# kind a target of 0 means the caller's whole group or whole user, which here is every person's
# serve and the front: only the process kind with target 0 is the caller alone.
# (number, the branch that checks its arguments)
_SELF_ONLY = ((302, "pid0"),                                          # prlimit64(pid, ...)
              (203, "pid0"), (144, "pid0"), (142, "pid0"), (314, "pid0"),   # sched_setaffinity,
              #                                               _setscheduler, _setparam, _setattr(pid, ...)
              (141, "prio"),                                          # setpriority(which, who, ...)
              (251, "ioprio"))                                        # ioprio_set(which, who, ...)
_PRIO_PROCESS, _IOPRIO_WHO_PROCESS = 0, 1
_AF_INET, _AF_INET6 = 2, 10
# Landlock governs TCP sockets only, so an MPTCP socket, which falls back to TCP against any
# ordinary server, connects and binds unchecked, and a send with MSG_FASTOPEN connects without a
# connect(). The filter refuses both. Landlock does not govern a connect to a UNIX path socket
# either, such as the owner's user manager or session bus, and a filter cannot read the path behind
# connect()'s pointer, so the filter refuses socket() in the UNIX domain itself. A stream or
# seqpacket socketpair stays, because its two ends are connected to each other for good, and the
# serve's own channels are such pairs (nvrtc_compile.py, workflow_pool.py). A datagram pair is
# refused: its sockets are unbound, so a sendto() or connect() can aim them at any datagram path
# socket, such as journald's or a manager's notify socket. That is any type with bit 0x2, SOCK_DGRAM
# (2) and SOCK_RAW (3), which the UNIX domain makes a datagram socket.
_SOCK_DATAGRAM_BIT = 0x2
_AF_UNIX = 1
# A lease or a delegation on a file needs only its ownership and a read descriptor, and it holds up
# every other process's conflicting open of that file until the kernel breaks it (45 s): the
# release's files and the shared lock files are such files.
_NR_FCNTL, _F_SETLEASE, _F_SETDELEG = 72, 1024, 1040
# A child made with CLONE_PARENT is a child of the caller's parent, here the shared warm parent,
# which would have to reap it.
_CLONE_PARENT = 0x00008000
_MSG_FASTOPEN = 0x20000000
# sendmsg and sendmmsg stay allowed, though they are the calls that put a descriptor in flight on a
# UNIX socket: Python's asyncio finishes a partial write with sendmsg, which is every large
# KernelBox request, and sendmmsg can do nothing sendmsg cannot. A person can therefore still raise
# the user's count of descriptors in flight,
# and it stops nobody: no process of a person's serve needs to pass a descriptor that way any more
# (rsi_core.fdpull), and every sender outside a person's serve (the front's fork exchange, the
# box's own serve, KernelBox's workers) sends under its hard limit, which no person's process can
# reach (fdpull.room_to_pass).
# CLONE_NEWNS, CLONE_NEWCGROUP, CLONE_NEWUTS, CLONE_NEWIPC, CLONE_NEWUSER, CLONE_NEWPID and
# CLONE_NEWNET; unshare also takes CLONE_NEWTIME, whose bit clone uses for the exit signal.
_NEW_NAMESPACES = (0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000
                   | 0x40000000)
_NEW_TIME_NAMESPACE = 0x00000080


def syscall_filter():
    """The classic BPF program of :func:`confine_syscalls`, as the raw ``sock_filter`` array
    (:func:`_assemble`). Every call it denies fails with EPERM, except clone3, whose
    flags sit behind a pointer the filter cannot read: it fails with ENOSYS, so glibc falls back to
    clone, whose flags it can. A call of another ABI (i386, or x32) gets EPERM. These fail with
    EPERM too: listen() on any socket, a socket() that is not a TCP socket of the internet families, a socketpair()
    that is not a UNIX stream or seqpacket pair, a sendto, sendmsg or sendmmsg whose flags carry
    MSG_FASTOPEN, a clone with CLONE_PARENT, an fcntl that sets a lease or a delegation, and a call
    of _SELF_ONLY that names any process but the caller. Every other call is allowed without looking
    at its arguments, so the kernel's seccomp cache lets it through without running the program at
    all."""
    allow, eperm, enosys = 0x7FFF0000, 0x00050000 | 1, 0x00050000 | 38
    code = [("ld", 4), ("jeq", _AUDIT_ARCH_X86_64, None, "eperm"), ("ld", 0),
            ("jge", 0x40000000, "eperm", None)]                           # an x32 call
    code += [("jeq", nr, "eperm", None) for nr in _DENIED]
    code += [("jeq", _NR_CLONE3, "enosys", None), ("jeq", _NR_CLONE, "clone", None),
             ("jeq", _NR_UNSHARE, "unshare", None), ("jeq", _NR_SOCKET, "socket", None),
             ("jeq", _NR_SOCKETPAIR, "socketpair", None),
             ("jeq", _NR_SENDTO, "flags3", None), ("jeq", _NR_SENDMMSG, "flags3", None),
             ("jeq", _NR_SENDMSG, "flags2", None), ("jeq", _NR_FCNTL, "fcntl", None)]
    code += [("jeq", nr, branch, None) for nr, branch in _SELF_ONLY]
    code += [("ret", allow),
             "clone", ("ld", 16), ("jset", _NEW_NAMESPACES | _CLONE_PARENT, "eperm", None),
             ("ret", allow),
             "unshare", ("ld", 16), ("jset", _NEW_NAMESPACES | _NEW_TIME_NAMESPACE, "eperm", None),
             ("ret", allow),
             # args[0]: the internet families only, so no UNIX, netlink or packet socket
             "socket", ("ld", 16), ("jeq", _AF_INET, "inet", None), ("jeq", _AF_INET6, "inet", "eperm"),
             # args[1]: a stream socket (1), whatever flags ride above the type; so no datagram (UDP),
             # raw, seqpacket or other kind, and no type 0
             "inet", ("ld", 24), ("jset", 0xE, "eperm", None), ("jset", 0x1, None, "eperm"),
             # args[2]: the default protocol or TCP; so no MPTCP or SCTP socket
             ("ld", 32), ("jeq", 0, "ok", None), ("jeq", 6, "ok", "eperm"), "ok", ("ret", allow),
             "socketpair", ("ld", 16), ("jeq", _AF_UNIX, None, "eperm"),                 # args[0]
             ("ld", 24), ("jset", _SOCK_DATAGRAM_BIT, "eperm", None), ("ret", allow),     # args[1]
             "fcntl", ("ld", 24), ("jeq", _F_SETLEASE, "eperm", None),                    # args[1]
             ("jeq", _F_SETDELEG, "eperm", None), ("ret", allow),
             "flags3", ("ld", 40), ("jset", _MSG_FASTOPEN, "eperm", None), ("ret", allow),  # args[3]
             "flags2", ("ld", 32), ("jset", _MSG_FASTOPEN, "eperm", None), ("ret", allow),  # args[2]
             "pid0", ("ld", 16), ("jeq", 0, None, "eperm"), ("ret", allow),               # args[0]
             "prio", ("ld", 16), ("jeq", _PRIO_PROCESS, "who0", "eperm"),                 # args[0]
             "ioprio", ("ld", 16), ("jeq", _IOPRIO_WHO_PROCESS, "who0", "eperm"),         # args[0]
             "who0", ("ld", 24), ("jeq", 0, None, "eperm"), ("ret", allow),               # args[1]
             "eperm", ("ret", eperm), "enosys", ("ret", enosys)]
    return _assemble(code)


# BPF_LD|BPF_W|BPF_ABS, and BPF_JMP with BPF_JEQ, BPF_JGE or BPF_JSET on a constant, and BPF_RET
_BPF_OPS = {"ld": 0x20, "jeq": 0x15, "jge": 0x35, "jset": 0x45, "ret": 0x06}


def _assemble(code) -> bytes:
    """A classic BPF program, as the raw ``sock_filter`` array, from ``code``, whose steps are
    ``(op, k)`` or ``(op, k, if_true, if_false)``: op is ld (the 32-bit word of seccomp_data at
    offset k: nr at 0, arch at 4, the low half of args[n] at 16 + 8n), jeq, jge, jset or ret. A
    jump's target is a label, which is a bare string in ``code`` before the step it names, or
    None for the next step. Symbolic targets keep the jumps right as the program grows."""
    import struct
    labels, pc = {}, 0
    for step in code:
        if isinstance(step, str):
            labels[step] = pc
        else:
            pc += 1
    out = []
    for step in code:
        if isinstance(step, str):
            continue
        op, k, *targets = step
        jt, jf = [0 if to is None else labels[to] - len(out) - 1 for to in targets] or (0, 0)
        if not (0 <= jt < 256 and 0 <= jf < 256):
            raise ValueError(f"a BPF jump of {max(jt, jf)} steps does not fit its 8 bits")
        out.append(struct.pack("HBBI", _BPF_OPS[op], jt, jf, k))
    return b"".join(out)


def confine_syscalls(code=None):
    """Install :func:`syscall_filter`, or the program ``code``, on this process and every thread
    and child it has or will have, so B's serve can neither trace nor read another process, nor
    make a namespace, nor reach the kernel keyring that every process of this uid shares, nor load
    BPF or perf programs. Landlock already refuses ptrace and process_vm_* across people (its
    ptrace scoping); this refuses them for good, and refuses the rest, which Landlock does not
    govern. A second program stacks on the first, and a call either refuses is refused (the guest
    serve's, serve/guests.py). It needs no_new_privs, which :func:`confine_person` sets."""
    from .. import toolbox
    code = syscall_filter() if code is None else code
    program = ctypes.create_string_buffer(code, len(code))

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    prog = Program(len(code) // 8, ctypes.cast(program, ctypes.c_void_p))
    # SECCOMP_SET_MODE_FILTER with SECCOMP_FILTER_FLAG_TSYNC: every thread, or none and an error
    if ctypes.CDLL(None, use_errno=True).syscall(_NR_SECCOMP, 1, 1, ctypes.byref(prog)) != 0:
        raise toolbox.ToolboxUnavailable("personal system call filter failed: " +
                                         os.strerror(ctypes.get_errno()))


def confine_person(connect_ports, agents=None):
    """Everything that keeps this serve away from the front and from other people, before it
    reads any person state: no_new_privs, which both layers need and no exec can lift, none of
    the front's secrets (:data:`FRONT_SECRETS`) but ``agents``, its own person's agents with only
    their owners (people.person_agents), the reach layer (:func:`confine_reach`), the
    system call filter (:func:`confine_syscalls`), and a named refusal for a KernelBox call to a
    port off ``connect_ports`` (rsi_core.mcp.limit_ports), where Landlock would answer a bare
    EACCES. Call it first, so the warm NVRTC server and every later child is inside all of it,
    where this serve can still stop them."""
    from .. import toolbox
    if ctypes.CDLL(None, use_errno=True).prctl(38, 1, 0, 0, 0) != 0:   # PR_SET_NO_NEW_PRIVS
        raise toolbox.ToolboxUnavailable("personal confinement failed: " +
                                         os.strerror(ctypes.get_errno()))
    scrub_environment(FRONT_SECRETS)
    if agents:
        import json
        os.environ["KSCOPE_ACTOR_TOKENS_JSON"] = json.dumps({"agents": agents})
    confine_reach(connect_ports)
    confine_syscalls()
    from rsi_core import mcp
    mcp.limit_ports(connect_ports)


def bootstrap(conn, lifetime, listener):
    """Report bootstrap failure on the owned channel, never a shared log."""
    try:
        _bootstrap(conn, lifetime, listener)
    except BaseException as exc:
        try:
            from .zygote import wire_send
            wire_send(conn, {"error": f"{type(exc).__name__}: {exc}"})
        except (OSError, EOFError):
            pass
        finally:
            conn.close()
        raise


def _bootstrap(conn, lifetime, listener):
    """The public parent forks this role with only its direct child control descriptors. One of
    them is the socket this serve answers on, which its front bound and listens on, so the
    front relays to a socket it knows is this serve's rather than to any port the serve names."""
    os.set_inheritable(lifetime.fileno(), False)
    sock = socket.socket(fileno=os.dup(listener.fileno()))     # os.dup's copy is not inheritable
    listener.close()
    config = conn.recv()
    # the key this serve's records digest KernelBox endpoints under, which its front made for this
    # person from the install's and no file holds; the guest serve gets none (saved_endpoint.py)
    from .. import saved_endpoint
    saved_endpoint.use_key(config.pop("endpoint_key", None))
    from . import guests, zygote
    # the one serve that builds for visitors (serve/guests.py), which differs from a person's where it says so
    guest = config.pop("guest", False)
    guest_arches = config.pop("guest_arches", 0)        # its arch lanes (person_cgroups.PersonCgroups.guest_arches)
    sched_folder = config.pop("guest_sched", None)      # the release's guest folder (guests.GuestServe.sched)
    if guest and sched_folder:
        # every fast-load lookup of this serve and of every process it forks goes to the guest folder, which its jail
        # grants in place of the bundle's own _fastload (guests.GuestServe.read_roots)
        from .guest_sched import FASTLOAD_DIR_ENV
        from ..inline_sass import resident
        os.environ[FASTLOAD_DIR_ENV] = sched_folder
        # and none of the row readers it inherited from the warm template, whose answers, row text other processes
        # read, came from the bundle's own _fastload: its own load from the folder
        resident.forget_row_readers()
    if config.pop("from_cold", False):
        # a guest serve forked from the cold template, after the warm one failed, which its front replaces once a warm
        # one is ready: its workers, forked from it, say so to a visitor's inline build (guest_build.INLINE_COLD)
        from . import guest_build
        guest_build.FROM_COLD = True
    # the people's KernelBox, which only this start config carries (zygote.person_environment)
    zygote.person_kernelbox(config.pop("people_kbox", ("", "")))
    pin_nvdisasm_slots()                                # the box's count, not the cgroup's below
    from . import person_cgroups
    person_cgroups.join(config.pop("cgroup", None))     # before any thread or process starts
    if config.pop("require_person_isolation", False):
        controls = person_cgroups.joined()
        if not (controls.get("on") and controls.get("cpu") and controls.get("memory")):
            raise RuntimeError("personal_isolation_unavailable: The workspace's CPU and memory controls are unavailable.")
    if guest:
        guests.lower_priority()
    from .. import toolbox
    toolbox.retain_lifetime(lifetime)
    zygote.limit_person_files()                  # before the jail, and before anything is forked
    nvrtc_linked = _link_nvrtc(config)           # in the box's runtime directory, so before the view
    if config.pop("namespace_view", False):
        # Before the jail's layers and the filter, and before any thread: this process's own view
        # of the filesystem, read-only but for its person's home and with nobody else's home in it.
        # The front found the box can make one; a refusal here is named and this serve does not start.
        from . import person_view
        person_view.enter(os.path.dirname(config["home"]), config["home"])
        person_cgroups.reopen()                  # its counters, by the view's own mounts
    from rsi_core import fdpull
    fdpull.use()                                 # this serve's tree passes no descriptor over a socket
    confine_person([] if guest else kernelbox_reach(), config.pop("agents", None))
    if guest:
        guests.confine_serve()                   # before anything is forked, the NVRTC compiler first
    from rsi_core import serve_mode
    serve_mode.private_backend()
    from .startup import make_server
    home = config.pop("home")
    reads = config.pop("read_roots")
    policy = config.pop("personal_policy")
    boot_key = config.pop("boot_key")
    settings = config.pop("settings")
    fresh = config.pop("fresh")
    installs = config.pop("installs")            # the front's word on whether this start installs (people.py:_will_install)
    starting = config.pop("starting", None)      # the front's bake of the starting kernels (starting_bake.Bake.offer)
    own_gpu_setup = bool(config.pop("own_gpu_setup", False))
    from .. import mcp_result
    mcp_result.OWN_GPU_OFFERED_TO_PERSON = own_gpu_setup    # before the warm parent forks the op workers
    memory_max = config.pop("memory_max", None)
    tell_memory_bound(memory_max)
    if memory_max:
        # that cgroup holds only this serve's tree, so its warm workers size by the cap (worker_pool.py)
        from . import worker_pool
        worker_pool.set_person_cap(memory_max)
    pool = config.pop("pool", None)
    from .. import box_level
    box_level.set_current(config.pop("box_level", None))   # how busy the box is; the front sends each change
    open_kernel = config.pop("open_kernel", None)
    from . import private_remote
    # this person's own KernelBox client id against a storeless KernelBox, which only the front can make
    private_remote.set_person_client(config.pop("kbox_client", None))
    # the page's links, checked by the root (people.public_links), since this process's environment
    # holds neither variable
    os.environ.update(config.pop("links", {}))
    # whether its page offers "Share link…", whose links the front makes and keeps (share_ops.offered)
    share_links = bool(config.pop("share_links", False))
    import multiprocessing
    multiprocessing.current_process().daemon = False
    if os.getsid(0) != os.getpid():
        os.setsid()
    for path in (home, config["data_dir"], config["workdir"]):
        os.makedirs(path, mode=0o700, exist_ok=True)
    box_level.write_level(config["workdir"], box_level.current())     # where a waiting heavy build reads it
    env = environment(config["workdir"])
    for path in (env["XDG_CACHE_HOME"], env["TMPDIR"]):
        os.makedirs(path, mode=0o700, exist_ok=True)
    os.environ.update(env)
    nvrtc_ready = _start_nvrtc(config, nvrtc_linked)
    tempfile.tempdir = env["TMPDIR"]
    null = os.open(os.devnull, os.O_WRONLY | os.O_CLOEXEC)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
    finally:
        os.close(null)
    # The stdlib's first static-file response reads system MIME tables lazily.
    # Load this public configuration before restricting this person's file reads.
    import mimetypes
    if not mimetypes.inited:
        mimetypes.init()
    _environment_span()
    # the read jail hides /proc/meminfo: the free-memory checks (speculation forks, the restart warm-up's
    # room, ktime's build bound) read it through this descriptor instead, or would read 0
    from rsi_core import proc as _proc
    _proc.keep_meminfo()
    # The worker falls back to this size if the jail hides /proc/self/status.
    from .guest_build import _status_kib
    import_cap = config.pop("import_memory_max", None)
    inherited_data = _status_kib("VmData") << 10 if import_cap else 0
    admission = toolbox.confine_workspace(config["data_dir"], config["workdir"], home=home)
    confine_reads([*reads, *admission], home)
    if guest:
        # and its NVRTC compiler's ready line, which a build reads before it compiles over the held channel
        guests.keep_reads([*reads, *admission, _nvrtc_dir(config["workdir"])])
    from .tool_roots import tool_read_roots
    # This serve's own ops run nvdisasm on the person's cubins outside any op's scope, and every file
    # under these roots is the person's own, as the read jail above already makes it.
    toolbox.enable_local(toolkit_roots=tool_read_roots(),
                         own_roots=(config["data_dir"], config["workdir"]))
    from rsi_core.io import atomic_write_json
    from .handler_api import PERSONAL_KEYS
    from .server import _load_settings
    from .validate import seed_nvcc_codes
    seed_nvcc_codes(settings.get("nvcc_codes"))
    values = person_settings(settings)
    # the person's own settings survive the server's being written over them at each start, and so do their
    # capped ones while they cost no more than the server's values now, kept in the file for the next start
    old = _load_settings(config["data_dir"])
    values.update({k: v for k, v in old.items() if k in PERSONAL_KEYS and v is not None})
    ceilings = server_ceilings(settings)
    own = keep_cheaper(old, ceilings)
    values.update(server_values=ceilings, verify_mode=own.get("verify_mode", ceilings["verify_mode"]),
                  saved_outputs=own.get("saved_outputs", ceilings["saved_outputs"]))
    if "default_gpu_type" in own:
        values["default_gpu_type"] = own["default_gpu_type"]
        values["gpu_type_by_boundary"] = {**(values["gpu_type_by_boundary"] or {}),
                                          values.get("default_boundary") or "": own["default_gpu_type"]}
        # the front starts this serve with the root's GPU, which would win over the file (server.py: a CLI
        # --gpu-type wins), so the running serve takes the person's own instead
        config["gpu_type"] = own["default_gpu_type"]
    if "retention" in own:
        from .. import retention as _ret
        values["retention"] = _ret.merged(values["retention"], own["retention"])
    atomic_write_json(os.path.join(config["data_dir"], "settings.json"), values, mode=0o600)
    warm = zygote.Zygote(config["arch"], None, personal=True, inherited=True,
                         close=(conn.fileno(), sock.fileno()))
    if nvrtc_ready is not None:       # a thread only once the warm parent has forked
        threading.Thread(target=nvrtc_ready, daemon=True, name="person-nvrtc-ready").start()
    srv = make_server(host="127.0.0.1", port=0, warm_parent=warm, listen_sock=sock, **config)
    # the SASS pane's pipeline model, which the warm template loaded before it forked this serve (zygote._warm_pipes):
    # a serve that had no warm parent loads it now on a daemon thread, not at its first bank column answer (3 to 5 s
    # that the listing's first draw waits for); forked from the warm template, its thread finds them warm and ends
    from . import pipe_ops
    pipe_ops.start_prewarm_pipes(pipe_ops.starting_archs(config["arch"]))
    srv.share_links = share_links
    from . import share_ops
    share_ops.FRONT_KEEPS_LINKS = share_links is True     # what this serve's share_create answers the front
    # the bake the starting install imports: in the start config when it stood, else in the front's "starting" note
    srv.starting_offer, srv.starting_ready = starting, threading.Event()
    if starting is not None:
        srv.starting_ready.set()
    person = srv.person
    person.import_memory = (import_cap, inherited_data)
    person.read_roots, person.policy = [*reads, *admission], policy
    if guest:
        person.paths = (*guests.PATHS, guests.STATUS)       # STATUS from its front alone (GuestServe.loading)
        srv.guest_lanes_warm = True              # both guest slots keep a worker forked ahead of the next build
        from . import sass_pane_ops
        sass_pane_ops.VISITOR = True             # a visitor's SASS pane read is bounded before its analysis
        from . import guest_build
        guest_build.take_arch_lanes(srv, guest_arches)
    person.boot_key = boot_key
    srv._own_gpu_setup = own_gpu_setup       # the root's answer: this jail cannot read the bundle's secret
    # Before the first measurement: a grouped workspace never prunes alone, and the open kernel's
    # newest run stays protected before any request names it.
    srv.usage.pool = pool
    srv.usage.state.kernel = open_kernel
    stop = stopper(srv)
    zygote.personal_shutdown(stop)
    warm.on_failure = stop
    def control():
        try:
            while True:
                command = conn.recv()
                if isinstance(command, tuple) and command[0] == "settings":
                    zygote.wire_send(conn, answer_settings(srv, command[1]))
                elif command == "receipt":
                    from rsi_core import mcp
                    from .inline_sass_warm import recent
                    from .worker_pool import ask_workers
                    with contextlib.suppress(Exception):   # best-effort: the receipt goes out regardless
                        ask_workers(srv)
                    zygote.wire_send(conn, {"pid": os.getpid(), "parent_pid": os.getppid(),
                                            "spawns": dict(getattr(srv, "_worker_start_counts", {})),
                                            "usage": srv.usage.report(),
                                            "connect_ports": mcp.limited_ports(),
                                            # this stderr goes nowhere: whether the warm-up ran
                                            "inline_warm": recent()})
                elif command == "usage":
                    srv.usage.note(())
                elif isinstance(command, tuple) and command[0] == "plan":
                    try:
                        reply = srv.usage.plan(*command[1:3])
                    except Exception as exc:        # noqa: BLE001 - a store error must not stop the serve
                        reply = {"busy": True, "error": type(exc).__name__}
                    zygote.wire_send(conn, reply)
                elif isinstance(command, tuple) and command[0] == "upkeep":
                    # the front's ask (people_backends.py:_ask_upkeep), with its retention.personal now: the
                    # workspace upkeep (personal_upkeep.py), which no page or MCP client can reach, answered within
                    # LiveServer._UPKEEP_ANSWER_S however long it runs
                    zygote.wire_send(conn, srv.upkeep_for_front(command[1]))
                elif isinstance(command, tuple) and command[0] == "level":
                    take_level(srv, command[1])             # no answer: the front never waits on it
                elif isinstance(command, tuple) and command[0] == "pressed":
                    take_pressure(srv, command[1])          # nor on this
                elif isinstance(command, tuple) and command[0] == "starting":
                    # nor on this: the bake the starting install waits for stands (or failed), its pack in the home;
                    # a note that names none leaves the install waiting for the next (people.py never sends one)
                    if isinstance(command[1], dict):
                        srv.starting_offer = command[1]
                        srv.starting_ready.set()
                elif isinstance(command, tuple) and command[0] == "draining":
                    # nor on this: a release drains the front since command[1] (epoch seconds; None when it ended),
                    # so this serve drains as one whose drain file stands, but hands no run over (drain.front_note)
                    from . import drain
                    drain.front_note(command[1])
                elif command == "held":
                    # while a release drains the front: what its restart would cut here (people.py _ask_held)
                    zygote.wire_send(conn, srv._in_flight())
                elif isinstance(command, tuple) and command[0] == "shed":
                    # how many idle warm workers it has, at once; one goes in a thread (worker_pool.shed_warm)
                    zygote.wire_send(conn, srv.shed_warm(command[1]))
                elif isinstance(command, tuple) and command[0] == "pool":
                    srv.usage.set_pool(command[1])
                elif command == "parked":
                    # the phased builds its page has not collected, whose phase B may still compile (admission.py)
                    zygote.wire_send(conn, srv.parked_builds())
                elif command == "running":
                    zygote.wire_send(conn, stop_would_lose(srv))
                elif command == "working":
                    from . import run_pending
                    # the runs still going, whose memory an action answered pending keeps room for (admission.py),
                    # less those waiting for a place in the GPU line for all people
                    zygote.wire_send(conn, run_pending.REGISTRY.working())
                elif command == "going":
                    from . import run_pending
                    # the runs still going that answered pending, waits in the GPU line included (the access log)
                    zygote.wire_send(conn, run_pending.REGISTRY.going())
                elif command == "activity":
                    from .activity_log import FACTS
                    # the facts of the operations that ended here, for the owner's activity log, taken once, and one
                    # word for each still under way, read first: one that ends in between is in both, and never in
                    # neither, which would say this serve knows nothing of it (ActivityLog.facts)
                    phases = srv.activity_phases()
                    zygote.wire_send(conn, FACTS.take() + phases)
                else:
                    break
        except (EOFError, OSError):
            pass
        finally:
            conn.close()
            stop()
    srv.usage.note(())
    # Everything this serve tells its front is JSON (zygote.wire_send): the front, outside every
    # jail, never unpickles what a person's process sends it.
    # The front relays to the socket it bound and reads this port as no more than the serve's word.
    zygote.wire_send(conn, {"port": srv.server_address[1], "pid": os.getpid()})
    threading.Thread(target=control, daemon=True, name="person-control").start()
    # No other warm-up at boot (the pipeline model's, after make_server, runs only in a serve with no warm parent,
    # which is rare): the dump lane's worker starts at this person's first request on one of
    # their kernels (dispatch.py:_kick_dump_lane), which a page that opens a kernel sends, and the
    # assembler probe at the first status read. A serve that answers nothing on a kernel of theirs
    # then warms nothing, where every serve's start-up decodes took box-wide nvdisasm slots and CPU
    # from whoever was working (an apply waited 2,262 ms for slots with 10 others signed in,
    # against 60 ms alone).
    srv.subjects.start_catalog_warm()
    if srv.allow_run:
        # the tool trees whose listings a ktime's helper start may keep: no decode, only
        # their roots, and never this person's home, data or work directories. Their walk ahead of
        # the first ktime waits for this person to act (startup._walk_server_trees), so a sign-in
        # that runs nothing pays nothing.
        from .startup import _fix_server_trees
        srv._server_trees_go = _fix_server_trees(srv, home)
    from .. import starting_kernels
    if fresh:
        with contextlib.suppress(OSError):          # without the record the install still runs, once
            starting_kernels.begin(srv.data_dir)
        with contextlib.suppress(OSError):          # without it the page shows no first-open hint
            from .. import first_open
            first_open.start(srv.data_dir)
    # a new store, or one whose install a stop or a kill cut off (starting_kernels.py:unfinished), as the front said
    if installs and srv.allow_run:
        # A new person gets the starting kernels and nothing else (starting_kernels.py). The page may open before
        # they are in, so /api/subjects says the import is still going or waits for the front's bake, and what
        # did not build, since this serve's stderr goes nowhere.
        srv.starting_pending = True
        # waiting for the front's bake from the first ask on: set by the install's thread alone, a page that asked
        # before that thread ran read the copy's words while the bake was still to stand (seen at a load of 54)
        srv.starting_queued = not srv.starting_ready.is_set()
        threading.Thread(target=_install_starting, args=(srv,), daemon=True,
                         name="person-starting-kernels").start()
    try:
        srv.serve_forever(poll_interval=0.1)
    finally:
        # The front holds this socket too, so closing only this serve's copy would leave it listening,
        # and a request sent after this stop would wait for an answer that never comes. Shut down,
        # the socket refuses such a request at once. This covers a serve that exits; the front's
        # sweep (people.py:PersonalFront._shut_dead_listeners) covers one that is killed.
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        srv.server_close()
        warm.stop()
