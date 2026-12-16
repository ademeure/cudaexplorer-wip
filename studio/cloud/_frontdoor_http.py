"""HTTP transport, client-disconnect socket watcher, and backend Hooks for frontdoor.py."""
from __future__ import annotations

import http.client
import math
import select
import socket
import time
from urllib.parse import parse_qs


# The client watch below copies the one the reported case adds to studio/gateway/proxy.py, because the door cannot import the
# gateway.
class _ClientGone(ConnectionAbortedError):
    """The client closed its connection, or the sending half of it, while the door waited for the backend."""


# What a client's connection reports once the client has closed it: the end of its stream (POLLRDHUP, which Linux
# has), or a hang-up or an error, which poll reports whatever it is asked to watch.
_CLIENT_CLOSED = getattr(select, "POLLRDHUP", 0) | select.POLLHUP | select.POLLERR
# poll takes its timeout as a C int of milliseconds, so a longer wait is polled in pieces of at most this.
_POLL_MAX_MS = 2**31 - 1


def _client_closed(client) -> bool:
    """Whether the client has closed ``client``, its connection to the door, or the sending half of it, by poll's
    answer at once: for a wait that has no backend's socket to watch it beside (_BackendSocket.watching)."""
    poller = select.poll()
    poller.register(client, _CLIENT_CLOSED)
    return bool(poller.poll(0))


class _BackendSocket(socket.socket):
    """The door's socket to a backend, for one request. A read that must wait for the backend also watches the
    client's connection, so a request whose client has gone ends at once rather than after BACKEND_TIMEOUT_S. The
    read raises _ClientGone, and the door closes the hop and writes nothing more to the client. The backend is told
    nothing else, so an op already running there runs on, but its own checks for a client that left now see the hop
    close: the people front may drop a request still waiting for its turn, and a serve may end an op on one's own GPU,
    which needs its page. Only reads are watched, not the send of a body. A request with a large body may still run:
    the people front may read only the start of such a body before its admission wait, and then its look at the hop
    finds bytes to read rather than the hop's end. The wait is still the socket's timeout, per read, as before."""

    @classmethod
    def watching(cls, sock: socket.socket, client) -> "_BackendSocket":
        """``sock``, connected to a backend, as a _BackendSocket that watches the client's ``client`` socket."""
        timeout = sock.gettimeout()
        watched = cls(sock.family, sock.type, sock.proto, fileno=sock.detach())
        watched.settimeout(timeout)
        watched._client = client.fileno()
        watched._poller = select.poll()
        watched._poller.register(watched, select.POLLIN)
        watched._poller.register(client, _CLIENT_CLOSED)
        return watched

    def recv_into(self, buffer, nbytes=0, flags=0):
        timeout = self.gettimeout()
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            wait_ms = -1 if end is None else min(_POLL_MAX_MS, math.ceil(max(0.0, end - time.monotonic()) * 1000))
            ready = dict(self._poller.poll(wait_ms))
            if self._client in ready:
                raise _ClientGone("the client closed its connection while the backend had its request")
            if ready:
                return super().recv_into(buffer, nbytes, flags)
            if end is not None and time.monotonic() >= end:
                raise TimeoutError("timed out")


class _BackendConnection(http.client.HTTPConnection):
    """An HTTP connection to a backend that watches the client's connection while it waits for the backend's answer
    (_BackendSocket). Before anything is sent it asks ``is_ours`` (Hooks.backend_is_ours) whether the program that
    took the connection is the backend, and refuses the connection, as a backend that is down, when it is not."""

    def __init__(self, host: str, port: int, timeout: float, client, is_ours=lambda sock: True):
        super().__init__(host, port, timeout=timeout)
        self._watched = client
        self._is_ours = is_ours

    def connect(self):
        super().connect()
        if not self._is_ours(self.sock):
            self.sock.close()
            self.sock = None
            raise ConnectionRefusedError(f"the program that took the connection to port {self.port} is not the "
                                         "backend's, so the request was not sent")
        self.sock = _BackendSocket.watching(self.sock, self._watched)


def _digits(value: str) -> bool:
    """Whether ``value`` is one or more ASCII digits. str.isdigit() alone also takes other digits, a superscript
    "²" among them, which int() then refuses, so a header or a cookie holding one would crash its request rather
    than be refused."""
    return value.isascii() and value.isdigit()


def _length_over(digits: str, most: int) -> bool:
    """Whether a Content-Length of ASCII digits (_digits) names more than ``most`` bytes. More than 20 digits count
    as more without being read as a number, because int() refuses a string of thousands of digits, and a request
    that sent one used to end with no answer."""
    return len(digits) > 20 or int(digits) > most


# The KernelScope page's reads that mark themselves as its own polls with X-KScope-Poll, and the one write among
# them, an agent folder's keep-alive settings report, which stores only the table the page already sent in the
# serve's memory: people.py POLLED and POLL_WRITE, whose comment says why (studio/cloud/tests/test_door_seats.py
# checks the copies match). The page sends the keep-alive from a hidden tab too, so it must keep no seat, as no poll
# does here (_page_poll, door_room.Room.enter), and the people front moves no clock for it at all (people.py
# CLOCKLESS), so a person who minimised the window and left has an idle seat here and gets their serve's idle stop
# there, as if the tab were closed.
KSCOPE_POLL_WRITE = "/api/page_settings"
KSCOPE_POLLED = ("/api/status", "/api/import_events", "/api/gpu_queue", "/api/gpu_warm", KSCOPE_POLL_WRITE)


def _page_poll(method: str, target: str, headers, *, kscope_base: str = "/lineinfo") -> bool:
    """Whether a request is the KernelScope page's own poll or say, which keeps its person's place in line but never
    their seat: the serve's own rule (studio/kernelscope/src/lineinfo_split/serve/people.py page_poll), on the
    door's paths. An agent's long poll of the activity feed (``?wait=``) is the agent's activity."""
    path, _, query = target.partition("?")
    if method != ("POST" if path == kscope_base + KSCOPE_POLL_WRITE else "GET"):
        return False
    if path == kscope_base + "/api/kernel_open":
        return True
    if path == kscope_base + "/api/activity":
        return "wait" not in parse_qs(query, keep_blank_values=True)
    return any(path == kscope_base + p for p in KSCOPE_POLLED) and headers.get("X-KScope-Poll") == "1"


class Hooks:
    """What the deployment plugs in (app.py); these defaults run locally."""

    #: whether remove_person_workspace(pid, erase=...) and person_homes work, so the door can erase a person
    #: (door_erase.py): a self-host install's serve with a workspace per person can
    erases_people = False

    def on_request(self) -> None:
        """Any authenticated request: the deployment is in use."""

    def on_mutation_start(self) -> None:
        """A request that may change the workspace is going to a serve."""

    def on_mutation_done(self) -> None:
        """A non-GET request to a serve finished, or its client left while the serve had it, so the serve may still
        be running it: its state may have changed."""

    def unavailable(self) -> "str | None":
        """Why this container must not serve (it lost the data lease), or None."""
        return None

    def redirect_elsewhere(self, host: "str | None" = None) -> "str | None":
        """The base URL of the deployment's active web function when this
        container is not it (the preemptible / non-preemptible switch);
        ``host`` is the request's Host header."""
        return None

    def status(self) -> dict:
        return {}

    def backend_ready(self, backend, wait_s: float) -> bool:
        """Wait up to ``wait_s`` for a backend still starting (the deployment
        opens the door before the ISA viewer is up); False: it is not."""
        return True

    def backend_is_ours(self, sock) -> bool:
        """Whether ``sock``, the door's new connection to a backend, reached the backend itself, checked before each
        request is sent: a self-host install's backend may exit and another user's program take its port before
        backend_ready knows. A container whose every program is the deployment's needs no check."""
        return True

    def update_settings(self, body: dict) -> dict:
        raise ValueError("settings are not adjustable here")

    def delete_saved(self, body: dict) -> dict:
        raise ValueError("there is no saved copy here")

    def delete_kernels(self, body: dict) -> dict:
        """The owner's delete of named kernels from a shared workspace (a self-host install's)."""
        raise ValueError("kernels are not deleted here")

    def starting_kernels(self, body: dict) -> dict:
        """The owner's install of starting kernels into a shared workspace (a self-host install's)."""
        raise ValueError("starting kernels are not installed here")

    def prepare_person(self, person: str) -> None:
        """Build a new person's starting kernels before their first visit (a self-host install's
        serve does, kernelgod.py:Supervisor.prepare_person); called on a thread of its own."""

    def release(self, body: dict) -> dict:
        raise ValueError("nothing to release here")

    def remove_person_workspace(self, person: str, erase: "str | None" = None) -> dict:
        """The owner's removal of one person's workspace at the serve (``person`` is an id the
        door's registry holds); the person stays in the registry, so a new code brings them back
        to an empty workspace. With ``erase`` ("reset" or "delete", door_erase.py) every mark the serve
        keeps of the person goes too, a person with no workspace answers removed, and after a delete
        the serve refuses the id."""
        raise ValueError("workspaces are not removed here")

    def person_homes(self) -> "list[str] | None":
        """The person ids the serve keeps a workspace for, or None when it cannot say now."""
        return []

    def person_workspaces(self, body: dict) -> dict:
        """The owner's workspace listing or personal-retention settings, when supported."""
        return {"ok": False, "code": "workspaces_unavailable"}

    def revoke_agents(self, person: str) -> "list[str]":
        """Revoke every agent token whose owner is ``guest-<person>``, before a delete forgets them (door_erase.py),
        and return their ids: the next start refuses an agent owned by nobody it knows, and a token of a person
        who is gone must open nothing, a copy in an old backup included."""
        return []
