"""Where bundles go: KernelScope over HTTPS, or local files (contract §4, §5).

:class:`HttpSink` posts to ``<KSCOPE_URL>/api/import_binary``: inline up to
:data:`MAX_INLINE_BYTES`, else in :data:`CHUNK_BYTES` chunks then a commit, every body under the
gateway's 8 MiB cap. :class:`DirSink` writes ``<subject>.<cubin sha12>`` directories atomically, and
:class:`TarSink` one ``.tar.gz`` for each kernel, which the page's Import cubin takes.
All deliver launch records (docs §8.4). Credentials: HTTP Basic from a chmod-600 file
(``KSCOPE_AUTH``); its contents, the header and the URL path (the gateway's secret prefix) never
appear in a message, only ``scheme://host:port``.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import ipaddress
import json
import os
import secrets
import socket
import ssl
import stat
import time
import urllib.parse
from typing import Mapping

from . import __version__
from . import bundle as B

GATEWAY_BODY_CAP = 8 << 20
#: the largest inline ``.tar.gz`` (its base64 and JSON under the 8 MiB cap; the serve refuses
#: over the same constant)
MAX_INLINE_BYTES = B.INLINE_MAX_BYTES
CHUNK_BYTES = 4 << 20
OP_PATH = "/api/import_binary"
LAUNCH_PATH = "/api/import_launch"


def verdict_words(reply) -> str:
    """The import's verdict from a serve's reply in a few words: ``verified``, or ``unverified:``
    and why; "" when the reply carries none (a directory sink, an older serve)."""
    v = reply.get("verdict") if isinstance(reply, dict) else None
    if not isinstance(v, dict) or v.get("state") not in ("verified", "unverified"):
        return ""
    if v["state"] == "verified":
        return "verified"
    return "unverified: " + str(v.get("why") or "not verified here")[:200]


class SinkError(RuntimeError):
    """A failed delivery, safe to print; ``code`` is the serve's refusal code when given."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


# credentials
def read_auth(path: str) -> tuple[str, str]:
    """``(user, password)`` from a private file: ``user:password`` or ``GW_USER=`` / ``GW_PASS=``."""
    path = os.path.expanduser(path)
    try:
        st = os.stat(path)
    except OSError as e:
        raise SinkError(f"KSCOPE_AUTH file {path} cannot be read "
                        f"({e.strerror or type(e).__name__})") from None
    if os.name == "posix" and st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SinkError(f"KSCOPE_AUTH file {path} is readable by group or others; "
                        "run chmod 600 on it")
    try:
        with open(path, encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh.read(65536).splitlines()]
    except (OSError, UnicodeDecodeError) as e:
        raise SinkError(f"KSCOPE_AUTH file {path} cannot be read ({type(e).__name__})") from None
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    kv = {}
    for ln in lines:
        k, sep, v = ln.partition("=")
        if sep and k.strip() in ("GW_USER", "GW_PASS"):
            kv[k.strip()] = v.strip().strip("'\"")
    if "GW_USER" in kv and "GW_PASS" in kv:
        return kv["GW_USER"], kv["GW_PASS"]
    for ln in lines:
        user, sep, pw = ln.partition(":")
        if sep and user and pw and "=" not in user:
            return user, pw
    raise SinkError(f"KSCOPE_AUTH file {path} holds neither a user:password line "
                    "nor GW_USER=/GW_PASS= lines")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# the HTTPS sink
class HttpSink:
    """POST bundles to a serve, directly or via the gateway (``url``: the app base). https is
    required off loopback; ``ca`` verifies against a certificate file, ``pin`` checks the
    certificate's SHA-256 fingerprint before a byte is sent."""

    def __init__(self, url: str, *, auth: str | None = None, ca: str | None = None,
                 pin: str | None = None, timeout: float = 120.0):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("https", "http") or not u.hostname:
            raise SinkError("KSCOPE_URL must look like https://host[:port]/prefix/lineinfo")
        if u.username or u.password:
            raise SinkError("KSCOPE_URL must not carry credentials; put them in the "
                            "KSCOPE_AUTH file")
        if u.scheme == "http" and not _is_loopback(u.hostname):
            raise SinkError("KSCOPE_URL uses plain http to a host that is not loopback; "
                            "use https")
        if u.query or u.fragment:
            raise SinkError("KSCOPE_URL must not have a query or a fragment")
        self.scheme, self.host = u.scheme, u.hostname
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.base_path = u.path.rstrip("/")
        self.path = self.base_path + OP_PATH
        self.launch_path = self.base_path + LAUNCH_PATH
        self.timeout = timeout
        self._auth = None
        # never shown: the path's segments (one is the secret prefix) and the login
        self._secrets = {seg for seg in u.path.split("/") if len(seg) >= 4
                         and seg not in ("lineinfo", "kernelscope", "api")}
        if auth:
            user, pw = read_auth(auth)
            self._auth = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
            self._secrets |= {pw, self._auth.split()[1]}
        self.pin = None
        if pin:
            p = pin.replace(":", "").strip().lower()
            if len(p) != 64 or any(c not in "0123456789abcdef" for c in p):
                raise SinkError("KSCOPE_PIN must be a SHA-256 fingerprint (64 hex digits)")
            self.pin = p
        self._ctx = None
        if self.scheme == "https":
            if self.pin:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE      # the pin is the check
            else:
                try:
                    # host names are checked too (the gateway's cert names its IP in SAN)
                    ctx = ssl.create_default_context(
                        cafile=os.path.expanduser(ca) if ca else None)
                except (OSError, ssl.SSLError) as e:
                    raise SinkError(f"KSCOPE_CA {ca} cannot be loaded "
                                    f"({getattr(e, 'strerror', None) or type(e).__name__})") from None
            self._ctx = ctx

    def __repr__(self) -> str:
        return f"HttpSink({self.where})"

    @property
    def where(self) -> str:
        """Where bundles go, without the path (it holds the secret prefix)."""
        return f"{self.scheme}://{self.host}:{self.port}"

    def _scrub(self, text: str) -> str:
        """Server text with every secret blanked (an error may echo the request path)."""
        for sec in sorted(self._secrets, key=len, reverse=True):
            text = text.replace(sec, "…")
        return text

    def _post(self, payload: Mapping, path: str | None = None, what: str = "bundle",
              max_reply: int = 1 << 20) -> dict:
        body = json.dumps(payload, separators=(",", ":")).encode()
        if len(body) > GATEWAY_BODY_CAP:
            raise SinkError(f"a request body of {len(body)} bytes is over the gateway cap")
        if self.scheme == "https":
            conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout,
                                               context=self._ctx)
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            try:
                conn.connect()
            except ssl.SSLError as e:
                raise SinkError(f"TLS to {self.where} failed ({e.reason or type(e).__name__}); "
                                "set KSCOPE_CA to the server's certificate or KSCOPE_PIN "
                                "to its SHA-256 fingerprint") from None
            except (OSError, socket.timeout) as e:
                raise SinkError(f"cannot connect to {self.where} "
                                f"({e.strerror or type(e).__name__})") from None
            if self.pin:
                der = conn.sock.getpeercert(binary_form=True) or b""
                got = hashlib.sha256(der).hexdigest()
                if got != self.pin:
                    raise SinkError(f"the certificate of {self.where} has SHA-256 {got}, "
                                    "not the pinned one; nothing was sent")
            # the serve's call log files a kscope-* client under transport cli
            headers = {"Content-Type": "application/json",
                       "Content-Length": str(len(body)),
                       "User-Agent": "kscope-capture/" + __version__}
            if self._auth:
                headers["Authorization"] = self._auth
            try:
                conn.request("POST", path or self.path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read(max_reply)
            except (OSError, http.client.HTTPException, socket.timeout) as e:
                raise SinkError(f"POST to {self.where} failed ({type(e).__name__})") from None
        finally:
            conn.close()
        try:
            reply = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            reply = None
        if resp.status == 401:
            raise SinkError(f"{self.where} refused the login (HTTP 401); check KSCOPE_AUTH")
        if not isinstance(reply, dict):
            raise SinkError(f"{self.where} answered HTTP {resp.status} with no JSON reply")
        if resp.status != 200 or reply.get("ok") is False:
            err = reply.get("error") or reply.get("code") or f"HTTP {resp.status}"
            stage = reply.get("stage")
            code = reply.get("code")
            if not isinstance(code, str) or len(code) > 64:
                code = "busy" if resp.status in (409, 429, 503) else None
            raise SinkError(self._scrub(f"{self.where} refused the {what}"
                                        + (f" at {str(stage)[:40]}" if stage else "")
                                        + f": {str(err)[:300]}"), code=code)
        return reply

    def call_op(self, op: str, body: Mapping, *, what: str, max_reply: int = 1 << 20) -> dict:
        """POST ``body`` to ``/api/<op>`` and return the reply; :class:`SinkError` on a refusal."""
        return self._post(body, f"{self.base_path}/api/{op}", what, max_reply)

    def deliver_launch(self, record: Mapping, files: Mapping[str, bytes]) -> dict:
        """POST one launch record to ``/api/import_launch`` (§8.4); at most 2 MiB, one request."""
        payload = {"subject": record["subject"], "launch": record,
                   "files": {p: base64.b64encode(d).decode() for p, d in files.items()}}
        return self._post(payload, self.launch_path, "launch")

    def deliver(self, files: Mapping[str, bytes]) -> dict:
        data = B.tar_bytes(files)
        # the subject up front queues the import on its artifact's lane behind SASS edits (§5)
        try:
            subject = json.loads(files["bundle.json"])["subject"]
        except (KeyError, TypeError, ValueError):
            subject = None
        hint = {"subject": subject} if isinstance(subject, str) else {}
        if len(data) <= MAX_INLINE_BYTES:
            return self._post({"bundle_b64": base64.b64encode(data).decode(), **hint})
        upload = secrets.token_hex(16)
        n = (len(data) + CHUNK_BYTES - 1) // CHUNK_BYTES
        for seq in range(n):
            chunk = data[seq * CHUNK_BYTES:(seq + 1) * CHUNK_BYTES]
            self._post({"upload": upload, "seq": seq,
                        "data_b64": base64.b64encode(chunk).decode(),
                        "last": seq == n - 1})
        return self._post({"upload": upload, "commit": True, **hint})


# the directory sink
class DirSink:
    """Write each bundle as ``<dir>/<subject>.<cubin sha12>/`` atomically; existing ones stay."""

    def __init__(self, path: str):
        self.path = os.path.abspath(os.path.expanduser(path))

    def __repr__(self) -> str:
        return f"DirSink({self.path})"

    @property
    def where(self) -> str:
        return self.path

    def deliver(self, files: Mapping[str, bytes]) -> dict:
        m = json.loads(files["bundle.json"])
        name = f"{m['subject']}.{m['cubin']['sha256'][:12]}"
        out = os.path.join(self.path, name)
        try:
            os.makedirs(self.path, exist_ok=True)
            if os.path.lexists(out):
                return {"ok": True, "path": out, "existing": True}
            B.write_bundle(out, files)
        except FileExistsError:
            return {"ok": True, "path": out, "existing": True}
        except OSError as e:
            if os.path.isdir(out):     # a racing writer in another process won
                return {"ok": True, "path": out, "existing": True}
            raise SinkError(f"cannot write the bundle under {self.path} "
                            f"({e.strerror or type(e).__name__})") from None
        return {"ok": True, "path": out}

    def deliver_launch(self, record: Mapping, files: Mapping[str, bytes]) -> dict:
        """Write one launch as ``<dir>/<launch_dir_name>/`` (``launch.json`` + content), atomically."""
        from .launch_schema import validate_launch
        validate_launch(record, files)
        out = os.path.join(self.path, launch_dir_name(record))
        tree = {"launch.json": (json.dumps(record, indent=1, sort_keys=True) + "\n").encode()}
        tree.update(files)
        try:
            os.makedirs(self.path, exist_ok=True)
            if os.path.lexists(out):
                return {"ok": True, "path": out, "existing": True}
            B._write_tree(out, tree)
        except OSError as e:
            if os.path.isdir(out):
                return {"ok": True, "path": out, "existing": True}
            raise SinkError(f"cannot write the launch under {self.path} "
                            f"({e.strerror or type(e).__name__})") from None
        return {"ok": True, "path": out}


class TarSink:
    """Write each bundle as ``<dir>/<subject>.<cubin sha12>.tar.gz``, one file that the page's Import cubin takes.
    Each run writes its kernels' files anew, so a file holds what the last run captured and nothing an earlier run left in
    it: an older launch, older Python, or what the person has since turned off (``KSCOPE_LAUNCH=off``). A file
    written since this run started is another process's of the same program (a run on several GPUs, or a fork), so it
    stays, and neither drops the other's launch. A launch goes only into a file as this run wrote or kept it, never into
    one another program has written since. The kernel's launch goes into the same file when it arrives. A bundle holds one launch, so another launch of the kernel
    gets a file of its own, ``<subject>.<cubin sha12>.<record id12>.tar.gz``. A person hands these files on, so they
    leave out this computer's name and the DSL's environment variables, which any other bundle carries."""

    def __init__(self, path: str):
        self.path = os.path.abspath(os.path.expanduser(path))
        self.started_ns = time.time_ns()     # a fork shares it, so its files count as this run's
        self.files: dict[str, str] = {}     # what this run's kernels are in, in the order they came: file -> "wrote" or "kept"
        self.stamps: dict[str, tuple] = {}  # file -> what it was when this run wrote it, so another run's write shows

    def __repr__(self) -> str:
        return f"TarSink({self.path})"

    @property
    def where(self) -> str:
        return self.path

    def _file(self, subject: str, cubin_sha256: str) -> str:
        return os.path.join(self.path, f"{subject}.{cubin_sha256[:12]}.tar.gz")

    def deliver(self, files: Mapping[str, bytes]) -> dict:
        m = json.loads(files["bundle.json"])
        for key in ("host", "env"):
            m["producer"].pop(key, None)
        out = self._file(m["subject"], m["cubin"]["sha256"])
        try:
            os.makedirs(self.path, exist_ok=True)
            with _one_writer(self.path):
                if out in self.files:
                    return {"ok": True, "path": out, "existing": True}
                if self._since_start(out):
                    self.files[out], self.stamps[out] = "kept", _stamp(out)
                    return {"ok": True, "path": out, "existing": True}
                self._put(out, {**files, "bundle.json": (json.dumps(m, indent=1) + "\n").encode()})
        except OSError as e:
            raise SinkError(f"cannot write {out} ({e.strerror or type(e).__name__})") from None
        return {"ok": True, "path": out}

    def _since_start(self, out: str) -> bool:
        """Whether ``out`` was written since this run started, by another process of the same program."""
        stamp = _stamp(out)
        return stamp is not None and stamp[1] >= self.started_ns

    def _put(self, out: str, files: Mapping[str, bytes]) -> None:
        """Write ``out`` whole, in place of one already there. A bundle the validator refuses changes nothing."""
        whole = os.path.join(self.path, f".{secrets.token_hex(4)}.partial.tar.gz")
        try:
            B.write_bundle(whole, files)
            os.replace(whole, out)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(whole)
        self.files[out] = "wrote"
        self.stamps[out] = _stamp(out)

    def deliver_launch(self, record: Mapping, files: Mapping[str, bytes]) -> dict:
        """Put one launch into its kernel's file, or into a file of its own when that one holds another launch."""
        from .launch_schema import content_paths, record_id
        record = {**record, "captured": {k: v for k, v in record["captured"].items() if k != "host"}}
        out = self._file(record["subject"], record["cubin_sha256"])
        try:
            with _one_writer(self.path):
                before = _stamp(out)
                held = B.read_bundle_files(out)
                if _stamp(out) != before:             # written while it was read, where the folder cannot be locked
                    raise SinkError(f"cannot add the launch to {out}: another program wrote that file while this run read it")
                # Another process wrote the file since this run did: a rank of this program, or another program, whose file
                # may hold what this run turned off. The launch never goes into that file, only beside it.
                theirs = before != self.stamps.get(out)
                m = json.loads(held["bundle.json"])
                if theirs and "launch" not in m:
                    raise SinkError(f"cannot add the launch to {out}: another program wrote that file since this run did")
                if "launch" in m:
                    first = json.loads(held["launch.json"])
                    if record_id(first) == record_id(record):
                        return {"ok": True, "path": out, "existing": True}
                    for path in content_paths(first):
                        held.pop(path, None)
                    out = f"{out[:-len('.tar.gz')]}.{record_id(record)[:12]}.tar.gz"
                    if out in self.files or self._since_start(out):
                        self.files.setdefault(out, "kept")
                        return {"ok": True, "path": out, "existing": True}
                held["launch.json"] = (json.dumps(record, indent=1, sort_keys=True) + "\n").encode()
                m["launch"] = {"path": "launch.json", "sha256": B.sha256(held["launch.json"])}
                held.update(files)
                held["bundle.json"] = (json.dumps(m, indent=1) + "\n").encode()
                self._put(out, held)
        except OSError as e:
            raise SinkError(f"cannot add the launch to {out} ({e.strerror or type(e).__name__})") from None
        return {"ok": True, "path": out}

    def report(self) -> list[str]:
        """One line for each file this run's kernels are in, its name and what it holds, and one on the paths they carry."""
        lines, home, has_home = [], os.path.expanduser("~"), False
        for out, how in self.files.items():
            try:
                held = B.read_bundle_files(out)
                m = json.loads(held["bundle.json"])
            except (B.BundleError, OSError, KeyError, ValueError) as e:
                lines.append(f"{how} {out}, but it cannot be read ({e}): run again to write it anew")
                continue
            holds = [f"the cubin ({m['arch']})"] + ["its PTX"] * ("ptx" in m)
            for key, what in (("ir", "compiler stage"), ("sources", "source file"), ("library", "library file")):
                holds += _counted(len(m.get(key, ())), what)
            holds += _counted(int("launch" in m), "recorded launch")
            holds += _counted(sum(p.startswith("launch/") for p in held), "input buffer")
            lines.append(f"{how} {out}: {', '.join(holds)}")
            has_home = has_home or len(home) > 1 and any(home.encode() in data for data in held.values())
        if any("cannot be read" not in line for line in lines):
            lines.append("they hold the full paths of your files" + (f", your home folder {home} among them" if has_home else "")
                         + ": look before you share one")
        return lines


def _stamp(path: str) -> tuple | None:
    """(inode, last written, size): what tells one write of ``path`` from another, since every write replaces the file,
    or None when there is no file. Not the change time, which a file sync or a virus scanner moves without a write."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


def _counted(n: int, what: str) -> list[str]:
    return [f"{n} {what}{'' if n == 1 else 's'}"] if n else []


@contextlib.contextmanager
def _one_writer(folder: str):
    """Hold ``folder`` against the other processes of one program (a run on several GPUs), so two that read a kernel's
    file before either adds its launch never drop one. A file system or a system without such locks goes on without."""
    try:
        import fcntl
    except ImportError:                        # Windows
        yield
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def launch_dir_name(record: Mapping) -> str:
    """``<subject>.<cubin sha12>.launch.<record id12>`` (the inbox tells it by ``launch.json``)."""
    from .launch_schema import record_id
    return f"{record['subject']}.{record['cubin_sha256'][:12]}.launch.{record_id(record)[:12]}"


def sink_from_env(env: Mapping[str, str] | None = None):
    """The sink ``KSCOPE_SINK`` (a directory, wins) or ``KSCOPE_URL`` names, or None."""
    env = os.environ if env is None else env
    if env.get("KSCOPE_SINK"):
        return DirSink(env["KSCOPE_SINK"])
    return http_sink_from_env(env)


def http_sink_from_env(env: Mapping[str, str] | None = None):
    """The :class:`HttpSink` for ``KSCOPE_URL`` (with ``KSCOPE_AUTH``, ``KSCOPE_CA``,
    ``KSCOPE_PIN``, ``KSCOPE_TIMEOUT``), or None when it is unset."""
    env = os.environ if env is None else env
    if env.get("KSCOPE_URL"):
        try:
            timeout = float(env.get("KSCOPE_TIMEOUT") or 120)
            if not 0 < timeout < 86400:
                raise ValueError
        except ValueError:
            raise SinkError("KSCOPE_TIMEOUT must be a number of seconds") from None
        return HttpSink(env["KSCOPE_URL"], auth=env.get("KSCOPE_AUTH") or None,
                        ca=env.get("KSCOPE_CA") or None, pin=env.get("KSCOPE_PIN") or None,
                        timeout=timeout)
    return None
