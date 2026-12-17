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
from . import assemble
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
    it: an older launch, older Python, or what the person has since turned off (``KSCOPE_LAUNCH=off``). A file written
    since this run started from the very files this run built is another process's of the same program (a run on several
    GPUs, or a fork), so it stays, and neither drops the other's launch. A run that records no launch (``launches``
    False) never keeps a file that holds one. Any other file at a kernel's name is not the tool's own, one another program
    wrote since this run started or one that holds no bundle of that kernel, and it is never overwritten: the bundle goes
    under the next free name, ``<subject>.<cubin sha12>.2.tar.gz`` and on, and the report says so. A launch goes only
    into a file as this run wrote or kept it, never into one another program has written since. The kernel's launch goes
    into the same file when it arrives. A bundle holds one launch, so another launch of the kernel gets a file of its own
    beside it, ``<file>.<record id12>.tar.gz``, which is this run's only when its contents say so. A person hands these
    files on, so they leave out this computer's name and the DSL's environment variables, which any other bundle carries."""

    #: how many names after its own a kernel's bundle may take, beside files that are not the tool's
    SPARE_NAMES = 8

    def __init__(self, path: str, launches: bool = True):
        self.path = os.path.abspath(os.path.expanduser(path))
        self._launches = launches            # whether this run records launches, when no runtime says
        #: the runtime whose launch recorder says whether this run records launches (cli.py sets it). It is asked when a
        #: file is first placed, not at start, because the person's script may set KSCOPE_LAUNCH before its first launch.
        self.runtime = None
        self.started_ns = time.time_ns()     # a fork shares it, so its files count as this run's
        self.names: dict[str, str] = {}      # a kernel's own file name -> the file its bundle is in, that or one beside it
        self.made: dict[str, str] = {}       # file -> the digest of the files this run built for it (_contents)
        self.files: dict[str, str] = {}     # what this run's kernels are in, in the order they came: file -> "wrote" or "kept"
        self.stamps: dict[str, tuple] = {}  # file -> what it was when this run wrote it, so another run's write shows

    def __repr__(self) -> str:
        return f"TarSink({self.path})"

    @property
    def launches(self) -> bool:
        """Whether this run records launches: the runtime's launch recorder says, else the ``launches`` it was made with."""
        return self._launches if self.runtime is None else self.runtime.launches is not None

    @property
    def where(self) -> str:
        return self.path

    def _file(self, subject: str, cubin_sha256: str) -> str:
        return os.path.join(self.path, f"{subject}.{cubin_sha256[:12]}.tar.gz")

    def deliver(self, files: Mapping[str, bytes]) -> dict:
        m = json.loads(files["bundle.json"])
        for key in ("host", "env"):
            m["producer"].pop(key, None)
        name = out = self._file(m["subject"], m["cubin"]["sha256"])
        try:
            os.makedirs(self.path, exist_ok=True)
            with _one_writer(self.path):
                if name in self.names:
                    return {"ok": True, "path": self.names[name], "existing": True}
                mine = {**files, "bundle.json": (json.dumps(m, indent=1) + "\n").encode()}
                made = _contents(mine)
                out, kept = self._place(name, m, made, mine)
                self.names[name], self.made[out] = out, made
                if kept:
                    self.files[out], self.stamps[out] = "kept", _stamp(out)
                    return {"ok": True, "path": out, "existing": True}
        except OSError as e:
            raise SinkError(f"cannot write {out} ({e.strerror or type(e).__name__})") from None
        return {"ok": True, "path": out}

    def _place(self, name: str, m: Mapping, made: str, files: Mapping[str, bytes]) -> tuple[str, bool]:
        """Put this run's bundle (``files``) of the kernel ``m`` describes in place, and say where, ``(file, kept)``. Its
        own name when no file is there, or when an earlier run left this kernel's bundle there, which is written anew; it
        is kept as it is when another process of this program has written there since this run started from the very
        files this run built. Any other file there is not the tool's own, so it is never overwritten, and the bundle goes
        under the next free name instead."""
        stem = name[:-len(".tar.gz")]
        for out in [name] + [f"{stem}.{i}.tar.gz" for i in range(2, 2 + self.SPARE_NAMES)]:
            stamp = _stamp(out)
            if stamp is None:
                try:
                    self._put(out, files, new=True)
                    return out, False
                except FileExistsError:
                    pass        # a file appeared at this name since it was looked at, so it is looked at again below
            elif stamp[1] < self.started_ns and self._holds_kernel(out, m):
                self._put(out, files)
                return out, False
            if self._ours_since_start(out, made):
                return out, True
        raise SinkError(f"cannot write {name}: files that are not this tool's are at that name and the {self.SPARE_NAMES} "
                        "after it, and this run never overwrites one; move them away and run again")

    @staticmethod
    def _holds_kernel(out: str, m: Mapping) -> bool:
        """Whether ``out`` holds a bundle of the kernel ``m`` describes, as an earlier run of this tool, or another
        process of this one, leaves one."""
        try:
            held = json.loads(B.read_bundle_files(out)["bundle.json"])
            return held["subject"] == m["subject"] and held["cubin"]["sha256"] == m["cubin"]["sha256"]
        except (B.BundleError, OSError, KeyError, TypeError, ValueError):
            return False

    def _ours_since_start(self, out: str, made: str | None, record: Mapping | None = None) -> bool:
        """Whether ``out`` was written since this run started from the very files this run built (``made``), as another
        process of this program writes it: with ``record``, that launch's file beside the kernel's, and without, the
        kernel's file, holding no launch when this run records none. A file another program wrote from other files is not."""
        from .launch_schema import record_id
        stamp = _stamp(out)
        if stamp is None or stamp[1] < self.started_ns:
            return False
        try:
            held = B.read_bundle_files(out)
            launch = json.loads(held["launch.json"]) if "launch.json" in held else None
            if record is not None and (launch is None or record_id(launch) != record_id(record)):
                return False
            # inside the handler: a readable archive another program wrote, with no bundle.json, is not this run's
            same_build = _contents(held) == made
        except (B.BundleError, OSError, KeyError, TypeError, ValueError, AttributeError):
            return False
        if record is None and launch is not None and not self.launches:
            return False                       # another run's launch, which this run would hand on as its own
        return _stamp(out) == stamp and same_build

    def _put(self, out: str, files: Mapping[str, bytes], new: bool = False) -> None:
        """Write ``out`` whole. The bundle is written first at a random temporary name in the same folder and then put
        in place, so a run killed midway never leaves a cut-off archive at the kernel's name, except on a file system
        without hard links: there a free name is written through the file the run creates at it, so a run killed while
        it copies can leave a cut-off archive at a name that held no file, which the next run passes over. A name the
        run takes as ``new`` is claimed only while no file is there, which fails with FileExistsError when one has
        appeared meanwhile, so the person's own file is never replaced, and it counts as the run's own only while it
        still holds the run's file. Only a file the run has already established as its own is replaced. A bundle the
        validator refuses changes nothing."""
        whole = os.path.join(self.path, f".{secrets.token_hex(4)}.partial.tar.gz")
        created = moved = False
        try:
            B.write_bundle(whole, files)       # FileExistsError when another file has that name, which then stays
            created = True
            if not new:
                os.replace(whole, out)
                moved = True
                stamp = _stamp(out)
            else:
                mine = os.lstat(whole)
                try:
                    os.link(whole, out)        # FileExistsError when a file has appeared at out meanwhile
                except FileExistsError:
                    raise
                except OSError:
                    # A file system without hard links, such as a USB drive's: claim the free name (FileExistsError
                    # again when it is taken) and write the staged archive through that one descriptor, so no file
                    # another program puts at the name can be replaced. A write that fails removes only the file this
                    # run made there.
                    # O_BINARY: Windows opens a descriptor in text mode otherwise, and its C runtime would turn each
                    # 0x0A byte of the archive into 0x0D 0x0A
                    fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
                    mine = os.fstat(fd)
                    try:
                        with os.fdopen(fd, "wb") as dst, open(whole, "rb") as src:    # dst first: it closes fd
                            dst.write(src.read())
                            dst.flush()
                            os.fsync(dst.fileno())
                    except BaseException:
                        with contextlib.suppress(OSError):
                            now = os.lstat(out)
                            if (now.st_dev, now.st_ino) == (mine.st_dev, mine.st_ino):
                                os.unlink(out)
                        raise
                # another program can replace the name once it holds the bundle; then the file there is not this run's
                stamp = _own_stamp(out, mine)
        finally:
            # only this run's own copy, and never once it has moved: a file at that name then is another program's
            if created and not moved:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(whole)
        self.files[out] = "wrote"
        self.stamps[out] = stamp

    def deliver_launch(self, record: Mapping, files: Mapping[str, bytes]) -> dict:
        """Put one launch into its kernel's file, or into a file of its own when that one holds another launch."""
        from .launch_schema import content_paths, record_id
        record = {**record, "captured": {k: v for k, v in record["captured"].items() if k != "host"}}
        name = self._file(record["subject"], record["cubin_sha256"])
        out = self.names.get(name, name)
        new = False                                  # whether the launch takes a name no file had when it was looked at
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
                if theirs and ("launch" not in m or _contents(held) != self.made.get(out)):
                    raise SinkError(f"cannot add the launch to {out}: another program wrote that file since this run did")
                if "launch" in m:
                    first = json.loads(held["launch.json"])
                    if record_id(first) == record_id(record):
                        return {"ok": True, "path": out, "existing": True}
                    for path in content_paths(first):
                        held.pop(path, None)
                    made, out = self.made.get(out), f"{out[:-len('.tar.gz')]}.{record_id(record)[:12]}.tar.gz"
                    stamp = _stamp(out)
                    # this run's file of this launch as it left it, or the same launch's file a rank of this program wrote
                    if (out in self.files and stamp == self.stamps.get(out)) or self._ours_since_start(out, made, record):
                        self.files.setdefault(out, "kept")
                        self.stamps[out] = stamp
                        return {"ok": True, "path": out, "existing": True}
                    # an earlier run's file of this kernel is written anew; any other is not the tool's, and stays
                    if stamp is not None and not (stamp[1] < self.started_ns and self._holds_kernel(out, m)):
                        raise SinkError(f"cannot write the launch to {out}: another program wrote that file, and this run "
                                        "never overwrites a file that is not its own")
                    new = stamp is None
                held["launch.json"] = (json.dumps(record, indent=1, sort_keys=True) + "\n").encode()
                m["launch"] = {"path": "launch.json", "sha256": B.sha256(held["launch.json"])}
                held.update(files)
                held["bundle.json"] = (json.dumps(m, indent=1) + "\n").encode()
                try:
                    self._put(out, held, new=new)
                except FileExistsError:
                    raise SinkError(f"cannot write the launch to {out}: another program wrote that file while this run "
                                    "wrote it, and this run never overwrites a file that is not its own") from None
        except OSError as e:
            raise SinkError(f"cannot add the launch to {out} ({e.strerror or type(e).__name__})") from None
        return {"ok": True, "path": out}

    def report(self) -> list[str]:
        """One line for each file this run's kernels are in, its name and what it holds, one for each file at a kernel's
        name that is not the tool's, and one on the paths they carry."""
        lines, home, has_home = [], os.path.expanduser("~"), False
        for out, how in self.files.items():
            try:
                held = B.read_bundle_files(out)
                m = json.loads(held["bundle.json"])
            except (B.BundleError, OSError, KeyError, ValueError) as e:
                lines.append(f"{how} {out}, but it cannot be read ({e}): move it away and run again to write it anew")
                continue
            has_home = has_home or len(home) > 1 and any(home.encode() in data for data in held.values())
            if how == "kept" and "launch" in m and not self.launches:
                lines.append(f"kept {out}, but another run of this program has since put its launch in it, and this run "
                             "recorded none: look at it before you share it")
                continue
            holds = [f"the cubin ({m['arch']})"] + ["its PTX"] * ("ptx" in m)
            for key, what in (("ir", "compiler stage"), ("sources", "source file"), ("library", "library file")):
                holds += _counted(len(m.get(key, ())), what)
            holds += _counted(int("launch" in m), "recorded launch")
            holds += _counted(sum(p.startswith("launch/") for p in held), "input buffer")
            lines.append(f"{how} {out}: {', '.join(holds)}")
        for name, out in self.names.items():
            if out == name:
                continue
            # the ranks of one run whose builds differ by a byte (a path, a time stamp) each take a name of their own
            try:
                ours = json.loads(B.read_bundle_files(out)["bundle.json"])
            except (B.BundleError, OSError, KeyError, ValueError):
                ours = None
            whose = ("another process's build of this kernel" if ours is not None and self._holds_kernel(name, ours)
                     else "another program's file")
            lines.append(f"{name} is {whose}, so this run left it as it was and wrote {os.path.basename(out)} beside it")
        if any("cannot be read" not in line for line in lines):
            lines.append("they hold the full paths of your files" + (f", your home folder {home} among them" if has_home else "")
                         + ": look before you share one")
        return lines


def _contents(files: Mapping[str, bytes]) -> str:
    """A digest of a bundle's files without its launch and without what differs between the processes of one run for one
    build (assemble.build_identity): two processes of one program build the same one."""
    identity = assemble.build_identity(json.loads(files["bundle.json"]))
    h = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for p in sorted(files):
        if p not in ("bundle.json", "launch.json") and not p.startswith("launch/"):
            h.update(p.encode() + b"\0" + hashlib.sha256(files[p]).digest())
    return h.hexdigest()


def _stamp(path: str) -> tuple | None:
    """(inode, last written, size): what tells one write of ``path`` from another, since every write replaces the file,
    or None when there is no file. Not the change time, which a file sync or a virus scanner moves without a write."""
    try:
        st = os.lstat(path)                    # a dangling symlink is a file there, not a free name
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


#: a stamp no file has, not even a missing one (whose stamp is None)
_NOT_OURS = ("not this run's file",)


def _own_stamp(path: str, mine: os.stat_result) -> tuple:
    """The stamp of ``path`` while it is still the file ``mine`` describes, else _NOT_OURS, which matches no file, so
    a file another program put there, or its absence once that program removes it, is never taken as this run's. The
    same file has the same device and inode, or, where a file system numbers each name of a
    hard link apart (sshfs, a CIFS mount with noserverino), the same size and last write."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return _NOT_OURS
    if not (os.path.samestat(st, mine) or (st.st_size, st.st_mtime_ns) == (mine.st_size, mine.st_mtime_ns)):
        return _NOT_OURS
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
