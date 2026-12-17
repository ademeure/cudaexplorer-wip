"""Serve environment, ISA viewer, zygote, and KernelScope serve startup mixin for app.Deployment."""
from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time


def _app():
    return sys.modules["app"]


class _AppServesMixin:
    """Process launch, health polling, and environment construction for the local serves."""

    def serve_env(self) -> dict:
        a = _app()
        env = dict(os.environ)
        env.pop("KG_STUDIO_TOKENS_JSON", None)    # the serves need none of the owner's
        env.pop(a.ENDPOINT_KEY_ENV, None)         # nor the endpoint key's value: they read its file
        if getattr(self, "endpoint_key", None) is not None:
            env["KSCOPE_ENDPOINT_KEY_FILE"] = a.ENDPOINT_KEY_FILE
        env.setdefault("KSCOPE_MCP_NOTES", a.MCP_NOTES)
        env["KSCOPE_DEPLOYMENT_NOTES_FILE"] = a.NOTES_FILE
        env.setdefault("KSCOPE_WEBUI_OVERLAY", f"{a.VOL}/overlay")
        env.setdefault("KSCOPE_FORK_CPUS", str(a.FORK_CPUS))
        if a.CPU_ONLY:      # no KernelBox to reach, even from a Secret a GPU install left behind
            for k in [k for k in env if k.startswith(a.KBOX_CLIENT_PREFIX)] + ["KSCOPE_KBOX_TOKEN_NAME"]:
                env.pop(k, None)
        elif a.kbox_url_pending(env.get("KBOX_MCP_URL")):
            env["KBOX_MCP_CONFIG_DIR"] = a.KBOX_URL_DIR
        return env

    def watch_kbox_url_if_pending(self) -> None:
        a = _app()
        if a.CPU_ONLY:
            return
        if a.kbox_url_pending(os.environ.get("KBOX_MCP_URL")):
            self.boot["kbox_url"] = "placeholder at start: asking Modal"

            def go():
                url = a.watch_kbox_url(self.stop)
                if url:
                    self.boot["kbox_url"] = "learnt after the start"
            threading.Thread(target=go, name="studio-kbox-url", daemon=True).start()

    def start_viewer(self, wait: bool = True) -> None:
        a = _app()
        self._viewer_t0 = time.time()
        self.viewer_up.clear()
        self.boot.pop("viewer_s", None)
        logs = a.Path("/tmp/kg-logs")
        logs.mkdir(exist_ok=True)
        self.procs["viewer"] = a.subprocess.Popen(
            [sys.executable, "serve.py", "--corpus", "auto", "--corpus-expected", "0",
             "--host", "127.0.0.1", "--port", "8765"], cwd=f"{a.R}/sass-isa/viewer", env=self.serve_env(),
            stdout=open(logs / "viewer.log", "ab"), stderr=a.subprocess.STDOUT)
        if wait:
            self.wait_viewer()

    def wait_viewer(self) -> None:
        self._wait_up("viewer", "http://127.0.0.1:8765/")
        self.boot["viewer_s"] = round(time.time() - self._viewer_t0, 2)
        self.viewer_up.set()

    def _watch_viewer(self) -> None:
        a = _app()
        for n in range(1, a.VIEWER_TRIES + 1):
            try:
                self.wait_viewer()
                return
            except Exception as exc:               # noqa: BLE001 — KernelScope serves on
                self.boot["viewer_error"] = f"start {n}: {exc}"[:300]
                print(f"[studio] viewer, start {n}: {exc}", flush=True)
            p = self.procs.get("viewer")
            if p is not None and p.poll() is None:
                p.kill()
            if n < a.VIEWER_TRIES:
                self.start_viewer(wait=False)
        self.viewer_failed = self.boot["viewer_error"]

    def _ensure_viewer(self) -> None:
        a = _app()
        restart = not self.viewer_alive()
        if not restart and self.viewer_up.is_set():
            try:
                a.urllib.request.urlopen("http://127.0.0.1:8765/", timeout=2).read(1)
            except Exception:                      # noqa: BLE001 — alive, not answering
                restart = True
                self.procs["viewer"].kill()
        if restart:
            self.boot["viewer_restarted"] = "viewer" in self.procs
            self.start_viewer(wait=False)
        if not self.viewer_up.is_set():
            threading.Thread(target=self._watch_viewer, name="studio-viewer", daemon=True).start()

    def start_zygote(self, warm: bool) -> None:
        a = _app()
        logs = a.Path("/tmp/kg-logs")
        logs.mkdir(exist_ok=True)
        try:
            os.unlink(a.ZYGOTE_READY)
        except OSError:
            pass
        self._zygote_t0 = time.time()
        env = dict(self.serve_env(), KG_ZYGOTE_LAUNCHED=str(self._zygote_t0))
        # NumPy can start a BLAS thread for every visible host CPU during import.
        # Use the Studio reservation here. The start line supplies the workers' own environment.
        env.setdefault("OPENBLAS_NUM_THREADS", str(a.FORK_CPUS))
        self.procs["zygote"] = a.subprocess.Popen(
            [sys.executable, f"{a.HERE_IN_IMAGE}/kszygote.py", "--webui-state", a.STATE]
            + (["--warm"] if warm else []),
            cwd=f"{a.R}/studio/kernelscope", env=env, stdin=a.subprocess.PIPE,
            stdout=open(logs / "kscope.log", "ab"), stderr=a.subprocess.STDOUT)

    def wait_zygote(self, limit_s: float = 300) -> bool:
        a = _app()
        end = time.time() + limit_s
        p = self.procs.get("zygote")
        while p is not None and p.poll() is None and time.time() < end:
            if os.path.exists(a.ZYGOTE_READY):
                self.boot.setdefault("zygote_s", round(time.time() - self._zygote_t0, 2))
                return True
            time.sleep(0.05)
        return False

    def viewer_alive(self) -> bool:
        """Its process runs (it may still be starting: _watch_viewer sees it answer)."""
        p = self.procs.get("viewer")
        return p is not None and p.poll() is None

    def start_serves(self) -> None:
        a = _app()
        t = time.time()
        env = self.serve_env()
        actor_key = secrets.token_hex(32)
        self.actor_key = actor_key.encode()
        # Every agent is the owner's, the person the door signs the owner's page as (frontdoor.py:_proxy), so
        # the owner's page follows their agents, as on a self-host install (installer.py).
        agents = {aid: {"token": tok, "owner": "owner"} for aid, tok in self.tokens.agents.items()}
        # Only the authenticated front door supplies principals; no loopback-owner fallback.
        env.pop("KSCOPE_LOCAL_ACTOR", None)
        env.update({"KSCOPE_ACTOR_KEY": actor_key,
                    "KSCOPE_ACTOR_TOKENS_JSON": json.dumps({"agents": agents})})
        # The KernelBox agent the deployment Secret names (deploy.py:secret_env): the serve's own
        # calls go as that token itself and each user's as a sub-client of it
        # (serve/op_worker.py:_op_client), as on a self-host install. A token without sub-clients
        # ignores the sub-client ids, so KernelBox keys its calls on the token as before. A Secret
        # that names no agent (a bare token) sends every call as one client id of the serve's own,
        # because without one the serve and each of its workers would send their own
        # <hostname>-<ppid> and, under a token with sub-clients, could not read each other's runs.
        if not a.CPU_ONLY:                  # KernelBox's lane; a cpu-only serve has no KernelBox
            env["KBOX_MCP_POSTURE"] = env.get("KBOX_MCP_POSTURE", "trusted")
            if env.get("KSCOPE_KBOX_TOKEN_NAME", "").strip():
                env["KBOX_MCP_CLIENT_ID"] = env["KSCOPE_KBOX_TOKEN_NAME"].strip()
            else:
                env.setdefault("KBOX_MCP_CLIENT_ID", a.SERVE_CLIENT_ID)
        logs = a.Path("/tmp/kg-logs")
        logs.mkdir(exist_ok=True)
        argv = ["serve", "--host", "127.0.0.1", "--port", "8321",
                "--data", f"{a.STATE}/data", "--workdir", f"{a.STATE}/work"]
        cwd = f"{a.R}/studio/kernelscope"
        z = self.procs.pop("zygote", None)
        wrote = None
        if z is not None and z.poll() is None and z.stdin is not None:
            try:
                line = (json.dumps({"argv": argv, "env": env, "cwd": cwd}) + "\n").encode()
                wrote = time.time()                # before the write: the zygote reads after it
                z.stdin.write(line)
                z.stdin.close()
                self.procs["kscope"] = z
                self.boot["serve_from"] = "zygote"
            except OSError as exc:
                self.boot["zygote_error"] = f"its start line could not be written: {exc}"[:300]
                z = None
        else:   # a zygote that died early says so, or the fresh start looks like a choice
            if z is not None:
                self.boot["zygote_error"] = (f"it exited {z.returncode} before its start line"
                                             if z.poll() is not None else "it had no stdin")
            z = None
        # A live lane report requires the restored studio to handle an API
        # request. Asking for full status here would also wake KernelBox, even
        # for an ISA Viewer visit. The installer verifies full status separately.
        ready_url = "http://127.0.0.1:8321/api/lanes"
        if z is not None:
            try:
                self._wait_up("kscope", ready_url,
                              limit_s=a.ZYGOTE_LIMIT_S, poll_s=0.05)
            except RuntimeError as exc:             # exited, or stuck: the plain start
                self.boot["zygote_error"] = str(exc)[:300]
                print(f"[studio] the zygote's serve: {exc}; starting it plainly", flush=True)
                z.kill()
                z.wait()
                z = None
        if z is None:                               # the plain start
            self.boot["serve_from"] = "fresh"
            self.procs["kscope"] = a.subprocess.Popen(
                [sys.executable, "-m", "lineinfo_split.cli"] + argv, cwd=cwd, env=env,
                stdout=open(logs / "kscope.log", "ab"), stderr=a.subprocess.STDOUT)
            self._wait_up("kscope", ready_url, poll_s=0.05)
        self.boot["serves_s"] = round(time.time() - t, 2)
        if self.boot["serve_from"] == "zygote":
            self._serve_phases(t, wrote)

    def _serve_phases(self, began: float, wrote: "float | None") -> None:
        """The zygote's marks in seconds from its start line, with this step's start
        (serves_start) and the moment the line was written (line_written): a line written
        well before 0 waited that long for the zygote to finish getting ready."""
        try:
            with open(_app().ZYGOTE_TIMELINE) as f:
                marks = json.load(f)
            at = marks.pop("start_line")
            marks["serves_start"] = began
            if wrote is not None:
                marks["line_written"] = wrote
            self.boot["serve_phases"] = {k: round(v - at, 2) for k, v in
                                         sorted(marks.items(), key=lambda kv: kv[1])}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def _wait_up(self, name: str, url: str, limit_s: float = 300, poll_s: float = 0.25) -> None:
        a = _app()
        end = time.time() + limit_s
        while time.time() < end:
            if self.procs[name].poll() is not None:
                raise RuntimeError(f"{name} exited {self.procs[name].returncode}; see "
                                   f"/tmp/kg-logs/{name}.log")
            try:
                a.urllib.request.urlopen(url, timeout=5).read(1)
                return
            except Exception:                       # noqa: BLE001 — not up yet
                time.sleep(poll_s)
        raise RuntimeError(f"{name} did not come up in {limit_s:.0f} s")
