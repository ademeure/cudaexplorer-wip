#!/usr/bin/env python3
"""Install CUDA Explorer inside the chosen Modal environment.

Run uv run deploy.py from the root of the clone. This module runs inside the
installer image. Its workspace identity is provisioned by Modal.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import guard_policy                            # studio/cloud/guard_policy.py, beside this file

T_START = time.time()                          # this process's start: the front end ends here
R = Path(os.environ.get("KG_INSTALLER_ROOT") or "/opt/kernelgod")
PY_ROOT = R.parent / "kernelgod-py"            # its Python packages (cp312, with their .pyc)
BUNDLE = R.parent / "kernelgod-data" / "kbox_bundle"
KBOX_APP = "kernelbox"                         # fixed in kernelbox.modal_shared
KBOX_GPU_APP = "kernelbox-gpu"                 # KernelBox's GPU classes: kernelbox.gpu_app_state.GPU_APP_NAME
KBOX_ROUTER_READY = "[deploy] KBOX_ROUTER_READY"
KBOX_GPU_READY = "[deploy] KBOX_GPU_READY"
KBOX_GPU_FAILED = "[deploy] KBOX_GPU_FAILED"
KBOX_SECRET = "kbox-mcp-tokens"                # fixed in kernelbox.mcp.modal
# The address suffixes. A first install draws one for the studio (deploy.py init) and, with KernelBox, one
# for KernelBox's router. Each is kept in the record ("label_suffix" per studio, "kbox_label_suffix") and
# copied into that app's Secret under a key no container reads (the _COPY names), and each deploy is handed
# its own under the name its app reads at deploy only (the _ENV names). recover_label_suffix says which
# source wins. An install from before them has neither, and keeps its app-named addresses.
STUDIO_LABEL_SUFFIX_ENV = "KG_STUDIO_LABEL_SUFFIX"       # deploy.py LABEL_SUFFIX_ENV, read by app.py
KBOX_LABEL_SUFFIX_ENV = "KBOX_ROUTER_LABEL_SUFFIX"       # read by kernelbox.mcp.modal at deploy
STUDIO_LABEL_SUFFIX_COPY = "KG_INSTALL_LABEL_SUFFIX"     # deploy.py LABEL_SUFFIX_COPY, in the studio's Secret
KBOX_LABEL_SUFFIX_COPY = "KG_INSTALL_KBOX_LABEL_SUFFIX"  # in KBOX_SECRET
KBOX_ROUTER_LABEL = "kernelbox-mcp-server"               # Modal's default label for KernelBox's router
LABEL_LINE = "web labels:"                               # the line naming them (install_timeline.py reads it)
MARK = "KG_INSTALLER"                          # in KBOX_SECRET: this installer made it
OPTS = "KG_INSTALLER_OPTIONS"                  # in KBOX_SECRET: the options an update keeps
STATE_VOL = "cudaexplorer-installer"              # this installer's own record of what it made (a Volume)
LEASE_DICT = "cudaexplorer-installer"             # one installer at a time (a Dict of that name)
LEASE_S = 65 * 60                              # older: a dead run's (the function times out at 1 h)
SCHED_PROBE = "cudaexplorer-installer-schedcheck"  # a throwaway app: is a scheduled-function slot free?
RESERVED = (KBOX_APP, KBOX_GPU_APP, KBOX_SECRET, "cudaexplorer-registry", "cudaexplorer-installer",
            "cudaexplorer-installer-read", SCHED_PROBE)   # names --app must not take
# The studio's KernelBox agent (the name predates its tier): standard, since an admin token skips the
# per-agent GPU cap and a looping agent behind KernelScope could fill the queue.
STUDIO_AGENT = "kscope-admin"
# The GPU requests one agent may have running or waiting. The IDE sends all of its own as one agent.
GPU_PER_AGENT_CAP = 8
# KernelBox's warm GPU lane (posture 'trusted'). Trust is not tier: the owner's
# own agents get it at the standard tier. Without it every run starts a fresh
# single-use container, which took 11 s or more on an L4 against 2 s on a warm one,
# and keep-warm and cubin sharing are refused. Only tokens one person holds may be listed.
# This installer makes a studio for one person, so its token is one too. A studio that signs other
# people in must not use this lane, because one person's kernel could then share a container with
# another's: take STUDIO_AGENT off this list, name it in KBOX_MCP_STUDIO_AGENTS instead, which gives
# it the cap of a studio with many users, and set STUDIO_POSTURE to 'untrusted'.
TRUSTED_AGENTS = ("kscope", "agent", STUDIO_AGENT)
# The lane the studio's serve asks KernelBox for. It goes in the studio's Secret, which the serve
# reads (_app_serves.py); a studio deployed by hand keeps its own.
STUDIO_POSTURE = {"KBOX_MCP_POSTURE": "trusted"}
PY_ENV = {"PYTHONPATH": f"{R}/core:{R}/studio/kernelbox/python:{R}/studio/kerneltools/python:"
                        f"{R}/studio/cloud:{PY_ROOT}",
          "PYTHONDONTWRITEBYTECODE": "1", "KG_INSTALLER_ROOT": str(R)}
# CUDA 13.5 throughout: the images' disassembler is 13.5.37 like their compilers, as scripts/dedicated.py
# sets it for local servers (rsi_core.toolkit). A toolkit epoch already names its own.
if not os.environ.get("KG_TOOLKIT_EPOCH"):
    PY_ENV["KG_ORACLE_BUILD"] = os.environ.get("KG_ORACLE_BUILD") or "13.5.37"
CONF = Path("/tmp/kgconf")                     # the token files deploy.py reads, this run only
PENDING_URL = "https://kernelbox-not-deployed-yet.invalid/mcp"    # set once KernelBox is up
PACKAGES = ("fast", "full")
SCHED_QUOTA = re.compile(r"reached limit of (\d+) scheduled functions"
                         r"(?:[^)]*?already deployed\D{0,8}(\d+))?")
SWEEP_RC = 7                                   # kernelbox.deploy: Modal refused the sweep's schedule
SCHEDULE_LIMIT = 5
MEMORY_REQUEST_ENV = "KG_STUDIO_MEMORY_REQUEST_GIB"
MEMORY_REQUEST_GIB = (4, 32)
MEMORY_REQUEST_DEFAULT_GIB = 4
DEFAULT_REGION = "us-east"                     # app.py's own default (KG_STUDIO_REGION)
REGION_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Options a run keeps only when they differ from their default, so a default run's record (and
# what it deploys) is what it was before these options existed. gpu_snapshots starts KernelBox's
# GPU containers from CPU memory snapshots (kernelbox._gpu_snapshot). options() turns it on for a
# new installation, so its record keeps the value until --no-gpu-snapshots.
SPARSE_OPTS = {"region": DEFAULT_REGION, "gpu_snapshots": False}
CPU_ONLY_LINE = ("This studio is cpu-only: it compiles, splits and edits SASS and shows the "
                 "tutorials' recorded GPU results, but it has no KernelBox and runs nothing on a GPU.")
#: how a token block tells its reader to add the MCP servers: with a header helper that reads each agent
#: token from a mode-600 file, so no token goes in a command, a shell's history or Claude Code's config
AGENTS_LINE = ("Run uv run cx.py config in the clone to configure MCP. "
               "Keep the private installation file on that machine. See docs/clients.md.")


def say(msg: str) -> None:
    print(f"[install] {msg}", flush=True)


def die(msg: str) -> None:
    sys.exit(f"[install] {msg}")


def partial(changed: list) -> str:
    """What a run that fails after it began to change things says of them: each change, or that it made none."""
    if not changed:
        return "Nothing was changed"
    return ("This run had already changed " + "; ".join(changed)
            + ", so the install is partial: run again once the cause above is fixed")


def run(cmd: list, cwd: Path, env: dict | None = None, capture: bool = False) -> str:
    say("$ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env={**os.environ, **PY_ENV, **(env or {})},
                       capture_output=capture, text=True)
    if r.returncode:
        if capture:
            print(r.stdout[-4000:], r.stderr[-4000:], sep="\n", flush=True)
        die(f"failed (exit {r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r.stdout if capture else ""


class Phases:
    """Wall-clock phases of one run (they may overlap: deploys run side by side)."""

    def __init__(self, front=None):
        self.rows = []
        marks = [(str(n), float(t)) for n, t in (front or [])]
        self.t0 = marks[0][1] if marks else T_START
        steps = marks[1:] + [("start bootstrap", T_START)]
        for (_, a), (n, b) in zip(marks, steps):
            self.rows.append((f"front end: {n}", a - self.t0, b - a))
        if marks:
            self.rows.append(("front end (cell start -> bootstrap)", 0.0, T_START - self.t0))

    @classmethod
    def from_env(cls) -> "Phases":
        try:
            return cls(json.loads(os.environ.get("KG_FRONT_MARKS") or "[]"))
        except (ValueError, TypeError):
            return cls()

    def mark(self, name, start):
        self.rows.append((name, start - self.t0, time.time() - start))

    def save_app_times(self):
        """Give a personal installer overlapping deployment durations without log text."""
        out = os.environ.get("KG_TOKENS_JSON_OUT")
        if not out:
            print("No destination was set for the optional installation timings.", file=sys.stderr)
            return
        names = {
            "deploy KernelBox (its router's app)": "router_s",
            "deploy KernelBox's GPU app (beside; GPU runs wait for it)": "workers_s",
            "deploy the studio": "studio_s",
            "deploy KernelBox": "kernelbox_s",
        }
        times = {names[name]: duration for name, _, duration in self.rows if name in names}
        try:
            Path(out).with_suffix(".times.json").write_text(json.dumps(times))
        except OSError:
            say("The installation finished, but the optional timing report could not be saved.")

    def table(self) -> list:
        out = [f"{'phase':<44}{'from':>7}{'took':>7}"]
        out += [f"{n:<44}{a:>6.1f}s{d:>6.1f}s" for n, a, d in self.rows]
        out.append(f"{'total':<44}{'':>7}{time.time() - self.t0:>6.1f}s")
        return out


def read_state() -> dict | None:
    import modal
    try:
        raw = b"".join(modal.Volume.from_name(STATE_VOL).read_file("state.json"))
    except (modal.exception.NotFoundError, FileNotFoundError):
        return None
    except Exception as exc:                # noqa: BLE001
        die(f"cannot read the installer's record (Volume {STATE_VOL}: {type(exc).__name__}): run again")
    try:
        return json.loads(raw)
    except ValueError:
        die(f"the installer's record (Volume {STATE_VOL}, state.json) is unreadable: delete that "
            "Volume and run again")


def write_state(st: dict) -> None:
    import modal
    vol = modal.Volume.from_name(STATE_VOL, create_if_missing=True)
    tmp = CONF / "state.json"
    write_private(tmp, st)
    with vol.batch_upload(force=True) as b:
        b.put_file(str(tmp), "/state.json")


class _LeaseUnchanged(Exception):
    """Leave the current revision untouched."""


def take_lease(run_id: str, force: bool = False, *, request_id: uuid.UUID | None = None):
    """Only a retry of the same Modal input can resume a live public install.

    Each attempt gets its own run_id. Versioned reads the legacy lease as
    revision zero and uses an atomic put-if-absent for every transition.
    """
    import modal
    import versioned
    d = modal.Dict.from_name(LEASE_DICT, create_if_missing=True)
    me = {"id": run_id, "at": time.time()}
    if request_id is not None:
        me["request"] = request_id.hex
    attempted = resumed = False

    def claim(held, _revision):
        nonlocal attempted, resumed
        resumed = request_id is not None and (held or {}).get("request") == request_id.hex
        # Losing a revision to another claimant must not let a retry or a
        # forced takeover replace that winner. A concurrent release is fine.
        if held:
            live = time.time() - float(held.get("at") or 0) <= LEASE_S
            if attempted or (live and not (force or resumed)):
                raise _LeaseUnchanged(held)
        attempted = True
        return me

    try:
        versioned.Versioned(d, "lease").update(claim)
    except _LeaseUnchanged as exc:
        return exc.args[0]
    if resumed:
        say("Resuming this installer after a Modal retry.")
    return None


def drop_lease(run_id: str) -> None:
    import modal
    import versioned

    def release(held, _revision):
        if (held or {}).get("id") != run_id:
            raise _LeaseUnchanged
        return {}  # An empty revision cannot erase a replacement's newer claim.

    try:
        d = modal.Dict.from_name(LEASE_DICT)
        versioned.Versioned(d, "lease").update(release)
    except _LeaseUnchanged:
        pass
    except Exception as exc:                # noqa: BLE001 - it expires on its own
        say(f"could not release the installer lease ({type(exc).__name__}); it lapses in {LEASE_S // 60} min")


def start(cmd: list, cwd: Path, env: dict | None = None, tail: list | None = None,
          on_line=None) -> subprocess.Popen:
    say("$ " + " ".join(str(c) for c in cmd) + "   (in the background)")
    full_env = {**os.environ, **PY_ENV, **(env or {})}
    if tail is None and on_line is None:
        return subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=full_env)
    if tail is None:
        tail = []
    p = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=full_env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace")

    def pump():
        for line in p.stdout:
            tail.append(line)                 # first: a slow sink must not hide it from wait()
            del tail[:-200]
            sys.stdout.write(line)
            sys.stdout.flush()
            if on_line is not None:
                try:
                    on_line(line)
                except Exception:             # noqa: BLE001 - a watcher never stops the output
                    pass
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    real_wait = p.wait

    def wait(timeout=None):
        rc = real_wait(timeout)
        th.join(60)                       # the last lines are in ``tail`` before the caller reads it
        return rc
    p.wait = wait
    return p


KBOX_RECORD = "studio/kernelbox/release/kbox-images.json"      # kernelbox._modal_prebuilt
STUDIO_RECORD = "studio/cloud/release/studio-image.json"


def record_path(rel: str, package: str = "fast") -> str:
    p = Path(rel)
    own = (p.parent / f"{p.stem}.{package}{p.suffix}").as_posix()
    return own if (R / own).is_file() else rel


def release(package: str = "fast") -> dict:
    try:
        if json.loads((R / "INSTALLER.json").read_text()).get("release_grade") is False:
            return {}
    except (OSError, ValueError, AttributeError):
        pass                                # info() refuses a tree without one
    try:
        kp, sp = record_path(KBOX_RECORD, package), record_path(STUDIO_RECORD, package)
        kbox = json.loads((R / kp).read_text())
        studio = json.loads((R / sp).read_text())
    except (OSError, ValueError):
        return {}
    return {"kbox": kbox, "studio": studio, "paths": [kp, sp]}


def environment() -> str:
    """The environment this container runs in, where every deploy lands."""
    env = os.environ.get("MODAL_ENVIRONMENT", "")
    if os.environ.get("MODAL_IS_REMOTE") != "1" or not env:
        die("run me inside a Modal container through uv run deploy.py: I deploy into the "
            "container's own environment, and here I cannot tell which that is")
    return env


def info() -> dict:
    try:
        return json.loads((R / "INSTALLER.json").read_text())
    except (OSError, ValueError):
        die(f"{R}/INSTALLER.json is missing: this is not a complete installer image")


def _beside(fn, *args):
    out: dict = {}

    def go():
        try:
            out["value"] = fn(*args)
        except BaseException as exc:            # noqa: BLE001 - handed to result()
            out["error"] = exc
    th = threading.Thread(target=go, daemon=True)
    th.start()

    def result(wait=60):
        th.join(wait)
        if "error" in out:
            raise out["error"]
        if "value" not in out:
            raise TimeoutError(f"{getattr(fn, '__name__', fn)}: no answer in {wait} s")
        return out["value"]
    return type("Beside", (), {"result": staticmethod(result)})()


def studio_settings(app_name: str):
    import modal
    import versioned                          # studio/cloud/versioned.py, beside this file
    try:
        return versioned.Versioned(modal.Dict.from_name(f"{app_name}-state"), "settings").head()[1]
    except modal.exception.NotFoundError:
        return None


def memory_gib_ok(v) -> bool:
    lo, hi = MEMORY_REQUEST_GIB
    return not isinstance(v, bool) and isinstance(v, int) and lo <= v <= hi


def memory_gib(text: str) -> int:
    """--memory-request's value: a whole number of GiB in app.py's range."""
    try:
        v = int(text)
    except ValueError:
        v = None
    if not memory_gib_ok(v):
        raise argparse.ArgumentTypeError(f"{text!r}: a whole number of GiB, "
                                         f"{MEMORY_REQUEST_GIB[0]}..{MEMORY_REQUEST_GIB[1]}")
    return v


def region_name(text: str) -> str:
    """--region's value: a Modal region name, or "" to leave the choice to Modal."""
    if text != "" and not REGION_NAME.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r}: a Modal region such as us-east or eu-west, "
                                         "or \"\" for any region")
    return text


def memory_request(named, env_raw, read_settings):
    if named is not None:
        return named
    if (env_raw or "").strip():
        try:
            return memory_gib(env_raw.strip())
        except argparse.ArgumentTypeError as exc:
            die(f"{MEMORY_REQUEST_ENV}={env_raw!r}: {str(exc).split(': ', 1)[-1]}")
    try:
        got = read_settings()
    except Exception as exc:                  # noqa: BLE001
        die(f"the studio's stored settings could not be read ({type(exc).__name__}: {str(exc)[:200]}), "
            "so its memory request is unknown: check the workspace and retry the same deploy.py command")
    v = got.get("memory_request_gib") if isinstance(got, dict) else None
    return v if memory_gib_ok(v) else None


def write_memory_request(app_name: str, gib: int) -> None:
    import modal
    import versioned                          # studio/cloud/versioned.py, beside this file
    d = modal.Dict.from_name(f"{app_name}-state", create_if_missing=True)
    versioned.Versioned(d, "settings").update(lambda cur, n: {**(cur or {}), "memory_request_gib": gib})


def saved_gpu(app_name: str):
    try:
        import modal
        raw = b"".join(modal.Volume.from_name(f"{app_name}-data").read_file("kscope/data/settings.json"))
        got = json.loads(raw)
        gt = None if got.get("compile_only_arch") else got.get("default_gpu_type")
    except Exception:                           # noqa: BLE001 - unread: nothing to say
        return None
    return gt.strip() if isinstance(gt, str) and gt.strip() else None


def two_defaults(read, kbox_default):
    try:
        saved = read(0) if read else None
    except Exception:                           # noqa: BLE001 - unanswered or failed: nothing to say
        return None
    if not (saved and kbox_default) or saved.casefold() == kbox_default.casefold():
        return None
    return (f"Web UI runs use the studio's saved GPU ({saved}, the chip); calls that name no GPU "
            f"use KernelBox's default ({kbox_default}).")


def secret_exists(name: str) -> bool:
    import modal
    try:
        modal.Secret.from_name(name).hydrate()
        return True
    except modal.exception.NotFoundError:
        return False


def _app_states(env: str) -> dict:
    """deploy.app_states, or a refusal that names it: no run goes on without Modal's app list."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    try:
        return studio_deploy.app_states(env)
    except Exception as exc:                    # noqa: BLE001 - said, and nothing changes
        die(f"Modal's app list of environment {env!r} cannot be read ({type(exc).__name__}: {str(exc)[:200]}), so "
            "this run cannot tell which apps run there: run again. Nothing was deployed")


def apps_here(env: str) -> dict:
    """The apps in ``env`` that are not stopped, each with its states."""
    return {n: s - {"stopped"} for n, s in _app_states(env).items() if s - {"stopped"}}


def stopped_apps(env: str) -> set:
    """The apps Modal's app list shows stopped in ``env``, and not also running. A deploy brings one back at
    the addresses it had. Modal's list may not hold an app stopped long ago."""
    return {n for n, s in _app_states(env).items() if s == {"stopped"}}


def helper_image():
    import modal
    return modal.Image.debian_slim(python_version="3.12")


def _never() -> None:
    """The schedule probe's functions: deployed and stopped at once, never run."""


def schedule_probe(env: str, need: int):
    import modal
    from modal._utils.async_utils import synchronizer
    from modal.client import _Client
    from modal_proto import api_pb2
    app = modal.App(SCHED_PROBE)
    img = helper_image()
    for i in range(need):
        app.function(image=img, schedule=modal.Period(days=365), serialized=True, timeout=10,
                     name=f"slot_{i}")(_never)
    refused = None
    try:
        app.deploy(name=SCHED_PROBE, environment_name=env)
    except Exception as exc:                # noqa: BLE001 - only Modal's quota refusal is an answer
        m = SCHED_QUOTA.search(str(exc))
        if not m:
            raise
        refused = (int(m.group(2)) if m.group(2) else None, int(m.group(1)))
    finally:
        if app.app_id:
            async def stop():
                client = await _Client.from_env()
                await client.stub.AppStop(api_pb2.AppStopRequest(
                    app_id=app.app_id, source=api_pb2.APP_STOP_SOURCE_PYTHON_CLIENT))
            try:
                synchronizer.create_blocking(stop)()
            except Exception as exc:        # noqa: BLE001
                say(f"could not stop the probe app {SCHED_PROBE} ({type(exc).__name__}): stop it "
                    f"with `modal app stop -e {env} {SCHED_PROBE}`, as it holds {need} schedule slot(s)")
    return refused


def schedule_need(apps: dict, studio_app: str, opts: dict, kept: dict | None,
                  guard: bool = False, state: dict | None = None) -> dict:
    kbox_up = "deployed" in apps.get(KBOX_APP, ())
    sweep_kept = bool((kept or {}).get("sweep_schedule")) and kbox_up
    guard_kept = ("deployed" in apps.get(studio_app, ())
                  and bool(((state or {}).get("guard") or {}).get(studio_app, True)))
    return {"guard": int(bool(guard) and not guard_kept),
            "sweep": int(bool(opts.get("sweep_schedule")) and not sweep_kept)}


def schedule_plan(deployed, limit: int, need: dict) -> tuple:
    room = 0 if deployed is None else max(0, limit - deployed)
    if need["sweep"] and room < need["sweep"]:
        has = "it holds its limit" if deployed is None else f"yours has {deployed}"
        return (f"Modal allows {limit} scheduled functions per workspace; {has}; KernelBox's daily "
                "cache sweep is optional: leave it off (default): run again without "
                "--sweep-schedule. No app was deployed."), False
    return None, room - need["sweep"] >= need["guard"]


def secret_keys() -> tuple:
    """The keys read_secrets reads from a Secret (absent ones read None). STUDIO_LABEL_SUFFIX_ENV is read
    only to refuse it: a named Secret must not hold the name app.py reads."""
    return ("KBOX_MCP_TOKENS_JSON", "KG_STUDIO_TOKENS_JSON", "KBOX_MCP_URL", "KBOX_MCP_TOKEN",
            MARK, OPTS, CPU_MARK, STUDIO_LABEL_SUFFIX_COPY, KBOX_LABEL_SUFFIX_COPY, STUDIO_LABEL_SUFFIX_ENV)


def read_secrets(names: list) -> dict:
    """The secret_keys() of each Secret in ``names`` (deploy.read_secrets)."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    return studio_deploy.read_secrets(names, secret_keys(), helper_image()) if names else {}


def mint_kbox_tokens() -> dict:
    tok = lambda: "sk-kbox-" + secrets.token_urlsafe(32)          # noqa: E731
    # The studio's token allows sub-clients (the self-host installer's also has fair turns), so
    # each of its users is a client of their own in KernelBox (the studio's Secret names the token, and
    # app.py:Deployment.start_serves sends each user as a sub-client of it).
    return {"agents": {"owner": {"token": tok(), "tier": "admin"},
                       STUDIO_AGENT: {"token": tok(), "tier": "standard", "subclients": True},
                       "kscope": {"token": tok(), "tier": "standard"},
                       "agent": {"token": tok(), "tier": "standard", "class": "llm"}}}


#: what --rotate-tokens replaces: every token, the studio's owner token, or the 'agent' tokens MCP clients hold
ROTATE = ("all", "owner", "agents")


def rotate_tokens(which: str, app: "str | None", studio_env: "dict | None", kbox_env: "dict | None",
                  update) -> tuple:
    """Replace the tokens ``which`` (one of ROTATE) names in the studio's Secret ``app`` and in KBOX_SECRET,
    whose values read_secrets gave as ``studio_env`` and ``kbox_env`` (None for an installation without a studio,
    or without KernelBox). ``update(name, keys)`` writes keys into a Secret: modal.Secret.from_name(name).update
    on Modal, a fake in tests. "owner" is the studio's owner token, and a new one also signs out every browser,
    because the door's cookie key comes from it. "agents" is each Secret's 'agent' token, the ones MCP clients
    hold. "all" is every token of both, the studio's own KernelBox token included, which the studio's Secret
    copies. Each agent keeps its name and tier. Returns ``(studio, kbox)``: the token documents as they are now,
    None for one this run did not change. Containers read the Secrets when they start, so the caller redeploys."""
    studio_doc = None if studio_env is None else json.loads(studio_env.get("KG_STUDIO_TOKENS_JSON") or "{}")
    kbox = None if kbox_env is None or which == "owner" else json.loads(kbox_env.get("KBOX_MCP_TOKENS_JSON") or "{}")
    if studio_doc is None and kbox is None:
        die(f"--rotate-tokens {which} names no token of this installation. Nothing was changed")
    if (studio_doc is not None and not studio_doc.get("owner")) or (kbox is not None and not kbox.get("agents")):
        die("a Secret of this installation holds no tokens to replace. Nothing was changed")
    named = lambda aid: which == "all" or (which == "agents" and aid == "agent")   # noqa: E731
    writes = {}
    if kbox is not None:
        for aid, rec in kbox["agents"].items():
            if named(aid):
                rec["token"] = "sk-kbox-" + secrets.token_urlsafe(32)
        writes[KBOX_SECRET] = {"KBOX_MCP_TOKENS_JSON": json.dumps(kbox)}
    studio = None
    if studio_doc is not None:
        if which != "agents":
            studio_doc["owner"] = "kgs-" + secrets.token_urlsafe(32)
        for aid, rec in (studio_doc.get("agents") or {}).items():
            if named(aid):
                rec["token"] = "kgs-" + secrets.token_urlsafe(32)
        writes[app] = {"KG_STUDIO_TOKENS_JSON": json.dumps(studio_doc)}
        own = ((kbox or {}).get("agents") or {}).get(STUDIO_AGENT)
        if which == "all" and own:
            writes[app]["KBOX_MCP_TOKEN"] = own["token"]
        studio = studio_tokens({**studio_env, **writes[app]})
    for name, keys in writes.items():
        update(name, keys)
    return studio, kbox


def write_private(path: Path, obj) -> None:
    """Tokens as JSON, written whole or not at all and 0600 even over an older, wider file."""
    CONF.mkdir(mode=0o700, exist_ok=True)
    _io().atomic_write_json(path, obj, mode=0o600, separators=(", ", ": "))


def studio_is_ours(kbox_env: dict, studio_env: dict) -> bool:
    if studio_env.get(MARK):
        return True
    try:
        agents = json.loads(kbox_env.get("KBOX_MCP_TOKENS_JSON") or "{}").get("agents") or {}
    except ValueError:
        return False
    tok = (agents.get(STUDIO_AGENT) or {}).get("token")
    return bool(tok) and studio_env.get("KBOX_MCP_TOKEN") == tok


def _repo_packages_on_path():
    for d in (R / "core", R / "studio/kernelbox/python", R / "studio/kerneltools/python"):
        if str(d) not in sys.path:
            sys.path.append(str(d))


def package_arches(package: str):
    if package != "fast":
        return None
    _repo_packages_on_path()
    from kernelbox import release_package
    return list(release_package.FAST_ARCHES)


def check_gpu(gpu: str, package: str) -> str:
    _repo_packages_on_path()
    from kernelbox import release_package
    from kerneltools.gpu_catalog import OLD_GPU_LABELS, catalog_gpu_types
    types = catalog_gpu_types()
    want = OLD_GPU_LABELS.get(gpu.strip().upper(), gpu.strip())    # a kept "--gpu H100!" is the catalog's "H100"
    name = next((t for t in types if t.lower() == want.lower()), None)
    opened = release_package.open_gpu_types(list(types), {"KBOX_PACKAGE": package})
    if name is None or name not in opened:
        die(f"--gpu {gpu!r}: the {package} package's KernelBox runs on {', '.join(opened)}"
            + ("" if name is None else f" ({name} needs arches the package does not ship)"))
    return name


PRE_SM89_FULL_ARCHES = "sm_90a,sm_100a,sm_103a,sm_120a"


def studio_image_arches(package: str):
    import ast
    try:
        tree = ast.parse((R / "studio/cloud/app.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "PACKAGE_ARCHES")
        return ast.literal_eval(node.value)[package]
    except (OSError, SyntaxError, ValueError, StopIteration, KeyError, AttributeError):
        return None


def studio_arches_preflight(opts: dict, kept: dict, named: list, package: str) -> None:
    want = studio_image_arches(package)
    if want is None:
        die("cannot read the studio's package arches from studio/cloud/app.py (PACKAGE_ARCHES): "
            "this is not a complete installer image. Nothing was deployed")
    have = list(opts["arches"])
    if ",".join(have) == want:
        return
    if sorted(have) == sorted(want.split(",")) and len(have) == len(set(have)):
        opts["arches"] = want.split(",")
        return
    if (not named and package == "full"
            and sorted(have) == sorted(PRE_SM89_FULL_ARCHES.split(","))):
        say(f"the full package's earlier arches {','.join(have)} (kept from the last run, or listed "
            f"by this installer); the full "
            f"package now ships {want} (sm_89 joined it): deploying on those")
        opts["arches"] = want.split(",")
        return
    where = (f"--arches {','.join(have)}" if named else
             f"the arches this install kept from its last run ({','.join(have)})")
    die(f"the prebuilt {package} studio image deploys exactly {want}, and {where} would need "
        f"images built here. Pass --arches {want} to take the image's arches, or run an installer "
        "built without release records. Nothing was deployed")


def options(a, kept: dict, image_arches: list) -> dict:
    opts = {"snapshots": False, "arches": list(image_arches), "package": "fast",
            "sweep_schedule": False, "gpu": None}
    # Nsight Compute is always on, so an older installation's saved "ncu" setting is dropped here.
    opts.update({k: v for k, v in (kept or {}).items() if k in opts})
    if kept and "package" not in kept:
        opts["package"] = "full"
    for k in ("snapshots", "sweep_schedule"):
        if getattr(a, k, None) is not None:
            opts[k] = bool(getattr(a, k))
    for k, dflt in SPARSE_OPTS.items():
        v = True if k == "gpu_snapshots" and not kept else (kept or {}).get(k, dflt)
        if getattr(a, k, None) is not None:
            v = getattr(a, k)
        if v != dflt:
            opts[k] = v
    if getattr(a, "package", None):
        opts["package"] = a.package
    if opts["package"] not in PACKAGES:
        die(f"--package {opts['package']!r}: one of {', '.join(PACKAGES)}")
    if (kept or {}).get("package", "full") != opts["package"]:
        opts["arches"] = list(image_arches)   # another package's arches are not this one's
    fixed = package_arches(opts["package"])
    named = [x for x in (a.arches or "").split(",") if x]
    if fixed is not None:
        if named and (sorted(set(named)) != sorted(fixed) or len(named) != len(set(named))):
            die(f"--arches {a.arches} contradicts --package {opts['package']}: that package ships "
                f"exactly {','.join(fixed)}. Leave --arches out, or use --package full")
        opts["arches"] = fixed
        if getattr(a, "gpu", None):
            opts["gpu"] = a.gpu
        if opts["gpu"]:
            opts["gpu"] = check_gpu(opts["gpu"], opts["package"])
        return opts                            # the bundle check: _install (images built here only)
    if named:
        opts["arches"] = named
    extra = sorted(set(opts["arches"]) - set(image_arches))
    if extra or not opts["arches"]:
        why = "" if named else " (the arches this install kept from its last run)"
        die(f"this installer carries the scheduler bundle for {','.join(image_arches)} only, "
            f"not {','.join(extra) or 'none'}{why}: use a clone at least as recent as the last deployment")
    if getattr(a, "gpu", None):
        opts["gpu"] = a.gpu
    if opts["gpu"]:
        opts["gpu"] = check_gpu(opts["gpu"], opts["package"])
    return opts


# In a studio's Secret: "1" once a GPU studio is made cpu-only (its Secret keeps KernelBox's token,
# for the way back), "0" once it is given KernelBox again. app.py never reads it.
CPU_MARK = "KG_INSTALL_CPU_ONLY"


def record_vouches_kbox(state) -> bool:
    """Whether the record says this installer deployed the environment's KernelBox: it names
    KernelBox's URL, or it predates cpu-only studios. A record that only cpu-only runs wrote
    (a "cpu_only" list and no URL) never deployed one."""
    return bool(state and state.get("mark") and (state.get("kbox_url") or not state.get("cpu_only")))


def cpu_only_before(app: str, state, studio_secret: bool, gs: dict) -> bool:
    """Whether studio ``app`` was last installed cpu-only: the record's "cpu_only" list when the
    record knows the studio, else its Secret (CPU_MARK, else a Secret of ours that holds no
    KernelBox token). A record rebuilt after a loss knows only the studios run since."""
    if state and state.get("mark") and app in (state.get("studio_apps") or []):
        return app in (state.get("cpu_only") or [])
    if not studio_secret:
        return False
    if gs.get(CPU_MARK) in ("0", "1"):        # a switch wrote it, on any studio of ours
        return gs[CPU_MARK] == "1"
    return bool(gs.get(MARK)) and not gs.get("KBOX_MCP_TOKEN")   # born cpu-only: always marked


def record_suffix(value, where: str) -> str:
    """An address suffix as the record holds it: a suffix, or "" for an app with none; anything else, null,
    false or 0 included, refuses."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    return "" if value == "" else studio_deploy.check_label_suffix(value, f"[install] {where}")


def recorded_label_suffix(state, app: "str | None"):
    """The record's address suffix of studio ``app``, or of KernelBox's router for None: the suffix, "" when
    the record says it has none, or None when the record does not say: it does not know the app, or an older
    installer rebuilt it without the suffixes. A value that is not a suffix refuses."""
    if not (state and state.get("mark")):
        return None
    if app is None:
        if not record_vouches_kbox(state) or "kbox_label_suffix" not in state:
            return None
        return record_suffix(state["kbox_label_suffix"], "the record's kbox_label_suffix")
    table = state.get("label_suffix", {})
    if not isinstance(table, dict):
        die(f"the installer's record (Volume {STATE_VOL}) holds a label_suffix that is not a table, so no "
            "studio's address is known. Nothing was deployed")
    if app not in (state.get("studio_apps") or []) or app not in table:
        return None
    return record_suffix(table[app], f"the record's label_suffix of {app!r}")


def recorded_region(state, app: str, kept) -> "str | None":
    """The region the record keeps for studio ``app``: its "region" table's entry ("" for one left to Modal),
    which every run that finishes its deploys writes, the default included; else, for a record from before that
    table, the options' region (``kept``), which older runs kept only when it was not the default; None where
    neither keeps one."""
    table = (state or {}).get("region")
    if isinstance(table, dict) and isinstance(table.get(app), str):
        return table[app]
    return (kept or {}).get("region")


def secret_label_suffix(got: dict, key: str, secret: str):
    """The address suffix a Secret's recovery copy holds (``got``: read_secrets' values): None when it holds
    none, "" for deploy.NO_SUFFIX (an owner's word that the app has none). A value that is neither a suffix
    nor that refuses."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    value = got.get(key)
    if value is None:
        return None
    return "" if value == studio_deploy.NO_SUFFIX else studio_deploy.check_label_suffix(
        value, f"[install] the Secret {secret}'s {key}")


def recover_label_suffix(what: str, recorded, copy, hosts, stopped, source, fix: str, none_shown: bool = False) -> str:
    """The address suffix ``what`` keeps. ``recorded`` and ``copy`` are the record's and its Secret's copy's,
    each a suffix, "" for none, or None where it does not say. ``hosts`` is None when the app is not running,
    else ``[(its label without a suffix, the host Modal serves it at)]`` for each of its web functions, the
    host None where that function is not deployed and "" where Modal names no address (which refuses: an
    address this run cannot read is one it could move). ``stopped()`` says whether Modal shows the app stopped, and
    ``source()`` the hosts' workspace-and-environment part, for a host too long to read it from.
    ``none_shown`` says that Modal's own state shows the app has no suffix: its Secret, which this installer
    made, holds no copy, beside a record from before the suffixes that lists the app, since this installer
    copies every suffix it deploys into the app's Secret.

    A running app keeps the one of ``recorded`` and ``copy`` whose labels give every host it has: only one
    can. Where one of them does not say, the one its hosts show (none, or a suffix Modal has not shortened
    to a hash) is a candidate too, so a stale copy beside a record an older installer rebuilt is settled by
    the address the app answers at. An app that is not running keeps the one they say, else none where
    ``none_shown``; a stopped one with neither refuses, and one Modal does not list gets a new one.
    Anything else refuses, because this run could move an address its people use: a running app that no
    candidate gives, or whose address Modal does not name, and a stopped one they do not settle. ``fix``
    says how to put the right suffix back."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    guard = studio_deploy.deploy_guard
    held = sorted({v for v in (recorded, copy) if v is not None})
    said = (f"{'nothing' if recorded is None else recorded or 'none'} in the installer's record and "
            f"{'nothing' if copy is None else copy or 'none'} in its Secret's copy")
    if hosts is not None and len(held) == 1 and not any(host for _, host in hosts):
        hosts = None    # an interrupted first deploy: no page answers yet, and the suffix it was given is known
    if hosts is not None:
        shown = [(base, host) for base, host in hosts if host]
        if not shown or any(host == "" for _, host in hosts):
            die(f"{what} is deployed, but Modal names no address for {'one of its web functions' if shown else 'it'}, "
                "so this run cannot tell which address it keeps: run again. Nothing was deployed")

        def gives(suffix):
            return all(guard.host_keeps_label(host, f"{base}-{suffix}" if suffix else base, source)
                       for base, host in shown)
        shows = {guard.suffix_in_host(host, base) for base, host in shown} - {None}
        candidates = sorted({*held, *({""} | shows if None in (recorded, copy) else ())})
        try:
            kept = [s for s in candidates if gives(s)]
        except guard.Refused as exc:
            die(f"{what}'s live address cannot be checked ({exc}): run again. Nothing was deployed")
        if len(kept) == 1:
            return kept[0]
        if held:
            die(f"{what} is deployed at an address that no suffix the installer holds gives ({said}), so this run "
                f"would move it: {fix}. Nothing was deployed")
        die(f"{what} is deployed, and neither the installer's record nor its Secret holds its address suffix, "
            "which its address does not show either (Modal shortens a long one to a hash), so this run would "
            f"move the address its people use: {fix}. Nothing was deployed")
    if len(held) == 1:
        return held[0]
    if held:
        die(f"{what}'s address suffix is {said}, and it is not running, so no live address can settle which "
            f"it keeps: {fix}; if the copy's is the right one, the record is stale: remove the installer's "
            f"record (the Volume {STATE_VOL}), which every app's Secret copy rebuilds. Nothing was deployed")
    if none_shown:
        return ""
    if stopped():
        die(f"{what} is stopped, and neither the installer's record nor its Secret holds its address suffix, so "
            f"this run cannot tell which address its people use: {fix}. Nothing was deployed")
    return secrets.token_hex(guard.LABEL_SUFFIX_HEX // 2)


def cpu_only_clash(a, app: str, named: bool) -> None:
    """A cpu-only run deploys no KernelBox, so naming one of its options refuses."""
    clash = [f for f, v in (("--gpu", getattr(a, "gpu", None)),
                            ("--sweep-schedule", getattr(a, "sweep_schedule", None))) if v]
    if not clash:
        return
    what = " and ".join(clash)
    if named:
        die(f"--cpu-only deploys no KernelBox, so {what} has nothing to set: leave it out, or "
            "install without --cpu-only. Nothing was deployed")
    die(f"studio {app!r} is cpu-only (kept from its last run), so {what} has nothing to set: leave "
        "it out, or add --gpu L4 to enable KernelBox. Nothing was deployed")


def make_studio_secret(app_name: str, kbox, cpu_only: bool = False, label_suffix: str = "") -> dict:
    """The studio's tokens, minted into its Secret <app_name>: with KernelBox's URL (pending
    until it deploys) and the studio's KernelBox token, or, cpu-only, with neither. Its token file
    and the Secret's copy keep ``label_suffix`` (recover_label_suffix's; "" for none, which the copy holds
    as deploy.NO_SUFFIX, because the deploy of a stopped studio reads it)."""
    import modal
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    studio_deploy.CONF = CONF
    none_copy = {} if label_suffix else {STUDIO_LABEL_SUFFIX_COPY: studio_deploy.NO_SUFFIX}
    if cpu_only:                             # no KernelBox: neither read nor named
        ns = argparse.Namespace(app=app_name, agent=["agent"], rotate=False, cpu_only=True,
                                kbox_url=None, kbox_token_file=None, kbox_agent=None, quiet=True,
                                label_suffix=label_suffix)
        studio_deploy.cmd_init(ns)
        modal.Secret.objects.create(app_name, {**studio_deploy.secret_env(ns), **none_copy, MARK: "1"})
        say(f"studio tokens: minted into the Secret {app_name} (cpu-only: no KernelBox token)")
        return json.loads((CONF / f"{app_name}.json").read_text())
    if kbox is None:                         # a studio added beside an installed KernelBox
        kbox = json.loads(read_secrets([KBOX_SECRET])[KBOX_SECRET].get("KBOX_MCP_TOKENS_JSON") or "{}")
    write_private(CONF / "kbox-tokens.json", kbox)
    ns = argparse.Namespace(app=app_name, agent=["agent"], rotate=False, kbox_url=PENDING_URL,
                            kbox_token_file=str(CONF / "kbox-tokens.json"), kbox_agent=STUDIO_AGENT,
                            quiet=True,       # its "run `deploy.py secret` next": done here, below
                            label_suffix=label_suffix)
    studio_deploy.cmd_init(ns)
    modal.Secret.objects.create(app_name, {**studio_deploy.secret_env(ns), **none_copy, **STUDIO_POSTURE,
                                           MARK: "1"})
    say(f"studio tokens: minted into the Secret {app_name}")
    return json.loads((CONF / f"{app_name}.json").read_text())


def worker_environment(opts: dict, kbox_sfx: str | None, rel: dict) -> dict:
    """The router and GPU deploy use the same inputs with or without a studio."""
    prebuilt = bool(rel)
    kenv = {"SASS_SCHED_DATA": str(BUNDLE), "KBOX_MCP_GPU_TASK_TIMEOUT_S": "300",
            "KBOX_MODAL_BINS_OVERRIDE": "installer image: no git checkout and no KernelScope "
                                        "serve to compare with; the pinned binaries ship in it",
            "KBOX_TRUSTED_POSTURE_AGENTS": ",".join(TRUSTED_AGENTS),
            "KBOX_MCP_GPU_PER_AGENT_CAP": str(GPU_PER_AGENT_CAP),
            "KBOX_MCP_MIN_CONTAINERS": "0",
            "KBOX_SWEEP_SCHEDULE": "on" if opts["sweep_schedule"] else "off"}
    if opts["gpu"]:
        kenv["KBOX_MCP_MODAL_GPU"] = opts["gpu"]     # the router's default (baked into its image)
    if opts.get("gpu_snapshots"):
        kenv["KBOX_GPU_MEMORY_SNAPSHOT"] = "1"
    if kbox_sfx:
        kenv[KBOX_LABEL_SUFFIX_ENV] = kbox_sfx       # the router's address label (kernelbox.modal_shared)
    if prebuilt:
        kenv["KBOX_PREBUILT_IMAGES"] = "1"           # the tracked record, checked by the deploy
        if rel["paths"][0] != KBOX_RECORD:
            kenv["KBOX_PACKAGE"] = opts["package"]   # the deploy reads the package's own record
    return kenv


def install(a) -> None:
    import modal
    from concurrent.futures import ThreadPoolExecutor
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    ph = Phases.from_env()
    if len(ph.rows):
        say(f"bootstrap started {T_START - ph.t0:.1f} s after the cell")
    env, inf = environment(), info()
    if a.app in RESERVED or a.app.startswith("kbox-"):
        die(f"--app {a.app!r} is one of the installer's or KernelBox's own names")
    run_id = f"{os.environ.get('MODAL_TASK_ID') or os.getpid()}-{secrets.token_hex(4)}"
    os.environ.pop("KG_CPU_ONLY", None)        # only --cpu-only decides, never an inherited value
    os.environ.pop(studio_deploy.ENDPOINT_KEY_SECRET_ENV, None)    # nor whether the key's Secret is attached
    os.environ.pop(STUDIO_LABEL_SUFFIX_ENV, None)     # nor the address suffixes: the recovered ones
    os.environ.pop(KBOX_LABEL_SUFFIX_ENV, None)

    try:
        t = time.time()
        f_set = _beside(studio_settings, a.app)
        with ThreadPoolExecutor(6) as pool:
            f_ls = pool.submit(take_lease, run_id, bool(a.take_lease),
                               request_id=getattr(a, "installer_request", None))
            f_ks, f_ss = pool.submit(secret_exists, KBOX_SECRET), pool.submit(secret_exists, a.app)
            f_ek = pool.submit(secret_exists, studio_deploy.endpoint_key_secret(a.app))
            f_ap, f_st = pool.submit(apps_here, env), pool.submit(read_state)
            held = f_ls.result()
            kbox_secret, studio_secret, apps, state = f_ks.result(), f_ss.result(), f_ap.result(), f_st.result()
            key_secret = f_ek.result()
        ph.mark("look around (Secrets, apps, record, settings, lease)", t)
        if held is not None:
            die(f"another installer has been running in environment {env!r} since "
                f"{time.strftime('%H:%M:%S UTC', time.gmtime(float(held.get('at') or 0)))}: wait for "
                f"it (a dead run's lease lapses after {LEASE_S // 60} min). Then repeat the same deploy.py command.")
        f_gpu = _beside(saved_gpu, a.app) if a.app in apps else None
        t = time.time()
        guard = guard_policy.decide(os.environ.get("KG_STUDIO_GUARD"), f_set.result)
        memory = memory_request(getattr(a, "memory_request", None),
                                os.environ.get(MEMORY_REQUEST_ENV), f_set.result)
        ph.mark("the studio's settings (what was left of the read beside)", t)
        _install(a, ph, env, inf, kbox_secret, studio_secret, apps, state, modal, ThreadPoolExecutor,
                 guard, f_gpu and f_gpu.result, memory, key_secret)
    finally:
        drop_lease(run_id)


def _install(a, ph, env, inf, kbox_secret, studio_secret, apps, state, modal, ThreadPoolExecutor,
             guard=(False, ""), saved_gpu_read=None, memory=None, key_secret=False) -> None:
    guard_on, guard_why = guard
    kbox_live = KBOX_APP in apps or KBOX_GPU_APP in apps
    gk, gs = {}, {}
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    key_name = studio_deploy.endpoint_key_secret(a.app)
    # Every Secret of an app this run deploys is read, even when the record vouches for it, because its
    # copy of the app's address suffix must agree with the record's (recover_label_suffix); it also gives a
    # lost record the owner, the mode and KernelBox's mark. A kept cpu-only run leaves KernelBox alone, so it
    # reads KernelBox's Secret only when there is no record. The endpoint key's Secret, which a GPU studio's
    # functions attach, is read only for the key no named Secret may hold (secret_keys() leaves the key out).
    have_record = bool(state and state.get("mark"))
    known = have_record and a.app in (state.get("studio_apps") or [])
    kept_cpu = getattr(a, "cpu_only", None) is True or (
        getattr(a, "cpu_only", None) is None and known and a.app in (state.get("cpu_only") or []))
    want = [n for n, ok in ((KBOX_SECRET, kbox_secret and not (have_record and kept_cpu)),
                            (a.app, studio_secret), (key_name, key_secret and not kept_cpu)) if ok]
    gkey: dict = {}
    if want:
        t = time.time()
        got = read_secrets(want)
        gk, gs, gkey = got.get(KBOX_SECRET, {}), got.get(a.app, {}), got.get(key_name, {})
        ph.mark("read the Secrets", t)
    kept = (state or {}).get("options")
    if kept is None:
        try:
            kept = json.loads(gk.get(OPTS) or "{}")
        except ValueError:
            kept = {}
    was_cpu = cpu_only_before(a.app, state, studio_secret, gs)
    named_cpu = getattr(a, "cpu_only", None)
    cpu = was_cpu if named_cpu is None else bool(named_cpu)
    ours_kbox = record_vouches_kbox(state) or bool(gk.get(MARK))
    # a cpu-only studio never touches KernelBox, so one this installer did not make is no clash
    if not cpu and ((kbox_secret and not ours_kbox) or (kbox_live and not kbox_secret)):
        die(f"environment {env!r} already runs a KernelBox this installer did not install "
            f"(the app {KBOX_APP!r} or the Secret {KBOX_SECRET!r} without its mark). The app "
            "name is fixed, so installing here would replace it: run me in a new environment "
            "(choose a new --env name and repeat the deploy.py command)")
    if studio_secret:
        ours = (a.app in ((state or {}).get("studio_apps") or [])) if state and state.get("mark") else (
            studio_is_ours(gk, gs) and bool(gs.get("KG_STUDIO_TOKENS_JSON")))
        if not ours and state and state.get("mark"):     # its Secret was read above
            ours = bool(gs.get(MARK)) and bool(gs.get("KG_STUDIO_TOKENS_JSON"))
        if not ours:
            die(f"the Secret {a.app!r} exists but this installer did not make it: install into a "
                "new environment with --env")
    if a.rotate_tokens and not studio_secret:
        die(f"--rotate-tokens replaces the tokens of an installation, and environment {env!r} has none yet. "
            "Check --env. Nothing was changed")
    if a.rotate_tokens and a.rotate_tokens != "owner" and cpu and kbox_live:
        die("KernelBox from an earlier GPU installation still runs here, with agent tokens this CPU-only studio "
            "does not replace. Stop it as docs/modal.md describes, or add --gpu to replace its tokens too. "
            "Nothing was changed")
    first = not kbox_secret
    opts = options(a, kept, inf["arches"])
    if not cpu and not opts["gpu"]:
        opts["gpu"] = check_gpu("L4", opts["package"])
    if cpu:
        cpu_only_clash(a, a.app, named_cpu is not None)
    arches = opts["arches"]
    rel = release(opts["package"])
    prebuilt = bool(rel)
    if prebuilt and rel["paths"][1] == STUDIO_RECORD and package_arches(opts["package"]) is not None:
        say(f"no {opts['package']} studio record in this installer: the unsuffixed one deploys, "
            f"on {','.join(inf['arches'])}")
        opts["arches"] = list(inf["arches"])
    if prebuilt:
        studio_arches_preflight(opts, kept, [x for x in (a.arches or "").split(",") if x],
                                opts["package"] if rel["paths"][1] != STUDIO_RECORD else "full")
        short = sorted(set(opts["arches"]) - set(inf["arches"]))
        if short:
            die(f"the prebuilt studio deploys {','.join(opts['arches'])}, and this installer carries "
                f"the scheduler bundle for {','.join(inf['arches'])} only (no {','.join(short)}): use "
                "an installer as new as the last one that ran here. Nothing was deployed")
    arches = opts["arches"]
    lacks = sorted(set(arches) - set(inf["arches"]))
    if lacks and not prebuilt:
        die(f"the {opts['package']} package needs the scheduler bundle for {','.join(arches)}, and "
            f"this installer carries {','.join(inf['arches'])} only (no {','.join(lacks)}); its "
            "images are built here: use an installer built with those --arches, or one with the "
            "package's release records")
    missing = [p for p in (R / "studio/cloud/app.py",) + (() if prebuilt else (
        R / "studio/kernelbox/build/modal-bins/sass", BUNDLE / "slim"))
        if not p.exists()]
    if missing:
        why = (f"{missing[0]} is missing: this is not a complete installer image"
               + ("" if prebuilt else " (it has no release records for prebuilt images either)"))
        if not a.stop_before_deploy:
            die(why)
        say(f"--stop-before-deploy: the deploys would refuse: {why}")
    if not cpu and not prebuilt and not a.stop_before_deploy and not shutil.which("zstd"):
        t = time.time()
        subprocess.run(["sh", "-c", "apt-get update -qq && apt-get install -y -qq zstd >/dev/null"],
                       check=False)
        if not shutil.which("zstd"):
            die("the zstd program is missing and could not be installed: KernelBox's deploy "
                "checks the scheduler bundle's zstd frames with it")
        ph.mark("install zstd (images built here)", t)
    # the region: a run that names no --region deploys an installed studio in the region its record keeps for it
    # (recorded_region), not in the one another studio's run left in the environment's shared options; with none
    # recorded, the options' region, as before. own_region: the record's table holds the studio's own entry, so
    # the plan line and the refusal below can say where the region came from
    recorded = recorded_region(state, a.app, kept)
    own_region = recorded_region(state, a.app, {}) is not None
    region = opts.get("region", DEFAULT_REGION)
    if getattr(a, "region", None) is None and recorded is not None:
        region = recorded
    region_said = ("" if region == DEFAULT_REGION else
                   f", region {region}" if region else ", region unpinned (Modal picks it)")
    region_from = ("; the region" + ("" if region_said else f" {region}")
                   + " is the one the installer's record keeps for this studio"
                   if own_region and getattr(a, "region", None) is None else "")
    if cpu:
        dflt = None
        say(("first install" if not studio_secret else "update (tokens kept)") + f" of {a.app}, "
            f"cpu-only (no KernelBox: nothing runs on a GPU), in environment {env!r}, from commit "
            f"{inf['commit'][:12]} (built {inf['built']}); arches {','.join(arches)}, memory snapshots "
            f"{'on' if opts['snapshots'] else 'off'}, studio guard schedule "
            f"{'on' if guard_on else 'off'} ({guard_why}), package {opts['package']}, memory request "
            + (f"{memory} GiB" if memory else f"as stored, else {MEMORY_REQUEST_DEFAULT_GIB} GiB")
            + region_said + (" (kept from the last run unless named)" if kept else "") + region_from
            + (f"; prebuilt images ({rel['paths'][1]})" if prebuilt else "; images built here"))
        if kbox_live:
            running = [n for n in (KBOX_APP, KBOX_GPU_APP) if n in apps]
            say(f"KernelBox ({' and '.join(running)}) stays deployed here as it is, for any other "
                "studio and for agents that hold its tokens; this studio no longer uses it. To stop "
                "it: " + " and ".join(f"`modal app stop -e {env} {n}`" for n in running))
    else:
        dflt = None if opts["gpu"] else wake_gpu({})      # no --gpu: the router's default, named
        gpu_said = opts["gpu"] or (f"{dflt} (KernelBox's default)" if dflt else "KernelBox's default")
        say(("first install" if first else "update (tokens kept)") + f" of {KBOX_APP} + {a.app} "
            f"in environment {env!r}, from commit {inf['commit'][:12]} (built {inf['built']}); "
            f"arches {','.join(arches)}, memory snapshots "
            f"{'on' if opts['snapshots'] else 'off'}, cache-sweep schedule "
            f"{'on' if opts['sweep_schedule'] else 'off'}, GPU worker snapshots "
            f"{'on' if opts.get('gpu_snapshots') else 'off'}, studio guard schedule "
            f"{'on' if guard_on else 'off'} ({guard_why}), package {opts['package']}, default GPU "
            f"{gpu_said}, memory request "
            + (f"{memory} GiB" if memory else f"as stored, else {MEMORY_REQUEST_DEFAULT_GIB} GiB")
            + region_said + (" (kept from the last run unless named)" if kept else "") + region_from
            + (f"; prebuilt images ({', '.join(rel['paths'])})" if prebuilt else "; images built here"))
        if was_cpu:
            say(f"studio {a.app!r} was cpu-only: it gets KernelBox now (minted and deployed if "
                "there is none), and is redeployed with GPU runs on")

    # Each address suffix before anything that writes a Secret or deploys, the schedule probe included: a run
    # that cannot tell which address an app keeps changes nothing. A cpu-only run leaves KernelBox's as the
    # record has it. What this run changes from here on is listed, so a deploy that fails names it.
    t = time.time()
    changed: list = []
    guard = studio_deploy.deploy_guard
    for secret_name, held_keys in ((a.app, gs), (key_name, gkey)):
        if held_keys.get(STUDIO_LABEL_SUFFIX_ENV) is not None:
            die(f"the Secret {secret_name} holds {STUDIO_LABEL_SUFFIX_ENV}, the name the studio's deploy takes its "
                f"address suffix from, which no named Secret may hold (this installer's copy is "
                f"{STUDIO_LABEL_SUFFIX_COPY}): remove that key from the Secret {secret_name} on Modal's Secrets "
                "page, then run again. Nothing was deployed")
    table = (state or {}).get("label_suffix") or {}      # not a table: recorded_label_suffix refuses it below
    other_sfxs = {k: record_suffix(v, f"the record's label_suffix of {k!r}")
                  for k, v in (table.items() if isinstance(table, dict) else ()) if k != a.app}
    studio_running, kbox_running = a.app in apps, not cpu and KBOX_APP in apps
    studio_hosts, kbox_host = live_hosts(a.app, env, studio_running, kbox_running)
    source = functools.cache(lambda: studio_deploy.web_source(env))
    stopped = functools.cache(lambda: stopped_apps(env))
    # main's installer kept no suffixes: its record's table holds no entry for the studio, and its Secret no copy
    studio_sfx = recover_label_suffix(
        f"studio {a.app!r}", recorded_label_suffix(state, a.app),
        secret_label_suffix(gs, STUDIO_LABEL_SUFFIX_COPY, a.app),
        [(a.app, studio_hosts["Web"]), (f"{a.app}-np", studio_hosts["WebNP"])] if studio_running else None,
        lambda: a.app in stopped(), source,
        f"set {STUDIO_LABEL_SUFFIX_COPY} in the Secret {a.app} to the suffix in the address its people use "
        f"({studio_deploy.NO_SUFFIX} for one that ends in {a.app}), then run again",
        none_shown=(studio_secret and gs.get(STUDIO_LABEL_SUFFIX_COPY) is None and known
                    and a.app not in (table if isinstance(table, dict) else {})))
    kbox_sfx = None if cpu else recover_label_suffix(
        "KernelBox's router", recorded_label_suffix(state, None),
        secret_label_suffix(gk, KBOX_LABEL_SUFFIX_COPY, KBOX_SECRET),
        [(KBOX_ROUTER_LABEL, kbox_host)] if kbox_running else None,
        lambda: KBOX_APP in stopped(), source,
        f"set {KBOX_LABEL_SUFFIX_COPY} in the Secret {KBOX_SECRET} to the suffix in KernelBox's MCP URL "
        f"({studio_deploy.NO_SUFFIX} for one that ends in {KBOX_ROUTER_LABEL}), then run again",
        none_shown=(bool(kbox_secret) and gk.get(KBOX_LABEL_SUFFIX_COPY) is None and record_vouches_kbox(state)
                    and "kbox_label_suffix" not in state))
    kept_kbox_sfx = kbox_sfx if kbox_sfx is not None else (
        record_suffix(state["kbox_label_suffix"], "the record's kbox_label_suffix")
        if state and "kbox_label_suffix" in state else None)      # a cpu-only run keeps the record's
    # a run that names another --region than the one the record keeps for an installed studio (recorded, above),
    # its Secret deleted or not, refuses; no host is read for it, because a host's region part need not be the
    # pin, a record that keeps none for the studio is not compared, and neither is KernelBox's router, whose
    # region no record keeps. Installed means deployed once: the record lists the studio, or Modal's app list
    # shows it running or stopped. A Secret alone is not enough, because a first run that stopped before its
    # deploys (--stop-before-deploy, or one cut off) leaves the studio's Secret and no address to keep
    deployed_once = known or studio_running or a.app in stopped()
    if deployed_once and recorded is not None and region != recorded:
        recorded_said = f"the region {recorded}" if recorded else "its region left to Modal"
        die(f"studio {a.app!r} "
            + (f"was installed with {recorded_said} (the installer's record)" if own_region else
               "has no region of its own in the installer's record, and the environment's shared options, which the "
               f"last run of any studio here kept, say it was installed with {recorded_said}")
            + ", and this run "
            + (f"pins the region {region}" if region else "leaves the region to Modal")
            + ", which could move its address" + ("" if own_region else " if the shared region is where it runs")
            + ": run with --region " + (recorded or '""') + ("" if own_region else " if it is")
            + ", or install into a new environment"
            + ("" if own_region else ". Where studios here run in different regions, that shared region may be "
               "another studio's, and running with it would move this one, so install into a new environment then")
            + ". Nothing was deployed")
    if not a.stop_before_deploy:
        # each suffix copied into its app's Secret where the copy is missing or says another, so a run whose
        # record is lost finds it. "" is written as NO_SUFFIX over a copy that names a suffix, and over a missing
        # copy of an app that is not running, whose deploy below reads the copy because Modal names no address
        # for it. Before the side-by-side writes below, so none of them races these
        for name, made, key, suffix, got, running in (
                (KBOX_SECRET, kbox_secret, KBOX_LABEL_SUFFIX_COPY, kbox_sfx, gk, kbox_running),
                (a.app, studio_secret, STUDIO_LABEL_SUFFIX_COPY, studio_sfx, gs, studio_running)):
            if suffix is None:
                continue
            want = suffix or (studio_deploy.NO_SUFFIX if got.get(key) is not None or not running else None)
            if made and want is not None and got.get(key) != want:
                modal.Secret.from_name(name).update({key: want})
                changed.append(f"the copy of the address suffix in the Secret {name}")
    ph.mark("the address suffixes (record, Secrets, live addresses)", t)

    # a cpu-only run deploys no KernelBox, so its sweep (kept for a later GPU run) asks for no slot
    need = schedule_need(apps, a.app, dict(opts, sweep_schedule=False) if cpu else opts, kept,
                         guard_on, state)
    probe: dict = {}
    if need["guard"] + need["sweep"]:
        def probe_run():
            t0 = time.time()
            try:
                probe["refused"] = schedule_probe(env, need["guard"] + need["sweep"])
            except Exception as exc:        # noqa: BLE001 - unknown: the deploys still meet Modal's check
                probe["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            probe["took"] = (t0, time.time())
        th = threading.Thread(target=probe_run)
        th.start()
    else:
        th = None
    t = time.time()
    senv = {"KG_STUDIO_CONFIG_DIR": str(CONF)}
    dpy = [sys.executable, str(R / "studio/cloud/deploy.py")]
    kbox = studio = None
    if a.rotate_tokens and not a.stop_before_deploy:
        # before the deploys below, so every container they start reads the new tokens; the hand-back gives them
        held = dict(gs, **{STUDIO_LABEL_SUFFIX_COPY: studio_sfx or studio_deploy.NO_SUFFIX})   # as repaired above
        studio, kbox = rotate_tokens(a.rotate_tokens, a.app, held, gk if kbox_secret and not cpu else None,
                                     lambda name, keys: modal.Secret.from_name(name).update(keys))
        changed.append(f"the tokens that --rotate-tokens {a.rotate_tokens} names (replaced in the Secrets)")
        say(f"tokens: replaced {a.rotate_tokens}; the deploys below restart the services with them")
    jobs = []
    with ThreadPoolExecutor(3) as pool:
        if first and not cpu:
            kbox = mint_kbox_tokens()
            jobs.append(pool.submit(modal.Secret.objects.create, KBOX_SECRET,
                                    {"KBOX_MCP_TOKENS_JSON": json.dumps(kbox), MARK: "1",
                                     KBOX_LABEL_SUFFIX_COPY: kbox_sfx or studio_deploy.NO_SUFFIX}))
        if studio_secret:
            f_studio = None
        elif cpu:
            f_studio = pool.submit(make_studio_secret, a.app, None, True, studio_sfx)
        else:
            f_studio = pool.submit(make_studio_secret, a.app, kbox, False, studio_sfx)
        if studio_secret and not cpu and not (first or was_cpu) and not a.stop_before_deploy:
            # the studio's Secret names its KernelBox token and its lane, as a new install's does
            # (deploy.py); a switch back to GPUs writes them with the token (studio_kbox_token). The token
            # is copied from KernelBox's tokens, so an update mends a rotation cut off between the two Secrets
            own = (((kbox if kbox is not None else json.loads(gk.get("KBOX_MCP_TOKENS_JSON") or "{}"))
                    .get("agents") or {}).get(STUDIO_AGENT) or {}).get("token")
            jobs.append(pool.submit(lambda: modal.Secret.from_name(a.app).update(
                {"KSCOPE_KBOX_TOKEN_NAME": STUDIO_AGENT, **STUDIO_POSTURE,
                 **({"KBOX_MCP_TOKEN": own} if own else {})})))
        if studio_secret and not cpu and (first or was_cpu):
            # a cpu-only studio's Secret names no KernelBox yet: its token is KernelBox's (minted
            # now, or read from its Secret) and its URL pending until KernelBox deploys
            def studio_kbox_token():
                toks = kbox if kbox is not None else json.loads(
                    read_secrets([KBOX_SECRET])[KBOX_SECRET].get("KBOX_MCP_TOKENS_JSON") or "{}")
                modal.Secret.from_name(a.app).update(
                    {"KBOX_MCP_TOKEN": toks["agents"][STUDIO_AGENT]["token"],
                     "KSCOPE_KBOX_TOKEN_NAME": STUDIO_AGENT, **STUDIO_POSTURE,
                     **({"KBOX_MCP_URL": PENDING_URL} if was_cpu else {}),
                     # a dry run changes no studio's mode, so it leaves the mark as it is
                     **({CPU_MARK: "0"} if was_cpu and not a.stop_before_deploy else {})})
            jobs.append(pool.submit(studio_kbox_token))
        if studio_secret and cpu and not a.stop_before_deploy:
            # a switched studio's Secret keeps KernelBox's token, so a lost record would read it as
            # a GPU studio; every cpu-only run writes the mark, so a failed switch back leaves none
            jobs.append(pool.submit(lambda: modal.Secret.from_name(a.app).update({CPU_MARK: "1"})))
        jobs.append(pool.submit(lambda: modal.Volume.from_name(STATE_VOL, create_if_missing=True).hydrate()))
        # KernelScope's endpoint key, made once and never replaced (deploy.py endpoint-key), so every
        # endpoint_id the studio saves stays checkable across its redeploys; a cpu-only studio calls no
        # KernelBox, so it neither makes nor attaches one (deploy.py deploy)
        make_key = not cpu and not key_secret and not a.stop_before_deploy
        if make_key:
            jobs.append(pool.submit(studio_deploy.create_endpoint_key, key_name))
        for j in jobs:
            j.result()
        if first and not cpu:
            say(f"KernelBox tokens: minted into the Secret {KBOX_SECRET}")
        if make_key:
            say(f"endpoint key: made the Secret {key_name}, never printed")
        if f_studio is not None:
            studio = f_studio.result()
    changed += [what for what, done in (
        (f"the Secret {KBOX_SECRET} (KernelBox's tokens, new)", first and not cpu),
        (f"the Secret {a.app} (the studio's tokens, new)", not studio_secret),
        (f"the KernelBox token and lane in the Secret {a.app}",
         studio_secret and not cpu and (first or was_cpu or not a.stop_before_deploy)),
        (f"the cpu-only mark in the Secret {a.app}", studio_secret and cpu and not a.stop_before_deploy),
        (f"the Secret {key_name} (a new endpoint key)", make_key)) if done]
    ph.mark("tokens and Secrets (side by side)", t)
    web_label, web_np_label = studio_deploy.web_labels(a.app, studio_sfx)
    say(f"{LABEL_LINE} studio={web_label} studio_np={web_np_label}"
        + ("" if cpu else f" kernelbox={KBOX_ROUTER_LABEL}" + (f"-{kbox_sfx}" if kbox_sfx else "")))

    if th is not None:
        t = time.time()
        th.join()
        t0, t1 = probe.get("took", (t, time.time()))
        ph.rows.append(("check scheduled-function room (beside)", t0 - ph.t0, t1 - t0))
        if "error" in probe:
            say(f"could not check the workspace's scheduled-function room ({probe['error']}); "
                "the deploys meet Modal's own check")
        elif probe.get("refused"):
            deployed, limit = probe["refused"]
            msg, guard_fits = schedule_plan(deployed, limit, need)
            if msg:
                if a.stop_before_deploy:
                    print("\n".join(["", "Timings (s):"] + ph.table()), flush=True)
                die(msg)
            if need["guard"] and not guard_fits:
                guard_on = False
                say(f"Modal allows {limit} scheduled functions per workspace and yours has "
                    f"{'its limit' if deployed is None else deployed}: the studio is deployed "
                    f"without its guard, so warm_minutes acts as 60 (the settings ask for more: "
                    f"{guard_why}). Free a slot and run again to schedule it")
    if a.stop_before_deploy:
        say("--stop-before-deploy: stopping where the deploys would start")
        print("\n".join(["", "Timings (s):"] + ph.table()), flush=True)
        return

    named_memory = getattr(a, "memory_request", None)
    if named_memory is not None:
        t = time.time()
        try:
            write_memory_request(a.app, named_memory)
        except Exception as exc:                # noqa: BLE001
            die(f"could not keep --memory-request {named_memory} in the studio's settings (Dict "
                f"{a.app}-state: {type(exc).__name__}: {str(exc)[:200]}); nothing deployed: run again")
        changed.append(f"the memory request in the studio's settings (Dict {a.app}-state)")
        ph.mark("the memory request into the studio's settings", t)

    kenv = worker_environment(opts, kbox_sfx, rel)
    kpy = R / "studio/kernelbox/python"
    waking = a.wake if a.wake is not None else opts["package"] == "fast"
    tok = (((kbox or {}).get("agents") or {}).get(STUDIO_AGENT) or {}).get("token")
    if cpu:          # the studio alone: no KernelBox to wake, no GPU worker
        woke = Wake(None, None, None, ph) if waking else None
    else:
        woke = Wake(tok, wake_gpu(kenv), spawn_trusted_gpu, ph, gpu_gated=True) if waking else None
    t_k = time.time()
    kev = {"router": threading.Event(), "gpu": threading.Event()}
    kside: dict = {}

    def kbox_line(line):
        if line.startswith(KBOX_ROUTER_READY):
            kev["router"].set()
        elif line.startswith((KBOX_GPU_READY, KBOX_GPU_FAILED)):
            kside["gpu_at"] = time.time()
            kside["gpu_ok"] = line.startswith(KBOX_GPU_READY)
            kev["gpu"].set()
            if woke:
                woke.gpu_ready(kside["gpu_ok"])
    kproc = None if cpu else start([sys.executable, "-m", "kernelbox.deploy", "deploy", "--env", env],
                                   kpy, kenv, on_line=kbox_line)
    try:
        def kbox_side():
            while not kev["router"].wait(0.25):
                if kproc.poll() is not None:
                    break
            kside["at"] = time.time()
            if kev["router"].is_set():
                kside["rc"] = 0
            else:
                kside["rc"] = kproc.wait()      # ended without the line: failed, or a deploy from before it
            if kev["router"].is_set():        # the line came while the output drained: the router is up
                kside["rc"] = 0
            if kside["rc"] == 0:
                try:
                    kside["url"] = kbox_endpoint()
                except Exception as exc:            # noqa: BLE001 - refused below, in this thread
                    kside["error"] = exc
                    return
                if woke:
                    woke.kernelbox(kside["url"])
        kth = None if cpu else threading.Thread(target=kbox_side, daemon=True, name="kernelbox-deploy")
        if kth is not None:
            kth.start()
        t_s = time.time()
        _repo_packages_on_path()
        from kerneltools.gpu_catalog import gpu_type_to_sm_arch
        seed_arch = "sm_120a" if cpu else gpu_type_to_sm_arch(opts.get("gpu") or "L4")
        if seed_arch not in arches:
            die(f"No starting kernels for {seed_arch}. Select a GPU with shipped scheduler data.")
        sdenv = {"KG_STUDIO_SEED_ARCH": seed_arch, "KG_STUDIO_APP": a.app, "KG_STUDIO_ARCHES": ",".join(arches), "KG_STUDIO_REGION": region,
                 "KG_STUDIO_SNAPSHOT": "1" if opts["snapshots"] else "0",
                 guard_policy.ENV: "on" if guard_on else "off"}
        if cpu:
            sdenv["KG_CPU_ONLY"] = "1"                   # app.py hands it to the containers (its Secret)
        else:
            sdenv[studio_deploy.ENDPOINT_KEY_SECRET_ENV] = "1"   # the key's Secret, kept or made above
        if memory is not None:
            sdenv[MEMORY_REQUEST_ENV] = str(memory)      # app.py's deploy decides from it
        if studio_sfx:
            sdenv[STUDIO_LABEL_SUFFIX_ENV] = studio_sfx  # the web functions' labels (app.py WEB_LABEL)
        # this supported deploy's mark, which app.py's import asks for before it checks the live addresses
        # itself (rsi_core.deploy_guard.unsupported_deploy): this process's id, for its own `modal deploy`
        # child alone; a lookup that fails after the Secret writes above leaves a partial install
        sdenv = guard.supported_child_env(sdenv)
        if prebuilt:
            sdenv["KG_STUDIO_IMAGE"] = "1"               # the tracked record, checked by app.py
            if rel["paths"][1] != STUDIO_RECORD:
                sdenv["KG_STUDIO_PACKAGE"] = opts["package"]
        stail: list = []
        sproc = start([sys.executable, "-m", "modal", "deploy", "-e", env, str(R / "studio/cloud/app.py")],
                      R, sdenv, tail=stail)
        sside: dict = {}
        early = woke is not None and not studio_secret

        def studio_side():
            nonlocal guard_on
            rs = sproc.wait()
            if rs and guard_on and SCHED_QUOTA.search("".join(stail)):
                guard_on = False
                say(f"Modal refused the studio's guard schedule (no scheduled-function slot left): "
                    f"deploying the studio without it, so warm_minutes acts as 60 ({guard_why}). "
                    "Free a slot and run again to schedule it")
                sdenv[guard_policy.ENV] = "off"
                rs = start([sys.executable, "-m", "modal", "deploy", "-e", env,
                            str(R / "studio/cloud/app.py")], R, sdenv).wait()
            sside["rc"], sside["at"] = rs, time.time()
            if rs:
                return
            t = time.time()
            try:
                sside["web"] = studio_web_urls(a.app, on_web=woke.studio if early else None)
            except Exception as exc:                # noqa: BLE001 - refused below, in this thread
                sside["error"] = exc
            sside["urls"] = (t, time.time())
        sth = threading.Thread(target=studio_side, daemon=True, name="studio-deploy")
        sth.start()
        kbox_url = None
        if kth is not None:
            kth.join()
            rk = kside["rc"]
            ph.rows.append(("deploy KernelBox (its router's app)", t_k - ph.t0, kside["at"] - t_k))
            if rk:
                sth.join()
                done = partial(changed + ([f"the studio {a.app} (deployed)"] if sside.get("rc") == 0 else []))
                if rk == SWEEP_RC:
                    die(f"Modal allows {SCHEDULE_LIMIT} scheduled functions per workspace, and yours has no "
                        "slot left for KernelBox's daily cache sweep; it is optional: leave it off (default): "
                        f"run again without --sweep-schedule. {done}")
                die(f"KernelBox's deploy failed (exit {rk}), as its output above says. {done}")
            changed.append("KernelBox (deployed)")
            if "error" in kside:
                sth.join()
                die(f"KernelBox deployed, but its MCP URL cannot be read ({kside['error']}). "
                    + partial(changed + ([f"the studio {a.app} (deployed)"] if sside.get("rc") == 0 else [])))
            t = time.time()
            kbox_url = kside["url"]
            # also over the placeholder a run that stopped before its deploys left (--stop-before-deploy)
            if (kbox_url != (state or {}).get("kbox_url") or gs.get("KBOX_MCP_URL") == PENDING_URL
                    or not studio_secret or was_cpu):
                modal.Secret.from_name(a.app).update({"KBOX_MCP_URL": kbox_url})
                changed.append(f"KernelBox's URL in the Secret {a.app}")
            ph.mark("KernelBox's address to the studio", t)
        sth.join()
        ph.rows.append(("deploy the studio", t_s - ph.t0, sside["at"] - t_s))
        if sside["rc"]:
            die(f"the studio's deploy failed (exit {sside['rc']}), as its output above says. {partial(changed)}")
        if "error" in sside:
            raise sside["error"]
        web = sside["web"]
        if woke and not early:
            woke.studio(web[0])                 # an update: now that its Secret names KernelBox's URL
        urls = urls_text(*web)
        t0u, t1u = sside["urls"]
        ph.rows.append(("the studio's URLs", t0u - ph.t0, t1u - t0u))
        # a cpu-only run deploys no KernelBox, so the record keeps the URL of the one it knows
        rec = {"mark": 1, "options": opts, "kbox_url": (state or {}).get("kbox_url") if cpu else kbox_url,
               "commit": inf["commit"],
               "package": opts["package"],
               "studio_apps": sorted(set(((state or {}).get("studio_apps") or []) + [a.app])),
               "guard": {**((state or {}).get("guard") or {}), a.app: guard_on},
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        cpu_apps = sorted((set((state or {}).get("cpu_only") or []) - {a.app}) | ({a.app} if cpu else set()))
        if cpu_apps:                      # each studio's own mode (absent: every studio has GPUs)
            rec["cpu_only"] = cpu_apps
        # each studio's address suffix and KernelBox's, "" for one with none, so a later run whose app is
        # stopped still knows it (absent: an app the record knows nothing of)
        rec["label_suffix"] = {**other_sfxs, a.app: studio_sfx}
        if kept_kbox_sfx is not None:
            rec["kbox_label_suffix"] = kept_kbox_sfx
        # the region each studio last deployed in, the default included, so a later run of that studio is compared
        # with its own (recorded_region), whatever another studio's run keeps in the shared options
        regions = (state or {}).get("region")
        rec["region"] = {**(regions if isinstance(regions, dict) else {}), a.app: region}
        werr: list = []

        def write():
            try:
                write_state(rec)
            except BaseException as exc:        # noqa: BLE001 - raised below, in this thread
                werr.append(exc)
        writer = threading.Thread(target=write)
        writer.start()
        try:
            if cpu:
                say(f"the studio deployed in {time.time() - ph.t0:.0f} s (cpu-only: no KernelBox)"
                    + ("; the wake goes on and reports below" if woke else ""))
            else:
                say(f"both apps deployed in {time.time() - ph.t0:.0f} s"
                    + ("" if kev["gpu"].is_set() else
                       f" (KernelBox's GPU app {KBOX_GPU_APP} still importing its image: GPU runs wait "
                       "for it, and say so)")
                    + ("; the wake goes on and reports below" if woke else ""))
                two = two_defaults(saved_gpu_read, opts["gpu"] or dflt)
                if two:
                    say(two)
            timing = ["", "Timings so far (s):"] + ph.table()
            if cpu and studio is not None:
                show_tokens(a, urls, studio=studio, extra=timing, cpu_only=True)
            elif cpu:
                hand_back_data({"app": a.app, "urls": urls.strip(), "cpu_only": True,
                                "tokens_unchanged": True})
                hand_back([urls.strip(), CPU_ONLY_LINE, "Updated. The tokens are unchanged: "
                           "uv run deploy.py tokens restores the private file."] + timing)
            elif first or studio is not None or was_cpu:    # was cpu-only: KernelBox's tokens are new to it
                show_tokens(a, urls, kbox=kbox, studio=studio, kbox_url=kbox_url, extra=timing,
                            cpu_only=False)
            else:
                hand_back_data({"app": a.app, "urls": urls.strip(), "cpu_only": False,
                                "tokens_unchanged": True})
                hand_back([urls.strip(), "Updated. The tokens are unchanged: uv run deploy.py tokens "
                           "restores the private file."] + timing)
            if opts["snapshots"]:      # prime the new snapshot (it needs the owner token: this run's)
                if (CONF / f"{a.app}.json").exists():
                    t = time.time()
                    run(dpy + ["prime", "--env", env, "--app", a.app], R, senv)
                    ph.mark("prime the studio's snapshot (after the tokens)", t)
                else:
                    say("snapshots: not primed (an update holds no token here); the first starts take them")
            t = time.time()
            if kproc is not None:
                rg = kproc.wait()
                if not kev["gpu"].is_set():             # a deploy that ended without its GPU line
                    kside["gpu_at"], kside["gpu_ok"] = time.time(), rg == 0
                    if woke:
                        woke.gpu_ready(rg == 0)
                ph.rows.append(("deploy KernelBox's GPU app (beside; GPU runs wait for it)", t_k - ph.t0,
                                kside["gpu_at"] - t_k))
                if rg == 0:
                    say(f"KernelBox's GPU app deployed {kside['gpu_at'] - ph.t0:.0f} s after the start "
                        f"({max(0.0, kside['gpu_at'] - t):.0f} s after the tokens)")
            if woke:
                say("wake: " + "; ".join(f"{k} {v}" for k, v in woke.result().items()))
            if kproc is not None and rg:
                die(f"KernelBox's GPU app failed to deploy (exit {rg}; its output is above): the studio, "
                    "KernelBox's MCP and compiles work, GPU runs are refused until you run the "
                    "installer again")
        finally:
            writer.join()
        if werr:
            raise werr[0]
        ph.save_app_times()
        say(f"done in {time.time() - ph.t0:.0f} s")
        print("\n".join(["", "Timings (s):"] + ph.table()), flush=True)
    finally:
        if kproc is not None and kproc.poll() is None:
            say("waiting for KernelBox's deploy (its GPU app) to end before exiting")
            kproc.wait()


def live_hosts(app_name: str, env: str, studio: bool, kbox: bool) -> tuple:
    """``({"Web": host, "WebNP": host}, KernelBox's router host)`` as Modal serves them in ``env`` (this
    container's) now, each asked only when that app is running (``studio``, ``kbox``) and else None; a host
    is None where that function is not deployed, and "" where Modal names no address. A lookup that fails
    refuses."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    from urllib.parse import urlsplit

    def host(url):
        return None if url is None else urlsplit(url).hostname or ""
    try:
        web = {fn: host(url) for fn, url in studio_deploy.live_web_urls(app_name, env).items()} if studio else None
        router = host(studio_deploy.live_router_url(env)) if kbox else None
    except Exception as exc:                    # noqa: BLE001 - said, and nothing changes
        die(f"the live addresses in environment {env!r} cannot be read ({type(exc).__name__}: {str(exc)[:200]}): "
            "run again. Nothing was deployed")
    return web, router


def kbox_endpoint() -> str:
    import modal
    try:
        url = modal.Function.from_name(KBOX_APP, "mcp_server").get_web_url()
    except Exception as exc:                    # noqa: BLE001 - the caller refuses with it
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from None
    if not url:
        raise RuntimeError("its mcp_server has no web URL")
    return url.rstrip("/") + "/mcp"


def studio_web_urls(app_name: str, on_web=None) -> tuple:
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    ns = argparse.Namespace(app=app_name)
    got: dict = {}

    def np_lookup():
        try:
            got["np"] = studio_deploy.web_url(ns, True)
        except BaseException as exc:          # noqa: BLE001 - raised below, in this thread
            got["error"] = exc
    th = threading.Thread(target=np_lookup, daemon=True, name="studio-np-url")
    th.start()
    web = studio_deploy.web_url(ns)
    if on_web is not None:
        on_web(web)
    th.join()
    if "error" in got:
        raise got["error"]
    return web, got["np"]


def urls_text(web: str, web_np: str) -> str:
    """deploy.py urls' lines, from the URLs already read."""
    import deploy as studio_deploy
    return studio_deploy.urls_lines(web, web_np)


def wake_gpu(kenv: dict) -> str:
    try:
        _repo_packages_on_path()
        from kernelbox.mcp import settings as ksettings
        return ksettings.env_value("modal_gpu", {**os.environ, **kenv})
    except Exception as exc:                    # noqa: BLE001 - the router's catalog says it then
        say(f"wake: KernelBox's default GPU not read here ({type(exc).__name__}); the router names it")
        return None


WAKE_WAIT_S = 15        # how long the install waits for the wake-up answers (they go on regardless)
GPU_APP_WAIT_S = 1800   # how long the GPU wake waits for KernelBox's GPU app (kernelbox.gpu_app_state)


def _http(url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = WAKE_WAIT_S):
    """(status, headers, body) of one request; an HTTP error status is an answer too."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers, r.read(1 << 20)
    except urllib.error.HTTPError as e:
        return e.code, e.headers, b""


def _mcp(url: str, token: str, method: str, params: dict, session: str | None, rid: int):
    """One MCP JSON-RPC call over streamable HTTP: (result, session id)."""
    hdr = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
           "Authorization": f"Bearer {token}"}
    if session:
        hdr["Mcp-Session-Id"] = session
    body = {"jsonrpc": "2.0", "method": method, "params": params}
    if rid:
        body["id"] = rid
    code, h, raw = _http(url, json.dumps(body).encode(), hdr)
    if code >= 300:
        raise RuntimeError(f"HTTP {code} on {method}")
    session = (h.get("Mcp-Session-Id") if h else None) or session
    if not rid:
        return None, session
    text = raw.decode("utf-8", "replace")
    if "text/event-stream" in (h.get("Content-Type", "") if h else ""):
        text = next((ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:")), "{}")
    msg = json.loads(text or "{}")
    if "error" in msg:
        raise RuntimeError(f"{method}: MCP error {msg['error'].get('code')}")
    return msg.get("result") or {}, session


class Wake:

    def __init__(self, token, gpu, spawn_gpu=None, phases=None, gpu_gated=False):
        self.token, self.gpu, self.spawn_gpu, self.ph = token, gpu, spawn_gpu, phases
        self.out: dict = {}
        self.threads: list = []
        self.gpu_up = threading.Event()
        self.gpu_ok, self.gpu_up_at = True, None
        if not gpu_gated:
            self.gpu_ready(True)

    def gpu_ready(self, ok: bool = True):
        """KernelBox's GPU app is deployed (``ok``) or failed: the GPU part goes on."""
        if not self.gpu_up.is_set():
            self.gpu_ok, self.gpu_up_at = bool(ok), time.time()
            self.gpu_up.set()

    def _go(self, name, fn, *args):
        t0 = time.time()

        def run():
            try:
                fn(*args)
            except Exception as exc:        # noqa: BLE001 - best effort: say what, never the reply
                self.out.setdefault(name, f"no answer ({type(exc).__name__})")
            if self.ph is not None:
                self.ph.rows.append((f"wake: {name} (beside)", t0 - self.ph.t0, time.time() - t0))
        th = threading.Thread(target=run, daemon=True, name=f"wake-{name}")
        th.start()
        self.threads.append((name, th, t0 + WAKE_WAIT_S))

    def kernelbox(self, url):
        if self.gpu and self.spawn_gpu:
            self._go("gpu", self._gpu_when_ready, self.gpu, "")
        if url:
            self._go("kernelbox", self._router, url)

    def studio(self, url):
        if url:
            self._go("studio", self._studio, url)

    def _gpu_when_ready(self, gpu, why):
        if not self.gpu_up.wait(GPU_APP_WAIT_S):
            self.out["gpu" if not why else f"gpu {gpu}"] = (
                f"not started: KernelBox's GPU app not deployed after {GPU_APP_WAIT_S} s")
            return
        if not self.gpu_ok:
            self.out["gpu" if not why else f"gpu {gpu}"] = (
                "not started: KernelBox's GPU app failed to deploy")
            return
        self._gpu(gpu, why)

    def _gpu(self, gpu, why):
        t = time.time()
        self.spawn_gpu(gpu)
        self.out["gpu" if not why else f"gpu {gpu}"] = (
            f"one {gpu} worker starting (trusted pool, {time.time() - t:.1f} s to ask){why}")

    def _studio(self, url):
        t = time.time()
        code, _, _ = _http(url.rstrip("/") + "/lineinfo/")
        self.out["studio"] = f"answered ({code}) in {time.time() - t:.1f} s"

    def _router(self, url):
        t = time.time()
        if not self.token:                 # an update holds no token: a refused call starts it too
            code, _, _ = _http(url, b"{}", {"Content-Type": "application/json"})
            self.out["kernelbox"] = f"answered ({code}) in {time.time() - t:.1f} s"
            return
        init = {"protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "cudaexplorer-installer", "version": "1"}}
        _, sess = _mcp(url, self.token, "initialize", init, None, 1)
        _mcp(url, self.token, "notifications/initialized", {}, sess, 0)
        res, _ = _mcp(url, self.token, "tools/call", {"name": "gpu_catalog", "arguments": {}}, sess, 2)
        cat = res.get("structuredContent") or {}
        if not cat and res.get("content"):
            try:
                cat = json.loads(res["content"][0].get("text") or "{}")
            except (ValueError, AttributeError, IndexError):
                cat = {}
        self.out["kernelbox"] = f"answered in {time.time() - t:.1f} s"
        dflt = cat.get("default_gpu_type")
        if dflt and dflt != self.gpu and self.spawn_gpu:
            self._gpu_when_ready(
                dflt, f"; the router's default, not the expected {self.gpu}" if self.gpu else "")
        elif not dflt and not self.gpu:
            self.out["gpu"] = "not started: the catalog names no default GPU"
        self._status(url, sess, t)

    def _status(self, url, sess, t):
        try:
            res, _ = _mcp(url, self.token, "tools/call", {"name": "server_status", "arguments": {}},
                          sess, 3)
        except Exception as exc:            # noqa: BLE001 - best effort: say what, never the reply
            self.out["kernelbox"] += f"; server_status no answer ({type(exc).__name__})"
            return
        if (res or {}).get("isError"):
            self.out["kernelbox"] += "; server_status failed (a tool error)"
            return
        self.out["kernelbox"] += f"; server_status warm in {time.time() - t:.1f} s"

    def result(self) -> dict:
        for name, th, deadline in self.threads:
            if self.gpu_up.is_set() and name in ("gpu", "kernelbox"):
                deadline = max(deadline, (self.gpu_up_at or 0) + WAKE_WAIT_S)
            th.join(max(0.0, deadline - time.time()))
            if th.is_alive():
                self.out.setdefault(name, f"still starting after {WAKE_WAIT_S} s")
        return dict(self.out)


def wake(web_url, kbox_url, kbox_token, spawn_gpu=None, gpu=None) -> dict:
    """Both parts at once (Wake), and their answers."""
    w = Wake(kbox_token, gpu, spawn_gpu)
    w.kernelbox(kbox_url)
    w.studio(web_url)
    return w.result()


def spawn_trusted_gpu(gpu: str) -> None:
    import modal
    _repo_packages_on_path()
    from kerneltools.gpu_arch import modal_gpu_request   # "H100" is Modal's strict "H100!"
    modal.Cls.from_name(KBOX_GPU_APP, "TrustedGpu").with_options(
        gpu=modal_gpu_request(gpu))().run_batch.spawn([])


def recorded_cpu_only(app: str) -> bool:
    """Whether studio ``app`` was installed cpu-only: the record's "cpu_only" list, or, with no
    readable record, its Secret (see cpu_only_before)."""
    try:
        st = read_state()
    except SystemExit:                          # unreadable: the studio's Secret tells
        st = None
    if st and st.get("mark") and app in (st.get("studio_apps") or []):
        return app in (st.get("cpu_only") or [])
    return cpu_only_before(app, None, True, read_secrets([app]).get(app) or {})


def studio_tokens(got: dict) -> dict:
    """The studio's tokens from its Secret (``got``: read_secrets' values), with the address suffix its copy
    keeps, so the token file a caller rebuilds from them (uv run deploy.py tokens) holds it as deploy.py init's
    does."""
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    tokens = json.loads(got.get("KG_STUDIO_TOKENS_JSON") or "{}")
    suffix = got.get(STUDIO_LABEL_SUFFIX_COPY)
    return {**tokens, "label_suffix": suffix} if studio_deploy.deploy_guard.is_label_suffix(suffix) else tokens


def live_kbox_url(app_name: str, held) -> tuple:
    """``(url, why)``: KernelBox's MCP URL as Modal reports its router now, which the studio's Secret then
    holds too (the URL ``held`` there may be the placeholder a run that stopped before its deploys left), or
    None and why there is none to hand back: no KernelBox is deployed, Modal names no address, or the lookup
    failed. The Secret's URL never stands in for the live one."""
    import modal
    import deploy as studio_deploy            # studio/cloud/deploy.py, beside this file
    try:
        live = studio_deploy.live_router_url(None)
    except Exception as exc:                    # noqa: BLE001 - said in the hand-back
        return None, f"unavailable: Modal's lookup of KernelBox's router failed ({type(exc).__name__}: {str(exc)[:200]})"
    if live is None:
        return None, "none: no KernelBox is deployed in this environment"
    if not live:
        return None, "unavailable: Modal names no address for KernelBox's router"
    url = live.rstrip("/") + "/mcp"
    if url != held:
        modal.Secret.from_name(app_name).update({"KBOX_MCP_URL": url})
        say(f"the Secret {app_name} named " + ("no KernelBox URL yet" if held == PENDING_URL else
                                               "another KernelBox URL") + "; it now names the one Modal reports")
    return url, ""


def show_tokens(a, urls: str = "", kbox=None, studio=None, kbox_url=None, extra=(),
                cpu_only=None) -> None:
    env = environment()
    if cpu_only is None:      # KernelBox's tokens in hand: a GPU install; else (`tokens`) the record says
        cpu_only = False if kbox is not None else recorded_cpu_only(a.app)
    if not urls:              # a cpu-only studio's are its own alone: no KernelBox is looked up or named
        urls = run([sys.executable, str(R / "studio/cloud/deploy.py"), "urls", "--env", env,
                    "--app", a.app] + (["--cpu-only"] if cpu_only else []), R, capture=True)
    if cpu_only:
        show_studio_tokens(urls, studio if studio is not None else studio_tokens(read_secrets([a.app])[a.app]),
                           extra, app=a.app)
        return
    kbox_why = ""
    if kbox is None or studio is None or kbox_url is None:
        got = read_secrets([a.app, KBOX_SECRET])
        studio = studio_tokens(got[a.app])
        kbox = json.loads(got[KBOX_SECRET].get("KBOX_MCP_TOKENS_JSON") or "{}")
        if kbox_url is None:        # a run hands the URL it read from Modal and put in the studio's Secret
            kbox_url, kbox_why = live_kbox_url(a.app, got[a.app].get("KBOX_MCP_URL"))
    lines = ["", "=== CUDA Explorer on Modal. Keep these in a password manager; uv run deploy.py tokens "
             "restores the private file ===", urls.strip(),
             f"studio owner token (the sign-in page and the console): {studio.get('owner')}"]
    lines += [f"studio agent token {aid!r} (CUDA Explorer MCP, the mcp URL above): {v.get('token')}"
              for aid, v in (studio.get("agents") or {}).items()]
    lines.append(f"KernelBox MCP URL: {kbox_url or kbox_why}")
    lines += [f"KernelBox token {aid!r} ({v.get('tier')}): {v.get('token')}"
              for aid, v in (kbox.get("agents") or {}).items()]
    keep = [f"{aid!r} (the studio's own)" if aid == STUDIO_AGENT else f"{aid!r} (admin)"
            for aid, v in (kbox.get("agents") or {}).items() if aid == STUDIO_AGENT or v.get("tier") == "admin"]
    lines.append("An agent (Claude Code, ...) gets the 'agent' tokens above, KernelBox's included"
                 + (f"; never give it {' or '.join(keep)}" if keep else ""))
    lines += [AGENTS_LINE, "==="]
    hand_back_data({"app": a.app, "urls": urls.strip(), "cpu_only": False, "studio": studio,
                    "kbox": kbox, "kbox_url": kbox_url})
    hand_back(lines + list(extra))


def show_studio_tokens(urls: str, studio: dict, extra=(), app: str = "") -> None:
    """A cpu-only install's block: the studio's URLs and tokens, and nothing of KernelBox's."""
    lines = ["", "=== CUDA Explorer on Modal (cpu-only). Keep these in a password manager; uv run deploy.py tokens restores the private file ===", urls.strip(), CPU_ONLY_LINE,
             f"studio owner token (the sign-in page and the console): {studio.get('owner')}"]
    lines += [f"studio agent token {aid!r} (CUDA Explorer MCP, the mcp URL above): {v.get('token')}"
              for aid, v in (studio.get("agents") or {}).items()]
    lines += ["An agent (Claude Code, ...) gets the 'agent' token above, never the owner token", AGENTS_LINE,
              "==="]
    hand_back_data({"app": app, "urls": urls.strip(), "cpu_only": True, "studio": studio})
    hand_back(lines + list(extra))


def _io():
    """rsi_core.io from this installer's own tree, which the run's PYTHONPATH (only the Python
    packages) leaves out."""
    if str(R / "core") not in sys.path:
        sys.path.append(str(R / "core"))
    from rsi_core import io
    return io


def hand_back_data(data: dict) -> None:
    """The hand-back as data, for a caller that keeps the tokens in a file of its own and prints
    none (install.sh --modal, EASY_DEPLOY.md 6.1 item 4): when ``KG_TOKENS_JSON_OUT`` names a
    file, ``data`` goes there as JSON, mode 600, whole or absent. It is written before
    :func:`hand_back` marks the hand-back ready, so the caller finds both."""
    out = os.environ.get("KG_TOKENS_JSON_OUT")
    if out:
        # born mode 600, and a stopped write leaves no tokens behind; not flushed, because the
        # caller reads it from this container's /tmp at once
        _io().atomic_write_json(out, data, create_mode=0o600, fsync=False)


def hand_back(lines: list) -> None:
    out = os.environ.get("KG_TOKENS_OUT")
    if out:
        # whole or absent, so the caller may read it at once; born mode 600 and unflushed, like
        # hand_back_data's file
        _io().atomic_write_text(out, "\n".join(lines) + "\n", create_mode=0o600, fsync=False)
        ready = os.environ.get("KG_TOKENS_READY")
        if ready:                             # the installer can read the result now, not at the end
            Path(ready).touch()
        say("the URLs and tokens go back to the caller (not into this container's log)")
    else:
        print("\n".join(lines), flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["install", "tokens"])
    ap.add_argument("--installer-request", type=uuid.UUID, help=argparse.SUPPRESS)
    ap.add_argument("--app", default="kernelgod-studio", help="the studio's app name")
    ap.add_argument("--arches", help="the studio's SASS-edit arches (default: all the image "
                                     "carries; an update keeps the last run's)")
    ap.add_argument("--snapshots", action=argparse.BooleanOptionalAction, default=None,
                    help="deploy the studio with memory snapshots (measured no faster; default "
                         "off; an update keeps the last run's)")
    ap.add_argument("--gpu-snapshots", dest="gpu_snapshots", action=argparse.BooleanOptionalAction,
                    default=None, help="start KernelBox's kernel-running GPU containers (not the "
                                       "Python harness's) from CPU memory snapshots of their "
                                       "imports, taken before CUDA starts (KBOX_GPU_MEMORY_SNAPSHOT; "
                                       "default on for a new installation; an update keeps the last "
                                       "run's)")
    ap.add_argument("--package", choices=PACKAGES, default=None,
                    help="which release records to deploy: <record>.<package>.json when the tree "
                         "has it, else the unsuffixed record (default fast; an update keeps the "
                         "last run's)")
    ap.add_argument("--sweep-schedule", dest="sweep_schedule", action=argparse.BooleanOptionalAction,
                    default=None, help="give KernelBox's daily cubin-cache sweep its schedule: one of "
                                       "the workspace's 5 scheduled-function slots (default off; an "
                                       "update keeps the last run's)")
    ap.add_argument("--gpu", help="KernelBox's default GPU type (a catalog name: L4, H100, B200, "
                                  "...): what a run that names none uses, and what the wake warms "
                                  "(default KernelBox's own; an update keeps the last run's)")
    ap.add_argument("--wake", action=argparse.BooleanOptionalAction, default=None,
                    help="as each app's deploy ends, start it: the studio, KernelBox's router and "
                         "one trusted-lane worker of the default GPU, so the first click meets a "
                         "warm studio and router (the studio's own runs take the single-use lane, "
                         "so the worker serves your other agents; best effort, after the tokens "
                         "are out; a minute of GPU, a few cents; default on for --package fast)")
    ap.add_argument("--memory-request", dest="memory_request", type=memory_gib, default=None,
                    metavar="GIB",
                    help="the memory Modal reserves for the studio container, "
                         f"{MEMORY_REQUEST_GIB[0]}..{MEMORY_REQUEST_GIB[1]} GiB (default "
                         f"{MEMORY_REQUEST_DEFAULT_GIB} GiB; billed while it runs, ~$0.008/GiB-hour; "
                         "above it Modal may stop the container under pressure). Kept in the "
                         "studio's settings, so later updates keep it; the console changes it too")
    ap.add_argument("--cpu-only", dest="cpu_only", action=argparse.BooleanOptionalAction, default=None,
                    help="deploy the studio alone, with no KernelBox: nothing runs on a GPU and no "
                         "KernelBox token or Secret is made (compiles, SASS views and edits and the "
                         "tutorials' recorded results all work). Default off; an update keeps the "
                         "studio's own last mode, and --no-cpu-only gives a cpu-only studio "
                         "KernelBox. A GPU studio made cpu-only leaves KernelBox as it is")
    ap.add_argument("--region", type=region_name, default=None, metavar="R",
                    help="the studio container's Modal region (default us-east; \"\" leaves it to "
                         "Modal, since a pinned region costs 1.15-1.75x on the Starter plan; an "
                         "update keeps the last run's)")
    ap.add_argument("--rotate-tokens", dest="rotate_tokens", choices=ROTATE, default=None,
                    help="install: replace these tokens of an installation before its redeploy (rotate_tokens)")
    ap.add_argument("--take-lease", action="store_true",
                    help="take over the one-installer lease now: only when the run holding it "
                         "is one you stopped yourself")
    ap.add_argument("--stop-before-deploy", action="store_true",
                    help="measurement only: do everything up to the deploys (Secrets included), "
                         "print the timings, deploy neither app (the schedule check's throwaway "
                         "app is still deployed and stopped)")
    return ap


def main() -> None:
    a = parser().parse_args()
    {"install": install, "tokens": show_tokens}[a.command](a)


if __name__ == "__main__":
    main()
