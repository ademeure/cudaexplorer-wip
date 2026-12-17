"""Manage a dedicated Modal environment and local credentials."""

from __future__ import annotations

import contextlib

import itertools

import json

import os

import shlex

import subprocess

import sys

import tempfile

import time

from pathlib import Path

class Refused(Exception):
    pass

def check_token() -> None:
    """A Modal token is configured, or the one command that makes one is named."""
    import modal
    if os.environ.get("MODAL_TOKEN_ID") or modal.config.config.get("token_id"):
        return
    raise Refused(f"no Modal token on this machine: run `{shlex.quote(sys.executable)} -m modal token new` (or "
                  "`modal token new` with your own Modal client), then this command again")

def sign_in() -> None:
    """Open Modal's sign-in page, then start this program again so that it loads the new account.
    deploy.py and local.py share the sign-in, which Modal keeps in ~/.modal.toml."""
    if not sys.stdin.isatty() or os.environ.get("CUDAEXPLORER_SIGNED_IN"):
        raise SystemExit("Sign in to Modal with uv run deploy.py login and try again.")
    print("Sign in to Modal to continue.", flush=True)
    login()
    os.execve(sys.executable, [sys.executable, *sys.argv], dict(os.environ, CUDAEXPLORER_SIGNED_IN="1"))

def login() -> None:
    if subprocess.run([sys.executable, "-I", "-m", "modal", "token", "new"]).returncode:
        raise SystemExit("Modal sign-in did not finish. Run uv run deploy.py login to try again.")

def call(function, *args):
    """``function.remote(*args)``. Modal can refuse the first calls in an environment that is only seconds old."""
    import modal
    for wait in (3, 6, 12):
        try:
            return function.remote(*args)
        except modal.exception.PermissionDeniedError:
            time.sleep(wait)
    return function.remote(*args)

def workspace_name() -> str:
    """The Modal workspace this machine's token is for: the token files are kept per workspace,
    because two workspaces may hold the same environment and app names."""
    import modal
    try:
        w = modal.Workspace.from_context()
        w.hydrate()
        name = w.name
    except Exception as e:                    # noqa: BLE001 - said, and nothing is made
        raise Refused(f"cannot tell which Modal workspace this token is for: {type(e).__name__}: {e}")
    if not name or "/" in name or name.startswith("."):
        raise Refused(f"the Modal workspace name {name!r} cannot name a directory")
    return name

def write_private(dest: Path, text: str) -> None:
    """``text`` at ``dest``, mode 600, whole or absent: through a file of this writer's own
    (mkstemp: O_EXCL, mode 600), removed if anything stops the write."""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())    # a crash after the rename leaves the tokens, not an empty file
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise

def _token(data, *keys):
    for k in keys:
        data = data.get(k) if isinstance(data, dict) else None
    return data if isinstance(data, str) and data else None

MCP = (("kernelscope", ("studio", "agents", "agent", "token")), ("kernelbox", ("kbox", "agents", "agent", "token")))

def complete(data: dict) -> bool:
    """Every token an install hands back: the studio's owner and agent tokens and its MCP address, and
    KernelBox's agent token and URL unless the install is cpu-only. A standalone router has no studio.
    While the studio is stopped Modal names no address for it, so that answer is not complete."""
    if data.get("kernelbox_only") is True:
        return bool(data.get("cpu_only") is False and "studio" not in data and _token(data, "urls")
                    and _token(data, *MCP[1][1]) and _token(data, "kbox_url"))
    if not (_token(data, "studio", "owner") and _token(data, *MCP[0][1]) and _token(data, "urls")):
        return False
    if not any(line.split()[:1] == ["mcp"] for line in data["urls"].splitlines()):
        return False
    return bool(data.get("cpu_only")) or bool(_token(data, *MCP[1][1]) and _token(data, "kbox_url"))

def config_root() -> Path:
    """~/.config/cudaexplorer. A relative XDG_CONFIG_HOME is ignored, as the XDG spec says,
    because Claude Code runs the header helper from another directory."""
    x = os.environ.get("XDG_CONFIG_HOME") or ""
    return (Path(x) if os.path.isabs(x) else Path.home() / ".config") / "cudaexplorer"

def conf_dir(workspace: str, env: str) -> Path:
    """config_root()/<workspace>/<env>, where an installation's record and tokens live."""
    return config_root() / workspace / env

def _write_new_600(conf: Path, stem: str, text: str) -> Path:
    """``text`` at <stem>.txt, or under a new name when that one is taken, mode 600: os.link
    refuses a name that exists, so this never replaces a file, even one written the same second."""
    fd, tmp = tempfile.mkstemp(dir=conf, prefix=f".{stem}.", suffix=".part")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())    # a crash after the link leaves the tokens, not an empty file
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for i in itertools.count():
            dest = conf / (f"{stem}.txt" if i == 0 else f"{stem}.{stamp}{'' if i == 1 else f'-{i}'}.txt")
            try:
                os.link(tmp, dest)
                return dest
            except FileExistsError:
                continue
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)

def header_file(conf: Path, app: str, name: str) -> Path:
    return conf / f"{app}.{name}.headers.json"

def keep_tokens(data_path: Path, app: str, conf: Path) -> "tuple[Path, dict]":
    """Keep the handed-back tokens at <conf>/<app>.json (mode 600, ``conf`` mode 700), and each MCP
    server's Authorization header beside it. An update that left the tokens as they were keeps
    what this machine has. An installer older than the token file hands back its text block
    instead, which goes to <app>.txt (mode 600), under a new name when one is there, so nothing
    this machine kept is replaced. Anything less than a whole answer replaces nothing."""
    try:
        data = json.loads(data_path.read_text())
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise Refused("the installer handed back no tokens data")
    text = data.get("text") if "urls" not in data else None
    unchanged = bool(data.get("tokens_unchanged")) and bool(_token(data, "urls"))
    if not (isinstance(text, str) and text.strip()) and not unchanged and not complete(data):
        raise Refused("The installation did not hand back all its addresses and tokens, so nothing on this "
                      "machine was changed")
    for d in (conf.parent.parent, conf.parent, conf):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    if text is not None:
        return _write_new_600(conf, app, text), data
    dest = conf / f"{app}.json"
    if unchanged:
        try:
            saved = json.loads(dest.read_bytes())
        except (OSError, ValueError):                    # no record here: nothing to write them from
            return dest, data
        if data.get("cpu_only"):    # a GPU install updated to cpu-only: KernelBox is gone
            saved.pop("kbox", None)
        write_headers(conf, app, saved)
        return dest, data          # the files this machine has still hold them
    write_private(dest, json.dumps(data))
    write_headers(conf, app, data)
    return dest, data


def write_headers(conf: Path, app: str, data: dict):
    """Each MCP server's Authorization header, from the record's tokens. An update writes them again,
    in case an earlier save was interrupted between the record and these files."""
    for name, keys in MCP:
        dest, tok = header_file(conf, app, name), _token(data, *keys)
        if not tok:                 # a GPU install made cpu-only: KernelBox is gone
            dest.unlink(missing_ok=True)
        else:
            write_private(dest, json.dumps({"Authorization": f"Bearer {tok}"}))


def env_names():
    import modal
    try:
        return {environment.name for environment in modal.Environment.objects.list()}
    except Exception as exc:
        raise Refused(f"Could not list Modal environments ({type(exc).__name__}). Check your workspace.") from None


def create_environment(name):
    import modal
    try:
        modal.Environment.objects.create(name)
    except Exception as exc:
        raise Refused(f"Could not create Modal environment {name!r} ({type(exc).__name__}). "
                      "Check your workspace permissions or try another --env.") from None
