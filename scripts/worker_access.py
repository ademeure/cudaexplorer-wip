"""Connect a personal studio to exactly one local or Modal KernelBox."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import tempfile


CATALOG = "studio/kerneltools/python/kerneltools/data/gpu_catalog.json"


def available_gpus(manifest, catalog):
    """Only offer cards for which both the installer and worker have ISA tables."""
    return {g["gpu_type"]: g["sm_arch"] for g in catalog["gpus"]
            if g["sm_arch"] in manifest["architectures"]}


def select_gpu(available, label):
    key = label.strip().upper()
    if key == "H100!":
        key = "H100"
    for name in available:
        if key == name.upper():
            return name
    raise SystemExit("Choose a GPU supported by this checkout. Available cards are " + ", ".join(available) + ".")


def kernelbox_access(record: Path) -> tuple[str, str]:
    """(url, agent token) of the KernelBox in a private installation record of uv run deploy.py.
    SystemExit says what is wrong with any other file."""
    try:
        st = record.lstat()
        if (not stat.S_ISREG(st.st_mode) or st.st_mode & 0o077 or st.st_uid != os.getuid()):
            raise SystemExit("Use your own private installation file (mode 600).")
        config = json.loads(record.read_bytes())
        if config["app"] != "cudaexplorer" or config["cpu_only"] is not False:
            raise SystemExit("Use a CUDA Explorer installation with GPU workers.")
        url = config["kbox_url"]
        token = config["kbox"]["agents"]["agent"]["token"]
        if (not isinstance(url, str) or not re.fullmatch(r"https://(?:[a-zA-Z0-9-]+\.)+modal\.run/mcp/?", url)
                or not isinstance(token, str) or not token.strip()):
            raise ValueError
    except (ValueError, TypeError, KeyError, OSError):
        raise SystemExit("Use the private cudaexplorer.json named by uv run deploy.py.") from None
    return url, token


def find_kernelbox(root: Path, workspace: str | None) -> tuple[Path | None, str | None]:
    """The record of a uv run deploy.py installation with GPU workers in the Modal workspace ``workspace``, the
    active profile's, under ``root`` (modal_account.config_root), as (path, None), or (None, why there is none to
    choose). The full installation in its default environment comes first, then KernelBox alone, then the newest
    in any other environment. A record of another workspace never counts, because the compiler runs in the active
    one, and GPU work would then go to an account this computer is not using; with ``workspace`` None (it could not
    be told) none counts. A removed environment's record is renamed <env>.removed-<time> and never matches."""
    found, elsewhere = [], set()
    for path in root.glob("*/*/cudaexplorer.json"):
        if ".removed-" in path.parent.name:
            continue
        try:
            kernelbox_access(path)
        except SystemExit:
            continue
        if path.parent.parent.name != workspace:
            elsewhere.add(path.parent.parent.name)
            continue
        rank = {"cudaexplorer": 0, "cudaexplorer-kbox": 1}.get(path.parent.name, 2)
        found.append((rank, -path.lstat().st_mtime, str(path)))
    if found:
        return Path(min(found)[2]), None
    if elsewhere:
        active = f"the active one, {workspace}" if workspace else "the active one, which could not be told"
        return None, f"records of other Modal workspaces ({', '.join(sorted(elsewhere))}) than {active}"
    return None, None


def scoped_client(record: Path, stack) -> dict[str, str]:
    """Use the agent credential only. Never inherit a different account or ask the viewer to use it."""
    url, token = kernelbox_access(record)
    # The existing client reads boundaries by path. Keep the short-lived file in
    # the same private configuration directory. Only the serve gets its path.
    folder = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=record.parent, prefix=".local-")))
    return registry(folder, "modal", url, "agent", token)


def registry(folder: Path, name: str, url: str, agent: str, token: str) -> dict[str, str]:
    from rsi_core.secrets import write_secret_file

    spec = {"url": url, "token": token, "agent": agent}
    path = write_secret_file(folder / "boundaries.json", json.dumps({
        "schema": "kernelbox-mcp/boundaries@1", "default": name, "boundaries": {name: spec},
    }))
    return {"KBOX_MCP_CONFIG_DIR": str(folder), "KBOX_MCP_DISCOVER": "0",
            "KBOX_MCP_BOUNDARIES": str(path), "KBOX_MCP_BOUNDARY": name,
            "KBOX_MCP_PRIORITY": "background"}


def session_folder(port: int, data: Path, stack) -> Path:
    """The private folder for one studio's client files: the same path each time the studio
    starts with this port and data directory, so an MCP client set up once keeps working after a
    restart. The files go when the studio stops."""
    base = Path.home() / ".config/cudaexplorer"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = hashlib.sha256(str(Path(data).resolve()).encode()).hexdigest()[:10]
    folder = base / f"local-{port}-{key}"
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError:
        # Left by a launcher that was killed. Reuse it only if it is still ours alone.
        st = folder.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise SystemExit(f"Remove {folder}, which is not a private folder of yours, and start again.") from None
    # Held while this launcher runs, so a second launch with the same port and data stops
    # here and never removes the files of the one that runs.
    lock = os.open(folder / "launcher.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock)
        raise SystemExit("Another launcher uses this --port and --data. Stop it or choose another port.") from None
    stack.callback(os.close, lock)
    stack.callback(shutil.rmtree, folder, ignore_errors=True)
    return folder


def local_clients(port: int, folder: Path, *, gpu: bool) -> tuple[Path, Path, dict[str, str]]:
    """Give the studio profiling rights on its own GPU and the CLI a separate agent.

    Each start has a fresh pair of credentials. Only paths go in arguments,
    the environment and the printed CLI example.
    """
    from rsi_core.secrets import write_secret_file

    url = f"http://127.0.0.1:{port}/mcp"
    agent = {"token": secrets.token_urlsafe(32), "tier": "standard"}
    agents = {"agent": agent}
    if gpu:
        studio = {"token": secrets.token_urlsafe(32), "tier": "admin", "subclients": True, "fair": True}
        agents["kscope-admin"] = studio
        settings = registry(folder, "local", url, "kscope-admin", studio["token"])
        settings.update(KBOX_MCP_CLIENT_ID="kscope-admin", KSCOPE_KBOX_TOKEN_NAME="kscope-admin")
    else:
        # The GPU-free studio never gets this connection. Only the CLI and
        # the launcher's check that the server offers no card use it.
        settings = registry(folder, "local", url, "agent", agent["token"])
    tokens = write_secret_file(folder / "server.json", json.dumps({"agents": agents}))
    record = write_secret_file(folder / "cudaexplorer.json", json.dumps({
        "app": "cudaexplorer", "cpu_only": False, "kernelbox_only": True, "local": True,
        "gpu_disabled": not gpu, "kbox_url": url, "kbox": {"agents": {"agent": agent}},
    }))
    return tokens, record, settings


def studio_session(port: int, folder: Path, *, worker: Path | None, provider: str | None,
                   launch_key: str | None = None) -> Path:
    """Expose this loopback workspace to the same CLI used on Modal.

    The studio accepts MCP at its own local endpoint. The CLI only needs the port
    and which provider can run GPU work, and on a Mac the launch key that every
    request must carry (rsi_core.launch_key). The worker's agent stays separate
    from the worker credentials used by the studio.
    """
    from rsi_core.secrets import write_secret_file

    if worker is None:
        record = folder / "cudaexplorer.json"
        data = {"app": "cudaexplorer", "local": True, "cpu_only": True}
    else:
        record = worker
        data = json.loads(record.read_bytes())
    studio = {"port": port, "gpu_provider": provider}
    if launch_key:
        studio["launch_key"] = launch_key
    data.update(kernelbox_only=False, studio=studio)
    return write_secret_file(record, json.dumps(data))
