"""Client records shared by the CLI and the deployment check."""
import json
import os
from pathlib import Path
import re
import stat
import tempfile


AGENT_FILE = "cudaexplorer-agent@1"
APP_ROOT = Path(__file__).resolve().parents[1]


class LaunchKey(str):
    """A local studio's launch key (rsi_core.launch_key), which its launcher makes at each start on a Mac. It takes
    the place of a token in a client's (url, token) pair, but goes in its own header rather than as a bearer token,
    so that the studio still takes the caller for its owner."""


def _client(url, token, *, local=False):
    if not isinstance(token, str) or not token.strip():
        raise ValueError
    if local:
        loopback = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/mcp/?", url)
        if not loopback or int(loopback[1]) > 65535:
            raise ValueError
    elif not re.fullmatch(r"https://(?:[a-zA-Z0-9-]+\.)+modal\.run/mcp/?", url):
        raise ValueError
    return url, token


def load(path: Path, *, allow_local=False) -> dict[str, tuple[str, str | None]]:
    """Read the agent endpoints for a personal install without printing any credentials."""
    return session(path, allow_local=allow_local)[0]


def session(path: Path, *, allow_local=False, allow_agent=False):
    """Only an explicit client configuration may refer to a local server or one agent."""
    try:
        mode = path.lstat()
        if not stat.S_ISREG(mode.st_mode) or mode.st_uid != os.getuid() or mode.st_mode & 0o077:
            raise ValueError
        record = json.loads(path.read_bytes())
        if "kind" in record:
            if (not allow_agent or record["kind"] != AGENT_FILE
                    or set(record) != {"kind", "role", "provider", "url", "token"}):
                raise ValueError
            role, provider = record["role"], record["provider"]
            if role not in ("studio", "kbox") or provider not in ("modal", None):
                raise ValueError
            if role == "kbox" and provider is None:
                raise ValueError
            return {role: _client(record["url"], record["token"])}, provider
        if record["app"] != "cudaexplorer" or not isinstance(record["cpu_only"], bool):
            raise ValueError
        standalone = record.get("kernelbox_only", False)
        if not isinstance(standalone, bool) or standalone and (record["cpu_only"] or "studio" in record):
            raise ValueError
        local = record.get("local", False)
        if not isinstance(local, bool) or local and not allow_local:
            raise ValueError
        endpoints = {}
        provider = "local" if local else "modal"
        if local and not standalone:
            port = record["studio"]["port"]
            provider = record["studio"]["gpu_provider"]
            if type(port) is not int or not 0 < port < 65536:
                raise ValueError
            if provider not in (None, "local", "modal"):
                raise ValueError
            if (provider == "local" and record["cpu_only"]) or (provider == "modal" and not record["cpu_only"]):
                raise ValueError
            launch_key = record["studio"].get("launch_key")
            if launch_key is not None and (not isinstance(launch_key, str) or not launch_key.strip()):
                raise ValueError
        elif not standalone:
            if record["cpu_only"]:
                provider = None
            endpoints["studio"] = next(line.split()[1] for line in record["urls"].splitlines()
                                       if line.split()[:1] == ["mcp"])
        if not record["cpu_only"]:
            endpoints["kbox"] = record["kbox_url"]
        clients = {}
        for role, url in endpoints.items():
            key = record[role]["agents"]["agent"]["token"]
            clients[role] = _client(url, key, local=local)
        if local and not standalone:
            clients["studio"] = (f"http://127.0.0.1:{port}/mcp", LaunchKey(launch_key) if launch_key else None)
        return clients, provider
    except (OSError, KeyError, StopIteration, AttributeError, TypeError, IndexError, ValueError):
        hint = ("Check your private client file (mode 600)." if allow_agent
                else "Check your private installation file (mode 600).")
        if not allow_local and not allow_agent:
            hint += " Use deploy.py tokens with the same installation options to restore it."
        raise SystemExit(hint) from None


def write_agent_file(source: Path, role: str, destination: Path) -> Path:
    """Export just one Modal agent. Never replace a file or copy the installation record."""
    try:
        clients, provider = session(source)
    except SystemExit:
        raise SystemExit("Use the original Modal installation record to create an agent file.") from None
    if role not in clients:
        raise SystemExit("Select one installed service with --kbox or --studio.")
    url, token = clients[role]
    record = {"kind": AGENT_FILE, "role": role, "provider": provider, "url": url, "token": token}
    try:
        dest = destination.expanduser().absolute()
        if dest.is_relative_to(APP_ROOT) or dest.resolve().is_relative_to(APP_ROOT):
            raise SystemExit("Save the agent file outside the checkout, e.g. under ~/.config/cudaexplorer/.")
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Link a complete private file into place only if the destination is free.
        with tempfile.NamedTemporaryFile("w", dir=dest.parent, encoding="utf-8") as tmp:
            json.dump(record, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, dest)
        return dest
    except FileExistsError:
        raise SystemExit("The agent file already exists. Choose a new path.") from None
    except (OSError, RuntimeError):
        raise SystemExit("Could not create the agent file. Choose a writable private directory.") from None
