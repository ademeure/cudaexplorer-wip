#!/usr/bin/env python3
"""Internal deployment steps run inside the installer image.

Install from the checkout root with uv run deploy.py. See docs/modal.md for
deployment, verification, updates and recovery.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
try:
    from rsi_core import deploy_guard
except ImportError:                                # run by path, outside the venv
    sys.path.insert(0, str(REPO / "core"))
    from rsi_core import deploy_guard
from rsi_core.io import atomic_write_bytes, atomic_write_json  # noqa: E402
CONF = Path(os.environ.get("KG_STUDIO_CONFIG_DIR") or Path.home() / ".config" / "kernelgod-studio")
PACKAGE_ARCHES = {"full": "sm_89,sm_90a,sm_100a,sm_103a,sm_120a",
                  "fast": "sm_89,sm_90a,sm_100a,sm_103a,sm_120a"}
DEFAULT_ARCHES = PACKAGE_ARCHES["full"]


def arches_of(a) -> str:
    """--arches, else the package's (--package, else KG_STUDIO_PACKAGE, else full)."""
    return a.arches or PACKAGE_ARCHES[a.package]


def app_name(a) -> str:
    return a.app or os.environ.get("KG_STUDIO_APP") or "kernelgod-studio"


def token_file(a) -> Path:
    return CONF / f"{app_name(a)}.json"


def load_tokens(a) -> dict:
    p = token_file(a)
    if not p.exists():
        sys.exit(f"{p} is missing: run `deploy.py init` first")
    if p.stat().st_mode & 0o077:
        sys.exit(f"{p} is readable by others: chmod 600 it")
    return json.loads(p.read_text())


# The web functions' address suffix: `init` draws one for a new token file and keeps it there, `deploy`
# hands app.py the file's (app.py:LABEL_SUFFIX_ENV), never the shell's, and `secret` copies it into the
# studio's Secret under LABEL_SUFFIX_COPY, which no container reads, for bootstrap.py to find when its record
# is lost. A file without one (made before suffixes) keeps the app-named addresses. The copy may also say
# NO_SUFFIX, which an owner writes to tell the installer that a studio has none.
LABEL_SUFFIX_ENV = "KG_STUDIO_LABEL_SUFFIX"
LABEL_SUFFIX_COPY = "KG_INSTALL_LABEL_SUFFIX"
NO_SUFFIX = "none"


def check_label_suffix(value, where: str) -> str:
    """The address suffix ``value`` (deploy_guard.is_label_suffix); anything else, an empty string, null,
    false, 0 or a list included, exits naming ``where``."""
    if not deploy_guard.is_label_suffix(value):
        sys.exit(f"{where}: the address suffix {value!r} is not {deploy_guard.LABEL_SUFFIX_HEX} lowercase "
                 "hex digits, so the address it keeps is unknown. Nothing was changed")
    return value


def file_label_suffix(tok: dict, where: str) -> str:
    """A token file's address suffix: "" when it holds none (made before suffixes), else check_label_suffix
    of what it holds, so a "label_suffix" of null is refused rather than read as none."""
    return check_label_suffix(tok["label_suffix"], where) if "label_suffix" in tok else ""


def web_labels(app: str, suffix: str) -> tuple:
    """The two web functions' address labels, as app.py makes them (WEB_LABEL, WEB_NP_LABEL)."""
    return (f"{app}-{suffix}", f"{app}-np-{suffix}") if suffix else (app, f"{app}-np")


def cmd_init(a) -> None:
    """Mint a token file. A new one gets a fresh address suffix, unless the caller names the suffix to keep
    (``a.label_suffix``: bootstrap.py's recovered one, or "" for none); --rotate keeps the old file's."""
    p = token_file(a)
    rotating = p.exists()
    if rotating and not a.rotate:
        print(f"{p} exists (use --rotate to replace its tokens)")
        return
    if rotating:                                # --rotate keeps the address: the old file's suffix, or none
        try:
            old = json.loads(p.read_text())
        except ValueError:
            old = None
        if not isinstance(old, dict):
            sys.exit(f"{p} is not a token file, so its address suffix is unknown: nothing was replaced")
        suffix = file_label_suffix(old, str(p))
    elif getattr(a, "label_suffix", None) is None:
        suffix = secrets.token_hex(deploy_guard.LABEL_SUFFIX_HEX // 2)
    else:
        suffix = a.label_suffix and check_label_suffix(a.label_suffix, f"{p}: the suffix to keep")
    agents = a.agent or ["agent"]
    tok = {"app": app_name(a),
           "owner": "kgs-" + secrets.token_urlsafe(32),
           "agents": {aid: {"token": "kgs-" + secrets.token_urlsafe(32)} for aid in agents},
           **({"label_suffix": suffix} if suffix else {})}
    p.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(p.parent, 0o700)
    # born mode 600, and flushed: tokens are minted rarely, and until `secret` runs only this file holds them.
    # A new file is linked into place only where none is, so of two inits at once one fails here.
    try:
        atomic_write_json(p, tok, indent=1, create_mode=0o600, overwrite=rotating)
    except FileExistsError:
        sys.exit(f"{p} was made by another init while this one ran: it is kept, and nothing was replaced")
    if not getattr(a, "quiet", False):        # bootstrap.py makes the Secret itself
        print(f"wrote {p} (owner + agents {', '.join(agents)}); run `deploy.py secret` next")


def _kbox_token(a) -> tuple:
    """(the studio's KernelBox agent name, its token): the name is None for a bare token."""
    raw = Path(os.path.expanduser(a.kbox_token_file)).read_text().strip()
    try:
        cfg = json.loads(raw)
    except ValueError:
        return None, raw                           # a bare token
    agents = cfg.get("agents") or {}
    if a.kbox_agent:
        if a.kbox_agent not in agents:
            sys.exit(f"{a.kbox_token_file} has no agent {a.kbox_agent!r}")
        return a.kbox_agent, agents[a.kbox_agent]["token"]
    if len(agents) != 1:
        sys.exit(f"{a.kbox_token_file} has {len(agents)} agents: pass --kbox-agent")
    name, entry = next(iter(agents.items()))
    return name, entry["token"]


def secret_env(a, tok=None) -> dict:
    """The Secret <app>'s keys, from the token file's tokens ``tok`` (read here when not given)."""
    tok = load_tokens(a) if tok is None else tok
    suffix = file_label_suffix(tok, str(token_file(a)))
    studio = {"KG_STUDIO_TOKENS_JSON": json.dumps({"owner": tok["owner"], "agents": tok["agents"]}),
              **({LABEL_SUFFIX_COPY: suffix} if suffix else {})}
    if getattr(a, "cpu_only", False):
        if a.kbox_url or a.kbox_token_file:
            sys.exit("--cpu-only: the studio has no KernelBox, so --kbox-url and --kbox-token-file "
                     "have nothing to name: leave them out")
        return studio
    if not a.kbox_url or not a.kbox_token_file:
        sys.exit("--kbox-url and --kbox-token-file are required (the KernelBox MCP the "
                 "studio runs GPU work on)")
    name, token = _kbox_token(a)
    # The agent's name lets the serve send each person as a sub-client of the token, where the
    # token allows sub-clients (app.py:Deployment.start_serves); a bare token's name is unknown.
    # The posture is the serve's GPU lane (a studio's token never gets the trusted one): here,
    # since this command replaces the whole Secret and a key added by hand would not last.
    posture = getattr(a, "kbox_posture", None)
    return {**studio, "KBOX_MCP_URL": a.kbox_url, "KBOX_MCP_TOKEN": token,
            **({"KSCOPE_KBOX_TOKEN_NAME": name} if name else {}),
            **({"KBOX_MCP_POSTURE": posture} if posture else {})}


def target_env(a) -> str:
    try:
        return deploy_guard.select(deploy_guard.environment(getattr(a, "env", None)))
    except deploy_guard.Refused as exc:
        sys.exit(f"[deploy] refused: {exc}. Nothing was changed.")


def cmd_secret(a) -> None:
    """Replace the Secret <app> with the token file's tokens and the copy of its address suffix. A token file
    whose suffix would move the app's address (one made again, with another suffix) refuses before anything
    is deleted (check_addresses: its live addresses, or for a stopped app the copy this Secret holds),
    because the Secret's copy may be the last record of the suffix those addresses carry. A token file with
    no suffix (made before the suffixes) cannot hold the copy NO_SUFFIX a stopped studio comes back by, so
    the new Secret gets it wherever the check proved the app has none, at its live addresses or by the copy
    the stopped app's Secret held. The file is read once, so the check covers the tokens the Secret gets."""
    import modal
    modal_env = target_env(a)
    tok = load_tokens(a)
    env = secret_env(a, tok)
    name = app_name(a)
    suffix = file_label_suffix(tok, str(token_file(a)))
    checked = check_addresses(name, modal_env, suffix)
    if not suffix and (checked["held"] == "" or any(checked["hosts"].values())):
        env[LABEL_SUFFIX_COPY] = NO_SUFFIX
    try:
        modal.Secret.objects.delete(name)
    except Exception:                                  # noqa: BLE001 — none yet
        pass
    modal.Secret.objects.create(name, env)
    print(f"Secret {name}: {', '.join(env)}")


# app.py's names for KernelScope's endpoint key (ENDPOINT_KEY_SECRET, ENDPOINT_KEY_ENV,
# ENDPOINT_KEY_SECRET_ENV), kept equal to them (tests/test_endpoint_key_secret.py)
ENDPOINT_KEY_ENV = "KSCOPE_ENDPOINT_KEY"
ENDPOINT_KEY_SECRET_ENV = "KG_STUDIO_ENDPOINT_KEY_SECRET"


def endpoint_key_secret(app: str) -> str:
    return f"{app}-endpoint-key"


def secret_exists(name: str) -> bool:
    import modal
    try:
        modal.Secret.from_name(name).hydrate()
        return True
    except modal.exception.NotFoundError:
        return False


def create_endpoint_key(name: str) -> None:
    """Create the Secret ``name`` holding a new endpoint key, from a value drawn here that nothing prints
    or logs. Its callers (:func:`cmd_endpoint_key`, bootstrap.py) have seen that no such Secret exists,
    because a new key leaves every endpoint_id saved under the old one unverifiable."""
    import modal
    modal.Secret.objects.create(name, {ENDPOINT_KEY_ENV: secrets.token_hex(32)})


def cmd_endpoint_key(a) -> None:
    """Make the Secret that keeps KernelScope's endpoint key for the studio's containers
    (:func:`create_endpoint_key`). An existing one stays."""
    target_env(a)
    name = endpoint_key_secret(app_name(a))
    if secret_exists(name):
        print(f"Secret {name} exists: kept, because a new key would leave every saved endpoint_id unverifiable")
        return
    create_endpoint_key(name)
    print(f"Secret {name}: {ENDPOINT_KEY_ENV}, made; the next `deploy.py deploy` attaches it")


def cmd_sched(a) -> None:
    import modal
    target_env(a)
    src = Path(os.path.expanduser(a.src))
    sys.path.insert(0, str(REPO / "sass-isa" / "tools" / "stall"))
    import bundle_pins
    pins = bundle_pins.load()
    arches = [x for x in arches_of(a).split(",") if x]
    files = []
    for big in bundle_pins.big_names(pins):
        for arch in arches:
            p = src / "slim" / f"{big}.{arch}.zst"
            want = pins["slim"][big]["arches"][arch]["sha256"]
            if not p.is_file() or bundle_pins.sha256_of(str(p)) != want:
                sys.exit(f"{p}: missing or does not match the pin for {arch}. "
                         "Use scheduler/ and bundle_pins.json from one commit. See docs/assembler.md.")
            files.append((p, f"/slim/{p.name}"))
    for name, art in pins["artifacts"].items():
        if art.get("tracked") or "same_as" in art or bundle_pins.slim_covers(pins, name):
            continue
        ok, why = bundle_pins.status(pins, str(src), name)
        if not ok:
            sys.exit(f"{src}/{name}: {why}")
        files.append((src / name, f"/{name}"))
    vol = modal.Volume.from_name(f"{app_name(a)}-sched", create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        for p, dst in files:
            batch.put_file(str(p), dst)
    total = sum(p.stat().st_size for p, _ in files)
    print(f"uploaded {len(files)} files, {total >> 20} MB, to Volume {app_name(a)}-sched")


DEPLOY_TIMEOUT_S = 3 * 3600            # a cold image's own steps alone may take an hour (bakes, bundle pins)
CONTAINER_LIST_TIMEOUT_S = 60


def cmd_deploy(a) -> None:
    modal_env = target_env(a)
    try:
        print(f"[deploy] {deploy_guard.clean_tree(REPO, bool(getattr(a, 'allow_dirty', False)))}",
              flush=True)
    except deploy_guard.Refused as exc:
        sys.exit(f"[deploy] refused: {exc}. Nothing was deployed.")
    print(f"[deploy] Modal environment: {modal_env}", flush=True)
    env = dict(os.environ, KG_STUDIO_APP=app_name(a), KG_STUDIO_ARCHES=arches_of(a),
               KG_STUDIO_PACKAGE=a.package,
               KG_STUDIO_REGION=a.region, KG_STUDIO_SNAPSHOT="0" if a.no_snapshot else "1",
               KG_STUDIO_GUARD=a.guard)
    env.pop(deploy_guard.ALLOW_DIRTY_ENV, None)
    if getattr(a, "allow_dirty", False):
        env[deploy_guard.ALLOW_DIRTY_ENV] = "1"
    env.pop("KG_CPU_ONLY", None)                       # the flag decides, never the shell
    env.pop(ENDPOINT_KEY_SECRET_ENV, None)             # and whether the endpoint key's Secret exists
    key = endpoint_key_secret(app_name(a))
    if getattr(a, "cpu_only", False):
        env["KG_CPU_ONLY"] = "1"
        print("[deploy] cpu-only: KG_CPU_ONLY=1 (no KernelBox: nothing runs on a GPU)", flush=True)
    elif secret_exists(key):
        env[ENDPOINT_KEY_SECRET_ENV] = "1"
        print(f"[deploy] endpoint key: the Secret {key} is attached", flush=True)
    else:
        print(f"[deploy] endpoint key: no Secret {key}, so KernelScope makes a new key at "
              "each start, and the records saved before a restart name an endpoint it cannot check "
              "(`deploy.py endpoint-key` makes the Secret)", flush=True)
    tok = load_tokens(a)                               # fail early, before a long build
    env.pop(LABEL_SUFFIX_ENV, None)                    # the token file's address suffix, never the shell's
    suffix = file_label_suffix(tok, str(token_file(a)))
    if suffix:
        env[LABEL_SUFFIX_ENV] = suffix
    # this supported deploy's mark, which app.py's import asks for before it checks the live addresses itself
    # (rsi_core.deploy_guard.unsupported_deploy): this process's id, for its own `modal deploy` child alone
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "-e", modal_env,
                        str(HERE / "app.py")], env=deploy_guard.supported_child_env(env), cwd=str(REPO),
                       timeout=DEPLOY_TIMEOUT_S)
    if r.returncode == 0 and not a.no_snapshot and not a.no_prime:
        try:
            cmd_prime(a)
        except Exception as exc:                    # noqa: BLE001 — the deploy itself succeeded
            print(f"prime failed ({type(exc).__name__}: {exc}); the deploy is live. "
                  "Run `deploy.py prime` to retry.")
    sys.exit(r.returncode)


#: the studio's two web functions (app.py's Web and WebNP), in the order of web_labels' labels
WEB_FUNCTIONS = ("Web", "WebNP")


def _address_fix(app: str) -> str:
    """How a refused deploy of ``app`` keeps its address."""
    return (f"put the deployed one's label_suffix back in {token_file(argparse.Namespace(app=app))}, "
            "or deploy into a new environment. Nothing was deployed.")


def _recovery_fix(app: str) -> str:
    """How a deploy of the stopped ``app``, whose suffix nothing records, gets past its refusal: the copy put
    back in its Secret, which a token file cannot stand in for."""
    return (f"add {LABEL_SUFFIX_COPY} to the Secret {app} on Modal's Secrets page, set to the suffix in the "
            f"address its people use ({NO_SUFFIX} for one that ends in {app}), or create that Secret with it, "
            "then run it again. Nothing was deployed.")


def live_web_urls(app: str, modal_env: str) -> dict:
    """``{"Web": url, "WebNP": url}`` as Modal reports them for the deployed ``app`` in ``modal_env``: None
    where that function is not deployed (both, for no app yet), "" where Modal names no address."""
    import modal
    out = {}
    for fn in WEB_FUNCTIONS:
        try:
            out[fn] = modal.Cls.from_name(app, fn, environment_name=modal_env)().web.get_web_url() or ""
        except modal.exception.NotFoundError:
            out[fn] = None
    return out


def web_source(modal_env: str) -> str:
    """The source of every web host in ``modal_env``, from Modal's own names (deploy_guard.modal_web_source)."""
    import modal
    import modal.environments  # noqa: F401  (modal_web_source reads it)
    return deploy_guard.modal_web_source(modal, modal_env)


def app_states(modal_env: str) -> dict:
    """``{app name: the states of its entries}`` in Modal's app list of ``modal_env``, "stopped" included. An
    entry `modal run` or `modal serve` made while it runs is no deployment, so it is left out
    (deploy_guard.EPHEMERAL_APP_STATES), and an app with no other entry is not listed."""
    from modal._utils.async_utils import synchronizer
    from modal.client import _Client
    from modal_proto import api_pb2
    names = {v: k[len("APP_STATE_"):].lower() for k, v in vars(api_pb2).items()
             if k.startswith("APP_STATE_") and isinstance(v, int)}

    async def go() -> dict:
        client = await _Client.from_env()
        resp = await client.stub.AppList(api_pb2.AppListRequest(environment_name=modal_env))
        out: dict = {}
        for a in resp.apps:
            state = names.get(a.state, str(a.state))
            if state not in deploy_guard.EPHEMERAL_APP_STATES:
                out.setdefault(a.description, set()).add(state)
        return out

    return synchronizer.create_blocking(go)()


def read_secrets(names: list, keys, image=None) -> dict:
    """``{name: {key: its value, None where absent}}`` for the keys ``keys`` of each Secret in ``names``,
    read in the container of an ephemeral app, because Modal hands a Secret's values to its containers
    alone. No other key leaves the container."""
    import modal
    if not names:
        return {}
    app = modal.App("cudaexplorer-installer-read")
    keys = tuple(keys)
    img = image or modal.Image.debian_slim(python_version=f"{sys.version_info.major}.{sys.version_info.minor}")
    fns: list = []

    def reader(name):
        @app.function(image=img, secrets=[modal.Secret.from_name(name)], serialized=True,
                      name=f"read_{len(fns)}")
        def env() -> dict:
            import os as _os
            return {k: _os.environ.get(k) for k in keys}
        return env

    for n in names:
        fns.append(reader(n))
    with app.run():
        return {n: f.remote() for n, f in zip(names, fns)}


def held_label_suffix(app: str) -> "str | None":
    """The address suffix the copy in the Secret ``app`` holds (LABEL_SUFFIX_COPY), for a studio Modal shows
    stopped: "" where the copy says NO_SUFFIX, and None where nothing says, no Secret ``app`` or a Secret
    with no copy: one made before the suffixes, or by hand, holds none whatever the address was, so its lack
    proves nothing."""
    if not secret_exists(app):
        return None
    value = read_secrets([app], (LABEL_SUFFIX_COPY,))[app].get(LABEL_SUFFIX_COPY)
    if value is None:
        return None
    if value == NO_SUFFIX:
        return ""
    return check_label_suffix(value, f"the Secret {app}'s {LABEL_SUFFIX_COPY}")


def _check_host(app: str, modal_env: str, fn: str, host, label: str, source, fix: str) -> None:
    """Exit unless the deploy of ``app``'s ``fn`` under ``label`` keeps its live host ``host``
    (check_addresses). The region a host names is not compared."""
    if host is None:                                # not deployed: no address to keep
        return
    where = f"{app}'s {fn} in {modal_env}"
    if not host:
        sys.exit(f"[deploy] refused: Modal names no address for {where}, so this deploy cannot tell whether it "
                 f"would move it: run it again, or {fix}")
    try:
        kept = deploy_guard.host_keeps_label(host, label, source)
    except deploy_guard.Refused as exc:
        sys.exit(f"[deploy] refused: the live address of {where} cannot be checked against the label {label!r} "
                 f"({exc}): run it again. Nothing was deployed.")
    if not kept:
        sys.exit(f"[deploy] refused: the live address of {where} is not the one the label {label!r} gives, so "
                 f"this deploy would move it (its token file's address suffix differs from the deployed one's): "
                 f"{fix}")


def check_addresses(app: str, modal_env: str, suffix: str, door: bool = False) -> dict:
    """Exit, before anything changes, when deploying ``app``'s web functions under the labels ``suffix`` gives
    them (web_labels; "" for none) would move a live address; else what was checked. Each deployed function's
    host is compared exactly (deploy_guard.host_keeps_label, Modal's shortened form included). A function that
    is not deployed has no address to keep, and one whose address Modal does not name refuses. With neither
    function found, Modal's app list decides: no entry is a first deploy; a stopped app names no address, so
    the deploy must name the suffix its Secret's copy holds (held_label_suffix, deploy_guard.stopped_refusal),
    and one nothing records refuses with the recovery step; any other state is an app Modal lists with no web
    function, which is unknown and refuses. With ``door`` (app.py's deploy, not `secret`), the result holds the
    hosts' source where it is known, which the door needs to find the other function's address when the source
    is too long to read from a host (app.py WEB_SOURCE_ENV). Its ``held`` is the suffix a stopped app's Secret
    holds ("" for none), None where no copy was read."""
    fix = _address_fix(app)
    try:
        urls = live_web_urls(app, modal_env)
        states = (app_states(modal_env).get(app) or set()) if all(url is None for url in urls.values()) else set()
    except Exception as exc:                        # noqa: BLE001 - said in the refusal
        sys.exit(f"[deploy] refused: the live addresses of {app} in {modal_env} cannot be read "
                 f"({type(exc).__name__}: {str(exc)[:200]}), so this deploy cannot tell whether it would move "
                 "them: run it again. Nothing was deployed.")
    held = None
    if states and states != {"stopped"}:
        sys.exit(f"[deploy] refused: Modal lists {app} in {modal_env} as {', '.join(sorted(states))}, but finds "
                 "neither of its web functions, so this deploy cannot tell which addresses it would keep: run it "
                 "again, or deploy into a new environment. Nothing was deployed.")
    if states:
        try:
            held = held_label_suffix(app)
        except Exception as exc:                    # noqa: BLE001 - said in the refusal
            sys.exit(f"[deploy] refused: {app} is stopped in {modal_env}, and the copy of its address suffix in "
                     f"its Secret cannot be read ({type(exc).__name__}: {str(exc)[:200]}): run it again. Nothing "
                     "was deployed.")
        why = deploy_guard.stopped_refusal(f"{app} in {modal_env}", suffix, held,
                                           _recovery_fix(app) if held is None else fix)
        if why:
            sys.exit(f"[deploy] refused: {why}")
    hosts = {fn: None if url is None else urllib.parse.urlsplit(url).hostname or "" for fn, url in urls.items()}
    labels = web_labels(app, suffix)
    got: dict = {}

    def source():                                   # asked once, and only for a host too long to read
        if "source" not in got:
            got["source"] = web_source(modal_env)
        return got["source"]
    for fn, label in zip(WEB_FUNCTIONS, labels):
        _check_host(app, modal_env, fn, hosts[fn], label, source, fix)
    return {"app": app, "env": modal_env, "suffix": suffix, "hosts": hosts, "held": held,
            "source": door_source(hosts, labels, source) if door else ""}


def door_source(hosts: dict, labels: tuple, source) -> str:
    """The hosts' source as the door needs it (app.py WEB_SOURCE_ENV): read from a live host where one holds
    it, else ``source()`` (web_source, asked once), else "" where Modal does not say, and the door then finds
    the other function's address only from a host short enough to read it from."""
    for fn, label in zip(WEB_FUNCTIONS, labels):
        found = hosts.get(fn) and deploy_guard.modal_source(hosts[fn], label)
        if found:
            return found
    try:
        return source()
    except deploy_guard.Refused:
        return ""


def _containers(app: str) -> list:
    out = subprocess.run([sys.executable, "-m", "modal", "container", "list", "--json"],
                         capture_output=True, text=True,
                         timeout=CONTAINER_LIST_TIMEOUT_S).stdout
    try:
        return [c["container_id"] for c in json.loads(out or "[]") if c.get("app_name") == app]
    except ValueError:
        return []


#: prime's and release's waits. Prime reads Modal's container list CONTAINER_POLL_S apart until the stopped containers
#: are gone, then waits STOPPED_SETTLE_S more, and asks again STATUS_RETRY_S after a status read that failed. Release
#: reads the release's status RELEASE_POLL_S apart, 60 times, so for 3 minutes, as its last message says. Tests set
#: them to 0 rather than replacing time.sleep, which is the whole process's
CONTAINER_POLL_S = 2
STOPPED_SETTLE_S = 5
STATUS_RETRY_S = 3
RELEASE_POLL_S = 3


def cmd_prime(a) -> None:
    tok = load_tokens(a)

    def stop_all():
        for cid in _containers(app_name(a)):
            subprocess.run([sys.executable, "-m", "modal", "container", "stop", cid, "--yes"],
                           capture_output=True)
        for _ in range(60):
            if not _containers(app_name(a)):
                break
            time.sleep(CONTAINER_POLL_S)
        time.sleep(STOPPED_SETTLE_S)

    def ask(url):
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok["owner"]})
            return json.load(urllib.request.urlopen(req, timeout=300))
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
            return None

    first = ask(web_url(a) + "/_kg/api/status")
    if first and not first.get("container", {}).get("boot", {}).get("snapshots", True):
        print("prime: this deployment runs without memory snapshots; nothing to prime")
        return
    np = bool(first.get("settings", {}).get("nonpreemptible")) if first else None
    stop_all()          # the first answer then comes from the version just deployed
    for rnd in range(1, 5):
        url = web_url(a, bool(np)) + "/_kg/api/status"
        t, fails, st = time.time(), [], None
        while st is None and len(fails) < 8:
            try:
                req = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok["owner"]})
                st = json.load(urllib.request.urlopen(req, timeout=300))
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
                fails.append(str(getattr(exc, "code", type(exc).__name__)))
                time.sleep(STATUS_RETRY_S)
        if st is None:
            print(f"prime: no answer after {len(fails)} tries ({', '.join(fails)}); run `deploy.py prime` again")
            return
        boot = st.get("container", {}).get("boot", {})
        if not boot.get("snapshots", True):
            print("prime: this deployment runs without memory snapshots; nothing to prime")
            return
        active_np = bool(st.get("settings", {}).get("nonpreemptible"))
        if st.get("passive") or active_np != bool(np):
            np = active_np
            print(f"prime {rnd}: the active web function is {'WebNP' if np else 'Web'}; asking it", flush=True)
            continue
        state = boot.get("snapshot", "?")
        print(f"prime {rnd}: answered in {time.time() - t:.1f}s"
              + (f" after {len(fails)} failed tries ({', '.join(fails)})" if fails else "")
              + f"; snapshot {state}; start {boot.get('total_s')} s in the container", flush=True)
        if state == "restored":
            return
        stop_all()
    print("prime: no start restored a snapshot in four rounds; the next starts may still take one")


def web_url(a, np: bool = False) -> str:
    import modal
    cls = modal.Cls.from_name(app_name(a), "WebNP" if np else "Web")
    return cls().web.get_web_url()


def urls_lines(u: str, u_np: str) -> str:
    """The studio's URLs as `urls` prints them (bootstrap.py prints the same)."""
    return (f"web       {u}/lineinfo/   (viewer {u}/isa/)\n"
            f"mcp       {u}/mcp         (Authorization: Bearer <agent token>)\n"
            f"console   {u}/_kg/console (the owner console; sign in with the owner token)\n"
            f"non-preemptible web function: {u_np}\n")


KBOX_APP = "kernelbox"                     # KernelBox's app (kernelbox.modal_shared), and its router's function
KBOX_ROUTER_FN = "mcp_server"


def live_router_url(modal_env: "str | None") -> "str | None":
    """KernelBox's router's address as Modal reports it in ``modal_env`` (None: the selected one): None when
    no KernelBox is deployed there, "" when Modal names no address."""
    import modal
    try:
        return modal.Function.from_name(KBOX_APP, KBOX_ROUTER_FN, environment_name=modal_env).get_web_url() or ""
    except modal.exception.NotFoundError:
        return None


def kbox_mcp_url() -> "str | None":
    """KernelBox's MCP URL in the selected environment, as Modal reports its router's address (suffixed or
    not), or None when no KernelBox is deployed there."""
    url = live_router_url(None)
    return url.rstrip("/") + "/mcp" if url else None


def cmd_urls(a) -> None:
    urls = live_web_urls(app_name(a), getattr(a, "env", None))
    if all(url is None for url in urls.values()):   # not deployed yet, or stopped
        print(f"studio    {app_name(a)} is not deployed in this environment, or is stopped, so Modal names no "
              "address for it now (a stopped studio comes back at its own address when it is deployed again)")
    elif not all(urls.values()):
        sys.exit("Modal names no address for " + " and ".join(f"{app_name(a)}'s {fn}" for fn, url in urls.items()
                                                             if not url) + ": run it again")
    else:
        print(urls_lines(urls["Web"], urls["WebNP"]), end="")
    if getattr(a, "cpu_only", False):               # a studio with no KernelBox: none to name or look up
        return
    try:
        kbox = kbox_mcp_url()
    except Exception as exc:                        # noqa: BLE001 - said; the studio's lines above stand
        print(f"kernelbox (unavailable: its address cannot be read now, {type(exc).__name__}: {str(exc)[:200]}; "
              "run it again)")
        return
    print(f"kernelbox {kbox}   (KernelBox's MCP in this environment)" if kbox else
          "kernelbox (no KernelBox is deployed in this environment)")


def cmd_status(a) -> None:
    tok = load_tokens(a)
    req = urllib.request.Request(web_url(a) + "/_kg/api/status",
                                 headers={"Authorization": "Bearer " + tok["owner"]})
    print(json.dumps(json.load(urllib.request.urlopen(req, timeout=900)), indent=1))


def _value(raw: str):
    low = raw.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        return raw


def cmd_settings(a) -> None:
    tok = load_tokens(a)
    base = web_url(a) + "/_kg/api/"
    h = {"Authorization": "Bearer " + tok["owner"], "Content-Type": "application/json"}
    def refusal(e) -> str:
        raw = e.read() or b""
        try:
            got = json.loads(raw)
        except ValueError:
            return raw.decode("utf-8", "replace")[:200]
        return got.get("error", "") if isinstance(got, dict) else str(got)[:200]
    try:
        st = json.load(urllib.request.urlopen(urllib.request.Request(base + "status", headers=h),
                                              timeout=900))
    except urllib.error.HTTPError as e:
        sys.exit(f"status refused ({e.code}): {refusal(e)}")
    if not a.set:
        print(json.dumps({**({"cpu_only": True} if st.get("cpu_only") else {}),
                          "settings": st["settings"], "settings_rev": st.get("settings_rev"),
                          "kbox_router": st.get("kbox_router"), "guard": st.get("guard"),
                          "memory": st.get("memory")}, indent=1))
        return
    body = {}
    for kv in a.set:
        k, sep, v = kv.partition("=")
        if not sep:
            sys.exit(f"--set takes KEY=VALUE, not {kv!r}")
        body[k.strip()] = _value(v)
    body["if_rev"] = st.get("settings_rev")
    req = urllib.request.Request(base + "settings", data=json.dumps(body).encode(), headers=h,
                                 method="POST")
    try:
        out = json.load(urllib.request.urlopen(req, timeout=900))
    except urllib.error.HTTPError as e:
        sys.exit(f"not saved ({e.code}): {refusal(e)}")
    print(json.dumps({"settings": out["settings"], "autoscaler": out.get("autoscaler")}, indent=1))
    for part in ("guard", "memory"):
        note = (out.get(part) or {}).get("note")
        if note:                 # e.g. warm_minutes above 60 without the guard scheduled
            print("note: " + note)


def cmd_release(a) -> None:
    what = a.what or "all"
    tok = load_tokens(a)
    base = web_url(a) + "/_kg/api/"
    h = {"Authorization": "Bearer " + tok["owner"], "Content-Type": "application/json"}
    req = urllib.request.Request(base + "release", data=json.dumps({"what": what}).encode(),
                                 headers=h, method="POST")
    try:
        urllib.request.urlopen(req, timeout=300).read()
    except urllib.error.HTTPError as e:
        raw = e.read() or b""
        try:
            why = json.loads(raw).get("error", "")
        except (ValueError, AttributeError):
            why = raw.decode("utf-8", "replace")[:200]
        sys.exit(f"not released ({e.code}): {why}")
    if what in ("studio", "all"):
        print("stopping: " + ("KernelBox's router and GPUs are released first (up to a few "
                              "minutes), then the studio stops" if what == "all" else "the studio")
              + " (not polled: asking for its status would start it again)")
        return
    for _ in range(60):
        time.sleep(RELEASE_POLL_S)
        try:
            st = json.load(urllib.request.urlopen(urllib.request.Request(base + "status", headers=h),
                                                  timeout=300))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"(status: {exc}; retrying)")
            continue
        rel = st.get("release") or {}
        if rel.get("done"):
            bad = 0
            for r in rel.get("results", []):
                print(f"{r.get('what')}: {r.get('result')}"
                      + (f" ({r['secs']} s)" if r.get("secs") is not None else ""))
                bad += str(r.get("result", "")).startswith(("error", "not stopped", "kept: could not"))
            sys.exit(1 if bad else 0)
    sys.exit("still working after 3 minutes; `deploy.py status` shows the result")


def cmd_console(a) -> None:
    d = Path(os.path.expanduser(a.dir or "~/.local/share/kernelgod-console"))
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(d / "index.html", (HERE / "console.html").read_bytes(), fsync=False)  # a copy
    print(f"wrote {d / 'index.html'} (the only file the page needs); serve it with\n"
          f"  python3 -m http.server 8330 --bind 127.0.0.1 --directory {d}\n"
          "and open http://127.0.0.1:8330/")


def cmd_stop(a) -> None:
    modal_env = target_env(a)
    subprocess.run([sys.executable, "-m", "modal", "app", "stop", "-y", "-e", modal_env,
                    app_name(a)], check=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["init", "secret", "endpoint-key", "sched", "deploy", "prime",
                                        "status", "settings", "release", "console", "urls", "stop"])
    ap.add_argument("what", nargs="?", choices=["router", "gpus", "studio", "all"],
                    help="release: what to stop now (default all)")
    ap.add_argument("--app", help="the app name (default kernelgod-studio, or KG_STUDIO_APP)")
    ap.add_argument("--agent", action="append", help="init: an agent id to mint a token for (repeatable)")
    ap.add_argument("--rotate", action="store_true", help="init: replace existing tokens")
    ap.add_argument("--kbox-url", help="secret: the KernelBox MCP URL (…/mcp)")
    ap.add_argument("--kbox-token-file", help="secret: a KernelBox tokens.json or bare-token file")
    ap.add_argument("--kbox-agent", help="secret: which agent of that file")
    ap.add_argument("--kbox-posture", choices=["trusted", "untrusted"],
                    help="secret: the serve's GPU lane (KBOX_MCP_POSTURE): untrusted for a "
                         "studio's token, which KernelBox never gives the trusted one")
    ap.add_argument("--from", dest="src", default="~/stall_data", help="sched: the bundle dir")
    ap.add_argument("--package", choices=sorted(PACKAGE_ARCHES),
                    default=os.environ.get("KG_STUDIO_PACKAGE", "").strip() or "full",
                    help="sched/deploy: the release package (full: today's image; fast: no "
                         "Nsight Compute, a smaller Python, the arches sm_89..sm_120a); "
                         "default KG_STUDIO_PACKAGE, else full")
    ap.add_argument("--arches", help="sched/deploy: comma-separated (default: the package's)")
    ap.add_argument("--region", default="us-east",
                    help="deploy: the container's Modal region ('' = anywhere); us-east is "
                         "where Modal takes in every request, so a container elsewhere makes each "
                         "request travel on to it (in eu-west, about 70 ms more per small request and 270 ms "
                         "more per CUDA edit). Nothing compares it with the live studio's region, so choose "
                         "it at the first deploy")
    ap.add_argument("--no-snapshot", action="store_true",
                    help="deploy: without memory snapshots (a workspace whose runtime lacks them)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="settings: change one (repeatable)")
    ap.add_argument("--dir", help="console: where to write index.html")
    ap.add_argument("--guard", choices=["auto", "on", "off"], default="auto",
                    help="deploy: schedule the guard cron (one of Modal's 5 scheduled functions per "
                         "workspace); auto: only when the stored settings need it (warm_minutes > 60)")
    ap.add_argument("--no-prime", action="store_true",
                    help="deploy: skip prime (cold starts until one restores the new snapshot)")
    ap.add_argument("-e", "--env",
                    help="the Modal environment (secret/endpoint-key/sched/deploy/stop need it named: --env, "
                         "or MODAL_ENVIRONMENT; main only with --env main); the others use it "
                         "when given")
    ap.add_argument("--cpu-only", action="store_true",
                    help="secret: the studio's tokens alone, with no KernelBox URL or token; deploy: "
                         "KG_CPU_ONLY=1, a studio that never calls a KernelBox and runs nothing on "
                         "a GPU; urls: the studio's addresses alone")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="deploy: a checkout with tracked changes (said loudly)")
    a = ap.parse_args(argv)
    if app_name(a) == deploy_guard.ROUTER_APP:      # the installer refuses it too (bootstrap.py RESERVED)
        sys.exit(f"[deploy] refused: {deploy_guard.ROUTER_APP!r} is KernelBox's router's app name, which no "
                 f"studio may take, so nothing was changed: deploy the router with `{deploy_guard.ROUTER_COMMAND}`, "
                 f"and a studio with `{deploy_guard.STUDIO_COMMAND} --app <another name>`.")
    if a.env is not None:          # the read commands too, when it is given
        target_env(a)
    globals()["cmd_" + a.command.replace("-", "_")](a)


if __name__ == "__main__":
    main()
