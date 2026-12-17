# /// script
# requires-python = "==3.12.*"
# dependencies = ["modal==1.5.5"]
# ///
"""Install your own KernelBox on Modal and connect a KernelScope page to it.

KernelBox is the small server that runs a KernelScope page's GPU work. This script puts one in your own Modal
account and gives you a code that connects the page to it.

Everything it sends goes to Modal, under your own Modal login. From the page's server it only downloads the
bundle, and it never tells that server your KernelBox's address. It never prints or sends your Modal token, never
replaces a KernelBox app it did not deploy, never opens a browser, and sends no telemetry. Your KernelBox keeps
no token, answers only the pages you connected, and refuses GPU work past --gpu-usd-per-day US dollars a day (UTC).
The page can move that daily limit later, but never past --gpu-usd-ceiling (100 by default, and at most), which only
a run of this script sets, so a page that is taken over can never make your GPU cost more than you chose here.

What it does, in order:
1. The first time, it logs you in to Modal with Modal's own login, which prints a link for you to open.
2. It downloads the KernelBox bundle from the page's server and checks the bytes against the sha256 in the
   bundle's file name. Anything else is refused and nothing is deployed. The bundle comes from the page's server,
   so you trust that server as much as this script, which came from the same place.
3. It deploys the bundle as the Modal apps `kernelbox` and `kernelbox-gpu` into the Modal environment
   `kernelscope`, which it makes when it is missing (MODAL_ENVIRONMENT names another). A rerun updates that
   KernelBox in place, or only makes a new code when nothing changed.
4. It lists the browsers connected to your KernelBox, then prints a code to paste into the page (and copies it to
   your clipboard when it can) and a link to open instead. Either one works once, within 5 minutes.

The page's "Use your own Modal GPU" panel gives you this file with the page's settings filled in (the FILLED_
lines below): "Copy script" copies it and "Download script" saves it as kbox_install.py. Run it with
`uv run kbox_install.py`, which needs no arguments and brings a matching Python and the Modal client. A copy
without its FILLED_ lines takes them as --page, --bundle and --for instead. Without uv, run it with Python 3.12
that has `python3 -m pip install modal==1.5.5`.

To remove everything, delete its Modal environment: `modal environment delete kernelscope` (it deletes its apps,
volumes and dicts). If the script said KernelBox went into your default environment, run `modal app stop
kernelbox` and `modal app stop kernelbox-gpu` there first, then `modal volume delete kbox-page-keys`,
`modal volume delete kbox-task-store`, and `modal dict delete NAME` for each `kbox-` dict `modal dict list` shows.
"""
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

# Modal runs part of this script (install_here) in a container on the same Python as here, and KernelBox's deploy
# needs 3.12 there, so this must be 3.12 too. Said before `import modal`, so the person hears what to do.
PYTHON = "3.12"
if __name__ == "__main__" and "%d.%d" % sys.version_info[:2] != PYTHON:
    sys.exit(f"[kbox] this is Python {sys.version.split()[0]}, and the script needs Python {PYTHON}: run it with "
             f"uv run, which brings a matching Python, or with python{PYTHON} that has the Modal client")
try:
    import modal
except ImportError:
    if __name__ != "__main__":
        raise
    sys.exit(f"[kbox] this Python ({sys.executable}) has no Modal client: run the script with uv run, or "
             f"install the client with {sys.executable} -m pip install modal==1.5.5")

# The panel's "Copy script" fills in the first four of these lines, and only those, so the copy runs with no arguments.
# The published script leaves them as they are and takes --page, --bundle, --for, --gpu-usd-per-day and
# --gpu-usd-ceiling instead.
FILLED_PAGE = ""
FILLED_BUNDLE = ""
FILLED_FOR = ""
FILLED_USD_PER_DAY = 5
FILLED_USD_CEILING = 100
# the most a daily limit or ceiling may be
MAX_USD_PER_DAY = 100

# The app's default GPU, for a call that names none, in the GPU catalog's spelling.
DEFAULT_GPU = "RTX-PRO-6000"

KBOX_APP, KBOX_GPU_APP = "kernelbox", "kernelbox-gpu"
KBOX_ENV = "kernelscope"          # a Modal environment of its own, away from the person's other apps
LINK_DICT = "kbox-page-link"      # holds the pending code's sha256 and the record of the last deploy
DEPLOYED_KEY = "deployed"
CODE_KEY = "code/cell"            # this script's code slot: a link with it takes the KernelBox back
CODE_TTL_S = 300
KEYS_VOLUME = "kbox-page-keys"    # the browsers' keys, kept by the router (kernelbox/mcp/page_link.py)
KEY_IDLE_S = 30 * 24 * 3600
MAX_PAGE_ORIGINS = 8
# The deploying container's packages. kernelbox.deploy loads the router, whose page-link check reads browser keys
# with cryptography, so it is pinned here as kernelbox/mcp/image_constraints.txt pins it.
PACKAGES = ("modal==1.5.5", "cryptography==50.0.1")
BUNDLE_KIND = "kbox-page-bundle@1"
MAX_BUNDLE = 64 << 20             # compressed bytes
CLIPBOARD_TIMEOUT_S = 3
LOOPBACK = ("127.0.0.1", "localhost", "::1")
# An origin exactly as a browser sends it (KernelBox's own rule, kernelbox.mcp.settings._ORIGIN_RE): lowercase
# https, or http on this computer's loopback, with a port from 1 to 65535, no leading zero, never the default.
_ORIGIN_RE = re.compile(r"(https)://[a-z0-9.-]+(?::([1-9][0-9]{0,4}))?"
                        r"|(http)://(?:localhost|127\.0\.0\.1|\[::1\])(?::([1-9][0-9]{0,4}))?")


class CellError(Exception):
    """A refusal, said to the person in words; nothing was deployed after it."""


# ---- the settings: checked once, here; this dict is all that crosses into Modal ------------------------------

def _origin(url: str) -> str:
    """scheme://host[:port] in lowercase, or "" for text that is not a URL."""
    try:
        u = urllib.parse.urlsplit(url)
    except ValueError:
        return ""
    return f"{u.scheme}://{u.netloc}".lower()


def _url_ok(url: str, http_ok: bool) -> bool:
    """https with a host, or, when ``http_ok``, plain http to this computer's loopback."""
    try:
        u = urllib.parse.urlsplit(url)
        host = u.hostname
    except ValueError:
        return False
    return bool(host) and (u.scheme == "https" or (http_ok and u.scheme == "http" and host in LOOPBACK))


def _origin_as_sent(origin: str) -> bool:
    m = _ORIGIN_RE.fullmatch(origin)
    if not m:
        return False
    scheme, port = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    return port is None or (int(port) <= 65535 and int(port) != {"https": 443, "http": 80}[scheme])


def settings(page: str, bundle: str, usd=5, setup: str = "", usd_ceiling=MAX_USD_PER_DAY) -> dict:
    """The run's settings, or CellError naming the first bad one. A page on this computer's loopback (a dev or
    test serve) may be plain http, and so may its bundle, which this computer downloads from the same server.
    ``usd`` is the daily GPU spend limit KernelBox starts with, and ``usd_ceiling`` the highest a page may then set
    it to, so 0 < usd <= usd_ceiling <= MAX_USD_PER_DAY."""
    if re.search(r"[^\x21-\x7e]", page):
        raise CellError(f"the page's URL {page!r} holds a space or control character")
    origin = _origin(page)
    if not origin:
        raise CellError(f"the page's URL {page!r} is not a URL")
    if not _url_ok(page, True) or "#" in page:
        raise CellError(f"the page's URL {page!r} is not an https URL without a # part")
    if not _origin_as_sent(origin):       # KernelBox refuses any other origin when it starts
        raise CellError(f"the page's origin {origin!r} is not one a browser sends: https://host or "
                        "https://host:port (lowercase letters, digits, dots and dashes; a port from 1 to "
                        "65535 with no leading zero, never 443), or http on this computer's loopback")
    http_ok = origin.startswith("http://")
    try:
        name = urllib.parse.urlsplit(bundle).path.rsplit("/", 1)[-1]
    except ValueError:
        name = ""
    m = re.fullmatch(r"([0-9a-f]{64})\.tar\.gz", name)
    if not m:
        raise CellError(f"the bundle's URL {bundle!r} does not end in <sha256>.tar.gz, as the page gives it")
    if not _url_ok(bundle, http_ok):
        raise CellError(f"the bundle's URL {bundle!r} is not an https URL")
    if _origin(bundle) != origin:
        raise CellError(f"the bundle's URL {bundle!r} is not on the page's server ({origin}): the script "
                        "deploys only the page's own bundle")
    top = MAX_USD_PER_DAY
    if not 0 < usd <= top:                # NaN fails this too
        raise CellError(f"the daily GPU spend cap {usd!r} is not a number of US dollars above 0, at most {top}")
    if not usd_ceiling <= top:            # NaN fails this and the next
        raise CellError(f"the daily GPU spend ceiling {usd_ceiling!r} is above {top} US dollars, the most it may be")
    if not usd <= usd_ceiling:
        raise CellError(f"the daily GPU spend ceiling {usd_ceiling!r} is below the daily cap ({usd!r}): give a "
                        "--gpu-usd-ceiling at least as high as --gpu-usd-per-day")
    if setup and not re.fullmatch(r"[A-Za-z0-9_-]{16,43}", setup):
        raise CellError(f"--for {setup!r}: the setup id the panel's script carries")
    return {"page": page, "origins": [origin], "bundle_url": bundle, "sha256": m.group(1), "usd": usd,
            "ceiling": usd_ceiling, "setup": setup, "http_ok": http_ok}


def deploy_env(s: dict) -> dict:
    """The page-only KernelBox's settings, read by `python -m kernelbox.deploy` (kernelbox.mcp.settings)."""
    return {"KBOX_PAGE_ONLY": "1",
            "KBOX_PAGE_ORIGINS": ",".join(s["origins"]),
            "KBOX_GPU_USD_PER_DAY": str(s["usd"]),
            # the highest daily cap a page may set (/page/v1/gpu limit); a changed one deploys again
            "KBOX_GPU_USD_CEILING": str(s["ceiling"]),
            "KBOX_MCP_MODAL_GPU": DEFAULT_GPU,   # a call that names no GPU
            "KBOX_BUNDLE_SHA256": s["sha256"],
            "KBOX_PACKAGE": "full",              # Nsight Compute profiles
            # GPU containers start from a memory snapshot taken before any CUDA context
            #, as production's do
            "KBOX_GPU_MEMORY_SNAPSHOT": "1",
            "KBOX_MCP_MIN_CONTAINERS": "0",      # the router scales to zero
            "KBOX_SWEEP_SCHEDULE": "off"}        # a workspace allows 5 scheduled functions


def settings_record(s: dict) -> dict:
    """Everything the deploy is given: a rerun with any of it changed deploys again."""
    return {"deploy_env": deploy_env(s), "packages": list(PACKAGES)}


# ---- the bundle: downloaded here, checked, extracted inside Modal --------------------------------------------

def download_bundle(s: dict) -> bytes:
    """The bundle's bytes, checked against its sha256 and size cap. It is downloaded on this computer, which
    reaches the page's server even where Modal can't (a private network)."""
    http_ok = s["http_ok"]

    class NoInsecureRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not _url_ok(newurl, http_ok):
                raise CellError(f"the bundle URL redirected to a non-https URL ({_origin(newurl)})")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    out = bytearray()
    try:
        with urllib.request.build_opener(NoInsecureRedirects).open(s["bundle_url"], timeout=120) as r:
            while chunk := r.read(1 << 20):
                out += chunk
                if len(out) > MAX_BUNDLE:
                    raise CellError(f"the bundle is larger than {MAX_BUNDLE >> 20} MiB: refused")
    except urllib.error.HTTPError as e:
        raise CellError(f"the page's server answered HTTP {e.code} for the bundle") from None
    except (urllib.error.URLError, OSError) as e:
        raise CellError(f"the bundle could not be downloaded: {e}") from None
    got = hashlib.sha256(out).hexdigest()
    if got != s["sha256"]:
        raise CellError(f"the bundle's sha256 is {got}, not the pinned {s['sha256']}: refused, nothing deployed")
    return bytes(out)


def unpack_bundle(blob: bytes, sha256: str, dest) -> Path:
    """Check ``blob`` again (it crossed into Modal) and extract it into ``dest``; else CellError, with nothing
    left extracted. The sha256 is what makes the bundle safe to run. tarfile's "data" filter keeps the files,
    directories and links that stay inside ``dest``, and refuses a member or link that leaves it, an absolute
    link and a special file."""
    if len(blob) > MAX_BUNDLE or hashlib.sha256(blob).hexdigest() != sha256:
        raise CellError("the bundle that reached Modal is not the one that was checked: refused")
    dest = Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, mode=0o755)
    try:
        try:
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
                tf.extractall(dest, filter="data")
        except (OSError, EOFError, tarfile.TarError, zlib.error) as e:
            raise CellError(f"the bundle could not be extracted: {e}") from None
        try:
            kind = json.loads((dest / "INSTALLER.json").read_text()).get("kind")
        except (OSError, ValueError, AttributeError):
            kind = None
        if kind != BUNDLE_KIND:
            raise CellError("the bundle has no INSTALLER.json of a KernelBox page bundle: refused")
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


# ---- Modal: what is deployed, the deploy, the code (these run inside Modal, in install_here) -----------------

def _link_dict(env: str):
    return modal.Dict.from_name(LINK_DICT, environment_name=env, create_if_missing=True)


def _history(app_id: str) -> int:
    """The app's latest deployed version, from `modal app history --json`: any deploy of it, by any tool, raises
    it. NO_COLOR keeps Modal's JSON plain."""
    try:
        done = subprocess.run([sys.executable, "-m", "modal", "app", "history", app_id, "--json"],
                              capture_output=True, text=True, timeout=120, env={**os.environ, "NO_COLOR": "1"})
        if done.returncode:
            raise ValueError(done.stderr.strip()[-300:] or f"exit {done.returncode}")
        return max(int(str(h["version"]).removeprefix("v")) for h in json.loads(done.stdout))
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:   # max() of none
        raise CellError(f"could not read the deployments of the app {app_id} ({exc}): "
                        "run the script again") from None


def deployments(env: str) -> dict:
    """{app name: [app id, latest version], or None when Modal says no such app}, for both KernelBox apps. Any
    other error refuses, so someone's KernelBox is never mistaken for none."""
    out = {}
    for name in (KBOX_APP, KBOX_GPU_APP):
        try:
            app_id = modal.App.lookup(name, environment_name=env).app_id
        except modal.exception.NotFoundError:
            out[name] = None
            continue
        except Exception as exc:          # noqa: BLE001 - said in words
            raise CellError(f"could not tell whether the app {name!r} is deployed in {env!r} "
                            f"({type(exc).__name__}: {exc}): run the script again") from None
        out[name] = [app_id, _history(app_id)]
    return out


def router_origin(env: str) -> str:
    """The deployed router's origin, https://<name>[.<region>].modal.run."""
    try:
        url = modal.Function.from_name(KBOX_APP, "mcp_server", environment_name=env).get_web_url()
    except Exception as exc:              # noqa: BLE001 - said in words
        raise CellError(f"KernelBox's router is not deployed in {env!r} ({type(exc).__name__}: {exc})") from None
    origin = _origin(url or "")
    if not re.fullmatch(r"https://[a-z0-9-]+(\.[a-z0-9-]+)?\.modal\.run", origin):
        raise CellError(f"KernelBox's router URL {url!r} is not https://<name>[.<region>].modal.run")
    return origin


def run_deploy(root, env: str, s: dict) -> int:
    """`python -m kernelbox.deploy deploy --env <env>` from the extracted bundle; its exit code."""
    r = str(root)
    environ = {k: v for k, v in os.environ.items() if not k.startswith(("KBOX_", "KSCOPE_"))}
    environ.update(deploy_env(s))
    environ.update({"PYTHONPATH": f"{r}/core:{r}/studio/kernelbox/python:{r}/studio/kerneltools/python",
                    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    return subprocess.run([sys.executable, "-m", "kernelbox.deploy", "deploy", "--env", env],
                          cwd=r, env=environ).returncode


def keep_origins(rec, origins: list) -> list:
    """The pages the last deploy answered, then this page, so a rerun from another page connects it too rather
    than cutting the others off. A page already connected keeps the order, so nothing changes."""
    try:
        before = str(rec["settings"]["deploy_env"]["KBOX_PAGE_ORIGINS"]).split(",")
    except (KeyError, TypeError):
        return origins
    mine = origins[-1]
    kept = [o for o in dict.fromkeys(before) if _origin_as_sent(o)]
    return kept if mine in kept else (kept + [mine])[-MAX_PAGE_ORIGINS:]


def mint_code(link) -> str:
    """A new single-use code. Only its sha256 is stored (replacing any pending code), for 5 minutes."""
    code = secrets.token_urlsafe(32)
    link.put(CODE_KEY, {"sha256": hashlib.sha256(code.encode()).hexdigest(),
                        "expires": int(time.time()) + CODE_TTL_S})
    return code


def install(env: str, s: dict, blob=None, workdir: str = "/tmp/kbox-page") -> dict:
    """Deploy unless this bundle already runs with these settings, then mint a code: {"kbox": origin,
    "code": code}. {"need_bundle": True} when a deploy needs the bundle's bytes; {"error": words} on a refusal."""
    try:
        link = _link_dict(env)
        now = deployments(env)
        rec = link.get(DEPLOYED_KEY)
        # The record names the app versions this script's last deploy left. When they still match, both apps are
        # this script's and untouched since; no app at all is nobody's.
        ours = isinstance(rec, dict) and rec.get("apps") == now
        if ours:
            s = {**s, "origins": keep_origins(rec, s["origins"])}
        if ours and rec.get("ok") is True and rec.get("settings") == settings_record(s):
            print(f"[kbox] KernelBox in {env!r} already runs bundle {s['sha256'][:12]} with "
                  "these settings: a new code only", flush=True)
        else:
            if not ours and any(now.values()):
                raise CellError(f"the Modal environment {env!r} holds a KernelBox app this script did not "
                                "deploy, or one deployed again since, and the script never replaces it: run "
                                "the script again with MODAL_ENVIRONMENT set to another environment's name")
            if blob is None:
                return {"need_bundle": True}
            root = unpack_bundle(blob, s["sha256"], workdir)
            print(f"[kbox] deploying KernelBox (bundle {s['sha256'][:12]}) into the Modal environment "
                  f"{env!r}, for the pages {', '.join(s['origins'])}, with a daily GPU spend limit of "
                  f"{s['usd']} USD that a page may set to at most {s['ceiling']} USD", flush=True)
            rc = run_deploy(root, env, s)
            # What the deploy left is this script's, failed or not, so a rerun may deploy over it. Only a deploy
            # that ended well, with both apps there, lets a rerun skip it.
            after = deployments(env)
            link.put(DEPLOYED_KEY, {"apps": after, "settings": settings_record(s),
                                    "ok": rc == 0 and all(after.values()), "at": int(time.time())})
            if rc:
                raise CellError(f"the KernelBox deploy failed (exit {rc}): the lines above say why")
            if not all(after.values()):
                raise CellError("the KernelBox deploy ended, but Modal does not list both apps")
        return {"kbox": router_origin(env), "code": mint_code(link)}
    except CellError as e:
        return {"error": f"[kbox] {e}"}
    except Exception as e:                    # noqa: BLE001 - said to the person, not lost in logs
        import traceback
        traceback.print_exc()
        return {"error": f"[kbox] the install failed: {type(e).__name__}: {e}"}


def run_install(call, s: dict) -> dict:
    """``call(blob)`` (the Modal function) once, and again with the bundle's bytes only when it needs them, so a
    rerun that deploys nothing downloads nothing."""
    out = call(None)
    if out.get("need_bundle"):
        try:
            blob = download_bundle(s)
        except CellError as e:
            return {"error": f"[kbox] {e}"}
        print(f"[kbox] bundle {s['sha256'][:12]} downloaded and checked", flush=True)
        out = call(blob)
    return out


# ---- this computer: login, environment, connected browsers, the code -----------------------------------------

def logged_in() -> bool:
    """Whether the Modal client has a login (it only checks that one is there)."""
    from modal.config import config
    return bool(config.get("token_id") and config.get("token_secret"))


def log_in(argv) -> int:
    """Modal's own login, then this script again in a fresh process, which reads the new login."""
    print("[kbox] logging in to Modal: Modal will say it could not open a browser, which is expected. Open the "
          "link it prints and approve it.", flush=True)
    # Python's webbrowser takes BROWSER as the browser to use, and Modal opens nothing with one it does not
    # know, so it prints its login link instead (Modal has no flag for this).
    rc = subprocess.run([sys.executable, "-m", "modal", "setup"],
                        env={**os.environ, "BROWSER": "kbox-prints-the-link"}).returncode
    if rc:
        print("[kbox] the Modal login did not finish, so nothing was deployed", file=sys.stderr)
        return rc
    # a child rather than execv, which on Windows ends this process and hands the terminal back mid-run
    return subprocess.run([sys.executable, os.path.abspath(sys.argv[0]), *argv, "--after-login"]).returncode


def pick_environment() -> str:
    """MODAL_ENVIRONMENT when set; else KBOX_ENV, made when missing; else "" (the default environment) when
    Modal refuses to make it."""
    named = os.environ.get("MODAL_ENVIRONMENT", "").strip()
    if named:
        return named
    from modal import environments
    try:
        have = {e.name for e in environments.list_environments()}
    except Exception as exc:              # noqa: BLE001 - a failed listing must not pick another place
        raise CellError(f"could not list your Modal environments ({type(exc).__name__}: {exc}): check the Modal "
                        "login and run the script again") from None
    if KBOX_ENV in have:
        return KBOX_ENV
    try:
        environments.create_environment(KBOX_ENV)
    except Exception as exc:              # noqa: BLE001 - the default environment still works
        print(f"[kbox] could not make a Modal environment of its own ({type(exc).__name__}: {exc}), so "
              "KernelBox goes into your default one", flush=True)
        return ""
    print(f"[kbox] made the Modal environment {KBOX_ENV!r} for your KernelBox", flush=True)
    return KBOX_ENV


def connected_browsers(env) -> list:
    """The browsers that can use this KernelBox now, newest use first. It only reads your own KernelBox's key
    volume, with your own Modal login. A key counts when it has a file, no revocation and a use within 30 days. A key
    another browser added counts only when it was added after the latest take-back, by a key that still counts
    (the rule of page_link.KeyDir)."""
    vol = modal.Volume.from_name(KEYS_VOLUME, environment_name=env)
    names = {}
    for d in ("keys", "revoked", "epochs", "used"):
        try:
            names[d] = [e.path.rsplit("/", 1)[-1] for e in vol.listdir(d)]
        except (modal.exception.NotFoundError, FileNotFoundError):    # no router has started yet
            names[d] = []

    def read(path: str) -> bytes:
        return b"".join(vol.read_file(path))
    revoked = set(names["revoked"])
    epoch = max((int(n) for n in names["epochs"] if n.isdigit()), default=0) / 1000.0
    now, out = time.time(), []
    for name in names["keys"]:
        kid = name[:-5]
        if not name.endswith(".json") or not re.fullmatch(r"[A-Za-z0-9_-]{22}", kid) or kid in revoked:
            continue
        try:
            rec = json.loads(read(f"keys/{name}"))
            created = float(rec.get("created") or 0)
        except (ValueError, TypeError, AttributeError, OSError):
            continue
        cls, by = rec.get("class"), rec.get("added_by")
        if cls not in ("cell", "browser") or not isinstance(rec.get("jwk"), dict):
            continue
        if cls == "browser" and (created <= epoch or not isinstance(by, str) or by in revoked):
            continue
        used = created
        if kid in names["used"]:
            try:
                used = max(used, float(read(f"used/{kid}")))
            except (ValueError, OSError):
                pass
        if now - used <= KEY_IDLE_S:
            out.append({"key_id": kid, "label": str(rec.get("label") or "")[:80], "class": cls,
                        "created": created, "last_used": used, "added_by": by})
    cells = {k["key_id"] for k in out if k["class"] == "cell"}
    out = [k for k in out if k["class"] == "cell" or k["added_by"] in cells]
    return sorted(out, key=lambda r: -r["last_used"])


def disconnect_all(env, keys: list) -> None:
    """Revoke every one of ``keys`` at the router, for good. It only ever adds empty revocation files to your own
    key volume, and never removes or changes a file."""
    vol = modal.Volume.from_name(KEYS_VOLUME, environment_name=env)
    with vol.batch_upload(force=True) as up:
        for k in keys:
            up.put_file(io.BytesIO(b""), f"revoked/{k['key_id']}")


def browsers_text(keys: list, disconnected: bool = False) -> str:
    if not keys:
        return "No browser is connected to your KernelBox " + ("now." if disconnected else "yet.")
    day = lambda t: time.strftime("%Y-%m-%d", time.gmtime(t))      # noqa: E731
    lines = [f"Browsers that can use your KernelBox now ({len(keys)}):"]
    lines += [f"    {k['label'] or 'a browser'}: connected {day(k['created'])}, last used {day(k['last_used'])}"
              for k in keys]
    lines.append("If one of them isn't yours, run this script again with --disconnect-all, then connect "
                 "your own browsers again.")
    return "\n".join(lines)


def code_text(out: dict) -> str:
    """What the person pastes into the page: the KernelBox's host and the code."""
    return out["kbox"].removeprefix("https://") + "/" + out["code"]


def link_text(out: dict, s: dict) -> str:
    """The page with the host, the code and the setup id in its # part, which a browser never sends to a
    server. The key never holds 'code=', which a sign-in page would take for its own code."""
    tail = f"/{s['setup']}" if s["setup"] else ""
    return f"{s['page']}#kbox-link={code_text(out)}{tail}"


def _wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def clipboard_commands() -> list:
    """The commands that put text on this computer's own clipboard, the likeliest first. Over ssh to a Mac, pbcopy
    would fill the Mac's clipboard, not the person's, so there is none."""
    if sys.platform == "darwin":
        return [] if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY") else [["pbcopy"]]
    if sys.platform == "win32":
        return [["clip"]]
    cmds = [["clip.exe"]] if _wsl() else []
    if os.environ.get("WAYLAND_DISPLAY"):
        cmds.append(["wl-copy"])
    if os.environ.get("DISPLAY"):
        cmds += [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    return cmds


def copy_to_clipboard(text: str) -> bool:
    """Whether ``text`` (ASCII) is now on the clipboard. Any failure only means it is not."""
    for cmd in clipboard_commands():
        try:
            done = subprocess.run(cmd, input=text.encode("ascii"), stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=CLIPBOARD_TIMEOUT_S)
            if done.returncode == 0:
                return True
        except Exception:                 # noqa: BLE001 - no clipboard tool, a hang, no display: print only
            continue
    return False


def green(text: str) -> str:
    """``text`` in bright green on a terminal that shows colour, else as it is."""
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    if sys.platform == "win32" and not os.environ.get("WT_SESSION"):    # an old console prints the escapes
        return text
    return f"\033[1;32m{text}\033[0m"


def say_connect(out: dict, s: dict) -> None:
    code = code_text(out)
    print(f"\nEnter this code in the page:\n\n    {code}\n", flush=True)     # before any clipboard tool runs
    if copy_to_clipboard(code):
        print(green("Copied to your clipboard: just paste it into the page.") + "\n")
    print(f"Or open this link in the browser where the page is open:\n\n    {link_text(out, s)}\n\n"
          "The code and the link work once, within 5 minutes.", flush=True)


# ---- the script ---------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(prog="kbox_install.py", description="Deploy or update your own "
                                 "KernelBox on Modal for a KernelScope page, and connect the page to it.")
    ap.add_argument("--page", required=not FILLED_PAGE, default=FILLED_PAGE,
                    help="the page's URL, as its panel shows it")
    ap.add_argument("--bundle", required=not FILLED_BUNDLE, default=FILLED_BUNDLE,
                    help="the KernelBox bundle's URL, as the panel shows it")
    ap.add_argument("--gpu-usd-per-day", type=float, default=FILLED_USD_PER_DAY,
                    help="your KernelBox's GPU spend cap, US dollars per UTC day (default: %(default)s)")
    ap.add_argument("--gpu-usd-ceiling", type=float, default=FILLED_USD_CEILING,
                    help="the highest daily GPU spend cap the page may set later, in US dollars, at least "
                         "--gpu-usd-per-day and at most 100 (default: %(default)s)")
    ap.add_argument("--for", dest="setup_id", default=FILLED_FOR,
                    help="the page's setup this run is for, as the panel's script carries it")
    ap.add_argument("--disconnect-all", action="store_true",
                    help="disconnect every browser connected to your KernelBox, then make a new code")
    ap.add_argument("--after-login", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    # 5, not 5.0, as the deploy's settings record keeps them
    usd, ceiling = (int(v) if float(v).is_integer() else float(v)
                    for v in (args.gpu_usd_per_day, args.gpu_usd_ceiling))
    try:
        s = settings(args.page.strip(), args.bundle.strip(), usd, args.setup_id.strip(), ceiling)
    except CellError as e:
        print(f"[kbox] {e}", file=sys.stderr)
        return 2
    if not logged_in():
        if args.after_login:
            print("[kbox] Modal still has no login after modal setup, so nothing was deployed", file=sys.stderr)
            return 1
        return log_in([a for a in argv if a != "--after-login"])
    try:
        env = pick_environment()
    except CellError as e:
        print(f"[kbox] {e}", file=sys.stderr)
        return 1
    if env:
        os.environ["MODAL_ENVIRONMENT"] = env
    app = modal.App("kbox-page-install",
                    image=modal.Image.debian_slim(python_version=PYTHON).pip_install(*PACKAGES))

    @app.function(timeout=3600, cpu=2, memory=4096, serialized=True)
    def install_here(s: dict, blob=None) -> dict:
        env = os.environ.get("MODAL_ENVIRONMENT", "")      # Modal names the environment this runs in
        if os.environ.get("MODAL_IS_REMOTE") != "1" or not env:
            return {"error": "[kbox] this runs inside Modal, started by kbox_install.py"}
        return install(env, s, blob)

    with modal.enable_output(), app.run():
        result = run_install(lambda blob: install_here.remote(s, blob), s)
    if "error" in result:
        print(result["error"], file=sys.stderr, flush=True)
        return 1
    try:
        keys, dropped = connected_browsers(env or None), False
        if args.disconnect_all and keys:
            disconnect_all(env or None, keys)
            print(f"[kbox] disconnected {len(keys)} browser(s)", flush=True)
            keys, dropped = [], True
        print("\n" + browsers_text(keys, disconnected=dropped), flush=True)
    except Exception as exc:              # noqa: BLE001 - the code below still works
        print(f"[kbox] could not list the connected browsers ({type(exc).__name__}: {exc})", flush=True)
    say_connect(result, s)
    return 0


if __name__ == "__main__":                  # uv run kbox_install.py
    raise SystemExit(main())
