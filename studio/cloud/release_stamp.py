"""The values KernelScope's About box and its status `build` block show for the hosted studio.

There are two stamps, made at two different times, so a pulled image keeps its own build's values:

- The build stamp (`build_stamp`) goes into the studio image's env when `app.py:_image` builds it,
  so it travels with the image to every deploy that pulls it. It names the commit the image's tree
  came from, when that build ran, and the repo's https URL.
- The deploy stamp (`deploy_stamp`) goes into the first function Secret
  (`app.py:DEPLOYMENT_FN_SECRETS`) when `modal deploy` imports app.py on the deploying machine. It
  names when this deploy started and which Modal host it is, and never enters an image.

Git runs only on the machine that builds or deploys, never in a container. Stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

SHA_ENV = "KSCOPE_RELEASE_SHA"
NAME_ENV = "KSCOPE_RELEASE_NAME"
BUILT_AT_ENV = "KSCOPE_BUILT_AT"
REPO_URL_ENV = "KSCOPE_REPO_URL"
DEPLOYED_AT_ENV = "KSCOPE_DEPLOYED_AT"
DEPLOY_HOST_ENV = "KSCOPE_DEPLOY_HOST"
BUILD_NAMES = (SHA_ENV, NAME_ENV, BUILT_AT_ENV, REPO_URL_ENV)
DEPLOY_NAMES = (DEPLOYED_AT_ENV, DEPLOY_HOST_ENV, NAME_ENV)

#: The release runner's own variable; it names the release (e.g. `H`).
RELEASE_NAME_ENV = "RELEASE_NAME"
NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,32}")
HEX40 = re.compile(r"[0-9a-f]{40}")
#: The Modal environment of the Llama studio; every other environment reports `modal`.
LLAMA_ENVIRONMENT = "kg-llama-mk"
#: The installer image's tree has no .git, and this file at its root names the commit it holds.
INSTALLER_MARKER = "INSTALLER.json"
_PATH_RE = re.compile(r"[A-Za-z0-9._~/-]+")
# KernelScope's reader (lineinfo_split/build_info.py `_URL`) shows only a URL of this form; a stamp
# it would reject is no stamp at all, so the writer checks the same rule (stdlib-only: a copy)
_READER_URL = re.compile(r"https://[A-Za-z0-9.-]+(?::\d+)?(?:/[A-Za-z0-9._~-]+)+")


def utc_stamp(t: "float | None" = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def _git(repo, *args) -> "str | None":
    # Without GIT_*: an inherited GIT_DIR would answer for another checkout.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                           timeout=30, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def https_repo_url(remote: str) -> "str | None":
    """The https form of a git remote, without any user name or token in it, or None when the
    remote is not a host-and-path URL (a local path, for example)."""
    remote = (remote or "").strip()
    scp = re.fullmatch(r"[A-Za-z0-9._-]+@([A-Za-z0-9.-]+):(?!/)(.+)", remote)
    if scp:
        host, path = scp.groups()
    else:
        try:
            u = urllib.parse.urlsplit(remote)
            if u.scheme not in ("https", "http", "ssh", "git") or not u.hostname:
                return None
            host, path = u.hostname, u.path
            if u.scheme == "https" and u.port:      # an ssh port is no web port, so it goes
                host = f"{host}:{u.port}"
        except ValueError:                          # a bad port or bracket: no URL, not a crash
            return None
    path = path.strip("/").removesuffix(".git").strip("/")
    if not path or not _PATH_RE.fullmatch(path) or ".." in path.split("/"):
        return None
    url = f"https://{host}/{path}"
    return url if _READER_URL.fullmatch(url) else None


def release_name(environ) -> dict:
    """{KSCOPE_RELEASE_NAME: name} when RELEASE_NAME is set and valid, else {}."""
    name = (environ.get(RELEASE_NAME_ENV) or "").strip()
    return {NAME_ENV: name} if NAME_RE.fullmatch(name) else {}


def name_problem(environ) -> "str | None":
    """Why a set RELEASE_NAME is not used, for the deploy log."""
    name = (environ.get(RELEASE_NAME_ENV) or "").strip()
    if name and not NAME_RE.fullmatch(name):
        return (f"{RELEASE_NAME_ENV}={name!r} is not 1 to 32 of A-Z a-z 0-9 . _ -, "
                f"so {NAME_ENV} is not set")
    return None


def tree_commit(repo) -> "str | None":
    """The commit `repo`'s tree holds: git HEAD when `rsi_core.deploy_guard.tracked_changes` finds
    none (a release record's edit is no change), the installer marker's commit in a tree without
    .git, else None (a dirty tree has no commit)."""
    repo = Path(repo)
    if not (repo / ".git").exists():
        try:
            c = json.loads((repo / INSTALLER_MARKER).read_text()).get("commit")
        except (OSError, ValueError, AttributeError):
            return None
        return c if isinstance(c, str) and HEX40.fullmatch(c) else None
    try:     # the deploy guard's own rule: index-hidden edits count, release records do not
        from rsi_core import deploy_guard
        changes = deploy_guard.tracked_changes(repo)
    except Exception:                       # noqa: BLE001 — no rsi_core, or git refused: no commit
        return None
    head = _git(repo, "rev-parse", "HEAD")
    if changes or head is None or not HEX40.fullmatch(head):
        return None
    return head


def build_stamp(repo, environ=None, now: "float | None" = None) -> dict:
    """The image env of the build stamp. KSCOPE_BUILT_AT is always there; the others only when
    they are known, because a value that might be wrong is worse than none."""
    environ = os.environ if environ is None else environ
    out = {BUILT_AT_ENV: utc_stamp(now)}
    commit = tree_commit(repo)
    if commit:
        out[SHA_ENV] = commit
    url = https_repo_url(_git(repo, "remote", "get-url", "origin") or "")
    if url:
        out[REPO_URL_ENV] = url
    out.update(release_name(environ))
    return out


def deploy_host(modal_environment: "str | None") -> str:
    return LLAMA_ENVIRONMENT if (modal_environment or "").strip() == LLAMA_ENVIRONMENT else "modal"


def deploy_stamp(modal_environment: "str | None", environ=None, now: "float | None" = None) -> dict:
    """The deploy stamp, for the first function Secret. A RELEASE_NAME set at the deploy names
    the release here too, so a deploy can name it even when its image's build did not."""
    environ = os.environ if environ is None else environ
    return {DEPLOYED_AT_ENV: utc_stamp(now), DEPLOY_HOST_ENV: deploy_host(modal_environment),
            **release_name(environ)}


def modal_environment(environ=None) -> "str | None":
    """The deploying shell's Modal environment: `modal deploy -e ENV` puts it in
    MODAL_ENVIRONMENT before it imports the app, and a profile may name it instead."""
    environ = os.environ if environ is None else environ
    if (environ.get("MODAL_ENVIRONMENT") or "").strip():
        return environ["MODAL_ENVIRONMENT"].strip()
    try:
        from modal.config import config
        return (config.get("environment") or "").strip() or None
    except Exception:                       # noqa: BLE001 — no modal, or no profile
        return None
