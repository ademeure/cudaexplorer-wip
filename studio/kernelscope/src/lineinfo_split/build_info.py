"""Report the local or hosted build identity."""
from __future__ import annotations

import datetime as _dt
import importlib.util
import os
import re
from pathlib import Path
from typing import Optional

from . import __version__

SCHEMA = "lineinfo-split/build@1"
# the deploy targets the About box names; another value is shown as given
HOSTS = {"local": "Local", "modal": "Modal"}
_SHA = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[A-Za-z0-9._-]{1,32}")
_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_URL = re.compile(r"https://[A-Za-z0-9.-]+(?::\d+)?(?:/[A-Za-z0-9._~-]+)+")
_ODD = re.compile(r"[^A-Za-z0-9._+:~/@-]")      # a server's version words outside these show as "?"
SHORT = 10


def _stamps() -> dict:
    """The deploy's stamps, set or not; literal reads, so core/rsi_core/env.tsv registers each name."""
    raw = {"KSCOPE_RELEASE_SHA": os.environ.get("KSCOPE_RELEASE_SHA"),
           "KSCOPE_RELEASE_NAME": os.environ.get("KSCOPE_RELEASE_NAME"),
           "KSCOPE_BUILT_AT": os.environ.get("KSCOPE_BUILT_AT"),
           "KSCOPE_DEPLOYED_AT": os.environ.get("KSCOPE_DEPLOYED_AT"),
           "KSCOPE_DEPLOY_HOST": os.environ.get("KSCOPE_DEPLOY_HOST"),
           "KSCOPE_REPO_URL": os.environ.get("KSCOPE_REPO_URL")}
    return {k: v.strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}


def _checked(env: dict, name: str, pattern: re.Pattern, problems: list) -> Optional[str]:
    v = env.get(name)
    if v is None:
        return None
    if pattern.fullmatch(v) and (pattern is not _UTC or _real_time(v)):
        return v
    # never echoed: a repo URL can carry a credential
    problems.append(f"{name} is set but malformed, so it is not shown")
    return None


def repo_url() -> Optional[str]:
    """KSCOPE_REPO_URL in the checked form the About box shows (an https URL with no user, password,
    query or fragment), else None. The root hands this form, never the variable, to each person's
    serve (people.public_links), because a person's process does not get the variable."""
    return _checked(_stamps(), "KSCOPE_REPO_URL", _URL, [])


def _real_time(v: str) -> bool:
    """A time of the right shape that is also a real instant (not 2026-02-30 or 99:99)."""
    try:
        _dt.datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def _repo_root() -> Path:
    # <root>/studio/kernelscope/src/lineinfo_split/build_info.py
    return Path(__file__).resolve().parents[4]


def _kerneltools() -> dict:
    """kerneltools' version and whether it is this build's own copy, found without importing it."""
    try:
        spec = importlib.util.find_spec("kerneltools")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return {"found": False}
    out: dict = {"found": True}
    from importlib.metadata import PackageNotFoundError, version   # outside the try: its failure is its own
    try:
        out["version"] = version("rsi-kerneltools")
    except PackageNotFoundError:
        pass            # on PYTHONPATH, not installed: the tree is the version
    here = _repo_root() / "studio" / "kerneltools" / "python"
    origin = Path(spec.origin).resolve()
    out["same_build"] = here.resolve() in origin.parents
    if not out["same_build"]:
        out["path"] = str(origin.parent)
    return out


def _kernelbox() -> dict:
    """The GPU boundary's KernelBox server, as its last probe named itself; never fetched here."""
    try:
        from .kbox_client import _last_server_version
        ver = _last_server_version()
    except Exception:           # a broken client must not break the status op
        ver = None
    if ver is None:
        return {"probed": False}
    if not ver:
        return {"probed": True, "named": False}     # it answered, and gave no build
    ver = ver[:64]              # the server's own words: bounded, so MCP status keeps its budget
    dirty = ver.endswith("-dirty")
    commit = ver[:-len("-dirty")] if dirty else ver
    out: dict = {"probed": True, "version": ver}
    if _SHA.fullmatch(commit):
        out.update(commit=commit, commit_short=commit[:SHORT], dirty=dirty)
    return out


def build_info() -> dict:
    """The ``build`` block of GET /api/status (lineinfo-split/build@1)."""
    problems: list = []
    env = _stamps()
    sha = _checked(env, "KSCOPE_RELEASE_SHA", _SHA, problems)
    name = _checked(env, "KSCOPE_RELEASE_NAME", _NAME, problems)
    built = _checked(env, "KSCOPE_BUILT_AT", _UTC, problems)
    deployed = _checked(env, "KSCOPE_DEPLOYED_AT", _UTC, problems)
    repo = _checked(env, "KSCOPE_REPO_URL", _URL, problems)
    host = _checked(env, "KSCOPE_DEPLOY_HOST", _NAME, problems)
    out: dict = {
        "schema": SCHEMA,
        "stamped": sha is not None,
        "commit": sha,
        "commit_short": sha[:SHORT] if sha else None,
        "commit_url": f"{repo.rstrip('/')}/commit/{sha}" if sha and repo else None,
        "release": name,
        "built_at": built,
        "deployed_at": deployed,
        "host": HOSTS.get(host, host) if host else None,
        "version": __version__,
        "components": {"kerneltools": _kerneltools(), "kernelbox": _kernelbox()},
    }
    if "KSCOPE_RELEASE_SHA" not in env:
        # plain words for the About box's face, naming only what its rows lack (a build time can be stamped alone);
        # the env var a developer sets rides in why_env (its hover)
        out["why"] = ("This build names no commit." if built else
                      "This build is not stamped, so it names no commit or build time.")
        out["why_env"] = "KSCOPE_RELEASE_SHA"
    if problems:
        out["problems"] = problems
    return out


def slim_build(b: dict) -> dict:
    """MCP ``status``'s default (slim) form of the block: what is running (short commit, release,
    host, deploy time) and anything off, small enough that a busy, unhealthy serve's slim status
    keeps its 3 KB budget. ``status {full: true}`` has the whole block."""
    if not isinstance(b, dict):
        return {}
    out: dict = {"stamped": bool(b.get("stamped"))}
    for key, src in (("commit", "commit_short"), ("release", "release"), ("host", "host"),
                     ("deployed_at", "deployed_at")):
        if b.get(src):
            out[key] = b[src]
    if b.get("problems"):
        out["malformed"] = len(b["problems"])       # the full block names each one
    c = b.get("components") or {}
    kt, kb = c.get("kerneltools") or {}, c.get("kernelbox") or {}
    if not kt.get("same_build"):                    # this build's own copy is the norm, so it goes unsaid
        out["kerneltools"] = (kt.get("version") or "found") + ", not this build" if kt.get("found") else "not found"
    if kb.get("probed"):
        out["kernelbox"] = (kb["commit_short"] + ("-dirty" if kb.get("dirty") else "") if kb.get("commit_short")
                            else _short_words(kb.get("version")) or "names no build")
    return out


def _short_words(ver) -> str:
    """A KernelBox server's own version words, at most 32 ASCII bytes: the head and the tail of a
    long one, so a trailing ``-dirty`` survives the cut."""
    ver = _ODD.sub("?", str(ver or ""))
    return ver if len(ver) <= 32 else ver[:20] + "..." + ver[-9:]
