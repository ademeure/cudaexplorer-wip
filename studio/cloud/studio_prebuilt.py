"""Resolve pinned published studio images and verify their release record.
Require the recorded source tree and image digest; reject untrusted or dirty
inputs."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

FORMAT = "studio-image@1"
RECORD_REL = "studio/cloud/release/studio-image.json"
PACKAGES = ("full", "fast")
def record_rel(package=None) -> str:
    if package is None:
        return RECORD_REL
    if package not in PACKAGES:
        raise PrebuiltError(f"KG_STUDIO_PACKAGE={package!r}: one of {', '.join(PACKAGES)}")
    return f"studio/cloud/release/studio-image.{package}.json"


from rsi_core.release_records import RELEASE_RECORDS, git_tree, tree_digest  # noqa: E402,F401
INSTALLER_MARKER = "INSTALLER.json"
# Each a count of differences, all zero (scripts/publish_images.py verify).
CHECKS = ("listing", "env", "platform", "control")
# The Secret an old record without "secret" pulls with. "secret": null pulls a public image.
DEFAULT_SECRET = "cudaexplorer-registry"
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_REF = re.compile(r"[a-z0-9][a-z0-9.-]*(?::[0-9]+)?(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*)+"
                  r"@sha256:[0-9a-f]{64}")


class PrebuiltError(RuntimeError):
    """The record cannot be used as it stands."""


def check_ref(ref) -> str:
    if not (isinstance(ref, str) and _REF.fullmatch(ref)):
        raise PrebuiltError(f"image {ref!r} is not <registry>/<path>@sha256:<64 hex> "
                            "(a tag can move: pull only by digest)")
    return ref


def parse_record(data) -> dict:
    """The record, checked; every problem named in one PrebuiltError."""
    if not isinstance(data, dict):
        raise PrebuiltError(f"the record is a {type(data).__name__}, not an object")
    probs = []
    if data.get("format") != FORMAT:
        probs.append(f"format is {data.get('format')!r}, not {FORMAT!r}")
    if not (isinstance(data.get("commit"), str) and _HEX40.fullmatch(data["commit"])):
        probs.append(f"commit {data.get('commit')!r} is not a 40-hex git commit")
    if not (isinstance(data.get("tree_sha256"), str) and _HEX64.fullmatch(data["tree_sha256"])):
        probs.append(f"tree_sha256 {data.get('tree_sha256')!r} is not 64 hex: the release's files are not named")
    try:
        check_ref(data.get("image"))
    except PrebuiltError as exc:
        probs.append(str(exc))
    if not (isinstance(data.get("manifest_sha256"), str) and _HEX64.fullmatch(data["manifest_sha256"])):
        probs.append("manifest_sha256 is not 64 hex: no release check passed")
    checks = data.get("checks")
    if not isinstance(checks, dict):
        probs.append("checks is missing: the release's evidence")
    else:
        bad = [f"{c}={checks.get(c)!r}" for c in CHECKS
               if not (type(checks.get(c)) is int and checks[c] == 0)]
        if bad:
            probs.append(f"checks: {', '.join(bad)} (each must have run and found 0)")
    package = data.get("package", "full")
    if package not in PACKAGES:
        probs.append(f"package {package!r} is not one of {', '.join(PACKAGES)}")
    secret = data.get("secret", DEFAULT_SECRET)
    if not (secret is None or (isinstance(secret, str) and secret.strip())):
        probs.append(f"secret {secret!r} is not a Modal Secret name or null (a public image)")
    if data.get("restore") is not True:
        probs.append(f"restore is {data.get('restore')!r}, not true")
    if probs:
        raise PrebuiltError("the studio image record is not usable:\n  " + "\n  ".join(probs))
    out = {k: data[k] for k in ("commit", "tree_sha256", "image", "manifest_sha256", "checks")}
    out.update(package=package, secret=secret, restore=data["restore"])
    return out


def _git(root, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          check=check, timeout=120, env=env)


def tree_problems(root, record, rel: str = RECORD_REL) -> list:
    root = Path(root)
    if (root / ".git").exists():
        try:
            top = _git(root, "rev-parse", "--show-toplevel").stdout.strip()
            dirty = _git(root, "status", "--porcelain", "--untracked-files=all").stdout
            tracked = _git(root, "ls-files", "--error-unmatch", rel, check=False)
            same = tree_digest(git_tree(root)) == record["tree_sha256"]
        except (OSError, subprocess.SubprocessError) as exc:
            return [f"git cannot read the checkout at {root} ({exc})"]
        if Path(top).resolve() != root.resolve():
            return [f"{root} is not its checkout's root ({top})"]
        probs = []
        if dirty.strip():
            lines = dirty.splitlines()
            probs.append(f"the checkout is not clean ({len(lines)} path(s), untracked included: "
                         f"{', '.join(ln[3:] for ln in lines[:3])}{', ...' if len(lines) > 3 else ''})")
        if tracked.returncode != 0:
            probs.append(f"{rel} is not tracked: only the release's committed record is trusted")
        if not same:
            probs.append(f"this tree's files differ from release {record['commit'][:12]} beyond "
                         f"the release records")
        return probs
    marker = root / INSTALLER_MARKER
    if not marker.is_file():
        return [f"{root} has no .git and no {INSTALLER_MARKER}: nothing says this tree is the release's"]
    try:
        info = json.loads(marker.read_text())
    except (OSError, ValueError) as exc:
        return [f"cannot read {marker}: {exc}"]
    if not isinstance(info, dict) or info.get("release_commit") != record["commit"] \
            or info.get("release_tree") != record["tree_sha256"]:
        return [f"{marker} does not name release {record['commit'][:12]} and its tree digest: "
                "only deploy.py's install of a published release, whose files it matched, pulls its image"]
    return []


def load(root, package=None) -> dict:
    rel = record_rel(package)
    if package == "full" and not (Path(root) / rel).exists():
        rel = RECORD_REL                       # the full package's record from before the packages
    package = package or "full"
    try:
        data = json.loads((Path(root) / rel).read_text())
    except (OSError, ValueError) as exc:
        raise PrebuiltError(f"KG_STUDIO_IMAGE=1 deploys the {package} package's release record "
                            f"{rel}, and it cannot be read ({exc}); unset KG_STUDIO_IMAGE to build") from None
    record = parse_record(data)
    if record["package"] != package:
        raise PrebuiltError(f"{rel} records the {record['package']} package's image, and "
                            f"KG_STUDIO_PACKAGE={package}: a release record serves its own package only")
    probs = tree_problems(root, record, rel)
    if probs:
        raise PrebuiltError("the release's studio image cannot be deployed from this tree "
                            "(unset KG_STUDIO_IMAGE to build it):\n  " + "\n  ".join(probs))
    return record
