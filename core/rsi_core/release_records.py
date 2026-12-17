"""The install's release records: the files a deploy leaves out when comparing its tree with the
release commit (both image families' records and the installer's digest). Any other file is a
tree change."""
from __future__ import annotations

import hashlib
import os
import subprocess

#: the release packages a record may be suffixed with (KernelBox's ``KBOX_PACKAGE``, the studio's
#: ``KG_STUDIO_PACKAGE``: the same two names)
PACKAGES = ("fast", "full")

#: each family's unsuffixed record, repo-relative
KBOX_RECORD = "studio/kernelbox/release/kbox-images.json"
STUDIO_RECORD = "studio/cloud/release/studio-image.json"


def record_path(unsuffixed: str, package: str = "") -> str:
    """``unsuffixed`` (``<stem>.json``) for no package, else ``<stem>.<package>.json``."""
    if not package:
        return unsuffixed
    if package not in PACKAGES:
        raise ValueError(f"package {package!r}: expected one of {', '.join(PACKAGES)} (or none)")
    return unsuffixed[:-len(".json")] + f".{package}.json"


#: the installer's digest record: a release's second commit on its branch (ops/release/record_installer.py),
#: made after the installer is built from the records commit. A tree at the branch tip is still S's.
INSTALLER_RECORDS = ("ops/release/installer.json", "docs/modal/INSTALL_RUNBOOK.md")

#: every release record of the install, by exact path: the image records, then the installer's
RELEASE_RECORDS = tuple(record_path(r, p) for r in (KBOX_RECORD, STUDIO_RECORD)
                        for p in ("",) + PACKAGES) + INSTALLER_RECORDS


def is_release_record(path: str) -> bool:
    """Is the repo-relative ``path`` one of :data:`RELEASE_RECORDS`?"""
    return path in RELEASE_RECORDS


def exclude_pathspecs() -> tuple:
    """git pathspecs that leave out exactly :data:`RELEASE_RECORDS` (``:(exclude,literal)``)."""
    return tuple(f":(exclude,literal){r}" for r in RELEASE_RECORDS)


#: the two records a published release adds to its tree (scripts/publish_images.py record)
PUBLISHED_RECORDS = (KBOX_RECORD, STUDIO_RECORD)


#: What stays on the user's computer: the guides, the tests and the commands that run there. Nothing an image
#: runs reads them, so the tree digest ignores them and a release's images still fit after one of them changes.
#: deploy.py's KernelBox and studio images leave them out, but the hosted studio image (studio/cloud/_app_image.py)
#: copies the tree through _repo_ignore and carries most of them, where nothing imports or runs them.
#: The test runner (testing/) and units.toml, which only it and the docs tools read, are among them.
LOCAL_FOLDERS = (".github/", "docs/", "tests/", "extra-tests/", "testing/", "uarch-wiki/", "agent-wiki/",
                 "measured/uarch-wiki-raw/", "examples/", "scripts/editor/")
LOCAL_FILES = frozenset({
    ".gitignore", ".gitattributes", "AGENTS.md", "README.md", "CONTRIBUTING.md", "FAQ.md", "SECURITY.md", "units.toml",
    "deploy.py", "local.py", "cx.py", "scripts/check_install.py", "scripts/clients.py", "scripts/dedicated.py",
    "scripts/docs.py", "scripts/contract_smoke.py", "scripts/python_floor.py", "scripts/pin_audit.py",
    "scripts/tree_scan_lint.py",
    "scripts/repin_assembler.py", "scripts/publish_images.py", "scripts/modal_account.py", "scripts/serve.py", "scripts/worker_access.py"})


def stays_local(path: str) -> bool:
    """Is the repo-relative ``path`` one that no image carries?"""
    return path in LOCAL_FILES or path.startswith(LOCAL_FOLDERS)


def tree_digest(entries) -> str:
    """sha256 over the sorted (path, mode, git blob id) of every file an image may carry, which leaves
    out :data:`PUBLISHED_RECORDS` and what :func:`stays_local`.

    ``entries`` maps each tracked path to its ``(mode, blob id)``, as ``git ls-tree -r`` lists them.
    Both records carry this digest, so a clone installs a release's images exactly when its files
    are the release's, whatever its history: a single squashed commit, a shallow clone and a later fix to a guide qualify."""
    rows = sorted((path, mode, oid) for path, (mode, oid) in entries.items()
                  if path not in PUBLISHED_RECORDS and not stays_local(path))
    return hashlib.sha256(b"".join(f"{mode} {oid}\t{path}".encode() + b"\0"
                                   for path, mode, oid in rows)).hexdigest()


def git_tree(root, rev: str = "HEAD") -> dict:
    """``{path: (mode, blob id)}`` of every file committed at ``rev`` in the checkout at ``root``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    out = subprocess.run(["git", "-C", str(root), "ls-tree", "-rz", "--full-tree", rev],
                         capture_output=True, check=True, timeout=120, env=env).stdout
    entries = {}
    for row in out.decode().split("\0"):
        if row:
            meta, path = row.split("\t", 1)
            mode, _kind, oid = meta.split()
            entries[path] = (mode, oid)
    return entries
