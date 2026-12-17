"""Third-party notices: every vendored or bundled component in the tree has its license text here.

A new folder under a `vendor/` directory, a new minified bundle or a new H5Web dependency fails
these checks until its notice is added and THIRD_PARTY_NOTICES.md points to it. Only files that Git
tracks are checked, so local build output never fails the suite. A bundle is recognised by a line
longer than 2,000 characters, so a small minified file can still slip through review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def tracked():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs a Git checkout to list the tracked files")
    return [Path(name) for name in out.decode().split("\0") if name]


def local_links(path):
    return [t for t in LINK.findall(path.read_text()) if not re.match(r"[a-z]+:", t)]


def test_notice_links_point_to_files_in_the_tree():
    for path in (NOTICES, ROOT / "README.md"):
        for target in local_links(path):
            assert (path.parent / target).exists(), f"{path.name} links to {target}, which is missing"


@pytest.mark.tree_scan
def test_every_license_text_is_listed_in_the_notices():
    linked = {(ROOT / t).resolve() for t in local_links(NOTICES)}
    for name in tracked():
        if name.parts[0] == "licenses":
            assert (ROOT / name).resolve() in linked, f"THIRD_PARTY_NOTICES.md does not link {name}"


@pytest.mark.tree_scan
def test_vendored_components_carry_their_license_and_a_notice():
    linked = [(ROOT / t).resolve() for t in local_links(NOTICES)]
    components = {}
    for name in tracked():
        if "vendor" in name.parts[:-1]:
            at = name.parts.index("vendor")
            assert at + 2 < len(name.parts), f"{name} is not in a folder of its own with its license"
            components.setdefault(Path(*name.parts[:at + 2]), []).append(name.name)
    assert components, "no vendored component found, so this test no longer checks anything"
    for component, names in components.items():
        assert any(n.startswith(("LICENSE", "COPYING")) for n in names), f"{component} has no LICENSE file"
        where = (ROOT / component).resolve()
        assert any(p == where or where in p.parents for p in linked), \
            f"THIRD_PARTY_NOTICES.md does not mention {component}"


@pytest.mark.tree_scan
def test_minified_bundles_sit_beside_their_notices():
    for name in tracked():
        if name.suffix in (".js", ".mjs", ".css") and "vendor" not in name.parts:
            with open(ROOT / name, "rb") as f:
                if any(len(line) > 2000 for line in f):
                    assert (ROOT / name).with_name("THIRD_PARTY_LICENSES.md").exists(), \
                        f"{name} looks bundled but has no vendor folder or THIRD_PARTY_LICENSES.md beside it"


def test_monaco_ships_its_own_notices_and_the_page_shows_them():
    base = ROOT / "studio/kernelscope/webui/vendor/monaco"
    manifest = json.loads((base / "MANIFEST.json").read_bytes())["files"]
    shipped = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and not p.name.startswith(".")}
    assert shipped == {*manifest, "MANIFEST.json"}
    for name, entry in manifest.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == entry["sha256"], name
    assert {"LICENSE", "ThirdPartyNotices.txt"} <= manifest.keys()
    served = (ROOT / "studio/kernelscope/webui/notices.txt").read_text()
    # Monaco's MIT license, and Node's for the path library its bundle includes (marked has its own section).
    for holder in ("Copyright (c) 2016 - present Microsoft Corporation",
                   "Copyright Joyent, Inc. and other Node contributors."):
        assert re.search(re.escape(holder) + r"\s+Permission is hereby granted, free of charge", served), holder


def test_h5web_notices_cover_every_locked_runtime_package():
    bundle = ROOT / "torchgraph/torch_graph/h5web_bundle"
    lock_bytes = (bundle / "package-lock.json").read_bytes()
    packages = json.loads(lock_bytes)["packages"]
    wanted = {f"{key.rsplit('node_modules/', 1)[-1]}@{entry['version']}"
              for key, entry in packages.items() if key and not entry.get("dev")}
    assert wanted
    for text in (bundle / "h5web.txt", ROOT / "licenses/h5web.txt"):
        body = text.read_text()
        assert hashlib.sha256(lock_bytes).hexdigest() in body.split("\n", 2)[1], f"{text} names another lockfile"
        sections = dict(re.findall(r"^Package (\S+)\n(.*?)(?=^={20,}|\Z)", body, re.M | re.S))
        assert sections.keys() == wanted, text
        for package, license_text in sections.items():
            assert len(license_text.strip()) > 100, f"{text} has no license text for {package}"
