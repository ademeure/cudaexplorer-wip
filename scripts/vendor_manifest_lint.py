#!/usr/bin/env python3
"""Hold each vendored third-party folder to its MANIFEST.json, the record of the upstream release its files came
from: the folder ships exactly the files the manifest lists (no link, nothing unlisted, nothing missing), each with
the SHA-256 the manifest gives. With --tarball, it also checks a downloaded copy of the release: the tarball's
SHA-512, and each listed file's source in it (package/<from>) against the same SHA-256.

    python3 scripts/vendor_manifest_lint.py                    # lint FOLDERS
    python3 scripts/vendor_manifest_lint.py --tarball T.tgz    # and check FOLDERS' one release against T.tgz
    python3 scripts/vendor_manifest_lint.py --selftest         # prove it can FAIL

Exit codes: 0 clean - 1 a finding, or a self-test failure - 2 error.
"""
import argparse
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("studio/kernelscope/webui/vendor/monaco",)
MANIFEST = "MANIFEST.json"


def problems(folder: Path) -> list:
    """What in ``folder`` disagrees with its MANIFEST.json."""
    try:
        listed = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"{folder / MANIFEST} cannot be read: {exc}"]
    out, shipped = [], set()
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.is_symlink():
            out.append(f"{rel}: a link (a vendored folder ships its files themselves)")
        elif p.is_file() and rel != MANIFEST:
            shipped.add(rel)
    out += [f"{rel}: shipped but not in {MANIFEST}" for rel in sorted(shipped - set(listed))]
    out += [f"{rel}: in {MANIFEST} but not shipped" for rel in sorted(set(listed) - shipped)]
    for rel in sorted(shipped & set(listed)):
        got = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
        want = str((listed[rel] or {}).get("sha256"))
        if got != want:
            out.append(f"{rel}: sha256 {got[:16]}..., {MANIFEST} says {want[:16]}...")
    return out


def tarball_problems(folder: Path, tarball: bytes) -> list:
    """What in a downloaded release disagrees with ``folder``'s MANIFEST.json."""
    man = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    out = []
    if hashlib.sha512(tarball).hexdigest() != man.get("tarball_sha512"):
        out.append(f"the tarball's sha512 is not the one {MANIFEST} gives")
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as tf:
        for rel, entry in sorted(man["files"].items()):
            try:
                member = tf.extractfile(f"package/{entry['from']}")
            except KeyError:
                member = None
            if member is None:
                out.append(f"{rel}: the tarball has no package/{entry['from']}")
            elif hashlib.sha256(member.read()).hexdigest() != entry.get("sha256"):
                out.append(f"{rel}: package/{entry['from']} in the tarball is not the file {MANIFEST} lists")
    return out


def _fixture(root: Path) -> "tuple[Path, bytes]":
    """A vendored folder that keeps every rule, and the tarball of its release."""
    files = {"LICENSE": b"MIT\n", "esm/vs/basic-languages/cpp/cpp.js": b"grammar();\n",
             "vs/assets/editor.worker-AAAA.js": b"worker();\n"}
    folder = root / "vendor"
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tf:
        for rel, data in files.items():
            src = rel if rel == "LICENSE" or rel.startswith("esm/") else f"min/{rel}"
            info = tarfile.TarInfo(f"package/{src}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_bytes(data)
    tarball = raw.getvalue()
    manifest = {"package": "demo", "version": "1.0.0", "tarball_sha512": hashlib.sha512(tarball).hexdigest(),
                "files": {rel: {"from": rel if rel == "LICENSE" or rel.startswith("esm/") else f"min/{rel}",
                                "sha256": hashlib.sha256(data).hexdigest()} for rel, data in files.items()}}
    (folder / MANIFEST).write_text(json.dumps(manifest))
    return folder, tarball


def _change(rel: str):
    """A plant that rewrites one vendored file."""
    def plant(folder: Path, tarball: bytes) -> bytes:
        (folder / rel).write_bytes(b"x();\n")
        return tarball
    return plant


def _add_unlisted(folder: Path, tarball: bytes) -> bytes:
    (folder / "vs/extra.js").write_bytes(b"x();\n")
    return tarball


def _remove_licence(folder: Path, tarball: bytes) -> bytes:
    (folder / "LICENSE").unlink()
    return tarball


def _add_link(folder: Path, tarball: bytes) -> bytes:
    (folder / "vs/link.js").symlink_to("assets/editor.worker-AAAA.js")
    return tarball


def _other_tarball(folder: Path, tarball: bytes) -> bytes:
    return tarball + b"\0"


def selftest() -> int:
    """Each plant, made in a fresh copy of the fixture, must draw exactly one finding."""
    plants = [
        ("a changed grammar", _change("esm/vs/basic-languages/cpp/cpp.js"), problems, "sha256"),
        ("a changed worker", _change("vs/assets/editor.worker-AAAA.js"), problems, "sha256"),
        ("an unlisted script", _add_unlisted, problems, "not in"),
        ("a listed file gone", _remove_licence, problems, "not shipped"),
        ("a link", _add_link, problems, "a link"),
        ("another tarball", _other_tarball, None, "sha512"),
    ]
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        folder, tarball = _fixture(Path(tmp) / "clean")
        if problems(folder) or tarball_problems(folder, tarball):
            failures.append(f"the clean fixture draws findings: {problems(folder)} {tarball_problems(folder, tarball)}")
        for n, (name, plant, check, what) in enumerate(plants):
            folder, tarball = _fixture(Path(tmp) / f"plant{n}")
            tarball = plant(folder, tarball)
            found = check(folder) if check else tarball_problems(folder, tarball)
            if len(found) != 1 or what not in found[0]:
                failures.append(f"{name}: want one finding with {what!r}, got {found}")
    for failure in failures:
        print(f"[vendor-manifest selftest] FAIL: {failure}")
    print(f"[vendor-manifest selftest] {len(plants)} plants, 1 control: {'FAIL' if failures else 'ok'}")
    return 1 if failures else 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tarball", type=Path, help="a downloaded copy of the release FOLDERS' one manifest names")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    found = []
    try:
        for rel in FOLDERS:
            found += [f"{rel}/{x}" for x in problems(REPO_ROOT / rel)]
        if a.tarball:
            if len(FOLDERS) != 1:
                raise ValueError("--tarball checks one folder's release; FOLDERS names more")
            found += [f"{FOLDERS[0]}/{x}" for x in tarball_problems(REPO_ROOT / FOLDERS[0], a.tarball.read_bytes())]
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        print(f"[vendor-manifest] error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for f in found:
        print(f"[vendor-manifest] {f}")
    print(f"[vendor-manifest] {len(FOLDERS)} folder(s), {len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
