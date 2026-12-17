"""Build webui/kscope_capture.pyz, the capture tool as one file that a person downloads from the guide
(webui/dsl.html) and runs with their own Python, and write its SHA-256 into the guide.

    python studio/kernelscope/capture/build_pyz.py            # after any change to kscope_capture/
    python studio/kernelscope/capture/build_pyz.py --check    # changes nothing; exits 1 when either is out of date

The file is a zip of the package's modules that git tracks, stored uncompressed with fixed dates and order, so the same
sources always give the same bytes on any machine, and --check compares every byte: an untracked file, a stray entry, a
comment or a changed first line all make it out of date.
"""
from __future__ import annotations

import hashlib
import io
import re
import subprocess
import sys
import zipfile
from pathlib import Path

CAPTURE = Path(__file__).resolve().parent
WEBUI = CAPTURE.parent / "webui"
PYZ = WEBUI / "kscope_capture.pyz"
PAGE = WEBUI / "dsl.html"
#: where the guide prints the file's SHA-256
PAGE_SHA = re.compile(r'(<code id="pyzSha">)([0-9a-f]*)(</code>)')
MAIN = b"import sys\n\nfrom kscope_capture.cli import main\n\nsys.exit(main())\n"


def contents() -> dict[str, bytes]:
    """{name in the zip: bytes}: every module of the package that git tracks, and the zip's own start. A file git does
    not track, such as a scratch module of one's own, never goes in, nor does a link, whose target may be anything."""
    try:
        tracked = subprocess.run(["git", "-C", str(CAPTURE), "ls-files", "-z", "--", "kscope_capture"],
                                 capture_output=True, check=True).stdout.decode().split("\0")
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"cannot list the package's files with git ({e}): build the download in a git checkout") from None
    out = {"__main__.py": MAIN}
    for name in sorted(n for n in tracked if n.endswith(".py")):
        if (CAPTURE / name).is_symlink():
            raise SystemExit(f"{name} is a link: the download holds the package's own files only")
        try:
            out[name] = (CAPTURE / name).read_bytes()
        except FileNotFoundError:
            raise SystemExit(f"git tracks {name}, but this checkout has no such file: build it in a whole checkout") from None
    return out


def build() -> bytes:
    raw = io.BytesIO(b"#!/usr/bin/env python3\n")
    raw.seek(0, io.SEEK_END)
    with zipfile.ZipFile(raw, "a", zipfile.ZIP_STORED) as z:
        for name, data in contents().items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3                      # Unix on every machine, or Windows writes other bytes
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    return raw.getvalue()


def stale() -> list[str]:
    """What is out of date, in words."""
    out = []
    if not PYZ.is_file() or PYZ.read_bytes() != build():
        out.append(f"{PYZ.name} is not the file the package's current files build")
    elif [m[2] for m in PAGE_SHA.finditer(PAGE.read_text(encoding="utf-8"))] != [_sha(PYZ.read_bytes())]:
        out.append(f"{PAGE.name} does not print {PYZ.name}'s SHA-256")
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print(__doc__, file=sys.stderr)
        return 2
    why = stale()
    if argv:
        for line in why:
            print(f"{line}: run studio/kernelscope/capture/build_pyz.py")
        return 1 if why else 0
    if why:
        if not PYZ.is_file() or PYZ.read_bytes() != build():
            PYZ.write_bytes(build())
        page = PAGE.read_text(encoding="utf-8")
        new, n = PAGE_SHA.subn(lambda m: m[1] + _sha(PYZ.read_bytes()) + m[3], page)
        if n != 1:
            print(f"{PAGE} has {n} places for the SHA-256, not one", file=sys.stderr)
            return 1
        PAGE.write_text(new, encoding="utf-8")
    print(f"{PYZ} {PYZ.stat().st_size} bytes, sha256 {_sha(PYZ.read_bytes())}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
