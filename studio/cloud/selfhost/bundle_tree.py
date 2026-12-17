"""The tree a self-host bundle ships, and the checks on it, shared by build_bundle.py and hotupdate.py.

export_tree takes one commit's tracked files (git archive), studio_filter reads the studio image's own rules for
which of them ship (studio/cloud/app.py _repo_ignore), gather lists what passes, and scan and scan_file refuse a
file that looks like a secret, by its name or its content. Stdlib only.
"""
from __future__ import annotations

import ast
import hashlib
import mmap
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PY_MINOR = "3.12"                               # the Python a self-hosted release runs on
# the scheduler tables, which a release holds in sched/ (the bundle's sched layer), never in repo/ with the tree
SCHEDULER = "scheduler/"

SECRET_RE = re.compile(rb"(?<![A-Za-z0-9+/_-])(sk-kbox-[A-Za-z0-9_-]{20,}|kgs-[A-Za-z0-9_-]{30,}"
                       rb"|sk-(?:ant|proj|svcacct|live)-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{40,}"
                       rb"|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
                       rb"|(?:ak|as)-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}"
                       rb"|hf_[A-Za-z0-9]{30,}|glpat-[A-Za-z0-9_-]{20,}"
                       rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[baprs]-[A-Za-z0-9-]{10,})"
                       rb"(?![A-Za-z0-9+/=])")       # whole tokens: not a run inside base64
SECRET_NAMES = re.compile(r"(^|/)(\.modal\.toml|\.env(\.[^/]*)?|\.envrc|\.netrc|\.npmrc|\.pypirc"
                          r"|\.git-credentials|id_rsa[^/]*|id_ed25519[^/]*|id_ecdsa[^/]*"
                          r"|[^/]*\.(key|p12|pfx)|tokens\.json|actor_tokens\.json|credentials(\.json)?)$")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, **kw) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"[build] failed: {' '.join(map(str, cmd))}\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    return r.stdout


def export_tree(rev: str, dst: Path) -> tuple[str, int]:
    """A clean tree of ``rev`` (git archive: tracked files only), and the commit's sha and time."""
    sha = run(["git", "-C", str(REPO), "rev-parse", "--verify", rev + "^{commit}"]).strip()
    when = int(run(["git", "-C", str(REPO), "show", "-s", "--format=%ct", sha]).strip())
    dst.mkdir(parents=True)
    arc = subprocess.Popen(["git", "-C", str(REPO), "archive", "--format=tar", sha],
                           stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(dst)], stdin=arc.stdout, check=True)
    if arc.wait():
        sys.exit(f"[build] git archive {sha} failed")
    return sha, when


def studio_filter(src: Path):
    """The tree ``src``'s own _repo_ignore (studio/cloud/app.py), read without importing app.py."""
    tree = ast.parse((src / "studio/cloud/app.py").read_text())
    want = {"_sparse_keep", "_KEEP", "_NEVER", "_repo_ignore"}
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in want)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in want for t in n.targets))]
    got = {getattr(n, "name", None) or n.targets[0].id for n in nodes}
    if got != want:
        sys.exit(f"[build] app.py no longer defines {sorted(want - got)}: update bundle_tree.py")
    ns = {"REPO": src, "Path": Path}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "app.py", "exec"), ns)
    return ns["_repo_ignore"]


def gather(src: Path, ignore) -> list:
    """The paths under ``src`` that ``ignore`` keeps, sorted; a symlink to a directory counts as a file."""
    keep = []
    for dirpath, dirnames, filenames in os.walk(src):
        rel_dir = Path(dirpath).relative_to(src)
        dirnames.sort()
        for f in sorted(filenames) + [d for d in dirnames if (Path(dirpath) / d).is_symlink()]:
            rel = rel_dir / f
            if not ignore(rel):
                keep.append(rel.as_posix())
    return sorted(set(keep))


def scan(root: Path) -> list:
    """Files that look like secrets: by name, or by content."""
    return [h for p in sorted(root.rglob("*")) if (h := scan_file(root, p))]


def scan_file(root: Path, p: Path) -> "str | None":
    """Why the file ``p`` under ``root`` looks like a secret, by its name or its content, or None
    (a symlink or a directory is never one)."""
    root, p = Path(root), Path(p)
    if p.is_symlink() or not p.is_file():
        return None
    rel = p.relative_to(root).as_posix()
    if SECRET_NAMES.search(rel):
        return f"{rel}: a secret's file name"
    if not p.stat().st_size:
        return None
    with open(p, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        m = SECRET_RE.search(mm)                   # the whole file, no chunk edges
        return f"{rel}: {bytes(m.group(0)[:12]).decode('latin-1')}…" if m else None


def anonymous(args: list):
    """True when crane does ``args`` without credentials, False when the registry refuses that, None when unknown."""
    with tempfile.TemporaryDirectory(prefix="cudaexplorer-bundle-empty-") as empty:
        try:
            r = subprocess.run(["crane", *args], capture_output=True, text=True, timeout=120,
                               env=dict(os.environ, DOCKER_CONFIG=empty))
        except subprocess.TimeoutExpired:
            return None
    if r.returncode == 0:
        return True
    if re.search(r"UNAUTHORIZED|DENIED|\b40[13]\b|authentication required", r.stderr, re.I):
        return False
    return None
