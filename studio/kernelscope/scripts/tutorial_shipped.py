#!/usr/bin/env python3
"""Write demos/tutorial/shipped_sources.json: every version of each tutorial's
source, launch plans and build record that was ever committed, as sha256.

An offer replaces a tutorial it installed only when the state holds one of these versions. The
list is generated from git history plus the working tree, never by hand. Run it after
editing a tutorial; make test fails while the list lacks the working tree's versions:

  tutorial_shipped.py            write the list
  tutorial_shipped.py --check    exit 1 when the checked-in list differs

Every commit reachable from HEAD touching a tutorial dir counts; a shallow clone refuses.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from lineinfo_split import tutorial, tutorial_bundle  # noqa: E402


def _git(repo: Path, *args, binary=False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


class _Objects:
    """Every tree and blob through one `git cat-file --batch` process, because a `git` process per
    object made 2,807 of them and took over 120 s on a loaded machine."""

    def __init__(self, repo: Path):
        fmt = _git(repo, "rev-parse", "--show-object-format").strip()
        self.oid_len = {"sha1": 20, "sha256": 32}[fmt]
        self.p = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def get(self, spec: str):
        """(type, bytes) of the object `spec` names, or (None, b"") when there is none."""
        if "\n" in spec:                            # the batch protocol is one request a line
            raise SystemExit(f"tutorial_shipped: a path with a newline cannot be read: {spec!r}")
        self.p.stdin.write(os.fsencode(spec) + b"\n")
        self.p.stdin.flush()
        head = self.p.stdout.readline()
        if not head:
            raise SystemExit(f"tutorial_shipped: git cat-file stopped at {spec}")
        # "<spec> missing" and "<spec> ambiguous" end so whatever spaces the spec holds, and
        # "<oid> submodule" is a gitlink whose commit is not here: no object at that path
        fields = head.split()
        if head.endswith((b" missing\n", b" ambiguous\n")) or fields[1:] == [b"submodule"]:
            return None, b""
        _, kind, size = fields
        data = self.p.stdout.read(int(size))
        self.p.stdout.read(1)                       # the newline after the contents
        return kind.decode(), data

    def files(self, commit: str, rel_dir: str) -> dict:
        """{name: blob id} of the files directly in rel_dir at commit (the ones :func:`_versions`
        reads: <name>.cu, <function>.toml and build.json)."""
        kind, tree = self.get(f"{commit}:{rel_dir}")
        out, i = {}, 0
        while kind == "tree" and i < len(tree):
            sp = tree.index(b" ", i)
            nul = tree.index(b"\0", sp)
            # a name as the working tree reads it (Path.name), never refused for its bytes
            mode, name = tree[i:sp], os.fsdecode(tree[sp + 1:nul])
            oid = tree[nul + 1:nul + 1 + self.oid_len].hex()
            i = nul + 1 + self.oid_len
            if mode not in (b"40000", b"160000"):       # a blob: a file or a symlink, as ls-tree lists
                out[name] = oid
        return out

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def _versions(repo: Path, rel_dir: str, name: str, objects: _Objects, commits: list) -> dict:
    """{source, plans, build} of one tutorial over HEAD's history and the
    working tree. A commit counts when it touched the directory; at each
    one the source, every <function>.toml and the build record (build.json
    or none) are what that commit holds."""
    src, plans, builds = set(), {}, set()
    blobs = {}

    def blob(oid):
        if oid not in blobs:
            kind, data = objects.get(oid)
            if kind != "blob":          # a missing object is never the empty file
                raise SystemExit(f"tutorial_shipped: git has no blob {oid} of {rel_dir}")
            blobs[oid] = data
        return blobs[oid]

    def take(files):
        """files: {name in the directory: bytes getter}"""
        if f"{name}.cu" not in files:
            return                                  # the directory before its source
        src.add(tutorial_bundle.sha256_text(files[f"{name}.cu"]()))
        for f, get in files.items():
            if f.endswith(".toml") and "/" not in f:
                plans.setdefault(f[:-len(".toml")], set()).add(tutorial_bundle.sha256_text(get()))
        raw = json.loads(files["build.json"]()) if "build.json" in files else None
        # what the bake posts as the build record (tutorial_bundle.kernel_build)
        builds.add(tutorial_bundle.build_key({k: v for k, v in raw.items()
                                              if k in tutorial_bundle.BUILD_FIELDS}
                                      if isinstance(raw, dict) else None))

    for commit in commits:
        take({f: (lambda o=oid: blob(o)) for f, oid in objects.files(commit, rel_dir).items()})
    here = repo / rel_dir
    if here.is_dir():
        take({p.name: (lambda p=p: p.read_bytes()) for p in here.iterdir() if p.is_file()})
    return {"source": sorted(src),
            "plans": {fn: sorted(v) for fn, v in sorted(plans.items())},
            "build": sorted(builds)}


def generate(tutorial_dir: Path) -> dict:
    tutorial_dir = tutorial_dir.resolve()
    repo = Path(_git(tutorial_dir, "rev-parse", "--show-toplevel").strip())
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise SystemExit("tutorial_shipped: a shallow clone has no whole history; "
                         "`git fetch --unshallow` first")
    dirs = {d.name: d.resolve().relative_to(repo).as_posix()
            for d in tutorial.installed_kernels(tutorial_dir)}
    # The commits that touched each directory, the walks side by side (0.2 s each, one after
    # another). --full-history: the default walk drops a side branch with no net change to the path.
    walks = {n: subprocess.Popen(["git", "-C", str(repo), "rev-list", "--full-history", "HEAD", "--", rel],
                                 stdout=subprocess.PIPE) for n, rel in dirs.items()}
    commits = {}
    for n, p in walks.items():
        out = p.communicate()[0]
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, p.args)
        commits[n] = out.decode().split()
    kernels = {}
    objects = _Objects(repo)
    try:
        for n, rel in dirs.items():
            kernels[n] = _versions(repo, rel, n, objects, commits[n])
    finally:
        objects.close()
    return {"schema": tutorial_bundle.SHIPPED_SCHEMA,
            "generated_by": "studio/kernelscope/scripts/tutorial_shipped.py (never edit by hand)",
            "kernels": kernels}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="compare with the checked-in list; exit 1 when it differs")
    ap.add_argument("--tutorial-dir", help="default: demos/tutorial")
    a = ap.parse_args(argv)
    tdir = Path(a.tutorial_dir) if a.tutorial_dir else tutorial.default_tutorial_dir()
    out = tdir / tutorial_bundle.SHIPPED_FILE
    text = json.dumps(generate(tdir), indent=1, sort_keys=True) + "\n"
    if a.check:
        old = out.read_text(encoding="utf-8") if out.is_file() else ""
        if old != text:
            print(f"tutorial_shipped: {out} is stale: run "
                  "studio/kernelscope/scripts/tutorial_shipped.py", file=sys.stderr)
            return 1
        print(f"tutorial_shipped: {out} is current")
        return 0
    out.write_text(text, encoding="utf-8")
    print(f"tutorial_shipped: wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
