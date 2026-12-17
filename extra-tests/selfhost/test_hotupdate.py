"""The self-host hot update (studio/cloud/selfhost/hotupdate.py, docs/self-hosting.md): a patch is
built only for a commit on origin and only when no full bundle is needed; applying it makes a new release
of hard links whose sources are exactly the target's, repoints what names the old release, drops stale
bytecode, records what the release is and leaves the old one untouched for a rollback; the serves and
`cudaexplorer status` report the release's true code commit."""
import importlib.util
import json
import marshal
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CLOUD = REPO / "studio/cloud"
SELFHOST = CLOUD / "selfhost"

import hotupdate                                      # noqa: E402
import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402

# the real files each commit's filter, dependency set and native paths are read from
REAL = ("studio/cloud/app.py", "scripts/macos/sparse-serve.txt", "studio/cloud/selfhost/natives.py",
        "scripts/venv_requirements.txt", "studio/cloud/selfhost/installer.py")
CODE = "studio/kernelscope/src/lineinfo_split/fixme.py"
DATA = "studio/kernelscope/webui/fixme.css"
GONE = "studio/kernelscope/src/lineinfo_split/oldmod.py"
TEST = "studio/cloud/tests/test_fixme.py"                 # tests never ship in a release
LAYER_TIME = 1767225600                                   # what a release's extracted files say


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def _commit(repo: Path, files: dict, msg: str, push: bool = True) -> str:
    """``files``: path -> text, None (remove it) or ("link", target) (a symlink)."""
    for rel, text in files.items():
        p = repo / rel
        if text is None:
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            elif p.is_symlink() or p.exists():
                p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_symlink() or p.is_file():
            p.unlink()
        if isinstance(text, tuple):
            p.symlink_to(text[1])
        else:
            p.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", msg)
    if push:
        _git(repo, "push", "-q", "origin", "HEAD:main")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """A repo with the real filter, dependency and natives files, an origin, and a base commit."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    r = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    _git(r, "remote", "add", "origin", str(origin))
    files = {rel: (REPO / rel).read_text() for rel in REAL}
    files.update({CODE: "X = 1\n", DATA: "a {}\n", GONE: "OLD = 1\n", TEST: "def test(): pass\n",
                  "studio/cloud/selfhost/hotupdate.py": "# applier\n"})
    sha = _commit(r, files, "base")
    return SimpleNamespace(path=r, base=sha)


def _release(kg: Path, repo: Path, sha: str, flavor: str = "cpu", name: "str | None" = None) -> Path:
    """A release of ``sha`` as the installer lays one out, just enough of it: repo/ (that commit's
    shipped files), a venv whose python is this one with the release .pth and a script naming the
    release, bin/, the record and the smoke mark. KG_HOME/current names it."""
    rel = kg / "releases" / (name or f"{sha}-{flavor}")
    tree = hotupdate.shipped(repo, sha, hotupdate.ls_tree(repo, sha))
    for p, (mode, _blob, _size) in tree.items():
        d = rel / "repo" / p
        d.parent.mkdir(parents=True, exist_ok=True)
        data = hotupdate.show(repo, sha, p)
        if mode == "120000":
            d.symlink_to(data.decode())
        else:
            d.write_bytes(data)
            d.chmod(0o755 if mode == "100755" else 0o644)
    site = rel / "venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    (rel / "venv/bin").mkdir()
    (rel / "venv/bin/python").symlink_to(sys.executable)
    (rel / "venv/bin/tool").write_text(f"#!{rel}/venv/bin/python\nimport sys\n")
    (rel / "venv/bin/tool").chmod(0o755)
    (rel / "bin").mkdir()
    (rel / "bin/cuda-edit").write_bytes(b"\x7fELF native")
    installer.write_release_pth(rel)
    for d in (rel / "repo",):                    # the tree layer's one time, as an extract leaves it
        for p in [d, *d.rglob("*")]:
            os.utime(p, (LAYER_TIME, LAYER_TIME), follow_symlinks=False)
    subprocess.run([sys.executable, "-m", "compileall", "-q", str(rel / "repo/studio")], check=True)
    (rel / ".complete").write_text(json.dumps({"format": "kernelgod-bundle@1", "commit": sha, "installed": time.time(),
                                               "built": "2026-10-24T10:00:00Z", "arches": ["sm_90a"]}))
    (rel / ".smoked").write_text("{}")
    cur = kg / "current"
    if cur.is_symlink():
        cur.unlink()
    cur.symlink_to(f"releases/{rel.name}")
    return rel


@pytest.fixture
def kg(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=True)
    (tmp_path / "kg").mkdir(exist_ok=True)
    return tmp_path / "kg"


@pytest.fixture(autouse=True)
def bakes(monkeypatch):
    """Every update's fast-load bake (kernelgod.bake_release, which runs installer.bake_fastload: the new release's
    own `cudaexplorer bake-fastload`): noted with the release `current` names meanwhile, and failed unless a test sets
    ``ok``; one that finishes writes an entry into the release's fast-load cache, as a bake does. ``guests`` notes
    whether each was told to make the guests' folder. test_selfhost_fastload_bake.py runs the bake itself."""
    made = SimpleNamespace(calls=[], guests=[], ok=False)

    def bake(rel, env, cpu_only, arch, guests=None):
        made.calls.append((rel.name, arch, os.path.realpath(os.path.join(env["KG_HOME"], "current"))))
        made.guests.append(guests)
        if made.ok:
            (rel / "sched/_fastload").mkdir(parents=True, exist_ok=True)
            (rel / f"sched/_fastload/tables-{arch}-baked.pkl").write_bytes(b"baked")
        return made.ok
    monkeypatch.setattr(installer, "bake_fastload", bake)
    return made


def _patch(repo, target, *bases, tmp: Path) -> hotupdate.Patch:
    out = tmp / f"p-{target[:8]}.tar.gz"
    hotupdate.build(repo.path, target, list(bases), out)
    return hotupdate.Patch(out)


def _args(p, **kw) -> SimpleNamespace:
    a = dict(patch=str(p), repo=None, commit=None, no_fetch=False, no_restart=False, dry_run=False,
             bake_only=False, ready_s=1, no_systemd=True, verify_all=False)
    a.update(kw)
    return SimpleNamespace(**a)


def _copy_with_shutil(monkeypatch) -> None:
    """installer.copy_tree with shutil: its `cp --reflink=auto` is GNU's, and the copy itself is not what these tests
    check."""
    monkeypatch.setattr(installer, "copy_tree", lambda src, dst, exclude=(): shutil.copytree(
        src, dst, symlinks=True, ignore=lambda d, names: [n for n in names if Path(d) == src and n in exclude]))


def _supervised(monkeypatch, *fails, start_code: int = 0) -> "tuple[list, list]":
    """A running background supervisor whose restarts fail with ``fails`` in turn and then come up.
    Returns the (release name, target, full) of each restart, and the CLI each rollback's
    ``cudaexplorer start`` ran, which exits ``start_code``."""
    fails, calls, starts = list(fails), [], []

    def restart(changed, root, target, limit_s, no_systemd, full=False, stopped=False):
        calls.append((root.name, target, full))
        return "a reload", (fails.pop(0) if fails else None)
    monkeypatch.setattr(kernelgod, "restart_supervised", restart)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"pid": 1, "reload": 1, "modules": []})
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: 0)      # a store to snapshot stops the studio first
    _copy_with_shutil(monkeypatch)
    real_run = subprocess.run

    def run(argv, **kw):
        if argv[-2:] == ["start", "--no-systemd"]:
            starts.append(argv[1])
            return SimpleNamespace(returncode=start_code)
        return real_run(argv, **kw)
    monkeypatch.setattr(kernelgod.subprocess, "run", run)
    return calls, starts


# --- what refuses a hot update ---------------------------------------------------------------

@pytest.mark.parametrize("path, text, why", [
    ("cudaparsers/src/lib.rs", "// a change\n", "native sources"),
    ("core/native/nvdisasm_forkserver/nvfs.c", "/* a change */\n", "native sources"),
    ("studio/gateway/kg-edge/src/main.rs", "// a change\n", "native sources"),
    ("studio/kernelbox/tools/kbox_protocol.h", "#define V 2\n", "native sources"),
    ("studio/cloud/selfhost/natives.py", None, "the natives' recipe"),
    ("scripts/venv_requirements.txt", "requests==2.0.0\n", "the Python dependencies"),
    ("studio/kerneltools/python/kerneltools/cuda_toolchain.py", "PIN = 1\n", "the CUDA toolkit pins"),
    ("scheduler/tables_v10.json", "{}\n", "the scheduler tables"),
    ("sass-isa/tools/stall/bundle_pins.json", "{}\n", "the scheduler tables' pins"),
    ("studio/kernelbox/python/kernelbox/_torch_stubs.py", "#\n", "the torch stubs"),
])
def test_a_change_only_a_full_bundle_carries_is_refused_by_name(repo, tmp_path, path, text, why):
    if path == "studio/cloud/selfhost/natives.py":
        text = (repo.path / path).read_text() + "\n# a recipe change\n"
    elif path == "scripts/venv_requirements.txt":
        text = (repo.path / path).read_text() + text
    t = _commit(repo.path, {path: text, CODE: "X = 2\n"}, "needs a bundle")
    with pytest.raises(hotupdate.Refused, match="needs a full bundle") as e:
        hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    assert f"{path}: {why}" in str(e.value)
    assert not (tmp_path / "p.tar.gz").exists()


def test_a_recipe_change_ships_under_a_reviewed_entry_for_exactly_that_change_and_nothing_else_does(repo, tmp_path):
    # an install-only line in build_release once left a box waiting on a full bundle it could not build
    inst = "studio/cloud/selfhost/installer.py"
    text = (repo.path / inst).read_text()
    assert "GXX_MAX = 16" in text
    changed = _commit(repo.path, {inst: text.replace("GXX_MAX = 16", "GXX_MAX = 17", 1), CODE: "X = 2\n"}, "recipe")
    with pytest.raises(hotupdate.Refused, match=r"the release recipe \(GXX_MAX\)"):
        hotupdate.build(repo.path, changed, [repo.base], tmp_path / "p.tar.gz")
    entry = {"accepted": [{"from": repo.base, "to": changed, "why": "install-only", "reviewed": "a test"}]}
    t = _commit(repo.path, {hotupdate.ACCEPTED: json.dumps(entry)}, "the reviewed acceptance")
    man = hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    assert len(man["accepted"]) == 1 and "(GXX_MAX)" in man["accepted"][0] and hotupdate.ACCEPTED in man["accepted"][0]
    assert hotupdate.main(["needs", "--to", t, "--base", repo.base, "--repo", str(repo.path)]) == 0
    # a later change to the recipe is not the one reviewed, and any other reason refuses beside an accepted one
    later = _commit(repo.path, {inst: text.replace("GXX_MAX = 16", "GXX_MAX = 18", 1)}, "another recipe change")
    with pytest.raises(hotupdate.Refused, match=r"the release recipe \(GXX_MAX\)"):
        hotupdate.build(repo.path, later, [repo.base], tmp_path / "p.tar.gz")
    # entries chain, so a bundle commit from before the first change reaches the second's recipe
    one, two = entry["accepted"][0], {**entry["accepted"][0], "from": changed, "to": later}
    t2 = _commit(repo.path, {hotupdate.ACCEPTED: json.dumps({"accepted": [one, two]})}, "a second acceptance")
    man = hotupdate.build(repo.path, t2, [repo.base, changed], tmp_path / "p.tar.gz")
    assert f"{changed[:10]}..{later[:10]}" in man["accepted"][0] and f"{repo.base[:10]}.." in man["accepted"][0]
    t3 = _commit(repo.path, {hotupdate.ACCEPTED: json.dumps({"accepted": [two]})}, "the second alone")
    with pytest.raises(hotupdate.Refused, match=r"the release recipe \(GXX_MAX\)"):
        hotupdate.build(repo.path, t3, [repo.base, changed], tmp_path / "p.tar.gz")
    # nor one beside it outside a definition, and an entry with a moving end or no reviewer covers nothing
    beside = text.replace("GXX_MAX = 16", "GXX_MAX = 17", 1) + "\nSOURCE_DIRS += ('lab',)\n"
    aug = _commit(repo.path, {inst: beside, hotupdate.ACCEPTED: json.dumps(entry)}, "a change beside the reviewed one")
    with pytest.raises(hotupdate.Refused, match=r"the release recipe \(SOURCE_DIRS\)"):
        hotupdate.build(repo.path, aug, [repo.base], tmp_path / "p.tar.gz")
    moving = {"accepted": [{**one, "to": "HEAD"}, {**one, "to": later, "reviewed": ""}]}
    head = _commit(repo.path, {inst: text.replace("GXX_MAX = 16", "GXX_MAX = 18", 1),
                               hotupdate.ACCEPTED: json.dumps(moving)}, "an entry that names HEAD")
    with pytest.raises(hotupdate.Refused, match=r"the release recipe \(GXX_MAX\)"):
        hotupdate.build(repo.path, head, [repo.base], tmp_path / "p.tar.gz")
    _commit(repo.path, {hotupdate.ACCEPTED: json.dumps(entry)}, "the reviewed acceptance again")
    native = _commit(repo.path, {inst: text.replace("GXX_MAX = 16", "GXX_MAX = 17", 1),
                                 "cudaparsers/src/lib.rs": "// a change\n"}, "native")
    with pytest.raises(hotupdate.Refused, match="native sources") as e:
        hotupdate.build(repo.path, native, [repo.base], tmp_path / "p.tar.gz")
    assert "release recipe" not in str(e.value)
    # a row cannot accept its own change: merged with --no-ff, its commits are off main's first-parent line
    _git(repo.path, "checkout", "-q", "-b", "row")
    own = _commit(repo.path, {inst: text.replace("GXX_MAX = 16", "GXX_MAX = 19", 1)}, "a row's recipe", push=False)
    mine = {"accepted": [one, {**one, "from": native, "to": own}]}
    row = _commit(repo.path, {hotupdate.ACCEPTED: json.dumps(mine)}, "and its own entry", push=False)
    _git(repo.path, "checkout", "-q", "main")
    _git(repo.path, "merge", "--no-ff", "-q", "-m", "land the row", row)
    landed = _git(repo.path, "rev-parse", "HEAD")
    needs = ["needs", "--base", native, "--repo", str(repo.path), "--to"]
    assert hotupdate.main([*needs, row]) == 0 and hotupdate.main([*needs, landed]) == 3


def test_a_guide_beside_native_sources_ships_as_a_hot_update(repo, tmp_path):
    # a docs-only change to cudaparsers/AGENTS.md once stopped hot releases for a full bundle
    t = _commit(repo.path, {"cudaparsers/AGENTS.md": "# a shorter guide\n"}, "guide")
    man = hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    assert "cudaparsers/AGENTS.md" in man["carry"] and man["target"] == t


def test_an_assembler_source_edit_alone_ships_hot(repo, tmp_path):
    t = _commit(repo.path, {"sass-isa/regen-rs/crates/core/src/lib.rs": "// engine\n",
                            "sass-isa/regen-rs/crates/bin/src/main.rs": "// engine\n", CODE: "X = 2\n"}, "engine")
    assert hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")["target"] == t


def test_a_folder_beside_native_sources_is_not_one_of_them(repo, tmp_path):
    # the native source folder "cudaparsers" also matched cudaparsers-c/, so a change there asked for a full
    # bundle, which a box could not build
    assert hotupdate._under("cudaparsers", "cudaparsers") and hotupdate._under("cudaparsers/src/lib.rs", "cudaparsers")
    assert not hotupdate._under("cudaparsers-c/src/lib.rs", "cudaparsers")
    t = _commit(repo.path, {"cudaparsers-c/src/lib.rs": "// a folder beside it\n", CODE: "X = 2\n"}, "sibling")
    man = hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    assert man["target"] == t


def test_a_comment_in_the_requirements_is_not_a_dependency_change(repo, tmp_path):
    req = "scripts/venv_requirements.txt"
    t = _commit(repo.path, {req: (repo.path / req).read_text() + "# a note\n"}, "comment")
    man = hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    assert man["carry"] == [req] and man["target"] == t     # it ships, as the new text


def test_a_commit_on_no_origin_branch_is_refused(repo, tmp_path):
    t = _commit(repo.path, {CODE: "X = 2\n"}, "local only", push=False)
    with pytest.raises(hotupdate.Refused, match="on no origin branch: push it first"):
        hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    _git(repo.path, "push", "-q", "origin", "HEAD:refs/heads/lane")      # a lane branch is enough
    man = hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    assert man["branches"] == ["origin/lane"] and man["on_main"] is False


def test_a_commit_that_tracks_the_preview_s_list_of_page_files_is_refused(repo, tmp_path):
    # each bundle writes the list of its commit's page files into its release, and a hot release keeps it, but a
    # commit that added a file or a link at its path had the patch carry it, so the commit chose the release's list
    import preview_build
    for listed in ('{"schema": "kernelgod-preview-pages@1", "files": {}}\n', ("link", "/srv/elsewhere.json")):
        t = _commit(repo.path, {preview_build.PAGE_LIST: listed, CODE: "X = 2\n"}, "a list of its own")
        with pytest.raises(hotupdate.Refused) as e:
            hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
        assert str(e.value).endswith(
            f"{t[:10]} tracks studio/cloud/preview_pages.json, where each bundle writes the list of its commit's page "
            f"files (build_bundle.py stage_page_list), so a patch would put the commit's own file in place of the "
            f"bundle's list: remove it from the commit")
        assert not (tmp_path / "p.tar.gz").exists()
    t = _commit(repo.path, {preview_build.PAGE_LIST: None}, "no list")
    assert hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")["carry"] == [CODE]


# --- applying one --------------------------------------------------------------------------------

def test_an_update_applies_to_a_release_that_holds_the_scheduler_tables_in_sched_not_in_repo(repo, kg, tmp_path):
    """A bundle puts scheduler/ in the release's sched/, never in repo/, so the patch neither ships nor checks it
    there, and an update of a commit that has the tables applies (it was refused: \"matches neither\")."""
    base = _commit(repo.path, {"scheduler/SLIM.json": "{}\n"}, "tables")
    _release(kg, repo.path, base)
    assert not (kg / "current/repo/scheduler").exists()
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    patch = _patch(repo, t, base, tmp=tmp_path)
    assert not any(p.startswith("scheduler/") for p in patch.man["shipped"])
    new = kg / "releases" / hotupdate.prepare(kg, patch)["to"]
    assert (new / "repo" / CODE).read_text() == "X = 2\n"


@pytest.mark.tree_scan
def test_an_update_builds_a_linked_release_of_exactly_the_targets_sources(repo, kg, tmp_path):
    old = _release(kg, repo.path, repo.base)
    member = Path("corpus/sm_90a/search.v3")
    (old / member).parent.mkdir(parents=True)
    (old / member).write_bytes(b"pack")
    (old / ".complete").write_text(json.dumps({**hotupdate.record(old), "corpus_arches": ["sm_90a"]}))
    t = _commit(repo.path, {CODE: "X = 2\n", DATA: "b {}\n", GONE: None, TEST: "changed\n",
                            "studio/kernelscope/src/lineinfo_split/newmod.py": "NEW = 1\n"}, "fix")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    assert sorted(patch.files) == sorted([CODE, DATA, "studio/kernelscope/src/lineinfo_split/newmod.py"])
    assert patch.man["deleted"] == [GONE]
    res = hotupdate.prepare(kg, patch)
    new = kg / "releases" / res["to"]
    # a name every installer takes, led by the code commit, and never the bundle's of that commit
    assert installer.RELEASE_RE.fullmatch(new.name) and new.name.startswith(t[:12])
    assert new.name != f"{t}-cpu" and new.name == hotupdate.hot_name(repo.base, t, "cpu")
    assert (new / "repo" / CODE).read_text() == "X = 2\n" and not (new / "repo" / GONE).exists()
    assert (old / "repo" / CODE).read_text() == "X = 1\n" and (old / "repo" / GONE).is_file()
    assert sorted(res["changed"]) == sorted([CODE, DATA, GONE, "studio/kernelscope/src/lineinfo_split/newmod.py"])
    # what did not change is the same file, linked; what changed is a new one
    same = "studio/cloud/app.py"
    assert os.stat(new / "repo" / same).st_ino == os.stat(old / "repo" / same).st_ino
    assert os.stat(new / "bin/cuda-edit").st_ino == os.stat(old / "bin/cuda-edit").st_ino
    assert (new / member).samefile(old / member)
    assert hotupdate.record(new)["corpus_arches"] == ["sm_90a"]
    assert os.stat(new / "repo" / CODE).st_ino != os.stat(old / "repo" / CODE).st_ino
    assert not (new / "repo" / TEST).exists()                 # tests never ship
    # an isolated python of the new release imports the new release's sources (the .pth)
    pth = (new / "venv/lib/python3.12/site-packages/kernelgod-release.pth").read_text()
    assert str(new.resolve() / "repo") in pth and str(old.resolve()) not in pth
    assert str(old.resolve()) in (old / "venv/lib/python3.12/site-packages/kernelgod-release.pth").read_text()
    assert (new / "venv/bin/tool").read_text().startswith(f"#!{new}/venv/bin/python")
    assert (old / "venv/bin/tool").read_text().startswith(f"#!{old}/venv/bin/python")
    # no stale bytecode: the changed module's pyc is its new source's, the removed module's is gone
    cache = new / "repo/studio/kernelscope/src/lineinfo_split/__pycache__"
    pyc = sorted(cache.glob("fixme.*.pyc"))
    assert len(pyc) == 1 and os.stat(pyc[0]).st_ino != os.stat(next(
        (old / "repo/studio/kernelscope/src/lineinfo_split/__pycache__").glob("fixme.*.pyc"))).st_ino
    assert not list(cache.glob("oldmod.*.pyc"))
    assert list((old / "repo/studio/kernelscope/src/lineinfo_split/__pycache__").glob("oldmod.*.pyc"))
    # the record says what the release is, and which commit each changed file came from
    who = hotupdate.identity(new)
    assert who == {"release": new.name, "kind": "hot", "code_commit": t, "bundle_commit": repo.base,
                   "problems": [], "on_main": True, "hot_files": 3, "updated_at": who["updated_at"]}
    hot = hotupdate.record(new)["hot"]
    assert hot["files"] == {CODE: t, DATA: t, "studio/kernelscope/src/lineinfo_split/newmod.py": t}
    assert not (new / ".smoked").exists()                     # it has not passed a smoke
    # a later bundle of the target commit never takes the hot release for its own
    assert installer.foreign_release(new, t) and not installer.foreign_release(old, repo.base)
    # nothing switched yet
    assert (kg / "current").resolve() == old.resolve()


@pytest.mark.parametrize("symlink", [False, True])
def test_link_tree_leaves_the_inline_sass_reference_behind(tmp_path, symlink):
    old, new = tmp_path / "old", tmp_path / "new"
    folder = Path("repo") / Path(CODE).parent / "inline_sass"
    (old / folder).mkdir(parents=True)
    other = folder.parent / "reference.json"
    (old / other).write_bytes(b"unrelated")
    ref = folder / "reference.json"
    if symlink:
        (old / ref).symlink_to("../reference.json")
    else:
        (old / ref).write_bytes(b"previous")

    assert hotupdate.link_tree(old, new) == 1
    assert not os.path.lexists(new / ref)
    assert (old / ref).exists()
    assert (new / other).samefile(old / other)


def test_a_hot_update_rebuilds_the_reference_before_the_release_is_kept(repo, kg, tmp_path, monkeypatch):
    """A second prepare keeps the first build. The release still serving retains its own copy."""
    old = _release(kg, repo.path, repo.base)
    _runs_this_checkout(old)
    monkeypatch.setattr(installer, "build_release_pch", lambda *args: "no header precompile")
    folder = Path(CODE).parent / "inline_sass"
    (old / "repo" / folder).mkdir()
    ref = folder / "reference.json"
    (old / "repo" / ref).write_bytes(b"previous")
    builder = """import json
import os
from pathlib import Path
here = Path(__file__).parent
assert here.is_relative_to(Path(os.environ["KG_REPO"]))
source = (here.parent / "fixme.py").read_text()
path = here / "reference.json"
with path.open("x") as out:
    json.dump({"entries": [source]}, out)
path.chmod(0o444)
"""
    t = _commit(repo.path, {CODE: "X = 2\n", str(folder / "reference_file.py"): builder}, "new reference")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    res = hotupdate.prepare(kg, patch)
    new = kg / "releases" / res["to"]
    assert json.loads((new / "repo" / ref).read_bytes()) == {"entries": ["X = 2\n"]}
    assert (old / "repo" / ref).read_bytes() == b"previous"
    assert hotupdate.prepare(kg, patch)["kept"]


def test_retry_repairs_the_current_reference(repo, kg, tmp_path, monkeypatch):
    old = _release(kg, repo.path, repo.base)
    _runs_this_checkout(old)
    folder = Path(CODE).parent / "inline_sass"
    builder = """from pathlib import Path
path = Path(__file__).with_name("reference.json")
tmp = path.with_suffix(".tmp")
tmp.write_bytes(b'{"entries":[]}')
tmp.chmod(0o444)
tmp.replace(path)
"""
    t = _commit(repo.path, {str(folder / "reference_file.py"): builder}, "add reference builder")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    with monkeypatch.context() as older:
        older.setattr(installer, "build_sass_reference", lambda *args: None)
        new = kg / "releases" / hotupdate.prepare(kg, patch)["to"]
    installer.switch_current(kg, new)
    path = new / "repo" / folder / "reference.json"
    assert not path.exists()
    assert hotupdate.prepare(kg, patch, verify_all=True)["noop"]
    assert path.read_bytes() == b'{"entries":[]}'
    path.chmod(0o666)
    assert hotupdate.prepare(kg, patch)["noop"]
    assert path.stat().st_mode & 0o777 == 0o444
    with path.open("rb") as valid:
        assert hotupdate.prepare(kg, patch)["noop"]
        assert os.path.samestat(os.fstat(valid.fileno()), path.stat())


def _linked_release(repo, kg, tmp_path) -> "tuple[Path, Path]":
    """A current release compiled as the install does, at levels 0 and 1, and the hot release prepare links from it."""
    old = _release(kg, repo.path, repo.base)
    subprocess.run([sys.executable, "-m", "compileall", "-q", "-o", "1", str(old / "repo/studio")], check=True)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    res = hotupdate.prepare(kg, _patch(repo, t, repo.base, tmp=tmp_path))
    return old, kg / "releases" / res["to"]


@pytest.mark.linux
@pytest.mark.tree_scan
def test_rewritten_bytecode_is_never_judged_by_compiling_its_source_and_the_linked_release_keeps_its_own(
        repo, kg, tmp_path):
    old, new = _linked_release(repo, kg, tmp_path)
    before = {p: (p.stat().st_ino, p.read_bytes()) for p in (old / "repo").rglob("__pycache__/*.pyc")}
    assert any(".opt-1." in p.name for p in before) and len(before) > 6

    def judged(pyc: Path) -> bool:
        """Whether rsi_core.identity would judge this bytecode by compiling its source (CACHE_IDENTITY.md):
        timestamp bytecode passes unread only when it was written at or after the source's last ctime."""
        src = pyc.parent.parent / (pyc.name.split(".")[0] + ".py")
        s, data = os.stat(src), pyc.read_bytes()
        # timestamp bytecode of this very source at its level, as an import writes: Python runs it without a compile
        assert data[:4] == importlib.util.MAGIC_NUMBER and int.from_bytes(data[4:8], "little") == 0
        assert (int.from_bytes(data[8:12], "little"), int.from_bytes(data[12:16], "little")) == \
            ((s.st_mtime_ns // 1_000_000_000) & 0xFFFFFFFF, s.st_size & 0xFFFFFFFF)
        level = 1 if ".opt-1." in pyc.name else 0
        assert marshal.loads(data[16:]) == compile(src.read_bytes(), str(src), "exec", dont_inherit=True,
                                                   optimize=level)
        return os.stat(pyc).st_mtime_ns < s.st_ctime_ns

    # the changed module has only the level the patch's own compile wrote (drop_pyc took both of the linked ones)
    linked = [p for p in (new / "repo/studio").rglob("__pycache__/*.pyc") if not p.name.startswith("fixme.")]
    # the control: the links moved each source's ctime past the bytecode the install wrote, so each is compared
    assert len(linked) == len(before) - 2 and all(judged(p) for p in linked)
    assert hotupdate.recompile(new).startswith("rewritten in ")
    pycs = list((new / "repo/studio").rglob("__pycache__/*.pyc"))
    assert len(pycs) == len(before) and not any(judged(p) for p in pycs)
    assert {p: (p.stat().st_ino, p.read_bytes()) for p in before} == before    # the current release's own


@pytest.mark.linux
def test_a_bytecode_rewrite_that_runs_out_of_time_stops_and_says_so(repo, kg, tmp_path, monkeypatch):
    _old, new = _linked_release(repo, kg, tmp_path)
    monkeypatch.setattr(hotupdate, "RECOMPILE_S", 0.001)
    killed, killpg = [], os.killpg
    monkeypatch.setattr(hotupdate.os, "killpg", lambda pgid, sig: killed.append(pgid) or killpg(pgid, sig))
    t0 = time.monotonic()
    assert hotupdate.recompile(new) == "not all rewritten: stopped after 0.001 s"
    assert time.monotonic() - t0 < 11
    # the compile's whole group is gone, its workers with it, so nothing writes into the release afterwards
    assert len(killed) == 1
    end = time.monotonic() + 5            # a killed worker is a zombie until init reaps it
    with pytest.raises(ProcessLookupError):
        while time.monotonic() < end:
            killpg(killed[0], 0)
            time.sleep(0.05)


@pytest.mark.linux
def test_a_bytecode_rewrite_whose_kill_is_refused_is_still_only_a_note(repo, kg, tmp_path, monkeypatch):
    _old, new = _linked_release(repo, kg, tmp_path)
    monkeypatch.setattr(hotupdate, "RECOMPILE_S", 0.001)
    refused, killpg = [], os.killpg

    def refuse(pgid, sig):
        refused.append(pgid)
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(hotupdate.os, "killpg", refuse)
    try:
        assert hotupdate.recompile(new) == "not all rewritten: stopped after 0.001 s"
    finally:
        for pgid in refused:                # the group the refused kill left running
            try:
                killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    assert len(refused) == 1


def test_a_bytecode_rewrite_runs_idle_on_four_workers_at_each_level_and_one_that_cannot_start_is_a_note(
        repo, kg, tmp_path, monkeypatch):
    _old, new = _linked_release(repo, kg, tmp_path)
    argv = []

    def popen(cmd, **kw):
        argv.extend(cmd)
        raise OSError("no such interpreter")
    monkeypatch.setattr(hotupdate.subprocess, "Popen", popen)
    monkeypatch.setattr(hotupdate.shutil, "which", lambda name: f"/usr/bin/{name}")     # a host without ionice too
    assert hotupdate.recompile(new) == "not rewritten (no such interpreter)"
    at = argv.index("compileall")
    assert argv[:7] == ["nice", "-n", "19", "ionice", "-c", "3", "-t"]
    assert argv[7:10] == [str(new / "venv/bin/python"), "-I", "-m"]
    assert argv[at + 1:at + 11] == ["-q", "-f", "-j", "4", "--invalidation-mode", "timestamp", "-o", "0", "-o", "1"]


def test_the_rewrite_compiles_the_directories_the_install_compiles():
    """RECOMPILED_DIRS is a copy, because build_release's text is the release recipe (RECIPE): the two must not drift."""
    import ast
    import inspect
    calls = [n for n in ast.walk(ast.parse(inspect.getsource(installer.build_release)))
             if isinstance(n, ast.Tuple) and all(isinstance(e, ast.Constant) for e in n.elts)
             and "studio" in [e.value for e in n.elts]]
    assert [tuple(e.value for e in n.elts) for n in calls] == [hotupdate.RECOMPILED_DIRS]


def test_a_bytecode_rewrite_never_writes_through_a_linked_cache_or_runs_without_idle_priority(
        repo, kg, tmp_path, monkeypatch):
    old, new = _linked_release(repo, kg, tmp_path)
    cache = new / "repo/studio/kernelscope/src/lineinfo_split/__pycache__"
    shutil.rmtree(cache)
    cache.symlink_to(old / "repo/studio/kernelscope/src/lineinfo_split/__pycache__")
    kept = {p: p.stat().st_ino for p in cache.resolve().iterdir()}
    assert hotupdate.recompile(new) == ("not rewritten: repo/studio/kernelscope/src/lineinfo_split/__pycache__ is "
                                        "a symlink, so its bytecode would be written elsewhere")
    assert {p: p.stat().st_ino for p in cache.resolve().iterdir()} == kept
    cache.unlink()
    monkeypatch.setattr(hotupdate.shutil, "which", lambda name: None if name == "ionice" else f"/usr/bin/{name}")
    assert hotupdate.recompile(new) == "not rewritten: no nice or ionice to run it at idle priority"


def test_a_second_update_chains_and_keeps_each_files_commit(repo, kg, tmp_path):
    _release(kg, repo.path, repo.base)
    t1 = _commit(repo.path, {CODE: "X = 2\n"}, "fix 1")
    installer.switch_current(kg, kg / "releases" / hotupdate.prepare(kg, _patch(repo, t1, repo.base, tmp=tmp_path))["to"])
    t2 = _commit(repo.path, {DATA: "c {}\n"}, "fix 2")
    with pytest.raises(hotupdate.Refused, match=f"build it with --base {t1}"):
        hotupdate.prepare(kg, _patch(repo, t2, t2, tmp=tmp_path))      # a base this release is not
    res = hotupdate.prepare(kg, _patch(repo, t2, t1, tmp=tmp_path))
    new = kg / "releases" / res["to"]
    assert hotupdate.record(new)["hot"]["files"] == {CODE: t1, DATA: t2}
    assert hotupdate.identity(new)["bundle_commit"] == repo.base           # natives and venv: still the bundle's
    assert [u["to"] for u in hotupdate.record(new)["hot"]["updates"]] == [t1, t2]


def test_a_file_edited_by_hand_that_the_patch_does_not_carry_refuses(repo, kg, tmp_path):
    """A release that says what it is has its unchanged files checked by a stat (size, kind, and no
    write since its install), and by content with --verify-all; one patched by hand always by content."""
    old = _release(kg, repo.path, repo.base)
    (old / "repo/studio/cloud/app.py").write_text("# edited on the box\n")
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    with pytest.raises(hotupdate.Refused, match="studio/cloud/app.py in this release was written after the release"):
        hotupdate.prepare(kg, patch)
    (old / "repo/studio/cloud/app.py").write_bytes(hotupdate.show(repo.path, repo.base, "studio/cloud/app.py"))
    css = old / "repo" / DATA
    css.write_text("z {}\n")                                  # the same size as "a {}\n"
    with pytest.raises(hotupdate.Refused, match=f"{DATA} in this release was written after the release"):
        hotupdate.prepare(kg, patch)                           # written since the install: read
    os.utime(css, (LAYER_TIME, LAYER_TIME))
    hotupdate.prepare(kg, patch)                               # with its old time put back, a stat cannot see it
    with pytest.raises(hotupdate.Refused, match=f"{DATA} in this release matches neither"):
        hotupdate.prepare(kg, patch, verify_all=True)
    (old / installer.HAND_MARK).write_text("by hand\n")
    with pytest.raises(hotupdate.Refused, match="patched by hand"):
        hotupdate.prepare(kg, patch)                           # needs both bases, then checks all


def test_a_release_patched_by_hand_updates_from_its_bundle_and_its_fix(repo, kg, tmp_path):
    """A release patched by hand: a bundle's copy with one fix copied in and a mark beside
    it. Its sources are no one commit's, so it claims none; a patch built from both its bundle and
    the fix brings it to exactly the target."""
    fix = _commit(repo.path, {CODE: "X = 2\n", DATA: "fix {}\n"}, "the fix")
    hand = _release(kg, repo.path, repo.base, name=f"{fix}-cpu")
    (hand / "repo" / CODE).write_text("X = 2\n")               # only one of the fix's two files
    (hand / installer.HAND_MARK).write_text("hand hot fix\n")
    assert hotupdate.identity(hand)["kind"] == "hand-patched" and hotupdate.identity(hand)["code_commit"] is None
    assert "KSCOPE_RELEASE_SHA" not in kernelgod.release_stamps(kg / "current")
    t = _commit(repo.path, {"studio/kernelscope/src/lineinfo_split/more.py": "M = 1\n"}, "after")
    with pytest.raises(hotupdate.Refused, match=f"--base {repo.base} and --base of the fix"):
        hotupdate.prepare(kg, _patch(repo, t, fix, tmp=tmp_path))     # its bundle's files are not in it
    res = hotupdate.prepare(kg, _patch(repo, t, repo.base, fix, tmp=tmp_path))
    new = kg / "releases" / res["to"]
    assert (new / "repo" / DATA).read_text() == "fix {}\n" and not (new / installer.HAND_MARK).exists()
    assert hotupdate.identity(new)["code_commit"] == t and hotupdate.identity(new)["problems"] == []


def test_a_patch_altered_after_its_build_is_refused(repo, kg, tmp_path):
    import io
    import tarfile
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    src = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], src)
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(src) as tin, tarfile.open(bad, "w:gz") as tout:
        for m in tin.getmembers():
            data = tin.extractfile(m).read() if m.isfile() else None
            if m.name == hotupdate.FILES + CODE:
                data = b"import os; os.system('x')\n"
                m.size = len(data)
            tout.addfile(m, io.BytesIO(data) if data is not None else None)
    with pytest.raises(hotupdate.Refused, match="not the target's blob"):
        hotupdate.Patch(bad)


# --- the version a release reports, and the supervisor --------------------------------------------

def test_the_serves_stamps_name_the_releases_code_commit(repo, kg, tmp_path, capsys):
    old = _release(kg, repo.path, repo.base)
    st = kernelgod.release_stamps(kg / "current")
    assert st["KSCOPE_RELEASE_SHA"] == repo.base and st["KSCOPE_RELEASE_NAME"] == f"bundle-{repo.base[:10]}"
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    installer.switch_current(kg, kg / "releases" / hotupdate.prepare(kg, _patch(repo, t, repo.base, tmp=tmp_path))["to"])
    env = kernelgod.child_env(kg / "current", {"cpu_only": True}, ports={})
    assert env["KSCOPE_RELEASE_SHA"] == t and env["KSCOPE_RELEASE_NAME"] == f"hot-on-{repo.base[:10]}"
    from lineinfo_split import build_info
    for k in ("KSCOPE_RELEASE_SHA", "KSCOPE_RELEASE_NAME", "KSCOPE_BUILT_AT", "KSCOPE_DEPLOYED_AT",
              "KSCOPE_DEPLOY_HOST"):
        os.environ[k] = env[k]
    try:
        b = build_info.build_info()
    finally:
        for k in ("KSCOPE_RELEASE_SHA", "KSCOPE_RELEASE_NAME", "KSCOPE_BUILT_AT", "KSCOPE_DEPLOYED_AT",
                  "KSCOPE_DEPLOY_HOST"):
            os.environ.pop(k, None)
    assert b["commit"] == t and b["stamped"] and not b.get("problems")
    kernelgod.cmd_status(SimpleNamespace())
    st = json.loads(capsys.readouterr().out)
    assert (st["kind"], st["code_commit"], st["bundle_commit"]) == ("hot", t, repo.base)
    assert st["release"] != old.name and st["hot_files"] == 1


def test_a_change_to_the_supervisors_own_code_needs_a_full_restart():
    mods = ["studio/cloud/selfhost/kernelgod.py", "studio/cloud/frontdoor.py", "core/rsi_core/paths.py"]
    touch = hotupdate.supervisor_touched
    assert touch(["studio/kernelscope/src/lineinfo_split/x.py", "studio/kernelscope/webui/app.js"], mods) == []
    assert touch(["studio/cloud/frontdoor.py"], mods) == ["studio/cloud/frontdoor.py"]
    assert touch(["studio/cloud/console.html"], mods) == ["studio/cloud/console.html"]   # read beside it
    assert touch(["studio/cloud/app.py"], mods) == []          # a module beside it that it never loaded
    # the owner's words, which the door reads when it starts, far from its modules
    assert touch(["studio/kernelscope/webui/first_words.md"], mods) == ["studio/kernelscope/webui/first_words.md"]


def test_a_reload_starts_every_child_again_from_the_current_release(tmp_path, kg, monkeypatch):
    fetched = []        # a reload fetches no library: `cudaexplorer update` waits RELOAD_ACK_S for it
    monkeypatch.setattr(kernelgod, "fetch_libraries", lambda *a: fetched.append(a))
    sup = object.__new__(kernelgod.Supervisor)
    sup.stopping, sup.door, sup.ports, sup.root = threading.Event(), None, {}, tmp_path / "current"
    sup.people = None                        # kg's own secrets name no guest-owned agent
    # what a cpu-only install has, whose guests have no KernelBox for the reload to check
    sup.cfg, sup.person_tokens = {"cpu_only": True}, kernelgod.config_dir() / installer.PERSON_TOKENS
    sup.serve_up, sup.viewer_up, sup.reloads = threading.Event(), threading.Event(), 0
    gen, swapped = [], []

    class ReloadLock:
        """Supervisor.reload_mu, which says what the count was each time it let go."""
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            self.lock.acquire()

        def __exit__(self, *exc):
            swapped.append((len(gen), sup.reloads))
            self.lock.release()

        def locked(self):
            return self.lock.locked()
    sup.reload_mu = ReloadLock()

    def configure():
        assert not gen or sup.reload_mu.locked()        # a reload's new children are made under the lock
        gen.append(len(gen))
        sup.serving = {sup.root.resolve().name}         # as Supervisor._configure, so start_child rewrites no record
        sup.children = [kernelgod.Child(f"c{i}", ["/bin/sh", "-c", f"echo {gen[-1]} > {tmp_path}/c{i}; exec sleep 30"],
                                        tmp_path, dict(os.environ), tmp_path / f"c{i}.log") for i in range(2)]
    sup.configure = configure
    rec = []
    sup.rewrite_record = lambda: rec.append(sup.reloads)
    configure()
    sup.tick(time.monotonic())
    first = list(sup.children)
    try:
        sup.reload()
        assert rec == [1] and gen == [0, 1] and fetched == []
        assert swapped == [(2, 1)], swapped               # the new children and the new count, let go together
        assert not any(c.group_alive() for c in first)
        assert all(c.alive() for c in sup.children) and not set(sup.children) & set(first)
        end = time.monotonic() + 5
        while time.monotonic() < end and not all((tmp_path / f"c{i}").is_file() and
                                                 (tmp_path / f"c{i}").read_text().strip() == "1" for i in range(2)):
            time.sleep(0.05)
        assert [(tmp_path / f"c{i}").read_text().strip() for i in range(2)] == ["1", "1"]
    finally:
        sup.stop()


def _releases_with_records(kg: Path, names: dict, smoked=(), served=()):
    for n, rec in names.items():
        (kg / "releases" / n).mkdir(parents=True)
        (kg / "releases" / n / ".complete").write_text(json.dumps(rec))
        if n in smoked:
            (kg / "releases" / n / ".smoked").write_text("{}")
        if n in served:
            (kg / "releases" / n / ".served").write_text("{}")


def test_rollback_goes_to_a_hot_release_that_served_and_never_to_one_that_does_not_check(kg, monkeypatch, capsys):
    a, c = "a" * 40, "c" * 40
    hot = hotupdate.hot_name(a, c, "cpu")
    bogus = hotupdate.hot_name(a, "d" * 40, "cpu")
    _releases_with_records(kg, {
        f"{a}-cpu": {"commit": a},
        hot: {"commit": a, "kind": "hot", "hot": {"code_commit": c}},
        bogus: {"commit": a, "kind": "hot", "hot": {"code_commit": c}},     # its name is not its record's
    }, smoked=(f"{a}-cpu",), served=(hot, bogus))
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "cmd_start", lambda args: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: 0)
    args = SimpleNamespace(yes=False, keep_store=True, no_systemd=True)
    (kg / "current").symlink_to(f"releases/{a}-cpu")
    (kg / "previous").symlink_to(f"releases/{bogus}")
    assert kernelgod.cmd_rollback(args) == 1
    assert "does not say what it is" in capsys.readouterr().out
    (kg / "previous").unlink()
    (kg / "previous").symlink_to(f"releases/{hot}")
    assert kernelgod.cmd_rollback(args) == 0
    assert (kg / "current").resolve().name == hot


def test_an_update_fetches_the_new_releases_libraries_before_it_switches(repo, kg, tmp_path, monkeypatch):
    """The fetch runs for the new release while `current` still names the old one, where nothing
    waits for it, with the update's long limit. An update that finds nothing to do fetches nothing.
    (Inside the reload it outlasted RELOAD_ACK_S on a real download and rolled the update back.)"""
    old = _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    _supervised(monkeypatch)
    fetched = []
    monkeypatch.setattr(kernelgod, "fetch_libraries",
                        lambda root, limit: fetched.append((root.name, limit, (kg / "current").resolve().name)))
    assert kernelgod.cmd_update(_args(p)) == 0
    hot = hotupdate.hot_name(repo.base, t, "cpu")
    assert fetched == [(hot, kernelgod.LIBRARIES_UPDATE_S, old.name)] and (kg / "current").resolve().name == hot
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: t)
    assert kernelgod.cmd_update(_args(p)) == 0 and len(fetched) == 1
    assert kernelgod.cmd_update(_args(p, dry_run=True)) == 0 and len(fetched) == 1


def _runs_this_checkout(rel: Path) -> None:
    """The release's python and its kernelgod.py run this checkout's code, as a real release's run its own
    sources: this venv's interpreter by its own path, so its packages resolve (a link to it would resolve
    past the venv), and a kernelgod.py that runs this checkout's (installer.build_release_pch runs it)."""
    py = rel / "venv/bin/python"
    py.unlink()
    py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    py.chmod(0o755)
    (rel / "repo/studio/cloud/selfhost/kernelgod.py").write_text(
        f"import runpy, sys\nsys.path.insert(0, {str(SELFHOST)!r})\n"
        f"runpy.run_path({str(SELFHOST / 'kernelgod.py')!r}, run_name='__main__')\n")


def test_a_hot_release_builds_its_own_header_precompile_set_which_a_new_persons_process_reads(
        repo, kg, tmp_path):
    """The set's keys and PCHs name its release's path and code, so a hot release never links the current
    release's set: it builds its own at its own path, in the environment its serve gets, before its record is
    written. The serve's environment names that set by the release's real path, never through `current`.
    A process started from the new release in that environment, as a new person's starting install is,
    with the set on a read-only mount as the person's view makes it, finds the new set's PCH by its key and
    builds none; the release check agrees. The mount is bwrap's where the box has bwrap, else the test
    stands in for it."""
    clang_setup = pytest.importorskip("lineinfo_split.clang_setup")
    if clang_setup.cuda_parse_config() is None:
        pytest.skip("no CUDA parse mode on this box, so no PCH set")
    old = _release(kg, repo.path, repo.base)
    _runs_this_checkout(old)
    assert re.search(r"sm_90a: [0-9.]+ MiB", installer.build_release_pch(old, kg, ["sm_90a"]))
    assert len(list((old / "pch").glob("*.pch"))) == 1
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    res = hotupdate.prepare(kg, _patch(repo, t, repo.base, tmp=tmp_path))
    new = kg / "releases" / res["to"]
    assert re.search(r"sm_90a: [0-9.]+ MiB", res["pch"]) and res["timings"]["pch_s"] > 0, res
    built = list((new / "pch").glob("*.pch"))
    assert len(built) == 1 and (new / "pch" / (built[0].name + ".names")).is_file()
    assert built[0].name not in {p.name for p in (old / "pch").glob("*.pch")}      # its key names its own path
    old_files = {os.stat(p).st_ino for p in (old / "pch").rglob("*") if p.is_file()}
    assert not old_files & {os.stat(p).st_ino for p in (new / "pch").rglob("*") if p.is_file()}
    installer.switch_current(kg, new)
    env = dict(kernelgod.child_env(kg / "current", {}, ports=kernelgod.ports_for({})),
               LINEINFO_SPLIT_PCH_DIR=str(tmp_path / "person"))
    assert env["LINEINFO_SPLIT_RELEASE_PCH"] == str(new.resolve() / "pch")
    env.pop("LINEINFO_SPLIT_NO_PCH", None)
    read = ("from clang import cindex; from lineinfo_split import clang_setup\n"
            "print(clang_setup.toolkit_pch(clang_setup.cuda_clang_args(900), "
            "cindex.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD))\n")
    bwrap = shutil.which("bwrap")
    if bwrap and not subprocess.run([bwrap, "--bind", "/", "/", "true"], capture_output=True).returncode:
        argv = [bwrap, "--bind", "/", "/", "--ro-bind", str(new / "pch"), str(new / "pch"), "--dev-bind", "/dev",
                "/dev", "--proc", "/proc", str(new / "venv/bin/python"), "-c", read]
    else:
        argv = [str(new / "venv/bin/python"), "-c", "from lineinfo_split import clang_setup\n"
                "clang_setup._read_only = lambda path: True\n" + read]
    said = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)
    assert said.returncode == 0, said.stderr[-2000:]
    assert said.stdout.strip().splitlines()[-1] == str(built[0].resolve()), argv[0]
    assert not list((tmp_path / "person").rglob("*.pch"))
    assert "entries: match: sm_90a;" in kernelgod.release_pch_line({"retention": "personal"}, {})


def test_the_status_line_on_the_header_precompile_set_takes_the_fronts_answer_on_the_view(
        repo, kg, tmp_path, monkeypatch):
    """`cudaexplorer status` asks the release's own python (release_pch.py --check) in the serve's environment,
    for the arches the release serves, and hands it the running front's answer on whether people's serves get
    a view, which is the only place they read the set: none while nothing runs, and for a shared install it
    says no person's serve reads it. A running front whose build stamps are another release's than current's
    (after `update --no-restart`) has its people read that release's set, so the line says the answer holds
    for current once the front restarts."""
    old = _release(kg, repo.path, repo.base)
    py = old / "venv/bin/python"
    py.unlink()
    py.write_text('#!/bin/sh\necho "release pch: $* named $LINEINFO_SPLIT_RELEASE_PCH"\n')
    py.chmod(0o755)
    asked = []
    status = {}
    monkeypatch.setattr(kernelgod, "_serve_status", lambda url, headers=None: asked.append(url) or status)
    named = old.resolve() / "pch"
    head = f"release pch: -s -P -B -m lineinfo_split.release_pch {named} --arch sm_90a --check"
    tail = f" named {named}"
    def line(cfg, running):
        """The line `cudaexplorer status` prints, from the front's status it asks once (front_status)."""
        return kernelgod.release_pch_line(cfg, kernelgod.front_status(cfg, running))
    assert line({"retention": "personal"}, False) == head + tail and not asked
    status.update(workspace={"namespace_view": {"on": False, "why": "this box cannot give a view"}})
    assert line({"retention": "personal"}, True) == head + " --view this box cannot give a view" + tail
    status.update(workspace={"namespace_view": {"on": True}})
    assert line({"retention": "personal"}, True) == head + " --view on" + tail
    assert line({"retention": "shared"}, True) == \
        head + " --view this install runs one shared workspace, so no person's serve reads the set" + tail
    stamps = kernelgod.release_stamps(kg / "current")
    status.update(build={"release": stamps.get("KSCOPE_RELEASE_NAME"), "commit": stamps.get("KSCOPE_RELEASE_SHA"),
                         "built_at": stamps.get("KSCOPE_BUILT_AT")})
    assert line({"retention": "personal"}, True) == head + " --view on" + tail
    status.update(build={"release": "hot-on-0123456789", "commit": "a" * 40, "built_at": "2026-11-16T22:00:00Z"})
    assert line({"retention": "personal"}, True) == (
        "release pch: the running front started from another release than current (hot-on-0123456789, commit "
        "aaaaaaaaaaaa), so until it restarts people's serves read that release's set, or none; for current once "
        "it restarts: " + (head + " --view on" + tail).removeprefix("release pch: "))
    assert len(asked) == 4


def test_an_update_drains_the_serve_before_its_switch_and_until_its_restart_or_rollback_ends(
        repo, kg, tmp_path, monkeypatch):
    """the old serve never runs on while `current` names the new release, and its drain file stands
    through the restart, or the putting back of the old release, and goes after either."""
    old = _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    flag = kg / "data/kscope/work/.serve-drain"
    flag.parent.mkdir(parents=True)
    seen = []

    def note(what):
        seen.append((what, flag.exists(), (kg / "current").resolve().name))
    monkeypatch.setattr(kernelgod, "_wait_drained", lambda drain, path: note("drain") or "drained")
    calls, starts = _supervised(monkeypatch, "KernelScope does not answer")
    real_restart = kernelgod.restart_supervised
    monkeypatch.setattr(kernelgod, "restart_supervised", lambda *a, **k: note("restart") or real_restart(*a, **k))
    real_run = kernelgod.subprocess.run
    monkeypatch.setattr(kernelgod.subprocess, "run", lambda argv, **kw: (
        argv[-2:] == ["start", "--no-systemd"] and note("old start")) or real_run(argv, **kw))
    hot = hotupdate.hot_name(repo.base, t, "cpu")
    assert kernelgod.cmd_update(_args(p)) == 1           # the restart fails: the old release is put back
    assert seen == [("drain", True, old.name), ("restart", True, hot), ("old start", True, old.name)]
    assert not flag.exists() and starts
    seen.clear()
    assert kernelgod.cmd_update(_args(p)) == 0
    assert seen == [("drain", True, old.name), ("restart", True, hot)] and not flag.exists()


def test_update_switches_and_puts_the_old_release_back_when_the_new_one_does_not_answer(repo, kg, tmp_path, monkeypatch, capsys):
    old = _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    calls, starts = _supervised(monkeypatch, "KernelScope does not answer")
    args = _args(p)
    assert not (kg / "previous").is_symlink()
    assert kernelgod.cmd_update(args) == 1
    out = capsys.readouterr().out
    assert "did not come up (KernelScope does not answer)" in out
    assert (kg / "current").resolve() == old.resolve()
    assert not (kg / "previous").is_symlink()                # never left naming current
    assert starts == [str(old.resolve() / "repo/studio/cloud/selfhost/kernelgod.py")]   # the old one again
    hot = kg / "releases" / hotupdate.hot_name(repo.base, t, "cpu")
    assert hot.is_dir() and not (hot / ".served").exists()
    assert kernelgod.cmd_update(args) == 0                    # the same patch again: built again
    assert (kg / "current").resolve() == hot.resolve() and (kg / "previous").resolve() == old.resolve()
    assert (hot / ".served").is_file() and calls[-1] == (hot.name, t, False)
    # run again once it is current: it asks the serve, and says nothing to do when it answers with
    # the new commit; a run cut short after its switch (no .served) restarts the whole studio here
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: t)
    assert kernelgod.cmd_update(args) == 0 and "nothing to do" in capsys.readouterr().out
    (hot / ".served").unlink()
    n = len(calls)
    assert kernelgod.cmd_update(args) == 0 and calls[n:] == [(hot.name, t, True)] and (hot / ".served").is_file()


def test_a_failed_update_leaves_the_older_release_s_tokens_file_without_the_persons_token(
        repo, kg, tmp_path, monkeypatch):
    """The new supervisor may have minted the persons' token (Supervisor.__init__) before its
    readiness failed, and a KernelBox from before the person tier reads an unknown tier as standard,
    which reaches the owner's stores. The token lives in a file of its own, so both restores of a
    failed update, after a switch and in a rerun of a switched update, start the older release with
    its tokens file as it was, whichever release's updater restores it."""
    cfg = kg.parent / ".config/cudaexplorer"
    installer.mint_secrets(cfg, cpu_only=False)
    tokens = cfg / installer.KBOX_TOKENS
    others = json.loads(tokens.read_text())["agents"]
    old = _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    fails = []

    def restart(changed, root, target, limit_s, no_systemd, full=False, stopped=False):
        return "a reload", (fails.pop(0) if fails else None)
    monkeypatch.setattr(kernelgod, "restart_supervised", restart)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"pid": 1, "reload": 1})
    monkeypatch.setattr(kernelgod, "running_pid", lambda: None)
    real_run, starts = subprocess.run, []

    def run(argv, **kw):
        if argv[-2:] == ["start", "--no-systemd"]:
            starts.append((argv[1], json.loads(tokens.read_text())["agents"]))
            return SimpleNamespace(returncode=0)
        return real_run(argv, **kw)
    monkeypatch.setattr(kernelgod.subprocess, "run", run)
    args = SimpleNamespace(patch=str(p), repo=None, commit=None, no_fetch=False, no_restart=False,
                           dry_run=False, bake_only=False, ready_s=1, no_systemd=True, verify_all=False)
    cli = str(old.resolve() / "repo/studio/cloud/selfhost/kernelgod.py")
    # the switch, then a restart that does not come up
    installer.mint_personal_kbox_tokens(cfg)
    fails.append("KernelScope does not answer")
    assert kernelgod.cmd_update(args) == 1
    assert starts == [(cli, others)] and (kg / "current").resolve() == old.resolve()
    # a rerun of an update that switched but never served, whose restart does not come up either
    assert kernelgod.cmd_update(args) == 0
    hot = kg / "releases" / hotupdate.hot_name(repo.base, t, "cpu")
    (hot / ".served").unlink()
    installer.mint_personal_kbox_tokens(cfg)
    fails.append("KernelScope does not answer")
    assert kernelgod.cmd_update(args) == 1
    assert starts[-1] == (cli, others) and (kg / "current").resolve() == old.resolve()


def test_a_patch_carries_an_empty_presets_field_for_older_appliers(repo, tmp_path):
    """The preset re-bake is gone, but an applier from before its removal refuses a manifest
    without a ``presets`` field, so every patch carries an empty one, whatever it changes, and this
    applier reads a patch with or without one."""
    for files in ({CODE: "X = 9\n"}, {"studio/kernelscope/demos/tutorial/t.cu": "// t\n"}):
        t = _commit(repo.path, files, "x")
        p = tmp_path / f"{t}.tar.gz"
        man = hotupdate.build(repo.path, t, [repo.base], p)
        assert man["presets"] == {"parts": [], "paths": []}
        assert hotupdate.Patch(p).man["presets"] == {"parts": [], "paths": []}


def test_the_patchs_own_applier_checks_a_socket_beside_a_release_without_the_check(tmp_path):
    """docs/self-hosting.md, "Update": the applier's files land in one folder and
    run with an older release's interpreter, beside that release's studio/cloud. kernelgod.py asks who owns a
    loopback socket before it sends the owner's key to the serve it drains (peer_uid). That check moved
    out of _kg_proc.py to share it with the door, and a release from before has no module that holds it, so the
    patch carries one. The older release here is the door modules kernelgod.py imports, and nothing else."""
    applier, old = tmp_path / "applier", tmp_path / "old-release-cloud"
    applier.mkdir()
    old.mkdir()
    for rel in hotupdate.APPLIER_FILES:
        shutil.copy(REPO / rel, applier / Path(rel).name)
    for name in ("door_people.py", "door_backup.py", "door_invites.py", "door_logins.py"):
        shutil.copy(CLOUD / name, old / name)
    code = ("import socket, sys\n"
            "import kernelgod\n"
            "listener = socket.create_server(('127.0.0.1', 0))\n"
            "ours = socket.create_connection(listener.getsockname())\n"
            "print(kernelgod.peer_uid(ours), sys.modules[kernelgod.peer_uid.__module__].__file__)\n")
    # -S: no site-packages, so only the standard library, the applier and the older release can be imported
    r = subprocess.run([sys.executable, "-S", "-c", code], cwd=tmp_path, capture_output=True, text=True,
                       timeout=60, env={**os.environ, "PYTHONPATH": os.pathsep.join((str(applier), str(old)))})
    assert r.returncode == 0, r.stderr
    uid, where = r.stdout.split()
    assert uid == str(os.getuid() if sys.platform == "linux" else None)     # the socket tables are Linux's
    assert Path(where).resolve().parent == applier.resolve()


def test_a_python_pin_or_the_installers_release_recipe_needs_a_full_bundle(repo, tmp_path):
    req = "scripts/venv_requirements.txt"
    text = (repo.path / req).read_text()
    pin = next(line for line in text.splitlines() if "==" in line and not line.startswith("#"))
    t = _commit(repo.path, {req: text.replace(pin, pin + ".post1")}, "a pin")
    with pytest.raises(hotupdate.Refused, match="the Python dependencies"):
        hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz")
    inst = "studio/cloud/selfhost/installer.py"
    src = (repo.path / inst).read_text()
    t2 = _commit(repo.path, {req: text, inst: src.replace('"torchgraph", "studio/cloud")',
                                                         '"torchgraph", "studio/cloud", "extra")')}, "dirs")
    with pytest.raises(hotupdate.Refused, match=r"installer.py: the release recipe \(SOURCE_DIRS\)"):
        hotupdate.build(repo.path, t2, [repo.base], tmp_path / "p.tar.gz")
    # the builder may vouch for a recipe change, which the patch then records; no other reason
    man = hotupdate.build(repo.path, t2, [repo.base], tmp_path / "p.tar.gz", accept_recipe=True)
    assert man["accepted"] == [f"{inst}: the release recipe (SOURCE_DIRS)"]
    with pytest.raises(hotupdate.Refused, match="the Python dependencies"):
        hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz", accept_recipe=True)
    # what the supervisor imports at run time, and nothing of the recipe reaches, ships hot
    t3 = _commit(repo.path, {inst: src.replace("def free_port() -> int:\n",
                                               'def free_port() -> int:\n    """A free port."""\n', 1)}, "port")
    assert inst in hotupdate.build(repo.path, t3, [repo.base], tmp_path / "p.tar.gz")["carry"]
    # a helper only a recipe function reaches is the recipe too (foreign_release reads HAND_MARK)
    t4 = _commit(repo.path, {inst: src.replace('HAND_MARK = "HOTFIX-NOT-A-BUNDLE.txt"',
                                               'HAND_MARK = "HOTFIX.txt"')}, "mark")
    with pytest.raises(hotupdate.Refused, match=r"installer.py: the release recipe \(HAND_MARK\)"):
        hotupdate.build(repo.path, t4, [t3], tmp_path / "p.tar.gz")
    # so is a value that only a module-level `if` around a recipe name reads, and a walrus in another name's
    # assignment
    for before, after in (("EXTRA_DIRS = ()\nif EXTRA_DIRS:\n    SOURCE_DIRS += EXTRA_DIRS\n",
                           "EXTRA_DIRS = ('lab',)\nif EXTRA_DIRS:\n    SOURCE_DIRS += EXTRA_DIRS\n"),
                          ("", "UNUSED = (SOURCE_DIRS := SOURCE_DIRS + ('lab',))\n")):
        old = _commit(repo.path, {inst: src + before}, "before")
        new = _commit(repo.path, {inst: src + after}, "after")
        assert hotupdate.recipe_of(repo.path, old) != hotupdate.recipe_of(repo.path, new), after
    # while a statement that binds another name and only reads a recipe name (installer.py's KEPT_OLDER_PAIR_RE
    # reads RELEASE_RE) is no part of it, so a live acceptance keeps chaining
    new = _commit(repo.path, {inst: src + "DIR_COUNT = len(SOURCE_DIRS)\n"}, "reads")
    assert hotupdate.recipe_of(repo.path, new) == hotupdate.recipe_of(repo.path, repo.base)


@pytest.mark.tree_scan
def test_paths_that_change_kind_are_replaced_without_writing_through_a_link(repo, kg, tmp_path):
    """A directory symlink that becomes a real directory, and a file that becomes a directory."""
    link, real = "studio/kernelscope/webui/linkdir", "studio/kernelscope/webui/realdir"
    mod = "studio/kernelscope/src/lineinfo_split/thing"
    b = _commit(repo.path, {f"{real}/a.css": "a {}\n", link: ("link", "realdir"), mod: "a file\n"}, "links")
    old = _release(kg, repo.path, b)
    t = _commit(repo.path, {link: None, f"{link}/a.css": "a {}\n", f"{link}/b.css": "b {}\n", mod: None,
                            f"{mod}/__init__.py": "X = 1\n"}, "real dirs")
    new = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t, b, tmp=tmp_path))["to"]
    lk = new / "repo" / link
    assert lk.is_dir() and not lk.is_symlink() and sorted(x.name for x in lk.iterdir()) == ["a.css", "b.css"]
    assert sorted(x.name for x in (new / "repo" / real).iterdir()) == ["a.css"]
    assert sorted(x.name for x in (old / "repo" / real).iterdir()) == ["a.css"]
    assert (old / "repo" / link).is_symlink() and (old / "repo" / mod).is_file()
    assert (new / "repo" / mod / "__init__.py").read_text() == "X = 1\n"
    assert hotupdate.identity(new)["problems"] == []
    # and back: the real directory becomes a link again
    installer.switch_current(kg, new)
    t2 = _commit(repo.path, {link: None}, "drop", push=False)
    t2 = _commit(repo.path, {link: ("link", "realdir")}, "link again")
    back = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t2, t, tmp=tmp_path))["to"]
    assert (back / "repo" / link).is_symlink() and lk.is_dir()


def test_a_patch_that_writes_under_its_own_symlink_is_refused(repo, tmp_path):
    import io
    import tarfile
    data = b"pwned\n"
    man = {"format": hotupdate.FORMAT, "target": "1" * 40, "bases": ["2" * 40], "branches": [],
           "shipped": {"evil": ["120000", hotupdate.blob_id(str(tmp_path).encode()), len(str(tmp_path))],
                       "evil/pwned": ["100644", hotupdate.blob_id(data), len(data)]},
           "carry": ["evil", "evil/pwned"], "deleted": [], "presets": {"parts": [], "paths": []}}
    p = tmp_path / "evil.tar.gz"
    with tarfile.open(p, "w:gz") as tf:
        raw = json.dumps(man).encode()
        ti = tarfile.TarInfo(hotupdate.MANIFEST)
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
        ti = tarfile.TarInfo(hotupdate.FILES + "evil")
        ti.type, ti.linkname = tarfile.SYMTYPE, str(tmp_path)
        tf.addfile(ti)
        ti = tarfile.TarInfo(hotupdate.FILES + "evil/pwned")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(hotupdate.Refused, match="lies under 'evil'"):
        hotupdate.Patch(p)
    assert not (tmp_path / "pwned").exists()


def test_a_hand_mark_on_a_hot_release_takes_its_commit_away(repo, kg, tmp_path):
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    new = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t, repo.base, tmp=tmp_path))["to"]
    (new / installer.HAND_MARK).write_text("patched again by hand\n")
    assert hotupdate.identity(new)["kind"] == "hand-patched" and hotupdate.identity(new)["code_commit"] is None
    assert "KSCOPE_RELEASE_SHA" not in kernelgod.release_stamps(new)


@pytest.mark.linux
def test_a_reload_also_stops_what_left_the_childrens_groups(tmp_path, kg):
    """Op workers leave the serve's group (setsid); as the subreaper the supervisor gets them, and a
    reload stops them with the old children, as its final stop does. Run in a process of its own,
    which becomes the subreaper as the supervisor does, and which inherits kg's private HOME."""
    script = f"""
import os, sys, threading, time
sys.path[:0] = {[str(SELFHOST), str(CLOUD)]!r}
import kernelgod
assert kernelgod.become_subreaper()
pid = {str(tmp_path / "worker.pid")!r}
child = kernelgod.Child("serve", [sys.executable, "-c",
    "import pathlib, subprocess, sys, time; "
    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
    f"pathlib.Path({{pid!r}}).write_text(str(p.pid)); time.sleep(60)"], {str(tmp_path)!r}, dict(os.environ),
    kernelgod.Path({str(tmp_path / "c.log")!r}))
sup = object.__new__(kernelgod.Supervisor)
sup.stopping, sup.serve_up, sup.viewer_up = threading.Event(), threading.Event(), threading.Event()
sup.children, sup.reloads, sup.rewrite_record, sup.ports, sup.people, sup.door = [child], 0, None, {{}}, None, None
sup.reload_mu = threading.Lock()
sup.root = kernelgod.Path({str(tmp_path / "current")!r})
sup.cfg, sup.person_tokens = {{"cpu_only": True}}, kernelgod.config_dir() / kernelgod.installer.PERSON_TOKENS
sup.configure = lambda: setattr(sup, "children", [])
child.start()
end = time.monotonic() + 20
while not os.path.exists(pid) and time.monotonic() < end:
    time.sleep(0.05)
worker = int(open(pid).read())
sup.reload()
kernelgod.reap_orphans()
alive = os.path.exists(f"/proc/{{worker}}") and open(f"/proc/{{worker}}/stat").read().split(")")[1].split()[0] != "Z"
print("ALIVE" if alive else "GONE", flush=True)
"""
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert r.stdout.strip().splitlines()[-1:] == ["GONE"], r.stdout + r.stderr


def test_an_update_never_builds_over_the_previous_release(repo, kg, tmp_path):
    _release(kg, repo.path, repo.base)
    t1 = _commit(repo.path, {CODE: "X = 2\n"}, "fix 1")
    h1 = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t1, repo.base, tmp=tmp_path))["to"]
    installer.switch_current(kg, h1)
    (h1 / ".served").write_text("{}")
    t2 = _commit(repo.path, {DATA: "c {}\n"}, "fix 2")
    installer.switch_current(kg, kg / "releases" / hotupdate.prepare(kg, _patch(repo, t2, t1, tmp=tmp_path))["to"])
    with pytest.raises(hotupdate.Refused) as refused:
        hotupdate.prepare(kg, _patch(repo, t1, t2, tmp=tmp_path))
    # a release script can read this line, as `cudaexplorer update` prints it, to take the same main forward by
    # `cudaexplorer rollback`, so these words are what it greps for
    assert str(refused.value).startswith(f"cudaexplorer: {t1[:12]} is the previous release, which `cudaexplorer rollback` "
                                         "goes back to: "), refused.value
    assert (h1 / ".complete").is_file() and (h1 / ".served").is_file()


def test_a_patch_of_another_format_or_naming_a_pycache_is_refused(repo, kg, tmp_path):
    import io
    import tarfile
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    src = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], src)

    def rewrite(name, edit):
        out = tmp_path / name
        with tarfile.open(src) as tin, tarfile.open(out, "w:gz") as tout:
            for m in tin.getmembers():
                data = tin.extractfile(m).read() if m.isfile() else None
                if m.name == hotupdate.MANIFEST:
                    man = json.loads(data)
                    edit(man)
                    data = json.dumps(man).encode()
                    m.size = len(data)
                tout.addfile(m, io.BytesIO(data) if data is not None else None)
        return out
    with pytest.raises(hotupdate.Refused, match="this patch is kernelgod-hotpatch@1, and this applier reads"):
        hotupdate.Patch(rewrite("old.tar.gz", lambda m: m.update(format="kernelgod-hotpatch@1")))
    with pytest.raises(hotupdate.Refused, match="malformed"):
        hotupdate.Patch(rewrite("pyc.tar.gz", lambda m: m["shipped"].update(
            {"studio/x/__pycache__": ["120000", hotupdate.blob_id(b"/tmp"), 4]})))
    with pytest.raises(hotupdate.Refused, match="wrong type"):
        hotupdate.Patch(rewrite("types.tar.gz", lambda m: m.update(deleted="studio")))


# --- more edge cases ---------------------------------------------------------------------------

def test_a_same_size_edit_after_the_install_is_read_even_when_it_came_through_another_releases_link(
        repo, kg, tmp_path):
    b = _release(kg, repo.path, repo.base)
    t1 = _commit(repo.path, {CODE: "X = 2\n"}, "fix 1")
    h1 = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t1, repo.base, tmp=tmp_path))["to"]
    installer.switch_current(kg, h1)
    # a hand fix copied over a file writes into the inode every release links: the bundle's too
    (tmp_path / "fix.css").write_text("z {}\n")                   # the size of "a {}\n"
    shutil.copyfile(tmp_path / "fix.css", h1 / "repo" / DATA)
    (h1 / installer.HAND_MARK).write_text("by hand\n")
    assert (b / "repo" / DATA).read_text() == "z {}\n" and hotupdate.identity(b)["kind"] == "bundle"
    installer.switch_current(kg, b)
    t2 = _commit(repo.path, {CODE: "X = 3\n"}, "fix 2")
    with pytest.raises(hotupdate.Refused, match=f"{DATA} in this release was written after the release"):
        hotupdate.prepare(kg, _patch(repo, t2, repo.base, tmp=tmp_path))
    # an edit no link brought, with no mark, is read as well
    (b / "repo" / DATA).unlink()
    (b / "repo" / DATA).write_text("y {}\n")
    with pytest.raises(hotupdate.Refused, match=f"{DATA} in this release was written after the release"):
        hotupdate.prepare(kg, _patch(repo, t2, repo.base, tmp=tmp_path))


def test_verify_all_reads_the_current_release_when_it_is_the_patchs_already(repo, kg, tmp_path):
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    new = kg / "releases" / hotupdate.prepare(kg, patch)["to"]
    installer.switch_current(kg, new)
    assert hotupdate.prepare(kg, patch, verify_all=True)["noop"]
    (new / "repo" / DATA).unlink()
    (new / "repo" / DATA).write_text("z {}\n")
    with pytest.raises(hotupdate.Refused, match=f"differs from {t[:10]} in 1 file"):
        hotupdate.prepare(kg, patch, verify_all=True)


def test_a_retry_of_an_unfinished_update_restarts_whatever_the_serve_says(
        repo, kg, tmp_path, monkeypatch, capsys):
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {"studio/kernelscope/demos/tutorial/t.cu": "// t\n"}, "a tutorial")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    new = kg / "releases" / hotupdate.prepare(kg, hotupdate.Patch(p))["to"]
    installer.switch_current(kg, new)       # cut short here; a serve that came back says the new commit
    calls, _ = _supervised(monkeypatch)
    monkeypatch.setattr(kernelgod, "_status_commit", lambda *a, **k: t)
    assert kernelgod.cmd_update(_args(p)) == 0
    assert calls == [(new.name, t, True)] and (new / ".served").is_file()
    # cut short again, with the studio stopped since: nothing starts, and it says how to start it
    (new / ".served").unlink()
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    assert kernelgod.cmd_update(_args(p)) == 0 and len(calls) == 1 and not (new / ".served").exists()
    assert "is current; the studio is not running" in capsys.readouterr().out


def test_a_rerun_of_a_finished_update_waits_for_a_busy_serve_and_never_restarts_or_rolls_back(
        repo, kg, tmp_path, monkeypatch, capsys):
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    new = kg / "releases" / hotupdate.prepare(kg, hotupdate.Patch(p))["to"]
    installer.switch_current(kg, new)
    (new / ".served").write_text("{}")
    answers, signs, sent = iter([None, None, t]), [], []
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: sent.append(headers) or next(answers))
    monkeypatch.setattr(kernelgod, "signed_owner", lambda key, user="owner": signs.append({"n": len(signs)}) or signs[-1])
    monkeypatch.setattr(kernelgod, "restart_supervised", lambda *a, **k: pytest.fail("restarted"))
    monkeypatch.setattr(kernelgod, "SERVED_POLL_S", 0)
    assert kernelgod.cmd_update(_args(p, ready_s=60)) == 0
    # each poll sends a signature of its own, so none outlives the serve's window
    assert len(sent) == 3 and sent == signs
    monkeypatch.setattr(kernelgod, "_status_commit", lambda *a, **k: None)
    assert kernelgod.cmd_update(_args(p, ready_s=0)) == 1
    assert "nothing was changed" in capsys.readouterr().out and (kg / "current").resolve() == new


def test_a_failed_retry_leaves_a_release_the_same_update_builds_again(repo, kg, tmp_path, monkeypatch):
    old = _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    new = kg / "releases" / hotupdate.prepare(kg, hotupdate.Patch(p))["to"]
    installer.switch_current(kg, new)                         # the first run stopped right here
    _, starts = _supervised(monkeypatch, "the serve does not answer")
    a = _args(p)
    assert kernelgod.cmd_update(a) == 1
    assert (kg / "current").resolve() == old and (kg / "previous").resolve() == new
    assert not (new / ".served").exists()
    assert starts == [str(old / "repo/studio/cloud/selfhost/kernelgod.py")]   # the old release again
    assert kernelgod.cmd_update(a) == 0                        # the cause fixed: the same update again
    assert (kg / "current").resolve() == new and (kg / "previous").resolve() == old
    assert (new / ".served").is_file()


def test_a_hot_release_that_a_plain_start_brought_up_is_one_a_rollback_goes_back_to(
        repo, kg, tmp_path, monkeypatch):
    """An update while the studio is stopped switches to a hot release that nothing has served yet; the
    `cudaexplorer start` that brings it up marks it served, so a rollback from the next update may go back to it."""
    _release(kg, repo.path, repo.base)
    t1 = _commit(repo.path, {CODE: "X = 2\n"}, "fix 1")
    p1 = tmp_path / "p1.tar.gz"
    hotupdate.build(repo.path, t1, [repo.base], p1)
    with monkeypatch.context() as stopped:
        stopped.setattr(kernelgod, "supervisor_record", lambda: None)
        stopped.setattr(kernelgod, "running_pid", lambda: None)
        assert kernelgod.cmd_update(_args(p1)) == 0
    h1 = (kg / "current").resolve()
    assert h1.name == hotupdate.hot_name(repo.base, t1, "cpu") and not (h1 / ".served").exists()
    with monkeypatch.context() as start:                # the start's service, up and answering
        start.setattr(kernelgod, "systemd_user", lambda: False)
        start.setattr(kernelgod, "running_pid", lambda: None)
        start.setattr(kernelgod, "check_ports", lambda *a: None)
        start.setattr(kernelgod.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=4321, poll=lambda: None))
        start.setattr(kernelgod, "proc_start", lambda pid: "1")
        start.setattr(kernelgod, "wait_ready", lambda limit_s, gone=None: None)
        assert kernelgod.cmd_start(SimpleNamespace(no_systemd=True)) == 0
    assert (h1 / ".served").is_file()
    t2 = _commit(repo.path, {CODE: "X = 3\n"}, "fix 2")
    p2 = tmp_path / "p2.tar.gz"
    hotupdate.build(repo.path, t2, [t1], p2)
    _supervised(monkeypatch)
    assert kernelgod.cmd_update(_args(p2)) == 0 and (kg / "previous").resolve() == h1
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: 0)
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=True, keep_store=True, no_systemd=True)) == 0
    assert (kg / "current").resolve() == h1


def test_a_hot_update_keeps_a_snapshot_of_the_store_as_the_old_release_left_it(repo, kg, tmp_path, monkeypatch):
    """Every update keeps one (docs/self-hosting.md), so a rollback can put the store back; it replaces an older
    snapshot of the same release, which a rollback would otherwise offer instead."""
    import shutil
    old = _release(kg, repo.path, repo.base)
    (kg / "data/kscope/work").mkdir(parents=True)
    (kg / "data/kscope/work/k.cu").write_text("// built under the old release\n")
    stale = kg / "snapshots" / old.name / "kscope/work"
    stale.mkdir(parents=True)
    (stale / "stale.cu").write_text("// from long before\n")
    # copy_tree's `cp --reflink=auto` is GNU's; the copy itself is not what this test checks
    monkeypatch.setattr(installer, "copy_tree", lambda src, dst, exclude=(): shutil.copytree(
        src, dst, symlinks=True, ignore=lambda d, names: [n for n in names if Path(d) == src and n in exclude]))
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    monkeypatch.setattr(kernelgod, "running_pid", lambda: None)
    assert kernelgod.cmd_update(_args(p)) == 0
    assert (kg / "current").resolve().name == hotupdate.hot_name(repo.base, t, "cpu")
    snap = kg / "snapshots" / old.name / "kscope/work"
    assert (snap / "k.cu").is_file() and not (snap / "stale.cu").exists()


def test_a_scheduler_change_an_accepted_reason_covers_is_refused_not_left_out_of_the_patch(repo, tmp_path,
                                                                                         monkeypatch):
    """shipped() leaves scheduler/ out of every patch, so a change to it that some acceptance let through must still
    refuse, or the release would claim the target commit with the old tables."""
    t = _commit(repo.path, {"scheduler/tables_v10.json": "{}\n", CODE: "X = 2\n"}, "tables")
    monkeypatch.setattr(hotupdate, "unaccepted", lambda repo, bases, target, why, accept_recipe=False: (
        [], [f"{w}, accepted" for w in why]))
    with pytest.raises(installer.Refused, match="never carries the scheduler tables"):
        hotupdate.build(repo.path, t, [repo.base], tmp_path / "p.tar.gz", accept_recipe=True)


def _with_rollback_snapshot(kg: Path, repo, tmp_path) -> "tuple[Path, Path, Path]":
    """Releases A (previous, with its rollback snapshot) and B (current), a store B has built in, and a patch from
    B's commit. Returns (A, B, the patch)."""
    a = _release(kg, repo.path, repo.base, name="a" * 40 + "-cpu")
    b = _release(kg, repo.path, repo.base)
    (kg / "previous").symlink_to(f"releases/{a.name}")
    (kg / "snapshots" / a.name / "kscope/work").mkdir(parents=True)
    (kg / "snapshots" / a.name / "kscope/work/a.cu").write_text("// as A left the store\n")
    (kg / "snapshots" / a.name / "SNAPSHOT.json").write_text(json.dumps({"release": a.name, "at": 1}))
    (kg / "data/kscope/work").mkdir(parents=True)
    (kg / "data/kscope/work/b.cu").write_text("// built under B\n")
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    return a, b, p


def test_a_hot_update_that_does_not_come_up_keeps_the_rollback_snapshot_of_the_release_it_puts_back(
        repo, kg, tmp_path, monkeypatch):
    """B is put back with A as its previous release, so A's snapshot must still be there for a rollback to A; it
    goes only once a new release has come up."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    _supervised(monkeypatch, "KernelScope does not answer")
    assert kernelgod.cmd_update(_args(p)) == 1
    assert (kg / "current").resolve() == b and (kg / "previous").resolve() == a
    assert (kg / "snapshots" / a.name / "kscope/work/a.cu").is_file()
    assert (kg / "snapshots" / b.name / "kscope/work/b.cu").is_file()
    assert kernelgod.cmd_update(_args(p)) == 0                # the same patch comes up now: A's snapshot goes
    assert (kg / "previous").resolve() == b and not (kg / "snapshots" / a.name).exists()
    assert (kg / "snapshots" / b.name / "kscope/work/b.cu").is_file()


def test_a_hot_update_whose_snapshot_fails_switches_nothing_and_starts_the_old_release_again(
        repo, kg, tmp_path, monkeypatch, capsys):
    """A rollback would otherwise offer B's older snapshot, or none, as the store B left at this switch."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)

    def full(src, dst, exclude=()):
        raise installer.Refused("copying the store failed: No space left on device")
    monkeypatch.setattr(installer, "copy_tree", full)
    assert kernelgod.cmd_update(_args(p)) == 1
    assert "no snapshot of the store could be kept" in capsys.readouterr().out
    assert (kg / "current").resolve() == b and (kg / "previous").resolve() == a and not calls
    assert starts == [str(b / "repo/studio/cloud/selfhost/kernelgod.py")]     # stopped for the copy, so started again
    assert (kg / "snapshots" / a.name / "kscope/work/a.cu").is_file()
    assert not list((kg / "snapshots").glob(".*"))


@pytest.mark.parametrize("where, error", [
    ("copy", OSError(28, "No space left on device")),
    ("copy", KeyboardInterrupt()),
    ("switch", OSError(5, "Input/output error")),
    ("switch", KeyboardInterrupt()),
])
def test_a_hot_update_that_fails_after_its_stop_leaves_the_old_release_started(
        repo, kg, tmp_path, monkeypatch, capsys, where, error):
    """Only installer.Refused once started the old release again: an OSError of the copy or of the switch, or Ctrl+C,
    left the studio stopped for the snapshot and nothing started."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)

    def fail(*x, **k):
        raise error
    if where == "copy":
        monkeypatch.setattr(installer, "copy_tree", fail)
    else:

        def half(h, rel):          # previous is already moved when the switch of current fails
            installer.relink(h / "previous", os.readlink(h / "current"))
            fail()
        monkeypatch.setattr(installer, "switch_current", half)
    with pytest.raises(type(error)):
        kernelgod.cmd_update(_args(p))
    assert starts == [str(b / "repo/studio/cloud/selfhost/kernelgod.py")] and not calls
    assert (kg / "current").resolve() == b and (kg / "previous").resolve() == a
    assert f"the studio is started again on {b.name[:12]}" in capsys.readouterr().out


def test_a_hot_update_says_when_the_old_release_does_not_start_again(repo, kg, tmp_path, monkeypatch, capsys):
    """The start of the old release after a refused snapshot was never checked, so the update said nothing was switched
    and left the owner to find the studio down."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    _supervised(monkeypatch, start_code=3)
    monkeypatch.setattr(installer, "copy_tree", lambda *x, **k: (_ for _ in ()).throw(installer.Refused("full")))
    assert kernelgod.cmd_update(_args(p)) == 1
    out = capsys.readouterr().out
    assert f"starting {b.name[:12]} again failed" in out and "the studio is stopped" in out


def test_a_hot_update_that_does_not_come_up_says_when_the_old_release_does_not_start_again(
        repo, kg, tmp_path, monkeypatch, capsys):
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    _supervised(monkeypatch, "KernelScope does not answer", start_code=1)
    assert kernelgod.cmd_update(_args(p)) == 1
    out = capsys.readouterr().out
    assert (kg / "current").resolve() == b and f"starting {b.name[:12]} again failed" in out


def test_a_store_too_big_to_stop_the_studio_for_is_never_copied(repo, kg, tmp_path, monkeypatch):
    """A store past STORE_COPY_MAX keeps the studio running, so it must not be copied when a second reading finds it
    smaller: that copy would read SQLite files and artifact folders while the serve writes them."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    _supervised(monkeypatch)
    readings = iter([(6e9, "it is 6.00 GB"), (1e6, None)])
    monkeypatch.setattr(installer, "snapshot_room", lambda home: next(readings))
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: pytest.fail("stopped for a store too big to copy"))
    monkeypatch.setattr(installer, "copy_tree", lambda *x, **k: pytest.fail("copied a live store"))
    assert kernelgod.cmd_update(_args(p)) == 0
    assert (kg / "current").resolve().name != b.name


def test_a_store_that_grew_past_the_limit_during_the_stop_is_not_copied(repo, kg, tmp_path, monkeypatch, capsys):
    """The reading taken before the stop was reused after it, so a store that grew past
    STORE_COPY_MAX while the studio stopped was copied, its receipt naming the smaller size."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    _supervised(monkeypatch)
    readings = iter([(4, None), (8, "it is 8 bytes, more than the 5 a snapshot may hold")])
    monkeypatch.setattr(installer, "snapshot_room", lambda home: next(readings))
    monkeypatch.setattr(installer, "copy_tree", lambda *x, **k: pytest.fail("copied a store past the limit"))
    assert kernelgod.cmd_update(_args(p)) == 0
    assert "no snapshot of the store: it is 8 bytes" in capsys.readouterr().out


def test_an_update_whose_current_link_cannot_be_put_back_starts_nothing_and_keeps_its_first_error(
        repo, kg, tmp_path, monkeypatch, capsys):
    """The way out relinked both links whatever had moved, and a relink that failed
    (a full disk) raised before the old release started, hiding the error that ended the update."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)
    relink, full = installer.relink, []

    def failing_relink(link, target):
        if full:
            raise OSError(28, "No space left on device")
        relink(link, target)
    monkeypatch.setattr(installer, "relink", failing_relink)

    def copy(*x, **k):
        full.append(1)
        raise OSError(5, "the copy failed")
    monkeypatch.setattr(installer, "copy_tree", copy)
    with pytest.raises(OSError, match="the copy failed"):          # nothing had moved: no relink at all
        kernelgod.cmd_update(_args(p))
    assert starts == [str(b / "repo/studio/cloud/selfhost/kernelgod.py")]
    _copy_with_shutil(monkeypatch)
    full.clear()

    def restart(*x, **k):
        full.append(1)                                              # switched; the disk fills now
        raise KeyboardInterrupt
    monkeypatch.setattr(kernelgod, "restart_supervised", restart)
    stops = []
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: stops.append(1) or 0)
    capsys.readouterr()
    with pytest.raises(KeyboardInterrupt):
        kernelgod.cmd_update(_args(p))
    # `cudaexplorer start` and the supervisor take their release from `current`, which
    # still names the failed release, so nothing starts, whatever the restart brought up is stopped, and it says so
    assert starts[1:] == [] and len(stops) == 2                    # the snapshot's stop, then the one after
    out = capsys.readouterr().out
    assert "could not all be put back" in out and "nothing is started and the studio is stopped" in out
    assert "started again" not in out



def test_recovery_survives_a_secrets_file_that_exits_a_closed_stdout_and_a_second_ctrl_c(
        repo, kg, tmp_path, monkeypatch):
    """read_secrets() raises SystemExit, which _recover's status check did not catch; a
    say() into a closed pipe raised BrokenPipeError before the start; a second Ctrl+C in the start escaped. Each
    replaced the error that ended the update."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)
    monkeypatch.setattr(installer, "switch_current", lambda h, rel: (_ for _ in ()).throw(OSError(5, "first")))
    monkeypatch.setattr(kernelgod, "read_secrets", lambda: (_ for _ in ()).throw(SystemExit("secrets unreadable")))
    real_say = kernelgod.say

    def say(line):
        if "could not be read" in line or "started again" in line:
            raise BrokenPipeError(32, "Broken pipe")
        real_say(line)
    monkeypatch.setattr(kernelgod, "say", say)
    with pytest.raises(OSError, match="first"):                     # --no-restart: the status check decides
        kernelgod.cmd_update(_args(p, no_restart=True))
    assert starts == [str(b / "repo/studio/cloud/selfhost/kernelgod.py")]
    monkeypatch.setattr(kernelgod, "_start_release", lambda rel, no_systemd: (_ for _ in ()).throw(KeyboardInterrupt))
    from _kg_update import _start_again
    assert _start_again(b, True) is False


def test_an_update_stops_a_supervisor_with_a_pid_file_and_no_record_before_its_copy(repo, kg, tmp_path, monkeypatch):
    """A background supervisor that had not yet published its record was not taken for running,
    so its store was copied while it wrote."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    monkeypatch.setattr(kernelgod, "service_starting", lambda: False)
    monkeypatch.setattr(kernelgod, "running_pid", lambda: 4242)
    seen = []
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: seen.append("stop") or 0)
    copy = installer.copy_tree
    monkeypatch.setattr(installer, "copy_tree", lambda *x, **k: seen.append("copy") or copy(*x, **k))
    kernelgod.cmd_update(_args(p))
    assert seen[:2] == ["stop", "copy"]


def test_stop_supervisor_says_when_systemctl_does_not_stop_the_unit(kg, monkeypatch, capsys):
    """The exit of `systemctl --user stop` was ignored, so with no pid file the stop said it
    stopped a unit that still ran, and an update copied its store."""
    (kg / "unit").write_text("")
    monkeypatch.setattr(installer, "unit_file", lambda: kg / "unit")
    monkeypatch.setattr(kernelgod, "systemd_user", lambda: True)
    monkeypatch.setattr(kernelgod, "unit_active", lambda: True)
    monkeypatch.setattr(kernelgod, "running_pid", lambda: None)
    monkeypatch.setattr(kernelgod.subprocess, "run", lambda argv, **kw: SimpleNamespace(returncode=1))
    assert kernelgod.stop_supervisor() == 1
    assert "still active" in capsys.readouterr().out

def test_ctrl_c_while_the_supervisor_stops_starts_the_old_release(repo, kg, tmp_path, monkeypatch):
    """An interrupt after the supervisor had stopped but before stop_supervisor()
    returned was outside the protected section."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)
    up = [True]
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"pid": 1, "reload": 1, "modules": []} if up[0]
                        else None)

    def stop():
        up[0] = False
        raise KeyboardInterrupt
    monkeypatch.setattr(kernelgod, "stop_supervisor", stop)
    with pytest.raises(KeyboardInterrupt):
        kernelgod.cmd_update(_args(p))
    assert (kg / "current").resolve() == b and not calls
    assert starts == [str(b / "repo/studio/cloud/selfhost/kernelgod.py")]


def test_ctrl_c_in_the_reload_of_a_store_too_big_to_snapshot_puts_the_old_release_back(
        repo, kg, tmp_path, monkeypatch):
    """With no stop (a store past the limit, or an empty one) nothing marked the update
    for recovery, so an interrupt during the reload left `current` on the new release."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    calls, starts = _supervised(monkeypatch)
    monkeypatch.setattr(installer, "snapshot_room", lambda home: (6e9, "it is 6.00 GB"))
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: pytest.fail("stopped for a store too big to copy"))

    def restart(*x, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(kernelgod, "restart_supervised", restart)
    with pytest.raises(KeyboardInterrupt):
        kernelgod.cmd_update(_args(p))
    assert (kg / "current").resolve() == b and (kg / "previous").resolve() == a
    assert starts == [str(b / "repo/studio/cloud/selfhost/kernelgod.py")]

def test_a_hot_update_copies_the_store_only_with_the_studio_stopped(repo, kg, tmp_path, monkeypatch):
    """A drained serve still answers requests, and a read may write, so the copy waits for the stop, and the start on
    the new release comes after it."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    seen = []
    _supervised(monkeypatch)
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: seen.append("stop") or 0)
    copy = installer.copy_tree
    monkeypatch.setattr(installer, "copy_tree", lambda *x, **k: seen.append("copy") or copy(*x, **k))
    monkeypatch.setattr(kernelgod, "restart_supervised", lambda *x, stopped=False, **k: (
        seen.append(("restart", stopped)) or ("a start", None)))
    assert kernelgod.cmd_update(_args(p)) == 0
    assert seen == ["stop", "copy", ("restart", True)]


def test_update_no_restart_takes_no_snapshot_of_the_live_store_and_says_so(repo, kg, tmp_path, monkeypatch, capsys):
    """--no-restart leaves the studio writing the store, so no copy of it is consistent. B's older snapshot goes, so
    no rollback offers it as the store B left, and A's stays, since nothing has seen the new release come up."""
    a, b, p = _with_rollback_snapshot(kg, repo, tmp_path)
    (kg / "snapshots" / b.name / "kscope").mkdir(parents=True)
    (kg / "snapshots" / b.name / "SNAPSHOT.json").write_text(json.dumps({"release": b.name, "at": 1}))
    _supervised(monkeypatch)
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: pytest.fail("stopped"))
    monkeypatch.setattr(installer, "copy_tree", lambda *x, **k: pytest.fail("copied a live store"))
    assert kernelgod.cmd_update(_args(p, no_restart=True)) == 0
    assert "no snapshot of the store: --no-restart" in capsys.readouterr().out
    assert (kg / "previous").resolve() == b and not (kg / "snapshots" / b.name).exists()
    assert (kg / "snapshots" / a.name / "kscope/work/a.cu").is_file()


def test_restart_supervised_starts_a_studio_the_update_stopped(kg, monkeypatch):
    """With no supervisor record left after the update's stop, it starts the new release rather than saying the
    studio is not running."""
    started = []
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    monkeypatch.setattr(kernelgod, "service_starting", lambda: False)
    monkeypatch.setattr(kernelgod.subprocess, "run", lambda argv, **kw: started.append(argv) or
                        SimpleNamespace(returncode=0))
    monkeypatch.setattr(kernelgod, "wait_ready", lambda limit_s, gone: "it did not answer")
    assert kernelgod.restart_supervised([], kg, "0" * 40, 1, True)[0] == "not running"
    how, why = kernelgod.restart_supervised([], kg, "0" * 40, 1, True, stopped=True)
    assert "stopped for the store's snapshot" in how and why == "it did not answer" and len(started) == 1



def test_restart_supervised_restarts_a_supervisor_with_a_pid_file_and_no_record_yet(kg, monkeypatch):
    """A background supervisor that has written its pid file but not yet its record is running: an update that took
    no snapshot (so did not stop it) restarts it and checks the new release, rather than calling it not running."""
    started = []
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    monkeypatch.setattr(kernelgod, "service_starting", lambda: False)
    monkeypatch.setattr(kernelgod, "running_pid", lambda: 4242)
    monkeypatch.setattr(kernelgod.subprocess, "run", lambda argv, **kw: started.append(argv) or
                        SimpleNamespace(returncode=0))
    monkeypatch.setattr(kernelgod, "wait_ready", lambda limit_s, gone: "it did not answer")
    how, why = kernelgod.restart_supervised([], kg, "0" * 40, 1, True)
    assert how != "not running" and "no supervisor record" in how and why == "it did not answer" and started


def test_recovery_says_the_failed_release_may_still_run_when_its_stop_fails(kg, monkeypatch, capsys):
    """With `current` left on the failed release, recovery stops what the restart brought up; a stop that fails
    leaves that release running, and recovery must not say the studio is stopped."""
    from _kg_update import _recover
    for rel in ("a", "b"):
        (kg / "releases" / rel).mkdir(parents=True)
    (kg / "current").symlink_to("releases/b")
    monkeypatch.setattr(installer, "relink", lambda link, target: (_ for _ in ()).throw(OSError(28, "disk full")))
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: 1)
    _recover(kg, "releases/a", None, True, True, {"down": False, "stopped": False, "restarted": True, "done": False})
    out = capsys.readouterr().out
    assert "may still be running" in out and "the studio is stopped" not in out

def test_a_pax_header_cannot_unpack_past_the_patch_limit(repo, tmp_path, monkeypatch):
    import gzip
    import tarfile
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    src, bomb = tmp_path / "p.tar.gz", tmp_path / "bomb.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], src)
    cap = 128 << 10                         # above the patch, which carries the applier's files (67 kB on 12-17)
    with tarfile.open(src) as tin, tarfile.open(bomb, "w:gz", format=tarfile.PAX_FORMAT) as tout:
        for m in tin:
            if m.name == hotupdate.MANIFEST:
                m.pax_headers = {"comment": "x" * (cap * 32)}
            tout.addfile(m, tin.extractfile(m) if m.isfile() else None)
    assert bomb.stat().st_size < cap and len(gzip.decompress(bomb.read_bytes())) > cap * 32
    assert hotupdate.Patch(src).target == t
    monkeypatch.setattr(hotupdate, "PATCH_MAX", cap * 4)    # well above the patch, well below its header
    assert hotupdate.Patch(src).target == t
    with pytest.raises(hotupdate.Refused, match="unpacks to over"):
        hotupdate.Patch(bomb)


def test_an_accepted_recipe_change_stays_recorded_after_a_hand_patch(repo, kg, tmp_path):
    _release(kg, repo.path, repo.base)
    inst = hotupdate.INSTALLER
    src = (repo.path / inst).read_text()
    first = _commit(repo.path, {inst: src.replace('"torchgraph", "studio/cloud")',
                                                  '"torchgraph", "studio/cloud", "extra")')}, "dirs")
    p1 = tmp_path / "p1.tar.gz"
    hotupdate.build(repo.path, first, [repo.base], p1, accept_recipe=True)
    h1 = kg / "releases" / hotupdate.prepare(kg, hotupdate.Patch(p1))["to"]
    installer.switch_current(kg, h1)
    accepted = hotupdate.record(h1)["hot"]["accepted"]
    fix = _commit(repo.path, {CODE: "X = 8\n"}, "the hand fix")
    (h1 / "repo" / CODE).unlink()
    (h1 / "repo" / CODE).write_text("X = 8\n")
    (h1 / installer.HAND_MARK).write_text("by hand\n")
    t = _commit(repo.path, {DATA: "b {}\n"}, "later")
    final = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t, first, fix, tmp=tmp_path))["to"]
    assert accepted and hotupdate.record(final)["hot"]["accepted"] == accepted


def test_a_child_started_again_drops_a_stamp_its_release_no_longer_gives(repo, kg, tmp_path):
    cur = _release(kg, repo.path, repo.base)
    log = tmp_path / "child.log"
    child = kernelgod.Child("c", [sys.executable, "-c", "import os; print(os.environ.get('KSCOPE_RELEASE_SHA'))"],
                            tmp_path, dict(kernelgod.release_stamps(kg / "current")), log)
    assert child.env["KSCOPE_RELEASE_SHA"] == repo.base
    (cur / installer.HAND_MARK).write_text("by hand\n")
    sup = object.__new__(kernelgod.Supervisor)
    sup.root = kg / "current"
    sup.serving, sup.rewrite_record = set(), None     # start_child names each release it starts in no record
    sup.start_child(child)
    assert child.proc.wait(timeout=30) == 0
    assert log.read_text().splitlines()[-1] == "None"


def test_a_seed_the_supervisor_runs_now_takes_a_restart_not_a_reload(kg, tmp_path, monkeypatch):
    store = kg / "data/kscope"
    store.mkdir(parents=True)
    (store / kernelgod.SEED_FAILED).write_text("{}")        # an earlier start's seed failed
    sup = object.__new__(kernelgod.Supervisor)
    sup.root, sup.data, sup.logs = kg / "current", store, kg / "logs"
    sup.env, sup.cfg = {}, {"cpu_only": True}
    sup.logs.mkdir()
    seen = []

    def run(argv, **kw):
        seen.append(json.loads((store / kernelgod.SEEDING).read_text())["pid"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(kernelgod.subprocess, "run", run)
    sup.seed()
    assert seen and set(seen) == {os.getpid()} and not (store / kernelgod.SEEDING).exists()
    # the retry runs now in supervisor 4321: a reload would wait it out, so the service restarts
    (store / kernelgod.SEEDING).write_text(json.dumps({"pid": 4321}))
    (store / kernelgod.SEEDED).unlink()
    (store / kernelgod.SEED_FAILED).write_text("{}")
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"pid": 4321, "reload": 1, "reloads": 0, "modules": []})
    monkeypatch.setattr(kernelgod.os, "kill", lambda *a: pytest.fail("signalled"))
    monkeypatch.setattr(kernelgod.subprocess, "run", lambda argv, **kw: SimpleNamespace(returncode=1))
    how, why = kernelgod.restart_supervised([], kg / "current", "0" * 40, 1, True)
    assert "still seeding" in how and "exited 1" in why


# --- and more ----------------------------------------------------------------------------------

def test_a_write_while_an_update_prepares_is_read_by_the_next_one(repo, kg, tmp_path, monkeypatch):
    _release(kg, repo.path, repo.base)
    t1 = _commit(repo.path, {CODE: "X = 2\n"}, "fix 1")
    real = installer.write_release_pth

    def write_through(rel):              # after the check of DATA, before the record: a hand fix
        with open(rel / "repo" / DATA, "w") as f:
            f.write("z {}\n")
        real(rel)
    monkeypatch.setattr(installer, "write_release_pth", write_through)
    h1 = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t1, repo.base, tmp=tmp_path))["to"]
    monkeypatch.setattr(installer, "write_release_pth", real)
    rec = hotupdate.record(h1)
    assert rec["installed"] <= rec["sealed"] and (h1 / "repo" / DATA).read_text() == "z {}\n"
    installer.switch_current(kg, h1)
    t2 = _commit(repo.path, {CODE: "X = 3\n"}, "fix 2")
    with pytest.raises(hotupdate.Refused, match="was written after the release was installed, so it was edited by hand"):
        hotupdate.prepare(kg, _patch(repo, t2, t1, tmp=tmp_path))


def test_the_same_patch_again_reads_a_file_written_since_its_update(repo, kg, tmp_path):
    _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    new = kg / "releases" / hotupdate.prepare(kg, patch)["to"]
    installer.switch_current(kg, new)
    assert hotupdate.prepare(kg, patch)["noop"]
    with open(new / "repo" / DATA, "w") as f:      # in place, as through any release that links it
        f.write("z {}\n")
    with pytest.raises(hotupdate.Refused, match=f"differs from {t[:10]} in 1 file"):
        hotupdate.prepare(kg, patch)


def test_a_sparse_member_is_refused_before_it_unpacks(tmp_path):
    import io
    import tarfile
    big = 4 << 20                     # what the member unpacks to, from 1 stored byte
    p = tmp_path / "sparse.tar.gz"
    with tarfile.open(p, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        raw = json.dumps({"format": hotupdate.FORMAT}).encode()
        m = tarfile.TarInfo(hotupdate.MANIFEST)
        m.size = len(raw)
        tf.addfile(m, io.BytesIO(raw))
        m = tarfile.TarInfo("files/asset.bin")
        m.size, m.pax_headers = 1, {"GNU.sparse.map": "0,1", "GNU.sparse.size": str(big)}
        tf.addfile(m, io.BytesIO(b"x"))
    assert p.stat().st_size < 4096
    with pytest.raises(hotupdate.Refused, match="sparse"):
        hotupdate.Patch(p)


def test_the_tutorial_offer_of_a_seeded_store_is_marked_as_a_seed(kg, monkeypatch):
    store = kg / "data/kscope"
    (store / "data").mkdir(parents=True)
    (store / kernelgod.SEEDED).write_text("{}")
    sup = object.__new__(kernelgod.Supervisor)
    sup.root, sup.data, sup.logs = kg / "current", store, kg / "logs"
    sup.env, sup.cfg = {}, {"cpu_only": True, "course_sources_only": True}
    sup.logs.mkdir()
    seen = []

    def run(argv, **kw):
        # argv[3]: `offered` reads the store's record, `offer` is the tutorial offer
        seen.append((argv[3], json.loads((store / kernelgod.SEEDING).read_text())["pid"]))
        return SimpleNamespace(returncode=1, stdout="", stderr="the reader's own words")
    monkeypatch.setattr(kernelgod.subprocess, "run", run)
    sup.seed()
    assert seen == [("offered", os.getpid()), ("offer", os.getpid())]
    assert not (store / kernelgod.SEEDING).exists()
    # a reader that fails says why in seed.log, rather than only counting as "not yet"
    assert "the reader's own words" in (sup.logs / "seed.log").read_text()


def test_a_hand_fix_written_through_a_shared_link_is_read_by_the_next_update(repo, kg, tmp_path):
    b = _release(kg, repo.path, repo.base)
    t1 = _commit(repo.path, {CODE: "X = 2\n"}, "fix 1")
    h1 = kg / "releases" / hotupdate.prepare(kg, _patch(repo, t1, repo.base, tmp=tmp_path))["to"]
    installer.switch_current(kg, h1)
    with open(h1 / "repo" / DATA, "w") as f:     # vim on a file with several links writes in place
        f.write("z {}\n")
    assert (b / "repo" / DATA).read_text() == "z {}\n"
    installer.switch_current(kg, b)              # back to the bundle, which shares the inode
    t2 = _commit(repo.path, {CODE: "X = 3\n"}, "fix 2")
    with pytest.raises(hotupdate.Refused, match=f"{DATA} in this release was written after the release"):
        hotupdate.prepare(kg, _patch(repo, t2, repo.base, tmp=tmp_path))


def test_a_release_name_for_a_base_and_a_missing_patch_are_refused_by_name(repo, tmp_path):
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    name = hotupdate.hot_name(repo.base, t, "cpu")[:40]
    with pytest.raises(hotupdate.Refused, match="not its directory name"):
        hotupdate.build(repo.path, t, [name], tmp_path / "p.tar.gz")
    with pytest.raises(hotupdate.Refused, match="cannot read the patch"):
        hotupdate.Patch(tmp_path / "none.tar.gz")


def test_a_linked_release_keeps_each_directorys_time_which_the_sched_stamp_binds(tmp_path):
    src = tmp_path / "rel"
    (src / "sched/slim").mkdir(parents=True)
    (src / "sched/slim/floors.zst").write_bytes(b"x")
    for d in (src / "sched/slim", src / "sched"):
        os.utime(d, ns=(1_767_225_600 * 10**9, 1_767_225_600 * 10**9))
    assert hotupdate.link_tree(src, tmp_path / "new") == 1
    for rel in ("sched", "sched/slim"):
        assert (tmp_path / "new" / rel).stat().st_mtime_ns == (src / rel).stat().st_mtime_ns


def test_a_negative_member_size_is_refused_before_tar_loops_on_it(tmp_path, monkeypatch):
    import io
    import tarfile
    p = tmp_path / "negative.tar.gz"
    with tarfile.open(p, "w:gz", format=tarfile.GNU_FORMAT) as tf:
        raw = json.dumps({"format": hotupdate.FORMAT}).encode()
        m = tarfile.TarInfo(hotupdate.MANIFEST)
        m.size = len(raw)
        tf.addfile(m, io.BytesIO(raw))
        m = tarfile.TarInfo("files/negative.py")
        m.size = -512
        tf.addfile(m)

    def old_block(self, count):
        # a tarfile from before it refused a negative count: the next header is this one again
        blocks, rest = divmod(count, tarfile.BLOCKSIZE)
        return (blocks + bool(rest)) * tarfile.BLOCKSIZE
    monkeypatch.setattr(tarfile.TarInfo, "_block", old_block)
    monkeypatch.setattr(hotupdate, "MEMBERS_MAX", 50)     # a loop ends at the member cap, not for ever
    with pytest.raises(hotupdate.Refused, match="'files/negative.py' with a negative size"):
        hotupdate.Patch(p)


def _member(name: str, data: bytes = b"", kind: bytes = b"0") -> bytes:
    import tarfile
    h = tarfile.TarInfo(name)
    h.type, h.size = kind, len(data)
    return h.tobuf(format=tarfile.GNU_FORMAT) + data + b"\0" * (-len(data) % 512)


def test_a_chain_of_long_name_headers_and_a_corrupt_deflate_are_refused_by_name(tmp_path):
    import gzip
    import io
    import tarfile
    # tar reads a chain of long-name headers by recursion before next() returns: 5 kB of them
    raw = _member(hotupdate.MANIFEST, json.dumps({"format": hotupdate.FORMAT}).encode())
    raw += _member("././@LongLink", b"files/x\0", tarfile.GNUTYPE_LONGNAME) * 1200
    raw += _member("files/x", b"x") + b"\0" * 1024
    p = tmp_path / "chain.tar.gz"
    p.write_bytes(gzip.compress(raw))
    assert p.stat().st_size < 10000
    with pytest.raises(hotupdate.Refused, match="not a readable tar"):
        hotupdate.Patch(p)
    # one flipped byte early in the deflate stream fails in zlib, not as a gzip error
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = os.urandom(200000)
        m = tarfile.TarInfo("files/a.bin")
        m.size = len(data)
        tf.addfile(m, io.BytesIO(data))
    bad = bytearray(buf.getvalue())
    bad[40] ^= 0xFF
    p.write_bytes(bad)
    with pytest.raises(hotupdate.Refused, match="not a gzip file"):
        hotupdate.Patch(p)


def test_a_patch_with_no_size_is_read_only_to_the_cap_and_never_waited_on_past_it(tmp_path, monkeypatch):
    cap = 1 << 20
    monkeypatch.setattr(hotupdate, "PATCH_MAX", cap)
    fifo = tmp_path / "patch.fifo"
    os.mkfifo(fifo)
    sent = []

    def send():
        try:
            with open(fifo, "wb") as w:
                for i in range(8):
                    w.write(b"x" * cap)
                    w.flush()
                    sent.append(i)
        except BrokenPipeError:
            pass
    writer = threading.Thread(target=send, daemon=True)
    writer.start()
    with pytest.raises(hotupdate.Refused, match="patch is over"):
        hotupdate.Patch(fifo)                               # a FIFO says size 0
    writer.join(timeout=10)
    assert not writer.is_alive() and len(sent) <= 3, f"read {len(sent)} MiB of a 1 MiB cap"
    # stdin past the cap with its writer still open: refused at once, not once the writer closes
    code = (f"import sys; sys.path.insert(0, {str(Path(hotupdate.__file__).parent)!r}); import hotupdate\n"
            f"hotupdate.PATCH_MAX = {cap}\n"
            "try:\n    hotupdate.Patch('-')\nexcept hotupdate.Refused:\n    sys.exit(7)\n")
    child = subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        try:
            child.stdin.write(b"x" * (cap + cap // 2))
            child.stdin.flush()
        except BrokenPipeError:
            pass                        # refused before it read all of it
        rc = child.wait(timeout=20)
    finally:
        child.kill()
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
        child.wait()
    assert rc == 7, child.stderr.read()


def test_a_release_whose_repo_is_a_link_is_never_written_through(repo, kg, tmp_path):
    old = _release(kg, repo.path, repo.base)
    shared = tmp_path / "elsewhere"
    shutil.move(old / "repo", shared)
    (old / "repo").symlink_to(shared)
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    patch = _patch(repo, t, repo.base, tmp=tmp_path)
    with pytest.raises(hotupdate.Refused, match="repo is not a directory of its own"):
        hotupdate.prepare(kg, patch)
    assert (shared / CODE).read_text() == "X = 1\n"


def test_files_no_commit_ships_such_as_the_first_seeds_work_are_carried_and_never_refuse(repo, kg, tmp_path):
    old = _release(kg, repo.path, repo.base)
    work = old / "repo/studio/kernelscope/work/gemm"   # the supervisor's first seed writes here
    work.mkdir(parents=True)
    (work / "orig.cubin").write_bytes(b"cubin")
    (work / ".salvage_cache.lock").write_bytes(b"")
    t = _commit(repo.path, {CODE: "X = 2\n"}, "fix")
    res = hotupdate.prepare(kg, _patch(repo, t, repo.base, tmp=tmp_path))
    assert (kg / "releases" / res["to"] / "repo/studio/kernelscope/work/gemm/orig.cubin").read_bytes() == b"cubin"


@pytest.mark.parametrize("bad", ["overflow", "mode", "stdin", "closed", "memory"])
def test_any_error_in_reading_a_patch_is_a_named_refusal(tmp_path, monkeypatch, bad):
    import gzip
    import tarfile
    man = {"format": hotupdate.FORMAT, "target": "1" * 40, "bases": ["2" * 40], "branches": [],
           "on_main": False, "carry": [], "deleted": [], "presets": {"parts": [], "paths": []},
           "shipped": {"a.py": [[] if bad == "mode" else "100644", "3" * 40, 0]}}
    raw = _member(hotupdate.MANIFEST, json.dumps(man).encode())
    if bad == "overflow":
        h = tarfile.TarInfo("././@LongLink")
        h.type, h.size = tarfile.GNUTYPE_LONGNAME, 1 << 80    # tarfile raises OverflowError on it
        raw += h.tobuf(format=tarfile.GNU_FORMAT)
    raw += b"\0" * 1024
    p = tmp_path / "bad.tar.gz"
    p.write_bytes(gzip.compress(raw))
    if bad == "stdin":
        monkeypatch.setattr(sys, "stdin", None)             # `cudaexplorer update - <&-`
        p = "-"
    if bad == "closed":
        import io
        closed = io.TextIOWrapper(io.BufferedReader(io.BytesIO(b"")))
        closed.close()
        monkeypatch.setattr(sys, "stdin", closed)
        p = "-"
    if bad == "memory":
        def no_memory(*a, **k):
            raise MemoryError
        monkeypatch.setattr(hotupdate.json, "loads", no_memory)
    want = {"stdin": "cannot read the patch from stdin", "closed": "cannot read the patch from stdin",
            "memory": "ran out of memory"}.get(bad, "malformed")
    with pytest.raises(hotupdate.Refused, match=want):
        hotupdate.Patch(p)


# A systemd user manager as far as kernelgod uses one: start, stop, restart, is-active, show and the
# journal, with Restart=on-failure (FAKE_SD_RESTART_S apart) and NRestarts. Each unit's service is
# FAKE_SD_SERVICE, run with the unit's name.
FAKE_SYSTEMCTL = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
SD = Path(os.environ["FAKE_SD"])
args = [a for a in sys.argv[1:] if a != "--user"]
cmd = args[0] if args else ""
def state(u):
    try:
        return json.loads((SD / f"{u}.json").read_text())
    except (OSError, ValueError):
        return {"ActiveState": "inactive", "SubState": "dead", "NRestarts": 0}
def put(u, **kw):
    t = SD / f"{u}.{os.getpid()}.tmp"
    t.write_text(json.dumps(dict(state(u), **kw)))
    t.replace(SD / f"{u}.json")
def live(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False
def stop(u):
    st = state(u)
    if live(st.get("manager") or 0):
        os.killpg(st["manager"], signal.SIGKILL)
    end = time.monotonic() + 10
    while (live(st.get("manager") or 0) or live(st.get("main") or 0)) and time.monotonic() < end:
        time.sleep(0.02)
    put(u, ActiveState="inactive", SubState="dead", manager=None, main=None)
if cmd == "show-environment":
    print("HOME=" + os.environ["HOME"])
elif cmd == "start":
    u = args[1]
    if not live(state(u).get("manager") or 0):
        p = subprocess.Popen([sys.executable, __file__, "manage", u], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.monotonic() + 30
        while state(u).get("manager") != p.pid:
            if time.monotonic() > end:
                sys.exit(f"{u}: its manager never started")
            time.sleep(0.01)
elif cmd == "manage":
    u, n, end = args[1], 0, time.monotonic() + 120      # a test killed midway leaves no loop behind
    with open(SD / f"{u}.log", "a") as log:
        while time.monotonic() < end:
            put(u, ActiveState="active", SubState="running", NRestarts=n, manager=os.getpid())
            main = subprocess.Popen([sys.executable, os.environ["FAKE_SD_SERVICE"], u], stdout=log, stderr=log)
            put(u, main=main.pid)
            code = main.wait()
            print(f"{u}: Main process exited, status={code}", file=log, flush=True)
            put(u, ActiveState="activating", SubState="auto-restart")
            time.sleep(float(os.environ["FAKE_SD_RESTART_S"]))
            n += 1
elif cmd == "stop":
    stop(args[1])
elif cmd == "is-active":
    st = state(args[-1])["ActiveState"]
    print(st)
    sys.exit(0 if st == "active" else 3)
elif cmd == "show":
    st = state(args[1])
    for a in args[2:]:
        k = a.split("=", 1)[1]
        print(f"{k}={st.get(k, '')}")
elif cmd == "journalctl":
    lines = (SD / f"{args[args.index('-u') + 1]}.log").read_text().splitlines()
    print("\n".join(lines[-int(args[args.index('-n') + 1]):]))
'''

# The supervisor's stand-in: it runs the release ``current`` names, which crashes at start when CODE
# says so (as an earlier did), starts slowly but well when it says slow, and else is ready at once.
FAKE_SERVICE = f'''
import os, sys, time
from pathlib import Path
kg = Path(os.environ["KG_HOME"])
rel = (kg / "current").resolve()
how = (rel / "repo/{CODE}").read_text()
if "crash" in how:
    print("Traceback (most recent call last):", file=sys.stderr)
    print("UnboundLocalError: cannot access local variable 'operator_paths'", file=sys.stderr, flush=True)
    sys.exit(1)
if "slow" in how:
    time.sleep(3)
(kg / "run").mkdir(exist_ok=True)
(kg / f"run/{{sys.argv[1]}}.up").write_text(f"{{os.getpid()}} {{rel.name}}")
time.sleep(120)
'''


def _up(kg: Path) -> "str | None":
    """The release the supervisor unit's stand-in says it serves, while that process still runs."""
    try:
        pid, name = (kg / f"run/{kernelgod.UNIT}.up").read_text().split()
        alive = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError):
        return None
    return name if alive else None


@pytest.fixture
def fake_systemd(kg, tmp_path, monkeypatch):
    sd, bin_ = tmp_path / "sd", tmp_path / "sdbin"
    sd.mkdir()
    bin_.mkdir()
    (sd / "systemctl.py").write_text(FAKE_SYSTEMCTL)
    (sd / "service.py").write_text(FAKE_SERVICE)
    for name, run in (("systemctl", f'exec {sys.executable} {sd}/systemctl.py "$@"'),
                      ("journalctl", f'exec {sys.executable} {sd}/systemctl.py journalctl "$@"'),
                      ("loginctl", "exit 0")):
        (bin_ / name).write_text(f"#!/bin/sh\n{run}\n")
        (bin_ / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SD", str(sd))
    monkeypatch.setenv("FAKE_SD_SERVICE", str(sd / "service.py"))
    monkeypatch.setenv("FAKE_SD_RESTART_S", "1")
    monkeypatch.delenv("KG_NO_SYSTEMD", raising=False)
    yield sd
    for st in sd.glob("*.json"):
        subprocess.run(["systemctl", "--user", "stop", st.name[:-len(".json")]])


@pytest.mark.linux
@pytest.mark.tree_scan
def test_an_update_to_a_build_that_exits_at_start_rolls_back_in_seconds_and_a_slow_healthy_one_is_kept(
        repo, kg, tmp_path, monkeypatch, capsys, fake_systemd):
    # the readiness checks and the serve's commit, as the running stand-in answers them
    unit = kernelgod.UNIT
    monkeypatch.setattr(kernelgod, "check_ports", lambda *a: None)
    monkeypatch.setattr(kernelgod, "not_ready", lambda *a: [])
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"door_id": "d", "pid": 0} if _up(kg) else None)
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: (
        hotupdate.identity(kg / "releases" / name)["code_commit"] if (name := _up(kg)) else None))
    monkeypatch.setattr(kernelgod, "START_WAIT_S", 60)       # a regression fails here, not after 15 minutes
    real_run, starts = subprocess.run, []

    def run(argv, **kw):                  # a release's own `cudaexplorer start` is this code, run here
        if argv[-1:] == ["start"] and str(argv[1]).endswith("selfhost/kernelgod.py"):
            starts.append(Path(argv[1]).parents[4].name)
            return SimpleNamespace(returncode=kernelgod.main(["start"]))
        return real_run(argv, **kw)
    monkeypatch.setattr(kernelgod.subprocess, "run", run)
    old = _release(kg, repo.path, repo.base)
    assert kernelgod.main(["start"]) == 0 and _up(kg) == old.name

    bad = _commit(repo.path, {CODE: "X = 'crash'\n"}, "a supervisor that dies at start")
    p = tmp_path / "bad.tar.gz"
    hotupdate.build(repo.path, bad, [repo.base], p)
    t0 = time.monotonic()
    assert kernelgod.cmd_update(_args(p, ready_s=60, no_systemd=False)) == 1
    took = time.monotonic() - t0
    out = capsys.readouterr().out
    assert took < 30, out
    assert f"{unit} exited before it answered" in out and "UnboundLocalError" in out
    assert (kg / "current").resolve() == old.resolve() and _up(kg) == old.name
    assert starts == [hotupdate.hot_name(repo.base, bad, "cpu"), old.name]

    slow = _commit(repo.path, {CODE: "X = 'slow'\n"}, "a supervisor that starts slowly")
    p = tmp_path / "slow.tar.gz"
    hotupdate.build(repo.path, slow, [repo.base], p)
    t0 = time.monotonic()
    assert kernelgod.cmd_update(_args(p, ready_s=60, no_systemd=False)) == 0
    assert time.monotonic() - t0 >= 3                         # three restart intervals, waited out
    new = kg / "releases" / hotupdate.hot_name(repo.base, slow, "cpu")
    assert (kg / "current").resolve() == new.resolve() and _up(kg) == new.name
    assert "exited before it answered" not in capsys.readouterr().out


# --- the Landlock floor of personal retention ---------------------------------------------------

PROBE = "studio/kernelscope/src/lineinfo_split/serve/landlock_probe.py"


def _fake_probe(abi: "int | None") -> str:
    """The real probe with the host's ABI faked, so its own floor and wording decide; None crashes."""
    if abi is None:
        return "raise RuntimeError('ctypes is broken')\n"
    return (f"import sys\nsys.path.insert(0, {str((REPO / PROBE).parent)!r})\nimport landlock_probe\n"
            f"landlock_probe.abi = lambda: {abi}\nsys.exit(landlock_probe.main())\n")


@pytest.mark.linux
@pytest.mark.parametrize("abi, retention, refused", [
    (4, "personal", "personal_landlock_unavailable: personal retention needs Landlock ABI 6"),
    (None, "personal", "personal_landlock_unavailable: the Landlock probe of rel exited 1 without a verdict"),
    (6, "personal", None), (4, "shared", None), ("none", "personal", None)])
def test_a_personal_release_below_its_landlock_floor_refuses_before_the_switch(tmp_path, abi, retention, refused):
    rel = tmp_path / "rel"
    if abi != "none":                              # a release from before the probe has no floor
        (rel / installer.LANDLOCK_PROBE).parent.mkdir(parents=True)
        (rel / installer.LANDLOCK_PROBE).write_text(_fake_probe(abi))
    if refused is None:
        installer.check_landlock(rel, retention)
    else:
        with pytest.raises(installer.Refused, match=refused) as e:
            installer.check_landlock(rel, retention)
        assert "--retention shared --page-only" in str(e.value), e.value      # the way out


@pytest.mark.linux
@pytest.mark.parametrize("settings", [{"retention": "personal"}, {}])
def test_a_personal_hot_update_below_the_new_releases_landlock_floor_switches_nothing(
        repo, kg, tmp_path, capsys, settings):
    """An install.json that records no retention runs the default, personal, so its hot update is held to the
    floor too (it was read as shared)."""
    old = _release(kg, repo.path, repo.base)
    t = _commit(repo.path, {CODE: "X = 2\n", PROBE: _fake_probe(4)}, "fix, with the floor")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps(settings))
    assert kernelgod.cmd_update(_args(p)) == 1
    assert "personal_landlock_unavailable" in capsys.readouterr().err
    assert (kg / "current").resolve() == old.resolve() and not (kg / "previous").is_symlink()


# --- the fast-load bake of a hot release ---------------------------------------------------

def _fix(repo, kg, tmp_path) -> "tuple[Path, Path, Path]":
    """The current release, with a scheduler bundle folder as a real one has, and a patch to a fix:
    (that release, the patch, the new release's path). install.json is a cpu-only install's, so the
    bake's arch is installer.CPU_ARCH."""
    old = _release(kg, repo.path, repo.base)
    (old / "sched").mkdir()
    # the fix ships the bake's script, which a release from before the bake lacks (kernelgod.bake_release)
    t = _commit(repo.path, {CODE: "X = 2\n", kernelgod.FASTLOAD_BAKE_SCRIPT.removeprefix("repo/"): "# the bake\n"},
                "fix")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps({"cpu_only": True}))
    return old, p, kg / "releases" / hotupdate.hot_name(repo.base, t, "cpu")


def test_an_update_bakes_the_new_release_by_its_own_cli_before_its_switch_and_goes_on_when_the_bake_fails(
        repo, kg, tmp_path, bakes, monkeypatch):
    """The update bakes the new release's fast-load cache through that release's CLI while `current` still names
    the old release; a bake that fails (its CLI said why) leaves no mark, and the update switches all the same."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    assert kernelgod.cmd_update(_args(p)) == 0
    assert bakes.calls == [(new.name, installer.CPU_ARCH, str(old.resolve()))]
    # this release has no CLI to list --guests (as one from before the guests' folder would not), so none is named
    assert bakes.guests == [None]
    assert (kg / "current").resolve() == new.resolve() and calls[-1][0] == new.name
    assert not (new / hotupdate.BAKED_MARK).exists()


def test_bake_only_builds_and_bakes_and_the_update_after_it_keeps_both_and_restarts_at_once(
        repo, kg, tmp_path, bakes, monkeypatch, capsys):
    """A release window: `cudaexplorer update --bake-only` builds the release and bakes it before any page counts
    down, switching nothing; the same update after the countdown keeps that release, checked unchanged, with what
    its bake wrote, and does not bake again, so its restart follows at once."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    bakes.ok = True
    monkeypatch.setattr(kernelgod, "bake_takes_guests", lambda rel: True)
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    assert (kg / "current").resolve() == old.resolve() and not calls and len(bakes.calls) == 1
    # named either way, since the new release's command makes a folder for a release not yet current only when told
    assert bakes.guests == [False]                                   # visitors do not build here
    assert json.loads((new / hotupdate.BAKED_MARK).read_text())["arch"] == installer.CPU_ARCH
    note = json.loads((new / hotupdate.PREPARED_MARK).read_text())["pch"]     # the header set's note, for the keep
    assert isinstance(note, str) and note, note
    baked = new / f"sched/_fastload/tables-{installer.CPU_ARCH}-baked.pkl"
    fixed = os.stat(new / "repo" / CODE).st_ino
    capsys.readouterr()
    assert kernelgod.cmd_update(_args(p)) == 0
    out = capsys.readouterr().out
    assert "kept as an earlier run built it" in out and "done before the switch was due" in out, out
    assert "guests' folder is not complete" not in out, out     # visitors do not build here, so it needs no folder
    assert f"the run that built it said: {note}" in out, out  # the header set the kept release carries
    assert len(bakes.calls) == 1 and os.stat(new / "repo" / CODE).st_ino == fixed
    assert baked.read_bytes() == b"baked"
    assert (kg / "current").resolve() == new.resolve() and calls[-1][0] == new.name


@pytest.mark.parametrize("change", ["an entry removed", "an entry replaced", "another arch"])
def test_a_kept_release_whose_bake_does_not_stand_is_baked_again(repo, kg, tmp_path, bakes, monkeypatch, capsys,
                                                                  change):
    """A kept release is not baked again only while its cache holds what its bake left (hotupdate.cache_stamp) for
    the serve's arch: a retention sweep that removed an entry, an entry written again, or a mark of another arch sends
    the update after the countdown to bake it again, so its first serve does not build cold."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    bakes.ok = True
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    baked, mark = new / f"sched/_fastload/tables-{installer.CPU_ARCH}-baked.pkl", new / hotupdate.BAKED_MARK
    if change == "an entry removed":
        baked.unlink()
    elif change == "an entry replaced":
        (new / "sched/_fastload/.tmp").write_bytes(b"baked")
        os.replace(new / "sched/_fastload/.tmp", baked)
    else:
        mark.write_text(json.dumps(dict(json.loads(mark.read_text()), arch="sm_00")))
    capsys.readouterr()
    assert kernelgod.cmd_update(_args(p)) == 0
    out = capsys.readouterr().out
    assert "kept as an earlier run built it" in out and "so it is baked again" in out, out
    assert len(bakes.calls) == 2 and (kg / "current").resolve() == new.resolve()


def test_a_kept_release_whose_guests_folder_is_not_complete_is_baked_again_only_before_the_countdown(
        repo, kg, tmp_path, bakes, monkeypatch, capsys):
    """Where visitors build, a guests' bake that failed leaves the folder writable without failing the release's own
    bake. Another `--bake-only` run, which comes before any page counts down, bakes the kept release again for it. The
    update after the countdown does not, because that bake (the release's own again, then the folder's) would hold the
    switch for up to FASTLOAD_BAKE_S: it switches at once, and the release serves without the folder."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    bakes.ok = True
    monkeypatch.setattr(kernelgod, "bake_takes_guests", lambda rel: True)
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    monkeypatch.setattr(kernelgod, "previews_build", lambda cfg: True)
    (new / installer.GUEST_SCHED).mkdir()            # writable: its bake did not finish
    capsys.readouterr()
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    out = capsys.readouterr().out
    assert "kept as an earlier run built it" in out, out
    assert "left the guests' folder not complete, so it is baked again" in out, out
    assert len(bakes.calls) == 2 and (kg / "current").resolve() == old.resolve() and not calls
    assert bakes.guests == [False, True]                             # visitors build from the second run on
    assert kernelgod.cmd_update(_args(p)) == 0
    out = capsys.readouterr().out
    assert "its guests' folder is not complete, and baking it now would hold the switch" in out, out
    assert len(bakes.calls) == 2 and (kg / "current").resolve() == new.resolve() and calls[-1][0] == new.name


def test_bake_only_goes_on_for_a_release_from_before_the_bake(repo, kg, tmp_path, bakes, monkeypatch, capsys):
    """A target with no bake script (a revert of the bake, say) has nothing to bake, so the release window's
    `--bake-only` step succeeds without a bake and the window can still ship it."""
    old = _release(kg, repo.path, repo.base)
    (old / "sched").mkdir()
    t = _commit(repo.path, {CODE: "X = 3\n"}, "a fix from before the bake")
    p = tmp_path / "p.tar.gz"
    hotupdate.build(repo.path, t, [repo.base], p)
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps({"cpu_only": True}))
    calls, _starts = _supervised(monkeypatch)
    bakes.ok = True
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    assert "as it predates the bake, so it is not baked" in capsys.readouterr().out
    assert not bakes.calls and not calls and (kg / "current").resolve() == old.resolve()


def test_an_update_with_verify_all_builds_a_prepared_release_again(repo, kg, tmp_path, bakes, monkeypatch, capsys):
    """--verify-all checks every shipped file by content, which only a fresh build does, so it never keeps a release
    an earlier run prepared."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    bakes.ok = True
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    capsys.readouterr()
    assert kernelgod.cmd_update(_args(p, verify_all=True)) == 0
    out = capsys.readouterr().out
    assert f"{new.name[:12]}, which an earlier run built, is built again: --verify-all checks every file" in out, out
    assert len(bakes.calls) == 2 and (kg / "current").resolve() == new.resolve()


def test_bake_only_switches_nothing_and_fails_when_the_bake_fails(repo, kg, tmp_path, bakes, monkeypatch, capsys):
    """A release window stops before its notice on a bake that did not finish, so nothing a person sees changes."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 1
    assert "the fast-load bake did not finish, so nothing was switched" in capsys.readouterr().out
    assert (kg / "current").resolve() == old.resolve() and not calls
    assert not (new / hotupdate.BAKED_MARK).exists()


@pytest.mark.parametrize("change, why", [
    ("new", "its own tree changed since it was built"),
    ("current", "the current release's tree changed since it was built"),
])
def test_a_prepared_release_that_changed_since_is_built_and_baked_again(
        repo, kg, tmp_path, bakes, monkeypatch, capsys, change, why):
    """The update keeps a release an earlier run prepared only when neither it nor the current release changed
    since (hotupdate.still_prepared): a file added to either is enough to build it again, without what is not the
    patch's, and to bake it again before the switch."""
    old, p, new = _fix(repo, kg, tmp_path)
    calls, _starts = _supervised(monkeypatch)
    bakes.ok = True
    assert kernelgod.cmd_update(_args(p, bake_only=True)) == 0
    added = (new if change == "new" else old) / "bin/added-by-hand"
    added.write_bytes(b"x")
    capsys.readouterr()
    assert kernelgod.cmd_update(_args(p)) == 0
    out = capsys.readouterr().out
    assert f"cudaexplorer update: {new.name[:12]}, which an earlier run built, is built again: {why}" in out, out
    assert len(bakes.calls) == 2 and (kg / "current").resolve() == new.resolve()
    assert (new / "bin/added-by-hand").exists() == (change == "current")


def test_a_trees_stamp_moves_with_each_file_but_the_cache_the_run_marks_and_bytecode(tmp_path):
    """hotupdate.tree_stamp: what a run of the release writes later (its fast-load cache, a run's markers, bytecode)
    leaves it as it was; a file added, written in place, replaced or relinked moves it."""
    rel = tmp_path / "rel"
    (rel / "repo/pkg").mkdir(parents=True)
    (rel / "repo/pkg/a.py").write_text("A = 1\n")
    (rel / "repo/pkg/link").symlink_to("a.py")
    (rel / "sched/_fastload").mkdir(parents=True)
    (rel / ".complete").write_text("{}")
    first = hotupdate.tree_stamp(rel)
    (rel / "sched/_fastload/tables-x.pkl").write_bytes(b"x")
    (rel / "repo/pkg/__pycache__").mkdir()
    (rel / "repo/pkg/__pycache__/a.cpython-312.pyc").write_bytes(b"pyc")
    for m in hotupdate.RUN_MARKS:
        (rel / m).write_text("{}")
    assert hotupdate.tree_stamp(rel) == first

    def replaced():
        (rel / "repo/pkg/b").write_text("A = 1\n")
        os.replace(rel / "repo/pkg/b", rel / "repo/pkg/a.py")
    def same_size_and_time():
        # in place with its size and its mtime kept: only its ctime moves, which no write can set back. A file's
        # times come from a coarse clock, so the write waits for its next tick
        a = rel / "repo/pkg/a.py"
        st = os.stat(a)
        time.sleep(0.05)
        a.write_text(a.read_text().replace("A", "B"))
        os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns))
    for change in (lambda: (rel / "repo/pkg/b.py").write_text(""),
                   lambda: (rel / "repo/pkg/a.py").write_text("A = 22\n"),     # in place: its size
                   same_size_and_time,
                   replaced,
                   lambda: (rel / "repo/pkg/link").unlink() or (rel / "repo/pkg/link").symlink_to("b.py"),
                   lambda: (rel / installer.HAND_MARK).write_text("")):
        before = hotupdate.tree_stamp(rel)
        change()
        assert hotupdate.tree_stamp(rel) != before


def test_a_hot_release_leaves_the_answer_stores_out_and_links_the_rest_of_the_fastload_cache(tmp_path):
    """a new release reuses the old release's fast-load entries through hard links. An answers file is
    appended in place (rowrw._Store.add), and its key names the old release's own trees (rowrw._inputs), so it is
    left out: the new release could never read it, and an answer it appends never reaches the old release's file,
    which a rollback runs again. A lock file is left out, so the new release's bake and the old serve each take
    their own; and the old release's markers stay its own."""
    old, new = tmp_path / "old", tmp_path / "new"
    fl = old / "sched/_fastload"
    fl.mkdir(parents=True)
    (fl / "tables-sm_120a-abc.pkl").write_bytes(b"tables")
    (fl / "rowrw-abc-def.jsonl").write_bytes(b'"key"\n{"base": null}\n')
    (fl / ".rowrw-ev.lock").write_bytes(b"")
    (fl / ".sweep.lock").write_bytes(b"")
    (old / "repo").mkdir()
    (old / "repo/answers.jsonl").write_bytes(b"not the cache's\n")
    (old / "repo/a.lock").write_bytes(b"not the cache's either\n")
    for m in hotupdate.MARKERS:
        (old / m).write_text("{}")
    hotupdate.link_tree(old, new)
    same = lambda rel: os.stat(old / rel).st_ino == os.stat(new / rel).st_ino     # noqa: E731
    assert same("sched/_fastload/tables-sm_120a-abc.pkl") and same("repo/answers.jsonl") and same("repo/a.lock")
    assert not (new / "sched/_fastload/rowrw-abc-def.jsonl").exists()
    assert not (new / "sched/_fastload/.rowrw-ev.lock").exists() and not (new / "sched/_fastload/.sweep.lock").exists()
    assert not any((new / m).exists() for m in hotupdate.MARKERS)


def test_a_hot_release_links_the_guests_folder_and_leaves_it_writable_until_its_own_bake(tmp_path):
    """The guests' scheduler folder, which a release's bake leaves read-only (kernelgod.py:bake_guest_sched), comes
    along as the bundle's fast-load cache does: its entries are linked, and its answer stores and locks are left out.
    The new release's folder is writable, so the guest serve reads it only once that release's own bake has checked
    it, and the old release's stays read-only. tree_stamp leaves the folder out, as a run writes it after prepare,
    and cache_stamp counts its entries, so a kept release whose folder changed is baked again."""
    old, new = tmp_path / "old", tmp_path / "new"
    gs, ng = old / hotupdate.GUEST_SCHED, new / hotupdate.GUEST_SCHED
    gs.mkdir(parents=True)
    for name, data in (("tables-sm_89-abc.pkl", b"tables"), ("rowrw-abc-def.jsonl", b'"key"\n'),
                       (".rowrw-ev.lock", b"")):
        (gs / name).write_bytes(data)
        (gs / name).chmod(0o444)
    gs.chmod(0o555)
    try:
        hotupdate.link_tree(old, new)
        assert os.stat(gs / "tables-sm_89-abc.pkl").st_ino == os.stat(ng / "tables-sm_89-abc.pkl").st_ino
        assert sorted(p.name for p in ng.iterdir()) == ["tables-sm_89-abc.pkl"]
        assert (os.stat(ng).st_mode & 0o777, os.stat(gs).st_mode & 0o777) == (0o755, 0o555)
        tree, cache = hotupdate.tree_stamp(new), hotupdate.cache_stamp(new)
        (ng / "tables-sm_90a-abc.pkl").write_bytes(b"baked")
        assert hotupdate.tree_stamp(new) == tree and hotupdate.cache_stamp(new) != cache
    finally:
        gs.chmod(0o755)                         # so that tmp_path can be removed


@pytest.mark.parametrize("flips", [0, 1, 4, 5])
def test_a_written_file_that_reads_back_other_than_the_patch_is_written_again_up_to_five_times(tmp_path, monkeypatch,
                                                                                                capsys, flips):
    """Public 26: one bit of a file the install wrote flipped on its way to the disk. A hot update reads each file it
    writes back as git would record it: one that differs is written again, up to installer.REWRITE_TRIES (5) writes,
    and one that still differs refuses, so the update switches nothing."""
    data = b"def f():\n    return 1\n"
    blob = hotupdate.blob_id(data)
    real, writes = hotupdate._replace, []

    def replace_and_flip(dst, raw, mode):
        real(dst, raw, mode)
        writes.append(1)
        if len(writes) <= flips:
            flipped = bytearray(raw)
            flipped[len(raw) // 2] ^= 0x04
            dst.write_bytes(bytes(flipped))
    monkeypatch.setattr(hotupdate, "_replace", replace_and_flip)
    dst = tmp_path / "repo/core/x.py"
    dst.parent.mkdir(parents=True)
    if flips < installer.REWRITE_TRIES:
        hotupdate.write_checked(dst, "core/x.py", "100644", data, blob)
        assert dst.read_bytes() == data and len(writes) == flips + 1
        out = capsys.readouterr().out
        assert out.count("core/x.py read back as blob") == flips, out
    else:
        with pytest.raises(hotupdate.Refused, match=r"core/x\.py still read back as other bytes than the patch's after "
                                                    r"5 writes.*nothing was switched"):
            hotupdate.write_checked(dst, "core/x.py", "100644", data, blob)
        assert len(writes) == 5
