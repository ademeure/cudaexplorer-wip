"""The self-host installer's pieces (studio/cloud/selfhost, docs/self-hosting.md): the
bundle is read only by digest, secrets land in mode-600 files and never in output or argv, the
published install.sh carries the tree's installer, the supervisor's children get the safe, pinned
env, every start passes the same readiness checks, and an install changes the running service
only after its smoke passed, upgrades and rolls back with a snapshot, and uninstalls only what it
made."""
import base64
import calendar
import contextlib
import gzip
import hashlib
import hmac
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CLOUD = REPO / "studio/cloud"
SELFHOST = CLOUD / "selfhost"

import build_bundle                                   # noqa: E402
import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402

A, B, C = "a" * 40, "b" * 40, "c" * 40


def _layer(files: dict) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tf:
        for name, data in files.items():
            if isinstance(data, tarfile.TarInfo):
                tf.addfile(data)
                continue
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), mtime=0)


def _layout(tmp: Path, layers: dict, name: str = "layout") -> Path:
    out = tmp / name
    blobs = out / "blobs/sha256"
    blobs.mkdir(parents=True)
    descs = []
    for lname, data in layers.items():
        dg = hashlib.sha256(data).hexdigest()
        (blobs / dg).write_bytes(data)
        descs.append({"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip", "digest": f"sha256:{dg}",
                      "size": len(data), "annotations": {installer.LAYER_KEY: lname}})
    m = json.dumps({"schemaVersion": 2, "layers": descs}).encode()
    mdg = hashlib.sha256(m).hexdigest()
    (blobs / mdg).write_bytes(m)
    (out / "index.json").write_text(json.dumps({"manifests": [{"digest": f"sha256:{mdg}"}]}))
    return out


def _bundle(tmp: Path, commit: str, *, gpu: bool = False, reference_builder: bytes = b"",
            corpus=(), corpus_files=None) -> Path:
    """A local OCI layout like build_bundle.py's. Its tree carries the real kernelgod.py and
    installer.py, so the release's own CLI runs its stop, status and uninstall for real."""
    info = {"format": installer.FORMAT, "commit": commit, "arches": ["sm_90a", "sm_120a"],
            "python": "3.12", "glibc_needed": None, "stubs": gpu}
    if corpus:
        info["corpus_arches"] = list(corpus)
        if corpus_files is None:
            corpus_files = {f"corpus/{a}/{name}": b"{}" for a in corpus
                            for name in ("meta.json", "kernels.jsonl", "search.v3")}
    lock = {"lock/BUNDLE.json": json.dumps(info).encode(), "lock/studio.txt": b"",
            "lock/nvidia.txt": b"", "lock/gcc.txt": b""}
    if gpu:
        lock['lock/gpu.txt'] = b''
    tree = {f"repo/studio/cloud/selfhost/{n}": (SELFHOST / n).read_bytes()
            for n in ("kernelgod.py", "installer.py", "hotupdate.py", "_installer_ops.py", "_kg_common.py", "_kg_proc.py",
                      "_kg_supervisor.py", "_kg_service.py", "_kg_admin.py", "_kg_activity.py", "_kg_update.py",
                      "scrub.py")}
    # the storage layout the real tree declares (installer.py:release_layout reads it)
    tree["repo/studio/kernelscope/src/lineinfo_split/items/__init__.py"] = (
        f'LAYOUT = "{installer.STORE_LAYOUT}"\n'.encode())
    if reference_builder:
        tree["repo/studio/kernelscope/src/lineinfo_split/inline_sass/reference_file.py"] = reference_builder
        tree["repo/core/rsi_core/sass_reference.py"] = (REPO / "core/rsi_core/sass_reference.py").read_bytes()
    # the door, and what kernelgod.py imports: the registry, the door's snapshots, the invites
    # and logins files that door_backup.py reads and, for a preview, door_preview.py
    for n in ("frontdoor.py", "_frontdoor_admin.py", "_frontdoor_auth.py", "_frontdoor_consts.py",
              "_frontdoor_http.py", "_frontdoor_pages.py", "_frontdoor_preview.py",
              "_frontdoor_proxy.py", "_frontdoor_server.py", "_frontdoor_signup.py",
              "_frontdoor_tokens.py", "door_people.py", "door_backup.py",
              "door_invites.py", "door_logins.py", "door_peer.py", "door_preview.py"):
        tree[f"repo/studio/cloud/{n}"] = (CLOUD / n).read_bytes()
    return _layout(tmp, {"lock": _layer(lock), "tree": _layer(tree),
                         "bin": _layer({"bin/zstd": b"x", **({"bin/corpus-index": b"helper"} if corpus else {})}),
                         "sched": _layer({"sched/x": b"1"}),
                         **({"corpus": _layer(corpus_files)} if corpus else {}),
                         "schemas": _layer({"repo/sass-isa/schemas/sm_90a/schema.json": b"{}"}),
                         **({'stubs': _layer({'stubs/proof': b'',
                             'repo/studio/kernelbox/python/kernelbox/_torch_stubs.py': b'# stand-in\n'})}
                            if gpu else {})},
                   name=f"layout-{commit[:6]}")


def _fake_uv(tmp: Path) -> Path:
    """uv's calls in build_release: `venv` makes a python that runs this test's interpreter, and a
    site-packages directory, `pip sync` of an empty lock has nothing to do, and `--version` says it is
    a fake."""
    uv = tmp / "fake-uv"
    uv.write_text(f"""#!{sys.executable}
import os, sys
a = sys.argv[1:]
if a[0] == "venv":
    os.makedirs(a[-1] + "/bin", exist_ok=True)
    os.makedirs(a[-1] + "/lib/python3.12/site-packages", exist_ok=True)
    p = a[-1] + "/bin/python"
    with open(p, "w") as f:
        f.write('#!/bin/sh\\nexec {sys.executable} "$@"\\n')
    os.chmod(p, 0o755)
elif a == ["--version"]:
    print("uv 0.0.0 (fake)")
elif a[:2] != ["pip", "sync"]:
    sys.exit("fake uv: " + " ".join(a))
""")
    uv.chmod(0o755)
    return uv


def _reserved_port(holders: list) -> int:
    """A door port that stays free for the installer while the test runs, on a shared, busy box.

    installer.free_port() returns a port the kernel may hand to another program at once, and a test
    that reruns the installer on one --port saw it taken between two installs. Here a socket
    bound with SO_REUSEADDR, and never listening, holds the port: the kernel gives it to no other
    bind(0) or connect(), and no other bind without SO_REUSEADDR, while installer.port_taken, which
    binds with SO_REUSEADDR as our servers do, still reads it as free."""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    holders.append(s)
    return s.getsockname()[1]


@pytest.fixture
def box(tmp_path, monkeypatch, request):
    """A user's HOME, with the slow parts of an install stubbed at their function boundary:
    the box check, NVIDIA's wheels, the compiler, the smoke, the fast-load bake, the start and the sign-in code.
    Everything else runs: the layers, the venv, the switch, and the release's own CLI.
    ``box.port()`` is a door port held for the test (_reserved_port)."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    for k in ("XDG_CONFIG_HOME", "KG_HOME", "KG_BUNDLE", "KG_EPHEMERAL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KG_NO_SYSTEMD", "1")
    holders = []
    request.addfinalizer(lambda: [s.close() for s in holders])
    # a box that runs a real install holds the default port, which a test never needs
    monkeypatch.setattr(installer, "DEFAULT_PORT", _reserved_port(holders))
    monkeypatch.setattr(installer, "check_box", lambda cpu_only, home: {"glibc": "2.39", "disk_free_gb": 100.0})
    # and its kernel: the Landlock floor personal retention needs (check_kernel)
    monkeypatch.setattr(installer, "landlock_abi", lambda: installer.PERSONAL_LANDLOCK_ABI)
    monkeypatch.setattr(installer, "build_cuda", lambda rel, uv: (rel / "cuda/bin").mkdir(parents=True))
    monkeypatch.setattr(installer, "build_import_ptxas", lambda rel, toolchains: "import ptxas: a stub")
    monkeypatch.setattr(installer, "build_compiler", lambda *a, **k: "the host's g++ (a stub)")
    st = SimpleNamespace(home=h, kg=h / ".local/share/cudaexplorer", cfg=h / ".config/cudaexplorer",
                         calls=[], smoke_fails=False, uv=_fake_uv(tmp_path),
                         port=lambda: _reserved_port(holders))

    def smoke(rel, env, cpu_only, arch, retention=None, guests_kbox=None, page_only=None, undated=None, preview=None):
        st.calls.append(("smoke", rel.name, cpu_only, arch))
        st.smoked_preview = preview
        st.smoked_retention, st.smoked_guests_kbox, st.smoked_page_only = retention, guests_kbox, page_only
        if st.smoke_fails:
            raise installer.Refused("cudaexplorer smoke failed (a stub)")
    monkeypatch.setattr(installer, "smoke", smoke)
    # test_selfhost_fastload_bake.py runs the bake itself
    monkeypatch.setattr(installer, "bake_fastload",
                        lambda rel, env, cpu_only, arch, guests=None:
                        st.calls.append(("bake", rel.name, cpu_only, arch, guests)))
    monkeypatch.setattr(installer, "start", lambda rel, env: st.calls.append(("start", rel.name)) or "running (a stub)")
    monkeypatch.setattr(installer, "sign_in_code", lambda rel, env: "")
    return st


def _link(p: Path) -> str:
    return Path(os.readlink(p)).name


@pytest.mark.linux
def test_the_install_builds_the_reference_once_before_sealing_the_release(tmp_path, box, monkeypatch):
    """The builder gets the serve's engine, tools and tables even when the shell names others."""
    overrides = ("NVSP_DIR", "KBOX_SASS_ASSEMBLER_DIR", "SASS_ISA_ROOT", "SASS_ISA_TOOLS", "SASS_ISA_STALL",
                 "SASS_ISA_SCHEMA", "SASS_ISA_SCHEMAS_DIR", "SASS_RW_SYNTH", "SASS_RW_SYNTH_DIR",
                 "RSI_CORE_DIR", "SYNTH_ROOT", "SASSRW_NATIVE_LIB", "REGFLOW_NATIVE_LIB", "VB_NATIVE_LIB")
    for name in overrides:
        monkeypatch.setenv(name, "/other/checkout")
    monkeypatch.setenv("SASS_SCHED_DATA", "/other/sched")
    monkeypatch.setenv("SASS_RW_LEARNED", "0")
    monkeypatch.setenv("SYNTH_SASS_BIN", "/other/sass")
    monkeypatch.setenv("CUDA_BIN", "/other/cuda")
    builder = f"""import os
from pathlib import Path
for name in {overrides!r}:
    assert name not in os.environ, name
sched = Path(os.environ["SASS_SCHED_DATA"])
root = sched.parent
assert Path(__file__).is_relative_to(root / "repo")
assert Path(os.environ["KG_REPO"]) == root / "repo"
assert os.environ["KG_CPU_ONLY"] == "1"
for name in ("SASS_BIN", "SASS_SERVE_BIN", "SYNTH_SASS_BIN"):
    assert Path(os.environ[name]) == root / "bin/sass"
assert Path(os.environ["CUDA_BIN"]) == root / "cuda/bin"
assert Path(os.environ["CUDA_EDIT"]) == root / "bin/cuda-edit"
assert Path(os.environ["NVDISASM"]) == root / "cuda/bin/nvdisasm"
assert (sched / "x").read_bytes() == b"1"
assert Path(os.environ["SASS_RW_LEARNED"]) == sched / "learned_rw_v3.json"
assert not (root / ".complete").exists()
path = Path(__file__).with_name("reference.json")
with path.open("xb") as out:
    out.write(b'{{"entries":[],"ok":true}}')
path.chmod(0o444)
"""
    args = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only", "--bundle"]
    bundle = _bundle(tmp_path, A, reference_builder=builder.encode())
    for _ in range(2):
        assert installer.main([*args, str(bundle)]) == 0
        ref = box.kg / "current/repo/studio/kernelscope/src/lineinfo_split/inline_sass/reference.json"
        assert ref.read_bytes() == b'{"entries":[],"ok":true}'
    broken = _bundle(tmp_path, B, reference_builder=b"raise SystemExit('no widths')")
    with pytest.raises(installer.Refused, match="inline_sass_reference_failed"):
        installer.main([*args, str(broken)])
    assert _link(box.kg / "current") == f"{A}-cpu"
    assert not (box.kg / f"releases/{B}-cpu/.complete").exists()


@pytest.mark.linux
def test_reinstall_repairs_a_sealed_releases_reference(tmp_path, box, monkeypatch):
    builder = b"""from pathlib import Path
path = Path(__file__).with_name("reference.json")
tmp = path.with_suffix(".tmp")
tmp.write_bytes(b'{"entries":[]}')
tmp.chmod(0o444)
tmp.replace(path)
"""
    bundle = _bundle(tmp_path, A, reference_builder=builder)
    args = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only", "--bundle", str(bundle)]
    with monkeypatch.context() as older:
        older.setattr(installer, "build_sass_reference", lambda *args: None)
        assert installer.main(args) == 0
    rel = (box.kg / "current").resolve()
    record = (rel / ".complete").read_bytes()
    path = rel / installer.INLINE_SASS / "reference.json"
    assert not path.exists()
    # The published installer runs from stdin before it has any packages of its own.
    reinstall = """import runpy, sys
from pathlib import Path
installer = runpy.run_path(sys.argv[1])
home = Path(sys.argv[2])
bundle = installer["Bundle"](sys.argv[3], home / "cache")
installer["build_release"](bundle, home, "unused", sys.executable, cpu_only=True)
"""
    for bad in (None, b'{"entries":null}'):
        if bad is not None:
            path.unlink()
            path.write_bytes(bad)
            path.chmod(0o444)
        subprocess.run([sys.executable, "-I", "-S", "-c", reinstall, str(SELFHOST / "installer.py"),
                        str(box.kg), str(bundle)], check=True, timeout=30)
        assert path.read_bytes() == b'{"entries":[]}'
        assert (rel / ".complete").read_bytes() == record


def test_direct_reference_build_ignores_checkout_aliases(tmp_path, box):
    rel = box.kg / "releases" / f"{A}-cpu"
    (rel / "venv/bin").mkdir(parents=True)
    (rel / "venv/bin/python").symlink_to(sys.executable)
    folder = rel / installer.INLINE_SASS
    folder.mkdir(parents=True)
    (folder / "reference_file.py").write_text(
        'import json, os\n'
        'keys = ("KG_HOME", "KG_REPO", "SASS_SCHED_DATA", "NVSP_DIR", "KBOX_SASS_ASSEMBLER_DIR", "REGFLOW_NATIVE_LIB")\n'
        'print(json.dumps({k: os.environ[k] for k in keys if k in os.environ}))\n')
    env = dict(os.environ, KG_HOME=str(box.kg), NVSP_DIR="/other/checkout",
               KBOX_SASS_ASSEMBLER_DIR="/other/tools", REGFLOW_NATIVE_LIB="/other/lib")
    output = subprocess.check_output([sys.executable, "-I", "-B", str(SELFHOST / "kernelgod.py"),
                                      "release-sass-reference", str(rel)], env=env, timeout=30)
    assert json.loads(output) == {"KG_HOME": str(box.kg), "KG_REPO": str(rel / "repo"),
                                  "SASS_SCHED_DATA": str(rel / "sched")}


@pytest.mark.linux
def test_the_install_refuses_a_successful_builder_that_wrote_no_reference(tmp_path, box):
    bundle = _bundle(tmp_path, A, reference_builder=b"raise SystemExit(0)")
    with pytest.raises(installer.Refused, match=r"inline_sass_reference_failed: .*reference\.json"):
        installer.main(["--uv", str(box.uv), "--python", sys.executable, "--cpu-only", "--bundle", str(bundle)])
    assert not (box.kg / f"releases/{A}-cpu/.complete").exists()
    assert not (box.kg / "current").is_symlink()


@pytest.mark.linux
def test_an_install_bakes_the_new_release_after_its_smoke_and_before_the_old_one_stops(tmp_path, box, monkeypatch):
    """the fast-load bake builds the new release's scheduler tables while the old release still serves: after
    the smoke, and before the stop of the old release and the start of the new one."""
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    assert installer.main(tail + ["--bundle", str(_bundle(tmp_path, A))]) == 0
    assert [c[0] for c in box.calls if c[0] != "start"] == ["smoke", "bake"]
    # the installer's own choice for the guests' folder, as its install.json is written only after the bake
    assert box.calls[1] == ("bake", f"{A}-cpu", True, installer.CPU_ARCH, False)
    stop = installer.stop
    monkeypatch.setattr(installer, "stop", lambda rel, env: (box.calls.append(("stop", rel.name)), stop(rel, env))[1])
    box.calls.clear()
    assert installer.main(tail + ["--bundle", str(_bundle(tmp_path, B))]) == 0
    names = [c[0] for c in box.calls]
    assert names.index("smoke") < names.index("bake") < names.index("stop")
    assert ("bake", f"{B}-cpu", True, installer.CPU_ARCH, False) in box.calls
    assert "start" not in names or names.index("bake") < names.index("start")


@pytest.mark.linux
def test_an_upgrade_lets_every_page_count_down_right_before_it_stops_the_old_release(tmp_path, box, monkeypatch, capsys):
    """--notice: the release that serves gives the notice once the new one is built, smoked and baked, so its count ends
    at the restart and not some minutes before it. With nothing running no page is open, and a notice that cannot be
    given is not waited for."""
    args = ["--cpu-only", "--uv", str(box.uv), "--python", sys.executable, "--notice", "1", "--bundle"]
    a, b, at, rc = _bundle(tmp_path, A), _bundle(tmp_path, B), {}, [0]

    def cli(rel, *words, **kw):
        box.calls.append((words[0], rel.name, *words[1:]))
        at[words[0]] = time.monotonic()
        return subprocess.CompletedProcess(words, rc[0], "", "")
    monkeypatch.setattr(installer, "kernelgod", cli)
    assert installer.main([*args, str(a)]) == 0 and "notice" not in [c[0] for c in box.calls]
    monkeypatch.setattr(installer, "service_up", lambda current, env: (True, True))
    for bundle, old in ((b, A), (a, B)):
        box.calls.clear()
        assert installer.main([*args, str(bundle)]) == 0
        assert [c[0] for c in box.calls if c[0] in ("bake", "notice", "stop", "start")] == ["bake", "notice", "stop", "start"]
        assert ("notice", f"{old}-cpu", "--in", "1") in box.calls
        assert (at["stop"] - at["notice"] >= 1) is (rc[0] == 0)
        assert ("no notice could be given (`cudaexplorer notice` exited 1)" if rc[0] else
                "a 1 s notice to every open page, then the restart") in capsys.readouterr().out
        rc[0] = 1
    with pytest.raises(installer.Refused, match="--notice 0 is not a whole number of seconds"):
        installer.main(["--cpu-only", "--notice", "0", "--bundle", str(a)])


class _Terminal(io.StringIO):
    """Output that is a terminal, for an install that a person watches."""

    def isatty(self):
        return True


@pytest.mark.linux
@pytest.mark.parametrize("terminal", [False, True])
def test_the_owner_sign_in_link_is_printed_only_on_a_first_install_at_a_terminal(tmp_path, box, monkeypatch,
                                                                                  terminal):
    """The link signs the owner in, so only a person watching a first install gets one. An upgrade, which a
    release loop or a cron runs, and output that is no terminal, which may end in a log, get the command that
    makes a link instead."""
    minted = []
    monkeypatch.setattr(installer, "sign_in_code", lambda rel, env: minted.append(rel.name) or "c0de")
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    for commit, first in ((A, True), (B, False)):
        out = _Terminal() if terminal else io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        assert installer.main(tail + ["--bundle", str(_bundle(tmp_path, commit))]) == 0
        printed = out.getvalue()
        assert ("/_kg/login#code=c0de" in printed) == (terminal and first), printed
        assert "cudaexplorer open --owner" in printed, printed
    assert minted == ([f"{A}-cpu"] if terminal else []), minted


@pytest.mark.linux
def test_a_personal_workspace_created_during_smoke_refuses_the_final_policy_switch(tmp_path, box, monkeypatch):
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    first, second = (_bundle(tmp_path, commit) for commit in (A, B))
    assert installer.main(tail + ["--bundle", str(first), "--retention", "personal"]) == 0
    smoke = installer.smoke
    source = box.kg / "data/kscope/people/pabcdefghijkm/data/source.cu"
    def during_smoke(*args, **kwargs):
        smoke(*args, **kwargs)
        source.parent.mkdir(parents=True)
        source.write_text("a request admitted while the old serve was still running")
    monkeypatch.setattr(installer, "smoke", during_smoke)
    with pytest.raises(installer.Refused, match="personal_workspaces_present"):
        installer.main(tail + ["--bundle", str(second), "--retention", "shared", "--no-service"])
    assert _link(box.kg / "current") == f"{A}-cpu"
    assert json.loads((box.cfg / "install.json").read_text())["retention"] == "personal"
    assert source.read_text() == "a request admitted while the old serve was still running"


@pytest.mark.linux
def test_an_install_that_never_chose_a_policy_runs_personal_and_a_chosen_shared_stays(tmp_path, box, capsys):
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    first, second, third = (_bundle(tmp_path, commit) for commit in (A, B, C))
    settings = box.cfg / "install.json"
    assert installer.main(tail + ["--bundle", str(first)]) == 0
    s = json.loads(settings.read_text())
    assert (s["retention"], s["retention_chosen"], box.smoked_retention) == ("personal", False, "personal")
    assert json.loads((box.kg / f"releases/{A}-cpu/.install.json").read_text())["retention"] == "personal"
    assert "retention:" not in capsys.readouterr().out          # a fresh install has nothing to move
    # installers before the personal default wrote "shared" for an owner who never chose it, or nothing
    # (and so do this installer's own unchosen records, whose mark says False)
    unmarked = {k: v for k, v in s.items() if k != "retention_chosen"}
    for before in (dict(unmarked, retention="shared"), {k: v for k, v in unmarked.items() if k != "retention"},
                   dict(s, retention="shared")):
        installer.write_private(settings, json.dumps(before))
        assert installer.main(tail + ["--bundle", str(second)]) == 0
        after = json.loads(settings.read_text())
        assert (after["retention"], after["retention_chosen"], box.smoked_retention) == ("personal", False, "personal")
        out = capsys.readouterr().out
        assert "retention: MOVED to personal" in out and "the shared workspace stays the owner's" in out
        # a recorded shared may have been the owner's choice, so the move says why it happened anyway
        assert ("cannot tell a choice from the old default" in out) == ("retention" in before), out
        # the way back is named before a guest can block it, and again in the summary
        assert "going back to shared is refused until the owner removes the guests' workspaces" in out
        assert "Retention: moved to personal" in out
    # installers before the personal default wrote "personal" only on --retention personal, so an
    # unmarked one is the owner's choice, and a rerun records it as one
    installer.write_private(settings, json.dumps(dict(unmarked, retention="personal")))
    assert installer.main(tail + ["--bundle", str(second)]) == 0
    assert json.loads(settings.read_text())["retention_chosen"] is True
    assert "retention:" not in capsys.readouterr().out
    # an owner's choice of shared is recorded as one, so a rerun without the flag keeps it
    assert installer.main(tail + ["--bundle", str(third), "--retention", "shared"]) == 0
    assert installer.main(tail + ["--bundle", str(third)]) == 0
    s = json.loads(settings.read_text())
    assert (s["retention"], s.get("retention_chosen"), box.smoked_retention) == ("shared", True, "shared")
    assert "retention:" not in capsys.readouterr().out


@pytest.mark.linux
def test_a_fresh_personal_install_requires_person_isolation_and_a_rerun_keeps_the_owners_choice(tmp_path, box,
                                                                                                capsys):
    """A fresh install that gives each person a workspace of their own requires person isolation, so no person's
    serve starts without its own view of the filesystem and its own cgroup. Before it finishes it names what this box
    lacks for that (here a cgroup, since the test box runs without systemd), and how to turn it off, and its summary
    says what the box needs. A rerun keeps what install.json holds: true, false (`cudaexplorer people --isolation off`)
    or no key at all (a personal install from before this default), and warns again only while it is required. An
    install with one shared workspace runs no person's serve, so a fresh one writes nothing, and one that a rerun
    moves to a workspace per person requires it from then on, as a fresh one does."""
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    first, second = (_bundle(tmp_path, commit) for commit in (A, B))
    settings = box.cfg / "install.json"
    assert installer.main(tail + ["--bundle", str(first)]) == 0
    assert json.loads(settings.read_text())["require_person_isolation"] is True
    out = capsys.readouterr().out
    assert "Isolation:" in out and "cudaexplorer people --isolation off" in out, out
    warned = [line for line in out.splitlines()
              if line.startswith(("cudaexplorer: WARNING: person isolation is required", "cudaexplorer: WARNING: until then"))]
    assert len(warned) == 2 and "KG_NO_SYSTEMD=1" in warned[0] and "--isolation off" in warned[1], warned
    assert out.index(warned[1]) < out.index("Isolation:"), out
    for kept in (False, None, True):
        s = {k: v for k, v in json.loads(settings.read_text()).items() if k != "require_person_isolation"}
        installer.write_private(settings, json.dumps(s if kept is None else dict(s, require_person_isolation=kept)))
        assert installer.main(tail + ["--bundle", str(second)]) == 0
        assert json.loads(settings.read_text()).get("require_person_isolation") == kept, kept
        out = capsys.readouterr().out
        assert "Isolation:" not in out
        assert ("WARNING: person isolation is required" in out) is (kept is True), (kept, out)
    assert installer.isolation_choice({}, "shared") == {}
    for before in ({"retention": "shared"}, {"cpu_only": True}):
        assert installer.isolation_choice(before, "personal") == {"require_person_isolation": True}, before
    assert installer.isolation_choice({"retention": "shared"}, "shared") == {}


def test_the_preflight_names_each_missing_piece_of_person_isolation_its_root_step_and_the_way_off(tmp_path,
                                                                                                  monkeypatch, capsys):
    """What the installer says before it finishes on a box that lacks what person isolation needs: the view, from the
    new release's own probe run by its interpreter (a release without the probe says nothing), and the cgroup, which
    the systemd user service gives only with a user manager for this account and this HOME, as `cudaexplorer start`
    reads it, and systemd 254 or later. Each names the step that gives it, and the way to run without it."""
    rel = tmp_path / "home/releases/r1"
    probe = rel / installer.VIEW_PROBE
    probe.parent.mkdir(parents=True)
    probe.write_text("")
    program = rel / "venv/bin/python"
    program.parent.mkdir(parents=True)

    def probe_says(text, code=0):
        program.write_text(f"#!/bin/sh\nprintf '%s\\n' '{text}'\nexit {code}\n")
        program.chmod(0o755)

    probe_says("on")
    assert installer.view_gap(rel) is None
    probe_says("this box cannot give a serve its own view of the filesystem (unshare: EPERM)")
    assert installer.view_gap(rel) == "this box cannot give a serve its own view of the filesystem (unshare: EPERM)"
    probe_says("", 3)
    assert "exited 3" in installer.view_gap(rel)
    probe.unlink()
    assert installer.view_gap(rel) is None

    monkeypatch.setenv("KG_NO_SYSTEMD", "1")
    assert "KG_NO_SYSTEMD=1" in installer.cgroup_gap() and "unset it" in installer.cgroup_gap()
    monkeypatch.delenv("KG_NO_SYSTEMD")
    tools = tmp_path / "bin"
    tools.mkdir()
    monkeypatch.setenv("PATH", str(tools))
    assert "no systemctl" in installer.cgroup_gap()
    systemctl = tools / "systemctl"

    def systemd(version, manager_code=0, home=Path.home()):
        systemctl.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then echo "systemd {version} (stand-in)"; exit 0; '
                             f'fi\necho "HOME={home}"\nexit {manager_code}\n')
        systemctl.chmod(0o755)

    systemd(252)
    assert "systemd here is 252" in installer.cgroup_gap() and "254" in installer.cgroup_gap()
    # no manager, or one of another HOME, whose units the service written here never reaches
    for manager in (dict(manager_code=1), dict(home=tmp_path / "elsewhere")):
        systemd(255, **manager)
        said = installer.cgroup_gap()
        assert f"loginctl enable-linger {os.getuid()}" in said and f"/run/user/{os.getuid()}" in said, (manager, said)
    systemd(255)
    assert installer.cgroup_gap() is None
    installer.say_isolation_gaps(rel, tmp_path / "home")
    assert capsys.readouterr().out == ""
    # a systemctl that does not answer names the check that failed, and ends no install

    def no_answer(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    with monkeypatch.context() as patched:
        patched.setattr(installer.subprocess, "run", no_answer)
        assert "the check for systemd did not run" in installer.cgroup_gap()

    systemd(255, manager_code=1)
    monkeypatch.setattr(installer, "view_gap", lambda _rel: "this box cannot give a serve its own view (EPERM)")
    installer.say_isolation_gaps(rel, tmp_path / "home")
    out = capsys.readouterr().out
    home = (tmp_path / "home").resolve()
    assert f"profile cudaexplorer-serve {home}/releases/*/venv/bin/kscope-warm-python.* flags=(unconfined)" in out, out
    assert "apparmor_parser -r /etc/apparmor.d/cudaexplorer-serve" in out and "loginctl enable-linger" in out, out
    assert out.rstrip().endswith("`cudaexplorer people --isolation off` lets them start without it from the studio's "
                                 "next start"), out


def test_the_installers_view_probe_runs_the_releases_own_probe_as_the_release_starts_it():
    """installer.VIEW_PROBE_CODE as view_gap runs it, here with this tree's interpreter and its own person_view.py:
    it loads the file by its path under -I, makes its interpreter copy and answers "on", or the probe's reason in
    words where this box gives no view, never a traceback."""
    probe = REPO / installer.VIEW_PROBE.removeprefix("repo/")
    p = subprocess.run([sys.executable, "-I", "-c", installer.VIEW_PROBE_CODE, str(probe)], capture_output=True,
                       text=True, timeout=60, stdin=subprocess.DEVNULL)
    said = p.stdout.strip()
    assert p.returncode == 0, (said, p.stderr[-800:])
    assert said == "on" or said.startswith("this box cannot give a serve its own view of the filesystem ("), said


@pytest.mark.linux
def test_a_page_only_studio_that_never_chose_must_choose_before_the_default_moves(tmp_path, box):
    """A page-only studio has guests, and personal retention would hide from them what they made in
    the shared workspace, so an install.json that records no chosen policy refuses the move every
    time, whatever its store holds (here nothing at all), until the owner passes --retention. The
    first install smokes the page-only studio it makes, whose install.json does not say so yet."""
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only", "--page-only"]
    settings = box.cfg / "install.json"
    assert installer.main(tail + ["--bundle", str(_bundle(tmp_path, A)), "--retention", "shared"]) == 0
    assert box.smoked_page_only is True
    chosen = json.loads(settings.read_text())
    unmarked = {k: v for k, v in chosen.items() if k != "retention_chosen"}
    second = _bundle(tmp_path, B)
    # as installers before the owner's mark wrote it, an older one that recorded no policy, and a
    # record whose mark says nobody chose it
    records = (unmarked, {k: v for k, v in unmarked.items() if k != "retention"},
               dict(chosen, retention_chosen=False))
    for record in records:
        installer.write_private(settings, json.dumps(record))
        with pytest.raises(installer.Refused, match="retention_not_chosen") as refused:
            installer.main(tail + ["--bundle", str(second)])
        assert "--retention shared" in str(refused.value) and "--retention personal" in str(refused.value)
        assert json.loads(settings.read_text()) == record and _link(box.kg / "current") == f"{A}-cpu"
    # the owner's choice ends it, either way, and is recorded as one
    for choice in ("personal", "shared"):
        installer.write_private(settings, json.dumps(unmarked))
        assert installer.main(tail + ["--bundle", str(second), "--retention", choice]) == 0
        s = json.loads(settings.read_text())
        assert (s["retention"], s["retention_chosen"], box.smoked_retention) == (choice, True, choice)
        # the smoke runs the studio as page-only too, whose KernelBox confines every worker as the installed one does
        assert box.smoked_page_only is True


@pytest.mark.linux
def test_an_install_runs_end_to_end_upgrades_and_uninstalls(tmp_path, box, capsys, monkeypatch):
    door = box.port()
    tail = ["--uv", str(box.uv), "--python", sys.executable]
    args = ["--cpu-only", "--port", str(door)] + tail
    kg, cfg = box.kg, box.cfg
    la, lb, lc = (_bundle(tmp_path, x) for x in (A, B, C))
    assert installer.main(args + ["--bundle", str(la)]) == 0
    mark = json.loads((kg / installer.MARKER).read_text())
    assert mark["uid"] == os.getuid() and mark["home_existed"] is False
    s1 = json.loads((cfg / "install.json").read_text())
    assert s1["port"] == door and len({s1[k] for k in installer.PORT_KEYS if k in s1}) == 4 and s1["arch"] == "sm_90a"
    assert "personal_kbox_port" not in s1 and "personal_kbox" not in s1      # cpu-only: no KernelBox at all
    assert _link(kg / "current") == f"{A}-cpu" and (kg / f"releases/{A}-cpu/.smoked").is_file()
    assert (kg / f"releases/{A}-cpu/repo/sass-isa/schemas/sm_90a/schema.json").is_file()   # its own layer
    assert not (kg / "previous").is_symlink()
    assert installer.launcher_home(installer.launcher_path()) == str(kg)
    agent = (cfg / "agent-token").read_text().strip()
    for f in ("mcp/claude-code.json", "mcp/codex.toml"):
        assert agent not in (cfg / f).read_text()

    # a shared cache that is not one (a mistyped path) is refused, not fetched around in silence
    with pytest.raises(SystemExit, match="holds no blobs/ directory"):
        installer.main(args + ["--bundle", str(lb), "--shared-cache", str(tmp_path / "nowhere")])

    # a failed upgrade smoke leaves what the running service uses as it was
    box.smoke_fails = True
    before = {f: (cfg / f).read_text() for f in ("install.json", "mcp/claude-code.json", "mcp/codex.toml")}
    with pytest.raises(SystemExit, match="a stub"):
        installer.main(["--cpu-only", "--port", str(box.port())] + tail + ["--bundle", str(lb)])
    assert {f: (cfg / f).read_text() for f in before} == before
    assert _link(kg / "current") == f"{A}-cpu" and not (kg / f"releases/{B}-cpu/.smoked").exists()

    # a passing one switches, keeps one snapshot of the store as A left it, and the old ports
    box.smoke_fails = False
    (kg / "data/kscope/data").mkdir(parents=True)
    stamp = {"layout": installer.STORE_LAYOUT}                     # as a serve of A stamps its store
    (kg / "data/kscope/data" / installer.LAYOUT_FILE).write_text(json.dumps(stamp))
    (kg / "data/kscope/data/mine.json").write_text('{"built": "under A"}')
    assert installer.main(args + ["--bundle", str(lb)]) == 0
    assert _link(kg / "current") == f"{B}-cpu" and _link(kg / "previous") == f"{A}-cpu"
    assert (kg / f"snapshots/{A}-cpu/kscope/data/mine.json").read_text() == '{"built": "under A"}'
    # each release's .pth names its own sources
    rel_a, rel_b = kg / f"releases/{A}-cpu", kg / f"releases/{B}-cpu"
    pth = "venv/lib/python3.12/site-packages/kernelgod-release.pth"
    assert str(rel_b.resolve()) in (rel_b / pth).read_text() and str(rel_b.resolve()) not in (rel_a / pth).read_text()
    s2 = json.loads((cfg / "install.json").read_text())
    assert s2 == s1
    assert json.loads((kg / f"releases/{B}-cpu/.install.json").read_text()) == s2
    # a release that does not start keeps A's snapshot as well: only one that came up prunes the older ones
    started = installer.start

    def no_start(rel, env):
        raise installer.Refused("cudaexplorer start failed (a stub)")
    monkeypatch.setattr(installer, "start", no_start)
    with pytest.raises(SystemExit, match="start failed"):
        installer.main(args + ["--bundle", str(lc)])
    assert sorted(p.name for p in (kg / "snapshots").iterdir()) == [f"{A}-cpu", f"{B}-cpu"]
    monkeypatch.setattr(installer, "start", started)
    assert installer.main(args + ["--bundle", str(lc)]) == 0
    assert _link(kg / "previous") == f"{B}-cpu"
    assert [p.name for p in (kg / "snapshots").iterdir()] == [f"{B}-cpu"]

    # the door on the serve's old port: the four ports stay apart
    assert installer.main(["--cpu-only", "--port", str(s2["serve_port"])] + tail + ["--bundle", str(lc)]) == 0
    s3 = json.loads((cfg / "install.json").read_text())
    assert s3["port"] == s2["serve_port"] and len({s3[k] for k in installer.PORT_KEYS if k in s3}) == 4
    assert [c[0] for c in box.calls].count("smoke") == 6           # the upgrade to C that did not start smoked too
    out = capsys.readouterr().out
    assert agent not in out and json.loads((cfg / "studio.json").read_text())["owner"] not in out

    # uninstall: the release's own CLI stops and removes; the store and the secrets stay
    (cfg / "registry-token").write_text("the user's own\n")
    assert installer.main(["--uninstall"]) == 0
    assert not (kg / "releases").exists() and not (kg / "current").is_symlink()
    assert not installer.launcher_path().exists()
    assert (kg / "data/kscope/data/mine.json").is_file() and (kg / installer.MARKER).is_file()
    assert (cfg / "studio.json").is_file()
    # --purge (no release left, so the installer removes): only what the install made
    assert installer.main(["--uninstall", "--purge"]) == 0
    assert not kg.exists()
    assert sorted(p.name for p in cfg.iterdir()) == ["registry-token"]


@pytest.mark.linux
def test_a_gpu_install_needs_the_bundles_gpu_set(tmp_path, box, monkeypatch):
    monkeypatch.setattr(installer, "check_box", lambda cpu_only, home: {
        "glibc": "2.39", "disk_free_gb": 100.0, "gpu": "RTX PRO 6000", "sm": "sm_120", "driver": "590.1"})
    with pytest.raises(SystemExit, match="no stubs layer"):
        installer.main(["--port", str(box.port()), "--uv", str(box.uv), "--python",
                        sys.executable, "--bundle", str(_bundle(tmp_path, A))])
    assert not (box.cfg / "install.json").exists()


def test_the_installer_takes_the_corpus_from_the_bundle_alone(tmp_path, box):
    def install(layout):
        bundle = installer.Bundle(str(layout), tmp_path / "cache")
        return installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)[0]

    rel = install(_bundle(tmp_path, A, corpus=("sm_90a",)))
    assert (rel / "corpus/sm_90a/meta.json").is_file()
    assert json.loads((rel / ".complete").read_text())["corpus_arches"] == ["sm_90a"]
    with pytest.raises(installer.Refused, match="different corpus data"):
        install(_bundle(tmp_path / "without", A))
    assert not (install(_bundle(tmp_path, B)) / "corpus").exists()


def _flip_one_bit(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x04          # public 26's flip: octal 135 read back as 131
    path.write_bytes(bytes(data))


def test_an_install_writes_again_a_file_that_reads_back_other_than_the_bundle(tmp_path, box, monkeypatch, capsys):
    """Public 26: one bit of corpus/sm_120a/search.v3 flipped in the copy the install wrote, and its smoke went red
    on it. Each file a layer wrote is read back against the layer's own bytes before anything else runs: the one
    that differs is named and written again, and the release holds the bundle's bytes."""
    real, flipped = installer.extract_corpus, []

    def extract_and_flip(tgz, dest, arches):
        real(tgz, dest, arches)
        _flip_one_bit(dest / "corpus/sm_90a/search.v3")
        flipped.append(True)
    monkeypatch.setattr(installer, "extract_corpus", extract_and_flip)
    bundle = installer.Bundle(str(_bundle(tmp_path, A, corpus=("sm_90a",))), tmp_path / "cache")
    rel, _info, notes = installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)
    assert flipped and (rel / "corpus/sm_90a/search.v3").read_bytes() == b"{}"
    out = capsys.readouterr().out
    assert "1 file(s) of the corpus layer read back other than the bundle's (corpus/sm_90a/search.v3)" in out, out
    assert any("read" in n and "back against the bundle" in n for n in notes), notes


@pytest.mark.parametrize("flips", [3, installer.REWRITE_TRIES])
def test_an_install_writes_a_flipped_file_again_up_to_five_times_and_then_switches_nothing(tmp_path, box,
                                                                                           monkeypatch, capsys, flips):
    """A disk or memory that changes the file again when it is written afresh: it is written again from the layer, which Bundle.blob checks against its pinned digest each
    time, up to REWRITE_TRIES times; one that still differs refuses, naming the file, and the release is never
    complete, so nothing can switch to it."""
    real_extract, real_write, writes = installer.extract_corpus, installer._write_member, []
    real_blob = installer.Bundle.blob

    def extract_and_flip(tgz, dest, arches):
        real_extract(tgz, dest, arches)
        _flip_one_bit(dest / "corpus/sm_90a/search.v3")

    def write_and_flip(src, tmp):
        real_write(src, tmp)
        writes.append(1)
        if len(writes) <= flips:
            _flip_one_bit(tmp)
    fetched = []

    def blob(self, digest, size=None):        # each try takes the layer through the digest check
        fetched.append(digest)
        return real_blob(self, digest, size)
    monkeypatch.setattr(installer, "extract_corpus", extract_and_flip)
    monkeypatch.setattr(installer, "_write_member", write_and_flip)
    monkeypatch.setattr(installer.Bundle, "blob", blob)
    bundle = installer.Bundle(str(_bundle(tmp_path, A, corpus=("sm_90a",))), tmp_path / "cache")
    if flips < installer.REWRITE_TRIES:
        rel = installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)[0]
        assert (rel / "corpus/sm_90a/search.v3").read_bytes() == b"{}" and len(writes) == flips + 1
        assert f"the corpus layer's files match the bundle after {flips + 1} write(s) again" in capsys.readouterr().out
    else:
        with pytest.raises(installer.Refused, match=r"corpus/sm_90a/search\.v3 of the corpus layer still differ from "
                                                    r"the bundle after 5 writes.*nothing was switched"):
            installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)
        assert not (box.kg / "releases" / f"{A}-cpu" / ".complete").exists() and len(writes) == 5
    # the extraction's fetch, then one fetch through the digest check before each write again
    corpus = bundle.layers()["corpus"]["digest"]
    assert fetched.count(corpus) == 1 + min(flips + 1, installer.REWRITE_TRIES), fetched


def test_a_layer_check_finds_one_flipped_bit_in_any_file_and_a_missing_one(tmp_path):
    layer = tmp_path / "tree.tar.gz"
    layer.write_bytes(_layer({"repo/a.py": b"print(1)\n", "repo/deep/b.bin": bytes(range(256)) * 64}))
    installer.extract(layer, tmp_path / "rel")
    assert installer.layer_mismatches(layer, tmp_path / "rel") == ({}, 9 + 256 * 64)
    _flip_one_bit(tmp_path / "rel/repo/deep/b.bin")
    (tmp_path / "rel/repo/a.py").unlink()
    bad, _n = installer.layer_mismatches(layer, tmp_path / "rel")
    assert sorted(bad) == ["repo/a.py", "repo/deep/b.bin"]
    assert installer.verify_layer(layer, tmp_path / "rel", "tree") == 9 + 256 * 64
    assert (tmp_path / "rel/repo/deep/b.bin").read_bytes() == bytes(range(256)) * 64
    assert (tmp_path / "rel/repo/a.py").read_bytes() == b"print(1)\n"


def _layer_of(path: Path, entries) -> str:
    """A gzip tar layer of (name, bytes or "-> target", mode) entries at ``path``. -> its sha256:<hex> digest."""
    with tarfile.open(path, "w:gz") as tf:
        for name, data, mode in entries:
            info = tarfile.TarInfo(name)
            info.mode = mode
            if isinstance(data, str):
                info.type, info.linkname = tarfile.SYMTYPE, data[3:]
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_layer_check_believes_only_a_pass_that_read_the_bundles_blob(tmp_path):
    """A flip in the cached blob after Bundle.blob checked it would reach both the extraction and the check, so they
    would agree on the wrong bytes: a pass proves its blob against the pinned digest and
    gzip's CRC, a pass that read other bytes raises LayerReadWrong, and verify_layer reads a fetched blob again."""
    layer = tmp_path / "tree.tar.gz"
    digest = _layer_of(layer, [("repo/a.py", b"print(1)\n" * 999, 0o644)])
    good = tmp_path / "good.tar.gz"
    good.write_bytes(layer.read_bytes())
    installer.extract(layer, tmp_path / "rel")
    data = bytearray(layer.read_bytes())
    data[4] ^= 0x01                         # gzip's MTIME: the same files unpacked, another blob
    layer.write_bytes(bytes(data))
    assert installer.layer_mismatches(layer, tmp_path / "rel") == ({}, 9 * 999)
    with pytest.raises(installer.LayerReadWrong, match="not the bundle's"):
        installer.layer_mismatches(layer, tmp_path / "rel", digest)
    assert installer.verify_layer(layer, tmp_path / "rel", "tree", lambda: good, digest) == 9 * 999
    data = bytearray(good.read_bytes())
    data[len(data) // 2] ^= 0x04            # inside the deflate stream: gzip's own check fails, digest or none
    layer.write_bytes(bytes(data))
    with pytest.raises(installer.LayerReadWrong, match="unpacking it failed"):
        installer.layer_mismatches(layer, tmp_path / "rel")
    with pytest.raises(installer.Refused, match="every read of the tree layer gave other bytes"):
        installer.verify_layer(layer, tmp_path / "rel", "tree", lambda: layer, digest)


def test_a_rewrite_gives_a_lost_file_its_layer_mode_and_puts_back_a_changed_link(tmp_path):
    layer = tmp_path / "tree.tar.gz"
    digest = _layer_of(layer, [("bin/run", b"#!/bin/sh\n", 0o755), ("bin/latest", "-> run", 0o777),
                               ("bin/run.kg-again", b"a file of its own\n", 0o644)])
    rel = tmp_path / "rel"
    installer.extract(layer, rel)
    (rel / "bin/run").unlink()
    (rel / "bin/latest").unlink()
    (rel / "bin/latest").symlink_to("elsewhere")
    assert sorted(installer.layer_mismatches(layer, rel, digest)[0]) == ["bin/latest", "bin/run"]
    installer.verify_layer(layer, rel, "tree", lambda: layer, digest)
    assert stat.S_IMODE((rel / "bin/run").stat().st_mode) == 0o755 and os.readlink(rel / "bin/latest") == "run"
    assert (rel / "bin/run.kg-again").read_bytes() == b"a file of its own\n"
    assert not [p for p in (rel / "bin").iterdir() if p.name.startswith(".kg-again-")]


@pytest.mark.parametrize("recorded", [False, True])
def test_an_installed_release_is_used_again_only_if_its_files_still_match_the_bundle(tmp_path, box, recorded):
    """.complete is written before the smoke, so a retry after a red smoke (public 26) finds the release complete:
    it is read back against the bundle first, and one that differs refuses, changing nothing in it."""
    bundle = installer.Bundle(str(_bundle(tmp_path, A, corpus=("sm_90a",))), tmp_path / "cache")
    rel = installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)[0]
    if recorded:
        installer.record_bundle(rel, bundle.digest)
    assert installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)[2] == \
        ["the release was already installed"]
    (rel / "corpus/sm_90a/search.v3").write_bytes(b"{|")
    with pytest.raises(installer.Refused, match=r"already holds 1 file\(s\) that differ from this bundle "
                                                r"\(corpus/sm_90a/search\.v3\), so nothing was switched"):
        installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)
    assert (rel / "corpus/sm_90a/search.v3").read_bytes() == b"{|" and (rel / ".complete").is_file()


def _scrubbed_install(tmp_path, box, monkeypatch) -> Path:
    """An install whose record names the layers it was built from, which scrub.py reads the release back against."""
    import scrub
    monkeypatch.setattr(scrub, "lower_priority", lambda: "a test's priority")
    assert installer.main(["--uv", str(box.uv), "--python", sys.executable, "--cpu-only", "--registration", "invite",
                           "--bundle", str(_bundle(tmp_path, A, corpus=("sm_90a",)))]) == 0
    return (box.kg / "current").resolve()


def _flip(path: Path) -> None:
    """One bit of the file changed in place with its mtime kept, as a flip leaves it."""
    st = path.stat()
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


@pytest.mark.linux
def test_the_nightly_scrub_repairs_a_flipped_file_and_leaves_what_differs_on_purpose(tmp_path, box, monkeypatch):
    """Once a night the live release is read back against its bundle, and a file that may have flipped is repaired and
    named in the status, a Python source with an mtime no older bytecode matches. A hot update's file (named by
    hotupdate's repo-relative key, with an mtime as old as the bundle's, as a later hot release in a chain carries it),
    a file written since the layers were laid down and a file gone differ on purpose, so they are named and left as
    they are."""
    import scrub
    rel = _scrubbed_install(tmp_path, box, monkeypatch)
    record = json.loads((rel / ".complete").read_text())
    assert sorted(record["layers"]) == ["bin", "corpus", "lock", "sched", "schemas", "tree"]
    assert record["layers_at"] == record["installed"]
    flipped, source = "corpus/sm_90a/search.v3", "repo/studio/cloud/door_backup.py"
    patched, written = "repo/studio/cloud/door_people.py", "sched/x"
    _flip(rel / flipped)
    _flip(rel / source)
    (rel / patched).write_bytes(b"# the hot update's\n")
    os.utime(rel / patched, (0, 0))
    (rel / written).write_bytes(b"2")                     # a fresh mtime: written since the layers were laid down
    (rel / "lock/studio.txt").unlink()                   # as a hot update's deletion leaves it
    hot_release = {**record, "installed": time.time() + 60, "hot": {"files": {patched.removeprefix("repo/"): B}}}
    (rel / ".complete").write_text(json.dumps(hot_release))
    report = scrub.scrub(box.kg, fix=False)
    assert (report["differ"], report["repaired"]) == ([flipped, source], [])
    assert report["left_alone"] == ["lock/studio.txt", written, patched] and scrub.exit_code(report) == 3
    night = _today_at_utc(5)
    assert scrub.due(box.kg, {}, night)                   # the owner's check without --repair leaves the night's
    folder = (rel / "corpus/sm_90a").stat().st_mtime_ns  # a stamp binds a folder's mtime (bundle_pins), so it is kept
    assert scrub.run(box.kg, True, False) == 0
    assert (rel / flipped).read_bytes() == b"{}" and (rel / source).read_bytes() == (CLOUD / "door_backup.py").read_bytes()
    assert ((rel / flipped).stat().st_mtime, (rel / source).stat().st_mtime) == (0, 1)
    assert not (box.kg / scrub.STAGING).exists() and (rel / "corpus/sm_90a").stat().st_mtime_ns == folder
    assert (rel / patched).read_bytes() == b"# the hot update's\n" and (rel / written).read_bytes() == b"2"
    assert not (rel / "lock/studio.txt").exists()
    status = scrub.status_line(box.kg)
    assert (status["result"], status["repaired"], status["restart_wanted"]) == (
        "2 file(s) repaired; 3 differ on purpose and were left alone", [flipped, source], True)
    assert not scrub.due(box.kg, {}, night) and not scrub.due(box.kg, {"nightly_scrub": False}, night + 86400)
    assert scrub.due(box.kg, {}, night + 86400)
    assert not scrub.due(box.kg, {}, night + 86400 - 3 * 3600) and not scrub.due(box.kg, {}, night + 86400 + 5 * 3600)
    assert kernelgod.main(["scrub", "--json"]) == 0


def _today_at_utc(hour: int) -> float:
    return float(calendar.timegm(time.gmtime()[:3] + (hour, 0, 0, 0, 0, 0)))


@pytest.mark.linux
@pytest.mark.parametrize("meanwhile", ["an update holds the lock", "an update switches the release",
                                       "an update switches the release before the renames",
                                       "the owner edits the file", "the owner edits the file after its last look"])
def test_a_scrub_never_repairs_beside_an_update_or_over_an_edit(tmp_path, box, monkeypatch, meanwhile):
    """An install refuses while the update lock is held, so the scrub reads without it and takes it only to rename a
    repaired file in, once it has proven that the release it read is still the current one and the file still judged:
    an update makes it try again, and a file edited after its read is left as the edit made it, even one edited in
    place with its old mtime put back after the scrub last looked at it (its ctime still moves)."""
    import scrub
    rel = _scrubbed_install(tmp_path, box, monkeypatch)
    flipped = rel / "corpus/sm_90a/search.v3"
    _flip(flipped)
    lock = installer.take_update_lock(box.kg) if meanwhile == "an update holds the lock" else None
    read_back, take, reads = scrub.read_back, scrub.take_update_lock, []

    def switch():
        shutil.copytree(rel, box.kg / "releases/other", symlinks=True)
        (box.kg / "current.new").symlink_to(box.kg / "releases/other")
        os.replace(box.kg / "current.new", box.kg / "current")

    def then(home, layer, at):
        got = read_back(home, layer, at)
        reads.append(layer)
        if len(reads) == 6 and meanwhile == "an update switches the release":
            switch()
        elif len(reads) == 6 and meanwhile == "the owner edits the file":
            flipped.write_bytes(b"mine")
        return got

    def switch_then_take(run_fd):                 # between the last look at each file and the lock
        if meanwhile == "an update switches the release before the renames":
            switch()
        elif meanwhile == "the owner edits the file after its last look" and flipped.read_bytes() == b"z}":
            was = flipped.stat()
            flipped.write_bytes(b"mine")
            os.utime(flipped, ns=(was.st_atime_ns, was.st_mtime_ns))
        return take(run_fd)
    monkeypatch.setattr(scrub, "read_back", then)
    monkeypatch.setattr(scrub, "take_update_lock", switch_then_take)
    try:
        report = scrub.scrub(box.kg, fix=True)
    finally:
        if lock is not None:
            os.close(lock)
    if meanwhile.startswith("the owner edits the file"):
        assert flipped.read_bytes() == b"mine" and not report["repaired"] and not report["differ"]
        assert report["left_alone"] == ["corpus/sm_90a/search.v3"] and scrub.exit_code(report) == 0
        return
    assert report["retry"] and not report["repaired"] and "the next scrub tries again" in report["note"]
    assert flipped.read_bytes() == b"z}" and scrub.due(box.kg, {}, _today_at_utc(5))


@pytest.mark.linux
def test_a_scrub_never_writes_through_a_link_in_the_release(tmp_path, box, monkeypatch):
    """A folder of the release replaced by a link (to a person's folder, say) differs on purpose: the scrub names its
    files and changes nothing the link points at."""
    import scrub
    rel = _scrubbed_install(tmp_path, box, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    shutil.move(rel / "corpus/sm_90a", elsewhere)
    _flip(elsewhere / "search.v3")
    (rel / "corpus/sm_90a").symlink_to(elsewhere)
    before = {p.name: (p.stat().st_ino, p.read_bytes()) for p in elsewhere.iterdir()}
    report = scrub.scrub(box.kg, fix=True)
    assert not report["differ"] and not report["repaired"]
    assert [p for p in report["left_alone"] if p.startswith("corpus/")] == [
        "corpus/sm_90a/kernels.jsonl", "corpus/sm_90a/meta.json", "corpus/sm_90a/search.v3"]
    assert {p.name: (p.stat().st_ino, p.read_bytes()) for p in elsewhere.iterdir()} == before


def test_the_supervisor_starts_one_nightly_scrub_with_this_installs_own_cli(tmp_path, box, monkeypatch):
    """A few starts a day at most, never in a smoke, never beside one still running, and never waiting on a FIFO
    where its log goes."""
    import _kg_supervisor
    import scrub
    started = []

    class Child:
        def __init__(self, cmd, env, **kw):
            started.append((cmd, env["KG_HOME"]))

        def poll(self):
            return 0
    monkeypatch.setattr(_kg_supervisor.subprocess, "Popen", Child)
    monkeypatch.setattr(scrub, "due", lambda home, cfg, now: True)
    (tmp_path / "logs").mkdir()
    sup = SimpleNamespace(door_read_only=True, scrubbing=None, scrub_starts=("", 0), logs=tmp_path / "logs", cfg={})
    kernelgod.Supervisor.nightly_scrub(sup)
    assert not started
    sup.door_read_only = False
    for _ in range(_kg_supervisor.SCRUB_STARTS_A_DAY + 2):
        kernelgod.Supervisor.nightly_scrub(sup)
    assert len(started) == _kg_supervisor.SCRUB_STARTS_A_DAY and started[0][1] == str(box.kg)
    assert started[0][0][-4:] == [str(box.kg / "current/venv/bin/python"),
                                  str(box.kg / "current/repo/studio/cloud/selfhost/kernelgod.py"), "scrub", "--repair"]
    sup.scrub_starts, sup.scrubbing = ("", 0), SimpleNamespace(poll=lambda: None)
    kernelgod.Supervisor.nightly_scrub(sup)
    assert len(started) == _kg_supervisor.SCRUB_STARTS_A_DAY
    sup.scrubbing = None
    (tmp_path / "logs/scrub.log").unlink()
    os.mkfifo(tmp_path / "logs/scrub.log")
    kernelgod.Supervisor.nightly_scrub(sup)
    (tmp_path / "logs/scrub.log").unlink()
    (tmp_path / "a release file").write_bytes(b"")
    os.link(tmp_path / "a release file", tmp_path / "logs/scrub.log")     # a log linked to another file is refused
    kernelgod.Supervisor.nightly_scrub(sup)
    assert len(started) == _kg_supervisor.SCRUB_STARTS_A_DAY and not (tmp_path / "a release file").read_bytes()


@pytest.mark.linux
def test_the_installer_smokes_the_preview_it_is_installing(tmp_path, box):
    args = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only", "--registration", "invite"]
    for commit, mode in ((A, "public"), (B, "off")):
        assert installer.main(args + ["--bundle", str(_bundle(tmp_path, commit)), "--preview", mode]) == 0
        assert box.smoked_preview == mode


@pytest.mark.parametrize("bad", ["extra_arch", "missing_arch", "missing_file", "aux", "other_layer", "subdir",
                                 "symlink", "hardlink", "directory_link", "fifo", "traversal", "duplicate"])
def test_installer_refuses_unlisted_or_nonregular_corpus_entries(tmp_path, box, bad):
    arches = ("sm_90a", "sm_120a")
    files = {f"corpus/{a}/{name}": b"x" for a in arches for name in ("meta.json", "kernels.jsonl", "search.v3")}
    path = "corpus/sm_90a/search.v3"
    if bad == "missing_arch":
        files = {name: data for name, data in files.items() if "sm_120a" not in name}
    elif bad == "missing_file":
        del files[path]
    elif bad in ("symlink", "hardlink", "directory_link", "fifo", "duplicate"):
        entry = tarfile.TarInfo("corpus/sm_90a" if bad == "directory_link" else path)
        entry.type = {"symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE, "directory_link": tarfile.SYMTYPE,
                      "fifo": tarfile.FIFOTYPE, "duplicate": tarfile.REGTYPE}[bad]
        entry.linkname = "corpus/sm_90a/meta.json" if bad == "hardlink" else "meta.json"
        files["extra" if bad in ("directory_link", "duplicate") else path] = entry
    else:
        name = {"extra_arch": "corpus/sm_75/meta.json", "aux": "corpus/sm_90a/aux.v1", "other_layer": "bin/extra",
                "subdir": "corpus/sm_90a/src/00.txt", "traversal": "corpus/sm_90a/../sm_120a/other"}[bad]
        files[name] = b"x"
    layout = _bundle(tmp_path, A, corpus=arches, corpus_files=files)
    bundle = installer.Bundle(str(layout), tmp_path / "cache")
    with pytest.raises(installer.Refused, match="corpus layer"):
        installer.build_release(bundle, box.kg, str(box.uv), sys.executable, True)
    assert not (box.kg / "releases" / f"{A}-cpu" / ".complete").exists()


def test_a_bundle_commit_that_is_not_a_sha_is_refused_before_any_path_is_built(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("outside the install root")
    for i, bad in enumerate((str(victim), "../../victim", "A" * 40, "a" * 39)):
        info = {"format": installer.FORMAT, "commit": bad, "arches": ["sm_90a"]}
        lay = _layout(tmp_path, {"lock": _layer({"lock/BUNDLE.json": json.dumps(info).encode()}),
                                 "tree": _layer({"repo/a": b"x"}), "bin": _layer({"bin/a": b"x"}),
                                 "sched": _layer({"sched/a": b"x"})}, name=f"lay{i}")
        with pytest.raises(SystemExit, match="40 lowercase hex"):
            installer.build_release(installer.Bundle(str(lay), tmp_path / "cache"), tmp_path / "kg",
                                    "uv", sys.executable, True)
    assert (victim / "keep.txt").is_file()
    assert not (tmp_path / "kg/releases").exists()


def test_every_row_of_the_shipped_gcc_list_passes_the_installers_check():
    rows = installer.gcc_rows(SELFHOST / "gcc.lock")
    assert len(rows) == 19 and any(u.endswith("/_openmp_mutex-4.5-20_gnu.conda") for u, _s, _m in rows)


def test_a_gcc_list_row_that_names_a_path_is_refused(tmp_path):
    spec = tmp_path / "gcc.txt"
    spec.write_text(f"https://conda.anaconda.org/x/.. {'0' * 64} {'0' * 32}\n")
    with pytest.raises(SystemExit, match="will not fetch"):
        installer.gcc_rows(spec)
    spec.write_text(f"https://conda.anaconda.org/x/gcc-14.tar.bz2 {'0' * 64} {'0' * 32}\n")
    assert installer.gcc_rows(spec)[0][0].endswith("gcc-14.tar.bz2")


def test_an_install_refuses_a_directory_it_did_not_make(tmp_path, box):
    kg = tmp_path / "theirs"
    kg.mkdir()
    (kg / "notes.txt").write_text("someone's")
    with pytest.raises(SystemExit, match="not a CUDA Explorer install"):
        installer.main(["--cpu-only", "--home", str(kg), "--bundle", str(_bundle(tmp_path, A)),
                        "--uv", str(box.uv)])
    assert sorted(p.name for p in kg.iterdir()) == ["notes.txt"]
    # uninstall and purge act only on a marked directory, and say so
    assert installer.main(["--uninstall", "--purge", "--home", str(kg)]) == 1
    assert sorted(p.name for p in kg.iterdir()) == ["notes.txt"]


@pytest.mark.linux
def test_a_first_install_that_failed_partway_can_be_uninstalled(tmp_path, box):
    box.smoke_fails = True
    kg = tmp_path / "kg"
    with pytest.raises(SystemExit, match="a stub"):
        installer.main(["--cpu-only", "--home", str(kg), "--port", str(box.port()),
                        "--bundle", str(_bundle(tmp_path, A)), "--uv", str(box.uv), "--python", sys.executable])
    assert (kg / installer.MARKER).is_file() and (kg / "releases").is_dir()
    assert installer.main(["--uninstall", "--purge", "--home", str(kg)]) == 0
    assert not kg.exists()


@pytest.mark.linux
def test_a_purge_removes_read_only_header_libraries_and_the_endpoint_key(tmp_path, box):
    """The header libraries under toolchains/libraries are kept read-only, and the serve makes its endpoint key in
    the install's config folder (child_env), so a purge leaves neither the install's folder nor the key behind."""
    box.smoke_fails = True
    kg = tmp_path / "kg"
    with pytest.raises(SystemExit, match="a stub"):
        installer.main(["--cpu-only", "--home", str(kg), "--port", str(box.port()),
                        "--bundle", str(_bundle(tmp_path, A)), "--uv", str(box.uv), "--python", sys.executable])
    lib = kg / "toolchains/libraries/cutlass/abc/include"
    lib.mkdir(parents=True)
    (lib / "cutlass.h").write_text("// header\n")
    for d in (lib, lib.parent, lib.parent.parent):
        d.chmod(0o555)
    cfg = installer.config_dir()
    (Path.home() / ".config/kernelscope").mkdir(parents=True, exist_ok=True)
    (Path.home() / ".config/kernelscope" / installer.ENDPOINT_KEY_FILE).write_bytes(b"o" * 32)    # an older serve's
    key = Path(kernelgod.child_env(kg / "current", {"cpu_only": True}, ports={})["KSCOPE_ENDPOINT_KEY_FILE"])
    assert key.read_bytes() == b"o" * 32                 # carried to the install's config folder
    assert key == cfg / installer.ENDPOINT_KEY_FILE
    key.write_bytes(b"k" * 32)
    assert installer.main(["--uninstall", "--purge", "--home", str(kg)]) == 0
    assert not kg.exists() and not key.exists()


def test_a_purge_that_cannot_remove_the_store_keeps_the_marker_and_says_so(tmp_path, monkeypatch, capsys):
    """A folder the removal could not remove fails the uninstall, and the marker and the secrets stay, so the
    installer's uninstall recognises the install and finishes the removal once the folder can go."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    home, cfg = tmp_path / "kg", installer.config_dir()
    home.mkdir()
    (home / installer.MARKER).write_text(json.dumps({"format": installer.HOME_FORMAT, "uid": os.getuid()}))
    installer.mint_secrets(cfg, cpu_only=True)
    for d in ("releases", "data/kscope"):
        (home / d).mkdir(parents=True)
    real = installer.remove_tree
    monkeypatch.setattr(installer, "remove_tree", lambda p: None if p.name == "data" else real(p))
    assert installer.uninstall(home, cfg, purge=True) == 1
    assert (home / installer.MARKER).is_file() and (home / "data/kscope").is_dir()
    assert (cfg / "studio.json").is_file() and not (home / "releases").exists()
    assert f"could not remove {home / 'data'}" in capsys.readouterr().out
    monkeypatch.setattr(installer, "remove_tree", real)
    assert installer.uninstall(home, cfg, purge=True) == 0
    assert not (home / installer.MARKER).exists() and not (home / "data").exists()
    assert not (cfg / "studio.json").exists()


def test_the_door_names_the_owner_link_command_of_its_own_installation(kghome):
    """The `cudaexplorer` launcher when it runs this KG_HOME, else that launcher told this KG_HOME."""
    assert kernelgod.owner_open_command() == f"KG_HOME={shlex.quote(str(kghome))} cudaexplorer open --owner"
    installer.install_launcher(kghome, installer.launcher_path())
    assert kernelgod.owner_open_command() == "cudaexplorer open --owner"


def test_a_self_hosted_serve_offers_no_cuda_release_of_the_machine_its_owner_did_not_name(tmp_path, monkeypatch):
    """The serve's compiler picker lists the release's own toolkit and the older ones KG_CUDA_ROOTS names, never the
    host's /usr/local/cuda-X.Y, which a person's serve would run under its jail."""
    from rsi_core import toolkit
    monkeypatch.setenv("KG_HOME", str(tmp_path))
    env = kernelgod.child_env(tmp_path / "current", {"cpu_only": True}, ports={})
    assert env[toolkit.ROOTS_ONLY_ENV] == "1"
    older = [r for r in toolkit.FRONTENDS if toolkit.numeric_version(r) < toolkit.numeric_version(toolkit.RELEASE)]
    if not older or toolkit.EPOCH is not None:
        pytest.skip("this tree's toolkit offers no older release")
    monkeypatch.delenv(toolkit.ROOTS_ENV, raising=False)
    monkeypatch.setenv(toolkit.ROOTS_ONLY_ENV, "1")
    assert toolkit.frontend_releases() == (toolkit.RELEASE,)
    monkeypatch.setenv(toolkit.ROOTS_ENV, f"{older[0]}=/opt/cuda-{older[0]}")
    assert toolkit.frontend_releases() == (older[0], toolkit.RELEASE)
    monkeypatch.setenv(toolkit.ROOTS_ENV, "not an entry")
    assert toolkit.frontend_releases() == (toolkit.RELEASE,)
    monkeypatch.delenv(toolkit.ROOTS_ONLY_ENV)
    monkeypatch.delenv(toolkit.ROOTS_ENV)
    assert toolkit.frontend_releases() == (*older, toolkit.RELEASE)


def test_a_config_dir_the_install_did_not_make_keeps_its_mode(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    cfg.chmod(0o755)
    installer.mint_secrets(cfg, cpu_only=True)
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o755
    assert stat.S_IMODE((cfg / "studio.json").stat().st_mode) == 0o600


def test_ports_are_one_set_with_no_clash(monkeypatch):
    monkeypatch.setattr(installer, "port_taken", lambda p: False)
    monkeypatch.setattr(installer, "ephemeral_range", lambda: (32768, 60999))
    for door in (8321, 8765, 8801, 8800):
        got = installer.pick_ports(door, {}, False)
        assert got["port"] == door and len(set(got.values())) == 4, got
    # an old port a stranger holds now is given up, unless our own running service holds it
    monkeypatch.setattr(installer, "port_taken", lambda p: p in (8901, 8321))
    old = {"port": 8800, "serve_port": 8901, "viewer_port": 8902, "kbox_port": 8903}
    assert installer.pick_ports(8800, old, False)["serve_port"] not in (8901, 8321)
    assert installer.pick_ports(8800, old, True)["serve_port"] == 8901


def test_the_owner_may_move_the_inner_ports_span_and_a_rerun_keeps_it(monkeypatch):
    """--inner-ports FIRST-LAST moves where the serve's, the viewer's and KernelBox's ports come from, install.json's
    inner_ports keeps it for a rerun, and a span that cannot hold the three ports is refused."""
    assert installer.inner_span_choice(None, {}) == installer.INNER_SPAN
    assert installer.inner_span_choice("20300-20399", {}) == range(20300, 20400)
    assert installer.inner_span_choice(None, {"inner_ports": "20300-20399"}) == range(20300, 20400)
    assert installer.inner_span_choice("8300-8999", {"inner_ports": "20300-20399"}) == installer.INNER_SPAN
    for bad in ("20300", "20300-20301", "900-2000", "60000-70000", "b-c", 20300):
        with pytest.raises(installer.Refused, match="--inner-ports FIRST-LAST"):
            installer.inner_span_choice(None, {"inner_ports": bad})
    monkeypatch.setattr(installer, "port_taken", lambda p: p == 20300)
    monkeypatch.setattr(installer, "ephemeral_range", lambda: (32768, 60999))
    got = installer.pick_ports(20800, {}, False, range(20300, 20400))
    assert got == {"port": 20800, "serve_port": 20301, "viewer_port": 20302, "kbox_port": 20303}
    assert "inner_ports" in installer.ROLLBACK_KEEPS


def test_inner_ports_come_from_their_span_outside_the_ephemeral_range_or_the_install_is_refused(tmp_path, monkeypatch,
                                                                                                capsys):
    """An inner port lies in 8300-8999 and outside the box's ephemeral range, where no outgoing connection holds it
    while the studio is stopped. An old port elsewhere moves, even one our own running service holds, and the move
    is said; a box with no such port left is refused, before anything is built."""
    # the box's own range, and Linux's default where the kernel's file cannot be read
    ranges = tmp_path / "ip_local_port_range"
    monkeypatch.setattr(installer, "EPHEMERAL_FILE", ranges)
    assert installer.ephemeral_range() == installer.EPHEMERAL_DEFAULT == (32768, 60999)
    for text, want in (("10000\t20000\n", (10000, 20000)), ("", (32768, 60999)), ("1 2 3", (32768, 60999))):
        ranges.write_text(text)
        assert installer.ephemeral_range() == want, text
    monkeypatch.setattr(installer, "port_taken", lambda p: False)
    monkeypatch.setattr(installer, "ephemeral_range", lambda: (8000, 8899))
    old = {"port": 8800, "serve_port": 40000, "viewer_port": 8765, "kbox_port": 8950}
    assert installer.pick_ports(8800, old, True) == {"port": 8800, "serve_port": 8900, "viewer_port": 8901,
                                                     "kbox_port": 8950}
    out = capsys.readouterr().out
    assert "serve_port moves from 40000 to 8900" in out and "viewer_port moves from 8765 to 8901" in out
    assert "kbox_port" not in out
    for ephemeral in ((1024, 65535), (8300, 8999)):
        monkeypatch.setattr(installer, "ephemeral_range", lambda r=ephemeral: r)
        with pytest.raises(installer.Refused, match="from 8300 to 8999"):
            installer.pick_ports(8800, {}, False)
    monkeypatch.setattr(installer, "ephemeral_range", lambda: (32768, 60999))
    monkeypatch.setattr(installer, "port_taken", lambda p: True)
    with pytest.raises(installer.Refused, match="from 8300 to 8999"):
        installer.pick_ports(8800, {}, False)


def test_a_port_a_stopped_server_left_in_time_wait_is_free():
    import socket
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    assert installer.port_taken(port)
    cli = socket.create_connection(("127.0.0.1", port))
    conn, _ = srv.accept()
    conn.close()                                 # the server closes first: its side waits
    cli.recv(1)
    cli.close()
    srv.close()
    time.sleep(0.1)
    assert not installer.port_taken(port)


def test_secrets_are_mode_600_kept_on_a_rerun_and_never_in_a_config(tmp_path, capsys):
    cfg = tmp_path / "cfg"
    made = installer.mint_secrets(cfg, cpu_only=False)
    assert made == ["studio.json", "kbox-server-tokens.json"]
    first = (cfg / "studio.json").read_text()
    assert installer.mint_secrets(cfg, cpu_only=False) == []
    assert (cfg / "studio.json").read_text() == first
    settings = {"cpu_only": False, "port": 8800, "kbox_port": 8801}
    installer.write_mcp_configs(cfg, settings, tmp_path / "bin/cudaexplorer")
    for p in [cfg / "studio.json", cfg / "agent-token", cfg / "kbox-agent-token", cfg / "kbox-server-tokens.json",
              cfg / "mcp/claude-code.json", cfg / "mcp/codex.toml"]:
        assert stat.S_IMODE(p.stat().st_mode) == 0o600, p
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700
    toks = [json.loads(first)["owner"], (cfg / "agent-token").read_text().strip(),
            (cfg / "kbox-agent-token").read_text().strip()]
    assert not any(t in capsys.readouterr().out for t in toks)
    for f in ("mcp/claude-code.json", "mcp/codex.toml"):
        assert not any(t in (cfg / f).read_text() for t in toks), f
    servers = json.loads((cfg / "mcp/claude-code.json").read_text())["mcpServers"]
    assert servers["kscope"]["headersHelper"].endswith("cudaexplorer mcp-headers kscope")
    assert "headers" not in servers["kscope"] and "kbox" in servers
    # A per-call timeout of 15 minutes, so a long op outlasts the client's 60 s default.
    assert {s["timeout"] for s in servers.values()} == {900_000}
    codex = (cfg / "mcp/codex.toml").read_text()
    assert 'bearer_token_env_var = "KERNELGOD_AGENT_TOKEN"' in codex
    assert codex.count("tool_timeout_sec = 900\n") == 2


def _old_kbox_tokens(cfg):
    """An install from before sub-clients: the serve's token without them."""
    old = {"agents": {"kscope-admin": {"token": "a" * 43, "tier": "admin"},
                      "agent": {"token": "b" * 43, "tier": "standard"}}}
    installer.write_private(cfg / "kbox-server-tokens.json", json.dumps(old, indent=1) + "\n")
    return old


def test_the_serves_kernelbox_token_allows_sub_clients_new_or_upgraded_with_its_tokens_kept(tmp_path):
    """Each user of the serve is a KernelBox sub-client of its token (serve/principal.py:kbox_client_id),
    so the token must allow them: a new install writes it so, and a rerun upgrades an older file in
    place, once, keeping every token."""
    new = tmp_path / "new"
    installer.mint_secrets(new, cpu_only=False)
    agents = json.loads((new / "kbox-server-tokens.json").read_text())["agents"]
    assert agents["kscope-admin"]["subclients"] is True and agents["kscope-admin"]["fair"] is True
    assert "subclients" not in agents["agent"] and "fair" not in agents["agent"]
    # the agent token is the owner's, so its work counts against the owner's fair share
    assert json.loads((new / "studio.json").read_text())["agents"]["agent"]["owner"] == "owner"
    cfg = tmp_path / "cfg"
    old = _old_kbox_tokens(cfg)
    assert installer.mint_secrets(cfg, cpu_only=False) == ["studio.json"]
    f = cfg / "kbox-server-tokens.json"
    got = json.loads(f.read_text())["agents"]
    assert got["kscope-admin"] == dict(old["agents"]["kscope-admin"], subclients=True, fair=True)
    assert got["agent"] == old["agents"]["agent"]
    assert (cfg / "kbox-agent-token").read_text().strip() == "b" * 43
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    once = f.stat()
    installer.mint_secrets(cfg, cpu_only=False)                   # already upgraded: not rewritten
    assert (f.stat().st_ino, f.stat().st_mtime_ns) == (once.st_ino, once.st_mtime_ns)
    # an operator who turned either off keeps that
    got["kscope-admin"].update(subclients=False, fair=False)
    installer.write_private(f, json.dumps({"agents": got}, indent=1) + "\n")
    installer.mint_secrets(cfg, cpu_only=False)
    kept = json.loads(f.read_text())["agents"]["kscope-admin"]
    assert (kept["subclients"], kept["fair"]) == (False, False)
    # sub-clients turned off before fair turns existed: fair is not added, since it needs them
    del kept["fair"]
    installer.write_private(f, json.dumps({"agents": dict(got, **{"kscope-admin": kept})}) + "\n")
    installer.mint_secrets(cfg, cpu_only=False)
    assert "fair" not in json.loads(f.read_text())["agents"]["kscope-admin"]


def test_an_older_installs_agent_token_becomes_the_owners_with_its_token_kept(tmp_path):
    cfg = tmp_path / "cfg"
    installer.mint_secrets(cfg, cpu_only=True)
    f = cfg / "studio.json"
    s = json.loads(f.read_text())
    del s["agents"]["agent"]["owner"]
    installer.write_private(f, json.dumps(s) + "\n")
    installer.mint_secrets(cfg, cpu_only=True)
    got = json.loads(f.read_text())
    assert got["agents"]["agent"] == dict(s["agents"]["agent"], owner="owner")
    assert (got["owner"], got["actor_key"]) == (s["owner"], s["actor_key"])
    assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_an_interrupted_upgrade_leaves_the_old_tokens_whole(tmp_path, monkeypatch):
    """The upgrade rewrites a secrets file: a temp file beside it, synced, then renamed over it. A
    failure before the rename leaves the old file as it was, readable, and no temp file behind."""
    cfg = tmp_path / "cfg"
    _old_kbox_tokens(cfg)
    f = cfg / "kbox-server-tokens.json"
    before = f.read_bytes()
    synced = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(installer.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd)))

    def crash(src, dst):
        if Path(dst).name == "kbox-server-tokens.json":
            raise OSError("power cut")
        real_replace(src, dst)
    monkeypatch.setattr(installer.os, "replace", crash)
    with pytest.raises(OSError, match="power cut"):
        installer.mint_secrets(cfg, cpu_only=False)
    assert synced                                                 # the new bytes reached disk first
    assert f.read_bytes() == before and json.loads(before)["agents"]["kscope-admin"]["token"] == "a" * 43
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert not [p.name for p in cfg.iterdir() if p.name.endswith(".tmp")]


@pytest.mark.parametrize("cpus,gib,ops", [
    (32, 89, "8"),                # a workstation
    (16, 32, "4"),
    (8, 16, "3"),                 # small: the serve's own 3
    (256, 2048, "16"),            # the cap on ops
    (64, 24, "3"),                # memory, not CPUs, decides
])
def test_the_serve_is_sized_from_the_box(monkeypatch, cpus, gib, ops):
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (cpus, gib * kernelgod.GiB))
    sizes, why = kernelgod.box_sizes({})
    assert sizes == {"KSCOPE_MAX_PARALLEL_OPS": ops}
    assert why == f"{ops} parallel ops, from {cpus} CPUs and {gib} GiB"


def test_an_operators_size_is_kept_and_said(monkeypatch):
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (32, 89 * kernelgod.GiB))
    sizes, why = kernelgod.box_sizes({"KSCOPE_MAX_PARALLEL_OPS": "5"})
    assert sizes == {"KSCOPE_MAX_PARALLEL_OPS": "5"}
    assert why == "5 parallel ops (set by KSCOPE_MAX_PARALLEL_OPS), from 32 CPUs and 89 GiB"


def test_the_box_size_is_the_cgroups_own(monkeypatch):
    """A systemd unit's CPUQuota and MemoryMax sit in the supervisor's own cgroup or one above it,
    which rsi_core.proc walks; the cgroup root alone would give the whole host."""
    from rsi_core import proc
    monkeypatch.setattr(proc, "effective_cpu_count", lambda: 2)
    monkeypatch.setattr(proc, "effective_ram_bytes", lambda: 8 * kernelgod.GiB)
    assert kernelgod.box_cpus_and_mem() == (2, 8 * kernelgod.GiB)
    monkeypatch.undo()
    cpus, mem = kernelgod.box_cpus_and_mem()
    assert cpus >= 1 and mem > 0


# Claude Code runs the header helper on every request, so it must be quick. This test judges that
# without wall time, which a busy box stretches. Its work is its own CPU time, which it reports through a pipe as it exits (RUSAGE_CHILDREN
# here would also count a child another thread of this process reaped). The waits that cost no CPU
# are refused where Python lets a test see them: an audit hook in the helper's own process ends it
# at a socket connect, bind or name lookup, a waiting file lock or a child started through
# subprocess, os.system, posix_spawn or fork, and a replaced time.sleep at a sleep (Python 3.12
# audits no sleep). Python raises no audit event for a wait through select, a threading event,
# asyncio, a signal or a blocking read, nor for a child that multiprocessing starts through
# _posixsubprocess, so this test does not see those.
_HEADER_HELPER_RUN = """\
import atexit, os, resource, runpy, sys
WAITS = {"time.sleep", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
         "socket.gethostbyaddr", "socket.getnameinfo", "fcntl.flock", "fcntl.lockf", "os.lockf",
         "subprocess.Popen", "os.system", "os.posix_spawn", "os.fork", "os.forkpty"}
WAITING_FCNTL = {7, 38}                 # F_SETLKW, F_OFD_SETLKW: a lock that waits for its turn
def refuse(event, args):
    if event in WAITS or (event == "fcntl.fcntl" and args[1] in WAITING_FCNTL):
        os.write(2, f"the header helper waited: {event}\\n".encode())
        os._exit(97)
def no_sleep(seconds):
    refuse("time.sleep", (seconds,))
import time
time.sleep = no_sleep
cpu_fd = int(sys.argv[1])
def report():
    r = resource.getrusage(resource.RUSAGE_SELF)
    os.write(cpu_fd, repr(r.ru_utime + r.ru_stime).encode())
atexit.register(report)
sys.argv = sys.argv[2:]
sys.path[0] = os.path.dirname(sys.argv[0])      # as a direct run of the script has it
sys.addaudithook(refuse)
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _run_header_helper(argv, env):
    """(returncode, stdout, stderr, CPU seconds) of one run of ``argv`` under _HEADER_HELPER_RUN."""
    rfd, wfd = os.pipe()
    try:
        r = subprocess.run([sys.executable, "-c", _HEADER_HELPER_RUN, str(wfd), *argv],
                           capture_output=True, text=True, env=env, timeout=30, pass_fds=(wfd,))
        os.close(wfd)
        wfd = None
        with os.fdopen(rfd) as f:
            rfd = None
            reported = f.read()
    finally:
        for fd in (rfd, wfd):
            if fd is not None:
                os.close(fd)
    return r.returncode, r.stdout, r.stderr, float(reported or "inf")


def test_the_header_helper_prints_the_token_as_json_fast_and_the_hints_carry_none(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / ".config/cudaexplorer"
    installer.mint_secrets(cfg, cpu_only=False)
    installer.write_mcp_configs(cfg, {"cpu_only": False, "port": 8800, "kbox_port": 8801},
                                tmp_path / ".local/bin/cudaexplorer")
    env = {k: v for k, v in os.environ.items() if k not in ("XDG_CONFIG_HOME", "PYTHONPATH")}
    env["HOME"] = str(tmp_path)
    for name, f in installer.TOKEN_FILE.items():
        code, out, err, cpu = _run_header_helper([str(SELFHOST / "kernelgod.py"), "mcp-headers", name], env)
        print(f"mcp-headers {name}: {cpu * 1000:.0f} CPU-ms")
        assert err == "" and code == 0, err
        assert json.loads(out) == {"Authorization": f"Bearer {(cfg / f).read_text().strip()}"}
        assert cpu < 1.0
    (cfg / "kbox-agent-token").unlink()
    r = subprocess.run([sys.executable, str(SELFHOST / "kernelgod.py"), "mcp-headers", "kbox"],
                       capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 2 and r.stdout == "" and "rerun the installer" in r.stderr
    capsys.readouterr()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    toks = [(cfg / "agent-token").read_text().strip(), json.loads((cfg / "studio.json").read_text())["owner"]]
    for client in ("claude", "codex"):
        assert kernelgod.cmd_mcp(SimpleNamespace(client=client)) == 0
        out = capsys.readouterr().out
        # the printed paths hold the run's random temp dir, which can spell "jq", raw,
        # JSON-escaped and shell-quoted, nested (headersHelper is a quoted command inside JSON
        # inside a quoted shell word). So each spelling of the temp dir is stripped with any run of
        # quotes and backslashes allowed between its characters, a JSON escape (\n, \t) reads as
        # a break, and the check looks for jq as a word of its own or the last part of a path
        # (/usr/bin/jq, jq-linux-amd64)
        prose = out
        for spelled in (str(tmp_path), json.dumps(str(tmp_path))[1:-1]):
            prose = re.sub("[\"'\\\\]*".join(map(re.escape, spelled)), "", prose)
        prose = re.sub(r"\\[ntr]", " ", prose)
        assert not any(t in out for t in toks) and not re.search(r"(?<![\w.-])jq(?!\w)", prose)
    kernelgod.cmd_mcp(SimpleNamespace(client="claude"))
    line = next(x for x in capsys.readouterr().out.splitlines() if "add-json --scope user kscope" in x)
    # the printed command's argv, as a shell splits it: the helper, and no token
    argv = shlex.split(line)
    assert json.loads(argv[-1])["headersHelper"].endswith("mcp-headers kscope")
    assert not any(t in a for t in toks for a in argv)


def test_the_published_script_carries_the_trees_installer_and_the_pin(tmp_path):
    out = tmp_path / "install.sh"
    build_bundle.write_script(out, "ghcr.io/o/kernelgod-bundle@sha256:" + "1" * 64, REPO)
    text = out.read_text()
    assert "KG_EMBEDDED='1'" in text and "@INSTALLER_PY@" not in text
    assert "KG_BUNDLE_PINNED='ghcr.io/o/kernelgod-bundle@sha256:" in text
    assert "def build_release(" in text
    assert subprocess.run(["sh", "-n", str(out)]).returncode == 0
    body = text.split("<<'KG_INSTALLER_PY'\n", 1)[1].rsplit("\nKG_INSTALLER_PY\n", 1)[0]
    compile(body, "installer.py", "exec")
    standalone = tmp_path / "installer.py"
    standalone.write_text(body)
    result = subprocess.run([sys.executable, "-I", "-c",
        "import runpy,sys; runpy.run_path(sys.argv[1],run_name='published')", str(standalone)],
        cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    # the --rev tree's own copy, never this checkout's
    src = tmp_path / "tree/studio/cloud/selfhost"
    src.mkdir(parents=True)
    (src / "install.sh").write_text("#!/bin/sh\nB='@BUNDLE@' E='@EMBEDDED@'\ncat <<'KG_INSTALLER_PY'\n"
                                    "@INSTALLER_PY@\nKG_INSTALLER_PY\n")
    (src / "installer.py").write_text("print('the --rev tree')\n")
    build_bundle.write_script(out, "", tmp_path / "tree")
    assert "print('the --rev tree')" in out.read_text()


@pytest.mark.linux
def test_the_published_script_marks_its_home_and_refuses_one_it_did_not_make(tmp_path):
    out = tmp_path / "install.sh"
    build_bundle.write_script(out, "", REPO)
    env = dict(os.environ, HOME=str(tmp_path), KG_HOME=str(tmp_path / "theirs"))
    (tmp_path / "theirs").mkdir()
    (tmp_path / "theirs/notes.txt").write_text("x")
    r = subprocess.run(["sh", str(out), "--cpu-only"], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 1 and "not a CUDA Explorer install" in r.stderr
    assert sorted(p.name for p in (tmp_path / "theirs").iterdir()) == ["notes.txt"]
    env["KG_HOME"] = str(tmp_path / "none")
    r = subprocess.run(["sh", str(out), "--uninstall"], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0 and "nothing is installed" in r.stdout and not (tmp_path / "none").exists()


def test_the_secret_scan_covers_every_layer(tmp_path, capsys):
    stages = {n: tmp_path / n for n in ("tree", "bin", "sched", "corpus", "stubs", "lock")}
    for d in stages.values():
        d.mkdir()
    (stages["tree"] / "a.py").write_text("x = 1\n")
    assert build_bundle.scan_layers(stages) >= 0
    assert "clean in" in capsys.readouterr().out
    for name in ("sched", "corpus", "stubs"):
        leak = stages[name] / "leak.bin"
        leak.write_bytes(b"\0\0ghp_" + b"A" * 36 + b"\0")
        with pytest.raises(SystemExit, match=f"{name}: "):
            build_bundle.scan_layers(stages)
        leak.unlink()


def _sched_stage(root: Path, when: int) -> Path:
    """A sched stage as bundle_pins --install leaves one: files copied from the bundle source,
    with its times (rsync -a)."""
    d = root / "sched"
    (d / "slim").mkdir(parents=True)
    for rel, data in (("SLIM.json", b"{}"), ("bra_rules.json", b"[1]"), ("slim/floors.sm_90a.zst", b"\x28\xb5")):
        (d / rel).write_bytes(data)
        os.utime(d / rel, (when, when))
    os.utime(d / "slim", (when, when))
    return d


def _stat_state(d: Path) -> dict:
    """What the stamp binds (bundle_pins.bundle_state): each checked path's size and mtime."""
    return {p.relative_to(d).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in [d / "SLIM.json", d / "bra_rules.json", d / "slim", *(d / "slim").iterdir()]}


def test_an_installed_sched_layer_keeps_the_times_its_stamp_binds_and_its_digest(tmp_path):
    t = build_bundle.LAYER_MTIME
    d = _sched_stage(tmp_path / "stage", 1_781_090_543)
    build_bundle.set_times(d, t)
    stamped = _stat_state(d)                                   # what --check --stamp records
    dg, _size, _raw = build_bundle.tar_gz(tmp_path / "stage", tmp_path / "sched.tar.gz", t)
    installer.extract(tmp_path / "sched.tar.gz", tmp_path / "rel")
    assert _stat_state(tmp_path / "rel/sched") == stamped
    # the same part staged at another time, by another commit's build, is the same blob
    d2 = _sched_stage(tmp_path / "stage2", 1_790_000_000)
    build_bundle.set_times(d2, t)
    assert build_bundle.tar_gz(tmp_path / "stage2", tmp_path / "sched2.tar.gz", t)[0] == dg
    # without the times set first, the extract no longer matches what was stamped
    d3 = _sched_stage(tmp_path / "stage3", 1_781_090_543)
    before = _stat_state(d3)
    build_bundle.tar_gz(tmp_path / "stage3", tmp_path / "sched3.tar.gz", t)
    installer.extract(tmp_path / "sched3.tar.gz", tmp_path / "rel3")
    assert _stat_state(tmp_path / "rel3/sched") != before


def test_setting_the_sched_times_never_touches_a_file_linked_from_outside(tmp_path):
    d = _sched_stage(tmp_path / "stage", 1_781_090_543)
    (tmp_path / "source.zst").write_bytes(b"x")
    os.link(tmp_path / "source.zst", d / "slim/linked.zst")
    with pytest.raises(SystemExit, match="2 links"):
        build_bundle.set_times(d, build_bundle.LAYER_MTIME)
    assert (tmp_path / "source.zst").stat().st_mtime != build_bundle.LAYER_MTIME


def _natives_tar(tmp: Path, names, **man) -> Path:
    files, man = {}, {"files": {}, **man}
    for n in names:
        data = f"native {n}".encode()
        files[f"bin/{n}"] = data
        man["files"][n] = {"path": f"bin/{n}", "sha256": hashlib.sha256(data).hexdigest()}
    files["MANIFEST.json"] = json.dumps(man).encode()
    p = tmp / f"natives-{len(names)}-{len(list(tmp.glob('natives-*')))}.tar.gz"
    p.write_bytes(_layer(files))
    return p


RECIPE = "a" * 64


def _stub_natives(paths=("cudaparsers",), recipe=RECIPE) -> str:
    """A natives.py with the constants build_bundle reads and the `recipe` command it runs."""
    return (f"import json, sys\nSOURCE_PATHS = {tuple(paths)!r}\n"
            f"if sys.argv[1:] == ['recipe']:\n    print(json.dumps({{'recipe_sha256': {recipe!r}}}))\n")


@pytest.fixture
def native_repo(tmp_path, monkeypatch):
    """A repo whose natives.py names cudaparsers as its only native source. The tarball is built
    at "built"; each other commit branches from "docs", which changes only a doc: "native" changes
    a native source, "recipe" the recipe, "grown" adds extra/ to SOURCE_PATHS with a file in it,
    and "other" changes other/, which only a manifest's own source_paths names. Its tarballs hold
    stand-ins, so the native libraries' load check (check_rust_libs, which scripts/test_native_libs.py
    runs on real builds) is a stand-in too."""
    monkeypatch.setattr(build_bundle, "check_rust_libs", lambda *a: None)
    repo = tmp_path / "repo"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, env=env,
                              capture_output=True, text=True).stdout.strip()

    def commit(files, base=None):
        if base:
            git("checkout", "-q", "--detach", base)
        for path, text in files.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text)
            git("add", path)
        git("commit", "-q", "-m", ", ".join(files))
        return git("rev-parse", "HEAD")

    repo.mkdir()
    git("init", "-q")
    nat = "studio/cloud/selfhost/natives.py"
    shas = {"built": commit({nat: _stub_natives(), "cudaparsers/edit.rs": "1", "other/z": "1"})}
    shas["docs"] = commit({"README.md": "docs"})
    shas["native"] = commit({"cudaparsers/edit.rs": "2"}, shas["docs"])
    shas["recipe"] = commit({nat: _stub_natives(recipe="b" * 64)}, shas["docs"])
    shas["grown"] = commit({nat: _stub_natives(("cudaparsers", "extra")), "extra/y": "1"}, shas["docs"])
    shas["other"] = commit({"other/z": "2"}, shas["docs"])
    return repo, shas


def _export(repo: Path, sha: str, dst: Path) -> Path:
    """The shipped commit's tree, as build_installer.export_tree makes it (git archive)."""
    if not dst.exists():
        dst.mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        arc = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", sha],
                             check=True, capture_output=True, env=env).stdout
        with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
            tf.extractall(dst, filter="data")
    return dst


def _from_tar(tmp_path, native_repo, names, rev, **man):
    repo, shas = native_repo
    man.setdefault("commit", shas["built"])
    man.setdefault("recipe_sha256", RECIPE)
    tar = _natives_tar(tmp_path, names, **man)
    return build_bundle.natives_from_tar(tar, tmp_path / f"keep-{tar.stem}", shas[rev],
                                         _export(repo, shas[rev], tmp_path / f"src-{rev}"), repo)


def test_a_partial_natives_set_is_refused_naming_each_missing_one(tmp_path, native_repo):
    names = list(build_bundle.NATIVES)
    assert sorted(_from_tar(tmp_path, native_repo, names, "built")) == sorted(names)
    part = [n for n in names if n not in ("zstd", "kbox_worker_daemon")]
    with pytest.raises(SystemExit, match="partial set: it has no zstd, kbox_worker_daemon"):
        _from_tar(tmp_path, native_repo, part, "built")


def test_natives_built_from_other_native_sources_are_refused(tmp_path, native_repo):
    names = list(build_bundle.NATIVES)
    # a later commit that changes no native source ships the same natives
    assert sorted(_from_tar(tmp_path, native_repo, names, "docs")) == sorted(names)
    with pytest.raises(SystemExit, match=r"1 native source file\(s\) differ at .*cudaparsers/edit.rs"
                                         r".*natives.py build --sha"):
        _from_tar(tmp_path, native_repo, names, "native")
    # the shipped commit's own SOURCE_PATHS count, read from its tree
    with pytest.raises(SystemExit, match=r"differ at .*\(extra/y\)"):
        _from_tar(tmp_path, native_repo, names, "grown")
    # and so do the paths the manifest says the build read
    assert sorted(_from_tar(tmp_path, native_repo, names, "other")) == sorted(names)
    with pytest.raises(SystemExit, match=r"differ at .*\(other/z\)"):
        _from_tar(tmp_path, native_repo, names, "other", source_paths=["other"])
    # a manifest path is a path, never git pathspec magic that drops a real change
    with pytest.raises(SystemExit, match=r"differ at .*cudaparsers/edit.rs"):
        _from_tar(tmp_path, native_repo, names, "native", source_paths=[":(exclude)cudaparsers"])


def test_natives_from_another_recipe_are_refused(tmp_path, native_repo):
    names = list(build_bundle.NATIVES)
    with pytest.raises(SystemExit, match=r"built by another recipe \(aaaaaaaaaaaa\) .* \(bbbbbbbbbbbb\)"):
        _from_tar(tmp_path, native_repo, names, "recipe")
    with pytest.raises(SystemExit, match=r"built by another recipe \(None\)"):
        _from_tar(tmp_path, native_repo, names, "docs", recipe_sha256=None)


@pytest.mark.parametrize("commit", ["", "--no-patch", "--output=x", "-R", "HEAD", 12345, None])
def test_a_manifest_commit_that_is_not_a_sha_is_refused_by_name(tmp_path, native_repo, commit):
    with pytest.raises(SystemExit, match="names no commit sha"):
        _from_tar(tmp_path, native_repo, list(build_bundle.NATIVES), "native", commit=commit)
    assert not (tmp_path / "x").exists() and not (Path.cwd() / "x").exists()


def test_an_unknown_commit_and_an_inherited_git_dir(tmp_path, native_repo, monkeypatch):
    names = list(build_bundle.NATIVES)
    with pytest.raises(SystemExit, match="cannot compare the commit it was built from"):
        _from_tar(tmp_path, native_repo, names, "built", commit="7" * 40)
    # a GIT_DIR inherited from a hook names another repo; the check still reads the one it was given
    other = tmp_path / "other-repo"
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert sorted(_from_tar(tmp_path, native_repo, names, "docs")) == sorted(names)


def test_a_shipped_natives_py_the_check_cannot_read_is_refused_by_name(tmp_path):
    for i, text in enumerate(["", "SOURCE_PATHS = _A + ('x',)\n", "SOURCE_PATHS = ()\n"]):
        src = tmp_path / f"src{i}"
        (src / "studio/cloud/selfhost").mkdir(parents=True)
        (src / "studio/cloud/selfhost/natives.py").write_text(text)
        with pytest.raises(SystemExit, match="natives cannot be checked"):
            build_bundle._natives_constants(src)
    with pytest.raises(SystemExit, match="natives cannot be checked"):
        build_bundle._natives_constants(tmp_path / "no-natives-py")
    # an annotated assignment is read like a plain one
    (tmp_path / "src9/studio/cloud/selfhost").mkdir(parents=True)
    (tmp_path / "src9/studio/cloud/selfhost/natives.py").write_text(
        "SOURCE_PATHS: tuple = ('a',)\n")
    assert build_bundle._natives_constants(tmp_path / "src9") == ("a",)


def test_the_recipe_command_prints_this_trees_recipe_hash():
    run = [sys.executable, str(SELFHOST / "natives.py"), "recipe"]
    got = [json.loads(subprocess.run(run, cwd=REPO, check=True, capture_output=True, text=True,
                                     timeout=120).stdout)["recipe_sha256"] for _ in range(2)]
    assert got[0] == got[1] and len(got[0]) == 64 and int(got[0], 16) >= 0
    assert build_bundle._recipe_sha256(REPO) == got[0]


def test_the_natives_recipe_and_their_nvdisasm_ignore_the_oracle_selection():
    """natives.py reads nvdisasm only for cudaparsers' tests, so a building shell's KG_ORACLE_BUILD
    neither moves its pin nor makes the recipe refuse for a wheel it has no sha256 of."""
    run = [sys.executable, str(SELFHOST / "natives.py"), "recipe"]
    env = {k: v for k, v in os.environ.items() if k not in ("KG_ORACLE_BUILD", "KG_TOOLKIT_EPOCH")}
    got = [subprocess.run(run, cwd=REPO, capture_output=True, text=True, timeout=120, env={**env, **extra})
           for extra in ({}, {"KG_ORACLE_BUILD": "13.5.37"})]
    assert [r.returncode for r in got] == [0, 0], got[1].stdout + got[1].stderr
    assert got[0].stdout == got[1].stdout
    probe = ("import sys; sys.path[:0] = sys.argv[1:]; import natives; "
             "print([r.split(' ')[0] for r in natives._wheel_requirements() if 'nvdisasm' in r])")
    pythonpath = [str(SELFHOST), str(REPO / "studio/kerneltools/python"), str(REPO / "core")]
    out = subprocess.run([sys.executable, "-c", probe, *pythonpath], cwd=REPO, capture_output=True, text=True,
                         timeout=120, env={**env, "KG_ORACLE_BUILD": "13.5.37"})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "['nvidia-cuda-nvdisasm==13.5.37']"


def test_kg_edge_is_built_with_the_natives_and_ships_in_bin_where_the_gateway_install_takes_it():
    """kg-edge, the gateway in Rust that proxy.py execs, is a native: its sources are natives sources (so a hot
    update that changes them needs a full bundle), natives.py builds and collects it, and the bundle puts it in the
    release's bin/, where an operator takes it from to install beside proxy.py."""
    import natives
    assert "studio/gateway/kg-edge" in natives.SOURCE_PATHS
    step, = [s for s in natives.STEPS if s[0] == "kg-edge"]
    assert step[1] == "src/studio/gateway/kg-edge" and "cargo build --release --locked" in step[2]
    assert natives.COLLECT["bin/kg-edge"] == "src/studio/gateway/kg-edge/target/release/kg-edge"
    assert build_bundle.NATIVES["kg-edge"] == "bin/kg-edge"


def test_the_kernelbox_worker_ships_in_bin_where_path_finds_it(tmp_path):
    assert build_bundle.NATIVES["kbox_worker_daemon"] == "bin/kbox_worker_daemon"
    # kernelbox's own lookup, from a package whose build path holds no worker (as in a release)
    pkg = tmp_path / "py/kernelbox"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    src = REPO / "studio/kernelbox/python/kernelbox"
    for n in ("_runtime_paths.py", "_compile_helpers.py"):
        shutil.copyfile(src / n, pkg / n)
    rel_bin = tmp_path / "rel/bin"
    rel_bin.mkdir(parents=True)
    (rel_bin / "kbox_worker_daemon").write_text("#!/bin/sh\n")
    (rel_bin / "kbox_worker_daemon").chmod(0o755)
    env = kernelgod.child_env(tmp_path / "rel", {"cpu_only": True}, ports={})
    env["PYTHONPATH"] = f"{tmp_path / 'py'}:{REPO / 'studio/kerneltools/python'}"
    r = subprocess.run([sys.executable, "-c", "from kernelbox._runtime_paths import _find_worker_daemon as f; print(f())"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(rel_bin / "kbox_worker_daemon")


def test_an_isolated_python_of_the_release_finds_its_sources(tmp_path):
    """An ephemeral serve's jailed workers run `python -I`, which ignores PYTHONPATH: the release
    venv's .pth file lists the same directories the children get on PYTHONPATH."""
    rel = tmp_path / "rel"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(rel / "venv")], check=True, timeout=60)
    src = rel / "repo/studio/kernelscope/src"
    src.mkdir(parents=True)
    (src / "kg_pth_probe.py").write_text("WHERE = 'release'\n")
    installer.write_release_pth(rel)
    r = subprocess.run([str(rel / "venv/bin/python"), "-I", "-c", "import kg_pth_probe; print(kg_pth_probe.WHERE)"],
                       capture_output=True, text=True, timeout=30, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and r.stdout.strip() == "release", r.stderr
    pth = next((rel / "venv/lib").glob("python3*/site-packages/kernelgod-release.pth")).read_text().split()
    assert pth == kernelgod.child_env(rel, {"cpu_only": True}, ports={})["PYTHONPATH"].split(":")


def test_the_release_pth_changes_nothing_a_normal_child_imports(tmp_path):
    """A supervisor's child runs through KG_HOME/current with PYTHONPATH set: the .pth may only add,
    after everything else, real spellings of directories already on its path, so every package
    resolves to the same file with or without it."""
    home = tmp_path / "kg"
    rel = home / "releases/abc-cpu"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(rel / "venv")], check=True, timeout=60)
    (rel / "repo").symlink_to(REPO)
    (home / "current").symlink_to("releases/abc-cpu")
    env = kernelgod.child_env(home / "current", {"cpu_only": True}, ports={})
    probe = ("import importlib.util as u, json, sys; print(json.dumps({'path': sys.path, 'mods': "
             "{m: u.find_spec(m).origin for m in ('kerneltools', 'lineinfo_split', 'kernelbox')}}))")

    def child():
        r = subprocess.run([str(home / "current/venv/bin/python"), "-c", probe], env=env,
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)
    before = child()
    installer.write_release_pth(rel)
    after = child()
    assert after["mods"] == before["mods"]
    n = len(before["path"])
    assert after["path"][:n] == before["path"]                 # nothing moved or was put in front
    on_path = {os.path.realpath(p) for p in env["PYTHONPATH"].split(":")}
    assert after["path"][n:] and all(os.path.realpath(p) in on_path for p in after["path"][n:])


def test_the_release_pth_names_real_paths(tmp_path):
    """A job's sandbox binds real directories only: a home reached through a link is resolved."""
    real = tmp_path / "disk/rel"
    (real / "venv/lib/python3.12/site-packages").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "disk")
    installer.write_release_pth(tmp_path / "link/rel")
    lines = (real / "venv/lib/python3.12/site-packages/kernelgod-release.pth").read_text().split()
    assert lines and all(x.startswith(str(real.resolve())) for x in lines)


def test_the_childrens_env_pins_the_safe_flag_policy_and_finds_the_bundles_programs(tmp_path, monkeypatch):
    monkeypatch.setenv("KBOX_MCP_URL", "http://example/mcp")
    monkeypatch.setenv("KSCOPE_NVCC_FLAGS_POLICY", "arbitrary")
    monkeypatch.setenv("NVCC_CCBIN", "/usr/bin/gcc-9")
    monkeypatch.setenv("KG_HOME", str(tmp_path))
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    root = tmp_path / "current"
    env = kernelgod.child_env(root, {"cpu_only": True}, ports=ports)
    assert env["KSCOPE_NVCC_FLAGS_POLICY"] == "safe" and env["KG_CPU_ONLY"] == "1"
    assert not any(k.startswith("KBOX_MCP_") for k in env) and "NVCC_CCBIN" not in env
    assert env["PATH"].split(":")[:3] == [str(root / "hostbin"), str(root / "cuda/bin"), str(root / "bin")]
    (root / "bin").mkdir(parents=True)
    (root / "bin/zstd").write_text("#!/bin/sh\n")
    (root / "bin/zstd").chmod(0o755)
    assert shutil.which("zstd", path=env["PATH"]) == str(root / "bin/zstd")
    # every cache a child writes is under KG_HOME, which uninstall removes
    assert all(env[k].startswith(str(tmp_path / "cache"))
               for k in ("XDG_CACHE_HOME", "KSCOPE_FN_PRODUCT_MEMO_DIR", "SASS_ISA_CACHE"))
    gpu = kernelgod.child_env(root, {"cpu_only": False}, ports=ports)
    assert gpu["KBOX_MCP_URL"] == "http://127.0.0.1:4/mcp" and "KG_CPU_ONLY" not in gpu


def test_the_childrens_env_pins_every_engine_name_over_an_inherited_one(tmp_path, monkeypatch):
    """The env filter keeps an inherited SYNTH_SASS_BIN (it does not start with SASS_), and
    rsi_core.paths.sass_bin refuses engine names that disagree, so the release sets every name to
    its own engine."""
    from rsi_core import paths
    for n in paths.SASS_BIN_ENV:
        monkeypatch.setenv(n, "/old/hand-set/sass")
    root = tmp_path / "current"
    env = kernelgod.child_env(root, {"cpu_only": True}, ports={})
    assert {n: env.get(n) for n in paths.SASS_BIN_ENV} == paths.sass_bin_env(root / "bin/sass")


@pytest.fixture
def kghome(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=False)
    return tmp_path / "kg"


def test_the_bundle_path_secret_is_private_kept_and_reaches_the_serve_and_door_by_file(
        tmp_path, kghome, monkeypatch, door_globals_put_back):
    """The KernelBox bundle's path secret: 64 hex digits in a mode-600 file, minted at install and
    kept on a rerun (the page's address stays), minted by the supervisor for an install from
    before it (a hot update), replaced when anyone else may read it, and handed to the serve by
    file and to the door, never in an environment value or an argument."""
    import re
    import frontdoor
    cfg = tmp_path / ".config/cudaexplorer"
    tok = cfg / installer.BUNDLE_TOKEN_FILE
    first = tok.read_text().strip()
    assert re.fullmatch(r"[0-9a-f]{64}", first) and stat.S_IMODE(tok.stat().st_mode) == 0o600
    installer.mint_secrets(cfg, cpu_only=False)
    assert tok.read_text().strip() == first
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                               {"cpu_only": True, "page_only": True})
    serve = next(c for c in sup.children if c.name == "serve")
    assert serve.env["KSCOPE_KBOX_BUNDLE_TOKEN_FILE"] == str(tok)
    assert first not in json.dumps(serve.env) + " ".join(serve.argv)
    seen, real_make_server = {}, frontdoor.make_server
    monkeypatch.setattr(frontdoor, "make_server", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(frontdoor, "serve_in_thread", lambda srv: None)
    sup.start_door()
    assert seen["bundle_token"] == first
    tok.unlink()
    again = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                                 {"cpu_only": True})
    minted = tok.read_text().strip()
    assert again.bundle_token == minted != first and stat.S_IMODE(tok.stat().st_mode) == 0o600
    tok.chmod(0o640)
    assert installer.bundle_token(cfg) != minted and stat.S_IMODE(tok.stat().st_mode) == 0o600
    # a reload keeps the door up, and the door takes the secret the reload re-minted
    door = real_make_server("127.0.0.1", 0, frontdoor.Tokens(json.dumps({"owner": "o" * 32})),
                            b"k" * 32, bundle_token=again.bundle_token)
    try:
        again.door = door
        tok.chmod(0o640)
        again.configure()
        rotated = tok.read_text().strip()
        assert rotated != minted and door.RequestHandlerClass.bundle_token == rotated
    finally:
        door.server_close()


def _supervised_viewer(kghome, preview="off"):
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    cfg = {"cpu_only": True, "preview": preview}
    sup = kernelgod.Supervisor(kghome / "current", kghome / "data/kscope", kghome / "logs", ports, cfg)
    return next(c for c in sup.children if c.name == "viewer")


def test_a_private_viewer_without_a_subset_gets_no_bundled_search_helper(tmp_path, kghome, monkeypatch):
    root = kghome / "current"
    src = tmp_path / "src"
    engine = src / "studio/kernelbox/build/modal-bins/sass"
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"sass")
    (src / "cudaparsers").mkdir()
    (src / "cudaparsers/LICENSE").write_text("license")
    with monkeypatch.context() as m:
        m.setattr(build_bundle, "pinned_sass", lambda src: engine)
        m.setattr(build_bundle, "host_natives", lambda *a: {"cuda-edit": engine})
        build_bundle.stage_bin(src, root, None, True, A)
    (root / ".complete").write_text(json.dumps({"commit": A}))
    monkeypatch.delenv("VIEWER_PUBLIC", raising=False)
    monkeypatch.delenv("CORPUS_INDEX_BIN", raising=False)
    viewer = _supervised_viewer(kghome)
    assert viewer.argv[viewer.argv.index("--corpus") + 1] == "auto"
    assert viewer.argv[viewer.argv.index("--corpus-expected") + 1] == "0"
    assert "CORPUS_INDEX_BIN" not in viewer.env
    assert shutil.which("corpus-index", path=viewer.env["PATH"]) != str(root / "bin/corpus-index")
    assert shutil.which("cuda-edit", path=viewer.env["PATH"]) == str(root / "bin/cuda-edit")


@pytest.mark.parametrize("preview,setting,public", [
    ("off", None, False), ("off", " 0 ", False), ("off", " 1\t", True), ("public", "0", True),
])
def test_the_viewer_expects_only_the_search_members_in_its_release(kghome, monkeypatch, preview, setting, public):
    root = kghome / "releases" / f"{A}-cpu"
    (root / "corpus/sm_75").mkdir(parents=True)
    (root / "corpus/sm_75/meta.json").write_text("{}")
    (kghome / "current").symlink_to(root)
    if setting is None:
        monkeypatch.delenv("VIEWER_PUBLIC", raising=False)
    else:
        monkeypatch.setenv("VIEWER_PUBLIC", setting)
    ambient = {k: str(kghome / "ambient" / k) for k in ("CORPUS_INDEXES", "CORPUS_INDEX", "CORPUS_INDEX_BIN",
                                                       "SRC_CORPUS_INDEX", "SRC_CORPUS_INDEXES", "VIEWER_CORPUS_ROOT")}
    for key, value in ambient.items():
        monkeypatch.setenv(key, value)
    empty = _supervised_viewer(kghome, preview)
    assert empty.argv[empty.argv.index("--corpus-expected") + 1] == "0"
    assert empty.argv[empty.argv.index("--corpus") + 1] == ("explicit" if public else "auto")
    assert {k: empty.env[k] for k in ambient if k in empty.env} == ({} if public else ambient)
    members = ["sm_90a", "sm_120a"]
    overrides = ("VIEWER_CORPUS", "VIEWER_CORPUS_EXPECTED", "VIEWER_WITNESSES", "VIEWER_WITNESSES_MAP")
    for key in overrides:
        monkeypatch.setenv(key, "ambient")
    (root / ".complete").write_text(json.dumps({"commit": A, "corpus_arches": members}))
    for a in members:
        (root / "corpus" / a).mkdir()
    full = _supervised_viewer(kghome, preview)
    assert full.argv[full.argv.index("--corpus-expected") + 1] == "1"
    assert full.argv[full.argv.index("--corpus") + 1] == "explicit"
    assert full.env["CORPUS_INDEXES"].split(os.pathsep) == [str(root / "corpus" / a) for a in members]
    assert full.env["CORPUS_INDEX_BIN"] == str(root / "bin/corpus-index")
    assert ambient.keys() & full.env.keys() == {"CORPUS_INDEXES", "CORPUS_INDEX_BIN"}
    assert not set(overrides) & full.env.keys()


@pytest.mark.parametrize("link", ["member_inside", "member_outside", "parent_outside"])
def test_the_supervisor_refuses_redirected_corpus_directories(kghome, tmp_path, link, capsys):
    root = kghome / "releases" / f"{A}-cpu"
    root.mkdir(parents=True)
    (kghome / "current").symlink_to(root)
    (root / ".complete").write_text(json.dumps({"commit": A, "corpus_arches": ["sm_90a"]}))
    target = (root if link == "member_inside" else tmp_path) / "other"
    (target / "sm_90a").mkdir(parents=True)
    if link == "parent_outside":
        (root / "corpus").symlink_to(target)
    else:
        (root / "corpus").mkdir()
        (root / "corpus/sm_90a").symlink_to(target / "sm_90a")
    with pytest.raises(SystemExit) as refused:
        _supervised_viewer(kghome, "public")
    assert refused.value.code == kernelgod.EX_CONFIG
    assert re.search("cudaexplorer: the corpus member .*sm_90a.*so nothing was started", capsys.readouterr().err)


def test_the_serve_requires_the_doors_signature_and_builds_for_the_installs_arch(tmp_path, kghome):
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}

    def serve(cfg):
        sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports, cfg)
        return next(c for c in sup.children if c.name == "serve")
    s = serve({"cpu_only": True, "arch": "sm_90a"})
    assert s.env["KSCOPE_REQUIRE_PRINCIPAL"] == "1" and "KSCOPE_ACTOR_KEY" in s.env
    assert s.argv[s.argv.index("--arch") + 1] == "sm_90a" and "--cpu-only" in s.argv
    old = serve({"cpu_only": True}).argv                    # an older install.json: sm_90a
    assert old[old.index("--arch") + 1] == "sm_90a"
    g = serve({"cpu_only": False, "arch": "sm_120a"})
    assert g.argv[g.argv.index("--arch") + 1] == "sm_120a" and "--cpu-only" not in g.argv
    assert g.env["KSCOPE_REQUIRE_PRINCIPAL"] == "1"
    assert "--arch" not in serve({"cpu_only": False}).argv   # an older install.json on a GPU box
    # every start path has its directories: logs/ (the seed's log), run/, tmp/
    assert all((kghome / d).is_dir() for d in ("logs", "run", "tmp"))


def test_the_serve_alone_gets_the_operators_bundle_dir_and_a_smoke_none(tmp_path, kghome, monkeypatch):
    """KSCOPE_KBOX_BUNDLE_DIR reaches the serve from the launcher's environment (child_env drops every
    other KSCOPE_ name), and only the serve. A smoke's serve gets none of the live serve's, and the
    removed no-retention serve's directories reach no child."""
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (16, 61 * kernelgod.GiB))
    assert kernelgod.OPERATOR_PATHS == ("KSCOPE_KBOX_BUNDLE_DIR", "KSCOPE_H5_ROOTS")
    gone = ("KSCOPE_EPH_FASTLOAD_DIR", "KSCOPE_PRESETS_DIR", "KSCOPE_LOWRET_DIR", "KSCOPE_GPU_JOB_SLOTS")
    for k in ("KSCOPE_KBOX_BUNDLE_DIR", *gone):
        monkeypatch.setenv(k, f"/srv/kg/{k.lower()}")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                               {"cpu_only": False, "arch": "sm_120a"})
    c = {ch.name: ch for ch in sup.children}
    assert c["serve"].env["KSCOPE_KBOX_BUNDLE_DIR"] == "/srv/kg/kscope_kbox_bundle_dir"
    assert not any(k in c[n].env for n in ("viewer", "kbox") for k in ("KSCOPE_KBOX_BUNDLE_DIR", *gone))
    assert not any(k in c["serve"].env for k in (*gone, "KSCOPE_EPH_BAKE"))
    smoke = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                                 {"cpu_only": False, "arch": "sm_120a"}, operator_paths={})
    serve = next(ch for ch in smoke.children if ch.name == "serve")
    assert "KSCOPE_KBOX_BUNDLE_DIR" not in serve.env


def test_an_install_with_your_modal_gpu_off_hands_its_serve_no_bundle_and_says_off(tmp_path, kghome, monkeypatch):
    """install.json's own_gpu "off" (installer --own-gpu off): the serve gets KSCOPE_OWN_GPU=off, which turns its
    relay, its setup and its bundle off (serve/kbox_link.py turned_off), and not the operator's bundle directory."""
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (16, 61 * kernelgod.GiB))
    monkeypatch.setenv("KSCOPE_KBOX_BUNDLE_DIR", "/srv/kg/bundles")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    for cfg, off in (({}, False), ({"own_gpu": "off"}, True)):
        sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                                   {"cpu_only": False, "arch": "sm_120a", **cfg})
        serve = next(ch for ch in sup.children if ch.name == "serve")
        assert (serve.env.get("KSCOPE_OWN_GPU") == "off") == off
        assert ("KSCOPE_KBOX_BUNDLE_DIR" in serve.env) == (not off), cfg


def test_a_reload_keeps_the_constructors_paths(tmp_path, kghome, monkeypatch):
    """configure() runs at start and again at every reload (a hot update's SIGHUP), so what the
    constructor was given must still reach the serve the second time (kernelgod#306: every supervised
    install died at start with UnboundLocalError on operator_paths)."""
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (16, 61 * kernelgod.GiB))
    # any operator path will do (KSCOPE_KBOX_BUNDLE_DIR today)
    name = kernelgod.OPERATOR_PATHS[-1]
    monkeypatch.setenv(name, "/srv/kg/path")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    for kw, want in (({}, "/srv/kg/path"), ({"operator_paths": {}}, None),
                     ({"operator_paths": {name: "/own"}}, "/own")):
        sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                                   {"cpu_only": False, "arch": "sm_120a"}, **kw)
        for _ in range(2):
            sup.configure()
            serve = next(ch for ch in sup.children if ch.name == "serve")
            # the constructor's own paths, or with none the operator's, read from the environment each time
            assert serve.env.get(name) == want


def test_the_serve_gets_the_boxs_sizes_and_kernelbox_room_for_every_user(tmp_path, kghome, monkeypatch, capsys):
    """The supervisor hands the serve its sizes (box_sizes) and says why in one line; an operator's
    KSCOPE_MAX_PARALLEL_OPS wins, and every other KSCOPE_ name of the launcher's is still dropped. Its KernelBox counts all the serve's users under one token, so the cap on
    unfinished batches is raised to fit them."""
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (32, 89 * kernelgod.GiB))
    monkeypatch.setenv("KSCOPE_OPEN_KEYS", "1")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}

    def children(cfg):
        sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports, cfg)
        return {c.name: c for c in sup.children}
    c = children({"cpu_only": False, "arch": "sm_120a"})
    assert c["serve"].env["KSCOPE_MAX_PARALLEL_OPS"] == "8" and "KSCOPE_MEM_MAX" not in c["serve"].env
    assert "KSCOPE_OPEN_KEYS" not in c["serve"].env
    assert c["kbox"].env["KBOX_MCP_BATCH_PER_AGENT_CAP"] == "32"
    assert c["kbox"].argv[c["kbox"].argv.index("--gpu-concurrency") + 1] == str(kernelgod.KBOX_GPU_CONCURRENCY) == "1"
    assert "cudaexplorer: sizing the serve: 8 parallel ops, from 32 CPUs and 89 GiB" in capsys.readouterr().out
    # fair turns: the owner is the admin, and KernelBox weighs each person's turn and holds a person's
    # clicks and their agents' runs in one bucket
    assert c["serve"].env["KSCOPE_ADMINS"] == "owner"
    fair_env = ("KBOX_MCP_PRIORITY_SCHED", "KBOX_MCP_RPM", "KBOX_MCP_BURST", "KBOX_MCP_LLM_MIN_SHARE",
                "KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S")
    # a direct agent's llm-class runs keep a quarter of the GPU, and no eval is clamped
    assert {k: c["kbox"].env[k] for k in fair_env} == {
        "KBOX_MCP_PRIORITY_SCHED": "1", "KBOX_MCP_RPM": "120", "KBOX_MCP_BURST": "20",
        "KBOX_MCP_LLM_MIN_SHARE": "0.25", "KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S": "0"}
    # its own calls go as its token, which allows sub-clients, so each user's go as one of them
    assert c["serve"].env["KBOX_MCP_CLIENT_ID"] == c["serve"].env["KSCOPE_KBOX_TOKEN_NAME"] == "kscope-admin"
    monkeypatch.setenv("KSCOPE_MAX_PARALLEL_OPS", "5")
    # the removed no-retention serve's budget is dropped like any other KSCOPE_ name
    monkeypatch.setenv("KSCOPE_MEM_MAX", "20g")
    s = children({"cpu_only": True})["serve"]
    assert s.env["KSCOPE_MAX_PARALLEL_OPS"] == "5" and "KSCOPE_MEM_MAX" not in s.env
    assert "KSCOPE_KBOX_TOKEN_NAME" not in s.env and "KBOX_MCP_CLIENT_ID" not in s.env
    # a token whose sub-clients the operator turned off: every call goes as the serve, as before
    f = kernelgod.config_dir() / "kbox-server-tokens.json"
    toks = json.loads(f.read_text())
    toks["agents"]["kscope-admin"].update(subclients=False, fair=False)
    installer.write_private(f, json.dumps(toks) + "\n")
    c = children({"cpu_only": False, "arch": "sm_120a"})
    assert "KSCOPE_KBOX_TOKEN_NAME" not in c["serve"].env
    assert not set(fair_env) & set(c["kbox"].env)
    toks["agents"]["kscope-admin"].update(subclients=False, fair=True)      # fair alone means nothing
    installer.write_private(f, json.dumps(toks) + "\n")
    assert not set(fair_env) & set(children({"cpu_only": False, "arch": "sm_120a"})["kbox"].env)


def test_a_probe_straight_to_the_serve_is_signed_as_the_door_signs():
    h = kernelgod.signed_owner("the-actor-key")
    want = hmac.new(b"the-actor-key", f"{h['X-KScope-Actor-Ts']}\nowner".encode(), "sha256").hexdigest()
    assert h["X-KScope-Actor"] == "owner" and h["X-KScope-Actor-Sig"] == want
    assert abs(int(h["X-KScope-Actor-Ts"]) - time.time()) < 5


class _Stranger(BaseHTTPRequestHandler):
    """Another program on our port: 200, with its own body, to every request."""
    body = b"hello from someone else"

    def log_message(self, *a):
        pass

    def _answer(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)
    do_GET = do_POST = _answer


@pytest.fixture
def stranger():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stranger)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_a_stranger_on_a_port_is_never_taken_for_ours(stranger, capsys):
    base = f"http://127.0.0.1:{stranger}"
    assert not kernelgod.serve_ready(base, {})
    assert not kernelgod.viewer_ready(base)
    assert not kernelgod.door_ready(stranger, "abc")
    assert not kernelgod.kbox_ready(stranger, "t")
    _Stranger.body = json.dumps({"schema": kernelgod.SERVE_SCHEMA, "serve_mode": {}}).encode()
    try:
        assert kernelgod.serve_ready(base, {})            # the serve's own reply is
    finally:
        _Stranger.body = b"hello from someone else"
    with pytest.raises(SystemExit) as e:
        kernelgod.check_ports({"door": installer.free_port(), "serve": stranger, "viewer": installer.free_port(),
                               "kbox": stranger}, {"cpu_only": True})
    assert e.value.code == kernelgod.EX_CONFIG
    err = capsys.readouterr().err
    assert f"port {stranger} (CUDA Explorer) is taken" in err and "rerun the installer" in err


def test_the_viewer_is_known_by_this_releases_title_or_the_last_ones(stranger, monkeypatch):
    """the ISA viewer's tab reads "SASS Encyclopedia". This CLI knows the viewer by that title or by the one
    before it, "ISA Viewer ·", so it judges an older viewer ready too. An older release's CLI, which knows the viewer
    only by the old title, judges a hot update onto this one, so it must judge this page ready too."""
    base = f"http://127.0.0.1:{stranger}"
    page = (REPO / "sass-isa/viewer/index.html").read_bytes()
    try:
        older = "<html><title>ISA Viewer · NVIDIA SASS</title>".encode()
        # this page also carries the old title's bytes, so a page with the new title alone shows this CLI knows it
        newer = b"<html><title>SASS Encyclopedia</title>"
        for name, body in (("this page", page), ("an older page", older), ("a page with this title alone", newer)):
            _Stranger.body = body
            assert kernelgod.viewer_ready(base), name
        _Stranger.body = b"<html><title>KernelScope</title>"      # another page with a title of its own
        assert not kernelgod.viewer_ready(base)
        # this page as an older release's CLI judges it (its VIEWER_MARK), and as a CLI that knows only the new title
        _Stranger.body = page
        for marks in ((b"<title>ISA Viewer",), (b"<title>SASS Encyclopedia",)):
            monkeypatch.setattr(kernelgod, "VIEWER_MARKS", marks)
            assert kernelgod.viewer_ready(base), marks
    finally:
        _Stranger.body = b"hello from someone else"
    assert not kernelgod.viewer_ready(base)


def test_viewer_readiness_requires_port_is_ours(monkeypatch):
    """another user's process answering with the viewer's title on the viewer port must never mark
    viewer_up or pass not_ready when port_is_ours(viewer_port) is False."""
    sec = {"owner": "o" * 32, "actor_key": "k"}
    ports = {"door": 9001, "serve": 9002, "viewer": 9003, "kbox": 9004}
    cfg = {"cpu_only": True}
    for name in ("door_ready", "serve_ready", "viewer_ready"):
        monkeypatch.setattr(kernelgod, name, lambda *a: True)

    # First check Supervisor.start_child watcher condition for "viewer"
    class FakeChild:
        name = "viewer"
        env = {}
        proc = None

        def alive(self):
            return True

        def start(self):
            pass

    sup = object.__new__(kernelgod.Supervisor)
    sup.root = Path("/nonexistent/current")
    sup.serving, sup.rewrite_record = set(), None
    sup.ports, sup.secrets, sup.stopping = ports, sec, threading.Event()
    sup.serve_up, sup.viewer_up = threading.Event(), threading.Event()
    captured = []
    done = threading.Event()

    def fake_watch_up(child, check, ev):
        captured.append((check, ev))
        done.set()
    sup._watch_up = fake_watch_up

    ours = {"viewer": False}
    monkeypatch.setattr(kernelgod, "port_is_ours", lambda p: True if p != 9003 else ours["viewer"])
    monkeypatch.setattr(kernelgod, "release_stamps", lambda r: {})

    assert kernelgod.not_ready(ports, cfg, sec, "d") == ["the SASS ISA Viewer"]
    sup.start_child(FakeChild())
    assert done.wait(5)
    assert len(captured) == 1
    check_fn, ev = captured[0]
    assert ev is sup.viewer_up
    assert check_fn() is False

    ours["viewer"] = True
    assert kernelgod.not_ready(ports, cfg, sec, "d") == []
    assert check_fn() is True


@pytest.mark.linux
def test_the_door_sends_nothing_to_a_program_of_another_users_on_a_backends_port(tmp_path, kghome, monkeypatch):
    """viewer_up and serve_up are proven once, and stay set until the supervisor's tick sees the child gone,
    so a program of another user's that takes the port after the viewer or the serve exits would be served in that
    window. The door checks each connection's other end (peer_uid) before it sends the request: such a program gets
    no request, and so no owner signature, and the person gets a 502, never its page."""
    import http.client
    import frontdoor
    secrets_ = kernelgod.read_secrets()
    seen = []

    class Stranger(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append(dict(self.headers))
            raw = b"<html><head><title>ISA Viewer</title></head><body>from someone else</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
    stranger = ThreadingHTTPServer(("127.0.0.1", 0), Stranger)
    threading.Thread(target=stranger.serve_forever, daemon=True).start()
    ports = {"door": 0, "serve": stranger.server_address[1], "viewer": stranger.server_address[1], "kbox": 4}
    sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                               {"cpu_only": True, "page_only": True})
    sup.viewer_up.set()                     # both proven up before the children exited
    sup.serve_up.set()
    monkeypatch.setattr(frontdoor, "VIEWER", stranger.server_address)
    monkeypatch.setattr(frontdoor, "KSCOPE", stranger.server_address)
    door = frontdoor.make_server("127.0.0.1", 0, frontdoor.Tokens(json.dumps({"owner": secrets_["owner"]})),
                                 secrets_["actor_key"].encode(), sup.hooks())
    frontdoor.serve_in_thread(door)

    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", door.server_address[1], timeout=10)
        try:
            c.request("GET", path, headers={"Authorization": "Bearer " + secrets_["owner"], "Accept": "text/html"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()
    real = kernelgod.peer_uid
    try:
        monkeypatch.setattr(kernelgod, "peer_uid", lambda sock: os.getuid() + 1)       # another user's
        for path in ("/isa/index.html", "/lineinfo/index.html"):
            status, body = get(path)
            assert status == 502 and b"someone else" not in body, (path, status, body)
        monkeypatch.setattr(kernelgod, "peer_uid", lambda sock: None)                  # the tables do not say
        assert get("/isa/index.html")[0] == 502
        assert seen == []                                     # no request, so no signature, reached it
        monkeypatch.setattr(kernelgod, "peer_uid", real)      # this user's own program is served as before
        status, body = get("/isa/index.html")
        assert status == 200 and b"ISA Viewer" in body
        assert len(seen) == 1
    finally:
        door.shutdown()
        door.server_close()
        stranger.shutdown()
        stranger.server_close()


class _TokenRecorder(BaseHTTPRequestHandler):
    """A listener that records the Authorization header of each request and answers 500."""
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        _TokenRecorder.seen.append(self.headers.get("Authorization"))
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.mark.linux
def test_the_kernelbox_probes_send_no_token_to_a_port_another_user_listens_on(monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _TokenRecorder)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    _TokenRecorder.seen = []
    try:
        monkeypatch.setattr(kernelgod, "listener_uids", lambda p: {os.getuid() + 1})
        assert not kernelgod.kbox_ready(port, "secret-token")
        assert kernelgod.kbox_status(port, "secret-token") == {}
        assert _TokenRecorder.seen == []
        # the same probe to a port this user holds does send the token
        monkeypatch.setattr(kernelgod, "listener_uids", lambda p: {os.getuid()})
        assert kernelgod.kbox_status(port, "secret-token") == {}
        assert _TokenRecorder.seen == ["Bearer secret-token"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_supervisor_starts_children_from_one_place_with_a_doubling_backoff():
    clock = SimpleNamespace(now=0.0)

    class Fake:
        def __init__(self):
            self.name, self.proc, self.up, self.starts = "x", None, False, 0
            self.started_at, self.next_start_at, self.backoff = 0.0, 0.0, 0.0
            self.env = {}

        def alive(self):
            return self.up

        def group_alive(self):
            return False

        def start(self):
            assert not self.up, "a second copy started while one runs"
            self.up, self.starts = True, self.starts + 1
            self.started_at, self.next_start_at = clock.now, None

    sup = object.__new__(kernelgod.Supervisor)
    c = Fake()
    sup.children, sup.ports, sup.stopping = [c], {}, threading.Event()
    sup.root = Path("/nonexistent/current")
    sup.serving, sup.rewrite_record = set(), None     # start_child names each release it starts in no record

    def at(t, n=1):
        clock.now = t
        for _ in range(n):
            sup.tick(t)
    at(0)
    assert c.starts == 1
    delays = []
    for _ in range(8):
        c.up = False
        t = clock.now + 0.5
        at(t, 3)                           # the exit is seen many times and scheduled once
        delays.append(c.next_start_at - t)
        at(c.next_start_at - 0.01, 3)
        assert not c.up
        at(c.next_start_at, 3)
        assert c.up
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60] and c.starts == 9
    c.up = False
    at(clock.now + kernelgod.STEADY_S + 1)     # it had stayed up: back to 1 s
    assert c.next_start_at - clock.now == 1


def test_a_child_that_exits_once_is_started_again_once_and_stop_leaves_none(tmp_path):
    script = ('if [ -e "$1.marker" ]; then echo $$ >> "$1.pids"; exec sleep 30; '
              'else touch "$1.marker"; exit 1; fi')
    sup = object.__new__(kernelgod.Supervisor)
    sup.stopping, sup.door, sup.ports, sup.root = threading.Event(), None, {}, tmp_path / "current"
    sup.serving, sup.rewrite_record = set(), None     # start_child names each release it starts in no record
    sup.children = [kernelgod.Child(f"c{i}", ["/bin/sh", "-c", script, "sh", str(tmp_path / f"c{i}")],
                                    tmp_path, dict(os.environ), tmp_path / f"c{i}.log") for i in range(4)]
    end = time.monotonic() + 2.6
    try:
        while time.monotonic() < end:
            sup.tick(time.monotonic())
            time.sleep(0.05)
    finally:
        sup.stop()
    pids = {c.name: [int(x) for x in (tmp_path / f"{c.name}.pids").read_text().split()] for c in sup.children}
    assert all(len(p) == 1 for p in pids.values()), pids
    for p in sum(pids.values(), []):
        assert _gone(p)


STOP_SCRIPT = r'''
import json, os, sys, threading, time
from pathlib import Path
sys.path[:0] = sys.argv[2:4]
import kernelgod as kg
kg.STOP_WAIT_S, kg.DESCENDANT_WAIT_S = 1, 1
tmp = Path(sys.argv[1])
assert kg.become_subreaper()
ignore = "import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
leader = (ignore + "import subprocess; open(sys.argv[1] + '.leader', 'w').write(str(os.getpid())); "
          "subprocess.Popen([sys.executable, '-c', " + repr(ignore + "os.setsid(); open(sys.argv[1] + '.setsid', 'w')"
          ".write(str(os.getpid())); time.sleep(60)") + ", sys.argv[1]]); time.sleep(60)")
gone = ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', " + repr(ignore + "open(sys.argv[1] + "
        "'.member', 'w').write(str(os.getpid())); time.sleep(60)") + ", sys.argv[1]])")
sup = object.__new__(kg.Supervisor)
sup.stopping, sup.door = threading.Event(), None
sup.children = [kg.Child("a", [sys.executable, "-c", leader, str(tmp / "a")], tmp, dict(os.environ), tmp / "a.log"),
                kg.Child("b", [sys.executable, "-c", gone, str(tmp / "b")], tmp, dict(os.environ), tmp / "b.log")]
for c in sup.children:
    c.start()
want = [tmp / "a.leader", tmp / "a.setsid", tmp / "b.member"]
end = time.time() + 20
while not all(p.is_file() and p.read_text() for p in want) and time.time() < end:
    time.sleep(0.05)
sup.children[1].proc.wait()                      # b's leader exited; its group lives on
t0 = time.monotonic()
sup.stop(final=True)
print(json.dumps({"pids": [int(p.read_text()) for p in want], "s": round(time.monotonic() - t0, 2)}))
'''


def _gone(pid: int) -> bool:
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return st[st.rfind(")") + 2] == "Z"


@pytest.mark.linux
def test_stop_empties_each_childs_group_and_the_final_stop_every_descendant(tmp_path):
    r = subprocess.run([sys.executable, "-c", STOP_SCRIPT, str(tmp_path), str(SELFHOST), str(CLOUD)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    left = [p for p in rec["pids"] if not _gone(p)]
    for p in left:                               # exact pids this test's script started
        os.kill(p, signal.SIGKILL)
    assert not left, f"still running after the final stop: {left}"
    assert rec["s"] < 15


def test_the_seed_finishes_once_and_a_failed_one_runs_again_and_says_so(tmp_path, kghome):
    root = tmp_path / "rel"
    (root / "venv/bin").mkdir(parents=True)
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    calls = tmp_path / "calls"
    py = root / "venv/bin/python"
    py.write_text(f'#!/bin/sh\necho "$*" >> {calls}\nexit $(cat {tmp_path / "rc"})\n')
    py.chmod(0o755)
    (tmp_path / "rc").write_text("3")
    data = kghome / "data/kscope"
    sup = kernelgod.Supervisor(root, data, kghome / "logs", {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True})
    sup.seed()
    assert (kghome / "logs/seed.log").is_file() and not (data / kernelgod.SEEDED).exists()
    # the examples build in the store's work dir, never in the release's kernelscope/work
    first = calls.read_text().splitlines()[0]
    assert "lineinfo_split.cli pipeline" in first and f"--workdir {data / 'work'}" in first, first
    assert kernelgod.seed_state(data).startswith("failed: the example kernels exited 3")
    (tmp_path / "rc").write_text("0")
    sup.seed()                                   # again, as the next start does
    assert (data / kernelgod.SEEDED).is_file() and not (data / kernelgod.SEED_FAILED).exists()
    runs = calls.read_text().splitlines()
    assert "tutorial offer" in runs[-2]          # the store began, so only what it lacks goes in
    assert "lineinfo_split.cli presets install" in runs[-1]     # the lessons, kept if present
    n = len(runs)
    sup.seed()
    assert len(calls.read_text().splitlines()) == n and kernelgod.seed_state(data) == "done"


def test_a_page_only_install_starts_a_public_serve_with_no_mcp(tmp_path, kghome):
    root = tmp_path / "rel"
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    for cfg, want in (({"cpu_only": True, "page_only": True}, {"KSCOPE_PUBLIC": "1", "KSCOPE_MCP": "0"}),
                      ({"cpu_only": True}, {})):
        sup = kernelgod.Supervisor(root, kghome / "data/kscope", kghome / "logs", ports, cfg)
        env = next(c for c in sup.children if c.name == "serve").env
        assert {k: env[k] for k in ("KSCOPE_PUBLIC", "KSCOPE_MCP") if k in env} == want


def test_a_page_only_install_tells_its_viewer_it_is_shared(tmp_path, kghome, monkeypatch):
    """A page-only studio is shared, so its viewer starts no nvdisasm run and no Followed-by search
    (VIEWER_SHARED). Any other install leaves the setting unset."""
    monkeypatch.delenv("VIEWER_SHARED", raising=False)
    root = tmp_path / "rel"
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    for cfg, want in (({"cpu_only": True, "page_only": True}, "1"), ({"cpu_only": True}, None)):
        sup = kernelgod.Supervisor(root, kghome / "data/kscope", kghome / "logs", ports, cfg)
        viewer = next(c for c in sup.children if c.name == "viewer")
        assert viewer.env.get("VIEWER_SHARED") == want


def test_the_viewer_runs_under_its_own_memory_cap_on_the_boxs_arch(tmp_path, kghome, monkeypatch):
    """The viewer gets a scope of its own whose MemoryMax is KG_VIEWER_MEM_MAX, keeps itself
    VIEWER_MEM_HEADROOM under it, and boots with the install's arch. Without systemd it keeps the
    ceiling and runs as before, because a viewer past its cap must never take KernelScope with it."""
    root = tmp_path / "rel"
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    (root / "repo/sass-isa/schemas/sm_120a").mkdir(parents=True)
    (root / "repo/sass-isa/schemas/sm_120a/schema.json").write_text("{}")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    monkeypatch.setenv("KG_VIEWER_MEM_MAX", "6G")
    probes = []
    monkeypatch.setattr(kernelgod, "child_scope", lambda cap=None: probes.append(cap) or ["systemd-run", "--"])
    sup = kernelgod.Supervisor(root, kghome / "data/kscope", kghome / "logs", ports,
                               {"cpu_only": True, "arch": "sm_120a"})
    viewer = next(c for c in sup.children if c.name == "viewer")
    assert probes == [6 << 30] and viewer.argv[:2] == ["systemd-run", "--"]
    assert viewer.argv[viewer.argv.index("--memory-max") + 1] == str(3 << 30)
    assert viewer.env["SASS_ISA_SCHEMA"] == str(root / "repo/sass-isa/schemas/sm_120a/schema.json")
    monkeypatch.setattr(kernelgod, "child_scope", lambda cap=None: None)
    monkeypatch.delenv("KG_VIEWER_MEM_MAX")
    # a 59 GiB box: a third would be 19.7 GiB, so the 14 GiB top holds
    for ram, cap in ((16 << 30, kernelgod.VIEWER_MEM_MAX), (59 << 30, 14 << 30)):
        monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (8, ram))
        sup = kernelgod.Supervisor(root, kghome / "data/kscope", kghome / "logs", ports, {"cpu_only": True})
        viewer = next(c for c in sup.children if c.name == "viewer")
        assert viewer.argv[1] == "serve.py" and "SASS_ISA_SCHEMA" not in viewer.env
        assert viewer.argv[viewer.argv.index("--memory-max") + 1] == str(cap - kernelgod.VIEWER_MEM_HEADROOM)


def test_the_viewers_default_cap_follows_a_containers_memory_limit_not_the_hosts_ram(tmp_path, monkeypatch):
    """In a container whose cgroup allows 48 GiB of a 256 GiB host, a cap
    from the host's RAM let the viewer pass the container's own limit before its ceiling, so
    KernelScope beside it could be killed. The default cap is a third of what the cgroup reader gives.
    The container allows 36 GiB here, so that its third stays under the 14 GiB top, which the
    host's third would reach."""
    from rsi_core import proc
    G = 1 << 30
    (tmp_path / "cg").mkdir()
    (tmp_path / "cg/memory.max").write_text(str(36 * G))
    (tmp_path / "self_cgroup").write_text("0::/\n")
    monkeypatch.setattr(proc, "CGROUP_ROOT", str(tmp_path / "cg"))
    monkeypatch.setattr(proc, "PROC_SELF_CGROUP", str(tmp_path / "self_cgroup"))
    monkeypatch.setattr(proc, "physical_ram_bytes", lambda: 256 * G)
    cap, ceiling, why = kernelgod.viewer_memory({})
    assert cap == 12 * G and ceiling == 9 * G, (cap / G, ceiling / G, why)


def test_the_viewers_default_cap_is_a_third_of_the_box_within_its_bounds(tmp_path):
    """Unset, the viewer's cap is a third of the box's memory, never under VIEWER_MEM_MAX (11 GiB),
    never over VIEWER_MEM_TOP (14 GiB) and never over what every arch the release ships needs in
    full use, with the headroom above it, read from memory.py's estimates and the schema files' sizes;
    KG_VIEWER_MEM_MAX wins on any box. The schemas here are small enough that full use binds under
    the top."""
    G = 1 << 30
    repo = tmp_path / "repo"
    (repo / "sass-isa/viewer/server").mkdir(parents=True)
    estimates = repo / "sass-isa/viewer/server/memory.py"
    estimates.write_text("CTX_PER_BYTE = 16\nATLAS_PER_BYTE = 40\nLAB_PER_BYTE = 24\nENGINE_PER_BYTE = 36\n")
    for arch, mib in (("sm_100a", 30), ("sm_120a", 15)):
        (repo / f"sass-isa/schemas/{arch}").mkdir(parents=True)
        with open(repo / f"sass-isa/schemas/{arch}/schema.json", "wb") as f:
            f.truncate(mib << 20)               # sparse: only its size counts
    # per arch: its schema, Atlas inputs and lab index, and two engines, beside the process (9.3 GiB)
    full = kernelgod.VIEWER_PROCESS + (16 + 40 + 24 + 2 * 36) * (45 << 20)
    assert kernelgod.viewer_full_use(repo) == full
    # a 59 GiB box: what every arch in full use needs, and the headroom, under a third (19.7 GiB)
    assert kernelgod.viewer_memory({}, repo, 59 * G)[:2] == (full + 3 * G, full)
    # a big box: the same
    assert kernelgod.viewer_memory({}, repo, 755 * G)[:2] == (full + 3 * G, full)
    # a small box: never under the 11 GiB that holds the largest arch in full use
    assert kernelgod.viewer_memory({}, repo, 16 * G)[:2] == (11 * G, 8 * G)
    # a setting wins under the top and over it
    assert kernelgod.viewer_memory({"KG_VIEWER_MEM_MAX": "6G"}, repo, 755 * G)[:2] == (6 * G, 3 * G)
    assert kernelgod.viewer_memory({"KG_VIEWER_MEM_MAX": "24G"}, repo, 755 * G)[:2] == (24 * G, 21 * G)
    # estimates that do not read as whole numbers bound nothing, so a third of the box stands up to
    # the top
    estimates.write_text("CTX_PER_BYTE = 16\nATLAS_PER_BYTE = 40\nLAB_PER_BYTE = 24\nENGINE_PER_BYTE = 2 * 18\n")
    assert kernelgod.viewer_full_use(repo) is None
    cap, _, why = kernelgod.viewer_memory({}, repo, 755 * G)
    # the log line says the bound is missing
    assert cap == 14 * G and "no full-use bound" in why, why
    assert "no full-use bound" in kernelgod.viewer_memory({}, repo, 16 * G)[2]     # under the least cap too
    # a dangling schema link loads nothing, and the supervisor still starts
    estimates.write_text("CTX_PER_BYTE = 16\nATLAS_PER_BYTE = 40\nLAB_PER_BYTE = 24\nENGINE_PER_BYTE = 36\n")
    (repo / "sass-isa/schemas/sm_99x").mkdir(parents=True)
    (repo / "sass-isa/schemas/sm_99x/schema.json").symlink_to(tmp_path / "gone.json")
    assert kernelgod.viewer_full_use(repo) == full
    # this checkout's own memory.py reads, and its schemas need more than a 59 GiB box's third, which
    # is over the top
    assert kernelgod.viewer_full_use(REPO) > 59 * G // 3
    assert kernelgod.viewer_memory({}, REPO, 59 * G)[:2] == (14 * G, 11 * G)


@pytest.mark.parametrize("ram, cap, ceiling", [
    # under 42 GiB a third is under the top, so the cap is a third, as before (a guard)
    (42949672960, 14316557653, 11095332181),
    # a 59.4 GiB box: a third would be 21,274,025,984 bytes (19.8 GiB), so the top holds
    (63822077952, 15032385536, 11811160064),
    # 256 GiB: a third would be 91,625,968,981 bytes (85.3 GiB), and the top holds too
    (274877906944, 15032385536, 11811160064),
], ids=["40GiB", "59GiB", "256GiB"])
def test_the_viewers_default_cap_is_at_most_14_gib_on_any_box(ram, cap, ceiling):
    """Unset, the viewer's cap is never over 14 GiB (15,032,385,536 bytes), with its own ceiling 3 GiB under it, however big the box; on a box with less than three
    times that (42 GiB) the cap is a third of the box, as before 2026-11-21."""
    assert kernelgod.viewer_memory({}, None, ram)[:2] == (cap, ceiling)


def test_the_viewer_scope_is_a_real_systemd_scope_bound_to_the_unit(monkeypatch):
    """Outside a service there is no scope; inside one the command names the unit to bind to."""
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    assert kernelgod.own_unit() is None and kernelgod.child_scope(1 << 30) is None
    monkeypatch.setenv("INVOCATION_ID", "x")
    monkeypatch.setattr(kernelgod.Path, "read_text", lambda self: "0::/user.slice/user-1.slice/"
                        "user@1.service/app.slice/cudaexplorer.service\n")
    monkeypatch.setattr(kernelgod.shutil, "which", lambda name: "/usr/bin/" + name)
    ran = []
    monkeypatch.setattr(kernelgod.subprocess, "run",
                        lambda argv, **kw: ran.append(argv) or kernelgod.subprocess.CompletedProcess(argv, 0))
    argv = kernelgod.child_scope(1 << 30)
    assert argv[:3] == ["/usr/bin/systemd-run", "--user", "--scope"] and argv[-1] == "--"
    assert {"--property=MemoryMax=1073741824", "--property=MemorySwapMax=0", "--property=OOMPolicy=continue",
            "--property=BindsTo=cudaexplorer.service"} <= set(argv)
    assert ran == [argv + ["true"]]
    # the persons' KernelBox's: no swap and no memory cap of its own
    swapless = kernelgod.child_scope()
    assert "--property=MemorySwapMax=0" in swapless and not any("MemoryMax=" in w for w in swapless)


def test_a_gpu_install_seeds_for_its_own_gpu(tmp_path, kghome):
    """On an RTX 5070 the seeded tutorials, examples and lessons must be sm_120a builds, or
    none of them runs there; a cpu-only install and an install.json with no arch keep sm_90a."""
    root = tmp_path / "rel"
    (root / "venv/bin").mkdir(parents=True)
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    calls = tmp_path / "calls"
    py = root / "venv/bin/python"
    py.write_text(f'#!/bin/sh\necho "$*" >> {calls}\n')
    py.chmod(0o755)
    for i, (cfg, arch) in enumerate((({"arch": "sm_120a"}, "sm_120a"), ({"cpu_only": True}, "sm_90a"),
                                     ({}, "sm_90a"))):
        calls.write_text("")
        sup = kernelgod.Supervisor(root, kghome / f"data{i}/kscope", kghome / "logs",
                                   {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}, cfg)
        sup.seed()
        runs = calls.read_text().splitlines()
        assert len(runs) == 3 and all(f"--arch {arch}" in r for r in runs), (cfg, runs)


def test_a_sources_only_course_install_passes_sources_only_to_the_tutorial_step(tmp_path, kghome):
    """install.json's course_sources_only makes the seed's tutorial step (bake for a new store,
    offer for one a seed began) run with --sources-only; the lessons step and an install without
    the option are as before."""
    root = tmp_path / "rel"
    (root / "venv/bin").mkdir(parents=True)
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    calls = tmp_path / "calls"
    py = root / "venv/bin/python"
    py.write_text(f'#!/bin/sh\necho "$*" >> {calls}\n')
    py.chmod(0o755)

    def seed(i, cfg, began=False):
        calls.write_text("")
        data = kghome / f"data{i}/kscope"
        if began:                                 # a store a seed began: it holds something
            (data / "data").mkdir(parents=True)
            (data / "data/mine.json").write_text("{}")
        kernelgod.Supervisor(root, data, kghome / "logs", {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                             cfg).seed()
        return calls.read_text().splitlines()

    on = {"cpu_only": True, "course_sources_only": True}
    runs = seed(0, on)
    tut = [r for r in runs if "lineinfo_split.tutorial" in r]
    assert len(tut) == 1 and "tutorial bake" in tut[0] and tut[0].endswith("--sources-only"), runs
    assert not any("--sources-only" in r for r in runs if r not in tut)
    runs = seed(1, on, began=True)
    tut = [r for r in runs if "lineinfo_split.tutorial" in r]
    assert len(tut) == 1 and "tutorial offer" in tut[0] and tut[0].endswith("--sources-only"), runs
    for i, cfg in ((2, {"cpu_only": True}), (3, {"cpu_only": True, "course_sources_only": False})):
        runs = seed(i, cfg)
        assert any("tutorial bake" in r for r in runs) and not any("--sources-only" in r for r in runs)


@pytest.mark.linux
def test_the_installer_records_a_sources_only_course_and_a_rerun_keeps_it(tmp_path, box):
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    la, lb = (_bundle(tmp_path, x) for x in (A, B))
    assert installer.main(tail + ["--port", str(box.port()), "--bundle", str(la)]) == 0
    assert "course_sources_only" not in json.loads((box.cfg / "install.json").read_text())
    assert installer.main(tail + ["--course-sources-only", "--bundle", str(la)]) == 0
    s = json.loads((box.cfg / "install.json").read_text())
    assert s["course_sources_only"] is True
    assert json.loads((box.kg / f"releases/{A}-cpu/.install.json").read_text()) == s
    # an upgrade without the option keeps it: the store keeps a sources-only course anyway
    assert installer.main(tail + ["--bundle", str(lb)]) == 0
    assert json.loads((box.cfg / "install.json").read_text())["course_sources_only"] is True
    # and the supervisor reads it from there
    assert kernelgod.settings()["course_sources_only"] is True


@pytest.mark.linux
def test_a_rerun_keeps_the_folder_the_welcome_s_film_is_delivered_to(tmp_path, box):
    """install.json's welcome_film is set by hand (studio/cloud/door_film.py), and a rerun of install keeps it
    (installer.FILM_KEYS), as it keeps the door's other hand-set keys. A check of the tuple alone would pass with
    the key dropped from the kept keys."""
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    assert installer.main(tail + ["--port", str(box.port()), "--bundle", str(_bundle(tmp_path, A))]) == 0
    install = box.cfg / "install.json"
    install.write_text(json.dumps({**json.loads(install.read_text()), "welcome_film": "/srv/kg-film"}))
    assert installer.main(tail + ["--bundle", str(_bundle(tmp_path, B))]) == 0
    assert json.loads(install.read_text())["welcome_film"] == "/srv/kg-film"


def _real_release(tmp_path: Path) -> Path:
    """A release whose python is this test's and whose repo is this checkout, so a supervisor
    step runs the real `lineinfo_split.tutorial`."""
    rel = tmp_path / "rel"
    (rel / "venv/bin").mkdir(parents=True)
    py = rel / "venv/bin/python"
    py.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    py.chmod(0o755)
    (rel / "repo").symlink_to(REPO)
    return rel


def _kscope_py(code: str, *args: str) -> str:
    r = subprocess.run([sys.executable, "-c", code, *args], cwd=REPO / "studio/kernelscope",
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.linux
def test_turning_a_sources_only_course_on_for_a_seeded_store_records_it_in_the_store(tmp_path, box):
    """The installer rerun with --course-sources-only on an install whose store a seed finished
    (`.seeded`): the next start runs the tutorial offer with --sources-only once, so the store's
    own record says sources_only, which every later tutorial_offer obeys."""
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    la = _bundle(tmp_path, A)
    assert installer.main(tail + ["--port", str(box.port()), "--bundle", str(la)]) == 0
    data = box.kg / "data/kscope"
    (data / "data").mkdir(parents=True)
    # the store as a plain seed left it: made in the item store's layout as a serve makes it, this
    # tutorial set offered, its record without the policy
    _kscope_py("import sys; from lineinfo_split import items, tutorial, tutorial_bundle as b; "
               "items.prepare(sys.argv[1]); "
               "b.write_offered(sys.argv[1], {'set': tutorial.set_hash(), 'installed': [], "
               "'names': [d.name for d in tutorial.tutorial_kernels()]})", str(data / "data"))
    (data / kernelgod.SEEDED).write_text("{}\n")

    def record():
        return json.loads(_kscope_py("import sys; from lineinfo_split import tutorial; "
                                     "sys.exit(tutorial.main(['offered', '--data', sys.argv[1]]))",
                                     str(data / "data")))
    assert "sources_only" not in record()
    assert installer.main(tail + ["--course-sources-only", "--bundle", str(la)]) == 0
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}
    rel = _real_release(tmp_path)
    kernelgod.Supervisor(rel, data, box.kg / "logs", ports, kernelgod.settings()).seed()
    rec = record()
    assert rec["sources_only"] is True, (box.kg / "logs/seed.log").read_text()
    # a later start finds it recorded and runs nothing
    log = (box.kg / "logs/seed.log").read_text()
    kernelgod.Supervisor(rel, data, box.kg / "logs", ports, kernelgod.settings()).seed()
    assert (box.kg / "logs/seed.log").read_text() == log


def test_a_seeded_store_runs_the_sources_only_offer_only_while_its_record_lacks_it(tmp_path, kghome):
    root = tmp_path / "rel"
    (root / "venv/bin").mkdir(parents=True)
    (root / "repo/studio/kernelscope").mkdir(parents=True)
    calls, rec = tmp_path / "calls", tmp_path / "offered.json"
    py = root / "venv/bin/python"
    # the release's reader of the store's record (`tutorial offered`) answers with ``rec``, or null
    # without one; every other call is logged
    py.write_text("#!/bin/sh\n"
                  f'case "$*" in *"lineinfo_split.tutorial offered "*) '
                  f'cat {shlex.quote(str(rec))} 2>/dev/null || echo null; exit 0;; esac\n'
                  f'echo "$*" >> {shlex.quote(str(calls))}\n')
    py.chmod(0o755)
    data = kghome / "data/kscope"
    (data / "data").mkdir(parents=True)
    (data / kernelgod.SEEDED).write_text("{}\n")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}

    def seed(cfg):
        calls.write_text("")
        kernelgod.Supervisor(root, data, kghome / "logs", ports, cfg).seed()
        return calls.read_text().splitlines()
    on = {"cpu_only": True, "course_sources_only": True}
    for have in (None, {"names": []}, {"names": [], "sources_only": False}):
        if have is None:
            rec.unlink(missing_ok=True)
        else:
            rec.write_text(json.dumps(have))
        runs = seed(on)
        assert len(runs) == 1 and "lineinfo_split.tutorial offer" in runs[0] \
            and runs[0].endswith("--sources-only"), (have, runs)
    rec.write_text(json.dumps({"names": [], "sources_only": True}))
    assert seed(on) == []
    rec.write_text(json.dumps({"names": []}))
    assert seed({"cpu_only": True}) == []                  # the option off: nothing


def test_the_smokes_checks_refuse_with_a_plain_message(tmp_path, kghome, monkeypatch):
    previews = []

    class FakeSup:
        def __init__(self, root, data, logs, ports, cfg, operator_paths=None, **_kw):
            assert operator_paths == {}             # never the live serve's directories
            previews.append(cfg.get("preview"))
            self.children, self.secrets, self.door_id = [], {"owner": "o" * 32}, "d"
            self.serve_up, self.viewer_up = threading.Event(), threading.Event()
            self.serve_up.set()
            self.viewer_up.set()

        def start_door(self):
            pass

        def stop(self, final=False):
            pass
    monkeypatch.setattr(kernelgod, "Supervisor", FakeSup)
    monkeypatch.setattr(kernelgod, "become_subreaper", lambda: False)
    monkeypatch.setattr(kernelgod, "door_ready", lambda port, did: True)
    monkeypatch.setattr(kernelgod, "viewer_ready", lambda *args: True)
    # the install records no policy, so it runs the default, personal, and the status says so
    replies = {"/lineinfo/": b"<html></html>",
               "/lineinfo/api/status": json.dumps({"schema": kernelgod.SERVE_SCHEMA,
                                                   "workspace": {"policy": "personal"},
                                                   "serve_mode": {"cpu_only": False}}).encode()}
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=0: (200, replies[path]))
    a = SimpleNamespace(root=str(tmp_path), cpu_only=True, arch="sm_90a", empty_store=True)
    with pytest.raises(SystemExit, match="the serve's cpu_only is False, but the install's is True"):
        kernelgod.cmd_smoke(a)
    # since the top bar's workspace item, the root of personal workspaces says "shared" for its own
    # workspace and personal_workspaces for its people, and that passes the policy check too
    replies["/lineinfo/api/status"] = json.dumps({
        "schema": kernelgod.SERVE_SCHEMA, "serve_mode": {"cpu_only": False},
        "workspace": {"policy": "shared", "personal_workspaces": True}}).encode()
    with pytest.raises(SystemExit, match="the serve's cpu_only is False, but the install's is True"):
        kernelgod.cmd_smoke(a)
    replies["/lineinfo/api/status"] = json.dumps({
        "schema": kernelgod.SERVE_SCHEMA, "serve_mode": {"cpu_only": False},
        "workspace": {"policy": "shared"}}).encode()
    with pytest.raises(SystemExit, match="the serve did not start with the proposed retention policy"):
        kernelgod.cmd_smoke(a)
    # a shared serve's status has no workspace block, which a default install's smoke refuses
    replies["/lineinfo/api/status"] = json.dumps({"schema": kernelgod.SERVE_SCHEMA,
                                                  "serve_mode": {"cpu_only": False}}).encode()
    with pytest.raises(SystemExit, match="the serve did not start with the proposed retention policy"):
        kernelgod.cmd_smoke(a)
    with pytest.raises(SystemExit, match="the serve's cpu_only is False"):
        kernelgod.cmd_smoke(SimpleNamespace(**vars(a), retention="shared"))
    replies["/lineinfo/api/status"] = b"<html>502 Bad Gateway</html>"
    with pytest.raises(SystemExit, match="the status is not the serve's .*HTTP 200: <html>502"):
        kernelgod.cmd_smoke(a)

    cli = tmp_path / "repo/studio/cloud/selfhost/kernelgod.py"
    cli.parent.mkdir(parents=True)
    cli.symlink_to(SELFHOST / "kernelgod.py")
    monkeypatch.setattr(installer, "kernelgod", lambda rel, *args, **kw: kernelgod.main([*args, "--empty-store"]))
    (tmp_path / ".complete").write_text(json.dumps({"corpus_arches": ["sm_90a", "sm_120a"]}))
    replies["/lineinfo/api/status"] = json.dumps({"schema": kernelgod.SERVE_SCHEMA,
                                                  "serve_mode": {"cpu_only": True}}).encode()
    replies["/lineinfo/api/kernel_new"] = b'{"ok":true}'
    replies["/isa/api/corpus_meta"] = b'{"ok":true,"meta":{"selected_arches":["sm_90a"]}}'
    # the missing member comes with the viewer's own reason (public 26: a bit flipped in sm_120a's search.v3)
    replies["/isa/api/corpus_meta?arch=sm_120a"] = (b'{"ok":false,"error":"corpus member for sm_120a is unavailable '
                                                    b'(packed search index or corpus-index helper unavailable)"}')
    with pytest.raises(SystemExit, match=r"did not admit the corpus for sm_120a \(sm_120a: corpus member for sm_120a "
                                         r"is unavailable \(packed search index or corpus-index helper unavailable\)"):
        installer.smoke(tmp_path, {}, True, "sm_90a", retention="shared", preview="public")
    assert previews[-1] == "public"
    replies["/isa/api/corpus_meta"] = b'{"ok":false,"error":"member refused"}'
    with pytest.raises(SystemExit, match="member refused"):
        installer.smoke(tmp_path, {}, True, "sm_90a", retention="shared", preview="off")
    assert previews[-1] == "off"
    replies["/isa/api/corpus_meta"] = b'{"ok":true,"meta":{"selected_arches":["sm_120a","sm_90a"]}}'
    installer.smoke(tmp_path, {}, True, "sm_90a", retention="shared", preview="public")


def test_the_smoke_fails_on_a_gpu_run_refused_over_the_host(tmp_path, kghome, monkeypatch, capsys):
    """A GPU run that KernelBox refuses over the host fails the smoke as any failed run does, so an install stops and
    an update keeps the release it had: the driver's HMM (pageable_host_memory), a driver that does not answer
    (pageable_access_unknown), or a worker that could not confine itself (confinement_unavailable). The failure
    gives the reply's words whole, so the worker's own line, which comes last, says why."""
    class FakeSup:
        def __init__(self, root, data, logs, ports, cfg, operator_paths=None, **_kw):
            self.children = [SimpleNamespace(name="kbox", alive=lambda: True)]
            self.secrets, self.door_id = {"owner": "o" * 32}, "d"
            self.serve_up, self.viewer_up = threading.Event(), threading.Event()
            self.serve_up.set()
            self.viewer_up.set()

        def start_child(self, child):
            pass

        def start_door(self):
            pass

        def stop(self, final=False):
            pass
    monkeypatch.setattr(kernelgod, "Supervisor", FakeSup)
    monkeypatch.setattr(kernelgod, "become_subreaper", lambda: False)
    monkeypatch.setattr(kernelgod.signal, "signal", lambda *args: None)
    for name in ("door_ready", "viewer_ready", "kbox_ready"):
        monkeypatch.setattr(kernelgod, name, lambda *args, **kw: True)
    monkeypatch.setattr(kernelgod, "kbox_token", lambda *args: "t")
    monkeypatch.setattr(kernelgod, "kbox_status", lambda port, token: {"storeless": True})
    # a refused run's reply (the serve's _run_fail) carries KernelBox's words in its error, which name the code
    refused = {"ok": False, "stage": "run", "code": "REFUSED_RUN",
               "error": "WorkerStartError: the GPU worker process did not start: it refused a GPU whose driver lets a "
                        "kernel reach the worker's own host memory (pageable_host_memory: pageable memory access, HMM)"}
    # ... and those of a worker whose driver did not answer name another code
    unknown = {"ok": False, "stage": "run", "code": "REFUSED_RUN",
               "error": "WorkerStartError: the GPU worker process did not start: it refused a GPU whose driver does "
                        "not say whether a kernel reaches the worker's own host memory (pageable_access_unknown: the "
                        "read of pageable memory access failed)"}
    replies = {"/lineinfo/": b"<html></html>",
               "/lineinfo/api/status": json.dumps({"schema": kernelgod.SERVE_SCHEMA, "workspace": {"policy": "shared"},
                                                   "serve_mode": {"cpu_only": False}}).encode(),
               "/lineinfo/api/kernel_new": json.dumps({"ok": True, "kernels": [{"function": "k"}]}).encode(),
               "/lineinfo/api/sassrun": json.dumps(refused).encode()}
    monkeypatch.setattr(kernelgod, "owner_get", lambda port, path, owner, body=None, timeout=0: (200, replies[path]))
    # a worker that could not apply its rule set: KernelBox's words, past the 800 characters the smoke once kept, then
    # the worker's own line, which names the step that failed where the kernel has Landlock
    line = ("[worker] refused, confinement_unavailable: a granted folder cannot be opened (/usr/lib/x86_64-linux-gnu: "
            "Permission denied); KBOX_WORKER_CONFINE=required starts no worker without its Landlock rule set")
    said = ("WorkerStartError: the GPU worker process did not start: it starts only under its Landlock rule set on "
            "every thread and its system call filter, which it could not apply on this host (confinement_unavailable; "
            "its own line below says why). Where the kernel's Landlock is older than version 8, which confines the "
            "threads the CUDA driver started too and which Linux 7.0 has, the host's operator moves to a newer kernel; "
            "otherwise the line names the folder or step that failed. On a box that runs only its owner's kernels, "
            "KBOX_WORKER_CONFINE=on or off in the server's environment is the recovery setting; a self-host studio "
            "whose people run kernels has none. Nothing ran; this is not a problem with your kernel. A plain retry "
            f"will not help until the host is fixed.\n  stderr: {line}")
    confined = {"ok": False, "stage": "run", "code": "REFUSED_RUN", "error": said,
                "detail": {"worker_error": said, "error_code": "confinement_unavailable", "retryable": False}}
    assert json.dumps(confined).find(line) > 800
    a = SimpleNamespace(root=str(tmp_path), cpu_only=False, arch="sm_120a", retention="shared", empty_store=True)
    for reply, words in ((refused, "pageable_host_memory: pageable memory access"),
                         (unknown, "pageable_access_unknown: the read"), (confined, line)):
        replies["/lineinfo/api/sassrun"] = json.dumps(reply).encode()
        with pytest.raises(SystemExit, match="a GPU run failed: WorkerStartError: the GPU worker process did not "
                                             "start") as failed:
            kernelgod.cmd_smoke(a)
        assert words in str(failed.value)
        assert "smoke passed" not in capsys.readouterr().out
    replies["/lineinfo/api/sassrun"] = json.dumps({"ok": False, "error_code": "worker_exited_early"}).encode()
    with pytest.raises(SystemExit, match="a GPU run failed: .*worker_exited_early"):
        kernelgod.cmd_smoke(a)
    replies["/lineinfo/api/sassrun"] = json.dumps({"ok": True}).encode()
    assert kernelgod.cmd_smoke(a) == 0
    assert "the viewer and a compile and a run on the GPU, on a storeless KernelBox" in capsys.readouterr().out


def test_open_names_a_refused_sign_in_code(kghome, monkeypatch, capsys):
    monkeypatch.setattr(kernelgod, "settings", lambda: {"port": 9100})
    monkeypatch.setattr(kernelgod, "read_secrets", lambda: {"owner": "o" * 32})
    reply = (400, json.dumps({"error": "ttl_s is at most 600"}).encode())
    monkeypatch.setattr(kernelgod, "owner_get", lambda *a, **k: reply)
    a = SimpleNamespace(ttl=700, code_only=False)
    assert kernelgod.cmd_open(a) == 1
    assert "refused a sign-in code: ttl_s is at most 600" in capsys.readouterr().err
    reply = (401, b"")
    assert kernelgod.cmd_open(a) == 1
    assert capsys.readouterr().err.rstrip().endswith("refused a sign-in code: HTTP 401")
    reply = (200, json.dumps({"code": "abc"}).encode())
    assert kernelgod.cmd_open(SimpleNamespace(ttl=60, code_only=True)) == 0
    assert capsys.readouterr().out.strip() == "abc"


@pytest.mark.linux
def test_the_smoke_runs_on_a_copy_of_the_store_unless_it_is_too_big(tmp_path, kghome, monkeypatch, capsys):
    real = kghome / "data/kscope"
    (real / "data").mkdir(parents=True)
    (real / "data/settings.json").write_text("{}")
    assert not kernelgod.smoke_store(tmp_path / "s0", False).exists()       # a fresh store: empty
    (real / "data/mine.json").write_text('{"k": 1}')
    got = kernelgod.smoke_store(tmp_path / "s1", False)
    assert (got / "data/mine.json").read_text() == '{"k": 1}'
    assert "copy of the store" in capsys.readouterr().out
    assert not kernelgod.smoke_store(tmp_path / "s2", True).exists()        # --empty-store
    monkeypatch.setattr(installer, "STORE_COPY_MAX", 3)
    assert not kernelgod.smoke_store(tmp_path / "s3", False).exists()
    assert "runs on an empty store instead" in capsys.readouterr().out
    # a linked work dir would be shared, so the smoke would write into the live one, past the call log's exclude
    monkeypatch.setattr(installer, "STORE_COPY_MAX", 1 << 30)
    (tmp_path / "elsewhere").mkdir()
    (real / "work").symlink_to(tmp_path / "elsewhere")
    assert not kernelgod.smoke_store(tmp_path / "s4", False).exists()
    assert "data or work is a link" in capsys.readouterr().out


def _releases(kg: Path, *names, smoked=()):
    for n in names:
        (kg / "releases" / n).mkdir(parents=True)
        (kg / "releases" / n / ".complete").write_text(json.dumps({"commit": n[:40]}))
        if n in smoked:
            (kg / "releases" / n / ".smoked").write_text("{}")


def test_a_rollback_starts_the_restored_release_with_its_own_start(tmp_path, kghome, monkeypatch):
    """An older release runs a KernelBox of its own for its persons ("own"), which this code's
    readiness would wait for on the owner's port in vain. So a rollback starts the restored release
    with that release's own `cudaexplorer start`, which judges its own children, and returns that exit
    code. The tokens file that release reads holds no persons' token."""
    a, b = f"{A}-gpu", f"{B}-gpu"
    _releases(kghome, a, b, smoked=(a, b))
    old = kghome / "releases" / a
    (old / ".install.json").write_text(json.dumps({
        "retention": "personal", "personal_kbox": "own", "arch": "sm_120a", "port": 9100, "serve_port": 9101,
        "viewer_port": 9102, "kbox_port": 9103, "personal_kbox_port": 9104}))
    (old / "venv/bin").mkdir(parents=True)
    (old / "venv/bin/python").write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
    (old / "venv/bin/python").chmod(0o755)
    cli = old / "repo/studio/cloud/selfhost/kernelgod.py"
    cli.parent.mkdir(parents=True)
    tokens = tmp_path / ".config/cudaexplorer" / installer.KBOX_TOKENS
    cli.write_text("import json, os, sys\n"
                   f"agents = json.load(open({str(tokens)!r}))['agents']\n"
                   "open(os.environ['KG_HOME'] + '/started.json', 'w').write(json.dumps([sys.argv[1:], sorted(agents)]))\n"
                   "sys.exit(7)\n")
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    installer.mint_personal_kbox_tokens(tmp_path / ".config/cudaexplorer")
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "cmd_start", lambda args: pytest.fail("this release's start judged the older one"))
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=True, keep_store=False, no_systemd=True)) == 7
    assert _link(kghome / "current") == a
    assert json.loads((kghome / "started.json").read_text()) == [["start", "--no-systemd"], ["agent", "kscope-admin"]]


def test_rollback_goes_only_to_a_smoked_previous_and_asks_before_it_restores(tmp_path, kghome, monkeypatch, capsys):
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(b,))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    started = []
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "cmd_start", lambda args: started.append(1) or 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: started.append(1) or 0)
    args = SimpleNamespace(yes=False, keep_store=False, no_systemd=True)
    assert kernelgod.cmd_rollback(args) == 1
    assert "never passed its smoke" in capsys.readouterr().out and _link(kghome / "current") == b
    (kghome / f"releases/{a}/.smoked").write_text("{}")
    (kghome / f"releases/{a}/.install.json").write_text(json.dumps(
        {"cpu_only": True, "port": 9100, "serve_port": 9101, "viewer_port": 9102, "kbox_port": 9103}))
    snap = kghome / f"snapshots/{a}/kscope/data"
    snap.mkdir(parents=True)
    (snap / "mine.json").write_text("as A left it")
    (kghome / "data/kscope/data").mkdir(parents=True)
    (kghome / "data/kscope/data/mine.json").write_text("built under B")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))       # no terminal to ask on
    assert kernelgod.cmd_rollback(args) == 1 and not started
    assert "pass --yes" in capsys.readouterr().out and _link(kghome / "current") == b
    args.yes = True
    assert kernelgod.cmd_rollback(args) == 0 and started
    assert _link(kghome / "current") == a and _link(kghome / "previous") == b
    assert (kghome / "data/kscope/data/mine.json").read_text() == "as A left it"
    aside = [p for p in (kghome / "data").iterdir() if p.name.startswith("kscope.before-rollback-")]
    assert (aside[0] / "data/mine.json").read_text() == "built under B"
    cfg = tmp_path / ".config/cudaexplorer"
    assert json.loads((cfg / "install.json").read_text())["port"] == 9100
    assert "9100/mcp" in (cfg / "mcp/claude-code.json").read_text()


def test_a_rollback_keeps_the_owners_current_settings_and_names_each_the_older_release_had_otherwise(
        tmp_path, kghome, monkeypatch, capsys):
    """The older release's own install.json turns off nothing the owner chose since: the ports, person isolation,
    who may register and the like stay as the install.json in use has them (installer.ROLLBACK_KEEPS), and the
    rollback names each one the older release had set otherwise, never its value. The older release keeps its
    other keys, such as its arch."""
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    (kghome / f"releases/{a}/.install.json").write_text(json.dumps(
        {"cpu_only": True, "arch": "sm_90a", "port": 8800, "serve_port": 40001, "viewer_port": 40002,
         "kbox_port": 40003, "registration": "open"}))
    cfg = tmp_path / ".config/cudaexplorer"
    live = {"cpu_only": True, "arch": "sm_120a", "port": 8800, "serve_port": 8321, "viewer_port": 8765,
            "kbox_port": 8801, "require_person_isolation": True, "registration": "invite",
            "registration_contact": "ask owner@example.com"}
    installer.write_private(cfg / "install.json", json.dumps(live))
    monkeypatch.setattr(installer, "port_taken", lambda port: False)     # the box's own servers may hold these
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: 0)
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=False, keep_store=True, no_systemd=True)) == 0
    assert _link(kghome / "current") == a
    assert json.loads((cfg / "install.json").read_text()) == dict(live, arch="sm_90a")
    out = capsys.readouterr().out
    said = next(line for line in out.splitlines() if "had set these otherwise" in line)
    assert said.rsplit(": ", 1)[1].split(", ") == ["serve_port", "viewer_port", "kbox_port",
                                                    "require_person_isolation", "registration",
                                                    "registration_contact"]
    assert "owner@example.com" not in out and "40001" not in out


@pytest.mark.parametrize("older_gpu, held, back", [(False, "viewer_port", 40002), (True, "kbox_port", 40003)],
                         ids=["viewer", "kbox-of-a-gpu-release"])
def test_a_rollback_gives_back_the_older_releases_port_that_another_program_holds_now(
        tmp_path, kghome, monkeypatch, capsys, older_gpu, held, back):
    """An inner port of the install.json in use that another program holds once the studio has stopped (the newer
    release's start failed on it, say) goes back to the older release's own, so that release can start; the other
    ports stay as the install.json in use has them. KernelBox's
    counts when the older release starts one, as a GPU release under a CPU-only install in use does."""
    a, b = f"{A}-gpu" if older_gpu else f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    (kghome / f"releases/{a}/.install.json").write_text(json.dumps(
        {"cpu_only": not older_gpu, "port": 8800, "serve_port": 40001, "viewer_port": 40002, "kbox_port": 40003}))
    cfg = tmp_path / ".config/cudaexplorer"
    live = {"cpu_only": True, "port": 8800, "serve_port": 8321, "viewer_port": 8765, "kbox_port": 8801}
    installer.write_private(cfg / "install.json", json.dumps(live))
    monkeypatch.setattr(installer, "port_taken", lambda port: port == live[held])
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: 0)
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=False, keep_store=True, no_systemd=True)) == 0
    assert json.loads((cfg / "install.json").read_text()) == dict(live, cpu_only=not older_gpu, **{held: back})
    assert f"another program holds {held} {live[held]}" in capsys.readouterr().out


@pytest.mark.parametrize("older_retention, preview, turned", [
    ("personal", {"preview": "public", "share_links": True}, {}),
    ("shared", {"preview": "public", "share_links": True},
     {"preview": "off", "preview_builds": False, "share_links": False}),
    ("shared", {"preview": "link", "share_links": False}, {"preview_builds": False})])
def test_a_rollback_keeps_page_only_and_the_guests_gpu_choice_and_turns_off_a_preview_the_older_release_cannot_guard(
        tmp_path, kghome, monkeypatch, capsys, older_retention, preview, turned):
    """Page-only and the guests' KernelBox are owner choices a rollback keeps too, so a public preview with open
    registration stays guarded. When the older release's retention cannot hold the preview set now, the rollback
    turns off the least that makes it hold, and says what: a public preview with open registration on a shared
    studio, where everyone who registers would share one workspace, goes with its builds and share links, while a
    link preview there keeps going and only its builds, which need personal retention, are turned off."""
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    older = {"cpu_only": True, "arch": "sm_90a", "port": 8800, "serve_port": 8321, "viewer_port": 8765,
             "kbox_port": 8801, "retention": older_retention, "personal_kbox": "shared"}
    (kghome / f"releases/{a}/.install.json").write_text(json.dumps(older))
    live = dict(older, retention="personal", page_only=True, personal_kbox="off", registration="open",
                preview_builds=True, **preview)
    installer.write_private(tmp_path / ".config/cudaexplorer/install.json", json.dumps(live))
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: 0)
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=False, keep_store=True, no_systemd=True)) == 0
    written = json.loads((tmp_path / ".config/cudaexplorer/install.json").read_text())
    said = [line for line in capsys.readouterr().out.splitlines() if "rollback turns these off" in line]
    assert written == dict(live, retention=older_retention, **turned)
    assert [line.split("turns these off: ", 1)[1].split(".", 1)[0] for line in said] == (
        [", ".join(turned)] if turned else [])
    if "preview" in turned:          # the flag that turns it on again names the mode it had
        assert f"--preview {preview['preview']}," in said[0]


@pytest.mark.parametrize("reinstall", [{"cpu_only": True}, {"retention": "shared"}], ids=["cpu-only", "shared"])
@pytest.mark.parametrize("choice, stays", [("shared", True), ("off", False), ("own", False)])
def test_a_rollback_of_a_reinstall_without_the_guests_kernelbox_keeps_the_older_releases_shared_one(
        tmp_path, kghome, monkeypatch, capsys, reinstall, choice, stays):
    """A --cpu-only or shared-retention reinstall writes no "personal_kbox" (personal_kbox_choice), and a rollback to
    the personal GPU release before it dropped that release's own "shared", so its people's serves got no GPU. That
    "shared" now stays, and the rollback says so. The release's "off" still goes, which the missing key means there
    too, so a later install takes the default again when the reinstall undid "off" (--own-personal-kbox); and so does
    an installer's "own" from before 2026-10-29, whose own KernelBox may listen on a port the reinstall gave to
    another."""
    a, b = f"{A}-gpu", f"{B}-cpu" if reinstall.get("cpu_only") else f"{B}-gpu"
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    older = {"cpu_only": False, "arch": "sm_90a", "port": 8800, "serve_port": 8321, "viewer_port": 8765,
             "kbox_port": 8801, "retention": "personal", "personal_kbox": choice}
    (kghome / f"releases/{a}/.install.json").write_text(json.dumps(older))
    without = {k: v for k, v in older.items() if k != "personal_kbox"}
    installer.write_private(tmp_path / ".config/cudaexplorer/install.json", json.dumps(without | reinstall))
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: 0)
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=False, keep_store=True, no_systemd=True)) == 0
    written = json.loads((tmp_path / ".config/cudaexplorer/install.json").read_text())
    assert written == (older if stays else without), written
    assert installer.shared_personal_kbox(written) is stays
    assert ("gives its guests the GPU again" in capsys.readouterr().out) is stays


def _fake_supervisor(kg: Path, body: str) -> subprocess.Popen:
    """A process that looks like this install's supervisor: ``<release>/.../kernelgod.py run``."""
    fake = kg / f"releases/{A}-cpu/repo/studio/cloud/selfhost/kernelgod.py"
    fake.parent.mkdir(parents=True, exist_ok=True)
    ready = fake.with_name("fake-supervisor.ready")
    ready.unlink(missing_ok=True)
    fake.write_text("def _ready():\n"
                    "    import os\n"
                    "    from pathlib import Path\n"
                    f"    Path({str(ready)!r}).write_text(str(os.getpid()))\n" + body)
    p = subprocess.Popen([sys.executable, str(fake), "run"])
    try:
        for _ in range(100):
            try:
                if ready.read_text() == str(p.pid):
                    break
            except FileNotFoundError:
                pass
            time.sleep(0.02)
        else:
            raise AssertionError("the fake supervisor never entered its ready body")
        (kg / "run").mkdir(parents=True, exist_ok=True)
        kernelgod.pidfile().write_text(f"{p.pid} {kernelgod.proc_start(p.pid)}\n")
        return p
    except BaseException:
        if p.poll() is None:
            p.kill()
        p.wait()
        raise
    finally:
        ready.unlink(missing_ok=True)


@pytest.mark.linux
def test_a_stale_pid_file_never_names_another_program(tmp_path, kghome):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "unrelated-kernelgod.py"])
    try:
        (kghome / "run").mkdir(parents=True)
        kernelgod.pidfile().write_text(f"{other.pid} {kernelgod.proc_start(other.pid)}\n")
        assert kernelgod.running_pid() is None
        assert kernelgod.cmd_stop(SimpleNamespace()) == 0 and other.poll() is None
    finally:
        other.kill()
        other.wait()
    p = _fake_supervisor(kghome, "import time\n_ready()\ntime.sleep(30)\n")
    try:
        assert kernelgod.running_pid() == p.pid
        kernelgod.pidfile().write_text(f"{p.pid} 1\n")            # the pid, reused by another start
        assert kernelgod.running_pid() is None
    finally:
        p.kill()
        p.wait()


def test_an_interrupted_rollback_finishes_before_anything_starts(tmp_path, kghome, monkeypatch, capsys):
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    snap = kghome / f"snapshots/{a}/kscope/data"
    snap.mkdir(parents=True)
    (snap / "mine.json").write_text("as A left it")
    (kghome / "data/kscope/data").mkdir(parents=True)
    (kghome / "data/kscope/data/mine.json").write_text("built under B")
    job = {"from": b, "to": a, "restore": True, "snap": str(kghome / f"snapshots/{a}/kscope"),
           "aside": str(kghome / "data/kscope.before-rollback-x"), "install_json": None}
    installer.write_private(kernelgod.rollback_journal(), json.dumps(job))
    # the store was put back, then it stopped before the links moved
    os.replace(kghome / "data/kscope", job["aside"])
    os.replace(job["snap"], kghome / "data/kscope")
    assert kernelgod.cmd_start(SimpleNamespace(no_systemd=True)) == 1
    assert "rollback was interrupted" in capsys.readouterr().out
    assert kernelgod.cmd_run(SimpleNamespace()) == kernelgod.EX_CONFIG
    started = []
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    monkeypatch.setattr(kernelgod, "cmd_start", lambda args: started.append(1) or 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda args: started.append(1) or 0)
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=False, keep_store=False, no_systemd=True)) == 0
    assert _link(kghome / "current") == a and _link(kghome / "previous") == b and started
    assert (kghome / "data/kscope/data/mine.json").read_text() == "as A left it"
    assert (Path(job["aside"]) / "data/mine.json").read_text() == "built under B"
    assert not kernelgod.rollback_journal().exists()


@pytest.mark.parametrize("cut", [False, True], ids=["ended", "cut before its journal went"])
def test_two_commands_put_the_snapshot_back_after_a_rollback_whose_release_did_not_start(kghome, monkeypatch, cut):
    """A release loop rolls a red full bundle B back with `cudaexplorer rollback --keep-store` and never moves a store.
    When release A does not start on the store as B left it, a person runs the two commands that
    the loop's urgent line gives: `rollback --keep-store` goes forward to
    B, which starts, and then `rollback --yes` goes back to A on the snapshot it left, with the newer store set aside and
    people's own workspaces in the store in use. The first does so too when the loop's rollback was cut off right before
    its journal was removed."""
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    store, snapshot = kghome / "data/kscope", kghome / f"snapshots/{a}/kscope"
    for name in (a, b):
        rel = kghome / "releases" / name
        (rel / ".install.json").write_text(json.dumps({
            "cpu_only": True, "arch": "sm_90a", "retention": "personal", "port": 9100, "serve_port": 9101,
            "viewer_port": 9102, "kbox_port": 9103}))
        (rel / "venv/bin").mkdir(parents=True)
        (rel / "venv/bin/python").write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        (rel / "venv/bin/python").chmod(0o755)
        cli = rel / "repo/studio/cloud/selfhost/kernelgod.py"         # its `start` notes the store it finds
        cli.parent.mkdir(parents=True)
        cli.write_text("import json, os, sys\nhome = os.environ['KG_HOME']\n"
                       "store = open(home + '/data/kscope/data/mine.json').read()\n"
                       f"with open(home + '/starts.jsonl', 'a') as f:\n    f.write(json.dumps([{name!r}, store]) + '\\n')\n"
                       f"sys.exit({name == a} and store == 'built under B')\n")
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    for pair, text in ((store, "built under B"), (snapshot, "as A left it")):
        (pair / "data").mkdir(parents=True)
        (pair / "data/mine.json").write_text(text)
    for name in ("people/p1/own.json", "work/.calllog/calls.jsonl"):        # which no snapshot holds
        (store / name).parent.mkdir(parents=True)
        (store / name).write_text(name)
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 0)
    keep_store = SimpleNamespace(yes=False, keep_store=True, no_systemd=True)

    def runs(release: str, before: str) -> bool:
        return _link(kghome / "current") == release and _link(kghome / "previous") == before

    assert kernelgod.cmd_rollback(keep_store) == 1                      # the loop's own: A does not start
    assert runs(a, before=b) and snapshot.is_dir() and not kernelgod.rollback_journal().exists()
    if cut:
        installer.write_private(kernelgod.rollback_journal(), json.dumps(
            {"from": b, "to": a, "restore": False, "snap": str(snapshot), "aside": "", "install_json": None}))

    assert kernelgod.cmd_rollback(keep_store) == 0
    assert runs(b, before=a) and (store / "data/mine.json").read_text() == "built under B" and snapshot.is_dir()

    assert kernelgod.cmd_rollback(SimpleNamespace(yes=True, keep_store=False, no_systemd=True)) == 0
    assert runs(a, before=b) and (store / "data/mine.json").read_text() == "as A left it"
    aside, = (kghome / "data").glob("kscope.before-rollback-*")
    assert (aside / "data/mine.json").read_text() == "built under B"
    assert (store / "people/p1/own.json").is_file() and not (aside / "people").exists()
    assert (aside / "work/.calllog/calls.jsonl").is_file() and not (store / "work").exists()
    assert not kernelgod.rollback_journal().exists() and not snapshot.parent.exists()
    starts = [json.loads(line) for line in (kghome / "starts.jsonl").read_text().splitlines()]
    assert starts == [[a, "built under B"], [b, "built under B"], [a, "as A left it"]]


def test_rollback_and_uninstall_change_nothing_when_the_studio_did_not_stop(tmp_path, kghome, monkeypatch):
    a, b = f"{A}-cpu", f"{B}-cpu"
    installer.claim_home(kghome, tmp_path / ".config/cudaexplorer")
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{b}")
    (kghome / "previous").symlink_to(f"releases/{a}")
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda args: 1)
    removed = []
    monkeypatch.setattr(installer, "remove_install", lambda *a, **k: removed.append(1))
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=True, keep_store=False, no_systemd=True)) == 1
    assert _link(kghome / "current") == b
    assert kernelgod.cmd_uninstall(SimpleNamespace(purge=True)) == 1 and not removed


def test_no_snapshot_is_kept_once_the_store_outgrows_one(tmp_path, monkeypatch):
    """The release left loses its older snapshot at once, since it no longer matches the store. Its previous
    release's goes only once the new release has come up (prune_snapshots), because a new release that does not is
    put back with that previous release, which a rollback still needs."""
    kg = tmp_path / "kg"
    for release in (f"{A}-cpu", f"{B}-cpu"):
        old = kg / f"snapshots/{release}/kscope"
        old.mkdir(parents=True)
        # an ordinary snapshot, with the receipt that main's snapshot_store and publish_snapshot write
        (old.parent / "SNAPSHOT.json").write_text(json.dumps({"release": release, "at": 1.0, "bytes": 0}))
    (kg / "data/kscope/data").mkdir(parents=True)
    (kg / "data/kscope/data/mine.json").write_text("x" * 100)
    monkeypatch.setattr(installer, "STORE_COPY_MAX", 10)
    assert "keeps the store as it is" in installer.snapshot_store(kg, f"{B}-cpu")
    assert sorted(p.name for p in (kg / "snapshots").iterdir()) == [f"{A}-cpu"]
    installer.prune_snapshots(kg, f"{B}-cpu")
    assert not (kg / "snapshots").exists()


@pytest.mark.linux
def test_an_install_that_must_keep_a_snapshot_switches_nothing_without_one(tmp_path, box, monkeypatch, capsys):
    """--require-snapshot, which an update script gives a full bundle: refused before the new release is built, and again
    as the snapshot is taken, for a store that outgrew it meanwhile, with the older snapshot left as it was. Each ends
    with an exit of its own, which says that the release before runs, so one that does not start again ends as any other
    failure. One that fits is kept as ever, and the release records which bundle it came from."""
    args = ["--cpu-only", "--port", str(box.port()), "--uv", str(box.uv), "--python", sys.executable]
    data, older = box.kg / "data/kscope/data", box.kg / "snapshots/older/kscope/mine"
    layout = _bundle(tmp_path, B)
    asked, must = ["--check-snapshot"], args + ["--bundle", str(layout), "--require-snapshot"]
    # a first install has no release to go back to, so it needs no snapshot
    assert installer.main(args + ["--bundle", str(_bundle(tmp_path, A)), "--require-snapshot"]) == 0
    assert installer.main(asked) == installer.NO_SNAPSHOT
    assert capsys.readouterr().out.splitlines()[-1] == (
        "cudaexplorer: no snapshot of the store can be kept: it holds nothing yet")
    data.mkdir(parents=True)
    (data / installer.LAYOUT_FILE).write_text(json.dumps({"layout": installer.STORE_LAYOUT}))
    (data / "mine.json").write_text("x" * 100)
    older.parent.mkdir(parents=True)
    older.write_text("an older release's")
    (older.parents[1] / "SNAPSHOT.json").write_text("{}")

    def refused():
        assert installer.main(must) == installer.NO_SNAPSHOT
        assert capsys.readouterr().err.endswith("(--require-snapshot), so nothing was switched\n")
        assert _link(box.kg / "current") == f"{A}-cpu" and not (box.kg / "previous").is_symlink() and older.is_file()
    box.calls.clear()
    with monkeypatch.context() as m:
        m.setattr(installer, "STORE_COPY_MAX", 10)
        assert installer.main(asked) == installer.NO_SNAPSHOT
        assert "more than the 1e-08 GB a snapshot may hold (installer.py STORE_COPY_MAX)" in capsys.readouterr().out
        refused()
        assert box.calls == [] and not (box.kg / f"releases/{B}-cpu").exists()      # before any build
    with monkeypatch.context() as m:                                # the store grows while the new release is smoked
        m.setattr(installer, "STORE_COPY_MAX", 1000)
        m.setattr(installer, "bake_fastload", lambda *a, **k: (data / "grown.json").write_text("x" * 2000))
        m.setattr(installer, "service_up", lambda current, env: (True, True))
        refused()
        assert ("smoke", f"{B}-cpu", True, installer.CPU_ARCH) in box.calls and box.calls[-1] == ("start", f"{A}-cpu")
        (data / "grown.json").unlink()

        def does_not_start(rel, env):
            raise installer.Refused("cudaexplorer start failed (a stub)")
        m.setattr(installer, "start", does_not_start)
        with pytest.raises(installer.Refused, match="start failed"):
            installer.main(must)
    assert installer.main(asked) == 0 and "can be kept: it is 0.00 GB, at most 5 GB" in capsys.readouterr().out
    assert installer.main(must) == 0 and _link(box.kg / "current") == f"{B}-cpu"
    assert (box.kg / f"snapshots/{A}-cpu/kscope/data/mine.json").is_file()
    [manifest] = json.loads((layout / "index.json").read_text())["manifests"]
    # a later install from another bundle of the same commit keeps the release that is there, and so the digest it names
    for bundle in (layout, _bundle(tmp_path / "other", B, reference_builder=b"raise SystemExit(0)")):
        assert installer.main(args + ["--bundle", str(bundle)]) == 0
        record = json.loads((box.kg / f"releases/{B}-cpu/.complete").read_text())
        assert (record["commit"], record["bundle_digest"]) == (B, manifest["digest"])


@pytest.mark.linux
def test_an_install_of_one_bundle_by_its_digest_takes_no_other(tmp_path, box):
    """--bundle-digest, which an update script gives the bundle that another install proved: another manifest at the
    bundle's place is refused before anything is built, and a release of its commit that another bundle left here, or
    one that names none, is never taken for it."""
    args = ["--cpu-only", "--port", str(box.port()), "--uv", str(box.uv), "--python", sys.executable, "--bundle"]
    first, other = (_bundle(tmp_path / name, B, reference_builder=builder) for name, builder in (
        ("first", b""), ("other", b"raise SystemExit(0)")))
    digest, others = (json.loads((b / "index.json").read_text())["manifests"][0]["digest"] for b in (first, other))
    before = _bundle(tmp_path, A)
    assert installer.main([*args, str(before)]) == 0
    box.calls.clear()

    def refused(bundle, asked, why):
        with pytest.raises(installer.Refused, match=why):
            installer.main([*args, str(bundle), "--bundle-digest", asked])
        assert _link(box.kg / "current") == f"{A}-cpu" and box.calls == []
    refused(first, others, f"is {digest}, and --bundle-digest asks for {others}, so nothing was switched")
    refused(first, "sha256:short", "is not sha256:<64 hex>")
    assert not (box.kg / f"releases/{B}-cpu").exists()
    assert installer.main([*args, str(first), "--bundle-digest", digest]) == 0 and _link(box.kg / "current") == f"{B}-cpu"
    assert installer.main([*args, str(first), "--bundle-digest", digest]) == 0          # the same one again
    assert installer.main([*args, str(before)]) == 0                                    # B's release stays, as previous
    box.calls.clear()
    refused(other, others, f"{B}-cpu that is here already came from {digest}")
    complete = box.kg / f"releases/{B}-cpu/.complete"
    record = json.loads(complete.read_text())
    complete.write_text(json.dumps({k: v for k, v in record.items() if k != "bundle_digest"}) + "\n")
    refused(first, digest, f"{B}-cpu that is here already came from a bundle it does not name")


@pytest.mark.linux
def test_a_signed_probe_goes_only_to_a_port_this_user_listens_on():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    try:
        port = s.getsockname()[1]
        assert kernelgod.listener_uids(port) == {os.getuid()} and kernelgod.port_is_ours(port)
    finally:
        s.close()
    assert kernelgod.listener_uids(port) == set() and not kernelgod.port_is_ours(port)


def test_a_listener_on_another_address_or_an_unreadable_table_authorizes_nothing(monkeypatch):
    rows = ["  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode",
            "   0: 0200007F:206D 00000000:0000 0A 00000000:00000000 00:00000000 00000000  {me}        0 1",
            "   1: 0100007F:206D 00000000:0000 0A 00000000:00000000 00:00000000 00000000  {other}     0 2"]
    real = Path.read_text

    def fake(self, *a, **k):
        if str(self) == "/proc/net/tcp":
            return "\n".join(r.format(me=os.getuid(), other=os.getuid() + 1) for r in rows)
        if str(self) == "/proc/net/tcp6":
            raise FileNotFoundError(self)
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", fake)
    # ours on 127.0.0.2:8301 does not vouch for another user's 127.0.0.1:8301
    assert kernelgod.listener_uids(0x206D) == {os.getuid() + 1} and not kernelgod.port_is_ours(0x206D)

    # Another user's listener on [::] beside ours on 127.0.0.1 must be IPv6-only, because Linux refuses a dual-stack
    # one a port that has an IPv4 listener, so no request to 127.0.0.1 reaches it. With no IPv4 listener
    # beside it, it may be dual-stack, and then it is the program such a request reaches.
    line = "   0: {addr}:206D {zero}:0000 0A 00000000:00000000 00:00000000 00000000 {uid:>5}        0 1"

    def another_users_v6_any(ours_on_v4: bool):
        def read(self, *a, **k):
            if str(self) == "/proc/net/tcp":
                ours = [line.format(addr="0100007F", zero="0" * 8, uid=os.getuid())] if ours_on_v4 else []
                return "\n".join([rows[0]] + ours)
            if str(self) == "/proc/net/tcp6":
                return "\n".join([rows[0], line.format(addr="0" * 32, zero="0" * 32, uid=os.getuid() + 1)])
            return real(self, *a, **k)
        return read
    monkeypatch.setattr(Path, "read_text", another_users_v6_any(ours_on_v4=True))
    assert kernelgod.listener_uids(0x206D) == {os.getuid()} and kernelgod.port_is_ours(0x206D)
    monkeypatch.setattr(Path, "read_text", another_users_v6_any(ours_on_v4=False))
    assert kernelgod.listener_uids(0x206D) == {os.getuid() + 1} and not kernelgod.port_is_ours(0x206D)

    def none(self, *a, **k):
        if str(self).startswith("/proc/net/tcp"):
            raise PermissionError(self)
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", none)
    assert kernelgod.listener_uids(0x206D) is None and not kernelgod.port_is_ours(0x206D)


def _recording_server(moves=None):
    """A loopback HTTP server that keeps each request's method, path and credentials and answers it 200, or 302 (or
    the code given with it) to ``moves[path]``: the door or serve a request means to reach, or a program it must
    not reach."""
    import http.server
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.command, self.path, self.headers.get("Authorization"),
                         self.headers.get("X-KScope-Actor-Sig")))
            body = b'{"ok": true, "people": []}'
            if self.path in (moves or {}):
                code, where = moves[self.path] if isinstance(moves[self.path], tuple) else (302, moves[self.path])
                self.send_response(code)
                self.send_header("Location", where)
                body = b""
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_GET = do_POST = do_DELETE = answer

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


@pytest.mark.linux
def test_a_listener_that_is_not_this_users_gets_no_owner_token_or_signature(monkeypatch, capsys):
    """owner_get sent the owner token, which is the whole owner console, to whatever listened on the door's
    port, and http() sent a signed owner header or a KernelBox token the same way where its caller did not check
    port_is_ours (the drain's and the update's status reads). While the studio is stopped or restarting, another
    user's program can hold that port. A request that carries a credential now goes only once the socket that
    took its connection is this user's, so a port taken between a check and the connect gets nothing either, and
    a command that would send one says why it did not."""
    srv, seen = _recording_server()
    port = srv.server_address[1]
    real = getattr(kernelgod, "peer_uid", None)
    try:
        # the socket that took the connection is another user's (raising=False: main has no peer_uid to stub)
        monkeypatch.setattr(kernelgod, "peer_uid", lambda sock: os.getuid() + 1, raising=False)
        for send in (lambda: kernelgod.owner_get(port, "/_kg/api/people", "the-owner-token"),
                     lambda: kernelgod.http(f"http://127.0.0.1:{port}/api/status", kernelgod.signed_owner("k")),
                     lambda: kernelgod.http(f"http://127.0.0.1:{port}/mcp", {"Authorization": "Bearer kbox"})):
            with pytest.raises(OSError, match="not this user's"):
                send()
        pid, why = kernelgod.person_named(port, "the-owner-token", "ann")
        assert pid is None and "not this user's" in why, why
        with pytest.raises(OSError) as held:
            kernelgod.owner_get(port, "/_kg/api/people", "the-owner-token")
        kernelgod.say_no_answer(port, held.value)
        said = capsys.readouterr().err
        assert "not this user's" in said and "cudaexplorer start" not in said, said
        # the socket tables do not show the other end: nothing is sent either
        monkeypatch.setattr(kernelgod, "peer_uid", lambda sock: None)
        with pytest.raises(OSError, match="do not show who took"):
            kernelgod.owner_get(port, "/_kg/api/people", "the-owner-token")
        # nor to any host but 127.0.0.1
        with pytest.raises(OSError, match="is not 127.0.0.1"):
            kernelgod.http(f"http://localhost:{port}/api/status", kernelgod.signed_owner("k"))
        assert seen == [], seen
        # the controls: a request with no credential still goes (door_ready reads the sign-in page that way), and
        # once the other end is this user's the token goes too
        assert kernelgod.http(f"http://127.0.0.1:{port}/_kg/login")[0] == 200
        monkeypatch.setattr(kernelgod, "peer_uid", real)
        assert kernelgod.owner_get(port, "/_kg/api/people", "the-owner-token")[0] == 200
        assert seen[-1][2] == "Bearer the-owner-token", seen
    finally:
        srv.shutdown()
        srv.server_close()
    # nothing listens: a refused connection, as before, so each command still says `cudaexplorer start` first (a
    # socket bound to the port and not listening keeps another test from taking it meanwhile)
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    try:
        with pytest.raises(OSError) as refused:
            kernelgod.owner_get(held.getsockname()[1], "/_kg/api/people", "the-owner-token")
    finally:
        held.close()
    assert isinstance(getattr(refused.value, "reason", refused.value), ConnectionRefusedError), refused.value
    kernelgod.say_no_answer(port, refused.value)
    assert "`cudaexplorer start` first" in capsys.readouterr().err


@pytest.mark.linux
def test_a_redirect_takes_a_credential_nowhere_but_its_own_port():
    """urllib's redirect handler copies every header to the new URL, so a
    Location from the door, which passes on its backends' own, sent the owner token wherever it named. A request
    that carries a credential now follows a redirect only on its own port (the door's /viewer to /viewer/)."""
    other, at_other = _recording_server()
    away = f"http://127.0.0.1:{other.server_address[1]}/"
    moves = {"/viewer": "/viewer/", "/away": away, "/away307": (307, away), "/out": "http://example.invalid/"}
    door, at_door = _recording_server(moves)
    port = door.server_address[1]
    moves["/two-ports"] = f"http://127.0.0.1:{port}:1/"       # urllib cannot read its port: no port of ours
    moves["/bad"] = "http://[::1/x"                              # nor its host: no traceback either
    try:
        assert kernelgod.http(f"http://127.0.0.1:{port}/viewer", {"Authorization": "Bearer the-owner-token"})[0] == 200
        assert at_door[-1][:3] == ("GET", "/viewer/", "Bearer the-owner-token"), at_door
        for path in ("/away", "/away307", "/out", "/two-ports", "/bad"):
            with pytest.raises(OSError, match="redirected"):
                kernelgod.owner_get(port, path, "the-owner-token")
        with pytest.raises(OSError, match="redirected"):
            kernelgod.http(f"http://127.0.0.1:{port}/away", kernelgod.signed_owner("k"))
        assert at_other == [], at_other
        # the control: a request with no credential follows it, and arrives with nothing to steal
        assert kernelgod.http(f"http://127.0.0.1:{port}/away")[0] == 200
        assert at_other == [("GET", "/", None, None)], at_other
    finally:
        for srv in (door, other):
            srv.shutdown()
            srv.server_close()


def test_the_other_end_of_a_connection_not_yet_accepted_is_its_listeners_owner(monkeypatch):
    """a kernel before 2025's (Ubuntu 24.04's 6.8, for one) prints a connection that waits in its
    listener's queue with uid 0 and inode 0, until accept() gives it a file. A busy serve or KernelBox that had not
    accepted yet then looked like another user's, so its own studio's commands failed. Such a socket is read as its
    listener's; one a newer kernel prints with a uid, or one that has a file, is read as itself."""
    me, other = os.getuid(), os.getuid() + 1
    head = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"

    def table(*rows):
        return "\n".join([head] + [f"   {i}: {local} {remote} {st} 00000000:00000000 00:00000000 00000000 {uid:>5} "
                                    f"0 {inode}" for i, (local, remote, st, uid, inode) in enumerate(rows)])
    door, client = "0100007F:22B0", "0100007F:A3C1"          # 127.0.0.1:8880, and our end of the connection
    sock = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 0xA3C1), getpeername=lambda: ("127.0.0.1", 0x22B0))
    ours_out = (client, door, "01", me, 9)
    shown = {"tcp6": None}
    real = Path.read_text

    def fake(self, *a, **k):
        if str(self) in ("/proc/net/tcp", "/proc/net/tcp6"):
            if shown[str(self)[10:]] is None:
                raise FileNotFoundError(self)
            return shown[str(self)[10:]]
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", fake)
    for listener, waiting, want in [
            ((door, "00000000:0000", "0A", me, 7), (door, client, "01", 0, 0), me),          # old kernel, ours
            ((door, "00000000:0000", "0A", other, 7), (door, client, "01", 0, 0), other),    # old kernel, theirs
            (("00000000:22B0", "00000000:0000", "0A", me, 7), (door, client, "01", 0, 0), me),   # on 0.0.0.0
            ((door, "00000000:0000", "0A", me, 7), (door, client, "01", me, 0), me),         # a newer kernel, ours
            ((door, "00000000:0000", "0A", other, 7), (door, client, "01", other, 0), other),  # a newer one, theirs
            ((door, "00000000:0000", "0A", me, 7), (door, client, "01", 65534, 0), me),      # old, user namespace
            ((door, "00000000:0000", "0A", me, 7), (door, client, "01", 0, 5), 0)]:          # accepted by root
        shown["tcp"] = table(listener, waiting, ours_out)
        assert kernelgod.peer_uid(sock) == want, (listener, waiting)
    shown["tcp"] = table((door, "00000000:0000", "0A", me, 7), ours_out)              # gone: nothing to vouch for
    assert kernelgod.peer_uid(sock) is None
    # a dual-stack listener on [::]: its end of our IPv4 connection sits in tcp6, IPv4-mapped
    mapped, anyv6 = "0000000000000000FFFF0000", "0" * 32
    for owner, uid, inode, want in [(me, me, 0, me), (me, 0, 0, me), (other, other, 0, other), (me, other, 9, other)]:
        shown["tcp6"] = table((anyv6 + ":22B0", anyv6 + ":0000", "0A", owner, 7),
                              (mapped + door, mapped + client, "01", uid, inode))
        assert kernelgod.peer_uid(sock) == want, (owner, uid, inode)


@pytest.mark.linux
def test_a_set_proxy_variable_is_ignored_by_every_loopback_request():
    """urllib's default opener takes http_proxy and all_proxy from the environment and, with no no_proxy,
    sends even a request for 127.0.0.1 to the proxy, so a timer or unit with a proxy set handed the proxy the owner
    token, the owner's signature and KernelBox's token. A fresh process is used, because urllib builds its
    default opener once, from the environment it first sees."""
    door, at_door = _recording_server()
    proxy, at_proxy = _recording_server()
    try:
        port = door.server_address[1]
        code = "\n".join([
            "import sys",
            f"sys.path[:0] = [{str(SELFHOST)!r}, {str(CLOUD)!r}]",
            "import kernelgod",
            f"print(kernelgod.owner_get({port}, '/_kg/api/people', 'the-owner-token')[0])",
            f"print(kernelgod.http('http://127.0.0.1:{port}/api/status', kernelgod.signed_owner('k'))[0])",
            f"print(kernelgod.kbox_ready({port}, 'the-kbox-token'))",
            f"print(kernelgod.http('http://127.0.0.1:{port}/_kg/login')[0])"])
        via = f"http://127.0.0.1:{proxy.server_address[1]}"
        env = {k: v for k, v in os.environ.items() if k.lower() not in ("no_proxy", "http_proxy", "https_proxy",
                                                                          "all_proxy")}
        env.update(http_proxy=via, HTTP_PROXY=via, https_proxy=via, all_proxy=via, ALL_PROXY=via)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        assert at_proxy == [], at_proxy
        assert r.stdout.split() == ["200", "200", "False", "200"], r.stdout
        creds = [(m, p, auth, sig is not None) for m, p, auth, sig in at_door]
        assert creds[:3] == [("GET", "/_kg/api/people", "Bearer the-owner-token", False),
                             ("GET", "/api/status", None, True),
                             ("POST", "/mcp", "Bearer the-kbox-token", False)], creds
    finally:
        for srv in (door, proxy):
            srv.shutdown()
            srv.server_close()


def test_a_finished_rollbacks_journal_is_dropped_and_a_clash_is_refused(tmp_path, kghome, capsys):
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    (kghome / "current").symlink_to(f"releases/{a}")
    (kghome / "previous").symlink_to(f"releases/{b}")
    job = {"from": b, "to": a, "restore": False, "snap": str(kghome / "none"), "aside": "", "install_json": None}
    installer.write_private(kernelgod.rollback_journal(), json.dumps(job))
    assert kernelgod.interrupted_rollback() is None and not kernelgod.rollback_journal().exists()
    snap = kghome / f"snapshots/{a}/kscope"
    snap.mkdir(parents=True)
    (kghome / "data/kscope").mkdir(parents=True)
    (kghome / "data/aside").mkdir()
    job = dict(job, restore=True, snap=str(snap), aside=str(kghome / "data/aside"))
    with pytest.raises(SystemExit, match="both exist"):
        kernelgod.finish_rollback(job)
    assert snap.is_dir()
    assert kernelgod.unused(kghome / "data/aside").name == "aside-2"


@pytest.mark.linux
def test_stop_kills_a_supervisor_that_ignores_sigterm_and_only_then_drops_the_pidfile(tmp_path, kghome, monkeypatch):
    p = _fake_supervisor(kghome, "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n_ready()\ntime.sleep(60)\n")
    try:
        end = time.time() + 10
        while kernelgod.running_pid() != p.pid and time.time() < end:
            time.sleep(0.05)
        monkeypatch.setattr(kernelgod, "SUPERVISOR_STOP_S", 1)
        assert kernelgod.cmd_stop(SimpleNamespace()) == 0
        assert p.wait(5) == -signal.SIGKILL and not kernelgod.pidfile().exists()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_a_cli_step_past_its_time_is_a_plain_refusal(tmp_path, capsys):
    rel = tmp_path / "rel"
    (rel / "venv/bin").mkdir(parents=True)
    (rel / "venv/bin/python").symlink_to(sys.executable)
    cli = rel / "repo/studio/cloud/selfhost/kernelgod.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("import time\nprint('waiting for KernelScope (15 s so far)', flush=True)\ntime.sleep(30)\n")
    t0 = time.monotonic()
    with pytest.raises(SystemExit, match="did not finish within 1 s"):
        installer.kernelgod(rel, "start", env=dict(os.environ), timeout=1, stream=True)
    assert time.monotonic() - t0 < 10
    assert "waiting for KernelScope" in capsys.readouterr().out
    assert installer.START_WAIT_S == kernelgod.START_WAIT_S


def test_the_unit_quotes_its_paths(monkeypatch, tmp_path):
    odd = tmp_path / 'a b%c$d"e'
    monkeypatch.setenv("KG_HOME", str(odd))
    monkeypatch.setenv("HOME", str(odd))
    text = kernelgod.unit_text()
    env = next(x for x in text.splitlines() if x.startswith("Environment="))
    ex = next(x for x in text.splitlines() if x.startswith("ExecStart="))
    assert env == 'Environment="KG_HOME=' + str(odd).replace("%", "%%").replace('"', '\\"') + '"'
    assert ex.startswith('ExecStart="') and ex.endswith('" run') and "$$d" in ex and "%%c" in ex
    assert f"RestartPreventExitStatus={kernelgod.EX_CONFIG}" in text


def test_a_personal_serve_gets_the_operators_person_memory_cap(tmp_path, monkeypatch):
    # child_env drops every KSCOPE_ name, so the supervisor hands this one on, on a reload too
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("KSCOPE_PERSON_MEM_MAX", "16G")
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)
    sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True, "retention": "personal"})
    for reload in (False, True):
        if reload:
            sup.configure()
        serve = next(child for child in sup.children if child.name == "serve")
        assert serve.env["KSCOPE_PERSON_MEM_MAX"] == "16G"


@pytest.mark.parametrize("retention", ["personal", "shared"])
def test_the_operators_person_slots_reach_the_serve(tmp_path, monkeypatch, retention):
    # child_env drops every KSCOPE_ name, so KSCOPE_PERSON_OPS (0 switches person slots off) never
    # reached the serve, which kept its 2 slots for people on top of box_sizes' parallel ops
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("KSCOPE_PERSON_OPS", "0")
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)
    sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True, "retention": retention})
    serve = next(child for child in sup.children if child.name == "serve")
    assert serve.env["KSCOPE_PERSON_OPS"] == "0"


@pytest.mark.parametrize("cfg, growth", [({}, "5"), ({"growth_free_gib": 12}, "12"), ({"growth_free_gib": 0}, "0"),
                                         ({"growth_free_gib": "lots"}, "5"), ({"growth_free_gib": True}, "5")])
def test_the_serve_gets_the_free_disk_floor_of_the_install(tmp_path, monkeypatch, cfg, growth):
    # under this much free disk a person's serve stores nothing new; child_env drops every KSCOPE_ name
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)
    sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True, "retention": "personal", **cfg})
    serve = next(child for child in sup.children if child.name == "serve")
    assert serve.env["KSCOPE_GROWTH_FREE_GIB"] == growth
    assert (kernelgod.SIGNUP_FREE_GIB, kernelgod.GROWTH_FREE_GIB) == (20, 5)


@pytest.mark.parametrize("env, cfg, on", [(None, {}, False), ("0", {}, False), (None, {"likely_pooling": "yes"}, False),
                                          ("1", {}, True), (None, {"likely_pooling": True}, True)])
def test_the_serve_links_likely_same_people_only_when_the_owner_turned_it_on(tmp_path, monkeypatch, env, cfg, on):
    # off by default; child_env drops every KSCOPE_ name, so the supervisor hands the choice on
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    monkeypatch.delenv("KSCOPE_LIKELY_POOL", raising=False)
    if env is not None:
        monkeypatch.setenv("KSCOPE_LIKELY_POOL", env)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)
    sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True, "retention": "personal", **cfg})
    serve = next(child for child in sup.children if child.name == "serve")
    assert serve.env.get("KSCOPE_LIKELY_POOL") == ("1" if on else None)


def test_the_operators_person_budget_reaches_the_serve(tmp_path, monkeypatch, capsys):
    # the personal front reads each person's hourly budget of builds and shared-GPU runs from the serve's
    # environment, and child_env drops every KSCOPE_ name, so the supervisor passes the two settings on
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("KSCOPE_PERSON_BUILDS_PER_HOUR", " 30 ")
    monkeypatch.setenv("KSCOPE_PERSON_GPU_RUNS_PER_HOUR", "0")
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)
    sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True, "retention": "personal"})
    for reload in (False, True):
        if reload:
            sup.configure()
        serve = next(child for child in sup.children if child.name == "serve")
        assert serve.env["KSCOPE_PERSON_BUILDS_PER_HOUR"] == "30"
        assert serve.env["KSCOPE_PERSON_GPU_RUNS_PER_HOUR"] == "0"
    # a value the serve would refuse to start on is left out with one warning, so a typo never stops the front
    monkeypatch.setenv("KSCOPE_PERSON_BUILDS_PER_HOUR", "sixty")
    monkeypatch.setenv("KSCOPE_PERSON_GPU_RUNS_PER_HOUR", "1" * 5000)
    capsys.readouterr()
    sup.configure()
    serve = next(child for child in sup.children if child.name == "serve")
    assert "KSCOPE_PERSON_BUILDS_PER_HOUR" not in serve.env and "KSCOPE_PERSON_GPU_RUNS_PER_HOUR" not in serve.env
    said = capsys.readouterr().out
    assert said.count("WARNING: KSCOPE_PERSON_BUILDS_PER_HOUR='sixty' is not a whole number") == 1
    assert said.count("WARNING: KSCOPE_PERSON_GPU_RUNS_PER_HOUR=") == 1
    for good, bad in (("0", "-1"), ("12", "1.5"), ("7", "\u0661")):
        assert kernelgod.whole_number(good) and not kernelgod.whole_number(bad)
    # unset, the serve keeps its own defaults (person_budget.BUILDS_PER_HOUR, GPU_RUNS_PER_HOUR)
    monkeypatch.delenv("KSCOPE_PERSON_BUILDS_PER_HOUR")
    monkeypatch.setenv("KSCOPE_PERSON_GPU_RUNS_PER_HOUR", "  ")
    sup.configure()
    serve = next(child for child in sup.children if child.name == "serve")
    assert "KSCOPE_PERSON_BUILDS_PER_HOUR" not in serve.env and "KSCOPE_PERSON_GPU_RUNS_PER_HOUR" not in serve.env


def test_the_operators_person_request_rate_reaches_the_serve_only_when_the_front_takes_it(tmp_path, monkeypatch,
                                                                                           capsys):
    # The personal front reads each person's request rate from the serve's environment (KernelScope's
    # serve/person_rate.py), and child_env drops every KSCOPE_ name, so the supervisor passes it on when it is valid
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    monkeypatch.delenv("KSCOPE_PERSON_REQUEST_RATE", raising=False)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)
    sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                               {"cpu_only": True, "retention": "personal"})

    def passed():
        sup.configure()
        return next(child for child in sup.children if child.name == "serve").env.get("KSCOPE_PERSON_REQUEST_RATE")
    assert passed() is None                                 # unset: the front keeps its own default
    for value, sent in ((" 20,120 ", "20,120"), ("0.5 , 3", "0.5 , 3"), ("0", "0"),
                        ("0.01,1000000", "0.01,1000000")):
        monkeypatch.setenv("KSCOPE_PERSON_REQUEST_RATE", value)
        assert passed() == sent
    capsys.readouterr()
    # past the front's bounds too: a rate under 0.01 a second (an endless wait) or a burst over 1000000 (one of 309
    # digits overflowed the front's float() at its start)
    for bad in ("20", "20,", "0,120", "20,0", "-1,5", "1e3,5", "20,1.5", "inf,5", "fast", "1" * 5000 + ",5",
                "5," + "1" * 5000, "0.009,5", "0.001,5", "5,1000001", "5," + "9" * 309):
        monkeypatch.setenv("KSCOPE_PERSON_REQUEST_RATE", bad)
        assert passed() is None, bad
        assert capsys.readouterr().out.count("WARNING: KSCOPE_PERSON_REQUEST_RATE=") == 1, bad


def test_the_unit_delegates_its_cgroup_with_its_processes_in_a_leaf():
    # A personal serve makes each person's cgroup beside the supervisor leaf (KernelScope's
    # person_cgroups.py), which cgroup v2 allows only in a delegated cgroup that holds no process itself.
    lines = kernelgod.unit_text().splitlines()
    assert "Delegate=yes" in lines and "DelegateSubgroup=supervisor" in lines


def test_one_persons_out_of_memory_kill_does_not_stop_the_unit():
    # A kill at one person's memory cap happens inside the unit's cgroup; the unit must go on rather than stop
    # everyone (systemd's OOMPolicy=stop), whatever the systemd version's default for a delegated unit is.
    lines = kernelgod.unit_text().splitlines()
    assert "OOMPolicy=continue" in lines[lines.index("[Service]"):lines.index("[Install]")]


def test_the_unit_makes_every_file_private():
    lines = kernelgod.unit_text().splitlines()
    assert "UMask=0077" in lines[lines.index("[Service]"):lines.index("[Install]")]


@pytest.mark.parametrize("made_before", [False, True])
def test_the_claimed_home_is_private_even_when_it_was_made_before(tmp_path, made_before):
    # an owner who ran mkdir /srv/cx under umask 022 and then installed with --home /srv/cx
    home = tmp_path / "cx"
    if made_before:
        home.mkdir(mode=0o755)
        home.chmod(0o755)
    rec = installer.claim_home(home, tmp_path / ".config/cudaexplorer")
    assert stat.S_IMODE(home.stat().st_mode) == 0o700 and rec["home_existed"] is made_before


@pytest.mark.parametrize("record, settings, environment, warned", [
    ({"person_isolation": "off"}, {}, "", True),
    ({"person_isolation": "required"}, {}, "", False),
    (None, {kernelgod.ISOLATION_KEY: True}, "", False),
    (None, {}, "1", False),
    (None, {}, "", True),
])
def test_an_invite_warns_when_person_isolation_is_off(monkeypatch, record, settings, environment, warned):
    import _kg_admin
    monkeypatch.setattr(kernelgod, "runs_personal", lambda cfg: True)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: record)
    monkeypatch.setenv(_kg_admin.PERSON_ISOLATION, environment)
    warning = _kg_admin.isolation_off_warning(settings)
    assert (warning is not None) is warned
    if warned:
        assert "--isolation required" in warning
    # a studio with no person serves has nothing to isolate
    monkeypatch.setattr(kernelgod, "runs_personal", lambda cfg: False)
    assert _kg_admin.isolation_off_warning(settings) is None


def test_a_registry_bundle_must_be_pinned_by_digest(tmp_path):
    with pytest.raises(SystemExit, match="pinned by digest"):
        installer.Bundle("ghcr.io/owner/kernelgod-bundle:latest", tmp_path)
    b = installer.Bundle("ghcr.io/owner/kernelgod-bundle@sha256:" + "0" * 64, tmp_path)
    assert (b.host, b.repo) == ("ghcr.io", "owner/kernelgod-bundle")


def test_a_local_bundle_is_read_by_digest_and_a_changed_blob_is_refused(tmp_path):
    lay = _layout(tmp_path, {"lock": _layer({"lock/BUNDLE.json": b"{}"}), "tree": _layer({"repo/a": b"x"})})
    b = installer.Bundle(str(lay), tmp_path / "cache")
    layers = b.layers()
    assert set(layers) == {"lock", "tree"}
    p = b.blob(layers["tree"]["digest"], layers["tree"]["size"])
    installer.extract(p, tmp_path / "rel")
    assert (tmp_path / "rel/repo/a").read_bytes() == b"x"
    hexd = layers["lock"]["digest"].split(":")[1]
    (lay / "blobs/sha256" / hexd).write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="refused"):
        b.blob(layers["lock"]["digest"])


def test_the_registry_token_goes_to_the_registrys_own_https_host_only(tmp_path):
    b = installer.Bundle("ghcr.io/owner/kernelgod-bundle@sha256:" + "0" * 64, tmp_path)
    for realm in ('Bearer realm="https://evil.example/token"', 'Bearer realm="http://ghcr.io/token"'):
        with pytest.raises(SystemExit, match="not sent there"):
            b._login(realm)


@pytest.mark.linux
def test_the_saved_registry_token_goes_only_to_the_registry_it_was_made_for(tmp_path, box, monkeypatch):
    """The saved read token (KG_INSTALL_TOKEN_FILE, or registry-token in the config folder) is a token for the
    project's registry. A bundle on another registry is fetched without it, and only --token-file sends a token
    there."""
    saved, mine = tmp_path / "saved-token", tmp_path / "my-token"
    saved.write_text("saved-" + "s" * 20 + "\n")
    mine.write_text("mine-" + "m" * 20 + "\n")
    monkeypatch.setenv("KG_INSTALL_TOKEN_FILE", str(saved))
    sent = []

    def urlopen(req, timeout=None):
        url = urllib.parse.urlsplit(req.full_url)
        if url.path == "/token":
            sent.append((url.hostname, req.get_header("Authorization")))
            return io.BytesIO(b'{"token": "t"}')
        if req.get_header("Authorization") == "Bearer t":
            return io.BytesIO(b"{}")              # a manifest that does not match the pinned digest
        challenge = f'Bearer realm="https://{url.hostname}/token",service="{url.hostname}"'
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {"WWW-Authenticate": challenge},
                                     io.BytesIO())
    monkeypatch.setattr(installer.urllib.request, "urlopen", urlopen)

    def basic(path):
        return "Basic " + base64.b64encode(f"cudaexplorer:{path.read_text().strip()}".encode()).decode()
    tail = ["--uv", str(box.uv), "--python", sys.executable, "--cpu-only"]
    for host in ("ghcr.io", "mirror.example"):
        with pytest.raises(SystemExit, match="does not match its pinned digest"):
            installer.main(tail + ["--bundle", f"{host}/owner/kernelgod-bundle@sha256:" + "0" * 64])
    assert sent == [("ghcr.io", basic(saved)), ("mirror.example", None)]
    sent.clear()
    with pytest.raises(SystemExit, match="does not match its pinned digest"):
        installer.main(tail + ["--bundle", "mirror.example/owner/kernelgod-bundle@sha256:" + "0" * 64,
                               "--token-file", str(mine)])
    assert sent == [("mirror.example", basic(mine))]


def test_gpu_arches_map_to_the_fleet():
    arches = ["sm_80", "sm_89", "sm_90a", "sm_100a", "sm_120a"]
    assert installer.gpu_arch_supported("sm_90", arches) == "sm_90a"
    assert installer.gpu_arch_supported("sm_120", arches) == "sm_120a"
    assert installer.gpu_arch_supported("sm_86", arches) is None


def test_a_store_is_fresh_until_something_but_settings_is_in_it(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/settings.json").write_text("{}")
    (tmp_path / "data/format.json").write_text('{"layout": "kscope-items@1"}')    # the layout stamp
    assert kernelgod.fresh(tmp_path)
    (tmp_path / "work").mkdir()
    (tmp_path / "work/x").write_text("1")
    assert not kernelgod.fresh(tmp_path)


@pytest.mark.linux
def test_the_box_check_names_what_is_wrong(monkeypatch, tmp_path):
    monkeypatch.setattr(installer.platform, "machine", lambda: "aarch64")
    with pytest.raises(SystemExit, match="x86_64"):
        installer.check_box(True, tmp_path)
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(installer, "glibc_version", lambda: (2, 17))
    with pytest.raises(SystemExit, match="glibc 2.28"):
        installer.check_box(True, tmp_path)
    monkeypatch.setattr(installer, "glibc_version", lambda: (2, 39))
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="--cpu-only"):
        installer.check_box(False, tmp_path)


def test_the_gpu_check_says_when_the_drivers_hmm_is_on_and_what_that_means(monkeypatch, tmp_path, capsys):
    """A GPU box whose driver lets a kernel reach host memory goes on to the download, since the worker's own
    question decides, and the owner is told before it. Where the worker turns HMM off for its own process
    (nvidia_uvm 530 to 595 or 610 on) one line says so, that the install's check proves it, and where the guide
    says how to turn HMM off for every process. With an nvidia_uvm version the worker does not know, the owner is
    told that GPU runs will be refused, the two lines to check, how to turn it off, that the install's check fails
    meanwhile, the install without GPU runs, and where the guide says more. Where nvidia-smi names an Addressing
    Mode it decides, so None there is told nothing whatever nvidia_uvm's parameter reads. An nvidia-smi that names
    none leaves it to the parameter, and a box with neither is told nothing."""
    smi = {"mode": "HMM", "driver": "580.65.06"}

    def run(cmd, **kw):
        out = (f"NVIDIA RTX 6000 Ada Generation, {smi['driver']}, 8.9\n" if cmd[1].startswith("--query-gpu=")
               else "    Product Name                          : NVIDIA RTX 6000 Ada Generation\n"
                    + (f"    Addressing Mode                       : {smi['mode']}\n" if smi["mode"] else ""))
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(installer.subprocess, "run", run)
    monkeypatch.setattr(installer, "HMM_OFF", tmp_path / "uvm_disable_hmm")
    assert installer.check_gpu() == {"gpu": "NVIDIA RTX 6000 Ada Generation", "driver": "580.65.06",
                                     "sm": "sm_89", "gpus": 1}
    said = capsys.readouterr().out
    assert "the driver's HMM is on: nvidia-smi -q says Addressing Mode : HMM" in said, said
    for words in ("turns it off for its own process, which driver 580.65.06 lets it do",
                  "runs a kernel only once the driver says it is off", "The install's check runs a kernel on the GPU",
                  "except on an install that is not page-only with KBOX_WORKER_PAGEABLE_ACCESS=allow in the "
                  "environment of this command and of the studio, which lets the kernel past the driver's question",
                  "docs/self-hosting.md"):
        assert words in said, (words, said)
    assert "GPU runs will be refused" not in said and "--cpu-only" not in said, said
    smi["driver"] = "600.10.01"
    installer.check_gpu()
    said = capsys.readouterr().out
    assert "GPU runs will be refused" in said and "Addressing Mode : HMM" in said, said
    assert "cannot turn it off for its own process with driver 600.10.01, so it starts no GPU worker" in said
    for words in ("grep -i 'Addressing Mode'` must read None", "uvm_disable_hmm` must read Y",
                  "options nvidia_uvm uvm_disable_hmm=1", "update-initramfs -u", "so it fails while HMM is on",
                  "--cpu-only", "lets them past the driver's question instead, on an install that is not page-only",
                  "docs/self-hosting.md"):
        assert words in said, (words, said)
    installer.HMM_OFF.write_text("N\n")
    for mode, found in (("None", None), ("", f"{installer.HMM_OFF} reads N")):
        smi["mode"] = mode
        installer.check_gpu()
        said = capsys.readouterr().out
        assert (found in said and "GPU runs will be refused" in said) if found else said == "", (mode, said)
    installer.HMM_OFF.write_text("Y\n")
    installer.check_gpu()
    assert capsys.readouterr().out == ""
    installer.HMM_OFF.unlink()
    installer.check_gpu()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("shell", [{}, {"KG_TOOLKIT_EPOCH": "13.4"}, {"KG_ORACLE_BUILD": "13.4.92"}])
def test_a_bundle_pins_every_nvidia_wheel_as_the_tree_does_whatever_the_building_shell_selects(shell, monkeypatch):
    """The bundle's wheels are the tree's own pins, nvdisasm, the ISA oracle, at 13.5.37 among them, and the
    shell that builds never moves them."""
    for name in ("KG_ORACLE_BUILD", "KG_TOOLKIT_EPOCH"):
        monkeypatch.delenv(name, raising=False)
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    pins = build_bundle.nvidia_pins(REPO)
    assert [p for p in pins if p.startswith("nvidia-cuda-nvdisasm==")] == ["nvidia-cuda-nvdisasm==13.5.37"]
    probe = ("import json, sys; sys.path[:0] = sys.argv[1:]; from kerneltools import cuda_toolchain as t; "
             "print(json.dumps(t.pin_requirements()))")
    env = {k: v for k, v in os.environ.items() if k not in ("KG_ORACLE_BUILD", "KG_TOOLKIT_EPOCH")}
    tree = json.loads(subprocess.run([sys.executable, "-c", probe, str(REPO / "studio/kerneltools/python"),
                                      str(REPO / "core")], env=env, check=True, capture_output=True, text=True,
                                     timeout=120).stdout)
    assert pins == tree


def test_the_childrens_env_names_the_oracle_the_release_lock_installed(tmp_path, monkeypatch):
    """KG_ORACLE_BUILD is the nvdisasm the lock pins, so the oracle of record is the binary
    NVDISASM names; a release whose lock pins none passes no inherited value on."""
    monkeypatch.setenv("KG_HOME", str(tmp_path))
    monkeypatch.setenv("KG_ORACLE_BUILD", "13.4.92")
    root = tmp_path / "current"
    (root / "lock").mkdir(parents=True)
    (root / "lock/nvidia.txt").write_text("nvidia-cuda-nvcc==13.5.37 \\\n    --hash=sha256:00\n"
                                          "nvidia-cuda-nvdisasm==13.5.37 \\\n    --hash=sha256:11\n")
    env = kernelgod.child_env(root, {"cpu_only": True}, ports={})
    assert env["KG_ORACLE_BUILD"] == "13.5.37" and env["NVDISASM"] == str(root / "cuda/bin/nvdisasm")
    assert kernelgod.release_cuda_version(root) == "13.5"
    (root / "lock/nvidia.txt").write_text("nvidia-cuda-nvcc==13.5.37\n")
    assert "KG_ORACLE_BUILD" not in kernelgod.child_env(root, {"cpu_only": True}, ports={})


def test_the_gpu_lock_adds_the_kept_wheels_without_their_dependencies_and_torch_by_its_url(tmp_path, monkeypatch):
    """The studio set is this tree's real scripts/venv_requirements.txt, so a GPU extra the tree does not pin, or
    pins at another version than the studio set, fails here and not in a bundle build."""
    studio = tmp_path / "studio.txt"
    studio.write_text("".join(f"{r} \\\n    --hash=sha256:aa\n" for r in build_bundle.requirements(REPO)))
    kept = tmp_path / "kept.txt"
    kept.write_text("pyyaml==6.0.3\nsympy==1.14.0\ntorch==2.12.1+cu132\n")
    asked = {}

    def fake_lock(reqs, out, *, no_deps=False):
        asked.update(reqs=reqs, no_deps=no_deps)
        out.write_text("".join(f"{r} \\\n    --hash=sha256:bb\n" for r in reqs))
    monkeypatch.setattr(build_bundle, "lock", fake_lock)
    monkeypatch.setattr(build_bundle, "torch_wheel", lambda pin: f"torch @ https://x/{pin} --hash=sha256:cc")
    out = tmp_path / "gpu.txt"
    build_bundle.gpu_lock(kept, studio, out)
    assert asked["no_deps"] is True
    assert asked["reqs"] == ["sympy==1.14.0", "cuda-python==13.4.1", "cuda-core==1.2.0", "nvidia-ml-py==13.610.43"]
    text = out.read_text()
    assert text.startswith(studio.read_text()) and text.count("pyyaml==") == 1
    assert text.rstrip().endswith("torch @ https://x/torch==2.12.1+cu132 --hash=sha256:cc")
    kept.write_text("sympy==1.14.0\n")
    with pytest.raises(SystemExit, match="0 torch pins"):
        build_bundle.gpu_lock(kept, studio, out)
    kept.write_text("PyYAML==6.0.2\ntorch==2.12.1+cu132\n")         # another spelling, another version
    with pytest.raises(SystemExit, match="pin different versions"):
        build_bundle.gpu_lock(kept, studio, out)


def test_the_gpu_extras_stay_out_of_the_hosted_image_and_match_its_cuda_bindings():
    """The hosted CPU image installs every line of scripts/venv_requirements.txt, so the GPU extras live in
    build_bundle.GPU_EXTRAS. They install without their dependencies, so the cuda-python metapackage's own
    requirement, cuda-bindings at its major.minor, is checked against the studio set here."""
    studio = dict(r.split("==", 1) for r in build_bundle.requirements(REPO))
    assert not set(build_bundle.GPU_EXTRAS) & set(studio)
    minor = lambda v: v.split(".")[:2]                                  # noqa: E731
    assert minor(build_bundle.GPU_EXTRAS["cuda-python"]) == minor(studio["cuda-bindings"])


def _ptxas_pins(tmp_path, payload, archive_payload=None):
    """rel/lock/import_ptxas.json pinning ``payload`` as ptxas 9.9.1, in a file:// archive that
    holds ``archive_payload`` instead when given (a build that is not its pin)."""
    member = "cuda_nvcc-linux-x86_64-9.9.1-archive/bin/ptxas"
    body = payload if archive_payload is None else archive_payload
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        info = tarfile.TarInfo(member)
        info.size = len(body)
        t.addfile(info, io.BytesIO(body))
    tmp_path.mkdir(parents=True, exist_ok=True)
    arc = tmp_path / "archive.tar.xz"
    arc.write_bytes(buf.getvalue())
    rel = tmp_path / "rel"
    (rel / "lock").mkdir(parents=True)
    (rel / "lock/import_ptxas.json").write_text(json.dumps({
        "schema": installer.IMPORT_PTXAS_SCHEMA, "platform": "linux-x86_64", "ptxas": {"9.9.1": {
            "member": member, "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload),
            "archive": {"url": arc.as_uri(), "sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                        "size": len(buf.getvalue())}}}}))
    return rel


def test_the_install_ships_each_pinned_import_ptxas_once_read_only(tmp_path):
    """The installer writes the import check's pinned ptxas builds where every release's serve
    finds them (kernelgod.child_env), keeps one already in place, and refuses a build that is not
    its pin."""
    payload = b"#!/bin/sh\necho ptxas\n"
    rel = _ptxas_pins(tmp_path, payload)
    tc = tmp_path / "kg/toolchains"
    assert installer.build_import_ptxas(rel, tc) == "import ptxas: 1 of 1 fetched"
    out = tc / "import-ptxas/9.9.1/ptxas"
    assert out.read_bytes() == payload and stat.S_IMODE(out.stat().st_mode) == 0o555
    assert sorted(os.listdir(tc / "import-ptxas")) == ["9.9.1"]
    assert installer.build_import_ptxas(rel, tc) == "import ptxas: 0 of 1 fetched"
    bad = _ptxas_pins(tmp_path / "bad", payload, archive_payload=b"#!/bin/sh\necho other\n")
    with pytest.raises(installer.Refused, match="not the pinned build"):
        installer.build_import_ptxas(bad, tmp_path / "kg2/toolchains")
    assert not (tmp_path / "kg2/toolchains/import-ptxas/9.9.1").exists()


def test_the_serve_runs_the_releases_cuda_and_finds_the_shipped_import_ptxas(tmp_path, monkeypatch):
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("CUDA_BIN", "/usr/local/cuda/bin")
    env = kernelgod.child_env(tmp_path / "kg/current", {"cpu_only": True}, ports={})
    assert env["CUDA_BIN"] == str(tmp_path / "kg/current/cuda/bin")
    assert env["KSCOPE_IMPORT_PTXAS_DIR"] == str(kernelgod.home() / "toolchains/import-ptxas")
    assert env["KSCOPE_LIBRARY_DIR"] == str(kernelgod.home() / "toolchains/libraries")


def test_a_fetch_of_the_releases_libraries_never_fails_a_start_or_an_update(tmp_path, monkeypatch, capsys):
    """The release's own libraries.py lays its pinned header libraries down in toolchains/libraries,
    where child_env names them, with --warn (the tool says a failure in one WARNING line and exits
    0), its own time limit, and none of the operator's KSCOPE_ names. A fetch that never ends is a
    WARNING line too, and a release from before the tool runs nothing."""
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("KSCOPE_LIBRARY_PINS", "/an/operators/pins.json")
    root, ran = tmp_path / "kg/current", []

    def run(cmd, **kw):
        ran.append((cmd, kw))
        if len(ran) == 2:
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        return subprocess.CompletedProcess(cmd, 0, stdout=(
            "WARNING libraries: the fetch failed, so no route\n" if len(ran) == 1
            else "libraries: every pinned library is in X\n" if len(ran) == 3 else ""))
    monkeypatch.setattr(kernelgod.subprocess, "run", run)
    kernelgod.fetch_libraries(root, 60.0)
    assert ran == []                          # no tool in this release
    tool = root / "repo/studio/kernelscope/src/lineinfo_split/libraries.py"
    tool.parent.mkdir(parents=True)
    tool.write_text("")
    for _ in range(4):
        kernelgod.fetch_libraries(root, 60.0)
    cmd, kw = ran[0]
    assert cmd == [str(root / "venv/bin/python"), "-s", "-P", str(tool), "fetch",
                   str(tmp_path / "kg/toolchains/libraries"), "--warn", "--limit", "60"]
    assert not any(k.startswith("KSCOPE_") for k in kw["env"]) and kw["timeout"] > 60
    assert kw["errors"] == "replace"          # a path that is not UTF-8 in the tool's line never raises here
    said = capsys.readouterr().out.splitlines()
    # the tool's own line when it said one; a fetch that was killed or said nothing is a WARNING too
    assert [line.startswith("cudaexplorer: WARNING libraries:") for line in said] == [True, True, False, True], said
    assert "no route" in said[0] and all("without saying whether it worked" in said[i] for i in (1, 3))


def test_a_start_fetches_the_current_releases_libraries_before_the_supervisor_exists(tmp_path, monkeypatch):
    """`cudaexplorer run` fetches for the release `current` names, with the start's short limit,
    before it makes the supervisor: the front door is not up until then, and the serve the
    supervisor starts must find the tree already there."""
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    order = []
    monkeypatch.setattr(kernelgod, "fetch_libraries", lambda root, limit: order.append(("fetch", root, limit)))

    class Stop(Exception):
        pass

    def supervisor(*a, **k):
        order.append(("supervisor",))
        raise Stop
    monkeypatch.setattr(kernelgod, "Supervisor", supervisor)
    for name, value in (("interrupted_rollback", lambda: None), ("settings", lambda: {}),
                        ("ports_for", lambda cfg: {}), ("check_ports", lambda ports, cfg: None),
                        ("sweep_old_persons_shm", lambda cfg: None), ("become_subreaper", lambda: None)):
        monkeypatch.setattr(kernelgod, name, value)
    monkeypatch.setattr(kernelgod.hotupdate, "identity", lambda root: {"problems": []})
    with pytest.raises(Stop):
        kernelgod.cmd_run(SimpleNamespace())
    assert order == [("fetch", tmp_path / "kg/current", kernelgod.LIBRARIES_START_S), ("supervisor",)]
    assert kernelgod.LIBRARIES_START_S <= kernelgod.RELOAD_ACK_S < kernelgod.LIBRARIES_UPDATE_S


def _system_ncu(path):
    path.parent.mkdir(parents=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)


def test_the_serve_and_kernelbox_get_the_systems_nsight_compute_for_the_releases_cuda(tmp_path, monkeypatch):
    """Every Profile once failed with "ncu not found in PATH",
    because KernelBox, which runs ncu, reads KBOX_NCU_BIN or PATH and never NCU. Both get the ncu of
    a system CUDA of the release's own version first, then the default install's, and an operator's
    own NCU or KBOX_NCU_BIN wins."""
    monkeypatch.setattr(kernelgod, "SYSTEM_CUDA", str(tmp_path / "cuda"))
    monkeypatch.delenv("NCU", raising=False)
    monkeypatch.delenv("KBOX_NCU_BIN", raising=False)
    rel = tmp_path / "rel"
    (rel / "lock").mkdir(parents=True)
    (rel / "lock/nvidia.txt").write_text("nvidia-cuda-crt==13.4.92 \\\n    --hash=sha256:00\n"
                                         "nvidia-cuda-nvcc==13.4.92 \\\n    --hash=sha256:11\n")
    gpu = {"cpu_only": False}

    def ncus():
        env = kernelgod.child_env(rel, gpu, ports={"kbox": 1})
        return env.get("NCU"), env.get("KBOX_NCU_BIN")

    assert ncus() == (None, None)
    default = _system_ncu(tmp_path / "cuda/bin/ncu")
    assert ncus() == (default, default)
    matching = _system_ncu(tmp_path / "cuda-13.4/bin/ncu")
    _system_ncu(tmp_path / "cuda-13.3/bin/ncu")
    assert kernelgod.release_cuda_version(rel) == "13.4"
    assert ncus() == (matching, matching)
    monkeypatch.setenv("NCU", "/opt/nsight/ncu")
    assert ncus() == ("/opt/nsight/ncu", "/opt/nsight/ncu")
    monkeypatch.setenv("KBOX_NCU_BIN", "/opt/other/ncu")
    assert ncus() == ("/opt/nsight/ncu", "/opt/other/ncu")
    monkeypatch.delenv("NCU")
    monkeypatch.delenv("KBOX_NCU_BIN")
    # a release whose lock names no nvcc pin falls back to the default install's
    (rel / "lock/nvidia.txt").write_text("nvidia-cuda-crt==13.4.92\n")
    assert ncus() == (default, default)


@pytest.mark.tree_scan
def test_the_native_sources_hold_every_file_the_make_steps_read(tmp_path):
    """The make steps compile from `git archive` of natives.py's SOURCE_PATHS alone. For each of
    its make steps, make -n must find every prerequisite in a copy of those paths, and every repo file
    the step's compiles read must be in the copy. The compiles are the ones make -n -B prints in the
    repo's own tree, and gcc -MM there resolves each header from the file that includes it, so a
    header reached only through another header counts too. A file outside the repo (cuda.h) does not."""
    import natives
    listed = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--", *natives.SOURCE_PATHS],
                            capture_output=True, check=True).stdout.decode().split("\0")
    for name in filter(None, listed):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        # a link stays a link, as in the archive (sass_engine's regen-rs names a directory outside these paths)
        shutil.copy2(REPO / name, tmp_path / name, follow_symlinks=False)
    steps = [(d.removeprefix("src/"), shlex.split(cmd.splitlines()[0])) for _n, d, cmd in natives.STEPS
             if d.startswith("src/") and cmd.startswith("make ")]
    assert len(steps) >= 2, steps                  # seedmix and the worker
    root, missing, refused = REPO.resolve(), set(), []
    for rel, argv in steps:
        targets = [a for a in argv[1:] if "=" not in a and not a.startswith("-")]
        made = subprocess.run(["make", "-n", *targets, "CC=gcc"], cwd=tmp_path / rel,
                              capture_output=True, text=True)
        if made.returncode:
            refused.append(made.stderr[-300:])
        plan = subprocess.run(["make", "-n", "-B", *targets, "CC=gcc"], cwd=REPO / rel,
                              capture_output=True, text=True, check=True).stdout
        for words in (shlex.split(ln) for ln in plan.splitlines() if ln.startswith("gcc ")):
            flags = [w for w in words if w.startswith(("-I", "-D"))]
            for src in (w for w in words if w.endswith(".c")):
                deps = subprocess.run(["gcc", "-MM", "-MG", *flags, src], cwd=REPO / rel,
                                      capture_output=True, text=True, check=True).stdout
                for dep in deps.replace("\\\n", " ").split()[1:]:
                    p = (REPO / rel / dep).resolve()
                    if p.is_file() and p.is_relative_to(root) and not (tmp_path / p.relative_to(root)).is_file():
                        missing.add(p.relative_to(root).as_posix())
    assert not refused and not missing, (sorted(missing), refused)


def test_an_older_store_is_never_moved_aside_on_an_ordinary_start(tmp_path, kghome, monkeypatch, capsys):
    import resource
    data = kghome / "data/kscope"
    (data / "data/store").mkdir(parents=True)
    (data / "data/store/old.db").write_bytes(b"old rows")
    (data / "work/k").mkdir(parents=True)
    (data / "work/k/k.cu").write_text("// mine")
    assert installer.old_store(data)
    capsys.readouterr()
    assert kernelgod.smoke_store(tmp_path / "s", False) == tmp_path / "s" / "store"
    assert not (tmp_path / "s" / "store").exists()
    assert capsys.readouterr().out == ("cudaexplorer: the store is in a storage layout this release does not "
                                       "read, so the smoke runs on an empty store\n")
    supervisor = object.__new__(kernelgod.Supervisor)
    supervisor.data = data
    supervisor.stopping = threading.Event()
    supervisor.stopping.set()
    monkeypatch.setattr(resource, "setrlimit", lambda *args: None)
    with pytest.raises(installer.Refused) as refused:
        supervisor.run(seed=False)
    assert str(refused.value) == ("cudaexplorer: this release refuses the saved storage layout, and the "
                                  "installer no longer switches a store between layouts, so nothing was "
                                  "started")
    assert (data / "data/store/old.db").read_bytes() == b"old rows"
    assert (data / "work/k/k.cu").read_text() == "// mine"
    assert not list(data.parent.glob("kscope.before-*"))
    # The current layout's stamp beside the old data/store is a mixed store, which is taken for
    # neither layout, so nothing is moved or started.
    (data / "data/format.json").write_text(json.dumps({"layout": installer.STORE_LAYOUT}))
    with pytest.raises(installer.Refused, match="mixed storage layouts"):
        installer.old_store(data)


def test_a_second_install_takes_its_blobs_from_the_first_ones_cache_checked(tmp_path):
    data = _layer({"repo/a.py": b"x = 1\n"})
    layout = _layout(tmp_path, {"tree": data})
    dg = "sha256:" + hashlib.sha256(data).hexdigest()
    first = installer.Bundle(str(layout), tmp_path / "beta/cache")
    first.blob(dg, len(data))
    (layout / "blobs/sha256" / dg[7:]).unlink()                  # the source is gone: only the cache has it
    second = installer.Bundle(str(layout), tmp_path / "second/cache", shared=tmp_path / "beta/cache")
    got = second.blob(dg, len(data))
    assert got.read_bytes() == data and second.from_shared == len(data) and second.downloaded == 0
    # a shared blob that is not what its name says is never taken
    third = installer.Bundle(str(layout), tmp_path / "third/cache", shared=tmp_path / "beta/cache")
    bad = tmp_path / "beta/cache/blobs" / dg[7:]
    bad.unlink()
    bad.write_bytes(b"not it")
    (layout / "blobs/sha256" / dg[7:]).write_bytes(data)
    assert third.blob(dg, len(data)).read_bytes() == data and third.from_shared == 0


def test_a_natives_directory_gives_the_newest_tarball_that_holds_the_commits_natives(tmp_path, native_repo):
    repo, shas = native_repo
    names = list(build_bundle.NATIVES)
    store = tmp_path / "natives"
    (store / "old").mkdir(parents=True)
    (store / "new").mkdir()
    good = _natives_tar(store / "old", names, commit=shas["built"], recipe_sha256=RECIPE)
    stale = _natives_tar(store / "new", names, commit=shas["built"], recipe_sha256="c" * 64)
    os.utime(good, (1, 1))                                   # the stale one is newer: it is passed over
    src = _export(repo, shas["docs"], tmp_path / "src-docs")
    assert build_bundle.pick_natives(store, shas["docs"], src, repo) == good
    # a commit that changed a native source has none here: refused at once, naming the build to run
    with pytest.raises(SystemExit, match=rf"no natives under .* hold {shas['native'][:10]}'s: run natives.py "
                                         rf"build --sha {shas['native'][:10]}"):
        build_bundle.pick_natives(store, shas["native"], _export(repo, shas["native"], tmp_path / "src-n"), repo)


def test_a_layer_blob_is_reused_while_its_input_holds_and_built_again_once_it_changes(tmp_path, monkeypatch):
    out, work, cache = tmp_path / "out", tmp_path / "work", build_bundle.BlobCache(tmp_path / "cache")
    work.mkdir()
    stage = tmp_path / "stage-sched"
    (stage / "sched").mkdir(parents=True)
    (stage / "sched/a.zst").write_bytes(b"floors")
    first = build_bundle.layer_blob("sched", stage, work, out, cache)
    assert first[3] == "compressed"
    again = build_bundle.layer_blob("sched", stage, work, out, cache)
    assert again[3] == "reused" and again[:3] == first[:3]
    (stage / "sched/a.zst").write_bytes(b"floorz")             # rewritten in place, same size
    changed = build_bundle.layer_blob("sched", stage, work, out, cache)
    assert changed[3] == "compressed" and changed[2] != first[2]
    # a cached blob that is not its digest any more is never served
    (cache.root / "blobs" / changed[0]).write_bytes(b"damaged")
    assert build_bundle.layer_blob("sched", stage, work, out, cache)[3] == "compressed"
    # bounded: the newest KEEP entries stay, and blobs no entry names go
    monkeypatch.setattr(build_bundle.BlobCache, "KEEP", 1)
    os.utime(cache.root / f"{first[2]}.json", (1, 1))
    cache.sweep()
    assert [p.name for p in cache.root.glob("*.json")] == [f"{changed[2]}.json"]
    assert [p.name for p in (cache.root / "blobs").iterdir()] == [changed[0]]


def test_the_tree_ships_its_schemas_in_a_layer_of_their_own(tmp_path, monkeypatch):
    src = tmp_path / "src"
    for rel in ("studio/a.py", "sass-isa/schemas/sm_90a/schema.json", "sass-isa/tools/b.py"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel)
    monkeypatch.setattr(build_bundle.bt, "studio_filter", lambda s: (lambda p: False))
    monkeypatch.setattr(build_bundle.bt, "gather", lambda s, ignore: [
        Path("studio/a.py"), Path("sass-isa/schemas/sm_90a/schema.json"), Path("sass-isa/tools/b.py")])
    tree, schemas = tmp_path / "tree", tmp_path / "schemas"
    assert build_bundle.stage_tree(src, tree, schemas) == 3
    assert sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()) == \
        ["repo/sass-isa/tools/b.py", "repo/studio/a.py"]
    assert [p.relative_to(schemas).as_posix() for p in schemas.rglob("*") if p.is_file()] == \
        ["repo/sass-isa/schemas/sm_90a/schema.json"]


def test_a_cache_entry_whose_blob_is_another_layers_is_not_used(tmp_path):
    cache = build_bundle.BlobCache(tmp_path / "cache")
    blobs = {}
    for name, body in (("a", b"VALUE = 1\n"), ("b", b"VALUE = 2\n")):
        stage = tmp_path / name
        stage.mkdir()
        (stage / "v.py").write_bytes(body)
        dg, size, raw = build_bundle.tar_gz(stage, tmp_path / f"{name}.tar.gz", build_bundle.LAYER_MTIME)
        cache.put(raw, tmp_path / f"{name}.tar.gz", dg, size)
        blobs[name] = (raw, dg, size)
    assert cache.get(blobs["b"][0])[1] == blobs["b"][1]
    # b's entry pointing at a's blob, whose own digest checks: refused, since its tar is not b's
    (tmp_path / "cache" / f"{blobs['b'][0]}.json").write_text(
        json.dumps({"digest": blobs["a"][1], "size": blobs["a"][2]}))
    assert cache.get(blobs["b"][0]) is None


def test_a_bundle_has_exactly_its_formats_layers(tmp_path):
    def info(fmt, names, **extra):
        rec = {"format": fmt, "commit": A, "arches": ["sm_90a"], **extra}
        layers = {"lock": _layer({"lock/BUNDLE.json": json.dumps(rec).encode()})}
        layers.update({n: _layer({f"{n}/x": b"1"}) for n in names})
        lay = _layout(tmp_path, layers, name=f"l-{fmt[-1]}-{'-'.join(names)}")
        b = installer.Bundle(str(lay), tmp_path / f"cache-{lay.name}")
        return installer.bundle_info(b, b.layers())
    assert info("kernelgod-bundle@1", ["tree", "bin", "sched"])["format"] == "kernelgod-bundle@1"
    assert info(installer.FORMAT, ["tree", "schemas", "bin", "sched", "stubs"])["format"] == installer.FORMAT
    # an @2 bundle without its schemas, or with a layer no format has, would lose files in silence
    with pytest.raises(SystemExit, match="has no schemas layer"):
        info(installer.FORMAT, ["tree", "bin", "sched"])
    with pytest.raises(installer.Refused, match="corpus layer and its list of members disagree"):
        info(installer.FORMAT, ["tree", "schemas", "bin", "sched", "corpus"])
    with pytest.raises(installer.Refused, match="corpus layer and its list of members disagree"):
        info(installer.FORMAT, ["tree", "schemas", "bin", "sched"], corpus_arches=["sm_90a"])
    with pytest.raises(SystemExit, match=r"layers this installer does not know \(extra\)"):
        info(installer.FORMAT, ["tree", "schemas", "bin", "sched", "extra"])
    with pytest.raises(SystemExit, match=r"does not know \(schemas\)"):
        info("kernelgod-bundle@1", ["tree", "schemas", "bin", "sched"])
    assert build_bundle.FORMAT == installer.FORMAT


def test_an_older_revs_bundle_is_written_in_the_format_its_own_installer_reads(tmp_path):
    assert build_bundle.bundle_format(REPO) == build_bundle.FORMAT
    old = tmp_path / "studio/cloud/selfhost"
    old.mkdir(parents=True)
    (old / "installer.py").write_text('FORMAT = "kernelgod-bundle@1"\n')
    assert build_bundle.bundle_format(tmp_path) == build_bundle.FORMAT_V1
    assert build_bundle.FORMAT_V1 in installer.FORMATS                       # the new installer reads both


def test_builds_sharing_a_blob_cache_never_break_each_others_put_get_or_sweep(tmp_path, monkeypatch):
    cache = build_bundle.BlobCache(tmp_path / "cache")
    stage = tmp_path / "s"
    stage.mkdir()
    (stage / "v.py").write_bytes(b"VALUE = 1\n")
    dg, size, raw = build_bundle.tar_gz(stage, tmp_path / "a.tar.gz", build_bundle.LAYER_MTIME)
    real = os.link
    raced = []

    def another_put_first(a, b, **kw):
        # a second build puts the same blob and its entry, whole, between this put's look for the
        # blob and its link, so this put's link finds the name taken
        monkeypatch.setattr(build_bundle.os, "link", real)
        t = threading.Thread(target=cache.put, args=(raw, tmp_path / "a.tar.gz", dg, size))
        t.start()
        t.join()
        try:
            real(a, b, **kw)
        except FileExistsError:
            raced.append(b)
            raise
    monkeypatch.setattr(build_bundle.os, "link", another_put_first)
    cache.put(raw, tmp_path / "a.tar.gz", dg, size)
    assert raced == [tmp_path / "cache/blobs" / dg]
    # the other build's link stays: a taken name is not copied over
    assert os.stat(raced[0]).st_ino == os.stat(tmp_path / "a.tar.gz").st_ino
    assert cache.get(raw)[1] == dg
    # another build's sweep takes the entry after this one checked it: a miss, not a crash
    checked = build_bundle.blob_digests
    def swept_meanwhile(blob):
        out = checked(blob)
        (tmp_path / "cache" / f"{raw}.json").unlink()
        return out
    monkeypatch.setattr(build_bundle, "blob_digests", swept_meanwhile)
    assert cache.get(raw) is None
    monkeypatch.setattr(build_bundle, "blob_digests", checked)
    # another build's sweep takes an entry between this sweep's listing and its look at it
    cache.put(raw, tmp_path / "a.tar.gz", dg, size)
    gone = tmp_path / "cache" / ("0" * 64 + ".json")
    gone.write_text("{}")
    real_stat = Path.stat

    def stat(self, *a, **k):
        if self == gone:
            raise FileNotFoundError(self)
        return real_stat(self, *a, **k)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Path, "stat", stat)
        cache.sweep()
    assert cache.get(raw)[1] == dg
    # a sweep spares a .part in progress, and takes one a crashed build left
    fresh, stale = tmp_path / "cache/blobs/x.1.2.part", tmp_path / "cache/blobs/y.1.2.part"
    fresh.write_bytes(b"in progress")
    stale.write_bytes(b"crashed")
    old = time.time() - build_bundle.PART_AGE_S - 60
    os.utime(stale, (old, old))
    cache.sweep()
    assert fresh.exists() and not stale.exists()


@pytest.mark.linux
def test_the_owners_command_deletes_exactly_the_reviewed_kernels_as_the_console(tmp_path, kghome,
                                                                                monkeypatch, capsys):
    """cudaexplorer delete-kernels goes through the door's console (owner only) to the supervisor,
    which asks the serve as the owner console (KSCOPE_OWNER_CONSOLE_ACTOR, a name with a random
    part no gateway user can take, signed with the door's key). The dry run prints a plan of names
    and fingerprints; --yes deletes only what a plan names, and a kernel changed since the owner's
    dry run, missing, or only partly removed is kept or said so, each delete a journal line as an
    owner action. No signed call goes out while the serve is down or its port is not this user's.
    --list prints the names a delete takes."""
    import re
    import frontdoor
    secrets_ = kernelgod.read_secrets()
    kernels = {"kgsmoke_a": "1" * 64, "kgatk_b": "2" * 64, "moved_c": "3" * 64, "stuck_d": "4" * 64}
    seen = []
    actor = []

    class Serve(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _answer(self, code, out):
            raw = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            assert self.path == "/api/subjects"
            self._answer(200, {"ok": True, "schema": "lineinfo-split/subjects@1", "projects": [],
                               "scratch": [{"file": "kgsmoke_a.json", "kernel": "a"},
                                           {"file": "b__kgsmoke_a.json", "kernel": "a"},
                                           {"file": "kgatk_b.json", "kernel": "b"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            h = self.headers
            want = hmac.new(secrets_["actor_key"].encode(),
                            f"{h['X-KScope-Actor-Ts']}\n{h['X-KScope-Actor']}".encode(), "sha256").hexdigest()
            assert self.path == "/api/artifact_delete" and h["X-KScope-Actor"] == actor[0]
            assert hmac.compare_digest(h["X-KScope-Actor-Sig"], want)
            seen.append(body)
            name = body["name"]
            if name not in kernels:
                code, out = 404, {"ok": False, "code": "unknown_artifact", "error": f"no kernel {name!r}"}
            elif body.get("dry_run"):
                code, out = 200, {"ok": True, "stage": "plan", "would_delete": {"fingerprint": kernels[name]}}
            elif body.get("expect_fingerprint") != kernels[name]:
                code, out = 409, {"ok": False, "code": "artifact_changed", "error": "changed"}
            else:
                del kernels[name]
                code, out = 200, {"ok": True, "stage": "done"}
                if name == "stuck_d":
                    out["failed"] = ["work/stuck_d/: not fully removed"]
            self._answer(code, out)
    serve = ThreadingHTTPServer(("127.0.0.1", 0), Serve)
    threading.Thread(target=serve.serve_forever, daemon=True).start()
    ports = {"door": 0, "serve": serve.server_address[1], "viewer": 3, "kbox": 4}
    sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                               {"cpu_only": True, "page_only": True})
    actor.append(sup.console_actor)
    serve_env = next(c for c in sup.children if c.name == "serve").env
    assert re.fullmatch(r"owner-console-[0-9a-f]{16}", serve_env["KSCOPE_OWNER_CONSOLE_ACTOR"])
    assert serve_env["KSCOPE_OWNER_CONSOLE_ACTOR"] == sup.console_actor
    assert kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports,
                                {"cpu_only": True}).console_actor != sup.console_actor
    monkeypatch.setattr(frontdoor, "KSCOPE", ("127.0.0.1", serve.server_address[1]))
    door = frontdoor.make_server("127.0.0.1", 0, frontdoor.Tokens(json.dumps(
        {"owner": secrets_["owner"], "agents": secrets_["agents"]})), secrets_["actor_key"].encode(),
        sup.hooks(), guest_codes=True)
    frontdoor.serve_in_thread(door)
    (tmp_path / ".config/cudaexplorer/install.json").write_text(json.dumps({"port": door.server_address[1]}))
    names = ["kgsmoke_a", "kgatk_b", "moved_c", "stuck_d", "never_was"]
    plan = tmp_path / "plan.txt"
    try:
        # the serve down, or its port another user's: no signed request leaves
        assert sup.delete_kernels({"names": ["kgsmoke_a"], "dry_run": True})["results"][0]["code"] == \
            "serve_not_ready"
        sup.serve_up.set()
        ours = kernelgod.port_is_ours
        monkeypatch.setattr(kernelgod, "port_is_ours", lambda port: False)
        assert sup.delete_kernels({"names": ["kgsmoke_a"], "dry_run": True})["results"][0]["code"] == \
            "serve_not_ready"
        monkeypatch.setattr(kernelgod, "port_is_ours", ours)
        assert not seen
        capsys.readouterr()                                       # the supervisors' own start lines
        assert kernelgod.main(["delete-kernels", "--list", "kgsmoke_"]) == 0
        assert capsys.readouterr().out.split() == ["kgsmoke_a"]
        assert kernelgod.main(["delete-kernels", "--list", "b__"]) == 0
        assert capsys.readouterr().out.split() == ["b__kgsmoke_a"]
        assert kernelgod.main(["delete-kernels", *names]) == 1        # a dry run, one kept
        cap = capsys.readouterr()
        assert cap.out.splitlines() == [f"{n} {kernels[n]}" for n in names[:4]]
        assert "kept          never_was  (unknown_artifact" in cap.err and "owner action" not in cap.err
        assert len(kernels) == 4 and all(b.get("dry_run") for b in seen)
        plan.write_text("# approved\n" + cap.out)
        # after the owner's review, a tester rebuilds one kernel and makes another again
        kernels["moved_c"] = "5" * 64
        assert kernelgod.main(["delete-kernels", "--yes", "kgsmoke_a"]) == 2     # no plan, no delete
        assert "--yes deletes only what a dry run's plan names" in capsys.readouterr().err
        assert kernelgod.main(["delete-kernels", "--yes", "--from", str(plan)]) == 1
        out = capsys.readouterr().out
        assert set(kernels) == {"moved_c"}                        # changed since its dry run: kept
        assert "deleted       kgsmoke_a" in out and "kept          moved_c  (artifact_changed" in out
        assert "partly gone   stuck_d  (partly_deleted: the kernel is gone, but 1 of its files" in out
        assert "cudaexplorer: owner action: deleted kernel kgsmoke_a" in out
        assert "cudaexplorer: owner action: kernel moved_c not deleted (artifact_changed)" in out
        assert "cudaexplorer: owner action: deleted kernel stuck_d, but 1 of its files stay" in out
        assert "owner action: delete-kernels deleted 2 of 4 named kernels" in out
        with pytest.raises(ValueError, match="confirm"):          # no confirm, no delete
            sup.delete_kernels({"names": ["moved_c"], "fingerprints": {"moved_c": "5" * 64}})
        with pytest.raises(ValueError, match="fingerprint"):      # no fingerprint, no delete
            sup.delete_kernels({"names": ["moved_c"], "confirm": kernelgod.DELETE_CONFIRM})
        assert "moved_c" in kernels
    finally:
        for srv in (door, serve):
            srv.shutdown()
            srv.server_close()


@pytest.mark.parametrize("damage", ["io", "json"])
def test_installer_does_not_retire_an_unreadable_layout_stamp(tmp_path, monkeypatch, damage):
    store = tmp_path / "kscope"
    stamp = store / "data/format.json"
    stamp.parent.mkdir(parents=True)
    stamp.write_text('{"layout":"kscope-items@1"}')
    if damage == "json":
        stamp.write_text("{")
    else:
        real = Path.read_text
        calls = []
        def read(path, *a, **kw):
            if path == stamp:
                calls.append(1)
                raise OSError(5, "temporary I/O")
            return real(path, *a, **kw)
        monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(installer.Refused):
        installer.old_store(store)
    if damage == "io":
        assert len(calls) == 3
    assert stamp.exists() and not list(tmp_path.glob("kscope.before-*"))


def _two_layouts(kghome, monkeypatch):
    """Release a (the old graph layout) and release b (the item store's layout), with b current
    over a store of its own and a previous, and a studio that stops and starts at once
    -> (a, b, store)."""
    a, b = f"{A}-cpu", f"{B}-cpu"
    _releases(kghome, a, b, smoked=(a, b))
    module = kghome / "releases" / b / "repo/studio/kernelscope/src/lineinfo_split/items/__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text(f'LAYOUT = "{installer.STORE_LAYOUT}"\n')
    installer.relink(kghome / "current", f"releases/{b}")
    installer.relink(kghome / "previous", f"releases/{a}")
    store = kghome / "data/kscope"
    (store / "data").mkdir(parents=True)
    (store / "data/format.json").write_text(json.dumps({"layout": installer.STORE_LAYOUT}))
    (store / "work/k").mkdir(parents=True)
    (store / "work/k/source.cu").write_bytes(b"b's work")
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda a: 0)
    monkeypatch.setattr(kernelgod, "cmd_start", lambda a: 0)
    monkeypatch.setattr(kernelgod, "start_restored", lambda a: 0)
    return a, b, store


@pytest.mark.linux
def test_a_pair_older_code_left_without_a_receipt_is_kept_and_preserved_whole_with_one(kghome, monkeypatch):
    """Older code of this branch could leave a layout pair with no receipt, and nothing then says
    whose work it holds. No snapshot, prune or publication removes it, and keeping it under a
    .before- name, which a rollback after a reinstall does, gives it a receipt rather than stopping
    half-way. A hidden stage with no receipt is still swept."""
    a, b = f"{A}-cpu", f"{B}-cpu"
    snap = kghome / "snapshots" / b
    (snap / "kscope/work").mkdir(parents=True)
    (snap / "kscope/work/only-copy.cu").write_bytes(b"work with no receipt")
    (kghome / "snapshots" / f".{a}.part/kscope").mkdir(parents=True)
    (kghome / "data/kscope/work").mkdir(parents=True)
    (kghome / "data/kscope/work/now.cu").write_bytes(b"the live store")
    installer.snapshot_store(kghome, a)
    assert not (kghome / "snapshots" / f".{a}.part").exists()
    assert (snap / "kscope/work/only-copy.cu").read_bytes() == b"work with no receipt"
    with monkeypatch.context() as m:
        m.setattr(installer, "STORE_COPY_MAX", 1)         # a store too big to copy prunes all it may
        installer.snapshot_store(kghome, a)
    assert (snap / "kscope/work/only-copy.cu").read_bytes() == b"work with no receipt"
    stage = kghome / "stage"
    (stage / "work").mkdir(parents=True)
    installer.publish_snapshot(kghome, b, stage, {"release": b, "layout_switch": True})
    kept, = (kghome / "snapshots").glob(b + ".before-*")
    assert json.loads((kept / "SNAPSHOT.json").read_text())["preserved"] is True
    assert (kept / "kscope/work/only-copy.cu").read_bytes() == b"work with no receipt"
    installer.prune_snapshots(kghome)
    assert (kept / "kscope/work/only-copy.cu").read_bytes() == b"work with no receipt"


def test_every_kept_pair_survives_pruning_and_status_lists_it_with_its_size(kghome, monkeypatch):
    """Each publication of b's pair over an older one (an older release's rollback across a layout
    change, finished here) keeps the older pair of b, which may hold the only copy of the work made
    under b then. No prune removes them, so the owner sees them, and their sizes, in
    `cudaexplorer status`."""
    b = f"{B}-cpu"
    for n in range(3):
        stage = kghome / f"stage{n}"
        (stage / "work/k").mkdir(parents=True)
        (stage / "work/k/source.cu").write_bytes(f"b's work, generation {n}".encode())
        installer.publish_snapshot(kghome, b, stage, {"release": b, "layout_switch": True})
    installer.prune_snapshots(kghome)
    kept = sorted((kghome / "snapshots").glob(b + ".before-*"))
    assert sorted((k / "kscope/work/k/source.cu").read_bytes() for k in kept) == [
        b"b's work, generation 0", b"b's work, generation 1"]
    listed = {row["name"]: row["bytes"] for row in installer.kept_snapshots(kghome)}
    assert set(listed) == {b, *(k.name for k in kept)}
    assert listed[b] == installer.tree_bytes(kghome / "snapshots" / b / "kscope") > 0


def _publish_b(kghome, generation: int) -> str:
    """Publish b's layout pair holding 12 bytes of work. Over an earlier one, preserve_snapshot
    keeps the earlier pair as b.before-<16 hex digits>."""
    b = f"{B}-cpu"
    stage = kghome / f"stage{generation}"
    (stage / "work").mkdir(parents=True)
    (stage / "work/source.cu").write_bytes(f"generation {generation}".encode())
    installer.publish_snapshot(kghome, b, stage, {"release": b, "layout_switch": True})
    return b


def _older_pair_of_b(kghome) -> "tuple[str, Path]":
    """b's pair under its own name (generation 1) and the older one it replaced (generation 0)."""
    _publish_b(kghome, 0)
    b = _publish_b(kghome, 1)
    kept, = (kghome / "snapshots").glob(b + ".before-*")
    return b, kept


_SNAPSHOTS_UNKNOWN = "is not a pair kept in {root}, so nothing was removed; `cudaexplorer snapshots` lists them"
_SNAPSHOTS_RELEASE = ("was not removed, because a rollback or a layout switch may put back the pair under a "
                      "release's own name; only an older pair kept as <release>.before-<hex> can be removed")
_SNAPSHOTS_OTHER_FORM = ("was not removed, because only the bare name of an older pair the installer "
                         "kept as <release>.before-<16 hex digits> can be removed")
_SNAPSHOTS_STOPPED_START = "cudaexplorer: the removal of {name} stopped ("
_SNAPSHOTS_STOPPED_END = ("); run the same command again to remove what is left, if `cudaexplorer snapshots` "
                          "still lists it\n")
_SNAPSHOTS_FOOTER = ("{n} kept in {root}. Nothing removes a pair named <release>.before-<hex> for you, because it "
                     "may hold the only copy of work made under that release; remove one with: "
                     "cudaexplorer snapshots --remove NAME")


class _RemovalStopped(OSError):
    """An interrupt inside rmtree, rendered the same whatever filename CPython's rmtree sets on it."""

    def __str__(self):
        return "interrupted"


def test_snapshots_lists_every_kept_pair_and_names_the_remove_command_only_when_one_can_go(kghome, capsys):
    """The footer names --remove only when a listed pair passes every check the removal makes, so a
    pair of the right name reached through a link does not count."""
    root = kghome / "snapshots"
    assert kernelgod.main(["snapshots"]) == 0
    assert capsys.readouterr().out == f"no data/work pair is kept in {root}\n"
    b = _publish_b(kghome, 0)
    assert kernelgod.main(["snapshots"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{b}  12 bytes (0.0 MB)", f"1 kept in {root}"]
    linked = f"{b}.before-{'1' * 16}"
    (kghome / "outside/kscope").mkdir(parents=True)
    (root / linked).symlink_to(kghome / "outside")
    assert kernelgod.main(["snapshots"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{b}  12 bytes (0.0 MB)", f"{linked}  0 bytes (0.0 MB)", f"2 kept in {root}"]
    _publish_b(kghome, 1)
    kept, = (p for p in root.glob(b + ".before-*") if p.name != linked)
    assert kernelgod.main(["snapshots"]) == 0
    assert capsys.readouterr().out.splitlines() == sorted([
        f"{b}  12 bytes (0.0 MB)", f"{linked}  0 bytes (0.0 MB)", f"{kept.name}  12 bytes (0.0 MB)"]) + [
        _SNAPSHOTS_FOOTER.format(n=3, root=root)]


def test_the_help_names_the_snapshots_command_and_its_remove_flag(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")      # argparse wraps at COLUMNS - 2 and would break "before-<hex>"
    with pytest.raises(SystemExit):
        kernelgod.main(["--help"])
    top = capsys.readouterr().out
    indent = " " * 34
    assert (f"    cudaexplorer snapshots [--remove NAME]\n"
            f"{indent}the store's data/work pairs kept under KG_HOME/snapshots, with\n"
            f"{indent}their sizes, and with --remove one older pair\n"
            f"{indent}(<release>.before-<hex>) removed\n") in top
    assert "snapshots the data/work pairs kept under KG_HOME/snapshots, with their sizes" in " ".join(top.split())
    with pytest.raises(SystemExit):
        kernelgod.main(["snapshots", "--help"])
    flag = " ".join(capsys.readouterr().out.split())
    assert "--remove NAME remove this older pair, kept as <release>.before-<hex>" in flag


def test_snapshots_remove_takes_only_the_older_pair_named_and_says_what_its_files_add_up_to(kghome, capsys):
    """It refuses by name a pair it does not keep, a release's own name (the pair a rollback or a
    layout switch puts back), a name of another form (a kept pair's name spelt as a path among
    them) and a pair reached through a link, and each refusal leaves every pair and its receipt as
    they were."""
    root = kghome / "snapshots"
    b, kept = _older_pair_of_b(kghome)
    linked, inner = f"{b}.before-{'1' * 16}", f"{b}.before-{'2' * 16}"
    (root / linked).symlink_to(kept)
    (root / inner).mkdir()
    (root / inner / "kscope").symlink_to(kept / "kscope")
    (root / inner / "SNAPSHOT.json").write_text('{"preserved": true}\n')
    (root / "old.before-move/kscope").mkdir(parents=True)
    (root / "old.before-move/SNAPSHOT.json").write_text('{"preserved": true}\n')
    refusals = {
        f"{b}.before-0123456789abcdef": f"{b}.before-0123456789abcdef {_SNAPSHOTS_UNKNOWN.format(root=root)}",
        b: f"{b} {_SNAPSHOTS_RELEASE}",
        f"{B}-gpu": f"{B}-gpu {_SNAPSHOTS_RELEASE}",                # no pair is kept under it
        "old.before-move": f"old.before-move {_SNAPSHOTS_OTHER_FORM}",
        "../kg": f"../kg {_SNAPSHOTS_OTHER_FORM}",
        f"{kept.name}/": f"{kept.name}/ {_SNAPSHOTS_OTHER_FORM}",
        f"./{kept.name}": f"./{kept.name} {_SNAPSHOTS_OTHER_FORM}",
        str(kept): f"{kept} {_SNAPSHOTS_OTHER_FORM}",
        linked: f"the pair of {linked} in {root} is reached through a link, so nothing was removed",
        inner: f"the pair of {inner} in {root} is reached through a link, so nothing was removed",
    }
    for name, why in refusals.items():
        assert kernelgod.main(["snapshots", "--remove", name]) == 1
        assert capsys.readouterr() == ("", f"cudaexplorer: {why}\n")
    for pair in (kept, root / b, root / inner, root / "old.before-move"):
        assert (pair / "SNAPSHOT.json").is_file()
    assert (kept / "kscope/work/source.cu").read_bytes() == b"generation 0"
    assert kernelgod.main(["snapshots", "--remove", kept.name]) == 0
    assert capsys.readouterr().out == (
        f"removed {kept.name} from {root}; the sizes of its files add up to 12 bytes (0.0 MB)\n")
    assert not kept.exists() and not kept.is_symlink()
    assert (root / b / "kscope/work/source.cu").read_bytes() == b"generation 1"
    names = [row["name"] for row in installer.kept_snapshots(kghome)]
    assert names == [b, "old.before-move"]                       # the two links now lead nowhere


def test_snapshots_remove_under_a_linked_snapshots_directory_removes_nothing_and_says_why(kghome, capsys):
    """When KG_HOME/snapshots is a link, the listing still shows its pairs but names no --remove, a
    release's own name is refused because a rollback may put its pair back, and an older pair is
    refused with the advice to remove it by hand."""
    root, elsewhere = kghome / "snapshots", kghome / "elsewhere"
    b = f"{B}-cpu"
    name = f"{b}.before-{'3' * 16}"
    for kept in (b, name):
        (elsewhere / kept / "kscope").mkdir(parents=True)
        (elsewhere / kept / "SNAPSHOT.json").write_text('{"preserved": true}\n')
    root.symlink_to(elsewhere)
    assert kernelgod.main(["snapshots"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{b}  0 bytes (0.0 MB)", f"{name}  0 bytes (0.0 MB)", f"2 kept in {root}"]
    assert kernelgod.main(["snapshots", "--remove", b]) == 1
    assert capsys.readouterr() == ("", f"cudaexplorer: {b} {_SNAPSHOTS_RELEASE}\n")
    assert kernelgod.main(["snapshots", "--remove", name]) == 1
    why = f"{root} is a link, so nothing was removed; remove a pair under it by hand"
    assert capsys.readouterr() == ("", f"cudaexplorer: {why}\n")
    for kept in (b, name):
        assert (elsewhere / kept / "SNAPSHOT.json").is_file() and (elsewhere / kept / "kscope").is_dir()


@pytest.mark.parametrize("swapped", ["pair", "snapshots"])
def test_a_folder_swapped_for_a_link_after_the_checks_stops_the_removal_and_nothing_is_deleted_through_it(
        kghome, capsys, monkeypatch, swapped):
    """A folder that becomes a link after the checks and before the removal opens it (here while
    the removal counts the pair's bytes) stops the removal, and both the files the link leads to
    and the folder moved aside survive."""
    root = kghome / "snapshots"
    b, kept = _older_pair_of_b(kghome)
    folder = kept if swapped == "pair" else root
    outside = kghome / "outside"
    pair = outside if swapped == "pair" else outside / kept.name
    (pair / "kscope/work").mkdir(parents=True)
    (pair / "kscope/work/other.cu").write_bytes(b"someone else's work")
    (pair / "SNAPSHOT.json").write_text('{"preserved": true}\n')

    def swap_then_count(path):
        os.replace(folder, kghome / "aside")
        folder.symlink_to(outside)
        return 0
    monkeypatch.setattr(installer, "tree_bytes", swap_then_count)
    assert kernelgod.main(["snapshots", "--remove", kept.name]) == 1
    err = capsys.readouterr().err
    assert err.startswith(_SNAPSHOTS_STOPPED_START.format(name=kept.name)) and err.endswith(_SNAPSHOTS_STOPPED_END)
    assert (pair / "SNAPSHOT.json").is_file()
    assert (pair / "kscope/work/other.cu").read_bytes() == b"someone else's work"
    aside_pair = kghome / "aside" if swapped == "pair" else kghome / "aside" / kept.name
    assert (aside_pair / "SNAPSHOT.json").is_file()
    assert (aside_pair / "kscope/work/source.cu").read_bytes() == b"generation 0"


@pytest.mark.parametrize("moment", ["between the two opens", "after the receipt went"])
def test_snapshots_swapped_for_a_link_after_the_removal_opened_it_goes_on_in_the_folder_it_opened(
        kghome, capsys, monkeypatch, moment):
    """Once the removal has opened KG_HOME/snapshots, swapping snapshots/ for a link (right after
    that open, before the pair's, or as the receipt's removal is synced) does not redirect it. The
    pair goes from the folder it opened, now moved aside, and the same-named pair where the link
    leads survives."""
    root = kghome / "snapshots"
    b, kept = _older_pair_of_b(kghome)
    outside, aside = kghome / "outside", kghome / "aside"
    (outside / kept.name / "kscope/work").mkdir(parents=True)
    (outside / kept.name / "kscope/work/other.cu").write_bytes(b"someone else's work")
    (outside / kept.name / "SNAPSHOT.json").write_text('{"preserved": true}\n')
    real_open, real_fsync = os.open, os.fsync

    def swap():
        os.replace(root, aside)
        root.symlink_to(outside)

    def open_then_swap(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if os.fspath(path) == os.fspath(root) and not aside.exists():
            swap()
        return fd

    def swap_then_sync(fd):
        if not aside.exists() and not (kept / "SNAPSHOT.json").exists():       # the receipt went
            swap()
        return real_fsync(fd)
    if moment == "between the two opens":
        monkeypatch.setattr(os, "open", open_then_swap)
    else:
        monkeypatch.setattr(os, "fsync", swap_then_sync)
    assert kernelgod.main(["snapshots", "--remove", kept.name]) == 0
    assert capsys.readouterr().out == (
        f"removed {kept.name} from {root}; the sizes of its files add up to 12 bytes (0.0 MB)\n")
    assert not (aside / kept.name).exists()
    assert (aside / b / "kscope/work/source.cu").read_bytes() == b"generation 1"
    assert (outside / kept.name / "SNAPSHOT.json").is_file()
    assert (outside / kept.name / "kscope/work/other.cu").read_bytes() == b"someone else's work"


@pytest.mark.parametrize("replacement", ["folder", "link"])
def test_a_pair_replaced_after_its_receipt_went_is_refused_and_the_replacement_is_left_whole(
        kghome, capsys, monkeypatch, replacement):
    """A pair moved aside and replaced by another folder or by a link after its receipt went (here
    as the receipt's removal is synced) is emptied through its own descriptor, and the removal then
    stops with the reason. The replacement keeps its receipt and work."""
    root = kghome / "snapshots"
    _, kept = _older_pair_of_b(kghome)
    aside, other = kghome / "aside", kghome / "other"
    (other / "kscope/work").mkdir(parents=True)
    (other / "kscope/work/other.cu").write_bytes(b"someone else's work")
    (other / "SNAPSHOT.json").write_text('{"preserved": true}\n')
    real_fsync = os.fsync

    def replace_then_sync(fd):
        if not aside.exists() and not (kept / "SNAPSHOT.json").exists():       # the receipt went
            os.replace(kept, aside)
            if replacement == "folder":
                os.replace(other, kept)
            else:
                kept.symlink_to(other)
        return real_fsync(fd)
    monkeypatch.setattr(os, "fsync", replace_then_sync)
    assert kernelgod.main(["snapshots", "--remove", kept.name]) == 1
    why = (f"the files that the pair first opened as {kept.name} in {root} held when the removal listed "
           "them were removed, but what now sits under that name is not an empty folder, so it was left as "
           "it was")
    assert capsys.readouterr() == ("", f"cudaexplorer: {why}\n")
    assert (kept / "SNAPSHOT.json").is_file()
    assert (kept / "kscope/work/other.cu").read_bytes() == b"someone else's work"
    assert aside.is_dir() and not any(aside.iterdir())


def test_an_interrupted_snapshots_remove_is_finished_by_the_same_command_or_swept_by_a_prune(
        kghome, capsys, monkeypatch):
    """The receipt goes first, so a removal stopped inside the pair leaves it listed under its name
    with no receipt and kept by every prune until the same command finishes it, and one stopped
    after the pair went leaves a directory with neither, which the next prune sweeps."""
    root = kghome / "snapshots"
    b, kept = _older_pair_of_b(kghome)
    real_unlink, real_rmdir = os.unlink, os.rmdir

    def unlink_stops_at_the_work(name, *args, **kwargs):
        if os.fspath(name).endswith("source.cu"):
            raise _RemovalStopped()
        return real_unlink(name, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(os, "unlink", unlink_stops_at_the_work)
        assert kernelgod.main(["snapshots", "--remove", kept.name]) == 1
    stopped = _SNAPSHOTS_STOPPED_START + "_RemovalStopped: interrupted" + _SNAPSHOTS_STOPPED_END
    assert capsys.readouterr().err == stopped.format(name=kept.name)
    assert not (kept / "SNAPSHOT.json").exists()
    assert (kept / "kscope/work/source.cu").read_bytes() == b"generation 0"
    installer.prune_snapshots(kghome)
    assert kept.name in {row["name"] for row in installer.kept_snapshots(kghome)}
    assert kernelgod.main(["snapshots", "--remove", kept.name]) == 0 and not kept.exists()
    _publish_b(kghome, 2)
    second, = root.glob(b + ".before-*")

    def rmdir_stops_at_the_pair(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == second.name:          # the pair's own directory, last
            raise _RemovalStopped()
        return real_rmdir(path, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(os, "rmdir", rmdir_stops_at_the_pair)
        assert kernelgod.main(["snapshots", "--remove", second.name]) == 1
    assert capsys.readouterr().err == stopped.format(name=second.name)
    assert second.is_dir() and not any(second.iterdir())
    assert second.name not in {row["name"] for row in installer.kept_snapshots(kghome)}
    installer.prune_snapshots(kghome)
    assert not second.exists() and (root / b / "kscope/work/source.cu").read_bytes() == b"generation 2"


@pytest.mark.parametrize("snapshot", [True, False])
def test_a_rollback_to_another_storage_layout_refuses_by_name(kghome, monkeypatch, capsys, snapshot):
    """The installer no longer switches layouts, so a rollback to a kscope-graph release
    refuses, whether or not that release's pair is kept, and changes nothing."""
    a, b, store = _two_layouts(kghome, monkeypatch)
    if snapshot:
        (kghome / "snapshots" / a / "kscope/data/store").mkdir(parents=True)
        (kghome / "snapshots" / a / "kscope/data/store/graph.sqlite").write_bytes(b"the old graph")
    started = []
    monkeypatch.setattr(kernelgod, "start_restored", lambda a: started.append(1) or 0)
    capsys.readouterr()
    assert kernelgod.cmd_rollback(SimpleNamespace(yes=True, keep_store=False)) == 1
    assert capsys.readouterr().out == (
        f"cudaexplorer: the previous release {a[:10]} reads the kscope-graph storage layout and the current "
        f"one reads {installer.STORE_LAYOUT}, and this install no longer switches storage layouts, so "
        "nothing was changed\n")
    assert not started and _link(kghome / "current") == b and _link(kghome / "previous") == a
    assert (store / "work/k/source.cu").read_bytes() == b"b's work"
    assert (kghome / "snapshots" / a).exists() == snapshot and not kernelgod.rollback_journal().exists()


@pytest.mark.parametrize("journal", ["rollback", "rollback without its fields"])
def test_an_install_refuses_while_a_journal_is_open(kghome, journal):
    """installer.main runs this before it builds and again after the stop (test_carryover_start.py)."""
    run = kghome / "run"
    run.mkdir(parents=True)
    if journal == "rollback":                # as cmd_rollback writes it
        (run / "rollback.json").write_text(json.dumps(
            {"from": f"{B}-cpu", "to": f"{A}-cpu", "restore": True, "snap": "s", "aside": "x",
             "install_json": None}))
        expected = (f"cudaexplorer: {run / 'rollback.json'} is the journal of a rollback that may not have "
                    "finished, so nothing was switched. Run `cudaexplorer start`, which removes it once the "
                    "rollback is done and otherwise says what to do, then run this one")
    else:                                    # rollback_done would raise on it
        (run / "rollback.json").write_text("{}")
        expected = (f"cudaexplorer: {run / 'rollback.json'} is the journal of a rollback that cannot be read, "
                    "so nothing was switched. Look at it and move it aside by hand, then run this one")
    with pytest.raises(installer.Refused) as refused:
        installer.check_no_open_journal(kghome)
    assert str(refused.value) == expected


def test_an_ordinary_upgrade_keeps_the_archived_cutover_pair(tmp_path, monkeypatch):
    kg = tmp_path / "kg"
    protected = kg / f"snapshots/{A}-cpu"
    (protected / "kscope/data/store").mkdir(parents=True)
    (protected / "kscope/data/store/old.db").write_bytes(b"private old history")
    (protected / "SNAPSHOT.json").write_text('{"layout_switch":true}')
    (kg / "data/kscope/data").mkdir(parents=True)
    (kg / "data/kscope/data/current.json").write_bytes(b"new history")
    monkeypatch.setattr(installer, "STORE_COPY_MAX", 1)
    installer.snapshot_store(kg, f"{B}-cpu")
    assert (protected / "kscope/data/store/old.db").read_bytes() == b"private old history"


def _gpu_box(box, monkeypatch):
    monkeypatch.setattr(installer, 'check_box', lambda *a: {
        'glibc': '2.39', 'disk_free_gb': 100.0, 'gpu': 'stand-in', 'sm': 'sm_90', 'driver': '600'})
    monkeypatch.setattr(installer, 'setup_profiler_locks', lambda: None)
    run = subprocess.run
    monkeypatch.setattr(installer.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, 'GPU-12345678-1234-1234-1234-123456789abc\n') if cmd[0] == 'nvidia-smi' else run(cmd, **kw))


def _person(box) -> "dict | None":
    """The persons' token entry, from its own file; the tokens file older releases read never holds it."""
    assert installer.PERSON_TOKEN not in json.loads((box.cfg / installer.KBOX_TOKENS).read_text())['agents']
    pfile = box.cfg / installer.PERSON_TOKENS
    return json.loads(pfile.read_text())['agents'][installer.PERSON_TOKEN] if pfile.exists() else None


@pytest.mark.parametrize("flag", ["--personal-kbox-url", "--personal-kbox-token-file"])
def test_the_removed_guests_kernelbox_flags_refuse_by_name(flag, box, tmp_path, capsys):
    """They named an ephemeral KernelBox. Ignoring them would give guests some other GPU boundary than
    the one the owner asked for, so nothing installs."""
    with pytest.raises(SystemExit) as exc:
        installer.main(['--bundle', str(tmp_path), flag, 'http://127.0.0.1:8931/mcp'])
    assert exc.value.code not in (0, None) and flag in capsys.readouterr().err
    assert not box.kg.exists() and not box.calls


def test_an_installer_run_with_the_removed_switch_refuses_before_anything_lands(tmp_path, box, monkeypatch):
    _gpu_box(box, monkeypatch)
    monkeypatch.setenv("KG_EPHEMERAL", "1")
    tail = ['--port', str(box.port()), '--uv', str(box.uv), '--python', sys.executable]
    with pytest.raises(installer.Refused, match="KG_EPHEMERAL"):
        installer.main(tail + ['--bundle', str(_bundle(tmp_path, A, gpu=True))])
    assert not box.calls and not (box.kg / "releases").exists()


PORTS_FOR_ENV = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}


def test_the_supervisor_refuses_the_removed_switch_before_any_child_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("KG_EPHEMERAL", "1")
    with pytest.raises(SystemExit) as exc:
        kernelgod.child_env(tmp_path / "current", {"cpu_only": True}, ports=PORTS_FOR_ENV)
    assert exc.value.code == kernelgod.EX_CONFIG and "KG_EPHEMERAL" in capsys.readouterr().err


def test_a_leftover_data_ttl_reaches_no_child_of_the_supervisor(tmp_path, monkeypatch):
    """KG_DATA_TTL_S belonged to the removed mode. A unit that still sets it starts as any other."""
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("KG_DATA_TTL_S", "not a number")
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    env = kernelgod.child_env(tmp_path / "current", {"cpu_only": True}, ports=PORTS_FOR_ENV)
    assert "KG_EPHEMERAL" not in env


@pytest.mark.linux
def test_a_replaced_or_removed_guests_kernelbox_smokes_as_what_the_rerun_installs(tmp_path, box, monkeypatch, capsys):
    """The smoke runs the guests' KernelBox this run installs, not the old install.json's, so a
    rerun can repair a token file that went missing (cudaexplorer smoke --personal-kbox)."""
    _gpu_box(box, monkeypatch)
    settings = box.cfg / 'install.json'
    tail = ['--port', str(box.port()), '--uv', str(box.uv), '--python', sys.executable]
    bundles = {x: str(_bundle(tmp_path, x, gpu=True)) for x in (A, B, C)}
    # by default the guests use the install's own KernelBox, with the persons' token in its tokens file
    assert installer.main(tail + ['--bundle', bundles[A]]) == 0
    s = json.loads(settings.read_text())
    assert box.smoked_guests_kbox == {'personal_kbox': 'shared'} and s['personal_kbox'] == 'shared'
    assert 'personal_kbox_port' not in s and not (box.cfg / installer.PERSONAL_KBOX_TOKENS).exists()
    minted = _person(box)
    assert minted['tier'] == 'person' and installer.guests_gpu(s).startswith("guests' GPU work goes to the install's own")
    # an older install's record of another KernelBox moves to the install's own, and its keys go
    s['personal_kbox_url'], s['personal_kbox_token_file'] = 'http://127.0.0.1:8931/mcp', '/gone.json'
    del s['personal_kbox']
    settings.write_text(json.dumps(s))
    capsys.readouterr()
    assert installer.main(tail + ['--bundle', bundles[B]]) == 0
    assert "moved from the KernelBox personal_kbox_url named to the install's own" in capsys.readouterr().out
    assert box.smoked_guests_kbox == {'personal_kbox': 'shared'}
    s = json.loads(settings.read_text())
    assert s['personal_kbox'] == 'shared' and not {'personal_kbox_url', 'personal_kbox_token_file'} & set(s)
    # off, which a rerun keeps, and back to the install's own with a new persons' token
    assert installer.main(tail + ['--bundle', bundles[C], '--no-personal-kbox-url']) == 0
    assert box.smoked_guests_kbox == {'personal_kbox': 'off'}
    assert installer.main(tail + ['--bundle', bundles[C]]) == 0
    s = json.loads(settings.read_text())
    assert s['personal_kbox'] == 'off' and not {'personal_kbox_url', 'personal_kbox_token_file'} & set(s)
    assert installer.guests_gpu(s) == installer.GUESTS_OFF_GPU and _person(box) is None
    assert installer.main(tail + ['--bundle', bundles[C], '--own-personal-kbox']) == 0
    s = json.loads(settings.read_text())
    assert box.smoked_guests_kbox == {'personal_kbox': 'shared'} and s['personal_kbox'] == 'shared'
    assert _person(box)['token'] != minted['token']
    # and a rerun keeps it
    kept = _person(box)
    assert installer.main(tail + ['--bundle', bundles[C]]) == 0 and _person(box) == kept


@pytest.mark.linux
def test_an_upgrade_from_the_guests_own_kernelbox_moves_them_to_the_installs_own(tmp_path, box, monkeypatch, capsys):
    """An install whose supervisor ran a second, ephemeral KernelBox for its guests ("own", on a port
    of its own, with kbox-personal-tokens.json) moves to "shared": the port goes, the persons' token is
    minted in the install's KernelBox tokens file, and the old file stays, unused, for a rollback."""
    _gpu_box(box, monkeypatch)
    door = box.port()
    tail = ['--port', str(door), '--uv', str(box.uv), '--python', sys.executable,
            '--bundle', str(_bundle(tmp_path, A, gpu=True))]
    settings = box.cfg / 'install.json'
    assert installer.main(tail) == 0
    s = json.loads(settings.read_text())
    old_persons = box.cfg / installer.PERSONAL_KBOX_TOKENS
    installer.write_private(old_persons, '{"agents": {"kscope-admin": {"token": "x", "tier": "admin"}}}')
    (box.cfg / installer.PERSON_TOKENS).unlink()
    installer.write_private(settings, json.dumps(dict(s, personal_kbox='own', personal_kbox_port=installer.free_port())))
    capsys.readouterr()
    assert installer.main(tail) == 0
    out = capsys.readouterr().out
    s = json.loads(settings.read_text())
    assert box.smoked_guests_kbox == {'personal_kbox': 'shared'} and s['personal_kbox'] == 'shared'
    assert 'personal_kbox_port' not in s and old_persons.read_text().startswith('{"agents": {"kscope-admin"')
    assert _person(box)['tier'] == 'person'
    assert f"New secrets in {box.cfg}: {installer.PERSON_TOKENS} (mode 600)" in out
    assert f"{old_persons} is no longer used" in out


@pytest.mark.linux
def test_a_rerun_whose_smoke_fails_leaves_the_persons_token_as_the_running_serve_has_it(
        tmp_path, box, monkeypatch):
    """The running serve holds the persons' token of kbox-person-token.json, and a rerun whose smoke
    fails leaves the old release running. So the installer changes that token only at the switch: a
    KernelBox restarted after a failed rerun still takes the serve's token (a new one there would refuse
    every guest with 401). At the switch, a token the checks refuse, or one in a file others could
    read, whose token may be known, is made anew, in a file of mode 600."""
    _gpu_box(box, monkeypatch)
    tail = ['--port', str(box.port()), '--uv', str(box.uv), '--python', sys.executable,
            '--bundle', str(_bundle(tmp_path, A, gpu=True))]
    tokens, own = box.cfg / installer.PERSON_TOKENS, box.cfg / installer.KBOX_TOKENS
    assert installer.main(tail) == 0
    held = _person(box)                              # what the running serve holds
    for spoil in (dict(held, tier='standard'), dict(held, subclients=False), None, 'others can read it'):
        if spoil is None:
            tokens.unlink()
        else:
            installer.write_private(tokens, json.dumps({'agents': {
                installer.PERSON_TOKEN: spoil if isinstance(spoil, dict) else held}}))
        if isinstance(spoil, str):                   # a valid token in a file others could read
            tokens.chmod(0o644)
        before = (tokens.read_bytes(), stat.S_IMODE(tokens.stat().st_mode)) if tokens.exists() else None
        box.smoke_fails = True
        with pytest.raises(SystemExit, match='a stub'):
            installer.main(tail)
        assert ((tokens.read_bytes(), stat.S_IMODE(tokens.stat().st_mode)) if tokens.exists() else None) == before
        box.smoke_fails = False
        assert installer.main(tail) == 0
        assert stat.S_IMODE(tokens.stat().st_mode) == 0o600 and _person(box)['token'] != held['token']
        installer.person_token(tokens, own)
        held = _person(box)


def test_a_rerun_mints_the_persons_token_again_while_its_own_service_holds_the_door(tmp_path, box, monkeypatch):
    """A missing persons' token leaves only the persons' way to KernelBox unanswered, so `kernelgod
    status` exits 3 while the supervisor and its door run. The rerun that repairs the token must still
    take the door's port as its own service's, not refuse it as another program's."""
    _gpu_box(box, monkeypatch)
    door = installer.free_port()
    tail = ['--port', str(door), '--uv', str(box.uv), '--python', sys.executable,
            '--bundle', str(_bundle(tmp_path, A, gpu=True))]
    assert installer.main(tail) == 0
    tokens = box.cfg / installer.PERSON_TOKENS
    tokens.unlink()
    # the running service as it then is: its door holds the port, and status names only the persons'
    # KernelBox as not answering
    cli = installer.kernelgod
    status = json.dumps({'running': False, 'not_answering': [f"{installer.PERSONS_KBOX} (its log: x)"]})
    monkeypatch.setattr(installer, 'kernelgod', lambda rel, *args, **kw: subprocess.CompletedProcess(
        args, 3, status, '') if args[0] == 'status' else cli(rel, *args, **kw))
    monkeypatch.setattr(installer, 'port_taken', lambda port: port == door)
    assert installer.main(tail) == 0
    installer.person_token(tokens, box.cfg / installer.KBOX_TOKENS)
    assert stat.S_IMODE(tokens.stat().st_mode) == 0o600


def test_a_rerun_drops_an_older_installs_persons_port_and_never_takes_it_as_held(tmp_path, box, monkeypatch):
    """An older install's persons' KernelBox had a port of its own, which another program may hold
    now, and a hot update over "own" leaves it in install.json while the running release answers in
    full. A rerun drops that port, and never counts it as its own service's: a --port naming it while
    anything holds it is refused before the switch, since the new supervisor would refuse it after."""
    _gpu_box(box, monkeypatch)
    door = installer.free_port()
    tail = ['--port', str(door), '--uv', str(box.uv), '--python', sys.executable,
            '--bundle', str(_bundle(tmp_path, A, gpu=True))]
    with socket.socket() as squatter:
        squatter.bind(('127.0.0.1', 0))
        squatter.listen()
        held = squatter.getsockname()[1]
        settings = box.cfg / 'install.json'
        assert installer.main(tail) == 0
        s = json.loads(settings.read_text())
        cli, taken = installer.kernelgod, installer.port_taken
        monkeypatch.setattr(installer, 'port_taken', lambda port: port == door or taken(port))
        # the running release answers in full (a hot update over "own"), or names only the persons'
        # KernelBox as down (an older release whose KernelBox another program's listener keeps out)
        for code, missing in ((0, []), (3, [f"{installer.PERSONS_KBOX} (its log: x)"])):
            installer.write_private(settings, json.dumps(dict(s, personal_kbox='own', personal_kbox_port=held)))
            status = json.dumps({'running': not missing, 'not_answering': missing})
            monkeypatch.setattr(installer, 'kernelgod', lambda rel, *args, code=code, status=status, **kw:
                                subprocess.CompletedProcess(args, code, status, '') if args[0] == 'status'
                                else cli(rel, *args, **kw))
            assert installer.service_up(box.kg / 'current', {}) == (True, not missing)
            before = (box.kg / 'current').resolve()
            with pytest.raises(installer.Refused, match=f"port {held} was the guests' KernelBox's in an older "
                                                        "release, and something still holds it"):
                installer.main(['--port', str(held)] + tail[2:])
            assert (box.kg / 'current').resolve() == before
            assert installer.main(tail) == 0
            s = json.loads(settings.read_text())
            assert 'personal_kbox_port' not in s and held not in s.values() and s['port'] == door


@pytest.mark.linux
def test_gpu_install_completes_without_privileged_profiler_setup(tmp_path, box, monkeypatch):
    monkeypatch.setattr(installer, 'check_box', lambda *a: {
        'glibc': '2.39', 'disk_free_gb': 100.0, 'gpu': 'stand-in', 'sm': 'sm_90', 'driver': '600'})
    run = subprocess.run
    privileged = []
    def no_admin(cmd, **kw):
        if cmd[0] in ('sudo', 'tee', 'systemd-tmpfiles'):
            privileged.append(cmd)
            raise FileNotFoundError(cmd[0])
        if cmd[0] == 'nvidia-smi':
            return subprocess.CompletedProcess(cmd, 0, 'GPU-12345678-1234-1234-1234-123456789abc\n')
        return run(cmd, **kw)
    monkeypatch.setattr(installer.subprocess, 'run', no_admin)
    layout = _bundle(tmp_path, A, gpu=True)
    assert installer.main(['--port', str(box.port()), '--bundle', str(layout),
                           '--uv', str(box.uv), '--python', sys.executable]) == 0
    assert not privileged
    assert any(c[0] == 'smoke' and c[2] is False for c in box.calls)
    assert (box.kg / 'current/.smoked').is_file()


def test_a_kernel_below_personal_retentions_landlock_floor_refuses_before_the_download(tmp_path, box, monkeypatch):
    """personal retention, the default, needs Landlock ABI 6 (Linux 6.12), and the release's own probe
    refused only after the whole download and build, naming no way out. The installer now asks the kernel before
    the bundle is touched, and names the shared way out that can invite. POSITIVE CONTROL: --retention shared on
    the same kernel gets past the check to the bundle, and so does personal retention on a kernel at the floor."""
    reached = []

    def bundle(*a, **k):
        reached.append("bundle")
        raise SystemExit("reached the bundle")
    monkeypatch.setattr(installer, "Bundle", bundle)
    run = lambda *extra: installer.main(["--cpu-only", "--port", str(installer.free_port()), "--uv", str(box.uv),
                                         "--python", sys.executable, "--bundle", "unused", *extra])
    monkeypatch.setattr(installer, "landlock_abi", lambda: installer.PERSONAL_LANDLOCK_ABI - 1)
    with pytest.raises(SystemExit, match=r"personal_landlock_unavailable: .*Landlock ABI 6, which Linux 6\.12 .*"
                                         r"Nothing was downloaded; to invite people, rerun with --retention shared "
                                         r"--page-only") as e:
        run()
    assert reached == [] and not (box.cfg / "install.json").exists(), e.value
    with pytest.raises(SystemExit, match="reached the bundle"):
        run("--retention", "shared")
    monkeypatch.setattr(installer, "landlock_abi", lambda: installer.PERSONAL_LANDLOCK_ABI)
    with pytest.raises(SystemExit, match="reached the bundle"):
        run("--retention", "personal")
    assert reached == ["bundle", "bundle"]


def test_a_kernel_without_landlock_refuses_page_only_too_and_offers_only_the_way_out_it_can_start(
        tmp_path, box, monkeypatch):
    """a page-only studio's public serve sandboxes its tools with Landlock ABI 1
    (toolbox.py:MIN_LANDLOCK_ABI), so on a kernel with none (Debian 11, RHEL 8) it failed after the switch, and
    the refusal of personal retention sent people there. Both now refuse before the download, and on such a kernel
    name only --retention shared. POSITIVE CONTROL: page-only at ABI 1, and plain shared at ABI 0, reach the bundle."""
    reached = []

    def bundle(*a, **k):
        reached.append("bundle")
        raise SystemExit("reached the bundle")
    monkeypatch.setattr(installer, "Bundle", bundle)
    run = lambda *extra: installer.main(["--cpu-only", "--port", str(installer.free_port()), "--uv", str(box.uv),
                                         "--python", sys.executable, "--bundle", "unused", *extra])
    monkeypatch.setattr(installer, "landlock_abi", lambda: 0)
    for extra, refusal in (((), "personal_landlock_unavailable"),
                           (("--retention", "shared", "--page-only"), "public_landlock_unavailable")):
        with pytest.raises(SystemExit, match=refusal) as e:
            run(*extra)
        assert "--retention shared (and without --page-only)" in str(e.value), e.value
        assert "to invite people, rerun with --retention shared --page-only" not in str(e.value), e.value
    assert reached == []
    with pytest.raises(SystemExit, match="reached the bundle"):
        run("--retention", "shared")
    monkeypatch.setattr(installer, "landlock_abi", lambda: installer.PUBLIC_LANDLOCK_ABI)
    with pytest.raises(SystemExit, match="reached the bundle"):
        run("--retention", "shared", "--page-only")
    assert reached == ["bundle", "bundle"]


def test_the_installers_landlock_floor_is_the_release_probes():
    """installer.PERSONAL_LANDLOCK_ABI checks before the download what serve/landlock_probe.py checks after it."""
    import runpy                    # the probe is stdlib-only, and runs from a tree with no package
    probe = runpy.run_path(str(REPO / "studio/kernelscope/src/lineinfo_split/serve/landlock_probe.py"))
    assert probe["PERSONAL_ABI"] == installer.PERSONAL_LANDLOCK_ABI
    toolbox = pytest.importorskip("lineinfo_split.toolbox")     # the public serve's floor, after the switch
    assert toolbox.MIN_LANDLOCK_ABI == installer.PUBLIC_LANDLOCK_ABI


def test_a_page_only_personal_studio_caps_each_person_at_eight_gib_and_any_other_keeps_the_quarter(tmp_path,
                                                                                                    monkeypatch):
    """On the path an install takes: child_env drops every KSCOPE_ name, so the cap applies where the
    supervisor itself marks the serve public, which is a page-only studio."""
    person_cgroups = pytest.importorskip("lineinfo_split.serve.person_cgroups")    # the serve's reader of the cap
    from rsi_core import proc
    monkeypatch.setattr(proc, "effective_ram_bytes", lambda: 64 << 30)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    monkeypatch.delenv("KSCOPE_PERSON_MEM_MAX", raising=False)
    installer.mint_secrets(tmp_path / "config/cudaexplorer", cpu_only=True)

    def cap(**cfg):
        sup = kernelgod.Supervisor(tmp_path / "current", tmp_path / "kg/data/kscope", tmp_path / "kg/logs",
                                   {"door": 1, "serve": 2, "viewer": 3, "kbox": 4},
                                   {"cpu_only": True, "retention": "personal", **cfg})
        serve = next(child for child in sup.children if child.name == "serve")
        return person_cgroups.memory_max(serve.env)
    assert cap(page_only=True) == 8 << 30
    assert cap() == 16 << 30                             # not page-only: the owner sets KSCOPE_PERSON_MEM_MAX
    monkeypatch.setenv("KSCOPE_PERSON_MEM_MAX", "12G")   # what the owner set wins on both
    assert cap(page_only=True) == cap() == 12 << 30


def test_the_operators_h5_roots_reach_the_serve_but_never_a_page_only_one(tmp_path, kghome, monkeypatch):
    """Coordinator 11-24: a suite's captured h5 cases had to be copied into the workspace, because a
    self-hosted serve got no KSCOPE_H5_ROOTS (child_env drops every KSCOPE_ name). The launcher's value now
    reaches the shared serve alone; a page-only studio, whose signed people all share its serve, gets none."""
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (16, 61 * kernelgod.GiB))
    monkeypatch.setenv("KSCOPE_H5_ROOTS", "/srv/cases:/srv/more")
    ports = {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}

    def children(cfg):
        sup = kernelgod.Supervisor(tmp_path / "current", kghome / "data/kscope", kghome / "logs", ports, cfg)
        return {ch.name: ch for ch in sup.children}
    c = children({"cpu_only": False, "arch": "sm_120a"})
    assert c["serve"].env["KSCOPE_H5_ROOTS"] == "/srv/cases:/srv/more"
    assert not any("KSCOPE_H5_ROOTS" in c[n].env for n in ("viewer", "kbox"))
    c = children({"cpu_only": False, "arch": "sm_120a", "page_only": True})
    assert "KSCOPE_H5_ROOTS" not in c["serve"].env


def _release_names(n: int, flavor: str = "gpu") -> list:
    """``n`` release names, in the reverse of the order they sort in. The tests make the releases in this order,
    so a prune that went by name instead of by its .complete record's age would remove the wrong ones."""
    return [f"{i:040x}-{flavor}" for i in range(n, 0, -1)]


def _complete_release(h: Path, name: str, at: float) -> Path:
    """A release folder with one file and its .complete record, dated ``at``."""
    rel = h / "releases" / name
    (rel / "repo").mkdir(parents=True)
    (rel / "repo/f").write_text(name)
    (rel / ".complete").write_text("{}\n")
    os.utime(rel / ".complete", (at, at))
    return rel


def _journal(h: Path, to: str, frm: str) -> None:
    """A rollback journal as cmd_rollback writes one, which installer.rollback_journal_readable accepts."""
    (h / "run").mkdir(exist_ok=True)
    (h / "run/rollback.json").write_text(json.dumps({"from": frm, "to": to, "restore": False, "snap": "",
                                                     "aside": ""}))


@pytest.mark.linux
def test_a_prune_keeps_what_a_rollback_or_the_studio_needs_and_the_three_newest_and_removes_the_rest(tmp_path):
    """nothing removed old release folders, and each keeps its own header precompile set. The prune keeps
    current, previous, the releases the supervisor and its children run, the two a rollback journal names, the one
    a snapshot pair is kept for and the 3 newest others, and leaves alone a folder still being built, a link and a
    foreign name. It says why each folder stays."""
    h = tmp_path / "kg"
    names = _release_names(13)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[12]}")
    installer.relink(h / "previous", f"releases/{names[11]}")
    _journal(h, names[1], names[2])
    (h / "snapshots" / f"{names[3]}.before-{'0' * 16}" / "kscope").mkdir(parents=True)
    building, link = (h / "releases" / name for name in _release_names(15)[:2])
    building.mkdir()                                         # no .complete yet: an install builds into it
    link.symlink_to(h / "releases" / names[12])
    (h / "releases" / "notes").mkdir()
    running = (names[4], names[5])                           # the supervisor's release, and its children's
    go, stay, why = installer.releases_to_prune(h, running)
    assert [p.name for p in go] == [names[0], names[6], names[7]] and why == ""
    assert stay == {names[12]: "current", names[11]: "previous",
                    names[1]: "a rollback journal names it", names[2]: "a rollback journal names it",
                    names[3]: "a snapshot pair is kept for it",
                    names[4]: "the running studio uses it", names[5]: "the running studio uses it",
                    **{names[i]: "one of the 3 newest others" for i in (8, 9, 10)},
                    building.name: "it has no .complete record: a build that did not finish, or one under way",
                    "notes": "not a release's name"}
    assert installer.prune_releases(h, running) == "3 old release folder(s) removed"
    assert sorted(p.name for p in (h / "releases").iterdir()) == sorted(
        [*names[1:6], *names[8:], building.name, link.name, "notes"])
    assert installer.releases_to_prune(h, running)[0] == []
    assert installer.prune_releases(h, running) == ""      # nothing to say in the summary


@pytest.mark.linux
def test_a_releases_guests_folder_is_named_to_its_serves_and_a_prune_removes_it_read_only(tmp_path):
    """A release's guests' scheduler folder (installer.GUEST_SCHED, KernelScope's serve/guest_sched.py) is named to
    its serves by its real path, as the header precompile set is, only where the release has one. The release's bake
    leaves it read-only (kernelgod.py:bake_guest_sched), and a prune still removes the release, because it makes the
    folder writable first: rm can empty no read-only folder."""
    from lineinfo_split.serve import guest_sched
    assert (installer.GUEST_SCHED, "KSCOPE_GUEST_SCHED") == (guest_sched.FOLDER, guest_sched.ENV)
    h = tmp_path / "kg"
    names = _release_names(6)
    rels = [_complete_release(h, name, 1_000_000 + i) for i, name in enumerate(names)]
    installer.relink(h / "current", f"releases/{names[5]}")
    installer.relink(h / "previous", f"releases/{names[4]}")
    assert "KSCOPE_GUEST_SCHED" not in kernelgod.child_env(h / "current", {"cpu_only": True}, ports={})
    for rel in (rels[0], rels[5]):
        folder = rel / installer.GUEST_SCHED
        folder.mkdir()
        (folder / "tables-sm_89-abc.pkl").write_bytes(b"tables")
        (folder / "tables-sm_89-abc.pkl").chmod(0o444)
        folder.chmod(0o555)
    try:
        env = kernelgod.child_env(h / "current", {"cpu_only": True}, ports={})
        assert env["KSCOPE_GUEST_SCHED"] == str(rels[5].resolve() / installer.GUEST_SCHED)
        assert [p.name for p in installer.releases_to_prune(h, ())[0]] == [names[0]]
        assert installer.prune_releases(h, ()) == "1 old release folder(s) removed"
        assert not rels[0].exists() and not any(p.name.endswith(installer.PRUNING) for p in (h / "releases").iterdir())
    finally:
        (rels[5] / installer.GUEST_SCHED).chmod(0o755)          # so that tmp_path can be removed


def test_a_prune_waits_while_a_release_prepared_from_current_waits_for_the_next_update(tmp_path):
    """`cudaexplorer update --bake-only` leaves a release built and baked from current, which the next update
    keeps once it finds both trees unchanged (hotupdate.still_prepared). A prune before that update could remove it,
    and any removal changes the ctime of files it shares with current by hard link, so the update would build and
    bake again. So nothing goes while one waits. A mark from another release, or one that cannot be read, holds
    nothing, and once current moves on the old mark names another release and the prune goes on. A rollback makes
    that old mark name current again, so no mark holds a prune for longer than PREPARED_WAIT_S."""
    h = tmp_path / "kg"
    names = _release_names(8)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[6]}")
    installer.relink(h / "previous", f"releases/{names[5]}")
    (h / "releases" / names[1] / installer.PREPARED_MARK).write_text(json.dumps({"from": names[5]}))
    (h / "releases" / names[2] / installer.PREPARED_MARK).write_text("{not json")
    (h / "releases" / names[6] / installer.PREPARED_MARK).write_text(json.dumps({"from": names[6]}))   # itself
    assert installer.prepared_from_current(h) is None
    assert [p.name for p in installer.releases_to_prune(h)[0]] == names[:3]
    (h / "releases" / names[7] / installer.PREPARED_MARK).write_text(json.dumps({"from": names[6]}))
    assert installer.prepared_from_current(h) == names[7]
    assert installer.releases_to_prune(h) == ([], {}, (
        f"{names[7]} was prepared from current for the next update, which prunes before it switches: a removal"
        " now would make that update build and bake it again (the wait ends 120 minutes after it was prepared)"))
    assert installer.prune_releases(h).startswith(f"no old release was removed: {names[7]} was prepared from current")
    assert all((h / "releases" / n).is_dir() for n in names)
    installer.relink(h / "current", f"releases/{names[7]}")         # its update switched: the prune goes on
    installer.relink(h / "previous", f"releases/{names[6]}")
    assert installer.prepared_from_current(h) is None
    assert [p.name for p in installer.releases_to_prune(h)[0]] == names[:3]
    installer.relink(h / "current", f"releases/{names[6]}")         # a rollback: the old mark names current again
    installer.relink(h / "previous", f"releases/{names[7]}")
    assert installer.prepared_from_current(h) == names[7]
    then = time.time() - installer.PREPARED_WAIT_S - 60
    os.utime(h / "releases" / names[7] / installer.PREPARED_MARK, (then, then))
    assert installer.prepared_from_current(h) is None               # but it holds no prune past the wait
    assert [p.name for p in installer.releases_to_prune(h)[0]] == names[:3]
    then = time.time() + 2 * installer.PREPARED_WAIT_S               # nor one dated ahead, by a clock set back
    os.utime(h / "releases" / names[7] / installer.PREPARED_MARK, (then, then))
    assert installer.prepared_from_current(h) is None


def test_a_prune_keeps_the_folder_a_link_resolves_to(tmp_path):
    """`previous` may reach its release through a link inside releases/, which `cudaexplorer rollback` resolves, so
    the prune keeps the folder at the end of the chain, and it never removes the link itself."""
    h = tmp_path / "kg"
    names = _release_names(6)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    alias = h / "releases" / _release_names(7)[0]
    alias.symlink_to(h / "releases" / names[0])
    installer.relink(h / "current", f"releases/{names[5]}")
    installer.relink(h / "previous", f"releases/{alias.name}")
    go, stay, _why = installer.releases_to_prune(h)
    assert stay[names[0]] == "previous" and [p.name for p in go] == [names[1]]
    installer.prune_releases(h)
    assert alias.is_symlink() and (h / "releases" / names[0]).is_dir()


def test_the_prune_keeps_every_release_the_supervisors_children_run(tmp_path, kghome, monkeypatch):
    """A reload moves the supervisor's children to the release `current` names then, while the supervisor runs on
    from its own, and a child that restarts after an `update --no-restart` switch runs the new release, so after a
    few such updates a child's release can be neither current nor previous. The supervisor keeps each one in its
    record ("serving", which cmd_run's write_record writes as sorted(sup.serving)) before the child starts, and
    again after, for a switch while it starts, and the prune keeps them. A record without that field, from an
    older supervisor, stops the prune until that supervisor restarts."""
    names = _release_names(10)
    for i, name in enumerate(names):
        _complete_release(kghome, name, 1_000_000 + i)
    monkeypatch.setattr(kernelgod, "box_cpus_and_mem", lambda: (16, 61 * kernelgod.GiB))
    writes, at_start = [], []                                # the records written, and the last one at each start
    monkeypatch.setattr(kernelgod.Child, "start", lambda self: at_start.append(writes[-1] if writes else None))
    current = tmp_path / "current"
    installer.relink(current, str(kghome / "releases" / names[0]))
    sup = kernelgod.Supervisor(current, kghome / "data/kscope", kghome / "logs",
                               {"door": 1, "serve": 2, "viewer": 3, "kbox": 4}, {"cpu_only": False, "arch": "sm_120a"})
    sup.rewrite_record = lambda: writes.append(sorted(sup.serving))
    installer.relink(current, str(kghome / "releases" / names[1]))
    sup.configure()                                          # what a reload does
    assert sup.serving == {names[1]}
    kbox = next(c for c in sup.children if c.name == "kbox")
    sup.start_child(kbox)                                    # a start on the children's release changes no record
    assert writes == [] and at_start == [None]
    installer.relink(current, str(kghome / "releases" / names[2]))   # `update --no-restart` switches,
    sup.start_child(kbox)                                    # and a child that crashed starts on the new release,
    assert writes == [sorted(names[1:3])] and at_start[-1] == sorted(names[1:3])   # named before it starts

    def start_through_a_switch(child):                       # `current` switches while the child starts through it
        installer.relink(current, str(kghome / "releases" / names[3]))
    monkeypatch.setattr(kernelgod.Child, "start", start_through_a_switch)
    sup.start_child(kbox)
    assert writes[-1] == sorted(names[1:4])
    installer.relink(kghome / "current", f"releases/{names[9]}")
    installer.relink(kghome / "previous", f"releases/{names[8]}")
    record = {"release": names[0], "serving": writes[-1], "reloads": 1}
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: record)
    assert sorted(kernelgod.supervisor_releases()) == sorted(names[:4])
    go, stay, _why = installer.releases_to_prune(kghome, kernelgod.supervisor_releases())
    assert all(stay[names[i]] == "the running studio uses it" for i in range(4))
    assert [p.name for p in go] == [names[4]]                # names[5:8] are the 3 newest others
    del record["serving"]                                    # a supervisor from before the field
    assert kernelgod.supervisor_releases() is None
    assert installer.releases_to_prune(kghome, None) == (
        [], {}, "the running supervisor does not record which releases its children run, until it restarts")
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    assert kernelgod.supervisor_releases() == ()             # no supervisor runs, so none needs a release


@pytest.mark.linux
def test_one_prune_removes_at_most_twenty_folders_oldest_first_and_finishes_a_folder_left_renamed(tmp_path):
    """A box that kept hundreds of releases sheds them twenty at a time, and a folder an earlier prune
    renamed but did not finish removing goes first."""
    h = tmp_path / "kg"
    names = _release_names(30, "cpu")
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[-1]}")
    left = h / "releases" / (_release_names(31, "cpu")[0] + installer.PRUNING)
    (left / "repo").mkdir(parents=True)
    go, stay, _why = installer.releases_to_prune(h)
    assert go[0] == left and [p.name for p in go[1:]] == names[:19]
    assert all(stay[name] == "past this prune's 20: a later one removes it" for name in names[19:26])
    assert installer.prune_releases(h) == "20 old release folder(s) removed"
    assert not left.exists() and not any((h / "releases" / name).exists() for name in names[:19])
    # 10 releases older than current are left, and the 3 newest of them stay
    assert installer.prune_releases(h) == "7 old release folder(s) removed"
    assert sorted(p.name for p in (h / "releases").iterdir()) == sorted(names[26:])


@pytest.mark.linux
def test_a_folder_rm_cannot_remove_stays_renamed_and_the_prune_goes_on(tmp_path, monkeypatch):
    """A folder rm fails on (one holding a file another user owns, say) stays renamed, and the prune goes on to
    the next folder, so one such folder never stops every later prune."""
    h = tmp_path / "kg"
    names = _release_names(7)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[-1]}")
    stuck = h / "releases" / (names[0] + installer.PRUNING)
    real_run = subprocess.run

    def run(argv, **kw):
        if argv[-1] == str(stuck):
            raise subprocess.CalledProcessError(1, argv)
        return real_run(argv, **kw)
    monkeypatch.setattr(installer.subprocess, "run", run)
    assert installer.prune_releases(h) == (f"2 old release folder(s) removed, 1 could not be removed "
                                           f"(the first is {stuck.name})")
    assert stuck.is_dir() and not any((h / "releases" / name).exists() for name in names[1:3])
    # the next prune tries it again, first
    assert installer.prune_releases(h) == (f"0 old release folder(s) removed, 1 could not be removed "
                                           f"(the first is {stuck.name})")


@pytest.mark.linux
def test_a_folder_that_cannot_be_renamed_keeps_its_name_and_the_prune_goes_on(tmp_path, monkeypatch):
    """A folder the prune cannot rename out of the releases' names stays as it is, the summary names it by that
    name, and the prune goes on to the next folder."""
    h = tmp_path / "kg"
    names = _release_names(7)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[-1]}")
    real_rename = os.rename

    def rename(src, dst):
        if Path(src).name == names[0]:
            raise PermissionError(13, "Permission denied", str(src))
        return real_rename(src, dst)
    monkeypatch.setattr(installer.os, "rename", rename)
    assert installer.prune_releases(h) == (f"2 old release folder(s) removed, 1 could not be removed "
                                           f"(the first is {names[0]})")
    assert (h / "releases" / names[0]).is_dir() and not any((h / "releases" / name).exists() for name in names[1:3])


def test_a_prune_removes_nothing_while_a_journal_may_still_need_any_release(tmp_path):
    """A rollback journal CUDA Explorer's rollback could not finish (unreadable, a link to nothing, or one without the
    fields it needs) may need any release, so the prune removes nothing and says why."""
    h = tmp_path / "kg"
    names = _release_names(6)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[-1]}")
    (h / "run").mkdir()
    journal = h / "run/rollback.json"
    for bad in ("{", "{}", json.dumps({"to": names[0], "from": names[1]})):
        journal.write_text(bad)
        assert installer.releases_to_prune(h) == ([], {}, f"{journal} cannot be read")
        assert installer.prune_releases(h) == f"no old release was removed: {journal} cannot be read"
    journal.unlink()
    journal.symlink_to(h / "run/gone.json")
    assert installer.releases_to_prune(h) == ([], {}, f"{journal} cannot be read")
    journal.unlink()
    assert all((h / "releases" / name).is_dir() for name in names)
    assert [p.name for p in installer.releases_to_prune(h)[0]] == names[:2]
    _journal(h, names[0], names[1])                         # one the rollback can finish keeps the two it names
    assert installer.releases_to_prune(h)[0] == []


def test_the_prune_listing_counts_only_the_space_a_removal_gives_back(tmp_path):
    """A hot release links most of its files from the release before it, so a file frees space only once every
    link to it goes. Each removed directory frees its own blocks."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "own").write_bytes(b"x" * 20000)
    (a / "shared").write_bytes(b"y" * 30000)
    os.link(a / "shared", b / "shared")
    own, shared, da, db = (os.lstat(p).st_blocks * 512 for p in (a / "own", a / "shared", a, b))
    assert installer.freed_bytes([a]) == da + own
    assert installer.freed_bytes([a, b]) == da + db + own + shared


@pytest.mark.linux
def test_kernelgod_releases_lists_what_the_next_prune_removes_and_writes_nothing(kghome, monkeypatch, capsys):
    """`cudaexplorer releases` is the prune's dry run, which an operator can run against a live box: it says why each
    other folder stays and changes no file; --prune removes the same folders now."""
    names = _release_names(6)
    for i, name in enumerate(names):
        _complete_release(kghome, name, 1_000_000 + i)
    installer.relink(kghome / "current", f"releases/{names[-1]}")
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: {"release": names[0], "serving": [names[0]],
                                                                 "reloads": 0})

    def state():
        return {str(p): (p.lstat().st_mode, p.lstat().st_size, p.lstat().st_mtime_ns) for p in kghome.rglob("*")}
    before = state()
    assert kernelgod.main(["releases"]) == 0
    out = capsys.readouterr().out
    assert f"{names[1]}  goes at the next prune" in out
    assert f"{names[0]}  stays: the running studio uses it" in out and f"{names[5]}  stays: current" in out
    assert all(f"{names[i]}  stays: one of the 3 newest others" in out for i in (2, 3, 4))
    assert "the next prune removes 1 folder(s)" in out
    assert state() == before
    assert kernelgod.main(["releases", "--prune"]) == 0
    assert "1 old release folder(s) removed" in capsys.readouterr().out
    assert not (kghome / "releases" / names[1]).exists() and (kghome / "releases" / names[0]).is_dir()


UPDATE_ARGS = SimpleNamespace(patch="p.tar.gz", repo=None, commit=None, dry_run=False, bake_only=False,
                              no_restart=False, verify_all=False, no_fetch=False, accept_recipe=False, ready_s=1.0,
                              no_systemd=False)


def _stub_update(monkeypatch, new_name: str, events: list, **res) -> SimpleNamespace:
    """_update's work around its prune stubbed: a patch, a release ``new_name`` that hotupdate.prepare built, no
    libraries to fetch, a fast-load bake that is done, and a drain and a switch-and-restart that record themselves in
    ``events``. ``res`` adds to what prepare returns (noop=True: the release is current already). Returns the patch."""
    patch = SimpleNamespace(target="c" * 40, man={"on_main": True})
    made = {"to": new_name, "from": "f" * 40, "bundle": "b" * 40, "changed": [], "pch": "no header set",
            "timings": {"build_s": 0.1, "link_s": 0.1, "patch_s": 0.1}, "linked_files": 1, **res}
    monkeypatch.setattr(kernelgod.hotupdate, "Patch", lambda path: patch)
    monkeypatch.setattr(kernelgod.hotupdate, "prepare", lambda h, p, verify_all=False: made)
    monkeypatch.setattr(installer, "check_landlock", lambda *a: None)
    monkeypatch.setattr(kernelgod, "settings", lambda: {})
    monkeypatch.setattr(kernelgod, "fetch_libraries", lambda root, limit: None)
    monkeypatch.setattr(kernelgod, "bake_release", lambda new, bake_only=False: events.append("bake") or True)

    @contextlib.contextmanager
    def drain():
        events.append("drain")
        yield
    monkeypatch.setattr(kernelgod, "drain_serve", drain)
    monkeypatch.setattr(kernelgod, "_switch_and_restart",
                        lambda a, h, new, res, target, t0: events.append("switch and restart") or 0)
    return patch


def test_an_update_prunes_under_its_lock_before_its_drain_and_switch_and_a_dry_run_or_a_bake_only_does_not(
        kghome, monkeypatch):
    """The prune runs in every update that switches, after the fast-load bake and before the drain and the switch,
    so every child that starts on the new release starts after the ctime of its files moved (_prune_before_start),
    and it holds the update's lock, so no install starts under it. It keeps the release the update switches to. It
    never runs in --dry-run or --bake-only, which switch nothing: a removal would change the ctime of files the
    release they built shares, and the update after them could then not keep that release. An update whose release
    is current and served already prunes nothing, because its children run; one cut short after its switch prunes
    before it restarts the studio."""
    events = []

    def prune(h, running, switching_to=None):
        with pytest.raises(installer.Refused, match="nothing was installed"):
            installer.hold_update_lock(h)
        events.append(("prune", running, switching_to))
        return "1 old release folder(s) removed"
    monkeypatch.setattr(kernelgod, "supervisor_releases", lambda: ("r",))
    monkeypatch.setattr(installer, "prune_releases", prune)
    patch = _stub_update(monkeypatch, "n" * 40, events)
    assert kernelgod.cmd_update(UPDATE_ARGS) == 0
    assert events == ["bake", ("prune", ("r",), "n" * 40), "drain", "switch and restart"]
    events.clear()
    assert kernelgod.cmd_update(SimpleNamespace(**{**vars(UPDATE_ARGS), "no_restart": True})) == 0
    assert events == ["bake", ("prune", ("r",), "n" * 40), "switch and restart"]
    events.clear()
    assert kernelgod.cmd_update(SimpleNamespace(**{**vars(UPDATE_ARGS), "dry_run": True})) == 0 and events == []
    assert kernelgod.cmd_update(SimpleNamespace(**{**vars(UPDATE_ARGS), "bake_only": True})) == 0
    assert events == ["bake"]
    events.clear()
    _complete_release(kghome, "a" * 40, 1_000_000)
    installer.relink(kghome / "current", f"releases/{'a' * 40}")
    _stub_update(monkeypatch, "a" * 40, events, noop=True)
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    monkeypatch.setattr(kernelgod, "service_starting", lambda: False)
    assert kernelgod.cmd_update(UPDATE_ARGS) == 0                 # cut short after its switch, nothing running
    assert events == [("prune", ("r",), "a" * 40)]
    events.clear()
    (kghome / "current/.served").write_text("{}\n")
    monkeypatch.setattr(kernelgod, "ports_for", lambda cfg: {"serve": 1})
    monkeypatch.setattr(kernelgod, "read_secrets", lambda: {"actor_key": "k"})
    monkeypatch.setattr(kernelgod, "signed_owner", lambda key: {})
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: patch.target)
    assert kernelgod.cmd_update(UPDATE_ARGS) == 0 and events == []    # served: its children run, so no prune


def test_the_bytecode_is_written_again_after_the_prune_and_before_any_child_starts(tmp_path, monkeypatch, capsys):
    """The prune's removals move the ctime of every source the new release shares past its bytecode, as the update's
    own links did, so hotupdate.recompile runs after them, and before the settle that keeps every child's start
    after the last change. Its note, a timeout or a failure among them, is said and stops nothing."""
    events = []
    monkeypatch.setattr(kernelgod, "supervisor_releases", lambda: ("r",))
    monkeypatch.setattr(installer, "prune_releases",
                        lambda h, running, switching_to=None: events.append("prune") or "1 removed")
    monkeypatch.setattr(kernelgod.hotupdate, "recompile",
                        lambda new: events.append(("recompile", new)) or "not all rewritten: stopped after 30 s")
    from module_clock import Clock
    monkeypatch.setattr(kernelgod, "time", Clock(sleep=lambda s: events.append("settle")))
    kernelgod._prune_before_start(tmp_path, tmp_path / "releases/n")
    assert events == ["prune", ("recompile", tmp_path / "releases/n"), "settle"]
    assert "bytecode: not all rewritten: stopped after 30 s" in capsys.readouterr().out


@pytest.mark.linux
def test_a_prune_for_the_release_an_update_switches_to_keeps_it_and_no_prepared_mark_holds_it(tmp_path):
    """_prune_before_start prunes just before the switch, while current is still the release switched from: the
    release switched to stays, and the mark `cudaexplorer update --bake-only` left on it says it was prepared from
    current, which would hold every other prune, but this update has kept it already. A mark from current on
    another release (a --dry-run's, or a put-back update's) holds nothing either, because the switch leaves it
    naming a release that is no longer current, as the prune after the switch found it before. Current and previous
    stay as before."""
    h = tmp_path / "kg"
    names = _release_names(9)
    for i, name in enumerate(names):
        _complete_release(h, name, 1_000_000 + i)
    installer.relink(h / "current", f"releases/{names[7]}")
    installer.relink(h / "previous", f"releases/{names[6]}")
    (h / "releases" / names[8] / installer.PREPARED_MARK).write_text(json.dumps({"from": names[7]}))
    assert installer.releases_to_prune(h)[0] == []                       # the next update has not run yet
    go, stay, why = installer.releases_to_prune(h, (), switching_to=names[8])
    assert why == "" and [p.name for p in go] == names[:3]
    assert stay == {names[8]: "the update under way switches to it", names[7]: "current", names[6]: "previous",
                    **{names[i]: "one of the 3 newest others" for i in (3, 4, 5)}}
    (h / "releases" / names[4] / installer.PREPARED_MARK).write_text(json.dumps({"from": names[7]}))
    assert installer.releases_to_prune(h)[0] == []                       # any other prune waits for both
    go, _, why = installer.releases_to_prune(h, (), switching_to=names[7])   # a run cut short after its switch
    assert go == [] and "was prepared from current" in why                   # moves no current: it waits too
    assert installer.prune_releases(h, (), switching_to=names[8]) == "3 old release folder(s) removed"
    assert sorted(p.name for p in (h / "releases").iterdir()) == sorted(names[3:])


@pytest.mark.linux
def test_a_start_that_fails_after_the_prune_puts_back_the_release_switched_from_and_a_rollback_can_reach_it(
        kghome, monkeypatch):
    """The prune now runs before the switch, so a start that fails after it must still find the release it switched
    from, and a smoke that fails after a good start must still be able to roll back to it: the prune keeps current
    (the release switched from, which becomes previous), previous, and the release switched to."""
    names = _release_names(9)
    for i, name in enumerate(names):
        _complete_release(kghome, name, 1_000_000 + i)
    old_prev, old_cur, new = names[6], names[7], names[8]
    installer.relink(kghome / "current", f"releases/{old_cur}")
    installer.relink(kghome / "previous", f"releases/{old_prev}")
    for name, value in (("supervisor_releases", ()), ("supervisor_record", None), ("service_starting", False),
                        ("running_pid", None)):
        monkeypatch.setattr(kernelgod, name, lambda value=value: value)
    why = ["it did not answer"]
    monkeypatch.setattr(kernelgod, "restart_supervised", lambda *a, **k: ("a reload of the children", why[0]))
    args, res = SimpleNamespace(no_restart=False, no_systemd=False, ready_s=1.0), {"to": new, "changed": []}
    kernelgod._prune_before_start(kghome, kghome / "releases" / new)
    assert sorted(p.name for p in (kghome / "releases").iterdir()) == sorted(names[3:])
    assert kernelgod._switch_and_restart(args, kghome, kghome / "releases" / new, res, "c" * 40, 0.0) == 1
    assert os.readlink(kghome / "current") == f"releases/{old_cur}"
    assert os.readlink(kghome / "previous") == f"releases/{old_prev}"
    assert all((kghome / "releases" / n / ".complete").is_file() for n in (old_prev, old_cur, new))
    why[0] = None                                                         # a good start, then a failed smoke
    kernelgod._prune_before_start(kghome, kghome / "releases" / new)
    assert kernelgod._switch_and_restart(args, kghome, kghome / "releases" / new, res, "c" * 40, 0.0) == 0
    assert Path(os.path.realpath(kghome / "current")).name == new
    assert Path(os.path.realpath(kghome / "previous")).name == old_cur       # what `cudaexplorer rollback` goes back to
    assert (kghome / "releases" / old_cur / ".complete").is_file()


#: a child of the studio, as far as its code identity goes: it loads a module from its release, then says on its
#: next input line whether rsi_core.identity knows the code it runs from that release
_IDENTITY_CHILD = r"""
import sys
core, root = sys.argv[1:3]
sys.path[:0] = [core, root]
from rsi_core import identity
import kg_prune_probe
print("ready", flush=True)
sys.stdin.readline()
print("known" if identity.code(scope=lambda p: p.startswith(root)) is not None else "unknown", flush=True)
"""


@pytest.mark.linux
def test_children_that_start_after_an_updates_prune_know_their_code_though_it_removed_hard_links_of_their_files(
        kghome, monkeypatch):
    """Releases share files by hard link, and the update pruned
    after its restart. Removing an old folder changed the ctime of files the new children had loaded, so their code
    identity was unknown and every op worker missed the release's fast-load cache and built its scheduler. With the
    prune before the switch, a child that starts on the new release after it knows its code. A child stands in for
    the restart here, started where _switch_and_restart restarts the studio; on the old order this reads unknown."""
    names = _release_names(8)
    for i, name in enumerate(names):
        _complete_release(kghome, name, 1_000_000 + i)
    installer.relink(kghome / "current", f"releases/{names[6]}")
    installer.relink(kghome / "previous", f"releases/{names[5]}")
    new = kghome / "releases" / names[7]
    module = new / "repo/kg_prune_probe.py"
    module.write_text("X = 1\n")
    for name in names[:2]:                                   # the two folders this prune removes share the file
        os.link(module, kghome / "releases" / name / "repo/kg_prune_probe.py")
    monkeypatch.setattr(kernelgod, "supervisor_releases", lambda: ())
    _stub_update(monkeypatch, names[7], [])
    children = []

    def switch_and_restart(a, h, new_release, res, target, t0):   # no wait of its own: the update's must do
        child = subprocess.Popen([sys.executable, "-B", "-c", _IDENTITY_CHILD, str(REPO / "core"),
                                  str(new_release / "repo")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        children.append(child)
        assert child.stdout.readline().strip() == "ready"
        return 0
    monkeypatch.setattr(kernelgod, "_switch_and_restart", switch_and_restart)
    try:
        assert kernelgod.cmd_update(UPDATE_ARGS) == 0
        assert not (kghome / "releases" / names[0]).exists() and module.stat().st_nlink == 1
        out, _err = children[0].communicate("go\n", timeout=60)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()
    assert out.strip() == "known"


def test_an_install_takes_the_update_lock_and_refuses_while_an_update_or_a_prune_holds_it(tmp_path, kghome,
                                                                                          monkeypatch):
    """An install and an update at once would each switch `current` under the other, and a prune could remove the
    release an install reuses before it switches to it, so the install holds the update's lock to its end."""
    monkeypatch.delenv("KG_EPHEMERAL", raising=False)
    lock = kernelgod.update_lock()
    try:
        with pytest.raises(installer.Refused, match="nothing was installed"):
            installer.hold_update_lock(kghome)
    finally:
        os.close(lock)
    fresh, calls = tmp_path / "fresh", []

    def lock_free(home):
        try:
            os.close(installer.hold_update_lock(home))
        except installer.Refused:
            return False
        return True

    def install(a, home, cfg, t_start):
        calls.append(lock_free(home))
        return 0
    monkeypatch.setattr(installer, "install", install)
    argv = ["--bundle", "x", "--home", str(fresh)]
    assert installer.main(argv) == 0 and calls == [False]   # the install ran under the lock
    assert lock_free(fresh)                                 # and main let it go
    fd = installer.hold_update_lock(fresh)
    try:
        with pytest.raises(installer.Refused, match="nothing was installed"):
            installer.main(argv)
    finally:
        os.close(fd)
    assert calls == [False]


def test_an_upgrade_keeps_the_endpoint_key_an_older_release_s_serve_made(tmp_path, monkeypatch):
    """Saved records hold KernelBox endpoints digested with the key, so the install's own key file starts as a copy
    of the one an older serve made in ~/.config/kernelscope, and is never replaced once it exists."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    cfg = installer.config_dir()
    old = tmp_path / ".config/kernelscope" / installer.ENDPOINT_KEY_FILE
    old.parent.mkdir(parents=True)
    old.write_bytes(b"o" * 32)
    old.chmod(0o600)
    assert "is copied to" in installer.carry_endpoint_key(cfg)
    new = cfg / installer.ENDPOINT_KEY_FILE
    assert new.read_bytes() == b"o" * 32 and new.stat().st_mode & 0o777 == 0o600 and old.is_file()
    new.write_bytes(b"n" * 32)
    assert installer.carry_endpoint_key(cfg) is None and new.read_bytes() == b"n" * 32
    # XDG_CONFIG_HOME moves the old key as saved_endpoint.key_path reads it
    new.unlink()
    xdg = tmp_path / "xdg/kernelscope" / installer.ENDPOINT_KEY_FILE
    xdg.parent.mkdir(parents=True)
    xdg.write_bytes(b"x" * 32)
    assert installer.carry_endpoint_key(cfg, {"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    assert new.read_bytes() == b"x" * 32
