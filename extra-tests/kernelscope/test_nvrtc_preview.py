"""The NVRTC preview (lineinfo_split/nvrtc_preview.py): which sources may take one, and that nvcc's view
replaces a preview it disagrees with and turns the kernel's preview off. No CUDA is needed: a fake toolkit
tree stands for the include directories, and an in-process compiler stands for NVRTC."""
from __future__ import annotations

import os
import struct
import sys
import threading

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
for p in ("core", "studio/kerneltools/python", "studio/kernelscope/src"):
    sys.path.insert(0, os.path.join(ROOT, p))

from lineinfo_split import nvrtc_path, nvrtc_preview  # noqa: E402
from lineinfo_split import nvtools_compile  # noqa: E402
# imported before any test patches nvtools_compile.tool_path: nvtools binds that name on import, and an import under
# the patch kept the fake toolkit's nvcc for the real builds below
from lineinfo_split import nvtools  # noqa: E402,F401


def _cubin(code: bytes) -> bytes:
    """A minimal ELF64 image with one function, ``.text.k``, holding ``code``."""
    names = b"\0.shstrtab\0.text.k\0"
    body = names + code
    shoff = 64 + len(body)
    shdr = struct.Struct("<IIQQQQIIQQ")
    headers = (shdr.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
               + shdr.pack(1, 3, 0, 0, 64, len(names), 0, 0, 1, 0)
               + shdr.pack(11, 1, 6, 0, 64 + len(names), len(code), 0, 0, 16, 0))
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    head = ident + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 1)
    return head + body + headers


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """A serve's work dir with one kernel ``k``, and a toolkit whose include dir holds cuda_bf16.h."""
    top = tmp_path / "cuda"
    inc = top / "targets" / "x86_64-linux" / "include"
    (inc / "cccl" / "cuda" / "std").mkdir(parents=True)
    (inc / "cuda_bf16.h").write_text("// bf16\n")
    (inc / "cccl" / "cuda" / "std" / "cstdint").write_text("// cstdint\n")
    (top / "bin").mkdir()
    (top / "bin" / "nvcc").write_text("")
    monkeypatch.setattr(nvtools_compile, "tool_path", lambda name: str(top / "bin" / name))
    monkeypatch.setenv(nvrtc_path.PREVIEW_ENV, "on")          # off by default: these tests are of the preview
    monkeypatch.delenv(nvrtc_path.ENV_VAR, raising=False)
    work = tmp_path / "work"
    (work / "k").mkdir(parents=True)
    nvrtc_path.serve_root(str(work))
    yield work / "k"
    nvrtc_path.serve_root(None)
    nvrtc_path._in_process = None


def _use_compiler(fn):
    """NVRTC stands in as ``fn(src, filename, opts) -> reply`` (nvrtc_path's in-process compiler, set
    directly: naming it needs the NVRTC library, which this test does without)."""
    nvrtc_path._in_process = fn


KERNEL = 'extern "C" __global__ void k(float* y) { y[threadIdx.x] = 2.0f; }\n'


def _plan(kdir, head: str):
    src = kdir / "split.cu"
    src.write_text(head + KERNEL)
    return nvrtc_path.preview_plan(str(src), "/link/k.cu", opt="-O3", extra=["-Xptxas", "-O3"])


def test_a_preview_takes_toolkit_headers_and_reads_them_from_their_directories(serve):
    plan, why = _plan(serve, "#include <cuda_bf16.h>\n#include <cuda/std/cstdint>  // types\n")
    assert why is None and plan.filename == "/link/k.cu"
    dirs = [o.split("=", 1)[1] for o in plan.opts if o.startswith("--include-path=")]
    assert [os.path.basename(d) for d in dirs] == ["include", "cccl"]
    assert all(os.path.isdir(d) for d in dirs)


@pytest.mark.parametrize("layout", ["deb", "wheel"])
def test_the_toolkit_directories_suit_both_jails(tmp_path, layout):
    """A deb toolkit's include is a link to its targets folder, a wheel-built one's (Modal's) a folder of
    its own; either way the preview names ``<top>/include`` without ``..``, which the chroot jail of a
    kernel without Landlock refuses, and which is the folder that jail copies."""
    from kerneltools import include_jail
    top = tmp_path / "cuda"
    real = top / ("targets/x86_64-linux/include" if layout == "deb" else "include")
    (real / "cccl").mkdir(parents=True)
    (real / "cuda_runtime.h").write_text("// runtime\n")
    if layout == "deb":
        (top / "include").symlink_to("targets/x86_64-linux/include")
    (top / "bin").mkdir()
    nvcc = top / "bin" / "nvcc"
    nvcc.write_text("")
    dirs = nvrtc_path.toolkit_include_dirs(str(nvcc))
    assert dirs == (str(top / "include"), str(top / "include" / "cccl"))
    for d in dirs:
        assert include_jail._chroot_include_path(d) == d


@pytest.mark.parametrize("head, said", [
    ('#include "cuda_bf16.h"\n', "includes a file"),            # nvcc would look beside the source first
    ("#include <stdio.h>\n", "includes a file"),                # no toolkit header
    ("#include <../include/cuda_bf16.h>\n", "includes a file"),
    ("#define H <cuda_bf16.h>\n#include H\n", "includes a file"),
    ("int main() { return 0; }\n", "host code"),
])
def test_a_preview_refuses_what_is_not_a_toolkit_header_or_device_code(serve, head, said):
    plan, why = _plan(serve, head)
    assert plan is None and said in why


def test_a_header_beside_the_source_is_not_taken_for_the_toolkits(serve):
    (serve / "cuda_bf16.h").write_text("// mine\n")
    plan, why = _plan(serve, "#include <cuda_bf16.h>\n")
    assert plan is None and "cuda_bf16.h" in why


def _preview(serve, nvrtc_code: bytes, rows):
    """Run a preview whose NVRTC makes ``nvrtc_code`` and whose view has ``rows`` -> (preview, view
    published or None)."""
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    _use_compiler(
        lambda s, f, o: {"rc": 0, "log": "", "code": nvrtc_code, "is_cubin": True, "ptx": None})
    shown = threading.Event()
    box = {}

    def publish(view):
        box["view"] = view
        shown.set()
    pv = nvrtc_preview.Preview(str(src), str(serve), arch="sm_100a", extra=[],
                               cancel=None, publish=publish,
                               make_view=lambda tree, cubin: {"functions": {"k": dict(rows)}, "files": []})
    tree = object()
    pv.start(tree, str(src), "/link/k.cu")
    assert shown.wait(10)
    return pv, tree, box["view"]


def _nvcc_view(serve, code: bytes, rows):
    path = serve / "split.cubin"
    path.write_bytes(_cubin(code))
    return {"functions": {"k": dict(rows, orig_insns=["nvcc's own"], ptx_insns=["nvcc's own"])}, "files": []}, \
        str(path)


ROWS = {"split_insns": [{"sass": "FMUL R0, R0, 2", "file": "k.cu", "line": 2}], "flow": {"n": 1}}


def test_a_preview_nvcc_agrees_with_is_confirmed(serve):
    pv, tree, view = _preview(serve, _cubin(b"\x01" * 16), ROWS)
    assert view["preview"]["compiler"] == "nvrtc"
    assert view["partial"]["sections_omitted"] == ["orig_insns", "ptx_insns", "flow", "latency", "split_insns"]
    art, cubin = _nvcc_view(serve, b"\x01" * 16, ROWS)
    pv.check(tree, art, cubin)
    assert art["preview_check"] == {"same": True}
    assert nvrtc_path.preview_off(str(serve)) is None
    assert not list(serve.glob("split.preview.*.cubin"))      # each build's own file, gone once checked


def _framed(*files):
    return {"split_insns": [{"sass": "SHFL.BFLY", "file": "k.cu", "line": 2, "part": 1,
                             "inline_frames": [{"file": f, "line": 9} for f in files],
                             **({"deep_file": files[0], "deep_line": 9} if files else {})}], "flow": {"n": 1}}


def test_toolkit_header_frames_only_nvcc_names_still_confirm_the_preview(serve):
    # NVRTC's line table names no frame inside a toolkit header, and nvcc's view brings its rows anyway
    pv, tree, _view = _preview(serve, _cubin(b"\x01" * 16), _framed())
    art, cubin = _nvcc_view(serve, b"\x01" * 16, _framed("sm_30_intrinsics.hpp"))
    art["files"] = [{"path": "k.cu"}]
    _view["files"] = [{"path": "k.cu"}]
    pv.check(tree, art, cubin)
    assert art["preview_check"] == {"same": True}


def test_a_header_call_whose_chain_is_the_row_itself_confirms_the_preview(serve):
    pv, tree, _view = _preview(serve, _cubin(b"\x01" * 16), _framed())
    art, cubin = _nvcc_view(serve, b"\x01" * 16, _framed("device_atomic_functions.hpp"))
    art["functions"]["k"]["split_insns"][0]["inline_frames"].append({"file": "k.cu", "line": 2})
    art["files"] = _view["files"] = [{"path": "k.cu"}]
    pv.check(tree, art, cubin)
    assert art["preview_check"] == {"same": True}


def test_another_frame_in_the_project_replaces_the_preview(serve):
    pv, tree, _view = _preview(serve, _cubin(b"\x01" * 16), _framed())
    art, cubin = _nvcc_view(serve, b"\x01" * 16, _framed("k.cu"))
    art["files"] = [{"path": "k.cu"}]
    _view["files"] = [{"path": "k.cu"}]
    pv.check(tree, art, cubin)
    assert art["preview_check"]["same"] is False and "split_insns" in art["preview_check"]["why"]


def test_other_code_bytes_replace_the_preview_and_turn_it_off(serve):
    pv, tree, _view = _preview(serve, _cubin(b"\x01" * 16), ROWS)
    art, cubin = _nvcc_view(serve, b"\x02" * 16, ROWS)
    pv.check(tree, art, cubin)
    assert art["preview_check"]["same"] is False and "code bytes" in art["preview_check"]["why"]
    off = nvrtc_path.preview_refusal(str(serve / "k.cu"))
    assert off and "code bytes" in off
    assert not nvrtc_preview.wanted(str(serve / "k.cu"))


def test_another_source_line_replaces_the_preview(serve):
    pv, tree, _view = _preview(serve, _cubin(b"\x01" * 16), ROWS)
    moved = {"split_insns": [{"sass": "FMUL R0, R0, 2", "file": "k.cu", "line": 3}], "flow": {"n": 1}}
    art, cubin = _nvcc_view(serve, b"\x01" * 16, moved)
    pv.check(tree, art, cubin)
    check = art["preview_check"]
    assert check["same"] is False and "split_insns of k" in check["why"] and "row 0" in check["why"]
    assert nvrtc_path.preview_off(str(serve))


def test_a_later_trial_is_never_compared_with_the_previewed_tree(serve):
    pv, _tree, _view = _preview(serve, _cubin(b"\x01" * 16), ROWS)
    art, cubin = _nvcc_view(serve, b"\x01" * 16, ROWS)
    pv.check(object(), art, cubin)
    assert art["preview_check"]["same"] is False
    assert nvrtc_path.preview_off(str(serve)) is None       # not the preview's fault


def test_a_preview_later_than_nvccs_view_is_not_shown(serve):
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    gate = threading.Event()

    def slow(s, f, o):
        gate.wait(10)
        return {"rc": 0, "log": "", "code": _cubin(b"\x01" * 16), "is_cubin": True, "ptx": None}
    _use_compiler(slow)
    shown = []
    pv = nvrtc_preview.Preview(str(src), str(serve), arch="sm_100a", extra=[],
                               cancel=None, publish=shown.append,
                               make_view=lambda tree, cubin: {"functions": {}, "files": []})
    pv.start(object(), str(src), "/link/k.cu")
    pv.stop()                                   # nvcc's split compiled first
    gate.set()
    art, cubin = _nvcc_view(serve, b"\x01" * 16, ROWS)
    pv.check(object(), art, cubin)
    threading.Event().wait(0.3)
    assert shown == [] and "preview_check" not in art


def test_a_failed_nvrtc_compile_turns_the_preview_off(serve):
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    done = threading.Event()

    def failing(s, f, o):
        done.set()
        return {"rc": 6, "log": "\nk.cu(2): error: identifier \"x\" is undefined\n", "code": b"",
                "is_cubin": False, "ptx": None}
    _use_compiler(failing)
    pv = nvrtc_preview.Preview(str(src), str(serve), arch="sm_100a", extra=[],
                               cancel=None, publish=lambda v: None, make_view=lambda t, c: {})
    tree = object()
    pv.start(tree, str(src), "/link/k.cu")
    assert done.wait(10)
    threading.Event().wait(0.2)
    assert nvrtc_path.preview_off(str(serve)) is None     # nvcc has not compiled the tree yet
    art, cubin = _nvcc_view(serve, b"\x01" * 16, ROWS)
    pv.check(tree, art, cubin)
    assert "identifier" in nvrtc_path.preview_off(str(serve))


def test_a_failure_after_nvccs_view_of_the_tree_turns_the_preview_off(serve):
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    gate = threading.Event()

    def failing(s, f, o):
        gate.wait(10)
        return {"rc": 6, "log": "k.cu(2): error: something NVRTC alone rejects\n", "code": b"",
                "is_cubin": False, "ptx": None}
    _use_compiler(failing)
    pv = nvrtc_preview.Preview(str(src), str(serve), arch="sm_100a", extra=[],
                               cancel=None, publish=lambda v: None, make_view=lambda t, c: {})
    tree = object()
    pv.start(tree, str(src), "/link/k.cu")
    art, cubin = _nvcc_view(serve, b"\x01" * 16, ROWS)
    pv.check(tree, art, cubin)                  # nvcc's split compiled first
    gate.set()
    for _ in range(100):
        if nvrtc_path.preview_off(str(serve)):
            break
        threading.Event().wait(0.02)
    assert "alone rejects" in nvrtc_path.preview_off(str(serve))


def test_a_typo_neither_compiler_takes_leaves_the_preview_on(serve):
    """A person's typo fails NVRTC and nvcc alike: nvcc's view of the tree never comes, and a later
    edit still shows a preview."""
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    done = threading.Event()

    def failing(s, f, o):
        done.set()
        return {"rc": 6, "log": "k.cu(2): error: identifier \"y\" is undefined\n", "code": b"",
                "is_cubin": False, "ptx": None}
    _use_compiler(failing)
    pv = nvrtc_preview.Preview(str(src), str(serve), arch="sm_100a", extra=[],
                               cancel=None, publish=lambda v: None, make_view=lambda t, c: {})
    pv.start(object(), str(src), "/link/k.cu")
    assert done.wait(10)
    threading.Event().wait(0.2)
    assert nvrtc_path.preview_off(str(serve)) is None and nvrtc_preview.wanted(str(src))


def test_the_preview_is_off_unless_the_operator_turns_it_on(serve, monkeypatch):
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    monkeypatch.delenv(nvrtc_path.PREVIEW_ENV)
    assert not nvrtc_preview.wanted(str(src))
    assert "turns it on" in nvrtc_path.preview_refusal(str(src))
    for value in ("on", "1", "yes", "true", " On "):
        monkeypatch.setenv(nvrtc_path.PREVIEW_ENV, value)
        assert nvrtc_preview.wanted(str(src)), value
    for value in ("off", "0", "no", "false", "", "maybe"):
        monkeypatch.setenv(nvrtc_path.PREVIEW_ENV, value)
        assert not nvrtc_preview.wanted(str(src)), value
    monkeypatch.setenv(nvrtc_path.PREVIEW_ENV, "on")
    (serve / "launch_spec.json").write_text('{"build": {"compiler": "nvcc"}}')
    assert not nvrtc_preview.wanted(str(src))


def test_left_off_the_preview_asks_nothing_of_nvrtc_or_the_kernel(serve, monkeypatch):
    """The default: the switch is read first, so a build asks no NVRTC, no kernel record and no plan."""
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    monkeypatch.delenv(nvrtc_path.PREVIEW_ENV)

    def asked(*a, **k):
        raise AssertionError("a preview that is off asked for this")
    for name in ("unavailable_reason", "_kernel_dir", "_kernel_choice", "preview_off", "plan", "compile_preview",
                 "preview_plan"):
        monkeypatch.setattr(nvrtc_path, name, asked)
    assert not nvrtc_preview.wanted(str(src))


def test_a_source_that_includes_nothing_compiles_with_nvrtc_already(serve):
    src = serve / "k.cu"
    src.write_text(KERNEL)
    assert not nvrtc_preview.wanted(str(src))


def _preview_cubins(serve):
    return list(serve.glob(nvrtc_preview.CUBIN_PREFIX + "*.cubin"))


def test_a_later_trial_removes_the_previewed_cubin(serve):
    pv, _tree, _view = _preview(serve, _cubin(b"\x01" * 16), ROWS)
    assert _preview_cubins(serve)
    art, cubin = _nvcc_view(serve, b"\x01" * 16, ROWS)
    pv.check(object(), art, cubin)
    assert art["preview_check"]["same"] is False and not _preview_cubins(serve)


def test_a_build_that_ends_without_nvccs_view_removes_its_previews_cubin(serve):
    """Cancelled, failed, or no split tree compiled: check never runs, and the build's end removes the
    cubin (pipeline.build_artifact closes the preview)."""
    pv, _tree, _view = _preview(serve, _cubin(b"\x01" * 16), ROWS)
    assert _preview_cubins(serve)
    pv.close()
    assert not _preview_cubins(serve)


def test_a_preview_still_compiling_when_its_build_ends_is_never_shown(serve):
    src = serve / "k.cu"
    src.write_text("#include <cuda_bf16.h>\n" + KERNEL)
    gate, ran = threading.Event(), threading.Event()

    def slow(s, f, o):
        gate.wait(10)
        ran.set()
        return {"rc": 0, "log": "", "code": _cubin(b"\x01" * 16), "is_cubin": True, "ptx": None}
    _use_compiler(slow)
    shown = []
    pv = nvrtc_preview.Preview(str(src), str(serve), arch="sm_100a", extra=[], cancel=None,
                               publish=shown.append, make_view=lambda tree, cubin: {"functions": {}, "files": []})
    pv.start(object(), str(src), "/link/k.cu")
    pv.close()
    gate.set()
    assert ran.wait(10)
    threading.Event().wait(0.3)
    assert shown == [] and not _preview_cubins(serve)


def test_a_preview_cubin_is_never_saved_to_the_cloud():
    import importlib.util
    path = os.path.join(ROOT, "studio", "cloud", "persist.py")
    spec = importlib.util.spec_from_file_location("cloud_persist_for_preview_test", path)
    persist = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(persist)
    left = nvrtc_preview.CUBIN_PREFIX + "0123456789ab.cubin"
    assert persist.classify("work/k/" + left) == "skip"            # a single-file build's directory
    assert persist.classify("work/k/build/" + left) == "skip"
    assert persist.classify("work/k/k.cubin") == "essential"       # the kernel's own cubin still is


def test_each_view_names_itself_and_the_upgrade_never_compares_a_preview(tmp_path):
    """The page adopts the upgrade's verdict in place only over the view the serve compared with the
    verified artifact (webui/app.js adoptVerdict): each published view carries its own id, and NVRTC's
    preview is never the view compared."""
    from types import SimpleNamespace
    from lineinfo_split.serve import recompile_persist, recompile_phased
    cfg = SimpleNamespace(data_dir=str(tmp_path), workdir=str(tmp_path))
    entry = {}
    publish = recompile_phased._parts_publisher(cfg, {"name": "k"}, entry, "pending")
    rows = {"k": {"split_insns": [{"sass": "MOV R2, 42"}]}}
    publish({"functions": rows, "files": [], "parts": [], "kernel": "k", "arch": "sm_100a",
             "partial": {"functions": ["k"], "sections_omitted": list(nvrtc_preview.TAKEN)},
             "preview": {"compiler": "nvrtc"}})
    preview = entry["views"]["parts"]
    whole = {"functions": {"k": {"split_insns": [{"sass": "MOV R2, 7"}]}}, "files": [], "parts": [],
             "kernel": "k", "arch": "sm_100a"}
    publish(dict(whole))
    nvcc = entry["views"]["parts"]
    assert preview["view_id"] and nvcc["view_id"] and preview["view_id"] != nvcc["view_id"]
    assert recompile_persist._panes_unchanged(nvcc, whole) is True
    assert recompile_persist._panes_unchanged(preview, whole) is None
    unmarked_partial = {k: v for k, v in preview.items() if k != "partial"}   # the preview mark alone suffices
    assert recompile_persist._panes_unchanged(unmarked_partial, whole) is None


def test_a_build_that_published_a_preview_claims_no_unchanged_panes(tmp_path):
    """A page that predates panes_unchanged_view (a tab left open across a deploy) adopts panes_unchanged over
    whatever parts view it holds, NVRTC's preview too: a build that published a
    preview claims neither, so its panes come whole and every page replaces its rows."""
    from types import SimpleNamespace
    from lineinfo_split.serve import recompile_persist, recompile_phased
    cfg = SimpleNamespace(data_dir=str(tmp_path), workdir=str(tmp_path))
    whole = {"functions": {"k": {"split_insns": [{"sass": "MOV R2, 7"}]}}, "files": [], "parts": [],
             "kernel": "k", "arch": "sm_100a"}
    plain = {}
    recompile_phased._parts_publisher(cfg, {"name": "k"}, plain, "pending")(dict(whole))
    assert not plain["views"].get("preview_published")
    nvcc = plain["views"]["parts"]
    assert recompile_persist._panes_verdict(nvcc, whole, False) == (True, nvcc["view_id"])
    shown = {}
    publish = recompile_phased._parts_publisher(cfg, {"name": "k"}, shown, "pending")
    publish({"functions": {"k": {"split_insns": [{"sass": "MOV R2, 42"}]}}, "files": [], "parts": [], "kernel": "k",
             "arch": "sm_100a", "partial": {"functions": ["k"], "sections_omitted": list(nvrtc_preview.TAKEN)},
             "preview": {"compiler": "nvrtc"}})
    publish(dict(whole))
    assert shown["views"]["preview_published"] is True
    assert recompile_persist._panes_verdict(shown["views"]["parts"], whole, True) == (None, None)


SPLITS = ('#include <cuda_fp16.h>\n'
          'extern "C" __global__ void k(int* y, const int* x, const __half* h) {\n'
          '    int i = threadIdx.x + blockIdx.x * blockDim.x;\n'
          '    y[i] = x[i] * 0x1234567 + (int)__half2float(h[i]) * 3;\n'
          '}\n')


def _real_build(tmp_path, monkeypatch, switch):
    """A real split build of a kernel that takes a preview, with ``switch`` as KSCOPE_NVRTC_PREVIEW (None:
    unset) -> (Previews made, NVRTC compiles of a preview, cubins the build listed, views published)."""
    import shutil
    if shutil.which("nvcc") is None:
        pytest.skip("a real split build needs nvcc")
    from lineinfo_split import pipeline
    work = tmp_path / "work"
    (work / "k").mkdir(parents=True)
    src = work / "k" / "k.cu"
    src.write_text(SPLITS)
    if switch is None:
        monkeypatch.delenv(nvrtc_path.PREVIEW_ENV, raising=False)
    else:
        monkeypatch.setenv(nvrtc_path.PREVIEW_ENV, switch)
    made, compiled, listed, views = [], [], [], []

    class Counted(nvrtc_preview.Preview):
        def __init__(self, *a, **k):
            made.append(1)
            super().__init__(*a, **k)
    monkeypatch.setattr(nvrtc_preview, "Preview", Counted)
    real_compile, real_view = nvrtc_path.compile_preview, pipeline._parts_view_artifact
    monkeypatch.setattr(nvrtc_path, "compile_preview",
                        lambda *a, **k: (compiled.append(1), real_compile(*a, **k))[1])
    monkeypatch.setattr(pipeline, "_parts_view_artifact",
                        lambda tree, cubin, *a, **k: (listed.append(os.path.basename(cubin)),
                                                      real_view(tree, cubin, *a, **k))[1])
    nvrtc_path.serve_root(str(work))
    try:
        pipeline.build_artifact(str(src), arch="sm_120a", workdir=str(work / "k"), on_parts_view=views.append,
                                preview=True)
    finally:
        nvrtc_path.serve_root(None)
    return made, compiled, listed, views, work


def test_a_real_build_with_the_preview_left_off_starts_no_nvrtc_work_and_lists_no_nvrtc_cubin(tmp_path, monkeypatch):
    """The measured cost of the preview was its listing, which held one of the box's nvdisasm slots while nvcc's
    listing waited (docs/perf/EDIT_LOOP.md section 15). Left off, as by default, a build makes no Preview, compiles
    nothing with NVRTC and lists only nvcc's cubins."""
    made, compiled, listed, views, work = _real_build(tmp_path, monkeypatch, None)
    assert made == [] and compiled == []
    assert listed and not [c for c in listed if c.startswith(nvrtc_preview.CUBIN_PREFIX)]
    assert views and not [v for v in views if v.get("preview")]
    assert not list(work.rglob(nvrtc_preview.CUBIN_PREFIX + "*"))


def test_a_real_build_with_the_preview_on_compiles_it_with_nvrtc(tmp_path, monkeypatch):
    if nvrtc_path.unavailable_reason():
        pytest.skip("this host has no NVRTC: " + nvrtc_path.unavailable_reason())
    made, compiled, _listed, _views, work = _real_build(tmp_path, monkeypatch, "on")
    assert made == [1] and compiled == [1]
    assert not list(work.rglob(nvrtc_preview.CUBIN_PREFIX + "*"))      # removed when the build ended
