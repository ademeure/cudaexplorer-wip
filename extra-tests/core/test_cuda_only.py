"""The CUDA-only boundary for Vera Rubin (sm_107a): every entry point reachable without a server or a
build refuses with the one sentence in rsi_core.distribution, and a cubin whose ELF header was changed
still counts as built for the target its notes record: ptxas's target in .note.nv.tkinfo, else the
virtual SM in .note.nv.cuinfo.

The cubins are the tracked sm_120a demo, with the notes or the header rewritten by the test, so no
code for the CUDA-only target is needed here.
"""
from __future__ import annotations

import importlib.util
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi_core.distribution import CUDA_ONLY_REASON, advanced_refusal, cuda_only
from rsi_core.edit_suspension import SuspendedEditError, cubin_sm, cuinfo_sm, refuse_changed_cubin, tkinfo_sms

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "studio/kernelscope/demos/starting/triton_dsl/sm_120a/bundle/kernel.cubin"

SPELLINGS = ["sm_107a", "SM_107A", "sm107a", "SM107", "sm_107", "sm_107f", "compute_107",
             "compute_107a", "107", "107a", " 107 ", 107, "0107", "sm_0107a", "sm_107a\n"]
SIBLINGS = ["sm_100a", "sm_100f", "sm_103a", "sm_101a", "sm_110a", "sm_120a", "sm_121a", "sm_10",
            "sm_17", "sm_1070", "lto_107a", "sm_107af", "sm-107a", "Vera Rubin", None, 107.0]


def _note_sm_offset(data: bytes) -> int:
    """Where .note.nv.cuinfo keeps its virtual SM: two bytes into the note's description."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3a)
    stroff, = struct.unpack_from("<Q", data, shoff + shstrndx * shentsize + 24)
    for i in range(shnum):
        at = shoff + i * shentsize
        name, = struct.unpack_from("<I", data, at)
        if data[stroff + name:].startswith(b".note.nv.cuinfo\0"):
            off, = struct.unpack_from("<Q", data, at + 24)
            namesz, = struct.unpack_from("<I", data, off)
            return off + 12 + ((namesz + 3) & ~3) + 2
    raise AssertionError("the demo cubin has no .note.nv.cuinfo")


@pytest.fixture(scope="module")
def cubins():
    """The demo (sm_120a) and four rewrites of it: ``header``, its header changed to 107; ``noted``,
    both notes changed to 107 (code ptxas built for sm_107a whose header was then relabelled sm_120);
    ``untold``, only cuinfo changed to 107 and tkinfo's name changed, so no note names ptxas's target;
    and ``older_ptx``, only cuinfo changed to 107, which is what nvcc writes for real sm_120 code
    built from compute_107 PTX."""
    plain = DEMO.read_bytes()
    assert plain[8] >= 8, "the demo is expected to use the CUDA 13 ELF layout (SM in e_flags byte 1)"
    assert plain.count(b"-arch sm_120a") == 1
    header = bytearray(plain)
    header[0x31] = 107
    older_ptx = bytearray(plain)
    struct.pack_into("<H", older_ptx, _note_sm_offset(plain), 107)
    noted = bytes(older_ptx).replace(b"-arch sm_120a", b"-arch sm_107a")
    untold = bytes(older_ptx).replace(b".note.nv.tkinfo\0", b".note.nv.tkinfX\0")
    return SimpleNamespace(plain=plain, header=bytes(header), noted=noted, untold=untold,
                           older_ptx=bytes(older_ptx))


@pytest.mark.parametrize("target", SPELLINGS)
def test_every_spelling_of_the_target_gets_the_one_sentence(target):
    assert cuda_only(target)
    assert advanced_refusal("sm_120a", target) == CUDA_ONLY_REASON


@pytest.mark.parametrize("target", SIBLINGS)
def test_other_targets_are_not_refused(target):
    assert not cuda_only(target)
    assert advanced_refusal(target) is None


def _rust_reason(path: str) -> str:
    """The CUDA_ONLY_REASON literal of a Rust source, with its line continuations joined as Rust does."""
    text = (ROOT / path).read_text()
    literal = re.search(r'CUDA_ONLY_REASON: &str = "((?:[^"\\]|\\.)*)";', text, re.S)
    assert literal, f"{path} has no CUDA_ONLY_REASON"
    return re.sub(r"\\\n\s*", "", literal[1])


@pytest.mark.parametrize("path", ["cudaparsers/src/suspended.rs", "sass-isa/sched_rs/crates/sass-ir/src/lib.rs"])
def test_rust_tools_carry_the_same_sentence(path):
    assert _rust_reason(path) == CUDA_ONLY_REASON   # their own tests check which spellings reach it


def test_the_toolchain_note_outranks_a_changed_header(cubins):
    assert (cubin_sm(cubins.plain), cuinfo_sm(cubins.plain), tkinfo_sms(cubins.plain)) == (120, 120, [120])
    assert cubin_sm(cubins.header) == 107
    assert (cubin_sm(cubins.noted), cuinfo_sm(cubins.noted), tkinfo_sms(cubins.noted)) == (107, 107, [107])
    assert (cubin_sm(cubins.untold), tkinfo_sms(cubins.untold)) == (107, [])  # cuinfo decides without tkinfo


def test_code_built_from_the_targets_ptx_for_another_target_is_that_target(cubins):
    """nvcc -gencode arch=compute_107,code=sm_120 builds real sm_120 code whose cuinfo says 107."""
    older = cubins.older_ptx
    assert (cubin_sm(older), cuinfo_sm(older), tkinfo_sms(older)) == (120, 107, [120])
    refuse_changed_cubin(older, older[:-1] + bytes([older[-1] ^ 1]))


def _note(owner: bytes, kind: int, desc: bytes) -> bytes:
    pad = lambda b: b + bytes(-len(b) % 4)
    return struct.pack("<III", len(owner), len(desc), kind) + pad(owner) + pad(desc)


def _image(header_sm: int, notes: bytes, section: bytes = b".note.nv.cuinfo", *more) -> bytes:
    """An ELF64 image (CUDA 13 layout) with the null section, .shstrtab, a note section (SHT_NOTE) named
    ``section`` holding ``notes``, and one more for each further ``(name, notes)`` pair in ``more``."""
    sections = [(section, notes), *more]
    names = b"\0.shstrtab\0" + b"".join(name + b"\0" for name, _ in sections)
    head = bytearray(64)
    head[:6], head[8], head[0x31] = b"\x7fELF\x02\x01", 8, header_sm
    rows, at, name_at, body = [(0, 0, 0, 0), (1, 3, 64, len(names))], 64 + len(names), 11, b""
    for name, data in sections:
        rows.append((name_at, 7, at + len(body), len(data)))
        name_at, body = name_at + len(name) + 1, body + data
    shoff = at + len(body) + (-(at + len(body)) % 8)
    struct.pack_into("<Q", head, 0x28, shoff)
    struct.pack_into("<HHH", head, 0x3a, 64, len(rows), 1)
    table = b"".join(struct.pack("<IIQQQQIIQQ", name, kind, 0, 0, off, size, 0, 0, 0, 0)
                     for name, kind, off, size in rows)
    return (bytes(head) + names + body).ljust(shoff, b"\0") + table


def _tkinfo(options: bytes, object_name: bytes = b"") -> bytes:
    """NVIDIA's tkinfo note as ptxas lays it out: six u32 fields (the second the object name's offset and
    the sixth the options' offset into the strings that follow), then the strings."""
    strings = b"\0ptxas\0" + options + b"\0" + object_name + b"\0"
    return _note(b"NVIDIA Corp\0", 2000, struct.pack("<6I", 2, 8 + len(options), 1, 0, 0, 7) + strings)


def _cuinfo(sm: int) -> bytes:
    return _note(b"NVIDIA Corp\0", 1000, struct.pack("<HHHH", 2, sm, 0x87, 0))


def test_the_note_reader_finds_nvidias_note_and_only_it():
    assert cubin_sm(_image(120, _cuinfo(107))) == 107
    for before in (_note(b"other\0", 7, b"12345"), _cuinfo(120), _cuinfo(0)):
        assert cubin_sm(_image(120, before + _cuinfo(107))) == 107
    desc = struct.pack("<HHHH", 2, 107, 0x87, 0)
    for notes in (_cuinfo(100), _note(b"other\0", 1000, desc), _note(b"NVIDIA Corp\0", 99, desc),
                  _note(b"NVIDIA Corp\0", 1000, b""), _cuinfo(107)[:20]):
        assert cubin_sm(_image(120, notes)) == 120
    broken = bytearray(_image(120, _cuinfo(107)))
    struct.pack_into("<Q", broken, 0x28, 2**64 - 1)                   # a section table past any address
    assert cubin_sm(bytes(broken)) == 120


@pytest.mark.parametrize("options, built", [
    (b"-v  -lineinfo  -arch sm_107a ", [107]), (b"-arch=sm_107f", [107]), (b"--gpu-name sm_107", [107]),
    (b"-arch\tsm_107a", [107]), (b"-v\x0b-arch sm_107a", [107]), (b"-arch sm_107a -arch sm_120a", [120]),
    (b"-v  -lineinfo  -arch sm_120 ", [120]), (b"-v -O3", []), (b"-archsm_107a", []), (b"x-arch sm_107a", []),
    (b"-arch sm_120foo", []), (b"-arch==sm_120", []), (b"-arch sm_4294967296", []), (b"-arch sm_120 -arch", []),
    (b"-arch sm_" + b"9" * 5000, [])])
def test_ptxas_target_is_read_from_the_tkinfo_options(options, built):
    """The same cases as cudaparsers' ptxas_target_decides_over_the_virtual_sm: the cuinfo note says 107,
    so only a well-formed ptxas target in tkinfo makes the code another target's."""
    image = _image(120, _cuinfo(107), b".note.nv.cuinfo", (b".note.nv.tkinfo", _tkinfo(options)))
    assert tkinfo_sms(image) == built
    assert cubin_sm(image) == (built or [107])[0]


def test_every_tkinfo_section_counts_and_only_its_options_are_read():
    tk = lambda *notes: (b".note.nv.tkinfo", b"".join(notes))
    two_sections = _image(120, _cuinfo(120), b".note.nv.cuinfo",
                          tk(_tkinfo(b"-arch sm_120")), tk(_tkinfo(b"-arch sm_107a")))
    assert (tkinfo_sms(two_sections), cubin_sm(two_sections)) == ([120, 107], 107)
    decoy = _image(120, _tkinfo(b"-arch sm_107a", b"object -arch sm_120"), b".note.nv.tkinfo")
    assert (tkinfo_sms(decoy), cubin_sm(decoy)) == ([107], 107)
    other = _image(120, _note(b"other\0", 2000, _tkinfo(b"-arch sm_107a")[24:]), b".note.nv.tkinfo")
    assert tkinfo_sms(other) == []
    past = bytearray(_tkinfo(b"-arch sm_107a"))
    struct.pack_into("<I", past, 24 + 20, 1000)                                 # options offset past the strings
    assert tkinfo_sms(_image(120, bytes(past), b".note.nv.tkinfo")) == []


@pytest.mark.parametrize("field, value", [(4, 0), (4, 8), (32, 2**64 - 1)])     # SHT_NULL, SHT_NOBITS, past the image
def test_a_tkinfo_section_without_bytes_is_not_read(field, value):
    tk = (b".note.nv.tkinfo", _tkinfo(b"-arch sm_120"))
    image = bytearray(_image(120, _cuinfo(107), b".note.nv.cuinfo", tk))
    at = struct.unpack_from("<Q", image, 0x28)[0] + 3 * 64 + field
    struct.pack_into("<I" if field == 4 else "<Q", image, at, value)
    assert (tkinfo_sms(bytes(image)), cubin_sm(bytes(image))) == ([], 107)


def test_header_readers_elsewhere_see_the_note(cubins, tmp_path):
    from kerneltools.phase_dither import cubin_sm as dither_sm
    from kerneltools.sassedit import tools
    from lineinfo_split.launch.gpu import cubin_arch
    path = tmp_path / "k.cubin"
    path.write_bytes(cubins.noted)
    assert (dither_sm(cubins.noted), tools._sm_from_cubin(path), cubin_arch(str(path))) == (107, 107, "sm_107a")
    for cubin in (cubins.plain, cubins.older_ptx):
        path.write_bytes(cubin)
        assert (dither_sm(cubin), tools._sm_from_cubin(path)) == (120, 120)


def test_cubin_writers_refuse_relabelled_code(cubins):
    refuse_changed_cubin(cubins.plain, cubins.plain[:-1] + b"\1")   # sm_120a edits stay allowed
    for base in (cubins.header, cubins.noted):
        changed = base[:-1] + bytes([base[-1] ^ 1])
        with pytest.raises(SuspendedEditError, match=re.escape(CUDA_ONLY_REASON)):
            refuse_changed_cubin(base, changed)
        refuse_changed_cubin(base, base)                              # an identity write passes


def test_kernelbox_sass_tools_refuse_with_the_sentence(cubins, monkeypatch, tmp_path):
    from kerneltools.sassedit import analyze, session, tools
    for cubin in (cubins.plain, cubins.older_ptx):
        assert analyze.resolve_cubin_arch(None, cubin, need_tables=False) == ("sm_120a", False)
    for data, explicit in ((cubins.noted, None), (cubins.noted, "sm_120a"), (cubins.header, None),
                           (cubins.plain, "sm_107a")):
        with pytest.raises(ValueError, match=re.escape(CUDA_ONLY_REASON)):
            analyze.resolve_cubin_arch(explicit, data, need_tables=False)
    for arch in ("sm_107a", "SM107F", "sm_107"):          # sass_lookup
        with pytest.raises(ValueError, match=re.escape(CUDA_ONLY_REASON)):
            analyze._require_known_arch(arch)
    # a supported arch keeps the caller's reason for needing tables
    with pytest.raises(ValueError, match="because the cost model"):
        analyze.resolve_cubin_arch("sm_89", b"", why="because the cost model")
    # sass_textedit and sass_resize: refused before a schema override is honoured, and without a path
    monkeypatch.setenv("SASS_ISA_SCHEMA", str(tmp_path / "schema.json"))
    path = tmp_path / "k.cubin"
    path.write_bytes(cubins.noted)
    with session.material(tools._sm_from_cubin(path)), pytest.raises(SystemExit, match=re.escape(CUDA_ONLY_REASON)):
        tools._active_schema(tmp_path)


def test_kernelbox_package_and_atlas_lookups_refuse():
    from kernelbox import release_package
    from kerneltools import sass_atlas
    with pytest.raises(ValueError, match=re.escape(CUDA_ONLY_REASON)):
        release_package.require_shipped("sm_107a", {})
    with pytest.raises(ValueError, match=re.escape(CUDA_ONLY_REASON)):
        sass_atlas._norm_arch("sm_107a")


def test_studio_gate_refuses_advanced_operations(tmp_path):
    from lineinfo_split.serve import validate
    srv = SimpleNamespace(compile_only_arch=None, arch=None, data_dir=str(tmp_path))
    for op in ("sass_textedit", "inline_sass", "latency_recompute", "kbox_reschedule", "trace"):
        status, body = validate.advanced_target_refusal(srv, op, {"arch": "SM_107F"})
        assert (status, body["code"], body["error"]) == (409, "cuda_only_arch", CUDA_ONLY_REASON)
    assert validate.advanced_target_refusal(srv, "sass_textedit", {"arch": "sm_120a"}) is None
    assert validate.advanced_target_refusal(srv, "recompile", {"arch": "sm_107a"}) is None  # plain builds stay
    compile_only = SimpleNamespace(**{**vars(srv), "compile_only_arch": "sm_107a"})
    assert validate.advanced_target_refusal(compile_only, "isa_skim", {})[1]["code"] == "cuda_only_arch"


def test_inline_sass_refusal_gives_no_advice_to_edit_the_block():
    from lineinfo_split.inline_sass.errors import arch_supported, exact_refusal, hardware_refusal
    from lineinfo_split.serve.inline_sass_errors import diagnostics
    ok, why = arch_supported("sm_107a")
    assert (ok, why) == (False, CUDA_ONLY_REASON)
    assert exact_refusal("sm_107a") == hardware_refusal("sm_107a") == CUDA_ONLY_REASON
    [item] = diagnostics({"ok": False, "stage": "arch", "code": "arch_unsupported", "error": why,
                          "file": "k.cu", "line": 7})
    assert item["message"] == f"Inline SASS in k.cu on line 7: {CUDA_ONLY_REASON}"


def test_a_pack_cannot_relabel_code_built_for_the_target(cubins):
    from lineinfo_split.catalog_heads import PICKER
    from lineinfo_split.serve.validate import relabelled_pack_refusal

    def pack(arch, version_files, work_files):
        version = {"doc": {"id": "v_1", "meta": {"target": {"arch": arch}}}, "files": version_files}
        return SimpleNamespace(items={("version", "v_1"): version}, work={"k": work_files},
                               heads={"k": {PICKER: {"row": {"arch": arch}}}})
    plain, noted = cubins.plain, cubins.noted
    for cubin in (plain, cubins.older_ptx):
        assert relabelled_pack_refusal(pack("sm_120a", {"kernel.cubin": cubin}, {"k.cubin": cubin})) is None
    # honest labels import as before
    assert relabelled_pack_refusal(pack("sm_107a", {"kernel.cubin": noted}, {"k.cubin": noted})) is None
    assert "patch.cubin was built for sm_107" in relabelled_pack_refusal(
        pack("sm_120a", {}, {"k.cubin": plain, "patch.cubin": noted}))     # an applied patch is working code too
    for cubin in (noted, cubins.header):
        why = relabelled_pack_refusal(pack("sm_120a", {"kernel.cubin": cubin}, {"k.cubin": plain}))
        assert why == ("version v_1 in the pack is labelled sm_120a, but its kernel.cubin was built for sm_107. "
                       + CUDA_ONLY_REASON)
    assert "kernel.bin was built for sm_107" in relabelled_pack_refusal(pack("sm_120a", {"kernel.bin": noted}, {}))
    assert relabelled_pack_refusal(pack("sm_120a", {}, {"k.cubin": noted})) == (
        "kernel k in the pack is labelled sm_120a, but its k.cubin was built for sm_107. " + CUDA_ONLY_REASON)


def test_dedicated_server_refuses_the_target_gpu(monkeypatch):
    spec = importlib.util.spec_from_file_location("dedicated_under_test", ROOT / "scripts/dedicated.py")
    dedicated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dedicated)
    for arch in ("sm_107", "SM107", "compute_107a"):
        monkeypatch.setattr(dedicated, "query", lambda env, action: {"sm_arch": arch, "device_name": "GPU"})
        with pytest.raises(SystemExit, match=re.escape(CUDA_ONLY_REASON)):
            dedicated.device({}, {"architectures": ["sm_120a"], "cuda_only": ["sm_107a"]}, report=False)


def test_kernelbox_worker_and_client_refuse_before_a_gpu(cubins):
    import base64
    from kernelbox._run_gpu import _check_cubin_arch
    from kernelbox.remote_run import Remote
    from kerneltools.run_echoes import RemoteRunError
    for cubin in (cubins.noted, cubins.header):
        with pytest.raises(ValueError, match=re.escape("cubins[0]: " + CUDA_ONLY_REASON)):
            _check_cubin_arch(None, cubin)                       # before torch is touched
    gpu = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda i: (12, 0),
                                               get_device_name=lambda i: "GPU"))
    _check_cubin_arch(gpu, [cubins.plain, cubins.older_ptx])
    client = Remote.__new__(Remote)
    client.preflight = lambda: None
    for cubin in (cubins.noted, cubins.header):
        with pytest.raises(RemoteRunError, match=re.escape(CUDA_ONLY_REASON)):
            client.check_cubins_load([{"cubins": [base64.b64encode(cubin).decode()]}])


_LATENCY = """
import sys
from unittest import mock
try:
    import clang.cindex  # noqa: F401
except ImportError:
    sys.modules["clang"] = mock.MagicMock()
    sys.modules["clang.cindex"] = sys.modules["clang"].cindex
from lineinfo_split.pipeline import _latency_cached
print(_latency_cached(None, "k", None, object(), None, None, "SM_107A"))
"""


def test_static_timing_is_not_borrowed_for_the_target():
    """pipeline imports libclang, so this runs in a child with a stub, as test_compare_honesty does."""
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", _LATENCY], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == repr((None, ["no static timing. " + CUDA_ONLY_REASON])), out.stderr


def test_isa_viewer_and_corpus_search_refuse(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "sass-isa"))
    from viewer.server.disasm import disasm_word
    from viewer.server.http import _asset_missing_error
    app = SimpleNamespace(nvdisasm_arch="sm_120a", arch="sm_120a")
    assert disasm_word(app, 0, "sm_107a") == {"ok": False, "code": "cuda_only_arch", "error": CUDA_ONLY_REASON}
    assert _asset_missing_error(app, "sm_107a", "schema.json") == CUDA_ONLY_REASON
    from viewer.server import http
    monkeypatch.setattr(http, "_host_answered", lambda handler: True)
    monkeypatch.setattr(http.MEM, "after_request", lambda app: None)
    monkeypatch.setattr(http, "_guarded", lambda app, fn, q: {"ok": True, "q": q})  # the route ran
    routes = {path: (None, False) for path in ("/api/search", "/api/agent/diff")}

    def get(path):
        handler, sent = http.Handler.__new__(http.Handler), []
        handler.path, handler.server = path, SimpleNamespace(app=SimpleNamespace(get_routes=routes))
        handler._send_json = lambda body, status=200: sent.append(body)
        handler.do_GET()
        return sent
    refused = [{"ok": False, "code": "cuda_only_arch", "error": CUDA_ONLY_REASON}]
    assert get("/api/search?q=FFMA&arch=sm_107a") == get("/api/agent/diff?a=sm_120a&b=SM107") == refused
    assert get("/api/search?arch=&arch=sm_107a") == refused                 # the first non-blank value counts
    assert get("/api/search?q=FFMA&arch=sm_120a") == [{"ok": True, "q": "q=FFMA&arch=sm_120a"}]
    assert get("/api/agent/diff?a=sm_120a&b=sm_100a&arch=sm_107a")[0]["ok"]  # diff names its arches in a and b
    spec = importlib.util.spec_from_file_location("search_under_test", ROOT / "sass-isa/search.py")
    search = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    with pytest.raises(SystemExit):
        search.main(["FFMA", "--arch", "sm_107a"])
    assert CUDA_ONLY_REASON in capsys.readouterr().err


def test_cx_status_passes_the_studios_reason_on():
    import asyncio
    spec = importlib.util.spec_from_file_location("cx_under_test", ROOT / "cx.py")
    cx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cx)
    execution = {"cpu_only": True, "compile_arches": ["sm_120a", "sm_107a"], "cuda_only_arches": ["sm_107a"],
                 "cuda_only_reason": CUDA_ONLY_REASON}

    async def request(*args, **kwargs):
        return SimpleNamespace(isError=False, body={"ok": True, "execution": execution})
    cx.request, cx.unpack = request, lambda result: result.body
    role, fields = asyncio.run(cx.status(None, "studio", None))
    assert (role, fields["cuda_only"], fields["cuda_only_reason"]) == ("studio", ["sm_107a"], CUDA_ONLY_REASON)
