"""The lessons (demos/lessons) and case studies (demos/case_studies): short
tutorial kernels, one directory each, and their recorded captures.

The lessons are one KernelScope project (lessons.json ``kscope-lessons@2``):
numbered part directories, numbered lesson directories in them, a shared
header under ``common/``, one project target per lesson, and no ``__ref``
twins. The case studies are the older layout (``kscope-lessons@1``: one
scratch kernel per directory). Every lesson keeps its shape
(demos/lessons/README.md): a header that says what it is (and, in the
project, what to look for), code, and the long explanation after the code; one launch plan per
kernel function, each binding exactly that function's parameters; a
``lesson.json`` whose GPU names its arch and whose steps are well-formed calls
of real tools (their keys are the tool's own: a typo would only show on a GPU).
A lesson whose steps capture has its captures recorded: every file its index
lists, in step order, none holding a URL, a host path or a GPU board id, and
every capture the explanation names exists. ``lessons.json`` orders every
lesson directory of its set, and the installer's pure parts behave as its
docstring says. CPU only: no build, no GPU.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

from lineinfo_split.tutorial_bundle import BUILD_FIELDS, has_twin, twin_ops
from lineinfo_split.splitter import _pick_prefix

DEMOS = Path(__file__).resolve().parents[2] / "studio/kernelscope/demos"
LESSONS = DEMOS / "lessons"
SETS = (LESSONS, DEMOS / "case_studies")
sys.path.insert(0, str(LESSONS))
import install  # noqa: E402  (demos/lessons/install.py: stdlib only)

#: the GPU types a lesson may name, and the arch each one builds for
GPU_ARCH = {"L4": "sm_89", "RTX-PRO-6000": "sm_120a", "B300": "sm_103a", "H100": "sm_90a", "H100!": "sm_90a"}
#: what a lesson.json may hold ("checks" is the first spelling of "steps")
KEYS = {"schema", "title", "gpu_type", "arch", "build", "patch", "hardware", "kernelscope", "steps", "checks"}
#: a project lesson's id (and project target id), and the serve's target-id rule
_LESSON_ID = re.compile(r"^(\d\d)-(\d\d)_([a-z0-9_]+)$")
_TARGET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
STEP_KEYS = {"id", "what", "tool", "args", "expect", "capture", "refusal"}
EXPECT_OPS = {"equals", "in", "min", "max"}
#: the banner that started the long explanation in the older layout (the case
#: studies); a project lesson explains each section next to its code instead
BANNER = "// THE LESSON"
#: a lesson set's captures, all together, stay small
CAPTURES_MAX_BYTES = 256 * 1024
#: an extern "C" kernel: `void` and attributes such as __launch_bounds__(256)
#: or __cluster_dims__(4, 1, 1) in any order, then its name and parameters
_KERNEL_RX = re.compile(r'extern\s+"C"\s+__global__\s+(?:(?:void|__\w+__\s*\([^)]*\))\s*)*'
                        r'(\w+)\s*\(([^)]*)\)', re.S)
_CAPTURE_REF = re.compile(r"captures/(\w+\.(?:txt|json))")


def test_the_installers_gpu_arch_is_the_catalogs():
    """install.py's GPU_ARCH (stdlib only, so it cannot read the catalog) names
    each GPU type's arch as the GPU catalog does, for every GPU a lesson may name and every type
    it lists ("H100!" is the H100)."""
    from kerneltools import gpu_catalog as gc
    arch = {g["gpu_type"]: g["sm_arch"] for g in gc.load_catalog()["gpus"]}
    assert set(GPU_ARCH) <= set(install.GPU_ARCH)
    for gpu_type, want in install.GPU_ARCH.items():
        assert arch[gpu_type.rstrip("!")] == want, gpu_type


def _lessons():
    return [pytest.param(root, n, id=f"{root.name}/{n}") for root in SETS
            for n in install.lesson_order(root)]


def _project(root) -> bool:
    return install.is_project(root)


def _dir(root, name) -> Path:
    return install.lesson_dir(name, root)


def _source_path(root, name) -> Path:
    m = install.load_lesson(name, root)
    return (root / m["main"]) if _project(root) else (m["dir"] / m["main"])


def _kernels(source: str) -> dict:
    """{function: [parameter names]} of every extern "C" __global__ kernel."""
    code = "\n".join(re.sub(r"//.*", "", l) for l in source.splitlines())
    out = {}
    for m in _KERNEL_RX.finditer(code):
        params = [p.strip() for p in m.group(2).split(",") if p.strip()]
        out[m.group(1)] = [re.findall(r"\w+", p)[-1] for p in params]
    return out


def _steps(meta):
    return meta.get("steps", meta.get("checks")) or []


@pytest.fixture(scope="module")
def catalog():
    from lineinfo_split.serve import mcp_binding
    return {t["name"]: t["inputSchema"] for t in mcp_binding.tool_catalog()}


@pytest.mark.parametrize("root", SETS, ids=[r.name for r in SETS])
def test_lessons_json_orders_every_lesson_directory_once(root):
    doc = json.loads((root / "lessons.json").read_text(encoding="utf-8"))
    names = install.lesson_order(root)
    assert len(names) == len(set(names)), "a lesson is listed twice"
    if doc["schema"] == "kscope-lessons@1":
        assert all(p["title"] and p["lessons"] for p in doc["parts"])
        on_disk = sorted(d.name for d in root.iterdir() if (d / "lesson.json").is_file())
        assert sorted(names) == on_disk
        return
    assert doc["schema"] == "kscope-lessons@2"
    assert _TARGET_ID.match(doc["project"]["id"]) and doc["project"]["name"]
    assert all((root / c).is_file() and c.startswith("common/") for c in doc["common"])
    dirs = [p["dir"] for p in doc["parts"]]
    assert all(p["title"] for p in doc["parts"])
    assert [d[:2] for d in dirs] == [f"{i:02d}" for i in range(1, len(dirs) + 1)], \
        "the parts are numbered 01, 02, ... in lessons.json order"
    assert sorted(d.name for d in root.iterdir() if d.is_dir() and re.match(r"\d\d_", d.name)) \
        == sorted(dirs), "every numbered directory is a part lessons.json lists"
    for d in dirs:
        subs = sorted(x.name for x in (root / d).iterdir() if x.is_dir())
        assert subs and [x[:3] for x in subs] == [f"{i:02d}_" for i in range(1, len(subs) + 1)], \
            f"{d}: lessons are numbered 01_, 02_, ... with no gap"
        assert all((root / d / x / "lesson.json").is_file() for x in subs)
    assert all(_LESSON_ID.match(n) and _TARGET_ID.match(n) for n in names)


@pytest.mark.parametrize("root,name", _lessons())
def test_a_lesson_has_its_header_then_sections_that_each_explain_their_own_code(root, name):
    src = _source_path(root, name).read_text(encoding="utf-8")
    assert src.isascii(), f"{name}: the .cu is not ASCII"
    assert "http://" not in src and "https://" not in src, f"{name}: the .cu holds a URL"
    lines = src.splitlines()
    label = name.split("_", 1)[0] if _project(root) else name
    head = re.fullmatch(rf"// LESSON {label}: (.+)\.", lines[0])
    assert head, f"line 1 must be '// LESSON {label}: <title>.', not {lines[0]!r}"
    assert lines[1].startswith("// GPU: "), "line 2 names the GPU"
    meta = json.loads((_dir(root, name) / "lesson.json").read_text(encoding="utf-8"))
    assert meta["title"] == head.group(1), "lesson.json's title is the header's"
    assert f"({meta['arch']})" in lines[1], "the GPU line names the lesson's arch"
    if not _project(root):
        _old_layout(root, name, src, lines)
        return
    first_code = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith("//"))
    # the header ends at the first code line or the first section rule
    header = lines[:min(first_code, next((i for i, l in enumerate(lines) if l.startswith("// ====")),
                                         first_code))]
    assert "__ref" not in "\n".join(header), "a project lesson builds no twin"
    listed = [int(m.group(1)) for l in header[header.index("// Sections:") + 1:]
              if (m := re.match(r"//\s+(\d+)\. \S", l))] if "// Sections:" in header else []
    assert listed == list(range(1, len(listed) + 1)) and len(listed) >= 2, \
        "the header lists the sections, numbered from 1, under '// Sections:'"
    banners = _section_banners(lines)
    assert [n for n, _, _ in banners] == listed, \
        "one section banner (a rule, '// N. Title', a rule) per section the header lists, in order"
    assert banners[-1][1] == "Try it", "the last section is 'Try it'"
    code = _blank_comments(src)
    bodies = _kernel_bodies(code)
    assert bodies and min(a for a, _ in bodies) > banners[0][2], \
        "every kernel sits in a section; only shared code (includes, helpers) comes before section 1"
    for a, b in bodies:
        assert not any(a < start < b for _, _, start in banners), \
            f"a section banner falls inside the kernel at line {a + 1}: a kernel sits in one section"
    ends = [b[2] for b in banners[1:]] + [len(lines)]
    for (n, title, start), end in zip(banners, ends):
        body = lines[start + 2:end]
        said = [l for l in body if l.startswith("//") and len(l) > 3]
        assert len(said) >= 8, f"section {n} ({title}) explains itself in at least 8 comment lines"
    try_it = lines[banners[-1][2]:]
    assert all(not l.strip() or l.startswith("//") for l in try_it), \
        "'Try it' is the end of the file, comments only"
    assert not any(l.startswith(BANNER) for l in lines), \
        "no explanation banner at the bottom: each section explains its own code"
    code = [l for l in lines[first_code:] if l.strip() and not l.lstrip().startswith("//")]
    assert len(code) <= 400, f"{name}: {len(code)} code lines: a lesson stays readable"
    assert sum(1 for l in lines if l.startswith("//") and len(l) > 3) >= 60, "the explanation is real"


def _blank_comments(src: str) -> str:
    """The source with every // comment blanked to spaces, so positions and line
    numbers stay those of the file and a signature quoted in a comment is not code."""
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), src)


def _kernel_bodies(code: str):
    """[(first line, last line)] (0-based) of every extern "C" kernel in comment-blanked code."""
    out = []
    for m in _KERNEL_RX.finditer(code):
        i = code.find("{", m.end())
        depth = 0
        for j in range(i, len(code)):
            depth += {"{": 1, "}": -1}.get(code[j], 0)
            if depth == 0:
                break
        out.append((code[:m.start()].count("\n"), code[:j].count("\n")))
    return out


def _section_banners(lines):
    """[(number, title, line index of the title)] of every '// N. Title' set
    between two '// ====' rules."""
    out = []
    for i in range(1, len(lines) - 1):
        m = re.fullmatch(r"// (\d+)\. (.+)", lines[i])
        if m and lines[i - 1].startswith("// ====") and lines[i + 1].startswith("// ===="):
            out.append((int(m.group(1)), m.group(2), i))
    return out


def _old_layout(root, name, src, lines):
    """The case studies' older layout: a short header, the code, then the long
    explanation after the THE LESSON banner."""
    end = next(i for i, l in enumerate(lines) if "after the code" in l)
    assert 4 <= end <= 14 and all(l.startswith("//") or not l.strip() for l in lines[:end]), \
        "a short description, ending with where the long explanation is, then the code"
    header = "\n".join(lines[:end + 1])
    first_code = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith("//"))
    banner = next(i for i, l in enumerate(lines) if l.startswith(BANNER))
    assert banner > first_code
    tail = lines[banner:]
    assert all(not l.strip() or l.startswith("//") for l in tail), \
        "after the banner there are only comments: the explanation is the end of the file"
    assert sum(1 for l in tail if len(l) > 2) >= 40, "the long explanation is long"
    code = [l for l in lines[first_code:banner] if l.strip() and not l.lstrip().startswith("//")]
    assert len(code) <= 160, f"{name}: {len(code)} code lines: a lesson is short"
    if has_twin(src):
        assert f"Twin: {name}__ref" in header, "the header names the twin it builds"


@pytest.mark.parametrize("root,name", _lessons())
def test_every_kernel_has_one_plan_that_binds_exactly_its_parameters(root, name):
    d = _dir(root, name)
    src = _source_path(root, name).read_text(encoding="utf-8")
    kernels = _kernels(src)
    assert kernels, f"{name}: no extern \"C\" __global__ kernel"
    plans = {p.stem: p for p in d.glob("*.toml")}
    assert {s.partition("@")[0] for s in plans} == set(kernels), \
        "one plan per kernel function (a named plan is <function>@<plan>.toml)"
    header = "\n".join(src.splitlines()[:34])
    for stem, path in plans.items():
        plan = tomllib.loads(path.read_text(encoding="utf-8"))
        params = kernels[stem.partition("@")[0]]
        assert set(plan.get("args", {})) == set(params), \
            f"{path.name} binds {sorted(plan.get('args', {}))}, the kernel takes {params}"
        assert "grid" in plan and "block" in plan
        if "@" not in stem:
            assert path.name in header, f"the header names its plan {path.name}"


@pytest.mark.parametrize("root,name", _lessons())
def test_lesson_json_names_its_gpu_and_steps_with_real_tool_keys(root, name, catalog):
    meta = json.loads((_dir(root, name) / "lesson.json").read_text(encoding="utf-8"))
    assert set(meta) <= KEYS
    assert meta["schema"] == (install.SCHEMA_V2 if _project(root) else install.SCHEMA)
    if _project(root):
        assert "build" not in meta, "a project lesson builds with plain nvcc (project_build nvcc_flags [])"
    assert meta["arch"] == GPU_ARCH[meta["gpu_type"]]
    assert set(meta.get("build") or {}) <= set(BUILD_FIELDS)
    assert (meta.get("build") or {}).get("nvcc_policy", "normal") in ("normal", "fast_math")
    assert meta["kernelscope"] and all(isinstance(s, str) and s for s in meta["kernelscope"])
    assert all(isinstance(s, str) and s for s in meta.get("hardware") or [])
    steps = _steps(meta)
    assert steps, "a lesson checks itself"
    ids = [s.get("id") for s in steps if s.get("id")]
    assert len(ids) == len(set(ids)), "step ids are unique"
    for s in steps:
        assert set(s) <= STEP_KEYS, f"a step holds {sorted(set(s) - STEP_KEYS)}"
        assert s["tool"] in catalog, f"unknown tool {s['tool']!r}"
        if _project(root):
            assert s["tool"] != "inline_sass_ref" and "__ref" not in json.dumps(s.get("args")), \
                "a project lesson builds no __ref twin: put the CUDA kernel beside the SASS one"
        args = dict(s.get("args") or {})
        if s["tool"] not in install.NO_NAME_TOOLS:
            args.setdefault("name", name)
        if s["tool"] in install.GPU_TOOLS:
            args["gpu_type"] = meta["gpu_type"]
        known = set(catalog[s["tool"]].get("properties") or {})
        assert set(args) <= known, f"{s['tool']} takes no {sorted(set(args) - known)}"
        assert s.get("expect") or "capture" in s, "a step checks or captures something"
        for e in s.get("expect") or []:
            assert e["at"].startswith("/") and set(e) - {"at"} <= EXPECT_OPS and set(e) - {"at"}
        if "capture" in s:
            assert s.get("id") and s.get("what"), "a captured step has an id and says what it shows"
            spec = s["capture"]
            assert set(spec) <= {"text", "keep"} and not ("text" in spec and "keep" in spec)


@pytest.mark.parametrize("root,name", _lessons())
def test_a_lesson_ships_the_captures_its_steps_record(root, name):
    d = _dir(root, name)
    meta = json.loads((d / "lesson.json").read_text(encoding="utf-8"))
    captured = [s["id"] for s in _steps(meta) if "capture" in s]
    src = _source_path(root, name).read_text(encoding="utf-8")
    cited = set(_CAPTURE_REF.findall(src))
    if not captured:
        assert not cited and not (d / "captures").exists()
        return
    index = json.loads((d / 'captures' / 'index.json').read_text())
    assert index["schema"] == install.CAPTURES_SCHEMA and index["lesson"] == name
    assert [f["step"] for f in index["files"]] == captured, \
        "captures/ is from these steps: record it again (install.py --record)"
    files = {f["file"] for f in index["files"]}
    assert files | {"index.json"} == {p.name for p in (d / "captures").iterdir()}
    assert cited <= files | {"index.json"}, \
        f"the explanation names captures that do not exist: {sorted(cited - files - {'index.json'})}"
    for f in files | {"index.json"}:
        text = (d / "captures" / f).read_text(encoding="utf-8")
        assert not install._URL.search(text) and not install._UUID.search(text), f"{f} holds a URL or board id"
        assert not install._BOARD_TAG.search(text) and not install._TYPE_TAG.search(text), \
            f"{f} holds a board tag"
        assert not install._HOST_PATH.search(text), f"{f} holds a host path"
        assert not (install._IPV4.search(text) or install._HOSTNAME.search(text)
                    or install._TOKEN.search(text)), f"{f} holds an address, a host name or a token"
    # each JSON capture is the reply its step judged: its expectations hold
    # on what was kept
    steps = {st["id"]: st for st in _steps(meta)}
    for row in index["files"]:
        if not row["file"].endswith(".json"):
            continue
        cap = json.loads((d / "captures" / row["file"]).read_text(encoding="utf-8"))
        assert "reply" in cap and cap["step"] == row["step"], row["file"]
        step = steps[row["step"]]
        keep = (step.get("capture") or {}).get("keep")
        for e in step.get("expect") or []:
            got = _kept_value(cap["reply"], keep, e["at"])
            if got is not _NOT_KEPT:
                assert install.judge({"v": got}, dict(e, at="/v")) == "", \
                    f"{row['file']}: {e} fails on the captured reply"


_NOT_KEPT = object()


def _kept_value(reply, keep, at):
    """The value at ``at`` in a captured reply (whole, or kept by pointer),
    or _NOT_KEPT when the capture kept no pointer that covers it."""
    if not keep:
        try:
            return install.pointer(reply, at)
        except KeyError:
            return _NOT_KEPT
    for k in keep:
        if at == k or at.startswith(k + "/"):
            return install.pointer(reply[k], at[len(k):])
    return _NOT_KEPT


_TEMP_LABEL = re.compile(r"\bL\d+ ((t|tmp|r|s|v|_t|_ls|_lis)\d+) \[")


@pytest.mark.parametrize("root,name", _lessons())
def test_captured_trace_temps_carry_the_prefix_this_source_gets(root, name):
    """The splitter names its temporaries <prefix><n>, the prefix being the first
    that no word of the file uses with digits, comments included: an explanation
    quoting `t16` renames them on the next build, and the captures stop matching."""
    d = _dir(root, name)
    if not (d / "captures").is_dir():
        return
    src = _source_path(root, name).read_text(encoding="utf-8")
    code_words = set(re.findall(r"[A-Za-z_]\w*", re.sub(r"//[^\n]*", "", src)))
    seen = {prefix for p in (d / "captures").iterdir()
            for label, prefix in _TEMP_LABEL.findall(p.read_text(encoding="utf-8"))
            if label not in code_words}
    want = _pick_prefix(src)
    assert seen <= {want}, (f"captures name temps {sorted(seen)}N but this source gets {want}N: "
                            "quote no numbered temps in the explanation, or record again")


@pytest.mark.parametrize("root", SETS, ids=[r.name for r in SETS])
def test_the_captures_stay_small(root):
    total = sum(p.stat().st_size for p in root.glob("**/captures/*"))
    assert total <= CAPTURES_MAX_BYTES * max(1, len(install.lesson_order(root)))


def test_the_installer_speaks_only_tools_and_keys_that_exist(catalog):
    tree = ast.parse((LESSONS / "install.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "call" and n.args
             and isinstance(n.args[0], ast.Constant)]
    assert calls
    for call in calls:
        tool = call.args[0].value
        assert tool in catalog, tool
        if len(call.args) > 1 and isinstance(call.args[1], ast.Dict):
            keys = {k.value for k in call.args[1].keys if isinstance(k, ast.Constant)}
            assert keys <= set(catalog[tool].get("properties") or {}), (tool, keys)
    assert install.GPU_TOOLS <= set(catalog)
    assert install.NO_NAME_TOOLS == {t for t, schema in catalog.items()
                                     if "name" not in (schema.get("properties") or {})}


def test_the_installer_builds_the_twins_the_tutorials_build():
    for src in ("", "__trace_diff__(in(a), out(b)) {} else {}", "__sass__(in(a)) {} else {}",
                "__trace_diff__(in(a), out(b)) {} else {} __sass__(in(a)) {} else {}"):
        assert install.twin_ops(src) == twin_ops(src)


def test_a_step_reads_its_reply_by_json_pointer_and_earlier_steps_by_from():
    reply = {"outcome": {"state": "pass"}, "opcodes": {"MUFU.TANH": 4, "a/b": 1}, "rows": [5, 7]}
    assert install.judge(reply, {"at": "/outcome/state", "equals": "pass"}) == ""
    assert install.judge(reply, {"at": "/opcodes/MUFU.TANH", "min": 4, "max": 4}) == ""
    assert install.judge(reply, {"at": "/opcodes/a~1b", "equals": 1}) == ""
    assert install.judge(reply, {"at": "/rows/1", "in": [7]}) == ""
    assert "wanted" in install.judge(reply, {"at": "/outcome/state", "in": ["identical"]})
    assert "wanted >=" in install.judge(reply, {"at": "/rows/0", "min": 6})
    assert "missing" in install.judge(reply, {"at": "/timing/compare/call", "equals": "FASTER"})
    args = {"run_id": {"$from": "kt", "at": "/run_id"}, "warps": [{"$from": "kt", "at": "/rows/0"}]}
    assert install.resolve(args, {"kt": {"run_id": "rn_1", "rows": [3]}}) == {"run_id": "rn_1", "warps": [3]}
    with pytest.raises(install.Refused):
        install.resolve(args, {})


def test_a_refusal_keeps_its_fix():
    """An inline_sass scheduling refusal names its cause in `error`
    and its fix in `hint`; the installer's refusal keeps both."""
    reply = {"ok": False, "code": "REFUSED_SCHED",
             "error": "Line 9: the pair. Its cause.\nsource-level timing: ktime",
             "hint": "Set sb_scope program+stalls: it re-stalls the compiler's rows."}
    with pytest.raises(install.Refused) as e:
        install._need(reply, "inline_sass")
    assert str(e.value) == ("inline_sass: REFUSED_SCHED: Line 9: the pair. Its cause. The fix: "
                            "Set sb_scope program+stalls: it re-stalls the compiler's rows."), e.value
    # a fix that names many pairs is kept whole (s27's ran to 573 characters)
    reply["hint"] = "For 25 of the 26 pairs, a NOP cannot help. " * 12 + "For row 19 → row 120, add a NOP."
    with pytest.raises(install.Refused) as e:
        install._need(reply, "inline_sass")
    assert str(e.value).endswith("For row 19 → row 120, add a NOP."), e.value
    # and so is a long first line: s27's ran past 1,000 characters, with the CALL that causes it last
    reply["error"] = "Line 9: the pair. " + "Its cause. " * 60 + "The CALL.\nsource-level timing: ktime"
    with pytest.raises(install.Refused) as e:
        install._need(reply, "inline_sass")
    assert "The CALL. The fix: For 25 of the 26 pairs" in str(e.value), e.value


def test_a_capture_keeps_no_url_host_path_or_board_id():
    reply = {"ok": True, "device": "NVIDIA L4", "gpu_uuid": "aaaa0001",
             "execution": {"endpoint": "https://example.invalid/mcp"},
             "note": "ran on [NVIDIA L4 aaaa0001] from /state/work/k/k.cu, see https://x.y/z",
             "headline": "wait at FADD [NVIDIA RTX PRO 6000 Blackwell Server Edition bbbb0002]",
             "ledger": "L4 [cccc0003] baseline 567.3 us",
             "timings": {"total_ms": 3}, "gpu": {"uuid": "GPU-aaaa0001-0000-0000-0000-000000000001"}}
    boards = install._board_ids(reply, set())
    out = json.dumps(install.scrub(reply, boards))
    assert "aaaa0001" not in out and "bbbb0002" not in out and "cccc0003" not in out and "https://" not in out and "/state/" not in out
    assert "execution" not in out and "timings" not in out and "NVIDIA L4" in out


def test_a_capture_scrubs_the_board_id_after_an_l40s_label():
    """_TYPE_TAG's "L4" alternative stops at the "0" of "L40S", so before "L40S" was an alternative of
    its own an L40S run's board id stayed in a capture."""
    assert install.scrub_text("L40S [cccc0003]", set()) == "L40S [<board>]"
    assert install.scrub_text("L4 [cccc0003]", set()) == "L4 [<board>]"
    # the negative control: the pattern without its L40S alternative leaves the id in place
    old = re.compile(install._TYPE_TAG.pattern.replace("L40S|", "", 1))
    assert old.pattern != install._TYPE_TAG.pattern
    assert old.sub(r"\1 [<board>]", "L40S [cccc0003]") == "L40S [cccc0003]"


def test_a_capture_scrubs_the_board_id_after_the_word_board():
    """sol_ops names the board a sol was measured on as "board <8 hex>", which no device or type tag precedes."""
    text = "measured on board aaaa0001; this run ran on <board> (the same model)"
    assert install.scrub_text(text, set()) == "measured on board <board>; this run ran on <board> (the same model)"


def test_the_readme_tables_are_generated_from_the_lessons():
    for root in SETS:
        readme = (root / "README.md").read_text(encoding="utf-8")
        assert install.TABLE_BEGIN in readme and install.TABLE_END in readme
        shown = readme.split(install.TABLE_BEGIN, 1)[1].split(install.TABLE_END, 1)[0]
        assert shown == install.markdown_table(root), \
            f"{root.name}/README.md's table is stale: python3 demos/lessons/install.py --root {root} --readme"


def test_the_project_document_holds_the_shared_files_and_one_target_per_lesson():
    lessons = [install.load_lesson(n, LESSONS) for n in install.lesson_order(LESSONS)]
    own = install.index(LESSONS)["project"]
    doc = install.project_doc(LESSONS, lessons, own["id"])
    assert doc["schema"] == "lineinfo-split/project@2" and doc["name"] == own["name"]
    assert [t["id"] for t in doc["targets"]] == [m["name"] for m in lessons]
    assert all(t["main"] in doc["files"] and t["main"].endswith(".cu") for t in doc["targets"])
    assert set(doc["files"]) == set(install.index(LESSONS)["common"]) | {m["main"] for m in lessons}
    staging = install.project_doc(LESSONS, lessons[:2], "lesson_stage_x")
    assert staging["name"] == "lesson_stage_x" and len(staging["targets"]) == 2


def test_only_takes_a_lesson_id_its_number_or_its_slug():
    order = install.lesson_order(LESSONS)
    first = order[0]
    num, slug = first.split("_", 1)[0], first.split("_", 1)[1]
    assert install.resolve_ids([first, num, slug], LESSONS) == [first] * 3
    with pytest.raises(install.Refused):
        install.resolve_ids(["99-99"], LESSONS)
    assert install._placeholders({"id": "$project", "x": ["$target"], "n": "$artifact!"},
                                 {"$project": "p", "$target": "t"}) == \
        {"id": "p", "x": ["t"], "n": "$artifact!"}


def test_a_step_posts_the_lessons_own_file_with_edits_not_a_copy_of_it():
    ctx = {"$main": "02_x/01_y/y.cu", "$source_text": "int a;\n// a comment\nint b;\n"}
    args = {"files": {"$main": {"$source": [{"old": "int b;", "new": "int c;"}]}}}
    assert install._placeholders(args, ctx) == {"files": {"02_x/01_y/y.cu": "int a;\n// a comment\nint c;\n"}}
    assert install._placeholders({"$source": []}, ctx) == ctx["$source_text"]
    with pytest.raises(install.Refused):
        install._placeholders({"$source": [{"old": "int", "new": "long"}]}, ctx)     # twice: ambiguous
    for les in (install.load_lesson(n, LESSONS) for n in install.lesson_order(LESSONS)):
        text = json.dumps(les["steps"])
        assert les["source"][:200] not in text, f"{les['name']}: a step holds a copy of its own file: use $source"


def test_a_capture_shows_a_steps_edits_not_the_file_they_make(tmp_path):
    class Serve:
        def call(self, tool, args):
            return {"ok": True, "name": args.get("name")}
    lesson = {"name": "02-05_x", "arch": "sm_120a", "gpu_type": "RTX-PRO-6000", "dir": tmp_path,
              "steps": [{"id": "edit", "what": "an edit", "tool": "project_build",
                         "args": {"id": "$project", "files": {"$main": {"$source": [{"old": "int b;", "new": "int c;"}]}}},
                         "capture": {"keep": ["/ok"]}}]}
    ctx = {"$project": "p", "$target": "t", "$artifact": "p__t", "$main": "02_x/05_x/x.cu",
           "$source_text": "int a;\nint b;\n"}
    assert install.run_steps(Serve(), lesson, True, True, ctx) == []
    row = json.loads((tmp_path / 'captures' / 'index.json').read_text())["files"][0]
    assert row["call"]["args"] == {"id": "p", "files": {"02_x/05_x/x.cu": {"$source": [{"old": "int b;", "new": "int c;"}]}}}


def test_a_step_leaves_out_a_null_key_and_a_program_plan_names_no_artifact(tmp_path):
    calls = []
    class Serve:
        def call(self, tool, args):
            calls.append((tool, args))
            return {"ok": True}
    lesson = {"name": "11-03_x", "arch": "sm_89", "gpu_type": "L4", "dir": tmp_path,
              "steps": [{"id": "save", "what": "a program", "tool": "plan",
                         "args": {"project": "$project", "program": "p", "source": "s"}},
                        {"id": "hdr", "what": "a header by name", "tool": "plan_header",
                         "args": {"name": None, "header": "h", "defines": {"X": None}}}]}
    ctx = {"$project": "p0", "$target": "t", "$artifact": "p0__t"}
    assert install.run_steps(Serve(), lesson, False, False, ctx) == []
    assert "name" not in calls[0][1] and "name" not in calls[1][1]
    assert calls[1][1]["defines"] == {"X": None}


def test_a_pointer_is_a_json_pointer():
    doc = {"rows": [5, 7], "a/b": {"c": 1}}
    assert install.pointer(doc, "/rows/1") == 7 and install.pointer(doc, "/a~1b/c") == 1
    assert install.pointer(doc, "") == doc
    for bad in ("rows/1", "/rows/-1", "/rows/01", "/rows/2", "/nope"):
        with pytest.raises(KeyError):
            install.pointer(doc, bad)


def test_a_merged_save_keeps_the_projects_other_settings():
    saved = {"schema": "lineinfo-split/project@2", "name": "old", "dims": {"n": 4}, "defaults": {"gpu_type": "L4"},
             "updated_ns": 7, "files": {"a.cu": {"content": "a"}}, "targets": [{"id": "a", "main": "a.cu"}]}
    mine = {"schema": "lineinfo-split/project@2", "name": "new", "files": {"b.cu": {"content": "b"}},
            "targets": [{"id": "b", "main": "b.cu"}]}
    doc = install.merged_doc(saved, mine)
    assert doc["dims"] == {"n": 4} and doc["defaults"] == {"gpu_type": "L4"} and "updated_ns" not in doc
    assert set(doc["files"]) == {"a.cu", "b.cu"} and [t["id"] for t in doc["targets"]] == ["a", "b"]


def test_a_merged_save_never_replaces_what_it_could_not_load(monkeypatch):
    lessons = [install.load_lesson(install.lesson_order(LESSONS)[0], LESSONS)]

    class Serve:
        def __init__(self, load):
            self.load, self.saves = load, []

        def call(self, tool, args):
            if tool == "project_load":
                return self.load
            if tool == "project_save":
                self.saves.append(args)
            return {"ok": True}

    broken = Serve({"ok": False, "code": "busy", "error": "transport: reset"})
    with pytest.raises(install.Refused):
        install.save_project(broken, LESSONS, lessons, "stage_x", merge=True)
    assert broken.saves == []
    new = Serve({"ok": False, "stage": "request", "error": "no project 'stage_x'"})
    install.save_project(new, LESSONS, lessons, "stage_x", merge=True)
    assert new.saves[0]["expect_updated_ns"] == 0       # a second first install conflicts, then merges


def test_a_pending_run_that_never_ends_is_a_refusal(monkeypatch):
    monkeypatch.setattr(install, "POLL_S", 0)

    class Serve:
        def call(self, tool, args):
            return {"ok": True, "state": "running"} if tool == "run_status" else {"ok": True, "pending": True, "id": "r1"}
    got = install.finished(Serve(), {"ok": True, "pending": True, "id": "r1"}, "full")
    assert got["ok"] is False and got["code"] == "pending_timeout"


def test_http_leaves_out_the_mcp_only_keys(monkeypatch):
    sent = {}

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true}'

    def urlopen(req, timeout=None):
        sent.update(json.loads(req.data))
        return Reply()
    monkeypatch.setattr(install.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(install.json, "load", lambda r: json.loads(r.read()))
    install.HttpServe("http://127.0.0.1:1").call("run", {"name": "k", "detail": "full", "max_bytes": 9})
    assert sent == {"name": "k"}


def test_a_capture_scrubs_hosts_addresses_tokens_and_keys():
    reply = {"ok": True, "note": "served by box.example.internal at 10.1.2.3 for /Users/someone/x.cu",
             "token": "sk-kbox-abcdefghijkl", "/Users/someone/x.cu": 1, "device": "NVIDIA L4 1234abcd",
             "gpu": {"uuid": "GPU-1234abcd-0000-0000-0000-000000000000"},
             "why": "a: B300 SXM6 AC [dddd0004], b: B300 SXM6 AC [eeee0005]",
             "source": "// L4 build [deadbeef]"}
    lesson = {"name": "x", "arch": "sm_89", "gpu_type": "L4"}
    step = {"id": "s", "what": "w", "tool": "run", "capture": {}, "resolved_args": {"gpu_type": "L4"}}
    name, data, row = install.capture_file(step, 1, reply, lesson, "2026-01-01")
    out = data.decode() + json.dumps(row)
    for leak in ("example.internal", "10.1.2.3", "/Users/", "sk-kbox-", "1234abcd", "dddd0004", "eeee0005"):
        assert leak not in out, leak
    assert "[deadbeef]" in out, "a hash after a lower-case word is not a board id"
    with pytest.raises(install.Refused):
        install.capture_file(dict(step, capture={"keep": ["/execution"]}), 1, reply, lesson, "2026-01-01")



def test_a_build_side_capture_names_the_arch_the_target_is_built_for_now():
    """A step after project_build {gpu_type: "L4"} reads the sm_89 build, so its
    capture says so, not the lesson's own arch."""
    lesson = {"name": "x", "arch": "sm_120a", "gpu_type": "RTX-PRO-6000"}
    step = {"id": "s", "what": "w", "tool": "sass_textedit", "capture": {"text": "/text"},
            "resolved_args": {"function": "f"}, "build_arch": "sm_89"}
    _, data, _ = install.capture_file(step, 1, {"text": "dump"}, lesson, "2026-01-01")
    assert "(sm_89 build)" in data.decode()
    _, data, _ = install.capture_file(dict(step, build_arch=None), 1, {"text": "dump"}, lesson, "2026-01-01")
    assert "(sm_120a build)" in data.decode()


class _FakeServe:
    """A serve that records every call and answers each from ``replies`` by tool."""
    def __init__(self, replies=None):
        self.calls, self.replies = [], replies or {}

    def call(self, tool, args):
        self.calls.append((tool, dict(args)))
        return dict(self.replies.get(tool, {"ok": True}))


def _fake_lesson(tmp_path, steps):
    return {"name": "x", "dir": tmp_path, "arch": "sm_120a", "gpu_type": "RTX-PRO-6000", "steps": steps}


def test_no_gpu_counts_a_ktime_whose_check_comes_from_another_step_as_gpu(tmp_path):
    """check or plan_only read with $from may resolve to false, so only a literal
    true makes a ktime build-side under --no-gpu."""
    steps = [{"id": "plan", "what": "w", "tool": "plan", "expect": [{"at": "/ok", "equals": True}]},
             {"id": "kt", "what": "w", "tool": "ktime", "expect": [{"at": "/ok", "equals": True}],
              "args": {"check": {"$from": "plan", "at": "/broken"}}},
             {"id": "lit", "what": "w", "tool": "ktime", "expect": [{"at": "/ok", "equals": True}],
              "args": {"check": True}}]
    serve = _FakeServe({"plan": {"ok": True, "broken": False}})
    assert install.run_steps(serve, _fake_lesson(tmp_path, steps), False, False, no_gpu=True) == []
    assert [t for t, _ in serve.calls] == ["plan", "ktime"] and serve.calls[1][1]["check"] is True


def test_a_patch_step_sends_the_working_state_the_steps_before_left(tmp_path):
    """inline_sass patches only the state it names, so a step that names none sends the one state
    returns, and its capture leaves it out. A dry run writes nothing and names none."""
    w = {"version": "v_" + "1" * 24, "patch": 2, "patch_version": "pending:p2", "state": None}
    ok = [{"at": "/ok", "equals": True}]
    steps = [{"id": "p", "what": "w", "tool": "inline_sass", "expect": ok, "capture": {"keep": ["/ok"]}},
             {"id": "d", "what": "w", "tool": "inline_sass", "args": {"dry_run": True}, "expect": ok}]
    serve = _FakeServe({"state": {"ok": True, "working": w}})
    assert install.run_steps(serve, _fake_lesson(tmp_path, steps), False, True) == []
    assert [t for t, _ in serve.calls] == ["state", "inline_sass", "inline_sass"], serve.calls
    assert serve.calls[1][1]["expect"] == w
    assert "expect" not in serve.calls[2][1]
    row = json.loads((tmp_path / "captures" / "index.json").read_text())["files"][0]
    assert "expect" not in row["call"]["args"], row


def test_steps_report_a_dependency_they_left_out_instead_of_skipping_silently(tmp_path):
    steps = [{"id": "kt", "what": "w", "tool": "ktime", "expect": [{"at": "/ok", "equals": True}]},
             {"id": "report", "what": "w", "tool": "ktime_report", "expect": [{"at": "/ok", "equals": True}],
              "args": {"run_id": {"$from": "kt", "at": "/run_id"}}}]
    bad = install.run_steps(_FakeServe(), _fake_lesson(tmp_path, steps), False, False, only_steps={"report"})
    assert bad and "report" in bad[0]


def test_a_refused_build_or_another_targets_build_does_not_move_the_capture_arch(tmp_path):
    cap = {"id": "dump", "what": "w", "tool": "sass_textedit", "args": {"function": "f"},
           "capture": {"text": "/text"}}
    steps = [{"id": "b1", "what": "w", "tool": "project_build", "refusal": True,
              "expect": [{"at": "/ok", "equals": False}], "args": {"target": "t", "gpu_type": "L4"}},
             {"id": "b2", "what": "w", "tool": "project_build", "expect": [{"at": "/ok", "equals": True}],
              "args": {"target": "other", "gpu_type": "B300"}}, cap]
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "dump"}})
    answers = iter([{"ok": False, "code": "refused"}, {"ok": True}])
    real = serve.call
    serve.call = lambda tool, args: (real(tool, args), next(answers))[1] if tool == "project_build" \
        else real(tool, args)
    assert install.run_steps(serve, _fake_lesson(tmp_path, steps), False, True, {"$target": "t"}) == []
    assert "(sm_120a build)" in (tmp_path / "captures" / "01_dump.txt").read_text()


def test_a_build_for_the_l40s_moves_the_capture_arch_to_sm_89(tmp_path, monkeypatch):
    """A multi-target project_build reply names no arch, so the capture arch comes from the build's
    gpu_type through GPU_ARCH, which names the L40S since 2026-11-19."""
    multi = {"ok": True, "stage": "done", "project": "p", "revision": 1,
             "targets": {"t": {"status": "built", "freshness": "fresh"}}}
    steps = [{"id": "b", "what": "w", "tool": "project_build", "expect": [{"at": "/ok", "equals": True}],
              "args": {"target": "t", "gpu_type": "L40S"}},
             {"id": "dump", "what": "w", "tool": "sass_textedit", "args": {"function": "f"},
              "capture": {"text": "/text"}}]
    replies = {"project_build": multi, "sass_textedit": {"ok": True, "text": "dump"}}
    assert install.run_steps(_FakeServe(replies), _fake_lesson(tmp_path, steps), False, True,
                             {"$target": "t"}) == []
    assert "(sm_89 build)" in (tmp_path / "captures" / "01_dump.txt").read_text()
    # the negative control: without its L40S entry the capture keeps the lesson's own arch
    monkeypatch.setattr(install, "GPU_ARCH", {k: v for k, v in install.GPU_ARCH.items() if k != "L40S"})
    old = tmp_path / "old"
    old.mkdir()
    assert install.run_steps(_FakeServe(replies), _fake_lesson(old, steps), False, True,
                             {"$target": "t"}) == []
    assert "(sm_120a build)" in (old / "captures" / "01_dump.txt").read_text()


def test_steps_with_record_replace_only_their_captures(tmp_path):
    """A capture that needs no GPU is re-recorded alone: it keeps its number
    and every other capture stays as recorded."""
    steps = [{"id": n, "what": "w", "tool": "sass_textedit", "args": {"function": n},
              "capture": {"text": "/text"}} for n in ("a", "b", "c")]
    lesson = _fake_lesson(tmp_path, steps)
    assert install.run_steps(_FakeServe({"sass_textedit": {"ok": True, "text": "old"}}),
                             lesson, False, True) == []
    out = tmp_path / "captures"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "new"}})
    assert install.run_steps(serve, lesson, False, True, only_steps={"b"}) == []
    assert [t for t, _ in serve.calls] == ["sass_textedit"]
    after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(after) == sorted(before) and "new" in after["02_b.txt"].decode()
    assert {k: v for k, v in after.items() if k not in ("02_b.txt", "index.json")} == \
        {k: v for k, v in before.items() if k not in ("02_b.txt", "index.json")}
    assert [r["file"] for r in json.loads(after["index.json"])["files"]] == ["01_a.txt", "02_b.txt", "03_c.txt"]
    # no GPU-free re-record of a step the recorded set does not hold: the lesson needs a whole one
    (out / "index.json").write_text(json.dumps({"schema": install.CAPTURES_SCHEMA, "lesson": "x", "files": []}))
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "newer"}})
    bad = install.run_steps(serve, lesson, False, True, only_steps={"b"})
    assert bad and "record the whole lesson" in bad[0] and "newer" not in (out / "02_b.txt").read_text()
    # ... and it says so before any step runs, since a re-recorded step may be a GPU dispatch
    assert serve.calls == []
    # nor into another lesson's index
    (out / "index.json").write_text(json.dumps({"schema": install.CAPTURES_SCHEMA, "lesson": "y",
                                                "files": [{"file": "02_b.txt"}]}))
    bad = install.run_steps(serve, lesson, False, True, only_steps={"b"})
    assert bad and "of y, not" in bad[0] and "newer" not in (out / "02_b.txt").read_text()
    # nor into one that lists a file twice (which row would be its?)
    (out / "index.json").write_text(json.dumps({"schema": install.CAPTURES_SCHEMA, "lesson": "x",
                                                "files": [{"file": "02_b.txt"}, {"file": "02_b.txt"}]}))
    bad = install.run_steps(serve, lesson, False, True, only_steps={"b"})
    assert bad and "twice" in bad[0] and "newer" not in (out / "02_b.txt").read_text()
    # and --no-gpu still records nothing
    (out / "02_b.txt").unlink()
    assert install.run_steps(serve, lesson, False, True, no_gpu=True) == [] and not (out / "02_b.txt").exists()


def test_a_partial_record_renumbers_the_captures_it_keeps_after_a_step_leaves(tmp_path):
    """A capturing step taken out of a lesson moves the captures after it up a number. A partial re-record renumbers
    the ones it keeps without running their steps (a GPU step's among them), and removes the capture of the step
    that left."""
    steps = [{"id": n, "what": "w", "tool": "sass_textedit", "args": {"function": n},
              "capture": {"text": "/text"}} for n in "abcd"]
    assert install.run_steps(_FakeServe({"sass_textedit": {"ok": True, "text": "old"}}),
                             _fake_lesson(tmp_path, steps), False, True) == []
    out = tmp_path / "captures"
    kept = (out / "04_d.txt").read_bytes()
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "new"}})
    lesson = _fake_lesson(tmp_path, [s for s in steps if s["id"] != "b"])
    assert install.run_steps(serve, lesson, False, True, only_steps={"c"}) == []
    assert len(serve.calls) == 1
    assert sorted(p.name for p in out.iterdir()) == ["01_a.txt", "02_c.txt", "03_d.txt", "index.json"]
    assert "new" in (out / "02_c.txt").read_text() and (out / "03_d.txt").read_bytes() == kept
    rows = json.loads((out / "index.json").read_text())["files"]
    assert [(r["step"], r["file"]) for r in rows] == [("a", "01_a.txt"), ("c", "02_c.txt"), ("d", "03_d.txt")]


def test_a_partial_record_refuses_to_keep_a_capture_whose_step_changed_its_format_or_tool(tmp_path):
    """A kept capture is kept as its bytes, so a step that now captures JSON, or with another tool, refuses
    unless --steps re-records it too, and nothing changes."""
    steps = [{"id": n, "what": "w", "tool": "sass_textedit", "args": {"function": n},
              "capture": {"text": "/text"}} for n in "ab"]
    assert install.run_steps(_FakeServe({"sass_textedit": {"ok": True, "text": "old"}}),
                             _fake_lesson(tmp_path, steps), False, True) == []
    out = tmp_path / "captures"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    for b in (dict(steps[1], capture={"keep": ["/text"]}), dict(steps[1], tool="sass_provenance")):
        serve = _FakeServe({"sass_textedit": {"ok": True, "text": "new"}})
        bad = install.run_steps(serve, _fake_lesson(tmp_path, [steps[0], b]), False, True, only_steps={"a"})
        assert bad and "02_b" in bad[0] and "another format or with another tool" in bad[0], bad
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("index, says", [
    (None, "No such file"),
    ("{not json", "JSONDecodeError"),
    ([], "list indices"),
    ({"schema": "kscope-lesson-captures@1", "lesson": "x"}, "KeyError"),
    ({"files": ["02_b.txt"]}, "TypeError"),
    ({"schema": "other@1", "lesson": "x", "files": [{"file": "02_b.txt"}]}, "it is other@1 of x"),
    ({"lesson": "y", "files": [{"file": "02_b.txt"}]}, "of y, not"),
    ({"lesson": "x", "files": [{"file": "02_b.txt"}, {"file": "02_b.txt"}]}, "twice"),
    # a row naming the index itself, or a file outside captures/, would have the clean-up remove it
    ({"lesson": "x", "files": [{"file": "index.json", "step": "b"}]}, "no capture file"),
    ({"lesson": "x", "files": [{"file": "../02_b.txt", "step": "b"}]}, "no capture file"),
])
def test_a_partial_record_refuses_an_index_it_cannot_replace_rows_in_before_any_step(tmp_path, index, says):
    """The index is judged before the first step runs, by the same checks the
    write makes, because a step --steps runs may be a paid GPU dispatch."""
    steps = [{"id": "gpu", "what": "w", "tool": "run", "args": {"function": "f"}},
             {"id": "b", "what": "w", "tool": "sass_textedit", "args": {"function": "f"},
              "capture": {"text": "/text"}}]
    out = tmp_path / "captures"
    out.mkdir()
    if index is not None:
        if isinstance(index, dict) and "files" in index:
            index = {"schema": install.CAPTURES_SCHEMA, **index}
        (out / "index.json").write_text(index if isinstance(index, str) else json.dumps(index))
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "new"}})
    bad = install.run_steps(serve, _fake_lesson(tmp_path, steps), False, True, only_steps={"gpu", "b"})
    assert len(bad) == 1 and says in bad[0] and "--steps re-records" in bad[0]
    assert serve.calls == []
    assert not (out / "01_b.txt").exists()


def test_a_partial_record_whose_index_cannot_be_written_changes_no_capture(tmp_path, monkeypatch):
    steps = [{"id": n, "what": "w", "tool": "sass_textedit", "capture": {"text": "/text"}} for n in "ab"]
    lesson = _fake_lesson(tmp_path, steps)
    assert install.run_steps(_FakeServe({"sass_textedit": {"ok": True, "text": "old"}}),
                             lesson, False, True) == []
    out = tmp_path / "captures"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    real = install.Path.write_bytes

    def full_disk(path, data):
        if path.name == ".index.json.new":
            raise OSError(28, "No space left on device")
        return real(path, data)

    monkeypatch.setattr(install.Path, "write_bytes", full_disk)
    bad = install.run_steps(_FakeServe({"sass_textedit": {"ok": True, "text": "new"}}),
                            lesson, False, True, only_steps={"b"})
    assert bad and "No space left" in bad[0]
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # a rename that fails part way names what moved and leaves no temporary file
    monkeypatch.setattr(install.Path, "write_bytes", real)
    real_replace = install.os.replace

    def stuck(src, dst):
        if str(dst).endswith("index.json"):
            raise OSError(5, "Input/output error")
        return real_replace(src, dst)

    monkeypatch.setattr(install.os, "replace", stuck)
    bad = install.run_steps(_FakeServe({"sass_textedit": {"ok": True, "text": "new"}}),
                            lesson, False, True, only_steps={"b"})
    assert bad and "stopped after 02_b.txt" in bad[0] and "from git" in bad[0]
    assert not [p for p in out.iterdir() if p.name.startswith(".")]


def test_steps_with_record_leave_a_lesson_they_do_not_name_alone(tmp_path):
    """--steps is shared by every lesson --only names: one whose steps it does
    not name gets no captures/ (a lesson that captures nothing ships none)."""
    lesson = _fake_lesson(tmp_path, [{"id": "a", "what": "w", "tool": "sass_textedit",
                                      "capture": {"text": "/text"}}])
    assert install.run_steps(_FakeServe(), lesson, False, True, only_steps={"other"}) == []
    assert not (tmp_path / "captures").exists()


def test_steps_with_record_refuse_a_capture_whose_build_they_left_out(tmp_path):
    steps = [{"id": "build", "what": "w", "tool": "project_build", "expect": [{"at": "/ok", "equals": True}],
              "args": {"gpu_type": "B300"}},
             {"id": "dump", "what": "w", "tool": "sass_textedit", "capture": {"text": "/text"}}]
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "dump"}})
    (tmp_path / "captures").mkdir()
    (tmp_path / "captures" / "index.json").write_text(json.dumps(
        {"schema": install.CAPTURES_SCHEMA, "lesson": "x", "files": [{"file": "01_dump.txt", "step": "dump"}]}))
    (tmp_path / "captures" / "01_dump.txt").write_text("recorded")
    bad = install.run_steps(serve, _fake_lesson(tmp_path, steps), False, True, only_steps={"dump"})
    assert bad and "left out the build step build" in bad[0]
    assert (tmp_path / "captures" / "01_dump.txt").read_text() == "recorded"   # the capture it refused kept
    # a build of another target, or one the lesson expects to refuse, neither
    # needs listing nor stands in for the target's own build
    other = {"id": "other", "what": "w", "tool": "project_build", "expect": [{"at": "/ok", "equals": True}],
             "args": {"target": "elsewhere", "gpu_type": "L4"}}
    refused = {"id": "refused", "what": "w", "tool": "project_build", "refusal": True,
               "expect": [{"at": "/ok", "equals": True}], "args": {"target": "$target", "gpu_type": "L4"}}
    lesson = _fake_lesson(tmp_path, [other, refused, steps[1]])
    assert install.run_steps(serve, lesson, False, True, {"$target": "t"}) == []
    assert install.run_steps(serve, lesson, False, True, {"$target": "t"}, only_steps={"dump"}) == []
    lesson = _fake_lesson(tmp_path, [steps[0], other, refused, steps[1]])
    bad = install.run_steps(serve, lesson, False, True, {"$target": "t"}, only_steps={"other", "refused", "dump"})
    assert bad and "left out the build step build" in bad[0]


def test_a_whole_record_numbers_its_captures_in_step_order_even_with_a_repeated_id(tmp_path):
    steps = [{"id": n, "what": "w", "tool": "sass_textedit", "capture": {"text": "/text"}} for n in "aba"]
    serve = _FakeServe({"sass_textedit": {"ok": True, "text": "dump"}})
    assert install.run_steps(serve, _fake_lesson(tmp_path, steps), False, True) == []
    rows = json.loads((tmp_path / 'captures' / 'index.json').read_text())["files"]
    assert [r["file"] for r in rows] == ["01_a.txt", "02_b.txt", "03_a.txt"]


def test_the_layout_test_reads_code_not_comments_and_keeps_each_kernel_in_one_section():
    code = _blank_comments('// extern "C" __global__ void quoted(float* o);\n'
                           'extern "C" __global__ void real(float* o) {\n  o[0] = 1;\n}\n')
    assert [a for a, _ in _kernel_bodies(code)] == [1]
    assert _kernel_bodies(code) == [(1, 3)]


def test_each_target_is_listed_under_its_part_title():
    """The project document gives each lesson's target its part's title as its group, the heading
    the picker and the breadcrumb list it under."""
    for root in SETS:
        names = install.lesson_order(root)
        doc = install.project_doc(root, [install.load_lesson(n, root) for n in names], "x")
        titles = {p["dir"].split("_", 1)[0]: p["title"] for p in install.index(root)["parts"]}
        assert [t["group"] for t in doc["targets"]] == [titles[n.split("-", 1)[0]] for n in names]
