"""The shipped examples: what a new workspace gets, what New kernel offers, and the source rules
that keep their first builds quiet. No compiler or GPU."""
from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from pathlib import Path

import pytest

from lineinfo_split import starting_kernels, tutorial
from lineinfo_split.serve import kernel_templates as kt

ROOT = Path(__file__).resolve().parents[2]
DEMOS = ROOT / "studio/kernelscope/demos"
# FP32 rows that fast math compiles to their .FTZ forms (inline_sass/ftz_notes.py)
FP32_ROW = re.compile(r"^\s*(?:\{[^}]*\}\s*)?(?:@!?\w+\s+)?U?(?:FADD|FMUL|FFMA|FMNMX|FSETP|FSET)\d?\b(\S*)")


def test_new_workspace_gets_the_gallery_with_one_default_and_one_guest_kernel():
    rows = [r for r in starting_kernels.rows() if not r.retired]
    assert [r.name for r in rows if r.default] == ["demo_saxpy_fma"]
    # The door's preview shows a guest this kernel. Its comment says guests can only compile.
    assert [r.name for r in rows if r.guest] == ["guest_kernel"]
    # Turing's first kernel (scripts/install_examples.py) must stay in the set.
    assert "demo_plans_timing" in {r.name for r in rows}


def test_retired_rows_still_describe_older_copies():
    retired = {r.name: r for r in starting_kernels.rows() if r.retired}
    assert set(retired) == {"megakernel_llama3_sota", "megakernel_llama3_sota_ref"}
    # an older install's copy keeps building for B200, whatever the workspace's GPU
    assert starting_kernels.own_arch("megakernel_llama3_sota", "sm_100a") == "sm_100a"
    # no new workspace builds them, so a change to their files bakes nothing again
    assert not any(f.startswith("starting/llama1b") for f in starting_kernels._set_files())


def test_a_live_row_cannot_pin_a_retired_one(tmp_path):
    manifest = tmp_path / "starting_kernels.toml"
    manifest.write_text("""
[[kernel]]
source = "starting/saxpy_fma"
name = "first"
default = true
[[kernel]]
source = "starting/llama1b_b200_ref"
name = "old_ref"
retired = true
[[kernel]]
source = "starting/llama1b_b200_sass"
name = "live"
ref = "old_ref"
""")
    with pytest.raises(ValueError, match="retired"):
        starting_kernels.rows(manifest, DEMOS)


def test_new_kernel_offers_every_example_directory():
    offered = {t["text"] for t in kt.TEMPLATES.values()}
    for d in sorted(p for p in (DEMOS / "tutorial").iterdir() if p.is_dir()):
        assert (d / f"{d.name}.cu").read_text(encoding="utf-8") in offered, d.name
    guest = {r.source for r in starting_kernels.rows() if r.guest}
    for d in sorted(p for p in (DEMOS / "starting").iterdir() if p.is_dir() and p not in guest):
        source = d / f"{d.name}.cu"
        if source.is_file():                    # triton_dsl ships builds, not a source
            assert source.read_text(encoding="utf-8") in offered, d.name
    for source in sorted((DEMOS / "inline_sass").glob("demo*.cu")):
        assert source.read_text(encoding="utf-8") in offered, source.name


def test_tutorial_templates_bring_every_plan_and_build_setting():
    tutorials = [k for k, v in kt.TEMPLATES.items() if v.get("tutorial")]
    assert "tutorial_transpose_banks" in tutorials and "tutorial_scheduling" in tutorials
    for tid in tutorials:
        row = kt.TEMPLATES[tid]
        d = next(p for p in DEMOS.glob("*/" + tid.removeprefix("tutorial_")) if p.is_dir())
        plans = dict([kt.plan_for(tid, "x"), *kt.more_plans(tid, "x")])
        assert plans == {p.stem: p.read_text(encoding="utf-8") for p in d.glob("*.toml")}, tid
        build = json.loads((d / "build.json").read_text()) if (d / "build.json").is_file() else {}
        own = {k: v for k, v in build.items() if k in ("nvcc_policy", "extra_flags")}
        assert kt.build_settings(tid) == (own or None), tid
        assert row["min_sm"] >= int(build.get("min_sm") or 0), tid
    # A tutorial opens on the kernel it starts with, the one its source defines first.
    assert kt.TEMPLATES["tutorial_pipes"]["entry"] == "exp2_mufu"
    assert kt.TEMPLATES["tutorial_scheduling"]["entry"] == "rnn_steps"
    rows = {r["id"]: r for r in kt.catalog()}
    assert rows["tutorial_raw_sass"]["tutorial"] and rows["tutorial_raw_sass"]["min_sm"] == 120


def test_every_shipped_plan_parses():
    for tid in kt.TEMPLATES:
        shipped = [kt.plan_for(tid, "x")] if kt.plan_for(tid, "x") else []
        for _fn, text in shipped + kt.more_plans(tid, "x"):
            tomllib.loads(text)


def _closing(text, i, pair):
    """The index of the bracket that closes the one at ``i``."""
    depth = 0
    for j in range(i, len(text)):
        depth += (text[j] == pair[0]) - (text[j] == pair[1])
        if depth == 0:
            return j
    raise ValueError("unbalanced")


def _sass_rows(text):
    """Each row of a __sass__ block that has an else, as (line number, text)."""
    rows, at = [], 0
    while (start := text.find("__sass__(", at)) >= 0:
        body = text.index("{", _closing(text, start + len("__sass__"), "()"))
        end = _closing(text, body, "{}")
        at = end + 1
        if text[at:].lstrip().startswith("else"):
            first = text.count("\n", 0, body) + 1
            rows += [(first + k, line) for k, line in enumerate(text[body + 1:end].split("\n"))]
    return rows


def test_fast_math_examples_write_ftz_rows():
    """A block with an else is held to CUDA built with fast math, which flushes FP32 denormals.
    A row without .FTZ keeps them, and its first build prints a note."""
    checked = 0
    for tid, row in kt.TEMPLATES.items():
        if (row.get("build") or {}).get("nvcc_policy") in ("normal", "default"):
            continue
        for line, text in _sass_rows(row["text"]):
            m = FP32_ROW.match(text)
            if m:
                checked += 1
                assert ".FTZ" in m.group(1), f"{tid} line {line}: {text.strip()}"
    assert checked > 50


def test_shipped_tutorial_list_holds_the_working_tree():
    path = ROOT / "studio/kernelscope/scripts/tutorial_shipped.py"
    spec = importlib.util.spec_from_file_location("tutorial_shipped", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    shipped = json.loads((DEMOS / "tutorial/shipped_sources.json").read_text())
    assert shipped["generated_by"].startswith(path.relative_to(ROOT).as_posix()), shipped["generated_by"]
    listed = shipped["kernels"]
    for d in tutorial.installed_kernels():
        now = script._versions(ROOT, d.relative_to(ROOT).as_posix(), d.name, None, [])
        have = listed.get(d.name)
        assert have, f"{d.name} is missing: run {path.relative_to(ROOT)}"
        for key in ("source", "build"):
            assert set(now[key]) <= set(have[key]), f"{d.name} {key} changed: run {path.relative_to(ROOT)}"
        for fn, hashes in now["plans"].items():
            assert set(hashes) <= set(have["plans"].get(fn, ())), f"{d.name} {fn}.toml changed"


def test_docs_name_installed_kernels():
    names = {r.name for r in starting_kernels.rows() if not r.retired}
    for doc in ("docs/examples.md", "docs/clients.md", "docs/modal.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        # a kernel name in code, in bold or as a request's "name"
        for name in set(re.findall(r'[`*"\[]((?:demo|start|megakernel)_[a-z0-9_]+)[`*"\]]', text)):
            assert name in names, f"{doc} names {name}, which no install creates"
        for link in re.findall(r"\]\((\.\./studio/kernelscope/demos/[^)#]+)\)", text):
            assert (ROOT / "docs" / link).resolve().is_file(), f"{doc}: {link}"


def test_help_lists_no_retired_row_and_points_to_the_gallery(tmp_path):
    from types import SimpleNamespace
    from lineinfo_split.serve.tutorial_help import tutorials_reply
    status, out = tutorials_reply(SimpleNamespace(server=SimpleNamespace(data_dir=str(tmp_path))), None)
    assert status == 200
    listed = {r["name"] for r in out["tutorials"] + out["missing"]}
    assert listed == {r.name for r in starting_kernels.rows() if not r.guest and not r.retired}
    assert "tutorial_llama1b_b200_sass" in out["gallery"]["templates"]
    assert set(out["gallery"]["templates"]) == {k for k, v in kt.TEMPLATES.items() if v.get("tutorial")}


def test_dry_run_refuses_a_template_for_other_arches_on_a_cpu_serve(monkeypatch):
    """With no GPU selected and no boundary to ask, a dry run checks the serve's own arch, as the create does."""
    from types import SimpleNamespace
    from rsi_core import mcp
    from lineinfo_split import kbox_client
    from lineinfo_split.serve.catalog_ops import _template_floor
    monkeypatch.setattr(kbox_client, "cached_probe", lambda *a, **k: None)
    monkeypatch.setattr(kbox_client, "probe", lambda *a, **k: None)
    monkeypatch.setattr(mcp, "is_named_boundary", lambda: False)
    cfg = SimpleNamespace(gpu_type=None, compile_only=None, arch="sm_120a")
    for dry in (True, False):
        status, reply = _template_floor(cfg, "tutorial_llama1b_b200_sass", {"name": "k"}, dry)
        assert status == 409 and reply["code"] == "template_unavailable", (dry, reply)
    assert _template_floor(SimpleNamespace(gpu_type=None, compile_only=None, arch="sm_100a"),
                           "tutorial_llama1b_b200_sass", {"name": "k"}, True) is None
    # A named boundary not yet probed may run another GPU, so the dry run leaves the check to the create.
    monkeypatch.setattr(mcp, "is_named_boundary", lambda: True)
    assert _template_floor(cfg, "tutorial_llama1b_b200_sass", {"name": "k"}, True) is None
