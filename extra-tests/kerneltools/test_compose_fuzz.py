"""The composer's differential fuzzer (kerneltools.compose.fuzz, studio/kerneltools/docs/COMPOSE_FUZZ.md) on a fixed set
of seeds, each pinned to the digest of the files it renders. Rendering, the spec's loading, the arena's layout and
the fuzzer's own machinery (building, shrinking, judging) run everywhere. Composing reads registers through the
scheduler bundle, which a plain checkout lacks, so each seed's recorded outcome is checked only where it is there; with a KernelBox
boundary (KBOX_MCP_URL, KBOX_MCP_TOKEN_FILE and KG_LIVE=1) a test runs each composed seed beside its nvcc-built reference through the
KernelBox boundary, with a control that must differ."""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess

import pytest

from kerneltools.compose import spec as SP
from kerneltools.compose.fuzz import gen, gpu, run, specfuzz

# The composer's fixtures and the SASS editor's test kit come with the kerneltools test suite. Without them the
# tests of the fixtures' mutants skip, and nothing can compose.
try:
    import fixture_spec
except ImportError:
    fixture_spec = None
try:
    from sass_edit_testkit import sched_ok, toolchain_ok
except ImportError:
    def sched_ok():
        return False

    def toolchain_ok():
        return False


def need_fixtures():
    if fixture_spec is None:
        pytest.skip("needs the composer's test fixtures (fixture_spec)")

#: seed -> the digest of the files it renders (run.digest, its first 16 digits), the outcome the composer gave it
#: (``sig``, a refusal grouped as run.refusal_class groups it) and, for a composed one, its GPU outcome (``gpu``)
SEEDS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuzz_seeds.json")))
#: the fixtures' specfuzz mutants that raised instead of a named refusal until the composer refused them by name, each with words its
#: refusal must hold, which name what is bad: the spec's value, the cubin's file or the symbol
REFUSED_BY_NAME = {
    "functions/hi/cubin = 1.5": "function hi: cubin: expected a string without NUL bytes, not 1.5",
    "functions/pre/cubin = 18446744073709551616":
        "function pre: cubin: expected a string without NUL bytes, not 18446744073709551616",
    "functions/post/cubin = -1": "function post: cubin: expected a string without NUL bytes, not -1",
    "functions/pre/cubin = {}": "function pre: cubin: expected a string without NUL bytes, not {}",
    "functions/pre/cubin = []": "function pre: cubin: expected a string without NUL bytes, not []",
    "shell/cubin = 4294967296": "shell.cubin: expected a string without NUL bytes, not 4294967296",
    "functions/pre/symbol = [1, 2]": "function pre: symbol: expected a string without NUL bytes, not [1, 2]",
    "functions/pre gains 'symbol'": "function pre: symbol: expected a string without NUL bytes, not ",
    "functions/pre/symbol = 'x'": "runtime.cubin: cannot resolve symbol 'x'",
    "hi's cubin is missing": "/no-such.cubin: cannot read cubin",
    "hi's cubin is a directory": "/a-directory.cubin: cannot read cubin",
    "pre's cubin is truncated-64.cubin": "/truncated-64.cubin: ",
    "post's cubin is truncated-36978.cubin": "/truncated-36978.cubin: ",
    "post's cubin is flipped-27.cubin": "/flipped-27.cubin: ",
    "pre's cubin is flipped-35.cubin": "/flipped-35.cubin: ",
    "post's cubin is flipped-c7.cubin": "/flipped-c7.cubin: ",
    "post's cubin is a cubin of other kernels": "/shell.cubin: cannot resolve symbol 'mkc_post'",
    "a symbol ''": "invalid symbol name ''",
    "a symbol 'nothing_here'": "cannot resolve symbol 'nothing_here'",
    "a symbol 'mkc_main'": "cannot resolve symbol 'mkc_main'",
    "a symbol 'mkc_program_main'": "cannot resolve symbol 'mkc_program_main'",
    "a symbol 'mkc_program_wg3'": "cannot resolve symbol 'mkc_program_wg3'",
    "a symbol 'mkc_post'": "cannot resolve symbol 'mkc_post'",
    "a symbol 'mkc_pre'": "cannot resolve symbol 'mkc_pre'",
}


def _nvcc_ok() -> bool:
    try:
        got = subprocess.run([run.NVCC, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, TypeError, subprocess.TimeoutExpired):     # TypeError: no nvcc at all (run.NVCC is None)
        return False
    return "release 13.5" in got.stdout


def can_compose(test):
    """A compose needs nvcc to build the case, and the toolchain and the scheduler bundle to link it."""
    for mark in (pytest.mark.skipif(not toolchain_ok(), reason="needs cuda-edit, nvdisasm and the assembler"),
                 pytest.mark.skipif(not sched_ok(), reason="needs the sass_sched bundle"),
                 pytest.mark.skipif(not _nvcc_ok(), reason=f"needs CUDA 13.5's nvcc at {run.NVCC}")):
        test = mark(test)
    return test


@pytest.mark.parametrize("seed", sorted(SEEDS, key=int))
def test_a_seed_renders_the_files_its_outcome_was_recorded_for(seed):
    """A gen.py change that renders a kept seed otherwise changes what its outcome means: compose the seed
    again (the compose test below) and record its new digest and outcome."""
    assert run.digest(gen.render(gen.choose(int(seed))))[:16] == SEEDS[seed]["files"]


def test_every_dispatch_entry_of_a_case_runs():
    """Each table entry, others and init has a call the reference makes, so the GPU checks every component;
    the GPU half then refuses a case whose reference leaves one of those calls' regions as seeded."""
    for seed in range(300):
        c = gen.choose(seed)
        m, w3 = c["main"], c["wg3"]
        want = {f"main {s}" for s in m["table"]} | {e for e, i in (("main others", m["others"]),
                                                                   ("init", m["init"])) if i is not None}
        if w3:
            want |= {f"wg3 {s}" for s in w3["table"]} | ({"wg3 others"} if w3["others"] is not None else set())
        assert want <= {entry for _, entry in gen.runs(c)}, seed


def test_every_store_of_a_slot_word_folds_what_the_word_holds():
    """So each value stored there reaches the arena: an earlier __stcg's, and a callee's words under its caller's.
    Written over, a wrong one went unseen (s718, s699)."""
    for seed in range(60):
        for name, text in gen.render(gen.choose(seed)).items():
            if re.fullmatch(r"u\d+\.cu", name):
                stores = re.findall(r"(?:out\[(\d)\] (\S*)=|__stcg\(out \+ (\d),)( [^;]*);", text)
                assert stores, (seed, name)
                for word, op, stcg_word, value in stores:
                    assert op == "" and value.startswith(f" out[{word or stcg_word}] * {gen.MIX} + "), (seed, value)


def test_a_non_coherent_load_reads_only_the_params_which_no_kernel_writes():
    """A record's input may be an earlier record's output, written in the same launch, and what __ldg's
    LDG.E.CONSTANT returns of such bytes is undefined."""
    comp = {"name": "fz_c0", "kind": "cta", "nu": 4, "nf": 2, "feats": []}
    text = "\n".join(line for s in range(200) for line in gen.feature({"f": "ldg", "s": s}, gen.Scope(comp, 0)))
    of_params = re.findall(r"__ldg\(reinterpret_cast<const (?:uint32_t|uint4)\*>\(p\) \+ ", text)
    assert text.count("__ldg(") == len(of_params) > 200


@pytest.mark.parametrize("seed", sorted(SEEDS, key=int))
def test_a_cases_spec_loads_and_its_regions_stay_apart(tmp_path, seed):
    files = run.write_case(gen.choose(int(seed)), str(tmp_path))
    spec = SP.load(str(tmp_path / "spec.json"))
    assert {p.kind for p in spec.programs} == {"main", "wg3"}
    launch = json.loads(files["launch.json"])
    spans = sorted(tuple(v) for v in launch["regions"].values())
    assert all(off + size <= nxt for (off, size), (nxt, _) in zip(spans, spans[1:]))
    assert spans[-1][0] + spans[-1][1] <= launch["arena"] == len(files["arena.bin"])


@pytest.mark.parametrize("seed", [3, 5, 17])
def test_a_shrunk_case_keeps_only_what_its_programs_call(seed):
    """Seed 5's unit split keeps its one unit whole: a reduction equal to the case would shrink it forever."""
    c = gen.choose(seed)
    smaller = list(run.reductions(c))
    assert smaller and all(len(x["comps"]) <= len(c["comps"]) and x != c for x in smaller)
    for x in smaller:
        called = set(x["main"]["table"].values()) | ({x["main"]["others"], x["main"]["init"]} - {None})
        if x["wg3"]:
            called |= set(x["wg3"]["table"].values()) | ({x["wg3"]["others"]} - {None})
        names = [comp["name"] for comp in x["comps"]]
        called |= {names.index(x["comps"][i]["ccall"]) for i in called if x["comps"][i].get("ccall")}
        assert called == set(range(len(x["comps"]))) == {i for u in x["units"] for i in u["comps"]}
        for u in x["units"]:      # a component that calls another has it in its own unit
            callees = [names.index(x["comps"][i]["ccall"]) for i in u["comps"] if x["comps"][i].get("ccall")]
            assert set(callees) <= set(u["comps"])


def test_the_gpu_runner_names_the_regions_that_differ():
    launch = {"regions": {"a": [0, 8], "b": [8, 8]}}
    want = bytes(range(16))
    have = want[:12] + b"\xff" + want[13:]
    assert gpu.diff(launch, want, have) == [{"region": "b", "words": 1, "first": [[1, "0f0e0d0c", "0f0e0dff"]]}]


def test_the_gpu_runner_blames_the_composer_only_for_what_its_own_kernel_did():
    """A region the reference left as seeded makes the case invalid; then the composed kernel's own failure, its
    instability and its bytes decide, and a template unit whose two builds disagree makes the case toolchain's."""
    arena = bytes(16)
    x = {"launch": {"regions": {"a": [0, 8], "b": [8, 8]}, "runs": ["a", "b"]}, "arena": arena}
    ran, other = bytes([1] * 16), bytes([1] * 15 + [2])

    def ok(data, stable=True):
        return {"bytes": data, "stable": stable, "unstable_words": None if stable else 1}
    assert gpu.judge(x, ok(bytes([1] * 8 + [0] * 8)), ok(ran))["outcome"] == "invalid"     # b left as seeded
    assert gpu.judge(x, {"error": "trap"}, ok(ran))["outcome"] == "invalid"
    assert gpu.judge(x, ok(ran, stable=False), ok(ran))["outcome"] == "invalid"
    assert gpu.judge(x, ok(ran), {"error": "trap"})["outcome"] == "failed"
    assert gpu.judge(x, ok(ran), ok(ran, stable=False))["outcome"] == "unstable"
    assert gpu.judge(x, ok(ran), ok(ran))["outcome"] == "same"
    differs = gpu.judge(x, ok(ran), ok(other))
    assert differs["outcome"] == "differs" and [d["region"] for d in differs["diff"]] == ["b"]
    agree = gpu.toolchain(x, differs, {"u0.cu": (ok(ran), ok(ran))})
    assert agree["outcome"] == "differs" and agree["templates"]["u0.cu"]["verdict"] == "agree"
    for unit, twin in ((ok(other), ok(ran)), ({"error": "trap"}, ok(ran))):
        got = gpu.toolchain(x, differs, {"u0.cu": (ok(ran), ok(ran)), "u1.cu": (unit, twin)})
        assert (got["outcome"], got["composed_outcome"], got["templates"]["u1.cu"]["verdict"]) == \
            ("toolchain", "differs", "disagree")
    for unit, twin in (({"error": "trap"}, {"error": "trap"}), (ok(other, stable=False), ok(ran))):
        assert gpu.toolchain(x, differs, {"u0.cu": (unit, twin)})["outcome"] == "differs"


def test_the_gpu_runner_refuses_a_case_that_did_not_compose(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"outcome": "refused"}))
    with pytest.raises(ValueError, match="did not compose"):
        gpu.run(str(tmp_path / "gpu.jsonl"), [str(tmp_path)])


def _fake_tools(tmp_path, monkeypatch, nvcc_body):
    """An nvcc running ``nvcc_body`` and an nvlink that writes its output, both logging their arguments."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in (("nvcc", nvcc_body), ("nvlink", "")):
        (tools / name).write_text(f'#!/bin/sh\necho "$@" >> {tools}/{name}.log\n{body}\n'
                                  'while [ "$1" != -o ]; do shift; done; touch "$2"\n')
        (tools / name).chmod(0o755)
    monkeypatch.setattr(run, "NVCC", str(tools / "nvcc"))
    return tools


def test_a_reused_directory_builds_only_the_units_its_case_renders(tmp_path, monkeypatch):
    """A shrinker's step renders fewer units into a directory that may hold more: a stale one linked into the
    reference made a valid case invalid (nvlink: a multiple definition)."""
    tools = _fake_tools(tmp_path, monkeypatch, "")
    c = gen.choose(6)
    smaller = next(x for x in run.reductions(c) if len(x["units"]) < len(c["units"]))
    assert run.case(c, str(tmp_path / "case"), compose_it=False)["outcome"] == "built"
    (tools / "nvcc.log").unlink()
    (tools / "nvlink.log").unlink()
    assert run.case(smaller, str(tmp_path / "case"), compose_it=False)["outcome"] == "built"
    units = [k for k in range(len(smaller["units"]))]
    compiled = sorted(line.split()[-1] for line in (tools / "nvcc.log").read_text().splitlines())
    assert compiled == sorted(["ref_main.cu", "runtime.cu", "shell.cu"] + [f"u{k}.cu" for k in units] * 2 +
                              [f"ref_u{k}.cu" for k in units])
    ref_link = next(line for line in (tools / "nvlink.log").read_text().splitlines() if "-o ref.cubin" in line)
    assert sorted(ref_link.split()[3:]) == sorted(["ref_main.cubin"] + [f"ref_u{k}.cubin" for k in units])


def test_an_nvcc_past_its_time_makes_the_case_invalid_and_takes_its_children_with_it(tmp_path, monkeypatch):
    """A compose past its time is stopped the same way (run.run_capped)."""
    _fake_tools(tmp_path, monkeypatch, 'sleep 60 & echo $! > "$PWD/child.$$"; wait')
    monkeypatch.setattr(run, "TOOL_S", 1)
    monkeypatch.setattr(run, "NVCC_JOBS", 16)     # every nvcc at once, so the build takes one TOOL_S
    got = run.case(gen.choose(6), str(tmp_path / "case"), compose_it=False)
    assert got["outcome"] == "invalid" and "no result after 1 s" in got["msg"]
    children = [int(p.read_text()) for p in (tmp_path / "case").glob("child.*")]
    assert children
    for pid in children:     # gone, or a zombie its new parent has not reaped yet
        try:
            assert open(f"/proc/{pid}/stat").read().split(") ")[1][0] == "Z"
        except FileNotFoundError:
            pass


@pytest.fixture(scope="module")
def fixture_mutants(tmp_path_factory):
    """specfuzz's mutants of the composer's own fixtures, each run through the stages that read no bundle."""
    need_fixtures()
    hi, shell = (os.path.join(fixture_spec.FIXTURES, f) for f in ("probe_hi.cubin", "shell.cubin"))
    return specfuzz.mutants(fixture_spec.spec(), str(tmp_path_factory.mktemp("specfuzz")), random.Random(0), 60, hi,
                            shell)


def test_every_mutant_of_the_fixtures_spec_and_cubins_passes_the_first_stages_or_is_refused_by_name(fixture_mutants):
    """Every mutant passes or refuses by name (`Refused`); zero crashes."""
    assert len(fixture_mutants) > 60
    assert [r for r in fixture_mutants if r["outcome"] == "crash"] == []


@pytest.mark.parametrize("what", sorted(REFUSED_BY_NAME))
def test_a_bad_cubin_path_cubin_or_symbol_is_refused_by_name(fixture_mutants, what):
    """Each of these mutants is refused, and its refusal names what is bad, so `sass-compose: refused:`
    tells the user which value, cubin or symbol to fix."""
    rows = [r for r in fixture_mutants if r["what"] == what]
    assert rows and all(r["outcome"] == "refused" and REFUSED_BY_NAME[what] in r["msg"] for r in rows), rows


def test_nul_bytes_in_spec_or_cubin_paths_refuse():
    from kerneltools.compose import source as SR
    with pytest.raises(SP.Refused):
        SP.load("/tmp/bad\x00spec.json")
    with pytest.raises(SP.Refused):
        SR.Source("/tmp/bad\x00cubin.cubin", "sm_100a")


def test_a_cubin_path_is_a_string_or_a_path_object_and_any_other_value_is_refused_by_name():
    """Source takes a pathlib.Path, as main's did and as spec.load does, and refuses a value of any other type,
    naming it."""
    from pathlib import Path
    from kerneltools.compose import source as SR
    need_fixtures()
    hi = os.path.join(fixture_spec.FIXTURES, "probe_hi.cubin")
    assert SR.Source(Path(hi), "sm_100a").words == SR.Source(hi, "sm_100a").words
    for bad in (1.5, None, [hi]):
        with pytest.raises(SR.Refused, match=re.escape(f"invalid cubin path: {bad!r}")):
            SR.Source(bad, "sm_100a")


def _composed(tmp_path, seed):
    got = run.case(gen.choose(int(seed)), str(tmp_path / f"s{seed}"))
    assert got["outcome"] in ("composed", "refused"), got.get("msg")
    return got


@can_compose
@pytest.mark.parametrize("seed", sorted(SEEDS, key=int))
def test_a_case_composes_and_verifies_or_refuses_by_name(tmp_path, seed):
    got = _composed(tmp_path, seed)
    assert got["sig"] == SEEDS[seed]["sig"], got.get("msg")


SMOKE = r"""
#include <cstdint>
struct fz_plan { uint8_t* base; uint32_t recs, queue, wrecs, wqueue, init, nthreads; };
extern "C" __global__ void k_ref(const __grid_constant__ fz_plan p) {
  ((uint32_t*)p.base)[threadIdx.x] = threadIdx.x * 3u + p.init;
}
extern "C" __global__ void k_differs(const __grid_constant__ fz_plan p) {
  ((uint32_t*)p.base)[threadIdx.x] = threadIdx.x * 3u + p.init + (threadIdx.x == 77u);
}
"""


@pytest.mark.skipif(os.environ.get("KG_LIVE") != "1", reason="runs on a GPU through KernelBox: set KG_LIVE=1")
@can_compose
def test_composed_cases_leave_their_references_bytes_and_a_wrong_kernel_does_not(tmp_path):
    """On the boundary's GPU, which must run sm_100a (a B200)."""
    arch = gpu.served_arch()
    if arch != "sm_100a":
        pytest.skip(f"the fuzzer's cases are built for sm_100a (a B200), and the boundary's GPU runs {arch}")
    seeds = [seed for seed, want in SEEDS.items() if want["sig"] == "composed"]
    assert all("gpu" in SEEDS[seed] for seed in seeds)
    for seed in seeds:
        assert _composed(tmp_path, seed)["outcome"] == "composed"
    cases = [str(tmp_path / f"s{seed}") for seed in seeds]
    # the control: a kernel that writes one word more than its reference must be caught
    control = tmp_path / "control"
    shutil.copytree(cases[0], control)
    (control / "smoke.cu").write_text(SMOKE)
    subprocess.run([run.NVCC, "-arch=sm_100a", "-cubin", "-o", "smoke.cubin", "smoke.cu"], cwd=control, check=True)
    launch = json.loads((control / "launch.json").read_text())
    launch.update(grid=1, runs=[], shell={"cubin": "smoke.cubin", "kernel": "k_differs"},
                  ref={"cubin": "smoke.cubin", "kernel": "k_ref"}, templates=[])
    (control / "launch.json").write_text(json.dumps(launch))
    got = {r["case"]: r for r in gpu.run(str(tmp_path / "gpu.jsonl"), cases + [str(control)])}
    assert got[str(control)]["outcome"] == "differs", got[str(control)]
    assert [got[c]["outcome"] for c in cases] == [SEEDS[seed]["gpu"] for seed in seeds], got


def test_compose_spec_load_and_source_metadata_refuse_bad_inputs(tmp_path):
    from kerneltools.compose.source import Refused, Source

    with pytest.raises(Refused, match="expected a filesystem path"):
        SP.load(123)  # type: ignore[arg-type]

    # Bypass __init__ on Source with corrupt ELF bytes to test const3 and regcount fail-closed.
    s = Source.__new__(Source)
    s.path = str(tmp_path / "corrupt.cubin")
    s.arch = "sm_90"
    s.kernel = "k"
    s.data = b"\x7fELF" + b"\x00" * 16
    s.sections = {}
    with pytest.raises(Refused, match="malformed cubin"):
        _ = s.const3
    with pytest.raises(Refused, match="malformed cubin"):
        _ = s.regcount
