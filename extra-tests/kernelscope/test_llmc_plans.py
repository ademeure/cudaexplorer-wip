"""The llm.c launch plans (examples/llmc/plans/), checked against the code
that writes them, the serve code that reads them, and the script that
installs them.

gen_plans.py writes one TOML plan per kernel of both llm.c bundles from
llm.c's own launch code, and install_plans.py posts them to a serve. Four
things can drift apart, and none of them fails loudly on its own:

  1. plans/ stops being the generator's output: a plan edited by hand, or a
     generator change nobody re-ran,
  2. a built kernel loses its plan, or a plan outlives its kernel,
  3. the serve's evaluator reads a plan differently from the generator (a
     different grid, block, shared memory or buffer size) or refuses it,
  4. the installer writes over a plan the serve already has, which is a
     user's edit.

Every plan is evaluated every time. The 149 evaluations take about 40 s in
one process, and a case that runs only behind a flag does not run.
"""
import importlib.util
import json
import os
import tomllib

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

from lineinfo_split import abi
from lineinfo_split import plan_eval

EX = os.path.normpath(os.path.join(HERE, "..", "..", "studio", "kernelscope", "examples", "llmc"))


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load_by_path("_llmc_gen_plans", os.path.join(EX, "gen_plans.py"))
inst = _load_by_path("_llmc_install_plans", os.path.join(EX, "install_plans.py"))

with open(os.path.join(EX, "plans", "manifest.json"), encoding="utf-8") as _f:
    MANIFEST = json.load(_f)["plans"]
with open(os.path.join(EX, "plans", "inventory.json"), encoding="utf-8") as _f:
    INVENTORY = json.load(_f)["projects"]


def _entry(row):
    """The inventory entry a manifest row was written for (nccl_all_reduce
    does not build here, so its one kernel comes from the generator)."""
    tgt = INVENTORY[row["project"]][row["target"]]
    if "entries" not in tgt:
        return {"symbol": gen.NCCL_SET_VECTOR["symbol"],
                "params": gen.NCCL_SET_VECTOR["params"]}
    hits = [e for e in tgt["entries"] if e["symbol"] == row["symbol"]]
    assert len(hits) == 1, row["plan"]
    return hits[0]


# ------------------------------------------------------------- 1 and 2

def test_plans_dir_is_the_generators_output(capsys):
    assert gen.main(["--check"]) == 0, capsys.readouterr().err


def test_every_built_kernel_has_exactly_one_plan():
    built = {(pid, tid, e["symbol"])
             for pid, targets in INVENTORY.items()
             for tid, t in targets.items() for e in t.get("entries") or []}
    rows = [(r["project"], r["target"], r["symbol"]) for r in MANIFEST
            if r["built"]]
    assert len(rows) == len(set(rows)), "a kernel with two plans"
    assert set(rows) == built
    assert len(built) == 148
    # the one target that does not build here still ships its kernel's plan
    unbuilt = [r for r in MANIFEST if not r["built"]]
    assert [(r["target"], r["kernel"]) for r in unbuilt] == [
        ("nccl_all_reduce", "set_vector")]
    for r in MANIFEST:
        assert os.path.isfile(os.path.join(EX, r["plan"])), r["plan"]


def test_every_random_fill_names_its_seed_and_its_salt():
    """The brief: a random input is a recipe with an explicit seed AND an
    explicit salt, so two buffers of one plan never draw the same stream by
    accident, and nothing depends on a serve default."""
    for r in MANIFEST:
        with open(os.path.join(EX, r["plan"]), "rb") as f:
            doc = tomllib.load(f)
        assert list(doc["args"]) == r["params"], r["plan"]
        streams = {}
        for name, v in doc["args"].items():
            if isinstance(v, dict) and v.get("fill") in ("randn", "rand"):
                assert "seed" in v and "salt" in v, f"{r['plan']}: {name}"
                streams.setdefault((v["seed"], v["salt"]), []).append(v)
        # one stream twice only for one tensor twice (AdamW's bf16 weights
        # and their float master copy): the same recipe, never another n
        for key, fills in streams.items():
            assert all(f == fills[0] for f in fills), \
                f"{r['plan']}: seed/salt {key} feeds two different buffers"


# ------------------------------------------------------------------- 3

def _params(row):
    out = []
    for name, (_n, spelling) in zip(row["params"], _entry(row)["params"]):
        info = abi.parse_param_type(spelling)
        assert info, f"{row['plan']}: no ABI type for {spelling!r}"
        out.append({"name": name, "kind": info["kind"], "elem": info["elem"],
                    "role": "input" if info["const"] else "output"})
    return out


def _launch_of(resolved):
    dims = abi.resolve_dims(resolved.get("dims"))

    def xyz(v):
        if isinstance(v, list) and v and isinstance(v[0], str) \
                and "num_sms" in v[0]:
            assert v[1:] in ([], [1], [1, 1]), v
            v = v[0]
        if isinstance(v, str):
            if "num_sms" in v:
                return v                  # symbolic: the run resolves it
            v = abi.eval_dim_csv(v, dims)
        v = [int(x) for x in (v if isinstance(v, list) else [v])]
        return v + [1] * (3 - len(v))

    sm = resolved.get("shmem") or 0
    return {"grid": xyz(resolved["grid"]), "block": xyz(resolved["block"]),
            "smem": sm if isinstance(sm, int) else abi.eval_dim(sm, dims)}


@pytest.mark.parametrize("row", MANIFEST, ids=[r["plan"][6:-5] for r in MANIFEST])
def test_the_serve_reads_each_plan_as_the_generator_wrote_it(row, tmp_path):
    res = plan_eval.evaluate({
        "plan_path": os.path.join(EX, row["plan"]), "format": "toml",
        "params": _params(row),
        "out_json": str(tmp_path / "p.resolved.json"),
        "out_h5": str(tmp_path / "p.inputs.h5"), "h5_rel": "p.inputs.h5",
        # the serve's own ceilings (docs/RUN_CAPS.md)
        "gen_buf_max_bytes": 4 << 30, "h5_max_elems": 64 << 20})
    assert res.get("ok"), f"{res.get('stage')}: {res.get('error')}"
    resolved = res["resolved"]
    assert _launch_of(resolved) == row["launch"]
    bufs = [a for a in resolved["args"] if a["kind"] == "buffer"]
    assert sum(a["count"] * abi.ELEM_BYTES[a["elem"]] for a in bufs) \
        == row["bytes"]
    # every buffer of a launch fits the run's 2 GiB ceiling
    assert row["bytes"] <= gen.RUN_MAX_TOTAL_BYTES
    assert [a["name"] for a in resolved["args"]] == row["params"]


# ------------------------------------------------------------------- 4

ROW_A = {"project": "p", "target": "t", "kernel": "k_a", "template_args": [],
         "symbol": "_Z3k_aPf", "params": ["out", "n"], "plan": "A.toml"}
ROW_B = dict(ROW_A, kernel="k_b", symbol="_Z3k_bPf", plan="B.toml")


class FakeServe:
    """The ops install_plans.py calls, over an in-memory serve."""

    def __init__(self, status="built", plans=None, build_ok=True,
                 names=("out", "n"), sass_patches=0, scan=None):
        self.status = status
        self.plans = dict(plans or {})     # symbol -> (format, source)
        self.build_ok = build_ok
        self.names = list(names)
        self.sass_patches = sass_patches   # None: the read fails
        # the pre-build scan rows project_entries lists for a target that is
        # not built (qualified names, no symbols); None: it lists none
        self.scan = scan
        # only an unedited earlier generated plan may be written over
        self.plans_overwritable = False
        # op -> how many more times the serve's hard timeout stops it
        # ("project_entries", "project_build", "plan read", "plan save")
        self.timeouts = {}
        # what a save the timeout stopped left behind: nothing (False), the
        # plan it was saving (True), or someone else's (format, source)
        self.save_lands = False
        # plan files the serve holds without their evaluation (resolved
        # state): what a save the hard timeout stopped after writing leaves
        self.unevaluated = set()
        self.calls = []

    def entries(self):
        return [{"symbol": s, "param_names": self.names}
                for s in ("_Z3k_aPf", "_Z3k_bPf")]

    def post(self, base, op, body, timeout=600):
        self.calls.append((op, dict(body)))
        key = op if op != "plan" else ("plan save" if "source" in body else "plan read")
        if self.timeouts.get(key):
            self.timeouts[key] -= 1
            if key == "plan save" and self.save_lands:
                self.plans[body["function"]] = (
                    (body["format"], body["source"]) if self.save_lands is True
                    else self.save_lands)
                self.unevaluated.add(body["function"])
            return {"ok": False, "stage": "timeout", "code": "timeout",
                    "error": f"{op} exceeded the 60s hard timeout; the operation "
                             "process was terminated"}
        if op == "project_entries":
            t = {"status": self.status, "artifact_name": "p__t_0123abcd"}
            if self.status == "built":
                t["entries"] = self.entries()
            elif self.scan is not None:
                t["entries"] = self.scan
            return {"ok": True, "targets": {"t": t}}
        if op == "project_build":
            if not self.build_ok:
                # a compile refusal names its reason only in stderr
                return {"ok": False, "stage": "compile", "code": "compile",
                        "stderr": "/w/t_1/proofroot-2/nccl_all_reduce.cu:18:10:"
                                  " fatal error: mpi.h: No such file or "
                                  "directory\n   18 | #include <mpi.h>\n"}
            self.status = "built"
            return {"ok": True, "entries": self.entries()}
        if op == "plan" and "source" not in body:
            have = self.plans.get(body["function"])
            if have is None:
                return {"ok": True, "exists": False, "generated": True,
                        "format": "toml", "source": "# generated default"}
            evaluated = body["function"] not in self.unevaluated
            return {"ok": True, "exists": True, "format": have[0],
                    "source": have[1],
                    "resolved": {"hash": "h"} if evaluated else None,
                    "resolved_stale": False}
        if op == "plan":
            # writing the very text the serve holds is not a clobber
            assert self.plans_overwritable or \
                self.plans.get(body["function"]) in (
                    None, (body["format"], body["source"])), "overwrote a plan"
            self.plans[body["function"]] = (body["format"], body["source"])
            self.unevaluated.discard(body["function"])
            broken = "BROKEN" in body["source"]
            return {"ok": True, "saved": True, "broken": broken,
                    "eval": {"ok": not broken, "stage": "parse",
                             "error": "bad"} if broken else {"ok": True}}
        raise AssertionError(f"unexpected op {op}")

    def get(self, base, path, timeout=60):
        self.calls.append(("GET " + path, {}))
        assert path == "patches?name=p__t_0123abcd", path
        if self.sass_patches is None:
            return {"ok": False, "stage": "history", "error": "corrupt"}
        return {"ok": True, "stack": list(range(1, self.sass_patches + 1)),
                "patches": {str(i): {} for i in
                            range(1, self.sass_patches + 1)}}

    def saves(self):
        return [b["function"] for op, b in self.calls
                if op == "plan" and "source" in b]


@pytest.fixture
def plan_files(tmp_path, monkeypatch):
    (tmp_path / "A.toml").write_text("grid = 1\n", encoding="utf-8")
    (tmp_path / "B.toml").write_text("grid = 2\n", encoding="utf-8")
    monkeypatch.setattr(inst, "HERE", str(tmp_path))
    return tmp_path


def _install(serve, **kw):
    said = []
    counts = inst.install("http://x", [ROW_A, ROW_B], post=serve.post,
                          get=serve.get, out=said.append, **kw)
    return counts, said


def test_the_installer_never_writes_over_a_plan_the_serve_has(plan_files):
    serve = FakeServe(plans={"_Z3k_aPf": ("python", "def init_once(): ...")})
    counts, said = _install(serve)
    assert counts == {"kept": 1, "installed": 1}
    assert serve.saves() == ["_Z3k_bPf"]
    assert serve.plans["_Z3k_aPf"] == ("python", "def init_once(): ...")
    assert serve.plans["_Z3k_bPf"] == ("toml", "grid = 2\n")
    assert any(s.startswith("kept") and "python plan" in s for s in said)
    # the save names its kernel exactly as the launch pane does
    save = [b for op, b in serve.calls if op == "plan" and "source" in b][0]
    assert save == {"project": "p", "target": "t", "function": "_Z3k_bPf",
                    "source": "grid = 2\n", "format": "toml"}


def test_every_shipped_plan_carries_its_own_fingerprint():
    for r in MANIFEST:
        with open(os.path.join(EX, r["plan"]), encoding="utf-8") as f:
            assert inst.unedited(f.read()), r["plan"]


def _old_generated(body="grid = 0\n"):
    return gen.with_fingerprint(
        "# p / t / k_a\n# Change the generator, not\n# this file.\n#\n" + body,
        "old")


def test_an_unedited_earlier_plan_is_updated_an_edited_one_kept(plan_files):
    old = _old_generated()
    edited = old.replace("grid = 0", "grid = 3")          # a user's edit
    assert inst.unedited(old) and not inst.unedited(edited)
    serve = FakeServe(plans={"_Z3k_aPf": ("toml", old),
                             "_Z3k_bPf": ("toml", edited)})
    counts, said = _install(serve, dry_run=True)
    assert counts == {"would": 1, "kept": 1}
    assert serve.saves() == []
    serve.plans.pop("_Z3k_aPf")                   # the fake refuses overwrites
    counts, said = _install(serve)
    assert serve.plans["_Z3k_bPf"] == ("toml", edited)
    assert any(s.startswith("kept") and "k_b" in s for s in said)


def test_the_update_saves_the_current_text(plan_files):
    serve = FakeServe(plans={"_Z3k_aPf": ("toml", _old_generated())})
    serve.plans_overwritable = True
    counts, said = _install(serve)
    assert counts == {"updated": 1, "installed": 1}
    assert serve.plans["_Z3k_aPf"] == ("toml", "grid = 1\n")


def test_a_second_install_changes_nothing(plan_files):
    serve = FakeServe()
    assert _install(serve)[0] == {"installed": 2}
    serve.calls.clear()
    assert _install(serve)[0] == {"unchanged": 2}
    assert serve.saves() == []


def test_an_unbuilt_target_is_built_before_its_plans_go_in(plan_files):
    serve = FakeServe(status="unbuilt")
    counts, said = _install(serve)
    assert counts == {"installed": 2}
    assert said[0] == "building   p/t (unbuilt) ..."
    ops = [op for op, _b in serve.calls]
    assert ops.index("project_build") < ops.index("plan")


def test_a_stale_target_is_rebuilt_only_when_that_drops_nothing(plan_files):
    """A build empties the target's SASS patch stack: the script rebuilds a
    stale target on its own only when that stack is empty."""
    serve = FakeServe(status="stale")
    counts, said = _install(serve)
    assert counts == {"installed": 2}
    assert said[0] == "building   p/t (stale) ..."
    ops = [op for op, _b in serve.calls]
    assert ops[:3] == ["project_entries", "GET patches?name=p__t_0123abcd",
                       "project_build"]
    for patches, reason in ((2, "would drop its 2 SASS patch(es)"),
                            (None, "its SASS patch stack could not be read "
                                   "(corrupt)")):
        serve = FakeServe(status="stale", sass_patches=patches)
        counts, said = _install(serve)
        assert counts == {"skipped": 2}
        assert "project_build" not in [op for op, _b in serve.calls]
        assert all(reason in s and "--rebuild-stale" in s for s in said), said
        serve = FakeServe(status="stale", sass_patches=patches)
        counts, said = _install(serve, rebuild_stale=True)
        assert counts == {"installed": 2}
        assert said[0] == "building   p/t (stale) ..."


def test_a_target_whose_source_lost_its_kernels_is_not_built(plan_files):
    """A user who replaced a target's source keeps the build they have: the
    serve's pre-build scan finds none of the plans' kernels there, so a
    build would change that build and install nothing."""
    for status in ("stale", "unbuilt"):
        serve = FakeServe(status=status, scan=[
            {"qualified_name": "kernel", "param_names": ["A", "B"]}])
        counts, said = _install(serve, rebuild_stale=True)
        assert counts == {"skipped": 2}, status
        assert [op for op, _b in serve.calls] == ["project_entries"]
        assert all(f"target {status}, and its source defines none of these "
                   "kernels" in s for s in said), said
    # a scan that finds no kernel at all is an answer too
    serve = FakeServe(status="stale", scan=[])
    counts, said = _install(serve, rebuild_stale=True)
    assert counts == {"skipped": 2}
    assert "project_build" not in [op for op, _b in serve.calls]
    # positive control: one of the kernels is still there (a namespace does
    # not hide it), so the target is built as before
    serve = FakeServe(status="stale", scan=[{"qualified_name": "ns::k_a"},
                                            {"qualified_name": "other"}])
    counts, said = _install(serve)
    assert counts == {"installed": 2}
    assert said[0] == "building   p/t (stale) ..."


def test_an_op_the_serves_hard_timeout_stopped_is_asked_once_more(plan_files):
    """On a loaded host the serve's own hard timeout stops an op (a plan
    save took 60 s during the fresh B300 demo install): each op is asked
    once more, and a second timeout is an error, named."""
    serve = FakeServe(status="unbuilt")
    serve.timeouts = {"project_entries": 1, "project_build": 1,
                      "plan read": 1, "plan save": 1}
    counts, said = _install(serve)
    assert counts == {"installed": 2}, said
    assert serve.plans["_Z3k_aPf"] == ("toml", "grid = 1\n")
    serve = FakeServe()
    serve.timeouts = {"plan read": 2}
    counts, said = _install(serve)
    assert counts == {"error": 1, "installed": 1}
    assert said[0].startswith("error") and "plan read" in said[0] \
        and "hard timeout" in said[0], said
    # a build that runs past it twice is named as such, not as a target
    # that does not build (train_gpt2 on the loaded B300 sandbox host)
    serve = FakeServe(status="unbuilt")
    serve.timeouts = {"project_build": 2}
    counts, said = _install(serve)
    assert counts == {"skipped": 2}
    assert all("ran past the serve's hard timeout twice" in s
               and "does not build here" not in s for s in said[1:]), said


def test_a_timed_out_build_is_not_repeated_over_a_new_patch(plan_files):
    """A build empties the SASS patch stack, and the serve's hard timeout
    can stop one that then finishes: the second try checks the stack again."""
    serve = FakeServe(status="stale")
    serve.timeouts = {"project_build": 1}
    real_get = serve.get
    reads = []

    def get(base, path, timeout=600):
        reads.append(path)
        if path.startswith("patches") and len(reads) > 1:
            serve.sass_patches = 1            # a patch applied meanwhile
        return real_get(base, path, timeout)
    serve.get = get
    counts, said = _install(serve)
    assert counts == {"skipped": 2}, said
    assert [op for op, _b in serve.calls].count("project_build") == 1
    assert all("1 SASS patch(es) appeared since" in x for x in said[1:]), said
    # positive control: no patch appeared, so it is asked once more
    serve = FakeServe(status="stale")
    serve.timeouts = {"project_build": 1}
    counts, said = _install(serve)
    assert counts == {"installed": 2}, said
    assert [op for op, _b in serve.calls].count("project_build") == 2


def test_a_timed_out_save_is_repeated_only_over_what_was_read(plan_files):
    # the stopped save landed: saving the same text again clobbers nothing,
    # and it evaluates the plan, so the next install finds nothing to do
    serve = FakeServe()
    serve.timeouts = {"plan save": 1}
    serve.save_lands = True
    assert _install(serve)[0] == {"installed": 2}
    assert _install(serve)[0] == {"unchanged": 2}
    # an earlier generated plan, updated: the serve still holds it
    serve = FakeServe(plans={"_Z3k_aPf": ("toml", _old_generated())})
    serve.plans_overwritable = True
    serve.timeouts = {"plan save": 1}
    assert _install(serve)[0] == {"updated": 1, "installed": 1}
    assert serve.plans["_Z3k_aPf"] == ("toml", "grid = 1\n")
    # a user's plan landed in between: left alone, and the kernel named
    serve = FakeServe()
    serve.timeouts = {"plan save": 1}
    serve.save_lands = ("python", "def init_once(): ...")
    counts, said = _install(serve)
    assert counts == {"error": 1, "installed": 1}
    assert serve.plans["_Z3k_aPf"] == ("python", "def init_once(): ...")
    assert said[0].startswith("error") and "k_a" in said[0], said


def test_a_plan_saved_but_never_evaluated_is_saved_again(plan_files):
    """The fresh B300 demo install left one plan file without its evaluation:
    the serve's hard timeout stopped the save after it wrote the file, and a
    run would not use such a plan. The next install saves the same text
    again, which evaluates it; it is not "unchanged"."""
    serve = FakeServe(plans={"_Z3k_aPf": ("toml", "grid = 1\n")})
    serve.unevaluated = {"_Z3k_aPf"}
    counts, said = _install(serve, dry_run=True)
    assert counts == {"would": 2}
    assert said[0].endswith("k_a: evaluate"), said
    counts, said = _install(serve)
    assert counts == {"evaluated": 1, "installed": 1}
    assert _install(serve)[0] == {"unchanged": 2}


def test_a_target_that_does_not_build_is_skipped_by_name(plan_files):
    serve = FakeServe(status="unbuilt", build_ok=False)
    counts, said = _install(serve)
    assert counts == {"skipped": 2}
    assert serve.saves() == []
    assert said[0] == "building   p/t (unbuilt) ..."
    skipped = [s for s in said if s.startswith("skipped")]
    assert len(skipped) == 2
    assert all(s.endswith(
        "does not build here (compile: nccl_all_reduce.cu:18:10: fatal "
        "error: mpi.h: No such file or directory)") for s in skipped), skipped


def test_no_build_and_dry_run_build_nothing_and_write_nothing(plan_files):
    for status in ("unbuilt", "stale"):
        for kw in ({"build": False}, {"dry_run": True},
                   {"dry_run": True, "rebuild_stale": True}):
            serve = FakeServe(status=status)
            counts, said = _install(serve, **kw)
            assert counts == {"skipped": 2}, (status, kw)
            assert not [op for op, _b in serve.calls
                        if op in ("project_build", "plan")], kw
            if kw.get("dry_run"):
                assert all("a real run builds it first" in s for s in said)
    serve = FakeServe()
    counts, _ = _install(serve, dry_run=True)
    assert counts == {"would": 2}
    assert serve.saves() == []


def test_a_kernel_whose_parameters_moved_is_skipped(plan_files):
    serve = FakeServe(names=("out", "count"))
    counts, said = _install(serve)
    assert counts == {"skipped": 2}
    assert serve.saves() == []
    assert "the plan's ['out', 'n']" in said[0]


def test_a_plan_that_does_not_evaluate_is_reported_broken(plan_files):
    (plan_files / "A.toml").write_text("BROKEN\n", encoding="utf-8")
    counts, said = _install(FakeServe())
    assert counts == {"broken": 1, "installed": 1}
    assert said[0].startswith("broken") and "parse: bad" in said[0]


def test_every_manifest_row_names_a_plan_the_installer_can_read():
    for r in MANIFEST:
        assert set(r) >= {"project", "target", "kernel", "template_args",
                          "symbol", "params", "plan"}, r
        assert r["plan"].startswith(f"plans/{r['project']}/{r['target']}/")
