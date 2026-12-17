"""The gate's own gate."""
import importlib.util
import os
import pathlib
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2] / "studio" / "kernelscope"
_SCRIPT = _ROOT / "scripts" / "ci_verify.py"


def _load():
    spec = importlib.util.spec_from_file_location("ci_verify_under_test",
                                                  _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CV = _load()

ARCH, MODE = "sm_89", "shim"


class Fn:
    """Stands in for verify.FuncEquiv."""

    def __init__(self, func, identical=True, orig_count=10, split_count=10,
                 first_diff=None, first_encoding_diff=None):
        self.func = func
        self.identical = identical
        self.orig_count = orig_count
        self.split_count = split_count
        self.first_diff = first_diff
        self.first_encoding_diff = first_encoding_diff


class Rep:
    """Stands in for verify.EquivReport."""

    def __init__(self, functions, identical=None, sections_identical=True,
                 section_diffs=()):
        self.functions = list(functions)
        self.identical = (all(f.identical for f in self.functions)
                          if identical is None else identical)
        self.sections_identical = sections_identical
        self.section_diffs = list(section_diffs)
        self.orig_error = None
        self.split_error = None


FP = {"counts": (832, 832), "row": 152,
      "opcodes": ("IMNMX.U32", "IADD3"), "text": True, "why": "measured"}


def _known(stage="file", file="softmax_forward.cu", sym="_Z7kernel7v",
           fp=None):
    return {(ARCH, MODE, stage, file, sym): dict(fp or FP)}


def _diverging(sym="_Z7kernel7v", row=152, orig="IMNMX.U32 R0, R35, UR6, PT",
               split="IADD3 R36, R35, c[0x0][0x0], RZ", counts=(832, 832)):
    return Fn(sym, identical=False, orig_count=counts[0],
              split_count=counts[1], first_diff=(row, orig, split))


# 1. the unattributed file-level difference
def test_a_pair_that_is_not_identical_fails_even_when_every_function_is():
    """verify_equivalence's section-byte tier is the backstop for the differences the
    per-function diff CANNOT see — dropped rows, moved branch targets, a duplicate
    .text."""
    rep = Rep([Fn("_Z1av"), Fn("_Z1bv")], identical=False,
              sections_identical=False,
              section_diffs=[{"section": ".nv.constant0"}])
    v = CV.classify("file", "x.cu", rep, ARCH, MODE, known={})
    assert v.problems, "an unattributed file-level difference must be a problem"
    assert ".nv.constant0" in v.problems[0], v.problems
    assert v.flag.strip() == "!!"


def test_an_unexplained_non_identity_is_a_problem_too():
    """Not identical, every parsed function identical, and no section diff
    naming a reason — the backstop fired somewhere the structured evidence
    does not reach. That is the last shape that may be quietly forgiven."""
    rep = Rep([Fn("_Z1av")], identical=False, sections_identical=True,
              section_diffs=[])
    v = CV.classify("file", "x.cu", rep, ARCH, MODE, known={})
    assert v.problems and "no section diff explains it" in v.problems[0]


def test_an_all_identical_pair_stays_clean():
    """The counterexample: the check above must not fire on a good pair."""
    rep = Rep([Fn("_Z1av"), Fn("_Z1bv")])
    v = CV.classify("file", "x.cu", rep, ARCH, MODE, known={})
    assert v.problems == []
    assert v.flag.strip() == "OK"
    assert v.identical == v.total == 2


# 2. the allowlist exempted a symbol, not a divergence
def test_the_measured_divergence_is_accepted():
    known = _known()
    rep = Rep([_diverging()])
    v = CV.classify("file", "softmax_forward.cu", rep, ARCH, MODE, known=known)
    assert v.problems == [], v.problems
    assert v.known_here == ["_Z7kernel7v"]
    assert v.matched == [(ARCH, MODE, "file", "softmax_forward.cu",
                          "_Z7kernel7v")]


@pytest.mark.parametrize("kw,expect", [
    (dict(counts=(832, 833)), "instruction counts"),
    (dict(row=999), "first differs at row"),
    (dict(orig="LDG.E R0, [R2]"), "first diff is"),
    (dict(split="STG.E [R2], R0"), "first diff is"),
])
def test_an_allowlisted_divergence_that_changed_shape_is_unexpected_again(
        kw, expect):
    """Keyed on the symbol alone, the table exempted a FUNCTION from all
    future scrutiny: unrelated wrong code in the same kernel passed."""
    known = _known()
    v = CV.classify("file", "softmax_forward.cu", Rep([_diverging(**kw)]),
                    ARCH, MODE, known=known)
    assert v.unexpected, f"changing {kw} must not stay allowlisted"
    assert "the divergence CHANGED" in v.unexpected[0]
    assert expect in v.unexpected[0], v.unexpected[0]
    assert v.matched == []


def test_a_text_divergence_does_not_satisfy_an_encoding_only_fingerprint():
    known = _known(fp={**FP, "text": False})
    v = CV.classify("file", "softmax_forward.cu", Rep([_diverging()]),
                    ARCH, MODE, known=known)
    assert v.unexpected and "TEXT" in v.unexpected[0]


def test_a_register_renumber_alone_does_not_break_the_fingerprint():
    """Deliberate scope: registers are not pinned, because a renumber across a
    CUDA patch release is not a new finding and pinning it rots the table."""
    v = CV.classify("file", "softmax_forward.cu",
                    Rep([_diverging(orig="IMNMX.U32 R9, R31, UR2, PT",
                                    split="IADD3 R7, R31, c[0x0][0x0], RZ")]),
                    ARCH, MODE, known=_known())
    assert v.problems == [] and v.known_here


def test_an_exemption_measured_in_one_stage_does_not_cover_the_other():
    """Same reasoning that put PARSE MODE on the key: an exemption
    measured under the single-file split never described the whole-tree one."""
    known = _known(stage="file")
    v = CV.classify("tree", "softmax_forward.cu", Rep([_diverging()]),
                    ARCH, MODE, known=known)
    assert v.unexpected == ["_Z7kernel7v"]


def test_an_exemption_measured_in_one_parse_mode_does_not_cover_the_other():
    v = CV.classify("file", "softmax_forward.cu", Rep([_diverging()]),
                    ARCH, "cuda", known=_known())
    assert v.unexpected == ["_Z7kernel7v"]


# 3. an allowlisted kernel that vanished
def test_an_allowlisted_kernel_that_is_never_compiled_is_reported_missing():
    """Not an exemption that rotted — a kernel that vanished.  It is absent
    from BOTH the identical and the divergent side, so nothing else notices."""
    known = _known()
    probs, missing, new = CV.stage_problems(
        "file", ARCH, MODE, files_verified=1,
        seen=[("x.cu", "_Z1av")], matched=[], stale=[],
        inventory=[("x.cu", "_Z1av")], known=known)
    assert any("not compiled at all" in p for p in probs), probs


def test_a_stale_allowlist_entry_still_fails():
    key = (ARCH, MODE, "file", "softmax_forward.cu", "_Z7kernel7v")
    probs, _, _ = CV.stage_problems(
        "file", ARCH, MODE, files_verified=1,
        seen=[("softmax_forward.cu", "_Z7kernel7v")], matched=[], stale=[key],
        inventory=[("softmax_forward.cu", "_Z7kernel7v")], known=_known())
    assert any("now IDENTICAL" in p for p in probs), probs
    # ...and a stale entry is NOT also reported missing: it was compiled.
    assert not any("not compiled at all" in p for p in probs), probs


def test_classify_marks_an_allowlisted_but_identical_function_stale():
    v = CV.classify("file", "softmax_forward.cu", Rep([Fn("_Z7kernel7v")]),
                    ARCH, MODE, known=_known())
    assert v.stale == [(ARCH, MODE, "file", "softmax_forward.cu",
                        "_Z7kernel7v")]


# 4. a count where a SET was meant
def test_swapping_one_kernel_for_an_unrelated_one_keeps_the_count_and_fails():
    """The exact hole: remove the allowlisted kernel, add an unrelated
    identical one, and the total is still 55 with no stale entry."""
    inventory = [("x.cu", "_Z1av"), ("x.cu", "_Z1bv")]
    seen = [("x.cu", "_Z1av"), ("x.cu", "_Z9strangerv")]
    probs, missing, new = CV.stage_problems(
        "file", ARCH, MODE, files_verified=1, seen=seen, matched=[], stale=[],
        inventory=inventory, known={})
    assert len(seen) == len(inventory), "the count alone is unchanged"
    assert any("inventory does not match" in p for p in probs), probs
    assert missing == [("x.cu", "_Z1bv")]
    assert new == [("x.cu", "_Z9strangerv")]


def test_a_matching_inventory_raises_nothing():
    inventory = [("x.cu", "_Z1av"), ("x.cu", "_Z1bv")]
    probs, missing, new = CV.stage_problems(
        "file", ARCH, MODE, files_verified=1, seen=list(reversed(inventory)),
        matched=[], stale=[], inventory=inventory, known={})
    assert probs == [] and missing == [] and new == []


def test_no_file_verified_is_not_a_pass():
    probs, _, _ = CV.stage_problems("file", ARCH, MODE, files_verified=0,
                                    seen=[], matched=[], stale=[],
                                    inventory=[], known={})
    assert any("empty corpus is not a passing gate" in p for p in probs), probs


# 5. EXPECT_KERNELS=0
@pytest.mark.parametrize("value", ["0", "-3", "", "  ", "abc"])
def test_expect_kernels_can_no_longer_switch_the_check_off(value):
    problem = CV.expect_env_problem(value, 55)
    if value.strip() == "":
        assert problem == "", "unset is fine — the inventory is the expectation"
    else:
        assert problem, f"{value!r} must be refused"


def test_expect_kernels_must_agree_with_the_pinned_inventory():
    assert "one was edited without the other" in CV.expect_env_problem("54", 55)
    assert CV.expect_env_problem("55", 55) == ""


def test_an_empty_inventory_file_is_refused(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("# nothing but comments\n\n", encoding="utf-8")
    assert CV.load_inventory(str(p)) == []
    rc = CV.main(["ci_verify", ARCH, str(tmp_path), str(p)])
    assert rc == 1, "a gate with an empty expectation passes on an empty corpus"


def test_a_malformed_inventory_line_is_refused(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("adamw.cu\n", encoding="utf-8")
    with pytest.raises(ValueError):
        CV.load_inventory(str(p))


# 6. the new stage's own anti-vacuity check
def test_a_tree_stage_that_rewrote_no_header_is_reported_vacuous():
    assert CV.tree_vacuity_problems({"a.cu": [], "b.cu": []})
    assert CV.tree_vacuity_problems({"a.cu": ["common.h"],
                                     "b.cu": ["common.h"]}) == []
    assert CV.tree_vacuity_problems({}) == []


def test_the_header_rule_is_universal_not_existential():
    """"At least one file rewrote a header" would pass while ten of eleven
    silently became no-ops, which is most of the vacuity back."""
    probs = CV.tree_vacuity_problems({"a.cu": [], "b.cu": ["common.h"]})
    assert probs, "one good file must not vouch for the rest"
    assert "a.cu" in probs[0] and "1 of 2" in probs[0]


# what the first version of this gate still let through
def test_a_section_difference_is_not_hidden_by_an_allowlisted_divergence():
    """The check was `not rep.identical and ALL functions identical`, so one
    allowlisted divergence hid every unproven ELF section difference in the
    same cubin."""
    rep = Rep([_diverging()], identical=False, sections_identical=False,
              section_diffs=[{"section": ".nv.constant0"}])
    v = CV.classify("file", "softmax_forward.cu", rep, ARCH, MODE,
                    known=_known())
    assert v.known_here == ["_Z7kernel7v"], "the known divergence still matches"
    assert v.problems, "the section difference must still be accounted"
    assert ".nv.constant0" in v.problems[0]


def test_the_sections_a_known_divergence_drags_in_are_declared_not_assumed():
    """A real divergence stops `_prove_metadata_diffs` (all-or-nothing per
    file) from clearing the genuinely path-derived sections, so they arrive
    unproven with it. The entry DECLARES that set; anything else is residue."""
    fp = {**FP, "sections": (".strtab", ".text._Z7kernel7v")}
    declared = Rep([_diverging()], identical=False, sections_identical=False,
                   section_diffs=[{"section": ".strtab"},
                                  {"section": ".text._Z7kernel7v"}])
    v = CV.classify("file", "softmax_forward.cu", declared, ARCH, MODE,
                    known=_known(fp=fp))
    assert v.problems == [], v.problems

    # ...and one section MORE than was declared still fails
    plus = Rep([_diverging()], identical=False, sections_identical=False,
               section_diffs=[{"section": ".strtab"},
                              {"section": ".nv.constant0"}])
    v2 = CV.classify("file", "softmax_forward.cu", plus, ARCH, MODE,
                     known=_known(fp=fp))
    assert v2.problems and ".nv.constant0" in v2.problems[0]
    assert ".strtab" not in v2.problems[0], "the declared one is subtracted"


def test_an_unmatched_fingerprint_declares_no_sections():
    """The subtraction is keyed on MATCHED entries only: a divergence whose
    shape changed cannot also license its section footprint."""
    fp = {**FP, "sections": (".strtab",)}
    rep = Rep([_diverging(row=999)], identical=False,
              sections_identical=False,
              section_diffs=[{"section": ".strtab"}])
    v = CV.classify("file", "softmax_forward.cu", rep, ARCH, MODE,
                    known=_known(fp=fp))
    assert v.matched == []
    assert any(".strtab" in p for p in v.problems), v.problems


def test_a_clean_pair_reports_no_section_problem():
    rep = Rep([Fn("_Z1av")], sections_identical=True, section_diffs=[])
    assert CV.classify("file", "x.cu", rep, ARCH, MODE, known={}).problems == []


def test_a_changed_fingerprint_is_not_also_called_never_compiled():
    """A true failure with a false reason printed beside it is a diagnostic
    nobody can trust: the kernel WAS compiled, its divergence changed."""
    key = (ARCH, MODE, "file", "softmax_forward.cu", "_Z7kernel7v")
    probs, _, _ = CV.stage_problems(
        "file", ARCH, MODE, files_verified=1,
        seen=[("softmax_forward.cu", "_Z7kernel7v")],
        matched=[], stale=[],                     # neither: fingerprint changed
        inventory=[("softmax_forward.cu", "_Z7kernel7v")], known=_known())
    assert not any("not compiled at all" in p for p in probs), probs


def test_an_allowlisted_kernel_absent_from_seen_is_still_reported():
    """...and the counterexample, so the fix above did not just delete the
    check."""
    probs, _, _ = CV.stage_problems(
        "file", ARCH, MODE, files_verified=1, seen=[("x.cu", "_Z1av")],
        matched=[], stale=[], inventory=[("x.cu", "_Z1av")], known=_known())
    assert any("not compiled at all" in p for p in probs), probs


# the checked-in expectation itself
def test_the_pinned_inventory_is_wellformed_and_covers_the_corpus():
    path = _ROOT / "scripts" / "ci_expect_llmc.txt"
    inv = CV.load_inventory(str(path))
    assert len(inv) == 55, "the documented llm.c total"
    # against the RAW lines: load_inventory already returns sorted(set(...)),
    # so asserting uniqueness on its output could not fail
    raw = [ln.split("#", 1)[0].strip()
           for ln in path.read_text(encoding="utf-8").splitlines()]
    raw = [ln for ln in raw if ln]
    assert len(raw) == len(set(raw)) == 55, "duplicate line in the inventory"
    files = {f for f, _ in inv}
    assert len(files) == 11, sorted(files)
    assert all(f.endswith(".cu") for f in files)
    assert all(s.startswith("_Z") for _, s in inv), "mangled symbols"


def test_every_allowlisted_symbol_exists_in_the_pinned_inventory():
    """A fingerprint for a symbol the corpus does not contain is a typo that
    would otherwise surface only as 'not compiled at all'."""
    inv = set(CV.load_inventory(str(_ROOT / "scripts" / "ci_expect_llmc.txt")))
    # the live table is empty (55/55 in both modes); the
    # retired entry keeps this loop non-vacuous and is held to the same rule
    table = dict(CV.RETIRED_DIVERGENT, **CV.KNOWN_DIVERGENT)
    assert table, "an empty allowlist makes this loop vacuous"
    for arch, mode, stage, f, sym in table:
        assert (f, sym) in inv, f"{f}:{sym} is allowlisted but not pinned"
        assert stage in CV.STAGES, stage


def test_the_allowlist_covers_both_stages_for_the_same_finding():
    """The one known divergence is a TOOLKIT selection difference, so it must
    be declared for both stages — and it reproduces identically in both, which
    is itself the evidence it is not the split."""
    by_stage = {}
    table = dict(CV.RETIRED_DIVERGENT, **CV.KNOWN_DIVERGENT)
    for (arch, mode, stage, f, sym), fp in table.items():
        by_stage.setdefault((arch, mode, f, sym), {})[stage] = fp
    for who, seen in by_stage.items():
        assert set(seen) == set(CV.STAGES), f"{who} declared only for {set(seen)}"
        assert seen["file"] == seen["tree"], who


# the gate test must stay a caller
def test_the_gate_test_delegates_instead_of_embedding_its_judgement():
    """The regression this whole file exists to prevent: judgement that cannot
    be imported cannot be tested, and five holes lived in the old shell
    wrapper's heredoc. tests/test_ci_verify_llmc.py runs the gate; it must
    call this module and refuse an empty fixture, not judge by itself."""
    src = (pathlib.Path(__file__).with_name("test_ci_verify_llmc.py")).read_text(encoding="utf-8")
    code = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    assert any('"scripts/ci_verify.py"' in ln for ln in code), \
        "the gate test must actually INVOKE the module, not just mention it"
    assert any("st_size == 0" in ln for ln in code), \
        "an EMPTY fixture file must fail, not compile to zero kernels"
    assert not (_ROOT / "scripts" / "ci_verify.sh").exists(), \
        "the shell wrapper was retired; the pytest gate is the one entry point"


def _inv(tmp_path, line="x.cu _Z1av\n"):
    p = tmp_path / "inv.txt"
    p.write_text(line, encoding="utf-8")
    return str(p)


def test_main_runs_the_file_stage_and_then_the_tree_stage(tmp_path,
                                                          monkeypatch):
    """Behavioural, not textual: an earlier version only looked for the
    `run_tree` assignment, so deleting the run_stage("tree") call left it
    green."""
    monkeypatch.delenv("SKIP_TREE", raising=False)
    calls = []

    def fake(stage, *a, **k):
        calls.append(stage)
        return [], ({"x.cu": ["common.h"]} if stage == "tree" else {})

    monkeypatch.setattr(CV, "run_stage", fake)
    rc = CV.main(["ci_verify", ARCH, str(tmp_path), _inv(tmp_path)])
    assert calls == ["file", "tree"]
    assert rc == 0


def test_skipping_the_production_stage_is_not_a_pass(tmp_path, monkeypatch,
                                                     capsys):
    """A CI reading only the exit status must not record a green core gate
    after checking only the transformation this gate calls vacuous."""
    monkeypatch.setenv("SKIP_TREE", "1")
    calls = []
    monkeypatch.setattr(CV, "run_stage",
                        lambda stage, *a, **k: (calls.append(stage), ([], {}))[1])
    rc = CV.main(["ci_verify", ARCH, str(tmp_path), _inv(tmp_path)])
    out = capsys.readouterr().out
    assert calls == ["file"]
    assert rc == 2, "not 0 — the production stage did not run"
    # "PASS:" the verdict, not the word inside "this is not a PASS."
    assert "PASS:" not in out and "INCOMPLETE" in out


def test_the_tree_stage_is_wired_to_split_tree_and_the_linked_pair(
        tmp_path, monkeypatch):
    """The tree stage's wiring under the ONE proof form (fix7): split_tree with the corpus
    as project root, both sides of the pair compiled through the flipped proof link with
    IDENTICAL argv (extra == extra_split), the split side handed in precompiled, and the
    header inventory computed from the emit."""
    from lineinfo_split import splitter as sp
    from lineinfo_split import verify as vf
    seen = {}
    files = [types.SimpleNamespace(path="main.cu", orig_src="a",
                                   output_src="a"),
             types.SimpleNamespace(path="common.h", orig_src="c",
                                   output_src="d")]

    def fake_split_tree(path, **kw):
        seen["split"] = (path, kw)
        return types.SimpleNamespace(files=files, stmts_transformed=7)

    def fake_pair(link, orig_root, split_root, main_rel, **kw):
        seen["pair"] = (link, orig_root, split_root, main_rel, kw)
        return (os.path.join(link, main_rel), ["-I", link],
                None, types.SimpleNamespace(returncode=0, stderr=""))

    def fake_verify(orig, split, **kw):
        seen["verify"] = (orig, split, kw)
        return Rep([Fn("_Z1av")])

    monkeypatch.setattr(sp, "split_tree", fake_split_tree)
    monkeypatch.setattr(vf, "compile_linked_pair", fake_pair)
    monkeypatch.setattr(vf, "verify_equivalence", fake_verify)

    rep, nsplit, hdr = CV.verify_one("tree", "/c/main.cu", "/c", ARCH, 890,
                                     str(tmp_path))
    assert seen["split"][1]["project_root"] == "/c"
    link, orig_root, split_root, main_rel, pkw = seen["pair"]
    assert orig_root == "/c" and main_rel == "main.cu"
    assert split_root == seen["split"][1]["shadow_dir"], \
        "the pair's split side must be the tree the split emitted"
    assert pkw["base_extra"] == ["-I", "/c"]
    v_orig, v_split, vkw = seen["verify"]
    assert v_orig == v_split == os.path.join(link, "main.cu"), \
        "both sides must be the ONE link spelling"
    assert vkw["extra"] == vkw["extra_split"] == ["-I", link], \
        "identical argv IS the proof form"
    assert vkw["reuse_orig"] is True and vkw["split_result"] is not None
    assert hdr == ["common.h"], "only the file whose output actually changed"
    assert nsplit == 7


# 7. files verified in parallel: the same verdict, the same report
@pytest.mark.parametrize("value, cpus, want", [
    (None, 24, 4), ("", 24, 4), ("  ", 2, 2), (None, None, 1), ("1", 24, 1), ("7", 2, 7)])
def test_jobs_come_from_ci_verify_jobs(value, cpus, want):
    assert CV.jobs_from_env(value, cpus) == want


@pytest.mark.parametrize("value", ["0", "-2", "abc", "2.5"])
def test_a_bad_ci_verify_jobs_is_refused(value):
    with pytest.raises(ValueError):
        CV.jobs_from_env(value, 24)


def test_a_pooled_stage_judges_and_reports_exactly_as_the_serial_one(
        tmp_path, monkeypatch, capsys):
    """The pool only moves verify_one; the judging, the printing and their order stay the
    serial path's."""
    import concurrent.futures
    import threading
    for n in ("a.cu", "b.cu", "c.cu", "d.cu"):
        (tmp_path / n).write_text("// k\n")
    gate = {n: threading.Event() for n in ("a.cu", "b.cu", "c.cu", "d.cu")}
    order = ["d.cu", "c.cu", "b.cu", "a.cu"]

    def fake(stage, path, corpus, arch, arch_num, tmp):
        name = os.path.basename(path)
        if pooled:                        # finish in reverse file order
            i = order.index(name)
            if i:
                assert gate[order[i - 1]].wait(10)
        try:
            if name == "c.cu":
                raise ValueError("boom in " + name)
            if name == "d.cu":
                r = Rep([Fn("_Z1dv")])
                r.split_error = "nvcc: error"
                return r, 1, []
            fns = [Fn("_Z1" + name[0] + "v", identical=(name == "a.cu"))]
            return Rep(fns), 3, (["common.h"] if stage == "tree" else [])
        finally:
            gate[name].set()

    monkeypatch.setattr(CV, "verify_one", fake)
    inv = [("a.cu", "_Z1av"), ("b.cu", "_Z1bv"), ("d.cu", "_Z1dv")]
    out = {}
    for pooled in (False, True):
        for g in gate.values():
            g.clear()
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            got = CV.run_stage("tree", str(tmp_path), ARCH, MODE, 890,
                               str(tmp_path / "w"), inv,
                               pool=ex if pooled else None)
        out[pooled] = (got, capsys.readouterr().out)
    assert out[True] == out[False]
    problems, headers = out[True][0]
    report = out[True][1]
    assert f"ERR {'c.cu':22} ValueError: boom in c.cu" in report
    assert any("c.cu: ValueError: boom in c.cu" in p for p in problems)
    assert any("b.cu" in p and "unexpected" in p for p in problems)
    assert any("d.cu: compile error" in p for p in problems)
    assert headers == {"a.cu": ["common.h"], "b.cu": ["common.h"]}
    assert report.index("a.cu") < report.index("b.cu") < report.index("c.cu") < report.index("d.cu")


def test_a_worker_exception_arrives_as_its_type_and_words(monkeypatch):
    def boom(*a):
        raise KeyError("no such kernel")
    monkeypatch.setattr(CV, "verify_one", boom)
    assert CV._verify_one_carried("file", "x.cu", "/c", ARCH, 890, "/t") == \
        ("err", "KeyError", "'no such kernel'")
    monkeypatch.setattr(CV, "verify_one", lambda *a: (1, 2, 3))
    assert CV._verify_one_carried() == ("ok", (1, 2, 3))


@pytest.mark.parametrize("stage", ["file", "tree"])
def test_two_files_never_share_a_work_dir(tmp_path, monkeypatch, stage):
    """A pooled stage verifies its files at once, so each must own its work
    dir (its orig.cubin, split.cubin and proof link).  a.b.cu and a_b.cu
    used to share one: every '.' of the name became '_'."""
    from lineinfo_split import splitter as sp
    from lineinfo_split import verify as vf
    works = []

    def fake_split_source(path, output_path=None, **kw):
        works.append(os.path.dirname(os.path.dirname(output_path)))
        return types.SimpleNamespace(stmts_transformed=0)

    def fake_split_tree(path, shadow_dir=None, **kw):
        works.append(os.path.dirname(shadow_dir))
        f = types.SimpleNamespace(path=os.path.basename(path), orig_src="a",
                                  output_src="a")
        return types.SimpleNamespace(files=[f], stmts_transformed=0)

    monkeypatch.setattr(sp, "split_source", fake_split_source)
    monkeypatch.setattr(sp, "split_tree", fake_split_tree)
    monkeypatch.setattr(vf, "compile_linked_pair", lambda link, *a, **kw: (
        link, [], None, types.SimpleNamespace(returncode=0, stderr="")))
    monkeypatch.setattr(vf, "verify_equivalence",
                        lambda *a, **kw: Rep([Fn("_Z1av")]))
    for n in ("a.b.cu", "a_b.cu"):
        CV.verify_one(stage, f"/c/{n}", "/c", ARCH, 890, str(tmp_path))
    assert len(works) == 2 and works[0] != works[1], works
