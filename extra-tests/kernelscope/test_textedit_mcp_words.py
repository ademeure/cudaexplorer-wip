from lineinfo_split.serve import textedit


TAIL = ("Change the spans the fix names, or pin fewer rows (--ctrl-mode auto lets the "
        "scheduler place every changed row); --allow-hazard does not bypass this: the "
        "apply cannot place the other rows around these pins")


def test_a_refusal_names_the_request_key_not_the_cli_flag(monkeypatch):
    monkeypatch.setattr(textedit, "_sass_textedit_start", lambda cfg, body: (
        200, {"ok": False, "code": "hazard", "error": "refused: x. " + TAIL,
              "check": {"fix": TAIL, "rows": [1]},
              "detail": {"stderr": "--ctrl-mode exact_safe"}}))
    code, p = textedit._op_sass_textedit(None, {"name": "k", "function": "f"})
    texts = [p["error"], p["check"]["fix"]]
    for t in texts:
        assert "--ctrl-mode" not in t and "--allow-hazard" not in t, t
        assert 'ctrl: {mode: "auto"}' in t, t

    assert p["detail"]["stderr"] == "--ctrl-mode exact_safe"
    assert p["check"]["rows"] == [1]


def _words(text):
    return textedit._mcp_words({"error": text})["error"]


def test_a_truncated_walk_refusal_offers_no_override():
    import re
    from kerneltools.sassedit import edit_gate
    why = "the walk of the words' own scoreboard waits stopped at its visit cap (X3 cfg-truncated)"
    for exc in (edit_gate.truncated_refusal(why, dest=" to o.cubin"),
                edit_gate.truncated_refusal(why, override=(
                    "apply-project takes no override: a text-edit or insert with %s writes "
                    "it anyway, and the kernel may then compute wrong values"
                    % edit_gate.ALLOW_HAZARD))):
        out = _words(str(exc))
        assert not re.search(r"(?<![\w-])--[a-z]", out), out
        assert "allow_hazard" not in out and "UNCHECKED" not in out, out
        assert "hazard check is incomplete" in out, out
    out = _words(str(edit_gate.truncated_refusal(why)))
    assert out.endswith("; sass_textedit has no override that writes it"), out


def test_a_fence_reorder_refusal_names_no_flag():
    """KernelBox's refusal of a hand reorder across a fence names its CLI
    override (text-edit --allow-fence-reorder; apply-project
    --sched-allow-fence-reorder); sass_textedit has none, and an MCP reply
    never names a CLI flag (c16)."""
    for flag in ("--allow-fence-reorder", "--sched-allow-fence-reorder"):
        got = _words("kernel: row 3 (EXIT) may not move: a fence (EXIT). A reorder may "
                     "not cross a fence: no floor or scoreboard gate sees what it "
                     "changes; %s writes it anyway (stamped)" % flag)
        assert "--" not in got, got
        assert got.endswith("; sass_textedit has no override that writes it"), got


def test_one_refusal_for_a_fence_and_a_cut_walk_names_no_flag():
    """Both gates trip: KernelBox's one refusal lists the fence and the cut
    walk, each with its own CLI override; the MCP words name neither."""
    import re
    from kerneltools.sassedit import edit_gate
    from kerneltools.sassedit import sched as ksched
    why = "the walk of the words' own scoreboard waits stopped at its visit cap (X3 cfg-truncated)"
    cut = edit_gate.truncated_refusal(why).args[0].split("refused: ", 1)[-1]
    for how in ("--allow-fence-reorder", "--sched-allow-fence-reorder"):
        msg = str(ksched.fence_reorder_refusal(
            "kernel", "row 3 (EXIT) may not move: a fence (EXIT)", how=how, also=cut))
        assert how in msg and "--allow-hazard" in msg, msg
        out = _words(msg)
        assert not re.search(r"(?<![\w-])--[a-z]", out), out
        assert "allow_hazard" not in out, out
        assert "may not cross a fence" in out and "hazard check is incomplete" in out, out
