"""A named register reads as its name in kerneltools' own messages (studio/kernelscope/docs/VSASS.md "Names").

The rest of the name tests are KernelScope's (studio/kernelscope/tests/test_vsass_names*.py); these reach
kerneltools' private formatters, which only this unit's tests may do.
"""
import re
from types import SimpleNamespace

import pytest

from kerneltools import vsass, vsass_edit, vsass_expand, vsass_precise, vsass_widths


def _no_number(text: str) -> None:
    assert re.search(r"\d{19}", text) is None, text


def test_precise_fallback_names_the_group():
    """vsass_precise._PreciseRun.place: the no-target fallback names a named group as written."""
    run = object.__new__(vsass_precise._PreciseRun)     # place reads nothing of the run before this fallback
    group = SimpleNamespace(key=("D", vsass.name_number("_address") * 2), on_pressure="grow", is_ur=False, n=2,
                            resv=set(), lim=32, bcounts=[[0, 0], [0, 0]],
                            measure=lambda: (set(), []), pick=lambda _base_ok: [])
    with pytest.raises(vsass_precise.PreciseFallback) as ei:
        run.place(group, last=True)
    assert ei.value.reason == "no target at any index for group D_address"


def test_label_refusal_quotes_the_line_as_written():
    """vsass_edit._refuse_label_with_code: the label refusal quotes a flat line in the author's spelling."""
    line = vsass.scratch_to_flat("[0x10] .L_x_22: FADD V-tmp, Qe4m3.y, R5")
    with pytest.raises(vsass.VsassError) as ei:
        vsass_edit._refuse_label_with_code(line)
    _no_number(str(ei.value))
    assert str(ei.value) == ("'[0x10] .L_x_22: FADD V-tmp, Qe4m3.y, R5' holds a label and an instruction: put the "
                             "label on a line of its own")


@pytest.mark.parametrize("opener", ["/* notes", ".set n = 1 /* notes"])
def test_label_refusal_quotes_a_block_comment_as_written(opener):
    """vsass_edit._refuse_label_with_code with vsass_expand.expand's masked lines: inside a block comment opened on an
    earlier line, even a `.set` line that expansion drops, nothing was flattened, so `D1` is quoted as D1, as on
    main."""
    masked: list = []
    lines, _env = vsass_expand.expand(f"{opener}\nLoop: D1 holds the pair\n*/\n[0x0] MOV V0, R2 ;", masked=masked)
    with pytest.raises(vsass.VsassError) as ei:
        for line, code in zip(lines, masked):
            vsass_edit._refuse_label_with_code(line, code)
    assert str(ei.value) == ("'Loop: D1 holds the pair' holds a label and an instruction: put the label on a line of "
                             "its own")


def test_width_probes_skip_a_name_that_is_no_register():
    """vsass_widths.scratch_probes: `#Dsize`, `!Dsize` and a label of the text stay as written, as scratch_to_flat
    leaves them, and a named register is probed."""
    for text, labels in (("MOV R1, #Dsize", ()), ("FADD R1, !Dsize, R2", ()), ("BRA Done ;", {"Done"})):
        assert vsass_widths.scratch_probes(text, labels) == (text, [])
    _probed, probes = vsass_widths.scratch_probes("MOV D_x, R1")
    assert [p[1:3] for p in probes] == [("D_x", "D")]


def test_show_code_leaves_comments_as_written():
    """vsass.show_code: a flat row's code is spelled back, while its comment, never flattened, keeps its text."""
    assert vsass.show_code("FADD R2, R3, R4 ; // D1") == "FADD R2, R3, R4 ; // D1"
    assert vsass.show_code("DADD D2, D2, R4 ; /* D1 */") == "DADD D1, D1, R4 ; /* D1 */"


def test_a_line_without_a_name_takes_the_numbers_only_path(monkeypatch):
    """vsass.scratch_to_flat and has_vsass_syntax: a line where no class letter is followed by what starts a name
    (_NAME_PAIR_RE) holds no name, so it skips the name reading and gives what the full path gives; a program with a
    name still takes the full path."""
    plain = ["DADD D2, D4.y, Q1.z ; // D_x in a comment", "@!VP3 IADD3 V{i}, V7, RZ, RZ ;", "/* Vtmp */ MOV V9, R1 ;",
             "ISETP.GE_C.AND P0, PT, R1, RZ, PT ;"]
    codes = [vsass.code_only(m) for m in vsass.mask_block_comments(plain)[0]]
    full = [vsass._scratch_line(ln, code, vsass.text_labels(codes)) for ln, code in zip(plain, codes)]
    assert full[0] == "DADD D4, D9, Q6 ; // D_x in a comment"
    read: list = []
    register_names = vsass._register_names
    monkeypatch.setattr(vsass, "_register_names", lambda *a, **k: read.append(a[0]) or register_names(*a, **k))
    assert vsass.scratch_to_flat("\n".join(plain)).split("\n") == full
    assert read == ["ISETP.GE_C.AND P0, PT, R1, RZ, PT ;"]       # only the line whose `E_` might start a name
    assert not vsass.has_vsass_syntax("MOV R1, R2 ;\nDADD R2, R4, R6 ; // D_x") and len(read) == 1
    assert vsass.scratch_to_flat("MOV V_tmp, R1 ;") == f"MOV V{vsass.name_number('_tmp')}, R1 ;"
    assert vsass.has_vsass_syntax("MOV V_tmp, R1 ;") and read[1:] == ["MOV V_tmp, R1 ;"] * 2


def test_a_hash_comment_line_of_a_text_edit_holds_no_name():
    """A text edit's `#` lines are comments (sassedit's .hsass reader skips them), so a word there that fits the name
    rule, like the kernel `Dot` in a dump's header, is no register and routes nothing to vsass, as on main. A named
    register on a code line beside it still reads."""
    text = "# qrc-source-kernel Dot\n# Each row loads Data\nFADD R1, R2, R3 ;"
    assert not vsass.has_vsass_syntax(text)
    assert vsass.scratch_to_flat(text) == text
    named = "# Do the store\nFADD V_acc, R2, R2 ;"
    assert vsass.has_vsass_syntax(named)
    assert vsass.scratch_to_flat(named) == f"# Do the store\nFADD V{vsass.name_number('_acc')}, R2, R2 ;"


def test_a_hash_line_whose_hash_a_block_comment_marker_hides_still_holds_no_name():
    """A `/*` in a text edit's `#` line opens a block comment for vsass's mask, which then blanks the next line's
    `#` in its code copy. That line is still a `#` comment line to sassedit's reader, so its `Dot` is no register on
    any of the three readers, as on main."""
    text = "# /*\n# */ Dot\n[0x0] FADD R1, R2, R3 ;"
    assert not vsass.has_vsass_syntax(text)
    assert vsass.scratch_to_flat(text) == text
    vsass_widths.check_scratch_text(text, lambda probed: pytest.fail(f"probed {probed!r}"))


def test_a_label_that_a_block_comment_marker_in_a_hash_line_hides_stays_a_label():
    """A `/*` in a text edit's `#` line, such as a path glob, blanks the later lines in vsass's code copy, label lines
    included, while sassedit's reader still reads those labels. A branch to one stays a branch to that label on all
    three readers, as on main."""
    for text in ("[0x0] @P0 BRA Done ;\n# copied from kernels/*/dot.hsass\nDone:\n[0x10] EXIT ;",
                 "# /*\nVloop:\n# */\n[NEW] BRA Vloop ;"):
        assert not vsass.has_vsass_syntax(text), text
        assert vsass.scratch_to_flat(text) == text
        vsass_widths.check_scratch_text(text, lambda probed: pytest.fail(f"probed {probed!r}"))


@pytest.mark.parametrize("sep", [chr(c) for c in (0x0b, 0x0c, 0x1c, 0x1d, 0x1e, 0x85, 0x2028, 0x2029, 0x0d)],
                         ids=lambda sep: f"U+{ord(sep):04X}")
def test_a_text_with_another_line_break_reads_no_name(sep):
    """sassedit's reader ends a line at every break str.splitlines knows (a form feed, a vertical tab, a lone CR and
    the others here), vsass's readers only at a newline, so a label or a `#` line after such a break is no line start
    to them. A text that holds one reads no names and gives main's output on all three readers."""
    text = f"[0x0] MOV D0, R2 ;\n[0x10] @P0 BRA Dloop ;{sep}Dloop:\n[0x20] DADD D1, D1, R4 ;"
    assert vsass.has_vsass_syntax(text)
    assert vsass.scratch_to_flat(text) == text.replace("D1, D1", "D2, D2")         # main's output
    for plain in (f"[0x0] @P0 BRA Dloop ;{sep}Dloop:\n[0x10] EXIT ;",
                  f"[0x0] FADD R1, R2, R3 ;{sep}# qrc-source-kernel Dot"):
        assert not vsass.has_vsass_syntax(plain)
        assert vsass.scratch_to_flat(plain) == plain
        vsass_widths.check_scratch_text(plain, lambda probed: pytest.fail(f"probed {probed!r}"))


#: the SASS editor page's ghost case (tests/js_sasseditor_logic.mjs in studio/kernelscope), which paints at these spans
_GHOST_TEXT = ("[0x0] FFMA EVacc, Dacc.1, Qacc.x, Etmp ;\n[0x10] @VPtake BRA EVtmp ;\nEVtmp:\n# Efoo-DV1 D1\n"
               "[0x20] MOV V1, Vother--Vtmp ;\n[0x30] MOV Efoo-DV1, RZ ;\n[0x40] /*\U0001F600*/ MOV Vtmp, V1 ;")
_GHOST_SPANS = [(1, 11, 16), (1, 18, 24), (1, 26, 32), (1, 34, 38), (2, 8, 14), (5, 15, 27), (6, 11, 19), (7, 17, 21)]


def test_named_spans_give_the_place_of_each_named_register(monkeypatch):
    """vsass.named_spans: each named register that a text writes, read by has_vsass_syntax's own rules, as its 1-based
    line and the 0-based columns of the token as written, in code points, which the SASS editor page keeps out of its
    per-row lint and paints its ghost at. A name in a comment or on a `#` line is no register, a `.repeat 0`
    body still holds one, `Vtmp` inside the one name `Vother--Vtmp` is no register of its own, `Efoo-DV1` is one name,
    a label spelled like a register's old spelling (`EVtmp:` beside `Etmp`) stays a label wherever it is written, and a
    text with a form feed reads no name. has_vsass_syntax gives the answers it gave before named_spans shared its loop,
    and still stops at the first line that reads vsass syntax."""
    cases = [(_GHOST_TEXT, _GHOST_SPANS, True),
             ("[0x0] BADOP R0, R1 ; // Vtmp\n[0x10] EXIT ;", [], False),
             (".repeat 0\n[NEW] MOV Vtmp, RZ ;\n.endrepeat\n[0x0] EXIT ;", [(2, 10, 14)], True),
             ("[0x0] NOP ;\n[NEW] MOV DVpair.y, RZ ;", [(2, 10, 18)], True),
             ("[0x0] @P0 BRA Done ;\nDone:\n[0x10] EXIT ;", [], False),
             ("[0x0] MOV Vother--Vtmp, Vtmp ;", [(1, 10, 22), (1, 24, 28)], True),
             ("[0x0] MOV Efoo-DV1, RZ ;\n# Efoo-DV1 D1", [(1, 10, 18)], True),
             ("[0x0] MOV Etmp, RZ ;\n[0x10] @VPtake BRA EVtmp ;\nEVtmp:\n[0x20] EXIT ;",
              [(1, 10, 14), (2, 8, 14)], True),
             ("[0x0] MOV Vtmp, RZ ;" + chr(0x0c) + "[0x10] EXIT ;", [], False)]
    for text, spans, syntax in cases:
        assert vsass.named_spans(text) == spans, text
        assert vsass.has_vsass_syntax(text) is syntax, text
    read: list = []
    register_names = vsass._register_names
    monkeypatch.setattr(vsass, "_register_names", lambda *a, **k: read.append(a[0]) or register_names(*a, **k))
    text = "MOV V_a, R1 ;\nMOV V_b, R2 ;"
    assert vsass.has_vsass_syntax(text) and read == ["MOV V_a, R1 ;"]
    assert vsass.named_spans(text) == [(1, 4, 7), (2, 4, 7)]


def test_a_numbered_token_in_a_word_that_is_no_register_reads_as_on_main():
    """vsass.scratch_to_flat and vsass_widths.scratch_probes: a name-shaped word that is no register stays as written,
    and a numbered token inside it reads as main reads it, so the `D1` of a `#` line's `/runs/Opt-D1` flattens to D2
    in a text with only newlines and in one with a form feed."""
    text = "# qrc-source-cubin-dir /runs/Opt-D1\n[0x0] DADD D1, D1, R4 ;"
    main = "# qrc-source-cubin-dir /runs/Opt-D2\n[0x0] DADD D2, D2, R4 ;"
    form_feed = chr(0x0c)
    assert vsass.scratch_to_flat(text) == main
    assert vsass.scratch_to_flat(text + form_feed) == main + form_feed
    line = text.split("\n")[0]
    for names in (True, False):
        _probed, probes = vsass_widths.scratch_probes(line, (), line, names)
        assert [p[1] for p in probes] == ["D1"]


def test_the_width_check_sizes_a_label_as_main_and_a_named_predicate_by_its_number():
    """vsass_widths.check_scratch_text: a label shaped like a named predicate reaches the width model as written, as
    on main, while a named predicate reaches it as its number, because the model reads only numbered
    predicates."""
    seen = []
    text = "VP_wait:\n[NEW] BRA.DIV UV0, VP_wait ;\n[NEW] FSEL V1, R1, R2, VPdone ;"
    vsass_widths.check_scratch_text(text, lambda probed: seen.append(probed) or {})
    assert len(seen) == 2 and seen[0].endswith(", VP_wait ;")
    assert seen[1].endswith(f", R1, R2, VP{vsass.name_number('done')} ;")
