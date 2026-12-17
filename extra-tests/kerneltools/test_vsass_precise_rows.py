"""kerneltools.vsass_precise._precise_rows: how the precise register search reads a text edit's rows, here
where a [NEW] branch lands on a label the text defines (a prefetch chain's own labels). The search itself is
tested through allocate_precise in studio/kernelscope/tests/test_vsass_precise.py."""
from kerneltools import vsass_precise


def test_a_new_branch_to_a_label_of_the_text_lands_on_the_row_after_its_line():
    """As the text edit lands it (sassedit/text.py:_label_branch): on the row after the label line, an existing
    row or a [NEW] one."""
    lines = ["[0x0] MOV R2, RZ ;", "[NEW] MOV V0, 0x5 ;", "[NEW] @P0 BRA c1 ;", "[0x10] MOV R3, RZ ;",
             "c1:", "[0x20] IADD3 R4, V0, R2, RZ ;", "[NEW] @!PT BRA c2 ;", "c2:", "[NEW] NOP ;",
             "[0x30] EXIT ;"]
    _idxs, texts, addrs = vsass_precise._precise_rows(lines)
    assert texts[2] == "@P0 BRA 0x20" and texts[5] == "@!PT BRA 0x%x" % addrs[6], texts
