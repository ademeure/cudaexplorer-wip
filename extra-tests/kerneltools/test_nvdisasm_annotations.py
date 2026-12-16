"""nvdisasm annotation comments never become instruction text.

CUDA 13.4 GA's nvdisasm tags spill/refill local accesses ``(*"SpillRefill"*)``
(the 13.4 preview emitted no annotation on any cubin checked); BRX rows carry
``(*"BRANCH_TARGETS ..."*)``.  Every kernelbox place that turns a listing row
into mnemonic+operands drops them, so decode_instr's operand parse and the
pc->text maps read the same text whichever build disassembled.
"""
import kerneltools.sassedit.analyze as _sass_edit_analyze
import kerneltools.sassedit.jsonl as sass_workflow_jsonl

ROW_GA = ('        /*02c0*/                   STL [R1], R12 (*"SpillRefill"*);'
          '                /* 0x0000000c01007387 */')
ROW_PREVIEW = ('        /*02c0*/                   STL [R1], R12 ;'
               '                                   /* 0x0000000c01007387 */')
ROW_BRX = ('        /*02d0*/                   BRX R4 -0x2e0 (*"BRANCH_TARGETS .L_x_1,.L_x_2"*);'
           '                /* 0x0000000004007949 */')


def test_disasm_by_idx_is_annotation_free_and_build_independent():
    ga = _sass_edit_analyze.disasm_by_idx("\n".join([ROW_GA, ROW_BRX]))
    pv = _sass_edit_analyze.disasm_by_idx(ROW_PREVIEW)
    assert ga[0x2c0 // 16] == pv[0x2c0 // 16] == "STL [R1], R12"
    assert ga[0x2d0 // 16] == "BRX R4 -0x2e0"


def test_pc_row_text_strips_annotations(monkeypatch):
    # the raw-word listing sass_workflow reads has no -hex tail; the row text
    # keeps its ` ;` exactly as before, minus the annotation
    listing = "\n".join([
        '        /*02c0*/                   STL [R1], R12 (*"SpillRefill"*);',
        '        /*02d0*/                   BRX R4 -0x2e0 (*"BRANCH_TARGETS .L_x_1"*);',
    ])
    monkeypatch.setattr(sass_workflow_jsonl, "_nvdisasm_raw_text", lambda words, *flags: listing)
    by_pc = sass_workflow_jsonl.nvdisasm_words_by_pc([0, 0])
    assert by_pc[0x2c0] == "STL [R1], R12 ;" and by_pc[0x2d0] == "BRX R4 -0x2e0 ;"
    assert sass_workflow_jsonl._nvdisasm_word_at_pc(0, 0x2c0) == "STL [R1], R12 ;"
    assert not any('(*"' in v for v in by_pc.values())
