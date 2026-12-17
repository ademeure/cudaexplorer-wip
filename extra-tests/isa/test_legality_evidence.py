"""An SM-illegal refusal says which GPU showed the fault and how, or why an unmeasured arch is
refused, in words a reader can check without access to the measurement records."""
import re

import pytest

import sass_legality as SL


@pytest.mark.parametrize("text, arch, gpu", [
    ("HADD2.F32 R24, R16, R17.H0_H0 ;", "sm_120a", "RTX PRO 6000"),
    ("HADD2.F32 R24, R16, R17.H0_H0 ;", "sm_100a", "B200"),
    ("CLMAD.LO R17, R28, R28, R28 ;", "sm_120a", "RTX PRO 6000"),
    ("IMAD.HI.U32 R24, R29, 0x5, R33 ;", "sm_120a", "RTX PRO 6000"),
    ("MOV R4, UR80 ;", "sm_103a", "B300"),
])
def test_a_measured_arch_names_its_gpu(text, arch, gpu):
    adv = SL.operand_advisory(text, arch)
    assert adv["measured_here"] and adv["silicon"] == gpu
    assert f"Evidence: measured on {arch} ({gpu}): " in adv["advice"]
    assert "faulted" in adv["advice"] or "fault" in adv["evidence"]["basis"]


def test_an_unmeasured_arch_says_why_it_is_refused():
    adv = SL.operand_advisory("CLMAD.LO R17, R28, R28, R28 ;", "sm_100a")
    assert not adv["measured_here"]
    assert "Evidence: not measured on sm_100a; refused because " in adv["advice"]
    assert "misaligned pair faulted" in adv["advice"]


def test_the_wrong_value_rule_says_what_was_read():
    adv = SL.operand_advisory("CS2R.32 R4, SR_LANEID ;", "sm_100a")
    assert adv["error_class"] == "WRONG_VALUE"
    assert "read 0 in every lane" in adv["advice"]


def test_the_sentences_cite_no_private_records():
    """Experiment codes and campaign paths point at records that do not ship."""
    texts = [SL.DOMAIN, repr(SL.KNOWN_GAPS)]
    for rule in SL.OPERAND_RULES:
        texts += [rule["unmeasured"], *rule["measured"].values(), *rule["excluded"].values()]
    for text in texts:
        assert not re.search(r"\bE\d{4}|\bKI-\d|FINDINGS|sm_107|bSAz", text), text
