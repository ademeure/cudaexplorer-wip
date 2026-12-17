"""A plan's ``allowed_arches`` lock accepts any well-formed SM architecture name."""
import pytest

from lineinfo_split import plan_launch
from lineinfo_split.plan_eval import PlanError


def test_allowed_arches_takes_any_sm_arch_name():
    assert plan_launch._allowed_arches_of({}) is None
    assert plan_launch._allowed_arches_of({"allowed_arches": ["SM100", "sm_103a", "sm_100a"]}) == ["sm_100a", "sm_103a"]
    # not only the architectures that have ISA schemas: sm_87 and sm_121 are GPUs too, and sm_100f reads as sm_100a
    assert plan_launch._allowed_arches_of({"allowed_arches": ["sm_87", "sm_70", "SM121", "sm_100f"]}) == [
        "sm_87", "sm_70", "sm_121", "sm_100a"]


# an f arch other than sm_100f is refused too: no GPU reports one, so a lock on it would match no GPU
@pytest.mark.parametrize("bad", [[], "sm_100a", ["not_an_arch"], ["h100"], ["sm_1z"], ["sm_100a", "sm_9999"],
                                 ["sm_103f"]])
def test_allowed_arches_refuses_what_is_no_arch_name(bad):
    with pytest.raises(PlanError) as ei:
        plan_launch._allowed_arches_of({"allowed_arches": bad})
    assert ei.value.code == "bad_allowed_arches"
