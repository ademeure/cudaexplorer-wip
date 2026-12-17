"""An opcode can read and write different memory spaces."""
import pytest

from rsi_core.sass_memory import access_spaces


@pytest.mark.parametrize("opcode,source,destination", [
    ("UBLKCP.S.G", "device", "shared"),
    ("UBLKCP.G.S.COUNTED", "shared", "device"),
    ("UBLKRED.G.S.ADD.F32.RN", "shared", "device"),
    ("UBLKRED.S.S.ADD.U32", "shared", "shared"),
    ("UTMALDG.3D", "device", "shared"),
    ("UTMASTG.4D", "shared", "device"),
    ("UTCCP.T.S.4x32dp128bit", "shared", "tensor"),
])
def test_a_copy_connects_its_source_to_its_destination(opcode, source, destination):
    reads, writes = access_spaces(opcode.split(".")[0], "@P0 " + opcode)
    assert reads == (source,)
    assert writes == (destination,)


def test_a_missing_direction_does_not_rule_out_a_producer():
    reads, writes = access_spaces("UBLKCP", "UBLKCP [UR4], [UR6], UR8")
    assert set(reads) == set(writes) == {"shared", "device"}


def test_generic_loads_and_stores_can_alias_local_shared_and_global_memory():
    reads, _ = access_spaces("LD", "LD R4, [R6]")
    _, writes = access_spaces("ST", "ST [R6], R5")
    assert set(reads) == set(writes) == {"local", "shared", "device"}
