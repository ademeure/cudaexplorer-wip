"""sass_workbench.decode_ctrl reads a word's control fields, with no barrier as None."""
import sass_workbench as W


def test_decode_ctrl_reads_each_field_at_its_bits():
    word = (5 << 105) | (1 << 109) | (2 << 110) | (7 << 113) | (0x21 << 116) | (0b1010 << 122) | 0xABC
    got = W.decode_ctrl(word)
    assert got == {"stall": 5, "yield": 1, "wbar": 2, "rbar": None, "wait": 0x21, "reuse": 0b1010}
    assert list(got) == ["stall", "yield", "wbar", "rbar", "wait", "reuse"]   # the JSON key order
    assert W.decode_ctrl(7 << 110)["wbar"] is None and W.decode_ctrl(0)["rbar"] == 0
