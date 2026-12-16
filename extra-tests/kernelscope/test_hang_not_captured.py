"""A hang capture narrowed to its first CTAs names the largest read-back a request may name and get here, so the
page's advice names a Capture buffer the server takes."""
from lineinfo_split.ktime.hang import capture
from lineinfo_split.ktime.model import WarpFilter
from lineinfo_split.ktime.refusal_short import named_budget_cap

GRID, BLOCK, WARPS = (128, 1, 1), (256, 1, 1), 1024


def _narrowed(words_per_warp):
    return capture.not_captured(GRID, BLOCK, WarpFilter(ctas=(0, 0)), words_per_warp=words_per_warp)


def test_a_narrowed_hang_capture_names_the_read_back_cap():
    cap = named_budget_cap()
    # one word per warp more than the cap holds, whatever cap this server runs with
    nc = _narrowed(cap // (4 * WARPS) + 1)
    assert (nc["captured_warps"], nc["total_warps"]) == (8, WARPS)
    assert nc["readback_bytes_max"] == cap
    assert nc["readback_bytes_all"] > cap


def test_a_buffer_under_the_cap_is_the_fix():
    nc = _narrowed(16)
    assert nc["readback_bytes_all"] <= nc["readback_bytes_max"]
    assert nc["fix"] == f"readback_bytes of at least {nc['readback_bytes_all']} B captures every warp"
