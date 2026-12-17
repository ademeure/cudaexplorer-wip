"""NCU's predicated-on thread count clears the uniform predicates UP1 to UP5 in hand-written SASS, so the page's
default profile of such a kernel goes out as its hardware part at once. These check which rows count."""
from lineinfo_split.serve.profile_request import NCU_HANG_ROW, NCU_HANG_WHY, ncu_hang_row


def test_rows_naming_up2_to_up5_match():
    for row in ("BRA.U UP4, 0x1230", "UISETP.EQ.U32.AND UP2, UPT, UR17, 0xc, UPT",
                "@!UP4 UIADD3 UR5, UPT, UPT, UR5, 0x1, URZ", "PLOP3.LUT P0, PT, UP2, PT, PT, 0x8, 0x0",
                "@UP3 UIADD3 UR6, UPT, UPT, UR6, 0x8, URZ", "UISETP.GE.AND UP5, UPT, UR4, 0x2, UPT"):
        assert NCU_HANG_ROW.search(row), row


def test_ptxas_predicates_and_symbol_tails_do_not_match():
    for row in ("BRA.U UP1, 0x1230", "UR2UP UPR, UR32, 0x1e", "@!P0 BRA.U.ANY 0x7a0", "IADD3 R2, R2, UR4, RZ",
                "UISETP.NE.U32.AND UP0, UPT, UR6, URZ, UPT", "@UP6 UIADD3 UR7, UPT, UPT, UR7, 0x40, URZ",
                "CALL.REL.NOINC `($k$UP2)", "BRA `(.L_x_UP4)"):
        assert not NCU_HANG_ROW.search(row), row


def test_unpatched_or_unreadable_cubins_profile_as_asked():
    assert ncu_hang_row(b"not a cubin", "k", patched=False) is None
    assert ncu_hang_row(b"not a cubin", "k", patched=True) is None
    assert len(NCU_HANG_WHY.split()) == 6          # the Profile tab's one-line reason
