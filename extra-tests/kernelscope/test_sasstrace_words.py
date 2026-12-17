"""SASS Trace says what a read-back budget cut and why warps recorded nothing, with what to change."""
import pytest

from lineinfo_split.launch.base import size_text
from lineinfo_split.sasstrace import runner as st_runner
from lineinfo_split.sasstrace.model import RING_MIN_BYTES, Layout, SasstraceError
from lineinfo_split.serve import sasstrace_ops as ops


def test_the_headline_ends_with_what_the_budget_cut():
    words = "Kept 8 MiB of records per warp, not the 16 MiB asked, to fit the 128 MiB a run brings back."
    assert ops._cut_clause({"readback_cut": {"words": words}}) == ". " + words
    assert ops._cut_clause({}) == ""


def test_warps_that_recorded_nothing_are_told_what_to_change():
    words = ops._headline(0, 8, 8, 69)
    assert words.startswith("0 records from 8 of 8 warps, written by 69 rows; none of these warps ran"), words
    assert "trace other warps or another block, or record other rows" in words
    assert ops._headline(5, 2, 2, 3) == "5 records from 2 of 2 warps, written by 3 rows"
    assert ops._headline(0, 0, 2, 3) == "0 records from 0 of 2 warps, written by 3 rows"   # none ran: no advice
    # a crash or hang capture has its own reason, and a selection with no recording row says nothing of warps
    assert ops._headline(0, 8, 8, 69, stopped=True) == "0 records from 8 of 8 warps, written by 69 rows"
    assert ops._headline(0, 8, 8, 0) == "0 records from 8 of 8 warps, written by 0 rows"


def test_an_address_log_says_a_ring_cut_in_its_own_words(monkeypatch):
    monkeypatch.setattr(st_runner, "default_readback_bytes", lambda: None)
    n, ring, note = ops.log_warps([1, 1, 1], [256, 1, 1], Layout(8 << 20, 8).buf_bytes, 16 << 20)
    assert (n, ring) == (8, 8 << 20), (n, ring)
    assert note.startswith("Kept 8 MiB of records per warp, not the 16 MiB asked"), note
    assert "whole block" not in note, note


def test_a_budget_cut_names_the_setting_that_helps(monkeypatch):
    monkeypatch.setattr(st_runner, "default_readback_bytes", lambda: None)
    budget = Layout(RING_MIN_BYTES, 10).buf_bytes
    ring, warps, words = st_runner.fit_capture(None, 64, budget)
    assert (ring, warps) == (RING_MIN_BYTES, 8), (ring, warps)
    assert words == (f"Traced 8 of 64 warps, the most whose records fit the "
                     f"{size_text(budget)} a run brings back, even at the fewest records per warp. Choose fewer "
                     "warps, or the warps you need, to trace all of them."), words
    assert st_runner.fit_capture(None, 1, 8 << 20)[2] is None      # nothing cut, nothing said
    with pytest.raises(SasstraceError) as e:
        st_runner.fit_capture(None, 1, Layout(RING_MIN_BYTES, 1).buf_bytes - 1)
    assert e.value.code == "sasstrace_no_budget"
    # a ring cut with every warp kept names fewer warps only when one warp could take more
    small = Layout(2 * RING_MIN_BYTES, 4).buf_bytes
    ring, warps, words = st_runner.fit_capture(4 * RING_MIN_BYTES, 4, small)
    assert (ring, warps) == (2 * RING_MIN_BYTES, 4), (ring, warps)
    assert words.endswith("a run brings back. Fewer warps keep more records each."), words
    # one warp could not take the asked ring either, so no advice to trace fewer
    ring, warps, words = st_runner.fit_capture(64 << 20, 2, 128 << 20)
    assert words == "Kept 32 MiB of records per warp, not the 64 MiB asked, to fit the 128 MiB a run brings back."
