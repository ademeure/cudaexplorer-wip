"""A refusal's short sentence: five or six words that say what happened and what to click.

A refusal's message is one long sentence that names rows, registers and byte counts, which an
agent needs and a person reading the page does not want first. The short sentence rides beside
that message, as ``short`` in the op's reply and in the stored failed run, and the page shows it
with the long message in a fold under it. The long message itself is unchanged.

A short sentence holds no row number, no register or scoreboard name and no byte count. A code
that has no entry here has no short sentence yet, and its reply carries none.
"""
from typing import Optional

from . import direct as direct_mod

# The ring cannot be built. Direct capture needs no ring, where it builds (direct.DIRECT_ARCHES);
# elsewhere the keep choice "last" is the capture that runs.
RING_TO_DIRECT = "Ring unavailable: choose Direct capture."
RING_TO_LAST = "Ring unavailable: keep last firings."
# The read-back is over what a run may bring back, whatever budget the request names.
CAPTURE_TOO_LARGE = "Too large: fewer warps or points."
OUTPUTS_TOO_LARGE = "Outputs too large: read back less."
# The read-back is over the budget, and a budget that holds it may be named (the Advanced fold's
# buffer). The serve raises the default budget by itself where it may (check.run_budget), so this
# is a share that is over the budget alone, or a budget the request named too small.
RAISE_BUFFER = "Capture too large: raise the buffer."

SENTENCES = (RING_TO_DIRECT, RING_TO_LAST, CAPTURE_TOO_LARGE, OUTPUTS_TOO_LARGE, RAISE_BUFFER)

# check.budget_count's shares that are the kernel's own outputs, which no warp filter shrinks
_OUTPUT_SHARES = ("largest_output", "outputs")


def named_budget_cap() -> int:
    """The largest ``readback_bytes`` a request may name and get: the transport's cap, which a
    run refuses a budget past (``driver.validate_readback_bytes``), held under what a KernelBox
    that returns everything inline returns, as every named budget is
    (``abi._held_under_the_cap``)."""
    from .. import abi, mcp_exec
    return int(abi._held_under_the_cap(int(mcp_exec._HEAD_FULL_MAX_BYTES)))


def _readback_words(detail: dict) -> str:
    """The read-back refusal's sentence: the buffer to raise where a budget a request may name
    holds the run, else what to shrink. The bytes the run needs are ``need_bytes`` (the one
    count's, check.budget_refusal, and the tolerance outputs', runner.checked_args),
    ``buffer_bytes`` (one clock record's, driver/sizelaw.py, with the ``outputs_bytes`` that ride
    beside it) or ``buffer_words`` (one clock buffer's, runner._buf_arg). The outputs are the cause where the count says so (``over``) or
    the refusal names their parameters (``params``); the count before planning is then the
    outputs' floor, and the share a run is expected to read may be larger
    (``shares.outputs_bytes_expected``, check.preplan_refusal)."""
    need = detail.get("need_bytes")
    if need is None and detail.get("buffer_bytes") is not None:
        need = int(detail["buffer_bytes"]) + int(detail.get("outputs_bytes") or 0)
    if need is None and detail.get("buffer_words") is not None:
        need = 4 * int(detail["buffer_words"])
    outputs = detail.get("over") in _OUTPUT_SHARES or (detail.get("over") is None
                                                       and detail.get("params") is not None)
    if need is not None and outputs:
        shares = detail.get("shares") if isinstance(detail.get("shares"), dict) else {}
        need = max(int(need), int(shares.get("outputs_bytes_expected") or 0))
    if need is not None and int(need) <= named_budget_cap():
        return RAISE_BUFFER
    return OUTPUTS_TOO_LARGE if outputs else CAPTURE_TOO_LARGE


def short_words(code: Optional[str], detail, arch: Optional[str] = None) -> Optional[str]:
    """The short sentence of the refusal ``code`` with ``detail`` on a kernel built for ``arch``,
    or None where it has none yet."""
    detail = detail if isinstance(detail, dict) else {}
    if code == "ktime_ring_budget":
        # ``direct_capture``: the serve already ran this request as direct capture and that was
        # refused too (serve/ktime_ops.py _ring_to_direct), so Direct is no advice
        direct = arch in direct_mod.DIRECT_ARCHES and not detail.get("direct_capture")
        return RING_TO_DIRECT if direct else RING_TO_LAST
    # ktime_no_budget is also the code of a refusal for register room, which has no byte budget
    if code == "ktime_no_budget" and detail.get("budget_bytes") is not None:
        return _readback_words(detail)
    return None
