"""The GPU keep-warm bounds a request may ask for and the stop lag the spend cap counts, here rather
than in modal_sandbox, which re-exports them, so a local server without Modal can read them.
Imports no Modal."""
from __future__ import annotations

#: The keep-warm window a request may ask for (gpu_warm set, a run's keep_warm_s): a client may ask
#: for 0..GPU_WARM_MAX_S seconds (ruling, 2026-10-22: 10 min at most, and no 30 s floor), and anything
#: else is refused by name, never clamped. Here rather than in modal_sandbox, which re-exports them,
#: so a local server without Modal can check a run's keep_warm_s.
GPU_WARM_MAX_S = 600
#: Modal's shortest scaledown window: a keep_warm_s of 0 or 1 applies as this, so the GPU goes right
#: after the run.
GPU_WARM_OFF_WINDOW_S = 2
KEEP_WARM_CODE = "keep_warm_out_of_range"


class KeepWarmOutOfRange(ValueError):
    """A keep_warm_s that is not an integer from 0 to GPU_WARM_MAX_S (a bool is not one). Like
    the router's other coded refusals, the text leads with the code so a client can branch on it,
    and ``to_payload()`` is their {error, code, hint} dict."""

    code = KEEP_WARM_CODE

    def __init__(self, keep_warm_s):
        self.value = keep_warm_s
        self.error = (f"keep_warm_s must be an integer number of seconds from 0 to "
                      f"{GPU_WARM_MAX_S}, got {keep_warm_s!r}")
        self.hint = (f"0 and 1 let the GPU go right after each run (Modal keeps it "
                     f"{GPU_WARM_OFF_WINDOW_S} s), and {GPU_WARM_MAX_S} s is the longest window")
        super().__init__(f"{self.code}: {self.error}. {self.hint}.")

    def __reduce__(self):                  # one positional: it unpickles as itself
        return type(self), (self.value,)

    def to_payload(self) -> dict:
        return {"error": self.error, "code": self.code, "hint": self.hint}


def keep_warm_s_ok(keep_warm_s) -> bool:
    """An integer number of seconds from 0 to GPU_WARM_MAX_S."""
    return (isinstance(keep_warm_s, int) and not isinstance(keep_warm_s, bool)
            and 0 <= keep_warm_s <= GPU_WARM_MAX_S)

#: How long Modal keeps an idle GPU container up, and bills it, past its scaledown window. Measured
#: on TrustedGpu (RTX-PRO-6000, 10-20, kernelbox/_gpu_idle_stop.py): about 37 s from a call's end
#: to the container's end at a 2 s and a 5 s window (37.07, 37.35, 37.47 s). The spend cap counts it
#: as the tail of every dispatch (mcp/spend.py).
STOP_LAG_S = 35.0
#: How long a gpu_warm boot's empty input may wait for a container before it is cancelled
#: (modal_sandbox.gpu_warm_boot).
BOOT_EXPIRY_S = 300.0
