"""When Nsight Compute's profiler cannot start at the GPU host, the profile's reply says that NCU is down there and
blames neither the kernel nor its code. KernelBox's own words for it, a worker that did not start with a retry offered
in 10 s, and ncu's line asking to check a driver library, are kept beside it, because a person can act on neither."""
from types import SimpleNamespace

from lineinfo_split.serve.profile_ops import _worker_failure

# KernelBox's reply to an NCU profile when the GPU host's containers lacked a driver library that NCU's profiler loads
START = ("WorkerStartError: the GPU worker process did not start: it exited (exit code 9) before it was ready. Nothing "
         "ran; this is not a problem with your kernel. Retry in 10 s.")
HOST_DOWN_REPLY = (START + "\n  stderr: ==ERROR== Failed to initialize the profiler: LibraryNotLoaded. Check that a "
                   "compatible driver library is loaded.\n==ERROR== The application returned an error code (9).")
PROF = SimpleNamespace(page_side=None, want=SimpleNamespace(mode="full", timeout_s=180.0, cooperative=False))


def test_an_ncu_that_cannot_start_at_the_gpu_host_says_ncu_is_down_there():
    status, r = _worker_failure(PROF, {"ok": False, "mode": "gpu_ncu_profile_error", "error": HOST_DOWN_REPLY}, {})
    assert status == 200 and r["ok"] is False and r["stage"] == "profile" and r["code"] == "ncu_host_down"
    assert r["error"] == ("NCU is down at the GPU host: its profiler did not start there (NCU's reason: "
                          "LibraryNotLoaded). Nothing ran, so the cause is not your kernel or its code, and there is "
                          "nothing to fix in them. NCU will work again once the GPU host is fixed.")
    assert r["worker_error"] == HOST_DOWN_REPLY
    # the same start failure with ncu's line but no reason, in the worker's report, reads the same way
    status, r = _worker_failure(PROF, {"ok": False, "report": {
        "error": START + "\n  stderr: ==ERROR== Failed to initialize the profiler"}}, {})
    assert r["code"] == "ncu_host_down"
    assert r["error"].startswith("NCU is down at the GPU host: its profiler did not start there. Nothing ran")


def test_a_worker_that_started_keeps_its_own_words():
    # the ncu log of a worker that did start also holds the kernel's printf output, which could quote the line
    for other in ("RuntimeError: Kernel execution failed in worker (status=1) (ncu reported: ==ERROR== Failed to "
                  "initialize the profiler: LibraryNotLoaded)", START):
        status, r = _worker_failure(PROF, {"ok": False, "error": other}, {})
        assert r["error"] == other and "code" not in r, r
