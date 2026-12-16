"""Hints for CUDA failures a user can fix in their own build (stdlib only). A driver older than
the PTX's toolkit refuses it (222): Modal's hosts run driver 580 and the compat libs stay off
the path, so the fix is SASS for the GPU's arch. :func:`device_exception` tells a
device exception from compile errors, timeouts and wrong outputs; its hint suggests
compute-sanitizer, then ktime's probe marks or a coredump."""
from __future__ import annotations

import re
import sys

from rsi_core.arches import device_sm_arch

_HINT = (
    "The GPU driver is older than the toolkit that made this PTX and cannot "
    "JIT it: build SASS for the GPU's own arch ({arch}), not compute_XX-only "
    "PTX. (Modal's driver today is CUDA 13.0)")
_ARCH_EXAMPLES = ("nvcc -arch=sm_XX for this GPU, e.g. sm_90a on H100, "
                  "sm_89 on L4, sm_100a on B200")

PTX_JIT_HINT = _HINT.format(arch=_ARCH_EXAMPLES)

_SM_ARCH = re.compile(r"sm_\d{2,3}[af]?")

# Names and the message both APIs give for 222.
_NAMED = re.compile(
    r"UNSUPPORTED_PTX_VERSION|cudaErrorUnsupportedPtxVersion"
    r"|PTX was compiled with an unsupported toolchain",
    re.IGNORECASE)
# The bare number counts only as an error code: after a CUDA error type,
_TYPED_222 = re.compile(
    r"\b(?:CUresult|cudaError(?:_t)?|CUDA\s+error)\s*[:=]?\s*222\b",
    re.IGNORECASE)
# "(222)" after an error name or "failed: <name>" on a worker line,
_NAMED_222 = re.compile(
    r"(?:\bCUDA_ERROR_\w+|\bcudaError\w+|\[worker\][^\n]*\bfailed:\s*\S+)\s*\(222\)")
# or "error/code/status 222" beside a CUDA or PTX word.
_CODE_222 = re.compile(
    r"\b(?:error|code|status|rc)\s*[:=]?\s*222\b", re.IGNORECASE)
# Driver API names are case-sensitive; "cuda:0" is a device.
_CUDA_WORD = re.compile(
    r"(?i:\bcuda\b(?!:\d)|\bptx\b|\[worker\])|\bcu[A-Z][A-Za-z]+\b|\bcuda[A-Z]\w*")


def _shows_222(text: str) -> bool:
    if _TYPED_222.search(text) or _NAMED_222.search(text):
        return True
    return any(_CODE_222.search(line) and _CUDA_WORD.search(line)
               for line in text.splitlines())


def ptx_jit_hint(text, *, sm_arch: str | None = None) -> str | None:
    """The hint when ``text`` shows the driver refusing newer PTX, else None;
    ``sm_arch`` named when known."""
    if not isinstance(text, str) or not text:
        return None
    if not (_NAMED.search(text) or _shows_222(text)):
        return None
    if isinstance(sm_arch, str) and _SM_ARCH.fullmatch(sm_arch):
        return _HINT.format(arch=f"nvcc -arch={sm_arch} here")
    return PTX_JIT_HINT


def _probe_sm_arch() -> str | None:
    """The device arch from an already-imported torch, or None; never imports, never raises."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return device_sm_arch(
            torch.cuda.get_device_name(0), major, minor)
    except Exception:
        return None


def _result_sm_arch(result: dict) -> str | None:
    gpu = result.get("gpu")
    arch = gpu.get("sm_arch") if isinstance(gpu, dict) else None
    return arch if isinstance(arch, str) else _probe_sm_arch()


def add_ptx_jit_hint(result: dict, *texts) -> dict:
    """Set ``result["hint"]`` when a text shows the failure and none is set (the arch from
    ``gpu.sm_arch`` or the live device) -> ``result``."""
    if "hint" in result:
        return result
    for text in texts:
        if ptx_jit_hint(text) is not None:
            result["hint"] = ptx_jit_hint(text, sm_arch=_result_sm_arch(result))
            break
    return result


def exception_diagnostics(exc) -> list:
    """The ``_kbox_worker_stderr`` texts along ``exc``'s cause chain, for matching only."""
    out: list = []
    seen: set = set()
    while exc is not None and id(exc) not in seen and len(seen) < 16:
        seen.add(id(exc))
        text = getattr(exc, "_kbox_worker_stderr", None)
        if isinstance(text, str) and text:
            out.append(text)
        exc = exc.__cause__ or exc.__context__
    return out


# Device exceptions (cuda.h 13.4): 700, 710, 714-719. Not 702: hangs have their own path.
_DEVICE_CODES = (700, 710, 714, 715, 716, 717, 718, 719)
_DEVICE_NAMED = re.compile(
    r"\bCUDA_ERROR_(?:ILLEGAL_ADDRESS|ASSERT|HARDWARE_STACK_ERROR"
    r"|ILLEGAL_INSTRUCTION|MISALIGNED_ADDRESS|INVALID_ADDRESS_SPACE"
    r"|INVALID_PC|LAUNCH_FAILED)\b"
    r"|\bcudaError(?:IllegalAddress|Assert|HardwareStackError"
    r"|IllegalInstruction|MisalignedAddress|InvalidAddressSpace|InvalidPc"
    r"|LaunchFailure)\b"
    # cudaGetErrorString's strings, as torch prints them.
    r"|an illegal memory access was encountered|\bmisaligned address\b"
    r"|an illegal instruction was encountered|\bhardware stack error\b"
    r"|invalid program counter|device-side assert triggered"
    r"|unspecified launch failure")
# "Worker sync failed (status=700)"
_DEVICE_STATUS = re.compile(
    r"\b(?:status|CUresult|cudaError(?:_t)?|CUDA\s+error)\s*[:=]?\s*\(?("
    + "|".join(str(c) for c in _DEVICE_CODES) + r")\b", re.IGNORECASE)

# When compute-sanitizer has not named the cause; KernelScope says the same.
FAULT_NEXT_STEPS = (
    'If the cause is still unclear: put __mark__("name") at the warps\' '
    "state changes and run KernelScope's ktime {name, function, "
    'capture_mode: "probe"}: a faulted launch returns each warp\'s last '
    "mark and the marks it never reached; or rerun this item with "
    "coredump: true for the faulting kernel, PC, SASS row and thread.")
SANITIZE_FIRST = (
    "A device exception: rerun this item with sanitizer: true first "
    "(memcheck; synccheck for barrier faults; kbox_help('sanitizer')).")


# Builds never launched: a device-exception token there is source text.
_COMPILE_FAIL_RE = re.compile(
    r"NVRTC|compilation failed|\bptxas\b|cuModuleLoadData|#error\b"
    r"|\berror:\s|\bwarning:\s|cudaErrorInvalidPtx|identifier .* is undefined",
    re.IGNORECASE)


def _is_compile_failure(text) -> bool:
    return isinstance(text, str) and bool(_COMPILE_FAIL_RE.search(text))


def device_exception(text) -> bool:
    if not isinstance(text, str) or not text:
        return False
    return bool(_DEVICE_NAMED.search(text) or _DEVICE_STATUS.search(text))


def device_exception_hint(texts, *, sanitized: bool,
                          coredumped: bool) -> str | None:
    """Next steps after a device exception, or None. ``sanitized``: the first step is done;
    ``coredumped``: a coredump is attached."""
    texts = [t for t in texts if isinstance(t, str) and t]
    if coredumped or any(_is_compile_failure(t) for t in texts):
        return None
    if not any(device_exception(t) for t in texts):
        return None
    return FAULT_NEXT_STEPS if sanitized else f"{SANITIZE_FIRST} {FAULT_NEXT_STEPS}"
