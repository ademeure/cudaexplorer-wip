"""Architecture capabilities for this build. The source packager sets these constants together.

A CUDA toolchain may know an architecture before the ISA, editor and scheduler have been
validated on that hardware. There is no environment override or inference from available files.
"""
from __future__ import annotations

import re

SOURCE_DISTRIBUTION = True
CUDA_ONLY_SMS: tuple[int, ...] = (107,)
# SHA-256 of each compressed index verified with this build's F2FP reader.
F2FP_INDEX_SHA256: dict[str, str] = {
    "sm_100a": "011a34f5549da64bf13118dc5c298a68796d50fe308ea6b374b686f1b5da37a8",
    "sm_103a": "6cee8b192df436252c96985bb8f00e0ab3561bfd57fd0e37c5db419f81d425ae",
    "sm_120a": "5cd51f0e87fec258c97a17ab0772dcd4afb51309d5478cd34c4bc7b1fd0c2a20",
    "sm_89": "bcf049de6d04f7deb8c51a2770c45ea7bbeb546a7467ae2ec7a5064e857b4f4e",
    "sm_90a": "85850435cb1fbad380e9187169b9315869be1ea591e76cba3574d5dab37f21a7"
}
# Attestations whose variant names and instruction keys exactly match their schema.
ATTEST_VARIANTS_SHA256: dict[str, str] = {
    "sm_100a": "68eb4f3253fd860c5c043b401209505ca89141de57551bb2f74be97d326ff477",
    "sm_103a": "036a57936681274b8b0dc8ff861b48ea097c0c2888590ffaa2db64c72fb99f63",
    "sm_120a": "0e48e9913a51e724f16594bf336912ac969559cdea56d74bfd08e27738686a3f",
    "sm_75": "3860bd89864ea039aa284b3b8d9985f2be5637727963d9be5e573126d2f3c56b",
    "sm_80": "d3447031f23af4e70f4188514b26c5b63ea480e7a13588ccd55ff0e1105f7167",
    "sm_89": "eb5ccc419c79ea9a4b71a26baf717b013ca6d50ed243771efc021582ef60d197",
    "sm_90a": "72650336c5b6c2062a2b5ea651949c1805c40d4f667f02a2692ab11b099d58cd"
}

_TARGET = re.compile(r"(?:(?:sm|compute)_?)?0*([1-9][0-9]{0,2})[af]?", re.IGNORECASE)


def cuda_only(arch: object) -> bool:
    """Accept the spellings used by nvcc, the schema directory, the UI and cubin headers."""
    if not CUDA_ONLY_SMS or not isinstance(arch, (int, str)):
        return False
    m = _TARGET.fullmatch(str(arch).strip())
    return bool(m and int(m[1]) in CUDA_ONLY_SMS)


# The one sentence every surface gives for a CUDA-only target: the studio and its page, both MCP
# servers, the ISA Viewer and the local tools read it from here. The Rust tools cannot import it,
# so cudaparsers and sched_rs hold copies that extra-tests/core/test_cuda_only.py compares with it.
CUDA_ONLY_REASON = ("Vera Rubin (sm_107a) supports CUDA compilation and disassembly only, because it "
                    "has not had enough hardware validation and is kept as an independent test of "
                    "whether the inference and measurement approach developed on earlier "
                    "architectures generalises.")


def advanced_refusal(*targets: object) -> str | None:
    """Give the same diagnosis at the API, assembler, scheduler and file writer."""
    if CUDA_ONLY_SMS and any(cuda_only(t) for t in targets):
        return CUDA_ONLY_REASON
    return None
