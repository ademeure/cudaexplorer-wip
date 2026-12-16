"""The ULTRASAFE reference oracle: a cubin transform, not a scheduler posture.

Every instruction gets the most conservative schedule that keeps it and its barriers: stall 15 with
the yield legal there (``{S15 Y}``), a wait on all six scoreboards, no ``.reuse``, every write/read
barrier and every instruction kept. As a transform it applies to any build, needs no floor tables
and stays independent of the scheduler it checks; it reuses ``kerneltools.sassedit.cubin`` and gates
output with the nvdisasm oracle.

LIMIT: S15 covers fixed-latency floors up to 15 cycles per row, so the input must meet every
larger floor already. A below-contract candidate's reference is ``ultrasafe(nvidia_mimicry build of
the same source)``; an nvidia_mimicry, exact or ptxas candidate's is ``ultrasafe(itself)``."""
from __future__ import annotations

import argparse
import re
import sys

from rsi_core import ctrl as _ctrl
from rsi_core import nvdisasm as nvd
from kerneltools import sassedit as _se_api

# Clearing reuse bits removes nvdisasm's ``.reuse`` suffix: an intended change.
_REUSE_RE = re.compile(r"\.reuse\b")

# The fields rewritten; barriers are kept, so they are not in the mask.
CHANGED_MASK = (_ctrl.field_mask("stall") | _ctrl.field_mask("yield")
                | _ctrl.field_mask("wait") | _ctrl.field_mask("reuse"))
STALL = 15
YIELD_RAW = 0  # {S15 Y}: legal at stall >= 12
WAIT_ALL = 0x3F        # all six scoreboards


def transform_enc(enc: bytes) -> bytes:
    """One 16-byte encoding made ultrasafe: stall 15, yield raw 0, wait
    0x3F, reuse 0, the rest kept."""
    return _se_api.encode_control(enc, stall=STALL, yield_=YIELD_RAW,
                                   wait_mask=WAIT_ALL, reuse=0)


def transform_words(data: bytes, kernel=None) -> dict:
    """``{index: new encoding}`` for rows the transform changes (idempotent)."""
    ct = _se_api.CubinText(data)
    words = {}
    for idx, _off, enc in ct.instructions(kernel):
        new = transform_enc(enc)
        if new != enc:
            words[idx] = new
    return words


def _oracle_gate(before: bytes, after: bytes, kernel: str) -> None:
    """Fail closed unless the oracle decodes ``after`` to the same instructions as ``before``
    with every row's control ultrasafe and barriers kept."""
    try:
        b, a = (nvd.kernels(nvd.disasm(bytes(x), "-c", "-hex")).get(kernel) for x in (before, after))
    except nvd.Unavailable as e:
        raise ValueError("ultrasafe: the nvdisasm oracle is unavailable (%s); cannot gate the "
                         "transform" % e) from e
    if not a or not b or len(a) != len(b):
        raise ValueError("ultrasafe: nvdisasm decoded %s rows before and %s after for %r"
                         % (len(b) if b else None, len(a) if a else None, kernel))
    for i, ((_wb, sb), (wa, sa)) in enumerate(zip(b, a)):
        if _REUSE_RE.sub("", sa) != _REUSE_RE.sub("", sb):
            raise ValueError("ultrasafe: row %d text changed (%r -> %r): the transform must keep "
                             "the instruction" % (i, sb, sa))
        c = _ctrl.unpack(wa)
        if c["stall"] != STALL or c["yield"] != YIELD_RAW or c["wait"] != WAIT_ALL or c["reuse"] != 0:
            raise ValueError("ultrasafe: row %d emitted control %s, not {S15 Y wait 0x3F reuse 0}"
                             % (i, _ctrl.span(wa)))
    # Barriers are kept: compare the input's raw wbar/rbar.
    ct_b, ct_a = _se_api.CubinText(before), _se_api.CubinText(after)
    for (idx, _o, eb), (_i, _o2, ea) in zip(ct_b.instructions(kernel), ct_a.instructions(kernel)):
        wb, wa2 = int.from_bytes(eb[:16], "little"), int.from_bytes(ea[:16], "little")
        for f in ("wbar", "rbar"):
            if _ctrl.get(wb, f) != _ctrl.get(wa2, f):
                raise ValueError("ultrasafe: row %d %s barrier changed" % (idx, f))
        if (wb ^ wa2) & ~CHANGED_MASK:
            raise ValueError("ultrasafe: row %d changed bits outside the four control fields" % idx)


def ultrasafe(data: bytes, kernel=None, *, verify: bool = True) -> bytes:
    """``data`` with every instruction of ``kernel`` ultrasafe, oracle-gated
    unless ``verify`` is False."""
    ct = _se_api.CubinText(data)
    name = ct.kernel_name(kernel)
    words = transform_words(data, name)
    out = _se_api.patch_words(data, name, words) if words else bytes(data)
    if verify and words:
        _oracle_gate(data, out, name)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kernelbox.stress ultrasafe",
                                 description="rewrite every instruction of a kernel to the ultrasafe schedule")
    ap.add_argument("cubin")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--kernel")
    ap.add_argument("--no-verify", action="store_true", help="skip the nvdisasm oracle gate")
    a = ap.parse_args(argv)
    with open(a.cubin, "rb") as f:
        data = f.read()
    try:
        out = ultrasafe(data, a.kernel, verify=not a.no_verify)
    except ValueError as e:
        print("ultrasafe: %s" % e, file=sys.stderr)
        return 2
    # A transform of its input: unverified, carrying the input's kinds.
    _se_api.write_cubin(a.out, out, tool="ultrasafe", inputs=[_se_api.verdict_sha256(data)],
                        base=data)
    ct = _se_api.CubinText(data)
    print("ultrasafe %s -> %s (%d rows of %r)" % (
        a.cubin, a.out, len(ct.instructions(a.kernel)), ct.kernel_name(a.kernel)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
