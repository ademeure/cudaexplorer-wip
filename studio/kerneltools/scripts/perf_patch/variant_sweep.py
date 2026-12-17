"""variant_sweep.py ARCH EDITS SEED CUBIN...: chained random instruction edits of each CUBIN, each rendered
by kerneltools.sassedit.ctrl_delta.render_variant (what KernelScope's oracle gate compares with its own pass) and
compared byte for byte with nvdisasm's own -gi -hex listing and verdict. Prints one JSON line per arch:
renderings that matched, renderings that differed (must be 0), renderings of bytes the whole pass refused
(must be 0), and why the others fell back to the whole pass. An edit changes one word (a copied word, a
register or an immediate) and, half the time, the stall bits of the next word too, as the fill does.
nvdisasm comes from $NVDISASM or PATH; the fork server must be built (core/native/nvdisasm_forkserver)."""
import hashlib
import json
import os
import random
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path[:0] = [R + "/core", R + "/studio/kerneltools/python"]
from rsi_core import ctrl  # noqa: E402
from rsi_core import nvdisasm as nvd  # noqa: E402
from kerneltools.sassedit import ctrl_delta as cd  # noqa: E402

GI_HEX = ("-gi", "-hex")
KINDS = ("copy", "copy", "rd", "ra", "imm")


def whole(data):
    o = nvd.disasm(data, *GI_HEX, cache=False, soft=True)
    return o.text if o.error is None else None


def why_not(old, new, arch):
    """A best guess at why render_variant gave nothing, for the fallback table."""
    texts, ranges = cd._sections(new)
    pairs = cd._changed(old, new, texts, ranges, sched_only=False)
    if not pairs:
        return "no-pairs"
    if any(ctrl.get(w, "stall") == 0 for p in pairs for w in p[2:]):
        return "stall-0"
    named = cd._named(new) or frozenset()
    if any((p[0], p[1]) in named for p in pairs):
        return "named"
    try:
        got = nvd.words([w for p in pairs for w in p[2:]], arch)
    except nvd.Error:
        got = None
    if got is None or any(t is None for t in got):
        return "word-refused"
    if any(nvd.is_pc_relative(t) for t in got):
        return "pc-relative"
    return "width-or-column"


def edit(rng, data, off, size):
    rows = size // 16
    r = rng.randrange(rows)
    at = off + 16 * r
    ow = int.from_bytes(data[at:at + 16], "little")
    kind = rng.choice(KINDS)
    if kind == "copy":
        q = rng.randrange(rows)
        nw = int.from_bytes(data[off + 16 * q:off + 16 * q + 16], "little")
        nw = nw & ~ctrl.SCHED_MASK | ow & ctrl.SCHED_MASK      # keep its own scheduling
    elif kind == "rd":
        nw = ow & ~(0xFF << 16) | (rng.randrange(0, 64) << 16)
    elif kind == "ra":
        nw = ow & ~(0xFF << 24) | (rng.randrange(0, 64) << 24)
    else:
        nw = ow & ~(0xFFFFFFFF << 32) | (rng.getrandbits(32) << 32)
    new = bytearray(data)
    new[at:at + 16] = nw.to_bytes(16, "little")
    if rng.random() < 0.5 and r + 1 < rows:             # the fill moves a neighbour's stall
        nb = at + 16
        w = int.from_bytes(new[nb:nb + 16], "little")
        w = ctrl.put(w, "stall", rng.randrange(1, 16))
        new[nb:nb + 16] = w.to_bytes(16, "little")
    return bytes(new)


def main():
    arch, n, seed, paths = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
    rng = random.Random(seed)
    tag = nvd.identity().tag
    st = {"arch": arch, "cubins": 0, "edits": 0, "rendered_same": 0, "rendered_diff": 0,
          "rendered_but_refused": 0, "fallback": {}}
    for path in paths:
        data = open(path, "rb").read()
        got = cd._sections(data)
        listing = whole(data)
        if not got or not got[0] or listing is None or len(data) > cd._KEEP_MAX:
            continue
        # an uncached word call starts the fork-server decoder, which the rendering's word call needs up
        nvd.words([data[got[0][0][1]:got[0][0][1] + 16]], arch, cache=False)
        st["cubins"] += 1
        held = {hashlib.sha256(data).digest(): listing}
        cd._gated().clear()
        cd._keep(data, cd._target(listing), tag, True)
        name, off, size = max(got[0], key=lambda t: t[2])
        for _ in range(n // len(paths) + 1):
            new = edit(rng, data, off, size)
            if new == data:
                continue
            st["edits"] += 1
            text = cd.render_variant(new, tag, lambda other: held.get(hashlib.sha256(other).digest()))
            full = whole(new)
            if text is not None:
                if full is None:
                    st["rendered_but_refused"] += 1
                    print("REFUSED", path, flush=True)
                elif text == full:
                    st["rendered_same"] += 1
                else:
                    st["rendered_diff"] += 1
                    if os.environ.get("SWEEP_DUMP"):          # the case, to replay: old listing, new bytes
                        stem = os.path.join(os.environ["SWEEP_DUMP"], f"diff{st['rendered_diff']}")
                        open(stem + ".old.txt", "w").write(held[hashlib.sha256(data).digest()])
                        open(stem + ".old.bin", "wb").write(data)
                        open(stem + ".new.bin", "wb").write(new)
                    import difflib
                    print("DIFF", path, "".join(list(difflib.unified_diff(
                        full.splitlines(True), text.splitlines(True), "nvdisasm", "rendered", n=1))[:12]),
                        flush=True)
            else:
                why = "whole-pass-refused" if full is None else why_not(data, new, arch)
                st["fallback"][why] = st["fallback"].get(why, 0) + 1
            if full is not None:                        # chain: the next edit starts from this variant
                data = new
                held[hashlib.sha256(new).digest()] = full
                cd._keep(new, cd._target(full), tag, True)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
