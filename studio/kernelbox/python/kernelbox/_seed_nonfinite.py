"""Sparse IEEE exceptional values, written after a seed's ordinary fill."""
import hashlib


_BITS = {
    "f16": (2, (0x7e00, 0x7c00, 0xfc00)),
    "bf16": (2, (0x7fc0, 0x7f80, 0xff80)),
    "f32": (4, (0x7fc00000, 0x7f800000, 0xff800000)),
    "f64": (8, (0x7ff8000000000000, 0x7ff0000000000000, 0xfff0000000000000)),
}


def validate(spec, *, label="seed.nonfinite"):
    """Torch-free validation, also used before the MCP router admits a run."""
    if not isinstance(spec, dict) or set(spec) != {"count", "seed", "salt", "elem"}:
        raise ValueError(f"{label} needs exactly count, seed, salt and elem")
    for k, hi in (("count", 96), ("seed", (1 << 31) - 1), ("salt", (1 << 32) - 1)):
        v = spec[k]
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= hi:
            raise ValueError(f"{label}.{k} must be an integer from 0 to {hi}")
    if not isinstance(spec["elem"], str) or spec["elem"] not in _BITS:
        raise ValueError(f"{label}.elem must be f16, bf16, f32 or f64")
    return spec


def positions(spec, count):
    """SHA256 of ASCII seed:salt:draw, little-endian integer modulo the element count.

    Linear probing resolves collisions, so a tiny buffer still gets distinct positions.
    Neither Python's randomized hash nor a device random generator participates.
    """
    used = set()
    out = []
    for draw in range(min(spec["count"], count)):
        key = f"{spec['seed']}:{spec['salt']}:{draw}".encode("ascii")
        at = int.from_bytes(hashlib.sha256(key).digest(), "little") % count
        while at in used:
            at = (at + 1) % count
        used.add(at)
        out.append(at)
    return out


def apply(torch, view, spec):
    """Write the declared type's bits, including bf16 carried in an int16 buffer."""
    validate(spec)
    width, bits = _BITS[spec["elem"]]
    if view.element_size() != width or not view.is_contiguous():
        raise ValueError("seed.nonfinite requires a contiguous buffer of the declared element width")
    at = positions(spec, view.numel())
    if at:
        dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
        signed = [int.from_bytes(bits[i % 3].to_bytes(width, "little"), "little", signed=True)
                  for i in range(len(at))]
        view.view(dtype).reshape(-1)[at] = torch.tensor(signed, dtype=dtype, device=view.device)
    return dict(spec, positions=at)
