"""Canonical float-immediate (FI) codec: the nvdisasm-faithful render and its exact inverse, shared
by schema_decode and the assembler so they cannot drift. Pure; lives in tools/ so schema_decode
can import it with only tools/ on the path. Mirrored in regen-rs/crates/core/src/decoder.rs."""
from __future__ import annotations

import math
import struct
from decimal import Context, Decimal


def double_hi_field(length: int, force_double_hi: bool, base_name: str) -> bool:
    """A 32-bit FI field holding the high word of an FP64 (DADD/DMUL/DFMA/DSETP,
    MUFU.RCP64H/RSQ64H); mirrored in Rust is_double_hi_field."""
    return length == 32 and (force_double_hi or base_name.startswith("D"))


def render_float(v: int, length: int, base_name: str = "",
                 force_double_hi: bool = False, bf16: bool = False) -> str:
    """Render an FI as nvdisasm does (16-, 32- and 64-bit widths as floats, others `0x<bits>`).
    `force_double_hi`: a 32-bit field is an FP64's high word; `bf16`: a 16-bit field is BF16, not
    FP16."""
    if v == 0:
        return "0"
    # Negative zero: test the bit pattern before `f == 0` (Python's -0.0 == 0).
    if length in (16, 32, 64) and v == (1 << (length - 1)):
        return "-0.0"
    treat_as_double_hi = double_hi_field(length, force_double_hi, base_name)
    if treat_as_double_hi:
        f = struct.unpack("<d", struct.pack("<Q", (v & 0xFFFFFFFF) << 32))[0]
    elif length == 32:
        f = struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]
    elif length == 64:
        f = struct.unpack("<d", struct.pack("<Q", v & ((1 << 64) - 1)))[0]
    elif length == 16 and bf16:
        # BF16 is an FP32's high half.
        f = struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0]
    elif length == 16:
        f = struct.unpack("<e", struct.pack("<H", v & 0xFFFF))[0]
        # The precision lost is exactly FP16's, matching nvdisasm.
        f = float(f)
    else:
        return f"0x{v:x}"
    # nvdisasm prints the exact decimal expansion, not Python's shortest round trip.
    if f == 0:
        return "0"
    # int(inf) and Decimal(inf) raise.
    if math.isnan(f):
        # Quiet bit from the original encoding (a cast can quiet it); nvdisasm trails SNAN with a
        # space.
        quiet = {64: (v >> 51) & 1,
                 32: ((v >> 19) & 1) if treat_as_double_hi else ((v >> 22) & 1),
                 16: ((v >> 6) & 1) if bf16 else ((v >> 9) & 1)}.get(length, 1)
        sign = "+" if math.copysign(1.0, f) > 0 else "-"
        return f"{sign}QNAN" if quiet else f"{sign}SNAN "
    if math.isinf(f):
        return "+INF" if f > 0 else "-INF"
    # Scientific below 1e-4; the 1e9 upper switch is calibrated in tools/test_float_render.py.
    abs_f = abs(f)
    upper_sci = 1e9
    if f == int(f) and abs_f < upper_sci:
        return repr(int(f))
    d = Decimal(f)
    use_sci = abs_f < 1e-4 or abs_f >= upper_sci
    # nvdisasm's precision: 21 digits for positive-exponent scientific, else 20 (1e20 would lose a
    # digit).
    sig_digits = 21 if (use_sci and abs_f >= 1.0) else 20
    d20 = +Context(prec=sig_digits).create_decimal(d)
    if use_sci:
        sign, digits, exp = d20.as_tuple()
        sign_str = "-" if sign else ""
        digits_str = "".join(str(x) for x in digits)
        if len(digits_str) == 1:
            mant = digits_str
            new_exp = exp
        else:
            mant = f"{digits_str[0]}.{digits_str[1:]}"
            new_exp = exp + len(digits_str) - 1
        # exp >= 0 pads to 20 fraction digits; exp < 0 strips trailing zeros.
        if new_exp >= 0:
            target_frac = 20
            if "." in mant:
                int_part, frac = mant.split(".", 1)
                if len(frac) < target_frac:
                    frac = frac + "0" * (target_frac - len(frac))
                mant = f"{int_part}.{frac}"
            else:
                mant = f"{mant}." + "0" * target_frac
        else:
            if "." in mant:
                int_part, frac = mant.split(".", 1)
                frac = frac.rstrip("0")
                mant = f"{int_part}.{frac}" if frac else int_part
        # The exponent is always two digits.
        if new_exp < 0:
            exp_str = f"-{abs(new_exp):02d}"
        else:
            exp_str = f"+{new_exp:02d}"
        return f"{sign_str}{mant}e{exp_str}"
    else:
        s = format(d20, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s


def parse_float(token: str, length: int, base_name: str = "",
                force_double_hi: bool = False, bf16: bool = False) -> int:
    """Inverse of render_float: token -> exact `length`-bit field. `0f<hex>` and legacy `-0f<hex>`
    (the `-` sets the sign bit) are literal; friendly tokens decode to canonical bits (a non-
    canonical NaN needs `0f<hex>`); malformed returns the `mask ^ 1` sentinel."""
    if length == 0:
        return 0
    mask = (1 << length) - 1
    t = token.strip()
    tl = t.lower()
    # Rust rejects PEP-515 underscores; keep the decoders in lockstep.
    if "_" in t:
        return mask ^ 1
    # `0x<hex>` is not accepted: the assembler routes it to an integer immediate.
    neg_hex = tl.startswith("-0f")
    if tl.startswith("0f") or neg_hex:
        try:
            bits = int(t[3:] if neg_hex else t[2:], 16) & mask
        except ValueError:
            return mask ^ 1
        if neg_hex:
            bits |= 1 << (length - 1)  # Width-aware sign bit.
        return bits
    treat_as_double_hi = double_hi_field(length, force_double_hi, base_name)
    up = t.upper().rstrip()  # `+SNAN ` renders with a trailing space.
    sign = 1 if up.startswith("-") else 0
    core = up.lstrip("+-")

    def _special(qbit: bool, signaling: bool) -> int:
        # For double-hi the field keeps the high 32 bits, so the signaling payload must sit at bit
        # 32 (bit 0 would collapse SNAN to +INF).
        snan_payload = (1 << 32) if treat_as_double_hi else 1
        man_low = snan_payload if signaling else 0
        if length == 64 or treat_as_double_hi:
            man = (1 << 51) if qbit else man_low
            v = (sign << 63) | (0x7FF << 52) | man
            return ((v >> 32) & 0xFFFFFFFF) if treat_as_double_hi else (v & mask)
        if length == 16 and bf16:
            man = (1 << 6) if qbit else man_low
            return ((sign << 15) | (0xFF << 7) | man) & mask
        if length == 16:
            man = (1 << 9) if qbit else man_low
            return ((sign << 15) | (0x1F << 10) | man) & mask
        man = (1 << 22) if qbit else man_low
        return ((sign << 31) | (0xFF << 23) | man) & mask

    if core in ("QNAN", "NAN"):
        return _special(True, False)
    if core == "SNAN":
        return _special(False, True)
    if core in ("INF", "INFINITY"):
        return _special(False, False)
    if t == "-0.0":
        return (1 << (length - 1)) & mask
    if t == "0":
        return 0
    try:
        f = float(t)
    except ValueError:
        return mask ^ 1
    try:
        if treat_as_double_hi:
            return (struct.unpack("<Q", struct.pack("<d", f))[0] >> 32) & 0xFFFFFFFF
        if length == 32:
            return struct.unpack("<I", struct.pack("<f", f))[0]
        if length == 64:
            return struct.unpack("<Q", struct.pack("<d", f))[0]
        if length == 16 and bf16:
            return (struct.unpack("<I", struct.pack("<f", f))[0] >> 16) & 0xFFFF
        if length == 16:
            # IEEE binary16 round-to-nearest-even, as Rust f64_to_f16_bits().
            return struct.unpack("<H", struct.pack("<e", f))[0]
    except (OverflowError, struct.error):
        # Over-wide magnitude rounds to +/-INF, as Rust's `as f32`.
        return parse_float("-INF" if f < 0 else "+INF", length, base_name, force_double_hi, bf16)
    # Other widths (the 4-bit F2FP field): best-effort integer bits.
    try:
        return int(t) & mask
    except ValueError:
        return mask ^ 1


def lossless_fi_token(v: int, length: int, base_name: str = "",
                      force_double_hi: bool = False, bf16: bool = False) -> str:
    """The lossless token for an FI field: the friendly form only for a plain 32-bit FP32 value; NaN
    payloads, fp16/bf16, FP64-high and other widths use `0f<hex>`.
    """
    mask = (1 << length) - 1
    hex_tok = f"0f{v & mask:0{(length + 3) // 4}x}"
    # Only the NaN check needs the rendered text.
    if length != 32 or double_hi_field(length, force_double_hi, base_name):
        return hex_tok
    s = render_float(v, length, base_name, force_double_hi, bf16)
    return hex_tok if "NAN" in s else s
