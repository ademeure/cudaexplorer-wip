"""The roundtrip.py command line: the commands that turn a kernel's instruction words into text a
person can edit and back, assemble plain SASS files, and check words against nvdisasm.

Run it as `python3 sass-isa/tools/roundtrip.py <schema.json> <mode>`; `--help` lists the modes.
One mode runs per call. The corpus-wide modes of the original harness are left out, because the
instruction corpus they read does not ship; extra-tests/isa/test_corpus_roundtrip.py covers that
ground against the Corpus Search kernels.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import ctrl_fields
import roundtrip as RT
import roundtrip_text
import schema_decode as SD
from sass_assemble import AssembleError, SassAssembler
from rsi_core import sched_presets
from sass_assemble_sched import _SCHED_PRESETS, _SCHED_WORDS, _parse_sched_spec, print_schedule

USAGE = (
    "usage: roundtrip.py <schema.json> <mode> [--arch sm_XX]\n"
    "  --decode-bytes HEX [--text OUT | --compact OUT | --out OUT]\n"
    "                                          hex words, one per line (- for stdin), to text:\n"
    "                                          plain lines, the editable text, or compact JSONL\n"
    "  --assemble-text IN | --assemble IN      the editable text or compact JSONL back to bytes\n"
    "                                          [--out BIN]\n"
    "  --assemble-sass IN [--sched [MODE]]     plain SASS lines to bytes [--out BIN]; --sched\n"
    "                                          predicts the control fields (MODE nvidia_mimicry,\n"
    "                                          the default, conservative or exact; ',nobarriers'\n"
    "                                          keeps the scoreboards)\n"
    "  --verify HEX [--expect HEX]             nvdisasm, legality and the schema per word")

_VALUES = ("--text", "--compact", "--assemble", "--assemble-text", "--out", "--assemble-sass",
           "--decode-bytes", "--verify", "--expect", "--arch")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="roundtrip.py", add_help=False, allow_abbrev=False,
                                 usage="roundtrip.py <schema.json> <mode> [flags] (see --help)")
    for flag in _VALUES:
        ap.add_argument(flag)
    ap.add_argument("--sched")
    return ap


def _sched_words(args: list) -> list:
    """`args` with each bare --sched given its value: the next word only when it names a mode,
    else the default preset (the global default when one is set)."""
    out = []
    for a in args:
        if out and out[-1] == "--sched" and a.split(",")[0] in _SCHED_WORDS:
            out[-1] = f"--sched={a}"
        else:
            out.append(a)
    default = sched_presets.DEFAULT
    if "--sched" in out:
        try:
            chosen = sched_presets.global_default(allowed=_SCHED_PRESETS)
        except sched_presets.SchedSpellingError as e:
            raise SystemExit(f"--sched: {e}") from None
        default = chosen.spelling if chosen else default
    return [f"--sched={default}" if a == "--sched" else a for a in out]


def _run(schema_path: str, o) -> int:
    """Run the one mode the options select."""
    if o.decode_bytes is not None:
        if o.text:
            return write_text(schema_path, o.decode_bytes, o.text)
        if o.compact:
            return write_compact(schema_path, o.decode_bytes, o.compact)
        return decode_bytes_file(schema_path, o.decode_bytes, o.out)
    if o.verify is not None:
        return verify_bytes_file(schema_path, o.verify, o.expect, arch=o.arch)
    if o.assemble_sass:
        return assemble_sass_file(schema_path, o.assemble_sass, o.out, sched=o.sched)
    if o.assemble:
        return assemble_file(schema_path, o.assemble, o.out)
    if o.assemble_text:
        return roundtrip_text.assemble_text(schema_path, o.assemble_text, o.out)
    print(USAGE, file=sys.stderr)
    return 2


def main(argv) -> int:
    # --help before or after the schema, as roundtrip.py's docstring spells it
    help_requested = any(a in ("-h", "--help") for a in argv[1:3])
    if len(argv) < 2 or help_requested:
        print(USAGE)
        return 0 if help_requested else 2
    schema_path = argv[1]
    if not os.path.exists(schema_path):
        print(f"error: schema not found: {schema_path}", file=sys.stderr)
        return 2
    o = _parser().parse_args(_sched_words(argv[2:]))
    if o.sched is not None:
        try:
            _parse_sched_spec(o.sched)        # a bad spec refuses before any work
        except ValueError as e:
            raise SystemExit(f"--sched: {e}")
    return _run(schema_path, o)


# ---- hex words -> the compact JSONL (nvrt1) or the editable text --------------------

def _routed_words(schema_path, in_path):
    """(variants, route, words, templates) for the hex words in `in_path`."""
    schema = RT.read_schema(schema_path)
    SD.load_modifier_order_from_schema(schema)
    variants = schema["variants"]
    route = RT.S.build_router(schema)
    words = list(_iter_hex_words(in_path))
    templates = RT.build_templates(variants, route, [(ic, None) for ic in words])
    return variants, route, words, templates


def _decoded(variant, ic):
    try:
        return SD.decode_ic(variant, ic)
    except Exception as e:      # noqa: BLE001 - the text is for humans only
        return f"<DECODE_ERROR:{type(e).__name__}>"


def write_compact(schema_path, in_path, out_path):
    """Hex words -> the compact JSONL, each row with its decoded text as "s"; then read the file
    back and check that it rebuilds every word."""
    variants, route, words, templates = _routed_words(schema_path, in_path)
    header = {"_format": "nvrt1", "_schema": os.path.basename(schema_path),
              "_control": "stall105-108 yield109 wrb110-112 rdb113-115 wait116-121",
              "_templates": {vk: f"{val:x}" for vk, (val, _m) in templates.items()}}
    with open(out_path, "w") as jf:
        jf.write(json.dumps(header, separators=(",", ":")) + "\n")
        for ic in words:
            vk = route(ic)
            row = RT.compact_encode(ic, vk, templates)
            if vk is not None:
                row["s"] = _decoded(variants[vk], ic)
            jf.write(json.dumps(row, separators=(",", ":")) + "\n")
    return _report_rebuild(out_path, words, _read_compact(out_path))


def write_text(schema_path, in_path, out_path):
    """Hex words -> the editable text, one instruction per line; then read the file back and
    check that it rebuilds every word."""
    variants, route, words, templates = _routed_words(schema_path, in_path)
    with open(out_path, "w") as f:
        f.write("# nvrt-text v1 -- human-editable, round-trippable SASS\n")
        f.write(f"# schema={os.path.basename(schema_path)}\n")
        f.write("# Each line: <SASS> ;; <scheduling> ;; <variant> <body-payload-hex> [;; ops: <operands>]\n")
        f.write("# Reassemble with: roundtrip.py <schema> --assemble-text <thisfile> --out <bytes.bin>\n")
        f.write("# EDITABLE:\n")
        f.write("#  * <scheduling> -- the control word raw SASS DROPS: stall=0-15 yield=0/1\n")
        f.write("#      wrbar/rdbar=barrier idx 0-6 or - (none)  wait=6-bit mask  reuse=nibble\n")
        f.write("#  * ops: -- the simple register/immediate operands (R/UR/P/UP/imm), in order;\n")
        f.write("#      change a value (e.g. R53->R54, 0x1->0x2) and it re-encodes to those bits.\n")
        f.write("#  * mods: -- the dotted modifiers (dtype/shape groups + flags), in bit order;\n")
        f.write("#      change a token to another in its set (e.g. U16x2->U32, or - <-> a flag name).\n")
        f.write("#  * addr: -- the address sub-operands of a bracketed/desc operand (role=token),\n")
        f.write("#      e.g. addr: r_addr=R0 imm=0x8 -> edit the base register or plain offset.\n")
        f.write("# The leading SASS string is a read-only rendered view; edit the fields above instead.\n")
        f.write("# (Scaled/offset address immediates stay in the lossless payload -- still bit-exact.)\n")
        for vk, (val, _m) in templates.items():
            f.write(f"#T {vk} {val:x}\n")
        for ic in words:
            vk = route(ic)
            sass = _decoded(variants[vk], ic) if vk else "<no-variant>"
            f.write(roundtrip_text.text_line(ic, vk, sass, templates, variants.get(vk)) + "\n")
    tmpl, lines = roundtrip_text._read_text_file(out_path)
    return _report_rebuild(out_path, words,
                           [roundtrip_text.parse_text_line(ln, tmpl, variants) for ln in lines])


def _report_rebuild(out_path, words, rebuilt) -> int:
    exact = sum(1 for got, want in zip(rebuilt or [], words) if got == want)
    print(f"wrote {out_path}: {len(words)} instruction(s), {exact} rebuilt bit-exactly from the file")
    return 0 if rebuilt is not None and exact == len(words) == len(rebuilt) else 1


def _read_compact(path):
    """The words of an nvrt1 compact JSONL, or None when it is not one."""
    with open(path) as jf:
        hdr = json.loads(jf.readline())
        if hdr.get("_format") != "nvrt1":
            return None
        tmpl = RT.templates_from_header(hdr)
        return [RT.compact_decode(json.loads(ln), tmpl) for ln in jf if ln.strip()]


def assemble_file(schema_path, in_path, out_path=None):
    """Compact JSONL -> raw instruction bytes (16-byte little-endian words to out_path when
    given); always prints a count."""
    words = _read_compact(in_path)
    if words is None:
        print(f"error: {in_path} is not an nvrt1 compact JSONL", file=sys.stderr)
        return 2
    RT.write_words(in_path, out_path, words)
    return 0


# ---- plain SASS -> bytes ------------------------------------------------------------

def _assemble_lines(asm, in_path, show):
    """Assemble each SASS line of `in_path` ('#' comments, optional ' ;; stall=..'
    suffix): (words, texts, failures), printing each failure and, with `show`,
    each word."""
    rows = []
    with open(in_path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line, sep, suffix = line.partition(";;")
            rows.append((lineno, line.strip(),
                         ctrl_fields.fields_of(ctrl_fields.parse_sched(suffix)) if sep else None))
    try:   # one nvdisasm call reads every new word back; each line's own check then hits the store
        asm.assemble_batch([t for _, t, _ in rows], controls=[c for _, _, c in rows])
    except Exception:  # noqa: BLE001 - the per-line pass below reports whatever fails
        pass
    words, texts, bad = [], [], 0
    for lineno, line, ctl in rows:
        try:
            r = asm.assemble(line, control=ctl)
        except AssembleError as e:
            bad += 1
            print(f"{in_path}:{lineno}: FAIL {line!r}: {e}")
            for why in e.reasons[:4]:
                print(f"    - {why}")
            continue
        words.append(r["ic"])
        texts.append(r["sass"])
        if show:
            print(f"{r['ic']:032x}  {r['sass']}")
    return words, texts, bad


def assemble_sass_file(schema_path, in_path, out_path=None, sched=None):
    """Assemble plain SASS lines ('#' comments, optional ' ;; stall=..' suffix)
    into 16 bytes per instruction.

    `sched` None keeps the static control word or per-line suffix; a sass_sched
    preset spec ("nvidia_mimicry", "conservative" or "exact", optionally ",nobarriers") predicts the
    control fields for the whole sequence via tools/stall/sass_sched,
    overriding suffix values except reuse. With ",nobarriers" the scoreboard
    fields stay and every uncovered dependency is named on stderr. Fail-closed:
    an assembly failure, a hazard or a missing artifact bundle (SASS_SCHED_DATA)
    writes no bytes."""
    asm = SassAssembler(schema_path, allow_illegal=True)
    words, texts, bad = _assemble_lines(asm, in_path, show=sched is None)
    if sched is not None:
        if bad:
            print("--sched: refusing to schedule a partial sequence "
                  "(assembly failures above)", file=sys.stderr)
            return 1
        mode, want_barriers = _parse_sched_spec(sched)
        words = print_schedule(words, texts, mode, want_barriers, asm.schema.get("arch"))
        if words is None:
            return 1
    if out_path:
        with open(out_path, "wb") as of:
            of.write(b"".join(ic.to_bytes(16, "little") for ic in words))
        print(f"wrote {len(words)} instruction(s) ({16*len(words)} bytes) to {out_path}")
    return 1 if bad else 0


# ---- hex word lists -----------------------------------------------------------------

def _iter_hex_words(path, stdin_dash=True):
    """32-hex-char ICs, one per line ('#' comments; '-' reads stdin), read lazily."""
    src = sys.stdin if stdin_dash and path == "-" else open(path)
    return (RT.ic_from_hex(ln.split("#", 1)[0]) for ln in src if ln.split("#", 1)[0].strip())


def decode_bytes_file(schema_path: str, in_path: str, out_path: str | None = None,
                      compact: bool = False) -> int:
    """32-hex-char ICs (one per line, '#' comments, '-' for stdin) -> one editable
    SASS text line (or compact JSONL row) each."""
    c = RT.Codec(schema_path)
    words = _iter_hex_words(in_path)     # opens the input first: a missing one creates no output
    with open(out_path, "w") if out_path else contextlib.nullcontext(sys.stdout) as out:
        for ic in words:
            out.write(json.dumps(c.decode_jsonl(ic)) + "\n" if compact else
                      f"{RT.ic_to_hex(ic)}  {c.sass(ic)}  ;; {ctrl_fields.format_sched(ic)}\n")
    return 0


def verify_bytes_file(schema_path: str, in_path: str, expect_path: str | None = None,
                      arch: str | None = None) -> int:
    """Per IC, nvdisasm decode, legality and the schema render, plus the 128-bit diff
    against a parallel `--expect` list. Non-zero exit on any illegal IC or expected
    diff. The oracle runs as the schema's arch (or `arch`)."""
    c = RT.Codec(schema_path)
    arch = RT.select_arch(arch or RT.arch_token_for_schema(schema_path, c.schema))
    got = list(_iter_hex_words(in_path))     # a malformed word refuses before any verdict prints
    exp = list(_iter_hex_words(expect_path, stdin_dash=False)) if expect_path else []
    bad = 0
    for i, ic in enumerate(got):
        v = c.verify(ic, arch)
        print(f"[{'OK ' if v['legal'] else 'ILLEGAL'}] {v['ic']}  nvdisasm: {v['nvdisasm'] or '<rejected>'}")
        print(f"           schema  : {v['schema']}  (match={v['matches']})")
        bad += not v["legal"]
        if i < len(exp):
            diff = [b for b in range(128) if ((ic ^ exp[i]) >> b) & 1]
            if diff:
                bad += 1
                print(f"           DIFF vs expected at bits {diff}  "
                      f"(emitted {v['ic']} != expected {RT.ic_to_hex(exp[i])})")
            else:
                print("           bytes == expected ✓")
    return 1 if bad else 0
