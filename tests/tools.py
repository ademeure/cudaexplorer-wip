#!/usr/bin/env python3
"""Exercise the command-line tools without nvcc, a driver, a network or a GPU."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
ISA = ROOT / "sass-isa"
DEMO = ROOT / "studio/kernelscope/demos/starting/triton_dsl/sm_120a/bundle/kernel.cubin"
TEXT = "FFMA R0, R1, R2, R3;"
WORD = "000fc200000000030000000201007223"
CONTROL = {"stall": 4, "yield": 0, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 5}
# A float immediate is as wide as its source format: 32 bits for F32, 16 for F16, and the high
# word of a double for F64. nvdisasm 13.5 reads each word back as the same text on every table.
IMMEDIATES = (("F2I.U32.CEIL.NTZ R0, 21;", 0x41a80000), ("F2F.F32.F16 R0, 21;", 0x4d40),
              ("F2I.U64.F64.CEIL R0, 21;", 0x40350000), ("MUFU.EX2.F16 R0, 1.5;", 0x3e00))
# ptxas's word for the first of them, from the Corpus Search examples.
PTXAS_F2I = "000e22000020b00041a8000000007905"
# An sm_89 global load whose memory descriptor register (UR4) the text does not show.
HIDDEN_DESC = "000ea2000c1e19000000000406027981"


def expect(ok, problem):
    if not ok:
        raise SystemExit(problem)


def command(*args, payload=None, error=False):
    proc = subprocess.run(args, input=payload, text=True, capture_output=True, timeout=120)
    expect((proc.returncode != 0) == error, f"Unexpected exit {proc.returncode} for {args[1]}\n{proc.stderr}")
    return proc.stdout + proc.stderr if error else proc.stdout


def instruction(sass, arch):
    schema = ISA / f"schemas/{arch}/schema.json"
    word, variant, *_ = command(sass, "assemble", schema, TEXT).split()
    number, decoded, text = command(sass, "decode", schema, word).strip().split("\t")
    expect(int(word, 16) == int(number, 16), f"{arch} returned a different word")
    expect(variant == decoded and text == TEXT, f"{arch} decoded {decoded} {text}")
    print(f"{arch}  {word}  {text}")
    if arch != "sm_89":
        return
    expect(word == WORD, "The sm_89 FFMA no longer matches the documented word")
    requests = [
        {"op": "asm", "text": TEXT, "control": CONTROL, "reuse": 0},
        {"op": "dec", "hex": WORD},
        {"op": "asm", "text": TEXT, "control": {"stall": 16}},
    ]
    payload = "".join(json.dumps(r) + "\n" for r in requests)
    lines = command(sass, "serve", "--schema", schema, payload=payload).splitlines()
    first, second, invalid = map(json.loads, lines)
    expect(first["ok"] and first["ic"] == "005fc800000000030000000201007223", "Wrong manual control word")
    expect(second["ok"] and second["sass"] == TEXT, "JSON decode did not match the CLI")
    expect(invalid["ok"] is False and "stall" in invalid["error"], "A 16-cycle stall should be refused")


def immediates_and_guards(sass, arch):
    schema = ISA / f"schemas/{arch}/schema.json"
    texts = [text for text, _ in IMMEDIATES]
    words = [line.split()[0] for line in command(sass, "assemble", schema, *texts).splitlines()]
    for word, (text, value) in zip(words, IMMEDIATES):
        found = int(word, 16) >> 32 & 0xFFFFFFFF
        expect(found == value, f"{arch} encodes {text} with immediate {found:#x}, not {value:#x}")
    decoded = [line.split("\t")[2] for line in command(sass, "decode", schema, *words, PTXAS_F2I).splitlines()]
    expect(decoded == texts + texts[:1], f"{arch} decodes these immediates as {decoded}")
    variants = json.loads(schema.read_bytes())["variants"]
    unguarded = [key for key, v in variants.items() if "predicate" not in v]
    expect(not unguarded, f"{arch} variants without a guard predicate field: {unguarded}")
    if arch == "sm_75":
        # FRND_0B13 once had no guard field: unguarded text became @P0 and guards were refused.
        frnd = "FRND.F64.TRUNC R8, c[0x0][0x178];"
        words = [line.split()[0] for line in command(sass, "assemble", schema, frnd, "@P3 " + frnd, "@!P2 " + frnd).splitlines()]
        guards = [int(word, 16) >> 12 & 0xF for word in words]
        expect(guards == [7, 3, 10], f"sm_75 FRND guards encode as {guards}")
    if arch in ("sm_75", "sm_80", "sm_89", "sm_90a"):
        # F2I from a constant bank: the source type at [84,2] is 3 for F64, 1 for F16 and 2 for F32.
        texts = [f"F2I.U64{src} R0, cx[UR2][0x0];" for src in (".F64", ".F16", "")]
        words = [line.split()[0] for line in command(sass, "assemble", schema, *texts).splitlines()]
        sources = [int(word, 16) >> 84 & 3 for word in words]
        expect(sources == [3, 1, 2], f"{arch} encodes the F2I source types as {sources}")


def run(*args):
    return subprocess.run(args, text=True, capture_output=True, timeout=120)


def decode_refusals(sass):
    schema = ISA / "schemas/sm_89/schema.json"
    proc = run(sass, "decode", schema, "0", WORD)
    expect(proc.returncode == 1 and proc.stdout.splitlines() == [
        "0\t\tERROR: no instruction in this table matches the word", f"{int(WORD, 16):x}\tFFMA_0223\t{TEXT}"]
        and "1 input line(s) could not be decoded" in proc.stderr,
        f"An unmatched word should be marked ERROR and exit 1\n{proc.stdout}{proc.stderr}")
    proc = run(sass, "decode", schema, HIDDEN_DESC)
    warning = (f"warning: {int(HIDDEN_DESC, 16):x}: the text does not show bit(s) 32-33, 35-37, so assembling it "
               "with these control bits gives 000ea2000c1e19000000003f06027981")
    expect(proc.returncode == 0 and proc.stderr.strip() == warning
           and proc.stdout == f"{int(HIDDEN_DESC, 16):x}\tLDG_1981\tLDG.E R2, [R6.64];\n",
           f"Decoding {HIDDEN_DESC} should warn that the text hides its descriptor register\n{proc.stderr}")
    with TemporaryDirectory() as directory:
        empty = Path(directory) / "empty.json"
        empty.write_text("{}")
        proc = run(sass, "assemble", empty, TEXT)
        expect(proc.returncode == 1 and "no variants table" in proc.stderr and "panicked" not in proc.stderr,
               f"A file without variants should be refused\n{proc.stderr}")


def cubin(editor, out):
    dump, copy = out / "dump", out / "copy.cubin"
    command(editor, "dump", DEMO, dump, "--no-disasm")
    expect("vadd_kernel" in command(editor, "list", dump), "Missing Triton entry")
    command(editor, "apply", dump, copy)
    expect(copy.read_bytes() == DEMO.read_bytes(), "A no-op edit changed the cubin")

    # A length change requires a map. Keep the test in the disposable dump.
    body = dump / "cubin0/vadd_kernel.bin"
    original = body.read_bytes()
    expect(original and len(original) % 16 == 0, "Unexpected instruction alignment")
    body.write_bytes(original + original[-16:])
    message = command(editor, "apply", dump, out / "unmapped.cubin", error=True)
    expect("vadd_kernel.map" in message and "provenance map" in message, "Missing length-change refusal")

    # An explicit identity map can rebuild metadata. Compare the code bytes.
    body.write_bytes(original)
    body.with_suffix(".map").write_text("".join(f"{i:#x}\n" for i in range(0, len(original), 16)))
    command(editor, "apply", dump, out / "mapped.cubin")
    command(editor, "dump", out / "mapped.cubin", out / "check", "--no-disasm")
    expect((out / "check/cubin0/vadd_kernel.bin").read_bytes() == original,
           "An identity map changed the kernel instructions")


def cuda_only_cubin(editor, target, out):
    # Change only the target tag of the sample in a disposable copy. This tests
    # the file policy without needing a target binary, a driver or the toolkit.
    out.mkdir()
    image = bytearray(DEMO.read_bytes())
    slot = 0x30 if 1 <= image[8] <= 7 else 0x31
    sm = int(target.removeprefix("sm_").removesuffix("a"))
    image[slot] = sm
    src, dump, copy = out / "sample.cubin", out / "dump", out / "copy.cubin"
    src.write_bytes(image)
    command(editor, "dump", src, dump, "--no-disasm")
    expect(f"sm_{sm}" in command(editor, "list", dump), f"Could not inspect {target}")
    command(editor, "apply", dump, copy)
    expect(copy.read_bytes() == image, f"Copy changed {target}")

    kernel = "vadd_kernel"
    body = dump / f"cubin0/{kernel}.bin"
    code = body.read_bytes()
    first = int.from_bytes(code[:16], "little")
    patches, lines, spec = out / "patches.txt", out / "lines.json", out / "compose.json"
    patches.write_text(f"0 {first:x} {first ^ 1:x}\n")
    lines.write_text(json.dumps({"schema": "cuda-edit/line-map@1", "kernel": kernel,
                                 "text_len": len(code), "rows": []}))
    spec.write_text(json.dumps({"schema": "cuda-edit/compose@1", "shell": src.name, "kernel": kernel,
                                "text": str(body), "pieces": []}))
    dest = out / "changed.cubin"
    for verb, *args in (
        ("param-append", src, kernel, dest),
        ("regcount", src, kernel, "64", dest),
        ("frame-grow", src, kernel, "1024", dest),
        ("cluster-dims", src, kernel, "1", "1", "1", dest),
        ("patch-words", src, kernel, dest, patches),
        ("line-map", src, dest, "--map", lines),
        ("compose", spec, dest),
        ("apply", dump, dest),
    ):
        if verb == "apply":
            body.write_bytes((first ^ 1).to_bytes(16, "little") + code[16:])
        message = command(editor, verb, *args, error=True)
        expect("supports CUDA compilation" in message and not dest.exists(),
               f"Expected a CUDA-only refusal for {target} {verb}. Got {message}")


def main(argv=None, *, release=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sass", type=Path, default=ISA / "regen-rs/target/release/sass")
    parser.add_argument("--cuda-edit", type=Path, default=ROOT / "cudaparsers/target/release/cuda-edit")
    args = parser.parse_args(argv)
    for binary in (args.sass, args.cuda_edit):
        expect(binary.is_file(), f"Build {binary.name} first. See docs/assembler.md.")
    help_text = command(args.sass, "--help")
    commands = {line.split()[0] for line in help_text.splitlines() if line.startswith("  ") and line.split()}
    expect({"decode", "assemble", "serve"} <= commands and not commands & {"oracle", "roundtrip", "diff"},
           f"Unexpected sass commands: {sorted(commands)}")
    if release is None:
        release = json.loads((ROOT / "DISTRIBUTION.json").read_text())
    for arch in release["architectures"]:
        instruction(args.sass, arch)
        immediates_and_guards(args.sass, arch)
    decode_refusals(args.sass)
    with TemporaryDirectory() as directory:
        out = Path(directory)
        for target in release["cuda_only"]:
            schema = out / "unsupported.json"
            schema.write_text(json.dumps({"arch": target}))
            message = command(args.sass, "assemble", schema, TEXT, error=True)
            expect("supports CUDA compilation" in message, f"Missing CUDA-only refusal for {target}")
            cuda_only_cubin(args.cuda_edit, target, out / target)
        cubin(args.cuda_edit, out)
    print("Manual controls, expected refusals and the cubin round trip passed.")


if __name__ == "__main__":
    main()
