"""roundtrip.py's command line: plain SASS to bytes, words to editable text or compact JSONL and back,
and the --sched word reading."""
from pathlib import Path

import pytest

import roundtrip as RT
import roundtrip_cli

SCHEMA = str(Path(__file__).resolve().parents[2] / "sass-isa" / "schemas" / "sm_103a" / "schema.json")
KERNEL = "FFMA R4, R8, R12, R16 ;; stall=2\nIADD3 R10, R4, R6, RZ ;\n# a comment\nEXIT ;\n"


@pytest.mark.parametrize("args, sched", [
    (["--sched"], "nvidia_mimicry"),
    (["--sched", "exact,nobarriers", "--out", "x"], "exact,nobarriers"),
    (["--sched", "--out", "x"], "nvidia_mimicry"),
    (["--sched", "conservative"], "conservative"),
    (["--sched=bogus"], "bogus"),                  # main refuses it before any work
])
def test_a_bare_sched_takes_the_next_word_only_when_it_names_a_mode(args, sched, monkeypatch):
    monkeypatch.delenv("KG_SCHED_DEFAULT", raising=False)
    assert roundtrip_cli._parser().parse_args(roundtrip_cli._sched_words(args)).sched == sched


def test_a_bad_sched_spec_refuses_before_any_work(tmp_path):
    with pytest.raises(SystemExit, match="--sched"):
        roundtrip_cli.main(["roundtrip.py", SCHEMA, "--assemble-sass", str(tmp_path / "none"),
                            "--sched=bogus"])


def test_no_mode_prints_the_usage(capsys):
    assert roundtrip_cli.main(["roundtrip.py"]) == 2
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA]) == 2
    assert "--assemble-sass" in capsys.readouterr().err


@pytest.fixture
def kernel_words(tmp_path, monkeypatch):
    """The hex words of a three-instruction kernel, assembled from plain SASS."""
    monkeypatch.setenv("SASS_ASSEMBLE_ORACLE_VERIFY", "0")   # nvdisasm is not needed for these checks
    src, binary = tmp_path / "k.sass", tmp_path / "k.bin"
    src.write_text(KERNEL)
    try:
        code = roundtrip_cli.main(["roundtrip.py", SCHEMA, "--assemble-sass", str(src), "--out", str(binary)])
    except Exception as e:      # noqa: BLE001 - the assembler binary is a local build
        pytest.skip(f"the assembler is not built here: {e}")
    assert code == 0
    data = binary.read_bytes()
    words = [data[i:i + 16].hex() for i in range(0, len(data), 16)]
    assert len(words) == 3
    hexfile = tmp_path / "k.hex"
    hexfile.write_text("\n".join(words) + "\n")
    return str(hexfile), data


def test_editable_text_rebuilds_the_words_and_takes_an_operand_edit(kernel_words, tmp_path):
    hexfile, data = kernel_words
    text, back = tmp_path / "k.txt", tmp_path / "back.bin"
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA, "--decode-bytes", hexfile, "--text", str(text)]) == 0
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA, "--assemble-text", str(text), "--out", str(back)]) == 0
    assert back.read_bytes() == data
    lines = text.read_text().splitlines()
    ffma = next(i for i, ln in enumerate(lines) if ln.startswith("FFMA"))
    assert " ;; ops: R4" in lines[ffma]
    lines[ffma] = lines[ffma].replace(" ;; ops: R4", " ;; ops: R5", 1)
    text.write_text("\n".join(lines) + "\n")
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA, "--assemble-text", str(text), "--out", str(back)]) == 0
    edited = RT.Codec(SCHEMA).sass(int.from_bytes(back.read_bytes()[:16], "little"))
    assert edited.startswith("FFMA R5, R8, R12, R16")


def test_compact_jsonl_rebuilds_the_words(kernel_words, tmp_path):
    hexfile, data = kernel_words
    compact, back = tmp_path / "k.jsonl", tmp_path / "back.bin"
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA, "--decode-bytes", hexfile, "--compact", str(compact)]) == 0
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA, "--assemble", str(compact), "--out", str(back)]) == 0
    assert back.read_bytes() == data


def test_decode_bytes_prints_text_and_the_control_fields(kernel_words, tmp_path):
    hexfile, _data = kernel_words
    out = tmp_path / "k.lst"
    assert roundtrip_cli.main(["roundtrip.py", SCHEMA, "--decode-bytes", hexfile, "--out", str(out)]) == 0
    first = out.read_text().splitlines()[0]
    assert "FFMA R4, R8, R12, R16" in first and "stall=2" in first
