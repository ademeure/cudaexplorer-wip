"""Decode an example word of every variant in every shipped table with a local assembler build, then assemble
the text again. test_assembler_every_word.py does the same for every generated word.

Build the tools with make tools, or point SASS_BIN and CUDA_EDIT_BIN at your builds. Without them these tests skip.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCHES = json.loads((ROOT / "DISTRIBUTION.json").read_bytes())["architectures"]
SASS = Path(os.environ.get("SASS_BIN") or ROOT / "sass-isa/regen-rs/target/release/sass")
CUDA_EDIT = Path(os.environ.get("CUDA_EDIT_BIN") or ROOT / "cudaparsers/target/release/cuda-edit")
# Decoded spellings that the assembler refuses on every build so far. A new refusal fails.
REFUSED = {"@UP0 USETMAXREG.DEALLOC.CTAPOOL UR0;"}


def tool(path):
    if not path.is_file():
        pytest.skip(f"No {path}. Build it with make tools.")
    return path


def round_trip(arch, every_word):
    """Problems found when decoding the table's words and assembling each distinct text."""
    schema = ROOT / f"sass-isa/schemas/{arch}/schema.json"
    rows = json.loads(schema.with_name("witnesses.json").read_bytes())["vks"]
    expected = {}
    for variant, row in rows.items():
        for word in row["generated"] if every_word else [row["default"]["ic_hex"]]:
            expected[int(word, 16)] = variant

    def run(task, *args, data=None):
        proc = subprocess.run([SASS, task, schema, *args], input=data, capture_output=True, text=True, timeout=300)
        assert proc.returncode in (0, 1) and proc.stdout, f"{arch} {task}: {proc.stderr[-2000:]}"
        return proc.stdout.splitlines()

    decoded = [line.split("\t", 2) for line in run("decode", data="".join(f"{w:032x}\n" for w in expected))]
    problems = [f"{arch} {word} decodes as {key}, not {expected.get(int(word, 16))}"
                for word, key, _ in decoded if expected.get(int(word, 16)) != key]
    if len(decoded) != len(expected):
        problems.append(f"{arch} decoded {len(decoded)} of {len(expected)} words")
    texts = sorted({text for _, _, text in decoded})
    # One result line per text, in order: the word, its variant and the text, or FAIL and the text.
    results = []
    for line in run("assemble", *texts):
        if m := re.fullmatch(r"([0-9a-f]{32})  \S+\s+(.*)", line):
            results.append((m[1], m[2]))
        elif m := re.match(r"FAIL: could not assemble '(.*)' \(", line):
            results.append((None, m[1]))
    if [text for _, text in results] != texts:
        problems.append(f"{arch} assembly results do not match the {len(texts)} texts in order")
    refused = {text for word, text in results if word is None}
    words = [(word, text) for word, text in results if word]
    problems += [f"{arch} cannot assemble {text!r}" for text in sorted(refused - REFUSED)]
    # Each assembled word must decode to the text it came from.
    again = [line.split("\t", 2)[2] for line in run("decode", data="".join(word + "\n" for word, _ in words))]
    problems += [f"{arch} assembles {text!r} as {word}, which decodes as {back!r}"
                 for (word, text), back in zip(words, again) if back != text]
    if len(again) != len(words):
        problems.append(f"{arch} decoded {len(again)} of {len(words)} assembled words")
    return problems


def check_tables(every_word):
    tool(SASS)
    # three at a time: each sass run holds 1.0 to 1.6 GB while it reads a schema (measured with
    # /usr/bin/time on Linux x86-64), so all seven at once peaked near 9 GB and died under a 6 GB cap
    with ThreadPoolExecutor(min(3, len(ARCHES))) as pool:
        problems = [p for found in pool.map(round_trip, ARCHES, [every_word] * len(ARCHES)) for p in found]
    assert not problems, "\n".join(problems[:20])


def test_each_variants_example_word_round_trips():
    check_tables(every_word=False)


def test_cuda_edit_reproduces_a_cubin_and_refuses_unmapped_growth(tmp_path):
    spec = importlib.util.spec_from_file_location("cx_tools", ROOT / "tests/tools.py")
    tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    try:
        tools.cubin(tool(CUDA_EDIT), tmp_path)
    except SystemExit as exc:
        pytest.fail(str(exc))
