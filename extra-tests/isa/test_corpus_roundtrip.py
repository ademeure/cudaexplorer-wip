"""Decode the Corpus Search instruction words, assemble the text again and compare all 128 bits.

The words come from ptxas, and the gallery stores the text nvdisasm printed for each, so this
checks the decoder and the assembler against NVIDIA's tools rather than against each other.
Each table is checked on a fixed sample of its distinct words. Set SASS_CORPUS=all to check
every word (about half a million, under a minute), or a number for a larger sample. Build the
assembler first with `make sass-native`, or point SASS_BIN at a build.

nvdisasm does not print every field, so some words cannot be rebuilt from their text.
HIDDEN lists each known case. Any other difference fails the test.
"""
import collections
import json
import os
from pathlib import Path
import random
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
GALLERY = ROOT / "sass-isa/viewer/gallery"
ARCHES = ("sm_75", "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a")
SAMPLE = 1500

# Every field that nvdisasm leaves out of the text of a shipped word: (arches, mnemonic roots,
# bits, what the field is). A word may differ from its rebuilt word only inside the bits of one
# entry whose arch and root match it, and the rebuilt word must decode to the same text.
# `sass decode` warns about each such word.
HIDDEN = (
    (("sm_80", "sm_89"), ("LDG", "LD"), set(range(32, 38)), "the memory descriptor register of loads"),
    (("sm_80", "sm_89"), ("STG", "ST", "RED", "ATOMG", "LDGSTS"), set(range(64, 70)),
     "the memory descriptor register of stores and atomics"),
    (("sm_75", "sm_80", "sm_89"), ("LD", "ST", "LDG", "STG"), {90}, "bit 90 of the [URx] address form"),
    (("sm_100a", "sm_103a"), ("SULD", "SUST", "SURED", "TXD", "TLD4"), set(range(48, 56)),
     "bits 48-55 of the surface and texture forms"),
    (("sm_90a", "sm_100a", "sm_103a", "sm_120a"), ("UTMAPF", "UBLKPF"), set(range(40, 48)),
     "the unused uniform register field of the prefetch forms"),
    (("sm_80",), ("ULEA",), set(range(87, 91)), "the unused predicate input of ULEA.HI"),
    (("sm_89",), ("BAR",), set(range(87, 90)), "the unused predicate of BAR.ARV and BAR.SYNC"),
    (("sm_89",), ("IMMA",), {81}, "bit 81 of IMMA.8832"),
    (ARCHES, "NAN", set(range(32, 57)), "the payload of a NaN immediate, which nvdisasm prints as +QNAN"),
)


def sample_size():
    value = os.environ.get("SASS_CORPUS", "").strip().lower() or str(SAMPLE)
    if value == "all":
        return None
    if not value.isdigit() or int(value) < 1:
        pytest.fail(f"SASS_CORPUS={value!r} must be 'all' or a positive number of words")
    return int(value)


def gallery_words():
    """{arch: {word: nvdisasm text}} for every distinct word, in gallery order."""
    if os.environ.get("SASS_CORPUS"):
        import zstandard as zstd    # an explicit request fails rather than skips
    else:
        zstd = pytest.importorskip("zstandard")

    def unpack(name):
        with (GALLERY / name).open("rb") as f:
            return zstd.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()

    records = json.loads(unpack("catalog.json.zst"))["records"]
    texts = unpack("instructions.txt.zst").decode().split("\n")
    ids = [int(x) >> 4 for x in unpack("positions.csv.zst").decode().split(",") if x.strip()]
    lines = unpack("words.jsonl.zst").decode().splitlines()
    assert len(lines) == len(records)
    words = collections.defaultdict(dict)
    position = 0
    for (path, _name, count, *_), line in zip(records, lines):
        codes = json.loads(line)[0]
        assert len(codes) == count * 32
        for i in range(count):
            words[path.split("/")[1]].setdefault(int(codes[32 * i:32 * i + 32], 16), texts[ids[position + i]])
        position += count
    assert position == len(ids)
    return words


@pytest.fixture(scope="module")
def corpus():
    return gallery_words()


@pytest.fixture(scope="module")
def sass():
    from rsi_core.paths import SASS_BIN_ENV, Unresolved, sass_bin
    try:
        return sass_bin()
    except Unresolved as exc:
        if any(os.environ.get(name, "").strip() for name in SASS_BIN_ENV):
            pytest.fail(f"The assembler named in the environment is unusable: {exc}")
        pytest.skip(f"Build the assembler first with `make sass-native` ({exc})")


def serve(sass, arch, requests):
    schema = ROOT / f"sass-isa/schemas/{arch}/schema.json"
    payload = "".join(json.dumps(r) + "\n" for r in requests)
    p = subprocess.run([sass, "serve", "--schema", schema], input=payload, capture_output=True,
                       text=True, timeout=600)
    replies = [json.loads(line) for line in p.stdout.splitlines()]
    assert p.returncode == 0 and len(replies) == len(requests), p.stderr[-2000:]
    return replies


def control(word):
    """The control fields of a word in the form the assembler takes them."""
    fields = {"stall": (105, 4), "yield": (109, 1), "wr_barrier": (110, 3), "rd_barrier": (113, 3),
              "wait_mask": (116, 6)}
    return {k: word >> start & (1 << n) - 1 for k, (start, n) in fields.items()}


def squash(text):
    """nvdisasm's spacing, without its list of BRX targets and the final ';'."""
    text = re.sub(r"\(\*.*\*\)", "", text).strip().rstrip(";").strip()
    return re.sub(r"\s+", " ", text).replace(" ,", ",")


# A label or relocation in nvdisasm's text, where the decoder prints the number itself.
SYMBOL = re.compile(r"`\([^)]*\)|\d+@(?:hi|lo)\(\(.*?\)\)")


def same_text(ours, theirs):
    """Compare with nvdisasm's text, letting a label or relocation stand for any number."""
    pattern = "".join(re.escape(part) if i % 2 == 0 else r"-?(?:0x[0-9a-f]+|\d+)"
                      for i, part in enumerate(SYMBOL.sub("\0", squash(theirs)).split("\0")))
    return re.fullmatch(pattern, squash(ours)) is not None


def root(text):
    return re.sub(r"^@!?U?P\w+\s+", "", text).split()[0].split(".")[0]


def hidden(arch, text, diff):
    """The HIDDEN entry that explains every differing bit, or None."""
    bits = {b for b in range(128) if diff >> b & 1}
    for arches, roots, where, why in HIDDEN:
        named = ("QNAN" in text or "SNAN" in text) if roots == "NAN" else root(text) in roots
        if arch in arches and named and bits <= where:
            return why
    return None


@pytest.mark.parametrize("arch", ARCHES)
def test_corpus_words_round_trip(arch, corpus, sass):
    texts = corpus[arch]
    words = sorted(texts)
    assert words, f"The Corpus Search examples hold no {arch} words"
    size = sample_size()
    if size is not None and size < len(words):
        words = random.Random(arch).sample(words, size)
    decoded = serve(sass, arch, [{"op": "dec", "hex": f"{w:032x}"} for w in words])
    problems, rebuilt, explained = [], [], collections.Counter()
    for word, reply in zip(words, decoded):
        if not reply.get("ok"):
            problems.append(f"{word:032x} ({texts[word]}) does not decode: {reply.get('error')}")
        elif not same_text(reply["sass"], texts[word]):
            problems.append(f"{word:032x} decodes as {reply['sass']!r}, nvdisasm printed {texts[word]!r}")
        else:
            rebuilt.append((word, reply["sass"]))
    requests = [{"op": "asm", "text": text, "control": control(word), "reuse": word >> 122 & 15}
                for word, text in rebuilt]
    changed = []
    for (word, text), reply in zip(rebuilt, serve(sass, arch, requests)):
        if not reply.get("ok"):
            problems.append(f"{word:032x} ({text}) does not assemble again: {reply.get('error')}")
        elif int(reply["ic"], 16) != word:
            changed.append((word, text, reply["ic"]))
    # A rebuilt word may differ only in a hidden field: it must read as the same text.
    again = serve(sass, arch, [{"op": "dec", "hex": ic} for _, _, ic in changed]) if changed else []
    for (word, text, ic), reply in zip(changed, again):
        why = hidden(arch, text, int(ic, 16) ^ word)
        if why and reply.get("sass") == text:
            explained[why] += 1
        else:
            problems.append(f"{word:032x} ({text}) assembles as {ic} ({reply.get('sass')})")
    for why, count in sorted(explained.items()):
        print(f"{arch}: {count} of {len(words)} words differ only in {why}")
    assert not problems, f"{len(problems)} of {len(words)} {arch} words:\n" + "\n".join(problems[:20])
