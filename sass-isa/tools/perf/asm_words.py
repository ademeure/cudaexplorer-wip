"""Word lists for the assembler timing harness (asm_time.py), from the shipped gallery.

  asm_words.py ARCH OUT [--n N] [--seed S] [--gallery DIR]

Every distinct instruction text of ARCH in the gallery (sass-isa/viewer/gallery), each with
the word of its first occurrence, in gallery order. With --n, N of them drawn with
random.Random(S), kept in gallery order. OUT is a JSON list of [hexword, text], where hexword
is the word's 16 little-endian bytes in hex.
"""
import argparse
import hashlib
import json
import os
import random

import zstandard

GALLERY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "viewer", "gallery")


def unpack(gallery, name, sha):
    """One gallery file, all of its zstd frames, checked against meta.json's digest."""
    with open(os.path.join(gallery, name), "rb") as f:
        blob = f.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise SystemExit(f"{name} does not match the gallery's meta.json")
    return zstandard.ZstdDecompressor().stream_reader(blob, read_across_frames=True).read()


def gallery_words(gallery, arch):
    """(hexword, text) of every distinct text of ``arch``, first occurrence first."""
    files = json.load(open(os.path.join(gallery, "meta.json")))["files"]
    records = json.loads(unpack(gallery, "catalog.json.zst", files["catalog.json.zst"]))["records"]
    texts = unpack(gallery, "instructions.txt.zst", files["instructions.txt.zst"]).decode().split("\n")
    ids = [int(v) >> 4 for v in unpack(gallery, "positions.csv.zst", files["positions.csv.zst"]).split(b",")]
    words = unpack(gallery, "words.jsonl.zst", files["words.jsonl.zst"]).splitlines()
    seen, out, pos = set(), [], 0
    for (path, _name, n, _mapped, _cuda), line in zip(records, words, strict=True):
        if path.split("/")[1] == arch:
            codes = json.loads(line)[0]
            for i in range(n):
                text = texts[ids[pos + i]]
                if text not in seen:
                    seen.add(text)
                    out.append((bytes.fromhex(codes[32 * i:32 * i + 32])[::-1].hex(), text))
        pos += n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("arch")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=0, help="draw this many texts (default every one)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gallery", default=GALLERY)
    a = ap.parse_args()
    words = gallery_words(a.gallery, a.arch)
    if not words:
        raise SystemExit(f"the gallery holds no kernel of {a.arch}")
    if a.n:
        words = [words[i] for i in sorted(random.Random(a.seed).sample(range(len(words)), min(a.n, len(words))))]
    with open(a.out, "w") as f:
        json.dump([list(w) for w in words], f)
    print(f"{a.arch}: {len(words)} words -> {a.out}")


if __name__ == "__main__":
    main()
