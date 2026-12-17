# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.3", "zstandard==0.25.0"]
# ///
"""Search the bundled SASS examples offline. No GPU, toolkit or server is needed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

from viewer.server import corpus, config, search


ROOT = Path(__file__).resolve().parent


def open_examples(root):
    """Use only this checkout, even when the user runs a separate viewer."""
    cfg = config.load(("--corpus", "explicit"), environ={
        "CORPUS_INDEX": str(root / "viewer" / "gallery"),
        "SASS_SCHED_DATA": str(root.parent / "scheduler"),
        "VIEWER_SEARCH_CACHE_TTL": "0",
    }).replace(src_corpus_indexes=())
    app = SimpleNamespace(cfg=cfg, repo_dir=str(root), search=search.State(cfg, classify_pairs=False))
    app.corpus = corpus.State(app)
    return app


def show_kernel(doc):
    print(f"#{doc['id']}  {doc['arch']}  {doc['function']}  {doc['n_sass']:,} instructions")
    for path, lines in doc.get("srctext", {}).items():
        print(f"\nCUDA  {path}")
        for n, line in lines.items():
            print(f"{n:5}  {line}")
    print("\nPTX")
    for n, line in enumerate(doc["ptx"].splitlines(), 1):
        print(f"{n:5}  {line}")
    print("\nSASS    CUDA   PTX  Instruction word                    Disassembly")
    for (address, text), word in zip(doc["sass"], doc["ic"], strict=True):
        loc = doc.get("srcmap", {}).get(address)
        line = doc.get("linemap", {}).get(address, "-")
        print(f"0x{address:04x} {loc[1] if loc else '-':>5} {line:>5}  {word}  {text}")


def show_matches(page):
    def count(n):
        return f"{n:,} match" + ("" if n == 1 else "es")

    kernels, start, end = page["total_kernels"], page["offset"], page["offset"] + len(page["results"])
    shown = f" (showing {start + 1:,}-{end:,})" if page["results"] and (start or end < kernels) else ""
    print(f"{kernels:,} kernel{'' if kernels == 1 else 's'}, {count(page['total_matches'])}{shown}")
    for hit in page["results"]:
        print(f"#{hit['id']}  {hit['arch']}  {hit['function']}  {count(hit['matches'])}")
        for addr, text, word in hit.get("examples", ()):
            print(f"  0x{addr:04x}  {word}  {text}")
        for a, first, b, second, wa, wb, _ in hit.get("pairs", ()):
            print(f"  0x{a:04x}  {wa}  {first}\n  0x{b:04x}  {wb}  {second}")
    if page["results"] and end < kernels:
        print(f"More: add --offset {end}")
    elif not page["results"]:
        print(f"--offset {start} is past the last kernel." if start else "Try a shorter pattern or remove a filter.")


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Try FFMA --arch sm_89 --family demos --show")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("pattern", nargs="?", help="instruction text or regular expression")
    mode.add_argument("--stats", action="store_true", help="count entries by architecture")
    mode.add_argument("--kernel", type=int, metavar="ID", help="open an entry by its ID in this release")
    parser.add_argument("--arch", help="restrict the search to one architecture, e.g. sm_89")
    parser.add_argument("--family", choices=("demos", "ptx", "registry"), help="filter within an architecture")
    parser.add_argument("-i", "--ignore-case", action="store_true")
    parser.add_argument("--then", metavar="PATTERN", help="require a match on the very next instruction")
    parser.add_argument("--stall-min", type=int, metavar="N", help="minimum encoded stall on the first of a pair")
    parser.add_argument("--limit", type=int, metavar="N", help="maximum kernels to display (default 5)")
    parser.add_argument("--offset", type=int, metavar="N", help="skip the first N kernels, to page through results")
    parser.add_argument("--show", action="store_true", help="show the first hit with PTX, SASS and any CUDA")
    parser.add_argument("--json", action="store_true", help="print the ISA Viewer response as JSON")
    args = parser.parse_args(argv)
    if args.pattern is None and (args.arch or args.family or args.ignore_case or args.then is not None
                                 or args.stall_min is not None or args.limit is not None or args.offset is not None
                                 or args.show):
        parser.error("search filters and --show need a pattern")
    if args.family and not args.arch:
        parser.error("--family requires --arch, for example --arch sm_89")
    if args.limit is not None and not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100")
    if args.offset is not None and not 0 <= args.offset <= 1_000_000:
        parser.error("--offset must be between 0 and 1000000")
    if args.stall_min is not None and (not args.then or not 0 <= args.stall_min <= 15):
        parser.error("--stall-min needs --then and a value between 0 and 15")
    if (args.then is not None and not args.then.strip()) or (args.pattern is not None and not args.pattern.strip()):
        parser.error("provide a nonempty pattern")

    app = open_examples(root)
    index = app.corpus.index
    if not getattr(index, "gallery", False) or not index.ok:
        parser.error("Restore the files in sass-isa/viewer/gallery from the same revision.")
    if args.arch and args.arch not in index.meta["arch_kernels"]:
        from rsi_core.distribution import advanced_refusal
        parser.error(advanced_refusal(args.arch) or "choose one of " + ", ".join(index.meta["arch_kernels"]))

    def checked(response):
        if not response.get("ok"):
            parser.error(response["error"])
        return response

    if args.stats:
        data = checked(search.api_corpus_meta(app))
    else:
        kid = args.kernel
        if args.pattern:
            params = dict(q=args.pattern, arch=args.arch, dir=args.family, nocase=int(args.ignore_case),
                          q2=args.then, stall_a_min=args.stall_min, examples=1, limit=1 if args.show else args.limit or 5,
                          offset=args.offset)
            data = checked(search.api_search(app, urlencode({k: v for k, v in params.items() if v is not None})))
            if args.show and data["results"]:
                kid = data["results"][0]["id"]
        if kid is not None:
            data = checked(search.api_kernel(app, urlencode({"id": kid})))

    if args.json:
        print(json.dumps(data))
    elif args.stats:
        meta = data["meta"]
        print(f"{meta['kernels']:,} kernels, {meta['instructions']:,} instructions")
        for arch, count in sorted(meta["arch_kernels"].items(), key=lambda p: int(p[0][3:].rstrip("a"))):
            print(f"  {arch:9} {count:,}")
    elif "sass" in data:
        show_kernel(data)
    else:
        show_matches(data)


if __name__ == "__main__":
    main()
