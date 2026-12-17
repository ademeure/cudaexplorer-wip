#!/usr/bin/env python3
"""Verify a running viewer serves REAL DATA for every architecture it lists.

A viewer that starts is not a viewer that works. `/api/archs` will list an
architecture whose schema loaded but whose corpus index or evidence
artifacts are absent, because every one of those degrades quietly by design
(`serve.py` reports `available:false` rather than erroring). This tool turns
"listed" into a per-architecture verdict backed by evidence.

Three checks do real work rather than reading a flag:
  * SCHEMA IDENTITY (`schema_identity`) -- the server must have loaded a schema
    that DECLARES this architecture, and the live object must match the file it
    names. Decoding alone does not establish this: architectures share most of
    the ISA, and 25/25 sampled sm_120a rows re-render exactly under the sm_100a
    schema.
  * DECODE AGAINST THE CORPUS -- real words come from that architecture's own
    row cache, are decoded through the live server, and each render is compared
    to the corpus's stored SASS.
  * A REAL CORPUS SEARCH scoped to the arch, which must return kernels and ONLY
    that arch's kernels, in the results and in the server's own `arch_tally`. A
    member serving another architecture's kernels is exactly the failure a
    capability boolean cannot show.

Comparison uses `rsi_core.sass_text.norm_sass`, the normalizer the assembler's
own read-back uses, so the two agree token for token. Two render-only differences are
excluded on purpose:
  * whitespace -- nvdisasm column-aligns each batch to the widest instruction in
    it, so padding is a function of BATCH COMPOSITION, not of the row;
    `norm_sass` collapses it.
  * the target immediate of a PC-relative instruction (`is_pc_relative`)
    -- the corpus stores it resolved at the instruction's real address while
    `/api/decode` takes 128 bits and no address, so the same bits legitimately
    render a different target. Counted and reported separately, never hidden.
    Everything else about a branch is still a defect.

There are no per-architecture branches here. An architecture is a parameter;
everything else is discovered from the server and from disk.

    python3 sass-isa/tools/verify_viewer_arches.py --url http://127.0.0.1:8765
    python3 sass-isa/tools/verify_viewer_arches.py --url ... --arches sm_100a,sm_90a \
        --samples 50 --json out.json

Run it on the viewer's own host: the schema check reads the schema file the
viewer names, and the decode check reads `<root>/<ARCH>/row_cache.bin` under
--corpus-build-dir (default $CORPUS_BUILD_DIR, else ~/corpus_build). An arch
with no row cache there is PARTIAL, because its decode cannot be checked.

Exit 0 when every requested arch is COMPLETE, 1 when any is partial, and 2 when
the viewer is unreachable, still warming, or lists no architectures. So it can
gate a deployment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_TOOLS = os.path.dirname(os.path.abspath(__file__))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import rowcache_io  # noqa: E402
from rsi_core.nvdisasm.worddecode import is_pc_relative  # noqa: E402
from rsi_core.sass_text import norm_sass  # noqa: E402
from sass_assemble_text import mask_pcrel_target  # noqa: E402


def _canonical_arch(raw) -> str:
    """serve.py's _canonical_arch, copied: this tool talks HTTP and must not import the server. Keep
    them in step."""
    a = str(raw or "").strip().lower()
    m = re.fullmatch(r"sm_?([0-9]+)([a-z]?)", a)
    return f"sm_{m.group(1)}{m.group(2)}" if m else a

# Axes required for COMPLETE; evidence sidecars are reported, not required.
REQUIRED = ("schema", "decode", "corpus_search")


def _post(url: str, path: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get(url: str, path: str, timeout: float) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _row_cache(arch: str, corpus_dir: Path) -> Path | None:
    """`sm_103a` -> `<root>/SM103a/row_cache.bin` (or `<root>/sm_103a/...`; a symlink, or a
    `row_cache.bin.zst` beside it, is fine), or None."""
    for name in ("SM" + arch.removeprefix("sm_"), arch):
        base = corpus_dir / name / "row_cache.bin"
        if rowcache_io.resolved_bin_path(base).is_file():
            return base
    return None


def schema_identity(url: str, arch: str, entry: dict, timeout: float) -> dict:
    """Prove the server loaded this arch's schema; decoding alone cannot (25/25 sm_120a rows decode
    exactly under sm_100a). /api/modifier_order names the resolved path, that file's `arch` must
    say A, and the live variant count and per_variant keys must match the file."""
    try:
        mo = _get(url, f"/api/modifier_order?arch={arch}", timeout)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "detail": f"modifier_order failed: {exc}"}
    if mo.get("ok") is False:
        return {"ok": False, "detail": f"modifier_order error: {mo.get('error')}"}
    served = mo.get("schema_path") or ""
    if not served or not os.path.isfile(served):
        return {"ok": False, "detail": f"served schema path unreadable: {served!r}"}
    try:
        with open(served) as f:
            schema = json.load(f)
    except (OSError, ValueError) as exc:
        return {"ok": False, "detail": f"served schema unparseable: {exc}"}

    # Accept either spelling of the same arch, as serve.py does: gen1-seed stamps `SM103a`, and this
    # tool checks candidates before stamp_schema_meta canonicalises them. A different arch is still
    # refused.
    raw = str(schema.get("arch") or "").strip()
    declared = _canonical_arch(raw)
    if declared != arch:
        return {"ok": False,
                "detail": f"served schema {served} declares arch {raw!r} "
                          f"(canonically {declared!r}), not {arch}"}
    variants = schema.get("variants") or {}
    live = (entry.get("counts") or {}).get("variants")
    if live is not None and live != len(variants):
        return {"ok": False,
                "detail": f"live schema has {live} variants, {served} has {len(variants)}"}
    # By key inclusion, not equality: sibling contexts inject per-variant modifier_order. Every list
    # counts, `[]` included: sealed variants are what a truthiness-based injector would overwrite.
    on_disk_order = {vk for vk, v in variants.items()
                     if isinstance(v.get("modifier_order"), list)}
    live_order = set(mo.get("per_variant") or {})
    stray = live_order - set(variants)
    if stray:
        return {"ok": False,
                "detail": f"live schema carries {len(stray)} variant keys absent from "
                          f"{served} (e.g. {sorted(stray)[0]}) — different bytes loaded"}
    if not on_disk_order <= live_order:
        return {"ok": False,
                "detail": f"live schema is missing {len(on_disk_order - live_order)} "
                          f"per-variant modifier orders present in {served}"}
    return {"ok": True,
            "detail": f"{len(variants)} variants, schema declares {arch}",
            "schema_path": served}


def _sample_rows(cache: Path, want: int, stride: int) -> list[tuple[int, str]]:
    """Real (ic, sass) pairs spread through the cache, not one opcode family."""
    out: list[tuple[int, str]] = []
    for i, (ic, sass) in enumerate(rowcache_io.iter_binary_rows(cache)):
        if i % stride:
            continue
        out.append((ic, sass.decode("utf-8", "replace")))
        if len(out) >= want:
            break
    return out


def decode_arch(url: str, arch: str, cache: Path, samples: int, stride: int,
                timeout: float) -> dict:
    """Re-render real corpus rows through the live server; counts, never a percentage."""
    out = {"ok": 0, "pcrel": 0, "bad": 0, "err": 0, "first_bad": ""}
    def note(msg: str) -> None:
        if not out["first_bad"]:
            out["first_bad"] = msg

    for ic, gold in _sample_rows(cache, samples, stride):
        try:
            got = _post(url, "/api/decode",
                        {"hex": f"{ic:032x}", "arch": arch}, timeout)
        except Exception as exc:  # noqa: BLE001
            out["err"] += 1
            note(f"ic {ic:032x}: request failed: {exc}")
            continue
        if not got.get("ok"):
            out["err"] += 1
            note(f"ic {ic:032x}: {got.get('error')}")
            continue
        want, have = norm_sass(gold), norm_sass(got.get("sass") or "")
        if not got.get("matched"):
            # The schema routed nothing to a real instruction: a decode hole, not a transport
            # failure.
            out["bad"] += 1
            note(f"ic {ic:032x}: no variant matched ({want!r})")
        elif have == want:
            out["ok"] += 1
        elif (is_pc_relative(want) or is_pc_relative(have)) and \
                mask_pcrel_target(have) == mask_pcrel_target(want):
            out["pcrel"] += 1
        else:
            out["bad"] += 1
            note(f"ic {ic:032x}: corpus {want!r} != viewer {have!r}")
    return out


def search_arch(url: str, arch: str, pattern: str, timeout: float) -> dict:
    """A real arch-scoped corpus search: the member must load and return kernels, and every kernel
    and every arch in the server's tally must be this arch."""
    q = urllib.parse.urlencode(
        {"q": pattern, "arch": arch, "limit": 5, "examples": 1})
    try:
        r = _get(url, f"/api/search?{q}", timeout)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "detail": f"search failed: {exc}"}
    if not r.get("ok"):
        return {"ok": False, "detail": f"search error: {r.get('error')}"}
    results = r.get("results") or []
    tally = r.get("arch_tally") or {}
    foreign = sorted({x.get("arch") for x in results} - {arch}
                     | (set(tally) - {arch}))
    kernels = int(r.get("total_kernels") or 0)
    if foreign:
        return {"ok": False,
                "detail": f"corpus member served {', '.join(foreign)} under {arch}"}
    if not results or not kernels:
        return {"ok": False, "detail": f"no corpus kernel matches /{pattern}/"}
    return {"ok": True,
            "detail": f"{kernels:,} corpus kernels match /{pattern}/"}


def check_arch(url: str, arch: str, entry: dict, corpus_dir: Path,
               samples: int, stride: int, timeout: float,
               search_pattern: str) -> dict:
    caps = entry.get("capabilities") or {}
    counts = entry.get("counts") or {}
    res: dict = {
        "arch": arch,
        "schema": False,
        "schema_bytes": entry.get("bytes"),
        "variants": counts.get("variants"),
        "kernels": counts.get("kernels"),
        "corpus_search": False,
        "suppressed": entry.get("suppressed") or {},
        "attestation": bool(caps.get("attestation")),
        "coverage": bool(caps.get("coverage")),
        "proof": bool(caps.get("proof")),
        "witnesses": bool(caps.get("witnesses")),
        "decode": False,
        "decode_detail": "",
    }

    if caps.get("schema") and entry.get("bytes"):
        i = schema_identity(url, arch, entry, timeout)
        res["schema"] = i["ok"]
        res["schema_detail"] = i["detail"]
        res["schema_path"] = i.get("schema_path")
    else:
        res["schema_detail"] = "no schema registered for this arch"

    if caps.get("corpus_search"):
        s = search_arch(url, arch, search_pattern, timeout)
        res["corpus_search"] = s["ok"]
        res["search_detail"] = s["detail"]
    else:
        res["search_detail"] = "no corpus index member owns this arch"

    cache = _row_cache(arch, corpus_dir)
    if cache is None:
        res["decode_detail"] = "no row cache on disk; decode unverifiable"
        res["missing"] = [k for k in REQUIRED if not res.get(k)]
        res["verdict"] = "PARTIAL"
        return res

    res["row_cache"] = os.path.realpath(rowcache_io.resolved_bin_path(cache))
    try:
        d = decode_arch(url, arch, cache, samples, stride, timeout)
    except Exception as exc:  # noqa: BLE001
        res["decode_detail"] = f"row cache unreadable: {exc}"
        res["missing"] = [k for k in REQUIRED if not res.get(k)]
        res["verdict"] = "PARTIAL"
        return res

    res.update({f"decode_{k}": v for k, v in d.items() if k != "first_bad"})
    total = d["ok"] + d["pcrel"] + d["bad"] + d["err"]
    res["decode_total"] = total
    res["decode"] = total > 0 and not d["bad"] and not d["err"]
    detail = f"{d['ok'] + d['pcrel']}/{total} corpus rows re-rendered"
    if d["pcrel"]:
        detail += f" ({d['pcrel']} pc-relative target-only)"
    if d["bad"] or d["err"]:
        detail += f"; {d['bad']} wrong, {d['err']} failed; first: {d['first_bad']}"
    res["decode_detail"] = detail if total else "no rows sampled"

    res["missing"] = [k for k in REQUIRED if not res.get(k)]
    res["verdict"] = "COMPLETE" if not res["missing"] else "PARTIAL"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--arches", default="",
                    help="comma-separated; default = every arch the server lists")
    ap.add_argument("--samples", type=int, default=25,
                    help="real corpus rows decoded per arch (default 25)")
    ap.add_argument("--stride", type=int, default=9973,
                    help="rows skipped between samples, a prime so the sample "
                         "spreads instead of hugging one opcode family")
    ap.add_argument("--corpus-build-dir", default=None,
                    help="the per-arch corpus tree holding <ARCH>/row_cache.bin (default "
                         "$CORPUS_BUILD_DIR, else ~/corpus_build)")
    ap.add_argument("--search-pattern", default="EXIT",
                    help="regex the corpus search must match per arch; the "
                         "default is in every kernel on every arch")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--json", default="", help="also write the full result here")
    args = ap.parse_args()

    corpus_root = args.corpus_build_dir or os.environ.get(
        "CORPUS_BUILD_DIR", str(Path.home() / "corpus_build"))

    try:
        archs = _get(args.url, "/api/archs", args.timeout)
    except (urllib.error.URLError, OSError) as exc:
        print(f"cannot reach viewer at {args.url}: {exc}", file=sys.stderr)
        return 2
    if archs.get("corpus_warming"):
        print("viewer is still warming its corpus index, so capabilities would "
              "under-report — wait for the warm to finish and re-run",
              file=sys.stderr)
        return 2
    listed = {a["arch"]: a for a in archs.get("archs", []) if a.get("arch")}
    wanted = [a.strip() for a in args.arches.split(",") if a.strip()] or sorted(listed)
    if not wanted:
        # "0 of 0 complete" is not a pass.
        print(f"{args.url} lists no architectures at all", file=sys.stderr)
        return 2

    rows = []
    for arch in wanted:
        entry = listed.get(arch)
        if entry is None:
            rows.append({"arch": arch, "verdict": "ABSENT",
                         "missing": list(REQUIRED),
                         "decode_detail": "not listed by /api/archs"})
            continue
        rows.append(check_arch(args.url, arch, entry, Path(corpus_root),
                               args.samples, args.stride, args.timeout,
                               args.search_pattern))

    head = (f"{'arch':<9} {'verdict':<9} {'schema':>11}  cor dec  "
            f"att cov prf wit  detail")
    print(head)
    print("-" * len(head))
    for r in rows:
        def m(key: str) -> str:
            return "yes" if r.get(key) else " - "
        size = f"{r.get('schema_bytes') or 0:,}" if r.get("schema") else "-"
        print(f"{r['arch']:<9} {r['verdict']:<9} {size:>11}  "
              f"{m('corpus_search')} {m('decode')}  "
              f"{m('attestation')} {m('coverage')} {m('proof')} {m('witnesses')}  "
              f"{r.get('decode_detail', '')}"
              + (f"; {r['search_detail']}" if r.get("search_detail") else ""))

    complete = [r["arch"] for r in rows if r["verdict"] == "COMPLETE"]
    partial = [r for r in rows if r["verdict"] != "COMPLETE"]
    print()
    print(f"COMPLETE ({len(complete)}/{len(rows)}): {', '.join(complete) or 'none'}")
    for r in partial:
        print(f"  {r['arch']}: missing {','.join(r['missing'])}")
        for key in ("schema_detail", "search_detail", "decode_detail"):
            if r.get(key):
                print(f"    {key.split('_')[0]}: {r[key]}")
    for r in rows:
        for name, why in (r.get("suppressed") or {}).items():
            print(f"  note {r['arch']}: {name} suppressed — {why}")
    print("\nattestation/coverage/proof/witnesses are REPORTED, not required: "
          "they are provenance about the corpus, not the ability to serve it.")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"url": args.url, "required": list(REQUIRED),
             "samples": args.samples, "stride": args.stride,
             "archs": rows}, indent=2))
        print(f"wrote {args.json}")

    return 0 if not partial else 1


if __name__ == "__main__":
    raise SystemExit(main())
