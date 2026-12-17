#!/usr/bin/env python3
"""Instruction-space form search: every schema-legal form of an instruction,
including forms no compiler ever emitted, each carrying visible provenance.

docs/isa-forms.md explains it. This is the engine and CLI; the viewer serves it as
/api/isa_forms. `build` enumerates a form index from the shipped schema of one arch, `verify` asks
nvdisasm about every form in it, and `search` runs a regex over it with ripgrep.

Axes are every declared-value carrier (variant_walk.py). The router is the only legality
authority: the declared product is batch-routed and each IC is attributed to the vk the router
returns. A variant whose product exceeds --cap is skipped and ledgered in meta.json. Variants
sharing an identity signature form a dup_group whose identical texts merge into one row.

forms.tsv: vk, base, ic_hex, text, corpus_n, prov, oracle. prov is corpus (head-granular
corpus_attest counts), offcorpus (in a row file of words nvdisasm accepted, given with
--offcorpus) or unverified (a hypothesis, shown as one); oracle is '-' until `verify`, then
ok | illegal | mismatch, the latter two the defect class.

The index lives in $ISA_FORM_INDEX/<arch>/, by default $XDG_CACHE_HOME/cudaexplorer/isa-form-index
(~/.cache when XDG_CACHE_HOME is unset).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from rsi_core import identity, io as rio  # noqa: E402
from rsi_core.io import atomic_open, atomic_path  # noqa: E402

DEFAULT_CAP = 4_194_304  # Naive-product ceiling per variant; over is a ledgered skip.
BATCH = 8192  # ICs per routen/decv round-trip.

# Counts from different enumerator versions are not comparable; bump when what counts as a form
# changes. 1 = v1; 2 = router-attributed; 3 = INVALID* exclusion (sm_120a ~17.0M -> 5.25M).
ENUMERATOR_VERSION = 3


def index_root() -> str:
    """Where the per-arch form indexes live: $ISA_FORM_INDEX, else the user's cache folder."""
    configured = os.environ.get("ISA_FORM_INDEX")
    if configured:
        return configured
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "cudaexplorer", "isa-form-index")


def _schema_path(repo: str, arch: str) -> str:
    return os.path.join(repo, "schemas", arch, "schema.json")


def _axes_of(VW, v: dict) -> list[tuple[list[tuple[int, int]], list[int]]]:
    """Declared-value axes over all carriers."""
    out = []
    for g in VW.iter_modifier_groups(v):
        wins = VW.group_windows(g)
        if not wins:
            continue
        vals, _valid = VW.group_options(g)
        if len(vals) == 0:
            out.append((wins, [0, 1]))
            continue
        # Exclude reserved INVALID* spellings (they manufactured defect rows); keep ???N naming
        # gaps, which are real forms.
        names = g.get("values") or {}
        vals = [x for x in vals
                if not any(part.startswith("INVALID")
                           for part in str(names.get(str(x), "")).split("."))]
        if vals:
            out.append((wins, vals))
    for f in v.get("flags") or []:
        out.append(([(int(f["bit"]), 1)], [0, 1]))
    for o in v.get("operands") or []:
        for f in o.get("flags") or []:
            out.append(([(int(f["bit"]), 1)], [0, 1]))
        for sub in o.get("sub_operands") or []:
            for f in sub.get("flags") or []:
                out.append(([(int(f["bit"]), 1)], [0, 1]))
    return out


def _identity_signature(v: dict) -> str:
    """dup_group key: routing identity + operand shape."""
    sig = {
        "op": v.get("opcode_parts") or v.get("opcode"),
        "rw": v.get("route_when"),
        "rd": v.get("routing_disqualify"),
        "ops": [(o.get("kind"), tuple(map(tuple, o.get("bits") or [])))
                for o in v.get("operands") or []],
    }
    return hashlib.sha1(json.dumps(sig, sort_keys=True, default=list)
                        .encode()).hexdigest()[:12]


def _head_of(text: str, base_name: str) -> str:
    toks = text.strip().split()
    if not toks:
        return ""
    tok = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
    parts = tok.split(".")
    if parts and parts[0] == base_name:
        parts = parts[1:]
    return ".".join(parts)


def build(repo: str, arch: str, cap: int = DEFAULT_CAP, offcorpus: str | None = None) -> dict:
    """Enumerate every form of every variant of `arch`'s schema into forms.tsv and meta.json.
    `offcorpus` is an optional row file (rowcache_io's binary rows) of words nvdisasm accepted;
    a form found there is labelled offcorpus rather than unverified."""
    import variant_walk as VW
    import schema_decode as SD
    import rowcache_io

    t0 = time.time()
    spath = _schema_path(repo, arch)
    schema = json.load(open(spath))
    V = schema["variants"]
    attest_path = os.path.join(repo, "schemas", arch, "corpus_attest.json")
    head_combos = {}
    if os.path.exists(attest_path):
        head_combos = json.load(open(attest_path)).get("head_combos", {})
    off_ics: set[int] = set()
    if offcorpus:
        for ic, _t in rowcache_io.iter_binary_rows(offcorpus):
            off_ics.add(ic)

    sig_members: dict[str, list[str]] = {}
    for vk, v in V.items():
        sig_members.setdefault(_identity_signature(v), []).append(vk)
    dup_group = {vk: sig for sig, vks in sig_members.items() if len(vks) > 1
                 for vk in vks}

    outdir = os.path.join(index_root(), arch)
    os.makedirs(outdir, exist_ok=True)
    # a killed run's temp has a random name nobody reuses, so drop those older than 6 h
    rio.sweep_temps(outdir, older_than_s=6 * 3600)
    capped, zero_legal = [], []
    per_variant: dict[str, int] = {}
    per_base: dict[str, int] = {}
    n_forms = n_reattr = n_unrouted = 0
    # (dup_group, text) -> [vks]; the first writer owns the row.
    merged: dict[tuple[str, str], list[str]] = {}

    # forms.tsv is published whole: written, rewritten with merged rows, then renamed
    with atomic_path(os.path.join(outdir, "forms.tsv"), fsync=False,
                     allow_empty=True) as tsv_tmp:
        with open(tsv_tmp, "w") as out:
            for vk in sorted(V):
                v = V[vk]
                axes = _axes_of(VW, v)
                naive = 1
                for _, vals in axes:
                    naive *= len(vals)
                if naive > cap:
                    capped.append({"vk": vk, "naive": naive})
                    continue
                base = VW.base_ic(v)
                for wins, val in VW.variant_fixed_groups(v):
                    base = SD.write_windows(base, wins, val)
                ics = []
                for combo in (itertools.product(*[vals for _, vals in axes])
                              if axes else [()]):
                    ic = base
                    for (wins, _), val in zip(axes, combo):
                        ic = SD.write_windows(ic, wins, val)
                    ics.append(ic)
                mine = []
                for i in range(0, len(ics), BATCH):
                    chunk = ics[i:i + BATCH]
                    routed = SD.find_variant_keys(schema, chunk)
                    for ic, r in zip(chunk, routed):
                        if r == vk:
                            mine.append(ic)
                        elif r is None:
                            n_unrouted += 1
                        else:
                            n_reattr += 1
                if not mine:
                    zero_legal.append(vk)
                    per_variant[vk] = 0
                    continue
                hc = head_combos.get(vk, {})
                base_name = v.get("base_name") or ""
                kept = 0
                for i in range(0, len(mine), BATCH):
                    chunk = mine[i:i + BATCH]
                    texts = SD.decode_ics(v, chunk)
                    for ic, text in zip(chunk, texts):
                        text = text.strip().replace("\t", " ")
                        dg = dup_group.get(vk)
                        if dg is not None:
                            key = (dg, text)
                            if key in merged:
                                if vk not in merged[key]:
                                    merged[key].append(vk)
                                continue
                            merged[key] = [vk]
                        n = hc.get(_head_of(text, base_name), 0)
                        prov = ("corpus" if n else
                                "offcorpus" if ic in off_ics else "unverified")
                        out.write(f"{vk}\t{base_name}\t{ic:032x}\t{text}\t{n}"
                                  f"\t{prov}\t-\n")
                        kept += 1
                per_variant[vk] = kept
                per_base[base_name] = per_base.get(base_name, 0) + kept
                n_forms += kept

        # Rewrite merged rows with the full vk list.
        multi = {(dg, text): vks for (dg, text), vks in merged.items()
                 if len(vks) > 1}
        if multi:
            first_of = {k: vks[0] for k, vks in multi.items()}
            path_m = tsv_tmp + ".m"
            with open(tsv_tmp) as f, open(path_m, "w") as g:
                for line in f:
                    vk = line.split("\t", 1)[0]
                    text = line.split("\t")[3]
                    dg = dup_group.get(vk)
                    vks = multi.get((dg, text)) if dg else None
                    if vks and vk == first_of[(dg, text)]:
                        g.write("|".join(vks) + "\t" + line.split("\t", 1)[1])
                    else:
                        g.write(line)
            os.replace(path_m, tsv_tmp)

    meta = {
        "format": "isa-form-index-v2",
        "enumerator_version": ENUMERATOR_VERSION,
        "arch": arch,
        "schema_sha256": rio.sha256_file(spath),
        "attest_present": bool(head_combos),
        "offcorpus_rows": len(off_ics),
        "cap": cap,
        "variants": len(V),
        "enumerated": len(V) - len(capped),
        "capped": capped,
        "zero_legal": zero_legal,
        "dup_groups": {s: m for s, m in sig_members.items() if len(m) > 1},
        "forms": n_forms,
        "reattributed": n_reattr,
        "unrouted": n_unrouted,
        "per_variant": per_variant,
        "per_base": per_base,
        "oracle_pass": None,
        "built_unix": int(t0),
        "build_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def verify(repo: str, arch: str) -> dict:
    """Oracle pass over every indexed IC: ok, illegal (refused) or mismatch; defect rows stay,
    labelled. Needs nvdisasm (rsi_core.nvdisasm finds it)."""
    outdir = os.path.join(index_root(), arch)
    tsv = os.path.join(outdir, "forms.tsv")
    meta_p = os.path.join(outdir, "meta.json")
    meta = json.load(open(meta_p))
    t0 = time.time()
    from rsi_core import nvdisasm as nvd
    with open(tsv) as f:
        ics = sorted({int(line.split("\t")[2], 16) for line in f})
    gold = {ic: t for ic, t in zip(ics, nvd.words(ics, arch)) if t}
    norm = lambda s: re.sub(r";\s*$", "", (s or "").strip())
    counts = {"ok": 0, "illegal": 0, "mismatch": 0}
    with open(tsv) as f, atomic_open(tsv, text=True, fsync=False) as g2:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            ic = int(cols[2], 16)
            gtext = gold.get(ic)
            if gtext is None:
                cols[6] = "illegal"
            elif norm(gtext) == norm(cols[3]):
                cols[6] = "ok"
            else:
                cols[6] = "mismatch"
            counts[cols[6]] += 1
            g2.write("\t".join(cols) + "\n")
    meta["oracle_pass"] = {**counts, "seconds": round(time.time() - t0, 1),
                           "when_unix": int(t0)}
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=1)
    return meta["oracle_pass"]


def _load_meta(arch: str) -> dict | None:
    p = os.path.join(index_root(), arch, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _rg_pattern(q: str, any_order: bool, scope: str | None) -> str:
    """One PCRE2 pattern: optional vk/base scope plus lookaheads on the text column (3-tab skip, bounded by
    [^\\t]* so it never spills into other columns).
    """
    parts = ["^"]
    if scope:
        if "." in scope:
            parts.append(r"(?=(?:[^\t|]*\|)*" + re.escape(scope)
                         + r"(?:\|[^\t]*)?\t)")
        else:
            parts.append(r"(?=[^\t]*\t(?i:" + re.escape(scope) + r")\t)")
    parts.append(r"(?:[^\t]*\t){3}")
    toks = q.split() if any_order else [q]
    for t in toks:
        parts.append(r"(?=[^\t]*(?i:" + t + r"))")
    return "".join(parts)


def search(repo: str | None, arch: str, q: str, *, any_order: bool = False,
           scope: str | None = None, limit: int = 100,
           offset: int = 0) -> dict:
    """rg-backed regex search over the form index; fail closed."""
    if repo is None:
        repo = os.path.dirname(_HERE)
    meta = _load_meta(arch)
    if not meta:
        return {"ok": False, "error": f"no form index built for {arch} in {index_root()}",
                "remedy": f"uv run sass-isa/tools/isa_forms.py build --arch {arch} "
                          "(about a minute and 0.5 GB per arch; set ISA_FORM_INDEX to keep it elsewhere)"}
    live_sha = identity.digest(_schema_path(repo, arch))
    if live_sha != meta.get("schema_sha256"):
        return {"ok": False, "error":
                "form index is stale: schema bytes changed since the build "
                "(fail-closed, like every sidecar)",
                "remedy": f"uv run sass-isa/tools/isa_forms.py build --arch {arch}"}
    if meta.get("enumerator_version") != ENUMERATOR_VERSION:
        # counts from another enumerator are not comparable (ENUMERATOR_VERSION)
        return {"ok": False, "error":
                f"form index was built by enumerator v{meta.get('enumerator_version')}, "
                f"and this one is v{ENUMERATOR_VERSION}",
                "remedy": f"uv run sass-isa/tools/isa_forms.py build --arch {arch}"}
    try:
        re.compile(q)
    except re.error as e:
        return {"ok": False, "error": f"bad regex: {e}"}
    if shutil.which("rg") is None:
        return {"ok": False, "error": "the form search needs ripgrep (rg) on PATH",
                "remedy": "install ripgrep"}
    tsv = os.path.join(index_root(), arch, "forms.tsv")
    pat = _rg_pattern(q, any_order, scope)

    # Exact match count, ~1 s on a GB-scale index.
    cnt = subprocess.run(["rg", "-P", "-c", pat, tsv],
                         capture_output=True, text=True)
    if cnt.returncode not in (0, 1):  # 1 = no matches; >1 = error.
        return {"ok": False, "error": f"rg: {cnt.stderr.strip()[:200]}"}
    total_matches = int(cnt.stdout.strip() or 0)

    # Exact scoped population.
    if scope:
        spat = _rg_pattern(r".", False, scope)
        scnt = subprocess.run(["rg", "-P", "-c", spat, tsv],
                              capture_output=True, text=True)
        total_forms = int(scnt.stdout.strip() or 0)
    else:
        total_forms = meta["forms"]

    rows = []
    if total_matches > offset and limit > 0:
        proc = subprocess.Popen(["rg", "-P", "-N", "--no-heading", pat, tsv],
                                stdout=subprocess.PIPE, text=True)
        try:
            seen = 0
            for line in proc.stdout:
                seen += 1
                if seen <= offset:
                    continue
                vk, base_name, ic_hex, text, n, prov, oracle = \
                    line.rstrip("\n").split("\t")
                rows.append({"vk": vk, "base": base_name, "ic_hex": ic_hex,
                             "text": text, "corpus_n": int(n),
                             "prov": prov, "oracle": oracle})
                if len(rows) >= limit:
                    break
        finally:
            proc.terminate()
            proc.wait()
    return {
        "ok": True, "arch": arch, "q": q, "any_order": any_order,
        "scope": scope, "rows": rows,
        "total_matches": total_matches,
        "total_forms": total_forms,
        "index_forms": meta["forms"],
        "capped": meta["capped"],
        "zero_legal": meta["zero_legal"],
        "oracle_pass": meta.get("oracle_pass"),
        "granularity_note": ("corpus_n is per-(vk, head) witnessed count — "
                             "head granularity; operand-modifier combinations "
                             "are not jointly counted"),
        "schema_sha256": meta["schema_sha256"],
        # None = built before stamping.
        "enumerator_version": meta.get("enumerator_version"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the per-arch form index")
    b.add_argument("--arch", required=True)
    b.add_argument("--repo", default=os.path.dirname(_HERE))
    b.add_argument("--cap", type=int, default=DEFAULT_CAP)
    b.add_argument("--offcorpus", help="row file of words nvdisasm accepted (optional)")
    vr = sub.add_parser("verify", help="oracle pass: set the oracle column")
    vr.add_argument("--arch", required=True)
    vr.add_argument("--repo", default=os.path.dirname(_HERE))
    s = sub.add_parser("search", help="regex search over the form index")
    s.add_argument("--arch", required=True)
    s.add_argument("--repo", default=os.path.dirname(_HERE))
    s.add_argument("--q", required=True)
    s.add_argument("--any-order", action="store_true",
                   help="whitespace-split tokens ANDed (order-insensitive)")
    s.add_argument("--scope", help="mnemonic (F2FP) or full vk")
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--offset", type=int, default=0)
    s.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.cmd == "build":
        meta = build(args.repo, args.arch, cap=args.cap, offcorpus=args.offcorpus)
        print(f"BUILT {args.arch}: {meta['forms']:,} forms "
              f"[enumerator v{meta['enumerator_version']}] "
              f"({meta['enumerated']}/{meta['variants']} variants; "
              f"capped {len(meta['capped'])}, zero-legal {len(meta['zero_legal'])}, "
              f"reattributed {meta['reattributed']:,}, unrouted {meta['unrouted']:,}) "
              f"in {meta['build_seconds']}s")
        return 0
    if args.cmd == "verify":
        r = verify(args.repo, args.arch)
        print(f"VERIFIED {args.arch}: ok {r['ok']:,} / illegal {r['illegal']:,}"
              f" / mismatch {r['mismatch']:,} in {r['seconds']}s")
        return 0

    res = search(args.repo, args.arch, args.q, any_order=args.any_order,
                 scope=args.scope, limit=args.limit, offset=args.offset)
    if args.json:
        print(json.dumps(res, indent=1))
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        print(f"REFUSED: {res.get('error')}\nremedy: {res.get('remedy','')}",
              file=sys.stderr)
        return 1
    cap_note = (f"; {len(res['capped'])} variants CAPPED-not-searched"
                if res["capped"] else "")
    ev = res.get("enumerator_version")
    ev_note = f"enumerator v{ev}" if ev else "enumerator UNVERSIONED (pre-v3 build)"
    print(f"showing {len(res['rows'])} of {res['total_matches']:,} matches "
          f"(searched {res['total_forms']:,} forms exactly, {ev_note}{cap_note})")
    for r in res["rows"]:
        tag = (f"corpus {r['corpus_n']:,}" if r["prov"] == "corpus"
               else r["prov"])
        if r["oracle"] in ("illegal", "mismatch"):
            tag = f"DEFECT:{r['oracle']}"
        elif r["oracle"] == "ok" and r["prov"] == "unverified":
            tag = "oracle-verified"
        print(f"  [{tag:>22}] {r['vk']:44s} {r['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
