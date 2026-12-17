#!/usr/bin/env python3
"""Bind oracle evidence earned on older schemas to the schemas this repository ships.

The cross-architecture verdicts (xarch_verdicts.json), their adjudication (xarch_adjudication.json)
and the per-arch proof (proof.json) were earned against schemas that carried mining provenance. The
shipped schemas dropped that provenance and improved a few operand forms. A verdict is still true of
a shipped schema when everything it depends on is unchanged, so this tool checks that, variant by
variant, and rebinds only what passes:

- A schema is compared after removing PROVENANCE_KEYS at every depth, `_meta`, and
  `control_legality.source` and `_merged_variants.*.reason`. Nothing else is ignored.
- A mnemonic's verdicts depend on the variants with that base name on every shipped arch (the probe
  words were minted from them, and "absent" means no variant has the name). The mnemonic is kept only
  when that variant set and each variant are equal in both schemas on every arch; otherwise all its
  verdict cells and adjudication rows are dropped.
- A proof covers the whole schema, so it is kept only when the whole schema is equal and the proof's
  assembler is the one the arch's MANIFEST.json names.
- Architectures this repository does not ship are removed: their cells, the probes they sourced
  (a cell's status is then recomputed from its remaining probes with the generator's own rule), and
  adjudication rows that need them.

Each output records under `_meta.rebound` which schemas were compared, what was ignored and what was
dropped. Run it once with the older schemas at hand:

  uv run sass-isa/tools/rebind_xarch_evidence.py --old-schemas DIR --verdicts FILE \
      --adjudication FILE [--proof-dir DIR] --out sass-isa/schemas
where DIR holds <arch>.json (or <arch>/schema.json) for each older schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"

PROVENANCE_KEYS = frozenset({
    "_gen1_provenance", "_gen1_rkey_from_render", "_gen1_rkey_guessed", "_layer_provenance",
    "_factored_from", "_route_split", "_certified", "_joint_axis_ledger", "_frontier_abstentions",
})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in PROVENANCE_KEYS}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value


def semantic_top(schema: dict) -> dict:
    """Everything outside `variants` a decode depends on."""
    top = {k: strip(v) for k, v in schema.items()
           if k not in ("variants", "_meta", "_modifier_order") and k not in PROVENANCE_KEYS}
    if isinstance(top.get("control_legality"), dict):
        top["control_legality"] = {k: v for k, v in top["control_legality"].items() if k != "source"}
    if isinstance(top.get("_merged_variants"), dict):
        top["_merged_variants"] = {k: {f: x for f, x in v.items() if f != "reason"}
                                   for k, v in top["_merged_variants"].items()}
    return top


def by_mnemonic(schema: dict) -> dict:
    """{mnemonic: its variants and its modifier order}, the per-mnemonic part of a schema."""
    out = {}
    for key, v in schema["variants"].items():
        out.setdefault(v.get("base_name"), {})[key] = strip(v)
    for m, order in (schema.get("_modifier_order") or {}).items():
        out.setdefault(m, {})["_modifier_order"] = order
    return out


def compare(old: dict, new: dict) -> tuple[set, bool]:
    """(mnemonics that differ, whether anything outside the variants differs)."""
    a, b = by_mnemonic(old), by_mnemonic(new)
    changed = {m for m in set(a) | set(b) if a.get(m) != b.get(m)}
    return changed, semantic_top(old) != semantic_top(new)


def recompute_status(name: str, probes: list) -> dict:
    """reconcile_cross_arch.py's cell rule over the remaining probes."""
    same = sum(p["target_mnemonic"] == name for p in probes)
    refused = sum(not p["target_mnemonic"] for p in probes)
    other = {}
    for p in probes:
        if p["target_mnemonic"] and p["target_mnemonic"] != name:
            other[p["target_mnemonic"]] = other.get(p["target_mnemonic"], 0) + 1
    if not probes:
        status = "unprobed"
    elif same:
        status = "oracle_decodes_unmodeled"
    elif refused == len(probes):
        status = "oracle_refuses"
    elif not refused and len(other) == 1:
        status = "decodes_as:" + next(iter(other))
    else:
        status = "oracle_confirmed_not_present"
    return {"status": status, "counts": {"probed": len(probes), "same_mnemonic": same, "oracle_refuses": refused,
                                         "decodes_as": dict(sorted(other.items()))}}


def rebind_verdicts(data: dict, arches: list, changed: dict, old_sha: dict, new_sha: dict, record: dict) -> dict:
    earned = data["_meta"].get("schema_sha256") or {}
    if any(earned.get(a) != old_sha[a] for a in arches):
        raise SystemExit("the verdicts were not earned on the --old-schemas given: "
                         + ", ".join(a for a in arches if earned.get(a) != old_sha[a]))
    dropped = sorted({m for a in arches for m in changed[a]} & set(data["mnemonics"]))
    mnemonics, recomputed = {}, 0
    for name, cells in data["mnemonics"].items():
        if name in dropped:
            continue
        if not any(c.get("status") == "present" for a, c in cells.items() if a in arches):
            continue  # Only an arch this repository does not ship has it.
        row = {}
        for arch in arches:
            cell = dict(cells[arch])
            if "probes" in cell:
                probes = [p for p in cell["probes"] if p["source_arch"] in arches]
                if len(probes) != len(cell["probes"]):
                    redo = recompute_status(name, probes)
                    recomputed += redo["status"] != cell["status"]
                    cell.update(redo)
                cell["probes"] = probes
                cell["source_arches"] = [a for a in cell["source_arches"] if a in arches]
            row[arch] = cell
        mnemonics[name] = row
    meta = dict(data["_meta"], arches=arches, schema_sha256={a: new_sha[a] for a in arches},
                rebound={**record, "earned_on_schema_sha256": {a: old_sha[a] for a in arches},
                         "dropped_mnemonics": dropped, "kept_mnemonics": len(mnemonics),
                         "cells_whose_status_changed_when_unshipped_probes_were_removed": recomputed})
    return {"_meta": meta, "mnemonics": mnemonics}


def _mnemonic(text) -> str:
    """The mnemonic a SASS line starts with, guard predicate and "printed:" prefix removed."""
    body = re.sub(r"^(?:printed|rejected): |^@!?U?P\w+\s+", "", str(text or "").strip())
    return re.sub(r"^@!?U?P\w+\s+", "", body).split(" ")[0].split(".")[0]


def redecode(rows: list) -> tuple[list, int]:
    """The rows whose word the shipped schema of the missing arch still decodes as the row says
    (schema_on_missing), with the shipped decoder, and how many were dropped. This covers what the
    decode depends on beyond one mnemonic: routing among all variants, control legality, modifier
    order."""
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
    import schema_decode as SD
    from rsi_core.sass_text import squash_ws
    norm = lambda t: squash_ws(str(t or "").strip().rstrip(";").strip())
    schemas, kept = {}, []
    for r in rows:
        if r.get("word"):
            arch = r["missing"]
            schema = schemas.setdefault(arch, json.loads((SCHEMAS / arch / "schema.json").read_text()))
            SD.load_modifier_order_from_schema(schema)
            ic = int(r["word"], 16)
            vk = SD.find_variant_key(schema, ic)
            got = "(no route)" if vk is None else SD.decode_ic(schema["variants"][vk], ic)
            if norm(got) != norm(r.get("schema_on_missing")):
                continue
        kept.append(r)
    return kept, len(rows) - len(kept)


def rebind_adjudication(data: dict, arches: list, changed: dict, old_sha: dict, new_sha: dict, record: dict) -> dict:
    shipped, rows, dropped = set(arches), [], 0
    every_changed = {m for a in arches for m in changed[a]}
    for r in data["rows"]:
        have = [a for a in r["have"] if a in shipped]
        source = (r.get("word_source") or "").split(":")[0].split()[-1:]
        # The row also depends on the mnemonic the missing arch's schema decodes the word as.
        decoded = {_mnemonic(r.get("schema_on_missing")), _mnemonic(r.get("routes_to"))}
        if r["missing"] not in shipped or not have or r["opcode"] in every_changed \
                or decoded & every_changed or (source and source[0] not in shipped):
            dropped += 1
            continue
        need = set(have) | {r["missing"]}
        if any(r["schema_sha256"].get(a) != old_sha[a] for a in need):
            dropped += 1  # Earned on yet another schema.
            continue
        rows.append(dict(r, have=have, schema_sha256={a: new_sha[a] for a in sorted(need)}))
    rows, undecoded = redecode(rows)
    dropped += undecoded
    kept = sorted(a for a in data["_meta"].get("schema_sha256", {}) if a in shipped)
    meta = dict(data["_meta"], schema_sha256={a: new_sha[a] for a in kept},
                rebound={**record, "earned_on_schema_sha256": {a: old_sha[a] for a in kept},
                         "dropped_rows": dropped, "kept_rows": len(rows),
                         "redecoded": "each kept row's word decodes on its missing arch's shipped schema as "
                                      "schema_on_missing says; rows that did not were dropped "
                                      f"({undecoded})"})
    meta["last_run"] = dict(meta.get("last_run") or {}, arches=[a for a in (meta.get("last_run") or {}).get("arches", [])
                                                               if a in shipped])
    return {"_meta": meta, "rows": rows}


def cut_proof(proof: dict, arch: str, new_sha: str, old_sha: str, record: dict) -> dict:
    """The claim and its counts, without the private receipts and paths it was earned with."""
    ev = proof["evidence"]
    return {
        "format": proof["format"], "arch": arch, "status": proof["status"], "label": proof["label"],
        "scope": proof["scope"], "audit": proof["audit"], "roundtrip": proof["roundtrip"],
        "residual_clusters": proof.get("residual_clusters", []), "schema_available": True,
        "schema_sha256": new_sha,
        "evidence": {"assembler_binary_sha256": ev["assembler_binary_sha256"],
                     "cache_sha256": ev["cache_sha256"], "generated_utc": ev["generated_utc"],
                     "producer": "sass-isa/tools/viewer_proof_earn.py"},
        "rebound": {**record, "earned_on_schema_sha256": old_sha},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--old-schemas", type=Path, required=True)
    p.add_argument("--verdicts", type=Path, required=True)
    p.add_argument("--adjudication", type=Path, required=True)
    p.add_argument("--proof-dir", type=Path, help="holds proof_<arch>.json earned on the older schemas")
    p.add_argument("--out", type=Path, default=SCHEMAS)
    args = p.parse_args()

    arches = sorted(d.name for d in SCHEMAS.iterdir() if (d / "schema.json").is_file())
    changed, top_changed, old_sha, new_sha = {}, {}, {}, {}
    for arch in arches:
        old_path = args.old_schemas / f"{arch}.json"
        old_path = old_path if old_path.is_file() else args.old_schemas / arch / "schema.json"
        new_path = SCHEMAS / arch / "schema.json"
        old_sha[arch], new_sha[arch] = sha256(old_path), sha256(new_path)
        changed[arch], top_changed[arch] = compare(json.loads(old_path.read_text()), json.loads(new_path.read_text()))
        print(f"{arch}: {len(changed[arch])} mnemonics differ, outside variants "
              f"{'differs' if top_changed[arch] else 'equal'}: {sorted(changed[arch])}")

    record = {"by": "sass-isa/tools/rebind_xarch_evidence.py",
              "rule": "kept where every variant of the mnemonic, on every shipped arch, is equal in the schema the "
                      "evidence was earned on and the shipped schema, ignoring only the provenance keys listed",
              "ignored_keys": sorted(PROVENANCE_KEYS | {"_meta", "control_legality.source",
                                                        "_merged_variants.*.reason"}),
              "changed_mnemonics": {a: sorted(changed[a]) for a in arches},
              # Routing and control legality are whole-schema: adjudication rows are re-decoded instead,
              # and the verdicts' presence and probe words depend on neither.
              "changed_outside_variants": sorted(a for a in arches if top_changed[a])}
    verdicts = rebind_verdicts(json.loads(args.verdicts.read_text()), arches, changed, old_sha, new_sha, record)
    adjudication = rebind_adjudication(json.loads(args.adjudication.read_text()), arches, changed, old_sha, new_sha,
                                       record)
    for name, data in (("xarch_verdicts.json", verdicts), ("xarch_adjudication.json", adjudication)):
        (args.out / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"verdicts: kept {verdicts['_meta']['rebound']['kept_mnemonics']}, dropped "
          f"{len(verdicts['_meta']['rebound']['dropped_mnemonics'])}; adjudication: kept "
          f"{adjudication['_meta']['rebound']['kept_rows']}, dropped {adjudication['_meta']['rebound']['dropped_rows']}")

    for arch in arches if args.proof_dir else ():
        path = args.proof_dir / f"proof_{arch}.json"
        if not path.is_file():
            continue
        proof = json.loads(path.read_text())
        manifest = json.loads((SCHEMAS / arch / "MANIFEST.json").read_text())
        why = ("the schema differs in " + ", ".join(sorted(changed[arch])[:6]) if changed[arch] or top_changed[arch]
               else "it was earned on another schema" if proof.get("schema_sha256") != old_sha[arch]
               else "its assembler is not the shipped one"
               if proof["evidence"].get("assembler_binary_sha256") != manifest.get("assembler_sha256") else None)
        if why:
            print(f"{arch}: proof not kept because {why}")
            continue
        (args.out / arch / "proof.json").write_text(
            json.dumps(cut_proof(proof, arch, new_sha[arch], old_sha[arch], record | {"changed_mnemonics": []}),
                       indent=1, sort_keys=True) + "\n")
        print(f"{arch}: proof kept")


if __name__ == "__main__":
    main()
