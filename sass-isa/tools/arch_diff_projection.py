#!/usr/bin/env python3
"""The ISA SM Versions page's slice of a schema.

viewer/arch_diff.html needs, per variant, only its ISA identity and its modifier
vocabulary; it never decodes. Fetching every arch's FULL schema costs 30-65 MB
each, about 330 MB per page load across the fleet, and then walking every entry
of every modifier value table in `deriveArch` costs 22 s of JS per arch.

`arch_diff_projection(schema)` keeps exactly what `deriveArch` and
`archAttestLookup` read:

  top level     arch, _meta.arch, _meta.schema_sha256
  per variant   base_name, source_key, constant_modifiers, opcode.value,
                opcode_parts[start,len,value,role], flags[name,bit],
                modifier_groups[].values

with each value table reduced to ONE representative key per distinct value
string, the lowest numeric key carrying it. The page's vocabulary, combinations,
reserved buckets, opcode ids and forms are a pure function of the value STRINGS,
so the derived view is identical; only which representative key a token witness
is first tried with changes. Pinned by tests/js_arch_diff_projection.mjs, which
runs the REAL page function over a full schema and over this projection and
compares.

serve.py serves it at GET /schemas/<arch>/schema.diff.json, built lazily from THE
schema it decodes with, bound to that file's identity, gzipped and memoised. No
second artifact to keep in step.

CLI: python tools/arch_diff_projection.py <schema.json | -> [> out.json]
"""
from __future__ import annotations

import json
import sys

_VARIANT_KEYS = ("base_name", "source_key", "constant_modifiers")
_OPCODE_PART_KEYS = ("start", "len", "value", "role")
_FLAG_KEYS = ("name", "bit")


def value_table(values) -> dict:
    """One representative key per distinct value string: the lowest numeric
    key that carries it (value-table keys are decimal strings), in key order.
    Empty/non-string values are dropped (deriveArch skips them too)."""
    if not isinstance(values, dict):
        return {}
    rep: dict = {}
    for key, val in values.items():
        if not isinstance(val, str) or not val:
            continue
        try:
            num = int(key)
        except (TypeError, ValueError):
            continue
        if val not in rep or num < rep[val][0]:
            rep[val] = (num, key)
    return {key: val for val, (_, key) in
            sorted(rep.items(), key=lambda kv: kv[1][0])}


def arch_diff_projection(schema: dict) -> dict:
    meta = schema.get("_meta") if isinstance(schema.get("_meta"), dict) else {}
    out = {"_meta": {k: meta[k] for k in ("arch", "schema_sha256")
                     if k in meta},
           "_projection": "arch_diff-v1",
           "variants": {}}
    if "arch" in schema:
        out["arch"] = schema["arch"]
    for key, v in (schema.get("variants") or {}).items():
        if not isinstance(v, dict):
            continue
        o = {}
        for k in _VARIANT_KEYS:
            if k in v:
                o[k] = v[k]
        opc = v.get("opcode")
        if isinstance(opc, dict) and "value" in opc:
            o["opcode"] = {"value": opc["value"]}
        parts = v.get("opcode_parts")
        if isinstance(parts, list):
            o["opcode_parts"] = [
                {k: p[k] for k in _OPCODE_PART_KEYS if k in p}
                for p in parts if isinstance(p, dict)]
        groups = v.get("modifier_groups")
        if isinstance(groups, list):
            o["modifier_groups"] = [
                {"values": value_table(
                    g.get("values") if isinstance(g, dict) else None)}
                for g in groups]
        flags = v.get("flags")
        if isinstance(flags, list):
            o["flags"] = [{k: f[k] for k in _FLAG_KEYS if k in f}
                          for f in flags if isinstance(f, dict)]
        out["variants"][key] = o
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    if argv[1] == "-":
        schema = json.load(sys.stdin)
    else:
        with open(argv[1], "rb") as f:
            schema = json.load(f)
    json.dump(arch_diff_projection(schema), sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
