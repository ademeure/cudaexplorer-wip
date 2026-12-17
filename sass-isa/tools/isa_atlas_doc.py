"""The ISA atlas documents: one arch's evidence bundle (`Inputs`), the per-mnemonic
`sass-isa/atlas-op@1` document (`build_op`) and the fleet index
(`sass-isa/atlas-index@1`, `build_index`).

build_op is a pipeline: the modifier axes (isa_atlas_axes.build_axes), one document
per form (operands, register reads, encoding, scheduling), then the opcode's PTX
links, cross-SM strip, token notes and timing. isa_atlas.py is the CLI and the
declared surface; isa_atlas_resolve.py reads lines against these documents.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import os
import re
import sys

from rsi_core.io import sha256_file

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.normpath(os.path.join(_HERE, "..", "gates")), os.path.join(_HERE, "stall")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import viewerstore as VS  # noqa: E402  -- the schema store (ptx_correlation read as asked)
from isa_atlas_axes import build_axes  # noqa: E402
from isa_atlas_forms import (  # noqa: E402
    CONTROL_TEXT, ENGINE_VERSION, GLOSSARY_PATH, _compact_rw, _encoding_fields, _examples,
    _kind_label, _mod_spellings, _mods_per_operand, _op_labels, _opcode_value, _operand_edit,
    _operand_hidden, _operand_mods, _PRED_FILE, _ptx_links, _sample_text, _sampled_choices,
    _sched_facts, _ur_silicon, form_operands, is_reserved, load_glossary, operand_rw_full,
    read_json, rw_module, token_info)
from isa_atlas_timing import (  # noqa: E402
    _rw_any, _timing, _timing_heads, _timing_pred, _timing_up_read, _timing_upred)

FORMAT_OP = "sass-isa/atlas-op@1"
FORMAT_INDEX = "sass-isa/atlas-index@1"
# The sidecars beside schemas/<arch>/schema.json that `inputs_from_dir` reads.
ASSET_NAMES = ("corpus_attest", "ptx_correlation", "pipes", "descriptions", "witnesses",
               "silicon_legality")


def _xarch_summary(attest: dict) -> dict:
    """The per-arch facts a cross-SM strip needs, from one corpus_attest."""
    variants = attest.get("variants") or {}
    by_base: dict = collections.defaultdict(lambda: {"variants": 0, "heads": {}})
    for vk, rec in variants.items():
        base = rec.get("base_name") or vk.split("_", 1)[0]
        by_base[base]["variants"] += 1
    for vk, hc in (attest.get("head_combos") or {}).items():
        base = (variants.get(vk) or {}).get("base_name") or vk.split("_", 1)[0]
        heads = by_base[base]["heads"]
        for mods, n in hc.items():
            heads[mods] = heads.get(mods, 0) + int(n)
    return {"rows": dict(attest.get("mnemonics") or {}), "by_base": dict(by_base)}


class Inputs:
    """One arch's evidence bundle. Everything optional except the schema."""

    def __init__(self, arch: str, schema: dict, schema_sha256: str, *,
                 attest=None, ptx=None, pipes=None, descriptions=None,
                 witnesses=None, legality=None, glossary=None,
                 xarch: "dict | None" = None, fleet: "list | None" = None,
                 identities: "dict | None" = None, rw=None):
        self.arch = arch
        self.schema = schema
        self.schema_sha256 = schema_sha256
        self.attest = attest or {}
        self.ptx = ptx or {}
        self.pipes = pipes or {}
        self.descriptions = descriptions or {}
        self.witnesses = (witnesses or {}).get("vks") or {}
        self.legality = (legality or {}).get("verdicts") or {}
        self.glossary = glossary if glossary is not None else load_glossary()
        self.xarch = xarch or {}
        self.fleet = list(fleet or sorted(self.xarch) or [arch])
        self.identities = identities or {}
        self.rw = rw
        # mnemonic -> its variant keys, in schema order (items() reads the variants)
        self.by_base: dict = collections.OrderedDict()
        for vk, base in VS.field_items(schema.get("variants") or {}, "base_name"):
            self.by_base.setdefault(base or vk.split("_", 1)[0], []).append(vk)
        # ptx_to_sass totals, for the reverse share of a corpus link.
        self.ptx_totals = {p: sum(d.values())
                           for p, d in (self.ptx.get("ptx_to_sass") or {}).items()}
        self.head_totals = {h: sum(d.values())
                            for h, d in (self.ptx.get("sass_to_ptx") or {}).items()}
        self.arch_rows = sum((self.attest.get("mnemonics") or {}).values())

    def items(self, mnemonic: str) -> list:
        """[(vk, variant)] of `mnemonic`'s forms, in schema order; [] when it has none."""
        variants = self.schema.get("variants") or {}
        return [(vk, variants[vk]) for vk in self.by_base.get(mnemonic, ())]


def load_inputs(arch: str, schema: dict, schema_sha256: str, assets: dict, *,
                xarch_attests: "dict | None" = None,
                glossary: "dict | None" = None,
                preloaded: "dict | None" = None,
                rw_synth: "str | None" = None,
                with_rw: bool = True, compact_rw: bool = False, fallback: bool = True) -> Inputs:
    """`assets` maps a sidecar name (corpus_attest, ptx_correlation, pipes,
    descriptions, witnesses, silicon_legality) to a path or None. With `fallback` False, a
    ptx_correlation the store refuses raises viewerstore.Refused (viewerstore.load_json).
    Only the map and PTX bridge can use inputs built without the register classifier."""
    loaded = dict(preloaded or {})
    for k, p in assets.items():
        if k not in loaded:
            # a native schema brings the store; the legacy store's plain one reads plain JSON
            native_ptx = k == "ptx_correlation" and VS.is_native(schema)
            loaded[k] = _read_ptx(p, fallback) if native_ptx else read_json(p)
    xarch = {}
    for a, p in (xarch_attests or {}).items():   # a path, a loaded attest, or None
        if a == arch:
            att = loaded.get("corpus_attest")
        else:
            att = p if isinstance(p, dict) or p is None else read_json(p)
        if att:
            xarch[a] = _xarch_summary(att)
    ident = {}
    for k, p in list(assets.items()) + [("glossary", GLOSSARY_PATH)]:
        if p and os.path.isfile(p):
            st = os.stat(p)
            ident[k] = [os.path.basename(p), st.st_size, int(st.st_mtime)]
    rw = None
    if with_rw:
        rw = rw_module(arch, rw_synth, compact_schema_sha256=schema_sha256 if compact_rw else None)
    return Inputs(arch, schema, schema_sha256,
                  attest=loaded.get("corpus_attest"),
                  ptx=loaded.get("ptx_correlation"),
                  pipes=loaded.get("pipes"),
                  descriptions=loaded.get("descriptions"),
                  witnesses=loaded.get("witnesses"),
                  legality=loaded.get("silicon_legality"),
                  glossary=glossary, xarch=xarch,
                  fleet=sorted(xarch_attests or {arch: None}, key=_arch_sort_key),
                  identities=ident, rw=rw)


# ptx_correlation's sections, keyed by SASS head or PTX opcode: the store parses a key's links when
# a document reads them, so the file is held as its bytes rather than parsed whole
_PTX_SECTIONS = {"sass_to_ptx": VS.LAZY, "ptx_to_sass": VS.LAZY, "examples": VS.LAZY,
                 "oracle": {"kids": {"sass_to_ptx": VS.LAZY, "ptx_to_sass": VS.LAZY}}}


def _read_ptx(path: "str | None", fallback: bool = True):
    """read_json(path) of a ptx_correlation file, as the store holds it (viewerstore.load_json)."""
    if not path:
        return None
    for p in (path,) if path.endswith(".gz") else (path, path + ".gz"):
        if os.path.isfile(p):
            return VS.load_json(p, lambda: read_json(path), _PTX_SECTIONS, fallback=fallback)
    return None


def _arch_sort_key(a: str):
    m = re.match(r"sm_(\d+)([a-z]?)", a)
    return (int(m.group(1)), m.group(2)) if m else (9999, a)


def _form_rw(base_head, op_texts, fcombos, spelled, SR):
    """(the form's register reading at its commonest head, {combo id: reading} for the
    heads that read differently), or (None, {}) without a classifier."""
    if SR is None:
        return None, {}
    rw_base = operand_rw_full(base_head, op_texts, SR)
    rw_base["spelled"] = spelled
    rw_by_combo = {}
    for cid, _, head in fcombos[:48]:
        r = operand_rw_full(head, op_texts, SR)
        if r.get("ops") != rw_base.get("ops"):
            rw_by_combo[cid] = _compact_rw(r)
    return rw_base, rw_by_combo


def _operand_dir(regs) -> str:
    w = any(r["w"] for r in regs)
    r_ = any(r["r"] for r in regs)
    return "rw" if (w and r_) else ("w" if w else ("r" if r_ else "-"))


def _rw_by_modifier(op_texts, op_mods, rops, base_head, SR) -> dict:
    """{operand: [{mod, value, regs}]} for the modifier values that change what an
    operand reads (FFMA2's B: .F32x2.HI_LO reads a pair)."""
    by_mod = collections.defaultdict(list)
    for i in range(len(op_texts)):
        base = rops[i] if i < len(rops) else []
        for j, md in enumerate(op_mods[i]):
            for val, text in _mod_spellings(op_texts[i], op_mods[i], j)[:12]:
                if text == op_texts[i]:
                    continue
                r = operand_rw_full(base_head, op_texts[:i] + [text] + op_texts[i + 1:], SR)
                alt = (r.get("ops") or [None] * (i + 1))[i]
                if r.get("tier") == "error" or alt is None or alt == base:
                    continue
                if not any(x["value"] == val and x["regs"] == alt for x in by_mod[i]):
                    by_mod[i].append({"mod": md["label"], "value": val, "regs": alt})
    return by_mod


def _operand_doc(g, o, i, kind, label, direction, regs, text, mods, by_mod, cs, v) -> dict:
    # printed only when used: a field condition, or emit nonsentinel/nonzero
    cond = bool(o.get("emit_when") or o.get("emit_force_when")
                or o.get("emit") in ("nonsentinel", "nonzero"))
    return {
        "i": o.get("index", i), "kind": kind,
        "kind_label": ("uniform predicate file" if text == "UPR" else "predicate file")
        if _PRED_FILE.fullmatch(text) else _kind_label(g, kind),
        "label": label, "dir": direction,
        "regs": regs, "text": text,
        "cond": cond,
        "hidden": _operand_hidden(o, cs) if cond else None,
        "kind_short": ((g["kinds"].get(kind) or {}).get("short") or kind),
        "never": False,
        "mods": mods,
        "by_mod": by_mod,
        "bits": [list(b) for b in (o.get("bits") or []) if b and b[1]],
        **_operand_edit(o, v),
    }


def _form_sched(arch, base_head, op_texts, fcombos):
    """Scheduler facts for the form's commonest head, and each seen head where they
    differ (MEMBAR gives a read scoreboard with .CTA only)."""
    tail = ", ".join(op_texts)
    sched = _sched_facts(arch, f"{base_head} {tail}".strip())
    sched_by = {}
    if sched is not None:
        for cid, _, head in fcombos[:48]:
            other = _sched_facts(arch, f"{head} {tail}".strip())
            if other is not None and other != sched:
                sched_by[cid] = other
    return sched, sched_by


def _form_doc(inp: Inputs, mnemonic: str, f, ax, SR) -> dict:
    """One form (schema variant): its operands with roles and widths, encoding,
    scheduling and declared counts."""
    g = inp.glossary
    vk, v, cs = f.vk, f.v, f.carriers
    sample = _sample_text(inp, vk, v)
    operands, op_texts, raw = form_operands(v, sample)
    kinds = [o.get("kind", "?") for o in operands]
    fcombos = sorted(((cb["id"], cb["forms"].get(f.fid, 0), cb["head"])
                      for cb in ax.combos if f.fid in cb["forms"]), key=lambda x: -x[1])
    base_head = fcombos[0][2] if fcombos else mnemonic
    # `spelled`: the reading reuses the sample's own operand spelling
    rw_base, rw_by_combo = _form_rw(base_head, op_texts, fcombos, raw is not None or not operands, SR)
    rops = (rw_base or {}).get("ops") or []
    regs_of = [rops[i] if i < len(rops) else [] for i in range(len(kinds))]
    dirs = [_operand_dir(regs) for regs in regs_of]
    labels = _op_labels(dirs, kinds)
    op_mods = _mods_per_operand(operands, kinds, _operand_mods(cs))
    raw = raw or [None] * len(operands)
    for i in range(len(operands)):
        for md, pick in zip(op_mods[i], _sampled_choices(raw[i], op_mods[i])):
            md["sampled"] = pick
    by_mod = {}
    if rw_base is not None and rw_base.get("tier") != "error":
        by_mod = _rw_by_modifier(op_texts, op_mods, rops, base_head, SR)
    ops_doc = [_operand_doc(g, o, i, kinds[i], labels[i], dirs[i], regs_of[i], op_texts[i],
                            op_mods[i], by_mod.get(i, []), cs, v)
               for i, o in enumerate(operands)]
    sched, sched_by = _form_sched(inp.arch, base_head, op_texts, fcombos)
    leg = inp.legality.get(vk) or {}
    w = (inp.witnesses.get(vk) or {}).get("default") or {}
    opcode = _opcode_value(v)
    return {
        "id": f.fid, "vk": vk,
        "opcode": opcode,
        "opcode_hex": f"0x{opcode:x}" if opcode is not None else None,
        "parts": [{"role": p.get("role"), "start": p.get("start"),
                   "len": p.get("len"), "value": p.get("value")}
                  for p in v.get("opcode_parts") or []],
        "rows": int(((inp.attest.get("variants") or {}).get(vk) or {}).get("rows") or 0),
        "sample": sample,
        "witness_hex": w.get("ic_hex") if w.get("certified") else None,
        "guard": (v.get("predicate") or {}).get("kind"),
        "operands": ops_doc,
        "rw": _compact_rw(rw_base) if rw_base else None,
        "rw_by_combo": rw_by_combo,
        "sched": sched,
        "sched_by_combo": sched_by,
        "declared": f.declared_n, "declared_listed": f.declared_listed,
        "declared_distinct": ax.per_form.get(f.fid, 0) if f.declared_listed else None,
        "declared_unplaced": f.declared_unplaced,
        "declared_loose": f.declared_loose,
        "reserved_values": f.reserved,
        "legality": ({"error_class": leg.get("error_class"),
                      "n_illegal": leg.get("n_illegal"),
                      "n_tested": leg.get("n_tested")} if leg else None),
        "encoding": _encoding_fields(inp, v, cs, ax.tok_axes),
        "combos": [cid for cid, _, _ in fcombos],
    }


def _operand_slots(g, fdocs) -> list:
    """Operand slots across forms: per label, the kinds each form puts there."""
    slots = collections.OrderedDict()
    for fd in fdocs:
        for od in fd["operands"]:
            if od["never"]:
                continue
            s = slots.setdefault(od["label"], {"label": od["label"], "dir": od["dir"],
                                               "kinds": collections.OrderedDict()})
            s["kinds"].setdefault(od["kind"], []).append(fd["id"])
    return [{"label": s["label"], "dir": s["dir"],
             "kinds": [{"kind": k, "label": _kind_label(g, k), "forms": fs}
                       for k, fs in s["kinds"].items()]}
            for s in slots.values()]


def _link_combos(inp: Inputs, mnemonic: str, combos) -> None:
    """Each seen combination's PTX links, corpus examples and the SMs that print it."""
    for cb in combos:
        cb["ptx"] = _ptx_links(inp, cb["head"])
        cb["examples"] = _examples(inp, cb["head"])
        cb["archs"] = [a for a in inp.fleet
                       if cb["mods"] in ((inp.xarch.get(a) or {}).get("by_base", {})
                                         .get(mnemonic, {}).get("heads") or {})]


def _arch_strip(inp: Inputs, mnemonic: str) -> list:
    """Per fleet SM: whether it has the mnemonic, with its variant, row and head counts."""
    archs = []
    for a in inp.fleet:
        xs = inp.xarch.get(a)
        if not xs:
            archs.append({"arch": a, "present": None})
            continue
        b = xs["by_base"].get(mnemonic)
        archs.append({"arch": a, "present": bool(b),
                      "variants": b["variants"] if b else 0,
                      "rows": int(xs["rows"].get(mnemonic) or 0),
                      "combos": len(b["heads"]) if b else 0})
    return archs


def _token_notes(g, mnemonic, axes, fdocs) -> dict:
    """{token: {class, text}} for every axis value, and for the first 16 values of each
    operand modifier that the glossary knows."""
    wanted = [(e["tok"], True) for ax in axes for e in ax["values"] if e["tok"]]
    wanted += [(t, False) for fd in fdocs for od in fd["operands"] for m in od["mods"]
               for t in m["values"][:16]]
    tokens = {}
    for t, always in wanted:
        if t not in tokens:
            info = token_info(g, mnemonic, t)
            if info or always:
                tokens[t] = {"class": info.get("class"), "text": info.get("text", "")}
    return tokens


#: (the register kind and access ("w" or "r") a form's reading must show, the law's
#: answer, its key, fixed-latency heads only)
_RESULT_TIMINGS = (("P", "w", _timing_pred, "pred_result", True),
                   ("UP", "w", _timing_upred, "upred_result", True),
                   ("UP", "r", _timing_up_read, "up_read", False))


def _op_timing(arch: str, mnemonic: str, fdocs, combos):
    """(the opcode's timing, per-head timing where it differs). A fixed-latency head
    whose forms also write a predicate (IADD3's carry-out) or uniform predicate says
    when it is ready; a head that can read a uniform predicate operand (BRA.U P3,
    UP0) says when it is read."""
    timing = _timing(arch, mnemonic)
    timing_heads = _timing_heads(arch, timing, [c["head"] for c in combos])
    if not timing or timing.get("error"):
        return timing, timing_heads
    for kind, mark, fetch, key, fixed_only in _RESULT_TIMINGS:
        ids = {f["id"] for f in fdocs if _rw_any([f], kind, mark)}
        if not ids:
            continue
        for c in combos:
            h = c["head"]
            base = timing_heads.get(h) or dict(timing, form=h)
            if not set(c.get("forms") or ()) & ids or (fixed_only and not base.get("fixed")):
                continue
            extra = fetch(arch, h)
            if extra:
                timing_heads[h] = dict(base, **{key: extra})
    return timing, timing_heads


_PIPE_KEYS = ("pipe", "pipe_label", "subpipe", "subpipe_detail", "peak_inst_per_sm_cy",
              "latency_cy", "latency_kind", "status", "peak_evidence")


# Where a pipe label comes from, as the page words it (atlas/timing.js pipeFrom): its basis, the arch
# whose evidence gives it, and whether a copied label was assumed or confirmed. Its free text, method and
# evidence stay out, because they can name records that do not ship.
_PIPE_PROVENANCE_KEYS = ("basis", "from_arch", "assumed", "confirmed")


def _pipe_provenance(pv):
    return {k: pv[k] for k in _PIPE_PROVENANCE_KEYS if k in pv} if isinstance(pv, dict) else None


def _timing_values(value):
    """Retain the value, the unit and its applicability to this instruction, and where it was measured
    (the GPU, date and method timing/law_evidence.json gives it)."""
    if isinstance(value, dict):
        row = {}
        for key, child in value.items():
            if key == "source" and isinstance(child, dict):
                where = {k: child[k] for k in ("gpu", "date", "method") if isinstance(child.get(k), str)}
                if where:
                    row["source"] = where
                continue
            if key == "pipe_provenance" and _pipe_provenance(child):
                row[key] = _pipe_provenance(child)
                continue
            if key in {"evidence", "evidence_detail", "source", "record", "note", "experiment",
                       "provenance", "pipe_provenance", "subpipe_source", "method", "rounds",
                       "rounds_detail", "controls", "law", "batch", "flips", "samples", "_prov"}:
                continue
            if key == "rule" and not str(child).startswith("identical to "):
                continue
            if key == "calibration":
                row["has_timing"] = bool(child and child != "uncalibrated")
            else:
                row[key] = _timing_values(child)
        return row
    if isinstance(value, list):
        return [_timing_values(item) for item in value]
    return value


def build_op(inp: Inputs, mnemonic: str, *, with_rw: bool = True) -> "dict | None":
    """The atlas-op@1 document of `mnemonic`, or None when the schema has no form of it."""
    items = inp.items(mnemonic)
    if not items:
        return None
    g = inp.glossary
    ax = build_axes(inp, mnemonic, items)
    SR = inp.rw if with_rw else None
    fdocs = [_form_doc(inp, mnemonic, f, ax, SR) for f in ax.forms]
    _link_combos(inp, mnemonic, ax.combos)
    pipe = inp.pipes.get(mnemonic) or {}
    gop = g["opcodes"].get(mnemonic) or {}
    timing, timing_heads = _op_timing(inp.arch, mnemonic, fdocs, ax.combos)
    return {
        "format": FORMAT_OP, "engine": ENGINE_VERSION, "ur_silicon": _ur_silicon(),
        "arch": inp.arch, "schema_sha256": inp.schema_sha256,
        "mnemonic": mnemonic,
        "title": inp.descriptions.get(mnemonic) or gop.get("title") or "",
        "formula": gop.get("formula"), "summary": gop.get("text"),
        "category": pipe.get("category") or gop.get("category") or "Other",
        "pipe": {**{k: pipe.get(k) for k in _PIPE_KEYS if pipe.get(k) is not None},
                 **({"pipe_provenance": _pipe_provenance(pipe.get("pipe_provenance"))}
                    if _pipe_provenance(pipe.get("pipe_provenance")) else {})},
        "timing": _timing_values(timing),
        "timing_heads": _timing_values(timing_heads),
        "rows": int((inp.attest.get("mnemonics") or {}).get(mnemonic) or 0),
        "arch_rows": inp.arch_rows,
        "archs": _arch_strip(inp, mnemonic),
        "axes": ax.axes,
        "classes": {k: g["classes"].get(k, {}) for a in ax.axes for k in a["classes"]},
        "combos": ax.combos,
        "declared": ax.declared,
        "forms": fdocs,
        "slots": _operand_slots(g, fdocs),
        "tokens": _token_notes(g, mnemonic, ax.axes, fdocs),
        "control": {k: {"label": a, "text": b} for k, (a, b) in CONTROL_TEXT.items()},
    }


def build_index(inp: Inputs) -> dict:
    """One row per mnemonic: what a map of the whole ISA needs."""
    g = inp.glossary
    head_combos = inp.attest.get("head_combos") or {}
    vrows = inp.attest.get("variants") or {}
    rows_by = inp.attest.get("mnemonics") or {}
    ops = []
    for base, vks in inp.by_base.items():
        heads = collections.Counter()
        toks = set()
        for vk in vks:
            for mods, n in (head_combos.get(vk) or {}).items():
                heads[mods] += int(n)
                toks.update(t for t in mods.split(".") if t and not is_reserved(t))
        pipe = inp.pipes.get(base) or {}
        gop = g["opcodes"].get(base) or {}
        present = [a for a in inp.fleet
                   if (inp.xarch.get(a) or {}).get("by_base", {}).get(base)]
        ops.append({
            "mnemonic": base,
            "title": inp.descriptions.get(base) or gop.get("title") or "",
            "category": pipe.get("category") or gop.get("category") or "Other",
            "pipe": pipe.get("pipe"),
            "rows": int(rows_by.get(base) or 0),
            "forms": len(vks),
            "forms_seen": sum(1 for vk in vks
                              if int((vrows.get(vk) or {}).get("rows") or 0) > 0),
            "combos": len(heads),
            "tokens": sorted(toks),
            "top": [(m, n) for m, n in heads.most_common(3)],
            "archs": present,
            "uniform": base.startswith("U") and base[1:] in inp.by_base,
        })
    ops.sort(key=lambda o: o["mnemonic"])
    return {"format": FORMAT_INDEX, "engine": ENGINE_VERSION,
            "arch": inp.arch, "schema_sha256": inp.schema_sha256,
            "fleet": inp.fleet, "arch_rows": inp.arch_rows,
            "categories": _category_order(ops),
            "ops": ops}


_CATEGORY_ORDER = [
    "Integer arithmetic", "Floating-point arithmetic", "Conversion",
    "Bitwise / shift / permute", "Comparison / select / predicate",
    "Data movement", "Load / store", "Memory / atomics",
    "Matrix multiply", "Tensor core / tensor memory",
    "Tensor Memory Access (TMA, Hopper-style UBLK*)", "Texture / surface",
    "Uniform datapath", "Warp / group / synchronization ops",
    "Barriers / sync / status", "Control flow", "Miscellaneous", "Other",
]


def _category_order(ops):
    present = {o["category"] for o in ops}
    out = [c for c in _CATEGORY_ORDER if c in present]
    out += sorted(present - set(out))
    return out


def default_schemas_dir() -> str:
    # the served tree: schemas_live, or schemas once it is promoted (docs/DATA.md)
    if os.environ.get("SASS_ISA_SCHEMAS_DIR"):
        return os.environ["SASS_ISA_SCHEMAS_DIR"]
    live = os.path.join(os.path.dirname(_HERE), "schemas_live")
    return live if os.path.isdir(live) else os.path.join(os.path.dirname(_HERE), "schemas")


def schema_file(schemas_dir: str, arch: str) -> "str | None":
    """schemas/<arch>/schema.json, else its .gz, else None."""
    sp = os.path.join(schemas_dir, arch, "schema.json")
    return next((p for p in (sp, sp + ".gz") if os.path.isfile(p)), None)


def inputs_from_dir(schemas_dir: str, arch: str) -> Inputs:
    d = os.path.join(schemas_dir, arch)
    sp = schema_file(schemas_dir, arch)
    if sp is None:
        raise SystemExit(f"no schema for {arch} under {schemas_dir}")
    schema = VS.load_json(sp, lambda: read_json(sp), VS.SCHEMA_KIDS)   # read_json(sp), as the store holds it
    sha = sha256_file(sp) if not sp.endswith(".gz") else hashlib.sha256(
        gzip.open(sp).read()).hexdigest()
    assets = {k: os.path.join(d, f"{k}.json") for k in ASSET_NAMES}
    xarch = {}
    for a in sorted(os.listdir(schemas_dir)):
        p = os.path.join(schemas_dir, a, "corpus_attest.json")
        if re.fullmatch(r"sm_\d+[a-z]?", a) and os.path.isfile(p):
            xarch[a] = p
    return load_inputs(arch, schema, sha, assets, xarch_attests=xarch,
                       rw_synth=os.path.join(d, "rw_synth.json.gz"))
