#!/usr/bin/env python3
"""Per-instruction value-trace alignment + first-divergence localization.

Aligns a baseline against an edited run of sass_vtrace.decode_trace's per-warp traces by their PC
streams and localizes the first value / mask / control-flow divergence per warp and across warps.
`sass_workbench trace` is the entry point; ULP magnitudes reuse value_divergence.py.
"""
from __future__ import annotations
import sys, json


# vtrace alignment (P5): the tracer captures destination values directly, so matched instructions
# get a bit-exact per-lane compare; unmatched runs are control-flow divergences.
import os as _os, importlib.util as _ilu

_ELEM = {"f64": 8, "f32": 4, "f16": 2, "i64": 8, "i32": 4, "u32": 4, "u16": 2, "u8": 1}


def _load_vd():
    src = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "value_divergence.py")
    spec = _ilu.spec_from_file_location("value_divergence", src)
    m = _ilu.module_from_spec(spec); spec.loader.exec_module(m)
    return m


_VD = _load_vd()


def _lcs_opcodes(a, b):
    """difflib opcodes for two token sequences. autojunk=False is load-bearing: repeated loop PCs
    would be dropped as popular junk. Known limitation: with a different trip count, PC-only
    alignment reports an extra leading iteration as value divergences plus a trailing insert;
    value regressions keep equal PC streams and align exactly."""
    import difflib
    return difflib.SequenceMatcher(a=list(a), b=list(b), autojunk=False).get_opcodes()


def _lanes_of(mask):
    return [L for L in range(32) if (mask >> L) & 1]


def diff_warp(base_slots, edit_slots, *, dtype=None):
    """Align one warp by PC and localize its first divergence: a value differing in a lane active in
    both runs (bit-exact, the verdict), a lane-set difference (mask), or an unmatched run
    (control flow). `dtype` adds a ULP magnitude only. -> per-instruction steps +
    first_divergence."""
    a = [s["off"] for s in base_slots]
    b = [s["off"] for s in edit_slots]
    elem = _ELEM.get(dtype)
    steps, n_div, first = [], 0, None
    for tag, i1, i2, j1, j2 in _lcs_opcodes(a, b):
        if tag == "equal":
            for d in range(i2 - i1):
                bs, es = base_slots[i1 + d], edit_slots[j1 + d]
                off, shared = bs["off"], bs["mask"] & es["mask"]
                mask_div = bs["mask"] ^ es["mask"]
                dl = [L for L in _lanes_of(shared) if bs["lanes"].get(L) != es["lanes"].get(L)]
                width = bs.get("width") or es.get("width") or 0
                ulp = None
                if dl and elem and width and width % elem == 0:
                    order = _lanes_of(shared)
                    vb = b"".join(int(bs["lanes"][L]).to_bytes(width, "little") for L in order)
                    ve = b"".join(int(es["lanes"][L]).to_bytes(width, "little") for L in order)
                    ulp = _VD.diff(vb, ve, dtype)["max_ulp"]
                if dl or mask_div:
                    n_div += 1
                    if first is None:
                        first = {"kind": "value" if dl else "mask", "off": off, "step": i1 + d,
                                 "sass": bs.get("sass", ""), "lanes": dl, "mask_base": bs["mask"],
                                 "mask_edit": es["mask"], "ulp": ulp}
                steps.append({"kind": "match", "off": off, "sass": bs.get("sass", ""),
                              "n_diverged": len(dl), "mask_div": bool(mask_div), "ulp": ulp})
        else:  # Control flow: branch or trip count.
            at = (base_slots[i1]["off"] if i1 < len(base_slots)
                  else edit_slots[j1]["off"] if j1 < len(edit_slots) else None)
            n_div += 1
            rec = {"kind": "control", "tag": tag, "at_off": at, "step": i1,
                   "base_offs": [base_slots[x]["off"] for x in range(i1, i2)],
                   "edit_offs": [edit_slots[x]["off"] for x in range(j1, j2)]}
            if first is None:
                first = rec
            steps.append({"kind": tag, "off": at, "sass": "",
                          "n_base": i2 - i1, "n_edit": j2 - j1})
    return {"verdict": "identical" if n_div == 0 else "diverged", "n_steps": len(base_slots),
            "n_diverged": n_div, "first_divergence": first, "steps": steps}


def diff_vtrace(base_warps, edit_warps, *, dtype=None):
    """Align every warp in both runs; localize per warp and across all warps (P6). Warps in only one
    run are whole-warp divergences. `first_divergence_off` may legitimately be 0: test `is not
    None`, and None does not mean identical (use `verdict`)."""
    def _keys(d):
        return {int(k): v for k, v in d.items()}
    base_warps, edit_warps = _keys(base_warps), _keys(edit_warps)
    common = sorted(set(base_warps) & set(edit_warps))
    per_warp, per_off = {}, {}
    for w in common:
        r = diff_warp(base_warps[w]["slots"], edit_warps[w]["slots"], dtype=dtype)
        per_warp[w] = r
        for st in r["steps"]:
            if st["kind"] == "match" and (st["n_diverged"] or st["mask_div"]):
                this_kind = "value" if st["n_diverged"] else "mask"
                e = per_off.setdefault(st["off"], {"warps": set(), "kind": this_kind, "sass": st["sass"], "max_ulp": 0})
                e["warps"].add(w)
                if this_kind == "value":
                    e["kind"] = "value"  # Value dominates mask.
                if st.get("ulp"):
                    e["max_ulp"] = max(e["max_ulp"], st["ulp"])
            elif st["kind"] in ("insert", "delete", "replace") and st["off"] is not None:
                e = per_off.setdefault(st["off"], {"warps": set(), "kind": "control", "sass": "", "max_ulp": 0})
                e["warps"].add(w); e["kind"] = "control"
    only_base = sorted(set(base_warps) - set(edit_warps))
    only_edit = sorted(set(edit_warps) - set(base_warps))
    # Aggregate each warp's own first divergence instead of min(offset): in a loop a lower PC can
    # diverge at a later step. Headline: the PC first for the most warps, then earliest step, then
    # lowest offset.
    fw = {}
    for w in common:
        fd = per_warp[w]["first_divergence"]
        if not fd:
            continue
        off = fd["off"] if fd["kind"] in ("value", "mask") else fd["at_off"]
        e = fw.setdefault(off, {"warps": set(), "kind": fd["kind"], "min_step": fd["step"]})
        e["warps"].add(w); e["min_step"] = min(e["min_step"], fd["step"])
        if fd["kind"] == "control":
            e["kind"] = "control"
    head = max(fw, key=lambda o: (len(fw[o]["warps"]), -fw[o]["min_step"], -o)) if fw else None
    verdict = "identical" if (not per_off and not only_base and not only_edit) else "diverged"
    first_divergence = None
    if head is not None:
        first_divergence = {"off": head, "kind": fw[head]["kind"], "step": fw[head]["min_step"],
                            "warps": sorted(fw[head]["warps"]),
                            "sass": per_off.get(head, {}).get("sass", ""),
                            "max_ulp": per_off.get(head, {}).get("max_ulp", 0)}
    elif only_base or only_edit:
        # Only a warp-count difference: still a headline.
        first_divergence = {"off": None, "kind": "warp-presence", "step": None,
                            "warps": sorted(set(only_base) | set(only_edit)),
                            "sass": "", "max_ulp": 0,
                            "detail": "warp(s) executed in only one run"}
    return {
        "verdict": verdict, "n_warps": len(common),
        "warps_diverged": sorted({w for e in per_off.values() for w in e["warps"]}),
        "first_divergence_off": head,
        "first_divergence": first_divergence,
        "per_off": {o: dict(e, warps=sorted(e["warps"])) for o, e in sorted(per_off.items())},
        "warps_only_baseline": only_base, "warps_only_edited": only_edit,
        "per_warp": per_warp,
    }


def to_waveform_vtrace(warp_result):
    """One warp's diff_warp -> value_divergence's waveform JSON: a sample per diverging instruction.
    One warp's diff_warp -> value_divergence's waveform JSON: a sample per diverging instruction."""
    sample, n_div = [], 0
    for s in warp_result["steps"]:
        if s["kind"] == "match" and (s["n_diverged"] or s["mask_div"]):
            n_div += 1
            lbl = f"/*{s['off']:04x}*/ {s['sass']}" + (" [mask]" if s["mask_div"] else "")
            sample.append({"i": s["off"], "baseline": s["n_diverged"], "edited": 0,
                           "abs": s["n_diverged"] or 1, "ulp": s.get("ulp"), "label": lbl})
        elif s["kind"] in ("insert", "delete", "replace"):
            n_div += 1
            off = s["off"] if s["off"] is not None else 0
            sample.append({"i": off, "baseline": s.get("n_base", 0), "edited": s.get("n_edit", 0),
                           "abs": max(s.get("n_base", 0), s.get("n_edit", 0), 1), "ulp": None,
                           "label": f"/*{off:04x}*/ control-flow {s['kind']} "
                                    f"(base {s.get('n_base', 0)} / edit {s.get('n_edit', 0)})"})
    n = warp_result["n_steps"]
    return {"n": n, "exact": max(0, n - n_div), "within_tol": 0, "diverged": n_div,
            "exact_frac": (n - n_div) / n if n else 1.0, "max_abs_delta": 0,
            "max_ulp": max((x["ulp"] or 0 for x in sample), default=0),
            "nan_flips": 0, "inf_flips": 0, "verdict": warp_result["verdict"],
            "mode": "vtrace-instruction", "diverged_sample": sample}


def _selftest_vtrace():
    """GPU-free: synthetic warps with known divergences for every alignment case."""
    d = lambda x: int.from_bytes(__import__("struct").pack("<d", x), "little")

    def slot(off, mask, vals=None, width=8, cls="gpr"):
        return {"step": 0, "off": off, "mask": mask, "cls": cls, "width": width, "sass": f"OP_{off:x}",
                "lanes": {L: (vals[L] if isinstance(vals, dict) else d(vals)) for L in _lanes_of(mask)}
                if vals is not None else {}}

    full = 0xFFFFFFFF
    # Prologue, a DADD, a loop body x3, epilogue.
    base = [slot(0x00, full, 1.0), slot(0x10, full, 2.0),
            slot(0x40, full, 3.0), slot(0x50, full, 4.0),
            slot(0x40, full, 3.0), slot(0x50, full, 4.0),
            slot(0x40, full, 3.0), slot(0x50, full, 4.0), slot(0x60, full, 9.0)]
    identical = [dict(s) for s in base]

    # (1) Identity.
    r_id = diff_warp(base, identical, dtype="f64")
    ok = r_id["verdict"] == "identical" and r_id["first_divergence"] is None

    # (2) Value: lane 3 at 0x50.
    val = [dict(s) for s in base]
    val[3] = slot(0x50, full, {L: d(4.0) for L in range(32)}); val[3]["lanes"][3] = d(4.0000000001)
    r_val = diff_warp(base, val, dtype="f64")
    ok &= (r_val["verdict"] == "diverged" and r_val["first_divergence"]["kind"] == "value"
           and r_val["first_divergence"]["off"] == 0x50 and r_val["first_divergence"]["lanes"] == [3]
           and r_val["first_divergence"]["ulp"] and r_val["first_divergence"]["ulp"] > 0)

    # (3) Mask: 0x60 on fewer lanes.
    msk = [dict(s) for s in base]
    msk[8] = slot(0x60, 0x0000FFFF, 9.0)
    r_msk = diff_warp(base, msk, dtype="f64")
    ok &= (r_msk["first_divergence"]["kind"] == "mask" and r_msk["first_divergence"]["off"] == 0x60)

    # (4) Trip count: 2 extra iterations -> insert.
    trip = (base[:2] + [slot(0x40, full, 3.0), slot(0x50, full, 4.0)] * 5 + [slot(0x60, full, 9.0)])
    r_trip = diff_warp(base, trip, dtype="f64")
    fc = r_trip["first_divergence"]
    ok &= (fc["kind"] == "control" and fc["tag"] == "insert" and fc["edit_offs"] == [0x40, 0x50, 0x40, 0x50])

    # (5) Branch flip.
    pathA = base[:2] + [slot(0xA0, full, 5.0), slot(0xB0, full, 6.0), slot(0x60, full, 9.0)]
    pathB = base[:2] + [slot(0xC0, full, 7.0), slot(0xD0, full, 8.0), slot(0x60, full, 9.0)]
    r_br = diff_warp(pathA, pathB, dtype="f64")
    fb = r_br["first_divergence"]
    ok &= (fb["kind"] == "control" and fb["tag"] == "replace"
           and fb["base_offs"] == [0xA0, 0xB0] and fb["edit_offs"] == [0xC0, 0xD0])

    # (6) Multi-warp: only warp 0 diverges at 0x50.
    bw = {0: {"slots": base}, 1: {"slots": base}}
    ew = {0: {"slots": val}, 1: {"slots": identical}}
    g = diff_vtrace(bw, ew, dtype="f64")
    ok &= (g["verdict"] == "diverged" and g["first_divergence_off"] == 0x50
           and g["first_divergence"]["warps"] == [0] and g["warps_diverged"] == [0])

    # (7) Step-aware: 0x50 diverges at step 2, the lower 0x40 at step 3; the answer is 0x50.
    lp_base = [slot(0x10, full, 1.0),
               slot(0x40, full, 2.0), slot(0x50, full, 3.0),
               slot(0x40, full, 2.0), slot(0x50, full, 3.0),
               slot(0x40, full, 2.0), slot(0x50, full, 3.0)]
    lp_edit = [slot(0x10, full, 1.0),
               slot(0x40, full, 2.0), slot(0x50, full, 3.5),
               slot(0x40, full, 2.9), slot(0x50, full, 3.0),
               slot(0x40, full, 2.0), slot(0x50, full, 3.0)]
    gl = diff_vtrace({0: {"slots": lp_base}}, {0: {"slots": lp_edit}}, dtype="f64")
    ok &= (min(gl["per_off"]) == 0x40 and
           gl["first_divergence_off"] == 0x50 and
           gl["first_divergence"]["step"] == 2)

    # (8) Mask-only is kind="mask".
    mb = [slot(0x10, full, 1.0), slot(0x20, full, 2.0)]
    me = [slot(0x10, full, 1.0), slot(0x20, 0x0000FFFF, 2.0)]
    gm = diff_vtrace({0: {"slots": mb}}, {0: {"slots": me}}, dtype="f64")
    ok &= (gm["per_off"][0x20]["kind"] == "mask" and gm["first_divergence"]["kind"] == "mask")

    # (9) Fewer warps in the edit: a warp-presence headline.
    gp = diff_vtrace({0: {"slots": base}, 1: {"slots": base}}, {0: {"slots": base}}, dtype="f64")
    ok &= (gp["verdict"] == "diverged" and gp["first_divergence"] is not None
           and gp["first_divergence"]["kind"] == "warp-presence" and gp["warps_only_baseline"] == [1])

    # (10) A divergence at offset 0 survives every consumer path, and absence is None, never 0.
    z_base = [slot(0x00, full, 1.0), slot(0x10, full, 2.0)]
    z_edit = [slot(0x00, full, 1.5), slot(0x10, full, 2.0)]
    gz = diff_vtrace({0: {"slots": z_base}}, {0: {"slots": z_edit}}, dtype="f64")
    ok &= (gz["verdict"] == "diverged"
           and gz["first_divergence_off"] == 0 and gz["first_divergence_off"] is not None
           and not gz["first_divergence_off"]  # The falsy trap.
           and gz["first_divergence"]["off"] == 0 and gz["first_divergence"]["kind"] == "value"
           and 0 in gz["per_off"] and gz["per_off"][0]["kind"] == "value")
    wz = to_waveform_vtrace(gz["per_warp"][0])
    ok &= (wz["verdict"] == "diverged" and wz["diverged_sample"][0]["i"] == 0
           and wz["diverged_sample"][0]["label"].startswith("/*0000*/"))
    gz_id = diff_vtrace({0: {"slots": z_base}}, {0: {"slots": [dict(s) for s in z_base]}}, dtype="f64")
    ok &= (gz_id["first_divergence_off"] is None and gz_id["verdict"] == "identical")

    wf = to_waveform_vtrace(r_val)
    ok &= (wf["mode"] == "vtrace-instruction" and wf["verdict"] == "diverged" and wf["diverged"] >= 1)

    print(f"trace_divergence vtrace selftest {'PASS' if ok else 'FAIL'} "
          f"(identity/value+ULP/mask/trip-count/branch-flip/multi-warp/offset-0)")
    return 0 if ok else 1


def _main(argv):
    if argv and argv[0] == "--selftest":
        return _selftest_vtrace()
    print("trace_divergence is the alignment library behind `sass_workbench trace`.\n"
          "Run `python3 tools/trace_divergence.py --selftest` for the GPU-free unit tests, or use\n"
          "`sass_workbench trace <cubin> --launch spec.json [--at OFF=SASS ...]` to localize a\n"
          "regression end-to-end.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
