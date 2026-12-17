#!/usr/bin/env python3
"""Generate the TOML launch plans for every kernel of the two llm.c bundles.

Every number in a plan comes from llm.c's own launch code and names the file:line it copies.
Line numbers are found by searching the bundled source for a literal snippet (Src.line), so a
source edit stops the generator by name instead of leaving a stale line number.

  python gen_plans.py                  # rewrite plans/ from plans/inventory.json
  python gen_plans.py --check          # exit 1 when plans/ differs from what
                                       # this script writes
  python gen_plans.py --inventory URL  # refresh plans/inventory.json from a
                                       # serve (builds every target: minutes)

The generator refuses a built kernel without a plan and a plan naming a parameter the kernel
lacks. install_plans.py puts the plans on a serve; README.md says what they choose and why.
"""
import argparse
import json
import os
import re
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "src")))
sys.path.insert(0, HERE)
from install_plans import FINGERPRINT, fingerprint  # noqa: E402
from gen_plans_core import (  # noqa: E402,F401 (RUN_MAX_TOTAL_BYTES: the tests read it here)
    DEV, GenError, INVENTORY, MANIFEST, PLANS, PLANS_DIR, RUN_MAX_TOTAL_BYTES, TRAIN)
from gen_plans_dev1 import (  # noqa: E402
    dev_adamw, dev_attention_backward, dev_attention_forward, dev_classifier_fused,
    dev_crossentropy_forward, dev_crossentropy_softmax_backward, dev_encoder_backward,
    dev_encoder_forward)
from gen_plans_dev2 import (  # noqa: E402
    NCCL_SET_VECTOR, dev_fused_residual_forward, dev_gelu_backward, dev_gelu_forward,
    dev_global_norm, dev_layernorm_backward, dev_layernorm_forward, dev_matmul_backward,
    dev_matmul_backward_bias, dev_matmul_forward, dev_nccl_all_reduce, dev_permute,
    dev_residual_forward, dev_softmax_forward, dev_trimat_forward)
from gen_plans_train import train_plans  # noqa: E402


DEV_TABLES = (dev_adamw, dev_attention_backward, dev_attention_forward,
              dev_classifier_fused, dev_crossentropy_forward,
              dev_crossentropy_softmax_backward, dev_encoder_backward,
              dev_encoder_forward, dev_fused_residual_forward,
              dev_gelu_backward, dev_gelu_forward, dev_global_norm,
              dev_layernorm_backward, dev_layernorm_forward,
              dev_matmul_backward, dev_matmul_backward_bias,
              dev_matmul_forward, dev_nccl_all_reduce, dev_permute,
              dev_residual_forward, dev_softmax_forward, dev_trimat_forward)

_SLUG = {"__nv_bfloat16": "bf16"}


def _slug(targ):
    m = re.match(r"&\((\w+)\(", targ)
    if m:
        return m.group(1)
    return _SLUG.get(targ, re.sub(r"\W+", "_", targ).strip("_"))


def plan_relpath(p):
    stem = p.kernel + ("__" + "_".join(_slug(a) for a in p.targs)
                       if p.targs else "")
    return f"plans/{p.project}/{p.target}/{stem}.toml"


def build_all():
    del PLANS[:]
    for fn in DEV_TABLES:
        fn()
    train_plans()
    return list(PLANS)


def _params(entry):
    names = [n or f"p{i}" for i, (n, _t) in enumerate(entry["params"])]
    types = [t for _n, t in entry["params"]]
    return names, types


def match(plans, inventory):
    """Pair every plan with its inventory entry; refuse a kernel without a plan, a plan
    without a kernel, and a target the inventory lacks."""
    rows = []
    seen = set()
    errors = []
    projects = inventory["projects"]
    for p in plans:
        tgt = projects.get(p.project, {}).get(p.target)
        if tgt is None:
            errors.append(f"{p.label}: the inventory has no target "
                          f"{p.project}/{p.target}")
            continue
        if "entries" not in tgt:
            if (p.project, p.target, p.kernel) == (DEV, "nccl_all_reduce",
                                                   "set_vector"):
                entry = {"symbol": NCCL_SET_VECTOR["symbol"],
                         "kernel": "set_vector", "template_args": [],
                         "params": NCCL_SET_VECTOR["params"]}
                rows.append((p, entry, False))
                continue
            errors.append(f"{p.label}: {p.project}/{p.target} did not "
                          f"build ({tgt.get('error')})")
            continue
        hits = [e for e in tgt["entries"] if e["kernel"] == p.kernel
                and tuple(e["template_args"]) == p.targs]
        if len(hits) != 1:
            errors.append(f"{p.label}: {len(hits)} inventory entries match")
            continue
        key = (p.project, p.target, hits[0]["symbol"])
        if key in seen:
            errors.append(f"{p.label}: a second plan for {hits[0]['symbol']}")
            continue
        seen.add(key)
        rows.append((p, hits[0], True))
    for pid, targets in sorted(projects.items()):
        for tid, tgt in sorted(targets.items()):
            for e in tgt.get("entries") or []:
                if (pid, tid, e["symbol"]) not in seen:
                    t = f"<{', '.join(e['template_args'])}>" if e["template_args"] else ""
                    errors.append(f"{pid} / {tid} / {e['kernel']}{t}: a built "
                                  "kernel without a plan")
    if errors:
        raise GenError("\n".join(errors))
    return rows


_FP_AFTER = "# this file.\n"


def with_fingerprint(text, label):
    """``text`` with its fingerprint line after "Change the generator, not this file."
    (install_plans.py replaces a served plan only while that line still matches)."""
    i = text.find(_FP_AFTER)
    if i < 0:
        raise GenError(f"{label}: no header line to put the fingerprint under")
    i += len(_FP_AFTER)
    line = (f"{FINGERPRINT}{fingerprint(text)} (install_plans.py updates "
            "this file while it matches)\n")
    return text[:i] + line + text[i:]


def render_all(inventory):
    """{relpath: text} for every plan, plus the manifest rows."""
    files = {}
    manifest = []
    for p, entry, built in match(build_all(), inventory):
        names, types = _params(entry)
        text = with_fingerprint(p.render(names), p.label)
        doc = tomllib.loads(text)
        if list(doc.get("args", {})) != names:
            raise GenError(f"{p.label}: the TOML's [args] do not read back "
                           "in parameter order")
        res = p.resolve(names, types)
        rel = plan_relpath(p)
        if rel in files:
            raise GenError(f"{p.label}: {rel} is written twice")
        files[rel] = text
        manifest.append({
            "project": p.project, "target": p.target, "kernel": p.kernel,
            "template_args": list(p.targs), "symbol": entry["symbol"],
            "params": names, "plan": rel, "built": built,
            "launch": res["launch"], "bytes": res["bytes"]})
    manifest.sort(key=lambda r: (r["project"], r["target"], r["plan"]))
    return files, manifest


def _manifest_text(manifest):
    return json.dumps({"schema": "llmc-plans-manifest@1",
                       "generator": "examples/llmc/gen_plans.py",
                       "plans": manifest}, indent=1) + "\n"


def _post(base, op, body, timeout=1800):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"{base}/api/{op}", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def _fetch_raw(base):
    """Build every target of both projects on a serve: {pid: {tid: build}}."""
    raw = {}
    for pid in (TRAIN, DEV):
        doc = _post(base, "project_load", {"id": pid})
        proj = doc.get("project") or doc
        for t in proj.get("targets") or []:
            b = _post(base, "project_build", {"id": pid, "target": t["id"]})
            print(f"[build] {pid}/{t['id']}: "
                  f"{'ok' if b.get('ok') else 'FAILED ' + str(b.get('stage'))}",
                  file=sys.stderr, flush=True)
            raw.setdefault(pid, {})[t["id"]] = (
                {"entries": b.get("entries") or []} if b.get("ok") else
                {"error": str(b.get("error")), "stage": b.get("stage")})
    return raw


_NO_BUILD = {(DEV, "nccl_all_reduce"):
             "the build stops at compile: mpi.h and nccl.h are not on the "
             "build host"}


def inventory_from_raw(raw):
    projects = {}
    for pid, targets in raw.items():
        for tid, t in targets.items():
            if "entries" not in t:
                projects.setdefault(pid, {})[tid] = {
                    "error": _NO_BUILD.get((pid, tid)) or t.get("error"),
                    "stage": t.get("stage")}
                continue
            ents = []
            for e in t["entries"]:
                names = e.get("param_names") or []
                ents.append({"kernel": e["qualified_name"],
                             "template_args": list(e.get("template_args") or []),
                             "symbol": e["symbol"],
                             "params": [[n, ty] for n, ty in
                                        zip(names, e["params"])]})
            ents.sort(key=lambda e: (e["kernel"], e["template_args"]))
            projects.setdefault(pid, {})[tid] = {"entries": ents}
    return {"schema": "llmc-plans-inventory@1",
            "note": "the kernels a serve's project_build lists for each "
                    "target; gen_plans.py --inventory URL rewrites it",
            "projects": {pid: dict(sorted(t.items()))
                         for pid, t in sorted(projects.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 when plans/ differs from the generator's output")
    ap.add_argument("--inventory", metavar="URL|FILE",
                    help="rewrite plans/inventory.json from a serve (builds "
                         "every target) or from a saved {project: {target: "
                         "build response}} dump, then generate")
    a = ap.parse_args(argv)
    if a.inventory:
        if a.inventory.startswith(("http://", "https://")):
            raw = _fetch_raw(a.inventory.rstrip("/"))
        else:
            with open(a.inventory) as f:
                raw = json.load(f)
        inv = inventory_from_raw(raw)
        os.makedirs(PLANS_DIR, exist_ok=True)
        with open(INVENTORY, "w") as f:
            json.dump(inv, f, indent=1)
            f.write("\n")
    with open(INVENTORY) as f:
        inventory = json.load(f)
    try:
        files, manifest = render_all(inventory)
    except GenError as e:
        print(f"gen_plans: {e}", file=sys.stderr)
        return 2
    files["plans/manifest.json"] = _manifest_text(manifest)
    on_disk = set()
    for pid in (TRAIN, DEV):
        root = os.path.join(PLANS_DIR, pid)
        for dirpath, _dirs, names in os.walk(root):
            for n in names:
                on_disk.add(os.path.relpath(os.path.join(dirpath, n), HERE))
    if os.path.exists(MANIFEST):
        on_disk.add("plans/manifest.json")
    if a.check:
        bad = []
        for rel, text in sorted(files.items()):
            path = os.path.join(HERE, rel)
            try:
                with open(path, encoding="utf-8") as f:
                    same = f.read() == text
            except OSError:
                same = False
            if not same:
                bad.append(f"differs: {rel}")
        bad += [f"stale: {rel}" for rel in sorted(on_disk - set(files))]
        if bad:
            print("\n".join(bad), file=sys.stderr)
            print(f"gen_plans --check: {len(bad)} file(s) out of date; run "
                  "python gen_plans.py", file=sys.stderr)
            return 1
        print(f"gen_plans --check: {len(files) - 1} plans up to date")
        return 0
    for rel in sorted(on_disk - set(files)):
        os.remove(os.path.join(HERE, rel))
    for rel, text in sorted(files.items()):
        path = os.path.join(HERE, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    total = sum(r["bytes"] for r in manifest)
    print(f"gen_plans: wrote {len(manifest)} plans "
          f"({sum(1 for r in manifest if r['built'])} for built kernels), "
          f"{total / 2**30:.1f} GiB of buffers across all of them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
