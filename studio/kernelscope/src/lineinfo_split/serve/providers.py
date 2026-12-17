"""Who may run local python on this serve. Builds, SASS edits and python plans all
run on the host (``serve.server.removed_mode_refusal`` refuses the removed remote modes).

``trust.local_python = never|ask|always`` gates local python plan evaluation,
keyed on the request principal (``cfg.actor``), never on stored history. ``ask``
reads a per-plan grant file (``<stem>.grants.json``) keyed by the sha256 of the
plan text and its declared header, so an edited header re-prompts. Non-human
principals are always refused locally.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Optional

from rsi_core.io import atomic_write_json


TRUST_ENV_VAR = "KSCOPE_TRUST_LOCAL_PYTHON"
TRUST_LEVELS = ("never", "ask", "always")
# Local python never runs unless the operator raises this; a default serve
# refuses a python plan naming the setting. TOML plans are data. Test _OpConfig
# constructors default to "always" (validate.py).
DEFAULT_TRUST = "never"
GRANT_SCHEMA = "lineinfo-split/plan-trust@1"
GRANT_SUFFIX = ".grants.json"
_GRANT_MAX = 32
_TOML_HINT = ("write the plan as toml instead: a declarative plan is "
              "data and needs no trust")
# what a caller other than the local human can do instead of a python plan
AGENT_PLAN_HINT = ("write a TOML plan: [expected] takes literal values or an .h5 file; for "
                   "a computed reference, build a reference kernel, run it, and judge the "
                   "kernel with run {same_as: <its run_id>} (same inputs) or h5_diff on the "
                   "two runs' buffers")


def resolve_trust(value: Optional[str] = None) -> str:
    """``never|ask|always``; the env var is an operator override over the saved
    setting, and invalid values fail shut."""
    raw = os.environ.get(TRUST_ENV_VAR)
    if raw is None:
        raw = value
    trust = (raw or DEFAULT_TRUST).strip().lower()
    if trust not in TRUST_LEVELS:
        raise ValueError(f"{TRUST_ENV_VAR}={trust!r} is invalid; expected "
                         f"{'|'.join(TRUST_LEVELS)}")
    return trust


def grant_path(plan_dir: str, stem: str) -> str:
    return os.path.join(plan_dir, stem + GRANT_SUFFIX)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_header_file(name: str, dirs) -> Optional[str]:
    """The file ``load_header`` would run (same search order and plain-file rule), or None."""
    for d in [str(d) for d in (dirs or []) if d]:
        path = os.path.join(d, name + ".py")
        if os.path.lexists(path):
            if os.path.islink(path) or not os.path.isfile(path):
                return None          # load_header will refuse it; no grant
            return path
    return None


def plan_trust_material(plan_src: str, header_dirs) -> dict:
    """What a grant covers: the plan text sha and the declared header's file sha
    (None without a header or file). ``header_name`` parses with ast."""
    from .. import plan_eval
    out = {"plan_sha256": _sha256_text(plan_src),
           "header": None, "header_sha256": None}
    try:
        name = plan_eval.header_name(plan_src)
    except Exception:
        return out                    # an unparsable plan fails later
    if not name:
        return out
    out["header"] = name
    path = _find_header_file(name, header_dirs)
    if path is not None:
        try:
            with open(path, encoding="utf-8") as f:
                out["header_sha256"] = _sha256_text(f.read())
        except OSError:
            pass
    return out


def read_grants(path: str) -> list:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(doc, dict) or doc.get("schema") != GRANT_SCHEMA:
        return []
    return [g for g in doc.get("grants") or [] if isinstance(g, dict)]


def grant_covers(grants: list, material: dict) -> bool:
    return any(g.get("plan_sha256") == material["plan_sha256"]
               and g.get("header_sha256") == material["header_sha256"]
               for g in grants)


def record_grant(plan_dir: str, stem: str, material: dict,
                 actor: str) -> dict:
    """Append one grant (newest last, capped) by atomic replace."""
    path = grant_path(plan_dir, stem)
    grants = read_grants(path)
    grant = {"plan_sha256": material["plan_sha256"],
             "header": material.get("header"),
             "header_sha256": material.get("header_sha256"),
             "granted_by": actor, "t": time.time()}
    grants = [g for g in grants
              if not (g.get("plan_sha256") == grant["plan_sha256"]
                      and g.get("header_sha256") == grant["header_sha256"])]
    grants.append(grant)
    doc = {"schema": GRANT_SCHEMA, "grants": grants[-_GRANT_MAX:]}
    # flushed: a person's trust decision, rare and not made again by anything
    atomic_write_json(path, doc, indent=1, sort_keys=True)
    return grant


def local_human_refusal(cfg, *, what: str, reserved: str,
                        hint: Optional[str] = None) -> Optional[dict]:
    """None for the local human on a genuine loopback connection, else the
    refusal (``reserved`` names what is reserved): a signed gateway header can
    name human:local but cannot forge the loopback fact."""
    actor = getattr(cfg, "actor", "unknown") or "unknown"
    if actor == "human:local" and getattr(cfg, "from_loopback", False):
        return None
    why = ("this request's principal is %r" % actor
           if actor != "human:local"
           else "this request did not arrive on a loopback connection")
    return {"ok": False, "stage": "trust",
            "error": f"{what}: {reserved} is reserved for the local-human "
                     f"principal on a loopback connection — {why}"
                     + (f"; {hint}" if hint else "")}


def principal_refusal(cfg, *, what: str) -> Optional[dict]:
    """Refusals no grant overrides, or None. A caller refused here may neither
    run local python nor write code it runs later (a python plan or header)."""
    refusal = local_human_refusal(cfg, what=what,
                                  reserved="local python execution",
                                  hint=_TOML_HINT)
    if refusal is not None:
        return dict(refusal, hint=AGENT_PLAN_HINT)
    if getattr(cfg, "trust_local_python", DEFAULT_TRUST) == "never":
        return {"ok": False, "stage": "trust",
                "error": f"{what}: trust.local_python=never — local python "
                         f"execution is disabled on this serve. Allow it with "
                         f"trust.local_python 'ask' or 'always' (the settings, "
                         f"as the loopback human, or {TRUST_ENV_VAR}), or "
                         f"write the plan as toml, which needs no trust"}
    return None


def require_local_python(cfg, *, what: str, plan_dir: Optional[str] = None,
                         stem: Optional[str] = None,
                         plan_src: Optional[str] = None,
                         header_dirs=None,
                         material: Optional[dict] = None) -> Optional[dict]:
    """None when local python may run, else the refusal, decided on the
    request principal and trust snapshots on ``cfg``. Pass ``material`` so the
    grant check and the evaluator hash the same read of plan and header."""
    refusal = principal_refusal(cfg, what=what)
    if refusal is not None:
        return refusal
    trust = getattr(cfg, "trust_local_python", DEFAULT_TRUST)
    if trust == "always":
        return None
    # ask: a per-plan grant beside the plan
    if plan_dir is None or stem is None or plan_src is None:
        return {"ok": False, "stage": "trust",
                "error": f"{what}: trust.local_python=ask supports per-plan "
                         f"grants only and {what} has no plan file to grant "
                         f"against — set trust.local_python=always, or "
                         f"{_TOML_HINT}"}
    if material is None:
        material = plan_trust_material(plan_src, header_dirs)
    if grant_covers(read_grants(grant_path(plan_dir, stem)), material):
        return None
    return {"ok": False, "stage": "trust",
            "error": f"{what}: trust.local_python=ask and this exact plan "
                     f"text is not granted yet — POST /api/plan_trust for "
                     f"this subject to grant it, then run again",
            "grant_required": {**material, "op": "plan_trust"}}
