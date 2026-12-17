"""The built-in default launch and the warning every reply that used it leads with."""
from __future__ import annotations

import contextvars
import json
from typing import Optional

from rsi_core.mathmode import MISMATCH_HEAD

from ... import stages


#: the launch a run takes when no layer names one (prepare_launch)
DEFAULT_GRID = (1, 1, 1)
DEFAULT_BLOCK = (32, 1, 1)



def made_up_sizes(cfg, name, plan) -> Optional[list]:
    """The placeholders recorded for the plan layer ``plan`` (a plan wire) while its text is still
    the saved generated default (plan_names.record_made_up), else None. Any edit changes the
    text's sha256 and clears it.
    Unknown (no cfg, no plan hash, an unreadable record) is None."""
    workdir = getattr(cfg, "workdir", None)
    pid_ = plan.get("plan_id") if isinstance(plan, dict) else None
    h = pid_.get("hash") if isinstance(pid_, dict) else None
    if not (isinstance(workdir, str) and workdir and isinstance(name, str) and name
            and isinstance(h, str) and h):
        return None
    from ..plan_names import made_up_placeholders, plan_owner
    return made_up_placeholders(workdir, plan_owner(cfg, name), h)


def still_from_plan(placeholders, dims, args_mode, set_args=(), signature=None) -> list:
    """The placeholders the launch still takes from the plan. grid and block count while
    ``dims`` (the dimensions the plan supplied) holds them. A scalar counts while the args
    come from the plan alone (``args_mode`` "plan"), or from the plan merged under the
    request's (``"merged"``) when the request set neither its name nor its index in
    ``set_args``; ``signature`` (a plan wire's ``[{param, name}]``) maps a name to its index.
    A request or a stored launch spec that set a value replaced the guess."""
    dims, set_args = set(dims or ()), {str(k) for k in set_args or ()}
    index = {str(r.get("name")): str(r.get("param")) for r in signature or ()
             if isinstance(r, dict) and r.get("name") is not None}

    def scalar_kept(p):
        if args_mode == "plan":
            return True
        return args_mode == "merged" and p not in set_args and index.get(p) not in set_args
    return [p for p in placeholders or ()
            if (p in dims if p in ("grid", "block") else scalar_kept(p))]


def _sets_value(entry) -> bool:
    """An args entry that states a scalar's value: {"value": …}, or a bare value. An empty
    entry or one with only {count} or {read_back} leaves the plan's guess in place."""
    return not isinstance(entry, dict) or "value" in entry


def _request_set_args(body_args, plan_args) -> set:
    """The arg keys a merged table holds with a value the plan's does not hold as it is: what
    the request set (merge_args_layers keeps the plan's entries a request leaves alone)."""
    b = body_args if isinstance(body_args, dict) else {}
    p = plan_args if isinstance(plan_args, dict) else {}
    return {str(k) for k, v in b.items() if _sets_value(v) and p.get(str(k), p.get(k)) != v}


def _made_up_block(name, function, grid, block, shmem, placeholders) -> dict:
    """The default_launch block of a launch whose plan still holds the generated made-up sizes."""
    what = ", ".join(str(p) for p in placeholders[:12]) or "its sizes"
    fn = function if isinstance(function, str) and function else "<function>"
    return {"grid": list(grid) if grid is not None else None,
            "block": list(block) if block is not None else None,
            "smem": shmem, "defaulted": [], "made_up": list(placeholders),
            "why": (f"this plan still has the sizes the plan generator made up ({what}): nothing "
                    "stated them, so the launch, the buffers and the values are guesses"),
            "fix": (f"set the sizes in the plan to the kernel's real launch and values: plan "
                    f"{{name: {json.dumps(str(name))[:120]}, function: {json.dumps(fn)[:120]}}} "
                    "shows it, and plan {name, function, source: \"<toml>\"} saves it")}


def default_launch_block(name, function, launch_from, body, grid, block, shmem, *,
                         has_plan=False, plan_pending=False,
                         layers: Optional[str] = None, cfg=None,
                         plan=None) -> Optional[dict]:
    """{grid, block, smem, defaulted, why, fix} if grid or block is the built-in default, else None.

    Decided on the value used, never the provenance label: a stored spec holding
    grid: null is labelled launch_spec and still runs the default. A kernel whose
    plan a restart lost once ran at grid 1 with ok: true unnoticed, so the reply
    leads with a warning (warning_first). plan_pending claims nothing. The lost-plan
    sentence needs ``cfg``, because only the store shows that a plan once existed.

    A launch the plan layer ``plan`` sized while its text is still the saved generated
    default warns too (``made_up`` names the placeholders, ``defaulted`` is empty): its sizes
    are as made up as the built-in default's."""
    if plan_pending:
        return None
    b = body if isinstance(body, dict) else {}
    which = [k for k in ("grid", "block") if b.get(k) is None]
    lf = launch_from if isinstance(launch_from, dict) else {}
    if not which:
        ph = made_up_sizes(cfg, name, plan) if layers is None else None
        if ph:
            src = str(lf.get("args") or "")
            pw = plan if isinstance(plan, dict) else {}
            ph = still_from_plan(
                ph, [k for k in ("grid", "block") if lf.get(k) == "plan"],
                "plan" if src == "plan" else "merged" if "plan" in src else None,
                _request_set_args(b.get("args"), pw.get("args")), pw.get("signature"))
        return _made_up_block(name, function, grid, block, shmem, ph) if ph else None
    reasons = []
    for k in which:
        src = lf.get(k)
        if layers is not None:
            reasons.append(f"{layers} set no {k}")
        elif src == "launch_spec":
            reasons.append(f"the stored launch spec holds {k}: null")
        elif src == "plan":
            reasons.append(f"the launch plan holds {k}: null")
        elif has_plan:
            reasons.append(f"the launch plan, the stored launch spec and this request set no {k}")
        else:
            reasons.append(f"no launch plan, no stored launch spec and nothing "
                           f"in this request set {k}")
    if b.get("shmem") is None:
        which.append("shmem")
    why = ("; ".join(reasons) + f", so it is the built-in default (grid "
           f"{list(DEFAULT_GRID)}, block {list(DEFAULT_BLOCK)}, shmem 0)")
    fn = function if isinstance(function, str) and function else "<function>"

    def short(v):  # a mangled symbol reaches 1800 bytes
        t = json.dumps(v)
        return t if len(t) <= 120 else t[:117] + '…"'
    fix = ("send grid and block (and shmem) with the request. Meant the "
           "default? Send them anyway and this warning goes"
           if layers is not None else
           f"plan {{name: {short(name)}, function: {short(fn)}, source: \"<toml>\"}} saves the "
           "launch (plan {name, function, comments: true} shows one to edit); or send it with the "
           "run: run {name, function, grid: [x, y, z], block: [x, y, z], shmem: <bytes>}. Meant "
           "the default? Send grid and block and this warning goes")
    return {
        "grid": list(grid) if grid is not None else b.get("grid"),
        "block": list(block) if block is not None else None,
        "smem": shmem, "defaulted": which, "why": why, "fix": fix}


def trace_default_launch(name, launches, kernels, explicit, launch_from, *,
                         has_plan=False, plan_pending=False, cfg=None,
                         plan=None) -> Optional[dict]:
    """A trace's default-launch block: kernels no layer sized, with the first one's geometry."""
    if plan_pending or not isinstance(launches, dict):
        return None
    hit, first = [], None
    for k in kernels or ():
        e = launches.get(k)
        if not isinstance(e, dict):
            continue
        took = set(e.get("inherited") or ()) | set(e.get("from_plan") or ()) | set(explicit or ())
        dims = [d for d in ("grid", "block") if d not in took]
        if dims:
            hit.append(k)
            if first is None:
                first = (e, dims)
    if first is None:
        return _trace_made_up(name, launches, kernels, explicit, cfg, plan)
    e, dims = first
    dl = default_launch_block(
        name, hit[0], launch_from, {d: (None if d in dims else e.get(d))
                                    for d in ("grid", "block")} | {"shmem": e.get("smem")},
        e.get("grid"), e.get("block"), e.get("smem", 0), has_plan=has_plan, cfg=cfg)
    if dl is not None:
        dl["kernels"] = hit[:32]
    return dl


def _trace_made_up(name, launches, kernels, explicit, cfg, plan) -> Optional[dict]:
    """A trace's made-up-sizes block: every kernel whose own plan (its ``plan_id``, else
    ``plan`` for the first kernel) is still the untouched generated text, the first one's
    geometry, and the placeholders of all of them."""
    hit, made_up, first = [], [], None
    for i, k in enumerate(kernels or ()):
        e = launches.get(k)
        if not isinstance(e, dict):
            continue
        wire = ({"plan_id": e["plan_id"]} if isinstance(e.get("plan_id"), dict)
                else plan if i == 0 else None)
        ph = made_up_sizes(cfg, name, wire)
        if not ph:
            continue
        took = set(e.get("from_plan") or ())
        # a dimension the request names is the request's, whatever the plan says
        ph = still_from_plan(
            ph, took - set(explicit or ()),
            "plan" if "args" in took else "merged" if e.get("args_over") == "plan" else None,
            [k for k, v in e["args_request"].items() if _sets_value(v)]
            if isinstance(e.get("args_request"), dict) else (), e.get("plan_signature"))
        if ph:
            hit.append(k)
            made_up += [p for p in ph if p not in made_up]
            first = first or e
    if first is None:
        return None
    dl = _made_up_block(name, hit[0], first.get("grid"), first.get("block"),
                        first.get("smem", 0), made_up)
    dl["kernels"] = hit[:32]
    return dl


def default_launch_warning(dl: dict, state: str = "ran") -> str:
    """The loud line a default launch leads with, never claiming anything ran. `state` is unused.
    It names the launch and its cause once, and the block's ``why`` and ``fix`` hold the rest."""
    side = (f" (the {dl['side']} side)" if isinstance(dl.get("side"), str) else "")
    ks = dl.get("kernels")
    who = (f", kernel(s) {', '.join(str(k)[:60] for k in ks[:4])}"
           + (f" and {len(ks) - 4} more" if len(ks) > 4 else "")
           if isinstance(ks, list) and ks else "")
    if isinstance(dl.get("made_up"), list):
        what = ", ".join(str(p) for p in dl["made_up"][:12]) or "its sizes"
        cause = f"the plan generator made up: {what}; set them in the plan"
    else:
        which = " and ".join(k for k in dl.get("defaulted", ()) if k != "shmem")
        cause = f"built-in default: no plan, stored launch or request set its {which}"
    return (f"DEFAULT LAUNCH{side}: grid {dl.get('grid')}, block {dl.get('block')}, "
            f"smem {dl.get('smem')}{who} ({cause}); default_launch has why and the fix")


# A refusal at one of these stages launched nothing.
_PRE_LAUNCH_STAGES = frozenset({
    "request", "resolve", "plan", "preflight", "mcp-config", "gpu-type",
    "capability", "integrity", "persist", "busy", "disabled", "unsupported",
    "page-side", "ktime-plan", "sass_trace-plan", "reference", "compile"})
_PREVIEW_STAGES = frozenset({"dry-run", "ktime-plan", "sass_trace-plan", "plan"})


def launch_state(payload) -> Optional[str]:
    """"ran", "would" (a preview), "pending", or None (refused before any launch). A trace
    refusal that carries ``kernels_done`` ran: those kernels launched before it."""
    if not isinstance(payload, dict):
        return None
    if payload.get("ok") is not True and payload.get("kernels_done"):
        return "ran"
    stage = payload.get("stage")
    if payload.get("ok") is True:
        if payload.get("pending"):
            return "pending"
        return ("would" if payload.get("dry_run") or payload.get("plan_only")
                or stage in _PREVIEW_STAGES else "ran")
    return None if stage in _PRE_LAUNCH_STAGES else "ran"


_NOTED_DL: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar(
    "kscope_default_launch", default=None)


def signal_default_launch(dl: Optional[dict]) -> None:
    """Tell the serve parent (nonce-tagged) so pending replies, run_status and timeouts carry it."""
    if dl is not None:
        stages.signal("default_launch", dl, tag=stages.current_tag())


_NOTED_LAUNCHED: "contextvars.ContextVar[Optional[bool]]" = contextvars.ContextVar(
    "kscope_default_launch_ran", default=None)


def renote_default_launch(dl: Optional[dict], launched: bool) -> None:
    """Replace the noted default launch, None included, and say whether anything launched: a
    trace that stopped names only the kernels that launched, and knows that better than its
    refusal's stage name (a trace reads its page-side echo after the run)."""
    _NOTED_DL.set(dl)
    _NOTED_LAUNCHED.set(launched)


def note_default_launch(dl: Optional[dict]) -> None:
    """Mark a capture verb's launch as the built-in default, for with_noted_default_launch."""
    if dl is not None:
        _NOTED_DL.set(dl)
        signal_default_launch(dl)


class with_noted_default_launch:
    """`fn` whose reply carries its noted default launch (a class: op tables pickle to workers)."""

    def __init__(self, fn):
        self.__wrapped__ = fn
        self.__name__ = getattr(fn, "__name__", "op")
        self.__doc__ = fn.__doc__
        # op_schemas.accepted_keys keeps the closed key set only for the op's own handler
        self.__module__ = getattr(fn, "__module__", __name__)

    def __call__(self, cfg, body):
        tok, tok_ran = _NOTED_DL.set(None), _NOTED_LAUNCHED.set(None)
        try:
            code, p = self.__wrapped__(cfg, body)
            dl, ran = _NOTED_DL.get(), _NOTED_LAUNCHED.get()
        finally:
            _NOTED_DL.reset(tok)
            _NOTED_LAUNCHED.reset(tok_ran)
        launched = launch_state(p) is not None if ran is None else ran
        if isinstance(dl, dict) and isinstance(p, dict) \
                and "default_launch" not in p and launched:
            p = warning_first(dict(p, default_launch=dl))
        return code, p


def _lead_with(payload: dict, line: str) -> dict:
    """``payload`` whose warning leads with ``line``, after a mismatch head when it has one."""
    had = payload.get("warning")
    return dict(payload, warning=(
        f"{had} Also: {line}" if isinstance(had, str) and had.startswith(MISMATCH_HEAD)
        else line + (f" Also: {had}" if isinstance(had, str) and had else "")))


def warning_first(payload):
    """`payload` with its warnings right after ok/stage, so a cut reply keeps them: the
    default_launch warning, then the smem_reach one (run/smem_reach.py) before it."""
    if not isinstance(payload, dict):
        return payload
    dl = payload.get("default_launch")
    if isinstance(dl, dict):
        had = payload.get("warning")
        if not (isinstance(had, str) and "DEFAULT LAUNCH" in had):
            payload = _lead_with(payload, default_launch_warning(dl, launch_state(payload) or "ran"))
    reach = payload.get("smem_reach")
    if isinstance(reach, dict) and isinstance(reach.get("warning"), str):
        had = payload.get("warning")
        if not (isinstance(had, str) and reach["warning"] in had):
            payload = _lead_with(payload, reach["warning"])
    if not payload.get("warning"):
        return payload
    out = {k: payload[k] for k in ("ok", "stage") if k in payload}
    out["warning"] = payload["warning"]
    out.update((k, v) for k, v in payload.items() if k not in out)
    return out


def hoist_default_launch(payload, run_payload):
    """An edit op's reply whose nested run used a default launch, its warning hoisted to the top."""
    dl = run_payload.get("default_launch") if isinstance(run_payload, dict) else None
    if not isinstance(dl, dict) or not isinstance(payload, dict):
        return payload
    return warning_first(dict(payload, default_launch=dl))
