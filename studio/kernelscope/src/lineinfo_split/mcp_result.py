"""Reading a run_cubin@1 result: the echoes a result must carry, readback decoding, failure
hints, provenance and dispatch diagnosis, plus the silicon prechecks a placement needs."""
from __future__ import annotations

import contextlib
import contextvars
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from kerneltools.run_echoes import bench_key_echo_refusal
from rsi_core import digest as _dg, wire as _wire

from . import kbox_client
from . import page_side as _page_side, saved_endpoint
from .kbox_client import KboxMcpError
from rsi_core.l2_policy import resolve_l2
from .abi import ELEM_BYTES
from .plan_eval import BENCH_MAX_LAUNCHES
from .sasspatch import RunResult, _run_refuse
from .mcp_seeds import _ELEM_SPEC, _expect_digest, _f32_from_bf16_bits, out_slot


def l2_start_state(wire: Optional[str]) -> str:
    """The state an item carrying ``l2_start: wire`` starts from: what its result must echo."""
    return "none" if wire is None else resolve_l2({"l2_start": wire})[0]


# The driver's read-back side each policy may produce (kernelbox.locality: 0 or 1 for a buffer
# on one domain, 2 for a stripe); ``any`` lets KernelBox pick one domain.
_PLACE_SIDES = {
    "side0": frozenset({0}),
    "side1": frozenset({1}),
    "stripe": frozenset({2}),
    "any": frozenset({0, 1}),
}

_SIDE_WORDS = {0: "side 0", 1: "side 1", 2: "striped across both"}


def cubin_sm_arch(cubin: bytes) -> Optional[str]:
    """``sm_NN`` from a cubin's ELF e_flags (as ``serve.run.cubin_arch`` reads it), or None."""
    if not isinstance(cubin, (bytes, bytearray)) or len(cubin) < 52 \
            or cubin[:4] != b"\x7fELF" or cubin[4] != 2:
        return None
    sm = (int.from_bytes(cubin[48:52], "little") >> 8) & 0xFF
    return f"sm_{sm}" if sm else None


def _place_arch_refusal(places, arch: Optional[str]) -> Optional[str]:
    """The refusal for a placement on a GPU with one locality domain; None for no placement or
    an unknown arch."""
    if not places or not arch:
        return None
    from rsi_core.arches import locality_refusal
    why = locality_refusal(arch)
    if not why:
        return None
    return (f"this plan places buffers on die sides ({', '.join(sorted(set(places)))}), but "
            f"{why}. Nothing ran: take 'places' out of the plan, or pick a B200/B300 GPU")


def placed_sides(args_spec) -> List[str]:
    """The ``place`` of every unpacked buffer row (a packed member rides its group's buffer)."""
    return [a["place"] for a in args_spec or ()
            if isinstance(a, dict) and a.get("kind") == "buffer"
            and a.get("place") and not isinstance(a.get("pack"), dict)]


def asks_the_silicon(args_spec) -> bool:
    """Does ``args_spec`` ask anything :func:`dispatch_arch_refusal` can refuse for an arch?"""
    return bool(placed_sides(args_spec) or _page_side.tables(args_spec))


def dispatch_arch_refusal(args_spec, arch: Optional[str]
                          ) -> Optional[Tuple[str, Optional[str]]]:
    """``(words, stage)`` when the cubin's arch cannot do what ``args_spec`` asks of the
    silicon (a placement with one locality domain, a page_side table with one L2 side), else None.
    Facts only, shared by :func:`build_run_item` and the serve's dry run."""
    why = _place_arch_refusal(placed_sides(args_spec), arch)
    if why is not None:
        return why, None
    why = _page_side.arch_refusal(args_spec, arch)
    if why is not None:
        return why, "page-side"
    return None


def place_precheck(placed_req: dict, *, arch: Optional[str] = None):
    """An early refusal string for a placement the GPU or boundary cannot do, or None.
    One locality domain on the cubin's arch is a fact and refuses first. The capability dict is only a
    hint (docs/KBOX_BOUNDARY.md §7 rule 3: it can read stale across a redeploy), so unknown
    dispatches and :func:`check_place_echo` decides."""
    if not placed_req:
        return None
    why = _place_arch_refusal(placed_req.values(), arch)
    if why:
        return why
    try:
        caps = kbox_client.capabilities() or {}
    except Exception:
        return None
    if not caps:
        return None
    if "run_cubin_place" not in caps:
        # an older server without the key may still have a new enough worker; the echo checks
        return None
    adv = caps.get("run_cubin_place")
    if not adv:
        return ("this boundary does not support per-buffer placement (capabilities."
                "run_cubin_place is empty): redeploy the kernelbox MCP server, or take 'places' "
                "out of the plan")
    want = sorted(set(placed_req.values()))
    unknown = [p for p in want if p not in set(adv)]
    if unknown:
        return (f"this boundary does not offer the placement {unknown} — it advertises {sorted(adv)}")
    return None


def check_exec_echo(res: dict, want: Optional[dict]) -> Optional[str]:
    """Verify the worker ran on the plan's ``[exec]`` SMs; a refusal string or None. ``want`` is
    ``{"domain", "supplemental", "sm_count"?, "coschedule"?, "cluster"?, "host_sm_count"?}`` from
    the item's exec_* keys, the plan's cluster and the count the host sized a grid of num_sms
    from. A KernelBox server that predates the key ignores it and runs on every SM, so a result
    without the block refuses. The granted count must be the asked sm_count and the host's count
    (exec_sm_count_mismatch otherwise), and a cluster must come back with a fit (``clusters``: the
    worker's cuOccupancyMaxActiveClusters inside the green context)."""
    if want is None:
        return None
    echo = res.get("exec_side")
    if not isinstance(echo, dict):
        return (f"the plan's [exec] asked for locality domain {want['domain']}, but the result carries "
                "no exec_side block, so nothing proves it ran on that domain's SMs (a KernelBox server "
                "that predates the key runs on the whole GPU); redeploy the kernelbox MCP server, or "
                "take [exec] out of the plan")
    if echo.get("domain") != want["domain"] or bool(echo.get("supplemental")) != want["supplemental"]:
        return (f"the plan's [exec] asked for locality domain {want['domain']}"
                f"{' with its supplemental SMs' if want['supplemental'] else ''}, but the result says it "
                f"ran on domain {echo.get('domain')!r} (supplemental {echo.get('supplemental')!r})")
    n = echo.get("sm_count")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return f"the result's exec_side block names no SM count ({n!r}); refusing an unknown state"
    asked = want.get("sm_count")
    if asked and (echo.get("sm_count_asked") != asked or n != asked):
        return (f"the plan's [exec] asked for sm_count {asked}, but the result says the split granted "
                f"{n} (asked {echo.get('sm_count_asked')!r}); set sm_count = {n} so the grid and the "
                "host agree")
    host = want.get("host_sm_count")
    if host is not None and n != host:
        return (f"the host sized the grid's num_sms as {host}, but the result says the split granted "
                f"{n} SMs, so the worker's grid and the buffers sized beside it disagree; set "
                f"sm_count = {n} in [exec] (exec_sm_count_mismatch)")
    if want.get("coschedule") and echo.get("coschedule") != want["coschedule"]:
        return (f"the plan's [exec] asked for coschedule {want['coschedule']}, but the result says "
                f"{echo.get('coschedule')!r}")
    cluster = want.get("cluster")
    fits = [f for f in echo.get("clusters") or () if isinstance(f, dict) and f.get("cluster") == cluster]
    if cluster and not any(isinstance(f.get("max_active_clusters"), int)
                           and not isinstance(f["max_active_clusters"], bool)
                           and f["max_active_clusters"] > 0 for f in fits):
        return (f"the plan's [exec] launches {'x'.join(map(str, cluster))} clusters, but the result's "
                f"exec_side block names no fit for them on the domain (clusters "
                f"{echo.get('clusters')!r}); refusing an unknown state")
    return None


def check_place_echo(res: dict, placed_req: dict):
    """Verify the worker really placed this item's buffers; a refusal string or None.
    The echo is the check (docs/KBOX_BOUNDARY.md §7 rule 2): a worker before protocol v5
    ignores ``place`` and answers ok. Every placed buffer is made on a CUDA locality domain
    (``placed_backend`` "locality") and carries the driver's own read-back of its side, which
    must match the policy; any other backend, a missing buffer or a wrong policy refuses."""
    if not placed_req:
        return None
    mlop = res.get("mlop")
    if not isinstance(mlop, dict):
        return ("this run placed buffers but the worker returned no 'mlop' provenance block: "
                "an older kernelbox worker (protocol < v5) ignores 'place', so the run would "
                "look placed while nothing was. Redeploy the kernelbox MCP server, or take "
                "'places' out of the plan")
    backend = mlop.get("placed_backend")
    if backend != "locality":
        return (f"buffer placement was requested but the worker says the buffers came from "
                f"{backend!r}, not a CUDA locality domain: refusing a placement nothing proves "
                "(redeploy the kernelbox MCP server, or take 'places' out of the plan)")
    placed = mlop.get("placed")
    if not isinstance(placed, list) or not placed:
        # `placed` is absent, never [], when nothing was placed
        return "buffer placement was requested but the worker echoed no placed buffers"
    got = {}
    for ent in placed:
        if not isinstance(ent, dict) or ent.get("kind") != "out":
            continue
        try:
            got[int(ent.get("index"))] = ent
        except (TypeError, ValueError):
            continue
    for oi, want in sorted(placed_req.items()):
        ent = got.get(oi)
        if ent is None:
            return (f"output {oi} asked for placement {want!r} but the worker's mlop echo does "
                    "not name it")
        if ent.get("place") != want:
            return (f"output {oi} asked for placement {want!r} but the worker placed it "
                    f"{ent.get('place')!r}")
        side = ent.get("side")
        # The driver's read-back, not the request echoed back: place="side0" with side=1 must
        # not pass, and neither may a policy this client does not know.
        want_sides = _PLACE_SIDES.get(want)
        if want_sides is None or side not in want_sides:
            return (f"output {oi} asked for placement {want!r} but the driver reports its pages "
                    f"on side {side!r} ({_SIDE_WORDS.get(side, 'an unknown verdict')})")
    return None


def check_seed_echo(res: dict, expects: List[dict]) -> Optional[str]:
    """The worker's per-output ``seeds`` echo against what was sent; None when consistent.
    Recipe and file seeds require an echo (a worker without the feature could not apply
    them); a measured page_side / side_hash table is held to its source only."""
    strict = ("pattern", "file", "artifact") + _page_side.FILLS
    need = any(e.get("source") in strict or "nonfinite" in e for e in expects)
    echo = res.get("seeds")
    if not isinstance(echo, list):
        if need:
            return ("the worker did not echo the seed forms it applied "
                    "(an older kernelbox without pattern/file seeds?) — "
                    "refusing to trust a run whose inputs cannot be confirmed")
        return None
    if len(echo) != len(expects):
        return (f"the worker echoed {len(echo)} seed entries for {len(expects)} outputs")
    for i, (got, exp) in enumerate(zip(echo, expects)):
        if "nonfinite" in exp:
            applied_nf = got.get("nonfinite") if isinstance(got, dict) else None
            want_nf = exp["nonfinite"]
            if not isinstance(applied_nf, dict) or any(
                    applied_nf.get(k) != v for k, v in want_nf.items()):
                return f"output[{i}]: the worker did not confirm the requested NaN and Inf injection"
            positions = applied_nf.get("positions")
            n = exp["nonfinite_elements"]
            if (not isinstance(positions, list) or len(positions) != min(n, want_nf["count"])
                    or any(isinstance(p, bool) or not isinstance(p, int) or not 0 <= p < n
                           for p in positions) or len(set(positions)) != len(positions)):
                return f"output[{i}]: the worker returned invalid NaN and Inf positions"
        src = exp.get("source")
        applied = got.get("source") if isinstance(got, dict) else got
        if isinstance(exp.get("measured_on"), dict) and applied == exp["measured_on"].get("fill"):
            # the worker measured its own chip's map in place of the one sent; the chip check
            # holds the result to it (smside_ops.check_maps)
            continue
        # with an echo present, a contradictory source is wrong for inline or zeros too
        if ((not isinstance(got, dict) or applied != src) if src in strict
                else isinstance(got, dict) and applied not in (src, None)):
            return f"output[{i}]: sent a {src} seed, the worker applied {applied!r}"
        if src == "artifact" and got.get("artifact") != exp.get("artifact"):
            # the handle pins the manifest, which pins each shard's sha256 the worker checked
            return (f"output[{i}]: sent artifact {str(exp.get('artifact'))[:16]}…, the worker "
                    f"bound {str(got.get('artifact'))[:16]}…")
        if src not in ("pattern", "file"):
            continue
        said = _dg.echo_digest(got)
        if exp.get("worker_built"):
            # no host digest to hold it to, but the worker must say what it wrote
            if said is None:
                return (f"output[{i}]: the worker built a {src} seed from its "
                        "recipe and echoed no digest (sha256) of the bytes it wrote")
            continue
        want = _expect_digest(exp)
        if said is None or said != want:
            return (f"output[{i}]: the worker's {src} seed bytes ("
                    f"{str(said)[:23]}…) are not the ones sent ({str(want)[:23]}…)")
    return None


def _worker_seed_disagreement(results: list, ctxs: list) -> Dict[int, str]:
    """``{run index: reason}`` for runs whose worker-built seeds disagree: one recipe echoed
    with two sha256s. The host holds no bytes for a worker-built fill, and ktime and the SASS
    trace compare runs that must see identical inputs, so a nondeterministic worker expansion
    must refuse. Absent or malformed echoes are left to :func:`check_seed_echo`."""
    seen: Dict[str, Dict[str, list]] = {}
    injected: dict = {}
    bad: Dict[int, str] = {}
    for idx, (res, (_k, _a, ctx)) in enumerate(zip(results, ctxs)):
        echo = res.get("seeds") if isinstance(res, dict) else None
        if not isinstance(echo, list) or ctx is None:
            continue
        for oi, exp in enumerate(ctx.get("seed_expects") or []):
            if "nonfinite" in exp and oi < len(echo) and isinstance(echo[oi], dict):
                nf = echo[oi].get("nonfinite")
                if isinstance(nf, dict) and isinstance(nf.get("positions"), list):
                    recipe = tuple(sorted(exp["nonfinite"].items())) + (("elements", exp["nonfinite_elements"]),)
                    pos = tuple(nf["positions"])
                    if recipe in injected and injected[recipe][1] != pos:
                        other = injected[recipe][0]
                        why = "the worker injected NaN and Inf at different positions for the same seed"
                        bad[idx] = bad[other] = why
                    else:
                        injected[recipe] = (idx, pos)
            if not exp.get("worker_built") or oi >= len(echo):
                continue
            sha = _dg.echo_digest(echo[oi])
            if isinstance(sha, str) and exp.get("recipe_key"):
                seen.setdefault(exp["recipe_key"], {}).setdefault(
                    sha, []).append((idx, exp.get("param")))
    for by_sha in seen.values():
        if len(by_sha) < 2:
            continue
        said = "; ".join(f"sha {sha[:16]}… in run(s) {sorted({i for i, _p in runs})}"
                         for sha, runs in sorted(by_sha.items()))
        for runs in by_sha.values():
            for idx, pi in runs:
                bad.setdefault(idx, (
                    f"the worker built param {pi}'s fill from one recipe into "
                    f"different bytes within this batch ({said}): its seed "
                    "expansion is not deterministic, so these runs did not see "
                    "the same inputs and nothing about them can be compared; "
                    "set KSCOPE_WORKER_SEED_MIN_BYTES=off to build the fill on this host instead"))
    return bad


# KernelBox c18's words for a role "input" output whose bytes changed in the first launch
_ROLE_INPUT_WROTE = re.compile(r"^outputs\[(\d+)\] has role input but ")


def role_input_written(res) -> List[Tuple[int, str]]:
    """``[(output index, words)]`` for each role "input" (const) output KernelBox saw change:
    the const reading was wrong. [] otherwise, including workers before c18."""
    ws = res.get("warnings") if isinstance(res, dict) else None
    out = []
    for w in ws if isinstance(ws, list) else ():
        m = _ROLE_INPUT_WROTE.match(w) if isinstance(w, str) else None
        if m:
            out.append((int(m.group(1)), w))
    return out


def _output_params(ctx) -> dict:
    """``{output index: [param index...]}`` of a built item's ctx."""
    out: dict = {}
    for pi, oi in ((ctx or {}).get("out_index") or {}).items():
        out.setdefault(out_slot(oi)[0], []).append(pi)
    return out


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _whole_buffer_sha(entry: dict) -> Optional[str]:
    """The worker's sha256 of an output's whole buffer, or None. A volume entry's
    ``sha256`` names its blob, which may be a prefix: then only ``full_sha256`` counts (two
    outputs equal in their readback window compared identical on the window's digest)."""
    if isinstance(entry.get("full_sha256"), str):
        return entry["full_sha256"]
    if entry.get("encoding") == "volume" and \
            entry.get("returned_bytes") != entry.get("nbytes"):
        return None
    sha = entry.get("sha256")
    return sha if isinstance(sha, str) else None


# Volume returns already paged home (mcp_exec.decode_results pages several at once): path -> bytes,
# or the exception its paging raised, raised here as a serial paging would have.
_PAGED: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("kscope_paged",
                                                                         default=None)


@contextlib.contextmanager
def paged(pages: dict):
    token = _PAGED.set(pages)
    try:
        yield
    finally:
        _PAGED.reset(token)


def paged_now() -> dict:
    """The volume returns paged home in the enclosing :func:`paged` block, path -> bytes (or the exception)."""
    return _PAGED.get() or {}


# What a pending run's finish op did with its batch's volume returns (serve/run_follow.py:op_sassrun_finish), which
# its follow job reads so it drops only the rest at KernelBox: ``deleted``, the returns it paged home, which a page
# deletes (delete_after), and ``published``, the head outputs' full buffers a run .h5 it published names, which the
# serve's fetch thread pages after the run (serve/h5_fetch.py).
_RETURNS_SEEN: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("kscope_returns_seen",
                                                                                default=None)


@contextlib.contextmanager
def noting_returns(seen: dict):
    """Note in ``seen`` (``{"deleted": set(), "published": set()}``) what becomes of volume returns in the block."""
    token = _RETURNS_SEEN.set(seen)
    try:
        yield seen
    finally:
        _RETURNS_SEEN.reset(token)


def note_return(kind: str, name: str) -> None:
    """Note volume return ``name`` as ``kind`` ("deleted" or "published") in the enclosing :func:`noting_returns`."""
    seen = _RETURNS_SEEN.get()
    if seen is not None:
        seen[kind].add(name)


def _decode_output(entry: dict) -> bytes:
    """One result output -> its bytes. A volume return is paged home through fetch_blob,
    sha-verified and deleted server-side (a one-shot return, not a cache)."""
    if entry.get("encoding") == "volume":
        path = entry.get("file")
        if not isinstance(path, str):
            raise KboxMcpError("mcp-tool", "a volume return without a file")
        raw = (_PAGED.get() or {}).get(path)
        if isinstance(raw, BaseException):
            raise raw
        if raw is None:
            raw = kbox_client.fetch_blob(path, sha256=entry.get("sha256"), delete_after=True)
            note_return("deleted", path)
        want = entry.get("returned_bytes")
        if isinstance(want, int) and want != len(raw):
            raise KboxMcpError("mcp-tool", f"{path}: paged {len(raw)} bytes, the worker wrote {want}")
        return raw
    if "data_released" in entry:
        # mcp_exec.release_decoded_bytes: decoded once already, into the RunResult
        raise KboxMcpError("mcp-tool", "this output's bytes were released once decoded; read them "
                           "from the RunResult")
    data = entry.get("data")
    if not data:
        return b""
    return _wire.decode_bytes(data, encoding=entry.get("encoding"))


# Worker errors whose message already states the cause, where a fault/hang guess would
# mislead; keyed by a substring of the worker's own text.
_SELF_EXPLAINING = (
    # kernelbox dev.WorkerStartError: the worker process never came up
    ("workerstarterror", " — this is the GPU service, not the kernel: its "
     "worker process did not start, so nothing ran. The message says "
     "whether a retry helps, and when."),
    # a REQUEST refusal: the payload was rejected before anything launched
    ("payload.", " — this is a REQUEST refusal, not a fault: the worker "
                 "rejected the payload before any launch. Nothing ran. If it names an "
                 "output count, the plan's pack groups were not applied — check that "
                 "the run resolved the plan (`launch_from` should read \"plan\", not \"unset\")."),
    # kernelbox dev.py: more buffers than MAX_BUFS, refused before launch
    ("worker layout has", " — this is a REQUEST refusal, not a fault: one "
     "launch carries at most that many buffers and nothing ran. A plan's "
     "pack groups share buffers; a trace runs unpacked."),
    # kernelbox seed_patterns.expand: the input bytes' digest disagrees
    ("rather than running on different bytes", " — this is a REQUEST "
     "refusal, not a fault: nothing ran. The bytes the worker built for an "
     "input hash differently from the ones the caller hashed, most often "
     "because the kernel's plan was evaluated under older fill rules and its "
     "saved <plan>.resolved.json carries the old sha: re-evaluate the plan."),
    ("timed out", " — the deadline is the WHOLE dispatch (gpu_task_timeout_s, "
     "default 120 s), not the kernel. Before assuming a hang: read "
     "GET /api/boundary -> server_status.gpu_queue. `waiting > 0` means you "
     "are queued behind other work; `waiting: 0` with a slow run means no "
     "GPU container was seen for it (Modal cold start or no capacity for that "
     "gpu_type, most likely) — try a cheap gpu_type to tell the two apart."),
)


# the worker's own watchdog words (kernelbox dev.py)
_WATCHDOG_FIRED = re.compile(r"timed out after\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)


def watchdog_fired_s(text) -> Optional[float]:
    """The seconds after which the worker's own watchdog fired, from its words, else None."""
    m = _WATCHDOG_FIRED.search(str(text or ""))
    return float(m.group(1)) if m else None


def person_limit_of(res) -> Optional[dict]:
    """KernelBox's echo on a person-tier caller's result of the limit that held its item
    (``person_limit``: limit_s, kind, call_s, clamped), or None where there is none."""
    limit = res.get("person_limit") if isinstance(res, dict) else None
    if not isinstance(limit, dict):
        return None
    s = limit.get("limit_s")
    return limit if isinstance(s, (int, float)) and not isinstance(s, bool) else None


#: How the person-limit words begin, which a record that keeps them looks for (ktime's hang capture).
PERSON_LIMIT_LEAD = "This shared machine limits "

# what each kind of person limit holds (kernelbox/mcp/sched.py _hold_person_launches, profile.py)
_PERSON_LIMIT_WHAT = {"launch": "a launch", "sanitizer": "a launch under compute-sanitizer",
                      "coredump": "a launch that writes a core dump", "call": "one GPU call",
                      "profile": "a profile"}


#: Whether this process's person is offered their own Modal GPU, which a person-limit failure then
#: names as another way on ("..., or run it on your Modal GPU, which has no such limit"). A person's
#: backend sets it at start from its root's answer (serve/personal_backend.py), before its op
#: workers fork; any other process leaves it False, because a person-tier caller runs only in a
#: person's backend. It lives here, below the serve, because the engines' words read it.
OWN_GPU_OFFERED_TO_PERSON = False


def person_limit_words(kind: str, limit_s: float, *, there: str, fix: str) -> str:
    """A person's words for a launch, a call or a profile that a shared machine's KernelBox cut at
    its person limit, with the number KernelBox echoed. A larger 'timeout' cannot lift it. Where
    this serve offers the person their own Modal GPU, which has no such limit, the words say so
    as another way on (``there``). ``fix`` is what the person can do here, always given."""
    words = (f"{PERSON_LIMIT_LEAD}{_PERSON_LIMIT_WHAT.get(kind, 'a launch')} to "
             f"{limit_s:g} seconds of GPU time, and this one needed longer, so it was stopped. "
             f"{fix[:1].upper()}{fix[1:]}")
    if OWN_GPU_OFFERED_TO_PERSON:
        words += f", or {there} on your Modal GPU, which has no such limit"
    return words + "."


def _watchdog_hint(text: str, envelope: Optional[dict], instrumented: bool,
                   person_limit: Optional[dict] = None) -> str:
    """The worker's per-launch watchdog stopped the kernel (not the dispatch deadline). A
    clamped watchdog is named, since a larger 'timeout' cannot lift it. The envelope's cap
    covers the whole dispatch, so this launch counts as clamped only when it fired at the
    cap. A person's item carries its own limit (``person_limit``): a cut at it is told in the
    person's words, and a cut below it never advises more than it."""
    hint = (" — the worker's per-launch watchdog stopped the kernel: it ran "
            "longer than the launch's eval timeout. Nothing faulted")
    fired = watchdog_fired_s(text)
    if person_limit is not None:
        limit = float(person_limit["limit_s"])
        # the worker prints one decimal
        if fired is not None and abs(fired - limit) <= 0.06:
            hint = " — " + person_limit_words(person_limit.get("kind"), limit, there="run it",
                                              fix="run a smaller launch (grid, dims)")
        else:
            hint += (f". Send a larger 'timeout' (seconds), up to the {limit:g} s this shared "
                     "machine allows, or run a smaller launch (grid, dims).")
        if instrumented:
            hint += (" An instrumented build runs slower than the kernel as built, so a kernel "
                     "near the limit can pass its base run and time out only when it is traced.")
        return hint
    cap = (envelope or {}).get("eval_timeout_cap_s")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)):
        cap = None
    # the worker prints one decimal
    if cap is not None and fired is not None and abs(fired - cap) <= 0.06:
        hint += (f". The boundary capped that watchdog at {cap:g} s for this "
                 "caller (an agent on its priority scheduler), whatever the "
                 "request asked, so a larger 'timeout' does not help: run a "
                 "smaller launch (grid, dims), or run it as a person")
    else:
        hint += (". Send a larger 'timeout' (seconds)"
                 + (f", up to the {cap:g} s the boundary allows this caller"
                    if cap is not None else "")
                 + ", or run a smaller launch (grid, dims)")
    if instrumented:
        hint += (". An instrumented build runs slower than the kernel as "
                 "built, so a kernel near the limit can pass its base run "
                 "and time out only when it is traced")
    return hint


# Worker-error text that reads as a real GPU fault, which compute-sanitizer can answer.
# Broad on purpose: a false positive costs one sentence of advice.
_FAULT_TOKENS = (
    "illegal_address", "illegal memory access", "misaligned", "invalid_address_space",
    "illegal_instruction", "hardware_stack", "invalid_pc", "launch_failed", "launch failure", "unspecified launch",
    "device-side assert", "assertion", "out_of_resources",
    "invalid __global__", "invalid __shared__", "invalid __local__",
)


def _sanitizer_finding(report) -> Optional[str]:
    """The hint for a failure the sanitizer explained, or None: the generic guesses (a trap,
    a non-cooperative grid.sync()) would send the reader past the cause."""
    if not isinstance(report, dict) or report.get("status") != "errors":
        return None
    faults = report.get("faults")
    first = faults[0] if isinstance(faults, list) and faults else None
    if not isinstance(first, dict) or not first.get("kind"):
        return None
    kind = str(first["kind"]).split(" at ")[0].rstrip()
    n = report.get("error_count")
    more = (f" ({n:,} errors)" if isinstance(n, int)
            and not isinstance(n, bool) and n > 1 else "")
    tool = report.get("sanitizer_tool") or "compute-sanitizer"
    return (f" — {tool} found the cause: {kind}{more}. sanitizer_headline "
            "places it (SASS instruction and source line); the sanitizer block has each fault")


# Worker-error text that only the kernel's own execution produces: a device exception (the twin
# of KernelBox's _cuda_hints.device_exception, which this side reaches only over MCP: CUDA codes
# 700, 710 and 714-719 by name, status or message) or the watchdog's hang. Narrow on purpose,
# unlike _FAULT_TOKENS: a match fails the kernel (kernel_failed).
#: the words before a bare CUDA error number that say it is one ("CUDA error: 700", "status=700");
#: _CUDA_CODE_PREFIX, CUDA's own words alone, for a number an HTTP status shares ("status 200")
_CUDA_WORDS = r"CUresult|cudaError(?:_t)?|CUDA\s+error"
_CODE_PREFIX = rf"\b(?:status|{_CUDA_WORDS})\s*[:=]?\s*\(?"
_CUDA_CODE_PREFIX = rf"\b(?:{_CUDA_WORDS})\s*[:=]?\s*\(?"
_KERNEL_FAULT = re.compile(
    r"\bCUDA_ERROR_(?:ILLEGAL_ADDRESS|ASSERT|HARDWARE_STACK_ERROR|ILLEGAL_INSTRUCTION"
    r"|MISALIGNED_ADDRESS|INVALID_ADDRESS_SPACE|INVALID_PC|LAUNCH_FAILED|LAUNCH_TIMEOUT)\b"
    r"|\bcudaError(?:IllegalAddress|Assert|HardwareStackError|IllegalInstruction"
    r"|MisalignedAddress|InvalidAddressSpace|InvalidPc|LaunchFailure|LaunchTimeout)\b"
    r"|an illegal memory access was encountered|\bmisaligned address\b"
    r"|an illegal instruction was encountered|\bhardware stack error\b"
    r"|invalid program counter|device-side assert triggered|unspecified launch failure"
    r"|operation not supported on global/shared address space"
    r"|the launch timed out and was terminated"
    r"|" + _CODE_PREFIX + r"(?:700|702|710|714|715|716|717|718|719)\b"
    r"|kernel execution timed out", re.IGNORECASE)


def _widen_f32(arr: np.ndarray) -> np.ndarray:
    """float32 values as float64, every NaN keeping its sign, payload and quiet bit: a hardware
    cast quiets a signalling NaN, which would make two different NaNs read alike (the window's
    bit-identity, serve/run/verdict.py)."""
    with np.errstate(invalid="ignore"):
        out = arr.astype(np.float64)
    nan = np.isnan(arr)
    if nan.any():
        bits = np.ascontiguousarray(arr).view(np.uint32)[nan].astype(np.uint64)
        out.view(np.uint64)[nan] = (((bits >> np.uint64(31)) << np.uint64(63))
                                    | (np.uint64(0x7FF) << np.uint64(52))
                                    | ((bits & np.uint64(0x7FFFFF)) << np.uint64(29)))
    return out


def run_timed_out(res) -> bool:
    """Whether a worker result (or a refusal's detail) is a timeout of the kernel's RUN, by the
    session's watchdog or the worker's own deadline: a hang or a slow kernel, never a fault the
    worker saw."""
    return (isinstance(res, dict) and res.get("error_type") == "WorkerTimeoutError"
            and res.get("worker_request") == "RUN")


def kernel_failed(res) -> bool:
    """Whether a worker result shows that the kernel's own run failed: a device exception or a
    hang (``_KERNEL_FAULT``). Anything else ran nothing of the kernel or proves nothing about
    it: an infrastructure envelope (it names an ``error_code``), a refused payload, an
    allocation that failed before the launch, a provenance refusal after a good run."""
    if not isinstance(res, dict) or res.get("ok") is not False or res.get("error_code"):
        return False
    why = res.get("error")
    message = str((why.get("message") if isinstance(why, dict) else why) or "")
    if res.get("error_type") == "WorkerTimeoutError" or message.startswith("WorkerTimeoutError:"):
        # Older workers used the kernel-hang wording for setup too. Only the emitted
        # request identity proves this watchdog expired during the kernel's RUN.
        return res.get("worker_request") == "RUN"
    return bool(_KERNEL_FAULT.search(message))


def _failure_hint(why, *, asked_sanitizer: bool = False,
                  cooperative: bool = False,
                  instrumented: bool = False,
                  envelope: Optional[dict] = None,
                  sanitizer: Optional[dict] = None,
                  person_limit: Optional[dict] = None) -> str:
    """The explanation to append to a worker failure, or "". The generic "faulted, hung, or
    does not load" guess is offered only when nothing better is known (a rejected payload, an
    unplaced dispatch, an oversized cooperative grid and a trap all state their cause).
    ``envelope`` says whether the boundary clamped the watchdog, and ``person_limit`` (a
    person-tier caller's result's, :func:`person_limit_of`) what limit held the item; a
    ``sanitizer`` report that names errors is the hint."""
    # a worker error may be the structured {"type", "message"} form: match on the message
    text = why.get("message") if isinstance(why, dict) else why
    low = str(text or "").lower()
    found = _sanitizer_finding(sanitizer) if asked_sanitizer else None
    if found is not None:
        return found
    if "kernel execution timed out" in low:
        return _watchdog_hint(str(text or ""), envelope, instrumented, person_limit)
    for needle, hint in _SELF_EXPLAINING:
        if needle in low:
            return hint
    if "cooperative_launch_too_large" in low:
        # the driver refused the launch: nothing ran
        return (" — every block of a cooperative grid must be resident at "
                "once, and this grid has more blocks than the GPU holds for "
                "this kernel (its registers, shared memory and block size "
                "set how many fit on one SM). Nothing ran. Launch fewer "
                "blocks (grid = \"num_sms\" is one per SM)"
                + (". An instrumented build uses more registers than the "
                   "kernel as built, so a grid sized to fill the GPU can "
                   "stop fitting only when it is traced" if instrumented
                   else ""))
    if "launch_failed" in low or _LAUNCH_FAILED.search(low):
        # 719: a device-side exception, most often a trap
        hint = (" — the kernel stopped on a device-side exception, most "
                "often a trap (`__trap()` or `asm(\"trap;\")` reached)")
        if not cooperative:
            hint += (". A cooperative-groups grid.sync() traps the same way "
                     "in a launch that is not cooperative: if this kernel "
                     "grid-syncs, set `cooperative = true` in its plan")
        if instrumented:
            hint += (". An instrumented build runs slower than the kernel as "
                     "built, so a kernel that relies on timing between "
                     "blocks instead of synchronization can reach a trap only when it is traced")
    elif "cuda_error_assert" in low or _ASSERT.search(low):
        # 710: the kernel's own assert() refused this launch (llm.c
        # matmul_backward_bias_kernel8/9 under a defaulted block)
        hint = (" — a device-side assert() failed: the kernel's own check "
                "refused this launch, its dims or its inputs. Under a "
                "defaulted launch that is most often the block or the grid, "
                "which the kernel's plan names (plan {name, function} shows it)")
    else:
        hint = _fault_or_load_hint(low, instrumented)
    if (any(tok in low for tok in _FAULT_TOKENS) or device_fault(low) is not None
            or _LAUNCH_FAILED.search(low)):
        # compute-sanitizer answers a fault, unless the request already asked for it
        if not asked_sanitizer:
            hint += (". To see WHAT it touched, run it again with "
                     "run {name, function, sanitize: true} (HTTP: POST "
                     "/api/sassrun; the \"debug the fault\" button): "
                     "compute-sanitizer names the access, the thread and the "
                     "address, and the answer comes back with the SASS "
                     "instruction and source line it faulted on")
        # the next step when that does not settle it: where each warp was
        hint += ". " + FAULT_NEXT_STEPS
    return hint


def _cuda_error(enum: str, runtime: str, message: str, code: Optional[int] = None,
                prefix: str = _CODE_PREFIX) -> "re.Pattern":
    """One CUDA error by its driver name, its runtime name, the CUDA message, or its number after
    a word that says it is one (``prefix``), the spellings _KERNEL_FAULT knows: never a bare
    word or number another error's text may hold."""
    number = rf"|{prefix}{code}\b" if code is not None else ""
    pattern = re.compile(rf"\bCUDA_ERROR_{enum}\b|\bcudaError{runtime}\b|{message}{number}",
                         re.IGNORECASE)
    _CUDA_ERRORS[enum] = pattern
    return pattern


_CUDA_ERRORS: dict = {}     # every pattern _cuda_error built, by its driver name


def _names_cuda_error(why, enum: str) -> bool:
    """Whether ``why`` names CUDA's error ``enum`` ("ILLEGAL_ADDRESS": its driver name without
    CUDA_ERROR_) in any spelling :func:`_cuda_error` knows, for a caller with words of its own per
    error (sasstrace/runner.instrumented_failure_words)."""
    return bool(_CUDA_ERRORS[enum].search(str(why or "")))


# CUDA's device faults, each with what the GPU saw. The GPU stopped the code that ran at one of
# its instructions, so a fault is neither a hang (the watchdog names itself: _watchdog_hint) nor a
# cubin that did not load (_LOAD_FAILURES): its hint names the fault instead of guessing among the
# three.
_DEVICE_FAULTS = (
    (_cuda_error("ILLEGAL_ADDRESS", "IllegalAddress", r"an illegal memory access was encountered",
                 700),
     "an instruction read or wrote an address that is not mapped"),
    (_cuda_error("MISALIGNED_ADDRESS", "MisalignedAddress", r"\bmisaligned address\b", 716),
     "an instruction accessed an address not aligned to its width"),
    (_cuda_error("INVALID_ADDRESS_SPACE", "InvalidAddressSpace",
                 r"operation not supported on global/shared address space", 717),
     "an instruction used an address of the wrong memory space"),
    (_cuda_error("ILLEGAL_INSTRUCTION", "IllegalInstruction",
                 r"an illegal instruction was encountered", 715),
     "the GPU refused one of its instructions"),
    (_cuda_error("INVALID_PC", "InvalidPc", r"invalid program counter", 718),
     "it jumped to an address that holds no instruction"),
    (_cuda_error("HARDWARE_STACK_ERROR", "HardwareStackError", r"\bhardware stack error\b", 714),
     "its call stack overflowed"),
)
# CUDA's words for a cubin that does not load on the GPU it was sent to: nothing of it ran. A
# number counts only after CUDA's own words, since "status 200" is an HTTP reply's words as well
# as CUDA_ERROR_INVALID_IMAGE's.
_LOAD_FAILURES = (
    _cuda_error("NO_BINARY_FOR_GPU", "NoKernelImageForDevice", r"no kernel image is available",
                209, _CUDA_CODE_PREFIX),
    _cuda_error("INVALID_IMAGE", "InvalidKernelImage", r"device kernel image is invalid",
                200, _CUDA_CODE_PREFIX),
    _cuda_error("INVALID_PTX", "InvalidPtx", r"a PTX JIT compilation failed", 218, _CUDA_CODE_PREFIX),
    _cuda_error("UNSUPPORTED_PTX_VERSION", "UnsupportedPtxVersion",
                r"the provided PTX was compiled with an unsupported toolchain", 222, _CUDA_CODE_PREFIX),
)


# CUDA's words for a GPU with too little free memory: a context, a buffer or a worker's scratch
# could not be allocated. A host's MemoryError is not one.
_OUT_OF_MEMORY = _cuda_error("OUT_OF_MEMORY", "MemoryAllocation", r"\bCUDA out of memory\b", 2,
                             _CUDA_CODE_PREFIX)


# The two device exceptions _failure_hint answers in branches of their own, by every spelling:
# a launch stopped by a trap or an exception (719), and the kernel's own assert() (710).
_LAUNCH_FAILED = _cuda_error("LAUNCH_FAILED", "LaunchFailure", r"unspecified launch failure", 719)
_ASSERT = _cuda_error("ASSERT", "Assert", r"device-side assert triggered", 710)


def device_fault(why) -> Optional[str]:
    """What the GPU saw when the worker error ``why`` names a device fault, else None."""
    text = str(why or "")
    for pattern, what in _DEVICE_FAULTS:
        if pattern.search(text):
            return what
    return None


def device_exception(why) -> Optional[str]:
    """What the GPU saw when ``why`` names any device exception that stopped the kernel: a fault
    (:func:`device_fault`), a trap or other exception (719) or a failed assert() (710), else None.
    An instrumented leg that stops so after a clean base run is ktime's failure (ktime/output_gate.py
    leg_failure)."""
    what = device_fault(why)
    if what is not None:
        return what
    return _STOP_WORDS.get(_device_stop(why))


_STOP_WORDS = {"trap": "it stopped on a device-side exception, most often a trap",
               "assert": "a device-side assert() failed"}


def _device_stop(why) -> Optional[str]:
    """"trap" (719) or "assert" (710) when ``why`` names an exception that stopped the kernel
    and no fault (:func:`device_fault` comes first, as in :func:`device_exception`), else None.
    ktime words these as "stopped", not "faulted"."""
    if device_fault(why) is not None:
        return None
    text = str(why or "")
    if _LAUNCH_FAILED.search(text):
        return "trap"
    if _ASSERT.search(text):
        return "assert"
    return None


def _fault_or_load_hint(low: str, instrumented: bool) -> str:
    """The hint for a worker error that names a device fault or a load failure, else the old
    three-way guess, which is left only for an error that names neither."""
    what = device_fault(low)
    if what is not None:
        whose = "the instrumented copy of the kernel" if instrumented else "the kernel"
        return f" — {whose}{_FAULTED}: {what}"
    if _OUT_OF_MEMORY.search(low):
        return (" — the GPU ran out of memory: other programs on it, or this server's idle "
                "workers, may hold it (nvidia-smi lists them). Free GPU memory and run again")
    if any(p.search(low) for p in _LOAD_FAILURES):
        return (" — the cubin does not load on the selected GPU, so nothing ran: check the "
                "gpu_type against the cubin's arch")
    return (" — the kernel faulted, hung (worker watchdog), or the cubin "
            "does not load on the selected GPU (check the gpu_type/arch against the cubin's arch)")


_FAULTED = " faulted on the GPU"
#: what a plain Run's fault says of the code that ran: a Run sends the kernel's own cubin
PLAIN_RUN_NOTE = " (your kernel's own cubin, no instrumented copy)"


def plain_run_words(reason):
    """A plain Run's failure ``reason`` with PLAIN_RUN_NOTE in its fault hint, so a fault is not
    read as the Warp timeline's; any other reason as it is."""
    head = " — the kernel" + _FAULTED
    if not isinstance(reason, str) or PLAIN_RUN_NOTE in reason or head + ":" not in reason:
        return reason
    return reason.replace(head + ":", head + PLAIN_RUN_NOTE + ":", 1)


# a fault hint's next steps after compute-sanitizer
FAULT_NEXT_STEPS = (
    "If the cause is still unclear: put __mark__(\"name\") at the warps' state "
    "changes and run ktime {name, function, capture_mode: \"probe\"}: a "
    "faulted launch returns each warp's last mark and the marks it never "
    "reached; or rerun the launch with KernelBox's coredump: true (where "
    "server_status lists run_cubin_coredump) for the faulting kernel, PC, SASS row and thread")


def sanitizer_echo(res, ctx, *, dispatched: bool = True) -> Optional[dict]:
    """The compute-sanitizer report for one result, None when not asked, or a named absence:
    an older server drops the unknown key, and "no faults" must never look like "never ran"."""
    asked = (ctx or {}).get("sanitizer")
    if not asked:
        return None
    block = res.get("sanitizer") if isinstance(res, dict) else None
    if isinstance(block, dict):
        return block
    base = {"tool": "compute-sanitizer",
            "sanitizer_tool": asked.get("tool", "memcheck"),
            "error_count": None, "faults": []}
    if not dispatched:
        # nothing reached a GPU, so blaming the server would mislead
        return dict(base, status="not_run",
                    note="nothing was dispatched, so the sanitizer never ran — the refusal above "
                         "says why.")
    return dict(base, status="unsupported",
                note="this kernelbox MCP server ignored the sanitizer request (check server_status."
                     "capabilities.run_cubin_sanitizer and redeploy it): the kernel ran UNSANITIZED, "
                     "so nothing here is evidence that it is clean.")


def decode_salvage(res: dict, args_spec: List[dict], ctx: dict) -> Optional[dict]:
    """A hang's or fault's ``salvage`` block (kbox_help("salvage")) -> ``{"trigger",
    "error"?, "timeout_s", "snapshots": [{"phase", "t_s", "buffers": {param: bytes}}],
    "errors"?}`` for the asked params, or None. Never raises: an undecodable snapshot is
    named under ``errors``."""
    block = res.get("salvage") if isinstance(res, dict) else None
    params = (ctx or {}).get("salvage_params")
    if not isinstance(block, dict) or not params:
        return None
    out = {"trigger": block.get("trigger") or "watchdog",
           "timeout_s": block.get("timeout_s"), "snapshots": [],
           "errors": list(block.get("errors") or [])}
    if block.get("error"):
        out["error"] = str(block["error"])
    for k, snap in enumerate(block.get("snapshots") or []):
        try:
            entries = {int(e["index"]): e for e in snap.get("outputs") or []}
            raws = {}
            bufs = {}
            for pi in params:
                oi = ctx["out_index"][pi]
                bi, off = out_slot(oi)
                if bi not in raws:
                    raws[bi] = _decode_output(entries[bi])
                raw = raws[bi]
                if isinstance(oi, tuple):
                    a = args_spec[pi]
                    end = off + int(a["count"]) * ELEM_BYTES[a["elem"]]
                    if len(raw) < end:
                        # a slice past the returned bytes is never a valid read
                        raise ValueError(
                            f"param {pi}: its packed member needs bytes "
                            f"{off}..{end} of the buffer, the read returned {len(raw)}")
                    raw = raw[off:end]
                bufs[pi] = bytes(raw)
            out["snapshots"].append({"phase": snap.get("phase"),
                                     "t_s": snap.get("t_s"), "buffers": bufs})
        except Exception as e:                          # reported below
            out["errors"].append(f"snapshot {k}: {type(e).__name__}: {e}")
    if not out["errors"]:
        del out["errors"]
    return out


class _Refusal(Exception):
    """A result read refused: ``result`` is the RunResult to return."""

    def __init__(self, result: RunResult):
        super().__init__(result.reason)
        self.result = result


def result_to_runresult(res: dict, kernel_name: str, args_spec: List[dict],
                        ctx: dict, drop_volume: Optional[list] = None,
                        raw_params=()) -> RunResult:
    """One run_cubin@1 result -> the sassrun RunResult. With a ``drop_volume`` list the caller
    will not read the outputs: volume returns are not paged home but listed for deletion.
    ``raw_params``: params whose output carries ``raw`` (the read-back bytes) instead of a
    ``values`` list."""
    reader = _ResultReader(res, kernel_name, args_spec, ctx, raw_params)
    try:
        return reader.read(drop_volume)
    except _Refusal as refused:
        return refused.result


def reads_outputs(res: dict) -> bool:
    """Does a result's reading reach its outputs? An ok run does; so do a failed expected compare
    (ok=false with outputs, a compare block, no error) and a withheld benchmark (the check launch
    after timing did not reproduce the outputs): results, not execution failures."""
    answered = isinstance(res.get("outputs"), list) and not res.get("error")
    return (res.get("ok") is True or answered and (isinstance(res.get("compare"), dict)
                                                   or res.get("benchmark_withheld") is True))


class _ResultReader:
    """Reads one result against the ctx its item was built with: failure, identity, echoes,
    then readback. Every refusal names the artifact's cubin (and the injected one)."""

    def __init__(self, res: dict, kernel_name: str, args_spec: List[dict], ctx: dict,
                 raw_params=()):
        self.res, self.kernel, self.spec, self.ctx = res, kernel_name, args_spec, ctx
        self.raw_params = frozenset(raw_params or ())
        self.cubin_sha = ctx["cubin_sha256"]
        # the run's identity is the artifact's cubin; a cluster injection loaded other bytes
        self.source_sha = ctx.get("source_cubin_sha256") or self.cubin_sha

    def stamp(self, r: RunResult) -> RunResult:
        r.cubin_sha256 = self.source_sha
        r.readback_storage = self.ctx.get("readback_storage")
        if self.ctx.get("cluster_injected"):
            r.dispatched_cubin_sha256 = self.cubin_sha
            r.cluster_injected = dict(self.ctx["cluster_injected"])
        return r

    def refusal(self, reason: str, **detail) -> RunResult:
        return self.stamp(_run_refuse(self.kernel, reason, backend="kernelbox-mcp", **detail))

    def refuse(self, reason: str, **detail):
        raise _Refusal(self.refusal(reason, **detail))

    def read(self, drop_volume: Optional[list]) -> RunResult:
        res, ctx = self.res, self.ctx
        withheld = (isinstance(res.get("outputs"), list) and not res.get("error")
                    and res.get("benchmark_withheld") is True)
        if not reads_outputs(res):
            return self.failure()
        worker_sha = self.kernel_identity()
        outs = res.get("outputs") or []
        # pack groups share an output entry
        want = ctx.get("n_outputs") or len(ctx["buf_params"])
        if len(outs) != want:
            self.refuse(f"kernelbox-mcp returned {len(outs)} outputs, expected {want}")
        echo = _echo_refusal(res, ctx)
        if echo is not None:
            reason, stage = echo
            self.refuse(reason, stage=stage)
        outputs = self.readback(outs, drop_volume)
        # an "auto" GPU count ran on as many GPUs as the worker echoed (_echo_refusal checked it), or on the
        # count the runner resolved it to before the launch (multi_gpu = false makes it 1), which the launch
        # key holds (timing_verdict.launch_key). ctx's count is the resolved one: a num_gpu argument
        # makes a launch "auto" without the plan saying so.
        ran_on = ({"gpu_count_echo": res["multi_gpu"]["count"]} if ctx.get("gpu_count") == "auto"
                  else {"gpu_count_echo": ctx.get("gpu_count", 1)}
                  if (ctx.get("launch") or {}).get("gpu_count") == "auto" else {})
        rr = RunResult(ok=True, code="RAN", kernel=self.kernel,
                       launch=dict(ctx["launch"], **ran_on,
                                   **({"launch_attrs_echo": res["launch_attrs"]}
                                      if ctx.get("launch_attrs") else {})),
                       cubin_sha256=self.cubin_sha,
                       worker_cubin_sha256=worker_sha,
                       outputs=outputs, pre_launch=self.pre_launch_record(outs),
                       per_gpu=(self.per_gpu_readback(len(outs), drop_volume)
                                if ctx.get("per_gpu_rb") is not None else None))
        if withheld:
            b = res.get("benchmark") if isinstance(res.get("benchmark"), dict) else {}
            rr.detail["timings_withheld"] = str(
                b.get("withheld") or "the server withheld the benchmark")
            if isinstance(b.get("verify"), dict):
                rr.detail["benchmark_verify"] = b["verify"]
        self.stamp(rr)
        rr.stdout = logs_to_stdout(res)
        return rr

    def failure(self) -> RunResult:
        """A launch that failed: the worker's words with the best hint, its salvage when
        verified, and what it printed before it failed (a failed assert's own message)."""
        res, ctx = self.res, self.ctx or {}
        ps_why = _page_side.refusal_of(res)
        if ps_why is not None:
            # the evaluator refused the tables before the first launch
            return self.refusal(ps_why, stage="page-side", gpu=res.get("gpu"))
        why = res.get("error") or "kernelbox-mcp execution failed"
        hint = _failure_hint(why,
                             asked_sanitizer=bool(ctx.get("sanitizer")),
                             cooperative=bool(ctx.get("cooperative")),
                             envelope=res.get("_envelope"),
                             sanitizer=res.get("sanitizer"),
                             person_limit=person_limit_of(res))
        # worker_error keeps the worker's words apart from the hint; an infrastructure
        # failure names its code and whether a retry helps
        infra = {k: res[k] for k in ("error_code", "retryable", "retry_after_s", "worker_spawn_s")
                 if res.get(k) is not None}
        # the worker request a watchdog fired in, which kernel_failed needs to call a timeout a hang
        if isinstance(res.get("worker_request"), str):
            infra["worker_request"] = res["worker_request"]
        r = self.refusal(f"{why}{hint}", error_type=res.get("error_type"),
                         mode=res.get("mode"), gpu=res.get("gpu"),
                         worker_error=str(why.get("message")
                                          if isinstance(why, dict) else why),
                         **infra)
        # a salvaged hang counts only when the tables it was handed are confirmed
        ps_req = ctx.get("page_side")
        ps_bad = (_page_side.check_result(res, ps_req, hang=True)
                  if ps_req and res.get("salvage") is not None else None)
        if ps_bad is not None:
            return self.refusal(f"{why}{hint} — and the salvage is withheld: {ps_bad}",
                                stage="page-side", gpu=res.get("gpu"))
        r.salvage = decode_salvage(res, self.spec, self.ctx)
        r.stdout = logs_to_stdout(res)
        return r

    def kernel_identity(self) -> Optional[str]:
        """The worker session's cubin sha: the plan's kernel, then the pre-phase's (bench.pre),
        the warm kernel and the pre-launch kernel, each the one submitted. None from a worker
        that lists none."""
        if "kernels" not in self.res:
            return None
        kernels = self.res["kernels"]
        pre = self.ctx.get("pre_launch") or {}
        want = [(self.kernel, self.cubin_sha)] + (
            [tuple(self.ctx["pre_kernel"])] if self.ctx.get("pre_kernel") else []) + (
            [tuple(self.ctx["warm_kernel"])] if self.ctx.get("warm_kernel") else []) + (
            [tuple(pre["kernel"])] if pre.get("kernel") else [])
        if (not isinstance(kernels, list) or len(kernels) != len(want)
                or not all(isinstance(k, dict)
                           and (k.get("function"), k.get("cubin_sha256")) == w
                           for k, w in zip(kernels, want))):
            self.refuse("worker session cubin identity differs from the submitted kernel",
                        stage="kernel-identity")
        return kernels[0]["cubin_sha256"]

    def readback(self, outs: list, drop_volume: Optional[list], *,
                 whole_buffer: bool = True, rb_of: Optional[dict] = None) -> List[Optional[dict]]:
        """Per args_spec position: None, or the values read back and what the worker kept of
        the whole buffer (not with ``whole_buffer`` false: a GPU's copy keeps no digest or full
        store). ``rb_of`` ({param: elements}) sizes a GPU's copies instead of each read_back.
        Each output is decoded once (volume returns are delete-after-read)."""
        outputs: List[Optional[dict]] = [None] * len(self.spec)
        decoded: dict = {}
        for pi in self.ctx["buf_params"]:
            a = self.spec[pi]
            rb = int(a.get("read_back", 0)) if rb_of is None else int(rb_of.get(pi, 0))
            if rb <= 0:
                continue
            oi = self.ctx["out_index"][pi]
            bi, _off = out_slot(oi)
            entry = outs[bi]
            if (drop_volume is not None and isinstance(entry, dict)
                    and entry.get("encoding") == "volume"
                    and isinstance(entry.get("file"), str)):
                if bi not in decoded:
                    decoded[bi] = None
                    drop_volume.append((entry["file"], int(entry.get("returned_bytes") or 0)))
                continue
            raw = pi in self.raw_params
            got = self.values(pi, a, oi, entry, decoded, rb, raw)
            outputs[pi] = {"elem": a["elem"], "count": a["count"], "read_back": rb,
                           ("raw" if raw else "values"): got}
            if not whole_buffer:
                continue
            storage = self.ctx.get("readback_storage")
            if isinstance(oi, tuple):
                # A group's head/full reference names the whole group, so a member carries
                # none; a readback short of the buffer under full storage is flagged.
                if _short_of_full(a, rb, storage):
                    outputs[pi].update(full_truncated=True, full_elements=rb)
                continue
            outputs[pi].update(_whole_buffer_facts(a, entry, rb, storage))
        return outputs

    def per_gpu_readback(self, n_outs: int, drop_volume: Optional[list]) -> List[dict]:
        """Every GPU's copies, decoded as :meth:`readback` decodes GPU zero's: one
        ``{"gpu", "outputs"}`` per GPU, ``outputs`` per args_spec position (None, or the values
        read back and ``captured``, before or after the first launch). A result that does not
        carry them refuses, as an echo would: an older worker ignores nothing here, but a
        rolled-back server can still answer without them."""
        blocks = self.res.get("per_gpu")
        echo = self.res.get("multi_gpu")
        count = echo.get("count") if isinstance(echo, dict) else None
        if (not isinstance(blocks, list) or type(count) is not int or len(blocks) != count
                or not all(isinstance(b, dict) and b.get("gpu") == g
                           and isinstance(b.get("outputs"), list)
                           and len(b["outputs"]) == n_outs
                           for g, b in enumerate(blocks))):
            self.refuse("the worker did not return every GPU's copies as asked (per_gpu_readback): "
                        "redeploy the kernelbox MCP server, or untick \"Save every GPU's inputs "
                        "and outputs\" (h5_every_gpu)", stage="per-gpu-echo")
        out = []
        for b in blocks:
            got = self.readback(b["outputs"], drop_volume, whole_buffer=False,
                                rb_of=self.ctx.get("per_gpu_rb"))
            for pi in self.ctx["buf_params"]:
                if got[pi] is None:
                    continue
                bi, _off = out_slot(self.ctx["out_index"][pi])
                entry = b["outputs"][bi]
                cap = entry.get("captured") if isinstance(entry, dict) else None
                if cap not in ("before_launch", "after_launch"):
                    self.refuse(f"GPU {b['gpu']}'s copy of output {bi} does not say when it was "
                                f"read (captured {cap!r}): redeploy the kernelbox MCP server",
                                stage="per-gpu-echo")
                got[pi]["captured"] = cap
            out.append({"gpu": b["gpu"], "outputs": got})
        return out

    def values(self, pi: int, a: dict, oi, entry, decoded: dict, rb: int, raw: bool = False):
        """Param ``pi``'s first ``rb`` elements as a list, or with ``raw`` as their bytes (a
        16k-warp ktime clock buffer was a million-int list the runner packed back)."""
        bi, off = out_slot(oi)
        np_dtype = _ELEM_SPEC[a["elem"]][1]
        try:
            if bi in decoded:
                buf = decoded[bi]
            else:
                buf = decoded[bi] = _decode_output(entry)
            if isinstance(oi, tuple):
                # a packed member: its slice of the group's uint8 return
                arr = np.frombuffer(buf[off:off + rb * ELEM_BYTES[a["elem"]]], dtype=np_dtype)
            else:
                arr = np.frombuffer(buf, dtype=np_dtype)[:rb]
            if raw:
                values = arr.tobytes()
            else:
                if a["elem"] == "bf16":
                    arr = _f32_from_bf16_bits(arr)
                if arr.dtype == np.float32:
                    arr = _widen_f32(arr)
                values = arr.tolist()
        except Exception as e:
            self.refuse(f"kernelbox-mcp readback decode failed for "
                        f"param {pi}: {type(e).__name__}: {e}", param=pi)
        if arr.size < rb:
            self.refuse(f"kernelbox-mcp returned {arr.size} elements "
                        f"for param {pi}, read_back wanted {rb}", param=pi)
        return values

    def pre_launch_record(self, outs: list) -> Optional[dict]:
        """The pre-launch kernel's record, judged by the caller; lost words refuse."""
        pre = self.ctx.get("pre_launch") or {}
        if not pre.get("ran"):
            return None
        try:
            raw = _decode_output(outs[pre["record_index"]])
            words = np.frombuffer(raw, dtype=np.uint32).tolist()
        except Exception as e:
            self.refuse(f"the pre-launch kernel's record did not come back: "
                        f"{type(e).__name__}: {e}", stage="pre-launch")
        if len(words) < pre["record_words"]:
            self.refuse(f"the pre-launch kernel's record came back with "
                        f"{len(words)} of {pre['record_words']} words",
                        stage="pre-launch")
        return {"function": pre["kernel"][0],
                "cubin_sha256": pre["kernel"][1],
                "words": words[:pre["record_words"]]}


def _short_of_full(a: dict, rb: int, readback_storage) -> bool:
    """Full storage was asked and nothing beyond a readback short of the buffer staged."""
    return readback_storage == "full" and not a.get("glimpse_only") and rb < int(a["count"])


def _whole_buffer_facts(a: dict, entry: dict, rb: int, readback_storage) -> dict:
    """What an unpacked output says about its whole buffer: the staged full bytes (a head
    return) and whether they stop short, its size, and the worker's digest of all of it."""
    facts: dict = {}
    isz = ELEM_BYTES[a["elem"]]
    full = entry.get("full")
    if isinstance(full, dict) and isinstance(full.get("file"), str):
        facts["full"] = {"file": full["file"], "sha256": full.get("sha256"),
                         "nbytes": full.get("nbytes")}
        # The worker stages at most max_bytes, so "full" can stop short (a 2^24-element
        # f32 buffer kept 8,388,608); a store of unstated size is never read as whole.
        stored = full["nbytes"] if "nbytes" in full else entry.get("full_bytes")
        if not _is_int(stored) or stored < 0:
            stored = None
        if stored is None or stored < int(a["count"]) * isz:
            facts["full_truncated"] = True
            if stored is not None:
                facts["full_elements"] = stored // isz
    elif _short_of_full(a, rb, readback_storage):
        facts.update(full_truncated=True, full_elements=rb)
    if isinstance(entry.get("full_bytes"), int):
        facts["full_bytes"] = entry["full_bytes"]
    # The worker's digest of the whole buffer judges a compare wider than the readback
    # (docs/IMPORT_BINARY.md §8.5); only a well-formed digest of this buffer's bytes counts.
    whole_sha = _whole_buffer_sha(entry)
    if (isinstance(whole_sha, str) and re.fullmatch(r"[0-9a-f]{64}", whole_sha)
            and _is_int(entry.get("nbytes")) and entry["nbytes"] == a["count"] * isz):
        facts["digest"] = {"sha256": whole_sha, "nbytes": entry["nbytes"]}
    return facts


def session_echo_refusal(res: dict, ctx: dict) -> Optional[Tuple[str, str]]:
    """``(reason, stage)`` when the result does not confirm the session ``ctx`` asked for:
    ``require_session_scrub`` (a box that cleared the session between items) or
    ``require_own_session`` (a session of its own), else None."""
    if ctx.get("require_session_scrub"):
        # a run in its own session says nothing of one (no security.session_scope); a shared
        # one, or a result that says neither, needs the box's word that it cleared the session.
        # run_cubin_batch's compact view folds security away, so a caller asking for it would
        # see every scrubbed result refused here.
        # a group of one, or an isolated item, shares nothing; the compact view folds security
        # away, so a result's group decides when it has one
        sec, group = res.get("security"), res.get("group")
        if isinstance(group, dict) and group.get("mode") is not None:
            shared = group.get("mode") == "grouped" and group.get("size") != 1
        else:
            shared = not isinstance(sec, dict) or sec.get("session_scope") is not None
        if shared and not (isinstance(group, dict) and group.get("scrub") is True):
            return ("the KernelBox ran this input set in a session it did not say it cleared "
                    "between items (no group.scrub), so the kernel could have read what an "
                    "earlier set left in shared memory or its globals; refusing the result: "
                    "redeploy the kernelbox MCP server, or run again"), "session-scrub-echo"
    if ctx.get("require_own_session"):
        # a group of one is a session of its own, as a box without own_session splits a pair
        # of identical cubins; a shared session that says no size is not
        group, sec = res.get("group"), res.get("security")
        if isinstance(group, dict) and group.get("mode") == "grouped":
            shared = not (type(group.get("size")) is int and group["size"] == 1)
        else:
            shared = isinstance(sec, dict) and sec.get("session_scope") is not None
        if shared:
            return ("the KernelBox ran this side of the compare in a session it shared with "
                    "another run, so it could have read the local memory or registers the "
                    "other side left; refusing the result: redeploy the kernelbox MCP server, "
                    "or run again"), "own-session-echo"
    return None


def _echo_refusal(res: dict, ctx: dict) -> Optional[Tuple[str, str]]:
    """``(reason, stage)`` for the first thing the item asked that the result does not
    confirm. The echo is the check (docs/KBOX_BOUNDARY.md §7 rule 2): an older worker ignores
    a key it does not know and answers ok, and a capability can outlive a server rollback."""
    count = ctx.get("gpu_count", 1)
    if count == "auto":
        echo = res.get("multi_gpu")
        if not isinstance(echo, dict) or type(echo.get("count")) is not int or not 1 <= echo["count"] <= 8:
            return "the worker did not report the dynamic GPU count", "multi-gpu-echo"
        count = echo["count"]
    if (count > 1 or ctx.get("gpu_count") == "auto") and res.get("multi_gpu") != {
            "count": count, "stride_bytes": 1 << 40, "observed_device": 0}:
        return "the worker did not confirm the requested multi-GPU launch", "multi-gpu-echo"
    bad = check_seed_echo(res, ctx.get("seed_expects") or [])
    if bad is not None:
        return bad, "seed-echo"
    bad = session_echo_refusal(res, ctx)
    if bad is not None:
        return bad
    if ctx.get("cooperative") and res.get("cooperative") is not True:
        return ("the worker did not echo cooperative:true (an older kernelbox "
                "worker, protocol < v6, ignores the key and launches plainly) — "
                "refusing to report a plain launch as a cooperative one; "
                "redeploy the kernelbox MCP server, or take 'cooperative' out "
                "of the plan"), "cooperative-echo"
    n_off = ctx.get("tma_offset_maps") or 0
    if n_off and res.get("tma_offset_maps") != n_off:
        return (f"the worker did not echo tma_offset_maps: {n_off} (it said "
                f"{res.get('tma_offset_maps')!r}): an older kernelbox worker "
                "ignores a tensor map's offset and encodes it at the buffer's "
                "base — refusing to report that launch; redeploy the kernelbox MCP server"), "tma-offset-echo"
    bad = _benchmark_echo_refusal(res, ctx.get("benchmark_requested") or {})
    if bad is not None:
        return bad, "benchmark-echo"
    if ctx.get("l2_start") is not None:
        want = l2_start_state(ctx["l2_start"])
        if res.get("l2_start") != want:
            # the capability only chose whether to ask
            return (f"the worker did not echo l2_start: {want!r} (it said "
                    f"{res.get('l2_start')!r}): it did not prepare L2 as asked, so "
                    "the launch's timing describes another start state; redeploy "
                    "the kernelbox MCP server, or ask l2_start none"), "l2-start-echo"
    if ctx.get("l2_warm") is not None and res.get("l2_warm") != ctx["l2_warm"]:
        # warm_steps (the uninstrumented kernel) or the plan
        return (f"the worker did not echo l2_warm: {ctx['l2_warm']!r} (it said "
                f"{res.get('l2_warm')!r}): the launch's warm run is not the one "
                "asked for; redeploy the kernelbox MCP server"), "l2-warm-echo"
    bad = check_exec_echo(res, ctx.get("exec_side"))
    if bad is not None:
        return bad, "exec-side-echo"
    bad = check_place_echo(res, ctx.get("placed_req") or {})
    if bad is not None:
        return bad, "place-echo"
    from .launch_attrs import echo_refusal
    bad = echo_refusal(res, ctx.get("launch_attrs"))
    if bad is not None:
        return bad, "launch-attrs-echo"
    bad = _page_side.check_result(res, ctx.get("page_side"))
    if bad is not None:
        return bad, "page-side"
    return None


def _benchmark_echo_refusal(res: dict, requested: dict) -> Optional[str]:
    """The benchmark's L2 preparation, L2 mode, launch count and L2 start, each as asked, and
    the echo of each key only an echo shows."""
    got = res.get("benchmark") or {}
    for preparation in ("l2_flush", "l2_read_only"):
        if preparation in requested and got.get(preparation) is not requested[preparation]:
            return "worker did not confirm the requested L2 preparation; update KernelBox"
    if "l2_mode" in requested and got.get("l2_mode") != requested["l2_mode"]:
        return "worker did not confirm the requested L2 mode; update KernelBox"
    if "launches" in requested and isinstance(res.get("benchmark"), dict) and res["benchmark"]:
        # per-launch stats need the launch count asked for; an older worker times one
        lps = res["benchmark"].get("launches_per_sample")
        want = requested["launches"]
        if isinstance(lps, bool) or not isinstance(lps, int) \
                or not 1 <= lps <= BENCH_MAX_LAUNCHES \
                or (want != "auto" and lps != want):
            return (f"worker did not confirm bench.launches {want!r} "
                    f"(benchmark.launches_per_sample {lps!r}); update KernelBox")
    if "l2_start" in requested and got.get("l2_start") != resolve_l2(requested)[0]:
        return ("worker did not confirm the requested L2 start state "
                f"(benchmark.l2_start {requested['l2_start']!r}); update KernelBox")
    # verify_last_launch and readback_last_launch, by the rule program plans judge their results
    # with (kerneltools.run_echoes): a missing or empty benchmark answers none
    bad = bench_key_echo_refusal(requested, res.get("benchmark"))
    if bad is not None:
        return f"{bad}; update KernelBox"
    return None


def logs_to_stdout(res: dict):
    """The printf-capture echo -> the tri-state ``stdout`` field: only a dict ``logs`` means
    the worker captured (docs/KBOX_BOUNDARY.md §7); anything else is None, never ""."""
    logs = res.get("logs")
    if isinstance(logs, dict):
        return {"text": str(logs.get("stdout_tail") or ""),
                "truncated": bool(logs.get("stdout_truncated"))}
    return None


def batch_gpus(results: list, oks: list = None) -> dict:
    """Which GPU each item of ONE dispatch ran on, from its result's ``gpu.uuid``.

    ``results`` are raw results or provenance blocks, in item order (None for
    an item with no result); ``oks`` says which items ran (default: all). The
    reply is ``{"uuids": [...], "same_gpu": ...}``. ``same_gpu`` is False when
    two items name different chips, because two boards of one model differ by a
    few percent, so their times are not comparable. It is None when an item that
    ran names no chip, so one board is unproven, and True otherwise. A failed
    item that names no chip counts for neither, since its round is withheld."""
    uuids, unknown = [], False
    for k, res in enumerate(results):
        gpu = res.get("gpu") if isinstance(res, dict) else None
        uuid = gpu.get("uuid") if isinstance(gpu, dict) else None
        uuid = uuid if isinstance(uuid, str) and uuid else None
        uuids.append(uuid)
        if uuid is None and (oks is None or oks[k]):
            unknown = True
    named = {u for u in uuids if u}
    return {"uuids": uuids,
            "same_gpu": False if len(named) > 1 else (None if unknown or not named else True)}


def clocks_fixed(gpu) -> Optional[dict]:
    """``{sm_mhz, memory_mhz}`` (each ``{min, max}``) when KernelBox read that the host's admin
    fixed this GPU's clocks (``gpu.clocks_mhz.lock``, studio/kernelbox/docs/FIXED_CLOCKS.md);
    None when they were free, unknown, or the worker predates the reading."""
    lock = ((gpu.get("clocks_mhz") or {}).get("lock") if isinstance(gpu, dict)
            and isinstance(gpu.get("clocks_mhz"), dict) else None)
    if not isinstance(lock, dict):
        return None
    # the host's declaration is the frame, as for a profile; a read that did not confirm it is
    # marked held False rather than dropping the frame (an idle board, a power cap)
    if lock.get("state") == "locked":
        ranges, held = lock, True
    elif isinstance(lock.get("declared"), dict):
        ranges, held = lock["declared"], False
    else:
        return None
    out = {}
    for key in ("sm_mhz", "memory_mhz"):
        rng = ranges.get(key)
        if isinstance(rng, dict) and all(isinstance(rng.get(b), int) and not isinstance(rng.get(b), bool)
                                         for b in ("min", "max")):
            out[key] = {"min": rng["min"], "max": rng["max"]}
    if out and not held:
        out["held"] = False
    return out or None


def run_provenance(res: dict) -> dict:
    """The run record's provenance block: GPU identity, timings and the MCP envelope."""
    prov = {"transport": "mcp"}
    if isinstance(res.get("kernels"), list):
        prov["kernels"] = [{k: entry[k] for k in ("function", "cubin_sha256")
                            if isinstance(entry.get(k), str)}
                           for entry in res["kernels"] if isinstance(entry, dict)]
    gpu = res.get("gpu")
    if isinstance(gpu, dict):
        prov["gpu"] = {k: gpu.get(k) for k in
                       ("gpu_type_requested", "device_name", "sm_arch",
                        "capability",
                        # the physical chip: two boards of one product are not comparable
                        "uuid") if gpu.get(k) is not None}
        fixed = clocks_fixed(gpu)
        if fixed:
            prov["gpu"]["clocks_fixed"] = fixed
    if isinstance(res.get("timings"), dict):
        prov["worker_timings"] = res["timings"]
    env = res.get("_envelope")
    env = env if isinstance(env, dict) else None
    if env is not None:
        prov.update({k: v for k, v in env.items() if v is not None})
    else:
        # single-call results carry the bookkeeping at top level (kbox_client._stamp_where)
        prov.update({k: res[k] for k in ("submission_id", "duration_s",
                                         "queue_wait_s", "agent",
                                         "boundary", "endpoint_id", "endpoint")
                     if res.get(k) is not None})
    # a record keeps the endpoint's digest, never its URL, whatever stamped it (saved_endpoint.py)
    saved_endpoint.scrub(prov)
    if res.get("benchmark") is not None:
        prov["benchmark"] = res["benchmark"]
    for fill in ("sm_side", "sm_supplemental"):
        # a map the worker measured on this chip in place of another chip's (its measured_on):
        # the record keeps its digest, and smside_cache.maps_read holds the bytes to the seed echo
        if isinstance(res.get(fill), dict) and "instead_of" in res[fill]:
            prov[fill] = {k: v for k, v in res[fill].items() if k != "map_b64"}
    # the input transform, last so the envelope merge cannot clobber it
    it = res.get("_input_transform")
    if isinstance(it, dict):
        prov["input_transform"] = it
    # the async form's server-side history and timeline
    if env is not None and isinstance(env.get("batch"), dict):
        prov["batch"] = env["batch"]
    # Placement changes results (~1.8x bandwidth on a B200 or B300), so it must be in
    # provenance (docs/KBOX_BOUNDARY.md §7 rule 7); per placed buffer only.
    mlop = res.get("mlop")
    if isinstance(mlop, dict) and mlop.get("placed"):
        prov["mlop"] = {
            "placed_backend": mlop.get("placed_backend"),
            "placed": [{k: e.get(k) for k in ("kind", "index", "bytes",
                                              "place", "side")}
                       for e in mlop["placed"] if isinstance(e, dict)],
        }
    # the locality domain the worker ran on ([exec], a green context; %smid stays physical)
    side = res.get("exec_side")
    if isinstance(side, dict):
        prov["exec_side"] = {k: side.get(k) for k in ("domain", "sm_count", "supplemental", "smid",
                                                      "sm_count_asked", "coschedule", "clusters")
                             if k in side}
    # the sides the measured tables said (docs/LAUNCH_PLAN.md §1.6b)
    ps = _page_side.provenance(res.get("page_side"))
    if ps is not None:
        prov["page_side"] = ps
    return prov


def wait_diagnosis(mcp_span, gpu_type: Optional[str],
                   batch_state: Optional[dict] = None) -> Optional[dict]:
    """Why a failed dispatch spent its time, or None (diagnostic only: never raises).
    With ``batch_state`` the boundary's own answer: ``running`` (placed; a launch may hang),
    ``queued`` (admission queue or Modal backlog) or ``unplaced`` (no container seen for it,
    which pool counters cannot prove: a single-use container may have run it and gone). Without
    it, one cached queue probe: ``waiting > 0`` means queued (wait or cancel), ``waiting == 0``
    means no GPU container was seen for it (try another gpu_type)."""
    try:
        waited_ms = int((time.monotonic() - mcp_span.t0) * 1000) \
            if mcp_span is not None else None
        if isinstance(batch_state, dict) and batch_state.get("status"):
            return {"waited_ms": waited_ms, "gpu_type": gpu_type,
                    "verdict": batch_verdict(batch_state),
                    "batch": {k: batch_state.get(k) for k in
                              ("submission_id", "status", "state",
                               "elapsed_s", "in_state_s", "history",
                               "timeline", "modal", "gpu_queue",
                               "timed_out", "error", "placement")
                              if batch_state.get(k) is not None}}
        q = ((kbox_client.probe() or {}).get("server_status") or {}).get("gpu_queue")
        if not isinstance(q, dict):
            return {"waited_ms": waited_ms, "gpu_type": gpu_type} \
                if waited_ms else None
        waiting = q.get("waiting")
        return {
            "waited_ms": waited_ms,
            "gpu_type": gpu_type,
            "queue": {k: q.get(k) for k in
                      ("waiting", "active_count", "concurrency")
                      if q.get(k) is not None},
            "verdict": ("queued" if isinstance(waiting, int) and waiting > 0
                        else "unplaced"),
        }
    except Exception:
        return None


# rsi_core.mcp's breaker-hold marker: the call was never sent (its text repeats the earlier
# failure)
_NOT_SENT_RE = re.compile(
    r"measured (\d+(?:\.\d+)?)s ago; this request was not sent\W+the "
    r"boundary is retried (\d+(?:\.\d+)?)s after the failure")


# a deadline's words: server evaluation, Modal call deadline, or a stall retry giving up
_DEADLINE_RE = re.compile(r"timed out|exceeded \d+(?:\.\d+)?(?:e[-+]?\d+)?\s*s\b|stalled for")


def not_sent(reason) -> Optional[dict]:
    """A breaker hold (the request was never sent) -> ``{age_s, window_s, retry_after_s}``,
    else None. Read from the hold's own marker, not the failure it repeats."""
    if isinstance(reason, str) and "this request was not sent" in reason:
        m = _NOT_SENT_RE.search(reason)
        if m is None:
            return {"age_s": None, "window_s": None, "retry_after_s": None}
        age, window = float(m.group(1)), float(m.group(2))
        return {"age_s": age, "window_s": window, "retry_after_s": max(0.0, window - age)}
    return None


def not_sent_text(hold: dict) -> str:
    if hold.get("retry_after_s") is None:
        return ("KernelBox did not answer an earlier call, and this client "
                "holds new calls for a while after such a failure; retry shortly")
    return (f"KernelBox did not answer an earlier call {hold['age_s']:.0f} s "
            f"ago, and this client holds new calls for {hold['window_s']:.0f} s "
            f"after such a failure; retry in about {hold['retry_after_s']:.0f} s")


def is_deadline(reason, batch_state: Optional[dict] = None,
                stage: Optional[str] = None) -> bool:
    """Did a dispatch end on a deadline (stage ``mcp-timeout``, a ``timed_out`` status, or
    the deadline words)? A breaker hold (``not_sent``) never is, whatever failure it repeats:
    the request was not sent."""
    if not_sent(reason) is not None:
        return False
    if isinstance(batch_state, dict) and (
            batch_state.get("timed_out") is True
            or batch_state.get("status") == "timed_out"):
        return True
    if stage == "mcp-timeout":
        return True
    return _DEADLINE_RE.search(str(reason or "").lower()) is not None


def batch_verdict(batch_state: dict) -> str:
    """``running`` / ``queued`` / ``unplaced`` / ``unknown`` from a batch's last status.
    ``running`` needs a placement; ``starting`` (no Modal container seen) is ``unplaced``,
    which says what the counters showed, not that the batch never ran; on Modal
    with no probe facts is ``unknown``, never exonerated nor blamed. A finished status reads
    the state before the end."""
    st = str(batch_state.get("status") or "")
    tl = batch_state.get("timeline") or {}
    m = batch_state.get("modal") or {}
    if st in ("running", "collecting") or tl.get("placed") is True:
        return "running"
    if st in ("starting", "gpu_importing"):    # gpu_importing: a fresh install's GPU app
        return "unplaced"
    if st == "on_modal":
        return "unknown"
    if st in ("timed_out", "failed", "finished", "cancelled"):
        hist = [h.get("state") for h in batch_state.get("history") or []
                if isinstance(h, dict)]
        last = next((h for h in reversed(hist)
                     if h not in ("finished", "failed", "cancelled")), None)
        if last in ("running", "collecting"):
            return "running"
        if last == "gpu_importing":
            return "unplaced"
        if last == "on_modal":
            if "runners" not in m:
                return "unknown"
            if int(m.get("runners") or 0) == 0:
                return "unplaced"
            # per-function counters: only "nothing running" proves queued
            return "queued" if int(m.get("running_inputs") or 0) == 0 \
                else "unknown"
        return "queued"
    return "queued"
