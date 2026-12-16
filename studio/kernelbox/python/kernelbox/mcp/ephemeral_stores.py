"""The store table: what a request whose bytes must stay in its reply may not ask for, and what it
gets in its reply where an ordinary request's bytes would be stored.

Two callers reach no store: every request to a storeless server (``kbox mcp --storeless``,
mcp/storeless.py), and every request of a person-tier token (auth.PERSON_TIER). Each has its own table
of tools it may not call (:data:`STORELESS_REFUSED_TOOLS`, :data:`PERSON_REFUSED_TOOLS`), which the app
refuses before the tool runs (:func:`refuse_tool`), and both share the table of fields
(:data:`REFUSED_FIELDS`), which every tool that can reach a store checks at its entry with the payloads
it has validated (:func:`check`), so a refusal comes before any GPU work and no half-run leaves a file
behind. A server started without --storeless, for an ordinary token, keeps every store, staging and
CompileIQ."""
from __future__ import annotations

from types import MappingProxyType

from kernelbox.mcp import auth
from kernelbox.staging_owner import scope_artifact, scope_path, staged_fields


#: The code of a refusal a storeless server gives for a store it does not keep.
STORELESS_CODE = "storeless"


class StoreRefusal(RuntimeError):
    """A call that reaches a store this request may not use: on a storeless server (code
    ``storeless``) or from a person-tier token (code ``person_tier``). The text leads with the code,
    so a client can branch on it, then says what is off and gives the hint."""

    def __init__(self, code: str, error: str, hint: str = ""):
        self.code, self.error, self.hint = code, error, hint
        super().__init__(f"{code}: {error}" + (f". {hint}" if hint else ""))


def _storeless_refusal(what: str, hint: str) -> StoreRefusal:
    return StoreRefusal(STORELESS_CODE, f"{what} is off: this server keeps no store", hint)


def _person_refusal(what: str, hint: str) -> StoreRefusal:
    return StoreRefusal(auth.PERSON_CODE, f"{what} is off: a person token reaches no store", hint)


_STAGING_HINT = "Send cubins, seeds and expected buffers inline in the run item"

def _dicts(seq):
    return [(i, x) for i, x in enumerate(seq or ()) if isinstance(x, dict)]


def _staged_cubins(p: dict) -> list:
    return [f"cubins[{i}]" for i, c in _dicts(p.get("cubins_b64")) if "file" in c]


def _file_inputs(p: dict) -> list:
    return [f"inputs[{i}]" for i, s in _dicts(p.get("inputs"))
            if str(s.get("distribution", "")).lower() == "file"]


def _staged_recipes(key: str):
    # Any file named in the recipe refuses, even beside a fill or a pattern that would win: fail
    # closed rather than track the worker's precedence here.
    def find(p: dict) -> list:
        return [f"outputs[{i}].{key}.file" for i, o in _dicts(p.get("outputs"))
                if isinstance(o.get(key), dict) and o[key].get("file") is not None]
    return find


def _artifact_seeds(p: dict) -> list:
    return [f"outputs[{i}].seed.artifact" for i, o in _dicts(p.get("outputs"))
            if isinstance(o.get("seed"), dict) and o["seed"].get("artifact") is not None]


def _volume_returns(p: dict) -> list:
    found = [f"outputs[{i}].return.mode" for i, o in _dicts(p.get("outputs"))
             if isinstance(o.get("return"), dict)
             and o["return"].get("mode") in ("volume", "head")]
    # every GPU's copies (per_gpu_readback's object form) name their own returns
    ask = p.get("per_gpu_readback")
    if isinstance(ask, dict):
        found += [f"per_gpu_readback.returns[{i}].mode" for i, r in _dicts(ask.get("returns"))
                  if r.get("mode") == "volume"]
    return found


def _kept_core(p: dict) -> list:
    core = p.get("coredump")
    return ["coredump.keep_file"] if isinstance(core, dict) and core.get("keep_file") else []


def _report_sink(p: dict) -> list:
    return ["report_sink"] if p.get("report_sink", "inline") != "inline" else []


#: The fields of a validated run_cubin@1 or ncu_profile@1 payload that reach a store, which a
#: request whose stores are off may not use: (what is off, hint, finder). A finder returns the field paths it found in one payload.
REFUSED_FIELDS = (
    ("a staged cubin", "Send the cubin as base64 or {data_z64, sha256}", _staged_cubins),
    ("a file input", "Send the bytes inline with distribution raw", _file_inputs),
    ("a staged seed", "Send the seed inline (data_b64) or as a pattern", _staged_recipes("seed")),
    ("a staged artifact", "Send the seed inline (data_b64) or as a pattern", _artifact_seeds),
    ("a staged expected buffer", "Send it inline (data_b64) or as a pattern",
     _staged_recipes("expected")),
    ("a volume or head return",
     "Ask for return.mode inline (max_bytes takes a prefix) or none", _volume_returns),
    ("a kept core dump", "Ask for coredump true: its summary still comes back", _kept_core),
    ("a report sink other than inline", "Use report_sink inline", _report_sink),
)

#: Where such a request's bytes ride in the reply instead of being stored: (tools, what,
#: where it goes instead). Each tool does this itself; the artifact store refuses the write too
#: (tools/artifacts.py:_write_artifact_json), as a backstop.
KEPT_INLINE = (
    ("profile_cubin, profile_cubin_batch", "store_artifact (default true)",
     "the .ncu-rep stays in report.data_b64 up to 24 MiB (a larger one is omitted, with why), and "
     "report.artifact says it was not stored"),
    ("precompile_kernels", "store_artifact (default true)",
     "the summary is not stored, and artifact says so"),
    ("run_cubin, run_cubin_batch, submit_cubin_batch", "raw power readings",
     "they stay in benchmark.power.raw"),
    ("run_cubin, run_cubin_batch, submit_cubin_batch", "numscope HTML",
     "it stays in numscope.html_payload"),
)

_ARTIFACT_HINT = ("NCU reports and power series come back in their replies "
                  "(report.data_b64, benchmark.power.raw)")
_CIQ_HINT = "Tune ptxas controls on a KernelBox that offers CompileIQ"

#: The tools a storeless server does not offer: tool -> (what is off, hint). Each reads or writes a
#: store the server does not keep: run_harness's build cache, with KBOX_HARNESS_EXT_CACHE=on, reads
#: and writes stored extension binaries. compileiq_capabilities stays, and says CompileIQ is off.
STORELESS_REFUSED_TOOLS = MappingProxyType({
    "run_harness": ("run_harness", "Run the kernel with run_cubin and a launch plan"),
    "stage_blob": ("blob staging", _STAGING_HINT),
    "stage_blob_status": ("blob staging", _STAGING_HINT),
    "promote_blob": ("blob staging", _STAGING_HINT),
    "share_blob": ("blob staging", _STAGING_HINT),
    "fetch_blob": ("fetch_blob", "Ask for return.mode inline (max_bytes takes a prefix) or none"),
    "artifact_list": ("the artifact store", _ARTIFACT_HINT),
    "artifact_read": ("the artifact store", _ARTIFACT_HINT),
    "artifact_delete": ("the artifact store", _ARTIFACT_HINT),
    **{name: ("CompileIQ", _CIQ_HINT)
       for name in ("compileiq_start", "compileiq_status", "compileiq_result",
                    "compileiq_cancel", "compileiq_list")},
})

#: The tools a person-tier token may never call, on any server: everything that lists or reads
#: what a server stored, and CompileIQ, whose campaigns are stored records. Admin-only tools refuse
#: it already (auth._require_admin), as they refuse a standard token.
PERSON_REFUSED_TOOLS = MappingProxyType({
    **STORELESS_REFUSED_TOOLS,
    "compileiq_capabilities": ("CompileIQ", _CIQ_HINT),
})


#: What a person-tier token may call on a server that keeps runs (not --storeless): server_status
#: alone, which says so (storeless false), so a client that cached an older answer stops before it
#: sends a person's inputs.
PERSON_ANYWHERE = frozenset({"server_status"})
_PERSON_HERE = ("a person token's calls are off here: this server keeps runs (it does not run "
                "--storeless)",
                "Serve persons from a storeless KernelBox; server_status says which this one is")

#: What the persons' token itself may call where its entry says "person_credentials": true, so each of
#: its people bears a credential of their own until its date (auth.person_dated_mac): the queries that
#: take no person's input, which a supervisor's readiness check and a serve's retry of an older release's
#: session pins send.
PERSONS_TOKEN_TOOLS = frozenset({"server_status", "session_end"})
_PERSONS_TOKEN_ONLY = ("this token's own calls are off: each of its people sends their own credential",
                       "Send the person's own credential (kp-...) as the bearer; the token itself "
                       "may call only server_status and session_end")


def _storeless_server(st) -> bool:
    return bool(getattr(st.settings, "storeless", False))


def _person_on_a_store_server(st) -> bool:
    """A person-tier request to a server whose stores are on: it belongs on none."""
    return auth._is_person() and not _storeless_server(st)


def stores_off(st) -> bool:
    """Whether this request's bytes stay in its reply rather than in any store: any request to a
    storeless server, or a person-tier token's request. False for an ordinary token on a server
    started without --storeless."""
    return _storeless_server(st) or auth._is_person()


def _every_tool_but(allowed, refusal) -> "dict[str, tuple[str, str]]":
    """Every tool but ``allowed``, each refused with its person refusal or else ``refusal``."""
    from kernelbox.mcp.tools import registry
    return {name: PERSON_REFUSED_TOOLS.get(name, refusal) for name in registry.ORDER
            if name not in allowed}


def refused_tools(st) -> "dict[str, tuple[str, str]]":
    """The tools this request may not call here (tool -> (what is off, hint)), beyond the
    admin-only ones: server_status reads each as false."""
    if _person_on_a_store_server(st):
        return _every_tool_but(PERSON_ANYWHERE, _PERSON_HERE)
    if auth.persons_token_itself():
        return _every_tool_but(PERSONS_TOKEN_TOOLS, _PERSONS_TOKEN_ONLY)
    if auth._is_person():
        return dict(PERSON_REFUSED_TOOLS)
    if _storeless_server(st):
        return dict(STORELESS_REFUSED_TOOLS)
    return {}


def refuse_tool(st, tool: str) -> None:
    """Refuse ``tool`` before it runs when this request may not call it: on a storeless server
    (:data:`STORELESS_REFUSED_TOOLS`), from a person-tier token (:data:`PERSON_REFUSED_TOOLS`),
    from a person-tier token on a server that keeps runs, every tool but :data:`PERSON_ANYWHERE`,
    and from the persons' token itself where its people bear their own credentials, every tool but
    :data:`PERSONS_TOKEN_TOOLS`. The app calls this for every tool call (app._bind)."""
    if _storeless_server(st) and tool in STORELESS_REFUSED_TOOLS:
        raise _storeless_refusal(*STORELESS_REFUSED_TOOLS[tool])
    if auth._is_person() and tool in PERSON_REFUSED_TOOLS:
        raise _person_refusal(*PERSON_REFUSED_TOOLS[tool])
    if _person_on_a_store_server(st) and tool not in PERSON_ANYWHERE:
        raise StoreRefusal(auth.PERSON_CODE, *_PERSON_HERE)
    if auth.persons_token_itself() and tool not in PERSONS_TOKEN_TOOLS:
        raise StoreRefusal(auth.PERSON_CODE, *_PERSONS_TOKEN_ONLY)


def records_nothing(st) -> bool:
    """Whether this request's work must neither record in nor read the shared verdict store (the
    SASS tools'): a person-tier token's request, on any server. Such work runs in a serve scope with
    no owner (tools/sass.py), whose verdict store is a temporary directory that ends with the call.
    The verdict store is a hashed cache keyed by cubin sha, so an ordinary request keeps it, on a
    storeless server too, with its warm editor session."""
    return auth._is_person()


_SINGLE = ("run_cubin", "profile_cubin")


def _label(tool: str, i: int) -> str:
    return tool if tool in _SINGLE else f"items[{i}]"


def _staged_fields(tool: str, payloads):
    """(the dict, its key, the field's label) of every field of the validated ``payloads`` that
    names a staged path (staging_owner.staged_fields): the fields :data:`REFUSED_FIELDS` finds that
    read staging, a cubin's, a file input's, a seed's or expected's ``file``, and an artifact
    seed's handle."""
    for i, p in _dicts(payloads):
        label = _label(tool, i)
        for spec, key, where in staged_fields(p):
            yield spec, key, f"{label}.{where}"


def _scope_staged_paths(tool: str, payloads) -> None:
    """Point every staged path the validated ``payloads`` name at the caller's own staging
    directory, in place (staging_owner.scope_path, the original report; an artifact seed's handle by
    staging_owner.scope_artifact)."""
    key = auth._client_key()
    for spec, field, label in _staged_fields(tool, payloads):
        scope = scope_artifact if field == "artifact" else scope_path
        spec[field] = scope(spec[field], key, label)


def staged_paths(payloads) -> tuple[list, list]:
    """The staged paths the validated, scoped ``payloads`` name -> (every one, the artifact
    manifests among them), for the hold that keeps them from eviction while their job is queued
    or running (tools/blobs.py:hold)."""
    paths, manifests = [], []
    for spec, field, _label in _staged_fields("", payloads):
        if isinstance(spec[field], str):
            paths.append(spec[field])
            if field == "artifact":
                manifests.append(spec[field])
    return paths, manifests


def check(st, tool: str, payloads=()) -> None:
    """Refuse, for a request whose stores are off and before any GPU work, the whole ``tool`` (its
    table's, :func:`refuse_tool`'s too) or a field of one of its validated ``payloads``
    (:data:`REFUSED_FIELDS`), with a :class:`StoreRefusal`. An ordinary request's staged paths are
    pointed at its own staging directory instead (:func:`_scope_staged_paths`), so every tool that
    reaches a store, having called this, reads only the caller's blobs. A payload is labelled as
    the validators label it: the tool's name for a one-item tool, ``items[i]`` for a batch."""
    if _storeless_server(st):
        refusal, tools = _storeless_refusal, STORELESS_REFUSED_TOOLS
    elif auth._is_person():
        refusal, tools = _person_refusal, PERSON_REFUSED_TOOLS
    else:
        _scope_staged_paths(tool, payloads)
        return
    row = tools.get(tool)
    if row is not None:
        raise refusal(*row)
    for i, payload in enumerate(payloads):
        label = _label(tool, i)
        for what, hint, find in REFUSED_FIELDS:
            found = find(payload) if isinstance(payload, dict) else []
            if found:
                raise refusal(f"{what} ({label}.{found[0]})", hint)


def not_stored(st) -> dict:
    """What a tool reports in place of an artifact reference for a request whose bytes stay in its
    reply (:func:`stores_off`), in the shape of a store that is off, in the words of why it is."""
    if _storeless_server(st):
        return {"stored": False, "code": STORELESS_CODE,
                "error": "not stored: this server keeps no store, so the data stays in this "
                         "reply"}
    return {"stored": False, "code": auth.PERSON_CODE,
            "error": "not stored: a person token's data is never stored, so it stays in "
                     "this reply"}
