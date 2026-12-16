"""The reference a source states, built on demand (docs/INLINE_SASS.md §14 and §25, docs/COMPARISONS.md).

A source states its reference in one of two ways. ``__ref__ { A } else { B }`` blocks: the kernel builds
from each block's B (the build's pre-pass lowers them, inline_sass/ref_blocks.py) and the twin from each A.
``__sass__`` (and ``__trace_diff__``) blocks that all carry an ``else { ... }`` body: the twin is the file with
every block replaced by its else (inline_sass/driver.py:reference_twin). Either way the twin is built as
``<name>__ref``, as the kernel's current build was built, through the code serve/inline_sass_ref.py keeps. A
``__sass__`` block a ``__ref__`` twin keeps is patched onto it by the inline_sass op, and the reference is that
patch.

Nothing builds the twin by itself, and nothing here ever writes ``ref:<name>``: the pin is only ever what a person
or an agent pinned (serve/ref_ops.py). The twin is built when something asks for this source's reference: a compare
that names it (``ref: "stated"`` on a run, a sweep or ref_compare, or ref_compare with nothing pinned), the page's
``ref_set {_stated: true}`` (its compare chooser pointed at it, or "vs plain CUDA"), ``ref_set {version:
"stated"}``, which then pins it by hand, and inline_sass_ref. The twin built for a build of the kernel is recorded
for that build (stated_twin), so every ref_set reply names it (``stated``) and a later compare of the same build
reuses it.

The twin belongs to its kernel. Listings leave it out (``is_twin``) and deleting the kernel deletes it too.
Rebuilding the kernel leaves the twin alone until a request asks for it. A twin never has a twin.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_write_bytes

from .. import versions
from ..names import is_twin, kernel_of, twin_name
from .validate import _OpConfig, _ms

#: the reply key of a ``__ref__`` blocks twin, and of an else twin
REPLY_KEY = "ref_blocks"
ELSE_KEY = "ref_twin"

def twin_of(cfg: _OpConfig, name: str, exists=None, imported=None) -> Optional[str]:
    """The kernel artifact ``name`` is the reference twin of, or None. A twin is ``<kernel>__ref`` beside a
    stored ``<kernel>`` (``exists``, a stored artifact file by default). An import keeps the name its subject
    gives it (serve/import_ops.py), so an import whose subject ends in ``__ref`` is a kernel of its own
    (``imported``, its marker or index row by default)."""
    if not is_twin(name):
        return None
    stem = name[:-5] if name.endswith(".json") else name
    kernel = kernel_of(name)
    if not (exists or (lambda n: versions.has_artifact(cfg.data_dir, n)))(kernel):
        return None
    if imported is None:
        from ..launch.records import is_imported
        imported = lambda n: is_imported(cfg, n) is not None  # noqa: E731
    return None if imported(stem) else kernel


#: deletes that agent_copy._writes does not count, since they end a target rather than change it: a delete of the twin
#: alone, which deleting its kernel does with the kernel (serve/kernel_delete.py)
_TWIN_DELETES = ("kernel_delete", "artifact_delete")


def write_refusal(data_dir: str, workdir: str, op_name: str, body) -> Optional[Tuple[int, dict]]:
    """409 ``part_of_kernel`` for a request that would change a kernel's reference twin by the twin's own name: its
    SASS, its patches, its plans (a plan_eval that saves one first included), its stored launch, a reference or
    acceptance of its own, or a delete of it alone (agent_copy._writes and _TWIN_DELETES say which requests do).
    Only builds of this source's reference write a twin, through the functions they call and never through an op (its
    patch, its plan copy, a tutorial install, a reset), so the serve's dispatch asks this and none of those meets it.
    None for any other request: a read of the twin, a measurement of it, and a person's ktime_marks on its warp
    timeline, which annotate it rather than change it. The name is read as the ops read it, without a ``.json``
    ending."""
    from .agent_copy import _writes
    from .validate import _sanitize_name
    raw = body.get("name") if isinstance(body, dict) else None
    if not isinstance(raw, str) or op_name == "ktime_marks":
        return None
    name = _sanitize_name(raw[:-len(".json")] if raw.endswith(".json") else raw)
    if not (is_twin(name) and (op_name in _TWIN_DELETES or _writes(op_name, body))):
        return None
    from types import SimpleNamespace
    kernel = twin_of(SimpleNamespace(data_dir=data_dir, workdir=workdir), name)
    if kernel is None:
        return None
    from .validate import refuse
    deleting = op_name in _TWIN_DELETES
    return refuse(409, "request", "part_of_kernel",
                  f"{name!r} is the reference of kernel {kernel!r}, built from {kernel!r}'s source, so it is "
                  "read-only",
                  hint=(f"delete {kernel!r} to delete it with its reference" if deleting
                        else f'change {kernel!r} instead. A compare with ref: "stated" builds its reference on demand.'))


def version_artifact(desc) -> Optional[str]:
    """The artifact a version was built as: its kept ``original_artifact`` file, which a project target's
    ``target.kernel`` (the main file's stem) does not name, else ``target.kernel``."""
    if not isinstance(desc, dict):
        return None
    orig = (desc.get("resources") or {}).get("original_artifact")
    if isinstance(orig, str) and orig.endswith(".json"):
        return orig[:-5]
    kernel = (desc.get("target") or {}).get("kernel")
    return kernel if isinstance(kernel, str) else None


def after_commit(cfg: _OpConfig, name: str, payload: dict) -> None:
    """After every committed build of ``name`` whose reply is ``payload`` (serve/recompile.py:_after_commit): the
    reference pin as it then stands, as ``ref_pin`` (the shape a ref_set read returns), so the page's Run decides its
    compare on it without a read of its own. A build never builds this source's reference and never changes
    the pin. Nothing when ``name`` is itself a twin."""
    if not (isinstance(payload, dict) and payload.get("ok") is True and payload.get("stage") == "done"):
        return
    if twin_of(cfg, name) is not None:          # a kernel's twin: its kernel's replies say the pin
        return
    payload["ref_pin"] = _pin_state(cfg, name)


def _pin_state(cfg: _OpConfig, name: str) -> Optional[dict]:
    """``ref:<name>`` as a ref_set read reports it, in the shape the page holds it (webui/refcompare.js adopt),
    or None when the read failed (the page then reads the pin itself). The stated twin rides along when the read
    names one (``stated``)."""
    from . import ref_ops
    try:
        _code, rep = ref_ops._op_ref_set(cfg, {"name": name})
    except Exception:                            # noqa: BLE001
        return None
    if not (isinstance(rep, dict) and rep.get("ok") is True):
        return None
    return {**{k: rep.get(k) for k in ("name", "ref", "current_version_id", "differs")},
            **({"stated": rep["stated"]} if rep.get("stated") else {})}


def _stated_in(texts) -> Optional[str]:
    """Which twin the authored files ``[(path, bytes)]`` state: ``"ref_blocks"`` when one holds ``__ref__`` in code,
    ``"else"`` when they hold ``__sass__`` or ``__trace_diff__`` blocks that all carry an else, ``"uncovered"`` when
    one of those lacks it, else None. One scan of each source, where the artifact is a parse."""
    from ..inline_sass import ref_blocks
    from ..inline_sass.rewrite import has_block_token, has_code_token
    authored = []
    for path, data in texts:
        # in code, not in a comment or string
        if ref_blocks.carries(data) and has_code_token(data, token=ref_blocks.TOKEN):
            return "ref_blocks"
        if has_block_token(data):
            authored.append((path, data))
    if not authored:
        return None
    from ..inline_sass.errors import InlineSassError
    from ..inline_sass.rewrite import rewrite_reference
    blocks = 0
    for path, data in authored:
        try:
            rr = rewrite_reference(data, file_label=os.path.basename(path), strict=False)
        except InlineSassError:
            return "else"                        # the twin's own derive says why (serve/inline_sass_ref.py)
        if not rr.eligible:
            return "uncovered"
        blocks += len(rr.blocks)
    return "else" if blocks else None


def _build_twin(cfg: _OpConfig, name: str, kind: str, art: dict, sources: dict, main_label: str,
                built: Optional[str], build_context) -> Optional[dict]:
    """Build the twin of ``kind`` (``"ref_blocks"`` or ``"else"``) for the build ``built`` of ``name`` -> the reply
    block (``ok``, ``version_id`` when it built, else ``stage`` and ``error``), or None when the tokens stood only in
    comments or strings."""
    t0 = time.monotonic()
    try:
        if kind == "ref_blocks":
            from ..inline_sass import ref_blocks
            if not any(ref_blocks.TOKEN in text for text in sources.values()):
                return None
            return _ref_blocks_twin(cfg, art, name, sources, main_label, t0, built, build_context)
        return _else_twin(cfg, art, name, sources, main_label, t0, built, build_context)
    except Exception as e:                       # noqa: BLE001  say it, record nothing
        return _failed(name, "ref_build", f"{type(e).__name__}: {e}", t0)


def _else_twin(cfg: _OpConfig, art: dict, name: str, sources: dict, main_label: str, t0: float,
               built: Optional[str], build_context=None) -> Optional[dict]:
    """The twin of ``__sass__`` blocks that all carry an else; a source in which some lack one states none
    (``stage: "coverage"``)."""
    from . import inline_sass_ref
    twins, eligibility, refusal = inline_sass_ref._twins(sources, name)
    if refusal is not None:
        rep = refusal[1] if isinstance(refusal, tuple) and isinstance(refusal[1], dict) else {}
        if rep.get("code") == "no_blocks":
            return None                          # the tokens only in comments or strings
        if rep.get("code") == "REFUSED_REF":
            return {"ok": False, "stage": "coverage", "ref_name": twin_name(name),
                    "error": rep.get("error") or "a block lacks an else body", "elapsed_ms": _ms(t0)}
        # the kernel's own build parsed these blocks, so a refusal here is the twin's alone
        return _failed(name, "ref_derive", rep.get("error") or "the reference twin did not derive", t0)
    return _twin(cfg, art, name, twins, main_label, dict(eligibility, kind="else"), t0, built, build_context)


def _ref_blocks_twin(cfg: _OpConfig, art: dict, name: str, sources: dict, main_label: str, t0: float,
                     built: Optional[str], build_context=None) -> Optional[dict]:
    from ..inline_sass import ref_blocks
    from ..inline_sass.errors import InlineSassError
    twins, nblocks = {}, 0
    try:
        for label, text in sources.items():
            n = len(ref_blocks.blocks(text.encode("utf-8"), file_label=label))
            nblocks += n
            # compact: an edit of the new branch alone leaves this text as it was, so the twin replays
            twins[label] = ref_blocks.side_str(text, "ref", file_label=label, compact=True) if n else text
    except InlineSassError as e:
        # the kernel's own build parsed these blocks, so a refusal here is the twin's alone
        return _failed(name, "ref_derive", str(e), t0)
    if not nblocks:
        return None                              # the token only in comments or strings
    return _twin(cfg, art, name, twins, main_label, {"blocks": nblocks, "kind": "ref_blocks"}, t0, built,
                 build_context)


def _twin(cfg: _OpConfig, art: dict, name: str, twins: dict, main_label: str, eligibility: dict,
          t0: float, built: Optional[str], build_context=None) -> dict:
    """Build ``twins`` as the twin (its patch when it keeps ``__sass__`` blocks) and record it for the build
    ``built`` -> the reply block. One build of a twin at a time: two requests that both ask for this source's
    reference (a page's and a run's, each on its own lane's worker process) would otherwise both patch the twin, and
    the second finds the first's record and builds nothing. The lock is the twin's own, not its build lock, which its
    build takes."""
    with _pin_lock(cfg, name):
        return _twin_locked(cfg, art, name, twins, main_label, eligibility, t0, built, build_context)


def _pin_path(data_dir: str, name: str, suffix: str) -> str:
    from .. import items
    return items.heads.kernel_lock_path(data_dir, twin_name(name))[:-len(".buildlock")] + suffix


@contextlib.contextmanager
def _pin_lock(cfg: _OpConfig, name: str):
    """_twin's lock: an flock beside the kernel write locks (items.heads.kernel_lock_path), named for the twin but not
    its write lock, so it never blocks a build of the kernel."""
    from .. import items
    handle, _state = items.heads.kernel_flock(_pin_path(cfg.data_dir, name, ".pinlock"))
    try:
        yield
    finally:
        handle.close()


def _twin_locked(cfg: _OpConfig, art: dict, name: str, twins: dict, main_label: str, eligibility: dict,
                 t0: float, built: Optional[str], build_context=None) -> dict:
    """_twin under its lock. A build of the kernel that committed before this one got the lock makes this source's
    reference another one, so nothing is built (``stage: "superseded"``). A twin already recorded for ``built``
    (another request built it while this one waited for the lock) is answered as it stands. Otherwise the twin is
    built and patched, and recorded for the build ``built`` (_note_stated) once its patch, if it has one, passed its
    verification."""
    why = _superseded(cfg, name, built)
    if why is not None:
        return _kept(name, why, t0)
    got = stated_twin(cfg, name)
    if got is not None and got[0]["built"] == built:
        rec = got[0]
        return {"ok": True, "ref_name": twin_name(name), "version_id": rec["version"],
                "blocks": eligibility.get("blocks"), "memo": "recorded",
                **({"patch_id": rec["patch_id"]} if rec.get("patch_id") is not None else {}),
                "elapsed_ms": _ms(t0)}
    from . import inline_sass_ref
    code, rep = inline_sass_ref._build_twin(
        cfg, art, name, twins, main_label, eligibility, t0,
        before_record=lambda c, ref_name, r: _patch_twin(c, ref_name, r, name=name, built=built),
        **({"build_context": build_context} if build_context is not None else {}))
    rep = rep if isinstance(rep, dict) else {}
    if rep.get("stage") == SUPERSEDED:
        return _kept(name, rep.get("error"), t0)
    if not rep.get("ok"):
        # a build that failed says why in its own error, else in the compiler's words
        build = rep.get("build") if isinstance(rep.get("build"), dict) else None
        error = ((build.get("error") or _compile_why(build)) if build else None) or rep.get("error") \
            or f"the reference build failed (HTTP {code})"
        return _failed(name, rep.get("stage") or "ref_build", error, t0, build=build)
    vid = rep.get("version_id")
    if isinstance(vid, str) and vid.startswith("patch:"):
        # the reference's own proof, so a patch whose deferred verification fails is never named as the reference the
        # source states. It joins the verification for up to its 60 s bound (inline_sass_bg.wait_patch_verification),
        # inside the twin's lock
        from . import ref_ops
        gate = ref_ops.patch_gate(cfg, vid, action="state as the reference")
        if gate is not None:
            return _failed(name, "ref_patch", (gate[1] or {}).get("error") or "the reference's patch is not verified",
                           t0)
    failure = _note_stated(cfg, name, built, vid, rep.get("patch_id"))
    if failure is not None:
        stage, why = failure
        return _kept(name, why, t0) if stage == SUPERSEDED else _failed(name, stage, why, t0)
    return {"ok": True, "ref_name": rep.get("ref_name"), "version_id": vid,
            "blocks": eligibility.get("blocks"), "memo": rep.get("memo"),
            **({"patch_id": rep["patch_id"]} if rep.get("patch_id") is not None else {}),
            "elapsed_ms": _ms(t0)}


SUPERSEDED = "superseded"

def _note_stated(cfg: _OpConfig, name: str, built: Optional[str], version, patch_id=None) -> Optional[Tuple[str, str]]:
    """Record that ``version`` is the reference the build ``built`` of ``name`` states (versions.STATED_FILE). Called
    under the twin's lock, so the newest twin build's record is the one that stays. Without a build to tie it to,
    nothing is recorded. Return (stage, reason) if superseded or the write failed."""
    from .. import items
    if not (isinstance(built, str) and built and isinstance(version, str) and version):
        return None
    rec = {"built": built, "version": version, **({"patch_id": patch_id} if patch_id is not None else {})}
    try:
        # A patch and its verification can outlast the kernel build they started on. Exclude a head
        # commit only for the final check and record rename, without waiting on the kernel's compile.
        with items.writing(cfg.data_dir):
            why = _superseded(cfg, name, built)
            if why is not None:
                return SUPERSEDED, why
            atomic_write_bytes(os.path.join(cfg.workdir, name, versions.STATED_FILE), json.dumps(rec).encode(),
                               create_mode=0o600, fsync=False, mkdir=True)
    except (OSError, items.ItemError) as e:
        return "ref_record", (f"Could not record the reference for {name!r} in {versions.STATED_FILE} ({e}). "
                              "Check the work directory and send the request again.")
    return None


def stated_twin(cfg: _OpConfig, name: str) -> Optional[Tuple[dict, dict]]:
    """``(record, descriptor)`` of the reference ``name``'s current build states, or None (versions.stated_reference)."""
    return versions.stated_reference(cfg.data_dir, cfg.workdir, name)


def build_stated(cfg: _OpConfig, name: str):
    """``ref_set {name, _stated: true}``: build the reference ``name``'s current build states, without pinning
    anything -> the reply: that build's twin block (``ref_twin`` for else bodies, ``ref_blocks`` for ``__ref__``
    blocks, none when the source states no reference), ``ref_pin`` and, as every ref_set reply, ``stated`` once the
    twin is built (ref_ops._op_ref_set). The page sends it while its compare chooser points at this source's reference
    or "vs plain CUDA" shows it. It runs on the twin's lane (serve/lanes.py), so a build of the kernel can commit
    meanwhile; then the twin is that older build's and is not recorded (``stage: "superseded"``)."""
    from .inline_sass_ref import _frozen_build, _ref_sources
    from .validate import refuse
    from ..versions import alias_version_id
    if twin_of(cfg, name) is not None:
        return refuse(409, "request", "part_of_kernel",
                      f"{name!r} is the reference of kernel {kernel_of(name)!r}, which builds it")
    built = alias_version_id(cfg.data_dir, name + ".json")
    art, build_context, err = _frozen_build(cfg, name, built)
    if err is not None:
        return err
    sources, main, err = _ref_sources(art, name)
    if err is not None:
        return err
    kind = _stated_in([(label, text.encode("utf-8")) for label, text in sources.items()])
    isb = art.get("inline_sass") or {}
    if kind == "else" and isb.get("compiled_out") and not isb.get("diff_blocks"):
        # every block compiled out and no __trace_diff__ block is live, so the else bodies are dead too: the
        # build is its own reference
        kind = None
    payload = {"ok": True, "stage": "done", "name": name, "version_id": built}
    if kind == "uncovered":
        payload[ELSE_KEY] = {"ok": False, "stage": "coverage", "ref_name": twin_name(name),
                             "error": "a __sass__ block lacks an else body, so the source states no reference",
                             "elapsed_ms": 0.0}
    elif kind is not None:
        out = _build_twin(cfg, name, kind, art, sources, main, built, build_context)
        if out is not None:
            payload[REPLY_KEY if kind == "ref_blocks" else ELSE_KEY] = out
    payload["ref_pin"] = _pin_state(cfg, name)
    if (payload.get("ref_pin") or {}).get("stated"):
        payload["stated"] = payload["ref_pin"]["stated"]
    return 200, payload


def pin_stated(cfg: _OpConfig, name: str):
    """``ref_set {name, version: "stated"}``: pin, by hand, the reference ``name``'s current build states, building
    it first when it is not built -> the pin's ref_set reply. Like every pin it stays until a person or an agent
    pins another or clears it; a later build of the kernel leaves it as it is."""
    rec, err = ensure_stated_twin(cfg, name)
    if err is not None:
        return err
    from . import ref_ops
    return ref_ops._op_ref_set(cfg, {"name": name, "version": rec["version"]})


def stated_version_id(cfg: _OpConfig, rec: dict) -> str:
    """The saved version the stated record ``rec`` names, as a ``version_id`` export takes it: the twin's build,
    or for a patch of the twin (``patch:<name>__ref:p<n>``) the exact instance that alias names."""
    # ensure_stated_twin already resolved the alias. It can move before the run starts.
    desc = rec.get("descriptor")
    if desc is not None:
        return versions.instance_of(desc) or desc["id"]
    version = rec["version"]
    if not version.startswith("patch:"):
        return version
    desc = versions.alias_descriptor(cfg.data_dir, version)
    return versions.instance_of(desc) or (desc or {}).get("id") or version


def ensure_stated_twin(cfg: _OpConfig, name: str) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """Return the stated record with its resolved descriptor, building the twin if necessary.
    The descriptor travels only in memory so a compare can use the same version for every leg.
    A failure returns ``(None, refusal)``. This never touches ``ref:<name>``.
    """
    from .validate import refuse
    got = stated_twin(cfg, name)
    if got is not None:
        return dict(got[0], descriptor=got[1]), None
    if twin_of(cfg, name) is not None:
        return None, refuse(409, "request", "part_of_kernel",
                            f"{name!r} is the reference of kernel {kernel_of(name)!r}, which builds it")
    code, rep = build_stated(cfg, name)
    if code != 200 or "version_id" not in rep:
        # A source refusal such as no_source is a complete HTTP 200 reply.
        return None, (code, rep)
    blk = (rep or {}).get(REPLY_KEY) or (rep or {}).get(ELSE_KEY)
    if isinstance(blk, dict) and blk.get("ok") is False:
        # a block without an else states no reference; any other failed block is a reference that did not build,
        # whose words (a compile error, a patch refusal, a newer build) say why
        uncovered = blk.get("stage") == "coverage"
        return None, (409, {"ok": False, "stage": blk.get("stage") or "ref_build",
                            "code": blk.get("code") or ("no_stated_reference" if uncovered else "ref_build"),
                            "error": blk.get("error") or f"{name!r}'s reference did not build"})
    got = stated_twin(cfg, name)
    if got is not None and got[0]["built"] == rep["version_id"]:
        return dict(got[0], descriptor=got[1]), None
    why = _superseded(cfg, name, rep["version_id"])
    if why is not None:
        return None, refuse(409, SUPERSEDED, SUPERSEDED, why)
    return None, refuse(409, "request", "no_stated_reference",
                        f"{name!r}'s current source states no reference (__sass__ else body or __ref__ block)")


def _superseded(cfg: _OpConfig, name: str, built: Optional[str]) -> Optional[str]:
    """Why a twin built for ``built`` is no longer this source's reference: the kernel is now another version than
    ``built``, else None. A reference build can finish after a newer build replaced the version that started it."""
    from ..versions import alias_version_id
    # the kernel's own aliases head, read exactly as stored
    current = alias_version_id(cfg.data_dir, f"{name}.json")
    if built and current != built:
        return f"The kernel {name!r} changed while its reference was being built. Send the request again."
    return None


def _patch_twin(cfg: _OpConfig, ref_name: str, rep: dict, *, name: str, built: Optional[str]):
    """The twin's reference version: its build, or, when it keeps ``__sass__`` blocks, the patch the
    inline_sass op makes of them -> ``(version, None)`` or ``(None, refusal reply)``. Refused when the
    kernel is no longer the version ``built``."""
    why = _superseded(cfg, name, built)
    if why is not None:
        return None, {"ok": False, "stage": SUPERSEDED, "ref_name": ref_name, "error": why}
    blocks = (rep.get("inline_sass") or {}).get("blocks") if isinstance(rep.get("inline_sass"), dict) else 0
    if not blocks:
        return rep.get("version_id"), None
    kept = _kept_patch(cfg, name, ref_name, rep)
    if kept is not None:
        rep["patch_id"] = kept
        return f"patch:{ref_name}:p{kept}", None
    from .checkout_ops import expect_now
    from .inline_sass_ops import _op_inline_sass
    # the state the twin's build made
    code, patched = _op_inline_sass(cfg, {"name": ref_name, "expect": expect_now(cfg, ref_name)})
    pid = (patched or {}).get("patch_id") if isinstance(patched, dict) else None
    if not (isinstance(patched, dict) and patched.get("ok") and pid is not None):
        why = (patched or {}).get("error") if isinstance(patched, dict) else None
        return None, {"ok": False, "stage": "ref_patch", "ref_name": ref_name,
                      "error": f"the __sass__ blocks of the reference side did not patch: "
                               f"{why or f'HTTP {code}'}",
                      **({"code": patched["code"]} if isinstance(patched, dict) and patched.get("code") else {})}
    rep["patch_id"] = pid
    return f"patch:{ref_name}:p{pid}", None


def _kept_patch(cfg: _OpConfig, name: str, ref_name: str, rep: dict) -> Optional[int]:
    """The twin's newest patch of these very bytes (the same base cubin and blocks, as a build that replayed
    has), while that patch remains active. Historical matching bytes off the stack do not make the twin's
    working subject patched, so they must be applied again."""
    if not (rep.get("cubin_sha256") and rep.get("inline_sass_store_sha256")):
        return None
    from .patches import _load_patches
    history = _load_patches(cfg.workdir, ref_name)
    recs = history.get("patches") or {}
    active = (history.get("stack") or [None])[-1]
    for pid in sorted((p for p in recs if str(p).isdigit()), key=int, reverse=True):
        rec = recs[pid]
        same = (isinstance(rec, dict) and rec.get("kind") == "inline-sass"
                and rec.get("verification") in ("passed", "pending")
                and rec.get("base_cubin_sha256") == rep["cubin_sha256"]
                and rec.get("manifest_sha256") == rep["inline_sass_store_sha256"])
        if same and int(pid) == active:
            return int(pid)
    return None


def _kept(name: str, why: Optional[str], t0: float) -> dict:
    """The twin is left to a newer build of the kernel, whose own reference it would not be."""
    return {"ok": False, "stage": SUPERSEDED, "code": SUPERSEDED, "ref_name": twin_name(name),
            "error": why, "elapsed_ms": _ms(t0)}


def _failed(name: str, stage: str, error: str, t0: float, build=None) -> dict:
    """The reply block of a twin that did not build. Nothing is recorded, and the pin is never touched."""
    return {"ok": False, "stage": stage, "ref_name": twin_name(name), "error": error,
            **({"build": _build_brief(build)} if isinstance(build, dict) else {}),
            "elapsed_ms": _ms(t0)}


def _compile_why(build: Optional[dict]) -> Optional[str]:
    """A compile failure's first error line from its stderr, where the reply names no error of its own."""
    lines = str((build or {}).get("stderr") or "").splitlines()
    first = next((ln.strip() for ln in lines if "error" in ln), None) or next((ln.strip() for ln in lines
                                                                               if ln.strip()), None)
    return f"the reference side did not compile: {first[:400]}" if first else None


def _build_brief(build: dict) -> dict:
    """The twin build's refusal, without its bulk: the compiler's words cut to their head."""
    out = {k: build[k] for k in ("stage", "code", "error", "line", "file") if build.get(k) is not None}
    if build.get("stderr"):
        out["stderr"] = str(build["stderr"])[:2000]
    return out
