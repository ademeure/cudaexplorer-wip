"""The SASS trace build memo: a finished ``SasstraceBuild`` kept on disk under a content key, so a repeat
press skips 2.6-3.7 s of dump/edit/apply. ktime/memo.py's rules hold: the key covers every input or there
is no memo, a record is used only when key, material and cubin sha256 all match and the code that made
it is the code this process runs (``code_identity``), a record is plain data (``<key>.json`` and the raw
``<key>.bin`` it points into, ``ktime.memo.write_record``) whose decoder makes only the classes of a
table, and a failed store never fails a run. It runs where ktime's does
(``ktime.memo.carried``). ``KSCOPE_SASSTRACE_MEMO=0`` disables it.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import importlib
import os
import sys
from typing import Any, Dict, Optional

from rsi_core import identity

from .. import code_identity
from ..ktime import memo as _kmemo
from ..nofollow import write_bytes_nofollow

# @2: plain data (a JSON manifest and a raw blob) in place of a pickle.
MEMO_SCHEMA = "kernelscope/sasstrace-build-memo@2"
MEMO_DIRNAME = ".sasstrace_memo"
RECORD_SUFFIX = _kmemo.RECORD_SUFFIX
BLOB_SUFFIX = _kmemo.BLOB_SUFFIX
_OWN_MODULES = ("lineinfo_split.sasstrace.model", "lineinfo_split.sasstrace.emit",
                "lineinfo_split.sasstrace.driver", "lineinfo_split.sasstrace.addrmap")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def enabled() -> bool:
    """On where ktime's memo may keep a record (``_kmemo.carried``: live mode), unless
    ``KSCOPE_SASSTRACE_MEMO`` turns it off."""
    if not _kmemo.carried():
        return False
    return os.environ.get("KSCOPE_SASSTRACE_MEMO", "1").strip().lower() not in ("0", "false", "no", "off")


def memo_dir(workdir: str, name: str = MEMO_DIRNAME) -> str:
    """Where the memo called ``name`` keeps its records: the serve owner's directory, else beside
    ``workdir``. The CUDA trace's build memo (trace_memo.py) keeps its own here too."""
    from rsi_core import serve_mode
    if serve_mode.owned_memos():
        return serve_mode.session_memo_dir(name)
    return os.path.join(workdir, name)


def allowed_classes() -> Dict[tuple, type]:
    table = _kmemo.allowed_classes()
    for name in _OWN_MODULES:
        mod = importlib.import_module(name)
        for cls in _kmemo.own_classes(mod):
            table[(name, cls.__qualname__)] = cls
    return table


def key_material(cubin: bytes, function: str, planning: dict) -> Optional[dict]:
    """Everything the build depends on, as one JSON object; None when any part cannot be named."""
    if not enabled():
        return None
    # identity_key answers None itself whenever it cannot name the tool chain, so only an absent
    # KernelBox is expected here (fail closed: no memo)
    try:
        from kerneltools import workflow_pool
    except ImportError:
        return None
    workflow_key = workflow_pool.identity_key()
    # the code is named by the record (code_identity), not the key
    if not workflow_key or not code_identity.known():
        return None
    try:
        args = _kmemo.json_ready(planning)
    except Exception:                          # noqa: BLE001 — fail closed
        return None
    return {
        "schema": MEMO_SCHEMA,
        "cubin_sha256": _sha(cubin),
        "function": str(function),
        "planning": args,
        "workflow_identity": workflow_key,
        # the nvdisasm the build's rows are decoded by, as ktime's key names it
        "decoder": _kmemo.decoder_identity(),
    }


key_of = _kmemo.key_of


@dataclasses.dataclass
class Loaded:
    key: str
    build: Any
    built_at: str
    path: str


def load(memo_root: str, material: Optional[dict], workdir: str) -> Optional[Loaded]:
    """The memoized build for ``material`` with its cubin written to ``workdir/applied.cubin``, or None.
    A record that fails a check is removed."""
    if material is None:
        return None
    key = key_of(material)
    from ..ktime import plan as _plan
    try:
        _plan.stall_modules("cfg", "analyze_deps")
    except Exception:                      # noqa: BLE001 — no solver checkout
        pass
    try:
        classes = allowed_classes()
    except Exception:                      # noqa: BLE001 — an engine that does not import has no memo
        return None
    rec = _kmemo.read_record(memo_root, key, MEMO_SCHEMA, material, classes, what="sasstrace memo")
    if rec is None:
        return None
    if not code_identity.holds(memo_root, rec.get("code")):
        return None                        # other code made it: a miss, and it stays for that code
    from .driver import SasstraceBuild
    path = os.path.join(memo_root, key + RECORD_SUFFIX)
    build = rec.get("value")
    if type(build) is not SasstraceBuild or type(build.cubin) is not bytes \
            or _sha(build.cubin) != rec.get("cubin_sha256"):
        return _kmemo.refused(memo_root, key, path, _kmemo.MemoRefused(
            "the record holds no SASS-trace build of these cubin bytes"), "sasstrace memo")
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, "applied.cubin")
    write_bytes_nofollow(out, build.cubin)
    build = dataclasses.replace(build, cubin_path=out)
    write_bytes_nofollow(os.path.join(workdir, "MEMO_HIT"), (key + "\n").encode())
    return Loaded(key=key, build=build, built_at=str(rec.get("built_at") or ""), path=path)


def store(memo_root: str, material: Optional[dict], build) -> Optional[str]:
    """Keep ``build`` under its key -> the key, or None. Advisory: any failure is swallowed."""
    if material is None:
        return None
    key = key_of(material)
    try:
        code = code_identity.record(memo_root)
        if code is None:
            return None
        head = {"schema": MEMO_SCHEMA, "key": key, "material": material, "code": code,
                "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "cubin_sha256": _sha(build.cubin)}
        _kmemo.write_record(memo_root, key, head, build, allowed_classes())
        identity.sweep(memo_root, max_bytes=_kmemo.SMALL_KEEP_BYTES, every_s=_kmemo.SWEEP_EVERY_S)
        return key
    except Exception as exc:                   # noqa: BLE001 — a cache
        if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
            print(f"[sasstrace memo] not stored: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
