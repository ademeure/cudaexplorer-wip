"""An agent's own copy of a target (docs/EXPERIMENT_TREE.md §4.1). An agent's
``checkout`` lands on ``<name>--agent-<id>``, never a person's working copy.
Ownership is a marker file (``agent_copy.json``), never the name, and the id is
the transport's ``agent:<id>``, never the body's.

A target an agent made itself (``kernel_new``, or a first ``propose_version``)
carries ``agent_own.json`` instead, and that agent's checkout restores it in
place. The first write by any other principal drops the claim, so from then on
the agent gets a copy as for any person's target.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, Optional, Tuple

from rsi_core.io import atomic_write_json, note_rename

from ..items.copy_keys import MARKER, MAX_MARKER_BYTES, SCHEMA, SEP, read_marker
from ..names import _MAX_NAME

MAX_AID = 32
_AID_BAD = re.compile(r"[^A-Za-z0-9_]+")
_COPY_RE = re.compile(r"^(?P<base>.+)--agent-(?P<aid>[A-Za-z0-9_]{1,%d})$"
                      % MAX_AID)


def _h(s: str, n: int) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def agent_id(actor) -> Optional[str]:
    """An ``agent:<id>``'s id as a name part, or None; a sanitized id carries a
    hash of the raw one, so ``my.bot`` and ``my/bot`` never share a copy."""
    if not (isinstance(actor, str) and actor.startswith("agent:")):
        return None
    raw = actor[len("agent:"):]
    clean = _AID_BAD.sub("_", raw).strip("_")
    if not clean:
        return None
    if clean == raw and len(clean) <= MAX_AID:
        return clean
    return clean[:MAX_AID - 7].rstrip("_") + "_" + _h(raw, 6)


def copy_name(name: str, aid: str) -> str:
    """``<name>--agent-<aid>`` within the name cap (hashed when too long)."""
    suffix = SEP + aid
    room = _MAX_NAME - len(suffix)
    if len(name) <= room:
        return name + suffix
    return name[:room - 9] + "_" + _h(name, 8) + suffix


def write_marker(workdir: str, name: str, owner: str, copy_of: str,
                 *, data_dir: Optional[str] = None, **extra) -> None:
    """Claim a copy before anything else is written; ``extra`` makes a repeat a no-op."""
    if data_dir is not None:
        from .. import items
        from ..items.buildlock import build_lock
        with build_lock(data_dir, name), items.heads.preparing(data_dir, (name,)):
            items.heads.claim(data_dir,name)
            with items.heads.update(data_dir, name, 'agent_copy') as document:
                document.clear()
                document.update(schema=SCHEMA, owner=owner, copy_of=copy_of)
            return write_marker(workdir, name, owner, copy_of, **extra)
    import secrets
    d = os.path.join(workdir, name)
    doc = {"schema": SCHEMA, "owner": owner, "copy_of": copy_of, **extra}
    if not os.path.isdir(d) or _empty_dir(d):
        # a new copy appears whole by one rename, never ownerless
        tmpd = os.path.join(workdir, f".{name}.claim-{secrets.token_hex(4)}")
        os.makedirs(tmpd)
        _write_json(os.path.join(tmpd, MARKER), doc)
        if os.path.isdir(d):
            os.rmdir(d)                     # an ownerless empty dir only
        os.rename(tmpd, d)
        note_rename(d)                      # the new directory's entry in workdir
        return
    _write_json(os.path.join(d, MARKER), doc)


def _write_json(path: str, doc: dict) -> None:
    atomic_write_json(path, doc, fsync_dir=True)


def _empty_dir(d: str) -> bool:
    try:
        return not os.path.islink(d) and os.path.isdir(d) and not os.listdir(d)
    except OSError:
        return False


def _name_in_use(workdir: str, data_dir: Optional[str], name: str) -> bool:
    """Whether anything of target ``name`` exists."""
    d = os.path.join(workdir, name)
    if os.path.lexists(d) and not _empty_dir(d):
        return True
    if not data_dir:
        return False
    from ..versions import artifact_claimed
    if artifact_claimed(data_dir, name):
        return True
    from .catalog_ops import catalogued
    if name in catalogued(data_dir):
        return True
    al = family_aliases(data_dir, [name])
    return any(k in al for k in (name + ".json", "current:" + name)) or any(
        k.startswith(f"patch:{name}:p") for k in al)


OWN_MARKER = "agent_own.json"
OWN_SCHEMA = "kernelscope/agent-own@1"


def made_by(workdir: str, name: str) -> Optional[str]:
    """The ``agent:<id>`` that made target ``name`` and is still its only writer, or None."""
    if not (isinstance(name, str) and name and workdir) or SEP in name:
        return None
    if os.path.islink(os.path.join(workdir, name)):
        return None
    from ..items.views import read_json_stat
    d, _st = read_json_stat(os.path.join(workdir, name, OWN_MARKER),
                             cap=MAX_MARKER_BYTES)
    if (isinstance(d, dict) and d.get("schema") == OWN_SCHEMA
            and agent_id(d.get("owner")) is not None):
        return d["owner"]
    return None


def note_made(workdir: str, name: str, actor) -> None:
    """At a target's creation: an agent's new target is its own, and anyone
    else's clears a claim left in a reused work dir."""
    d = os.path.join(workdir, name)
    if agent_id(actor) is None or SEP in name:
        _drop_claim(workdir, name)
        return
    if os.path.islink(d) or not os.path.isdir(d):
        return
    _write_json(os.path.join(d, OWN_MARKER),
                {"schema": OWN_SCHEMA, "owner": actor})


def _drop_claim(workdir: str, name: str) -> None:
    p = os.path.join(workdir, name, OWN_MARKER)
    if not os.path.islink(os.path.join(workdir, name)) and os.path.lexists(p):
        os.unlink(p)


def _writes(op_name: str, body) -> bool:
    """Does this request change the target: its working copy, a launch plan, its reference
    or its stored launch? Reads and previews do not, so a person watching an agent's
    kernel leaves the claim alone."""
    if not isinstance(body, dict) or any(body.get(k) is True for k in
                                         ("dry_run", "dump_only", "plan_only")):
        return False
    if op_name == "sass_textedit":
        from .textedit import readonly_intent
        return not readonly_intent(body)     # the page's Check writes nothing
    if op_name in WRITE_OPS or op_name in ("plan_trust", "plan_header_clone",
                                           "import_launch"):
        return True
    if op_name == "inline_sass_ref":
        return body.get("inspect") is not True
    if op_name == "plan_header":
        return body.get("source") is not None
    if op_name == "plan":
        return any(body.get(k) is not None for k in ("source", "copy_from", "update"))
    if op_name == "plan_eval":
        return body.get("source") is not None      # saved before it is evaluated
    if op_name in ("plan_generate", "plan_convert"):
        return bool(body.get("write"))
    if op_name == "sweep_plan_edit":
        return body.get("save") is True             # a preview writes nothing
    if op_name == "ref_set":
        return body.get("version") is not None or body.get("clear") is True
    if op_name == "ref_config":
        return body.get("acceptance") is not None or body.get("clear") is True
    if op_name == "launch_spec":
        return body.get("clear") is True or any(
            body.get(k) is not None for k in ("launch", "build", "seed"))
    if op_name == "ktime_marks":
        return body.get("op") not in (None, "list")
    return False


def disown(workdir: str, op_name: str, body, actor) -> None:
    """Before another principal's write op runs on an agent's own target, drop
    the claim. Dropping it early is the safe side: the agent's next checkout
    makes a copy, and a person's work is never moved."""
    try:
        if not _writes(op_name, body):
            return
        from .validate import _req_name
        name, err = _req_name(body)
        if err is not None or not name:
            return
        owner = made_by(workdir, name)
        if owner is not None and owner != actor:
            _drop_claim(workdir, name)
    except OSError:
        pass


def landing(workdir: str, name: str, actor, data_dir: Optional[str] = None,
            *, version_id=None
            ) -> Tuple[str, Optional[str], Optional[str]]:
    """``(target, copy_of, refusal)`` for this principal's ``checkout {name}``."""
    aid = agent_id(actor)
    if aid is None:
        return name, None, None
    if made_by(workdir, name) == actor:
        return name, None, None             # its own target: no one else's work stands on it
    m = read_marker(workdir, name)
    if m is not None and m["owner"] == actor:
        return name, m["copy_of"], None
    if m is None and data_dir and SEP in name and version_id:
        from ..versions import holders
        # Cleanup erases the old claim too. A live saved state and this principal's generated
        # destination establish a new copy, including hashed names, without trusting a suffix.
        sources = set()
        for holder in holders(data_dir, version_id):
            claim = read_marker(workdir, holder)
            base = claim["copy_of"] if claim is not None else holder
            if copy_name(base, aid) == name:
                sources.add(base)
        if len(sources) == 1 and not _name_in_use(workdir, data_dir, name):
            return name, next(iter(sources)), None
    base = m["copy_of"] if m is not None else name
    land = copy_name(base, aid)
    lm = read_marker(workdir, land)
    if lm is not None:
        if lm["owner"] == actor and lm["copy_of"] == base:
            return land, base, None
        return land, base, (f"{land} is another principal's copy "
                            f"({lm['owner']}), not yours")
    if _name_in_use(workdir, data_dir, land):
        return land, base, (f"a target named {land} exists and is not your "
                            "copy; it is never overwritten")
    return land, base, None


def all_copies(workdir: str) -> Dict[str, str]:
    out = {}
    try:
        names = os.listdir(workdir)
    except OSError:
        return out
    for n in names:
        if SEP in n and not n.startswith("."):
            m = read_marker(workdir, n)
            if m is not None:
                out[n] = m["copy_of"]
    return out


def copies_of(data_dir: str, workdir: str, name: str) -> Dict[str, str]:
    """Only a named target's copies, with the raw ownership marker confirming each candidate."""
    from ..items import copy_keys
    marker = read_marker(workdir, name)
    base = marker['copy_of'] if marker is not None else name
    out = {}
    for candidate in copy_keys.selected(data_dir, base):
        marker = read_marker(workdir, candidate)
        if marker is not None and marker['copy_of'] == base:
            out[candidate] = base
    return out


def family_aliases(data_dir: str, names) -> dict:
    """The part of ``versions.alias_map`` that the kernels ``names`` hold: ``current:<name>``
    from each one's ``current`` head and every alias in its ``aliases`` head (strings only), read
    from those kernels' heads alone. An alias lives in its own kernel's head
    (``versions._by_kernel`` groups writes by ``alias_kernel``), so this is exactly what
    alias_map holds for these kernels, without reading every kernel's heads. A name that is not a
    kernel name holds nothing, as alias_map never lists it."""
    from .. import items
    out = {}
    for k in dict.fromkeys(n for n in names if isinstance(n, str) and n):
        try:
            cur = items.heads.read(data_dir, k, "current").get("version")
            doc = items.heads.read(data_dir, k, "aliases")
        except items.ItemError as e:
            if e.code == "bad_head":
                continue
            raise
        if isinstance(cur, str) and cur:
            out["current:" + k] = cur
        al = doc.get("aliases") if isinstance(doc.get("aliases"), dict) else {}
        out.update((a, v) for a, v in al.items() if isinstance(a, str) and isinstance(v, str))
    return out


def family(workdir: str, name: str) -> list:
    """``name``, the target it copies, and that target's copies."""
    m = read_marker(workdir, name)
    base = m["copy_of"] if m is not None else name
    out = [name] + ([base] if base != name else [])
    out += sorted(c for c, b in all_copies(workdir).items()
                  if b == base and c not in out)
    return out


def label(name: str, copy_of: Optional[str]) -> Optional[str]:
    """``"Codex's copy of transpose_banks"`` for a copy, else None."""
    if not copy_of:
        return None
    m = _COPY_RE.match(name or "")
    who = m.group("aid") if m else "an agent"
    return f"{who[:1].upper()}{who[1:]}'s copy of {copy_of}"


def new_name_refusal(workdir: str, data_dir: str, name: str) -> Optional[str]:
    """Why a new target may not be named ``name``, or None."""
    if not (isinstance(name, str) and SEP in name):
        return None
    from ..versions import artifact_claimed
    if read_marker(workdir, name) is not None or artifact_claimed(data_dir, name):
        return None
    # a target derived from an owned copy (its `__ref`) is the copy's
    if any(name.startswith(c + "__") for c in all_copies(workdir)):
        return None
    return (f"{SEP!r} is reserved for agents' own copies, which only an "
            "agent's checkout makes; choose another name")


# ops that write or move a target: an agent with its own copy uses them on the copy
WRITE_OPS = frozenset((
    "recompile", "recompile_upgrade", "sass_textedit", "inline_sass",
    "kbox_reschedule", "compileiq_apply", "patch_history", "checkout", "reset"))


def use_your_copy(workdir: str, op_name: str, body, actor):
    """409 ``use_your_copy`` for an agent's write op on a target it has a copy of, else None."""
    try:
        if op_name not in WRITE_OPS or not isinstance(body, dict):
            return None
        aid = agent_id(actor)
        if aid is None:
            return None
        if any(body.get(k) is True for k in ("dry_run", "dump_only",
                                             "plan_only")):
            return None
        from .validate import _req_name
        raw = body.get("name")
        if not (isinstance(raw, str) and raw):
            return None
        name, err = _req_name(body)
        if err is not None or not name or read_marker(workdir, name):
            return None
        if made_by(workdir, name) == actor:
            return None                     # its own target, even with an older copy of it
        if any(name.startswith(c + "__") for c in all_copies(workdir)):
            return None                     # a copy's own derived target
        cp = copy_name(name, aid)
        m = read_marker(workdir, cp)
        if not (m and m["owner"] == actor and m["copy_of"] == name):
            return None
        return 409, {"ok": False, "stage": "trust", "code": "use_your_copy",
                     "name": name, "copy": cp, "nothing_changed": True,
                     "error": f"Nothing changed: {name} is a person's target "
                              f"and you have your own copy of it, {cp}; "
                              f"use name {cp!r} (a checkout of one of "
                              f"{name}'s states goes there too)"}
    except Exception:
        return None
