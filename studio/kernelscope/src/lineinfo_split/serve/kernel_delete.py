"""/api/kernel_delete: delete a whole kernel.

A kernel's data is its items, its heads and its own files, so the delete removes those of the
kernel and of its family (its ``<name>__ref`` twin and agents' copies of either), takes the family
out of the few shared small records (``settings.json`` retention overrides, the tutorial record),
and forgets what the serve process holds of it. A comparison another kernel made with one of the
family's items as an input goes too, because its result holds that input's bytes.

A dry run answers what goes, in counts, and the subject's ``fingerprint``; the deleting call
carries it back as ``expect_fingerprint`` and refuses ``subject_changed`` when an item, a head or a
file of the family appeared or changed since. The delete holds the family's hold exclusively
(items.family.exclusive) for its whole removal, which every op that names a member, every thread
such an op leaves running and every writer of a member holds shared, so nothing of the family is
read or written while it runs. Requests on the family that have not started (waiting for a lane, a
capacity slot or a spawn) are cancelled first, whenever no work of the family that began is still
going. The delete then waits up to ``FAMILY_WAIT_S``, about a request's own budget, for work that
began to end, so another tab's reads never refuse it, and past that it refuses ``kernel_busy`` in
one sentence. A request that had started is never cancelled, and a delete that refuses behind such
work cancels nothing the serve can see. It also refuses at once while a run of the family is still
going, whose result would write the kernel back. Share links made earlier are separate copies and stay.

An agent's delete refuses when the family's runs carry evidence (an acceptance or a review);
a person's confirmed delete removes them too. A delete over /mcp, the agents' channel, takes only a
kernel agents made: every member it would take (the kernel, its twin, the copies, and a twin's own
kernel) must carry the mark that a request over /mcp made it and none the mark that a person
touched it (serve/kernel_marks.py), none may hold a draft, and none may share a pinned reference or
a comparison with a kernel agents did not make alone. Agents and people share one
workspace, and a loopback agent reads as ``human:local``, so this is what keeps an agent from
deleting a person's kernel; a kernel from before the marks has neither and counts as a person's.
Its refusal is ``not_agent_made``, and the dry run says ``would_refuse``. ``artifact_delete`` is
this delete under its older name and reply.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
import stat
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .. import items
from ..items import workspace_records
from ..names import is_reserved_name, twin_name
from .validate import _OpConfig

KERNEL_DELETE_KEYS = frozenset({"name", "scope", "version_id", "dry_run", "expect_fingerprint"})
SCOPES = ("kernel", "version", "old_versions")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")
#: how often a delete tries the families again while something holds them
_POLL_S = 0.05
_COPY_TAIL = re.compile(r"^--agent-[A-Za-z0-9_]{1,32}$")
DRAFTS_DIR = "drafts"
PRIOR_DIR = "tutorials_prior"
#: plan counts in the reply, one key per item kind (a kind missing here counts under its own name)
COUNT_KEYS = {"version": "versions", "run": "runs", "failed": "failed_runs",
              "runnote": "run_notes", "capture": "captures", "compare": "comparisons",
              "event": "history_events", "thinned": "thinned_versions",
              "memokey": "build_keys", "payload": "run_payloads", "vnote": "patch_verdicts",
              "verification": "check_outcomes"}


def _count_key(kind: str) -> str:
    return COUNT_KEYS.get(kind, kind)

# The serve this in-serve op runs in, set by dispatch around the call, so the delete can stop the
# family's runs and forget what the serve holds. None when the op is called directly (a library
# use or a test), which then reaches only the data and work dirs.
_SERVE: "contextvars.ContextVar[Optional[object]]" = contextvars.ContextVar(
    "kernel_delete_serve", default=None)


@contextlib.contextmanager
def serving(srv):
    tok = _SERVE.set(srv)
    try:
        yield
    finally:
        _SERVE.reset(tok)


class Refusal(Exception):
    """A delete refused before anything went."""

    def __init__(self, http: int, code: str, error: str, hint: Optional[str] = None,
                 stage: str = "request", extra: Optional[dict] = None):
        super().__init__(error)
        self.http, self.code, self.error, self.hint, self.stage = http, code, error, hint, stage
        self.extra = extra or {}

    def reply(self) -> Tuple[int, dict]:
        out = {"ok": False, "stage": self.stage, "code": self.code, "error": self.error}
        if self.hint:
            out["hint"] = self.hint
        out.update(self.extra)
        return self.http, out


@dataclass
class Subject:
    """What one delete removes, fixed by :func:`resolve`."""
    name: str
    family: Tuple[str, ...]
    refs: List[Tuple[str, str]] = field(default_factory=list)      # every item that goes
    counts: Dict[str, int] = field(default_factory=dict)
    members: Dict[str, Dict[str, int]] = field(default_factory=dict)   # each member's own counts
    bytes: int = 0
    evidence_runs: Tuple[str, ...] = ()
    # over /mcp: the members agents may not have made alone, each with why (_people_made), and the
    # kernels outside the family that refer to it (_outside)
    people_made: Dict[str, str] = field(default_factory=dict)
    outside: Dict[str, str] = field(default_factory=dict)
    fingerprint: str = ""
    notes: List[str] = field(default_factory=list)


# ---- what goes -------------------------------------------------------------------------------

def _check_name(name) -> str:
    from .validate import _MAX_NAME, _sanitize_name
    if not isinstance(name, str) or not name.strip():
        raise Refusal(400, "bad_name", "'name' is required: the kernel to delete")
    if len(name) > _MAX_NAME or _sanitize_name(name) != name:
        raise Refusal(400, "bad_name", f"'name' {name!r} is not a kernel name (the serve would "
                                       f"read it as {_sanitize_name(name[:_MAX_NAME])!r}); "
                                       "nothing was deleted")
    if is_reserved_name(name) or name.startswith("."):
        raise Refusal(400, "reserved_name", f"{name!r} names a shared file or directory of the "
                                            "serve, not a kernel; nothing was deleted")
    return name


def _all_items(data_dir: str, kernels):
    """Only the selected kernels, owned descendants and comparisons that depend on them."""
    from ..items import ref_index
    selected = ref_index.select(data_dir, kernels)
    every = {kind: [] for kind in items.KINDS}
    for (kind, iid), row in sorted(selected.items()):
        try:
            document = json.loads(row[7])
        except (TypeError, ValueError):
            document = {}
        if not isinstance(document, dict):
            document = {}
        document.setdefault("id", iid)
        document.setdefault("kernel", row[3])
        document.setdefault("owner", {"kind": row[4], "id": row[5]} if row[4] else None)
        if not isinstance(document.get("meta"), dict):
            document["meta"] = {}
        every[kind].append(document)
    return every, selected


def _known(cfg, name: str) -> Set[str]:
    """Kernel names from flat namespaces and indexed family candidates, without item decoding."""
    names = set()
    for root, suffix, directories in ((cfg.data_dir, ".json", False), (cfg.workdir, None, True)):
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if directories:
                        if entry.is_dir(follow_symlinks=False):
                            names.add(entry.name)
                    elif entry.name.endswith(suffix):
                        names.add(entry.name[:-len(suffix)].removesuffix(".fast"))
        except OSError:
            continue
    from ..items import ref_index
    names.update(ref_index.kernel_names(cfg.data_dir, exact=(name, twin_name(name)),
                                        prefixes=(name + "--agent-", twin_name(name) + "--agent-")))
    return {kernel for kernel in names if not is_reserved_name(kernel)}


def _family(cfg, name: str, known: Set[str]) -> Tuple[str, ...]:
    """``name``, its twin, and agents' copies of any member with their twins."""
    from . import agent_copy
    copies = agent_copy.all_copies(cfg.workdir)
    fam, todo = {name}, [name]
    while todo:
        b = todo.pop()
        new = {c for c, base in copies.items() if base == b}
        new |= {n for n in known if n.startswith(b) and _COPY_TAIL.match(n[len(b):])}
        if twin_name(b) in known:
            new.add(twin_name(b))
        for n in new - fam:
            fam.add(n)
            todo.append(n)
    return tuple(sorted(fam))


def _exists(cfg, name: str, known: Set[str]) -> bool:
    return name in known or any(os.path.lexists(os.path.join(cfg.data_dir, d, name))
                                for d in (DRAFTS_DIR, PRIOR_DIR))


_mentions = workspace_records.mentions

def _evidence(every: Dict[str, List[dict]], refs: Set[Tuple[str, str]]) -> Tuple[str, ...]:
    """The family's runs that carry evidence: a review, or an acceptance someone gave, in the run's
    row or in the fields a note of it merges into the row (items/run_items.py). The acceptance
    every Compare stores in its own row (serve/run/execute.py) is the comparison's verdict, not
    someone's say-so, so it would make every compared kernel undeletable."""
    def carries(meta) -> bool:
        return isinstance(meta, dict) and (meta.get("acceptance") is not None
                                           or meta.get("review") is not None)

    def row_carries(meta) -> bool:
        if not isinstance(meta, dict):
            return False
        if meta.get("review") is not None:
            return True
        automatic = meta.get("kind") == "sassrun" and meta.get("mode") == "compare"
        return meta.get("acceptance") is not None and not automatic
    out = {d["id"] for d in every.get("run", ())
           if ("run", d["id"]) in refs and row_carries(d["meta"])}
    for d in every.get("runnote", ()):
        o = d.get("owner") or {}
        meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
        if o.get("kind") == "run" and ("run", o.get("id")) in refs \
                and (carries(meta) or carries(meta.get("fields"))):
            out.add(o["id"])
    return tuple(sorted(out))


def _people_made(cfg, family, members) -> Dict[str, str]:
    """The kernels a delete over /mcp would take that agents may not have made alone -> ``{kernel:
    why}`` (serve/kernel_marks.py): one a person touched (``person_touched.json``), one no request
    over /mcp made (no ``made_via_mcp.json``: made at the web page, or before kernels were marked),
    and one holding a draft. A twin answers for its own kernel too, since only that kernel's ops
    write it (ref_blocks_build.write_refusal); an import merely named like a twin answers for the
    kernel of that name as well, the safe side."""
    from . import kernel_marks
    from ..names import is_twin, kernel_of
    check = list(family)
    for n in family:
        base = kernel_of(n) if is_twin(n) else None
        if base and base not in check and kernel_marks._exists(cfg, base):
            check.append(base)
    out = {}
    for n in check:
        marks = kernel_marks.read(cfg.workdir, n)
        person = marks[kernel_marks.PERSON_MARK]
        why = []
        if person is not None:
            why.append(f"a person touched it ({person.get('op') or 'a write'}"
                       + (f" at {person['at']})" if person.get("at") else ")"))
        elif marks[kernel_marks.MCP_MARK] is None:
            why.append("no request over MCP made it (it was made at the web page, or before "
                       "KernelScope marked who made a kernel)")
        if (members.get(n) or {}).get("drafts"):
            why.append("it holds a draft typed at the web page")
        if why:
            out[n] = ", ".join(why)
    return out


def _outside(cfg, family, every, member_of) -> Dict[str, str]:
    """The kernels outside the family that share a record with it and that agents may not have made
    alone -> ``{kernel: how}``: a reference pinned to a version of a member, and a comparison the
    delete takes that reads, or is stored under, a kernel outside the family. A comparison is
    judged by every kernel it reads (its ``meta.refs``, which items.ref_index indexes), wherever it
    is stored. A delete over /mcp refuses them; an agent-made one may go."""
    from . import kernel_marks
    fam = set(family)
    refs: Dict[str, List[str]] = {}
    for k in sorted(_pinning(cfg.data_dir, fam)):
        refs.setdefault(k, []).append("its reference is pinned to a version of it")
    compares = every.get("compare", ())
    if compares:
        from ..items.ref_index import item_kernel
        with items.reading(cfg.data_dir) as db:
            for d in compares:
                read = {member_of.get(("compare", d["id"]))}
                for r in (d.get("meta") or {}).get("refs") or ():
                    if isinstance(r, dict):
                        read.add(item_kernel(db, r.get("kind"), r.get("id")))
                for k in sorted(read - fam - {None}):
                    refs.setdefault(k, []).append(f"comparison {d['id']} reads both")
    return {k: ", ".join(dict.fromkeys(how)) for k, how in refs.items()
            if not kernel_marks.agent_made(cfg.workdir, k)}


def _size(path: str) -> int:
    total = 0
    for dp, _dirs, files in os.walk(path):
        for fn in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(dp, fn)).st_size
    return total


def _ident(path: str) -> str:
    try:
        st = os.lstat(path)
        if stat.S_ISDIR(st.st_mode):
            # Directory clocks also move when a read fills its derived cache. The
            # enumerated authored paths below detect actual additions and edits.
            return f"{st.st_dev}:{st.st_ino}:{st.st_mode}"
        return f"{st.st_dev}:{st.st_ino}:{st.st_mode}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"
    except FileNotFoundError:
        return "absent"
    except OSError as e:
        return f"unreadable:{e.errno}"


def _tree_ident(root: str, *, ignored=()) -> List[Tuple[str, str]]:
    out = [(".", _ident(root))]
    if os.path.islink(root):
        return out
    # compared resolved, because ``root`` is the workdir as the serve was given it and an ignored
    # path (product_cache.owner_directory) is resolved
    ignored = {os.path.realpath(p) for p in ignored if p}
    for dp, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if os.path.realpath(os.path.join(dp, name)) not in ignored]
        for fn in dirs + files:
            p = os.path.join(dp, fn)
            out.append((os.path.relpath(p, root), _ident(p)))
    return sorted(out)


def _own_files(cfg, n: str) -> List[str]:
    """Every file of kernel ``n`` outside its items and heads: its artifacts, its work dir, its
    drafts and priors, and the proof sidecars a writer records beside its artifacts and the
    artifact's staging file a killed save leaves, named by the functions the writers use
    (versions._proof_sidecar, nofollow.staging_path) so a delete never leaves one behind."""
    from ..nofollow import staging_path
    from ..versions import _proof_sidecar
    arts = [os.path.join(cfg.data_dir, n + ".json"), os.path.join(cfg.data_dir, n + ".fast.json")]
    return arts + [os.path.join(cfg.workdir, n), os.path.join(cfg.data_dir, DRAFTS_DIR, n),
                   os.path.join(cfg.data_dir, PRIOR_DIR, n), staging_path(arts[0])] + [
        _proof_sidecar(p) for p in arts]


def _tool_tmp(cfg, n: str) -> str:
    """The tool temp dir the ops on kernel ``n`` use, named by the function that names it for them
    (toolbox.op_tmp_path). A failure must be reported because its sources may remain there."""
    from .. import toolbox
    try:
        return toolbox.op_tmp_path(os.path.join(cfg.workdir, n))
    except OSError as exc:
        raise items.ItemError('delete_cleanup', f'tool temp dir cannot be removed safely: {exc}') from exc


def _head_ident(data_dir: str, kernel: str, name: str) -> str:
    return hashlib.sha256(items.database.encode(items.heads.read(data_dir, kernel, name)).encode()).hexdigest()


def resolve(cfg, name, scope="kernel", version_id=None, *, alone: bool = False) -> Subject:
    """What deleting ``name`` removes, or a :class:`Refusal` (a bad or unknown name, a project's
    kernel, a scope this build does not delete). ``alone``: ``name`` only, not its family (an op
    taking back the kernel it just made, whose copies and twin are not its)."""
    if scope not in SCOPES:
        raise Refusal(400, "bad_scope", f"'scope' must be one of {', '.join(SCOPES)}")
    if scope != "kernel":
        raise Refusal(501, "scope_unsupported", f"scope {scope!r} is not deleted by this build; "
                                                "delete the whole kernel (scope 'kernel')")
    if version_id is not None:
        raise Refusal(400, "bad_request", "'version_id' goes with scope 'version' only")
    name = _check_name(name)
    from .artifact_ops import _project_owner
    owner = _project_owner(cfg, name)
    if owner is not None:
        raise Refusal(400, "project_owned",
                      f"kernel {name!r} is built by project {owner[0]!r} target {owner[1]!r}; "
                      "remove the target from the project, then delete the kernel",
                      hint="edit the project's targets (project_save), or delete the project")
    known = _known(cfg, name)
    if not _exists(cfg, name, known):
        raise Refusal(404, "unknown_artifact", f"no kernel {name!r}: no item, head or file names it",
                      hint="list_kernels (GET /api/status `kernels`) names the kernels")
    family = (name,) if alone else _family(cfg, name, known)
    fam = set(family)
    every, publications = _all_items(cfg.data_dir, fam)
    # the indexed selection already holds every owned item and dependent comparison
    refs = sorted((kind, d["id"]) for kind, docs in every.items() for d in docs)
    counts = {_count_key(k): 0 for k in items.KINDS}
    members = {n: {} for n in family}
    member_of = _member_of(every)
    nbytes = 0
    for kind, iid in refs:
        counts[_count_key(kind)] = counts.get(_count_key(kind), 0) + 1
        m = members.get(member_of.get((kind, iid)))
        if m is not None:
            m[_count_key(kind)] = m.get(_count_key(kind), 0) + 1
        nbytes += publications[kind, iid][8] or 0
    drafts = 0
    for n in family:
        for p in _own_files(cfg, n):
            nbytes += _size(p) if os.path.isdir(p) else (
                os.lstat(p).st_size if os.path.isfile(p) else 0)
        with contextlib.suppress(OSError):
            mine = sum(1 for f in os.listdir(os.path.join(cfg.data_dir, DRAFTS_DIR, n))
                       if f.endswith(".json"))
            drafts += mine
            if mine:
                members[n]["drafts"] = mine
    counts["drafts"] = drafts
    evidence = _evidence(every, set(refs))
    from ..product_cache import owner_directory
    facts = {
        "scope": "kernel", "name": name, "family": sorted(family), "items": refs,
        "publications": [(kind, iid, publications[kind, iid][2]) for kind, iid in refs],
        "heads": {n: {h: _head_ident(cfg.data_dir, n, h)
                      for h in items.heads.names(cfg.data_dir, n)} for n in family},
        "files": {n: [_ident(p) for p in _own_files(cfg, n)] for n in family},
        "work": {n: _tree_ident(os.path.join(cfg.workdir, n),
                               ignored=(owner_directory(cfg.workdir, n),)) for n in family},
        "drafts": {n: _tree_ident(os.path.join(cfg.data_dir, DRAFTS_DIR, n)) for n in family},
        "priors": {n: _tree_ident(os.path.join(cfg.data_dir, PRIOR_DIR, n)) for n in family},
        "evidence": list(evidence)}
    fp = hashlib.sha256(("kernel-delete@2\0" + json.dumps(facts, sort_keys=True))
                        .encode()).hexdigest()
    notes = []
    if any(n in _offered_names(cfg.data_dir) for n in family):
        notes.append("A deleted tutorial is not offered again.")
    # only a delete over /mcp asks who made it, so the page's delete reads nothing more
    mcp = _over_mcp(cfg)
    return Subject(name=name, family=family, refs=refs, counts=counts, members=members,
                   bytes=nbytes, evidence_runs=evidence,
                   people_made=_people_made(cfg, family, members) if mcp else {},
                   outside=_outside(cfg, family, every, member_of) if mcp else {},
                   fingerprint=fp, notes=notes)


def _over_mcp(cfg) -> bool:
    """Whether this delete came over /mcp, the agents' channel (the in-serve op's ``via_mcp``)."""
    return bool(getattr(cfg, "via_mcp", False))


def _member_of(every: Dict[str, List[dict]]) -> Dict[Tuple[str, str], Optional[str]]:
    """``{(kind, id): the kernel it is of}``: its own ``kernel``, else its owner's, transitively."""
    docs = {(k, d["id"]): d for k, ds in every.items() for d in ds}
    out: Dict[Tuple[str, str], Optional[str]] = {}
    for ref in docs:
        seen, cur = set(), ref
        while cur in docs and cur not in seen and not docs[cur].get("kernel"):
            seen.add(cur)
            o = docs[cur].get("owner") or {}
            cur = (o.get("kind"), o.get("id"))
        out[ref] = docs[cur].get("kernel") if cur in docs else None
    return out


# ---- the shared small records ----------------------------------------------------------------

def _offered_names(data_dir: str) -> List[str]:
    from ..items.workspace_records import TutorialError, read_offered
    try:
        rec = read_offered(data_dir)
    except (OSError, ValueError, TutorialError):
        return []
    names = rec.get("names") if isinstance(rec, dict) else None
    return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []


def _close_tutorials(data_dir: str, family: Set[str]) -> Optional[str]:
    """Take the family out of the tutorial record's lists and upgrade history, keeping ``names``
    (the do-not-offer-again mark). The closed history keeps only the moment, because its entries
    name the deleted versions. -> why it could not, or None."""
    from ..items.workspace_records import TUTORIAL_FILE as OFFERED_FILE, TutorialError, read_offered, write_offered
    try:
        rec = read_offered(data_dir)
    except (OSError, ValueError, TutorialError) as e:
        return f"data/{OFFERED_FILE} is unreadable ({e}), so its entries of this kernel stay"
    if rec is None:
        return None
    if not isinstance(rec, dict):
        return f"data/{OFFERED_FILE} is not a record, so its entries of this kernel stay"
    new = workspace_records.redact_tutorials(rec, family)
    if new != rec:
        write_offered(data_dir, {k: v for k, v in new.items() if k != "schema"})
    return None


def _drop_overrides(data_dir: str, family: Set[str], srv) -> None:
    """Drop the family's ``retention.targets`` overrides from ``settings.json``, under the serve's
    settings lock when the serve is there (its writer holds it)."""
    path = os.path.join(data_dir, "settings.json")

    lock = getattr(srv, "settings_lock", None) or contextlib.nullcontext()
    with lock, workspace_records.settings_guard(data_dir):
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except FileNotFoundError:
            return
        except ValueError:
            # The serve reads an unparsable settings file as no settings at all
            # (server._load_settings), so it holds no override this delete could leave in force.
            return
        if not isinstance(doc, dict):
            return
        new = workspace_records.redact_settings(doc, family)
        if new == doc:
            return
        doc = new
        if srv is not None:
            srv._write_settings_file(doc)         # the serve's writer, as its settings ops use
        else:
            from rsi_core.io import atomic_write_json
            atomic_write_json(path, doc, indent=1, sort_keys=True)


def _named(row, family) -> bool:
    """Whether an import event or a campaign is of a member, by its kernel ``name`` field."""
    return isinstance(row, dict) and row.get("name") in family


def _forget_ledgers(cfg, family: Set[str]) -> None:
    """Remove the family's import events and CompileIQ campaigns under their writers' locks. A
    delete over /mcp matches them by their kernel ``name`` field only, so another kernel's row that
    merely holds a member's name as a string (a function named like it) stays."""
    from rsi_core.io import locked
    from . import compileiq_ops, import_records
    from .validate import _atomic_output
    match = _named if _over_mcp(cfg) else _mentions
    path = import_records._events_path(cfg.data_dir)
    with locked(path, mkdir=False):
        try:
            with open(path, "rb") as f:
                content = f.read()
        except FileNotFoundError:
            content = b''
        redacted = workspace_records.redact_import_events(content, family, match=match)
        if redacted != content:
            with _atomic_output(path, "wb", fsync=False) as f:
                f.write(redacted)
    if os.path.exists(compileiq_ops._ledger_path(cfg.workdir)):
        with compileiq_ops._ledger_locked(cfg.workdir) as campaigns:
            for cid in [cid for cid, row in campaigns.items() if match(row, family)]:
                campaigns.pop(cid)


# ---- the serve process -----------------------------------------------------------------------

def _going(cfg, fam) -> List[str]:
    """The ids of this workspace's runs of ``fam`` (sanitized names, as every run record stores
    its kernel) still going, whose results would write a kernel of it back."""
    from . import run_pending
    fam = set(fam)
    here = os.path.abspath(cfg.data_dir)   # another person's kernel of the same name is theirs
    return run_pending.going(lambda e: _sanitized(e.name) in fam and (
        e.data_dir is None or os.path.abspath(e.data_dir) == here))


#: the states of a run that a delete may cancel instead of refusing behind it: it has not started
#: (queued, or admitted with its job not yet sent), or a cancel has already ended it
_YIELDING = frozenset(("queued", "admitted", "starting", "cancelled"))


def _runs_refusal(cfg, name: str, fam) -> Optional["Refusal"]:
    """runs_in_flight while a run of ``fam`` is still going, whose result would write it back."""
    going = _going(cfg, fam)
    if not going:
        return None
    return Refusal(409, "runs_in_flight",
                   f"{len(going)} run(s) of {name!r} are still going ({', '.join(going)}) and "
                   "would write it back when they finish; nothing was deleted",
                   hint="cancel them (cancel) or wait for them to finish, then delete")


def _before(cfg, s: Subject) -> None:
    """Under the family's exclusive hold, before anything goes: refuse while a run of the family is
    still going (its result would write the kernel back), and stop this process's early runs of it
    and forget its parked phase-A builds (a phase B of the family holds the family while it runs,
    so none is running now). The GPU boots this process's builds carry for a Run stop too, a
    committed upgrade's included, since no Run of it comes now (serve/run_preboot.superseded).
    Builds in the kernel's lane workers carry theirs there, and they stop with those workers
    (:func:`_stop_workers`). Its Runs' dispatch stamps go only once the kernel has
    (:func:`_delete`), so a delete that refuses leaves its Runs' boots their stamps."""
    from . import early_run, phased, run_preboot
    r = _runs_refusal(cfg, s.name, s.family)
    if r is not None:
        raise r
    for n in s.family:
        early_run.abort_named(n, workdir=cfg.workdir)
        phased.drop_name(n, workdir=cfg.workdir)
        run_preboot.superseded(n, cfg.workdir)


#: why the serve log says a deleted kernel's worker was retired
_RETIRE_WHY = "their kernel was deleted"


def _pinning(data_dir: Optional[str], family: Set[str]) -> Set[str]:
    """The kernels outside ``family`` whose reference is pinned to a version of one of its
    members. Their operations read that version, so the delete holds their families while it
    removes it."""
    if not data_dir:
        return set()
    from .op_kernels import _alias_owner
    return {k for k in items.heads.kernels(data_dir)
            if k not in family and set(_alias_owner(data_dir, "ref:" + k)) & family}


def _stamp(lane: dict) -> tuple:
    """The other kernels the lane's worker may keep memos of (worker_pool's ``_lane_pin``)."""
    return ((lane.get("worker") or {}).get("pin") or (None, ()))[1]


def _stamped(srv, family: Set[str]) -> Set[str]:
    """The kernels outside ``family`` whose lane workers are stamped with one of its members."""
    from .lanes import _lane_artifact
    if not hasattr(srv, "lanes_here"):
        return set()
    with srv._lanes_lock:
        named = {_lane_artifact(ln["key"]) for ln in srv.lanes_here() if family.intersection(_stamp(ln))}
    return named - family - {None}


def _stop_workers(srv, family: Set[str]) -> List[Tuple[dict, dict]]:
    """Take the deleted kernels' idle workers off their lanes and stop them where they stand
    (worker_pool's ``stop_lane_worker``), and the workers stamped with one of them because an
    operation of theirs may have read it (worker_pool's ``_lane_pin``), leaving other kernels and
    the zygote warm -> the stopped ``(lane, worker)`` pairs. A stopped worker
    runs nothing and no request reaches it, so nothing of the family runs or is read from one
    past the removal. Its kill waits for the process to exit, several hundred ms for a warm
    worker, so it runs beside the removal without holding the reply (:func:`_retire_stopped`). A
    busy lane refuses, and the workers already stopped are retired all the same."""
    from .lanes import _lane_artifact
    family = set(family)
    with srv._lanes_lock:
        lanes = [ln for ln in srv.lanes_here() if _lane_artifact(ln["key"]) in family
                 or family.intersection(_stamp(ln))]
    stopped: List[Tuple[dict, dict]] = []
    try:
        for ln in lanes:
            with srv._lanes_lock:
                if ln.get('worker') is None:
                    continue
            if not ln['lock'].acquire(blocking=False):
                raise items.ItemError('kernel_busy', 'The kernel worker is still retiring its tools.')
            try:
                with srv._lanes_lock:
                    if ln.get("busy") is not None:
                        raise items.ItemError('kernel_busy', 'The kernel worker is still busy.')
                w = srv.stop_lane_worker(ln)
                if w is not None:
                    stopped.append((ln, w))
            finally:
                ln["lock"].release()
    except BaseException:
        _retire_stopped(srv, stopped)
        raise
    return stopped


def _retire_stopped(srv, stopped: List[Tuple[dict, dict]]) -> Optional[threading.Thread]:
    """Kill, reap and sweep the stopped workers on a thread of their own, and cancel the GPU runs
    their journals name -> that thread, or None when there are none. A problem is logged, because
    the delete may have answered by then; a worker its kill could not end stays registered for the
    shutdown's."""
    if not stopped:
        return None

    def run():
        for ln, w in stopped:
            try:
                _killed, problems = srv._discard_lane_worker(ln, kill=True, reason=_RETIRE_WHY,
                                                             worker=w)
            except Exception as exc:  # noqa: BLE001 -- logged; the shutdown retires what is left
                problems = [f"{type(exc).__name__}: {exc}"]
            if problems:
                print(f"[serve] lane {ln.get('key')}: the deleted kernel's worker "
                      f"pid={getattr(w['proc'], 'pid', None)} left cleanup: {'; '.join(problems)}",
                      file=sys.stderr, flush=True)
    t = threading.Thread(target=run, daemon=True, name="kscope-delete-retire")
    t.start()
    return t


# ---- the delete ------------------------------------------------------------------------------

def delete(cfg, s: Subject, srv=None) -> Dict[str, int]:
    """Purge under the family's lifetime lease; native SQLite owns crash recovery -> the counts of
    what went."""
    from . import run_pending
    with items.family.exclusive(cfg.data_dir, s.family, what="kernel_delete"), \
            contextlib.ExitStack() as held:
        # The kernels whose reference pins a version of the family read it in their own workers,
        # and those whose workers are stamped with it may keep memos of it, so none of their
        # operations runs while the family goes (their running ones are waited for, as the
        # family's own are), and _stop_workers then stops the stamped workers.
        pinning = (sorted(_pinning(cfg.data_dir, set(s.family)) | _stamped(srv, set(s.family)))
                   if srv is not None else [])
        try:
            held.enter_context(items.family.exclusive(cfg.data_dir, pinning, what="kernel_delete",
                                                      wait_s=FAMILY_WAIT_S))
        except items.family.FamilyBusy:
            raise _busy(pinning, cfg.data_dir) from None
        run_pending.forget_finished(lambda e: _sanitized(e.name) in s.family)
        return _delete(cfg, s, srv)


def _delete(cfg, s: Subject, srv) -> Dict[str, int]:
    family = set(s.family)
    if srv is not None:
        # killed beside the removal: a stopped worker never runs again, and a lock it holds
        # goes with it rather than holding the removal up
        _retire_stopped(srv, _stop_workers(srv, family))
    # Shared records and private tool products are edited before the durable removal.
    # A failed cleanup leaves the kernel claim available for a named retry.
    from . import build_watch, pipe_ops, power_store
    for kernel in family:
        power_store.forget_kernel(cfg.data_dir, kernel)
    reason = _close_tutorials(cfg.data_dir, family)
    if reason:
        raise items.ItemError("delete_cleanup", reason)
    _drop_overrides(cfg.data_dir, family, srv)
    _forget_ledgers(cfg, family)
    build_watch.forget_family(family)
    pipe_ops.forget(cfg, family)            # its view memos and queued listings, beyond the hooks
    touched = [os.path.join(cfg.data_dir, name) for name in
               ("settings.json", "tutorials_offered.json", "import_events.jsonl", "power_artifacts.jsonl")]
    touched.append(os.path.join(cfg.workdir, "compileiq_campaigns.json"))
    items.sync_files([p for p in touched if os.path.isfile(p)], [cfg.data_dir, cfg.workdir])
    from ..product_cache import SERVE_MEMOS
    owned = []
    for kernel in s.family:
        owned.extend((kernel, path) for path in _own_files(cfg, kernel))
        # with the memos a serve keeps beside the kernels (product_cache.pickle_memo_dir)
        owned.extend((kernel, path) for path in (_tool_tmp(cfg, kernel), os.path.join(cfg.workdir, ".tool-scratch", kernel),
                                                         os.path.join(cfg.workdir, ".climb", kernel),
                                                         os.path.join(cfg.workdir, SERVE_MEMOS, kernel)))
    # retire_kernels runs the items.forget_index hooks, and the serve's own hook drops what it
    # keeps in memory of the family (its sources and cubins, source comments and op log)
    removed = items.retire_kernels(cfg.data_dir, s.family, paths=owned)
    from . import run_preboot
    for kernel in s.family:
        run_preboot.forget_stamps(cfg.workdir, kernel)      # its Runs' dispatch stamps, now that it is gone
    counts = {_count_key(kind): 0 for kind in items.KINDS}
    for kind, _iid in removed:
        counts[_count_key(kind)] += 1
    counts["drafts"] = s.counts.get("drafts", 0)
    return counts


def _plan_reply(s: Subject) -> dict:
    notes = list(s.notes)
    if s.evidence_runs:
        n = len(s.evidence_runs)
        notes.append(f"{n} run{'s' if n != 1 else ''} with an acceptance or a review "
                     f"go{'es' if n == 1 else ''} too.")
    return {"counts": dict(s.counts), "bytes": s.bytes, "family": list(s.family), "kept": [],
            "members": {n: dict(c) for n, c in s.members.items()}, "notes": notes}


def op_kernel_delete(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Delete a whole kernel: every version, run, capture, comparison, history entry, draft, plan and head of it and of its family (its `__ref` twin, agents' copies). `dry_run: true` returns the plan and its `fingerprint`, with `would_refuse` when this caller's delete would refuse; the deleting call carries it as `expect_fingerprint`. Over /mcp it deletes only kernels that a request over /mcp made and nothing else touched since, and none that shares a pinned reference or a comparison with a kernel agents did not make alone (`not_agent_made`, serve/kernel_marks.py)."""
    from .run import req400
    from .validate import unknown_keys
    err = unknown_keys(body, KERNEL_DELETE_KEYS, "kernel_delete")
    if err is not None:
        return err
    name = body.get("name")
    scope = body.get("scope") if body.get("scope") is not None else "kernel"
    if not isinstance(scope, str):
        return req400("'scope' must be 'kernel', 'version' or 'old_versions'")
    if body.get("dry_run") is not None and not isinstance(body.get("dry_run"), bool):
        return req400("'dry_run' must be true or false")
    expect = body.get("expect_fingerprint")
    if expect is not None and (not isinstance(expect, str) or not _FINGERPRINT_RE.match(expect)):
        return req400("'expect_fingerprint' must be the fingerprint a dry run returned "
                      "(64 lowercase hex digits)")
    vid = body.get("version_id")
    if vid is not None and not isinstance(vid, str):
        return req400("'version_id' must be a version id string")
    try:
        s = resolve(cfg, name, scope, vid)
    except Refusal as r:
        return r.reply()
    if body.get("dry_run") is True:
        out = {"ok": True, "stage": "plan", "dry_run": True, "scope": scope, "name": name,
               "fingerprint": s.fingerprint, "plan": _plan_reply(s)}
        r = _caller_refusal(cfg, name, s)
        if r is not None:
            # this caller's real delete would refuse so, whatever fingerprint it sends
            out["would_refuse"] = {"code": r.code, "error": r.error, "hint": r.hint}
        return 200, out
    if expect is None:
        return req400("'expect_fingerprint' is required to delete: run with dry_run: true "
                      "first and pass back its fingerprint")
    return _delete_guarded(cfg, name, expect, scope, vid)


def _sanitized(name) -> Optional[str]:
    """A run's kernel name as the family holds it (validate._req_name's sanitizer), so a run named
    in another spelling is still the kernel's."""
    from .validate import _sanitize_name
    return _sanitize_name(name) if isinstance(name, str) and name else None


#: how long a delete waits for the other requests on the family to end, about a request's own
#: budget: a confirmed delete outwaits another tab's page-load reads, and an op taking back the
#: kernel it just made outwaits that kernel's phase B to its next checkpoint (catalog_ops.py:_undo_create)
FAMILY_WAIT_S = 30.0


def _busy(names, data_dir) -> "Refusal":
    """kernel_busy, saying in one sentence what still holds the family, as far as the serve sees."""
    from .lanes import _lane_artifact, _lane_holder
    fam = {_sanitized(n) for n in names}
    # a helper an op left running (items.heads.carried) is no lane's holder, so it names itself
    what = [f"its {w}" for w in items.family.helpers(data_dir, fam)]
    srv = _SERVE.get()
    if srv is not None:
        with srv._lanes_lock:
            holders = [_lane_holder(ln) for ln in srv.lanes_here()
                       if _lane_artifact(ln["key"]) in fam]
        what += sorted({f"{h['op']} on {h['name']}" for h in holders
                        if h and h.get("op") and h["op"] not in ("kernel_delete", "artifact_delete")})
    doing = ", ".join(what) if what else "another request"
    return Refusal(409, "kernel_busy",
                   f"Nothing was deleted, because {doing} is still running on this kernel; "
                   "delete it again when that ends.",
                   hint="To delete it now, cancel what is running first.",
                   stage="conflict")


def _refusal_before(cfg, name: str, expect: Optional[str], scope, vid) -> Optional["Refusal"]:
    """The refusals a delete can make before it takes any lock or asks anything to stop -> the
    first, or None: a fingerprint that no longer matches, this caller's own refusal (an /mcp
    delete of a kernel a person may have made, an agent's of runs that carry evidence), a run of
    the family still going (which no wait for the family would outlast). They are asked again
    under the locks, which decide."""
    try:
        s = resolve(cfg, name, scope, vid)
    except Refusal:
        return None                 # the locked path refuses it with its own words
    r = _subject_refusal(cfg, name, s, expect)
    if r is not None and r.code == "subject_changed":
        r.extra = dict(r.extra or {}, fingerprint=s.fingerprint)
    return r or _runs_refusal(cfg, name, s.family)


def _subject_refusal(cfg, name: str, s, expect: Optional[str]) -> Optional["Refusal"]:
    if expect is not None and s.fingerprint != expect:
        return Refusal(409, "subject_changed",
                       f"kernel {name!r} changed since that plan was made (an item, a head or a "
                       "file of it appeared or changed); nothing was deleted",
                       hint="run the dry run again, review it, and confirm with its fingerprint",
                       stage="conflict")
    return _caller_refusal(cfg, name, s)


#: how many members a not_agent_made refusal names before it counts the rest
_NAMED_MEMBERS = 8


def _listed(rows: Dict[str, str]) -> str:
    out = [f"{n}: {why}" for n, why in rows.items()]
    more = len(out) - _NAMED_MEMBERS
    return "; ".join(out[:_NAMED_MEMBERS]) + (f"; and {more} more" if more > 0 else "")


def _caller_refusal(cfg, name: str, s) -> Optional["Refusal"]:
    """This caller's refusal of the delete of ``s``, whatever its fingerprint, or None: over /mcp a
    kernel agents may not have made alone (:func:`_people_made`) or one another such kernel refers
    to (:func:`_outside`), and an agent's (or an /mcp) delete of runs that carry evidence."""
    mcp = _over_mcp(cfg)
    if mcp and s.people_made:
        return Refusal(403, "not_agent_made",
                       f"kernel {name!r} may hold a person's work ({_listed(s.people_made)}). Over "
                       "MCP, kernel_delete takes only kernels that a request over MCP made and "
                       "nothing else touched since, the kernel, its __ref twin and its copies alike; "
                       "nothing was deleted",
                       hint="a person can delete it from the kernel list in the web page",
                       stage="trust")
    if mcp and s.outside:
        return Refusal(403, "not_agent_made",
                       f"kernel {name!r} shares records with a kernel agents did not make alone "
                       f"({_listed(s.outside)}), which the delete would change; nothing was deleted",
                       hint="a person can delete it from the kernel list in the web page",
                       stage="trust")
    actor = getattr(cfg, "actor", None) or ""
    if s.evidence_runs and (mcp or actor.startswith("agent:")):
        return Refusal(400, "evidence_runs",
                       f"kernel {name!r} has runs that carry evidence (an acceptance or a review): "
                       f"{', '.join(s.evidence_runs)} — an agent cannot delete them; nothing was "
                       "deleted", hint="ask a person to delete it from the kernel list")
    return None


@contextlib.contextmanager
def family_locked(cfg, name: str, scope="kernel", vid=None, *, alone: bool = False):
    """Hold every member's family exclusively (items.family.exclusive) and every member's write
    lock, in sorted order, and resolve the family again under them -> ``(Subject, the named
    kernel's lock handle)``. Every op that names a member holds its family shared for the whole
    op, and so does every thread such an op leaves running and every writer of a member
    (items.heads.kernel_lock), so while the delete holds them nothing of the family is read or
    written. A member that joins the family later (a first build of ``<name>__ref``, an agent's
    copy) is made by an op that names the member's base (the kernel, or the copy for its twin),
    whose family the delete holds, or it is found by the next resolve and held on a further try.

    The families use an exclusive wait bounded by ``FAMILY_WAIT_S``. Active requests and real writing helpers
    keep their native leases until their final writes; cache tasks waiting to start own none.
    An inline take-back already owns its new family's exclusive request lease.
    The writer locks are tried once. A bad name refuses before anything is held.
    """
    from ..items.buildlock import build_lock
    want = set(resolve(cfg, name, scope, vid, alone=alone).family) | {name}
    with contextlib.ExitStack() as st:
        locks: Dict[str, object] = {}
        for _attempt in range(4):
            _take_families(cfg, st, want, FAMILY_WAIT_S)
            for n in sorted(want - set(locks)):
                lk = st.enter_context(build_lock(cfg.data_dir, n, blocking=False))
                if getattr(lk, "busy", False):
                    raise Refusal(409, "kernel_busy",
                                  f"kernel {n!r} is being written by a writer outside any op; "
                                  "nothing was deleted",
                                  hint="delete again once that write has ended", stage="conflict")
                locks[n] = lk
            s = resolve(cfg, name, scope, vid, alone=alone)
            if set(s.family) <= set(locks):
                yield s, locks[name]
                return
            want |= set(s.family)
    raise Refusal(409, "family_busy", f"the family of {name!r} kept changing while the delete "
                                      "locked it; nothing was deleted",
                  hint="run the dry run again, review it, and confirm with its fingerprint",
                  stage="conflict")


def _take_families(cfg, st, want: Set[str], wait_s: float) -> None:
    """Every selected family exclusively, with the ordinary bounded busy refusal. A request holds
    its families shared from its admission (dispatch.py records them as ``run.family_kernels``),
    so each try first cancels the serve's requests on them that have not started. It does so only
    while the serve sees no other work of the families going, a run of them that began or one
    whose result is still to come, because a delete that refuses behind such work must leave the
    requests alone. The check and the cancels are one hold of the lanes lock, so no request
    starts between them. Work that began is never cancelled: the loop outwaits it up to
    ``wait_s``, then refuses. A delete over /mcp cancels nothing, because the serve cannot tell an
    agent's request from a person's on loopback: it refuses kernel_busy while any request on the
    families is queued or running."""
    from ..items import family
    from .lanes import KERNEL_DELETE
    srv = _SERVE.get()
    roots = {family.root(n) for n in want}
    deadline = time.monotonic() + wait_s
    while True:
        if srv is not None and _over_mcp(cfg):
            with srv._lanes_lock:
                runs = [r for r in srv._live_runs_locked(here=True)
                        if roots & {family.root(n) for n in r.family_kernels or ()}]
            if runs:
                what = ", ".join(sorted({f"{r.get('op')} on {r.get('name')}" for r in runs}))
                raise Refusal(409, "kernel_busy",
                              f"Nothing was deleted, because a request is queued or running on this "
                              f"kernel ({what}), and a delete over MCP cancels no request.",
                              hint="cancel your own requests (cancel) or wait for them, then delete "
                                   "again", stage="conflict")
        elif srv is not None and not _going(cfg, want):
            with srv._lanes_lock:
                runs = [r for r in srv._live_runs_locked(here=True)
                        if roots & {family.root(n) for n in r.family_kernels or ()}]
                if all(r.state in _YIELDING for r in runs):
                    for r in runs:
                        srv._run_move(r, "cancel", by=getattr(cfg, "actor", None),
                                      reason=KERNEL_DELETE)
        try:
            st.enter_context(family.exclusive(cfg.data_dir, sorted(want),
                                              what="kernel_delete", wait_s=0))
            return
        except family.FamilyBusy:
            if time.monotonic() >= deadline:
                raise _busy(want, cfg.data_dir) from None
        time.sleep(_POLL_S)


def _delete_guarded(cfg, name: str, expect: Optional[str], scope="kernel", vid=None):
    """The delete under every family member's write lock (:func:`family_locked`), guarded by
    ``expect`` -> ``(code, reply)``."""
    early = _refusal_before(cfg, name, expect, scope, vid)
    if early is not None:
        return early.reply()
    try:
        with family_locked(cfg, name, scope, vid) as (s, _):
            r = _subject_refusal(cfg, name, s, expect)
            if r is not None:
                raise r
            srv = _SERVE.get()
            _before(cfg, s)
            counts = delete(cfg, s, srv)
    except Refusal as r:
        code, out = r.reply()
        if r.code == "subject_changed":
            out["fingerprint"] = s.fingerprint
        return code, out
    except items.ItemError as exc:
        return Refusal(409 if exc.code == "kernel_busy" else 503, exc.code, str(exc),
                       stage="cleanup").reply()
    return 200, {"ok": True, "stage": "done", "scope": scope, "name": name,
                 "family": list(s.family), "deleted": counts}
