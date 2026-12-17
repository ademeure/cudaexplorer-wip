"""The kernel catalog ops (docs/CATALOG.md): ``kernel_new`` (a permanent scratch
kernel from a template or posted source; an existing name refuses),
``kernel_meta`` (a scratch kernel's ``archived`` and ``tags``) and
``project_meta`` (a project's ``category`` and ``archived``, written through
``project_save``).

Each kernel's row is its ``meta`` head (catalog_heads.py), and
``<data_dir>/kernel_meta.json`` (``lineinfo-split/kernel-meta@1``) is the view of them::

    {"schema": "lineinfo-split/kernel-meta@1",
     "kernels": {"<artifact name>": {"archived": true, "archived_ns": N,
                                      "tags": ["probe"]}}}

A short metadata transaction serializes its writers. An unreadable head refuses every write
and the rows read as empty. A row with ``tags`` is explicit; otherwise the name
default applies (``probe``/``smoke`` at a word end), the product's only name rule.
``kernel_new`` writes an explicit empty list, so a typed name is never hidden by
what it contains.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple

from .. import items, versions
from .. import catalog_heads as _heads
from ..names import RESERVED_NAME_CODE, RESERVED_NAME_HINT, reserved_name_error, scratch_name_error
from . import kernel_templates as _tpl
from .validate import _OpConfig, _sanitize_name, refuse, unknown_keys

META_FILE = "kernel_meta.json"
META_SCHEMA = _heads.META_SCHEMA

# the name default: a letter right after the tag makes another word (smokestack)
NAME_TAGS = ("probe", "smoke")
_NAME_TAG_RE = {t: re.compile(t + r"(?![a-z])") for t in NAME_TAGS}

_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_MAX_TAGS = 16
_MAX_NAMES = 500
_MAX_CATEGORY = 64

# A new kernel's name: exactly the names the sanitizer keeps unchanged. A node
# test pins this against webui/catalog.js.
NEW_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_-]{0,62}[A-Za-z0-9])?$")


def name_tags(name: str) -> List[str]:
    n = str(name or "").lower()
    return [t for t in NAME_TAGS if _NAME_TAG_RE[t].search(n)]


def new_name_error(name) -> Optional[str]:
    """Why ``name`` cannot name a NEW kernel, or None."""
    if not isinstance(name, str) or not name:
        return "a name is required"
    if not NEW_NAME_RE.match(name):
        return ("use 1-64 letters, digits, '-' or '_', starting and ending "
                "with a letter or digit")
    if "__" in name:
        return ("'__' is reserved for names CUDA Explorer derives (references, "
                "variants, project targets)")
    if name.lower().endswith("index"):
        return "a name ending in 'index' collides with a catalog file"
    if "--agent-" in name:
        return ("'--agent-' is reserved for agents' own copies, which only an "
                "agent's checkout makes")
    if _sanitize_name(name) != name:        # implied by the regex
        return "the serve would store this name differently"
    return None


class MetaUnreadable(RuntimeError):
    """A kernel's metadata head exists but cannot be parsed."""


def load_meta(data_dir: str) -> dict:
    """``{name: row}`` for display: unreadable reads as empty (fail open)."""
    try:
        return _heads.meta_rows(data_dir)
    except items.ItemError:
        return {}


@contextlib.contextmanager
def locked_meta_row(data_dir: str, name: str):
    """Exclusive read-modify-write of ``name``'s row, yielding it; a body exception skips the
    write-back, and an emptied row removes the head. Unreadable raises before the body runs."""
    try:
        with items.family.ensure(data_dir, name, what="kernel_meta"), items.writing(data_dir) as db:
            if not items.heads.alive(data_dir, name):
                raise items.ItemError("kernel_gone", f"kernel {name!r} is gone")
            row = items.heads.read(data_dir, name, _heads.META)
            yield row
            if row:
                items.written.note(name)        # who wrote the kernel (items/written.py)
                db.execute("INSERT INTO heads(kernel,name,document,generation) VALUES(?,?,?,1) ON CONFLICT(kernel,name) DO UPDATE "
                           "SET document=excluded.document,generation=heads.generation+1",
                           (name, _heads.META, json.dumps(row)))
            else:
                db.execute("DELETE FROM heads WHERE kernel=? AND name=?", (name, _heads.META))
    except items.ItemError as e:
        if e.code == "head_unreadable":
            raise MetaUnreadable(f"the metadata of {name!r} is unreadable ({e})") from None
        raise


def default_tags(name: str, kernel: Optional[str] = None) -> List[str]:
    """The name default for one catalog row: its kernel name, else the artifact name."""
    return name_tags(kernel or name)


def effective(name: str, row: Optional[dict],
              kernel: Optional[str] = None) -> dict:
    """``archived`` and the effective ``tags`` (explicit, else the name default)."""
    row = row if isinstance(row, dict) else {}
    tags = row.get("tags")
    explicit = isinstance(tags, list)
    return {"archived": row.get("archived") is True,
            "tags": list(tags) if explicit else default_tags(name, kernel),
            "tags_source": "store" if explicit else "name"}


def _index_rows(data_dir: str) -> list:
    try:
        return _heads.picker_rows(data_dir)
    except items.ItemError:
        return []


def _row_name(row: dict) -> Optional[str]:
    f = row.get("file")
    return f[:-len(".json")] if isinstance(f, str) and f.endswith(".json") \
        else None


def scratch_decorate(data_dir: str, rows: list) -> None:
    """Add catalog fields to /api/subjects scratch rows in place, sparsely."""
    meta = load_meta(data_dir)
    for r in rows:
        if not isinstance(r, dict):
            continue
        name = _row_name(r)
        if not name:
            continue
        row = meta.get(name) or {}
        eff = effective(name, row, r.get("kernel"))
        if eff["tags"]:
            r["tags"] = eff["tags"]
        if eff["archived"]:
            r["archived"] = True
        if row.get("compare_default") is True:
            r["compare_default"] = True
        tut = row.get("tutorial")
        if isinstance(tut, dict):
            # a shipped tutorial's order and title, for the picker
            r["tutorial"] = tut


def _project_claims(cfg, *, cached=True):
    from .project_owners import claims_all
    yield from claims_all(cfg.data_dir, cached=cached)


def claimed_names(cfg) -> Dict[str, Tuple[str, str]]:
    """All reserved names; later projects win, recorded names before derived."""
    out = {}
    for recorded, derived in _project_claims(cfg):
        names = dict(recorded)
        for name, owner in derived:
            names.setdefault(name, owner)
        out.update(names)
    return out


def catalogued(data_dir: str) -> Dict[str, Optional[str]]:
    """``{artifact name: the row's kernel name}`` for every index row."""
    out: Dict[str, Optional[str]] = {}
    for r in _index_rows(data_dir):
        n = _row_name(r)
        if n:
            out[n] = r.get("kernel") if isinstance(r.get("kernel"), str) \
                else None
    return out


def catalogued_of(data_dir: str, names) -> Dict[str, Optional[str]]:
    """:func:`catalogued` for ``names`` only, from their own picker heads: the same entries a
    lookup of each name in the whole catalog finds (a damaged head is still a listed row)."""
    from ..launch.records import picker_index_row
    out: Dict[str, Optional[str]] = {}
    for n in names:
        r = picker_index_row(data_dir, n)
        if isinstance(r, dict) and _row_name(r) == n:
            out[n] = r.get("kernel") if isinstance(r.get("kernel"), str) else None
    return out


def meta_of(data_dir: str, names) -> dict:
    """:func:`load_meta` for ``names`` only, from their own meta heads: a kernel the catalog
    does not list, an empty head and an unreadable one read as absent, as in the whole view."""
    from ..launch.records import listed_kernel
    out = {}
    for n in names:
        if not listed_kernel(data_dir, n):
            continue
        try:
            doc = items.heads.read(data_dir, n, _heads.META)
        except (items.ItemError, OSError, ValueError):
            continue
        if doc:
            out[n] = doc
    return out


def _is_catalogued(data_dir: str, name: str) -> bool:
    """``name in catalogued(data_dir)``, from that name's picker head alone."""
    return name in catalogued_of(data_dir, (name,))


def _name_taken(cfg, name: str, claims: Optional[Dict[str, Tuple[str, str]]] = None
                ) -> Optional[Tuple[str, str]]:
    """``(why, hint)`` when ``name`` already names something, else None. It reads that name's
    artifact file and picker head, and the projects' claims (``claims`` when the caller already
    holds :func:`claimed_names`): a stat per project, since a recorded claim can be any name."""
    if versions.artifact_claimed(cfg.data_dir, name):
        return (f"a kernel named {name!r} already exists",
                "pick another name (the kernel store is shared) — kernel_new "
                "never overwrites; propose_version {name, source} rebuilds "
                "an existing kernel (HTTP: /api/recompile)")
    if _is_catalogued(cfg.data_dir, name):
        return (f"the catalog already lists {name!r}",
                "pick another name")
    owner = (claimed_names(cfg) if claims is None else claims).get(name)
    if owner is not None:
        return (f"{name!r} is the artifact name of project {owner[0]!r} "
                f"target {owner[1]!r}", "pick another name")
    return None


def _free_name(cfg, name: str) -> Optional[str]:
    """A free name near ``name`` (``name_2``, ...), or None. Free now only: the
    store is shared."""
    stem = re.sub(r"_\d+$", "", name) or name
    claims = None
    for i in range(2, 100):
        cand = f"{stem[:64 - len(str(i)) - 1]}_{i}"
        if new_name_error(cand) is not None \
                or versions.artifact_claimed(cfg.data_dir, cand) \
                or os.path.lexists(os.path.join(cfg.workdir, cand)):
            continue
        if claims is None:          # the projects' claims are read once for every candidate
            claims = claimed_names(cfg)
        if _name_taken(cfg, cand, claims) is None:
            return cand
    return None


def _name_taken_refusal(cfg, name: str, taken: Tuple[str, str]):
    free = _free_name(cfg, name)
    hint = (f"kernel_new {{name: {free!r}}} is free now; " if free else "") + taken[1]
    return refuse(409, "request", "name_taken", taken[0], hint=hint,
                  name=name, **({"free_name": free} if free else {}))


_META_KEYS = frozenset({"name", "names", "archived", "tags"})


class _Gone(Exception):
    """Named kernels vanished between the check and the locked write."""

    def __init__(self, names):
        super().__init__(names)
        self.names = list(names)


def _names_arg(body: dict):
    if body.get("name") is not None and body.get("names") is not None:
        return None, refuse(400, "request", "bad_request",
                            "send 'name' or 'names', not both")
    raw = body.get("names") if body.get("names") is not None \
        else [body.get("name")]
    if not isinstance(raw, list) or not raw or len(raw) > _MAX_NAMES:
        return None, refuse(400, "request", "bad_request",
                            f"'names' must be a list of 1..{_MAX_NAMES} "
                            "artifact names")
    out = []
    for n in raw:
        if isinstance(n, str) and n.endswith(".json"):
            n = n[:-len(".json")]
        if not isinstance(n, str) or not n or _sanitize_name(n) != n:
            return None, refuse(400, "request", "bad_request",
                                f"{n!r} is not an artifact name")
        if n not in out:
            out.append(n)
    return out, None


def _op_kernel_meta(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Read or write a scratch kernel's catalog metadata — `archived` and `tags`; a project-owned kernel refuses (archive the project)."""
    err = unknown_keys(body, _META_KEYS, "kernel_meta")
    if err is not None:
        return err
    names, err = _names_arg(body)
    if err is not None:
        return err
    write = "archived" in body or "tags" in body
    archived = body.get("archived")
    if "archived" in body and not isinstance(archived, bool):
        return refuse(400, "request", "bad_request",
                      "'archived' must be true or false")
    tags = body.get("tags")
    if "tags" in body:
        if not isinstance(tags, list) or len(tags) > _MAX_TAGS or not all(
                isinstance(t, str) and _TAG_RE.match(t) for t in tags):
            return refuse(400, "request", "bad_request",
                          f"'tags' must be a list of at most {_MAX_TAGS} "
                          "lowercase words (a-z, 0-9, '-', '_')")
        tags = sorted(set(tags))
    cat = catalogued_of(cfg.data_dir, names)
    unknown = [n for n in names if n not in cat
               and not versions.artifact_claimed(cfg.data_dir, n)]
    if unknown:
        return refuse(404, "request", "unknown_artifact",
                      f"no scratch kernel {', '.join(map(repr, unknown))}: "
                      "not in the catalog and no artifact file on disk",
                      hint="GET /api/subjects lists the scratch kernels",
                      detail={"unknown": unknown})
    owners = claimed_names(cfg)
    owned = {n: owners[n] for n in names if n in owners}
    if owned:
        return refuse(400, "request", "project_owned",
                      "project-owned kernel(s): " + ", ".join(
                          f"{n!r} (project {p!r} target {t!r})"
                          for n, (p, t) in owned.items()) +
                      " — a project's kernels are archived with the project",
                      hint="POST /api/project_meta {id, archived: true}",
                      detail={"owned": {n: list(v) for n, v in owned.items()}})
    if not write:
        meta = meta_of(cfg.data_dir, names)
        return 200, {"ok": True, "stage": "done",
                     "kernels": {n: effective(n, meta.get(n), cat.get(n))
                                 for n in names}}
    now = time.time_ns()
    out, written = {}, []
    try:
        for n in names:
            # The request's continuous family lease excludes deletion through the final write.
            with items.family.ensure(cfg.data_dir, n, what="kernel_meta"):
                if not items.heads.alive(cfg.data_dir, n) or not _artifact_exists(cfg, n):
                    raise _Gone([n])
                with locked_meta_row(cfg.data_dir, n) as row:
                    if archived is True:
                        if row.get("archived") is not True:
                            row["archived"] = True
                            row["archived_ns"] = now
                    elif archived is False:
                        row.pop("archived", None)
                        row.pop("archived_ns", None)
                    if tags is not None:
                        row["tags"] = tags
                    after = dict(row)
            out[n] = effective(n, after, cat.get(n))
            written.append(n)
    except MetaUnreadable as e:
        return refuse(409, "request", "catalog_unreadable",
                      f"{e} — " + (f"only {', '.join(map(repr, written))} written"
                                   if written else "nothing was written")
                      + "; repair or remove its data/heads/<name>/meta.json first")
    except _Gone as e:
        # deleted during this request, not the restart's missing-state code
        return refuse(404, "request", "artifact_deleted_during_request",
                      f"{', '.join(map(repr, e.names))} went away while this "
                      "request ran (deleted meanwhile) — " +
                      (f"only {', '.join(map(repr, written))} written" if written
                       else "nothing was written"),
                      detail={"unknown": e.names, "written": written})
    return 200, {"ok": True, "stage": "done", "kernels": out}


_PMETA_KEYS = frozenset({"id", "category", "archived"})
_PMETA_TRIES = 4


def category_error(v) -> Optional[str]:
    if v is None:
        return None
    if not isinstance(v, str) or len(v.strip()) > _MAX_CATEGORY \
            or any(ord(c) < 32 for c in v):
        return (f"a category is a short line of text (at most "
                f"{_MAX_CATEGORY} characters)")
    return None


def _op_project_meta(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Set a project's `category` and `archived` flag — fields of its project document, written through the project save path."""
    err = unknown_keys(body, _PMETA_KEYS, "project_meta")
    if err is not None:
        return err
    from .project_ops import _ID_RE, _confined, _op_project_save, \
        _projects_dir
    pid = body.get("id")
    if not isinstance(pid, str) or not _ID_RE.match(pid):
        return refuse(400, "request", "bad_request",
                      "'id' must be a valid project id")
    if "category" not in body and "archived" not in body:
        return refuse(400, "request", "bad_request",
                      "nothing to change: send 'category' and/or 'archived'")
    why = category_error(body.get("category"))
    if why:
        return refuse(400, "request", "bad_request", why)
    if "archived" in body and not isinstance(body.get("archived"), bool):
        return refuse(400, "request", "bad_request",
                      "'archived' must be true or false")
    path = _confined(_projects_dir(cfg), pid)
    for _attempt in range(_PMETA_TRIES):
        if path is None or not os.path.isfile(path):
            return refuse(404, "request", "unknown_project",
                          f"no project {pid!r}")
        try:
            with open(path) as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            return 200, {"ok": False, "stage": "load", "code": "unreadable",
                         "error": f"project {pid!r} is unreadable: {e}"}
        if not isinstance(doc, dict):
            return 200, {"ok": False, "stage": "load", "code": "unreadable",
                         "error": f"project {pid!r} is not a JSON object"}
        new = dict(doc)
        if "category" in body:
            cat = (body.get("category") or "").strip()
            if cat:
                new["category"] = cat
            else:
                new.pop("category", None)
        if "archived" in body:
            if body["archived"]:
                new["archived"] = True
            else:
                new.pop("archived", None)
        def _reply(d, ns):
            return 200, {"ok": True, "stage": "done", "id": pid,
                         "category": d.get("category"),
                         "archived": d.get("archived") is True,
                         "updated_ns": ns}
        if new == doc:
            return _reply(doc, doc.get("updated_ns"))
        req = {"id": pid, "project": new}
        stamp = doc.get("updated_ns")
        if isinstance(stamp, int) and not isinstance(stamp, bool) and stamp > 0:
            req["expect_updated_ns"] = stamp  # never 0: that means "create"
        code, saved = _op_project_save(cfg, req)
        if saved.get("ok"):
            return _reply(new, saved.get("updated_ns"))
        if saved.get("stage") == "conflict" and \
                saved.get("expected_updated_ns"):
            continue                     # the document moved: re-read, retry
        return code, saved
    return refuse(409, "conflict", "busy",
                  f"project {pid!r} kept changing under the edit — retry")


_NEW_KEYS = frozenset({"name", "template", "source", "files", "main",
                       "copy_from", "arch", "gpu_type", "nvcc_flags",
                       "defines", "verify", "dry_run"})


def _artifact_exists(cfg, name: str) -> bool:
    return (versions.artifact_claimed(cfg.data_dir, name)
            or _is_catalogued(cfg.data_dir, name))


def _copy_source(cfg, src: str):
    """kernel_new {copy_from} with no text: the original's current version's
    text and defines -> ``(source, {NAME: value}, None)`` or ``(None, None,
    refusal)``. A multi-file build or a version without text refuses."""
    from ..versions import alias_version_id, resolve_snapshot
    from . import version_source_payload
    vid = alias_version_id(cfg.data_dir, src + ".json")
    desc, art = (resolve_snapshot(cfg.data_dir, vid, require_cubin=False, kernel=src)
                 if vid else (None, None))
    if not isinstance(desc, dict) or not isinstance(art, dict):
        return None, None, refuse(409, "request", "source_required",
                                  f"{src!r} has no verified current version to copy "
                                  "the text of: send 'source' (or 'files' + 'main') "
                                  "with copy_from")
    files = art.get("files")
    if isinstance(files, list) and len(files) > 1:
        return None, None, refuse(409, "request", "source_required",
                                  f"{src!r} was built from {len(files)} files: send "
                                  "them as 'files' + 'main' with copy_from")
    code, p = version_source_payload({"id": desc.get("id") or vid}, art)
    if code != 200 or not isinstance(p.get("source"), str):
        return None, None, refuse(409, "request", "source_required",
                                  f"{src!r}'s current version records no source "
                                  "text: send 'source' with copy_from")
    defines = {}
    for tok in ((desc.get("build") or {}).get("defines") or []):
        k, eq, v = str(tok).partition("=")
        defines[k] = v if eq else None
    return p["source"], defines, None


def _copy_build_record(cfg, src: str, dst: str) -> Optional[dict]:
    """Seed ``dst``'s build record from ``src``'s, so a copy compiles like its
    original; the copied block or None."""
    from . import launch_spec as ls
    try:
        build = ls.build_view(ls.load_store(cfg.workdir, src))
    except ValueError:
        return None
    if not build:
        return None
    _set_build_record(cfg, dst, build)
    return build


def _set_build_record(cfg, name: str, build: dict) -> None:
    """Write ``build`` as ``name``'s build record before its first build."""
    from . import launch_spec as ls
    with ls.locked_record(cfg.workdir, name, cfg) as (rec, _ctl):
        rec["build"] = json.loads(json.dumps(build))


def _record_snapshot(cfg, name: str) -> Optional[bytes]:
    """The bytes of ``name``'s launch & build record, or None when it has none."""
    from . import launch_spec as ls
    try:
        with open(ls.store_path(cfg.workdir, name), "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _restore_record(cfg, name: str, raw: Optional[bytes]) -> None:
    """Put back the record :func:`_record_snapshot` read, or its absence, after a kernel_new into an
    existing work dir created nothing, so a failed request's settings never outlive it."""
    from rsi_core.io import atomic_write_bytes, locked
    from . import launch_spec as ls
    path = ls.store_path(cfg.workdir, name)
    with locked(path):
        if raw is None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
        else:
            atomic_write_bytes(path, raw, mode=0o644, fsync_dir=True)


def _request_build_settings(cfg, name: str, rbody: dict):
    """The nvcc flags and define tokens a kernel_new build of ``rbody`` compiles with, resolved as
    recompile_prepare resolves them -> ``(flags, defines)``, with ``flags`` None when the request is
    malformed (the build then refuses it) and ``defines`` None when the request sends none."""
    from ..clang_setup import validate_defines
    from .recompile_prepare import _nvcc_flags
    try:
        flags, _src, err = _nvcc_flags(cfg, name, rbody)
    except (OSError, ValueError):
        return None, None
    if err is not None:
        return None, None
    if rbody.get("defines") is None:
        return flags, None
    tokens, why = validate_defines(rbody["defines"])
    return (None, None) if why is not None else (flags, tokens)


def _save_build_flags(cfg, name: str, flags, defines=None):
    """Store a kernel_new build's nvcc flags and defines in ``name``'s build
    record, so every later build compiles the same -> ``(stored block or None,
    warning or None)``. Merged onto what is there.

    ``defines`` mirrors the compiled set: None leaves an inherited record alone,
    ``[]`` clears it (a copy's stale defines must not outlive the build that
    dropped them), a list sets it."""
    from . import launch_spec as ls
    edit = ls.build_edit_for_flags(flags) if isinstance(flags, list) else None
    if edit is None:
        return None, (f"its nvcc_flags {flags!r} were not saved to its build "
                      "settings (the record cannot hold a repeated flag): send "
                      "them again with every rebuild")
    # the resolved tokens are the record form, which validate_flags and validate_defines proved
    try:
        with ls.locked_record(cfg.workdir, name, cfg) as (rec, _ctl):
            merged, why = ls.validate_build(
                edit, rec.get("build") or {},
                policy=getattr(cfg, "nvcc_flags_policy", None))
            if why is not None:
                raise ValueError(why)
            if defines is not None:
                def_frag = ls.build_edit_for_defines(defines)
                if def_frag is not None:
                    merged["defines"] = list(def_frag["defines"])
                else:
                    merged.pop("defines", None)
            rec["build"] = merged
    except Exception as e:
        return None, (f"its nvcc_flags were not saved to its build settings "
                      f"({e.__class__.__name__}: {e}): a rebuild without "
                      "nvcc_flags compiles with the default flags")
    return dict(merged), None


def _copy_plans(cfg, src: str, dst: str) -> Tuple[list, list]:
    """Copy ``src``'s TOML launch plans (its own, else its project target's) to
    the same functions of ``dst`` through the plan op. A python plan is code
    needing its own trust grant: reported, not copied."""
    from .patches import _find_cubin
    from ..entries import entry_catalog
    from . import plan_ops as po
    from . import plan_files, plan_names
    copied, skipped = [], []
    try:
        cub = _find_cubin(cfg, dst)
        with open(cub, "rb") as f:
            entries = entry_catalog(f.read())
    except Exception as ex:
        skipped.append({"why": f"the new kernel's cubin could not be read "
                               f"({ex.__class__.__name__}), so no plan was copied"})
        return copied, skipped
    fresh_directories = {}
    for e in entries:
        sym = e.get("symbol")
        if not isinstance(sym, str):
            continue
        try:
            sub, err = plan_files.subject_of(cfg, {"name": src, "function": sym})
            if err is not None:
                continue
            fmt = plan_files.plan_format_of(sub)
            if fmt is None:
                psub = plan_files.inherited_subject(cfg, sub)
                if psub is not None:
                    sub, fmt = psub, plan_files.plan_format_of(psub)
            if fmt is None:
                continue
            if fmt != "toml":
                skipped.append({"function": sym, "why": f"a {fmt} plan is "
                                "code: copy it by hand (it needs its own "
                                "trust grant)"})
                continue
            text = plan_names._read_text(plan_files.plan_paths(sub, fmt)[0])
            if not text:
                continue
            # Copy owned inputs before the plan op evaluates its unchanged text.
            request = {"name": dst, "function": sym, "source": text,
                       "format": "toml", "allow_broken": True}
            destination, err = plan_files.subject_of(cfg, request, po.PLAN_KEYS)
            if err is not None:
                skipped.append({"function": sym, "why": str(err[1].get("error") or "refused")})
                continue
            directory = os.path.dirname(plan_files.plan_paths(destination, "toml")[0])
            if directory not in fresh_directories:
                fresh_directories[directory] = (not os.path.isdir(directory) or all(
                    name == '.inputs' for name in os.listdir(directory)))
            po._copy_plan_inputs(cfg, text, sub, destination,
                                 fresh_directory=fresh_directories[directory])
            # copied as written, broken or not (only replacing a working plan is refused)
            code, out = po._op_plan(cfg, request)
            if code == 200 and out.get("saved", out.get("ok")):
                copied.append(sym)
                why = _copy_made_up(cfg, src, sub, destination, text, out.get("path"))
                if why is not None:
                    skipped.append({"function": sym, "why": why})
            else:
                skipped.append({"function": sym,
                                "why": str(out.get("error") or "refused")})
        except Exception as ex:
            why = ex.reply[1].get("error") if isinstance(ex, po.Refusal) else ex.__class__.__name__
            skipped.append({"function": sym, "why": why})
    return copied, skipped


def _copy_made_up(cfg, src: str, sub: dict, destination: dict, text: str, path) -> Optional[str]:
    """Carry ``src``'s made-up-sizes record for ``text`` (read through the plan subject ``sub``)
    to the copy saved at ``path`` for ``destination``, so a copy (copy_from, the __ref twin) of
    an untouched generated plan warns as its original does -> None, or why the record did not
    follow. Each side's record is keyed by that side's plan identity (plan_ops._made_up_key)."""
    from . import plan_ops as po
    from .plan_names import made_up_placeholders, record_made_up
    try:
        ph = made_up_placeholders(cfg.workdir, src, po._made_up_key(sub, text)[:16])
        if ph is not None:
            record_made_up(cfg.workdir, destination["name"], os.path.basename(str(path)),
                           po._made_up_key(destination, text), ph)
    except Exception as e:
        return ("its plan was copied, but not the record that the plan's sizes are made up "
                f"({e.__class__.__name__}: {e}), so a run of the copy does not warn about them")
    return None


def _build_request_error(cfg, body: dict, files) -> Optional[Tuple[int, dict]]:
    """The recompile request rules a dry run must not skip: the file map, the
    arch/gpu_type pair, nvcc flags under the serve's policy and the verify mode.
    Pure."""
    from .validate import (_ARCH_RE, _MAX_FILES, _relpath_error,
                           _validated_arch, canon_arch)
    from .launch_spec import request_nvcc_flags
    from .nvcc_policy import validate_flags
    if files is not None:
        if len(files) > _MAX_FILES:
            return refuse(400, "request", "bad_request",
                          f"'files' has {len(files)} entries; the cap is "
                          f"{_MAX_FILES}")
        for rel, content in files.items():
            why = _relpath_error(rel)
            if why:
                return refuse(400, "request", "bad_request", why)
            if not isinstance(content, str):
                return refuse(400, "request", "bad_request",
                              f"content of {rel!r} must be a string")
        main = body.get("main")
        if main is not None and main not in files:
            return refuse(400, "request", "bad_request",
                          f"'main' {main!r} is not one of the posted files")
        if main is None and len([r for r in files
                                 if str(r).lower().endswith(".cu")]) != 1:
            return refuse(400, "request", "bad_request",
                          "cannot infer the main file — set 'main' to the "
                          "entry file's relpath")
    for k in ("arch", "gpu_type"):
        if body.get(k) is not None and not isinstance(body.get(k), str):
            return refuse(400, "request", "bad_request",
                          f"'{k}' must be a string")
    if body.get("gpu_type") is not None \
            or (cfg.gpu_type and body.get("arch") is None):
        # a GPU is selected, so the arch/GPU agreement check is pure
        _arch, aerr = _validated_arch(body, cfg)
        if aerr is not None:
            return aerr
    elif body.get("arch") is not None:
        # no GPU selected: _validated_arch would probe the boundary, which a
        # dry run must not; check the spelling, the build checks the rest
        canon = canon_arch(body["arch"])
        if canon is None or not _ARCH_RE.match(canon):
            return refuse(400, "request", "bad_request",
                          f"bad 'arch' {body['arch']!r}: must match "
                          "sm_<num>[a|f] (e.g. sm_89, sm_120a)")
    if body.get("nvcc_flags") is not None:
        flags, ferr = request_nvcc_flags(body["nvcc_flags"])
        if ferr is None:
            _flags, ferr = validate_flags(flags, policy=cfg.nvcc_flags_policy)
        if ferr is not None:
            return refuse(400, "request", "bad_request", ferr)
    if body.get("defines") is not None:
        # the build's own grammar check; {}/[] (clears) is valid
        from ..clang_setup import validate_defines
        _toks, derr = validate_defines(body["defines"])
        if derr is not None:
            return refuse(400, "request", "bad_request", f"'defines': {derr}")
    from .op_schema_keys import VERIFY_MODES
    if body.get("verify") is not None and body["verify"] not in VERIFY_MODES:
        return refuse(400, "request", "bad_request", "'verify' must be one of " + ", ".join(VERIFY_MODES))
    return None


def template_spec(template: str) -> Optional[dict]:
    """The New kernel definition for a starting manifest's template id, or None for an unknown id."""
    return _tpl.TEMPLATES.get(template)


def _template_floor(cfg, template: str, body: dict,
                    dry: bool) -> Optional[Tuple[int, dict]]:
    """A template's ``min_sm`` refuses a lower build target before the build, and its
    ``arches``, when set, any other. A dry run with no GPU selected reads an explicit
    ``arch``, a compile-only target, or the default from the cached catalog, never a
    live probe, which would make it slow. While a named boundary's catalog is not
    cached it checks nothing, since the probe the create makes may name another arch."""
    floor = int(_tpl.TEMPLATES[template].get("min_sm") or 0)
    advanced = _tpl.advanced(template)
    if not floor and not advanced:
        return None
    from rsi_core import mcp
    from .validate import (_boundary_catalog, _validated_arch, advanced_arch_refusal, canon_arch,
                           catalog_cache_only)
    if dry and body.get("gpu_type") is None \
            and (not cfg.gpu_type or body.get("arch") is not None):
        arch = body.get("arch") if isinstance(body.get("arch"), str) else getattr(cfg, "compile_only", None)
        if arch is None:
            with catalog_cache_only():
                cold = _boundary_catalog() is None and mcp.is_named_boundary()
                arch = None if cold else _validated_arch(body, cfg)[0]
        arch = canon_arch(arch) if isinstance(arch, str) else None
    else:
        arch, err = _validated_arch(body, cfg)
        if err is not None:
            return None
    if advanced and (reply := advanced_arch_refusal("kernel_new", arch)):
        return reply
    arches = _tpl.TEMPLATES[template].get("arches")
    if arches and arch and canon_arch(arch) not in arches:
        return refuse(409, "request", "template_unavailable",
                      f"the {_tpl.TEMPLATES[template]['label']} template builds for "
                      f"{' and '.join(arches)} only; this build targets {arch}")
    m = re.match(r"sm_(\d+)", str(arch or ""))
    if not m or int(m.group(1)) >= floor:
        return None
    label = _tpl.TEMPLATES[template]["label"]
    # an inline-SASS template's floor is its example's spellings, not the engine's
    what = ("'s SASS is written for"
            if "inline_sass" in _tpl.TEMPLATES[template].get("needs", ())
            else " needs")
    return refuse(409, "request", "template_unavailable",
                  f"the {label} template{what} sm_{floor} or newer; this "
                  f"build targets {arch}",
                  hint="pick a newer GPU in the header, or another template",
                  detail={"min_sm": floor, "arch": arch})


def _template_unavailable(template: str) -> Optional[Tuple[int, dict]]:
    """Refuse before the build a template needing what this serve cannot do
    (``inline_sass``: the engine and the patch chain)."""
    if "inline_sass" not in _tpl.needs(template):
        return None
    label = _tpl.TEMPLATES[template]["label"]
    from .inline_sass_ops import inline_sass_caps
    cap = inline_sass_caps()
    why = None if cap.get("available") else (cap.get("why") or "unavailable")
    if why is None:
        try:
            from ..inline_sass import patch as _patch
            ok, pwhy = _patch.available()
            if not ok:
                why = pwhy or "the inline-SASS patch chain is unavailable"
        except Exception as e:            # never read a crash as "fine"
            why = f"{e.__class__.__name__}: {e}"
    if why is None:
        return None
    return refuse(409, "request", "template_unavailable",
                  f"the {label} template patches its __sass__ block at "
                  f"creation, and this serve cannot: {why}",
                  hint="pick another template, or use a serve with the "
                       "inline-SASS engine (help {topic: \"inline_sass\"})")


def _patch_now(cfg, name: str) -> dict:
    """Patch ``name``'s ``__sass__`` blocks with the oracle gate inline -> the
    op's reply (a crash is a refusal, never a pass)."""
    from .checkout_ops import expect_now
    from .inline_sass_ops import _op_inline_sass
    try:
        # under the build lock of the build that made the state the patch lands on
        _code, out = _op_inline_sass(cfg, {"name": name, "verify": "inline",
                                           "expect": expect_now(cfg, name)})
    except Exception as e:
        return {"ok": False, "stage": "inline-sass",
                "error": f"{e.__class__.__name__}: {e}"}
    return out if isinstance(out, dict) else {"ok": False,
                                              "error": "no reply"}


def census_of_patch(p: dict, patch_id) -> dict:
    """``census_of`` for a build whose __sass__ blocks this reply patched: each kernel's insns and
    opcodes count the build's own listing, the marker twin that never runs, not the patch."""
    counted = any(isinstance(k, dict) and k.get("insns") is not None for k in p.get("kernels") or ())
    if not counted or not isinstance(patch_id, int):
        return {}
    return {"census_of": f"insns and opcodes count the build before its __sass__ blocks were patched; "
                         f"sass_range {{name, function, patch_id: {patch_id}, opcodes: true}} counts "
                         f"patch {patch_id}, which runs"}


def block_warnings(out: dict) -> list:
    """The warnings of the blocks an inline_sass reply ``out`` patched, each once, as each instance report
    carries them (inline_sass/driver.py:_instance_reports): the match's and region's, bind's (an EXIT before a
    barrier, an inserted LDGSTS guard), the patch's pin and def-use notes, and a row that keeps denormals
    (inline_sass/ftz_notes.py). A build's reply carries these and never the op's own notices, such as a
    deferred mode diff's "re-run the op"."""
    return list(dict.fromkeys(w for inst in out.get("instances") or [] if isinstance(inst, dict)
                              for w in inst.get("warnings") or []))


def _patch_info(out: dict) -> dict:
    # version_id: the state the new kernel stands on once patched (serve/undo_list.py). The rest is
    # the patch op's own time (verification holds verify_ms and wall_ms; serve_ms laps the op's wall by
    # step, the engine's whole run as one lap among the store load, persist, history and version snapshot,
    # and snapshot_ms splits the snapshot, inline_sass_apply._apply_payload), and a build's patch step
    # adds its busy-retry wait (mcp_versions._patch_this_build). Never the op's server_ms or
    # host timings: inside propose_version they count from the request's start, so the build too.
    # A successful byte check and a stored verdict for that schedule are
    # separate results. Carry both so clients can inspect the latter before a run.
    return {k: out.get(k) for k in ("patch_id", "version_id", "cubin_sha256", "verification",
                                    "schedule_verdict", "unverified_schedule",
                                    "elapsed_ms", "busy_wait_ms", "timings_ms", "serve_ms", "snapshot_ms")
            if out.get(k) is not None}


def _finish_template(cfg, name: str, template: str, rebuild=None):
    """What a template ships beyond its source, under the build lock after the
    first build -> ``(refusal or None, info)``. First its plan
    (docs/LAUNCH_PLAN.md), which must resolve or refuses ``template_plan``;
    then its ``__sass__`` blocks, patched with the oracle gate inline.

    A template that ships no plan gets the generated default saved, the one
    ``plan {name, function}`` shows, so its first run launches what the plan
    read showed rather than the run's built-in grid 1 (flows 1.1).

    A shipped plan's [defines] reach the compile, and its [sass_defines] the
    patch's ``#NAME`` rows, only once the plan is saved on a built kernel. So a
    template whose plans set them is built again with ``rebuild() -> (code,
    reply)`` before its patch, as tutorial.build_kernel does, and ``info``'s
    ``rebuilt`` holds that build's reply."""
    label = _tpl.TEMPLATES[template]["label"]
    info: dict = {}
    from . import plan_ops as po
    shipped = _tpl.plan_for(template, name)
    fn = _tpl.entry(template, name)
    what = "plan" if shipped is not None else "generated default plan"
    try:
        gen_placeholders: list = []
        if shipped is not None:
            code, out = 200, {}
            fn, text = shipped
        else:
            # terse, as the UI's "Annotated generated plans" default (off) reads it: the
            # header still names the placeholders
            code, out = po._op_plan_generate(cfg, {
                "name": name, "function": fn, "format": "toml"})
            text = out.get("source") if isinstance(out, dict) else None
            gen_placeholders = (out.get("placeholders") or []) if isinstance(out, dict) else []
        if code == 200 and isinstance(text, str):
            code, out = po._op_plan(cfg, {"name": name, "function": fn,
                                          "source": text, "format": "toml"})
    except Exception as e:
        code, out = 500, {"stage": "plan",
                          "error": f"{e.__class__.__name__}: {e}"}
    out = out if isinstance(out, dict) else {}
    ev = out.get("eval") if isinstance(out.get("eval"), dict) else {}
    if code != 200 or not out.get("saved") or out.get("broken"):
        why = ev.get("error") or out.get("error") or "the plan was not saved"
        return (200, {"ok": False, "stage": "plan", "code": "template_plan",
                      "error": f"the {label} template's {what} does not "
                               f"resolve for {fn!r}: {why}",
                      "detail": {"function": fn,
                                 "eval_stage": ev.get("stage")
                                 or out.get("stage")}}), info
    info["plan_saved"] = {"function": fn, "format": "toml",
                          "path": out.get("path")}
    if shipped is None:
        info["plan_saved"]["generated"] = True
        made_up = list(gen_placeholders)
        if made_up:
            # a run warns while the plan's text is still this one (run/default_launch.py)
            try:
                from . import plan_files
                from .plan_names import record_made_up
                from .validate import checked
                plan_subject = checked(*plan_files.subject_of(cfg, {"name": name, "function": fn}))
                record_made_up(cfg.workdir, name, os.path.basename(str(out.get("path"))),
                               po._made_up_key(plan_subject, text), made_up)
            except Exception as e:      # a run would use made-up sizes unwarned: fail closed
                return (200, {"ok": False, "stage": "plan", "code": "template_plan",
                              "error": f"the {label} template's generated default plan was "
                                       "saved, but its made-up sizes could not be recorded "
                                       f"({e.__class__.__name__}: {e})",
                              "detail": {"function": fn}}), info
            info["plan_saved"]["placeholders"] = made_up
    for fn, text in _tpl.more_plans(template, name):
        # a tutorial's other functions, each with its own shipped plan
        try:
            code, out = po._op_plan(cfg, {"name": name, "function": fn, "source": text, "format": "toml"})
        except Exception as e:
            code, out = 500, {"error": f"{e.__class__.__name__}: {e}"}
        out = out if isinstance(out, dict) else {}
        if code != 200 or not out.get("saved") or out.get("broken"):
            ev = out.get("eval") if isinstance(out.get("eval"), dict) else {}
            why = ev.get("error") or out.get("error") or "the plan was not saved"
            return (200, {"ok": False, "stage": "plan", "code": "template_plan",
                          "error": f"the {label} template's plan does not resolve for {fn!r}: {why}",
                          "detail": {"function": fn}}), info
        info.setdefault("plans_saved", []).append(fn)
    from ..tutorial import _plan_defines
    shipped_plans = ([shipped] if shipped is not None else []) + _tpl.more_plans(template, name)
    if rebuild is not None and any(_plan_defines(text) for _fn, text in shipped_plans):
        code, again = rebuild()
        if not (isinstance(again, dict) and again.get("ok")):
            why = (again or {}).get("error") if isinstance(again, dict) else None
            return (200, {"ok": False, "stage": "build", "code": "template_build",
                          "error": f"the {label} template did not build again with its plan's defines: "
                                   f"{why or 'the build failed'}",
                          "detail": {"http": code}}), info
        info["rebuilt"] = again
    if "inline_sass" in _tpl.needs(template):
        out = _patch_now(cfg, name)
        if not out.get("ok"):
            from ..inline_sass.errors import refusal_words
            return (200, {"ok": False, "stage": "inline-sass",
                          "code": out.get("code") or "template_patch",
                          "error": f"the {label} template's __sass__ block "
                                   "did not patch: " + refusal_words(out),
                          "detail": {"patch_stage": out.get("stage")}}), info
        info["inline_sass_patch"] = _patch_info(out)
        if block_warnings(out):
            info["warnings"] = block_warnings(out)     # kernel_new moves them into the reply's warnings
    return None, info


def _inline_blocks(payload) -> int:
    """``__sass__`` blocks the build's pre-pass marked, else 0."""
    note = payload.get("inline_sass") if isinstance(payload, dict) else None
    try:
        return int((note or {}).get("blocks") or 0)
    except (AttributeError, TypeError, ValueError):
        return 0


def _finish_posted(cfg, name: str) -> Tuple[dict, List[str]]:
    """Patch a posted source's marked ``__sass__`` blocks at creation ->
    ``(info, warnings)``. Unlike a template, a refusal keeps the kernel: the
    source is the user's, maybe mid-edit."""
    out = _patch_now(cfg, name)
    if out.get("ok"):
        return {"inline_sass_patch": _patch_info(out)}, block_warnings(out)
    from ..inline_sass.errors import refusal_words
    why = refusal_words(out)
    nxt = (f"fix the __sass__ blocks, then propose_version {{name: {name!r}, source}} builds and patches "
           f"them, or inline_sass {{name: {name!r}, expect: this reply's working}} patches this build again")
    return ({"inline_sass_patch": {"ok": False, "code": out.get("code"),
                                   "error": why, "next": nxt}},
            [f"its __sass__ blocks did not patch, so it cannot run until "
             f"they do (build it again in the editor): {why}"])


def _left_of(cfg, name: str) -> List[str]:
    """What of kernel ``name`` is on disk now, read back."""
    left = []
    if versions.artifact_claimed(cfg.data_dir, name):
        left.append(f"{name}.json")
    if _is_catalogued(cfg.data_dir, name):
        left.append("its catalog row")
    if os.path.lexists(os.path.join(cfg.workdir, name)):
        left.append(f"its work dir {name}/")
    return left


def _remove_new_workdir(cfg, name: str, lk=None) -> None:
    """Remove the work dir this op created, once no build writes there.

    A compile error cancels phase B without joining it, so stop and join it
    first. A build that will not stop keeps its dir while it runs, and the dir
    goes once that build ends (_remove_once_stopped). The interprocess build lock
    must cover the removal: once the async closer's lock is gone, lock again and
    remove only a dir no kernel owns. Here the op still holds the kernel's family
    exclusively, so no other serve's request or build of the name runs."""
    if lk is not None and lk.hold():
        try:
            removed, _why = _stop_then_remove(cfg, name)
        finally:
            lk.unhold()
    else:
        removed, _why = _remove_unclaimed(cfg, name)
    if not removed:
        _remove_once_stopped(cfg, name)


def _remove_unclaimed(cfg, name: str, stop_wait: Optional[float] = None,
                      end: Optional[float] = None,
                      claims: Optional[Dict[str, Tuple[str, str]]] = None) -> Tuple[bool, str]:
    """Under the build lock taken again, remove the work dir only while no kernel owns the name
    -> ``(whether the dir is gone or a kernel owns the name, why not)``. With an ``end``
    (time.monotonic), the deferred cleanup's, the lock is not waited for and the dir is not removed
    once that end has passed. ``claims`` are the projects' claims when the caller read them already
    (claimed_names)."""
    from ..items.buildlock import build_lock
    with build_lock(cfg.data_dir, name, blocking=end is None) as lk:
        if lk.busy:
            return False, "another writer of it held its build lock"
        if _name_taken(cfg, name, claims) is not None or _artifact_exists(cfg, name):
            return True, ""
        return _stop_then_remove(cfg, name, stop_wait, end)


def _remove_if_free(cfg, name: str, end: float) -> Tuple[bool, str]:
    """One try of the deferred cleanup, under the kernel's family taken exclusively, as kernel_new
    held it while it made the dir -> as _remove_unclaimed. Every request and build of the name holds
    its family shared for as long as it runs, a phase B included (phased.BackgroundPhaseB.start), in
    this process and in any other serve that shares the data dir, so while one runs this raises
    items.family.FamilyBusy and removes nothing. That is the only sign of another serve's phase B
    once its closer let go of the build lock at its cancel wait.

    Nothing in a try waits while it holds the family, so no request of the name waits behind it and
    no try outlives the cleanup's ``end``. The projects' claims are read first, outside every hold,
    because that read waits for the projects' ownership lock (project_owners._owners). Then the
    store's restore gate (which family.exclusive would otherwise wait for), the family and the build
    lock are each taken without waiting, stop_name gets IDLE_POLL_S, and the dir is not removed once
    ``end`` has passed."""
    from ..items import family
    claims = claimed_names(cfg)
    with family.hold(cfg.data_dir, [], what="kernel_new's cleanup", wait_s=0), \
            family.exclusive(cfg.data_dir, [name], what="kernel_new's cleanup", wait_s=0):
        return _remove_unclaimed(cfg, name, stop_wait=IDLE_POLL_S, end=end, claims=claims)


#: how often the cleanup looks again while something of the name still runs or holds it
IDLE_POLL_S = 0.5
#: the longest wait between tries that failed while nothing of the name ran (a lock error, or a
#: stop_name that refused for a reason phased.busy cannot see); each such try doubles the wait
RETRY_MAX_S = 30.0
#: a backstop against a bug: past this the cleanup stops and logs the dir it leaves
CLEANUP_MAX_S = 3600.0


def _remove_once_stopped(cfg, name: str) -> None:
    """Remove the work dir that a build which would not stop kept (an in-process parse on a loaded
    box can outlast STOP_WAIT_S), once nothing of the name runs: here, what stop_name waits for (a
    phase B, a split refine or a leftover dependency scan, phased.busy), and in any serve, a request
    or build that holds the kernel's family (_remove_if_free). Until then the dir stays theirs. A
    later kernel_new of the name may reuse the kept dir and fail with a slow build of its own, and
    makes no cleanup (the dir was there), so this one keeps going round until the dir is gone or a
    kernel owns the name. A try that fails while nothing runs, because a lock could not be taken or
    stop_name refused anyway, or that raises, is tried again after a wait that doubles up to
    RETRY_MAX_S, and the log names what the last try met."""
    from . import phased
    from ..items.family import FamilyBusy

    def wait_then_remove():
        end = time.monotonic() + CLEANUP_MAX_S
        wait, why = IDLE_POLL_S, "a build of it still ran"
        while time.monotonic() < end:
            try:
                if phased.busy(name, cfg.workdir):
                    done, wait, why = False, IDLE_POLL_S, "a build of it still ran"
                else:
                    done, why = _remove_if_free(cfg, name, end)
                    wait = min(2 * wait, RETRY_MAX_S)
            except FamilyBusy:
                done, wait = False, IDLE_POLL_S
                why = ("a request or a build of it, in this serve or another, or a restore of the "
                       "store, still held its family")
            except Exception as e:
                done, wait = False, min(2 * wait, RETRY_MAX_S)
                why = "%s: %s" % (e.__class__.__name__, e)
            if done:
                return
            time.sleep(wait)
        import logging
        logging.getLogger(__name__).warning("kernel_new's cleanup left %s after %.0f s (%s)",
                                            os.path.join(cfg.workdir, name), CLEANUP_MAX_S, why)
    threading.Thread(target=wait_then_remove, daemon=True,
                     name="kscope-cleanup-%s" % name).start()


#: how long a failed kernel_new's cleanup waits for the cancelled phase B to stop
STOP_WAIT_S = 30.0


def _stop_then_remove(cfg, name: str, stop_wait: Optional[float] = None,
                      end: Optional[float] = None) -> Tuple[bool, str]:
    """Stop and join the name's builds, waiting ``stop_wait`` s (STOP_WAIT_S by default), then remove
    its work dir, unless ``end`` (time.monotonic) has passed -> ``(whether they stopped and the dir
    went, why not)``."""
    from . import phased
    try:
        stopped, why = phased.stop_name(name, timeout=STOP_WAIT_S if stop_wait is None else stop_wait,
                                        workdir=cfg.workdir)
    except Exception as e:
        stopped, why = False, "stop_name raised %s: %s" % (e.__class__.__name__, e)
    if stopped and end is not None and time.monotonic() >= end:
        return False, "its time ran out before the dir could go"
    if stopped:
        shutil.rmtree(os.path.join(cfg.workdir, name), ignore_errors=True)
    return stopped, why


def _undo_create(cfg, name: str, wd_existed: bool) -> dict:
    """Remove a kernel this op just built, under the caller's build lock ->
    ``{"done", "error", "left"}``. All or nothing: the work dir goes only once
    the artifact and its row are gone. On the name alone: an older twin or copy of the
    name is not this op's to take back. The kernel's family is held exclusively for the removal
    (kernel_delete.family_locked, which turns this op's own shared hold exclusive and waits a
    while for the kernel's own phase B), as any delete holds it."""
    from . import phased
    stopped, reason = phased.stop_name(name, timeout=30.0, workdir=cfg.workdir)
    if not stopped:
        return {'done':False, 'error':reason, 'left':_left_of(cfg,name)}
    from . import kernel_delete as kd
    from .artifact_ops import _artifact_delete
    why = None
    try:
        with kd.family_locked(cfg, name, alone=True):
            code, out = _artifact_delete(cfg, name, execute=True, alone=True)
        if code != 200 or not (isinstance(out, dict) and out.get("ok")):
            why = str((out.get("error") if isinstance(out, dict) else None)
                      or f"HTTP {code}")
    except Exception as e:
        why = f"{e.__class__.__name__}: {e}"
    left = _left_of(cfg, name)
    return {"done": not left and why is None, "error": why, "left": left}


def _sass_arch(cfg, body: dict, rbody: dict) -> Optional[str]:
    """The arch the build of ``rbody`` targets when its text holds a ``__sass__`` block in code position (the
    build's own test, so a mention in a comment or a string is none), which kernel_new patches at creation,
    else None."""
    from .inline_sass_build import _has_sass_token
    texts = [rbody["source"]] if "source" in rbody else list(rbody["files"].values())
    if not any(isinstance(t, str) and _has_sass_token(t.encode("utf-8")) for t in texts):
        return None
    from .validate import _validated_arch
    arch, _err = _validated_arch(body, cfg)
    return arch


def _note_made(cfg, name: str, payload: dict) -> None:
    """Record who made the new target ``name`` (serve/agent_copy.py:note_made)."""
    from . import agent_copy
    try:
        agent_copy.note_made(cfg.workdir, name, getattr(cfg, "actor", None))
    except OSError as e:
        # without the claim the agent's checkout makes a copy, as for a person's target
        payload.setdefault("warnings", []).append(
            f"who made {name} was not recorded ({e.__class__.__name__}), so "
            "a checkout by its agent lands on a copy")


def _op_kernel_new(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Create a new scratch kernel from a template or posted source; a name that already exists refuses — it never overwrites.  A template's launch plan is saved and evaluated at creation (its own plan, or the generated default when it ships none) and its `__sass__` blocks are patched, or nothing is created (a rollback that cannot delete keeps the kernel whole and says so: `created`, `rollback`); posted `__sass__` blocks (a copy) are patched too, and a refusal there is a warning.  `copy_from` goes with posted text or none (the original's current text, so a clone can take new `defines`), never a template."""
    err = unknown_keys(body, _NEW_KEYS, "kernel_new")
    if err is not None:
        return err
    name = body.get("name")
    # a name that exists refuses below anyway, so every name that gets past here makes a new kernel
    why = reserved_name_error(name) or scratch_name_error(name)
    if why:
        return refuse(400, "request", RESERVED_NAME_CODE, why, hint=RESERVED_NAME_HINT)
    why = new_name_error(name)
    if why:
        return refuse(400, "request", "bad_name", f"name {name!r}: {why}")
    given = [k for k in ("template", "source", "files")
             if body.get(k) is not None]
    if len(given) > 1:
        return refuse(400, "request", "bad_request",
                      f"send one starting point, not {given}: 'template', "
                      "'source', or 'files' + 'main'")
    template = body.get("template")
    if not given and body.get("copy_from") is None:
        template = _tpl.DEFAULT_TEMPLATE
    if template is not None and (not isinstance(template, str)
                                 or template not in _tpl.TEMPLATES):
        return refuse(400, "request", "bad_template",
                      f"unknown template {template!r}; the templates are "
                      f"{sorted(_tpl.TEMPLATES)}")
    source = body.get("source")
    if source is not None and (not isinstance(source, str)
                               or not source.strip()):
        return refuse(400, "request", "bad_request",
                      "'source' must be non-empty CUDA text")
    files = body.get("files")
    if files is not None and (not isinstance(files, dict) or not files):
        return refuse(400, "request", "bad_request",
                      "'files' must be a non-empty {relpath: text} object")
    if body.get("main") is not None and files is None:
        return refuse(400, "request", "bad_request",
                      "'main' goes with 'files'")
    copy_from = body.get("copy_from")
    if copy_from is not None:
        if isinstance(copy_from, str) and copy_from.endswith(".json"):
            copy_from = copy_from[:-len(".json")]
        if not isinstance(copy_from, str) or not copy_from or \
                _sanitize_name(copy_from) != copy_from:
            return refuse(400, "request", "bad_request",
                          "'copy_from' must be an artifact name")
        # a template brings its own plan; copied plans would replace it silently
        if template is not None:
            return refuse(400, "request", "bad_request",
                          "'copy_from' goes with the copy's own text: send "
                          "it with 'source' or 'files' + 'main', or no text "
                          "(the original's current text), not a template (a "
                          "template brings its own text and plan)")
        if not _artifact_exists(cfg, copy_from):
            return refuse(404, "request", "unknown_artifact",
                          f"no kernel {copy_from!r} to copy the build "
                          "settings and plans from")
        if not given:
            # a clone with new defines sends no text: build the original's current text
            source, copy_defines, err = _copy_source(cfg, copy_from)
            if err is not None:
                return err
            # the version's own defines, not the mutable build record, which can
            # lag its text; the request's go over them by name
            req_defines = body.get("defines")
            if req_defines is not None and not isinstance(req_defines, dict):
                return refuse(400, "request", "bad_request",
                              "'defines' must be an object {NAME: value}")
            body = dict(body, defines={**copy_defines, **(req_defines or {})})
    if body.get("dry_run") is not None and \
            not isinstance(body.get("dry_run"), bool):
        # never `in (True, False)`: 1 == True would build
        return refuse(400, "request", "bad_request",
                      "'dry_run' must be true or false")
    # the build's own rules, so a dry run's `free` is a request the build accepts
    err = _build_request_error(cfg, body, files)
    if err is not None:
        return err
    # A tag-word name stays visible only through the explicit empty-tags row
    # written after the build; with its head unreadable, refuse first.
    if name_tags(name):
        try:
            items.heads.read(cfg.data_dir, name, _heads.META)
        except items.ItemError as e:
            return refuse(409, "request", "catalog_unreadable",
                          f"the metadata of {name!r} is unreadable ({e}): it "
                          f"carries the tag word(s) {name_tags(name)} and "
                          "would be hidden — remove its data/heads/<name>/"
                          "meta.json, or pick a name without them")
    taken = _name_taken(cfg, name)
    if taken:
        return _name_taken_refusal(cfg, name, taken)
    if template is not None:
        err = (_template_floor(cfg, template, body,
                               body.get("dry_run") is True)
               or _template_unavailable(template))
        if err is not None:
            return err
    start = ({"template": template} if template is not None
             else {"files": sorted(files)} if files is not None
             else {"source": "posted"} if given
             else {"source": f"copy_from {copy_from}"})
    if template is not None and _tpl.plan_for(template, name) is not None:
        start["plan"] = _tpl.entry(template, name)
    if body.get("dry_run") is True:
        return 200, {"ok": True, "stage": "plan", "dry_run": True,
                     "name": name, "free": True, "start": start}
    from ..items.buildlock import build_lock
    from .inline_sass_warm import warm_beside
    from .launch_spec import request_nvcc_flags
    from .recompile import _op_recompile_locked
    wd = os.path.join(cfg.workdir, name)
    rbody = {"name": name}
    if template is not None:
        project = _tpl.files_for(template, name)
        if project is None:
            rbody["source"] = _tpl.render(template, name)
        else:
            rbody["main"], rbody["files"] = project
    elif source is not None:
        rbody["source"] = source
    else:
        rbody["files"] = files
        if body.get("main") is not None:
            rbody["main"] = body["main"]
    for k in ("arch", "gpu_type", "nvcc_flags", "defines", "verify"):
        if body.get(k) is not None:
            rbody[k] = body[k]
    if copy_from is not None and "verify" not in rbody:
        # a copy builds in the mode the kernel it copies was built in (a verbatim kernel's copy stays
        # verbatim), as its rebuild would (look_measure.kept_verify); none known, the serve's default
        from .look_measure import kept_verify
        mode = kept_verify(cfg.data_dir, copy_from)
        if mode is not None:
            rbody["verify"] = mode
    if "nvcc_flags" in rbody:
        # the fast-math default; a contradiction was refused by _build_request_error
        rbody["nvcc_flags"] = request_nvcc_flags(rbody["nvcc_flags"])[0]
    build_copied = None
    # a name taken already refuses before anything is held
    taken = _name_taken(cfg, name)
    if taken:
        return _name_taken_refusal(cfg, name, taken)
    # The new kernel's family, held exclusively for the whole create: nothing
    # else can use a kernel that does not exist yet, and a take-back then runs under the hold it
    # has, never waiting for a reader of the name behind its own write lock.
    from ..items import family as _family
    try:
        create = _family.hold(cfg.data_dir,[name],exclusive=[name],blocking=False)
        create.__enter__()
    except _family.FamilyBusy as e:
        return 409, {"ok": False, "stage": "conflict", "code": "kernel_busy", "name": name,
                     "created": False, "error": f"{e}; nothing was created",
                     "hint": "wait for the operation using this name to finish, then make it again"}
    with contextlib.ExitStack() as _held:
        _held.callback(create.__exit__, None, None, None)
        with build_lock(cfg.data_dir, name) as lk:
            # re-check under the build lock: another serve may create the name
            taken = _name_taken(cfg, name)
            if taken:
                return _name_taken_refusal(cfg, name, taken)
            wd_existed = os.path.lexists(wd)
            # the build record as it was, put back if nothing is created
            record_before = _record_snapshot(cfg, name) if wd_existed else None
            # The new kernel's first patch loads its engine while the build compiles. Once the kernel is
            # made the thread is joined before the family hold ends; a failed create only tells it to stop.
            stop_warm, made = warm_beside(cfg, name, _sass_arch(cfg, body, rbody)), []
            _held.callback(lambda: stop_warm(join=bool(made)))
            try:
                if copy_from is not None:
                    build_copied = _copy_build_record(cfg, copy_from, name)
                elif template is not None and _tpl.build_settings(template):
                    _set_build_record(cfg, name, _tpl.build_settings(template))
                # the request's nvcc_flags and defines become the artifact's before it builds, so the
                # build records the settings it compiled with and a run of it is not stale_build
                saved_build = save_warning = None
                if body.get("nvcc_flags") is not None or body.get("defines") is not None:
                    flags, defines = _request_build_settings(cfg, name, rbody)
                    if flags is not None:
                        saved_build, save_warning = _save_build_flags(cfg, name, flags, defines)
                code, payload = _op_recompile_locked(cfg, rbody, lk)
            except BaseException:
                if not wd_existed:
                    _remove_new_workdir(cfg, name, lk)
                else:
                    _restore_record(cfg, name, record_before)
                raise
            if not (isinstance(payload, dict) and payload.get("ok")):
                if not wd_existed and not _artifact_exists(cfg, name):
                    _remove_new_workdir(cfg, name, lk)
                elif wd_existed:
                    _restore_record(cfg, name, record_before)
                if isinstance(payload, dict):
                    payload["created"] = False
                return code, payload
            # the template's plan and patch, or no kernel at all (fail closed)
            shipped, patch_warnings = {}, []
            if template is None and _inline_blocks(payload):
                shipped, patch_warnings = _finish_posted(cfg, name)
            if template is not None:
                refusal, shipped = _finish_template(cfg, name, template,
                                                    rebuild=lambda: _op_recompile_locked(cfg, rbody, lk))
                patch_warnings = shipped.pop("warnings", [])
                # the build the kernel stands on when its plans set defines
                payload = shipped.pop("rebuilt", payload)
                if refusal is not None:
                    rcode, rpay = refusal
                    roll = _undo_create(cfg, name, wd_existed)
                    rpay["name"] = name
                    # the truth on disk: the rollback may have left the kernel whole
                    rpay["created"] = _name_taken(cfg, name) is not None
                    if not roll["done"]:
                        rpay["rollback"] = roll
                        rpay["error"] += (
                            f" — and it could not be removed "
                            f"({roll['error'] or 'files remain'}): "
                            f"{', '.join(roll['left']) or 'nothing'} "
                            f"{'is' if len(roll['left']) == 1 else 'are'} "
                            "still there" + (
                                "; delete the kernel once that is fixed"
                                if rpay["created"] else ""))
                    return rcode, rpay
            # under the build lock: no other build of the name can land before the claim
            _note_made(cfg, name, payload)
            made.append(True)
        # a typed name is never hidden by what it contains: explicit tags
        try:
            with locked_meta_row(cfg.data_dir, name) as row:
                row.clear()
                row["tags"] = []
                spec = _tpl.TEMPLATES.get(template) if template is not None else None
                if spec and (spec.get("starter") or spec.get("short") or spec.get("tutorial")):
                    # Run and Perf start on the source's reference, as an installed example's do
                    row["compare_default"] = True
        except Exception as e:
            payload.setdefault("warnings", []).append(
                f"the catalog row was not written ({e.__class__.__name__}): "
                + (f"its name's tag word(s) {name_tags(name)} may hide it"
                   if name_tags(name) else "archive/tags start empty"))
        payload["created"] = True
        payload["start"] = start
        payload.update(shipped)
        if template is not None and _tpl.TEMPLATES[template].get("tutorial"):
            # The tutorials say "reset to original", as an installed copy can.
            try:
                from ..marks import set_original
                from ..patch_stack import working_state
                set_original(cfg.data_dir, name, working_state(cfg.data_dir, cfg.workdir, name)["state"])
            except Exception as e:
                payload.setdefault("warnings", []).append(
                    f"the original version was not marked ({e.__class__.__name__}: {e})")
        payload.update(census_of_patch(payload, (payload.get("inline_sass_patch") or {}).get("patch_id")))
        if isinstance(payload.get("notes"), list):
            from .inline_sass_build import without_done_patch_note
            payload["notes"] = without_done_patch_note(payload["notes"], payload)
        if saved_build is not None:
            payload["build_saved"] = saved_build
        if patch_warnings or save_warning:
            payload.setdefault("warnings", []).extend(
                patch_warnings + ([save_warning] if save_warning else []))
        if copy_from is not None:
            copied, skipped = _copy_plans(cfg, copy_from, name)
            payload["copied_from"] = {"name": copy_from,
                                      "build": build_copied,
                                      "plans": copied,
                                      "plans_skipped": skipped}
        return code, payload
