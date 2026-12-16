"""The saved state a GPU request expects to measure.

A run, ktime, profile or sass_trace runs the cubin the serve holds under the artifact's name. When
another client (a second tab, an agent) builds the same name after this client's build, the next
run would measure that other code under this client's label. ``expect_version: v_…`` names the
state the client shows. The serve hashes the exact buffer it is about to dispatch, or for ktime,
sass_trace and profile the subject's own cubin before instrumentation, and refuses
``subject_moved`` when those bytes are not that state's frozen cubin. The bytes it checks are the
bytes it sends, never a second read of the file, so a build that lands in between cannot slip
through.

The key is opt-in: a request without it runs what the serve holds, as before. Every run-style
reply names ``measured_version_id``, which a client echoes as ``expect_version`` next time.

A project request needs no key, because it builds the target itself. ``Built`` is the
build it admitted, and ``check_built`` refuses ``subject_moved`` with cause ``built_in_between``
when the base cubin that goes out is no longer that build.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import struct
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

KEY = "expect_version"
_VID_RE = re.compile(r"v_[0-9a-f]{24}")
_SHA_RE = re.compile(r"[0-9a-f]{64}")
# look mode (version_id) measures a frozen state already, and a phase-A run is bound to its own
# build's token, so neither has a held cubin to check
CONFLICTS = ("version_id", "phase_a", "early_run_token")
HINT = ("build the code you show, then run again; or leave out 'expect_version' to measure what "
        "the serve holds")
_HERE_HINT = ("build the code you show on this serve, then run again; or leave out 'expect_version' "
              "to measure what the serve holds")
# the sections a -lineinfo build's compile directory reaches: the DWARF line tables and
# their relocations (REL on sm_89 and older, RELA after), in both the plain and the Mercury copy
_LINE_TABLES = re.compile(r"(?:\.nv\.merc)?(?:\.rela?)?\.debug_line")
_SHT_NOBITS = 8


@dataclass(frozen=True)
class Expected:
    vid: str
    sha: str
    data_dir: str
    # the inline-SASS apply the gate ran for a request of its build (gates._twin_rule): its record
    apply_of: Optional[dict] = None
    # the kernel whose instance of the state this is (versions.version_item)
    kernel: Optional[str] = None
    # when the gate promoted to an edit on top of the apply (promoted): the apply's patch id
    apply_id: Optional[int] = None


def promoted(expected: Optional[Expected], requested: int, pid: int, record, patches=None
             ) -> Optional[Expected]:
    """``expected``, carrying the apply's record when the gate turned a request for the build
    (patch 0) into its active inline-SASS apply, or into the edit on top of it (``patches``, the
    kernel's patch file, finds the apply under an edit; run.gates.promoted_patch_id). The build's
    marker twin never runs, and nothing ties an apply to the one build it was made from: builds
    that differ only in their __sass__ blocks share one marker cubin. So a request that expects the
    build refuses in its own words, naming the patch that runs, and a request that expects that
    patch's state runs."""
    if expected is None or requested or not pid:
        return expected
    apply, aid = _apply_at_or_under(record, patches, pid)
    if apply is None:
        return expected
    return dataclasses.replace(expected, apply_of=apply, apply_id=aid)


def _apply_at_or_under(record, patches, pid: int) -> Tuple[Optional[dict], Optional[int]]:
    """(the inline-SASS apply ``record`` is or sits on, its id when it is not ``record`` itself);
    (None, None) when there is none. ``patches`` is the kernel's patch file."""
    if not isinstance(record, dict):
        return None, None
    if record.get("kind") == "inline-sass":
        return record, None
    from .edit_base import apply_under
    aid = apply_under(patches, pid) if isinstance(patches, dict) and patches.get("patches") else None
    apply = patches["patches"].get(str(aid)) if aid is not None else None
    if not isinstance(apply, dict) or apply.get("kind") != "inline-sass":
        return None, None
    return apply, aid


def _state_sha(data_dir: str, name: str, pid: int) -> Tuple[Optional[str], Optional[str]]:
    """(the version id patch ``pid`` of ``name`` aliases, its cubin's sha256), each None when unknown."""
    try:
        from ..versions import alias_version_id, descriptor_of
        cand = alias_version_id(data_dir, f"patch:{name}:p{pid}" if pid else f"{name}.json")
        desc = descriptor_of(data_dir, cand, kernel=name) if cand else None
        return cand, ((desc or {}).get("hashes") or {}).get("cubin_sha256")
    except Exception:
        return None, None


def _refuse(status: int, code: str, why: str, name: str, **extra) -> Tuple[int, dict]:
    return status, {"ok": False, "stage": "request", "code": code, "name": name, "error": why,
                    **extra}


def shape_refusal(name: str, body: dict, *, pending=None) -> Optional[Tuple[int, dict]]:
    """The refusal for a malformed or conflicting key, before anything is read; a run checks this
    first, ahead of its phase-A gate."""
    vid = body.get(KEY)
    if vid is None:
        return None
    if not (isinstance(vid, str) and _VID_RE.fullmatch(vid)):
        return _refuse(400, "bad_request",
                       f"'{KEY}' must be a saved state's id (v_ and 24 hex): the state this "
                       "request expects to measure", name)
    for k in CONFLICTS:
        if body.get(k) not in (None, False):
            return _refuse(400, "expect_version_conflict",
                           f"'{k}' cannot go with '{KEY}': that request measures a build it "
                           "names itself, so there is no held cubin to check", name)
    if body.get("capture_mode") == "probe":
        return _refuse(400, "expect_version_conflict",
                       f"a probe capture cannot take '{KEY}': it recompiles the working source, so "
                       "no held cubin goes out to check", name)
    if pending is not None:
        return _refuse(400, "expect_version_conflict",
                       f"a run of a pending build cannot take '{KEY}': it is bound to that build, "
                       "which has no saved state yet", name)
    return None


def resolve(cfg, name: str, body: dict, *, pending=None
            ) -> Tuple[Optional[Expected], Optional[Tuple[int, dict]]]:
    """``(None, None)`` without the key, ``(expected, None)`` for a state of this target with a
    frozen cubin, else ``(None, refusal)``. Reads only, so it runs before the gate."""
    refusal = shape_refusal(name, body, pending=pending)
    if refusal is None and pending is None:
        from .staleness import refusal as freshness_refusal
        refusal = freshness_refusal(cfg, "sassrun", dict(body, name=name), architecture=False)
    if refusal is not None or body.get(KEY) is None:
        return None, refusal
    vid = body[KEY]
    from ..versions import descriptor_in, holders
    from .look_measure import members, version_of
    # the state of one member of the family: that member's own instance of it
    desc = descriptor_in(cfg.data_dir, vid, members(cfg.data_dir, cfg.workdir, name))
    if not isinstance(desc, dict) and not holders(cfg.data_dir, vid):
        return None, _refuse(404, "unknown_version", f"{vid} is not a saved state on this server",
                             name)
    if not isinstance(desc, dict) or not version_of(cfg.data_dir, name, vid, desc, cfg.workdir):
        return None, _refuse(409, "not_this_target", f"{vid} is not a state of {name}", name)
    sha = (desc.get("hashes") or {}).get("cubin_sha256")
    if not (isinstance(sha, str) and _SHA_RE.fullmatch(sha.lower())):
        # a state saved without a cubin (a marker twin, an artifact-only snapshot) has no bytes
        # to compare, and passing it would run unchecked code under this label
        return None, _refuse(409, "version_has_no_cubin",
                             f"{vid} records no cubin hash, so the held build cannot be checked "
                             "against it", name, hint=HINT)
    from ..versions import artifact_of
    return Expected(vid, sha.lower(), cfg.data_dir, kernel=artifact_of(desc)), None


@dataclass(frozen=True)
class Built:
    """The build a project request admitted: its cubin's sha256, and the project revision built."""
    sha: str
    revision: object
    # reads the target's project-index row now: another revision's build restamps it, which the
    # cubin cannot show when two builds differ only in __sass__ blocks and share a marker cubin
    index_row: Optional[Callable[[], Optional[dict]]] = None
    # the inline-SASS store the build wrote: an apply records the store it was made from
    store_sha: Optional[str] = None


def built_of(sha, revision, index_row=None, store_sha=None) -> Optional[Built]:
    """The admitted build of an index row's cubin sha, or None for a row that records none."""
    return Built(sha, revision, index_row, store_sha) if isinstance(sha, str) and sha else None


def check_built_apply(built: Optional[Built], record, name: str, pid: int, patches=None
                      ) -> Optional[Tuple[int, dict]]:
    """None unless ``record`` is, or sits on (``patches``, the kernel's patch file, finds it), an
    inline-SASS apply made from another build's store. Builds that differ only in their __sass__
    blocks share a marker cubin, so the store the apply read is what tells its build apart;
    a request for the build may run the edit on top of the apply
    (run.gates.promoted_patch_id), so the apply beneath it is checked too."""
    if built is None or not built.store_sha:
        return None
    apply, aid = _apply_at_or_under(record, patches, pid)
    if apply is None or not apply.get("manifest_sha256") or apply["manifest_sha256"] == built.store_sha:
        return None
    what = f"{name} p{pid}" if aid is None else f"{name} p{pid} sits on p{aid}, which"
    return built_in_between(name, built.revision, built.sha, None,
                            f"{what} is an inline-SASS apply of another build's __sass__ "
                            f"blocks, not of the revision {built.revision} build this request "
                            "admitted")


def built_in_between(name: str, revision, built_sha: Optional[str], held_sha: Optional[str],
                     what: str) -> Tuple[int, dict]:
    """The refusal for a project request whose build another client's build replaced."""
    return _refuse(409, "subject_moved",
                   f"{what}: another client built {name} in between, so this request would measure "
                   f"other code under revision {revision}", name,
                   hint="run again, which builds the target first if it is stale",
                   cause="built_in_between", built_cubin_sha256=built_sha,
                   held_cubin_sha256=held_sha)


def tree_not_built(name: str, why: str, revision=None,
                   hint: str = "run again, which builds the target first when its tree is not "
                               "the build's", single: bool = False,
                   after: Optional[str] = None) -> Tuple[int, dict]:
    """The refusal for a trace whose source tree is not known to be the tree its build compiled,
    as after a build that failed once it had rewritten the tree, or, ``single``,
    whose single source is not that build's. ``after`` replaces that "as after"
    clause, and "" drops it when ``why`` says it all."""
    build = f"its revision {revision} build" if revision is not None else "its build"
    what, it = ("source", "that file") if single else ("source tree", "the tree")
    if after is None:
        after = f"as after a build that failed once it had rewritten {it}"
    return _refuse(409, "subject_moved",
                   f"{name}'s {what} is not known to be the one {build} compiled ({why}), "
                   + (f"{after}, " if after else "")
                   + "so the trace could compile code that never built under this version",
                   name, hint=hint, cause="tree_not_built")


def source_not_built(workdir: str, name: str, why: str, single: bool,
                     hint: str) -> Tuple[int, dict]:
    """tree_not_built for a reader that compiles the source again (the trace, the ktime probe,
    crossval), worded by the cause it can see: a phased build whose upgrade has not landed,
    which is no failure, or a build put back without the rewrite it compiled."""
    from . import phased, tree_record
    pending = phased.read_pending(workdir, name)
    if pending is not None:
        return tree_not_built(name, why, single=single, after=(
            "as while a phased build has written it and its upgrade has not landed"),
            hint=phased.upgrade_hint(name, pending))
    if why == tree_record.stored_refusal(workdir, name):
        return tree_not_built(name, why, single=single, after="", hint=hint)
    if single and tree_record.about_beside(why):
        # no failed build of this source rewrites a file beside it
        return tree_not_built(name, why, single=single, hint=hint, after=(
            "as after another build, or an edit, rewrote that file since"))
    return tree_not_built(name, why, single=single, hint=hint)


def check_built(built: Optional[Built], base: Optional[bytes], name: str, pid: int
                ) -> Optional[Tuple[int, dict]]:
    """None when ``base``, the base cubin's bytes as this request read them, is still the build it
    admitted, else the refusal; None for ``base`` means the file is gone. With a patch the base
    names the patch's history, which a build starts anew, so a patch read before another build
    landed is still checked through its base."""
    if built is None:
        return None
    sha = hashlib.sha256(base).hexdigest() if base is not None else None
    if sha == built.sha:
        row = built.index_row() if built.index_row is not None else None
        if row is None or row.get("built_revision") == built.revision:
            return None
        return built_in_between(name, built.revision, built.sha, sha,
                                f"{name}'s project index now names revision "
                                f"{row.get('built_revision')}, built since this request's "
                                f"revision {built.revision}")
    where = f"{name}'s base cubin, which p{pid} was recorded on," if pid else f"{name}'s cubin"
    what = (f"{where} is gone, as while a build replaces it" if sha is None else
            f"{where} is no longer the revision {built.revision} build this request admitted")
    return built_in_between(name, built.revision, built.sha, sha, what)


def check_built_file(built: Optional[Built], path: str, name: str, pid: int
                     ) -> Optional[Tuple[int, dict]]:
    """``check_built`` on the base file itself, for a patch run or a dry run, which send no base."""
    if built is None:
        return None
    try:
        with open(path, "rb") as f:
            base = f.read()
    except (OSError, TypeError):
        base = None
    return check_built(built, base, name, pid)


def check_file(expected: Optional[Expected], path: str, name: str, pid: int
               ) -> Optional[Tuple[int, dict]]:
    """``check`` for a dry run, which dispatches nothing, so the file itself is what it would send."""
    if expected is None:
        return None
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError:
        blob = b""
    return check(expected, blob, name, pid)


def check(expected: Optional[Expected], blob: bytes, name: str, pid: int
          ) -> Optional[Tuple[int, dict]]:
    """None when ``blob``, the bytes about to go out, is the expected state's frozen cubin, else
    the ``subject_moved`` refusal naming what the serve holds."""
    if expected is None:
        return None
    sha = hashlib.sha256(blob).hexdigest()
    if sha == expected.sha:
        return None
    cand, cand_sha = _state_sha(expected.data_dir, name, pid)
    held = cand if cand_sha == sha else None
    hint = (f"pass the state of the patch that runs, p{pid} (the measured_version_id of a run of it), as "
            "'expect_version', with or without its patch_id")
    # an apply made from another marker cubin proves the build moved, so only an apply of this
    # build's marker (or of an unrecorded one) is this refusal's case
    if expected.apply_of is not None \
            and expected.apply_of.get("base_cubin_sha256") in (None, expected.sha):
        return _refuse(409, "inline_sass_apply",
                       f"{name} is an inline-SASS build, so the serve runs its active patch p{pid} "
                       f"(the apply or an edit of it), not {expected.vid}'s marker twin, and that "
                       "patch's state is its own"
                       + (f": expect {held} instead" if held else
                          ", which is not saved yet"), name, hint=hint,
                       expected_version=expected.vid, held_version=held, held_cubin_sha256=sha)
    # the request expects the apply's own state, but the gate promoted to an edit on top of it: nobody
    # else built anything
    if expected.apply_of is not None and expected.apply_id is not None \
            and _state_sha(expected.data_dir, name, expected.apply_id)[1] == expected.sha:
        return _refuse(409, "inline_sass_apply",
                       f"{name}'s active patch p{pid} is an edit of its inline-SASS apply "
                       f"p{expected.apply_id}, whose state {expected.vid} you expect, so the serve runs "
                       f"p{pid}, and that state is its own"
                       + (f": expect {held} instead" if held else ", which is not saved yet")
                       + f", or pass patch_id {expected.apply_id} to run the apply", name, hint=hint,
                       expected_version=expected.vid, held_version=held, held_cubin_sha256=sha)
    what = f"{held}" if held else "a build with no saved state"
    where = f"{name} p{pid}'s cubin" if pid else f"{name}'s cubin"
    # a -lineinfo cubin records its compile directory and line numbers, so the bytes
    # alone can blame another client for the same code; these two cases say what is known instead
    frozen, here = _frozen_cubin(expected)
    if not here:
        return _refuse(409, "subject_moved",
                       f"{where} is not {expected.vid}, and that state's frozen cubin is not "
                       "on this serve (retention may have thinned it), so "
                       "the serve cannot tell whether the held build is the same code compiled in "
                       "another directory, which a -lineinfo cubin records, or other "
                       "code", name, hint=_HERE_HINT, cause="frozen_cubin_absent",
                       expected_version=expected.vid, held_version=held, held_cubin_sha256=sha)
    if frozen is not None and _only_line_tables_differ(frozen, blob):
        return _refuse(409, "subject_moved",
                       f"{where} is not byte for byte {expected.vid}, but only its line "
                       "tables differ, so it is the same code: its source lines moved, or it was "
                       "compiled in another directory, which a -lineinfo cubin records",
                       name, hint=_HERE_HINT, cause="line_tables_only",
                       expected_version=expected.vid, held_version=held, held_cubin_sha256=sha)
    return _refuse(409, "subject_moved",
                   f"{where} is no longer {expected.vid}: another client built this "
                   f"kernel since, and the serve now holds {what}, so this request would measure "
                   "other code under your label", name, hint=HINT,
                   expected_version=expected.vid, held_version=held, held_cubin_sha256=sha)


def _frozen_cubin(expected: Expected) -> Tuple[Optional[bytes], bool]:
    """``(bytes, True)`` for the expected state's frozen cubin, checked against its hash, and
    ``(None, False)`` when the file is not on this serve (look_measure's ``build_not_here`` test).
    ``(None, True)`` means it is there but is not those bytes. Read only for a refusal's wording."""
    from ..versions import descriptor_of, resource_path
    base = os.path.realpath(expected.data_dir)
    path = resource_path(expected.data_dir, descriptor_of(expected.data_dir, expected.vid,
                                                          kernel=expected.kernel), "cubin")
    # an imported descriptor is stored as it came, so its path is confined to this data dir, and a
    # FIFO or device is never opened
    if not path or not path.startswith(base + os.sep) or not os.path.isfile(path):
        return None, False
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError:
        return None, True
    return (blob if hashlib.sha256(blob).hexdigest() == expected.sha else None), True


def _only_line_tables_differ(a: bytes, b: bytes) -> bool:
    """True when two cubins agree on their ELF header and on every section's header and bytes,
    apart from file offsets and the line tables, which is all a moved source line or another
    compile directory changes in a -lineinfo build. A kernel that also records its
    file path elsewhere (an assert() keeps it in .nv.global.init and the symbol table) differs
    there too, so it compares False and gets the plain refusal."""
    from ..cubin_cluster import ClusterError, _sections
    try:
        sa, sb = _sections(a), _sections(b)
    except (ClusterError, OverflowError):
        return False

    def code(blob, secs):
        # the sections are keyed by name, so a repeated name would hide one
        if len(secs) != struct.unpack_from("<H", blob, 0x3C)[0]:
            return None
        # e_phoff and e_shoff move with the line tables' size
        out = {None: (blob[:0x20], blob[0x30:0x40])}
        for n, (_i, h) in secs.items():
            # a slice past the end reads as empty, which would make two corrupt payloads equal
            if h.type != _SHT_NOBITS and h.offset + h.size > len(blob):
                return None
            if not _LINE_TABLES.fullmatch(n):
                # every header field but sh_name and sh_offset, which move with the line tables
                out[n] = ((h.type, h.flags, h.addr), (h.size, h.link, h.info, h.addralign, h.entsize),
                          b"" if h.type == _SHT_NOBITS else blob[h.offset:h.offset + h.size])
        return out
    try:
        ca = code(a, sa)
        return ca is not None and ca == code(b, sb)
    except (struct.error, OverflowError, ValueError):
        # an offset past the file, which only a corrupt cubin holds
        return False
