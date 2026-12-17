"""Complete JSON-metadata snapshots with immutable payloads on the hosted Volume.

A save builds a separate candidate and retains the previous accepted mirror when
source facts change. The authoritative SQLite database never crosses a transport boundary.
"""
from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import json
import os
import re
import shutil
import stat
import time
import uuid

MODES = ("off", "essentials", "full")
DEFAULT_CAP_MB = 4096
MAX_CAP_MB = 20480
WARN_FRACTION = 0.8
# Periodic disk probes save changes from long operations that complete no request.
IDLE_S = 2
MAX_INTERVAL_S = 20
# Check fencing between each batch of writes.
BATCH = 64

HISTORY_DIRS = ("sasstrace", "ktime", "ncu_reports")
# Item kinds that are run history, as their files were (a capture or a comparison under HISTORY_DIRS,
# a failed run in work/failed_runs.json); a run's bulk files (an .h5, a phased interval table, a raw
# power series, as work/<name>/runs/ held them) are history whatever their kind.
HISTORY_KINDS = ("capture", "compare", "failed")
# The data dir's layout stamp, saved before any other file so a mirror holding data always says
# which layout wrote it.
STAMP = "data/format.json"
HISTORY_SUFFIXES = (".trace.json",)
SKIP_SUFFIXES = (".lock", ".buildlock", ".tmp", "-shm", "-wal", "-journal")
# NVRTC's cubin of one build's preview (lineinfo_split/nvrtc_preview.py CUBIN_PREFIX), which nothing reads after
# that build: never saved, at any depth, even when a crash left it behind
PREVIEW_CUBIN = re.compile(r"^split\.preview\.[0-9a-f]+\.cubin$")
WORK_ESSENTIAL_NAMES = ("patches.json", "launch_spec.json", "launch.json", "settings.json",
                        "bench_ledger.json", "import.json",
                        # KernelScope's agent ownership and per-state plans (serve/agent_copy.py,
                        # serve/plan_versions.py)
                        "agent_own.json", "agent_copy.json", "plan_versions.json",
                        # the tree a build compiled, without which a restored target's traces
                        # refuse or rebuild (serve/tree_record.py)
                        "tree_record.json",
                        # which saved text failed to compile, so a restored kernel's runs say so
                        # (KernelScope's serve/staleness.py:note_build)
                        "compile_failed.json",
                        # the SASS pane's timeline marks, which the person places by hand
                        # (KernelScope's serve/ktime_marks.py:STORE_FILE)
                        "ktime_marks.json",
                        # the reference twin the source states for this build, which a version pinned
                        # by hand leaves unpinned: without it a restored kernel names no stated
                        # reference, and a clear of the hand pin leaves none
                        # (KernelScope's serve/ref_blocks_build.py:stated_twin)
                        ".twin-stated.json",
                        # who made and who touched the kernel, which an agent's delete reads, kept
                        # together so a restore never keeps one without the other
                        # (KernelScope's serve/kernel_marks.py)
                        "made_via_mcp.json", "person_touched.json",
                        # an import's cubin that is in place before its record names it, which a public serve
                        # refuses to run until then (KernelScope's serve/import_ops.py:_PENDING): without it a
                        # restore between the two would hold an uploaded cubin nothing marks
                        "import.pending.json")
# An imported kernel's captured launches (launches/<id>.json and their content):
# without them a restored import refuses to run until it is captured again. A checkout's markers
# (serve/checkout_ops.py, work/<kernel>/.checkout/<id>/): an unfinished one gates ops until
# checkout_repair runs, and its patches.json is what the rollback needs.
CHECKOUT_DIR = ".checkout"
# A kernel's build products (work/<kernel>/.products/), which a build makes again, except the
# schedule verdicts of its builds (kerneltools' sassedit/verdict.py:root), which nothing makes
# again: without them every restored cubin reads as unverified.
PRODUCTS_DIR, VERDICTS_DIR = ".products", "verdicts"
WORK_ESSENTIAL_DIRS = frozenset({"launches", CHECKOUT_DIR})
# .cu.orig: the inline-SASS pre-pass's twin of a marked .cu, the user's text, which the ktime
# probe compiles and the single-source record names (KernelScope the original report)
WORK_ESSENTIAL_SUFFIXES = (".cu", ".cuh", ".h", ".hpp", ".hh", ".inl", ".toml", ".cu.orig")
_PATCH_CUBIN = re.compile(r"\.p\d+\.cubin$")
# A kernel's named build scratch outside its authored trees, which a build rewrites, so a save keeps
# it as history only (persist.py:_build_scratch): the scan and compile-advisor trees, and the shadow
# include trees of a build, a modified build and a trial (sh_NNNN).
WORK_SCRATCH_DIRS = frozenset({"scan", "ctadvisor"})
WORK_BUILD_DIRS = frozenset({"shadow", "modidwit"})
_SCRATCH_TRIAL = re.compile(r"sh_\d{4}$")
# The other authored trees: the shared plan headers, the projects (each plan with its pinned
# .inputs/) and the drafts. An authored tree is saved whole, byte for byte, whatever its names,
# except the scratch that persist.py:_authored_scratch names by its exact place and shape.
AUTHORED_TOPS = (("work", "plan_headers"), ("data", "projects"), ("data", "drafts"))
# KernelScope's call log (serve/calllog.py, at most 8 MiB)
WORK_CALLLOG_DIR = ".calllog"
ACTIVE_CALL_LOG = f"work/{WORK_CALLLOG_DIR}/calls.jsonl"
# The temp file of a write in progress beside its target, as rsi_core.io.atomic_write_bytes names it
# (".<basename>.<12 hex digits>.tmp") and as lineinfo_split.nofollow.atomic_output and
# serve/project_ops.py name theirs through tempfile (".<prefix>.<8 characters>.tmp").
# tests/test_persist_native.py checks that each writer's real temp name matches.
ATOMIC_TEMP = re.compile(r"\..+\.(?:[0-9a-f]{12}|[a-z0-9_]{8})\.tmp")

MANIFEST = "snapshot.json"
MIRROR_SCHEMA = "kscope-mirror@1"
# Only the latest restore has receipts. Each records the identity of bytes just
# copied and their accepted source stamp; any later write invalidates that pair.
_RESTORED_STAMPS = {}


def _items():
    from lineinfo_split import items
    return items


@functools.lru_cache(maxsize=None)
def _kernel_file_dirs():
    """A kernel's authored trees under work/<kernel>/ (KernelScope's names.KERNEL_FILE_DIRS)."""
    from lineinfo_split.names import KERNEL_FILE_DIRS
    return KERNEL_FILE_DIRS


def check_settings(mode, cap_mb):
    if mode not in MODES:
        raise ValueError('Unknown persistence mode.')
    cap = int(cap_mb)
    if not 16 <= cap <= MAX_CAP_MB:
        raise ValueError(f'The storage cap must be 16..{MAX_CAP_MB} MiB.')
    return mode, cap


def item_of(rel):
    parts = rel.split('/')
    return tuple(parts[2:4]) if len(parts) >= 5 and parts[:2] == ['data', 'items'] and '@' in parts[3] else None


@functools.lru_cache(maxsize=None)
def _owned_names():
    """The scratch names inside authored trees, from the modules that make them."""
    from lineinfo_split.items import ERASE_NAME
    from lineinfo_split.serve.plan_files import STAGE_DIR
    from lineinfo_split.serve.plan_names import EVAL_LOCK_SUFFIX, EVAL_WANT_SUFFIX, MADE_UP_FILE
    return ERASE_NAME, STAGE_DIR, (EVAL_LOCK_SUFFIX, EVAL_WANT_SUFFIX), MADE_UP_FILE + '.lock'


@functools.lru_cache(maxsize=None)
def _view_files():
    """The files at the top of data/ that the store renders from its rows (items/views.py), which
    the snapshot's metadata already carries, so no save holds them."""
    from lineinfo_split.items.views import VIEWS
    return frozenset(view[0] for view in VIEWS.values())


def _authored(parts):
    """Whether the path ``parts`` lies inside an authored tree."""
    return (len(parts) >= 3 and (parts[0], parts[1]) in AUTHORED_TOPS
            or len(parts) >= 4 and parts[0] == 'work' and parts[2] in _kernel_file_dirs()
            and not parts[1].startswith('.'))


def _plan_dir(parts):
    """Whether ``parts`` is a plan subject's directory, where plan evaluations stage and lock
    (serve/plan_files.py: a kernel's work/<kernel>/plans, a project's data/projects/<id>.plans)."""
    return len(parts) == 3 and (
        parts[0] == 'work' and parts[2] == 'plans' and parts[1] != 'plan_headers'
        and not parts[1].startswith('.')
        or parts[:2] == ['data', 'projects'] and parts[2].endswith('.plans'))


def _authored_scratch(parts, directory):
    """The scratch this code makes inside an authored tree, at its exact place and in its exact
    shape. Anywhere: a write in progress (ATOMIC_TEMP). In a plan subject's directory: an
    evaluation's staging dir, its lock and the lock a waiter for it holds (serve/plan_files.py:
    eval_lock), and the made-up record's lock
    (serve/plan_names.py). At the top of data/projects/, a project file's lock
    (serve/project_ops.py, serve/project2_store.py). A draft's lock (serve/drafts.py). Directly
    under data/projects/ or data/drafts/, a deleted kernel's or project's tree renamed for erasure
    (items/__init__.py:_queue_identity), whose queue row stays in SQLite and never reaches the
    Volume."""
    erase, stage, eval_locks, made_up_lock = _owned_names()
    name = parts[-1]
    # A project's plans nest one level per target (serve/plan_names.py:_project_stem), so its
    # evaluations also stage and lock in data/projects/<id>.plans/<tid>/.
    in_plan_dir = _plan_dir(parts[:3]) and (
        len(parts) == 4 or (len(parts) == 5 and parts[0] == 'data' and not parts[3].startswith('.')))
    if directory:
        return ((len(parts) == 3 and parts[0] == 'data' and erase.fullmatch(name) is not None)
                or (in_plan_dir and name == stage))
    return (ATOMIC_TEMP.fullmatch(name) is not None
            or (in_plan_dir and (name.endswith(eval_locks) or name == made_up_lock))
            or (parts[:2] == ['data', 'projects'] and len(parts) == 3 and name.endswith('.json.lock'))
            or (parts[:2] == ['data', 'drafts'] and len(parts) == 4 and name == '.lock'))


def _build_scratch(parts):
    """Whether the file ``parts`` (work/<kernel>/...) sits in a kernel's named build scratch: a
    scratch or build dir right under the kernel, a trace's shadow tree, or a target's own build dir."""
    def build_dir(d):
        return d in WORK_BUILD_DIRS or _SCRATCH_TRIAL.fullmatch(d) is not None
    dirs = parts[2:-1]
    if not dirs or dirs[0] in _kernel_file_dirs():
        return False
    if dirs[0] in WORK_SCRATCH_DIRS or build_dir(dirs[0]):
        return True
    if dirs[0] == "trace":
        return len(dirs) >= 3 and dirs[2] == "shadow_tree"
    return len(dirs) >= 2 and build_dir(dirs[1])


def _kept_hidden(parts):
    """The hidden directories outside an authored tree that a save keeps: the call log at the top
    of work/, a kernel's checkout markers and its products, of which only the verdicts stay."""
    return (parts == ['work', WORK_CALLLOG_DIR]
            or len(parts) == 3 and parts[0] == 'work' and parts[2] in (CHECKOUT_DIR, PRODUCTS_DIR))


def _pruned(parts):
    """Whether no save holds the directory ``parts``. Outside an authored tree every hidden
    directory is the store's, the serve's or a build's own state, except the two that
    :func:`_kept_hidden` names. A Python cache is skipped too, as on main, except inside a kernel's
    tree/, which its tree record hashes whole (serve/tree_record.py)."""
    name = parts[-1]
    if name == '__pycache__':
        return not (len(parts) >= 4 and parts[0] == 'work' and parts[1] != 'plan_headers'
                    and parts[2] == 'tree' and _authored(parts))
    if _authored(parts):
        return _authored_scratch(parts, True)
    if len(parts) == 4 and parts[0] == 'work' and parts[2] == PRODUCTS_DIR:
        return name != VERDICTS_DIR
    return name.startswith('.') and not _kept_hidden(parts)


def skipped_dir(rel):
    """Whether no save holds the directory ``rel`` (``data/...`` or ``work/...``)."""
    return _pruned(rel.split('/'))


def classify(rel, directory=False):
    """``essential``, ``history``, ``item`` or ``skip`` for the file ``rel``. For a ``directory``
    (a symlink to one is saved as a link), ``skip`` also when the walk prunes it."""
    return _classify(rel.split('/'), directory, walked=False)


def _classify(parts, directory, walked):
    """:func:`classify`; ``walked`` says the walk already pruned every parent directory."""
    if len(parts) < 2 or parts[0] not in ('data', 'work'):
        return 'skip'
    if parts[:2] == ['data', 'items']:
        return 'item' if item_of('/'.join(parts)) else 'skip'
    if (directory and _pruned(parts)
            or not walked and any(_pruned(parts[:end]) for end in range(2, len(parts)))):
        return 'skip'
    if _authored(parts):
        return 'skip' if not directory and _authored_scratch(parts, False) else 'essential'
    name = parts[-1]
    if name.endswith(SKIP_SUFFIXES) or '.tmp.' in name or name.startswith('.#') or PREVIEW_CUBIN.match(name):
        return 'skip'
    if parts[0] == 'data':
        if (parts[1].startswith('.') or parts[1] in ('store', 'heads', 'store.sqlite', 'store.sqlite-wal', 'store.sqlite-shm')
                or len(parts) == 2 and parts[1] in _view_files()):
            return 'skip'
        return 'history' if parts[1] in HISTORY_DIRS or name.endswith(HISTORY_SUFFIXES) else 'essential'
    if parts[1].startswith('.') and parts[1] != WORK_CALLLOG_DIR:
        return 'skip'
    if len(parts) > 2 and parts[2] == PRODUCTS_DIR:
        return 'essential' if len(parts) > 4 and parts[3] == VERDICTS_DIR else 'skip'
    if 'runs' in parts[2:-1]:
        return 'skip'
    if _build_scratch(parts):
        return 'history'
    if (name in WORK_ESSENTIAL_NAMES or name.endswith(WORK_ESSENTIAL_SUFFIXES)
            or 'plans' in parts[2:-1] or len(parts) > 3 and parts[2] in WORK_ESSENTIAL_DIRS
            or len(parts) == 3 and name.endswith(('.cubin', '.ptx', '.inline_sass.json'))
            or _PATCH_CUBIN.search(name) or parts[1] == WORK_CALLLOG_DIR or '/'.join(parts) == 'work/format.json'):
        return 'essential'
    return 'history'


def item_class(kind, doc):
    if kind in HISTORY_KINDS or _items().role(doc) == 'payload':
        return 'history'
    if kind == 'payload':
        from lineinfo_split.items.run_payloads import FILE_ROLES
        if doc.get('meta', {}).get('role') in FILE_ROLES:
            return 'history'
    return 'essential'


def _walk(root):
    for top in ('data', 'work'):
        for parent, dirs, files in os.walk(os.path.join(root, top)):
            relative = os.path.relpath(parent, root).replace(os.sep, '/')
            base = relative.split('/')
            for name in list(dirs):
                source = os.path.join(parent, name)
                if os.path.islink(source):
                    dirs.remove(name)
                    if _classify(base + [name], True, walked=True) != 'skip':
                        yield relative + '/' + name, source
                elif _pruned(base + [name]) or relative == 'data' and name in ('items', 'heads', 'store'):
                    dirs.remove(name)
            for name in files:
                path = os.path.join(parent, name)
                if (os.path.islink(path) or os.path.isfile(path)) and _classify(base + [name], False, walked=True) != 'skip':
                    yield relative + '/' + name, path


def _file_stamp(path, st=None):
    if st is None:
        st = os.stat(path, follow_symlinks=False)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _stamp(path, st=None):
    actual = _file_stamp(path, st)
    if not _RESTORED_STAMPS:
        return actual
    restored = _RESTORED_STAMPS.get(os.path.abspath(path))
    return restored[1] if restored is not None and actual == restored[0] else actual


def _dependencies(doc):
    out = []
    if doc.get('owner'):
        out.append((doc['owner']['kind'], doc['owner']['id']))
    if doc['kind'] == 'compare':
        out.extend((ref['kind'], ref['id']) for ref in doc.get('meta', {}).get('refs', ()))
    return out


def _made(data):
    """Whether a store was made in the data dir ``data``. One never made (a fresh state before its
    serve first starts) saves as empty, as items.reading reads it, while an old store or an
    unstamped database refuses, as every reader refuses it."""
    if not fresh(os.path.dirname(data)):
        return True
    with _items().reading(data):
        return False


def _snapshot(data):
    """The store's metadata and its token, from one read transaction."""
    if _made(data):
        return _items().database.snapshot(data)
    return dict(schema=_items().database.SCHEMA, kernels=[], items=[], heads=[]), None


def _token(data):
    return _items().database.state(data) if _made(data) else None


def select(local, mode, cap_bytes, *, capture_log=False):
    metadata, token = _snapshot(os.path.join(local, 'data'))
    records = {(entry['document']['kind'], entry['document']['id']): entry for entry in metadata['items']}
    essential, history, ages, stamps = {}, {}, {}, {}
    links = set()
    log = None

    def record(rel, source):
        nonlocal log
        # One lstat supplies the file identity, classification and archive
        # eligibility. Copying and publication still take fresh stamps.
        info = os.stat(source, follow_symlinks=False)
        if stat.S_ISLNK(info.st_mode):
            links.add(rel)
        stamp = _stamp(source, info)
        stamps[rel] = list(stamp)
        # The log can grow even while we select and sign the other files.
        # Take its prefix with its stamp. Recheck everything at publication.
        if capture_log and rel == ACTIVE_CALL_LOG:
            log = _capture_call_log(source, info)
        return stamp

    for rel, source in _walk(local):
        try:
            st = record(rel, source)
        except FileNotFoundError:    # deleted since the walk: not there to save
            continue
        (essential if rel in links or classify(rel) == 'essential' else history)[rel] = {rel: (source, st[2], st[3])}
        ages[rel] = st[3]
    def closure(keys):
        found, pending = set(), list(keys)
        while pending:
            key = pending.pop()
            if key in found:
                continue
            if key not in records:
                raise _items().ItemError('snapshot_reference', 'A saved item has a missing dependency.')
            found.add(key)
            pending.extend(_dependencies(records[key]['document']))
        return found
    selected = closure(key for key, entry in records.items() if item_class(key[0], entry['document']) == 'essential')
    units = {}
    for key, entry in records.items():
        doc, name = entry['document'], entry['name']
        files = {}
        for filename, size in doc['files'].items():
            rel = f'data/items/{key[0]}/{name}/{filename}'
            source = os.path.join(local, rel)
            st = record(rel, source)
            if st[2] != size:
                raise _items().ItemError('snapshot_payload', 'An immutable payload has changed.')
            files[rel] = (source, size, st[3])
        units[key] = files
        ages[key] = doc['published_ns']
    keep = {rel: info for files in essential.values() for rel, info in files.items()}
    keep.update({rel: info for key in selected for rel, info in units[key].items()})
    size = sum(info[1] for info in keep.values()) + sum(_items().logical_size(records[key]['document']) - sum(records[key]['document']['files'].values()) for key in selected)
    out = dict(keep=keep, history=set(), evicted=[], bytes=size, ess_bytes=size,
               refused=None, warning=None, metadata=metadata, token=token, stamps=stamps, links=links)
    if log is not None:
        out['log'] = log
    if size > MAX_CAP_MB << 20:
        out['refused'] = (f'The saved essentials exceed the maximum storage cap of {MAX_CAP_MB} MiB '
                          '(the hard maximum). Delete some content to resume saving.')
        out['warning'] = out['refused']
        return out
    if mode == 'full':
        candidates = [(key, None) for key in records if key not in selected] + [(rel, files) for rel, files in history.items()]
        for key, raw_files in sorted(candidates, key=lambda value: ages[value[0]], reverse=True):
            addition = closure([key]) - selected if raw_files is None else set()
            files = raw_files if raw_files is not None else {rel: info for item in addition for rel, info in units[item].items()}
            charge = sum(info[1] for info in files.values())
            charge += sum(_items().logical_size(records[item]['document']) - sum(records[item]['document']['files'].values()) for item in addition)
            if size + charge <= cap_bytes:
                selected.update(addition)
                keep.update(files)
                size += charge
                out['history'].update(files)
            else:
                out['evicted'].extend(files or [str(key)])
    metadata['items'] = [entry for key, entry in records.items() if key in selected]
    out['bytes'] = size
    if size > cap_bytes:
        out['warning'] = f'The saved essentials use {size / (1 << 20):.0f} MiB, over the {cap_bytes >> 20} MiB cap.'
    elif cap_bytes and out['ess_bytes'] >= cap_bytes * WARN_FRACTION:
        out['warning'] = f"The saved essentials use {out['ess_bytes'] / cap_bytes:.0%} of the {cap_bytes >> 20} MiB cap."
    return out


def _signature_and_metadata(selection):
    metadata = _items().database.encode(selection['metadata']).encode()
    h = hashlib.sha256(metadata)
    encode = json.JSONEncoder(separators=(',', ':')).encode
    for rel in sorted(selection['keep']):
        h.update(rel.encode() + b'\0' + encode(selection['stamps'][rel]).encode() + b'\n')
    return h.hexdigest(), metadata


def signature(local, mode, cap_bytes):
    return _signature_and_metadata(select(local, mode, cap_bytes))[0]


def _read_manifest(root):
    try:
        with open(os.path.join(root, MANIFEST), encoding='utf-8') as source:
            manifest = json.load(source)
    except FileNotFoundError:
        return None
    if manifest.get('schema') not in (MIRROR_SCHEMA, PACK_SCHEMA):
        raise _items().ItemError('snapshot_schema', 'The saved mirror has an unknown format.')
    return manifest


def _pending_paths(selected, saved, metadata=None):
    previous = saved.get('files', {}) if saved else {}
    changed = {rel: size for rel, (_source, size, mtime) in selected['keep'].items()
               if not saved or saved.get('stamps', {}).get(rel) != selected['stamps'][rel]}
    changed.update({rel: 0 for rel in previous if rel not in selected['keep']})
    if metadata is None:
        metadata = _items().database.encode(selected['metadata']).encode()
    if not saved or _items().database.encode(saved['metadata']).encode() != metadata:
        changed[MANIFEST] = len(metadata)
    return changed


def pending(local, vol, mode, cap_bytes, paths=False):
    changed = _pending_paths(select(local, mode, cap_bytes), _read_manifest(vol))
    out = dict(files=len(changed), bytes=sum(changed.values()))
    return dict(out, paths=changed) if paths else out


def _copy(source, target, mtime=None):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source, target, follow_symlinks=False)
    return _file_stamp(target)


def _linker():
    """Stop trying new hard links as soon as the filesystem refuses one.

    Modal Volumes v1 refuse link(2) with EPERM. A candidate on such a
    volume must own a separate copy. A missing source, full disk or other
    unexpected error still fails the save.
    """
    supported = True

    def link(source, target):
        nonlocal supported
        if not supported:
            return False
        try:
            os.link(source, target, follow_symlinks=False)
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.ENOSYS):
                raise
            supported = False
            return False
        return True

    return link


def _promote(candidate, vol):
    previous = vol + '.previous'
    if os.path.exists(previous):
        raise _items().ItemError('snapshot_commit', 'Finish the preceding Volume save before promoting another.')
    if os.path.exists(vol):
        os.rename(vol, previous)
    try:
        os.rename(candidate, vol)
    except BaseException:
        if os.path.exists(previous) and not os.path.exists(vol):
            os.rename(previous, vol)
        raise


def _copy_adjacent(vol, candidate):
    if not os.path.isdir(vol):
        return
    for entry in os.scandir(vol):
        if entry.name in ('data', 'work', MANIFEST):
            continue
        target = os.path.join(candidate, entry.name)
        if entry.is_dir(follow_symlinks=False):
            shutil.copytree(entry.path, target, symlinks=True)
        else:
            shutil.copy2(entry.path, target, follow_symlinks=False)


def finish_save(vol):
    """Call only after the promoted mirror's Volume.commit succeeds, then commit retirement."""
    previous = vol + '.previous'
    if os.path.isdir(previous):
        shutil.rmtree(previous)
        return True
    return False


def _lease_check(still_mine):
    """``still_mine`` where a check that raises (a Dict call failed) reads as a lost lease, so the
    save stops where it is and the caller tries again, as after a late heartbeat."""
    if still_mine is None:
        return None

    def check():
        try:
            return still_mine()
        except Exception:     # noqa: BLE001
            return False
    return check


def _copy_guard(still_mine, batch=None):
    """Check ownership while filling an unpublished, uniquely named candidate.

    Each check reads a remote Modal Dict. Checking every file lets a single save
    take longer than a shutdown, even when all the files are tiny. Check at the
    start of each batch and after a slow file. A local read can be slow but
    consumes no Volume write. Publication always checks afresh.
    """
    if still_mine is None:
        return lambda *, local_read=False: True
    limit = BATCH if batch is None else max(1, min(batch, BATCH))
    left = 0
    until = 0.0

    def check(*, local_read=False):
        nonlocal left, until
        now = time.monotonic()
        if left == 0 or now >= until:
            if not still_mine():
                return False
            left, until = limit, now + 1.0
        if not local_read:
            left -= 1
        return True

    return check


# A Modal Volume may need multiple network round trips for every small file.
# Personal installs send these files as one bounded ZIP. A different schema
# prevents older readers from interpreting a partial directory as a save.
COMPACT_DEFAULT = True
PACK_SCHEMA = "kscope-mirror@2"
PACK_PATH = "data/.snapshot-files.zip"
PACK_LEAF = 2 << 20
PACK_TOTAL = 64 << 20
PACK_COUNT = 32768
PACK_TRANSFER = 96 << 20


def _small_files(keep, links):
    """Prefer many tiny files. Leave big payloads in the ordinary streaming path."""
    names = set()
    remaining = PACK_TOTAL
    for name in sorted(keep, key=lambda p: keep[p][1]):
        size = keep[name][1]
        if size > min(remaining, PACK_LEAF) or len(names) == PACK_COUNT:
            break
        if name in links:
            continue  # preserve the link as a separate Volume file
        names.add(name)
        remaining -= size
    return names


def _pack(candidate, manifest, small):
    """One remote write, with no seeks on the Volume. Leave the ZIP readable for backups."""
    if not small:
        return
    import io
    import zipfile

    if PACK_PATH in manifest['files']:
        raise _items().ItemError('snapshot_path', 'A project path collides with the snapshot archive.')
    # An active log can grow, and redacting a shared JSON document can
    # change its length. Keep those writes under the reader's exact limits.
    remaining = PACK_TOTAL
    for name in list(small):
        body, _mode = small[name]
        if len(body) != manifest['files'][name][0]:
            raise _items().ItemError('snapshot_changed', 'A file changed while preparing the snapshot.')
        if len(body) > min(remaining, PACK_LEAF):
            _restore_small(os.path.join(candidate, name), small.pop(name), manifest['files'][name][1])
        else:
            remaining -= len(body)
    if not small:
        return
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', allowZip64=False) as pack:
        for name, (body, mode) in small.items():
            member = zipfile.ZipInfo(name)
            member.external_attr = (stat.S_IFREG | mode) << 16
            pack.writestr(member, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    view = buf.getbuffer()
    if len(view) > PACK_TRANSFER:
        raise _items().ItemError('snapshot_size', 'The snapshot archive is too large.')
    path = os.path.join(candidate, PACK_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'xb') as out:
        out.write(view)
    manifest.update(schema=PACK_SCHEMA, packed=list(small), archive_sha256=hashlib.sha256(view).hexdigest())


def _read_archive(vol):
    """Read only the fixed, bounded archive. The restoring thread verifies it."""
    started = time.monotonic()
    path = os.path.join(vol, PACK_PATH)
    before = _file_stamp(path)
    with open(path, 'rb') as source:
        data = source.read(PACK_TRANSFER + 1)
    return before, data, time.monotonic() - started


def _unpack(vol, manifest, *, pending_read=None, report=None):
    """Read once. File names still come from the checked manifest, never extractall."""
    if manifest['schema'] != PACK_SCHEMA:
        return {}
    import io
    import zipfile

    waiting = time.monotonic()
    before, data, elapsed = _read_archive(vol) if pending_read is None else pending_read.result()
    verifying = time.monotonic()
    if _file_stamp(os.path.join(vol, PACK_PATH)) != before:
        raise _items().ItemError('snapshot_changed', 'The archive changed during restore.')
    if len(data) > PACK_TRANSFER or hashlib.sha256(data).hexdigest() != manifest.get('archive_sha256'):
        raise _items().ItemError('snapshot_archive', 'The saved file archive is incomplete or changed.')
    decoding = time.monotonic()
    small = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as pack:
            if (not pack.filelist or len(pack.filelist) > PACK_COUNT
                    or pack.namelist() != manifest.get('packed') or PACK_PATH in manifest['files']):
                raise ValueError
            remaining = PACK_TOTAL
            for member in pack.infolist():
                name = member.filename
                if (name in small or name not in manifest['files'] or member.is_dir()
                        or member.file_size != manifest['files'][name][0]
                        or member.file_size > min(remaining, PACK_LEAF)):
                    raise ValueError
                body = pack.read(member)
                if len(body) != member.file_size:
                    raise ValueError
                small[name] = body, (member.external_attr >> 16) & 0o777
                remaining -= len(body)
    except (ValueError, zipfile.BadZipFile, RuntimeError):
        raise _items().ItemError('snapshot_archive', 'The saved files do not match the snapshot record.') from None
    if report is not None:
        report.update(archive_bytes=len(data), archive_read_s=round(elapsed, 4),
                      archive_wait_s=round(verifying - waiting, 4),
                      archive_verify_s=round(decoding - verifying, 4),
                      archive_decode_s=round(time.monotonic() - decoding, 4))
    return small


def _restore_small(target, payload, mtime, *, local_parents=None):
    body, mode = payload
    parent = os.path.dirname(target)
    if local_parents is None or parent not in local_parents:
        os.makedirs(parent, exist_ok=True)
        if local_parents is not None:
            local_parents.add(parent)
    with open(target, 'wb') as out:
        out.write(body)
        # On local disk, finish metadata on the open file. Closing can
        # change the stamp, so the caller still checks the path afterwards.
        # Remote saves keep using paths, including when the archive fills.
        if local_parents is not None and os.chmod in os.supports_fd and os.utime in os.supports_fd:
            out.flush()
            fd = out.fileno()
            os.chmod(fd, mode)
            os.utime(fd, ns=(mtime, mtime))
            return _file_stamp(target, os.fstat(fd))
    os.chmod(target, mode)
    os.utime(target, ns=(mtime, mtime))
    return _file_stamp(target)


def _mirror_file(rel, selection, saved, candidate, vol, link, small=()):
    """Write one file into the unpublished candidate. Only the caller edits the report."""
    source, _size, mtime = selection['keep'][rel]
    target = os.path.join(candidate, rel)
    previous = os.path.join(vol, rel)
    expected = selection['stamps'][rel]
    try:
        info = os.stat(source, follow_symlinks=False)
        before = _stamp(source, info)
        if rel in small and _size <= PACK_LEAF:
            # An in-memory read must never turn into a Volume write behind
            # the caller's back, even if the selected source changed type.
            if not stat.S_ISREG(info.st_mode):
                raise _items().ItemError('snapshot_changed', 'A source file changed during the save.')
            with open(source, 'rb') as stream:
                outcome = stream.read(_size + 1), os.fstat(stream.fileno()).st_mode & 0o777
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            linked = (saved and saved.get('stamps', {}).get(rel) == expected
                      and not stat.S_ISLNK(info.st_mode) and os.path.lexists(previous) and link(previous, target))
            if not linked:
                _copy(source, target, mtime)
            outcome = 'linked' if linked else 'copied'
        after = _stamp(source)
    except FileNotFoundError:
        if item_of(rel) is not None:
            raise
        # A mutable file may disappear between selection and its copy.
        if (rel not in small or _size > PACK_LEAF) and os.path.lexists(target):
            os.unlink(target)
        return 'vanished'
    if after != before or before != tuple(expected):
        raise _items().ItemError('snapshot_changed', 'A source file changed during the save.')
    return outcome


def _copy_groups(keep, width):
    """Drain all the payload writes before refreshing the active call log."""
    paths = [p for p in keep if p != ACTIVE_CALL_LOG]
    for i in range(0, len(paths), width):
        yield paths[i:i + width]
    if ACTIVE_CALL_LOG in keep:
        yield [ACTIVE_CALL_LOG]


def _capture_call_log(path, before):
    """Keep a complete local prefix while the remote candidate is being written.

    rsi_core.calllog appends each JSON line with one write. A simultaneous
    request may add more lines. Rotation and rewrites still invalidate a
    candidate, as do changes to any project file or the database.
    """
    size = before.st_size
    if not stat.S_ISREG(before.st_mode) or not 0 < size <= PACK_LEAF:
        return None
    expected = _file_stamp(path, before)
    try:
        with open(path, 'rb') as source:
            if _file_stamp(path, os.fstat(source.fileno())) != expected:
                return None
            body = source.read(size)
            if _file_stamp(path, os.fstat(source.fileno())) != expected:
                return None
        if len(body) != size or not body.endswith(b'\n') or _file_stamp(path) != expected:
            return None
        return before, body
    except FileNotFoundError:
        return None


def _only_more_calls(path, capture):
    before, body = capture
    current = os.lstat(path)
    if current.st_size <= len(body) or not os.path.samestat(before, current):
        return False
    with open(path, 'rb') as source:
        return (os.path.samestat(before, os.fstat(source.fileno()))
                and source.read(len(body)) == body
                and os.path.samestat(before, os.lstat(path)))


def _with_current_call_log(local, mode, cap_bytes, selection):
    """A read-only request appends a line even when the project has not changed.

    Copy that file last. If it grew, take a fresh selection before copying it.
    The same files must still fit, including the same history. No other file
    or metadata change can reuse this candidate. The normal checks still cover
    the new log up to publication.
    """
    source, size, _mtime = selection['keep'][ACTIVE_CALL_LOG]
    try:
        current = os.stat(source, follow_symlinks=False)
    except FileNotFoundError:
        return selection
    if current.st_size <= size or not stat.S_ISREG(current.st_mode):
        return selection
    fresh = select(local, mode, cap_bytes)
    if (fresh['refused'] or fresh['token'] != selection['token']
            or fresh['metadata'] != selection['metadata']
            or fresh['keep'].keys() != selection['keep'].keys()
            or any(fresh['stamps'][rel] != selection['stamps'][rel]
                   for rel in selection['keep'] if rel != ACTIVE_CALL_LOG)):
        raise _items().ItemError('snapshot_changed', 'The project changed while saving the call log.')
    return fresh


def mirror(local, vol, mode, cap_bytes, still_mine=None, batch=None, should_stop=None, progress=None,
           legacy_source_signature=None, compact=None, defer_log=False):
    if os.path.lexists(vol + '.deleting'):
        pending = _pending_commit()
        pending['refused'] = 'Finish deleting the saved copy before saving again.'
        return pending
    still_mine = _lease_check(still_mine)
    if os.path.isdir(vol + '.previous'):
        return _pending_commit(commit_only=True)
    if mode == 'off':
        return carry_deletes(local, vol, still_mine)
    # The sync lock keeps this mirror stable. Finish the slow Volume read
    # before taking a token that a local edit could immediately supersede.
    # Keep selection errors and the over-cap deletion path first.
    read_error = None
    try:
        saved = _read_manifest(vol)
    except Exception as exc:
        saved = None
        read_error = exc
    if compact is None:
        compact = COMPACT_DEFAULT or bool(saved and saved['schema'] == PACK_SCHEMA)
    selection = select(local, mode, cap_bytes, capture_log=compact and defer_log)
    signature, metadata = _signature_and_metadata(selection)
    report = dict(changed=False, copied=0, deleted=0, evicted=len(selection['evicted']),
                  bytes=selection['bytes'], refused=selection['refused'], warning=selection['warning'],
                  failed=0, failed_files=[], written={}, signature=signature)
    if report['refused']:
        retired = carry_deletes(local, vol, still_mine)
        retired.update(bytes=report['bytes'], refused=report['refused'], warning=report['warning'],
                       signature=report['signature'])
        return retired
    if read_error is not None:
        raise read_error
    if saved and saved.get('signature') == report['signature']:
        return report
    changed_paths = _pending_paths(selection, saved, metadata)
    del metadata
    failed_rel, failed_size = 'snapshot', 0
    if selection['token'] is None and saved and any(saved['metadata'].get(k) for k in ('kernels', 'items', 'heads')):
        # A saved copy is always restored into a made store, so a state with none is not this copy's.
        raise _items().ItemError('snapshot_source', 'This state has no store, but the saved copy holds one.')
    candidate = None
    created = False
    vanished = set()
    small = _small_files(selection['keep'], selection['links']) if compact else set()
    packed = {}
    link = _linker()
    owned = _copy_guard(still_mine, batch)
    try:
        log = selection.pop("log", None) if ACTIVE_CALL_LOG in selection["keep"] else None
        candidate = vol + '.candidate-' + uuid.uuid4().hex
        os.makedirs(candidate, mode=0o700)
        created = True
        # Volume I/O dominates larger saves, particularly when hard links are unavailable.
        # Keep at most one group in flight. All lease and shutdown checks stay on the
        # caller, and the pool must join before any error handling, cleanup or promotion.
        # A mixed save can have thousands of packed leaves and just a few
        # remote files. Overlap those writes even within a partial batch.
        count = len(selection['keep'])
        use_pool = count >= BATCH and count - len(small) > 1
        width = min(8, max(1, BATCH if batch is None else batch)) if use_pool else 1
        with contextlib.ExitStack() as stack:
            dispatch = map
            if width > 1:
                from concurrent.futures import ThreadPoolExecutor
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=width, thread_name_prefix="studio-save"))
                dispatch = pool.map
            for group in _copy_groups(selection['keep'], width):
                for rel in group:
                    # An ordinary packed leaf only reads local bytes. A growing
                    # call log may cross PACK_LEAF and need a separate write.
                    if not owned(local_read=rel in small and rel != ACTIVE_CALL_LOG):
                        report['lease_stop'] = True
                        return report
                    if should_stop is not None and should_stop():
                        report['stopped'] = True
                        return report
                if group[0] == ACTIVE_CALL_LOG and log is not None:
                    payload = log[1], log[0].st_mode & 0o777
                    if ACTIVE_CALL_LOG in small:
                        packed[ACTIVE_CALL_LOG] = payload
                    else:
                        # When the archive fills first, save the same complete
                        # prefix separately without displacing smaller files.
                        failed_rel = ACTIVE_CALL_LOG
                        _, failed_size, mtime = selection['keep'][failed_rel]
                        if len(log[1]) != failed_size:
                            raise _items().ItemError('snapshot_changed', 'The call log changed during the save.')
                        _restore_small(os.path.join(candidate, failed_rel), payload, mtime)
                    report['copied'] += 1
                    continue
                if group[0] == ACTIVE_CALL_LOG and not vanished:
                    failed_rel, failed_size = ACTIVE_CALL_LOG, selection['keep'][ACTIVE_CALL_LOG][1]
                    fresh = _with_current_call_log(local, mode, cap_bytes, selection)
                    if fresh is not selection:
                        selection = fresh
                        signature, metadata = _signature_and_metadata(selection)
                        changed_paths = _pending_paths(selection, saved, metadata)
                        del metadata
                        report.update(signature=signature, warning=selection['warning'],
                                      bytes=selection['bytes'], evicted=len(selection['evicted']))
                if progress:
                    progress('copying saved state')
                copy = functools.partial(_mirror_file, selection=selection, saved=saved,
                                         candidate=candidate, vol=vol, link=link, small=small)
                submit = map if all(rel in small for rel in group) else dispatch
                results = submit(copy, group)
                for rel in group:
                    failed_rel, failed_size = rel, selection['keep'][rel][1]
                    outcome = next(results)
                    if isinstance(outcome, tuple):
                        packed[rel] = outcome
                        outcome = 'copied'
                    if outcome == 'copied':
                        report['copied'] += 1
                        report['written'][rel] = failed_size
                    elif outcome == 'vanished':
                        vanished.add(rel)
                        if rel in (saved or {}).get('files', {}):
                            changed_paths[rel] = 0
                        else:
                            changed_paths.pop(rel, None)
        failed_rel, failed_size = 'snapshot', 0
        if _token(os.path.join(local, 'data')) != selection['token']:
            raise _items().ItemError('snapshot_changed', 'Metadata changed during the save.')
        # A save that lost a file to a delete records no signature, so the next one is never skipped.
        manifest = dict(schema=MIRROR_SCHEMA, metadata=selection['metadata'],
                        signature=None if vanished else report['signature'],
                        files={rel: [size, mtime] for rel, (_source, size, mtime) in selection['keep'].items()
                               if rel not in vanished},
                        stamps={rel: selection['stamps'][rel] for rel in selection['keep'] if rel not in vanished})
        inherited = legacy_source_signature or (saved or {}).get('legacy_source_signature')
        if inherited is not None:
            manifest['legacy_source_signature'] = inherited
        if packed and not owned():
            report['lease_stop'] = True
            return report
        _pack(candidate, manifest, packed)
        with open(os.path.join(candidate, MANIFEST), 'x', encoding='utf-8') as out:
            json.dump(manifest, out, sort_keys=True, separators=(',', ':'))
        _copy_adjacent(vol, candidate)
        # Include time spent writing the archive and manifest in the source consistency check.
        for rel, (source, size, _mtime) in selection['keep'].items():
            if rel not in vanished:
                failed_rel, failed_size = rel, size
                if _stamp(source) != tuple(selection['stamps'][rel]):
                    if rel == ACTIVE_CALL_LOG and log is not None and _only_more_calls(source, log):
                        # Its old stamp and size belong to this complete prefix.
                        # New calls remain pending for the next save.
                        report['log_pending'] = True
                        continue
                    raise _items().ItemError('snapshot_changed', 'A source file changed before snapshot publication.')
        failed_rel, failed_size = 'snapshot', 0
        # A store never made has no writer to hold off, and a writer's hold would make it.
        with (_items().writing(os.path.join(local, 'data')) if selection['token'] is not None
              else contextlib.nullcontext()):
            if _token(os.path.join(local, 'data')) != selection['token']:
                raise _items().ItemError('snapshot_changed', 'Metadata changed before snapshot publication.')
            if still_mine is not None and not still_mine():
                report['lease_stop'] = True
                return report
            # Shutdown may have started while the last group was in flight.
            if should_stop is not None and should_stop():
                report['stopped'] = True
                return report
            _promote(candidate, vol)
        report['changed'] = True
        report['written'] = changed_paths
        return report
    except (OSError, _items().ItemError) as exc:
        if candidate is not None and not created:
            raise  # Cannot create a candidate. Never retire or clean up a directory we do not own.
        report.update(failed=1, failed_files=[dict(file=failed_rel, bytes=failed_size, error=str(exc))],
                      failed_paths=changed_paths, snapshot_retry=True)
        if isinstance(exc, _items().ItemError) and exc.code == 'snapshot_changed':
            report['source_changed'] = True
        if still_mine is None or still_mine():
            retired = carry_deletes(local, vol, still_mine)
            report['changed'] = retired['changed']
            report['deleted'] = retired['deleted']
            if retired.get('removed_saved_kernels'):
                report['removed_saved_kernels'] = retired['removed_saved_kernels']
        return report
    finally:
        if created and os.path.isdir(candidate):
            shutil.rmtree(candidate)


def _mentions(value, ids):
    from lineinfo_split.items.workspace_records import mentions
    return mentions(value, ids)


def _redact_shared_file(rel, source, family, content=None):
    from lineinfo_split.items import workspace_records as records
    if rel not in ('data/settings.json', 'data/tutorials_offered.json',
                   'data/import_events.jsonl', 'data/power_artifacts.jsonl', 'work/compileiq_campaigns.json'):
        return None
    if content is None:
        with open(source, 'rb') as stream:
            content = stream.read()
    if rel in ('data/import_events.jsonl', 'data/power_artifacts.jsonl'):
        redact = records.redact_import_events if rel == 'data/import_events.jsonl' else records.redact_power_events
        redacted = redact(content, family)
        return redacted if redacted != content else None
    document = json.loads(content)
    if rel == 'data/settings.json':
        redacted = records.redact_settings(document, family)
    elif rel == 'data/tutorials_offered.json':
        redacted = records.redact_tutorials(document, family)
    else:
        redacted = dict(document, campaigns={key: row for key, row in document['campaigns'].items()
                                             if not records.mentions(row, family)})
    return (json.dumps(redacted, sort_keys=True) + '\n').encode('utf-8') if redacted != document else None


def _same_item(document):
    return document['kind'], document['id'], document['published_ns']


def carry_deletes(local, vol, still_mine=None):
    from lineinfo_split.items import workspace_records as records
    if os.path.isdir(vol + '.previous'):
        return _pending_commit()
    saved = _read_manifest(vol)
    report = dict(changed=False, copied=0, deleted=0, evicted=0, bytes=0, failed=0,
                  refused=None, warning=None, failed_files=[], written={})
    if not saved:
        return report
    current, token = _items().database.snapshot(os.path.join(local, 'data'))
    # An item is the same while its kind, id and publication time are: a re-encode moves it to a new
    # publication name and keeps all three, and one name is
    # always one publication, so a name still live is matched too.
    live = {_same_item(entry['document']) for entry in current['items']}
    removed = [entry for entry in saved['metadata']['items'] if _same_item(entry['document']) not in live]
    ids = {entry['document']['id'] for entry in removed}
    dead = set(saved['metadata']['kernels']) - set(current['kernels'])
    lifetimes = []
    for metadata in (saved['metadata'], current):
        lifetimes.append({head['kernel']: _items().heads.lifetime(head['document'])
                          for head in metadata['heads'] if head['name'] == _items().heads.LIFETIME})
    dead.update(kernel for kernel in saved['metadata']['kernels']
                if lifetimes[0].get(kernel) != lifetimes[1].get(kernel))
    tutorial = (records.TUTORIAL_OWNER, records.TUTORIAL_HEAD)
    # An actor's last event deliberately outlives the bounded event log. A stale
    # saved reference cannot make a kernel that still exists into a deletion.
    current_heads = {(h['kernel'], h['name']) for h in current['heads']}
    absent = {rel for rel in saved['files'] if item_of(rel) is None and not os.path.lexists(os.path.join(local, rel))}
    head_deleted = any((h['kernel'], h['name']) not in current_heads for h in saved['metadata']['heads'])
    if not removed and not dead and not absent and not head_deleted:
        return report
    remaining = [entry for entry in saved['metadata']['items'] if entry not in removed and entry['document'].get('kernel') not in dead]
    # Children with a null direct kernel inherit their owner's removal.
    while True:
        refs = {(entry['document']['kind'], entry['document']['id']) for entry in remaining}
        kept = [entry for entry in remaining if all(ref in refs for ref in _dependencies(entry['document']))]
        if len(kept) == len(remaining):
            break
        remaining = kept
    metadata = dict(saved['metadata'], kernels=[k for k in saved['metadata']['kernels'] if k not in dead],
                    items=remaining, heads=[h for h in saved['metadata']['heads'] if h['kernel'] not in dead
                                           and (h['kernel'], h['name']) in current_heads
                                           and not (h['name'] == 'current' and _mentions(h['document'], ids))])
    metadata['heads'] = [dict(head, document=records.redact_tutorials(head['document'], dead))
                         if (head['kernel'], head['name']) == tutorial else head for head in metadata['heads']]
    keep_payloads = {f"data/items/{entry['document']['kind']}/{entry['name']}/{name}" for entry in remaining for name in entry['document']['files']}
    files = {rel: info for rel, info in saved['files'].items()
             if rel not in absent and (item_of(rel) is None or rel in keep_payloads)
             and not any(rel in (f'data/{k}.json', f'data/{k}.fast.json')
                         or rel.startswith((f'work/{k}/', f'data/drafts/{k}/', f'data/tutorials_prior/{k}/')) for k in dead)}
    candidate = vol + '.candidate-' + uuid.uuid4().hex
    try:
        os.makedirs(candidate, mode=0o700)
        redacted_files = set()
        previous = _unpack(vol, saved)
        packed = {}
        link = _linker()
        owned = _copy_guard(still_mine)
        for rel, info in list(files.items()):
            if not owned():
                report['lease_stop'] = True
                return report
            target = os.path.join(candidate, rel)
            source = os.path.join(vol, rel)
            if rel in previous:
                body, mode = previous[rel]
                redacted = _redact_shared_file(rel, source, dead, body) if dead else None
                if redacted is not None:
                    body = redacted
                    files[rel] = [len(body), time.time_ns()]
                    redacted_files.add(rel)
                packed[rel] = body, mode
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            redacted = _redact_shared_file(rel, source, dead) if dead else None
            if redacted is None:
                if not link(source, target):
                    _copy(source, target)
            else:
                with open(target, 'xb') as out:
                    out.write(redacted)
                files[rel] = [len(redacted), os.stat(target).st_mtime_ns]
                redacted_files.add(rel)
        with open(os.path.join(candidate, MANIFEST), 'x') as out:
            manifest = dict(schema=MIRROR_SCHEMA, metadata=metadata, files=files, signature=None,
                            stamps={rel: saved.get('stamps', {})[rel] for rel in files
                                    if rel in saved.get('stamps', {}) and rel not in redacted_files})
            if saved.get('legacy_source_signature') is not None:
                manifest['legacy_source_signature'] = saved['legacy_source_signature']
            _pack(candidate, manifest, packed)
            json.dump(manifest, out, separators=(',', ':'))
        _copy_adjacent(vol, candidate)
        with _items().writing(os.path.join(local, 'data')):
            if _items().database.state(os.path.join(local, 'data')) != token:
                raise _items().ItemError('snapshot_changed', 'Deletion changed while propagating it to the mirror.')
            if still_mine is not None and not still_mine():
                report['lease_stop'] = True
                return report
            _promote(candidate, vol)
        report.update(changed=True, deleted=len(saved['files'])-len(files), removed_saved_kernels=sorted(dead))
        return report
    finally:
        if os.path.isdir(candidate):
            shutil.rmtree(candidate)


def _pending_commit(*, commit_only=False):
    return dict(changed=True, copied=0, deleted=0, evicted=0, bytes=0, failed=0 if commit_only else 1,
                refused=None, warning=None, written={}, snapshot_retry=True, commit_only=commit_only,
                failed_files=[] if commit_only else [dict(file='snapshot', error='The preceding promoted snapshot still needs its Volume commit.')])


def _check_restore_paths(files):
    """Check every destination before extracting any member or copying any leaf."""
    for rel in files:
        pieces = rel.split('/')
        if (len(pieces) < 2 or pieces[0] not in ('data', 'work')
                or any(part in ('', '.', '..') for part in pieces)):
            raise _items().ItemError('snapshot_path', 'The saved mirror contains an invalid path.')
        if any('/'.join(pieces[:i]) in files for i in range(1, len(pieces))):
            raise _items().ItemError('snapshot_path', 'A saved file lies below another saved leaf.')


def restore(vol, local, workers=16, *, commit=None, still_mine=None, legacy=None, report=None):
    global _RESTORED_STAMPS
    checking = time.monotonic()
    if legacy is not None and old_mirror(legacy):
        raise _items().ItemError("legacy_volume", "This installation uses an older storage format. "
                                 "Use a new Modal environment or migrate with the original release.")
    if os.path.lexists(vol + '.deleting'):
        if commit is None:
            raise _items().ItemError('snapshot_commit', 'Finish the saved-copy deletion before restore.')
        delete_saved(vol, legacy=legacy, still_mine=still_mine, commit=commit)
        return 0
    # There is usually no interrupted promotion. Avoid checking the current
    # directory separately when we can read the manifest directly.
    if os.path.exists(vol + '.previous'):
        if not os.path.exists(vol):
            os.rename(vol + '.previous', vol)
        elif os.path.isdir(vol + '.previous') and _read_manifest(vol) is not None:
            if commit is None or still_mine is not None and not still_mine():
                raise _items().ItemError('snapshot_commit', 'Finish the promoted Volume snapshot before restore.')
            commit()
            finish_save(vol)
            commit()

    def phase(name, started):
        now = time.monotonic()
        if report is not None:
            report[name] = round(now - started, 4)
        return now

    started = phase("restore_checks_s", checking)
    manifest = _read_manifest(vol)
    phase("manifest_read_s", started)
    if manifest is None:
        if old_mirror(vol):
            raise _items().ItemError('bootstrap_destination', 'The old mirror needs a separate native saved-state path.')
        if report is not None:
            report["newest_mtime"] = None
        return 0

    # Hide part of the remote read behind local setup. The caller still owns
    # SQLite, validates all paths first, checks the final stamp and archive
    # digest, then decodes. Join on errors before any retry can start.
    from concurrent.futures import ThreadPoolExecutor
    parallel = workers > 1 and manifest['schema'] == PACK_SCHEMA
    opener = ThreadPoolExecutor(1, thread_name_prefix="studio-archive") if parallel else contextlib.nullcontext()
    with opener as pool:
        pending = pool.submit(_read_archive, vol) if pool else None
        preparing = time.monotonic()
        data = os.path.join(local, 'data')
        _items().prepare(data)
        validating = phase("prepare_store_s", preparing)
        files = manifest['files']
        _check_restore_paths(files)
        phase("path_check_s", validating)
        started = phase("manifest_s", started)
        packed = _unpack(vol, manifest, pending_read=pending, report=report)
    del pending  # release the future's compressed bytes before copying
    started = phase("unpack_s", started)

    # Only the calling thread writes packed files. The directory set
    # belongs to this single restore and never crosses workspaces.
    local_parents = set()

    def restore_file(rel):
        source, target = os.path.join(vol, rel), os.path.join(local, rel)
        if rel in packed:
            copied = _restore_small(target, packed[rel], files[rel][1], local_parents=local_parents)
        else:
            before = _file_stamp(source)
            copied = _copy(source, target)
            if _file_stamp(source) != before:
                raise _items().ItemError('snapshot_changed', 'A saved file changed during restore.')
        stamp = manifest.get('stamps', {}).get(rel)
        if stamp is not None and copied is not None and _file_stamp(target) == copied:
            return os.path.abspath(target), (copied, tuple(stamp))
        return None

    restored_stamps = {}
    if workers <= 1 or len(files) < 2 or len(packed) == len(files):
        restored_stamps.update(filter(None, map(restore_file, files)))
    else:
        from itertools import islice

        # Local writes of already unpacked bytes cost less than enqueuing one task
        # per file. Let them overlap the first batch of remote reads. Bound the
        # queue and join every reader on failure before the caller can retry.
        pending = (name for name in files if name not in packed)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="studio-restore") as pool:
            first = pool.map(restore_file, islice(pending, 8 * workers))
            restored_stamps.update(filter(None, map(restore_file, packed)))
            restored_stamps.update(filter(None, first))
            while batch := list(islice(pending, 8 * workers)):
                restored_stamps.update(filter(None, pool.map(restore_file, batch)))
    started = phase("copy_files_s", started)
    _items().import_metadata(data, manifest['metadata'])
    _items().stamp_restored_work(os.path.join(local, 'work'))
    phase("metadata_s", started)
    # Restore finishes before the serve opens traffic. Publish one complete map,
    # replacing the previous restore's receipts without retaining other stores.
    _RESTORED_STAMPS = restored_stamps
    if report is not None:
        report['newest_mtime'] = _manifest_newest(manifest)
        report['packed_files'] = len(packed)
    return len(manifest['files'])


def fresh(local):
    return not os.path.isfile(os.path.join(local, 'data', _items().FORMAT_FILE))


def newest_mtime(vol):
    return _manifest_newest(_read_manifest(vol))


def _manifest_newest(manifest):
    if manifest is None:
        return None
    # The generated snapshot and retained archives have their own write clocks.
    # Report the source state in the accepted snapshot instead.
    times = [info[1] / 1e9 for info in manifest['files'].values()]
    times.extend(entry['document']['published_ns'] / 1e9 for entry in manifest['metadata']['items'])
    return max(times) if times else None


def usage(vol):
    return saved_usage(vol)


def read_stamp(path: str) -> dict:
    """Read a layout stamp without mistaking unreadable storage for a foreign layout."""
    for attempt in range(3):
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
            if not isinstance(doc, dict) or not isinstance(doc.get("layout"), str):
                raise ValueError(f"{path} is not a layout stamp")
            return doc
        except FileNotFoundError:
            raise
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.01 * (attempt + 1))


def saved_roots(vol: str, *, legacy=None) -> list[str]:
    """The active mirror and every pre-cut-over mirror that an explicit saved-copy delete covers."""
    parent, name = os.path.dirname(vol), os.path.basename(vol)
    try:
        archived = [os.path.join(parent, n) for n in os.listdir(parent)
                    if (n.startswith((name + ".before-", name + ".candidate-"))
                        or n in (name + '.previous', name + '.legacy', name + '.bootstrap'))
                    and os.path.isdir(os.path.join(parent, n))
                    and not os.path.islink(os.path.join(parent, n))]
    except FileNotFoundError:
        archived = []
    return [vol, *sorted(archived), *(saved_roots(legacy) if legacy is not None else [])]


def saved_files(vol: str, *, legacy=None):
    """Every regular saved file, including archives whose layout this release cannot interpret."""
    for root in saved_roots(vol, legacy=legacy):
        if os.path.islink(root):
            raise _items().ItemError('snapshot_path', 'A saved-state root cannot be a symbolic link.')
        for directory, dirs, files in os.walk(root):
            dirs[:] = [n for n in dirs if not os.path.islink(os.path.join(directory, n))]
            for name in files:
                path = os.path.join(directory, name)
                if not os.path.islink(path) and os.path.isfile(path):
                    yield path
    if legacy is not None and os.path.isfile(legacy + '.carry-over-report.json'):
        yield legacy + '.carry-over-report.json'


def delete_saved(vol, *, legacy=None, still_mine=None, commit=None):
    """Remove all saved trees, including empty directories and pre-cutover state."""
    def check():
        if still_mine is not None and not still_mine():
            raise _items().ItemError('snapshot_lease', 'Lost the data lease while deleting the saved copy.')
    check()
    marker = vol + '.deleting'
    if os.path.lexists(marker):
        with os.fdopen(os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'r') as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise _items().ItemError('snapshot_delete', 'The saved-copy deletion marker is unreadable.')
    else:
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        with os.fdopen(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), 'w') as target:
            target.write('kscope-delete-saved@1\n')
    # The Volume retains the owner's intent before any restore source is removed.
    # Restore finishes this intent before it may read either saved mirror again.
    if commit is not None:
        check()
        commit()
    count = 0
    for path in saved_files(vol, legacy=legacy):
        check()
        os.unlink(path)
        count += 1
    for root in saved_roots(vol, legacy=legacy):
        for parent, dirs, files in os.walk(root, topdown=False, followlinks=False):
            check()
            for name in dirs + files:
                path = os.path.join(parent, name)
                if os.path.islink(path):
                    os.unlink(path)
            os.rmdir(parent)
    check()
    if commit is not None:
        commit()
    check()
    os.unlink(marker)
    if commit is not None:
        check()
        commit()
    return count


def saved_usage(vol: str, *, legacy=None) -> int:
    return sum(os.path.getsize(p) for p in saved_files(vol, legacy=legacy))


def old_mirror(vol):
    # New installations have no legacy directory. A negative lookup here
    # avoids two nested lookups and two directory walks on a remote Volume.
    try:
        os.stat(vol)
    except FileNotFoundError:
        return False
    if os.path.isfile(os.path.join(vol, MANIFEST)):
        return False
    stamp = os.path.join(vol, STAMP)
    if os.path.lexists(stamp):
        read_stamp(stamp)
        return True
    for top in ('data', 'work'):
        for parent, dirs, files in os.walk(os.path.join(vol, top)):
            if any(os.path.islink(os.path.join(parent, name)) for name in dirs):
                return True
            for name in files:
                path = os.path.join(parent, name)
                if name in ('.layout.lock', '.gitkeep') and os.path.getsize(path) == 0:
                    continue
                return True
    return False


def legacy_signature(vol):
    """Content identity of the retained old pair, independent of copied inode clocks."""
    digest = hashlib.sha256()
    for top in ('data', 'work'):
        for parent, dirs, files in os.walk(os.path.join(vol, top), followlinks=False):
            dirs.sort()
            for name in sorted(files + [n for n in dirs if os.path.islink(os.path.join(parent, n))]):
                path = os.path.join(parent, name)
                relative = os.path.relpath(path, vol)
                digest.update(relative.encode('utf8', 'surrogatepass') + b'\0')
                if os.path.islink(path):
                    digest.update(b'link\0' + os.fsencode(os.readlink(path)) + b'\0')
                else:
                    size = os.path.getsize(path)
                    digest.update(str(size).encode() + b'\0')
                    with open(path, 'rb') as stream:
                        for block in iter(lambda: stream.read(1 << 20), b''):
                            digest.update(block)
    return digest.hexdigest()
