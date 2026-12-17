"""Requests that read stored results and need no execution environment."""


def profile_source(body):
    from .profile_read_ops import _profile_source_read
    return _profile_source_read(body)


def always(body):
    return True


def climb(body):
    from .climb_ops import READ_ACTIONS
    return body.get("action") in READ_ACTIONS


READ_REQUESTS = {
    "profile_source": profile_source,
    "ktime_get": lambda body: body.get("list_only") is True,
    # a ``_stated`` call builds this source's reference (serve/ref_blocks_build.py:build_stated), so it is no read
    "ref_set": lambda body: body.get("version") is None and body.get("clear") is not True
    and body.get("_stated") is not True,
    "exp_tree": lambda body: body.get("select") is None,
    "runs": lambda body: body.get("run_id") is None,
    "undo_list": always,
    # a climb's status, log, best or show reads its journal, never behind a try on the kernel's lane
    "climb": climb,
    "state": always,
    # A scoped listing walks one folder, so it never waits on the shared lane behind an H5 read
    # that fetches from KernelBox, while a listing of every root may walk thousands of folders
    # (h5x.list_files) and keeps the lane.
    "h5_list": lambda body: body.get("root") is not None,
}


class _CheckedRead(dict):
    """A request body that as_read found reads one local file. Only as_read makes one, and a
    client's JSON body is always a plain dict, so no client can send its way into the serve. It
    stays in this process: pickled, as for a lane's worker, it is a plain dict, so a worker resolves
    the request for itself and never answers what the dispatcher checked."""

    def __reduce__(self):
        return dict, (dict(self),)


def checked_read(body):
    return isinstance(body, _CheckedRead)


class _HandedBack(dict):
    """The reply of a checked read that found, once it ran, what only the worker may answer."""


def hand_back(why: str):
    """A checked read's answer that sends its request to its lane after all
    (dispatch.py:_dispatch_in_serve), as a read that met a busy warm lane comes back to the serve."""
    return 0, _HandedBack(why=why)


def handed_back(payload) -> bool:
    return isinstance(payload, _HandedBack)


# The keys of the SASS pane's own sass_pipe ask by name (webui/sasspipe_api.js requestOf, sassbank.js head). Any other
# key is an agent's form (a window, a section, a scope, several warps, overrides, a saved TSV) and keeps the lane.
_PIPE_PAGE_KEYS = frozenset({"format", "name", "function", "patch_id", "generation", "mem_cycles", "head",
                             "bank_stall_hides"})


def pipe_page_read(cfg_of, body) -> bool:
    """Is this sass_pipe request the SASS pane's own ask of the base listing it shows, in the JSON form with only
    the pane's keys, patch 0 and the generation of the build the kernel holds now (webui/app_sass.js storedListing)?
    A patch's rows are worked out on the lane, and the page posts them anyway; a stale page's ask goes to the lane.
    A cold parse of a big artifact follows the serve's rule for every page read (op_table parses_artifact,
    dispatch.py:_parse_on_warm_lane), and a listing longer than the prime takes is handed back once it is read.
    An artifact whose parse the serve would not keep (artifact_parse._KEEP_MAX_BYTES) goes to the lane, since the
    pane's own sass_pane read could not share that parse."""
    if not (isinstance(body, dict) and set(body) <= _PIPE_PAGE_KEYS and body.get("format") == "json"
            and type(body.get("patch_id")) is int and body["patch_id"] == 0
            and isinstance(body.get("generation"), str) and body["generation"]):
        return False
    from . import listing_src
    from .validate import _req_name
    name, bad = _req_name(body)
    if bad is not None or not name:
        return False
    cfg = cfg_of()
    path = listing_src.current_file(getattr(cfg, "data_dir", None), name)
    if not listing_src.holds(cfg, path, body["generation"]):
        return False
    # the size the file claims, as artifact_parse.parses_big reads it: one that understates costs no more than
    # the pane's own sass_pane read of it, which parses it here whatever its size
    from .. import items
    from .artifact_parse import _KEEP_MAX_BYTES
    return items.payload_claimed_size(path) <= _KEEP_MAX_BYTES


def stored_read(name, body):
    predicate = READ_REQUESTS.get(name)
    return predicate is not None and isinstance(body, dict) and bool(predicate(body))


# the H5 reads that may run in the serve, and the body fields that name the files each one opens
_H5_FILES = {"h5_meta": ("path",), "h5_slice": ("path",), "h5_stats": ("path",),
             "h5_diff": ("path_a", "path_b"), "h5_accuracy": ("path_a", "path_b", "path_x")}
# A whole-dataset read holds several copies of its arrays at once (a diff of two 64 MiB buffers
# peaked at 3.7 GiB), and nothing in the serve caps its memory or stops it, so one runs in the
# serve only while its files' datasets hold at most this many bytes together once read (not their
# compressed size on disk); a bigger one keeps the lane's
# worker, which its op timeout bounds. h5_meta and h5_slice read a bounded part of a file.
_WHOLE_READS = frozenset({"h5_stats", "h5_diff", "h5_accuracy"})
WHOLE_READ_MAX_BYTES = 16 << 20


def as_read(name, body, cfg_of):
    """``body`` in its read form when it reads only local .h5 files, and as it is otherwise. An H5
    read whose every named path is, by its real path, a regular .h5 file under the allowed roots
    runs in the serve with the other reads, so no H5 read waits on the shared misc lane (a
    whole-dataset read only while its files are small, :data:`WHOLE_READ_MAX_BYTES`). None pages
    a buffer home itself: a run file whose full buffers are still on KernelBox is the background
    fetch's, and the read waits for it (serve/h5_fetch.py:full). A folder, a .pt file or a refused
    path keeps its lane, whatever its name ends in, and so does an h5_meta whose fetch is no
    boolean, which the op refuses. A latency_recompute that a patch's persisted snapshot answers
    whole is a read too (serve/latency_ops.py:snapshot_read): the patched rows a page asks for after a
    patch then never queue behind a GPU run on the kernel's lane. So is a plan read of a kernel's
    saved TOML plan (serve/plan_ops.py:serve_read_subject), so opening a kernel never waits for its
    lane, which a preview queued for a capacity slot may hold; the read checks again once
    it runs, and hands the request back to its lane when anything moved (:func:`hand_back`). So is the
    SASS pane's own ask of a stored listing's pipeline columns (:func:`pipe_page_read`), so a page's first
    rows never wait for a plan or a build on the kernel's lane: on a 9,636-row kernel the bank column's
    first ask waited 60 s behind a plan read and was refused. It is the base listing of the
    build the kernel holds now, and the op hands it back to its lane when the listing is longer than the
    prime takes or the serve's one model slot stays busy.
    ``cfg_of`` makes the request's config, which only these reads need."""
    if name == "sass_pipe":
        try:
            return _CheckedRead(body) if pipe_page_read(cfg_of, body) else body
        except Exception:                   # noqa: BLE001 — what the check cannot read, the lane reads
            return body
    if name == "plan":
        from .plan_ops import serve_read_subject
        try:
            return _CheckedRead(body) if serve_read_subject(cfg_of, body) is not None else body
        except Exception:                   # noqa: BLE001 — what the check cannot read, the worker reads
            return body
    if name == "latency_recompute":
        from .latency_ops import snapshot_read
        snap = snapshot_read(cfg_of(), body) if isinstance(body, dict) else None
        if snap is None:
            return body
        # the op answers from exactly what was checked (latency_ops._op_latency_recompute)
        checked = _CheckedRead(body)
        checked.snapshot = snap
        return checked
    fields = _H5_FILES.get(name)
    if fields is None or not isinstance(body, dict):
        return body
    if name == "h5_meta":
        fetch = body.get("fetch", True)
        if not (fetch is True or fetch is False):
            return body
    from .h5_ops import reads_local_h5_files
    if reads_local_h5_files(cfg_of(), body, fields,
                            max_bytes=WHOLE_READ_MAX_BYTES if name in _WHOLE_READS else None):
        return _CheckedRead(body)
    return body
