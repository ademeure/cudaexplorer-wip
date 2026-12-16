"""``/api/numscope_diff``: numerical-accuracy diff of kernel output bundles,
by numscope (studio/numscope).

Forms: ``{"candidate", "reference"}`` (.h5 with tensors/, .npz, .npy;
numscope.compare_files) or ``{"diff_h5"}``, a KernelScope run with saved
reference or expected values, or a KernelBox dump_diff file whose output_i/
groups pair expected and actual.

The inputs are host paths, so --no-allow-run gates the op, and it fails closed:
the opened descriptor must resolve under the workdir, data dir or a
KBOX_DIFF_ROOT root (validating the opened object closes the rename and symlink
race, and an outside path never learns whether it exists); each file is copied
into an op-private dir with the byte cap enforced during the copy, and only the
copy is read; HDF5 external links, virtual datasets and external storage (which
make h5py open other host files) refuse before any payload read, and declared
sizes, counts and names are bounded. There is no OS sandbox or RSS cgroup: the
gates bound only what a container declares.

numscope imports lazily (a failure is a structured "unavailable"). The reply
carries ``report`` and ``html_file``, the HTML report's path under data/: a
capture item owned by what its input belongs to (captures.owner_of_path), or
``html_note`` saying why none is kept."""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import time
from typing import Tuple


from ..h5x import numscope_unavailable
from .validate import _OpConfig, _exc_payload, _ms, _safe_dir_chain

_DIFF_ROOT_ENV = "KBOX_DIFF_ROOT"
_MAX_DIFF_BYTES = 512 * 1024 * 1024   # physical cap, enforced during the copy
_MAX_LOGICAL_BYTES = 1 << 30          # declared payload cap per file (bombs)
_MAX_OUTPUTS = 64                     # compared outputs / archive members
_MAX_H5_GROUPS = 8 * _MAX_OUTPUTS     # traversal and empty-group CPU bound
_MAX_H5_NAME = 256                    # h5 object / zip member name length


def _allowed_roots(cfg: _OpConfig) -> list:
    """Confinement roots; KBOX_DIFF_ROOT comes from the worker's environment
    snapshot, so changing it needs a restart."""
    roots = [cfg.workdir, cfg.data_dir]
    roots += [p for p in
              os.environ.get(_DIFF_ROOT_ENV, "").split(os.pathsep) if p]
    return [os.path.realpath(r) for r in roots]


def _under_root(path: str, roots) -> bool:
    from ..share_store import inside_share_dir
    if inside_share_dir(path):
        return False                       # the share-link store, whatever link leads there
    for root in roots:
        try:
            if os.path.commonpath((root, path)) == root:
                return True
        except ValueError:                 # different drives on Windows
            continue
    return False


def _checked_path(cfg: _OpConfig, field: str, value):
    """``((realpath, fd, size, mtime_ns), None)`` or a refusal. The returned
    descriptor is the confined object the snapshot reads, so a later swap cannot
    redirect it. Order: string, confinement, existence, size."""
    if not isinstance(value, str) or not value:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{field}' must be a non-empty string "
                                     "(a server-side file path)"})
    # Every path into the data dir's item store, absolute or relative, a reference or one
    # publication's own path, opens in the item's live publication (launch/roots.py:item_file):
    # an expired, removed or replaced item is refused, never read.
    from ..launch.roots import item_file
    from ..toolbox import visible_path
    value, err = item_file(cfg, field, value)
    if err is not None:
        return None, err
    roots = _allowed_roots(cfg)
    if not os.path.isabs(value):
        # a relative path resolves against the allowed roots, never the CWD
        for root in roots:
            cand = visible_path(os.path.join(root, value))
            if cand is not None and _under_root(cand, roots) and os.path.exists(cand):
                value = cand
                break
        else:
            value = os.path.join(roots[0], value)
    rp = visible_path(value)
    if rp is None or not _under_root(rp, roots):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{field}' path {value!r} resolves outside "
                                     "the allowed roots (server workdir, data "
                                     f"dir); set {_DIFF_ROOT_ENV}=<dir[{os.pathsep}"
                                     "dir...]> to allow additional read roots"})
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    # O_NONBLOCK: a raced-in FIFO must not block before fstat rejects it.
    # O_NOFOLLOW rejects a swapped final symlink; parents are checked on the fd.
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(rp, flags)
    except OSError:
        return None, (404, {"ok": False, "stage": "request",
                            "error": f"'{field}': no such file (or not a "
                                     "regular file) "
                                     f"{value!r}"})
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, (404, {"ok": False, "stage": "request",
                                "error": f"'{field}': no such file (or not a "
                                         "regular file) "
                                         f"{value!r}"})
        # the fd's /proc target names the object actually opened, so a parent
        # raced to an outside symlink after realpath() is refused before any read
        proc_fd = f"/proc/self/fd/{fd}"
        if os.path.exists("/proc/self/fd"):
            opened_path = os.path.realpath(proc_fd)
            if not _under_root(opened_path, roots):
                return None, (400, {"ok": False, "stage": "request",
                                    "error": f"'{field}' changed while being "
                                             "validated and the opened file is "
                                             "outside the allowed roots"})
        if st.st_size > _MAX_DIFF_BYTES:
            return None, (413, {"ok": False, "stage": "request",
                                "error": f"'{field}' file is {st.st_size} bytes; "
                                         f"the cap is {_MAX_DIFF_BYTES}"})
        keep = fd
        fd = -1
        return (rp, keep, st.st_size, st.st_mtime_ns), None
    finally:
        if fd >= 0:
            os.close(fd)


def _bounded_copy(src: str, dst: str, source_fd=None):
    """Copy ``src`` into the op-private dir with the byte cap enforced during
    the copy (growth after the pre-filter refuses). -> None or (code, payload)."""
    total = 0
    try:
        # production passes _checked_path's descriptor; the path form serves a unit test
        fd = os.dup(source_fd) if source_fd is not None else os.open(
            src, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as fin, open(dst, "wb") as fout:
            fin.seek(0)
            while True:
                chunk = fin.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_DIFF_BYTES:
                    return (413, {"ok": False, "stage": "request",
                                  "error": f"{os.path.basename(src)!r} exceeded "
                                           f"the {_MAX_DIFF_BYTES}-byte cap "
                                           "while being snapshotted"})
                fout.write(chunk)
    except OSError as e:
        return (400, {"ok": False, "stage": "request",
                      "error": f"could not snapshot {src!r} ({e})"})
    return None


def _field_refuse(field: str):
    """``refuse(msg)`` -> ``(400, {..., error: "'<field>': <msg>"})``."""
    def refuse(msg):
        return (400, {"ok": False, "stage": "request",
                      "error": f"'{field}': {msg}"})
    return refuse


def _scan_h5(path: str, field: str, max_datasets: int,
             max_outputs=None):
    """Structural gate before any h5 payload read: h5py follows external links,
    virtual layouts and external storage to other host files, so they refuse.
    Bounds declared payload, dataset count and name length. Only hard links are
    traversed (soft links alias reachable objects and can cycle).
    ``max_outputs`` caps a bundle's direct members. -> None or a refusal."""
    import h5py

    refuse = _field_refuse(field)
    n_ds, logical = 0, 0
    from ..share_store import served_path
    try:
        with served_path(path) as checked:      # never a file of the share-link store
            f = h5py.File(checked, "r")
    except OSError as e:
        return refuse(f"not a readable HDF5 file ({e})")
    with f:
        stack = [f["/"]]
        seen_groups = set()
        n_groups = 0
        while stack:
            grp = stack.pop()
            group_id = grp.id             # hard-link aliases compare equal
            if group_id in seen_groups:
                continue
            seen_groups.add(group_id)
            n_groups += 1
            if n_groups > _MAX_H5_GROUPS:
                return refuse(f"more than {_MAX_H5_GROUPS} groups refused")
            for name in grp:
                if len(name) > _MAX_H5_NAME:
                    return refuse(f"object name longer than {_MAX_H5_NAME} "
                                  "chars refused")
                link = grp.get(name, getlink=True)
                if isinstance(link, h5py.ExternalLink):
                    return refuse("HDF5 external link refused — the diff "
                                  "reads only self-contained files")
                if not isinstance(link, h5py.HardLink):
                    continue
                obj = grp[name]
                if isinstance(obj, h5py.Group):
                    stack.append(obj)
                    continue
                if not isinstance(obj, h5py.Dataset):
                    continue                       # named datatypes etc.
                if obj.is_virtual:
                    return refuse("HDF5 virtual dataset refused — the diff "
                                  "reads only self-contained files")
                if obj.external:
                    return refuse("HDF5 external storage refused — the diff "
                                  "reads only self-contained files")
                n_ds += 1
                if n_ds > max_datasets:
                    return refuse(f"more than {max_datasets} datasets refused")
                logical += int(obj.size) * int(obj.dtype.itemsize)
                if logical > _MAX_LOGICAL_BYTES:
                    return refuse("declared dataset payload exceeds the "
                                  f"{_MAX_LOGICAL_BYTES}-byte logical cap")
        if max_outputs is not None:
            # numscope enumerates direct tensors/ members, soft aliases included
            tensors_link = f.get("tensors", getlink=True)
            container = f.get("tensors") if tensors_link is not None else f["/"]
            if not isinstance(container, h5py.Group):
                return refuse("the tensors object is not a readable group")
            if len(container) > max_outputs:
                return refuse(f"more than {max_outputs} output members refused")
            expanded = 0
            for name in container:
                try:
                    obj = container.get(name)
                except OSError as e:
                    return refuse(f"output member {name!r} cannot be resolved "
                                  f"({e})")
                if obj is None:
                    return refuse(f"output member {name!r} is a dangling link")
                if isinstance(obj, h5py.Dataset):
                    expanded += int(obj.size) * int(obj.dtype.itemsize)
                    if expanded > _MAX_LOGICAL_BYTES:
                        return refuse("expanded output payload exceeds the "
                                      f"{_MAX_LOGICAL_BYTES}-byte logical cap")
    return None


def _scan_npz(path: str, field: str):
    """The bomb gate for .npz: ZipInfo.file_size is the declared size, checked before np.load."""
    import zipfile

    refuse = _field_refuse(field)
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
    except Exception as e:
        return refuse(f"not a readable .npz zip archive "
                      f"({type(e).__name__}: {e})")
    if len(infos) > _MAX_OUTPUTS:
        return refuse(f"more than {_MAX_OUTPUTS} archive members refused")
    for i in infos:
        if len(i.filename) > _MAX_H5_NAME:
            return refuse(f"member name longer than {_MAX_H5_NAME} chars "
                          "refused")
    if sum(i.file_size for i in infos) > _MAX_LOGICAL_BYTES:
        return refuse("declared uncompressed payload exceeds the "
                      f"{_MAX_LOGICAL_BYTES}-byte logical cap")
    return None


def _scan_input(path: str, field: str, mode: str):
    """The structural gate by form and extension. Bundle datasets are the
    outputs; a dump_diff file has ~4 datasets per group, so it gets a wider budget
    and the loader re-caps groups. .npy needs none: its size is physical."""
    if mode == "diff_h5":
        return _scan_h5(path, field, 8 * _MAX_OUTPUTS)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5"):
        return _scan_h5(path, field, _MAX_OUTPUTS, _MAX_OUTPUTS)
    if ext == ".npz":
        return _scan_npz(path, field)
    return None


def _attr_str(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return "" if v is None else str(v)


def _held(node):
    """``node`` as every H5 reader reads it (h5x.held): a bfloat16 run output, or its
    reference, holds float32 values named bfloat16; Refused when it holds no numbers."""
    from .. import h5x
    h = h5x.held(node)
    h.need("numscope_diff")
    return h


def _load_diff_groups(path: str, *, partial_outputs=None):
    """The dump_diff schema -> (candidate_map, reference_map, {name: candidate dtype}),
    actual being the candidate. Without output_i/ groups, a ``kscope-run@2`` run file
    pairs flat datasets on their ``role``/``param`` attrs, anything else on
    ``out_``/``ref_``. Each side reads as h5x.held reads it, so the ULP grid is the
    candidate's own dtype, bfloat16 included. When provided, ``partial_outputs``
    records flat pairs that cover only a prefix of a buffer."""
    import h5py
    cand, ref, dtypes = {}, {}, {}
    expanded = 0
    from ..share_store import served_path
    with served_path(path) as checked, h5py.File(checked, "r") as f:
        for name, node in f.items():
            if (isinstance(node, h5py.Group)
                    and "expected" in node and "actual" in node):
                if len(cand) >= _MAX_OUTPUTS:
                    raise ValueError(f"more than {_MAX_OUTPUTS} output groups "
                                     "refused")
                expected, actual = node["expected"], node["actual"]
                if not (isinstance(expected, h5py.Dataset)
                        and isinstance(actual, h5py.Dataset)):
                    raise ValueError(f"output group {name!r} expected/actual "
                                     "members must be datasets")
                expected, actual = _held(expected), _held(actual)
                expanded += (expected.size * expected.values.itemsize
                             + actual.size * actual.values.itemsize)
                if expanded > _MAX_LOGICAL_BYTES:
                    raise ValueError("expanded expected/actual payload exceeds "
                                     f"the {_MAX_LOGICAL_BYTES}-byte logical cap")
                ref[str(name)] = expected.numbers("numscope_diff")
                cand[str(name)] = actual.numbers("numscope_diff")
                dtypes[str(name)] = actual.dtype
        # a run file whose datasets carry role/param attrs pairs on them alone, also when no output has a pair
        attributed = False
        from .. import h5x
        run_file = _attr_str(f.attrs.get("convention")) == h5x.RUN_CONVENTION

        def read_pair(stem, expected, actual):
            n = min(expected.size, actual.size)
            count = max(expected.size, actual.size)
            if run_file:
                counts = {int(side.ds.attrs["count"]) for side in (expected, actual) if "count" in side.ds.attrs}
                if len(counts) > 1 or (counts and min(counts) < count):
                    raise ValueError(f"output {stem!r} has inconsistent buffer counts")
                if counts:
                    count = counts.pop()
            if partial_outputs is not None and n < count:
                partial_outputs[stem] = {"compared": n, "count": count}
            ref[stem] = expected.numbers("numscope_diff").reshape(-1)[:n]
            cand[stem] = actual.numbers("numscope_diff").reshape(-1)[:n]
            dtypes[stem] = actual.dtype

        if not cand and run_file:
            # pair on attrs, never names: an input called `ref_y` pushes the real
            # reference to `ref_y__p1`, and prefix pairing would compare the wrong two
            outs, refs, exps = {}, {}, {}
            for name, node in f.items():
                if not isinstance(node, h5py.Dataset):
                    continue
                if "gpu" in node.attrs:
                    # a per-GPU copy (h5_every_gpu) shares its buffer's param, and is not the
                    # GPU zero output the reference was compared with
                    continue
                try:
                    pi = int(node.attrs["param"])
                except (KeyError, TypeError, ValueError):
                    continue
                role = _attr_str(node.attrs.get("role"))
                attributed = attributed or bool(role)
                if role in ("out", "output"):
                    outs[pi] = (str(name), node)
                elif role == "ref":
                    refs[pi] = (str(name), node)
                elif role == "expected":
                    exps[pi] = (str(name), node)
            for pi in sorted(outs):
                if pi not in refs and pi not in exps:
                    continue
                oname, actual = outs[pi]
                expected = refs[pi][1] if pi in refs else exps[pi][1]
                stem = oname[4:] if oname.startswith("out_") else oname
                if stem in cand:
                    continue
                if len(cand) >= _MAX_OUTPUTS:
                    raise ValueError(f"more than {_MAX_OUTPUTS} output "
                                     "pairs refused")
                expected, actual = _held(expected), _held(actual)
                expanded += (expected.size * expected.values.itemsize
                             + actual.size * actual.values.itemsize)
                if expanded > _MAX_LOGICAL_BYTES:
                    raise ValueError("expanded expected/actual payload "
                                     f"exceeds the {_MAX_LOGICAL_BYTES}-"
                                     "byte logical cap")
                read_pair(stem, expected, actual)
        if not cand and not attributed:
            # flat `out_<p>`/`ref_<p>` or `out_<p>`/`expected_<p>` pairs (serve/run_h5.py) in a file
            # without role attrs; `got_`/`expected_` is the older spelling (a KernelBox suite), tried
            # first, and a file with any such pair is a suite, read by that spelling alone, so that its
            # inputs named `out_<n>` and `ref_<n>` are never taken for a pair, whatever their suffix. A
            # KernelScope run file (RUN_CONVENTION) is no suite: it never writes that spelling, so its
            # `got_`/`expected_` datasets are inputs, and its out_/ref_ pairs are the outputs
            spellings = (("out_", "ref_"), ("out_", "expected_"))
            for out_pre, ref_pre in spellings if run_file else (("got_", "expected_"),) + spellings:
                for name, node in f.items():
                    if not (isinstance(node, h5py.Dataset)
                            and name.startswith(out_pre)):
                        continue
                    stem = name[len(out_pre):]
                    if stem in cand or (ref_pre + stem) not in f \
                            or not isinstance(f[ref_pre + stem], h5py.Dataset):
                        continue
                    if len(cand) >= _MAX_OUTPUTS:
                        raise ValueError(f"more than {_MAX_OUTPUTS} output "
                                         "pairs refused")
                    expected, actual = _held(f[ref_pre + stem]), _held(node)
                    expanded += (expected.size * expected.values.itemsize
                                 + actual.size * actual.values.itemsize)
                    if expanded > _MAX_LOGICAL_BYTES:
                        raise ValueError("expanded expected/actual payload "
                                         f"exceeds the {_MAX_LOGICAL_BYTES}-"
                                         "byte logical cap")
                    read_pair(stem, expected, actual)
                if out_pre == "got_" and cand:
                    break
    if not cand and attributed:
        raise ValueError("no output of this run file has a reference side (ref_<p>) or the plan's "
                         "expected values (expected_<p>) to compare it with")
    if not cand:
        raise ValueError(
            "no groups with expected/actual datasets and no out_<p>/"
            "ref_<p> pairs — not a kernelbox dump_diff .h5 "
            "(kbox.h5.dump_diff writes output_i/{expected,actual}) nor a "
            "KernelScope run .h5")
    return cand, ref, dtypes


def _load_input_set_words(path: str) -> str:
    """The header words for the input set a run file holds (run_h5.input_set_words), "" for a file
    that does not say."""
    import h5py
    from .run_h5 import input_set_words
    from ..share_store import served_path
    with served_path(path) as checked, h5py.File(checked, "r") as f:
        return input_set_words(_attr_str(f.attrs["input_set"]) if "input_set" in f.attrs else "",
                               _attr_str(f.attrs["input_sets_other"])
                               if "input_sets_other" in f.attrs else "")


def _report_stem(mode: str, checked) -> str:
    """The same inputs give the same file, so a re-run replaces its report."""
    h = hashlib.sha256(mode.encode())
    for p, _fd, size, mtime_ns in checked:
        h.update(b"\0" + os.fsencode(p) + b"\0" + str(size).encode()
                 + b"\0" + str(mtime_ns).encode())
    return h.hexdigest()[:16]


NUMSCOPE_DIFF_KEYS = frozenset({"diff_h5", "candidate", "reference"})


def _op_numscope_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Numerical-accuracy comparison of a run's H5 outputs against a reference through numscope (ULP and pathology statistics)."""
    diff_h5 = body.get("diff_h5")
    candidate = body.get("candidate")
    reference = body.get("reference")
    if diff_h5 is not None and (candidate is not None or reference is not None):
        return 400, {"ok": False, "stage": "request",
                     "error": "'diff_h5' and 'candidate'/'reference' are "
                              "mutually exclusive — a dump_diff file already "
                              "carries both sides"}
    if diff_h5 is None and (candidate is None or reference is None):
        return 400, {"ok": False, "stage": "request",
                     "error": "pass 'candidate'+'reference' bundle paths "
                              "(.h5/.npz/.npy), or a single 'diff_h5' kernelbox "
                              "dump_diff file"}
    if diff_h5 is not None:
        p, err = _checked_path(cfg, "diff_h5", diff_h5)
        if err is not None:
            return err
        mode, checked, fields = "diff_h5", [p], ["diff_h5"]
    else:
        c, err = _checked_path(cfg, "candidate", candidate)
        if err is not None:
            return err
        r, err = _checked_path(cfg, "reference", reference)
        if err is not None:
            os.close(c[1])
            return err
        mode, checked, fields = "bundles", [c, r], ["candidate", "reference"]
    originals = [p[0] for p in checked]
    report_stem = _report_stem(mode, checked)

    t0 = time.monotonic()
    try:
        import numscope
        from numscope import json_safe   # NaN-safe for allow_nan=False
        import h5py                            # noqa: F401
    except Exception as e:
        for _p, fd, _size, _mtime in checked:
            os.close(fd)
        return 200, {"ok": False, "stage": "unavailable", "kind": "unavailable",
                     **numscope_unavailable(e)}

    # every read below hits the private copies
    try:
        snap = tempfile.mkdtemp(prefix=".nsdiff.", dir=cfg.workdir)
    except OSError as e:
        for _p, fd, _size, _mtime in checked:
            os.close(fd)
        return 200, _exc_payload("persist", e, mode=mode)
    try:
        copies = []
        try:
            for i, (src, fd, _size, _mtime) in enumerate(checked):
                dst = os.path.join(snap, f"{i}_{os.path.basename(src)}")
                err = _bounded_copy(src, dst, fd)
                if err is not None:
                    return err
                copies.append(dst)
        finally:
            for _p, fd, _size, _mtime in checked:
                os.close(fd)
        try:
            for dst, field in zip(copies, fields):
                err = _scan_input(dst, field, mode)
                if err is not None:
                    return err
        except Exception as e:
            return 200, _exc_payload("scan", e, mode=mode)
        partial = ""
        try:
            if mode == "diff_h5":
                prefixes = {}
                cand, ref, dtypes = _load_diff_groups(copies[0], partial_outputs=prefixes)
                from numscope import is_float_dtype
                # a float's grid by its name (bfloat16 values read as float32),
                # never one inferred from widened values; an integer's from its values
                for k, v in dtypes.items():
                    if cand[k].dtype.kind == "f" and not is_float_dtype(v):
                        return 200, {"ok": False, "stage": "compare", "mode": mode,
                                     "error": f"no ULP grid for {v} (output {k!r})"}
                rep = numscope.compare_outputs(
                    cand, ref, op=" · ".join(filter(None, (os.path.basename(originals[0]),
                                                           _load_input_set_words(copies[0])))),
                    dtypes={k: v for k, v in dtypes.items() if is_float_dtype(v)})
                if prefixes:
                    if len(prefixes) == 1:
                        name, sizes = next(iter(prefixes.items()))
                        partial = f"Compared the first {sizes['compared']:,} of {sizes['count']:,} values in {name}"
                    else:
                        partial = f"Compared only the saved samples for {len(prefixes)} outputs"
                    rep.op += " · " + partial
                    rep.meta["partial_outputs"] = prefixes
            else:
                rep = numscope.compare_files(
                    copies[0], copies[1], op=os.path.basename(originals[0]))
            if not rep.outputs:
                # numscope gives {} for a root-level layout: an empty report refuses
                return 200, {"ok": False, "stage": "compare", "mode": mode,
                             "error": "the bundles yielded no comparable "
                                      "outputs (an .h5 bundle carries datasets "
                                      "under its tensors/ group; .npz/.npy are "
                                      "read whole)"}
        except Exception as e:
            return 200, _exc_payload("compare", e, mode=mode)

        # The report is a capture of what it read: owned by the item its first input lies in (a
        # run's .h5 goes with its run), or kept by the kernel whose work dir holds it. It renders
        # in the op's private copy dir, then is published whole.
        from .. import captures
        kernel, owner = captures.owner_of_path(cfg.data_dir, cfg.workdir, originals[0])
        html_file, html_note = None, None
        if kernel is None and owner is None:
            html_note = ("the HTML report is not kept: its input belongs to no kernel or run "
                         "on this serve")
        else:
            fname = report_stem + ".numscope.html"
            try:
                tmp_html = os.path.join(snap, fname)
                numscope.save_html(rep, tmp_html)
                html_file = captures.publish_numscope_report(
                    cfg.data_dir, report_stem, fname, tmp_html, kernel=kernel, owner=owner)
            except Exception as e:
                return 200, _exc_payload("persist", e, mode=mode)

        payload = {"ok": True, "stage": "done", "mode": mode,
                   "report": json_safe(rep.summary()),
                   **({"html_file": html_file} if html_file else {"html_note": html_note}),
                   "elapsed_ms": _ms(t0)}
        if mode == "diff_h5":
            payload["diff_h5"] = originals[0]
            if partial:
                payload["partial"] = partial
            # it compared only what "Saved outputs" let the run's .h5 keep, which it says
            from .run_h5 import saved_notes
            note = saved_notes(copies[0])
            if note:
                payload["saved_outputs"] = note
        else:
            payload["candidate"], payload["reference"] = originals
        return 200, payload
    finally:
        shutil.rmtree(snap, ignore_errors=True)
