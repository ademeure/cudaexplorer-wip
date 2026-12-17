"""Goldens for the torchgraph op dump (v1), recorded before its rewrite.

The OPDUMP rewrite (torchgraph-opdump@2: a numpy-only reader, one decode,
one kbox renderer) must keep what users see today. These goldens pin it on
the committed v1 fixtures in ``fixtures/opdump_v1/`` (producer:
``make_fixtures.py`` there):

(a) ``<stem>.kbox_text.json``: every kbox script the renderer
    (``torch_graph.kbox_render``) writes, byte for byte (per-group,
    uniquified and ``--chain``, for each section and strategy), plus a
    canonical sha of every dataset and attribute of the case H5 files it
    writes. (a) and (b) run twice: on the committed v1 fixture, and on the
    same capture written by today's torchgraph-opdump@2 writer; both must
    match the one golden.
(b) ``<stem>.replay.json``: every generated script run on CPU on each of
    its case files, as per-output value shas.
(c) ``decode_v1.json``: every tensor of every fixture through each live
    decoder (torch_graph ``load_h5_tensors``, kernelbox ``load_graph``,
    kernelscope ``h5x.load_array`` and ``h5x.dataset_stats``, numscope
    ``load_bundle`` and its h5py fallback), against the true values. A row
    that disagrees with the truth is marked ``known_bug``.
(d) ``visualizer_nodemap.json``: the visualizer's node -> H5 path map.

Re-record (after a reviewed, intended change only):

    OPDUMP_GOLDEN_RECORD=1 pytest tests/test_opdump_golden.py

``test_decoders_agree_with_truth`` is the positive control for the decode
fix: it was red on the P0 tree (a strict xfail: 64 known_bug rows, fp8 and
the other raw_uint8 spellings) and is green since every reader goes through
``tg_opdump``'s one decode (OPDUMP P1).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

# The conftest's opdump_v2_dumps builds every v2 dump in a fresh interpreter (about 10 s),
# once per xdist worker that asks for it, so under `pytest -n --dist loadgroup` this file
# joins test_opdump_records.py's group and the two share one worker and one build.
pytestmark = pytest.mark.xdist_group("tests/test_opdump_records.py")

FIX = Path(__file__).resolve().parent / "fixtures" / "opdump_v1"
GOLD = FIX / "golden"
RECORD = os.environ.get("OPDUMP_GOLDEN_RECORD") == "1"

OPDUMPS = ("mlp_fwbw", "fp8_fp16safe", "lossy_aggressive", "lossy_f32round",
           "opt_adamw", "literals_fw")
# Argument spellings literals_fw's v1 replay_script attributes must hold,
# so the rewrite's tagged-argument JSON is checked on each of them.
LITERALS = (", -inf)", "], nan, ", ", 0.0, inf, -1e+30)", ", -0.0, inf)",
            ", [0, 1], True)", ", 1, 1, 7, 2)", "dtype=torch.int64",
            'device=torch.device("cpu")', "memory_format=torch.channels_last",
            ", -1, False)")
# The section a single-graph dump renders as (default: forward).
SINGLE_GRAPH_KIND = {"opt_adamw": "optimizer"}
DECODE_FIXTURES = OPDUMPS + ("dsv4_spellings",)
DECODERS = ("torchgraph", "kbox", "kscope", "kscope_stats", "numscope",
            "numscope_h5py")
# Decoders whose result states the tensor's true dtype. numscope works on
# values only (a numpy array cannot hold bf16), so only its values count.
REPORTS_DTYPE = {"torchgraph", "kbox", "kscope"}


# -- canonical forms ----------------------------------------------------------

def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _jsonable(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return _jsonable(v.item())
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return repr(v)
    return v


def _values(x) -> np.ndarray:
    """Any decoded tensor or array -> its values, representation-free:
    float64 for floating types, int64 for integers and bools."""
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu()
        if t.dtype.is_floating_point:
            return t.to(torch.float64).numpy()
        return t.to(torch.int64).numpy()
    a = np.asarray(x)
    if a.dtype.kind == "f":
        return a.astype(np.float64)
    return a.astype(np.int64)


def _value_sha(x) -> str:
    a = np.ascontiguousarray(_values(x))
    if a.dtype.kind == "f":
        a = a.copy()
        a[np.isnan(a)] = np.nan          # one NaN bit pattern
    return _sha(repr((list(a.shape), str(a.dtype))).encode() + a.tobytes())


def _dtype_name(d) -> str:
    s = str(d)
    return s[len("torch."):] if s.startswith("torch.") else s


def _attr_sha(attrs) -> str:
    items = {k: _jsonable(attrs[k]) for k in sorted(attrs)}
    return _sha(json.dumps(items, sort_keys=True).encode())


def _h5_canon(path: Path) -> dict:
    """{link path: canonical sha of its data and attributes}. Every link
    path is listed, so a hard-linked dataset appears under each name."""
    out = {}

    def walk(grp, prefix):
        out[prefix or "/"] = {"attrs": _attr_sha(dict(grp.attrs))}
        for name in sorted(grp):
            obj, p = grp[name], f"{prefix}{name}"
            if isinstance(obj, h5py.Group):
                walk(obj, p + "/")
                continue
            raw = np.asarray(obj[()])
            out[p] = {"attrs": _attr_sha(dict(obj.attrs)),
                      "dtype": str(obj.dtype), "shape": list(obj.shape),
                      "data": _sha(raw.tobytes())}

    with h5py.File(path, "r") as f:
        walk(f, "")
    return out


# -- golden store -------------------------------------------------------------

def _check(name: str, got, record: bool = True) -> None:
    path = GOLD / name
    text = json.dumps(got, indent=1, sort_keys=True) + "\n"
    if RECORD and record:
        GOLD.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return
    assert path.exists(), (f"no golden {path}; record it with "
                           "OPDUMP_GOLDEN_RECORD=1")
    want = json.loads(path.read_text())
    got = json.loads(text)
    if got != want:
        pytest.fail(f"{name} differs from its golden:\n"
                    + "\n".join(_diff(want, got)[:20]), pytrace=False)


def _diff(want, got, where="") -> list[str]:
    if isinstance(want, dict) and isinstance(got, dict):
        out = []
        for k in sorted(set(want) | set(got)):
            if k not in got:
                out.append(f"  {where}/{k}: missing")
            elif k not in want:
                out.append(f"  {where}/{k}: new")
            else:
                out.extend(_diff(want[k], got[k], f"{where}/{k}"))
        return out
    if want != got:
        return [f"  {where}: {str(want)[:120]!r} -> {str(got)[:120]!r}"]
    return []


# -- (a) + (b): kbox scripts ---------------------------------------------------

def _sections(h5: Path, single_kind: str) -> list[tuple[str, str]]:
    """(section, strategy) pairs the dump holds, from its _meta. A
    single-graph dump's labels carry no kind ("line", or "groups" for a
    one-strategy dump, which renders under the default strategy)."""
    with h5py.File(h5, "r") as f:
        labels = [_jsonable(s) for s in f["_meta"].attrs.get("sections", [])]
    pairs = []
    for lab in labels:
        if "/" in lab:
            kind, strat = lab.split("/", 1)
        else:
            kind, strat = single_kind, ("line" if lab == "groups" else lab)
        pairs.append((kind, strat))
    return sorted(set(pairs))


def _render(h5: Path, out: Path, single_kind: str
            ) -> tuple[dict[str, Path], dict[str, str]]:
    """Every generator mode -> its output directory, and the modes that
    raised -> the error. A raise is today's behaviour too, so it is pinned
    (fp8 inputs: the case-H5 writer cannot store float8). The first
    (section, strategy) pair is also rendered with validate=True."""
    from torch_graph.kbox_render import render

    modes, errors = {}, {}
    pairs = _sections(h5, single_kind)
    for sec, strat in pairs:
        todo = ["all", "unique", "chain"]
        if (sec, strat) == pairs[0]:
            todo += ["all_validate", "chain_validate"]
        for mode in todo:
            d = out / f"{sec}_{strat}_{mode}"
            d.mkdir(parents=True)
            validate = mode.endswith("_validate")
            try:
                if mode.startswith("chain"):
                    render(str(h5), "section", out=str(d / "chain.py"),
                           section=sec, strategy=strat, validate=validate)
                else:
                    render(str(h5), "unique" if mode == "unique" else "group",
                           out=str(d), section=sec, strategy=strat,
                           validate=validate)
            except Exception as e:
                errors[d.name] = f"{type(e).__name__}: {e}"
            modes[d.name] = d
    return modes, errors


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, request):
    """(stem, source) -> (h5, modes, errors). source "v1" renders the
    committed v1 fixture; "v2" renders the same capture written by today's
    writer (conftest ``opdump_v2_dumps``), which must match the same
    goldens byte for byte and value for value."""
    cache = {}

    def get(stem, source="v1"):
        if (stem, source) not in cache:
            root = tmp_path_factory.mktemp(f"kbox_{stem}_{source}")
            h5 = root / f"{stem}.h5"
            orig = FIX / f"{stem}.h5" if source == "v1" else \
                request.getfixturevalue("opdump_v2_dumps")[stem]
            shutil.copyfile(orig, h5)
            cache[stem, source] = (h5, *_render(
                h5, root / "out", SINGLE_GRAPH_KIND.get(stem, "forward")))
        return cache[stem, source]
    return get


def _norm_text(text: str, h5: Path, root: Path) -> str:
    return (text.replace(str(root), "<OUT>").replace(str(h5), "<H5>")
            .replace(str(FIX), "<FIX>"))


@pytest.mark.parametrize("source", ("v1", "v2"))
@pytest.mark.parametrize("stem", OPDUMPS)
def test_kbox_text_golden(stem, source, rendered):
    h5, modes, errors = rendered(stem, source)
    texts, files, cases = {}, {}, {}
    for mode, d in sorted(modes.items()):
        for p in sorted(d.rglob("*")):
            rel = f"{mode}/{p.relative_to(d)}"
            if p.suffix == ".py":
                text = _norm_text(p.read_text(), h5, d)
                key = _sha(text.encode())
                texts[key] = text.splitlines()
                files[rel] = key
            elif p.suffix == ".h5":
                cases[rel] = _h5_canon(p)
    assert files, f"{stem}: the generator wrote no scripts"
    _check(f"{stem}.kbox_text.json",
           {"files": files, "texts": texts, "case_h5": cases,
            "errors": errors}, record=source == "v1")


def _run_script(script: Path) -> dict:
    kbox_h5 = pytest.importorskip("kernelbox.h5")

    ns = {"__name__": "kbox_case", "__file__": str(script)}
    try:
        code = compile(script.read_text(), str(script), "exec")
    except SyntaxError as e:     # today's generator can emit invalid code
        return {"error": f"SyntaxError: {e.msg} (line {e.lineno})"}
    exec(code, ns)
    cfg = ns["init_once"]()
    if "h5" in cfg:
        case_files = [script.parent / cfg["h5"]]
    else:
        case_files = sorted((script.parent / cfg["h5_suite"]).glob("*.h5"))
    out = {}
    for case in case_files:
        td = kbox_h5.load(str(case), device="cpu")
        try:
            res = ns["run"](td)
        except Exception as e:   # pinned too: the renderer rewrite fixes it
            msg = str(e).splitlines()[0] if str(e) else ""
            out[case.name] = {"error": f"{type(e).__name__}: "
                              + re.sub(r"0x[0-9a-f]+", "0x?", msg)}
            continue
        res = res if isinstance(res, (list, tuple)) else [res]
        out[case.name] = [
            f"{_dtype_name(r.dtype)}:{_value_sha(r)}"
            if isinstance(r, torch.Tensor) else repr(r) for r in res]
    return out


@pytest.fixture
def kbox_cache(monkeypatch):
    """A private kernelbox H5 load cache, so this test's loads neither leak
    into nor read from the process-wide one."""
    import collections
    kbox_h5 = pytest.importorskip("kernelbox.h5")

    monkeypatch.setattr(kbox_h5, "load_cache", collections.OrderedDict())


@pytest.mark.parametrize("source", ("v1", "v2"))
@pytest.mark.parametrize("stem", OPDUMPS)
def test_replay_values_golden(stem, source, rendered, kbox_cache):
    h5, modes, _errors = rendered(stem, source)
    prev = torch.get_num_threads()
    torch.set_num_threads(1)            # one reduction order
    try:
        got = {}
        for mode, d in sorted(modes.items()):
            for p in sorted(d.glob("*.py")):
                got[f"{mode}/{p.name}"] = _run_script(p)
    finally:
        torch.set_num_threads(prev)
    assert got, f"{stem}: no scripts ran"
    _check(f"{stem}.replay.json", got, record=source == "v1")


def test_literals_fixture_covers_arguments():
    """The literals fixture holds every argument spelling in LITERALS, so a
    fixture regen cannot drop one while goldens (a) and (b) stay green."""
    scripts = []
    with h5py.File(FIX / "literals_fw.h5", "r") as f:
        f.visititems(lambda _n, o: scripts.append(
            _jsonable(o.attrs.get("replay_script", ""))))
    body = "\n".join(scripts)
    missing = [lit for lit in LITERALS if lit not in body]
    assert not missing, f"literals_fw.h5 replay scripts lack {missing}"


# -- (c): the decode table -----------------------------------------------------

def _truth(ds) -> tuple[str, np.ndarray]:
    """(true dtype, true values) of one /tensors dataset, from its attrs.

    raw_uint8_from_<dtype> is the tensor's bytes, reinterpreted as <dtype>.
    Every other spelling stores values (widened exactly, or rounded when the
    writer said so), and those values are the truth the file can give."""
    raw = np.asarray(ds[()])
    td = _jsonable(ds.attrs.get("torch_dtype", ""))
    sa = _jsonable(ds.attrs.get("stored_as", ""))
    true_dtype = _dtype_name(td) if td else str(raw.dtype)
    if sa.startswith("raw_uint8_from_"):
        t = torch.from_numpy(raw.copy()).view(
            getattr(torch, sa[len("raw_uint8_from_"):]))
        return true_dtype, _values(t)
    return true_dtype, _values(raw)


def _stats_of(vals: np.ndarray) -> dict:
    v = vals.astype(np.float64).reshape(-1)
    fin = v[np.isfinite(v)]
    return {"absmax": float(np.abs(fin).max()) if fin.size else None,
            "mean": float(fin.mean()) if fin.size else None}


def _close(got, want, slack) -> bool:
    if got is None or want is None:
        return got is None and want is None
    return abs(got - want) <= 1e-8 * abs(want) + slack


def _decode_rows(h5: Path, monkeypatch) -> dict:
    from torch_graph._utils import load_h5_tensors
    kbox_h5 = pytest.importorskip("kernelbox.h5")
    try:
        from lineinfo_split import h5x
    except ImportError:
        h5x = None
    from numscope import load_bundle

    tg = load_h5_tensors(str(h5))
    kb = kbox_h5.load_graph(str(h5), device="cpu")
    ns_live = load_bundle(h5)
    with monkeypatch.context() as m:        # numscope without torch_graph
        m.setitem(sys.modules, "torch_graph._utils", None)
        ns_h5py = load_bundle(h5)

    rows = {}
    with h5py.File(h5, "r") as f:
        keys = sorted(f["tensors"])
        truth = {k: _truth(f["tensors"][k]) for k in keys}
        attrs = {k: {a: _jsonable(f["tensors"][k].attrs.get(a, ""))
                     for a in ("torch_dtype", "stored_as")} for k in keys}
    for k in keys:
        true_dtype, true_vals = truth[k]
        tsha = _value_sha(true_vals)
        row = {"torch_dtype": attrs[k]["torch_dtype"],
               "stored_as": attrs[k]["stored_as"] or "native",
               "true_dtype": true_dtype, "shape": list(true_vals.shape),
               "truth": tsha}
        dec = {}
        for name, x in (("torchgraph", tg[k]), ("kbox", kb[k]),
                        ("numscope", ns_live[k]), ("numscope_h5py", ns_h5py[k])):
            dec[name] = {"dtype": _dtype_name(getattr(x, "dtype", "")),
                         "sha": _value_sha(x)}
        if h5x is not None:
            arr, info = h5x.load_array(str(h5), f"tensors/{k}")
            dec["kscope"] = {"dtype": _dtype_name(info["dtype"]),
                             "sha": _value_sha(arr)}
            try:
                st = h5x.dataset_stats(str(h5), f"tensors/{k}")
                dec["kscope_stats"] = {"absmax": st["absmax"], "mean": st["mean"]}
            except Exception as e:                      # recorded, not hidden
                dec["kscope_stats"] = {"error": f"{type(e).__name__}: {e}"}
        want_stats = _stats_of(true_vals)
        for name, d in dec.items():
            if name == "kscope_stats":
                # kscope rounds to 9 significant digits, and its mean is
                # chunk-merged, so both get a slack far below any real bug.
                bad = "error" in d or not (
                    _close(d["absmax"], want_stats["absmax"], 0.0)
                    and _close(d["mean"], want_stats["mean"],
                               1e-12 * (want_stats["absmax"] or 0.0)))
            else:
                bad = d["sha"] != tsha or (name in REPORTS_DTYPE
                                           and d["dtype"] != true_dtype)
            if bad:
                d["known_bug"] = True
        row["decoders"] = dec
        rows[k] = row
    return rows


def _decode_table(monkeypatch) -> dict:
    return {stem: _decode_rows(FIX / f"{stem}.h5", monkeypatch)
            for stem in DECODE_FIXTURES}


def _known_bugs(table) -> list[str]:
    return sorted(f"{stem}/{k}/{dec}"
                  for stem, rows in table.items() for k, row in rows.items()
                  for dec, d in row["decoders"].items() if d.get("known_bug"))


def test_decode_golden(monkeypatch, kbox_cache):
    table = _decode_table(monkeypatch)
    spellings = {row["stored_as"] for rows in table.values()
                 for row in rows.values()}
    # The fixtures must cover the writer's whole storage vocabulary and the
    # spellings an external writer uses; a fixture regen that drops one fails here.
    assert spellings >= {
        "native", "float32_from_bfloat16", "float32_from_float16",
        "float16_from_bfloat16", "float16_lossy_from_bfloat16",
        "float16_lossy_from_float32", "float32_rounded_bf16",
        "raw_uint8_from_float8_e4m3fn", "raw_uint8_from_float8_e5m2",
        "raw_uint8_from_float8_e8m0fnu", "raw_uint8_from_int8",
        "raw_uint8_from_uint8", "raw_uint8_from_bool"}, sorted(spellings)
    # Every byte code of each fp8 format (and int8) is decoded somewhere, so
    # a wrong entry in the rewrite's 256-entry lookup tables moves a row.
    codes: dict[str, set] = {}
    for stem in DECODE_FIXTURES:
        with h5py.File(FIX / f"{stem}.h5", "r") as f:
            for ds in f["tensors"].values():
                sa = _jsonable(ds.attrs.get("stored_as", ""))
                if sa.startswith("raw_uint8_from_"):
                    codes.setdefault(sa, set()).update(
                        np.asarray(ds[()]).reshape(-1).tolist())
    for dt in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "int8"):
        n = len(codes.get(f"raw_uint8_from_{dt}", ()))
        assert n == 256, f"{dt}: the fixtures hold {n}/256 byte codes"
    pytest.importorskip("lineinfo_split.h5x")
    _check("decode_v1.json", table)


def test_decoders_agree_with_truth(monkeypatch, kbox_cache):
    bugs = _known_bugs(_decode_table(monkeypatch))
    assert not bugs, f"{len(bugs)} decoder rows disagree with the truth: {bugs}"


# -- (d): the visualizer node map ------------------------------------------------

@pytest.mark.parametrize("source", ("v1", "v2"))
def test_visualizer_nodemap_golden(source, request):
    from torch_graph.visualizer import _encode_h5

    paths = ({stem: FIX / f"{stem}.h5" for stem in OPDUMPS}
             if source == "v1" else request.getfixturevalue("opdump_v2_dumps"))
    got = {stem: _encode_h5(str(paths[stem]))[1] for stem in OPDUMPS}
    assert all(got.values()), "an empty node map pins nothing"
    _check("visualizer_nodemap.json", got, record=source == "v1")


# -- positive controls: the goldens can fail -----------------------------------

def test_golden_compare_catches_one_byte(tmp_path):
    """One changed byte in a recorded text must be reported."""
    name = "mlp_fwbw.kbox_text.json"
    want = json.loads((GOLD / name).read_text())
    key = sorted(want["texts"])[0]
    lines = list(want["texts"][key])
    i = next(j for j, ln in enumerate(lines) if ln)
    lines[i] = chr(ord(lines[i][0]) ^ 1) + lines[i][1:]
    mutated = dict(want, texts=dict(want["texts"], **{key: lines}))
    assert _diff(want, mutated), "the golden compare missed a one-byte change"


def test_fixture_one_byte_flip_changes_goldens(tmp_path, monkeypatch,
                                               kbox_cache):
    """One flipped byte in a fixture tensor must move its decode row and
    its case-H5 sha: the goldens see the data, not just the names."""
    src = FIX / "mlp_fwbw.h5"
    dst = tmp_path / "mlp_fwbw.h5"
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        # a native float32 tensor; flip the low exponent bit of element 0
        k = next(n for n in sorted(f["tensors"])
                 if "stored_as" not in f["tensors"][n].attrs
                 and f["tensors"][n].dtype == np.float32
                 and f["tensors"][n].size)
        ds = f["tensors"][k]
        a = np.asarray(ds[()]).copy()
        b = a.reshape(-1).view(np.uint8)
        b[a.dtype.itemsize - 1] ^= 1
        ds[...] = a
    before = _decode_rows(src, monkeypatch)[k]
    after = _decode_rows(dst, monkeypatch)[k]
    assert before["truth"] != after["truth"]
    decs = ("torchgraph", "kbox", *(("kscope",) if "kscope" in before["decoders"] else ()),
            "numscope", "numscope_h5py")
    for dec in decs:
        assert before["decoders"][dec]["sha"] != after["decoders"][dec]["sha"], dec
    assert _h5_canon(src)[f"tensors/{k}"] != _h5_canon(dst)[f"tensors/{k}"]
