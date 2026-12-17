"""Build artifact@1 and IR sidecars from a validated DSL bundle, reading only the bundle and
cubin (never compiling or reading the user's disk) and reusing phase A's disassembly, flow,
latency and attribution. nvdisasm -gp maps SASS into the embedded PTX; loc() resolves IR/PTX;
.nv.tileir.debug_line maps cuTile SASS to Tile IR (docs/IMPORT_BINARY.md §§5-6). User display
paths are relative to their longest common directory, libraries use bundle display paths, and
joins use exact unique paths, never basenames."""
from __future__ import annotations

import collections
import hashlib
import posixpath
import re
import struct
from typing import Dict, List, Optional, Tuple

from . import import_loc, nvtools, regmap, sassflow

ORIGIN = "import"

IR_DIR = "ir"

DSL_LABELS = {"triton": "Triton", "cutedsl": "CuTe DSL", "cutile": "cuTile",
              "other": "a DSL"}
# The Python DSLs whose capture hooks rebuild and re-import; 'other' is a cubin pushed by hand
# (kscope-capture push), often nvcc's, whose sources may be CUDA.
PYTHON_DSLS = ("triton", "cutedsl", "cutile")


def imported_what(dsl) -> str:
    """``an imported <what>`` for a refusal: the DSL's name, or just 'binary' for 'other'."""
    return f"{DSL_LABELS[dsl]} binary" if dsl in PYTHON_DSLS else "binary"


def read_only_why(dsl) -> Tuple[str, str]:
    """``(what is read-only, how to change it)`` for an import, true per DSL."""
    if dsl in PYTHON_DSLS:
        return ("its Python is read-only and is never recompiled here",
                f"to change its Python, rebuild it with {DSL_LABELS[dsl]} and import it again")
    return ("its sources are read-only and are never recompiled here",
            "to change it, rebuild the cubin and import it again")


def _source_lang(dsl, path: str) -> str:
    """A shipped file's language: Python for a Python DSL; by extension for a hand push."""
    if dsl in PYTHON_DSLS:
        return "python"
    ext = path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
    if ext in ("py", "pyi"):
        return "python"
    if ext in ("cu", "cuh", "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "inl"):
        return "cuda"
    return "plaintext"


def _import_note(dsl, version, arch, has_ptx: bool, n_ir: int) -> str:
    made = ["SASS"] + (["PTX"] if has_ptx else []) + (["IR"] if n_ir else [])
    what = made[0] if len(made) == 1 else ", ".join(made[:-1]) + " and " + made[-1]
    verb = "is" if len(made) == 1 else "are"
    if dsl in PYTHON_DSLS:
        label = DSL_LABELS[dsl]
        return (f"imported {label} {version} binary ({arch}): the {what} {verb} exactly what "
                f"{label} built; nothing was compiled here, and the Python is read-only")
    ver = "" if version in (None, "", "unknown") else f", producer version {version}"
    return (f"imported binary, pushed by hand ({arch}{ver}): the {what} {verb} exactly what "
            f"its toolchain built; nothing was compiled here, and its sources are read-only")


def our_build_note(dsl, ptxas: Optional[str], arch: str, *, same_code: bool) -> str:
    """The first note of an import that a public serve runs as our build of its PTX (serve/import_ops.py), in
    place of :func:`_import_note`'s "nothing was compiled here"."""
    ours = "our ptxas %s build" % ptxas if ptxas else "our ptxas build"
    if dsl not in PYTHON_DSLS:
        return (f"imported binary, pushed by hand ({arch}): the SASS is {ours} of its PTX, which runs here "
                f"{'with the same code as' if same_code else 'in place of'} the cubin its toolchain built; its sources "
                f"are read-only")
    label = DSL_LABELS[dsl]
    if same_code:
        return (f"imported {label} binary ({arch}): the SASS is exactly what {label} built, and runs here as "
                f"{ours} of its PTX, whose code is the same; the sources are read-only")
    return (f"imported {label} binary ({arch}): the SASS is {ours} of its PTX, which runs here in place of the "
            f"cubin {label} built; the sources are read-only")


class ImportBuildError(Exception):
    """A refusal in words: ``code`` is stable, ``message`` names the fix."""

    def __init__(self, code: str, message: str, stage: str = "import"):
        super().__init__(message)
        self.code = code
        self.message = message
        self.stage = stage


def display_paths(manifest: dict) -> Tuple[Dict[str, str], Dict[str, str],
                                           List[str]]:
    """``(user {origin: display}, library {origin: display}, notes)``."""
    notes: List[str] = []
    users = [s["origin"] for s in manifest.get("sources") or []]
    absolute = [o for o in users if o.startswith("/")]
    user_map: Dict[str, str] = {}
    if absolute:
        dirs = [posixpath.dirname(o) for o in absolute]
        root = posixpath.commonpath(dirs) if len(dirs) > 1 else dirs[0]
        for o in absolute:
            user_map[o] = posixpath.relpath(o, root)
    # a relative origin, as a build that keeps its paths relative writes them, shows as it is spelled
    for o in users:
        if not o.startswith("/"):
            if o in user_map.values():
                raise ImportBuildError("display_collision", f"the line table names the relative path {o!r} and "
                                       "an absolute path that would show under the same name")
            user_map[o] = o
    lib_map: Dict[str, str] = {}
    taken = set(user_map.values())
    for s in manifest.get("library") or []:
        d = s["display"]
        # a library display equal to a user display moves under site-packages/ (unique paths)
        while d in taken:
            d = "site-packages/" + d
        if d != s["display"]:
            notes.append("library file %s is shown as %s: its display path "
                         "is also a user file's" % (s["display"], d))
        taken.add(d)
        lib_map[s["origin"]] = d
    return user_map, lib_map, notes


class _Display:
    """origin -> display path, for the disassembly, the PTX and every IR."""

    def __init__(self, user_map: Dict[str, str], lib_map: Dict[str, str]):
        self.exact = dict(user_map)
        self.exact.update(lib_map)
        self.norm = {posixpath.normpath(k): v for k, v in self.exact.items()}
        self.user = frozenset(user_map.values())
        self.library = frozenset(lib_map.values())

    def __call__(self, path: str) -> Optional[str]:
        hit = self.exact.get(path)
        if hit is None and path:
            hit = self.norm.get(posixpath.normpath(path))
        return hit

    def key(self, path: str) -> str:
        """``parse_disasm``'s file_key: unshipped paths keep their spelling, never a basename."""
        hit = self(path)
        return hit if hit is not None else path


def elf_sections(cubin: bytes) -> Dict[str, bytes]:
    from ._capture import bundle_module
    return bundle_module().elf_sections(cubin)


def _symbols(sections: Dict[str, bytes]) -> List[str]:
    return import_loc._symbols(sections)


def register_counts(sections: Dict[str, bytes]) -> Dict[str, int]:
    """``{function: registers}`` from ``.nv.info`` EIATTR_REGCOUNT (cuobjdump's REG)."""
    info = sections.get(".nv.info") or b""
    syms = _symbols(sections)
    out: Dict[str, int] = {}
    i = 0
    while i + 4 <= len(info):
        fmt, attr = info[i], info[i + 1]
        if fmt == 4:
            size = struct.unpack_from("<H", info, i + 2)[0]
            if attr == 0x2F and size >= 8 and i + 12 <= len(info):
                si, n = struct.unpack_from("<II", info, i + 4)
                if si < len(syms) and syms[si]:
                    out[syms[si]] = n
            i += 4 + size
        elif fmt in (1, 2, 3):
            i += 4
        else:
            break
    return out


def embedded_ptx(sections: Dict[str, bytes]) -> Optional[str]:
    """``.nv_debug_ptx_txt`` as text, one line per NUL-separated record (``-gp``'s numbering)."""
    raw = sections.get(".nv_debug_ptx_txt")
    if not raw:
        return None
    text = raw.decode("utf-8", "replace")
    if text.endswith("\0"):
        text = text[:-1]
    return text.replace("\0", "\n")


def bundle_ptx(bundle, sections: Optional[Dict[str, bytes]] = None
               ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """The PTX an import shows: ``(text, from, note)``, from ``bundle`` or ``cubin`` (the copy
    ptxas embeds), with a note when it is the embedded copy against the bundle's or there is
    none."""
    if sections is None:
        sections = elf_sections(bundle.cubin)
    m = bundle.manifest
    emb = embedded_ptx(sections)
    if "ptx" in m:
        # cuTile's PTX file is the NUL-separated embedded section verbatim
        bp = bundle.text(m["ptx"]["path"]).rstrip("\0").replace("\0", "\n")
        if emb is None or ptx_lines_align(bp, emb):
            return bp, "bundle", None
        if emb is not None:
            return emb, "cubin", ("the bundle's PTX does not line up with the cubin's "
                                  "embedded PTX, so the view shows the embedded copy "
                                  "(the one nvdisasm -gp numbers)")
    if emb is not None:
        return emb, "cubin", None
    return None, None, ("no PTX: the bundle ships none and the cubin has no "
                        ".nv_debug_ptx_txt section")


def embedded_tileir(sections: Dict[str, bytes]) -> Optional[str]:
    """The Tile IR text of the one ``.nv.tileir.debug_txt.<hash>`` section, else None."""
    names = [n for n in sections if n.startswith(".nv.tileir.debug_txt")]
    if len(names) != 1:
        return None
    return sections[names[0]].decode("utf-8", "replace").rstrip("\0")


def _norm_ptx_line(s: str) -> str:
    return " ".join(s.split("//", 1)[0].split())


def ptx_lines_align(bundle_ptx: str, embedded: str) -> bool:
    """Whether the bundle's PTX holds the embedded copy line for line, so ``-gp`` numbers index either.
    ptxas's copy keeps each line's code and leaves each directive and comment line empty, dropping the
    empty lines at its end, so where the copy has code the bundle has the same code, and on any other
    line a directive, a comment or nothing, never code. ``cuda-edit compose`` reads nvcc's PTX by the
    same rule (cudaparsers/src/compose.rs, ``ptx_records``)."""
    a = embedded.split("\n")
    b = (bundle_ptx[:-1] if bundle_ptx.endswith("\n") else bundle_ptx).split("\n")
    for i in range(max(len(a), len(b))):
        want = _norm_ptx_line(a[i]) if i < len(a) else ""
        got = _norm_ptx_line(b[i]) if i < len(b) else ""
        if got != want and (want or not got.startswith(".") or ";" in got):
            return False
    return True


def _gp_lines(cubin: str) -> Tuple[Dict[str, Dict[int, int]], Optional[str]]:
    """``{function: {sass addr: ptx line}}`` from ``nvdisasm -gp``, leaving out line 0, which in
    DWARF is no line (a composed kernel's rows from where its PTX has none)."""
    try:
        text = nvtools.nvdisasm_raw(cubin, ("-gp",))
    except nvtools.DisasmError as e:
        return {}, "nvdisasm -gp failed: %s" % e.stderr.strip()[:200]
    try:
        rows = nvtools.parse_disasm(text, file_key=lambda p: p)
    except nvtools.DisasmParseError as e:
        return {}, "nvdisasm -gp output did not parse: %s" % e
    table: Dict[str, Dict[int, int]] = {}
    for r in rows:
        if r.line and r.file == ".nv_debug_ptx_txt":
            table.setdefault(r.func, {})[r.addr] = r.line
    return table, None


#: a row's last hex immediate: USETMAXREG's register count
_IMM_RE = re.compile(r"0x([0-9a-fA-F]+)\s*;?\s*$")


#: the other PTX functions all kernels list (_ptx_rows) hold at most this many times the PTX's rows (its instructions
#: and labels) in all
COMPONENT_ROWS_SHARE = 4


def _ptx_rows(fn: str, rows: List[dict], pbf: Dict[str, list], order: Dict[str, int], func_at: Dict[int, str],
              ptx_loc: Optional[dict], spare: List[int]) -> List[dict]:
    """The PTX the pane lists for function ``fn``: its own, and every other PTX function its SASS
    rows' PTX lines fall in (``func_at``, each PTX instruction line's function: a composed kernel's
    rows come from its components' functions), in the PTX's order and each under its name. A row
    with no ``.loc`` takes its source line from the PTX line map (``ptx_loc``), which an import
    without ``.loc`` lines builds from the SASS rows. The other functions take their rows from
    ``spare``, ``[rows left]``, shared by every kernel of the build: a hostile cubin points many kernels' rows into one
    big PTX function, which copied into each would hold kernels times its size. ``order`` is each
    function's place in ``pbf``, so a kernel reads only the functions it reaches, not every one."""
    from .pipeline_rows import _ptx_insns_json
    reached = {func_at.get(r.get("ptx_line")) for r in rows} | {fn}
    listed = []
    for f in sorted((f for f in reached if f in order), key=order.__getitem__):
        if f == fn:
            listed.append(f)
        elif len(pbf[f]) <= spare[0]:
            spare[0] -= len(pbf[f])
            listed.append(f)
    line_src = (ptx_loc or {}).get("line_src") or []
    out: List[dict] = []
    for f in listed:
        if len(listed) > 1:
            out.append({"label": f})
        for i, d in zip(pbf[f], _ptx_insns_json(pbf[f], {})):
            src = line_src[i.text_line - 1] if d.get("line") is None and i.text_line and \
                i.text_line <= len(line_src) else None
            if src:
                d["file"], d["line"] = src[0], src[1]
            out.append(d)
    return out


def build(bundle, cubin_path: str, *, name: str) -> Tuple[dict, Dict[str, str]]:
    """(artifact, {sidecar path: text}) from a validated bundle and its disk cubin; ImportBuildError
    on refusal."""
    from .pipeline import (_attribution_stats, _disassemble_pair,
                           _flow_cached, _insns_json, _latency_cached,
                           _latency_calibration, _resolve_inline_project)
    m = bundle.manifest
    prod = m["producer"]
    dsl = prod["dsl"]
    arch = m["arch"]
    notes: List[str] = []
    user_map, lib_map, dnotes = display_paths(m)
    notes += dnotes
    disp = _Display(user_map, lib_map)
    sections = elf_sections(bundle.cubin)

    try:
        obf, sbf, plr_tables, plr_errors, _pm = _disassemble_pair(
            cubin_path, cubin_path, file_key=disp.key)
    except nvtools.DisasmError as e:
        raise ImportBuildError(
            "disasm_failed",
            "this serve's nvdisasm cannot read the imported %s (%s): the cubin is for %s, so "
            "unless nvdisasm names another cause, check that the serve's CUDA toolkit supports "
            "that arch" % (imported_what(dsl), str(e)[:300], arch), stage="disasm")
    except nvtools.DisasmParseError as e:
        raise ImportBuildError("disasm_failed",
                               "nvdisasm's output did not parse: %s" % e,
                               stage="disasm")
    if not sbf:
        raise ImportBuildError("no_functions",
                               "the cubin disassembles to no functions",
                               stage="disasm")
    missing = [k["symbol"] for k in m["kernels"] if k["symbol"] not in sbf]
    if missing:
        raise ImportBuildError(
            "unknown_kernel",
            "bundle.json lists kernel symbol(s) %s that the cubin does not "
            "define; the cubin has %s" % (missing, sorted(sbf)[:8]),
            stage="validate")

    # project-first: a row inlined from a library helper sits on the calling user line
    user_set = set(disp.user)
    n_res = (_resolve_inline_project(sbf, [user_set], set())
             + _resolve_inline_project(obf, [user_set], set()))
    if n_res:
        notes.append("inline lineinfo: %d SASS row(s) sit on the user line "
                     "that called inlined library code (deep_file/deep_line "
                     "keep the library frame)" % n_res)

    gp, gp_why = _gp_lines(cubin_path)
    if gp_why:
        notes.append(gp_why)
    tile_table, tile_why = import_loc.tileir_line_table(sections)

    ptx_src, ptx_from, ptx_note = bundle_ptx(bundle, sections)
    if ptx_note:
        notes.append(ptx_note)
    pbf = nvtools.by_function(
        nvtools.parse_ptx(ptx_src, include_labels=True, file_key=disp.key)
        if ptx_src else [])

    stage_texts: List[Tuple[dict, str]] = []
    for i, s in enumerate(m.get("ir") or []):
        stage_texts.append((dict(s, n=i), bundle.text(s["path"])))
    tile_stage = None
    tile_text = embedded_tileir(sections)
    if tile_table:
        for s, text in stage_texts:
            if s["dialect"] == "tileir" and tile_text is not None and \
                    text.rstrip("\n") == tile_text.rstrip("\n"):
                tile_stage = s["stage"]
                break
        if tile_stage is None and tile_text is not None:
            have = {s["stage"] for s, _ in stage_texts}
            tile_stage = "tileir" if "tileir" not in have else "tileir_cubin"
            stage_texts.append(({"stage": tile_stage, "dialect": "tileir",
                                 "n": len(stage_texts), "from": "cubin"},
                                tile_text))
            notes.append("Tile IR stage %r comes from the cubin's "
                         ".nv.tileir.debug_txt section" % tile_stage)
    elif tile_why and dsl == "cutile":
        notes.append("row.ir.tileir is absent: %s" % tile_why)

    code_key = sassflow._nondebug_sha(cubin_path)
    calibration = None
    funcs: Dict[str, dict] = {}
    counts: collections.Counter = collections.Counter()
    deep_counts: collections.Counter = collections.Counter()
    # each function's own source, the file of its first placed row: the source pane opens on it
    own_file: Dict[str, str] = {}
    ptx_pairs: List[Tuple[int, tuple]] = []
    tile_pairs: List[Tuple[int, tuple]] = []
    known = disp.user | disp.library
    for fn in dict.fromkeys(list(obf) + list(sbf)):
        split_ins = sbf.get(fn, [])
        flow, flow_notes = _flow_cached(code_key, fn, split_ins,
                                        plr_tables.get(fn),
                                        plr_errors.get(fn, plr_errors.get("*")))
        notes += flow_notes
        rows = _insns_json(split_ins)
        g = gp.get(fn, {})
        tt = tile_table.get(fn, [])
        for r in rows:
            if "label" in r:
                continue
            if r.get("line") == 0:
                r["file"] = r["line"] = None     # DWARF line 0 is no line: a pad or generated row
            if r.get("file") is not None and r.get("line") is not None:
                counts[r["file"]] += 1
                own_file.setdefault(fn, r["file"])
            # a library file's count includes rows project-first moved onto its callers
            if r.get("deep_file") is not None and r.get("deep_file") != r.get("file"):
                deep_counts[r["deep_file"]] += 1
            frame = ((r["file"], r["line"], 0)
                     if r.get("file") in known and r.get("line") else None)
            pl = g.get(r["addr"])
            if pl is not None:
                r["ptx_line"] = pl
                if frame is not None:
                    ptx_pairs.append((pl, frame))
            tl = import_loc.tileir_line_at(tt, r["addr"]) if tt else None
            if tl is not None and tile_stage is not None:
                r["ir"] = {tile_stage: tl}
                if frame is not None:
                    tile_pairs.append((tl, frame))
        if flow is not None and calibration is None:
            calibration = _latency_calibration(arch)
        lat, lat_notes = _latency_cached(code_key, fn, rows, flow, None, [],
                                         arch, calibration)
        notes += ["latency[%s]: %s" % (fn, n) for n in lat_notes]
        funcs[fn] = {
            "orig_insns": _insns_json(obf.get(fn, [])),
            "split_insns": rows,
            "register_map": regmap.build_line_register_map(split_ins),
            "flow": flow,
            "latency": lat,
            "attribution": _attribution_stats(rows, user_set, frozenset(),
                                              by_path=True),
        }

    ir_stages: List[dict] = []
    sidecars: Dict[str, str] = {}
    for s, text in stage_texts:
        n_lines = text.count("\n") + (0 if text.endswith("\n") else 1)
        res = import_loc.resolve(text, s["dialect"], disp, disp.user)
        if (res is None or not res["lines_with_loc"]) and \
                s["stage"] == tile_stage:
            res = import_loc.from_sass_rows(n_lines, tile_pairs, disp.user)
        rel = posixpath.join(IR_DIR, "%d.%s" % (s["n"], s["stage"]))
        sidecars[rel] = text
        entry = {"stage": s["stage"], "dialect": s["dialect"],
                 "lines": n_lines, "sidecar": rel,
                 "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        if s.get("from"):
            entry["from"] = s["from"]
        if res is not None:
            entry.update(line_src=res["line_src"][:n_lines],
                         chains=res["chains"], loc_index=res["loc_index"],
                         loc_source=res["loc_source"])
            if res["unresolved"]:
                notes.append("IR stage %s: %d line(s) name a location this "
                             "resolver could not read" % (s["stage"],
                                                          res["unresolved"]))
        else:
            entry.update(line_src=[None] * n_lines, chains={}, loc_index={},
                         loc_source="none")
        if not entry["loc_index"]:
            notes.append("IR stage %s has no location that names a shipped "
                         "file" % s["stage"])
        ir_stages.append(entry)

    ptx_loc = None
    if ptx_src:
        n_ptx = ptx_src.count("\n") + (0 if ptx_src.endswith("\n") else 1)
        res = import_loc.resolve_ptx(ptx_src, disp, disp.user)
        if not res["lines_with_loc"]:
            res = import_loc.from_sass_rows(n_ptx, ptx_pairs, disp.user)
        ptx_loc = {"line_src": res["line_src"][:n_ptx], "chains": res["chains"],
                   "loc_index": res["loc_index"],
                   "loc_source": res["loc_source"], "from": ptx_from}

    func_at = {i.text_line: f for f, ins in pbf.items() for i in ins if i.label is None}
    spare = [COMPONENT_ROWS_SHARE * sum(len(ins) for ins in pbf.values())]
    order = {f: k for k, f in enumerate(pbf)}
    for fn, F in funcs.items():
        F["ptx_insns"] = _ptx_rows(fn, F["split_insns"], pbf, order, func_at, ptx_loc, spare)

    by_origin = {s["origin"]: s for s in m.get("sources") or []}
    own = set(own_file.values())
    order = sorted(by_origin, key=lambda o: (user_map[o] not in own,
                                             -counts.get(user_map[o], 0),
                                             list(by_origin).index(o)))
    # one file per display path: a line table can spell one file several ways (a/../b/x.h, b/x.h)
    first: Dict[str, str] = {}
    for o in order:
        first.setdefault(user_map[o], o)
    order = list(first.values())
    from .pipeline_rows import mark_unplaceable
    # a C, C++ or CUDA source's #line places no row by line, as in a build (mark_unplaceable)
    files = mark_unplaceable([{"path": user_map[o], "orig_source": bundle.text(by_origin[o]["path"]),
                               "read_only": True, "lang": _source_lang(dsl, user_map[o])} for o in order])
    library_files, library_index = [], []
    for s in m.get("library") or []:
        d = lib_map[s["origin"]]
        n_rows = counts.get(d, 0) + deep_counts.get(d, 0)
        library_files.append({"path": d, "source": bundle.text(s["path"]),
                              "insn_count": n_rows,
                              "read_only": True, "lang": _source_lang(dsl, d)})
        library_index.append({"path": d, "insn_count": n_rows,
                              "embedded": True})
    unknown = sorted(f for f in counts if f not in disp.user
                     and f not in disp.library)
    if unknown:
        notes.append("SASS rows name file(s) the bundle does not ship: %s"
                     % unknown[:8])

    from .import_verify import Unverified, build_note
    try:
        note = build_note(bundle.cubin)       # what the Compiler tab shows for an import
    except Unverified as e:
        note = {"why": e.why}
    regs = register_counts(sections)
    kernels = []
    for k in m["kernels"]:
        kk = {key: k[key] for key in ("symbol", "name", "block", "cluster",
                                      "smem_static", "smem_dynamic", "params")
              if key in k}
        if k["symbol"] in regs:
            kk["registers"] = regs[k["symbol"]]
        # setmaxnreg moves a warp's registers away from the launch count: the range its rows ask for
        asks = [int(m.group(1), 16) for r in (funcs.get(k["symbol"]) or {}).get("split_insns", ())
                if "USETMAXREG" in str(r.get("sass", "")) for m in [_IMM_RE.search(r["sass"])] if m]
        if asks:
            kk["setmaxnreg"] = [min(asks), max(asks)]
        kernels.append(kk)
    imp = {
        "subject": m["subject"],
        "dsl": dsl,
        "dsl_label": DSL_LABELS.get(dsl, dsl),
        "dsl_version": prod["version"],
        "producer": {key: prod[key] for key in ("capture", "host",
                                                "captured_at", "options")
                     if key in prod},
        "captured_at": prod.get("captured_at"),
        "host": prod.get("host"),
        "bundle_sha": bundle.digest,
        "cubin_sha256": m["cubin"]["sha256"],
        "source_paths": {user_map[o]: o for o in order},
        "library_paths": {lib_map[s["origin"]]: s["origin"]
                          for s in m.get("library") or []},
        "kernels": kernels,
        "registers": regs,
        "build_note": note,
        "ptx_from": ptx_from,
        **({"tileir_stage": tile_stage} if tile_stage else {}),
    }
    notes.insert(0, _import_note(dsl, prod["version"], arch, bool(ptx_src), len(ir_stages)))
    art = {
        "schema": "lineinfo-split/artifact@1",
        "origin": ORIGIN,
        "import": imp,
        "kernel": m["subject"],
        "arch": arch,
        "lineinfo_mode": "project-first",
        "compiled": True,
        "orig_source": files[0]["orig_source"] if files else "",
        "files": files,
        "ptx_source": ptx_src,
        "notes": notes,
        "functions": funcs,
        "library_files": library_files,
        "library_files_index": library_index,
        "ir_stages": ir_stages,
        **({"ptx_loc": ptx_loc} if ptx_loc is not None else {}),
    }
    return art, sidecars


def restamp_rows(art: dict, cubin_path: str) -> dict:
    """Re-derive PTX/IR positions after a SASS edit; drop absent tables and report counts."""
    gp, gp_why = _gp_lines(cubin_path)
    with open(cubin_path, "rb") as fh:
        secs = elf_sections(fh.read())
    tile_stage = (art.get("import") or {}).get("tileir_stage")
    tt, tt_why = (import_loc.tileir_line_table(secs) if tile_stage
                  else ({}, None))
    n_ptx = n_ir = 0
    for fn, fdata in (art.get("functions") or {}).items():
        g, t = gp.get(fn, {}), tt.get(fn, [])
        for r in fdata.get("split_insns") or []:
            if "label" in r:
                continue
            r.pop("ptx_line", None)
            r.pop("ir", None)
            if r.get("addr") in g:
                r["ptx_line"] = g[r["addr"]]
                n_ptx += 1
            tl = (import_loc.tileir_line_at(t, r["addr"])
                  if tile_stage and t and isinstance(r.get("addr"), int)
                  else None)
            if tl is not None:
                r["ir"] = {tile_stage: tl}
                n_ir += 1
    out = {"ptx_line_rows": n_ptx, "ir_rows": n_ir}
    if gp_why:
        out["ptx_line_why"] = gp_why
    if tt_why:
        out["ir_why"] = tt_why
    return out


def is_import(art) -> bool:
    """True for an artifact this module built."""
    return isinstance(art, dict) and art.get("origin") == ORIGIN


def display_key_for(art: dict):
    """Reconstruct exact display-path joins for disassembly of a patched import."""
    imp = art.get("import") or {}
    user = {o: d for d, o in (imp.get("source_paths") or {}).items()}
    lib = {o: d for d, o in (imp.get("library_paths") or {}).items()}
    return _Display(user, lib).key


_SUBJECT_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def artifact_name(subject: str) -> str:
    """``imp__<subject>`` with every character outside ``[A-Za-z0-9_-]`` as ``_``."""
    return "imp__" + _SUBJECT_SAFE.sub("_", subject)
