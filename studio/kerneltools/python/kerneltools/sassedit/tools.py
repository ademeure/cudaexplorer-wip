"""Checkouts and tools (rsi_core.paths), the solver loaders, and the material SM of the words read."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from kerneltools.sassedit import session as _session

_S = _session.current


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


def _rsi_paths():
    """rsi_core.paths, imported on first use: an image without rsi_core still imports this module."""
    try:
        from rsi_core import paths
    except ImportError as exc:
        raise SystemExit(
            f"cannot resolve the sass-isa checkout or cuda-edit: rsi_core is not "
            f"importable ({exc}); install core/ (scripts/mkvenv.sh)") from None
    return paths


def locate_nv_root(require_freeform: bool = False) -> Path:
    """The sass-isa root: $SASS_ISA_ROOT (then $NVSP_DIR, $KBOX_SASS_ASSEMBLER_DIR), else the monorepo
    walk-up. A root proves itself by tools/roundtrip.py and schema.json (plus tools/sass_assemble.py when
    ``require_freeform``); an override that does not is refused, never skipped."""
    paths = _rsi_paths()
    need = ("tools/sass_assemble.py",) if require_freeform else ()
    try:
        return Path(paths.unit_root("sass-isa", require=need))
    except paths.Unresolved as exc:
        want = "roundtrip.py + sass_assemble.py" if require_freeform else "roundtrip.py"
        raise SystemExit(f"could not find sass-isa root with tools/{want}: {exc}") from None


def locate_schema(root: Path) -> Path:
    env = _env_path("SASS_ISA_SCHEMA")
    if env:
        return env
    schema = root / "schema.json"
    if schema.exists():
        return schema
    raise SystemExit(f"could not find schema.json under {root}; set SASS_ISA_SCHEMA")


def _active_schema(root: Path) -> Path:
    """The material's arch schema once its SM is known; a missing one refuses rather than mis-route bytes
    with the root default. SASS_ISA_SCHEMA wins. Toolchain fingerprints stay on locate_schema."""
    from rsi_core.distribution import advanced_refusal
    sm = _session.material_sm()
    if why := advanced_refusal(sm):
        raise SystemExit(why)
    if _env_path("SASS_ISA_SCHEMA") or sm is None:
        return locate_schema(root)
    cand = installed_schema(root, sm)
    if cand is not None:
        return cand
    raise SystemExit(
        f"cubin material targets SM{sm} but no schemas/sm_{sm}a/"
        f"schema.json (or sm_{sm}) is installed; "
        "install that arch or set SASS_ISA_SCHEMA explicitly"
    )


def installed_schema(root: Path, sm: int) -> Path | None:
    """The schema sass-isa installs under ``root`` for SM ``sm``, ``sm_<sm>a`` before ``sm_<sm>``; None when
    neither is."""
    for name in (f"sm_{sm}a", f"sm_{sm}"):
        cand = root / "schemas" / name / "schema.json"
        if cand.exists():
            return cand
    return None


def decode_schema(sm: int | None) -> Path:
    """The schema file a decode at SM ``sm`` reads: _active_schema under that material, so SASS_ISA_SCHEMA wins.
    SystemExit as the decode's own: no sass-isa root, or no schema installed for the SM."""
    with _session.material(sm):
        return _active_schema(locate_nv_root(require_freeform=False))


def schema_missing(sm: int | None) -> bool:
    """Whether a decode at SM ``sm`` exits because sass-isa installs no schema for it (_active_schema's
    refusal) and for no other reason: False under SASS_ISA_SCHEMA, for no SM, and when no sass-isa root is
    found, whose exit says nothing of the SM."""
    if sm is None or _env_path("SASS_ISA_SCHEMA"):
        return False
    try:
        root = locate_nv_root(require_freeform=False)
    except SystemExit:
        return False
    return installed_schema(root, sm) is None


def _schema_identity() -> str:
    """The schema file this call's decode and assemble use. Memo keys carry it: two schemas for one SM
    disagree, and a hit must never hand one schema's result to the other."""
    return str(_active_schema(locate_nv_root(require_freeform=False)))


def locate_cuda_edit() -> Path:
    """The cuda-edit binary: $CUDA_EDIT (must be a file), else the nearest
    cudaparsers/target/{release,debug}/cuda-edit."""
    paths = _rsi_paths()
    try:
        return Path(paths.cuda_edit())
    except paths.Unresolved as exc:
        raise SystemExit(
            f"could not find cuda-edit: {exc}; build it in the monorepo "
            "(`make cuda-edit` at the repo root, or `cargo build --release` in "
            "cudaparsers/)") from None


def locate_cuobjdump() -> Path:
    """``cuobjdump`` without assuming PATH holds CUDA (KernelScope runs with a narrow PATH), in
    ``rsi_core.toolkit.cuda_tool``'s order: $CUOBJDUMP, the compile toolkit's (``toolkit.ROOT``), $CUDA_BIN,
    PATH, $CUDA_HOME, $CUDA_PATH, then /usr/local/cuda. cuobjdump follows the compilers, because
    cuobjdump 13.4's ``-elf`` refuses a 13.5-built cubin."""
    from rsi_core import toolkit as _toolkit
    try:
        found = _toolkit.cuda_tool("cuobjdump", "CUOBJDUMP")
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if found is None:
        raise SystemExit("could not find cuobjdump; set $CUOBJDUMP or $CUDA_BIN/$CUDA_HOME, "
                         "or put cuobjdump on PATH")
    return Path(found)


# a worker's warm-up and its first op can miss at once; each would parse the whole schema
from rsi_core import forksafe as _forksafe
_NV_LOAD_LOCK = _forksafe.fresh(threading.Lock())
# realpath(schema.json) -> (its _file_ident, the parsed schema, a list that holds its decode router once
# built): one parse of each schema file a process, which every Session shares. A Session that keeps
# nothing runs a batch on its own, and re-parsing the schema for each batch cost ~1 s and ~135 MB, while
# schema_decode's order memo held each parse's dict; rebuilding the router cost 4 ms of each 22 ms SASS
# dump on a worker that does not reside (a GPU box). The schema is ISA data and holds nothing of a
# request's, and the router is built from it alone, so sharing them keeps nothing of one. Written under
# _NV_LOAD_LOCK; a changed file's new parse replaces its entry, router included.
_PARSED_SCHEMAS: dict = {}


class SchemaFileChanged(ValueError):
    """A schema file holds other bytes than this session first read, or is gone.
    The session's schema caches (loads, routers, decoded and assembled
    words, assemblers) are keyed by path, not by file identity, so nothing
    may use the file again in this process: restart it. The same
    bytes under a new identity (a hard link, a touch) are no change.
    A ValueError, so a verb run (api.run) reports it as a refusal."""


def _stat_fields(st) -> tuple:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _file_ident(path) -> tuple:
    real = os.path.realpath(path)
    return (real,) + _stat_fields(os.stat(real))


# _file_ident -> sha256 of the bytes the file held under it: noted by a parse, or hashed once a process
# for a schema first bound unparsed, so a moved identity can be told from moved bytes
_SHA_OF_IDENT: dict = {}


def _sha_of(ident: tuple | None) -> str | None:
    """sha256 of the bytes the file held under ``ident``, read now if this process never noted them, or
    None when the file no longer holds that identity."""
    if ident is None:
        return None
    sha = _SHA_OF_IDENT.get(ident)
    if sha is None:
        try:
            with open(ident[0], "rb") as f:     # the file read is the one its descriptor names
                opened = _stat_fields(os.fstat(f.fileno()))
                data = f.read()
                read = _stat_fields(os.fstat(f.fileno()))
        except OSError:
            return None
        if not opened == read == ident[1:]:
            return None
        sha = _SHA_OF_IDENT[ident] = hashlib.sha256(data).hexdigest()
    return sha


def _same_bytes(a: tuple, b: tuple) -> bool:
    """Whether the file held the same bytes under identities ``a`` and ``b``; hashes only when they differ."""
    if a == b:
        return True
    sha = _sha_of(a)
    return sha is not None and sha == _sha_of(b)


def schema_file_unchanged(path, ident: tuple | None = None) -> tuple:
    """Bind the session to what ``path`` names at first use (``ident``, else the file's now) and raise
    SchemaFileChanged once it holds other bytes. Keyed by the spelling, so a symlink notices its
    retarget. An identity that moved is hashed once: the same bytes (a hard link, a touch, a second
    link removed, a retarget to a copy) take the new identity."""
    key = os.path.abspath(str(path))
    idents = _S().schema_idents
    bound = idents.get(key)
    if bound is not None and ident in (None, bound):
        # The common call, once per row an edit decodes or assembles: the spelling still names the bound
        # file with its stat unchanged, so the bytes are the ones bound. One stat instead of the realpath
        # walk below, which took 21 s of a ktime direct build of a 7,600-row kernel. A symlink
        # retargeted to another file, a new or removed hard link (ctime), a touch or a replace all change
        # this stat and take the full check.
        try:
            if _stat_fields(os.stat(key)) == bound[1:]:
                return bound
        except OSError:
            pass
    try:
        now = _file_ident(key)
    except OSError:
        if key not in idents:
            raise  # never read: a missing file, as before
        now = None  # read, then deleted: changed
    if key not in idents and ident is None:
        # first use, unparsed (an assembler's path): the bytes bound are hashed once a process, so a
        # later move is told from new bytes; a file that moves while hashed is bound as it is after
        for _ in range(3):
            if _sha_of(now) is not None:
                break
            now = _file_ident(key)
        else:
            raise SchemaFileChanged(f"the schema at {key} kept changing while it was read; "
                                    "nothing was bound, so the next use reads it again")
    bound = idents.setdefault(key, ident or now)
    if bound == now and ident in (None, bound):
        return bound
    if now is None or not _same_bytes(bound, now) or (ident is not None and not _same_bytes(bound, ident)):
        raise SchemaFileChanged(
            f"the schema at {key} changed on disk after this process first "
            "read it; KernelBox's caches still hold the old schema, so it "
            "refuses rather than mix the two: restart the process")
    idents[key] = now
    return now


def _load_nv(require_freeform: bool = False, schema_path: Path | None = None):
    root = locate_nv_root(require_freeform=require_freeform)
    schema_file = schema_path or _active_schema(root)
    cache_key = (require_freeform, str(root), str(schema_file))
    cached = _S().nv_loads.get(cache_key)
    if cached is not None:
        schema_file_unchanged(schema_file)
        return _as_schema_arch(cached, schema_file)
    with _NV_LOAD_LOCK:
        cached = _S().nv_loads.get(cache_key)
        if cached is not None:
            schema_file_unchanged(schema_file)
            return _as_schema_arch(cached, schema_file)
        return _as_schema_arch(
            _load_nv_miss(root, require_freeform, schema_file, cache_key), schema_file)


def _schema_arch_dir(schema_file, schema: dict, fallback: str | None = "SM103a") -> str | None:
    """The corpus-dir arch ("SM120a") a schema names, by roundtrip's precedence (_meta.arch,
    _meta.SYNTH_ARCH, arch, path) and fallback; roundtrip cannot be imported before SYNTH_ARCH is set."""
    meta = schema.get("_meta") or {}
    for value in (meta.get("arch"), meta.get("SYNTH_ARCH"), schema.get("arch")):
        m = re.fullmatch(r"(?:sm_?)?([0-9]+a?)", str(value or "").strip(), re.I)
        if m:
            return "SM" + m.group(1).lower()
    m = re.search(r"(?:^|/)sm_([0-9]+a?)(?:/|$)", str(schema_file).replace("\\", "/").lower())
    # a load must not depend on whether SYNTH_ARCH happened to be set (the worker pool key skips it)
    return "SM" + m.group(1) if m else fallback


# require_schema_arch's default: the caller has not read the schema
_UNREAD = object()


def require_schema_arch(schema_file, schema=_UNREAD) -> None:
    """Under SYNTH_REQUIRE_ARCH=1, refuse a schema that names no arch, whatever SYNTH_ARCH says.
    ``schema`` is the parsed file; without it the file is read only when its path names no arch. A
    parsed value that is not an object raises as the load's own check does, not as a refusal."""
    from rsi_core import distribution
    if distribution.CUDA_ONLY_SMS:
        where = Path(schema_file).parent.name
        declared = _schema_arch_dir(schema_file, {} if schema is _UNREAD else schema, fallback=None)
        if why := distribution.advanced_refusal(where, declared):
            raise SystemExit(why)
    if os.environ.get("SYNTH_REQUIRE_ARCH") != "1":
        return
    if schema is _UNREAD:
        if _schema_arch_dir(schema_file, {}, fallback=None) is not None:
            return
        schema = json.loads(Path(schema_file).read_bytes())
    if _schema_arch_dir(schema_file, schema, fallback=None) is None:
        raise SystemExit(
            f"[kernelbox] {schema_file} names no architecture (no _meta.arch, "
            "no top-level arch, no schemas/<arch>/ path) and SYNTH_REQUIRE_ARCH=1: "
            "a gate path must not default it to sm_103a")


def _as_schema_arch(loaded, schema_file):
    """Run under the arch of the schema this load serves: synthlib and the oracle read the process arch
    at call time, and one worker edits several arches. Process-global and last-load-wins, so a caller
    that must not depend on another load passes its arch."""
    _root, schema, rt, _sd, synthlib, _sa = loaded
    token_of = getattr(rt, "arch_token_for_schema", None)
    names = getattr(rt, "arch_names", None)
    select = getattr(rt, "select_arch", None)
    if token_of is None or names is None or select is None:
        return loaded
    cdir = names(token_of(str(schema_file), schema))[1]
    lock = getattr(synthlib, "ARCH_LOCK", None)
    arch_is = getattr(synthlib, "arch_is", None)
    with lock if lock is not None else contextlib.nullcontext():
        # all the arch state under the lock, so another thread's switch is whole or not at all
        if not (arch_is(cdir) if arch_is is not None else getattr(synthlib, "ARCH", None) == cdir):
            select(cdir)
    return loaded


def _schema_signature(schema_file) -> tuple | None:
    """The file's identity or None; the inode catches a rename over it, the ctime an in-place rewrite
    that kept size and mtime."""
    try:
        return _file_ident(str(schema_file))
    except (OSError, ValueError):
        return None


def _cached_schema(schema_file, sig: tuple | None = None) -> dict | None:
    """The schema dict a live entry already parsed from this same unchanged file, any flavour or
    spelling, or None. A 21 MB schema costs ~1 s and ~135 MB per parse, so decode and assemble share it.
    ``sig`` binds the session with the identity the caller read, so a retarget in between refuses."""
    if sig is None:
        sig = _schema_signature(schema_file)
    if sig is None:
        return None
    stats = _S().schema_stats
    for loaded in list(_S().nv_loads.values()):
        try:
            if stats.get(id(loaded[1])) == sig:
                return loaded[1]
        except (IndexError, TypeError):
            continue
    return None


def _load_nv_miss(root: Path, require_freeform: bool, schema_file, cache_key):
    from kerneltools.sassedit import sched as _sched
    _sched.tools_on_path()
    try:
        seen = _file_ident(schema_file)
    except OSError:
        seen = None  # the read below says what is missing
    schema = _cached_schema(schema_file, seen) if seen is not None else None
    fresh = None  # the identity of a schema parsed here, or another Session's parse taken here
    if schema is None and seen is not None:
        shared = _PARSED_SCHEMAS.get(seen[0])
        if shared is not None and _same_bytes(shared[0], seen):
            schema, fresh = shared[1], seen
            if shared[0] != seen:  # the same bytes under a new identity: one tuple, so a
                _PARSED_SCHEMAS[seen[0]] = (seen,) + tuple(shared[1:])  # reader takes either whole
    if schema is not None:
        schema_file_unchanged(schema_file, seen)  # bound to the identity that matched
    else:
        for _ in range(3):  # the identity the bytes were read under: the descriptor's, which the path names
            ident = _file_ident(schema_file)
            with Path(schema_file).open("rb") as f:
                opened = _stat_fields(os.fstat(f.fileno()))
                sha = hashlib.sha256(f.read()).hexdigest()  # a moved identity is checked against it
                f.seek(0)
                schema = json.load(f)
                read = _stat_fields(os.fstat(f.fileno()))
            if opened == read == ident[1:] and _file_ident(schema_file) == ident:
                _SHA_OF_IDENT[ident] = sha
                break
        else:
            raise SchemaFileChanged(f"the schema at {schema_file} kept changing while it was read")
        schema_file_unchanged(schema_file, ident)
        fresh = ident
    # synthlib reads SYNTH_ARCH at import (default sm_103a): name the schema's arch first
    require_schema_arch(schema_file, schema)
    if not os.environ.get("SYNTH_ARCH"):
        os.environ["SYNTH_ARCH"] = _schema_arch_dir(schema_file, schema)
    import roundtrip as rt  # type: ignore
    import schema_decode as sd  # type: ignore
    import synthlib as synthlib  # type: ignore

    sass_assemble = None
    if require_freeform:
        import sass_assemble as sass_assemble_mod  # type: ignore
        sass_assemble = sass_assemble_mod
    # kbox decodes with the schema's own modifier order, passed per call; loading the Gen-2 seed into the
    # process-global table rendered F2F.F64.F32 as F2F.F32.F64 on sm_100a/sm_120a.
    if fresh is not None:  # registered once the imports stood
        _S().schema_paths[id(schema)] = str(schema_file)
        _S().schema_stats[id(schema)] = fresh  # _file_ident has _schema_signature's shape
        if _PARSED_SCHEMAS.get(fresh[0], (None, None))[1] is not schema:    # a new parse
            _PARSED_SCHEMAS[fresh[0]] = (fresh, schema, [])
    loaded = (root, schema, rt, sd, synthlib, sass_assemble)
    _S().nv_loads[cache_key] = loaded
    return loaded


def _decode_order(sd, schema: dict) -> tuple[dict, str]:
    """The schema's own modifier-order table and its digest, passed to every decode as ``order=``.
    schema_decode's process-global table is rewritten by every loader, so kbox never uses it; a sass-isa
    without the per-schema API refuses."""
    table_of = getattr(sd, "schema_modifier_order", None)
    digest_of = getattr(sd, "schema_modifier_order_digest", None)
    if table_of is None or digest_of is None:
        raise SystemExit(
            "[kernelbox] the resolved sass-isa schema_decode has no "
            "schema_modifier_order(): it can only decode with its process-global "
            "modifier-order table, which another loader may have replaced. "
            "Update that sass-isa checkout (or SASS_ISA_ROOT).")
    return table_of(schema), digest_of(schema)


def _legacy_order_text(sd, schema: dict, vk: str | None, word: int, text: str) -> str | None:
    """The word's decode when ``text`` spells its opcode in the pre-2026-10-01 seed order
    (``F2F.F32.F64`` for F64<-F32) and not the current one; else None. Re-assembling such a row from its
    text would flip the conversion and still pass the oracle, and the text cannot tell it from a
    deliberate swap, so callers refuse it."""
    seed_of = getattr(sd, "seed_modifier_order", None)
    if seed_of is None or not vk or vk not in schema.get("variants", {}):
        return None
    variant = schema["variants"][vk]
    try:
        old = sd.decode_ic(variant, word, order=seed_of())
        new = sd.decode_ic(variant, word, order=_decode_order(sd, schema)[0])
    except Exception:  # noqa: BLE001 - the caller's own decode reports it
        return None
    if _opcode_head(old) == _opcode_head(text) != _opcode_head(new):
        return new.strip().rstrip(";")
    return None


def _opcode_head(text: str) -> str:
    toks = str(text).strip().split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    return toks[0].rstrip(";") if toks else ""


def _legacy_order_refusal(where: str, text: str, decoded: str) -> ValueError:
    return ValueError(
        f"{where}: the row's text {text.strip()!r} spells its opcode and "
        f"modifiers ({_opcode_head(text)}) the way kbox rendered this instruction "
        f"word before the 2026-10-01 modifier-order fix; the word decodes as "
        f"{decoded!r}. The file predates the fix, and re-assembling "
        "that text would emit a different instruction: re-dump it (kbox sass "
        "dump / text-edit --dump-only). To change the instruction to that text "
        "on purpose, replace the row instead (kbox sass text, or a recipe "
        "replace op).")


def _decode_memo_id(schema_id: str, order_digest: str) -> str:
    return f"{schema_id}#mo={order_digest}"


# what fixes a missing or broken Rust decoder (the refusal and `kbox doctor`)
DECODER_FIX = ("Run `make check-tools` in the checkout to build and test the decoder. "
               "For an installed studio, repeat the setup in docs/local.md or docs/modal.md.")


def decoder_unavailable(sd, exc: BaseException) -> str | None:
    """Why a failed ``sd.decode_ic`` was the decoder binary's fault, or None when the word or schema
    failed. A dead binary once read as "update that schema" (T1 §6)."""
    from rsi_core import paths
    client = getattr(sd, "sass_client", None)
    try:
        binary = getattr(client, "SASS_BIN", None)   # rsi_core.paths.sass_bin's answer, read now
    except OSError as e:  # paths.Unresolved: the engine's environment names disagree
        return "the Rust SASS decoder is not resolvable (%s)" % e
    if isinstance(binary, str) and binary and not (
            os.path.isfile(binary) and os.access(binary, os.X_OK)):
        named = [n for n in paths.SASS_BIN_ENV if (os.environ.get(n) or "").strip()]
        return ("the Rust SASS decoder %s is not an executable file (%s)"
                % (binary, " and ".join("$" + n for n in named) if named
                   else "SASS_SERVE_BIN is unset, so the in-tree build path"))
    text = "%s: %s" % (type(exc).__name__, exc)
    # the client's words for a missing, old or foreign binary; a server that refused this word is not one
    if isinstance(exc, OSError) or any(m in text for m in _DECODER_GONE):
        return "the Rust SASS decoder is unusable (%s)" % text
    return None


_DECODER_GONE = ("sass serve binary not found", "does not speak proto-", "lacks the `")


def _router_for_schema(schema: dict, synthlib) -> object:
    key = id(schema)
    route = _S().routers.get(key)
    if route is None:
        seen = _S().schema_stats.get(key)
        entry = _PARSED_SCHEMAS.get(seen[0]) if seen is not None else None
        # the shared parse's router (_PARSED_SCHEMAS), else one for this Session's own dict alone
        slot = entry[2] if entry is not None and entry[1] is schema else []
        if not slot:
            slot.append(synthlib.build_router(schema))
            del slot[1:]                  # two Sessions that missed at once: the first one appended stays
        route = _S().routers[key] = slot[0]
    return route


def _assembler_for_schema(schema: dict, sass_assemble) -> object:
    # the source path when we loaded the dict: one realpath-keyed cache shared with cubin.assemble
    path = _S().schema_paths.get(id(schema))
    if path is not None:
        return _cubin.assembler_for_schema_path(path)
    key = id(schema)
    asm = _S().assemblers_by_schema_id.get(key)
    if asm is None:
        # a dict with no registered source path (out-of-tree callers)
        asm = sass_assemble.SassAssembler(schema)
        _S().assemblers_by_schema_id[key] = asm
    return asm


def _file_stat_cache_key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size


def _sm_from_cubin(path: Path) -> int | None:
    from rsi_core.edit_suspension import cuda_only_note
    try:
        with open(path, "rb") as f:
            hdr = f.read(0x34)
            if len(hdr) == 0x34 and hdr[:4] == b"\x7fELF" and (noted := cuda_only_note(hdr + f.read())):
                return noted        # its toolchain's record outranks a changed header
    except OSError:
        return None
    if len(hdr) < 0x34 or hdr[:4] != b"\x7fELF":
        return None
    return hdr[0x31] or None


def _set_active_sm(sm: int | None) -> None:
    # None clears, so SM-less material falls back to the root default; a ContextVar keeps it per thread
    _session.set_material_sm(sm)


def _read_instruction_words(path: Path) -> list[int]:
    data = path.read_bytes()
    if len(data) % 16:
        raise SystemExit(f"{path} size {len(data)} is not a multiple of 16")
    # a kernel bin sits next to its cubin: adopt its SM
    _set_active_sm(_sm_from_cubin(path.parent / "cubin.cubin"))
    return [int.from_bytes(data[i : i + 16], "little") for i in range(0, len(data), 16)]


def _instruction_bytes(words: list[int]) -> bytes:
    return b"".join((w & ((1 << 128) - 1)).to_bytes(16, "little") for w in words)


def _write_instruction_words(path: Path, words: list[int]) -> None:
    path.write_bytes(_instruction_bytes(words))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sm_text(sm: int | None) -> str:
    return f"sm_{sm}" if sm is not None else "sm_unknown"


def _sha256_file(path: Path) -> str:
    return _files._cached_file(path)[0][2]


# call-time imports at the bottom break the cycle
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
