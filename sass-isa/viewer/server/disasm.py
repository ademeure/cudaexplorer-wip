"""Disassembly through rsi_core.nvdisasm, the one door to nvdisasm (VIEWER plan P3).
The example library has verified instruction words. For general corpus indexes
kernels re-disassemble with `nvdisasm -c -hex` per function (`-fun`)
or per cubin behind a bounded single-flight LRU, control words read from `.text.<fn>` when the ELF
allows. /api/upload disassembles a dropped cubin, /api/disasm one word (the door's words(), shared
with cross-decode and the witness certifier); failures degrade to text."""
from __future__ import annotations

import contextlib
import io
import itertools
import os
import re
import struct
import sys
import threading
import time

import cubin_storage as CS
import rowcache_io as RC
from rsi_core import distribution, identity, nvdisasm as nvd
from rsi_core.nvinfo_notes import note_offsets
from rsi_core.sass_text import norm_sass
from viewer.server import config as VC
from viewer.server import corpus as C
from viewer.server.cache import LRU
from viewer.server.http import _instruction_hex, _json_object, _str_field

_RE_FUNC_SYM = re.compile(r"^([A-Za-z_$][A-Za-z0-9_$]*):\s*$")

_RE_LOCAL_LABEL = re.compile(r"^(\.L_[A-Za-z0-9_$]+):\s*$")

_RE_INSN_HI = re.compile(r"^\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*$")

_RE_INSN_LO_TEXT = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*$")

_RE_BACKTICK_LABEL = re.compile(r"`\(([.\w$]+)\)")

_RE_LABEL_NAME = re.compile(r"\.L_[A-Za-z0-9_$]+")

_DISASM_CACHE_MAX = 24

_DISASM_TIMEOUT = 30

# Must exceed _DISASM_TIMEOUT.
_DISASM_FLIGHT_TIMEOUT = _DISASM_TIMEOUT * 3 + 10

# A shared studio (app.cfg.shared, VIEWER_SHARED) starts no nvdisasm run and no Followed-by search,
# because they take the CPUs everyone's work needs. A route it keeps off answers off(<sentence>), and an
# answer it gives without its nvdisasm part carries the sentence as "off_note"; the page shows either
# as plain text (app/core.js offSentence).
NVDISASM_OFF = "nvdisasm is off on this shared studio, to keep its CPUs free for everyone's work."
READBACK_OFF = "Not read back through nvdisasm, which is off on this shared studio."
FOLLOWED_BY_OFF = ("Followed-by search is off on this shared studio, because it takes too much CPU "
                   "on a box many people share.")
UPLOAD_OFF = "Uploading a cubin is off on this shared studio, because reading one runs nvdisasm."
CONTROL_WORDS_OFF = "Control words need nvdisasm here, which is off on this shared studio."


def off(sentence: str) -> dict:
    """A shared studio's answer for a route it keeps off: no error, so HTTP 200."""
    return {"ok": False, "off": True, "error": sentence}


class _DisasmFlight:
    """One in-flight cubin disasm shared by every thread asking; the result
    lives on the flight, so a waiter reads it after an eviction."""
    __slots__ = ("done", "result")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: dict | None = None


class _Unkept:
    """A compute's answer for the callers waiting on it that is not to be kept (the input moved
    while it was computed)."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value



def _asked(app, what: str) -> str:
    """The `: <what>` tail of a log line, empty without access_log: the kernel a request names is
    what its user looked up."""
    return f": {what}" if app.cfg.access_log else ""

def _cached_single_flight(cache, inflight, lock, cap, key, compute,
                          expired=None, neg=None):
    """Bounded-LRU read-through with single flight; a timeout computes uncached, `expired`
    recomputes, `neg` is a (store, cap) for structural negatives. A compute that returns None
    has no answer: the callers get {} and nothing is kept. One that returns _Unkept(value)
    answers value and keeps nothing."""
    neg_store, neg_cap = neg if neg is not None else (None, 0)
    with lock:
        for store in ((cache,) if neg_store is None else (cache, neg_store)):
            hit = store.get(key)
            if hit is None:
                continue
            if expired is None or not expired(hit):
                store.move_to_end(key)
                return hit
            store.pop(key, None)
        flight = inflight.get(key)
        leader = flight is None
        if leader:
            flight = inflight[key] = _DisasmFlight()
    if not leader:
        if not flight.done.wait(timeout=_DISASM_FLIGHT_TIMEOUT):
            try:
                out = compute()
                return (out.value if isinstance(out, _Unkept) else out) or {}
            except Exception:  # pragma: no cover - compute fns are defensive
                return {}
        return flight.result if flight.result is not None else {}
    try:
        out = compute()
    except Exception:  # pragma: no cover - compute fns are defensive
        out = None
    answer = out.value if isinstance(out, _Unkept) else out
    try:
        with lock:
            if out is not None and not isinstance(out, _Unkept):
                dst, dst_cap = ((neg_store, neg_cap)
                                if neg_store is not None and not out
                                else (cache, cap))
                dst.put(key, out)
                if neg_store is not None:
                    (cache if dst is neg_store else neg_store).pop(key, None)
            if inflight.get(key) is flight:
                inflight.pop(key, None)
        flight.result = {} if answer is None else answer
    finally:
        flight.done.set()
    return flight.result


# Never hold the cache lock across nvdisasm.
_CUBIN_MAX_BYTES = CS.MAX_CUBIN_BYTES

# Roots: explicit override, stamped, member-relative, bounded sibling walk; adoption needs matching
# probe bytes.
_CUBIN_ROOT_TTL_S = 30.0


def _corpus_member_entries(app) -> list:
    members = getattr(app.corpus.index, "_members", None)
    if members:
        return [(ix.root, ix.meta or {}) for _, ix in members]
    root = getattr(app.corpus.index, "root", None)
    meta = app.corpus.index.meta or {}
    return [(root, meta)] if (root or meta) else []


def _corpus_probe_set(app, limit: int = 3) -> list:
    """Up to `limit` relative cubin paths with cubin_digests.json's sha256 (else existence is the
    proof)."""
    digests: dict = {}
    members = getattr(app.corpus.index, "_members", None)
    sources = [ix for _, ix in members] if members else [app.corpus.index]
    for ix in sources:
        d = getattr(ix, "cubin_digests", None)
        if d:
            digests.update(d)
    probes = []
    seen = set()
    for rec in getattr(app.corpus.index, "kernels", None) or []:
        if rec:
            rel = rec.get("cubin", "")
            if rel and not os.path.isabs(rel) and rel not in seen:
                seen.add(rel)
                probes.append((rel, digests.get(rel)))
                if len(probes) >= limit:
                    break
    return probes


_PROBE_DIGEST_MAX_BYTES = 64 << 20


def _logical_cubin_sha256(physical: str) -> str:
    import hashlib
    h = hashlib.sha256()
    key = RC.file_key(physical)
    with RC.open_logical_binary(
            physical, expected_key=key,
            max_output_bytes=CS.MAX_CUBIN_BYTES,
            label=f"cubin {physical}") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _cubin_root_candidate_proves(cand: str, probes: list) -> bool:
    for rel, expected in probes:
        raw = os.path.join(cand, rel)
        physical = next((p for p in (raw, raw + ".zst")
                         if os.path.isfile(p)), None)
        if physical is None:
            continue
        if not expected:
            return True
        try:
            if os.path.getsize(physical) > _PROBE_DIGEST_MAX_BYTES:
                return True
            if _logical_cubin_sha256(physical) == expected:
                return True
        except (OSError, RuntimeError, ValueError):
            continue
    return False


def _resolve_cubin_root(app) -> dict:
    """{'root', 'source', 'usable', 'detail'}, TTL-cached."""
    if app.cfg.public:
        return {"root": None, "source": "public", "usable": False,
                "detail": "The public search subset contains no cubin bytes"}
    stamped = (app.corpus.index.meta or {}).get("corpus") if app.corpus.index.ok else None
    env_root = app.cfg.corpus_root
    key = (env_root, stamped, getattr(app.corpus.index, "generation", 0))
    res = app.disasm.cubin_root.lookup(key)
    if res is None:
        res = app.disasm.cubin_root.put(key, _resolve_cubin_root_uncached(app, env_root, stamped))
    return res


def _resolve_cubin_root_uncached(app, env_root, stamped) -> dict:
    if env_root:
        ok = os.path.isdir(env_root)
        return {"root": env_root, "source": "env", "usable": ok,
                "detail": f"$VIEWER_CORPUS_ROOT={env_root}"
                          + ("" if ok else " (not a directory)")}
    probes = _corpus_probe_set(app)
    stamped_dir = bool(stamped) and os.path.isdir(stamped)
    if stamped_dir and (not probes
                        or _cubin_root_candidate_proves(stamped, probes)):
        # Stamped roots still need matching probe bytes.
        return {"root": stamped, "source": "stamped", "usable": True,
                "detail": stamped}
    if probes:
        seen = set()
        for member_root, meta in _corpus_member_entries(app):
            rel_stamp = meta.get("corpus_relative")
            if member_root and isinstance(rel_stamp, str) and rel_stamp:
                cand = os.path.normpath(os.path.join(member_root, rel_stamp))
                if cand not in seen:
                    seen.add(cand)
                    if _cubin_root_candidate_proves(cand, probes):
                        return {
                            "root": cand, "source": "member-relative",
                            "usable": True,
                            "detail": (f"{member_root} + corpus_relative="
                                       f"{rel_stamp}")}
        tails = []
        if stamped:
            parts = [p for p in stamped.split(os.sep) if p]
            for k in range(1, min(3, len(parts)) + 1):
                tails.append(os.path.join(*parts[-k:]))
        for member_root, _meta in _corpus_member_entries(app):
            if not member_root:
                continue
            parent_name = os.path.basename(
                os.path.dirname(os.path.abspath(member_root)))
            d = os.path.abspath(member_root)
            for _ in range(7):
                d = os.path.dirname(d)
                if len(d) <= 1:
                    break
                for cand in ([os.path.join(d, "cubins"),
                              os.path.join(d, parent_name + "-source",
                                           "cubins")]
                             + [os.path.join(d, t) for t in tails]):
                    if cand in seen:
                        continue
                    seen.add(cand)
                    if _cubin_root_candidate_proves(cand, probes):
                        return {"root": cand, "source": "sibling-walk",
                                "usable": True,
                                "detail": ("self-proving sibling of "
                                           f"{member_root}")}
    if stamped_dir:
        return {"root": stamped, "source": "stamped-unproven",
                "usable": True,
                "detail": (f"{stamped} exists but did not prove against "
                           "kernel records")}
    return {"root": None, "source": "unresolved", "usable": False,
            "detail": (f"stamped root {stamped} is absent and no candidate "
                       "proved itself" if stamped
                       else "no corpus root stamped")}


def _resolve_cubin(app, cubin_path: str) -> str | None:
    """One safe raw or .zst spelling, or None (dual spellings, aliases, non-regular files, traversal
    refused)."""
    if app.cfg.public or not cubin_path:
        return None
    root = _resolve_cubin_root(app)["root"]
    if root is None and not os.path.isabs(cubin_path):
        # Never a CWD search without containment.
        return None
    try:
        resolved = CS.resolve_cubin(cubin_path, root)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    return os.fspath(resolved) if resolved else None


@contextlib.contextmanager
def _materialized_cubin(path: str):
    with CS.materialized_cubin(
            path, max_output_bytes=_CUBIN_MAX_BYTES) as raw_path:
        yield raw_path


def _cubin_digest(path: str) -> "str | None":
    """The sha256 of the cubin file at path (rsi_core.identity: memoized by its full stat), or None
    when it cannot be read; a memo keyed by a cubin's path holds this too."""
    try:
        return identity.digest(path)
    except OSError:
        return None


def _nvdisasm_tag() -> "str | None":
    """The nvdisasm a disassembly runs (rsi_core.nvdisasm.identity: version and bytes), or None."""
    try:
        return nvd.identity().tag
    except (nvd.Unavailable, OSError):
        return None


def disasm_cubin(app, cubin_path: str) -> dict:
    """{func: {"ic", "labels"}} for a whole cubin, cached per path, the cubin's bytes and the
    nvdisasm that read them; {} means text."""
    try:
        resolved = _resolve_cubin(app, cubin_path)
    except (OSError, RuntimeError, ValueError):
        return {}
    if not resolved:
        return {}
    path = os.path.abspath(resolved)
    digest, tag = _cubin_digest(path), _nvdisasm_tag()
    if digest is None or tag is None:
        return _disasm_cubin_uncached(app, path) or {}
    return _cached_single_flight(
        app.disasm.cache, app.disasm.inflight, app.disasm.lock, _DISASM_CACHE_MAX,
        (path, digest, tag), lambda: _same_cubin(path, digest, _disasm_cubin_uncached(app, path)))


def _same_cubin(path, digest, out):
    """out, or _Unkept(out) when the cubin's bytes moved while nvdisasm read it, so the answer
    serves its request but is not kept under the digest taken before the run."""
    return out if out is None or _cubin_digest(path) == digest else _Unkept(out)


def _disasm_cubin_uncached(app, key: str) -> "dict | None":
    """Uncached; never raises. None when nvdisasm gave no answer (a failure, which nothing keeps);
    an oversize cubin or a runaway listing is {} (text), which follows from the bytes."""
    try:
        with _materialized_cubin(key) as tool_path:
            try:
                size = os.path.getsize(tool_path)
            except OSError:
                size = None
            if size is not None and size > app.cfg.whole_disasm_max_bytes:
                print(f"disasm skip: oversize input {size / 1e6:.1f} MB > "
                      f"{app.cfg.whole_disasm_max_bytes >> 20} MiB "
                      f"(VIEWER_WHOLE_DISASM_MAX_BYTES){_asked(app, key)}",
                      file=sys.stderr)
                return {}
            text = nvd.disasm(tool_path, "-c", "-hex", timeout=_DISASM_TIMEOUT,
                              out_cap=app.cfg.disasm_max_output_bytes) or ""
            notes = _elf_function_tables(app, tool_path, key)["notes"]
    except Exception as exc:
        if getattr(exc, "tag", None) != "output-cap":
            return None
        print(f"disasm skip: RUNAWAY output "
              f"(VIEWER_DISASM_MAX_OUTPUT_BYTES){_asked(app, key)}: {exc}",
              file=sys.stderr)
        text, notes = "", {}
    funcs: dict = {}
    for fn, d in _parse_disasm_full(text, notes)[0].items():
        # Full 128-bit hex only, so the client never mis-decodes a lo-only row.
        funcs[fn] = {
            "ic": {a: v for (a, _t), v in zip(d["sass"], d["ic"])
                   if isinstance(v, str)},
            "labels": d["labels"],
        }
    return funcs


# -fun avoids whole-cubin timeouts.
_SYMIDX_CACHE_MAX = 64

_SHT_SYMTAB = 2

_SHT_PROGBITS = 1

_STT_FUNC = 2

_SHN_LORESERVE = 0xFF00


def _parse_elf_function_symbols(path: str) -> dict:
    """{function -> symtab index} for uniquely named `.text.<fn>`; any surprise gives {}."""
    return _parse_elf_function_tables(path)["symbols"]


def _empty_elf_tables(notes=None) -> dict:
    return {"symbols": {}, "spans": {}, "notes": notes or {}}


def _parse_elf_function_tables(cubin) -> dict:
    """{"symbols", "spans", "notes"} of a cubin, given as a path or as its bytes, in one traversal;
    never raises. "notes" is {function: the code offsets that only the per-instruction tables of
    its .nv.info section list} (rsi_core.nvinfo_notes says what they are): nvdisasm 13.5 defines a
    label at each, and `-c` prints no .nv.info to tell those labels by."""
    try:
        return _elf_function_tables_impl(cubin)
    except (OSError, ValueError, IndexError, OverflowError, struct.error):
        return _empty_elf_tables()


def _elf_function_tables_impl(cubin) -> dict:
    with (open(cubin, "rb") if isinstance(cubin, (str, os.PathLike))
          else io.BytesIO(bytes(cubin))) as fh:
        head = fh.read(64)
        if len(head) < 52 or head[:4] != b"\x7fELF":
            return _empty_elf_tables()
        cls, data = head[4], head[5]
        endian = "<" if data == 1 else ">"
        if cls == 2:
            e_shoff = struct.unpack_from(endian + "Q", head, 0x28)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
                endian + "HHH", head, 0x3A)
            shfmt = endian + "IIQQQQIIQQ"
            symfmt = endian + "IBBHQQ"
        elif cls == 1:
            e_shoff = struct.unpack_from(endian + "I", head, 0x20)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
                endian + "HHH", head, 0x2E)
            shfmt = endian + "IIIIIIIIII"
            symfmt = endian + "IIIBBH"
        else:
            return _empty_elf_tables()
        if not e_shoff or e_shentsize < struct.calcsize(shfmt):
            return _empty_elf_tables()

        def _shdr(i: int):
            fh.seek(e_shoff + i * e_shentsize)
            return struct.unpack(shfmt, fh.read(struct.calcsize(shfmt)))

        # Elf*_Shdr: name type flags addr offset size link info addralign entsize.
        first = _shdr(0)
        if e_shnum == 0:
            e_shnum = first[5]
        if e_shstrndx == 0xFFFF:
            e_shstrndx = first[6]
        if not (0 < e_shnum) or not (0 <= e_shstrndx < e_shnum):
            return _empty_elf_tables()
        shdrs = [_shdr(i) for i in range(e_shnum)]

        def _table(idx: int) -> bytes:
            if not (0 <= idx < e_shnum):
                return b""
            fh.seek(shdrs[idx][4])
            return fh.read(shdrs[idx][5])

        def _name(tab: bytes, off: int) -> str:
            if not (0 <= off < len(tab)):
                return ""
            end = tab.find(b"\0", off)
            return tab[off:end if end >= 0 else len(tab)].decode(
                "utf-8", "replace")

        shstr = _table(e_shstrndx)
        by_fn: dict = {}
        info_of: dict = {}
        for si, sh in enumerate(shdrs):
            nm = _name(shstr, sh[0])
            if nm.startswith(".text.") and len(nm) > len(".text."):
                by_fn.setdefault(nm[len(".text."):], []).append(si)
            elif nm.startswith(".nv.info.") and len(nm) > len(".nv.info."):
                info_of.setdefault(nm[len(".nv.info."):], []).append(si)
        want = {v[0]: fn for fn, v in by_fn.items() if len(v) == 1}
        # a function's notes are known only when its code and its tables are one section each,
        # and the tables are whole: cut short, they could lack the record that says an offset is
        # a target
        notes = {}
        for fn, v in info_of.items():
            info = _table(v[0]) if len(v) == 1 and len(by_fn.get(fn, ())) == 1 else b""
            if info and len(info) == shdrs[v[0]][5] and note_offsets(info, endian):
                notes[fn] = note_offsets(info, endian)
        if not want:
            return _empty_elf_tables(notes)
        symtab = next((sh for sh in shdrs if sh[1] == _SHT_SYMTAB), None)
        if symtab is None:
            return _empty_elf_tables(notes)
        sym_off, sym_size, sym_link, sym_entsize = (
            symtab[4], symtab[5], symtab[6], symtab[9])
        if sym_entsize < struct.calcsize(symfmt) or sym_size < sym_entsize:
            return _empty_elf_tables(notes)
        strtab = _table(sym_link)
        fh.seek(sym_off)
        symraw = fh.read(sym_size)
        out: dict = {}
        for i in range(len(symraw) // sym_entsize):
            fields = struct.unpack_from(symfmt, symraw, i * sym_entsize)
            if cls == 2:
                st_name, st_info, st_shndx = fields[0], fields[1], fields[3]
            else:
                st_name, st_info, st_shndx = fields[0], fields[3], fields[5]
            if st_shndx >= _SHN_LORESERVE:
                continue
            fn = want.get(st_shndx)
            if fn is None or (st_info & 0xF) != _STT_FUNC:
                continue
            if _name(strtab, st_name) == fn:
                out[fn] = i
        spans: dict = {}
        for si, fn in want.items():
            if fn not in out:
                continue
            sh = shdrs[si]
            if sh[1] != _SHT_PROGBITS or sh[5] < 16:
                continue
            spans[fn] = (sh[4], sh[5])
        return {"symbols": out, "spans": spans, "notes": notes}


def _elf_function_tables(app, raw_path: str, cache_key: str) -> dict:
    """Memoised per durable path (`cache_key`) and its bytes: a .zst cubin gets a fresh temp path
    each call."""
    key = (cache_key, _cubin_digest(cache_key))
    hit = app.disasm.symidx.lookup(key) if key[1] else None
    if hit is not None:
        return hit
    try:
        out = _parse_elf_function_tables(raw_path)
    except Exception:  # pragma: no cover - defensive; any ELF surprise
        out = _empty_elf_tables()
    return app.disasm.symidx.put(key, out) if key[1] else out


def _elf_tables_if_cached(app, cache_key: str):
    digest = _cubin_digest(cache_key)
    return app.disasm.symidx.lookup((cache_key, digest)) if digest else None


def _elf_function_symbol_map(app, raw_path: str, cache_key: str) -> dict:
    return _elf_function_tables(app, raw_path, cache_key)["symbols"]


_FUNC_DISASM_CACHE_MAX = 32

# Structural negatives live apart, or one wide /api/prox page flushes them.
_FUNC_DISASM_NEG_CACHE_MAX = 4096


def _cubin_slot(app, cubin_key: str) -> threading.Semaphore:
    with app.disasm.cubin_slot_lock:
        sem = app.disasm.cubin_slots.get(cubin_key)
        if sem is None:
            sem = app.disasm.cubin_slots[cubin_key] = threading.Semaphore(
                app.cfg.func_disasm_per_cubin)
        return sem


# .text control words only with a unique section and verified STT_FUNC; else nvdisasm.
_SECTION_IC_CACHE_MAX = 512

_SECTION_IC_PER_FN_MAX = 4096


def _section_ic_words(app, cubin_key: str, wants: dict) -> dict:
    """{fn -> {addr -> hex}} from the cubin's bytes for `wants`, one decompression at most; anything
    outside the section or odd is absent, not guessed.
    """
    examples = getattr(app.corpus.index, "example_words", None)
    if examples is not None:
        result = {}
        for fn, addresses in wants.items():
            record = examples.get((cubin_key, fn))
            if record:
                words = record["ic"]
                result[fn] = {a: words[a] for a in addresses if a in words}
        return result
    try:
        resolved = _resolve_cubin(app, cubin_key)
    except (OSError, RuntimeError, ValueError):
        return {}
    if not resolved:
        return {}
    key = os.path.abspath(resolved)
    digest = _cubin_digest(key)     # the words are the bytes': a memo of them keys on these
    out: dict = {}
    missing: dict = {}
    with app.disasm.section_ic_lock:
        for fn_name, addrs in wants.items():
            known = app.disasm.section_ic.get((key, fn_name, digest)) if digest else None
            if known is None:
                missing[fn_name] = set(addrs)
                continue
            app.disasm.section_ic.move_to_end((key, fn_name, digest))
            out[fn_name] = {a: known[a] for a in addrs if a in known}
            gap = {a for a in addrs if a not in known}
            if gap:
                missing[fn_name] = gap
    cached = _elf_tables_if_cached(app, key)
    if cached is not None:
        spans = cached["spans"]
        missing = {fn: a for fn, a in missing.items() if fn in spans}
    if not missing:
        return out
    fresh: dict = {}
    try:
        with _cubin_slot(app, key), _materialized_cubin(key) as raw_path:
            spans = _elf_function_tables(app, raw_path, key)["spans"]
            if spans:
                with open(raw_path, "rb") as fh:
                    for fn_name, addrs in missing.items():
                        span = spans.get(fn_name)
                        if span is None:
                            continue
                        sec_off, sec_size = span
                        got: dict = {}
                        for addr in sorted(addrs):
                            if not isinstance(addr, int) or addr < 0:
                                continue
                            if addr + 16 > sec_size:
                                continue
                            fh.seek(sec_off + addr)
                            word = fh.read(16)
                            if len(word) != 16:
                                continue
                            got[addr] = "0x%032x" % int.from_bytes(
                                word, "little")
                        if got:
                            fresh[fn_name] = got
    except (OSError, RuntimeError, ValueError, struct.error):
        return out
    if digest is None or _cubin_digest(key) != digest:     # read from other bytes: keep none
        for fn_name, got in fresh.items():
            out.setdefault(fn_name, {}).update(got)
        return out
    with app.disasm.section_ic_lock:
        for fn_name, got in fresh.items():
            ck = (key, fn_name, digest)
            store = app.disasm.section_ic.get(ck)
            if store is None or len(store) > _SECTION_IC_PER_FN_MAX:
                store = {}
            store.update(got)
            if len(store) > _SECTION_IC_PER_FN_MAX:
                # Misses reread only 16 bytes.
                store = dict(itertools.islice(store.items(),
                                              _SECTION_IC_PER_FN_MAX))
            app.disasm.section_ic.put(ck, store)
            out.setdefault(fn_name, {}).update(got)
    return out


def _disasm_function_uncached(app, cubin_key: str, fn_name: str) -> dict:
    """{"ic", "labels"} for one function or {}; transient failures return {"_retry_after":
    deadline}."""
    try:
        with _cubin_slot(app, cubin_key), _materialized_cubin(cubin_key) as tool_path:
            tables = _elf_function_tables(app, tool_path, cubin_key)
            idx, notes = tables["symbols"].get(fn_name), tables["notes"]
            whole = idx is None
            if whole:
                try:
                    if os.path.getsize(tool_path) > app.cfg.whole_disasm_max_bytes:
                        return {}
                except OSError:
                    return {}
                flags = ("-c", "-hex")
            else:
                flags = ("-c", "-hex", "-fun", str(idx))
            text = nvd.disasm(tool_path, *flags, timeout=_DISASM_TIMEOUT,
                              out_cap=app.cfg.func_disasm_max_output_bytes) or ""
    except Exception as exc:
        if getattr(exc, "tag", None) == "output-cap":
            print(f"disasm skip: RUNAWAY output "
                  f"(VIEWER_FUNC_DISASM_MAX_OUTPUT_BYTES)"
                  f"{_asked(app, f'{cubin_key} fn={fn_name}')}: {exc}", file=sys.stderr)
            return {}
        # Operational failures expire; output-limit negatives stay.
        return {"_retry_after": time.time() + app.cfg.func_disasm_neg_ttl}
    funcs = _parse_disasm_full(text, notes)[0]
    if whole:
        one = funcs.get(fn_name)
        funcs = {fn_name: one} if one else {}
    # Merge nvdisasm sub-functions into the requested section.
    ic: dict = {}
    labels: dict = {}
    refs: dict = {}
    for d in funcs.values():
        for (a, t), v in zip(d["sass"], d["ic"]):
            if isinstance(v, str):
                ic[a] = v
            m = _RE_BACKTICK_LABEL.search(t)
            if m:
                refs[a] = m.group(1)
        labels.update(d["labels"])
    return {"ic": ic, "labels": labels, "label_refs": refs} if ic else {}


def _corpus_label_names(fmap: dict, sass: list) -> dict:
    """`-fun` renumbers local labels per function, the corpus per cubin: translate via branch
    operands."""
    labels = fmap.get("labels") or {}
    if not labels:
        return {}
    refs = fmap.get("label_refs") or {}
    if not refs:
        return {int(a): n for a, n in labels.items()}
    text_ref = {}
    for addr, text in sass:
        m = _RE_BACKTICK_LABEL.search(text)
        if m:
            text_ref[addr] = m.group(1)
    rename: dict = {}
    for addr, ours in refs.items():
        theirs = text_ref.get(addr)
        if theirs is not None:
            rename.setdefault(ours, theirs)
    return {int(a): rename[n] for a, n in labels.items() if n in rename}


def _func_disasm_expired(hit: dict) -> bool:
    """True for an expired transient negative, the only entry to recompute."""
    retry_after = hit.get("_retry_after")
    return retry_after is not None and time.time() >= retry_after


def _disasm_function(app, cubin_path: str, fn_name: str) -> dict:
    """Per (cubin, function), with the cubin path's LRU and single flight."""
    if not (cubin_path and fn_name):
        return {}
    examples = getattr(app.corpus.index, "example_words", None)
    if examples is not None:
        return examples.get((cubin_path, fn_name), {})
    try:
        resolved = _resolve_cubin(app, cubin_path)
    except (OSError, RuntimeError, ValueError):
        return {}
    if not resolved:
        return {}
    path = os.path.abspath(resolved)
    digest, tag = _cubin_digest(path), _nvdisasm_tag()
    if digest is None or tag is None:
        return _disasm_function_uncached(app, path, fn_name)
    key = (path, fn_name, digest, tag)
    return _cached_single_flight(
        app.disasm.func, app.disasm.func_inflight, app.disasm.func_lock,
        _FUNC_DISASM_CACHE_MAX, key,
        lambda: _same_cubin(path, digest, _disasm_function_uncached(app, key[0], fn_name)),
        expired=_func_disasm_expired,
        neg=(app.disasm.func_neg, _FUNC_DISASM_NEG_CACHE_MAX))


# Capped, uncached; arch from .target.
_UPLOAD_MAX_BYTES = 64 * 1024 * 1024

_UPLOAD_TIMEOUT = 30

_UPLOAD_OUTPUT_CAP = 256 * 1024 * 1024

_RE_TARGET = re.compile(r"^\s*\.target\s+(sm_\w+)\s*$")


def _parse_disasm_full(text: str, notes=None) -> tuple[dict, str | None]:
    """`nvdisasm -c -hex` -> ({func: {sass, ic, labels}}, arch); the one parser of that format.
    `notes` is the cubin's {function: note offsets}: a label at one of them is left out, unless an
    instruction of the listing names it (an operand, a BRANCH_TARGETS annotation)."""
    funcs: dict = {}
    section_notes: frozenset = frozenset()   # of the code section being read
    maybe_notes: list = []                   # (function, address) of each label at a note offset
    named: set = set()                       # every label an instruction's text names
    arch: str | None = None
    cur = None
    order: dict = {}
    pend_addr = None
    pend_label = None
    for line in text.splitlines():
        if notes and line.startswith(".text.") and line.endswith(":"):
            section_notes = notes.get(line[len(".text."):-1]) or frozenset()
        if not line or line.startswith(".text."):
            continue
        if arch is None:
            mt = _RE_TARGET.match(line)
            if mt:
                arch = mt.group(1)
                continue
        m = _RE_FUNC_SYM.match(line)
        if m:
            cur = m.group(1)
            funcs.setdefault(cur, {"sass": {}, "ic": {}, "labels": {}})
            order.setdefault(cur, [])
            pend_addr = None
            pend_label = None
            continue
        m = _RE_LOCAL_LABEL.match(line)
        if m:
            pend_label = m.group(1)
            continue
        m = _RE_INSN_LO_TEXT.match(line)
        if m and cur is not None:
            addr = int(m.group(1), 16)
            sass_text = m.group(2).strip()
            lo = int(m.group(3), 16)
            pend_addr = addr
            if addr not in funcs[cur]["sass"]:
                order[cur].append(addr)
            funcs[cur]["sass"][addr] = sass_text
            funcs[cur]["ic"][addr] = lo
            if pend_label is not None:
                funcs[cur]["labels"][addr] = pend_label
                pend_label = None
                if addr in section_notes:
                    maybe_notes.append((cur, addr))
            if notes and ".L_" in sass_text:
                named.update(_RE_LABEL_NAME.findall(sass_text))
            continue
        m = _RE_INSN_HI.match(line)
        if m and cur is not None and pend_addr is not None:
            hi = int(m.group(1), 16)
            lo = funcs[cur]["ic"].get(pend_addr, 0)
            if isinstance(lo, int):
                funcs[cur]["ic"][pend_addr] = "0x%032x" % (lo | (hi << 64))
            pend_addr = None
            continue
    for fn, addr in maybe_notes:
        if funcs[fn]["labels"].get(addr) not in named:
            funcs[fn]["labels"].pop(addr, None)
    out: dict = {}
    for fn, d in funcs.items():
        addrs = order.get(fn, [])
        sass = [[a, d["sass"][a]] for a in addrs]
        ic = [d["ic"][a] if isinstance(d["ic"].get(a), str) else None
              for a in addrs]
        out[fn] = {
            "sass": sass,
            "ic": ic,
            "labels": {a: n for a, n in d["labels"].items()},
        }
    return out, arch


def api_upload(app, body: bytes) -> dict:
    """An uploaded cubin as /api/kernel-shaped kernels."""
    if not body:
        return {"ok": False, "error": "empty upload"}
    if len(body) > _UPLOAD_MAX_BYTES:
        return {"ok": False,
                "error": f"cubin too large ({len(body)} B > "
                         f"{_UPLOAD_MAX_BYTES} B cap)"}
    if body[:4] != b"\x7fELF":
        return {"ok": False,
                "error": "not an ELF cubin (the file must be a compiled .cubin "
                         "— drop a .sass text file in the SASS box instead)"}
    t0 = time.time()
    try:
        res = nvd.disasm(body, "-c", "-hex", cache=False, timeout=_UPLOAD_TIMEOUT,
                         out_cap=_UPLOAD_OUTPUT_CAP, soft=True)
    except nvd.Unavailable as e:
        res = nvd.Outcome(None, f"spawn:{e}")
    if res.error == "timeout":
        return {"ok": False, "error": "nvdisasm timed out (cubin too big?)"}
    if res.error == "admission-timeout":
        return {"ok": False, "error": "nvdisasm is busy on this host; retry shortly"}
    if res.error and not res.truncated:
        why = res.error[6:] if res.error.startswith("spawn:") else res.stderr.strip()[-2048:]
        return {"ok": False, "error": "nvdisasm: " + (why.splitlines()[-1] if why else
                                                      "nvdisasm failed")}
    funcs, arch = _parse_disasm_full(res.text or "", _parse_elf_function_tables(body)["notes"])
    if not funcs:
        return {"ok": False,
                "error": "no functions decoded — is this a SASS cubin "
                         "(not a PTX-only / host object)?"}
    SASS_CAP = 60_000
    kernels = []
    for kid, (fn, d) in enumerate(sorted(funcs.items())):
        sass = d["sass"]
        ic = d["ic"]
        truncated = False
        n_full = len(sass)
        if len(sass) > SASS_CAP:
            sass = sass[:SASS_CAP]
            ic = ic[:SASS_CAP]
            truncated = True
        kern = {
            "ok": True,
            "id": f"up:{kid}",
            "arch": arch or "",
            "function": fn,
            "cubin": "(uploaded)",
            "cubin_base": "(uploaded)",
            "n_sass": n_full,
            "sass": sass,
            "ptx": None,
            "has_ptx": False,
            "sass_truncated": truncated,
            "ptx_truncated": False,
            "ic": ic,
            "ic_present": sum(1 for v in ic if v is not None),
            "labels": {int(a): n for a, n in d["labels"].items()},
        }
        kernels.append(kern)
    return {
        "ok": True,
        "arch": arch or "",
        "n_funcs": len(kernels),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "output_truncated": res.truncated,
        "kernels": kernels,
    }


def api_disasm(app, body: bytes) -> dict:
    req, error = _json_object(body)
    if error:
        return error
    hex_str, error = _str_field(req, "hex")
    req_arch, arch_error = _str_field(req, "arch")
    if error or arch_error:
        return error or arch_error
    hex_str, error = _instruction_hex(hex_str)
    if error:
        return error
    return disasm_word(app, int(hex_str, 16), req_arch)


def disasm_word(app, n: int, arch: str = "") -> dict:
    """Disassemble admitted bits for the API and schema flag audit."""
    nvarch = app.nvdisasm_arch
    req_arch = arch.strip().lower()
    if why := distribution.advanced_refusal(req_arch):
        return {"ok": False, "code": "cuda_only_arch", "error": why}
    if req_arch and req_arch != app.arch:
        if req_arch not in C._known_archs(app):
            return {"ok": False,
                    "error": f"unknown arch {req_arch!r} (see /api/archs)"}
        nvarch = VC.nvdisasm_arch(req_arch)
    got = _cross_disasm_one(app, n, nvarch)
    if "error" in got:
        return {"ok": False, "error": got["error"], "raw_output": ""}
    if got["sass"] is None:
        return {"ok": False, "error": "nvdisasm rejects this encoding "
                                      "(illegal instruction)"}
    return {"ok": True, "sass": got["sass"], "raw": got["sass"], "stderr": None}


def word_texts(ics: list, nvarch: str) -> list:
    """nvdisasm's offset-0 text per 128-bit word in the audit form (norm_sass), None where
    nvdisasm calls it illegal; each run bounded like a cubin's. Raises on any failure."""
    return [None if t is None else norm_sass(t)
            for t in nvd.words(ics, nvarch, timeout=_DISASM_TIMEOUT)]


def _cross_disasm_one(app, n: int, nvarch: str) -> dict:
    """{"sass": None} = rejected; {"error": ...} = no answer, never memoized."""
    try:
        return {"sass": word_texts([n], nvarch)[0]}
    except Exception as e:
        return {"error": (getattr(e, "stderr", "") or str(e)).strip() or "nvdisasm failed"}


class State:
    def __init__(self, cfg):
        self.cache = LRU(_DISASM_CACHE_MAX)
        self.lock = threading.Lock()
        self.inflight: "dict[str, _DisasmFlight]" = {}
        self.cubin_root = LRU(1, ttl=_CUBIN_ROOT_TTL_S)
        self.symidx = LRU(_SYMIDX_CACHE_MAX)
        self.func = LRU(_FUNC_DISASM_CACHE_MAX)
        self.func_neg = LRU(_FUNC_DISASM_NEG_CACHE_MAX)
        self.func_lock = threading.Lock()
        self.func_inflight: "dict[tuple, _DisasmFlight]" = {}
        self.cubin_slots: "dict[str, threading.Semaphore]" = {}
        self.cubin_slot_lock = threading.Lock()
        self.section_ic = LRU(_SECTION_IC_CACHE_MAX)
        self.section_ic_lock = threading.Lock()
