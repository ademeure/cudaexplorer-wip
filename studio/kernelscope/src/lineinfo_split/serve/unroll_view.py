"""The forced-unroll build option: transform the posted source before the compile, and give the
artifact the user's text back afterwards.

The transform only inserts or rewrites ``#pragma unroll`` lines, so line numbers are identical by
construction; only character offsets on edited lines map back. The split source keeps the injected
pragmas on purpose: that is where the option is visible.
"""
from __future__ import annotations

import os
import re
from typing import Optional

from .. import unroll
from . import launch_spec
from .validate import _OpConfig

_OFFSET_KEYS = ("start_off", "end_off", "op_start_off", "op_end_off")


def unroll_mode(cfg: _OpConfig, name: str):
    """The forced-unroll build option from the launch & build record only; a corrupt store reads as off."""
    try:
        record = launch_spec.build_view(launch_spec.load_store(cfg.workdir, name))
    except ValueError:
        return None
    return launch_spec.resolved_unroll_mode(record)


#: what the artifact's stamp keeps of each kernelscope: comment (unroll.force_unroll_files)
_SOURCE_KEYS = ("function", "file", "line", "mode", "applied", "loops")


def _may_set(text: str, rel: str) -> bool:
    """Whether ``text`` holds a kernelscope: setting, a malformed one included (the parse decides
    whether it is compiled, so only then is it an error)."""
    return bool(unroll.scan_directives(text, rel))


class HiddenDirective(unroll.DirectiveError):
    """A retired ks-unroll1 marker whose undo uncovers a directive the include guard refuses. The
    build stops with the guard's own refusal."""

    def __init__(self, why: dict):
        ValueError.__init__(self, why.get("error", "an include that leaves the posted tree"))
        self._why = why

    def refusal(self) -> dict:
        return self._why


def _guard(texts: dict, include_dirs) -> None:
    """Raise :class:`HiddenDirective` when the include guard refuses ``texts`` (``{relpath: text}``)."""
    from .. import include_guard
    why = include_guard.refusal({rel: t for rel, t in texts.items() if isinstance(t, str)},
                                [d for d in (include_dirs if isinstance(include_dirs, list) else ())
                                 if isinstance(d, str)])
    if why is not None:
        raise HiddenDirective(why)


def apply_unroll1(text: str, name: str, arch: str, mode, defines=None, read_source=True):
    rel = name + ".cu"
    out, info = apply_unroll1_files({rel: text}, rel, name, arch, mode, defines=defines,
                                    read_source=read_source)
    return out[rel], info


def apply_unroll1_files(files: dict, main_rel: str, name: str, arch: str, mode, defines=None,
                        include_dirs=None, read_source=True):
    """The forced-unroll transform over a source tree, from one parse -> ``(files_for_compile, info)``.

    ``mode`` None is the page's "auto": each function's ``kernelscope: unroll=`` comment decides,
    and ``info`` is None when there is none. ``read_source`` False reads no comment (a frozen
    replay writes the saved text as it is). ``info["source"]`` lists the comments (whatever the
    mode, which wins), and ``info["files"]`` keeps each file's user text and edit records for
    :func:`unroll1_restore_view`. A comment KernelScope cannot honour raises
    :class:`unroll.DirectiveError`.
    """
    main_text = files[main_rel]
    undone = unroll.undo_unroll1(main_text)
    user_main, legacy = undone["source"], undone["source"] != main_text
    src = dict(files, **{main_rel: user_main})
    if legacy:
        # Undoing a retired marker can turn text the include guard read as a comment into a
        # directive (`#pragma unroll 1  // ks-unroll1: was #include "/path"` becomes that include).
        # The parse below and the compile both read the undone text, so it is guarded here, before
        # either, for every caller.
        _guard(src, include_dirs)
    texts = {rel: t for rel, t in src.items()
             if isinstance(t, str) and rel.lower().endswith(unroll.SOURCE_EXTS)}
    r = None
    # with no mode the kernelscope: comments decide, so a tree without one costs no parse
    if mode is not None or (read_source and any(_may_set(t, rel) for rel, t in texts.items())):
        arch_num = int("".join(c for c in str(arch or "sm_89") if c.isdigit()) or "89") * 10
        # the parse reads plain C++ of the same length, so its loop offsets are the user's
        # (inline_sass tokens)
        from ..inline_sass.rewrite import parse_view
        r = unroll.force_unroll_files(texts, main_rel, mode, arch=arch_num, defines=defines,
                                      parse_files={rel: parse_view(t, rel) for rel, t in texts.items()},
                                      include_dirs=include_dirs)
    if mode is None and not (r and r["source"]):
        if not legacy:
            return files, None
        return src, {"enabled": False, "legacy_stripped": True, "user_source": user_main}
    per = {rel: {"user_source": src[rel], "edits": fr["edits"],
                 "applied": fr["applied"], "rewritten": fr["rewritten"],
                 "respected": fr.get("respected", 0)}
           for rel, fr in r["files"].items()}
    out = dict(src, **{rel: fr["source"] for rel, fr in r["files"].items()})
    if out != src:
        # and the text the transform itself wrote, which is what the compiler reads: the guard has
        # then read every text of this build in the form it is compiled in
        _guard(out, include_dirs)
    main_r = per.get(main_rel) or {"edits": [], "applied": 0, "rewritten": 0, "respected": 0}
    # a mode always rewrites (the record says so); comments only when they changed a loop
    changed = any(v["applied"] or v["rewritten"] for v in per.values())
    info = {"enabled": mode is not None or changed, "mode": mode,
            "user_source": user_main, "source": r["source"],
            **{k: main_r[k] for k in ("edits", "applied", "rewritten", "respected")},
            "notes": list(r["notes"]),
            "legacy_stripped": legacy, "files": per,
            "files_applied": sum(v["applied"] for v in per.values()),
            "files_rewritten": sum(v["rewritten"] for v in per.values()),
            "files_respected": sum(v.get("respected", 0) for v in per.values())}
    for rel, fr in sorted(r["files"].items()):
        if rel != main_rel:
            info["notes"].append("%s: %d inline, %d pragma rewrite(s)"
                                 % (rel, fr["applied"], fr["rewritten"]))
    return out, info


def unroll1_restore_view(prep: dict, art):
    """Give the artifact the user's text back after an unroll build; idempotent for memo replays.

    Everything compiled from the transformed text is kept.
    """
    info = (prep or {}).get("unroll1")
    if not info or not isinstance(art, dict):
        return art
    if isinstance(art.get("unroll1"), dict) and art["unroll1"].get("restored"):
        # a memo replay of the same bytes from another mode, or from comments: the user text is
        # the same, so only the provenance changes, and the note says which this build was
        art["notes"] = [n for n in (art.get("notes") if isinstance(art.get("notes"), list) else [])
                        if not (isinstance(n, str) and n.startswith(_OPTION_NOTE_HEADS))]
        _add_notes(prep, info, art)
        art["unroll1"] = _stamp(info, art, dict(art["unroll1"]))
        return art
    if info.get("enabled"):
        _restore_user_text(prep, art, info)
    _add_notes(prep, info, art)
    if info.get("legacy_stripped"):
        art.setdefault("notes", []).append(
            "legacy ks-unroll1 markers stripped from the source — 'no "
            "unroll' is a build option now (launch & build record)")
    art["unroll1"] = _stamp(info, art)
    return art


def _add_notes(prep: dict, info: dict, art: dict) -> None:
    """The option's note when it rewrote the text, and the transform's own notes (a comment that
    misses a helper's loops says so even when it changed nothing)."""
    if info.get("enabled"):
        art.setdefault("notes", []).append(_option_note(prep, info))
    for n in info.get("notes") or []:
        art.setdefault("notes", []).append("unroll1: " + n)


def _stamp(info: dict, art: dict, was: Optional[dict] = None) -> dict:
    """The artifact's ``unroll1``: what this build's transform did. A replay keeps ``was``'s
    legacy mark, which only the first build of a text can see."""
    counts = ("applied", "rewritten", "respected", "files_applied", "files_rewritten")
    legacy = info.get("legacy_stripped") or (was or {}).get("legacy_stripped")
    return {"enabled": bool(info.get("enabled")), "mode": info.get("mode"),
            **{k: info.get(k, 0) for k in counts}, "restored": True,
            **({"legacy_stripped": True} if legacy else {}), **_source_stamp(info, art)}


def _source_stamp(info: dict, art: dict) -> dict:
    """The kernelscope: comments the build read, as the page shows them: ``source`` lists them and
    ``functions`` maps each of the artifact's function symbols to its comment's index there.

    A symbol maps by the mangled name the parse gave, else (a template's instances, which have no
    one name) by its demangled qualified name with the template arguments left out, when exactly
    one definition has that name. Anything else maps to nothing, never to a guess."""
    entries = info.get("source") or []
    if not entries:
        return {}
    syms = list(art.get("functions") or {})
    by_symbol, rest = {}, []
    for sym in syms:
        plain = _unstatic(sym)
        hit = [i for i, e in enumerate(entries) if e.get("mangled") and e["mangled"] == plain]
        if len(hit) == 1:
            by_symbol[sym] = hit[0]
        elif not hit:
            rest.append(sym)
    if rest and any(not e.get("mangled") for e in entries):
        from ..entries import demangle
        dm = demangle([_unstatic(s) for s in rest])
        for sym in rest:
            name = _demangled_name(dm.get(_unstatic(sym), ""))
            hit = [i for i, e in enumerate(entries)
                   if name and not e.get("mangled") and e.get("unique_name")
                   and e.get("qualified") == name]
            if len(hit) == 1:
                by_symbol[sym] = hit[0]
    return {"source": [{k: e.get(k) for k in _SOURCE_KEYS} for e in entries],
            "functions": by_symbol}


def _demangled_name(dem: str) -> Optional[str]:
    """"int a::Foo<8>::bar<float>(int*) const" -> "a::Foo::bar", as entries._qualified_name
    spells a definition (which leaves an anonymous namespace out); None when it is no name. The
    parameters are the last parenthesised group, so a call operator and a decltype return read."""
    d = _without_template_args(dem.replace("(anonymous namespace)::", "")).strip()
    d = re.sub(r"(\s*(const|volatile|&&|&))+$", "", d)
    if not d.endswith(")"):
        return None
    depth = 0
    for i in range(len(d) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(d[i], 0)
        if depth == 0:
            break
    head = d[:i].split()
    name = head[-1].lstrip("*&") if head else ""
    return name if _NAME_RE.fullmatch(name) else None


_NAME_RE = re.compile(r"(?:[A-Za-z_]\w*::)*(?:[A-Za-z_]\w*|operator\S+)")
_TEMPLATE_ARGS_RE = re.compile(r"<[^<>]*>")


def _without_template_args(name: str) -> str:
    """"void a::Foo<B<8>, 2>::bar(int*)" -> "void a::Foo::bar(int*)", innermost brackets first."""
    while True:
        out = _TEMPLATE_ARGS_RE.sub("", name)
        if out == name:
            return out
        name = out


_STATIC_RE = re.compile(r"__nv_static_(\d+)_")


def _unstatic(sym: str) -> str:
    """A relocatable build's "__nv_static_<n>_<file id>_<symbol>" -> the symbol (app_lines.js
    fnUnstatic)."""
    m = _STATIC_RE.match(sym or "")
    if not m:
        return sym
    n = int(m.group(1))
    fid, rest = sym[m.end():m.end() + n], sym[m.end() + n:]
    return rest[1:] if re.match(r"_[0-9a-f]+_\d+_", fid) and len(rest) > 1 and rest[0] == "_" else sym


def _restore_user_text(prep: dict, art: dict, info: dict) -> None:
    user_main = info["user_source"]
    art["orig_source"] = user_main
    files = art.get("files") or []
    if files:
        files[0]["orig_source"] = user_main     # files[0] is the main .cu
    per = info.get("files") or {}
    for f in files[1:]:
        if f.get("path") in per:
            f["orig_source"] = per[f["path"]]["user_source"]
    main_edits = info.get("edits") or []
    if not (main_edits or per):
        return
    main_base = os.path.basename(prep["src_path"])

    def edits_of(part) -> Optional[tuple]:
        fn = part.get("file")
        if fn in per:
            return per[fn]["edits"], per[fn]["user_source"]
        if os.path.basename(fn or main_base) == main_base:
            return main_edits, user_main
        return None
    remapped = set()
    for idx, part in enumerate(art.get("parts") or []):
        got = edits_of(part)
        if got is None or not got[0]:
            continue
        edits, text = got
        for k in _OFFSET_KEYS:
            if isinstance(part.get(k), int):
                part[k] = unroll.to_user_offset(edits, part[k])
        # an inline insert on the same line moved the columns: recompute from the user text
        for k, o in (("start_col", "start_off"), ("end_col", "end_off")):
            if isinstance(part.get(k), int) and isinstance(part.get(o), int):
                part[k] = unroll.to_user_col(text, part[o])
        remapped.add(idx)
    single = len(files) <= 1
    for fn in (art.get("functions") or {}).values():
        for b in ((fn.get("register_map") or {}).get("bindings") or []):
            q = b.get("part")
            if q in remapped:
                pp = art["parts"][q]
                b["orig_start"] = pp.get("start_off", b.get("orig_start"))
                b["orig_end"] = pp.get("end_off", b.get("orig_end"))
            elif single:
                for k in ("orig_start", "orig_end"):
                    if isinstance(b.get(k), int):
                        b[k] = unroll.to_user_offset(main_edits, b[k])


#: how :func:`_add_notes`'s notes start
_OPTION_NOTE_HEADS = ("unroll build option (", "unroll from the source's kernelscope: comments",
                      "unroll1: ")


def _where(e: dict) -> str:
    return "%s (%s:%d, %s)" % (e["function"], e["file"], e["line"], e["mode"])


def _option_note(prep: dict, info: dict) -> str:
    source = info.get("source") or []
    if info.get("mode") is None and source:
        head = "unroll from the source's kernelscope: comments, " + ", ".join(
            _where(e) for e in source)
        kept = (" %d loop(s) kept their own program pragma." % info["respected"]
                if info.get("respected") else "")
        note = ("%s: %d device loop(s) changed (%d inline, %d pragma rewrite(s)).%s "
                "The compiled source differs from this pane's source ONLY by those pragmas (line "
                "numbers identical) — the split source shows them." % (
                    head, info.get("applied", 0) + info.get("rewritten", 0),
                    info.get("applied", 0), info.get("rewritten", 0), kept))
        return note + _included_note(prep, info)
    mode = info.get("mode") or "none_all"
    what = "#pragma unroll 1" if mode.startswith("none") else "#pragma unroll (full)"
    kept = (" %d loop(s) kept their own program pragma." % info.get("respected", 0)
            if mode.endswith("_soft") and info.get("respected") else "")
    note = ("unroll build option (%s): %s forced on %d device loop(s) (%d inline, %d pragma rewrite(s)).%s "
            "The compiled source differs from this pane's source ONLY by those pragmas (line numbers "
            "identical) — the split source shows them." % (mode, what,
                       info.get("applied", 0) + info.get("rewritten", 0),
                       info.get("applied", 0), info.get("rewritten", 0),
                       kept))
    if source:
        note += (" It overrides the source's kernelscope: comment(s) on %s."
                 % ", ".join(_where(e) for e in source))
    return note + _included_note(prep, info)


def _included_note(prep: dict, info: dict) -> str:
    note = ""
    per = info.get("files") or {}
    main_base = os.path.basename(prep["src_path"])
    others = sorted(r for r in per if r != main_base and os.path.basename(r) != main_base)
    if others:
        note += (" Included file(s): %d inline, %d pragma rewrite(s) in "
                 "%s (one parse of the whole translation unit)."
                 % (sum(per[r]["applied"] for r in others),
                    sum(per[r]["rewritten"] for r in others),
                    ", ".join(others)))
    return note
