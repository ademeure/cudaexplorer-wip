"""The inline-SASS side of a build (docs/INLINE_SASS_CONTRACT.md §10, §13).

Before the compile, `inline_sass_prepass` rewrites every ``__sass__`` block to its marker-loop twin
and stages the manifests; a successful build promotes them with `promote_inline_sass_store`,
stamped with the cubin it persisted. After the compile, `inline_sass_restore_view` gives the
artifact the authored text back and re-bases every Part onto it. The rewriter keeps the physical
line count and emits no ``#line``, so the compiled line tables stay valid for the original text.
"""
from __future__ import annotations

import bisect
import contextlib
import hashlib
import json
import os
import re
from typing import Optional

from .. import source_text, stages
from ..inline_sass.rewrite import KSCOPE_TOKENS
from ..inline_sass.sched_refusal import block_anchor_line
from ..stamps import utc_stamp
from .validate import _OpConfig, _artifact_dir, _atomic_output

INLINE_SASS_STORE_SCHEMA = "lineinfo-split/inline_sass_store@1"

# Every KernelScope token (rewrite.KSCOPE_TOKENS, so a new one cannot be missed here): a file whose only token
# is __trace__, __mark__, __clk__ or __ref__ needs the pre-pass too, or the raw token reaches nvcc.
_PREPASS_BYTES = tuple(tok.encode() for tok in KSCOPE_TOKENS)

_OFFSET_KEYS = ("start_off", "end_off", "op_start_off", "op_end_off")



#: The words that start the build note's patch step, so a reply whose build patched the blocks already
#: can leave it out (the first build's reply said to patch while its inline_sass_patch said it had).
PATCH_NOTE_MARK = "To patch the blocks into the cubin"


def without_done_patch_note(notes, reply: dict) -> list:
    """``notes`` less the patch step when ``reply``'s build patched its blocks (inline_sass_patch with
    a patch_id and no ok false)."""
    ip = reply.get("inline_sass_patch") if isinstance(reply, dict) else None
    if not (isinstance(ip, dict) and ip.get("patch_id") and ip.get("ok") is not False):
        return list(notes)
    return [n for n in notes if PATCH_NOTE_MARK not in str(n)]

def carries_token_bytes(path: str) -> bool:
    """The pre-pass's first test, on a file: any KernelScope token's bytes, in code or not. An
    unreadable file counts, so the pre-pass reaches it and says so."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return True
    return any(tok in data for tok in _PREPASS_BYTES)


def inline_sass_manifest_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, f"{name}.inline_sass.json")


def inline_sass_staged_path(workdir: str, name: str) -> str:
    """The pre-pass's staged store: it runs before nvcc, so it must not touch the live store."""
    return inline_sass_manifest_path(workdir, name) + ".staged"


def drop_staged_inline_sass(cfg: _OpConfig, name: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(inline_sass_staged_path(cfg.workdir, name))


def _drop_stores(cfg: _OpConfig, name: str) -> None:
    for path in (inline_sass_manifest_path(cfg.workdir, name), inline_sass_staged_path(cfg.workdir, name)):
        with contextlib.suppress(OSError):
            os.unlink(path)


# The engine seams: tests monkeypatch them, and the build imports with no engine present.
def _has_kscope_token(src: bytes, *, file_label: str = "<src>") -> bool:
    """Any KernelScope token in code position: a file still carrying one must never reach nvcc."""
    from ..inline_sass.rewrite import has_kscope_token
    return has_kscope_token(src, file_label=file_label)


def _has_sass_token(src: bytes, *, file_label: str = "<src>") -> bool:
    """``__sass__``, or a ``__clk__`` that lowers to two of them: a ``__trace_diff__`` file is plain CUDA and must
    pass the sm_90 floor (a __clk__ file on sm_75 refused only after nvcc)."""
    from ..inline_sass import bracket
    from ..inline_sass.rewrite import has_code_token
    return any(has_code_token(src, file_label=file_label, token=t) for t in ("__sass__", *bracket.TOKENS))


def _rewrite_source(src: bytes, *, counter_base: int = 0, file_label: str = "<src>"):
    from ..inline_sass.rewrite import rewrite_source
    return rewrite_source(src, counter_base=counter_base, file_label=file_label)


def built_bytes(data: bytes, label: str) -> bytes:
    """``data`` as the build's pre-pass hands it to nvcc: every KernelScope token consumed (a ``__sass__``
    block as its marker loop, ``__trace__`` and ``__mark__`` blanked, a ``__ref__`` block its else branch),
    every line and every other byte kept. For a reader that compiles or parses a stored source outside a
    build (compile_advisor, a project run's shared-memory check, a saved state's trace); a source the
    pre-pass refuses stays as written, for nvcc to name."""
    if not any(tok in data for tok in _PREPASS_BYTES):
        return data
    from ..inline_sass.errors import InlineSassError
    try:
        return _rewrite_source(data, file_label=label).marked
    except (InlineSassError, UnicodeDecodeError):
        return data


def built_text(text: str, label: str) -> str:
    """:func:`built_bytes` of a text: the rewriter adds ASCII only, so UTF-8 in is UTF-8 out."""
    return built_bytes(text.encode("utf-8"), label).decode("utf-8")


def built_tree(root: str) -> None:
    """Every ``.cu`` under ``root`` (a side compile's copy of a tree) rewritten in place by
    :func:`built_bytes`; the pre-pass rewrites translation units only, as a build does. Bytes in and
    bytes out, so a byte UTF-8 cannot read reaches nvcc as it is, never replaced."""
    for dirpath, _dirs, names in os.walk(root):
        for fn in names:
            if not fn.endswith(".cu"):
                continue
            path = os.path.join(dirpath, fn)
            with open(path, "rb") as f:
                data = f.read()
            done = built_bytes(data, os.path.relpath(path, root))
            if done != data:
                with open(path, "wb") as f:
                    f.write(done)


# ── before the compile ───────────────────────────────────────────────────────

def new_prepass_info(main_label: Optional[str]) -> dict:
    """What the pre-pass learns of a build's files (add_prepass_file fills it), which the restore reads instead of
    running the rewriter twice more."""
    return {"blocks": 0, "diff_blocks": 0, "main_label": main_label, "files": {}, "originals": {}, "spans": {},
            "span_ids": {}, "span_edges": {}, "marks": {}, "source_marks": [], "manifests": []}


def rewrite_file(data: bytes, label: str, counter: int):
    """The pre-pass's step for one file's bytes, which a build and a visitor's guest build share -> ``(rewrite,
    None)``; ``(None, None)`` for a file that carries no token to rewrite (a header that only mentions one); or
    ``(None, (why, fields))``, the refusal's words and reply fields. ``counter`` numbers the file's first block."""
    if not any(tok in data for tok in _PREPASS_BYTES):
        return None, None
    try:
        # the pre-pass keeps the authored text for the view, never with a byte replaced
        source_text.utf8_text(data, label)
    except source_text.SourceNotUtf8 as e:
        return None, (str(e), e.reply_fields())
    if not label.endswith(".cu"):
        # Only translation units are rewritten, so a token in code position in a header would
        # reach nvcc raw. A mention in a comment or string is fine.
        if not _has_kscope_token(data, file_label=label):
            return None, None
        return None, (f"{label!r} contains a '__sass__', '__trace_diff__', '__clk__' or '__ref__' block or a "
                      "'__trace__'/'__mark__' call, but only .cu files carry them in v1 — move it into the .cu, or "
                      "remove it", {})
    try:
        rr = _rewrite_source(data, counter_base=counter, file_label=label)
    except MemoryError:
        raise
    except Exception as e:
        # the engine's own refusal words are the product
        return None, (str(e), {"code": getattr(e, "code", "syntax"), "file": label,
                               **({"line": e.line} if getattr(e, "line", None) is not None else {})})
    if _has_kscope_token(rr.marked, file_label=label):
        return None, (
            f"{label!r} still contains a '__sass__'/'__trace_diff__'/'__ref__'/'__trace__'/'__mark__' "
            "token in CODE position after the pre-pass — the rewriter did not consume it (a bypassed "
            "seam or a broken rewrite). The build is refused rather than compiled with a raw marker "
            "(the splitter would silently degrade around it). Tokens inside comments and strings are "
            "fine and do not trip this gate.", {"file": label})
    return rr, None


def add_prepass_file(info: dict, label: str, data: bytes, rr, man: dict) -> None:
    """Record what the pre-pass learned about one file, in the order the build lists them."""
    blocks = man.get("blocks") or []
    # __trace_diff__ blocks are not manifest blocks but are traceable: without their count the
    # launch pane would never offer a block trace
    ndiff = len(getattr(rr, "diff_blocks", ()) or ())
    info["manifests"].append(man)
    info["blocks"] += len(blocks)
    info["diff_blocks"] += ndiff
    info["files"][label] = {"blocks": len(blocks), "marked_sha256": hashlib.sha256(rr.marked).hexdigest(),
                            **({"diff_blocks": ndiff} if ndiff else {})}
    info["originals"][label] = data.decode("utf-8")     # rewrite_file refused one that is not UTF-8
    # Each block's original `{` and `}` lines, producer-stamped: a patched body row's split line
    # lands on generated glue, and the viewer must never re-derive spans from source text.
    spanned = [b for b in blocks if b.get("brace_line") is not None and b.get("close_line") is not None]
    info["spans"][label] = [[int(b["brace_line"]), int(b["close_line"])] for b in spanned]
    # manifest ids number __sass__ and __trace_diff__ blocks in one space across files, so
    # counting the spans from 0 would name the wrong block
    info["span_ids"][label] = [int(b["id"]) for b in spanned]
    # an instruction on the '{' or '}' line falls outside the strictly-inside span rule; the
    # capture must not time such a block short
    edges = [_brace_line_row(b) for b in spanned]
    if any(e is not None for e in edges):
        info["span_edges"][label] = edges
    block_marks = [{"block": int(b["id"]), **m} for b in blocks for m in (b.get("marks") or [])]
    if block_marks:
        info["marks"][label] = block_marks
    info["source_marks"].extend(dict(m) for m in (getattr(rr, "source_marks", None) or ()))


def inline_sass_prepass(cfg: _OpConfig, name: str, files, arch: str, stamps=None):
    """Rewrite every materialized source carrying a KernelScope token -> ``(info, None)`` or a refusal.

    ``files`` is ``(abs_path, label)`` pairs, main unit first. The marked bytes replace the file the
    build compiles; the original stays beside it as ``<file>.orig``; the block counter runs on
    across files. The store is only staged here. A token that survives the rewrite refuses the
    build: nvcc would error on a live block and the splitter would degrade around it.

    ``stamps`` (serve/source_stamps.py) are the build's stamps of the files it wrote. Every file is
    read and rewritten first, and then every put-back runs under one hold of the kernel's source
    lock, only while each file is still the one the build wrote (or, unstamped, still holds the
    bytes read): a save that landed after a read refuses the build with ``saved_during_build``,
    naming every file of the build that moved, and no file is written. The put-back's files are
    stamped in turn.
    """
    from . import source_stamps
    stamps = {} if stamps is None else stamps
    def refuse(msg, **extra):
        from .inline_sass_errors import describe
        return None, (200, describe({"ok": False, "stage": "inline-sass", "name": name,
                                     "error": msg, **extra}))

    why = _arch_refusal(files, arch)
    if why is not None:
        return refuse(why[0], code="arch_unsupported", file=why[1], line=why[2], arch=arch)
    info = new_prepass_info(files[0][1] if files else None)
    counter = 0
    rewritten = []          # (path, label, the bytes read, the rewrite, its manifest), in order
    for path, label in files:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError as e:
            return refuse(f"cannot read materialized source {label!r}: {e}")
        rr, why = rewrite_file(data, label, counter)
        if why is not None:
            return refuse(why[0], **why[1])
        if rr is None:
            continue
        counter = int(getattr(rr, "next_counter", counter) or counter)
        rewritten.append((path, label, data, rr, rr.manifest.to_json()))
    with source_stamps.lock(cfg, name):
        # every file of the build that moved, not only the rewritten ones: the page builds again
        # from the files the refusal names, and would post its older text of any other
        labels = dict(files)
        saved = [label for path, label, data, _rr, _man in rewritten
                 if not _still_read(stamps, path, data)]
        saved += [labels.get(path[:-len(".orig")] if path.endswith(".orig") else path)
                  or source_stamps.label({}, path) for path in source_stamps.moved(stamps)]
        if saved:
            drop_staged_inline_sass(cfg, name)
            return None, source_stamps.refusal(name, saved)
        for path, label, data, rr, _man in rewritten:
            try:
                with _atomic_output(path + ".orig", "wb") as f:
                    f.write(data)
                # no fsync: every build makes the marked text again from the .orig twin, and a
                # crash that loses it leaves a source the build record's digest no longer
                # matches, which its readers refuse
                with _atomic_output(path, "wb", fsync=False) as f:
                    f.write(rr.marked)
            except OSError as e:
                return refuse(f"cannot write the marked twin of {label!r}: {e}")
            source_stamps.record(stamps, path + ".orig", data)
            source_stamps.record(stamps, path, rr.marked)
    for _path, label, data, rr, man in rewritten:
        add_prepass_file(info, label, data, rr, man)
    return _stage_store(cfg, name, arch, info, refuse)


def _still_read(stamps, path: str, data: bytes) -> bool:
    """Whether ``path`` is still the file the pre-pass read ``data`` from: the one the build stamped
    when it wrote it, or, for a file the build did not write, one that holds ``data``. The caller
    holds the source lock."""
    from . import source_stamps
    if path in stamps:
        return source_stamps.holds(stamps, path)
    try:
        with open(path, "rb") as f:
            return f.read() == data
    except OSError:
        return False


def _arch_refusal(files, arch: str):
    """``(why, label, line)`` when a file carries a block this arch cannot take, else None.

    Checked first: otherwise every block would refuse only after nvcc and the match ran
    (docs/INLINE_SASS.md §22).
    """
    from ..inline_sass.errors import arch_supported
    ok, why = arch_supported(arch)
    if ok:
        return None
    for path, label in files:
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if (b"__sass__" in data or b"__clk__" in data or b"__print_cycles__" in data) \
                and _has_sass_token(_new_side(data, label), file_label=label):
            from ..inline_sass.rewrite import code_token_offsets
            try:
                offsets = [off for token in ("__sass__", "__clk__", "__print_cycles__")
                           for off in code_token_offsets(data, file_label=label, token=token)]
                line = data[:min(offsets)].count(b"\n") + 1 if offsets else None
            except ValueError:
                line = None
            return why, label, line
    return None


def _new_side(data: bytes, label: str) -> bytes:
    """What the kernel's own build compiles of a file with ``__ref__`` blocks: a ``__sass__`` block that
    only the reference side keeps is the twin's to refuse. A malformed block is the rewriter's refusal."""
    from ..inline_sass import ref_blocks
    return ref_blocks.as_built(data, file_label=label)


def _stage_store(cfg: _OpConfig, name: str, arch: str, info: dict, refuse):
    if not info["manifests"]:
        # This build has not succeeded yet, so only a stale staged leftover goes; the persist tail
        # drops the live store on the same success gate as the cubin swap.
        drop_staged_inline_sass(cfg, name)
        return None, None
    _kdir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return refuse(dir_err)
    try:
        # no fsync: scratch that this build's own persist promotes and deletes; a torn copy fails
        # the promote, which drops the live store, so /api/inline_sass refuses until a rebuild
        with _atomic_output(inline_sass_staged_path(cfg.workdir, name), fsync=False) as f:
            json.dump({"schema": INLINE_SASS_STORE_SCHEMA, "name": name,
                       "arch": arch, "blocks": info["blocks"],
                       "time": utc_stamp(),
                       "manifests": info["manifests"]}, f, indent=1)
    except OSError as e:
        return refuse(f"cannot store the inline-SASS manifest: {e}")
    # No prewarm kick here: prewarm is ~21 s of pure Python and landed entirely on the splitter's
    # GIL-bound libclang walk (one-block demo 22.3 s -> 2.2 s without it).
    if not info["span_edges"]:
        del info["span_edges"]
    return info, None


def _brace_line_row(block: dict):
    """The line of the first instruction row written on the block's ``{`` or ``}`` line, or None."""
    from ..inline_sass.conditionals import written_rows
    a, b = int(block["brace_line"]), int(block["close_line"])
    try:
        rows = written_rows([(int(r["line"]), str(r["text"])) for r in (block.get("body") or [])],
                            block.get("segments") or [])
    except Exception:
        return None                 # the rewriter parsed it; never here
    for r in rows:
        if r.kind == "insn" and r.line in (a, b):
            return int(r.line)
    return None


# ── after the compile ────────────────────────────────────────────────────────

def mark_compiled_out(prep: dict, art: dict, cubin_path: str) -> None:
    """Make a build none of whose ``__sass__`` blocks reached ``cubin_path`` a plain build.

    The block scan runs on source text, so a block in a preprocessor branch that is off is counted and
    marked. Its build has no marker loop, so it runs as it is: with its count at 0 every reader of
    ``inline_sass.blocks`` (run gates, patch, reply) treats it as the plain build it is. Anything short
    of a proof, a crash included, keeps the count, and the patch step then says why.
    """
    info = prep.get("inline_sass")
    if not info or not info.get("blocks") or not os.path.isfile(cubin_path):
        return
    from ..inline_sass import driver
    from .inline_sass_ops import split_line_translation_of
    try:
        with open(cubin_path, "rb") as f:
            gone = driver.proven_compiled_out(f.read(), info["manifests"], split_line_translation_of(art),
                                              prep["arch"])
    except Exception:           # noqa: BLE001 not proven; the patch step refuses with its own words
        return
    if gone:
        info["compiled_out"], info["blocks"] = info["blocks"], 0


def promote_inline_sass_store(cfg: _OpConfig, prep: dict, name: str, cubin_bytes,
                              *, cubin_sha=None) -> Optional[str]:
    """Promote the staged manifest store once the build's cubin is swapped in -> a warning, or None.

    The store and every manifest are stamped with the new cubin's sha256, which /api/inline_sass
    checks, so every kill point leaves a refusable pair, never a hybrid. With no cubin, no blocks
    (all of them compiled out too), or an unreadable staged store, the live store is dropped too.
    """
    info = prep.get("inline_sass")
    dead = bool(info) and info.get("compiled_out") and not info.get("diff_blocks")
    if not info or dead or (cubin_bytes is None and cubin_sha is None):
        _drop_stores(cfg, name)
        if info and cubin_bytes is None and not dead:
            return ("this build carried __sass__ blocks but produced no split cubin — the inline-SASS "
                    "store was dropped; /api/inline_sass refuses until a rebuild produces the cubin and "
                    "the store together")
        return None
    try:
        with open(inline_sass_staged_path(cfg.workdir, name), "rb") as f:
            store = json.loads(f.read().decode("utf-8"))
        if not isinstance(store, dict) or not isinstance(store.get("manifests"), list):
            raise ValueError("the staged file is not a manifest store")
    except (OSError, ValueError) as e:
        _drop_stores(cfg, name)
        return (f"the staged inline-SASS store could not be promoted ({type(e).__name__}: {e}) — the "
                "live store was dropped so it cannot pair with this build's cubin; rebuild to use "
                "/api/inline_sass")
    # an unchanged replay proves the on-disk cubin's sha without re-reading its bytes
    sha = hashlib.sha256(cubin_bytes).hexdigest() if cubin_bytes is not None else cubin_sha
    store["cubin_sha256"] = sha
    if isinstance(prep.get("nvcc_flags"), list):
        # the flags that compiled this cubin and the serve's NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS nvcc put
        # around them, so the patch can say what math its CUDA does and which flag to change (ftz_notes)
        from ..nvtools import env_flags
        store["nvcc_flags"] = list(prep["nvcc_flags"])
        store["nvcc_env_flags"] = env_flags()
    for man in store["manifests"]:
        if isinstance(man, dict):
            man["cubin_sha256"] = sha
    try:
        # no fsync: a torn store fails the stamp check and refuses, never patches wrong bytes
        data = json.dumps(store, indent=1)
        with _atomic_output(inline_sass_manifest_path(cfg.workdir, name), fsync=False) as f:
            f.write(data)
        # lets a caller tell apart an inline_sass patch that read another build's store
        prep["_inline_store_sha256"] = hashlib.sha256(data.encode("utf-8")).hexdigest()
    except OSError as e:
        _drop_stores(cfg, name)
        return (f"cannot promote the inline-SASS store ({e}) — it was "
                "dropped; rebuild to use /api/inline_sass")
    drop_staged_inline_sass(cfg, name)
    return None


def inline_sass_restore_view(prep: dict, art):
    """Give the artifact the user's text back after an inline-SASS build; idempotent.

    Line tables stay valid (the rewrite keeps line counts); Parts are re-based onto the original;
    ``inline_sass.spans`` gives the viewer each block's original brace lines. The split source and
    the on-disk ``<name>.cu`` keep the marked twin.
    """
    info = (prep or {}).get("inline_sass")
    if not info or not isinstance(art, dict):
        return art
    if isinstance(art.get("inline_sass"), dict) and art["inline_sass"].get("restored"):
        # A memo replay or legacy artifact may predate the repair: without it, it would hit the
        # write-time refusal instead of being fixed.
        _repair_glue_rows(art)
        attach_binder_rows(art)
        mark_glue_call_frames(art)
        return art
    _restore_original_texts(art, info)
    if info.get("compiled_out"):
        art.setdefault("notes", []).append(
            "inline SASS: none of the %d __sass__ block(s) reached the compiled code (a preprocessor branch "
            "that is off, or code the compiler removed), so they leave a plain build: there is nothing to "
            "patch and it runs as it is." % info["compiled_out"])
    elif info.get("blocks") or info.get("diff_blocks"):
        art.setdefault("notes", []).append(
            "inline SASS: %d __sass__ block(s) rewritten to marker loops before the compile (line counts "
            "unchanged). This pane shows the ORIGINAL text; the split source and the on-disk .cu carry the "
            "marked twin. %s: inline_sass {name, expect: the build reply's working} (POST /api/inline_sass), "
            "unless the build's reply says inline_sass_patch already did."
            % (info.get("blocks", 0), PATCH_NOTE_MARK))
    else:
        art.setdefault("notes", []).append(
            "inline SASS: no block; every __trace__/__mark__ call became ((void)0) before the compile (line "
            "counts and columns unchanged). This pane shows the ORIGINAL text.")
    try:
        with stages.span("persist:restore:rebase"):
            rebased = _rebase_inline_sass_parts(art, info)
    except Exception as exc:
        # display layer: degrade loudly, never break the restored artifact
        rebased = None
        art["notes"].append(
            "inline SASS: Part re-basing failed (%s: %s) — source-pane "
            "highlights may sit on the wrong characters"
            % (type(exc).__name__, exc))
    try:
        with stages.span("persist:restore:glue"):
            owner_keys = _binder_owner_parts(info, art) if rebased is not None else {}
            glue_keys = _inline_sass_glue_keys(info, art, owner_keys)
    except Exception as exc:
        owner_keys, glue_keys = {}, []
        art["notes"].append("inline SASS: binder attribution failed (%s: %s) — a binder's loads and "
                            "write-backs light its header line, not its argument" % (type(exc).__name__, exc))
    if info.get("source_marks"):
        art["source_marks"] = [dict(m) for m in info["source_marks"]]
    else:
        art.pop("source_marks", None)
    art["inline_sass"] = _summary(info, rebased, glue_keys, owner_keys)
    # Rows were joined before the re-base stamped glue parts synthetic; such a row falls back to its
    # statement anchor (the write refuses a survivor). A row of a binder's glue then joins its owner.
    _repair_glue_rows(art)
    attach_binder_rows(art)
    mark_glue_call_frames(art)
    return art


def patched_view(art: dict) -> dict:
    """``art``, the patched program's artifact (edit._snapshot_cubin_variant), as a view draws it: each function's
    original rows are nvcc's own lines of the patched program, not the stub's, and ``inline_sass.patched`` says the
    rows are the patched program's, which has no marker loops to hide (webui/app.js inlineSassBuild). A visitor's
    compile-only build (serve/guest_build.py) and a share link of a patched kernel (serve/share_ops.py) show it so."""
    for function in (art.get("functions") or {}).values():
        function["orig_insns"] = function["split_insns"]
    if isinstance(art.get("inline_sass"), dict):
        art["inline_sass"]["patched"] = True
    return art


def _restore_original_texts(art: dict, info: dict) -> None:
    originals = info.get("originals") or {}
    main_label = info.get("main_label")
    files = art.get("files") or []
    if main_label in originals:
        art["orig_source"] = originals[main_label]
        if files and isinstance(files[0], dict):
            files[0]["orig_source"] = originals[main_label]  # files[0] is main
    for row in files[1:]:
        if not isinstance(row, dict):
            continue
        p = str(row.get("path") or "")
        for label, text in originals.items():
            if label != main_label and (p == label or p.endswith("/" + label)):
                row["orig_source"] = text


def _summary(info: dict, rebased: Optional[dict], glue_keys: list, owner_keys: dict) -> dict:
    spans = {k: [list(map(int, pair)) for pair in v] for k, v in (info.get("spans") or {}).items() if v}
    span_ids = {k: [int(x) for x in v] for k, v in (info.get("span_ids") or {}).items() if v}
    marks = {k: [dict(m) for m in v] for k, v in (info.get("marks") or {}).items() if v}
    return {"blocks": int(info.get("blocks", 0)),
            **({"compiled_out": int(info["compiled_out"])} if info.get("compiled_out") else {}),
            **({"diff_blocks": int(info["diff_blocks"])} if info.get("diff_blocks") else {}),
            "files": dict(info.get("files") or {}),
            **({"spans": spans} if spans else {}),
            **({"span_ids": span_ids} if span_ids else {}),
            **({"span_edges": {k: list(v) for k, v in info["span_edges"].items()}}
               if info.get("span_edges") else {}),
            **({"marks": marks} if marks else {}),
            **({"parts": rebased} if rebased else {}),
            **({"glue_keys": sorted(glue_keys)} if glue_keys else {}),
            **({"binder_keys": sorted([b, ln, i] for (b, ln), i in owner_keys.items())}
               if owner_keys else {}),
            "restored": True}


def _repair_glue_rows(art: dict) -> None:
    repaired = null_synthetic_part_rows(art)
    if repaired:
        art.setdefault("notes", []).append(
            "inline SASS: %d SASS row(s) pointed at generated glue and "
            "now use statement-level attribution" % repaired)


def _inline_sass_glue_keys(info: dict, art: dict, owner_keys: dict) -> list:
    """The split lines whose code is the rewriter's glue alone, as ``[base, logical line]`` keys,
    the coordinates ``build_line_to_part`` joins rows by: every image, through the split file's line
    map (as ``build_line_src`` reads it), of a marked line that holds glue (a binder's, the marker
    loop's, a shared 256-bit helper's), unless a Part on the user's text sits on that split line or a
    binder owns it (``owner_keys``). The split gives each statement of a glue line a split line of
    its own (split_emit), so a binder's expression and user code that shares the loop's line keep
    their rows. Marked lines equal original ones. Runs after the re-base, which stamps every Part
    it cannot place on the user's text synthetic."""
    from ..pipeline_rows import _is_generated_glue_text
    glue = {}
    for label, man in _restore_inline_sass_manifests(info).items():
        lines = glue.setdefault(os.path.basename(label), set())
        for blk in getattr(man, "blocks", None) or []:
            gl = getattr(blk, "glue_lines", None) or {}
            lines.update(int(ln) for ln in gl.get("lambdas") or [])
            if gl.get("loop"):
                lines.add(int(gl["loop"]))
    users = {(os.path.basename(p.get("file") or ""), p.get("logical_line") or p.get("out_line"))
             for p in art.get("parts") or [] if isinstance(p, dict) and not p.get("synthetic")
             and not _is_generated_glue_text(p.get("text"))}
    keys = {(base, lg) for base, lg, marked in _split_line_origins(art, {b for b, v in glue.items() if v})
            if marked in glue[base] and (base, lg) not in users and (base, lg) not in owner_keys}
    return sorted([b, ln] for b, ln in keys)


def _split_line_origins(art: dict, bases):
    """``(base, logical split line, marked line)`` for each physical line of each split file named in
    ``bases``, read as build_line_src reads them: the split's logical numbers, through its line map."""
    from ..splitter import logical_line_numbers
    for f in art.get("files") or []:
        base = os.path.basename(str((f or {}).get("path") or ""))
        if base not in bases:
            continue
        logical = logical_line_numbers(f.get("split_source") or "")
        lm = f.get("line_map")
        lm = list(range(1, len(logical) + 1)) if lm is None else lm
        for phys, lg in enumerate(logical, 1):
            if lg is not None and phys <= len(lm):
                yield base, lg, lm[phys - 1]


#: the op of a binder's owner Part (_binder_owner_parts)
OWNER_OP = "binder"


def _binder_owner_parts(info: dict, art: dict) -> dict:
    """One Part for each binder whose glue has split lines of its own: the binder's text in the
    block's header, ``in(y)`` or ``out(x = dst[0])`` (op ``binder``, ``binder`` its name), so the
    loads, marker stores and write-backs ptxas puts on the binder's marker and write-back lambdas
    light the argument they serve (contract §13 D7). The Parts go at the end of ``art["parts"]``,
    after the owners of an earlier restore are dropped (a memo replay's). Returns ``{(base, split
    line): Part index}`` for every split line whose Parts are all glue that names that one binder.
    Runs after the re-base, which stamps every glue Part synthetic."""
    parts = art.get("parts")
    if not isinstance(parts, list):
        return {}
    keep = len(parts)
    while keep and isinstance(parts[keep - 1], dict) and parts[keep - 1].get("op") == OWNER_OP:
        keep -= 1
    if keep < len(parts):
        del parts[keep:]
        for row in _rows(art):
            if isinstance(row.get("part"), int) and row["part"] >= keep:
                row["part"] = None
    originals = info.get("originals") or {}
    labels = {}
    for label in originals:
        labels.setdefault(os.path.basename(label), []).append(label)
    manifests = _restore_inline_sass_manifests(info)
    # each split line's marked lines (one, but #line mode can give a logical line several), and each
    # marked line's first split image, to keep owners off a block's body and its '{'; a synthetic
    # Part's own start_line is where the re-base placed it
    marked_of, first_image = {}, {}
    for base, lg, marked in _split_line_origins(art, set(labels)):
        marked_of.setdefault((base, lg), set()).add(marked)
        first_image[(base, marked)] = min(lg, first_image.get((base, marked), lg))
    on_line = {}
    for i, p in enumerate(parts):
        if isinstance(p, dict):
            on_line.setdefault((os.path.basename(p.get("file") or ""),
                                p.get("logical_line") or p.get("out_line")), []).append(i)
    owners, out, texts = {}, {}, {}
    for (base, ln), idxs in sorted(on_line.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        labs = labels.get(base) or []
        man = manifests.get(labs[0]) if len(labs) == 1 else None
        if man is None or not ln or any(not parts[i].get("synthetic") for i in idxs):
            continue
        found = {}                        # (block id, binder name) or None -> (block, binder)
        for i in idxs:
            blk = _glue_block(parts[i], man)
            b = _glue_binder(parts[i].get("text") or "", blk) if blk is not None else None
            found[None if b is None else (blk.id, b.name)] = (blk, b)
        if len(found) != 1 or None in found:
            continue
        (blk, b), = found.values()
        # No owner where rows that are no binder's land. A body line of the original, blank or not,
        # holds glue in the marked twin (the marker loop, a shared 256-bit helper and its calls) and the
        # patched body's rows or the lane guard's. The first image of the block's anchor line takes the
        # block's own rows, the reconvergence's among them (patch._rows_of): the image holding the '{',
        # or that of a brace line no binder is written on, where the rewriter may put a free piece such
        # as a static_assert. It holds no binder's glue unless a line-sensitive
        # file keeps the whole line on one image, whose binder then has no owner there.
        marked = marked_of.get((base, ln), set())
        anchor = block_anchor_line({"line": blk.line, "brace_line": blk.brace_line,
                                    "binders": {v.name: v.line for v in blk.binders}})
        if (any(blk.brace_line < m < blk.end_line for m in marked) or marked & {r.line for r in blk.body}
                or ln in (first_image.get((base, blk.line)), first_image.get((base, anchor)))):
            continue
        key = (labs[0], blk.id, b.name)
        if key not in owners:
            if labs[0] not in texts:
                original = originals[labs[0]]
                proxy = original.encode("utf-8").decode("latin-1")
                texts[labs[0]] = (original, proxy, _line_char_starts(proxy), _byte_to_char(original))
            original, proxy, starts, to_char = texts[labs[0]]
            span = _binder_span(b, blk, proxy, starts)
            if span is None:
                continue
            owners[key] = len(parts)
            parts.append(_owner_part(span, original, proxy, starts, to_char, ln,
                                     parts[idxs[0]].get("file") or base, b.name))
        out[(base, ln)] = owners[key]
    return out


def _owner_part(span, original: str, proxy: str, starts: list, to_char, line: int, file: str,
                name: str) -> dict:
    """A binder owner Part's dict: ``span`` in the latin-1 proxy (byte offsets, as the re-base works),
    stored as character offsets with clang's byte columns, like every re-based Part."""
    from ..split_nodes import Part
    s, e = span
    sl = bisect.bisect_right(starts, s)
    el = bisect.bisect_right(starts, max(e - 1, s))
    cs, ce = to_char(s), to_char(e)
    p = Part(out_line=line, op=OWNER_OP, temp="", start_off=cs, end_off=ce, start_line=sl,
             start_col=s - starts[sl - 1] + 1, end_line=el, end_col=e - starts[el - 1] + 1,
             text=original[cs:ce], op_start_off=cs, op_end_off=ce, logical_line=line,
             file=file).to_dict()
    p["binder"] = name
    return p


def attach_binder_rows(art: dict) -> int:
    """Point every row on a binder's split line that names no Part at the binder's owner Part
    (``inline_sass.binder_keys``) -> how many changed. Idempotent; a memo replay runs it again."""
    keys = {(str(b), int(ln)): int(i)
            for b, ln, i in ((art.get("inline_sass") or {}).get("binder_keys") or [])}
    n = 0
    if keys:
        for row in _rows(art):
            if row.get("part") is None and isinstance(row.get("line"), int):
                i = keys.get((os.path.basename(str(row.get("file") or "")), row["line"]))
                if i is not None:
                    row["part"] = i
                    n += 1
    return n


def mark_glue_call_frames(art: dict) -> int:
    """Mark ``glue: true`` on every call frame (any frame but a row's deepest) of ``inline_frames`` that sits on a
    glue split line (``inline_sass.glue_keys``): the marker loop's call of a binder's lambda, which is the rewriter's
    code, so the source pane's "All inlined frames" never lights a binder's row on the body line
    (webui/srcstack.js chainOf skips it) -> how many frames it marked. A frame's file matches a key's whole, so a
    library header's label (library/common.cuh) never takes a project file's key. The plain listing
    (``orig_insns``, src.hoverHighlight "plain") compiles the marked twin unsplit, so its frames name marked lines:
    a marked line is glue there when every split line it became is a glue key. Idempotent; a memo replay runs it
    again."""
    keys = {(str(b), int(ln)) for b, ln in ((art.get("inline_sass") or {}).get("glue_keys") or [])}
    if not keys:
        return 0
    images: dict = {}
    for base, lg, marked in _split_line_origins(art, {b for b, _ in keys}):
        images.setdefault((base, marked), set()).add((base, lg))
    marked_keys = {m for m, split in images.items() if split <= keys}
    n = 0
    for fn in (art.get("functions") or {}).values():
        for listing, glue in (("split_insns", keys), ("orig_insns", marked_keys)):
            for row in (fn or {}).get(listing) or []:
                for frame in ((row.get("inline_frames") or []) if isinstance(row, dict) else [])[1:]:
                    if (isinstance(frame, dict) and not frame.get("glue") and isinstance(frame.get("line"), int)
                            and (str(frame.get("file") or ""), frame["line"]) in glue):
                        frame["glue"] = True
                        n += 1
    return n


def _rows(art: dict):
    for fn in (art.get("functions") or {}).values():
        for row in (fn or {}).get("split_insns") or []:
            if isinstance(row, dict):
                yield row


def _synthetic_part_rows(art) -> list:
    """``(function, row)`` for every SASS row that names a synthetic (glue) part."""
    parts = art.get("parts") or []
    return [(fname, row) for fname, fn in (art.get("functions") or {}).items()
            for row in (fn or {}).get("split_insns") or []
            if isinstance(row.get("part"), int) and 0 <= row["part"] < len(parts)
            and parts[row["part"]].get("synthetic")]


def null_synthetic_part_rows(art) -> int:
    """Point rows at no part instead of a synthetic (glue) one -> how many changed."""
    rows = _synthetic_part_rows(art)
    for _fname, row in rows:
        row["part"] = None
    return len(rows)


def refuse_synthetic_part_rows(art) -> None:
    """Write-time invariant: no stored row names a synthetic part (glue highlights under real SASS)."""
    bad = [(fname, row.get("idx"), row["part"]) for fname, row in _synthetic_part_rows(art)]
    if bad:
        raise ValueError(
            "artifact write refused: %d SASS row(s) name synthetic (glue) parts, e.g. %s — the restore "
            "repair did not run or ran before the parts were stamped" % (len(bad), bad[:3]))


# ── a memo replay's display (the body-only edit) ────────────────────────────

def inline_sass_posted_texts(prep: dict):
    """``{label: posted text}`` for every rewritten file, or ``(None, why)``.

    With an unroll mode active the pre-pass originals are transformed text, so this fails closed.
    """
    info = prep.get("inline_sass") or {}
    originals = info.get("originals") or {}
    if not originals or not info.get("main_label"):
        return None, "no inline-SASS prepass material"
    if (prep.get("unroll1") or {}).get("enabled"):
        return None, ("an unroll build mode is active — body-only refresh is not supported with it; a full "
                      "rebuild keeps the panes exact")
    return dict(originals), None


def inline_sass_display_texts(art: dict, labels):
    """``{label: displayed text}`` matched as the restore view matches files, or ``(None, why)``."""
    files = art.get("files") or []
    out = {}
    for label in labels:
        if label == (files[0].get("path") if files and isinstance(files[0], dict) else None) or not files:
            out[label] = art.get("orig_source")
            continue
        hit = None
        for row in files:
            if not isinstance(row, dict):
                continue
            q = str(row.get("path") or "")
            if q == label or q.endswith("/" + label):
                if hit is not None:
                    return None, f"two artifact files match {label!r}"
                hit = row
        if hit is None:
            # single-file artifacts keep the main text at top level
            if len(labels) == 1:
                out[label] = art.get("orig_source")
                continue
            return None, f"no artifact file matches {label!r}"
        out[label] = hit.get("orig_source")
    return out, None


def replay_texts(prep: dict, art: dict):
    """A memo replay's posted and displayed texts -> ``(posted, shown, None)``, or ``(None, None, why)``
    when they cannot be compared."""
    posted, why = inline_sass_posted_texts(prep)
    if posted is None:
        return None, None, why
    shown, why = inline_sass_display_texts(art, sorted(posted))
    return (posted, shown, None) if shown is not None else (None, None, why)


def _copied_function(fn):
    """A replayed artifact's function record with its own dict and its own rows, which the restore
    drops and attaches again in place (_binder_owner_parts, attach_binder_rows)."""
    if not isinstance(fn, dict):
        return fn
    rows = fn.get("split_insns")
    if not isinstance(rows, (list, tuple)):
        return dict(fn)
    return dict(fn, split_insns=[dict(r) if isinstance(r, dict) else r for r in rows])


def refresh_inline_sass_display(prep: dict, art: dict):
    """Re-run the display restore of a memo-replayed artifact against this request's originals.

    A body-only ``__sass__`` edit leaves the marked twin identical, so the memo replays the previous
    build: right machine state, stale display. The caller persists the result as a normal build.
    """
    from .unroll_view import unroll1_restore_view
    # copy what the restore mutates: the replayed artifact may be shared
    art = dict(art)
    art["files"] = [dict(r) if isinstance(r, dict) else r for r in (art.get("files") or [])]
    art["parts"] = [dict(q) if isinstance(q, dict) else q for q in (art.get("parts") or [])]
    if isinstance(art.get("functions"), dict):
        art["functions"] = {name: _copied_function(fn) for name, fn in art["functions"].items()}
    art.pop("inline_sass", None)
    art.pop("source_marks", None)
    art["notes"] = [n for n in (art.get("notes") or [])
                    if not (isinstance(n, str) and n.startswith("inline SASS:"))]
    art = inline_sass_restore_view(prep, art)
    return unroll1_restore_view(prep, art)


# ── Part re-basing (docs/INLINE_SASS_CONTRACT.md §13) ────────────────────────
# Part offsets index the marked text, but the pane shows the original. Glue moves character
# offsets, so every Part at or after a block was highlighted wrong (19/47 and 11/44 measured).
# Physical lines are preserved, so each Part is found on its own line; one not in the original is
# glue and attaches to its binder or the __sass__ token.

_GLUE_NAME_RE = re.compile(r"__is(\d+)_(?:ref_)?([A-Za-z_]\w*)")
#: rewrite._gen_block's per-binder lambdas: binder k's marker, and the j-th write-back
_BINDER_HELPER_RE = re.compile(r"__is\d+_ref_(\d+)(in|inout|out|wb)\b")
#: what follows a glue name a lambda is defined under
_LAMBDA_DEF_RE = re.compile(r"\s*=\s*\[")
#: a string or character literal, whose words (an asm template, a constraint's "=r") are no binder's
_LITERAL_RE = re.compile(r"'(?:[^'\\\n]|\\.)*'" "|" r'"(?:[^"\\\n]|\\.)*"')

_WORD_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


def _line_char_starts(text: str):
    return [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]


def _byte_to_char(text: str):
    """UTF-8 byte offset -> character offset; identity on ASCII, which hides bugs until an em-dash."""
    b = text.encode("utf-8")
    if len(b) == len(text):
        return lambda off: off
    m = {}
    bi = 0
    for ci, ch in enumerate(text):
        m[bi] = ci
        bi += len(ch.encode("utf-8"))
    m[bi] = len(text)
    return lambda off: m.get(off, off)


def _balanced_paren_span(text: str, start: int, limit: int):
    """``(start, end)`` through the ``)`` matching the first ``(`` at/after ``start``, skipping literals
    and comments (a ``)`` in ``in(y = a[/* ) */ i])`` would end a binder owner's span early)."""
    i = text.find("(", start, limit)
    if i < 0:
        return None
    depth = 0
    quote = None
    j = i
    while j < limit:
        ch = text[j]
        if quote:
            if ch == "\\":
                j += 2
                continue
            if ch == quote:
                quote = None
        elif text.startswith("/*", j):
            close = text.find("*/", j + 2, limit)
            if close < 0:
                return None
            j = close + 2
            continue
        elif text.startswith("//", j):
            nl = text.find("\n", j, limit)
            if nl < 0:
                return None
            j = nl
            continue
        elif ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return (start, j + 1)
        j += 1
    return None


def _token_boundary_ok(text: str, s: int, e: int) -> bool:
    """False when ``[s, e)`` extends an identifier or number at either edge (``a[i]`` inside ``aa[i]``)."""
    if s >= e:
        return True
    if text[s] in _WORD_CHARS and s > 0 and text[s - 1] in _WORD_CHARS:
        return False
    if (text[e - 1] in _WORD_CHARS and e < len(text) and text[e] in _WORD_CHARS):
        return False
    return True


def _restore_inline_sass_manifests(info: dict) -> dict:
    """``label -> Manifest`` for every file the pre-pass rewrote: it stores each one's manifest."""
    from ..inline_sass.manifest import Manifest
    out = {}
    for man in info.get("manifests") or []:
        with contextlib.suppress(Exception):    # an unreadable manifest only loses its glue spans
            m = Manifest.from_json(man)
            out[m.file] = m
    return out


def _glue_owner_span(part: dict, manifest, orig: str, starts):
    """The original span a glue-only Part attaches to: its binder's text, else the ``__sass__`` token."""
    if manifest is None:
        return None
    block = _glue_block(part, manifest)
    if block is None:
        return None
    binder = _glue_binder(part.get("text") or "", block)
    span = _binder_span(binder, block, orig, starts) if binder is not None else None
    if span is not None:
        return span
    if 1 <= block.line <= len(starts):
        s0 = starts[block.line - 1] + max(int(block.col or 1) - 1, 0)
        if orig[s0:s0 + 8] == "__sass__":
            return (s0, s0 + 8)
        line_end = (starts[block.line] if block.line < len(starts) else len(orig))
        hit = orig.find("__sass__", starts[block.line - 1], line_end)
        if hit >= 0:
            return (hit, hit + 8)
    return None


def _binder_span(binder, block, orig: str, starts):
    """``binder``'s text in the original header (``in(y)``), in ``orig``'s offsets, or None."""
    bl, bc = getattr(binder, "line", None), getattr(binder, "col", None)
    if not (bl and bc and 1 <= bl <= len(starts)):
        return None
    limit = starts[block.end_line] if block.end_line < len(starts) else len(orig)
    return _balanced_paren_span(orig, starts[bl - 1] + bc - 1, limit)


def _glue_block(part: dict, manifest):
    m = _GLUE_NAME_RE.search(part.get("text") or "")
    block = manifest.block(int(m.group(1))) if m is not None else None
    if block is None:
        ln = part.get("start_line") or 0
        for b in manifest.blocks:
            if b.line <= ln <= b.end_line:
                return b
    return block


def _glue_binder(text: str, block):
    """A binder's own marker lambda (``__isN_ref_<k>in``, ``inout`` or ``out``) names binder k; a
    ``__isN_<name>`` spelling naming a real binder wins next (the first match can be a shared helper
    or a write-back lambda, ``__isN_ref_<j>wb``, whose body names its binder); else, in glue that names
    a helper, a binder name used as a bare word, since marker calls pass variables bare. Text that names
    no helper (the marker loop's own stores, its guard) is no binder's, whatever words it holds."""
    names = [g for g in _GLUE_NAME_RE.finditer(text)
             if not (g.start() and text[g.start() - 1] in _WORD_CHARS)]   # not inside `v__is0_ref_1in`
    if not names:
        return None
    for g in names:
        h = _BINDER_HELPER_RE.match(text, g.start())
        if h is not None:
            k = int(h.group(1))
            if h.group(2) != "wb" and k < len(block.binders):
                return block.binders[k]
            continue                      # a write-back lambda: never a binder's variable
        # a shared helper's definition (`auto __is0_st2 = [](...)`): the words of its body are its
        # parameters, never a binder
        if _LAMBDA_DEF_RE.match(text, g.end()):
            return None
        # a call-shaped spelling (__is0_st2(...)) is a shared helper lambda, never a binder's variable
        if text[g.end():g.end() + 8].lstrip()[:1] == "(":
            continue
        cand = block.binder(g.group(2))
        if cand is not None:
            return cand
    bare = _LITERAL_RE.sub(" ", text)
    for b in block.binders:
        if re.search(r"\b%s\b" % re.escape(b.name), bare):
            return b
    return None


def _rebase_inline_sass_parts(art, info):
    """Re-base every Part of a rewritten file onto the original text -> counts, or None.

    The counts are ``{exact, synthetic, skipped}``.

    Work happens in a latin-1 byte proxy so offsets match libclang's and the rewriter's; the four
    offsets convert back to characters at the end (columns stay clang byte columns). Claims, in
    order: the part's own (line, col); then token-boundary-valid occurrences on its line in marked
    order; else it is glue (``synthetic``). Afterwards ``orig_source[start_off:end_off] == text``
    for every non-synthetic Part.
    """
    parts = art.get("parts") or []
    originals = info.get("originals") or {}
    labels = [lab for lab in (info.get("files") or {}) if lab in originals]
    if not parts or not labels:
        return None
    manifests = _restore_inline_sass_manifests(info)
    by_base = {}
    for label in labels:
        by_base.setdefault(os.path.basename(label), []).append(label)
    stats = {"exact": 0, "synthetic": 0, "skipped": 0}
    for base, labs in sorted(by_base.items()):
        if len(labs) != 1:
            # two rewritten files share a basename: the owner of a part is unknowable here
            stats["skipped"] += sum(1 for p in parts if os.path.basename(p.get("file") or "") == base)
            continue
        _rebase_file(parts, base, originals[labs[0]], manifests.get(labs[0]), stats)
    return stats


def _rebase_file(parts: list, base: str, original: str, man, stats: dict) -> None:
    orig = original.encode("utf-8").decode("latin-1")
    starts = _line_char_starts(orig)
    groups = {}
    for i, p in enumerate(parts):
        if os.path.basename(p.get("file") or "") == base:
            groups.setdefault((p.get("start_line") or 0, p.get("text") or ""), []).append(i)
    for (ln, text_u), idxs in sorted(groups.items()):
        text = text_u.encode("utf-8").decode("latin-1")
        claim = _claim_starts(parts, idxs, orig, starts, ln, text)
        for i in idxs:
            start = claim.get(parts[i].get("start_off", 0))
            if start is None:
                _place_glue(parts[i], man, orig, starts, ln)
                stats["synthetic"] += 1
            else:
                _place_exact(parts[i], start, starts, ln, text)
                stats["exact"] += 1
    to_char = _byte_to_char(original)
    for idxs in groups.values():
        for i in idxs:
            for k in _OFFSET_KEYS:
                if isinstance(parts[i].get(k), int):
                    parts[i][k] = to_char(parts[i][k])


def _claim_starts(parts: list, idxs: list, orig: str, starts: list, ln: int, text: str) -> dict:
    """Marked start offset -> original start offset (None: glue) for one (line, text) group.

    Distinct marked starts claim in marked order; span twins share one claim. A part's own column
    claims first, then the remaining token-boundary-valid occurrences on its line in order.
    """
    occurrences, ws = [], 0
    if text and 1 <= ln <= len(starts):
        last = ln + text.count("\n")
        ws, we = starts[ln - 1], (starts[last] if last < len(starts) else len(orig))
        hit = orig.find(text, ws, we)
        while hit >= 0:
            if _token_boundary_ok(orig, hit, hit + len(text)):
                occurrences.append(hit)
            hit = orig.find(text, hit + 1, we)
    col_of = {}
    for i in idxs:
        col_of.setdefault(parts[i].get("start_off", 0), int(parts[i].get("start_col") or 0))
    marked = sorted(col_of)
    # a column claim is an occurrence by construction: inside the line span, the text, on token
    # boundaries
    valid = set(occurrences)
    claim, taken = {}, set()
    for mo in marked:
        pos0 = ws + col_of[mo] - 1
        if pos0 in valid and pos0 not in taken:
            claim[mo] = pos0
            taken.add(pos0)
    free = iter([o for o in occurrences if o not in taken])
    for mo in marked:
        if mo not in claim:
            claim[mo] = next(free, None)
    return claim


def _place_glue(p: dict, man, orig: str, starts: list, ln: int) -> None:
    span = _glue_owner_span(p, man, orig, starts)
    if span is None:
        anchor = starts[min(max(ln, 1), len(starts)) - 1]
        span = (anchor, anchor)      # paint nothing, never wrong chars
    s, e = span
    p["start_off"] = p["op_start_off"] = s
    p["end_off"] = p["op_end_off"] = e
    sl = bisect.bisect_right(starts, s)
    el = bisect.bisect_right(starts, max(e - 1, s))
    p["start_line"], p["end_line"] = sl, el
    p["start_col"] = s - starts[sl - 1] + 1
    p["end_col"] = e - starts[el - 1] + 1
    p["synthetic"] = True


def _place_exact(p: dict, start: int, starts: list, ln: int, text: str) -> None:
    old_start = p.get("start_off", 0)
    end = start + len(text)
    d_s = min(max(p.get("op_start_off", old_start) - old_start, 0), len(text))
    d_e = min(max(p.get("op_end_off", old_start + len(text)) - old_start, 0), len(text))
    p["start_off"], p["end_off"] = start, end
    p["op_start_off"] = start + d_s
    p["op_end_off"] = start + d_e
    p["start_line"] = ln
    p["end_line"] = ln + text.count("\n")
    p["start_col"] = start - starts[ln - 1] + 1
    p["end_col"] = end - starts[p["end_line"] - 1] + 1
    p.pop("synthetic", None)
