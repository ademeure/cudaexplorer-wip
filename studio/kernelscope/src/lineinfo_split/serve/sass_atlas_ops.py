"""Read-only SASS Instruction Atlas and ISA Skim endpoints for KernelScope.

Exposes the packaged SASS atlas chapters (``/api/sass_atlas.md`` and
``POST /api/sass_atlas``) and the sub-millisecond ``sass-isa/isa-skim@1``
index/family/op/diff/search queries (``/api/isa_skim`` and
``POST /api/isa_skim``) via the declared ``kerneltools.guides`` surface.

Copyright (c) 2026 Aroun Demeure.
"""
from __future__ import annotations

from typing import Optional, Tuple

from kerneltools import guides

from .validate import _OpConfig, refuse

SASS_ATLAS_KEYS = frozenset({"chapter", "recipe", "arch", "format"})
ISA_SKIM_KEYS = frozenset({
    "kind", "op", "family", "search", "diff", "line", "producer",
    "consumer", "recipe", "intent", "arch", "arch_b", "all_arches", "format",
})
_FORMATS = ("markdown", "json")


def _bad(error: str, op: str) -> Tuple[int, dict]:
    return refuse(
        400,
        "request",
        "bad_request",
        error,
        hint=f'help {{topic: "keys", tool: "{op}"}} names the accepted keys',
    )


#: the longest string key: a SASS line, a recipe name or a search is far shorter, and these ops run in the serve
#: process on public pages, where the work grows with the text
_MAX_KEY_CHARS = 512


def _str_opt(val: object, field: str, op: str) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    if val is None:
        return None, None
    if not isinstance(val, str):
        return None, _bad(f"'{field}' must be a string, got {type(val).__name__}", op)
    if len(val) > _MAX_KEY_CHARS:
        return None, _bad(f"'{field}' is {len(val)} characters, over {_MAX_KEY_CHARS}", op)
    s = val.strip()
    return (s if s else None), None


def _format_of(body: dict, default: str, op: str) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """The reply's format; a refusal names a value only when it is a short string, never a copy of a long one."""
    fmt = body.get("format", default)
    if isinstance(fmt, str) and fmt in _FORMATS:
        return fmt, None
    got = repr(fmt) if isinstance(fmt, str) and len(fmt) <= 32 else f"a {type(fmt).__name__}"
    return None, _bad(f"'format' must be one of {', '.join(_FORMATS)}, got {got}", op)


def _parse_diff(raw_diff: object, arch: Optional[str], arch_b: Optional[str]) -> Optional[Tuple[str, str]]:
    if raw_diff is None and arch_b is None:
        return None
    if raw_diff is not None:
        if isinstance(raw_diff, str) and len(raw_diff) > _MAX_KEY_CHARS:
            raise ValueError(f"'diff' is {len(raw_diff)} characters, over {_MAX_KEY_CHARS}")
        if isinstance(raw_diff, str):
            parts = [p.strip() for p in raw_diff.replace(",", " ").split() if p.strip()]
        elif isinstance(raw_diff, (list, tuple)) and len(raw_diff) <= 2 \
                and all(isinstance(p, str) and len(p) <= _MAX_KEY_CHARS for p in raw_diff):
            parts = [p.strip() for p in raw_diff if p.strip()]
        else:
            raise ValueError("'diff' must be a two-arch pair or string")
        if len(parts) != 2:
            raise ValueError("'diff' needs two architectures, e.g. ['sm_89', 'sm_120a']")
        return (parts[0], parts[1])
    if not arch or not arch_b:
        raise ValueError("'diff' with 'arch_b' also needs 'arch'")
    return (arch, arch_b)


def _op_sass_atlas(_cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Read the SASS Instruction Atlas overview, startup card, recipes, or per-arch cheat sheet."""
    fmt, err = _format_of(body, "markdown", "sass_atlas")
    if err is not None:
        return err
    chapter, err = _str_opt(body.get("chapter"), "chapter", "sass_atlas")
    if err is not None:
        return err
    recipe, err = _str_opt(body.get("recipe"), "recipe", "sass_atlas")
    if err is not None:
        return err
    arch, err = _str_opt(body.get("arch"), "arch", "sass_atlas")
    if err is not None:
        return err
    if recipe is not None and chapter is not None:
        return _bad("send either 'chapter' or 'recipe', not both", "sass_atlas")

    chapters_meta = [
        {"slug": slug, "title": title, "aliases": list(aliases)}
        for slug, title, aliases in guides.sass_atlas_chapters()
    ]
    try:
        if recipe is not None:
            rkey = None if recipe.lower() in ("index", "all", "list") else recipe
            res = guides.isa_skim_query(recipe=rkey or "list", arch=arch)
            return 200, {
                "ok": True,
                "chapter": f"recipe:{rkey or 'index'}",
                "arch": res.get("arch") or arch or "sm_120a",
                "chapters": chapters_meta,
                **res,
                "markdown": guides.isa_skim_markdown(res),
            }
        if chapter and chapter.lower() in ("startup", "start", "card", "startup_card"):
            resolved = "startup"
            text = guides.sass_atlas_chapter(f"startup:{arch}" if arch else "startup")
        elif chapter and chapter.lower() in ("cheat_sheet", "cheatsheet", "cheat", "pair", "ref"):
            resolved = "cheat_sheet"
            text = guides.sass_atlas_cheat_sheet(arch)
        elif chapter and chapter.lower() in ("arch_guide", "guide"):
            arch_l = (arch or "").lower()
            if arch_l.startswith(("sm_100", "sm_103")):
                gname = "sm100a"
            elif arch_l.startswith("sm_120") or not arch_l:
                gname = "sm120"
            else:
                gname = "sass"
            resolved = gname
            text = guides.text(gname)
        elif chapter and chapter.lower() in ("sm120", "sm_120", "sm_120a"):
            resolved = "sm120"
            text = guides.text("sm120")
        elif chapter and chapter.lower() in ("sm100a", "sm_100a", "sm_100", "sm103a", "sm_103a", "sm_103"):
            resolved = "sm100a"
            text = guides.text("sm100a")
        elif chapter and chapter.lower() == "b200":
            resolved = "b200"
            text = guides.text("b200")
        elif chapter and chapter.lower() == "sass":
            resolved = "sass"
            text = guides.text("sass")
        else:
            resolved = chapter or "00_index"
            text = guides.sass_atlas_chapter(chapter)
    except (KeyError, ValueError) as exc:
        return _bad(str(exc), "sass_atlas")

    return 200, {
        "ok": True,
        "chapter": resolved,
        "arch": arch or "sm_120a",
        "chapters": chapters_meta,
        "markdown": text,
    }


_VALID_KINDS = frozenset({"index", "family", "op", "diff", "search", "line", "pair", "recipe", "startup"})


def _op_isa_skim(_cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Query the packaged `sass-isa/isa-skim@2` digest by index, family, op, line, pair, recipe, startup, diff, or search."""
    fmt, err = _format_of(body, "json", "isa_skim")
    if err is not None:
        return err
    kind, err = _str_opt(body.get("kind"), "kind", "isa_skim")
    if err is not None:
        return err
    op_name, err = _str_opt(body.get("op"), "op", "isa_skim")
    if err is not None:
        return err
    family, err = _str_opt(body.get("family"), "family", "isa_skim")
    if err is not None:
        return err
    search, err = _str_opt(body.get("search"), "search", "isa_skim")
    if err is not None:
        return err
    line, err = _str_opt(body.get("line"), "line", "isa_skim")
    if err is not None:
        return err
    producer, err = _str_opt(body.get("producer"), "producer", "isa_skim")
    if err is not None:
        return err
    consumer, err = _str_opt(body.get("consumer"), "consumer", "isa_skim")
    if err is not None:
        return err
    recipe, err = _str_opt(body.get("recipe"), "recipe", "isa_skim")
    if err is not None:
        return err
    intent, err = _str_opt(body.get("intent"), "intent", "isa_skim")
    if err is not None:
        return err
    arch, err = _str_opt(body.get("arch"), "arch", "isa_skim")
    if err is not None:
        return err
    arch_b, err = _str_opt(body.get("arch_b"), "arch_b", "isa_skim")
    if err is not None:
        return err
    all_arches = body.get("all_arches")
    if all_arches is None:          # like every other optional key, null is absent
        all_arches = False
    if not isinstance(all_arches, bool):
        return _bad(f"'all_arches' must be a boolean, got a {type(all_arches).__name__}", "isa_skim")

    try:
        diff_pair = _parse_diff(body.get("diff"), arch, arch_b)
        if kind is not None:
            kl = kind.lower()
            if kl not in _VALID_KINDS:
                raise ValueError(
                    f"unknown kind {kind!r}; expected one of index, family, op, line, pair, recipe, startup, diff, search"
                )
            if kl == "startup":
                res = {
                    "schema": "sass-isa/isa-skim@2",
                    "kind": "startup",
                    "arch": arch or "sm_120a",
                    "markdown": guides.sass_atlas_chapter(f"startup:{arch}" if arch else "startup"),
                }
            elif kl == "index":
                res = guides.isa_skim_query(arch=arch, all_arches=all_arches)
            elif kl == "op":
                if not op_name:
                    raise ValueError("'kind': 'op' requires 'op'")
                res = guides.isa_skim_query(op=op_name, arch=arch, all_arches=all_arches)
            elif kl == "family":
                if not family:
                    raise ValueError("'kind': 'family' requires 'family'")
                res = guides.isa_skim_query(family=family, arch=arch, all_arches=all_arches)
            elif kl == "line":
                if not line:
                    raise ValueError("'kind': 'line' requires 'line'")
                res = guides.isa_skim_query(line=line, arch=arch)
            elif kl == "pair":
                if not producer or not consumer:
                    raise ValueError("'kind': 'pair' requires both 'producer' and 'consumer'")
                res = guides.isa_skim_query(producer=producer, consumer=consumer, arch=arch)
            elif kl == "recipe":
                rkey = None if (recipe or "").lower() in ("", "index", "all", "list") else recipe
                res = guides.isa_skim_query(recipe=rkey or "list", arch=arch)
            elif kl == "search":
                if not search:
                    raise ValueError("'kind': 'search' requires 'search'")
                res = guides.isa_skim_query(search=search, intent=intent, arch=arch, all_arches=all_arches)
            else:
                if not diff_pair:
                    raise ValueError("'kind': 'diff' requires 'diff' or ('arch' + 'arch_b')")
                res = guides.isa_skim_query(diff=diff_pair, arch=arch, all_arches=all_arches)
        else:
            res = guides.isa_skim_query(
                op=op_name,
                family=family,
                search=search,
                diff=diff_pair,
                line=line,
                producer=producer,
                consumer=consumer,
                recipe=recipe,
                intent=intent,
                arch=arch,
                all_arches=all_arches,
            )
    except (KeyError, ValueError) as exc:
        return _bad(str(exc), "isa_skim")

    payload = {"ok": True, **res}
    if fmt == "markdown" and "markdown" not in payload:
        payload["markdown"] = guides.isa_skim_markdown(res)
    return 200, payload


def _reject_unknown_query(q: dict, allowed: frozenset, op: str) -> Optional[Tuple[int, dict]]:
    extra = sorted(set(q) - allowed)
    if extra:
        return _bad(f"unknown query key(s): {', '.join(extra)}", op)
    return None


def sass_atlas_get(handler) -> None:
    """Serve ``GET /api/sass_atlas.md`` (markdown by default, or ``?format=json``)."""
    q = handler._query()
    bad = _reject_unknown_query(q, SASS_ATLAS_KEYS, "sass_atlas")
    if bad is not None:
        handler._send_json(*bad)
        return
    one = lambda k, default=None: (q.get(k) or [default])[0]  # noqa: E731
    body = {}
    if one("chapter"):
        body["chapter"] = one("chapter")
    if one("recipe"):
        body["recipe"] = one("recipe")
    if one("arch"):
        body["arch"] = one("arch")
    fmt = one("format", "markdown")
    body["format"] = fmt
    code, payload = _op_sass_atlas(None, body)  # type: ignore[arg-type]
    if code == 200 and fmt == "markdown":
        handler._send_bytes(payload["markdown"].encode("utf-8"), "text/markdown; charset=utf-8")
        return
    handler._send_json(code, payload)


def isa_skim_get(handler) -> None:
    """Serve ``GET /api/isa_skim`` (JSON by default, or ``?format=markdown``)."""
    q = handler._query()
    bad = _reject_unknown_query(q, ISA_SKIM_KEYS, "isa_skim")
    if bad is not None:
        handler._send_json(*bad)
        return
    one = lambda k, default=None: (q.get(k) or [default])[0]  # noqa: E731
    body = {}
    for k in ("kind", "op", "family", "search", "diff", "line", "producer", "consumer", "recipe", "intent", "arch", "arch_b"):
        v = one(k)
        if v is not None:
            body[k] = v
    raw_all = one("all_arches")
    if raw_all is not None:
        rl = raw_all.strip().lower()
        if rl in ("1", "true", "yes"):
            body["all_arches"] = True
        elif rl in ("0", "false", "no", ""):
            body["all_arches"] = False
        else:
            handler._send_json(*_bad("'all_arches' must be a boolean: 1, true, yes, 0, false or no", "isa_skim"))
            return
    fmt = one("format", "json")
    body["format"] = fmt
    code, payload = _op_isa_skim(None, body)  # type: ignore[arg-type]
    if code == 200 and fmt == "markdown":
        handler._send_bytes(payload["markdown"].encode("utf-8"), "text/markdown; charset=utf-8")
        return
    handler._send_json(code, payload)
