"""Read and write editable instruction text."""

from __future__ import annotations

import ctrl_fields

import roundtrip as RT

import schema_decode as SD

from roundtrip import _op_parse, _op_render, _simple_ops

def _ops_text(ic, variant):
    return " ".join(_op_render(k, (ic >> st) & ((1 << ln) - 1), ln, sg)
                    for (k, st, ln, sg) in _simple_ops(variant))

def _apply_ops(ic, variant, ops_field):
    original = ic
    edited_mask = edited_value = 0
    for (k, st, ln, sg), tok in zip(_simple_ops(variant), ops_field.split()):
        try:
            v = _op_parse(k, tok, ln, sg)
        except (ValueError, IndexError):
            continue  # malformed token (human typo) -> keep the payload's value
        mask = ((1 << ln) - 1) << st
        value = (v << st) & mask
        if value == original & mask:
            continue  # an unedited alias must not overwrite a changed owner
        overlap = mask & edited_mask
        if (value ^ edited_value) & overlap:
            raise ValueError("conflicting operand edits overlap the same instruction bits")
        edited_value = (edited_value & ~mask) | value
        edited_mask |= mask
    return (original & ~edited_mask) | edited_value

def _group_windows(g):
    if g.get("bits"):
        return [(st, ln) for st, ln in g["bits"] if st is not None and ln]
    if g.get("len"):
        return [(g.get("start", 0), g["len"])]
    return []

def _editable_mods(variant):
    """(type, sort-bit, obj, inverse-table) per editable modifier in bit order:
    'g' a modifier group ({token: value} over unique non-reserved tokens), 'f' a flag."""
    items = []
    for g in (variant.get("modifier_groups") or []):
        wins = _group_windows(g)
        vals = g.get("values") or {}
        if not wins or not vals:
            continue
        seen, inv = set(), {}
        for vs, tok in vals.items():
            if not tok or SD.SUPPRESSED_MOD_VALUES.match(tok):
                continue
            if tok in seen:
                inv.pop(tok, None)        # non-unique token -> not invertible
            else:
                seen.add(tok)
                inv[tok] = int(vs)
        items.append(("g", wins[0][0], g, inv))
    for f in (variant.get("flags") or []):
        if f.get("bit") is not None and f.get("name"):
            items.append(("f", f["bit"], f, None))
    items.sort(key=lambda x: x[1])
    return items

def _mod_token(item, ic):
    typ, bit, obj, _inv = item
    if typ == "f":
        return obj["name"] if (ic >> bit) & 1 else "-"
    tok = (obj.get("values") or {}).get(str(SD.read_windows(ic, _group_windows(obj)))) or ""
    return tok if (tok and not SD.SUPPRESSED_MOD_VALUES.match(tok)) else "-"

def _mods_text(ic, variant):
    return " ".join(_mod_token(it, ic) for it in _editable_mods(variant))

def _apply_mods(ic, variant, mods_field):
    items = _editable_mods(variant)
    # canonical tokens from the original ic, so re-encoding one overlapping
    # modifier does not make a neighbour look edited
    canon = [_mod_token(it, ic) for it in items]
    for it, tok, c in zip(items, mods_field.split(), canon):
        if tok == c:
            continue                      # unedited -> keep payload's value
        typ, bit, obj, inv = it
        if typ == "f":
            if tok == "-":
                ic &= ~(1 << bit)
            elif tok == obj["name"]:
                ic |= (1 << bit)
        elif inv and tok in inv:
            ic = SD.write_windows(ic, _group_windows(obj), inv[tok])
        # unknown token -> skip (keep payload)
    return ic

def _addr_subs(variant):
    # bits a simple operand already claims (re-encoded first via `ops:`) are skipped
    used = set()
    for (_k, st, ln, _sg) in _simple_ops(variant):
        used |= set(range(st, st + ln))
    out = []
    for oi, o in enumerate(variant.get("operands") or []):
        for si, su in enumerate(o.get("sub_operands") or []):
            bits = su.get("bits") or []
            if not (len(bits) == 1 and isinstance(bits[0], list) and len(bits[0]) == 2):
                continue
            kind = su.get("kind")
            role = su.get("role") or kind or "?"
            st, ln = bits[0]
            span = set(range(st, st + ln))
            if span & used:                # overlaps an already-exposed field -> skip
                continue
            if kind in ("R", "UR"):
                out.append((oi, si, role, kind, st, ln, False))     # reg: invertible
            elif kind in ("I", "II") and not su.get("value_offset") \
                    and su.get("imm_scale", 1) in (1, None) \
                    and not su.get("value_table") and not su.get("signed_short"):
                out.append((oi, si, role, kind, st, ln, bool(su.get("imm_signed", True))))
            else:
                continue
            used |= span                   # claim it so a later sub can't collide
    return out

def _addr_text(ic, variant):
    return " ".join(f"{role}={_op_render(kind, (ic >> st) & ((1 << ln) - 1), ln, sg)}"
                    for (_oi, _si, role, kind, st, ln, sg) in _addr_subs(variant))

def _apply_addr(ic, variant, addr_field):
    subs = _addr_subs(variant)
    # by position, not role: a variant can repeat a role across two operands
    toks = addr_field.split()
    for (_oi, _si, role, kind, st, ln, sg), tok in zip(subs, toks):
        val = tok.split("=", 1)[1] if "=" in tok else tok
        canon = _op_render(kind, (ic >> st) & ((1 << ln) - 1), ln, sg)
        if val == canon:
            continue                       # unedited -> keep payload
        try:
            v = _op_parse(kind, val, ln, sg)
        except (ValueError, IndexError):
            continue
        mask = ((1 << ln) - 1) << st
        ic = (ic & ~mask) | ((v & ((1 << ln) - 1)) << st)
    return ic

_EDIT_FIELDS = (("ops:", _ops_text, _apply_ops), ("mods:", _mods_text, _apply_mods),
                ("addr:", _addr_text, _apply_addr))

def text_line(ic: int, vk, sass: str, templates: dict, variant=None) -> str:
    tval = templates.get(vk, (0, 0))[0] if vk else 0
    payload = (ic ^ tval) & RT.NONMETA_MASK
    line = f"{sass} ;; {ctrl_fields.format_sched(ic)} ;; {vk or '-'} {payload:x}"
    for tag, render, _apply in (_EDIT_FIELDS if variant is not None else ()):
        body = render(ic, variant)
        if body:
            line += f" ;; {tag} {body}"
    return line

def parse_text_line(line: str, templates: dict, variants=None) -> int:
    parts = line.split(";;")
    sched = parts[1] if len(parts) > 1 else ""
    body = (parts[2].split() if len(parts) > 2 else [])
    vk = body[0] if body else "-"
    vk = "" if vk == "-" else vk
    payload = int(body[1], 16) if len(body) > 1 else 0
    tval = templates.get(vk, (0, 0))[0] if vk else 0
    ic = (((tval & RT.NONMETA_MASK) ^ payload) | ctrl_fields.parse_sched(sched)) & RT.MASK128
    variant = variants.get(vk) if variants and vk else None
    for p in (parts[3:] if variant is not None else ()):
        for tag, _render, apply in _EDIT_FIELDS:
            if tag in p:
                ic = apply(ic, variant, p.split(tag, 1)[1].strip())
                break
    return ic

def _read_text_file(path):
    """(templates {vk: (val, 0)} from the `#T` lines, [instruction lines])."""
    tmpl, lines = {}, []
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln.startswith("#T "):
                _, vk, hexv = ln.split(None, 2)
                tmpl[vk] = (int(hexv, 16), 0)
            elif ln.strip() and not ln.startswith("#"):
                lines.append(ln)
    return tmpl, lines

def assemble_text(schema_path, in_path, out_path=None):
    """Editable text -> raw bytes, honoring scheduling, `ops:`, `mods:` and
    `addr:` edits."""
    variants = RT.read_schema(schema_path).get("variants", {})
    tmpl, lines = _read_text_file(in_path)
    RT.write_words(in_path, out_path, [parse_text_line(ln, tmpl, variants) for ln in lines])
    return 0
