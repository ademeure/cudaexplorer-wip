"""Silicon-legality, uniform-register and F2FP advisories, and the plain
words added to a refusal."""
import os
import re
import sys
import threading

# Each advisory warns once per key: (status, variant_key) for legality, the arch
# for the UR range, (classes, variant_key) for F2FP. Past _WARN_CAP keys a set
# says so once and goes quiet; one lock guards the three sets.
_legality_warned: set = set()
_ur_warned: set = set()
_f2fp_warned: set = set()
_warn_lock = threading.Lock()
_WARN_CAP = 12
_CAPPED = ("__capped__", None)


def _env_flag(name):
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _quiet_row() -> bool:
    """Whether a note must leave out its row and its advice, which quotes the row's operands: while
    the request keeps nothing it sent (rsi_core.serve_mode.keep_nothing), because a log line keeps
    it. The note then names its kind and variant only."""
    from rsi_core import serve_mode
    return serve_mode.keep_nothing()


def _first_time(seen: set, key, quiet, capped=None, cap=_WARN_CAP):
    """"first" for the first key `seen` takes, "new" for a later new one, else None:
    `quiet` (the caller's QUIET variable is set), the key was said, or `cap` keys
    are in. The first key past the cap says so once when `capped` names the
    advisory: (what, result key). Callers read their variable with a literal
    `_env_flag("NAME")`, which the factory's env-closure scan resolves."""
    if quiet:
        return None
    with _warn_lock:
        if key in seen:
            return None
        if cap is None or len(seen) < cap:
            seen.add(key)
            return "first" if len(seen) == 1 else "new"
        if _CAPPED in seen:
            return None
        seen.add(_CAPPED)
    if capped:
        print(f"sass_assemble: >{cap} distinct {capped[0]} warnings; further ones suppressed (results "
              f"still carry {capped[1]!r})", file=sys.stderr)
    return None


def _refuse_policy(allow_illegal, strict_legality):
    """Refuse unless told otherwise. Explicit kwargs beat the environment,
    `allow_illegal` beats legacy `strict_legality`; both env vars set means refuse."""
    if allow_illegal is not None:
        return not bool(allow_illegal)
    if strict_legality is not None:
        return bool(strict_legality)
    return not _env_flag("SASS_ASSEMBLE_ALLOW_ILLEGAL") or _env_flag("SASS_ASSEMBLE_STRICT_LEGALITY")


def _operand_rules():
    """`sass_legality.operand_advisory`, or the refusal text saying why the
    rules cannot run."""
    try:
        import sass_legality as SL
    except ImportError as e:
        why = f"sass_legality is not importable ({e})"
    else:
        if getattr(SL, "operand_advisory", None) is not None:
            return SL.operand_advisory
        why = (f"{getattr(SL, '__file__', 'sass_legality')} has no operand_advisory "
               f"(it predates the operand-value rules)")
    return (f"the silicon-legality rules are unavailable: {why}, so no row is known safe. Ship "
            f"sass_legality.py (stdlib-only) beside sass_assemble.py, from the same checkout "
            f"({os.path.dirname(os.path.abspath(__file__))}). Deliberately building without the layer? "
            f"legality=None, or allow_illegal=True / SASS_ASSEMBLE_ALLOW_ILLEGAL=1 to keep the bytes.")


def _warn_legality_unavailable(why):
    if _first_time(_legality_warned, ("__unavailable__", None), _env_flag("SASS_LEGALITY_QUIET"), cap=None):
        print(f"sass_assemble: {why} Bytes returned unchecked (allow_illegal).",
              file=sys.stderr)


def _illegal_msg(adv, text):
    ec = adv.get("error_class")
    if adv.get("rule"):
        return (f"REFUSED {text.strip()}: {adv.get('advice')} — the assembler does not return an encoding "
                f"known to fault or misread on silicon (rule {adv['rule']}, sass_legality.OPERAND_RULES). Deliberately "
                f"building it (census/probe)? allow_illegal=True or SASS_ASSEMBLE_ALLOW_ILLEGAL=1.")
    return (f"REFUSED {text.strip()}: {adv.get('advice')}{' [' + str(ec) + ']' if ec else ''} — the "
            f"assembler does not return an encoding measured illegal.  Deliberately building it "
            f"(census/probe)? allow_illegal=True or SASS_ASSEMBLE_ALLOW_ILLEGAL=1.  NOTE: this check is "
            f"TEXT-KEYED and does not see control-word-dependent illegality (sass_legality.KNOWN_GAPS).")


def _legality_warn(adv, text):
    """One stderr line per distinct (status, variant), capped."""
    said = _first_time(_legality_warned, (adv.get("status"), adv.get("variant_key")),
                       _env_flag("SASS_LEGALITY_QUIET"), ("SM-legality", "sm_legality"))
    if said is None:
        return
    tail = (". The assembler returned bytes. A valid encoding alone does not establish "
            "hardware legality. See docs/assembler.md." if said == "first" else "")
    row = "a row" if _quiet_row() else f"{text.strip()} — {adv.get('advice')}"
    print(f"sass_assemble: SM-LEGALITY [{adv.get('status')}] "
          f"{adv.get('variant_key')}: {row}{tail}",
          file=sys.stderr)


# UR0..UR254 encode on sm_100a+ and nvdisasm renders them, but only UR0..UR79
# exist on silicon; the rest fault at execution. sass_legality's uniform-register-file
# rule refuses them, and this advisory names the registers on the result a probe
# builds with allow_illegal.
_UR_TOK_RE = re.compile(r"\bUR(\d+)\b")
_UR_SILICON_MAX = 80              # UR0..UR79 usable; measured, see the doc
_UR_MEASURED_ON = ("sm_100a", "sm_103a", "sm_120a")


def _ur_silicon(text, arch=None):
    """Advisory for a UR index past the measured silicon limit, or None."""
    over = sorted({int(m.group(1)) for m in _UR_TOK_RE.finditer(text or "")
                   if int(m.group(1)) >= _UR_SILICON_MAX})
    if not over:
        return None
    key = (arch or "").lower().replace("_", "").replace("sm", "sm_")
    measured = any(key == a.replace("_", "").replace("sm", "sm_")
                   for a in _UR_MEASURED_ON)
    where = ("measured on this arch" if measured else
             f"measured on {', '.join(_UR_MEASURED_ON)}; {arch or 'this arch'} "
             f"was not tested, and shares their 8-bit UR field")
    return {
        "registers": over,
        "usable_max": _UR_SILICON_MAX - 1,
        "arch": arch,
        "measured_on": list(_UR_MEASURED_ON),
        "fatal": False,
        "advice": (
            f"UR{over[0]} is encodable and nvdisasm renders it, but only UR0..UR{_UR_SILICON_MAX - 1} exist "
            f"on silicon: UR{_UR_SILICON_MAX}..UR254 raise CUDA_ERROR_ILLEGAL_INSTRUCTION when the kernel "
            f"runs ({where})"),
    }


def _ur_warn(adv, text):
    if _first_time(_ur_warned, adv.get("arch"), _env_flag("SASS_LEGALITY_QUIET")):
        row = "a row past UR79" if _quiet_row() else f"{text.strip()} — {adv['advice']}"
        print(f"sass_assemble: UR-RANGE {row}; bytes "
              f"returned anyway. See docs/assembler.md before using this encoding.",
              file=sys.stderr)


_F2FP_LAYERS: list = []           # [tools/f2fp/layers] once it imported


def _f2fp_layers_module():
    """tools/f2fp/layers, imported once; None while it cannot be, retried on the
    next call (each try prepends tools/f2fp to sys.path, so only until it loads)."""
    if not _F2FP_LAYERS:
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "f2fp"))
            import layers
            _F2FP_LAYERS.append(layers)
        except Exception:                         # pragma: no cover - defensive
            return None
    return _F2FP_LAYERS[0]


def _f2fp_warn(advice, vk, text):
    """One loud stderr line per distinct (class-set, variant), capped."""
    if _first_time(_f2fp_warned, (advice.split("]", 1)[0], vk), _env_flag("F2FP_LAYERS_QUIET"),
                   ("F2FP layer", "f2fp_layers")):
        row = "a row" if _quiet_row() else f"{text.strip()} — {advice}"
        print(f"sass_assemble: F2FP-LAYERS {vk}: {row}",
              file=sys.stderr)


def _f2fp_error_note(idx, text):
    """The ILLEGAL paragraph appended to an assemble failure, or ''. It names
    the nearest measured-legal combinations and never invents one."""
    # no index, no note: asking the loader first re-tried a failing import (one more sys.path entry)
    # on every failed assemble
    layers = _f2fp_layers_module() if idx is not None else None
    if layers is None:
        return ""
    try:
        adv = layers.advise_text(idx, text)
    except Exception:                             # pragma: no cover - defensive
        return ""
    if not adv or adv.get("legal"):
        return ""
    return "\n  " + adv["advice"]


_NO_WRITER_RE = re.compile(r"^([^:]*): (?:dedup-retry: )?no writer for missing token '([^']+)'$")
_SIGIL_WORDS = {"cNOT": "the `!` (negation)", "cNEG": "the `-` (negation)",
                "cABS": "the `|...|` (absolute value)", "cINV": "the `~` (inversion)"}


def _no_writer_note(reasons):
    """Plain words appended to a "could not assemble" refusal when candidates
    have no field that writes an operand prefix the text holds (`!UPT`), or ''."""
    by_tok = {}
    for why in reasons or []:
        m = _NO_WRITER_RE.match(why) if isinstance(why, str) else None
        if m is not None and m.group(2) in _SIGIL_WORDS:
            by_tok.setdefault(m.group(2), set()).add(m.group(1))
    if not by_tok:
        return ""
    what = " and ".join(f"{len(vks)} of them {'has' if len(vks) == 1 else 'have'} no field that "
                        f"writes {_SIGIL_WORDS[t]} where the text puts it"
                        for t, vks in by_tok.items())
    return (f": none of them encodes this text as written; {what}."
            "\nnext step: write the instruction as nvdisasm prints it, every operand "
            "included (null ones such as RZ, URZ, PT and UPT too).")


_ZERO_CANDIDATES = "(0 candidate variants tried)"
_MNEMONIC_RE = re.compile(r"^\s*(?:@!?U?P(?:T|\d+)\s+)?([A-Za-z_][A-Za-z0-9_]*)")


def _unknown_mnemonic_note(error, text, base_names, arch):
    """Plain words for a zero-candidate refusal whose mnemonic this schema
    lacks (a typo, lower case), with the closest names; '' otherwise."""
    m = _MNEMONIC_RE.match(text or "")
    if _ZERO_CANDIDATES not in (error or "") or m is None:
        return ""
    op = m.group(1)
    names = set(base_names or ())
    if not names or op in names:
        return ""
    import difflib
    where = f" on {arch}" if arch else ""
    first = f": no instruction is spelled {op!r}{where}"
    if op.upper() in names:
        first += f" (mnemonics are upper case: {op.upper()})"
    else:
        close = difflib.get_close_matches(op.upper(), sorted(names), n=3, cutoff=0.6)
        if close:
            first += "; the closest are " + ", ".join(close)
    return (first + ".\nnext step: take the mnemonic from the SASS ISA Viewer's instruction "
            "list for this SM, or copy the line as nvdisasm prints it.")
