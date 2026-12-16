"""Per-form facts for the ISA atlas: the glossary, operand spellings and their
register reads, operand modifiers, encodings, scheduling and PTX links."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import os
import re
import sys
import threading
import weakref

import schema_decode as SD
from rsi_core import ctrl, identity
from rsi_core.sass_text import split_operands
from sass_assemble_advice import _UR_MEASURED_ON, _UR_SILICON_MAX
from sass_assemble_text import _clause_holds

_HERE = os.path.dirname(os.path.abspath(__file__))


# Bump when what a document says changes; docs/ISA_ATLAS.md lists each version.
ENGINE_VERSION = 25
GLOSSARY_PATH = os.path.join(_HERE, "isa_atlas_glossary.json")


# Per-head cap on listed corpus PTX links; `corpus_n` counts them all.
CORPUS_LINK_CAP = 64

_RESERVED_RE = re.compile(r"^(\?\?\?\d*|INVALID\d*|UNKNOWN\d*)$")

# The control word's (name, start bit, width) as rsi_core.ctrl lays it out, under the
# names the atlas pages use; the reuse hint bits follow it.
CONTROL_FIELDS = tuple((name, *ctrl.CTRL_FIELDS[field]) for name, field in (
    ("stall", "stall"), ("yield", "yield"), ("wrtdb", "wbar"), ("readb", "rbar"),
    ("watdb", "wait")))
CONTROL_REUSE = ctrl.CTRL_FIELDS["reuse"]
CONTROL_TEXT = {
    "stall": ("stall count", "cycles the warp waits before its next instruction issues (0-15)"),
    "yield": ("yield", "raw 0 prints Y: the warp may yield to another after this instruction; "
                       "raw 1 keeps issuing. Raw 1 cannot be encoded with stall 0 or 12-15"),
    "wrtdb": ("write scoreboard", "the scoreboard (0-5) this instruction releases when its result "
                                  "is written; 7 = none"),
    "readb": ("read scoreboard", "the scoreboard (0-5) released once its sources have been read; 7 = none"),
    "watdb": ("wait mask", "one bit per scoreboard 0-5: the instruction waits for each set one "
                           "before it issues"),
    "reuse": ("operand reuse", "the operand reuse cache, one bit per source slot; the decoder "
                               "prints .reuse only with raw yield 1"),
    "unused": ("unused", "no field"),
}


def is_reserved(tok: str) -> bool:
    return bool(_RESERVED_RE.match(tok or ""))


def read_json(path: "str | None"):
    """A JSON file, gzipped or not; None when absent."""
    if not path:
        return None
    for p in (path, path + ".gz") if not path.endswith(".gz") else (path,):
        if os.path.isfile(p):
            opener = gzip.open if p.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8") as fh:
                return json.load(fh)
    return None


def load_glossary(path: str = GLOSSARY_PATH) -> dict:
    g = read_json(path) or {}
    for key in ("classes", "tokens", "opcodes", "kinds"):
        g.setdefault(key, {})
    g.setdefault("patterns", [])
    g["_compiled"] = [(re.compile(p["re"]), p) for p in g["patterns"]]
    return g


def token_info(g: dict, mnemonic: str, tok: str) -> dict:
    """Curated meaning of a token (opcode-specific, global, then pattern); {} when none."""
    t = g["tokens"].get(f"{mnemonic}.{tok}") or g["tokens"].get(tok)
    if t:
        return t
    for rx, p in g["_compiled"]:
        if rx.match(tok):
            return {"class": p.get("class"), "text": p.get("text", ""),
                    "pattern": True}
    return {}


def token_class(g: dict, mnemonic: str, tok: str) -> "str | None":
    return token_info(g, mnemonic, tok).get("class")


_REG_TOKEN = re.compile(r"\b(UR|UP|R|P)(\d+)\b")
_ANY_REG = re.compile(r"\b(UR|UP|R|P)(\d+|Z|T)\b")
_PRED_FILE = re.compile(r"\b(U?)PR\b")      # R2P/P2R's whole predicate file


def _split_head(text: str):
    """'@P0 IMAD.U32 R1, R2 ;' -> (guard, head, operands text)."""
    t = text.strip().rstrip(";").strip()
    guard = ""
    m = re.match(r"^(@!?U?P(?:\d+|T))\s+", t)
    if m:
        guard, t = m.group(1), t[m.end():]
    parts = t.split(None, 1)
    return guard, parts[0] if parts else "", parts[1] if len(parts) > 1 else ""


_KIND_TEMPLATES = {
    "RI": "[R{r}+0x10]", "RURI": "[R{r}+UR{u}+0x10]", "URI": "[UR{u}+0x10]",
    "RUR": "[R{r}+UR{u}]", "[RUR]": "[R{r}+UR{u}]",
    "desc[UR][RI]": "desc[UR{u}][R{r}.64+0x10]", "desc[UR][R]": "desc[UR{u}][R{r}.64]",
    "desc[UR]": "desc[UR{u}]", "gdesc[UR]": "gdesc[UR{u}]", "idesc[UR]": "idesc[UR{u}]",
    "tmem[UR]": "tmem[UR{u}]", "tmem[URI]": "tmem[UR{u}+0x10]",
    "c[I][I]": "c[0x0][0x10]", "c[I][RI]": "c[0x0][R{r}+0x10]",
    "c[I][URI]": "c[0x0][UR{u}+0x10]", "cx[UR][I]": "cx[UR{u}][0x10]",
    "cx[UR][RI]": "cx[UR{u}][R{r}+0x10]",
    "a[I]": "a[0x10]", "a[RI]": "a[R{r}+0x10]", "a[URI]": "a[UR{u}+0x10]", "a[R]": "a[R{r}]",
    "I": "0x1", "FI": "1",
}


def _respaced(tok: str, kind: str, i: int, npred: dict) -> str:
    """One operand as the sample spells it at its own spaced registers: signs,
    |abs| and ! drop; a zero register becomes real outside CONST operands."""
    r0, u0 = min(32 * (i + 1), 224), min(8 * (i + 1), 56)
    t = re.sub(r"^[-!~]+", "", tok.strip())
    if len(t) > 2 and t[0] == "|" and t[-1] == "|":
        t = t[1:-1]
    nth = collections.Counter()

    def sub(m):
        k, n = m.group(1), m.group(2)
        if n in ("Z", "T") and kind == "CONST":
            return m.group(0)
        if k in npred:
            npred[k] += 1
            return f"{k}{min(npred[k], 6)}"
        j = nth[k]
        nth[k] += 1
        return f"R{r0 + 16 * j}" if k == "R" else f"UR{u0 + 4 * j}"
    return _ANY_REG.sub(sub, t)


def _token_fits(tok: str, kind: str) -> int:
    """Fit of a printed operand to a schema kind: 2 by shape, 1 loosely, 0 not."""
    t = re.sub(r"^[-!~|]+", "", tok.strip())
    reg = _ANY_REG.match(t)
    if kind in ("P", "UP"):
        # The print is the oracle: BRA.U prints UP0 where the schema says P.
        if _PRED_FILE.fullmatch(t):         # R2P/P2R name the whole file
            return 2 if t.startswith("U") == (kind == "UP") else 1
        if reg and reg.group(1) in ("P", "UP") and _ANY_REG.fullmatch(t):
            return 2 if reg.group(1) == kind else 1
        return 0
    if kind in ("R", "UR"):
        if t.startswith("["):
            t = t[1:]
            reg = _ANY_REG.match(t)
        if reg and reg.group(1) == kind:
            return 2
        return 1 if "[" in t and any(k == kind for k, _ in _ANY_REG.findall(t)) else 0
    if kind in ("I", "FI"):                 # an immediate address prints bracketed
        return 2 if re.match(r"^\[?[-+]?(0x[0-9a-fA-F]+|\d|INF|QNAN|NAN)", t) else 0
    if kind in _KIND_TEMPLATES:          # an address: I and FI returned above
        tpl = _KIND_TEMPLATES[kind]
        if t.startswith(tpl.split("[")[0] + "["):
            return 2
        if "[" in t:
            return 1
        inner = {k for k, _ in _ANY_REG.findall(re.sub(r"\{[ru]\}", "0", tpl))}
        return 1 if reg and _ANY_REG.fullmatch(t) and reg.group(1) in inner else 0
    return 1


def _align_sample(samp: list, kinds: list, fit=None) -> "list | None":
    """Printed operands matched in order to the schema's (samples omit sentinel
    operands): per operand its token or None; None when nothing matches."""
    fit = fit or _token_fits
    n, m = len(samp), len(kinds)
    if n > m:
        return None
    if n == m:          # one order-preserving matching: it fits or nothing does
        return list(samp) if all(fit(t, k) for t, k in zip(samp, kinds)) else None
    NEG = float("-inf")
    best = [[NEG] * (m + 1) for _ in range(n + 1)]
    best[n][m] = 0.0
    for i in range(n, -1, -1):
        for j in range(m - 1, -1, -1):
            if m - j < n - i:
                continue
            skip = best[i][j + 1]
            take = NEG
            if i < n:
                f = fit(samp[i], kinds[j])
                if f and best[i + 1][j + 1] > NEG:
                    take = f + best[i + 1][j + 1]
            best[i][j] = max(take, skip)
    if best[0][0] == NEG:
        return None
    out, i = [], 0
    for j in range(m):
        f = fit(samp[i], kinds[j]) if i < n else 0
        if f and best[i + 1][j + 1] > NEG and f + best[i + 1][j + 1] >= best[i][j + 1]:
            out.append(samp[i])
            i += 1
        else:
            out.append(None)
    return out if i == n else None


def form_operands(v: dict, sample: str) -> "tuple[list, list, list | None]":
    """(printable schema operands, their text, the sample's token per operand or None)
    for one variant. The text is what sass_rw classifies: printed operands keep the
    sample's spelling at spaced registers, omitted ones get a spelling per kind,
    immediates are placeholders (a bank move's mask selects all seven predicates)."""
    ops = [o for o in (v.get("operands") or []) if o.get("emit") != "never"]
    _, _, rest = _split_head(sample or "")
    samp = [x.strip() for x in rest.replace(".reuse", "").split(",") if x.strip()]
    toks = _align_sample(samp, [o.get("kind") or "?" for o in ops]) if samp else None
    texts = []
    npred = {"P": 0, "UP": 0}
    for i, o in enumerate(ops):
        k = o.get("kind") or "?"
        tok = toks[i] if toks else None
        if tok is not None and k not in ("I", "FI") and "???" not in tok:
            t = _respaced(tok, k, i, npred)
        elif k in ("R", "UR", "P", "UP"):    # its own spaced register, as a printed one gets
            t = _respaced(f"{k}0", k, i, npred)
        elif k in _KIND_TEMPLATES:
            t = _KIND_TEMPLATES[k].format(r=min(32 * (i + 1), 224), u=min(8 * (i + 1), 56))
        else:
            t = k
        texts.append(t)
    if any(_PRED_FILE.search(t) for t in texts):  # a bank move: its mask selects all seven
        texts = ["0x7f" if o.get("kind") == "I" else t for o, t in zip(ops, texts)]
    return ops, texts, toks


def _bank_move_rw(line: str):
    """analyze_deps.bank_move_rw (mask-exact P2R/R2P/UP2UR/UR2UP), or None. It finds
    tools/stall itself: classify_row runs without isa_atlas_doc's path setup too."""
    mod = sys.modules.get("analyze_deps")
    if mod is None:
        stall = os.path.join(_HERE, "stall")
        if stall not in sys.path:
            sys.path.insert(0, stall)
        try:
            import analyze_deps as mod
        except Exception:
            return None
    try:
        return mod.bank_move_rw(line)
    except Exception:
        return None


def operand_rw_full(head: str, texts: list, SR) -> dict:
    line = f"{head} {', '.join(texts)}".strip()
    try:
        rw = SR.classify(line, allow_guess=True)
    except Exception as exc:                 # a classifier refusal is data
        return {"tier": "error", "error": f"{type(exc).__name__}: {exc}",
                "text": line, "ops": []}
    writes, reads = set(rw.writes), set(rw.reads)
    bank = _bank_move_rw(line) if _PRED_FILE.search(line) else None
    if bank is not None:
        reads |= bank[0]
        writes |= bank[1]
    res = []
    for op in texts:
        regs = []
        for m in _PRED_FILE.finditer(op):
            names = [f"{m.group(1)}P{n}" for n in range(7)]
            regs.append({"kind": f"{m.group(1)}P", "w": sum(x in writes for x in names),
                         "r": sum(x in reads for x in names)})
        for m in _REG_TOKEN.finditer(op):
            kind, base = m.group(1), int(m.group(2))
            cap = 1 if kind in ("P", "UP") else 256     # one bit each: a predicate is never a run
            w = r = 0
            while w < cap and f"{kind}{base + w}" in writes:
                w += 1
            while r < cap and f"{kind}{base + r}" in reads:
                r += 1
            regs.append({"kind": kind, "w": w, "r": r})
        res.append(regs)
    return {"tier": rw.tier, "guessed": bool(getattr(rw, "guessed", False)),
            "unknown": bool(rw.unknown), "barrier": bool(rw.barrier),
            "bank": bank is not None, "text": line, "ops": res}


_QUIET_LOCK = threading.Lock()


def _compact_specs(data, start, end):
    """Share identical register patterns in the audited, compact rw_synth@3 encoding.

    A few thousand distinct patterns cover hundreds of thousands of keys. The
    viewer only reads them. Decode each distinct JSON value once, keeping the
    order of both keys and operand positions for the classifier's MMA pass.
    """
    keys, patterns = {}, {}
    pos = start
    while pos < end:
        mid = data.index(b'":{', pos, end)
        key = data[pos + 1:mid].decode("ascii")
        if data[pos] != ord('"') or "\\" in key or '"' in key:
            raise ValueError("expected a simple JSON key")
        # The only object below this key maps token positions to arrays of
        # integer tuples. Its first closing brace always ends the whole value.
        stop = data.index(b'}', mid, end) + 1
        raw = data[mid + 2:stop]
        pattern = patterns.get(raw)
        if pattern is None:
            pattern = patterns[raw] = {
                ps: [dict(op=o, sub=s, w_w=w, w_r=r, n=n, conf=1.0) for o, s, w, r, n in entries]
                for ps, entries in json.loads(raw).items()
            }
        keys[key] = pattern
        if stop < end and data[stop] != ord(','):
            raise ValueError("expected a comma between register patterns")
        pos = stop + 1
    return keys


def _load_audited_registers(mod, arch, path, schema_sha256):
    """Install the same table into this Atlas's own Python classifier.

    Require the existing audit over these exact bytes, rules and audit version.
    The regular loader handles every other input, including strict re-audits.
    No derived files or shared classifier state are written here.
    """
    if not schema_sha256 or os.environ.get(mod.NARROW_STRICT_ENV) or not path.endswith(".gz"):
        return False
    identity.note(mod.TRUSTED_PATH)
    try:
        with open(path, "rb") as f:
            blob = f.read()
        digest = hashlib.sha256(blob).hexdigest()
        with open(mod.TRUSTED_PATH, "rb") as f:
            audit = json.load(f)["_meta"]["binding"][arch]["audit"]
        if audit != mod.audit_binding(arch, digest):
            return False
        data = gzip.decompress(blob)
        # Keep the metadata, barriers and source forms. The viewer does not
        # need the duplicated key list or the per-variant audit reports.
        cut = data.index(b',"key_list":')
        forms = data.index(b',"source_forms":{', cut)
        specs = data.index(b',"specs":{', forms)
        end = data.index(b'},"vk_keys":', specs)
        doc = json.loads(data[:cut] + data[forms:specs] + b'}')
        meta = doc["_meta"]
        if (meta["format"] != "rw_synth@3" or meta["arch"] != arch
                or meta["schema_sha256"] != schema_sha256):
            return False
        keys = _compact_specs(data, specs + len(b',"specs":{'), end)
        barriers = set(doc["barrier_keys"])
        sources = mod.source_forms_of(doc)
        counts = meta["counts"]
        if (len(keys), len(barriers), len(sources)) != (
                counts["keys"], counts["barrier_keys"], counts["source_forms"]):
            return False
    except (AttributeError, KeyError, OSError, EOFError, TypeError, ValueError):
        return False
    mod.SYNTH, mod.SYNTH_BARRIERS, mod.SOURCE_FORMS = keys, barriers, sources
    mod.SYNTH_SOURCE = (keys, (os.path.abspath(path), len(blob), digest), sources)
    # The private module dies with its last reader. Its functions can keep
    # the globals alive in a cycle for many more architecture switches.
    # Only this module owns the compact table. Leave shared caches alone.
    weakref.finalize(mod, keys.clear).atexit = False
    return True


def rw_module(arch: str, synth_path: "str | None" = None, *, compact_schema_sha256=None):
    """A private sass_rw instance with this arch's oracle tier (sass_rw keeps
    tables in module globals shared with the viewer), or None."""
    import contextlib
    import importlib.util
    import io
    path = os.path.join(_HERE, "stall", "sass_rw.py")
    # run from disk, so the bytes there now are the code a cache of what it reads must hold
    identity.note(path)
    try:
        spec = importlib.util.spec_from_file_location(
            f"_isa_atlas_sass_rw_{re.sub(r'[^a-z0-9_]', '_', arch)}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:
        # a document built without a reading names no file whose fix would rebuild it
        identity.unknown(f"the classifier at {path} did not load: {type(e).__name__}: {e}")
        return None
    for part in mod.sources()[1:]:   # the parts this load ran, beside it
        identity.note(part)
    if synth_path and os.path.isfile(synth_path):
        synth_path = os.fspath(synth_path)
        identity.note(synth_path)
        if _load_audited_registers(mod, arch, synth_path, compact_schema_sha256):
            return mod
        # a synth table that does not load leaves the classifier on its rule tier. The redirect
        # swaps sys.stderr for the whole process, so one at a time: two threads' builds that
        # interleave their enter and exit left the viewer's stderr on a StringIO for good, which
        # kept every later log line in memory and none in the log.
        with _QUIET_LOCK, contextlib.suppress(Exception), contextlib.redirect_stderr(io.StringIO()):
            mod.load_synth(synth_path, expect_arch=arch)
    return mod


FORMAT_RW = "sass-isa/atlas-rw@1"
RW_TEXT_MAX = 512
# Re-spacing blocks per register file: (registers, widest step), so an operand
# cannot reach the next token's block (docs/INLINE_SASS_GROUPS.md §4).
_ROW_FILES = {"R": (256, 32), "UR": (64, 16)}
READ_TIERS = ("rule", "synth", "learned")
# the index of c[bank][...] and cx[URn][...]
_C_INDEX = re.compile(r"\bcx?\s*\[[^\]]*\]\s*\[([^\]]*)\]")


def _split_top(text: str) -> list:
    """Operands at top-level commas, counted as viewer/inline_copy.js splitTop does."""
    return [o for o in split_operands(str(text or "")) if o]


def _row_step(n: int, size: int, cap: int) -> int:
    step = cap
    while step > 1 and step * n > size:
        step //= 2
    return step


def _row_respaced(ops: list) -> "tuple[list, dict]":
    """(operand texts, step per file) with each R/UR token on its own block."""
    n = collections.Counter(m.group(1) for op in ops for m in _REG_TOKEN.finditer(op))
    step = {k: _row_step(n[k], size, cap) for k, (size, cap) in _ROW_FILES.items()}
    nth: collections.Counter = collections.Counter()
    npred = {"P": 0, "UP": 0}

    def sub(m):
        k = m.group(1)
        if k in npred:
            npred[k] += 1
            return f"{k}{min(npred[k], 6)}"
        j = nth[k]
        nth[k] += 1
        return f"{k}{j * step[k]}"
    return [_REG_TOKEN.sub(sub, op) for op in ops], step


def rw_input(text) -> str:
    """`text` if it is one SASS line of 1-RW_TEXT_MAX characters, else ResolveError("bad_text")."""
    if not isinstance(text, str) or not text.strip() or "\n" in text or "\r" in text \
            or len(text) > RW_TEXT_MAX or not re.match(r"[A-Za-z]", _split_head(text)[1]):
        raise ResolveError("bad_text", f"text must be one SASS line of 1-{RW_TEXT_MAX} characters, "
                                       "a head and its operands")
    return text


def classify_row(SR, text: str) -> dict:
    """One row's register reading for the inline copy (`sass-isa/atlas-rw@1`,
    GET /api/atlas_rw): the row as written, guard and `.reuse` dropped, tokens
    re-spaced, classified by the arch's private `SR`. `ops` per operand and
    token {tok, kind, w, r}; `certain` when no guess; `corrected` lists the
    rule-5 workaround's narrowings."""
    _, head, rest = _split_head(text)
    ops = _split_top(rest.replace(".reuse", ""))
    spaced, step = _row_respaced(ops)
    if SR is None:
        rw = {"tier": "error", "error": "no sass_rw classifier for this arch", "ops": [],
              "text": f"{head} {', '.join(spaced)}".strip()}
    else:
        rw = operand_rw_full(head, spaced, SR)
    got = rw.get("ops") or []
    out, corrected = [], []
    for i, op in enumerate(ops):
        regs = [dict(e) for e in (got[i] if i < len(got) else [])]
        pf = [m.group(0) for m in _PRED_FILE.finditer(spaced[i])]
        for e, t in zip(regs, pf):
            e["tok"] = t
        idx = [cm.span(1) for cm in _C_INDEX.finditer(op)]
        for e, m in zip(regs[len(pf):], _REG_TOKEN.finditer(op)):
            e["tok"] = m.group(0)
            # until sass_rw reads it as one register (INLINE_SASS_GROUPS §4 rule 5):
            # a c[bank][URn+imm] index is one 32-bit register
            if e["kind"] in ("R", "UR") and any(a <= m.start() < b for a, b in idx) \
                    and max(e["w"], e["r"]) > 1:
                corrected.append({"op": i, "tok": e["tok"], "w": e["w"], "r": e["r"],
                                  "rule": "constant_index_one_register"})
                e["w"], e["r"] = min(e["w"], 1), min(e["r"], 1)
        out.append(regs)
    tier = rw.get("tier")
    res = {"format": FORMAT_RW, "text": text, "head": head, "line": rw.get("text"),
           "tier": tier, "guessed": bool(rw.get("guessed")),
           "unknown": bool(rw.get("unknown")) or tier == "error",
           "ops": out, "corrected": corrected, "step": step}
    if rw.get("error"):
        res["error"] = rw["error"]
    res["certain"] = tier in READ_TIERS and not res["guessed"] and not res["unknown"]
    return res


def _opcode_value(v: dict) -> "int | None":
    val = (v.get("opcode") or {}).get("value")
    if val is None:
        return None
    b91 = 0
    for p in v.get("opcode_parts") or []:
        if p.get("role") == "opcode_bit_91":
            b91 = int(p.get("value") or 0)
    return int(val) | (b91 << 12)


def _sample_text(inp, vk: str, v: dict) -> str:
    w = (inp.witnesses.get(vk) or {}).get("default") or {}
    if w.get("certified") and w.get("oracle_sass"):
        return str(w["oracle_sass"])
    return str(v.get("sample_disasm") or "")


def _signed(f: dict, sub: bool = False) -> "bool | None":
    """An immediate's signedness as the decoder prints it: imm_signed where the schema states it; a scaled
    one unstated is signed, a sub-field always and an operand from 16 bits up (render_sub, render_operand);
    None for any other."""
    x = f.get("imm_signed")
    if isinstance(x, bool):
        return x
    if (f.get("imm_scale") or 1) != 1:
        return True if sub else sum(n for _, n in _wins(f.get("bits"))) >= 16
    return None


def _fi_double_hi(o: dict, v: dict) -> "bool | None":
    """Whether a float immediate holds an f64's high half; None when undecidable."""
    when = o.get("fi_double_hi_when")
    if not when:
        return False
    op = v.get("opcode") or {}
    for c in when if isinstance(when, list) else [when]:
        f = c.get("field") if isinstance(c, dict) else None
        if f != [[op.get("start"), op.get("len")]] or "value_in" not in c:
            return None
        if op.get("value") not in c["value_in"]:
            return False
    return True


def _ur_silicon() -> dict:
    """{max, measured_on} of silicon's uniform registers (the assembler's advisory)."""
    return {"max": _UR_SILICON_MAX - 1, "measured_on": list(_UR_MEASURED_ON)}


def _field_edit(f: dict, table: bool = True) -> dict:
    """How the operand editor types a scaled, offset or tabled field: `scale`, an
    immediate's step; `base`, the register a field's 0 prints as (the decoder adds
    the offset); `nozero`, a register field whose all-ones value has no name.
    `fixed` for any other field, whose bits stay the Encoding card's. A table that
    names the all-ones value only under `value_table_when` gives no key: the
    assembler judges a zero register there. `table`: whether `value_table` is the
    field's own (an operand's own table is its `values` list instead)."""
    kind, scale, base = f.get("kind"), f.get("imm_scale") or 1, f.get("value_offset") or 0
    vt = f.get("value_table") if table and isinstance(f.get("value_table"), dict) else None
    if scale == 1 and not base and not vt:
        return {}
    if kind == "I" and isinstance(scale, int) and scale > 1 and not base and not vt:
        return {"scale": scale}
    if kind not in ("R", "UR") or scale != 1 or not isinstance(base, int) or base < 0:
        return {"fixed": True}
    out = {"base": base} if base else {}
    if vt:
        ones = (1 << sum(n for _, n in _wins(f.get("bits")))) - 1
        named = {int(k): str(n) for k, n in vt.items() if str(k).isdigit()}
        zero = named.pop(ones, None)
        # Only a table that names each register as it prints anyway, and the all-ones value as the zero
        # register or nothing (???255). Not one that names registers past an offset: the assembler writes a
        # named register's code as the table has it, with no offset taken off (encode.rs).
        if len(named) + (zero is not None) != len(vt) or any(n != f"{kind}{k}" for k, n in named.items()) \
                or (zero not in (None, _ZERO_REG[kind]) and not zero.startswith("???")) or (named and base):
            return {"fixed": True}
        if zero is not None and zero.startswith("???") and not f.get("value_table_when"):
            out["nozero"] = True
    return out


def _operand_edit(o: dict, v: "dict | None" = None) -> dict:
    """What the operand editor reads: `values` by code, `signed`, `subs` per
    sub-field, and each field's `scale`, `base`, `nozero` or `fixed` (_field_edit)
    and `lockstep` (_lockstep)."""
    out = {}
    vt = o.get("value_table")
    if isinstance(vt, dict) and vt:
        out["values"] = sorted(([int(k), str(v)] for k, v in vt.items() if str(k).isdigit()),
                               key=lambda x: x[0])
    if o.get("kind") == "I":
        out["signed"] = _signed(o)
    out.update(_field_edit(o, table=False))
    # A register another operand prints from the same window is set with it (`lockstep`). Stays as it was (`fixed`):
    # a scaled or offset operand with its own table, whose names the editor offers instead; and one whose window
    # another operand reads otherwise (_read_by_another), because the one set alone is no line the assembler can write.
    lock = None if "values" in out else _lockstep(o, o, v)
    if lock:
        out["lockstep"] = lock
    elif ("scale" in out or "base" in out) and ("values" in out or _read_by_another(o, o, v)):
        out.pop("scale", None)
        out.pop("base", None)
        out["fixed"] = True
    if o.get("kind") == "FI":
        dh = _fi_double_hi(o, v or {})
        out["double_hi"] = dh
        if dh is None:
            out["fixed"] = True
    subs, fields = [], set()
    for so in o.get("sub_operands") or []:
        bits = [list(b) for b in (so.get("bits") or []) if b and b[1]]
        key = (so.get("kind"), tuple(map(tuple, bits)))
        if not bits or key in fields:
            continue
        fields.add(key)
        s = {"kind": so.get("kind"), "bits": bits}
        if so.get("kind") == "I":
            s["signed"] = _signed(so, sub=True)
        s.update(_field_edit(so))
        lock = None if s.get("fixed") else _lockstep(so, o, v)
        if lock:
            s["lockstep"] = lock
        elif ("scale" in s or "base" in s) and _read_by_another(so, o, v):
            s.pop("scale", None)
            s.pop("base", None)
            s["fixed"] = True
        subs.append(s)
    if subs:
        out["subs"] = subs
    return out


def _lockstep(f: dict, o: dict, v: "dict | None") -> "dict | None":
    """Where another operand of v prints a register from f's window, counted from another offset (UGETNEXTWORKID_13CA's
    [UR n] and [UR n+1], SYNCS_13B2 `.64`'s UR n and UR n+2): {"op": its index, "delta": its offset less f's}, and
    `when` where f prints only under one bit of the word (_prints_when). The decoder prints both from one value, so the
    editor sets them together. None for any other field."""
    own = _wins(f.get("bits"))
    if f.get("kind") not in ("R", "UR") or not own:
        return None
    # counted as the document counts operands (form_operands), so an operand with no index is found at its position
    printable = [p for p in (v or {}).get("operands") or [] if p.get("emit") != "never"]
    for j, p in enumerate(printable):
        for g in ([] if p is o else [p, *(p.get("sub_operands") or [])]):
            delta = (g.get("value_offset") or 0) - (f.get("value_offset") or 0)
            if g.get("kind") == f.get("kind") and _wins(g.get("bits")) == own and delta:
                when = _prints_when(f, o)
                return {"op": p.get("index", j), "delta": delta, **({"when": when} if when else {})}
    return None


def _read_by_another(f: dict, o: dict, v: "dict | None") -> bool:
    """Whether another operand of v than o reads field f's window, as a whole operand or through a sub-field (HFMA2_0A31's
    two scaled immediates on sm_80 and sm_89, sub-fields of two operands that read one window)."""
    own = _wins(f.get("bits"))
    return any(_wins(g.get("bits")) == own for p in (v or {}).get("operands") or [] if p is not o
               for g in [p, *(p.get("sub_operands") or [])])


def _prints_when(f: dict, o: dict) -> "dict | None":
    """{"bit", "value"}: the one bit of the word, and its value, under which sub-field f of o prints, as the decoder
    reads it: `emit_bit_set` or `emit_bit_clear` (LDGSTS_1DAE's desc bank on sm_100a to sm_120a), or the bank of an
    operand whose direct form leaves it out (`desc_mode_bit` with `direct_bank_as_ur` false, sm_90a). None otherwise."""
    if f is o:
        return None
    for key, value in (("emit_bit_set", 1), ("emit_bit_clear", 0)):
        if isinstance(f.get(key), int):
            return {"bit": f[key], "value": value}
    mode = o.get("desc_mode_bit")
    if f.get("role") == "ur_bank" and isinstance(mode, dict) and isinstance(mode.get("bit"), int) \
            and o.get("direct_bank_as_ur") is False:
        # desc_value defaults to 1, as the decoder and the assembler read it (decoder/operand.rs, encode.rs)
        return {"bit": mode["bit"], "value": mode.get("desc_value", 1)}
    return None


_ZERO_REG = {"R": "RZ", "UR": "URZ", "P": "PT", "UP": "UPT"}


def _wins(x) -> tuple:
    """A field's windows ((start, len), ...), LSB first."""
    if not isinstance(x, list) or not x:
        return ()
    rows = x if isinstance(x[0], list) else [x]
    return tuple((int(s), int(n)) for s, n in rows if n)


def _bitset(wins) -> set:
    return {st + k for st, ln in wins for k in range(ln)}


def _spell_code(o: dict, code: int) -> "str | None":
    """How the decoder spells `code` in o's field (value table, register, plain
    immediate), or None."""
    kind, w, off = o.get("kind"), sum(n for _, n in _wins(o.get("bits"))), o.get("value_offset") or 0
    if w and off and code != (1 << w) - 1:
        # decoder.rs apply_value_offset, before the table: the all-ones sentinel stays itself, and a sum holds there
        code = min(max(code + off, 0), (1 << w) - 1)
    vt = o.get("value_table")
    if isinstance(vt, dict) and vt:
        name = vt.get(str(code))
        return None if name is None or is_reserved(str(name)) else str(name)
    if not w:
        return None
    if kind in ("P", "UP") and w == 4:
        # decoder.rs render_base: a 4-bit predicate field packs the ! as bit 3
        return ("!" if code & 8 else "") + (_ZERO_REG[kind] if code & 7 == 7 else f"{kind}{code & 7}")
    if kind in _ZERO_REG:
        return _ZERO_REG[kind] if code == (1 << w) - 1 else f"{kind}{code}"
    if kind == "I" and not (o.get("imm_scale") or o.get("value_offset")) and o.get("imm_signed") is not True:
        return hex(code)
    return None


def _fill_entries(o: dict) -> list:
    """The schema's `absent_fill` as fill.rs reads it (first entry whose `when`
    holds): [(text, when)] up to the first unconditional entry."""
    fill = o.get("absent_fill")
    own = _wins(o.get("bits"))
    if not isinstance(fill, list) or not fill or not own:
        return []
    out = []
    for f in fill:
        wins = _wins(f.get("bits")) if isinstance(f, dict) else ()
        when = f.get("when") if isinstance(f, dict) else None
        text = None
        if wins and isinstance(f.get("value"), int) and _bitset(own) <= _bitset(wins):
            word = SD.write_windows(0, wins, f["value"])
            text = _spell_code(o, SD.read_windows(word, own))
            for fl in o.get("flags") or []:
                bit = fl.get("bit") if isinstance(fl, dict) else None
                if text is None or not isinstance(bit, int) or not (word >> bit) & 1:
                    continue
                text = "!" + text if fl.get("name") == "cNOT" else None
        out.append((text, when if isinstance(when, list) and when else None))
        if out[-1][1] is None:
            break
    return out


def _self_field(o: dict, field) -> "dict | None":
    """`o` as a clause on `field` reads it (its own bits, or a predicate plus its
    cNOT bit), else None."""
    own, wins = _wins(o.get("bits")), _wins(field)
    if not own or not wins:
        return None
    if wins == own:
        return o
    nots = {fl.get("bit") for fl in o.get("flags") or [] if isinstance(fl, dict) and fl.get("name") == "cNOT"}
    order = [st + k for st, ln in wins for k in range(ln)]
    if (o.get("kind") in ("P", "UP") and sum(n for _, n in own) == 3 and len(order) == 4
            and set(order[:3]) == _bitset(own) and order[3] in nots):
        return {"kind": o.get("kind"), "bits": [list(w) for w in wins]}
    return None


def _self_rule(o: dict, selfc: list) -> "tuple[dict | None, bool]":
    """(rule, odd): the own value that leaves `o` out (decoder.rs
    operand_renders), {value, code} or None; `odd` when it is not one value."""
    own = _wins(o.get("bits"))
    if o.get("emit_when"):
        if not selfc:
            return None, False
        c, so = selfc[0]
        if len(selfc) == 1 and "not_equals" in c:
            width = sum(n for _, n in _wins(so.get("bits")))
            code = (1 << width) - 1 if c["not_equals"] == -1 else int(c["not_equals"])
            return {"value": _spell_code(so, code), "code": code}, False
        return None, True
    em = o.get("emit")
    if em in ("nonsentinel", "nonzero"):
        if not own:
            return None, True
        code = (1 << sum(n for _, n in own)) - 1 if em == "nonsentinel" else 0
        return {"value": _spell_code(o, code), "code": code}, False
    return None, False


def _clause_tokens(cl, insts) -> "dict | None":
    """A when-clause as the head's tokens say it, {print, hide, bare}, or None
    when no single carrier holds the field or a token goes both ways."""
    if not isinstance(cl, dict):
        return None
    wins = ((int(cl["bit"]), 1),) if "bit" in cl else _wins(cl.get("field"))
    need = _bitset(wins)
    owners = [c for c in insts if need and need <= _bitset(c.bits)]
    if len(owners) != 1:
        return None
    car, pr, hd, bare = owners[0], set(), set(), None
    words = []
    for ch in car.choices:
        word = 0
        for w, val in ch.writes:
            word = SD.write_windows(word, w, val)
        words.append((ch.tokens, word))
    # unnamed window values print no token (IMAD.MOV's carry group names only X)
    width = sum(n for _, n in car.bits)
    if not any(not t for t, _ in words) and _window_has_unnamed(car) and width <= 12:
        named = {ch.value for ch in car.choices}
        words += [((), SD.write_windows(0, car.bits, raw)) for raw in range(1 << width) if raw not in named]
    for toks, word in words:
        ok = _clause_holds(cl, SD.read_windows(word, wins), sum(n for _, n in wins))
        if toks:
            (pr if ok else hd).update(toks)
        else:
            bare = ok if bare is None else (bare and ok)
    if pr & hd:
        return None
    return {"print": sorted(pr), "hide": sorted(hd), "bare": bare}


def _operand_hidden(o: dict, cs) -> "dict | None":
    """How nvdisasm leaves optional operand `o` out and what its field holds:
    {"by": "value"} (its own field holds `value`), {"by": "modifier", "when"}
    (a modifier says so; `self` adds an own-value rule), or {"by": "other"};
    a word-dependent fill is `fills` in the assembler's order."""
    when = o.get("emit_when") or []
    insts = [c for c in cs if c.where == "instruction" and c.bits]
    entries = _fill_entries(o)
    fill, fills = None, []
    if entries and entries[0][1] is None:
        fill = entries[0][0]
    elif entries:
        for text, w in entries:
            cls = [_clause_tokens(c, insts) for c in w] if w else []
            fills.append({"value": text, "when": None if any(c is None for c in cls) else cls})

    def out(d):
        if fills:
            d["fills"] = fills
        return d
    if o.get("emit_force_when") or not isinstance(when, list):
        return out({"by": "other", "value": fill})
    selfc, other = [], []
    for c in when:
        so = _self_field(o, c.get("field")) if isinstance(c, dict) and "field" in c else None
        (selfc.append((c, so)) if so is not None else other.append(c))
    rule, odd = _self_rule(o, selfc)
    if odd:
        return {"by": "other", "value": None}
    if not other:
        return {"by": "value", **rule} if rule is not None else out({"by": "other", "value": fill})
    own = {"self": rule} if rule is not None else {}
    clauses = []
    for cl in other:
        clauses.append(_clause_tokens(cl, insts))
        if clauses[-1] is None:         # a clause the head's tokens cannot say: stop there
            agree = rule is None or (not fills and rule.get("value") == fill)
            return out({"by": "other", "value": fill if agree else None, **own})
    return out({"by": "modifier", "when": clauses, "value": fill, **own})


def _kind_label(g: dict, kind: str) -> str:
    return (g["kinds"].get(kind) or {}).get("label", kind)


def _window_has_unnamed(c) -> bool:
    """A group's window can hold a value it does not name."""
    if c.kind != "group":
        return False
    width = sum(n for _, n in c.bits)
    return 0 < width <= 24 and len(c.choices) < (1 << width)


def _carrier_options(c) -> list:
    """(tokens, reserved, writes) alternatives of one instruction-level carrier,
    once each. `writes` lists the encodings of that spelling: each choice's raw
    writes (`Choice.writes`), () for a conditional, which pins no bit itself, and
    None for the values the window does not name, which print nothing. Two carriers
    can share bits (a joint group over its factored groups), and the atlas keeps
    only the picks one word can encode (isa_atlas_axes._encodable_picks)."""
    def option(name):
        toks = tuple(t for t in (name or "").split(".") if t)
        return toks, any(is_reserved(t) for t in toks)
    if c.kind == "constant":
        return [(*option(c.choices[0].name), (c.choices[0].writes,))]
    if c.kind == "conditional":
        return [((), False, ((),)), (*option(c.choices[0].name), ((),))]
    by_name = collections.defaultdict(list)       # a joint group names up to 196,608 values
    for ch in c.choices:
        by_name[ch.name].append(ch.writes)
    by_option = collections.defaultdict(list)
    for name, ws in by_name.items():
        by_option[option(name)] += ws
    if _window_has_unnamed(c):
        by_option[(), False].append(None)
    return [(toks, res, tuple(ws)) for (toks, res), ws in by_option.items()]


def _op_labels(dirs: list, kinds: list) -> list:
    """D, Pd for writes; A, B, C, E, ... for sources; Ps for predicate sources."""
    labels, seen = [], collections.Counter()
    letters = "ABCEFGHIJKLMNOQRSTUVWXYZ"
    for d, k in zip(dirs, kinds):
        group = ("P" if k in ("P", "UP") else "") + ("d" if d in ("w", "rw") else "s")
        n = seen[group]
        seen[group] += 1
        if group == "s":
            labels.append(letters[n] if n < len(letters) else f"S{n}")
        else:
            name = "D" if group == "d" else group
            labels.append(name if n == 0 else f"{name}{n + 1}")
    return labels


def _where_operand(where: str) -> "int | None":
    """The operand index of a carrier's `where` ("operand 3", "sub 3.1"), or None."""
    parts = where.split()
    if len(parts) < 2 or parts[0] not in ("operand", "sub"):
        return None
    head = parts[1].split(".")[0]
    return int(head) if head.isdigit() else None


def _operand_mods(carriers) -> dict:
    """Operand-level carriers per operand index: flags and selectors."""
    out = collections.defaultdict(list)
    insts = [c for c in carriers if c.where == "instruction" and c.bits]
    opcs = [c for c in carriers if _where_operand(c.where) is not None]
    written = {id(c): {b for ch in c.choices for b in _bit_values(ch.writes)} for c in opcs}
    mods_kept = []
    for c in opcs:
        idx = _where_operand(c.where)
        names = [ch.name for ch in c.choices if ch.name and not is_reserved(ch.name)]
        if not names:
            continue
        label = c.label.split(":", 1)[-1]
        # every clean choice with what it writes, for the sentence and encoding
        clean = [ch for ch in c.choices
                 if not any(is_reserved(p_) for p_ in (ch.name or "").split(".") if p_)]
        others = {b for x in opcs if x is not c for b in written[id(x)]}
        if len({ch.name or "" for ch in clean}) < 2:
            kept, truncated = clean[:1], False
        else:
            kept, truncated = _distinct_choices(clean, insts, others)
        choices = [{"name": ch.name or "",
                    "writes": [[[list(w) for w in wins], int(val)] for wins, val in ch.writes]}
                   for ch in kept]
        out[idx].append({"kind": c.kind, "label": label,
                         "values": names[:64], "n": len(names),
                         "empty": any(not ch.name for ch in c.choices),
                         "punct": _PUNCT.get(names[0]) if c.kind == "flag" else None,
                         "choices": choices,
                         "truncated": truncated,
                         "joint": _joint_with_head(kept, insts),
                         "bits": [list(b) for b in c.bits],
                         "note": c.note})
        mods_kept.append((idx, label, kept))
    for idx, label, kept in mods_kept:
        md = next(m for m in out[idx] if m["label"] == label)
        md["pairs"] = _pair_clashes((idx, label, kept), mods_kept)
    return out


JOINT_CAP = 512
CHOICE_CAP = 256


def _distinct_choices(clean, insts, others, cap=CHOICE_CAP) -> tuple:
    """(choices, truncated): one encoding per spelling and per way it meets the
    rest of the word (MUFU 776 lists 320 for one spelling)."""
    cbits = {b for ch in clean for b in _bit_values(ch.writes)}
    ivs = [[_bit_values(ich.writes) for ich in ic.choices] for ic in insts
           if len(ic.choices) <= JOINT_CAP and cbits & _bitset(ic.bits)]
    seen, kept = set(), []
    for ch in clean:
        cv = _bit_values(ch.writes)
        agrees = tuple(tuple(j for j, iv in enumerate(ivals)
                             if all(iv[b] == cv[b] for b in cv.keys() & iv.keys()))
                       for ivals in ivs)
        sig = (ch.name or "", agrees, tuple(sorted((b, x) for b, x in cv.items() if b in others)))
        if sig not in seen:
            seen.add(sig)
            kept.append(ch)
    return kept[:cap], len(kept) > cap


def _bit_values(writes) -> dict:
    """{bit: 0|1} a choice's writes set, low bits first across its windows."""
    out = {}
    for wins, val in writes:
        off = 0
        for s0, n in wins:
            for k in range(n):
                out[s0 + k] = (int(val) >> (off + k)) & 1
            off += n
    return out


def _joint_with_head(kept, insts) -> list:
    """Instruction carriers sharing bits with an operand carrier's kept choices
    (I2F's .H1): tokens and, per kept choice, the instruction choices agreeing on them."""
    ocv = [_bit_values(ch.writes) for ch in kept]
    owritten = set().union(*ocv)                   # the bits any kept choice writes
    out = []
    for ic in insts:
        if not owritten & _bitset(ic.bits):
            continue
        if len(ic.choices) > JOINT_CAP:
            out.append({"label": ic.label, "too_many": True})
            continue
        ivals = [_bit_values(ich.writes) for ich in ic.choices]
        ok = [[j for j, iv in enumerate(ivals) if all(iv[b] == cv[b] for b in cv.keys() & iv.keys())]
              for cv in ocv]
        out.append({"label": ic.label, "names": [".".join(ich.tokens) for ich in ic.choices], "ok": ok})
    return out


def _pair_clashes(me, others) -> list:
    """Operand carriers whose printing choices cannot coexist with this one's
    (IADD's -x and ~x)."""
    idx, _label, kept = me
    mine = [_bit_values(ch.writes) if ch.name else None for ch in kept]
    out = []
    for oidx, olabel, okept in others:
        if (oidx, olabel) == (idx, _label):
            continue
        theirs = [_bit_values(ch.writes) if ch.name else None for ch in okept]
        clash = [[k, j] for k, cv in enumerate(mine) if cv
                 for j, ov in enumerate(theirs) if ov
                 if any(cv[b] != ov[b] for b in cv.keys() & ov.keys())]
        if clash:
            out.append({"op": oidx, "label": olabel, "clash": clash})
    return out


def _mods_per_operand(operands: list, kinds: list, omods: dict) -> list:
    """Each printed operand's operand modifiers; operands sharing a schema index
    (LEA's P and R) split them, unconditional ones first."""
    members = collections.defaultdict(list)
    for i, o in enumerate(operands):
        members[o.get("index", i)].append(i)
    out = [[] for _ in operands]
    for idx, ms in members.items():
        for md in omods.get(idx, []):
            pick = ms
            if len(ms) > 1:
                pred = [i for i in ms if kinds[i] in ("P", "UP")]
                want = pred if md.get("punct") == "!" else [i for i in ms if i not in pred]
                bare = [i for i in want
                        if not (operands[i].get("emit_when") or operands[i].get("emit_force_when"))]
                pick = bare or want or ms
            for i in pick:
                out[i].append(dict(md))
    return out


_PUNCT = {"cNEG": "-", "cABS": "|", "cINV": "~", "cNOT": "!"}


def _mod_spans(text: str, mods: list) -> list:
    """(value, start, end) or None per suffix modifier: longest value first, no
    span twice; punctuation flags read the prefix."""
    cand = sorted(((j, c["name"]) for j, md in enumerate(mods) if not md.get("punct")
                   for c in md.get("choices") or [] if c["name"]),
                  key=lambda x: (-len(x[1]), x[0]))
    out, taken = [None] * len(mods), []
    for j, v in cand:
        if out[j] is not None:
            continue
        for m in re.finditer(r"\." + re.escape(v) + r"(?![A-Za-z0-9_])", text):
            a, b = m.span()
            if not any(a < e and s0 < b for s0, e in taken):
                taken.append((a, b))
                out[j] = (v, a, b)
                break
    return out


def _sampled_choices(raw: "str | None", mods: list) -> list:
    """Each operand modifier's choice ('' none) shown by a printed operand, or None."""
    if raw is None:
        return [None] * len(mods)
    t = raw.strip()
    core = t.lstrip("-~!")
    pre = t[:len(t) - len(core)]
    out = []
    for md, sp in zip(mods, _mod_spans(t, mods)):
        p = md.get("punct")
        if p:
            on = (core.startswith("|") and core.endswith("|") and len(core) > 1) if p == "|" else p in pre
            out.append(md["values"][0] if on else "")
        elif sp:
            out.append(sp[0])
        else:
            out.append("" if any(c["name"] == "" for c in md.get("choices") or []) else None)
    return out


# operand modifiers that never print as a register suffix or never change reads
_NOT_SUFFIX = re.compile(r"^(c[A-Z]+|reuse)$")
_NAMED_BRACKET = re.compile(r"^[A-Za-z_]\w*\[[^\]]*\]")


def _suffix_at(text: str, group: bool) -> "int | None":
    """Where an unprinted suffix goes: after the first register or a named
    descriptor's bracket; None without a register."""
    start = 0
    m = _NAMED_BRACKET.match(text)
    if m and text[m.end():m.end() + 1] == "[":
        start = m.end()
    reg = _ANY_REG.search(text, start)
    if reg is None:
        return None
    at = reg.end()
    opn, cls = text.rfind("[", 0, reg.start()), text.find("]", reg.end())
    if (opn >= 0 and cls >= 0 and text.rfind("]", 0, reg.start()) < opn
            and re.search(r"[A-Za-z_]$", text[:opn]) and text[cls + 1:cls + 2] != "["):
        at = cls + 1
    if group and re.match(r"\.reuse(?![A-Za-z0-9_])", text[at:]):
        at += len(".reuse")
    return at


def _mod_spellings(text: str, mods: list, j: int) -> list:
    """(value, operand text) per choice of modifier `j`; [] for a non-suffix one."""
    mod = mods[j]
    if mod.get("kind") not in ("group", "flag"):
        return []
    vals = list(dict.fromkeys(v for v in mod.get("values") or [] if not _NOT_SUFFIX.match(v)
                              and not any(is_reserved(p) for p in v.split("."))))
    if not vals:
        return []
    if mod.get("empty") or mod.get("kind") == "flag":
        vals.append("")
    cur = _mod_spans(text, mods)[j]
    if cur is None:
        at = _suffix_at(text, mod.get("kind") != "flag")
        if at is None:
            return []
        return [(v, text[:at] + ("." + v if v else "") + text[at:]) for v in vals]
    return [(v, text[:cur[1]] + ("." + v if v else "") + text[cur[2]:]) for v in vals]


def _encoding_fields(inp, v: dict, carriers, tok_axes: dict) -> list:
    f = []
    for p in v.get("opcode_parts") or []:
        if p.get("len"):
            f.append({"role": "opcode", "label": p.get("role", "opcode"),
                      "bits": [[p["start"], p["len"]]], "value": p.get("value")})
    pr = v.get("predicate") or {}
    if pr.get("len"):
        f.append({"role": "guard", "label": "guard predicate",
                  "bits": [[pr["start"], pr["len"]]]})
    for o in v.get("operands") or []:
        bits = [list(b) for b in (o.get("bits") or []) if b and b[1]]
        if bits:
            f.append({"role": "operand", "op": o.get("index"),
                      "label": f"operand {o.get('index')} ({o.get('kind')})",
                      "bits": bits})
        for j, so in enumerate(o.get("sub_operands") or []):
            sb = [list(b) for b in (so.get("bits") or []) if b and b[1]]
            if sb:
                f.append({"role": "operand", "op": o.get("index"), "sub": j,
                          "label": f"operand {o.get('index')}.{j} ({so.get('kind')})",
                          "bits": sb})
        if o.get("reuse_bit") is not None:
            f.append({"role": "reuse", "op": o.get("index"),
                      "label": f"reuse operand {o.get('index')}",
                      "bits": [[o["reuse_bit"], 1]]})
    for c in carriers:
        if not c.bits:
            continue
        if c.where == "instruction":
            axes = sorted({f"x{j}" for ch in c.choices for t in ch.tokens
                           for j in tok_axes.get(t, ())})
            f.append({"role": "modifier", "label": c.label, "axes": axes,
                      "bits": [list(b) for b in c.bits],
                      "n": len(c.choices)})
        elif c.label != "reuse":
            f.append({"role": "opmod", "op": _where_operand(c.where), "label": c.label,
                      "bits": [list(b) for b in c.bits], "n": len(c.choices)})
    for r in v.get("reserved_bits") or []:
        if r.get("len"):
            f.append({"role": "reserved", "label": "reserved",
                      "bits": [[r["start"], r["len"]]], "value": r.get("value")})
    cc = inp.schema.get("control_code") or {}
    start = cc.get("start", cc.get("pos"))
    if start == CONTROL_FIELDS[0][1]:
        for key, st, ln in CONTROL_FIELDS:
            f.append({"role": "control", "ctl": key, "label": CONTROL_TEXT[key][0],
                      "bits": [[st, ln]]})
        owned = {o["reuse_bit"] for o in v.get("operands") or [] if o.get("reuse_bit") is not None}
        rs, rl = CONTROL_REUSE
        free = [[b, 1] for b in range(rs, rs + rl) if b not in owned]
        if free:
            f.append({"role": "control", "ctl": "reuse", "label": "operand reuse (no operand here)",
                      "bits": free})
        end = start + (cc.get("len") or 0)
        if end > rs + rl:
            f.append({"role": "control", "ctl": "unused", "label": "unused",
                      "bits": [[rs + rl, end - rs - rl]]})
    elif cc.get("len"):
        f.append({"role": "control", "label": "scheduling control",
                  "bits": [[cc["start"], cc["len"]]]})
    return f


def _sched_facts(arch: str, text: str) -> "dict | None":
    """The scoreboards the scheduler of record gives this instruction unplanned."""
    try:
        from sass_sched import barriers as B
        import analyze_deps as AD
        meta = AD.classify_cached(text)
        root = meta[3]
        g = B.arch_gates(arch)
        mods = B.sass_rw.parse_inst(text)[3] if root in B.MODS_NEEDED else ()
        w, tok, _ex, r = B.barrier_policy(0, root, meta, mods, 1,
                                   war_mech=g.war_mech, imma_war=g.imma_war)
        if B.w_gated_out(root, text, g):
            w = tok = False
    except Exception:
        return None
    return {"write": bool(w), "token": bool(tok), "read": r}


_EXIT_RE = re.compile(r"EXIT\b")      # `@P0 EXIT` does not match


def _oracle_source(rec: dict) -> "tuple[str, int] | None":
    """(PTX statement, SASS count) that produced the record's head, or None, from
    lineinfo; code past the first unguarded EXIT is out-of-line and ignored."""
    seq = rec.get("seq") or []
    lines = rec.get("seq_ptx_lines") or []
    end = next((i for i, x in enumerate(seq) if x and _EXIT_RE.match(str(x[0]).strip())), None)
    body = len(seq) if end is None else end + 1
    at = next((i for i, x in enumerate(seq[:body]) if x and x[0] == rec.get("sass")), None)
    if at is None or at >= len(lines) or lines[at] is None:
        return None
    ln = lines[at]
    stmts = [x.strip().rstrip(";").strip() for x in (rec.get("ptx_full") or "").split(";;")]
    if ln == rec.get("target_line"):
        text = (rec.get("ptx") or "").strip().rstrip(";").strip()
    elif 0 < ln <= len(stmts):
        text = stmts[ln - 1]
    else:
        return None
    if not text or text.startswith("."):
        return None
    return text, sum(1 for x in lines[:body] if x == ln)


def _ptx_links(inp, head: str) -> dict:
    """PTX links for a head: oracle lowerings, then up to CORPUS_LINK_CAP corpus co-attributions."""
    by_op = {}
    for rec in ((inp.ptx.get("oracle") or {}).get("sass_to_ptx") or {}).get(head) or []:
        src = _oracle_source(rec)
        if src is None:
            continue
        p, n_on = src
        opc = p.split()[0]
        cand = {"ptx": opc, "text": p, "sass": rec.get("sass"),
                "family": rec.get("family"), "n_sass": n_on,
                "seq": len(rec.get("seq") or [])}
        cur = by_op.get(opc)
        if cur is None or n_on < cur["n_sass"]:
            by_op[opc] = cand
    oracle = sorted(by_op.values(), key=lambda c: (c["n_sass"], c["ptx"]))
    corpus = []
    tot = inp.head_totals.get(head) or 0
    recorded = sorted(((inp.ptx.get("sass_to_ptx") or {}).get(head) or {}).items(),
                      key=lambda kv: -kv[1])
    for p, n in recorded[:CORPUS_LINK_CAP]:
        pt = inp.ptx_totals.get(p) or 0
        share = n / tot if tot else 0.0
        rev = n / pt if pt else 0.0
        corpus.append({"ptx": p, "n": n,
                       "share": round(share, 4), "reverse": round(rev, 4),
                       # high only when each side mostly means the other
                       "strength": round(math.sqrt(share * rev), 4)})
    return {"oracle": oracle, "corpus": corpus, "corpus_total": tot,
            "corpus_n": len(recorded)}


def ptx_bridge(inp) -> dict:
    """Each head's PTX links, opcodes only: head -> {exact, corpus}. The PTX <-> SASS page reads this
    before a mnemonic's document has come, so `_ptx_links` stays the one answer."""
    heads = {*((inp.ptx.get("oracle") or {}).get("sass_to_ptx") or {}), *(inp.ptx.get("sass_to_ptx") or {})}
    out = {}
    for head in sorted(heads):
        links = _ptx_links(inp, head)
        out[head] = {"exact": [c["ptx"] for c in links["oracle"]],
                     "corpus": [c["ptx"] for c in links["corpus"]]}
    return out


def _examples(inp, head: str) -> list:
    return [{k: e.get(k) for k in ("ptx", "sass", "cubin", "src", "n", "why") if e.get(k) is not None}
            for e in ((inp.ptx.get("examples") or {}).get(head) or [])[:3]]


def _compact_rw(r: "dict | None") -> "dict | None":
    if not r:
        return None
    return {"tier": r.get("tier"), "guessed": r.get("guessed", False),
            "unknown": r.get("unknown", False), "barrier": r.get("barrier", False),
            "bank": r.get("bank", False), "spelled": r.get("spelled", True),
            "ops": r.get("ops") or [], "error": r.get("error")}


class ResolveError(ValueError):
    """An input `resolve` refuses: `code` is bad_text, bad_ic, bad_context,
    unknown_arch, bad_lines or busy."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
