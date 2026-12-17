"""``POST /api/sass_banks``: the register-bank model of one posted SASS listing
(``lineinfo_split.bankmodel``; docs/BANK_MODEL.md), original, patched or a ktime
shard. Pure, and run in the serve process so it never queues behind a build.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from rsi_core import forksafe
import time
from collections import OrderedDict
from typing import NamedTuple, Optional, Tuple
from rsi_core import serve_mode

from .. import bankmodel, items, product_cache
from ..occupancy import canon_arch
from . import listing_src
from .validate import _ARCH_RE, _OpConfig, _exc_payload, _ms, refuse, \
    unknown_keys

_KEYS = frozenset({"arch", "function", "ic", "rw", "regs", "blocks", "edges",
                   "name", "patch_id", "format", "rows", "suggest"})
_MAX_ROWS = 200_000
_MAX_REGS = 1024
_Y_ROWS_MAX = 8   # a Y-drop candidate spans at most 8 Y rows, so each hunk names every Y row it would clear
_HEX32 = re.compile(r"^[0-9a-fA-F]{1,32}$")

# recent answers by (arch, law digest, port map, listing digest), so a re-render costs nothing
_MEMO_CAP = 8
_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()
_MEMO_LOCK = forksafe.fresh(threading.Lock())
_MEMO_EPOCH = 0

@items.on_forget_scope
def _forget_scope(root=None):
    global _MEMO_EPOCH
    with _MEMO_LOCK:
        _MEMO_EPOCH += 1
        _MEMO.clear()


def bank_caps() -> dict:
    """``/api/status`` ``sass_banks``: archs whose own law applies, those refused with why, the
    shared law every other SM arch follows (or why it is refused), or why none."""
    laws, refused = [], {}
    for arch in bankmodel.known_laws():
        try:
            bankmodel.law_for(arch)
            laws.append(arch)
        except bankmodel.LawError as e:
            refused[arch] = str(e)
    out = {"available": bool(laws), "laws": laws}
    if refused:
        out["refused"] = refused
    shared = bankmodel.shared_law()
    if shared is not None:
        out["shared"] = shared
    if not laws:
        out["unavailable_why"] = (bankmodel.law_file_problem()
                                  or f"no law this model can apply in "
                                     f"{bankmodel.LAW_PATH}")
    return out


def _bad(error: str) -> Tuple[int, dict]:
    return refuse(400, "request", "bad_request", error,
                  hint="post the listing's rows as the flow ships them: "
                       "ic (hex per flow idx), rw, regs, blocks, edges; "
                       "or send {name, function} (patch_id) for the one the pane shows")


class BankLaw(NamedTuple):
    """One arch's register-bank law, shared by sass_banks and sass_pipe. ``mode``: ``marginal``
    (the bank model times the reads, on every SM arch: one bank and reuse law on every SM, the
    owner's ruling of 2026-10-19) or ``none``. ``law_arch``: the arch itself."""
    law: object
    mode: str
    law_arch: Optional[str]
    why: Optional[str]


def resolve_bank_law(canon: str) -> BankLaw:
    """The bank law of ``canon`` (see :class:`BankLaw`); never raises."""
    try:
        law = bankmodel.law_for(canon)
    except bankmodel.LawError as e:
        return BankLaw(None, "none", None, str(e))
    return BankLaw(law, "marginal", canon, None)


_FORMATS = ("json", "text")


def _op_sass_banks(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Register-bank conflicts of one SASS listing: per row, the GPR reads
    per bank, the operand-reuse hits, and the stall cycles its bank
    conflicts cost with the reuse flags as encoded and without reuse, under
    the arch's measured law (docs/BANK_MODEL.md)."""
    t0 = time.monotonic()
    memo = product_cache.memory_memo(__name__, _MEMO)
    with _MEMO_LOCK:
        epoch = _MEMO_EPOCH
    err = unknown_keys(body, _KEYS, "sass_banks")
    if err:
        return err
    fmt = body.get("format", "json")
    if fmt not in _FORMATS:
        return _bad(f"'format' must be one of {', '.join(_FORMATS)}, got {fmt!r}")
    suggest = body.get("suggest", False)
    if not isinstance(suggest, bool):
        return _bad(f"'suggest' must be a boolean, got {suggest!r}")
    L = None
    if listing_src.by_name(body):
        posted = sorted(k for k in ("arch", "ic", "rw", "regs", "blocks", "edges") if k in body)
        if posted:
            return _bad(f"send the listing by 'name' or post it, not both (posted: {posted})")
        L, err = listing_src.load(cfg, body, "sass_banks")
        if err is not None:
            return err
        body = dict(listing_src.post_body(L), rows=body.get("rows"), format=fmt)
    elif "patch_id" in body:
        return _bad("'patch_id' reads a listing by name: send it with 'name' and 'function'")
    arch = body.get("arch")
    canon = canon_arch(arch) if isinstance(arch, str) else None
    if canon is None or not _ARCH_RE.match(canon):
        return _bad(f"'arch' must name an SM arch like sm_103a, got {arch!r}")
    ic, rw, regs = body.get("ic"), body.get("rw"), body.get("regs")
    blocks, edges = body.get("blocks"), body.get("edges")
    if not isinstance(ic, list) or not 0 < len(ic) <= _MAX_ROWS:
        return _bad(f"'ic' must be a list of 1..{_MAX_ROWS} encodings")
    window, err = listing_src.rows_window(body, len(ic))
    if err is not None:
        return err
    if window is not None and fmt != "text":
        return _bad("'rows' cuts the text form: send it with format \"text\"")
    if not isinstance(rw, list) or len(rw) != len(ic):
        return _bad("'rw' must be a list with one entry per 'ic' row")
    if not isinstance(regs, list) or len(regs) > _MAX_REGS \
            or not all(isinstance(r, str) for r in regs):
        return _bad(f"'regs' must be a list of at most {_MAX_REGS} names")
    if not isinstance(blocks, list) or not blocks \
            or not isinstance(edges, list):
        return _bad("'blocks' (non-empty) and 'edges' must be lists")
    # Basic blocks partition the rows, and the suggestion walk in the serve process costs the sum of
    # their spans, so overlapping copies of one long block would make it quadratic in the rows. A block
    # outside the rows is left to the flow's own "malformed" refusal below.
    spans = sum(b["last"] - b["first"] + 1 for b in blocks
                if isinstance(b, dict) and type(b.get("first")) is int and type(b.get("last")) is int
                and 0 <= b["first"] <= b["last"] < len(ic))
    if spans > 2 * len(ic):
        return _bad(f"'blocks' overlap: their spans cover {spans} rows of a {len(ic)}-row listing")
    ics = []
    for i, h in enumerate(ic):
        if h is None:
            ics.append(None)
        elif isinstance(h, str) and _HEX32.match(h):
            ics.append(int(h, 16))
        else:
            return _bad(f"ic[{i}] must be up to 32 hex digits or null")
    # the resolver sass_pipe reads too: own law, else the shared one, said
    bl = resolve_bank_law(canon)
    if bl.law is None:
        known = bankmodel.known_laws()
        code = "no_law" if (bl.why or "").startswith("no register-bank law") \
            else "bad_law"
        return refuse(200, "law", code, bl.why or f"no register-bank law for {canon}",
                      detail={"arch": canon, "laws": known})
    law = bl.law
    try:
        digest = hashlib.sha256(json.dumps(
            [ic, rw, regs, blocks, edges], separators=(",", ":"),
            sort_keys=True).encode()).hexdigest()
    except (TypeError, ValueError) as e:
        return _bad(f"the posted listing is not plain JSON: {e}")
    try:
        # memoized on the schema's identity; the arch's own port map (sm_86: sm_80's), whichever
        # entry's rules apply
        ports_of = bankmodel.schema_ports(canon, law)
    except bankmodel.PortsUnavailable as e:
        return refuse(200, "ports", "ports_unavailable", str(e),
                      detail={"arch": canon})
    pmap = getattr(ports_of, "__self__", ports_of)
    # the timing law too: a shared law's words come from it
    try:
        from .. import pipemodel as _pm
        tl = _pm.law_digest()
    except Exception:
        tl = None
    key = (canon, law.digest, bl.mode, tl, id(pmap), digest)
    with _MEMO_LOCK:
        hit = memo.get(key) if memo is not None else None
        if hit is not None and hit[0] is pmap:
            memo.move_to_end(key)
            hit = hit[1]
        else:
            hit = None
    if hit is None:
        # only validated listings are memoized
        try:
            listing = bankmodel.listing_from_flow(ics, rw, regs, blocks,
                                                  edges)
        except ValueError as e:
            return _bad(f"the posted flow is malformed: {e}")
        try:
            hit = bankmodel.analyze(law, listing, ports_of)
        except Exception as e:                   # never a traceback
            return 200, _exc_payload("model", e)
        hit["listing_sha256"] = digest
        hit["bank_mode"], hit["law_arch"] = bl.mode, bl.law_arch
        with _MEMO_LOCK:
            # the map object rides along, so its id cannot be reused while held
            if memo is not None and epoch == _MEMO_EPOCH:
                memo[key] = (pmap, hit)
                while len(memo) > _MEMO_CAP:
                    memo.popitem(last=False)
    out = dict(hit, ok=True, elapsed_ms=_ms(t0))
    if isinstance(body.get("function"), str):
        out["function"] = body["function"]
    if L is not None:
        out.update(L.head())
    sass_rows = body.get("sass")
    if not sass_rows and L is not None:
        sass_rows = L.by_idx()[1]
    if suggest:
        out["suggestions"] = _bank_suggestions(hit, ics, rw, regs, blocks, sass_rows)
    if fmt == "text":
        text = banks_text(out, sass_rows, window)
        keep = ("ok", "schema", "arch", "law_arch", "bank_mode",
                "n", "banks", "name", "function", "patch_id", "listing", "listing_sha256",
                "suggestions", "elapsed_ms")
        out = {k: out[k] for k in keep if k in out}
        out["window"] = list(window) if window else None
        out["text"] = text
    return 200, out


_CTRL_RISK_OPS = frozenset({"BRA", "BRX", "JMP", "JMX", "EXIT", "RET", "CALL", "BAR", "BSYNC", "BSSY", "DEPBAR", "WARPSYNC", "YIELD"})


def _is_ctrl_flow_sass(line: Optional[str]) -> bool:
    if not line:
        return False
    s = line.strip()
    s = re.sub(r"^(?:/\*[^*]*\*/\s*|\[[^\]]+\]\s*|\{[^{}]*\}\s*|@!?\S+\s+)+", "", s)
    op = s.split(None, 1)[0].split(".", 1)[0].upper() if s else ""
    return op in _CTRL_RISK_OPS


def _row_writes(rw: list, regs: list) -> list:
    col_gpr = []
    for rname in regs:
        m = re.fullmatch(r"R(\d+)", str(rname).strip())
        col_gpr.append(int(m.group(1)) if m else None)
    out = []
    for marks in rw:
        wr = set()
        for ci, code in (marks or ()):
            if isinstance(ci, int) and 0 <= ci < len(col_gpr) and code in (0, 2):
                g = col_gpr[ci]
                if g is not None:
                    wr.add(g)
        out.append(wr)
    return out


def _conflict_reduction(row_uncached_regs: list, drop_reg: Optional[int], nb: int, flip_reg: Optional[int] = None) -> int:
    counts_before = [0] * nb
    counts_after = [0] * nb
    seen_b: set = set()
    seen_a: set = set()
    for r in row_uncached_regs:
        if r not in seen_b:
            seen_b.add(r)
            counts_before[r % nb] += 1
        if drop_reg is not None and r == drop_reg:
            continue
        rb = (r + 1) % nb if (flip_reg is not None and r == flip_reg) else (r % nb)
        if (r, rb) not in seen_a:
            seen_a.add((r, rb))
            counts_after[rb] += 1
    cb = max(0, max(counts_before) - 1) if counts_before else 0
    ca = max(0, max(counts_after) - 1) if counts_after else 0
    return cb - ca


def _bank_suggestions(hit: dict, ics: list, rw: list, regs: list, blocks: list, sass) -> dict:
    """Compute safe intra-block `.reuse` hunks, safe `Y`-drop hunks, and top parity-flip GPR targets."""
    nb = int(hit.get("banks") or 2)
    n = int(hit.get("n") or 0)
    at = hit.get("at") or []
    ops = hit.get("ops") or []
    conf = hit.get("conf") or []
    writes_per_row = _row_writes(rw, regs)

    # Row ops & uncached reads
    row_reads = []
    row_uncached = []
    for i in range(n):
        sl = ops[3 * at[i] : 3 * at[i + 1]] if i + 1 < len(at) else []
        rr = []
        ur = []
        for x in range(0, len(sl), 3):
            reg, port, fl = sl[x], sl[x + 1], sl[x + 2]
            if fl & bankmodel.F_SECOND:
                continue
            if 0 <= port < 4:
                rr.append((reg, port, fl))
            if not (fl & bankmodel.F_HIT):
                ur.append(reg)
        row_reads.append(rr)
        row_uncached.append(ur)

    reuse_hunks = []
    yield_drop_hunks = []
    seen_reuse = set()
    seen_ydrop = set()

    for b in blocks:
        if not isinstance(b, dict):
            continue
        first, last = b.get("first"), b.get("last")
        if not isinstance(first, int) or not isinstance(last, int) or first < 0 or last >= n or first > last:
            continue
        clean_port: dict = {}     # port -> (row_j, reg)
        # port -> [row_j, reg, the Y rows between]: a candidate is dropped past _Y_ROWS_MAX Y rows, so each row costs
        # O(1) in the serve process however long a run of Y rows is, and every hunk offered names all its Y rows
        yblocked_port: dict = {}

        for i in range(first, last + 1):
            ic_val = ics[i] if i < len(ics) else None
            if isinstance(ic_val, str):
                ic_val = int(ic_val, 16)
            if ic_val is not None:
                stall, yld, _nib, _pred = bankmodel._control(ic_val)
            else:
                stall, yld = 1, 1  # conservative: unknown encoding may yield
            is_ctrl = _is_ctrl_flow_sass(sass[i] if isinstance(sass, list) and i < len(sass) else None)
            has_conf = (2 * i < len(conf)) and float(conf[2 * i] or 0) > 0

            if has_conf:
                for reg, port, fl in row_reads[i]:
                    if fl & bankmodel.F_HIT:
                        continue
                    saved = _conflict_reduction(row_uncached[i], reg, nb)
                    if saved <= 0:
                        continue
                    cp = clean_port.get(port)
                    if cp is not None and cp[1] == reg and (cp[0], i, reg, port) not in seen_reuse:
                        seen_reuse.add((cp[0], i, reg, port))
                        reuse_hunks.append({
                            "row": cp[0],
                            "target_row": i,
                            "reg": f"R{reg}",
                            "port": bankmodel.PORT_NAMES[port],
                            "est_conflict_cy_saved": saved,
                        })
                    else:
                        yb = yblocked_port.get(port)
                        if yb is not None and yb[1] == reg and yb[2] and (yb[2][0], i, reg) not in seen_ydrop:
                            seen_ydrop.add((yb[2][0], i, reg))
                            yield_drop_hunks.append({
                                "row": yb[2][0],
                                "source_row": yb[0],
                                "target_row": i,
                                "reg": f"R{reg}",
                                "port": bankmodel.PORT_NAMES[port],
                                "y_rows": list(yb[2]),
                                "est_conflict_cy_saved": saved,
                            })

            # Apply writes/control/yield transitions AFTER evaluating row i's reads
            wset = writes_per_row[i] if i < len(writes_per_row) else set()
            if is_ctrl:
                clean_port.clear()
                yblocked_port.clear()
                continue
            for p_k in list(clean_port):
                if clean_port[p_k][1] in wset:
                    del clean_port[p_k]
            for p_k in list(yblocked_port):
                if yblocked_port[p_k][1] in wset:
                    del yblocked_port[p_k]

            # a stall-zero row keeps its Y, because no word encodes S0 without it (inline_sass/syntax.py refuses
            # S0 and S12..S15 without Y)
            safe_ydrop_row = (ic_val is not None) and (yld == 1) and (1 <= stall <= 2)
            if yld == 1:
                if safe_ydrop_row:
                    # Migrate active clean_port entries to yblocked_port with this Y row recorded
                    for p_k, (rj, rreg) in list(clean_port.items()):
                        yblocked_port[p_k] = [rj, rreg, [i]]
                    for p_k in list(yblocked_port):
                        yb = yblocked_port[p_k]
                        if yb[2][-1] == i:       # rows only grow, so only an entry made just above holds i
                            continue
                        if len(yb[2]) >= _Y_ROWS_MAX:
                            del yblocked_port[p_k]
                        else:
                            yb[2].append(i)
                else:
                    yblocked_port.clear()
                clean_port.clear()

            # Register row i's reads onto ports (never record a reg overwritten in the same row)
            for reg, port, _fl in row_reads[i]:
                if reg in wset:
                    clean_port.pop(port, None)
                    yblocked_port.pop(port, None)
                    continue
                if yld == 0:
                    clean_port[port] = (i, reg)
                    yblocked_port.pop(port, None)
                elif safe_ydrop_row:
                    yblocked_port[port] = [i, reg, [i], 1]

    # Top GPR parity-flip candidates evaluated globally across all reading rows
    conflict_gpr_rows: dict = {}
    all_gpr_rows: dict = {}
    for i in range(n):
        ur = row_uncached[i]
        has_conf = (2 * i < len(conf)) and float(conf[2 * i] or 0) > 0
        for r in set(ur):
            all_gpr_rows.setdefault(r, []).append(i)
            if has_conf:
                conflict_gpr_rows.setdefault(r, []).append(i)

    parity_flips = []
    for r, crows in conflict_gpr_rows.items():
        if not crows:
            continue
        delta = sum(_conflict_reduction(row_uncached[ri], None, nb, flip_reg=r) for ri in all_gpr_rows[r])
        if delta > 0:
            parity_flips.append({
                "reg": f"R{r}",
                "from_bank": r % nb,
                "to_bank": (r + 1) % nb,
                "rows_affected": len(all_gpr_rows[r]),
                "est_conflict_cy_saved": delta,
            })
    parity_flips.sort(key=lambda x: (-x["est_conflict_cy_saved"], int(x["reg"][1:])))
    return {
        "reuse_hunks": reuse_hunks[:16],
        "yield_drop_hunks": yield_drop_hunks[:16],
        "parity_flips": parity_flips[:8],
    }


def banks_text(res: dict, sass, window=None) -> str:
    """One line a row: ``[idx] reads hits conf stall sass``."""
    nb = res["banks"]
    n = res["n"]
    lo, hi = window if window else (0, n)
    kinds = {bankmodel.K_UNKNOWN: "unknown", bankmodel.K_OUTSIDE: "outside"}
    head = [f"sass_banks {res.get('arch')}: {n} rows, {nb} banks"
            + (f", rows idx {lo}..{hi - 1}" if window else "")
            + f"; law {res.get('law_arch') or (res.get('law') or {}).get('arch')}",
            "legend: [idx] is 0-based (the UI's # is idx + 1). reads: register-file reads per bank "
            "(bank = register parity; IMAD.WIDE: first pass), reuse as encoded; hits: registers the reuse cache serves "
            "(port); conf/stall: conflict cycles and the stall they cost, with reuse."]
    reasons = res.get("reasons") or []
    out = []
    for i in range(lo, hi):
        kd = res["kind"][i]
        if kd == bankmodel.K_NONE:
            continue
        txt = (sass[i] if isinstance(sass, list) and i < len(sass) and sass[i] else "") or ""
        if kd in kinds:
            w = res["why"][i]
            why = reasons[w] if isinstance(w, int) and 0 <= w < len(reasons) else ""
            out.append(f"[{i}] {kinds[kd]}: {why}  {txt}".rstrip())
            continue
        rd = res["reads"][2 * nb * i:2 * nb * i + nb]
        ops = res["ops"][3 * res["at"][i]:3 * res["at"][i + 1]]
        for x in range(0, len(ops), 3):
            if ops[x + 2] & bankmodel.F_SECOND:
                rd[ops[x] % nb] -= 1
        hits = [f"R{ops[x]}.{bankmodel.PORT_NAMES[ops[x + 1]] if 0 <= ops[x + 1] < 4 else '?'}"
                for x in range(0, len(ops), 3) if ops[x + 2] & bankmodel.F_HIT]
        cs = f"{_cyc(res['conf'][2 * i])} {_cyc(res['stall'][2 * i])}"
        out.append(f"[{i}] {'/'.join(map(str, rd))} {','.join(hits) or '-'} "
                   f"{cs}  {txt}".rstrip())
    sugg = res.get("suggestions")
    if isinstance(sugg, dict):
        out.append("suggestions:")
        for h in (sugg.get("reuse_hunks") or ())[:6]:
            out.append(f"  reuse: set .reuse on row [{h['row']}] {h['reg']}.{h['port']} -> helps [{h['target_row']}] (-{h['est_conflict_cy_saved']}cy)")
        for h in (sugg.get("yield_drop_hunks") or ())[:6]:
            out.append(f"  yield_drop: drop Y on row [{h['row']}] (allows {h['reg']}.{h['port']} .reuse -> [{h['target_row']}], -{h['est_conflict_cy_saved']}cy)")
        for p in (sugg.get("parity_flips") or ())[:6]:
            out.append(f"  parity_flip: {p['reg']} bank {p['from_bank']}->{p['to_bank']} ({p['rows_affected']} rows, -{p['est_conflict_cy_saved']}cy)")
    return "\n".join(head + out) + "\n"


def _cyc(v) -> str:
    v = round(float(v or 0), 2)
    return str(int(v)) if v == int(v) else str(v)
