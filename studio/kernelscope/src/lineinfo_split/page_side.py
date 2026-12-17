"""Per-buffer L2 page sides (``fill = "page_side"``) and the chip's side hash (``fill =
"side_hash"``): KernelScope's half (docs/LAUNCH_PLAN.md §1.6b).

On a two-L2-side GPU a kernel computes any address's side of buffer ``w`` from two tables::

    page = (addr - (w_base & ~(2 MiB - 1))) >> 21
    side = page_side[page] ^ (__popc(addr & side_hash) & 1)

KernelBox measures both per run on that run's buffers (studio/kernelbox/docs/PAGE_SIDE.md); the serve only maps
the fill onto run_cubin@1 / ncu_profile@1 seed forms (:func:`run_seed`, :func:`ncu_seed`),
refuses what it can know up front (:func:`spec_refusal`, :func:`arch_refusal`), and verifies
every result (:func:`check_result`), since an older worker ignores the seed form. A table row
is a buffer row with ``init`` "page_side" (u8, ``page_side_of`` the target param, count
:func:`table_len`) or "side_hash" (u32, 1); ``page_side_labels: "absolute"`` asks for labels
calibrated to buffers on the two locality domains. Stdlib only, no kernelbox import (make api-check);
:func:`table_len` mirrors ``kernelbox.pageside.table_len`` (tests/test_page_side_wire.py).
"""
from __future__ import annotations

import hashlib
import struct
from typing import Dict, List, Optional

PAGE_SIDE = "page_side"
SIDE_HASH = "side_hash"
FILLS = (PAGE_SIDE, SIDE_HASH)
ELEM = {PAGE_SIDE: "u8", SIDE_HASH: "u32"}
PAGE_BYTES = 2 * 1024 * 1024
BLOCK_KIND = "page_side@1"
LABELS = ("relative", "absolute")
SPEC_KEYS = ("page_side_of", "page_side_labels")
#: content keys, meaningless on a measured table
_CONTENT_KEYS = ("seed", "salt", "value", "seed_bytes", "fill_sha256",
                 "fill_digest", "fill_params", "fast", "wrap", "expected")


def table_len(nbytes: int) -> int:
    """The most 2 MiB pages ``nbytes`` can touch at any alignment (the table's length); bytes
    past the real pages are 0xFF, so a kernel can detect a stray index."""
    return (int(nbytes) + 2 * PAGE_BYTES - 2) // PAGE_BYTES


def is_table(a) -> bool:
    return (isinstance(a, dict) and a.get("kind") == "buffer"
            and a.get("init") in FILLS)


def tables(args_spec) -> List[int]:
    return [pi for pi, a in enumerate(args_spec or ()) if is_table(a)]


def _nbytes(a: dict) -> int:
    from .abi import ELEM_BYTES
    return int(a.get("count") or 0) * ELEM_BYTES.get(a.get("elem"), 8)


def target_bytes(args_spec, pi: int) -> Optional[int]:
    """A page_side row's target size in bytes as the worker sizes it; None for side_hash."""
    a = args_spec[pi]
    if a.get("init") != PAGE_SIDE:
        return None
    return _nbytes(args_spec[a["page_side_of"]])


def pages_of(base_in_page: int, nbytes: int) -> int:
    """2 MiB pages spanned by ``nbytes`` starting ``base_in_page`` into a page."""
    return ((int(base_in_page) + int(nbytes) - 1) >> 21) + 1


def derived_count(args_spec, pi: int) -> int:
    a = args_spec[pi]
    if a.get("init") == SIDE_HASH:
        return 1
    return table_len(_nbytes(args_spec[a["page_side_of"]]))


def spec_refusal(args_spec) -> Optional[str]:
    """The refusal for a final args_spec's table rows, or None; the shared validator runs it so
    every path gives the same words."""
    for pi, a in enumerate(args_spec or ()):
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            continue
        init = a.get("init")
        if init not in FILLS:
            if any(k in a for k in SPEC_KEYS):
                return (f"args_spec[{pi}]: {[k for k in SPEC_KEYS if k in a]} "
                        "only mean something on a page_side/side_hash table")
            continue
        what = f"args_spec[{pi}] ({init})"
        if a.get("elem") != ELEM[init]:
            return (f"{what}: a {init} table is {ELEM[init]}, not "
                    f"{a.get('elem')}")
        stray = [k for k in _CONTENT_KEYS if k in a]
        if stray:
            return (f"{what}: {stray} have no meaning on a table the worker "
                    "measures — the fill takes no options")
        if isinstance(a.get("pack"), dict):
            return (f"{what}: a table cannot be packed — a pack group ships "
                    "as ONE buffer of literal bytes, and the worker writes "
                    "the measured table into a buffer of its own")
        lab = a.get("page_side_labels")
        if lab is not None and lab != "absolute":
            return (f"{what}: page_side_labels is 'absolute' or absent, not "
                    f"{lab!r}")
        if init == SIDE_HASH:
            if "page_side_of" in a:
                return f"{what}: side_hash describes the chip, not a buffer"
            if a.get("count") != 1:
                return f"{what}: side_hash is ONE u32, not count {a.get('count')}"
            continue
        t = a.get("page_side_of")
        if isinstance(t, bool) or not isinstance(t, int) \
                or not 0 <= t < len(args_spec):
            return f"{what}: page_side_of must name a parameter index, got {t!r}"
        ta = args_spec[t]
        if t == pi or not isinstance(ta, dict) or ta.get("kind") != "buffer":
            return (f"{what}: page_side_of {t} is not another buffer "
                    "parameter of this kernel")
        if is_table(ta):
            return (f"{what}: page_side_of {t} is itself a "
                    "page_side/side_hash table")
        if isinstance(ta.get("pack"), dict):
            return (f"{what}: its buffer {t} is packed (group "
                    f"{ta['pack'].get('group')!r}) — a pack group ships as "
                    "ONE buffer, so the member has no allocation of its own "
                    "to measure; unpack it")
        need = table_len(_nbytes(ta))
        if a.get("count") != need:
            return (f"{what}: the page_side of buffer {t} ({_nbytes(ta)} "
                    f"bytes) is u8 count {need} — the most 2 MiB pages it can "
                    f"touch at any alignment; count {a.get('count')} was "
                    "stated")
    return None


def arch_refusal(args_spec, arch: Optional[str]) -> Optional[str]:
    """Refused when the cubin's arch has one L2 side (``rsi_core.arches.l2_sides_refusal``);
    an unknown arch dispatches and the worker refuses."""
    if not arch or not tables(args_spec):
        return None
    from rsi_core.arches import l2_sides_refusal
    why = l2_sides_refusal(arch)
    if why is None:
        return None
    return f"{why}. Nothing ran: take the table(s) out of the plan"


def needs_absolute(args_spec, *, placed: bool) -> Optional[str]:
    """Why labels must be absolute, or None: relative labels are SM 0's side, while a place and
    the sm_side map use the locality domains' numbering, so beside either they could disagree
    unseen."""
    rows = [args_spec[pi] for pi in tables(args_spec)]
    if not any(a.get("init") == PAGE_SIDE for a in rows):
        return None
    if placed:
        return "this run places buffers ('places')"
    if any(a.get("page_side_labels") == "absolute" for a in rows):
        return "this run also ships an sm_side map"
    return None


#: run_cubin@1 output dtype per fill (not "int32": the evaluator refuses a side_hash not uint32)
RUN_DTYPE = {PAGE_SIDE: "uint8", SIDE_HASH: "uint32"}


def run_spec(a: dict) -> str:
    return f"{RUN_DTYPE[a['init']]};n={int(a['count'])}"


def run_seed(fill: str, target_output: Optional[int]) -> dict:
    if fill == SIDE_HASH:
        return {"fill": SIDE_HASH}
    return {"fill": PAGE_SIDE, "buffer": {"output": int(target_output)}}


def ncu_dwords(fill: str, target_dwords: Optional[int]) -> int:
    """An ncu_profile@1 table's dwords: the target's whole dwords (the worker refuses others)."""
    if fill == SIDE_HASH:
        return 1
    return -(-table_len(4 * int(target_dwords)) // 4)


def ncu_seed(fill: str, target_name: Optional[str]) -> dict:
    if fill == SIDE_HASH:
        return {"fill": SIDE_HASH}
    return {"fill": PAGE_SIDE, "buffer": str(target_name)}


def request(rows: list, *, form: str, absolute: Optional[str]) -> Optional[dict]:
    """What :func:`check_result` holds a result to, or None without tables. ``rows``: ``{param,
    fill, out, target, bytes}`` with output indexes (run) or buffer names (ncu)."""
    if not rows:
        return None
    return {"form": form, "tables": [dict(r) for r in rows],
            "absolute": absolute}


def refusal_of(res) -> Optional[str]:
    b = res.get("page_side") if isinstance(res, dict) else None
    if isinstance(b, dict) and b.get("refused"):
        return f"page_side refused on the worker: {b['refused']}"
    return None


def mask_sha256(side_hash) -> Optional[str]:
    """sha256 of the 4 table bytes for ``side_hash`` (``"0x1EF000"``), or None if not a u32 mask."""
    try:
        m = int(str(side_hash), 16)
    except (TypeError, ValueError):
        return None
    if not 0 <= m <= 0xFFFFFFFF:
        return None
    return hashlib.sha256(struct.pack("<I", m)).hexdigest()


def check_result(res: dict, req: Optional[dict], *,
                 hang: bool = False) -> Optional[str]:
    """The refusal for a result against its tables, or None. The echo is the check: an older
    worker seeds nothing, so absence refuses. ``hang``: a salvaged hang envelope carries the
    tables' block but no seed echo, so all else is checked."""
    if not req or not req.get("tables"):
        return None
    why = refusal_of(res)
    if why is not None:
        return why
    block = res.get("page_side")
    if not isinstance(block, dict):
        return ("this run asked for page_side/side_hash tables but the "
                "worker returned no 'page_side' block — an older kernelbox "
                "worker ignores the seed form and the kernel would read "
                "bytes nobody measured. Redeploy the KernelBox MCP server, "
                "or take the table(s) out of the plan")
    if block.get("kind") != BLOCK_KIND:
        return (f"the page_side block is {block.get('kind')!r}, not "
                f"{BLOCK_KIND!r}")
    run_uuid = (res.get("gpu") or {}).get("uuid") \
        if isinstance(res.get("gpu"), dict) else None
    if not run_uuid or block.get("uuid") != run_uuid:
        return (f"the page_side tables were measured on chip "
                f"{block.get('uuid')!r} but the run reports chip "
                f"{run_uuid!r}: tables describe one board's memory")
    labels = block.get("side_labels")
    if labels not in LABELS:
        return f"the page_side block's side_labels is {labels!r}"
    if req.get("absolute") and labels != "absolute":
        return (f"{req['absolute']}, so the page_side labels must be "
                f"absolute (the locality domains' numbering), and this run's "
                f"are {labels!r}: SM 0's own side could be either locality "
                "domain, so the tables could disagree with the placement or "
                "the map and still look right")
    if mask_sha256(block.get("side_hash")) is None:
        return (f"the page_side block's side_hash {block.get('side_hash')!r} "
                "is not a 32-bit hex mask")
    ncu = req.get("form") == "ncu"
    key = "buffer" if ncu else "output"
    rows = block.get("buffers")
    if not isinstance(rows, list):
        return "the page_side block carries no 'buffers' list"
    by_out: Dict = {}
    for r in rows:
        if isinstance(r, dict) and key in r:
            if r[key] in by_out:
                return (f"the page_side block has two rows for {key} "
                        f"{r[key]!r}")
            by_out[r[key]] = r
    echo = res.get("seeds")
    if hang:
        echo = None
    elif not isinstance(echo, list):
        return ("the worker did not echo the seed forms it applied, so the "
                "page_side/side_hash seeds cannot be confirmed")
    if echo is None:
        echo_of = None
    elif ncu:
        echo_of = {e.get("name"): e for e in echo if isinstance(e, dict)}
    else:
        echo_of = {i: e for i, e in enumerate(echo) if isinstance(e, dict)}
    hash_outs = block.get("hash_outputs")
    if not isinstance(hash_outs, list):
        hash_outs = []
    for t in req["tables"]:
        out, fill = t["out"], t["fill"]
        got = echo_of.get(out) if echo_of is not None else {"source": fill}
        if not isinstance(got, dict) or got.get("source") != fill:
            return (f"output {out!r}: sent a {fill} seed, the worker applied "
                    f"{(got or {}).get('source')!r}")
        if (ncu and fill == PAGE_SIDE and echo_of is not None
                and got.get("buffer") != t["target"]):
            return (f"buffer {out!r}: sent the page_side of {t['target']!r}, "
                    f"the worker echoed {got.get('buffer')!r}")
        if fill == SIDE_HASH:
            if out not in hash_outs:
                return (f"output {out!r} asked for the side hash and the "
                        "page_side block's hash_outputs do not name it")
            if not ncu and echo_of is not None and got.get("sha256") != \
                    mask_sha256(block.get("side_hash")):
                return (f"output {out!r}: the side_hash bytes the worker "
                        "wrote are not the mask its block reports")
            continue
        row = by_out.get(out)
        if row is None:
            return (f"output {out!r} asked for the page_side of "
                    f"{t['target']!r} and the page_side block has no row "
                    "for it")
        want_target = t["target"] if ncu else {"output": t["target"]}
        if row.get("target") != want_target:
            return (f"output {out!r}: the page_side row describes "
                    f"{row.get('target')!r}, not {want_target!r}")
        size = row.get("buffer_bytes" if ncu else "table_len")
        if size != t["bytes"]:
            return (f"output {out!r}: the page_side row is {size!r} bytes, "
                    f"the table buffer {t['bytes']}")
        pages, s0, s1 = (row.get("pages"), row.get("side0_pages"),
                         row.get("side1_pages"))
        if not all(isinstance(v, int) and not isinstance(v, bool)
                   for v in (pages, s0, s1)) or pages < 1 \
                or pages > t["bytes"] or s0 + s1 != pages:
            return (f"output {out!r}: the page_side row's page counts "
                    f"({pages!r} = {s0!r} + {s1!r}) are not a table of "
                    f"{t['bytes']} bytes")
        tb, bip = row.get("target_bytes"), row.get("base_in_page")
        if t.get("target_bytes") is not None and tb != t["target_bytes"]:
            return (f"output {out!r}: the page_side row describes a "
                    f"{tb!r}-byte target, the run's is {t['target_bytes']}")
        if not isinstance(bip, int) or isinstance(bip, bool) \
                or not 0 <= bip < PAGE_BYTES or not isinstance(tb, int) \
                or tb < 1 or pages != pages_of(bip, tb):
            return (f"output {out!r}: {pages!r} pages do not follow from a "
                    f"{tb!r}-byte target {bip!r} bytes into its first page")
        if not ncu and echo_of is not None and \
                got.get("sha256") != row.get("sha256"):
            return (f"output {out!r}: the bytes the worker seeded are not "
                    "the table its page_side row reports")
    return None


def provenance(block) -> Optional[dict]:
    """The compact run record: chip, hash, labels, and per table its target and page counts."""
    if not isinstance(block, dict) or block.get("refused") \
            or block.get("kind") != BLOCK_KIND:
        return None
    out = {k: block.get(k) for k in ("kind", "uuid", "side_hash",
                                     "side_labels", "hash_source",
                                     "known_side_hash", "calibration_note")
           if block.get(k) is not None}
    rows = []
    for r in block.get("buffers") or []:
        if isinstance(r, dict):
            rows.append({k: r.get(k) for k in (
                "output", "buffer", "target", "target_bytes", "pages",
                "base_in_page", "side0_pages", "side1_pages", "sha256")
                if k in r})
    out["buffers"] = rows
    out["hash_outputs"] = list(block.get("hash_outputs") or [])
    return out
