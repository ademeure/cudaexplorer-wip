"""Data-driven Modal GPU catalog (``data/gpu_catalog.json``, found by ``data_files``): adding a
GPU or a price is a JSON edit. Code enforces two invariants: each ``gpu_type``'s ``sm_arch``
equals what ``gpu_arch.modal_gpu_to_sm_arches`` resolves, and ``default_gpu_type`` is an entry.
``catalog_response`` narrows it to the real device and drops prices on self-owned hardware.
``boards`` holds the facts of GPUs no Modal label routes to, found only by device name."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache

from rsi_core.arches import ALL_ARCHS, arch_accepts

from .gpu_arch import OLD_GPU_LABELS, modal_gpu_to_sm_arches, normalize_gpu_label  # noqa: F401 (re-exported)
from .data_files import data_path


class GpuCatalogError(ValueError):
    """The catalog file is missing, unparseable, or violates an invariant."""


def _validate(cat: dict) -> dict:
    if not isinstance(cat, dict):
        raise GpuCatalogError(f"gpu_catalog.json must be an object, got {type(cat).__name__}")
    if cat.get("schema") != "kernelbox/gpu_catalog@1":
        raise GpuCatalogError(
            f"gpu_catalog.json schema must be 'kernelbox/gpu_catalog@1', "
            f"got {cat.get('schema')!r}")
    gpus = cat.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        raise GpuCatalogError("gpu_catalog.json: 'gpus' must be a non-empty list")
    seen, boards = set(), {}
    for i, g in enumerate(gpus):
        if not isinstance(g, dict):
            raise GpuCatalogError(f"gpus[{i}] must be an object")
        label = g.get("gpu_type")
        if not isinstance(label, str) or not label:
            raise GpuCatalogError(f"gpus[{i}].gpu_type must be a non-empty string")
        if label in seen:
            raise GpuCatalogError(f"duplicate gpu_type {label!r} in catalog")
        seen.add(label)
        try:
            arches = modal_gpu_to_sm_arches(label)
        except ValueError as exc:               # gpu_arch maps no such label
            raise GpuCatalogError(f"gpus[{i}] ({label}): {exc}") from exc
        if g.get("sm_arch") not in arches:
            raise GpuCatalogError(
                f"gpus[{i}] ({label}): catalog sm_arch {g.get('sm_arch')!r} "
                f"disagrees with gpu_arch mapping {arches}")
        price = g.get("price_per_hour_usd")
        if not isinstance(price, (int, float)) or price <= 0:
            raise GpuCatalogError(
                f"gpus[{i}] ({label}): price_per_hour_usd must be > 0")
        # Optional (an unverified count is omitted and symbolic grids
        # refuse), but sane when present.
        num_sms = g.get("num_sms")
        if num_sms is not None and (isinstance(num_sms, bool)
                                    or not isinstance(num_sms, int)
                                    or not 1 <= num_sms <= 4096):
            raise GpuCatalogError(
                f"gpus[{i}] ({label}): num_sms must be an int 1..4096 "
                "(the device SM count) or absent")
        _validate_facts(g.get("facts"), label)
        board = fact_value(g.get("facts"), "device_name")
        if isinstance(board, str):
            # one board, one entry: a result's facts are looked up by the board that ran (device_facts)
            if board.strip().lower() in boards:
                raise GpuCatalogError(f"gpus[{i}] ({label}): device_name {board!r} is also "
                                      f"{boards[board.strip().lower()]}'s")
            boards[board.strip().lower()] = label
    default = cat.get("default_gpu_type")
    if default not in seen:
        raise GpuCatalogError(
            f"default_gpu_type {default!r} is not a catalog gpu_type {sorted(seen)}")
    # GPUs no Modal label routes to (a self-hosted server's board): served only by a local backend
    # whose device names one (catalog_response), so their label is no Modal label and they carry
    # no price
    extra = cat.get("boards", [])
    if not isinstance(extra, list):
        raise GpuCatalogError("gpu_catalog.json: 'boards' must be a list")
    labels = {s.lower() for s in seen}
    for i, b in enumerate(extra):
        label = f"boards[{i}]"
        if not isinstance(b, dict) or not {"gpu_type", "sm_arch", "facts"} <= set(b) \
                or set(b) - {"gpu_type", "sm_arch", "num_sms", "facts"}:
            raise GpuCatalogError(f"{label} must be an object of gpu_type, sm_arch, facts and "
                                  "an optional num_sms")
        name = b["gpu_type"]
        if not isinstance(name, str) or not name.strip() or name.strip().lower() in labels:
            raise GpuCatalogError(f"{label}: gpu_type {name!r} must be a new, non-empty label")
        labels.add(name.strip().lower())
        try:
            modal_gpu_to_sm_arches(name)
        except ValueError:
            pass
        else:
            raise GpuCatalogError(f"{label}: {name!r} is a Modal label, so its GPU belongs in gpus")
        n = b.get("num_sms")
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 4096):
            raise GpuCatalogError(f"{label} ({name}): num_sms must be an int 1..4096 or absent")
        if b["sm_arch"] not in ALL_ARCHS:
            raise GpuCatalogError(f"{label}: sm_arch {b['sm_arch']!r} is not in the arch fleet")
        _validate_facts(b["facts"], label)
        board = fact_value(b["facts"], "device_name")
        if not isinstance(board, str) or not board.strip():
            raise GpuCatalogError(f"{label}: facts.device_name must name the board")
        if board.strip().lower() in boards:
            raise GpuCatalogError(f"{label}: device_name {board!r} is also "
                                  f"{boards[board.strip().lower()]}'s")
        boards[board.strip().lower()] = label
    return cat


# A fact is a vendor number or one measured here.
FACT_KINDS = ("spec", "measured")


def _validate_facts(facts, label: str) -> None:
    """Optional facts are each ``{value, kind, source}``: an
    untraceable fact is worse than none."""
    if facts is None:
        return
    if not isinstance(facts, dict) or not facts:
        raise GpuCatalogError(f"{label}: facts must be a non-empty object")
    for name, f in facts.items():
        if not isinstance(f, dict) or "value" not in f:
            raise GpuCatalogError(f"{label}: facts.{name} must be "
                                  "{value, kind, source}")
        if f.get("kind") not in FACT_KINDS:
            raise GpuCatalogError(f"{label}: facts.{name}.kind must be one "
                                  f"of {FACT_KINDS}")
        src = f.get("source")
        if not isinstance(src, str) or len(src.strip()) < 8:
            raise GpuCatalogError(f"{label}: facts.{name} needs a source "
                                  "(where the number comes from)")
        if set(f) - {"value", "kind", "source"}:
            raise GpuCatalogError(f"{label}: facts.{name} has unknown keys "
                                  f"{sorted(set(f) - {'value', 'kind', 'source'})}")


@lru_cache(maxsize=1)
def load_catalog() -> dict:
    """Load and validate the catalog once per process. Every way it can fail raises
    GpuCatalogError with the reason: a missing, unreadable or unparseable file, and a catalog
    that breaks an invariant (an unmapped label among them). A failed load is not cached."""
    try:
        path = data_path("gpu_catalog.json")
        with open(path, encoding="utf-8") as f:
            cat = json.load(f)
    except FileNotFoundError as exc:            # data_files.DataFileMissing among them
        raise GpuCatalogError(f"gpu catalog missing: {exc}") from exc
    except OSError as exc:                      # a directory, a permission, an I/O error
        raise GpuCatalogError(f"gpu catalog unreadable: {exc}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise GpuCatalogError(f"gpu catalog unparseable: {exc}") from exc
    return _validate(cat)


def catalog_gpu_types() -> tuple[str, ...]:
    return tuple(g["gpu_type"] for g in load_catalog()["gpus"])


def default_gpu_type() -> str:
    return load_catalog()["default_gpu_type"]


def gpu_entry(gpu_type: str) -> dict:
    """The entry for ``gpu_type`` (exact, then case-insensitive; the old "H100!" is "H100"), a
    board's among them; raises GpuCatalogError when absent."""
    cat = load_catalog()
    gpus = cat["gpus"] + cat.get("boards", [])
    gpu_type = normalize_gpu_label(gpu_type)
    for g in gpus:
        if g["gpu_type"] == gpu_type:
            return dict(g)
    lowered = str(gpu_type).lower()
    for g in gpus:
        if g["gpu_type"].lower() == lowered:
            return dict(g)
    raise GpuCatalogError(
        f"gpu_type {gpu_type!r} not in catalog {list(catalog_gpu_types())}")


def device_facts(*, device_name: str | None = None,
                 gpu_type: str | None = None) -> dict | None:
    """The device facts (``{name: {value, kind, source}}``) for the board a result names, or
    None. ``device_name`` must equal an entry's ``facts.device_name`` (case-insensitive):
    two editions share an arch and label but not memory, and no two entries name one board
    (_validate), so the board alone decides. ``gpu_type`` picks its entry only when no board
    is named. A board no Modal label routes to (``boards``) is found by its name alone."""
    cat = load_catalog()
    gpus = cat["gpus"]
    if device_name:
        want = str(device_name).strip().lower()
        for g in gpus + cat.get("boards", []):
            f = g.get("facts") or {}
            name = (f.get("device_name") or {}).get("value")
            if isinstance(name, str) and name.strip().lower() == want:
                return {k: dict(v) for k, v in f.items()}
        return None
    if gpu_type:
        try:
            f = gpu_entry(gpu_type).get("facts")
        except GpuCatalogError:
            return None
        return {k: dict(v) for k, v in f.items()} if f else None
    return None


def result_gpu_name(gpu_type: str | None, device_name: str | None) -> str | None:
    """The actual board, or its routing label when that label names the same board.

    A result without device identity keeps its recorded label. Architecture agreement
    alone never establishes board identity.
    """
    dev = str(device_name or "").strip()
    if not dev:
        return gpu_type
    if gpu_type:
        try:
            entry = gpu_entry(gpu_type)
        except GpuCatalogError:
            pass
        else:
            board = fact_value(entry.get("facts"), "device_name")
            if isinstance(board, str) and board.strip().lower() == dev.lower():
                return gpu_type
    return dev


def board_mismatch_note(gpu_type: str | None, device_name: str | None, *,
                        backend: str = "modal",
                        default: bool = False) -> str | None:
    """A result's ``gpu.note`` when the board that ran is not the catalog's for ``gpu_type``
    (a pool that hands out more than one board), else None, including when either name is unknown.
    ``default``: the caller omitted gpu_type."""
    dev = str(device_name or "").strip()
    if not gpu_type or not dev:
        return None
    try:
        entry = gpu_entry(gpu_type)
    except GpuCatalogError:
        return None
    board = fact_value(entry.get("facts"), "device_name")
    if not isinstance(board, str) or board.strip().lower() == dev.lower():
        return None
    label = entry["gpu_type"]
    asked = f"{label} (the server's default)" if default else label
    pool = (f"Modal's {label} pool also hands out other boards. "
            if backend == "modal" else "")
    return (f"asked for {asked}, ran on {dev}, not the catalog's {board}. "
            f"{pool}Memory size, bandwidth or SM count can differ from the "
            f"{label} entry's, so cite gpu.device_name with any number.")


def fact_value(facts: dict | None, name: str):
    f = (facts or {}).get(name)
    return f.get("value") if isinstance(f, dict) else None


def roof_report(nbytes: int, seconds: float, facts: dict | None) -> dict:
    """Achieved bandwidth and its percent of the measured copy roof and the DRAM spec peak. Over
    100% means a wrong byte count or L2 data, and the report says so."""
    if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
        raise ValueError("bytes must be a positive int")
    if not seconds or seconds <= 0:
        raise ValueError("the time must be positive")
    gbps = nbytes / seconds / 1e9
    out = {"bytes": nbytes, "achieved_gbps": gbps}
    for key, name in (("copy_roof_gbps", "pct_of_copy_roof"),
                      ("dram_peak_gbps", "pct_of_dram_peak")):
        roof = fact_value(facts, key)
        if isinstance(roof, (int, float)) and roof > 0:
            out[key] = roof
            out[name] = 100.0 * gbps / roof
    over = [k for k in ("pct_of_copy_roof", "pct_of_dram_peak")
            if out.get(k, 0) > 100.0]
    if over:
        out["over_roof"] = ("above the DRAM roof: count only the bytes the "
                            "kernel moves to and from DRAM, or the data was "
                            "served from L2")
    return out


def machine_doc() -> str:
    """kbox_help('machine'): every catalog GPU's device facts with kind and source, generated."""
    lines = ["# Machine facts",
             "",
             "Device facts for speed-of-light work, from the GPU catalog "
             "(the gpu_catalog tool). `spec` is a vendor number; "
             "`measured` was measured on the named board. A run's result "
             "carries its board's facts as `gpu.facts` (matched by "
             "`gpu.device_name`, never by arch alone), and `gpu.l2_bytes` "
             "is the device attribute. Compare measured throughput to the "
             "copy roof for that exact board.",
             ""]
    cat = load_catalog()
    for g in cat["gpus"] + cat.get("boards", []):
        facts = g.get("facts")
        if not facts or set(facts) == {"device_name"}:
            # A board name is the match key, not a fact.
            continue
        name = fact_value(facts, "device_name") or g.get("display_name")
        lines += [f"## {g['gpu_type']} ({g['sm_arch']}): {name}", ""]
        for key, f in facts.items():
            if key == "device_name":
                continue
            lines.append(f"- `{key}` = {json.dumps(f['value'])} "
                         f"({f['kind']}): {f['source']}")
        lines.append("")
    if len(lines) == 6:
        lines.append("No catalog GPU carries device facts yet.")
    return "\n".join(lines).rstrip() + "\n"


def gpu_type_to_sm_arch(gpu_type: str) -> str:
    return gpu_entry(gpu_type)["sm_arch"]


def gpu_num_sms(gpu_type: str):
    """The catalog's SM count for ``gpu_type``, or None (callers refuse symbolic grids, never
    guess). Raises GpuCatalogError for an unknown label."""
    n = gpu_entry(gpu_type).get("num_sms")
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def gpu_domain_num_sms(gpu_type: str):
    """The measured SM count of one locality domain of ``gpu_type`` (its ``locality_domain_sms``
    fact: what an exec_side worker runs on), or None when no measurement gives one. Raises
    GpuCatalogError for an unknown label."""
    n = fact_value(gpu_entry(gpu_type).get("facts"), "locality_domain_sms")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


def gpu_price_per_hour(gpu_type) -> float | None:
    """The catalog's USD per hour for ``gpu_type`` (a ``B200:2`` count multiplies it), or None
    when the catalog prices no such type."""
    name, sep, count = str(gpu_type or "").strip().partition(":")
    n = 1
    if sep:
        try:
            n = int(count)
        except ValueError:
            return None
        if n < 1:
            return None
    try:
        price = gpu_entry(name).get("price_per_hour_usd")
    except GpuCatalogError:
        return None
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        return None
    return price * n


# The GPU idle window's cost line: what one run's idle tail (a warm pool's billed seconds after the
# run) costs. KernelBox's gpu_warm replies, the KernelScope page and both CLIs (kbox run,
# lineinfo-split) show it. Its words are the owner's: the full bill, the container's stop
# time included. They are written once here and once in the JS twin,
# studio/kernelscope/webui/idletail.js, which a KernelScope test runs against this one
# (tests/test_idle_tail_parity.py).
#
# A container stops when its wait for the next input ends, about 2 to 15 s past the window
# (studio/kernelbox/ENV_VARS.md, KBOX_TRUSTED_GPU_IDLE_S: 12.1 s and 24.5 s after the last run at a
# 10 s window on production L4, v509), so the figure adds the middle of that range.
IDLE_STOP_DELAY_S = 8.5
# Modal's shortest scaledown window: a window of 0 or 1 s applies as this.
IDLE_WINDOW_FLOOR_S = 2
# How the stop time is estimated, in one sentence for the help text wherever the window is set.
IDLE_STOP_NOTE = ("Modal stops the container when its wait for the next input ends, about 2 to "
                  f"15 s after the window, so the cost counts an {IDLE_STOP_DELAY_S:g} s average.")


def idle_tail_line(price_per_hour_usd, gpu_label, window_s) -> tuple:
    """(USD or None, sentence) for one run's idle tail with a ``window_s`` window on
    ``gpu_label`` at ``price_per_hour_usd`` (None: the price is unknown). The figure is the price
    per second times the applied window plus IDLE_STOP_DELAY_S; the sentence rounds it to the
    cent, and says "under 0.01 USD" below one."""
    w = int(window_s)
    if w < IDLE_WINDOW_FLOOR_S:
        head = ("lets the GPU go right after each run "
                f"(Modal keeps it about {IDLE_WINDOW_FLOOR_S} s)")
    else:
        head = f"keeps the GPU warm for {w} s after each run"
    gpu = gpu_label or "the GPU"
    if price_per_hour_usd is None:
        return None, f"{head}: the price of {gpu} is unknown"
    usd = price_per_hour_usd / 3600 * (max(w, IDLE_WINDOW_FLOOR_S) + IDLE_STOP_DELAY_S)
    cents = math.floor(usd * 100 + 0.5)     # half up, as the JS twin rounds
    cost = "under 0.01 USD" if usd < 0.01 else f"about {cents // 100}.{cents % 100:02d} USD"
    return round(usd, 4), f"{head}: {cost} each time on {gpu}, including the container's stop time"


def idle_tail_cost(gpu_type, window_s) -> tuple:
    """(USD or None, sentence): what one run's idle tail costs on ``gpu_type`` with a
    ``window_s`` idle window, at the catalog's price (idle_tail_line). A type the catalog does
    not price says so."""
    return idle_tail_line(gpu_price_per_hour(gpu_type), gpu_type, window_s)


def open_gpu_types() -> tuple[str, ...]:
    """GPU types non-admin callers may select, from ``KBOX_MCP_OPEN_GPU_TYPES`` read per call,
    fail-closed: unset, empty or "none" keeps gpu_type admin-only (a forgotten knob must not
    hand out the priciest GPUs), "all" the whole catalog, else exactly the listed labels."""
    raw = os.environ.get("KBOX_MCP_OPEN_GPU_TYPES")
    if raw is None:
        return ()
    raw = raw.strip()
    if not raw or raw.lower() == "none":
        return ()
    if raw.lower() == "all":
        return catalog_gpu_types()
    # a board's label too: named, it opens that board on the local box it serves
    known = set(catalog_gpu_types()) | {b["gpu_type"] for b in load_catalog().get("boards", [])}
    out = []
    for tok in raw.split(","):
        tok = normalize_gpu_label(tok.strip())
        if not tok:
            continue
        if tok not in known:
            raise GpuCatalogError(
                f"KBOX_MCP_OPEN_GPU_TYPES entry {tok!r} is not a catalog "
                f"gpu_type {sorted(known)}")
        if tok not in out:
            out.append(tok)
    return tuple(out)


def catalog_response(*, admin: bool, server_default: str | None = None,
                     gpu_backend: str = "modal",
                     device: dict | None = None) -> dict:
    """The MCP ``gpu_catalog`` payload: the catalog, the caller's selectable types and the
    effective default. Off Modal (``gpu_backend``) prices are dropped. ``device``
    (``{"sm_arch", "device_name"}``, ``{"error"}`` or None) narrows selection to its arch,
    since local hardware never retargets, and makes the entry naming its board the default (a
    ``boards`` one is then served too); entries are never dropped, as consumers map gpu_type to
    sm_arch through them."""
    cat = load_catalog()
    open_types = set(open_gpu_types())
    probe_error = (device or {}).get("error")
    dev_arch = None if probe_error else (device or {}).get("sm_arch")
    # The real device's SM count: an arch-matched entry may be another product (an sm_89
    # box is not necessarily an L4).
    dev_sms = None if probe_error else (device or {}).get("num_sms")
    dev_name = None if probe_error else (device or {}).get("device_name")
    if (isinstance(dev_sms, bool) or not isinstance(dev_sms, int)
            or dev_sms < 1):
        dev_sms = None
    # A local box's entry is the one naming its board, before any of its arch: by arch
    # alone an RTX 5070 was served as RTX-PRO-6000. A board no Modal label routes to counts too.
    named = None
    if gpu_backend != "modal" and dev_arch is not None and isinstance(dev_name, str) \
            and dev_name.strip():
        want = dev_name.strip().lower()
        named = next((g for g in cat["gpus"] + cat.get("boards", [])
                      if g["sm_arch"] == dev_arch and str(fact_value(g.get("facts"), "device_name")
                                                          or "").strip().lower() == want), None)
    rows = list(cat["gpus"])
    if named is not None:
        # The box's own entry leads its arch, so a reader taking the first selectable row that
        # loads a cubin picks it, as the default does.
        first = next((i for i, g in enumerate(rows) if g["sm_arch"] == dev_arch), len(rows))
        if named in rows:
            rows.remove(named)
        rows.insert(first, named)
    gpus = []
    for g in rows:
        entry = dict(g)
        if entry.get("facts"):
            # Values only: this rides every gpu_catalog and kbox_orient reply; kinds and sources
            # are kbox_help('machine') away.
            entry["facts"] = {k: f["value"] for k, f in entry["facts"].items()}
        selectable = bool(admin or g["gpu_type"] in open_types)
        if g is named and g not in cat["gpus"]:
            # a board no Modal label routes to is selectable as the box's arch was
            selectable = bool(selectable or any(
                x["gpu_type"] in open_types for x in cat["gpus"] if x["sm_arch"] == dev_arch))
            entry["display_name"] = fact_value(g["facts"], "device_name")
        if probe_error or (dev_arch is not None and g["sm_arch"] != dev_arch):
            # Narrows selection, never widens it. Another label of the box's arch stays served
            # as before (an RTX 5070's old "RTX-PRO-6000"), so saved plans and history that name
            # it still run and size their grids by this box.
            selectable = False
        entry["selectable"] = selectable
        if gpu_backend != "modal":
            entry.pop("price_per_hour_usd", None)
            entry.pop("estimated", None)
            mine = dev_arch is not None and g["sm_arch"] == dev_arch
            if dev_sms is not None and mine:
                # This box's measured count, not the product's.
                entry["num_sms"] = dev_sms
            if isinstance(dev_name, str) and dev_name.strip() and mine \
                    and (entry.get("facts") or {}).get("device_name") != dev_name:
                # Another board of the same arch: serve this box's board
                # without the other's spec facts.
                entry["facts"] = {"device_name": dev_name}
                entry["display_name"] = dev_name
        gpus.append(entry)
    default = normalize_gpu_label(server_default) or cat["default_gpu_type"]
    if dev_arch is not None:
        match = next((g for g in gpus if named is not None and g["gpu_type"] == named["gpu_type"]),
                     None) or next((g for g in gpus if g["sm_arch"] == dev_arch), None)
        if match is None:
            # Not a catalog GPU: synthesize an entry so the arch stays selectable. Its label is an
            # sm_arch, so gpu_type validation goes through the served catalog
            # (mcp_args._coerce_open_gpu_type).
            match = {
                "gpu_type": dev_arch,
                "sm_arch": dev_arch,
                "display_name": (device or {}).get("device_name") or dev_arch,
                "selectable": bool(admin or dev_arch in open_types),
                **({"num_sms": dev_sms} if dev_sms is not None else {}),
            }
            gpus.append(match)
        default = match["gpu_type"]
    # What an omitted gpu_type runs on: None where no GPU is known (a failed probe, or a silent
    # non-Modal backend), since the file's default (L4) would name a board the box lacks.
    # default_gpu_type stays for its other readers.
    runs_on = (None if probe_error or (gpu_backend != "modal" and dev_arch is None)
               else default)
    # A local box matches by sm_arch only (an RTX 4090 maps to L4): name the
    # probed board when it differs.
    dev_name = None if probe_error else str((device or {}).get("device_name") or "").strip()
    if runs_on is not None and gpu_backend != "modal" and dev_name:
        # The catalog's board for that label; a synthesized row is its own.
        entry = next((g for g in cat["gpus"] if g.get("gpu_type") == runs_on), None)
        if entry is not None:
            board = str(fact_value(entry.get("facts"), "device_name")
                        or entry.get("display_name") or "").strip()
        else:
            entry = next((g for g in gpus if g.get("gpu_type") == runs_on), {})
            board = str((entry.get("facts") or {}).get("device_name")
                        or entry.get("display_name") or "").strip()
        if board.lower() != dev_name.lower():
            runs_on = dev_name
    resp = {
        "schema": cat["schema"],
        "omitted_gpu_type_runs_on": runs_on,
        "gpus": gpus,
        "default_gpu_type": default,
    }
    if probe_error:
        resp["local_probe_error"] = probe_error
    return resp


def cheapest_gpu_for(catalog: dict, cubin_arch: str) -> dict | None:
    """The served catalog's cheapest entry this caller may select that loads ``cubin_arch``, or
    None. Off Modal no entry has a price, so the catalog's order decides."""
    rows = [g for g in catalog.get("gpus") or [] if isinstance(g, dict)
            and g.get("gpu_type") and g.get("selectable") is not False
            and arch_accepts(g.get("sm_arch"), cubin_arch)]
    return min(rows, key=lambda g: g.get("price_per_hour_usd") or 0, default=None)


def sm_count_row(gpu_type) -> dict | None:
    """The catalog's row for ``gpu_type`` (any spelling) when it gives an SM count and its arch's
    GPUs differ in SM count (sm_89: the L4 has 58, the L40S 142), else None. Only there does the
    GPU named decide the count a launch is sized for."""
    if not isinstance(gpu_type, str) or not gpu_type.strip():
        return None
    try:
        gpus = [g for g in load_catalog().get("gpus") or [] if isinstance(g, dict)]
        want = normalize_gpu_label(gpu_type).lower()
    except Exception:
        return None
    row = next((g for g in gpus if isinstance(g.get("gpu_type"), str)
                and normalize_gpu_label(g["gpu_type"]).lower() == want), None)
    if not row or not row.get("num_sms"):
        return None
    counts = {g.get("num_sms") for g in gpus if g.get("sm_arch") == row.get("sm_arch")
              and g.get("num_sms")}
    return row if len(counts) > 1 else None


def served_count_refusal(served: dict | None, gpu_type, flag: str = "--gpu-type") -> str | None:
    """Why a run that names ``gpu_type`` is refused on a boundary whose gpu_catalog reply
    ``served`` gives that GPU another SM count than this catalog does, or none at all; else None.
    Only a GPU of an arch whose GPUs differ in SM count is checked (:func:`sm_count_row`): a local
    board is served under its arch's catalog labels with its own count (a local L40S serves the
    L4 label with 142 SMs), so a launch sized for the label's count, symbolic or literal, would
    run on another. Every other GPU is unchecked here, as before. ``flag`` is how the
    caller's user named the GPU (kbox compileiq start's --gpu)."""
    row = sm_count_row(gpu_type)
    if row is None:
        return None
    label, want = row["gpu_type"], row["num_sms"]
    got = next((g.get("num_sms") for g in (served or {}).get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == label), None)
    if got == want:
        return None
    return (f"{flag} {label} has {want} SMs in the GPU catalog, and this boundary "
            + (f"serves the {label} with {got} SMs" if got else f"gives no SM count for the {label}")
            + " (a local board is served under its arch's catalog labels, with its own count): "
              "refused rather than run a launch sized for another SM count")


def omitted_gpu_type_serves(served: dict | None, arch: str, num_sms) -> bool:
    """Does a request that names no gpu_type run, on the boundary whose gpu_catalog reply is
    ``served``, on its default GPU of ``arch`` with ``num_sms`` SMs? A climb pinned to that GPU
    and count then names no gpu_type on the wire, as a request for the default does, since a
    standard token is refused any gpu_type not opened to it, the default's own name included."""
    served = served if isinstance(served, dict) else {}
    default = served.get("default_gpu_type")
    if not default or num_sms is None or served.get("omitted_gpu_type_runs_on", default) is None:
        return False
    row = next((g for g in served.get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == default), None)
    return row is not None and row.get("sm_arch") == arch and row.get("num_sms") == num_sms


def cubin_gpu_refusal(catalog: dict, cubin_arch: str, gpu_type: str | None = None):
    """Whether a dispatch can load: None to send it, or ``(why, hint)`` when the served catalog
    says the GPU it would land on (``gpu_type``, else the server's default) cannot load a cubin
    built for ``cubin_arch``. Anything the catalog does not settle is None, so the worker decides.

    It refuses rather than choosing another GPU, because every other choice on a billed server
    spends money the caller did not ask for, and a local server has only the one GPU. The hint
    names a GPU that loads the cubin, so the caller makes that choice in one flag. B300, the
    dearest, is named only for a cubin nothing else loads."""
    gpus = [g for g in catalog.get("gpus") or [] if isinstance(g, dict)]
    if gpu_type:
        wanted, board = normalize_gpu_label(gpu_type).lower(), gpu_type
        row = next((g for g in gpus if str(g.get("gpu_type")).lower() == wanted), None)
    else:
        board = catalog.get("omitted_gpu_type_runs_on", catalog.get("default_gpu_type"))
        row = next((g for g in gpus if g.get("gpu_type") == catalog.get("default_gpu_type")),
                   None) if board else None
    gpu_arch = (row or {}).get("sm_arch")
    if not gpu_arch or arch_accepts(gpu_arch, cubin_arch):
        return None
    who = "--gpu-type %s" % board if gpu_type else "the server's default GPU, %s," % board
    why = (f"this cubin is built for {cubin_arch}, and {who} is {gpu_arch}, which cannot load it "
           "(cubins do not JIT)")
    best = cheapest_gpu_for(catalog, cubin_arch)
    if best is None:
        return why, f"nothing this server lets you select loads {cubin_arch}: rebuild for {gpu_arch}"
    price = best.get("price_per_hour_usd")
    return why, ("pass --gpu-type %s%s, the cheapest GPU here that loads it, or rebuild for %s"
                 % (best["gpu_type"], f" (${price:.2f}/h)" if price else "", gpu_arch))


def backend_device_info(cfg) -> dict | None:
    """The one device a non-Modal backend runs on, or None when unknowable without blocking;
    local: the cached driver probe (``{"error"}`` without a GPU)."""
    if cfg.gpu == "local":
        from .gpu_arch import local_device_info
        return local_device_info()
    return None
