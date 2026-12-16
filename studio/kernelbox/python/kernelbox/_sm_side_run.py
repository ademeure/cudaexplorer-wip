"""run_cubin@1's ``sm_side`` and ``sm_supplemental`` output seeds: the SM -> die-side map of the
GPU the item runs on and its supplemental SMs, measured by this process before the first launch
(``kernelbox.smside.measure``)::

    {"fill": "sm_side",          uint8;n=256: bit 7 the die side, bits 0..6 the SM's rank on its
     "method"?: "register"       side, 0xFF past the device's SMs. method forces one way (the
              | "race"}          default reads the registers where they work, else races)
    {"fill": "sm_supplemental"}  uint8;n=256: 1 for a supplemental SM, 0 for a guaranteed one,
                                 0xFF past the device's SMs; registers only

Where the locality registers read true values (driver API 13050 or later) the maps come from one short launch
that reads ``%locality_domain_id`` and ``%locality_domain_supplemental_sm``; elsewhere the side map
comes from two probe buffers put in each die's memory with the CUDA 13.4 locality API, and the
supplemental map refuses. The item needs no admin-only setting. The bytes become the seed, so every
reset restores them; the result carries an ``sm_side`` block (its ``method`` says which way) and an
``sm_supplemental`` block, and a refusal fails the item before its first launch with
``<block>.refused`` and ``<block>.code`` (``one_side`` on a one-die GPU, ``no_locality_api`` on a
driver without the 13.4 API, ``no_locality_sreg`` where the registers cannot be read).

An output whose seed is a map a caller measured earlier names that map's chip beside it,
``"measured_on": {"fill": "sm_side" | "sm_supplemental", "chip": "<gpu uuid>"}``. On that chip the
seed serves as sent and nothing is measured. On any other chip (a Modal dispatch may land on another
container) the seed becomes the fill and is measured here, and the block names the chip it replaced
(``instead_of``) and carries the bytes (``map_b64``), so the kernel always reads its own chip's map."""
from __future__ import annotations

import base64
import hashlib
from typing import Optional

from kerneltools.smside_probe import FILL, MAP_BYTES, METHODS, SUPPLEMENTAL_FILL

FILLS = (FILL, SUPPLEMENTAL_FILL)
MEASURED_ON = "measured_on"


def is_fill(seed) -> bool:
    return isinstance(seed, dict) and seed.get("fill") in FILLS


def validate_seed(i: int, seed: dict) -> dict:
    """Shape check at normalisation -> a private copy, which receives the bytes."""
    fill = seed.get("fill")
    unknown = sorted(set(seed) - ({"fill", "method"} if fill == FILL else {"fill"}))
    if unknown:
        raise ValueError(f"outputs[{i}].seed: {fill} takes no options"
                         + (" but method" if fill == FILL else "") + f", not {unknown}")
    if fill == FILL and seed.get("method", METHODS[0]) not in METHODS:
        raise ValueError(f"outputs[{i}].seed.method is one of {list(METHODS)}, "
                         f"not {seed.get('method')!r}")
    return dict(seed)


def validate_measured_on(i: int, on) -> dict:
    """Shape check of an output's ``measured_on`` at normalisation -> a private copy. ``method``
    is the seed's own, used when the map is measured here."""
    if not (isinstance(on, dict) and {"fill", "chip"} <= set(on) <= {"fill", "chip", "method"}
            and on["fill"] in FILLS and isinstance(on["chip"], str) and on["chip"]):
        raise ValueError(f"outputs[{i}].measured_on is {{'fill': one of {list(FILLS)}, "
                         f"'chip': the map's gpu uuid, 'method'?}}, not {on!r}")
    try:
        validate_seed(i, {k: v for k, v in on.items() if k != "chip"})
    except ValueError as e:
        raise ValueError(f"outputs[{i}].measured_on: {e}") from None
    return dict(on)


def map_outputs(outputs_norm: list) -> list:
    """Every output that holds a map: a map seed, or bytes sent with the chip they belong to."""
    return [i for i, o in enumerate(outputs_norm)
            if is_fill(o.get("seed")) or o.get(MEASURED_ON)]


def check_gpu_count(outputs_norm: list, gpu_count: int) -> None:
    """A map belongs to one chip, so an item that runs on several GPUs takes none, whether it is
    measured here or sent as bytes for a chip."""
    if gpu_count > 1 and map_outputs(outputs_norm):
        raise ValueError(
            "an sm_side map belongs to one GPU, and this item runs on "
            f"{gpu_count}: every other GPU would get that chip's map (the same product ships "
            "different SM harvest splits); run the map on one GPU")


def moved(outputs_norm: list, chip_of) -> list:
    """The outputs whose seeded map names another chip than this item's GPU (``chip_of()``,
    asked only when an output names one). Each seed becomes its fill, to be measured here."""
    bound = [i for i, o in enumerate(outputs_norm) if o.get(MEASURED_ON)]
    if not bound:
        return []
    chip = chip_of()
    out = [i for i in bound if outputs_norm[i][MEASURED_ON]["chip"] != chip]
    for i in out:
        outputs_norm[i]["seed"] = {k: v for k, v in outputs_norm[i][MEASURED_ON].items()
                                   if k != "chip"}
    return out


def note_moved(blocks: Optional[dict], moved_outs: list, outputs_norm: list) -> Optional[dict]:
    """A block of a map measured here in place of another chip's names that chip
    (``instead_of``) and carries the bytes (``map_b64``), so the caller can keep this chip's map."""
    for block in (blocks or {}).values():
        outs = [i for i in block["outputs"] if i in moved_outs]
        if outs:
            block["instead_of"] = outputs_norm[outs[0]][MEASURED_ON]["chip"]
            block["map_b64"] = base64.b64encode(outputs_norm[outs[0]]["seed"]["_resolved"]).decode()
    return blocks


def check_seeds(outputs: list) -> None:
    """The item's seeds together, before any GPU work: one measurement makes every map, so a
    clash of ways (a raced sm_side beside an sm_supplemental) is a ValueError here."""
    items = [i for i, o in enumerate(outputs or [])
             if isinstance(o, dict) and is_fill(o.get("seed"))]
    if items:
        _method(items, outputs)


def plan(outputs_norm: list, steps_plan: dict, payload: dict) -> list:
    """The indices of the outputs this item seeds with a map; refuses what would change it. A
    map sent as bytes with its chip is left to the seed rules of bytes, whether it is measured
    here or not, so the same item never runs on one chip and refuses on another."""
    items = [i for i, o in enumerate(outputs_norm) if is_fill(o.get("seed"))]
    if items:
        from ._page_side_run import refuse_clearing_steps
        refuse_clearing_steps(items, steps_plan, payload, what="sm_side map")
    return items


def check_layout(outputs_norm: list, os_) -> None:
    from ._page_side_run import _spec_dtype
    for i in map_outputs(outputs_norm):
        got = _spec_dtype(outputs_norm[i]["spec"])
        fill = (outputs_norm[i].get(MEASURED_ON) or outputs_norm[i]["seed"])["fill"]
        if got not in ("uint8", "u8") or int(os_[i][1]) != MAP_BYTES:
            raise ValueError(
                f"outputs[{i}]: an {fill} map is uint8;n={MAP_BYTES} "
                "(one byte per SM up to the format's ceiling), not "
                f"{outputs_norm[i]['spec']!r}")


def _method(items: list, outputs_norm: list) -> Optional[str]:
    """The one way every seed of the item allows, or a ValueError naming the clash."""
    seeds = {i: outputs_norm[i]["seed"] for i in items}
    asked = {s.get("method") for s in seeds.values() if s["fill"] == FILL} - {None}
    supplemental = [i for i, s in seeds.items() if s["fill"] == SUPPLEMENTAL_FILL]
    if supplemental:
        asked.add("register")
    if len(asked) > 1:
        raise ValueError(
            f"outputs {sorted(seeds)} ask for the maps in different ways ({sorted(asked)}), but "
            "one measurement makes them all"
            + (f"; {SUPPLEMENTAL_FILL} (outputs {supplemental}) is read from the registers only"
               if supplemental else ""))
    return asked.pop() if asked else None


def resolve(items: list, outputs_norm: list, *, gpu: dict) -> Optional[dict]:
    """Measure the maps and write them into each seed -> ``{"sm_side"?: block,
    "sm_supplemental"?: block}``, before any launch, after :func:`check_gpu_count`."""
    if not items:
        return None
    by_fill = {f: [i for i in items if outputs_norm[i]["seed"]["fill"] == f] for f in FILLS}
    method = _method(items, outputs_norm)
    from .smside import measure
    raw, supplemental, block = measure(sm_arch=gpu.get("sm_arch"), method=method)
    maps = {FILL: raw, SUPPLEMENTAL_FILL: supplemental}
    blocks = {}
    for fill, outs in by_fill.items():
        if not outs:
            continue
        padded = maps[fill] + b"\xff" * (MAP_BYTES - len(maps[fill]))
        for i in outs:
            outputs_norm[i]["seed"]["_resolved"] = padded
        sha = hashlib.sha256(padded).hexdigest()
        if fill == FILL:
            blocks["sm_side"] = dict(block, outputs=outs, sha256=sha)
        else:
            blocks["sm_supplemental"] = {
                "kind": "sm_supplemental@1", "method": "register", "num_sms": len(raw),
                **{k: block[k] for k in ("supplemental_side0", "supplemental_side1",
                                         "guaranteed_per_side") if k in block},
                "outputs": outs, "sha256": sha}
    return blocks


def attach(result: dict, blocks: Optional[dict]) -> dict:
    """The blocks ride the result; the run's own ``gpu.uuid`` names the chip they describe."""
    if blocks:
        result.update(blocks)
    return result


def refusal_block(exc: BaseException, kind: str = "sm_side@1") -> dict:
    return {"kind": kind, "refused": f"{exc}", "code": getattr(exc, "code", None)}


class refusals:
    """Carries a refusal onto the error envelope as the block of each map the item's seeds
    (``outputs``) asked for: ``sm_side`` and ``sm_supplemental``. Without ``outputs`` it is the
    ``sm_side`` block alone."""

    def __init__(self, outputs=None):
        fills = {o["seed"]["fill"] for o in (outputs or [])
                 if isinstance(o, dict) and is_fill(o.get("seed"))}
        self.blocks = ([("_kbox_sm_side", "sm_side@1")] if FILL in fills or outputs is None
                       else [])
        if SUPPLEMENTAL_FILL in fills:
            self.blocks.append(("_kbox_sm_supplemental", "sm_supplemental@1"))

    def __enter__(self):
        return self

    def __exit__(self, et, exc, tb):
        if exc is None:
            return False
        for attr, kind in self.blocks:
            if not hasattr(exc, attr):
                try:
                    setattr(exc, attr, refusal_block(exc, kind))
                except Exception:                           # noqa: BLE001
                    pass
        return False


def carry(exc: BaseException, blocks: Optional[dict]) -> None:
    """A later failure (a fault, a hang) still says what the kernel was handed."""
    for key, block in (blocks or {}).items():
        attr = f"_kbox_{key}"
        if not hasattr(exc, attr):
            try:
                setattr(exc, attr, dict(block, failed_after_measure=True))
            except Exception:                               # noqa: BLE001
                pass
