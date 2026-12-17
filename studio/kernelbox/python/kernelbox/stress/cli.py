"""``python -m kernelbox.stress validate``: validate a candidate cubin against a reference across
the occupancy/noise matrix, from a host with no GPU.

    python -m kernelbox.stress validate --candidate C.cubin --kernel F \
      --reference R.cubin [--ref-kernel G] --grid G --block B [--smem S] \
      --args @spec.json [--max-trust] [--launches N] \
      [--posture below_contract] [--reference-posture nvidia_mimicry] \
      [--below-contract] [--json OUT] [--boundary NAME]

Variants reseed the spec's seeded buffers. Exit 0 clean, 1 FAILED, 2 refused or not run."""
from __future__ import annotations

import argparse
import copy
import json
import sys

from kernelbox import remote_run as rr
from . import plan as pl
from . import record as rec
from . import shapes as sh
from . import validate as va

DEFAULT_LAUNCHES = 2000
MAX_TRUST_LAUNCHES = 15000
_SEEDED = ("randn", "randbytes", "rand", "perm")


def _variant_specs(args_spec, n):
    """``n`` copies of the args spec with seeded buffers reseeded per variant."""
    out = []
    for vi in range(n):
        spec = copy.deepcopy(args_spec)
        for a in spec:
            if isinstance(a, dict) and a.get("kind") == "buffer" \
                    and a.get("init") in _SEEDED:
                a["seed"] = int(a.get("seed", 0)) + 1009 * (vi + 1)
        out.append(spec)
    return out


def _make_variant(args_spec, grid, block):
    """``(cubin, func, smem_dyn) -> (item, meta)``: one run_cubin item for one launch at that
    dynamic smem, with this spec's seeds."""
    def make_item(cubin_bytes, func_name, smem_dyn):
        fields, _ = rr.target_fields(bytes(cubin_bytes), kernel=func_name, label="cubin")
        launch = rr.launch_from_args_spec(args_spec, grid=grid, block=block, smem=int(smem_dyn))
        item = rr.make_item(fields, launch)
        return item, launch["meta"]
    return make_item


def _cubin_arch(data: bytes):
    """A cubin's arch from EF_CUDA_SM (bits 8-15) matched to ``SM_LIMITS_BY_ARCH``, else None."""
    try:
        import struct
        flags = struct.unpack_from("<I", data, 0x30)[0]
        sm = (flags >> 8) & 0xFF
        for key in pl.SM_LIMITS_BY_ARCH:
            if key.startswith("sm_%d" % sm):
                return key
        return None
    except Exception:  # noqa: BLE001
        return None


def main_validate(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kernelbox.stress validate")
    ap.add_argument("--candidate", "--unsafe", dest="candidate", required=True,
                    help="the candidate cubin to validate")
    ap.add_argument("--kernel", required=True, help="the candidate's entry function")
    ap.add_argument("--reference", required=True, help="the reference cubin (the oracle)")
    ap.add_argument("--ref-kernel", help="the reference's entry (default: --kernel)")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--smem", type=int, default=0, help="the task's own dynamic smem (bytes)")
    ap.add_argument("--args", required=True, help="a kbox-run args spec (@file or inline JSON list)")
    ap.add_argument("--launches", type=int, help="launches per shape (default %d)" % DEFAULT_LAUNCHES)
    ap.add_argument("--max-trust", action="store_true",
                    help="15,000 launches per shape (final releases)")
    ap.add_argument("--variants", type=int, default=4, help="input variants per shape (<= 4 used)")
    ap.add_argument("--arch", help="override the arch (default: read from the candidate cubin)")
    ap.add_argument("--posture", default="below_contract", help="the candidate's posture label")
    ap.add_argument("--reference-posture", default="nvidia_mimicry")
    ap.add_argument("--below-contract", dest="below", action="store_true", default=None,
                    help="mark guaranteed:false (default true when --posture below_contract)")
    ap.add_argument("--no-below-contract", dest="below", action="store_false")
    ap.add_argument("--num-sms", type=int, help="override the SM count (default: from the result)")
    ap.add_argument("--shapes", help="comma list of shapes to run (default all: %s)"
                    % ",".join(sh.ALL_ORDER))
    ap.add_argument("--no-census", action="store_true")
    ap.add_argument("--json", help="write the record to this file")
    ap.add_argument("--boundary")
    ap.add_argument("--gpu-type", help="the boundary's GPU type (Modal: B300 for sm_103a); "
                    "default: the boundary's default")
    ap.add_argument("--law-digest")
    a = ap.parse_args(argv)

    launches = MAX_TRUST_LAUNCHES if a.max_trust else (a.launches or DEFAULT_LAUNCHES)
    below = a.below if a.below is not None else (a.posture == "below_contract")
    import math
    from kernelbox.cubin_run import parse_dims
    grid = list(parse_dims(a.grid))
    block = list(parse_dims(a.block))
    block_threads = math.prod(block)

    with open(a.candidate, "rb") as f:
        cand = f.read()
    with open(a.reference, "rb") as f:
        ref = f.read()
    try:
        args_spec = rr.load_args_spec(a.args)
    except rr.RemoteRunError as e:
        print("stress validate: %s" % e, file=sys.stderr)
        return 2

    arch = a.arch or _cubin_arch(cand) or pl.DEFAULT_ARCH
    if arch not in pl.SM_LIMITS_BY_ARCH:
        print("stress validate: no per-SM limits for arch %r" % arch, file=sys.stderr)
        return 2

    remote = rr.Remote(a.boundary, gpu_type=a.gpu_type, prog="kbox stress validate", whole_step=False)
    try:
        remote.preflight()
        num_sms = a.num_sms
        if a.gpu_type:
            # The boundary's GPU must be the candidate's arch.
            cat = remote.call("gpu_catalog", {})
            gt = next((x for x in (cat or {}).get("gpus", [])
                       if x.get("gpu_type") == a.gpu_type), None)
            # The cubin's own arch, whatever --arch says.
            want = _cubin_arch(cand) or arch
            if gt is None or gt.get("sm_arch") != want or want != arch:
                print("stress validate: --gpu-type %s is %s on this boundary, the candidate is %s%s"
                      % (a.gpu_type, (gt or {}).get("sm_arch", "unknown"), want,
                         "" if want == arch else " (--arch says %s)" % arch), file=sys.stderr)
                return 2
        if num_sms is None:
            cat = remote.call("gpu_catalog", {})
            num_sms = pl.served_num_sms(cat, arch, a.gpu_type)
            if num_sms is None:
                num_sms = pl.limits(arch) and 188
        cell = pl.cell_resources(cand, a.kernel)
        want = [s.strip() for s in a.shapes.split(",")] if a.shapes else sh.ALL_ORDER
        shape_plan = sh.plan_shapes(block_threads, grid, cell["regcount"], cell["smem_static"],
                                    a.smem, num_sms, arch, shapes=want)
        n_var = max(1, min(a.variants, va.MAX_VARIANTS))
        specs = _variant_specs(args_spec, n_var)
        variants = [_make_variant(s, grid, block) for s in specs]
        record = va.validate(
            remote, variants, candidate=cand, candidate_kernel=a.kernel,
            candidate_posture=a.posture, reference=ref,
            reference_kernel=a.ref_kernel or a.kernel, reference_posture=a.reference_posture,
            below_contract=below, shape_plan=shape_plan, launches_per_shape=launches,
            law_digest=a.law_digest, census=not a.no_census)
    except (rr.RemoteRunError, va.StressError, ValueError) as e:
        print("stress validate: %s" % e, file=sys.stderr)
        return 2
    finally:
        try:
            remote.close()
        except Exception:  # noqa: BLE001
            pass

    print(rec.label(record))
    # Evidence keyed by sha; a clean validation never makes it verified.
    from kerneltools import sassedit as _se_api
    _se_api.record_stress(cand, dict(record, label=rec.label(record)))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(record, f, indent=1, default=str)
        print("record -> %s" % a.json, file=sys.stderr)
    return {"clean": 0, "FAILED": 1}.get(record["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main_validate())
