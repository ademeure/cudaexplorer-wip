"""The NCU profile a press may reuse is keyed by its workload (serve/profile_ops.py _workload_key). An SM map's bytes
are the chip's, not the workload's, and a press asks before run.apply_sm_side fills them in while its stored row signs
them, so the key leaves those bytes out; every other buffer's bytes still tell two workloads apart."""
import json

from lineinfo_split.serve import profile_diff as pd, profile_ops


def test_an_sm_maps_bytes_do_not_change_the_workload():
    spec = [{"kind": "buffer", "elem": "u8", "count": 4096, "init": "seed"},
            {"kind": "buffer", "elem": "f32", "count": 64, "init": "seed", "seed_bytes": b"\0" * 256}]
    inputs = {"resolved": [{"param": 0, "pattern": "sm_side"}, {"param": 1, "pattern": "randn"}], "applied": True}
    launch = {"grid": [148, 1, 1], "block": [128, 1, 1], "shmem": 0}
    asked = profile_ops._workload_key(launch, pd.args_signature(spec), inputs, 1)
    spec[0]["seed_bytes"] = b"\x07" * 4096                                    # apply_sm_side, in _prepared
    stored = json.loads(json.dumps(pd.args_signature(spec)))                   # the row's key, as read back
    assert "bytes_sha16" in stored[0]
    assert profile_ops._workload_key(launch, stored, json.loads(json.dumps(inputs)), 1) == asked
    spec[1]["seed_bytes"] = b"\1" * 256
    assert profile_ops._workload_key(launch, pd.args_signature(spec), inputs, 1) != asked
