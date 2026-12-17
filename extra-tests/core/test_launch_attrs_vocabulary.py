"""rsi_core.launch_attrs: the one vocabulary and value checks of a launch's cluster and L2
attributes, shared by KernelScope's plan keys and KernelBox's run_cubin@1 ``launch_attrs``. The
tuples are in cuda.h order, so the C worker can take a name's index as its enum value."""
import pytest

from rsi_core import launch_attrs as LA


def test_the_tuples_are_in_cuda_h_order():
    # CUclusterSchedulingPolicy, CUlaunchAttributePortableClusterMode, CUaccessProperty
    assert LA.CLUSTER_POLICIES == ("default", "spread", "load_balancing")
    assert LA.PORTABLE_MODES == ("default", "require_portable", "allow_non_portable")
    assert LA.HIT_PROPS == ("normal", "streaming", "persisting")
    # a window's misses may only be NORMAL or STREAMING (cuda.h, CUaccessPolicyWindow.missProp)
    assert LA.MISS_PROPS == LA.HIT_PROPS[:2]
    assert LA.KEYS == LA.CLUSTER_KEYS + ("l2_window", "l2_persist_bytes", "smem_carveout")
    # CU_SHAREDMEM_CARVEOUT_DEFAULT, _MAX_L1, _MAX_SHARED
    assert LA.CARVEOUT_WORDS == {"default": -1, "max_l1": 0, "max_shared": 100}


def test_check_common_returns_the_canonical_values():
    got = LA.check_common({"preferred_cluster": (4, 1, 1), "cluster_policy": "spread",
                           "portable_cluster_size": "require_portable", "l2_persist_bytes": 4096})
    assert got == {"preferred_cluster": [4, 1, 1], "cluster_policy": "spread",
                   "portable_cluster_size": "require_portable", "l2_persist_bytes": 4096}
    assert LA.check_common({}) == {}


@pytest.mark.parametrize("value, code, words", [
    ({"cluster_policy": "rubin_dsmem_locality"}, "cluster_policy_rubin_only", "Rubin"),
    ({"cluster_policy": "fast"}, "bad_launch_attr", "must be one of"),
    ({"preferred_cluster": [4, 1]}, "bad_launch_attr", "[x, y, z]"),
    ({"preferred_cluster": [True, 1, 1]}, "bad_launch_attr", "[x, y, z]"),
    ({"preferred_cluster": [8, 4, 1]}, "bad_launch_attr", "at most 16"),
    ({"l2_persist_bytes": 0}, "bad_launch_attr", ">= 1"),
    ({"l2_persist_bytes": True}, "bad_launch_attr", ">= 1"),
    ({"smem_carveout": 101}, "bad_smem_carveout", "from -1 to 100"),
    ({"smem_carveout": -2}, "bad_smem_carveout", "from -1 to 100"),
    ({"smem_carveout": 50.0}, "bad_smem_carveout", "from -1 to 100"),
    ({"smem_carveout": True}, "bad_smem_carveout", "from -1 to 100"),
    ({"smem_carveout": "max_smem"}, "bad_smem_carveout", "'max_shared'"),
])
def test_a_bad_value_is_refused_with_its_code(value, code, words):
    with pytest.raises(LA.LaunchAttrError) as ei:
        LA.check_common(value, key="launch_attrs")
    assert ei.value.code == code and words in str(ei.value) and f"({code})" in str(ei.value)
    assert str(ei.value).startswith("launch_attrs.")


def test_a_window_takes_its_defaults_and_refuses_persisting_misses():
    assert LA.window_policy({}) == {"offset": 0, "hit_ratio": 1.0, "hit_prop": "persisting",
                                    "miss_prop": "streaming"}
    assert LA.window_policy({"bytes": 64, "offset": 8, "hit_ratio": 0, "miss_prop": "normal"})["bytes"] == 64
    with pytest.raises(LA.LaunchAttrError, match=r"miss_prop must be one of \['normal', 'streaming'\]"):
        LA.window_policy({"miss_prop": "persisting"})
    with pytest.raises(LA.LaunchAttrError, match="hit_ratio"):
        LA.window_policy({"hit_ratio": 1.5})
    with pytest.raises(LA.LaunchAttrError, match="offset"):
        LA.window_policy({"offset": -1})


def test_the_preferred_cluster_against_the_cluster_and_the_grid():
    assert LA.preferred_vs_cluster([4, 2, 1], [2, 1, 1]) is None
    assert LA.preferred_vs_cluster([4, 1, 1], None) is None
    assert "multiple" in LA.preferred_vs_cluster([3, 1, 1], [2, 1, 1])
    assert "same z" in LA.preferred_vs_cluster([4, 1, 2], [2, 1, 1])
    assert LA.preferred_vs_grid([4, 1, 1], [8, 3, 1]) is None
    assert "axis x" in LA.preferred_vs_grid([4, 1, 1], [6, 1, 1])
    # a symbolic axis is not judged here
    assert LA.preferred_vs_grid([4, 1, 1], ["n", 1, 1]) is None


def test_unknown_keys_are_named():
    with pytest.raises(LA.LaunchAttrError) as ei:
        LA.unknown_keys({"l2_persist": 4}, LA.KEYS, "launch_attrs")
    assert ei.value.code == "unknown_key" and "l2_persist" in str(ei.value)


@pytest.mark.parametrize("value, want", [(0, 0), (1, 1), (37, 37), (100, 100), ("max_l1", 0),
                                         ("max_shared", 100), (-1, None), ("default", None)])
def test_smem_carveout_takes_a_percentage_or_a_word_and_default_sets_nothing(value, want):
    got = LA.check_common({"smem_carveout": value})
    assert got == ({} if want is None else {"smem_carveout": want})
