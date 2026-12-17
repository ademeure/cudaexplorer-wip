"""A verified record earned with the cold nvdisasm holds once the fork server is built, and not the reverse."""
import copy

import pytest

from kerneltools.sassedit import verdict


WARM = {"trees": {"core": "c1", "stall": "s1"}, "bundle": "b1", "env": "e1",
        "binaries": {"nvdisasm": "n1", "cuda-edit": "ce1", "nvfs.so": "f1", "nvdisasm_warm": "w1"},
        "libs": "l1", "python": "p1", "site": "x1"}


def cold(ident):
    out = copy.deepcopy(ident)
    out["binaries"].update({"nvfs.so": "absent", "nvdisasm_warm": "absent"})
    return out


def test_a_cold_record_holds_where_the_fork_server_is_built():
    assert verdict._record_holds_under(cold(WARM), WARM)
    assert verdict._record_holds_under(WARM, WARM)


def test_a_record_with_the_fork_server_does_not_hold_without_it_or_with_other_bytes():
    assert not verdict._record_holds_under(WARM, cold(WARM))
    other = copy.deepcopy(WARM)
    other["binaries"]["nvfs.so"] = "f2"
    assert not verdict._record_holds_under(WARM, other)


@pytest.mark.parametrize("change", [
    lambda i: i["trees"].update(core="c2"),
    lambda i: i["binaries"].update(nvdisasm="n2"),
    lambda i: i.update(env="e2"),
    lambda i: i["binaries"].pop("cuda-edit"),
])
def test_any_other_difference_still_refuses(change):
    now = copy.deepcopy(WARM)
    change(now)
    assert not verdict._record_holds_under(cold(WARM), now)


@pytest.mark.parametrize("role", ["nvfs.so", "nvdisasm_warm"])
def test_one_fork_server_binary_built_and_the_other_absent_is_another_identity(role):
    """The two come as a pair, so a half-built fork server explains neither state: a record taken under one
    refuses where both are built, and a cold record refuses where only one of them is."""
    half = copy.deepcopy(WARM)
    half["binaries"][role] = "absent"
    assert not verdict._record_holds_under(half, WARM)
    assert not verdict._record_holds_under(cold(WARM), half)


def test_the_record_is_valid_and_names_no_mismatch(monkeypatch):
    sha = "ab" * 32
    rec = {"sha256": sha, "arch": "sm_120a", "posture": "nvidia_mimicry", "identity": cold(WARM)}
    monkeypatch.setattr(verdict, "current_identity", lambda arch, capture=False: copy.deepcopy(WARM))
    assert verdict._record_ok(rec, sha)
    assert verdict._identity_mismatch(rec) is None
    reverse = dict(rec, identity=copy.deepcopy(WARM))
    monkeypatch.setattr(verdict, "current_identity", lambda arch, capture=False: cold(WARM))
    assert not verdict._record_ok(reverse, sha)
    assert verdict._identity_mismatch(reverse) == \
        "recorded-under-another-identity(binaries.nvdisasm_warm,binaries.nvfs.so)"
