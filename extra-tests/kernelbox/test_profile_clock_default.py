"""Profiles on Modal leave the GPU clocks alone, because its hosts refuse to change them."""
import pytest

from kernelbox import ncu_run


@pytest.mark.parametrize("remote, want", [("1", "none"), (None, "base")])
def test_default_follows_the_host(monkeypatch, remote, want):
    monkeypatch.delenv("MODAL_IS_REMOTE", raising=False)
    if remote:
        monkeypatch.setenv("MODAL_IS_REMOTE", remote)
    assert ncu_run._parse_clock_control({}) == want


def test_a_named_clock_is_kept_on_modal(monkeypatch):
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    assert ncu_run._parse_clock_control({"clock_control": "base"}) == "base"
    with pytest.raises(ValueError):
        ncu_run._parse_clock_control({"clock_control": "fastest"})
