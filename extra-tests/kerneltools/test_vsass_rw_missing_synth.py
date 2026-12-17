"""An arch with no synth R/W table removes another arch's still installed (kerneltools/vsass_rw.py), so a worker
forked from a parent warm on another arch reads the analytic and learned tiers only, as a cold one does."""
import os

from kerneltools import vsass_rw


class _FakeRW:
    """The part of sass_rw that vsass_rw.load_tiers uses, with ``paths`` as the committed synth tables."""
    SYNTH_ENV = "SASS_RW_SYNTH"

    def __init__(self, paths):
        self.paths, self.source = paths, None

    def synth_path_for_arch(self, arch):
        return self.paths.get(arch)

    def synth_source(self):
        return (self.source, 1, "sha") if self.source else None

    def load_synth(self, path, expect_arch=None):
        self.source = os.path.abspath(path)

    def clear_synth(self):
        self.source = None

    def load_learned(self, path):
        pass


def test_an_arch_without_a_synth_table_removes_another_archs(tmp_path, monkeypatch):
    """With no sm_103a table (the repo commits one, so this stands one in), a worker forked from a
    parent warm on sm_120a kept sm_120a's installed, so the binder admitted a register sm_103a's own table refuses.
    Here the stand-in sass_rw has no table for sm_103a."""
    table = tmp_path / "rw_synth.json.gz"
    table.write_bytes(b"x")
    rw = _FakeRW({"sm_120a": str(table)})
    monkeypatch.delenv("SASS_RW_SYNTH", raising=False)
    monkeypatch.setenv("SASS_RW_LEARNED", "0")
    monkeypatch.setitem(vsass_rw.TIERS, "synth", None)
    monkeypatch.setitem(vsass_rw.TIERS, "learned", None)
    vsass_rw.load_tiers("sm_120a", rw)
    assert vsass_rw.live_synth_path(rw) == str(table)
    rep = vsass_rw.load_tiers("sm_103a", rw)
    assert vsass_rw.live_synth_path(rw) is None and vsass_rw.TIERS["synth"] is None
    assert rep["synth"] is None and any("removed" in w for w in rep["warnings"]), rep
