"""The devel images' CUDA base (kernelbox.modal_shared.CUDA_BASE, finish_cuda_base): NVIDIA's CUDA 13.5.0 devel
image runs its own toolkit with no wheel laid over it, so the image build checks each tool's banner against the
pins instead. The published images start from the slim base and are not affected."""
import shlex
import subprocess

import pytest

pytest.importorskip("modal")

from kernelbox import _modal_prebuilt, modal_bins
from kernelbox import modal_shared as ms
from rsi_core import toolkit

PINS = {"nvcc": toolkit.VERSION, "ptxas": toolkit.VERSION, "cuobjdump": toolkit.VERSION,
        "nvdisasm": toolkit.ORACLE_VERSION}


class _Recorder:
    """Records an image definition: the RUN and ENV lines modal_shared._one_layer writes, and plain
    run_commands and env calls."""

    def __init__(self):
        self.cmds, self.env_ = [], {}

    def dockerfile_commands(self, lines, ignore=()):
        for line in lines:
            kind, _, rest = line.partition(" ")
            if kind == "RUN":
                self.cmds.append(rest)
            elif kind == "ENV":
                name, _, value = rest.partition("=")
                self.env_[name] = shlex.split(value)[0] if value else ""
        return self

    def run_commands(self, *cmds):
        self.cmds += cmds
        return self

    def env(self, values):
        self.env_.update(values)
        return self


def test_the_devel_base_builds_only_when_its_tools_are_the_pins(tmp_path):
    """A deploy under another KBOX_CUDA_TOOLKIT_VERSION or KG_ORACLE_BUILD fails in the image build instead
    of shipping tools that are not the pins. A banner's last word must be the pin exactly, and a tool that
    exits non-zero fails too."""
    img = ms.finish_cuda_base(_Recorder(), cuda_home=str(tmp_path))
    checks = [c for c in img.cmds if " --version) && " in c]
    assert len(checks) == len(PINS) and not [c for c in img.cmds if "pip install" in c or "ln -s" in c]
    assert img.env_["CUDA_HOME"] == str(tmp_path) and img.env_["NVDISASM"] == f"{tmp_path}/bin/nvdisasm"

    def banners(nvdisasm, nvdisasm_exit=0):
        (tmp_path / "bin").mkdir(exist_ok=True)
        for tool, version in {**PINS, "nvdisasm": nvdisasm}.items():
            exe = tmp_path / "bin" / tool
            exe.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release 13.x, V{version}'\n"
                           "echo 'Build cuda_13.x.r13.x/compiler.0_0'\n"
                           f"exit {nvdisasm_exit if tool == 'nvdisasm' else 0}\n")
            exe.chmod(0o755)
        return [subprocess.run(["sh", "-c", c], capture_output=True, text=True, timeout=60) for c in checks]

    assert [r.returncode for r in banners(toolkit.ORACLE_VERSION)] == [0] * len(PINS)
    for wrong in ("13.4.92", toolkit.ORACLE_VERSION + "0", toolkit.ORACLE_VERSION.replace(".", "x")):
        failed = [r for r in banners(wrong) if r.returncode]
        assert len(failed) == 1 and f"has no nvdisasm {toolkit.ORACLE_VERSION}, the pin" in failed[0].stderr, wrong
    assert [r.returncode for r in banners(toolkit.ORACLE_VERSION, nvdisasm_exit=3)].count(0) == len(PINS) - 1


def test_the_devel_base_refuses_a_cccl_it_does_not_ship(monkeypatch):
    """The devel images run their base's own CCCL, so a KBOX_CUDA_CCCL_VERSION override would be ignored
    there: the image definition refuses it instead."""
    monkeypatch.setattr(ms, "_CUDA_CCCL_VERSION", "13.3.4.3.1")
    with pytest.raises(ValueError, match="KBOX_CUDA_CCCL_VERSION=13.3.4.3.1.*unset it, or deploy the slim images"):
        ms.finish_cuda_base(_Recorder())
    monkeypatch.setattr(ms, "_CUDA_CCCL_VERSION", ms._CUDA_CCCL_PIN)
    assert ms.finish_cuda_base(_Recorder()).cmds


@pytest.mark.parametrize("build", [ms.finish_cuda_base, ms._add_cuda_toolkit_slim, ms._add_nvdisasm])
def test_an_image_names_the_oracle_only_when_the_deploy_selected_one(build, monkeypatch):
    """An image's nvdisasm is the deploying process's ORACLE_VERSION, so a deploy under KG_ORACLE_BUILD
    passes it on to the containers, and a deploy with none (the default 13.5.37 oracle) adds no key."""
    monkeypatch.setattr(toolkit, "ORACLE_SELECTED", "13.4.92")
    assert build(_Recorder()).env_["KG_ORACLE_BUILD"] == "13.4.92"
    monkeypatch.setattr(toolkit, "ORACLE_SELECTED", None)
    assert "KG_ORACLE_BUILD" not in build(_Recorder()).env_


def test_the_devel_switches_choose_the_cuda_base_and_nothing_overrides_it():
    for label, switch in (("gpu", "KBOX_GPU_BASE"), ("cpu-nvrtc", "KBOX_CPU_NVRTC_BASE")):
        assert ms.image_bases(label, {switch: "devel"})["base"] == ms.CUDA_BASE
        assert ms.image_bases(label, {switch: "devel", "KBOX_CUDA_BASE_IMAGE": "x"})["base"] == ms.CUDA_BASE
        assert ms.image_bases(label, {})["base"] == ms.SLIM_BASE_REGISTRY      # what a release publishes
    assert ms.CUDA_BASE in modal_bins.IMAGE_BASES and ms.CUDA_BASE in _modal_prebuilt.BASE_FACTS
