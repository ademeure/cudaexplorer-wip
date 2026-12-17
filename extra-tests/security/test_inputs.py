"""Inputs that must not run code or reach files: pickles read back from caches (rsi_core.plain_pickle), nvcc flags
under the default policy, #include directives in posted sources, and the values of ``defines``."""
from __future__ import annotations

import collections
import pickle

import pytest

from lineinfo_split import include_guard
from lineinfo_split.serve import nvcc_policy
from rsi_core import plain_pickle

_Point = collections.namedtuple("_Point", "x y")


class _Planted:
    """A pickle whose load would create ``path``."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return open, (self.path, "w")


def test_plain_data_reads_back_and_a_class_only_when_admitted():
    value = {"a": [1, 2.5, (3, "x")], 4: {1}, "c": collections.Counter("aa"), "b": b"\0"}
    assert plain_pickle.loads(pickle.dumps(value)) == value
    with pytest.raises(pickle.UnpicklingError):
        plain_pickle.loads(pickle.dumps(_Point(1, 2)))
    assert plain_pickle.loads(pickle.dumps(_Point(1, 2)), plain_pickle.class_table([_Point])) == _Point(1, 2)


def test_a_pickle_that_would_run_code_is_refused_and_runs_nothing(tmp_path):
    marker = tmp_path / "ran"
    for protocol in (0, 2, pickle.HIGHEST_PROTOCOL):
        with pytest.raises(pickle.UnpicklingError):
            plain_pickle.loads(pickle.dumps(_Planted(str(marker)), protocol=protocol))
    for name in (b"os\nsystem", b"builtins\neval", b"subprocess\nPopen", b"builtins\nbytes"):
        with pytest.raises(pickle.UnpicklingError):
            plain_pickle.loads(b"c" + name + b"\n(Vtrue\ntR.")
    assert not marker.exists()


def test_a_length_the_data_lacks_is_a_refusal():
    with pytest.raises(pickle.UnpicklingError):
        plain_pickle.loads(b"\x80\x05\x8e" + (1 << 40).to_bytes(8, "little"))


@pytest.mark.parametrize("flags", [["-include", "/etc/passwd"], ["-Xcompiler", "-include,/etc/passwd"],
                                   ["--compiler-bindir=/tmp"], ["-I/"], ["-ccbin", "/bin/sh"], ["-o", "x"],
                                   ["-DFOO=1"], ["--maxrregcount=256"], ["-Xptxas", "-v"]])
def test_the_default_policy_refuses_flags_that_name_paths_or_tools(flags):
    clean, why = nvcc_policy.validate_flags(flags, policy="safe")
    assert clean is None and why


def test_the_default_policy_keeps_code_generation_flags():
    flags = ["-O3", "--use_fast_math", "-maxrregcount=128", "--ftz=true", "--expt-relaxed-constexpr"]
    assert nvcc_policy.validate_flags(flags) == (flags, None)
    with pytest.raises(ValueError):
        nvcc_policy.resolve_policy("everything")      # a typo in the setting fails closed


@pytest.mark.parametrize("line", ['#include "/etc/passwd"', "#include </etc/passwd>", '#include "../../secret.h"',
                                  "#include <cuda_runtime.h/../../../etc/passwd>",
                                  "#define P </etc/passwd>\n#include P", '#if __has_include("/etc/passwd")\n#endif'])
def test_an_include_outside_the_posted_tree_is_refused(line):
    refusal = include_guard.refusal({"kernel.cu": line + "\n__global__ void k() {}\n"})
    assert refusal is not None and refusal["code"] == include_guard.CODE


def test_includes_inside_the_tree_and_toolkit_headers_are_answered():
    files = {"kernel.cu": '#include "lib/helpers.cuh"\n#include <cuda_fp16.h>\n__global__ void k() {}\n',
             "lib/helpers.cuh": "#pragma once\n"}
    assert include_guard.refusal(files) is None


@pytest.mark.parametrize("value", ["$(touch pwned)", "`id`", "1;rm -rf /", "1|id", "1>out", "x" * 65])
def test_a_define_value_is_a_literal_or_a_name(value):
    pytest.importorskip("clang.cindex", reason="defines are checked by the module that needs libclang")
    from lineinfo_split import clang_setup
    tokens, why = clang_setup.validate_defines({"N": value})
    assert tokens is None and why
    assert clang_setup.validate_defines({"N": 256, "MODE": "FAST"})[1] is None
