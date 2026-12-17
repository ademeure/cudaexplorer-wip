"""TestSuite and load_tests: a directory of cases with one input-key set and expected count, for
iterate's suite runner. h5.py re-exports both."""
from __future__ import annotations

import os

import torch


_H5_EXTS = {".h5", ".hdf5"}
_PT_EXTS = {".pt", ".pth"}
_ALL_EXTS = _H5_EXTS | _PT_EXTS


class TestSuite:
    """Cases loaded from a directory: ``cases`` as ``(name, input, expected)``, the shared
    ``input_keys`` and ``n_expected``, and the ``directory``. ``tests =
    kbox.h5.load_tests("data/mlp_cases/")`` in a ``kbox iterate`` test file."""

    def __init__(self, cases, input_keys, n_expected, directory):
        self.cases = cases
        self.input_keys = input_keys
        self.n_expected = n_expected
        self.directory = directory

    def __len__(self):
        return len(self.cases)

    def __iter__(self):
        for name, inputs, expected in self.cases:
            yield inputs, expected

    def __getitem__(self, idx):
        return self.cases[idx]

    def __repr__(self):
        return (f"TestSuite({len(self.cases)} cases, "
                f"inputs={self.input_keys}, "
                f"n_expected={self.n_expected})")


def load_tests(directory, device="cuda", expected_prefix="expected"):
    """Load every ``.h5``/``.pt`` in ``directory`` with :func:`load_test` into a
    :class:`TestSuite`, each validated against the first file's input keys and expected count.
    Raises ValueError on an empty directory, a schema mismatch or a load error."""
    # Lazy: h5.py imports this module.
    from .h5 import load_test

    dir_path = os.path.abspath(directory)
    if not os.path.isdir(dir_path):
        raise ValueError(f"Not a directory: {directory}")

    files = sorted(
        f for f in os.listdir(dir_path)
        if os.path.splitext(f)[1].lower() in _ALL_EXTS
    )
    if not files:
        raise ValueError(
            f"No .h5/.hdf5/.pt/.pth files found in {directory}")

    cases = []
    ref_keys = None
    ref_n_exp = None
    ref_file = None

    for fname in files:
        fpath = os.path.join(dir_path, fname)
        inputs, expected = load_test(fpath, device=device,
                                     expected_prefix=expected_prefix)

        cur_keys = sorted(
            k for k, v in inputs.items() if isinstance(v, torch.Tensor))
        cur_n_exp = len(expected)

        if ref_keys is None:
            ref_keys = cur_keys
            ref_n_exp = cur_n_exp
            ref_file = fname
        else:
            if cur_keys != ref_keys:
                missing = set(ref_keys) - set(cur_keys)
                extra = set(cur_keys) - set(ref_keys)
                parts = [f"Input key mismatch in '{fname}' "
                         f"vs reference '{ref_file}'."]
                if missing:
                    parts.append(f"  Missing: {sorted(missing)}")
                if extra:
                    parts.append(f"  Extra:   {sorted(extra)}")
                parts.append(f"  Expected: {ref_keys}")
                raise ValueError("\n".join(parts))

            if cur_n_exp != ref_n_exp:
                raise ValueError(
                    f"Expected output count mismatch in '{fname}': "
                    f"got {cur_n_exp}, reference '{ref_file}' has "
                    f"{ref_n_exp}")

        cases.append((fname, inputs, expected))

    return TestSuite(cases, ref_keys, ref_n_exp, dir_path)
