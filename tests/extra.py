# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pytest==9.1.1", "numpy==2.5.3", "zstandard==0.25.0", "pyelftools==0.33", "blake3==1.0.10",
#                 "mcp==1.30.0", "h5py==3.16.0", "modal==1.5.5", "libclang==18.1.1"]
# ///
"""The rest of the CPU suite, which make test leaves out. Pass paths or pytest selectors to choose tests.

Keep the dependencies equal to those of tests/unit.py, so that both share one environment.
"""
import sys
from unit import QUICK, ROOT, run


# pytest options whose value can follow as a separate argument, which is then not a selection
VALUED = {"-k", "-m", "-p", "-c", "--ignore", "--ignore-glob", "--deselect", "--rootdir", "--basetemp",
          "--confcutdir"}


def names_tests(args):
    """Whether the arguments select tests under extra-tests themselves."""
    for before, arg in zip([None, *args], args):
        path = (ROOT / arg.split("::")[0]).resolve()
        if (before not in VALUED and not arg.startswith("-") and path.is_relative_to(ROOT / "extra-tests")
                and path.exists()):
            return True
    return False


if __name__ == "__main__":
    args = sys.argv[1:]
    if not names_tests(args):
        args[:0] = ["extra-tests", *(f"--deselect=extra-tests/{case}" for case in QUICK)]
    sys.exit(run(args, []))
