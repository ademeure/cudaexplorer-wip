"""``python -m kerneltools.sassedit <verb>``: the SASS editor's command line with the library's
verbs only. It refuses ``ab``, which runs on a GPU and lives in KernelBox: ``kbox sass ab`` and
``python -m kernelbox.sassedit ab`` carry it."""
import sys

from kerneltools.sassedit.cli import command_line

raise SystemExit(command_line(sys.argv[1:]))
