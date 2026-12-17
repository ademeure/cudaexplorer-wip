"""The SASS editor's command line, run as ``python -m kerneltools.sass_edit_cli <verb>``. The verbs
live in kerneltools.sassedit (``sassedit.edit_cli``)."""
from kerneltools.sassedit.edit_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
