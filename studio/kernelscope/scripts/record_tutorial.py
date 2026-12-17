#!/usr/bin/env python3
"""Write a tutorial kernel's recorded bundle (lineinfo_split.tutorial.record), the GPU results a tutorial ships.

Reads a RECORDING: the data dir and workdir of a serve on which the kernel
was built and every capture ran on a real GPU. Writes
demos/tutorial/<kernel>/recorded/<arch>/{manifest.json, captures.tar.xz}, and
drops from recorded/unverified.json what the new recording made current. It prints
what the mark still says and the recordings the release still owes ("owed").
Thin: the work is lineinfo_split.tutorial.record.

  record_tutorial.py --kernel softmax_rows --data D --work W --require all
  record_tutorial.py --kernel bug_hunt --data D --work W \\
      --require histogram_crash:sasstrace --require flag_hang:ktime
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from lineinfo_split import tutorial, tutorial_bundle  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", required=True, help="a kernel under demos/tutorial, or its directory")
    ap.add_argument("--name", help="the kernel's name in the recording serve when it is not its directory's, as "
                                   "the default starting kernel's is (demo_saxpy_fma, in demos/starting/saxpy_fma)")
    ap.add_argument("--data", required=True, help="the recording serve's --data dir (read only)")
    ap.add_argument("--work", required=True, help="the recording serve's --workdir (read only)")
    ap.add_argument("--function", action="append",
                    help="a function to ship (repeat; default: every <function>.toml)")
    ap.add_argument("--arch", help="refuse unless the recording is built for this arch")
    ap.add_argument("--require", action="append",
                    help=f"a kind that must be there: all, KIND or FUNCTION:KIND "
                         f"(repeat); kinds: {', '.join(tutorial_bundle.KINDS)}")
    ap.add_argument("--board", help="the board every capture must be, as the boundary's served "
                                     "catalog names it (a local box serves its own, such as an RTX PRO 6000 "
                                     "Blackwell Workstation Edition); default: the static catalog's for the GPU type")
    ap.add_argument("--board-source", help="where --board was read, e.g. 'served catalog of my-workstation' "
                                            "(required with --board; written into the manifest)")
    ap.add_argument("--tutorial-dir", help="default: demos/tutorial")
    a = ap.parse_args()
    kd = Path(a.kernel) if Path(a.kernel).is_dir() else \
        Path(a.tutorial_dir or tutorial.default_tutorial_dir()) / a.kernel
    try:
        if a.board and not (a.board_source or "").strip():
            raise tutorial_bundle.TutorialError("board_source", "--board needs --board-source: where the board was read")
        m = tutorial.record(a.data, a.work, kd, functions=a.function, arch=a.arch,
                            require=tutorial_bundle.parse_require(a.require),
                            board=a.board, board_source=a.board_source, name=a.name)
    except tutorial_bundle.TutorialError as e:
        print(json.dumps(e.payload(), indent=1), file=sys.stderr)
        return 2
    out = kd / "recorded" / m["arch"]
    # what recorded/unverified.json still marks after this re-record, and the recordings still owed
    mark, owed = tutorial_bundle.unverified_mark(kd), tutorial_bundle.owed_rerecords(kd)
    print(json.dumps({"ok": True, "kernel": m["kernel"], "arch": m["arch"], "dir": str(out),
                      "archive_bytes": m["archive"]["bytes"], "gpu": m["gpu"],
                      "captures": [f"{c['function']}/{c['kind']}: {c['label']}"
                                   for c in m["captures"]],
                      "unverified": mark, "owed": owed}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
