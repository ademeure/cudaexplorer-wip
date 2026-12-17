"""NCU's per-instruction page (serve/ncu_source.py): a count whose column the profile did not collect is None, never
0. A page of named counts alone sampled no stalls, and a page of samples alone counted no instructions, so its rows,
its hottest rows and its text say "-" for the executed count instead of a wrong 0."""
import csv
import io

from lineinfo_split.serve import ncu_source as ns

PROG = ["      LDC R1, c[0x0][0x37c]", "      LDG.E R7, desc[UR4][R6.64+0x34]", "      FFMA.FTZ R11, R2, R5, R7",
        "@P0   EXIT", "      BRA `(.L_x_0) 0x7c831f5b9340"]
DISASM = [(0x0, 0x000FE200000008000000DF00FF017B82, "LDC R1, c[0x0][0x37c]"),
          (0x10, 0x000EA8000C1E1900, "LDG.E R7, desc[UR4][R6.64+0x34]"),
          (0x20, 0x004FC80000010007, "FFMA.FTZ R11, R2.reuse, R5, R7"),
          (0x30, 0x000FEA000380000, "@P0 EXIT"),
          (0x40, 0x000FC0000383FFFF, "BRA `(.L_x_0)")]
BASE = 0x7C831F5B9300


def _page(header, cell):
    """ncu's page with ``header``'s columns: every count cell holds ``cell``."""
    buf = io.StringIO()
    buf.write('"Kernel Name","complex_math",\n')
    w = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    w.writerow(header)
    for i, text in enumerate(PROG):
        w.writerow([f"{BASE + 16 * i:#x}", text] + [cell] * (len(header) - 2))
    return buf.getvalue()


def _sidecar(header, cell):
    return ns.build_sidecar(ns.parse_source_csv(_page(header, cell)), symbol="complex_math", disasm=DISASM,
                            arch="sm_103a", meta=None)


def test_a_page_of_counts_alone_sampled_nothing():
    summary = ns.summary_of(_sidecar(["Address", "Source", "Instructions Executed", "Thread Instructions Executed"],
                                     "128"))
    assert summary["sampled"] is False and summary["samples"] is None and summary["not_issued"] is None, summary
    assert summary["executed"] == 128 * len(PROG) and summary["rows"] == len(PROG), summary


def test_a_page_of_samples_alone_counted_no_instructions():
    doc = _sidecar(["Address", "Source", "Warp Stall Sampling (All Samples)"], "3")
    summary = ns.summary_of(doc)
    assert summary["executed"] is None and summary["samples"] == 3 * len(PROG), summary
    # its hottest rows, its filtered rows and its text say so too
    assert summary["top"][0]["executed"] is None
    view = ns.view_rows(doc)
    assert view["rows"][0]["executed"] is None
    assert ns.view_text(view, samples=15, with_text=False).splitlines()[1].endswith("\t-"), view


def test_a_row_with_threads_but_no_count_ran_an_unknown_number_of_times():
    # The page's hover and exec column call such a row's count unknown, so the Profile card's hottest rows never say
    # "executed 0x" for it. A row with neither a count nor threads never ran.
    counted = {"totals": {"executed": 128, "samples": 5}}
    assert ns._executed(counted, {"samples": 5, "threads": 4096}) is None
    assert ns._executed(counted, {"samples": 5}) == 0 and ns._executed(counted, {"executed": 7, "threads": 9}) == 7
    # a page stored before that rule kept "executed": 0 in its hottest rows, which are read again from the rows
    stored = dict(counted, rows=[{"addr": 16, "samples": 5, "threads": 4096}, {"addr": 32, "samples": 2}],
                  top=[{"addr": 16, "samples": 5, "executed": 0}, {"addr": 32, "samples": 2, "executed": 0},
                       {"addr": 48, "samples": 1, "executed": 3}])
    assert [t["executed"] for t in ns.summary_of(stored)["top"]] == [None, 0, 3]
