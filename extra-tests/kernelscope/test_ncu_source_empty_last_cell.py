"""NCU's per-instruction page (serve/ncu_source.py): a data row whose last column is empty keeps the header's width,
while a trailing comma past that width is still dropped. NCU 2026.2 leaves memory_type empty for UTMALDG on the B200,
and that column can be the last one."""
import csv
import io

from lineinfo_split.serve import ncu_source as ns

HEADER = ["Address", "Source", "Instructions Executed", "Address Space", "memory_type"]
ROWS = [("0x7c831f5b9300", "      LDC R1, c[0x0][0x37c]", "128", "-", "-"),
        ("0x7c831f5b9310", "      UTMALDG.2D [UR8], [UR4]", "128", "Global", "")]


def _page(rows=ROWS):
    """ncu's page: every cell quoted and the Kernel Name line ending in a comma."""
    buf = io.StringIO()
    buf.write('"Kernel Name","k",\n')
    w = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(rows)
    return buf.getvalue()


def test_a_row_whose_last_cell_is_empty_keeps_the_headers_width():
    k = ns.parse_source_csv(_page())
    assert k[0]["kernel_name"] == "k" and k[0]["columns"] == HEADER
    assert len(k[0]["rows"]) == len(ROWS)
    assert k[0]["rows"][-1]["cells"]["memory_type"] == ""


def test_a_trailing_comma_past_the_headers_width_is_still_dropped():
    lines = _page().splitlines()
    lines[2] += ","
    assert len(ns.parse_source_csv("\n".join(lines) + "\n")[0]["rows"]) == len(ROWS)
