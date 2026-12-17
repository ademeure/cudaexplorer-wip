"""The words of the first messages (studio/kernelscope/webui/first_words.md, read by lineinfo_split/first_words.py).

The shipped file holds every message whole, the public introduction included, and the Welcome ends where the public
introduction begins. A copy from before the public introduction was added still reads, so an operator's overlay keeps
working. The front door's sign-in page and the page shell's About still get their words."""
import sys
from pathlib import Path

from lineinfo_split import first_words as fw

ROOT = Path(__file__).resolve().parents[2]


def test_the_shipped_file_holds_every_message():
    words = fw.read()
    assert sorted(words) == sorted(name for name, _keys, _blocks in fw.MESSAGES.values())
    welcome, intro = words["welcome"]["text"], words["public-introduction"]["text"]
    assert welcome.startswith("id: ") and "title: Welcome to CUDA Explorer\n" in welcome
    assert intro.startswith("title: Welcome to CUDA Explorer [BETA]\n"
                            "notice: This is the introduction of www.cudaexplorer.com.\n")
    # each section stops at the next heading
    assert "over-engineered" not in welcome and "over-engineered" in intro
    assert "About CUDA Explorer" not in intro
    assert words["about"]["title"] == "About CUDA Explorer"
    assert words["about"]["html"].startswith("<p>CUDA Explorer maps")


def test_a_copy_without_the_public_introduction_still_reads(tmp_path):
    shipped = fw.PATH.read_text(encoding="utf-8")
    start, end = shipped.index("# Public introduction\n"), shipped.index("# About\n")
    path = tmp_path / fw.NAME
    path.write_text(shipped[:start] + shipped[end:], encoding="utf-8")
    words = fw.read(path)
    assert "public-introduction" not in words
    assert words["welcome"] == fw.read()["welcome"] and words["sign-in"] == fw.read()["sign-in"]


def test_the_shell_and_the_door_still_get_their_words():
    # the page shell carries the About and the sign-in dialog, and never the Welcomes, which welcome.js fetches
    tag = fw.shell_tag([]).decode()
    assert "About CUDA Explorer" in tag and "Log in to do this" in tag
    assert "over-engineered" not in tag and "self-hosted workspace" not in tag
    sys.path.append(str(ROOT / "studio/cloud"))
    import _frontdoor_pages
    page = _frontdoor_pages.signin_page(login_words=fw.read()["login"]).decode()
    assert "<h2>CUDA Explorer</h2>" in page
    assert '<p class=h>If this workspace requires an invite, ask its owner for a link.</p>' in page
