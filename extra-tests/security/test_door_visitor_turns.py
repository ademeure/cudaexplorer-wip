"""The front door's turns for visitors' reads of the ISA viewer (studio/cloud/_frontdoor_tokens.py): the viewer's
scripts and styles take turns of their own kind, VISITOR_ISA_FILES_AT_ONCE for the door and
VISITOR_ISA_FILES_PER_ADDRESS for one address, so an Atlas pane's frame, which loads about 30 of them before it can
say ready, never waits behind other visitors' reads of the viewer's API. A visitor's gzipped build may be up to
MAX_PACKED_BODY on the wire, so every link the store keeps can be built."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "studio/cloud"))

import door_preview  # noqa: E402
import frontdoor  # noqa: E402

ADDR = "198.51.100.7"


def test_only_the_viewers_scripts_and_styles_are_code_files():
    for path in ("/atlas/views.js", "/lifecycle.mjs", "/atlas.css"):
        assert door_preview.isa_code_file(path), path
    # a page, a data file, the API and a hidden folder take the other turns, or none
    for path in ("/atlas.html", "/db/f2fp_index.sm_120a.json.gz", "/api/archs", "/api/x.js", "/server/http.js"):
        assert not door_preview.isa_code_file(path), path


def test_a_script_takes_its_own_turn_while_every_other_turn_is_held(monkeypatch):
    monkeypatch.setattr(frontdoor, "VISITOR_ISA_WAIT_S", 0.2)
    monkeypatch.setattr(frontdoor, "_VISITOR_ISA", threading.BoundedSemaphore(1))
    monkeypatch.setattr(frontdoor, "_VISITOR_ISA_HELD", {ADDR: frontdoor.VISITOR_ISA_PER_ADDRESS})
    monkeypatch.setattr(frontdoor, "_VISITOR_ISA_FILES", threading.BoundedSemaphore(1))
    monkeypatch.setattr(frontdoor, "_VISITOR_ISA_FILES_HELD", {})
    monkeypatch.setattr(frontdoor, "_VISITOR_ISA_WAITING", {})
    assert frontdoor._VISITOR_ISA.acquire()                     # another visitor's read holds the door's one turn
    try:
        assert not frontdoor._visitor_isa_take(ADDR)              # a data file or the API waits, then gives up
        assert frontdoor._visitor_isa_take(ADDR, files=True)      # a script goes
        assert frontdoor._VISITOR_ISA_FILES_HELD == {ADDR: 1}
        assert not frontdoor._visitor_isa_take("198.51.100.8", files=True)   # the door's one script turn is held
        frontdoor._visitor_isa_give(ADDR, files=True)
        assert frontdoor._VISITOR_ISA_FILES_HELD == {} and frontdoor._VISITOR_ISA_WAITING == {}
        # an address that holds its share of script turns waits for one of its own
        monkeypatch.setattr(frontdoor, "_VISITOR_ISA_FILES_HELD", {ADDR: frontdoor.VISITOR_ISA_FILES_PER_ADDRESS})
        assert not frontdoor._visitor_isa_take(ADDR, files=True)
        assert frontdoor._VISITOR_ISA_FILES_HELD == {ADDR: frontdoor.VISITOR_ISA_FILES_PER_ADDRESS}
    finally:
        frontdoor._VISITOR_ISA.release()
    assert frontdoor._VISITOR_ISA_HELD == {ADDR: frontdoor.VISITOR_ISA_PER_ADDRESS}


def test_visitors_leave_most_of_the_viewers_connections_to_the_people_signed_in():
    assert frontdoor.VISITOR_ISA_AT_ONCE + frontdoor.VISITOR_ISA_FILES_AT_ONCE <= 32


def test_a_packed_build_may_carry_any_stored_link():
    from lineinfo_split import share_store
    assert door_preview.MAX_BUILD_BODY < share_store.MAX_STORED_BYTES < door_preview.MAX_PACKED_BODY < 1_000_000
    # four visitor builds at once, each its unpacked JSON and its gzip
    assert door_preview.VISITOR_BUILD_ROOM == 4 * (door_preview.MAX_UNPACKED_BUILD + door_preview.MAX_PACKED_BODY)
