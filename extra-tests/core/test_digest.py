"""rsi_core.digest: the algorithm-named digest of fill bytes."""
import hashlib

import pytest

from rsi_core import digest as dg

DATA = bytes(range(256)) * 4097          # not a multiple of any chunk size


def _blake3_hex(data):
    blake3 = pytest.importorskip("blake3")
    return blake3.blake3(data).hexdigest()


def test_parse_and_make_round_trip():
    hexd = hashlib.sha256(DATA).hexdigest()
    assert dg.make("sha256", hexd) == f"sha256:{hexd}"
    assert dg.parse(f"sha256:{hexd}") == ("sha256", hexd)
    assert dg.parse(f"blake3:{hexd}") == ("blake3", hexd)
    assert dg.from_sha256(hexd.upper()) == f"sha256:{hexd}"


@pytest.mark.parametrize("bad", [
    None, 7, "", "sha256", "sha256:", "md5:" + "0" * 32, "sha256:" + "0" * 63,
    "sha256:" + "g" * 64, "blake3:" + "0" * 65, "SHA256:" + "0" * 64,
    "0" * 64,                            # a bare hex names no algorithm
])
def test_parse_refuses_malformed(bad):
    with pytest.raises(ValueError):
        dg.parse(bad)
    assert not dg.is_digest(bad)


def test_of_bytes_matches_the_reference_hashes():
    assert dg.of_bytes(DATA, "sha256") == "sha256:" + hashlib.sha256(DATA).hexdigest()
    assert dg.of_bytes(DATA, "blake3") == "blake3:" + _blake3_hex(DATA)


@pytest.mark.parametrize("alg", ["sha256", "blake3"])
def test_streamed_equals_whole(alg):
    if alg == "blake3":
        pytest.importorskip("blake3")
    h = dg.hasher(alg)
    for i in range(0, len(DATA), 70001):
        h.update(memoryview(DATA)[i:i + 70001])
    assert h.digest() == dg.of_bytes(DATA, alg)
    assert dg.of_chunks([DATA[:5], DATA[5:]], alg) == dg.of_bytes(DATA, alg)


def test_hasher_refuses_unknown_algorithm():
    with pytest.raises(ValueError, match="md5"):
        dg.hasher("md5")


def test_blake3_absent_refuses_in_words(monkeypatch):
    monkeypatch.setattr(dg, "blake3_module", lambda: None)
    assert dg.available() == ("sha256",)
    assert dg.preferred() == "sha256"
    with pytest.raises(ValueError, match="blake3.*not installed"):
        dg.hasher("blake3")


def test_preferred_follows_the_peer():
    pytest.importorskip("blake3")
    assert dg.preferred() == "blake3"
    assert dg.preferred(["sha256", "blake3"]) == "blake3"
    assert dg.preferred(["sha256"]) == "sha256"
    assert dg.preferred([]) is None
    assert dg.preferred(["md5"]) is None


def test_recipe_digest_reads_both_keys():
    hexd = hashlib.sha256(DATA).hexdigest()
    b3 = "blake3:" + "a" * 64
    assert dg.recipe_digest({"pattern": "randn"}) is None
    # the old key: a bare sha256 hex
    assert dg.recipe_digest({"sha256": hexd}) == f"sha256:{hexd}"
    assert dg.recipe_digest({"digest": b3}) == b3
    assert dg.recipe_digest({"digest": f"sha256:{hexd}"}) == f"sha256:{hexd}"
    # one recipe states one digest; a garbled one refuses
    with pytest.raises(ValueError, match="both"):
        dg.recipe_digest({"sha256": hexd, "digest": b3})
    with pytest.raises(ValueError):
        dg.recipe_digest({"sha256": "sha256:" + hexd})
    with pytest.raises(ValueError):
        dg.recipe_digest({"digest": hexd})


def test_recipe_wire_keeps_sha256_on_the_old_key():
    hexd = hashlib.sha256(DATA).hexdigest()
    # an older worker refuses the unknown key 'digest': sha256 rides as before
    assert dg.recipe_wire(f"sha256:{hexd}") == {"sha256": hexd}
    assert dg.recipe_wire("blake3:" + "b" * 64) == {"digest": "blake3:" + "b" * 64}


def test_row_digest_reads_old_and_new_rows():
    hexd = hashlib.sha256(DATA).hexdigest()
    assert dg.row_digest({"fill_sha256": hexd}) == f"sha256:{hexd}"
    assert dg.row_digest({"fill_digest": "blake3:" + "c" * 64}) == "blake3:" + "c" * 64
    assert dg.row_digest({}) is None
    # both, agreeing (a row a tool rewrote): fine; disagreeing: refused
    assert dg.row_digest({"fill_sha256": hexd,
                          "fill_digest": f"sha256:{hexd}"}) == f"sha256:{hexd}"
    with pytest.raises(ValueError):
        dg.row_digest({"fill_sha256": hexd, "fill_digest": "blake3:" + "c" * 64})
    with pytest.raises(ValueError):
        dg.row_digest({"fill_digest": "nope"})


def test_echo_digest_reads_old_and_new_echoes():
    hexd = hashlib.sha256(DATA).hexdigest()
    assert dg.echo_digest({"source": "pattern", "sha256": hexd}) == f"sha256:{hexd}"
    assert dg.echo_digest({"source": "pattern", "digest": "blake3:" + "d" * 64,
                           }) == "blake3:" + "d" * 64
    assert dg.echo_digest({"source": "pattern", "digest": f"sha256:{hexd}",
                           "sha256": hexd}) == f"sha256:{hexd}"
    assert dg.echo_digest({"source": "pattern"}) is None
    assert dg.echo_digest({"source": "pattern", "sha256": "zz"}) is None
    # an echo whose two keys disagree names no digest
    assert dg.echo_digest({"digest": "blake3:" + "d" * 64, "sha256": hexd}) is None


@pytest.mark.parametrize("bad", [None, "", False, 0, [], {}, "xyz"])
@pytest.mark.parametrize("key", ["fill_sha256", "fill_digest"])
def test_a_present_malformed_row_digest_refuses(key, bad):
    """Absent means the key is missing: a present value that is not a
    well-formed digest (falsy ones included) refuses, never reads as none."""
    with pytest.raises(ValueError):
        dg.row_digest({key: bad})


@pytest.mark.parametrize("bad", [None, "", False, 0, [], "xyz"])
@pytest.mark.parametrize("key", ["sha256", "digest"])
def test_a_present_malformed_recipe_digest_refuses(key, bad):
    with pytest.raises(ValueError):
        dg.recipe_digest({"pattern": "randn", key: bad})


@pytest.mark.parametrize("n", [0, 1, (1 << 20) + 3])
def test_of_zeros_is_the_digest_of_zero_bytes(n):
    assert dg.of_zeros(n, "sha256") == dg.of_bytes(bytes(n), "sha256")
    if dg.blake3_available():
        assert dg.of_zeros(n, "blake3") == dg.of_bytes(bytes(n), "blake3")
