"""Listings filed under the door's earlier key are never read.

Earlier releases filed twin listings that KernelScope rendered in the door's store as nvdisasm's own, under the "L1"
key, and an installation's stores still hold them. Today's code checks every twin rendering before it files anything,
so its key must differ from that one for every listing, and an old entry is then made again once."""
import hashlib

from rsi_core.nvdisasm import nvbinary, store


def _r16_key(ident, flags, caps, digest):
    head = "\0".join(("L1", ident.sha256, ident.version, str(len(flags)), *flags, *caps))
    return hashlib.sha256(head.encode() + b"\0" + digest).digest()


def test_no_listing_is_filed_under_the_key_that_held_unchecked_renderings():
    ident = nvbinary.Identity("/x/nvdisasm", "Build cuda_13.5", "ab" * 32, "t" * 16, "banner")
    digest = hashlib.sha256(b"a cubin").digest()
    for flags in (("-gi", "-hex"), ("-g", "-hex"), ("-c", "-plr", "-lrm", "narrow")):
        assert store._listing_key(ident, flags, (), digest) != _r16_key(ident, flags, (), digest)
