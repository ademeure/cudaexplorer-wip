"""Tests for regflow.brtargets_sidecar: the BRX-target sidecar builder and attach.

# Every unproven path must leave branch_targets absent, so the function
# keeps its whole-function cfg_unresolved refusal.
"""

import os
import pickle
import struct
import tempfile
import unittest

import sass_rw
from regflow import brtargets_sidecar as bsc
from regflow import program as rprog
from regflow.liveness import Liveness
from regflow.rename import KernelAnalysis


# ELF64 cubin synthesis, with only what load_indirect_targets reads.

def _entry(boff, tgts):
    return struct.pack("<QI", boff, len(tgts)) + struct.pack(
        "<%dI" % len(tgts), *tgts)


def _svals(attr, body):
    return struct.pack("<BBH", 0x04, attr, len(body)) + body


def _mini_elf(sections):
    """Build ELF64LE bytes from (name, sh_type, sh_info, body) sections."""

    # Section 0 stays the NULL section.
    names = [""] + [n for n, _t, _i, _b in sections] + [".shstrtab"]
    strtab = b"\0"
    offs = {}
    for n in names[1:]:
        offs[n] = len(strtab)
        strtab += n.encode() + b"\0"
    bodies = [b for _n, _t, _i, b in sections] + [strtab]
    types = [t for _n, t, _i, _b in sections] + [3]        # SHT_STRTAB
    infos = [i for _n, _t, i, _b in sections] + [0]
    hdr_cnt = len(bodies) + 1
    ehsize = 0x40
    shentsize = 0x40
    # bodies after the ELF header, section headers after the bodies
    blobs, cur = [], ehsize
    for b in bodies:
        blobs.append((cur, len(b)))
        cur += len(b)
    shoff = cur
    eh = bytearray(ehsize)
    eh[:6] = b"\x7fELF" + bytes([2, 1])                    # ELF64, LE
    struct.pack_into("<Q", eh, 0x28, shoff)
    struct.pack_into("<HHH", eh, 0x3a, shentsize, hdr_cnt, hdr_cnt - 1)
    out = bytes(eh) + b"".join(bodies)
    sh = bytearray(shentsize)                              # NULL section
    for k, (name, typ, info) in enumerate(zip(names[1:], types, infos)):
        s = bytearray(shentsize)
        struct.pack_into("<II", s, 0, offs[name], typ)
        struct.pack_into("<QQ", s, 0x18, *blobs[k])
        struct.pack_into("<I", s, 0x2c, info)
        sh += s
    return out + bytes(sh)


_SAVED_LEARNED = None


_SAVED_REGFLOW_NATIVE = None


def setUpModule():
    # the sidecar's attach is what is tested, so the CFG passes run in Python, built library or not
    global _SAVED_LEARNED, _SAVED_REGFLOW_NATIVE
    _SAVED_LEARNED = sass_rw.LEARNED
    sass_rw.LEARNED = {}
    _SAVED_REGFLOW_NATIVE = os.environ.get("REGFLOW_NATIVE")
    os.environ["REGFLOW_NATIVE"] = "0"


def tearDownModule():
    sass_rw.LEARNED = _SAVED_LEARNED
    if _SAVED_REGFLOW_NATIVE is None:
        os.environ.pop("REGFLOW_NATIVE", None)
    else:
        os.environ["REGFLOW_NATIVE"] = _SAVED_REGFLOW_NATIVE


# A BRX at 0x20 dispatches to 0x40 (a block leader) and 0x60 (mid-block).
_SWITCH = [
    "MOV R2, 0x40",           # 0x00
    "MOV R7, 0x11",           # 0x10
    "BRX R2 -0x30",           # 0x20  site
    "BRA 0x80",               # 0x30
    "FADD R4, R7, 1",         # 0x40  case A (leader)
    "FMUL R5, R4, R4",        # 0x50
    "FADD R6, R7, 2",         # 0x60  case B target, mid-block
    "BRA 0x80",               # 0x70
    "EXIT",                   # 0x80
]
_SITE, _TGTS = 0x20, (0x40, 0x60)
_PLAIN = ["FADD R4, R5, 1", "EXIT"]


def _kernel(name, texts):
    return {"name": name, "arch": "sm_100a",
            "addrs": [16 * i for i in range(len(texts))],
            "texts": list(texts),
            "his": [0] * len(texts), "los": [0] * len(texts)}


def _cubin_bytes(name, n_insts, records, tsize=None):
    """One-function cubin; records=None gives no indirect attribute at all."""
    body = b""
    if records is not None:
        body = _svals(0x34, b"".join(_entry(o, t) for o, t in records))
    text_body = b"\x00" * (16 * n_insts if tsize is None else tsize)
    return _mini_elf([(".text." + name, 1, 0, text_body),
                      (".nv.info." + name, 0x70000000, 1, body)])


class SidecarCase(unittest.TestCase):
    """Tempdir fixture: a pool pickle + provenance cubins + builder."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def write_pool(self, kernels, fname="chunk000.pkl"):
        path = os.path.join(self.dir, fname)
        with open(path, "wb") as f:
            pickle.dump(kernels, f)
        return path

    def write_cubin(self, data, fname):
        path = os.path.join(self.dir, fname)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def build(self, pool_path, cubin_paths, force=False):
        index = bsc.build_index(cubin_paths)
        return bsc.build_chunk(pool_path, index, force=force)


class TestBuilder(SidecarCase):
    def test_happy_path_builds_and_validates(self):
        pool = self.write_pool([_kernel("ka", _SWITCH),
                                _kernel("kb", _PLAIN)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["kernels"], 2)
        self.assertEqual(st["brx_kernels"], 1)
        self.assertEqual(st["kept"], 1)
        sc_path = rprog.brtargets_sidecar_path(pool)
        self.assertTrue(os.path.exists(sc_path))
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        self.assertEqual(sc["version"], rprog.BRT_SIDECAR_VERSION)
        self.assertEqual(sc["pins"][0], rprog.words_pin(
            _kernel("ka", _SWITCH)))
        self.assertIsNone(sc["pins"][1])
        self.assertEqual(sc["names"], ["ka", "kb"])
        self.assertEqual(sc["maps"], [{_SITE: _TGTS}, None])

    def test_existing_sidecar_skipped_unless_force(self):
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        self.assertIsNotNone(self.build(pool, [cub]))
        self.assertIsNone(self.build(pool, [cub]))
        self.assertIsNotNone(self.build(pool, [cub], force=True))

    def test_unmatched_name_drops(self):
        pool = self.write_pool([_kernel("kz", _SWITCH)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_unmatched"], 1)
        self.assertEqual(st["kept"], 0)

    def test_no_record_drops(self):
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), None), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_no_record"], 1)
        self.assertEqual(st["kept"], 0)

    def test_malformed_record_poisons(self):
        # A truncated SVAL body: an entry head with no targets.
        bad = _svals(0x34, b"\x20" + b"\x00" * 11)
        data = _mini_elf([(".text.ka", 1, 0, b"\x00" * (16 * len(_SWITCH))),
                          (".nv.info.ka", 0x70000000, 1, bad)])
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(data, "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_malformed_record"], 1)
        self.assertEqual(st["kept"], 0)

    def test_size_mismatch_drops(self):
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)],
                         tsize=16 * (len(_SWITCH) + 4)), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_size_mismatch"], 1)
        self.assertEqual(st["kept"], 0)

    def test_byte_mismatch_drops(self):
        # Right size, wrong content: another build cannot masquerade.
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        data = _mini_elf([(".text.ka", 1, 0, b"\xab" * (16 * len(_SWITCH))),
                          (".nv.info.ka", 0x70000000, 1,
                           _svals(0x34, _entry(_SITE, _TGTS)))])
        cub = self.write_cubin(data, "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_byte_mismatch"], 1)
        self.assertEqual(st["kept"], 0)

    def test_missing_words_drops(self):
        # Without the exact encoded words the kernel cannot be pinned.
        k = _kernel("ka", _SWITCH)
        del k["his"]
        pool = self.write_pool([k])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_no_words"], 1)
        self.assertEqual(st["kept"], 0)

    def test_byte_pin_selects_among_same_size_builds(self):
        # Only the byte-identical build counts, so the other is not a conflict.
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        good = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        impostor = _mini_elf(
            [(".text.ka", 1, 0, b"\xab" * (16 * len(_SWITCH))),
             (".nv.info.ka", 0x70000000, 1,
              _svals(0x34, _entry(_SITE, (0x40,))))])
        self.write_cubin(impostor, "b.cubin")
        st = self.build(pool, [good,
                               os.path.join(self.dir, "b.cubin")])
        self.assertEqual(st["kept"], 1)
        with open(rprog.brtargets_sidecar_path(pool), "rb") as f:
            self.assertEqual(pickle.load(f)["maps"][0], {_SITE: _TGTS})

    def test_size_gate_selects_the_compatible_build(self):
        # A wrong-size sibling is another build, not a conflicting record.
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        good = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        other = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(0x00, (0x10,))],
                         tsize=16 * (len(_SWITCH) + 4)), "b.cubin")
        st = self.build(pool, [good, other])
        self.assertEqual(st["kept"], 1)
        sc_path = rprog.brtargets_sidecar_path(pool)
        with open(sc_path, "rb") as f:
            self.assertEqual(pickle.load(f)["maps"][0], {_SITE: _TGTS})

    def test_multi_cubin_conflict_drops(self):
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        c1 = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        c2 = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, (0x40,))]),
            "b.cubin")
        st = self.build(pool, [c1, c2])
        self.assertEqual(st["drop_conflict"], 1)
        self.assertEqual(st["kept"], 0)

    def test_multi_cubin_identical_keeps(self):
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        c1 = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        c2 = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "b.cubin")
        st = self.build(pool, [c1, c2])
        self.assertEqual(st["kept"], 1)

    def test_multi_cubin_record_and_norecord_conflict_drops(self):
        # An absent record counts as the empty map, so the two builds conflict.
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        c1 = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        c2 = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), None), "b.cubin")
        st = self.build(pool, [c1, c2])
        self.assertEqual(st["drop_conflict"], 1)
        self.assertEqual(st["kept"], 0)

    def test_noinfo_byte_identical_sibling_conflicts(self):
        # A sibling with no .nv.info section is still a candidate, so it
        # conflicts instead of staying invisible.
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        rec = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        noinfo = self.write_cubin(
            _mini_elf([(".text.ka", 1, 0, b"\x00" * (16 * len(_SWITCH)))]),
            "b.cubin")
        st = self.build(pool, [rec, noinfo])
        self.assertEqual(st["drop_conflict"], 1)
        self.assertEqual(st["kept"], 0)

    def test_duplicate_text_sections_poison(self):
        # Two .text sections of the same name make the identity ambiguous.
        data = _mini_elf(
            [(".text.ka", 1, 0, b"\x00" * (16 * len(_SWITCH))),
             (".nv.info.ka", 0x70000000, 1,
              _svals(0x34, _entry(_SITE, _TGTS))),
             (".text.ka", 1, 0, b"\xab" * (16 * len(_SWITCH)))])
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(data, "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["kept"], 0)
        self.assertEqual(st["drop_size_mismatch"], 1)

    def test_pin_none_in_sidecar_never_attaches(self):
        # A map with no pin must drop and warn. A silent drop is the defect.
        import contextlib
        import io
        pool_path = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        self.build(pool_path, [cub])
        sc_path = rprog.brtargets_sidecar_path(pool_path)
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        sc["pins"][0] = None
        with open(sc_path, "wb") as f:
            pickle.dump(sc, f)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("missing pin", buf.getvalue())

    def test_boundary_rejection(self):
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, (0x40, 0x48))]),
            "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_validate_target_off_boundary"], 1)
        self.assertEqual(st["kept"], 0)

    def test_record_for_kernel_without_sites(self):
        # The pool kernel has no indirect site, so it is not a brx kernel.
        pool = self.write_pool([_kernel("ka", _PLAIN)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_PLAIN), [(0x00, (0x10,))]), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["brx_kernels"], 0)
        self.assertEqual(st["kept"], 0)

    def test_unsupported_root_drops(self):
        texts = list(_SWITCH)
        texts[2] = "JMXU UR4 -0x30"
        pool = self.write_pool([_kernel("ka", texts)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(texts), [(_SITE, _TGTS)]), "a.cubin")
        st = self.build(pool, [cub])
        self.assertEqual(st["drop_validate_unsupported_root:JMXU"], 1)
        self.assertEqual(st["kept"], 0)


class TestLoadAttach(SidecarCase):
    def _built_pool(self):
        pool_path = self.write_pool([_kernel("ka", _SWITCH),
                                     _kernel("kb", _PLAIN)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        self.build(pool_path, [cub])
        return pool_path

    def test_autoload_attaches_and_resolves(self):
        pool_path = self._built_pool()
        pool = rprog.load_pool(pool_path)
        self.assertEqual(pool[0].get("branch_targets"), {_SITE: _TGTS})
        self.assertNotIn("branch_targets", pool[1])
        prog = rprog.from_pool(pool_path, index=0)
        self.assertIsNone(prog.brx_refusal)
        self.assertEqual(prog.brx_targets, {2: (4, 6)})
        lv = Liveness(prog)
        self.assertTrue(lv.brx_resolved)
        self.assertFalse(lv.unresolved)
        ka = KernelAnalysis(prog, mode="full")
        reasons = {r for res in ka.renames_all()
                   for r in res.get("reasons", ())}
        self.assertNotIn("cfg_unresolved", reasons)

    def test_missing_sidecar_passthrough(self):
        pool_path = self.write_pool([_kernel("ka", _SWITCH)])
        pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        prog = rprog.from_pool(pool_path, index=0)
        self.assertIsNone(prog.brx_targets)
        self.assertTrue(Liveness(prog).unresolved)
        ka = KernelAnalysis(prog, mode="full")
        results = ka.renames_all()
        self.assertTrue(results)
        for res in results:
            self.assertEqual(res["reasons"], ["cfg_unresolved"])

    def test_stale_sidecar_name_mismatch_attaches_nothing(self):
        pool_path = self._built_pool()
        # The pool is rebuilt with a different kernel set of the same length.
        with open(pool_path, "wb") as f:
            pickle.dump([_kernel("OTHER", _SWITCH),
                         _kernel("kb", _PLAIN)], f)
        pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertNotIn("branch_targets", pool[1])

    def test_stale_sidecar_count_mismatch_attaches_nothing(self):
        pool_path = self._built_pool()
        with open(pool_path, "wb") as f:
            pickle.dump([_kernel("ka", _SWITCH)], f)
        pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])

    def test_bad_version_attaches_nothing(self):
        pool_path = self._built_pool()
        sc_path = rprog.brtargets_sidecar_path(pool_path)
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        sc["version"] = 999
        with open(sc_path, "wb") as f:
            pickle.dump(sc, f)
        pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])

    def test_corrupt_sidecar_attaches_nothing(self):
        # The drop must warn, not be silent.
        import contextlib
        import io
        pool_path = self._built_pool()
        with open(rprog.brtargets_sidecar_path(pool_path), "wb") as f:
            f.write(b"\x80garbage not a pickle")
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            pool = rprog.load_pool(pool_path)      # must not raise
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("malformed", buf.getvalue())

    def test_truncated_and_nonpickle_sidecars_warn(self):
        import contextlib
        import io
        for blob in (b"", b"\x00" * 40,
                     pickle.dumps(["not", "a", "dict"])):
            pool_path = self._built_pool()
            with open(rprog.brtargets_sidecar_path(pool_path), "wb") as f:
                f.write(blob)
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                pool = rprog.load_pool(pool_path)
            self.assertNotIn("branch_targets", pool[0])
            self.assertIn("malformed", buf.getvalue(), repr(blob[:10]))

    def test_embedded_key_never_overridden(self):
        pool_path = self._built_pool()
        with open(pool_path, "rb") as f:
            raw = pickle.load(f)
        raw[0]["branch_targets"] = {_SITE: (0x40,)}
        with open(pool_path, "wb") as f:
            pickle.dump(raw, f)
        # The sidecar names still match, but the embedded key wins.
        pool = rprog.load_pool(pool_path)
        self.assertEqual(pool[0]["branch_targets"], {_SITE: (0x40,)})

    def test_rebuilt_pool_same_names_pin_mismatch(self):
        # Same names and count pass the name gate, so only the per-kernel
        # words pin can refuse the inherited map.
        import contextlib
        import io
        pool_path = self._built_pool()
        with open(pool_path, "rb") as f:
            raw = pickle.load(f)
        raw[0]["his"] = [1] * len(raw[0]["texts"])     # code changed
        with open(pool_path, "wb") as f:
            pickle.dump(raw, f)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("words-pin mismatch", buf.getvalue())

    def test_malformed_map_shape_never_attaches(self):
        # {off: int} would raise inside _resolve_branch_targets, so the
        # attach-side shape gate must drop it first.
        pool_path = self._built_pool()
        sc_path = rprog.brtargets_sidecar_path(pool_path)
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        sc["maps"][0] = {_SITE: 0x40}                  # not a tuple
        with open(sc_path, "wb") as f:
            pickle.dump(sc, f)
        pool = rprog.load_pool(pool_path)              # must not raise
        self.assertNotIn("branch_targets", pool[0])
        for bad in ({}, {"x": (0x40,)}, {_SITE: ()},
                    {_SITE: ("y",)}, {_SITE: (True,)}, [(_SITE, 0x40)]):
            self.assertFalse(rprog._sane_targets_map(bad), bad)
        self.assertTrue(rprog._sane_targets_map({_SITE: _TGTS}))

    def test_missing_pins_key_attaches_nothing(self):
        # A sidecar with no "pins" key must drop and warn.
        import contextlib
        import io
        pool_path = self._built_pool()
        sc_path = rprog.brtargets_sidecar_path(pool_path)
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        del sc["pins"]
        with open(sc_path, "wb") as f:
            pickle.dump(sc, f)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            pool = rprog.load_pool(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("stale", buf.getvalue())

    def test_sidecar_path_convention(self):
        self.assertEqual(rprog.brtargets_sidecar_path("/d/chunk_00003.pkl"),
                         "/d/chunk_00003.brtargets")
        self.assertEqual(rprog.brtargets_sidecar_path("/d/shard.pkl.gz"),
                         "/d/shard.brtargets")


class TestSelfInvalidation(SidecarCase):
    """A pool rebuilt under its sidecar invalidates it without --force.

    # A stale sidecar drops all BRX resolution, so the attach must warn.
    """

    def _built(self):
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        pool = self.write_pool([_kernel("ka", _SWITCH)])
        self.assertIsNotNone(self.build(pool, [cub]))
        self.assertIsNone(self.build(pool, [cub]))      # current -> skipped
        return pool, cub

    def test_build_rebuilds_on_name_change(self):
        pool, cub = self._built()
        self.write_pool([_kernel("kb", _SWITCH)])       # same path, new name
        cub2 = self.write_cubin(
            _cubin_bytes("kb", len(_SWITCH), [(_SITE, _TGTS)]), "b.cubin")
        st = self.build(pool, [cub, cub2])              # rebuilds w/o --force
        self.assertIsNotNone(st)
        self.assertEqual(st["kept"], 1)

    def test_build_rebuilds_on_code_change(self):
        pool, cub = self._built()
        k = _kernel("ka", _SWITCH)
        k["los"][0] = 0x1234                            # same name, new pin
        self.write_pool([k])
        self.assertIsNotNone(self.build(pool, [cub]))   # rebuilds w/o --force

    def test_attach_warns_and_drops_on_stale_sidecar(self):
        import contextlib
        import io
        pool, _cub = self._built()
        self.write_pool([_kernel("kb", _SWITCH)])       # stale: names mismatch
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            loaded = rprog.load_pool(pool)
        self.assertIn("stale", buf.getvalue().lower())
        self.assertNotIn("branch_targets", loaded[0])   # fail-closed

    def _corrupt_sidecar(self, pool, mutate):
        scp = bsc.brtargets_sidecar_path(pool)
        with open(scp, "rb") as f:
            sc = pickle.load(f)
        mutate(sc)
        with open(scp, "wb") as f:
            pickle.dump(sc, f, protocol=5)

    def test_build_rebuilds_on_missing_pins_key(self):
        # With no pins list the zip is vacuous, so the currency check must
        # demand the full shape instead of reporting "current".
        pool, cub = self._built()
        self._corrupt_sidecar(pool, lambda sc: sc.pop("pins"))
        self.assertIsNotNone(self.build(pool, [cub]))   # rebuilds w/o --force

    def test_build_rebuilds_on_short_pins_list(self):
        # A short pins list truncates the zip and leaves the tail unchecked.
        pool, cub = self._built()
        self._corrupt_sidecar(pool, lambda sc: sc.__setitem__("pins", []))
        self.assertIsNotNone(self.build(pool, [cub]))   # rebuilds w/o --force

    def test_build_rebuilds_on_missing_mpins(self):
        # A blob with no map-payload pins attaches nothing, so it is never current.
        pool, cub = self._built()
        self._corrupt_sidecar(pool, lambda sc: sc.pop("mpins"))
        self.assertIsNotNone(self.build(pool, [cub]))   # rebuilds w/o --force

    def test_build_rebuilds_on_corrupt_mpin(self):
        # A shape-only currency check would wedge the pool until --force, so
        # the check must verify the payload digest itself.
        pool, cub = self._built()
        self._corrupt_sidecar(
            pool, lambda sc: sc["mpins"].__setitem__(0, b"x" * 16))
        self.assertIsNotNone(self.build(pool, [cub]))   # rebuilds w/o --force


class TestPayloadPin(SidecarCase):
    """program.map_pin binds the map payload, so a slid or swapped map drops.

    # Every target still lands on a valid 16-byte boundary, so
    # _resolve_branch_targets alone cannot catch an edited map.
    """

    def _built(self):
        pool_path = self.write_pool([_kernel("ka", _SWITCH),
                                     _kernel("kb", _PLAIN)])
        cub = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        self.build(pool_path, [cub])
        return pool_path

    def _mutate(self, pool_path, fn):
        sc_path = rprog.brtargets_sidecar_path(pool_path)
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        fn(sc)
        with open(sc_path, "wb") as f:
            pickle.dump(sc, f)

    def _load(self, pool_path):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            pool = rprog.load_pool(pool_path)
        return pool, buf.getvalue()

    def test_untouched_sidecar_attaches(self):
        # Positive control: the guard must not refuse honest data.
        pool_path = self._built()
        pool, err = self._load(pool_path)
        self.assertEqual(pool[0].get("branch_targets"), {_SITE: _TGTS})
        self.assertNotIn("MAP-PAYLOAD", err)

    def test_slid_map_drops_and_warns(self):
        # Every slid value still lands on a valid boundary, so only the
        # payload pin can catch this.
        pool_path = self._built()
        slid = {_SITE: tuple(t + 16 for t in _TGTS)}
        self._mutate(pool_path,
                     lambda sc: sc["maps"].__setitem__(0, slid))
        pool, err = self._load(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("MAP-PAYLOAD", err)

    def test_single_value_flip_drops_and_warns(self):
        pool_path = self._built()
        flipped = {_SITE: (_TGTS[0], _TGTS[1] + 16)}
        self._mutate(pool_path,
                     lambda sc: sc["maps"].__setitem__(0, flipped))
        pool, err = self._load(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("MAP-PAYLOAD", err)

    def test_swapped_maps_between_kernels_drop(self):
        # Swapping whole (map, mpin) records between two kernels must
        # refuse both.
        ka = _kernel("ka", _SWITCH)
        kb = _kernel("kb", _SWITCH)
        kb["los"] = [i + 1 for i in range(len(_SWITCH))]   # distinct code
        pool_path = self.write_pool([ka, kb])
        cub_a = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        cub_b = self.write_cubin(
            _mini_elf([(".text.kb", 1, 0, rprog.pool_text_bytes(kb)),
                       (".nv.info.kb", 0x70000000, 1,
                        _svals(0x34, _entry(_SITE, (0x40,))))]),
            "b.cubin")
        st = self.build(pool_path, [cub_a, cub_b])
        self.assertEqual(st["kept"], 2)

        def swap(sc):
            sc["maps"][0], sc["maps"][1] = sc["maps"][1], sc["maps"][0]
            sc["mpins"][0], sc["mpins"][1] = (sc["mpins"][1],
                                              sc["mpins"][0])
        self._mutate(pool_path, swap)
        pool, err = self._load(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertNotIn("branch_targets", pool[1])
        self.assertIn("MAP-PAYLOAD", err)

    def test_v2_blob_refuses_with_version_message(self):
        # A v2 sidecar is stale by construction, and the loader must name
        # the rebuild command.
        pool_path = self._built()

        def to_v2(sc):
            sc["version"] = 2
            del sc["mpins"]
        self._mutate(pool_path, to_v2)
        pool, err = self._load(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertIn("stale", err)
        self.assertIn("brtargets_sidecar.py build", err)

    def test_builder_writes_matching_payload_pins(self):
        pool_path = self._built()
        sc_path = rprog.brtargets_sidecar_path(pool_path)
        with open(sc_path, "rb") as f:
            sc = pickle.load(f)
        self.assertEqual(sc["version"], 3)
        self.assertEqual(len(sc["mpins"]), 2)
        self.assertIsNone(sc["mpins"][1])
        self.assertEqual(sc["mpins"][0],
                         rprog.map_pin(sc["pins"][0], sc["maps"][0],
                                       "ka"))

    def test_byte_identical_kernels_cannot_exchange_records(self):
        # The kernel name is in the payload digest, so even two kernels with
        # identical words cannot exchange records.
        ka = _kernel("ka", _SWITCH)
        kc = _kernel("kc", _SWITCH)          # same zero words as ka
        pool_path = self.write_pool([ka, kc])
        cub_a = self.write_cubin(
            _cubin_bytes("ka", len(_SWITCH), [(_SITE, _TGTS)]), "a.cubin")
        cub_c = self.write_cubin(
            _cubin_bytes("kc", len(_SWITCH), [(_SITE, (0x40,))]),
            "c.cubin")
        st = self.build(pool_path, [cub_a, cub_c])
        self.assertEqual(st["kept"], 2)

        def swap(sc):
            sc["maps"][0], sc["maps"][1] = sc["maps"][1], sc["maps"][0]
            sc["mpins"][0], sc["mpins"][1] = (sc["mpins"][1],
                                              sc["mpins"][0])
        self._mutate(pool_path, swap)
        pool, err = self._load(pool_path)
        self.assertNotIn("branch_targets", pool[0])
        self.assertNotIn("branch_targets", pool[1])
        self.assertIn("MAP-PAYLOAD", err)


if __name__ == "__main__":
    unittest.main()
