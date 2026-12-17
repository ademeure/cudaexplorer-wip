"""sass_assemble.control_word refuses an unencodable field; it never masks it."""

# A truncated word means something weaker than what was asked for: stall 16 packs
# as 0, and a wait bit above 5 drops the wait. Scope here is representability only.
import unittest

import sass_assemble

# (name, shift, width) straight from tools/ctrl_layout.py CTRL_FIELDS
_FIELDS = (("stall", 105, 4), ("yield", 109, 1), ("wr_barrier", 110, 3),
           ("rd_barrier", 113, 3), ("wait_mask", 116, 6))
_ZERO = {n: 0 for n, _, _ in _FIELDS}


def _load():
    return sass_assemble.control_word


class RefusesUnencodable(unittest.TestCase):
    def test_each_field_refuses_one_past_its_width(self):
        cw = _load()
        for name, _shift, width in _FIELDS:
            over = 1 << width          # smallest value that does not fit
            with self.subTest(field=name, value=over):
                with self.assertRaises(ValueError) as cm:
                    cw({**_ZERO, name: over})
                self.assertIn(name, str(cm.exception))

    def test_stall_16_is_refused_not_silently_zeroed(self):
        # 16 & 0xF == 0 turned a requested hazard pad into no pad. A refusal must
        # not be confused with 0.
        cw = _load()
        with self.assertRaises(ValueError):
            cw({**_ZERO, "stall": 16})

    def test_wait_mask_above_field_is_refused_not_dropped(self):
        # 1 << 6 == 64 does not fit the 6-bit wait mask; masking would drop the
        # wait entirely and leave a silent race.
        cw = _load()
        with self.assertRaises(ValueError):
            cw({**_ZERO, "wait_mask": 1 << 6})

    def test_negative_is_refused(self):
        cw = _load()
        for name, _shift, _width in _FIELDS:
            with self.subTest(field=name):
                with self.assertRaises(ValueError):
                    cw({**_ZERO, name: -1})


class RefusesNonIntFields(unittest.TestCase):
    """The packer shares validate_control's check: a bool or a float is not a field
    value (True used to pack as 1); a None field takes its default."""

    def test_a_bool_or_float_field_is_refused(self):
        cw = _load()
        for value in (True, 1.0, "1"):
            with self.subTest(value=value):
                with self.assertRaises(sass_assemble.ControlWordError) as cm:
                    cw({**_ZERO, "stall": value})
                self.assertIn("is not an int", str(cm.exception))

    def test_a_none_field_takes_its_default(self):
        cw = _load()
        self.assertEqual(cw({**_ZERO, "wr_barrier": None}), 7 << 110)


class RefusesYieldWithIllegalStall(unittest.TestCase):
    """yield=1 with stall=0 or stall>=12 is an illegal encoding on every arch."""

    def test_yield_with_stall_ge_12_is_refused(self):
        cw = _load()
        for st in (12, 13, 14, 15):
            with self.subTest(stall=st):
                with self.assertRaises(ValueError) as cm:
                    cw({**_ZERO, "stall": st, "yield": 1})
                self.assertIn("yield=1", str(cm.exception))
                self.assertIn(f"stall={st}", str(cm.exception))

    def test_yield_with_stall_0_is_refused(self):
        cw = _load()
        with self.assertRaises(ValueError):
            cw({**_ZERO, "stall": 0, "yield": 1})

    def test_yield_with_stall_1_to_11_still_packs(self):
        cw = _load()
        for st in range(1, 12):
            with self.subTest(stall=st):
                self.assertEqual(cw({**_ZERO, "stall": st, "yield": 1}),
                                 (st << 105) | (1 << 109))

    def test_stall_ge_12_without_yield_still_packs(self):
        cw = _load()
        for st in (12, 13, 14, 15):
            self.assertEqual(cw({**_ZERO, "stall": st}), st << 105)


class AcceptsEverythingEncodable(unittest.TestCase):
    """The tightening must not cost us any legal encoding."""

    # yield=1 needs a stall in 1..11 to be encodable at all, so the yield
    # sweep runs on a stall=1 base; every other field sweeps on the zero base.
    @staticmethod
    def _base(name):
        return {**_ZERO, "stall": 1} if name == "yield" else dict(_ZERO)

    def test_every_in_range_value_still_packs(self):
        cw = _load()
        for name, shift, width in _FIELDS:
            base = self._base(name)
            base_w = cw(base)
            for v in range(1 << width):
                with self.subTest(field=name, value=v):
                    self.assertEqual(cw({**base, name: v}), base_w | (v << shift))

    def test_matches_the_old_masking_packer_on_all_legal_input(self):
        # Equivalence witness: for every value the old code encoded faithfully, the
        # new code returns the identical word.
        cw = _load()
        for name, shift, width in _FIELDS:
            base = self._base(name)
            base_w = cw(base)
            mask = (1 << width) - 1
            for v in range(1 << width):
                self.assertEqual(cw({**base, name: v}),
                                 base_w | ((v & mask) << shift))

    def test_defaults_match_DEFAULT_CONTROL(self):
        # _DEFAULT_CONTROL = stall 1, yield 0, barriers 7/7, wait 0.
        cw = _load()
        self.assertEqual(cw({}), (1 << 105) | (7 << 110) | (7 << 113))

    def test_stall_zero_is_accepted_here(self):
        # Legality-for-an-opcode belongs to check_sched_invariants, which has
        # the text; representability is all we may judge.
        cw = _load()
        self.assertEqual(cw({**_ZERO, "stall": 0}), 0)
