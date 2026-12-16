"""Literal output preserves IEEE zero signs, precision and scalar spellings."""
import math

import pytest


@pytest.mark.parametrize('value,expected', [
    pytest.param(0.0, '0x0.0p+0f', id='positive_zero_emits_positive_hex'),
    pytest.param(-0.0, '-0x0.0p+0f', id='negative_zero_emits_negative_hex'),
    pytest.param(1.5, '0x1.8000000000000p+0f', id='ordinary_float_still_roundtrips_through_f32'),
    pytest.param(1.0 + 2**-30, '0x1.0000000400000p+0', id='double_precision_value_drops_f_suffix'),
    pytest.param(math.inf, '__int_as_float(0x7f800000)', id='infinity_preserves_sign-positive'),
    pytest.param(-math.inf, '__int_as_float(0xff800000)', id='infinity_preserves_sign-negative'),
    pytest.param(float('nan'), '__int_as_float(0x7fffffff)', id='nan_emits_a_quiet_nan_bit_cast'),
    pytest.param(True, '1', id='bool_integer_string_pass_through-true'),
    pytest.param(False, '0', id='bool_integer_string_pass_through-false'),
    pytest.param(42, '42', id='bool_integer_string_pass_through-int'),
    pytest.param(2**40, '1099511627776LL', id='bool_integer_string_pass_through-wide'),
    pytest.param('KERNEL_TILE', 'KERNEL_TILE', id='bool_integer_string_pass_through-string'),
])
def test_define_literal(value, expected):
    from kernelbox._compile_helpers import _format_define_value
    assert _format_define_value(value) == expected
