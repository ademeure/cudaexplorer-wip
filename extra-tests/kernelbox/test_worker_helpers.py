import base64
import importlib
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture(params=['shared'])
def planner(request):
    if request.param == 'shared':
        m = importlib.import_module('kernelbox._worker_helpers')
        return SimpleNamespace(Ptr=m._Ptr, TMA=m._TMADescBuilder,
                               Handle=m._KernelHandle, param=m._ser_param,
                               step=m._ser_step, read=m._read_ptr)


def _handle(planner, index=0, **desc):
    return planner.Handle({'index': index, **desc}, [], [], None)


@pytest.mark.parametrize('value,metadata,operation,expected', [
    pytest.param(1024, {'kind': 'input', 'index': 0}, lambda p: p,
                 (1024, 'input', 0, 0), id='ptr_is_int_subclass'),
    pytest.param(1024, {'kind': 'input', 'index': 3}, lambda p: p + 64,
                 (1088, 'input', 3, 64), id='ptr_preserves_metadata_on_add'),
    pytest.param(1024, {'kind': 'output', 'index': 1, 'offset': 32}, lambda p: p - 16,
                 (1008, 'output', 1, 16), id='ptr_preserves_metadata_on_sub'),
    pytest.param(100, {'kind': 'input', 'index': 0}, lambda p: 50 + p,
                 (150, 'input', 0, 50), id='ptr_radd_is_symmetric'),
    pytest.param(0, {'kind': 'output', 'index': 0}, lambda p: p + 64 + 32 - 16,
                 (80, 'output', 0, 80), id='ptr_offset_accumulates_across_arithmetic'),
    pytest.param(0x1000, {'kind': 'input', 'index': 0}, lambda p: p + 0x40,
                 (0x1040, 'input', 0, 0x40), id='worker_ptr_plus_int_is_new_ptr_with_accumulated_offset'),
    pytest.param(0x1000, {'kind': 'input'}, lambda p: 64 + p,
                 (0x1040, 'input', None, 64), id='worker_ptr_radd_symmetric'),
    pytest.param(0x2000, {'kind': 'output', 'index': 1, 'offset': 10}, lambda p: p + 20 + 5,
                 (0x2019, 'output', 1, 35), id='worker_ptr_accumulates_offsets_through_chain'),
    pytest.param(0x1000, {'kind': 'input'}, lambda p: p - 0x40,
                 (0x0FC0, 'input', None, -64), id='worker_ptr_subtract_int_decrements_offset'),
    pytest.param(0xDEADBEEF, {'kind': 'scratch'}, lambda p: p,
                 (0xDEADBEEF, 'scratch', None, 0), id='worker_ptr_int_cast_reveals_raw_value'),
])
def test_pointer_artifact(planner, value, metadata, operation, expected):
    p = planner.Ptr(value, **metadata)
    q = operation(p)
    assert isinstance(q, planner.Ptr) and isinstance(q, int)
    assert (int(q), q.kind, q.index, q.offset) == expected


def test_ptr_add_non_int_falls_back_to_int_add(planner):
    result = planner.Ptr(100, kind='input', index=0) + 1.5
    assert type(result) is float and result == 101.5


def test_worker_ptr_subtract_another_ptr_returns_ptr_with_offset(planner):
    p = planner.Ptr(0x2000, kind='input', index=0)
    q = p - planner.Ptr(0x1000, kind='input', index=0)
    assert isinstance(q, planner.Ptr)
    assert (int(q), q.kind, q.index) == (0x1000, 'input', 0)


@pytest.mark.parametrize('shape,box,options,expected', [
    pytest.param([128, 64], [16, 16], {}, {'shape': (128, 64), 'box_shape': (16, 16)},
                 id='tma_desc_builder_converts_shape_to_tuple'),
    pytest.param((64,), (64,), {}, {'strides': None, 'elem_strides': None},
                 id='tma_desc_builder_strides_none_stays_none'),
    pytest.param((64, 32), (32, 32), {'strides': [128, 4], 'elem_strides': [1, 1]},
                 {'strides': (128, 4), 'elem_strides': (1, 1)}, id='tma_desc_builder_strides_coerced_to_tuple'),
    pytest.param((1,), (1,), {}, {'swizzle': 0, 'l2_promo': 0, 'oob_fill': 0, 'interleave': 0},
                 id='tma_desc_builder_defaults_for_tma_kwargs'),
])
def test_descriptor_fields(planner, shape, box, options, expected):
    d = planner.TMA(kind='input', index=0, dtype='float32',
                    shape=shape, box_shape=box, **options)
    assert {k: getattr(d, k) for k in expected} == expected


@pytest.mark.parametrize('value,metadata,expected', [
    pytest.param(0x1234, {'ptr': 'input', 'index': 2, 'offset': 16},
                 ('input', 2, 16), id='read_ptr_rebuilds_ptr_from_dict'),
    pytest.param(0x100, {'ptr': 'output'}, ('output', None, 0),
                 id='read_ptr_defaults_offset_to_zero'),
])
def test_read_pointer(planner, value, metadata, expected):
    p = planner.read({'value': value, **metadata})
    assert isinstance(p, planner.Ptr) and int(p) == value
    assert (p.kind, p.index, p.offset) == expected


@pytest.mark.parametrize('desc,expected', [
    pytest.param({'index': 7, 'func_name': 'my_kernel', 'kind': 'cuda',
                  'default_grid': (1, 1, 1), 'default_block': (32, 1, 1), 'default_smem': 0},
                 {'_index': 7, 'func_name': 'my_kernel', 'kind': 'cuda', 'default_grid': (1, 1, 1)},
                 id='kernel_handle_pulls_index_from_desc'),
    pytest.param({'index': 3, 'func_name': 'foo', 'kind': 'triton',
                  'default_grid': (1, 1, 1), 'default_block': (128, 1, 1), 'default_smem': 0},
                 {'_index': 3, 'func_name': 'foo', 'kind': 'triton', 'default_grid': (1, 1, 1),
                  'default_block': (128, 1, 1), 'default_smem': 0}, id='kernel_handle_absorbs_descriptor_fields'),
])
def test_handle_fields(planner, desc, expected):
    h = planner.Handle(desc, [], [], None)
    assert {k: getattr(h, k) for k in expected} == expected


def test_kernel_handle_in_ptr_out_ptr_indexing(planner):
    inputs = [planner.Ptr(0x1000, kind='input', index=0), planner.Ptr(0x2000, kind='input', index=1)]
    outputs = [planner.Ptr(0x3000, kind='output', index=0)]
    h = planner.Handle({'index': 0}, inputs, outputs, None)
    assert [int(h.in_ptr(0)), int(h.in_ptr(1)), int(h.out_ptr(0))] == [0x1000, 0x2000, 0x3000]
    assert int(h.in_ptr()) == 0x1000 and int(h.out_ptr()) == 0x3000


@pytest.mark.parametrize('dtype,expected', [
    pytest.param(None, 'float32', id='kernel_handle_tma_desc_default_dtype_is_float32'),
    pytest.param('bfloat16', 'bfloat16', id='kernel_handle_tma_desc_preserves_explicit_str_dtype'),
])
def test_handle_descriptor_dtype(planner, dtype, expected):
    d = _handle(planner).tma_desc(index=0, shape=(16,), box_shape=(16,), dtype=dtype)
    assert d.dtype == expected


def test_kernel_handle_tma_desc_strips_torch_prefix(planner):
    class FakeTorchDtype:
        def __repr__(self):
            return 'torch.float32'
        def __str__(self):
            return 'torch.float32'
    d = _handle(planner).tma_desc(index=0, shape=(16,), box_shape=(16,), dtype=FakeTorchDtype())
    assert d.dtype == 'float32'


def test_kernel_handle_scratch_ptr_property(planner):
    scratch = planner.Ptr(0x4000, kind='scratch')
    assert planner.Handle({'index': 0}, [], [], scratch).scratch_ptr is scratch


@pytest.mark.parametrize('make,expected', [
    pytest.param(lambda p: p.Ptr(0x1000, kind='input', index=1, offset=64),
                 {'ptr': 'input', 'idx': 1, 'offset': 64, 'value': 0x1000}, id='ser_param_ptr'),
    pytest.param(lambda p: np.uint32(42), {'scalar': 'uint32', 'value': 42}, id='ser_param_numpy_scalar'),
    pytest.param(lambda p: True, {'scalar': 'bool', 'value': True}, id='ser_param_bool_scalar'),
    pytest.param(lambda p: ('<I', 0x12345678), {'pack': '<I', 'value': 0x12345678}, id='ser_param_pack_tuple'),
    pytest.param(lambda p: ('<Q', 0x1234), {'pack': '<Q', 'value': 0x1234}, id='serialize_param_pack_tuple'),
    pytest.param(lambda p: np.int32(42), {'scalar': 'int32', 'value': 42}, id='serialize_param_numpy_scalar-int'),
    pytest.param(lambda p: np.float32(3.5), {'scalar': 'float32', 'value': 3.5}, id='serialize_param_numpy_scalar-float'),
    pytest.param(lambda p: p.Ptr(0x10A0, kind='output', index=2, offset=0xA0),
                 {'ptr': 'output', 'idx': 2, 'offset': 0xA0, 'value': 0x10A0},
                 id='serialize_param_ptr_roundtrip_preserves_kind_index_offset'),
])
def test_parameter_wire(planner, make, expected):
    assert planner.param(make(planner)) == expected


@pytest.mark.parametrize('raw', [
    pytest.param(b'\x00\x01\x02\xff', id='ser_param_bytes_base64_encoded'),
    pytest.param(b'\x01\x02\xff\x00', id='serialize_param_bytes_base64'),
])
def test_byte_parameter_wire(planner, raw):
    out = planner.param(raw)
    assert 'bytes' in out and base64.b64decode(out['bytes']) == raw


@pytest.mark.parametrize('value,message', [
    pytest.param(42, 'numpy', id='ser_param_plain_int_raises_actionable_error'),
    pytest.param(1.5, 'np.float32', id='ser_param_plain_float_raises_actionable_error'),
    pytest.param('oops', 'str=', id='ser_param_plain_str_raises_actionable_error'),
    pytest.param([1, 2, 3], None, id='ser_param_list_raises'),
])
def test_parameter_refusal(planner, value, message):
    with pytest.raises(TypeError, match=message):
        planner.param(value)


@pytest.mark.parametrize('make,expected', [
    pytest.param(lambda p: _handle(p, 3), {'kernel': 3, 'sync': False}, id='ser_step_bare_handle_auto_wraps'),
    pytest.param(lambda p: _handle(p, 5, func_name='my_kernel', kind='triton',
                                  default_grid=(1, 1, 1), default_block=(128, 1, 1), default_smem=0),
                 {'kernel': 5, 'sync': False}, id='serialize_step_from_bare_kernel_handle'),
    pytest.param(lambda p: {'kernel': 5}, {'kernel': 5}, id='ser_step_dict_with_kernel_int_index'),
    pytest.param(lambda p: {'kernel': 0}, {'sync': False}, id='ser_step_default_sync_is_false'),
    pytest.param(lambda p: {'kernel': 0, 'sync': True}, {'sync': True}, id='ser_step_explicit_sync_true_preserved'),
    pytest.param(lambda p: {'kernel': _handle(p), 'grid': (8, 1, 1), 'block': (32, 1, 1),
                           'smem': 1024, 'n': 64, 'clear_outputs': True},
                 {'grid': (8, 1, 1), 'block': (32, 1, 1), 'smem': 1024, 'n': 64, 'clear_outputs': True},
                 id='ser_step_passes_through_optional_keys'),
    pytest.param(lambda p: {'kernel': _handle(p, func_name='my_kernel', kind='triton'),
                           'grid': (4, 2, 1), 'block': (128, 1, 1), 'smem': 1024, 'sync': True, 'n': 8192},
                 {'grid': (4, 2, 1), 'block': (128, 1, 1), 'smem': 1024, 'sync': True, 'n': 8192},
                 id='serialize_step_preserves_grid_block_smem'),
    pytest.param(lambda p: {'kernel': _handle(p), 'params': [np.uint32(10), True, b'\x00']},
                 {'params': [{'scalar': 'uint32', 'value': 10}, {'scalar': 'bool', 'value': True}, {'bytes': 'AA=='}]},
                 id='ser_step_serializes_params_via_ser_param'),
    pytest.param(lambda p: {'kernel': _handle(p), 'extra_params': [np.float32(2.5)]},
                 {'extra_params': [{'scalar': 'float32', 'value': 2.5}]}, id='ser_step_extra_params_also_serialized'),
])
def test_step_wire(planner, make, expected):
    out = planner.step(make(planner))
    assert {k: out[k] for k in expected} == expected
    if 'sync' in expected:
        assert out['sync'] is expected['sync']
    if 'clear_outputs' in expected:
        assert out['clear_outputs'] is expected['clear_outputs']


@pytest.mark.parametrize('step,message', [
    pytest.param(['oops'], 'must be a dict or', id='ser_step_rejects_non_dict_non_handle'),
    pytest.param({'grid': (1, 1, 1)}, 'kernel', id='ser_step_rejects_missing_kernel_key'),
    pytest.param({'kernel': 'kernel0'}, 'kernel handle or int index', id='ser_step_rejects_non_handle_non_int_kernel'),
])
def test_step_refusal(planner, step, message):
    with pytest.raises(TypeError, match=message):
        planner.step(step)


def test_ser_step_none_valued_optional_keys_dropped(planner):
    out = planner.step({'kernel': 0, 'grid': None, 'smem': None})
    assert 'grid' not in out and 'smem' not in out


@pytest.fixture
def wh():
    return importlib.import_module("kernelbox._worker_helpers")


def test_ser_param_tma_desc_strips_torch_prefix(wh):
    """_TMADescBuilder built with dtype='torch.bfloat16' — _ser_param
    must emit the bare name 'bfloat16' (downstream _resolve_dtype
    doesn't know 'torch.bfloat16')."""
    d = wh._TMADescBuilder(
        kind="input", index=0, dtype="torch.bfloat16",
        shape=(16,), box_shape=(16,))
    out = wh._ser_param(d)
    assert out["tma_desc"]["dtype"] == "bfloat16"
    assert out["tma_desc"]["kind"] == "input"
    assert out["tma_desc"]["shape"] == [16]
