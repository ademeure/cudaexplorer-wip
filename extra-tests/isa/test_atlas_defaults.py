"""Missing inline operands get checked defaults without changing written slots."""
import copy
import json
from pathlib import Path
import subprocess
import urllib.parse

import pytest

from isa_atlas_defaults import fill_defaults, _preferred


def _case(written=()):
    ops = [{"label": label, "kind": kind, "never": False, "cond": False}
           for label, kind in [("D", "R"), ("A", "R"), ("B", "I")]]
    doc = {"forms": [{"id": "f0", "operands": ops, "sample": "OP R4, R8, 0x3"}],
           "combos": [{"id": "c0", "examples": [{"sass": "OP R4, R8, 0x3"}]}]}
    result = {"context": "inline", "written": {"guard": "", "head": "OP", "operands": list(written)}, "info": [],
              "target": {"form_id": "f0", "form": "F", "combo": "c0", "head": "OP",
                         "slots": [{"slot": ops[i]["label"], "text": t} for i, t in enumerate(written)]}}
    return result, doc


def test_zero_bases_keep_address_and_modifier_syntax():
    assert _preferred("desc[UR8][R12.64+0x20]") == "desc[UR0][R0.64]"
    assert _preferred("-R10.H1.reuse") == "-R0.H1"
    assert _preferred("!P1") == "!PT"
    assert _preferred("URZ") == "URZ"
    assert _preferred("3.5") == "0"
    assert _preferred("+INF") == "0"


def test_only_missing_operands_are_filled_and_each_fallback_is_checked():
    r, doc = _case(["R6"])
    before = copy.deepcopy(r["written"])
    checked = []
    def assemble(line):
        checked.append(line)
        return {"ok": not line.endswith(", 0"), "vk": "F", "error": "This head needs a nonzero immediate."}
    fill_defaults(r, doc, assemble)
    assert r["written"] == before
    assert r["target"]["slots"] == [{"slot": "D", "text": "R6"}]
    assert r["target"]["defaults"] == [{"slot": "A", "text": "R0"}, {"slot": "B", "text": "0x3"}]
    assert "OP R6, R0, 0x3" in checked
    assert all(line.startswith("OP R6,") for line in checked)


def test_a_refusal_or_an_outage_never_supplies_unchecked_defaults():
    r, doc = _case()
    fill_defaults(r, doc, lambda line: {"ok": False, "error": "Oracle unavailable."})
    assert "defaults" not in r["target"]
    assert r["target"]["defaults_error"] == "Oracle unavailable."
    assert r["target"]["defaults_error_kind"] == "unchecked"


@pytest.mark.parametrize('verdict,kind', [
    ({'ok': False, 'kind': 'unchecked', 'error': 'Oracle unavailable.'}, 'unchecked'),
    ({'ok': False, 'kind': 'refused', 'error': 'Refused.'}, 'refused'),
    ({'ok': False, 'kind': 'fails', 'error': 'Does not assemble.'}, 'fails'),
    ({'ok': True, 'vk': 'OTHER'}, 'unfinished'),
])
def test_default_failures_keep_their_verdict(verdict, kind):
    r, doc = _case()
    fill_defaults(r, doc, lambda line: dict(verdict))
    assert r['target']['defaults_error_kind'] == kind


def test_complete_lines_and_listing_rows_do_not_ask_for_defaults():
    def unexpected(line):
        raise AssertionError(line)
    r, doc = _case(["R6", "R9", "0x2"])
    fill_defaults(r, doc, unexpected)
    r, doc = _case()
    r["context"] = "listing"
    fill_defaults(r, doc, unexpected)


def test_an_operand_free_hypothesis_still_needs_to_assemble():
    r, doc = _case()
    doc['forms'][0]['operands'] = []
    doc['forms'][0]['sample'] = 'OP'
    doc['combos'][0]['examples'] = []
    fill_defaults(r, doc, lambda line: {'ok': False, 'error': 'This head needs an address.'})
    assert r['target']['defaults_error'] == 'This head needs an address.'


def test_an_operand_free_line_checks_its_inline_guard_without_rewriting_it():
    r, doc = _case()
    r['written']['guard'] = '@VP0'
    doc['forms'][0]['operands'] = []
    doc['forms'][0]['sample'] = 'OP'
    doc['combos'][0]['examples'] = []
    checked = []
    def assemble(line):
        checked.append(line)
        return {'ok': line == '@P1 OP', 'vk': 'F', 'error': 'Unknown guard.'}
    fill_defaults(r, doc, assemble)
    assert checked == ['@P1 OP']
    assert r['written']['guard'] == '@VP0'
    assert 'defaults_error' not in r['target']


def test_a_conditional_predicate_present_in_the_head_is_filled():
    r, doc = _case(['R6', 'R7'])
    doc['forms'][0]['operands'][2].update(kind='P', cond=True)
    doc['forms'][0]['sample'] = 'OP R4, R8, P1'
    doc['combos'][0]['examples'] = []
    fill_defaults(r, doc, lambda line: {'ok': line.endswith(', PT'), 'vk': 'F'})
    assert r['target']['defaults'] == [{'slot': 'B', 'text': 'PT'}]


def test_defaults_must_assemble_as_the_selected_form():
    r, doc = _case()
    fill_defaults(r, doc, lambda line: {'ok': True, 'vk': 'OTHER'})
    assert 'defaults' not in r['target']
    assert 'OTHER' in r['target']['defaults_error']


def test_an_observed_head_without_examples_can_use_a_nearby_checked_literal():
    r, doc = _case(['R6'])
    r['target']['seen'] = True
    doc['combos'][0].update(vals=[], examples=[])
    doc['forms'][0]['sample'] = 'OP R4, RZ, 0'
    doc['combos'].append({'id': 'c1', 'vals': ['OTHER'], 'forms': {'f0': 5},
                          'examples': [{'sass': 'OP.OTHER R4, RZ, 2'}]})
    fill_defaults(r, doc, lambda line: {'ok': line == 'OP R6, RZ, 2', 'vk': 'F'})
    assert r['target']['defaults'] == [{'slot': 'A', 'text': 'RZ'}, {'slot': 'B', 'text': '2'}]


@pytest.fixture(scope='module')
def real_atlas():
    # the viewer's test harness and a built assembler: without them the composed lines cannot be checked
    repo_app = pytest.importorskip("_viewer_app", reason="the viewer test helper is not here").repo_app
    holders = {}
    def get(arch):
        if arch not in holders:
            holders[arch] = repo_app('defaults-review-regressions-' + arch, arch)
        return holders[arch]()
    yield get
    for holder in holders.values():
        holder.teardown()


@pytest.mark.parametrize('arch,text', [
    ('sm_90a', 'STS'), ('sm_90a', 'LDG'), ('sm_90a', 'IMAD.X R6, R7, R8, R9'),
    ('sm_90a', 'IADD3.X R6, R7, R8, R9'), ('sm_75', 'IMAD.IADD.U32'),
    ('sm_75', 'IMAD.SHL'), ('sm_75', 'IMAD.U32.IADD R6'), ('sm_89', 'F2FP.F16.E4M3.UNPACK_B')])
def test_default_line_uses_its_selected_form_and_keeps_written_sources(real_atlas, arch, text):
    from viewer.server import atlas as AT, decode as D
    app = real_atlas(arch)
    query = urllib.parse.urlencode({'arch': arch, 'text': text, 'context': 'inline'})
    resolved = AT.api_atlas_resolve(app, query)
    target = resolved['target']
    assert target.get('defaults') and not target.get('defaults_error'), resolved
    doc = AT.api_atlas(app, 'arch=' + arch + '&op=' + target['op'])
    script = Path(__file__).resolve().parents[2] / 'sass-isa' / 'tools' / 'atlas_defaults_sweep.mjs'
    process = subprocess.run(['node', str(script)], input=json.dumps({'doc': doc, 'results': [resolved]}) + '\n',
                             text=True, capture_output=True, check=True)
    composed = json.loads(process.stdout)
    assert not composed['unfinished'], composed
    line = composed['line']
    assembled = D.api_assemble(app, json.dumps({'arch': arch, 'sass': line}).encode())
    assert assembled.get('ok') and assembled['vk'] == target['form'], (line, assembled)
    if text == 'STS':
        assert line == 'STS [R0], R0'
    elif text == 'LDG':
        assert 'desc[UR0][R0.64]' in line
    elif '.X ' in text:
        assert all(t in line for t in ['R6', 'R7', 'R8', 'R9', 'PT']), line
    elif 'R6' in text:
        assert line.split(' ', 1)[1].startswith('R6'), line
