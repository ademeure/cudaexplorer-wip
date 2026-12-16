"""stage cubin refs (KernelScope run dry_run submit, cubins: 'ref') for the three artifacts; record sha + ref."""
import sys, json, os; sys.path.insert(0, '<scratch>/mcp')
from kbrun import call
out = {}
for art, fn, pj in (('tc5_mma_all', 'mma_hws_ss', 'tc5_mma_all.patches.json'), ('tc5x_misc2_3', 'mma_qws_ts', 'tc5x_misc2_3.patches.json'),
                    ('tc5_mm2', 'mm2_hws_ss_bkeep', 'tc5_mm2.patches.json')):
    P = json.load(open(pj))['all']
    d = call('studio', 'run', {'name': art, 'function': fn, 'patch_id': P['patch_id'], 'dry_run': 'submit', 'cubins': 'ref', 'gpu_type': 'B200'})
    ref = d['submit']['items'][0]['cubins'][0]
    cr = d['cubin_refs'][0]
    assert ref['sha256'] == P['sha'], (art, ref, P)
    out[art] = dict(ref=ref, bytes=cr['bytes'], patch=P, func=fn, staged=cr.get('staged'), store_id=cr.get('store_id'))
    print(art, json.dumps(out[art]))
json.dump(out, open('refs.json', 'w'), indent=1)
