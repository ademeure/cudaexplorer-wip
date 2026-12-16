"""run_p06b.py <artifact> [--dry]: one item (mbs, grid 148) -> raw_p06b.json, res_p06b.json."""
import sys, json, base64
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, '.')
from kbrun import item, run_batch, fetch, u32s, get_patched_cubin, gpu_spent
from cfglib import cfg, idesc_dense
from kinds import KINDS
from gen_p06b import TESTS, COUNTS
art = sys.argv[1]; DRY = '--dry' in sys.argv
row = list(cfg(idesc_dense(128, 64, 1, 1, 1), expect=16.0, check_col=63)) + COUNTS + [0] * (16 - len(COUNTS))
assert len(row) == 32 and row[31] == 0 and row[16:16 + len(TESTS)] == COUNTS
P = json.load(open(art + '.patches.json'))['all']
cub, sha = get_patched_cubin(art, 'mbs', P['patch_id'], P['sha'])
it = item(cub, 'mbs', row, 1, [KINDS['bf16'][2], KINDS['bf16'][2], 0], grid=148, block=128, smem=98304 + 2048, res_words=256 * 148,
          dump_words=16, timeout=5.0)
it['salvage'] = {'outputs': [1], 'snapshots': 1, 'interval_s': 0.2}
print('cubin', len(base64.b64decode(cub)), sha, 'item json', len(json.dumps(it)))
if DRY: sys.exit(0)
raw = run_batch([it], label='p06b')
json.dump(raw, open('raw_p06b.json', 'w'))
if 'results' not in raw: print('NO RESULTS', json.dumps(raw)[:2000]); sys.exit(1)
r = raw['results'][0]
out = dict(artifact=art, cubin_sha=sha, patch=P, submission=raw.get('_submission_id'), modal_wait_s=raw.get('modal_wait_s'),
           ok=r.get('ok'), error=str(r.get('error'))[:400] if r.get('error') else None, tests={})
if r.get('outputs'):
    W = u32s(fetch(r['outputs'][1]))
    recs = [W[256 * b: 256 * b + 256] for b in range(148)]
    out['nsm'] = len(set(x[255] for x in recs)); out['tag_ok'] = all(x[254] == 0xb0b0 for x in recs)
    h = lambda lo, hi: '%08x_%08x' % (hi, lo)
    for t, (nm, mma, ncb) in enumerate(TESTS):
        b = 16 * t
        S = lambda f: sorted(set(f(x) for x in recs))
        out['tests'][nm] = dict(count=COUNTS[t], mma=mma, n_utcbar=ncb, tag_ok=S(lambda x: x[b + 15] == 0xb0 + t),
                                token=S(lambda x: h(x[b], x[b + 1])), pending_count=S(lambda x: x[b + 2]),
                                test_wait_p0=S(lambda x: x[b + 3]), test_wait_p1=S(lambda x: x[b + 4]),
                                word_before_token=S(lambda x: h(x[b + 5], x[b + 6])), word_after_token=S(lambda x: h(x[b + 7], x[b + 8])),
                                word_after_fence=S(lambda x: h(x[b + 9], x[b + 10])), token2=S(lambda x: h(x[b + 11], x[b + 12])),
                                pending_count2=S(lambda x: x[b + 13]))
json.dump(out, open('res_p06b.json', 'w'), indent=1)
print('GPU spent', gpu_spent())
print(json.dumps(out, indent=1)[:6000])
