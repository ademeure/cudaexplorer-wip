"""Billed-GPU audit: for every saved batch result under tc5/x_p*/ and tc5/x_* compute modal_wait_s (what the ledger summed),
the timeline split (submit_to_placed_s = waiting for a machine, not billed; placed_to_finished_s = machine running our items),
and sum(container_total_s) over items."""
import json, glob, os, sys, collections
rows = []
seen = set()
for f in glob.glob('tc5/x_*/**/*.json', recursive=True):
    if os.path.getsize(f) < 2000: continue
    try: d = json.load(open(f))
    except Exception: continue
    for y in (d if isinstance(d, list) else [d]):
        if not (isinstance(y, dict) and y.get('modal_wait_s') and y.get('results')): continue
        sid = y.get('submission_id') or y.get('_submission_id')
        if sid in seen: continue
        seen.add(sid)
        tl = (y.get('batch') or {}).get('timeline') or {}
        hist = {h['state']: h['t_s'] for h in (y.get('batch') or {}).get('history') or []}
        ct = sum(((r.get('timings') or {}).get('container_total_s') or 0) for r in y['results'])
        nerr = sum(1 for r in y['results'] if r.get('error'))
        rows.append(dict(f=f.split('/')[1], sid=sid, n=len(y['results']), nerr=nerr, modal=y['modal_wait_s'], worker=y.get('worker_s'),
                         placed=tl.get('placed'), wait=tl.get('submit_to_placed_s'), run=tl.get('placed_to_finished_s'),
                         on_modal=hist.get('on_modal'), running=hist.get('running'), collecting=hist.get('collecting'), cont=round(ct, 1)))
rows.sort(key=lambda r: r['f'])
if '--p' in sys.argv: rows = [r for r in rows if r['f'].startswith('x_p')]
for r in rows: print(r)
P = [r for r in rows if r['f'].startswith('x_p')]
print('E0591 batches', len(P), 'sum modal_wait_s %.0f' % sum(r['modal'] for r in P),
      'sum placed_to_finished_s (placed only) %.0f over %d' % (sum(r['run'] or 0 for r in P if r['placed']), sum(1 for r in P if r['placed'])),
      'sum container_total_s %.0f' % sum(r['cont'] for r in P))
