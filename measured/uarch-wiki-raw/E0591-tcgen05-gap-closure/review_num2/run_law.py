import sys, json, pickle, time
sys.path.insert(0, '/tmp/review2_num2')
from load import load_tag
from score import *
from multiprocessing import Pool
def job(args):
    tag, name, c, D = args
    p = predict(c, P_(c))
    miss = np.argwhere(p != D)
    return tag, name, int((p == D).sum()), int(D.size), [(int(i), int(j), hex(int(D[i, j])), hex(int(p[i, j]))) for i, j in miss[:8]]
if __name__ == '__main__':
    jobs = []
    for tag in ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']:
        cs, out, meta = load_tag(tag, check_inputs=False)
        for c in cs:
            st = out[c['name']]
            if st[0] != 'ok' or c.get('int_case') or c['name'].startswith('major'): continue
            jobs.append((tag, c['name'], c, st[1]))
    t = time.time()
    with Pool(4) as pool: res = pool.map(job, jobs, chunksize=1)
    tot = sum(r[2] for r in res); cells = sum(r[3] for r in res)
    R = {f'{r[0]}:{r[1]}': dict(hits=r[2], cells=r[3], misses=r[4]) for r in res}
    R['TOTAL'] = dict(hits=tot, cells=cells, dumps=len(res))
    json.dump(R, open('/tmp/review2_num2/my_retro.json', 'w'), indent=1)
    for r in res:
        if r[2] != r[3]: print('MISS', r[0], r[1], r[2], r[3], r[4][:4])
    print('TOTAL', tot, cells, len(res), 'time', time.time() - t)
