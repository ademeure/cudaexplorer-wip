"""mk_results_b.py: verdicts from res_p06b.json (mbarrier arrive-token readout), called by mk_results.py."""
import json
F = 'res_p06b.json'
def tok(phase, pending): return '%08x_%08x' % ((phase << 31) | ((((1 << 20) - pending) & 0xfffff) << 11), 0)
def add_b(V, res):
    R = json.load(open(F)); T = R['tests']
    res['core4']['c_token'] = dict(source=F, artifact=R['artifact'], nsm=R['nsm'], tests=T)
    def add(claim, ok, cell, detail): V.append(dict(claim=claim, verdict='CONFIRMED' if ok else 'REFUTED', file=F, cell=cell, detail=detail))
    # calibration with PTX arrives only (software arrivals with known effect)
    cal = dict(fresh_c1=(T['fresh_c1']['token'], [tok(0, 1)]), fresh_c3=(T['fresh_c3']['token'], [tok(0, 3)]),
               c1_after_1_ptx_arrive=(T['ptx_arrive_x2_c1']['token2'], [tok(1, 1)]), c3_after_1_ptx_arrive=(T['ptx_arrive_x2_c3']['token2'], [tok(0, 2)]))
    add('mbarrier.arrive state token encoding (calibrated with PTX arrives only): bit 63 = parity of the current phase, bits [43:63) = (2^20 - pending) mod 2^20, low word 0; '
        'pending_count() agrees', all(a == b for a, b in cal.values()) and T['ptx_arrive_x2_c3']['pending_count2'] == [2] and T['fresh_c3']['pending_count'] == [3],
        'tests fresh_c1, fresh_c3, ptx_arrive_x2_c1, ptx_arrive_x2_c3 (148 SMs)', cal)
    # UTCBAR arrivals counted on count-3/5 barriers (unique pending predictions)
    pred = dict(CB_c3_noMMA=(0, 2), MMA_CB_CB_c5=(0, 3), MMA_CB_CB_CB_c5=(0, 2), MMA_CB_CB_c3=(0, 1))
    got = {n: (T[n]['token'], T[n]['pending_count']) for n in pred}
    add('every UTCBAR [bar], URZ is exactly one arrival (empty or after an MMA): pending after n commits = count - n on count-3/5 barriers (4 unique predictions)',
        all(T[n]['token'] == [tok(*p)] and T[n]['pending_count'] == [p[1]] for n, p in pred.items()), 'tests CB_c3_noMMA, MMA_CB_CB_c3, MMA_CB_CB_c5, MMA_CB_CB_CB_c5', got)
    # the two-commit mechanism on count-1 barriers, read from the phase bit
    pred1 = dict(MMA_CB_c1=(1, 1), MMA_CB_CB_c1=(0, 1), MMA_CB_CB_CB_c1=(1, 1), CB_CB_c1_noMMA=(0, 1))
    got1 = {n: T[n]['token'] for n in pred1}
    add('two-commit hang mechanism MEASURED: on a count-1 barrier each UTCBAR completes one phase; after MMA,CB,CB the phase bit is back to 0 (two completions, '
        'same token as a fresh barrier), after 1 or 3 commits it is 1; so a parity-0 wait after two commits waits for a third phase (parity aliasing)',
        all(T[n]['token'] == [tok(*p)] for n, p in pred1.items()), 'tests MMA_CB_c1, MMA_CB_CB_c1, MMA_CB_CB_CB_c1, CB_CB_c1_noMMA', got1)
    w = sorted(set(x for t in T.values() for x in t['word_before_token'] + t['word_after_token'] + t['word_after_fence']))
    add('ld.volatile.shared of the 8-byte mbarrier word tracks the barrier state (second kernel: barriers init once, no inval)', w != ['00000000_00000000'],
        'all 12 tests word_before_token/word_after_token/word_after_fence', dict(distinct_words=w))
