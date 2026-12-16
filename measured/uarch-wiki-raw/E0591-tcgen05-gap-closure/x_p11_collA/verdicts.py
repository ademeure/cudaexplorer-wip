"""verdicts.py: evaluate every p11_collA claim against res1.json / res2.json (decoded from raw/batch1.json, raw/batch2.json);
each claim lists its cells (all reps) and the expected tags; writes verdicts.json. Tag = [v, u*w] (see cwlib)."""
import json, re
R = {}
for f in ('res1.json', 'res2.json', 'res3.json'):
    for x in json.load(open(f)): x['file'] = f; R[x['name']] = x

def cells(pat): return sorted(n for n in R if re.fullmatch(pat, n))
def tg(n, reg): return R[n]['regions'][reg]['tags']
def gap(n):
    t = R[n]['tim'][0][0]; return (t[1] - t[3]) & 0xffffffff
def reuse_issue(n):
    t = R[n]['tim'][0][0]; return (t[3] - t[0]) & 0xffffffff

V = []
def claim(cid, text, checks, verdict_if_all, verdict_else, note=''):
    """checks: list of (cell_regex, region, expected_tags, role). verdict_if_all when every matched cell has its expected tag."""
    ev, allok, n = [], True, 0
    for pat, reg, exp, role in checks:
        cs = cells(pat)
        if not cs: allok = False; ev.append(dict(cells=pat, role=role, missing=True)); continue
        got = {c: tg(c, reg) for c in cs}
        ok = all(g == exp for g in got.values()); allok &= ok; n += len(cs)
        ev.append(dict(role=role, region=reg, expected=exp, ok=ok, cells=cs, got=sorted(set(json.dumps(g) for g in got.values())),
                       file=sorted(set(R[c]['file'] for c in cs)),
                       gaps=sorted(set(gap(c) for c in cs)) if reg in ('D1', 'D2', 'D3') else None,
                       reuse_issue=sorted(set(reuse_issue(c) for c in cs)) if reg.startswith('w0_') else None))
    V.append(dict(id=cid, claim=text, verdict=verdict_if_all if allok else verdict_else, ncells=n, evidence=ev, note=note,
                  files=['res1.json', 'res2.json', 'raw/batch1.json', 'raw/batch2.json']))

A, A3, A2v = [[1, 1]], [[1, 3]], [[2, 1]]
# ---- CORE 3(1)
claim('C3.1-skip', 'Inside the reuse window, .A_REUSE(.A_KEEP) does not read shared memory: after the fill (A slot 1, v=1) the fill rows are '
      'rewritten in-window to v=2 (4x STS.U16 + FENCE.VIEW.ASYNC.S); A_REUSE whose own descriptor points at the rewritten rows returns v=1, '
      'while a plain MMA issued at the same point returns v=2 (rewrite visible to the async proxy) and MMA1 itself read v=1.',
      [(r'W1_N256_d0_rw_ark_same_r\d|W2b_N256_q[12]_d(0|64)_rw_ark_same_r\d', 'D2', A, 'test: A_REUSE same desc -> v1'),
       (r'W1_N256_d0_rw_ark_other_r\d|W2b_N256_q[12]_d(0|64)_rw_ark_other_r\d', 'D2', A, 'test: A_REUSE other desc (slot 3) -> filled A'),
       (r'W1_N256_d0_rw_plain_same_r\d|W2b_N256_q[12]_d(0|64)_rw_plain_same_r\d', 'D2', A2v, 'positive control: plain MMA sees rewrite'),
       (r'W1_N256_d0_rw_ark_same_r\d|W2b_N256_q[12]_d(0|64)_rw_ark_same_r\d', 'D1', A, 'MMA1 read before rewrite'),
       (r'W1_N256_d0_dummyrw_ark_other_r\d|W2b_N256_q[12]_d(0|64)_dummyrw_ark_other_r\d', 'D2', A, 'timing control: same path, scratch target, in window'),
       (r'WM_N256_m_rw_(same|other)_r\d', 'D2', A, 'minimal-path block (artifact _2, gap 157): A_REUSE same/other desc -> v1 slot 1'),
       (r'WM_N256_mp_rw_same_r\d', 'D2', A2v, 'minimal-path positive control: plain sees v2'),
       (r'WM_N256_m_dummy_other_r\d', 'D2', A, 'minimal-path timing control kept')],
      'CONFIRMED', 'REFUTED', 'N256 at q=0 (gap 176), q=1 (238), q=2 (306); N64 never had an in-window rewrite cell (window shorter than the rewrite path; '
      'W1_N64_*, W2b_N64_q4_*, WM_N64_* dummy controls dropped), so N64/N128 are NOT-EVALUATED.')
claim('C1-A-guardfalse-with-A-flags', 'A guard-false MMA drops the A collector even when it carries .A_REUSE.A_KEEP or .A_KEEP and is issued back-to-back '
      '(fill -> guarded MMA -> reuse, gap 4 cy): reuse reads its own descriptor (slot 3); back-to-back control without the guarded MMA keeps (gap 3); '
      'guard-true .A_REUSE.A_KEEP uses the collector (D3 = slot 1) and keeps it; guard-true .A_KEEP refills from slot 4.',
      [(r'WG_N(64|128|256)_gark_g0_r\d', 'D2', A3, 'guard-false .A_REUSE.A_KEEP'), (r'WG_N(64|128|256)_gak_g0_r\d', 'D2', A3, 'guard-false .A_KEEP'),
       (r'WM_N(64|128|256)_mn_other_r\d', 'D2', A, 'control: back-to-back fill/reuse keeps'),
       (r'WG_N(64|128|256)_gark_g1_r\d', 'D2', A, 'guard-true reuse keeps'), (r'WG_N(64|128)_gark_g1_r\d', 'D3', A, 'guard-true reuse used the collector'),
       (r'WG_N(64|128|256)_gak_g1_r\d', 'D2', [[1, 4]], 'guard-true A_KEEP refills'),
       (r'WG_N(64|128)_ga(r)?k_g0_r\d', 'D3', [], 'guard-false wrote nothing')],
      'CONFIRMED', 'REFUTED', 'timing excluded: the guarded MMA sits between two back-to-back MMAs (gap 4 vs 3 cy)')
claim('C3.1-drop-reads-rewritten', 'Outside the window (timing control dropped), A_REUSE with its descriptor at the rewritten fill rows returns v=2 '
      '(reads smem at issue time): the value test can fail.',
      [(r'W1_N256_d(32|64|96)_rw_ark_same_r\d|W1_N64_d\d+_rw_ark_same_r\d|W2b_N64_q4_d0_rw_ark_same_r\d', 'D2', A2v, 'negative: dropped -> v2'),
       (r'W1_N256_d(32|64|96)_dummyrw_ark_other_r\d|W1_N64_d\d+_dummyrw_ark_other_r\d|W2b_N64_q4_d0_dummyrw_ark_other_r\d', 'D2', A3, 'timing control dropped')],
      'CONFIRMED', 'REFUTED')
# ---- CORE 1 (A)
claim('C1-A-guardfalse-evicts', 'A guard-false (@!UP, UP0 runtime false) plain UTCHMMA or UTCHMMA.WS issued between an .A_KEEP fill and .A_REUSE.A_KEEP '
      'drops the A collector: the reuse reads its own descriptor (slot 3), at gaps inside the window where the no-mid control keeps; the guard-false '
      'MMA writes nothing (D3 sentinel / D1 unchanged).',
      [(r'W2_N256_gf_(plain|ws)_g0_other_r\d|W2b_N(64_q4|256_q[12])_d(0|64)_gf_(plain|ws)_g0_other_r\d', 'D2', A3, 'test: guard-false mid'),
       (r'W2_N256_gf_(plain|ws)_g0_other_r\d|W2b_N256_q[12]_d(0|64)_gf_(plain|ws)_g0_other_r\d', 'D1', A, 'guard-false wrote nothing (D3=D1 at N256)'),
       (r'W1_N256_d0_norw_ark_other_r\d|W2b_N(64_q4|256_q[12])_d(0|64)_norw_ark_other_r\d', 'D2', A, 'control: no mid MMA, gap 145/209 kept'),
       (r'W2b_N256_q[12]_d(0|64)_gf_plain_g0_dummyrw_other_r\d', 'D2', A3, 'matched-timing test (gap 239/307) with guard-false'),
       (r'W2b_N256_q[12]_d(0|64)_dummyrw_ark_other_r\d', 'D2', A, 'matched-timing control (gap 238/306) without guard-false'),
       (r'W2_N256_gf_(plain|ws)_g1_other_r\d|W2b_N256_q[12]_d(0|64)_gf_(plain|ws)_g1_other_r\d', 'D1', [[1, 4]], 'positive control: guard-true mid executed')],
      'CONFIRMED', 'REFUTED')
claim('C1-A-spec', 'Package wording: A_KEEP fill v1, @!UP plain MMA, smem rewrite to v2 (fence), A_REUSE (same descriptor) -> D shows v2 (collector dropped).',
      [(r'W2_N256_gf_(plain|ws)_g0_rw_same_r\d|W2b_N(64_q4|256_q[12])_d(0|64)_gf_plain_g0_rw_same_r\d', 'D2', A2v, 'test')],
      'CONFIRMED', 'REFUTED', 'N64 q4 cells are out of window by timing (dummy control dropped); the N256 cells carry the claim.')
# ---- CORE 1 (B)
B1, B3 = [[1, 1]], [[1, 3]]
claim('C1-B-guardfalse-invalidates', 'A guard-false MMA between a .ws B_KEEP fill (BUFFERb, b=0,1) and the B_REUSE invalidates buffer b, whichever '
      'buffer it names (same buffer, the other buffer, or a non-.ws MMA): the reuse reads its own descriptor (w3), not the fill (w1) nor the '
      'rewritten fill rows (w2). Controls: no mid MMA keeps; an ACTIVE .ws discard of the other buffer spares b.',
      [(r'B1_b[01]_mid(same|other|nonws)_g0_r\d', 'reuse', B3, 'test: guard-false mid'),
       (r'B1_b[01]_mid(same|other|nonws)_g0_r\d', 'mid', [], 'guard-false wrote nothing'),
       (r'B1_b[01]_nomid_r\d', 'reuse', B1, 'control: kept across steps'),
       (r'B1_b[01]_midother_g1_r\d', 'reuse', B1, 'control: active other-buffer discard spares'),
       (r'B1_b[01]_mid(same|nonws)_g1_r\d', 'reuse', B3, 'positive control: active same-buffer / non-ws MMA invalidates')],
      'CONFIRMED', 'REFUTED')
claim('B-discard-rules-ext', 'Extends E0589 4.9 invalidation table: an active .ws discard on BUFFER1 invalidates BUFFER1; an active .ws discard on '
      'BUFFER1 spares BUFFER0 (d0 spares b1 was known).',
      [(r'B1_b1_midsame_g1_r\d', 'reuse', B3, 'd1 invalidates b1'), (r'B1_b0_midother_g1_r\d', 'reuse', B1, 'd1 spares b0'),
       (r'B1_b1_midother_g1_r\d', 'reuse', B1, 'd0 spares b1')], 'CONFIRMED', 'REFUTED')
# ---- CORE 2(1) / 3(2)
claim('C2.1-crosswarp-plain-evicts', 'A plain UTCHMMA from another warp (warp 1), ordered between warp 0\'s .A_KEEP fill and its .A_REUSE.A_KEEP by '
      'an smem-flag handshake inside one __sass__ region, evicts the A collector: warp 0 reads its own descriptor (slot 3). Matched control '
      '(handshake, warp 1 idle) keeps at the same reuse-issue time; warp 1\'s MMA executed after warp 0\'s fill and fillers (it is the last '
      'writer of D1 at N256).',
      [(r'Pb?_N256_nk[234]_hs_w1plain_r\d|Pb_N128_nk8_hs_w1plain_r\d', 'w0_D2', A3, 'test'),
       (r'Pb?_N256_nk[234]_hs_idle_r\d|Pb_N128_nk8_hs_idle_r\d', 'w0_D2', A, 'control: idle handshake keeps'),
       (r'Pb?_N256_nk[234]_hs_selfplain_r\d|Pb_N128_nk8_hs_selfplain_r\d', 'w0_D2', A3, 'positive control: own plain MMA drops'),
       (r'Pb?_N256_nk[234]_hs_w1plain_r\d', 'w0_D1', [[1, 2]], 'order: warp 1 MMA executed last on D1')],
      'CONFIRMED', 'REFUTED', 'Timing match: Pb_N256_nk3/nk4 idle and w1plain both issue the reuse at 406 cy (3/3 reps each); '
      'P_N256_nk2_hs_w1plain_r1 drops at 324 where P_N256_nk2_hs_idle_r0 keeps at 324. N64 and nk0 handshake cells are uninformative '
      '(idle control already dropped).')
claim('C3.2-ownership', 'One SM-wide A collector owned by the filling warp: when warp 1 does its own .A_KEEP between warp 0\'s fill and reuse, '
      'warp 0\'s .A_REUSE.A_KEEP returns its own descriptor (slot 3), neither its fill (slot 1: per-warp collectors REFUTED) nor warp 1\'s A '
      '(slot 2: untagged shared collector REFUTED); warp 1\'s own back-to-back reuse returns warp 1\'s A (slot 2).',
      [(r'Pb?_N256_nk[234]_hs_w1keep_r\d|Pb_N128_nk8_hs_w1keep_r\d|Pb_N128_nk8_hs_w1keep_reuse_r\d', 'w0_D2', A3, 'warp 0 reuse -> own desc'),
       (r'P_N64_nk\d_hs_w1keep_reuse_r\d|Pb_N128_nk[48]_hs_w1keep_reuse_r\d', 'w1_D2', [[1, 2]], 'warp 1 own reuse -> its fill')],
      'CONFIRMED', 'REFUTED', 'Untagged-shared refutation assumes warp 1\'s collector is still live at warp 0\'s reuse (pipe busy with warp 0 '
      'fillers + warp 1 MMA; pipe-drain model of C3.3). Per-warp refutation rests on C2.1 (foreign plain evicts at matched timing).')
# ---- CORE 3(3)
w3 = json.load(open('result_p11_collA.json'))['W3_window_thresholds']
V.append(dict(id='C3.3-window-vs-queue', claim='The A reuse window (gap from before MMA1 to after MMA2 issue; M128 SS bf16, A_REUSE desc -> slot 3) '
              'extends with plain MMAs queued ahead of the fill. N256 last keep / first drop: q0 177/209, q1 273/305, q2 369/401, q4 593/625; '
              'N64 q4 177/209 (q0-q2 dropped at the 145-cy minimum). Extension per queued N256 MMA = 96..112 cy (q4 bracket), equal to the '
              'remaining queued pipe work at MMA1 issue (q*128 - queue issue time 18/46/102 cy): predicted dT 110/210/410 vs measured '
              '(64,128]/(160,224]/(384,448] -> consistent with the pipe-drain cause.',
              verdict='CONFIRMED' if all(w3[k]['monotone'] for k in ('N256_q0', 'N256_q1', 'N256_q2', 'N256_q4', 'N64_q4')) else 'REFUTED',
              ncells=sum(w3[k]['n'] for k in w3), evidence=[dict(file='result_p11_collA.json', key='W3_window_thresholds', thresholds=w3)],
              note='Granularity is still 32 cy: the spin-delay loop iterates in 32 cy, so every measured gap is 145+32k (finer-than-32 goal NOT met).',
              files=['result_p11_collA.json', 'res1.json', 'raw/batch1.json']))
wf = json.load(open('result_p11_collA.json'))['WF_fine_thresholds']
V.append(dict(id='C3.3-finer-than-32', claim='Reuse-window drop threshold at < 32-cy granularity (block WF, counted loop + NOP pads; gaps 126..~400 in 1-3 cy steps): '
              'M128 N256 q0 last keep 184 / first drop 186 cy (inside batch-1 bracket 177/209); N256 q1 last keep 269 / first drop 288 '
              '(with batch 1: (273, 288]); N64 q0: no keep at any gap >= 126 (E0589 bracket (64, 96] not re-measured).',
              verdict='CONFIRMED' if wf['N256_q0']['monotone'] and wf['N256_q1']['monotone'] else 'REFUTED', ncells=sum(v['n'] for v in wf.values()),
              evidence=[dict(file='result_p11_collA.json', key='WF_fine_thresholds', thresholds=wf)],
              note='the window is sharp: 0 non-monotone cells; threshold differs from the W block (same shape) only through the measured gap definition (before MMA1 -> after MMA2 issue)',
              files=['result_p11_collA.json', 'res3.json', 'raw/batch3.json']))
# ---- CORE 2(2) and B ownership
claim('C2.2-concurrent-buffers', 'Concurrent .ws issuers each on its own BUFFER0-3 (or all on BUFFER0) do NOT keep their buffers: after concurrent '
      'B_KEEP fills (tags 1..4) and an smem rewrite of the fill rows, each warp\'s concurrent B_REUSE returns its own descriptor (9..12). '
      'Single-warp control on each of BUFFER0..3 keeps.',
      [(r'B2_conc4_own_r\d', 'reuse_w0', [[1, 9]], 'w0'), (r'B2_conc4_own_r\d', 'reuse_w1', [[1, 10]], 'w1'),
       (r'B2_conc4_own_r\d', 'reuse_w2', [[1, 11]], 'w2'), (r'B2_conc4_own_r\d', 'reuse_w3', [[1, 12]], 'w3'),
       (r'B2_conc4_buf0_r\d', 'reuse_w0', [[1, 9]], 'all BUFFER0: w0'), (r'B2_conc4_buf0_r\d', 'reuse_w3', [[1, 12]], 'all BUFFER0: w3'),
       (r'Bb_d_conc2_own_r\d', 'c256', [[1, 9]], '2 warps: w0'), (r'Bb_d_conc2_own_r\d', 'c320', [[1, 10]], '2 warps: w1'),
       (r'B2_solo_buf[0-3]_r\d', 'reuse_w0', [[1, 1]], 'control: single warp keeps BUFFER0..3')],
      'CONFIRMED', 'REFUTED', 'Claim = "each keeps its own buffer" is REFUTED; the stated loss is CONFIRMED.')
claim('B-foreign-mma-invalidates', 'Any MMA from another warp invalidates a warp\'s .ws B buffers (foreign B_KEEP fill on another buffer, foreign '
      'B_REUSE miss on another buffer, foreign fill on the same buffer); the warp\'s own fill or own miss-reuse on another buffer spares them; a '
      'buffer filled by another warp is never consumed (reuse reads its own descriptor).',
      [(r'Bb_a_w1fill_other_r\d', 'c256', B3, 'foreign fill BUFFER2'), (r'Bb_a_ctl_selffill_other_r\d', 'c256', B1, 'control: own fill BUFFER1'),
       (r'Bb_b_w1reuse_other_r\d', 'c256', B3, 'foreign miss-reuse BUFFER2'), (r'Bb_b_ctl_selfreuse_other_r\d', 'c256', B1, 'control: own reuse BUFFER1'),
       (r'Bb_c_w1fill_same_r\d', 'c256', B3, 'foreign fill same BUFFER0 (not w6, not own refill w5)'),
       (r'Bb_e_conc2_then_w0_buf0_r\d', 'c256', [[1, 1]], 'warp 0 filled last, reuses alone: kept'),
       (r'Bb_f_conc2_then_w0_buf1_r\d', 'c256', [[1, 9]], 'warp 0 reads another warp\'s buffer -> own desc (2 warps)'),
       (r'B2_conc4_then_w0_buf[123]_r\d', 'reuse_w0', [[1, 9]], 'warp 0 reads another warp\'s buffer -> own desc (4 warps)'),
       (r'B2_conc4_then_w0_buf0_r\d', 'reuse_w0', [[1, 1]], 'warp 0 own BUFFER0 after 4-warp fills, reuses alone')],
      'CONFIRMED', 'REFUTED', 'Tension: B2_conc4_then_w0_buf0_r0/r1 kept although warp 3\'s fill after-issue stamp is 9 cy later than warp 0\'s '
      '(78 vs 69); pipe order within ~10 cy of concurrent issue is not resolved by these stamps.')
# fix region name for B2 conc4_then_w0 cells (they use reuse_w0)
for v in V:
    for e in v['evidence']:
        if e.get('cells') and isinstance(e['cells'], list):
            pass
json.dump(V, open('verdicts.json', 'w'), indent=1)
for v in V:
    bad = [e for e in v['evidence'] if e.get('ok') is False or e.get('missing')]
    print(v['id'], v['verdict'], v['ncells'], 'MISSES:' if bad else '', [(e.get('role'), e.get('got'), e.get('cells')[:2] if isinstance(e.get('cells'), list) else e.get('cells')) for e in bad])

# ---- explicit alternatives, side measurements, remaining items
def gaps_of(pat): return sorted(set(gap(c) for c in cells(pat)))
fence = {}
for lab, rw, norw in (('N256_q0', r'W1_N256_d0_rw_ark_same_r\d', r'W1_N256_d0_norw_ark_other_r\d'),
                      ('N256_q1', r'W2b_N256_q1_d0_rw_ark_same_r\d', r'W2b_N256_q1_d0_norw_ark_other_r\d'),
                      ('N256_q2', r'W2b_N256_q2_d0_rw_ark_same_r\d', r'W2b_N256_q2_d0_norw_ark_other_r\d'),
                      ('N64_q4', r'W2b_N64_q4_d0_rw_ark_same_r\d', r'W2b_N64_q4_d0_norw_ark_other_r\d'),
                      ('N64_q0', r'W1_N64_d0_rw_ark_same_r\d', r'W1_N64_d0_norw_ark_other_r\d')):
    fence[lab] = dict(rw_gap=gaps_of(rw), norw_gap=gaps_of(norw), dummy_gap=gaps_of(rw.replace('rw_ark_same', 'dummyrw_ark_same')))
extra = [
 dict(id='C3.2-per-warp-collectors', claim='Each warp has its own A collector (a foreign MMA leaves it intact)', verdict='REFUTED',
      evidence=[dict(file='res2.json', cells=cells(r'Pb_N256_nk[34]_hs_w1plain_r\d'), note='dropped at reuse-issue 406 cy'),
                dict(file='res2.json', cells=cells(r'Pb_N256_nk[34]_hs_idle_r\d'), note='kept at reuse-issue 406 cy')]),
 dict(id='C3.2-untagged-shared', claim='A REUSE consumes whatever A the single collector holds, regardless of which warp filled it', verdict='REFUTED',
      evidence=[dict(file='res2.json', cells=cells(r'Pb_N256_nk[34]_hs_w1keep_r\d|Pb_N128_nk8_hs_w1keep(_reuse)?_r\d'), note='warp 0 gets slot 3 (own desc), never slot 2'),
                dict(file='res1.json', cells=cells(r'B2_conc4_then_w0_buf[123]_r\d'), note='B side: warp 0 never reads warp k BUFFERk')],
      note='assumes warp 1 collector live at warp 0 reuse (pipe-drain model, C3.3)'),
 dict(id='side-fence-cost', claim='In-region rewrite path (4x STS.U16 + FENCE.VIEW.ASYNC.S) lengthens the fill->reuse gap by +31 (N256 q0), +93 (q1), '
      '+161 (q2), +57 (N64 q4) cy over the no-rewrite path; the scratch-target (no data change) path costs the same, so the cost is the '
      'STS/fence path, growing with queued MMAs (inference: FENCE.VIEW.ASYNC.S waits for queued tensor smem reads).', verdict='CONFIRMED',
      evidence=[dict(file='res1.json,res2.json', gaps=fence)], note='cost CONFIRMED as measured; the cause is an inference (NOT-EVALUATED)'),
 dict(id='side-ptx-fence', claim='ptxas lowers fence.proxy.async.shared::cta to FENCE.VIEW.ASYNC.S (E0589 1.12 open item)', verdict='CONFIRMED',
      evidence=[dict(file='dis_tc5x_p11_collA_1.json', rows=[153, 564], note='rows follow tcgen05.wait::st (FENCE.VIEW.ASYNC.T, row 151) and the rewrite STS (row 559) in source order; '
                     'row 57 after the mbarrier init is either fence.mbarrier_init or the flag-init fence (not separated)')]),
 dict(id='guardfalse-with-A-flags-keeps', claim='A guard-false MMA that itself carries .A_REUSE.A_KEEP keeps the collector', verdict='REFUTED',
      evidence=[dict(file='res3.json', cells=cells(r'WG_N(64|128|256)_gark_g0_r\d'), note='D2 = slot 3 (own desc) in 9/9; see C1-A-guardfalse-with-A-flags')]),
 dict(id='open-N64-skip', claim='A_REUSE skips the smem read at N64 / N128', verdict='NOT-EVALUATED', evidence=[],
      note='the rewrite path never fits the window: gaps 176/202 (artifact _1) and 109 (N64) / 125 (N128) on the minimal path (artifact _2); dummy controls dropped (W1_N64_*, W2b_N64_q4_*, WM_N64_*, WM_N128_*)'),
 dict(id='open-pipe-order', claim='Which of two MMAs issued within ~10 cy from different SMSPs reaches the pipe first', verdict='NOT-EVALUATED', evidence=[],
      note='B2_conc4_then_w0_buf0 kept with warp 3 stamp 9 cy after warp 0; Bb_a (39 cy later) invalidates'),
]
for e in extra: e.setdefault('ncells', sum(len(x.get('cells', [])) for x in e['evidence'])); e.setdefault('files', sorted(set(x['file'] for x in e['evidence'])) if e['evidence'] else [])
V += extra
json.dump(V, open('verdicts.json', 'w'), indent=1)
print('fence', json.dumps(fence))
print(len(V), 'verdicts:', {k: sum(v['verdict'] == k for v in V) for k in ('CONFIRMED', 'REFUTED', 'NOT-EVALUATED')})
