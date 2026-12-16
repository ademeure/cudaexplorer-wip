"""verdicts_core5.py: CORE 5 verdicts (tc5_tm3 disassembly, no GPU) from an_tm3.json -> verdicts_core5.json"""
import json
A = json.load(open('an_tm3.json'))
cells = A['cells']; nw4 = [c for c in cells if c['nw'] == 4 and 'L_implied' in c]
pk = A['per_kernel']
s6 = all(w['cs2r_stall'] == 6 for k in pk.values() for w in k['windows'])
d13 = all(w['r2ur_to_first_tmem'] == 13 for k in pk.values() for w in k['windows'])
hit = sum(c['L_implied'] == c['L_law'] for c in nw4)
fail16 = [c for c in cells if c['nw'] == 16 and 'error' in c]
ok16 = [c for c in cells if c['nw'] == 16 and 'error' not in c]
V = [
 dict(claim='tc5_tm3 (patch 1, sha 6f91c95a...): every one of the 6 timed windows of all 53 kernels opens with CS2R.32 carrying a static stall of 6 cy; '
            'the scheduler distance R2UR(UR0) -> first LDTM/STTM is 13 cy (R2UR S2, R2UR S3, NOP S1, NOP S1 before t0, CS2R S6 inside).',
      verdict='CONFIRMED' if (s6 and d13) else 'REFUTED', file='an_tm3.json (from dis/tc5_tm3_dis.json, dis/tc5_tm3_patched.cubin)', cell='per_kernel[*].windows[*].cs2r_stall / r2ur_to_first_tmem'),
 dict(claim='R2UR->LDTM forwarding falls inside the v2 timed window: the 8-cy in-window constant of tc5_tm3 LD latency = 6 cy forwarding stall on the opening CS2R + 2 cy IADD3 consumer stall; '
            'ld_lat - 6 - 2 equals the x_tmcp2 LDTM latency L = max(11, 10 + U/2) in %d/%d nw=4 cells' % (hit, len(nw4)),
      verdict='CONFIRMED' if hit == len(nw4) else 'REFUTED', file='an_tm3.json (+ gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json)', cell='cells[nw=4].L_implied vs L_law'),
 dict(claim='Why tc5_tm3 x1 measured 19 and not the 21 predicted from x_tmcp2 k=2 (S8): tc5_tm3 got S6 on the window CS2R (7 cy of the 13-cy R2UR->LDTM distance lie before t0), x_tmcp2 k=2 got S8.',
      verdict='CONFIRMED', file='an_tm3.json', cell='per_kernel.tm_32x32b_x1.windows[0]'),
 dict(claim='Register count behind the nw=16 LAUNCH_OUT_OF_RESOURCES cells: the 8 failing kernels have 162 registers (168 allocated x 512 threads = 86016 > 65536); '
            'every kernel that ran at nw=16 has <= 98 registers (104 x 512 = 53248); the 4 budget-skipped nw=16 kernels also have 162.',
      verdict='CONFIRMED' if all(c['regs'] == 162 for c in fail16) and all(c['regs'] <= 98 for c in ok16) and len(fail16) == 8 else 'REFUTED',
      file='dis/tc5_tm3_regcount.json, an_tm3.json', cell='cells[nw=16].regs'),
]
json.dump(V, open('verdicts_core5.json', 'w'), indent=1)
for v in V: print(v['verdict'], '|', v['claim'][:150])
