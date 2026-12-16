# exp1: disable-output-lane UR vector (non-.ws UTC*MMA, bits [48:56)) -- lane mapping, #URs read, alignment, acc modes, M=64, TS/kinds.
import sys, json, pickle
sys.path.insert(0, '<scratch>/tc5/x_masks')
from mlib import *
rng = np.random.default_rng(11)
T = []   # dict(name, cfg, base, M, N, mask, read_off(expected word offset), iso)
def add(name, var, M=128, N=64, mask=(0,) * 8, acc=0, base=None, iso=False, idesc=None, a=1, extra=None):
    T.append(dict(name=name, cfg=cfg([step(var, M=M, N=N, acc=acc, mask=mask, idesc=idesc, a=a)]), base=base, M=M, N=N,
                  mask=[int(x) for x in mask], acc=acc, iso=iso, var=var, extra=extra))
I8 = lambda M, N: idesc_dense(M, N, 2, 1, 1)
E4 = lambda M, N: idesc_dense(M, N, 1, 0, 0)
# baselines (no mask operand)
for M, N in ((128, 64), (64, 64), (128, 256)):
    for acc in (0, 1):
        add(f'base_h_M{M}N{N}_acc{acc}', 'h_ss', M, N, acc=acc)
add('base_i_M128N64', 'h_ss', idesc=I8(128, 64)); T[-1]['var'] = 'i_ss_m0'; T[-1]['cfg'] = cfg([step('i_ss_m0', idesc=I8(128, 64))])
add('base_q_M128N64', 'h_ss', idesc=E4(128, 64)); T[-1]['cfg'] = cfg([step('q_ss_m0', idesc=E4(128, 64))])
add('base_ts_M128N64', 'h_ss'); T[-1]['cfg'] = cfg([step('h_ts_m0', ts=True)])
# zero mask with the operand present
add('m0_zero', 'h_ss_m0', base='base_h_M128N64_acc0')
# single bits
for j, i in ((0, 0), (0, 1), (0, 5), (0, 31), (1, 0), (1, 7), (2, 0), (2, 13), (3, 0), (3, 31)):
    m = [0] * 8; m[j] = 1 << i
    add(f'm0_bit_w{j}b{i}', 'h_ss_m0', mask=m, base='base_h_M128N64_acc0')
# full words
for j in range(4):
    m = [0] * 8; m[j] = 0xffffffff
    add(f'm0_full_w{j}', 'h_ss_m0', mask=m, base='base_h_M128N64_acc0')
# random 128-bit masks, acc 0 and acc 1
R = [[int(x) for x in rng.integers(0, 2 ** 32, size=4, dtype=np.uint64)] + [0] * 4 for _ in range(3)]
add('m0_rand0_acc0', 'h_ss_m0', mask=R[0], base='base_h_M128N64_acc0')
add('m0_rand1_acc0', 'h_ss_m0', mask=R[1], base='base_h_M128N64_acc0')
add('m0_rand0_acc1', 'h_ss_m0', mask=R[0], acc=1, base='base_h_M128N64_acc1')
add('m0_rand2_acc1', 'h_ss_m0', mask=R[2], acc=1, base='base_h_M128N64_acc1')
# words 4..7 (beyond a 4-UR vector) set, 0..3 clear; and distinct words
add('m0_hi4_only', 'h_ss_m0', mask=[0, 0, 0, 0] + [0xffffffff] * 4, base='base_h_M128N64_acc0')
WD = [1 << k for k in range(8)]
add('m0_distinct', 'h_ss_m0', mask=WD, base='base_h_M128N64_acc0')
# M=64, N=256
add('M64_rand0_acc0', 'h_ss_m0', M=64, mask=R[0], base='base_h_M64N64_acc0')
add('M64_rand1_acc1', 'h_ss_m0', M=64, mask=R[1], acc=1, base='base_h_M64N64_acc1')
add('M64_full_w0w2', 'h_ss_m0', M=64, mask=[0xffffffff, 0, 0xffffffff, 0], base='base_h_M64N64_acc0')
add('N256_rand2_acc0', 'h_ss_m0', N=256, mask=R[2], base='base_h_M128N256_acc0')
add('N256_rand0_acc1', 'h_ss_m0', N=256, mask=R[0], acc=1, base='base_h_M128N256_acc1')
# other kinds / TS
add('ts_rand1', 'h_ts_m0', mask=R[1], base='base_ts_M128N64'); T[-1]['cfg'] = cfg([step('h_ts_m0', ts=True, mask=R[1])])
add('i8_rand1', 'i_ss_m0', mask=R[1], base='base_i_M128N64', idesc=I8(128, 64))
add('e4_rand1', 'q_ss_m0', mask=R[1], base='base_q_M128N64', idesc=E4(128, 64))
# misaligned bases (isolated): word k = 1 << k
for v in ('h_ss_m1', 'h_ss_m2', 'h_ss_m4'):
    add(f'{v}_distinct', v, mask=WD, base='base_h_M128N64_acc0', iso=True)

if __name__ == '__main__':
    safe = [t for t in T if not t['iso']]
    iso = [t for t in T if t['iso']]
    groups = [safe[i:i + 12] for i in range(0, len(safe), 12)] + [[t] for t in iso]
    items = [item([t['cfg'] for t in g], timeout=5.0) for g in groups]
    outs = run(items, 'exp1')
    res = {}
    for g, o in zip(groups, outs):
        for k, t in enumerate(g):
            res[t['name']] = (o[0], o[1][k] if o[0] == 'ok' else o[1], o[2][6 * k:6 * k + 6] if o[0] == 'ok' else None)
    pickle.dump(dict(T=T, res=res), open('exp1_outs.pkl', 'wb'))
    print('saved', {k: v[0] for k, v in res.items()})
