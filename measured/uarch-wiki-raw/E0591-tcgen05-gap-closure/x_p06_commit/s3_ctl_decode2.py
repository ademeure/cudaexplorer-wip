"""CPU-only, companion to s3_ctl_decode.py (adversarial check of section 3).
(a) Static stalls of the cbt2 UTCBAR streams in tc5x_p06_commit_1_patched.cubin: unrolled runs of U = 16/32/64 UTCBARs and the
    stamped CS2R+UTCBAR pairs (is 4 cy/UTCBAR a hardware limit or the encoded schedule?).
(b) x_alloc a2_cm (E0590 x_alloc/tc5x_alloc_8_patched_dis.txt, artifact tc5x_alloc_8 patch 1 sha 793b3bad..., the build behind
    x_alloc/res_al2_cm_B2.json): static stalls from the t0 CS2R through the first MMA-loop iteration, against E0591 cm_h_ss
    (res_s3_ctl_decode.json cm_first_iteration), to test whether the +9 cy MMA-issue / T1 offset is the t0-CS2R stall.
Usage: python3 s3_ctl_decode2.py <out.json>"""
import sys, json, os, re
sys.path.insert(0, '<scratch>/mcp')
from cubin import Cubin
HERE = os.path.dirname(os.path.abspath(__file__))
E = '<records>/wiki/experiments/E0590-tcgen05-inline-sass-microbench/'
def ctl(hi):
    v = hi >> 41
    return dict(stall=v & 0xf, wsb=(v >> 5) & 7, rsb=(v >> 8) & 7, wait=(v >> 11) & 0x3f)
w = Cubin(open(os.path.join(HERE, 'tc5x_p06_commit_1_patched.cubin'), 'rb').read()).words('cbt2')
ops = [lo & 0xfff for lo, hi in w]
runs, i = [], 0
while i < len(ops):
    if ops[i] == 0x3e9:
        j = i
        while j < len(ops) and ops[j] == 0x3e9: j += 1
        if j - i >= 4:
            runs.append(dict(idx=i, n_utcbar=j - i, utcbar_stalls=sorted(set(ctl(w[m][1])['stall'] for m in range(i, j))),
                             static_cy=sum(ctl(w[m][1])['stall'] for m in range(i, j)), t0_cs2r_stall=ctl(w[i - 1][1])['stall']))
        i = j
    else:
        i += 1
stamped, i = [], 0
while i < len(ops) - 5:
    if all(ops[i + 2 * q] == 0x805 and ops[i + 2 * q + 1] == 0x3e9 for q in range(3)):
        j = i
        while j + 1 < len(ops) and ops[j] == 0x805 and ops[j + 1] == 0x3e9: j += 2
        stamped.append(dict(idx=i, pairs=(j - i) // 2, first_cs2r_stall=ctl(w[i][1])['stall'],
                            later_pair_stalls=sorted(set(ctl(w[m][1])['stall'] for m in range(i + 1, j)))))
        i = j
    else:
        i += 1
# (b) x_alloc a2_cm k-loop: CS2R t0; UTCHMMA ... UPT; IADD3; ISETP; @P BRA; CS2R t1; UTCBAR; CS2R t2
rows = []
for line in open(E + 'x_alloc/tc5x_alloc_8_patched_dis.txt'):
    m = re.match(r'\s*(\d+)\s+\{S(\d+)[^}]*\}\s+(.*)', line)
    if m: rows.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))
xa = None
for k in range(len(rows) - 6):
    if ('CS2R.32' in rows[k][2] and 'UTCHMMA' in rows[k + 1][2] and rows[k + 1][2].rstrip().endswith('UPT') and 'IADD3' in rows[k + 2][2]
            and 'ISETP' in rows[k + 3][2] and 'BRA' in rows[k + 4][2] and 'CS2R.32' in rows[k + 5][2] and 'UTCBAR' in rows[k + 6][2]):
        st = [rows[k + q][1] for q in range(5)]
        xa = dict(rows=[rows[k + q][0] for q in range(7)], text=[rows[k + q][2] for q in range(7)], stalls_t0_to_bra=st,
                  t0_cs2r_stall=st[0], loop_body_static=sum(st[1:]), first_iteration_static=sum(st),
                  t1_to_t2_static=rows[k + 5][1] + rows[k + 6][1])
        break
cm = json.load(open(os.path.join(HERE, 'res_s3_ctl_decode.json')))['cm_first_iteration']['cm_h_ss']
out = dict(doc=__doc__, stream_unrolled=runs, stream_stamped=stamped, xalloc_a2_cm_first_iteration=xa,
           e0591_cm_h_ss_first_iteration=cm,
           t0_cs2r_stall_difference_cm_h_ss_minus_xalloc=(cm['t0_cs2r_stall'] - xa['t0_cs2r_stall']) if xa else None,
           measured=dict(xalloc_k1_mma_issue=25, e0591_cm_h_ss_k1_mma_issue=34,
                         note='x_alloc/res_al2_cm_B2.json mma_issue p50 at k=1 (all 3 shapes); x_p06_commit/result_p06.json core1 h_ss rung 1'))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'doc'}, indent=1))
