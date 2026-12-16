"""CPU-only: decode the static control words (stall [105:109), write-SB [110:113), read-SB [113:116), wait mask [116:122)) of the
cbt2 kernel in tc5x_p06_commit_1_patched.cubin around (a) the R2UR -> d NOPs -> UTCBAR distance sweep and (b) the mode-0 / mode-6
empty-commit replicas. Opcode ids (low 12 bits): R2UR 0x2ca, NOP 0x918, CS2R 0x805, UTCBAR 0x3e9, UMOV 0xc82.
Question: is 'UTCBAR issues at max(16, d+4)' a silicon UR-forwarding threshold or the static schedule the assembler encoded?"""
import sys, json, os
sys.path.insert(0, '<scratch>/mcp')
from cubin import Cubin
HERE = os.path.dirname(os.path.abspath(__file__))
ws = Cubin(open(os.path.join(HERE, 'tc5x_p06_commit_1_patched.cubin'), 'rb').read()).words('cbt2')
def ctl(hi):
    v = hi >> 41
    return dict(stall=v & 0xf, wsb=(v >> 5) & 7, rsb=(v >> 8) & 7, wait=(v >> 11) & 0x3f)
ops = [lo & 0xfff for lo, hi in ws]
sweep = []
for i in range(len(ws) - 2):
    if ops[i] == 0x805 and ops[i + 1] == 0x2ca:
        j = i + 2; d = 0
        while j < len(ws) and ops[j] == 0x918: d += 1; j += 1
        if j < len(ws) and ops[j] == 0x3e9:
            r = ctl(ws[i + 1][1]); u = ctl(ws[j][1])
            sweep.append(dict(idx=i, d=d, r2ur_stall=r['stall'], r2ur_write_sb=r['wsb'], nop_stalls=[ctl(ws[k][1])['stall'] for k in range(i + 2, j)],
                              static_r2ur_to_utcbar_cy=r['stall'] + sum(ctl(ws[k][1])['stall'] for k in range(i + 2, j)), utcbar_wait_mask=u['wait']))
replicas = []
for j in range(len(ws)):
    if ops[j] == 0x3e9 and ops[j - 1] == 0x805 and 0x2ca in ops[j - 9:j - 1]:
        k = max(m for m in range(j - 9, j - 1) if ops[m] == 0x2ca)
        replicas.append(dict(utcbar_idx=j, seq=[f"{ops[m]:03x}/s{ctl(ws[m][1])['stall']}" for m in range(k, j + 1)],
                             t0_cs2r_stall=ctl(ws[j - 1][1])['stall']))
# (c) CORE 1 cm_* kernels: static stalls from the t0 CS2R through the first loop iteration (UTCHMMA 0x5ea, TS 0x9ea, UTCQMMA 0xdea)
c = Cubin(open(os.path.join(HERE, 'tc5x_p06_commit_1_patched.cubin'), 'rb').read())
cm = {}
for k in ('cm_h_ss', 'cm_h_ts', 'cm_hws_ss', 'cm_qs_ss', 'cm_o4_ts'):
    w2 = c.words(k); o2 = [lo & 0xfff for lo, hi in w2]
    for i in range(len(w2) - 5):
        if o2[i] == 0x805 and o2[i + 2] == 0x810 and o2[i + 3] == 0x20c and o2[i + 4] == 0x947:
            st = [ctl(w2[m][1])['stall'] for m in range(i, i + 5)]
            cm[k] = dict(idx=i, ops=[f"{o2[m]:03x}" for m in range(i, i + 5)], stalls=st, t0_cs2r_stall=st[0], loop_body_static=sum(st[1:]),
                         first_iteration_static=sum(st))
            break
out = dict(doc=__doc__, sweep=sweep, replicas=replicas, cm_first_iteration=cm)
json.dump(out, open(os.path.join(HERE, 'res_s3_ctl_decode.json'), 'w'), indent=1)
for s in sweep: print(s)
for r in replicas: print(r)
for k, v in cm.items(): print(k, v)
