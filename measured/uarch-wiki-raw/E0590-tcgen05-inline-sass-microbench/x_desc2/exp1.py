# EXP1: K-major bf16 A-tag / B-tag: base_offset (64B/32B/none, values 5/6), K-block advance, odd-16 starts,
# non-dense LBO/SBO (incl > 2048), swizzled SBO != 8S.
import sys, pickle
from kcells import *
IA = img_atag16(256); IB = img_btag16(128)
safe, risky = [], []
# ---- no swizzle ----
safe.append(cellA('none base (128,256) s0', 0, 0, 128, 256, img=IA))
for bo in (1, 5, 6, 7):
    risky.append(cellA(f'none bo={bo} s0', 0, 0, 128, 256, bo=bo, img=IA, rivals={}))
for s in (16, 48, 400):
    risky.append(cellA(f'none start=+{s}', 0, s, 128, 256, img=IA, rivals={'start_rounded32': kmaj(s & ~31, 128, 16, 2, 128, 256),
                                                                          'start_rounded128': kmaj(s & ~127, 128, 16, 2, 128, 256)}))
for j in (1, 2, 3):   # K=64 tile, LBO=128 between 16-B K chunks, SBO=1024 between row groups: K-block j at +2*LBO*j
    safe.append(cellA(f'none Kblk j={j} (128,1024) start=+{256*j}', 0, 256 * j, 128, 1024, img=IA,
                      rivals={'contig_start+32j': kmaj(32 * j, 128, 16, 2, 128, 1024)}))
for lbo, sbo in ((256, 512), (2048, 128), (4096, 256), (512, 2832), (16384, 256), (32768, 1024), (4112, 2832), (128, 3056)):
    safe.append(cellA(f'none LBO={lbo} SBO={sbo}', 0, 0, lbo, sbo, img=IA,
                      rivals={'dense(128,256)': kmaj(0, 128, 16, 2, 128, 256), 'swapped': kmaj(0, 128, 16, 2, sbo, lbo)}))
for lbo, sbo in ((48, 80), (16, 32), (0, 0)):
    risky.append(cellA(f'none LBO={lbo} SBO={sbo}', 0, 0, lbo, sbo, img=IA, rivals={'dense(128,256)': kmaj(0, 128, 16, 2, 128, 256)}))
# M=64 with large SBO (SBO field bits 8..9)
for sbo in (4096, 6144):
    safe.append(cellA(f'none M64 SBO={sbo}', 0, 0, 128, sbo, M=64, img=IA, rivals={'dense(128,256)': kmaj(0, 64, 16, 2, 128, 256)}))
# ---- 128B ----
for bo, s in ((5, 640), (6, 768), (5, 0), (6, 0), (5, 128 * 5 + 1024), (6, 2048 + 768)):
    safe.append(cellA(f'sw128 bo={bo} start=+{s}', 2, s, 16, 1024, bo=bo, img=IA))
for s in (16, 48, 80):
    risky.append(cellA(f'sw128 start=+{s}', 2, s, 16, 1024, img=IA))
for sbo in (2048, 1152, 1088):
    safe.append(cellA(f'sw128 SBO={sbo}', 2, 0, 16, sbo, img=IA, rivals={'dense SBO1024': kmaj(0, 128, 16, 2, 16, 1024, 2)}))
safe.append(cellA('sw128 LBO=4096 (unused?)', 2, 0, 4096, 1024, img=IA))
# ---- 64B ----
for bo in range(8):
    safe.append(cellA(f'sw64 bo={bo} start=0', 4, 0, 16, 512, bo=bo, img=IA))
for s in (128, 256, 384, 1024 + 384):
    safe.append(cellA(f'sw64 bo=0 start=+{s}', 4, s, 16, 512, bo=0, img=IA))
    safe.append(cellA(f'sw64 bo={(s>>7)&3} start=+{s} (anchored)', 4, s, 16, 512, bo=(s >> 7) & 3, img=IA))
    safe.append(cellA(f'sw64 bo={(s>>7)&7} start=+{s} (bo3bit)', 4, s, 16, 512, bo=(s >> 7) & 7, img=IA))
for s in (32, 32 + 512, 32 + 128):     # K-block 1 inside a 64B atom row
    safe.append(cellA(f'sw64 Kblk start=+{s}', 4, s, 16, 512, img=IA,
                      rivals={'atom_then_add': kmaj(s - 32, 128, 16, 2, 16, 512, 4) + 32, 'start_relative': kmaj(s, 128, 16, 2, 16, 512, 4, rel=s)}))
risky.append(cellA('sw64 start=+16', 4, 16, 16, 512, img=IA))
for sbo in (1024, 640, 576):
    safe.append(cellA(f'sw64 SBO={sbo}', 4, 0, 16, sbo, img=IA, rivals={'dense SBO512': kmaj(0, 128, 16, 2, 16, 512, 4)}))
# ---- 32B ----
for bo in range(8):
    safe.append(cellA(f'sw32 bo={bo} start=0', 6, 0, 16, 256, bo=bo, img=IA))
for s in (128, 384, 1024 + 128):
    safe.append(cellA(f'sw32 bo=0 start=+{s}', 6, s, 16, 256, bo=0, img=IA))
    safe.append(cellA(f'sw32 bo={(s>>7)&1} start=+{s} (anchored)', 6, s, 16, 256, bo=(s >> 7) & 1, img=IA))
    safe.append(cellA(f'sw32 bo={(s>>7)&7} start=+{s} (bo3bit)', 6, s, 16, 256, bo=(s >> 7) & 7, img=IA))
for s in (32, 64, 4096):
    safe.append(cellA(f'sw32 Kblk start=+{s}', 6, s, 16, 256, img=IA,
                      rivals={'atom_then_add': kmaj(s & ~31 if s < 256 else s, 128, 16, 2, 16, 256, 6) + (0 if s >= 256 else 0),
                              'start_relative': kmaj(s, 128, 16, 2, 16, 256, 6, rel=s)}))
risky.append(cellA('sw32 start=+16', 6, 16, 16, 256, img=IA))
for sbo in (512, 384, 320):
    safe.append(cellA(f'sw32 SBO={sbo}', 6, 0, 16, sbo, img=IA, rivals={'dense SBO256': kmaj(0, 128, 16, 2, 16, 256, 6)}))
# ---- B operand (B-tag): base_off on B for 128/64/32B, start offsets ----
BS = 8192
safe.append(cellB('B none base', 0, BS, 128, 256, img=IB))
for swz, S, sbo in ((2, 128, 1024), (4, 64, 512), (6, 32, 256)):
    for bo in (1, 3, 5, 6):
        safe.append(cellB(f'B sw{S} bo={bo} start=+{BS}', swz, BS, 16, sbo, bo=bo, img=IB))
        safe.append(cellB(f'B sw{S} bo={bo} start=+{BS + 128 * bo} (anch)', swz, BS + 128 * bo, 16, sbo, bo=bo, img=IB))
    safe.append(cellB(f'B sw{S} Kblk start=+{BS + 32}', swz, BS + 32, 16, sbo, img=IB))
    safe.append(cellB(f'B sw{S} SBO={2*sbo}', swz, BS, 16, 2 * sbo, img=IB))
safe.append(cellB('B none LBO=4096 SBO=2832', 0, BS, 4096, 2832, img=IB))
safe.append(cellB('B none start=+16', 0, BS + 16, 128, 256, img=IB))
print('safe', len(safe), 'risky', len(risky), file=sys.stderr)
cells = safe + risky
if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'exp1'
    if os.path.exists(f'{tag}_res.pkl'):
        res = pickle.load(open(f'{tag}_res.pkl', 'rb'))
    else:
        res = run_cells(safe, tag, tag + '_safe', per_item=10) + run_cells(risky, tag, tag + '_risky', per_item=1)
        pickle.dump(res, open(f'{tag}_res.pkl', 'wb'))
    rows = analyse(cells, res, f'{tag}_result.json')
