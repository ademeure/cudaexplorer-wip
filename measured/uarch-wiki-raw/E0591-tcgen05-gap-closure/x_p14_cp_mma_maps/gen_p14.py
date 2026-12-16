"""gen_p14.py: one source for the package build (tc5x_p14_cp_mma_maps_1): cm_* (gen_cm.py) + mv_* (gen_mv.py)."""
import sys; sys.path.insert(0, '.')
import gen_cm, gen_mv
exec(open('gen_sem.py').read().split("def emit(forms)")[0], g := {})
sys.stdout.write(g['HDR'] + gen_cm.emit_kernels() + gen_mv.emit_kernels())
