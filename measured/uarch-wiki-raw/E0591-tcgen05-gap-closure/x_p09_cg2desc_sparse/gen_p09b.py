"""gen_p09b.py: 1-CTA .ws TS semantics kernels for 8-bit kinds (sem_qws_ts, sem_iws_ts), i.e. gen_sem kernels with two new FORMS
entries (UTCQMMA.WS / UTCIMMA.WS with A = tmem[UV2]). Artifact tc5x_p09_cg2desc_sparse_2."""
import sys
D = '<scratch>/tc5/x_p09_cg2desc_sparse'
sys.path.insert(0, D)
g = {}
exec(open(D + '/gen_sem.py').read().replace("if __name__ == '__main__':", 'if False:'), g)
g['FORMS']['qws_ts'] = ('UTCQMMA.WS', True, False, '')
g['FORMS']['iws_ts'] = ('UTCIMMA.WS', True, False, '')
sys.stdout.write(g['HDR'] + g['kernel']('qws_ts') + g['kernel']('iws_ts'))
