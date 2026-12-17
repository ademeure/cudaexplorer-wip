#!/usr/bin/env python3
"""gen_mma103.py: the gen_mma.py timing harness re-targeted at sm_103a (B300).
Differences from gen_mma.py (sm_100a), each taken from what ptxas emits on sm_103a (donor/d103_dis.txt):
 - NVFP4 block16 is spelled UTCOMMA.BLOCK16 (sm_100a: UTCOMMA.4X), same bit 62 = 0.
 - TS block-scaled forms: ptxas prints A as one UR (`UTCOMMA tmem[UR9], gdesc[..]`), but the KernelScope binder models the
   operand as 64-bit (REFUSED_BIND group_too_narrow on UV2), so A stays a UDV pair tmem[UDV4] with UDV4.y = URZ, as on sm_100a.
 - no UTCIMMA (kind::i8 is not supported on sm_103a).
Everything else (cfg rows, ladder, value gate) is unchanged, so cfglib/kinds/sweep work as is."""
import sys
import gen_mma as gm
gm.FORMS = {
 'h_ss':   ('UTCHMMA', False, False, ''),
 'h_ts':   ('UTCHMMA', True,  False, ''),
 'q_ss':   ('UTCQMMA', False, False, ''),
 'q_ts':   ('UTCQMMA', True,  False, ''),
 'qs_ss':  ('UTCQMMA', False, True,  ''),
 'o2_ss':  ('UTCOMMA', False, True,  ''),
 'o2_ts':  ('UTCOMMA', True,  True,  ''),
 'o4_ss':  ('UTCOMMA.BLOCK16', False, True, ''),
 'o4_ts':  ('UTCOMMA.BLOCK16', True,  True, ''),
 'hws_ss': ('UTCHMMA.WS', False, False, ''),
}
def mma_line(form, acc='UPT', amod='', bmod='', d='UV0'):
    op, ats, sc, _ = gm.FORMS[form.replace('_rot', '')]
    a = (('tmem[UDV4]' if sc else 'tmem[UV2]') if ats else 'gdesc[UDV0]') + amod
    b = 'gdesc[UDV1]' + bmod
    s = ', tmem[UDV3]' if sc else ''
    return f"{op} {a}, {b}, tmem[{d}], tmem[UDV2.x], idesc[UDV2.y]{s}, {acc}"
def setup_lines(form):
    _, ats, sc, _ = gm.FORMS[form.replace('_rot', '')]
    L = ["R2UR UV0, $dt", "R2UR UV1, $bar", "R2UR UDV0.x, $alo", "R2UR UDV0.y, $ahi",
         "R2UR UDV1.x, $blo", "R2UR UDV1.y, $bhi", "R2UR UDV2.x, $meta", "R2UR UDV2.y, $idesc"]
    if ats: L += (["R2UR UDV4.x, $at", "UMOV UDV4.y, URZ"] if sc else ["R2UR UV2, $at"])
    if sc: L += ["R2UR UDV3.x, $sfa", "R2UR UDV3.y, $sfb"]
    L += ["NOP", "NOP"]
    return L
gm.mma_line = mma_line
gm.setup_lines = setup_lines
if __name__ == '__main__':
    forms = sys.argv[1].split(',') if len(sys.argv) > 1 else list(gm.FORMS)
    sys.stdout.write(gm.emit(forms))
