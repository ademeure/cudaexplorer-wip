import sys
sys.path.insert(0, '/tmp/review2_num2')
from load import load_tag
from score import *
cs, out, _ = load_tag('e1', check_inputs=False)
for name, alts in (('mixed_e3m4xe3m4', [('e4m3', 'e4m3'), ('e5m2', 'e5m2')]), ('mixed_e4m3xe5m2', [('e5m2', 'e4m3'), ('e4m3', 'e4m3')]),
                   ('mixed_e3m4xe2m1', [('e4m3', 'e2m1')])):
    c = [x for x in cs if x['name'] == name][0]; D = out[name][1]
    for af, bf in alts:
        cc = dict(c, afmt=af, bfmt=bf)
        p = predict(cc, P_(cc))
        print(name, 'as', af, bf, int((p == D).sum()))
