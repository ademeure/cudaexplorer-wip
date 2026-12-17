import sys,struct,json,glob,base64,hashlib
def tk(b):
    if b[:4]!=b'\x7fELF': return None
    shoff=struct.unpack_from('<Q',b,0x28)[0]; shentsize,shnum,shstrndx=struct.unpack_from('<HHH',b,0x3a)
    secs=[struct.unpack_from('<IIQQQQIIQQ',b,shoff+i*shentsize) for i in range(shnum)]
    so=secs[shstrndx][4]
    nm=lambda o: b[so+o:b.index(b'\0',so+o)].decode()
    for s in secs:
        if nm(s[0])=='.note.nv.tkinfo':
            return [t.decode(errors='replace').strip() for t in b[s[4]:s[4]+s[5]].split(b'\0') if len(t)>3]
out={}
for f in sorted(glob.glob('**/*.cubin',recursive=True)):
    b=open(f,'rb').read(); x=tk(b)
    if x: out[f]=dict(sha256=hashlib.sha256(b).hexdigest()[:16], tool=x[2:4], flags=x[-1])
json.dump(out,open(sys.argv[1],'w'),indent=1)
from collections import Counter
print(Counter((tuple(v['tool']),v['flags']) for v in out.values()))
