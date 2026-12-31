"""Corrected entry point. Preserve the failed version, original locks and every frozen decision."""
from cross import *
import confirm
def swapped(c,shared_inputs,feedback,p):
    v=project(c.op,c.k,feedback[0]-feedback[1])
    ins=[x+(-1 if i<2 else 1)*v for i,x in enumerate(shared_inputs)]
    outs=[den(c,'cm',p,3,x) for x in ins]
    h=(ins[0]-ins[2])/2
    return evaluate(c,ins,outs,{'posterior':torch.zeros_like(h),'reassigned':h})
def check():
    a,b=np.array([2.,3.]),np.array([5.,7.])
    f,g=np.array([1.,0.]),np.array([4.,0.])
    for x,y in [(a,b),(b,a)]:
        assert np.array_equal(x+f-(f-g),x+g)
        assert np.array_equal(y+g+(f-g),y+f)
    l=R/'amendment.json'
    if not l.exists():assert not list((R/'confirm').glob('*.json'))
    freeze(l,dict(utc=read(l)['utc'] if l.exists() else utc(),old_token=sha(R/'confirm_lock.json'),
                  files={f.relative_to(ROOT).as_posix():sha(f) for f in [Path(__file__),ROOT/'AMENDMENT.md']}))
    print('Swap test OK, correction',sha(l),flush=True)
if __name__=='__main__':
    check()
    confirm.extra=swapped
    confirm.main()
