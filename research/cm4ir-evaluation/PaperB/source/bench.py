"""Pick a feasible batch size and quantify batch arithmetic on a tuning identity only."""
from core import *
import copy
def tile(c,n):
    a=copy.copy(c)
    for k in ('y','hr','a','init','clean','e'):
        v=getattr(c,k);setattr(a,k,v.expand(n,*v.shape[1:]).contiguous())
    a.noise=[z.expand(n,-1,-1,-1).contiguous() for z in c.noise]
    return a
@torch.inference_mode()
def main():
    net=setup()
    assert sha(Path(__file__).with_name('core.py'))==read(R/'environment.json')['core']
    trial={}
    for k,m in [('sr','cm'),('blur','pnp')]:
        c=obs(net,'bed',14,k,50,0)
        g=read(R/'selection.json')['picks'][cell(k,50,m)]['scalar']
        x=base(c,m,g)[1][-1][0]
        for n in [1,3]:
            a=tile(c,n)
            torch.cuda.reset_peak_memory_stats()
            st=clock()
            p,states,ins=base(a,m,g)
            elapsed=clock()-st
            y=states[-1][0]
            dx=float((x-y).square().mean().sqrt()/2)
            dv=abs(psnr(x,c)-psnr(y,a))
            state=states[0]
            for j in range(1,4):
                state,_=step(a,m,p,j,state,torch.zeros_like(a.y) if j==1 else None)
            null=float((state[0]-y).abs().max())
            rec=dict(seconds_per_prediction=elapsed/(4*n),peak_bytes=torch.cuda.max_memory_allocated(),batch_vs_single_rms=dx,delta_psnr=dv,zero_replay=null,identical_lanes=float((y-y[:1]).abs().max()))
            print(k,m,n,rec,flush=True)
            trial[f'{k}_{m}_{n}']=rec
    save(R/'bench.json',trial)
if __name__=='__main__':main()
