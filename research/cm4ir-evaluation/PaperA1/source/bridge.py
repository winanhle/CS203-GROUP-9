"""Three high-resolution calls after one low-resolution denoising call.
Only y, its noise level, the forward operator and the prior are used.
"""
from correct import *

def bridge(c,z,mode='anchor',take=(1,2,3),weight=.65,trace=False):
    ts=params(c,'cm',1.).ts
    op=c.op
    sv=op.singulars()
    n=len(sv)
    likelihood=op.Ut(c.y)/sv
    anchor=op.Ut(z)/sv
    q=2*c.sd/sv
    lift=lambda r:op.V(op.add_zeros(r)).view_as(c.noise[0])
    row=lambda u:op.Vt(u)[:,:n]
    hist=[]
    for j,index in enumerate(take):
        t=ts[index].clamp(.002,80.)
        g=(t/q).clamp(0.,1.)
        if mode=='anchor':r=anchor+g*(likelihood-anchor)
        elif mode=='pre':r=anchor
        elif mode=='loop':
            r=likelihood if j==0 else row(x)+g*(likelihood-row(x))
        elif mode=='raw':r=likelihood
        else:raise ValueError(mode)
        if j==0:
            h=t*c.noise[index]
        else:
            h=x+(.99**.5)*t*(x-u)/ts[take[j-1]]+.1*t*c.noise[index]
        u=h+lift(r-row(h))
        x=decode(c,u,t,0.)
        if trace:hist.append((x,u))
    if trace:return hist
    return rectify(c,x,z,weight) if weight else x

def run_auxiliary(net,out,grid,tasks,token,weights):
    dest=R/out;dest.mkdir(exist_ok=True)
    call_log=[]
    net.dr.register_forward_pre_hook(lambda m,v:call_log.append(tuple(v[0].shape)))
    for tag,i,s,d in tasks:
        path=dest/(tagkey(tag,i,s,d)+'.json')
        if path.exists():
            assert read(path)['lock']==token
            continue
        c,ref=newcase(net,tag,i,s,devseed(tag,i,d))
        item=dict(lock=token,group=tag,index=i,sigma=s,draw=d,seed=ref.seed,sha=sha(ref.path),runs={},cost={})
        begin=clock();z=lr_target(c)
        item['lr_seconds']=clock()-begin
        assert call_log[-1]==(1,4,64,64)
        for name,kw in grid.items():
            k=len(net.calls)
            start=clock()
            x=bridge(c,z,weight=0.,**kw)
            elapsed=clock()-start
            count=len(net.calls)-k
            assert count==len(kw.get('take',(1,2,3)))
            item['cost'][name]=[count,elapsed]
            for w in weights:
                corr=rectify(c,x,z,w) if w else x
                item['runs'][name+'_'+str(round(100*w))]=score(ref,corr)
        save(path,item)
        print(path.stem,[(a,round(z['psnr'],3),round(z['lpips'],4)) for a,z in item['runs'].items() if a.endswith('65')],flush=True)
@torch.inference_mode()
def main():
    jobs=dict(anchor={},pre={'mode':'pre'},loop={'mode':'loop'},first={'take':(0,2,3)},full={'take':(0,1,2,3)})
    weights=[0.,.35,.65,1.]
    tasks=cases()
    lock=freeze_grid(__file__,'bridge',tasks,[jobs,weights],[SRC/'correct.py'])
    net=setup();net.dr=aux_net()
    run_auxiliary(net,'bridge',jobs,tasks,lock,weights)
if __name__=='__main__':main()
