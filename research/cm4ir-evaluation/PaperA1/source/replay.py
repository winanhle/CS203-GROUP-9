"""Local four-call experiments. No reference image or second read in solve()."""
from core import *
from preflight import check_ops
from functools import partial
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
SRC=ROOT/'source'
DEST=ROOT/'analysis'
CACHE=ROOT.parent/'A-temporary'
SEEN=read(ROOT/'reuse/confirm_lock.json')['selected']
def utc():return datetime.now(timezone.utc).isoformat()
def meta():
    p=old.faces/'manifest.json'
    assert sha(p)==read(ROOT/'reuse/release_plan.json')['manifest']
    f=read(p)
    assert len(f)==300 and len(set(z['rgb'] for z in f))==300
    return f
def imagepath(tag,i,release=None):
    if tag=='face':
        if not 0<=i<86:
            assert release is not None and i in release
        name=meta()[i]['name']
        assert Path(name).name==name
        return old.faces/name
    assert tag in ['bed','kod']
    return old.imgfile(tag,i)
def newcase(net,tag,i,s,seed,release=None):
    switch(net,tag)
    f=imagepath(tag,i,release)
    hr=2*ToTensor()(CenterCrop(256)(Image.open(f).convert('RGB'))).unsqueeze(0).cuda()-1
    rand=lambda x,k:torch.randn(x.shape,generator=torch.Generator(device='cuda').manual_seed(seed+k),device='cuda')
    op=net.ops['sr']
    clean=op.A(hr)
    y=clean+2*(s/1000)*rand(clean,0)
    noises=[rand(hr,j) for j in range(1,5)]
    task=NS(net=net,op=op,sd=s*.001,k='sr',s=s,y=y,noise=noises)
    ref=NS(**vars(task),hr=hr,clean=clean,seed=seed,path=f)
    return task,ref
def score(c,x):
    x=x.clamp(-1,1)
    out=metrics(c,x)
    out['clean']=float(((c.op.A(x)-c.clean)/2).square().mean().sqrt())
    assert all(math.isfinite(v) for v in out.values())
    return out
def plain(task,g=1.,deltas=False,trace=False):
    # Match the original CM4IR with the same draw. Inputs to the prior and outputs are retained only for diagnostics.
    c=NS(**vars(task),hr=task.noise[0]) # only a shape is used by the historical routine
    p=params(c,'cm',g)
    if deltas:
        assert not trace
        return old.cmcall(c,delta=True,gain=g)
    hist=[]
    state=None
    for j in range(4):
        state,u=step(c,'cm',p,j,state)
        hist.append(state)
    return hist if trace else state[0]
def spectral(c,mode='balanced',gain=1.,noise=1.,null=1.,condition=1.,trace=False):
    p=params(c,'cm',1.)
    op=c.op
    s=op.singulars()
    q=(2*c.sd)/s
    Y=op.Ut(c.y)/s
    n=len(s)
    vrow=lambda x:op.Vt(x)[:,:n]
    lift=lambda z:op.V(op.add_zeros(z)).reshape_as(c.noise[0])
    hist=[]
    for j,t in enumerate(p.ts):
        t=t.clamp(.002,80.)
        if j==0:
            z=c.noise[0]
            eps=vrow(z)
            row=Y+noise*(t*t-q*q).clamp_min(0).sqrt()*eps
            u=t*z+lift(row-t*eps)
        else:
            alpha=(.99**.5)*t/p.ts[j-1]
            native=x+null*alpha*(x-u)+.1*t*c.noise[j]
            a=vrow(x)
            z=vrow(c.noise[j])
            eps=-(.99**.5)*eps+.1*z
            w=eps if mode!='fresh' else z
            if mode in ('soft','clean'):g=gain*t/(t*t+q*q).sqrt()
            elif mode=='scalar':g=(gain*t/q.mean()).clamp_max(1)
            else:g=(gain*t/q).clamp_max(1)
            if mode=='clean':g=(gain*t/q).clamp_max(1)
            if mode=='init':u=native+lift(Y-a)
            else:
                row=a+g*(Y-a)
                if mode!='clean':
                    row=row+noise*(t*t-(q*g).square()).clamp_min(0).sqrt()*w
                u=native+lift(row-vrow(native))
        x=decode(c,u,t,condition-1)
        hist.append((x,u))
    return hist if trace else x
def measure(c,fn):
    n=len(c.net.calls);start=clock()
    x=fn()
    elapsed=clock()-start
    assert c.net.calls[n:]==[1]*4
    assert torch.isfinite(x).all()
    return x,elapsed
def devseed(tag,i,draw=0,base=61000000):
    return base+['face','bed','kod'].index(tag)*100000+i*100+draw*10
def tagkey(t,i,s,d):return f'{t}_{i}_{s}_{d}'
def cache_result(tag,idx,s,d,key,x):
    folder=CACHE/tagkey(tag,idx,s,d)
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(x.detach().cpu().clone(),folder/(key+'.pt'))
def load_result(t,i,s,d,key):
    return torch.load(CACHE/tagkey(t,i,s,d)/(key+'.pt'),map_location='cpu',weights_only=True).cuda()
def run_grid(net,out,grid,tasks,token,parity=False):
    dest=R/out;dest.mkdir(exist_ok=True)
    by={}
    for tag,i,s,d in tasks:
        seed=devseed(tag,i,d)
        path=dest/(tagkey(tag,i,s,d)+'.json')
        if path.exists():
            item=read(path);assert item['lock']==token
        else:
            c,ref=newcase(net,tag,i,s,seed)
            item=dict(lock=token,group=tag,index=i,sigma=s,draw=d,seed=seed,sha=sha(ref.path),runs={})
            for name,fn in grid.items():
                x,elapsed=measure(c,lambda:fn(c))
                extra={}
                if parity and name=='base' and (tag,i) in [('bed',14),('face',11)]:
                    y=old.cmcall(ref)
                    gap=float((y-x).square().mean().sqrt()/2)
                    assert gap<2e-5,gap
                    extra['reference_rms']=gap
                cache_result(tag,i,s,d,name,x)
                item['runs'][name]=dict(**score(ref,x),seconds=elapsed,**extra)
            save(path,item)
        print(tag,i,s, ' '.join(f"{n} {v['psnr']:.2f}/{v['lpips']:.3f}" for n,v in item['runs'].items()),flush=True)
        by.setdefault(s,[]).append(item)
    for s,items in by.items():
        print(s,[(k,round(mean(z['runs'][k]['psnr'] for z in items),3),round(mean(z['runs'][k]['lpips'] for z in items),4)) for k in grid],flush=True)
def lock_grid(file,name,tasks,grid):
    k=R/(name+'_lock.json')
    freeze(k,dict(utc=read(k)['utc'] if k.exists() else utc(),source={str(f.name):sha(f) for f in set([SRC/'core.py',SRC/'preflight.py',Path(__file__),Path(file)])},tasks=tasks,methods=list(grid)))
    return sha(k)

