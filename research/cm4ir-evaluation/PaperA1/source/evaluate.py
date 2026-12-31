"""Locked comparison on single images. No fit, outcome-dependent search or early stopping."""
from panel import *
from bridge import bridge
from correct import aux_net,rectify,lr_target,diagnose
from unittest.mock import patch
import random
import shutil

def official_delta(c,tag):
    # Code-release default deltas_injection_type=0 and Table 5 coefficients.
    args={('cat',25):[0.,.3,0.,0.],('cat',50):[.1,.1,0.,0.],
          ('bed',25):[0.,.5,.1,0.],('bed',50):[0.,.3,.05,.1]}
    delta=args[(tag,c.s)]
    iN,gamma=(400,.7) if c.s==25 else (250,.2)
    x=c.op.A_pinv_add_eta(c.y,eta=0.).view_as(c.noise[0])
    stream=iter(c.noise)
    conf=NS(sampling=NS(T_sampling=4))
    with patch.object(old.cma,'tqdm',iter),patch('torch.randn_like',lambda a:next(stream)):
        return old.cma.cm4ir_restoration(x,c.net.model,c.op,c.y,2*c.sd,c.net.betas,.1,delta,0,gamma,iN,0,None,conf)[0].cuda()

def last_only(c,state):
    p=params(c,'cm',1.)
    x,u=state
    t=p.ts[-1]
    bp=c.op.A_pinv_add_eta(c.op.A(x)-c.y,eta=0.).view_as(x)
    term=t*(.99**.5)*((x-u)/p.ts[2])
    carry=term+(-1.)*project(c.op,'sr',term)
    return decode(c,x-1.*bp+(t*.1)*c.noise[3]+carry,t,0.)

def timed(c,fn,ncm,nd,shape=()):
    pre=len(c.net.calls)
    aux=len(c.net.aux)
    start=clock()
    result=fn()
    elapsed=clock()-start
    assert c.net.calls[pre:]==[1]*ncm
    assert c.net.aux[aux:]==[shape]*nd,(c.net.aux[aux:],nd)
    return result,elapsed
def dp_four(c):
    ctx=NS(**vars(c),a=c.op.At(c.y).reshape_as(c.noise[0]),dim=64,hr=c.noise[0])
    return old.dpir(ctx,4)

def scalar_reusing_prefix(c,history):
    ts=params(c,'cm',1.).ts
    skip=3 if c.s==25 else 1
    def prior(u,t,j):
        if j<skip:
            assert torch.equal(u,history[j][1])
            return history[j][0]
        return decode(c,u,t,0.)
    return split_restore(c.y,c.op,c.sd*2,ts,c.noise,prior,rule='scalar')
def run_item(c,ref,tag,i,d,lock,entry,cfg):
    key=tagkey(tag,i,c.s,d)
    runs={}
    images={}
    def record(name,x,seconds,n,dr=0,lr=0):
        m=score(ref,x)
        err=((x.clamp(-1,1)-ref.hr)/2).double()
        pr=project(c.op,'sr',err.float()).double()
        row=float(pr.square().mean())
        full=float(err.square().mean())
        null=float((err-pr).square().mean())
        assert abs(row+null-full)<5e-7 and abs(-10*math.log10(full)-m['psnr'])<1e-5
        runs[name]=dict(**m,seconds=seconds,cm=n,dr=dr,lr=lr,mse=full,row=row,null=null)
        images[name]=x
    # Counterbalance the two four-call runs by deterministic hash. Both are resident.
    def native():
        nonlocal states
        states,t=timed(c,lambda:plain(c,trace=True),4,0)
        record('native',states[-1][0],t,4)
    def method():
        nonlocal hist
        hist,t=timed(c,lambda:solve(c,trace=True),4,0)
        record('split',hist[-1][0],t,4)
    states=hist=None
    first=int(hash_bytes(key.encode())[:6],16)%2
    for fn in ((native,method) if first==0 else (method,native)):fn()
    need=1 if c.s==25 else 3
    scalar,t=timed(c,lambda:scalar_reusing_prefix(c,hist),need,0)
    record('scalar',scalar,t,need)
    if c.s==25:
        x,t=timed(c,lambda:last_only(c,states[2]),1,0)
        record('late',x,t,1)
    if tag in ('bed','cat'):
        x,t=timed(c,lambda:official_delta(c,tag),4,0)
        record('delta',x,t,4)
    dr,t=timed(c,lambda:dp_four(c),0,4,(1,4,256,256))
    record('dp4',dr,t,0,dr=4)
    z,tz=timed(c,lambda:lr_target(c),0,1,(1,4,64,64))
    diagnostics={}
    for key0 in ['native','split']:
        x=images[key0]
        diagnostics[key0]=diagnose(ref,x,z)
        corrected,t=timed(c,lambda:rectify(c,x,z,cfg['post']),0,0)
        record(key0+'_post',corrected,t,0)
    for label,mode in cfg['modes'].items():
        out,t=timed(c,lambda:bridge(c,z,mode=mode,weight=0.,take=cfg['take']),3,0)
        record(label+'_raw',out,t,3)
        corrected,tr=timed(c,lambda:rectify(c,out,z,cfg['post']),0,0)
        record(label,corrected,tr,0)
    # No aggregate uses the cached tensors. They allow later visual examples without another forward pass.
    if tag!='face':
        for name,x in images.items():
            if name in ['native','split','split_post','dp4','anchor','pre','delta','loop']:
                cache_result(tag,i,c.s,d,'eval_'+name,x)
    return dict(lock=lock,group=tag,index=i,sigma=c.s,draw=d,seed=ref.seed,sha=entry['sha'],first=first,
                runs=runs,diagnostics=diagnostics,lr_seconds=tz,peak_bytes=torch.cuda.max_memory_allocated())
def make_net():
    net=setup()
    net.dr=aux_net()
    net.aux=[]
    net.dr.register_forward_pre_hook(lambda m,v:net.aux.append(tuple(v[0].shape)))
    return net
def preflight(net):
    # Reference checks and timing warm-up use only development data.
    audit={}
    for s in [25,50]:
        c,ref=newcase(net,'bed',14,s,devseed('bed',14))
        a=plain(c,trace=True)
        b=old.cmcall(ref)
        err=float((a[-1][0]-b).square().mean().sqrt()/2)
        assert err<2e-5
        hist=solve(c,trace=True)
        x=hist[-1][0]
        y=load_result('bed',14,s,0,'split')
        e=float((x-y).square().mean().sqrt()/2)
        assert e<2e-5
        scalar=scalar_reusing_prefix(c,hist)
        es=float((scalar-load_result('bed',14,s,0,'scalar')).square().mean().sqrt()/2)
        assert es<2e-5
        late=last_only(c,a[2])
        f=float((late-load_result('bed',14,s,0,'prev')).square().mean().sqrt()/2)
        print('Replay RMS at',s,err,e,es,f,flush=True)
        assert f<2e-5,f
        z,cost=timed(c,lambda:lr_target(c),0,1,(1,4,64,64))
        d,cost=timed(c,lambda:dp_four(c),0,4,(1,4,256,256))
        assert torch.isfinite(z).all() and torch.isfinite(d).all()
        audit[s]=[err,e,f,es]
    print('Reference checks passed',audit,flush=True)
    return audit

@torch.inference_mode()
def main():
    cfg=read(ROOT/'settings.json')
    tab=data_maps()
    pin=R/'design_v2.json'
    deps=sorted(list(SRC.glob('*.py'))+[ROOT/'settings.json',ROOT/'TEST.md']+list((ROOT/'reuse').glob('*.json'))
              +list(R.glob('*_lock.json'))+[R/'precheck.json',DEST/'selection.json'])
    files={p.relative_to(ROOT).as_posix():sha(p) for p in deps if p.name in cfg['lock_files'] or p.suffix!='.py'}
    assert set(cfg['lock_files'])=={Path(k).name for k in files if k.endswith('.py')}
    files['CORRECTION.md']=sha(ROOT/'CORRECTION.md')
    files['records/design.json']=sha(R/'design.json')
    assert all(len(list((R/group).glob('*.json')))==12 for group in ['pilot','trial','cheap','bridge'])
    spec=dict(utc=read(pin)['utc'] if pin.exists() else utc(),files=files,assets=check_assets(),
              order={t:order(t) for t in dirs},cfg=cfg)
    freeze(pin,spec)
    token=sha(pin)
    print('Locked',token,flush=True)
    net=make_net()
    if not (R/'parity.json').exists():
        audit=preflight(net)
        freeze(R/'parity.json',dict(token=token,results=audit,utc=utc()))
    panel=release(token,tab,cfg['sizes'])
    lock=sha(R/'panel.json')
    print('Panel',lock,len(panel['tasks']),flush=True)
    look={(v['group'],v['index']):v for v in panel['review'] if v['keep']}
    dest=R/'test';dest.mkdir(exist_ok=True)
    for j,(tag,i,s,d) in enumerate(panel['tasks']):
        path=dest/(tagkey(tag,i,s,d)+'.json')
        if path.exists():
            assert read(path)['lock']==lock
            continue
        set_prior(net,tag)
        entry=look[(tag,i)]
        c,ref=make_case(net,tab,entry,s,d)
        torch.cuda.reset_peak_memory_stats()
        item=run_item(c,ref,tag,i,d,lock,entry,cfg)
        save(path,item)
        print(j+1,tag,i,s,d,'stored',flush=True)
    print('Scored all frozen cases',flush=True)

if __name__=='__main__':main()
