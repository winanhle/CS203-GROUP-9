"""A paired read crossover for the final step of three four-call solvers."""
from core import *
from preflight import check_ops
from datetime import datetime,timezone
from copy import copy
SRC=ROOT/'source'
PICK=read(ROOT/'reuse/selection.json')['picks']
def utc():return datetime.now(timezone.utc).isoformat()
def label(case):return '_'.join(map(str,case))
def ms(x):return float(x.double().square().mean())
def inner(x,y):return float((x.double()*y).mean())
def rms0(x):return ms(x)**.5
def trace_id(tag,i,draw):
    return 31000000+['bed','kod','face'].index(tag)*100000+i*100+10*draw
def cohort():
    return [[t,i,k,50,d,m] for t,ids in PANEL.items() for i in ids[1:] for d in range(1+(i==ids[1]))
            for k in ['sr','blur'] for m in ['cm','pnp','dp']]
def initnet():
    net=setup()
    dr=old.UNetRes(in_nc=4,out_nc=3,nc=[64,128,256,512],nb=4,act_mode='R',downsample_mode='strideconv',upsample_mode='convtranspose')
    dr.load_state_dict(torch.load(old.dp/'model_zoo/drunet_color.pth',map_location='cpu',weights_only=True))
    net.dr=dr.eval().cuda()
    net.dr.register_forward_pre_hook(lambda mod,inputs:net.calls.append(len(inputs[0])))
    return net
def make(net,path,k,s,seed):
    hr=2*ToTensor()(CenterCrop(256)(Image.open(path).convert('RGB'))).unsqueeze(0).cuda()-1
    def rand(x,j):return torch.randn(x.shape,generator=torch.Generator(device='cuda').manual_seed(seed+j),device='cuda')
    op=net.ops[k]
    clean=op.A(hr)
    c=NS(net=net,hr=hr,path=path,op=op,clean=clean,sd=s*.001,k=k,s=s,seed=seed,dim=64 if k=='sr' else 256,
        noise=[rand(hr,j) for j in range(1,5)],init=torch.zeros_like(hr))
    pair=[]
    for j in (0,5):
        a=copy(c)
        a.e=rand(clean,j)*(2*c.sd)
        a.y=clean+a.e
        a.a=op.At(a.y).view_as(hr)
        pair.append(a)
    return pair
def settings(c,m):
    if m!='dp':return params(c,m,PICK[cell(c.k,c.s,m)]['scalar'])
    rs,ss=old.pnp.get_rho_sigma(c.sd,4,49,max(c.sd*255,4 if c.k=='sr' else 0))
    return NS(lam=list(map(float,rs)),sig=list(map(float,ss)))
def den(c,m,p,j,u):
    if m=='dp':
        h=old.aug((u+1)/2,j)
        h=c.net.dr(torch.cat([h,torch.full_like(h[:,:1],p.sig[j])],1))
        a=2*old.aug(h,8-j if j in (3,5) else j)-1
        return a.clamp(-1,1) if j==3 else a
    return decode(c,u,p.ts[j].clamp(.002,80.),p.deltas[j])
def advance(c,m,p,j,state,v=None):
    if v is None and m!='dp':return step(c,m,p,j,state)
    op=c.op
    if m=='dp':
        if j==0:
            x=c.y.view(1,3,c.dim,c.dim)
            if c.k=='sr':x=F.interpolate(x,size=256,mode='bicubic',align_corners=False)
        else:x=state[0]
        u=op.AtA_add_eta_inv(c.a+p.lam[j]*x,eta=p.lam[j]).view_as(x)
        if v is not None:u=u+v
        return (den(c,m,p,j,u),),u
    t=p.ts[j].clamp(.002,80.)
    if m=='cm':
        x,prev=state
        bp=op.A_pinv_add_eta(op.A(x)-c.y,eta=p.zeta).reshape_as(x)
        u=x-p.g*bp+(t*.1)*c.noise[j]+(t*(.99**.5))*((x-prev)/p.ts[j-1])+v
        return (den(c,m,p,j,u),u),u
    x,b,X,U=state
    lam=p.lam[j]
    z=op.AtA_add_eta_inv(c.a+lam*(X-U),eta=lam).reshape_as(x)+v
    u=z+U+c.noise[j]*t[0]
    a=den(c,m,p,j,u)
    h=U+(z-a)
    return (a,h,a+p.mu[j]*(a-x),h+p.mu[j]*(h-b)),u
def prefix(c,m,p):
    state=None
    for j in range(2):state,_=advance(c,m,p,j,state)
    return state
def carry(c,m,p,d,v,dx=None,du=None):
    # Half-differences in signed network units. dx,du are differences in extrapolated ADMM states.
    op=c.op
    if m=='cm':
        kappa=float(p.ts[3].clamp(.002,80.)*.99**.5/p.ts[2])
        return dict(posterior=d-p.g*op.A_pinv_add_eta(op.A(d),eta=p.zeta).reshape_as(d),
                    feedback=kappa*(d-v))
    l=p.lam[3]
    def prox(h):return op.AtA_add_eta_inv(l*h,eta=l).reshape_as(h)
    if m=='dp':return dict(posterior=prox(d))
    return dict(posterior=prox(dx),dual=du-prox(du))
def quad(xs,ref):
    aa,ab,ba,bb=[(x.double()-ref.double())/2 for x in xs]
    e=(aa+ab+ba+bb)/4
    h=(aa+ab-ba-bb)/4
    b=(aa-ab+ba-bb)/4
    w=(aa-ab-ba+bb)/4
    risk=[ms(x) for x in [aa,ab,ba,bb]]
    mixed=(risk[0]-risk[1]-risk[2]+risk[3])/2
    odd,even=4*inner(h,b),4*inner(e,w)
    assert abs(mixed-odd-even)<1e-9
    return dict(mse=risk,C=mixed,odd=odd,even=even,carry=ms(h),direct=ms(b),interaction=ms(w),center=ms(e)),h,b
def evaluate(c,inputs,outputs,parts):
    A,h,b=quad(inputs,c.hr)
    Z,hz,bz=quad(outputs,c.hr)
    assert A['interaction']**.5<2e-6
    mismatch=rms0(sum(parts.values()).double()/2-h)
    assert mismatch<2e-6,mismatch
    pieces={k:2*inner(v,b) for k,v in parts.items()}
    scores=[]
    for x in outputs:
        y=metrics(c,x)
        y.pop('residual')
        y['clean_rmse']=rms0((c.op.A(x)-c.clean)/2)
        scores.append(y)
    return dict(initial=A,final=Z,terms=pieces,closure=mismatch,scores=scores)
def raw(c,m,p):
    return old.cmcall(c,gain=p.g) if m=='cm' else old.dpir(c,4) if m=='dp' else native(c,m)
def crossing(a,b,m,match=True,parity=False):
    p=settings(a,m)
    start=len(a.net.calls)
    pre=prefix(a,m,p)
    results={}
    if m=='cm':results['params']=[p.g,float(p.ts[3].clamp(.002,80.)*.99**.5/p.ts[2]),p.zeta]
    else:results['params']=list(map(float,p.lam))
    for controlled in ([False,True] if match else [False]):
        if controlled:
            axis=a.op.A_pinv_add_eta(a.y-b.y,eta=0. if a.k=='sr' else .01).reshape_as(a.hr)
            v=axis*(.025/rms0(axis))
            sides=[(a,v),(a,-v)]
        else:sides=[(a,None),(b,None)]
        tri=[]; inputs=[];outputs=[]
        for i,(l,vl) in enumerate(sides):
            s,u=advance(l,m,p,2,pre if i==0 or controlled else prefix(b,m,p),vl)
            tri.append((s,u))
            for r,vr in sides:
                o,z=advance(r,m,p,3,s,vr)
                inputs.append(z);outputs.append(o[0])
        d=(tri[0][0][0]-tri[1][0][0])/2
        dv=(tri[0][1]-tri[1][1])/2
        extra=[(tri[0][0][i]-tri[1][0][i])/2 for i in (2,3)] if m=='pnp' else []
        parts=carry(a,m,p,d,dv,*extra)
        q=evaluate(a,inputs,outputs,parts)
        q['third_gain']=inner(d,dv)/ms(dv)
        if controlled:
            assert abs(rms0(dv)/2-.0125)<2e-6 and abs(q['initial']['direct']**.5-.0125)<2e-6
            # Exact counterfactual if the final feedback or dual contribution were frozen at its midpoint.
            q['identity_slope']=4*ms(dv/2)*(q['third_gain']-1)
        results['matched' if controlled else 'shared']=q
        if not controlled and parity:
            ref=raw(a,m,p)
            z=rms0((ref-outputs[0])/2)
            assert z<2e-5,(m,z)
            results['parity']=z
    calls=a.net.calls[start:]
    assert len(calls)==10+6*int(match)+4*int(parity) and set(calls)=={1}
    results['nfe']=len(calls)
    return results
def sources():
    env=read(ROOT/'reuse/environment.json')
    assert str(torch.__version__)==env['torch'] and env['assets']==assets()
    refs=[SRC/f for f in ['core.py','preflight.py','cross.py']]+[ROOT/'DEVELOPMENT.md',ROOT/'reuse/selection.json',ROOT/'reuse/environment.json']
    assert sha(SRC/'core.py')==env['core'] and sha(SRC/'preflight.py')==env['preflight']
    other=[old.dp/'model_zoo/drunet_color.pth',old.dp/'models/network_unet.py',old.dp/'utils/utils_pnp.py',old.cmfile]
    x={str(f.relative_to(B).as_posix()) if f.is_relative_to(B) else f.name:sha(f) for f in other}
    orig=read(old.base/'lock.json')['files']
    for f in other:
        if str(f) in orig:assert orig[str(f)]==sha(f)
    return dict(files={f.relative_to(ROOT).as_posix():sha(f) for f in refs},additional=x)
def run_case(net,dest,token,a,path,seed,match=True,parity=False):
    loc=dest/(label(a)+'.json')
    if loc.exists():
        assert read(loc)['lock']==token
        return
    start=clock()
    switch(net,a[0])
    l,r=make(net,path,a[2],a[3],seed)
    obj=crossing(l,r,a[-1],match=match,parity=parity)
    res=dict(lock=token,case=a,seed=seed,seconds=clock()-start,**obj)
    save(loc,res)
    print(loc.stem,obj['nfe'],round(res['seconds'],2),flush=True)
@torch.inference_mode()
def main():
    lock=R/'dev_lock.json'
    plan=cohort()
    freeze(lock,dict(utc=read(lock)['utc'] if lock.exists() else utc(),cases=plan,**sources()))
    token=sha(lock)
    print('Frozen',token,flush=True)
    net=initnet()
    check_ops(net)
    dest=R/'dev';dest.mkdir(exist_ok=True)
    for j,a in enumerate(plan):
        t,i,k,s,d,m=a
        run_case(net,dest,token,a,old.imgfile(t,i),trace_id(t,i,d),parity=j<6)
if __name__=='__main__':main()

