"""Exploratory two-reading diagnostic. No new image IDs, no effect on main endpoints."""
from full import HOME,P,sha,read,torch,check_assets,data_maps,make_case,make_net,set_prior,NS,bridge,official_delta,freeze,utc
from core import params,decode,old
from math import sqrt
import json,os,hashlib
D=HOME/'interaction'
offset={('cat',25):[0.,.3,0.,0.],('cat',50):[.1,.1,0.,0.],
        ('bed',25):[0.,.5,.1,0.],('bed',50):[0.,.3,.05,.1]}
def measurements(c,ref):
    op=c.op
    a=c.y
    b=ref.clean+2*c.sd*torch.randn(a.shape,generator=torch.Generator(device='cuda').manual_seed(ref.seed+5),device='cuda')
    return [a,b]
def solve(c,ys,tag,key,validate):
    op=c.op;s=op.singulars();n=len(s)
    lift=lambda z:op.V(op.add_zeros(z)).view_as(c.noise[0])
    row=lambda x:op.Vt(x)[:,:n]
    M=[op.Ut(y)/s for y in ys]
    ts=params(c,'cm',1.).ts
    g=(ts[3]*s/(2*c.sd)).clamp(max=1.)
    def conventional(u,j):
        t=ts[j]
        scal=old.cma.get_scalings_for_boundary_condition(t)
        sk,o,ci=[old.cma.append_dims(v,u.ndim) for v in scal]
        et=c.net.model(ci*u,250*torch.log((1+offset[(tag,c.s)][j])*t+1.e-44))
        return (sk*u+o*et).clamp(-1,1)
    def update(x,u,j,y):
        ap=op.A_pinv_add_eta(op.A(x.flatten(1))-y.flatten(1),eta=0.).view_as(x)
        return x-ap+.1*ts[j]*c.noise[j]+(ts[j]*sqrt(.99))*((x-u)/ts[j-1])
    xx=[];uu=[];a=[]
    for i,y in enumerate(ys):
        cx=NS(**{**vars(c),'y':y})
        if key=='loop':
            # Endpoint intentionally absent. The target argument is ignored by loop mode.
            hist=bridge(cx,y,mode='loop',trace=True)
            x,u=hist[1]
            a.append(row(x))
            h=x+(sqrt(.99)*ts[3]/ts[2])*(x-u)+.1*ts[3]*c.noise[3]
        else:
            u=op.A_pinv_add_eta(y,eta=0.).view_as(c.noise[0])+ts[0]*c.noise[0]
            x=conventional(u,0)
            for j in [1,2]:
                u=update(x,u,j,y);x=conventional(u,j)
            a.append(row((ts[3]*sqrt(.99))*((x-u)/ts[2])))
        for j,v in enumerate(ys):
            if key=='loop':
                r=a[-1]+g*(M[j]-a[-1])
                z=h+lift(r-row(h))
                if i==j:
                    assert float((z-hist[2][1]).abs().max())<3e-6
                    out=hist[2][0]
                else:out=decode(cx,z,ts[3],0.)
            else:
                z=update(x,u,3,v);out=conventional(z,3)
                if validate and i==j==0:
                    ref=official_delta(cx,tag)
                    assert torch.equal(ref,out),float((ref-out).abs().max())
            xx.append(out);uu.append(z)
    # Half differences then convert to unit intensity.
    da=(a[0].double()-a[1].double())/4
    dm=(M[0].double()-M[1].double())/4
    gain=g.double() if key=='loop' else torch.ones_like(g,dtype=torch.double)
    f=(1-gain)*gain if key=='loop' else gain
    predicted=float((4*f*da*dm).sum()/xx[0].numel())
    bound=float(4*f.max()*da.norm()*dm.norm()/xx[0].numel())
    return uu,xx,predicted,bound
def audit(u,x,p,b,ref):
    def col(h):
        return [float(((v.double()-ref.double())/2).square().mean()) for v in h]
    a=col(u);d=col(x)
    realized=.5*(a[0]+a[3]-a[1]-a[2])
    assert abs(p)<=b+1e-12 and abs(p-realized)<1e-6,(realized,p,b)
    return dict(input=a,output=d,predicted=p,bound=b,actual=realized)
@torch.inference_mode()
def main():
    design=read(HOME/'design.json');assert check_assets()==design['assets']
    src={(e['group'],e['index']):e for e in design['records'] if e['status']=='additional' and e['sigma']==25}
    ids={t:sorted([i for u,i in src if t==u],key=lambda i:hashlib.sha256(f'cross-v1-{t}-{i}'.encode()).hexdigest())[:16] for t in ['cat','bed']}
    f=D/'plan.json'
    freeze(f,dict(utc=read(f)['utc'] if f.exists() else utc(),code=sha(HOME/'code/crossover.py'),
       ids=ids,design=sha(HOME/'design.json'),draw=7,other=5,
       question='Does A1 reduce the absolute last-read interaction vs offset CM4IR before and after the last CM? Test both scales. No endpoint, no fit. Exploratory follow-up.'))
    tab=data_maps();net=make_net()
    for t in ['cat','bed']:
        set_prior(net,t)
        for i in ids[t]:
            for s in [25,50]:
                dest=D/f'{t}_{i}_{s}.json'
                if dest.is_file():
                    assert read(dest)['lock']==sha(f);continue
                c,ref=make_case(net,tab,src[t,i],s,7)
                ys=measurements(c,ref)
                records={k:audit(*solve(c,ys,t,k,i==ids[t][0]),ref.hr) for k in ['delta','loop']}
                tmp=dest.with_suffix('.tmp')
                tmp.write_bytes(json.dumps(dict(lock=sha(f),domain=t,index=i,sigma=s,seed=ref.seed,**records),indent=1).encode())
                os.replace(tmp,dest)
            print(t,i,flush=True)
    print('INTERACTION COMPLETE',flush=True)
if __name__=='__main__':main()

