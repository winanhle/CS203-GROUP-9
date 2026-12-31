"""Fresh test of the fixed 15% Q increment, including the same intervention on the tuned comparator."""
from evaluate import *
from explore_last import finish,grid
from pathlib import Path
Y=ROOT/'amplitude'
X=ROOT/'followup'
TAGS=('bed','cat')
def register():
    pin=Y/'design.json'
    d1=read(R/'design_v2.json')
    assert check_assets()==d1['assets']
    for plan in [d1,read(X/'design.json')]:
        for k,h in plan['files'].items():assert sha(ROOT/k)==h
    files=['source/amplitude_test.py','amplitude/PROTOCOL.md','followup/primary.json','followup/effects.json',
        'followup/integrity.json','records/design_v2.json','records/panel.json','followup/design.json','followup/panel.json']
    previous=[q for p in [R,X] for q in read(p/'panel.json')['review']]
    excluded={t:sorted(set(ignore[t])|{q['index'] for q in previous if q['group']==t}) for t in dirs}
    assert [len(excluded[k]) for k in ['bed','cat','face']]==[54,48,150]
    orders={t:sorted(set(range(300))-set(excluded[t]),key=lambda i:hash_bytes(f'amplitude-test-30-{t}-{i}'.encode())) for t in TAGS}
    freeze(pin,dict(utc=read(pin)['utc'] if pin.exists() else utc(),files={f:sha(ROOT/f) for f in files},
             excluded=excluded,order=orders,primary='boost',control='loop',draws=20000,seed=903013,psnr=.01,lpips=0.,
             strength=.15,n=32))
    return sha(pin),read(pin)
def panel(tab,token,design):
    pin=Y/'panel.json'
    if pin.exists():
        v=read(pin)
        assert v['token']==token
        return v
    history=[]
    for tag,ids in design['excluded'].items():
        for i in ids:
            name,h,_=tab[tag][i]
            rgb,sig=fingerprint(dirs[tag]/name)
            assert rgb==h
            history.append((rgb,sig))
    history.extend(fingerprint(old.imgfile('kod',i)) for i in old.groups['kod'])
    review=[]
    accepted={t:[] for t in TAGS}
    for t in TAGS:
        for i in design['order'][t]:
            name,r,h=tab[t][i]
            flag=Y/'release'/f'{t}_{i}.json'
            freeze(flag,dict(utc=read(flag)['utc'] if flag.exists() else utc(),token=token,group=t,index=i,rgb=r))
            p=dirs[t]/name
            rgb,sig=fingerprint(p)
            assert rgb==r and sha(p)==h
            dist=min((s^sig).bit_count() for _,s in history)
            keep=dist>6 and all(v!=rgb for v,_ in history)
            review.append(dict(group=t,index=i,sha=h,rgb=r,dist=dist,flag=sha(flag),keep=keep))
            if keep:
                accepted[t].append(i)
                history.append((rgb,sig))
            if len(accepted[t])==design['n']:break
        assert len(accepted[t])==design['n']
    jobs=[[t,i,s,0] for t in TAGS for i in accepted[t] for s in (25,50)]
    freeze(pin,dict(utc=utc(),token=token,accepted=accepted,review=review,tasks=jobs))
    return read(pin)
def detail(op,x):
    n=len(op.singulars())
    return x-op.V(op.add_zeros(op.Vt(x)[:,:n])).view_as(x)
def check(ref,center,x,q):
    # Executed strictly after all output images have been computed.
    e=(center.double()-ref.hr.double())/2.
    v=q.double()/2.
    truth=detail(ref.op,ref.hr).double()/2.
    return dict(before=float(e.square().mean()),cross=float((2*e*v).mean()),energy=float(v.square().mean()),
        target_energy=float(truth.square().mean()),inner=float((v*truth).mean()),leakage=float((ref.op.A(q)/2).square().mean().sqrt()),
        centered_energy=float(((center.double()-x.double())/2).square().mean()))
def run(c,ref,tag,i,lock):
    runs={};cost={}
    def do(name,fn,cm=0,lr=0):
        v,t=timed(c,fn,cm,lr,(1,4,64,64) if lr else ())
        cost[name]=dict(cm=cm,lr=lr,seconds=t)
        return v
    z=do('denoise',lambda:lr_target(c),lr=1)
    funcs={'loop':(lambda:bridge(c,z,mode='loop',trace=True),3),'delta':(lambda:official_delta(c,tag),4)}
    keys=['loop','delta']
    if (ref.seed//100+c.s)%2:keys.reverse()
    values={k:do(k,*funcs[k]) for k in keys}
    hist=values['loop'];d=values['delta']
    x=hist[-1][0]
    v=do('base',lambda:rectify(c,x,z,.65))
    center=x+.65*c.op.A_pinv_add_eta(z-c.op.A(x),eta=0.).reshape_as(x)
    assert torch.equal(v,center.clamp(-1,1))
    (updated,_)=do('boost',lambda:finish(c,z,hist[:2],*grid['q_more'],cached=x))
    comparator=do('delta_boost',lambda:(d+.15*detail(c.op,d)).clamp(-1,1))
    q=detail(c.op,x)
    assert torch.equal(updated,(center+.15*q).clamp(-1,1))
    post=(v+.15*detail(c.op,v)).clamp(-1,1)
    for key,out in [('loop',v),('boost',updated),('delta',d),('delta_boost',comparator),('after',post)]:
        m=score(ref,out)
        e=(out.clamp(-1,1)-ref.hr)/2
        r=project(c.op,'sr',e)
        m.update(row=float(r.double().square().mean()),null=float((e.double()-r.double()).square().mean()),
                 mse=float(e.double().square().mean()))
        assert abs(m['mse']-m['row']-m['null'])<5e-7
        runs[key]=m
    diag={'loop':check(ref,center,x,q),'delta':check(ref,d,d,detail(c.op,d))}
    return dict(lock=lock,group=tag,index=i,sigma=c.s,seed=ref.seed,sha=sha(ref.path),runs=runs,
                cost=cost,diagnostics=diag,order=keys)
@torch.inference_mode()
def main():
    token,cfg=register()
    print('Locked',token,flush=True)
    tab=data_maps()
    net=make_net()
    pre=Y/'parity.json'
    if not pre.exists():
        c,ref=newcase(net,'bed',14,50,devseed('bed',14))
        r=run(c,ref,'bed',14,token)
        hist=read(X/'development/bed_14_50_0.json')['runs']
        err=[r['runs'][a]['psnr']-hist[b]['psnr'] for a,b in [('loop','loop'),('boost','q_more')]]
        assert max(map(abs,err))<.0001
        freeze(pre,dict(utc=utc(),token=token,offset=err))
    assert read(pre)['token']==token
    batch=panel(tab,token,cfg)
    lock=sha(Y/'panel.json')
    print('Panel',lock,len(batch['tasks']),flush=True)
    ids={(z['group'],z['index']):z for z in batch['review'] if z['keep']}
    out=Y/'test'
    out.mkdir(exist_ok=True)
    for j,(t,i,s,d) in enumerate(batch['tasks']):
        f=out/(tagkey(t,i,s,d)+'.json')
        if f.exists():
            assert read(f)['lock']==lock
            continue
        set_prior(net,t)
        c,ref=make_case(net,tab,ids[t,i],s,d)
        save(f,run(c,ref,t,i,lock))
        print(j+1,t,i,s,'stored',flush=True)
    print('All amplitude cases stored',flush=True)
if __name__=='__main__':main()
