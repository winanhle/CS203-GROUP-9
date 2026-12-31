"""Limited release of positions in the archived CelebA-HQ reserve. Run once per lock."""
from cross import *
from scipy.fft import dctn
from readout import analyze
import cross
def digest(a):return hashlib.sha256(a).hexdigest()
def inputs():
    src=sources()
    for f in ['CONFIRMATION.md','source/confirm.py','source/readout.py','source/decision.py','records/dev_lock.json',
              'analysis/dev_summary.json','analysis/dev_audit.json']:
        src['files'][f]=sha(ROOT/f)
    for name,h in read(R/'dev_lock.json')['files'].items():assert sha(ROOT/name)==h
    assert read(ROOT/'analysis/dev_audit.json')['hashes']=={p.name:sha(p) for p in (R/'dev').glob('*.json')}
    v=read(ROOT/'analysis/dev_summary.json')['sr_cm_shared']
    assert v['n']==9 and v['C'][2]<0 and v['psnr'][0]>=.05 and v['psnr'][1]>0
    path=old.faces/'manifest.json'
    meta=read(path)
    assert len(meta)==300 and len({x['rgb'] for x in meta})==300
    assert meta[:70]==read(old.out/'lock.json')['images']
    assert meta[70:86]==read(B/'research/RESULTS/selective_calibration/protocol.json')['images']
    order=sorted(range(86,300),key=lambda i:digest(f'paperB-pair-v1-{i}'.encode()))
    l=R/'release_plan.json'
    freeze(l,dict(utc=read(l)['utc'] if l.exists() else utc(),**src,manifest=sha(path),order=order,
                  target=32,prior=list(range(86)),development_gate=dict(C=v['C'],D=v['psnr'])))
    return meta,read(l),sha(l)
def image_path(meta,i):
    assert Path(meta[i]['name']).name==meta[i]['name']
    return old.faces/meta[i]['name']
def fingerprints(path):
    im=CenterCrop(256)(Image.open(path).convert('RGB'))
    x=np.array(im.convert('L').resize((32,32),Image.Resampling.BILINEAR),dtype=float)
    ac=dctn(x,norm='ortho')[:8,:8].reshape(-1)[1:]
    return digest(im.tobytes()),int(''.join(str(int(y)) for y in (ac>np.median(ac))),2)
def release(meta,plan,code):
    l=R/'confirm_lock.json'
    if l.exists():
        assert read(l)['plan']==code
        return read(l)
    existing=[]
    for i in plan['prior']:
        f=fingerprints(image_path(meta,i));assert f[0]==meta[i]['rgb'];existing.append(f)
    for t in ['bed','kod']:
        for i in PANEL[t]:existing.append(fingerprints(old.imgfile(t,i)))
    selected=[];review=[]
    for i in plan['order']:
        flag=R/'release'/f'face_{i}.json'
        freeze(flag,dict(utc=read(flag)['utc'] if flag.exists() else utc(),index=i,plan=code,rgb=meta[i]['rgb']))
        path=image_path(meta,i);rgb,fp=fingerprints(path)
        assert rgb==meta[i]['rgb']
        distance=min((fp^x[1]).bit_count() for x in existing)
        keep=distance>6 and all(rgb!=x[0] for x in existing)
        review.append(dict(index=i,flag=sha(flag),rgb=rgb,sha=sha(path),keep=keep,distance=distance))
        if keep:
            selected.append(i);existing.append((rgb,fp))
        if len(selected)==32:break
    assert len(selected)==32
    cases=[['face',i,k,50,d,m] for i in selected for d in range(1+int(i in selected[:4]))
          for k,m in [('sr','cm'),('sr','pnp'),('sr','dp'),('blur','cm')]]
    freeze(l,dict(utc=utc(),files=plan['files'],plan=code,review=review,selected=selected,cases=cases))
    return read(l)
def extra(c,shared_inputs,feedback,p):
    # Reverse only the measured half-difference of inherited feedback.
    v=project(c.op,c.k,(feedback[0]-feedback[1])*.5)
    ins=[x+(-1 if i<2 else 1)*v for i,x in enumerate(shared_inputs)]
    outs=[den(c,'cm',p,3,x) for x in ins]
    h=(ins[0]-ins[2])/2
    return evaluate(c,ins,outs,{'posterior':torch.zeros_like(h),'reassigned':h})
def controlled(a,b,m):
    record=(a.k=='sr' and m=='cm')
    past=[];ins=[]
    if record:
        def capture(c,m,p,j,state,v=None):
            o,u=advance(c,m,p,j,state,v)
            if j==2 and v is None:
                past.append((p.ts[3].clamp(.002,80.)*.99**.5)*((o[0]-u)/p.ts[2]))
            if j==3 and v is None:ins.append(u)
            return o,u
        cross.advance=capture
    try:res=crossing(a,b,m,match=(a.k=='sr' and m!='dp'))
    finally:cross.advance=advance
    if record:
        assert len(past)==2 and len(ins)==4
        pre=len(a.net.calls)
        q=extra(a,ins,past,settings(a,m))
        assert abs(res['shared']['initial']['C']+q['initial']['C'])<1e-6
        assert a.net.calls[pre:]==[1]*4
        res.update(flip=q,nfe=res['nfe']+4)
    return res
@torch.inference_mode()
def main():
    meta,plan,code=inputs()
    print('Pre-release plan',code,flush=True)
    net=initnet()
    check_ops(net)
    lock=release(meta,plan,code)
    token=sha(R/'confirm_lock.json')
    print('Cohort lock',token,flush=True)
    dst=R/'confirm';dst.mkdir(exist_ok=True)
    h={a['index']:a['sha'] for a in lock['review'] if a['keep']}
    switch(net,'face')
    for j,case in enumerate(lock['cases']):
        _,i,k,s,d,m=case
        dest=dst/(label(case)+'.json')
        if dest.exists():
            assert read(dest)['lock']==token
            continue
        start=clock()
        path=image_path(meta,i)
        assert sha(path)==h[i]
        seed=41000000+100*i+10*d
        a,b=make(net,path,k,s,seed)
        res=controlled(a,b,m)
        save(dest,dict(lock=token,case=case,seed=seed,seconds=clock()-start,**res))
        print(j+1,len(lock['cases']),label(case),res['nfe'],flush=True)
    from decision import main as decide
    decide()
if __name__=='__main__':main()
