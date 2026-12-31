"""New CM4IR retention curves on the *same* development cases. No change to first lock."""
from experiment import *
T=R/'transfer'
def init():
    T.mkdir(exist_ok=True)
    keys=['FOLLOWUP.md','source/transfer.py','source/core.py','source/experiment.py','records/lock.json','records/retention.json']
    p=T/'followup_lock.json'
    freeze(p,dict(hashes={k:sha(ROOT/k) for k in keys},utc=read(p)['utc'] if p.exists() else datetime.now(timezone.utc).isoformat(),
                  cases=[a for a in plan() if a[-1]=='cm'],grid=[0,.25,.5,.75,1]))
    print('Follow-up lock',sha(p),flush=True)
    return p
@torch.inference_mode()
def main():
    frozen=init()
    if '--lock-only' in sys.argv:return
    token=sha(frozen)
    assert len(list((R/'cases').glob('*.json')))==84
    assert read(R/'environment.json')['assets']==assets()
    net=setup()
    check_ops(net)
    net.basis=torch.linalg.qr(net.ops['sr'].V_small[:,:64].double().cpu()).Q.cuda().float()
    for n,a in enumerate(read(frozen)['cases'],1):
        t,i,k,s,d,m=a
        assert m=='cm'
        dst=T/(name(a)+'.json')
        if dst.exists():
            assert read(dst)['token']==token
            continue
        prev=read(R/'cases'/dst.name)
        assert prev['lock']==sha(R/'lock.json')
        switch(net,t)
        c=obs(net,t,i,k,s,d)
        st=clock(); start=len(net.calls)
        p,states,ins=base(c,m,prev['scalar'])
        u=ins[3]
        carry=(p.ts[3]*(.99**.5))*((states[2][0]-ins[2])/p.ts[2])
        def row(x):
            if k=='blur':return x
            v=net.basis
            return v@(v.T@x@v)@v.T
        measured=row(carry)
        loss=lambda h:float((h.double()/2).square().mean())
        curve=[]
        for r in [0,.25,.5,.75,1.]:
            b=u+(r-1)*measured
            pred=states[-1][0] if r==1 else decode(c,b,p.ts[-1],0)
            curve.append(dict(r=r,input_mse=loss(b-c.hr),input_row=loss(row(b-c.hr)),output_row=loss(row(pred-c.hr)),**score(c,pred)))
        assert net.calls[start:]==[1]*8
        err=abs(curve[-1]['psnr']-prev['anchor']['psnr'])
        assert err<.001,(err,a)
        assert abs((curve[-1]['input_mse']-curve[0]['input_mse'])-(curve[-1]['input_row']-curve[0]['input_row']))<1e-7
        save(dst,dict(token=token,case=a,scalar=prev['scalar'],seed=c.seed,curve=curve,nfe=8,anchor_gap=err,wall_seconds=clock()-st))
        print(n,dst.name,flush=True)
if __name__=='__main__':main()

