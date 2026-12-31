"""Run the prospective, local development study with restartable case files."""
from core import *
from preflight import check_ops
from datetime import datetime,timezone
DIRECTIONS=['plus','minus','orth','random','residual','matched']
DOSES=[.25,.05,.50]
def plan():
    for s in [50,25]:
        for t,idx in PANEL.items():
            for i in idx[1:]:
                for draw in range(2 if i==idx[1] and s==50 else 1):
                    for k in ['sr','blur']:
                        for m in ['cm','pnp']:
                            yield t,i,k,s,draw,m
def name(a):return '_'.join(map(str,a))
def rms(x):return x.double().square().mean().sqrt()
def directions(c,x):
    unit=lambda r:r.double()/rms(r)
    u=unit(c.e)
    q=c.orthseed.double()
    q=unit(q-u*(u*q).mean())
    r=unit(c.op.A(x)-c.y)
    a=(r*u).mean()
    matched=a*u+(1-a*a).clamp_min(0).sqrt()*q
    assert abs(float((matched*u).mean()-a))<1e-10
    return dict(zip(DIRECTIONS,[u,-u,q,unit(c.rand),r,matched]))
def decomp(c,x,ref):
    # Signed network coordinates mapped to unit intensity. All means per HR element.
    d=(x-ref)/2; b=(ref-c.hr)/2
    if c.k=='sr':
        # Orthonormalize the measured basis once. Avoid treating SVD roundoff as a null direction.
        v=c.net.basis
        dr=v.T@d@v; br=v.T@b@v
        dr=v@dr@v.T; br=v@br@v.T
    else: dr=d;br=b
    def terms(z,a):return [2*(a.double()*z).mean(),z.double().square().mean()]
    z=torch.stack(terms(d,b)+terms(dr,br)+terms(d-dr,b-br)).tolist()
    assert abs(z[0]-z[2]-z[4])<2e-7 and abs(z[1]-z[3]-z[5])<2e-7
    return dict(zip(('interaction','energy','row_int','row_energy','null_int','null_energy'),z))
def score(c,x):
    return dict(**metrics(c,x),mse=float(rms(x-c.hr)**2/4),clean_rmse=float(rms(c.op.A(x)-c.clean)/2))
def case(net,a,pick,token):
    t,i,k,s,draw,m=a
    c=obs(net,t,i,k,s,draw)
    g=pick[cell(k,s,m)]['scalar']
    pre=len(net.calls)
    start=clock()
    p,states,inputs=base(c,m,g)
    base_s=clock()-start
    ref=states[-1][0]
    anchor=score(c,ref)
    rows=[]; zero=[]
    for j in [1,3]:
        dirs=directions(c,states[j-1][0])
        if i==PANEL[t][1] and draw==0:
            state=states[j-1]
            for h in range(j,4):
                state,_=step(c,m,p,h,state,torch.zeros_like(c.y) if h==j else None)
            err=float((state[0]-ref).abs().max())
            zero.append(err)
            assert err<1e-6,('zero replay',a,j,err)
        for dose in DOSES:
            for label,d in dirs.items():
                dy=(d*(2*c.sd*dose)).float()
                assert abs(float(rms(dy)/2)-dose*c.sd)<1e-8
                state=states[j-1]; values=[]
                st=clock()
                for h in range(j,4):
                    state,u=step(c,m,p,h,state,dy if h==j else None)
                    values.append((h,u,state[0]))
                elapsed=clock()-st
                x=state[0]
                trace={f'{z}{h+1}':decomp(c,obj,baseline) for h,u,out in values for z,obj,baseline in
                       [('in',u,inputs[h]),('out',out,states[h][0])]}
                result=score(c,x)
                err=result['mse']-anchor['mse']-trace['out4']['interaction']-trace['out4']['energy']
                assert abs(err)<1e-8,err
                rows.append(dict(stage=j+1,dose=dose,direction=label,seconds=elapsed,nfe_suffix=4-j,
                    dose_rms=float(rms(dy)/2),effective_rms=float(rms(c.e+dy)/2),trace=trace,**result))
            assert abs(rows[-1]['effective_rms']-rows[-2]['effective_rms'])<1.e-7
    nfe=len(net.calls)-pre
    assert nfe==76+2*len(zero) and all(n==1 for n in net.calls[pre:])
    return dict(case=list(a),lock=token,seed=c.seed,scalar=g,anchor=anchor,base_seconds=base_s,nfe=nfe,
                zero_check=zero,rows=rows,wall_seconds=clock()-start)
@torch.inference_mode()
def main():
    env=read(R/'environment.json')
    assert assets()==env['assets'] and str(torch.__version__)==env['torch']
    sel=read(R/'selection.json')
    assert len(sel['native_parity'])==24 and max(v['rms'] for v in sel['native_parity'].values())<1e-5
    assert all(sha(R/'tune'/f)==h for f,h in sel['tune_hashes'].items())
    files=['PROTOCOL.md','source/core.py','source/preflight.py','source/experiment.py','records/environment.json',
           'records/operators.json','records/selection.json','records/bench.json']
    hashes={f:sha(ROOT/f) for f in files}
    assert hashes['source/core.py']==env['core'] and hashes['source/preflight.py']==env['preflight']
    cases=list(plan())
    assert len(cases)==84
    lock=R/'lock.json'
    freeze(lock,dict(cases=cases,hashes=hashes,doses=DOSES,directions=DIRECTIONS,batch=1,
        utc=read(lock)['utc'] if lock.exists() else datetime.now(timezone.utc).isoformat()))
    token=sha(lock)
    print('Frozen',token,flush=True)
    net=setup()
    check_ops(net)
    net.basis=torch.linalg.qr(net.ops['sr'].V_small[:,:64].double().cpu()).Q.cuda().float()
    dest=R/'cases';dest.mkdir(exist_ok=True)
    for n,a in enumerate(cases,1):
        path=dest/(name(a)+'.json')
        if path.exists():
            oldrow=read(path)
            assert oldrow['lock']==token and oldrow['case']==list(a) and len(oldrow['rows'])==36
            continue
        switch(net,a[0])
        result=case(net,a,sel['picks'],token)
        json.dumps(result,allow_nan=False)
        save(path,result)
        print(f"{n:03}/84 {name(a)} {result['wall_seconds']:.2f}s {result['nfe']} NFE",flush=True)
    print('Done',flush=True)
if __name__=='__main__':main()
