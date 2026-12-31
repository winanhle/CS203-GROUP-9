"""Development-only finite-sample correlation and schedule stress."""
from cross import *
from copy import deepcopy
from readout import contrast
def record(c,u,x):
    z=metrics(c,x)
    z.pop('residual')
    return dict(**z,clean_rmse=rms0((c.op.A(x)-c.clean)/2),initial=ms((u.double()-c.hr)/2),final=ms((x.double()-c.hr)/2))
def turn(c,d,prefix_state,p,m,r,sign):
    if r==1:meas=c
    elif r==0 and sign==1:meas=d
    else:
        meas=copy(c);meas.y=c.clean+c.e*r+d.e*(sign*math.sqrt(1-r*r))
        meas.a=c.op.At(meas.y).view_as(c.hr)
    state,u=advance(meas,m,p,3,prefix_state)
    return record(c,u,state[0])
def trial(net,path,seed,m):
    start=clock();n=len(net.calls)
    pair=make(net,path,'sr',25,seed)
    p=settings(pair[0],m)
    ref=float(p.g if m=='cm' else p.lam[3])
    pre=[advance(c,m,p,2,prefix(c,m,p))[0] for c in pair]
    runs={}
    for name,scale in [('base',1.),('low',.8 if m=='cm' else .5),('high',1.2 if m=='cm' else 2.)]:
        h=deepcopy(p)
        if m=='cm':h.g*=scale
        else:h.lam[3]*=scale
        vals={}
        for r,sign in ([(1,1),(0,1),(0,-1),(.5,1),(.5,-1)] if name=='base' else [(1,1),(0,1)]):
            vals[f'{r}_{sign}']=[turn(c,pair[1-j],pre[j],h,m,r,sign) for j,c in enumerate(pair)]
        runs[name]=vals
    if m=='cm':
        vals={}
        for r in [1,0]:
            z=[]
            for j,c in enumerate(pair):
                meas=c if r else pair[1-j]
                x=pre[j][0]
                bp=c.op.A_pinv_add_eta(c.op.A(x)-meas.y,eta=p.zeta).view_as(x)
                u=x-p.g*bp+(p.ts[3].clamp(.002,80.)*.1)*c.noise[3]
                z.append(record(c,u,den(c,m,p,3,u)))
            vals[f'{r}_1']=z
        runs['mute']=vals
    for key in ['initial','final']:
        def avg(tags):return np.mean([r[key] for name in tags for r in runs['base'][name]])
        v=avg(['0.5_1','0.5_-1'])-(avg(['1_1'])+avg(['0_1','0_-1']))/2
        if key=='initial':assert abs(v)<1e-6
    calls=net.calls[n:]
    assert len(calls)==(28 if m=='cm' else 24) and set(calls)=={1}
    return dict(scalar=ref,seed=seed,nfe=len(calls),seconds=clock()-start,runs=runs)
@torch.inference_mode()
def main():
    assert len(list((R/'confirm').glob('*.json')))==144
    panel={t:ids[4:] for t,ids in old.groups.items()}
    assert panel=={'bed':[202,283],'kod':[17,22],'face':[56,67]}
    dst=R/'rotation';dst.mkdir(exist_ok=True)
    cases=[[t,i,'sr',25,0,m] for t,ids in panel.items() for i in ids for m in ['cm','pnp']]
    lock=R/'rotation_lock.json'
    code=sources()
    for f in [SRC/'rotate.py',ROOT/'ROTATION.md',SRC/'rotation_stats.py']:code['files'][f.relative_to(ROOT).as_posix()]=sha(f)
    data={t+str(i):sha(old.imgfile(t,i)) for t,ids in panel.items() for i in ids}
    assert len(set(data.values()))==6 and not set(data.values())&set(read(ROOT/'reuse/environment.json')['assets']['files'].values())
    freeze(lock,dict(utc=read(lock)['utc'] if lock.exists() else utc(),cases=cases,images=data,**code))
    token=sha(lock)
    net=setup();check_ops(net)
    for a in cases:
        dest=dst/(label(a)+'.json')
        if dest.exists():
            assert read(dest)['lock']==token
            continue
        t,i,k,s,d,m=a
        switch(net,t)
        r=trial(net,old.imgfile(t,i),trace_id(t,i,d)+20000000,m)
        save(dest,dict(lock=token,case=a,**r))
        print(label(a),r['seconds'],flush=True)
    import rotation_stats
    rotation_stats.main()
if __name__=='__main__':main()
