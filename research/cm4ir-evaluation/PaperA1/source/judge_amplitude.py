"""Analysis for the separate small intervention, after both preceding panels were closed."""
from read_test import *
X=ROOT/'amplitude'
TAGS=['bed','cat']
NAMES=['loop','boost','delta','delta_boost','after']
PAIRS=[('boost','loop'),('delta_boost','delta'),('boost','delta_boost'),('boost','delta'),
       ('loop','delta'),('after','loop'),('after','boost'),('interaction','zero')]
def main():
    spec=load(X/'design.json')
    plan=load(X/'panel.json')
    assert plan['token']==digest(X/'design.json')
    for name,h in spec['files'].items():assert digest(ROOT/name)==h
    assert len(plan['tasks'])==128==len(list((X/'test').glob('*.json')))
    a=spec['strength'];hpanel=digest(X/'panel.json')
    info={};measurements={};trials=[];signals=[];times=defaultdict(list)
    counts=defaultdict(int)
    for t,i,s,d in plan['tasks']:
        f=X/'test'/f'{t}_{i}_{s}_{d}.json'
        z=load(f)
        assert z['lock']==hpanel and d==0
        info[f.name]=digest(f)
        r=z['runs']
        assert sorted(r)==sorted(NAMES)
        for name in NAMES:
            w=r[name]
            arr=np.array([w[k] for k in MET])
            assert np.isfinite(arr).all()
            assert abs(-10*math.log10(w['mse'])-w['psnr'])<1.e-5
            measurements[t,i,s,name]=arr
            trials.append(dict(domain=t,index=i,sigma=s,method=name,**dict(zip(MET,arr))))
        for v in z['cost'].values():
            for k in ['cm','lr']:counts[k]+=v[k]
        def ms(*args):return 1.e3*sum(z['cost'][k]['seconds'] for k in args)
        times['boost'].append(ms('denoise','loop','boost'))
        times['loop'].append(ms('denoise','loop','base'))
        times['delta'].append(ms('delta'))
        times['delta_boost'].append(ms('delta','delta_boost'))
        for name,other in [('loop','boost'),('delta','delta_boost')]:
            di=z['diagnostics'][name]
            baseline=di['before']
            power=di['energy']
            assert power>0
            ratio=di['inner']/power
            cosine=di['inner']/math.sqrt(power*di['target_energy'])
            amplitude=math.sqrt(di['target_energy']/power)
            assert abs(ratio-cosine*amplitude)<1e-10
            exact_pre=a*di['cross']+a*a*power
            actual=r[other]['mse']-r[name]['mse']
            clip_gain=baseline-r[name]['mse']
            upper=exact_pre+clip_gain
            assert clip_gain>-1.e-9 and upper-actual>-1.e-8,(f,upper,actual)
            signals.append(dict(domain=t,index=i,sigma=s,method=name,actual=actual,unclipped=exact_pre,
                 original_clip_gain=clip_gain,new_clip_gain=upper-actual,alignment=cosine,
                 rms_ratio=amplitude,multiplier=ratio,measured_oracle=1-di['cross']/(2*power),
                 projected=int(ratio>1+a/2),pre_improved=int(exact_pre<0),
                 upper=upper,certified=int(upper<0),improved=int(actual<0),leak=di['leakage'],
                 identity_error=abs(exact_pre-(a*a+2*a*(1-ratio))*power)))
    export(X/'observations.csv',trials)
    export(X/'certificates.csv',signals)
    val={}
    for name in ['loop','delta']:
        for target in ['macro','bed','cat',25,50]:
            u=[r for r in signals if r['method']==name and target in ('macro',r['domain'],r['sigma'])]
            v={k:sum(r[k] for r in u) for k in ['certified','improved','projected','pre_improved']}
            v.update(n=len(u),mean={k:float(np.mean([r[k] for r in u])) for k in ['actual','unclipped','new_clip_gain',
                'original_clip_gain','alignment','rms_ratio','multiplier','measured_oracle']},
                median={k:float(np.median([r[k] for r in u])) for k in ['alignment','rms_ratio','multiplier','measured_oracle']},
                max_forward_leak=max(r['leak'] for r in u),largest_pre_identity_error=max(r['identity_error'] for r in u))
            val[f'{name}_{target}']=v
    save(X/'diagnostics.json',val)
    save(X/'integrity.json',dict(test_hashes=info,actual_calls=dict(counts),
            ms={k:[float(t) for t in np.quantile(v,[.5,.25,.75])] for k,v in times.items()}))
    rng=np.random.default_rng(spec['seed'])
    n=spec['n']
    idx={t:rng.integers(0,n,size=(spec['draws'],n)) for t in TAGS}
    rows=[];effects={}
    for phase in (0,25,50):
        by={}
        for t in TAGS:
            ids=sorted(plan['accepted'][t])
            for name in NAMES:
                x=np.stack([np.mean([measurements[t,i,s,name] for s in ([phase] if phase else [25,50])],axis=0) for i in ids])
                by[t,name]=x
                if not phase:
                    rows.extend([dict(domain=t,index=i,method=name,**dict(zip(MET,q))) for i,q in zip(ids,x)])
            by[t,'interaction']=by[t,'boost']-by[t,'loop']-by[t,'delta_boost']+by[t,'delta']
            by[t,'zero']=np.zeros_like(x)
        for name,c in PAIRS:
            res={}
            for t in TAGS:
                diff=by[t,name]-by[t,c]
                res[t]=np.stack([diff[:,j][idx[t]].mean(1) for j in range(3)],axis=1)
            for target in ['macro']+TAGS:
                tt=TAGS if target=='macro' else [target]
                boot=np.mean([res[t] for t in tt],axis=0)
                limit=np.quantile(boot,[.025,.975],axis=0)
                x=np.vstack([by[t,name] for t in tt])
                y=np.vstack([by[t,c] for t in tt])
                v=x-y
                fields={k:[float(v[:,j].mean())]+(limit[:,j].tolist() if j<3 else []) for j,k in enumerate(MET)}
                effects[f'{phase}_{target}_{name}-vs-{c}']=dict(result=dict(zip(MET,x.mean(0))),control=dict(zip(MET,y.mean(0))),
                     diff=fields,images=len(v),wins=int((v[:,0]>0).sum()),both=int(((v[:,0]>0)&(v[:,1]<0)).sum()),
                     min_psnr=float(v[:,0].min()),max_psnr=float(v[:,0].max()))
    export(X/'image_means.csv',rows)
    save(X/'effects.json',effects)
    main=effects['0_macro_boost-vs-loop']
    p=main['diff']['psnr'];l=main['diff']['lpips']
    flag=dict(practical=p[0]>=spec['psnr'],positive=p[1]>0,lpips=l[2]<spec['lpips'])
    save(X/'primary.json',dict(joint=all(flag.values()),rules=flag,summary=main))
    print('Amplitude replication',flag,p,l)
    for name,r in PAIRS:
        e=effects[f'0_macro_{name}-vs-{r}']
        print(name,r,e['wins'],e['both'],*[round(e['diff'][k][0],6) for k in MET[:3]])
    for m in ['loop','delta']:
        g=val[m+'_macro']
        print(m,g['certified'],g['improved'],g['pre_improved'],g['median'])
if __name__=='__main__':main()
