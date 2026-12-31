"""Secondary LSUN experiment. Maintain a separate score table and separate endpoint."""
from read_test import *
X=ROOT/'followup'
TAGS=('bed','cat')
STAT=['psnr','lpips','ssim','clean','residual','mse','row','null']
def collect():
    cfg=load(X/'plan.json')
    pin=load(X/'design.json')
    assert cfg==pin['config']
    for p,h in pin['files'].items():assert digest(ROOT/p)==h,p
    panel=load(X/'panel.json')
    assert panel['token']==digest(X/'design.json')
    lock=digest(X/'panel.json')
    assert len(panel['tasks'])==128 and len(list((X/'matched').glob('*.json')))==128
    data={};rows=[];proof=[];times=defaultdict(list)
    hashes={};calls=defaultdict(int)
    for t,i,s,d in panel['tasks']:
        assert d==0
        f=X/'matched'/f'{t}_{i}_{s}_{d}.json'
        z=load(f)
        assert z['lock']==lock and (z['group'],z['index'],z['sigma'])==(t,i,s)
        hashes[f.name]=digest(f)
        r=z['runs']
        for m in r:
            v=np.array([r[m][a] for a in STAT])
            assert np.isfinite(v).all()
            rows.append(dict(domain=t,index=i,sigma=s,method=m,**dict(zip(STAT,v))))
            data[t,i,s,m]=v
        costs=z['costs']
        for item in costs.values():
            for k in ('cm','lr'):calls[k]+=item[k]
        elapsed=lambda *keys:sum(costs[k]['seconds'] for k in keys)*1000.
        for k in ['native','delta']:
            times[k].append(elapsed(k))
            times[k+'_post'].append(elapsed(k,'lr','post_'+k))
        for k in ['plain3','loop']:
            times[k].append(elapsed(k,'lr','post_'+k))
        probe=z['loop_certificate']
        assert abs(probe['mse']-r['loop_raw']['mse'])<1e-10
        change=r['loop']['mse']-r['loop_raw']['mse']
        pred=.65*probe['cross']+.65**2*probe['change']
        assert change<pred+1.e-8
        proof.append(dict(domain=t,index=i,sigma=s,bound=pred,actual=change,corrected=int(change<0),
            certified=int(pred<0),oracle=float(np.clip(-probe['cross']/(2*probe['change']),0,1)),
            correction_leak=probe['correction_leak']))
    export(X/'observations.csv',rows)
    export(X/'correction.csv',proof)
    info=dict(test_hashes=hashes,actual_calls=dict(calls),
       ms={k:[float(a) for a in np.quantile(t,[.5,.25,.75])] for k,t in times.items()},
       n=len(proof),safe=sum(d['certified'] for d in proof),better=sum(d['corrected'] for d in proof),
       max_leak=max(d['correction_leak'] for d in proof),mean_oracle=float(np.mean([d['oracle'] for d in proof])))
    save(X/'integrity.json',info)
    return cfg,panel,data
def main():
    cfg,panel,data=collect()
    rng=np.random.default_rng(cfg['seed'])
    N=cfg['n_per_domain']
    rows={t:rng.integers(0,N,size=(cfg['draws'],N)) for t in TAGS}
    methods=sorted({k[3] for k in data})
    pairs=[('loop',m) for m in methods if m!='loop']
    pairs+=[(m,'native') for m in methods if m not in ('native','loop')]
    pairs+=[('loop_raw',m+'_raw') for m in ['plain3','common','feedback','flipped']]
    pairs+=[(m,'loop') for m in list(cfg['detail'])+cfg['variants']]
    pairs+=[(m,'delta') for m in list(cfg['detail'])+['plain3','native']]
    pairs+=[(m,'plain3') for m in list(cfg['detail'])]
    pairs+=[('local','free'),('local','norm'),('accuracy','local'),('texture','local'),('feedback','flipped')]
    assert len(set(pairs))==len(pairs)
    out={}
    by_image=[]
    for phase in [0,25,50]:
        scores={}; res={}
        for t in TAGS:
            for m in methods:
                idx=sorted(panel['accepted'][t])
                a=np.array([np.mean([data[t,i,s,m] for s in ([phase] if phase else [25,50])],axis=0) for i in idx])
                scores[t,m]=a
                res[t,m]=np.stack([a[:,j][rows[t]].mean(axis=1) for j in range(3)],axis=1)
                if not phase:
                    by_image.extend([dict(domain=t,index=i,method=m,**dict(zip(STAT,v))) for i,v in zip(idx,a)])
        for m,r in pairs:
            for tag in ('macro',*TAGS):
                groups=TAGS if tag=='macro' else (tag,)
                u=np.vstack([scores[t,m] for t in groups])
                v=np.vstack([scores[t,r] for t in groups])
                a=u-v
                bs=np.mean([res[t,m]-res[t,r] for t in groups],axis=0)
                q=np.quantile(bs,[.025,.975],axis=0)
                diff={k:[float(a[:,j].mean())]+(q[:,j].tolist() if j<3 else []) for j,k in enumerate(STAT)}
                out[f'{phase}_{tag}_{m}-vs-{r}']=dict(
                    result=dict(zip(STAT,u.mean(0))),control=dict(zip(STAT,v.mean(0))),diff=diff,
                    images=len(a),wins=int((a[:,0]>0).sum()),both=int(((a[:,0]>0)&(a[:,1]<0)).sum()),
                    min_psnr=float(a[:,0].min()),max_psnr=float(a[:,0].max()))
    export(X/'image_means.csv',by_image)
    save(X/'effects.json',out)
    e=out["0_macro_loop-vs-plain3"]
    p=e['diff']['psnr'];l=e['diff']['lpips']
    flags=dict(practical=p[0]>=cfg['psnr'],positive=p[1]>0,lpips=l[2]<cfg['lpips'])
    save(X/'primary.json',dict(joint=all(flags.values()),rules=flags,summary=e))
    print('Paired, separate LSUN test',flags,p,l)
    for ref in ['plain3','native','delta','common','feedback','flipped','native_post','delta_post','loop_raw',
                'local','accuracy','texture']:
        e=out['0_macro_loop-vs-'+ref]
        print('loop minus',ref,e['wins'],e['both'],*(round(e['diff'][k][0],6) for k in STAT[:3]))
if __name__=='__main__':main()
