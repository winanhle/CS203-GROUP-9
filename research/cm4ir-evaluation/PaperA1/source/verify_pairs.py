"""Independent paired bootstrap using resampling counts and log-MSE differences.
All fields are computed directly from scored JSONs without using the summary routines.
"""
import numpy as np
import json,math
from pathlib import Path
from collections import defaultdict
P=Path(__file__).resolve().parents[1]
def get(p):return json.loads(p.read_text(encoding='utf8'))
def run(folder,out,tags,ref,seed,name='loop'):
    e=get(out/'primary.json')
    vals=defaultdict(list)
    for f in sorted(folder.glob('*.json')):
        z=get(f)
        a=z['runs'][name]
        b=z['runs'][ref]
        vals[z['group'],z['index'],z['sigma']].append([10*math.log10(b['mse']/a['mse']),a['lpips']-b['lpips']])
    keys=sorted({(t,i) for t,i,s in vals})
    assert len(keys)==64
    v={k:np.mean([np.mean(vals[k+(s,)],axis=0) for s in [25,50]],axis=0) for k in keys}
    sims=np.zeros((20000,2),dtype=float)
    rng=np.random.default_rng(seed)
    strat=np.zeros(2)
    means={}
    for t in tags:
        a=np.stack([v[t0,i] for t0,i in keys if t0==t])
        n=len(a)
        b=rng.integers(0,n,size=(20000,n))
        idx=b+np.arange(20000)[:,None]*n
        counts=np.bincount(idx.ravel(),minlength=n*20000).reshape(20000,n)
        assert (counts.sum(1)==n).all()
        sims+=counts@a/(n*len(tags))
        strat+=a.mean(0)/len(tags)
        means[t]=a.mean(0).tolist()
    check=np.vstack([strat,np.quantile(sims,[.025,.975],axis=0)]).T
    err={}
    for j,m in enumerate(['psnr','lpips']):
        err[m]=float(np.abs(check[j]-e['summary']['diff'][m]).max())
        assert err[m]<(1e-5 if j==0 else 1e-12)
    rec=np.stack(list(v.values()))
    wins=int((rec[:,0]>0).sum())
    both=int(((rec[:,0]>0)&(rec[:,1]<0)).sum())
    assert wins==e['summary']['wins'] and both==e['summary']['both']
    def ordered(i,rev=False):
        return [dict(domain=k[0],idx=k[1],psnr=float(v[k][0]),lpips=float(v[k][1]))
            for k in sorted(v,key=lambda k:v[k][i],reverse=rev)[:5]]
    observed=dict(method=name,reference=ref,domain_means=means,
        paired_stratified_mean_and_intervals=check.tolist(),largest_abs_error_vs_report=err,
        sensitivity_equal_weight_per_image=rec.mean(0).tolist(),sensitivity_median_per_image=np.median(rec,axis=0).tolist(),
        psnr_wins=wins,both_wins=both,lpips_wins=int((rec[:,1]<0).sum()),
        worst_psnr=ordered(0),worst_lpips=ordered(1,True))
    (out/'pair_audit.json').write_text(json.dumps(observed,indent=1,allow_nan=False),encoding='utf8')
    print(ref,'max absolute differences for point & intervals',err,'wins both',both)
if __name__=='__main__':
    run(P/'records/test',P/'analysis',['bed','cat','face'],'native',300172)
    run(P/'followup/matched',P/'followup',['bed','cat'],'plain3',120306)
    run(P/'amplitude/test',P/'amplitude',['bed','cat'],'loop',903013,'boost')
