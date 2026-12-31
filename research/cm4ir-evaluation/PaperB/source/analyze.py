"""Audit the locked case matrix and reproduce all development endpoints with CPU only."""
import json,hashlib,sys,itertools
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
R=root/'records'
read=lambda f:json.loads(f.read_text(encoding='utf8'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,a):
    f.write_text(json.dumps(a,indent=2,allow_nan=False),encoding='utf8')
def read_rows():
    lock=read(R/'lock.json')
    token=sha(R/'lock.json')
    for p,h in lock['hashes'].items():assert sha(root/p)==h,p
    selection=read(R/'selection.json')
    for f,dig in selection['tune_hashes'].items():assert sha(R/'tune'/f)==dig
    expected=set(itertools.product((2,4),lock['doses'],lock['directions']))
    assert len(expected)==36
    cases=lock['cases']
    assert len(set(map(tuple,cases)))==len(cases)==84
    paths=list((R/'cases').glob('*.json'));assert len(paths)==84, f'{len(paths)} of 84 cases. No analysis until complete.'
    hashes={}; data=[]; counts=0; sec=0; rt=[]; errors=[];zeros=[]; maxsim=0
    for a in cases:
        t,i,k,s,d,m=a
        fn='_'.join(map(str,a))+'.json'
        f=R/'cases'/fn; x=read(f)
        hashes[fn]=sha(f)
        assert x['case']==a and x['lock']==token
        assert x['scalar']==selection['picks'][f'{k}_{s}_{m}']['scalar']
        assert len(x['rows'])==36 and {(z['stage'],z['dose'],z['direction']) for z in x['rows']}==expected
        counts+=x['nfe'];sec+=x['wall_seconds']; rt.append(x['base_seconds'])
        zeros.extend(x['zero_check'])
        b=x['anchor']
        assert abs(-10*np.log10(b['mse'])-b['psnr'])<2e-5
        for r in x['rows']:
            j=r['stage']
            assert abs(r['dose_rms']-r['dose']*s/1000)<1e-8
            assert r['nfe_suffix']==5-j
            assert abs(-10*np.log10(r['mse'])-r['psnr'])<2e-5
            trace=r['trace']
            assert set(trace)=={w+str(h) for h in range(j,5) for w in ('in','out')}
            for h,v in trace.items():
                assert abs(v['interaction']-v['row_int']-v['null_int'])<2e-7
                assert abs(v['energy']-v['row_energy']-v['null_energy'])<2e-7
                assert all(np.isfinite(z) for z in v.values())
            q=trace['out4']
            errors.append(abs(q['energy']+q['interaction']-r['mse']+b['mse']))
            ini=trace['in'+str(j)]
            y={key:val for key,val in r.items() if key!='trace'}
            y.update(domain=t,identity=t+str(i),operator=k,noise=s,draw=d,solver=m,seed=x['seed'],scalar=x['scalar'],
                     input_energy=ini['energy'],gain=np.sqrt(q['energy']/ini['energy']),input_gain=np.sqrt(ini['energy'])/r['dose_rms'],
                     null_fraction=q['null_energy']/q['energy'] if q['energy'] else 0.,**q)
            for metric in ('psnr','ssim','lpips','mse','clean_rmse','residual'):
                y['base_'+metric]=b[metric];y['d_'+metric]=r[metric]-b[metric]
            for key,v in trace.items():
                y[key+'_energy']=v['energy'];y[key+'_interaction']=v['interaction']
            data.append(y)
    f=pd.DataFrame(data)
    assert len(f)==3024 and len(zeros)==48 and max(zeros)<1e-6 and counts==6480
    assert max(errors)<1e-8
    ix=['identity','draw','noise','operator','solver','stage','dose']
    w=f.pivot(index=ix,columns='direction',values='effective_rms')
    maxsim=float(abs(w['residual']-w['matched']).max())
    assert maxsim<1e-7
    assert f.groupby(['identity','draw','noise','operator']).seed.nunique().max()==1
    assert (f.groupby('identity').size().sort_values().to_numpy()==[288]*6+[432]*3).all()
    return f,dict(cases=len(cases),branches=len(f),identities=f.identity.nunique(),zero_replays=len(zeros),max_zero=max(zeros),
        nfe=counts,run_s=sec,median_anchor_s=float(np.median(rt)),max_mse_identity_error=max(errors),max_matched_rms_error=maxsim,lock_sha256=token,hashes=hashes)
# The 84 cases use 84*76 = 6384 evaluations plus 24*4 zero-check calls.
def compute(f,out):
    ids=sorted(f.identity.unique())
    assert len(ids)==9 and [s[:3] for s in ids]==['bed']*3+['fac']*3+['kod']*3
    rng=np.random.default_rng(29122026)
    ix=rng.integers(0,3,(20000,9))+np.repeat([0,3,6],3)[None,:]
    def ci(v):
        a=np.asarray(v.reindex(ids),dtype=float)
        assert a.shape==(9,) and np.isfinite(a).all()
        lo,hi=np.quantile(a[ix].mean(axis=1),[.025,.975])
        return [float(a.mean()),float(lo),float(hi)]
    keys=['identity','operator','noise','solver','stage','dose']
    # Each capture is paired before aggregation. A repeat has half the within-image weight.
    w=f.groupby(keys+['direction'])[['psnr','ssim','lpips','clean_rmse','gain','input_gain','null_fraction','d_mse','interaction','energy']].mean().unstack()
    t=pd.DataFrame(index=w.index)
    for k in w.columns.levels[0]:
        t[k+'_D']=w[k]['minus']-w[k]['plus']
        t[k+'_R']=w[k]['residual']-w[k]['matched']
    t=t.reset_index()
    t.to_csv(out/'paired_by_image.csv',index=False)
    allrows=[]
    for group,u in t.groupby(keys[1:]):
        row=dict(zip(keys[1:],group))
        for metric in [k for k in t if k not in keys]:
            for suf,b in zip(['','_lo','_hi'],ci(u.set_index('identity')[metric])):row[metric+suf]=b
        allrows.append(row)
    pd.DataFrame(allrows).to_csv(out/'contrasts.csv',index=False)
    stats={}
    for (s,dose),v in t.groupby(['noise','dose']):
        raw=v.pivot(index='identity',columns=['operator','solver','stage'],values='psnr_D')
        q=pd.DataFrame(index=raw.index)
        for k in ('sr','blur'):
            for m in ('cm','pnp'):
                for j in (2,4):q[f'{k}_{m}_{j}']=raw[k,m,j]
                q[k+'_'+m+'_T']=raw[k,m,4]-raw[k,m,2]
            q[k+'_I']=q[k+'_cm_T']-q[k+'_pnp_T']
        q['I']=(q.sr_I+q.blur_I)/2
        q['R']=v.groupby('identity').psnr_R.mean()
        res={k:ci(q[k]) for k in q}
        res['positive_I']=int((q.I>0).sum())
        res['loo_I']={i:float(q.I.drop(i).mean()) for i in ids}
        stats[f'{s}_{dose}']=res
        if (s,dose)==(50,.25):q.to_csv(out/'primary_images.csv')
    p=stats['50_0.25']
    gates=dict(primary=bool(p['I'][0]>=.1 and p['I'][1]>0 and min(p[k+'_I'][0] for k in ['sr','blur'])>0),
               residual=bool(p['R'][0]<=-.05 and p['R'][2]<0))
    gates['secondary']={k:p[k][0]>=.05 for k in ('sr_cm_4','blur_cm_4','sr_pnp_2','blur_pnp_2')}
    small=f[f.dose==.05].set_index(keys[:-1]+['direction','draw']).sort_index()
    big=f[f.dose==.5].set_index(keys[:-1]+['direction','draw']).sort_index()
    assert small.index.equals(big.index) and len(big)==1008
    pred=pd.DataFrame(dict(actual=big.d_mse,zero=0.,linear=10*small.interaction,energy=100*small.energy))
    pred['full']=pred.linear+pred.energy
    pred=pred.reset_index()
    alternatives=['zero','energy','linear','full']
    for k in alternatives:
        pred['mae_'+k]=(pred[k]-pred.actual).abs()*1e6
        pred['sign_'+k]=np.where((pred.actual==0)|(pred[k]==0),.5,(pred[k]*pred.actual>0).astype(float))
    pred.to_csv(out/'forecast.csv',index=False)
    means=pred.groupby(keys[:-1]+['direction']).mean(numeric_only=True).groupby('identity').mean()
    forecast={x:ci(means[x]) for x in means if x.startswith(('mae_','sign_'))}
    passes=[]
    for k in alternatives[:-1]:
        diff=ci(means.mae_full-means['mae_'+k])
        forecast['full_minus_'+k]=diff
        passes.append(diff[2]<0 and forecast['mae_full'][0]<=.9*forecast['mae_'+k][0])
    gates['forecast']=all(passes)
    byray=f.groupby(keys+['direction']).mean(numeric_only=True).groupby(keys[1:]+['direction']).mean(numeric_only=True)
    byray=byray.drop(columns=['draw','seed'])
    byray.to_csv(out/'responses.csv')
    return dict(contrasts=stats,gates=gates,forecast=forecast)
def main():
    f,audit=read_rows()
    out=root/'analysis';out.mkdir(exist_ok=True)
    f.to_csv(out/'observations.csv',index=False)
    stats=compute(f,out)
    write(out/'summary.json',stats)
    write(out/'audit.json',audit)
    print({k:v for k,v in audit.items() if k!='hashes'})
    print(stats['gates'],stats['contrasts']['50_0.25'],stats['forecast'])
if __name__=='__main__':main()

