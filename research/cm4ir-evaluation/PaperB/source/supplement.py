"""Exploratory decomposition and an independent array-free check of the primary contrast."""
import csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
from itertools import product
from statistics import fmean as avg
P=Path(__file__).resolve().parents[1]
R=P/'records'
O=P/'analysis'
def primary_check():
    pairs=defaultdict(list)
    for p in (R/'cases').glob('*.json'):
        z=json.loads(p.read_text())
        t,i,k,s,d,m=z['case']
        if s!=50:continue
        w={(r['stage'],r['direction']):r['mse'] for r in z['rows'] if r['dose']==.25}
        early,late=[10*math.log10(w[j,'plus']/w[j,'minus']) for j in (2,4)]
        pairs[t+str(i),k,m].append(late-early)
    expected={r['identity']:float(r['I']) for r in csv.DictReader((O/'primary_images.csv').open())}
    result={i:avg([avg(pairs[i,k,'cm'])-avg(pairs[i,k,'pnp']) for k in ('sr','blur')]) for i in expected}
    discrepancy=max(abs(v-expected[i]) for i,v in result.items())
    assert discrepancy<3e-5
    # Exact distribution for the frozen three-by-three stratified bootstrap (19,683 tuples).
    vectors=[[result[k] for k in sorted(result) if k.startswith(t)] for t in ('bed','kod','face')]
    draws=[[avg(combo) for combo in product(v,repeat=3)] for v in vectors]
    boot=sorted(avg(combo) for combo in product(*draws))
    assert len(boot)==19683
    def inverse(q):return boot[math.ceil(q*len(boot))-1]
    return dict(direct_mse_mean=avg(result.values()),max_image_gap_db=discrepancy,
                enumerated_percentiles_db=[inverse(.025),inverse(.975)],enumerated_tuples=len(boot),
                min_image=min(result,key=result.get),max_image=max(result,key=result.get),
                by_domain={k:avg(v) for k,v in zip(['bed','kod','face'],vectors)})
def response():
    import numpy as np
    import pandas as pd
    x=pd.read_csv(O/'observations.csv')
    v=x[(x.noise==50)&(x.dose==.25)]
    rows=[]
    for (i,k,m,j,d),z in v.groupby(['identity','operator','solver','stage','draw']):
        w=z.set_index('direction')
        a,b=w.loc['plus'],w.loc['minus']
        q=a.mse-b.mse
        first=np.mean([np.sqrt(r.input_energy) for r in (a,b)])
        row=dict(identity=i,operator=k,solver=m,stage=j,first_rms=first,output_rms=np.mean([np.sqrt(r.energy) for r in (a,b)]),
                 output_gain=(a.gain+b.gain)/2,measurement_gain=first/.0125,contrast=a.mse-b.mse,
                 signed=a.interaction-b.interaction,quadratic=a.energy-b.energy,
                 null_share=(a.null_fraction+b.null_fraction)/2,db_per_input_rms=(b.psnr-a.psnr)/first,
                 signed_response=q/(2*first),dpsnr=b.psnr-a.psnr,dlpips=b.lpips-a.lpips,
                 dssim=b.ssim-a.ssim,dclean=b.clean_rmse-a.clean_rmse,
                 dminus=b.d_psnr,dplus=a.d_psnr,drandom=w.loc['random'].d_psnr,dorth=w.loc['orth'].d_psnr,
                 dres=w.loc['residual'].d_psnr,dmatch=w.loc['matched'].d_psnr)
        rows.append(row)
    t=pd.DataFrame(rows).groupby(['identity','operator','solver','stage']).mean()
    t.to_csv(O/'exploratory_by_image.csv')
    y=t.groupby(['operator','solver','stage']).mean()
    y.to_csv(O/'exploratory.csv')
    print(y[['first_rms','output_gain','signed','quadratic','null_share','dpsnr','dlpips','dminus','dplus']].round(7).to_string())
    # Measured direction controls can still differ in the first state even with matched observation energy.
    r=v[v.direction.isin(['matched','residual'])].copy()
    r['initial_rms']=np.sqrt(r.input_energy)
    g=r.groupby(['identity','operator','solver','stage','direction'])[['initial_rms','gain','d_psnr','d_lpips']].mean()
    g.groupby(['operator','solver','stage','direction']).mean().to_csv(O/'matched.csv')
    return {f'{k}_{m}_{j}':u.to_dict() for (k,m,j),u in y.iterrows()}
if __name__=='__main__':
    check=primary_check()
    print(check)
    (O/'supplement.json').write_text(json.dumps(dict(cross_check=check,response=response()),indent=2,allow_nan=False))

