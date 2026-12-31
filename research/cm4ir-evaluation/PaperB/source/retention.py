"""Post hoc analysis of existing feedback dose curves. All scale levels stay in the output."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parents[1]/'records'
base=Path(sys.argv[1])/'research/runs/feedback_transition/eval'
keys=['range0','range25','range50','range75','native']
grid=np.arange(5)/4
rows=[]
dig={}
for tag,num in [('oxford',16),('box',6),('alternate',6),('places',6)]:
    for i in range(num):
        path=base/f'{tag}_{i:02}.json'
        rec=json.loads(path.read_text())
        dig[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for a in rec['records']:
            l,q=(a['mechanism'][k] for k in ['input_risk_slope','input_curvature'])
            m=a['metrics']
            rin=l*grid+q*grid**2
            mse=np.array([m[k]['hr_mse'] for k in keys])
            pick=rin.argmin();opt=mse.argmin()
            assert all(abs(m[k]['psnr']+10*np.log10(m[k]['hr_mse']))<1e-4 for k in keys)
            rows.append(dict(panel=tag,image=rec['image'],sigma=a['sigma'],repeat=a['repeat'],
                input_pick=grid[pick],output_pick=grid[opt],same=float(opt==pick),
                regret=10*np.log10(mse[pick]/mse[opt]),native_regret=10*np.log10(mse[-1]/mse[opt]),
                input_change=(rin[0]-rin[-1])*1e6,output_change=(mse[0]-mse[-1])*1e6,
                measured_change=(m[keys[0]]['row_mse']-m['native']['row_mse'])*1e6,
                input_vs_native=10*np.log10(mse[-1]/mse[pick]),gain_remove=10*np.log10(mse[-1]/mse[0])))
f=pd.DataFrame(rows)
assert len(f)==330
f.to_csv(out/'retention_by_capture.csv',index=False)
g=f.groupby(['panel','image','sigma']).mean()
g['opposite']=((g.input_change>0)&(g.output_change<0)).astype(float)
g['reverse']=((g.input_change<0)&(g.output_change>0)).astype(float)
by=g.groupby(['panel','sigma']).mean()
by.to_csv(out/'retention_by_level.csv')
print(by[['opposite','reverse','input_change','output_change','same','regret']].round(3).to_string())
u=g.groupby(['panel','image']).mean()
assert set(u.loc['box'].index)==set(u.loc['alternate'].index) and set(u.loc['box'].index)<=set(u.loc['oxford'].index)
res={}
for tag,r in u.groupby('panel'):
    z=r[['same','regret','native_regret','input_vs_native','opposite','reverse']].to_numpy()
    idx=np.random.default_rng(582292).integers(0,len(r),(20000,len(r)))
    ci=np.quantile(z[idx].mean(1),[.025,.975],axis=0)
    res[tag]={k:[v,*c] for k,v,c in zip(['same','regret','native_regret','input_vs_native','opposite','reverse'],z.mean(0),ci.T)}
    print(tag,'match, regret, native regret, gain, two sign reversals',z.mean(0).round(4))
(out/'retention.json').write_text(json.dumps(dict(panel=res,sha256=dig),indent=1,allow_nan=False))

