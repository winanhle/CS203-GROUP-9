"""Historical evidence. Read only scores for the 16 Oxford identities and 300 LSUN pairs."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import pandas as pd
B=Path(sys.argv[1])
out=Path(__file__).resolve().parents[1]/'records'
lsun=B/'outputs/SC203_CM4IR_Cat300_Reproduction'
f=B/'research/runs/feedback_transition/eval'
dig={}
def check(p):
    dig[p.relative_to(B).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
a,b=[pd.read_csv(check(lsun/k/'per_image.csv')).set_index('input_sha256').sort_index() for k in ('table5','shell_default')]
assert a.index.equals(b.index) and len(a)==a.index.nunique()==300 and (a.name==b.name).all()
assert (a.nfe==4).all() and (b.nfe==4).all()
result={'lsun':{k:dict(paper=a[k].mean(),zero=b[k].mean(),paired=(a[k]-b[k]).mean(),increased=int((a[k]>b[k]).sum())) for k in ('psnr','lpips')}}
L=[]
for p in sorted(f.glob('oxford_*.json')):
    z=json.loads(check(p).read_text())
    assert z['condition']=='oxford' and z['nfe']==4
    for v in z['records']:
        m=v['metrics'];r=v['mechanism']
        a,b=m['range0'],m['native']
        dr={k:1.e6*(a[k]-b[k]) for k in ('hr_mse','row_mse','null_mse','noise_parallel_mse','row_orthogonal_mse')}
        assert abs(dr['hr_mse']-dr['row_mse']-dr['null_mse'])<.2
        assert abs(dr['row_mse']-dr['noise_parallel_mse']-dr['row_orthogonal_mse'])<.2
        inp=-1e6*(r['input_risk_slope']+r['input_curvature'])
        assert abs(inp-r['input_row_error_removed'])<.001
        L.append(dict(identity=z['id'],sigma=v['sigma'],repeat=v['repeat'],input=inp,
                      dpsnr=a['psnr']-b['psnr'],dlpips=a['lpips']-b['lpips'],**dr))
df=pd.DataFrame(L)
assert len(df)==240 and df.identity.nunique()==16 and not df.duplicated(['identity','sigma','repeat']).any()
q=df.groupby(['identity','sigma']).mean().drop(columns='repeat')
assert len(q)==160
q['sign_agree']=(np.sign(q.input)==np.sign(q.hr_mse)).astype(int)
q['row_agree']=(np.sign(q.input)==np.sign(q.row_mse)).astype(int)
q['null_flips']=(np.sign(q.row_mse)!=np.sign(q.hr_mse)).astype(int)
q.to_csv(out/'oxford_reanalysis.csv')
u=q.groupby('sigma').mean()
print(u.round(4).to_string())
def crossing(s):
    x=s.index.to_numpy()
    y=s.to_numpy()
    j=np.where((y[:-1]<0)&(y[1:]>=0))[0]
    if len(j)!=1:return None
    i=j[0]
    return float(x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i]))
cr={}
for name in ['input','row_mse','hr_mse','dpsnr']:
    panel=q[name].unstack().to_numpy()
    if name=='dpsnr':panel=-panel
    z=crossing(pd.Series(panel.mean(0),index=u.index))
    cr[name]=z
ix=np.random.default_rng(91423).integers(0,16,(20000,16))
def roots(k):
    y=q[k].unstack().to_numpy()[ix].mean(1)
    mask=(y[:,:-1]<0)&(y[:,1:]>=0)
    assert (mask.sum(1)==1).all()
    a,b=np.arange(len(ix)),mask.argmax(1)
    x=u.index.to_numpy()
    return x[b]-y[a,b]*(x[b+1]-x[b])/(y[a,b+1]-y[a,b])
if cr['input'] and cr['hr_mse']:
    delta=roots('hr_mse')-roots('input')
    cr['output_minus_input_95']=np.quantile(delta,[.025,.975]).tolist()
result.update(oxford_crossing=cr,sign_counts={k:int(q[k].sum()) for k in ['sign_agree','row_agree','null_flips']},oxford=u.to_dict(orient='index'),source_sha256=dig)
print(result['lsun'],cr,result['sign_counts'])
(out/'lineage.json').write_text(json.dumps(result,indent=2,allow_nan=False))

