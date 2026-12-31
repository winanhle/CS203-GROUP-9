"""Independent data reduction, diagnostic identities and sensitivity to image weighting."""
import csv,math,statistics as st
from collections import defaultdict
from pathlib import Path
import json
T=Path(__file__).resolve().parents[1]/'tables'
def table(k):
    with (T/(k+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
a=table('scores')
read=lambda k:json.loads((T/(k+'.json')).read_bytes())
master=read('effects')
out={}
for panel in ('new','full'):
    vals={}
    for r in a:
        if panel=='new' and r['source']!='additional':continue
        if r['method'] in ('loop','delta'):vals[r['domain'],int(r['index']),int(r['sigma']),r['method']]=r
    for t in ('cat','bed'):
        ids=sorted(i for g,i,s,k in vals if g==t and s==25 and k=='loop')
        for j in (25,50):
            b=[float(vals[t,i,j,'delta']['mse']) for i in ids]
            p=[float(vals[t,i,j,'loop']['mse']) for i in ids]
            u=[x/y-1 for x,y in zip(p,b)]
            db=[-10*math.log10(1+v) for v in u]
            m=st.mean(b);v=st.mean(u)
            cov=st.mean([(x-m)*(y-v) for x,y in zip(b,u)])
            total=st.mean(p)-st.mean(b)
            arithmetic=-10*math.log10(st.mean(p)/m)
            assert abs(total-m*v-cov)<1e-12
            z=master[panel][f'{t}_{j}']['effects']['loop-delta']['avg']
            assert abs(st.mean(db)-z['psnr'])<2e-5 and abs(total-z['mse'])<1e-11
            out[f'{panel}_{t}_{j}']=dict(fraction=v,mean_db=st.mean(db),aggregate_db=arithmetic,
                          cov=cov*1e6,main=m*v*1e6,total=total*1e6)
    # Give each image its two-scale mean. Recompute the domain-weighted means from plain CSV.
    image={}
    for t,i,s,k in vals:
        if k!='loop' or s!=25:continue
        image[t,i]=[st.mean([float(vals[t,i,j,'loop'][v])-float(vals[t,i,j,'delta'][v]) for j in (25,50)])
                    for v in ('psnr','lpips','ssim')]
    for index,v in enumerate(('psnr','lpips','ssim')):
        means={t:st.mean(x[index] for (u,_),x in image.items() if u==t) for t in ('cat','bed')}
        n={t:sum(k==t for k,i in image) for t in means}
        mean=st.mean(means.values())
        assert abs(mean-master[panel]['macro_pooled']['effects']['loop-delta']['avg'][v])<1e-10
        loo=[mean+(means[t]-x[index])/(2*(n[t]-1)) for (t,i),x in image.items()]
        out[f'{panel}_{v}']=dict(mean=mean,loo=[min(loo),max(loo)])
    out[panel+'_spread']=[f'{t}_{i}' for t,i in sorted(image,key=lambda k:image[k][0])[:5]]
diag=table('diagnostics')
for k in ['loop','delta']:
    rows=[r for r in diag if r['method']==k]
    x=lambda j: st.mean(st.mean(float(r[j]) for r in rows if r['domain']==t) for t in ['cat','bed'])
    out[k+'_clipping']={j:1e6*x(j+'_clip') for j in ['base','fixed','cell','adapt']}
    out[k+'_energy']={j:x(j) for j in ['before','energy','cross','weight','base_regret','adapt_regret']}
    out[k+'_flags']={h:sum(float(r[h])<0 for r in rows) for h in ['adaptive','optimum','adapt_rel']}
    out[k+'_flags'].update(high=sum(float(r['adaptive'])==.5 for r in rows),low=sum(float(r['adaptive'])==-.25 for r in rows))
    for r in rows:
        w=float(r['weight']);o=float(r['optimum']);a=float(r['adaptive'])
        assert abs(float(r['adapt_rel'])-w*a*(a-2*o))<1e-10
(T/'sensitivity.json').write_bytes((json.dumps(out,indent=1)+'\n').encode())
print('Verified cell, domain and pooled contrasts, quadratic identities and single-image omission ranges.')

