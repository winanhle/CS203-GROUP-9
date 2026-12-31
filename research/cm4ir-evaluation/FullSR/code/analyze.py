"""Recompute all principal contrasts on CPU. Only NumPy is needed. No model calls."""
import argparse,csv,hashlib,json
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1]
P=R.parent/'PaperA1'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
D=('cat','bed')
M=('psnr','lpips','ssim','mse','row','null','clean','residual')
K=('loop','delta','dp4','raw','bicubic','lrdr','loop_fixed','loop_cell','loop_adapt','delta_fixed','delta_cell','delta_adapt')
pairs=[('loop','delta'),('loop','dp4'),('loop','raw'),('loop','lrdr'),('loop','bicubic'),
       ('raw','delta'),('dp4','delta')]
for b in ('loop','delta'):
    pairs+=[(b+'_'+h,b) for h in ('adapt','fixed','cell')]
    pairs+=[(b+'_adapt',b+'_cell'),(b+'_adapt',b+'_fixed'),(b+'_cell',b+'_fixed')]
pairs+=[('loop_adapt','delta_adapt'),('loop_cell','delta_cell'),('loop_fixed','delta_fixed')]
def save(p,z):p.write_bytes((json.dumps(z,indent=1,allow_nan=False)+'\n').encode())
def csvout(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(preview):
    d=read(R/'design.json'); token=sha(R/'design.json')
    for root,key in [(R,'files'),(P,'source')]:
        for k,v in d[key].items():assert sha(root/k)==v,k
    keys=set();hist={};rgb=set();allrows={};scores=[];checks={};cal=read(R/'calibration.json')
    assert len(d['records'])==1200
    for e in d['records']:
        t,i,s=e['group'],e['index'],e['sigma'];key=t,i,s
        assert key not in keys and t in D and s in (25,50) and 0<=i<300
        keys.add(key)
        if s==25:rgb.add(e['rgb'])
        hist[e['status']]=hist.get(e['status'],0)+1
        past='digest' in e
        p=(P if past else R)/e['record']
        if not past and preview and not p.exists():continue
        z=read(p)
        for k in ('group','index','sigma','seed','sha'):assert z[k]==e[k],(p,k)
        if past:assert sha(p)==e['digest'] and z.get('draw',0)==0
        else:
            assert z['lock']==token and z['status']==e['status']
            if z['example']:
                example=R/'examples'/(p.stem+'.npz')
                if example.exists():assert sha(example)==z['example']
                else:
                    # The compact distribution retains only the illustrations used in plots.
                    assert read(R/'omitted_visuals.json').get(example.name)==z['example']
        for a in (K[:2] if past else K):
            v=z['runs'][a]
            assert all(np.isfinite(v[m]) for m in M)
            assert abs(v['psnr']+10*np.log10(v['mse']))<2e-5 and abs(v['mse']-v['row']-v['null'])<5e-7,(p,a)
            scores.append(dict(domain=t,index=i,sigma=s,source=e['status'],method=a,**{m:v[m] for m in M}))
        allrows[key]=dict(z,status=e['status'])
        checks[p.relative_to(R.parent).as_posix()]=sha(p)
    assert len(rgb)==600 and hist==dict(first=64,matched=128,amplitude=128,historic=12,additional=868)
    assert len(cal)==256
    for r in cal:
        key=r['domain'],r['index'],r['sigma']
        assert allrows[key]['status']=='amplitude'
        assert abs(r['slope']+r['cross']/(2*r['energy']))<1e-9
    for t in D:
        if not preview:
            z=read(R/f'parity_{t}.json');assert z['lock']==token
            assert max(abs(e) for e in z['errors'].values())<.0005
    return allrows,scores,dict(lock=token,planned=hist,unique_rgb=len(rgb),files=checks)
def boot(r,n,b):
    counts=np.empty((b,n))
    for a in range(0,b,500):
        k=min(500,b-a)
        g=r.integers(n,size=(k,n))+n*np.arange(k)[:,None]
        counts[a:a+k]=np.bincount(g.ravel(),minlength=n*k).reshape(k,n)/n
    return counts
def panel(rows,kind,preview):
    fresh=kind=='new'
    methods=K if fresh else K[:2]
    tests=pairs if fresh else pairs[:1]
    rng=np.random.default_rng(30122026);B=500 if preview else 20000
    keys={t:sorted(i for tag,i,s in rows if tag==t and s==25 and (t,i,50) in rows and
              (not fresh or rows[t,i,s]['status']=='additional')) for t in D}
    if not preview:assert list(map(len,keys.values()))==([220,214] if fresh else [300,300])
    ds=[t for t in D if keys[t]]
    if not ds:return {}
    # One resampling matrix per domain, shared by every endpoint and both levels.
    draws={t:boot(rng,len(keys[t]),B) for t in ds}
    out={}
    for val,L in [('pooled',(25,50)),('25',(25,)),('50',(50,))]:
        a={}
        for t in ds:
            x=np.array([[[[rows[t,i,s]['runs'][h][m] for m in M] for h in methods] for s in L]
                       for i in keys[t]])
            a[t]=x.mean(axis=1)
        for scope in ds+['macro']:
            groups=ds if scope=='macro' else [scope]
            mean=np.mean([a[t].mean(axis=0) for t in groups],axis=0)
            box=dict(n=sum(len(keys[t]) for t in groups),
                     levels=L,means={k:dict(zip(M,line)) for k,line in zip(methods,mean)},effects={})
            for x,y in tests:
                ix=methods.index(x);iy=methods.index(y)
                diff={t:a[t][:,ix]-a[t][:,iy] for t in groups}
                joined=np.vstack(list(diff.values()))
                # All image counts, quantiles and worst images are unweighted.
                ids=[f'{t}_{i}' for t in groups for i in keys[t]]
                d=mean[ix]-mean[iy]
                sim=sum(draws[t]@diff[t][:,:3] for t in groups)/len(groups)
                ci=np.percentile(sim,[2.5,97.5],axis=0)
                ps=joined[:,0];lp=joined[:,1]
                o=dict(avg=dict(zip(M,d)),ci=dict(zip(M[:3],ci.T.tolist())),
                   win=[int((ps>0).sum()),int((lp<0).sum()),int(((ps>0)&(lp<0)).sum()),int(((ps<0)&(lp>0)).sum())],
                   ps_q=np.percentile(ps,[0,5,50,95,100]).tolist(),lp_q=np.percentile(lp,[0,5,50,95,100]).tolist(),
                   worst_ps=ids[np.argmin(ps)],worst_lp=ids[np.argmax(lp)],best_ps=ids[np.argmax(ps)])
                box['effects'][x+'-'+y]=o
            out[scope+'_'+val]=box
    return out
def diagnostics(rows):
    diag=[];cost=[];summaries={}
    for (t,i,s),z in rows.items():
        if z['status']!='additional':continue
        for k in ('loop','delta'):
            a=z['diagnostics'][k];E,C,B=a['energy'],a['cross'],a['before']
            assert E>0 and B>0 and a['leakage']<1.e-4
            root=-C/(2*E)
            d=dict(domain=t,index=i,sigma=s,method=k,energy=E,before=B,cross=C,leak=a['leakage'],
                   optimum=root,adaptive=a['adaptive'],cell=a['cell'],weight=E/B)
            for label,g in [('base',0.),('fixed',.15),('cell',a['cell']),('adapt',a['adaptive']),('oracle',float(np.clip(root,-.25,.50)))]:
                risk=B+g*C+g*g*E
                d[label+'_rel']=risk/B-1
                d[label+'_regret']=(g-root)**2*E/B
                assert abs(risk-(B-E*root**2+(g-root)**2*E))<1e-14
                if label!='oracle':
                    m=z['runs'][k if label=='base' else k+'_'+label]['mse']
                    assert m-risk<2e-8,(k,i,s,m-risk)
                    d[label+'_clip']=risk-m
            d['reversal']=float((d['adapt_rel']<0)!=(z['runs'][k+'_adapt']['mse']<z['runs'][k]['mse']))
            d['cellreversal']=float((d['adapt_rel']<d['cell_rel'])!=(z['runs'][k+'_adapt']['mse']<z['runs'][k+'_cell']['mse']))
            d['clipbound']=float(a['adaptive'] in (-.25,.5))
            diag.append(d)
        c={k:v['seconds']*1000 for k,v in z['cost'].items()}
        lt=sum(c[h] for h in ('dr','loop','post'))
        cost.append(dict(domain=t,index=i,sigma=s,first=z['order'][0],loop=lt,delta=c['delta'],dp4=c['dp4'],
                         loop_adapt=lt+c['loop_q']+c['moments']+c['loop_gain'],
                         delta_adapt=c['delta']+c['delta_q']+c['moments']+c['delta_gain'],peak=z['peak']))
    for k in ('loop','delta'):
        for dom in ('macro','cat','bed'):
            for s in (0,25,50):
                data=[r for r in diag if r['method']==k and (not s or r['sigma']==s) and (dom=='macro' or dom==r['domain'])]
                if not data:continue
                f=lambda h:np.array([r[h] for r in data])
                w=np.array([1/sum(q['domain']==r['domain'] for q in data) for r in data]);w/=w.sum()
                d={h:w@f(h) for h in list(data[0])[4:]}
                d.update(n=len(data),wrong=int((f('optimum')<0).sum()),max_leak=float(f('leak').max()),
                         diff_clip=int(f('reversal').sum()),diff_cell=int(f('cellreversal').sum()),
                         at_bound=int(f('clipbound').sum()),opt_q=np.percentile(f('optimum'),[5,50,95]).tolist(),
                         gain_q=np.percentile(f('adaptive'),[5,50,95]).tolist(),
                         pooled_opt=(w@(f('weight')*f('optimum')))/(w@f('weight')))
                summaries[f'{k}_{dom}_{s}']=d
    timing={}
    for key in ('both','loop','delta'):
        entries=[r for r in cost if key=='both' or r['first']==key]
        if entries:timing[key]={k:np.percentile([r[k] for r in entries],[25,50,75,100]).tolist() for k in list(entries[0])[4:]}
    return diag,cost,summaries,timing
def main(preview=False):
    dest=R/('preview' if preview else 'tables');dest.mkdir(exist_ok=True)
    rows,sc,info=load(preview)
    print(len(rows),'records')
    diag,cost,summary,tm=diagnostics(rows)
    p={k:panel(rows,k,preview) for k in ('full','new')}
    if not preview:assert len(diag)==1736 and len(cost)==868 and len(sc)==11200
    save(dest/'integrity.json',info);save(dest/'effects.json',p)
    save(dest/'mechanism.json',summary);save(dest/'runtime.json',tm)
    csvout(dest/'scores.csv',sc);csvout(dest/'diagnostics.csv',diag);csvout(dest/'timing.csv',cost)
    for name,q in p.items():
        print(name,q['macro_pooled']['n'])
        for k in ('loop-delta','loop_adapt-loop_cell','loop_cell-loop','loop-dp4'):
            if k in q['macro_pooled']['effects']:
                v=q['macro_pooled']['effects'][k]
                print(k,*[np.round([v['avg'][m]]+v['ci'][m],6) for m in M[:2]],v['win'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--preview',action='store_true')
    main(a.parse_args().preview)

