"""Rebuild one record per image and noise, then perform the prespecified paired image bootstrap."""
import csv,json,hashlib,math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'records'
A=ROOT/'analysis'
load=lambda f:json.loads(f.read_text(encoding='utf8'))
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,z):f.write_text(json.dumps(z,indent=1,allow_nan=False),encoding='utf8')
def export(f,rows):
    with f.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
MET=['psnr','lpips','ssim','clean','residual','mse','row','null']
GROUPS=['bed','cat','face']
def collect():
    spec=load(R/'design_v2.json')
    for f,h in spec['files'].items():assert digest(ROOT/f)==h,f
    panel=load(R/'panel.json')
    assert panel['token']==digest(R/'design_v2.json')
    assert len(panel['tasks'])==134
    assert set(f.name for f in (R/'test').glob('*.json'))=={'_'.join(map(str,t))+'.json' for t in panel['tasks']}
    token=digest(R/'panel.json')
    units={}
    raw=[]
    totals={name:0 for name in ('cm','dr','lr')}
    times=defaultdict(list)
    checks={}
    for t,i,s,d in panel['tasks']:
        key=f'{t}_{i}_{s}_{d}'
        f=R/'test'/(key+'.json')
        z=load(f)
        checks[f.name]=digest(f)
        assert z['lock']==token
        r=z['runs']
        for row in r.values():
            assert abs(-10*math.log10(row['mse'])-row['psnr'])<1.e-5
            for name in totals:totals[name]+=row[name]
        totals['lr']+=1
        elapsed={n:q['seconds'] for n,q in r.items() if n in ('native','split','delta','dp4')}
        for n in ['native','split']:
            elapsed[n+'_post']=elapsed[n]+z['lr_seconds']+r[n+'_post']['seconds']
        for n in ['pre','loop']:
            elapsed[n]=r[n+'_raw']['seconds']+z['lr_seconds']+r[n]['seconds']
        for n,v in elapsed.items():times[n].append(v*1000.)
        if s==50:r['late']=r['native']
        for n,q in r.items():
            assert all(math.isfinite(q[m]) for m in MET)
            v=np.array([q[m] for m in MET])
            units.setdefault((t,i,s,n),[]).append(v)
            raw.append(dict(domain=t,image=i,sigma=s,draw=d,method=n,**dict(zip(MET,v))))
    export(A/'observations.csv',raw)
    u={k:np.mean(lst,axis=0) for k,lst in units.items()}
    export(A/'image_by_noise.csv',[dict(domain=t,image=i,sigma=s,method=m,**dict(zip(MET,u[t,i,s,m]))) for t,i,s,m in sorted(u)])
    cost={k:dict(n=len(v),median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75))) for k,v in sorted(times.items())}
    save(A/'integrity.json',dict(test_hashes=checks,actual_calls=totals,median_component_sum_ms=cost))
    return spec['cfg'],panel,u
def main():
    cfg,panel,u=collect()
    rng=np.random.default_rng(cfg['seed'])
    samples={}
    for t in GROUPS:
        n=cfg['sizes'][t]
        samples[t]=rng.integers(0,n,size=(cfg['B'],n))
    out={}
    by_image=[]
    matrices={}
    for phase in [0,25,50]:
        for t in GROUPS:
            ids=sorted(panel['accepted'][t])
            names=sorted({m for g,i,s,m in u if g==t})
            for name in names:
                a=np.array([np.mean([u[t,i,s,name] for s in ([phase] if phase else [25,50])],axis=0) for i in ids])
                matrices[phase,t,name]=a
                if phase==0:
                    for i,v in zip(ids,a):by_image.append(dict(domain=t,image=i,method=name,**dict(zip(MET,v))))
    export(A/'image_means.csv',by_image)
    methods=sorted({k[2] for k in matrices})
    pairs=[(m,'native') for m in methods]+[('loop',m) for m in methods if m not in ('native','loop')]+[
        ('split','late'),('split','scalar'),('split','delta'),('split','dp4'),('split_post','native_post'),('pre','pre_raw'),('split_post','split')]
    def interval(point,b):
        return [float(point),*np.quantile(b,[.025,.975]).tolist()]
    for phase in [0,25,50]:
        cache={}
        for t in GROUPS:
            for name in methods:
                a=matrices.get((phase,t,name))
                if a is None:continue
                cache[t,name]=np.column_stack([a[:,j][samples[t]].mean(axis=1) for j in range(3)])
        for name,ref in pairs:
            domains=[t for t in GROUPS if (t,name) in cache and (t,ref) in cache]
            for group in domains+['macro']:
                tags=domains if group=='macro' else [group]
                z=[matrices[phase,t,name] for t in tags]
                y=[matrices[phase,t,ref] for t in tags]
                v=np.concatenate([a-b for a,b in zip(z,y)])
                avg=lambda a:np.mean([b.mean(0) for b in a],axis=0)
                change=avg(z)-avg(y)
                bs=np.mean([cache[t,name]-cache[t,ref] for t in tags],axis=0)
                prefix=f'{phase}_{group}_{name}-vs-{ref}'
                out[prefix]=dict(domains=tags,images=len(v),wins=int(np.sum(v[:,0]>0)),both=int(((v[:,0]>0)&(v[:,1]<0)).sum()),
                    result=dict(zip(MET,avg(z))),control=dict(zip(MET,avg(y))),
                    diff={m:(interval(change[j],bs[:,j]) if j<3 else [float(change[j])]) for j,m in enumerate(MET)},
                    min_psnr=float(v[:,0].min()),max_psnr=float(v[:,0].max()))
    save(A/'effects.json',out)
    e=out['0_macro_loop-vs-native']
    p=e['diff']['psnr'];l=e['diff']['lpips']
    decisions=dict(practical=p[0]>=cfg['margin_psnr'],positive=p[1]>0,lpips=l[2]<cfg['margin_lpips'])
    save(A/'primary.json',dict(joint=all(decisions.values()),rules=decisions,summary=e))
    print('Primary',decisions,p,l)
    for m in ['native','split','loop','dp4','pre','late','native_post','split_post','delta','scalar']:
        q=out['0_macro_'+m+'-vs-native']
        print(m,q['images'],q['wins'],*(round(q['diff'][x][0],5) for x in MET[:3]))
if __name__=='__main__':main()
