"""CPU analysis of complete paired designs. All averages are by image first."""
from pathlib import Path
import json,hashlib,math,sys
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parents[1]
R=P/'records'
O=P/'analysis'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
def save(p,a):p.write_text(json.dumps(a,indent=1,allow_nan=False),encoding='utf-8')
def contrast(values):return (values[0]+values[3]-values[1]-values[2])/2
def extract(lab,case,key,q):
    t,i,k,s,d,m=case
    a,b=q['initial'],q['final']
    for x in [a,b]:
        assert abs(contrast(x['mse'])-x['C'])<1e-12
        assert abs(x['odd']+x['even']-x['C'])<1e-9
        assert abs(x['odd'])<=4*math.sqrt(x['carry']*x['direct'])+1e-12
    assert abs(a['odd']-sum(q['terms'].values()))<2e-6
    assert math.sqrt(a['interaction'])<2e-6 and q['closure']<2e-6
    for j,r in enumerate(q['scores']):
        assert abs(r['psnr']+10*math.log10(b['mse'][j]))<1e-5
    if key=='matched' and m=='cm' and k=='sr':
        assert abs(a['C']-q['identity_slope']*.63665407896)<1e-7
    metrics={name:contrast([z[name] for z in q['scores']]) for name in ['psnr','ssim','lpips','clean_rmse']}
    return dict(split=lab,domain=t,image=t+str(i),op=k,sigma=s,draw=d,solver=m,test=key,
        inputC=a['C']*1e6,C=b['C']*1e6,odd=b['odd']*1e6,even=b['even']*1e6,
        posterior=q['terms']['posterior']*1e6,other=(sum(q['terms'].values())-q['terms']['posterior'])*1e6,
        correct=int(a['C']*b['C']>0),slope=q.get('third_gain',0),
        cosine=a['odd']/(4*math.sqrt(a['carry']*a['direct'])) if a['carry'] else 0,
        shared_mse=1e6*(b['mse'][0]+b['mse'][3])/2,cross_mse=1e6*(b['mse'][1]+b['mse'][2])/2,
        direct_rms=a['direct']**.5,prefix_rms=a['carry']**.5,**metrics)
def samples(domains,n,seed):
    rng=np.random.default_rng(seed)
    return np.column_stack([rng.choice(np.flatnonzero(domains==t),(n,(domains==t).sum())) for t in sorted(set(domains))])
def summarise(a,seed=59017,n=20000):
    out={}
    for idx,g in a.groupby(['op','solver','test']):
        g=g.sort_values('image')
        ix=samples(g.domain.to_numpy(),n,seed)
        v=g.select_dtypes(include='number').drop(columns=['sigma'],errors='ignore')
        z={'n':len(v)}
        for f in v:
            x=v[f].to_numpy()
            z[f]=[float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975]).tolist()]
        z['positive']=int((v.C>0).sum())
        z['negative']=int((v.C<0).sum())
        z['loo_C']=[float(y) for y in [((v.C.sum()-v.C)/(len(v)-1)).min(),((v.C.sum()-v.C)/(len(v)-1)).max()]]
        out['_'.join(idx)]=z
    return out
def inputs(split):
    lock=R/(split+'_lock.json')
    l=read(lock)
    token=sha(lock)
    files={};rows=[]; nf=0;seconds=0;parity=[];closure=[]
    for f,digest in l['files'].items():assert sha(P/f)==digest,f
    for case in l['cases']:
        fn='_'.join(map(str,case))+'.json'
        p=R/split/fn
        v=read(p)
        assert v['lock']==token and v['case']==case and fn not in files
        files[fn]=sha(p)
        nf+=v['nfe'];seconds+=v['seconds']
        if 'parity' in v:parity.append(v['parity'])
        for key in ['shared','matched','mute','flip','lower','higher']:
            if key in v:
                rows.append(extract(split,case,key,v[key]))
                closure.append(v[key]['closure'])
    assert set(files)==set(p.name for p in (R/split).glob('*.json'))
    assert max(parity,default=0)<2e-5 and max(closure)<2e-6
    if split=='dev':assert len(parity)==6 and nf==1176 and len(rows)==144 and len(files)==72
    a=pd.DataFrame(rows)
    assert np.isfinite(a.select_dtypes(include='number')).all().all()
    audit=dict(token=token,cases=len(files),crossings=len(rows),nfe=nf,seconds=seconds,parity=parity,
               closure=max(closure),hashes=files)
    return a,audit
def analyze(split):
    a,audit=inputs(split)
    O.mkdir(exist_ok=True)
    a.to_csv(O/(split+'_cases.csv'),index=False)
    g=a.drop(columns=['draw']).groupby(['domain','image','op','solver','test'],as_index=False).mean(numeric_only=True)
    g.to_csv(O/(split+'_images.csv'),index=False)
    stats=summarise(g)
    save(O/(split+'_summary.json'),stats)
    save(O/(split+'_audit.json'),audit)
    print({k:v for k,v in audit.items() if k!='hashes'})
    for k,v in stats.items():
        print(k,*[round(v[name][0],4) for name in ['inputC','C','odd','even','psnr','lpips','correct']],v['positive'],'positive')
    return g,stats,audit
if __name__=='__main__':analyze(sys.argv[1] if len(sys.argv)>1 else 'dev')

