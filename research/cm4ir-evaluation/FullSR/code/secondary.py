"""Supporting analyses specified after primary evaluation. NumPy only."""
from analyze import R,P,D,M,read,sha,save,csvout,boot,np
import csv,math
T=R/'tables'
def extra(rows):
    # Replay paired bootstrap with the identical sampling sequence for new contrasts.
    g=np.random.default_rng(30122026);n=20000
    meth=['loop_adapt','delta','delta_adapt','loop','loop_cell','delta_cell','loop_fixed']
    keys=['fit-CM','fit-both','fit-A1','fit-cell','noise','domain','micro','matrix','fit-fixed','both-cell']
    di={}
    for t in D:
        ids=sorted(i for u,i,s in rows if t==u and s==25)
        h=boot(g,len(ids),n)
        a=np.array([[[[rows[t,i,s]['runs'][k][m] for m in M] for s in [25,50]] for i in ids] for k in meth])
        u,v,x,z,w,y,r=a
        tests={'fit-CM':u-v,'fit-both':u-x,'fit-A1':u-z,'fit-cell':u-w,'noise':z-v,'domain':z-v,
               'micro':z-v,'matrix':z-v,'fit-fixed':u-r,'both-cell':w-y}
        for k in keys:
            b=tests[k]
            for j in ('25','50','pool'):
                c=(b[:,0]-b[:,1] if k=='noise' else b.mean(1)) if j=='pool' else b[:,0 if j=='25' else 1]
                di[t,k,j]=(c,h@c[:,:3])
    out={}
    for k in keys:
        for j in ('25','50','pool'):
            for t in ('cat','bed','macro'):
                e,l=di['cat',k,j];f,q=di['bed',k,j]
                a,b=(1,0) if t=='cat' else (0,1) if t=='bed' else (1,-1) if k=='domain' else (220/434,214/434) if k=='micro' else (.5,.5)
                d=a*e.mean(0)+b*f.mean(0);lo,hi=np.percentile(a*l+b*q,[2.5,97.5],axis=0)
                o={m:[v,lo[h],hi[h]] if h<3 else [v] for h,(m,v) in enumerate(zip(M,d))}
                if k!='domain':
                    g=e if t=='cat' else f if t=='bed' else np.vstack([e,f])
                    o['win']=[int((g[:,0]>0).sum()),int((g[:,1]<0).sum()),int(((g[:,0]>0)&(g[:,1]<0)).sum())]
                out[k+'_'+t+'_'+j]=o
    save(T/'other.json',out)
    for k in ('fit-CM_macro_pool','fit-CM_bed_50','noise_macro_pool','domain_macro_pool','micro_macro_pool','fit-both_bed_50'):
        print(k,*[np.round(out[k][m],6) for m in M[:2]],out[k].get('win'))
def faces():
    lock=R/'transfer/plan.json';a=read(lock);assert a['code']==sha(R/'code/face_control.py')
    h=read(P/'analysis/integrity.json')['test_hashes']
    rows=[]
    keys=['loop','native','pnp','dp4']
    for i in sorted(a['idx']):
        z=read(R/f'transfer/face_{i}.json')
        arc=P/f'records/test/face_{i}_50_0.json'
        assert z['plan']==sha(lock) and z['source']==sha(arc)==h[arc.name]
        u=read(arc)
        assert u['seed']==z['seed'] and u['sha']==z['sha'] and u['lock']==a['panel']
        scores=dict(u['runs'],pnp=z['pnp'])
        rows.append([[scores[k][m] for m in M[:3]] for k in keys])
    v=np.array(rows);assert len(v)==32
    h=boot(np.random.default_rng(30122026),len(v),20000)
    out=dict(means={k:x.tolist() for k,x in zip(keys,v.mean(0))})
    for j in (1,2,3):
        y=v[:,0]-v[:,j]
        out[keys[j]]=np.vstack([y.mean(0),np.percentile(h@y,[2.5,97.5],axis=0)]).T.tolist()
        out[keys[j]+'_wins']=[int((y[:,0]>0).sum()),int((y[:,1]<0).sum())]
    save(T/'face.json',out);print('Face',out['means'],out['pnp'],out['pnp_wins'])
def features(p,E,domain,s):
    sd=s/1000
    f=[math.log(max(x-2*sd**2*(1/3 if j<4 else 2/3),0)+(sd/4)**2) for j,x in enumerate(p)]
    b=float(domain=='bed');h=float(s==50);l=math.log(max(E,1e-12))
    return [b,h,b*h,l,f[0]-l,f[1]-f[0],f[2]-f[1],f[3]-f[2],f[4],f[7]-f[4]]
def controls(rows):
    stats={};cal=read(R/'calibration.json')
    for k in ('loop','delta'):
        train=[r for r in cal if r['branch']==k]
        x=np.array([features(r['moments'],r['energy'],r['domain'],r['sigma']) for r in train])
        w=np.array([r['energy']/r['mse'] for r in train]);w/=w.sum()
        truth=np.array([r['slope'] for r in train]);mean=x.mean(0);std=x.std(0)
        def fit(idx):
            z=((x-mean)/std)[:,idx];u=w@z
            a=np.linalg.solve(((z-u).T*w)@(z-u)+.1*np.eye(len(idx)),((z-u).T*w)@(truth-w@truth))
            return lambda q:np.clip(w@truth+(((q-mean)/std)[:,idx]-u)@a,-.25,.5)
        rules={'energy':fit([0,1,2,3]),'all':fit(list(range(10))),'domain':fit([0,1,2]),
               'mono':fit(list(range(8)))}
        for t in D:
            for s in [25,50]:
                data=[r for (u,i,j),r in rows.items() if t==u and s==j]
                di=[r['diagnostics'][k] for r in data]
                col=lambda name:np.array([q[name] for q in di])
                E=col('energy');W=E/col('before');o=-col('cross')/(2*E)
                inp=np.array([features(r['moments'],e,t,s) for r,e in zip(data,E)])
                g={z:m(inp) for z,m in rules.items()}
                g.update(cell=col('cell'),fixed=.15,oracle=o.clip(-.25,.5),best_cell=np.average(o,weights=W))
                assert np.max(abs(g['all']-col('adaptive')))<1.e-9
                eff={name:float(np.mean(W*(a*a-2*a*o))) for name,a in g.items()}
                a=g['all'];b=np.mean(a)
                eff['shuffle']=float(W.mean()*np.mean(a*a)-2*np.mean(W*o)*b)
                eff['mean_only']=float(np.mean(W*(b*b-2*b*o)))
                # Verify the exact excess of a uniform random within-cell reassignment.
                assert abs(eff['shuffle']-eff['all']-(2*np.mean((W*o-(W*o).mean())*(a-b))-np.mean((W-W.mean())*(a*a-np.mean(a*a)))))<1e-10
                eff['align']=eff['shuffle']-eff['all']
                eff['corr']=float(np.corrcoef(a,o)[0,1])
                stats[k+'_'+t+'_'+str(s)]=eff
        stats[k+'_average']={z:np.mean([stats[f'{k}_{t}_{j}'][z] for t in D for j in [25,50]]) for z in eff if z!='corr'}
        print(k,{z:round(v*100,4) for z,v in stats[k+'_average'].items()})
    save(T/'feature_checks.json',stats)
if __name__=='__main__':
    rows={(e['group'],e['index'],e['sigma']):read(R/e['record']) for e in read(R/'design.json')['records'] if e['status']=='additional'}
    assert len(rows)==868
    faces();controls(rows);extra(rows)

