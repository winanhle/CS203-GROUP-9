"""Analysis of separate exploratory crossover, no correction or gain. NumPy only."""
from analyze import np,read,sha,R,boot,save,csvout
X=R/'interaction'
def paired(a):return .5*(a[0]+a[3]-a[1]-a[2])
def main():
    plan=read(X/'plan.json')
    assert plan['design']==sha(R/'design.json') and plan['code']==sha(R/'code/crossover.py')
    available={(r['group'],r['index']) for r in read(R/'design.json')['records'] if r['status']=='additional'}
    h=sha(X/'plan.json')
    rows=[];allv={};checks=[]
    g=np.random.default_rng(30122026)
    for t in ['cat','bed']:
        ids=sorted(plan['ids'][t]);assert len(set(ids))==16
        for i in ids:
            assert (t,i) in available
            for s in [25,50]:
                v=read(X/f'{t}_{i}_{s}.json')
                assert v['lock']==h and v['seed']==72000000+100000*(t=='cat')+100*i+70
                for k in ['delta','loop']:
                    z=v[k]
                    pre=1e6*paired(z['input']);post=1e6*paired(z['output'])
                    db=paired(-10*np.log10(np.asarray(z['output'])))
                    checks.append(abs(pre-1e6*z['predicted']))
                    assert abs(pre/1e6-z['predicted'])<1e-6 and abs(z['predicted'])<=z['bound']+1e-12
                    r=dict(domain=t,index=i,sigma=s,branch=k,pre=pre,post=post,reuse_db=db,abs_pre=abs(pre),abs_post=abs(post),abs_db=abs(db))
                    rows.append(r);allv[t,i,s,k]=np.array(list(r.values())[4:])
    o={'max_prediction_gap_millionths':max(checks)}
    draws={t:boot(g,16,20000) for t in ['cat','bed']}
    for s in [25,50,0]:
        for k in ('delta','loop','diff'):
            def vec(t,i,j):
                if k=='diff':return allv[t,i,j,'loop']-allv[t,i,j,'delta']
                return allv[t,i,j,k]
            z={t:np.array([np.mean([vec(t,i,j) for j in ((25,50) if not s else [s])],0) for i in sorted(plan['ids'][t])]) for t in draws}
            both=np.vstack(list(z.values()))
            sim=sum(draws[t]@z[t] for t in draws)/2
            m=np.vstack([both.mean(0),np.percentile(sim,[2.5,97.5],axis=0)]).T
            o[f'{s}_{k}']=dict(zip(list(rows[0])[4:],m.tolist()))
            o[f'{s}_{k}']['negative']=np.sum(both<0,0).tolist()
            print(s,k,np.round(m[:,0],6).tolist(),np.sum(both<0,0).tolist())
    print('max pre-decode gap in millionths',max(checks))
    save(R/'tables/crossover.json',o);csvout(R/'tables/crossover.csv',rows)
if __name__=='__main__':main()
