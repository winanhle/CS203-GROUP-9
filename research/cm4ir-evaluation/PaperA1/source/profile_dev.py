"""Check the second development pass and get paired differences over its six exploratory images."""
from read_test import *
X=ROOT/'followup'
def main():
    lock=X/'dev_lock_v2.json'
    plan=load(lock)
    for name,h in plan['files'].items():assert digest(ROOT/name)==h
    data={}
    compare={}
    rows=[]
    for tag,i,s,d in plan['tasks']:
        key=f'{tag}_{i}_{s}_{d}.json'
        r=load(X/'development'/key)
        baseline=load(R/'bridge'/key)
        assert r['lock']==digest(lock) and r['seed']==baseline['seed'] and r['sha']==baseline['sha']
        assert sorted(r['runs'])==sorted(plan['grid'])
        f=r['runs']['loop']
        assert abs(f['psnr']-baseline['runs']['loop_65']['psnr'])<.0001
        for name,v in r['runs'].items():
            rows.append(dict(domain=tag,image=i,sigma=s,name=name,**{m:v[m]-f[m] for m in MET[:3]}))
            data.setdefault((s,name),[]).append([v[m]-f[m] for m in MET[:3]])
    for name in plan['grid']:
        compare[name]={str(s):np.mean(data[s,name],axis=0).tolist() for s in (25,50)}
        print(f'{name:16}',*(round(v,4) for s in (25,50) for v in compare[name][str(s)][:2]))
    save(X/'exploration.json',compare)
    export(X/'exploration.csv',rows)
if __name__=='__main__':main()
