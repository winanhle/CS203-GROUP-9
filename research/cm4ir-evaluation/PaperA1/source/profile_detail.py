"""Read the complete sensitivity grid without using any images or models."""
from read_test import *
X=ROOT/'followup'
def main():
    lock=X/'detail_lock.json'
    plan=load(lock)
    for p,h in plan['files'].items():assert digest(ROOT/p)==h
    v={s:[] for s in (25,50)}
    for tag,i,s,d in plan['tasks']:
        key=f'{tag}_{i}_{s}_{d}.json'
        r=load(X/'details'/key)
        original=load(R/'bridge'/key)
        assert r['lock']==digest(lock) and r['seed']==original['seed'] and r['sha']==original['sha']
        assert len(r['runs'])==len(plan['combinations'])
        base=original['runs']['loop_65']
        v[s].append([[q[m]-base[m] for m in MET[:3]] for q in r['runs']])
    out=[]
    for i,(a,b,k) in enumerate(plan['combinations']):
        row=dict(id=i,a=a,b=b,rule=k)
        for s in [25,50]:
            m=np.array(v[s])[:,i,:]
            row.update({k+str(s):float(x) for k,x in zip(MET[:3],m.mean(0))})
            row['wins'+str(s)]=int((m[:,0]>0).sum())
        out.append(row)
        print(f'{i:2} {a:4.2f} {b:5.2f} {k:5}',*(round(row[key+str(s)],4) for s in (25,50) for key in MET[:2]))
    export(X/'details.csv',out)
if __name__=='__main__':main()
