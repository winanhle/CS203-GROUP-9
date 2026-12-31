"""Inventory of LSUN first draws for future reuse. No dataset access or model evaluation."""
from read_test import *
def main():
    roots=[('first',R/'test',A),('matched',ROOT/'followup/matched',ROOT/'followup'),
           ('amplitude',ROOT/'amplitude/test',ROOT/'amplitude')]
    rows=[];summary={}
    for t in ['bed','cat']:
        used=set()
        hist=set([14,49,97,158,202,283]) if t=='bed' else set()
        dev=set([14,49]) if t=='bed' else set()
        for i in range(300):
            members=[(n,folder,out) for n,folder,out in roots if (folder/f'{t}_{i}_25_0.json').exists()]
            assert len(members)<=1
            row=dict(domain=t,index=i,status='unscored',record25='',record50='',available_methods='',seed=72000000+100000*int(t=='cat')+i*100)
            if members:
                n,folder,out=members[0]
                row['status']=n
                hashes=load(out/'integrity.json')['test_hashes']
                for s in [25,50]:
                    f=folder/f'{t}_{i}_{s}_0.json'
                    assert digest(f)==hashes[f.name]
                    z=load(f)
                    assert z['seed']==row['seed'] and z['sigma']==s and z['index']==i and z['group']==t
                    assert {'loop','delta'}<=set(z['runs'])
                    row['available_methods']=' '.join(sorted(set(z['runs']) & {'native','loop','delta','boost','delta_boost'}))
                    row['record'+str(s)]=f.relative_to(ROOT).as_posix()
                assert i not in hist
                used.add(i)
            elif i in dev:row['status']='dev_A1'
            elif i in hist:row['status']='prior_dev'
            rows.append(row)
        assert len(used)==80
        summary[t]=dict(available=len(used),unscored_outside_dev=300-len(used)-len(hist),development_or_prior=len(hist))
    export(A/'lsun_coverage.csv',rows)
    print('Coverage for delta and loop at both noise scales, first draws only',summary)
if __name__=='__main__':main()
