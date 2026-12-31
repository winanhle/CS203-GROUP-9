"""Use only Python's standard library. Recompute both matched LSUN effect estimates independently."""
from audit import P,R,A,load,sha,textsha,math,statistics
from random import Random
X=P/'followup'
def check(early=False):
    design=load(X/'design.json')
    specs=load(X/'plan.json')
    assert specs==design['config']
    for p,h in design['files'].items():assert sha(P/p)==h,p
    for step in ['dev_lock_v2','detail_lock']:
        plan=load(X/(step+'.json'))
        for p,h in plan['files'].items():assert sha(P/p)==h,p
        assert plan['tasks']==load(R/'pilot_lock.json')['tasks']
    pre=load(X/'dev_lock.json')
    assert pre['grid']==load(X/'dev_lock_v2.json')['grid']
    for name,h in pre['files'].items():
        path=P/('previous/explore_last.py' if name=='source/explore_last.py' else name)
        assert sha(path)==h
    parity=load(X/'parity.json')
    panel=load(X/'panel.json')
    token=sha(X/'design.json')
    assert parity['lock']==panel['token']==token
    assert len(parity['dev_offsets'])==2 and all(abs(x)<.0001 for row in parity['dev_offsets'].values() for x in row.values())
    assert design['utc']<=parity['utc']<=panel['utc']
    main=load(R/'panel.json')
    assert len(main['review'])==64
    seen={q['rgb'] for q in main['review']}
    digests={}
    todo=[]
    for tag in ('bed','cat'):
        exclude=set(main['accepted'][tag])
        if tag=='bed':exclude.update([14,49,97,158,202,283])
        assert design['banned'][tag]==sorted(exclude)
        order=sorted(set(range(300))-exclude,key=lambda i:textsha(f'paired-lsun-30-{tag}-{i}'))
        assert design['order'][tag]==order
        checks=[z for z in panel['review'] if z['group']==tag]
        assert [z['index'] for z in checks]==order[:len(checks)]
        assert checks[-1]['keep']
        assert [z['index'] for z in checks if z['keep']]==panel['accepted'][tag]
        assert len(panel['accepted'][tag])==32
        for z in checks:
            i=z['index']
            p=X/'release'/f'{tag}_{i}.json'
            flag=load(p)
            assert sha(p)==z['flag'] and flag['token']==token and flag['rgb']==z['rgb']
            assert parity['utc']<=flag['utc']<=panel['utc'] and flag['index']==i and flag['group']==tag
            if z['keep']:
                assert z['dist']>6 and z['rgb'] not in seen
                seen.add(z['rgb'])
                digests[tag,i]=z['sha']
                todo.extend([[tag,i,s,0] for s in [25,50]])
    assert len(seen)==128 and todo==panel['tasks']
    assert len(panel['review'])==len(list((X/'release').glob('*.json')))
    print('Matched plan, parity and nonoverlap verified for 64 + 64 images.')
    if early:return
    hashes=load(X/'integrity.json')['test_hashes']
    assert len(hashes)==len(list((X/'matched').glob('*.json')))==128
    calls=small=0
    gain={};success=actual=0
    for tag,i,s,d in todo:
        file=X/'matched'/f'{tag}_{i}_{s}_{d}.json'
        z=load(file)
        assert hashes[file.name]==sha(file)
        assert z['lock']==sha(X/'panel.json') and z['sha']==digests[tag,i]
        assert (tag,i,s)==(z['group'],z['index'],z['sigma'])
        seed=72000000+int(tag=='cat')*100000+i*100
        assert seed==z['seed']
        q=['native','delta','plain3','loop']
        Random(seed+23*s).shuffle(q)
        assert q==z['sequence']
        r=z['runs']
        branches={'loop','plain3','feedback','flipped','common'}
        assert set(r)=={'native','delta','native_post','delta_post'}|branches|{a+'_raw' for a in branches}|set(specs['variants'])|set(specs['detail'])
        rates=z['costs']
        assert len(rates)==len(r)+1
        for k,v in rates.items():
            expect={'native':4,'delta':4,'plain3':3,'loop':3,'feedback':1,'flipped':1,'common':1+int(s==50)}
            assert v['cm']==expect.get(k,0) and v['lr']==int(k=='lr') and v['seconds']>0
            calls+=v['cm'];small+=v['lr']
        for name,v in r.items():
            assert abs(10*math.log10(v['mse'])+v['psnr'])<1e-5
            assert abs(v['row']+v['null']-v['mse'])<5.e-7 and v['row']>=0 and v['null']>=0
            assert 0<=v['lpips'] and -1<=v['ssim']<=1.0001
        c=z['loop_certificate']
        assert abs(c['mse']-r['loop_raw']['mse'])<1e-10
        change=r['loop']['mse']-r['loop_raw']['mse']
        bound=.65*(c['cross']+.65*c['change'])
        assert change<=bound+1e-8
        success+=int(bound<0);actual+=int(change<0)
        gain[tag,i,s]=(10*math.log10(r['plain3']['mse']/r['loop']['mse']),r['loop']['lpips']-r['plain3']['lpips'])
    info=load(X/'integrity.json')
    assert calls==2240 and small==128 and info['actual_calls']==dict(cm=calls,lr=small)
    assert info['safe']==success and info['better']==actual
    primary=load(X/'primary.json')
    avg=statistics.fmean
    estimates=[]
    for j,k in enumerate(['psnr','lpips']):
        delta=avg(avg(avg(gain[t,i,s][j] for s in [25,50]) for i in idx) for t,idx in panel['accepted'].items())
        estimates.append(delta)
        assert abs(primary['summary']['diff'][k][0]-delta)<(1e-5 if j==0 else 1e-12)
    assert primary['joint']==all(primary['rules'].values())
    print('Independent matched checks passed for all 128 cases.',calls,'CM,',small,'LR. Paired differences',estimates)
if __name__=='__main__':check()
