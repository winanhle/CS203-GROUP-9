"""Independent standard-library audit of the third, amplitude-only experiment."""
from audit import P,R,A,load,sha,textsha,math,statistics
Y=P/'amplitude'
def check(early=False):
    design=load(Y/'design.json')
    pre=load(Y/'parity.json')
    panel=load(Y/'panel.json')
    token=sha(Y/'design.json')
    for p,h in design['files'].items():assert sha(P/p)==h,p
    assert panel['token']==pre['token']==token and max(map(abs,pre['offset']))<1.e-4
    assert design['utc']<=pre['utc']<=panel['utc']
    old=[z for folder in [R,P/'followup'] for z in load(folder/'panel.json')['review']]
    seen={v['rgb'] for v in old}
    assert len(seen)==128
    tasks=[];records={}
    for t in ['bed','cat']:
        ignored={q['index'] for q in old if q['group']==t}
        if t=='bed':ignored.update([14,49,97,158,202,283])
        assert sorted(ignored)==design['excluded'][t]
        order=sorted(set(range(300))-ignored,key=lambda i:textsha(f'amplitude-test-30-{t}-{i}'))
        rows=[r for r in panel['review'] if r['group']==t]
        assert order==design['order'][t] and order[:len(rows)]==[r['index'] for r in rows]
        assert rows[-1]['keep'] and [r['index'] for r in rows if r['keep']]==panel['accepted'][t]
        for r in rows:
            i=r['index']
            p=Y/'release'/f'{t}_{i}.json'
            flag=load(p)
            assert r['flag']==sha(p) and flag['token']==token and r['rgb']==flag['rgb']
            assert pre['utc']<=flag['utc']<=panel['utc'] and (flag['group'],flag['index'])==(t,i)
            if r['keep']:
                assert r['dist']>6 and r['rgb'] not in seen
                seen.add(r['rgb']);records[t,i]=r['sha']
                tasks.extend([[t,i,s,0] for s in (25,50)])
        assert len(panel['accepted'][t])==32
    assert len(seen)==192 and tasks==panel['tasks'] and len(tasks)==128
    assert len(list((Y/'release').glob('*.json')))==len(panel['review'])
    assert len(design['excluded']['face'])==150
    print('Three disjoint panels, 192 distinct accepted RGB identities.')
    if early:return
    hashes=load(Y/'integrity.json')['test_hashes']
    assert len(hashes)==128==len(list((Y/'test').glob('*.json')))
    v={};ncm=nlr=0
    for t,i,s,d in tasks:
        f=Y/'test'/f'{t}_{i}_{s}_{d}.json'
        z=load(f)
        assert sha(f)==hashes[f.name] and records[t,i]==z['sha']
        assert z['seed']==72000000+int(t=='cat')*100000+i*100 and z['lock']==sha(Y/'panel.json')
        assert (t,i,s)==(z['group'],z['index'],z['sigma'])
        assert set(z['runs'])=={'loop','boost','delta','delta_boost','after'}
        for k,m in z['runs'].items():
            assert abs(m['row']+m['null']-m['mse'])<5.e-7
            assert abs(-10*math.log10(m['mse'])-m['psnr'])<1.e-5
            assert m['lpips']>=0 and -1<=m['ssim']<=1.0001
        for k,c in z['cost'].items():
            assert c['cm']==dict(loop=3,delta=4).get(k,0) and c['lr']==int(k=='denoise') and c['seconds']>0
            ncm+=c['cm'];nlr+=c['lr']
        for k,new in [('loop','boost'),('delta','delta_boost')]:
            g=z['diagnostics'][k]
            assert g['energy']>0
            upper=g['before']+.15*g['cross']+.0225*g['energy']
            assert z['runs'][new]['mse']<=upper+1e-8
        a=z['runs']['boost'];b=z['runs']['loop']
        v[t,i,s]=[10*math.log10(b['mse']/a['mse']),a['lpips']-b['lpips']]
    assert (ncm,nlr)==(896,128)
    primary=load(Y/'primary.json')
    for j,k in enumerate(['psnr','lpips']):
        estimate=statistics.fmean(u[j] for u in v.values())
        assert abs(estimate-primary['summary']['diff'][k][0])<(1.e-5 if j==0 else 1.e-12)
    assert primary['joint']==all(primary['rules'].values())
    print('Verified 128 additional cases, 896 CM and 128 LR calls.')
if __name__=='__main__':check()
