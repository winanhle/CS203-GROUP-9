"""Independent standard-library verification of the A1 archive. Does not load model code."""
import csv,hashlib,math,statistics,json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
R=P/'records'
A=P/'analysis'
load=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
textsha=lambda x:hashlib.sha256(x.encode('ascii')).hexdigest()
def run():
    assert __debug__
    if (P/'SHA256SUMS').exists():
        for v in (P/'SHA256SUMS').read_text(encoding='utf8').splitlines():
            h,f=v.split('  ',1)
            assert sha(P/f)==h,f
        print('Archive hashes passed')
    for group in ['pilot','cheap','bridge','trial']:
        h=load(R/(group+'_lock.json'))['source']
        for f,v in h.items():assert sha(P/f if '/' in f else P/'source'/f)==v,f
    selection=load(A/'selection.json')
    assert len(selection['hashes'])==48
    for f,h in selection['hashes'].items():assert sha(P/f)==h
    prev=load(R/'design.json')
    cur=load(R/'design_v2.json')
    for name,h in prev['files'].items():
        f=P/name if name!='source/evaluate.py' else P/'previous/evaluate.py'
        assert sha(f)==h,name
    assert prev['cfg']==cur['cfg'] and prev['assets']==cur['assets'] and prev['order']==cur['order']
    for name,h in cur['files'].items():assert sha(P/name)==h,name
    panel=load(R/'panel.json')
    token=sha(R/'design_v2.json')
    assert panel['token']==load(R/'parity.json')['token']==token
    assert max(max(v) for v in load(R/'parity.json')['results'].values())<2e-5
    reserved=set(range(300))-set(range(86))-set(load(P/'reuse/confirm_lock.json')['selected'])
    assert len(reserved)==182
    dct={'face':reserved,'bed':set(range(300))-{14,49,97,158,202,283},'cat':set(range(300))}
    ids=set()
    by={}
    tasks=[]
    for tag,n in [('bed',16),('cat',16),('face',32)]:
        order=sorted(dct[tag],key=lambda i:textsha(f'paperA1-transfer-{tag}-{i}'))
        assert cur['order'][tag]==order
        rows=[q for q in panel['review'] if q['group']==tag]
        assert [r['index'] for r in rows]==order[:len(rows)]
        good=[r['index'] for r in rows if r['keep']]
        assert good==panel['accepted'][tag] and len(good)==n
        for z in rows:
            i=z['index']
            file=R/'release'/f'{tag}_{i}.json'
            assert sha(file)==z['flag'] and load(file)['token']==token and load(file)['rgb']==z['rgb']
            if z['keep']:
                assert z['dist']>6 and z['rgb'] not in ids
                ids.add(z['rgb']);by[tag,i]=z['sha']
        tasks.extend([[tag,i,s,d] for j,i in enumerate(good) for s in (25,50) for d in range(1+int(j<2 and s==50))])
    assert len(ids)==64 and len(tasks)==134 and tasks==panel['tasks']
    assert len(list((R/'release').glob('*.json')))==len(panel['review'])==64
    assert len(reserved-set(panel['accepted']['face']))==150
    hashes=load(A/'integrity.json')['test_hashes']
    assert len(hashes)==len(list((R/'test').glob('*.json')))==134
    vals={};diff=[];ncm=0;calls_dr=0
    for tag,i,s,d in tasks:
        f=R/'test'/f'{tag}_{i}_{s}_{d}.json'
        assert sha(f)==hashes[f.name]
        q=load(f)
        assert [q[k] for k in ['group','index','sigma','draw']]==[tag,i,s,d]
        assert q['lock']==sha(R/'panel.json') and q['sha']==by[tag,i]
        seed=72000000+['bed','cat','face'].index(tag)*100000+i*100+10*d
        assert q['seed']==seed
        v=q['runs']
        expected={'native','split','scalar','dp4','native_post','split_post','pre','pre_raw','loop','loop_raw'}
        if tag!='face':expected.add('delta')
        if s==25:expected.add('late')
        assert set(v)==expected
        assert [v[k]['cm'] for k in ['native','split','loop_raw','pre_raw']]==[4,4,3,3]
        assert v['scalar']['cm']==(1 if s==25 else 3) and v['dp4']['dr']==4
        ncm+=sum(a['cm'] for a in v.values());calls_dr+=sum(a['dr'] for a in v.values())
        for k,r in v.items():
            assert abs(r['mse']-r['row']-r['null'])<5e-7
            assert abs(-10*math.log10(r['mse'])-r['psnr'])<1e-5
            assert 0<=r['lpips'] and -1<=r['ssim']<=1.0001 and r['seconds']>0
        # Re-derive the paired decibel difference directly from MSE.
        calc=10*math.log10(v['native']['mse']/v['loop']['mse'])
        diff.append(abs(calc-(v['loop']['psnr']-v['native']['psnr'])))
        vals.setdefault((tag,i,s),[]).append((calc,v['loop']['lpips']-v['native']['lpips']))
    assert (ncm,calls_dr)==(2486,536)
    avg=statistics.fmean
    point=[]
    for j in range(2):
        point.append(avg(avg(avg(avg(w[j] for w in vals[t,i,s]) for s in [25,50]) for i in panel['accepted'][t]) for t in ['bed','cat','face']))
    main=load(A/'primary.json')
    for k,v,tol in zip(['psnr','lpips'],point,[1e-5,1e-12]):
        assert abs(main['summary']['diff'][k][0]-v)<tol
    print('Independent checks passed for 64 images, 134 trials. Test CM, large DR, small DR calls:',ncm,calls_dr,len(tasks))
    print('Macro paired PSNR (from MSE), LPIPS',point,'max per-draw PSNR difference',max(diff))
    return dict(recomputed_psnr=point[0],recomputed_lpips=point[1],max_diff=max(diff))
if __name__=='__main__':run()
