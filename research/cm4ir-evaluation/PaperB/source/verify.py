"""Standard-library integrity check. Does not load images, checkpoints or PyTorch."""
from pathlib import Path
import json,hashlib,math,itertools,statistics
P=Path(__file__).resolve().parents[1]
R=P/'records'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
if not __debug__:raise RuntimeError('Run without -O')
def check():
    lock=read(R/'lock.json');token=sha(R/'lock.json')
    for k,v in lock['hashes'].items():assert sha(P/k)==v,k
    for k,v in read(R/'selection.json')['tune_hashes'].items():assert sha(R/'tune'/k)==v,k
    paths=list((R/'cases').glob('*.json'))
    want={'_'.join(map(str,row))+'.json' for row in lock['cases']}
    audit=read(P/'analysis/audit.json') if (P/'analysis/audit.json').exists() else None
    found={};n=0;z=[];maxerr=0;errs=[]
    for p in paths:
        x=read(p);a=x['case'];assert x['lock']==token
        assert p.name=='_'.join(map(str,a))+'.json' and p.name in want
        if audit:assert audit['hashes'][p.name]==sha(p),p.name
        expected=set(itertools.product([2,4],lock['doses'],lock['directions']))
        assert len(x['rows'])==len(expected)==36
        assert {(r['stage'],r['dose'],r['direction']) for r in x['rows']}==expected
        z.extend(x['zero_check']);n+=x['nfe']
        assert x['nfe']==76+2*len(x['zero_check'])
        for r in x['rows']:
            assert abs(r['dose_rms']-r['dose']*a[3]*.001)<1e-8
            assert abs(-10*math.log10(r['mse'])-r['psnr'])<2e-5
            v=r['trace']['out4']
            d=r['mse']-x['anchor']['mse']
            maxerr=max(maxerr,abs(d-v['interaction']-v['energy']))
            assert all(math.isfinite(r[k]) for k in ['psnr','ssim','lpips','clean_rmse','residual'])
        found[p.name]=True
    assert maxerr<1e-8 and max(z,default=0)<1e-6
    print(len(paths),'of',len(want),'cases,',len(z),'zero controls,',n,'network evaluations. Max identity error',maxerr)
    if len(paths)<84:raise SystemExit('Incomplete. Verification of the available rows passed.')
    assert set(found)==want and n==6480 and len(z)==48
    t=R/'transfer'
    if (t/'followup_lock.json').exists():
        fl=read(t/'followup_lock.json')
        for k,v in fl['hashes'].items():assert sha(P/k)==v,k
        key=sha(t/'followup_lock.json')
        tr=read(P/'analysis/retention_summary.json')
        expected={'_'.join(map(str,row))+'.json' for row in fl['cases']}
        assert key==tr['followup'] and set(tr['hashes'])==expected and len(expected)==42
        total=0
        for name in expected:
            x=read(t/name)
            assert sha(t/name)==tr['hashes'][name] and x['token']==key
            assert name=='_'.join(map(str,x['case']))+'.json' and x['anchor_gap']==0
            assert [r['r'] for r in x['curve']]==[0,.25,.5,.75,1]
            assert x['nfe']==8
            total+=x['nfe']
            for r in x['curve']:
                assert abs(-10*math.log10(r['mse'])-r['psnr'])<2e-5
        assert total==tr['nfe']==336
        print('42 feedback curves verified,',total,'additional network evaluations')
    if (P/'SHA256SUMS').exists():
        for row in (P/'SHA256SUMS').read_text().splitlines():
            digest,path=row.split('  ',1)
            assert sha(P/path)==digest,path
        print('Distribution hashes verified')
if __name__=='__main__':check()

