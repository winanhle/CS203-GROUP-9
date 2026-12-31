"""Post hoc mechanism and robustness diagnostics. Never used to choose the tested algorithm."""
from read_test import *
def sections(data,met):
    vals=defaultdict(list)
    for r in data:vals[r['domain'],r['image'],r['sigma']].append(r[met])
    out={}
    for k in [0,25,50]:
        by={}
        for t in GROUPS:
            by[t]=float(np.mean([np.mean(v) for (dom,i,s),v in vals.items() if dom==t and (k==0 or s==k)]))
        by['macro']=float(np.mean(list(by.values())))
        out[str(k)]=by
    return out
def main():
    cfg=load(ROOT/'settings.json')
    a=cfg['post']
    cases=[]
    repeats=[]
    pairs=[]
    sums={}
    for f in sorted((R/'test').glob('*.json')):
        z=load(f)
        base=dict(domain=z['group'],image=z['index'],sigma=z['sigma'],draw=z['draw'])
        r=z['runs']
        for k,d in z['diagnostics'].items():
            e0=r[k]['mse']
            assert abs(e0-d['mse'])<1e-10
            e1=r[k+'_post']['mse']
            actual=e1-e0
            pred=d['cross']*a+a*a*d['change']
            # The true target is inside the intensity box, so clipping can only help MSE.
            assert actual-pred < 1.e-8
            root=-d['cross']/d['change']
            oracle=np.clip(root/2.,0,1.)
            cases.append(dict(**base,method=k,actual=actual,bound=pred,slack=pred-actual,
                     before_clip_limit=root,oracle_optimum=oracle,oracle_change=oracle*(d['cross']+oracle*d['change']),
                     certified=int(pred<0),corrected=int(actual<0),q_leak=d['correction_leak']))
        x=r['loop']
        for other in ['native','scalar','split','pre','loop_raw','native_post','dp4']:
            y=r[other]
            pairs.append(dict(**base,other=other,**{m:x[m]-y[m] for m in MET}))
        if base['draw']:
            f0=f.with_name(f.stem[:-1]+'0.json')
            h=load(f0)['runs']
            gap=lambda w:w['loop']['psnr']-w['native']['psnr']
            repeats.append(dict(**base,first=gap(h),second=gap(r),difference=gap(r)-gap(h)))
    export(A/'correction.csv',cases)
    export(A/'paired_differences.csv',pairs)
    export(A/'repeats.csv',repeats)
    for k in ['native','split']:
        v=[z for z in cases if z['method']==k]
        sums[k]={m:sections(v,m) for m in ['actual','bound','slack','oracle_optimum','oracle_change','certified','corrected']}
        sums[k]['pairs']=len(v)
        sums[k]['safe_pairs']=sum(row['certified'] for row in v)
        sums[k]['better_pairs']=sum(row['corrected'] for row in v)
        sums[k]['max_preclip_leak']=max(row['q_leak'] for row in v)
    primary=[z for z in pairs if z['other']=='native']
    sums['decomposition']={m:sections(primary,m) for m in ['mse','row','null']}
    sums['repeat_pair_mean_abs_change']=float(np.mean([abs(z['difference']) for z in repeats]))
    # Separate descriptive exact leave-one-image-out range for the primary PSNR estimate.
    g=defaultdict(list)
    for r in primary:g[r['domain'],r['image'],r['sigma']].append(r['psnr'])
    dct=defaultdict(list)
    for (t,i,s),v in g.items():dct[t,i].append(float(np.mean(v)))
    sample={k:np.mean(v) for k,v in dct.items()}
    def macro_without(leave):
        return float(np.mean([np.mean([v for k,v in sample.items() if k[0]==t and k!=leave]) for t in GROUPS]))
    leave=[macro_without(k) for k in sample]
    sums['loo_psnr_range']=[min(leave),max(leave)]
    assert abs(macro_without(None)-load(A/'primary.json')['summary']['diff']['psnr'][0])<1e-10
    save(A/'diagnostics.json',sums)
    print('Post-hoc diagnostic coverage',[(k,sums[k]['safe_pairs'],sums[k]['better_pairs']) for k in ['native','split']])
if __name__=='__main__':main()
