from readout import *
def main():
    g,s,a=analyze('confirm')
    l=read(R/'confirm_lock.json')
    assert l['plan']==sha(R/'release_plan.json') and a['cases']==144 and a['crossings']==252 and a['nfe']==2016
    for r in l['review']:assert r['flag']==sha(R/'release'/("face_"+str(r['index'])+".json"))
    primary=s['sr_cm_shared']
    ok=primary['C'][2]<0 and primary['psnr'][1]>.10
    tests=[('sr_cm_flip','psnr',-1,.1),('sr_cm_flip','C',1,0),('sr_cm_matched','C',-1,0),
           ('sr_pnp_matched','C',1,0),('sr_pnp_shared','C',1,0),('sr_dp_shared','C',1,0),('blur_cm_shared','C',-1,0)]
    out={}
    for name,f,sign,margin in tests:
        k,m,cond=name.split('_')
        v=g[(g.op==k)&(g.solver==m)&(g.test==cond)].sort_values('image')
        assert len(v)==32 and v.image.nunique()==32
        ix=samples(v.domain.to_numpy(),20000,59017)
        vec=v[f].to_numpy()
        boot=vec[ix].mean(1)
        a1,b1=np.quantile(boot,[.025/7,1-.025/7]).tolist()
        passed=(a1>margin if sign==1 else b1<(-margin))
        out[name+'_'+f]=dict(interval=[float(vec.mean()),a1,b1],passed=passed)
    x=g[(g.op=='sr')&(g.solver=='cm')&(g.test=='shared')]
    assert x.image.nunique()==32
    loo=(x.psnr.sum()-x.psnr)/31
    obj=dict(primary=ok,psnr=primary['psnr'],C=primary['C'],D_positive=int((x.psnr>0).sum()),loo_psnr=[float(loo.min()),float(loo.max())],secondary=out)
    save(O/'decision.json',obj);print(obj)
if __name__=='__main__':main()
